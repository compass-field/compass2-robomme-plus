"""Retries that change approach, and fallbacks that keep memory (RoboMME-Plus meta skill, shared, `plus-shared-v1`).

FailureCounter: per-target failure count. After `reperceive_after` failures on the same target (default 2) the
next action is "reperceive": re-run perception and verify the target with a look-and-answer call before trying a
different approach; an approach that already failed on that target is never repeated (`next_approach`). After
`give_up_after` failures the target is given up (the caller moves on or hands the stage to its next rung).

FallbackLadder: one decision step with the rungs
    evidence (derived value whose checks passed)
 -> model   (look-and-answer call; for uncertain evidence, and always for memory steps when evidence is uncertain)
 -> heuristic (a simpler rule from the caller; only if it does not need memory, or carries it)
 -> policy  (the stage goes to the policy with the task prompt; REFUSED for steps flagged `needs_memory`:
             those keep the best remembered guess, marked uncertain, instead).

    ladder = FallbackLadder(log=print)
    d = ladder.decide("which object is the remembered target", needs_memory=True,
                      evidence=Evidence(k_tracker, tracker_health(h)),
                      ask=lambda: sheet.ask(q, cands, o.rgb, keys, hint=str(k_tracker), n_answers=1))
    d.route in {"evidence", "model", "heuristic", "memory_guess", "policy"}; d.value; d.uncertain

Nothing here raises; every callable passed in is guarded.
"""
from __future__ import annotations

from dataclasses import dataclass, field


class FailureCounter:
    def __init__(self, reperceive_after=2, give_up_after=5, log=None):
        self.reperceive_after = reperceive_after
        self.give_up_after = give_up_after
        self.log = log
        self.fails = {}          # target -> count
        self.tried = {}          # target -> [approach signatures that failed]
        self.verified = {}       # target -> last verification result (True / False / None)
        self.events = []

    def _say(self, msg):
        self.events.append(msg)
        if self.log:
            try:
                self.log(f"  retry: {msg}")
            except Exception:          # noqa: BLE001
                pass

    def fail(self, target, approach=None, why=""):
        """Record a failed attempt. Returns the next action: "retry" (change approach), "reperceive" (re-perceive and
        verify the target first), or "give_up"."""
        k = str(target)
        self.fails[k] = self.fails.get(k, 0) + 1
        if approach is not None:
            self.tried.setdefault(k, [])
            if str(approach) not in self.tried[k]:
                self.tried[k].append(str(approach))
        n = self.fails[k]
        if n >= self.give_up_after:
            act = "give_up"
        elif n % self.reperceive_after == 0:
            act = "reperceive"
        else:
            act = "retry"
        self._say(f"{k} failed {n}x ({why or 'no reason'}; approach {approach}) -> {act}")
        return act

    def success(self, target):
        k = str(target)
        self.fails.pop(k, None)
        self.tried.pop(k, None)

    def count(self, target) -> int:
        return self.fails.get(str(target), 0)

    def needs_verify(self, target) -> bool:
        n = self.count(target)
        return n > 0 and n % self.reperceive_after == 0

    def next_approach(self, target, options):
        """The first option (approach signature) not yet failed on this target; None when all failed."""
        done = set(self.tried.get(str(target), []))
        for o in options or []:
            if str(o) not in done:
                return o
        return None

    def set_verified(self, target, result):
        self.verified[str(target)] = result

    def summary(self):
        return {"fails": dict(self.fails), "tried": {k: list(v) for k, v in self.tried.items()},
                "verified": dict(self.verified), "events": self.events[-30:]}


def verify_target(sheet, k, candidates, current, what, keys=(), hint=None, counter=None):
    """Look-and-answer verification of candidate `k` ("is candidate k <what>?").

    Returns (status, k_new): status "confirmed" (k is right), "replaced" (the model points at k_new instead),
    "rejected" (no candidate fits), or "unknown" (no answer: budget, broker, invalid). Never raises."""
    try:
        yes, ans = sheet.verify(k, candidates, current, what, keys=keys, hint=hint)
        if yes is None:
            st, kn = "unknown", k
        elif yes:
            st, kn = "confirmed", k
        elif ans.ids:
            st, kn = "replaced", ans.ids[0]
        else:
            st, kn = "rejected", None
        if counter is not None:
            counter.set_verified(k, st)
        return st, kn
    except Exception:          # noqa: BLE001
        return "unknown", k


@dataclass
class Decision:
    route: str                 # evidence | model | heuristic | memory_guess | policy
    value: object = None
    uncertain: bool = False
    reasons: list = field(default_factory=list)


class FallbackLadder:
    def __init__(self, log=None):
        self.log = log
        self.history = []

    def _say(self, msg):
        if self.log:
            try:
                self.log(f"  fallback: {msg}")
            except Exception:          # noqa: BLE001
                pass

    def decide(self, name, needs_memory, evidence=None, ask=None, heuristic=None, heuristic_keeps_memory=False,
               memory_guess=None, accept=None):
        """One decision (see the module docstring).

        Args:
            name: Step name (for the log).
            needs_memory: The step needs remembered information (from the video or earlier steps).
            evidence: evidence_check.Evidence (value, ok, reasons) or (value, ok) or None.
            ask: Callable returning an answer_sheet.Answer (the look-and-answer call); its `ids` become the value.
            heuristic: Callable returning a value or None (a simpler rule).
            heuristic_keeps_memory: The heuristic uses the remembered information (allowed for memory steps).
            memory_guess: Best remembered guess when nothing better exists (e.g. the tracker's key, low confidence).
            accept: Optional callable(answer) -> bool, an extra check of the model's answer.
        """
        reasons = []
        val, ok = None, False
        try:
            if evidence is not None:
                if hasattr(evidence, "ok"):
                    val, ok, reasons = evidence.value, bool(evidence.ok), list(evidence.reasons)
                else:
                    val, ok = evidence[0], bool(evidence[1])
        except Exception as exc:          # noqa: BLE001
            reasons.append(f"evidence unreadable: {exc!r}")
        if ok:
            return self._done(name, Decision("evidence", val, False, reasons))
        if ask is not None:
            try:
                ans = ask()
                good = bool(getattr(ans, "ok", False))
                if good and accept is not None:
                    good = bool(accept(ans))
                    if not good:
                        reasons.append("model answer failed the caller's check")
                if good:
                    return self._done(name, Decision("model", ans.ids, ans.confidence == "low", reasons))
                reasons.append(f"model: {getattr(ans, 'reason', 'no answer')}")
            except Exception as exc:          # noqa: BLE001
                reasons.append(f"model call error: {exc!r}")
        if heuristic is not None and (not needs_memory or heuristic_keeps_memory):
            try:
                hv = heuristic()
                if hv is not None:
                    return self._done(name, Decision("heuristic", hv, True, reasons))
                reasons.append("heuristic gave nothing")
            except Exception as exc:          # noqa: BLE001
                reasons.append(f"heuristic error: {exc!r}")
        if needs_memory:
            g = memory_guess if memory_guess is not None else val
            reasons.append("policy alone refused: the step needs remembered information")
            return self._done(name, Decision("memory_guess", g, True, reasons))
        return self._done(name, Decision("policy", None, True, reasons))

    def _done(self, name, d):
        self.history.append((name, d.route, d.uncertain))
        self._say(f"{name}: {d.route}{' (uncertain)' if d.uncertain else ''} value={d.value} "
                  f"{'; '.join(d.reasons)[:200]}")
        return d

    def counts(self):
        out = {}
        for _, r, _u in self.history:
            out[r] = out.get(r, 0) + 1
        return out
