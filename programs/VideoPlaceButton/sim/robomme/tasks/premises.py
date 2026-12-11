"""Premises of a compiled decision, checked on every control step without model calls (Compass2 core).

A decision made before or during control (by the compile call, a look-and-answer call or the method's own evidence)
rests on premises: facts about the scene that must stay true for the decision to stay right. Typical premises:
the chosen target is still where it was seen; the things the instruction distinguishes are still distinguishable;
the object in hand is the intended one; a measured quantity (speed, size, count) stays inside the range the plan
assumed; the step budget still covers the remaining stages. Each premise is a cheap, rule-based check of the current
observation. This module runs them and turns breaks into bounded, budgeted resolutions:

  * All premises OK: nothing happens. No model call is ever made while nothing changes.
  * A premise BROKEN: a window opens. The monitor keeps the window's frames (bounded) and `hold` is True while it
    is open, so that the field pauses irreversible actions (release, press, committing to a target).
  * The window closes when no premise has been BROKEN for `quiet` steps (settled), after `quiet_max` steps, or at
    the deadline `step_limit - reserve` (the steps the remaining stages need; measure them, do not guess).
  * At the close, resolutions run cheapest first: each broken premise's `resolve(window)` may decide from the kept
    frames (no model call). If none decides and the rebuild budget allows, `rebuild(window, info)` makes ONE model
    call on the kept frames plus the mechanical reading as text. Its answer may name NEW state (a new place, a new
    candidate), not only the old candidates. An answer marked not confident is not used; the premise's
    `best_guess(window)` is applied instead and marked uncertain.
  * After a deadline close the monitor no longer holds (there is no budget left to wait for another settle).
  * UNKNOWN (cannot be checked now: occluded, arm in the way) never breaks a premise by itself; `stale_after`
    consecutive UNKNOWN steps count as BROKEN ("stale") for premises that must be seen to be trusted.

Exceptions in a premise's check / resolve / best_guess are caught, counted and treated as UNKNOWN / no decision: the
monitor never raises into the episode. Every window and its resolution go to `ledger()` and to the `trace` callable.
"""
from __future__ import annotations

import traceback
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

OK, BROKEN, UNKNOWN = "ok", "broken", "unknown"


@dataclass
class Check:
    verdict: str                      # OK | BROKEN | UNKNOWN
    why: str = ""
    data: dict = field(default_factory=dict)


@dataclass
class Resolution:
    decided: bool                     # False: this resolver could not decide
    value: Any = None                 # the new fact (task-defined: a target id, a new xy, a new plan, ...)
    how: str = ""                     # "evidence:<rule>" | "model" | "best_guess" | ...
    uncertain: bool = False


class Premise:
    """Subclass per premise. Keep check() cheap (it runs every step) and free of model calls."""
    name = "premise"
    cost = 0                          # resolution order: lower first
    stale_after: Optional[int] = None  # consecutive UNKNOWN steps that count as BROKEN (None: never)

    def check(self, obs, step: int) -> Check:
        raise NotImplementedError

    def resolve(self, window: "Window") -> Optional[Resolution]:
        """Decide from the kept frames without a model call, or return None."""
        return None

    def best_guess(self, window: "Window") -> Optional[Resolution]:
        """The mechanical best guess when neither evidence nor a confident model answer decides."""
        return None


@dataclass
class Window:
    opened: int
    broken: set
    frames: list = field(default_factory=list)     # (step, obs) pairs, subsampled, bounded
    checks: list = field(default_factory=list)     # (step, {name: Check}) for steps with a non-OK verdict
    last_broken: int = 0
    holds: bool = True


class PremiseMonitor:
    def __init__(self, premises: list, step_limit: Optional[int] = None, reserve: int = 0, quiet: int = 8,
                 quiet_max: int = 60, keep_every: int = 1, max_frames: int = 200, max_rebuilds: int = 2,
                 rebuild: Optional[Callable] = None, on_resolved: Optional[Callable] = None, log=None, trace=None):
        """
        premises     Premise instances
        step_limit   the episode's control step limit (reset packet `max_control_steps`)
        reserve      steps the remaining stages need after a resolution (measured on your own rollouts)
        quiet        steps without a BROKEN verdict that close a window as settled
        quiet_max    a window closes after this many steps in any case
        rebuild      callable(window, info) -> Resolution | {premise name: Resolution} | None (one model call)
        on_resolved  callable(premise name, Resolution) -> None: the field applies the new fact (and rebuilds its
                     stage, resets timers, drops the remaining plan)
        """
        self.premises = sorted(premises, key=lambda p: p.cost)
        self.step_limit, self.reserve = step_limit, reserve
        self.quiet, self.quiet_max = quiet, quiet_max
        self.keep_every, self.max_frames = max(1, keep_every), max_frames
        self.max_rebuilds, self.rebuild, self.on_resolved = max_rebuilds, rebuild, on_resolved
        self.log, self.trace = log, trace
        self.win: Optional[Window] = None
        self.expired = False           # a deadline close happened: no more holding
        self.unknown_run = {p.name: 0 for p in self.premises}
        self.n_rebuilds = 0
        self.history = []              # one dict per closed window
        self.errors = []

    # ---- helpers
    def _say(self, msg):
        if self.log:
            self.log(f"premises: {msg}")

    def _safe(self, where, fn, *a, default=None):
        try:
            return fn(*a)
        except Exception as exc:       # noqa: BLE001 - a premise never raises into the episode
            self.errors.append({"where": where, "error": repr(exc), "traceback": traceback.format_exc()[-1500:]})
            return default

    @property
    def deadline(self) -> Optional[int]:
        return None if self.step_limit is None else int(self.step_limit) - int(self.reserve)

    @property
    def hold(self) -> bool:
        """True while a window is open and holding is still affordable: pause irreversible actions."""
        return self.win is not None and self.win.holds and not self.expired

    # ---- per step
    def update(self, obs, step: int) -> str:
        """Run every check on this step. Returns "ok", "window" (open) or "resolved" (a window just closed)."""
        checks = {}
        for p in self.premises:
            c = self._safe(f"{p.name}.check", p.check, obs, step, default=None) or Check(UNKNOWN, "check failed")
            if c.verdict == UNKNOWN:
                self.unknown_run[p.name] += 1
                if p.stale_after is not None and self.unknown_run[p.name] >= p.stale_after:
                    c = Check(BROKEN, f"stale: unseen for {self.unknown_run[p.name]} steps", c.data)
            else:
                self.unknown_run[p.name] = 0
            checks[p.name] = c
        broken = {n for n, c in checks.items() if c.verdict == BROKEN}
        if self.trace and any(c.verdict != OK for c in checks.values()):
            self.trace({"step": step, "checks": {n: [c.verdict, c.why] for n, c in checks.items()}})
        dl = self.deadline
        if self.win is None:
            if not broken:
                return "ok"
            holds = not self.expired and (dl is None or step < dl)
            self.win = Window(opened=step, broken=set(broken), last_broken=step, holds=holds)
            self._say(f"step {step}: broken {sorted(broken)} ({'; '.join(checks[n].why for n in sorted(broken))}); "
                      f"window opens{'' if holds else ' (no hold: past the deadline)'}")
        w = self.win
        if broken:
            w.broken |= broken
            w.last_broken = step
        if any(c.verdict != OK for c in checks.values()):
            w.checks.append((step, checks))
        if (step - w.opened) % self.keep_every == 0:
            w.frames.append((step, obs))
            if len(w.frames) > self.max_frames:            # keep the first frames and thin the rest
                w.frames = w.frames[:1] + w.frames[2::2] if len(w.frames) > 2 else w.frames
        reason = None
        if step - w.last_broken >= self.quiet:
            reason = "settled"
        elif step - w.opened >= self.quiet_max:
            reason = "quiet_max"
        elif w.holds and dl is not None and step >= dl:
            reason = "deadline"
        if reason is None:
            return "window"
        self._close(reason, step)
        return "resolved"

    # ---- resolution
    def _close(self, reason: str, step: int):
        w = self.win
        self.win = None
        if reason == "deadline":
            self.expired = True
        rec = {"opened": w.opened, "closed": step, "reason": reason, "broken": sorted(w.broken),
               "frames": len(w.frames), "resolutions": {}}
        pending = [p for p in self.premises if p.name in w.broken]
        for p in pending:                                   # 1. evidence, cheapest first
            r = self._safe(f"{p.name}.resolve", p.resolve, w)
            if r is not None and r.decided:
                rec["resolutions"][p.name] = self._apply(p.name, r)
        pending = [p for p in pending if p.name not in rec["resolutions"]]
        if pending and self.rebuild is not None and self.n_rebuilds < self.max_rebuilds:   # 2. one model call
            self.n_rebuilds += 1
            info = {"reason": reason, "broken": [p.name for p in pending],
                    "why": {n: [c.why for _, cs in w.checks for nn, c in cs.items() if nn == n][-3:] for n in w.broken}}
            ans = self._safe("rebuild", self.rebuild, w, info)
            for p in list(pending):
                r = ans.get(p.name) if isinstance(ans, dict) else ans
                if isinstance(r, Resolution) and r.decided and not r.uncertain:
                    rec["resolutions"][p.name] = self._apply(p.name, Resolution(True, r.value, r.how or "model"))
            pending = [p for p in pending if p.name not in rec["resolutions"]]
        for p in pending:                                   # 3. best mechanical guess, marked uncertain
            r = self._safe(f"{p.name}.best_guess", p.best_guess, w)
            if r is not None and r.decided:
                rec["resolutions"][p.name] = self._apply(p.name, Resolution(True, r.value, r.how or "best_guess", True))
            else:
                rec["resolutions"][p.name] = {"how": "unresolved", "uncertain": True}
        self.history.append(rec)
        self._say(f"step {step}: window {w.opened}-{step} closed ({reason}): "
                  + ", ".join(f"{n}={v.get('how')}" for n, v in rec["resolutions"].items()))
        if self.trace:
            self.trace({"step": step, "window": rec})

    def _apply(self, name: str, r: Resolution) -> dict:
        if self.on_resolved is not None:
            self._safe("on_resolved", self.on_resolved, name, r)
        return {"how": r.how, "uncertain": r.uncertain, "value": r.value if isinstance(r.value, (int, float, str, list, dict, type(None))) else str(r.value)}

    def ledger(self) -> dict:
        how = {}
        for h in self.history:
            for v in h["resolutions"].values():
                how[v["how"]] = how.get(v["how"], 0) + 1
        return {"windows": len(self.history), "rebuilds": self.n_rebuilds, "expired": self.expired,
                "resolved_by": how, "history": self.history[-10:], "errors": self.errors[-5:]}
