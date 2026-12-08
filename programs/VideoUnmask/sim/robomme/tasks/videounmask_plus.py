"""Task field for RoboMME-Plus VideoUnmask (COMPASS2): uncover the containers hiding the named cubes, in order.

What Plus changes against the original task (released demonstrations, work/ana/; no Plus task code read): cubes
appear in waves during a 144-232 frame video and a container drops onto each wave; 5 (easy) to 14-16 (medium, hard)
static containers, many over nothing or over distractor colours; three ordered steps, "all containers hiding X
cubes" steps (2 each in the demonstrations: 3 or 5 pickups); two pillars in front of the front camera (medium,
hard); moving ring lights (hard).

The stage set is the VideoUnmaskSwap Plus field (tasks/videounmaskswap_plus.py: watch, pick_i with grasp check,
field put-down, look) on a StaticContainerTracker (tasks/plus_containers.py), with two additions:
  - stall in any pick state: the TCP has not moved for STALL steps and nothing is held, whoever drives it (the policy
    with the gripper commanded closed and the fingers stopped wide on a container edge: original ep 7 with injected
    ring lights, 300 steps; the ladder's descent blocked on a container rim at z 0.082: original ep 30, 500 steps;
    the inherited stall check covers only an open gripper without a field grasp): look (watch pose, gripper open,
    ladder reset), then pick again
  - after the last lift the field keeps lifting the held container to DONE_Z instead of holding it where the lift
    was counted (a container grasped lying on its side reached only z 0.145 at the counted rise)

v3 (meta-skill mechanisms):
  - fallbacks keep memory: a target that stays displaced after LOST_LOOKS looks is never handed to the policy alone
    (the policy cannot know which container hides the cube). The field asks the model (`ask`: look-and-answer call
    with the video key frames and the current frame, candidates numbered: the target's own spot, unexplained
    detections near it (pushed or tipped containers), other seen tracks near it); without an answer it keeps the
    best estimate (the nearest unexplained detection, else its own spot) and keeps looking;
  - retries change approach: after RETRY_VERIFY failed attempts on one target (empty closure, slip, wrong or too-low
    hold, stall) the field re-perceives the target (look from the watch pose; a target not seen on its spot during
    the look goes to the lost-target call) and the next attempt uses the next approach in a cycle (field to the
    grasp pose and the policy closes; the field closes; the policy alone), never the identical attempt twice in a
    row; after RETRY_VERIFY + 2 failures the target itself is verified with a look-and-answer call;
  - step budget: steps per stage and per pick are counted; when the remaining steps fall below the measured
    per-pick cost of the remaining picks, optional guard looks are skipped and a stall goes straight to the ladder.

v3 after Plus start s6 (hard, timeout at 1369 with 4 of 5 lifts):
  - transit over the bumps: the detour height of a pick stage is the height where every container bump has
    vanished (bump top times its support), not the fixed 0.26 m; at 0.26 m the correction stayed in the tails of
    the bumps under the straight path and crept 3 mm per chunk (s6 pick 4: 256 steps at z 0.255; replayed offline
    from the recorded stage: 14 chunks at 0.26 m, 2 at the clearance height 0.31 m);
  - blocked descent: a field descent to the grasp pose that stops 1-3 cm above the grasp height (on a top or rim)
    for BLOCK_N steps is a stall at once (s6 target 2: four ladder descents stopped on a rim at z 0.081, each waited the
    full 40-step stall).
"""
from __future__ import annotations

import numpy as np

from tasks.videounmaskswap_plus import VideoUnmaskSwapPlusField, assign
from tasks.buttonunmaskswap_plus import GUARD_MAX, line
from tasks.common import FIELD_CONTACT

STALL = 40          # steps without TCP motion (closed gripper, nothing held) before a look
DONE_Z = 0.30       # TCP height the field lifts the last container to
MIN_CONTAINER_Z = 0.035  # TCP height of a hold below which the policy holds an uncovered cube, not a container
                    # (injected tip, original ep 3: the policy grasped the red cube next to its tipped container at
                    # z 0.023 and the field counted it as the lift; containers are held at 0.045-0.072)
TIPPED_DROP = 0.013 # m; upright top 0.0735, the upward face of a container on its side 0.0605
LOST_NEAR = 0.25    # m; unexplained detections and seen tracks this close to a lost target are its candidates
MAX_CANDS = 6
MAX_ASKS = 4        # look-and-answer calls per episode for lost targets (each ~10 s of model latency, the
                    # simulator waits; Plus step limits count control steps only)
RETRY_VERIFY = 2    # failed attempts on one target before it is re-perceived and the approach changes
APPROACHES = (1, 2, 0)  # ladder level the next attempt starts at, cycled after each further failed attempt
PICK_EST = 170      # control steps of one pick + put-down before one was measured (original RoboMME 120-200)
TRANSIT_CAP = 0.36  # m; highest detour height (watch pose 0.52)
BLOCK_N = 12        # steps a field descent may stand still above the grasp height before it counts as a stall
BLOCK_DZ = 0.010    # m above the grasp height: (BLOCK_DZ, BLOCK_DZ_MAX) is a TCP resting on a container top or rim;
BLOCK_DZ_MAX = 0.030  # higher up (hand-over pose 0.123) a still TCP is the policy's turn (pool orig 0-49 at 4384d8b:
                    # 9 false stalls at z 0.12-0.19, p50 steps 157 -> 178)
FAIL_PREFIX = ("empty closure", "premise: the grasped container is", "premise: holding at z", "premise: TCP stalled")


class VideoUnmaskPlusField(VideoUnmaskSwapPlusField):
    """Task field of RoboMME-Plus VideoUnmask (see the module docstring); arguments as VideoUnmaskSwapPlusField."""

    MIN_GRASP_Z = MIN_CONTAINER_Z

    def __init__(self, *a, ask=None, **kw):
        super().__init__(*a, **kw)
        self.ask = ask                  # callable(field, key, candidates) -> candidate index or None (model call)
        self.fails = {}                 # target key -> failed attempts
        self.approach = {}              # target key -> ladder level the next attempt starts at
        self._verify = None             # target key being re-perceived in the current look
        self.asks = []                  # lost-target calls: {step, target, candidates, answer, how}
        self.stage_steps = {}           # stage name -> control steps
        self.short = False              # step budget short: optional looks off
        self._last_o = None

    def ledger(self) -> dict:
        led = super().ledger()
        led.update(fails={str(k): v for k, v in self.fails.items()},
                   approach={str(k): v for k, v in self.approach.items()}, asks=self.asks,
                   stage_steps=self.stage_steps, budget_short=self.short)
        return led

    def _build(self):
        st = super()._build()
        if st.bumps:
            clear = max(float(b.centre[2] + b.half[2] * b.kappa) for b in st.bumps) + 0.005
            st.transit_z = max(st.transit_z, min(clear, TRANSIT_CAP))
        return st

    # ---- retries change approach
    def _go(self, name, o=None):
        super()._go(name, o)
        if name == "pick" and getattr(self, "policy_mode", None) is None and hasattr(self, "approach"):
            if len(self.picks) <= self.i:
                self.picks.append({"target": str(self.key), "grasps": []})
            self.picks[self.i].setdefault("start_step", getattr(self._last_o, "step", None))
            a = min(self.approach.get(self.key, 0), 2 if FIELD_CONTACT else 1)
            if a > 0:
                self.level = a
                self._field_grasp = {"phase": "descend"}

    def _failed_attempt(self, o, ev, why):
        k = self.key
        n = self.fails[k] = self.fails.get(k, 0) + 1
        if n < RETRY_VERIFY:
            return False
        # approaches cycle: ladder to the grasp pose (the policy closes), the field closes, the policy alone again
        # (original injected tip + phantoms, ep 19: the ladder descent stalled at the same rim of a tipped container
        # five times in a row while the policy grasped it at its own pose)
        self.approach[k] = APPROACHES[(n - RETRY_VERIFY) % len(APPROACHES)]
        self.premise["breaks"].append({"step": o.step, "target": str(k), "kind": "retry: re-perceive",
                                       "fails": n, "why": why, "next_level": self.approach[k]})
        ev.append(f"premise: {n} failed attempts on target {k} ({why}): re-perceive it from the watch pose, the next "
                  f"attempt starts at ladder level {self.approach[k]}")
        self._verify = k
        # the same container failed again after the approach changed: verify the target itself with the model (is
        # this really the container hiding the cube, and graspable?) instead of repeating the attempt
        self._verify_ask = n == RETRY_VERIFY + 2
        self.premise["looks"] += 1
        self._go("look")
        return True

    def _after_look(self, o, ev):
        k, self._verify = self._verify, None
        if k != self.key:
            return
        t = self.tracker.by_key[k]
        seen = t.miss == 0 and t.last_seen is not None and t.last_seen >= (self.look_since or o.step) - 1
        if getattr(self, "_verify_ask", False) and self.ask is not None:
            self._verify_ask = False
            ev.append(f"re-perceived target {k} after {self.fails.get(k)} failed attempts: look-and-answer verification")
            self._recover_lost(o, ev)
            self._go("pick")
            return
        if seen or t.miss == 0:
            ev.append(f"re-perceived target {k}: " + (f"its container top is seen at {np.round(t.pos, 3).tolist()}"
                      + (" (on its side)" if getattr(t, "tipped", False) else "") if seen else
                      "its spot stayed hidden during the look (no sign of displacement): kept"))
            return
        ev.append(f"re-perceived target {k}: not seen on its spot (miss {t.miss}): look-and-answer")
        self._recover_lost(o, ev)
        self._go("pick")

    # ---- fallbacks keep memory: lost targets go to the model, never to the policy alone
    def _to_policy(self, why, ev):
        self.premise["breaks"].append({"step": getattr(self._last_o, "step", None), "target": str(self.key),
                                       "kind": "lost again", "why": why})
        self.recovered.pop(self.key, None)
        self._recover_lost(self._last_o, ev)

    def lost_candidates(self, k):
        """[(kind, ref, xy, tipped)]: the target's own spot first, then unexplained detections and seen tracks near it."""
        t = self.tracker.by_key[k]
        last = t.pos.copy()
        done = set(self.target_ids[:self.i])
        c = []
        for d in getattr(self.tracker, "loose", []) or []:
            dd = float(np.linalg.norm(d["xy"] - last))
            if dd < LOST_NEAR:
                c.append((dd, ("new", None, np.asarray(d["xy"], float).copy(), bool(d.get("tipped")))))
        for u in self.tracker.tracks:
            if u is t or u.held or u.miss > 0 or u.key in done:
                continue
            dd = float(np.linalg.norm(u.pos - last))
            if dd < LOST_NEAR:
                c.append((dd + 0.02, ("track", u.key, u.pos.copy(), bool(getattr(u, "tipped", False)))))
        c.sort(key=lambda q: q[0])
        return [("own", k, last, bool(getattr(t, "tipped", False)))] + [q for _, q in c[:MAX_CANDS - 1]]

    def _recover_lost(self, o, ev):
        k = self.key
        t = self.tracker.by_key[k]
        cands = self.lost_candidates(k)
        rec = {"step": getattr(o, "step", None), "target": str(k),
               "candidates": [[q[0], str(q[1]), np.round(q[2], 3).tolist(), q[3]] for q in cands]}
        choice, how = None, None
        if self.ask is not None and len(self.asks) < MAX_ASKS:
            try:
                choice = self.ask(self, k, cands)
            except Exception as exc:          # the call must never stop the episode
                ev.append(f"look-and-answer failed: {exc!r}")
            if choice is not None and not (0 <= int(choice) < len(cands)):
                choice = None
            rec["answer"] = choice
            how = None if choice is None else "model"
        if choice is None:
            # no answer: the best estimate (a pushed or tipped container lands near its spot), never the policy alone
            new = [j for j, q in enumerate(cands) if q[0] == "new"]
            choice = new[0] if new else 0
            how = "nearest unexplained detection (no answer)" if new else "own spot kept (no answer)"
        kind, ref, xy, tipped = cands[int(choice)]
        if kind == "new":
            t.pos = np.asarray(xy, float).copy()
            t.tipped = tipped
            t.miss, t.last_seen = 0, getattr(o, "step", t.last_seen)
            t.hist = [(getattr(o, "step", 0), t.pos.copy())]
        elif kind == "track":
            assign(self.tracker, k, self.tracker.by_key[ref])
        else:
            t.miss = 0
        rec["how"] = f"{how}: {kind} {np.round(xy, 3).tolist()}"
        self.asks.append(rec)
        self.premise["breaks"].append(dict(rec, kind="target lost"))
        self.recovered[k] = rec["how"]
        self.failed_looks[k] = 0
        ev.append(f"lost target {k}: {rec['how']}")

    slip_ladder = False         # ladder re-grasp right after a slipped grasp: off (pool, v2: no fewer steps on original
                                # 0-49 / val, injected-tip suite 20/24 and 18/24 against 22/24 without it)

    def grasp_height(self, k):
        """A container on its side (tracker `tipped`) has its upward face 1.3 cm lower than an upright top."""
        t = self.tracker.by_key.get(k)
        return super().grasp_height(k) - (TIPPED_DROP if t is not None and getattr(t, "tipped", False) else 0.0)

    def _budget(self, o):
        """Step budget: steps per stage; short when the remaining steps fall below the measured cost of the remaining
        picks (median of the completed picks, PICK_EST before one completed)."""
        self.stage_steps[self.name] = self.stage_steps.get(self.name, 0) + 1
        if not self.step_limit or self.name == "done":
            return
        done = [p["putdown_step"] - p["start_step"] for p in self.picks
                if p.get("putdown_step") is not None and p.get("start_step") is not None]
        per = float(np.median(done)) if done else PICK_EST
        left = len(self.target_ids) - self.i
        short = self.step_limit - o.step < per * left
        if short and not self.short:
            self.events_pending.append(f"step budget short at step {o.step}: {self.step_limit - o.step} steps left, "
                                       f"{left} pick(s) at ~{per:.0f}: optional looks off")
            self.premise["breaks"].append({"step": o.step, "target": str(self.key), "kind": "budget short",
                                           "left": int(self.step_limit - o.step), "per_pick": per})
        self.short = short
        if short:
            self.guard_looks[self.i] = GUARD_MAX

    def update(self, o) -> list:
        self._last_o = o
        self._budget(o)
        was = self.name
        ev = super().update(o)
        if getattr(self, "policy_mode", None) is not None:
            return ev
        if was == "look" and self.name == "pick" and self._verify is not None:
            self._after_look(o, ev)
        if self.name == "pick" or was == "pick":
            for e in list(ev):
                if e.startswith(FAIL_PREFIX) or "no longer held" in e:
                    if self._failed_attempt(o, ev, e.split(":")[0][:60]):
                        break
        if (self.slip_ladder and self.name == "pick" and self.hold == 0 and self._field_grasp is None
                and any("no longer held" in e for e in ev)):
            # a slipped grasp: the next pick step is the ladder's (grasp pose, then the policy closes; the field
            # closes on the second slip if field contact is enabled) instead of the policy searching again
            # (Plus hard start s3: 80-130 steps of policy wandering after each slip)
            self.exits = max(self.exits, 2 if self.level == 0 else 1)
            self.premise["breaks"].append({"step": o.step, "target": str(self.key), "kind": "slip: ladder"})
            ev.append("premise: the grasp slipped: ladder re-grasp at the tracked container")
        if self.name == "pick" and self.hold == 0:
            h = getattr(self, "_still_hist", [])
            h.append(o.p.copy())
            self._still_hist = h[-STALL:]
            n = STALL
            fg = self._field_grasp
            if (fg is not None and fg.get("phase") == "descend" and len(self._still_hist) >= BLOCK_N
                    and BLOCK_DZ < o.p[2] - self.grasp_height(self.key) < BLOCK_DZ_MAX):
                n = BLOCK_N             # blocked field descent: no need to wait the full stall window
            w = self._still_hist[-n:]
            if (len(w) == n and np.linalg.norm(w[-1] - w[0]) < 0.005
                    and max(np.linalg.norm(q - w[0]) for q in w) < 0.008):
                self._still_hist = []
                self.premise["breaks"].append({"step": o.step, "target": str(self.key), "kind": "stalled",
                                               "gripper": o.cmd_gripper, "field_grasp": self._field_grasp is not None})
                ev.append(f"premise: TCP stalled for {n} steps at {np.round(o.p, 3).tolist()} (gripper command "
                          f"{o.cmd_gripper:+.0f}, finger {o.finger:.4f}, field grasp {self._field_grasp}): look")
                if not self._failed_attempt(o, ev, "stalled"):
                    if self.short:          # no steps for a look: the next attempt starts at the ladder
                        self.approach[self.key] = max(self.approach.get(self.key, 0), 1)
                        ev.append("step budget short: the stall goes straight to the ladder")
                        self._go("pick")
                    else:
                        self.premise["looks"] += 1
                        self._go("look")
        else:
            self._still_hist = []
        return ev

    def forced_plan(self, o):
        if self.name == "done" and o.p[2] < DONE_Z - 0.01:
            top = np.array([o.p[0], o.p[1], DONE_Z])
            pts = line(o.p, top, 0.012)[:8]
            return {"name": "keep lifting the last container", "points": pts, "grippers": [-1.0] * len(pts)}
        return super().forced_plan(o)
