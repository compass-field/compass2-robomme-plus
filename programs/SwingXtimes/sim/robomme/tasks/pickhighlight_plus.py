"""Task field for RoboMME-Plus PickHighlight (COMPASS2): remember the cubes highlighted for a moment, press the button,
follow those cubes while the scene rearranges, pick each one up (and put it back down), then press the button again.

What Plus changes against the original task (released demonstrations, work/ana/; no Plus task code read):
  - 10-18 cubes in similar colours (greens / teals, blues / violets, magentas / browns), so identity is kept by
    position; 5-6 targets (original: 3-6 cubes in red / green / blue, 1-3 targets);
  - the white disks under the targets show from execution step 10 for only 45 / 39 / 24 steps (easy / medium /
    hard; original: steps 10-100), all at once;
  - right after the highlight the cubes start to move in bursts (every ~140 / 100 / 80 steps, ~34 steps long, 1-8
    cubes slide 3-20 cm; never a cube near a low gripper);
  - wording "first press the button, then pick up all highlighted cubes one by one, finally press the button to
    stop" (the target count is not given) and a final press; no wrong-cube pickup until then (README).
Original evaluator (clean RoboMME copy): a cube counts as picked up when its centre is above 0.05 m while grasped;
picking up any non-target cube fails the episode, and so does any pickup before the first press.

Compiled once before control (skills/sim/robomme/pickhighlight/plus, one model call on the reset frame; ids of the
wrist region table): {"button": id, "final_press": bool, "notes": str}. The targets are not visible yet; they are
bound at the end of the highlight by tasks/plus_cubes.HighlightMemory (no model call), and followed by
tasks/plus_cubes.CubeTracker (started on the reset frame).

Stages (field state z = (k, m)); the policy acts only in the pick stages:
  watch0   hold the start pose (both cameras see the whole table) until the highlight has been shown and gone
           (HL_QUIET steps), or HL_MAX; then bind the targets
  press    field primitive (as ButtonUnmaskSwap Plus): fast move over the button, push the closed gripper down, come
           back up; verified on the measured TCP; a push that got below PRESS_NEAR is never repeated. It starts
           once no cube has moved for PRESS_QUIET steps (a burst starts right after the highlight) or at PRESS_WAIT
  watch    hold at the watch pose until no cube has moved for QUIET steps (or WATCH_MAX steps)
  pick_i   target potential APPROACH above target i's TRACKED cube top (moved with it), bumps on every other cube and
           the button, W_k a 6 cm cylinder; the policy grasps inside. Gripper term: a close command is refused
           unless the TCP is over the target and no other cube is nearer (no wrong-cube contact). Once the gripper
           holds the target the field lifts it at once (LIFT_TO). Retry ladder after repeated exits / empty closures.
           A grasp whose cube is not the target is released before any lift (premise check).
  putdown_i field primitive: lower the lifted cube where it was picked (or the nearest free spot), open, rise
  look     premise break (target unseen for LOOK_UNSEEN steps, TCP stalled): rise to the watch pose until the target
           is seen again (at most LOOK_MAX steps); no model call
  guard    (option burst_guard, on by default) premise break (a burst starts, or is due once its period is known, while an unpicked target is hidden by
           the low arm): rise to the watch pose until the cubes are still and every unpicked target is seen (at most
           GUARD_MAX steps); a grasp already at the target is finished first; off when the step budget is short
  final    field primitive: the final press (when the instruction asks for it), then done
Premises checked every step without model calls: the press registered; the target's track is seen (or coasting for
less than LOOK_UNSEEN steps); its identity is not merged; the grasped cube is the target.
"""
from __future__ import annotations

import re

import numpy as np

from field import Bump, Stage, Workspace
from tasks.common import FIELD_CONTACT
from tasks.plus_cubes import CUBE_TOP, CubeTracker, HighlightMemory

CUBE_HALF = 0.02
APPROACH = 0.05             # hand-over height above the cube top (Compass1)
MARGIN = 0.012              # bump margin around a non-target cube (cubes stand 5-10 cm apart in Plus)
GRASP_Z = 0.020             # TCP height of a cube grasp (demonstrations: 0.018-0.022)
HOLD_MIN, HOLD_MAX = 0.010, 0.033
OPEN_MIN = 0.036
LIFT_TO = 0.075             # m above the grasp height to which the field lifts a held target (cube centre ~0.095 m)
HOLD_N = 5                  # steps of a stable hold before the grasp is verified and the field lifts
LIFT_STEP = 0.008           # m per step of the field's lift (Original ep 5 with injection: a 1.2 cm/step lift right
                            # after a 3-step hold dropped a cube grasped 1.1 cm off its centre)
LIFTED = 0.05               # rise counted as a pickup (cube centre >= ~0.07 m; the evaluator counts > 0.05 m)
CLOSE_XY = 0.022            # a close command is accepted only within this of the target (xy) ...
CLOSE_Z = 0.075             # ... and below this TCP height (higher closes are harmless and passed on)
WRONG_D = 0.025             # a hold is on another cube when that cube is this close and the target is farther
PRESS_Z = 0.0305            # TCP height counted as a press (ButtonUnmaskSwap Plus demonstrations)
PRESS_NEAR = 0.034          # a push that got below this is never repeated (a second press is the final press)
PRESS_DOWN = 0.022
PRESS_XY = 0.03
PRESS_QUIET = 6             # steps without cube motion before the first press starts
PRESS_MIN_WAIT = 10         # steps after the binding before the first press (a burst starts ~5 steps after the
                            # highlight in the hard demonstration)
PRESS_WAIT = 90             # the first press starts at most this many steps after the binding
FAST = 0.02
SLOW = 0.008
WATCH = np.array([-0.05, 0.0, 0.35])   # the wrist camera sees the whole table from here
HL_QUIET = 4                # steps without a highlighted cube that end the highlight
HL_MAX = 160                # bind here at the latest
QUIET = 6                   # steps without cube motion = still
WATCH_MAX = 60
REPLAN = 0.012              # m of target motion that rebuilds the pick stage
LOOK_UNSEEN = 25
LOOK_MAX = 40
STALL_STEPS = 40
EMPTY_LOOK = 3              # empty closures in one pick after which the target is looked at from the watch pose
HOVER_MAX = 90              # steps hovering in W_k without a grasp before the ladder steps up
FOLLOW_Z = CUBE_TOP + 0.09  # TCP height over a moving target
FOLLOW_ON = 0.0015          # m/step: a target faster than this is followed by the field
FOLLOW_OFF = 0.0006
STILL_N = 4
FREE_CLEAR = 0.06           # m from any other cube for a put-down spot
BTN_NEAR = 0.10             # m (xy) from the button centre within which a low gripper opens only to BTN_OPEN_G
BTN_LOW = 0.08              # m; TCP height below which the finger limit applies
BTN_OPEN_G = 0.5            # gripper command = finger 0.0275 m (5.5 cm opening for the 4 cm cube; full open 0.04 m)
BTN_OPEN_MIN = 0.025        # finger opening that counts as open there
                            # (original RoboMME with Plus-like bursts: 5 of 8 failures were a second press by the outer
                            # finger of a fully open gripper over a cube standing ~7 cm from the button)
# burst guard: cubes hidden by the low arm (front camera) and outside the low wrist view cannot be followed when a
# burst moves them; when a burst starts (or is due, once the period is known) while an unpicked target is unseen,
# the arm rises to the watch pose until the cubes are still and every unpicked target is seen again
GUARD_NEAR = 0.07           # m; cubes this close to the TCP are ignored for burst detection (the gripper's own pushes)
GUARD_SLIDE = 0.012         # m over 2 * GUARD_WIN matched steps: a cube far from the gripper slides (a burst)
GUARD_WIN = 4               # (recorded original-RoboMME runs: onsets found within 2-3 steps of the true ones,
                            # the occlusion jitter of a moving arm is not taken for one)
GUARD_GAP = 20              # steps without far motion that separate two bursts
GUARD_LEAD = 10             # steps before a predicted burst at which the arm rises
GUARD_MAX = 70
GUARD_COMMIT = (0.03, 0.07)  # (xy, z) m: a grasp this close to the target is finished first (Plus never moves a cube
                             # near a low gripper)
PICK_BUDGET = 200           # steps reserved per unpicked target (plus FINAL_BUDGET) below which the guard is off
FINAL_BUDGET = 90
PICK_PROMPT = "first press the button, then pick up all cubes that have been highlighteted with white areas on the table"


def line(a, b, step=0.012):
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = max(int(np.ceil(np.linalg.norm(b - a) / step)), 1)
    return [a + (b - a) * k / n for k in range(1, n + 1)]


def wants_final_press(instruction: str) -> bool:
    """Mechanical reading of the instruction: does it end with a second button press?"""
    return bool(re.search(r"(finally|then|and)\s+press\s+the\s+button\s+(again|to\s+stop|once\s+more)|"
                          r"press\s+the\s+button\s+(again|to\s+stop)", instruction, flags=re.I))


class PickHighlightPlusField:
    """Task field of RoboMME-Plus PickHighlight (see the module docstring).

    Args:
        compiled: Reset compile decision {"button": wrist id, "final_press": bool, "notes"}.
        regions: Wrist region table of the reset frame.
        instruction: The task instruction.
        step_limit: The episode's control step limit (for the record).
        rebind: Optional callable (memory, tracker, targets, issues, step) -> target keys or None: the model's binding
            when the highlight votes are not clear (a second model call); None keeps the mechanical binding.
    """

    def __init__(self, compiled: dict, regions: list, instruction: str, step_limit=None, log=None, trace=None,
                 rebind=None, pick_prompt: str = PICK_PROMPT, hl_max: int = HL_MAX, press_wait: int = PRESS_WAIT,
                 check_grasp: bool = True, close_gate: bool = True, burst_guard: bool = True,
                 guards_per_pick: int = 1, **_):
        self.instruction = instruction
        self.log = log or (lambda m: None)
        self.trace = trace
        self.step_limit = step_limit
        reg = {r["id"]: r for r in regions}
        b = compiled.get("button")
        if b not in reg:
            raise RuntimeError(f"no button region in the compile decision {compiled}")
        self.button = np.array(reg[b]["centre"], dtype=float)
        self.final_press = bool(compiled.get("final_press", wants_final_press(instruction)))
        self.pick_prompt = pick_prompt
        self.hl_max, self.press_wait = hl_max, press_wait
        self.check_grasp, self.close_gate = check_grasp, close_gate
        self.burst_guard = burst_guard
        self.guards_per_pick = int(guards_per_pick)
        self.onsets = []                 # detected burst starts (far cube motion after GUARD_GAP quiet steps)
        self._far_last = None
        self.guarded = {}                # target -> guards during its pick (at most guards_per_pick: with a burst
                                         # every 80 steps, a guard of ~50 steps before every burst leaves no time to
                                         # grasp; Plus start s3_hard: 13 guards, 696 steps, time out at 4/6)
        self._onset_now = False
        self.guard_since = None
        self.rebind = rebind
        self.tracker = None              # started on the first observation
        self.memory = HighlightMemory(exclude=[(self.button[:2], 0.045)], log=self.log)
        self.binding = {"targets": None, "issues": None, "by": None, "step": None, "table": None}
        self.targets, self.picked = [], []
        self.key = None
        self.name = "watch0"
        self.pressed, self.press_log, self.press_tries, self.press_min = [], [], 0, 1.0
        self.bound_step = None
        self.picks = []                  # per pick: target, grasps, lift step, putdown
        self.premise = {"looks": 0, "look_steps": 0, "breaks": [], "wrong_grasps": 0, "refused_closes": 0,
                        "guards": 0, "guard_steps": 0}
        self.hold = self.hover = 0
        self.level = self.exits = 0
        self.was_inside = self.closed_seen = False
        self.empty_closures = 0
        self.pick_empties = 0
        self.pick_level = {}             # target -> retry-ladder level to resume at after a stall
        self.grasp_z = None
        self.grasp_xy = None
        self.held_key = None
        self._field_grasp = None
        self._changed = False
        self._goal_xy = None
        self._wrong = False
        self._lifting = False
        self._pd = None
        self.watch_since = self.look_since = self.done_since = None
        self.following = False
        self.follow_steps = 0
        self._still_n = 0
        self._tcp_hist = []
        self.events_pending = []
        self._stage = self._build()

    # ------------------------------------------------------------------ helpers
    def _bumps(self, skip=None):
        out = []
        if self.tracker is not None:
            for t in self.tracker.tracks:
                if t.key == skip or t.held:
                    continue
                c = np.array([t.pos[0], t.pos[1], CUBE_TOP / 2])
                out.append(Bump(f"cube{t.key}", c, np.array([CUBE_HALF + MARGIN, CUBE_HALF + MARGIN, CUBE_TOP / 2 + 0.06])))
        c = np.array([self.button[0], self.button[1], 0.02])
        out.append(Bump("button", c, np.array([0.04, 0.04, 0.08])))
        return out

    def _build(self) -> Stage:
        if self.name == "pick" and self.key is not None:
            t = self.tracker.pos(self.key)
            goal = np.array([t[0], t[1], CUBE_TOP + APPROACH])
            self._goal_xy = goal[:2].copy()
            return Stage(f"pick{len(self.picked)}", goal, [0.06] * 3, Workspace(goal, 0.06, 0.40),
                         self._bumps(skip=self.key), prompt=self.pick_prompt, gripper=1.0, transit_z=0.20)
        goal = WATCH.copy()
        return Stage(self.name, goal, [0.06] * 3, Workspace(goal, 0.06, 0.45), [], prompt=self.instruction, gripper=1.0)

    def _go(self, name):
        self.name, self._changed = name, True
        self.hold = self.hover = 0
        self.level = self.exits = 0
        self.was_inside = self.closed_seen = False
        self._field_grasp = None
        self.following = False
        self._still_n = 0
        self._tcp_hist = []
        self._lifting = False
        if name == "watch":
            self.watch_since = None
        if name == "look":
            self.look_since = None
        if name == "guard":
            self.guard_since = None
        self._stage = self._build()

    def stage(self) -> Stage:
        return self._stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def ledger(self) -> dict:
        return {"stage": self._stage.name, "targets": [str(k) for k in self.targets], "picked": [str(k) for k in self.picked],
                "final_press": self.final_press, "presses": self.press_log, "picks": self.picks,
                "premise": self.premise, "binding": self.binding, "follow_steps": self.follow_steps,
                "empty_closures": self.empty_closures, "ladder_level": self.level,
                "bursts": {"onsets": self.onsets, "period": self.period()},
                "highlight": {"first": self.memory.first, "last": self.memory.last, "frames": len(self.memory.active)},
                "tracker": self.tracker.summary() if self.tracker is not None else None}

    def _trace(self, o, extra=None):
        if self.trace is None:
            return
        d = {"step": o.step, "stage": self.name, "tcp": np.round(o.p, 3).tolist(), "finger": round(float(o.finger), 4),
             "cmd": o.cmd_gripper}
        if self.key is not None and self.tracker is not None:
            d.update(target=str(self.key), tpos=np.round(self.tracker.pos(self.key), 3).tolist(),
                     tmiss=self.tracker.unseen(self.key))
        if self.tracker is not None and o.step % 5 == 0:
            d["tracks"] = self.tracker.snapshot()
        d.update(extra or {})
        self.trace(d)

    # ------------------------------------------------------------------ predicates
    def on_decision(self, dec):
        if self.name != "pick" or self.hold > 0:
            return
        left = dec["reason"] == "leaves workspace" or (
            dec["reason"] == "potential increases" and self.was_inside and not dec["inside_workspace"])
        if not dec["accept"] and left:
            self.exits += 1
        self.was_inside = bool(dec["inside_workspace"]) or (self.was_inside and not dec["accept"])

    def before_query(self, o) -> list:
        return []

    def gripper(self, o, cmd):
        """Gripper term: (1) near the button and low, the fingers open only partly (a fully open finger beside a
        cube next to the button lands on the cap and presses it); (2) no close near a cube that is not the target
        (no wrong-cube contact)."""
        if (self.name not in ("press", "final") and cmd > BTN_OPEN_G and o.p[2] < BTN_LOW
                and np.linalg.norm(o.p[:2] - self.button[:2]) < BTN_NEAR):
            self.premise["button_open_caps"] = self.premise.get("button_open_caps", 0) + 1
            return BTN_OPEN_G
        if not self.close_gate or self.name != "pick" or cmd >= 0 or self.hold > 0 or self._field_grasp is not None:
            return cmd
        if o.p[2] > CLOSE_Z or self.key is None:
            return cmd
        tp = self.tracker.pos(self.key)
        d_t = float(np.linalg.norm(o.p[:2] - tp))
        near = self.tracker.nearest(o.p[:2])
        if d_t > CLOSE_XY or (near is not None and near[0] != self.key and near[1] < d_t):
            if o.cmd_gripper > 0:            # count a refused close once per attempt
                self.premise["refused_closes"] += 1
                if self.premise["refused_closes"] <= 20:
                    self.log(f"  step {o.step}: close refused at {np.round(o.p, 3).tolist()} (target {self.key} at "
                             f"{d_t:.3f} m, nearest cube {near[0] if near else None} at {near[1] if near else 0:.3f} m)")
            return 1.0
        return cmd

    def update(self, o) -> list:
        ev, self.events_pending = self.events_pending, []
        if self.tracker is None:
            self.tracker = CubeTracker.from_observation(o, button_xy=self.button[:2], log=self.log)
            ev.append(f"tracker started on {len(self.tracker.tracks)} cubes at step {o.step}")
        else:
            n0 = len(self.tracker.events)
            self.tracker.observe(o, tcp=o.p, held_key=self.held_key)
            ev += self.tracker.events[n0:]
        holding = o.cmd_gripper < 0 and HOLD_MIN < o.finger < HOLD_MAX
        self._bursts(o, ev)
        if self.name == "watch0":
            n0 = len(self.memory.events)
            self.memory.observe(o, {t.key: t.pos for t in self.tracker.tracks})
            ev += self.memory.events[n0:]
            if self.memory.ended(o.step, quiet=HL_QUIET) or o.step >= self.hl_max:
                self._bind(o, ev)
        elif self.name == "press":
            self._press_update(o, ev)
        elif self.name == "watch":
            if self.watch_since is None:
                self.watch_since = o.step
            still = not self.tracker.moving(o.step, QUIET)
            if (still and o.step - self.watch_since >= 4) or o.step - self.watch_since >= WATCH_MAX:
                ev.append(f"cubes {'still' if still else 'still moving'} at step {o.step}: next pick")
                self._next(o, ev)
        elif self.name == "look":
            if self.look_since is None:
                self.look_since = o.step
            self.premise["look_steps"] += 1
            seen = self.tracker.unseen(self.key) == 0
            still = not self.tracker.moving(o.step, QUIET)
            if (seen and still and o.step - self.look_since >= 6) or o.step - self.look_since >= LOOK_MAX:
                ev.append(f"look ended at step {o.step}: target {self.key} {'seen' if seen else 'not seen'} at "
                          f"{np.round(self.tracker.pos(self.key), 3).tolist()}")
                self._premise_check(o, ev, after_look=True)
        elif self.name == "guard":
            if self.guard_since is None:
                self.guard_since = o.step
            self.premise["guard_steps"] += 1
            unseen = [k for k in self.targets if k not in self.picked and self.tracker.unseen(k) > 0]
            still = not self.tracker.moving(o.step, QUIET)
            n = o.step - self.guard_since
            if (still and (not unseen or n >= 30) and n >= 8) or n >= GUARD_MAX:
                ev.append(f"guard ended at step {o.step} ({n} steps): cubes {'still' if still else 'moving'}, unseen "
                          f"targets {unseen}")
                self._next(o, ev)
        elif self.name == "pick":
            ev += self._update_pick(o, holding)
        elif self.name == "final":
            self._press_update(o, ev)
        self._trace(o)
        return ev

    def _bursts(self, o, ev):
        """Burst onsets: a cube far from the gripper, matched on the last 2 * GUARD_WIN + 1 steps, slid steadily
        (GUARD_SLIDE over that window, both halves moving the same way). The arm's own occlusion makes tracked
        centres jitter by up to ~1.2 cm without a direction; a slide keeps its direction."""
        far = False
        w = 2 * GUARD_WIN
        for t in self.tracker.tracks:
            if t.held or len(t.hist) < w + 1 or t.hist[-1][0] != o.step or t.hist[-w - 1][0] != o.step - w:
                continue
            if np.linalg.norm(t.pos - o.p[:2]) < GUARD_NEAR:
                continue
            a, m, b = t.hist[-w - 1][1], t.hist[-GUARD_WIN - 1][1], t.hist[-1][1]
            d1, d2 = m - a, b - m
            n1, n2 = float(np.linalg.norm(d1)), float(np.linalg.norm(d2))
            if np.linalg.norm(b - a) > GUARD_SLIDE and n1 > 0.003 and n2 > 0.003 and d1 @ d2 > 0.7 * n1 * n2:
                far = True
                break
        self._onset_now = False
        if far:
            if self._far_last is None or o.step - self._far_last > GUARD_GAP:
                self.onsets.append(o.step)
                self._onset_now = True
                p = self.period()
                ev.append(f"burst detected at step {o.step} (onsets {self.onsets[-4:]}, period "
                          f"{'unknown' if p is None else p})")
            self._far_last = o.step

    def period(self):
        """Burst period: the median gap of the last four detected onsets when the gaps agree (20 %), else None."""
        if len(self.onsets) < 3:
            return None
        d = np.diff(self.onsets[-4:])
        d = d[d > 30]
        if len(d) < 2:
            return None
        m = float(np.median(d))
        ok = d[np.abs(d - m) <= 0.2 * m]
        return int(round(float(np.mean(ok)))) if len(ok) >= 2 else None

    def _guard_due(self, o):
        """Why the arm should rise now (None: stay)."""
        if not self.burst_guard or self.bound_step is None or self.guarded.get(self.key, 0) >= self.guards_per_pick:
            return None
        todo = [k for k in self.targets if k not in self.picked]
        if self.step_limit and self.step_limit - o.step < PICK_BUDGET * len(todo) + FINAL_BUDGET:
            return None
        tp = self.tracker.pos(self.key) if self.key is not None else None
        committed = tp is not None and np.linalg.norm(o.p[:2] - tp) < GUARD_COMMIT[0] and o.p[2] < GUARD_COMMIT[1]
        # a hidden target can be confused only with another hidden cube of a look-alike shade
        hidden = [t.key for t in self.tracker.tracks if not t.held and t.miss > 0]
        risk = [k for k in todo if self.tracker.unseen(k) > 0 and not (k == self.key and committed)
                and any(j != k and self.tracker.lookalike(k, j) for j in hidden)]
        if not risk:
            return None
        if self._onset_now and committed:
            return None
        if self._onset_now:
            return f"burst at step {o.step} while targets {risk} are unseen"
        p = self.period()
        if p is not None and self.onsets:
            nxt = self.onsets[-1] + p * max(1, int(np.ceil((o.step - self.onsets[-1]) / p)))
            if 0 <= nxt - o.step <= GUARD_LEAD and not committed:
                return f"burst due at step {nxt} (period {p}) while targets {risk} are unseen"
        return None

    def _press_update(self, o, ev):
        b = self.button
        if np.linalg.norm(o.p[:2] - b[:2]) < PRESS_XY:
            self.press_min = min(self.press_min, float(o.p[2]))
            if not self._press_counted() and o.p[2] < PRESS_Z:
                which = "first" if self.name == "press" else "final"
                self.pressed.append(which)
                self.press_log.append({"press": which, "step": o.step, "z": round(float(o.p[2]), 4), "by": "field"})
                ev.append(f"{which} press registered at step {o.step} (z {o.p[2]:.3f})")

    def _press_counted(self):
        return ("first" if self.name == "press" else "final") in self.pressed

    def _bind(self, o, ev):
        keys = [t.key for t in self.tracker.tracks]
        targets, issues, table = self.memory.bind(keys)
        by = "highlight memory"
        if issues and self.rebind is not None:
            ev.append(f"binding issues {issues}: model binding")
            try:
                t2 = self.rebind(self.memory, self.tracker, targets, issues, o.step)
            except Exception as exc:
                t2 = None
                ev.append(f"model binding failed: {exc!r}")
            if t2 is not None:
                targets, by = [k for k in t2 if k in self.tracker.by_key], "model"
        self.binding.update(targets=[str(k) for k in targets], issues=issues, by=by, step=o.step, table=table,
                            window=[self.memory.first, self.memory.last])
        self.targets = list(targets)
        self.bound_step = o.step
        ev.append(f"binding ({by}) at step {o.step}: targets {targets} of {len(keys)} cubes (highlight "
                  f"{self.memory.first}-{self.memory.last}, {len(self.memory.active)} frames); issues {issues}")
        for row in table:
            if row["hit"] or row["ratio"] > 0:
                self.log(f"    cube {row['key']}: {row['hit']}/{row['seen']} steps {row['cams']}")
        self._go("press")

    def _next(self, o, ev):
        """Choose the next target (nearest unpicked one to the TCP), or the final press / done."""
        todo = [k for k in self.targets if k not in self.picked]
        if not todo:
            if self.final_press:
                ev.append(f"all {len(self.picked)} targets picked at step {o.step}: final press")
                self.press_min = 1.0
                self.press_tries = 0
                self._go("final")
            else:
                ev.append(f"all {len(self.picked)} targets picked at step {o.step}: done")
                self._go("done")
            return
        self.key = min(todo, key=lambda k: float(np.linalg.norm(self.tracker.pos(k) - o.p[:2])))
        self._premise_check(o, ev)

    def _premise_check(self, o, ev, after_look=False):
        k = self.key
        if self.tracker.ambiguous(k):
            br = {"step": o.step, "target": str(k), "kind": "identity merged",
                  "candidates": [str(t.key) for t in self.tracker.candidates(k)]}
            if not any(b.get("kind") == "identity merged" and b["target"] == str(k) for b in self.premise["breaks"]):
                self.premise["breaks"].append(br)
                ev.append(f"premise: target {k} identity merged with {br['candidates']}; the most likely track is used")
        unseen = self.tracker.unseen(k)
        if unseen >= LOOK_UNSEEN and not after_look:
            self.premise["breaks"].append({"step": o.step, "target": str(k), "kind": "unseen", "steps": unseen})
            self.premise["looks"] += 1
            ev.append(f"premise: target {k} unseen for {unseen} steps: look")
            self._go("look")
            return
        if not after_look:
            self.pick_empties = 0
        ev.append(f"pick {len(self.picked) + 1}/{len(self.targets)}: target {k} at "
                  f"{np.round(self.tracker.pos(k), 3).tolist()} (step {o.step})")
        self._go("pick")
        lvl = self.pick_level.get(k, 0)
        if lvl > 0:
            # this target already stalled the policy: resume the retry ladder where it stood
            self.level = lvl
            self._field_grasp = {"phase": "open"}
            ev.append(f"target {k}: retry ladder resumes at level {lvl}")

    def _update_pick(self, o, holding) -> list:
        ev = []
        k = self.key
        self.hold = self.hold + 1 if holding else 0
        tpos = self.tracker.pos(k)
        if self.hold == 0 and o.cmd_gripper > 0 and not self._lifting:
            if self._goal_xy is not None and np.linalg.norm(tpos - self._goal_xy) > REPLAN:
                self._stage = self._build()
                if self._field_grasp is None:
                    self._changed = True
            if self._field_grasp is None and self.tracker.unseen(k) < 5:
                spd = float(np.linalg.norm(self.tracker.vel(k)))
                dxy = float(np.linalg.norm(o.p[:2] - tpos))
                if not self.following and spd > FOLLOW_ON and dxy > 0.015:
                    self.following, self._still_n = True, 0
                    self._changed = True
                    ev.append(f"target {k} moves ({spd * 1000:.1f} mm/step): the field follows it at step {o.step}")
                elif self.following:
                    self.follow_steps += 1
                    self._still_n = self._still_n + 1 if (spd < FOLLOW_OFF and dxy < 0.015) else 0
                    if self._still_n >= STILL_N:
                        self.following = False
                        self._changed = True
                        ev.append(f"target {k} still under the TCP at step {o.step}: policy's turn")
            self._tcp_hist.append(o.p.copy())
            if len(self._tcp_hist) > STALL_STEPS:
                self._tcp_hist.pop(0)
            why = self._guard_due(o) if self._field_grasp is None else None
            if why is not None:
                self.guarded[k] = self.guarded.get(k, 0) + 1
                self.premise["guards"] += 1
                self.premise["breaks"].append({"step": o.step, "target": str(k), "kind": "burst guard", "why": why})
                ev.append(f"premise: {why}: rise to the watch pose")
                self._go("guard")
                return ev
            stalled = (len(self._tcp_hist) == STALL_STEPS and self._field_grasp is None and not self.following
                       and max(np.linalg.norm(q - self._tcp_hist[0]) for q in self._tcp_hist) < 0.008)
            if stalled or (self.tracker.unseen(k) >= 2 * LOOK_UNSEEN and o.p[2] > 0.15 and not self.following):
                kind = "stalled" if stalled else "unseen in pick"
                if stalled:
                    self.pick_level[k] = min(max(self.level, self.pick_level.get(k, 0)) + 1, 2 if FIELD_CONTACT else 1)
                self.premise["breaks"].append({"step": o.step, "target": str(k), "kind": kind})
                self.premise["looks"] += 1
                ev.append(f"premise: {kind} (target {k} unseen {self.tracker.unseen(k)} steps) at step {o.step}: look")
                self._go("look")
                return ev
        inside = bool(self._stage.workspace.contains(o.p))
        if o.cmd_gripper > 0:
            self.closed_seen = False
        elif o.finger <= HOLD_MIN and not self.closed_seen:
            self.closed_seen = True
            self.empty_closures += 1
            self.pick_empties += 1
            self.exits += 2
            ev.append(f"empty closure at z {o.p[2]:.3f}")
            if self.pick_empties % EMPTY_LOOK == 0:
                self.premise["breaks"].append({"step": o.step, "target": str(k), "kind": "repeated empty closures"})
                self.premise["looks"] += 1
                ev.append(f"premise: {EMPTY_LOOK} empty closures on target {k}: look from the watch pose")
                self._go("look")
                return ev
        self.hover = self.hover + 1 if (inside and o.cmd_gripper > 0) else 0
        if self.hold == HOLD_N:
            self.grasp_z = float(o.p[2])
            self.grasp_xy = o.p[:2].copy()
            d_t = float(np.linalg.norm(tpos - o.p[:2]))
            near = self.tracker.nearest(o.p[:2])
            who = ("policy", "policy at the grasp pose", "field")[self.level] if self._field_grasp is None else "field"
            rec = {"target": str(k), "step": o.step, "z": round(float(o.p[2]), 3), "by": who, "xy_err": round(d_t, 3),
                   "nearest": str(near[0]) if near else None, "nearest_d": round(near[1], 3) if near else None}
            if len(self.picks) <= len(self.picked):
                self.picks.append({"target": str(k), "grasps": []})
            self.picks[-1]["grasps"].append(rec)
            ev.append(f"holding at z {o.p[2]:.3f}: target {k} at {d_t:.3f} m, nearest cube {rec['nearest']} at "
                      f"{rec['nearest_d']} m, by {who}")
            if self.check_grasp and near is not None and near[0] != k and near[1] < WRONG_D and d_t > WRONG_D:
                self.premise["wrong_grasps"] += 1
                self.premise["breaks"].append({"step": o.step, "target": str(k), "kind": "grasped another cube",
                                               "nearest": str(near[0])})
                ev.append(f"premise: the grasped cube is {near[0]}, not the target {k}: release before lifting")
                self._wrong = True
                self._changed = True
            else:
                self._wrong = False
                self.held_key = k
                self.tracker.set_held(k, True, o.p[:2])
                self._lifting = True
                self._changed = True          # drop the policy's chunk: the field lifts the held target at once
        if self.hold >= HOLD_N and not self._wrong and self.grasp_z is not None:
            rise = float(o.p[2] - self.grasp_z)
            if rise > LIFTED and "lift_step" not in self.picks[-1]:
                self.picks[-1]["lift_step"] = o.step
                self.picked.append(k)
                ev.append(f"cube {k} lifted (rise {rise:.3f}, z {o.p[2]:.3f}) at step {o.step}: {len(self.picked)}/"
                          f"{len(self.targets)} picked")
                self._go("putdown")
                return ev
        if self.hold == 0 and self.held_key is not None:
            # slipped out before the lift: the cube stands where it was grasped
            self.tracker.set_held(self.held_key, False, self.grasp_xy if self.grasp_xy is not None else o.p[:2])
            ev.append(f"cube {self.held_key} no longer held (finger {o.finger:.3f}) before the lift")
            self.held_key = None
            self._lifting = False
        return ev

    # ------------------------------------------------------------------ primitives
    def _hold(self, o, n=6, g=None):
        g = o.cmd_gripper if g is None else g
        return {"name": "hold still", "points": [o.p.copy()] * n, "grippers": [g] * n}

    def _press_plan(self, o):
        b = self.button
        above = np.array([b[0], b[1], 0.10])
        low = np.array([b[0], b[1], PRESS_DOWN])
        start = o.p.copy()
        pts = []
        if start[2] < 0.09:
            pts += line(start, [start[0], start[1], 0.10], FAST)
            start = pts[-1]
        pts += line(start, above, FAST) + line(above, low, SLOW) + [low] * 3 + line(low, [b[0], b[1], 0.10], 0.012)
        return {"name": "push the button", "points": pts, "grippers": [-1.0] * len(pts)}

    def _free_spot(self, xy):
        others = [t.pos for t in self.tracker.tracks if not t.held]
        if all(np.linalg.norm(xy - p) >= FREE_CLEAR for p in others) and np.linalg.norm(xy - self.button[:2]) > BTN_NEAR + 0.01:
            return np.asarray(xy, dtype=float)
        best = None
        for x in np.arange(-0.30, 0.10, 0.01):
            for y in np.arange(-0.25, 0.255, 0.01):
                p = np.array([x, y])
                if np.linalg.norm(p - self.button[:2]) < BTN_NEAR + 0.01 or any(np.linalg.norm(p - q) < FREE_CLEAR for q in others):
                    continue
                d = float(np.linalg.norm(p - xy))
                if best is None or d < best[0]:
                    best = (d, p)
        return np.asarray(xy, dtype=float) if best is None else best[1]

    def _putdown_plan(self, o):
        spot = self._free_spot(self.grasp_xy if self.grasp_xy is not None else o.p[:2])
        gz = self.grasp_z if self.grasp_z is not None else GRASP_Z
        z = max(float(o.p[2]), gz + LIFT_TO)
        carry = np.array([spot[0], spot[1], z])
        low = np.array([spot[0], spot[1], gz + 0.006])
        up = np.array([spot[0], spot[1], 0.13])
        mv = line(o.p, carry, 0.012) if np.linalg.norm(o.p - carry) > 0.003 else []
        dn = line(carry, low, 0.01)
        rel = [low] * 6
        rise = line(low, up, 0.015)
        self._spot = spot
        self.picks[-1]["putdown_xy"] = np.round(spot, 3).tolist()
        return {"name": "put the cube back down", "points": mv + dn + rel + rise,
                "grippers": [-1.0] * (len(mv) + len(dn)) + [1.0] * (len(rel) + len(rise))}

    def _finish_putdown(self, o):
        k = self.key
        self.tracker.set_held(k, False, self._spot)
        self.held_key = None
        self.picks[-1]["putdown_step"] = o.step
        self.grasp_z = None
        ev = [f"cube {k} put down at {np.round(self._spot, 3).tolist()} at step {o.step}"]
        self._next(o, ev)
        return ev

    def _ladder(self, o):
        """Retry ladder: level 1 puts the open gripper at the grasp pose over the tracked target (the policy closes);
        level 2 (adaptive W_k) lets the field close there; the field then lifts as after a policy grasp."""
        st = self._field_grasp
        st["calls"] = st.get("calls", 0) + 1
        tp = self.tracker.pos(self.key)
        above = np.array([tp[0], tp[1], CUBE_TOP + APPROACH])
        grasp = np.array([tp[0], tp[1], GRASP_Z])
        name = "re-handoff at the grasp pose" if self.level == 1 else "field closes the gripper and lifts"
        if st["phase"] == "open":
            # open fully and rise to the hand-over height first (a closure right after an empty one never opened)
            omin = OPEN_MIN if np.linalg.norm(o.p[:2] - self.button[:2]) >= BTN_NEAR else BTN_OPEN_MIN
            if o.finger < omin or o.p[2] < above[2] - 0.01:
                pts = [o.p.copy()] * 2 if o.finger < omin else line(o.p, [o.p[0], o.p[1], above[2]], 0.015)[:4]
                return {"name": name, "points": pts, "grippers": [1.0] * len(pts)}
            st["phase"] = "descend"
        if st["phase"] == "descend":
            if st["calls"] > 30:
                self._field_grasp = None
                self.premise["breaks"].append({"step": o.step, "target": str(self.key), "kind": "ladder timed out"})
                self.premise["looks"] += 1
                self.events_pending.append("premise: grasp pose not reached by the ladder: look")
                self._go("look")
                pts = line(o.p, [o.p[0], o.p[1], max(o.p[2], above[2])], 0.015)
                return {"name": "rise before a look", "points": pts, "grippers": [1.0] * len(pts)}
            dxy = float(np.linalg.norm(o.p[:2] - tp))
            if dxy > (0.012 if st.get("down") else 0.005):
                st["down"] = False
                if o.p[2] < above[2] - 0.01:
                    pts = line(o.p, [o.p[0], o.p[1], above[2]], 0.015)[:4]
                else:
                    pts = line(o.p, above, 0.015)[:4]
            else:
                st["down"] = True
                pts = line(o.p, grasp, 0.010)[:4]
                if np.linalg.norm(o.p - grasp) < 0.008:
                    st["phase"] = "close" if self.level == 2 else "handback"
            return {"name": name, "points": pts, "grippers": [1.0] * len(pts)}
        if st["phase"] == "handback":
            self._field_grasp = None
            return {"name": name, "points": [grasp] * 3, "grippers": [1.0] * 3}
        st["n"] = st.get("n", 0) + 1
        if self.hold >= HOLD_N or st["n"] > 5:
            self._field_grasp = None          # holding: update() verified it and the lift follows; else an empty closure
            if self.hold >= HOLD_N:
                return self.forced_plan(o)
        return {"name": name, "points": [grasp] * 2, "grippers": [-1.0] * 2}

    def forced_plan(self, o):
        """Field primitives of the current stage (None in a pick stage hands the step to the policy)."""
        if self.name == "watch0":
            return self._hold(o, 1, 1.0)
        if self.name in ("press", "final"):
            if self._press_counted():
                if self.name == "press":
                    self._go("watch")
                    pts = line(o.p, WATCH, FAST)
                    return {"name": "move to the watch pose", "points": pts, "grippers": [1.0] * len(pts)}
                self._go("done")
                return self._hold(o, 4, 1.0)
            if self.press_min < PRESS_NEAR:
                which = "first" if self.name == "press" else "final"
                self.pressed.append(which)
                self.press_log.append({"press": which, "step": o.step, "z": round(self.press_min, 4),
                                       "by": "field (assumed: pushed below PRESS_NEAR, not repeated)"})
                self.log(f"  step {o.step}: {which} push reached {self.press_min:.4f}: counted, not repeated")
                return self.forced_plan(o)
            if self.name == "press" and self.press_tries == 0:
                waited = o.step - (self.bound_step or 0)
                moving = self.tracker.moving(o.step, PRESS_QUIET)
                if (waited < PRESS_MIN_WAIT or moving) and waited < self.press_wait:
                    if np.linalg.norm(o.p - WATCH) > 0.01 and o.p[2] < WATCH[2] - 0.01:
                        pts = line(o.p, WATCH, FAST)[:4]
                        return {"name": "wait for the cubes to settle", "points": pts, "grippers": [1.0] * len(pts)}
                    return self._hold(o, 2, 1.0)
            self.press_tries += 1
            if self.press_tries > 3:
                self.log(f"  {self.name}: press not registered after 3 pushes: giving up")
                self.pressed.append("first" if self.name == "press" else "final")
                return self.forced_plan(o)
            return self._press_plan(o)
        if self.name in ("watch", "look", "guard"):
            if np.linalg.norm(o.p - WATCH) > 0.01:
                pts = line(o.p, WATCH, FAST)
                return {"name": "move to the watch pose", "points": pts, "grippers": [1.0] * len(pts)}
            return self._hold(o, 2, 1.0)
        if self.name == "putdown":
            if self._pd is None:
                self._pd = "running"
                return self._putdown_plan(o)
            self._pd = None
            self.events_pending += self._finish_putdown(o)
            return self.forced_plan(o)
        if self.name == "done":
            return self._hold(o, 8, 1.0)
        # pick stage
        if self._wrong and self.hold > 0:
            self._wrong = False
            up = o.p + [0, 0, 0.05]
            pts = [o.p.copy()] * 4 + line(o.p, up, 0.012)
            self.exits += 2
            return {"name": "release a cube that is not the target", "points": pts, "grippers": [1.0] * len(pts)}
        if self._lifting and self.hold >= HOLD_N and self.grasp_z is not None:
            top = np.array([o.p[0], o.p[1], self.grasp_z + LIFT_TO])
            pts = line(o.p, top, LIFT_STEP)[:4] or [top]
            return {"name": "lift the held cube", "points": pts, "grippers": [-1.0] * len(pts)}
        if self._field_grasp is not None:
            return self._ladder(o)
        if self.following and self.hold == 0:
            tp = self.tracker.pos(self.key) + self.tracker.vel(self.key) * 3
            aim = np.array([tp[0], tp[1], FOLLOW_Z])
            start = o.p.copy()
            pts = []
            if start[2] < FOLLOW_Z - 0.01 and np.linalg.norm(start[:2] - tp) > 0.03:
                pts += line(start, [start[0], start[1], FOLLOW_Z], 0.015)
                start = pts[-1]
            pts += line(start, aim, FAST)
            pts = (pts + [aim] * 3)[:3]
            return {"name": "follow the moving target cube", "points": pts, "grippers": [1.0] * len(pts)}
        if self.hold > 0:
            return None
        if self.exits < (2 if self.level == 0 else 1) and self.hover < HOVER_MAX:
            return None
        self.exits, self.hover = 0, 0
        self.level = min(self.level + 1, 2 if FIELD_CONTACT else 1)
        self._field_grasp = {"phase": "open"}
        return self._ladder(o)
