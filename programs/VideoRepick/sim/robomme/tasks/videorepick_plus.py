"""Task field for RoboMME-Plus VideoRepick (COMPASS2): pick up and put down the object the video picked, N times, among
identical objects that wander, then press the button.

What Plus changes against the original task (released demonstrations, work/ana/; no Plus task code read):
  - 6-10 identical objects of one colour (open cylinder arcs, 5-point stars; 3.6 cm, top 0.041 m) instead of 3-15 cubes;
  - conditioning video of ~940 frames: the robot picks one object and puts it back down (frames ~75-145), then holds at
    TCP (0, 0, 0.2) while EVERY object wanders (~3.6 mm/frame) to frame ~815 (easy) or ~60 control steps into the
    execution (medium, hard);
  - an object just put down may slide away fast (easy demonstration: ~15 cm right after the first put-down) and lie
    on its side afterwards (top 0.035 m);
  - "pick up and place down the same object twice, finally press the button to stop"; a pillar (hard) and moving
    pink light patches (medium); step limits 859-1025.

Compiled before control (plus_run_vr.py): the object tracker (tasks/plus_objects.py) has followed every object through
the video and knows the picked one (tools/videorepick/plus_vr_video.py); it is handed to this field, so identities
continue without a gap. N comes from the instruction.

Stages (field state z = (k, m)); the policy acts only in the pick stages:
  watch    hold at the start pose (the wrist camera sees the whole table) until the objects have been still QUIET steps
           (or until the step budget needs the picks to start)
  pick_i   target potential APPROACH above the TRACKED target (moved with it; the remaining plan is dropped when it moved
           REPLAN), bumps on every other object, the button and a pillar; W_k a cylinder in which the policy grasps and
           lifts. Gripper term: the gripper may close only with the TCP low over the target and no other object as
           near (a pickup of another object fails the episode). Retry ladder (re-handoff at the grasp pose, then the
           field closes and lifts). A hold that is not rising after LIFT_WAIT steps is lifted by the field.
  putdown_i field primitive, as in the demonstrations: lower the held object back to the table where it was grasped,
           open, rise; the cycle counts once the gripper is open above RELEASE_Z
  press    field primitive with an empty policy workspace: closed gripper over the button cap, slow descent until the
           episode ends (repeated a little off-centre if it does not)
  look     premise break (target unseen LOOK_UNSEEN steps, or TCP stalled): back to the watch pose until seen
Premises checked every step without model calls: the target is seen; its identity is not merged with another track;
the detector's object count agrees with the tracks; the held object is the target (gripper term). Uncertainty
principle: a premise the field cannot resolve itself (identity merged, target lost after looks, count self-check
failed, two failed grasps on the target) is a look-and-answer model call (`look`, the runner's tools/videorepick/
vr_look.py: key frames + the current frame with the candidates numbered + a blend), reused until a premise changes;
later field grasps change their approach instead of repeating an identical attempt.
"""
from __future__ import annotations

import numpy as np

from field import Bump, Stage, Workspace
from tasks.common import FIELD_CONTACT

OBJ_TOP = 0.041             # object top (demonstrations 0.040-0.041; RoboMME cubes 0.042)
OBJ_HALF = 0.019            # object half width (3.6-4 cm)
APPROACH = 0.05             # hand-over height above the object top
BUMP_MARGIN = 0.010         # objects stand 3-4 cm apart (centre to centre): small bumps
GRASP_Z = 0.025             # TCP height of the field's grasp (demonstrations: grasps close at 0.019-0.032)
CLOSE_XY = 0.025            # the gripper may close only with the TCP this close to the target (xy)...
CLOSE_Z = 0.070             # ... and this low
CLOSE_SEP = 0.012           # ... and every other object at least this much farther than the target
HOLD_MIN, HOLD_MAX = 0.003, 0.034
OPEN_MIN = 0.036
LIFT_RISE = 0.045           # rise after the grasp counted as a pickup (the evaluator needs the object centre > 0.05 m)
LIFT_WAIT = 30              # steps of a hold without that rise before the field lifts
RELEASE_Z = 0.07            # TCP height with open fingers after which a put-down counts (evaluator: TCP > 0.05 m)
HOVER_MAX = 80
REPLAN = 0.015
FAST = 0.02
QUIET = 15                  # steps without object motion = still
LOOK_UNSEEN = 25
LOOK_MAX = 40
PRESS_PROMPT = "press the button to stop"
LOOKS_UNSEEN_MAX = 2        # looks in a row that do not find the target: then pick at the belief (the policy sees more)
STALL_STEPS = 40
FOLLOW_ON = 0.0015          # m/step: a target faster than this is moving (the gripper may not close on it)
PRESS_FLOOR = 0.030         # TCP height the press primitive pushes down to (demonstrations: the press registers at
                            # TCP z 0.039-0.043 while descending)
PRESS_SLOW = 0.005
RESERVE_CYCLE = 170         # steps one pick + put-down cycle needs in the budget (watch ends early enough)
RESERVE_PRESS = 60
PICK_PROMPT = "pick up the {c} cube and place it on the target, repeating this action {n} times, then press the button to stop"
PICK_PROMPT_1 = "pick up the {c} cube and place it on the target, then press the button to stop"
WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}


def line(a, b, step=0.012):
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = max(int(np.ceil(np.linalg.norm(b - a) / step)), 1)
    return [a + (b - a) * k / n for k in range(1, n + 1)]


def colour_word(hue):
    """Colour name of a hue in degrees (for the policy prompt)."""
    if hue is None:
        return "green"
    h = hue % 360
    for lo, hi, w in ((15, 45, "orange"), (45, 75, "yellow"), (75, 165, "green"), (165, 200, "cyan"), (200, 255, "blue"),
                      (255, 290, "purple"), (290, 345, "pink")):
        if lo <= h < hi:
            return w
    return "red"


class VideoRepickPlusField:
    """Task field of RoboMME-Plus VideoRepick (see the module docstring).

    Args:
        tracker: ObjectTracker that followed the objects through the video (continues every step).
        target: Tracker key of the object the video picked.
        repeat: N, the pick / put-down cycles to do.
        instruction: The task instruction.
        home: TCP position at the start of control (the watch pose).
        button: (x, y) of the button cap, or None.
        pillars: (xy, radius, top, ...) of tall objects standing on the table.
        step_limit: Control step limit of the episode.
        log, trace: Optional callables (event lines, per-step dicts).
        resolve: Optional callable(field, key, candidate keys) -> chosen key or None (legacy form of `look`).
        look: Optional callable(field, obs, reason, candidate keys) -> chosen key or None: the look-and-answer model
            call (reasons: "identity merged", "lost", "count", "verify").
        colour: Colour word of the objects (stage prompt).
        prompt: "pickx" (PickXtimes training wording with the colour, default) or "task" (the instruction).
    """

    def __init__(self, tracker, target, repeat, instruction, home, button=None, pillars=(), step_limit=None, log=None,
                 trace=None, resolve=None, colour="green", prompt="pickx", quiet=QUIET, wait_max=None, look=None,
                 force_look=None, look_switch=False):
        self.tracker = tracker
        self.target = target
        self.N = int(repeat)
        self.instruction = instruction
        self.home = np.asarray(home, dtype=float).copy()
        self.button = None if button is None else np.asarray(button, dtype=float)[:2]
        self.pillars = [(np.asarray(p[0], float)[:2], float(p[1]), float(p[2])) for p in pillars]
        self.step_limit = step_limit or 1300
        self.log = log or (lambda m: None)
        self.trace = trace
        self.look = look or ((lambda f, o, why, c: resolve(f, f.target, c)) if resolve is not None else None)
        self.resolved = {}
        self.triggers = {}              # uncertainty triggers fired: reason -> count (answers in self.premise["looks_model"])
        self.attempts = 0               # failed grasps on the current target in this cycle
        self.verified = set()           # cycles in which the target was re-verified after failed grasps
        self._dets_n = []
        self.force_look = force_look    # test only: a look of this reason at the first pick premise
        self.look_switch = look_switch  # a disagreeing model answer replaces the tracker's target (off: check only)
        self.colour = colour
        n = WORDS.get(self.N, str(self.N))
        self.pick_prompt = (instruction if prompt == "task" else
                            (PICK_PROMPT.format(c=colour, n=n) if self.N > 1 else PICK_PROMPT_1.format(c=colour)))
        self.quiet = quiet
        self.wait_max = wait_max
        self.tracker.log = self.log
        # object geometry measured by the tracker on the first frame (defaults: the demonstrations' objects)
        top = float(getattr(tracker, "obj_top", OBJ_TOP) or OBJ_TOP)
        self.obj_top = float(np.clip(top, 0.02, 0.10))
        a1 = getattr(tracker, "a1", None) or {}
        side = float(np.sqrt(min(a1.values()))) if a1 else 2 * OBJ_HALF
        self.obj_half = float(np.clip(side / 2, OBJ_HALF, 0.04))       # larger objects get larger bumps
        self.g_z = float(np.clip(self.obj_top - 0.016, 0.015, 0.06))
        self.close_z = max(CLOSE_Z, self.obj_top + 0.03)
        # state
        self.name = "watch"
        self.count = 0
        self.cycles = []                # per cycle: grasps, lift step, put-down step / spot
        self.premise = {"looks": 0, "look_steps": 0, "breaks": [], "blocked_closures": 0}
        self.held = False
        self.hold = self.hover = self.carry = 0
        self.level = self.exits = 0
        self.was_inside = False
        self.closed_seen = False
        self.empty_closures = 0
        self.grasp_z = self.grasp_xy = None
        self.max_rise = 0.0
        self._field_grasp = None
        self._changed = False
        self._goal_xy = None
        self.watch_since = None
        self.look_since = None
        self.failed_looks = 0
        self.stalls = 0
        self._tcp_hist = []
        self._pd = None                 # put-down primitive state
        self._press = None              # press primitive state
        self.press_tries = 0
        self.events_pending = []
        self.kept = []
        self.ep = None              # the running episode (set by the runner): orientation term of the stages
        self._home_quat = None
        self._stage = self._build()

    # ------------------------------------------------------------------ helpers
    def _obj_bumps(self, skip=None):
        out = []
        for t in self.tracker.tracks:
            if t.key == skip or t.held:
                continue
            h = self.obj_half + BUMP_MARGIN
            out.append(Bump(f"object{t.key}", np.array([t.pos[0], t.pos[1], self.obj_top / 2]),
                            np.array([h, h, self.obj_top / 2 + 0.035])))
        return out

    def _scene_bumps(self):
        out = []
        if self.button is not None:
            out.append(Bump("button", np.array([self.button[0], self.button[1], 0.02]), np.array([0.05, 0.05, 0.06])))
        for k, (c, r, top) in enumerate(self.pillars):
            out.append(Bump(f"pillar{k}", np.array([c[0], c[1], top / 2]), np.array([r + 0.02, r + 0.02, top / 2 + 0.05])))
        return out

    def _build(self) -> Stage:
        if self.name == "pick":
            t = self.tracker.pos(self.target)
            goal = np.array([t[0], t[1], self.obj_top + APPROACH])
            self._goal_xy = goal[:2].copy()
            return Stage(f"pick{self.count}", goal, [0.06] * 3, Workspace(goal, 0.05, 0.30, guard=0.5),
                         self._obj_bumps(skip=self.target) + self._scene_bumps(), prompt=self.pick_prompt, gripper=1.0,
                         transit_z=0.20)
        goal = self.home.copy()
        if self.name == "press" and self.button is None:
            # no button found: the policy presses it (whole table, its own gripper)
            return Stage("press", goal, [1.0] * 3, Workspace(goal, 3.0, 3.0), [], prompt=PRESS_PROMPT, gripper=None)
        return Stage(self.name, goal, [0.06] * 3, Workspace(goal, 0.05, 0.45), [], prompt=self.pick_prompt, gripper=1.0)

    def _go(self, name):
        self.name, self._changed = name, True
        self.hover = self.carry = 0
        self.level = self.exits = 0
        self.was_inside = self.closed_seen = False
        self._field_grasp = None
        self._tcp_hist = []
        if name == "pick":
            self.max_rise = 0.0
        if name == "watch":
            self.watch_since = None
        if name == "look":
            self.look_since = None
        self._stage = self._build()

    def stage(self) -> Stage:
        return self._stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def ledger(self) -> dict:
        return {"stage": self._stage.name, "target": str(self.target), "count": self.count, "repeat": self.N,
                "cycles": self.cycles, "premise": self.premise, "empty_closures": self.empty_closures,
                "ladder_level": self.level, "press_tries": self.press_tries, "triggers": self.triggers,
                "tracker": self.tracker.summary()}

    def _trace(self, o, extra=None):
        if self.trace is None:
            return
        d = {"step": o.step, "stage": self.name, "count": self.count, "tcp": np.round(o.p, 3).tolist(),
             "finger": round(float(o.finger), 4), "tpos": np.round(self.tracker.pos(self.target), 3).tolist(),
             "tmiss": self.tracker.unseen(self.target), "tcands": [str(t.key) for t in self.tracker.candidates(self.target)]}
        if o.step % 5 == 0:
            d["tracks"] = self.tracker.snapshot()
        d.update(extra or {})
        self.trace(d)

    def _cycle(self):
        while len(self.cycles) <= self.count:
            self.cycles.append({"grasps": []})
        return self.cycles[self.count]

    def remaining(self, o) -> int:
        return int(self.step_limit) - int(o.step)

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

    def _close_ok(self, o) -> bool:
        """The gripper may close: TCP low over the target, no other object about as near, target not moving fast."""
        tp = self.tracker.pos(self.target)
        d = float(np.linalg.norm(o.p[:2] - tp))
        if d > CLOSE_XY or o.p[2] > self.close_z:
            return False
        others = [float(np.linalg.norm(o.p[:2] - t.pos)) for t in self.tracker.tracks if t.key != self.target and not t.held]
        return not others or min(others) > d + CLOSE_SEP

    def gripper(self, o, cmd):
        """Gripper term: in a pick stage the gripper closes only over the target (a pickup of any other object fails
        the episode); after a release in the put-down it stays open."""
        if self.name == "pick" and cmd < 0 and self.hold == 0 and self._field_grasp is None and o.cmd_gripper > 0:
            if not self._close_ok(o):
                self.premise["blocked_closures"] += 1
                return 1.0
        return cmd

    def _holding(self, o) -> bool:
        return o.cmd_gripper < 0 and HOLD_MIN < o.finger < HOLD_MAX

    def _orient(self):
        """Orientation term: the pick stage keeps the orientation the policy gives the gripper (corrections do not turn
        it back to the home orientation); a field grasp turns it onto the object's edges; other stages turn home."""
        ep = self.ep
        if ep is None:
            return
        if self._home_quat is None:
            self._home_quat = ep.home_quat.copy()
        q = (self._field_grasp or {}).get("quat")
        if q is not None:
            ep.home_quat, ep.restore_orientation = q, True
        else:
            ep.home_quat, ep.restore_orientation = self._home_quat, self.name != "pick"

    def _grasp_quat(self, o):
        """Gripper orientation for a field grasp: the current one turned about z so the fingers close across the target's
        edges seen by the wrist camera (None: keep the current orientation)."""
        from tasks.plus_objects import top_yaw
        if self.ep is None:
            return None
        geo = getattr(self.tracker, "geo", None)
        a = top_yaw(o, self.tracker.pos(self.target), self.tracker.hue, sat_min=getattr(self.tracker, "sat_min", 0.25),
                    z_hi=geo[0] if geo else 0.065)
        if a is None:
            return None
        q = self.ep.kin.fk_pose(o.q)[1]
        w, x, y, z = q
        ry = np.array([2 * (x * y - z * w), 1 - 2 * (x * x + z * z)])      # fingers' closing axis (tcp y) in xy
        phi = np.rad2deg(np.arctan2(ry[1], ry[0]))
        extra = 0.0 if self.attempts < 3 else (20.0 if self.attempts % 2 else -20.0)   # a changed approach
        turn = (a + extra - phi + 45.0) % 90.0 - 45.0
        self.events_pending.append(f"field grasp: object edges at {a:.0f} deg, fingers at {phi:.0f} deg: turn {turn:.0f} deg")
        if abs(turn) < 6.0:
            return None
        t = np.deg2rad(turn)
        qz = np.array([np.cos(t / 2), 0.0, 0.0, np.sin(t / 2)])
        a1, b1 = qz, q
        return np.array([a1[0] * b1[0] - a1[1] * b1[1] - a1[2] * b1[2] - a1[3] * b1[3],
                         a1[0] * b1[1] + a1[1] * b1[0] + a1[2] * b1[3] - a1[3] * b1[2],
                         a1[0] * b1[2] - a1[1] * b1[3] + a1[2] * b1[0] + a1[3] * b1[1],
                         a1[0] * b1[3] + a1[1] * b1[2] - a1[2] * b1[1] + a1[3] * b1[0]])

    def update(self, o) -> list:
        ev, self.events_pending = self.events_pending, []
        n0 = len(self.tracker.events)
        self.tracker.observe(o, tcp=o.p, held_key=self.target if self.held else None)
        ev += self.tracker.events[n0:]
        if self.name in ("watch", "look") and self.tracker.n_dets:
            self._dets_n.append(self.tracker.n_dets[-1])
            self._dets_n = self._dets_n[-20:]
        if self.name == "watch":
            if self.watch_since is None:
                self.watch_since = o.step
            still = not self.tracker.moving(o.step, self.quiet) and o.step - self.watch_since >= 5
            latest = self.remaining(o) <= self.N * RESERVE_CYCLE + RESERVE_PRESS
            if self.wait_max is not None and o.step >= self.wait_max:
                latest = True
            if still or latest:
                ev.append(f"objects {'still' if still else 'still moving (step budget)'} at step {o.step}: pick "
                          f"(last motion {self.tracker.last_motion}; target {self.target} at "
                          f"{np.round(self.tracker.pos(self.target), 3).tolist()})")
                self._premise_check(o, ev)
        elif self.name == "look":
            if self.look_since is None:
                self.look_since = o.step
            self.premise["look_steps"] += 1
            seen = self.tracker.unseen(self.target) == 0
            if (seen and o.step - self.look_since >= 6) or o.step - self.look_since >= LOOK_MAX:
                self.failed_looks = 0 if seen else self.failed_looks + 1
                ev.append(f"look ended at step {o.step}: target {'seen' if seen else 'not seen'} at "
                          f"{np.round(self.tracker.pos(self.target), 3).tolist()}")
                if not seen and self.failed_looks >= LOOKS_UNSEEN_MAX:
                    # the looks did not find it: the target is lost; the model answers from the key frames
                    self.premise["breaks"].append({"step": o.step, "kind": "lost", "steps": self.tracker.unseen(self.target)})
                    cands = self._near_cands(self.tracker.pos(self.target), seen_only=True)
                    if len(cands) > 1:
                        self._ask(o, ev, "lost", cands)
                self._go("pick")
        elif self.name == "pick":
            ev += self._update_pick(o)
        elif self.name == "putdown":
            ev += self._update_putdown(o)
        if o.step % 3 == 0 and getattr(o, "rgb", None) is not None:
            self.kept.append((o.step, {"rgb": o.rgb, "wrist": getattr(o, "wrist", None), "extrinsic": o.extrinsic,
                                       "wrist_extrinsic": getattr(o, "wrist_extrinsic", None),
                                       "wrist_intrinsics": getattr(o, "wrist_K", None)}, self.tracker.snapshot()))
            if len(self.kept) > 100:
                self.kept.pop(0)
        self._trace(o)
        self._orient()
        return ev

    def _ask(self, o, ev, reason, cands):
        """Look-and-answer call (once per reason and candidate set until a premise changes); applies the answer."""
        self.triggers[reason] = self.triggers.get(reason, 0) + 1
        sig = (reason, frozenset(map(str, cands)), self.count)
        if self.look is None or sig in self.resolved:
            return None
        choice = None
        try:
            choice = self.look(self, o, reason, cands)
        except Exception as exc:          # the call must never stop the episode
            ev.append(f"look ({reason}) failed: {exc!r}")
        self.resolved[sig] = choice
        self.premise.setdefault("looks_model", []).append({"step": o.step, "reason": reason, "target": str(self.target),
                                                          "candidates": [str(c) for c in cands],
                                                          "answer": None if choice is None else str(choice)})
        if choice is not None and choice in self.tracker.by_key:
            if choice != self.target and self.look_switch:
                ev.append(f"look ({reason}): the target is the object tracked as {choice} (was {self.target})")
                self.target = choice
            elif choice != self.target:
                # the tracker leads, the model only checks: re-identifying look-alike objects after they moved, the
                # model's disagreeing answers were wrong (original-RoboMME injection runs, ground truth offline)
                self.premise["looks_model"][-1]["disagree"] = True
                ev.append(f"look ({reason}): the model answers {choice}, the tracker keeps {self.target}")
            else:
                ev.append(f"look ({reason}): the model confirms target {choice}")
        return choice

    def _premise_check(self, o, ev):
        """Premises of a pick, without model calls while the evidence is clear: the target's identity is not merged,
        the detector's object count agrees with the tracks (watch pose), the target is seen. A failed premise the
        field cannot resolve itself is a look-and-answer call."""
        k = self.target
        if self.force_look:
            reason, self.force_look = self.force_look, None
            self._ask(o, ev, reason, self._near_cands(self.tracker.pos(k)))
        if self.tracker.ambiguous(k):
            cands = [k] + [t.key for t in self.tracker.candidates(k) if t.key != k]    # the tool's answer first
            ev.append(f"premise: target {k} identity merged with {cands}")
            self.premise["breaks"].append({"step": o.step, "kind": "identity merged", "candidates": [str(c) for c in cands]})
            self._ask(o, ev, "identity merged", cands)
            for t in self.tracker.tracks:
                t.ident = {t.key}
        elif self._count_off():
            n = len([t for t in self.tracker.tracks if not t.held])
            ev.append(f"premise: the detector sees {np.median(self._dets_n[-6:]):.0f} objects, the tracker has {n}")
            self.premise["breaks"].append({"step": o.step, "kind": "count", "dets": self._dets_n[-6:], "tracks": n})
            self._ask(o, ev, "count", self._near_cands(self.tracker.pos(self.target)))
        k = self.target
        if self.tracker.unseen(k) >= LOOK_UNSEEN and self.failed_looks < LOOKS_UNSEEN_MAX:
            self.premise["breaks"].append({"step": o.step, "kind": "unseen", "steps": self.tracker.unseen(k)})
            self.premise["looks"] += 1
            ev.append(f"premise: target {k} unseen for {self.tracker.unseen(k)} steps: look")
            self._go("look")
            return
        if self.tracker.unseen(k) >= LOOK_UNSEEN:
            # looks did not find it: the target is lost; the model answers from the key frames
            self.premise["breaks"].append({"step": o.step, "kind": "lost", "steps": self.tracker.unseen(k)})
            cands = self._near_cands(self.tracker.pos(k), seen_only=True)
            if len(cands) > 1:
                self._ask(o, ev, "lost", cands)
        self._go("pick")

    def _near_cands(self, xy, n=6, seen_only=False):
        """The target first, then the tracks nearest its believed position (seen ones only if asked)."""
        ts = [t for t in self.tracker.tracks if not t.held and t.key != self.target and (not seen_only or t.miss == 0)]
        ts.sort(key=lambda t: float(np.linalg.norm(t.pos - np.asarray(xy)[:2])))
        return [self.target] + [t.key for t in ts[:n - 1]]

    def _count_off(self) -> bool:
        """Self-check at the watch pose: over the last steps the detector sees clearly fewer or more objects than the
        tracker follows (a merged blob, an object lost, a detection that is not an object)."""
        if len(self._dets_n) < 6:
            return False
        n = len([t for t in self.tracker.tracks if not t.held])
        m = float(np.median(self._dets_n[-6:]))
        return abs(m - n) >= max(2, 0.25 * n)

    def _update_pick(self, o) -> list:
        ev = []
        k = self.target
        holding = self._holding(o)
        self.hold = self.hold + 1 if holding else 0
        tpos = self.tracker.pos(k)
        if self.hold == 0 and o.cmd_gripper > 0:
            if self._goal_xy is not None and np.linalg.norm(tpos - self._goal_xy) > REPLAN:
                self._stage = self._build()
                if self._field_grasp is None:
                    self._changed = True
            self._tcp_hist.append(o.p.copy())
            if len(self._tcp_hist) > STALL_STEPS:
                self._tcp_hist.pop(0)
            stalled = (len(self._tcp_hist) == STALL_STEPS and self._field_grasp is None
                       and np.linalg.norm(self._tcp_hist[-1] - self._tcp_hist[0]) < 0.005
                       and max(np.linalg.norm(q - self._tcp_hist[0]) for q in self._tcp_hist) < 0.008)
            if self.tracker.unseen(k) == 0:
                self.failed_looks = 0
            if stalled and self.stalls >= 1 and self.tracker.unseen(k) == 0:
                # the policy stalls again over a seen target: the ladder's field grasp instead of another look
                self.stalls += 1
                self.premise["breaks"].append({"step": o.step, "kind": "stalled again: field grasp"})
                ev.append("premise: TCP stalled again in the pick stage: field grasp")
                self._tcp_hist = []
                self.level = 2 if FIELD_CONTACT else 1
                self._field_grasp = {"phase": "descend"}
                return ev
            if stalled:
                self.stalls += 1
            if stalled or (self.tracker.unseen(k) >= 2 * LOOK_UNSEEN and self.failed_looks < LOOKS_UNSEEN_MAX):
                kind = "stalled" if stalled else "unseen in pick"
                self.premise["breaks"].append({"step": o.step, "kind": kind, "steps": self.tracker.unseen(k)})
                self.premise["looks"] += 1
                ev.append(f"premise: {'TCP stalled' if stalled else f'target unseen for {self.tracker.unseen(k)} steps'} "
                          f"in the pick stage: look")
                self._go("look")
                return ev
        inside = bool(self._stage.workspace.contains(o.p))
        if o.cmd_gripper > 0:
            self.closed_seen = False
        elif o.finger <= HOLD_MIN and not self.closed_seen:
            self.closed_seen = True
            self.empty_closures += 1
            self.exits += 2
            ev.append(f"empty closure at z {o.p[2]:.3f}")
            ev += self._failed_attempt(o)
        self.hover = self.hover + 1 if (inside and o.cmd_gripper > 0) else 0
        if self.hold == 3 and not self.held:
            self.grasp_z, self.grasp_xy = float(o.p[2]), o.p[:2].copy()
            near, dn = self.tracker.nearest(o.p[:2])
            who = ("policy", "policy at the grasp pose", "field")[self.level] if self._field_grasp is None else "field"
            self._cycle()["grasps"].append({"step": o.step, "z": round(float(o.p[2]), 3), "by": who,
                                            "xy_err": round(float(np.linalg.norm(tpos - o.p[:2])), 3),
                                            "nearest": str(near), "nearest_d": round(dn, 3)})
            ev.append(f"holding at z {o.p[2]:.3f}: target {k} at {np.linalg.norm(tpos - o.p[:2]):.3f} m, nearest {near} "
                      f"at {dn:.3f} m, by {who}")
            self.held = True
            self.tracker.set_held(k, True, o.p[:2])
            self.carry = 0
        if self.held and self.hold >= 3:
            rise = float(o.p[2] - self.grasp_z)
            self.max_rise = max(self.max_rise, rise)
            self.carry += 1
            if rise > LIFT_RISE:
                self._cycle()["lift_step"] = o.step
                ev.append(f"object {k} lifted (rise {rise:.3f}, z {o.p[2]:.3f}) at step {o.step}: put it down")
                self._go("putdown")
                self._pd = None
                return ev
        if self.hold == 0 and self.held:
            self.held = False
            self.tracker.set_held(k, False, o.p[:2], step=o.step)
            ev.append(f"object {k} no longer held (finger {o.finger:.3f}) before the lift")
            ev += self._failed_attempt(o)
        return ev

    def _failed_attempt(self, o) -> list:
        """A failed grasp on the target. After two: re-verify the target itself (look-and-answer) once per cycle; later
        field grasps change their approach (yaw offset, lower grasp) instead of repeating an identical attempt."""
        ev = []
        self.attempts += 1
        if self.attempts >= 2 and self.count not in self.verified:
            self.verified.add(self.count)
            self.premise["breaks"].append({"step": o.step, "kind": "verify", "attempts": self.attempts})
            ev.append(f"premise: {self.attempts} failed grasps on target {self.target}: verify the target")
            self._ask(o, ev, "verify", self._near_cands(self.tracker.pos(self.target)))
            self._stage, self._changed = self._build(), True
        return ev

    def _update_putdown(self, o) -> list:
        ev = []
        st = self._pd
        if st is None:
            return ev
        if self.held and o.cmd_gripper > 0 and o.finger > HOLD_MAX:
            self.held = False
            self.tracker.set_held(self.target, False, o.p[:2], step=o.step)
            st["released"] = o.step
            ev.append(f"object {self.target} released at {np.round(o.p, 3).tolist()} (step {o.step})")
        if not self.held and st.get("released") is not None and o.finger > OPEN_MIN and o.p[2] > RELEASE_Z:
            c = self._cycle()
            c["putdown_step"] = o.step
            c["putdown_xy"] = np.round(st["spot"], 3).tolist()
            self.count += 1
            self.stalls = 0
            self.attempts = 0
            ev.append(f"put down (count {self.count}/{self.N}) at step {o.step}")
            self.hold = 0
            self.grasp_z = None
            self._pd = None
            if self.count >= self.N:
                self._go("press")
            else:
                self._premise_check(o, ev)
        return ev

    # ------------------------------------------------------------------ primitives
    def _hold_plan(self, o, n=4, g=1.0):
        return {"name": "hold still", "points": [o.p.copy()] * n, "grippers": [g] * n}

    def _putdown_plan(self, o):
        """Lower the held object back where it was grasped (the demonstrations' put-down), open, rise."""
        spot = self.grasp_xy.copy() if self.grasp_xy is not None else o.p[:2].copy()
        gz = self.grasp_z if self.grasp_z is not None else self.g_z
        carry = np.array([spot[0], spot[1], max(float(o.p[2]), gz + 0.05)])
        low = np.array([spot[0], spot[1], gz + 0.004])
        up = np.array([spot[0], spot[1], 0.13])
        mv = line(o.p, carry, 0.012)
        dn = line(carry, low, 0.008)
        rel = [low] * 5
        rise = line(low, up, 0.012)
        self._pd = {"spot": spot, "released": None}
        return {"name": "put the object down where it was picked up", "points": mv + dn + rel + rise,
                "grippers": [-1.0] * (len(mv) + len(dn)) + [1.0] * (len(rel) + len(rise))}

    def _press_plan(self, o):
        b = self.button
        off = [(0, 0), (-0.008, 0), (0.008, 0), (0, 0.008), (0, -0.008)][self.press_tries % 5]
        x, y = b[0] + off[0], b[1] + off[1]
        start = o.p.copy()
        pts = []
        if start[2] < 0.10:
            pts += line(start, [start[0], start[1], 0.11], FAST)
            start = pts[-1]
        above = np.array([x, y, 0.09])
        low = np.array([x, y, PRESS_FLOOR])
        pts += line(start, above, FAST) + line(above, low, PRESS_SLOW) + [low] * 4 + line(low, [x, y, 0.09], 0.012)
        self.press_tries += 1
        return {"name": "push the button", "points": pts, "grippers": [-1.0] * len(pts)}

    def _follow_grasp(self, o, level):
        """Ladder primitive: short descents re-aimed at the tracked target; level 1 hands back at the grasp pose,
        level 2 closes and lifts."""
        k = self.target
        st = self._field_grasp
        tp = self.tracker.pos(k)
        # watchdog: an orientation the arm cannot reach (IK fails, the TCP stays) is dropped; no progress at all ends
        # the field grasp (the policy has the step again)
        turning = st.pop("turning", False)
        if st.get("last_p") is not None and np.linalg.norm(o.p - st["last_p"]) < 0.002 and not turning:
            st["still"] = st.get("still", 0) + 1
        else:
            st["still"] = 0
        st["last_p"] = o.p.copy()
        if st["still"] >= 3 and st.get("quat") is not None:
            st["quat"], st["still"] = None, 0
            self.events_pending.append("field grasp: the turned orientation is not reachable: keep the current one")
            self._orient()
        elif st["still"] >= 6 and st["phase"] in ("descend", "handback"):
            self._field_grasp = None
            self.level = 0
            self.events_pending.append("field grasp: no progress: back to the policy")
            return self._hold_plan(o, 2, 1.0)
        if st["phase"] == "descend":
            if "quat" not in st and o.p[2] < self.obj_top + APPROACH + 0.03 and np.linalg.norm(o.p[:2] - tp) < 0.02:
                st["quat"] = self._grasp_quat(o)       # above the object: the wrist camera sees its top
                self._orient()
            above = np.array([tp[0], tp[1], self.obj_top + APPROACH])
            grasp = np.array([tp[0], tp[1], max(0.012, self.g_z - (0.004 if self.attempts >= 3 else 0.0))])
            if st.get("quat") is not None and st.get("turned", 0) < 30:
                qn = self.ep.kin.fk_pose(o.q)[1]
                if 2 * np.arccos(min(1.0, abs(float(np.dot(qn, st["quat"]))))) > np.deg2rad(4):
                    st["turned"] = st.get("turned", 0) + 4          # turn above the object before going down
                    st["turning"] = True
                    pts = [above.copy()] * 4
                    return {"name": "field closes the gripper and lifts" if level == 2 else "re-handoff at the grasp pose",
                            "points": pts, "grippers": [1.0] * 4}
            if o.p[2] > above[2] + 0.01 and np.linalg.norm(o.p[:2] - tp) > 0.02:
                pts = line(o.p, above, 0.015)[:4]
            else:
                pts = line(o.p, grasp, 0.010)[:4]
                if np.linalg.norm(o.p - grasp) < 0.012:
                    st["phase"] = "close" if level == 2 else "handback"
            return {"name": "re-handoff at the grasp pose" if level == 1 else "field closes the gripper and lifts",
                    "points": pts, "grippers": [1.0] * len(pts)}
        if st["phase"] == "handback":
            self._field_grasp = None
            pts = [np.array([tp[0], tp[1], self.g_z])] * 4
            return {"name": "re-handoff at the grasp pose", "points": pts, "grippers": [1.0] * 4}
        if st["phase"] == "close":
            st["n"] = st.get("n", 0) + 1
            pts = [o.p.copy()] * 4
            if st["n"] >= 3:
                st["phase"] = "lift"
            return {"name": "field closes the gripper and lifts", "points": pts, "grippers": [-1.0] * 4}
        top = o.p + [0, 0, LIFT_RISE + 0.03]
        pts = line(o.p, top, 0.012)
        self._field_grasp = None
        return {"name": "field closes the gripper and lifts", "points": pts, "grippers": [-1.0] * len(pts)}

    def forced_plan(self, o):
        """Field primitives of the current stage (None in a pick stage hands the step to the policy)."""
        if self.name in ("watch", "look"):
            if np.linalg.norm(o.p - self.home) > 0.01:
                pts = line(o.p, self.home, FAST)
                return {"name": "move to the watch pose", "points": pts, "grippers": [1.0] * len(pts)}
            return self._hold_plan(o, 4, 1.0)
        if self.name == "putdown":
            if self._pd is None:
                return self._putdown_plan(o)
            # the plan ended without a counted put-down (the gripper never opened above RELEASE_Z): rise open
            if o.p[2] < RELEASE_Z + 0.02:
                pts = line(o.p, [o.p[0], o.p[1], RELEASE_Z + 0.04], 0.012)
                return {"name": "rise after the release", "points": pts, "grippers": [1.0] * len(pts)}
            return self._hold_plan(o, 2, 1.0)
        if self.name == "press":
            if self.button is not None and self.press_tries >= 5:
                # five presses (centre and four offsets) did not end the episode: the policy presses
                self.events_pending.append("press: five field presses did not register: the policy presses the button")
                self.button = None
                self._stage, self._changed = self._build(), True
            if self.button is None:
                return None
            return self._press_plan(o)
        # pick stage
        if self._field_grasp is not None:
            return self._follow_grasp(o, self.level)
        if self.hold >= 3 and self.held:
            if self.carry >= LIFT_WAIT and self.max_rise < LIFT_RISE:
                self.carry = 0
                top = o.p + [0, 0, LIFT_RISE + 0.02 - max(o.p[2] - self.grasp_z, 0)]
                pts = line(o.p, top)
                return {"name": "lift the held object", "points": pts, "grippers": [-1.0] * len(pts)}
            return None
        if self.hold > 0:
            return None
        spd = float(np.linalg.norm(self.tracker.vel(self.target)))
        if spd > FOLLOW_ON and o.p[2] < 0.12:
            # the target moves: hover above it, open, until it is still (closing on a moving object misses or pushes)
            tp = self.tracker.pos(self.target) + self.tracker.vel(self.target) * 3
            aim = np.array([tp[0], tp[1], self.obj_top + APPROACH + 0.03])
            pts = (line(o.p, aim, FAST) + [aim] * 3)[:3]
            return {"name": "hover over the moving target", "points": pts, "grippers": [1.0] * len(pts)}
        budget_low = self.remaining(o) < (self.N - self.count) * 110 + RESERVE_PRESS
        if self.exits < (2 if self.level == 0 else 1) and self.hover < (HOVER_MAX // 2 if budget_low else HOVER_MAX):
            return None
        self.exits, self.hover = 0, 0
        self.level = min(self.level + 1, 2 if FIELD_CONTACT else 1)
        self._field_grasp = {"phase": "descend"}
        return self._follow_grasp(o, self.level)


class TargetHintTask:
    """Fallback that keeps the remembered target (the field failed, or only a model answer locates the target): the
    policy picks with the pick prompt in a workspace around the target's last known position for `hint_steps` steps,
    then the policy alone with the task instruction on the whole table (put-downs and the press)."""

    def __init__(self, prompt, xy, home, instruction, hint_steps=420, why=""):
        self.prompt, self.instruction, self.why = prompt, instruction, why
        self.xy = np.asarray(xy, dtype=float)[:2].copy()
        self.home = np.asarray(home, dtype=float).copy()
        self.hint_steps = int(hint_steps)
        self.t0 = None
        goal = np.array([self.xy[0], self.xy[1], OBJ_TOP + APPROACH])
        self._hint = Stage("pick (fallback hint)", goal, [0.06] * 3, Workspace(goal, 0.07, 0.30), [], prompt=prompt,
                           gripper=None, transit_z=0.20)
        self._open = Stage("policy (fallback)", self.home, [1.0] * 3, Workspace(self.home, 3.0, 3.0), [],
                           prompt=instruction, gripper=None)
        self._stage, self._changed = self._hint, True

    def stage(self):
        return self._stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def update(self, o) -> list:
        if self.t0 is None:
            self.t0 = o.step
        if self._stage is self._hint and o.step - self.t0 >= self.hint_steps:
            self._stage, self._changed = self._open, True
            return [f"fallback hint ended at step {o.step}: the policy with the task instruction"]
        return []

    def forced_plan(self, o):
        return None

    def before_query(self, o) -> list:
        return []

    def gripper(self, o, cmd):
        return cmd

    def on_decision(self, dec):
        pass

    def ledger(self) -> dict:
        return {"fallback": "target hint", "xy": np.round(self.xy, 3).tolist(), "why": self.why}
