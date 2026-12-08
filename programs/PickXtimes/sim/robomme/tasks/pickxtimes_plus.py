"""Task field for RoboMME-Plus PickXtimes (COMPASS2): pick up the named cube and put it down onto the target disk N
times, the disk moving between cycles, then press the button.

What Plus changes against the original task (3 released demonstrations, work/ana/; no Plus task code read):
  - N = 6 or 8 ("repeating this pick-and-place action eight times") instead of 1-5;
  - the purple-and-white target disk glides along a closed loop over the table (medium, hard: ~3-8 mm per step) while
    the cube is not lying on it; it stops once the cube has been put down onto it and starts again when the cube is
    lifted off (easy: the disk stands still, marble table);
  - every placement is a release just above the disk (TCP z 0.032-0.044 m) followed by a straight retreat upward
    (~6 cm within ~25 steps) before the next pick; the button is pressed only after the N-th placement;
  - one green target cube and up to three distractors (red, blue, yellow); step limits ~1.5x the oracle + 200.

Stages (field state z = (k, m)); the policy acts only in the pick stages:
  pick_i   target potential APPROACH above the target cube (re-localised every step), bumps on the other cubes and the
           button; W_k a cylinder in which the policy grasps and lifts. Gripper term: the gripper closes only low over
           the target cube with no other cube as near (lifting another cube fails the episode). Ladder: re-handoff at
           the grasp pose, then the field closes and lifts. A hold that does not rise is lifted by the field.
  place_i  field primitive with an empty policy workspace (the demonstrations' put-down): rise to the carry height,
           follow the disk (tasks/plus_target.DiskTracker, prediction LEAD steps ahead), descend onto it while
           following, open at RELEASE_Z, retreat straight up to RETREAT_Z
  verify_i hold at the retreat height: the placement counts once vision confirms it (the disk has stopped under the
           cube, or for a disk that never moved: the cube lies within PLACE_TOL of its centre); a missed placement
           returns to pick without counting
  press    field primitive (empty policy workspace) once the ledger holds N confirmed placements: closed gripper over
           the button cap, slow descent until the episode ends
Premises checked every step without model calls: the disk is seen (else look from the start pose), the target cube is
seen before a hand-over, the held cube is still held, the step budget.
"""
from __future__ import annotations

import re

import numpy as np

from field import Bump, Stage, Workspace
from tasks.common import FIELD_CONTACT

CUBE_TOP = 0.042            # cube top (4 cm cubes)
CUBE_HALF = 0.02
APPROACH = 0.05             # hand-over height above the cube top
BUMP_MARGIN = 0.02
GRASP_Z = 0.020             # TCP height of the field's grasp (demonstrations: grasps close at 0.018-0.020)
CLOSE_XY = 0.025            # the gripper may close only with the TCP this close to the target cube (xy) ...
CLOSE_Z = 0.070             # ... this low ...
CLOSE_SEP = 0.012           # ... and every other cube at least this much farther than the target
HOLD_MIN, HOLD_MAX = 0.003, 0.034
OPEN_MIN = 0.036
LIFT_RISE = 0.045           # rise after the grasp that counts as lifted (evaluator: cube centre > 0.05 m)
LIFT_WAIT = 3               # steps of a hold without that rise before the field lifts (the place is the field's)
CARRY_Z = 0.12              # TCP height while following the disk with the cube (cube bottom ~0.10, distractor tops 0.042)
RELEASE_Z = 0.038           # TCP height of the release (demonstrations 0.032-0.044)
RETREAT_Z = 0.13            # TCP height of the retreat (demonstrations rise ~6 cm to 0.09-0.10)
LEAD = 3                    # steps the disk prediction leads the commanded TCP (joint PD lag)
XY_STEP = 0.022             # m per step while following
Z_STEP = 0.012              # m per step while descending onto the disk
ALIGN = 0.015               # xy error to start / continue the descent
REACH_X, REACH_Y = (-0.27, 0.16), 0.26   # m; part of the table the field follows a moving disk into
BUTTON_KEEP = 0.10          # m; no put-down closer than this to the button
JOINT_JUMP = 0.35           # rad; a field point whose IK solution moves a joint farther than this in one step is dropped
RELEASE_ERR = 0.014         # xy error allowed at the release height
PLACE_TOL = 0.045           # cube centre within this of the disk centre: a placement (evaluator 0.05)
VERIFY_MIN, VERIFY_MAX = 6, 24
STILL_STEPS = 5             # the disk still this long after the release: it stopped under the cube
FAST = 0.02
PRESS_FLOOR = 0.030
PRESS_SLOW = 0.005
HOVER_MAX = 50              # steps the policy may hover in the pick workspace before the field helps
CYCLE_STEPS = 190           # steps one pick-and-place cycle takes (offline runs: 110-300)
STALL_STEPS = 40
LOOK_UNSEEN = 30            # disk unseen this long when a place starts: look from the start pose
LOOK_MAX = 40
RESERVE_PRESS = 70
PICK_PROMPT = "pick up the {c} cube and place it on the target, repeating this action {n} times, then press the button to stop"
NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
       "eleven": 11, "twelve": 12, "once": 1, "twice": 2, "thrice": 3}
HUES = {"red": 0.0, "orange": 30.0, "yellow": 60.0, "green": 120.0, "cyan": 180.0, "blue": 240.0, "purple": 280.0,
        "violet": 280.0, "magenta": 310.0, "pink": 320.0}


def line(a, b, step=0.012):
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = max(int(np.ceil(np.linalg.norm(b - a) / step)), 1)
    return [a + (b - a) * k / n for k in range(1, n + 1)]


def parse_task(instruction: str):
    """(N, colour word) from the instruction; N None if the wording is not understood."""
    s = instruction.lower()
    colour = None
    m = re.search(r"pick up the (\w+) cube", s)
    if m and m.group(1) in HUES:
        colour = m.group(1)
    else:
        for w in HUES:
            if re.search(rf"\b{w}\b", s):
                colour = w
                break
    n = None
    m = re.search(r"\b(" + "|".join(k for k in NUM if not k.endswith("ce")) + r"|\d+)\s+times\b", s)
    if m:
        n = int(m.group(1)) if m.group(1).isdigit() else NUM[m.group(1)]
    else:
        for w in ("once", "twice", "thrice"):
            if re.search(rf"\b{w}\b", s):
                n = NUM[w]
        if n is None and "repeat" not in s and "times" not in s and "pick up" in s:
            n = 1
    return n, colour or "green"


def cube_hue(colour: str) -> float:
    return HUES.get(colour, 120.0)


def find_button(o):
    """(x, y) of the button cap from one observation (grey raised structure), or None."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "videorepick"))
    from plus_vr_video import grey_structures
    f = {"rgb": getattr(o, "rgb", None), "depth": getattr(o, "depth", None), "extrinsic": getattr(o, "extrinsic", None),
         "wrist": getattr(o, "wrist", None), "wrist_depth": getattr(o, "wrist_depth", None),
         "wrist_extrinsic": getattr(o, "wrist_extrinsic", None), "wrist_intrinsics": getattr(o, "wrist_K", None)}
    buttons, _ = grey_structures(f)
    return None if not buttons else np.asarray(buttons[0][0], float)


def detect_cubes(o, hue=None, button=None, tcp=None):
    """Cube detections (dicts with xy, top, cam, hue) of one observation, front and wrist fused; `hue` restricts the
    colour. Pixels around the button and under the gripper fingers are ignored."""
    from tasks.plus_objects import fused_objects
    exc = []
    if button is not None:
        exc.append((np.asarray(button, float)[:2], 0.055, 0.037))
    dets = fused_objects(o, exclude=exc, a1=None, hue=hue)
    if tcp is not None and tcp[2] < 0.10:
        # the fingers (grey, but coloured light can saturate them) stand above the cube top
        dets = [d for d in dets if not (np.linalg.norm(d["xy"] - tcp[:2]) < 0.03 and d["top"] > 0.05)]
    return dets


class PickXtimesPlusField:
    """Task field of RoboMME-Plus PickXtimes (see the module docstring).

    Args:
        repeat: N, the placements to make.
        colour: Colour word of the target cube.
        instruction: The task instruction.
        home: TCP position at the start of control (the look pose).
        cube: (x, y) of the target cube at the reset.
        others: (x, y) of the other cubes at the reset.
        button: (x, y) of the button cap, or None.
        disk: DiskTracker (already observed the reset frame).
        hue: Measured hue of the target cube (degrees).
        step_limit: Control step limit of the episode.
        log, trace: Optional callables (event lines, per-step dicts).
        resolve_button: Optional callable(field) -> (x, y) or None (model call naming the button, used once if the
            button was not found by vision before the press).
        prompt: "five" (the PickXtimes training wording with five repetitions, default), "task" (the instruction) or
            "count" (training wording with N).
    """

    def __init__(self, repeat, colour, instruction, home, cube, others, button, disk, hue=None, step_limit=None,
                 log=None, trace=None, resolve_button=None, prompt="five", lead=LEAD, carry_z=CARRY_Z,
                 release_z=RELEASE_Z, retreat_z=RETREAT_Z):
        self.N = int(repeat)
        self.colour = colour
        self.instruction = instruction
        self.home = np.asarray(home, dtype=float).copy()
        self.cube = np.asarray(cube, dtype=float)[:2].copy()
        self.others = [np.asarray(c, float)[:2] for c in others]
        self.button = None if button is None else np.asarray(button, dtype=float)[:2]
        self.disk = disk
        self.hue = cube_hue(colour) if hue is None else float(hue)
        self.step_limit = step_limit or 1300
        self.log = log or (lambda m: None)
        self.trace = trace
        self.resolve_button = resolve_button
        self.lead, self.carry_z, self.release_z, self.retreat_z = int(lead), float(carry_z), float(release_z), float(retreat_z)
        word = "five"
        if prompt == "task":
            self.pick_prompt = instruction
        elif prompt == "count":
            n = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}.get(min(self.N, 5), "five")
            self.pick_prompt = PICK_PROMPT.format(c=colour, n=n)
        else:
            self.pick_prompt = PICK_PROMPT.format(c=colour, n=word)
        # state
        self.name = "pick"
        self.count = 0
        self.cycles = []
        self.premise = {"looks": 0, "breaks": [], "blocked_closures": 0, "missed_places": 0, "cube_unseen": 0}
        self.cube_seen = 0                # step the target cube was last detected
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
        self._tcp_hist = []
        self.stalls = 0
        self._pl = None                   # place primitive state
        self._vf = None                   # verification state
        self.look_since = None
        self.press_tries = 0
        self.pressed_early = False
        self.events_pending = []
        self.ep = None
        self.field_streak = 0             # consecutive cycles whose grasp the field made
        self._home_quat = None
        self._last_o = None
        self._stage = self._build()

    # ------------------------------------------------------------------ geometry
    def _bumps(self):
        out = []
        for k, c in enumerate(self.others):
            h = CUBE_HALF + BUMP_MARGIN
            out.append(Bump(f"cube{k}", np.array([c[0], c[1], CUBE_TOP / 2]), np.array([h, h, CUBE_TOP / 2 + 0.035])))
        if self.button is not None:
            out.append(Bump("button", np.array([self.button[0], self.button[1], 0.02]), np.array([0.05, 0.05, 0.06])))
        return out

    def _build(self) -> Stage:
        if self.name == "pick":
            goal = np.array([self.cube[0], self.cube[1], CUBE_TOP + APPROACH])
            self._goal_xy = goal[:2].copy()
            return Stage(f"pick{self.count}", goal, [0.06] * 3, Workspace(goal, 0.05, 0.30, guard=0.5), self._bumps(),
                         prompt=self.pick_prompt, gripper=1.0, transit_z=0.20)
        goal = self.home.copy() if self.name in ("look", "press") else np.array([self.cube[0], self.cube[1], self.retreat_z])
        return Stage(f"{self.name}{self.count}", goal, [0.06] * 3, Workspace(goal, 0.05, 0.45), [],
                     prompt=self.pick_prompt, gripper=1.0)

    def _go(self, name):
        self.name, self._changed = name, True
        self.hover = self.carry = 0
        self.level = self.exits = 0
        self.was_inside = self.closed_seen = False
        self._field_grasp = None
        self._tcp_hist = []
        if name == "pick":
            self.max_rise = 0.0
        if name == "look":
            self.look_since = None
        self._stage = self._build()

    def stage(self) -> Stage:
        return self._stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def _cycle(self):
        while len(self.cycles) <= self.count:
            self.cycles.append({"grasps": [], "attempts": 0})
        return self.cycles[self.count]

    def ledger(self) -> dict:
        return {"stage": self._stage.name, "count": self.count, "repeat": self.N, "cycles": self.cycles,
                "premise": self.premise, "empty_closures": self.empty_closures, "press_tries": self.press_tries,
                "pressed_early": self.pressed_early, "disk": self.disk.summary(),
                "button": None if self.button is None else np.round(self.button, 4).tolist()}

    def remaining(self, o) -> int:
        return int(self.step_limit) - int(o.step)

    def _trace(self, o, extra=None):
        if self.trace is None:
            return
        d = {"step": o.step, "stage": self.name, "count": self.count, "tcp": np.round(o.p, 3).tolist(),
             "finger": round(float(o.finger), 4), "cube": np.round(self.cube, 3).tolist(),
             "disk": None if self.disk.xy is None else np.round(self.disk.xy, 3).tolist(),
             "dv": np.round(self.disk.v * 1000, 1).tolist(), "dunseen": min(self.disk.unseen(o.step), 9999)}
        if self._pl is not None:
            d["place"] = self._pl.get("phase")
        d.update(extra or {})
        self.trace(d)

    # ------------------------------------------------------------------ perception
    def _see_cube(self, o):
        """Re-localise the target cube (not while it is held)."""
        if self.held:
            return
        if o.p[2] < 0.09 and np.linalg.norm(o.p[:2] - self.cube) < 0.05:
            return                       # the fingers hide part of the cube: keep the belief from above
        try:
            dets = detect_cubes(o, self.hue, self.button, tcp=o.p)
        except Exception as exc:       # perception must never stop the episode
            self.events_pending.append(f"cube detection failed: {exc!r}")
            return
        if not dets:
            return
        d = min(dets, key=lambda d: np.linalg.norm(d["xy"] - self.cube))
        # a cube released off the disk may lie far from the belief; a single target-colour cube is the target
        if np.linalg.norm(d["xy"] - self.cube) < 0.10 or len(dets) == 1:
            self.cube = np.asarray(d["xy"], float).copy()
            self.cube_seen = int(o.step)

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
        d = float(np.linalg.norm(o.p[:2] - self.cube))
        if d > CLOSE_XY or o.p[2] > CLOSE_Z:
            return False
        others = [float(np.linalg.norm(o.p[:2] - c)) for c in self.others]
        return not others or min(others) > d + CLOSE_SEP

    def gripper(self, o, cmd):
        """Gripper term: in a pick stage the gripper closes only over the target cube, and a held cube stays held until
        the field has lifted it (the policy sometimes opens again over a cube it holds)."""
        if self.name == "pick" and self.held and cmd > 0:
            self.premise["kept_closed"] = self.premise.get("kept_closed", 0) + 1
            return -1.0
        if self.name == "pick" and cmd < 0 and self.hold == 0 and self._field_grasp is None and o.cmd_gripper > 0:
            if not self._close_ok(o):
                self.premise["blocked_closures"] += 1
                return 1.0
        return cmd

    def _holding(self, o) -> bool:
        return o.cmd_gripper < 0 and HOLD_MIN < o.finger < HOLD_MAX

    def _orient(self):
        ep = self.ep
        if ep is None:
            return
        if self._home_quat is None:
            self._home_quat = ep.home_quat.copy()
        q = (self._field_grasp or {}).get("quat")
        if q is not None:
            ep.home_quat, ep.restore_orientation = q, True
        else:
            # the pick keeps the orientation the policy gives the gripper; the place keeps the grasp's orientation
            # (turning a held cube is not needed: the disk is round); look and press turn home
            ep.home_quat, ep.restore_orientation = self._home_quat, self.name not in ("pick", "place", "verify")

    def update(self, o) -> list:
        ev, self.events_pending = self.events_pending, []
        self._last_o = o
        try:
            ev += self.disk.observe(o)
        except Exception as exc:          # perception must never stop the episode
            ev.append(f"disk tracking failed: {exc!r}")
        if self.name in ("pick", "look") or (self.name == "verify" and o.step % 2 == 0):
            self._see_cube(o)
        if self.button is None and o.step % 20 == 0 and o.p[2] > 0.10:
            # not found at the reset (hidden by the arm, or the disk next to it): look again from high poses
            try:
                b = find_button(o)
            except Exception:
                b = None
            if b is not None:
                self.button = np.asarray(b, float)[:2]
                ev.append(f"button found by vision at step {o.step}: {np.round(self.button, 3).tolist()}")
        if self.name == "pick":
            ev += self._update_pick(o)
        elif self.name == "place":
            ev += self._update_place(o)
        elif self.name == "verify":
            ev += self._update_verify(o)
        elif self.name == "look":
            if self.look_since is None:
                self.look_since = o.step
            seen = self.disk.unseen(o.step) == 0
            if (seen and o.step - self.look_since >= 4) or o.step - self.look_since >= LOOK_MAX:
                ev.append(f"look ended at step {o.step}: disk {'seen' if seen else 'not seen'}")
                self._go(self._after_look)
        elif self.name == "press" and self.button is None and self.resolve_button is not None:
            try:
                b = self.resolve_button(self)
            except Exception as exc:
                b = None
                ev.append(f"button model call failed: {exc!r}")
            self.resolve_button = None
            if b is not None:
                self.button = np.asarray(b, float)[:2]
                ev.append(f"button from the model: {np.round(self.button, 3).tolist()}")
        self._trace(o)
        self._orient()
        return ev

    def _update_pick(self, o) -> list:
        ev = []
        holding = self._holding(o)
        self.hold = self.hold + 1 if holding else 0
        if self.hold == 0 and o.cmd_gripper > 0:
            if self._goal_xy is not None and np.linalg.norm(self.cube - self._goal_xy) > 0.012:
                self._stage = self._build()
                if self._field_grasp is None:
                    self._changed = True
            self._tcp_hist.append(o.p.copy())
            if len(self._tcp_hist) > STALL_STEPS:
                self._tcp_hist.pop(0)
            stalled = (len(self._tcp_hist) == STALL_STEPS and self._field_grasp is None
                       and np.linalg.norm(self._tcp_hist[-1] - self._tcp_hist[0]) < 0.005
                       and max(np.linalg.norm(q - self._tcp_hist[0]) for q in self._tcp_hist) < 0.008)
            if stalled:
                self.stalls += 1
                self.premise["breaks"].append({"step": o.step, "kind": "stalled: field grasp"})
                ev.append("premise: TCP stalled in the pick stage: field grasp")
                self._tcp_hist = []
                self.level = 2 if FIELD_CONTACT else 1
                self._field_grasp = {"phase": "descend"}
                return ev
        inside = bool(self._stage.workspace.contains(o.p))
        if o.cmd_gripper > 0:
            self.closed_seen = False
        elif o.finger <= HOLD_MIN and not self.closed_seen:
            self.closed_seen = True
            self.empty_closures += 1
            self.exits += 2
            ev.append(f"empty closure at z {o.p[2]:.3f}")
        self.hover = self.hover + 1 if (inside and o.cmd_gripper > 0) else 0
        if self.hold == 3 and not self.held:
            self.grasp_z, self.grasp_xy = float(o.p[2]), o.p[:2].copy()
            who = ("policy", "policy at the grasp pose", "field")[self.level] if self._field_grasp is None else "field"
            d = float(np.linalg.norm(self.cube - o.p[:2]))
            self._cycle()["grasps"].append({"step": o.step, "z": round(float(o.p[2]), 3), "by": who, "xy_err": round(d, 3)})
            ev.append(f"holding at z {o.p[2]:.3f}: target cube at {d:.3f} m, by {who}")
            self.held = True
            self.carry = 0
            self.field_streak = self.field_streak + 1 if who == "field" else 0
        if self.held and self.hold >= 3:
            rise = float(o.p[2] - self.grasp_z)
            self.max_rise = max(self.max_rise, rise)
            self.carry += 1
            if rise > LIFT_RISE:
                self._cycle()["lift_step"] = o.step
                ev.append(f"cube lifted (rise {rise:.3f}, z {o.p[2]:.3f}) at step {o.step}: place it onto the disk")
                if self.disk.unseen(o.step) > LOOK_UNSEEN:
                    self.premise["breaks"].append({"step": o.step, "kind": "disk unseen", "steps": self.disk.unseen(o.step)})
                self._go("place")
                self._pl = None
                return ev
        if self.hold == 0 and self.held:
            self.held = False
            ev.append(f"cube no longer held (finger {o.finger:.3f}) before the lift")
        return ev

    def _update_place(self, o) -> list:
        ev = []
        st = self._pl
        if st is None:
            return ev
        if st["phase"] in ("rise", "chase", "descend") and o.cmd_gripper < 0 and o.finger <= HOLD_MIN:
            # the cube slipped out while carried: it fell somewhere (possibly onto the disk, which the evaluator would
            # count): retreat and let the verification decide
            ev.append(f"cube lost while carried at {np.round(o.p, 3).tolist()} (step {o.step})")
            self.held = False
            st.update(phase="retreat", release_step=o.step, release_xy=o.p[:2].copy(), lost=True)
        if self.held and o.cmd_gripper > 0 and o.finger > HOLD_MAX:
            self.held = False
            st["release_step"] = o.step
            d = None if self.disk.xy is None else float(np.linalg.norm(self.disk.pred(o.step) - o.p[:2]))
            st["release_err"] = d
            ev.append(f"cube released at {np.round(o.p, 3).tolist()} (step {o.step}); disk "
                      f"{None if self.disk.xy is None else np.round(self.disk.pred(o.step), 3).tolist()} "
                      f"err {d if d is None else round(d, 3)} speed {self.disk.speed() * 1000:.1f} mm/step")
        if st["phase"] == "done":
            c = self._cycle()
            c["attempts"] = c.get("attempts", 0) + 1
            c["release_step"] = st.get("release_step")
            c["release_err"] = None if st.get("release_err") is None else round(st["release_err"], 3)
            self._vf = {"since": o.step, "release_step": st.get("release_step") or o.step,
                        "release_err": st.get("release_err"), "lost": st.get("lost", False)}
            self._pl = None
            self._go("verify")
        return ev

    def _update_verify(self, o) -> list:
        ev = []
        v = self._vf
        n = o.step - v["since"]
        if n < VERIFY_MIN:
            return ev
        dk = self.disk.xy
        cube_d = None if dk is None or o.step - self.cube_seen > 4 else float(np.linalg.norm(self.cube - dk))
        static = self.disk.travel < 0.025 and self.disk.n_obs > 20          # a disk that never moved (easy)
        still = self.disk.unseen(o.step) <= 2 and self.disk.still_for(o.step) >= STILL_STEPS
        moving = self.disk.unseen(o.step) <= 2 and self.disk.speed() > 0.002 and \
            (self.disk.moving_since is not None and o.step - self.disk.moving_since >= 3)
        verdict, why = None, ""
        if not static and still and (cube_d is None or cube_d < PLACE_TOL + 0.015):
            verdict, why = True, f"the disk stopped under the cube (cube {cube_d if cube_d is None else round(cube_d, 3)} m from it)"
        elif static and cube_d is not None:
            verdict, why = cube_d < PLACE_TOL, f"cube {cube_d:.3f} m from the still disk"
        elif not static and moving and n >= VERIFY_MIN + 2:
            verdict, why = False, f"the disk keeps moving ({self.disk.speed() * 1000:.1f} mm/step)"
        elif n >= VERIFY_MAX:
            e = v.get("release_err")
            if cube_d is not None:
                verdict, why = cube_d < PLACE_TOL, f"undecided by motion; cube {cube_d:.3f} m from the disk"
            else:
                verdict = (e is not None and e < 0.025 and not v.get("lost"))
                why = f"undecided (disk unseen {self.disk.unseen(o.step)}); release error {e}"
        if verdict is None:
            return ev
        c = self._cycle()
        c["verify"] = why
        if verdict:
            self.count += 1
            c["placed_step"] = o.step
            ev.append(f"placement {self.count}/{self.N} confirmed at step {o.step}: {why}")
            self._vf = None
            if self.count >= self.N:
                self._go("press")
            else:
                self._go("pick")
        else:
            self.premise["missed_places"] += 1
            self.premise["breaks"].append({"step": o.step, "kind": "placement missed", "why": why})
            ev.append(f"placement NOT confirmed at step {o.step}: {why}; pick the cube again")
            self._vf = None
            self._go("pick")
        return ev

    # ------------------------------------------------------------------ primitives
    def _hold_plan(self, o, n=4, g=1.0):
        return {"name": "hold still", "points": [o.p.copy()] * n, "grippers": [g] * n}

    def _place_plan(self, o):
        """One short piece of the put-down primitive (re-planned every few steps; the disk moves)."""
        st = self._pl
        if st is None:
            st = self._pl = {"phase": "rise", "t0": o.step, "open_n": 0, "turn": 0}
        ph = st["phase"]
        d = self.disk
        seen = d.xy is not None and d.unseen(o.step) <= 6
        if ph == "rise":
            if o.p[2] >= self.carry_z - 0.015:
                st["phase"] = ph = "chase"
            else:
                pts = line(o.p, [o.p[0], o.p[1], self.carry_z], 0.015)[:3]
                return {"name": "lift the cube to the carry height", "points": pts, "grippers": [-1.0] * len(pts)}
        if ph in ("chase", "descend") and not seen:
            # disk not seen: hold high over its last belief (front and wrist see the table from there)
            st["phase"] = "chase"
            aim = self.home[:2] * 0.5 + (d.xy if d.xy is not None else self.home[:2]) * 0.5
            tgt = np.array([aim[0], aim[1], max(self.carry_z, 0.16)])
            pts = line(o.p, tgt, FAST)[:2]
            return {"name": "look for the disk with the cube", "points": pts, "grippers": [-1.0] * len(pts)}
        if ph in ("chase", "descend"):
            here = d.pred(o.step)
            err = float(np.linalg.norm(o.p[:2] - here))
            moving = d.speed() > 0.0015
            if moving and not (self._in_reach(here) and self._in_reach(d.ahead(self.lead + 8))):
                # the disk runs through a part of its loop the arm should not chase into (near the robot base or
                # the table edge): wait high at the nearest reachable point; the loop brings it back
                st["phase"] = "chase"
                aim = self._clip_reach(d.ahead(self.lead + 10))
                if self.button is not None and np.linalg.norm(aim - self.button[:2]) < BUTTON_KEEP:
                    v = aim - self.button[:2]
                    aim = self.button[:2] + v / max(np.linalg.norm(v), 1e-6) * BUTTON_KEEP
                tgt = np.array([aim[0], aim[1], self.carry_z])
                pts = self._guard(o, line(o.p, tgt, XY_STEP)[:2])
                return {"name": "wait for the disk with the cube", "points": pts, "grippers": [-1.0] * len(pts)}
            if ph == "chase" and err < ALIGN and o.p[2] < self.carry_z + 0.03:
                st["phase"] = ph = "descend"
            if ph == "chase":
                # feed-forward: aim where the disk will be when the TCP gets there (lag + travel time)
                k0 = self.lead + int(min(err / XY_STEP, 12))
                pts, p = [], o.p.copy()
                for k in (1, 2):
                    a = d.ahead(k0 + k)
                    tgt = np.array([a[0], a[1], self.carry_z])
                    p = line(p, tgt, XY_STEP)[0]
                    pts.append(p)
                return {"name": "carry the cube over the disk", "points": self._guard(o, pts), "grippers": [-1.0] * len(pts)}
            # descend while following: each point is the disk's predicted centre LEAD steps after it is commanded
            # the commanded height goes down Z_STEP per step whatever the arm's lag (planning from the measured height
            # would descend at the lag's pace); it holds while misaligned and goes back up when far off
            zc = st.get("z_cmd")
            zc = o.p[2] if zc is None else min(zc, o.p[2] + 0.02)
            if err > 4 * ALIGN:
                st["phase"] = "chase"
                st.pop("z_cmd", None)
                dz = Z_STEP
            elif err > 2 * ALIGN:
                dz = 0.0                     # hold the height until aligned again
            else:
                dz = -Z_STEP
            if o.p[2] <= self.release_z + 0.004 and err < RELEASE_ERR:
                st["phase"] = "open"
                st["open_xy"] = d.ahead(self.lead + 1)
            else:
                pts, p = [], o.p.copy()
                for k in (1, 2):
                    a = d.ahead(self.lead + k)
                    zc = float(np.clip(zc + dz, self.release_z, self.carry_z))
                    tgt = np.array([a[0], a[1], zc])
                    p = line(p, tgt, XY_STEP)[0]
                    pts.append(p)
                if st["phase"] == "descend":
                    st["z_cmd"] = zc
                return {"name": "lower the cube onto the disk", "points": self._guard(o, pts), "grippers": [-1.0] * len(pts)}
        if st["phase"] == "open":
            # open while following the disk two more steps, then hold: the disk stops once the cube lies on it
            xy = st["open_xy"]
            p1 = np.array([xy[0], xy[1], self.release_z])
            pts = [p1, p1.copy()] + [p1.copy()] * 4
            st["phase"] = "retreat"
            return {"name": "release the cube onto the disk", "points": pts, "grippers": [1.0] * len(pts)}
        if st["phase"] == "retreat":
            if o.finger < OPEN_MIN and o.cmd_gripper > 0 and st.get("open_wait", 0) < 6:
                st["open_wait"] = st.get("open_wait", 0) + 1
                return self._hold_plan(o, 1, 1.0)
            if o.p[2] < self.retreat_z - 0.01:
                pts = line(o.p, [o.p[0], o.p[1], self.retreat_z], 0.012)
                st["phase"] = "retreat_wait"
                return {"name": "retreat upward", "points": pts, "grippers": [1.0] * len(pts)}
            st["phase"] = "done"
            return self._hold_plan(o, 1, 1.0)
        if st["phase"] == "retreat_wait":
            st["phase"] = "done"
            return self._hold_plan(o, 1, 1.0)
        return self._hold_plan(o, 1, 1.0)

    def _in_reach(self, xy) -> bool:
        """Where the field follows a moving disk down: the reachable table, away from the button (a cube put down next
        to the button is picked up with the fingers on the button)."""
        if self.button is not None and float(np.linalg.norm(np.asarray(xy) - self.button[:2])) < BUTTON_KEEP:
            return False
        return REACH_X[0] <= xy[0] <= REACH_X[1] and abs(xy[1]) <= REACH_Y

    def _clip_reach(self, xy):
        return np.array([np.clip(xy[0], REACH_X[0], REACH_X[1]), np.clip(xy[1], -REACH_Y, REACH_Y)])

    def _guard(self, o, pts):
        """Drop the points of a field plan whose IK solution would swing the arm (a joint jump > JOINT_JUMP rad from the
        current configuration): hold instead. Without the episode's kinematics the plan is returned unchanged."""
        ep = self.ep
        if ep is None or not hasattr(ep, "kin"):
            return pts
        try:
            quat = ep.kin.fk_pose(o.q)[1]
            seed, out = np.asarray(o.q, float), []
            for p in pts:
                sol = ep.kin.ik(p, quat, seed)
                if sol is None or np.max(np.abs(np.asarray(sol)[:7] - seed[:7])) > JOINT_JUMP:
                    self.premise["ik_guard"] = self.premise.get("ik_guard", 0) + 1
                    break
                out.append(p)
                seed = np.asarray(sol, float)
            return out or [o.p.copy()]
        except Exception:
            return pts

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

    def _grasp_quat(self, o):
        from tasks.plus_objects import top_yaw
        if self.ep is None:
            return None
        a = top_yaw(o, self.cube, self.hue)
        if a is None:
            return None
        q = self.ep.kin.fk_pose(o.q)[1]
        w, x, y, z = q
        ry = np.array([2 * (x * y - z * w), 1 - 2 * (x * x + z * z)])
        phi = np.rad2deg(np.arctan2(ry[1], ry[0]))
        turn = (a - phi + 45.0) % 90.0 - 45.0
        hq = self._home_quat if self._home_quat is not None else getattr(self.ep, "home_quat", None)
        if hq is not None:
            # the cube is square: of the aligned yaws take the one nearest the start orientation (turning from the
            # current one every cycle lets the wrist drift towards its joint limit)
            w0, x0, y0, z0 = hq
            phi0 = np.rad2deg(np.arctan2(1 - 2 * (x0 * x0 + z0 * z0), 2 * (x0 * y0 - z0 * w0)))
            cands = [turn + k * 90.0 for k in (-1, 0, 1) if abs(turn + k * 90.0) <= 100.0]
            turn = min(cands, key=lambda c: abs((phi + c - phi0 + 180.0) % 360.0 - 180.0))
        self.events_pending.append(f"field grasp: cube edges at {a:.0f} deg, fingers at {phi:.0f} deg: turn {turn:.0f} deg")
        if abs(turn) < 6.0:
            return None
        t = np.deg2rad(turn)
        a1, b1 = np.array([np.cos(t / 2), 0.0, 0.0, np.sin(t / 2)]), q
        return np.array([a1[0] * b1[0] - a1[1] * b1[1] - a1[2] * b1[2] - a1[3] * b1[3],
                         a1[0] * b1[1] + a1[1] * b1[0] + a1[2] * b1[3] - a1[3] * b1[2],
                         a1[0] * b1[2] - a1[1] * b1[3] + a1[2] * b1[0] + a1[3] * b1[1],
                         a1[0] * b1[3] + a1[1] * b1[2] - a1[2] * b1[1] + a1[3] * b1[0]])

    def _follow_grasp(self, o, level):
        """Ladder primitive: descents re-aimed at the cube; level 1 hands back at the grasp pose, level 2 closes and
        lifts."""
        st = self._field_grasp
        tp = self.cube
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
        name = "re-handoff at the grasp pose" if level == 1 else "field closes the gripper and lifts"
        if st["phase"] == "descend":
            if "quat" not in st and o.p[2] < CUBE_TOP + APPROACH + 0.03 and np.linalg.norm(o.p[:2] - tp) < 0.02:
                try:
                    st["quat"] = self._grasp_quat(o)
                except Exception:
                    st["quat"] = None
                self._orient()
            above = np.array([tp[0], tp[1], CUBE_TOP + APPROACH])
            grasp = np.array([tp[0], tp[1], GRASP_Z])
            if st.get("quat") is not None and st.get("turned", 0) < 30:
                qn = self.ep.kin.fk_pose(o.q)[1]
                if 2 * np.arccos(min(1.0, abs(float(np.dot(qn, st["quat"]))))) > np.deg2rad(4):
                    st["turned"] = st.get("turned", 0) + 4
                    st["turning"] = True
                    return {"name": name, "points": [above.copy()] * 4, "grippers": [1.0] * 4}
            if o.p[2] > above[2] + 0.01 and np.linalg.norm(o.p[:2] - tp) > 0.02:
                pts = line(o.p, above, 0.015)[:4]
            else:
                pts = line(o.p, grasp, 0.010)[:4]
                if np.linalg.norm(o.p - grasp) < 0.012:
                    st["phase"] = "close" if level == 2 else "handback"
            return {"name": name, "points": pts, "grippers": [1.0] * len(pts)}
        if st["phase"] == "handback":
            self._field_grasp = None
            pts = [np.array([tp[0], tp[1], GRASP_Z])] * 4
            return {"name": name, "points": pts, "grippers": [1.0] * 4}
        if st["phase"] == "close":
            st["n"] = st.get("n", 0) + 1
            if st["n"] >= 3:
                st["phase"] = "lift"
            return {"name": name, "points": [o.p.copy()] * 4, "grippers": [-1.0] * 4}
        top = o.p + [0, 0, LIFT_RISE + 0.03]
        pts = line(o.p, top, 0.012)
        self._field_grasp = None
        return {"name": name, "points": pts, "grippers": [-1.0] * len(pts)}

    def forced_plan(self, o):
        """Field primitives of the current stage (None in a pick stage hands the step to the policy)."""
        if self.name == "look":
            if np.linalg.norm(o.p - self.home) > 0.01:
                pts = line(o.p, self.home, FAST)
                return {"name": "move to the look pose", "points": pts, "grippers": [1.0] * len(pts)}
            return self._hold_plan(o, 4, 1.0)
        if self.name == "place":
            return self._place_plan(o)
        if self.name == "verify":
            return self._hold_plan(o, 2, 1.0)
        if self.name == "press":
            if self.button is None:
                return self._hold_plan(o, 8, -1.0)
            return self._press_plan(o)
        # pick stage
        if self.count < self.N and self.remaining(o) < RESERVE_PRESS and self.count >= self.N - 1 and not self.held:
            # the budget cannot hold another cycle: pressing is the only chance left (the ledger may have missed one)
            self.pressed_early = True
            self.events_pending.append(f"step budget: {self.remaining(o)} steps left at count {self.count}/{self.N}: press")
            self._go("press")
            return self.forced_plan(o) if self.button is not None else self._hold_plan(o, 4, -1.0)
        if self._field_grasp is not None:
            return self._follow_grasp(o, self.level)
        if self.hold >= 3 and self.held:
            if self.carry >= LIFT_WAIT and self.max_rise < LIFT_RISE:
                self.carry = 0
                # to an absolute height above the grasp, then hold there: the arm lags the commanded points, and the
                # policy (handed back the stage afterwards) tends to put a held cube down again
                top = np.array([o.p[0], o.p[1], self.grasp_z + LIFT_RISE + 0.03])
                pts = line(o.p, top, 0.012) + [top] * 4
                return {"name": "lift the held cube", "points": pts, "grippers": [-1.0] * len(pts)}
            return None
        if self.hold > 0:
            return None
        if o.step - self.cube_seen > 60 and o.p[2] < 0.15 and self.name == "pick" and self.premise["cube_unseen"] < 3:
            # the cube has not been seen for a while: look from the start pose
            self.premise["cube_unseen"] += 1
            self.premise["breaks"].append({"step": o.step, "kind": "cube unseen", "steps": o.step - self.cube_seen})
            self.events_pending.append(f"premise: target cube unseen for {o.step - self.cube_seen} steps: look")
            self.cube_seen = o.step
            self._after_look = "pick"
            self._go("look")
            return self.forced_plan(o)
        # escalate sooner when the step budget is short or the policy needed the field for the last grasp
        budget_low = self.remaining(o) < (self.N - self.count) * CYCLE_STEPS + RESERVE_PRESS
        hurry = budget_low or self.field_streak > 0
        if self.exits < (2 if self.level == 0 else 1) and self.hover < (HOVER_MAX // 2 if hurry else HOVER_MAX):
            return None
        self.exits, self.hover = 0, 0
        top = 2 if FIELD_CONTACT else 1
        self.level = top if (self.field_streak > 1 or (budget_low and self.field_streak > 0)) else min(self.level + 1, top)
        self._field_grasp = {"phase": "descend"}
        return self._follow_grasp(o, self.level)

    _after_look = "pick"
