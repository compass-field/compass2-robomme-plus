"""Task field for RoboMME StopCube: press the button while the sliding cube is on the target for the k-th time.

Compiled decision (one model call per layout, before control; skills/sim/robomme/stopcube/compile_prompt.md):
  {"button": id, "cube": id, "target": id, "visit": k, "notes": str}
The ids refer to the region table of the reset frame. The field re-runs the cross-check of the compile step
(ordinal word of the instruction, geometric binding of the regions) and records any difference in the stage
ledger (`checks`); the model's decision is always the one executed.

Evaluator (robomme_env/StopCube.py, utils/subgoal_evaluate_func.py):
  stages : tcp within 0.03 m (xy) of the button and below z 0.20; clock checkpoints;
           press: button joint depth > 0.005 while the cube is within 0.06 m (xy) of the target centre.
  success: all stages done and the first such press at a clock in [mi*(k-1), mi*k] (mi = move interval).
  fails  : a press while the cube is more than 0.06 m from the target (any time); clock beyond mi*k.
  motion : the cube slides 0.6 m start -> end -> start ... with smoothstep easing, one pass per mi steps,
           mi in {60, 80, 120} (not in the instruction); it crosses the target at clock mi*(j + 1/2).

Runtime perception (front RGB-D frame and proprioception, zero VLM queries):
  - cube tracker: raised pixels at cube-top height within 3.5 cm of the line of motion (cube start -> target
    centre) give the cube's position along the line at every step;
  - schedule fit: mi by least squares of the measured positions against the motion law for mi in
    {60, 80, 120}, episode clock = control step + 1; planned press step T_k = mi*(k - 1/2) - 1;
  - press detection: tcp within 0.035 m (xy) of the button and below z 0.036.

Stages k (delivered options: arm_lead 26, lead 3, field_lead -1, floor false, press_prompt = a press-first
instruction from the policy's training set):
  wait  : goal 5 cm above the cap; a gate bump on the button (workspace guard 0.5) keeps the policy's chunks
          and the corrections off the cap; prompt = instruction.
  arm   : from T_k - arm_lead: gate removed; goal = pre-contact pose (0.050 m over the cap), W_k a 6 cm
          cylinder up to 0.30 m; prompt = press_prompt. The policy starts its own press about arm_lead steps
          after this prompt, so its press lands at the crossing.
  press : from T_k - lead: same workspace and prompt.
  push  : recovery stage (field_contact true): from step T_k + 1 - n (n = steps a 1.2 cm/step push needs
          from the current height; in the arm stage only while the policy is not descending) the field's
          target term pushes the cap.
  done  : after a detected press: lift and hold.
Empty press workspace (empty_press true): the wait stage lasts until T_k - empty_lead; the press stage then
has an empty W_k (radius 0): the policy is not queried, the field moves the gripper to the pre-contact pose,
holds, and pushes the cap so that the press registers at T_k (a push of n points from rest at the pre-contact
pose registers on its n-th step, so it starts at T_k - n + empty_shift).
Options preload, preload_primitive, pre_lead, gate, aim and floor select other shapes of the press stages; they
are off in the delivered settings. The press itself is left to the policy inside W_k unless the push stage
or the empty press workspace applies.
Stage ledger m: visit k, fitted schedule, planned press step, measured press step, who pressed, field actions, checks.
"""
from __future__ import annotations

import re

import numpy as np

from tasks.common import FIELD_CONTACT
from field import Bump, Stage, Workspace
from perception import backproject

ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7,
            "eighth": 8, "ninth": 9, "tenth": 10}
LINE_LEN = 0.6                 # StopCube.py:247-248
CUBE_DIST = 0.3                # cube start to target centre, metres
INTERVALS = (60, 80, 120)      # StopCube.py:218
TOP_LO, TOP_HI = 0.020, 0.045  # cube-top pixel band (cube top at z 0.030-0.032 in the region table)
LINE_W = 0.035                 # half-width of the band around the line of motion
BUTTON_CLEAR = 0.05            # tracker ignores pixels this close (xy) to the button (the arm presses there)
PRESS_XY = 0.035               # press detection radius around the button (xy), metres
PRELOAD_Z = 0.050              # pre-contact eef height over the cap: above every height at which a press registers
CLOCK_OFFSET = 1               # episode clock = control step + 1, calibrated from episode outcomes: an episode
                               # without a press ends at control step mi*k, and the evaluator fails at clock > mi*k.
PRESS_Z = 0.036                # press detection height, calibrated from episode outcomes: a press registers at
                               # eef z <= 0.0372 and never at z >= 0.0398.


def parse_visit(instruction: str):
    """Read the visit number k from the ordinal word of the instruction (cross-check), or None."""
    for w, k in ORDINALS.items():
        if re.search(rf"\b{w}\b", instruction):
            return k
    return None


def scene_from_regions(regions, compiled=None):
    """Bind the scene of the field: top centres of target, cube and button, and the line of motion.

    Geometric binding (cross-check): target = low wide region; cube = cube-sized raised region about 0.30 m from
    it; button = the remaining cube-sized raised region. With `compiled` the compiled ids are used and every
    difference from the geometric binding is listed in `checks`.

    Raises:
        RuntimeError: If a compiled id is not in the region table or the scene cannot be bound.
    """
    def by_id(i):
        return next((r for r in regions if r["id"] == i), None)
    disks = [r for r in regions if r["top_z"] < 0.024 and max(r["half_extent"][:2]) > 0.025]
    target = max(disks, key=lambda r: r["n_pixels"]) if disks else None
    smalls = [r for r in regions if 0.025 < r["top_z"] < 0.045 and max(r["half_extent"][:2]) < 0.032]
    cube = button = None
    if target is not None and smalls:
        tc = np.array(target["centre"][:2])
        cube = min(smalls, key=lambda r: abs(np.linalg.norm(np.array(r["centre"][:2]) - tc) - CUBE_DIST))
        rest = [r for r in smalls if r is not cube]
        if rest:
            button = min(rest, key=lambda r: np.linalg.norm(np.array(r["centre"][:2]) - [-0.2, 0.0]))
    # The model's ids decide. The geometric binding above is a cross-check only: differences are logged here and
    # are shown to the model in a second compile call before control (tools/stopcube/crosscheck.py).
    checks = []
    if compiled is not None:
        rule = {"target": target, "cube": cube, "button": button}
        chosen = {}
        for key in ("target", "cube", "button"):
            c = by_id(compiled.get(key, -1))
            if c is None:
                raise RuntimeError(f"StopCube: compiled {key} id {compiled.get(key)} is not in the region table "
                                   "(no model decision: the episode is not run)")
            if rule[key] is None:
                checks.append(f"{key}: rule found none (model id {c['id']} used)")
            elif c["id"] != rule[key]["id"]:
                checks.append(f"{key}: model id {c['id']} disagrees with rule id {rule[key]['id']} (model used)")
            chosen[key] = c
        target, cube, button = chosen["target"], chosen["cube"], chosen["button"]
    if target is None or cube is None or button is None:
        raise RuntimeError("StopCube scene binding failed: " + str([r["id"] for r in regions]))
    t = np.array(target["centre"][:2], dtype=float)
    c = np.array(cube["centre"][:2], dtype=float)
    d = (t - c) / np.linalg.norm(t - c)
    return {"target": [float(v) for v in target["centre"]], "cube": [float(v) for v in cube["centre"]],
            "button": [float(v) for v in button["centre"]], "start": c.tolist(), "dir": d.tolist(),
            "ids": {"target": target["id"], "cube": cube["id"], "button": button["id"]}, "checks": checks}


def smoothstep_pos(t, mi):
    """Return the cube's along-line position (metres from the start) at clock t for move interval mi.

    Source: StopCube.py:411-422, statechange.py:1131-1210.
    """
    t = np.asarray(t, dtype=float)
    j = np.floor(t / mi)
    a = np.clip((t - j * mi) / mi, 0, 1)
    ss = a * a * (3 - 2 * a)
    return LINE_LEN * np.where(j % 2 == 0, ss, 1 - ss)


class CubeLineTracker:
    """Track the position of the sliding cube along its line from the front RGB-D frame (no simulator state)."""

    def __init__(self, scene):
        self.start = np.array(scene["start"], dtype=float)
        self.dir = np.array(scene["dir"], dtype=float)
        self.normal = np.array([-self.dir[1], self.dir[0]])
        self.button = np.array(scene["button"][:2], dtype=float)
        self.obs = []          # (step, s) with s relative to the reset measurement
        self.s0 = None

    def measure(self, o):
        """Return the cube's along-line position in one frame (metres from the line start), or None."""
        w = backproject(o.depth, o.extrinsic)
        z = w[..., 2]
        ok = np.isfinite(z) & (z > TOP_LO) & (z < TOP_HI)
        if not ok.any():
            return None
        xy = w[ok][:, :2]
        rel = xy - self.start
        s = rel @ self.dir
        n = rel @ self.normal
        keep = (np.abs(n) < LINE_W) & (s > -0.06) & (s < LINE_LEN + 0.06) & \
               (np.linalg.norm(xy - self.button, axis=1) > BUTTON_CLEAR)
        if keep.sum() < 8:
            return None
        return float(np.median(s[keep]))

    def observe(self, step, o):
        """Record one measurement relative to the first one and return it, or None if the cube is not seen."""
        s = self.measure(o)
        if s is None:
            return None
        if self.s0 is None:
            self.s0 = s
        self.obs.append((int(step), s - self.s0))
        return s - self.s0

    def fit(self):
        """Fit the move interval mi of the source's motion law to the measurements; offset = clock - step.

        Returns:
            The best fit (mi, offset, rms) with the best other interval for comparison, or None with fewer
            than 10 measurements. The fit is meaningful only once the motion is visible.
        """
        if len(self.obs) < 10:
            return None
        t = np.array([a for a, _ in self.obs], dtype=float)
        s = np.array([b for _, b in self.obs], dtype=float)
        best = []
        for mi in INTERVALS:
            for off in (CLOCK_OFFSET,):
                r = s - smoothstep_pos(t + off, mi)
                best.append((float(np.sqrt(np.mean(r ** 2))), mi, off))
        best.sort()
        rms, mi, off = best[0]
        second = next(b for b in best[1:] if b[1] != mi)
        return {"mi": mi, "offset": off, "rms": round(rms, 4), "second_mi": second[1],
                "second_rms": round(second[0], 4), "n": len(self.obs), "max_s": round(float(s.max()), 3)}


class StopCubeField:
    """Task field of StopCube.

    Args:
        compiled: The compiled decision (see the module docstring).
        regions: The region table of the reset frame.
        instruction: The task instruction.
        hover_dz: Height of the wait goal above the button top, metres.
        lead: Steps before the planned press at which the press stage starts.
        field_lead: Additional lead of the push stage, in steps.
        press_z: End-effector height below which a press is detected, metres.
        gate: Put a gate bump on the button during the wait stage.
        field_press: Enable the push stage (also requires field_contact).
        confident_rms: Largest fit residual (metres) at which the schedule is accepted.
        aim: Shift of the planned press step, in steps.
        ws_zmax: Upper height limit of the press workspaces, metres.
        preload, pre_lead, preload_z, preload_primitive: Preload stage shape (off in the delivered settings).
        press_prompt: Stage prompt of the arm and press stages; defaults to the instruction.
        arm_lead: Steps before the planned press at which the arm stage starts (0 disables it).
        floor: Put a thin floor bump on the cap during the arm stage.
        field_contact: Allow the field to press (COMPASS (adaptive W_k)).
        empty_press: Use an empty W_k for the press; the field presses at the planned step.
        empty_lead: Steps before the planned press at which the empty press stage starts.
        empty_shift: Shift of the start of the empty-workspace push, in steps.
    """

    def __init__(self, compiled: dict, regions: list, instruction: str, hover_dz: float = 0.05,
                 lead: int = 12, field_lead: int = 2, press_z: float = PRESS_Z, gate: bool = True,
                 field_press: bool = True, confident_rms: float = 0.02, aim: int = 0, ws_zmax: float = 0.30,
                 preload: bool = False, pre_lead: int = 24, preload_z: float = PRELOAD_Z,
                 press_prompt: str = None, preload_primitive: bool = False, arm_lead: int = 0,
                 floor: bool = True, field_contact: bool = True, empty_press: bool = False, empty_lead: int = 30,
                 empty_shift: int = 0):
        self.instruction = instruction
        # Every decision is the model's: an episode whose compiled.json is not a model answer is not run.
        if str(compiled.get("notes", "")).startswith("RULE FALLBACK") or compiled.get("visit") is None:
            raise RuntimeError("StopCube: no model decision for this episode (not a model answer, or no visit)")
        self.k = int(compiled["visit"])
        self.checks = []
        k_rule = parse_visit(instruction)
        if k_rule is None:
            self.checks.append("visit: rule could not parse the ordinal (model used)")
        elif k_rule != self.k:
            self.checks.append(f"visit: model {self.k} disagrees with rule {k_rule} (model used)")
        self.scene = scene_from_regions(regions, compiled)
        self.checks += self.scene["checks"]
        self.button = np.array(self.scene["button"], dtype=float)
        self.hover = self.button + [0, 0, hover_dz]
        self.lead, self.field_lead, self.press_z = lead, field_lead, press_z
        self.gate, self.field_press, self.confident_rms, self.aim = gate, field_press, confident_rms, aim
        self.ws_zmax = ws_zmax
        self.preload, self.pre_lead, self.preload_z = preload, pre_lead, preload_z
        self.pre_pose = np.array([self.button[0], self.button[1], preload_z])
        self.press_prompt, self.preload_primitive = press_prompt, preload_primitive
        self._preload_sent = False
        self.arm_lead = arm_lead
        self.use_floor = floor
        # field_contact False (COMPASS (fixed W_k)): the field never presses; every contact is the policy's.
        field_contact = field_contact and FIELD_CONTACT
        self.field_press = self.field_press and field_contact
        self.field_contact = field_contact
        self.empty_press, self.empty_lead, self.empty_shift = empty_press, empty_lead, empty_shift
        self.z_log = []          # (step, eef z) of every step: calibration of the press detection height
        self.tracker = CubeLineTracker(self.scene)
        self.schedule = None
        self.t_press = None
        self.name = "wait"
        self._changed = False
        self.pressed_at, self.pressed_by, self.press_z_meas = None, None, None
        self.field_actions = []
        self.descent_at, self.gate_z = None, None
        self._stage = self._build()

    # ---- field construction -------------------------------------------------
    def _gate_bump(self):
        """Build the gate bump that keeps chunks and corrections off the button during the wait stage."""
        c = np.array([self.button[0], self.button[1], self.button[2] / 2])
        return Bump("button gate", c, np.array([0.05, 0.05, 0.045]))

    def _floor_bump(self):
        """Build a thin bump on the cap: chunks may come down to about 1 mm above cap contact (eef z ~0.042)."""
        return Bump("cap floor", np.array([self.button[0], self.button[1], 0.030]), np.array([0.045, 0.045, 0.010]))

    def _build(self) -> Stage:
        if self.empty_press and self.name == "push":
            # Empty W_k: the field's target and gripper terms complete the stage.
            return Stage(self.name, self.pre_pose, [0.03] * 3, Workspace(self.pre_pose, 0.0, 0.0), [],
                         prompt=self.instruction, gripper=-1.0)
        if self.arm_lead and self.name in ("arm", "press"):
            # The policy keeps its own hover and descent. With floor true a thin bump on the cap holds an early
            # descent about 1 mm above contact (corrections go to the pre-contact pose) until T_k - lead.
            floor = self.name == "arm" and self.use_floor
            return Stage(self.name, self.pre_pose, [0.06] * 3,
                         Workspace(self.pre_pose, 0.06, self.ws_zmax, guard=0.5 if floor else 0.0),
                         [self._floor_bump()] if floor else [], prompt=self.press_prompt or self.instruction,
                         gripper=-1.0)
        if self.preload and self.name in ("preload", "press"):
            floor = self.name == "preload"
            return Stage(self.name, self.pre_pose, [0.03] * 3,
                         Workspace(self.pre_pose, 0.03, self.preload_z + 0.01, guard=0.5 if floor else 0.0),
                         [self._floor_bump()] if floor else [],
                         prompt=(self.press_prompt or self.instruction) if self.name == "press" else self.instruction,
                         gripper=-1.0)
        ws_guard = 0.5 if (self.name == "wait" and self.gate) else 0.0
        bumps = [self._gate_bump()] if (self.name == "wait" and self.gate) else []
        return Stage(self.name, self.hover, [0.06] * 3, Workspace(self.hover, 0.06, self.ws_zmax, guard=ws_guard), bumps,
                     prompt=self.instruction, gripper=-1.0)

    def stage(self) -> Stage:
        """Return the field of the current stage."""
        return self._stage

    def stage_changed(self) -> bool:
        """Return whether the stage changed since the last call, and clear the flag."""
        changed, self._changed = self._changed, False
        return changed

    def ledger(self) -> dict:
        """Return the stage ledger for the run record."""
        return {"stage": self.name, "visit": self.k, "schedule": self.schedule, "t_press_planned": self.t_press,
                "pressed_at": self.pressed_at, "descent_at": self.descent_at, "pressed_by": self.pressed_by, "press_z": self.press_z_meas,
                "presses": [self.pressed_by] if self.pressed_by else [], "field_actions": self.field_actions,
                "checks": self.checks, "ids": self.scene["ids"],
                "field_contact": self.field_contact, "empty_press": self.empty_press, "z_tail": self.z_log[-12:]}

    def _go(self, name):
        self.name, self._changed = name, True
        self._stage = self._build()

    # ---- per-step rules ------------------------------------------------------
    def update(self, o) -> list:
        """Track the cube, fit the schedule, detect the press and advance the stages by the planned press step.

        Returns:
            Event strings for the run log.
        """
        events = []
        self.z_log.append((int(o.step), round(float(o.p[2]), 4)))
        if self.name != "done":
            self.tracker.observe(o.step, o)
            fit = self.tracker.fit()
            if fit and fit["max_s"] > 0.05 and fit["rms"] < self.confident_rms and fit["second_rms"] > 2 * fit["rms"]:
                t_new = int(fit["mi"] * (self.k - 1) + fit["mi"] // 2 - fit["offset"]) + self.aim
                if t_new != self.t_press:
                    events.append(f"schedule fit mi {fit['mi']} offset {fit['offset']} rms {fit['rms']} "
                                  f"(next {fit['second_mi']} rms {fit['second_rms']}), press planned at step {t_new}")
                    self.t_press = t_new
                self.schedule = fit
        near = np.linalg.norm(o.p[:2] - self.button[:2]) < PRESS_XY
        if self.name in ("arm", "press") and self.descent_at is None and o.p[2] < self.gate_z - 0.01:
            self.descent_at = o.step
            events.append(f"policy descends below {self.gate_z - 0.01:.3f} at step {o.step} (planned press {self.t_press})")
        if self.name in ("wait", "preload", "arm", "press", "push") and near and o.p[2] < self.press_z and self.pressed_at is None:
            self.pressed_at, self.press_z_meas = o.step, round(float(o.p[2]), 4)
            self.pressed_by = "field" if self.name == "push" else "policy"
            events.append(f"press detected at step {o.step} (eef z {o.p[2]:.3f}, planned {self.t_press}) "
                          f"by {self.pressed_by} in stage {self.name}")
            self._go("done")
        elif self.name == "wait" and self.empty_press and self.t_press is not None and \
                o.step >= self.t_press - self.empty_lead:
            events.append(f"press stage with an empty policy workspace from step {o.step}: the field moves to the "
                          f"pre-contact pose and presses at the planned step {self.t_press} (eef z {o.p[2]:.3f})")
            self._go("push")
        elif self.name == "wait" and self.preload and self.t_press is not None and \
                o.step >= self.t_press - self.pre_lead:
            events.append(f"preload: field brings the gripper to {self.preload_z:.3f} over the cap at step {o.step} "
                          f"(planned press {self.t_press})")
            self._go("preload")
        elif self.name == "wait" and self.arm_lead and self.t_press is not None and \
                o.step >= self.t_press - self.arm_lead:
            self.gate_z = float(o.p[2])
            events.append(f"armed at step {o.step}: press prompt, floor on the cap (planned press {self.t_press}, "
                          f"eef z {o.p[2]:.3f})")
            self._go("arm")
        elif self.name == ("preload" if self.preload else "arm" if self.arm_lead else "wait") and \
                self.t_press is not None and \
                o.step >= self.t_press - self.lead:
            self.gate_z = self.gate_z if self.arm_lead else float(o.p[2])
            events.append(f"gate opens at step {o.step} (planned press {self.t_press}, eef z {o.p[2]:.3f})")
            self._go("press")
        elif self.name in ("arm", "press") and self.field_press and \
                o.step >= self.t_press - self.field_lead - self._push_steps(o) and \
                (not self._descending(o) or o.step >= self.t_press + 2 or (self.arm_lead and self.name == "press")):
            events.append(f"no policy press by step {o.step}: field pushes")
            self._go("push")
        elif self.name == "push" and self._push_end is not None and o.step >= self._push_end:
            events.append(f"field push ended without a detected press (eef z {o.p[2]:.3f})")
            self._go("done")
        return events

    _push_end = None
    _last_z = None

    def _descending(self, o):
        """Return whether the policy is on its way down in the arm stage (the push then waits for it)."""
        if self.arm_lead:
            return o.p[2] < self.gate_z - 0.02
        return self.preload and o.p[2] < self.preload_z - 0.004

    def _push_steps(self, o):
        """Return the steps of a field push from the current height (1.2 cm per step, the correction speed limit)."""
        return max(int(np.ceil((o.p[2] - (self.press_z - 0.012)) / 0.012)), 2)

    def forced_plan(self, o):
        """Return the field primitive to execute now (preload move, push, hold after the press), or None."""
        if self.name == "preload" and self.preload_primitive and not self._preload_sent:
            # Field motion (no contact): straight to 1 cm above cap contact, then hold until the gate opens.
            self._preload_sent = True
            n = max(int(np.ceil(np.linalg.norm(self.pre_pose - o.p) / 0.012)), 1)
            pts = [o.p + (self.pre_pose - o.p) * k / n for k in range(1, n + 1)]
            hold = max(self.t_press - self.lead - o.step - len(pts), 0) + 2
            pts += [self.pre_pose] * hold
            self.field_actions.append(f"preload move at step {o.step} ({n} steps, hold {hold})")
            return {"name": "field moves to the pre-contact pose", "points": pts, "grippers": [-1.0] * len(pts)}
        if self.name == "push" and self.empty_press and self._push_end is None:
            n = max(int(np.ceil((self.preload_z - (self.press_z - 0.012)) / 0.012)), 2)
            start = self.t_press - n + self.empty_shift      # first push point executes at this step
            if o.step < start:
                pts, p = [], o.p.copy()
                for _ in range(min(start - o.step, 4)):     # 1.2 cm per step towards the pre-contact pose, then hold
                    d = self.pre_pose - p
                    dist = float(np.linalg.norm(d))
                    p = p + (d * (0.012 / dist) if dist > 0.012 else d)
                    pts.append(p.copy())
                return {"name": "field moves to the pre-contact pose", "points": pts, "grippers": [-1.0] * len(pts)}
            b = self.button
            down = [np.array([b[0], b[1], z]) for z in np.linspace(o.p[2], self.press_z - 0.012, n + 1)[1:]]
            pts = down + [down[-1]] * 6
            self._push_end = o.step + len(pts)
            self.field_actions.append(f"push at step {o.step} from z {o.p[2]:.3f} ({n} points, planned press {self.t_press})")
            return {"name": "push the button (field, empty workspace)", "points": pts, "grippers": [-1.0] * len(pts)}
        if self.name == "push" and self._push_end is None:
            self.field_actions.append(f"push at step {o.step}")
            b = self.button
            n = self._push_steps(o)
            down = [np.array([b[0], b[1], z]) for z in np.linspace(o.p[2], self.press_z - 0.012, n + 1)[1:]]
            pts = down + [down[-1]] * 6
            self._push_end = o.step + len(pts)
            return {"name": "field pushes the button", "points": pts, "grippers": [-1.0] * len(pts)}
        if self.name == "done":
            up = np.array([o.p[0], o.p[1], max(o.p[2], self.hover[2])])
            pts = [o.p + (up - o.p) * k / 8 for k in range(1, 9)] + [up] * 8
            return {"name": "hold after the press", "points": pts, "grippers": [-1.0] * len(pts)}
        return None
