"""Task field for RoboMME SwingXtimes: swing the named cube between the right and left targets N times.

The cube is picked, carried from the right-side target to the left-side target N times, put down on the
left target, and then the button is pressed.

Compiled once before control (skills/sim/robomme/swingxtimes, one model decision per layout):
  {"target_cube": id or -1, "right_target": id, "left_target": id, "button": id, "repeat": N,
   "non_target_cubes": [ids], "notes": str}
The ids refer to the region table of the reset frame. The decision is used as compiled. The colour word and
N are also read from the instruction, and the two targets are checked against world y ("right" is the
robot's right = smaller world y); these checks only log (`checks`), and a disagreement is shown to the
model in one second call before control (tools/swingxtimes/crosscheck.py).

Evaluator (robomme_env/SwingXtimes.py, utils/subgoal_evaluate_func.py):
  pick    : target cube centre z > 0.05 and grasped
  swing   : N x (right, left): cube centre within 0.03 m (xy) of the target centre and below z = 0.12
  put down: cube not grasped, cube z <= 0.2, tcp z > 0.05
  button  : button depth > 0.005
  fails   : any other cube picked up, button pressed before the button stage, more than 2N landings. A
            landing is counted on entry (0.03 m / z 0.12) with exit hysteresis (0.04 m / z 0.3); the landed
            target is drawn red for 20 steps after the cube was last on it.

Runtime perception (rules on measured feedback and the front RGB-D frame, zero VLM queries in the loop):
  - cube detection by colour at top-face height (tasks/binfill.py detect_cubes): all cubes at the first
    query (cubes missing from the reset region table are added), and re-localisation before pick queries;
  - landing: the stage's target disk shows red pixels at disk height (the benchmark's highlight) after
    having been clear in this stage, or geometrically: holding, gripper within 0.02 m (xy) of the target
    centre and below z = 0.10.

Stages k of the field state z = (k, m):
  pick     : target potential 5 cm above the cube; non-target bumps on the other cubes and the button
  right<k> : target potential 0.15 m above the right target; bumps on the left target, other cubes, button
  left<k>  : target potential 0.15 m above the left target;  bumps on the right target, other cubes, button
  putdown  : target potential above the left target at cube height + 5 cm; bumps on the right target, other
             cubes, button
  press    : target potential 5 cm above the button; bumps on every cube including the released one
Stage ledger m: landings (side, index, how detected, measured values), who closed each grasp, releases,
field primitives, gripper-term overrides. Grasping, carrying and pressing inside W_k are left to the policy.
"""
from __future__ import annotations

import re

import numpy as np
from PIL import Image

import runtime
from field import Bump, Stage, Workspace
from perception import backproject
from tasks.binfill import detect_cubes
from tasks.common import APPROACH, CUBE, HOLD_MAX, HOLD_MIN, OPEN_MIN, PickRecovery, box_bump, line, region

WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
         "ten": 10}
SWING_Z = 0.15              # hand-over height over a target (cube centre above the 0.12 m landing threshold)
LAND_XY, LAND_Z = 0.02, 0.10  # geometric landing rule (stricter than the evaluator's 0.03 / 0.12)
DISK_R = 0.04               # target disk radius (cube_half_size * 2)
RED_MIN = 12                # red disk-height pixels that mean "highlighted" (the log shows the measured counts)
DWELL_MAX = 64              # steps holding over the left target in putdown before the field releases
LOW_HZ = 0.033              # half-height of the low bumps while carrying (option low_bumps)
SWING_TIMEOUT = 240         # steps in one swing stage without a landing before the field lands the cube


# ---- gripper term while carrying (option gripper_hold) ---------------------------------------------
# The runtime executes accepted policy chunks unchanged and has no hook for their gripper channel. To keep
# the gripper closed during the swing stages, this module wraps Episode.step when it is imported; run.py
# imports it only in processes that run SwingXtimes.
_ACTIVE = {"task": None}
_orig_step = runtime.Episode.step


def _step_with_gripper_term(self, action):
    """Execute `runtime.Episode.step` with the gripper channel closed while the gripper term holds it."""
    task = _ACTIVE["task"]
    # The gripper term is a field action: COMPASS only, never in the language or waypoint arms.
    if task is not None and getattr(self, "mode", "field") == "field" and task.hold_gripper() \
            and float(np.asarray(action)[7]) > 0:
        action = np.array(action, dtype=np.float64).copy()
        action[7] = -1.0
        task.gripper_overrides += 1
    return _orig_step(self, action)


runtime.Episode.step = _step_with_gripper_term


def parse_instruction(text: str):
    """Read the colour word and the number of swings from the instruction (used as a cross-check)."""
    colour = re.search(r"pick up the (\w+) cube", text)
    count = re.search(r"repeating this [\w-]+ motion (\w+) times", text)
    n = 1 if count is None else WORDS.get(count.group(1), int(count.group(1)) if count.group(1).isdigit() else 1)
    return (colour.group(1) if colour else None), n


def _hsv(rgb):
    """Return hue (degrees), saturation and value (0-1) images of an RGB image."""
    hsv = np.array(Image.fromarray(np.ascontiguousarray(rgb)).convert("HSV")).astype(np.float64)
    return hsv[..., 0] * 360 / 255, hsv[..., 1] / 255, hsv[..., 2] / 255


def red_disk_pixels(o, centre):
    """Count the red pixels at disk height (world z < 0.03) within the disk radius of `centre` (front RGB-D)."""
    world = backproject(o.depth, o.extrinsic)
    near = (np.linalg.norm(np.nan_to_num(world[..., :2], nan=9.0) - np.asarray(centre)[:2], axis=-1) < DISK_R + 0.005) \
        & (np.nan_to_num(world[..., 2], nan=9.0) < 0.03)
    if not near.any():
        return 0
    hue, sat, val = _hsv(o.rgb)
    red = ((hue < 12) | (hue > 345)) & (sat > 0.55) & (val > 0.3)
    return int(np.sum(red & near))


class SwingXtimesField:
    """Task field of SwingXtimes: the current stage and the landing ledger.

    Transitions use measured gripper feedback and the front RGB-D frame only.

    Args:
        compiled: The compiled decision (see the module docstring).
        regions: The region table of the reset frame.
        instruction: The task instruction.
        stage_prompts: Use the stage prompts l_k in the policy's training wording.
        highlight: Detect a landing by the target's highlight.
        recovery: Enable the pick recovery ladder.
        dwell_release: Let the field release after holding over the left target for DWELL_MAX steps.
        swing_timeout: Let the field land the cube after SWING_TIMEOUT steps in a swing stage.
        arm_after_leaving, tight_putdown, low_bumps, gripper_hold: See the comments in the constructor.
        instruction_rule: Take the colour, N and sides from the instruction rules instead of the compiled
            decision.
    """

    def __init__(self, compiled: dict, regions: list, instruction: str, stage_prompts: bool = True,
                 highlight: bool = True, recovery: bool = True, dwell_release: bool = True,
                 swing_timeout: bool = True, arm_after_leaving: bool = False, tight_putdown: bool = False,
                 low_bumps: bool = False, gripper_hold: bool = False, instruction_rule: bool = False):
        self.instruction = instruction
        self.use_highlight, self.use_recovery = highlight, recovery
        self.dwell_release, self.swing_timeout = dwell_release, swing_timeout
        # arm_after_leaving: the bump on the target just landed on is armed only once the gripper has left
        # its support; armed at once, it would reject the chunk that carries the cube away from it.
        self.arm_after_leaving, self.armed = arm_after_leaving, True
        # tight_putdown: the put-down stage keeps the gripper where the last left landing happened, inside
        # the evaluator's exit hysteresis (0.04 m, z 0.3): leaving and coming back would be a new landing.
        self.tight_putdown, self.land_xy = tight_putdown, None
        # low_bumps: while carrying, the button and the other cubes get low bumps (half-height 0.033 m: the
        # bump is below EPS_BUMP above z = 0.09, where the carried cube clears them). The standard 0.07 m
        # half-height reaches z = 0.17, into the path of swings that pass near the button between the targets.
        self.low_bumps = low_bumps
        # gripper_hold: gripper term of the swing stages, which keeps the gripper closed until the put-down stage.
        self.gripper_hold, self.gripper_overrides, self.empty_steps = gripper_hold, 0, 0
        _ACTIVE["task"] = self
        self.checks = []
        # The compiled decision is used as given (repeat, which disk is right/left, which cube). The regular
        # expression on the instruction and the world-y order of the disks are cross-checks that only log
        # ("DISAGREE ..." in `checks`); a disagreement is resolved before control by one second model call
        # (tools/swingxtimes/crosscheck.py), whose answer is the compiled.json read here.
        # instruction_rule=True lets the rules decide instead.
        rule_colour, rule_n = parse_instruction(instruction)
        model_n = int(compiled["repeat"])
        tc = compiled.get("target_cube", -1)
        has_tc = tc not in (-1, None) and any(r["id"] == tc for r in regions)
        # The cube colour the field detects during control is that of the region the model bound as the
        # named cube (the schema has no separate colour field). Without such a region there is no compiled
        # colour and the episode is not run.
        model_colour = region(regions, tc)["colour"] if has_tc else None
        if model_colour is None and not instruction_rule:
            raise RuntimeError("compile output names no target cube region: no model colour decision")
        use = "instruction rule" if instruction_rule else "model"
        if model_n != rule_n:
            self.checks.append(f"DISAGREE repeat: model {model_n} vs instruction rule {rule_n}; using {use}")
        if model_colour != rule_colour:
            self.checks.append(f"DISAGREE colour: model's cube region {model_colour} vs instruction rule {rule_colour}; using {use}")
        self.N, self.colour = (rule_n, rule_colour) if instruction_rule else (model_n, model_colour)
        colour = self.colour
        a = np.array(region(regions, compiled["right_target"])["centre"], dtype=float)
        b = np.array(region(regions, compiled["left_target"])["centre"], dtype=float)
        if a[1] > b[1]:
            # The robot's right is the smaller world y (SwingXtimes.py:296-307).
            self.checks.append(f"DISAGREE sides: model's right target y {a[1]:.3f} > left target y {b[1]:.3f}; using {use}")
            if instruction_rule:
                a, b = b, a
        self.targets = {"right": a, "left": b}
        self.button = np.array(region(regions, compiled["button"])["centre"], dtype=float)
        self.cube = np.array(region(regions, tc)["centre"], dtype=float) if has_tc else None
        self.others = [np.array(region(regions, i)["centre"], dtype=float) for i in compiled.get("non_target_cubes", [])
                       if any(r["id"] == i for r in regions)]
        # Stage prompts l_k in the policy's own training wording (utils/task_goal.py). The ledger counts the
        # landings, so pick and swing stages use the repeated-swing form and the transitions end the swings
        # after N. Put-down and press use the single-swing form, which ends with putting the cube down on the
        # left target.
        single = (f"pick up the {colour} cube, move it to the top of the right-side target, then put it down on "
                  f"the left-side target, finally press the button to stop")
        many = (f"pick up the {colour} cube, move it to the top of the right-side target, then move it to the top "
                f"of the left-side target, repeating this back-and-forth motion five times, finally press the "
                f"button to stop")
        self.prompts = {"pick": many, "swing": many, "putdown": single, "press": single} if stage_prompts else \
            {k: instruction for k in ("pick", "swing", "putdown", "press")}
        if stage_prompts and self.N == 1:
            self.prompts.update(pick=instruction, swing=instruction)
        self.recovery = PickRecovery()
        self.after_grasp = ("swing", "right", 1)
        self.pending_drop = None
        self._land_by = "policy"
        self.name, self.side, self.k = "pick", None, 0
        self._changed, self._init = False, False
        self.hold_steps, self.grasp_z, self.carry_z = 0, None, None
        self.stage_steps, self.dwell = 0, 0
        self.red_clear, self.red_max = False, 0
        self.release_xy, self.release_z = None, None
        self.landings, self.grasps, self.releases, self.primitives = [], [], [], []
        self._stage = self._build()

    # ---- field construction -------------------------------------------------------------------
    def _target_bump(self, side):
        """Build the non-target bump over a target disk, tall enough to cover the landing zone."""
        t = self.targets[side]
        return Bump(f"{side}_target", np.array([t[0], t[1], 0.0]), np.array([DISK_R + 0.02, DISK_R + 0.02, 0.14]))

    def _build(self) -> Stage:
        others = [box_bump(f"cube{i}", c) for i, c in enumerate(self.others)]
        button = box_bump("button", self.button, half_xy=0.02)
        if self.low_bumps and self.name in ("swing", "putdown"):
            for b in others + [button]:
                b.half = np.array([b.half[0], b.half[1], LOW_HZ])
        if self.name == "pick":
            cube = self.cube if self.cube is not None else np.array([-0.1, 0.0, CUBE])
            goal = cube + [0, 0, APPROACH]
            return Stage("pick", goal, [0.06] * 3, Workspace(goal, 0.06, 0.30), others + [button],
                         prompt=self.prompts["pick"], gripper=1.0)
        if self.name == "swing":
            t = self.targets[self.side]
            goal = np.array([t[0], t[1], SWING_Z])
            other = "left" if self.side == "right" else "right"
            bumps = others + [button] + ([self._target_bump(other)] if self.armed else [])
            return Stage(f"{self.side}{self.k}", goal, [0.06] * 3, Workspace(goal, 0.06, 0.30),
                         bumps, prompt=self.prompts["swing"], gripper=-1.0)
        if self.name == "putdown":
            t = self.targets["left"]
            bumps = others + [button] + ([self._target_bump("right")] if self.armed else [])
            if self.tight_putdown and self.land_xy is not None:
                goal = np.array([self.land_xy[0], self.land_xy[1], CUBE + APPROACH])
                return Stage("putdown", goal, [0.06] * 3, Workspace(goal, 0.015, 0.28),
                             bumps, prompt=self.prompts["putdown"], gripper=-1.0)
            goal = np.array([t[0], t[1], CUBE + APPROACH])
            return Stage("putdown", goal, [0.06] * 3, Workspace(goal, 0.06, 0.30),
                         bumps, prompt=self.prompts["putdown"], gripper=-1.0)
        goal = self.button + [0, 0, APPROACH]
        bumps = list(others)
        if self.release_xy is not None:
            bumps.append(box_bump("target_cube", [self.release_xy[0], self.release_xy[1], CUBE],
                                  centre_z=self.release_z))
        return Stage("press", goal, [0.06] * 3, Workspace(goal, 0.06, 0.30), bumps,
                     prompt=self.prompts["press"], gripper=None)

    def stage(self) -> Stage:
        """Return the field of the current stage."""
        return self._stage

    def hold_gripper(self) -> bool:
        """Return whether the gripper term holds the gripper closed at this step."""
        return self.gripper_hold and self.name == "swing"

    def stage_changed(self) -> bool:
        """Return whether the stage changed since the last call, and clear the flag."""
        changed, self._changed = self._changed, False
        return changed

    def ledger(self) -> dict:
        """Return the stage ledger for the run record."""
        return {"stage": self._stage.name, "N": self.N, "colour": self.colour, "checks": self.checks,
                "gripper_overrides": self.gripper_overrides,
                "landings": self.landings, "grasps": self.grasps, "releases": self.releases,
                "primitives": self.primitives}

    def _go(self, name, side=None, k=None):
        self.name, self.side, self._changed = name, side, True
        if k is not None:
            self.k = k
        self.hold_steps, self.grasp_z, self.stage_steps, self.dwell = 0, None, 0, 0
        self.red_clear, self.red_max = False, 0
        self.armed = not (self.arm_after_leaving and name in ("swing", "putdown") and self.landings)
        self.recovery.reset()
        self._stage = self._build()

    # ---- image predicates ---------------------------------------------------------------------
    def _detect(self, o):
        """Detect the cubes on the table, ignoring the area under a low gripper."""
        excl = (o.p[:2], 0.035) if o.p[2] < 0.12 else None
        return detect_cubes(o.rgb, o.depth, o.extrinsic, exclude=excl)

    def before_query(self, o) -> list:
        """Run the image predicates before a policy query: detect all cubes at the first query, then
        re-localise the target cube before pick queries while the gripper is high.

        Returns:
            Event strings for the run log.
        """
        ev = []
        if not self._init:
            # Detect all cubes in the first frame; cubes missing from the reset region table are added.
            self._init = True
            cubes = self._detect(o)
            mine = [c for c in cubes if c["colour"] == self.colour]
            if mine:
                ref = self.cube if self.cube is not None else mine[0]["centre"]
                best = min(mine, key=lambda c: np.linalg.norm(c["centre"][:2] - ref[:2]))
                if self.cube is None:
                    ev.append(f"target cube found by colour at {np.round(best['centre'][:2], 3).tolist()}")
                self.cube = best["centre"]
            others = [c["centre"] for c in cubes if c["colour"] != self.colour]
            extra = [c for c in others if all(np.linalg.norm(c[:2] - x[:2]) > 0.03 for x in self.others)]
            if extra:
                ev.append(f"{len(extra)} non-target cube(s) not in the reset regions added")
            self.others += extra
            self._stage = self._build()
            return ev
        if self.name == "pick" and self.cube is not None and o.p[2] > self.cube[2] + 0.04:
            mine = [c for c in self._detect(o) if c["colour"] == self.colour
                    and np.linalg.norm(c["centre"][:2] - self.cube[:2]) < 0.12]
            if mine:
                best = min(mine, key=lambda c: np.linalg.norm(c["centre"][:2] - self.cube[:2]))
                moved = float(np.linalg.norm(best["centre"][:2] - self.cube[:2]))
                if moved > 0.008:
                    self.cube = best["centre"]
                    self._stage = self._build()
                    if moved > 0.02:
                        ev.append(f"target cube re-localised by {moved:.3f} m")
        return ev

    def on_decision(self, dec):
        """Count departures from W_k without a grasp (pick recovery ladder)."""
        if self.name == "pick":
            self.recovery.note(dec)

    # ---- transitions (measured feedback only) -------------------------------------------------
    def update(self, o) -> list:
        """Evaluate the transition predicates E_k on measured feedback and update the stage ledger.

        pick -> swing: the cube is held for 5 steps and lifted by 3 cm. swing -> next swing or putdown: a
        landing on the stage's target (highlight or geometry). putdown -> press: the gripper opens. A drop
        during a swing stage returns to pick.

        Returns:
            Event strings for the run log.
        """
        events = []
        self.stage_steps += 1
        holding = o.cmd_gripper < 0 and HOLD_MIN < o.finger < HOLD_MAX
        self.hold_steps = self.hold_steps + 1 if holding else 0
        opened = o.finger > OPEN_MIN and o.cmd_gripper > 0
        if self.name == "pick" and self.pending_drop is not None:
            side, k, step0 = self.pending_drop
            red = red_disk_pixels(o, self.targets[side])
            if red >= RED_MIN:
                self.pending_drop = None
                self.landings.append({"side": side, "k": k, "step": o.step, "via": "highlight after a drop",
                                      "red_px": red, "by": "drop"})
                events.append(f"dropped cube landed on the {side} target (red px {red})")
                if side == "left" and k >= self.N:
                    self.release_xy, self.release_z = self.cube[:2].copy(), CUBE
                    self.releases.append({"step": o.step, "dropped": True})
                    self._go("press")
                    return events
                self.after_grasp = ("swing", "left", k) if side == "right" else ("swing", "right", k + 1)
            elif o.step - step0 > 25:
                self.pending_drop = None
        if self.name == "pick":
            if self.hold_steps == 5:
                self.grasp_z = o.p[2]
            if self.hold_steps >= 5 and self.grasp_z is not None and o.p[2] > self.grasp_z + 0.03:
                who = self.recovery.who if self.use_recovery else "policy"
                self.grasps.append(who)
                events.append(f"grasped and lifted (finger {o.finger:.3f}, z {o.p[2]:.3f}), closed by {who}")
                carry = self.grasp_z
                self._go(*self.after_grasp)
                self.carry_z = carry
            return events
        if self.name in ("swing", "putdown") and opened:
            # The gripper opened: the release in putdown, a drop in a swing stage.
            xy = o.p[:2].copy()
            if self.name == "putdown":
                self.release_xy, self.release_z = xy, float(min(o.p[2], CUBE))
                d = float(np.linalg.norm(xy - self.targets["left"][:2]))
                self.releases.append({"step": o.step, "xy_to_left": round(d, 3), "z": round(float(o.p[2]), 3)})
                events.append(f"released (gripper z {o.p[2]:.3f}, {d:.3f} m from the left target): press next")
                self._go("press")
                return events
            events.append(f"cube dropped during {self._stage.name} at {np.round(xy, 3).tolist()}: pick again")
            self.cube = np.array([xy[0], xy[1], CUBE + 0.002])
            # Resume the same swing stage after the re-grasp, unless the falling cube lands on the target: the
            # evaluator counts that landing, so the highlight is watched for a few steps after the drop.
            self.after_grasp = ("swing", self.side, self.k)
            self.pending_drop = (self.side, self.k, o.step)
            self._go("pick")
            return events
        if self.name in ("swing", "putdown") and not self.armed:
            other = "right" if self.name == "putdown" or self.side == "left" else "left"
            if np.linalg.norm(o.p[:2] - self.targets[other][:2]) > 2.5 * (DISK_R + 0.02):
                self.armed = True
                self._stage = self._build()
        if self.name == "swing" and self.gripper_hold:
            # With the gripper held closed, a lost cube shows as fully closed fingers; go back to pick.
            self.empty_steps = self.empty_steps + 1 if (o.cmd_gripper < 0 and o.finger <= HOLD_MIN) else 0
            if self.empty_steps >= 5:
                self.empty_steps = 0
                events.append(f"cube lost during {self._stage.name} (finger {o.finger:.3f}): pick again")
                self.cube = np.array([o.p[0], o.p[1], CUBE + 0.002])
                self.after_grasp = ("swing", self.side, self.k)
                self._go("pick")
                return events
        if self.name == "swing":
            t = self.targets[self.side]
            dxy = float(np.linalg.norm(o.p[:2] - t[:2]))
            red = red_disk_pixels(o, t) if self.use_highlight and dxy < 0.15 else 0
            if red < 3:
                self.red_clear = True
            self.red_max = max(self.red_max, red)
            via = None
            if self.use_highlight and self.red_clear and red >= RED_MIN:
                via = "highlight"
            elif holding and dxy < LAND_XY and o.p[2] < LAND_Z:
                via = "geometry"
            if via:
                self.landings.append({"side": self.side, "k": self.k, "step": o.step, "via": via, "red_px": red,
                                      "xy": round(dxy, 3), "z": round(float(o.p[2]), 3), "by": self._land_by})
                events.append(f"landing {self.side} {self.k}/{self.N} via {via} (red px {red}, xy {dxy:.3f}, "
                              f"z {o.p[2]:.3f}, steps in stage {self.stage_steps})")
                self._land_by = "policy"
                if self.side == "right":
                    self._go("swing", "left", self.k)
                elif self.k < self.N:
                    self._go("swing", "right", self.k + 1)
                else:
                    self.land_xy = o.p[:2].copy()
                    self._go("putdown")
            return events
        if self.name == "putdown":
            spot = self.land_xy if (self.tight_putdown and self.land_xy is not None) else self.targets["left"][:2]
            over = np.linalg.norm(o.p[:2] - spot) < 0.03
            self.dwell = self.dwell + 1 if (holding and over) else self.dwell
        return events

    # ---- field primitives ---------------------------------------------------------------------
    def forced_plan(self, o):
        """Return the field primitive to execute now (pick recovery, timeout landing, put-down release), or None."""
        if self.name == "pick" and self.use_recovery and self.cube is not None:
            plan = self.recovery.plan(o, self.cube)
            if plan:
                self.primitives.append({"step": o.step, "name": plan["name"]})
            return plan
        if self.name == "swing" and self.swing_timeout and self.stage_steps > SWING_TIMEOUT:
            # Stage timeout: the field carries the cube onto the target (counted as a field landing).
            self.stage_steps = 0
            t = self.targets[self.side]
            above = np.array([t[0], t[1], max(o.p[2], SWING_Z)])
            low = np.array([t[0], t[1], 0.09])
            pts = line(o.p.copy(), above) + line(above, low) + [low] * 4
            self._land_by = "field"
            self.primitives.append({"step": o.step, "name": f"field lands the cube on {self.side}"})
            return {"name": f"field lands the cube on the {self.side} target", "points": pts,
                    "grippers": [-1.0] * len(pts)}
        if self.name == "putdown" and self.dwell_release and self.dwell >= DWELL_MAX and self.carry_z is not None:
            self.dwell = 0
            t = self.land_xy if (self.tight_putdown and self.land_xy is not None) else self.targets["left"]
            low = np.array([t[0], t[1], self.carry_z + 0.012 + 0.009])
            down = line(o.p.copy(), low)
            pts = down + [low] * 6 + [low + [0, 0, 0.01 * k] for k in range(1, 7)]
            self.primitives.append({"step": o.step, "name": "release over the left target"})
            return {"name": "release over the left target", "points": pts, "grippers": [-1.0] * len(down) + [1.0] * 12}
        return None
