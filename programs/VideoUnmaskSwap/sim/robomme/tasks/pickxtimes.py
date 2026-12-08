"""Task field for RoboMME PickXtimes: pick the named cube, place it on the target N times, press the button.

Compiled once before execution (one model decision per layout):
  {"target_cube": id, "place_target": id, "button": id, "repeat": N, "non_target_cubes": [ids]}
The ids refer to the region table of the reset frame.

Stages k of the field state z = (k, m):
  pick  : target potential 5 cm above the target cube; non-target bumps on the other cubes and the button
  place : target potential above the target disk while carrying; same non-target set
  press : target potential 5 cm above the button; the target cube joins the non-target set
Stage ledger m: completed placements against N, and who closed the gripper in each grasp. A placement
is counted when the gripper opens within 5 cm of the disk. Transition predicates use only measured
gripper feedback and the measured end-effector position. Grasping, placing and pressing inside W_k are
left to the policy.
"""
from __future__ import annotations

import re

import numpy as np

from field import Bump, Stage, Workspace
from perception import detect_regions
from tasks.common import FIELD_CONTACT

CUBE = 0.04                 # cube edge, metres (perceived top at z = 0.042)
APPROACH = 0.05             # stage goal height above the object top, where W_k hands over to the policy
HOLD_MIN, HOLD_MAX = 0.010, 0.033   # finger opening while a cube is held, metres
OPEN_MIN = 0.036            # finger opening of an open gripper, metres
MARGIN = 0.02               # safety margin of the non-target bumps, metres
DWELL_MAX = 64              # steps holding over the placement goal before the gripper term releases


def region(regions, rid):
    """Return the entry of the region table with id `rid`."""
    return next(r for r in regions if r["id"] == rid)


class PickXtimesField:
    """Task field of PickXtimes.

    Args:
        compiled: The compiled decision (see the module docstring).
        regions: The region table of the reset frame.
        instruction: The task instruction.
        stage_prompts: Use the stage prompts l_k instead of the instruction.
        dwell_release: Enable the place-stage release after DWELL_MAX steps.
        escalate: Enable the pick-stage retry budget (bounded recovery).
        relocalise: Re-localise the target cube before each pick query.
    """

    def __init__(self, compiled: dict, regions: list, instruction: str, stage_prompts: bool = False,
                 dwell_release: bool = True, escalate: bool = False, relocalise: bool = False):
        self.escalate = escalate
        self.level, self.leave_rejects = 0, 0     # pick-stage retry level and departures from W_k at this level
        self.grasps = []                          # who closed the gripper in each completed pick
        self.instruction = instruction
        self.dwell_release = dwell_release
        # Stage prompts l_k in the policy's training wording. The count lives in the stage ledger, so each
        # stage prompt states only the next step: pick and place use the repeating wording, press the
        # single-action one.
        single = re.sub(r", repeating this (pick-and-place )?action \w+ times", "", instruction)
        many = single.replace(" on the target,", " on the target, repeating this action five times,")
        self.prompts = {"pick": instruction, "place": instruction, "press": instruction}
        if stage_prompts:
            self.prompts = {"pick": many, "place": many, "press": single}
        self.N = int(compiled["repeat"])
        self.count = 0
        self.cube = np.array(region(regions, compiled["target_cube"])["centre"], dtype=float)  # top centre
        self.disk = np.array(region(regions, compiled["place_target"])["centre"], dtype=float)
        self.button = np.array(region(regions, compiled["button"])["centre"], dtype=float)
        self.others = [np.array(region(regions, i)["centre"], dtype=float) for i in compiled.get("non_target_cubes", [])]
        self.cube_colour = region(regions, compiled["target_cube"])["colour"]
        self.relocalise = relocalise
        self.name = "pick"
        self._changed = False
        self.hold_steps = 0
        self.grasp_z = None
        self.release_z = None   # gripper height at the last release: centre of the released cube's bump
        self.carry_z = None     # gripper height at which the carried cube was grasped
        self.dwell = 0          # steps spent holding the cube over the placement goal
        self._stage = self._build()

    # ---- stage potential: target term, non-target bumps, policy workspace ----
    def _cube_bump(self, name, top_centre, centre_z=None):
        c = np.array([top_centre[0], top_centre[1], top_centre[2] / 2 if centre_z is None else centre_z])
        return Bump(name, c, np.array([CUBE / 2 + MARGIN, CUBE / 2 + MARGIN, 0.07]))

    def _button_bump(self):
        c = np.array([self.button[0], self.button[1], self.button[2] / 2])
        return Bump("button", c, np.array([0.04, 0.04, 0.07]))

    def _build(self) -> Stage:
        others = [self._cube_bump(f"cube{i}", c) for i, c in enumerate(self.others)]
        if self.name == "pick":
            goal = self.cube + [0, 0, APPROACH]
            return Stage("pick", goal, [0.06] * 3, Workspace(goal, 0.06, 0.30), others + [self._button_bump()],
                         prompt=self.prompts[self.name], gripper=1.0)
        if self.name == "place":
            goal = self.disk + [0, 0, CUBE + APPROACH]
            return Stage("place", goal, [0.06] * 3, Workspace(goal, 0.06, 0.30), others + [self._button_bump()],
                         prompt=self.prompts[self.name], gripper=-1.0)
        goal = self.button + [0, 0, APPROACH]
        return Stage("press", goal, [0.06] * 3, Workspace(goal, 0.06, 0.30),
                     others + [self._cube_bump("target_cube", self.cube, self.release_z)], prompt=self.prompts[self.name], gripper=None)

    def stage(self) -> Stage:
        """Return the field of the current stage."""
        return self._stage

    def stage_changed(self) -> bool:
        """Return whether the stage changed since the last call, and clear the flag."""
        changed, self._changed = self._changed, False
        return changed

    def ledger(self) -> dict:
        """Return the stage ledger for the run record."""
        return {"stage": self.name, "count": self.count, "repeat": self.N, "grasps": self.grasps}

    def before_query(self, o) -> list:
        """Re-localise the target cube before a pick-stage policy query.

        A released cube can settle away from the release position, so the target term follows the cube's
        colour region (bound at compile time) in the front RGB-D frame. The update is skipped while the
        gripper is within 3 cm of the cube top.

        Returns:
            Event strings for the run log.
        """
        if not self.relocalise or self.name != "pick" or o.p[2] < self.cube[2] + 0.03:
            return []
        cands = [r for r in detect_regions(o.rgb, o.depth, o.extrinsic)
                 if r.kind == "raised" and r.colour == self.cube_colour and 0.03 < r.top_z < 0.075
                 and np.linalg.norm(np.array(r.centre[:2]) - self.cube[:2]) < 0.12]
        if not cands:
            return []
        best = min(cands, key=lambda r: np.linalg.norm(np.array(r.centre[:2]) - self.cube[:2]))
        moved = float(np.linalg.norm(np.array(best.centre[:2]) - self.cube[:2]))
        if moved < 0.008:
            return []
        self.cube = np.array(best.centre, dtype=float)
        self._stage = self._build()
        return [f"target cube re-localised by {moved:.3f} m"] if moved > 0.02 else []

    def on_decision(self, dec: dict):
        """Count chunk-test rejections that leave W_k in the pick stage (the retry budget)."""
        if self.name == "pick" and not dec["accept"] and dec["reason"] == "leaves workspace":
            self.leave_rejects += 1

    def _go(self, name):
        self.name, self._changed = name, True
        self.hold_steps, self.grasp_z = 0, None
        self.level, self.leave_rejects = 0, 0
        self._stage = self._build()

    # ---- transition predicates E_k and ledger update (measured feedback only) --
    def update(self, o) -> list:
        """Evaluate the transition predicates E_k on measured feedback and update the stage ledger.

        pick -> place: the cube is held for 5 steps and lifted by 3 cm. place -> pick or press: the
        gripper opens (the placement counts within 5 cm of the disk); a gripper that closes on nothing
        returns to pick.

        Returns:
            Event strings for the run log.
        """
        events = []
        holding = o.cmd_gripper < 0 and HOLD_MIN < o.finger < HOLD_MAX
        self.hold_steps = self.hold_steps + 1 if holding else 0
        if self.name == "pick":
            if self.hold_steps == 5:
                self.grasp_z = o.p[2]
            if self.hold_steps >= 5 and self.grasp_z is not None and o.p[2] > self.grasp_z + 0.03:
                who = ("policy", "policy at the grasp pose", "field")[self.level]
                self.grasps.append(who)
                events.append(f"grasped and lifted (finger {o.finger:.3f}), closed by {who}")
                carry_z = self.grasp_z
                self._go("place")
                self.carry_z, self.dwell = carry_z, 0
        elif self.name == "place":
            over = np.linalg.norm(o.p[:2] - self.disk[:2]) < 0.03
            self.dwell = self.dwell + 1 if (holding and over) else self.dwell
            if o.finger > OPEN_MIN and o.cmd_gripper > 0:
                d = float(np.linalg.norm(o.p[:2] - self.disk[:2]))
                self.cube = np.array([o.p[0], o.p[1], CUBE + 0.002])
                # The gripper is still around the cube; centre the cube's bump at gripper height so that
                # moving away from it is downhill.
                self.release_z = float(min(o.p[2], CUBE))
                if d < 0.05:
                    self.count += 1
                    events.append(f"released on target (xy error {d:.3f}), count {self.count}/{self.N}")
                else:
                    events.append(f"released off target (xy error {d:.3f}), not counted")
                self._go("press" if self.count >= self.N else "pick")
            elif o.cmd_gripper < 0 and o.finger <= HOLD_MIN and self.hold_steps == 0:
                events.append("gripper closed on nothing while carrying: back to pick")
                self._go("pick")
        return events

    # ---- field primitives: place-stage gripper term, pick-stage retry budget --
    def forced_plan(self, o):
        """Return the field primitive to execute now, or None.

        Place stage: after DWELL_MAX steps holding the cube over the placement goal, the gripper term
        lowers it to the grasp height and opens. Pick stage: the retry budget (`escalate`).
        """
        if self.name == "pick" and self.escalate:
            return self._pick_recovery(o)
        if not self.dwell_release or self.name != "place" or self.dwell < DWELL_MAX or self.carry_z is None:
            return None
        self.dwell = 0
        low = np.array([self.disk[0], self.disk[1], self.carry_z + 0.012])
        n = max(int(np.ceil(np.linalg.norm(low - o.p) / 0.012)), 1)
        down = [o.p + (low - o.p) * k / n for k in range(1, n + 1)]
        points = down + [low] * 6 + [low + [0, 0, 0.01 * k] for k in range(1, 7)]
        grippers = [-1.0] * len(down) + [1.0] * 12
        return {"name": "release over the placement goal", "points": points, "grippers": grippers}

    # ---- recovery stage of the pick stage (retry budget) ----------------------
    def _pick_recovery(self, o):
        """Bounded recovery after departures from W_k without a grasp.

        After two departures, the field moves the open gripper to the grasp pose and hands over again (the
        policy closes). Under COMPASS (adaptive W_k) a further departure empties W_k: the field's target and
        gripper terms close the gripper at the grasp pose and lift.
        """
        if self.level == 0 and self.leave_rejects < 2:
            return None
        if self.level == 1 and self.leave_rejects < 1:
            return None
        if self.level >= 2 and self.leave_rejects < 1:
            return None
        self.leave_rejects = 0
        self.level = min(self.level + 1, 2 if FIELD_CONTACT else 1)
        grasp = np.array([self.cube[0], self.cube[1], self.cube[2] - 0.024])   # just below the cube centre
        above = np.array([grasp[0], grasp[1], max(self.cube[2] + APPROACH, grasp[2])])
        pts, p = [], o.p.copy()
        for target in (above, grasp):
            n = max(int(np.ceil(np.linalg.norm(target - p) / 0.012)), 1)
            pts += [p + (target - p) * k / n for k in range(1, n + 1)]
            p = target
        grippers = [1.0] * len(pts)
        if self.level == 1:
            return {"name": "re-handoff at the grasp pose", "points": pts + [grasp] * 4, "grippers": grippers + [1.0] * 4}
        pts += [grasp] * 8 + [grasp + [0, 0, 0.01 * k] for k in range(1, 9)]
        return {"name": "field closes the gripper and lifts", "points": pts, "grippers": grippers + [-1.0] * 16}
