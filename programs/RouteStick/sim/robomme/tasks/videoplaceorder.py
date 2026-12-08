"""Task field for RoboMME VideoPlaceOrder: place the named cube on the disk that received it k-th in the demonstration.

The target is that disk wherever it is now; in hard episodes two disks exchange places after the
demonstration.

Compiled decision (one model call per layout, before control; evidence from the demonstration tracker
tools/videoplaceorder/demo_order.py, cross-checked by tools/videoplaceorder/crosscheck.py):
  {"cube": id, "other_cubes": [ids], "placement_order": [ids], "ordinal": k, "target": id,
   "other_targets": [ids], "tracker_agrees": bool, "notes": str}
The ids refer to the region table of the reset frame (after the demonstration).

Stages k of the field state z = (k, m):
  stage pick  : goal 5 cm above the cube's top; bumps on the other cubes; policy workspace r 6 cm
  stage place : goal 5 cm above a cube resting on the target disk, gripper closed; bumps on the other cubes
                and on every other disk (putting the cube down near one fails); policy workspace r 5 cm
                (the evaluator's radius) with a guard against reaching into a neighbouring disk
  stage done  : cube released on the target; the field lifts the open gripper if it stays low
Gripper term: in the place stage the gripper stays closed outside the place workspace while the cube is carried.
Recoveries: pick retry ladder (tasks.common.PickRecovery) plus a pick timeout; a release off target sends
the field back to pick (cube re-localised by colour in the front RGB-D frame); holding over the goal for
DWELL_MAX steps without a release makes the field lower and open (this runs with a fixed W_k as well:
the gripper term opening over the placement goal after a stage timeout).
Stage ledger m: grasps (who closed), releases_by (who opened over the target), placements (xy error).
Transitions use only gripper feedback, the measured end-effector position and the front RGB-D frame.
Grasping and placing inside W_k are left to the policy.
"""
from __future__ import annotations

import numpy as np

from field import Bump, Stage, Workspace
from tasks.common import PickRecovery, box_bump, line, relocalise

CUBE = 0.04                 # cube edge length, metres
APPROACH = 0.05             # hand-over height above the object top (as in tasks.common)
DISK_TOP = 0.009            # target disk top height, metres
DISK_R = 0.04               # target disk radius, metres
HOLD_MIN, HOLD_MAX = 0.010, 0.033   # finger opening while a cube is held, metres
OPEN_MIN = 0.036            # finger opening of an open gripper, metres
MARGIN = 0.02               # safety margin of the non-target bumps, metres
DROP_R = 0.05               # evaluator: cube within 5 cm (xy) of the disk centre
DWELL_MAX = 64              # steps holding over the placement goal before the field releases
PICK_DWELL_MAX = 160        # steps inside the pick workspace without a grasp before the retry ladder steps up


def region(regions, rid):
    """Return the entry of the region table with id `rid`."""
    return next(r for r in regions if r["id"] == rid)


class VideoPlaceOrderField:
    """Task field of VideoPlaceOrder.

    Args:
        compiled: The compiled decision (see the module docstring).
        regions: The region table of the reset frame.
        instruction: The task instruction.
        place_radius: Radius of the place workspace, metres.
        dwell_max: Steps holding over the placement goal before the field releases.
        pick_dwell_max: Steps inside the pick workspace without a grasp before the recovery ladder steps up.
    """

    def __init__(self, compiled: dict, regions: list, instruction: str, place_radius: float = 0.05,
                 dwell_max: int = DWELL_MAX, pick_dwell_max: int = PICK_DWELL_MAX):
        self.instruction = instruction
        cube = region(regions, compiled["cube"])
        self.colour = cube["colour"]
        self.cube = np.array(cube["centre"], dtype=float)                 # top centre
        self.others = [np.array(region(regions, i)["centre"], dtype=float) for i in compiled.get("other_cubes", [])]
        self.target = np.array(region(regions, compiled["target"])["centre"], dtype=float)
        self.wrong = [np.array(region(regions, i)["centre"], dtype=float) for i in compiled.get("other_targets", [])]
        self.place_radius, self.dwell_max, self.pick_dwell_max = place_radius, dwell_max, pick_dwell_max
        self.recovery = PickRecovery(lift=0.08)
        self.name = "pick"
        self._changed = False
        self.hold_steps, self.grasp_z, self.carry_z = 0, None, None
        self.dwell, self.pick_dwell = 0, 0
        self.grasps, self.releases_by, self.placements = [], [], []
        self.field_release = False
        self._stage = self._build()

    # ---- field construction -------------------------------------------------
    def _disk_bump(self, name, c):
        """Build the non-target bump of a disk that is not the target."""
        return Bump(name, np.array([c[0], c[1], DISK_TOP / 2]), np.array([DISK_R + MARGIN, DISK_R + MARGIN, 0.07]))

    def _build(self) -> Stage:
        cubes = [box_bump(f"cube{i}", c) for i, c in enumerate(self.others)]
        if self.name == "pick":
            goal = self.cube + [0, 0, APPROACH]
            return Stage("pick", goal, [0.06] * 3, Workspace(goal, 0.06, 0.30), cubes,
                         prompt=self.instruction, gripper=1.0)
        goal = np.array([self.target[0], self.target[1], DISK_TOP + CUBE + APPROACH])
        disks = [self._disk_bump(f"disk{i}", c) for i, c in enumerate(self.wrong)]
        if self.name == "place":
            return Stage("place", goal, [0.06] * 3, Workspace(goal, self.place_radius, 0.30, guard=0.5),
                         cubes + disks, prompt=self.instruction, gripper=-1.0)
        return Stage("done", goal + [0, 0, 0.05], [0.06] * 3, Workspace(goal, 0.06, 0.30), cubes + disks,
                     prompt=self.instruction, gripper=1.0)

    def stage(self) -> Stage:
        """Return the field of the current stage."""
        return self._stage

    def stage_changed(self) -> bool:
        """Return whether the stage changed since the last call, and clear the flag."""
        changed, self._changed = self._changed, False
        return changed

    def ledger(self) -> dict:
        """Return the stage ledger for the run record."""
        return {"stage": self.name, "grasps": self.grasps, "releases_by": self.releases_by,
                "placements": self.placements}

    def on_decision(self, dec):
        """Count departures from W_k without a grasp (pick recovery ladder)."""
        if self.name == "pick":
            self.recovery.note(dec)

    def _go(self, name):
        self.name, self._changed = name, True
        self.hold_steps, self.dwell, self.pick_dwell = 0, 0, 0
        if name == "pick":
            self.recovery.reset()
            self.grasp_z = None
        self._stage = self._build()

    # ---- image predicate before a pick query -------------------------------
    def before_query(self, o) -> list:
        """Re-localise the cube by colour before a pick query while the gripper is high.

        Returns:
            Event strings for the run log.
        """
        if self.name != "pick" or o.p[2] < self.cube[2] + 0.03:
            return []
        now = relocalise(o, self.cube, self.colour)
        if now is None:
            return []
        moved = float(np.linalg.norm(now[:2] - self.cube[:2]))
        if moved < 0.008:
            return []
        self.cube = now
        self._stage = self._build()
        return [f"cube re-localised by {moved:.3f} m"] if moved > 0.02 else []

    # ---- transition predicates (measured feedback only) ---------------------
    def update(self, o) -> list:
        """Evaluate the transition predicates E_k on measured feedback and update the stage ledger.

        pick -> place: the cube is held for 5 steps and lifted by 3 cm. place -> done: the gripper opens
        within DROP_R of the target; a release elsewhere or a closure on nothing returns to pick.

        Returns:
            Event strings for the run log.
        """
        events = []
        holding = o.cmd_gripper < 0 and HOLD_MIN < o.finger < HOLD_MAX
        if self.name == "place" and o.cmd_gripper > 0 and self.hold_steps > 0:
            # The opening command over a held cube: the evaluator usually ends the episode on this step,
            # before the finger reading passes OPEN_MIN, so the ledger records who opened here.
            d = float(np.linalg.norm(o.p[:2] - self.target[:2]))
            who = "field" if self.field_release else "policy"
            self.releases_by.append(who)
            self.placements.append(round(d, 3))
            events.append(f"gripper opened over a held cube by {who} (xy error to the target {d:.3f}, z {o.p[2]:.3f})")
        self.hold_steps = self.hold_steps + 1 if holding else 0
        if self.name == "pick":
            if self._stage.workspace.contains(o.p) and not holding:
                self.pick_dwell += 1
            if self.hold_steps == 5:
                self.grasp_z = o.p[2]
            if self.hold_steps >= 5 and self.grasp_z is not None and o.p[2] > self.grasp_z + 0.03:
                who = self.recovery.who
                self.grasps.append(who)
                events.append(f"grasped and lifted (finger {o.finger:.3f}, z {o.p[2]:.3f}), closed by {who}")
                carry = self.grasp_z
                self._go("place")
                self.carry_z = carry
        elif self.name == "place":
            d = float(np.linalg.norm(o.p[:2] - self.target[:2]))
            if holding and d < 0.03:
                self.dwell += 1
            if o.finger > OPEN_MIN and o.cmd_gripper > 0:
                who = "field" if self.field_release else "policy"
                self.field_release = False
                if d < DROP_R:
                    events.append(f"released on the target by {who} (xy error {d:.3f}, z {o.p[2]:.3f})")
                    self._go("done")
                else:
                    near = min([float(np.linalg.norm(o.p[:2] - w[:2])) for w in self.wrong] or [1.0])
                    events.append(f"released off the target by {who} (xy error {d:.3f}, nearest other disk {near:.3f}): back to pick")
                    self.cube = np.array([o.p[0], o.p[1], CUBE + 0.002])
                    self._go("pick")
            elif o.cmd_gripper < 0 and o.finger <= HOLD_MIN and self.hold_steps == 0:
                events.append(f"gripper closed on nothing while carrying (finger {o.finger:.3f}): back to pick")
                self._go("pick")
        return events

    # ---- field primitives ---------------------------------------------------
    def forced_plan(self, o):
        """Return the field primitive to execute now (pick recovery, retreat, release over the goal), or None."""
        if self.name == "pick":
            if self.hold_steps > 0:
                return None
            if self.pick_dwell >= self.pick_dwell_max:        # stage timeout: hovering without a grasp
                self.pick_dwell = 0
                self.recovery.rejects = max(self.recovery.rejects, 2)
            return self.recovery.plan(o, self.cube)
        if self.name == "done":
            if o.p[2] < 0.09 and o.finger > OPEN_MIN:          # move the open gripper away from the cube
                up = np.array([o.p[0], o.p[1], 0.14])
                pts = line(o.p.copy(), up)
                return {"name": "retreat after the release", "points": pts, "grippers": [1.0] * len(pts)}
            return None
        if self.dwell < self.dwell_max or self.carry_z is None:
            return None
        self.dwell = 0
        self.field_release = True
        low = np.array([self.target[0], self.target[1], self.carry_z + 0.012])
        down = line(o.p.copy(), low)
        points = down + [low] * 6 + [low + [0, 0, 0.012 * k] for k in range(1, 7)]
        return {"name": "release over the placement goal", "points": points,
                "grippers": [-1.0] * len(down) + [1.0] * 12}

    def gripper(self, o, cmd: float) -> float:
        """Apply the gripper term: keep the carried cube gripped until the gripper is inside the place workspace."""
        if self.name == "place" and cmd > 0 and not self._stage.workspace.contains(o.p) and not self.field_release:
            return -1.0
        return cmd
