"""Task field for RoboMME VideoPlaceButton: place the named cube on the disk the demonstration names.

The target is the disk the cube was dropped on right before or after the button press in the demonstration.
The disks are identical, and in hard episodes two of them exchange places.

Compiled decision (one model call per layout, before control, tools/videoplacebutton/model_compile.py; the
demonstration tracker tools/videoplacebutton/place_tracks.py and the region table only cross-check it and supply
disk positions):
  {"target_cube": id, "place_target": id, "other_targets": [ids], "non_target_cubes": [ids], "button": id,
   "decided_by": "model", "place_xy": [x, y], "other_disk_xy": [[x, y], ...], ...}
The ids refer to the region table of the reset frame (after the demonstration).

Stages k of the field state z = (k, m):
  stage pick    : goal 5 cm above the target cube; bumps on the other cubes and the button
  stage place   : goal above the compiled disk while carrying; low bumps on the other disks (in our rollouts a
                  release near another disk ended the episode in failure), bumps on the other cubes and the
                  button; tight workspace (every release the policy made inside it ended in success)
  stage retreat : after a release on the disk: goal straight up; the gripper term keeps the gripper open
Recovery: the pick retry ladder (tasks.common.PickRecovery) and a place timeout (the field lowers the held cube
and opens over the disk). Option field_contact (default True): when False the field never closes on the cube
(the retry ladder stops at re-handoff); the release over the placement goal stays.
Stage ledger m: grasps (who closed), releases seen by the field (the episode usually ends first).
Transitions use only gripper feedback, the measured end-effector position and, before each pick query, the
front RGB-D image (re-localise the cube by colour). Grasping and placing inside W_k are left to the policy.
"""
from __future__ import annotations

import numpy as np

from field import Bump, Stage, Workspace
from tasks.common import (APPROACH, CUBE, HOLD_MAX, HOLD_MIN, OPEN_MIN, PickRecovery, box_bump, line, region,
                          relocalise)

DISK_TOP = 0.009            # measured region top of a target disk, metres
# Release radii measured on the original RoboMME (TCP xy at the gripper-open command vs our disk estimate; 377
# releases of earlier rollouts and 84 offset-probe releases on dev episodes 0-7, compass2/measure/probe_release.py):
DROP_RADIUS = 0.044         # every release within 0.044 of the placement disk ended the episode in success; from
                            # 0.044 to 0.055 outcomes were mixed, from 0.056 on none of 21 ended it
DISK_BUMP_HALF = 0.056      # wrong-disk bump: releases up to 0.051 from another disk ended in failure, from 0.050
                            # on some did not; the largest failing offset plus 5 mm
DISK_BUMP_HALF_Z = 0.05     # low bump: carrying over a disk at 0.10 m and above stays free
DWELL_MAX = 64              # steps holding over the placement goal before the field releases


class NoContactRecovery(PickRecovery):
    """Pick recovery ladder without field contact.

    Level 2 (the field closes and lifts) is replaced by another re-hand-over at the grasp pose, so every
    closure on the cube is the policy's.
    """

    def plan(self, o, top_centre):
        """Return the next recovery primitive, restarting at level 1 instead of escalating to level 2."""
        if self.level >= 1 and self.rejects >= 1:
            self.level = 0        # PickRecovery.plan escalates to 1 again, i.e. a fresh re-hand-over
            self.rejects = 2
        return super().plan(o, top_centre)


class VideoPlaceButtonField:
    """Task field of VideoPlaceButton.

    Args:
        compiled: The compiled decision (see the module docstring).
        regions: The region table of the reset frame.
        instruction: The task instruction.
        place_radius: Radius of the place workspace and of the dwell region, metres.
        guard: Workspace guard of the place stage (see `field.Workspace`).
        relocalise_cube: Re-localise the target cube before each pick query.
        retreat: Add the retreat stage after a release on the disk.
        field_contact: Allow the field to close the gripper on the cube (pick recovery level 2).
        premise_check: Check on every step that the disks stay on their compiled places (tasks/vpb_premises.py).
        rebuild: Optional model rebuild for a break the exchange reading cannot resolve.
        log: Optional log callable.
        step_limit: The episode's control step limit (bounds the hold of a premise break).
    """

    def __init__(self, compiled: dict, regions: list, instruction: str, place_radius: float = 0.03,
                 guard: float = 0.5, relocalise_cube: bool = True, retreat: bool = True, field_contact: bool = True,
                 premise_check: bool = True, rebuild=None, log=None, step_limit: int | None = None, trace=None):
        self.instruction = instruction
        if compiled.get("decided_by") != "model":     # every decision is the model's (model_compile.py)
            raise RuntimeError("no model decision for this episode (compiled.json not decided by the model)")
        tc = region(regions, compiled["target_cube"])
        self.colour = tc["colour"]
        self.cube = np.array(tc["centre"], dtype=float)                       # top centre
        # Disk centres: from the demonstration tracker when attached (tools/videoplacebutton/attach_xy.py; the
        # reset region table can split a disk that a cube touches in the image), else the region centres.
        if compiled.get("place_xy") is not None:
            self.disk = np.array(list(compiled["place_xy"]) + [DISK_TOP], dtype=float)
            self.wrong = [np.array(list(xy) + [DISK_TOP], dtype=float) for xy in compiled["other_disk_xy"]]
        else:
            self.disk = np.array(region(regions, compiled["place_target"])["centre"], dtype=float)
            self.wrong = [np.array(region(regions, i)["centre"], dtype=float) for i in compiled["other_targets"]]
        self.others = [np.array(region(regions, i)["centre"], dtype=float) for i in compiled["non_target_cubes"]]
        ids = {r["id"] for r in regions}
        self.button = np.array(region(regions, compiled["button"])["centre"], dtype=float) \
            if compiled.get("button") in ids else None
        self.place_radius, self.guard = place_radius, guard
        self.relocalise_cube, self.retreat = relocalise_cube, retreat
        # field_contact False: the field never closes on the cube (re-hand-over, waiting and opening over the
        # placement goal remain).
        self.field_contact = field_contact
        self.recovery = PickRecovery() if field_contact else NoContactRecovery()
        self.grasps, self.releases = [], []
        self.name = "pick"
        self._changed = False
        self.hold_steps, self.grasp_z, self.carry_z, self.dwell = 0, None, None, 0
        self.release_p = None
        # Premise of the compiled decision: the disks stay on the places seen at the reset frame
        # (tasks/vpb_premises.py). Checked on every step; a break is resolved by the exchange reading, else by a
        # model rebuild (`rebuild`, given by the caller), and the release is held until it is resolved.
        self.monitor = None
        if premise_check and compiled.get("place_xy") is not None:
            from tasks.vpb_premises import DiskPlaceMonitor
            self.monitor = DiskPlaceMonitor(self.disk[:2], [w[:2] for w in self.wrong], rebuild=rebuild, log=log,
                                            step_limit=step_limit, trace=trace)
        self._stage = self._build()

    # ---- field construction -------------------------------------------------
    def _bumps(self, with_disks: bool):
        """Build the non-target bumps: other cubes, the button and, with `with_disks`, the other disks."""
        bumps = [box_bump(f"cube{k}", c) for k, c in enumerate(self.others)]
        if self.button is not None:
            bumps.append(Bump("button", np.array([self.button[0], self.button[1], self.button[2] / 2]),
                              np.array([0.04, 0.04, 0.07])))
        if with_disks:
            bumps += [Bump(f"disk{k}", np.array([d[0], d[1], 0.0]),
                           np.array([DISK_BUMP_HALF, DISK_BUMP_HALF, DISK_BUMP_HALF_Z])) for k, d in enumerate(self.wrong)]
        return bumps

    def _build(self) -> Stage:
        if self.name == "pick":
            goal = self.cube + [0, 0, APPROACH]
            return Stage("pick", goal, [0.06] * 3, Workspace(goal, 0.06, 0.30), self._bumps(False),
                         prompt=self.instruction, gripper=1.0)
        if self.name == "place":
            goal = np.array([self.disk[0], self.disk[1], DISK_TOP + CUBE + APPROACH])
            return Stage("place", goal, [0.06] * 3, Workspace(goal, self.place_radius, 0.30, guard=self.guard),
                         self._bumps(True), prompt=self.instruction, gripper=-1.0)
        goal = self.release_p + [0, 0, 0.10]
        return Stage("retreat", goal, [0.06] * 3, Workspace(goal, 0.04, 0.40), self._bumps(False),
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
        led = {"stage": self.name, "grasps": self.grasps, "releases": self.releases}
        if self.monitor is not None:
            led["premises"] = self.monitor.ledger()
        return led

    def _go(self, name):
        self.name, self._changed = name, True
        self.hold_steps, self.dwell = 0, 0
        self.recovery.reset()
        self._stage = self._build()

    # ---- image predicate before each pick query --------------------------------
    def before_query(self, o) -> list:
        """Re-localise the target cube by colour before a pick query while the gripper is high.

        Returns:
            Event strings for the run log.
        """
        if not self.relocalise_cube or self.name != "pick" or o.p[2] < self.cube[2] + 0.03:
            return []
        new = relocalise(o, self.cube, self.colour)
        if new is None:
            return []
        moved = float(np.linalg.norm(new[:2] - self.cube[:2]))
        if moved < 0.008:
            return []
        self.cube = new
        self._stage = self._build()
        return [f"target cube re-localised by {moved:.3f} m"] if moved > 0.02 else []

    def on_decision(self, dec):
        """Count departures from W_k without a grasp (pick recovery ladder)."""
        if self.name == "pick":
            self.recovery.note(dec)

    # ---- transition predicates (measured feedback only) ---------------------
    def update(self, o) -> list:
        """Evaluate the transition predicates E_k on measured feedback and update the stage ledger.

        pick -> place: the cube is held for 5 steps and lifted by 3 cm. place -> retreat: the gripper opens
        within DROP_RADIUS of the disk; a release elsewhere or a closure on nothing returns to pick.

        Returns:
            Event strings for the run log.
        """
        events = []
        if self.monitor is not None and self.name != "retreat":     # after the release the disks no longer matter
            events += self.monitor.observe(o)
            if self.monitor.changed:      # the target disk or the layout changed: new placement goal and bumps
                k = self.monitor.target
                self.disk = np.array(list(self.monitor.places[k]) + [DISK_TOP], dtype=float)
                self.wrong = [np.array(list(p) + [DISK_TOP], dtype=float)
                              for i, p in enumerate(self.monitor.places) if i != k]
                if self.name == "place":
                    self.dwell = 0        # the dwell timeout counts over the new placement goal only
                    self._stage = self._build()
                    self._changed = True  # the runtime drops the remaining plan and queries the policy anew
        holding = o.cmd_gripper < 0 and HOLD_MIN < o.finger < HOLD_MAX
        self.hold_steps = self.hold_steps + 1 if holding else 0
        if self.name == "pick":
            if self.hold_steps == 5:
                self.grasp_z = o.p[2]
            if self.hold_steps >= 5 and self.grasp_z is not None and o.p[2] > self.grasp_z + 0.03:
                self.grasps.append(self.recovery.who)
                events.append(f"grasped and lifted (finger {o.finger:.3f}, z {o.p[2]:.3f}), closed by {self.recovery.who}")
                carry_z = self.grasp_z
                self._go("place")
                self.carry_z = carry_z
        elif self.name == "place":
            d = float(np.linalg.norm(o.p[:2] - self.disk[:2]))
            if holding and d < self.place_radius:
                self.dwell += 1
            if o.finger > OPEN_MIN and o.cmd_gripper > 0:
                wrong = min((float(np.linalg.norm(o.p[:2] - w[:2])) for w in self.wrong), default=9.0)
                self.releases.append({"step": o.step, "xy_error": round(d, 3), "nearest_wrong_disk": round(wrong, 3),
                                      "z": round(float(o.p[2]), 3), "by": getattr(self, "_release_by", "policy")})
                self._release_by = "policy"
                if d < DROP_RADIUS:
                    events.append(f"released on the disk (xy error {d:.3f}, z {o.p[2]:.3f})")
                    self.release_p = o.p.copy()
                    if self.retreat:
                        self._go("retreat")
                else:
                    events.append(f"released off the disk (xy error {d:.3f}, nearest wrong disk {wrong:.3f}): back to pick")
                    self.cube = np.array([o.p[0], o.p[1], CUBE + 0.002])
                    self._go("pick")
            elif o.cmd_gripper < 0 and o.finger <= HOLD_MIN and self.hold_steps == 0:
                events.append(f"gripper closed on nothing while carrying (finger {o.finger:.3f}): back to pick")
                self._go("pick")
        return events

    # ---- gripper term: keep the gripper open while leaving the placed cube -----
    def gripper(self, o, cmd: float) -> float:
        """Apply the gripper term: keep the gripper open in the retreat stage."""
        if self.name == "retreat":
            return 1.0
        if self.name == "place" and self.monitor is not None and self.monitor.open:
            return -1.0           # premise broken and not yet resolved: keep holding the cube
        return cmd

    # ---- field primitives ------------------------------------------------------
    def forced_plan(self, o):
        """Return the field primitive to execute now (pick recovery, release over the disk), or None."""
        if self.name == "pick":
            return None if self.hold_steps > 0 else self.recovery.plan(o, self.cube)
        if self.name != "place" or self.dwell < DWELL_MAX or self.carry_z is None:
            return None
        if self.monitor is not None and self.monitor.open:
            return None
        # Stage timeout: held over the disk for DWELL_MAX steps without a release. Lower and open.
        self.dwell = 0
        self._release_by = "field"
        low = np.array([self.disk[0], self.disk[1], self.carry_z + DISK_TOP + 0.012])
        down = line(o.p.copy(), low)
        up = [low + [0, 0, 0.012 * k] for k in range(1, 9)]
        return {"name": "release over the placement goal", "points": down + [low] * 6 + up,
                "grippers": [-1.0] * len(down) + [1.0] * (6 + len(up))}
