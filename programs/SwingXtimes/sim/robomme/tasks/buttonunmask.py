"""Task field for RoboMME ButtonUnmask: press the button, then lift the container hiding the named cube.

An episode names one or two cubes, and their containers are lifted in that order.

Compiled once before execution (one model decision per layout, from the reset frame):
  {"button": id, "targets": [cube region ids in order], "non_target_cubes": [ids], "notes": str}
The ids refer to the region table of the reset frame, in which the containers are lifted away and the cubes are
visible. Every container comes back down at the place of the cube it hides (episode steps 0-32), so a cube's
position at reset is the position of its container afterwards.

Stages k of the field state z = (k, m):
  press     : goal 5 cm above the button; bumps on every known container place
  pick_i    : goal 5 cm above the container on target cube i; bumps on every other container (the cube
              places from the compile step plus containers seen in the front camera during control); after a
              closure on the rim it becomes lift_i (goal above the closure, gripper term closed)
  putdown_i : (two-target episodes) goal above the place the container came from, gripper closed
Stage ledger m: presses_by, grasps (who closed the gripper on each lifted container), lifts_by, releases_by.
Transition predicates use the measured end-effector position, the finger opening and the gripper command only.
Pressing, grasping and lifting inside W_k are left to the policy.
"""
from __future__ import annotations

import numpy as np

from field import Bump, Stage, Workspace
from perception import detect_regions
from tasks.common import FIELD_CONTACT, PickRecovery, line

APPROACH = 0.05             # hand-over height above the object top, metres
CONT_TOP = 0.075            # container top (measured from front depth after the drop: 0.073-0.075)
CONT_HALF = 0.026           # container half width (measured: 0.023-0.026)
BUTTON_TOP = 0.034          # button top height, metres
LIFT = 0.110                # rise of the tip above the rim closure at which the container counts as lifted
                            # (in successful rollouts the evaluator registered the lift at rises of 0.105-0.110)
CARRY_RISE = 0.13           # goal of the lift sub-stage above the rim closure
CARRY_MAX = 48              # steps holding the rim without reaching the lift before the field raises the container
OPEN_MIN = 0.036            # finger opening of an open gripper, metres
MARGIN = 0.02               # safety margin of the non-target bumps, metres
DWELL_MAX = 64              # steps holding over the put-down goal before the gripper term releases
PRESS_XY = 0.035            # tip within this xy distance of the button centre counts as over the button
PRESS_UP = 0.06             # a press is complete when the tip rises above this after the low point
GRASP_Z = 0.066             # rim grasp height. Observed closures that lifted a container: tip z 0.061-0.085,
                            # finger 0.018-0.027; closures that did not: z 0.045-0.054, finger 0.029-0.035
RIM_MIN_Z = 0.055           # a closure below this is not on a container rim (a closure on the hidden cube is near 0.012)
HOVER_MAX = 96              # steps in the pick workspace with the gripper open and no closure = one failed attempt


class ContainerRecovery(PickRecovery):
    """Bounded recovery ladder of a container pick (`tasks.common.PickRecovery` at the rim grasp height).

    Level 1 brings the open gripper to the rim grasp pose (the policy still closes); level 2, under
    COMPASS (adaptive W_k) only, lets the field close and lift. Hovering in the workspace for HOVER_MAX
    steps without closing counts as a failed attempt.
    """

    def reset(self):
        """Return to level 0 and clear the hover counter."""
        super().reset()
        self.hover = 0

    def tick(self, o, inside):
        """Advance the hover counter by one step; `inside` means in W_k with the gripper open."""
        self.hover = self.hover + 1 if (inside and o.cmd_gripper > 0) else 0
        if self.hover >= HOVER_MAX:
            self.hover = 0
            self.rejects += 2

    def plan(self, o, top_centre):
        """Return the next recovery primitive at the rim grasp height, or None (see `PickRecovery.plan`)."""
        need = 2 if self.level == 0 else 1
        if self.rejects < need:
            return None
        self.rejects, self.hover = 0, 0
        self.level = min(self.level + 1, 2 if FIELD_CONTACT else 1)
        grasp = np.array([top_centre[0], top_centre[1], GRASP_Z])
        above = np.array([grasp[0], grasp[1], top_centre[2] + APPROACH])
        pts = line(o.p.copy(), above) + line(above, grasp)
        if self.level == 1:
            return {"name": "re-handoff at the grasp pose", "points": pts + [grasp] * 4, "grippers": [1.0] * (len(pts) + 4)}
        lift = [grasp + [0, 0, 0.01 * k] for k in range(1, int(round(self.lift / 0.01)) + 1)]
        return {"name": "field closes the gripper and lifts", "points": pts + [grasp] * 8 + lift,
                "grippers": [1.0] * len(pts) + [-1.0] * (8 + len(lift))}


def region(regions, rid):
    """Return the entry of the region table with id `rid`."""
    return next(r for r in regions if r["id"] == rid)


class ButtonUnmaskField:
    """Task field of ButtonUnmask.

    Args:
        compiled: The compiled decision (see the module docstring).
        regions: The region table of the reset frame.
        instruction: The task instruction.
        press_z: Tip height over the button that counts as pressed, metres.
        press_wait: Steps in the press workspace before the press re-hand-over.
        detect_containers: Add containers seen in the front camera during control as non-targets.
        guard: Workspace guard of the pick stages (see `field.Workspace`).
        hold_closed: After a rim closure, switch to the lift sub-stage with the gripper term closed.
        relocalise: Re-localise the target container before each pick query.
    """

    def __init__(self, compiled: dict, regions: list, instruction: str, press_z: float = 0.030,
                 press_wait: int = 80, detect_containers: bool = True, guard: float = 0.0,
                 hold_closed: bool = True, relocalise: bool = True):
        self.instruction = instruction
        self.press_z, self.press_wait = press_z, press_wait
        self.detect_containers, self.guard = detect_containers, guard
        self.hold_closed, self.relocalise = hold_closed, relocalise
        self.carry, self.carry_steps = False, 0
        self.lifts_by = []
        b = region(regions, compiled["button"])
        self.button = np.array(b["centre"], dtype=float)
        self.targets = [self._place(region(regions, i)["centre"]) for i in compiled["targets"]]
        self.others = [self._place(region(regions, i)["centre"]) for i in compiled.get("non_target_cubes", [])]
        self.seen = []              # containers found in the front camera during control (not at a cube place)
        self.i = 0
        self.name = "press"
        self._changed = False
        self.hold_steps, self.grasp_z, self.dwell, self.max_z = 0, None, 0, 0.0
        self.press_min_z, self.press_low, self.in_press_ws = 1.0, False, 0
        self.field_press = False
        self.press_level, self.press_rejects = 0, 0
        self.recovery = ContainerRecovery(lift=0.15)
        self.presses_by, self.grasps, self.releases_by = [], [], []
        self.lifted_logged = False
        self._stage = self._build()

    @staticmethod
    def _place(centre):
        """Return the container top centre at a given xy (container top at CONT_TOP)."""
        return np.array([centre[0], centre[1], CONT_TOP], dtype=float)

    # ---- field construction -------------------------------------------------
    def _bump(self, name, top_centre):
        c = np.array([top_centre[0], top_centre[1], CONT_TOP / 2])
        return Bump(name, c, np.array([CONT_HALF + MARGIN, CONT_HALF + MARGIN, CONT_TOP / 2 + 0.07]))

    def _build(self) -> Stage:
        bumps = [self._bump(f"container{k}", c) for k, c in enumerate(self.others)]
        bumps += [self._bump(f"seen{k}", c) for k, c in enumerate(self.seen)]
        if self.name == "press":
            bumps += [self._bump(f"target{k}", c) for k, c in enumerate(self.targets)]
            goal = self.button + [0, 0, APPROACH]
            return Stage("press", goal, [0.06] * 3, Workspace(goal, 0.06, 0.30), bumps,
                         prompt=self.instruction, gripper=None)
        target = self.targets[min(self.i, len(self.targets) - 1)]
        bumps += [self._bump(f"target{k}", c) for k, c in enumerate(self.targets) if k != self.i]
        bumps.append(Bump("button", np.array([self.button[0], self.button[1], BUTTON_TOP / 2]),
                          np.array([0.04, 0.04, BUTTON_TOP / 2 + 0.05])))
        goal = target + [0, 0, APPROACH]
        if self.name == "pick" and self.carry:
            lift = np.array([target[0], target[1], self.grasp_z + CARRY_RISE])
            return Stage(f"lift{self.i}", lift, [0.06] * 3, Workspace(lift, 0.08, 0.45), bumps,
                         prompt=self.instruction, gripper=-1.0, transit_z=0.26)
        if self.name == "pick":
            return Stage(f"pick{self.i}", goal, [0.06] * 3, Workspace(goal, 0.06, 0.45, guard=self.guard), bumps,
                         prompt=self.instruction, gripper=1.0, transit_z=0.26)
        return Stage(f"putdown{self.i}", goal, [0.06] * 3, Workspace(goal, 0.06, 0.45), bumps,
                     prompt=self.instruction, gripper=-1.0, transit_z=0.26)

    def stage(self) -> Stage:
        """Return the field of the current stage."""
        return self._stage

    def stage_changed(self) -> bool:
        """Return whether the stage changed since the last call, and clear the flag."""
        changed, self._changed = self._changed, False
        return changed

    def ledger(self) -> dict:
        """Return the stage ledger for the run record."""
        return {"stage": self._stage.name, "target_index": self.i, "targets": len(self.targets),
                "press_min_z": round(self.press_min_z, 4), "max_lift_z": round(self.max_z, 3),
                "containers_seen": len(self.seen), "presses_by": self.presses_by, "grasps": self.grasps,
                "lifts_by": self.lifts_by, "releases_by": self.releases_by}

    def on_decision(self, dec):
        """Count departures from W_k for the pick recovery ladder and the press stage timeout."""
        if self.name == "pick" and not self.carry:
            self.recovery.note(dec)
        if self.name == "press" and not dec["accept"] and dec["reason"] == "leaves workspace":
            self.press_rejects += 1

    def gripper(self, o, cmd):
        """Apply the gripper term: keep the gripper closed while a container is carried by its rim."""
        return -1.0 if (self.name == "pick" and self.carry) else cmd

    def _go(self, name):
        self.name, self._changed = name, True
        self.hold_steps, self.dwell, self.grasp_z = 0, 0, None
        self.carry, self.carry_steps = False, 0
        self.recovery.reset()
        self._stage = self._build()

    # ---- image predicate: containers in the front camera ----------------------
    def before_query(self, o) -> list:
        """Run the image predicates before a policy query.

        Once the containers have come down (episode step >= 40), every container-shaped region of the front
        RGB-D frame that is not at a known place is added as a non-target. Regions within 10 cm of the
        gripper are skipped (the arm and a carried container). The target container is re-localised first.

        Returns:
            Event strings for the run log.
        """
        if not self.detect_containers or o.step < 40:
            return []
        regions = detect_regions(o.rgb, o.depth, o.extrinsic)
        new = self._relocalise(o, regions)
        known = self.targets + self.others + self.seen
        for r in regions:
            c = np.array(r.centre, dtype=float)
            if r.kind != "raised" or not (0.06 < r.top_z < 0.09) or max(r.half_extent[:2]) > 0.04 \
                    or min(r.half_extent[:2]) < 0.012 or np.linalg.norm(c[:2] - o.p[:2]) < 0.10:
                continue
            if min(np.linalg.norm(c[:2] - k[:2]) for k in known) < 0.05:
                continue
            self.seen.append(self._place(c))
            known.append(self.seen[-1])
            new.append(f"container seen at ({c[0]:+.3f},{c[1]:+.3f}) top {r.top_z:.3f}")
        if new:
            self._stage = self._build()
        return new

    def _relocalise(self, o, regions) -> list:
        """Re-localise the target container before a pick query.

        A failed closure can push the container a few centimetres. The new position is the container-shaped
        region nearest to the believed place, within 8 cm, that is clearly nearer to it than to any other
        known container.
        """
        if not self.relocalise or self.name != "pick" or self.carry or o.step < 40:
            return []
        belief = self.targets[self.i]
        others = [c for k, c in enumerate(self.targets) if k != self.i] + self.others + self.seen
        best, best_d = None, 0.08
        for r in regions:
            c = np.array(r.centre, dtype=float)
            if r.kind != "raised" or not (0.06 < r.top_z < 0.09) or max(r.half_extent[:2]) > 0.04 \
                    or min(r.half_extent[:2]) < 0.012:
                continue
            d = float(np.linalg.norm(c[:2] - belief[:2]))
            if d < best_d and all(d < np.linalg.norm(c[:2] - k[:2]) - 0.02 for k in others):
                best, best_d = c, d
        if best is None or best_d < 0.008:
            return []
        self.targets[self.i] = self._place(best)
        self._stage = self._build()
        return [f"target container {self.i} re-localised by {best_d:.3f} m"] if best_d > 0.02 else []

    # ---- transition predicates (measured feedback only) ---------------------
    def update(self, o) -> list:
        """Evaluate the transition predicates E_k on measured feedback and update the stage ledger.

        press -> pick: the tip went below `press_z` over the button and rose above PRESS_UP again.
        pick -> putdown (all but the last target): a closure above RIM_MIN_Z was held and the tip rose LIFT
        above it. putdown -> next pick: the gripper opens.

        Returns:
            Event strings for the run log.
        """
        events = []
        if self.name == "press":
            over = np.linalg.norm(o.p[:2] - self.button[:2]) < PRESS_XY
            if self._stage.workspace.contains(o.p):
                self.in_press_ws += 1
            if over:
                self.press_min_z = min(self.press_min_z, float(o.p[2]))
                if o.p[2] < self.press_z:
                    self.press_low = True
            if self.press_low and o.p[2] > PRESS_UP:
                who = "field" if self.field_press else ("policy", "policy after re-handoff")[min(self.press_level, 1)]
                self.presses_by.append(who)
                events.append(f"button pressed by {who} (lowest tip z {self.press_min_z:.4f})")
                self._go("pick")
            return events
        holding = o.cmd_gripper < 0 and o.finger > 0.004
        self.hold_steps = self.hold_steps + 1 if holding else 0
        if self.name == "pick":
            self.recovery.tick(o, bool(self._stage.workspace.contains(o.p)) and self.hold_steps == 0)
            if self.hold_steps == 5:
                self.grasp_z = o.p[2]
                events.append(f"gripper closed on container {self.i} at z {o.p[2]:.3f} (finger {o.finger:.3f}) by {self.recovery.who}")
                if self.grasp_z > RIM_MIN_Z:
                    self.grasps.append(self.recovery.who)
                    if self.hold_closed and not self.carry:
                        self.carry, self.carry_steps, self._changed = True, 0, True
                        self._stage = self._build()
            if self.carry:
                self.carry_steps += 1
                if o.finger < 0.004:
                    events.append(f"container {self.i} lost while carried (finger {o.finger:.3f})")
                    self.carry, self._changed = False, True
                    self._stage = self._build()
            if self.hold_steps >= 5 and self.grasp_z is not None and self.grasp_z > RIM_MIN_Z:
                self.max_z = max(self.max_z, o.p[2])
                if o.p[2] > self.grasp_z + LIFT and not self.lifted_logged:
                    self.lifts_by.append(getattr(self, "_lift_who", "policy"))
                    events.append(f"container {self.i} lifted by {self.lifts_by[-1]} (finger {o.finger:.3f}, z {o.p[2]:.3f})")
                    self._lift_who = "policy"
                    if self.i < len(self.targets) - 1:
                        carry = self.grasp_z
                        self._go("putdown")
                        self.grasp_z = carry
                    else:
                        self.lifted_logged = True
        elif self.name == "putdown":
            over = np.linalg.norm(o.p[:2] - self.targets[self.i][:2]) < 0.04
            self.dwell = self.dwell + 1 if (holding and over) else self.dwell
            if o.finger > OPEN_MIN and o.cmd_gripper > 0:
                err = float(np.linalg.norm(o.p[:2] - self.targets[self.i][:2]))
                who = getattr(self, "_release_who", "policy")
                self.releases_by.append(who)
                events.append(f"container {self.i} released by {who} at xy error {err:.3f}, z {o.p[2]:.3f}")
                self.targets[self.i] = self._place(o.p)
                self.i += 1
                self._release_who = "policy"
                self._go("pick")
        return events

    # ---- field primitives ----------------------------------------------------
    def forced_plan(self, o):
        """Return the field primitive to execute now (press recovery, pick recovery, raising a carried
        container, put-down release), or None."""
        if self.name == "press":
            # Stage timeout: press_wait steps in the press workspace, or three chunks rejected for leaving it,
            # without a press. Level 1 (both COMPASS settings): the field brings the closed gripper to 1.2 cm
            # above the cap and hands over again; the policy still presses. Level 2 (adaptive W_k only): W_k
            # becomes empty and the field pushes the button itself.
            if self.press_low or (self.in_press_ws < self.press_wait and self.press_rejects < 3):
                return None
            self.in_press_ws, self.press_rejects = 0, 0
            top = self.button[2]
            if self.press_level == 0 or not FIELD_CONTACT:
                self.press_level = 1
                above = np.array([self.button[0], self.button[1], top + 0.04])
                near = np.array([self.button[0], self.button[1], top + 0.012])
                pts = line(o.p.copy(), above) + line(above, near, 0.006) + [near] * 4
                return {"name": "re-handoff above the button", "points": pts, "grippers": [-1.0] * len(pts)}
            self.press_level, self.field_press = 2, True
            above = np.array([self.button[0], self.button[1], top + 0.04])
            low = np.array([self.button[0], self.button[1], top - 0.012])
            pts = line(o.p.copy(), above) + line(above, low, 0.004) + [low] * 4 + line(low, above + [0, 0, 0.04])
            return {"name": "field push the button", "points": pts, "grippers": [-1.0] * len(pts)}
        if self.name == "pick":
            if self.hold_steps > 20 and self.grasp_z is not None and self.grasp_z < RIM_MIN_Z:
                # Closed below the rim (on the hidden cube or on nothing useful): open in place and count an attempt.
                self.recovery.rejects += 1
                self.hold_steps, self.grasp_z = 0, None
                return {"name": "open the gripper after a closure below the rim", "points": [o.p.copy()] * 8,
                        "grippers": [1.0] * 8}
            if self.carry and self.carry_steps > CARRY_MAX:
                # The policy closed on the rim but has not lifted; the field raises the container it holds.
                self.carry_steps, self._lift_who = 0, "field"
                t = self.targets[self.i]
                up = np.array([t[0], t[1], self.grasp_z + CARRY_RISE])
                pts = line(o.p.copy(), up, 0.01)
                return {"name": "raise the carried container", "points": pts, "grippers": [-1.0] * len(pts)}
            return None if self.hold_steps > 0 else self.recovery.plan(o, self.targets[self.i])
        if self.name != "putdown" or self.dwell < DWELL_MAX or self.grasp_z is None:
            return None
        self.dwell = 0
        self._release_who = "field"
        t = self.targets[self.i]
        low = np.array([t[0], t[1], self.grasp_z + 0.01])
        down = line(o.p.copy(), low)
        points = down + [low] * 6 + [low + [0, 0, 0.012 * k] for k in range(1, 9)]
        return {"name": "release over the put-down goal", "points": points,
                "grippers": [-1.0] * len(down) + [1.0] * 14}
