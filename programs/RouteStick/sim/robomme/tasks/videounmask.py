"""Task fields for RoboMME VideoUnmaskSwap and VideoUnmask: lift the container hiding the named cube.

An episode names one or two cubes, and their containers are lifted in that order. Which container hides
which cube is shown only in the demonstration delivered at reset.

Compiled once before execution (one model decision per layout, with the demonstration evidence):
  {"targets": [region ids in instruction order], "non_targets": [region ids], ...}
The ids refer to the region table of the last reset frame (after the demonstration).

Both tasks use this compiled format and one of two stage sets built on it:
  VideoUnmaskField        (default; VideoUnmaskSwap, and the pick stages of ButtonUnmaskSwap)
  VideoUnmaskLadderField  (task option ladder=true, delivered for VideoUnmask): the pick retry ladder with a
                          hover limit and empty-closure detection, the gripper term, bumps on put-down places,
                          and a put-down goal at the carry height.
`VideoUnmaskField(..., ladder=True)` returns a VideoUnmaskLadderField, so run.py loads one class for both tasks
and the task options select the stage set.

Stages k of the field state z = (k, m):
  pick_i    : target potential 5 cm above target container i; non-target bumps on every other container
  putdown_i : (two-target episodes) target potential above the place container i came from, gripper closed
Stage ledger m: index of the current target, lifts, who closed the gripper. Transition predicates use
measured gripper feedback and the measured end-effector height. Grasping and lifting inside W_k are left
to the policy.
"""
from __future__ import annotations

import re

import numpy as np

from field import Bump, Stage, Workspace
from tasks.common import FIELD_CONTACT, PickRecovery

APPROACH = 0.05             # stage goal height above the container top, metres
LIFT = 0.115                # rise counted as a lift (evaluator: container centre above 0.15 m, a 0.1125 m rise)
OPEN_MIN = 0.036            # finger opening of an open gripper, metres
MARGIN = 0.02               # safety margin of the non-target bumps, metres
DWELL_MAX = 64              # steps holding over the put-down goal before the gripper term releases

# Stage set of VideoUnmaskLadderField (option ladder=true); the constants are calibrated from base-policy rollouts.
GRASP_Z = 0.064             # tip height at which the base policy closes on a container (median of its closures)
LADDER_LIFT = 0.12          # tip rise above the grasp height before the put-down; past the rise at which the
                            # evaluator counts a lift (container centre above 0.15 m)
HOLD_MIN, HOLD_MAX = 0.006, 0.034   # finger opening while a container is held, metres
HOVER_MAX = 100             # steps inside the pick workspace without closing before the ladder steps up
CARRY_MAX = 80              # steps holding without reaching the lift height before the field lifts
NEAR = 0.05                 # xy distance from the target within which the gripper may close, metres


def region(regions, rid):
    """Return the entry of the region table with id `rid`."""
    return next(r for r in regions if r["id"] == rid)


def line(a, b, step=0.012):
    """Return evenly spaced points from `a` (excluded) to `b` (included), at most `step` apart."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = max(int(np.ceil(np.linalg.norm(b - a) / step)), 1)
    return [a + (b - a) * k / n for k in range(1, n + 1)]


class VideoUnmaskField:
    """Task field of VideoUnmaskSwap (default stage set).

    Args:
        compiled: The compiled decision (see the module docstring).
        regions: The region table of the last reset frame.
        instruction: The task instruction.
        stage_prompts: One stage prompt l_k per target in the single-container wording; otherwise every
            stage uses the instruction.
        ladder: Build the VideoUnmaskLadderField stage set instead.
    """

    def __new__(cls, *args, ladder: bool = False, **kwargs):
        if ladder and cls is VideoUnmaskField:
            cls = VideoUnmaskLadderField
        return super().__new__(cls)

    def __init__(self, compiled: dict, regions: list, instruction: str, stage_prompts: bool = True,
                 ladder: bool = False):
        self.instruction = instruction
        self.targets = [np.array(region(regions, i)["centre"], dtype=float) for i in compiled["targets"]]
        self.others = [np.array(region(regions, i)["centre"], dtype=float) for i in compiled["non_targets"]]
        self.half = float(np.mean([max(region(regions, i)["half_extent"][:2]) for i in compiled["targets"]]))
        # Stage prompts l_k: the single-container wording of the policy's training prompts, one per target.
        colours = re.findall(r"hiding the (\w+) cube", instruction)
        self.prompts = [instruction] * len(self.targets)
        if stage_prompts and len(colours) == len(self.targets):
            self.prompts = [f"watch the video carefully, then pick up the container hiding the {c} cube" for c in colours]
        self.i = 0
        self.name = "pick"
        self._changed = False
        self.hold_steps, self.grasp_z, self.dwell, self.max_z = 0, None, 0, 0.0
        self.recovery = PickRecovery(lift=0.15)
        self.grasps = []
        self._stage = self._build()

    def _bump(self, name, top_centre):
        """Build the non-target bump of a container: its footprint plus the margin, up to 7 cm above its top."""
        c = np.array([top_centre[0], top_centre[1], top_centre[2] / 2])
        return Bump(name, c, np.array([self.half + MARGIN, self.half + MARGIN, top_centre[2] / 2 + 0.07]))

    def _build(self) -> Stage:
        target = self.targets[min(self.i, len(self.targets) - 1)]
        bumps = [self._bump(f"container{k}", c) for k, c in enumerate(self.others)]
        bumps += [self._bump(f"target{k}", c) for k, c in enumerate(self.targets) if k != self.i and self.name == "pick"]
        goal = target + [0, 0, APPROACH]
        if self.name == "pick":
            return Stage(f"pick{self.i}", goal, [0.06] * 3, Workspace(goal, 0.06, 0.45), bumps,
                         prompt=self.prompts[self.i], gripper=1.0, transit_z=0.26)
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
                "max_lift_z": round(self.max_z, 3), "grasps": self.grasps}

    def on_decision(self, dec):
        """Count departures from W_k without a grasp (retry budget of the pick stage)."""
        if self.name == "pick":
            self.recovery.note(dec)

    def _go(self, name):
        self.name, self._changed = name, True
        self.hold_steps, self.dwell = 0, 0
        self.recovery.reset()
        self._stage = self._build()

    def update(self, o) -> list:
        """Evaluate the transition predicates E_k on measured feedback and update the stage ledger.

        pick_i -> putdown_i: the gripper has been closed on an object for 5 steps and lifted by LIFT (all
        but the last target). putdown_i -> pick_{i+1}: the gripper opens.

        Returns:
            Event strings for the run log.
        """
        events = []
        holding = o.cmd_gripper < 0 and o.finger > 0.004
        self.hold_steps = self.hold_steps + 1 if holding else 0
        if self.name == "pick":
            if self.hold_steps == 5:
                self.grasp_z = o.p[2]
                self.grasps.append(self.recovery.who)
                events.append(f"gripper closed on container {self.i} at z {o.p[2]:.3f} by {self.recovery.who}")
            if self.hold_steps >= 5 and self.grasp_z is not None:
                self.max_z = max(self.max_z, o.p[2])
                if o.p[2] > self.grasp_z + LIFT and self.i < len(self.targets) - 1:
                    events.append(f"container {self.i} lifted (finger {o.finger:.3f}, z {o.p[2]:.3f})")
                    self._go("putdown")
                elif o.p[2] > self.grasp_z + LIFT and not getattr(self, "_last_logged", False):
                    self._last_logged = True
                    events.append(f"last container lifted (finger {o.finger:.3f}, z {o.p[2]:.3f})")
        else:
            over = np.linalg.norm(o.p[:2] - self.targets[self.i][:2]) < 0.04
            self.dwell = self.dwell + 1 if (holding and over) else self.dwell
            if o.finger > OPEN_MIN and o.cmd_gripper > 0:
                events.append(f"container {self.i} released at xy error "
                              f"{np.linalg.norm(o.p[:2] - self.targets[self.i][:2]):.3f}")
                self.targets[self.i] = np.array([o.p[0], o.p[1], self.targets[self.i][2]])
                self.i += 1
                self._go("pick")
        return events

    def forced_plan(self, o):
        """Return the field primitive to execute now, or None.

        Pick stage, gripper open: the retry budget (`PickRecovery`, 15 cm lift). Put-down stage: after
        DWELL_MAX steps holding over the put-down goal, the gripper term lowers the container to its grasp
        height and opens.
        """
        if self.name == "pick":
            return None if self.hold_steps > 0 else self.recovery.plan(o, self.targets[self.i])
        if self.name != "putdown" or self.dwell < DWELL_MAX or self.grasp_z is None:
            return None
        self.dwell = 0
        t = self.targets[self.i]
        low = np.array([t[0], t[1], self.grasp_z + 0.01])
        n = max(int(np.ceil(np.linalg.norm(low - o.p) / 0.012)), 1)
        down = [o.p + (low - o.p) * k / n for k in range(1, n + 1)]
        points = down + [low] * 6 + [low + [0, 0, 0.012 * k] for k in range(1, 9)]
        return {"name": "release over the put-down goal", "points": points,
                "grippers": [-1.0] * len(down) + [1.0] * 14}


class VideoUnmaskLadderField(VideoUnmaskField):
    """Task field of VideoUnmask: the stage set selected by the option ladder=true.

      pick_i    goal 5 cm above the top of target container i; W_k a 6 cm cylinder around it (guard 0.5), in
                which the policy grasps and lifts; bumps on every other container, on later targets and on the
                places earlier targets were put down; gripper term keeps the gripper open while the tip is low
                and away from the target, so it does not close on a neighbour. Leaves when the gripper has held
                for 5 steps and the tip rose `lift` above the grasp height (only when a second target follows;
                the last lift ends the episode through the evaluator).
                Retry ladder: two exits from W_k without a grasp, an empty closure, or `hover_max` steps inside
                without closing -> level 1: the field brings the open gripper to the grasp pose and hands back
                (the policy closes) -> level 2 (adaptive W_k only): the field closes and lifts.
                Held but not lifted after CARRY_MAX steps -> the field lifts the held container (it moves an
                object the policy already holds).
      putdown_i goal above the place container i came from, at the carry height; gripper term keeps the gripper
                closed while away from that place. Leaves when the gripper opens (finger > OPEN_MIN). Holding
                inside W_k for DWELL_MAX steps -> the field lowers and opens (release over the put-down place).
    Stage ledger: target index, who closed the gripper (grasps), lifts_by, releases_by, ladder level,
    empty closures, grasp height and highest rise.

    Args:
        compiled, regions, instruction, stage_prompts: As in VideoUnmaskField.
        hover_max: Steps inside the pick workspace without closing before the ladder steps up.
        lift: Tip rise above the grasp height that counts as a lift, metres.
        ladder: Accepted for the common constructor signature.
    """

    def __init__(self, compiled: dict, regions: list, instruction: str, stage_prompts: bool = True,
                 hover_max: int = HOVER_MAX, lift: float = LADDER_LIFT, ladder: bool = True):
        self.instruction = instruction
        self.hover_max, self.lift = hover_max, lift
        self.targets = [np.array(region(regions, i)["centre"], dtype=float) for i in compiled["targets"]]
        self.others = [np.array(region(regions, i)["centre"], dtype=float) for i in compiled["non_targets"]
                       if i not in compiled["targets"]]
        halves = [max(region(regions, i)["half_extent"][:2]) for i in compiled["targets"] + compiled["non_targets"]]
        self.half = float(np.clip(np.median(halves), 0.02, 0.035))
        colours = re.findall(r"hiding the (\w+) cube", instruction)
        self.prompts = [instruction] * len(self.targets)
        if stage_prompts and len(colours) == len(self.targets):
            # The single-container wording of the task's own instructions, one per pick stage.
            self.prompts = [f"watch the video carefully, then pick up the container hiding the {c} cube" for c in colours]
        self.i, self.name = 0, "pick"
        self.placed = []                  # top centres where earlier targets were put down
        self.grasps, self.releases_by, self.lifts_by, self.empty_closures = [], [], [], 0
        self.level, self.exits, self.was_inside = 0, 0, False
        self.hold, self.hover, self.dwell, self.carry = 0, 0, 0, 0
        self.grasp_z, self.max_rise, self.closed_seen = None, 0.0, False
        self.lifted_logged = False
        self._field_lift = self._field_release = False
        self._changed = False
        self._stage = self._build()

    # ---------------------------------------------------------------- geometry
    def _bump(self, name, top):
        return Bump(name, np.array([top[0], top[1], top[2] / 2]),
                    np.array([self.half + MARGIN, self.half + MARGIN, top[2] / 2 + 0.07]))

    def _build(self) -> Stage:
        t = self.targets[self.i]
        bumps = [self._bump(f"container{k}", c) for k, c in enumerate(self.others)]
        bumps += [self._bump(f"placed{k}", c) for k, c in enumerate(self.placed)]
        if self.name == "pick":
            bumps += [self._bump(f"target{k}", c) for k, c in enumerate(self.targets) if k > self.i]
            goal = t + [0, 0, APPROACH]
            return Stage(f"pick{self.i}", goal, [0.06] * 3, Workspace(goal, 0.06, 0.45, guard=0.5), bumps,
                         prompt=self.prompts[self.i], gripper=1.0, transit_z=0.26)
        bumps += [self._bump(f"target{k}", c) for k, c in enumerate(self.targets) if k > self.i]
        goal = np.array([t[0], t[1], (self.grasp_z or GRASP_Z) + self.lift])
        return Stage(f"putdown{self.i}", goal, [0.06] * 3, Workspace(goal, 0.06, 0.45), bumps,
                     prompt=self.instruction, gripper=-1.0, transit_z=0.26)

    # ---------------------------------------------------------------- interface
    def ledger(self) -> dict:
        """Return the stage ledger for the run record."""
        return {"stage": self._stage.name, "target_index": self.i, "targets": len(self.targets),
                "grasps": self.grasps, "lifts_by": self.lifts_by, "releases_by": self.releases_by,
                "ladder_level": self.level, "empty_closures": self.empty_closures,
                "grasp_z": None if self.grasp_z is None else round(self.grasp_z, 3), "max_rise": round(self.max_rise, 3)}

    def _go(self, name):
        self.name, self._changed = name, True
        self.hold = self.hover = self.dwell = self.carry = 0
        self.level, self.exits, self.was_inside, self.closed_seen = 0, 0, False, False
        self.max_rise, self.lifted_logged = 0.0, False
        self._stage = self._build()

    def on_decision(self, dec):
        """Count exits from the pick workspace without a grasp, which trigger the recovery ladder."""
        if self.name != "pick" or self.hold > 0:
            return
        left = dec["reason"] == "leaves workspace" or (
            dec["reason"] == "potential increases" and self.was_inside and not dec["inside_workspace"])
        if not dec["accept"] and left:
            self.exits += 1
        self.was_inside = bool(dec["inside_workspace"]) or (self.was_inside and not dec["accept"])

    def gripper(self, o, cmd):
        """Apply the gripper term of the field to the policy's gripper command.

        The gripper is kept open while it is low and away from the pick target, and closed while carrying
        away from the put-down place.

        Returns:
            The gripper command to execute (+1 open, -1 closed).
        """
        if self.name == "pick" and cmd < 0 and self.hold == 0:
            if np.linalg.norm(o.p[:2] - self.targets[self.i][:2]) > NEAR and o.p[2] < 0.11:
                return 1.0
        if self.name == "putdown" and cmd > 0:
            if np.linalg.norm(o.p[:2] - self.targets[self.i][:2]) > 0.06:
                return -1.0
        return cmd

    def update(self, o) -> list:
        """Evaluate the transition predicates E_k and update the stage ledger (see the class docstring)."""
        ev = []
        holding = o.cmd_gripper < 0 and HOLD_MIN < o.finger < HOLD_MAX
        self.hold = self.hold + 1 if holding else 0
        t = self.targets[self.i]
        if self.name == "pick":
            inside = bool(self._stage.workspace.contains(o.p))
            if o.cmd_gripper > 0:
                self.closed_seen = False
            elif o.finger <= HOLD_MIN and not self.closed_seen:
                # The fingers shut on nothing; this counts as a failed attempt (once per closure).
                self.closed_seen = True
                self.empty_closures += 1
                self.exits += 2
                ev.append(f"empty closure at z {o.p[2]:.3f} (finger {o.finger:.4f})")
            self.hover = self.hover + 1 if (inside and o.cmd_gripper > 0) else 0
            if self.hold == 5:
                self.grasp_z = float(o.p[2])
                who = ("policy", "policy at the grasp pose", "field")[self.level]
                self.grasps.append(who)
                ev.append(f"holding container {self.i} at z {o.p[2]:.3f} xy err "
                          f"{np.linalg.norm(o.p[:2] - t[:2]):.3f} finger {o.finger:.4f} by {who}")
            if self.hold >= 5:
                rise = float(o.p[2] - self.grasp_z)
                self.max_rise = max(self.max_rise, rise)
                self.carry += 1
                if rise > self.lift and not self.lifted_logged:
                    self.lifted_logged = True
                    self.lifts_by.append("field" if (self._field_lift or self.level == 2) else "policy")
                    ev.append(f"container {self.i} lifted (rise {rise:.3f}, z {o.p[2]:.3f})")
                    if self.i < len(self.targets) - 1:
                        self._field_lift = False
                        self._go("putdown")
        else:
            over = bool(self._stage.workspace.contains(o.p))
            self.dwell = self.dwell + 1 if (holding and over) else self.dwell
            if o.cmd_gripper > 0 and o.finger > OPEN_MIN:
                who = "field" if self._field_release else "policy"
                self.releases_by.append(who)
                ev.append(f"container {self.i} released by {who} at xy err {np.linalg.norm(o.p[:2] - t[:2]):.3f} "
                          f"z {o.p[2]:.3f}")
                self.placed.append(np.array([o.p[0], o.p[1], t[2]]))
                self._field_release = False
                self.i += 1
                self._go("pick")
        return ev

    def forced_plan(self, o):
        """Return the field primitive to execute now (pick recovery ladder, lift of a held container,
        put-down release), or None."""
        t = self.targets[self.i]
        if self.name == "pick":
            if self.hold >= 5:
                if self.carry >= CARRY_MAX and self.max_rise < self.lift:
                    # The field moves an object the policy already holds: it lifts the held container.
                    self.carry = 0
                    self._field_lift = True
                    top = o.p + [0, 0, self.lift + 0.02 - max(o.p[2] - self.grasp_z, 0)]
                    return {"name": "lift the held container", "points": line(o.p, top),
                            "grippers": [-1.0] * len(line(o.p, top))}
                return None
            if self.hold > 0:
                return None
            if self.exits < (2 if self.level == 0 else 1) and self.hover < self.hover_max:
                return None
            self.exits, self.hover = 0, 0
            self.level = min(self.level + 1, 2 if FIELD_CONTACT else 1)
            grasp = np.array([t[0], t[1], GRASP_Z])
            above = np.array([t[0], t[1], t[2] + APPROACH])
            start = o.p.copy()
            pts = []
            if start[2] < above[2] - 0.01 and np.linalg.norm(start[:2] - t[:2]) > 0.03:
                pts += line(start, [start[0], start[1], above[2]])
                start = pts[-1]
            pts += line(start, above) + line(above, grasp)
            if self.level == 1:
                return {"name": "re-handoff at the grasp pose", "points": pts + [grasp] * 4,
                        "grippers": [1.0] * (len(pts) + 4)}
            up = [grasp + [0, 0, 0.012 * k] for k in range(1, int(np.ceil((self.lift + 0.02) / 0.012)) + 1)]
            return {"name": "field closes the gripper and lifts", "points": pts + [grasp] * 10 + up,
                    "grippers": [1.0] * len(pts) + [-1.0] * (10 + len(up))}
        if self.dwell < DWELL_MAX or self.grasp_z is None:
            return None
        self.dwell = 0
        self._field_release = True
        low = np.array([t[0], t[1], self.grasp_z + 0.008])
        down = line(o.p, low)
        return {"name": "release over the put-down place", "points": down + [low] * 6 + line(low, low + [0, 0, 0.1]),
                "grippers": [-1.0] * len(down) + [1.0] * (6 + len(line(low, low + [0, 0, 0.1])))}
