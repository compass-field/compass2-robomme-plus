"""Task field for RoboMME VideoRepick: repeatedly pick up and put down the demonstrated cube, then press the button.

The cube to pick is the one picked in the demonstration video; it is picked up and put down N times in all.
Easy and medium episodes: three cubes of one colour exchange places after the demonstration pick. Hard
episodes: 15 cubes (five per colour), no exchange.

Compiled decision (one model call per layout, before control; evidence from the demonstration tracker
tools/videorepick/repick_tracks.py, cross-checked by tools/videorepick/crosscheck.py):
  {"target_cube": id, "button": id, "repeat": N, "non_target_cubes": [ids], "tracker_agrees": bool, "notes": str}
The ids refer to the region table of the reset frame (after the demonstration).

Stages k of the field state z = (k, m):
  stage pick  : goal 5 cm above the target cube; bumps on every other cube and the button; workspace r 6 cm
                with a guard (neighbours stand within 6-12 cm in hard episodes)
  stage place : goal 5 cm above the place where the cube was grasped (the demonstrations put it down where it
                was picked up); low bumps on the other cubes, bump on the button
  stage press : goal 5 cm above the button; bumps on every cube, the target included
Stage ledger m: completed pick / put-down cycles, who closed and who opened the gripper. A grasp counts when
the fingers hold a cube for 5 steps and the gripper rose LIFT_RISE (the evaluator needs the cube centre above
0.05 m, i.e. a 3 cm rise). A put-down counts when the gripper opened and then rose above RELEASE_Z (the
evaluator needs the TCP above 0.05 m with the cube not grasped), so the ledger never runs ahead of the
evaluator.
Transitions use only gripper feedback, the measured end-effector position and, before each pick query, the
front RGB-D image (re-localise the target by colour near its believed position).
Recovery: the pick retry ladder of tasks.common.PickRecovery; a put-down timeout (the field lowers the held cube
and opens over the put-down goal); with adaptive W_k a press timeout in which the field pushes the button.
Grasping, putting down and pressing inside W_k are left to the policy.
"""
from __future__ import annotations

import re

import numpy as np

from field import Bump, Stage, Workspace
from tasks.common import (APPROACH, CUBE, HOLD_MAX, HOLD_MIN, OPEN_MIN, PickRecovery, box_bump, line, region,
                          relocalise)

LIFT_RISE = 0.045        # gripper rise after the grasp before a pick counts (evaluator: cube centre > 0.05 m)
RELEASE_Z = 0.07         # gripper height after opening before a put-down counts (evaluator: TCP > 0.05 m)
DWELL_MAX = 64           # steps holding over the put-down goal before the field lowers and opens
PRESS_DWELL = 120        # steps inside the press workspace before the field pushes the button (adaptive W_k)
RELOC_RADIUS = 0.03      # same-colour neighbours stand >= 6 cm away: never re-localise onto one of them
NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "once": 1, "twice": 2, "again": 1}


def parse_repeat(instruction: str):
    """Read the number of repetitions N from the instruction (cross-check), or None."""
    m = re.search(r"for (\w+) times", instruction) or re.search(r"previously picked up (\w+) times", instruction) \
        or re.search(r"same cube (\w+) times", instruction)
    if m:
        return NUM.get(m.group(1))
    if "twice" in instruction:
        return 2
    if "picked up again" in instruction:
        return 1
    return None


def low_bump(name, top_centre, half_xy=CUBE / 2):
    """Build a low bump for carrying stages: active up to about 0.075 m, so carrying over cubes at 0.10 m is free."""
    return Bump(name, np.array([top_centre[0], top_centre[1], 0.02]), np.array([half_xy + 0.02, half_xy + 0.02, 0.033]))


class VideoRepickField:
    """Task field of VideoRepick.

    Args:
        compiled: The compiled decision (see the module docstring).
        regions: The region table of the reset frame.
        instruction: The task instruction.
        stage_prompts: Use the stage prompts l_k in the policy's training wording.
        guard: Workspace guard of all stages (see `field.Workspace`).
        relocalise_cube: Re-localise the target cube before each pick query.
        place_low_bumps: Use low bumps on the other cubes in the place stage.
        pick_prompt: "task" for the default pick prompt, "pickx" for the PickXtimes wording with the colour.
        release_retreat: After the gripper opens over the put-down goal, keep it open and lift it.
        extent_bumps: Size the bump of a region larger than one cube from its extent.
    """

    def __init__(self, compiled: dict, regions: list, instruction: str, stage_prompts: bool = True,
                 guard: float = 0.5, relocalise_cube: bool = True, place_low_bumps: bool = True,
                 pick_prompt: str = "task", release_retreat: bool = False,
                 extent_bumps: bool = False):
        self.instruction = instruction
        tc = region(regions, compiled["target_cube"])
        self.colour = tc["colour"]
        self.cube = np.array(tc["centre"], dtype=float)
        self.others = [np.array(region(regions, i)["centre"], dtype=float) for i in compiled["non_target_cubes"]
                       if i != compiled["target_cube"]]
        # extent_bumps: a region larger than one cube holds several touching cubes (the compile model reports
        # such a region in notes); its bump is sized from the region extent instead of one cube.
        self.other_half = [max(CUBE / 2, max(region(regions, i)["half_extent"][:2]) if extent_bumps and
                               max(region(regions, i)["half_extent"][:2]) > 0.03 else CUBE / 2)
                           for i in compiled["non_target_cubes"] if i != compiled["target_cube"]]
        ids = {r["id"] for r in regions}
        self.button = np.array(region(regions, compiled["button"])["centre"], dtype=float) \
            if compiled.get("button") in ids else None
        self.N = int(compiled["repeat"])
        self.guard, self.relocalise_cube, self.place_low_bumps = guard, relocalise_cube, place_low_bumps
        # Stage prompts l_k in the policy's training wording. The count lives in the stage ledger: with the cube
        # back on the table, the many-times form asks for another pick and the once form for the final press.
        many = ("watch the video carefully, then repeatedly pick up and put down the same block that was "
                "previously picked up for three times, finally put it down and press the button to stop")
        once = ("watch the video carefully, then pick up the same block that was previously picked up again, "
                "finally put it down and press the button to stop")
        self.prompts = {"pick": instruction, "place": instruction, "press": instruction}
        if stage_prompts:
            self.prompts = {"pick": many if self.N > 1 else once, "place": many if self.N > 1 else once,
                            "press": once}
        if pick_prompt == "pickx":
            # Pick prompt in the PickXtimes training wording with the compiled colour: it names the cube to
            # grasp by its colour, where the VideoRepick wording refers to the video.
            word = {1: "one", 2: "two", 3: "three"}.get(self.N, "three")
            self.prompts["pick"] = (f"pick up the {self.colour} cube and place it on the target, repeating this "
                                    f"action {word} times, then press the button to stop") if self.N > 1 else \
                (f"pick up the {self.colour} cube and place it on the target, then press the button to stop")
        # release_retreat: once the gripper opened over the put-down goal the gripper term keeps it open and, if
        # the policy lingers below RELEASE_Z, the field lifts it straight up. The evaluator may already count the
        # put-down while the gripper is low; its press stage fails on any pickup, so the released cube must not
        # be grasped again.
        self.release_retreat = release_retreat
        self.recovery = PickRecovery()
        self.count = 0
        self.grasps, self.puts = [], []
        self.name = "pick"
        self._changed = False
        self.hold_steps, self.grasp_z, self.carry_z, self.dwell, self.press_dwell = 0, None, None, 0, 0
        self.place_xy = self.cube[:2].copy()
        self.opened_at = None          # gripper position at the opening in the place stage
        self.release_z = None          # centre height of the just-released cube's bump in the press stage
        self._release_by = "policy"
        self._stage = self._build()

    # ---- field construction -------------------------------------------------
    def _button_bump(self):
        """Build the non-target bump of the button."""
        return Bump("button", np.array([self.button[0], self.button[1], self.button[2] / 2]), np.array([0.04, 0.04, 0.07]))

    def _build(self) -> Stage:
        btn = [self._button_bump()] if self.button is not None else []
        if self.name == "pick":
            goal = self.cube + [0, 0, APPROACH]
            bumps = [box_bump(f"cube{k}", c, h) for k, (c, h) in enumerate(zip(self.others, self.other_half))] + btn
            return Stage("pick", goal, [0.06] * 3, Workspace(goal, 0.06, 0.30, guard=self.guard), bumps,
                         prompt=self.prompts["pick"], gripper=1.0)
        if self.name == "place":
            goal = np.array([self.place_xy[0], self.place_xy[1], CUBE + APPROACH])
            mk = low_bump if self.place_low_bumps else box_bump
            bumps = [mk(f"cube{k}", c, h) for k, (c, h) in enumerate(zip(self.others, self.other_half))] + btn
            return Stage("place", goal, [0.06] * 3, Workspace(goal, 0.06, 0.30, guard=self.guard), bumps,
                         prompt=self.prompts["place"], gripper=-1.0)
        goal = self.button + [0, 0, APPROACH]
        bumps = [box_bump(f"cube{k}", c, h) for k, (c, h) in enumerate(zip(self.others, self.other_half))]
        bumps.append(box_bump("target_cube", self.cube, centre_z=self.release_z))
        return Stage("press", goal, [0.06] * 3, Workspace(goal, 0.06, 0.30, guard=self.guard), bumps,
                     prompt=self.prompts["press"], gripper=None)

    def stage(self) -> Stage:
        """Return the field of the current stage."""
        return self._stage

    def stage_changed(self) -> bool:
        """Return whether the stage changed since the last call, and clear the flag."""
        changed, self._changed = self._changed, False
        return changed

    def ledger(self) -> dict:
        """Return the stage ledger for the run record."""
        return {"stage": self.name, "count": self.count, "repeat": self.N, "grasps": self.grasps, "puts": self.puts}

    def _go(self, name):
        self.name, self._changed = name, True
        self.hold_steps, self.grasp_z, self.dwell, self.press_dwell = 0, None, 0, 0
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
        new = relocalise(o, self.cube, self.colour, radius=RELOC_RADIUS)
        if new is None:
            return []
        moved = float(np.linalg.norm(new[:2] - self.cube[:2]))
        if moved < 0.008:
            return []
        self.cube = new
        self._stage = self._build()
        return [f"target cube re-localised by {moved:.3f} m"] if moved > 0.015 else []

    def on_decision(self, dec):
        """Count departures from W_k without a grasp (pick recovery ladder)."""
        if self.name == "pick":
            self.recovery.note(dec)

    # ---- transition predicates (measured feedback only) ---------------------
    def update(self, o) -> list:
        """Evaluate the transition predicates E_k on measured feedback and update the stage ledger.

        Returns:
            Event strings for the run log.
        """
        events = []
        holding = o.cmd_gripper < 0 and HOLD_MIN < o.finger < HOLD_MAX
        self.hold_steps = self.hold_steps + 1 if holding else 0
        if self.name == "pick":
            if self.hold_steps == 5:
                self.grasp_z = o.p[2]
                self.grasp_xy = o.p[:2].copy()
            if self.hold_steps >= 5 and self.grasp_z is not None and o.p[2] > self.grasp_z + LIFT_RISE:
                off = float(np.linalg.norm(self.grasp_xy - self.cube[:2]))
                self.grasps.append(self.recovery.who)
                events.append(f"grasped and lifted (finger {o.finger:.3f}, z {o.p[2]:.3f}, {off:.3f} m from the "
                              f"target belief), closed by {self.recovery.who}")
                carry_z, self.place_xy = self.grasp_z, self.grasp_xy.copy()
                self._go("place")
                self.carry_z, self.opened_at = carry_z, None
        elif self.name == "place":
            if self.opened_at is None:
                if holding and self._stage.workspace.contains(o.p):
                    self.dwell += 1
                if o.finger > OPEN_MIN and o.cmd_gripper > 0:
                    self.opened_at = o.p.copy()
                    events.append(f"gripper opened at z {o.p[2]:.3f}")
                elif o.cmd_gripper < 0 and o.finger <= HOLD_MIN and self.hold_steps == 0:
                    events.append(f"gripper closed on nothing while carrying (finger {o.finger:.3f}): back to pick")
                    self._go("pick")
            elif o.cmd_gripper < 0 and o.finger < OPEN_MIN and o.p[2] < RELEASE_Z:
                # Closed again before rising: the put-down may not have counted. Keep waiting for a clean release.
                events.append(f"gripper closed again at z {o.p[2]:.3f} before rising: put-down not counted")
                self.opened_at = None
            elif o.p[2] > RELEASE_Z and o.finger > OPEN_MIN:
                self.count += 1
                self.puts.append({"step": o.step, "by": self._release_by,
                                  "xy": [round(float(v), 3) for v in self.opened_at[:2]]})
                events.append(f"put down (opened at z {self.opened_at[2]:.3f}, now {o.p[2]:.3f}), "
                              f"count {self.count}/{self.N}, by {self._release_by}")
                self._release_by = "policy"
                self.cube = np.array([self.opened_at[0], self.opened_at[1], CUBE + 0.002])
                self.release_z = float(min(self.opened_at[2], CUBE))
                self._go("press" if self.count >= self.N else "pick")
        elif self.name == "press":
            if self._stage.workspace.contains(o.p):
                self.press_dwell += 1
        return events

    # ---- gripper term: keep the gripper open after a release until the put-down is counted -----
    def gripper(self, o, cmd: float) -> float:
        """Apply the gripper term (option release_retreat): keep the gripper open after a release."""
        if self.release_retreat and self.name == "place" and self.opened_at is not None:
            return 1.0
        return cmd

    # ---- field primitives ------------------------------------------------------
    def forced_plan(self, o):
        """Return the field primitive to execute now (retreat, pick recovery, put-down release, press), or None."""
        if self.release_retreat and self.name == "place" and self.opened_at is not None and o.p[2] < RELEASE_Z:
            top = np.array([o.p[0], o.p[1], max(RELEASE_Z + 0.02, self.opened_at[2] + 0.02)])
            pts = line(o.p.copy(), top, 0.01)
            return {"name": "retreat after the release", "points": pts + [top] * 2, "grippers": [1.0] * (len(pts) + 2)}
        if self.name == "pick":
            return None if self.hold_steps > 0 else self.recovery.plan(o, self.cube)
        if self.name == "place" and self.opened_at is None and self.dwell >= DWELL_MAX and self.carry_z is not None:
            # Stage timeout: held over the put-down goal without a release. Lower and open (not a contact
            # primitive: it opens the gripper over the placement goal).
            self.dwell = 0
            self._release_by = "field"
            low = np.array([self.place_xy[0], self.place_xy[1], self.carry_z + 0.012])
            down = line(o.p.copy(), low)
            up = [low + [0, 0, 0.012 * k] for k in range(1, 9)]
            return {"name": "release over the put-down goal", "points": down + [low] * 6 + up,
                    "grippers": [-1.0] * len(down) + [1.0] * (6 + len(up))}
        if self.name == "press" and self.press_dwell >= PRESS_DWELL and self.button is not None:
            # Press timeout (adaptive W_k only; the runtime refuses this contact primitive under a fixed W_k):
            # the policy hovers over the button without pressing.
            self.press_dwell = 0
            top = self.button + [0, 0, 0.03]
            low = self.button + [0, 0, -0.012]
            pts = line(o.p.copy(), top) + line(top, low, 0.006) + [low] * 4 + line(low, top)
            return {"name": "field push the button", "points": pts, "grippers": [-1.0] * len(pts)}
        return None
