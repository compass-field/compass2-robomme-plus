"""Task field for RoboMME PickHighlight: press the button, then pick up every cube highlighted early in the episode.

Compiled once before execution (one model decision per layout): {"button": id, "cubes": [ids]}.
The highlight (a white disk on the table under each target cube) appears only during episode steps 10-100,
after the reset frame. The compiled field therefore carries an image predicate (white, flat pixels around
each cube's base in the front RGB-D frame) that binds the target set in the stage ledger during the press
stage, with zero VLM queries in the control loop.

Stages k of the field state z = (k, m):
  press    : target potential 5 cm above the button; non-target bumps on every cube
  pick_i   : target potential 5 cm above target cube i; non-target bumps on every other cube and the button
  release_i: field primitive that puts the lifted cube back down (each target only needs to be lifted)
Stage ledger m: highlight votes per cube, bound target set, picked set, who closed the gripper.
Pressing and grasping inside W_k are left to the policy.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from field import Stage, Workspace
from perception import backproject, project
from tasks.common import APPROACH, CUBE, HOLD_MAX, HOLD_MIN, OPEN_MIN, PickRecovery, box_bump, line, region, relocalise

WINDOW = (14, 96)           # episode steps in which the highlight is observed (shown during steps 10-100)
DISK_MIN = 60               # white table pixels within 12 px of a cube base that indicate a disk
VOTES_MIN = 10              # frames with a white disk under a cube that bind it as a target


class PickHighlightField:
    """Task field of PickHighlight (no task options)."""

    def __init__(self, compiled: dict, regions: list, instruction: str):
        self.instruction = instruction
        self.button = np.array(region(regions, compiled["button"])["centre"], dtype=float)
        self.cubes = {i: np.array(region(regions, i)["centre"], dtype=float) for i in compiled["cubes"]}
        self.colours = {i: region(regions, i)["colour"] for i in compiled["cubes"]}
        self.white = {i: 0 for i in self.cubes}       # frames with a highlight under each cube (votes)
        self.targets, self.picked = None, []
        self.pressed = False
        self.name, self.current = "press", None
        self._changed = False
        self.hold_steps, self.grasp_z = 0, None
        self.recovery = PickRecovery()
        self.grasps = []
        self._release_pending = False
        self._stage = self._build()

    # ---- image predicate: highlight under a cube -----------------------------
    def _observe_highlight(self, o):
        """Add one vote for every cube with a white disk around its base in this frame.

        A full disk shows 140-320 white table pixels within 12 px of the cube base; the edge of a
        neighbour's disk reaches at most about 45, so 60 separates them. Counting pixels per cube (rather
        than assigning whole white blobs) keeps two touching disks counted for both cubes.
        """
        val = o.rgb.max(-1) / 255.0
        sat = (o.rgb.max(-1) - o.rgb.min(-1)) / np.maximum(o.rgb.max(-1), 1)
        z = backproject(o.depth, o.extrinsic)[..., 2]
        # White and not raised: the arm and the button are white too, but they stand above the table.
        white = (sat < 0.15) & (val > 0.8) & ~(z > 0.02)
        vv, uu = np.mgrid[0:white.shape[0], 0:white.shape[1]]
        for i, c in self.cubes.items():
            u, v = project(np.array([c[0], c[1], 0.0]), o.extrinsic)
            if int((white & ((uu - u) ** 2 + (vv - v) ** 2 <= 144)).sum()) >= DISK_MIN:
                self.white[i] += 1

    def _bind_targets(self):
        """Stage ledger update: bind every cube with at least VOTES_MIN votes as a target."""
        self.targets = [i for i, n in self.white.items() if n >= VOTES_MIN]
        return f"highlight bound: targets {self.targets} (frames with a disk under each cube {self.white})"

    # ---- stage potential: target term, non-target bumps, policy workspace ----
    def _build(self) -> Stage:
        if self.name == "press":
            goal = self.button + [0, 0, APPROACH]
            bumps = [box_bump(f"cube{i}", c) for i, c in self.cubes.items()]
            return Stage("press", goal, [0.06] * 3, Workspace(goal, 0.06, 0.30), bumps, prompt=self.instruction, gripper=None)
        c = self.cubes[self.current]
        goal = c + [0, 0, APPROACH]
        bumps = [box_bump(f"cube{i}", p) for i, p in self.cubes.items() if i != self.current]
        bumps.append(box_bump("button", self.button, half_xy=0.02))
        return Stage(f"pick{self.current}", goal, [0.06] * 3, Workspace(goal, 0.06, 0.30), bumps,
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
        return {"stage": self._stage.name, "targets": self.targets, "picked": self.picked, "white": self.white,
                "grasps": self.grasps, "pressed": self.pressed}

    def _next(self, o):
        """Advance to the unpicked target nearest to the gripper, or to `done` when none is left."""
        todo = [i for i in (self.targets or []) if i not in self.picked]
        self._changed = True
        self.hold_steps, self.grasp_z = 0, None
        self.recovery.reset()
        if not todo:
            self.name = "done"
            return
        self.current = min(todo, key=lambda i: np.linalg.norm(self.cubes[i][:2] - o.p[:2]))
        self.name = "pick"
        self._stage = self._build()

    def on_decision(self, dec):
        """Count departures from W_k without a grasp (retry budget of the pick stage)."""
        if self.name == "pick":
            self.recovery.note(dec)

    def before_query(self, o) -> list:
        """Re-localise the current target cube before a pick query.

        The cube is searched by colour within 5 cm of its believed position, only while the gripper is at
        least 3 cm above the cube top.
        """
        if self.name != "pick" or o.p[2] < self.cubes[self.current][2] + 0.03:
            return []
        new = relocalise(o, self.cubes[self.current], self.colours[self.current], radius=0.05)
        if new is not None and np.linalg.norm(new[:2] - self.cubes[self.current][:2]) > 0.008:
            self.cubes[self.current] = new
            self._stage = self._build()
        return []

    # ---- transition predicates E_k and ledger update (measured feedback only) --
    def update(self, o) -> list:
        """Evaluate the transition predicates E_k on measured feedback and update the stage ledger.

        Highlight votes are collected in WINDOW; the target set is bound after WINDOW (or at the press, if
        that happens after step 40).
        press -> pick: the gripper is within 3 cm of the button axis and below its top + 1.2 cm, and the
        targets are bound. pick -> release: the cube is held for 5 steps and lifted by 6 cm.
        release -> next pick: the gripper opens.

        Returns:
            Event strings for the run log.
        """
        events = []
        if WINDOW[0] <= o.step <= WINDOW[1]:
            self._observe_highlight(o)
        if self.targets is None and o.step > WINDOW[1]:
            events.append(self._bind_targets())
            if self.pressed:
                self._next(o)
        if self.name == "press" and not self.pressed:
            if np.linalg.norm(o.p[:2] - self.button[:2]) < 0.03 and o.p[2] < self.button[2] + 0.012:
                self.pressed = True
                events.append(f"button pressed (z {o.p[2]:.3f})")
                if self.targets is None and o.step > 40:
                    events.append(self._bind_targets())
                if self.targets is not None:
                    self._next(o)
        elif self.name == "pick":
            holding = o.cmd_gripper < 0 and HOLD_MIN < o.finger < HOLD_MAX
            self.hold_steps = self.hold_steps + 1 if holding else 0
            if self.hold_steps == 5:
                self.grasp_z = o.p[2]
            if self.hold_steps >= 5 and self.grasp_z is not None and o.p[2] > self.grasp_z + 0.06:
                self.grasps.append(self.recovery.who)
                self.picked.append(self.current)
                events.append(f"cube {self.current} grasped and lifted, closed by {self.recovery.who}")
                self.name, self._release_pending = "release", True
                self._changed = True
        elif self.name == "release":
            if o.finger > OPEN_MIN and o.cmd_gripper > 0 and not self._release_pending:
                events.append(f"cube {self.current} put back")
                self.cubes[self.current] = np.array([o.p[0], o.p[1], CUBE + 0.002])
                self._next(o)
        return events

    def forced_plan(self, o):
        """Return the field primitive to execute now, or None.

        The primitives are the pick-stage retry budget (`PickRecovery`) and the release stage, which lowers
        the lifted cube to its grasp height, opens the gripper and rises.
        """
        if self.name == "pick":
            return self.recovery.plan(o, self.cubes[self.current])
        if self.name == "release" and self._release_pending:
            self._release_pending = False
            c = self.cubes[self.current]
            low = np.array([c[0], c[1], (self.grasp_z or 0.02) + 0.006])
            down = line(o.p.copy(), low)
            up = [low + [0, 0, 0.012 * k] for k in range(1, 7)]
            return {"name": "put the lifted cube back", "points": down + [low] * 6 + up,
                    "grippers": [-1.0] * len(down) + [1.0] * 12}
        return None
