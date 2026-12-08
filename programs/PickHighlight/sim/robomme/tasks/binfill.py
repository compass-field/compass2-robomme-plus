"""Task field for RoboMME BinFill: put the requested number of cubes of each colour into the bin, then press the button.

Compiled once before control (skills/sim/robomme/binfill, one model decision per layout):
  {"counts": {"red", "green", "blue"}, "bin": id, "bin_hole": id, "button": id, "cubes": [ids], "notes"}
The ids refer to the region table of the reset frame. The compiled counts initialise the stage ledger. A
regular expression on the instruction is a cross-check that only logs (`count_check`); a disagreement is
shown to the model in one second call before control (tools/binfill/crosscheck.py).

Runtime perception (rules on the front RGB-D frame, zero VLM queries in the control loop): in some
episodes only one cube of each colour is on the table at reset and the others appear later at their spawn
places, so a colour-and-height cube detector selects the target of every pick stage and re-localises it
while the gripper is high. The colour of the cube actually carried is read at the lift, and a drop is
confirmed when the cube is no longer seen at the bin (the benchmark removes a counted cube from the scene).

Stages k of the field state z = (k, m):
  pick    : target potential 5 cm above the chosen cube of a still-needed colour; non-target bumps on cubes
            of colours whose count is complete, the bin and the button
  place   : target potential above the bin centre while carrying; bumps on every cube and the button
  discard : field primitive that puts a cube of a complete colour back where it was lifted
  press   : target potential 5 cm above the button; bumps on every cube and the bin
  wait    : no cube of a needed colour visible: the field holds the arm high until one appears
Stage ledger m: remaining count per colour, drops (colour, confirmed), who closed each grasp, discards.
Grasping, placing and pressing inside W_k are left to the policy.
"""
from __future__ import annotations

import re

import numpy as np
from PIL import Image
from scipy import ndimage

from field import Bump, Stage, Workspace
from perception import backproject, project
from tasks.common import APPROACH, CUBE, HOLD_MAX, HOLD_MIN, OPEN_MIN, PickRecovery, box_bump, line, region

COLOURS = ("red", "green", "blue")
WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
         "ten": 10}
BIN_HALF = 0.05             # bin board half side (BinFill.py:217, board_side 0.1)
BIN_DROP_R = 0.045          # release this close to the bin centre (xy) counts as a drop (evaluator: 5 cm)
DWELL_MAX = 64              # steps holding over the bin before the field releases
VERIFY_DELAY = 14           # steps after a release before the drop is checked in the image
PICK_TIMEOUT = 360          # steps in one pick stage before another cube is chosen
# Hue ranges (degrees) of each cube colour.
HUE = {"red": ((0, 14), (340, 361)), "green": ((80, 160),), "blue": ((200, 265),)}


def parse_counts(instruction: str) -> dict:
    """Read the per-colour counts from the instruction with a regular expression (used as a cross-check)."""
    out = {c: 0 for c in COLOURS}
    for word, colour in re.findall(r"\b(\w+) (red|green|blue) cubes?\b", instruction):
        out[colour] = WORDS.get(word, int(word) if word.isdigit() else 0)
    return out


# ---- image predicate: cubes by colour and height ------------------------------------------
def _hsv(rgb):
    """Return hue (degrees), saturation and value (0-1) images of an RGB image."""
    hsv = np.array(Image.fromarray(np.ascontiguousarray(rgb)).convert("HSV")).astype(np.float64)
    return hsv[..., 0] * 360 / 255, hsv[..., 1] / 255, hsv[..., 2] / 255


def detect_cubes(rgb, depth, extrinsic, exclude=None, min_top_px=6, z_range=(0.030, 0.056)):
    """Detect cubes standing on the table from one front RGB-D frame.

    Cube tops are strongly saturated red, green or blue pixels whose world height is that of a cube's top
    face. Touching cubes of one colour are split by k-means on the top-face footprint.

    Args:
        rgb, depth, extrinsic: Front camera image, depth (millimetres) and world-to-camera extrinsic.
        exclude: Optional (xy, radius) in metres; pixels within that distance of xy are ignored (for
            example under the gripper).
        min_top_px: Smallest top-face blob kept, in pixels.
        z_range: Height band of cube tops, world z, metres.

    Returns:
        A list of dicts with the colour, the top centre (world frame) and the blob size in pixels.
    """
    world = backproject(depth, extrinsic)
    z = world[..., 2]
    hue, sat, val = _hsv(rgb)
    top = np.isfinite(z) & (z > z_range[0]) & (z < z_range[1]) & (sat > 0.55) & (val > 0.25)
    if exclude is not None:
        xy, r = exclude
        top &= ~(np.linalg.norm(np.nan_to_num(world[..., :2]) - np.asarray(xy)[:2], axis=-1) < r)
    cubes = []
    for colour, ranges in HUE.items():
        m = top & np.any([(hue >= a) & (hue < b) for a, b in ranges], axis=0)
        labels, n = ndimage.label(m, structure=np.ones((3, 3)))
        for i in range(1, n + 1):
            pts = world[labels == i]
            if len(pts) < min_top_px:
                continue
            for c in _split(pts[:, :2]):
                cubes.append({"colour": colour, "centre": np.array([c[0], c[1], CUBE + 0.002]),
                              "n": int(len(pts))})
    return cubes


def _split(xy, extent_max=0.062):
    """Return the centres of the cubes in one top-face blob: the smallest k whose clusters all fit one footprint."""
    for k in (1, 2, 3, 4):
        if len(xy) < 3 * k:
            break
        cent = xy[np.linspace(0, len(xy) - 1, k).astype(int)].copy() if k > 1 else xy.mean(0, keepdims=True)
        # Deterministic initialisation by farthest-point seeding.
        if k > 1:
            cent = [xy[np.argmax(np.linalg.norm(xy - xy.mean(0), axis=1))]]
            for _ in range(k - 1):
                d = np.min([np.linalg.norm(xy - c, axis=1) for c in cent], axis=0)
                cent.append(xy[np.argmax(d)])
            cent = np.array(cent)
            for _ in range(20):
                lab = np.argmin(np.linalg.norm(xy[:, None] - cent[None], axis=-1), axis=1)
                cent = np.array([xy[lab == j].mean(0) if np.any(lab == j) else cent[j] for j in range(k)])
        lab = np.argmin(np.linalg.norm(xy[:, None] - cent[None], axis=-1), axis=1)
        ok = all(np.all(np.ptp(xy[lab == j], axis=0) <= extent_max) for j in range(k) if np.any(lab == j))
        if ok:
            # Use the footprint centre rather than the mean, because the near faces are partly hidden.
            return [(xy[lab == j].min(0) + xy[lab == j].max(0)) / 2 for j in range(k) if np.any(lab == j)]
    return [(xy.min(0) + xy.max(0)) / 2]


def carried_colour(o, min_px=8):
    """Read the colour of the cube held by the gripper from the front RGB-D frame.

    Saturated pixels whose back-projected points lie within 4 cm of the gripper tip vote for a colour.

    Returns:
        The winning colour (None with fewer than `min_px` votes) and the votes per colour.
    """
    world = backproject(o.depth, o.extrinsic)
    near = np.linalg.norm(np.nan_to_num(world, nan=9.0) - o.p, axis=-1) < 0.04
    if not near.any():
        return None, {}
    hue, sat, _ = _hsv(o.rgb)
    hue, sat = hue[near], sat[near]
    votes = {c: int(np.sum((sat > 0.55) & np.any([(hue >= a) & (hue < b) for a, b in r], axis=0)))
             for c, r in HUE.items()}
    best = max(votes, key=votes.get)
    return (best if votes[best] >= min_px else None), votes


class BinFillField:
    """Task field of BinFill: the current stage and the per-colour stage ledger.

    Transitions use measured gripper feedback and the front RGB-D frame only.

    Args:
        compiled: The compiled decision (see the module docstring).
        regions: The region table of the reset frame.
        instruction: The task instruction.
        verify_drop: Undo a count when the cube is still seen at the bin.
        dwell_release: Let the field release after holding over the bin for DWELL_MAX steps.
        recovery: Enable the pick recovery ladder.
        instruction_rule: Take the counts from the instruction's regular expression instead of the
            compiled decision.
    """

    def __init__(self, compiled: dict, regions: list, instruction: str, verify_drop: bool = True,
                 dwell_release: bool = True, recovery: bool = True, instruction_rule: bool = False):
        self.instruction = instruction
        self.verify_drop, self.dwell_release, self.use_recovery = verify_drop, dwell_release, recovery
        # The compiled counts initialise the stage ledger. The regular expression on the instruction only
        # logs; a disagreement is resolved before control by one second model call
        # (tools/binfill/crosscheck.py), whose answer is the compiled.json read here.
        # instruction_rule=True takes the counts from the regular expression instead.
        parsed = parse_counts(instruction)
        comp = {c: int(compiled["counts"][c]) for c in COLOURS}
        use = parsed if instruction_rule else comp
        self.count_check = "agree" if parsed == comp else \
            f"DISAGREE model {comp} vs instruction rule {parsed}; using {'instruction rule' if instruction_rule else 'model'}"
        self.remaining = dict(use)
        rim = region(regions, compiled["bin"])
        self.bin = np.array(rim["centre"], dtype=float)
        if compiled.get("bin_hole", -1) not in (-1, None):
            hole = region(regions, compiled["bin_hole"])
            # The hole is centred in the board, so average the two estimates.
            self.bin[:2] = (self.bin[:2] + np.array(hole["centre"][:2])) / 2
        self.bin_top = float(max(rim["top_z"], 0.05))
        self.button = np.array(region(regions, compiled["button"])["centre"], dtype=float)
        self.cubes = []              # live cube detections (list of dicts)
        self.target = None           # detection dict of the chosen cube
        self.carry_colour, self.carry_votes = None, {}
        self.drops, self.grasps, self.discards = [], [], 0
        self.recovery = PickRecovery()
        self.name = "pick"
        self._changed = False
        self.hold_steps, self.grasp_z, self.grasp_xy = 0, None, None
        self.stage_steps, self.dwell = 0, 0
        self.verify = None           # pending drop check: (step due, colour, near-bin count before)
        self._discard_pending = False
        self._stage = None
        self._last_o = None

    # ---- perception helpers ---------------------------------------------------------------
    def _detect(self, o):
        """Detect the cubes on the table outside the bin, ignoring the area under a low gripper."""
        excl = (o.p[:2], 0.035) if o.p[2] < 0.12 else None
        cubes = [c for c in detect_cubes(o.rgb, o.depth, o.extrinsic, exclude=excl)
                 if np.linalg.norm(c["centre"][:2] - self.bin[:2]) > BIN_HALF + 0.01]
        return cubes

    def _bin_count(self, o, colour):
        """Count the cubes of `colour` seen on or next to the bin (tops up to 10 cm, for a cube on the rim)."""
        excl = (o.p[:2], 0.035) if o.p[2] < 0.12 else None
        cubes = detect_cubes(o.rgb, o.depth, o.extrinsic, exclude=excl, z_range=(0.030, 0.100))
        return sum(1 for c in cubes if c["colour"] == colour and np.linalg.norm(c["centre"][:2] - self.bin[:2]) < 0.10)

    def _needed(self):
        return [c for c in COLOURS if self.remaining[c] > 0]

    def _choose(self, o):
        """Choose the nearest cube of a needed colour, penalised when a cube of an unneeded colour stands close."""
        self.cubes = self._detect(o)
        need = self._needed()
        cands = [c for c in self.cubes if c["colour"] in need]
        if not cands:
            return None
        bad = [c for c in self.cubes if c["colour"] not in need]

        def score(c):
            s = np.linalg.norm(c["centre"][:2] - o.p[:2])
            for b in bad:
                d = np.linalg.norm(c["centre"][:2] - b["centre"][:2])
                if d < 0.08:
                    s += 0.3 * (0.08 - d) / 0.08 + 0.1
            return s
        return min(cands, key=score)

    # ---- field construction ---------------------------------------------------------------
    def _bin_bump(self):
        return Bump("bin", np.array([self.bin[0], self.bin[1], self.bin_top / 2]),
                    np.array([BIN_HALF + 0.02, BIN_HALF + 0.02, 0.08]))

    def _build(self) -> Stage:
        button = box_bump("button", self.button, half_xy=0.02)
        if self.name in ("pick", "wait", "discard"):
            need = self._needed()
            tgt = self.target["centre"] if self.target is not None else np.array([0.0, 0.0, CUBE])
            others = [box_bump(f"{c['colour']}{k}", c["centre"]) for k, c in enumerate(self.cubes)
                      if c["colour"] not in need and np.linalg.norm(c["centre"][:2] - tgt[:2]) > 0.03]
            goal = tgt + [0, 0, APPROACH] if self.target is not None else np.array([0.0, 0.0, 0.25])
            return Stage(self.name, goal, [0.06] * 3, Workspace(goal, 0.06, 0.30),
                         others + [self._bin_bump(), button], prompt=self.instruction, gripper=1.0)
        if self.name == "place":
            goal = np.array([self.bin[0], self.bin[1], self.bin_top + CUBE + APPROACH])
            others = [box_bump(f"cube{k}", c["centre"]) for k, c in enumerate(self.cubes)
                      if self.grasp_xy is None or np.linalg.norm(c["centre"][:2] - self.grasp_xy) > 0.03]
            return Stage("place", goal, [0.06] * 3, Workspace(goal, 0.06, 0.30), others + [button],
                         prompt=self.instruction, gripper=-1.0)
        goal = self.button + [0, 0, APPROACH]
        others = [box_bump(f"cube{k}", c["centre"]) for k, c in enumerate(self.cubes)]
        return Stage("press", goal, [0.06] * 3, Workspace(goal, 0.06, 0.30), others + [self._bin_bump()],
                     prompt=self.instruction, gripper=None)

    def stage(self) -> Stage:
        """Return the field of the current stage (built on first use)."""
        if self._stage is None:
            self._stage = self._build()
        return self._stage

    def stage_changed(self) -> bool:
        """Return whether the stage changed since the last call, and clear the flag."""
        changed, self._changed = self._changed, False
        return changed

    def ledger(self) -> dict:
        """Return the stage ledger for the run record."""
        return {"stage": self.name, "remaining": self.remaining, "count_check": self.count_check,
                "drops": self.drops, "grasps": self.grasps, "discards": self.discards}

    def _go(self, name, o=None):
        self.name, self._changed = name, True
        self.hold_steps, self.grasp_z, self.stage_steps, self.dwell = 0, None, 0, 0
        self.recovery.reset()
        if name in ("pick", "wait") and o is not None:
            self.target = self._choose(o)
            self.name = "pick" if self.target is not None else "wait"
        elif name == "press" and o is not None:
            self.cubes = self._detect(o)
        self._stage = self._build()

    # ---- hooks ----------------------------------------------------------------------------
    def before_query(self, o) -> list:
        """Choose the first target, or re-localise the chosen cube before a pick query while the gripper is high.

        Returns:
            Event strings for the run log.
        """
        ev = []
        if self._stage is None:
            self._go("pick", o)
            return [f"first target: {self._target_text()} (counts {self.remaining}, {self.count_check})"]
        if self.name == "wait":
            return ev
        if self.name != "pick" or o.p[2] < self.target["centre"][2] + 0.04:
            return ev
        # Re-localise the chosen cube; it may have been pushed, and hidden cubes may have appeared.
        self.cubes = self._detect(o)
        same = [c for c in self.cubes if c["colour"] == self.target["colour"]
                and np.linalg.norm(c["centre"][:2] - self.target["centre"][:2]) < 0.05]
        if same:
            best = min(same, key=lambda c: np.linalg.norm(c["centre"][:2] - self.target["centre"][:2]))
            moved = float(np.linalg.norm(best["centre"][:2] - self.target["centre"][:2]))
            self.target = best
            if moved > 0.02:
                ev.append(f"target cube re-localised by {moved:.3f} m")
        self._stage = self._build()
        return ev

    def on_decision(self, dec):
        """Count departures from W_k without a grasp (pick recovery ladder)."""
        if self.name == "pick":
            self.recovery.note(dec)

    def update(self, o) -> list:
        """Evaluate the transition predicates E_k on measured feedback and update the stage ledger.

        pick -> place or discard: the cube is held for 5 steps and lifted by 3 cm; its colour is read from
        the image. place -> pick or press: the gripper opens (counted within BIN_DROP_R of the bin centre).
        discard -> pick: the gripper opens after the put-back primitive.

        Returns:
            Event strings for the run log.
        """
        events = []
        self._last_o = o
        self.stage_steps += 1
        holding = o.cmd_gripper < 0 and HOLD_MIN < o.finger < HOLD_MAX
        self.hold_steps = self.hold_steps + 1 if holding else 0
        if self._stage is None:
            self._go("pick", o)
        if self.verify is not None and o.step >= self.verify[0]:
            events += self._verify_drop(o)
        if self.name == "pick":
            if self.hold_steps == 5:
                self.grasp_z, self.grasp_xy = o.p[2], o.p[:2].copy()
            if self.hold_steps >= 5 and self.grasp_z is not None and o.p[2] > self.grasp_z + 0.03:
                colour, votes = carried_colour(o)
                seen = colour is not None
                colour = colour or self.target["colour"]
                who = self.recovery.who if self.use_recovery else "policy"
                self.grasps.append(who)
                self.carry_colour, self.carry_votes = colour, votes
                events.append(f"grasped and lifted (finger {o.finger:.3f}), closed by {who}; carried colour "
                              f"{colour} ({'seen' if seen else 'assumed'}, votes {votes})")
                gxy = self.grasp_xy
                if self.remaining[colour] > 0:
                    self._go("place", o)
                else:
                    self._go("discard", o)
                    self._discard_pending = True
                    self.discards += 1
                    events.append(f"{colour} is not needed any more: put it back")
                self.grasp_xy = gxy
                self._stage = self._build()
            elif self.stage_steps > PICK_TIMEOUT:
                events.append(f"pick stage timeout after {self.stage_steps} steps: choose another cube")
                prev = self.target
                self._go("pick", o)
                if self.target is not None and prev is not None and len(self.cubes) > 1:
                    alt = [c for c in self.cubes if c["colour"] in self._needed()
                           and np.linalg.norm(c["centre"][:2] - prev["centre"][:2]) > 0.03]
                    if alt:
                        self.target = min(alt, key=lambda c: np.linalg.norm(c["centre"][:2] - o.p[:2]))
                        self._stage = self._build()
        elif self.name == "place":
            over = np.linalg.norm(o.p[:2] - self.bin[:2]) < 0.03
            self.dwell = self.dwell + 1 if (holding and over) else self.dwell
            if o.finger > OPEN_MIN and o.cmd_gripper > 0:
                d = float(np.linalg.norm(o.p[:2] - self.bin[:2]))
                if d < BIN_DROP_R:
                    before = self._bin_count(o, self.carry_colour)
                    self.remaining[self.carry_colour] -= 1
                    self.drops.append({"colour": self.carry_colour, "step": o.step, "xy_error": round(d, 3),
                                       "confirmed": None})
                    events.append(f"released over the bin (xy error {d:.3f}): {self.carry_colour}, remaining {self.remaining}")
                    if self.verify_drop:
                        self.verify = (o.step + VERIFY_DELAY, self.carry_colour, before)
                else:
                    events.append(f"released off the bin (xy error {d:.3f}), not counted")
                self._go("press" if not self._needed() else "pick", o)
                events.append(f"next: {self.name} {self._target_text()}")
            elif o.cmd_gripper < 0 and o.finger <= HOLD_MIN and self.hold_steps == 0:
                events.append("gripper closed on nothing while carrying: back to pick")
                self._go("pick", o)
        elif self.name == "discard":
            if not self._discard_pending and o.finger > OPEN_MIN and o.cmd_gripper > 0:
                events.append("unneeded cube put back")
                self._go("pick", o)
        return events

    def _verify_drop(self, o):
        """Confirm or undo the last drop from the image.

        The benchmark removes a counted cube from the scene, so a cube that is still seen at the bin was not
        counted (it rests on the rim or beside the bin).
        """
        _, colour, before = self.verify
        self.verify = None
        now = self._bin_count(o, colour)
        if now > before:
            self.remaining[colour] += 1
            self.drops[-1]["confirmed"] = False
            ev = [f"drop not confirmed: a {colour} cube is still seen at the bin ({before} -> {now}); remaining {self.remaining}"]
            if self.name == "press":
                self._go("pick", o)
                ev.append(f"back to pick {self._target_text()}")
            return ev
        self.drops[-1]["confirmed"] = True
        return []

    def _target_text(self):
        """Describe the current target for the run log."""
        if self.name == "pick" and self.target is not None:
            return f"{self.target['colour']} cube at {np.round(self.target['centre'][:2], 3).tolist()}"
        return self.name

    # ---- field primitives -----------------------------------------------------------------
    def forced_plan(self, o):
        """Return the field primitive to execute now (wait high, pick recovery, put back an unneeded cube,
        release over the bin), or None."""
        if self.name == "wait":
            self._go("wait", o)
            if self.name == "pick":
                return None            # a needed cube is visible: query the policy
            hold = np.array([o.p[0], o.p[1], max(o.p[2], 0.25)])
            pts = line(o.p.copy(), hold)
            pts = pts + [hold] * max(16 - len(pts), 4)
            return {"name": "wait for a needed cube", "points": pts, "grippers": [1.0] * len(pts)}
        if self.name == "pick" and self.use_recovery and self.target is not None:
            return self.recovery.plan(o, self.target["centre"])
        if self.name == "discard" and self._discard_pending:
            self._discard_pending = False
            xy = self.grasp_xy if self.grasp_xy is not None else o.p[:2]
            low = np.array([xy[0], xy[1], (self.grasp_z or 0.02) + 0.006])
            above = np.array([xy[0], xy[1], max(o.p[2], low[2] + 0.04)])
            down = line(o.p.copy(), above) + line(above, low)
            up = [low + [0, 0, 0.012 * k] for k in range(1, 7)]
            return {"name": "put the unneeded cube back", "points": down + [low] * 6 + up,
                    "grippers": [-1.0] * len(down) + [1.0] * 12}
        if self.name == "place" and self.dwell_release and self.dwell >= DWELL_MAX:
            self.dwell = 0
            low = np.array([self.bin[0], self.bin[1], self.bin_top + CUBE / 2 + 0.03])
            down = line(o.p.copy(), low)
            pts = down + [low] * 6 + [low + [0, 0, 0.01 * k] for k in range(1, 7)]
            return {"name": "release over the bin", "points": pts, "grippers": [-1.0] * len(down) + [1.0] * 12}
        return None
