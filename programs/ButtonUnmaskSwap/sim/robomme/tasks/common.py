"""Stage building blocks shared by the task fields: bumps, straight paths, re-localisation and pick recovery.

The helpers assume cube-sized objects on a table. All positions are in the world frame, in metres.
"""
from __future__ import annotations

import os

import numpy as np

from field import Bump
from perception import detect_regions

FIELD_CONTACT = os.environ.get("COMPASS_FIELD_CONTACT", "1") != "0"   # 0: fixed W_k, the policy makes every contact
CUBE = 0.04                 # cube edge length, metres
APPROACH = 0.05             # hand-over height above the object top, where the policy completes a grasp reliably
HOLD_MIN, HOLD_MAX = 0.010, 0.033   # finger opening while a cube is held, metres
OPEN_MIN = 0.036            # finger opening above which the gripper counts as open, metres
MARGIN = 0.02               # safety margin added around a non-target object in its bump, metres


def region(regions, rid):
    """Return the entry of the region table with id `rid`."""
    return next(r for r in regions if r["id"] == rid)


def box_bump(name, top_centre, half_xy=CUBE / 2, centre_z=None):
    """Build the non-target bump of a box from its top centre (centred at half its top height by default)."""
    c = np.array([top_centre[0], top_centre[1], top_centre[2] / 2 if centre_z is None else centre_z])
    return Bump(name, c, np.array([half_xy + MARGIN, half_xy + MARGIN, 0.07]))


def line(p, target, step=0.012):
    """Return evenly spaced points from `p` (excluded) to `target` (included), at most `step` apart."""
    n = max(int(np.ceil(np.linalg.norm(np.asarray(target) - p) / step)), 1)
    return [p + (np.asarray(target) - p) * k / n for k in range(1, n + 1)]


def relocalise(o, belief, colour, radius=0.12):
    """Re-localise an object in the current RGB-D frame.

    Returns:
        The top centre of the cube-height raised region of `colour` nearest to `belief` (within
        `radius` in xy), or None if there is none.
    """
    cands = [r for r in detect_regions(o.rgb, o.depth, o.extrinsic)
             if r.kind == "raised" and r.colour == colour and 0.03 < r.top_z < 0.075
             and np.linalg.norm(np.array(r.centre[:2]) - belief[:2]) < radius]
    if not cands:
        return None
    return np.array(min(cands, key=lambda r: np.linalg.norm(np.array(r.centre[:2]) - belief[:2])).centre, dtype=float)


class PickRecovery:
    """Bounded recovery ladder of a pick stage.

    From the same hand-over state the policy tends to repeat the same choice, so each level changes the
    hand-over state: level 1 puts the open gripper at the grasp pose (the policy still closes); level 2,
    under COMPASS (adaptive W_k) only, lets the field close the gripper and lift. `who` names the actor
    that closed the gripper, for the stage ledger.
    """

    NAMES = ("policy", "policy at the grasp pose", "field")

    def __init__(self, lift: float = 0.08):
        self.lift = lift
        self.reset()

    def reset(self):
        """Return to level 0 (called when a new pick stage starts)."""
        self.level, self.rejects = 0, 0
        self._was_inside = False

    @property
    def who(self):
        """Name of the actor that closes the gripper at the current level."""
        return self.NAMES[self.level]

    def note(self, dec):
        """Count departures from W_k without a grasp, from one chunk-test decision.

        The policy can also leave through an accepted chunk that ends in the workspace margin; the next
        chunk is then rejected outside W_k as "potential increases", which counts as a departure too.
        """
        left = dec["reason"] == "leaves workspace" or (
            dec["reason"] == "potential increases" and self._was_inside and not dec["inside_workspace"])
        if not dec["accept"] and left:
            self.rejects += 1
        self._was_inside = bool(dec["inside_workspace"]) or (self._was_inside and not dec["accept"])

    def plan(self, o, top_centre):
        """Return the next recovery primitive once enough departures have been counted, else None.

        Level 0 escalates after two departures, higher levels after one.
        """
        need = 2 if self.level == 0 else 1
        if self.rejects < need:
            return None
        self.rejects = 0
        self.level = min(self.level + 1, 2 if FIELD_CONTACT else 1)
        grasp = np.array([top_centre[0], top_centre[1], top_centre[2] - 0.024])   # just below the cube centre
        above = np.array([grasp[0], grasp[1], max(top_centre[2] + APPROACH, grasp[2])])
        pts = line(o.p.copy(), above) + line(above, grasp)
        if self.level == 1:
            return {"name": "re-handoff at the grasp pose", "points": pts + [grasp] * 4, "grippers": [1.0] * (len(pts) + 4)}
        lift = [grasp + [0, 0, 0.01 * k] for k in range(1, int(round(self.lift / 0.01)) + 1)]
        return {"name": "field closes the gripper and lifts", "points": pts + [grasp] * 8 + lift,
                "grippers": [1.0] * len(pts) + [-1.0] * (8 + len(lift))}
