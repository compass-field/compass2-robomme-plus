"""Task field for RoboMME MoveCube: move the red cube onto the target disk in the demonstrated manner.

The pre-episode demonstration shows one of three manners: grasp and put down, push with the closed
gripper, or sweep the cube with the peg. The evaluator fails an episode carried out in another manner.

Compiled decision (one model call per layout before control; evidence from tools/movecube/prepare_extra.py):
  {"manner": "grasp_putdown" | "gripper_push" | "peg_push", "cube": id, "peg": id, "target": id, ...}
The ids refer to the region table of the reset frame (after the demonstration rearranged the scene).

Evaluator (MoveCube.py:403-580, utils/subgoal_evaluate_func.py:334-349, 574-636):
  grasp_putdown : pick the cube (cube z > 0.05 and grasped); fails if the peg is picked up or the cube comes
                  within 0.048 m (xy) of the target before it is picked; then cube within 0.05 m of the target,
                  not grasped, cube z <= 0.2, TCP z > 0.05.
  gripper_push  : cube within 0.048 m of the target with both fingers > 0.02 (open); fails if the cube or the
                  peg is ever picked up.
  peg_push      : pick up the peg (either end); fails if the cube is picked up or reaches the target first;
                  then cube within 0.048 m of the target with both fingers open (the peg let go).

Stages k (one chain per compiled manner):
  grasp_putdown : pick (5 cm above the cube; non-target bumps on the peg) -> place (above the target while
                  carrying, low peg bumps; tight workspace) -> retreat
  gripper_push  : approach (behind the cube on the target line, low; bumps on the peg and the cube so that
                  corrections pass over the cube) -> push (corridor workspace over cube and target; the cube is
                  tracked in the front RGB-D every step; the gripper term opens when it is on the target)
  peg_push      : pick_peg (5 cm above the peg; bumps on the cube and the target) -> align (sweep start from
                  the peg seen in the hand; option hook_start) -> hook (wide workspace around cube and target
                  while the peg is held; the gripper term opens when the cube is on the target)
Field actions without contact: corrections, the gripper term keeping the gripper closed during a push
(`hold_closed`, closes on nothing) and keeping a held peg held (`hold_peg`), opening the gripper when the
tracked cube is on the target, the dwell release over the target in grasp_putdown. With an empty W_k
(COMPASS (adaptive W_k) only): PickRecovery level 2 (the field closes on the cube or peg and lifts) and one
field sweep with the carried peg. Grasping, pushing and sweeping inside W_k are left to the policy.
Observations used: front RGB-D and calibration (cube and peg by colour at known heights), end-effector
position, finger opening. No simulator state.
"""
from __future__ import annotations

import os

import numpy as np
from PIL import Image

from field import Bump, Stage, Workspace
from perception import backproject
from tasks.common import APPROACH, CUBE, OPEN_MIN, PickRecovery, box_bump, line, region

FIELD_CONTACT = os.environ.get("COMPASS_FIELD_CONTACT", "1") != "0"   # 0: COMPASS (fixed W_k)
ON_TARGET = 0.048          # evaluator: pushed onto the target within cube_half_size*2*1.2 (xy)
DROP_RADIUS = 0.05         # evaluator: dropped onto the target within 0.05 m (xy)
CUBE_HOLD = (0.012, 0.030)  # finger opening while the cube is held (measured in the demonstrations: 0.0183)
PEG_HOLD = (0.004, 0.015)   # finger opening while the peg is held (demonstrations: 0.0089-0.0092)
PEG_TOP = 0.022            # peg top height, metres
DWELL_MAX = 64             # steps holding over the target before the gripper term releases
OPEN_WAIT = 24             # steps after the field opened; the evaluator ends a success within a few steps


def colour_masks(o):
    """Segment the cube and the peg by colour in the front RGB-D frame.

    The cube is saturated red (sat ~0.97), the peg salmon (sat <= 0.63, hue ~10 deg); both measured on
    reset frames.

    Returns:
        Per-pixel world coordinates (H, W, 3), the cube mask and the peg mask.
    """
    hsv = np.array(Image.fromarray(o.rgb).convert("HSV")).astype(np.float64)
    hue, sat, val = hsv[..., 0] * 360 / 255, hsv[..., 1] / 255, hsv[..., 2] / 255
    w = backproject(o.depth, o.extrinsic)
    z = w[..., 2]
    ok = np.isfinite(z)
    red = (hue < 8) | (hue > 352)
    cube = ok & red & (sat > 0.8) & (val > 0.25) & (z > 0.005) & (z < 0.30)
    peg = ok & (hue > 3) & (hue < 25) & (sat > 0.40) & (sat < 0.75) & (z > 0.006) & (z < 0.30)
    return w, cube, peg


def cube_on_table(o, belief=None, radius=0.15):
    """Return the top-face centre of the red cube standing on the table (top near 0.04 m), or None.

    With `belief`, only pixels within `radius` (metres, xy) of it are used.
    """
    w, cube, _ = colour_masks(o)
    top = cube & (w[..., 2] > 0.030) & (w[..., 2] < 0.052)
    pts = w[top]
    if belief is not None and len(pts):
        pts = pts[np.linalg.norm(pts[:, :2] - belief[:2], axis=1) < radius]
    if len(pts) < 8:
        return None
    xy = np.median(pts[:, :2], axis=0)
    return np.array([xy[0], xy[1], CUBE + 0.002])


def peg_segment(o, belief=None, radius=0.15):
    """Return the xy end points of the peg lying on the table (principal axis of its pixels below 3 cm), or None."""
    w, _, peg = colour_masks(o)
    m = peg & (w[..., 2] < 0.030)
    pts = w[m][:, :2]
    if belief is not None and len(pts):
        pts = pts[np.linalg.norm(pts - belief[:2], axis=1) < radius]
    if len(pts) < 15:
        return None
    c = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    axis = vt[0]
    t = (pts - c) @ axis
    return c + axis * np.quantile(t, 0.02), c + axis * np.quantile(t, 0.98)


def peg_in_hand(o, radius=0.25):
    """Return the far end (xy) of the peg held in the gripper, or None if too few pixels are visible.

    The peg pixels above the table near the gripper are fitted with a principal axis; the end of that axis
    farther from the gripper is returned.
    """
    w, _, peg = colour_masks(o)
    m = peg & (w[..., 2] > 0.012)
    pts = w[m][:, :2]
    if len(pts):
        pts = pts[np.linalg.norm(pts - o.p[:2], axis=1) < radius]
    if len(pts) < 15:
        return None
    c = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    t = (pts - c) @ vt[0]
    ends = [c + vt[0] * np.quantile(t, 0.02), c + vt[0] * np.quantile(t, 0.98)]
    far = max(ends, key=lambda e: np.linalg.norm(e - o.p[:2]))
    return far


class NoContactRecovery(PickRecovery):
    """Pick recovery ladder of COMPASS (fixed W_k): level 2 is replaced by another re-hand-over at the grasp pose."""

    def plan(self, o, top_centre):
        """Return the next recovery primitive, restarting at level 1 instead of escalating to level 2."""
        if self.level >= 1 and self.rejects >= 1:
            self.level = 0
            self.rejects = 2
        return super().plan(o, top_centre)


class MoveCubeField:
    """Task field of MoveCube; the compiled manner selects the stage chain.

    Args:
        compiled: The compiled decision (see the module docstring).
        regions: The region table of the reset frame.
        instruction: The task instruction.
        field_contact: Allow field primitives that make contact (also requires COMPASS_FIELD_CONTACT != 0).
        hold_closed: The gripper term keeps the gripper closed during approach and push.
        open_dist: Tracked cube-target distance at which the field opens the gripper, metres.
        guard: Workspace guard of the pick and hook stages (see `field.Workspace`).
        place_radius: Radius of the place workspace and of the dwell region, metres.
        push_timeout: Steps in the push stage before returning to approach.
        track: Track the cube in the front RGB-D frame during push and hook.
        pick_radius: Radius of the cube pick workspace, metres.
        hook_bumps, pick_timeout, pick_ring, hook_start, hook_timeout, repick_free, hold_peg: See the
            comments in the constructor.
    """

    def __init__(self, compiled: dict, regions: list, instruction: str, field_contact: bool = True,
                 hold_closed: bool = True, open_dist: float = 0.035, guard: float = 0.5, place_radius: float = 0.03,
                 push_timeout: int = 240, track: bool = True, pick_radius: float = 0.025,
                 hook_bumps: bool = False, pick_timeout: int = 0, pick_ring: bool = False,
                 hook_start: bool = False, hook_timeout: int = 96, repick_free: bool = False,
                 hold_peg: bool = False):
        self.instruction = instruction
        self.manner = compiled["manner"]
        self.cube = np.array(region(regions, compiled["cube"])["centre"], dtype=float)
        self.cube[2] = CUBE + 0.002
        t = region(regions, compiled["target"])
        # A cube touching the disk in the image splits it into purple and white pieces, so every low
        # purple/white region within 6 cm of the compiled one is merged (bounding box of the union).
        parts = [r for r in regions if r["top_z"] < 0.016 and r["colour"] in ("purple", "white", "magenta")
                 and np.linalg.norm(np.array(r["centre"][:2]) - np.array(t["centre"][:2])) < 0.06] or [t]
        lo = np.min([np.array(r["centre"][:2]) - r["half_extent"][:2] for r in parts], axis=0)
        hi = np.max([np.array(r["centre"][:2]) + r["half_extent"][:2] for r in parts], axis=0)
        self.target = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, 0.009])
        pr = region(regions, compiled["peg"])
        pc = np.array(pr["centre"], dtype=float)
        # Until the first image refines it, the peg is the diagonal of its region box that best fits.
        hx, hy = pr["half_extent"][0], pr["half_extent"][1]
        self.peg_ends = (pc[:2] - [hx, hy], pc[:2] + [hx, hy])
        self.peg_refined = False
        self.field_contact = field_contact and FIELD_CONTACT
        self.hold_closed, self.open_dist, self.guard = hold_closed, open_dist, guard
        self.place_radius, self.push_timeout, self.track = place_radius, push_timeout, track
        self.pick_radius = pick_radius
        # hook_bumps keeps the gripper itself off the cube and the target while the peg is held (the
        # demonstration sweeps with the peg, the gripper passing 10 cm beside the cube-target line);
        # pick_timeout hands over again when the gripper stays in a pick workspace without grasping.
        self.hook_bumps, self.pick_timeout = hook_bumps, pick_timeout
        # pick_ring (grasp_putdown): low bumps on a ring 5.5 cm around the cube, where a push would start (the
        # manner fails when the cube reaches the target before it is grasped); the column straight above the
        # cube stays free for the grasp.
        self.pick_ring = pick_ring
        # hook_start (peg_push): after the peg is lifted, the field first brings the gripper to a sweep start
        # computed from the peg seen in the hand (its far link 7 cm behind the cube on the target line), then
        # hands over. hook_timeout: steps in the hook stage without the cube approaching the target, after
        # which COMPASS (fixed W_k) re-aligns and COMPASS (adaptive W_k) sweeps the cube once with the
        # carried peg.
        self.hook_start, self.hook_timeout = hook_start, hook_timeout
        self.sweep_start, self.peg_far = None, None
        self.sweeps = []
        # repick_free (peg_push): once the peg has been lifted, the evaluator's peg stage is over and no failure
        # check remains, so a re-pick after a drop has no cube or target bumps (a dropped peg can lie against
        # the cube next to the target).
        self.repick_free = repick_free
        # hold_peg (peg_push): the gripper term keeps the peg held in align/hook until the tracked cube is on the
        # target (a peg let go earlier leaves the cube short of the target). It makes no new contact.
        self.hold_peg = hold_peg
        self.held_overrides = 0
        self.ws_steps = 0
        self.recovery = PickRecovery() if self.field_contact else NoContactRecovery()
        self.grasps, self.releases, self.opens, self.cube_track = [], [], [], []
        self.name = {"grasp_putdown": "pick", "gripper_push": "approach", "peg_push": "pick_peg"}[self.manner]
        self._changed = False
        self.hold_steps, self.grasp_z, self.dwell, self.stage_steps = 0, None, 0, 0
        self.release_p, self.min_dist, self._open_now, self._release_by = None, 9.0, False, "policy"
        self.push_start = None
        self._stage = self._build()

    # ---- geometry --------------------------------------------------------------
    def _peg_grip(self):
        """Return the grasp point on the peg: the centre of the half farther from the cube.

        The peg is two 0.1 m links (`object_generation.build_peg`); the demonstration grasps one link at its
        centre.
        """
        a, b = self.peg_ends
        far, near = (a, b) if np.linalg.norm(a - self.cube[:2]) > np.linalg.norm(b - self.cube[:2]) else (b, a)
        return far + (near - far) * 0.25

    def _peg_points(self, n=6):
        """Return n evenly spaced points along the peg (xy)."""
        a, b = self.peg_ends
        return [a + (b - a) * k / (n - 1) for k in range(n)]

    def _peg_bumps(self, low=False):
        """Build a chain of non-target bumps along the peg (lower ones with `low`)."""
        hz = 0.033 if low else 0.07
        return [Bump(f"peg{k}", np.array([p[0], p[1], 0.011]), np.array([0.03, 0.03, hz]))
                for k, p in enumerate(self._peg_points())]

    def _cube_bump(self, low=False):
        """Build the non-target bump of the cube (lower with `low`)."""
        b = box_bump("cube", self.cube)
        if low:
            b.half[2] = 0.033
        return b

    def _target_bump(self):
        # In peg_push the cube must not be pushed onto the target before the peg is held.
        return Bump("target", np.array([self.target[0], self.target[1], 0.0]), np.array([0.06, 0.06, 0.05]))

    def _push_dir(self):
        """Return the unit xy direction from the cube to the target."""
        d = self.target[:2] - self.cube[:2]
        n = np.linalg.norm(d)
        return d / n if n > 1e-6 else np.array([1.0, 0.0])

    def _build(self) -> Stage:
        ins = self.instruction
        if self.name == "pick":
            goal = self.cube + [0, 0, APPROACH]
            ring = [Bump(f"ring{k}", np.array([self.cube[0] + 0.055 * np.cos(a), self.cube[1] + 0.055 * np.sin(a), 0.015]),
                         np.array([0.025, 0.025, 0.03])) for k, a in enumerate(np.arange(8) * np.pi / 4)] \
                if self.pick_ring else []
            return Stage("pick", goal, [0.06] * 3, Workspace(goal, self.pick_radius, 0.30, guard=self.guard), self._peg_bumps() + ring,
                         prompt=ins, gripper=1.0)
        if self.name == "place":
            goal = np.array([self.target[0], self.target[1], 0.009 + CUBE + APPROACH])
            return Stage("place", goal, [0.06] * 3, Workspace(goal, self.place_radius, 0.30), self._peg_bumps(low=True),
                         prompt=ins, gripper=-1.0)
        if self.name == "retreat":
            goal = self.release_p + [0, 0, 0.10]
            return Stage("retreat", goal, [0.06] * 3, Workspace(goal, 0.04, 0.40), self._peg_bumps(), prompt=ins,
                         gripper=1.0)
        if self.name == "approach":
            u = self._push_dir()
            xy = self.cube[:2] - u * 0.065
            goal = np.array([xy[0], xy[1], 0.025])
            return Stage("approach", goal, [0.05] * 3, Workspace(goal, 0.03, 0.06), self._peg_bumps() + [self._cube_bump()],
                         prompt=ins, gripper=-1.0 if self.hold_closed else 1.0, transit_z=0.12)
        if self.name == "push":
            mid = (self.cube[:2] + self.target[:2]) / 2
            span = float(np.linalg.norm(self.target[:2] - self.cube[:2])) / 2
            # Corrections return behind the tracked cube, never through it; the push itself stays with the policy.
            xy = self.cube[:2] - self._push_dir() * 0.065
            goal = np.array([xy[0], xy[1], 0.025])
            self._built_cube = self.cube.copy()
            return Stage("push", goal, [0.05] * 3, Workspace(np.r_[mid, 0.0], span + 0.08, 0.12),
                         self._peg_bumps(low=True) + [self._cube_bump()],
                         prompt=ins, gripper=-1.0 if self.hold_closed else 1.0, transit_z=0.12)
        if self.name == "pick_peg":
            c = self._peg_grip()
            goal = np.array([c[0], c[1], PEG_TOP + APPROACH])
            if self.repick_free and any(g["what"] == "peg" for g in self.grasps):
                return Stage("pick_peg", goal, [0.06] * 3, Workspace(goal, 0.07, 0.30), [], prompt=ins, gripper=1.0)
            return Stage("pick_peg", goal, [0.06] * 3, Workspace(goal, 0.07, 0.30, guard=self.guard),
                         [self._cube_bump(), self._target_bump()], prompt=ins, gripper=1.0)
        # Hook stage: the peg is held and the policy sweeps the cube, in a wide workspace over cube and target.
        mid = (self.cube[:2] + self.target[:2]) / 2
        span = float(np.linalg.norm(self.target[:2] - self.cube[:2])) / 2
        goal = np.array([mid[0], mid[1], 0.10])
        if self.hook_start:
            # With hook_start the hook goal is the sweep start itself, so corrections return the gripper to where
            # a sweep begins rather than above the cube-target midpoint, from where a descent crosses the cube bump.
            goal = self._align_goal()
        if self.name == "align":
            g = self._align_goal()
            bumps = [Bump("cube", np.array([self.cube[0], self.cube[1], 0.02]), np.array([0.045, 0.045, 0.07])),
                     Bump("target", np.array([self.target[0], self.target[1], 0.0]), np.array([0.05, 0.05, 0.07]))]
            return Stage("align", g, [0.05] * 3, Workspace(g, 0.02, 0.06), bumps, prompt=ins, gripper=-1.0,
                         transit_z=0.15)
        if not self.hook_bumps:
            return Stage("hook", goal, [0.08] * 3, Workspace(np.r_[mid, 0.10], span + 0.18, 0.30), [], prompt=ins, gripper=-1.0)
        self._built_cube = self.cube.copy()
        bumps = [Bump("cube", np.array([self.cube[0], self.cube[1], 0.02]), np.array([0.045, 0.045, 0.05])),
                 Bump("target", np.array([self.target[0], self.target[1], 0.0]), np.array([0.05, 0.05, 0.05]))]
        return Stage("hook", goal, [0.08] * 3, Workspace(np.r_[mid, 0.10], span + 0.18, 0.30, guard=self.guard), bumps,
                     prompt=ins, gripper=-1.0)

    def _align_goal(self):
        """Return the gripper position that puts the far link of the held peg 7 cm behind the cube on the
        cube-target line."""
        u = self._push_dir()
        hit = self.cube[:2] - u * 0.07
        if self.peg_far is not None and self.sweep_start is not None:
            # Offset from the gripper to the centre of the far link, as seen in the hand at the last query.
            v = self.peg_far - self.sweep_start[:2]
            L = np.linalg.norm(v)
            off = v / max(L, 1e-6) * max(L - 0.05, 0.0)
            xy = hit - off
        else:
            lat = np.array([-u[1], u[0]])
            xy = self.cube[:2] - u * 0.10 + lat * 0.10
        return np.array([xy[0], xy[1], 0.035])

    def stage(self) -> Stage:
        """Return the field of the current stage."""
        return self._stage

    def stage_changed(self) -> bool:
        """Return whether the stage changed since the last call, and clear the flag."""
        changed, self._changed = self._changed, False
        return changed

    def ledger(self) -> dict:
        """Return the stage ledger for the run record."""
        return {"manner": self.manner, "stage": self.name, "grasps": self.grasps, "releases": self.releases,
                "field_opens": self.opens, "min_cube_target": round(self.min_dist, 3),
                "cube_track": self.cube_track[-40:], "peg_refined": self.peg_refined, "field_sweeps": self.sweeps,
                "peg_hold_overrides": self.held_overrides}

    def _go(self, name):
        self.name, self._changed = name, True
        self.hold_steps, self.dwell, self.stage_steps, self.ws_steps = 0, 0, 0, 0
        self.recovery.reset()
        self._stage = self._build()

    # ---- image predicates before each policy query ------------------------------
    def before_query(self, o) -> list:
        """Run the image predicates before a policy query: refine the peg axis, re-localise the cube while the
        gripper is high, and measure the peg held in the hand during align.

        Returns:
            Event strings for the run log.
        """
        ev = []
        if not self.peg_refined:
            # First query: search near the compiled peg region. After a drop: anywhere on the table, arm high.
            first = o.step == 0
            seg = peg_segment(o, np.r_[(self.peg_ends[0] + self.peg_ends[1]) / 2] if first else None)
            # Accept only a whole peg (two 0.1 m links; partly hidden by the arm it reads shorter), else retry later.
            if seg is not None and not 0.14 < np.linalg.norm(seg[1] - seg[0]) < 0.26:
                seg = None
            self.peg_refined = first or seg is not None
            if seg is not None:
                self.peg_ends = seg
                ev.append(f"peg axis from the image: {np.round(seg[0], 3).tolist()} -> {np.round(seg[1], 3).tolist()}")
                self._stage = self._build()
        if self.name in ("pick", "approach") and o.p[2] > 0.08:
            new = cube_on_table(o, self.cube, 0.10)
            if new is not None and np.linalg.norm(new[:2] - self.cube[:2]) > 0.008:
                ev.append(f"cube re-localised by {np.linalg.norm(new[:2] - self.cube[:2]):.3f} m")
                self.cube = new
                self._stage = self._build()
        if self.name == "align":
            far = peg_in_hand(o)
            if far is not None:
                self.peg_far, self.sweep_start = far, o.p.copy()
                self._stage = self._build()
        if self.name == "pick_peg" and o.p[2] > 0.08 and self.stage_steps > 0:
            seg = peg_segment(o, np.r_[(self.peg_ends[0] + self.peg_ends[1]) / 2])
            if seg is not None:
                self.peg_ends = seg
                self._stage = self._build()
        return ev

    def on_decision(self, dec):
        """Count departures from W_k without a grasp (pick recovery ladder)."""
        if self.name in ("pick", "pick_peg"):
            self.recovery.note(dec)

    # ---- transition predicates (measured feedback only) -------------------------
    def _track_cube(self, o):
        """Update the tracked cube position and return its xy distance to the target, or None if not seen."""
        new = cube_on_table(o, self.cube, 0.12)
        if new is None:
            return None
        self.cube = new
        d = float(np.linalg.norm(new[:2] - self.target[:2]))
        self.min_dist = min(self.min_dist, d)
        if o.step % 8 == 0:
            self.cube_track.append([o.step, round(d, 3)])
        return d

    def update(self, o) -> list:
        """Evaluate the transition predicates E_k on measured feedback and update the stage ledger.

        Returns:
            Event strings for the run log.
        """
        events = []
        self.stage_steps += 1
        if self.name in ("pick", "pick_peg") and self._stage.workspace.contains(o.p):
            self.ws_steps += 1
        if self.name in ("pick", "place"):
            lo, hi = CUBE_HOLD
        else:
            lo, hi = PEG_HOLD
        holding = o.cmd_gripper < 0 and lo < o.finger < hi
        self.hold_steps = self.hold_steps + 1 if holding else 0
        if self.name == "pick":
            if self.hold_steps == 5:
                self.grasp_z = o.p[2]
            if self.hold_steps >= 5 and self.grasp_z is not None and o.p[2] > self.grasp_z + 0.03:
                self.grasps.append({"what": "cube", "by": self.recovery.who, "step": o.step})
                events.append(f"cube grasped and lifted (finger {o.finger:.3f}, z {o.p[2]:.3f}), closed by {self.recovery.who}")
                self._go("place")
        elif self.name == "place":
            d = float(np.linalg.norm(o.p[:2] - self.target[:2]))
            if holding and d < self.place_radius:
                self.dwell += 1
            if o.finger > OPEN_MIN and o.cmd_gripper > 0:
                self.releases.append({"step": o.step, "xy_error": round(d, 3), "z": round(float(o.p[2]), 3),
                                      "by": self._release_by})
                self._release_by = "policy"
                if d < DROP_RADIUS:
                    events.append(f"released over the target (xy error {d:.3f}, z {o.p[2]:.3f})")
                    self.release_p = o.p.copy()
                    self._go("retreat")
                else:
                    events.append(f"released off the target (xy error {d:.3f}): back to pick")
                    self.cube = np.array([o.p[0], o.p[1], CUBE + 0.002])
                    self._go("pick")
            elif o.cmd_gripper < 0 and o.finger <= CUBE_HOLD[0] and self.hold_steps == 0 and self.stage_steps > 8:
                events.append(f"cube lost while carrying (finger {o.finger:.3f}): back to pick")
                self._go("pick")
        elif self.name == "approach":
            d = float(np.linalg.norm(o.p - self._stage.goal))
            if d < 0.025:
                events.append(f"at the push start (error {d:.3f}, z {o.p[2]:.3f})")
                self.push_start = o.step
                self._go("push")
        elif self.name == "push":
            d = self._track_cube(o) if self.track else None
            if self._open_now and o.step - self._open_step > OPEN_WAIT:
                # The episode did not end, so the evaluator did not count it: the cube is not on the target.
                self._open_now = False
                self.opens[-1]["ended_episode"] = False
                events.append(f"no success {OPEN_WAIT} steps after opening (tracked {d}): back to approach")
                self._go("approach")
                return events
            if d is not None and d < self.open_dist and not self._open_now:
                self._open_now, self._open_step = True, o.step
                self.opens.append({"step": o.step, "cube_target": round(d, 3), "why": "cube on target"})
                events.append(f"cube on the target (tracked distance {d:.3f}): field opens the gripper")
            if np.linalg.norm(self.cube[:2] - self._built_cube[:2]) > 0.01:
                self._stage = self._build()
            if self.stage_steps > self.push_timeout and not self._open_now:
                events.append(f"push stage timeout (cube-target {self.min_dist:.3f}): back to approach")
                self._go("approach")
        elif self.name == "pick_peg":
            if self.hold_steps == 5:
                self.grasp_z = o.p[2]
            if self.hold_steps >= 5 and self.grasp_z is not None and o.p[2] > self.grasp_z + 0.03:
                self.grasps.append({"what": "peg", "by": self.recovery.who, "step": o.step})
                events.append(f"peg grasped and lifted (finger {o.finger:.3f}, z {o.p[2]:.3f}), closed by {self.recovery.who}")
                self._go("align" if self.hook_start else "hook")
        elif self.name == "align":
            if not (PEG_HOLD[0] < o.finger < PEG_HOLD[1]) and self.stage_steps > 8:
                events.append(f"peg lost while aligning (finger {o.finger:.3f}): back to pick_peg")
                self.peg_refined = False
                self._go("pick_peg")
            elif np.linalg.norm(o.p - self._stage.goal) < 0.03:
                events.append(f"at the sweep start (error {np.linalg.norm(o.p - self._stage.goal):.3f}): hook")
                self._hook_d0 = self.min_dist if self.min_dist < 9 else float(np.linalg.norm(self.cube[:2] - self.target[:2]))
                self._go("hook")
        elif self.name == "hook":
            d = self._track_cube(o) if self.track else None
            if self._open_now and o.step - self._open_step > OPEN_WAIT:
                self._open_now = False
                self.opens[-1]["ended_episode"] = False
                events.append(f"no success {OPEN_WAIT} steps after opening (tracked {d}): peg dropped, back to pick_peg")
                self.peg_refined = False
                self._go("pick_peg")
                return events
            if self.hook_bumps and np.linalg.norm(self.cube[:2] - self._built_cube[:2]) > 0.01:
                self._stage = self._build()
            if d is not None and d < self.open_dist and not self._open_now:
                self._open_now, self._open_step = True, o.step
                self.opens.append({"step": o.step, "cube_target": round(d, 3), "why": "cube on target"})
                events.append(f"cube on the target (tracked distance {d:.3f}): field opens the gripper")
            if self.hook_start and not self._open_now and self.stage_steps >= self.hook_timeout:
                d0 = getattr(self, "_hook_d0", 9.0)
                if self.min_dist > d0 - 0.02:
                    if self.field_contact and not self.sweeps:
                        self._sweep_now = True
                        self.stage_steps = 0          # the sweep runs inside this hook stage; restart its clock
                        self._hook_d0 = self.min_dist
                        events.append(f"hook timeout (cube-target {self.min_dist:.3f}): field sweeps with the peg")
                    else:
                        events.append(f"hook timeout (cube-target {self.min_dist:.3f}): re-align")
                        self._go("align")
                        return events
                else:
                    self._hook_d0 = self.min_dist
                    self.stage_steps = 0
            if not self._open_now and o.cmd_gripper > 0 and o.finger > OPEN_MIN and self.stage_steps > 8:
                events.append(f"peg released before the cube reached the target (cube-target {self.min_dist:.3f}): back to pick_peg")
                self.peg_refined = False
                self._go("pick_peg")
        return events

    # ---- gripper term -----------------------------------------------------------
    def gripper(self, o, cmd: float) -> float:
        """Apply the gripper term: open on target and in retreat, hold the peg, keep closed while pushing."""
        if self._open_now or self.name == "retreat":
            return 1.0
        if self.hold_peg and self.name in ("align", "hook") and cmd > 0:
            self.held_overrides += 1
            return -1.0
        if self.name in ("approach", "push") and self.hold_closed:
            return -1.0
        return cmd

    # ---- field primitives ---------------------------------------------------------
    def forced_plan(self, o):
        """Return the field primitive to execute now (sweep with the peg, pick recovery, dwell release), or None."""
        if self.pick_timeout and self.name in ("pick", "pick_peg") and self.hold_steps == 0 \
                and self.ws_steps >= self.pick_timeout:
            # Stage timeout: hovering in the pick workspace without a grasp. Count it like a departure so that
            # the recovery ladder changes the hand-over state (level 1: open gripper at the grasp pose).
            self.ws_steps = 0
            self.recovery.rejects = max(self.recovery.rejects, 2)
        if self.name == "hook" and getattr(self, "_sweep_now", False):
            # COMPASS (adaptive W_k) only: return to the sweep start, then move the carried peg along the
            # cube-target line; the gripper term opens when the tracked cube is on the target.
            self._sweep_now = False
            self.sweeps.append({"step": o.step, "cube_target": round(self.min_dist, 3)})
            u = np.r_[self._push_dir(), 0.0]
            start = self._align_goal()
            up = np.array([o.p[0], o.p[1], 0.15])
            over = np.array([start[0], start[1], 0.15])
            dist = float(np.linalg.norm(self.target[:2] - self.cube[:2])) + 0.02
            sweep = [start + u * 0.01 * k for k in range(1, int(dist / 0.01) + 1)]
            pts = line(o.p.copy(), up) + line(up, over) + line(over, start) + sweep
            return {"name": "field sweeps the cube with the carried peg (contact)", "points": pts,
                    "grippers": [-1.0] * len(pts)}
        if self.name == "pick":
            return None if self.hold_steps > 0 else self.recovery.plan(o, self.cube)
        if self.name == "pick_peg":
            if self.hold_steps > 0:
                return None
            c = self._peg_grip()
            return self.recovery.plan(o, np.array([c[0], c[1], 0.034]))
        if self.name != "place" or self.dwell < DWELL_MAX:
            return None
        self.dwell = 0
        self._release_by = "field"
        low = np.array([self.target[0], self.target[1], 0.075])
        down = line(o.p.copy(), low)
        up = [low + [0, 0, 0.012 * k] for k in range(1, 9)]
        return {"name": "release over the placement goal", "points": down + [low] * 6 + up,
                "grippers": [-1.0] * len(down) + [1.0] * (6 + len(up))}
