"""Task field for RoboMME InsertPeg: grasp the demonstrated peg end and insert the other end into the box.

The demonstration video shows which end of which peg is grasped and from which side of the box the peg is
inserted; the task repeats both.

Compiled decision (one model call per layout, before control; evidence from tools/insertpeg/demo_evidence.py,
cross-checked by tools/insertpeg/crosscheck.py):
  {"grasp_end": id|0, "insert_end": id|0, "grasp_xy": [x, y], "insert_xy": [x, y], "box": id,
   "other_peg_ends": [ids], "side": "left"|"right", "evidence_agrees": bool, "notes": str}
(0 = that end is not in the region table). The ids refer to the region table of the reset frame (each peg end
is its own region; region centres are top centres, peg top z ~0.022, box top ~0.08).

Stages k of the field state z = (k, m):
  stage pick   : goal 5 cm above the grasp end; policy workspace (radius R_PICK) around it with a guard;
                 bumps on the other end of the same peg, on both ends of the other pegs and on the box.
                 Retry ladder: re-handoff at the grasp pose, then (adaptive W_k) the field closes and lifts.
  stage insert : carrying. The policy workspace is the whole demonstrated side of the box (a very large
                 cylinder whose boundary runs just past the box centre); outside it the field pulls the
                 gripper to a goal SIDE_OFF out on that side at GOAL_Z, and a bump on the box makes a low
                 approach from the other side detour over it. Gripper term keeps the gripper closed.
  stage align  : the carried peg is low on the demonstrated side: goal on the hole axis ALIGN_OFF out at hole
                 height, tolerance diagonal in the hole-axis frame (tight across the axis and in z); policy
                 workspace = a low, narrow box on the axis at the entrance, where the policy pushes the peg in.
                 The entrance is closed while the insert end points away from the box. A yaw term (field
                 primitive, no contact) turns the carried peg onto the hole axis when the error exceeds YAW_TOL.
                 Option insert_empty: an empty workspace, in which the field pushes the aligned peg into the hole.
The hole axis and the box centre come from the box top face in the first RGB-D frame (tools/insertpeg/box_axis.py).
If the peg is lost (fingers closed on nothing) the field returns to pick, rises clear and re-localises the peg by
its two end colours in the current frame.
Orientation term of the carried peg: in the insert and align stages corrections keep the gripper orientation the
policy has given the peg (and the yaw term turns it about world z), instead of turning back toward the home
orientation; runtime.cartesian_to_joint is wrapped below for that.
Transitions use the measured end-effector pose, the finger opening and the front RGB-D frame. Grasping,
carrying and pushing the peg into the hole inside W_k are left to the policy.
"""
from __future__ import annotations

import numpy as np

import runtime
from field import Bump, Stage, Workspace
from perception import detect_regions
from tasks.common import FIELD_CONTACT, PickRecovery, line

APPROACH = 0.05          # hand-over height above the object top, metres
PEG_TOP = 0.022          # peg top face height (region table)
GRASP_Z = 0.012          # end-effector height when holding a peg end at its centre (demonstration: 0.010)
LIFT_Z = 0.07            # carried peg counts as lifted above this end-effector height
HOLD_MIN, HOLD_MAX = 0.003, 0.033   # finger opening while a 2 cm peg is held, metres
R_PICK = 0.035           # pick workspace radius: the other end of the same peg is 5 cm away
SIDE_OFF = 0.22          # insert goal: this far from the box centre along world y on the demonstrated side
GOAL_Z = 0.15            #   (the policy's own pre-insertion pose: about 0.23 m out, then down to 0.04 and slide in)
WS_HALF_R = 1.0          # insert workspace: a cylinder this large, so its boundary is nearly the plane
WS_BOUNDARY = 0.045      #   y = box y - side * WS_BOUNDARY (commanded pushes overshoot the box centre by ~0.04)
HOLE_Z = 0.045           # align stage: end-effector height for a level peg in the hole (hole z 0.023-0.057)
ALIGN_OFF = 0.13         #   standoff of the align goal (peg tip just outside the box face)
ALIGN_SIGMA = (0.02, 0.15, 0.015)   # x, y, z: tight across the hole axis, loose along it
WS_ALIGN_OFF, WS_ALIGN_R, WS_ALIGN_ZMAX = 0.075, 0.065, 0.055  # policy workspace at the entrance (low and on the axis)
RELOC_TRIES = 3          # re-localisation attempts after a lost peg (one per policy query)
WS_AXIS_ALONG, WS_AXIS_ACROSS = (-0.10, 0.145), 0.025   # entrance workspace in the hole-axis frame
TIGHT_ZMAX = 0.05        # option tight_z: entrance workspace top 0.05 m, chunk ends at most 0.005 m above it
REVERSED_GATE = 30.0     # insert-end direction error above which the entrance workspace is closed
LIFT_CLEAR_Z = 0.25      # after a lost peg the open gripper rises to this height before re-localising
ALIGNED_ACROSS, ALIGNED_DZ, ALIGNED_YAW = 0.015, 0.010, 10.0   # "aligned at the entrance" (ceiling measurement)
PUSH_END = 0.06          # empty insert: the field pushes the gripper to this distance out along the axis
PUSH_STEP = 0.004        # step length of the empty-workspace push, metres
RELOC_RADIUS = 0.25      # a dropped peg is searched for within this distance of where it was lost
CLOSE_Z_MAX, CLOSE_XY_MAX = 0.04, 0.045   # a lift counts only after a closure low and near the grasp end
LOST_MAX = 0.002         # finger opening below this with the gripper closed: closed on nothing
LOST_STEPS = 5           # consecutive steps below LOST_MAX that mean the peg is lost
PICK_HOVER_MAX = 160     # steps inside the pick workspace without a closure count as one departure

YAW_TOL = 6.0            # degrees: peg axis vs hole axis tolerance before the field turns the carried peg
TURNS_MAX = 6            # turn primitives per episode (each at most TURN_MAX degrees)
TURN_MAX = 90.0          # degrees
TURN_MIN_ALONG = 0.12    # turn only with the gripper this far out along the axis (peg half-length beyond it 0.075)
Q7_LIMIT = 2.85          # rad, wrist joint range used when choosing the turn direction (Panda limit 2.90)

# Orientation term of the current stage, read by _c2j: keep the current orientation ("on") and an optional
# pending yaw turn in radians ("turn").
_KEEP_ORIENTATION = {"on": False, "turn": None}
_orig_c2j = runtime.cartesian_to_joint


def _c2j(ep, o, points, grippers, counts):
    """Convert end-effector positions to joint actions with the orientation term of the current stage.

    Corrections normally turn back toward the home orientation. In the insert and align stages the field
    keeps the orientation the policy has given the carried peg, or applies a pending turn of the yaw term.
    The signature is that of `runtime.cartesian_to_joint`.
    """
    if not _KEEP_ORIENTATION["on"]:
        return _orig_c2j(ep, o, points, grippers, counts)
    old, old_home = ep.restore_orientation, ep.home_quat
    turn = _KEEP_ORIENTATION.get("turn")
    if turn is not None:
        # Yaw term: turn the gripper about world z by `turn` radians (at most runtime.ROT_STEP per action).
        _KEEP_ORIENTATION["turn"] = None
        q_now = ep.kin.fk_pose(o.q)[1]
        qz = np.array([np.cos(turn / 2), 0.0, 0.0, np.sin(turn / 2)])
        ep.home_quat = _qmul(qz, q_now)
        ep.restore_orientation = True
    else:
        ep.restore_orientation = False
    try:
        return _orig_c2j(ep, o, points, grippers, counts)
    finally:
        ep.restore_orientation, ep.home_quat = old, old_home


def _qmul(a, b):
    """Multiply two quaternions (w, x, y, z)."""
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def _wrap180(deg):
    """Wrap an angle in degrees to [-180, 180)."""
    return (deg + 180.0) % 360.0 - 180.0


def _wrap90(deg):
    """Wrap an angle difference of two axes (mod 180 degrees) to [-90, 90)."""
    return (deg + 90.0) % 180.0 - 90.0


class AxisWorkspace(Workspace):
    """Entrance workspace W_k as a box in the hole-axis frame: narrow across the axis, low, and long along it.

    The box extends through the box to the far side, because the policy commands its push 4-7 cm past the
    box centre while the box itself stops the gripper (a wrong-side insertion would need the gripper to go
    around the box).

    Args:
        box_xy: Box centre (world xy, metres).
        u: Unit hole axis (xy), pointing out of the box on the demonstrated side.
        along: (min, max) extent along the axis from the box centre, metres.
        across: Half width across the axis, metres.
        z_max: Upper height limit, metres.
        z_margin: Scale of the chunk-test margin applied to the height limit.
    """

    def __init__(self, box_xy, u, along, across, z_max, z_margin=1.0):
        self.box_xy, self.u = np.asarray(box_xy[:2], dtype=float), np.asarray(u, dtype=float)
        self.z_margin = z_margin
        self.along, self.across = along, across
        mid = (along[0] + along[1]) / 2
        super().__init__(np.array([box_xy[0] + u[0] * mid, box_xy[1] + u[1] * mid, HOLE_Z]),
                         (along[1] - along[0]) / 2, z_max, guard=0.0)

    def contains(self, p, margin: float = 0.0):
        """Return whether `p` lies in the box, enlarged by `margin` (half of it across the axis)."""
        p = np.asarray(p, dtype=float)
        rel = p[..., :2] - self.box_xy
        a = rel[..., 0] * self.u[0] + rel[..., 1] * self.u[1]
        c = -rel[..., 0] * self.u[1] + rel[..., 1] * self.u[0]
        return (a >= self.along[0] - margin) & (a <= self.along[1] + margin) & \
               (np.abs(c) <= self.across + 0.5 * margin) & (p[..., 2] <= self.z_max + self.z_margin * margin)


class AxisStage(Stage):
    """Stage whose target tolerance is diagonal in the hole-axis frame (across, along, z) instead of world x, y, z.

    The chunk test uses this target term; corrections descend the world-frame term (field.py), which only
    changes their path.
    """
    axis_u: np.ndarray = None
    axis_sigma: tuple = (0.02, 0.15, 0.015)

    def target(self, p):
        """Quadratic target potential in the hole-axis frame."""
        d = np.asarray(p, dtype=float) - self.goal
        u = self.axis_u
        n = np.array([-u[1], u[0]])
        along = d[..., 0] * u[0] + d[..., 1] * u[1]
        across = d[..., 0] * n[0] + d[..., 1] * n[1]
        sa, sl, sz = self.axis_sigma
        return 0.5 * ((across / sa) ** 2 + (along / sl) ** 2 + (d[..., 2] / sz) ** 2)


# Importing this module installs the per-stage orientation term in the runtime.
runtime.cartesian_to_joint = _c2j


def region(regions, rid):
    """Return the entry of the region table with id `rid`."""
    return next(r for r in regions if r["id"] == rid)


class PegRecovery(PickRecovery):
    """Bounded pick recovery (`PickRecovery`) at the grasp pose of a lying peg end (its centre height)."""

    def plan(self, o, top):
        """Return the next recovery primitive at the peg grasp height, or None (see `PickRecovery.plan`)."""
        need = 2 if self.level == 0 else 1
        if self.rejects < need:
            return None
        self.rejects = 0
        self.level = min(self.level + 1, 2 if FIELD_CONTACT else 1)
        grasp = np.array([top[0], top[1], GRASP_Z])
        above = np.array([top[0], top[1], top[2] + APPROACH])
        pts = line(o.p.copy(), above) + line(above, grasp)
        if self.level == 1:
            return {"name": "re-handoff at the grasp pose", "points": pts + [grasp] * 4, "grippers": [1.0] * (len(pts) + 4)}
        lift = [grasp + [0, 0, 0.01 * k] for k in range(1, 11)]
        return {"name": "field closes the gripper and lifts", "points": pts + [grasp] * 8 + lift,
                "grippers": [1.0] * len(pts) + [-1.0] * (8 + len(lift))}


class InsertPegField:
    """Task field of InsertPeg.

    Args:
        compiled: The compiled decision (see the module docstring).
        regions: The region table of the reset frame.
        instruction: The task instruction.
        side_off: Distance of the insert goal from the box centre along world y, metres.
        goal_z: Height of the insert goal, metres.
        r_pick: Radius of the pick workspace, metres.
        keep_orientation: In the insert and align stages, corrections keep the orientation the policy has
            given the peg.
        wrong_end_open: Keep the gripper open when it closes low and nearer a non-target end than the
            grasp end.
        align: Enable the align stage near the entrance.
        box_axis: Measure the hole axis and the box centre from the box top face at the first query.
        yaw_term: Enable the yaw term that turns the carried peg onto the hole axis.
        insert_box_bump: Put a non-target bump on the box in the insert stage.
        reversed_gate: Close the entrance workspace while the insert end points away from the box.
        insert_empty: Use an empty W_k in the align stage; the field pushes the aligned peg into the hole.
        axis_ws: Use the entrance workspace in the hole-axis frame (AxisWorkspace) instead of a cylinder.
        tight_z: Use the lower entrance workspace top TIGHT_ZMAX.
        early_turn: Let the yaw term turn a reversed peg high on the demonstrated side in the insert stage.
    """

    def __init__(self, compiled: dict, regions: list, instruction: str, side_off: float = SIDE_OFF,
                 goal_z: float = GOAL_Z, r_pick: float = R_PICK, keep_orientation: bool = True,
                 wrong_end_open: bool = True, align: bool = True, box_axis: bool = True, yaw_term: bool = True,
                 insert_box_bump: bool = True, reversed_gate: bool = True, insert_empty: bool = False,
                 axis_ws: bool = True, tight_z: bool = False, early_turn: bool = True):
        self.instruction = instruction
        # The compiled decision gives the end centres as xy (region centres, or the demonstration's recorded grasp
        # point when the grasped peg is not in the region table); the peg top height is 0.022.
        self.G = np.array(list(compiled["grasp_xy"][:2]) + [PEG_TOP], dtype=float)
        self.I = np.array(list(compiled["insert_xy"][:2]) + [PEG_TOP], dtype=float)
        self.B = np.array(region(regions, compiled["box"])["centre"], dtype=float)
        self.others = [np.array(region(regions, i)["centre"], dtype=float) for i in compiled.get("other_peg_ends", [])]
        self.s = 1.0 if compiled["side"] == "left" else -1.0       # left = gripper at larger world y
        self.side_off, self.goal_z, self.r_pick = side_off, goal_z, r_pick
        self.keep_orientation, self.wrong_end_open, self.align = keep_orientation, wrong_end_open, align
        self.aligns = 0
        self.use_axis, self.yaw_term = box_axis, yaw_term
        self.axis = np.array([0.0, 1.0])       # hole axis (unit xy, +y component); measured at the first query
        self.axis_measured = False
        self.peg_offset = None                  # peg axis angle minus gripper yaw (deg, mod 180), set at the lift
        self.turns = []
        self.insert_box_bump, self.reversed_gate, self.insert_empty = insert_box_bump, reversed_gate, insert_empty
        self.misoriented = False
        self.axis_ws, self.tight_z, self.early_turn = axis_ws, tight_z, early_turn
        self.aligned_at = []                    # steps at which the peg was aligned at the entrance (ceiling)
        self.inserts_by = []                    # "field" for every empty-workspace push
        self.clear_pending = False
        self.reloc_tries = 0
        self.rec = PegRecovery()
        self.name = "pick"
        self._changed = False
        self.grasps, self.releases_by, self.wrong_end_opens = [], [], 0
        self.close_p = None
        self.hover = 0
        self.lost = 0
        self.lost_run = 0
        self.reloc = False
        self.regions = regions
        self.g_colour = region(regions, compiled["grasp_end"])["colour"] if compiled["grasp_end"] else None
        self.i_colour = region(regions, compiled["insert_end"])["colour"] if compiled["insert_end"] else None
        self._stage = self._build()

    # ---- field construction -------------------------------------------------
    def _end_bump(self, name, c, half):
        """Build the non-target bump of a peg end centred at xy `c`, with xy semi-axis `half`."""
        return Bump(name, np.array([c[0], c[1], 0.011]), np.array([half, half, 0.07]))

    def _build(self) -> Stage:
        _KEEP_ORIENTATION["on"] = self.keep_orientation and self.name in ("insert", "align")
        others = [self._end_bump(f"other_end{i}", c, 0.035) for i, c in enumerate(self.others)]
        if self.name == "pick":
            goal = self.G + [0, 0, APPROACH]
            box = Bump("box", np.array([self.B[0], self.B[1], 0.04]), np.array([0.065, 0.065, 0.09]))
            return Stage("pick", goal, [0.06] * 3, Workspace(goal, self.r_pick, 0.30, guard=0.5),
                         others + [self._end_bump("insert_end", self.I, 0.03), box],
                         prompt=self.instruction, gripper=1.0)
        if self.name == "align" and self.use_axis:
            u = self.s * self.axis
            goal = np.array([self.B[0] + u[0] * ALIGN_OFF, self.B[1] + u[1] * ALIGN_OFF, HOLE_Z])
            wc = np.array([self.B[0] + u[0] * WS_ALIGN_OFF, self.B[1] + u[1] * WS_ALIGN_OFF, HOLE_Z])
            # Close the entrance (radius ~0) while the peg points the wrong way, or when the field inserts (empty W_k).
            r = 1e-4 if (self.misoriented or self.insert_empty) else WS_ALIGN_R
            if self.axis_ws and r > 1e-3:
                ws = AxisWorkspace(self.B, u, WS_AXIS_ALONG, WS_AXIS_ACROSS, TIGHT_ZMAX if self.tight_z else WS_ALIGN_ZMAX,
                                   z_margin=0.25 if self.tight_z else 1.0)
            else:
                ws = Workspace(wc, r, WS_ALIGN_ZMAX)
            st = AxisStage("align", goal, [ALIGN_SIGMA[0], ALIGN_SIGMA[1], ALIGN_SIGMA[2]],
                           ws, [], prompt=self.instruction, gripper=-1.0)
            st.axis_u, st.axis_sigma = u, ALIGN_SIGMA
            return st
        if self.name == "align":
            # Near the entrance: the policy pushes the peg in only from a low pose on the hole axis (workspace);
            # outside it, chunks that pass the standoff or worsen the height / lateral alignment are corrected
            # toward the axis point ALIGN_OFF out at hole height.
            goal = np.array([self.B[0], self.B[1] + self.s * ALIGN_OFF, HOLE_Z])
            wc = np.array([self.B[0], self.B[1] + self.s * WS_ALIGN_OFF, HOLE_Z])
            return Stage("align", goal, list(ALIGN_SIGMA), Workspace(wc, WS_ALIGN_R, WS_ALIGN_ZMAX),
                         [], prompt=self.instruction, gripper=-1.0)
        # The policy carries, turns, lowers and inserts by itself anywhere on the demonstrated side; the field
        # keeps it off the other side (workspace boundary just past the box centre) and pulls it back from there.
        goal = np.array([self.B[0], self.B[1] + self.s * self.side_off, self.goal_z])
        wc = np.array([self.B[0], self.B[1] + self.s * (WS_HALF_R - WS_BOUNDARY), self.goal_z])
        # The box is a non-target bump outside the workspace (no guard, so it is ignored on the demonstrated
        # side); a low approach through the box from the other side is rejected and corrections detour over it.
        bumps = [Bump("box", np.array([self.B[0], self.B[1], 0.04]), np.array([0.06, 0.06, 0.06]))] \
            if self.insert_box_bump else []
        return Stage("insert", goal, [0.06] * 3, Workspace(wc, WS_HALF_R, 0.40),
                     bumps, prompt=self.instruction, gripper=-1.0)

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
                "recovery_level": self.rec.level, "wrong_end_opens": self.wrong_end_opens, "lost": self.lost,
                "aligns": self.aligns, "turns": self.turns, "box_axis": np.round(self.axis, 3).tolist(),
                "aligned_at": self.aligned_at, "inserts_by": self.inserts_by}

    def on_decision(self, dec: dict):
        """Count departures from W_k without a grasp (pick recovery ladder)."""
        if self.name == "pick":
            self.rec.note(dec)

    def _yaw_err(self, o):
        """Return the signed angle (degrees) from the insert end's current direction to the direction into the box.

        The peg lies along the hand x axis (yaw o.rpy[2]); at the lift the insert end was on the side
        `peg_sign` of it (from the reset end positions). The direction into the box is -side * hole axis.
        Returns None before a lift.
        """
        if self.peg_offset is None:
            return None
        u = -self.s * self.axis
        want = np.degrees(np.arctan2(u[1], u[0]))
        have = np.degrees(o.rpy[2]) + (0.0 if self.peg_sign > 0 else 180.0)
        return _wrap180(want - have)

    def _yaw_text(self, o):
        """Describe the insert-end direction error for the run log."""
        e = self._yaw_err(o)
        return "" if e is None else f", insert-end direction error {e:+.1f} deg (q7 {o.q[6]:+.2f})"

    def forced_plan(self, o):
        """Return the field primitive to execute now (rise clear after a lost peg, yaw turn, empty-W_k push,
        pick recovery), or None."""
        if self.name == "pick" and self.clear_pending:
            # The peg was lost: open and rise clear so that the camera sees the table, then re-localise.
            self.clear_pending = False
            top = np.array([o.p[0], o.p[1], max(LIFT_CLEAR_Z, o.p[2])])
            pts = line(o.p.copy(), top)
            return {"name": "open and rise clear after a lost peg", "points": pts + [top] * 3, "grippers": [1.0] * (len(pts) + 3)}
        rel = o.p[:2] - self.B[:2]
        along = float(rel @ (self.s * self.axis))
        if self.name in ("insert", "align") and self.yaw_term and len(self.turns) < TURNS_MAX:
            e = self._yaw_err(o)
            # A reversed peg high on the demonstrated side is turned in free space (insert stage).
            if self.early_turn and self.name == "insert" and e is not None and abs(e) > 90 and along > 0.05 and o.p[2] > 0.10:
                plan = self._turn(o, e)
                if plan:
                    return plan
        if self.name == "align" and self.insert_empty and FIELD_CONTACT and len(self.inserts_by) < 3:
            e = self._yaw_err(o)
            if e is not None and abs(e) <= YAW_TOL:
                u = self.s * self.axis
                start = np.array([self.B[0] + u[0] * ALIGN_OFF, self.B[1] + u[1] * ALIGN_OFF, HOLE_Z])
                end = np.array([self.B[0] + u[0] * PUSH_END, self.B[1] + u[1] * PUSH_END, HOLE_Z])
                lift = np.array([o.p[0], o.p[1], max(o.p[2], HOLE_Z)])
                pts = line(o.p.copy(), lift) + line(lift, start, 0.008) + [start] * 3 + line(start, end, PUSH_STEP) + [end] * 6
                self.inserts_by.append("field")
                return {"name": "push the peg into the hole (empty workspace)", "points": pts, "grippers": [-1.0] * len(pts)}
        if self.name == "align" and self.yaw_term and len(self.turns) < TURNS_MAX and "no-range" not in self.turns:
            e = self._yaw_err(o)
            ws = self._stage.workspace
            rel = o.p[:2] - self.B[:2]
            along = float(rel @ (self.s * self.axis))
            if e is not None and abs(e) > YAW_TOL and not ws.contains(o.p) and along > TURN_MIN_ALONG:
                return self._turn(o, e)
        if self.name != "pick":
            return None
        if self.hover > PICK_HOVER_MAX:
            self.hover = 0
            self.rec.rejects += 1
        return self.rec.plan(o, self.G)

    def _turn(self, o, e):
        """Turn the carried peg in place (yaw only) so that the insert end points into the box.

        The field moves an object the policy already holds. A turn of world yaw d changes the wrist joint by
        about -d, so the direction that keeps the joint in range is chosen, at most TURN_MAX per primitive.

        Args:
            o: The current observation.
            e: Insert-end direction error, degrees.

        Returns:
            The turn primitive, or None if neither direction fits the joint range.
        """
        cands = [e] + ([e - 360.0] if e > 0 else [e + 360.0])
        ok = [c for c in cands if abs(o.q[6] - np.radians(c)) < Q7_LIMIT]
        if not ok:
            if "no-range" not in self.turns:
                self.turns.append("no-range")
            return None
        d = float(np.clip(min(ok, key=abs), -TURN_MAX, TURN_MAX))
        self.turns.append(round(d, 1))
        _KEEP_ORIENTATION["turn"] = np.radians(d)
        n = int(np.ceil(abs(d) / np.degrees(runtime.ROT_STEP))) + 3
        return {"name": "turn the carried peg to the hole axis", "points": [o.p.copy()] * n, "grippers": [-1.0] * n}

    def before_query(self, o) -> list:
        """Run the image predicates before a policy query.

        At the first query: measure the hole axis and the box centre from the box top face. In the insert and
        align stages: the entrance gate (insert-end direction), the alignment record and the switch between
        insert and align. After a drop: find the peg again in the current RGB-D frame (a pair of adjacent
        regions with the two end colours, away from the other pegs' reset positions), nearest to where it
        was lost.

        Returns:
            Event strings for the run log.
        """
        ev = []
        if not self.axis_measured and self.use_axis:
            self.axis_measured = True
            try:
                from tools.insertpeg.box_axis import box_axis
                res = box_axis(o.depth, o.extrinsic, self.B)
            except Exception as exc:          # noqa: BLE001
                res, ev = None, [f"box axis failed: {exc!r}"]
            if res is not None:
                c, ax, ang, n = res
                self.B = np.array([c[0], c[1], self.B[2]])
                self.axis = np.asarray(ax, dtype=float)
                ev.append(f"box top face centre {np.round(c, 3).tolist()}, hole axis {ang:+.1f} deg from world y ({n} pts)")
                self._stage = self._build()
        if self.name in ("insert", "align") and self.align:
            u = self.s * self.axis
            rel = o.p[:2] - self.B[:2]
            dy, dx = float(rel @ u), float(rel @ np.array([-u[1], u[0]]))     # along the axis (out), across
            e = self._yaw_err(o)
            if self.reversed_gate and e is not None and (abs(e) > REVERSED_GATE) != self.misoriented:
                self.misoriented = abs(e) > REVERSED_GATE
                ev.append(f"entrance {'closed' if self.misoriented else 'open'}: insert-end direction error {e:+.1f} deg")
                self._stage = self._build()
            if self.name == "align" and e is not None and abs(e) < ALIGNED_YAW and abs(dx) < ALIGNED_ACROSS \
                    and abs(o.p[2] - HOLE_Z) < ALIGNED_DZ and dy < ALIGN_OFF + 0.02 and \
                    (not self.aligned_at or o.step - self.aligned_at[-1] > 100):
                self.aligned_at.append(int(o.step))
                ev.append(f"aligned at the entrance: along {dy:+.3f} across {dx:+.3f} z {o.p[2]:.3f} yaw error {e:+.1f}")
            if self.name == "insert" and 0.05 < dy < 0.30 and abs(dx) < 0.10 and o.p[2] < 0.11:
                self.name, self.aligns = "align", self.aligns + 1
                self._stage = self._build()
                return ev + [f"align: carried peg near the entrance side, along {dy:+.3f} across {dx:+.3f} z {o.p[2]:.3f}"
                             + self._yaw_text(o)]
            if self.name == "align" and not (0.03 < dy < 0.34 and abs(dx) < 0.12 and o.p[2] < 0.16):
                self.name = "insert"
                self._stage = self._build()
                return ev + [f"align left: along {dy:+.3f} across {dx:+.3f} z {o.p[2]:.3f}"]
            return ev
        if not self.reloc or self.name != "pick":
            return ev
        self.reloc_tries += 1
        if self.reloc_tries > RELOC_TRIES:
            self.reloc = False
        if self.g_colour is None or self.i_colour is None:
            self.reloc = False
            return ["re-localisation skipped: end colours unknown"]
        ref = getattr(self, "drop_p", self.G)
        regs = [r for r in detect_regions(o.rgb, o.depth, o.extrinsic) if r.kind == "raised" and 0.012 < r.top_z < 0.04
                and max(r.half_extent[:2]) < 0.035 and np.linalg.norm(np.array(r.centre[:2]) - ref[:2]) < RELOC_RADIUS]
        free = [r for r in regs if all(np.linalg.norm(np.array(r.centre[:2]) - c[:2]) > 0.025 for c in self.others)]
        pairs = [(g, i) for g in free if g.colour == self.g_colour for i in free if i.colour == self.i_colour
                 and 0.03 < np.linalg.norm(np.array(g.centre[:2]) - np.array(i.centre[:2])) < 0.08]
        if not pairs:
            # Otherwise take the nearest grasp-colour region with its nearest other-colour region within 9 cm.
            gs = sorted((g for g in free if g.colour == self.g_colour),
                        key=lambda g: np.linalg.norm(np.array(g.centre[:2]) - ref[:2]))
            for g in gs:
                ii = [i for i in free if i.colour == self.i_colour
                      and np.linalg.norm(np.array(g.centre[:2]) - np.array(i.centre[:2])) < 0.09]
                if ii:
                    pairs = [(g, min(ii, key=lambda i: np.linalg.norm(np.array(g.centre[:2]) - np.array(i.centre[:2]))))]
                    break
        if not pairs:
            return ev + [f"re-localisation: no {self.g_colour}/{self.i_colour} pair visible"]
        g, i = min(pairs, key=lambda gi: np.linalg.norm(np.array(gi[0].centre[:2]) - ref[:2]))
        self.G, self.I = np.array(g.centre, dtype=float), np.array(i.centre, dtype=float)
        self.reloc = False
        self._stage = self._build()
        return [f"peg re-localised: grasp end {np.round(self.G, 3).tolist()}, other end {np.round(self.I, 3).tolist()}"]

    def gripper(self, o, cmd: float) -> float:
        """Apply the gripper term: closed while carrying; open when closing low near a non-target end."""
        if self.name in ("insert", "align"):
            return -1.0                      # keep the carried peg
        if self.wrong_end_open and cmd < 0 and o.p[2] < 0.05:
            dg = np.linalg.norm(o.p[:2] - self.G[:2])
            bad = [np.linalg.norm(o.p[:2] - self.I[:2])] + [np.linalg.norm(o.p[:2] - c[:2]) for c in self.others]
            if min(bad) < dg:                # closing nearer a non-target end than the grasp end: keep open
                self.wrong_end_opens += 1
                return 1.0
        return cmd

    def update(self, o) -> list:
        """Evaluate the transition predicates E_k on measured feedback and update the stage ledger.

        pick -> insert: the gripper holds the peg above LIFT_Z after a closure low and near the grasp end.
        insert or align -> pick: the fingers stay shut on nothing for LOST_STEPS steps (the peg is lost).

        Returns:
            Event strings for the run log.
        """
        ev = []
        if self.name == "pick":
            ws = self._stage.workspace
            self.hover = self.hover + 1 if ws.contains(o.p) and o.cmd_gripper > 0 else 0
            if o.cmd_gripper < 0 and o.finger < 0.036 and self.close_p is None:
                self.close_p = o.p.copy()
            if o.cmd_gripper > 0:
                self.close_p = None
            if o.cmd_gripper < 0 and HOLD_MIN < o.finger < HOLD_MAX and o.p[2] > LIFT_Z and self.close_p is not None \
                    and self.close_p[2] < CLOSE_Z_MAX and np.linalg.norm(self.close_p[:2] - self.G[:2]) < CLOSE_XY_MAX:
                dg = float(np.linalg.norm(self.close_p[:2] - self.G[:2]))
                di = float(np.linalg.norm(self.close_p[:2] - self.I[:2]))
                self.grasps.append(self.rec.who)
                peg_ang = np.degrees(np.arctan2(self.G[1] - self.I[1], self.G[0] - self.I[0]))
                # The fingers close across the peg and square it up, so its long axis runs along the hand x axis
                # (offset 0 mod 180, as in the demonstration's grasp pose). The raw reset-frame difference is logged
                # only: a peg lying at up to 45 deg is turned by the closing fingers.
                raw_offset = _wrap90(peg_ang - np.degrees(o.rpy[2]))
                self.peg_offset = 0.0
                hx = np.array([np.cos(o.rpy[2]), np.sin(o.rpy[2])])
                self.peg_sign = 1.0 if float((self.I[:2] - self.G[:2]) @ hx) > 0 else -1.0
                ev.append(f"peg axis at reset {peg_ang:+.1f} deg, gripper yaw {np.degrees(o.rpy[2]):+.1f} deg (raw difference "
                          f"{raw_offset:+.1f}); insert end on the {'+' if self.peg_sign > 0 else '-'}x side of the hand")
                ev.append(f"lifted by {self.rec.who}: closed at {np.round(self.close_p, 3).tolist()}, "
                          f"{dg:.3f} m from the grasp end, {di:.3f} m from the other end; finger {o.finger:.4f}")
                self.name, self._changed = "insert", True
                self._stage = self._build()
        else:
            self.lost_run = self.lost_run + 1 if o.finger < LOST_MAX else 0
            if self.lost_run >= LOST_STEPS:
                # Closed on nothing: the peg fell. Return to pick and re-localise the peg before the next query.
                self.lost += 1
                ev.append(f"peg lost: finger {o.finger:.4f} at {np.round(o.p, 3).tolist()}; back to pick")
                self.drop_p = o.p.copy()
                self.name, self._changed, self.reloc, self.lost_run, self.reloc_tries = "pick", True, True, 0, 0
                self.clear_pending, self.misoriented = True, False
                self.rec.reset()
                self.close_p = None
                self._stage = self._build()
                return ev
            dy = float(o.p[1] - self.B[1])
            if abs(dy) < 0.09 and o.p[2] < 0.07 and not getattr(self, "_near", False):
                self._near = True
                ev.append(f"at hole height near the box: dy {dy:+.3f} (side sign {self.s:+.0f}) z {o.p[2]:.3f}")
        return ev
