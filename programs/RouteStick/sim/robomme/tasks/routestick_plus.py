"""Task field for RoboMME-Plus RouteStick: reproduce the drawn route of the conditioning video with the stick.

The route (start target and hops A -> B with a side) comes from the conditioning video (tools/routestick/plus_scene.py
video_route, fallback: model reading); the targets and boards are measured in the execution scene at reset (the Plus
layout is scaled, rotated and shifted against the video; boards keep their colours, so video slot k is execution slot
k). The stick tip is measured at reset (Plus sticks differ in length: the native TCP `eef_state` is 0.15 m below the
hand, the real tip may be several centimetres higher).

All motion is made by the field with an empty policy workspace (the degenerate case: a stroke on a table is not a
grasp). Every chunk is a channel stage on field.correction_path: the goal is the carrot point a few steps ahead on the
planned stroke, the workspace is empty, so the descent walks the tip along the stroke from the MEASURED pose. The
stroke itself is planned from measurements:

  approach  from home over the boards (tip `transit` above the highest board top) to the start target, hand turned
            to the yaw the first arc starts with (short stick), then straight down to the drawing height
  arc       hop A -> B: half an ellipse around the board between them, semi-axes |AB|/2 and LAT, on the demonstrated
            side ("clockwise" = arc left of travel), tip at `tip_z`, as the expert (Plus fails a trace that bulges too
            far from the line between its targets). Short stick (hand body below the board tops, hand bottom = TCP +
            HAND_DROP): the hand's long axis tangent to the arc, as the expert (tangent_yaws: the sense that keeps
            joint 7 in range), and at B the TCP sits CAM_SHIFT off the target centre away from the wrist camera
  unwind    short stick, when the next arc needs the hand turned by more than ROT_FREE: lift until the hand clears the
            board tops, turn, come down (the expert does the same between hops)
  dwell     at each target until its red highlight shows on the target disk (front + wrist RGB-D, red pixels on the
            disk, above the reset baseline), then `after_lit` steps; at most `dwell_max` steps (no highlight seen:
            `dwell_blind` steps, the easy expert's 20)
  watch     stay at least `watch` steps after an arrival before leaving around the board next to it: Plus boards may
            move away on an arrival and come back; a moved board is waited for at the target

Premises checked every step (no model calls): the hop's board is where it was at reset (front + wrist depth, colour,
robot body masked out); a board that moves during an arc sends the tip back along the arc to A to wait; the tip follows
the stroke (the carrot waits while the tip lags by more than LAG_TOL; a stroke ends at a target only with the
tip within ARRIVE_TOL of it); the step budget (waits and watches shrink, then
strokes speed up, when the remaining steps are short).
"""
from __future__ import annotations

import math

import numpy as np

from field import Stage, Workspace, correction_path

HAND_DROP = 0.084         # m: hand body bottom above the native TCP (hand mesh z 0.066 in the hand frame, TCP at 0.15)
HAND_BOX = np.array([[-0.032, -0.104, -0.026], [0.032, 0.1004, 0.066]])   # hand body in the hand frame
TCP_H = 0.15              # native TCP on the hand z axis
J7_HOME, J7_LIM = 0.785, 2.80
BOARD_TOP_DEFAULT = 0.1305
CH = 4                    # points per field chunk
SETTLE = 5                # stroke points repeated at the end of an arc
LAG_TOL = 0.03            # m: tip behind the last issued stroke point
LAG_MAX = 6               # chunks the carrot waits for a lagging tip
ARRIVE_TOL = 0.02         # m: tip to target at the end of a stroke
ARM_R = 0.08             # m: radius of the arm-link capsules masked out of the board observations
CAM_SHIFT = 0.013         # m: TCP off the target centre, away from the wrist camera (short stick)


def _quat_from_R(R):
    R = np.asarray(R, dtype=float)
    t = np.trace(R)
    if t > 0:
        s = 2.0 * math.sqrt(t + 1.0)
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R)))
        if i == 0:
            s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
            q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
        elif i == 1:
            s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
            q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
        else:
            s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
            q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.asarray(q, dtype=float)
    return q / np.linalg.norm(q)


def _R_from_quat(q):
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _line(a, b, step):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    n = max(1, int(math.ceil(np.linalg.norm(b - a) / max(step, 1e-4))))
    return [a + (b - a) * (i / n) for i in range(1, n + 1)]


def arc_xy(A, B, side, lat, step):
    """Half ellipse from A to B around the midpoint, bulging `lat` to the left of travel (side +1) or right (-1).

    Returns (points (N, 2), tangent yaw (N,), unwrapped)."""
    A, B = np.asarray(A, dtype=float), np.asarray(B, dtype=float)
    l = B - A
    h = np.linalg.norm(l) / 2
    lu = l / max(2 * h, 1e-9)
    nl = np.array([-lu[1], lu[0]]) * side
    M = (A + B) / 2
    length = math.pi * math.sqrt((h * h + lat * lat) / 2)
    n = max(8, int(math.ceil(length / step)))
    t = np.linspace(0.0, 1.0, n + 1)[1:]
    P = M[None] - np.cos(math.pi * t)[:, None] * h * lu[None] + np.sin(math.pi * t)[:, None] * lat * nl[None]
    D = (np.sin(math.pi * t)[:, None] * h * lu[None] + np.cos(math.pi * t)[:, None] * lat * nl[None])
    yaw = np.unwrap(np.arctan2(D[:, 1], D[:, 0]))
    return P, yaw


def tangent_yaws(ya, yaw0, j7_0, turn_free=0.0):
    """Hand-y yaw along an arc: tangent to it, as the Plus expert (hand-y minus radial ~ +-75..89 deg; the hand turns
    by the arc's half turn, joint 7 changes ~2.2-2.7 rad per hop).

    The tangent sense (ya + k pi) is chosen so that joint 7 (j7 = j7_0 - (yaw - yaw0)) stays in range over the
    whole arc, with the smallest turn at the start.

    Args:
        ya: (N,) unwrapped tangent yaw of the arc. yaw0, j7_0: hand-y yaw (continuous) and joint 7 now.
        turn_free: start turns up to this are spread over the first points (no unwind needed).

    Returns (yaws (N,), start turn (rad), feasible)."""
    ya = np.asarray(ya, dtype=float)
    best = None
    for k in range(-6, 7):
        seq = ya + k * math.pi
        j7 = j7_0 - (seq - yaw0)
        viol = float(max(0.0, np.max(np.abs(j7)) - J7_LIM))
        turn = float(seq[0] - yaw0)
        key = (viol > 0, viol, abs(turn))
        if best is None or key < best[0]:
            best = (key, seq, turn, viol == 0)
    _, seq, turn, ok = best
    return seq, turn, ok


class RouteStickPlusField:
    """The Plus RouteStick field (see the module docstring).

    Args:
        plan: dict with targets (5 x 2), boards (4 dicts: xy, top, rgb, half_u, half_n), u, n, start (target index),
            hops [{a, b, dir}], tip_offset (m, real tip above the native TCP), board_ref (per board: reference
            centroid or None).
        instruction: The task instruction.
        kin: Calibrated kinematics of the episode (fk_pose, _rot).
        home_quat: Hand orientation at home (wxyz).
        step_limit: The episode's control step limit (None: unknown).
        tracker: Optional board / highlight observer (`BoardWatch`); None disables the premise checks that need images.
    """

    ROBOT = "stick"

    def __init__(self, plan: dict, instruction: str, kin, home_quat, step_limit=None, tracker=None, log=None,
                 trace=None, tip_z=0.065, lat=0.095, speed=0.0048, speed_free=0.0055, transit=0.035, transit_step=0.012,
                 dwell_max=34, dwell_blind=22, after_lit=2, watch=12, wait_max=180, rot_step=0.09, rot_free=0.22,
                 lift_step=0.008, hand_margin=0.008, yaw_mode="auto", disp_tol=0.012, budget_margin=40):
        self.log = log or (lambda m: None)
        self._trace = trace
        self.instruction = instruction
        self.kin, self.home_quat = kin, np.asarray(home_quat, dtype=float)
        self.R_home = _R_from_quat(self.home_quat)
        self.yaw_home = math.atan2(self.R_home[1, 1], self.R_home[0, 1])     # world yaw of the hand y axis at home
        self.x_off = math.atan2(self.R_home[1, 0], self.R_home[0, 0]) - self.yaw_home   # hand x yaw - hand y yaw
        self.step_limit = step_limit
        self.tracker = tracker
        self.T = np.asarray(plan["targets"], dtype=float)[:, :2]
        self.u = np.asarray(plan.get("u", [0.0, 1.0]), dtype=float)
        self.boards = plan.get("boards") or []
        tops = [float(b.get("top", BOARD_TOP_DEFAULT)) for b in self.boards if b.get("top") is not None]
        self.top = max(tops) if tops else BOARD_TOP_DEFAULT
        self.off = float(plan.get("tip_offset") or 0.0)
        if self.off < 0.015:            # the standard stick (tip = TCP); the depth reading has a few mm of bias
            self.off = 0.0
        self.start = int(plan["start"])
        self.hops = [dict(h) for h in plan["hops"]]
        self.tip_z = tip_z
        self.z_draw = tip_z - self.off                       # TCP height while drawing
        self.lat, self.speed, self.speed_free = lat, speed, speed_free
        self.transit, self.transit_step = transit, transit_step
        self.dwell_max, self.dwell_blind, self.after_lit = dwell_max, dwell_blind, after_lit
        self.watch, self.wait_max = watch, wait_max
        self.rot_step, self.rot_free, self.lift_step = rot_step, rot_free, lift_step
        self.disp_tol = disp_tol
        self.budget_margin = budget_margin
        clear = self.z_draw + HAND_DROP > self.top + hand_margin
        self.yaw = (not clear) if yaw_mode == "auto" else bool(yaw_mode)
        self.z_lift = max(self.z_draw, self.top + hand_margin - HAND_DROP)      # hand clears the boards
        self.z_transit = self.top + transit - self.off                          # the tip clears the boards
        # state
        self.k = 0                    # next hop
        self.phase = "approach"
        self._approach_planned = False
        self.path, self.pi = [], 0    # [(p3, quat or None)], pointer
        self.phase_step = 0
        self.arrive_step = None
        self.lit_step = None
        self.lit_at_arrival = False
        self.reaches, self.waits, self.unwinds, self.retreats, self.replans = [], [], [], [], 0
        self.budget_events = []
        self.wait_start = None
        self.cur_target = self.start
        self._changed = False
        self.last_o = None
        self.notes = []
        self.yaw_plans = []
        self._hold_yaw = None
        self._shift = None
        self._lag_n = 0
        self.lags, self.closes = [], []
        self._closing = False
        self.counts = {"chunks": 0}
        self.log(f"field: start T{self.start}, {len(self.hops)} hops "
                 f"{[(h['a'], h['b'], h['dir'][:3]) for h in self.hops]}; tip offset {self.off:.3f}, TCP draw z "
                 f"{self.z_draw:.3f}, board top {self.top:.3f}, yaw control {self.yaw}, lift z {self.z_lift:.3f}")

    # ------------------------------------------------------------------ geometry helpers
    def _quat(self, yaw):
        """Hand orientation with the hand y axis at world yaw `yaw` (the home tool axis kept)."""
        return _quat_from_R(_Rz(yaw - self.yaw_home) @ self.R_home)

    def _yaw_now(self, q):
        """Continuous hand-y yaw from the joints: the FK yaw unwrapped next to the joint-7 estimate."""
        _, quat = self.kin.fk_pose(q)
        R = self.kin._rot(quat)
        y = math.atan2(R[1, 1], R[0, 1])
        est = self.yaw_home - (float(q[6]) - J7_HOME) + float(q[0])
        return y + 2 * math.pi * round((est - y) / (2 * math.pi))

    def _p3(self, xy, z):
        return np.array([xy[0], xy[1], z], dtype=float)

    def _hop_side(self, h):
        return 1.0 if str(h["dir"]).startswith("clock") else -1.0

    # ------------------------------------------------------------------ plans
    def _set_path(self, pts, quats, phase, o):
        self.path = [(np.asarray(p, dtype=float), None if q is None else np.asarray(q, dtype=float))
                     for p, q in zip(pts, quats)]
        self.pi = 0
        self._enter(phase, o)

    def _enter(self, phase, o):
        if phase != self.phase:
            self._changed = True
        self.phase = phase
        self.phase_step = o.step if o is not None else 0

    def _tp(self, j):
        """Where the TCP goes for target j: the target, or (short stick, the target the last arc ended at) the target
        shifted CAM_SHIFT away from the wrist camera side, so the camera and the hand both clear the two boards."""
        t = self.T[int(j)]
        sh = getattr(self, "_shift", None)
        if sh is not None and sh[0] == int(j):
            return t + sh[1]
        return t

    def _cam_shift(self, yaw):
        """Shift of the TCP at a target for a hand-y yaw (the camera sticks out on the hand's +x side)."""
        sx = math.cos(yaw + self.x_off - math.atan2(self.u[1], self.u[0]))
        return -CAM_SHIFT * (1.0 if sx >= 0 else -1.0) * self.u * min(1.0, abs(sx) / 0.5)

    def _plan_approach(self, o):
        """Home -> over the start target (hand turned for the first arc) -> down to the drawing height."""
        p = np.asarray(o.p, dtype=float)
        S = self.T[self.start]
        yaw_now = self._yaw_now(o.q)
        yaw_goal = yaw_now
        if self.yaw and self.hops:
            _, ya = self._hop_arc(self.hops[0])
            seq, turn, ok = tangent_yaws(ya, yaw_now, float(o.q[6]))
            yaw_goal = float(seq[0])
            self.yaw_plans.append({"step": int(o.step), "hop": 0, "turn_deg": round(math.degrees(turn), 1), "ok": ok})
        top = self._p3(S, max(self.z_transit, self.z_lift) + 0.04)
        over = self._p3(S, max(self.z_transit, self.z_lift))
        pts = _line(p, top, self.transit_step) + _line(top, over, self.transit_step)
        n1 = max(len(pts), int(math.ceil(abs(yaw_goal - yaw_now) / self.rot_step)))
        while len(pts) < n1:
            pts.append(over.copy())
        yaws = list(np.linspace(yaw_now, yaw_goal, n1 + 1)[1:])
        down = _line(over, self._p3(S, self.z_draw), 0.006)
        pts += down
        yaws += [yaw_goal] * len(down)
        quats = [self._quat(y) for y in yaws] if self.yaw else [None] * len(pts)
        self._set_path(pts, quats, "approach", o)

    def _hop_arc(self, h, step=None):
        """Half-ellipse arc of hop h around the board between A and B (the expert's stroke), then SETTLE points at B
        (the controller lags the stroke by ~1-2 cm)."""
        A, B = self._tp(h["a"]), self.T[h["b"]]
        P, ya = arc_xy(A, B, self._hop_side(h), self.lat, step or self.speed)
        P = np.vstack([P, np.repeat(P[-1:], SETTLE, axis=0)])
        ya = np.concatenate([ya, np.repeat(ya[-1:], SETTLE)])
        return P, ya

    def _plan_hop(self, o, allow_unwind=True):
        """Arc of hop k. Standard stick: no hand turn. Short stick (hand below the board tops): the hand's long axis
        tangent to the arc (tangent_yaws); when the arc's sense needs the hand turned by more than rot_free first
        (joint 7 would leave its range), an unwind (lift over the boards, turn, down) comes first, as the expert
        does between hops."""
        h = self.hops[self.k]
        P, ya = self._hop_arc(h, self._speed())
        if not self.yaw:
            self._set_path([self._p3(x, self.z_draw) for x in P], [None] * len(P), "arc", o)
            return
        yaw_now = self._yaw_now(o.q)
        y0 = self._hold_yaw if self._hold_yaw is not None and abs(self._hold_yaw - yaw_now) < 0.35 else yaw_now
        j7 = float(o.q[6]) - (y0 - yaw_now)
        seq, turn, ok = tangent_yaws(ya, y0, j7)
        rec = {"step": int(o.step), "hop": self.k, "turn_deg": round(math.degrees(turn), 1), "ok": ok}
        self.yaw_plans.append(rec)
        if allow_unwind and abs(turn) > self.rot_free:
            rec["unwind"] = True
            self._plan_unwind(o, yaw_now, float(seq[0]))
            return
        seq = seq.copy()
        m = min(len(seq), 10)
        seq[:m] += (y0 - seq[0]) * (1 - np.arange(1, m + 1) / m)
        # the last points ease the TCP off the camera side of B
        b = int(h["b"])
        sh = self._cam_shift(float(seq[-1]))
        P = P.copy()
        m = min(len(P), SETTLE + 12)
        ramp = np.clip(np.arange(m) / max(1, m - SETTLE - 1), 0, 1)
        P[-m:] += ramp[:, None] * sh
        self._shift_next = (b, sh)
        self._set_path([self._p3(x, self.z_draw) for x in P], [self._quat(y) for y in seq], "arc", o)

    def _plan_unwind(self, o, yaw_now, yaw_goal):
        """Lift until the hand clears the board tops, turn, come back down (at the current target)."""
        A = self._tp(self.cur_target)
        p = np.asarray(o.p, dtype=float)
        up = self._p3(A, self.z_lift)
        down = self._p3(A, self.z_draw)
        pts, yaws = [], []
        for q in _line(p, up, self.lift_step):
            pts.append(q)
            yaws.append(yaw_now)
        n = max(1, int(math.ceil(abs(yaw_goal - yaw_now) / self.rot_step)))
        for i in range(1, n + 1):
            pts.append(up.copy())
            yaws.append(yaw_now + (yaw_goal - yaw_now) * i / n)
        for q in _line(up, down, self.lift_step):
            pts.append(q)
            yaws.append(yaw_goal)
        self.unwinds.append({"step": int(o.step), "target": int(self.cur_target),
                             "turn_deg": round(math.degrees(yaw_goal - yaw_now), 1)})
        self._hold_yaw = yaw_goal
        self._set_path(pts, [self._quat(y) for y in yaws], "unwind", o)

    def _plan_hold(self, o, phase, xy=None, z=None, quat=None):
        """Hold at the current target (drawing height). The hand keeps the orientation the last stroke ended with
        (perpendicular to the row at a target), not the lagging measured one."""
        xy = self._tp(self.cur_target) if xy is None else xy
        z = self.z_draw if z is None else z
        last_q = None
        if self.path:
            qs = [q for _, q in self.path if q is not None]
            last_q = qs[-1] if qs else None
        self.path, self.pi = [], 0
        self.hold_p = self._p3(xy, z)
        self.hold_q = None
        if self.yaw:
            if quat is not None:
                self.hold_q = quat
            elif last_q is not None:
                self.hold_q = last_q
            elif getattr(self, "_last_hold_q", None) is not None:
                self.hold_q = self._last_hold_q
            else:
                self.hold_q = self._quat(self._yaw_now(o.q))
            self._last_hold_q = self.hold_q
            R = _R_from_quat(self.hold_q)
            y = math.atan2(R[1, 1], R[0, 1])
            yn = self._yaw_now(o.q)
            self._hold_yaw = y + 2 * math.pi * round((yn - y) / (2 * math.pi))
        self._enter(phase, o)

    def _plan_retreat(self, o):
        """Back along the current arc to its start target (a board moved into the hop)."""
        back = [p for p, _ in self.path[:self.pi]][::-1]
        quats = [q for _, q in self.path[:self.pi]][::-1]
        A3 = self._p3(self._tp(self.cur_target), self.z_draw)
        back = back + [A3]
        quats = quats + [quats[-1] if quats else None]
        self.retreats.append({"step": o.step, "hop": self.k, "at": int(self.pi)})
        self._set_path(back, quats, "retreat", o)

    # ------------------------------------------------------------------ budget
    def _remaining(self, o):
        if not self.step_limit:
            return 10 ** 6
        return int(self.step_limit) - int(o.step)

    def _need(self):
        """Steps still needed at the nominal speeds: arcs, unwinds (short stick: about every other hop), dwells."""
        n = len(self.hops) - self.k
        arc = math.pi * math.sqrt(((0.075) ** 2 + self.lat ** 2) / 2) / self._speed()
        unwind = (2 * (self.z_lift - self.z_draw) / self.lift_step + math.pi / 2 / self.rot_step) if self.yaw else 0
        return int(n * (arc + SETTLE + 14 + 0.6 * unwind))

    def _speed(self):
        s = self.speed if self.yaw else self.speed_free
        return s * getattr(self, "_speed_scale", 1.0)

    def _budget(self, o):
        rem, need = self._remaining(o), self._need()
        short = rem < need + self.budget_margin
        if short and getattr(self, "_speed_scale", 1.0) < 1.5:
            self._speed_scale = 1.5
            self.budget_events.append({"step": o.step, "remaining": rem, "need": need, "action": "speed x1.5, no watch"})
            self.log(f"  budget: {rem} steps left, ~{need} needed: faster strokes, no watch")
        return short

    # ------------------------------------------------------------------ runtime interface
    def stage(self) -> Stage:
        p = self.last_o.p if self.last_o is not None else np.array([0.0, 0.0, 0.3])
        return Stage(f"rs:{self.phase}:hop{self.k}", np.asarray(p, dtype=float), [0.06] * 3,
                     Workspace(np.asarray(p, dtype=float), 0.0, 0.0), [], prompt=self.instruction, gripper=-1.0)

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def gripper(self, o, cmd):
        return -1.0

    def forced_plan(self, o):
        self.last_o = o
        if self.phase == "approach" and not self._approach_planned:
            self._approach_planned = True
            self._plan_approach(o)
        if self.phase == "done":
            return self._chunk_hold(o, CH)
        if self.phase in ("dwell", "watch", "wait"):
            return self._chunk_hold(o, 2)
        if not self.path or self.pi >= len(self.path):
            self._path_end(o)
            if self.phase in ("dwell", "watch", "wait", "done"):
                return self._chunk_hold(o, 2)
            if not self.path:
                return self._chunk_hold(o, 2)
        return self._chunk_path(o)

    def _chunk_hold(self, o, n):
        p = getattr(self, "hold_p", None)
        if p is None:
            p = np.asarray(o.p, dtype=float)
        q = getattr(self, "hold_q", None)
        out = {"name": f"field holds ({self.phase})", "points": [p.copy() for _ in range(n)], "grippers": [-1.0] * n}
        if q is not None:
            out["quats"] = [q] * n
        return out

    def _chunk_path(self, o):
        """Channel stage toward the carrot CH points ahead on the stroke (field.correction_path, empty workspace)."""
        j = min(self.pi + CH, len(self.path))
        seg = self.path[self.pi:j]
        carrot = seg[-1][0]
        dists = [np.linalg.norm(b[0] - a[0]) for a, b in zip([(np.asarray(o.p, float), None)] + seg[:-1], seg)]
        step = max(max(dists) if dists else 0.0, 1e-4) * 1.05
        st = Stage(f"rs:{self.phase}:hop{self.k}", carrot, [0.06] * 3, Workspace(carrot, 0.0, 0.0), [], gripper=-1.0,
                   floor_z=-0.2)
        pts, _ = correction_path(st, np.asarray(o.p, dtype=float), len(seg), max_step=step * 1.25,
                                 budget=step * 1.25 * len(seg) + 0.005)
        pts = np.asarray(pts, dtype=float)
        # progress gate: when the tip lags the last issued point (an arm blocked by a board, IK at a limit), the
        # carrot is not moved on; after LAG_MAX chunks it moves on anyway
        if self.pi > 0:
            lag = float(np.linalg.norm(np.asarray(o.p, dtype=float) - self.path[self.pi - 1][0]))
            if lag > LAG_TOL and self._lag_n < LAG_MAX:
                self._lag_n += 1
                if self._lag_n == 1:
                    self.lags.append({"step": int(o.step), "phase": self.phase, "pi": int(self.pi), "lag": round(lag, 3)})
                carrot = self.path[self.pi - 1][0]
                seg = [self.path[self.pi - 1]] * CH
                st = Stage(f"rs:{self.phase}:hop{self.k}", carrot, [0.06] * 3, Workspace(carrot, 0.0, 0.0), [],
                           gripper=-1.0, floor_z=-0.2)
                pts, _ = correction_path(st, np.asarray(o.p, dtype=float), CH, max_step=0.008, budget=0.04)
                pts = np.asarray(pts, dtype=float)
                j = self.pi
            else:
                if self._lag_n >= LAG_MAX:
                    self.lags[-1]["gave_up"] = int(o.step)
                self._lag_n = 0
        self.pi = j
        self.counts["chunks"] += 1
        out = {"name": f"field stroke ({self.phase})", "points": list(pts), "grippers": [-1.0] * len(pts)}
        if self.yaw:
            last = None
            qs = []
            for _, q in seg:
                last = q if q is not None else last
                qs.append(last if last is not None else self._quat(self._yaw_now(o.q)))
            out["quats"] = qs
        return out

    def _path_end(self, o):
        """The current stroke is done: next phase. A stroke ends at a target only with the tip on it: otherwise a
        short straight stroke to the target first (once)."""
        ph = self.phase
        if ph in ("approach", "arc") and not self._closing:
            dest = self.start if ph == "approach" else int(self.hops[self.k]["b"])
            gxy = self._tp(dest) if ph == "approach" else self.T[dest]
            sn = getattr(self, "_shift_next", None)
            if ph == "arc" and self.yaw and sn is not None and sn[0] == dest:
                gxy = self.T[dest] + sn[1]
            goal = self._p3(gxy, self.z_draw)
            miss = float(np.linalg.norm(np.asarray(o.p, dtype=float)[:2] - goal[:2]))
            if miss > ARRIVE_TOL:
                self._closing = True
                q = self.path[-1][1] if self.path else None
                pts = _line(np.asarray(o.p, dtype=float), goal, 0.004) + [goal] * SETTLE
                self.path = [(np.asarray(x, dtype=float), q) for x in pts]
                self.pi = 0
                self.closes.append({"step": int(o.step), "target": dest, "miss": round(miss, 3)})
                return
        self._closing = False
        if ph == "approach":
            self.cur_target = self.start
            self._arrive(o)
        elif ph == "arc":
            self.cur_target = int(self.hops[self.k]["b"])
            self._shift = getattr(self, "_shift_next", None)
            self._arrive(o)
        elif ph == "unwind":
            self._plan_hop(o, allow_unwind=False)
        elif ph == "retreat":
            self.wait_start = o.step
            self._plan_hold(o, "wait")
        else:
            self._plan_hold(o, "dwell")

    def _arrive(self, o):
        self.arrive_step = o.step
        self.lit_step = None
        self.lit_at_arrival = bool(getattr(self, "pre_lit", False))
        self.pre_lit = False
        self._plan_hold(o, "dwell")

    # ------------------------------------------------------------------ per-step premises
    def update(self, o) -> list:
        ev = []
        self.last_o = o
        tip = np.asarray(o.p, dtype=float) + np.array([0, 0, self.off])
        tr = {"s": int(o.step), "ph": self.phase, "k": self.k, "tip": np.round(tip, 4).tolist(),
              "j7": round(float(o.q[6]), 3)}
        if self.yaw:
            try:
                tr["yaw"] = round(math.degrees(self._yaw_now(o.q)), 1)
                if self.path and 0 < self.pi <= len(self.path) and self.path[self.pi - 1][1] is not None:
                    R = _R_from_quat(self.path[self.pi - 1][1])
                    tr["yaw_plan"] = round(math.degrees(math.atan2(R[1, 1], R[0, 1])), 1)
                    tr["p_plan"] = np.round(self.path[self.pi - 1][0], 3).tolist()
            except Exception:
                pass
        hop_board = None
        if self.k < len(self.hops):
            hop_board = min(self.hops[self.k]["a"], self.hops[self.k]["b"])
        disp = None
        if self.tracker is not None and hop_board is not None and self.phase in ("arc", "watch", "wait", "dwell", "unwind") and \
                getattr(self, "_no_move_k", None) != self.k:
            disp = self.tracker.board_disp(o, hop_board)
            tr["bd"] = None if disp is None else round(float(disp), 4)
        if self.phase in ("arc", "approach") and self.tracker is not None:
            dest = self.start if self.phase == "approach" else int(self.hops[self.k]["b"])
            d = float(np.linalg.norm(tip[:2] - self.T[dest]))
            if d < 0.05 and (0.034 < d or (self.phase == "approach" and tip[2] > 0.12)):
                self.pre_lit = bool(self.tracker.lit(o, self.T[dest], dest))
        if self.phase == "dwell":
            lit = self.tracker is not None and self.tracker.lit(o, self.T[self.cur_target], self.cur_target)
            stay = o.step - self.arrive_step
            if lit and self.lit_step is None and (not self.lit_at_arrival or stay >= self.dwell_blind):
                self.lit_step = o.step
                ev.append(f"T{self.cur_target} highlighted after {stay} steps")
            done = (self.lit_step is not None and o.step - self.lit_step >= self.after_lit) or stay >= self.dwell_max or \
                   (self.tracker is None and stay >= self.dwell_blind) or \
                   (self.lit_at_arrival and self.lit_step is None and stay >= self.dwell_blind)
            if done:
                self.reaches.append({"target": int(self.cur_target), "step": int(o.step), "stay": int(stay),
                                     "lit": self.lit_step is not None})
                if self.lit_step is None:
                    ev.append(f"T{self.cur_target}: no highlight seen in {stay} steps; continuing")
                if len(self.reaches) > 1:
                    self.k += 1
                if self.k >= len(self.hops):
                    self._plan_hold(o, "done")
                    ev.append("route done")
                else:
                    self._plan_hold(o, "watch")
        elif self.phase == "watch":
            short = self._budget(o)
            moved = disp is not None and disp > self.disp_tol
            if moved:
                self.wait_start = o.step
                self._plan_hold(o, "wait")
                ev.append(f"board {hop_board} moved ({disp:.3f} m): waiting at T{self.cur_target}")
            elif short or o.step - self.arrive_step >= self.watch:
                self._plan_hop(o)
        elif self.phase == "wait":
            back = disp is not None and disp < self.disp_tol * 0.6
            self._back_n = getattr(self, "_back_n", 0) + 1 if back else 0
            waited = o.step - self.wait_start
            lim = min(self.wait_max, max(0, self._remaining(o) - self._need() - self.budget_margin))
            if self._back_n >= 4 or waited >= lim or (disp is None and waited >= 30):
                self.waits.append({"step": int(self.wait_start), "steps": int(waited), "board": hop_board,
                                   "why": "back" if self._back_n >= 4 else ("budget/limit" if waited >= lim else "unseen")})
                ev.append(f"wait over after {waited} steps ({self.waits[-1]['why']})")
                if self._back_n < 4:
                    self._no_move_k = self.k      # the board reading is not trusted for the rest of this hop
                self._back_n = 0
                self._plan_hop(o)
        elif self.phase == "arc":
            moved = disp is not None and disp > self.disp_tol
            self._mv_n = getattr(self, "_mv_n", 0) + 1 if moved else 0
            frac = self.pi / max(1, len(self.path))
            if self._mv_n >= 3 and frac < 0.75:
                ev.append(f"board {hop_board} moved ({disp:.3f} m) during the arc at {frac:.2f}: back to T{self.cur_target}")
                self._mv_n = 0
                self._retreat_k = getattr(self, "_retreat_k", {})
                self._retreat_k[self.k] = self._retreat_k.get(self.k, 0) + 1
                if self._retreat_k[self.k] >= 2:
                    self._no_move_k = self.k      # a second retreat on the same hop: the reading is not trusted again
                self._plan_retreat(o)
            elif self.path and self.pi > 0:
                exp = self.path[min(self.pi, len(self.path)) - 1][0]
                off = np.linalg.norm(np.asarray(o.p) - exp) > 0.05
                if off and not getattr(self, "_off_now", False):
                    self.replans += 1
                    ev.append(f"tip {np.linalg.norm(np.asarray(o.p) - exp):.3f} m off the stroke (the carrot waits)")
                self._off_now = off
        if self._trace:
            self._trace(tr)
        return ev

    # ------------------------------------------------------------------ record
    def ledger(self) -> dict:
        return {"start": self.start, "hops": [(h["a"], h["b"], h["dir"]) for h in self.hops], "k": self.k,
                "phase": self.phase, "reaches": self.reaches, "waits": self.waits, "unwinds": self.unwinds,
                "retreats": self.retreats, "replans": self.replans, "lags": self.lags, "closes": self.closes, "budget": self.budget_events, "notes": self.notes,
                "tip_offset": self.off, "yaw_control": self.yaw, "z_draw": self.z_draw, "counts": self.counts,
                "yaw_plans": self.yaw_plans}


class BoardWatch:
    """Per-step observations for the field's premises: board displacement and target highlight (RGB-D only).

    Boards: points of the board's colour near its reset position, within a height band under the measured top, from
    the front and wrist depth, robot hand and stick masked out by the robot model; the median xy of those points is
    compared with the same measurement at reset. Highlight: red pixels whose 3D point lies on the target disk.
    """

    def __init__(self, kin, boards, off, log=None, u=(0.0, 1.0)):
        self.kin, self.boards, self.off = kin, boards, off
        self.u = np.asarray(u, dtype=float)
        self.ref = {}
        self.log = log or (lambda m: None)
        self.base_red = {}
        self._cache = (None, None)

    def _views(self, o):
        if self._cache[0] == o.step:
            return self._cache[1]
        from tools.routestick.plus_scene import view_points
        import perception
        views = []
        try:
            views.append((view_points(o.depth, o.extrinsic, perception.K_DEFAULT), np.asarray(o.rgb)))
        except Exception:
            pass
        try:
            if o.wrist_depth is not None and o.wrist_extrinsic is not None:
                K = o.wrist_K if o.wrist_K is not None else perception.K_DEFAULT
                views.append((view_points(o.wrist_depth, o.wrist_extrinsic, np.asarray(K, dtype=float)), np.asarray(o.wrist)))
        except Exception:
            pass
        robot = self._robot_mask_fn(o)
        out = []
        for W, rgb in views:
            P = W.reshape(-1, 3)
            C = rgb.reshape(-1, 3).astype(float)
            ok = np.isfinite(P[:, 2])
            P, C = P[ok], C[ok]
            keep = ~robot(P)
            out.append((P[keep], C[keep]))
        self._cache = (o.step, out)
        return out

    def _robot_mask_fn(self, o):
        try:
            _, quat = self.kin.fk_pose(o.q)
            R = self.kin._rot(quat)
            hand0 = np.asarray(o.p, dtype=float) - R @ np.array([0, 0, TCP_H])
            lo, hi = HAND_BOX[0] - 0.015, HAND_BOX[1] + 0.015
            zt = TCP_H - self.off + 0.01

            segs = self._arm_segments(o.q)

            def f(P):
                H = (P - hand0) @ R
                box = np.all((H > lo) & (H < hi), axis=1)
                stick = (np.linalg.norm(H[:, :2], axis=1) < 0.022) & (H[:, 2] > 0.0) & (H[:, 2] < zt)
                m = box | stick
                for a, b in segs:            # arm links (grey / white, like some boards): capsules of radius ARM_R
                    ab = b - a
                    t = np.clip(((P - a) @ ab) / max(float(ab @ ab), 1e-9), 0.0, 1.0)
                    m |= np.linalg.norm(P - (a + t[:, None] * ab), axis=1) < ARM_R
                return m
            return f
        except Exception:
            return lambda P: np.zeros(len(P), dtype=bool)

    def _arm_segments(self, q):
        """Arm link chain (links 3, 4, 5, 7, 8; world frame) from the robot model: segments to mask."""
        try:
            full = np.concatenate([np.asarray(q, dtype=np.float64)[:7], [0.04, 0.04]])
            self.kin.model.compute_forward_kinematics(full)
            Rb = self.kin._rot(self.kin.base_q)
            pts = [Rb @ np.asarray(self.kin.model.get_link_pose(i))[:3] + self.kin.base_p for i in (3, 4, 5, 7, 8)]
            return list(zip(pts[:-1], pts[1:]))
        except Exception:
            return []

    def _board_pts(self, o, i):
        """Board-coloured points in the board's top band within 0.13 m of its reset place (robot masked out)."""
        b = self.boards[i]
        c0 = np.asarray(b["xy"], dtype=float)
        top = float(b.get("top", BOARD_TOP_DEFAULT))
        col = b.get("rgb")
        pts = []
        for P, C in self._views(o):
            m = (np.linalg.norm(P[:, :2] - c0, axis=1) < 0.13) & (P[:, 2] > top - 0.025) & (P[:, 2] < top + 0.01)
            if col is not None:
                m &= np.linalg.norm(C - np.asarray(col, dtype=float), axis=1) < 60
            if m.any():
                pts.append(P[m, :2])
        return np.vstack(pts) if pts else np.zeros((0, 2))

    def set_reference(self, o):
        for i in range(len(self.boards)):
            self.ref[i] = None

    def board_state(self, o, i):
        """(moved?, back?, info) of board i: points of the board's colour in its band along the row but more than
        1.5 cm across the row outside its reset footprint mean it has moved; occlusion by the robot only removes
        points, so it cannot fake a move."""
        b = self.boards[i]
        c0 = np.asarray(b["xy"], dtype=float)
        u = np.asarray(self.u, dtype=float)
        n = np.array([-u[1], u[0]])
        Q = self._board_pts(o, i) - c0
        if len(Q) == 0:
            return False, False, {"n": 0}
        du = np.abs(Q @ u) - float(b.get("half_u", 0.02))
        dn = np.abs(Q @ n) - float(b.get("half_n", 0.03))
        # a Plus board slides across the row: only points in the board's own band along the row count (the
        # neighbouring boards, possibly of a similar colour, lie along the row)
        band = du < 0.02
        Q, du, dn = Q[band], du[band], dn[band]
        if len(Q) == 0:
            return False, False, {"n": 0}
        out = dn > 0.015
        n_out, n_in = int(out.sum()), int((~out).sum())
        moved = n_out >= max(12, 0.3 * len(Q))
        back = n_out <= max(4, 0.08 * len(Q)) and n_in >= 8
        shift = float(np.median(dn[out])) if n_out else 0.0
        return moved, back, {"n": int(len(Q)), "out": n_out, "shift": round(shift, 4)}

    def board_disp(self, o, i):
        """Displacement-like number for the premise trace: the median excess of the outside points (0 if not moved)."""
        try:
            if i is None or i >= len(self.boards):
                return None
            moved, back, info = self.board_state(o, i)
            if info["n"] == 0:
                return None
            return info["shift"] + 0.02 if moved else (0.0 if back else 0.005)
        except Exception:
            return None

    def red_count(self, o, xy):
        n = 0
        for P, C in self._views(o):
            m = (np.linalg.norm(P[:, :2] - np.asarray(xy)[:2], axis=1) < 0.03) & (P[:, 2] < 0.04)
            red = (C[:, 0] > 140) & (C[:, 1] < 70) & (C[:, 2] < 70) & (C[:, 0] - np.maximum(C[:, 1], C[:, 2]) > 100)
            n += int((m & red).sum())
        return n

    def set_red_baseline(self, o, targets):
        for j, t in enumerate(targets):
            try:
                self.base_red[j] = self.red_count(o, t)
            except Exception:
                self.base_red[j] = 0

    def lit(self, o, xy, j=None):
        try:
            n = self.red_count(o, xy)
            return n >= 8 + self.base_red.get(j, 0)
        except Exception:
            return False
