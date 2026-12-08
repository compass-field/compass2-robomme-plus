"""Task field for RoboMME-Plus PatternLock: draw the video's node pattern with an angled stick held vertical.

Plus changes against the original task (work/ana, the three released demos; README_OPERATOR.md):
  - the execution grid differs from the video grid (scale x0.9 / x1.2, rotation, shift): it is measured at reset
    (plus_grid lattice fit on the disks seen in the front depth) and the pattern is carried over by grid cell (row, col);
  - the stick is mounted at an angle (0 / 13.7 / 29.4 deg) and must be kept near vertical; the packets' TCP is then
    not the tip: the tip is measured from the front depth (tasks/plus_stick.py) and the hand is turned so that the
    stick points straight down, as the expert does;
  - the robot starts at home (not on the first node): the first node is drawn to as well;
  - patterns are longer (3-10 segments) and may jump over nodes; prolonged gaps in the drawing fail.

The expert's execution pattern (imitated): the tip at a constant height (0.070 m, 0.054 m above the disk tops)
from the first node to the last, straight strokes between nodes at up to ~15 mm per step, slowing down into each
node and dwelling there ~10 steps (the node lights up red when reached), passing straight over other nodes.

Field (the degenerate case of the field rules: the policy workspace is empty and the field makes the strokes; every
motion is the bounded descent of a channel stage on field.py with the stage goal as its only target):
  grid      fit the execution lattice from the front depth (a few tries while the arm is high)
  measure   move the TCP in front of the grid centre with the hand at MEAS_HAND_Z (the stick inside the front view,
            its tip >= 0.15 m above the table) and measure the tip in the hand frame (median of >= MEAS_N frames); a
            second pose nearer the camera if the first sees no stick
  rotate    orientation term: the hand turns toward the orientation that points the stick straight down
            (ep.home_quat; runtime.cartesian_to_joint turns by <= 2 deg per action) while the position term holds
            the tip in place
  verify    re-measure with the stick vertical; turn again if the vertical orientation moved by > 1.5 deg
  approach  tip above the first node at APPROACH_ABOVE over the disk tops, then descend to the drawing height
  dwell     hold the tip on the node: done when the node lights up (red highlight onset at the target, after it was
            dark) and DWELL_MIN steps have passed; no light by DWELL_MAX: one small ring search, then go on
  stroke    straight to the next node at the drawing height, speed min(VMAX, 0.25 x distance), accelerating by at
            most ACCEL per step
  done      hold on the last node

Premises (every step, no model call): the tip measurement while drawing (a running median that departs from the
used tip by > TIP_BREAK re-measures the tip and the vertical orientation); stroke progress (no progress for
STUCK_STEPS skips to the next node); the step budget (dwell and search shrink when the remaining steps get short).
Nothing here raises: failures are logged and degrade (no tip measurement -> the straight-stick model; no execution
grid -> the video grid; any exception in a phase -> that node is skipped); plus_fallback.SafeTask is the last guard.
"""
from __future__ import annotations

import collections
import math
import traceback

import numpy as np

import tasks.plus_stick as ps
from field import Stage, Workspace, correction_path
from runtime import ROT_STEP, slerp_limited
from tools.patternlock.plus_grid import RED_MIN, backproject_c, disk_tops, fit_lattice, merge_tops, red_counts

GRIP = -1.0                # stick robot: gripper channel fixed closed, as in the demos
MEAS_HAND_Z = 0.30         # m: hand height of the tip measurement (stick in the front view below ~0.35)
MEAS_N, MEAS_MAX = 5, 14   # good tip measurements wanted; steps of holding for them at most
MEAS_DX = (0.08, 0.16)     # m: measurement poses toward the camera from the grid centre (second if the first sees no stick)
MEAS_X_MAX = 0.10          # m: farthest measurement pose toward the camera
DRAW_ABOVE = 0.054         # m: tip above the disk tops while drawing (demos: tip 0.070, tops 0.0166)
APPROACH_ABOVE = 0.10      # m: tip above the disk tops on the approach to the first node
VMAX, VMIN, ACCEL = 0.014, 0.002, 0.004    # m per step (commanded tip; expert peak 15-17 mm per step)
LEAD_MAX = 0.035           # m: the commanded tip runs at most this far ahead of the measured tip
YAWS = (0, 20, -20, 40, -40, 60, -60, 90, -90, 120, -120, 150, -150, 180)   # deg about the vertical: candidates
TIP_JUMP_MAX = 0.015       # m: a re-measured tip farther than this from the used one is not believed
ARRIVE_XY, ARRIVE_Z = 0.004, 0.006         # m: tip at the node
DWELL_MIN, DWELL_MAX, DWELL_LIT = 8, 16, 3  # steps at a node: minimum, before the ring search, after the light
LIT_R = 0.012              # m: the light counts while the tip is this close to the target (xy)
RING = (0.003, 0.006)      # m: ring search radii
TIP_BREAK = 0.005          # m: running tip measurement this far from the used tip -> re-measure
STUCK_STEPS = 40           # steps without progress in one motion
PLAN_N = 3                 # positions per forced plan (closed loop on the measured TCP)
DEFAULT_TOP = 0.0166       # m: disk top height if none was measured
RISE_Z = 0.16              # m: TCP height (a lower bound of the tip) before a sideways move from a low start
GRID_TRIES = 60            # steps of the grid phase at most (look poses below)
LOOK_TCP = (np.array([-0.10, 0.32, 0.42]), np.array([-0.10, -0.32, 0.42]))   # TCP look poses: the arm aside


def _R(q):
    return ps.quat_to_R(q)


class PatternLockPlusField:
    """Task field of RoboMME-Plus PatternLock.

    Args:
        bind: Compiled binding: {"seq": [[row, col], ...] 1-based, "nr", "nc", "video_nodes" (nr*nc, 2), "source"}.
        instruction: The task instruction.
        ep: The running episode (stick kinematics in ep.kin; ep.home_quat is the field's orientation term).
        step_limit: The episode's control step limit.
        log, trace: Run log and premise trace callbacks.
    """

    ROBOT = "stick"

    def __init__(self, bind: dict, instruction: str, ep, step_limit=None, log=print, trace=None, **opts):
        self.instruction, self.ep, self.kin = instruction, ep, ep.kin
        self.log, self.trace = log, trace or (lambda d: None)
        self.step_limit = int(step_limit or 1300)
        self.opts = opts
        self.vmax = float(opts.get("vmax", VMAX))
        self.dwell_min = int(opts.get("dwell_min", DWELL_MIN))
        self.seq_rc = [tuple(int(v) for v in rc) for rc in bind.get("seq", [])]
        self.nr, self.nc = int(bind.get("nr", 5)), int(bind.get("nc", 5))
        self.video_nodes = np.asarray(bind.get("video_nodes", np.zeros((0, 2))), dtype=float).reshape(-1, 2)
        self.nodes, self.top_z, self.grid_info, self.grid_tries, self.grid_tops = None, DEFAULT_TOP, {}, 0, []
        self.tip_h, self.tip_src, self.meas, self.recent = None, None, [], collections.deque(maxlen=15)
        self.Rv, self.rotations = None, 0
        self.phase, self.phase_step, self.k = "grid", 0, 0
        self.lit_dark, self.lit_step, self.arrive_step, self.searched = False, None, None, False
        self.best_d, self.best_step = 9.0, 0
        self.touches, self.events, self.errors, self.skipped = [], [], [], []
        self.v_prev, self.last_p, self.last_step = 0.0, None, 0
        self._changed = False
        self._world = None
        self.cmd, self.cmd_goal, self.cmd_v = None, None, 0.0
        self.meas_pose = 0
        self.reach = None
        home = np.array([-0.06, 0.0, 0.3])
        self._stage = Stage("start", home, [0.06] * 3, Workspace(home, 0.0, 0.0), [], prompt=instruction, gripper=GRIP)

    # ---- runtime hooks -------------------------------------------------------------------------------
    def stage(self):
        return self._stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def gripper(self, o, cmd):
        return GRIP

    def on_decision(self, dec):
        pass

    def before_query(self, o):
        return []

    def _err(self, where):
        tb = traceback.format_exc()
        self.errors.append({"where": where, "step": self.last_step, "tb": tb[-600:]})
        if len(self.errors) <= 5:
            self.log(f"  field error in {where}: {tb[-400:]}")

    def _ev(self, msg, ev=None):
        self.events.append(f"step {self.last_step}: {msg}")
        if ev is not None:
            ev.append(msg)

    def _set_phase(self, name, step):
        self.phase, self.phase_step = name, step
        self.best_d, self.best_step = 9.0, step
        self._changed = True

    # ---- geometry --------------------------------------------------------------------------------------
    def _hand(self, o):
        return self.kin.hand_pose(o.q)

    def _tip(self, o):
        """Current tip (world) from the joints and the used tip measurement."""
        hp, R = self._hand(o)
        return hp + R @ (self.tip_h if self.tip_h is not None else ps.TCP_H)

    def node_xy(self, i):
        r, c = self.seq_rc[i]
        return self.nodes[(r - 1) * self.nc + (c - 1)]

    def draw_z(self):
        return self.top_z + DRAW_ABOVE

    def _fit_grid(self, o):
        """Execution lattice from the disks seen so far (union over the frames of the grid phase); mapped by
        (row, col) when its size matches the video's. Returns True when the grid is set."""
        try:
            D = disk_tops(backproject_c(o.depth, o.extrinsic))
        except Exception:
            self._err("disk_tops")
            D = np.zeros((0, 4))
        self.grid_tops.append(D)
        self.grid_tries += 1
        U = merge_tops(self.grid_tops)
        U = U[U[:, 2] >= (2 if len(self.grid_tops) >= 4 else 1)]
        zs = np.concatenate([T[:, 2] for T in self.grid_tops if len(T)]) if any(len(T) for T in self.grid_tops) else []
        try:
            L = fit_lattice(U[:, :2], n_max=max(5, self.nr, self.nc)) if len(U) >= 4 else None
        except Exception:
            self._err("fit_lattice")
            L = None
        ok = L is not None and L["nr"] == self.nr and L["nc"] == self.nc
        if not ok and self.grid_tries < GRID_TRIES:
            return False
        if ok:
            self.nodes = L["nodes"]
            src = f"execution ({len(self.grid_tops)} frames)"
        elif L is not None and L["nr"] >= self.nr and L["nc"] >= self.nc and L["cells"] >= self.nr * self.nc:
            r0, c0 = (L["nr"] - self.nr) // 2, (L["nc"] - self.nc) // 2
            full = L["nodes"].reshape(L["nr"], L["nc"], 2)
            self.nodes = full[r0:r0 + self.nr, c0:c0 + self.nc].reshape(-1, 2)
            src = f"execution, centred {self.nr}x{self.nc} window of {L['nr']}x{L['nc']}"
        elif len(self.video_nodes) == self.nr * self.nc:
            self.nodes = self.video_nodes.copy()
            src = "video (no matching execution lattice)"
        else:
            return False
        if len(zs):
            z = float(np.median(zs))
            if 0.0 < z < 0.06:
                self.top_z = z
        self.grid_info = {"source": src, "tries": self.grid_tries, "disks": int(len(U)),
                          **({} if L is None else {k: (round(float(v), 4) if isinstance(v, float) else v)
                                                   for k, v in L.items() if k in ("nr", "nc", "spacing", "angle", "cells",
                                                                                  "inliers", "outliers", "resid")}),
                          "centre": None if L is None else np.round(L["centre"], 4).tolist(),
                          "top_z": round(self.top_z, 4)}
        self.log(f"  step {o.step}: execution grid ({src}): {self.grid_info}")
        return True

    def _measure_pose(self):
        """TCP of the tip measurement: hand at MEAS_HAND_Z over the grid's middle row line, MEAS_DX toward the camera
        (the stick below the hand stays inside the front view, which ends ~0.2 m up over the far rows)."""
        c = np.asarray(self.nodes, dtype=float).mean(0)
        x = min(c[0] + MEAS_DX[self.meas_pose], MEAS_X_MAX)
        return np.array([x, c[1], MEAS_HAND_Z - ps.TCP_H[2]])

    def _measure(self, o, hp, R):
        if self._world is None:
            return None
        try:
            m = ps.measure_tip(self._world, hp, R, o.extrinsic)
        except Exception:
            self._err("measure_tip")
            return None
        return m if m and m.get("ok") else None

    def _set_tip(self, o, why):
        tip, spread = ps.combine_tips(self.meas)
        if tip is None:
            self.tip_h, self.tip_src = ps.TCP_H.copy(), "assumed straight (no measurement)"
        elif np.linalg.norm(tip - ps.TCP_H) < ps.STRAIGHT_TOL:
            self.tip_h, self.tip_src = ps.TCP_H.copy(), f"straight (measured within {ps.STRAIGHT_TOL * 1000:.0f} mm of the TCP)"
        else:
            self.tip_h, self.tip_src = tip, f"measured ({len(self.meas)} frames, spread {spread * 1000:.1f} mm)"
        d = self.tip_h - ps.MOUNT_H
        d = d / np.linalg.norm(d)
        _, R = self._hand(o)
        Rv = self._reachable_vertical(o, ps.vertical_rotation(R, d))
        moved = None if self.Rv is None else math.degrees(ps.rot_angle(Rv, self.Rv))
        self.Rv = Rv
        self.ep.home_quat = ps.R_to_quat(Rv)
        self.ep.restore_orientation = True
        tilt = ps.stick_tilt(R, d)
        self.log(f"  step {o.step}: tip ({why}) {np.round(self.tip_h, 4).tolist()} {self.tip_src}; stick tilt now "
                 f"{tilt:.1f} deg, mount angle {math.degrees(math.acos(np.clip(d[2], -1, 1))):.1f} deg"
                 + ("" if moved is None else f"; vertical orientation moved {moved:.1f} deg"))
        return moved

    def _reachable_vertical(self, o, Rv0):
        """Among the vertical-stick orientations (Rv0 turned about the world vertical), the first in YAWS order whose
        TCP poses at the drawing height over every node and at the measurement pose all have IK solutions (chained
        from the current joints); Rv0 if none passes everywhere (the one reaching most poses)."""
        if self.nodes is None:
            return Rv0
        tip_h = self.tip_h if self.tip_h is not None else ps.TCP_H
        z = self.draw_z()
        pts = [np.array([*self.node_xy(i), z]) for i in range(len(self.seq_rc))]
        n1 = self.node_xy(0)
        pts = [np.array([n1[0], n1[1], self.top_z + APPROACH_ABOVE])] + pts
        best, best_ok = Rv0, -1
        for yaw in YAWS:
            Rz = ps.axis_angle_R([0, 0, 1], math.radians(yaw))
            Rc = Rz @ Rv0
            quat = ps.R_to_quat(Rc)
            seed, ok = np.asarray(o.q, dtype=float), 0
            for p in pts:
                sol = self.kin.ik(ps.tcp_for_tip(p, Rc, tip_h), quat, seed)
                if sol is None:
                    continue
                ok += 1
                seed = sol
            if ok > best_ok:
                best, best_ok, best_yaw = Rc, ok, yaw
            if ok == len(pts):
                break
        self.reach = {"yaw": best_yaw, "reached": best_ok, "poses": len(pts)}
        if best_ok < len(pts):
            self.log(f"  vertical orientation: no yaw reaches all {len(pts)} poses; yaw {best_yaw} reaches {best_ok}")
        elif best_yaw != 0:
            self.log(f"  vertical orientation turned {best_yaw} deg about the vertical (IK over the pattern)")
        return best

    # ---- feedback ---------------------------------------------------------------------------------------
    def update(self, o) -> list:
        ev = []
        try:
            self._update(o, ev)
        except Exception:
            self._err("update")
        return ev

    def _update(self, o, ev):
        self.last_step = o.step
        p = np.asarray(o.p, dtype=float)
        if self.last_p is not None:
            self.v_prev = float(np.linalg.norm(p - self.last_p))
        self.last_p = p
        hp, R = self._hand(o)
        self._world = None
        need_world = hp[2] < 0.37 or self.phase in ("dwell", "stroke", "descend")
        if need_world and o.depth is not None:
            try:
                self._world = backproject_c(o.depth, o.extrinsic)
            except Exception:
                self._err("backproject")
        if self.phase in ("to_measure", "measure", "verify") and hp[2] < 0.37:
            m = self._measure(o, hp, R)
            if m is not None:
                self.meas.append(m)
        elif self.phase in ("approach", "descend", "dwell", "stroke") and self.tip_h is not None:
            m = self._measure(o, hp, R)
            if m is not None:
                self.recent.append(m["tip_h"])
            if len(self.recent) >= 12 and o.step % 10 == 0:
                T = np.array(self.recent)
                med = np.median(T, axis=0)
                spread = float(np.median(np.linalg.norm(T - med, axis=1)))
                jump = float(np.linalg.norm(med - self.tip_h))
                lim = TIP_BREAK if self.tip_src.startswith("measured") else TIP_BREAK + 0.002
                if jump > lim and spread < 0.002 and jump < TIP_JUMP_MAX:
                    self.meas = [{"tip_h": t, "ok": True} for t in self.recent]
                    self.recent.clear()
                    self._ev(f"premise break: the running tip measurement moved {jump * 1000:.1f} mm; tip re-measured", ev)
                    self._set_tip(o, "re-measured while drawing")
                elif jump > lim:
                    self.recent.clear()        # inconsistent or implausible: not believed
        if self.nodes is None or self.k >= len(self.seq_rc):
            return
        # target light (red highlight onset at the next node)
        if self.phase in ("stroke", "descend", "dwell", "approach") and self._world is not None and o.rgb is not None:
            tgt = self.node_xy(self.k)
            try:
                c = int(red_counts(o.rgb, self._world, tgt[None])[0])
            except Exception:
                self._err("red_counts")
                c = 0
            tip = self._tip(o)
            if c < RED_MIN:
                self.lit_dark = True
            elif self.lit_dark and self.lit_step is None and np.linalg.norm(tip[:2] - tgt) < LIT_R:
                self.lit_step = o.step
                self._ev(f"node {self.k + 1}/{len(self.seq_rc)} {self.seq_rc[self.k]} lit ({c} red px), tip "
                         f"{np.linalg.norm(tip[:2] - tgt) * 1000:.1f} mm from the fitted centre, z {tip[2]:.3f}", ev)
        if o.step % 5 == 0:
            tip = self._tip(o)
            self.trace({"step": o.step, "phase": self.phase, "k": self.k, "tip": np.round(tip, 4),
                        "tilt": round(ps.stick_tilt(R, (self.tip_h if self.tip_h is not None else ps.TCP_H) - ps.MOUNT_H), 2),
                        "lit": self.lit_step, "v": round(self.v_prev, 4)})

    # ---- motion -----------------------------------------------------------------------------------------
    def _move_tcp(self, o, goal, step=VMAX, n=PLAN_N, name="field stroke"):
        """n positions of the bounded descent on a channel stage whose only target is `goal` (TCP, world)."""
        goal = np.asarray(goal, dtype=float)
        self._stage = Stage(name, goal, [0.06] * 3, Workspace(goal, 0.0, 0.0), [], prompt=self.instruction,
                            gripper=GRIP, floor_z=0.0)
        if np.linalg.norm(o.p - goal) < 0.0015:
            pts = [goal.copy() for _ in range(n)]
        else:
            path, _ = correction_path(self._stage, np.asarray(o.p, dtype=float), n, max_step=step, budget=n * step)
            pts = [q for q in path]
        return {"name": name, "points": pts, "grippers": [GRIP] * len(pts)}

    def _move_tip(self, o, tip_goal, step=VMAX, n=PLAN_N, name="field stroke"):
        R = self.Rv if self.Rv is not None else self._hand(o)[1]
        tcp_goal = ps.tcp_for_tip(tip_goal, R, self.tip_h if self.tip_h is not None else ps.TCP_H)
        return self._move_tcp(o, tcp_goal, step, n, name)

    def _drive_tip(self, o, goal, vmax=None, n=PLAN_N, name="field stroke"):
        """Advance the commanded tip along the straight channel to `goal` (speed min(vmax, 0.25 x remaining),
        accelerating by ACCEL per step, at most LEAD_MAX ahead of the measured tip) and return n TCP positions of the
        bounded descent on the channel stage from it (field.correction_path)."""
        vmax = self.vmax if vmax is None else vmax
        goal = np.asarray(goal, dtype=float)
        tip = self._tip(o)
        if self.cmd is None or self.cmd_goal is None or np.linalg.norm(self.cmd_goal - goal) > 1e-6:
            self.cmd, self.cmd_goal, self.cmd_v = tip.copy(), goal.copy(), max(self.v_prev, 0.0)
        R = self.Rv if self.Rv is not None else self._hand(o)[1]
        tip_h = self.tip_h if self.tip_h is not None else ps.TCP_H
        pts = []
        for _ in range(n):
            rem = float(np.linalg.norm(goal - self.cmd))
            v = min(vmax, max(VMIN, 0.25 * rem), self.cmd_v + ACCEL)
            if np.linalg.norm(self.cmd - tip) > LEAD_MAX:
                v = 0.0
            step = min(v, rem)
            if rem > 1e-9:
                self.cmd = self.cmd + (goal - self.cmd) / rem * step
            self.cmd_v = v
            pts.append(ps.tcp_for_tip(self.cmd, R, tip_h))
        goal_tcp = ps.tcp_for_tip(goal, R, tip_h)
        self._stage = Stage(name, goal_tcp, [0.06] * 3, Workspace(goal_tcp, 0.0, 0.0), [], prompt=self.instruction,
                            gripper=GRIP, floor_z=0.0)
        # the channel's descent from the commanded point: the commanded points lie on it (straight to the goal)
        return {"name": name, "points": pts, "grippers": [GRIP] * len(pts)}

    def _speed(self, dist):
        v = min(self.vmax, max(VMIN, 0.25 * dist))
        return min(v, self.v_prev + ACCEL) if self.v_prev < v else v

    def _hold(self, o, name="hold"):
        if self.tip_h is not None and self.nodes is not None and self.phase in ("dwell", "done") and self.k <= len(self.seq_rc):
            i = min(self.k, len(self.seq_rc) - 1)
            g = np.array([*self.node_xy(i), self.draw_z()])
            return self._move_tip(o, g, step=0.004, n=2, name=name)
        return {"name": name, "points": [np.asarray(o.p, dtype=float).copy()] * 2, "grippers": [GRIP] * 2}

    def _remaining_need(self, o):
        """Steps the rest of the pattern needs at full speed with the minimum dwell (budget estimate)."""
        if self.nodes is None or self.tip_h is None:
            return 0
        tip = self._tip(o)
        pts = [tip[:2]] + [self.node_xy(i) for i in range(self.k, len(self.seq_rc))]
        dist = sum(float(np.linalg.norm(b - a)) for a, b in zip(pts[:-1], pts[1:]))
        return int(dist / self.vmax + 10 * (len(pts) - 1) + DWELL_LIT * (len(pts) - 1))

    def forced_plan(self, o):
        try:
            return self._plan(o)
        except Exception:
            self._err(f"plan ({self.phase})")
            # degrade: skip the node of a failing phase, hold for this call
            if self.phase in ("stroke", "dwell", "descend", "approach") and self.k < len(self.seq_rc):
                self.skipped.append({"k": self.k, "step": o.step, "why": "exception"})
                self.k += 1
                self._set_phase("stroke" if self.k < len(self.seq_rc) else "done", o.step)
            elif self.phase in ("measure", "rotate", "verify", "to_measure") and self.tip_h is None:
                self.meas = []
                self._set_tip(o, "fallback after an exception")
                self._set_phase("approach", o.step)
            return {"name": "hold after a field error", "points": [np.asarray(o.p, dtype=float).copy()] * 2,
                    "grippers": [GRIP] * 2}

    def _plan(self, o):
        step = o.step
        if not self.seq_rc:
            return None
        if self.phase == "grid":
            if self._fit_grid(o):
                self._set_phase("to_measure", step)
            elif self.grid_tries >= GRID_TRIES:
                return None
            else:
                # the arm hides some disks: look from the side poses in turn, collecting the disks seen
                i = min((self.grid_tries - 1) // (GRID_TRIES // len(LOOK_TCP)), len(LOOK_TCP) - 1)
                if o.p[2] < 0.25:          # rise first: never sweep low over the disks
                    return self._move_tcp(o, [o.p[0], o.p[1], 0.30], step=0.02, name="field: rise to look at the grid")
                return self._move_tcp(o, LOOK_TCP[i], step=0.02, name="field: look at the grid from the side")
        if self.nodes is None:
            return None
        hp, R = self._hand(o)
        if self.phase == "to_measure":
            goal = self._measure_pose()
            if np.linalg.norm(o.p - goal) < 0.01 or step - self.phase_step > 80:
                self._set_phase("measure", step)
            elif o.p[2] < RISE_Z - 0.01 and np.linalg.norm(o.p[:2] - goal[:2]) > 0.02:
                # the tip is never below the native TCP (it is at most 0.15 m below the hand): rise straight up
                # before any sideways move, so the tip cannot pass low over a disk
                return self._move_tcp(o, [o.p[0], o.p[1], RISE_Z], step=0.012, name="field: rise before moving")
            else:
                return self._move_tcp(o, goal, step=self._speed(np.linalg.norm(o.p - goal)), name="field: to the tip measurement pose")
        if self.phase == "measure":
            if not self.meas and step - self.phase_step >= MEAS_MAX and self.meas_pose < len(MEAS_DX) - 1:
                self.meas_pose += 1          # the stick is not in view: the next pose, nearer the camera
                self._ev(f"no stick points at measurement pose {self.meas_pose}; trying pose {self.meas_pose + 1}")
                self._set_phase("to_measure", step)
                return self._plan(o)
            if len(self.meas) >= MEAS_N or step - self.phase_step >= MEAS_MAX:
                self._set_tip(o, "at the measurement pose")
                self.rot_tip = self._tip(o)
                self._set_phase("rotate", step)
            else:
                return {"name": "field: hold for the tip measurement", "points": [np.asarray(o.p, dtype=float).copy()] * 2,
                        "grippers": [GRIP] * 2}
        if self.phase == "rotate":
            ang = ps.rot_angle(R, self.Rv)
            if ang < math.radians(1.0) or step - self.phase_step > 100:
                self.rotations += 1
                if self.tip_src.startswith("measured") and self.rotations <= 2 and math.degrees(ang) < 5:
                    self.meas = list(self.meas)          # keep the first pose's measurements; add the vertical pose's
                    self._set_phase("verify", step)
                else:
                    self._set_phase("approach", step)
            else:
                q_now = self.kin.fk_pose(o.q)[1]
                n = int(min(6, math.ceil(ang / ROT_STEP) + 1))
                pts = []
                for i in range(1, n + 1):
                    Ri = _R(slerp_limited(q_now, self.ep.home_quat, i * ROT_STEP))
                    pts.append(ps.tcp_for_tip(self.rot_tip, Ri, self.tip_h))
                self._stage = Stage("field: turn the stick vertical", pts[-1], [0.06] * 3, Workspace(pts[-1], 0.0, 0.0), [],
                                    prompt=self.instruction, gripper=GRIP, floor_z=0.0)
                return {"name": "field: turn the stick vertical (tip held)", "points": pts, "grippers": [GRIP] * len(pts)}
        if self.phase == "verify":
            if step - self.phase_step < 4:
                return {"name": "field: hold to re-measure the vertical stick", "points": [np.asarray(o.p, dtype=float).copy()] * 2,
                        "grippers": [GRIP] * 2}
            moved = self._set_tip(o, "re-measured vertical")
            if moved is not None and moved > 1.5 and self.rotations < 2:
                self.rot_tip = self._tip(o)
                self._set_phase("rotate", step)
                return self._plan(o)
            self._set_phase("approach", step)
        if self.phase == "approach":
            n1 = self.node_xy(0)
            g = np.array([n1[0], n1[1], self.top_z + APPROACH_ABOVE])
            tip = self._tip(o)
            d = float(np.linalg.norm(tip - g))
            if d < 0.006 or step - self.phase_step > 90:
                self._set_phase("descend", step)
                self.lit_dark, self.lit_step = False, None
            else:
                return self._drive_tip(o, g, name="field: over the first node")
        tip = self._tip(o)
        if self.phase == "descend" or self.phase == "stroke":
            g = np.array([*self.node_xy(self.k), self.draw_z()])
            dxy, dz = float(np.linalg.norm(tip[:2] - g[:2])), abs(float(tip[2] - g[2]))
            d = float(np.linalg.norm(tip - g))
            if d < self.best_d - 0.002:
                self.best_d, self.best_step = d, step
            if dxy < ARRIVE_XY and dz < ARRIVE_Z:
                self.arrive_step, self.searched = step, False
                self._set_phase("dwell", step)
                self._ev(f"at node {self.k + 1}/{len(self.seq_rc)} {self.seq_rc[self.k]} (tip {dxy * 1000:.1f} mm, z {tip[2]:.3f})")
            elif step - self.best_step > STUCK_STEPS:
                self._ev(f"no progress to node {self.k + 1} {self.seq_rc[self.k]} for {STUCK_STEPS} steps (tip "
                         f"{d * 1000:.0f} mm away): skipped")
                self.skipped.append({"k": self.k, "step": step, "why": "no progress", "d": round(d, 4)})
                self._next(o)
                return self._plan(o) if self.phase != "done" else self._hold(o, "field: hold at the end")
            else:
                return self._drive_tip(o, g, vmax=None if self.phase == "stroke" else 0.008,
                                       name=f"field: {'stroke' if self.phase == 'stroke' else 'descend'} to node {self.k + 1}")
        if self.phase == "dwell":
            g = np.array([*self.node_xy(self.k), self.draw_z()])
            t_in = step - self.arrive_step
            short = self.step_limit - step < self._remaining_need(o) + 10
            lit = self.lit_step is not None
            if (lit and t_in >= (DWELL_LIT if short else self.dwell_min) and step - self.lit_step >= DWELL_LIT) or \
                    (short and t_in >= DWELL_LIT and lit):
                self._touch(o, tip, "light")
                self._next(o)
                return self._plan(o) if self.phase != "done" else self._hold(o, "field: hold at the end")
            if t_in >= DWELL_MAX or (short and t_in >= DWELL_LIT + 2):
                if not self.searched and not short and not lit:
                    self.searched = True
                    pts = self._ring(o, g)
                    self._ev(f"node {self.k + 1} {self.seq_rc[self.k]}: no light after {t_in} steps; ring search")
                    return {"name": "field: ring search at the node", "points": pts, "grippers": [GRIP] * len(pts)}
                self._touch(o, tip, "light" if lit else "unconfirmed")
                self._next(o)
                return self._plan(o) if self.phase != "done" else self._hold(o, "field: hold at the end")
            return self._move_tip(o, g, step=0.004, n=2, name=f"field: dwell at node {self.k + 1}")
        if self.phase == "done":
            return self._hold(o, "field: hold at the end")
        return self._hold(o)

    def _ring(self, o, g):
        R = self.Rv if self.Rv is not None else self._hand(o)[1]
        pts = []
        for r in RING:
            for a in np.linspace(0, 2 * np.pi, 8, endpoint=False):
                t = g + np.array([r * math.cos(a), r * math.sin(a), 0.0])
                pts.append(ps.tcp_for_tip(t, R, self.tip_h))
        pts.append(ps.tcp_for_tip(g, R, self.tip_h))
        return pts

    def _touch(self, o, tip, signal):
        g = self.node_xy(self.k)
        self.touches.append({"k": self.k, "node": list(self.seq_rc[self.k]), "arrive": self.arrive_step, "lit": self.lit_step,
                             "leave": o.step, "signal": signal, "dxy": round(float(np.linalg.norm(tip[:2] - g)), 4),
                             "z": round(float(tip[2]), 4)})

    def _next(self, o):
        self.k += 1
        self.lit_dark, self.lit_step = False, None
        self._set_phase("stroke" if self.k < len(self.seq_rc) else "done", o.step)
        if self.k >= len(self.seq_rc):
            self._ev(f"pattern finished ({len(self.touches)} nodes, lit {sum(t['signal'] == 'light' for t in self.touches)})")

    # ---- record -----------------------------------------------------------------------------------------
    def ledger(self) -> dict:
        return {"sequence": [list(s) for s in self.seq_rc], "k": self.k, "phase": self.phase, "touches": self.touches,
                "lit": sum(t["signal"] == "light" for t in self.touches), "skipped": self.skipped,
                "tip_h": None if self.tip_h is None else np.round(self.tip_h, 4).tolist(), "tip_src": self.tip_src,
                "vertical_quat": None if self.Rv is None else np.round(ps.R_to_quat(self.Rv), 4).tolist(),
                "grid": self.grid_info, "reach": self.reach, "events": self.events[-60:], "errors": self.errors[-10:],
                "n_errors": len(self.errors), "grasps": [t["signal"] for t in self.touches]}
