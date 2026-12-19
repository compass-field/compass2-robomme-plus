"""COMPASS2 Tier 2 (v3) task field for RoboMME InsertPeg.

Architecture:
- Perception (geometry-first): `plus_geo.detect` on the reset RGB-D frame finds the box
  (top > 0.055 m, area > 40 cm^2) and pegs (top < 0.045 m).
- Episode memory (from conditioning video `demo.npz`, purely public observations):
  extracts the demonstrated grasp pose (xyz + base-frame quaternion), lift height,
  pre-insert pose (xyz + insertion quaternion), and final insertion pose.
- Evidence self-checks (`evidence_check.py`): verifies that the video contains a valid
  grasp/lift/insert, that a detected peg lies near the demonstrated grasp pose, and that
  the box lies near the demonstrated insertion pose. Zero VLM calls when evidence is
  unambiguous; frugal `AnswerSheet` fallback only when evidence checks fail.
- Execution:
  * `approach_grasp` (channel stage): moves above the target peg end with `grasp_quat`,
    avoiding non-target pegs and box via `Bump`s.
  * `grasp` (policy workspace W_k): frozen `pi0.5` executes contact grasping inside a
    tight `Workspace` around the target peg end with non-target `Bump`s; includes a
    stall timeout contact fallback and `FailureCounter` retries.
  * `lift` -> `transit` -> `descend_insert` -> `insert` (channel stages): lifts the peg,
    rotates smoothly to `insert_quat` via `ep.home_quat`, descends to hole height, and
    slides smoothly into the box hole.
  * `insert_policy`: if insertion has not yet terminated after the slide, hands over to
    `pi0.5` inside a tight workspace around the hole while keeping the gripper closed.
- Monitoring: `PremiseMonitor` tracks `PegHeld` after grasp; if the peg is missed or
  dropped, `FailureCounter` triggers a clean re-grasp retry.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from field import Bump, Stage, Workspace, correction_path
from tasks.answer_sheet import AnswerSheet
from tasks.evidence_check import all_ok, count_plausible
from tasks.plus_geo import detect, frame_from_obs
from tasks.plus_retry import FailureCounter
from tasks.premises import BROKEN, OK, UNKNOWN, Check, Premise, PremiseMonitor, Resolution
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="InsertPeg",
    build_plus="tasks.ip_plus:build_plus",
    robot="gripper",
    skill=None,
    opts={"max_model_calls": 4, "reserve_steps": 160},
)


def _quat_angle(q0: np.ndarray, q1: np.ndarray) -> float:
    """Angle in radians between two unit quaternions (w, x, y, z)."""
    q0 = np.asarray(q0, dtype=float)
    q1 = np.asarray(q1, dtype=float)
    n0, n1 = float(np.linalg.norm(q0)), float(np.linalg.norm(q1))
    if n0 < 1e-9 or n1 < 1e-9:
        return 0.0
    dot = abs(float(np.dot(q0 / n0, q1 / n1)))
    return float(2.0 * np.arccos(min(dot, 1.0)))


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of two (w, x, y, z) quaternions."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=float)


def _quat_from_z_rot(angle_rad: float) -> np.ndarray:
    """Unit quaternion (w, x, y, z) for a rotation of `angle_rad` around world Z."""
    return np.array([math.cos(0.5 * angle_rad), 0.0, 0.0, math.sin(0.5 * angle_rad)], dtype=float)


def _wrap_pi(a: float) -> float:
    return float((a + math.pi) % (2.0 * math.pi) - math.pi)


def _linear_points(start: np.ndarray, goal: np.ndarray, step: float = 0.010, max_pts: int = 16) -> np.ndarray:
    """Linearly interpolated Cartesian waypoints from `start` toward `goal`."""
    start = np.asarray(start, dtype=float)
    goal = np.asarray(goal, dtype=float)
    dist = float(np.linalg.norm(goal - start))
    if dist < 1e-5:
        return np.repeat(goal[None], min(max_pts, 4), axis=0)
    n = min(max_pts, max(1, int(math.ceil(dist / step))))
    fracs = np.minimum(1.0, (np.arange(1, n + 1) * step) / dist)
    return start[None] + fracs[:, None] * (goal - start)[None]


def _resample_polyline(path: np.ndarray, step: float = 0.006, overshoot_dir: np.ndarray | None = None,
                       overshoot_m: float = 0.015) -> np.ndarray:
    """Resample a 3D polyline at uniform `step` spacing, optionally extending past the last point."""
    pts = [np.asarray(p, dtype=float) for p in path]
    if overshoot_dir is not None and overshoot_m > 0:
        ext = pts[-1].copy()
        ext[:2] = ext[:2] + overshoot_m * np.asarray(overshoot_dir, dtype=float)[:2]
        pts.append(ext)
    out = [pts[0].copy()]
    for a, b in zip(pts[:-1], pts[1:]):
        d = float(np.linalg.norm(b - a))
        if d < 1e-6:
            continue
        n = max(1, int(math.ceil(d / step)))
        for k in range(1, n + 1):
            out.append(a + (k / n) * (b - a))
    return np.array(out, dtype=float)


@dataclass
class DemoPlan:
    grasp_p: np.ndarray
    grasp_q: np.ndarray
    grasp_quat: np.ndarray
    grasp_yaw: float
    lift_z: float
    pre_p: np.ndarray
    insert_q: np.ndarray
    insert_quat: np.ndarray
    insert_yaw: float
    end_p: np.ndarray
    insert_path: np.ndarray   # (M, 3) demo insertion waypoints from t_pre to t_end
    slide_dir: np.ndarray
    t_grasp: int
    t_lift: int
    t_pre: int
    n_vid: int


def extract_demo_plan(demo_npz, n_vid: int, fk_pose_fn, fallback_quat: np.ndarray) -> DemoPlan:
    """Extract grasp, lift, pre-insert, and insert waypoints from conditioning video `demo.npz`."""
    eef = np.asarray(demo_npz["eef"][:n_vid], dtype=float)
    grip = np.asarray(demo_npz["gripper"][:n_vid], dtype=float)
    if grip.ndim == 2:
        grip = grip[:, 0]
    joints = np.asarray(demo_npz["joints"][:n_vid], dtype=float)

    if len(eef) < 10:
        raise ValueError(f"conditioning video too short ({len(eef)} frames)")

    # 1. Grasp frame: first sustained finger close, refined to lowest TCP z around it
    closed = np.nonzero(grip < 0.032)[0]
    if len(closed):
        t_close = int(closed[0])
    else:
        t_close = int(np.argmin(eef[: max(1, len(eef) // 2), 2]))
    lo, hi = max(0, t_close - 10), min(len(eef), t_close + 10)
    t_grasp = lo + int(np.argmin(eef[lo:hi, 2]))

    # 2. Lift peak after grasp
    t_lift = t_grasp + int(np.argmax(eef[t_grasp:, 2]))
    lift_z = max(0.195, float(eef[t_lift, 2]))

    # 3. Pre-insert frame: after lift peak, where descent flattens out at hole height
    end_p = eef[-1, :3].copy()
    z_after = eef[t_lift:, 2]
    dz = np.abs(np.diff(z_after)) if len(z_after) > 1 else np.zeros(0)
    flat = np.nonzero((z_after[:-1] < 0.075) & (dz < 0.0012))[0] if len(dz) else np.zeros(0, dtype=int)
    if len(flat):
        t_pre = t_lift + int(flat[0])
    else:
        low = np.nonzero(z_after < end_p[2] + 0.015)[0]
        t_pre = t_lift + int(low[0]) if len(low) else len(eef) - 1

    grasp_p = eef[t_grasp, :3].copy()
    grasp_q = joints[t_grasp].copy()
    grasp_yaw = float(eef[t_grasp, 5])
    pre_p = eef[t_pre, :3].copy()
    insert_q = joints[t_pre].copy()
    insert_yaw = float(eef[t_pre, 5])

    try:
        grasp_quat = np.asarray(fk_pose_fn(grasp_q)[1], dtype=float)
    except Exception:
        grasp_quat = np.asarray(fallback_quat, dtype=float).copy()
    try:
        insert_quat = np.asarray(fk_pose_fn(insert_q)[1], dtype=float)
    except Exception:
        insert_quat = np.asarray(fallback_quat, dtype=float).copy()

    # Extract clean insertion waypoints from t_pre to t_end (spaced >= 5 mm in XY, z kept on hole centerline)
    raw_ins = eef[t_pre:, :3].copy()
    z_ref = float(pre_p[2])
    wps = [np.array([raw_ins[0, 0], raw_ins[0, 1], z_ref], dtype=float)]
    for pt in raw_ins[1:]:
        if float(np.linalg.norm(pt[:2] - wps[-1][:2])) >= 0.005:
            z_c = float(np.clip(pt[2], z_ref - 0.003, z_ref + 0.003))
            wps.append(np.array([pt[0], pt[1], z_c], dtype=float))
    last_pt = np.array([raw_ins[-1, 0], raw_ins[-1, 1], float(np.clip(raw_ins[-1, 2], z_ref - 0.003, z_ref + 0.003))], dtype=float)
    if float(np.linalg.norm(last_pt[:2] - wps[-1][:2])) > 0.002:
        wps.append(last_pt)
    insert_path = np.array(wps, dtype=float)

    # Compute slide_dir from the first half of the insertion path (un-skewed by post-insertion deflection)
    mid_idx = max(1, len(insert_path) // 2)
    vec = insert_path[mid_idx, :2] - insert_path[0, :2]
    norm = float(np.linalg.norm(vec))
    if norm < 0.01:
        vec = end_p[:2] - pre_p[:2]
        norm = float(np.linalg.norm(vec))
    slide_dir = vec / norm if norm > 1e-4 else np.array([0.0, 1.0], dtype=float)

    return DemoPlan(
        grasp_p=grasp_p,
        grasp_q=grasp_q,
        grasp_quat=grasp_quat,
        grasp_yaw=grasp_yaw,
        lift_z=lift_z,
        pre_p=pre_p,
        insert_q=insert_q,
        insert_quat=insert_quat,
        insert_yaw=insert_yaw,
        end_p=end_p,
        insert_path=insert_path,
        slide_dir=slide_dir,
        t_grasp=t_grasp,
        t_lift=t_lift,
        t_pre=t_pre,
        n_vid=len(eef),
    )


class PegHeldPremise(Premise):
    """Checks that the peg remains grasped during lift/transit/descend_insert."""

    name = "peg_held"
    cost = 0
    stale_after = None

    def __init__(self, field_ref):
        self.field_ref = field_ref
        self._bad_streak = 0

    def check(self, o, step):
        st = self.field_ref.stage_name
        if st not in ("lift", "transit", "descend_insert"):
            self._bad_streak = 0
            return Check(OK)
        if 0.0025 < float(o.finger) < 0.034:
            self._bad_streak = 0
            return Check(OK)
        self._bad_streak += 1
        if self._bad_streak >= 4:
            return Check(BROKEN, f"finger={o.finger:.4f} outside held range in {st}")
        return Check(UNKNOWN, f"finger={o.finger:.4f} transient in {st}")

    def resolve(self, window):
        return Resolution(True, "regrasp", "evidence:peg_dropped")

    def best_guess(self, window):
        return Resolution(True, "regrasp", "best_guess:regrasp")


class InsertPegField:
    """Staged COMPASS2 task field for InsertPeg."""

    def __init__(self, ctx, plan: DemoPlan, scene, target_peg, box_obj, vlm_used: bool = False):
        self.ctx = ctx
        self.ep = ctx.episode
        self.log = ctx.log
        self.plan = plan
        self.scene = scene
        self.target_peg = target_peg
        self.box_obj = box_obj
        self.vlm_used = vlm_used

        self.orig_home_quat = self.ep.home_quat.copy()
        self.ep.restore_orientation = True

        self.stage_name = "approach_grasp"
        self._changed = True
        self._stage_step = 0
        self._grasp_hold = 0
        self._grasp_contact_p = None
        self._grasp_contact_rpy = None
        self._contact_fallback_done = False
        self._insert_steps = 0
        self._insert_hist_p = []
        self._insert_probe_idx = 0
        self._insert_retract_to = None
        self._insert_wp_idx = 0
        # Lateral direction perpendicular to slide_dir in XY
        self.lat_dir = np.array([-plan.slide_dir[1], plan.slide_dir[0]], dtype=float)
        # Deterministic micro-offset probes (dz, d_lat) in metres if peg catches on hole rim
        self._insert_probes = [
            (0.0, 0.0),
            (0.005, 0.0), (-0.005, 0.0),
            (0.0, 0.005), (0.0, -0.005),
            (0.005, 0.005), (0.005, -0.005),
            (-0.005, 0.005), (-0.005, -0.005),
            (0.010, 0.0), (-0.010, 0.0),
            (0.0, 0.010), (0.0, -0.010),
        ]

        # Active (possibly grasp-offset-compensated) insertion targets
        self.lift_xy = plan.grasp_p[:2].copy()
        self.base_insert_path = plan.insert_path.copy()
        self.cur_insert_path = self.base_insert_path.copy()
        self.base_pre_p = self.base_insert_path[0].copy()
        self.base_end_p = self.base_insert_path[-1].copy()
        self.cur_pre_p = self.base_pre_p.copy()
        self.cur_end_p = self.base_end_p.copy()
        self.cur_insert_quat = plan.insert_quat.copy()

        self.retry = FailureCounter(reperceive_after=2, give_up_after=4, log=ctx.log)
        self.monitor = PremiseMonitor(
            [PegHeldPremise(self)],
            step_limit=ctx.step_limit,
            reserve=int(ctx.opts.get("reserve_steps", 160)),
            rebuild=None,
            on_resolved=self._on_premise_resolved,
            log=ctx.log,
            trace=ctx.trace,
        )

        self.non_target_bumps = self._build_bumps()
        self._set_stage("approach_grasp")

    def _build_bumps(self) -> list[Bump]:
        bumps = []
        if self.scene is None:
            return bumps
        for o in self.scene.objects:
            if self.target_peg is not None and o.id == self.target_peg.id:
                continue
            d = float(np.linalg.norm(np.asarray(o.xy[:2]) - self.plan.grasp_p[:2]))
            if d < 0.065:
                continue
            rx = max(0.025, 0.5 * o.length) + 0.015
            ry = max(0.025, 0.5 * o.width) + 0.015
            rz = max(0.025, 0.5 * o.top) + 0.020
            bumps.append(Bump(f"obj_{o.id}", np.array([o.xy[0], o.xy[1], 0.5 * o.top]), np.array([rx, ry, rz])))
        return bumps

    def _set_stage(self, name: str):
        self.stage_name = name
        self._changed = True
        self._stage_step = 0
        if name in ("approach_grasp", "grasp", "lift"):
            self.ep.home_quat = self.plan.grasp_quat.copy()
        elif name in ("transit", "descend_insert", "insert", "insert_policy"):
            self.ep.home_quat = self.cur_insert_quat.copy()
        if name == "grasp":
            self._grasp_hold = 0
            self._grasp_contact_p = None
            self._grasp_contact_rpy = None
            self._contact_fallback_done = False
        if name == "insert":
            self._insert_steps = 0
            self._insert_hist_p = []
            self._insert_probe_idx = 0
            self._insert_retract_to = None
            self._insert_wp_idx = 0
        self._cur_stage = self._make_stage(name)

    def _make_stage(self, name: str) -> Stage:
        gp = self.plan.grasp_p
        if name == "approach_grasp":
            goal = np.array([gp[0], gp[1], 0.13])
            return Stage(
                "approach_grasp",
                goal,
                [0.02, 0.02, 0.02],
                Workspace(goal, 0.0, -1.0),
                list(self.non_target_bumps),
                prompt=self.ctx.instruction,
                gripper=1.0,
                transit_z=self.plan.lift_z,
            )
        if name == "grasp":
            goal = np.array([gp[0], gp[1], max(0.008, gp[2])])
            return Stage(
                "grasp",
                goal,
                [0.015, 0.015, 0.015],
                Workspace(goal, 0.045, 0.16, guard=0.15),
                list(self.non_target_bumps),
                prompt=self.ctx.instruction,
                gripper=1.0,
                transit_z=self.plan.lift_z,
                floor_z=0.006,
            )
        if name == "lift":
            goal = np.array([self.lift_xy[0], self.lift_xy[1], self.plan.lift_z])
            return Stage(
                "lift",
                goal,
                [0.02, 0.02, 0.02],
                Workspace(goal, 0.0, -1.0),
                [],
                prompt=self.ctx.instruction,
                gripper=-1.0,
                transit_z=self.plan.lift_z,
            )
        if name == "transit":
            goal = np.array([self.cur_pre_p[0], self.cur_pre_p[1], self.plan.lift_z])
            return Stage(
                "transit",
                goal,
                [0.02, 0.02, 0.02],
                Workspace(goal, 0.0, -1.0),
                [],
                prompt=self.ctx.instruction,
                gripper=-1.0,
                transit_z=self.plan.lift_z,
            )
        if name == "descend_insert":
            goal = self.cur_pre_p.copy()
            return Stage(
                "descend_insert",
                goal,
                [0.015, 0.015, 0.015],
                Workspace(goal, 0.0, -1.0),
                [],
                prompt=self.ctx.instruction,
                gripper=-1.0,
                transit_z=self.plan.lift_z,
                floor_z=0.015,
            )
        if name == "insert":
            goal = self.cur_end_p.copy()
            return Stage(
                "insert",
                goal,
                [0.015, 0.015, 0.015],
                Workspace(goal, 0.0, -1.0),
                [],
                prompt=self.ctx.instruction,
                gripper=-1.0,
                transit_z=self.plan.lift_z,
                floor_z=0.015,
            )
        # insert_policy
        goal = self.cur_end_p.copy()
        return Stage(
            "insert_policy",
            goal,
            [0.02, 0.02, 0.02],
            Workspace(goal, 0.10, 0.14),
            [],
            prompt=self.ctx.instruction,
            gripper=-1.0,
            transit_z=self.plan.lift_z,
            floor_z=0.015,
        )

    def _on_premise_resolved(self, name: str, r: Resolution):
        if name == "peg_held" and r.value == "regrasp":
            act = self.retry.fail("grasp", approach=self.stage_name, why="peg_lost")
            if act != "give_up":
                self.base_insert_path = self.plan.insert_path.copy()
                self.cur_insert_path = self.base_insert_path.copy()
                self.base_pre_p = self.base_insert_path[0].copy()
                self.base_end_p = self.base_insert_path[-1].copy()
                self.cur_pre_p = self.base_pre_p.copy()
                self.cur_end_p = self.base_end_p.copy()
                self.cur_insert_quat = self.plan.insert_quat.copy()
                self._set_stage("approach_grasp")

    def _apply_insert_probe(self, idx: int):
        dz, dlat = self._insert_probes[idx]
        self.cur_insert_path = self.base_insert_path.copy()
        self.cur_insert_path[:, :2] += dlat * self.lat_dir[None]
        self.cur_insert_path[:, 2] = np.maximum(0.020, self.base_insert_path[:, 2] + dz)
        self.cur_pre_p = self.cur_insert_path[0].copy()
        self.cur_end_p = self.cur_insert_path[-1].copy()
        self._insert_wp_idx = 0
        self._cur_stage = self._make_stage(self.stage_name)

    def _compensate_grasp_offset(self, grasp_p_act, grasp_rpy_act):
        """Compensate grasp xyz/yaw offset relative to the demo grasp pose."""
        dp_xy = np.asarray(grasp_p_act[:2], dtype=float) - self.plan.grasp_p[:2]
        dp_z = float(np.clip(float(grasp_p_act[2]) - float(self.plan.grasp_p[2]), -0.015, 0.025))
        dyaw_grasp = _wrap_pi(float(grasp_rpy_act[2]) - self.plan.grasp_yaw)
        self.base_insert_path = self.plan.insert_path.copy()
        self.base_insert_path[:, 2] = np.maximum(0.022, self.base_insert_path[:, 2] + dp_z)
        if float(np.linalg.norm(dp_xy)) < 0.035 and abs(dyaw_grasp) < math.radians(20.0):
            rot_ang = _wrap_pi(self.plan.insert_yaw - self.plan.grasp_yaw)
            c, s = math.cos(rot_ang), math.sin(rot_ang)
            R = np.array([[c, -s], [s, c]])
            shift_xy = R @ dp_xy
            self.base_insert_path[:, :2] += shift_xy[None]
            if abs(dyaw_grasp) > math.radians(1.5):
                self.cur_insert_quat = _quat_mul(_quat_from_z_rot(dyaw_grasp), self.plan.insert_quat)
                self.cur_insert_quat /= np.linalg.norm(self.cur_insert_quat)
            else:
                self.cur_insert_quat = self.plan.insert_quat.copy()
            if self.log:
                self.log(
                    f"  grasp offset dp=({dp_xy[0]:+.4f},{dp_xy[1]:+.4f},{dp_z:+.4f}) dyaw={math.degrees(dyaw_grasp):+.1f}deg "
                    f"-> shift=({shift_xy[0]:+.4f},{shift_xy[1]:+.4f}) z_hole={self.base_insert_path[0,2]:.4f}"
                )
        else:
            self.cur_insert_quat = self.plan.insert_quat.copy()
        self.cur_insert_path = self.base_insert_path.copy()
        self.base_pre_p = self.base_insert_path[0].copy()
        self.base_end_p = self.base_insert_path[-1].copy()
        self.cur_pre_p = self.base_pre_p.copy()
        self.cur_end_p = self.base_end_p.copy()

    # ---- runtime interface
    def stage(self) -> Stage:
        return self._cur_stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def gripper(self, o, cmd: float) -> float:
        if self.stage_name in ("lift", "transit", "descend_insert", "insert", "insert_policy"):
            return -1.0
        if self.stage_name == "approach_grasp":
            return 1.0
        # Prevent premature high-z closing during grasp so the peg is gripped solidly on its body
        if self.stage_name == "grasp" and not self._contact_fallback_done:
            if float(o.p[2]) > float(self.plan.grasp_p[2]) + 0.005:
                return 1.0
        return cmd

    def forced_plan(self, o):
        st = self.stage_name
        q_now = self.ep.kin.fk_pose(o.q)[1]

        if st == "approach_grasp":
            pts, _ = correction_path(self._cur_stage, o.p, 16, max_step=0.012, budget=0.20)
            return {"name": "approach_grasp", "points": pts, "grippers": [1.0] * len(pts)}

        if st == "grasp":
            # Policy executes contact grasping inside W_k. Only fall back after stall.
            if self._stage_step >= 50 and not self._contact_fallback_done:
                self._contact_fallback_done = True
                gp = self.plan.grasp_p
                target_g = np.array([gp[0], gp[1], max(0.008, gp[2])])
                p2 = _linear_points(o.p, target_g, step=0.008, max_pts=16)
                hold = np.repeat(p2[-1][None], 12, axis=0)
                pts = np.vstack([p2, hold])
                grips = [1.0] * len(p2) + [-1.0] * len(hold)
                return {"name": "contact: grasp peg fallback", "points": pts, "grippers": grips}
            return None

        if st == "lift":
            pts = _linear_points(o.p, self._cur_stage.goal, step=0.010, max_pts=16)
            return {"name": "lift peg", "points": pts, "grippers": [-1.0] * len(pts)}

        if st == "transit":
            goal = self._cur_stage.goal
            dist = float(np.linalg.norm(o.p - goal))
            ang = _quat_angle(q_now, self.cur_insert_quat)
            if dist > 0.012:
                pts = _linear_points(o.p, goal, step=0.012, max_pts=16)
            else:
                n_rot = min(16, max(4, int(math.ceil(ang / math.radians(1.8)))))
                pts = np.repeat(goal[None], n_rot, axis=0)
            return {"name": "transit to pre-insert", "points": pts, "grippers": [-1.0] * len(pts)}

        if st == "descend_insert":
            pts = _linear_points(o.p, self._cur_stage.goal, step=0.008, max_pts=16)
            return {"name": "descend to hole height", "points": pts, "grippers": [-1.0] * len(pts)}

        if st == "insert":
            if self._insert_retract_to is not None:
                back = o.p.copy()
                back[:2] = o.p[:2] - 0.030 * self.plan.slide_dir
                p1 = _linear_points(o.p, back, step=0.010, max_pts=6)
                p2 = _linear_points(p1[-1], self._insert_retract_to, step=0.008, max_pts=10)
                pts = np.vstack([p1, p2])
                self._insert_retract_to = None
                return {"name": f"insert probe {self._insert_probe_idx} realign", "points": pts, "grippers": [-1.0] * len(pts)}
            # Follow dense resampled cur_insert_path smoothly with monotonic progress
            dense = _resample_polyline(self.cur_insert_path, step=0.006, overshoot_dir=self.plan.slide_dir, overshoot_m=0.015)
            # Find closest point at or ahead of current cursor
            lo = min(self._insert_wp_idx, len(dense) - 1)
            dists = np.linalg.norm(dense[lo:, :2] - o.p[:2], axis=1)
            k = lo + int(np.argmin(dists))
            self._insert_wp_idx = k
            if k + 1 < len(dense):
                pts_arr = dense[k + 1 : k + 17]
                if len(pts_arr) < 8:
                    pad = np.repeat(dense[-1][None], 8 - len(pts_arr), axis=0)
                    pts_arr = np.vstack([pts_arr, pad])
            else:
                pts_arr = np.repeat(dense[-1][None], 8, axis=0)
            return {"name": "insert peg slide", "points": pts_arr, "grippers": [-1.0] * len(pts_arr)}

        return None

    def update(self, o):
        ev = []
        self._stage_step += 1
        self.monitor.update(o, o.step)
        q_now = self.ep.kin.fk_pose(o.q)[1]

        if self.stage_name == "approach_grasp":
            dist = float(np.linalg.norm(o.p - self._cur_stage.goal))
            ang = _quat_angle(q_now, self.plan.grasp_quat)
            if (dist < 0.018 and ang < math.radians(4.5)) or self._stage_step > 90:
                self._set_stage("grasp")
                ev.append(f"approach_grasp -> grasp (dist={dist:.3f}, ang={math.degrees(ang):.1f}deg)")

        elif self.stage_name == "grasp":
            if 0.0025 < float(o.finger) < 0.032 and o.p[2] < 0.06:
                if self._grasp_hold == 0:
                    self._grasp_contact_p = o.p.copy()
                    self._grasp_contact_rpy = o.rpy.copy()
                self._grasp_hold += 1
            else:
                self._grasp_hold = 0
                self._grasp_contact_p = None
                self._grasp_contact_rpy = None
            if self._grasp_hold >= 3:
                gp_act = self._grasp_contact_p if self._grasp_contact_p is not None else o.p
                rpy_act = self._grasp_contact_rpy if self._grasp_contact_rpy is not None else o.rpy
                self.lift_xy = o.p[:2].copy()
                self._compensate_grasp_offset(gp_act, rpy_act)
                self._set_stage("lift")
                ev.append(f"grasp -> lift (finger={o.finger:.4f}, contact_p={np.round(gp_act, 3).tolist()})")
            elif self._contact_fallback_done and self._stage_step >= 90:
                # Contact fallback finished without holding peg; retry
                act = self.retry.fail("grasp", approach="fallback", why=f"finger={o.finger:.4f}")
                if act != "give_up":
                    self._set_stage("approach_grasp")
                    ev.append(f"grasp fallback missed (finger={o.finger:.4f}) -> retry approach_grasp")

        elif self.stage_name == "lift":
            if o.p[2] >= self.plan.lift_z - 0.022 or self._stage_step > 45:
                self._set_stage("transit")
                ev.append(f"lift -> transit (z={o.p[2]:.3f}, finger={o.finger:.4f})")

        elif self.stage_name == "transit":
            dist = float(np.linalg.norm(o.p - self._cur_stage.goal))
            ang = _quat_angle(q_now, self.cur_insert_quat)
            if (dist < 0.016 and ang < math.radians(3.5)) or self._stage_step > 120:
                self._set_stage("descend_insert")
                ev.append(f"transit -> descend_insert (dist={dist:.3f}, ang={math.degrees(ang):.1f}deg)")

        elif self.stage_name == "descend_insert":
            dxy = float(np.linalg.norm(o.p[:2] - self._cur_stage.goal[:2]))
            dz = abs(float(o.p[2] - self._cur_stage.goal[2]))
            ang = _quat_angle(q_now, self.cur_insert_quat)
            if (dxy < 0.008 and dz < 0.004 and ang < math.radians(3.5)) or self._stage_step > 65:
                self._set_stage("insert")
                ev.append(f"descend_insert -> insert (dxy={dxy:.4f}, dz={dz:.4f}, z={o.p[2]:.4f})")

        elif self.stage_name == "insert":
            self._insert_steps += 1
            self._insert_hist_p.append(o.p.copy())
            dist_end = float(np.linalg.norm(o.p[:2] - self.cur_end_p[:2]))
            # Detect stall against box face (less than 3 mm motion over 16 steps)
            stalled = (
                len(self._insert_hist_p) >= 22
                and float(np.linalg.norm(o.p[:2] - self._insert_hist_p[-16][:2])) < 0.003
            )
            if stalled:
                if self._insert_probe_idx + 1 < len(self._insert_probes):
                    self._insert_probe_idx += 1
                    self._apply_insert_probe(self._insert_probe_idx)
                    # Retract to 4.5 cm before cur_end_p (or cur_pre_p) with new offset
                    retract_p = self.cur_end_p.copy()
                    retract_p[:2] = self.cur_end_p[:2] - min(
                        0.065, float(np.linalg.norm(self.cur_end_p[:2] - self.cur_pre_p[:2]))
                    ) * self.plan.slide_dir
                    self._insert_retract_to = retract_p
                    self._insert_hist_p = []
                    self._changed = True
                    dz, dlat = self._insert_probes[self._insert_probe_idx]
                    ev.append(
                        f"insert stalled (dist_end={dist_end:.3f}) -> probe #{self._insert_probe_idx} "
                        f"dz={dz*1000:+.0f}mm dlat={dlat*1000:+.0f}mm"
                    )
                else:
                    self._set_stage("insert_policy")
                    ev.append(f"insert probes exhausted (dist_end={dist_end:.3f}) -> insert_policy")
            elif self._insert_steps > 420:
                self._set_stage("insert_policy")
                ev.append(f"insert timeout (dist_end={dist_end:.3f}) -> insert_policy")

        return ev

    def ledger(self) -> dict:
        return {
            "stage": self.stage_name,
            "vlm_used": self.vlm_used,
            "grasp_p": self.plan.grasp_p.round(4).tolist(),
            "pre_p": self.cur_pre_p.round(4).tolist(),
            "end_p": self.cur_end_p.round(4).tolist(),
            "retry": self.retry.summary(),
            "premises": self.monitor.ledger(),
        }


def build_plus(ctx):
    """Build InsertPegField from conditioning video + reset RGB-D observation."""
    ep = ctx.episode
    demo_path = ctx.dump / "demo.npz"
    if not demo_path.exists():
        raise RuntimeError("demo.npz missing in dump")
    demo = np.load(demo_path)
    n_vid = int(ctx.video_len) if ctx.video_len else max(1, len(demo["eef"]) - 1)
    plan = extract_demo_plan(demo, n_vid, ep.kin.fk_pose, ep.home_quat)

    # Geometry-first perception on reset frame
    fr = frame_from_obs(ep.obs, "front")
    scene = detect(fr)
    boxes = [o for o in scene.objects if o.top > 0.055 and o.area > 0.004]
    pegs = [o for o in scene.objects if o.top <= 0.055 and o.area > 0.0005]

    box_obj = min(boxes, key=lambda o: float(np.linalg.norm(np.asarray(o.xy[:2]) - plan.end_p[:2]))) if boxes else None
    target_peg = min(pegs, key=lambda o: float(np.linalg.norm(np.asarray(o.xy[:2]) - plan.grasp_p[:2]))) if pegs else None

    dist_peg = float(np.linalg.norm(np.asarray(target_peg.xy[:2]) - plan.grasp_p[:2])) if target_peg else 9.9
    dist_any = min(
        (float(np.linalg.norm(np.asarray(o.xy[:2]) - plan.grasp_p[:2])) for o in scene.objects),
        default=9.9,
    )
    dist_box = float(np.linalg.norm(np.asarray(box_obj.xy[:2]) - plan.end_p[:2])) if box_obj else 9.9
    slide_len = float(np.linalg.norm(plan.end_p[:2] - plan.pre_p[:2]))

    ok, why = all_ok(
        count_plausible(len(scene.objects), lo=2, hi=8, what="objects"),
        count_plausible(len(boxes), lo=1, hi=2, what="box"),
        (dist_any < 0.12, [] if dist_any < 0.12 else [f"no object near demo grasp ({dist_any:.3f} m)"]),
        (dist_box < 0.18, [] if dist_box < 0.18 else [f"box far from demo insert ({dist_box:.3f} m)"]),
        (plan.lift_z > 0.14 and slide_len > 0.03, [] if (plan.lift_z > 0.14 and slide_len > 0.03)
         else [f"demo kinematics unusual (lift_z={plan.lift_z:.3f}, slide={slide_len:.3f})"]),
    )

    vlm_used = False
    if not ok and pegs:
        ctx.log(f"ip_plus: evidence check uncertain ({why}); calling AnswerSheet fallback")
        sheet = AnswerSheet(max_calls=ctx.max_calls, log=ctx.log)
        vid_rgb = demo["rgb"]
        k_frames = [("before grasp", vid_rgb[max(0, plan.t_grasp - 10)]), ("at grasp", vid_rgb[plan.t_grasp])]
        hint = f"geometry nearest peg id={target_peg.id if target_peg else None}"
        ans = sheet.ask(
            "Which numbered peg was grasped in the conditioning video?",
            candidates=pegs,
            current=ep.obs.rgb,
            keys=k_frames,
            hint=hint,
            n_answers=1,
        )
        vlm_used = True
        ctx.calls.extend(sheet.calls)
        if ans.ok and ans.ids:
            chosen = next((p for p in pegs if p.id == ans.ids[0]), None)
            if chosen is not None:
                target_peg = chosen
                # Shift grasp_p if the chosen peg moved significantly
                if float(np.linalg.norm(np.asarray(chosen.xy[:2]) - plan.grasp_p[:2])) > 0.08:
                    plan.grasp_p[:2] = np.asarray(chosen.xy[:2], dtype=float)
    else:
        ctx.log(
            f"ip_plus: evidence OK (0 VLM calls): {len(pegs)} pegs, {len(boxes)} box, "
            f"dist_peg={dist_peg:.3f}m, dist_box={dist_box:.3f}m, "
            f"grasp={plan.grasp_p.round(3).tolist()}, pre={plan.pre_p.round(3).tolist()}, end={plan.end_p.round(3).tolist()}"
        )

    return InsertPegField(ctx, plan, scene, target_peg, box_obj, vlm_used=vlm_used)
