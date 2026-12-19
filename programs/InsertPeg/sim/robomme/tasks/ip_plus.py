"""COMPASS2 Tier-1 (zero-VLM) task field for RoboMME `InsertPeg`.

Architecture:
  1. Conditioning-video memory compilation (`compile_insert_peg_memory`):
     Extracts the exact demonstrated grasp pose (target peg end XY, Z, yaw/joints),
     held-peg finger width, lift height, clean pre-insert pose (XY, Z, yaw/joints
     prior to box contact), and insertion endpoint/direction from `demo.npz`, and
     cross-checks scene geometry (box + peg presence + non-target bumps) from
     `plus_geo.detect` on the reset RGB-D frame. Zero VLM calls.
  2. Stage machine (`InsertPegField`):
     - `approach_peg`: transit to above the target peg end while aligning the wrist
       to `grasp_quat` (avoiding the box and non-target pegs).
     - `grasp_peg`: hands contact grasping to frozen `pi0.5` inside a tight cylinder
       `W_k` around the target peg end (`r=0.042 m`), with empty-close and hover-timeout
       recovery via `FailureCounter` and a precision contact-grasp fallback.
     - `lift_peg`: locks gripper closed (`-1.0`), lifts vertically to transit height
       (`0.195 m`), and verifies the peg is still held (re-grasps if slipped).
     - `align_pre_insert`: applies exact rigid-body grasp-offset compensation
       (`T_vid(ins) * T_vid(grasp)^-1 * T_act(grasp)`), rotates at transit height to
       the compensated `insert_quat`, and descends vertically to the pre-insert pose.
     - `insert_peg`: slides smoothly along the hole axis into the box; if not yet
       terminated, alternates `pi0.5` local visual servoing inside a tight insertion
       `W_k` with small systematic lateral/Z retry offsets via `FailureCounter`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field as dc_field
from pathlib import Path

import numpy as np

from field import Bump, Stage, Workspace
from tasks import plus_geo
from tasks.plus_retry import FailureCounter
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="InsertPeg",
    build_plus="tasks.ip_plus:build_plus",
    robot="gripper",
    skill=None,
    opts={"max_model_calls": 0},
)

# ---------------------------------------------------------------------------
# Quaternion & rigid-body helpers (world/base frame, wxyz convention)
# ---------------------------------------------------------------------------
def _q_norm(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=float).ravel()[:4]
    n = float(np.linalg.norm(q))
    return q / n if n > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0])


def _q_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return _q_norm(
        np.array(
            [
                w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            ]
        )
    )


def _q_rot_z(angle_rad: float) -> np.ndarray:
    h = 0.5 * float(angle_rad)
    return np.array([math.cos(h), 0.0, 0.0, math.sin(h)])


def _q_angle_deg(q1: np.ndarray, q2: np.ndarray) -> float:
    d = min(1.0, abs(float(np.dot(_q_norm(q1), _q_norm(q2)))))
    return math.degrees(2.0 * math.acos(d))


def _wrap_pi(a: float) -> float:
    return float((a + math.pi) % (2.0 * math.pi) - math.pi)


def _rot2d(angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[c, -s], [s, c]], dtype=float)


def _linear_segment(p0: np.ndarray, p1: np.ndarray, step_m: float = 0.008, min_steps: int = 2) -> list[np.ndarray]:
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    dist = float(np.linalg.norm(p1 - p0))
    n = max(int(math.ceil(dist / max(step_m, 1e-4))), int(min_steps))
    return [p0 + (p1 - p0) * (k / n) for k in range(1, n + 1)]


# ---------------------------------------------------------------------------
# Conditioning-video memory & scene compilation (0 VLM calls)
# ---------------------------------------------------------------------------
@dataclass
class InsertPegMemory:
    p_grasp: np.ndarray              # (3,) world TCP at grasp
    rpy_grasp: np.ndarray            # (3,) world RPY at grasp
    q_grasp: np.ndarray              # (7,) joints at grasp
    p_pre: np.ndarray                # (3,) clean pre-insert TCP (at z_ins)
    rpy_pre: np.ndarray              # (3,) clean pre-insert RPY
    q_pre: np.ndarray                # (7,) joints at clean pre-insert
    p_insert: np.ndarray             # (3,) insertion target TCP (at z_ins)
    u_insert: np.ndarray             # (2,) unit horizontal insertion direction
    z_lift: float                    # transit height (m)
    z_ins: float                     # clean horizontal insertion height (m)
    f_hold: float                    # expected finger opening when holding peg (m)
    grasp_idx: int
    peak_idx: int
    pre_idx: int
    end_idx: int
    home_yaw: float                  # initial yaw at video frame 0
    box_xy: np.ndarray | None = None
    box_top: float = 0.085
    other_pegs_xy: list = dc_field(default_factory=list)
    peg_verified: bool = False
    box_verified: bool = False


def compile_insert_peg_memory(
    eef: np.ndarray,
    gripper: np.ndarray,
    joints: np.ndarray | None = None,
    reset_frame: plus_geo.Frame | None = None,
    n_video: int | None = None,
) -> InsertPegMemory:
    """Compile explicit episode-scoped memory from conditioning video kinematics + reset RGB-D."""
    eef = np.asarray(eef, dtype=float)
    gripper = np.asarray(gripper, dtype=float)
    if n_video is not None and n_video > 0:
        eef = eef[:n_video]
        gripper = gripper[:n_video]
        if joints is not None:
            joints = np.asarray(joints, dtype=float)[:n_video]
    elif joints is not None:
        joints = np.asarray(joints, dtype=float)

    if len(eef) < 10:
        raise ValueError(f"conditioning video too short ({len(eef)} frames)")

    f = gripper[:, 0] if gripper.ndim >= 2 else gripper.ravel()
    finite_eef = np.all(np.isfinite(eef[:, :3]), axis=1)
    if not finite_eef.any():
        raise ValueError("conditioning video has no finite EEF poses")

    # 1. Grasp & insertion end indices from finger closing
    closed = np.nonzero((f < 0.032) & finite_eef)[0]
    if len(closed) < 3:
        # Fallback: lowest Z point in the first half of the video
        half = max(10, len(eef) // 2)
        g_i = int(np.nanargmin(eef[:half, 2]))
        r_i = len(eef) - 1
    else:
        g_i = int(closed[0])
        r_i = int(closed[-1])

    # 2. Peak lift between grasp and insertion end
    seg_z = eef[g_i : r_i + 1, 2]
    pk_i = g_i + int(np.nanargmax(seg_z))
    z_lift = float(np.clip(max(float(eef[pk_i, 2]), 0.190), 0.180, 0.230))

    # 3. Clean pre-insert pose after peak lift (before horizontal insertion & box contact)
    after_z = eef[pk_i : r_i + 1, 2]
    low_z_vals = after_z[after_z < 0.070]
    z_ins = float(np.quantile(low_z_vals, 0.35)) if len(low_z_vals) >= 3 else float(np.nanmin(after_z))
    settled = np.nonzero(after_z <= z_ins + 0.008)[0]
    pre_i = pk_i + int(settled[0]) if len(settled) else max(pk_i, r_i - 10)

    p_grasp = eef[g_i, :3].copy()
    rpy_grasp = eef[g_i, 3:6].copy() if eef.shape[1] >= 6 else np.array([-math.pi, 0.0, 0.0])
    p_pre = np.array([eef[pre_i, 0], eef[pre_i, 1], z_ins], dtype=float)
    rpy_pre = eef[pre_i, 3:6].copy() if eef.shape[1] >= 6 else np.array([-math.pi, 0.0, 0.0])
    p_insert = np.array([eef[r_i, 0], eef[r_i, 1], z_ins], dtype=float)

    ins_vec = p_insert[:2] - p_pre[:2]
    ins_norm = float(np.linalg.norm(ins_vec))
    if ins_norm > 1e-4:
        u_insert = ins_vec / ins_norm
    else:
        # Fallback direction from yaw if pre and insert coincide
        u_insert = np.array([math.cos(rpy_pre[2]), math.sin(rpy_pre[2])], dtype=float)

    # Expected held-peg finger width (measured during transport, away from grasp/insert transients)
    mid_lo = min(r_i, g_i + 5)
    mid_hi = max(mid_lo + 1, min(r_i - 5, g_i + 45))
    f_hold = float(np.nanmedian(f[mid_lo:mid_hi])) if mid_hi > mid_lo else 0.0088
    if not (0.004 < f_hold < 0.025):
        f_hold = 0.0088

    q_grasp = joints[g_i, :7].copy() if (joints is not None and len(joints) > g_i) else np.full(7, np.nan)
    q_pre = joints[pre_i, :7].copy() if (joints is not None and len(joints) > pre_i) else np.full(7, np.nan)
    home_yaw = float(eef[0, 5]) if eef.shape[1] >= 6 and np.isfinite(eef[0, 5]) else 0.0

    # 4. Reset-frame RGB-D scene perception (box + non-target pegs + target peg verification)
    box_xy = None
    box_top = 0.085
    other_pegs_xy = []
    peg_verified = False
    box_verified = False
    if reset_frame is not None:
        sc = plus_geo.detect(reset_frame)
        if sc.objects:
            box = max(sc.objects, key=lambda o: o.top)
            if 0.060 <= box.top <= 0.115:
                box_xy = np.asarray(box.xy, dtype=float)
                box_top = float(box.top)
                box_verified = True
            for o in sc.objects:
                if box_verified and o is box:
                    continue
                oxy = np.asarray(o.xy, dtype=float)
                if float(np.linalg.norm(oxy - p_grasp[:2])) > 0.065:
                    other_pegs_xy.append(oxy)
        if sc.heightmap is not None:
            x0, y0 = plus_geo.DEFAULTS["x_range"][0], plus_geo.DEFAULTS["y_range"][0]
            c = plus_geo.DEFAULTS["cell"]
            ix = int(round((p_grasp[0] - x0) / c))
            iy = int(round((p_grasp[1] - y0) / c))
            nx, ny = sc.heightmap.shape
            patch = sc.heightmap[max(0, ix - 3) : min(nx, ix + 4), max(0, iy - 3) : min(ny, iy + 4)]
            if patch.size and float(patch.max()) >= 0.012:
                peg_verified = True

    return InsertPegMemory(
        p_grasp=p_grasp,
        rpy_grasp=rpy_grasp,
        q_grasp=q_grasp,
        p_pre=p_pre,
        rpy_pre=rpy_pre,
        q_pre=q_pre,
        p_insert=p_insert,
        u_insert=u_insert,
        z_lift=z_lift,
        z_ins=z_ins,
        f_hold=f_hold,
        grasp_idx=g_i,
        peak_idx=pk_i,
        pre_idx=pre_i,
        end_idx=r_i,
        home_yaw=home_yaw,
        box_xy=box_xy,
        box_top=box_top,
        other_pegs_xy=other_pegs_xy,
        peg_verified=peg_verified,
        box_verified=box_verified,
    )


# ---------------------------------------------------------------------------
# Task field state machine
# ---------------------------------------------------------------------------
class InsertPegField:
    """5-stage COMPASS2 task field for InsertPeg."""

    GRASP_FINGER_MIN = 0.0052
    GRASP_FINGER_MAX = 0.0240
    EMPTY_FINGER_MAX = 0.0048

    def __init__(self, ctx, mem: InsertPegMemory):
        self.ctx = ctx
        self.mem = mem
        self.log = ctx.log
        self.ep = ctx.episode

        # Compute exact target quaternions in the robot base frame
        self._init_home_quat = (
            np.asarray(self.ep.home_quat, dtype=float).copy()
            if (self.ep is not None and getattr(self.ep, "home_quat", None) is not None)
            else np.array([0.0, 1.0, 0.0, 0.0], dtype=float)
        )
        self.grasp_quat = self._resolve_quat(mem.q_grasp, mem.rpy_grasp[2])
        self.insert_quat = self._resolve_quat(mem.q_pre, mem.rpy_pre[2])
        self._active_quat = self.grasp_quat.copy()

        # Runtime state
        self.phase = "approach_peg"
        self._changed = True
        self._phase_steps = 0
        self._grasp_confirm = 0
        self._empty_close = 0
        self._drop_confirm = 0
        self._did_approach_plan = False
        self._did_lift_plan = False
        self._did_align_plan = False
        self._did_insert_plan = False
        self._pending_retract = False
        self._pending_contact_grasp = False
        self._insert_try = 0
        self._insert_policy_steps = 0

        # Actual grasp compensation (updated upon confirmed grasp)
        self._p_grasp_act = mem.p_grasp.copy()
        self._yaw_grasp_act = float(mem.rpy_grasp[2])
        self._p_pre_act = mem.p_pre.copy()
        self._p_ins_act = mem.p_insert.copy()
        self._insert_quat_act = self.insert_quat.copy()

        self.retry = FailureCounter(reperceive_after=2, give_up_after=6, log=self.log)
        self._grasp_offsets = [
            np.array([0.0, 0.0]),
            np.array([0.006, 0.0]),
            np.array([-0.006, 0.0]),
            np.array([0.0, 0.006]),
            np.array([0.0, -0.006]),
        ]
        self._insert_offsets = [
            (0.0, 0.0),
            (0.0, 0.004),
            (0.0, -0.004),
            (0.005, 0.0),
            (-0.005, 0.0),
            (0.005, 0.004),
            (-0.005, 0.004),
        ]

        self._set_orientation(self.grasp_quat)
        self._stage = self._build_stage()

    # ---- orientation helper
    def _resolve_quat(self, q7: np.ndarray, yaw_rad: float) -> np.ndarray:
        kin = getattr(self.ep, "kin", None) if self.ep is not None else None
        if kin is not None and q7 is not None and len(q7) >= 7 and np.all(np.isfinite(q7[:7])):
            try:
                return _q_norm(kin.fk_pose(q7[:7])[1])
            except Exception:  # noqa: BLE001
                pass
        dyaw = _wrap_pi(float(yaw_rad) - self.mem.home_yaw)
        return _q_mul(_q_rot_z(dyaw), self._init_home_quat)

    def _set_orientation(self, quat: np.ndarray):
        self._active_quat = _q_norm(quat)
        if self.ep is not None and hasattr(self.ep, "home_quat"):
            self.ep.home_quat = self._active_quat.copy()
            self.ep.restore_orientation = True

    def _current_quat(self, o) -> np.ndarray:
        kin = getattr(self.ep, "kin", None) if self.ep is not None else None
        if kin is not None and o is not None and getattr(o, "q", None) is not None:
            try:
                return _q_norm(kin.fk_pose(o.q[:7])[1])
            except Exception:  # noqa: BLE001
                pass
        if o is not None and getattr(o, "rpy", None) is not None and len(o.rpy) >= 3:
            dyaw = _wrap_pi(float(o.rpy[2]) - self.mem.home_yaw)
            return _q_mul(_q_rot_z(dyaw), self._init_home_quat)
        return self._active_quat

    # ---- rigid-body grasp compensation
    def _apply_grasp_compensation(self, o):
        """Compensate pre-insert and insert poses for any offset between actual grasp and demo grasp."""
        p_act = np.asarray(o.p, dtype=float)[:3]
        dp = p_act - self.mem.p_grasp
        # Clamp compensation to physically plausible grasp variance
        dp[:2] = np.clip(dp[:2], -0.025, 0.025)
        dp[2] = float(np.clip(dp[2], -0.012, 0.015))

        yaw_act = float(o.rpy[2]) if (getattr(o, "rpy", None) is not None and len(o.rpy) >= 3) else float(self.mem.rpy_grasp[2])
        dyaw = _wrap_pi(yaw_act - float(self.mem.rpy_grasp[2]))
        dyaw = float(np.clip(dyaw, -math.radians(18.0), math.radians(18.0)))

        # Rotate the XY grasp offset by (yaw_insert - yaw_grasp)
        dtheta = _wrap_pi(float(self.mem.rpy_pre[2]) - float(self.mem.rpy_grasp[2]))
        R = _rot2d(dtheta)
        shift_xy = R @ dp[:2]

        self._p_grasp_act = p_act.copy()
        self._yaw_grasp_act = yaw_act
        self._p_pre_act = np.array(
            [self.mem.p_pre[0] + shift_xy[0], self.mem.p_pre[1] + shift_xy[1], max(0.022, self.mem.z_ins + dp[2])],
            dtype=float,
        )
        self._p_ins_act = np.array(
            [self.mem.p_insert[0] + shift_xy[0], self.mem.p_insert[1] + shift_xy[1], max(0.022, self.mem.z_ins + dp[2])],
            dtype=float,
        )
        self._insert_quat_act = _q_mul(_q_rot_z(dyaw), self.insert_quat)

    # ---- non-target bumps
    def _grasp_bumps(self, goal_xy: np.ndarray) -> list[Bump]:
        bumps = []
        if self.mem.box_xy is not None:
            d = float(np.linalg.norm(goal_xy - self.mem.box_xy))
            if d > 0.060:
                hr = min(0.055, max(0.025, d - 0.035))
                bumps.append(
                    Bump(
                        "box",
                        np.array([self.mem.box_xy[0], self.mem.box_xy[1], 0.5 * self.mem.box_top]),
                        np.array([hr, hr, 0.5 * self.mem.box_top + 0.015]),
                    )
                )
        for i, pxy in enumerate(self.mem.other_pegs_xy):
            d = float(np.linalg.norm(goal_xy - pxy))
            if d > 0.065:
                hr = min(0.040, max(0.020, d - 0.035))
                bumps.append(Bump(f"other_peg_{i}", np.array([pxy[0], pxy[1], 0.015]), np.array([hr, hr, 0.030])))
        return bumps

    def _target_grasp_xyz(self) -> np.ndarray:
        off_idx = min(self.retry.count("grasp"), len(self._grasp_offsets) - 1)
        off = self._grasp_offsets[off_idx]
        return np.array([self.mem.p_grasp[0] + off[0], self.mem.p_grasp[1] + off[1], self.mem.p_grasp[2]], dtype=float)

    def _build_stage(self) -> Stage:
        prompt = self.ctx.instruction
        if self.phase == "approach_peg":
            tg = self._target_grasp_xyz()
            g = np.array([tg[0], tg[1], 0.125], dtype=float)
            return Stage(
                "approach_peg",
                g,
                [0.020, 0.020, 0.025],
                Workspace(g, 0.025, 0.150),
                self._grasp_bumps(tg[:2]),
                prompt=prompt,
                gripper=1.0,
                transit_z=self.mem.z_lift,
                floor_z=0.010,
            )
        if self.phase == "grasp_peg":
            tg = self._target_grasp_xyz()
            return Stage(
                "grasp_peg",
                tg,
                [0.015, 0.015, 0.025],
                Workspace(tg, 0.042, 0.145, guard=0.25),
                self._grasp_bumps(tg[:2]),
                prompt=prompt,
                gripper=1.0,
                transit_z=self.mem.z_lift,
                floor_z=0.008,
            )
        if self.phase == "lift_peg":
            g = np.array([self._p_grasp_act[0], self._p_grasp_act[1], self.mem.z_lift], dtype=float)
            return Stage(
                "lift_peg",
                g,
                [0.025, 0.025, 0.025],
                Workspace(g, 0.040, self.mem.z_lift + 0.05),
                [],
                prompt=prompt,
                gripper=-1.0,
                transit_z=self.mem.z_lift,
                floor_z=0.010,
            )
        if self.phase == "align_pre_insert":
            g = self._p_pre_act.copy()
            return Stage(
                "align_pre_insert",
                g,
                [0.018, 0.018, 0.018],
                Workspace(g, 0.030, self.mem.z_lift + 0.05),
                [],
                prompt=prompt,
                gripper=-1.0,
                transit_z=self.mem.z_lift,
                floor_z=0.015,
            )
        # insert_peg
        g = self._p_ins_act.copy()
        return Stage(
            "insert_peg",
            g,
            [0.015, 0.015, 0.015],
            Workspace(g, 0.065, 0.110),
            [],
            prompt=prompt,
            gripper=-1.0,
            transit_z=self.mem.z_lift,
            floor_z=0.015,
        )

    def _enter(self, phase: str) -> str:
        self.phase = phase
        self._phase_steps = 0
        self._grasp_confirm = 0
        self._empty_close = 0
        self._drop_confirm = 0
        self._changed = True
        if phase in ("approach_peg", "grasp_peg", "lift_peg"):
            self._set_orientation(self.grasp_quat)
        else:
            self._set_orientation(self._insert_quat_act)
        if phase == "approach_peg":
            self._did_approach_plan = False
        elif phase == "lift_peg":
            self._did_lift_plan = False
        elif phase == "align_pre_insert":
            self._did_align_plan = False
        elif phase == "insert_peg":
            self._did_insert_plan = False
            self._insert_policy_steps = 0
        self._stage = self._build_stage()
        return f"enter {phase}"

    # ---- runtime interface
    def stage(self) -> Stage:
        return self._stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def gripper(self, o, cmd: float) -> float:
        """Keep gripper open during approach, firmly closed during lift/align/insert."""
        if self.phase == "approach_peg":
            return 1.0
        if self.phase in ("lift_peg", "align_pre_insert", "insert_peg"):
            return -1.0
        return cmd

    def forced_plan(self, o):
        p = np.asarray(o.p, dtype=float)[:3]

        # 1. Transit approach above target peg end (with full yaw alignment)
        if self.phase == "approach_peg" and not self._did_approach_plan:
            self._did_approach_plan = True
            self._set_orientation(self.grasp_quat)
            tg = self._target_grasp_xyz()
            rot_deg = _q_angle_deg(self._current_quat(o), self.grasp_quat)
            min_rot = max(8, int(math.ceil(rot_deg / 1.8)))
            pts = []
            z_safe = max(self.mem.z_lift, float(p[2]))
            if p[2] < 0.14:
                p_up = np.array([p[0], p[1], z_safe])
                pts.extend(_linear_segment(p, p_up, step_m=0.010, min_steps=4))
                cur = p_up
            else:
                cur = p
            p_over = np.array([tg[0], tg[1], max(0.14, min(float(cur[2]), self.mem.z_lift))])
            pts.extend(_linear_segment(cur, p_over, step_m=0.010, min_steps=min_rot))
            p_app = np.array([tg[0], tg[1], 0.120])
            pts.extend(_linear_segment(p_over, p_app, step_m=0.008, min_steps=4))
            return {"name": "approach target peg end", "points": pts, "grippers": [1.0] * len(pts)}

        # 2. Retract after empty close during grasp
        if self.phase == "grasp_peg" and self._pending_retract:
            self._pending_retract = False
            self._set_orientation(self.grasp_quat)
            tg = self._target_grasp_xyz()
            p_up = np.array([p[0], p[1], 0.120])
            p_app = np.array([tg[0], tg[1], 0.120])
            pts = _linear_segment(p, p_up, step_m=0.010, min_steps=6) + _linear_segment(p_up, p_app, step_m=0.008, min_steps=4)
            return {"name": "retract after empty close", "points": pts, "grippers": [1.0] * len(pts)}

        # 3. Precision contact-grasp fallback after hover timeout or repeated empty closes
        if self.phase == "grasp_peg" and self._pending_contact_grasp:
            self._pending_contact_grasp = False
            self._set_orientation(self.grasp_quat)
            tg = self._target_grasp_xyz()
            rot_deg = _q_angle_deg(self._current_quat(o), self.grasp_quat)
            min_rot = max(4, int(math.ceil(rot_deg / 1.8)))
            p_hi = np.array([tg[0], tg[1], max(0.08, float(p[2]))])
            p_lo = np.array([tg[0], tg[1], max(0.008, float(tg[2]))])
            seg1 = _linear_segment(p, p_hi, step_m=0.008, min_steps=min_rot)
            seg2 = _linear_segment(p_hi, p_lo, step_m=0.005, min_steps=10)
            seg3 = [p_lo.copy() for _ in range(12)]
            pts = seg1 + seg2 + seg3
            grips = [1.0] * (len(seg1) + len(seg2)) + [-1.0] * len(seg3)
            return {"name": "contact: descend and close on target peg end", "points": pts, "grippers": grips}

        # 4. Vertical lift to transit height
        if self.phase == "lift_peg" and not self._did_lift_plan:
            self._did_lift_plan = True
            self._set_orientation(self.grasp_quat)
            p_top = np.array([p[0], p[1], self.mem.z_lift], dtype=float)
            pts = _linear_segment(p, p_top, step_m=0.007, min_steps=18)
            return {"name": "lift peg to transit height", "points": pts, "grippers": [-1.0] * len(pts)}

        # 5. High-altitude transit + full yaw rotation + vertical descent to pre-insert
        if self.phase == "align_pre_insert" and not self._did_align_plan:
            self._did_align_plan = True
            self._set_orientation(self._insert_quat_act)
            rot_deg = _q_angle_deg(self._current_quat(o), self._insert_quat_act)
            min_rot = max(10, int(math.ceil(rot_deg / 1.8)))
            z_tr = max(self.mem.z_lift, float(p[2]))
            p_hi0 = np.array([p[0], p[1], z_tr])
            p_hi1 = np.array([self._p_pre_act[0], self._p_pre_act[1], z_tr])
            p_pre = self._p_pre_act.copy()
            pts = []
            if z_tr - float(p[2]) > 0.01:
                pts.extend(_linear_segment(p, p_hi0, step_m=0.008, min_steps=4))
            else:
                p_hi0 = p
            pts.extend(_linear_segment(p_hi0, p_hi1, step_m=0.008, min_steps=min_rot))
            pts.extend(_linear_segment(p_hi1, p_pre, step_m=0.006, min_steps=16))
            return {"name": "transit and align to pre-insert", "points": pts, "grippers": [-1.0] * len(pts)}

        # 6. Smooth linear insertion along hole axis (with retry offsets on subsequent tries)
        if self.phase == "insert_peg" and not self._did_insert_plan:
            self._did_insert_plan = True
            self._set_orientation(self._insert_quat_act)
            lat, dz = self._insert_offsets[self._insert_try % len(self._insert_offsets)]
            u = self.mem.u_insert
            u_perp = np.array([-u[1], u[0]], dtype=float)
            off3 = np.array([lat * u_perp[0], lat * u_perp[1], dz], dtype=float)
            p_start = self._p_pre_act + off3
            p_end = self._p_ins_act + off3 + np.array([0.015 * u[0], 0.015 * u[1], 0.0], dtype=float)
            p_start[2] = max(0.020, float(p_start[2]))
            p_end[2] = max(0.020, float(p_end[2]))
            pts = []
            if self._insert_try > 0:
                # Pull back cleanly to pre-insert before retrying with offset
                p_back = p - np.array([0.045 * u[0], 0.045 * u[1], 0.0], dtype=float)
                pts.extend(_linear_segment(p, p_back, step_m=0.006, min_steps=8))
                pts.extend(_linear_segment(p_back, p_start, step_m=0.006, min_steps=8))
            elif float(np.linalg.norm(p - p_start)) > 0.012:
                pts.extend(_linear_segment(p, p_start, step_m=0.006, min_steps=6))
            pts.extend(_linear_segment(p_start, p_end, step_m=0.004, min_steps=24))
            pts.extend([p_end.copy() for _ in range(6)])
            return {"name": f"contact: insert peg try {self._insert_try}", "points": pts, "grippers": [-1.0] * len(pts)}

        return None

    def update(self, o) -> list[str]:
        ev = []
        self._phase_steps += 1
        p = np.asarray(o.p, dtype=float)[:3]
        f = float(o.finger)

        if self.phase == "approach_peg":
            tg = self._target_grasp_xyz()
            d_xy = float(np.linalg.norm(p[:2] - tg[:2]))
            if (d_xy < 0.022 and p[2] < 0.165) or self._phase_steps >= 90:
                ev.append(self._enter("grasp_peg"))
            return ev

        if self.phase == "grasp_peg":
            holding = (o.cmd_gripper < 0) and (self.GRASP_FINGER_MIN <= f <= self.GRASP_FINGER_MAX) and (p[2] < 0.065)
            empty = (o.cmd_gripper < 0) and (f < self.EMPTY_FINGER_MAX) and (p[2] < 0.065)
            if holding:
                self._grasp_confirm += 1
                self._empty_close = 0
                if self._grasp_confirm >= 4:
                    self._apply_grasp_compensation(o)
                    self.retry.success("grasp")
                    ev.append(f"grasped peg (f={f:.4f}, z={p[2]:.3f})")
                    ev.append(self._enter("lift_peg"))
                    return ev
            else:
                self._grasp_confirm = 0

            if empty:
                self._empty_close += 1
                if self._empty_close >= 6:
                    self._empty_close = 0
                    self.retry.fail("grasp", approach=f"try_{self.retry.count('grasp')}", why=f"empty close f={f:.4f}")
                    self._stage = self._build_stage()
                    self._changed = True
                    if self.retry.count("grasp") >= 2:
                        self._pending_contact_grasp = True
                        ev.append("empty close -> contact grasp fallback")
                    else:
                        self._pending_retract = True
                        ev.append("empty close -> retract and retry")
                    return ev
            else:
                self._empty_close = 0

            # Hover timeout: if policy hasn't grasped in 75 steps, trigger precision contact grasp
            if self._phase_steps >= 75 and not self._pending_contact_grasp and not self._pending_retract:
                self._phase_steps = 0
                self.retry.fail("grasp", approach="hover_timeout", why="hover timeout in grasp_peg")
                self._pending_contact_grasp = True
                self._changed = True
                ev.append("hover timeout -> contact grasp fallback")
            return ev

        if self.phase == "lift_peg":
            if f < self.EMPTY_FINGER_MAX:
                self._drop_confirm += 1
                if self._drop_confirm >= 8:
                    self.retry.fail("grasp", approach="dropped_on_lift", why=f"finger={f:.4f}")
                    ev.append("peg dropped during lift -> re-approach")
                    ev.append(self._enter("approach_peg"))
                    return ev
            else:
                self._drop_confirm = 0

            if p[2] >= self.mem.z_lift - 0.020 or self._phase_steps >= 55:
                ev.append(self._enter("align_pre_insert"))
            return ev

        if self.phase == "align_pre_insert":
            if f < self.EMPTY_FINGER_MAX:
                self._drop_confirm += 1
                if self._drop_confirm >= 8:
                    self.retry.fail("grasp", approach="dropped_on_transit", why=f"finger={f:.4f}")
                    ev.append("peg dropped during transit -> re-approach")
                    ev.append(self._enter("approach_peg"))
                    return ev
            else:
                self._drop_confirm = 0

            if float(np.linalg.norm(p - self._p_pre_act)) < 0.025 or self._phase_steps >= 140:
                ev.append(self._enter("insert_peg"))
            return ev

        if self.phase == "insert_peg":
            # After initial forced linear push finishes, allow pi0.5 local refinement for 60 steps,
            # then retry with next systematic offset if episode has not terminated.
            if self._did_insert_plan:
                self._insert_policy_steps += 1
                if self._insert_policy_steps >= 90:
                    self._insert_policy_steps = 0
                    self._insert_try += 1
                    self._did_insert_plan = False
                    self.retry.fail("insert", approach=f"offset_{self._insert_try - 1}", why="insertion retry")
                    self._changed = True
                    ev.append(f"insert retry {self._insert_try}")
            return ev

        return ev

    def ledger(self) -> dict:
        return {
            "stage": self.phase,
            "p_grasp": np.round(self.mem.p_grasp, 4).tolist(),
            "p_pre": np.round(self._p_pre_act, 4).tolist(),
            "p_insert": np.round(self._p_ins_act, 4).tolist(),
            "z_lift": round(self.mem.z_lift, 4),
            "z_ins": round(self.mem.z_ins, 4),
            "f_hold": round(self.mem.f_hold, 4),
            "peg_verified": self.mem.peg_verified,
            "box_verified": self.mem.box_verified,
            "insert_tries": self._insert_try,
            "retry": self.retry.summary(),
        }


def build_plus(ctx) -> InsertPegField:
    """Build the InsertPeg task field from `demo.npz` and `ctx.reset` (0 VLM calls)."""
    npz_path = Path(ctx.dump) / "demo.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"missing conditioning video dump: {npz_path}")
    data = np.load(npz_path)
    n_vid = int(ctx.video_len) if getattr(ctx, "video_len", 0) else max(0, len(data["eef"]) - 1)

    reset_frame = None
    r = ctx.reset or {}
    if r.get("depth") is not None and r.get("extrinsic") is not None:
        reset_frame = plus_geo.Frame(
            rgb=r.get("rgb"),
            depth=r["depth"],
            extrinsic=r["extrinsic"],
            K=r.get("intrinsics"),
            q=r.get("joints"),
            eef=r.get("eef"),
            finger=r.get("finger") if r.get("finger") is not None else 0.04,
            cam="front",
            step=0,
        )

    mem = compile_insert_peg_memory(
        eef=data["eef"],
        gripper=data["gripper"],
        joints=data["joints"] if "joints" in data else None,
        reset_frame=reset_frame,
        n_video=n_vid,
    )
    if ctx.log:
        ctx.log(
            f"InsertPeg compiled (0 VLM): grasp={np.round(mem.p_grasp, 3).tolist()} "
            f"pre={np.round(mem.p_pre, 3).tolist()} ins={np.round(mem.p_insert, 3).tolist()} "
            f"z_ins={mem.z_ins:.3f} box={mem.box_verified} peg={mem.peg_verified}"
        )
    return InsertPegField(ctx, mem)
