"""Tier 3 (v4-high) Compass2 task field for RoboMME `InsertPeg`.

Architecture:
1. Conditioning-video kinematic & geometric extraction (`demo.npz`):
   - Extracts exact grasp pose (`p_grasp`, `quat_grasp`), lift height (`z_lift`),
     pre-insert pose (`p_pre`, `quat_ins`), and insertion trajectory (`ins_pts`)
     from the conditioning video observations (`eef`, `gripper`, `joints`).
   - Uses `plus_geo` geometry-first perception on `reset` and `demo` RGB-D to detect
     the box and pegs, verify the target peg hasn't shifted on reset, and build
     non-target `Bump`s.
2. Proactive high-effort VLM verification (`AnswerSheet`, `effort="high"`):
   - Triggered whenever `plus_geo` perception has low margin / ambiguity (e.g.,
     merged peg/box, peg count != 3, distance to nearest peg > 4.5 cm, or local
     appearance shift) or after a grasp failure.
   - Fails fast (`retries=0`) with safe geometric/kinematic fallback if the LLM
     broker (`127.0.0.1:8770`) is unavailable.
3. Closed-loop staged execution (`InsertPegField`):
   - `approach_grasp` -> `descend_grasp` -> `lift_verify` -> `transit_align` ->
     `descend_pre` -> `insert` -> `insert_retry` -> `policy_insert`.
   - Physical grasp confirmation via finger width (`0.0045 <= finger <= 0.020 m`)
     and `FailureCounter` structured XY/Z retry offsets on missed grasp or drop.
   - Safe high-altitude (`z_lift >= 0.195 m`) orientation alignment before descending
     to `p_pre`.
   - Structured pullback + perpendicular/vertical compliance grid search if the peg
     jams on the box rim, with tight-workspace frozen `pi0.5` fallback.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from field import Bump, Stage, Workspace
from tasks import plus_geo as pg
from tasks.answer_sheet import AnswerSheet
from tasks.evidence_check import Evidence, count_plausible
from tasks.plus_retry import FailureCounter
from tasks.premises import BROKEN, OK, UNKNOWN, Check, Premise, PremiseMonitor, Resolution
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="InsertPeg",
    build_plus="tasks.ip_plus:build_plus",
    skill="ip",
    opts={"max_model_calls": 4, "reserve_steps": 150},
)


def _quat_angle(q0: np.ndarray, q1: np.ndarray) -> float:
    """Angle in radians between two unit quaternions."""
    q0 = np.asarray(q0, dtype=float)
    q1 = np.asarray(q1, dtype=float)
    n0, n1 = np.linalg.norm(q0), np.linalg.norm(q1)
    if n0 < 1e-9 or n1 < 1e-9:
        return 0.0
    dot = abs(float(np.dot(q0 / n0, q1 / n1)))
    return float(2.0 * np.arccos(min(dot, 1.0)))


def _interp_segment(p0: np.ndarray, p1: np.ndarray, step: float = 0.008, min_steps: int = 1, max_steps: int = 32):
    """Linearly interpolate from p0 to p1 (excluding p0, including p1)."""
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    d = float(np.linalg.norm(p1 - p0))
    n = int(np.clip(math.ceil(d / max(step, 1e-4)), min_steps, max_steps))
    ts = np.linspace(1.0 / n, 1.0, n)[:, None]
    return p0[None] + ts * (p1 - p0)[None]


def _resample_polyline(pts: np.ndarray, step: float = 0.004) -> np.ndarray:
    """Resample a 3D polyline with approximately uniform spacing `step`."""
    pts = np.asarray(pts, dtype=float)
    if len(pts) <= 1:
        return pts.copy()
    out = [pts[0].copy()]
    for b in pts[1:]:
        a = out[-1]
        d = float(np.linalg.norm(b - a))
        if d < 1e-5:
            continue
        n = max(1, int(math.ceil(d / max(step, 1e-4))))
        for i in range(1, n + 1):
            out.append(a + (i / n) * (b - a))
    return np.asarray(out, dtype=float)


def extract_demo_plan(eef: np.ndarray, gripper: np.ndarray, joints: np.ndarray, kin=None) -> dict:
    """Extract grasp, lift, pre-insert, and insertion trajectory from conditioning video arrays."""
    eef = np.asarray(eef, dtype=float)
    joints = np.asarray(joints, dtype=float)
    fin = np.asarray(gripper, dtype=float)
    if fin.ndim == 2:
        fin = fin[:, 0]
    n = len(eef)
    if n < 10:
        raise ValueError(f"conditioning video too short ({n} frames)")

    # 1. Grasp frame: first sustained closing (< 0.036 m)
    closed = np.where(fin < 0.036)[0]
    t_grasp = int(closed[0]) if len(closed) else max(1, n // 3)
    win_end = min(n, t_grasp + 14)
    t_g_settle = t_grasp + int(np.argmin(eef[t_grasp:win_end, 2]))
    p_grasp = eef[t_g_settle, :3].copy()
    q_grasp = joints[t_g_settle, :7].copy()

    # 2. Lift peak after grasp
    t_lift = t_g_settle + int(np.argmax(eef[t_g_settle:, 2]))
    z_lift = max(0.195, float(eef[t_lift, 2]))

    # 3. Insertion end and pre-insert frame
    p_end = eef[-1, :3].copy()
    q_end = joints[-1, :7].copy()
    z_ins_ref = float(np.median(eef[max(t_lift, n - 15):, 2]))
    post_z = eef[t_lift:, 2]
    below = np.where(post_z <= z_ins_ref + 0.015)[0]
    t_pre = t_lift + int(below[0]) if len(below) else max(t_lift, n - 25)
    t_pre = min(n - 5, t_pre + 2)
    p_pre = eef[t_pre, :3].copy()
    q_pre = joints[t_pre, :7].copy()

    # Unit insertion direction in XY
    v_xy = p_end[:2] - p_pre[:2]
    slide_len = float(np.linalg.norm(v_xy))
    if slide_len > 1e-4:
        u_xy = v_xy / slide_len
    else:
        u_xy = np.array([1.0, 0.0], dtype=float)
    u_perp_xy = np.array([-u_xy[1], u_xy[0]], dtype=float)

    # Smooth insertion path from demo frames [t_pre .. n-1] + small 1.2 cm push-through
    raw_ins = eef[t_pre:, :3].copy()
    ext_end = p_end.copy()
    ext_end[:2] += 0.012 * u_xy
    raw_ins = np.vstack([raw_ins, ext_end[None]])
    ins_pts = _resample_polyline(raw_ins, step=0.004)

    # Quaternions via kinematics if available
    quat_grasp = kin.fk_pose(q_grasp)[1].copy() if kin is not None else None
    quat_ins = kin.fk_pose(q_pre)[1].copy() if kin is not None else None

    return {
        "n_frames": n,
        "t_grasp": t_grasp,
        "t_g_settle": t_g_settle,
        "p_grasp": p_grasp,
        "q_grasp": q_grasp,
        "quat_grasp": quat_grasp,
        "t_lift": t_lift,
        "z_lift": z_lift,
        "t_pre": t_pre,
        "p_pre": p_pre,
        "q_pre": q_pre,
        "quat_ins": quat_ins,
        "p_end": p_end,
        "q_end": q_end,
        "u_xy": u_xy,
        "u_perp_xy": u_perp_xy,
        "slide_len": slide_len,
        "ins_pts": ins_pts,
        "yaw_grasp": float(eef[t_g_settle, 5]),
        "yaw_ins": float(eef[t_pre, 5]),
    }


def _peg_grasp_held(finger: float) -> bool:
    """True when finger width confirms a peg is held (peg half-width ~8.8 mm, empty ~0 mm)."""
    return 0.0042 <= float(finger) <= 0.024


class PegHeldPremise(Premise):
    """Premise: once the peg is grasped and lifted, it remains held until insertion."""

    name = "peg_held"
    cost = 0
    stale_after = None

    def __init__(self, field_ref):
        self.field_ref = field_ref

    def check(self, o, step):
        if self.field_ref.phase not in ("transit_align", "descend_pre"):
            return Check(OK)
        if _peg_grasp_held(o.finger):
            return Check(OK)
        return Check(BROKEN, f"finger={o.finger:.4f}m (peg dropped)")

    def resolve(self, window):
        return Resolution(True, "re_grasp", "measured_finger_drop")

    def best_guess(self, window):
        return Resolution(True, "re_grasp", "best_guess:re_grasp")


class InsertPegField:
    """Closed-loop staged potential field for RoboMME InsertPeg."""

    GRASP_OFFSETS = [
        (0.0, 0.0, 0.0),
        (0.0, 0.0, -0.002),
        (0.004, 0.0, 0.0),
        (-0.004, 0.0, 0.0),
        (0.0, 0.005, 0.0),
        (0.0, -0.005, 0.0),
    ]

    # (d_perp, dz) compliance offsets for insertion retry if peg jams on box rim
    INSERT_OFFSETS = [
        (0.0, +0.003),
        (0.0, -0.003),
        (+0.003, 0.0),
        (-0.003, 0.0),
        (+0.003, +0.003),
        (-0.003, +0.003),
        (+0.003, -0.003),
        (-0.003, -0.003),
        (0.0, +0.006),
        (0.0, -0.006),
    ]

    def __init__(self, ctx, plan: dict, scene_info: dict, sheet: AnswerSheet, vlm_info: dict):
        self.ctx = ctx
        self.log = ctx.log
        self.plan = plan
        self.scene_info = scene_info
        self.sheet = sheet
        self.vlm_info = vlm_info

        self.p_grasp_base = np.asarray(plan["p_grasp"], dtype=float).copy()
        self.p_grasp = self.p_grasp_base.copy()
        self.quat_grasp = plan["quat_grasp"].copy()
        self.quat_ins = plan["quat_ins"].copy()
        self.z_lift = float(plan["z_lift"])
        self.p_pre = np.asarray(plan["p_pre"], dtype=float).copy()
        self.p_end = np.asarray(plan["p_end"], dtype=float).copy()
        self.u_xy = np.asarray(plan["u_xy"], dtype=float).copy()
        self.u_perp_xy = np.asarray(plan["u_perp_xy"], dtype=float).copy()
        self.ins_pts = np.asarray(plan["ins_pts"], dtype=float).copy()

        self.phase = "approach_grasp"
        self._changed = True
        self._phase_steps = 0
        self._close_steps = 0
        self._drop_streak = 0
        self._ins_cursor = 0
        self._ins_retry_idx = 0
        self._ins_retry_sub = "pullback"  # "pullback" | "align" | "push"
        self._grasp_attempt = 0

        self.fc = FailureCounter(reperceive_after=2, give_up_after=len(self.GRASP_OFFSETS), log=ctx.log)
        self.monitor = PremiseMonitor(
            [PegHeldPremise(self)],
            step_limit=ctx.step_limit,
            reserve=int(ctx.opts.get("reserve_steps", 150)),
            on_resolved=self._on_premise_resolved,
            log=ctx.log,
            trace=ctx.trace,
        )

        # Initialize robot target orientation to grasp orientation
        self._set_target_quat(self.quat_grasp)
        self._stage = self._build_stage()

    def _set_target_quat(self, quat: np.ndarray):
        if quat is not None and hasattr(self.ctx.episode, "home_quat"):
            self.ctx.episode.home_quat = np.asarray(quat, dtype=float).copy()
            self.ctx.episode.restore_orientation = True

    def _enter(self, new_phase: str, reason: str = "") -> list[str]:
        self.phase = new_phase
        self._phase_steps = 0
        self._close_steps = 0
        self._drop_streak = 0
        self._changed = True
        if new_phase in ("approach_grasp", "descend_grasp", "lift_verify"):
            self._set_target_quat(self.quat_grasp)
        elif new_phase in ("transit_align", "descend_pre", "insert", "insert_retry", "policy_insert"):
            self._set_target_quat(self.quat_ins)
        if new_phase == "insert":
            self._ins_cursor = 0
        elif new_phase == "insert_retry":
            self._ins_retry_sub = "pullback"
        self._stage = self._build_stage()
        msg = f"phase -> {new_phase}" + (f" ({reason})" if reason else "")
        return [msg]

    def _non_target_bumps(self, include_box: bool = True) -> list[Bump]:
        bumps = []
        if include_box and self.scene_info.get("box_xy") is not None:
            bx = np.asarray(self.scene_info["box_xy"], dtype=float)
            # Only add box bump if target grasp is safely separated from box
            if float(np.linalg.norm(bx[:2] - self.p_grasp[:2])) > 0.11:
                bumps.append(Bump("box", np.array([bx[0], bx[1], 0.045]), np.array([0.065, 0.065, 0.06])))
        return bumps

    def _build_stage(self) -> Stage:
        if self.phase == "approach_grasp":
            g = np.array([self.p_grasp[0], self.p_grasp[1], 0.14])
            return Stage("approach_grasp", g, [0.02, 0.02, 0.03], Workspace(g, 0.02, 0.18),
                         self._non_target_bumps(include_box=True), prompt=self.ctx.instruction, gripper=1.0,
                         transit_z=self.z_lift)
        if self.phase == "descend_grasp":
            g = self.p_grasp.copy()
            return Stage("descend_grasp", g, [0.01, 0.01, 0.01], Workspace(g, 0.02, 0.15),
                         [], prompt=self.ctx.instruction, gripper=1.0, floor_z=0.008)
        if self.phase == "lift_verify":
            g = np.array([self.p_grasp[0], self.p_grasp[1], self.z_lift])
            return Stage("lift_verify", g, [0.02, 0.02, 0.02], Workspace(g, 0.03, self.z_lift + 0.05),
                         [], prompt=self.ctx.instruction, gripper=-1.0)
        if self.phase == "transit_align":
            g = np.array([self.p_pre[0], self.p_pre[1], self.z_lift])
            return Stage("transit_align", g, [0.02, 0.02, 0.02], Workspace(g, 0.03, self.z_lift + 0.05),
                         [], prompt=self.ctx.instruction, gripper=-1.0)
        if self.phase == "descend_pre":
            g = self.p_pre.copy()
            return Stage("descend_pre", g, [0.01, 0.01, 0.01], Workspace(g, 0.03, self.z_lift + 0.02),
                         [], prompt=self.ctx.instruction, gripper=-1.0)
        if self.phase in ("insert", "insert_retry"):
            g = self.p_end.copy()
            return Stage(self.phase, g, [0.01, 0.01, 0.01], Workspace(g, 0.04, 0.12),
                         [], prompt=self.ctx.instruction, gripper=-1.0)
        # policy_insert fallback: tight workspace around box insertion zone
        mid = 0.5 * (self.p_pre + self.p_end)
        return Stage("policy_insert", self.p_end.copy(), [0.03, 0.03, 0.03],
                     Workspace(mid, 0.18, 0.18), [], prompt=self.ctx.instruction, gripper=-1.0)

    def _on_premise_resolved(self, name: str, res: Resolution):
        if name == "peg_held" and res.value == "re_grasp":
            self._handle_grasp_failure(None, "dropped during transit")

    def _handle_grasp_failure(self, o, why: str) -> list[str]:
        act = self.fc.fail("target_peg", approach=f"attempt_{self._grasp_attempt}", why=why)
        self._grasp_attempt += 1
        if act == "reperceive" and o is not None:
            # Re-perceive with plus_geo and optional proactive VLM verify
            try:
                sc = pg.detect(pg.frame_from_obs(o, "front"))
                pegs = [ob for ob in sc.objects if ob.top <= 0.05]
                if pegs:
                    nearest = min(pegs, key=lambda ob: float(np.linalg.norm(np.array(ob.xy) - self.p_grasp_base[:2])))
                    d = float(np.linalg.norm(np.array(nearest.xy) - self.p_grasp_base[:2]))
                    self.log(f"  reperceive: {len(pegs)} pegs, nearest d={d*100:.1f}cm")
                    if d < 0.04:
                        # Optional VLM check on retry
                        ans = self.sheet.ask(
                            "Which numbered peg matches the peg grasped in the demonstration video?",
                            candidates=sc.objects,
                            current=o.rgb,
                            keys=self.vlm_info.get("keys", []),
                            hint=f"nearest to demo grasp is id {nearest.id}",
                            n_answers=1,
                            tag=f"retry_grasp_{self._grasp_attempt}",
                        )
                        if ans.ok:
                            self.log(f"  vlm retry verify: {ans.ids} ({ans.confidence})")
            except Exception as exc:  # noqa: BLE001
                self.log(f"  reperceive warning: {exc!r}")

        if act == "give_up" or self._grasp_attempt >= len(self.GRASP_OFFSETS):
            return self._enter("policy_insert", f"grasp retries exhausted ({why})")

        off = self.GRASP_OFFSETS[self._grasp_attempt]
        # Apply offset in peg-local frame (u_perp / u_along approx via yaw_grasp)
        yg = self.plan["yaw_grasp"]
        ca, sa = math.cos(yg), math.sin(yg)
        dx = off[0] * ca - off[1] * sa
        dy = off[0] * sa + off[1] * ca
        self.p_grasp = self.p_grasp_base + np.array([dx, dy, off[2]], dtype=float)
        self.p_grasp[2] = max(0.008, self.p_grasp[2])
        return self._enter("approach_grasp", f"retry #{self._grasp_attempt} off={off} ({why})")

    def _current_quat(self, o) -> np.ndarray:
        return self.ctx.episode.kin.fk_pose(o.q)[1]

    # ---- runtime interface
    def stage(self) -> Stage:
        return self._stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def gripper(self, o, cmd: float) -> float:
        """Keep gripper firmly closed while carrying/inserting the peg, open during grasp approach."""
        if self.phase in ("approach_grasp",):
            return 1.0
        if self.phase in ("lift_verify", "transit_align", "descend_pre", "insert", "insert_retry", "policy_insert"):
            return -1.0
        return cmd

    def forced_plan(self, o):
        p = np.asarray(o.p, dtype=float)

        if self.phase == "approach_grasp":
            self._set_target_quat(self.quat_grasp)
            target = np.array([self.p_grasp[0], self.p_grasp[1], 0.14])
            # If arm is low (e.g. after a retry), lift first to clear box/pegs
            if p[2] < 0.13 and float(np.linalg.norm(p[:2] - target[:2])) > 0.03:
                up = np.array([p[0], p[1], max(0.18, self.z_lift)])
                pts = _interp_segment(p, up, step=0.012, max_steps=16)
                return {"name": "lift_clear_for_grasp", "points": pts, "grippers": [1.0] * len(pts)}
            d = float(np.linalg.norm(target - p))
            ang = _quat_angle(self._current_quat(o), self.quat_grasp)
            if d > 0.008:
                pts = _interp_segment(p, target, step=0.012, max_steps=16)
                return {"name": "move_above_peg", "points": pts, "grippers": [1.0] * len(pts)}
            # Hold at target while finishing yaw alignment
            n_rot = max(2, min(16, int(math.ceil(np.rad2deg(ang) / 2.0)) + 1))
            pts = np.repeat(target[None], n_rot, axis=0)
            return {"name": "align_grasp_yaw", "points": pts, "grippers": [1.0] * n_rot}

        if self.phase == "descend_grasp":
            self._set_target_quat(self.quat_grasp)
            target = self.p_grasp.copy()
            d = float(np.linalg.norm(target - p))
            if d > 0.006 and self._close_steps == 0:
                pts = _interp_segment(p, target, step=0.007, max_steps=16)
                return {"name": "descend_to_peg", "points": pts, "grippers": [1.0] * len(pts)}
            # Close gripper at grasp pose
            n_close = 10
            pts = np.repeat(target[None], n_close, axis=0)
            return {"name": "closes the gripper on peg", "points": pts, "grippers": [-1.0] * n_close}

        if self.phase == "lift_verify":
            self._set_target_quat(self.quat_grasp)
            target = np.array([self.p_grasp[0], self.p_grasp[1], self.z_lift])
            pts = _interp_segment(p, target, step=0.012, max_steps=16)
            return {"name": "lift_peg", "points": pts, "grippers": [-1.0] * len(pts)}

        if self.phase == "transit_align":
            self._set_target_quat(self.quat_ins)
            target = np.array([self.p_pre[0], self.p_pre[1], self.z_lift])
            d = float(np.linalg.norm(target - p))
            ang = _quat_angle(self._current_quat(o), self.quat_ins)
            if d > 0.008:
                pts = _interp_segment(p, target, step=0.012, max_steps=16)
                return {"name": "transit_to_pre_high", "points": pts, "grippers": [-1.0] * len(pts)}
            # Hold at z_lift until orientation matches quat_ins
            n_rot = max(2, min(16, int(math.ceil(np.rad2deg(ang) / 2.0)) + 1))
            pts = np.repeat(target[None], n_rot, axis=0)
            return {"name": "align_insert_yaw", "points": pts, "grippers": [-1.0] * n_rot}

        if self.phase == "descend_pre":
            self._set_target_quat(self.quat_ins)
            pts = _interp_segment(p, self.p_pre, step=0.008, max_steps=16)
            return {"name": "descend_to_pre_insert", "points": pts, "grippers": [-1.0] * len(pts)}

        if self.phase == "insert":
            self._set_target_quat(self.quat_ins)
            if self._ins_cursor < len(self.ins_pts):
                end_idx = min(len(self.ins_pts), self._ins_cursor + 12)
                pts = self.ins_pts[self._ins_cursor:end_idx]
                self._ins_cursor = end_idx
                return {"name": "insert_slide_contact", "points": pts, "grippers": [-1.0] * len(pts)}
            return None

        if self.phase == "insert_retry":
            self._set_target_quat(self.quat_ins)
            if self._ins_retry_idx >= len(self.INSERT_OFFSETS):
                return None
            d_perp, dz = self.INSERT_OFFSETS[self._ins_retry_idx]
            off3 = np.array([d_perp * self.u_perp_xy[0], d_perp * self.u_perp_xy[1], dz], dtype=float)
            p_back = self.p_pre.copy()
            p_back[:2] -= 0.015 * self.u_xy
            p_align = self.p_pre + off3
            p_push = self.p_end + off3
            p_push[:2] += 0.015 * self.u_xy

            if self._ins_retry_sub == "pullback":
                pts = _interp_segment(p, p_back, step=0.008, max_steps=16)
                return {"name": f"insert_retry_pullback_{self._ins_retry_idx}", "points": pts,
                        "grippers": [-1.0] * len(pts)}
            if self._ins_retry_sub == "align":
                pts = _interp_segment(p, p_align, step=0.006, max_steps=12)
                return {"name": f"insert_retry_align_{self._ins_retry_idx}", "points": pts,
                        "grippers": [-1.0] * len(pts)}
            # push
            pts = _interp_segment(p, p_push, step=0.004, max_steps=16)
            return {"name": f"insert_retry_push_{self._ins_retry_idx}_contact", "points": pts,
                    "grippers": [-1.0] * len(pts)}

        # policy_insert: let pi0.5 act inside W_k
        return None

    def update(self, o) -> list[str]:
        ev = []
        self._phase_steps += 1
        self.monitor.update(o, o.step)
        p = np.asarray(o.p, dtype=float)

        if self.phase == "approach_grasp":
            target = np.array([self.p_grasp[0], self.p_grasp[1], 0.14])
            d = float(np.linalg.norm(target - p))
            ang = _quat_angle(self._current_quat(o), self.quat_grasp)
            if (d < 0.010 and ang < np.deg2rad(3.0)) or self._phase_steps > 110:
                ev.extend(self._enter("descend_grasp", f"d={d*100:.1f}cm ang={np.rad2deg(ang):.1f}deg"))

        elif self.phase == "descend_grasp":
            d = float(np.linalg.norm(self.p_grasp - p))
            if o.cmd_gripper < 0:
                self._close_steps += 1
            if (self._close_steps >= 8 and d < 0.018) or self._phase_steps > 60:
                ev.extend(self._enter("lift_verify", f"finger={o.finger:.4f}m"))

        elif self.phase == "lift_verify":
            if p[2] >= 0.095:
                if not _peg_grasp_held(o.finger):
                    self._drop_streak += 1
                    if self._drop_streak >= 3:
                        ev.extend(self._handle_grasp_failure(o, f"empty lift finger={o.finger:.4f}m"))
                        return ev
                else:
                    self._drop_streak = 0
            if p[2] >= self.z_lift - 0.015 or self._phase_steps > 45:
                if not _peg_grasp_held(o.finger):
                    ev.extend(self._handle_grasp_failure(o, f"lift_verify failed finger={o.finger:.4f}m"))
                else:
                    ev.extend(self._enter("transit_align", f"verified grasp finger={o.finger:.4f}m"))

        elif self.phase == "transit_align":
            if not _peg_grasp_held(o.finger):
                self._drop_streak += 1
                if self._drop_streak >= 5:
                    ev.extend(self._handle_grasp_failure(o, f"dropped in transit finger={o.finger:.4f}m"))
                    return ev
            else:
                self._drop_streak = 0
            target = np.array([self.p_pre[0], self.p_pre[1], self.z_lift])
            d = float(np.linalg.norm(target - p))
            ang = _quat_angle(self._current_quat(o), self.quat_ins)
            if (d < 0.010 and ang < np.deg2rad(2.5)) or self._phase_steps > 140:
                ev.extend(self._enter("descend_pre", f"d={d*100:.1f}cm ang={np.rad2deg(ang):.1f}deg"))

        elif self.phase == "descend_pre":
            d = float(np.linalg.norm(self.p_pre - p))
            if d < 0.010 or self._phase_steps > 50:
                ev.extend(self._enter("insert", f"d={d*100:.1f}cm"))

        elif self.phase == "insert":
            if self._ins_cursor >= len(self.ins_pts) and self._phase_steps > 12:
                d_end = float(np.linalg.norm(p[:2] - self.p_end[:2]))
                ev.extend(self._enter("insert_retry", f"slide finished d_end={d_end*100:.1f}cm"))
            elif self._phase_steps > 120:
                ev.extend(self._enter("insert_retry", "insert timeout"))

        elif self.phase == "insert_retry":
            if self._ins_retry_idx >= len(self.INSERT_OFFSETS):
                ev.extend(self._enter("policy_insert", "structured insert retries exhausted"))
                return ev
            d_perp, dz = self.INSERT_OFFSETS[self._ins_retry_idx]
            off3 = np.array([d_perp * self.u_perp_xy[0], d_perp * self.u_perp_xy[1], dz], dtype=float)
            p_back = self.p_pre.copy()
            p_back[:2] -= 0.015 * self.u_xy
            p_align = self.p_pre + off3
            p_push = self.p_end + off3
            p_push[:2] += 0.015 * self.u_xy

            if self._ins_retry_sub == "pullback":
                if float(np.linalg.norm(p - p_back)) < 0.012 or self._phase_steps > 35:
                    self._ins_retry_sub = "align"
                    self._phase_steps = 0
                    self._changed = True
            elif self._ins_retry_sub == "align":
                if float(np.linalg.norm(p - p_align)) < 0.008 or self._phase_steps > 20:
                    self._ins_retry_sub = "push"
                    self._phase_steps = 0
                    self._changed = True
            else:  # push
                if float(np.linalg.norm(p - p_push)) < 0.012 or self._phase_steps > 55:
                    self._ins_retry_idx += 1
                    self._ins_retry_sub = "pullback"
                    self._phase_steps = 0
                    self._changed = True
                    ev.append(f"insert_retry advancing to offset #{self._ins_retry_idx}")

        return ev

    def ledger(self) -> dict:
        return {
            "phase": self.phase,
            "grasp_attempts": self._grasp_attempt + 1,
            "insert_retries": self._ins_retry_idx,
            "scene": self.scene_info,
            "vlm": self.sheet.stats(),
            "vlm_triggered": self.vlm_info.get("triggered", False),
            "vlm_reason": self.vlm_info.get("reason", ""),
            "retries": self.fc.summary(),
            "premises": self.monitor.ledger(),
        }


def build_plus(ctx) -> InsertPegField:
    """Build the InsertPeg task field from conditioning video + reset observation."""
    demo_path = Path(ctx.dump) / "demo.npz"
    if not demo_path.exists():
        raise RuntimeError(f"missing conditioning video dump: {demo_path}")
    d = np.load(demo_path)
    n_vid = int(ctx.video_len) if ctx.video_len else max(0, len(d["eef"]) - 1)
    if n_vid < 10:
        raise RuntimeError(f"conditioning video too short: {n_vid}")

    eef_vid = d["eef"][:n_vid]
    grip_vid = d["gripper"][:n_vid]
    joints_vid = d["joints"][:n_vid]
    rgb_vid = d["rgb"][:n_vid]

    plan = extract_demo_plan(eef_vid, grip_vid, joints_vid, kin=ctx.episode.kin)

    # Geometry-first perception on reset frame
    obs0 = ctx.episode.obs
    scene = pg.detect(pg.frame_from_obs(obs0, "front"))
    boxes = [ob for ob in scene.objects if ob.top > 0.05]
    pegs = [ob for ob in scene.objects if ob.top <= 0.05]

    box_xy = boxes[0].xy if boxes else None
    nearest_peg = (
        min(pegs, key=lambda ob: float(np.linalg.norm(np.array(ob.xy) - plan["p_grasp"][:2])))
        if pegs else None
    )
    d_peg = (
        float(np.linalg.norm(np.array(nearest_peg.xy) - plan["p_grasp"][:2]))
        if nearest_peg is not None else 9.99
    )

    # Check scene consistency between settled demo start and reset
    t_ref = min(5, max(0, plan["t_grasp"] - 15))
    rgb_diff = float(np.abs(rgb_vid[t_ref].astype(float) - obs0.rgb.astype(float)).mean())

    scene_info = {
        "n_boxes": len(boxes),
        "n_pegs": len(pegs),
        "box_xy": [round(float(x), 4) for x in box_xy] if box_xy is not None else None,
        "d_peg_cm": round(d_peg * 100.0, 2),
        "rgb_diff": round(rgb_diff, 3),
        "z_grasp": round(float(plan["p_grasp"][2]), 4),
        "z_lift": round(float(plan["z_lift"]), 4),
        "slide_cm": round(float(plan["slide_len"]) * 100.0, 1),
    }

    # Evidence check + proactive effort="high" VLM verification when perception margin is low
    ev = Evidence(
        nearest_peg.id if nearest_peg is not None else None,
        count_plausible(len(pegs), expected=3, tol=0, what="pegs"),
        count_plausible(len(boxes), expected=1, tol=0, what="box"),
    )
    low_margin = ev.uncertain or (d_peg > 0.045) or (rgb_diff > 1.0)

    sheet = AnswerSheet(
        effort="high",
        max_calls=int(ctx.opts.get("max_model_calls", 4)),
        max_seconds=180,
        timeout=90,
        retries=0,
        cache_dir=Path(ctx.out) / "looks",
        log=ctx.log,
    )
    keys = [
        ("demo grasp", rgb_vid[plan["t_grasp"]]),
        ("demo pre-insert", rgb_vid[plan["t_pre"]]),
        ("demo inserted", rgb_vid[-1]),
    ]
    vlm_info = {"triggered": False, "reason": "high_margin_geometry", "keys": keys}

    if low_margin and scene.objects:
        vlm_info["triggered"] = True
        vlm_info["reason"] = f"low_margin(pegs={len(pegs)},d_peg={d_peg*100:.1f}cm,rgb_diff={rgb_diff:.2f})"
        hint = (
            f"demo grasp at ({plan['p_grasp'][0]:+.3f}, {plan['p_grasp'][1]:+.3f}); "
            f"nearest detected object is id {nearest_peg.id if nearest_peg else 'none'}"
        )
        ans = sheet.ask(
            "Which numbered object is the peg (or contains the peg) grasped in the demonstration video?",
            candidates=scene.objects,
            current=obs0.rgb,
            keys=keys,
            hint=hint,
            n_answers=1,
            blends=1,
            crops=1,
            tag="verify_peg_init",
        )
        vlm_info["ok"] = ans.ok
        vlm_info["ids"] = ans.ids
        vlm_info["ans_reason"] = ans.reason
        if not ans.ok:
            ctx.log(f"  ip_plus: VLM unavailable/failed ({ans.reason}); using demo kinematic + geometric fallback")

    ctx.log(
        f"  ip_plus: grasp=({plan['p_grasp'][0]:+.3f},{plan['p_grasp'][1]:+.3f},{plan['p_grasp'][2]:.3f}) "
        f"pre=({plan['p_pre'][0]:+.3f},{plan['p_pre'][1]:+.3f},{plan['p_pre'][2]:.3f}) "
        f"end=({plan['p_end'][0]:+.3f},{plan['p_end'][1]:+.3f},{plan['p_end'][2]:.3f}) "
        f"slide={plan['slide_len']*100:.1f}cm pegs={len(pegs)} boxes={len(boxes)} d_peg={d_peg*100:.1f}cm"
    )
    return InsertPegField(ctx, plan, scene_info, sheet, vlm_info)
