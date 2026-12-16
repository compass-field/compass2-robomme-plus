"""Unified potential-field stages, premises, and closed-loop controllers for MoveCube (Original + Plus).

Supports all 3 Original RoboMME methods (grasp_putdown, gripper_push, peg_push) and all 5
RoboMME-Plus methods (hook, poke, scoop, ball, cue), including 2-trial physics calibration for
ball and cue, ramp-clearance/IK yaw selection, joint7-continuity checks, and PremiseMonitor.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
from scipy.spatial.transform import Rotation

from field import Bump, Stage, Workspace
from runtime import ROT_STEP, slerp_limited
from tasks.mc_perception import (
    BallInfo,
    CueInfo,
    RampInfo,
    SceneState,
    ToolInfo,
    check_cube_in_scoop_wrist,
    parse_scene,
    track_cube_live,
)
from tasks.mc_video import CandidateItem, VideoAnalysis, build_candidates
from tasks.plus_retry import FailureCounter, FallbackLadder
from tasks.premises import BROKEN, OK, UNKNOWN, Check, Premise, PremiseMonitor, Resolution

# Original RoboMME policy-native stage prompts (pi0.5 trained on these exact phrasings)
PROMPT_PICK_CUBE = "Pick up the cube"
PROMPT_PLACE_CUBE = "place the cube onto the target"
PROMPT_PICK_PEG = "Pick up the peg"
PROMPT_PUSH_GRIPPER = "Close the gripper and push the cube to the target"


def wrap_pi(a: float) -> float:
    return float((a + np.pi) % (2.0 * np.pi) - np.pi)


def quat_from_pitch_yaw(pitch: float, yaw: float) -> np.ndarray:
    """Base-frame quaternion (w, x, y, z) matching Panda top-down extrinsic xyz [-pi, pitch, yaw]."""
    r = Rotation.from_euler("xyz", [-np.pi, float(pitch), float(yaw)])
    xyzw = r.as_quat()
    return np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=float)


def pick_joint7_safe_yaw(ep, p_test: np.ndarray, desired_yaw: float, seed_q: np.ndarray,
                         prefer_zero_flip: bool = False) -> tuple[float, float]:
    """Choose yaw or yaw+pi to maximize IK success & distance from Panda joint7 limits [-2.897, 2.897].

    Returns (chosen_tcp_yaw, flip_pi) where flip_pi is 0.0 or np.pi.
    """
    cands = [(wrap_pi(desired_yaw), 0.0), (wrap_pi(desired_yaw + np.pi), np.pi)]
    best = None
    best_score = -1e9
    for y, flip in cands:
        q_target = quat_from_pitch_yaw(0.0, y)
        sol = ep.kin.ik(p_test, q_target, seed_q)
        if sol is None:
            continue
        # Margin from joint7 limit (2.897 rad) and joint4/joint6 limits
        j7_margin = 2.89 - abs(float(sol[6]))
        jump = float(np.max(np.abs(sol - seed_q)))
        sc = j7_margin * 2.0 - jump * 0.6 + (0.6 if (prefer_zero_flip and flip == 0.0) else 0.0)
        if sc > best_score:
            best_score = sc
            best = (y, flip)
    if best is not None:
        return best
    return wrap_pi(desired_yaw), 0.0


def check_pose_ik(ep, p: np.ndarray, quat: np.ndarray, seed_q: np.ndarray) -> Optional[np.ndarray]:
    sol = ep.kin.ik(p, quat, seed_q)
    if sol is None:
        return None
    if abs(float(sol[6])) > 2.87:
        return None
    return sol


def _unit2(v: np.ndarray, fallback=(1.0, 0.0)) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-6 else np.asarray(fallback, dtype=float)


def _cross2(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


# ==================== Premises ====================

class CubePresentPremise(Premise):
    """Checks that the cube is trackable in front camera when expected on the table."""
    name = "cube_present"
    cost = 0
    stale_after = 60

    def __init__(self, field_ref):
        self.f = field_ref

    def check(self, o, step):
        if self.f.cube_xy is None:
            return Check(BROKEN, "cube_xy_missing")
        if self.f.phase in ("scoop_carry", "scoop_dump", "orig_place_cube", "orig_lift_cube", "orig_finish_open", "plus_finish_hold"):
            return Check(OK)
        if self.f.last_cube_seen_step is not None and (step - self.f.last_cube_seen_step) > 45:
            return Check(UNKNOWN, f"cube_unseen_{step - self.f.last_cube_seen_step}_steps")
        return Check(OK)

    def resolve(self, window):
        if not window.frames:
            return None
        _, o = window.frames[-1]
        cxy, cz = track_cube_live(o, self.f.scene.ramp, self.f.scene.cue, prev_xy=self.f.cube_xy, allow_elevated=True)
        if cxy is not None:
            self.f.cube_xy = cxy
            self.f.cube_z = cz
            self.f.last_cube_seen_step = o.step
            return Resolution(True, cxy.tolist(), "reperceived_cube")
        return None

    def best_guess(self, window):
        val = self.f.cube_xy.tolist() if self.f.cube_xy is not None else [0.0, 0.0]
        return Resolution(True, val, "best_guess:keep_last_cube")


class ToolHeldPremise(Premise):
    """Checks that a grasped tool/ball/cue-grip has not been dropped unexpectedly."""
    name = "tool_held"
    cost = 0
    stale_after = 30

    def __init__(self, field_ref):
        self.f = field_ref

    def check(self, o, step):
        if not self.f.expect_holding:
            return Check(OK)
        # Holding a handle/ball/cube keeps finger > 0.004 and < 0.036
        if o.finger < 0.0035 or o.finger > 0.0365:
            return Check(BROKEN, f"grip_lost(f={o.finger:.4f})")
        return Check(OK)

    def resolve(self, window):
        # Mechanical recovery: trigger re-grasp in field state machine
        return Resolution(True, "regrasp", "mechanical_regrasp")

    def best_guess(self, window):
        return Resolution(True, "regrasp", "best_guess:regrasp")


# ==================== Main MoveCube Task Field ====================

class MoveCubeField:
    """Unified stage machine & potential field for MoveCube (Original 3 ways + Plus 5 methods)."""

    def __init__(self, ctx, scene: SceneState, va: VideoAnalysis,
                 candidates: list[CandidateItem], bound: Optional[CandidateItem],
                 K_front=None, K_wrist=None):
        self.ctx = ctx
        self.ep = ctx.episode
        self.log = ctx.log
        self.scene = scene
        self.va = va
        self.method = va.method
        self.candidates = candidates
        self.bound = bound
        self.K_front = K_front
        self.K_wrist = K_wrist

        self.cube0_xy = scene.cube_xy.copy() if scene.cube_xy is not None else np.array([0.0, 0.0])
        self.cube_xy = self.cube0_xy.copy()
        self.cube_z = float(scene.cube_z_max)
        self.target_xy = scene.target_xy.copy() if scene.target_xy is not None else np.array([0.0, 0.15])
        self.last_cube_seen_step: Optional[int] = 0

        self.phase = "init"
        self.substep = 0
        self.phase_enter_step = 0
        self.wk_steps = 0
        self.grasp_confirm = 0
        self.cue_aim_hist = []
        self._changed = True
        self.expect_holding = False
        self.tool_flip_pi = 0.0
        self.pitch_sign = 1.0
        self.active_yaw = 0.0
        self.active_pitch = 0.0
        self.grasp_attempts = 0
        self.scoop_attempts = 0
        self.push_recenter_count = 0

        # Trial tracking & physics calibration for 2-trial methods (ball, cue)
        self.trial = 1
        self.prev_tcp_p: Optional[np.ndarray] = None
        self.cube_settled_xy = self.cube0_xy.copy()
        self.cube_still_steps = 0
        self.ball_h_drop: Optional[float] = None
        self.ball_lat_rel: Optional[float] = None
        self.cue_v_strike: Optional[float] = None
        self.cue_aim_bias: float = 0.0
        self.cue_theta_now: float = 0.0
        self.cue_theta_aim: float = 0.0
        self.cue_aim_hist: list = []
        self.hook_L: float = 0.28
        self.hook_lat: float = 0.0
        self.poke_hop_z: float = 0.036

        # Failure counter & fallback ladder (shared mechanism #4)
        self.fc = FailureCounter(reperceive_after=2, give_up_after=5, log=ctx.log)
        self.ladder = FallbackLadder(log=ctx.log)

        # Premise monitor
        reserve = int(ctx.opts.get("reserve_steps", 140))
        self.monitor = PremiseMonitor(
            [CubePresentPremise(self), ToolHeldPremise(self)],
            step_limit=ctx.step_limit,
            reserve=reserve,
            quiet_max=10,
            rebuild=self._rebuild,
            on_resolved=self._on_resolved,
            log=ctx.log,
            trace=ctx.trace,
        )

        self._init_method_params()
        self._enter_initial_phase()

    # ---- Initial calibration & phase setup ----
    def _init_method_params(self):
        dist_ct = float(np.linalg.norm(self.target_xy - self.cube0_xy))
        dir_ct = _unit2(self.target_xy - self.cube0_xy)

        if self.method == "ball" and self.scene.ramp is not None:
            ramp = self.scene.ramp
            r_ball = self.scene.ball.radius if self.scene.ball else 0.022
            lat_cube = float(np.dot(self.cube0_xy - ramp.toe_xy, ramp.perp))
            sin_a = float(np.clip(_cross2(ramp.downhill, dir_ct), -0.7, 0.7))
            alpha = math.asin(sin_a)
            # Oblique billiard steering offset (calibrated from ep3 demo/exec physics)
            b_steer = -float(np.clip(0.038 * math.sin(2.0 * alpha), -0.020, 0.020))
            lat_lim = max(0.01, ramp.width * 0.5 - r_ball - 0.014)
            self.ball_lat_rel = float(np.clip(lat_cube + b_steer, -lat_lim, lat_lim))
            if self.va.h_drop_demo is not None and self.va.h_drop_demo > 0.008:
                h_est = self.va.h_drop_demo * (dist_ct / max(self.va.dist_demo_ct, 0.05))
            else:
                h_est = 0.48 * ramp.z_max
            self.ball_h_drop = float(np.clip(h_est, 0.022, max(0.030, ramp.z_max - 0.015)))
            self.log(f"mc ball init: dist_ct={dist_ct:.3f} h_drop={self.ball_h_drop:.4f} (z_max={ramp.z_max:.3f}) lat_rel={self.ball_lat_rel:+.4f} (lat_cube={lat_cube:+.4f}, alpha={math.degrees(alpha):+.1f}deg)")

        elif self.method == "cue":
            if self.va.v_demo_peak is not None and self.va.v_demo_peak > 0.20:
                v_est = self.va.v_demo_peak * math.sqrt(dist_ct / max(self.va.dist_demo_ct, 0.05))
            else:
                v_est = 0.58 * math.sqrt(dist_ct / 0.16)
            self.cue_v_strike = float(np.clip(v_est, 0.25, 0.92))
            self.cue_aim_bias = 0.0
            self.log(f"mc cue init: dist_ct={dist_ct:.3f} v_strike={self.cue_v_strike:.3f}m/s (demo_v={self.va.v_demo_peak})")

    def _enter_initial_phase(self):
        self.expect_holding = False
        self.grasp_attempts = 0
        self.scoop_attempts = 0
        self.push_recenter_count = 0
        if self.method == "grasp_putdown":
            self._set_phase("orig_grasp_cube", 0)
        elif self.method == "gripper_push":
            self._set_phase("orig_close_fist", 0)
        elif self.method == "peg_push":
            self._set_phase("orig_grasp_peg", 0)
        elif self.method in ("hook", "poke", "scoop"):
            self._set_phase("plus_grasp_tool", 0)
        elif self.method == "ball":
            self._set_phase("ball_grasp", 0)
        elif self.method == "cue":
            self._set_phase("cue_grasp", 0)
        else:
            self._set_phase("orig_grasp_cube", 0)

    def _set_phase(self, name: str, step: int):
        if name != self.phase:
            self.log(f"mc phase: {self.phase} -> {name} (step={step}, trial={self.trial})")
        self.phase = name
        self.substep = 0
        self.phase_enter_step = step
        self.wk_steps = 0
        self.grasp_confirm = 0
        self.cue_aim_hist = []
        self._changed = True

    def _tool(self) -> Optional[ToolInfo]:
        if self.bound is not None and isinstance(self.bound.obj, ToolInfo):
            return self.bound.obj
        t = self.scene.tool_by_kind(self.method)
        if t is not None:
            return t
        if self.method == "peg_push":
            return self.scene.tool_by_kind("orig_peg")
        return self.scene.tools[0] if self.scene.tools else None

    def _ball(self) -> Optional[BallInfo]:
        if self.bound is not None and isinstance(self.bound.obj, BallInfo):
            return self.bound.obj
        return self.scene.ball

    def _cue(self) -> Optional[CueInfo]:
        if self.bound is not None and isinstance(self.bound.obj, CueInfo):
            return self.bound.obj
        return self.scene.cue

    # ---- Premise rebuild hooks ----
    def _rebuild(self, window, info):
        if self.ctx.skill is None:
            return None
        text = f"Phase: {self.phase}; method: {self.method}; broken: {info['broken']}; why: {info['why']}\n"
        ans, _ = self.ctx.rebuild(window.frames, text)
        if not ans or ans.get("confident") is False:
            return None
        return Resolution(True, ans, "model")

    def _on_resolved(self, name: str, res: Resolution):
        if name == "tool_held" and res.value == "regrasp":
            self.log(f"mc premise tool_held broken in {self.phase} -> re-perceiving & re-grasping")
            self.expect_holding = False
            self.grasp_attempts += 1
            if self.method in ("hook", "poke", "scoop"):
                self._set_phase("plus_grasp_tool", self.ep.steps)
            elif self.method == "ball":
                self._set_phase("ball_grasp", self.ep.steps)
            elif self.method == "cue":
                self._set_phase("cue_grasp", self.ep.steps)
            elif self.method == "peg_push":
                self._set_phase("orig_grasp_peg", self.ep.steps)
            elif self.method == "grasp_putdown":
                self._set_phase("orig_grasp_cube", self.ep.steps)

    # ---- Interpolation & Stage Helpers ----
    def _linear_plan(self, name: str, o, p_goal: np.ndarray, grip: float,
                     quat_goal: Optional[np.ndarray] = None,
                     speed: float = 0.16, rot_step: float = 0.06,
                     max_chunk: int = 20, hold_steps: int = 0) -> dict:
        p0 = np.asarray(o.p, dtype=float)
        p1 = np.asarray(p_goal, dtype=float)
        q0 = self.ep.kin.fk_pose(o.q)[1]
        qg = q0 if quat_goal is None else np.asarray(quat_goal, dtype=float)
        # Orientation angular distance
        dot = abs(float(np.dot(q0, qg)))
        ang = 2.0 * math.acos(min(1.0, dot))
        dist = float(np.linalg.norm(p1 - p0))
        n_pos = int(math.ceil(dist / max(speed * 0.05, 0.002)))
        n_rot = int(math.ceil(ang / max(rot_step, 0.01)))
        n_tot = max(1, n_pos, n_rot)
        n_run = min(n_tot, max_chunk)
        fracs = [min(1.0, float(k) / float(n_tot)) for k in range(1, n_run + 1)]
        pts = [(1.0 - f) * p0 + f * p1 for f in fracs]
        quats = [slerp_limited(q0, qg, f * ang) if ang > 1e-4 else qg for f in fracs]
        grips = [grip] * len(pts)
        if n_run == n_tot and hold_steps > 0:
            for _ in range(hold_steps):
                pts.append(p1.copy())
                quats.append(qg.copy())
                grips.append(grip)
        return {"name": name, "points": pts, "grippers": grips, "quats": quats, "rot_step": rot_step}

    def _fresh_bumps(self, exclude_xy: Optional[np.ndarray] = None) -> list[Bump]:
        """Always allocate FRESH Bump objects (Stage.__post_init__ mutates kappa in place!)."""
        bumps = []
        pts = []
        if self.scene.cube_xy is not None:
            pts.append(("cube", self.cube_xy, np.array([0.045, 0.045, 0.06])))
        for t in self.scene.tools:
            pts.append((f"tool_{t.kind}", t.handle_xy, np.array([0.05, 0.05, 0.05])))
        if self.scene.ball is not None:
            pts.append(("ball", self.scene.ball.xy, np.array([0.045, 0.045, 0.05])))
        for nm, xy, half in pts:
            if exclude_xy is not None and np.linalg.norm(xy - exclude_xy) < 0.06:
                continue
            bumps.append(Bump(nm, np.array([xy[0], xy[1], 0.03]), half))
        return bumps

    def _pick_tool_action_yaw(self, o, base_dir: np.ndarray, L_offset: float, z_act: float,
                              mode: str = "poke", path_end_xy: Optional[np.ndarray] = None,
                              lat_offset: float = 0.0) -> tuple[np.ndarray, float]:
        """Select smallest angle deviation from base_dir with valid IK & blue-ramp clearance."""
        base_ang = math.atan2(float(base_dir[1]), float(base_dir[0]))
        ramp = self.scene.ramp
        best = None
        best_cost = 1e9
        for deg in (0, 12, -12, 24, -24, 36, -36, 48, -48):
            ang = base_ang + math.radians(deg)
            u = np.array([math.cos(ang), math.sin(ang)])
            # For hook: u_rod = -u (TCP on target side); for poke: u_rod = +u (TCP behind cube)
            if mode == "hook":
                u_rod = -u
                v_rod = np.array([-u_rod[1], u_rod[0]])
                tcp_start = self.cube_xy - L_offset * u_rod - lat_offset * v_rod
                tcp_end = (path_end_xy if path_end_xy is not None else self.target_xy) - L_offset * u_rod - lat_offset * v_rod
            else:
                u_rod = u
                tcp_start = self.cube_xy - L_offset * u
                tcp_end = (path_end_xy if path_end_xy is not None else self.target_xy) - L_offset * u
            tcp_yaw = wrap_pi(math.atan2(float(u_rod[1]), float(u_rod[0])) + self.tool_flip_pi)
            q_act = quat_from_pitch_yaw(0.0, tcp_yaw)
            # Check IK at start, mid, end!
            p_s = np.array([tcp_start[0], tcp_start[1], z_act])
            p_m = np.array([0.5 * (tcp_start[0] + tcp_end[0]), 0.5 * (tcp_start[1] + tcp_end[1]), z_act])
            p_e = np.array([tcp_end[0], tcp_end[1], z_act])
            s1 = check_pose_ik(self.ep, p_s, q_act, o.q)
            if s1 is None:
                continue
            s2 = check_pose_ik(self.ep, p_m, q_act, s1)
            if s2 is None:
                continue
            s3 = check_pose_ik(self.ep, p_e, q_act, s2)
            if s3 is None:
                continue
            # Check ramp clearance along TCP and shaft points!
            ramp_pen = 0.0
            check_pts = np.vstack([
                np.linspace(tcp_start, tcp_end, 5),
                np.linspace(tcp_start + 0.5 * L_offset * u_rod, tcp_end + 0.5 * L_offset * u_rod, 5),
            ])
            if ramp is not None:
                hits = int(ramp.contains_xy(check_pts, margin=0.030).sum())
                ramp_pen += hits * 100.0
            # Penalize proximity to distractor tools / ball so arm/rod never bumps non-target tools!
            act_t = self._tool()
            for ot in self.scene.tools:
                if act_t is not None and np.linalg.norm(ot.handle_xy - act_t.handle_xy) < 0.03:
                    continue
                if float(np.min(np.linalg.norm(check_pts - ot.handle_xy[None, :], axis=1))) < 0.08:
                    ramp_pen += 60.0
            if self.scene.ball is not None:
                if float(np.min(np.linalg.norm(check_pts - self.scene.ball.xy[None, :], axis=1))) < 0.06:
                    ramp_pen += 60.0
            cost = abs(deg) + ramp_pen + 5.0 * max(0.0, abs(float(s1[6])) - 2.4)
            if cost < best_cost:
                best_cost = cost
                best = (u, tcp_yaw)
        if best is not None:
            return best
        u = _unit2(base_dir)
        u_rod = -u if mode == "hook" else u
        return u, wrap_pi(math.atan2(float(u_rod[1]), float(u_rod[0])) + self.tool_flip_pi)

    # ---- Runtime Interface: stage() ----
    def stage(self) -> Stage:
        # Policy-active W_k stages (original cube/peg grasp & cube placement, plus brief W_k grasp window on Plus)
        if self.phase == "orig_grasp_cube":
            g = np.array([self.cube_xy[0], self.cube_xy[1], 0.04])
            return Stage("orig_grasp_cube", g, [0.02, 0.02, 0.025],
                         Workspace(g, 0.07, 0.16, guard=0.5),
                         self._fresh_bumps(exclude_xy=self.cube_xy),
                         prompt=PROMPT_PICK_CUBE, gripper=1.0, transit_z=0.18)

        if self.phase == "orig_place_cube":
            g = np.array([self.target_xy[0], self.target_xy[1], 0.055])
            return Stage("orig_place_cube", g, [0.02, 0.02, 0.03],
                         Workspace(g, 0.07, 0.18),
                         [], prompt=PROMPT_PLACE_CUBE, gripper=-1.0, transit_z=0.18)

        if self.phase == "orig_grasp_peg":
            t = self._tool()
            pxy = t.handle_xy if t is not None else np.array([0.0, 0.2])
            g = np.array([pxy[0], pxy[1], 0.035])
            y_des = t.yaw if t is not None else 0.0
            tcp_y, flip = pick_joint7_safe_yaw(self.ep, g, y_des, self.ep.obs.q)
            self.tool_flip_pi = flip
            return Stage("orig_grasp_peg", g, [0.02, 0.02, 0.025],
                         Workspace(g, 0.06, 0.15, guard=0.5),
                         self._fresh_bumps(exclude_xy=pxy),
                         prompt=PROMPT_PICK_PEG, gripper=1.0, transit_z=0.18,
                         quat=quat_from_pitch_yaw(0.0, tcp_y), rot_step=0.06)

        # Degenerate empty-W_k channel-potential stage for field-driven tool/ball/cue/push motions
        g = np.asarray(self.ep.obs.p, dtype=float)
        grip = -1.0 if self.expect_holding else 1.0
        return Stage(self.phase, g, [0.015, 0.015, 0.015], Workspace(g, 0.0, 0.0), [],
                     prompt=self.ctx.instruction, gripper=grip, transit_z=0.22)

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def on_decision(self, dec: dict):
        if dec.get("inside_workspace"):
            self.wk_steps += 16

    # ---- Runtime Interface: forced_plan(o) ----
    def forced_plan(self, o) -> Optional[dict]:
        # Hold while premise monitor is actively resolving
        if self.monitor.hold:
            return self._linear_plan("hold_premise", o, o.p, -1.0 if self.expect_holding else 1.0,
                                     speed=0.05, max_chunk=4)

        # ==================== ORIGINAL: grasp_putdown ====================
        if self.phase == "orig_grasp_cube":
            if o.finger < 0.005:
                return self._linear_plan("reopen_before_cube_grasp", o, np.array([self.cube_xy[0], self.cube_xy[1], 0.12]),
                                         1.0, quat_from_pitch_yaw(0.0, 0.0), speed=0.18, max_chunk=12)
            # Let pi0.5 execute inside W_k; only intervene if hovered/stalled > 48 steps in W_k!
            if self.wk_steps >= 48 and np.linalg.norm(o.p[:2] - self.cube_xy) < 0.07:
                if self.substep == 0:
                    self.substep = 1
                    return self._linear_plan("pre_grasp_cube", o, np.array([self.cube_xy[0], self.cube_xy[1], 0.020]),
                                             1.0, quat_from_pitch_yaw(0.0, 0.0), speed=0.12, max_chunk=16)
                self.substep = 0
                self.wk_steps = 0
                self.grasp_confirm = 0
                return self._linear_plan("contact: closes the gripper on cube", o,
                                         np.array([self.cube_xy[0], self.cube_xy[1], 0.019]),
                                         -1.0, quat_from_pitch_yaw(0.0, 0.0), speed=0.05, max_chunk=4, hold_steps=6)
            return None

        if self.phase == "orig_lift_cube":
            return self._linear_plan("lift_cube_clear", o, np.array([o.p[0], o.p[1], 0.14]),
                                     -1.0, None, speed=0.14, max_chunk=14)

        if self.phase == "orig_place_cube":
            if self.wk_steps >= 40 and np.linalg.norm(o.p[:2] - self.target_xy) < 0.06:
                if self.substep == 0:
                    self.substep = 1
                    return self._linear_plan("lower_cube_target", o, np.array([self.target_xy[0], self.target_xy[1], 0.036]),
                                             -1.0, quat_from_pitch_yaw(0.0, 0.0), speed=0.10, max_chunk=12)
                self.substep = 2
                return self._linear_plan("open_release_cube", o, np.array([self.target_xy[0], self.target_xy[1], 0.14]),
                                         1.0, quat_from_pitch_yaw(0.0, 0.0), speed=0.12, max_chunk=14, hold_steps=4)
            return None

        # ==================== ORIGINAL: gripper_push ====================
        if self.phase == "orig_close_fist":
            p_air = np.array([o.p[0], o.p[1], max(0.18, float(o.p[2]))])
            return self._linear_plan("close_fist", o, p_air, -1.0, quat_from_pitch_yaw(0.0, 0.0),
                                     speed=0.15, max_chunk=8, hold_steps=6)

        if self.phase == "orig_align_push":
            dir_ct = _unit2(self.target_xy - self.cube_xy)
            p_behind = self.cube_xy - 0.068 * dir_ct
            yaw_raw = math.atan2(float(dir_ct[1]), float(dir_ct[0]))
            yaw_p, _ = pick_joint7_safe_yaw(self.ep, np.array([p_behind[0], p_behind[1], 0.03]), yaw_raw, o.q)
            self.active_yaw = yaw_p
            qp = quat_from_pitch_yaw(0.0, yaw_p)
            if self.substep == 0:
                if np.linalg.norm(o.p[:2] - p_behind) < 0.018:
                    self.substep = 1
                else:
                    return self._linear_plan("move_behind_cube", o, np.array([p_behind[0], p_behind[1], 0.14]),
                                             -1.0, qp, speed=0.18, max_chunk=16)
            return self._linear_plan("lower_behind_cube", o, np.array([p_behind[0], p_behind[1], 0.022]),
                                     -1.0, qp, speed=0.10, max_chunk=14)

        if self.phase == "orig_push_cube":
            dir_now = _unit2(self.target_xy - self.cube_xy)
            perp_now = np.array([-dir_now[1], dir_now[0]])
            lat_tcp = float(np.dot(o.p[:2] - self.cube_xy, perp_now))
            along_tcp = float(np.dot(o.p[:2] - self.cube_xy, dir_now))
            need_recenter = (self.substep > 0) or (abs(lat_tcp) > 0.020) or (along_tcp > -0.012) or (o.p[2] > 0.045)
            if need_recenter:
                p_back = self.cube_xy - 0.065 * dir_now
                if self.substep == 0:
                    self.push_recenter_count += 1
                    yaw_raw = wrap_pi(math.atan2(float(dir_now[1]), float(dir_now[0])) + np.pi / 2.0)
                    self.active_yaw, _ = pick_joint7_safe_yaw(self.ep, np.array([p_back[0], p_back[1], 0.03]), yaw_raw, o.q)
                    self.substep = 1
                qp = quat_from_pitch_yaw(0.0, self.active_yaw)
                if self.substep == 1:
                    if o.p[2] >= 0.095:
                        self.substep = 2
                    else:
                        return self._linear_plan("recenter_lift", o, np.array([o.p[0], o.p[1], 0.11]),
                                                 -1.0, qp, speed=0.18, max_chunk=12)
                if self.substep == 2:
                    if np.linalg.norm(o.p[:2] - p_back) < 0.015:
                        self.substep = 3
                    else:
                        return self._linear_plan("recenter_xy", o, np.array([p_back[0], p_back[1], 0.11]),
                                                 -1.0, qp, speed=0.20, max_chunk=18)
                if o.p[2] <= 0.028:
                    self.substep = 0
                else:
                    return self._linear_plan("recenter_down", o, np.array([p_back[0], p_back[1], 0.022]),
                                             -1.0, qp, speed=0.10, max_chunk=14)
            qp = quat_from_pitch_yaw(0.0, self.active_yaw)
            dist_rem = float(np.linalg.norm(self.target_xy - self.cube_xy))
            step_d = min(0.026, max(0.010, dist_rem))
            p_next = o.p[:2] + step_d * dir_now - 0.5 * lat_tcp * perp_now
            return self._linear_plan("contact: push_cube_gripper", o, np.array([p_next[0], p_next[1], 0.022]),
                                     -1.0, qp, speed=0.070, max_chunk=10)

        if self.phase == "orig_finish_open":
            p_up = np.array([o.p[0], o.p[1], max(0.10, float(o.p[2]))])
            return self._linear_plan("open_gripper_finish", o, p_up, 1.0, speed=0.14, max_chunk=8, hold_steps=10)

        # ==================== ORIGINAL: peg_push ====================
        if self.phase == "orig_grasp_peg":
            t = self._tool()
            if t is None:
                return None
            if o.finger < 0.005:
                return self._linear_plan("reopen_before_peg_grasp", o, np.array([t.handle_xy[0], t.handle_xy[1], 0.14]),
                                         1.0, speed=0.18, max_chunk=12)
            if self.wk_steps >= 24 and np.linalg.norm(o.p[:2] - t.handle_xy) < 0.07:
                tcp_y, flip = pick_joint7_safe_yaw(self.ep, np.array([t.handle_xy[0], t.handle_xy[1], 0.02]), t.yaw, o.q)
                self.tool_flip_pi = flip
                qg = quat_from_pitch_yaw(0.0, tcp_y)
                if self.substep == 0:
                    self.substep = 1
                    return self._linear_plan("pre_grasp_peg", o, np.array([t.handle_xy[0], t.handle_xy[1], 0.016]),
                                             1.0, qg, speed=0.12, max_chunk=16)
                self.substep = 0
                self.wk_steps = 0
                self.grasp_confirm = 0
                return self._linear_plan("contact: closes the gripper on peg", o,
                                         np.array([t.handle_xy[0], t.handle_xy[1], 0.015]),
                                         -1.0, qg, speed=0.05, max_chunk=4, hold_steps=6)
            return None

        if self.phase == "orig_lift_peg":
            return self._linear_plan("lift_peg", o, np.array([o.p[0], o.p[1], 0.17]), -1.0, speed=0.16, max_chunk=14)

        if self.phase == "orig_align_peg":
            dir_ct = _unit2(self.target_xy - self.cube_xy)
            # Orient peg perpendicular to dir_ct (broad broom sweep!)
            ang_broom = wrap_pi(math.atan2(float(dir_ct[1]), float(dir_ct[0])) + np.pi / 2.0)
            tcp_y, _ = pick_joint7_safe_yaw(self.ep, np.array([self.cube_xy[0], self.cube_xy[1], 0.03]), ang_broom, o.q)
            self.active_yaw = tcp_y
            qp = quat_from_pitch_yaw(0.0, tcp_y)
            p_behind = self.cube_xy - 0.062 * dir_ct
            if self.substep == 0:
                if np.linalg.norm(o.p[:2] - p_behind) < 0.018:
                    self.substep = 1
                else:
                    return self._linear_plan("move_peg_behind", o, np.array([p_behind[0], p_behind[1], 0.16]),
                                             -1.0, qp, speed=0.18, max_chunk=18)
            return self._linear_plan("lower_peg_behind", o, np.array([p_behind[0], p_behind[1], 0.022]),
                                     -1.0, qp, speed=0.10, max_chunk=14)

        if self.phase == "orig_push_peg":
            dir_now = _unit2(self.target_xy - self.cube_xy)
            perp_now = np.array([-dir_now[1], dir_now[0]])
            lat_shifts = [0.0, 0.040, -0.040, 0.020, -0.020]
            lat_bias = lat_shifts[self.push_recenter_count % len(lat_shifts)]
            lat_tcp = float(np.dot(o.p[:2] - self.cube_xy, perp_now)) - lat_bias
            along_tcp = float(np.dot(o.p[:2] - self.cube_xy, dir_now))
            need_recenter = (self.substep > 0) or (abs(lat_tcp) > 0.035) or (along_tcp > 0.010) or (o.p[2] > 0.045)
            if need_recenter:
                if self.substep == 0:
                    self.push_recenter_count += 1
                    ang_broom = wrap_pi(math.atan2(float(dir_now[1]), float(dir_now[0])) + np.pi / 2.0)
                    self.active_yaw, _ = pick_joint7_safe_yaw(self.ep, np.array([self.cube_xy[0], self.cube_xy[1], 0.03]), ang_broom, o.q)
                    self.substep = 1
                lat_bias = lat_shifts[self.push_recenter_count % len(lat_shifts)]
                p_back = self.cube_xy - 0.066 * dir_now + lat_bias * perp_now
                qp = quat_from_pitch_yaw(0.0, self.active_yaw)
                if self.substep == 1:
                    if o.p[2] >= 0.105:
                        self.substep = 2
                    else:
                        return self._linear_plan("peg_recenter_up", o, np.array([o.p[0], o.p[1], 0.12]), -1.0, qp, speed=0.18, max_chunk=12)
                if self.substep == 2:
                    if np.linalg.norm(o.p[:2] - p_back) < 0.016:
                        self.substep = 3
                    else:
                        return self._linear_plan("peg_recenter_xy", o, np.array([p_back[0], p_back[1], 0.12]), -1.0, qp, speed=0.20, max_chunk=18)
                if o.p[2] <= 0.028:
                    self.substep = 0
                else:
                    return self._linear_plan("peg_recenter_down", o, np.array([p_back[0], p_back[1], 0.022]), -1.0, qp, speed=0.10, max_chunk=14)
            qp = quat_from_pitch_yaw(0.0, self.active_yaw)
            dist_rem = float(np.linalg.norm(self.target_xy - self.cube_xy))
            step_d = min(0.026, max(0.010, dist_rem))
            p_next = o.p[:2] + step_d * dir_now - 0.4 * lat_tcp * perp_now
            return self._linear_plan("contact: push_cube_peg", o, np.array([p_next[0], p_next[1], 0.022]),
                                     -1.0, qp, speed=0.070, max_chunk=10)

        # ==================== PLUS: hook / poke / scoop grasp & lift ====================
        if self.phase == "plus_grasp_tool":
            t = self._tool()
            if t is None:
                return None
            # Small lateral retry offset if previous grasp closed empty
            off_try = [np.zeros(2), np.array([0.006, 0.0]), np.array([-0.006, 0.0]), np.array([0.0, 0.006])][self.grasp_attempts % 4]
            hxy = t.handle_xy + off_try
            z_g = 0.030 if self.method == "scoop" else 0.016
            if self.substep == 0:
                tcp_y, flip = pick_joint7_safe_yaw(self.ep, np.array([hxy[0], hxy[1], z_g]), t.yaw, o.q,
                                                   prefer_zero_flip=(self.method == "scoop"))
                self.active_yaw = tcp_y
                self.tool_flip_pi = flip
                self.pitch_sign = -1.0 if flip > 1.0 else 1.0
                self.substep = 1
            qg = quat_from_pitch_yaw(0.0, self.active_yaw)
            if self.substep == 1:
                p_above = np.array([hxy[0], hxy[1], 0.16])
                if np.linalg.norm(o.p[:2] - hxy) < 0.012 and abs(o.p[2] - 0.16) < 0.025:
                    self.substep = 2
                else:
                    return self._linear_plan("approach_tool_handle", o, p_above, 1.0, qg, speed=0.20, rot_step=0.08, max_chunk=20)
            if self.substep == 2:
                p_g = np.array([hxy[0], hxy[1], z_g])
                if np.linalg.norm(o.p - p_g) < 0.008:
                    self.substep = 3
                else:
                    return self._linear_plan("descend_tool_handle", o, p_g, 1.0, qg, speed=0.10, rot_step=0.06, max_chunk=16)
            p_g = np.array([hxy[0], hxy[1], z_g])
            return self._linear_plan("contact: closes the gripper on tool handle", o, p_g, -1.0, qg,
                                     speed=0.04, max_chunk=4, hold_steps=8)

        if self.phase == "plus_lift_tool":
            z_lift = max(0.22, (self.scene.ramp.z_max + 0.05) if self.scene.ramp else 0.22)
            qg = quat_from_pitch_yaw(0.0, self.active_yaw)
            return self._linear_plan("lift_tool", o, np.array([o.p[0], o.p[1], z_lift]), -1.0, qg,
                                     speed=0.16, max_chunk=16)

        # ==================== PLUS: hook ====================
        if self.phase == "hook_align":
            t = self._tool()
            tip_d = t.tip_dist if t is not None else 0.28
            # Place crossbar ~4.2cm beyond cube center (~2.2cm behind cube rear face) so it drops cleanly onto table!
            L_pull = max(0.14, tip_d - 0.042)
            h_lat = t.head_lat if t is not None else 0.0
            z_hi = max(0.22, (self.scene.ramp.z_max + 0.05) if self.scene.ramp else 0.22)
            if self.substep == 0:
                dir_ct = _unit2(self.target_xy - self.cube_xy)
                u_pull, tcp_y = self._pick_tool_action_yaw(o, dir_ct, L_pull, 0.023, mode="hook", lat_offset=h_lat)
                self.hook_u = u_pull
                self.active_yaw = tcp_y
                self.active_pitch = 0.0
                self.hook_L = L_pull
                self.hook_lat = h_lat
                self.log(f"mc hook align: L={L_pull:.3f} head_lat={h_lat:+.4f} u_pull={np.round(u_pull,3)} yaw={math.degrees(tcp_y):.1f} ps={self.pitch_sign:+.0f}")
                self.substep = 1
            qg = quat_from_pitch_yaw(0.0, self.active_yaw)
            u_rod = -self.hook_u
            v_rod = np.array([-u_rod[1], u_rod[0]])
            # Place the U-pocket center (NOT the shaft!) over cube_xy so the shaft stays |head_lat| clear of the cube!
            tcp_start = self.cube_xy - self.hook_L * u_rod - self.hook_lat * v_rod
            if self.substep == 1:
                p_hi = np.array([tcp_start[0], tcp_start[1], z_hi])
                q_now = self.ep.kin.fk_pose(o.q)[1]
                ang_err = 2.0 * math.acos(min(1.0, abs(float(np.dot(q_now, qg)))))
                if np.linalg.norm(o.p[:2] - tcp_start) < 0.014 and ang_err < 0.08:
                    self.substep = 2
                else:
                    return self._linear_plan("align_hook_above", o, p_hi, -1.0, qg, speed=0.18, rot_step=0.07, max_chunk=20)
            p_lo = np.array([tcp_start[0], tcp_start[1], 0.022])
            return self._linear_plan("lower_hook_around_cube", o, p_lo, -1.0, qg, speed=0.09, rot_step=0.04, max_chunk=16)

        if self.phase == "hook_pull":
            # Press hook tip flush onto table (+0.10 rad * pitch_sign, matching ep0 expert -5.6 deg) so crossbar NEVER rides over cube!
            self.active_pitch = 0.10 * self.pitch_sign
            qg = quat_from_pitch_yaw(self.active_pitch, self.active_yaw)
            if self.substep == 0:
                self.substep = 1
                return self._linear_plan("hook_seat_tip", o, np.array([o.p[0], o.p[1], 0.023]),
                                         -1.0, qg, speed=0.04, rot_step=0.03, max_chunk=10, hold_steps=4)
            u_rod = -self.hook_u
            v_rod = np.array([-u_rod[1], u_rod[0]])
            dir_now = _unit2(self.target_xy - self.cube_xy)
            perp_now = np.array([-dir_now[1], dir_now[0]])
            dist_rem = float(np.linalg.norm(self.target_xy - self.cube_xy))
            # Advance monotonically from current TCP (taking up crossbar slack cleanly without deadlocking on cube_xy!)
            pocket_now = o.p[:2] + self.hook_L * u_rod + self.hook_lat * v_rod
            lat_err = float(np.dot(pocket_now - self.cube_xy, perp_now))
            along_rem = float(np.dot(self.target_xy - pocket_now, dir_now))
            step_d = min(0.026, max(0.012, min(dist_rem + 0.030, max(0.012, along_rem + 0.030))))
            p_next = o.p[:2] + step_d * dir_now - float(np.clip(0.45 * lat_err, -0.010, 0.010)) * perp_now
            # Cap pocket travel at +5.0cm past target_xy (covers crossbar slack so cube reaches bullseye)
            pocket_next = p_next + self.hook_L * u_rod + self.hook_lat * v_rod
            if float(np.dot(pocket_next - self.target_xy, dir_now)) > 0.050:
                p_next = self.target_xy + 0.050 * dir_now - self.hook_L * u_rod - self.hook_lat * v_rod
            return self._linear_plan("contact: pull_cube_hook", o, np.array([p_next[0], p_next[1], 0.023]),
                                     -1.0, qg, speed=0.050, rot_step=0.03, max_chunk=12)

        if self.phase == "plus_finish_hold":
            qg = quat_from_pitch_yaw(self.active_pitch, self.active_yaw)
            z_fin = max(0.06, float(o.p[2])) if self.method in ("hook", "poke") else float(o.p[2])
            return self._linear_plan("finish_dwell", o, np.array([o.p[0], o.p[1], z_fin]),
                                     -1.0 if self.expect_holding else 1.0, qg, speed=0.06, max_chunk=12, hold_steps=10)

        # ==================== PLUS: poke ====================
        if self.phase == "poke_align":
            t = self._tool()
            tip_d = t.tip_dist if t is not None else 0.32
            L_push = tip_d + 0.036
            z_hi = max(0.22, (self.scene.ramp.z_max + 0.05) if self.scene.ramp else 0.22)
            if self.substep == 0:
                dir_ct = _unit2(self.target_xy - self.cube_xy)
                u_push, tcp_y = self._pick_tool_action_yaw(o, dir_ct, L_push, 0.023, mode="poke")
                self.poke_u = u_push
                self.active_yaw = tcp_y
                self.poke_tip_d = tip_d
                self.substep = 1
            qg = quat_from_pitch_yaw(0.0, self.active_yaw)
            tcp_start = self.cube_xy - (self.poke_tip_d + 0.036) * self.poke_u
            if self.substep == 1:
                p_hi = np.array([tcp_start[0], tcp_start[1], z_hi])
                q_now = self.ep.kin.fk_pose(o.q)[1]
                ang_err = 2.0 * math.acos(min(1.0, abs(float(np.dot(q_now, qg)))))
                if np.linalg.norm(o.p[:2] - tcp_start) < 0.014 and ang_err < 0.08:
                    self.substep = 2
                else:
                    return self._linear_plan("align_poke_above", o, p_hi, -1.0, qg, speed=0.18, rot_step=0.07, max_chunk=20)
            p_lo = np.array([tcp_start[0], tcp_start[1], 0.023])
            return self._linear_plan("lower_poke_behind_cube", o, p_lo, -1.0, qg, speed=0.09, rot_step=0.04, max_chunk=16)

        if self.phase == "poke_push":
            qg = quat_from_pitch_yaw(0.0, self.active_yaw)
            dir_now = _unit2(self.target_xy - self.cube_xy)
            perp_now = np.array([-dir_now[1], dir_now[0]])
            # Current ball tip position
            tip_xy = o.p[:2] + self.poke_tip_d * self.poke_u
            lat_err = float(np.dot(tip_xy - self.cube_xy, perp_now))
            along_err = float(np.dot(tip_xy - self.cube_xy, dir_now))
            # If ball tip slipped sideways off cube (> 1.8cm) or got ahead of cube -> back up & re-center cleanly!
            need_recenter = (self.substep > 0) or (
                (abs(lat_err) > 0.018 or along_err > 0.005 or o.p[2] > 0.045) and self.push_recenter_count < 8
            )
            if need_recenter:
                p_recenter = self.cube_xy - 0.042 * dir_now - self.poke_tip_d * self.poke_u
                if self.substep == 0:
                    self.push_recenter_count += 1
                    self.poke_hop_z = 0.14 if along_err > 0.005 else 0.036
                    self.substep = 1
                z_hop = self.poke_hop_z
                if self.substep == 1:
                    p_back = o.p[:2] - 0.032 * dir_now
                    self.substep = 2
                    return self._linear_plan("poke_backup", o, np.array([p_back[0], p_back[1], z_hop]),
                                             -1.0, qg, speed=0.14, max_chunk=14)
                if self.substep == 2:
                    if np.linalg.norm(o.p[:2] - p_recenter) < 0.015:
                        self.substep = 3
                    else:
                        return self._linear_plan("poke_recenter_hi", o, np.array([p_recenter[0], p_recenter[1], z_hop]),
                                                 -1.0, qg, speed=0.16, max_chunk=16)
                if o.p[2] <= 0.028:
                    self.substep = 0
                else:
                    return self._linear_plan("poke_recenter_down", o, np.array([p_recenter[0], p_recenter[1], 0.023]),
                                             -1.0, qg, speed=0.10, max_chunk=14)
            dist_rem = float(np.linalg.norm(self.target_xy - self.cube_xy))
            step_d = min(0.020, max(0.008, dist_rem))
            # Aim tip slightly behind cube center along dir_now + gentle lateral correction
            tip_des = tip_xy + step_d * dir_now - 0.65 * lat_err * perp_now
            p_next = tip_des - self.poke_tip_d * self.poke_u
            return self._linear_plan("contact: push_cube_poke", o, np.array([p_next[0], p_next[1], 0.023]),
                                     -1.0, qg, speed=0.045, max_chunk=10)

        # ==================== PLUS: scoop ====================
        if self.phase == "scoop_align":
            t = self._tool()
            pan_tip = (t.tip_dist + 0.025) if t is not None else 0.155
            pan_c = t.pan_center_dist if t is not None else 0.11
            self.scoop_tip_d = pan_tip
            self.scoop_center_d = pan_c
            ramp = self.scene.ramp
            z_hi = max(0.21, (ramp.z_max + 0.05) if ramp else 0.21)
            u_load = ramp.uphill if ramp is not None else _unit2(self.target_xy - self.cube_xy)
            self.scoop_u = u_load
            self.active_yaw = wrap_pi(math.atan2(float(u_load[1]), float(u_load[0])) + self.tool_flip_pi)
            self.active_pitch = 0.13 * self.pitch_sign
            q_load = quat_from_pitch_yaw(self.active_pitch, self.active_yaw)
            tcp_start = self.cube_xy - (pan_tip + 0.060) * u_load
            if self.substep == 0:
                p_hi = np.array([tcp_start[0], tcp_start[1], z_hi])
                q_now = self.ep.kin.fk_pose(o.q)[1]
                ang_err = 2.0 * math.acos(min(1.0, abs(float(np.dot(q_now, q_load)))))
                if np.linalg.norm(o.p[:2] - tcp_start) < 0.015 and ang_err < 0.08:
                    self.substep = 1
                else:
                    return self._linear_plan("align_scoop_above", o, p_hi, -1.0, q_load, speed=0.18, rot_step=0.07, max_chunk=20)
            p_lo = np.array([tcp_start[0], tcp_start[1], 0.052])
            return self._linear_plan("lower_scoop_behind_cube", o, p_lo, -1.0, q_load, speed=0.10, rot_step=0.05, max_chunk=16)

        if self.phase == "scoop_load":
            ramp = self.scene.ramp
            u_load = self.scoop_u
            # Push forward until pan lip reaches ramp toe (pushing cube into ramp so it slides into pan!)
            if ramp is not None:
                s_toe = float(np.dot(ramp.toe_xy, u_load))
                s_cube = float(np.dot(self.cube_xy, u_load))
                # Distance cube needs to travel to hit ramp toe + 2.5cm scoop-under nudge
                s_lip_goal = max(s_cube + 0.04, s_toe + 0.012)
                s_tcp_goal = s_lip_goal - self.scoop_tip_d
                lat_cube = float(np.dot(self.cube_xy, np.array([-u_load[1], u_load[0]])))
                perp_l = np.array([-u_load[1], u_load[0]])
                tcp_goal = s_tcp_goal * u_load + lat_cube * perp_l
            else:
                tcp_goal = self.cube_xy - (self.scoop_center_d - 0.02) * u_load
            if self.substep == 0:
                q_l1 = quat_from_pitch_yaw(0.13 * self.pitch_sign, self.active_yaw)
                tcp_pre = tcp_goal - 0.025 * u_load
                if np.linalg.norm(o.p[:2] - tcp_pre) < 0.012:
                    self.substep = 1
                else:
                    return self._linear_plan("contact: scoop_push_to_ramp", o, np.array([tcp_pre[0], tcp_pre[1], 0.052]),
                                             -1.0, q_l1, speed=0.065, max_chunk=16)
            if self.substep == 1:
                # Deeper lip pitch (+0.18 rad) to slide pan lip cleanly under cube against ramp!
                self.active_pitch = 0.18 * self.pitch_sign
                q_l2 = quat_from_pitch_yaw(self.active_pitch, self.active_yaw)
                if np.linalg.norm(o.p[:2] - tcp_goal) < 0.008:
                    self.substep = 2
                else:
                    return self._linear_plan("contact: scoop_nudge_under", o, np.array([tcp_goal[0], tcp_goal[1], 0.052]),
                                             -1.0, q_l2, speed=0.035, max_chunk=14, hold_steps=4)
            # Level pan & pull back 2cm & lift to verify load!
            self.active_pitch = 0.03 * self.pitch_sign
            q_lvl = quat_from_pitch_yaw(self.active_pitch, self.active_yaw)
            p_ver = np.array([o.p[0] - 0.022 * u_load[0], o.p[1] - 0.022 * u_load[1], 0.095])
            return self._linear_plan("scoop_lift_verify", o, p_ver, -1.0, q_lvl, speed=0.08, rot_step=0.05, max_chunk=16, hold_steps=4)

        if self.phase == "scoop_carry":
            ramp = self.scene.ramp
            z_carry = max(0.19, (ramp.z_max + 0.05) if ramp else 0.19)
            self.active_pitch = 0.03 * self.pitch_sign
            if self.substep == 0:
                q_c = quat_from_pitch_yaw(self.active_pitch, self.active_yaw)
                if o.p[2] >= z_carry - 0.015:
                    self.substep = 1
                else:
                    return self._linear_plan("scoop_lift_carry", o, np.array([o.p[0], o.p[1], z_carry]),
                                             -1.0, q_c, speed=0.14, max_chunk=16)
            # Pick IK-safe dump yaw (prefer current yaw or heading toward target)
            if self.substep == 1:
                best_y = self.active_yaw
                best_xy = self.target_xy - (self.scoop_tip_d + 0.020) * self.scoop_u
                cand_angs = [
                    math.atan2(float(self.scoop_u[1]), float(self.scoop_u[0])),
                    math.atan2(float(self.target_xy[1] - o.p[1]), float(self.target_xy[0] - o.p[0])),
                    0.0, np.pi / 2, -np.pi / 2, np.pi,
                ]
                for ang in cand_angs:
                    u_d = np.array([math.cos(ang), math.sin(ang)])
                    y_try = wrap_pi(ang + self.tool_flip_pi)
                    xy_try = self.target_xy - (self.scoop_tip_d + 0.020) * u_d
                    if check_pose_ik(self.ep, np.array([xy_try[0], xy_try[1], 0.11]),
                                     quat_from_pitch_yaw(0.35 * self.pitch_sign, y_try), o.q) is not None:
                        best_y, best_xy = y_try, xy_try
                        break
                self.dump_yaw = best_y
                self.dump_tcp_xy = best_xy
                self.substep = 2
            q_d = quat_from_pitch_yaw(self.active_pitch, self.dump_yaw)
            return self._linear_plan("scoop_carry_to_target", o, np.array([self.dump_tcp_xy[0], self.dump_tcp_xy[1], z_carry]),
                                     -1.0, q_d, speed=0.20, rot_step=0.07, max_chunk=20)

        if self.phase == "scoop_dump":
            if self.substep == 0:
                q_low = quat_from_pitch_yaw(0.05 * self.pitch_sign, self.dump_yaw)
                p_low = np.array([self.dump_tcp_xy[0], self.dump_tcp_xy[1], 0.105])
                if np.linalg.norm(o.p - p_low) < 0.012:
                    self.substep = 1
                else:
                    return self._linear_plan("scoop_lower_target", o, p_low, -1.0, q_low, speed=0.10, max_chunk=16)
            dump_p = (0.35 if self.substep == 1 else 0.44) * self.pitch_sign
            self.active_pitch = dump_p
            self.active_yaw = self.dump_yaw
            q_tilt = quat_from_pitch_yaw(dump_p, self.dump_yaw)
            p_tilt = np.array([self.dump_tcp_xy[0], self.dump_tcp_xy[1], 0.135])
            return self._linear_plan("contact: scoop_dump_cube", o, p_tilt, -1.0, q_tilt,
                                     speed=0.06, rot_step=0.035, max_chunk=18, hold_steps=10)

        # ==================== PLUS: ball ====================
        if self.phase == "ball_grasp":
            b = self._ball()
            if b is None:
                return None
            off_try = [np.zeros(2), np.array([0.005, 0.0]), np.array([-0.005, 0.0]), np.array([0.0, 0.005])][self.grasp_attempts % 4]
            bxy = b.xy + off_try
            z_g = float(np.clip(b.radius + 0.002, 0.018, 0.035))
            qg = quat_from_pitch_yaw(0.0, np.pi / 2.0)
            if self.substep == 0:
                p_hi = np.array([bxy[0], bxy[1], 0.16])
                if np.linalg.norm(o.p[:2] - bxy) < 0.010 and abs(o.p[2] - 0.16) < 0.025:
                    self.substep = 1
                else:
                    return self._linear_plan("approach_ball", o, p_hi, 1.0, qg, speed=0.18, rot_step=0.07, max_chunk=20)
            if self.substep == 1:
                p_g = np.array([bxy[0], bxy[1], z_g])
                if np.linalg.norm(o.p - p_g) < 0.008:
                    self.substep = 2
                else:
                    return self._linear_plan("descend_ball", o, p_g, 1.0, qg, speed=0.10, max_chunk=16)
            return self._linear_plan("contact: closes the gripper on ball", o,
                                     np.array([bxy[0], bxy[1], z_g]), -1.0, qg, speed=0.04, max_chunk=4, hold_steps=8)

        if self.phase == "ball_carry_release":
            ramp = self.scene.ramp
            b = self._ball()
            if ramp is None or b is None:
                return None
            s_rel = float(np.clip(self.ball_h_drop / max(ramp.slope, 0.1), 0.030, max(0.040, ramp.length_xy - 0.022)))
            xy_rel = ramp.toe_xy + s_rel * ramp.uphill + self.ball_lat_rel * ramp.perp
            z_surf = ramp.z_at(xy_rel)
            z_rel = float(z_surf + b.radius + 0.004)
            z_hi = max(0.24, ramp.z_max + 0.07)
            # Align fingers perpendicular to ramp downhill (so fingers straddle ball laterally, never hitting the ramp slope!)
            ramp_yaw = math.atan2(float(ramp.downhill[1]), float(ramp.downhill[0]))
            tcp_y, _ = pick_joint7_safe_yaw(self.ep, np.array([xy_rel[0], xy_rel[1], z_rel]), ramp_yaw, o.q)
            self.active_yaw = tcp_y
            q_rel = quat_from_pitch_yaw(0.0, tcp_y)
            if self.substep == 0:
                if o.p[2] >= z_hi - 0.015:
                    self.substep = 1
                else:
                    return self._linear_plan("lift_ball", o, np.array([o.p[0], o.p[1], z_hi]), -1.0, speed=0.18, max_chunk=16)
            if self.substep == 1:
                if np.linalg.norm(o.p[:2] - xy_rel) < 0.010:
                    self.substep = 2
                else:
                    return self._linear_plan("carry_ball_over_ramp", o, np.array([xy_rel[0], xy_rel[1], z_hi]),
                                             -1.0, q_rel, speed=0.18, rot_step=0.07, max_chunk=20)
            if self.substep == 2:
                p_rel = np.array([xy_rel[0], xy_rel[1], z_rel])
                if np.linalg.norm(o.p - p_rel) < 0.008:
                    self.substep = 3
                else:
                    return self._linear_plan("lower_ball_to_ramp", o, p_rel, -1.0, q_rel, speed=0.09, max_chunk=16, hold_steps=6)
            if self.substep == 3:
                self.substep = 4
                self.expect_holding = False
                return self._linear_plan("release_ball", o, np.array([xy_rel[0], xy_rel[1], z_rel]),
                                         1.0, q_rel, speed=0.05, max_chunk=4, hold_steps=6)
            return self._linear_plan("retreat_after_ball_release", o, np.array([xy_rel[0], xy_rel[1], z_hi]),
                                     1.0, q_rel, speed=0.16, max_chunk=16)

        if self.phase == "ball_wait_outcome":
            return self._linear_plan("wait_ball_roll", o, o.p, 1.0, speed=0.05, max_chunk=8)

        # ==================== PLUS: cue ====================
        if self.phase == "cue_grasp":
            c = self._cue()
            if c is None:
                return None
            park_ang = math.atan2(float(c.parked_dir[1]), float(c.parked_dir[0]))
            if self.substep == 0:
                tcp_y, flip = pick_joint7_safe_yaw(self.ep, np.array([c.grip_xy[0], c.grip_xy[1], c.grip_z]), park_ang, o.q)
                self.active_yaw = tcp_y
                self.tool_flip_pi = flip
                self.cue_theta_now = park_ang
                self.substep = 1
            qg = quat_from_pitch_yaw(0.0, self.active_yaw)
            if self.substep == 1:
                p_hi = np.array([c.grip_xy[0], c.grip_xy[1], 0.28])
                if np.linalg.norm(o.p[:2] - c.grip_xy) < 0.012 and abs(o.p[2] - 0.28) < 0.025:
                    self.substep = 2
                else:
                    return self._linear_plan("approach_cue_grip", o, p_hi, 1.0, qg, speed=0.20, rot_step=0.08, max_chunk=20)
            if self.substep == 2:
                p_g = np.array([c.grip_xy[0], c.grip_xy[1], c.grip_z])
                if np.linalg.norm(o.p - p_g) < 0.008:
                    self.substep = 3
                else:
                    return self._linear_plan("descend_cue_grip", o, p_g, 1.0, qg, speed=0.10, max_chunk=16)
            return self._linear_plan("contact: closes the gripper on cue grip", o,
                                     np.array([c.grip_xy[0], c.grip_xy[1], c.grip_z]), -1.0, qg,
                                     speed=0.04, max_chunk=4, hold_steps=8)

        if self.phase == "cue_aim":
            c = self._cue()
            if c is None:
                return None
            # Aim straight from pivot through cube center (+ any conservative Trial-2 bias correction!)
            u_pc = _unit2(self.cube_xy - c.pivot_xy)
            self.cue_theta_aim = wrap_pi(math.atan2(float(u_pc[1]), float(u_pc[0])) + self.cue_aim_bias)
            v_gp = c.pivot_xy - o.p[:2]
            r_now = float(np.linalg.norm(v_gp))
            if r_now < 0.03:
                r_now = c.grip_radius
            theta_cur = math.atan2(float(v_gp[1]), float(v_gp[0]))
            d_th = wrap_pi(self.cue_theta_aim - theta_cur)
            if self.substep == 0:
                if abs(d_th) < 0.015 or (len(self.cue_aim_hist) >= 16 and np.linalg.norm(o.p[:2] - self.cue_aim_hist[-16]) < 0.0025 and (o.step - self.phase_enter_step) >= 35):
                    self.substep = 1
                else:
                    step_rad = math.radians(1.5)
                    n_tot = max(1, int(math.ceil(abs(d_th) / step_rad)))
                    n_run = min(n_tot, 14)
                    pts, quats, grips = [], [], []
                    for k in range(1, n_run + 1):
                        th = wrap_pi(theta_cur + d_th * (float(k) / float(n_tot)))
                        u_th = np.array([math.cos(th), math.sin(th)])
                        xy = c.pivot_xy - r_now * u_th
                        pts.append(np.array([xy[0], xy[1], c.grip_z]))
                        quats.append(quat_from_pitch_yaw(0.0, wrap_pi(th + self.tool_flip_pi)))
                        grips.append(-1.0)
                    self.active_yaw = wrap_pi(self.cue_theta_aim + self.tool_flip_pi)
                    return {"name": "contact: cue_aim_arc", "points": pts, "grippers": grips, "quats": quats, "rot_step": 0.04}
            # Substep 1: retract/cock back 1.6cm along -u_aim for full strike runway, then dwell 8 steps!
            u_aim = np.array([math.cos(self.cue_theta_aim), math.sin(self.cue_theta_aim)])
            self.active_yaw = wrap_pi(self.cue_theta_aim + self.tool_flip_pi)
            q_aim = quat_from_pitch_yaw(0.0, self.active_yaw)
            if self.substep == 1:
                self.substep = 2
                p_cock = np.array([o.p[0] - 0.016 * u_aim[0], o.p[1] - 0.016 * u_aim[1], c.grip_z])
                return self._linear_plan("contact: cue_cock_back", o, p_cock, -1.0, q_aim, speed=0.05, max_chunk=10, hold_steps=8)
            return self._linear_plan("cue_aim_dwell", o, o.p, -1.0, q_aim, speed=0.02, max_chunk=4, hold_steps=4)

        if self.phase == "cue_strike":
            c = self._cue()
            if c is None:
                return None
            u_aim = np.array([math.cos(self.cue_theta_aim), math.sin(self.cue_theta_aim)])
            q_aim = quat_from_pitch_yaw(0.0, wrap_pi(self.cue_theta_aim + self.tool_flip_pi))
            r_now = float(np.linalg.norm(c.pivot_xy - o.p[:2]))
            stroke_len = float(np.clip(max(r_now, c.grip_radius) * 1.05, 0.075, 0.125))
            # Exact Panda PD feedforward law (calibrated from ep4 + Start #2): v_actual ≈ 7.7 * lead_m!
            lead_m = float(np.clip(self.cue_v_strike / 9.0, 0.025, 0.140))
            ds_step = float(self.cue_v_strike * 0.05)
            # 3-4 aggressive PD-lead thrust ticks followed by braking & hold at stroke end
            p0_xy = o.p[:2].copy()
            pts, quats, grips = [], [], []
            # Exact discrete-time PD inverse (p_{k+1} = p_k + 0.385*(u_k - p_k)) -> hits v_strike on Tick 1-3!
            cmd_offsets = [
                min(stroke_len + 0.055, 1.00 * lead_m),
                min(stroke_len + 0.060, 1.00 * ds_step + 1.00 * lead_m),
                min(stroke_len + 0.060, 2.00 * ds_step + 1.00 * lead_m),
                min(stroke_len + 0.025, stroke_len + 0.20 * lead_m),
                stroke_len,
            ]
            q_seed = o.q
            for off in cmd_offsets:
                # Clamp offset down gently if extreme unseen seed approaches IK reach limit
                off_ok = off
                while off_ok > 0.02:
                    xy = p0_xy + off_ok * u_aim
                    sol = check_pose_ik(self.ep, np.array([xy[0], xy[1], c.grip_z]), q_aim, q_seed)
                    if sol is not None:
                        q_seed = sol
                        break
                    off_ok -= 0.015
                xy = p0_xy + off_ok * u_aim
                pts.append(np.array([xy[0], xy[1], c.grip_z]))
                quats.append(q_aim.copy())
                grips.append(-1.0)
            p_end = np.array([p0_xy[0] + stroke_len * u_aim[0], p0_xy[1] + stroke_len * u_aim[1], c.grip_z])
            for _ in range(10):
                pts.append(p_end.copy())
                quats.append(q_aim.copy())
                grips.append(-1.0)
            self.log(f"mc cue strike: v={self.cue_v_strike:.3f}m/s lead={lead_m:.4f}m stroke={stroke_len:.4f}m theta={self.cue_theta_aim:+.3f}")
            return {"name": "contact: cue_fast_strike", "points": pts, "grippers": grips, "quats": quats, "rot_step": 0.04}

        if self.phase == "cue_wait_outcome":
            return self._linear_plan("wait_cue_slide", o, o.p, -1.0,
                                     quat_from_pitch_yaw(0.0, self.active_yaw), speed=0.03, max_chunk=8)

        return None

    # ---- Trial 2 Auto-Reset Detection & Physics Calibration (ball & cue) ----
    def _handle_trial2_reset(self, o) -> list[str]:
        """Detect MoveCube automatic Trial 2 scene reset and recalibrate physics parameters."""
        if self.method not in ("ball", "cue") or self.trial >= 2:
            return []
        if self.phase not in ("ball_wait_outcome", "cue_wait_outcome"):
            return []
        if self.prev_tcp_p is None:
            return []
        jump = float(np.linalg.norm(o.p - self.prev_tcp_p))
        if jump > 0.14 and o.p[2] > 0.44 and o.finger > 0.034:
            self.trial = 2
            ev = [f"trial2_reset_detected(jump={jump:.2f}m)"]
            # Compute Trial 1 empirical outcome before re-parsing Trial 2 reset scene!
            dist_goal = float(np.linalg.norm(self.target_xy - self.cube0_xy))
            dir_ct = _unit2(self.target_xy - self.cube0_xy)
            perp_ct = np.array([-dir_ct[1], dir_ct[0]])
            disp = self.cube_settled_xy - self.cube0_xy
            d_actual = float(np.dot(disp, dir_ct))
            lat_actual = float(np.dot(disp, perp_ct))

            # Re-parse fresh Trial 2 reset scene (wrist is back at z=0.521m top-down!)
            new_scene = parse_scene(o.rgb, o.depth, o.extrinsic, o.wrist, o.wrist_depth, o.wrist_extrinsic,
                                    self.K_front, self.K_wrist)
            if new_scene.cube_xy is not None:
                self.scene = new_scene
                self.cube0_xy = new_scene.cube_xy.copy()
                self.cube_xy = new_scene.cube_xy.copy()
            if new_scene.target_xy is not None:
                self.target_xy = new_scene.target_xy.copy()
            self.candidates = build_candidates(self.scene)
            self.bound = next((c for c in self.candidates if c.kind == self.method), None)

            if self.method == "ball" and self.scene.ramp is not None:
                ramp = self.scene.ramp
                r_ball = self.scene.ball.radius if self.scene.ball else 0.022
                old_h, old_lat = self.ball_h_drop, self.ball_lat_rel
                if d_actual > 0.015:
                    scale = float(np.clip((dist_goal / d_actual) ** 1.12, 0.35, 2.6))
                    self.ball_h_drop = float(np.clip(old_h * scale, 0.015, max(0.025, ramp.z_max - 0.012)))
                    # Correct lateral deflection error
                    alpha_err = math.atan2(lat_actual, max(d_actual, 0.04))
                    lat_lim = max(0.01, ramp.width * 0.5 - r_ball - 0.014)
                    self.ball_lat_rel = float(np.clip(old_lat + float(np.clip(0.036 * alpha_err, -0.016, 0.016)), -lat_lim, lat_lim))
                else:
                    # Ball missed cube or didn't reach cube -> re-center on cube & boost drop height!
                    lat_cube = float(np.dot(self.cube0_xy - ramp.toe_xy, ramp.perp))
                    self.ball_lat_rel = float(np.clip(lat_cube, -ramp.width * 0.4, ramp.width * 0.4))
                    self.ball_h_drop = float(np.clip(max(old_h * 1.55, 0.58 * ramp.z_max), 0.025, max(0.030, ramp.z_max - 0.012)))
                self.log(f"mc BALL Trial 2 recalib: d_actual={d_actual:.3f}/{dist_goal:.3f}m lat={lat_actual:+.3f}m -> h_drop {old_h:.4f}->{self.ball_h_drop:.4f}, lat {old_lat:+.4f}->{self.ball_lat_rel:+.4f}")
                self.expect_holding = False
                self._set_phase("ball_grasp", o.step)

            elif self.method == "cue":
                old_v, old_b = self.cue_v_strike, self.cue_aim_bias
                self.cue_aim_hist = []
                if d_actual > 0.015:
                    scale = float(np.clip((dist_goal / d_actual) ** 0.42, 0.45, 2.0))
                    self.cue_v_strike = float(np.clip(old_v * scale, 0.22, 1.15))
                    # Subtract dtheta: if cube went CW (lat < 0, dtheta < 0), steer aim CCW (+bias) toward target!
                    if abs(lat_actual) > 0.022:
                        dtheta = math.atan2(lat_actual, max(d_actual, 0.05))
                        self.cue_aim_bias = float(np.clip(old_b - 0.12 * dtheta, -0.025, 0.025))
                else:
                    self.cue_v_strike = float(np.clip(old_v * 1.45, 0.40, 1.10))
                self.log(f"mc CUE Trial 2 recalib: d_actual={d_actual:.3f}/{dist_goal:.3f}m lat={lat_actual:+.3f}m -> v {old_v:.3f}->{self.cue_v_strike:.3f}, bias {old_b:+.3f}->{self.cue_aim_bias:+.3f}")
                self.expect_holding = False
                self._set_phase("cue_grasp", o.step)
            return ev
        return []

    # ---- Runtime Interface: update(o) ----
    def update(self, o) -> list[str]:
        ev = []
        # 1. Check automatic Trial 2 reset first!
        ev.extend(self._handle_trial2_reset(o))
        self.prev_tcp_p = o.p.copy()

        # 2. Live cube tracking (every 3 steps, or every step during outcome wait)
        if o.step % 3 == 0 or self.phase in ("ball_wait_outcome", "cue_wait_outcome", "scoop_load"):
            allow_up = self.phase in ("scoop_load", "scoop_carry", "scoop_dump", "orig_place_cube")
            cxy, cz = track_cube_live(o, self.scene.ramp, self.scene.cue, prev_xy=self.cube_xy,
                                      allow_elevated=allow_up, K_front=self.K_front)
            if cxy is not None:
                if np.linalg.norm(cxy - self.cube_settled_xy) < 0.004:
                    self.cube_still_steps += 1
                else:
                    self.cube_still_steps = 0
                self.cube_xy = cxy
                self.cube_z = cz
                self.cube_settled_xy = cxy.copy()
                self.last_cube_seen_step = o.step

        # 3. Update premise monitor
        self.monitor.update(o, o.step)

        dist_ct = float(np.linalg.norm(self.target_xy - self.cube_xy))
        steps_in_phase = o.step - self.phase_enter_step

        # 4. Phase transitions
        if self.phase == "orig_grasp_cube":
            if 0.006 < o.finger < 0.031 and o.cmd_gripper < 0:
                self.grasp_confirm += 1
            else:
                self.grasp_confirm = 0
            if self.grasp_confirm >= 4 and (o.p[2] > 0.045 or np.linalg.norm(o.p[:2] - self.cube_xy) < 0.045):
                self.expect_holding = True
                self._set_phase("orig_lift_cube", o.step)
                ev.append(f"orig_cube_grasped(f={o.finger:.4f})")

        elif self.phase == "orig_lift_cube":
            if o.p[2] >= 0.115:
                self._set_phase("orig_place_cube", o.step)
                ev.append("orig_cube_lifted")

        elif self.phase == "orig_place_cube":
            if o.finger > 0.034 and dist_ct < 0.055:
                self.expect_holding = False
                ev.append("orig_cube_placed")

        elif self.phase == "orig_close_fist":
            if o.finger < 0.006 and steps_in_phase >= 6:
                self._set_phase("orig_align_push", o.step)
                ev.append("fist_closed")

        elif self.phase == "orig_align_push":
            if self.substep >= 1 and o.p[2] < 0.030:
                self._set_phase("orig_push_cube", o.step)
                ev.append("aligned_for_push")

        elif self.phase == "orig_push_cube":
            if dist_ct < 0.020 or steps_in_phase > 380:
                self._set_phase("orig_finish_open", o.step)
                ev.append(f"push_reached_target(d={dist_ct:.3f})")

        elif self.phase == "orig_grasp_peg":
            if 0.005 < o.finger < 0.026 and o.cmd_gripper < 0:
                self.grasp_confirm += 1
            else:
                self.grasp_confirm = 0
            if self.grasp_confirm >= 4:
                self.expect_holding = True
                self._set_phase("orig_lift_peg", o.step)
                ev.append(f"orig_peg_grasped(f={o.finger:.4f})")

        elif self.phase == "orig_lift_peg":
            if o.p[2] > 0.145:
                self._set_phase("orig_align_peg", o.step)
                ev.append("orig_peg_lifted")

        elif self.phase == "orig_align_peg":
            if self.substep >= 1 and o.p[2] < 0.030:
                self._set_phase("orig_push_peg", o.step)
                ev.append("orig_peg_aligned")

        elif self.phase == "orig_push_peg":
            if dist_ct < 0.020 or steps_in_phase > 400:
                self.expect_holding = False
                self._set_phase("orig_finish_open", o.step)
                ev.append(f"orig_peg_push_done(d={dist_ct:.3f})")

        elif self.phase == "orig_finish_open":
            # If gripper opened and episode didn't succeed after 24 steps, push remaining gap!
            if steps_in_phase >= 24 and o.finger > 0.030 and dist_ct > 0.025 and self.method == "gripper_push":
                self._set_phase("orig_close_fist", o.step)
                ev.append(f"orig_finish_retry(d={dist_ct:.3f})")

        # ---- Plus tool grasp & lift ----
        elif self.phase == "plus_grasp_tool":
            if self.substep >= 3 and o.cmd_gripper < 0:
                if 0.005 < o.finger < 0.030:
                    self.grasp_confirm += 1
                else:
                    self.grasp_confirm = 0
                if self.grasp_confirm >= 4:
                    self.expect_holding = True
                    self._set_phase("plus_lift_tool", o.step)
                    ev.append(f"tool_grasped(f={o.finger:.4f})")
                elif o.finger <= 0.0045 and steps_in_phase > 25:
                    # Missed handle -> open & retry with offset!
                    self.grasp_attempts += 1
                    self.fc.fail(self.method, approach=f"grasp_{self.grasp_attempts}", why="empty_close")
                    self.substep = 1
                    ev.append(f"tool_grasp_empty_retry({self.grasp_attempts})")

        elif self.phase == "plus_lift_tool":
            z_need = max(0.20, (self.scene.ramp.z_max + 0.035) if self.scene.ramp else 0.20)
            if o.p[2] >= z_need:
                if self.method == "hook":
                    self._set_phase("hook_align", o.step)
                elif self.method == "poke":
                    self._set_phase("poke_align", o.step)
                elif self.method == "scoop":
                    self._set_phase("scoop_align", o.step)
                ev.append("tool_lifted")

        # ---- Plus hook ----
        elif self.phase == "hook_align":
            if self.substep >= 2 and o.p[2] <= 0.0245:
                self._set_phase("hook_pull", o.step)
                ev.append("hook_lowered")

        elif self.phase == "hook_pull":
            u_rod = -self.hook_u
            v_rod = np.array([-u_rod[1], u_rod[0]])
            pocket_now = o.p[:2] + self.hook_L * u_rod + self.hook_lat * v_rod
            dir_now = _unit2(self.target_xy - self.cube_xy)
            if dist_ct < 0.018 or steps_in_phase > 520:
                self._set_phase("plus_finish_hold", o.step)
                ev.append(f"hook_done(d={dist_ct:.3f})")
            elif float(np.dot(pocket_now - self.cube_xy, dir_now)) > 0.085 and dist_ct > 0.045 and self.push_recenter_count < 2:
                # Hook slipped past cube -> lift & re-hook cleanly!
                self.push_recenter_count += 1
                self._set_phase("plus_lift_tool", o.step)
                ev.append(f"hook_slip_retry({self.push_recenter_count})")

        # ---- Plus poke ----
        elif self.phase == "poke_align":
            if self.substep >= 2 and o.p[2] <= 0.030:
                self._set_phase("poke_push", o.step)
                ev.append("poke_lowered")

        elif self.phase == "poke_push":
            if dist_ct < 0.018 or steps_in_phase > 650:
                self._set_phase("plus_finish_hold", o.step)
                ev.append(f"poke_done(d={dist_ct:.3f})")

        # ---- Plus scoop ----
        elif self.phase == "scoop_align":
            if self.substep >= 1 and o.p[2] <= 0.056:
                self._set_phase("scoop_load", o.step)
                ev.append("scoop_lowered")

        elif self.phase == "scoop_load":
            if self.substep >= 2 and o.p[2] >= 0.085:
                in_wrist = check_cube_in_scoop_wrist(o)
                lifted_front = (self.cube_z > 0.058)
                self.log(f"mc scoop verify: in_wrist={in_wrist} cube_z={self.cube_z:.3f} attempt={self.scoop_attempts+1}")
                if in_wrist or lifted_front or self.scoop_attempts >= 2:
                    self._set_phase("scoop_carry", o.step)
                    ev.append(f"scoop_loaded(w={in_wrist},z={self.cube_z:.3f})")
                else:
                    self.scoop_attempts += 1
                    self._set_phase("scoop_align", o.step)
                    ev.append(f"scoop_empty_retry({self.scoop_attempts})")

        elif self.phase == "scoop_carry":
            if self.substep >= 2 and np.linalg.norm(o.p[:2] - self.dump_tcp_xy) < 0.018:
                self._set_phase("scoop_dump", o.step)
                ev.append("scoop_over_target")

        elif self.phase == "scoop_dump":
            if self.substep >= 1 and steps_in_phase > 45:
                if dist_ct < 0.045 and self.cube_z < 0.055:
                    self._set_phase("plus_finish_hold", o.step)
                    ev.append(f"scoop_dumped(d={dist_ct:.3f})")
                elif self.substep == 1 and steps_in_phase > 70:
                    self.substep = 2  # steeper dump angle!
                    ev.append("scoop_dump_steeper")

        # ---- Plus ball ----
        elif self.phase == "ball_grasp":
            if self.substep >= 2 and o.cmd_gripper < 0:
                if 0.010 < o.finger < 0.036:
                    self.grasp_confirm += 1
                else:
                    self.grasp_confirm = 0
                if self.grasp_confirm >= 4:
                    self.expect_holding = True
                    self._set_phase("ball_carry_release", o.step)
                    ev.append(f"ball_grasped(f={o.finger:.4f})")
                elif o.finger <= 0.008 and steps_in_phase > 25:
                    self.grasp_attempts += 1
                    self.substep = 0
                    ev.append(f"ball_grasp_empty_retry({self.grasp_attempts})")

        elif self.phase == "ball_carry_release":
            ramp = self.scene.ramp
            z_hi = max(0.22, (ramp.z_max + 0.05) if ramp else 0.22)
            if self.substep >= 4 and o.p[2] >= z_hi - 0.015:
                self._set_phase("ball_wait_outcome", o.step)
                ev.append("ball_released_waiting")

        # ---- Plus cue ----
        elif self.phase == "cue_grasp":
            if self.substep >= 3 and o.cmd_gripper < 0:
                if 0.005 < o.finger < 0.030:
                    self.grasp_confirm += 1
                else:
                    self.grasp_confirm = 0
                if self.grasp_confirm >= 4:
                    self.expect_holding = True
                    self._set_phase("cue_aim", o.step)
                    ev.append(f"cue_grasped(f={o.finger:.4f})")
                elif o.finger <= 0.0045 and steps_in_phase > 25:
                    self.grasp_attempts += 1
                    self.substep = 1
                    ev.append(f"cue_grasp_empty_retry({self.grasp_attempts})")

        elif self.phase == "cue_aim":
            self.cue_aim_hist.append(o.p[:2].copy())
            if self.substep >= 2 and steps_in_phase >= 20:
                self._set_phase("cue_strike", o.step)
                ev.append("cue_aimed_and_cocked")
            elif steps_in_phase > 120:
                self._set_phase("cue_strike", o.step)
                ev.append("cue_aim_timeout_strike")

        elif self.phase == "cue_strike":
            if steps_in_phase >= 10:
                self._set_phase("cue_wait_outcome", o.step)
                ev.append("cue_struck_waiting")

        return ev

    def ledger(self) -> dict:
        return {
            "method": self.method,
            "is_plus": self.scene.is_plus,
            "phase": self.phase,
            "trial": self.trial,
            "vlm_used": self.va.vlm_used,
            "vlm_result": self.va.vlm_result,
            "va_reasons": self.va.reasons,
            "ball_params": {"h_drop": self.ball_h_drop, "lat_rel": self.ball_lat_rel} if self.method == "ball" else None,
            "cue_params": {"v_strike": self.cue_v_strike, "aim_bias": self.cue_aim_bias} if self.method == "cue" else None,
            "grasp_attempts": self.grasp_attempts,
            "push_recenter": self.push_recenter_count,
            "failures": self.fc.summary(),
            "ladder": self.ladder.counts(),
            "premises": self.monitor.ledger(),
        }
