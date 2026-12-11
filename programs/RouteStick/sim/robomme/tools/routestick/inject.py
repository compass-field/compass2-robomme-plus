"""Scene/observation injector for original RoboMME RouteStick (M5 stress & Plus-pattern suites).

Used only by tools/fake_plus/fake_plus_sim.py (never imported by the method). May read and edit
ORIGINAL RoboMME simulator state to reproduce Plus patterns and harder stress tests while keeping
the original evaluator consistent with the injected scene.
"""
from __future__ import annotations

import math
import numpy as np
import sapien
import torch
from mani_skill.utils.geometry.rotation_conversions import euler_angles_to_matrix, matrix_to_quaternion


def _arr(x):
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=float)


def _quat_to_rpy(q):
    w, x, y, z = [float(v) for v in q]
    sinr = 2.0 * (w * x + y * z)
    cosr = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr, cosr)
    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(sinp)
    siny = 2.0 * (w * z + x * y)
    cosy = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny, cosy)
    return np.array([roll, pitch, yaw], dtype=float)


class RouteStickInjector:
    def __init__(self, env, spec: dict, log=print):
        self.env = env
        self.u = env.unwrapped
        self.spec = dict(spec)
        self.log = log
        self._patch_calls = 0
        self._stepped = False
        self._cleared_home_trace = False
        self._mid_applied = False
        self._rng = np.random.default_rng(int(spec.get("rng_seed", 42)))
        self.record = {"spec": dict(spec), "applied": []}

        # Apply execution-start physical scene changes right after env.reset() (conditioning video already recorded)
        if any(k in spec for k in ("shift_xy", "rot_deg", "scale", "board_z_lift")):
            self._transform_scene(
                shift_xy=spec.get("shift_xy", [0.0, 0.0]),
                rot_deg=float(spec.get("rot_deg", 0.0)),
                scale=float(spec.get("scale", 1.0)),
                board_z_lift=float(spec.get("board_z_lift", 0.0)),
            )
            self.record["applied"].append("init_scene_transform")

        if spec.get("home_start"):
            q_home = torch.tensor([[0.0, 0.0, 0.0, -math.pi / 2.0, 0.0, math.pi / 2.0, math.pi / 4.0]],
                                  dtype=torch.float32, device=self.u.device)
            self.u.agent.reset(q_home)
            self.u._gripper_xy_trace = []
            self.record["applied"].append("home_start")

        self._need_e0_refresh = bool(self.record["applied"])

    def _transform_scene(self, shift_xy, rot_deg, scale, board_z_lift):
        dx, dy = float(shift_xy[0]), float(shift_xy[1])
        ang = math.radians(rot_deg)
        c, s = math.cos(ang), math.sin(ang)
        R2 = np.array([[c, -s], [s, c]], dtype=float)

        # Compute centroid of raised targets (0,2,4,6,8)
        pts = np.array([_arr(self.u.buttons_grid[i].pose.p).reshape(-1)[:2] for i in (0, 2, 4, 6, 8)])
        ctr = pts.mean(axis=0)

        for actor in self.u.buttons_grid:
            p = _arr(actor.pose.p).reshape(-1).copy()
            q = _arr(actor.pose.q).reshape(-1).copy()
            xy_new = ctr + scale * (R2 @ (p[:2] - ctr)) + np.array([dx, dy])
            actor.set_pose(sapien.Pose(p=[float(xy_new[0]), float(xy_new[1]), float(p[2])], q=q.tolist()))

        for idx, actor in self.u.target_cubes.items():
            p = _arr(actor.pose.p).reshape(-1).copy()
            q = _arr(actor.pose.q).reshape(-1).copy()
            xy_new = ctr + scale * (R2 @ (p[:2] - ctr)) + np.array([dx, dy])
            z_new = float(p[2]) + board_z_lift
            # Rotate board orientation by rot_deg about world Z
            if abs(ang) > 1e-6:
                qz = np.array([math.cos(0.5 * ang), 0.0, 0.0, math.sin(0.5 * ang)])
                w1, x1, y1, z1 = qz
                w2, x2, y2, z2 = q
                q = np.array([
                    w1*w2 - x1*x2 - y1*y2 - z1*z2,
                    w1*x2 + x1*w2 + y1*z2 - z1*y2,
                    w1*y2 - x1*z2 + y1*w2 + z1*x2,
                    w1*z2 + x1*y2 - y1*x2 + z1*w2,
                ])
            actor.set_pose(sapien.Pose(p=[float(xy_new[0]), float(xy_new[1]), z_new], q=q.tolist()))

        # Clear any old highlight traces on reset transform
        self.u.scene.update_render()

    def _refresh_e0(self, o: dict):
        """Replace stale pre-injection e0 packet with live rendered sensors & robot state."""
        self.u.scene.update_render()
        raw = self.u.get_obs()
        sd = raw["sensor_data"]
        fr_rgb = _arr(sd["base_camera"]["rgb"])[0].astype(np.uint8)
        fr_dep = _arr(sd["base_camera"]["depth"])[0].squeeze()
        wr_rgb = _arr(sd["hand_camera"]["rgb"])[0].astype(np.uint8)
        wr_dep = _arr(sd["hand_camera"]["depth"])[0].squeeze()
        q = _arr(self.u.agent.robot.get_qpos())[0][:7]
        tcp_p = _arr(self.u.agent.tcp.pose.p).reshape(-1)[:3]
        tcp_q = _arr(self.u.agent.tcp.pose.q).reshape(-1)[:4]
        sp = raw.get("sensor_param") or {}
        o["front_rgb"] = fr_rgb
        o["front_depth"] = fr_dep
        o["wrist_rgb"] = wr_rgb
        o["wrist_depth"] = wr_dep
        if "base_camera" in sp and "extrinsic_cv" in sp["base_camera"]:
            o["front_camera_extrinsic"] = _arr(sp["base_camera"]["extrinsic_cv"])[0]
        if "hand_camera" in sp and "extrinsic_cv" in sp["hand_camera"]:
            o["wrist_camera_extrinsic"] = _arr(sp["hand_camera"]["extrinsic_cv"])[0]
        o["joint_state"] = q
        o["eef_state"] = np.concatenate([tcp_p, _quat_to_rpy(tcp_q)])

    def _perturb_appearance(self, o: dict, mode: str):
        for k in ("front_rgb", "wrist_rgb"):
            if k not in o or o[k] is None:
                continue
            im = o[k].astype(np.float32)
            if mode == "dim":
                im = im * 0.45
            elif mode == "tint_blue":
                im = im * np.array([0.65, 0.85, 1.30], dtype=np.float32)
            elif mode == "grey":
                g = 0.299 * im[..., 0] + 0.587 * im[..., 1] + 0.114 * im[..., 2]
                im = np.stack([g, g, g], axis=-1)
            o[k] = np.clip(im, 0, 255).astype(np.uint8)
        if mode == "depth_noise" and "front_depth" in o and o["front_depth"] is not None:
            d = o["front_depth"].astype(np.float32)
            noise = self._rng.normal(0.0, 2.5, size=d.shape).astype(np.float32)
            o["front_depth"] = np.where(d > 0, np.clip(d + noise, 1.0, 30000.0), d).astype(o["front_depth"].dtype)

    def before_step(self, k: int):
        self._stepped = True
        # For home_start: clear trace while descending to starting target so hop 0 direction check is fair
        if self.spec.get("home_start") and not self._cleared_home_trace:
            t0 = _arr(self.u.selected_buttons[0].pose.p).reshape(-1)[:2]
            p = _arr(self.u.agent.tcp.pose.p).reshape(-1)
            if np.linalg.norm(p[:2] - t0) < 0.030 and p[2] < 0.11:
                self.u._gripper_xy_trace = []
                self._cleared_home_trace = True
                self.record["home_arrived_step"] = int(k)
            else:
                self.u._gripper_xy_trace = []

        # Mid-episode board + target shift
        ms = self.spec.get("mid_shift_step")
        if ms is not None and not self._mid_applied and k >= int(ms):
            sxy = self.spec.get("mid_shift_xy", [0.05, 0.0])
            self._transform_scene(shift_xy=sxy, rot_deg=0.0, scale=1.0, board_z_lift=0.0)
            self.u._gripper_xy_trace = []
            self._mid_applied = True
            self.record["applied"].append(f"mid_shift@{k}:{sxy}")
            self.log(f"[inject] mid_shift applied at step {k}: {sxy}")

    def patch(self, o: dict):
        call_id = self._patch_calls
        self._patch_calls += 1
        is_e0 = (call_id == 0 and not self._stepped)
        is_video = (call_id >= 1 and not self._stepped)

        if is_e0 and self._need_e0_refresh:
            self._refresh_e0(o)

        if is_video:
            if self.spec.get("drop_video_eef"):
                o["eef_state"] = np.full(6, np.nan, dtype=float)
            elif self.spec.get("corrupt_video_eef") == "straight":
                # Project EEF XY onto the target line so lateral cross-product vanishes -> triggers VLM check!
                pts = np.array([_arr(self.u.buttons_grid[i].pose.p).reshape(-1)[:2] for i in (0, 2, 4, 6, 8)])
                c = pts.mean(axis=0)
                u = pts[-1] - pts[0]
                u = u / (np.linalg.norm(u) + 1e-12)
                eef = np.asarray(o["eef_state"], dtype=float).copy()
                s = float(np.dot(eef[:2] - c, u))
                eef[:2] = c + s * u
                o["eef_state"] = eef

        app = self.spec.get("appearance")
        if app and (not is_video or self.spec.get("appearance_video", True)):
            self._perturb_appearance(o, app)
        return o


def make(env, spec: dict, log=print):
    return RouteStickInjector(env, spec, log=log)
