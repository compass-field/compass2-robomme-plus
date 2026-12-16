#!/usr/bin/env python3
"""M5 Gate B: Multi-factor adversarial injector for RouteStick on original RoboMME.

Re-renders exec0 cleanly after applying layout_shift / home_start (leaving conditioning-video frames
unchanged!) and keeps the original RouteStick evaluator consistent with injected geometry & home_start.
"""
from __future__ import annotations

import math
import numpy as np
import sapien


def _arr(x):
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def _actor_p(actor) -> np.ndarray:
    return _arr(actor.pose.p).astype(float).reshape(-1)[:3]


def _actor_q(actor) -> np.ndarray:
    return _arr(actor.pose.q).astype(float).reshape(-1)[:4]


def _qmul(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=float)


class RouteStickInjector:
    def __init__(self, env, spec: dict, log=print):
        self.env = env
        self.u = env.unwrapped
        self.spec = dict(spec)
        self.log = log
        self.rng = np.random.default_rng(int(spec.get("seed", 123)))
        self.step_k = 0
        self.patch_calls = 0
        self.reached_start = not bool(spec.get("home_start", False))
        self.record = {
            "spec": spec,
            "board_triggered": {},
            "min_board_clearance_m": 999.0,
            "board_collision_events": 0,
            "layout_applied": False,
        }

        self.buttons = list(self.u.buttons_grid)
        self.board_indices = [1, 3, 5, 7]
        self.boards = [self.u.target_cubes[i] for i in self.board_indices]
        self.board_rest_p = [_actor_p(b).copy() for b in self.boards]
        self.board_rest_q = [_actor_q(b).copy() for b in self.boards]

        t0 = _actor_p(self.buttons[0])[:2]
        t4 = _actor_p(self.buttons[8])[:2]
        self.line_u = (t4 - t0) / (np.linalg.norm(t4 - t0) + 1e-9)
        self.line_v = np.array([-self.line_u[1], self.line_u[0]])

        need_rerender = False
        ls = spec.get("layout_shift")
        if ls:
            self._apply_layout_shift(ls)
            self.record["layout_applied"] = True
            need_rerender = True

        if spec.get("home_start"):
            q_home = np.array([0.0, 0.0, 0.0, -1.5708, 0.0, 1.5708, 0.7854], dtype=np.float32)
            self.u.agent.reset(q_home)
            need_rerender = True

        # Re-render shifted/home exec0 observation so patch() replaces call #0 (exec0) cleanly
        self.exec0_override = None
        if need_rerender:
            self.u.scene.update_render()
            raw = self.u.get_obs()
            sd = raw["sensor_data"]
            sp = raw["sensor_param"]
            q_now = _arr(self.u.agent.robot.get_qpos()).astype(float).reshape(-1)[:7]
            tcp_p = _actor_p(self.u.agent.tcp)
            # Compute rpy from tcp quat (vertical downward -> [-pi, 0, yaw])
            tcp_q = _actor_q(self.u.agent.tcp)
            w, x, y, z = tcp_q
            yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
            ext_f = _arr(sp["base_camera"]["extrinsic_cv"]).astype(np.float32)
            if ext_f.ndim == 3:
                ext_f = ext_f[0]
            ext_w = _arr(sp["hand_camera"]["extrinsic_cv"]).astype(np.float32)
            if ext_w.ndim == 3:
                ext_w = ext_w[0]
            self.exec0_override = {
                "front_rgb": _arr(sd["base_camera"]["rgb"][0]).astype(np.uint8),
                "front_depth": _arr(sd["base_camera"]["depth"][0]).astype(np.int16),
                "wrist_rgb": _arr(sd["hand_camera"]["rgb"][0]).astype(np.uint8),
                "wrist_depth": _arr(sd["hand_camera"]["depth"][0]).astype(np.int16),
                "joint_state": q_now.astype(np.float32),
                "eef_state": np.array([tcp_p[0], tcp_p[1], tcp_p[2], -math.pi, 0.0, yaw], dtype=np.float64),
                "front_camera_extrinsic": ext_f,
                "wrist_camera_extrinsic": ext_w,
            }

        # Moving board state
        mb = spec.get("moving_board")
        self.mb = mb
        self.mb_state = {}
        if mb:
            for bi in mb.get("boards", [0, 1, 2, 3]):
                self.mb_state[int(bi)] = {"active": False, "t0": -1}

        self.distractor_uvs = []
        n_dist = int(spec.get("distractors", 0))
        for _ in range(n_dist):
            self.distractor_uvs.append((int(self.rng.integers(35, 220)), int(self.rng.integers(150, 235))))

    def _apply_layout_shift(self, ls: dict):
        tx = float(ls.get("tx", 0.0))
        ty = float(ls.get("ty", 0.0))
        yaw = math.radians(float(ls.get("yaw_deg", 0.0)))
        scale = float(ls.get("scale", 1.0))
        ctr = np.mean([_actor_p(self.buttons[i])[:2] for i in (0, 2, 4, 6, 8)], axis=0)
        c, s = math.cos(yaw), math.sin(yaw)
        R2 = np.array([[c, -s], [s, c]])
        qz = np.array([math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)])

        for actor in self.buttons:
            p = _actor_p(actor)
            q = _actor_q(actor)
            xy_new = ctr + R2 @ ((p[:2] - ctr) * scale) + np.array([tx, ty])
            actor.set_pose(sapien.Pose(p=[float(xy_new[0]), float(xy_new[1]), float(p[2])], q=_qmul(qz, q)))

        for bi, actor in enumerate(self.boards):
            p = _actor_p(actor)
            q = _actor_q(actor)
            xy_new = ctr + R2 @ ((p[:2] - ctr) * scale) + np.array([tx, ty])
            q_new = _qmul(qz, q)
            actor.set_pose(sapien.Pose(p=[float(xy_new[0]), float(xy_new[1]), float(p[2])], q=q_new))
            self.board_rest_p[bi] = np.array([xy_new[0], xy_new[1], p[2]])
            self.board_rest_q[bi] = q_new

        t0 = _actor_p(self.buttons[0])[:2]
        t4 = _actor_p(self.buttons[8])[:2]
        self.line_u = (t4 - t0) / (np.linalg.norm(t4 - t0) + 1e-9)
        self.line_v = np.array([-self.line_u[1], self.line_u[0]])

    def before_step(self, k: int):
        self.step_k = k + 1  # >0 during live execution steps
        tcp = _actor_p(self.u.agent.tcp)

        # Keep original evaluator's hop-0 direction trace clean during home_start descent to T_start!
        if not self.reached_start:
            t_start_p = _actor_p(self.u.selected_buttons[0])
            if np.linalg.norm(tcp[:2] - t_start_p[:2]) < 0.028 and tcp[2] < 0.12:
                self.reached_start = True
            self.u._gripper_xy_trace = []

        if self.mb:
            mode = self.mb.get("mode", "arrival")
            stroke = float(self.mb.get("stroke_m", 0.07))
            mv = int(self.mb.get("move_steps", 40))
            hd = int(self.mb.get("hold_steps", 30))
            rt = int(self.mb.get("return_steps", 40))
            sign = float(self.mb.get("sign", 1.0))

            for bi, st in self.mb_state.items():
                if bi < 0 or bi >= 4:
                    continue
                b_rest = self.board_rest_p[bi]
                frac = 0.0
                if mode == "oscillate":
                    period = max(20, mv + hd + rt)
                    t_mod = k % period
                    if t_mod < mv:
                        frac = t_mod / mv
                    elif t_mod < mv + hd:
                        frac = 1.0
                    else:
                        frac = max(0.0, 1.0 - (t_mod - mv - hd) / max(1, rt))
                elif mode in ("arrival", "permanent"):
                    if not st["active"] and self.reached_start:
                        t_a = _actor_p(self.buttons[2 * bi])[:2]
                        t_b = _actor_p(self.buttons[2 * bi + 2])[:2]
                        if min(np.linalg.norm(tcp[:2] - t_a), np.linalg.norm(tcp[:2] - t_b)) < 0.035 and k >= 10:
                            st["active"] = True
                            st["t0"] = k
                            self.record["board_triggered"][str(bi)] = k
                    if st["active"]:
                        dt = k - st["t0"]
                        if dt < mv:
                            frac = dt / mv
                        elif mode == "permanent" or dt < mv + hd:
                            frac = 1.0
                        elif dt < mv + hd + rt:
                            frac = 1.0 - (dt - mv - hd) / max(1, rt)
                        else:
                            frac = 0.0
                p_new = b_rest.copy()
                p_new[:2] = b_rest[:2] + sign * frac * stroke * self.line_v
                self.boards[bi].set_pose(sapien.Pose(p=p_new.tolist(), q=self.board_rest_q[bi].tolist()))

        for bi in range(4):
            bp = _actor_p(self.boards[bi])[:2]
            rel = tcp[:2] - bp
            du = abs(float(rel @ self.line_u)) - 0.015
            dv = abs(float(rel @ self.line_v)) - 0.030
            clr = float(math.hypot(max(du, 0.0), max(dv, 0.0)) + min(max(du, dv), 0.0))
            if tcp[2] < 0.14:
                self.record["min_board_clearance_m"] = min(self.record["min_board_clearance_m"], round(clr, 4))
                if clr < 0.005:
                    self.record["board_collision_events"] += 1

    def patch(self, o: dict):
        call_idx = self.patch_calls
        self.patch_calls += 1

        # Call #0 is exec0 inside FakePlusSim.reset(); calls 1..N_vid are conditioning video (self.step_k == 0)!
        is_exec0 = (call_idx == 0)
        is_live = (self.step_k > 0)
        if is_exec0 and self.exec0_override is not None:
            o = dict(o)
            o.update(self.exec0_override)

        # Only perturb execution observations (exec0 + live steps), keeping conditioning video clean like Plus!
        if not (is_exec0 or is_live):
            return o

        mode = self.spec.get("rgb_perturb")
        if mode:
            for key in ("front_rgb", "wrist_rgb"):
                if key in o and o[key] is not None:
                    x = o[key].astype(float)
                    if mode == "dim":
                        x = x * 0.35
                    elif mode == "bright":
                        x = x * 1.55 + 25.0
                    elif mode == "tint_blue":
                        x[..., 0] *= 0.65; x[..., 1] *= 0.85; x[..., 2] *= 1.35
                    elif mode == "tint_warm":
                        x[..., 0] *= 1.30; x[..., 1] *= 0.95; x[..., 2] *= 0.65
                    elif mode == "grey":
                        g = 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]
                        x = np.stack([g, g, g], axis=-1)
                    o[key] = np.clip(x, 0, 255).astype(np.uint8)

        sig = float(self.spec.get("depth_noise_mm", 0.0))
        if sig > 0:
            for key in ("front_depth", "wrist_depth"):
                if key in o and o[key] is not None:
                    d = o[key].astype(float)
                    noise = self.rng.normal(0.0, sig, size=d.shape)
                    o[key] = np.where(d > 50.0, np.clip(d + noise, 50.0, 4000.0), d).astype(o[key].dtype)

        if self.distractor_uvs and "front_rgb" in o and "front_depth" in o:
            rgb = o["front_rgb"].copy()
            dep = o["front_depth"].copy()
            for (u, v) in self.distractor_uvs:
                rgb[v - 8:v + 8, u - 8:u + 8] = [180, 180, 180]
                dep[v - 8:v + 8, u - 8:u + 8] = np.maximum(100, dep[v - 8:v + 8, u - 8:u + 8] - 45)
            o["front_rgb"] = rgb
            o["front_depth"] = dep

        dl = float(self.spec.get("sim_short_stick_dl", 0.0))
        if dl > 0.01 and is_exec0 and "wrist_depth" in o and o["wrist_depth"] is not None:
            wd = o["wrist_depth"].copy().astype(float)
            m = (wd > 40.0) & (wd < 360.0)
            wd[m] = np.maximum(50.0, wd[m] - dl * 1000.0)
            o["wrist_depth"] = wd.astype(o["wrist_depth"].dtype)

        return o


def make(env, spec: dict, log=print):
    return RouteStickInjector(env, spec, log=log)
