"""M5 injection factory for PickXtimes on original RoboMME (offline stress & Plus-pattern validation).

Allowed to read original RoboMME simulator actors; keeps original RoboMME success checks consistent.
Supports spec keys (combinable):
  move_target: {rx, ry, period, pause_on_cube, center_xy}   # elliptical orbit of target disc
  bump_cube: {step, dx, dy}                                # displace target cube mid-episode
  move_button: {step, dx, dy}                              # displace button mid-episode
  occlude: {start, end, what}                              # mask cube or target in front RGB-D
  recolour: "grey_all" | "dim" | "bright" | "tint_warm" | "tint_blue" | "spot" | "recolour_cube"
  extra_boxes: int                                         # raycast extra distractor cubes into RGB-D
  depth_noise_mm: float                                    # sensor depth noise sigma in mm
"""
from __future__ import annotations

import numpy as np
import sapien
import torch


def _actor_xy(actor) -> np.ndarray:
    p = actor.pose.p
    if hasattr(p, "cpu"):
        p = p.cpu().numpy()
    return np.asarray(p, dtype=float).reshape(-1)[:3]


def _set_actor_xy(actor, xy, z: float):
    pose = actor.pose
    q = pose.q
    if hasattr(q, "cpu"):
        q = q.cpu().numpy()
    q = np.asarray(q, dtype=float).reshape(-1)[:4]
    new_p = np.array([float(xy[0]), float(xy[1]), float(z)], dtype=np.float32)
    actor.set_pose(sapien.Pose(p=new_p, q=q.astype(np.float32)))


class PickXtimesInjector:
    def __init__(self, env, spec: dict, log=print):
        self.env = env
        self.u = env.unwrapped
        self.spec = dict(spec or {})
        self.log = log
        self.step_k = 0
        self.rng = np.random.default_rng(int(self.spec.get("seed", 17)))
        self.record = {"spec": self.spec, "events": [], "subgoals": []}
        self._last_sg_idx = -1

        # Move target orbit config
        mt = self.spec.get("move_target")
        if mt:
            p0 = _actor_xy(self.u.target)
            btn = _actor_xy(self.u.button)
            cx, cy = mt.get("center_xy", [-0.04, 0.02])
            # Keep orbit center clear of button so ellipse does not collide with button
            if np.hypot(cx - btn[0], cy - btn[1]) < 0.20:
                cx = 0.02 if btn[0] < -0.08 else -0.18
                cy = 0.08 if btn[1] < 0.0 else -0.08
            self.mt_center = np.array([float(cx), float(cy)], dtype=float)
            self.mt_rx = float(mt.get("rx", 0.10))
            self.mt_ry = float(mt.get("ry", 0.06))
            self.mt_period = max(20.0, float(mt.get("period", 150.0)))
            self.mt_pause = bool(mt.get("pause_on_cube", True))
            self.mt_phase = float(np.arctan2(p0[1] - self.mt_center[1], p0[0] - self.mt_center[0]))
            self.mt_z = float(p0[2])
            self.mt_tick = 0
        else:
            self.mt_center = None

        self._bumped = False
        self._btn_moved = False
        self._extra_boxes = self._init_extra_boxes(int(self.spec.get("extra_boxes", 0)))

    def _init_extra_boxes(self, n: int):
        if n <= 0:
            return []
        avoid = [_actor_xy(self.u.target)[:2], _actor_xy(self.u.button)[:2]] + [
            _actor_xy(c)[:2] for c in getattr(self.u, "all_cubes", [])
        ]
        palette = [(220, 200, 30), (220, 110, 20), (190, 190, 190), (235, 235, 235), (40, 200, 210), (45, 45, 45)]
        boxes = []
        for _ in range(n * 30):
            if len(boxes) >= n:
                break
            xy = self.rng.uniform([-0.26, -0.22], [0.08, 0.22])
            if all(np.linalg.norm(xy - a) > 0.075 for a in avoid):
                avoid.append(xy)
                boxes.append((xy, 0.02, palette[len(boxes) % len(palette)]))
        return boxes

    def before_step(self, k: int):
        sg_idx = getattr(self.u, "current_task_index", getattr(self.u, "_current_task_idx", None))
        if sg_idx is None and hasattr(self.u, "task_list"):
            # check completed count if stored
            sg_idx = sum(1 for t in self.u.task_list if t.get("completed", False))
        cube_p = _actor_xy(self.u.target_cube)
        targ_p = _actor_xy(self.u.target)
        if sg_idx != self._last_sg_idx:
            self._last_sg_idx = sg_idx
            self.record["subgoals"].append({"step": int(k), "sg": sg_idx, "cube": [round(float(x),3) for x in cube_p], "targ": [round(float(x),3) for x in targ_p]})
        if k in (192, 196, 200, 300, 304, 308, 392, 396, 400):
            self.record["events"].append({"step": int(k), "cube": [round(float(x),3) for x in cube_p], "targ": [round(float(x),3) for x in targ_p], "dist": round(float(np.hypot(cube_p[0]-targ_p[0], cube_p[1]-targ_p[1])), 4)})
        self.step_k = int(k)
        # 1. Moving target disc
        if self.mt_center is not None:
            cube_p = _actor_xy(self.u.target_cube)
            targ_p = _actor_xy(self.u.target)
            on_target = (cube_p[2] < 0.032) and (np.hypot(cube_p[0] - targ_p[0], cube_p[1] - targ_p[1]) < 0.052)
            if not (self.mt_pause and on_target):
                self.mt_tick += 1
                ang = self.mt_phase + 2.0 * np.pi * (self.mt_tick / self.mt_period)
                nx = float(np.clip(self.mt_center[0] + self.mt_rx * np.cos(ang), -0.28, 0.14))
                ny = float(np.clip(self.mt_center[1] + self.mt_ry * np.sin(ang), -0.22, 0.22))
                btn = _actor_xy(self.u.button)
                dv = np.array([nx - btn[0], ny - btn[1]])
                dn = float(np.linalg.norm(dv))
                if dn < 0.115:
                    dv = np.array([1.0, 0.0]) if dn < 1e-6 else dv / dn
                    nx, ny = float(btn[0] + dv[0] * 0.115), float(btn[1] + dv[1] * 0.115)
                _set_actor_xy(self.u.target, (nx, ny), self.mt_z)

        # 2. Bump target cube
        bc = self.spec.get("bump_cube")
        if bc and not self._bumped and k >= int(bc.get("step", 120)):
            tcp = np.asarray(self.u.agent.tcp.pose.p.tolist()[0], dtype=float)
            if tcp[2] > 0.13:
                cp = _actor_xy(self.u.target_cube)
                nx = float(np.clip(cp[0] + float(bc.get("dx", 0.05)), -0.28, 0.10))
                ny = float(np.clip(cp[1] + float(bc.get("dy", -0.04)), -0.22, 0.22))
                _set_actor_xy(self.u.target_cube, (nx, ny), cp[2])
                self._bumped = True
                self.record["events"].append({"step": k, "event": "bump_cube", "xy": [round(nx, 3), round(ny, 3)]})

        # 3. Move button
        mb = self.spec.get("move_button")
        if mb and not self._btn_moved and k >= int(mb.get("step", 160)):
            tcp = np.asarray(self.u.agent.tcp.pose.p.tolist()[0], dtype=float)
            if tcp[2] > 0.12:
                bp = _actor_xy(self.u.button)
                nx = float(np.clip(bp[0] + float(mb.get("dx", 0.04)), -0.28, 0.08))
                ny = float(np.clip(bp[1] + float(mb.get("dy", 0.04)), -0.22, 0.22))
                _set_actor_xy(self.u.button, (nx, ny), bp[2])
                self._btn_moved = True
                self.record["events"].append({"step": k, "event": "move_button", "xy": [round(nx, 3), round(ny, 3)]})

    def _apply_recolour(self, rgb: np.ndarray, kind: str) -> np.ndarray:
        out = rgb.astype(np.float32)
        if kind == "grey_all":
            g = out.mean(axis=-1, keepdims=True)
            out = np.repeat(g, 3, axis=-1)
        elif kind == "dim":
            out = out * 0.38
        elif kind == "bright":
            out = out * 1.65
        elif kind == "tint_warm":
            out *= np.array([1.25, 0.95, 0.65], dtype=np.float32)
        elif kind == "tint_blue":
            out *= np.array([0.65, 0.90, 1.35], dtype=np.float32)
        elif kind == "spot":
            H, W = out.shape[:2]
            v, u = np.mgrid[0:H, 0:W]
            g1 = np.exp(-((u - 80) ** 2 + (v - 90) ** 2) / (2 * 45.0 ** 2))
            g2 = np.exp(-((u - 190) ** 2 + (v - 170) ** 2) / (2 * 50.0 ** 2))
            gain = (0.35 + 1.35 * np.maximum(g1, g2))[..., None]
            out = out * gain
        return np.clip(out, 0, 255).astype(np.uint8)

    def _raycast_boxes(self, rgb: np.ndarray, depth: np.ndarray, ext: np.ndarray):
        # Raycast axis-aligned 4cm distractor cubes into front RGB-D (visual/depth clutter only)
        if not self._extra_boxes:
            return rgb, depth
        K = np.array([[128.0, 0.0, 128.0], [0.0, 128.0, 128.0], [0.0, 0.0, 1.0]])
        E = np.asarray(ext, dtype=float)
        R = E[:, :3]
        t = E[:, 3]
        C = -(R.T @ t)  # camera center in world
        H, W = depth.shape[:2]
        u, v = np.meshgrid(np.arange(W), np.arange(H))
        rays_c = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, dtype=float)], axis=-1)
        rays_w = rays_c @ R  # world ray directions
        rgb_out = rgb.copy()
        d_out = depth.copy()
        d_m = d_out.astype(float).squeeze() / 1000.0
        for xy, hs, col in self._extra_boxes:
            bmin = np.array([xy[0] - hs, xy[1] - hs, 0.0])
            bmax = np.array([xy[0] + hs, xy[1] + hs, 2 * hs])
            inv = np.where(np.abs(rays_w) > 1e-9, 1.0 / np.where(np.abs(rays_w) > 1e-9, rays_w, 1e-9), 1e9)
            t1 = (bmin - C) * inv
            t2 = (bmax - C) * inv
            tmin = np.maximum.reduce(np.minimum(t1, t2), axis=-1)
            tmax = np.minimum.reduce(np.maximum(t1, t2), axis=-1)
            hit = (tmax >= np.maximum(tmin, 0.05)) & (tmin < np.where(d_m > 0, d_m, 10.0))
            if hit.any():
                new_d = np.round(tmin[hit] * 1000.0).astype(d_out.dtype)
                if d_out.ndim == 3:
                    d_out[hit, 0] = new_d
                else:
                    d_out[hit] = new_d
                rgb_out[hit] = np.array(col, dtype=np.uint8)
        return rgb_out, d_out

    def patch(self, obs: dict) -> dict:
        o = dict(obs)
        if self._extra_boxes and "front_rgb" in o and "front_depth" in o and "front_camera_extrinsic" in o:
            o["front_rgb"], o["front_depth"] = self._raycast_boxes(
                o["front_rgb"], o["front_depth"], o["front_camera_extrinsic"]
            )

        occ = self.spec.get("occlude")
        if occ and int(occ.get("start", 50)) <= self.step_k <= int(occ.get("end", 75)):
            if "front_rgb" in o and "front_depth" in o and "front_camera_extrinsic" in o:
                actor = self.u.target if occ.get("what") == "target" else self.u.target_cube
                p = _actor_xy(actor)
                E = np.asarray(o["front_camera_extrinsic"], dtype=float)
                cam = E[:, :3] @ p + E[:, 3]
                if cam[2] > 0.05:
                    cu = int(round(128.0 * cam[0] / cam[2] + 128.0))
                    cv = int(round(128.0 * cam[1] / cam[2] + 128.0))
                    u0, u1 = max(0, cu - 16), min(256, cu + 16)
                    v0, v1 = max(0, cv - 16), min(256, cv + 16)
                    rgb = o["front_rgb"].copy()
                    dep = o["front_depth"].copy()
                    rgb[v0:v1, u0:u1] = 20
                    dep[v0:v1, u0:u1] = 0
                    o["front_rgb"], o["front_depth"] = rgb, dep

        rec = self.spec.get("recolour")
        if rec:
            if "front_rgb" in o:
                o["front_rgb"] = self._apply_recolour(o["front_rgb"], rec)
            if "wrist_rgb" in o:
                o["wrist_rgb"] = self._apply_recolour(o["wrist_rgb"], rec)

        dnoise = float(self.spec.get("depth_noise_mm", 0.0))
        if dnoise > 0 and "front_depth" in o:
            dep = o["front_depth"].astype(np.float32)
            mask = dep > 0
            dep[mask] += self.rng.normal(0.0, dnoise, size=int(mask.sum())).astype(np.float32)
            o["front_depth"] = np.clip(np.round(dep), 0, 32000).astype(o["front_depth"].dtype)
        return o


def make(env, spec: dict, log=print):
    return PickXtimesInjector(env, spec, log=log)
