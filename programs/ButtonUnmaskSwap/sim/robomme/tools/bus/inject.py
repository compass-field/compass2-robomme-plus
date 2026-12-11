"""Scene-change and appearance/sensor injection harness for ButtonUnmaskSwap (original RoboMME offline tests only).

May read/modify ORIGINAL RoboMME simulator state to simulate Plus patterns (extra/late/fast swaps,
continuous container motion, tall occluder, appearance/lighting shifts, depth noise, brief occlusion).
Keeps original RoboMME's evaluation consistent (cubes move with their paired bins).
"""
from __future__ import annotations

import math
import numpy as np

from tasks import plus_geo as pg


def _vec3(actor) -> np.ndarray:
    p = actor.pose.p if hasattr(actor, "pose") else actor.get_pose().p
    if hasattr(p, "detach"):
        p = p.detach().cpu().numpy()
    return np.asarray(p, dtype=float).reshape(-1)[:3]


def _quat(actor) -> np.ndarray:
    q = actor.pose.q if hasattr(actor, "pose") else actor.get_pose().q
    if hasattr(q, "detach"):
        q = q.detach().cpu().numpy()
    return np.asarray(q, dtype=float).reshape(-1)[:4]


def _set_pose(actor, xyz, quat=None):
    import sapien
    q = _quat(actor) if quat is None else np.asarray(quat, dtype=float).reshape(-1)[:4]
    actor.set_pose(sapien.Pose(p=np.asarray(xyz, dtype=float).tolist(), q=q.tolist()))


class BusInjector:
    def __init__(self, env, spec: dict, log=print):
        self.env = env
        self.u = env.unwrapped
        self.spec = dict(spec or {})
        self.log = log
        self.record = {"spec": self.spec, "events": []}
        self._cont_init = False
        self._cont_state = []
        self._extra_swap_cache = None

    def before_step(self, k: int):
        u = self.u
        # 1. Late / extra swap after original swap schedule finishes
        if self.spec.get("extra_swap"):
            start = int(self.spec.get("extra_swap_start", 215))
            dur = int(self.spec.get("extra_swap_dur", 36))
            end = start + dur
            if start <= k <= end and len(getattr(u, "spawned_bins", [])) >= 2:
                from robomme.robomme_env.utils.statechange import (
                    swap_flat_two_lane,
                    lift_and_drop_objectA_onto_objectB,
                )
                b0 = u.selected_bins[0] if getattr(u, "selected_bins", None) else u.spawned_bins[0]
                others = [b for b in u.spawned_bins if b is not b0]
                # Choose nearest other bin at start
                if self._extra_swap_cache is None:
                    p0 = _vec3(b0)
                    b1 = min(others, key=lambda b: float(np.linalg.norm(_vec3(b)[:2] - p0[:2])))
                    self._extra_swap_cache = (b0, b1)
                    self.record["events"].append({"step": k, "event": "extra_swap_start"})
                ba, bb = self._extra_swap_cache
                swap_flat_two_lane(
                    u, cube_a=ba, cube_b=bb,
                    start_step=start, end_step=end, cur_step=k,
                    lane_offset=0.07, smooth=True, keep_upright=True,
                    other_cube=[b for b in u.spawned_bins if b not in (ba, bb)],
                )
                for ca, bin_a in getattr(u, "cube_bin_pairs", []):
                    if ca is not None and bin_a is not None:
                        lift_and_drop_objectA_onto_objectB(u, obj_a=ca, obj_b=bin_a,
                                                           start_step=start, end_step=end, cur_step=k)

        # 2. Continuous container motion (hard Plus pattern)
        if self.spec.get("continuous_motion"):
            start = int(self.spec.get("cont_start", 64))
            speed = float(self.spec.get("cont_speed", 0.08))  # m/s
            if k >= start and getattr(u, "spawned_bins", None):
                bins = list(u.spawned_bins)
                if not self._cont_init:
                    self._cont_init = True
                    rng = np.random.default_rng(int(getattr(u, "seed", 0)) + 99)
                    for idx, b in enumerate(bins):
                        ang = 2.0 * math.pi * idx / max(1, len(bins)) + rng.uniform(-0.3, 0.3)
                        self._cont_state.append({
                            "bin": b,
                            "xy": _vec3(b)[:2].copy(),
                            "z": float(_vec3(b)[2]),
                            "q": _quat(b).copy(),
                            "vel": np.array([math.cos(ang), math.sin(ang)], dtype=float) * speed,
                        })
                    self.record["events"].append({"step": k, "event": "continuous_motion_start", "speed": speed})

                dt = 1.0 / 20.0
                tcp = _vec3(u.agent.tcp) if hasattr(u.agent, "tcp") else np.array([0.0, 0.0, 0.5])
                is_grasping_any = any(bool(u.agent.is_grasping(st["bin"])) for st in self._cont_state)

                # Step each free bin and bounce off workspace walls & other bins
                for st in self._cont_state:
                    b = st["bin"]
                    cur = _vec3(b)
                    # Skip moving a bin that is lifted or currently grasped or right under a low gripper
                    if cur[2] > 0.085 or bool(u.agent.is_grasping(b)) or (tcp[2] < 0.13 and np.linalg.norm(cur[:2] - tcp[:2]) < 0.08):
                        st["xy"] = cur[:2].copy()
                        continue
                    nxt = cur[:2] + st["vel"] * dt
                    if nxt[0] < -0.09 or nxt[0] > 0.15:
                        st["vel"][0] *= -1.0
                        nxt[0] = np.clip(nxt[0], -0.09, 0.15)
                    if nxt[1] < -0.22 or nxt[1] > 0.22:
                        st["vel"][1] *= -1.0
                        nxt[1] = np.clip(nxt[1], -0.22, 0.22)
                    # Gentle repulsion from other bins to prevent collisions
                    for other in self._cont_state:
                        if other is st:
                            continue
                        dvec = nxt - other["xy"]
                        dist = float(np.linalg.norm(dvec))
                        if 1e-4 < dist < 0.095:
                            nrm = dvec / dist
                            nxt = other["xy"] + nrm * 0.095
                            if np.dot(st["vel"], nrm) < 0:
                                st["vel"] = st["vel"] - 2.0 * np.dot(st["vel"], nrm) * nrm
                    st["xy"] = nxt
                    _set_pose(b, [nxt[0], nxt[1], st["z"]], st["q"])

                # Keep paired cubes under their free bins (unless bin is lifted > 0.09)
                for ca, bin_a in getattr(u, "cube_bin_pairs", []):
                    if ca is None or bin_a is None:
                        continue
                    bp = _vec3(bin_a)
                    if bp[2] <= 0.085 and not bool(u.agent.is_grasping(bin_a)):
                        cp = _vec3(ca)
                        _set_pose(ca, [bp[0], bp[1], cp[2]])

        self._step = k

    def patch(self, o: dict) -> dict:
        rgb = o.get("front_rgb")
        depth = o.get("front_depth")
        if rgb is None:
            return o
        rgb = np.asarray(rgb).copy()
        depth = np.asarray(depth).copy() if depth is not None else None
        k = getattr(self, "_step", 0)

        wrgb = o.get("wrist_rgb")
        wrgb = np.asarray(wrgb).copy() if wrgb is not None else None

        # Appearance / lighting stress (both front and wrist cameras)
        if self.spec.get("dim"):
            f_dim = float(self.spec.get("dim", 0.45))
            rgb = np.clip(rgb.astype(np.float32) * f_dim, 0, 255).astype(np.uint8)
            if wrgb is not None:
                wrgb = np.clip(wrgb.astype(np.float32) * f_dim, 0, 255).astype(np.uint8)
        if self.spec.get("tint_warm"):
            gain = np.array([1.25, 0.98, 0.65], dtype=np.float32)
            rgb = np.clip(rgb.astype(np.float32) * gain, 0, 255).astype(np.uint8)
            if wrgb is not None:
                wrgb = np.clip(wrgb.astype(np.float32) * gain, 0, 255).astype(np.uint8)
        if self.spec.get("tint_blue"):
            gain = np.array([0.70, 0.92, 1.30], dtype=np.float32)
            rgb = np.clip(rgb.astype(np.float32) * gain, 0, 255).astype(np.uint8)
            if wrgb is not None:
                wrgb = np.clip(wrgb.astype(np.float32) * gain, 0, 255).astype(np.uint8)
        if self.spec.get("tint_extreme"):
            gain = np.array([1.45, 0.85, 0.40], dtype=np.float32)
            rgb = np.clip(rgb.astype(np.float32) * gain, 0, 255).astype(np.uint8)
            if wrgb is not None:
                wrgb = np.clip(wrgb.astype(np.float32) * gain, 0, 255).astype(np.uint8)
        if self.spec.get("spot"):
            h, w = rgb.shape[:2]
            yy, xx = np.mgrid[0:h, 0:w]
            r2 = ((xx - w * 0.45) ** 2 + (yy - h * 0.55) ** 2) / (0.35 * w) ** 2
            mask = (0.35 + 0.95 * np.exp(-r2))[..., None]
            rgb = np.clip(rgb.astype(np.float32) * mask, 0, 255).astype(np.uint8)

        # Synthetic tall grey occluder wall in front RGB-D (respecting z-buffer)
        if self.spec.get("occluder") and depth is not None and "front_camera_extrinsic" in o:
            E = np.asarray(o["front_camera_extrinsic"], dtype=float)
            # Wall box around x=[0.17, 0.21], y=[-0.06, 0.02], z=[0.0, 0.30]
            wx = np.linspace(0.17, 0.21, 9)
            wy = np.linspace(-0.06, 0.02, 17)
            wz = np.linspace(0.0, 0.30, 31)
            gx, gy, gz = np.meshgrid(wx, wy, wz, indexing="ij")
            pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1)
            cam = pts @ E[:, :3].T + E[:, 3]
            valid = cam[:, 2] > 0.05
            cam = cam[valid]
            uv = pg.project(pts[valid], E)
            us = np.round(uv[:, 0]).astype(int)
            vs = np.round(uv[:, 1]).astype(int)
            in_img = (us >= 0) & (us < rgb.shape[1]) & (vs >= 0) & (vs < rgb.shape[0])
            us, vs, d_mm = us[in_img], vs[in_img], (cam[in_img, 2] * 1000.0).astype(depth.dtype)
            d_squeezed = depth.squeeze()
            for u_i, v_i, dm in zip(us, vs, d_mm):
                if d_squeezed[v_i, u_i] <= 0 or dm < d_squeezed[v_i, u_i]:
                    d_squeezed[v_i, u_i] = dm
                    rgb[v_i, u_i] = [145, 148, 152]
            if depth.ndim == 3:
                depth = d_squeezed[..., None]
            else:
                depth = d_squeezed

        # Sensor depth noise
        if self.spec.get("depth_noise") and depth is not None:
            sigma_mm = float(self.spec.get("depth_noise", 3.0))
            rng = np.random.default_rng(k + 17)
            noise = rng.normal(0.0, sigma_mm, size=depth.shape)
            d_f = depth.astype(np.float32) + noise
            depth = np.where(depth > 0, np.clip(d_f, 1, 10000), depth).astype(depth.dtype)

        # Brief front camera blackout (tests tracker persistence / wrist / fallback)
        blink = self.spec.get("blink")
        if blink and int(blink[0]) <= k <= int(blink[1]):
            rgb[:] = 0
            if depth is not None:
                depth[:] = 0

        o["front_rgb"] = rgb
        if wrgb is not None:
            o["wrist_rgb"] = wrgb
        if depth is not None:
            o["front_depth"] = depth
        return o


def make(env, spec, log=print):
    return BusInjector(env, spec, log=log)
