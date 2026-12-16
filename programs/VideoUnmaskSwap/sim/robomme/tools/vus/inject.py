"""Adversarial multi-factor scene/dynamics/appearance injector for VideoUnmaskSwap (offline original RoboMME only).

Harness-only module (may read/set ORIGINAL RoboMME state). Method code never imports this.

Supported spec keys (combinable arbitrarily for multi-factor stress tests):
  - post_reset_motion: int (steps of continuous multi-bin swap/orbit motion starting at exec step 0; e.g. 65, 110)
  - motion_radius: float (orbit/swap amplitude in metres, default 0.055)
  - mid_reshuffle_at: int | None (optional second motion burst starting at this exec step for 45 steps)
  - occluder: bool | dict (paints a 3D tall pillar z=0.30m into front RGB-D; if target_ray=True, places it directly
              blocking target bin 0 from the front camera during unmask and motion while leaving wrist clear!)
  - appearance: str | list[str] ("dim", "tint_warm", "tint_blue", "low_contrast", "spot", "gray_bins")
  - depth_noise_mm: float (Gaussian depth noise sigma in mm, e.g. 2.0)
  - seed: int (RNG seed for deterministic perturbations)
"""
from __future__ import annotations

import math
import numpy as np
import sapien
import torch


def _actor_xy_z_q(actor):
    p = actor.pose.p
    q = actor.pose.q
    if isinstance(p, torch.Tensor):
        p = p[0].detach().cpu().numpy()
    if isinstance(q, torch.Tensor):
        q = q[0].detach().cpu().numpy()
    return np.asarray(p, dtype=float).reshape(-1)[:3], np.asarray(q, dtype=float).reshape(-1)[:4]


def _set_actor_pose(actor, p, q):
    actor.set_pose(sapien.Pose(p=np.asarray(p, dtype=np.float32), q=np.asarray(q, dtype=np.float32)))
    try:
        actor.set_linear_velocity(np.zeros(3, dtype=np.float32))
        actor.set_angular_velocity(np.zeros(3, dtype=np.float32))
    except Exception:
        pass


def _ray_box_depth_image(H, W, K, ext, box_min, box_max):
    """Exact ray-AABB intersection in camera frame returning (hit_mask, z_cam_m)."""
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    R = np.asarray(ext[:3, :3], dtype=np.float64)
    t = np.asarray(ext[:3, 3], dtype=np.float64)
    # Camera origin in world frame
    C = -(R.T @ t)
    v, u = np.mgrid[0:H, 0:W]
    dc = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u, dtype=np.float64)], axis=-1)  # (H,W,3)
    # Ray direction in world frame: d_w = R^T @ d_c
    dw = dc @ R  # (H,W,3)
    # Slab intersection
    inv_d = np.where(np.abs(dw) > 1e-9, 1.0 / np.where(np.abs(dw) > 1e-9, dw, 1.0), np.inf)
    t0 = (box_min[None, None, :] - C[None, None, :]) * inv_d
    t1 = (box_max[None, None, :] - C[None, None, :]) * inv_d
    tmin = np.minimum(t0, t1).max(axis=-1)
    tmax = np.maximum(t0, t1).min(axis=-1)
    hit = (tmax >= np.maximum(tmin, 0.02)) & np.isfinite(tmin)
    # Camera z coordinate = t_hit * dc[..., 2] = t_hit (since dc_z == 1.0!)
    z_cam = np.where(hit, tmin, np.inf)
    return hit, z_cam


class VusInjector:
    def __init__(self, env, spec: dict, log=print):
        self.env = env
        self.uenv = env.unwrapped
        self.spec = dict(spec)
        self.log = log
        self.rng = np.random.default_rng(int(spec.get("seed", 17)))
        self.record = {"spec": dict(spec), "events": []}

        # Capture spawned bins and paired cubes
        self.bins = list(getattr(self.uenv, "spawned_bins", []) or [])
        self.bin_to_cube = {}
        for cube, b in getattr(self.uenv, "cube_bin_pairs", []) or []:
            if cube is not None and b is not None:
                self.bin_to_cube[id(b)] = cube

        # Record initial poses at reset for smooth post-reset swaps/orbits
        self.init_bin_poses = [_actor_xy_z_q(b) for b in self.bins]
        self.init_cube_z = {}
        for b in self.bins:
            c = self.bin_to_cube.get(id(b))
            if c is not None:
                cp, cq = _actor_xy_z_q(c)
                self.init_cube_z[id(b)] = (float(cp[2]), cq)

        self.move_steps = int(spec.get("post_reset_motion", 0))
        self.mid_at = spec.get("mid_reshuffle_at", None)
        self.mid_len = int(spec.get("mid_reshuffle_len", 45))

        # Choose swap pair(s) for post-reset motion (always include target bin 0!)
        self.swap_pairs = []
        if self.move_steps > 0 and len(self.bins) >= 2:
            # Swap pairs sequentially: (0,1), then (1,2) if >=3 bins and move_steps >= 70
            self.swap_pairs.append((0, 1, 0, min(self.move_steps, 55)))
            if self.move_steps > 55 and len(self.bins) >= 3:
                self.swap_pairs.append((1, 2, 55, self.move_steps))
            self.record["events"].append(f"post_reset_motion:{self.move_steps}steps")
        if self.mid_at is not None and len(self.bins) >= 2:
            s0 = int(self.mid_at)
            self.swap_pairs.append((0, len(self.bins) - 1, s0, s0 + self.mid_len))
            self.record["events"].append(f"mid_reshuffle:{s0}..{s0+self.mid_len}")
        self._active_swap_start = {}

        # Configure virtual tall occluder pillar in front view (leaving wrist clear!)
        self.occ_box = None
        self.occ_color = np.array([150, 150, 158], dtype=np.uint8)
        occ = spec.get("occluder", False)
        if occ:
            occ_cfg = occ if isinstance(occ, dict) else {}
            if occ_cfg.get("color") == "magenta":
                self.occ_color = np.array([158, 76, 156], dtype=np.uint8)
            if occ_cfg.get("target_ray", True) and self.bins:
                # Place pillar between front camera (0.3, 0, 0.4) and target bin 0 (like Plus Ep2!)
                sel = getattr(self.uenv, "selected_bins", self.bins)
                tb = sel[0] if sel else self.bins[0]
                bp, _ = _actor_xy_z_q(tb)
                cam_xy = np.array([0.30, 0.0])
                # Put pillar at 68% from bin toward camera (x ~ +0.16..+0.21, well clear of robot base -0.615!)
                pxy = bp[:2] * 0.35 + cam_xy * 0.65
                pxy[0] = float(np.clip(pxy[0], 0.14, 0.23))
                pxy[1] = float(np.clip(pxy[1], -0.18, 0.18))
            else:
                pxy = np.array(occ_cfg.get("xy", [0.20, 0.024]), dtype=float)
            hw = float(occ_cfg.get("half_w", 0.028))
            hl = float(occ_cfg.get("half_l", 0.022))
            top = float(occ_cfg.get("top", 0.30))
            self.occ_box = (
                np.array([pxy[0] - hl, pxy[1] - hw, 0.0], dtype=float),
                np.array([pxy[0] + hl, pxy[1] + hw, top], dtype=float),
            )
            self.record["events"].append(f"occluder_xy=({pxy[0]:+.3f},{pxy[1]:+.3f})_top={top}")

        # Appearance transforms
        app = spec.get("appearance", [])
        self.appearances = [app] if isinstance(app, str) else list(app or [])
        self.depth_noise_mm = float(spec.get("depth_noise_mm", 0.0))
        self._occ_cache = None

    def before_step(self, k: int):
        """Move bins + paired cubes smoothly during configured post-reset or mid-exec windows."""
        for idx_a, idx_b, s0, s1 in self.swap_pairs:
            if not (s0 <= k <= s1):
                continue
            key = (idx_a, idx_b, s0, s1)
            ba, bb = self.bins[idx_a], self.bins[idx_b]
            if key not in self._active_swap_start:
                pa, qa = _actor_xy_z_q(ba)
                pb, qb = _actor_xy_z_q(bb)
                # Abort mid-exec reshuffle if either bin is currently lifted by the robot!
                if pa[2] > 0.09 or pb[2] > 0.09:
                    self._active_swap_start[key] = None
                    continue
                self._active_swap_start[key] = (pa.copy(), qa.copy(), pb.copy(), qb.copy())
            saved = self._active_swap_start[key]
            if saved is None:
                continue
            pa0, qa0, pb0, qb0 = saved
            u = float(k - s0) / float(max(1, s1 - s0))
            # Smoothstep ease-in-out
            s = u * u * (3.0 - 2.0 * u)
            d = pb0[:2] - pa0[:2]
            dist = float(np.linalg.norm(d))
            perp = np.array([-d[1], d[0]]) / max(dist, 1e-6)
            lane = float(self.spec.get("lane_offset", 0.068)) * math.sin(math.pi * s)
            new_a = np.array([pa0[0] + d[0] * s + perp[0] * lane, pa0[1] + d[1] * s + perp[1] * lane, pa0[2]])
            new_b = np.array([pb0[0] - d[0] * s - perp[0] * lane, pb0[1] - d[1] * s - perp[1] * lane, pb0[2]])
            _set_actor_pose(ba, new_a, qa0)
            _set_actor_pose(bb, new_b, qb0)
            # Keep paired cubes glued directly under their bins!
            for b_act, npos in ((ba, new_a), (bb, new_b)):
                c_act = self.bin_to_cube.get(id(b_act))
                if c_act is not None:
                    cz, cq = self.init_cube_z[id(b_act)]
                    _set_actor_pose(c_act, [npos[0], npos[1], cz], cq)

    def _apply_appearance(self, rgb: np.ndarray) -> np.ndarray:
        if not self.appearances:
            return rgb
        r = rgb.astype(np.float32)
        for kind in self.appearances:
            if kind == "dim":
                r = r * 0.34
            elif kind == "bright":
                r = r * 1.55
            elif kind == "tint_warm":
                r[..., 0] *= 1.35
                r[..., 1] *= 0.90
                r[..., 2] *= 0.55
            elif kind == "tint_blue":
                r[..., 0] *= 0.52
                r[..., 1] *= 0.88
                r[..., 2] *= 1.45
            elif kind == "low_contrast":
                r = 128.0 + (r - 128.0) * 0.36
            elif kind == "gray_bins":
                # Darken bright near-white container pixels to light gray (like board_light_gray_containers)
                mn = r.min(axis=-1)
                mx = r.max(axis=-1)
                white_m = (mn > 195) & ((mx - mn) < 25)
                r[white_m] = r[white_m] * 0.80
            elif kind == "spot":
                H, W = r.shape[:2]
                vv, uu = np.mgrid[0:H, 0:W]
                gain = 0.38 + 1.35 * np.exp(-((uu - W * 0.35) ** 2 + (vv - H * 0.45) ** 2) / (2 * 55.0 ** 2))
                r = r * gain[..., None]
        return np.clip(r, 0, 255).astype(np.uint8)

    def patch(self, obs: dict) -> dict:
        # 1. Virtual 3D tall occluder pillar into front RGB + depth (leaving wrist clear!)
        if self.occ_box is not None and "front_rgb" in obs and "front_depth" in obs and "front_camera_extrinsic" in obs:
            frgb = obs["front_rgb"].copy()
            fdep = obs["front_depth"].copy()
            H, W = frgb.shape[:2]
            ext = np.asarray(obs["front_camera_extrinsic"], dtype=np.float64)
            K = np.array([[W / 2.0, 0, W / 2.0], [0, W / 2.0, W / 2.0], [0, 0, 1.0]])
            if self._occ_cache is None:
                self._occ_cache = _ray_box_depth_image(H, W, K, ext, self.occ_box[0], self.occ_box[1])
            hit, z_occ_m = self._occ_cache
            d2d = fdep.squeeze().astype(np.float64)
            in_mm = float(np.nanmax(d2d)) > 20.0
            cur_z_m = d2d * 0.001 if in_mm else d2d
            closer = hit & ((cur_z_m <= 0.01) | (z_occ_m < cur_z_m))
            if np.any(closer):
                # Add slight vertical shading gradient on pillar so it looks realistic
                vv = np.broadcast_to(np.arange(H)[:, None], (H, W))
                shade = np.clip(0.85 + 0.25 * (1.0 - vv / float(H)), 0.7, 1.15)
                for ch in range(3):
                    frgb[..., ch] = np.where(closer, np.clip(self.occ_color[ch] * shade, 0, 255).astype(np.uint8), frgb[..., ch])
                new_d = np.where(closer, z_occ_m * (1000.0 if in_mm else 1.0), d2d)
                obs["front_rgb"] = frgb
                obs["front_depth"] = new_d.reshape(fdep.shape).astype(fdep.dtype)

        # 2. Appearance perturbations on BOTH front and wrist RGB
        if self.appearances:
            if "front_rgb" in obs:
                obs["front_rgb"] = self._apply_appearance(obs["front_rgb"])
            if "wrist_rgb" in obs:
                obs["wrist_rgb"] = self._apply_appearance(obs["wrist_rgb"])

        # 3. Depth sensor noise
        if self.depth_noise_mm > 0.0:
            for k in ("front_depth", "wrist_depth"):
                if k in obs and obs[k] is not None:
                    d = obs[k].astype(np.float32)
                    in_mm = float(np.nanmax(d)) > 20.0
                    sig = self.depth_noise_mm if in_mm else self.depth_noise_mm * 0.001
                    obs[k] = np.clip(d + self.rng.normal(0.0, sig, size=d.shape), 0, 30000).astype(obs[k].dtype)
        return obs


def make(env, spec: dict, log=print):
    return VusInjector(env, spec, log=log)
