"""Adversarial Multi-Factor Synthetic Injector for ButtonUnmask on ORIGINAL RoboMME (Gate B offline test harness).

Reproduces every Plus pattern observed in M1 at demo strength AND strictly harder:
  - staggered_waves: 0 (orig) | 2 | 3 (hides all cubes/bins at t=0..11, reveals in staggered waves)
  - wave_len: steps each wave stays visible (default 32; harder stress uses 18-22)
  - wave_gap: quiet steps between waves (default 12)
  - pillar_occlude: None | "target0" | "target1" | "moving" (renders a 30cm tall grey pillar in front RGB-D
    blocking the target cube from the front camera while leaving wrist view unobstructed)
  - lighting: None | "dim" | "warm_tint" | "blue_tint" | "low_contrast" | "spot"
  - button_recolor: False | True (recolors button pixels in front+wrist RGB)
  - depth_noise_mm: float (Gaussian depth noise in mm)
  - deadline: int (default 90; records whether button pressed before deadline)
  - disable_vlm: False | True (for Gate B VLM-on vs VLM-off ablation via env/opts check)

This module is strictly an offline test harness for original RoboMME (`fake_plus_sim.py`).
Method code never imports it.
"""
from __future__ import annotations

import numpy as np
import sapien

from tasks import plus_geo as pg
from tools.fake_plus.fake_plus_sim import actor_xyz


def _apply_lighting(rgb: np.ndarray, mode: str | None) -> np.ndarray:
    if not mode or mode == "clean":
        return rgb
    a = np.asarray(rgb, dtype=float)
    if mode == "dim":
        return np.clip(a * 0.28, 0, 255).astype(np.uint8)
    if mode == "warm_tint":
        return np.clip(a * np.array([1.28, 0.90, 0.50]), 0, 255).astype(np.uint8)
    if mode == "blue_tint":
        return np.clip(a * np.array([0.50, 0.86, 1.32]), 0, 255).astype(np.uint8)
    if mode == "low_contrast":
        m = a.mean()
        return np.clip(m + 0.35 * (a - m), 0, 255).astype(np.uint8)
    if mode == "spot":
        H, W = a.shape[:2]
        yy, xx = np.mgrid[0:H, 0:W]
        g = 0.25 + 1.15 * np.exp(-((xx - W * 0.35) ** 2 + (yy - H * 0.45) ** 2) / (2.0 * (0.28 * W) ** 2))
        return np.clip(a * g[..., None], 0, 255).astype(np.uint8)
    if mode == "local_tint":
        # Strong localized cyan-green spotlight on the table only (top robot links stay neutral -> foils white-balance!)
        H, W = a.shape[:2]
        yy, xx = np.mgrid[0:H, 0:W]
        mask = np.clip((yy - H * 0.22) / (H * 0.15), 0.0, 1.0)[..., None]
        # Blend table pixels toward heavily washed-out warm/amber glare so red/green/blue hues shift strongly
        shifted = np.stack([
            np.clip(a[..., 0] * 0.55 + 95.0, 0, 255),
            np.clip(a[..., 1] * 0.55 + 85.0, 0, 255),
            np.clip(a[..., 2] * 0.45 + 70.0, 0, 255),
        ], axis=-1)
        return np.clip(a * (1.0 - mask) + shifted * mask, 0, 255).astype(np.uint8)
    return rgb


def _paint_pillar(rgb: np.ndarray, depth_mm: np.ndarray, ext: np.ndarray, pillar_xy: np.ndarray,
                  half_xy=(0.032, 0.032), height=0.30) -> tuple[np.ndarray, np.ndarray]:
    """Paint a 3D vertical rectangular pillar (30cm tall) into front RGB + depth via exact z-buffering."""
    rgb_out = rgb.copy()
    dep_out = np.asarray(depth_mm).copy()
    d_sq = dep_out.squeeze().astype(float)
    H, W = d_sq.shape[:2]
    E = np.asarray(ext, dtype=float)
    K = pg.K_DEFAULT

    # Sample dense surface points on the pillar box (front & top & sides) and z-buffer into image
    xs = np.linspace(pillar_xy[0] - half_xy[0], pillar_xy[0] + half_xy[0], 26)
    ys = np.linspace(pillar_xy[1] - half_xy[1], pillar_xy[1] + half_xy[1], 26)
    zs = np.linspace(0.002, height, 70)
    # Build face grids: +x face (facing camera at x=+0.3), -y/+y side faces, top face
    pts = []
    # +x face
    yy, zz = np.meshgrid(ys, zs)
    pts.append(np.stack([np.full_like(yy, pillar_xy[0] + half_xy[0]), yy, zz], axis=-1).reshape(-1, 3))
    # -x face
    pts.append(np.stack([np.full_like(yy, pillar_xy[0] - half_xy[0]), yy, zz], axis=-1).reshape(-1, 3))
    # side faces
    xx, zz2 = np.meshgrid(xs, zs)
    pts.append(np.stack([xx, np.full_like(xx, pillar_xy[1] - half_xy[1]), zz2], axis=-1).reshape(-1, 3))
    pts.append(np.stack([xx, np.full_like(xx, pillar_xy[1] + half_xy[1]), zz2], axis=-1).reshape(-1, 3))
    # top face
    xxt, yyt = np.meshgrid(xs, ys)
    pts.append(np.stack([xxt, yyt, np.full_like(xxt, height)], axis=-1).reshape(-1, 3))
    P = np.concatenate(pts, axis=0)

    cam = P @ E[:, :3].T + E[:, 3]
    valid = cam[:, 2] > 0.05
    cam = cam[valid]
    u = np.round(K[0, 0] * cam[:, 0] / cam[:, 2] + K[0, 2]).astype(int)
    v = np.round(K[1, 1] * cam[:, 1] / cam[:, 2] + K[1, 2]).astype(int)
    z_mm = cam[:, 2] * 1000.0
    inb = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u, v, z_mm = u[inb], v[inb], z_mm[inb]

    # Z-buffer: only overwrite pixels closer than existing depth (so robot/front objects closer than pillar stay in front!)
    mask = np.zeros((H, W), dtype=bool)
    zbuf = np.full((H, W), np.inf)
    for ui, vi, zi in zip(u, v, z_mm):
        if zi < zbuf[vi, ui]:
            zbuf[vi, ui] = zi
            mask[vi, ui] = True
    # Fill 1-px dilation gaps for solid occlusion
    from scipy import ndimage
    mask_dil = ndimage.binary_closing(mask, iterations=2)
    zbuf_fill = np.where(mask, zbuf, np.nan)
    if mask_dil.any():
        med_z = float(np.nanmedian(zbuf_fill))
        zbuf_use = np.where(mask, zbuf, med_z)
        closer = mask_dil & ((d_sq <= 0) | (zbuf_use < d_sq))
        rgb_out[closer] = np.array([135, 138, 142], dtype=np.uint8)
        d_sq[closer] = np.round(zbuf_use[closer])
        if dep_out.ndim == 3:
            dep_out[..., 0] = d_sq.astype(dep_out.dtype)
        else:
            dep_out = d_sq.astype(dep_out.dtype)
    return rgb_out, dep_out


def _recolor_button(rgb: np.ndarray, depth_mm: np.ndarray, ext: np.ndarray, btn_xy: np.ndarray) -> np.ndarray:
    """Recolor pixels belonging to the button base/cap (dark navy base + bright orange-gold cap)."""
    try:
        world = pg.backproject(depth_mm, ext)
        dx = world[..., 0] - btn_xy[0]
        dy = world[..., 1] - btn_xy[1]
        r2 = dx * dx + dy * dy
        z = world[..., 2]
        out = rgb.copy()
        base_m = (r2 < 0.045 ** 2) & (z > 0.004) & (z <= 0.022)
        cap_m = (r2 < 0.026 ** 2) & (z > 0.022) & (z < 0.045)
        out[base_m] = np.array([28, 46, 98], dtype=np.uint8)
        out[cap_m] = np.array([235, 225, 195], dtype=np.uint8)
        # 5. Optional depth dropout on target cube 0 while uncovered (tests VLM visual rescue when depth misses a cube!)
        if self.cube_depth_drop and self.cube_origins:
            txy = self.cube_origins[0][0][:2]
            for dk, ek in (("front_depth", "front_camera_extrinsic"), ("wrist_depth", "wrist_camera_extrinsic")):
                if dk in o and ek in o:
                    try:
                        world = pg.backproject(o[dk], o[ek])
                        d2 = (world[..., 0] - txy[0]) ** 2 + (world[..., 1] - txy[1]) ** 2
                        # Only zero cube-height pixels (<= 4.5cm), leaving bins (>= 5.5cm) intact!
                        m = (d2 < 0.032 ** 2) & (world[..., 2] > 0.006) & (world[..., 2] < 0.048)
                        dep = np.asarray(o[dk]).copy()
                        if dep.ndim == 3:
                            dep[m, 0] = 0
                        else:
                            dep[m] = 0
                        o[dk] = dep
                    except Exception:
                        pass
        return out
    except Exception:
        return rgb


class ButtonUnmaskInjector:
    def __init__(self, env, spec: dict, log=print):
        self.env = env
        self.u = env.unwrapped
        self.spec = dict(spec)
        self.log = log
        self.rng = np.random.default_rng(int(spec.get("rng_seed", 42)))
        self.step_k = 0
        self.button_press_step = None
        self.deadline = int(spec.get("deadline", 90))
        self.staggered_waves = int(spec.get("staggered_waves", 0))
        self.wave_len = int(spec.get("wave_len", 32))
        self.wave_gap = int(spec.get("wave_gap", 12))
        self.pillar_mode = spec.get("pillar_occlude", None)
        self.lighting = spec.get("lighting", None)
        self.button_recolor = bool(spec.get("button_recolor", False))
        self.depth_noise_mm = float(spec.get("depth_noise_mm", 0.0))
        self.cube_depth_drop = bool(spec.get("cube_depth_drop", False))

        # Capture original bin and cube poses at reset
        # Note: original ButtonUnmask.reset() steps lift_and_drop_objects_back_to_original(start=0, end=64),
        # which already teleported bins to (10,10,10) and saved their true on-table origins in u._lift_drop_cache!
        self.bins = list(getattr(self.u, "spawned_bins", []))
        self.cubes = [getattr(self.u, f"target_cube_{i}") for i in range(3) if hasattr(self.u, f"target_cube_{i}")]
        ld_cache = getattr(self.u, "_lift_drop_cache", {}) or {}
        self.bin_origins = []
        self.cube_origins = []
        for b in self.bins:
            entry = ld_cache.get((id(b), 0, 64))
            if entry is not None and "origin" in entry:
                p = np.asarray(entry["origin"], dtype=float).ravel()[:3]
                q = np.asarray(entry["quat"], dtype=float).ravel()
            else:
                p = actor_xyz(b)
                q = np.asarray(b.pose.q.cpu().numpy() if hasattr(b.pose.q, "cpu") else b.pose.q, dtype=float).ravel()
            self.bin_origins.append((p.copy(), q.copy()))
        for c in self.cubes:
            p = actor_xyz(c)
            q = np.asarray(c.pose.q.cpu().numpy() if hasattr(c.pose.q, "cpu") else c.pose.q, dtype=float).ravel()
            self.cube_origins.append((p.copy(), q.copy()))

        self.btn_xy = actor_xyz(self.u.button_left)[:2] if hasattr(self.u, "button_left") else np.array([-0.18, 0.0])

        # Compute pillar XY to block the target cube from the front camera at eye=(0.3, 0, 0.4)
        self.pillar_xy = None
        self.pillar_y_start = 0.024
        self.pillar_y_end = -0.027
        if self.pillar_mode:
            target_idx = 1 if (self.pillar_mode == "target1" and len(self.cube_origins) > 1) else 0
            txy = self.cube_origins[target_idx][0][:2]
            # Place pillar at x = min(0.22, txy[0] + 0.14) along ray from camera (0.3, 0.0) to target (tx, ty)
            cam_xy = np.array([0.30, 0.0])
            px = max(txy[0] + 0.09, 0.16)
            px = min(px, 0.24)
            t_ray = (px - cam_xy[0]) / (txy[0] - cam_xy[0] - 1e-6)
            py = float(cam_xy[1] + t_ray * (txy[1] - cam_xy[1]))
            self.pillar_xy = np.array([px, py], dtype=float)
            self.pillar_y_start = py
            self.pillar_y_end = py - 0.05 if py >= 0 else py + 0.05

        # Assign each bin/cube to a wave if staggered_waves > 0
        self.bin_wave = []
        if self.staggered_waves > 0:
            n_w = self.staggered_waves
            for i in range(len(self.bins)):
                # Spread target cubes across distinct waves (cube 0 -> wave 0, cube 1 -> wave 1, cube 2 -> wave 2%n_w)
                self.bin_wave.append(i % n_w)
            # Neutralize original ButtonUnmask's built-in 0..64 lift_and_drop by pre-marking its cache dropped
            # and overriding step poses in before_step(k)!
            self._orig_step_fn = self.u.step
            self._install_wave_override()

        self.record = {
            "spec": self.spec,
            "n_bins": len(self.bins),
            "pillar_xy": None if self.pillar_xy is None else np.round(self.pillar_xy, 4).tolist(),
            "btn_xy": np.round(self.btn_xy, 4).tolist(),
            "button_press_step": None,
            "deadline_ok": True,
        }

    def _teleport(self, actor, p, q):
        actor.set_pose(sapien.Pose(p=np.asarray(p, dtype=np.float32).tolist(), q=np.asarray(q, dtype=np.float32).tolist()))
        try:
            actor.set_linear_velocity(np.zeros(3, dtype=np.float32))
            actor.set_angular_velocity(np.zeros(3, dtype=np.float32))
        except Exception:
            pass

    def _wave_bounds(self, w: int) -> tuple[int, int]:
        # Wave 0: 12..12+wave_len; Wave 1: next after gap, etc.
        t0 = 12 + w * (self.wave_len + self.wave_gap)
        t1 = t0 + self.wave_len
        return t0, t1

    def _apply_waves(self, k: int):
        # Teleport each hidden bin/cube to its OWN well-separated parking spot at z=0.03 (zero PhysX overlap, z <= 0.15!)
        for i, b in enumerate(self.bins):
            w = self.bin_wave[i]
            t0, t1 = self._wave_bounds(w)
            bp, bq = self.bin_origins[i]
            away_b = np.array([10.0 + 0.5 * i, 10.0, 0.03])
            away_c = np.array([10.0 + 0.5 * i, 12.0, 0.02])
            if k < t0:
                self._teleport(b, away_b, bq)
                if i < len(self.cubes):
                    self._teleport(self.cubes[i], away_c, self.cube_origins[i][1])
            elif t0 <= k < t1:
                self._teleport(b, away_b, bq)
                if i < len(self.cubes):
                    cp, cq = self.cube_origins[i]
                    self._teleport(self.cubes[i], cp, cq)
            elif k == t1:
                self._teleport(b, bp, bq)
                if i < len(self.cubes):
                    cp, cq = self.cube_origins[i]
                    self._teleport(self.cubes[i], cp, cq)

    def _install_wave_override(self):
        # Apply t=0 immediately so reset frame matches Plus (no cubes/bins at t=0!)
        self._apply_waves(0)
        # Monkey-patch lift_and_drop on this env instance by setting _lift_drop_cache as already past end_step
        orig_u = self.u
        inj = self
        from mani_skill.envs.sapien_env import BaseEnv
        def _custom_step(action):
            k = int(orig_u.elapsed_steps)
            inj._apply_waves(k)
            return BaseEnv.step(orig_u, action)
        orig_u.step = _custom_step

    def before_step(self, k: int):
        self.step_k = int(k)
        # Check button press status on original env
        if self.button_press_step is None and hasattr(self.u, "button_left"):
            try:
                from robomme.robomme_env.utils.subgoal_evaluate_func import is_button_pressed
                if is_button_pressed(self.u, obj=self.u.button_left):
                    self.button_press_step = int(k)
                    self.record["button_press_step"] = int(k)
                    self.record["deadline_ok"] = (int(k) < self.deadline)
            except Exception:
                pass
        # Update moving pillar after button press
        if self.pillar_mode == "moving" and self.pillar_xy is not None and self.button_press_step is not None:
            dt = max(0, int(k) - self.button_press_step - 2)
            frac = min(1.0, dt / 26.0)
            self.pillar_xy[1] = self.pillar_y_start + frac * (self.pillar_y_end - self.pillar_y_start)

    def patch(self, obs: dict) -> dict:
        o = dict(obs)
        # 0. At reset frame (step_k == 0) under staggered_waves, mask original t=0 cubes out of depth so t=0 matches Plus (empty table + button only)
        if self.staggered_waves > 0 and self.step_k == 0 and self.cube_origins:
            for dk, ek in (("front_depth", "front_camera_extrinsic"), ("wrist_depth", "wrist_camera_extrinsic")):
                if dk in o and ek in o:
                    try:
                        world = pg.backproject(o[dk], o[ek])
                        dep = np.asarray(o[dk]).copy()
                        for cp, _ in self.cube_origins:
                            d2 = (world[..., 0] - cp[0]) ** 2 + (world[..., 1] - cp[1]) ** 2
                            m = (d2 < 0.036 ** 2) & (world[..., 2] > 0.006) & (world[..., 2] < 0.055)
                            if dep.ndim == 3:
                                dep[m, 0] = 0
                            else:
                                dep[m] = 0
                        o[dk] = dep
                    except Exception:
                        pass
        # 1. Button recolor (both views)
        if self.button_recolor:
            if "front_rgb" in o and "front_depth" in o and "front_camera_extrinsic" in o:
                o["front_rgb"] = _recolor_button(o["front_rgb"], o["front_depth"], o["front_camera_extrinsic"], self.btn_xy)
            if "wrist_rgb" in o and "wrist_depth" in o and "wrist_camera_extrinsic" in o:
                o["wrist_rgb"] = _recolor_button(o["wrist_rgb"], o["wrist_depth"], o["wrist_camera_extrinsic"], self.btn_xy)
        # 2. Tall occluder pillar in FRONT camera only (wrist sees over/behind it, just like Plus!)
        if self.pillar_xy is not None and "front_rgb" in o and "front_depth" in o and "front_camera_extrinsic" in o:
            o["front_rgb"], o["front_depth"] = _paint_pillar(o["front_rgb"], o["front_depth"], o["front_camera_extrinsic"], self.pillar_xy)
        # 3. Lighting perturbation (both views)
        if self.lighting:
            if "front_rgb" in o:
                o["front_rgb"] = _apply_lighting(o["front_rgb"], self.lighting)
            if "wrist_rgb" in o:
                o["wrist_rgb"] = _apply_lighting(o["wrist_rgb"], self.lighting)
        # 4. Depth noise (both views)
        if self.depth_noise_mm > 0:
            for dk in ("front_depth", "wrist_depth"):
                if dk in o:
                    d = np.asarray(o[dk], dtype=float)
                    valid = d > 0
                    noise = self.rng.normal(0.0, self.depth_noise_mm, size=d.shape)
                    d = np.where(valid, np.clip(d + noise, 1.0, 30000.0), d)
                    o[dk] = np.round(d).astype(np.asarray(o[dk]).dtype)
        # 5. Optional depth dropout on target cube 0 while uncovered (tests VLM visual rescue when depth misses a cube!)
        if self.cube_depth_drop and self.cube_origins:
            txy = self.cube_origins[0][0][:2]
            for dk, ek in (("front_depth", "front_camera_extrinsic"), ("wrist_depth", "wrist_camera_extrinsic")):
                if dk in o and ek in o:
                    try:
                        world = pg.backproject(o[dk], o[ek])
                        d2 = (world[..., 0] - txy[0]) ** 2 + (world[..., 1] - txy[1]) ** 2
                        # Only zero cube-height pixels (<= 4.5cm), leaving bins (>= 5.5cm) intact!
                        m = (d2 < 0.032 ** 2) & (world[..., 2] > 0.006) & (world[..., 2] < 0.048)
                        dep = np.asarray(o[dk]).copy()
                        if dep.ndim == 3:
                            dep[m, 0] = 0
                        else:
                            dep[m] = 0
                        o[dk] = dep
                    except Exception:
                        pass
        return o


def make(env, spec, log=print):
    return ButtonUnmaskInjector(env, spec, log=log)
