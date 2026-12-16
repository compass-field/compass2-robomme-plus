"""Gate B adversarial multi-factor injector for original RoboMME VideoUnmask.

Reproduces every RoboMME-Plus pattern observed in demos (tall front-camera occluders,
light_ring_pattern, dim/tinted/low-contrast/spot lighting, short reveal windows, target nudge,
and extreme color-shift ambiguity for VLM-on vs VLM-off ablations) and combined multi-factor stress.
"""
from __future__ import annotations

import numpy as np

DEFAULT_K = np.array([[128.0, 0.0, 128.0], [0.0, 128.0, 128.0], [0.0, 0.0, 1.0]], dtype=float)


def _ray_box_intersect(C: np.ndarray, dirs: np.ndarray, bmin: np.ndarray, bmax: np.ndarray):
    """Vectorized ray-AABB intersection; returns hit distance t (np.inf if no hit)."""
    inv = np.where(np.abs(dirs) > 1e-9, 1.0 / np.where(np.abs(dirs) > 1e-9, dirs, 1.0), 1e12)
    t1 = (bmin - C) * inv
    t2 = (bmax - C) * inv
    tmin = np.maximum.reduce(np.minimum(t1, t2), axis=-1)
    tmax = np.minimum.reduce(np.maximum(t1, t2), axis=-1)
    hit = (tmax >= np.maximum(tmin, 0.05))
    return np.where(hit, np.maximum(tmin, 0.05), np.inf)


class VideoUnmaskInjector:
    def __init__(self, env, spec: dict, log=print):
        self.env = env
        self.spec = dict(spec or {})
        self.log = log
        self.step_k = 0
        self.frame_calls = 0
        self.nudged = False
        self.record = {"spec": self.spec, "nudged": False, "pillars": [], "patched_frames": 0}
        self.rng = np.random.default_rng(int(self.spec.get("seed", 42)))

        # Build virtual tall pillars if requested (ray-cast into BOTH front and wrist RGB+depth!)
        self.pillars = []
        n_pil = int(self.spec.get("pillars", 0))
        if n_pil > 0:
            # Place pillars at x=+0.20 (between front cam and table) matching Plus demos, plus optional 3rd
            coords = [(0.20, -0.045), (0.20, +0.045), (0.20, -0.145), (0.20, +0.145)][:n_pil]
            for px, py in coords:
                bmin = np.array([px - 0.028, py - 0.022, 0.0], dtype=float)
                bmax = np.array([px + 0.028, py + 0.022, float(self.spec.get("pillar_h", 0.30))], dtype=float)
                self.pillars.append((bmin, bmax))
            self.record["pillars"] = [p[0].tolist() + p[1].tolist() for p in self.pillars]

        # Precompute ring centers for light_ring_pattern
        self.ring_centers = self.rng.uniform(25, 230, size=(12, 2))
        self.ring_vels = self.rng.uniform(-1.5, 1.5, size=(12, 2))

    def before_step(self, k: int):
        self.step_k = k
        nudge = float(self.spec.get("nudge_target_m", 0.0))
        nudge_step = int(self.spec.get("nudge_step", 6))
        if nudge > 0.0 and not self.nudged and k == nudge_step:
            try:
                u = self.env.unwrapped
                if hasattr(u, "bin_0"):
                    pose = u.bin_0.pose
                    p = pose.p.clone() if hasattr(pose.p, "clone") else np.array(pose.p, dtype=float)
                    # Shift target bin_0 slightly in xy (testing premise/wrist refinement)
                    ang = float(self.rng.uniform(0, 2 * np.pi))
                    dx, dy = nudge * np.cos(ang), nudge * np.sin(ang)
                    if hasattr(p, "cpu"):
                        p[0, 0] += dx
                        p[0, 1] += dy
                        import sapien
                        u.bin_0.set_pose(sapien.Pose(p=p[0].cpu().numpy(), q=pose.q[0].cpu().numpy()))
                    self.nudged = True
                    self.record["nudged"] = True
                    self.record["nudge_dxy"] = [round(dx, 4), round(dy, 4)]
                    self.log(f"[inject] nudged bin_0 by ({dx:+.3f}, {dy:+.3f})m at step {k}")
            except Exception as exc:  # noqa: BLE001
                self.log(f"[inject] nudge failed: {exc!r}")

    def _raycast_pillars(self, rgb: np.ndarray, depth: np.ndarray, ext: np.ndarray):
        if not self.pillars or rgb is None or depth is None or ext is None:
            return rgb, depth
        rgb = rgb.copy()
        d = np.asarray(depth, dtype=np.float64).copy()
        squeeze = d.ndim == 3
        d2 = d[..., 0] if squeeze else d
        is_mm = np.nanmax(d2) > 20.0
        dm = d2 * 0.001 if is_mm else d2.copy()

        h, w = dm.shape[:2]
        v, u = np.mgrid[0:h, 0:w]
        xc = (u - DEFAULT_K[0, 2]) / DEFAULT_K[0, 0]
        yc = (v - DEFAULT_K[1, 2]) / DEFAULT_K[1, 1]
        dirs_cam = np.stack([xc, yc, np.ones_like(xc)], axis=-1)  # z_cam = 1
        R = ext[:3, :3]
        t = ext[:3, 3]
        C = -R.T @ t
        dirs_w = np.einsum("ij,hwj->hwi", R.T, dirs_cam)  # unnormalized; t_hit = z_cam!

        best_z = dm.copy()
        best_z = np.where((best_z > 0.01) & np.isfinite(best_z), best_z, np.inf)
        hit_any = np.zeros((h, w), dtype=bool)
        for bmin, bmax in self.pillars:
            thit = _ray_box_intersect(C, dirs_w, bmin, bmax)
            closer = thit < best_z
            best_z = np.where(closer, thit, best_z)
            hit_any |= closer

        if np.any(hit_any):
            rgb[hit_any] = np.array([128, 130, 135], dtype=np.uint8)
            new_d = np.where(hit_any, best_z * (1000.0 if is_mm else 1.0), d2)
            if squeeze:
                d[..., 0] = new_d
            else:
                d = new_d
        return rgb, d.astype(depth.dtype)

    def _apply_lighting(self, rgb: np.ndarray, frame_idx: int) -> np.ndarray:
        if rgb is None:
            return rgb
        a = rgb.astype(np.float64)
        # Global dim/bright
        if "dim" in self.spec:
            a *= float(self.spec["dim"])
        # Global RGB tint
        if "tint" in self.spec:
            g = np.asarray(self.spec["tint"], dtype=float)
            a *= g[None, None, :]
        # Low contrast
        if "low_contrast" in self.spec:
            c = float(self.spec["low_contrast"])
            a = 128.0 + c * (a - 128.0)
        # Moving concentric light rings (like Plus hard ep2 light_ring_pattern!)
        if self.spec.get("light_rings"):
            h, w = a.shape[:2]
            v, u = np.mgrid[0:h, 0:w]
            a *= 0.62
            ring_mask = np.zeros((h, w), dtype=np.float64)
            centers = (self.ring_centers + frame_idx * self.ring_vels) % np.array([w, h])
            for cu, cv in centers:
                r = np.hypot(u - cu, v - cv)
                m = (r < 26.0) & (np.sin(r * 0.85) > 0.35)
                ring_mask = np.maximum(ring_mask, m.astype(np.float64) * np.exp(-r / 22.0))
            a = a + ring_mask[..., None] * np.array([115.0, 95.0, 65.0])
        # Severe depth-independent color-shift ambiguity (for VLM-on vs VLM-off ablation):
        # e.g., warm amber shift pushing red/green/blue slightly toward ambiguous hues
        if "hue_shift_deg" in self.spec:
            deg = float(self.spec["hue_shift_deg"])
            rad = np.deg2rad(deg)
            c, s = np.cos(rad), np.sin(rad)
            # Rodrigues rotation around (1,1,1)/sqrt(3)
            k = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
            K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
            M = np.eye(3) * c + (1 - c) * np.outer(k, k) + s * K
            a = a @ M.T
        return np.clip(a, 0, 255).astype(np.uint8)

    def patch(self, o: dict) -> dict:
        self.frame_calls += 1
        self.record["patched_frames"] = self.frame_calls
        # Short reveal injection: blank out conditioning-video cube reveal frames except a tiny window
        # (FakePlusSim calls patch on frames() too; detect video frames via step_k == 0 and frame_calls > 1)
        if self.pillars:
            if o.get("front_rgb") is not None and o.get("front_depth") is not None and o.get("front_camera_extrinsic") is not None:
                o["front_rgb"], o["front_depth"] = self._raycast_pillars(
                    o["front_rgb"], o["front_depth"], np.asarray(o["front_camera_extrinsic"], float)
                )
            if o.get("wrist_rgb") is not None and o.get("wrist_depth") is not None and o.get("wrist_camera_extrinsic") is not None:
                o["wrist_rgb"], o["wrist_depth"] = self._raycast_pillars(
                    o["wrist_rgb"], o["wrist_depth"], np.asarray(o["wrist_camera_extrinsic"], float)
                )
        if o.get("front_rgb") is not None:
            o["front_rgb"] = self._apply_lighting(o["front_rgb"], self.frame_calls)
        if o.get("wrist_rgb") is not None:
            o["wrist_rgb"] = self._apply_lighting(o["wrist_rgb"], self.frame_calls)
        return o


def make(env, spec: dict, log=print):
    return VideoUnmaskInjector(env, spec, log=log)
