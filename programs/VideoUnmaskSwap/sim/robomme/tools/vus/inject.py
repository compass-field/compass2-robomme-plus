"""Scene-change & perceptual-stress injector for VideoUnmaskSwap on Original RoboMME (test harness only).

Supports:
  late_swap      : 1 or 2 bin swaps continuing during early execution (steps 2..52, 52..92)
  mid_exec_swap  : a swap mid-execution (steps 90..125) to trigger TargetStillTherePremise + rebuild
  tall_occluder  : renders a 3D tall pillar (z up to 0.30 m) into front RGB-D (occluding front, visible in wrist)
  lighting       : "dim" | "bright" | "tint_warm" | "tint_blue" | "spot" | "low_contrast"
  recolour_bins  : recolours white bins (e.g. dark grey / blue) to stress policy hover & colour matching
  depth_noise_mm : Gaussian depth noise std in mm
  occlude_cube_front : paints a cover/occluder over one cube in front RGB-D during video only
"""
from __future__ import annotations

import numpy as np

from robomme.robomme_env.utils.statechange import (
    lift_and_drop_objectA_onto_objectB,
    swap_flat_two_lane,
)


def _ray_box_depth(K, ext, box_min, box_max, H=256, W=256):
    """Exact ray-AABB intersection in world frame for a 256x256 camera (returns hit mask, depth_mm)."""
    R = ext[:, :3]
    t = ext[:, 3]
    cam_pos = -R.T @ t
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    dirs_cam = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], axis=-1)
    dirs_w = dirs_cam @ R  # row-wise R.T @ d
    inv_d = np.where(np.abs(dirs_w) > 1e-9, 1.0 / np.where(np.abs(dirs_w) > 1e-9, dirs_w, 1e-9), 1e9)
    t0 = (box_min - cam_pos) * inv_d
    t1 = (box_max - cam_pos) * inv_d
    tmin = np.max(np.minimum(t0, t1), axis=-1)
    tmax = np.min(np.maximum(t0, t1), axis=-1)
    hit = (tmax > np.maximum(tmin, 0.05)) & (tmin > 0.05)
    # z-depth in camera frame = tmin (since dirs_cam[..., 2] == 1)
    depth_mm = np.where(hit, tmin * 1000.0, np.inf)
    return hit, depth_mm


class VUSInjector:
    def __init__(self, env, spec: dict, log=print):
        self.env = env
        self.u = env.unwrapped
        self.spec = dict(spec or {})
        self.log = log
        self.rng = np.random.default_rng(int(self.spec.get("seed", 42)))
        self.step_k = 0
        self.video_idx = 0

        bins = list(getattr(self.u, "spawned_bins", []))
        self.late_swaps = []
        n_late = int(self.spec.get("late_swap", 0))
        if n_late >= 1 and len(bins) >= 2:
            # Swap target bin 0 with another bin so target definitely moves during early exec!
            b0 = getattr(self.u, "selected_bins", bins)[0]
            others = [b for b in bins if b is not b0]
            b1 = others[0]
            self.late_swaps.append((b0, b1, 2, 46))
            if n_late >= 2 and len(bins) >= 3:
                b2 = others[1] if len(others) > 1 else b0
                self.late_swaps.append((b1, b2, 46, 86))

        self.mid_swaps = []
        if self.spec.get("mid_exec_swap") and len(bins) >= 2:
            b0 = getattr(self.u, "selected_bins", bins)[0]
            others = [b for b in bins if b is not b0]
            self.mid_swaps.append((b0, others[0], 70, 110))

        # Precompute tall occluder pillar mask for fixed front camera
        self.pillar = None
        if self.spec.get("tall_occluder"):
            px = float(self.spec.get("pillar_x", 0.16))
            py = float(self.spec.get("pillar_y", 0.02))
            self.pillar = (
                np.array([px - 0.025, py - 0.025, 0.0]),
                np.array([px + 0.025, py + 0.025, 0.30]),
                tuple(self.spec.get("pillar_rgb", [140, 70, 160])),
            )
        self._pillar_cache = None
        self.record = {
            "spec": self.spec,
            "late_swaps": [(s, e) for _, _, s, e in self.late_swaps],
            "mid_swaps": [(s, e) for _, _, s, e in self.mid_swaps],
        }

    def before_step(self, k: int):
        self.step_k = k
        all_bins = list(getattr(self.u, "spawned_bins", []))
        for b_a, b_b, s0, s1 in self.late_swaps + self.mid_swaps:
            if s0 <= k <= s1:
                swap_flat_two_lane(
                    self.u,
                    cube_a=b_a,
                    cube_b=b_b,
                    start_step=s0,
                    end_step=s1,
                    cur_step=k,
                    lane_offset=0.07,
                    smooth=True,
                    keep_upright=True,
                    other_cube=[b for b in all_bins if b not in (b_a, b_b)],
                )
                for c_act, b_act in getattr(self.u, "cube_bin_pairs", []):
                    if c_act is not None and b_act is not None:
                        lift_and_drop_objectA_onto_objectB(
                            self.u, obj_a=c_act, obj_b=b_act,
                            start_step=s0, end_step=s1, cur_step=k,
                        )

    def _apply_lighting(self, rgb: np.ndarray) -> np.ndarray:
        mode = self.spec.get("lighting")
        if not mode:
            return rgb
        a = rgb.astype(np.float32)
        if mode == "dim":
            a *= 0.45
        elif mode == "bright":
            a = a * 1.35 + 20.0
        elif mode == "tint_warm":
            a *= np.array([1.15, 0.92, 0.65], dtype=np.float32)
        elif mode == "tint_blue":
            a *= np.array([0.70, 0.90, 1.22], dtype=np.float32)
        elif mode == "low_contrast":
            a = 128.0 + 0.45 * (a - 128.0)
        elif mode == "spot":
            H, W = a.shape[:2]
            yy, xx = np.mgrid[0:H, 0:W]
            r2 = ((xx - W * 0.5) / (W * 0.45)) ** 2 + ((yy - H * 0.5) / (H * 0.45)) ** 2
            vig = np.clip(1.25 - 0.85 * r2, 0.25, 1.25)[..., None]
            a *= vig
        return np.clip(a, 0, 255).astype(np.uint8)

    def _apply_recolour_bins(self, rgb: np.ndarray, depth: np.ndarray | None, ext: np.ndarray | None) -> np.ndarray:
        col = self.spec.get("recolour_bins")
        if not col or rgb is None:
            return rgb
        # Bright near-white pixels on table objects (avoid bright robot links? global shift on bright grey/white)
        a = rgb.astype(np.float32)
        is_white = (a.min(axis=-1) > 185) & ((a.max(axis=-1) - a.min(axis=-1)) < 25)
        if depth is not None:
            d = np.asarray(depth).squeeze()
            if d.ndim == 3:
                d = d[-1]
            # Only tint pixels in mid workspace depth (not robot arm very close < 400mm)
            is_white &= (d > 420) & (d < 1200)
        target = np.array(col, dtype=np.float32)
        a[is_white] = a[is_white] * (target / 225.0)
        return np.clip(a, 0, 255).astype(np.uint8)

    def patch(self, o: dict) -> dict:
        out = dict(o)
        # Apply tall pillar to front RGB-D
        if self.pillar is not None and out.get("front_rgb") is not None and out.get("front_depth") is not None:
            if self._pillar_cache is None:
                K = np.array([[128.0, 0.0, 128.0], [0.0, 128.0, 128.0], [0.0, 0.0, 1.0]])
                ext = np.asarray(out["front_camera_extrinsic"], dtype=float)
                self._pillar_cache = _ray_box_depth(K, ext, self.pillar[0], self.pillar[1])
            hit, p_dep = self._pillar_cache
            fd = np.asarray(out["front_depth"]).copy()
            sq = fd.squeeze()
            in_m = np.nanmax(sq) < 20.0
            fd_mm = sq * 1000.0 if in_m else sq
            vis = hit & ((fd_mm <= 0) | (p_dep < fd_mm))
            if vis.any():
                rgb = np.asarray(out["front_rgb"]).copy()
                rgb[vis] = np.array(self.pillar[2], dtype=np.uint8)
                out["front_rgb"] = rgb
                fd_mm[vis] = p_dep[vis]
                new_d = (fd_mm / 1000.0) if in_m else fd_mm
                out["front_depth"] = new_d.reshape(fd.shape).astype(fd.dtype)

        if self.spec.get("recolour_bins"):
            if out.get("front_rgb") is not None:
                out["front_rgb"] = self._apply_recolour_bins(out["front_rgb"], out.get("front_depth"), out.get("front_camera_extrinsic"))
            if out.get("wrist_rgb") is not None:
                out["wrist_rgb"] = self._apply_recolour_bins(out["wrist_rgb"], out.get("wrist_depth"), None)

        if self.spec.get("lighting"):
            if out.get("front_rgb") is not None:
                out["front_rgb"] = self._apply_lighting(out["front_rgb"])
            if out.get("wrist_rgb") is not None:
                out["wrist_rgb"] = self._apply_lighting(out["wrist_rgb"])

        sig_mm = float(self.spec.get("depth_noise_mm", 0.0))
        if sig_mm > 0:
            for k in ("front_depth", "wrist_depth"):
                if out.get(k) is not None:
                    arr = np.asarray(out[k], dtype=np.float64).copy()
                    in_m = np.nanmax(arr) < 20.0
                    noise = self.rng.normal(0.0, sig_mm / (1000.0 if in_m else 1.0), size=arr.shape)
                    valid = arr > 0
                    arr[valid] = np.maximum(0.001, arr[valid] + noise[valid])
                    out[k] = arr.astype(out[k].dtype)

        return out


def make(env, spec: dict, log=print):
    return VUSInjector(env, spec, log)
