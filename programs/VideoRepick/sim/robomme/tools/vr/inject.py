"""Injection factory for VideoRepick (original RoboMME test harness only; method never imports this)."""
from __future__ import annotations

import numpy as np
import sapien

from tasks import plus_geo as pg


def _actor_pos(actor) -> np.ndarray:
    p = actor.pose.p
    if hasattr(p, "detach"):
        p = p.detach().cpu().numpy()
    return np.asarray(p, dtype=float).reshape(-1)[:3]


def _actor_quat(actor) -> np.ndarray:
    q = actor.pose.q
    if hasattr(q, "detach"):
        q = q.detach().cpu().numpy()
    return np.asarray(q, dtype=float).reshape(-1)[:4]


def _ray_box_patch(rgb: np.ndarray, depth_mm: np.ndarray, extrinsic: np.ndarray,
                   lo: np.ndarray, hi: np.ndarray, color=(155, 155, 155), K=pg.K_DEFAULT):
    """Render an axis-aligned 3D box into RGB-D via ray-AABB intersection."""
    if rgb is None or depth_mm is None or extrinsic is None:
        return rgb, depth_mm
    d_m = np.asarray(depth_mm, dtype=np.float64).squeeze()
    if np.nanmax(d_m) > 20.0:
        d_m = d_m / 1000.0
    H, W = d_m.shape
    R, t = extrinsic[:, :3], extrinsic[:, 3]
    C = -R.T @ t
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    dirs = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, dtype=float)], axis=-1) @ R
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (lo - C) / dirs
        t2 = (hi - C) / dirs
    tn = np.nanmax(np.minimum(t1, t2), axis=-1)
    tf = np.nanmin(np.maximum(t1, t2), axis=-1)
    valid_d = np.where(d_m > 0, d_m, 1e6)
    hit = (tn <= tf) & (tn > 0.02) & (tn < valid_d)
    if not hit.any():
        return rgb, depth_mm
    rgb_out = rgb.copy()
    rgb_out[hit] = np.asarray(color, dtype=np.uint8)
    d_out = np.asarray(depth_mm, dtype=np.float64).copy()
    d_out_sq = d_out.squeeze()
    d_out_sq[hit] = tn[hit] * 1000.0 if np.nanmax(depth_mm) > 20.0 else tn[hit]
    return rgb_out, d_out_sq.astype(np.asarray(depth_mm).dtype)


class VideoRepickInjector:
    def __init__(self, env, spec: dict, log=print):
        self.env = env
        self.u = env.unwrapped
        self.spec = dict(spec)
        self.log = log
        self.rng = np.random.default_rng(int(spec.get("seed", 0)))
        self.k = 0
        self.record = {"spec": dict(spec), "events": []}
        self._swaps_done = set()
        self._active_swap = None
        self._nudge_done = False

    def _cubes(self):
        return [c for c in getattr(self.u, "spawned_cubes", []) if c is not None]

    def _target(self):
        return getattr(self.u, "target_cube_1", None)

    def _set_xy(self, actor, xy):
        p = _actor_pos(actor)
        q = _actor_quat(actor)
        actor.set_pose(sapien.Pose(p=[float(xy[0]), float(xy[1]), float(p[2])], q=q.tolist()))

    def before_step(self, k: int):
        self.k = int(k)
        target = self._target()
        cubes = self._cubes()
        if target is None or len(cubes) < 2:
            return

        # 1. Execution-time nudge of target cube
        ns = self.spec.get("exec_nudge_step")
        if ns is not None and not self._nudge_done and k >= int(ns):
            tp = _actor_pos(target)
            if tp[2] < 0.035:  # only when sitting on table
                dx = float(self.spec.get("exec_nudge_dx", 0.08))
                dy = float(self.spec.get("exec_nudge_dy", 0.05))
                cand = np.array([np.clip(tp[0] + dx, -0.25, 0.14), np.clip(tp[1] + dy, -0.22, 0.22)])
                self._set_xy(target, cand)
                self._nudge_done = True
                self.record["events"].append({"k": k, "type": "nudge", "from": tp[:2].round(4).tolist(), "to": cand.round(4).tolist()})
                self.log(f"[inject k={k}] nudged target {tp[:2].round(3).tolist()} -> {cand.round(3).tolist()}")

        # 2. Execution-time smooth two-lane swap(s) between target and another cube
        if self._active_swap is not None:
            sw = self._active_swap
            sw["step"] += 1
            frac = min(1.0, sw["step"] / float(sw["n_steps"]))
            ang = np.pi * frac
            a0, b0 = sw["a0"], sw["b0"]
            dv = b0 - a0
            dist = float(np.linalg.norm(dv)) + 1e-9
            perp = np.array([-dv[1], dv[0]]) / dist
            lane = 0.032 * np.sin(ang)
            pa = a0 + (b0 - a0) * frac + perp * lane
            pb = b0 + (a0 - b0) * frac - perp * lane
            self._set_xy(sw["a"], pa)
            self._set_xy(sw["b"], pb)
            if sw["step"] >= sw["n_steps"]:
                self._active_swap = None
            return

        swap_steps = []
        if self.spec.get("exec_swap_step") is not None:
            swap_steps.append(int(self.spec["exec_swap_step"]))
        if self.spec.get("exec_swap2_step") is not None:
            swap_steps.append(int(self.spec["exec_swap2_step"]))
        for sstep in swap_steps:
            if sstep in self._swaps_done or k < sstep:
                continue
            tp = _actor_pos(target)
            if tp[2] >= 0.035:
                continue
            others = [c for c in cubes if c is not target and _actor_pos(c)[2] < 0.035]
            if not others:
                continue
            other = min(others, key=lambda c: np.linalg.norm(_actor_pos(c)[:2] - tp[:2]))
            op = _actor_pos(other)
            n_sw = int(self.spec.get("swap_frames", 8))
            self._active_swap = {"a": target, "b": other, "a0": tp[:2].copy(), "b0": op[:2].copy(), "step": 0, "n_steps": n_sw}
            self._swaps_done.add(sstep)
            self.record["events"].append({"k": k, "type": "swap", "a": tp[:2].round(4).tolist(), "b": op[:2].round(4).tolist(), "frames": n_sw})
            self.log(f"[inject k={k}] swapping target {tp[:2].round(3).tolist()} <-> {op[:2].round(3).tolist()} over {n_sw} steps")
            break

    def _recolour_view(self, rgb, depth_mm, extrinsic, mode):
        if rgb is None or depth_mm is None or extrinsic is None:
            return rgb
        world = pg.backproject(depth_mm, extrinsic)
        out = rgb.copy()
        target_col = {"grey": (145, 145, 145), "white": (235, 235, 235), "black": (28, 28, 28),
                      "blue": (60, 90, 210), "uniform": (130, 130, 130)}.get(mode, (145, 145, 145))
        for c in self._cubes():
            p = _actor_pos(c)
            m = (
                np.isfinite(world[..., 2])
                & (world[..., 2] > 0.008)
                & (np.abs(world[..., 0] - p[0]) < 0.032)
                & (np.abs(world[..., 1] - p[1]) < 0.032)
                & (world[..., 2] < p[2] + 0.030)
            )
            out[m] = np.asarray(target_col, dtype=np.uint8)
        return out

    def _apply_lighting(self, rgb, step_idx):
        if rgb is None:
            return rgb
        out = rgb.astype(np.float32)
        if self.spec.get("light_patches"):
            H, W = out.shape[:2]
            yy, xx = np.mgrid[0:H, 0:W]
            for j in range(3):
                cx = W * (0.5 + 0.35 * np.sin(0.05 * step_idx + 2.1 * j))
                cy = H * (0.55 + 0.28 * np.cos(0.04 * step_idx + 1.7 * j))
                r2 = ((xx - cx) ** 2 + (yy - cy) ** 2) / (42.0 ** 2)
                mask = np.exp(-r2)[..., None]
                out = out * (1.0 - 0.35 * mask) + np.array([255.0, 90.0, 220.0]) * (0.55 * mask)
        light = self.spec.get("light")
        if light == "dim":
            out *= 0.35
        elif light == "bright":
            out = out * 1.35 + 25.0
        elif light == "low_contrast":
            out = 128.0 + 0.35 * (out - 128.0)
        elif light == "tint_warm":
            out *= np.array([1.25, 0.92, 0.65])
        elif light == "tint_blue":
            out *= np.array([0.65, 0.90, 1.30])
        elif light == "spot":
            H, W = out.shape[:2]
            yy, xx = np.mgrid[0:H, 0:W]
            g = np.exp(-(((xx - W * 0.5) ** 2 + (yy - H * 0.55) ** 2) / (55.0 ** 2)))[..., None]
            out *= (0.25 + 1.15 * g)
        return np.clip(out, 0, 255).astype(np.uint8)

    def patch(self, o: dict) -> dict:
        out = dict(o)
        # Tall occluder in front view (leaves wrist view clear so wrist fallback is tested)
        occ = self.spec.get("tall_occluder")
        if occ:
            cfg = occ if isinstance(occ, dict) else {"x": 0.19, "y": 0.0, "hx": 0.025, "hy": 0.035, "top": 0.30}
            lo = np.array([cfg["x"] - cfg["hx"], cfg["y"] - cfg["hy"], 0.0])
            hi = np.array([cfg["x"] + cfg["hx"], cfg["y"] + cfg["hy"], cfg["top"]])
            if out.get("front_rgb") is not None and out.get("front_depth") is not None and out.get("front_camera_extrinsic") is not None:
                frgb, fdep = _ray_box_patch(out["front_rgb"], out["front_depth"], out["front_camera_extrinsic"], lo, hi)
                out["front_rgb"], out["front_depth"] = frgb, fdep
            if out.get("wrist_rgb") is not None and out.get("wrist_depth") is not None and out.get("wrist_camera_extrinsic") is not None:
                wrgb, wdep = _ray_box_patch(out["wrist_rgb"], out["wrist_depth"], out["wrist_camera_extrinsic"], lo, hi)
                out["wrist_rgb"], out["wrist_depth"] = wrgb, wdep

        rec = self.spec.get("recolour")
        if rec:
            if out.get("front_rgb") is not None:
                out["front_rgb"] = self._recolour_view(out["front_rgb"], out.get("front_depth"), out.get("front_camera_extrinsic"), rec)
            if out.get("wrist_rgb") is not None:
                out["wrist_rgb"] = self._recolour_view(out["wrist_rgb"], out.get("wrist_depth"), out.get("wrist_camera_extrinsic"), rec)

        if self.spec.get("light_patches") or self.spec.get("light"):
            if out.get("front_rgb") is not None:
                out["front_rgb"] = self._apply_lighting(out["front_rgb"], self.k)
            if out.get("wrist_rgb") is not None:
                out["wrist_rgb"] = self._apply_lighting(out["wrist_rgb"], self.k)

        dn = self.spec.get("depth_noise")
        if dn:
            std = float(dn)
            for dk in ("front_depth", "wrist_depth"):
                if out.get(dk) is not None:
                    d = np.asarray(out[dk], dtype=np.float64)
                    noise = self.rng.normal(0.0, std, d.shape)
                    d2 = np.where(d > 0, np.clip(d + noise, 1.0, 20000.0), d)
                    out[dk] = d2.astype(np.asarray(out[dk]).dtype)

        return out


def make(env, spec, log):
    return VideoRepickInjector(env, spec, log)
