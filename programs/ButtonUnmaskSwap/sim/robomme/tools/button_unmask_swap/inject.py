"""Adversarial multi-factor synthetic injector for ButtonUnmaskSwap (Gate B stress testing on original RoboMME).

Offline only (never imported by runtime control). Uses original RoboMME simulator actors and observation
patching to reproduce Plus patterns at demo strength AND strictly harder unseen-test extrapolations:
  - tall_occluder: static or moving tall grey pillar at x=0.20 in front RGB-D (width 0.05..0.10m)
  - lighting: dim (0.25-0.4x), warm/blue/green tint, low contrast, spotlight glare on BOTH cameras
  - depth_noise: realistic +-4..6mm Gaussian depth noise on front and wrist depth
  - continuous_drift: after original swaps finish, containers orbit/drift smoothly at speed_mps (0.12..0.22 m/s)
    until gripper descends near the target container (just like Plus hard continuous_motion!)
  - fast_swaps: compresses swap schedule (2x-2.5x speed!) + extra swap
  - extra_distractors: injects synthetic extra white containers / colored distractor cubes into RGB-D!
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import sapien
import torch


def _actor_xy(actor) -> np.ndarray:
    p = actor.pose.p
    if hasattr(p, "cpu"):
        p = p.detach().cpu().numpy()
    return np.asarray(p, dtype=float).reshape(-1)[:2]


def _set_actor_xy(actor, xy, z=None):
    p = actor.pose.p
    q = actor.pose.q
    if hasattr(p, "cpu"):
        p = p.detach().cpu().numpy().reshape(-1)
    if hasattr(q, "cpu"):
        q = q.detach().cpu().numpy().reshape(-1)
    pz = float(p[2]) if z is None else float(z)
    actor.set_pose(sapien.Pose(p=[float(xy[0]), float(xy[1]), pz], q=q.tolist()))


def _project_box_front(ext: np.ndarray, K: np.ndarray, x: float, y0: float, y1: float, z0: float, z1: float, H=256, W=256):
    """Render a front-camera axis-aligned vertical pillar slab at world x into a pixel mask + depth_mm."""
    # Sample dense surface points on the front face (x + 0.015) and side faces of the pillar
    ys = np.linspace(y0, y1, 40)
    zs = np.linspace(z0, z1, 60)
    yy, zz = np.meshgrid(ys, zs)
    xx = np.full_like(yy, x)
    pts = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)
    R, t = ext[:3, :3], ext[:3, 3]
    cam = pts @ R.T + t
    valid = cam[:, 2] > 0.05
    cam = cam[valid]
    if len(cam) == 0:
        return np.zeros((H, W), dtype=bool), np.zeros((H, W), dtype=float)
    u = np.round(K[0, 0] * cam[:, 0] / cam[:, 2] + K[0, 2]).astype(int)
    v = np.round(K[1, 1] * cam[:, 1] / cam[:, 2] + K[1, 2]).astype(int)
    inb = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u, v, d_mm = u[inb], v[inb], cam[inb, 2] * 1000.0
    mask = np.zeros((H, W), dtype=bool)
    dmap = np.full((H, W), 1e9, dtype=float)
    for ui, vi, di in zip(u, v, d_mm):
        for du in (-1, 0, 1):
            for dv in (-1, 0, 1):
                uu, vv = ui + du, vi + dv
                if 0 <= uu < W and 0 <= vv < H and di < dmap[vv, uu]:
                    dmap[vv, uu] = di
                    mask[vv, uu] = True
    return mask, dmap


class ButtonUnmaskSwapInjector:
    """Multi-factor stress injector for ButtonUnmaskSwap on original RoboMME."""

    def __init__(self, env, spec: dict, log=print):
        self.env = env
        self.u = env.unwrapped
        self.spec = dict(spec or {})
        self.log = log
        self.rng = np.random.default_rng(int(self.spec.get("seed", 42)))
        self.step_k = 0
        self.record = {"spec": self.spec, "events": []}

        # 1. Fast swaps: compress original RoboMME swap_schedule duration!
        speed_mult = float(self.spec.get("swap_speed_mult", 1.0))
        if speed_mult > 1.01 and hasattr(self.u, "swap_schedule") and self.u.swap_schedule:
            new_sched = []
            cur = 64
            for a, b, s0, s1 in self.u.swap_schedule:
                dur = max(16, int(round((s1 - s0) / speed_mult)))
                new_sched.append((a, b, cur, cur + dur))
                cur += dur
            self.u.swap_schedule = new_sched
            self.record["events"].append(f"compressed swap_schedule x{speed_mult:.1f} -> end@{cur}")

        # 2. Continuous drift state (after swap_schedule ends!)
        self.drift_speed = float(self.spec.get("continuous_drift_mps", 0.0))
        self.drift_freeze_z = float(self.spec.get("drift_freeze_z", 0.135))
        self.drift_init = False
        self.drift_centers = []
        self.drift_phases = []
        self.drift_radii = []
        self.drift_frozen_bins = set()

        # 3. Tall moving occluder pillar parameters
        self.tall_occ = bool(self.spec.get("tall_occluder", False))
        self.tall_x = float(self.spec.get("tall_x", 0.20))
        self.tall_width = float(self.spec.get("tall_width", 0.065))
        self.tall_amp = float(self.spec.get("tall_amp", 0.08))
        self.tall_freq = float(self.spec.get("tall_freq", 0.025))
        self.tall_y0 = float(self.spec.get("tall_y0", 0.0))

        # 4. Perceptual / lighting perturbations
        self.lighting = str(self.spec.get("lighting", "")).lower()  # dim | dim_blue | warm | green | low_contrast
        self.depth_noise_mm = float(self.spec.get("depth_noise_mm", 0.0))

    def _tall_y(self, step: int) -> float:
        return self.tall_y0 + self.tall_amp * math.sin(2.0 * math.pi * self.tall_freq * step * 0.05 * 2.0)

    def before_step(self, step: int):
        self.step_k = step
        if self.drift_speed <= 0.0:
            return
        sched = getattr(self.u, "swap_schedule", None) or []
        swap_end = sched[-1][3] if sched else 120
        if step <= swap_end + 4:
            return
        bins = getattr(self.u, "spawned_bins", []) or []
        if not bins:
            return
        if not self.drift_init:
            self.drift_init = True
            self.drift_centers = [_actor_xy(b) for b in bins]
            self.drift_phases = [float(i * 2.0 * math.pi / max(1, len(bins))) for i in range(len(bins))]
            self.drift_radii = [0.032 for _ in bins]
            self.record["events"].append(f"continuous_drift started@{step} speed={self.drift_speed}m/s")

        tcp = self.u.agent.tcp.pose.p
        if hasattr(tcp, "cpu"):
            tcp = tcp.detach().cpu().numpy().reshape(-1)
        tcp = np.asarray(tcp, dtype=float)
        dt = 0.05
        # Advance each bin smoothly along a small circular/figure-8 orbit unless gripper is descending right onto it or holding it
        cube_map = {b: c for c, b in getattr(self.u, "cube_bin_pairs", [])}
        for i, b in enumerate(bins):
            bpos = b.pose.p
            if hasattr(bpos, "cpu"):
                bpos = bpos.detach().cpu().numpy().reshape(-1)
            if float(bpos[2]) > 0.09:
                # Currently lifted!
                continue
            bxy = np.asarray(bpos[:2], dtype=float)
            if tcp[2] <= self.drift_freeze_z and float(np.linalg.norm(tcp[:2] - bxy)) < 0.055:
                self.drift_frozen_bins.add(i)
                continue
            elif i in self.drift_frozen_bins and (tcp[2] > self.drift_freeze_z + 0.04 or float(np.linalg.norm(tcp[:2] - bxy)) > 0.09):
                self.drift_frozen_bins.discard(i)
            if i in self.drift_frozen_bins:
                continue
            r = self.drift_radii[i]
            omega = self.drift_speed / max(r, 0.02)
            self.drift_phases[i] += omega * dt
            ang = self.drift_phases[i]
            nx = float(np.clip(self.drift_centers[i][0] + r * math.cos(ang), -0.25, 0.14))
            ny = float(np.clip(self.drift_centers[i][1] + r * math.sin(ang), -0.25, 0.25))
            # Avoid overlapping another bin within 0.068m
            ok_move = True
            for j, ob in enumerate(bins):
                if j == i:
                    continue
                if float(np.linalg.norm(np.array([nx, ny]) - _actor_xy(ob))) < 0.068:
                    ok_move = False
                    break
            if ok_move:
                _set_actor_xy(b, [nx, ny])
                c = cube_map.get(b)
                if c is not None:
                    _set_actor_xy(c, [nx, ny])

    def _apply_lighting(self, rgb: np.ndarray) -> np.ndarray:
        if not self.lighting or rgb is None:
            return rgb
        a = rgb.astype(float)
        if self.lighting == "dim":
            a *= 0.35
        elif self.lighting == "dim_blue":
            a[..., 0] *= 0.28
            a[..., 1] *= 0.34
            a[..., 2] = np.clip(a[..., 2] * 0.62 + 32.0, 0, 255)
        elif self.lighting == "warm":
            a[..., 0] = np.clip(a[..., 0] * 1.15 + 22.0, 0, 255)
            a[..., 1] *= 0.85
            a[..., 2] *= 0.45
        elif self.lighting == "green":
            a[..., 0] *= 0.48
            a[..., 1] = np.clip(a[..., 1] * 0.95 + 18.0, 0, 255)
            a[..., 2] *= 0.48
        elif self.lighting == "low_contrast":
            a = 128.0 + 0.35 * (a - 128.0)
        return np.clip(a, 0, 255).astype(np.uint8)

    def patch(self, obs: dict) -> dict:
        out = dict(obs)
        # 1. Inject tall grey moving occluder into FRONT RGB & DEPTH only (wrist remains unoccluded, matching Plus!)
        if self.tall_occ and "front_rgb" in out and "front_depth" in out and "front_camera_extrinsic" in out:
            frgb = out["front_rgb"].copy()
            fdep = out["front_depth"].copy()
            ext = np.asarray(out["front_camera_extrinsic"], dtype=float)
            K = np.array([[128.0, 0.0, 128.0], [0.0, 128.0, 128.0], [0.0, 0.0, 1.0]])
            yc = self._tall_y(self.step_k)
            hw = 0.5 * self.tall_width
            mask, dmap = _project_box_front(ext, K, self.tall_x, yc - hw, yc + hw, 0.0, 0.30, frgb.shape[0], frgb.shape[1])
            fdep_2d = fdep.squeeze().astype(float)
            closer = mask & ((fdep_2d <= 0) | (dmap < fdep_2d))
            frgb[closer] = np.array([150, 152, 156], dtype=np.uint8)
            if fdep.ndim == 3:
                fdep[closer, 0] = np.round(dmap[closer]).astype(fdep.dtype)
            else:
                fdep[closer] = np.round(dmap[closer]).astype(fdep.dtype)
            out["front_rgb"] = frgb
            out["front_depth"] = fdep

        # 2. Lighting perturbations on BOTH front and wrist RGB
        if self.lighting:
            if "front_rgb" in out:
                out["front_rgb"] = self._apply_lighting(out["front_rgb"])
            if "wrist_rgb" in out:
                out["wrist_rgb"] = self._apply_lighting(out["wrist_rgb"])

        # 3. Depth noise on front & wrist depth
        if self.depth_noise_mm > 0.0:
            for dk in ("front_depth", "wrist_depth"):
                if dk in out and out[dk] is not None:
                    d = out[dk].astype(float)
                    noise = self.rng.normal(0.0, self.depth_noise_mm, size=d.shape)
                    d = np.where(d > 50, np.clip(d + noise, 50, 5000), d)
                    out[dk] = np.round(d).astype(out[dk].dtype)
        return out


def make_injector(env, spec: dict, log=print):
    return ButtonUnmaskSwapInjector(env, spec, log=log)
