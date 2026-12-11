"""Synthetic scene-change / appearance / geometry injector for PatternLock on original RoboMME (offline tests only).

Reproduces RoboMME-Plus stress patterns on free original RoboMME episodes while keeping the original evaluator
consistent with injected geometry:
  - appearance: "dim", "bright", "greyscale", "tint_red", "tint_blue", "steel_noise"
  - depth_noise_mm: float Gaussian depth noise sigma (mm) on front and wrist depth
  - distractors: int count of synthetic table-height disk blobs painted into front depth around the grid
  - occlude_dots: int count of non-target grid dots masked by an occluder patch in front RGB-D
  - video_vis_drop: bool -> suppresses redness in conditioning video to force vis != kin disagreement
  - wrist_blind: bool -> blanks wrist_depth to simulate stick bent outside wrist FOV (tests front-depth fallback)
  - grid_shift_step: int step k when all buttons_grid actors translate/rotate/scale mid-episode
    (shift_xy=[dx, dy], scale=s, rot_deg=deg) -> tests GridStationaryPremise + live lattice re-fit
  - start_home: bool -> resets robot joints to home pose at step 0 (tests home->above->descend startup)
"""
from __future__ import annotations

import numpy as np
import sapien
import torch

from tasks import plus_geo as pg


class PatternLockInjector:
    def __init__(self, env, spec: dict, log=print):
        self.env = env
        self.u = env.unwrapped
        self.spec = dict(spec or {})
        self.log = log
        self.rng = np.random.default_rng(int(self.spec.get("seed", 42)))
        self.step_k = -1
        self.shifted = False
        self.started_home = False
        self.record = {"spec": self.spec, "events": [], "n_patched": 0}

        self.occlude_pts = []
        n_occ = int(self.spec.get("occlude_dots", 0))
        if n_occ > 0 and hasattr(self.u, "buttons_grid"):
            sel_ids = {id(b) for b in getattr(self.u, "selected_buttons", [])}
            non_t = [b for b in self.u.buttons_grid if id(b) not in sel_ids]
            for b in non_t[:n_occ]:
                p = b.pose.p[0].detach().cpu().numpy() if hasattr(b.pose.p, "detach") else np.asarray(b.pose.p).ravel()
                self.occlude_pts.append(p[:3].copy())

        self.distractor_pts = []
        n_dist = int(self.spec.get("distractors", 0))
        if n_dist > 0:
            base_spots = [
                [-0.36, -0.30, 0.015], [-0.36, 0.30, 0.015], [0.18, -0.28, 0.015],
                [0.18, 0.28, 0.015], [0.22, 0.0, 0.015], [-0.38, 0.0, 0.015],
            ]
            self.distractor_pts = [np.array(base_spots[i % len(base_spots)], dtype=float) for i in range(n_dist)]

    def before_step(self, k: int):
        self.step_k = int(k)
        if k == 0 and self.spec.get("start_home") and not self.started_home:
            self.started_home = True
            home_q = np.array([0.0, 0.0, 0.0, -np.pi / 2, 0.0, np.pi / 2, np.pi / 4], dtype=np.float32)
            with torch.no_grad():
                q_t = torch.tensor(home_q, device=self.u.device).unsqueeze(0)
                self.u.agent.robot.set_qpos(q_t)
                self.u.agent.robot.set_qvel(torch.zeros_like(q_t))
            self.record["events"].append({"step": k, "event": "start_home"})
            self.log(f"  inject: moved robot to home at step {k}")

        shift_at = self.spec.get("grid_shift_step")
        if shift_at is not None and k == int(shift_at) and not self.shifted and hasattr(self.u, "buttons_grid"):
            self.shifted = True
            dxy = np.asarray(self.spec.get("shift_xy", [0.03, -0.04]), dtype=float)
            scale = float(self.spec.get("scale", 1.0))
            rot = np.deg2rad(float(self.spec.get("rot_deg", 0.0)))
            c_r, s_r = np.cos(rot), np.sin(rot)
            R2 = np.array([[c_r, -s_r], [s_r, c_r]])
            pts = []
            for b in self.u.buttons_grid:
                p = b.pose.p[0].detach().cpu().numpy() if hasattr(b.pose.p, "detach") else np.asarray(b.pose.p).ravel()
                pts.append(p[:3].copy())
            pts = np.asarray(pts)
            ctr = pts[:, :2].mean(axis=0)
            with torch.no_grad():
                for b, p in zip(self.u.buttons_grid, pts):
                    new_xy = ctr + dxy + scale * (R2 @ (p[:2] - ctr))
                    q_old = b.pose.q[0].detach().cpu().numpy() if hasattr(b.pose.q, "detach") else np.asarray(b.pose.q).ravel()
                    b.set_pose(sapien.Pose(p=[float(new_xy[0]), float(new_xy[1]), float(p[2])], q=q_old))
            self.record["events"].append({
                "step": k, "event": "grid_shift", "shift_xy": dxy.tolist(),
                "scale": scale, "rot_deg": float(self.spec.get("rot_deg", 0.0)),
            })
            self.log(f"  inject: shifted grid at step {k} dxy={dxy.tolist()} scale={scale} rot={self.spec.get('rot_deg', 0.0)}deg")

    def _apply_appearance(self, rgb: np.ndarray, mode: str) -> np.ndarray:
        im = rgb.astype(np.float32)
        if mode == "dim":
            im = im * 0.35
        elif mode == "bright":
            im = im * 1.45 + 35.0
        elif mode == "greyscale":
            g = 0.299 * im[..., 0] + 0.587 * im[..., 1] + 0.114 * im[..., 2]
            im = np.stack([g, g, g], axis=-1)
        elif mode == "tint_red":
            im[..., 0] = im[..., 0] * 1.25 + 35.0
            im[..., 1] = im[..., 1] * 0.65
            im[..., 2] = im[..., 2] * 0.65
        elif mode == "tint_blue":
            im[..., 0] = im[..., 0] * 0.55
            im[..., 1] = im[..., 1] * 0.85
            im[..., 2] = im[..., 2] * 1.35 + 25.0
        elif mode == "steel_noise":
            g = 0.3 * im[..., 0] + 0.5 * im[..., 1] + 0.2 * im[..., 2]
            red_mask = (im[..., 0] - np.maximum(im[..., 1], im[..., 2])) > 50
            steel = np.stack([g, g, g], axis=-1) + self.rng.normal(0, 6, size=im.shape)
            im = np.where(red_mask[..., None], im, steel)
        return np.clip(im, 0, 255).astype(np.uint8)

    def patch(self, o: dict) -> dict:
        self.record["n_patched"] += 1
        out = dict(o)
        app = self.spec.get("appearance")
        if app:
            if "front_rgb" in out and out["front_rgb"] is not None:
                out["front_rgb"] = self._apply_appearance(out["front_rgb"], app)
            if "wrist_rgb" in out and out["wrist_rgb"] is not None:
                out["wrist_rgb"] = self._apply_appearance(out["wrist_rgb"], app)

        if self.spec.get("video_vis_drop") and self.step_k < 0 and "front_rgb" in out:
            rgb = out["front_rgb"].copy().astype(np.float32)
            red_m = (rgb[..., 0] - np.maximum(rgb[..., 1], rgb[..., 2])) > 40
            if np.any(red_m):
                g = np.mean(rgb[red_m], axis=-1, keepdims=True)
                rgb[red_m] = 0.85 * g + 0.15 * rgb[red_m]
            out["front_rgb"] = np.clip(rgb, 0, 255).astype(np.uint8)

        sig = float(self.spec.get("depth_noise_mm", 0.0))
        if sig > 0:
            for dk in ("front_depth", "wrist_depth"):
                if dk in out and out[dk] is not None:
                    d = out[dk].astype(np.float32).copy()
                    valid = d > 10
                    d[valid] += self.rng.normal(0.0, sig, size=int(valid.sum()))
                    out[dk] = np.clip(d, 0, 30000).astype(out[dk].dtype)

        if self.spec.get("wrist_blind") and "wrist_depth" in out and out["wrist_depth"] is not None:
            out["wrist_depth"] = np.zeros_like(out["wrist_depth"])

        if (self.occlude_pts or self.distractor_pts) and "front_depth" in out and "front_camera_extrinsic" in out:
            fd = out["front_depth"].copy()
            frgb = out["front_rgb"].copy()
            E = np.asarray(out["front_camera_extrinsic"], dtype=float)
            H, W = frgb.shape[:2]
            for pt in self.occlude_pts:
                uv = pg.project(pt[None], E)[0]
                u, v = int(round(uv[0])), int(round(uv[1]))
                frgb[max(0, v - 8):min(H, v + 9), max(0, u - 8):min(W, u + 9)] = [40, 40, 45]
                fd[max(0, v - 8):min(H, v + 9), max(0, u - 8):min(W, u + 9)] = 200
            for pt in self.distractor_pts:
                cam = E[:, :3] @ pt + E[:, 3]
                uv = pg.project(pt[None], E)[0]
                u, v = int(round(uv[0])), int(round(uv[1]))
                if 4 <= u < W - 4 and 4 <= v < H - 4 and cam[2] > 0.1:
                    d_mm = int(round(cam[2] * 1000.0))
                    fd[v - 3:v + 4, u - 3:u + 4] = d_mm
            out["front_depth"] = fd
            out["front_rgb"] = frgb

        return out


def make(env, spec: dict, log=print):
    return PatternLockInjector(env, spec, log=log)
