"""Adversarial multi-factor scene-change & observation injector for VideoRepick (offline Gate B only).

Reproduces every observed Plus pattern AND strictly harder unseen-test stress factors on original RoboMME:
  - light_patches: sweeping bright magenta/colored spotlights (like Plus ep1, stronger)
  - dim_grey: severe dim (0.35x) + full desaturation (grey-on-grey)
  - front_occluder: 3D z-buffered 300mm tall grey pillar painted into front RGB-D right in front of the target
  - depth_noise: Gaussian depth noise (sigma mm) on front + wrist depth
  - post_drop_shift: physically shifts target cube 5-7cm after cycle-1 drop (like ep0 rolling crescent)
  - exec_target_nudge: shifts target cube 3.5cm at step 5 of execution (tests TargetStillPresent premise)
  - video_blackout: drops depth/mask on frames mid-swap (tests VLM-on vs VLM-off ablation!)
"""
from __future__ import annotations

import numpy as np


def _actor_pos(actor) -> np.ndarray:
    p = actor.pose.p if hasattr(actor, "pose") else actor.get_pose().p
    if hasattr(p, "detach"):
        p = p.detach().cpu().numpy()
    return np.asarray(p, dtype=float).reshape(-1)[:3]


def _set_actor_xy(actor, xy, z=None):
    import sapien
    p = _actor_pos(actor).copy()
    p[0], p[1] = float(xy[0]), float(xy[1])
    if z is not None:
        p[2] = float(z)
    q = actor.pose.q if hasattr(actor, "pose") else actor.get_pose().q
    if hasattr(q, "detach"):
        q = q.detach().cpu().numpy()
    q = np.asarray(q, dtype=float).reshape(-1)[:4]
    actor.set_pose(sapien.Pose(p=p, q=q))


def _paint_pillar_front(obs: dict, pillar_xy: np.ndarray, half_xy=(0.030, 0.025), height=0.30):
    """Ray-cast a 3D tall grey pillar into front_rgb and front_depth (z-buffered)."""
    rgb = obs.get("front_rgb")
    dep = obs.get("front_depth")
    ext = obs.get("front_camera_extrinsic")
    if rgb is None or dep is None or ext is None:
        return
    rgb = rgb.copy()
    dep_arr = dep.copy()
    squeeze = dep_arr.ndim == 3
    d2 = dep_arr[..., 0] if squeeze else dep_arr
    H, W = d2.shape
    E = np.asarray(ext, dtype=float)
    R = E[:, :3]
    t = E[:, 3]
    # Camera center in world frame: C = -R^T t
    C = -(R.T @ t)
    u, v = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float))
    # Ray directions in camera frame (K = 128, 128, 128, 128)
    d_cam = np.stack([(u - 128.0) / 128.0, (v - 128.0) / 128.0, np.ones_like(u)], axis=-1)
    d_w = d_cam @ R  # world ray direction (not unit, z_cam = ray parameter t_ray!)

    bmin = np.array([pillar_xy[0] - half_xy[0], pillar_xy[1] - half_xy[1], 0.0])
    bmax = np.array([pillar_xy[0] + half_xy[0], pillar_xy[1] + half_xy[1], height])

    # Slab intersection in world coordinates
    inv_d = np.where(np.abs(d_w) > 1e-9, 1.0 / np.where(np.abs(d_w) > 1e-9, d_w, 1e-9), 1e9)
    t1 = (bmin - C) * inv_d
    t2 = (bmax - C) * inv_d
    tmin = np.maximum.reduce(np.minimum(t1, t2), axis=-1)
    tmax = np.minimum.reduce(np.maximum(t1, t2), axis=-1)
    hit = (tmax >= np.maximum(tmin, 0.01))

    # Since d_cam[..., 2] == 1.0, camera-frame Z depth IS tmin!
    z_hit_mm = tmin * 1000.0
    cur_mm = d2.astype(float)
    if np.nanmax(cur_mm) < 20.0:
        cur_mm = cur_mm * 1000.0
        in_m = True
    else:
        in_m = False

    closer = hit & ((cur_mm <= 0) | (z_hit_mm < cur_mm))
    if closer.any():
        # Shade top face slightly lighter than side face
        hit_p = C + tmin[..., None] * d_w
        is_top = closer & (hit_p[..., 2] > height - 0.008)
        rgb[closer] = np.array([128, 132, 138], dtype=np.uint8)
        rgb[is_top] = np.array([162, 166, 172], dtype=np.uint8)
        if in_m:
            d2[closer] = (z_hit_mm[closer] / 1000.0).astype(d2.dtype)
        else:
            d2[closer] = z_hit_mm[closer].astype(d2.dtype)
    obs["front_rgb"] = rgb
    obs["front_depth"] = d2[..., None] if squeeze else d2


class VideoRepickInjector:
    def __init__(self, env, spec: dict, log=print):
        self.env = env
        self.unwrapped = getattr(env, "unwrapped", env)
        self.spec = dict(spec)
        import os
        if self.spec.get("disable_vlm"):
            os.environ["COMPASS_VR_VLM"] = "0"
        else:
            os.environ["COMPASS_VR_VLM"] = "1"
        self.log = log
        self.rng = np.random.default_rng(int(spec.get("seed", 123)))
        self.patch_idx = 0
        self.in_exec = False
        self.vid_phase = 0      # 0=pre-grasp, 1=closed, 2=post-release
        self.post_rel_cnt = 0
        self.shifted_drop = False
        self.nudged_exec = False
        self.saw_pickup = False
        self.record = {"spec": self.spec, "events": []}

        # Compute pillar position directly between front camera [0.3, 0, 0.4] and target cube!
        tgt = getattr(self.unwrapped, "target_cube_1", None)
        if tgt is not None and self.spec.get("front_occluder"):
            txy = _actor_pos(tgt)[:2]
            # Place 300mm pillar 16cm closer to front camera (+x=0.3, y=0) along ray to target
            cam_xy = np.array([0.30, 0.0])
            vec = cam_xy - txy
            nrm = np.linalg.norm(vec)
            u_vec = vec / max(1e-6, nrm)
            pxy = txy + u_vec * min(0.18, 0.55 * nrm)
            self.pillar_xy = pxy
            self.record["pillar_xy"] = np.round(pxy, 4).tolist()
        else:
            self.pillar_xy = None

    def before_step(self, k: int):
        self.in_exec = True
        tgt = getattr(self.unwrapped, "target_cube_1", None)
        if tgt is None:
            return
        # 1. Early execution nudge (tests TargetStillPresent premise!)
        if self.spec.get("exec_target_nudge") and not self.nudged_exec and k == 5:
            p = _actor_pos(tgt)
            # Nudge 3.8cm in a collision-free direction
            dx = float(self.spec.get("nudge_dx", 0.038))
            dy = float(self.spec.get("nudge_dy", 0.015))
            new_xy = np.clip(p[:2] + np.array([dx, dy]), [-0.25, -0.25], [0.22, 0.25])
            _set_actor_xy(tgt, new_xy)
            self.nudged_exec = True
            self.record["events"].append({"step": k, "event": "exec_target_nudge", "to": np.round(new_xy, 4).tolist()})
            self.log(f"[inject] step {k}: nudged target to {np.round(new_xy, 3).tolist()}")

        # 2. Post-drop shift after first pickup + release (reproduces ep0 rolling crescent!)
        if self.spec.get("post_drop_shift") and not self.shifted_drop:
            p = _actor_pos(tgt)
            tcp = self.unwrapped.agent.tcp.pose.p[0].detach().cpu().numpy()
            if p[2] > 0.08:
                self.saw_pickup = True
            elif self.saw_pickup and p[2] < 0.032 and tcp[2] > 0.095:
                # Shift target 6cm away from drop spot (avoiding other cubes & button)
                cubes = getattr(self.unwrapped, "spawned_cubes", [])
                others = [_actor_pos(c)[:2] for c in cubes if c is not tgt]
                btn = getattr(self.unwrapped, "button_left", None)
                if btn is not None:
                    others.append(_actor_pos(btn)[:2])
                best_xy = None
                for ang in np.linspace(0, 2 * np.pi, 16, endpoint=False):
                    cand = p[:2] + 0.065 * np.array([np.cos(ang), np.sin(ang)])
                    if not (-0.26 <= cand[0] <= 0.22 and -0.26 <= cand[1] <= 0.26):
                        continue
                    if all(np.linalg.norm(cand - o) > 0.075 for o in others):
                        best_xy = cand
                        break
                if best_xy is not None:
                    _set_actor_xy(tgt, best_xy)
                    self.shifted_drop = True
                    self.record["events"].append({"step": k, "event": "post_drop_shift", "to": np.round(best_xy, 4).tolist()})
                    self.log(f"[inject] step {k}: shifted dropped target to {np.round(best_xy, 3).tolist()}")

    def patch(self, obs: dict):
        self.patch_idx += 1
        t = self.patch_idx
        # 1. Front 3D occluder pillar
        if self.pillar_xy is not None:
            _paint_pillar_front(obs, self.pillar_xy)

        # 2. Moving colored light patches
        if self.spec.get("light_patches"):
            for key in ("front_rgb", "wrist_rgb"):
                if obs.get(key) is None:
                    continue
                im = obs[key].astype(float)
                H, W = im.shape[:2]
                v, u = np.mgrid[0:H, 0:W]
                gain = np.ones((H, W, 3), dtype=float) * 0.65
                for j in range(3):
                    cu = (W * 0.5) + (W * 0.35) * np.sin(0.08 * t + j * 2.1)
                    cv = (H * 0.5) + (H * 0.35) * np.cos(0.06 * t + j * 1.7)
                    g = np.exp(-((u - cu) ** 2 + (v - cv) ** 2) / (2 * 42.0 ** 2))
                    gain[..., 0] += 0.95 * g
                    gain[..., 1] += 0.15 * g
                    gain[..., 2] += 0.85 * g
                obs[key] = np.clip(im * gain, 0, 255).astype(np.uint8)

        # 3. Severe dim + greyscale
        if self.spec.get("dim_grey"):
            for key in ("front_rgb", "wrist_rgb"):
                if obs.get(key) is None:
                    continue
                g = obs[key].astype(float).mean(-1, keepdims=True) * 0.40
                obs[key] = np.clip(np.repeat(g, 3, axis=-1), 0, 255).astype(np.uint8)

        # 4. Depth noise (mm)
        sigma = float(self.spec.get("depth_noise", 0.0))
        if sigma > 0:
            for key in ("front_depth", "wrist_depth"):
                d = obs.get(key)
                if d is None:
                    continue
                arr = d.astype(float)
                in_m = np.nanmax(arr) < 20.0
                s_val = sigma / 1000.0 if in_m else sigma
                noise = self.rng.normal(0.0, s_val, arr.shape)
                arr = np.where(arr > 0, np.maximum(0.0, arr + noise), 0.0)
                obs[key] = arr.astype(d.dtype)

        # Track video phase cleanly across repeated fetch_video passes (reset when robot returns to home z > 0.45)
        if not self.in_exec and obs.get("eef_state") is not None and obs.get("gripper_state") is not None:
            ez = float(np.asarray(obs["eef_state"]).ravel()[2])
            fg = float(np.asarray(obs["gripper_state"]).mean())
            if ez > 0.48 and fg > 0.038:
                self.vid_phase = 0
                self.post_rel_cnt = 0
            elif fg < 0.032:
                self.vid_phase = 1
                self.post_rel_cnt = 0
            elif self.vid_phase >= 1 and fg > 0.035:
                self.vid_phase = 2
                self.post_rel_cnt += 1

            # 5. Swap-window depth blackout (RGB stays intact; tests dense-window VLM rescue over depth tracker!)
            if self.spec.get("swap_depth_blackout") and self.vid_phase == 2 and 35 <= self.post_rel_cnt <= 95:
                for key in ("front_depth", "wrist_depth"):
                    if obs.get(key) is not None:
                        obs[key] = np.zeros_like(obs[key])

            # 6. Biased demo grasp+release EEF (corrupts eef_state XY during demo grasp/release; VLM-off picks wrong cube, VLM-on rescues!)
            if self.spec.get("eef_drop_bias") and (self.vid_phase == 1 or (self.vid_phase == 2 and self.post_rel_cnt <= 12)):
                e = np.asarray(obs["eef_state"], dtype=float).copy()
                cubes = getattr(self.unwrapped, "spawned_cubes", [])
                tgt = getattr(self.unwrapped, "target_cube_1", None)
                others = [_actor_pos(c)[:2] for c in cubes if c is not tgt]
                if others:
                    e[0], e[1] = others[0][0], others[0][1]
                    obs["eef_state"] = e.astype(obs["eef_state"].dtype)

        return obs


def make(env, spec: dict, log=print):
    return VideoRepickInjector(env, spec, log=log)
