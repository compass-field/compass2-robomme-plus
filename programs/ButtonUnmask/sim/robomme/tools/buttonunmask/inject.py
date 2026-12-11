"""Original-RoboMME scene-change and perception injector for ButtonUnmask stress suites (M5).

Reproduces RoboMME-Plus patterns (and harder variants) on free original RoboMME episodes:
  - staggered_waves: multi-wave delayed reveals (2-wave or 3-wave, matching/exceeding Plus ep0-2)
  - front_occluder: 30 cm tall occluder pillar painted into front RGB-D over target (static or sliding)
  - appearance: dim, warm_tint, blue_tint, low_contrast, grey_bins (stresses colour & triggers AnswerSheet)
  - shift_target: shifts target bin + cube by 7 cm after cover (tests TargetContainerPresent premise)
  - late_wave: uncovers a distractor bin during picking (tests NoNewRevealWave premise)
  - combined: staggered_waves + sliding front_occluder + appearance together!

May read/set ORIGINAL RoboMME simulator state (test harness only; method never reads it).
"""
from __future__ import annotations

import numpy as np
import sapien


def _xyz(actor):
    p = actor.pose.p
    if hasattr(p, "cpu"):
        p = p.cpu().numpy()
    return np.asarray(p, dtype=float).reshape(-1)[:3]


def _quat(actor):
    q = actor.pose.q
    if hasattr(q, "cpu"):
        q = q.cpu().numpy()
    return np.asarray(q, dtype=float).reshape(-1)[:4]


def _set_pose(actor, xyz, quat):
    actor.set_pose(sapien.Pose(p=[float(v) for v in xyz], q=[float(v) for v in quat]))
    try:
        actor.set_linear_velocity(np.zeros(3))
        actor.set_angular_velocity(np.zeros(3))
    except Exception:          # noqa: BLE001
        pass


class ButtonUnmaskInjector:
    def __init__(self, env, spec: dict, log=print):
        self.env = env
        self.u = env.unwrapped
        self.spec = dict(spec or {})
        self.log = log
        self.record = {"spec": self.spec, "events": []}

        # Cache original bin & cube poses at reset (ButtonUnmask already moved bins to (10,10,10) in reset;
        # read real origins from _lift_drop_cache, falling back to cube_origins / current pose!)
        self.bins = list(getattr(self.u, "spawned_bins", []))
        cache = getattr(self.u, "_lift_drop_cache", {}) or {}
        self.bin_origins, self.bin_quats = [], []
        for b in self.bins:
            entry = next((v for (oid, _, _), v in cache.items() if oid == id(b)), None)
            if entry is not None:
                self.bin_origins.append(np.asarray(entry["origin"], dtype=float).copy())
                self.bin_quats.append(np.asarray(entry["quat"], dtype=float).copy())
            else:
                self.bin_origins.append(_xyz(b).copy())
                self.bin_quats.append(_quat(b).copy())
        self.cubes = [getattr(self.u, f"target_cube_{i}") for i in range(3) if hasattr(self.u, f"target_cube_{i}")]
        self.cube_origins = [_xyz(c).copy() for c in self.cubes]
        self.cube_quats = [_quat(c).copy() for c in self.cubes]
        if self.spec.get("staggered_waves"):
            # Suppress native 0..32 lift_and_drop by setting drop_step beyond episode; our before_step drives waves
            for v in cache.values():
                v["away_pos"] = np.array([10.0, 10.0, -2.0], dtype=np.float32)
                v["drop_step"] = 999999

        # Wave assignment for staggered_waves: put target bin_0 in Wave 2 (or Wave 3!) so we test late waves
        self.waves_mode = self.spec.get("staggered_waves")  # None | "2wave" | "3wave"
        self.wave_schedule = {}  # bin_idx -> (cube_show, bin_cover)
        if self.waves_mode:
            if self.waves_mode == "3wave":
                # Wave 1 (12..44), Wave 2 (56..88), Wave 3 (100..132) with target bin_0 in Wave 3!
                for i in range(len(self.bins)):
                    if i == 0:
                        self.wave_schedule[i] = (100, 132)
                    elif i % 2 == 1:
                        self.wave_schedule[i] = (12, 44)
                    else:
                        self.wave_schedule[i] = (56, 88)
            else:
                # 2wave: Wave 1 (12..44), Wave 2 (56..88) with target bin_0 in Wave 2
                for i in range(len(self.bins)):
                    self.wave_schedule[i] = (56, 88) if (i == 0 or i % 2 == 1) else (12, 44)
            self.record["wave_schedule"] = {str(k): list(v) for k, v in self.wave_schedule.items()}

        self.shifted = False
        self.late_waved = False
        self.cur_step = 0

        # Front occluder pillar target (world xy of target bin_0)
        self.occ_mode = self.spec.get("front_occluder")  # None | "static" | "sliding"
        self.occ_base_xy = self.bin_origins[0][:2].copy() if self.bin_origins else np.array([0.0, 0.0])

        # Appearance transform
        self.appearance = self.spec.get("appearance")  # None | "dim" | "warm_tint" | "blue_tint" | "low_contrast"

    def before_step(self, k: int):
        self.cur_step = int(k)
        away = np.array([10.0, 10.0, -2.0])

        # 1. Staggered waves (override native 0..32 lift_and_drop for multi-wave timing)
        if self.waves_mode:
            # Keep native _lift_drop_cache disabled (ButtonUnmask.step recreates cache if missing at k<=64)
            cache = getattr(self.u, "_lift_drop_cache", {}) or {}
            for v in cache.values():
                v["away_pos"] = np.array([10.0, 10.0, -2.0], dtype=np.float32)
                v["drop_step"] = 999999
            for i, b in enumerate(self.bins):
                show_t, cover_t = self.wave_schedule[i]
                if k < cover_t:
                    _set_pose(b, away, self.bin_quats[i])
                elif k == cover_t:
                    _set_pose(b, self.bin_origins[i], self.bin_quats[i])
                    self.record["events"].append({"step": k, "event": f"cover_bin_{i}"})
                elif k <= 66 and k > cover_t:
                    # Keep covered bin on table if native lift_and_drop tried to touch it
                    if _xyz(b)[2] < -0.5 or _xyz(b)[0] > 2.0:
                        _set_pose(b, self.bin_origins[i], self.bin_quats[i])
                if i < len(self.cubes):
                    if k < show_t:
                        _set_pose(self.cubes[i], away, self.cube_quats[i])
                    elif k == show_t:
                        _set_pose(self.cubes[i], self.cube_origins[i], self.cube_quats[i])
                        self.record["events"].append({"step": k, "event": f"show_cube_{i}"})

        # 2. Shift target bin_0 (and its cube) slightly after cover so evaluator stays consistent
        shift_step = self.spec.get("shift_target_step")
        if shift_step is not None and not self.shifted and k == int(shift_step) and self.bins:
            dxy = np.asarray(self.spec.get("shift_dxy", [0.06, 0.05]), dtype=float)
            # Find a collision-free shift direction among 4 candidates
            orig = self.bin_origins[0].copy()
            others = [self.bin_origins[j][:2] for j in range(1, len(self.bins))]
            btn = _xyz(self.u.button_left)[:2] if hasattr(self.u, "button_left") else np.array([-0.2, 0.0])
            others.append(btn)
            chosen = None
            for sx, sy in ((dxy[0], dxy[1]), (-dxy[0], dxy[1]), (dxy[0], -dxy[1]), (-dxy[0], -dxy[1]), (0.0, 0.07), (0.0, -0.07), (0.07, 0.0), (-0.07, 0.0)):
                cand = orig[:2] + np.array([sx, sy])
                if -0.24 <= cand[0] <= 0.20 and -0.32 <= cand[1] <= 0.32:
                    if all(np.linalg.norm(cand - o) > 0.065 for o in others):
                        chosen = cand
                        break
            if chosen is not None:
                new_p = np.array([chosen[0], chosen[1], orig[2]])
                _set_pose(self.bins[0], new_p, self.bin_quats[0])
                if self.cubes:
                    cp = np.array([chosen[0], chosen[1], self.cube_origins[0][2]])
                    _set_pose(self.cubes[0], cp, self.cube_quats[0])
                self.bin_origins[0] = new_p
                self.shifted = True
                self.record["events"].append({"step": k, "event": "shift_target", "new_xy": chosen.round(4).tolist()})

        # 3. Late wave during picking (temporarily uncover a non-target bin for 16 steps)
        late_step = self.spec.get("late_wave_step")
        if late_step is not None and len(self.bins) >= 3:
            lt = int(late_step)
            idx = 2  # non-target bin_2 (has cube_2)
            if lt <= k < lt + 16:
                _set_pose(self.bins[idx], away, self.bin_quats[idx])
                if not self.late_waved:
                    self.late_waved = True
                    self.record["events"].append({"step": k, "event": f"late_wave_start_bin_{idx}"})
            elif k == lt + 16:
                _set_pose(self.bins[idx], self.bin_origins[idx], self.bin_quats[idx])
                self.record["events"].append({"step": k, "event": f"late_wave_cover_bin_{idx}"})

    def _paint_front_occluder(self, obs: dict):
        """Paint a 30 cm tall grey pillar in front_rgb & front_depth blocking target bin_0 from the front camera."""
        rgb = obs.get("front_rgb")
        dep = obs.get("front_depth")
        ext = obs.get("front_camera_extrinsic")
        if rgb is None or dep is None or ext is None:
            return
        rgb = np.asarray(rgb).copy()
        dep = np.asarray(dep).copy()
        E = np.asarray(ext, dtype=float)
        if E.shape == (4, 4):
            E = E[:3, :4]
        # Place pillar at x = 0.20, y aligned with ray from camera (0.3, 0, 0.4) to target bin_0!
        # Camera is at (0.3, 0, 0.4); ray to (tx, ty, 0.03) passes x=0.20 at y_occ = ty * (0.3 - 0.20) / (0.3 - tx)
        tx, ty = float(self.occ_base_xy[0]), float(self.occ_base_xy[1])
        denom = max(0.08, 0.30 - tx)
        y_occ = ty * (0.30 - 0.20) / denom
        if self.occ_mode == "sliding" and self.cur_step >= 80:
            frac = min(1.0, (self.cur_step - 80) / 25.0)
            y_occ += 0.05 * frac
        # Ray-intersect a 3D vertical box [0.17..0.23] x [y_occ-0.035..y_occ+0.035] x [0.0..0.30] in front cam
        R, t_vec = E[:, :3], E[:, 3]
        cam_pos = -R.T @ t_vec  # world camera origin
        H, W = rgb.shape[:2]
        us, vs = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float))
        d_cam = np.stack([(us - W * 0.5) / (W * 0.5), (vs - H * 0.5) / (H * 0.5), np.ones_like(us)], axis=-1)
        d_w = np.einsum("ij,hwj->hwi", R.T, d_cam)
        # Intersect with front face x = 0.22 (facing camera at x = 0.30)
        denom_x = np.where(np.abs(d_w[..., 0]) < 1e-6, -1e-6, d_w[..., 0])
        s_t = (0.22 - cam_pos[0]) / denom_x
        hit = cam_pos[None, None, :] + s_t[..., None] * d_w
        in_box = (s_t > 0.05) & (np.abs(hit[..., 1] - y_occ) <= 0.042) & (hit[..., 2] >= 0.0) & (hit[..., 2] <= 0.30)
        if not np.any(in_box):
            return
        # Camera-frame z of hit points is s_t (since d_cam[..., 2] == 1!)
        z_mm = np.round(s_t * 1000.0).astype(dep.dtype)
        if dep.ndim == 3:
            cur_d = dep[..., 0]
            mask = in_box & ((cur_d == 0) | (z_mm < cur_d))
            dep[..., 0] = np.where(mask, z_mm, cur_d)
        else:
            cur_d = dep
            mask = in_box & ((cur_d == 0) | (z_mm < cur_d))
            dep = np.where(mask, z_mm, cur_d)
        rgb[mask] = np.array([150, 155, 160], dtype=np.uint8)
        obs["front_rgb"] = rgb
        obs["front_depth"] = dep

    def _apply_appearance(self, obs: dict):
        if not self.appearance:
            return
        for key in ("front_rgb", "wrist_rgb"):
            if key not in obs or obs[key] is None:
                continue
            im = np.asarray(obs[key], dtype=float)
            if self.appearance == "dim":
                im = im * 0.28
            elif self.appearance == "warm_tint":
                im = im * np.array([1.25, 0.88, 0.42])
            elif self.appearance == "blue_tint":
                im = im * np.array([0.45, 0.78, 1.35])
            elif self.appearance == "very_dim":
                im = im * 0.14
            elif self.appearance == "heavy_warm":
                im = im * np.array([1.35, 0.55, 0.18])
            elif self.appearance == "low_contrast":
                im = im * 0.25 + 100.0
            obs[key] = np.clip(im, 0, 255).astype(np.uint8)

    def patch(self, obs: dict):
        if self.occ_mode:
            self._paint_front_occluder(obs)
        if self.appearance:
            self._apply_appearance(obs)
        return obs


def make(env, spec, log=print):
    return ButtonUnmaskInjector(env, spec, log=log)
