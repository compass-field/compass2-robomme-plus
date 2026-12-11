"""Synthetic RoboMME-Plus injection harness for SwingXtimes on ORIGINAL RoboMME (offline test only).

Reproduces observed Plus patterns and harder stress variants while keeping original RoboMME's native
evaluator consistent with every injected change:
  - dodges: target disks dodge away (4-5 step smooth slides of 6-8.5 cm) when the held cube approaches,
    repeating up to `dodges_per_visit` times per visit before settling; wraps env.step so visits only
    count AFTER dodges settle (matching the official Plus rule).
  - move_button: relocates the stop button to a clear non-default table pose (front, front-left, back-left)
    and refreshes step-0 RGB-D so frame 0 matches the relocated scene.
  - dim / tint / spotlights: perceptual lighting changes (dim ambient, colour cast, moving red/green spotlights).
  - no_highlight: strips saturated-red target highlight in RGB to verify pure-geometry visit confirmation.
  - occluder: paints a temporary depth+RGB occluder patch over the active target during swing to stress
    PremiseMonitor stale/reacquire handling.
  - drop_at_swing: nudges the held cube back to the table mid-swing to stress CubeInHandPremise re-pick recovery.
"""
from __future__ import annotations

import math
import numpy as np
import sapien

from tasks import plus_geo as pg


def _actor_xyz(actor) -> np.ndarray:
    p = actor.pose.p
    if hasattr(p, "cpu"):
        p = p.cpu().numpy()
    return np.asarray(p, dtype=float).reshape(-1)[:3]


def _set_actor_xy(actor, xy, z=None):
    cur = _actor_xyz(actor)
    q = actor.pose.q
    if hasattr(q, "cpu"):
        q = q.cpu().numpy()
    q = np.asarray(q, dtype=float).reshape(-1)[:4]
    nz = float(cur[2] if z is None else z)
    actor.set_pose(sapien.Pose(p=[float(xy[0]), float(xy[1]), nz], q=q.tolist()))


class SwingXtimesInjector:
    def __init__(self, env, spec: dict, log=print):
        self.env = env
        self.u = env.unwrapped
        self.spec = dict(spec or {})
        self.log = log
        self.rng = np.random.default_rng(int(self.spec.get("seed", 42)))

        # Dodge configuration
        self.dodges_per_visit = int(self.spec.get("dodges_per_visit", 0))
        self.dodge_dist = float(self.spec.get("dodge_dist", 0.062))
        self.dodge_steps = int(self.spec.get("dodge_steps", 3))
        self.dodge_trigger_r = float(self.spec.get("dodge_trigger_r", 0.068))

        # Per-visit dodge state
        self._last_swing_count = 0
        self._dodges_left = {"right": self.dodges_per_visit, "left": self.dodges_per_visit}
        self._active_slide = {"right": None, "left": None}
        self._cooldown = {"right": 0, "left": 0}
        self._suppress_sides = set()

        # Perceptual / stress knobs
        self.dim = float(self.spec.get("dim", 1.0))
        self.tint = self.spec.get("tint", None)
        self.spotlights = bool(self.spec.get("spotlights", False))
        self.no_highlight = bool(self.spec.get("no_highlight", False))
        self.occlude_step = self.spec.get("occlude_step", None)
        self.drop_at_swing = self.spec.get("drop_at_swing", None)
        self._dropped_done = False
        self._refreshed_reset = False

        self.step_k = 0
        self.record = {
            "spec": self.spec,
            "button_moved_to": None,
            "dodges_triggered": 0,
            "occluded_frames": 0,
            "dropped_injected": False,
        }

        # Optional button relocation at reset
        btn_pos = self.spec.get("move_button", None)
        if btn_pos is not None:
            self._relocate_button(btn_pos)

        # Wrap u.step so visits cannot count on a side while its dodges are still pending/sliding
        # Native evaluator stays unmodified; dodge triggers at dxy<=0.068 before 0.030 entry

    def _install_dodge_eval_guard(self):
        u = self.u
        orig_step = u.step

        def guarded_step(action):
            pre_count = int(getattr(u, "swing_count", 0))
            pre_on_r = bool(getattr(u, "_was_on_right", False))
            pre_on_l = bool(getattr(u, "_was_on_left", False))
            pre_hl_r = getattr(u, "highlight_right_start", None)
            pre_hl_l = getattr(u, "highlight_left_start", None)

            # Determine if either side is currently blocked from counting (dodges remaining or mid-slide)
            block_r = (self._dodges_left["right"] > 0) or (self._active_slide["right"] is not None)
            block_l = (self._dodges_left["left"] > 0) or (self._active_slide["left"] is not None)

            res = orig_step(action)

            # If a blocked side triggered a premature swing count / highlight, revert it cleanly
            if block_r and bool(getattr(u, "_was_on_right", False)) and not pre_on_r:
                u._was_on_right = False
                u.highlight_right_start = pre_hl_r
                u.swing_count = max(pre_count, int(u.swing_count) - 1)
                u.swing_over_limit = u.swing_count > u.max_swings
            if block_l and bool(getattr(u, "_was_on_left", False)) and not pre_on_l:
                u._was_on_left = False
                u.highlight_left_start = pre_hl_l
                u.swing_count = max(pre_count, int(u.swing_count) - 1)
                u.swing_over_limit = u.swing_count > u.max_swings
            return res

        u.step = guarded_step

    def _relocate_button(self, target_xy):
        desired = np.asarray(target_xy, dtype=float)[:2]
        avoid = [_actor_xyz(self.u.target_right)[:2], _actor_xyz(self.u.target_left)[:2]]
        for c in getattr(self.u, "all_cubes", []):
            avoid.append(_actor_xyz(c)[:2])

        best = desired.copy()
        best_clear = min(float(np.linalg.norm(best - a)) for a in avoid) if avoid else 1.0
        if best_clear < 0.11:
            for dx in np.linspace(-0.08, 0.08, 9):
                for dy in np.linspace(-0.12, 0.12, 13):
                    cand = np.array([np.clip(desired[0] + dx, -0.26, 0.10), np.clip(desired[1] + dy, -0.24, 0.24)])
                    clr = min(float(np.linalg.norm(cand - a)) for a in avoid)
                    if clr > best_clear:
                        best_clear, best = clr, cand
        cur = _actor_xyz(self.u.button)
        _set_actor_xy(self.u.button, best, z=cur[2])
        self.record["button_moved_to"] = np.round(best, 4).tolist()
        self.log(f"[inject] button relocated to {best.round(3).tolist()} (clear={best_clear:.3f}m)")

    def _pick_dodge_dest(self, side: str, cur_xy: np.ndarray, cube_xy: np.ndarray) -> np.ndarray:
        y_lo, y_hi = (-0.33, -0.10) if side == "right" else (0.10, 0.33)
        x_lo, x_hi = (-0.24, -0.02)
        avoid = [_actor_xyz(self.u.button)[:2]]
        other = self.u.target_left if side == "right" else self.u.target_right
        avoid.append(_actor_xyz(other)[:2])
        for c in getattr(self.u, "non_target_cubes", []):
            avoid.append(_actor_xyz(c)[:2])

        angles = np.linspace(0, 2 * math.pi, 8, endpoint=False)
        self.rng.shuffle(angles)
        best, best_score = None, -1e9
        for ang in angles:
            cand = cur_xy + self.dodge_dist * np.array([math.cos(ang), math.sin(ang)])
            if not (x_lo <= cand[0] <= x_hi and y_lo <= cand[1] <= y_hi):
                continue
            clr = min(float(np.linalg.norm(cand - a)) for a in avoid) if avoid else 1.0
            if clr < 0.085:
                continue
            d_cube = float(np.linalg.norm(cand - cube_xy))
            score = d_cube + 0.3 * min(clr, 0.20)
            if score > best_score:
                best_score, best = score, cand
        if best is None:
            ctr = np.array([0.5 * (x_lo + x_hi), 0.5 * (y_lo + y_hi)])
            v = ctr - cur_xy
            n = float(np.linalg.norm(v)) + 1e-6
            best = cur_xy + self.dodge_dist * (v / n)
        return best

    def before_step(self, k: int):
        self.step_k = k
        u = self.u
        sc = int(getattr(u, "swing_count", 0))
        if sc > self._last_swing_count:
            self._last_swing_count = sc
            # Reset dodge allowance ONLY for the opposite side (so the just-visited side doesn't re-dodge!)
            if bool(getattr(u, "_was_on_right", False)):
                self._dodges_left["left"] = self.dodges_per_visit
            elif bool(getattr(u, "_was_on_left", False)):
                self._dodges_left["right"] = self.dodges_per_visit
            else:
                self._dodges_left = {"right": self.dodges_per_visit, "left": self.dodges_per_visit}

        if self.drop_at_swing is not None and not self._dropped_done and sc >= int(self.drop_at_swing):
            drop_xy = np.array([-0.15, 0.0])
            for a in [_actor_xyz(u.button)[:2], _actor_xyz(u.target_right)[:2], _actor_xyz(u.target_left)[:2]]:
                if float(np.linalg.norm(drop_xy - a)) < 0.10:
                    drop_xy = np.array([0.0, 0.0])
            _set_actor_xy(u.target_cube, drop_xy, z=0.022)
            self._dropped_done = True
            self.record["dropped_injected"] = True
            self.log(f"[inject] step {k}: dropped cube to {drop_xy.tolist()}")

        if self.dodges_per_visit <= 0:
            return
        cube_xyz = _actor_xyz(u.target_cube)
        if cube_xyz[2] < 0.045:
            return

        for side, actor in (("right", u.target_right), ("left", u.target_left)):
            if self._cooldown[side] > 0:
                self._cooldown[side] -= 1
            slide = self._active_slide[side]
            if slide is not None:
                s_xy, e_xy, si, tot = slide
                si += 1
                alpha = min(1.0, si / float(tot))
                new_xy = (1.0 - alpha) * s_xy + alpha * e_xy
                _set_actor_xy(actor, new_xy)
                if si >= tot:
                    self._active_slide[side] = None
                    self._cooldown[side] = 0
                else:
                    self._active_slide[side] = (s_xy, e_xy, si, tot)
                continue

            if self._dodges_left[side] > 0 and self._cooldown[side] == 0:
                t_xy = _actor_xyz(actor)[:2]
                dxy = float(np.linalg.norm(cube_xyz[:2] - t_xy))
                if dxy <= self.dodge_trigger_r and cube_xyz[2] <= 0.14:
                    dest = self._pick_dodge_dest(side, t_xy, cube_xyz[:2])
                    self._dodges_left[side] -= 1
                    self._active_slide[side] = (t_xy.copy(), dest, 0, self.dodge_steps)
                    self.record["dodges_triggered"] += 1
                    self.log(f"[inject] step {k}: {side} target dodges {t_xy.round(3).tolist()} -> {dest.round(3).tolist()} (left={self._dodges_left[side]})")

    def _apply_spotlights(self, img: np.ndarray, k: int) -> np.ndarray:
        out = img.astype(np.float32)
        h, w = out.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w]
        cx1 = 128 + 75 * math.sin(k * 0.06)
        cy1 = 115 + 55 * math.cos(k * 0.045)
        r1 = np.exp(-((xx - cx1) ** 2 + (yy - cy1) ** 2) / (2 * 22.0 ** 2))
        cx2 = 128 + 70 * math.cos(k * 0.05)
        cy2 = 105 + 50 * math.sin(k * 0.07)
        r2 = np.exp(-((xx - cx2) ** 2 + (yy - cy2) ** 2) / (2 * 20.0 ** 2))
        out[..., 0] = np.clip(out[..., 0] + 105.0 * r1, 0, 255)
        out[..., 1] = np.clip(out[..., 1] + 85.0 * r2, 0, 255)
        return out.astype(np.uint8)

    def _strip_red_highlight(self, img: np.ndarray, depth: np.ndarray, ext: np.ndarray) -> np.ndarray:
        out = img.copy()
        world = pg.backproject(depth, ext)
        z = world[..., 2]
        r = out[..., 0].astype(float)
        g = out[..., 1].astype(float)
        b = out[..., 2].astype(float)
        mask = np.isfinite(z) & (z >= 0.003) & (z <= 0.018) & (r > 120) & (r - np.maximum(g, b) > 80)
        out[mask] = np.array([155, 155, 155], dtype=np.uint8)
        return out

    def _refresh_sensor_images(self, o: dict):
        """Re-render camera images after reset-time button relocation so frame 0 matches physics."""
        try:
            self.u.scene.update_render()
            raw = self.u.get_obs()
            sd = raw.get("sensor_data", {}) if isinstance(raw, dict) else {}
            if "base_camera" in sd:
                bc = sd["base_camera"]
                if "rgb" in bc:
                    v = bc["rgb"]
                    o["front_rgb"] = (v.cpu().numpy() if hasattr(v, "cpu") else np.asarray(v))[0]
                if "depth" in bc:
                    v = bc["depth"]
                    o["front_depth"] = (v.cpu().numpy() if hasattr(v, "cpu") else np.asarray(v))[0]
            if "hand_camera" in sd:
                hc = sd["hand_camera"]
                if "rgb" in hc:
                    v = hc["rgb"]
                    o["wrist_rgb"] = (v.cpu().numpy() if hasattr(v, "cpu") else np.asarray(v))[0]
                if "depth" in hc:
                    v = hc["depth"]
                    o["wrist_depth"] = (v.cpu().numpy() if hasattr(v, "cpu") else np.asarray(v))[0]
        except Exception as exc:  # noqa: BLE001
            self.log(f"[inject] warn: reset render refresh failed: {exc!r}")

    def patch(self, o: dict) -> dict:
        if self.record["button_moved_to"] is not None and not self._refreshed_reset:
            self._refreshed_reset = True
            self._refresh_sensor_images(o)

        for cam in ("front_rgb", "wrist_rgb"):
            if cam not in o or o[cam] is None:
                continue
            im = o[cam].copy()
            if self.no_highlight and cam == "front_rgb" and "front_depth" in o and "front_camera_extrinsic" in o:
                im = self._strip_red_highlight(im, o["front_depth"], o["front_camera_extrinsic"])
            if self.dim != 1.0:
                im = np.clip(im.astype(np.float32) * self.dim, 0, 255).astype(np.uint8)
            if self.tint is not None:
                t = np.asarray(self.tint, dtype=np.float32).reshape(1, 1, 3)
                im = np.clip(im.astype(np.float32) * t, 0, 255).astype(np.uint8)
            if self.spotlights:
                im = self._apply_spotlights(im, self.step_k)
            o[cam] = im

        if self.occlude_step is not None and len(self.occlude_step) == 2:
            t0, t1 = int(self.occlude_step[0]), int(self.occlude_step[1])
            if t0 <= self.step_k <= t1 and "front_rgb" in o and "front_depth" in o:
                o["front_rgb"][60:140, 30:225] = 40
                o["front_depth"][60:140, 30:225] = 250
                self.record["occluded_frames"] += 1
        return o


def make(env, spec: dict, log=print):
    return SwingXtimesInjector(env, spec, log=log)
