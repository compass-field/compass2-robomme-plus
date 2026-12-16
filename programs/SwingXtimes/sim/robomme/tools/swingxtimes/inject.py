"""Gate B adversarial multi-factor stress injector for SwingXtimes on ORIGINAL RoboMME.

Reproduces all observed Plus patterns at demo strength AND strictly harder:
  - dodge_max / dodge_step / dodge_ticks / dodge_trig / dodge_diag: reactive multi-step target dodging
  - cont_amp / cont_freq: continuous target motion/oscillation
  - light_disco: moving colored spotlights + dimmed table on front & wrist RGB
  - dim / bright / tint_blue / tint_warm / grey_all / spot_distractor: harsh lighting & color ambiguity
  - depth_noise_mm: Gaussian sensor noise on front & wrist depth
  - move_button_xy: relocate stop button (e.g. near front camera x=+0.06)

Offline test harness only (operates on ORIGINAL RoboMME simulator state; never used on Plus).
"""
from __future__ import annotations

import math
import numpy as np
import sapien


def _actor_xy(actor) -> np.ndarray:
    p = actor.pose.p
    if hasattr(p, "cpu"):
        p = p.cpu().numpy()
    return np.asarray(p, dtype=float).reshape(-1)[:2]


def _set_actor_xy(actor, xy: np.ndarray):
    p = actor.pose.p
    q = actor.pose.q
    if hasattr(p, "cpu"):
        p = p.cpu().numpy()
    if hasattr(q, "cpu"):
        q = q.cpu().numpy()
    p = np.asarray(p, dtype=float).reshape(-1).copy()
    q = np.asarray(q, dtype=float).reshape(-1).copy()
    p[0], p[1] = float(xy[0]), float(xy[1])
    actor.set_pose(sapien.Pose(p=p, q=q))


class SwingXtimesInjector:
    def __init__(self, env, spec: dict, log=print):
        self.env = env
        self.u = env.unwrapped
        self.spec = dict(spec or {})
        self.log = log
        self.rng = np.random.default_rng(int(self.spec.get("seed", 12345)) + int(getattr(self.u, "seed", 0)))
        self.step_k = 0
        self.record = {
            "spec": self.spec,
            "dodges_triggered": {"right": 0, "left": 0},
            "dodges_per_visit": [],
            "button_moved": False,
        }

        # Relocate button at reset if requested
        if "move_button_xy" in self.spec:
            bxy = np.asarray(self.spec["move_button_xy"], dtype=float)
            try:
                _set_actor_xy(self.u.button, bxy)
                self.record["button_moved"] = True
                self.record["button_xy"] = bxy.round(3).tolist()
            except Exception as exc:
                if log:
                    log(f"inject move_button_xy failed: {exc!r}")

        # Reactive dodge state per side
        self.dodge_max = int(self.spec.get("dodge_max", 0))
        self.dodge_step = float(self.spec.get("dodge_step", 0.06))
        self.dodge_ticks = int(self.spec.get("dodge_ticks", 4))
        self.dodge_trig = float(self.spec.get("dodge_trig", 0.068))
        self.dodge_diag = bool(self.spec.get("dodge_diag", False))

        self._prev_swing_count = 0
        self._visit_dodges = {"right": 0, "left": 0}
        self._visit_budget = {
            "right": int(self.rng.integers(max(1, self.dodge_max // 2), self.dodge_max + 1)) if self.dodge_max > 0 else 0,
            "left": int(self.rng.integers(max(1, self.dodge_max // 2), self.dodge_max + 1)) if self.dodge_max > 0 else 0,
        }
        self._slide = {"right": None, "left": None}  # (p0, p1, tick_i, n_ticks)

        # Continuous motion anchors
        self.cont_amp = float(self.spec.get("cont_amp", 0.0))
        self.cont_freq = float(self.spec.get("cont_freq", 0.035))
        self._init_xy = {
            "right": _actor_xy(self.u.target_right).copy(),
            "left": _actor_xy(self.u.target_left).copy(),
        }

        # Precompute disco spotlight phases
        self.disco = bool(self.spec.get("light_disco", False))
        self._spot_cols = [
            np.array([235.0, 30.0, 30.0]),
            np.array([40.0, 220.0, 40.0]),
            np.array([220.0, 210.0, 30.0]),
            np.array([190.0, 40.0, 220.0]),
        ]

    def _pick_dodge_dest(self, side: str, cur_xy: np.ndarray, cube_xy: np.ndarray) -> np.ndarray:
        """Pick a valid dodge destination within table/side bounds and away from cubes & button."""
        y_lo, y_hi = (-0.35, -0.10) if side == "right" else (0.10, 0.35)
        x_lo, x_hi = (-0.28, 0.02)
        avoid = [_actor_xy(self.u.button)]
        for c in getattr(self.u, "non_target_cubes", []):
            avoid.append(_actor_xy(c))
        other_t = self.u.target_left if side == "right" else self.u.target_right
        avoid.append(_actor_xy(other_t))

        dirs = [
            np.array([1.0, 0.0]), np.array([-1.0, 0.0]),
            np.array([0.0, 1.0]), np.array([0.0, -1.0]),
        ]
        if self.dodge_diag:
            s2 = math.sqrt(0.5)
            dirs += [np.array([s2, s2]), np.array([s2, -s2]), np.array([-s2, s2]), np.array([-s2, -s2])]
        self.rng.shuffle(dirs)
        best = cur_xy.copy()
        best_score = -1e9
        for d in dirs:
            cand = cur_xy + d * self.dodge_step
            if not (x_lo <= cand[0] <= x_hi and y_lo <= cand[1] <= y_hi):
                continue
            min_obs = min(float(np.linalg.norm(cand - a)) for a in avoid)
            if min_obs < 0.095:
                continue
            away_cube = float(np.linalg.norm(cand - cube_xy))
            sc = away_cube + 0.3 * min_obs
            if sc > best_score:
                best_score = sc
                best = cand
        return best

    def before_step(self, k: int):
        self.step_k = k
        u = self.u
        sc = int(getattr(u, "swing_count", 0))
        if sc != self._prev_swing_count:
            # A visit just registered -> reset per-visit dodge budgets for the next visit!
            self.record["dodges_per_visit"].append(dict(self._visit_dodges))
            self._visit_dodges = {"right": 0, "left": 0}
            if self.dodge_max > 0:
                self._visit_budget = {
                    "right": int(self.rng.integers(max(1, self.dodge_max // 2), self.dodge_max + 1)),
                    "left": int(self.rng.integers(max(1, self.dodge_max // 2), self.dodge_max + 1)),
                }
            self._prev_swing_count = sc

        # 1. Advance active slides
        cube_p = u.target_cube.pose.p
        if hasattr(cube_p, "cpu"):
            cube_p = cube_p.cpu().numpy()
        cube_p = np.asarray(cube_p, dtype=float).reshape(-1)[:3]
        cube_held = cube_p[2] > 0.045

        for side, actor in (("right", u.target_right), ("left", u.target_left)):
            sl = self._slide[side]
            if sl is not None:
                p0, p1, ti, nt = sl
                ti += 1
                alpha = min(1.0, ti / float(nt))
                _set_actor_xy(actor, (1.0 - alpha) * p0 + alpha * p1)
                self._slide[side] = None if ti >= nt else (p0, p1, ti, nt)
                continue

            # Trigger new reactive dodge ONLY on the currently active target (right on even swing_count, left on odd)
            active_side = "right" if (sc % 2 == 0) else "left"
            if side == active_side and self.dodge_max > 0 and cube_held and self._visit_dodges[side] < self._visit_budget[side]:
                txy = _actor_xy(actor)
                d2 = float(np.linalg.norm(cube_p[:2] - txy))
                if d2 <= self.dodge_trig and cube_p[2] <= 0.125:
                    dest = self._pick_dodge_dest(side, txy, cube_p[:2])
                    if float(np.linalg.norm(dest - txy)) > 0.02:
                        self._slide[side] = (txy.copy(), dest.copy(), 0, max(1, self.dodge_ticks))
                        self._visit_dodges[side] += 1
                        self.record["dodges_triggered"][side] += 1

        # 2. Continuous target motion (if configured)
        if self.cont_amp > 0.0:
            dx_r = self.cont_amp * math.sin(k * self.cont_freq)
            dy_r = 0.5 * self.cont_amp * math.cos(k * self.cont_freq * 0.7)
            dx_l = self.cont_amp * math.cos(k * self.cont_freq * 0.9)
            dy_l = 0.5 * self.cont_amp * math.sin(k * self.cont_freq * 0.8)
            _set_actor_xy(u.target_right, self._init_xy["right"] + np.array([dx_r, dy_r]))
            _set_actor_xy(u.target_left, self._init_xy["left"] + np.array([dx_l, dy_l]))

    def _apply_disco(self, rgb: np.ndarray, k: int) -> np.ndarray:
        im = rgb.astype(float) * 0.65
        H, W = im.shape[:2]
        v, u = np.mgrid[0:H, 0:W]
        for idx, col in enumerate(self._spot_cols):
            ang = 0.06 * k + idx * 1.57
            cu = W * (0.5 + 0.30 * math.cos(ang + 0.3 * idx))
            cv = H * (0.42 + 0.25 * math.sin(ang * 1.3 + idx))
            rad = 22.0 + 6.0 * math.sin(0.04 * k + idx)
            w = np.exp(-((u - cu) ** 2 + (v - cv) ** 2) / (2.0 * rad * rad))
            im += col[None, None, :] * 0.55 * w[..., None]
        return np.clip(im, 0, 255).astype(np.uint8)

    def patch(self, obs: dict) -> dict:
        out = dict(obs)
        k = self.step_k
        for cam_key in ("front_rgb", "wrist_rgb"):
            if cam_key not in out or out[cam_key] is None:
                continue
            im = out[cam_key]
            if self.disco:
                im = self._apply_disco(im, k)
            f = im.astype(float)
            if self.spec.get("dim"):
                f *= float(self.spec["dim"])
            if self.spec.get("bright"):
                f *= float(self.spec["bright"])
            if self.spec.get("tint_rgb"):
                f *= np.asarray(self.spec["tint_rgb"], dtype=float)[None, None, :]
            if self.spec.get("grey_all"):
                g = f.mean(axis=-1, keepdims=True)
                f = np.repeat(g, 3, axis=-1)
            out[cam_key] = np.clip(f, 0, 255).astype(np.uint8)

        sigma = float(self.spec.get("depth_noise_mm", 0.0))
        if sigma > 0.0:
            for d_key in ("front_depth", "wrist_depth"):
                if d_key not in out or out[d_key] is None:
                    continue
                d = out[d_key].astype(float)
                m = d > 0
                d[m] += self.rng.normal(0.0, sigma, size=int(m.sum()))
                out[d_key] = np.clip(d, 0, 32000).astype(out[d_key].dtype)
        return out


def make(env, spec: dict, log=print):
    return SwingXtimesInjector(env, spec, log=log)
