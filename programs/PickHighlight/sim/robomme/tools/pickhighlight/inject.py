"""Adversarial multi-factor stress injector for original RoboMME PickHighlight (Gate B).

Supports combining:
  - short_hl_end: int       shorten highlight duration (e.g. 22 -> only 12 steps!)
  - sequential_hl: bool     stagger target highlights sequentially (t=10..26, 28..44, 46..62)
  - rearr_period: int       periodic sliding/swapping rearrangement waves every N steps (e.g. 75)
  - rearr_dur: int          wave duration in steps (e.g. 32)
  - rearr_swap_pairs: int   number of pairs to swap per wave (e.g. 2)
  - rearr_mid_grasp: bool   trigger an extra wave right when the robot descends near a cube
  - similar_color: bool     make all cubes nearly indistinguishable in RGB (purple/magenta family)
  - perturb: str            dim | bright | white_table | warm_tint | blue_tint | depth_noise
  - occlude_wave: bool      inject transient overhead occluder during Wave 1 to stress tracking + VLM
  - move_button: list       [bx, by] move button to a non-default table location at reset
"""
from __future__ import annotations

import math
import numpy as np
import sapien
import torch


def _xy_of(actor) -> np.ndarray:
    p = actor.pose.p
    if hasattr(p, "detach"):
        p = p.detach().cpu().numpy()
    return np.asarray(p, dtype=float).reshape(-1)[:3]


def _set_xy(actor, x: float, y: float, z: float = None):
    p = _xy_of(actor)
    nz = p[2] if z is None else z
    q = actor.pose.q
    if hasattr(q, "detach"):
        q = q.detach().cpu().numpy()
    q = np.asarray(q, dtype=float).reshape(-1)[:4]
    actor.set_pose(sapien.Pose(p=[float(x), float(y), float(nz)], q=q.tolist()))
    try:
        actor.set_linear_velocity([0.0, 0.0, 0.0])
        actor.set_angular_velocity([0.0, 0.0, 0.0])
    except Exception:  # noqa: BLE001
        pass


class PickHighlightInjector:
    def __init__(self, env, spec: dict, log=print):
        self.env = env
        self.uenv = env.unwrapped
        self.spec = dict(spec or {})
        self.log = log
        self.rng = np.random.default_rng(int(self.spec.get("seed", 42)) + int(getattr(self.uenv, "seed", 0)))
        self.k = 0
        self.active_moves = []  # list of {actor, p0, p1, t0, t1, arc}
        self.record = {
            "spec": self.spec,
            "waves_fired": 0,
            "swaps_done": 0,
            "hl_hidden_steps": 0,
            "occluder_steps": 0,
        }

        # Optional: move button to non-default location at reset
        mb = self.spec.get("move_button")
        if mb is not None and len(mb) == 2:
            try:
                btn = getattr(self.uenv, "button", None)
                if btn is not None:
                    p = _xy_of(btn)
                    _set_xy(btn, float(mb[0]), float(mb[1]), p[2])
                    self.record["button_moved_to"] = [float(mb[0]), float(mb[1])]
            except Exception as exc:  # noqa: BLE001
                self.record["button_move_err"] = repr(exc)

        # Optional: make all cubes similar colors (purple/magenta family) via render material!
        if self.spec.get("similar_color"):
            try:
                cubes = list(getattr(self.uenv, "all_cubes", []))
                for idx, c in enumerate(cubes):
                    # Subtle variations around muted magenta/purple
                    r = float(0.62 + self.rng.uniform(-0.08, 0.08))
                    g = float(0.36 + self.rng.uniform(-0.06, 0.06))
                    b = float(0.56 + self.rng.uniform(-0.08, 0.08))
                    for vb in getattr(c, "visual_bodies", []):
                        for rs in getattr(vb, "render_shapes", []):
                            mat = rs.material
                            mat.base_color = [r, g, b, 1.0]
                self.record["similar_color_applied"] = len(cubes)
            except Exception as exc:  # noqa: BLE001
                self.record["similar_color_err"] = repr(exc)

        self.wave_start_base = int(self.spec.get("short_hl_end", 40)) + 4
        self.rearr_period = int(self.spec.get("rearr_period", 0))
        self.rearr_dur = int(self.spec.get("rearr_dur", 32))
        self.last_wave_k = -999

    def _hide_disk(self, cube, visible: bool):
        cache = getattr(self.uenv, "_highlight_cache", None)
        if not cache:
            return
        entry = cache.get(id(cube))
        if not entry or entry.get("highlight_disk") is None:
            return
        try:
            for vb in entry["highlight_disk"].visual_bodies:
                vb.set_visibility(1.0 if visible else 0.0)
        except Exception:  # noqa: BLE001
            pass

    def _start_wave(self, k: int):
        cubes = list(getattr(self.uenv, "all_cubes", []))
        if len(cubes) < 2:
            return
        # Exclude any cube currently lifted or very close to TCP
        tcp = _xy_of(self.uenv.agent.tcp)
        btn = getattr(self.uenv, "button", None)
        btn_xy = _xy_of(btn)[:2] if btn is not None else np.array([-0.2, 0.0])

        eligible = []
        for c in cubes:
            p = _xy_of(c)
            if p[2] > 0.032:
                continue
            if float(np.linalg.norm(p[:2] - tcp[:2])) < 0.075 and tcp[2] < 0.12:
                continue
            eligible.append(c)
        if len(eligible) < 2:
            return

        # Prioritize swapping a target cube with a non-target cube!
        targets = set(getattr(self.uenv, "target_cubes", []))
        n_pairs = int(self.spec.get("rearr_swap_pairs", max(1, len(eligible) // 2)))
        self.rng.shuffle(eligible)
        # Put targets first so they get swapped
        eligible.sort(key=lambda c: 0 if c in targets else 1)
        used = set()
        moves = []
        dur = self.rearr_dur
        for c1 in eligible:
            if len(moves) >= 2 * n_pairs:
                break
            if id(c1) in used:
                continue
            p1 = _xy_of(c1)[:2]
            # Pick a partner not too far (0.08..0.28m)
            cands = [c2 for c2 in eligible if id(c2) != id(c1) and id(c2) not in used]
            if not cands:
                break
            c2 = min(cands, key=lambda c: abs(float(np.linalg.norm(_xy_of(c)[:2] - p1)) - 0.15))
            p2 = _xy_of(c2)[:2]
            # Arc perpendicular offset so cubes pass cleanly around each other (~4-6cm separation!)
            vec = p2 - p1
            dist = max(float(np.linalg.norm(vec)), 1e-4)
            perp = np.array([-vec[1], vec[0]]) / dist
            arc = float(self.spec.get("swap_arc", 0.048))
            # Check arc midpoints stay clear of button
            mid1 = 0.5 * (p1 + p2) + arc * perp
            mid2 = 0.5 * (p1 + p2) - arc * perp
            if float(np.linalg.norm(mid1 - btn_xy)) < 0.065 or float(np.linalg.norm(mid2 - btn_xy)) < 0.065:
                arc = 0.035
            used.add(id(c1))
            used.add(id(c2))
            moves.append({"actor": c1, "p0": p1.copy(), "p1": p2.copy(), "t0": k, "t1": k + dur, "arc": +arc * perp})
            moves.append({"actor": c2, "p0": p2.copy(), "p1": p1.copy(), "t0": k, "t1": k + dur, "arc": -arc * perp})
            self.record["swaps_done"] += 1

        if moves:
            self.active_moves = moves
            self.last_wave_k = k
            self.record["waves_fired"] += 1

    def before_step(self, k: int):
        self.k = k
        targets = list(getattr(self.uenv, "target_cubes", []))

        # 1. Short highlight cutoff
        short_end = self.spec.get("short_hl_end")
        if short_end is not None and k >= int(short_end):
            for c in targets:
                self._hide_disk(c, False)
            self.record["hl_hidden_steps"] += 1

        # 2. Sequential highlights
        if self.spec.get("sequential_hl") and targets:
            win = int(self.spec.get("seq_win", 18))
            for idx, c in enumerate(targets):
                s0 = 10 + idx * (win + 4)
                s1 = s0 + win
                self._hide_disk(c, s0 <= k < s1)

        # 3. Periodic rearrangement waves
        if self.rearr_period > 0 and k >= self.wave_start_base:
            if not self.active_moves and (k - self.last_wave_k) >= self.rearr_period:
                self._start_wave(k)

        # 4. Advance active smooth curved-arc swaps
        still = []
        for mv in self.active_moves:
            t0, t1 = mv["t0"], mv["t1"]
            if k <= t1:
                u = np.clip((k - t0) / max(1, t1 - t0), 0.0, 1.0)
                # Smoothstep ease-in/out
                s = u * u * (3.0 - 2.0 * u)
                pos = (1.0 - s) * mv["p0"] + s * mv["p1"] + math.sin(math.pi * s) * mv["arc"]
                _set_xy(mv["actor"], pos[0], pos[1], 0.02)
                if k < t1:
                    still.append(mv)
        self.active_moves = still

    def patch(self, obs: dict):
        # 1. Perceptual perturbations on RGB / depth
        mode = self.spec.get("perturb")
        if mode and "front_rgb" in obs:
            for key in ("front_rgb", "wrist_rgb"):
                if key not in obs:
                    continue
                f = obs[key].astype(np.float32)
                if mode == "dim":
                    obs[key] = np.clip(f * 0.52, 0, 255).astype(np.uint8)
                elif mode == "bright":
                    obs[key] = np.clip(f * 1.25 + 28, 0, 255).astype(np.uint8)
                elif mode == "white_table":
                    obs[key] = np.clip(f * 0.45 + 135, 0, 255).astype(np.uint8)
                elif mode == "warm_tint":
                    obs[key] = np.clip(f * np.array([1.18, 0.92, 0.72]), 0, 255).astype(np.uint8)
                elif mode == "blue_tint":
                    obs[key] = np.clip(f * np.array([0.74, 0.94, 1.22]), 0, 255).astype(np.uint8)
            if mode == "depth_noise" and "front_depth" in obs:
                d = obs["front_depth"].astype(np.float32)
                noise = self.rng.normal(0.0, 2.2, size=d.shape).astype(np.float32)
                obs["front_depth"] = np.where(d > 0, np.clip(d + noise, 1, 32000), 0).astype(obs["front_depth"].dtype)

        # 2. Transient overhead occluder during Wave 1 (covers central table band for 14 steps!)
        if self.spec.get("occlude_wave") and self.wave_start_base + 6 <= self.k <= self.wave_start_base + 20:
            if "front_rgb" in obs and "front_depth" in obs:
                obs["front_rgb"] = obs["front_rgb"].copy()
                obs["front_depth"] = obs["front_depth"].copy()
                obs["front_rgb"][45:125, 95:165] = [110, 110, 115]
                obs["front_depth"][45:125, 95:165] = 280  # close floating occluder
                self.record["occluder_steps"] += 1

        return obs


def make(env, spec: dict, log=print):
    return PickHighlightInjector(env, spec, log=log)
