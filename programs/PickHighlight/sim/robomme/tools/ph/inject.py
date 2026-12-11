"""Injection harness for PickHighlight on ORIGINAL RoboMME (offline stress tests only; never used at runtime).

Reproduces every RoboMME-Plus pattern (and harder variants) on original RoboMME episodes while keeping
the original evaluator's success/failure checks 100% consistent:
  - short_cue_end: hide highlight disks early (e.g. step 20 or 26 instead of 100)
  - rearrange_first / rearrange_period / rearrange_dur / rearrange_pairs:
      smooth non-colliding semicircular arc swaps of non-held cubes throughout execution
  - clutter_pack: move non-target cubes closer to target cubes at reset (dense clutter stress)
  - appearance: 'all_green' | 'purple_pink' | 'grey_on_grey' | 'dim_tint' | 'flat_dim_hl'
      modifies BOTH front_rgb and wrist_rgb (and optionally flattens highlight disk depth) so both
      the Compass2 method AND the frozen pi0.5 policy see unfamiliar Plus-like appearances
  - occlude_swap: paints a temporary front-view occluder during a rearrangement window
  - disable_model: optional env flag handled by suite variant (COMPASS_PH_NO_MODEL=1) for ablation
"""
from __future__ import annotations

import math
import numpy as np
import sapien


def _actor_pos(actor) -> np.ndarray:
    p = actor.pose.p
    if hasattr(p, "cpu"):
        p = p.cpu().numpy()
    return np.asarray(p, dtype=float).reshape(-1)[:3]


def _actor_quat(actor) -> np.ndarray:
    q = actor.pose.q
    if hasattr(q, "cpu"):
        q = q.cpu().numpy()
    return np.asarray(q, dtype=float).reshape(-1)[:4]


class PickHighlightInjector:
    def __init__(self, env, spec: dict, log=print):
        self.env = env
        self.u = env.unwrapped
        self.spec = dict(spec)
        self.log = log
        self.rng = np.random.default_rng(int(spec.get("seed", 42)))
        self.step_k = 0
        self.short_cue_end = spec.get("short_cue_end", None)
        self.rearrange_first = spec.get("rearrange_first", None)
        self.rearrange_period = int(spec.get("rearrange_period", 90))
        self.rearrange_dur = int(spec.get("rearrange_dur", 28))
        self.rearrange_pairs = int(spec.get("rearrange_pairs", 2))
        self.appearance = spec.get("appearance", None)
        self.occlude_swap = bool(spec.get("occlude_swap", False))
        self.active_swaps = []  # list of (actor_a, actor_b, p0_a, p0_b, q_a, q_b, t_start, dur, sign)
        self.record = {
            "spec": self.spec,
            "swaps_started": 0,
            "swaps_completed": 0,
            "cue_cut_step": None,
            "clutter_packed": False,
        }
        self._pack_targets = []
        if spec.get("clutter_pack", False):
            self._plan_clutter()

    def _plan_clutter(self):
        """Plan smooth early slide (steps 1..7, before highlights) packing non-target cubes ~6.4 cm from targets."""
        cubes = list(getattr(self.u, "all_cubes", []))
        targets = set(getattr(self.u, "target_cubes", []))
        btn = getattr(self.u, "button", None)
        btn_xy = _actor_pos(btn)[:2] if btn is not None else np.array([-0.2, 0.0])
        placed = [_actor_pos(c)[:2] for c in cubes if c in targets]
        moved = 0
        for c in cubes:
            if c in targets or not targets:
                continue
            p = _actor_pos(c)
            q = _actor_quat(c)
            tgt = list(targets)[moved % len(targets)]
            txy = _actor_pos(tgt)[:2]
            ok_pos = None
            for ang in np.linspace(0, 2 * math.pi, 16, endpoint=False):
                cand = txy + 0.064 * np.array([math.cos(ang), math.sin(ang)])
                if not (-0.30 <= cand[0] <= 0.06 and -0.24 <= cand[1] <= 0.24):
                    continue
                if np.linalg.norm(cand - btn_xy) < 0.085:
                    continue
                if all(np.linalg.norm(cand - o) >= 0.056 for o in placed):
                    ok_pos = cand
                    break
            if ok_pos is not None:
                self._pack_targets.append((c, p.copy(), np.array([ok_pos[0], ok_pos[1], p[2]]), q.copy()))
                placed.append(ok_pos)
                moved += 1
            else:
                placed.append(p[:2])
        self.record["clutter_packed"] = moved > 0

    def _hide_highlights(self):
        cache = getattr(self.u, "_highlight_cache", None)
        if not isinstance(cache, dict):
            return
        for entry in cache.values():
            disk = entry.get("highlight_disk")
            if disk is not None:
                try:
                    for vb in disk.visual_bodies:
                        vb.set_visibility(0.0)
                    # Also move disk below table so depth matches!
                    disk.set_pose(sapien.Pose(p=[0.0, 0.0, -0.5]))
                except Exception:
                    pass
                entry["is_highlighted"] = False

    def _start_rearrangement(self, k: int):
        cubes = list(getattr(self.u, "all_cubes", []))
        # Only swap cubes currently resting on the table (not held by the robot!)
        tcp = np.asarray(self.u.agent.tcp_pose.p.cpu().numpy()).reshape(-1)[:3]
        free = []
        for c in cubes:
            p = _actor_pos(c)
            if p[2] < 0.032 and np.linalg.norm(p[:2] - tcp[:2]) > 0.045:
                free.append(c)
        if len(free) < 2:
            return
        idx = self.rng.permutation(len(free))
        n_p = min(self.rearrange_pairs, len(free) // 2)
        started = 0
        for i in range(n_p):
            a, b = free[idx[2 * i]], free[idx[2 * i + 1]]
            pa, pb = _actor_pos(a), _actor_pos(b)
            if np.linalg.norm(pa[:2] - pb[:2]) < 0.05:
                continue
            btn = getattr(self.u, "button", None)
            btn_xy = _actor_pos(btn)[:2] if btn is not None else np.array([-0.2, 0.0])
            mid = 0.5 * (pa[:2] + pb[:2])
            d = pb[:2] - pa[:2]
            dist = float(np.linalg.norm(d))
            perp = np.array([-d[1], d[0]]) / (dist + 1e-9)
            arc = min(0.055, 0.35 * dist)
            # Pick sign whose arcs stay furthest from the button
            c_pos = min(np.linalg.norm(mid + arc * perp - btn_xy), np.linalg.norm(mid - arc * perp - btn_xy))
            if c_pos < 0.065:
                continue  # skip pair whose swap path would physically clip through the button
            sign = 1.0 if (i % 2 == 0) else -1.0
            self.active_swaps.append((a, b, pa.copy(), pb.copy(), _actor_quat(a), _actor_quat(b), k, self.rearrange_dur, sign))
            started += 1
        if started:
            self.record["swaps_started"] += 1

    def _advance_swaps(self, k: int):
        still = []
        for item in self.active_swaps:
            a, b, pa, pb, qa, qb, t0, dur, sign = item
            u = min(1.0, max(0.0, (k - t0 + 1) / float(dur)))
            # Smooth cosine ease along semicircular non-colliding arcs
            s = 0.5 * (1.0 - math.cos(math.pi * u))
            mid = 0.5 * (pa[:2] + pb[:2])
            d = pb[:2] - pa[:2]
            dist = float(np.linalg.norm(d))
            perp = np.array([-d[1], d[0]]) / (dist + 1e-9) * sign
            arc = min(0.055, 0.35 * dist) * math.sin(math.pi * s)
            xy_a = (1.0 - s) * pa[:2] + s * pb[:2] + arc * perp
            xy_b = (1.0 - s) * pb[:2] + s * pa[:2] - arc * perp
            a.set_pose(sapien.Pose(p=[float(xy_a[0]), float(xy_a[1]), float(pa[2])], q=qa.tolist()))
            b.set_pose(sapien.Pose(p=[float(xy_b[0]), float(xy_b[1]), float(pb[2])], q=qb.tolist()))
            if u < 1.0:
                still.append(item)
            else:
                self.record["swaps_completed"] += 1
        self.active_swaps = still

    def before_step(self, k: int):
        self.step_k = k
        if self._pack_targets and 0 <= k <= 7:
            u = (k + 1) / 8.0
            for c, p0, p1, q in self._pack_targets:
                xy = (1.0 - u) * p0[:2] + u * p1[:2]
                c.set_pose(sapien.Pose(p=[float(xy[0]), float(xy[1]), float(p0[2])], q=q.tolist()))
        if self.short_cue_end is not None and k >= int(self.short_cue_end):
            self._hide_highlights()
            if self.record["cue_cut_step"] is None:
                self.record["cue_cut_step"] = k
        if self.rearrange_first is not None and k >= int(self.rearrange_first):
            if (k - int(self.rearrange_first)) % self.rearrange_period == 0 and not self.active_swaps:
                self._start_rearrangement(k)
        if self.active_swaps:
            self._advance_swaps(k)

    def patch(self, o: dict):
        """Modify observations (RGB / depth) for perceptual stress & occlusion tests."""
        app = self.appearance
        if app is not None:
            for cam in ("front_rgb", "wrist_rgb"):
                if cam not in o or o[cam] is None:
                    continue
                rgb = o[cam].astype(np.float32).copy()
                if app == "all_green":
                    # Map saturated red/blue/green cube pixels to uniform pale green + warm wood tint
                    mx = rgb.max(axis=-1)
                    mn = rgb.min(axis=-1)
                    sat = (mx - mn) / np.maximum(mx, 1.0)
                    cube_m = (sat > 0.35) & (mx > 40)
                    shade = np.clip(mx / 200.0, 0.45, 1.15)
                    rgb[cube_m] = np.stack([115 * shade[cube_m], 195 * shade[cube_m], 130 * shade[cube_m]], axis=-1)
                elif app == "purple_pink":
                    # Map primary colors to unseen purple/magenta/orange hues + warm table tint
                    mx = rgb.max(axis=-1)
                    mn = rgb.min(axis=-1)
                    sat = (mx - mn) / np.maximum(mx, 1.0)
                    cube_m = (sat > 0.35) & (mx > 40)
                    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
                    # Rotate RGB channels into purple/magenta/orange space
                    nr = np.clip(0.85 * r + 0.65 * b + 0.55 * g, 0, 255)
                    ng = np.clip(0.35 * r + 0.30 * g + 0.35 * b, 0, 255)
                    nb = np.clip(0.55 * r + 0.85 * b + 0.15 * g, 0, 255)
                    rgb[cube_m] = np.stack([nr[cube_m], ng[cube_m], nb[cube_m]], axis=-1)
                    # Warm wood tint on table
                    rgb[~cube_m] *= np.array([1.05, 0.85, 0.70])
                elif app == "grey_on_grey":
                    g = rgb.mean(axis=-1, keepdims=True)
                    rgb = np.repeat(g, 3, axis=-1)
                elif app == "dim_tint":
                    rgb *= np.array([0.45, 0.35, 0.52])
                elif app == "flat_dim_hl":
                    # Flatten highlight disk depth & dim white highlight into the ambiguous band so uncertainty triggers!
                    if cam == "front_rgb" and 9 <= self.step_k <= 105:
                        bright = (rgb.min(axis=-1) > 210)
                        bright[:70, :] = False
                        # Keep disk visibly lighter than table (~172) but below the 175/dlum=48 strong threshold
                        rgb[bright] = rgb[bright] * 0.35 + 82.0
                o[cam] = np.clip(rgb, 0, 255).astype(np.uint8)

            if app == "flat_dim_hl" and "front_depth" in o and o["front_depth"] is not None and 9 <= self.step_k <= 105:
                # Push 10mm highlight disk depth back to table plane so dz~0 (forces brightness/model path)
                d = o["front_depth"].astype(np.float64).copy()
                rgb = o["front_rgb"]
                # Approx table highlight pixels: moderately bright low-sat pixels in lower image
                bright = (rgb.min(axis=-1) > 155) & ((rgb.max(axis=-1).astype(int) - rgb.min(axis=-1).astype(int)) < 25)
                bright[:75, :] = False
                if d.ndim == 3:
                    d[bright, 0] += 11.0
                else:
                    d[bright] += 11.0
                o["front_depth"] = d.astype(o["front_depth"].dtype)

        if self.occlude_swap and self.active_swaps and "front_rgb" in o and o["front_rgb"] is not None:
            # Paint a temporary dark occluder slab over center strip for first half of swap
            rgb = o["front_rgb"].copy()
            rgb[105:145, 95:160] = 30
            o["front_rgb"] = rgb
            if "front_depth" in o and o["front_depth"] is not None:
                d = o["front_depth"].copy()
                if d.ndim == 3:
                    d[105:145, 95:160, 0] = 200
                else:
                    d[105:145, 95:160] = 200
                o["front_depth"] = d
        return o


def make(env, spec: dict, log=print):
    return PickHighlightInjector(env, spec, log=log)
