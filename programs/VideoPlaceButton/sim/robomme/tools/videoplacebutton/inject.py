"""Synthetic multi-factor stress injector for original RoboMME VideoPlaceButton (Gate B offline testing only).

Supports appearance/perceptual perturbations (ring_recolor, dim, bright, tint_warm, tint_blue, spot,
depth_noise) AND dynamic physical perturbations (live_swap, live_double_swap, live_4slot_swap,
cube_nudge) while keeping the original simulator's evaluator 100% consistent.
"""
from __future__ import annotations

import numpy as np
import sapien


def _vec3(actor):
    p = actor.pose.p
    if hasattr(p, "cpu"):
        p = p.cpu().numpy()
    return np.asarray(p, dtype=float).reshape(-1)[:3]


def _quat(actor):
    q = actor.pose.q
    if hasattr(q, "cpu"):
        q = q.cpu().numpy()
    return np.asarray(q, dtype=float).reshape(-1)[:4]


def _two_lane_pos(pA, pB, r, lane=0.10):
    s = 0.5 * (1.0 - np.cos(np.pi * np.clip(r, 0.0, 1.0)))
    d = pB - pA
    L = float(np.linalg.norm(d[:2])) + 1e-9
    u = d[:2] / L
    n = np.array([-u[1], u[0]])
    arc = np.sin(np.pi * s) * lane
    qA = pA.copy()
    qB = pB.copy()
    qA[:2] = (1.0 - s) * pA[:2] + s * pB[:2] + arc * n
    qB[:2] = (1.0 - s) * pB[:2] + s * pA[:2] - arc * n
    return qA, qB


class VideoPlaceButtonInjector:
    def __init__(self, env, spec: dict, log=print):
        self.env = env
        self.u = env.unwrapped
        self.spec = dict(spec or {})
        self.log = log
        self.rng = np.random.default_rng(int(self.spec.get("seed", 123)))
        self.record = {"spec": self.spec, "events": []}
        self._active_swaps = []
        self._init_swaps()
        self._nudged = False

    def _init_swaps(self):
        targets = list(getattr(self.u, "targets", []))
        tt = getattr(self.u, "target_target", None)
        if not targets or tt is None or len(targets) < 2:
            return
        others = [t for t in targets if t is not tt]
        mode = self.spec.get("swap_mode")
        if mode == "live_swap":
            s0 = int(self.spec.get("swap_start", 12))
            dur = int(self.spec.get("swap_dur", 42))
            lane = float(self.spec.get("lane_offset", 0.10))
            self._active_swaps.append({"a": tt, "b": others[0], "s0": s0, "s1": s0 + dur, "lane": lane, "cap": None})
        elif mode == "live_double_swap":
            s0 = int(self.spec.get("swap_start", 10))
            dur = int(self.spec.get("swap_dur", 40))
            lane = float(self.spec.get("lane_offset", 0.10))
            self._active_swaps.append({"a": tt, "b": others[0], "s0": s0, "s1": s0 + dur, "lane": lane, "cap": None})
            b2 = others[1] if len(others) >= 2 else others[0]
            self._active_swaps.append({"a": tt, "b": b2, "s0": s0 + dur + 8, "s1": s0 + 2 * dur + 8, "lane": -lane, "cap": None})
        elif mode == "live_4slot_swap" and len(targets) >= 4:
            s0 = int(self.spec.get("swap_start", 12))
            dur = int(self.spec.get("swap_dur", 42))
            lane = float(self.spec.get("lane_offset", 0.10))
            # Swap 2 disjoint pairs simultaneously!
            self._active_swaps.append({"a": tt, "b": others[0], "s0": s0, "s1": s0 + dur, "lane": lane, "cap": None})
            self._active_swaps.append({"a": others[1], "b": others[2], "s0": s0, "s1": s0 + dur, "lane": -lane, "cap": None})

    def before_step(self, k: int):
        # Optional cube nudge before grasp
        nudge_step = self.spec.get("cube_nudge_step")
        if nudge_step is not None and not self._nudged and k == int(nudge_step):
            tc = getattr(self.u, "target_cube", None)
            if tc is not None:
                p = _vec3(tc)
                q = _quat(tc)
                dx = float(self.spec.get("cube_nudge_dx", 0.03))
                dy = float(self.spec.get("cube_nudge_dy", -0.025))
                p_new = np.array([p[0] + dx, p[1] + dy, p[2]])
                tc.set_pose(sapien.Pose(p=p_new.tolist(), q=q.tolist()))
                self._nudged = True
                self.record["events"].append({"step": k, "event": "cube_nudge", "to": p_new[:2].round(4).tolist()})

        # Execute live target swaps
        for sw in self._active_swaps:
            if sw["s0"] <= k <= sw["s1"]:
                if sw["cap"] is None:
                    sw["cap"] = (_vec3(sw["a"]), _quat(sw["a"]), _vec3(sw["b"]), _quat(sw["b"]))
                    self.record["events"].append({
                        "step": k, "event": "swap_start",
                        "pA": sw["cap"][0][:2].round(4).tolist(), "pB": sw["cap"][2][:2].round(4).tolist(),
                    })
                pA, qA, pB, qB = sw["cap"]
                r = (k - sw["s0"]) / max(1.0, float(sw["s1"] - sw["s0"]))
                nA, nB = _two_lane_pos(pA, pB, r, lane=sw["lane"])
                sw["a"].set_pose(sapien.Pose(p=nA.tolist(), q=qA.tolist()))
                sw["b"].set_pose(sapien.Pose(p=nB.tolist(), q=qB.tolist()))

    def _patch_rgb(self, rgb: np.ndarray) -> np.ndarray:
        out = rgb.astype(np.float32)
        # 1. Ring recolor (recolor purple ring pixels to target RGB, e.g. pink/red/blue/green/grey)
        ring_col = self.spec.get("ring_recolor")
        if ring_col:
            # Original purple rings have high B and R, lower G (R~170-210, G~70-120, B~200-245)
            r, g, b = out[..., 0], out[..., 1], out[..., 2]
            is_purple = (b > 155) & (r > 120) & (g < 145) & ((b - g) > 45) & ((r - g) > 25)
            palettes = {
                "red": np.array([210.0, 75.0, 95.0]),
                "pink": np.array([205.0, 95.0, 132.0]),
                "blue": np.array([65.0, 95.0, 225.0]),
                "green": np.array([75.0, 200.0, 95.0]),
                "grey": np.array([150.0, 150.0, 150.0]),
                "yellow": np.array([220.0, 210.0, 65.0]),
            }
            target_rgb = palettes.get(str(ring_col), palettes["pink"])
            out[is_purple] = target_rgb

        # 2. Lighting perturbations
        light = self.spec.get("light")
        if light == "dim":
            out *= 0.35
        elif light == "bright":
            out *= 1.65
        elif light == "tint_warm":
            out *= np.array([1.32, 1.00, 0.62])[None, None, :]
        elif light == "tint_blue":
            out *= np.array([0.62, 0.95, 1.38])[None, None, :]
        elif light == "low_contrast":
            out = 128.0 + 0.42 * (out - 128.0)
        elif light == "spot":
            H, W = out.shape[:2]
            yy, xx = np.mgrid[0:H, 0:W]
            g1 = np.exp(-((xx - 80) ** 2 + (yy - 90) ** 2) / (2 * 55 ** 2))
            g2 = np.exp(-((xx - 185) ** 2 + (yy - 160) ** 2) / (2 * 50 ** 2))
            gain = 0.38 + 1.35 * np.clip(g1 + g2, 0.0, 1.0)
            out *= gain[:, :, None]
        return np.clip(out, 0, 255).astype(np.uint8)

    def patch(self, obs: dict) -> dict:
        if self.spec.get("ring_recolor") or self.spec.get("light"):
            if "front_rgb" in obs and obs["front_rgb"] is not None:
                obs["front_rgb"] = self._patch_rgb(obs["front_rgb"])
            if "wrist_rgb" in obs and obs["wrist_rgb"] is not None:
                obs["wrist_rgb"] = self._patch_rgb(obs["wrist_rgb"])
        d_sig = float(self.spec.get("depth_noise_mm", 0.0))
        if d_sig > 0:
            for k in ("front_depth", "wrist_depth"):
                if k in obs and obs[k] is not None:
                    d = obs[k].astype(np.float32) + self.rng.normal(0.0, d_sig, size=obs[k].shape)
                    obs[k] = np.clip(d, 0, 32000).astype(obs[k].dtype)
        return obs


def make(env, spec: dict, log=print):
    return VideoPlaceButtonInjector(env, spec, log=log)
