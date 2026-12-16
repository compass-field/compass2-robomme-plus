"""Adversarial multi-factor scene/observation injector for MoveCube Gate B stress suites (original RoboMME only)."""
from __future__ import annotations

import numpy as np
import sapien


class MoveCubeInjector:
    """Applies controlled physical and perceptual perturbations to original MoveCube episodes.

    Spec keys (all optional, combinable for multi-factor stress):
      light: "dim" | "bright" | "warm" | "cool" | "low_contrast" | "grey"
      depth_noise_mm: float (e.g. 4.0)
      cube_shift: [dx, dy] (applied at step 0, keeping cube on table & evaluator consistent)
      peg_shift: [dx, dy, dyaw_deg] (applied at step 0)
      nudge_step: int (step at which cube is nudged laterally by nudge_xy during execution!)
      nudge_xy: [dx, dy]
      seed: int
    """

    def __init__(self, env, spec: dict, log=print):
        self.env = env
        self.u = env.unwrapped
        self.spec = dict(spec or {})
        self.log = log
        self.rng = np.random.default_rng(int(self.spec.get("seed", 42)))
        self.record = {"spec": self.spec, "applied": []}
        self._did_step0 = False
        self._did_nudge = False

    def before_step(self, k: int):
        if k == 0 and not self._did_step0:
            self._did_step0 = True
            cs = self.spec.get("cube_shift")
            if cs is not None and hasattr(self.u, "cube"):
                p = np.asarray(self.u.cube.pose.p.cpu().numpy(), dtype=float).reshape(-1)[:3]
                q = np.asarray(self.u.cube.pose.q.cpu().numpy(), dtype=float).reshape(-1)[:4]
                p_new = p.copy()
                p_new[0] = float(np.clip(p[0] + cs[0], -0.14, 0.14))
                p_new[1] = float(np.clip(p[1] + cs[1], -0.14, 0.14))
                self.u.cube.set_pose(sapien.Pose(p=p_new.tolist(), q=q.tolist()))
                self.record["applied"].append({"k": 0, "cube_shift": p_new.tolist()})
            ps = self.spec.get("peg_shift")
            if ps is not None and hasattr(self.u, "peg"):
                p = np.asarray(self.u.peg.pose.p.cpu().numpy(), dtype=float).reshape(-1)[:3]
                q = np.asarray(self.u.peg.pose.q.cpu().numpy(), dtype=float).reshape(-1)[:4]
                p_new = p.copy()
                p_new[0] = float(np.clip(p[0] + ps[0], -0.12, 0.12))
                p_new[1] = float(np.clip(p[1] + ps[1], -0.26, 0.26))
                self.u.peg.set_pose(sapien.Pose(p=p_new.tolist(), q=q.tolist()))
                self.record["applied"].append({"k": 0, "peg_shift": p_new.tolist()})

        ns = self.spec.get("nudge_step")
        if ns is not None and k == int(ns) and not self._did_nudge and hasattr(self.u, "cube"):
            self._did_nudge = True
            nxy = self.spec.get("nudge_xy", [0.025, 0.030])
            p = np.asarray(self.u.cube.pose.p.cpu().numpy(), dtype=float).reshape(-1)[:3]
            q = np.asarray(self.u.cube.pose.q.cpu().numpy(), dtype=float).reshape(-1)[:4]
            if p[2] < 0.045:  # only nudge if cube is still on the table
                p_new = p.copy()
                p_new[0] += float(nxy[0])
                p_new[1] += float(nxy[1])
                self.u.cube.set_pose(sapien.Pose(p=p_new.tolist(), q=q.tolist()))
                self.record["applied"].append({"k": k, "nudge": p_new.tolist()})

    def _apply_light(self, rgb: np.ndarray, mode: str) -> np.ndarray:
        x = rgb.astype(float)
        if mode == "dim":
            x = x * 0.45
        elif mode == "bright":
            x = x * 1.40 + 18.0
        elif mode == "warm":
            x = x * np.array([1.22, 1.0, 0.72])
        elif mode == "cool":
            x = x * np.array([0.75, 0.98, 1.25])
        elif mode == "low_contrast":
            x = (x - 128.0) * 0.55 + 128.0
        elif mode == "grey":
            g = 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]
            x = np.stack([g, g, g], axis=-1)
        return np.clip(x, 0, 255).astype(np.uint8)

    def patch(self, obs: dict) -> dict:
        light = self.spec.get("light")
        if light:
            for k in ("front_rgb", "wrist_rgb"):
                if k in obs and obs[k] is not None:
                    obs[k] = self._apply_light(obs[k], light)
        dnoise = float(self.spec.get("depth_noise_mm", 0.0))
        if dnoise > 0:
            for k in ("front_depth", "wrist_depth"):
                if k in obs and obs[k] is not None:
                    d = obs[k].astype(float)
                    noise = self.rng.normal(0.0, dnoise, size=d.shape)
                    d = np.where(d > 50, np.clip(d + noise, 60, 2900), d)
                    obs[k] = d.astype(obs[k].dtype)
        return obs


def make(env, spec: dict, log=print):
    return MoveCubeInjector(env, spec, log=log)
