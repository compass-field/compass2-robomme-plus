"""Gate B: Multi-factor adversarial stress injector for original RoboMME VideoPlaceOrder (offline only).

Used strictly by tools/fake_plus/fake_plus_sim.py on ORIGINAL RoboMME episodes; method code never imports it.
Supported spec keys:
  rgb_perturb     "dim" | "bright" | "tint_warm" | "tint_blue" | "spot" | "extreme_tint"
  depth_noise_mm  float (Gaussian sigma in mm on front depth)
  live_swap       {"step": int, "dur": int (default 26), "lane_offset": float (default 0.10)}
                  Physically swaps target_target with a non-target slot during LIVE execution!
  live_cube_shift {"step": int, "dx": float, "dy": float}
                  Physically shifts target_cube during early execution before grasp!
  grasp_slip_once bool: drops cube back onto table once when lifted past z=0.09m!
"""
from __future__ import annotations

import numpy as np
import sapien


class VPOInjector:
    def __init__(self, env, spec: dict, log=print):
        self.env = env
        self.u = env.unwrapped
        self.spec = dict(spec or {})
        self.log = log
        self.rng = np.random.default_rng(int(self.spec.get("seed", 123)))
        self.record = {"spec": self.spec, "events": []}
        self._swap_init = False
        self._swap_a = None
        self._swap_b = None
        self._pa0 = None
        self._pb0 = None
        self._shifted = False
        self._slipped = False

    def _pose_xy(self, actor):
        p = actor.pose.p
        if hasattr(p, "detach"):
            p = p.detach().cpu().numpy()
        p = np.asarray(p, dtype=float).reshape(-1)
        return p[:3].copy()

    def _pose_q(self, actor):
        q = actor.pose.q
        if hasattr(q, "detach"):
            q = q.detach().cpu().numpy()
        return np.asarray(q, dtype=float).reshape(-1)[:4].copy()

    def before_step(self, step: int):
        # 1. Live cube shift before grasp
        cs = self.spec.get("live_cube_shift")
        if cs and not self._shifted and step == int(cs.get("step", 15)):
            cube = getattr(self.u, "target_cube", None)
            if cube is not None:
                p = self._pose_xy(cube)
                q = self._pose_q(cube)
                dx, dy = float(cs.get("dx", 0.045)), float(cs.get("dy", -0.035))
                new_p = np.array([np.clip(p[0] + dx, -0.32, 0.15), np.clip(p[1] + dy, -0.32, 0.32), p[2]])
                cube.set_pose(sapien.Pose(p=new_p.tolist(), q=q.tolist()))
                self._shifted = True
                self.record["events"].append({"step": step, "event": "live_cube_shift",
                                              "from": p[:2].round(3).tolist(), "to": new_p[:2].round(3).tolist()})
                self.log(f"  [inject] step {step}: shifted target_cube {p[:2].round(3).tolist()} -> {new_p[:2].round(3).tolist()}")

        # 2. Live target swap during execution (tests TargetSlotStationary premise!)
        sw = self.spec.get("live_swap")
        if sw:
            t0 = int(sw.get("step", 45))
            dur = int(sw.get("dur", 26))
            lo = float(sw.get("lane_offset", 0.10))
            if step == t0 and not self._swap_init:
                ta = getattr(self.u, "target_target", None)
                others = getattr(self.u, "targets_not_true", [])
                if ta is not None and others:
                    self._swap_a = ta
                    self._swap_b = others[0]
                    self._pa0 = self._pose_xy(ta)
                    self._pb0 = self._pose_xy(others[0])
                    self._qa0 = self._pose_q(ta)
                    self._qb0 = self._pose_q(others[0])
                    self._swap_init = True
                    self.record["events"].append({"step": step, "event": "live_swap_start",
                                                  "a": self._pa0[:2].round(3).tolist(),
                                                  "b": self._pb0[:2].round(3).tolist(), "dur": dur})
                    self.log(f"  [inject] step {step}: live_swap start {self._pa0[:2].round(3).tolist()} <-> {self._pb0[:2].round(3).tolist()}")
            if self._swap_init and t0 <= step <= t0 + dur:
                s = float(np.clip((step - t0) / max(1, dur), 0.0, 1.0))
                u = 0.5 - 0.5 * np.cos(np.pi * s)
                d = self._pb0[:2] - self._pa0[:2]
                L = float(np.linalg.norm(d))
                perp = np.array([-d[1], d[0]]) / max(L, 1e-6)
                bump = np.sin(np.pi * s) * lo
                pa_xy = (1.0 - u) * self._pa0[:2] + u * self._pb0[:2] + bump * perp
                pb_xy = (1.0 - u) * self._pb0[:2] + u * self._pa0[:2] - bump * perp
                self._swap_a.set_pose(sapien.Pose(p=[float(pa_xy[0]), float(pa_xy[1]), float(self._pa0[2])], q=self._qa0.tolist()))
                self._swap_b.set_pose(sapien.Pose(p=[float(pb_xy[0]), float(pb_xy[1]), float(self._pb0[2])], q=self._qb0.tolist()))

        # 3. Forced grasp slip once after lift
        if self.spec.get("grasp_slip_once") and not self._slipped:
            cube = getattr(self.u, "target_cube", None)
            if cube is not None:
                p = self._pose_xy(cube)
                if p[2] > 0.095:
                    q = self._pose_q(cube)
                    drop_p = [float(p[0] + 0.03), float(p[1] - 0.02), 0.022]
                    cube.set_pose(sapien.Pose(p=drop_p, q=q.tolist()))
                    self._slipped = True
                    self.record["events"].append({"step": step, "event": "grasp_slip_once", "dropped_at": drop_p[:2]})
                    self.log(f"  [inject] step {step}: forced grasp slip -> cube dropped at {drop_p[:2]}")

    def _patch_rgb(self, rgb: np.ndarray) -> np.ndarray:
        kind = self.spec.get("rgb_perturb")
        if not kind or kind == "none":
            return rgb
        a = np.asarray(rgb, dtype=np.float64)
        if kind == "dim":
            return np.clip(a * 0.35, 0, 255).astype(np.uint8)
        if kind == "bright":
            return np.clip(a * 1.65 + 25.0, 0, 255).astype(np.uint8)
        if kind == "tint_warm":
            return np.clip(a * np.array([1.25, 0.85, 0.45]), 0, 255).astype(np.uint8)
        if kind == "tint_blue":
            return np.clip(a * np.array([0.45, 0.78, 1.35]), 0, 255).astype(np.uint8)
        if kind == "extreme_tint":
            # Heavy orange-pink cast + dim corners (stronger than light_static_color)
            H, W = a.shape[:2]
            v, u = np.mgrid[0:H, 0:W]
            g1 = np.exp(-((u - 90) ** 2 + (v - 110) ** 2) / (2.0 * 48 ** 2))
            g2 = np.exp(-((u - 175) ** 2 + (v - 140) ** 2) / (2.0 * 52 ** 2))
            gain = np.stack([0.32 + 1.35 * g1 + 0.9 * g2,
                             0.25 + 0.75 * g1 + 0.45 * g2,
                             0.42 + 0.35 * g1 + 1.25 * g2], axis=-1)
            return np.clip(a * gain, 0, 255).astype(np.uint8)
        if kind == "spot":
            H, W = a.shape[:2]
            v, u = np.mgrid[0:H, 0:W]
            gain = np.full((H, W), 0.35)
            for cu, cv, r in [(70, 90, 45), (185, 130, 50)]:
                gain += 1.45 * np.exp(-((u - cu) ** 2 + (v - cv) ** 2) / (2.0 * r * r))
            return np.clip(a * gain[..., None], 0, 255).astype(np.uint8)
        return rgb

    def patch(self, obs_dict: dict) -> dict:
        out = dict(obs_dict)
        if self.spec.get("rgb_perturb"):
            for k in ("front_rgb", "wrist_rgb"):
                if k in out and out[k] is not None:
                    out[k] = self._patch_rgb(out[k])
        sigma_mm = float(self.spec.get("depth_noise_mm", 0.0))
        if sigma_mm > 0 and "front_depth" in out and out["front_depth"] is not None:
            d = np.asarray(out["front_depth"], dtype=np.float64)
            scale = 1e-3 if np.nanmax(d) < 20.0 else 1.0
            noise = self.rng.normal(0.0, sigma_mm * scale, size=d.shape)
            out["front_depth"] = np.where(d > 0.05 * scale, d + noise, d).astype(out["front_depth"].dtype)
        return out


def make_injector(env, spec: dict, log=print):
    return VPOInjector(env, spec, log=log)
