"""Gate B Adversarial Multi-Factor Injector for BinFill on original RoboMME (offline test harness only)."""
from __future__ import annotations

import numpy as np


class BinFillInjector:
    """Injects Plus-like and strictly-harder perturbations into original RoboMME BinFill episodes.

    Supported spec keys:
      - dim: float (e.g. 0.35 -> multiply RGB by 0.35)
      - tint: list[float] (3 RGB multipliers, e.g. [1.3, 0.9, 0.55])
      - color_cast_local: bool (strong warm+dark cast only on table/cubes so robot white balance is fooled -> tests VLM!)
      - depth_noise_mm: float (additive Gaussian depth noise in mm)
      - conveyor_vy: float (m/step, e.g. 0.0025 medium, 0.0032 hard, 0.0045 extreme, -0.0032 reverse!)
      - conveyor_visual: bool (paint a grey striped belt under moving cubes in RGB)
      - far_fixtures: bool (relocate bin/button to far corners like Plus medium/hard)
      - shift_bin_xy: list[float] (explicit [x, y] for bin)
      - shift_button_xy: list[float] (explicit [x, y] for button)
      - vlm_off: bool (record marker; actual flag set via COMPASS_VARIANT=vlm_off)
    """

    def __init__(self, env, spec: dict, log=print):
        self.env = env
        self.u = env.unwrapped
        self.spec = dict(spec or {})
        self.log = log
        self.rng = np.random.default_rng(int(self.spec.get("rng_seed", 42)))
        self.record = {"spec": self.spec, "wrapped_cubes": 0, "steps_injected": 0}
        self._apply_reset_injections()

    def _set_actor_xy(self, actor, xy, z=None):
        import sapien
        import torch
        p = actor.pose.p[0].detach().cpu().numpy().copy()
        q = actor.pose.q[0].detach().cpu().numpy().copy()
        p[0], p[1] = float(xy[0]), float(xy[1])
        if z is not None:
            p[2] = float(z)
        with torch.no_grad():
            actor.set_pose(sapien.Pose(p=p, q=q))

    def _apply_reset_injections(self):
        # 1. Relocate bin / button if requested (keeps original evaluator consistent!)
        if self.spec.get("far_fixtures"):
            # Place bin and button behind the central conveyor band [-0.16..+0.13]
            bin_xy = self.spec.get("shift_bin_xy", [-0.33, 0.30])
            btn_xy = self.spec.get("shift_button_xy", [-0.28, -0.10])
            if hasattr(self.u, "board_with_hole"):
                self._set_actor_xy(self.u.board_with_hole, bin_xy)
            if hasattr(self.u, "button"):
                self._set_actor_xy(self.u.button, btn_xy)
            self.record["bin_relocated"] = bin_xy
            self.record["button_relocated"] = btn_xy
        else:
            if "shift_bin_xy" in self.spec and hasattr(self.u, "board_with_hole"):
                self._set_actor_xy(self.u.board_with_hole, self.spec["shift_bin_xy"])
            if "shift_button_xy" in self.spec and hasattr(self.u, "button"):
                self._set_actor_xy(self.u.button, self.spec["shift_button_xy"])

        # 2. If conveyor mode is enabled, arrange cubes neatly inside the belt x-band [-0.14, +0.12]
        #    so they don't collide with the bin/button behind the belt
        vy = float(self.spec.get("conveyor_vy", 0.0))
        if abs(vy) > 1e-6 and hasattr(self.u, "all_cubes"):
            import sapien
            import torch
            bin_p = self.u.board_with_hole.pose.p[0].detach().cpu().numpy()[:2]
            btn_p = self.u.button.pose.p[0].detach().cpu().numpy()[:2]
            # If bin or button is inside the belt band, push them safely behind the belt
            if -0.18 <= bin_p[0] <= 0.16:
                self._set_actor_xy(self.u.board_with_hole, [-0.26, -0.02])
                bin_p = np.array([-0.26, -0.02])
            if -0.18 <= btn_p[0] <= 0.16 or np.linalg.norm(btn_p - bin_p) < 0.14:
                btn_new = [-0.34, 0.28] if bin_p[1] < 0.10 else [-0.34, -0.26]
                self._set_actor_xy(self.u.button, btn_new)
                btn_p = np.array(btn_new)
            self.record["conveyor_bin_xy"] = bin_p.tolist()
            self.record["conveyor_btn_xy"] = btn_p.tolist()

            # Disable original dynamic teleport if conveyor is moving cubes continuously
            self.u.dynamic = False
            n_c = len(self.u.all_cubes)
            ys = np.linspace(-0.28, 0.24, max(1, n_c))
            for idx, cube in enumerate(self.u.all_cubes):
                cx = float(self.rng.uniform(-0.12, 0.10))
                cy = float(ys[idx])
                q = cube.pose.q[0].detach().cpu().numpy().copy()
                with torch.no_grad():
                    cube.set_pose(sapien.Pose(p=[cx, cy, 0.02], q=q))
                    cube.set_linear_velocity(torch.zeros((1, 3), device=self.u.device))
                    cube.set_angular_velocity(torch.zeros((1, 3), device=self.u.device))

    def before_step(self, k: int):
        vy = float(self.spec.get("conveyor_vy", 0.0))
        if abs(vy) <= 1e-6 or not hasattr(self.u, "all_cubes"):
            return
        import sapien
        import torch
        self.record["steps_injected"] += 1
        y_min, y_max = -0.30, 0.30
        for cube in self.u.all_cubes:
            p = cube.pose.p[0].detach().cpu().numpy().copy()
            # Skip deleted cubes (p=[10,10,0]) or lifted/grasped cubes
            if abs(p[0]) > 2.0 or p[2] > 0.045:
                continue
            try:
                if bool(self.u.agent.is_grasping(cube).item()):
                    continue
            except Exception:
                pass
            # Also don't slide if TCP is literally gripping around it with closed fingers
            tcp = self.u.agent.tcp.pose.p[0].detach().cpu().numpy()
            if np.linalg.norm(tcp[:2] - p[:2]) < 0.03 and tcp[2] < 0.045:
                # Let gripper physics grip it cleanly while still moving gently
                pass
            p[1] += vy
            if vy > 0 and p[1] > y_max:
                p[1] = y_min
                p[0] = float(np.clip(self.rng.uniform(-0.12, 0.10), -0.14, 0.12))
                self.record["wrapped_cubes"] += 1
            elif vy < 0 and p[1] < y_min:
                p[1] = y_max
                p[0] = float(np.clip(self.rng.uniform(-0.12, 0.10), -0.14, 0.12))
                self.record["wrapped_cubes"] += 1
            q = cube.pose.q[0].detach().cpu().numpy().copy()
            with torch.no_grad():
                cube.set_pose(sapien.Pose(p=p, q=q))
                cube.set_linear_velocity(torch.zeros((1, 3), device=self.u.device))

    def _patch_rgb(self, rgb: np.ndarray) -> np.ndarray:
        x = rgb.astype(np.float32)
        if "dim" in self.spec:
            x = x * float(self.spec["dim"])
        if "tint" in self.spec:
            g = np.asarray(self.spec["tint"], dtype=np.float32).reshape(1, 1, 3)
            x = x * g
        if self.spec.get("color_cast_local"):
            # Severe warm/olive cast on lower/table area only (fools global white balance, needs VLM!)
            H = x.shape[0]
            mask = np.zeros((H, 1, 1), dtype=np.float32)
            mask[int(H * 0.22):] = 1.0
            cast = np.array([1.35, 0.72, 0.35], dtype=np.float32).reshape(1, 1, 3)
            x = x * (1.0 - mask) + (x * cast) * mask
        return np.clip(x, 0, 255).astype(np.uint8)

    def patch(self, obs: dict) -> dict:
        out = dict(obs)
        if any(k in self.spec for k in ("dim", "tint", "color_cast_local")):
            if "front_rgb" in out:
                out["front_rgb"] = self._patch_rgb(out["front_rgb"])
            if "wrist_rgb" in out:
                out["wrist_rgb"] = self._patch_rgb(out["wrist_rgb"])
        noise_mm = float(self.spec.get("depth_noise_mm", 0.0))
        if noise_mm > 0:
            for dk in ("front_depth", "wrist_depth"):
                if dk in out:
                    d = out[dk].astype(np.float32)
                    nz = d > 0
                    scale = 1.0 if float(np.median(d[nz])) > 20.0 else 0.001
                    n = self.rng.normal(0.0, noise_mm * scale, size=d.shape).astype(np.float32)
                    d[nz] = np.maximum(1.0 * scale, d[nz] + n[nz])
                    out[dk] = d.astype(out[dk].dtype)
        return out


def make(env, spec: dict, log=print):
    return BinFillInjector(env, spec, log=log)
