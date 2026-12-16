"""Adversarial multi-factor injector for PatternLock on original RoboMME (Gate B offline testing only).

Supported spec keys (all combinable for multi-factor stress episodes):
  grid_scale      float (e.g. 0.80..1.25): scale EXEC grid around node 0 after reset
  grid_rot_deg    float (e.g. -25..+25): rotate EXEC grid around node 0 after reset
  mid_shift_step  int: step at which to shift remaining buttons (tests GridStaticPremise)
  mid_shift_xy    [dx, dy]: shift amount in metres
  light           "dim" | "warm" | "blue" | "grey" | "bright"
  depth_noise_mm  float (e.g. 3.0..5.0): Gaussian depth noise on front & wrist depth
  drop_red_demo   bool: suppress red highlights during conditioning video frames (VLM ablation)
  fake_red_demo   bool: inject a spurious red flash on a non-target node during video (VLM ablation)
  occlude_nodes   int: paint synthetic occlusion boxes over K random non-target nodes at reset
"""
from __future__ import annotations

import math
import numpy as np
import sapien


class PatternLockInjector:
    def __init__(self, env, spec: dict, log=print):
        self.env = env
        self.u = env.unwrapped
        self.spec = dict(spec or {})
        self.log = log
        self.rng = np.random.default_rng(int(self.spec.get("seed", 12345)))
        self.step_k = 0
        self.shifted = False
        self.in_exec = False
        self.record = {"spec": self.spec, "applied": []}

        # Apply EXEC grid scale & rotation immediately after reset (keeping node 0 fixed so original
        # RoboMME evaluator's achieved_list / start position stays 100% physically consistent!).
        scale = float(self.spec.get("grid_scale", 1.0))
        rot_deg = float(self.spec.get("grid_rot_deg", 0.0))
        if abs(scale - 1.0) > 1e-4 or abs(rot_deg) > 1e-4:
            self._transform_grid(scale, rot_deg)
            self.record["applied"].append(f"grid_transform(scale={scale},rot={rot_deg})")

        self._occ_boxes = []
        n_occ = int(self.spec.get("occlude_nodes", 0))
        if n_occ > 0:
            for _ in range(n_occ):
                u0 = int(self.rng.integers(75, 175))
                v0 = int(self.rng.integers(55, 130))
                self._occ_boxes.append((u0, v0, u0 + 18, v0 + 18))
            self.record["applied"].append(f"occlude_nodes({n_occ})")

    def _transform_grid(self, scale: float, rot_deg: float):
        buttons = getattr(self.u, "buttons_grid", None)
        sel = getattr(self.u, "selected_buttons", None)
        if not buttons or not sel:
            return
        p0 = np.asarray(sel[0].pose.p[0].cpu().numpy() if hasattr(sel[0].pose.p, "cpu") else sel[0].pose.p[0], dtype=float)
        th = math.radians(rot_deg)
        c, s = math.cos(th), math.sin(th)
        Rm = np.array([[c, -s], [s, c]], dtype=float)
        for b in buttons:
            p = np.asarray(b.pose.p[0].cpu().numpy() if hasattr(b.pose.p, "cpu") else b.pose.p[0], dtype=float)
            q = np.asarray(b.pose.q[0].cpu().numpy() if hasattr(b.pose.q, "cpu") else b.pose.q[0], dtype=float)
            dxy = scale * (Rm @ (p[:2] - p0[:2]))
            np_xy = p0[:2] + dxy
            # Clamp safely inside reachable tabletop workspace
            np_xy[0] = float(np.clip(np_xy[0], -0.40, 0.24))
            np_xy[1] = float(np.clip(np_xy[1], -0.38, 0.38))
            b.set_pose(sapien.Pose(p=[np_xy[0], np_xy[1], float(p[2])], q=q.tolist()))
        # Step rendering once with zero physics change so reset observation sees updated button poses?
        # FakePlusSim calls make() right before building reset packet; update scene render so next render matches!
        if hasattr(self.u, "scene") and hasattr(self.u.scene, "update_render"):
            self.u.scene.update_render()

    def before_step(self, k: int):
        self.in_exec = True
        self.step_k = k
        ms = self.spec.get("mid_shift_step")
        if ms is not None and not self.shifted and k >= int(ms):
            dxy = np.asarray(self.spec.get("mid_shift_xy", [0.025, -0.025]), dtype=float)
            buttons = getattr(self.u, "buttons_grid", None) or []
            for b in buttons:
                p = np.asarray(b.pose.p[0].cpu().numpy() if hasattr(b.pose.p, "cpu") else b.pose.p[0], dtype=float)
                q = np.asarray(b.pose.q[0].cpu().numpy() if hasattr(b.pose.q, "cpu") else b.pose.q[0], dtype=float)
                b.set_pose(sapien.Pose(p=[float(p[0] + dxy[0]), float(p[1] + dxy[1]), float(p[2])], q=q.tolist()))
            self.shifted = True
            self.record["applied"].append(f"mid_shift@step{k}({dxy.tolist()})")

    def _apply_light(self, rgb: np.ndarray) -> np.ndarray:
        mode = self.spec.get("light")
        if not mode:
            return rgb
        a = rgb.astype(np.float32)
        if mode == "dim":
            a *= 0.35
        elif mode == "bright":
            a = a * 1.45 + 35.0
        elif mode == "warm":
            a[..., 0] *= 1.25; a[..., 1] *= 0.92; a[..., 2] *= 0.62
        elif mode == "blue":
            a[..., 0] *= 0.58; a[..., 1] *= 0.92; a[..., 2] *= 1.38
        elif mode == "grey":
            g = a.mean(axis=-1, keepdims=True)
            a = np.repeat(g, 3, axis=-1)
        return np.clip(a, 0, 255).astype(np.uint8)

    def patch(self, obs: dict) -> dict:
        out = dict(obs)
        # Note: if grid was transformed AFTER env.reset(), obs["front_depth"] / ["front_rgb"] of the
        # reset frame stored inside FakePlusSim.hist[-1] was captured BEFORE make() ran!
        # Re-render the current live sensor images for the reset execution packet (k == -1) if transformed!
        is_reset_packet = (not self.in_exec) and (not getattr(self, "_seen_reset_once", False))
        if is_reset_packet:
            self._seen_reset_once = True
        is_demo_frame = (not self.in_exec) and (not is_reset_packet)
        if is_reset_packet and ("grid_scale" in self.spec or "grid_rot_deg" in self.spec):
            if True:
                try:
                    raw = self.u.get_obs()
                    sd = raw.get("sensor_data", {})
                    if "base_camera" in sd:
                        fr = sd["base_camera"]["rgb"][0].cpu().numpy()
                        fd = sd["base_camera"]["depth"][0].cpu().numpy()
                        out["front_rgb"] = np.asarray(fr[..., :3], dtype=np.uint8)
                        out["front_depth"] = np.asarray(fd, dtype=np.int16)
                except Exception as exc:  # noqa: BLE001
                    self.log(f"inject re-render warning: {exc!r}")

        # Apply lighting variation
        for key in ("front_rgb", "wrist_rgb"):
            if key in out and out[key] is not None:
                out[key] = self._apply_light(out[key])

        # Suppress red highlights on conditioning video frames (for VLM-on vs VLM-off ablation!)
        if self.spec.get("drop_red_demo") and is_demo_frame and "front_rgb" in out and out["front_rgb"] is not None:
            fr = out["front_rgb"].copy().astype(np.float32)
            red = fr[..., 0] - np.maximum(fr[..., 1], fr[..., 2])
            mask = red > 60.0
            if mask.any():
                g = 0.5 * (fr[..., 1] + fr[..., 2])
                fr[mask, 0] = np.clip(g[mask] + 15.0, 0, 255)
            out["front_rgb"] = fr.astype(np.uint8)

        # Corrupt DEMO eef_state (simulates tilted/shifted demo tool -> kinematic decoder fails, VLM rescues!)
        if self.spec.get("corrupt_eef_demo") and is_demo_frame and "eef_state" in out and out["eef_state"] is not None:
            e = np.asarray(out["eef_state"], dtype=float).copy()
            e[:2] += np.array([0.055, -0.045])
            out["eef_state"] = e

        # Depth noise
        sigma = float(self.spec.get("depth_noise_mm", 0.0))
        if sigma > 0.0:
            for key in ("front_depth", "wrist_depth"):
                if key in out and out[key] is not None:
                    d = np.asarray(out[key], dtype=np.float64)
                    noise = self.rng.normal(0.0, sigma, size=d.shape)
                    out[key] = np.where(d > 10.0, np.clip(d + noise, 15.0, 30000.0), d).astype(out[key].dtype)

        # Synthetic occlusion patches at reset (tests lattice interpolation)
        if self._occ_boxes and is_reset_packet and "front_depth" in out and out["front_depth"] is not None:
            d = np.asarray(out["front_depth"]).copy()
            for u0, v0, u1, v1 in self._occ_boxes:
                d[v0:v1, u0:u1] = 0
            out["front_depth"] = d

        return out


def make(env, spec: dict, log=print):
    return PatternLockInjector(env, spec, log=log)
