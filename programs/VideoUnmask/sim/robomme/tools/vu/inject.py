"""Synthetic Plus-pattern & stress injector for original RoboMME VideoUnmask (tools/fake_plus).

Allowed to read original RoboMME env internals (`env.unwrapped`) to inject perturbations while keeping
the simulator evaluator consistent. Never imported by `tasks/vu_plus.py` at runtime.
"""
from __future__ import annotations

import numpy as np
import sapien


def _arr(x):
    if hasattr(x, "cpu"):
        x = x.cpu().numpy()
    return np.asarray(x, dtype=float)


class VideoUnmaskInjector:
    def __init__(self, env, spec: dict, log=print):
        self.env = env
        self.spec = dict(spec or {})
        self.log = log
        self.rng = np.random.default_rng(int(self.spec.get("seed", 0)))
        self.mode = self.spec.get("mode", "none")
        self.nudged = False
        self.record = {"spec": self.spec, "events": []}

        yy, xx = np.mgrid[0:256, 0:256]
        r1 = np.sqrt((xx - 90.0) ** 2 + (yy - 170.0) ** 2)
        r2 = np.sqrt((xx - 170.0) ** 2 + (yy - 190.0) ** 2)
        rings = ((np.sin(r1 * 0.45) > 0.45) | (np.sin(r2 * 0.40) > 0.50)).astype(float)
        self._ring_mask = rings[..., None]

    def _target_bin(self):
        u = self.env.unwrapped
        return getattr(u, "bin_0", None)

    def _other_bins(self, target):
        u = self.env.unwrapped
        return [b for b in getattr(u, "spawned_bins", []) if b is not target]

    def patch(self, obs_dict: dict):
        o = dict(obs_dict)
        mode = self.mode

        for key in ("front_rgb", "wrist_rgb"):
            if key not in o or o[key] is None:
                continue
            img = o[key].astype(np.float32)
            if mode == "dim":
                img = img * 0.35
            elif mode == "tint_warm":
                img = img * np.array([1.28, 0.95, 0.62], dtype=np.float32)
            elif mode == "tint_blue":
                img = img * np.array([0.65, 0.92, 1.30], dtype=np.float32)
            elif mode == "grey_bins":
                lum = img.mean(axis=-1, keepdims=True)
                bright = img.min(axis=-1, keepdims=True) > 140
                img = np.where(bright, 0.55 * lum, img)
            elif mode == "light_rings":
                img = img + self._ring_mask * np.array([95.0, 75.0, 45.0], dtype=np.float32)
            elif mode == "ambig_colour":
                # Heavy warm/desaturated cast in video frames to force low-saturation uncertainty -> ctx.compile()
                if True:
                    lum = img.mean(axis=-1, keepdims=True)
                    img = 0.94 * lum + 0.06 * img
            o[key] = np.clip(img, 0, 255).astype(np.uint8)

        if mode == "depth_noise":
            for key in ("front_depth", "wrist_depth"):
                if key in o and o[key] is not None:
                    d = o[key].astype(np.float32)
                    noise = self.rng.normal(0.0, 2.0, size=d.shape).astype(np.float32)
                    o[key] = np.clip(np.where(d > 0, d + noise, d), 0, 32000).astype(o[key].dtype)

        if mode == "occlude_front":
            tb = self._target_bin()
            if tb is not None and "front_rgb" in o and "front_depth" in o and "front_camera_extrinsic" in o:
                p = _arr(tb.pose.p).reshape(-1)[:3]
                E = _arr(o["front_camera_extrinsic"]).reshape(3, 4)
                cam = E[:, :3] @ p + E[:, 3]
                if cam[2] > 0.05:
                    u_c = int(round(128.0 + 128.0 * cam[0] / cam[2]))
                    v_c = int(round(128.0 + 128.0 * cam[1] / cam[2]))
                    u0, u1 = max(0, u_c - 18), min(256, u_c + 18)
                    v0, v1 = max(0, v_c - 18), min(256, 250)
                    rgb = o["front_rgb"].copy()
                    rgb[v0:v1, u0:u1] = [130, 134, 140]
                    o["front_rgb"] = rgb
                    dep = o["front_depth"].copy()
                    dep[v0:v1, u0:u1] = 280
                    o["front_depth"] = dep

        return o

    def _find_free_spot(self, p_xy, dist, avoid_xys):
        for ang in np.linspace(0, 2 * np.pi, 16, endpoint=False):
            cand = p_xy + dist * np.array([np.cos(ang), np.sin(ang)])
            if not (-0.22 <= cand[0] <= 0.18 and -0.26 <= cand[1] <= 0.26):
                continue
            if all(np.linalg.norm(cand - ox) > 0.095 for ox in avoid_xys):
                return cand
        return None

    def before_step(self, step: int):
        if self.mode in ("nudge_near", "nudge_far", "nudge_two") and not self.nudged and step == int(self.spec.get("at_step", 12)):
            tb = self._target_bin()
            if tb is not None:
                p = _arr(tb.pose.p).reshape(-1)[:3]
                q = _arr(tb.pose.q).reshape(-1)[:4]
                others = self._other_bins(tb)
                avoid = [_arr(b.pose.p).reshape(-1)[:2] for b in others]
                dist = 0.08 if self.mode == "nudge_near" else 0.16
                best_new = self._find_free_spot(p[:2], dist, avoid)
                if best_new is not None:
                    u = self.env.unwrapped
                    cube0 = getattr(u, "target_cube_0", None)
                    dx, dy = best_new[0] - p[0], best_new[1] - p[1]
                    tb.set_pose(sapien.Pose(p=[best_new[0], best_new[1], p[2]], q=q))
                    if cube0 is not None:
                        cp = _arr(cube0.pose.p).reshape(-1)[:3]
                        cq = _arr(cube0.pose.q).reshape(-1)[:4]
                        cube0.set_pose(sapien.Pose(p=[cp[0] + dx, cp[1] + dy, cp[2]], q=cq))
                    self.record["events"].append({
                        "step": step, "mode": self.mode, "bin": "bin_0",
                        "old_xy": [round(float(p[0]), 4), round(float(p[1]), 4)],
                        "new_xy": [round(float(best_new[0]), 4), round(float(best_new[1]), 4)],
                    })
                    if self.mode == "nudge_two" and others:
                        ob = others[0]
                        op = _arr(ob.pose.p).reshape(-1)[:3]
                        oq = _arr(ob.pose.q).reshape(-1)[:4]
                        avoid2 = [best_new] + [_arr(b.pose.p).reshape(-1)[:2] for b in others[1:]]
                        ob_new = self._find_free_spot(op[:2], 0.14, avoid2)
                        if ob_new is not None:
                            ob.set_pose(sapien.Pose(p=[ob_new[0], ob_new[1], op[2]], q=oq))
                            self.record["events"].append({
                                "step": step, "mode": self.mode, "bin": "other",
                                "old_xy": [round(float(op[0]), 4), round(float(op[1]), 4)],
                                "new_xy": [round(float(ob_new[0]), 4), round(float(ob_new[1]), 4)],
                            })
                    self.nudged = True
                    self.log(f"inject: {self.mode} at step {step}: {self.record['events']}")


def make(env, spec, log=print):
    return VideoUnmaskInjector(env, spec, log=log)
