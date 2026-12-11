"""Original-RoboMME injection harness for MoveCube (M5 stress & scene-change suites).

Reads/sets ORIGINAL RoboMME state via `env.unwrapped` (test harness only; the method never reads it).
"""
from __future__ import annotations

import numpy as np
import sapien


def _actor_p(actor):
    p = actor.pose.p
    if hasattr(p, "detach"):
        p = p.detach().cpu().numpy()
    return np.asarray(p, dtype=float).reshape(-1)[:3]


def _actor_q(actor):
    q = actor.pose.q
    if hasattr(q, "detach"):
        q = q.detach().cpu().numpy()
    return np.asarray(q, dtype=float).reshape(-1)[:4]


def _paint_box_rgbd(rgb, depth, ext, box_xy, box_size, box_z, color_rgb):
    """Project a synthetic 3D box onto front_rgb and front_depth (in mm) for distractor testing."""
    K = np.array([[128.0, 0.0, 128.0], [0.0, 128.0, 128.0], [0.0, 0.0, 1.0]])
    xs = np.linspace(box_xy[0] - box_size[0] * 0.5, box_xy[0] + box_size[0] * 0.5, 18)
    ys = np.linspace(box_xy[1] - box_size[1] * 0.5, box_xy[1] + box_size[1] * 0.5, 18)
    X, Y = np.meshgrid(xs, ys)
    pts = np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, box_z)])
    E = np.asarray(ext, dtype=float)
    cam = pts @ E[:, :3].T + E[:, 3]
    valid = cam[:, 2] > 0.05
    cam = cam[valid]
    u = np.round(K[0, 0] * cam[:, 0] / cam[:, 2] + K[0, 2]).astype(int)
    v = np.round(K[1, 1] * cam[:, 1] / cam[:, 2] + K[1, 2]).astype(int)
    H, W = rgb.shape[:2]
    ok = (u >= 1) & (u < W - 1) & (v >= 1) & (v < H - 1)
    u, v, zmm = u[ok], v[ok], (cam[ok, 2] * 1000.0)
    is_mm = float(np.nanmax(depth)) > 20.0
    for ui, vi, zi in zip(u, v, zmm):
        dval = zi if is_mm else zi / 1000.0
        for du in (-1, 0, 1):
            for dv in (-1, 0, 1):
                rgb[vi + dv, ui + du] = color_rgb
                cur = depth[vi + dv, ui + du]
                if np.isfinite(cur):
                    depth[vi + dv, ui + du] = min(float(cur), float(dval))


class MoveCubeInjector:
    def __init__(self, env, spec: dict, log=print):
        self.env = env
        self.u = env.unwrapped
        self.spec = dict(spec)
        self.log = log
        self.k = 0
        self.did_shift = False
        self.record = {"spec": self.spec, "events": []}
        self.rng = np.random.default_rng(int(spec.get("seed", 42)))

    def before_step(self, k: int):
        self.k = k
        kind = self.spec.get("kind", "none")
        at_step = int(self.spec.get("at_step", 24))
        if self.did_shift or k != at_step:
            return
        dx = float(self.spec.get("dx", 0.06))
        dy = float(self.spec.get("dy", 0.07))
        if kind in ("move_cube", "combined"):
            p = _actor_p(self.u.cube)
            q = _actor_q(self.u.cube)
            np_p = np.array([np.clip(p[0] + dx, -0.22, 0.15), np.clip(p[1] + dy, -0.22, 0.22), p[2]])
            self.u.cube.set_pose(sapien.Pose(p=np_p.tolist(), q=q.tolist()))
            self.record["events"].append({"step": k, "moved": "cube", "from": p.round(3).tolist(), "to": np_p.round(3).tolist()})
            self.log(f"[inject] step {k}: moved cube {p.round(3).tolist()} -> {np_p.round(3).tolist()}")
            self.did_shift = True
        if kind in ("move_target", "combined_target"):
            p = _actor_p(self.u.goal_site)
            q = _actor_q(self.u.goal_site)
            np_p = np.array([np.clip(p[0] + dx, -0.22, 0.15), np.clip(p[1] + dy, -0.22, 0.22), p[2]])
            self.u.goal_site.set_pose(sapien.Pose(p=np_p.tolist(), q=q.tolist()))
            self.record["events"].append({"step": k, "moved": "goal_site", "from": p.round(3).tolist(), "to": np_p.round(3).tolist()})
            self.log(f"[inject] step {k}: moved goal_site {p.round(3).tolist()} -> {np_p.round(3).tolist()}")
            self.did_shift = True
        if kind == "move_peg" and hasattr(self.u, "peg"):
            p = _actor_p(self.u.peg)
            q = _actor_q(self.u.peg)
            np_p = np.array([np.clip(p[0] + dx, -0.25, 0.15), np.clip(p[1] + dy, -0.25, 0.25), p[2]])
            self.u.peg.set_pose(sapien.Pose(p=np_p.tolist(), q=q.tolist()))
            self.record["events"].append({"step": k, "moved": "peg", "from": p.round(3).tolist(), "to": np_p.round(3).tolist()})
            self.log(f"[inject] step {k}: moved peg {p.round(3).tolist()} -> {np_p.round(3).tolist()}")
            self.did_shift = True

    def patch(self, o: dict):
        kind = self.spec.get("kind", "none")
        appear = self.spec.get("appear", kind)
        for cam_key in ("front_rgb", "wrist_rgb"):
            if cam_key not in o or o[cam_key] is None:
                continue
            im = o[cam_key].astype(np.float32)
            if appear == "dim":
                im = im * 0.45
            elif appear == "tint_warm":
                im = im * np.array([1.25, 0.98, 0.72])
            elif appear == "tint_blue":
                im = im * np.array([0.72, 0.92, 1.30])
            elif appear == "grey":
                g = 0.299 * im[..., 0] + 0.587 * im[..., 1] + 0.114 * im[..., 2]
                im = np.stack([g, g, g], axis=-1)
            o[cam_key] = np.clip(im, 0, 255).astype(np.uint8)

        if appear == "depth_noise" and "front_depth" in o and o["front_depth"] is not None:
            d = o["front_depth"].astype(np.float32)
            sigma = 2.5 if float(np.nanmax(d)) > 20.0 else 0.0025
            o["front_depth"] = np.clip(d + self.rng.normal(0.0, sigma, size=d.shape), 0, 10000).astype(o["front_depth"].dtype)

        if kind == "occlude" and self.spec.get("t0", 12) <= self.k <= self.spec.get("t1", 32):
            if "front_rgb" in o and "front_camera_extrinsic" in o:
                # Project cube and cover a small 28x28 patch over it
                p = _actor_p(self.u.cube)
                E = np.asarray(o["front_camera_extrinsic"], dtype=float)
                cam = E[:, :3] @ p + E[:, 3]
                if cam[2] > 0.05:
                    u = int(round(128.0 * cam[0] / cam[2] + 128.0))
                    v = int(round(128.0 * cam[1] / cam[2] + 128.0))
                    u0, u1 = max(0, u - 14), min(256, u + 14)
                    v0, v1 = max(0, v - 14), min(256, v + 14)
                    o["front_rgb"][v0:v1, u0:u1] = [135, 95, 65]
                    if "front_depth" in o:
                        is_mm = float(np.nanmax(o["front_depth"])) > 20.0
                        o["front_depth"][v0:v1, u0:u1] = 250 if is_mm else 0.25

        if kind in ("distractors", "combined") and "front_rgb" in o and "front_depth" in o and "front_camera_extrinsic" in o:
            rgb = o["front_rgb"].copy()
            dep = o["front_depth"].copy()
            ext = o["front_camera_extrinsic"]
            # Paint two synthetic distractor sticks far from cube/target/peg
            cxy = _actor_p(self.u.cube)[:2]
            txy = _actor_p(self.u.goal_site)[:2]
            pxy = _actor_p(self.u.peg)[:2] if hasattr(self.u, "peg") else np.array([9.0, 9.0])
            for d_xy, d_sz, d_col in [
                ([-0.26, -0.26], [0.16, 0.03], [60, 170, 175]),
                ([-0.26, +0.26], [0.18, 0.03], [210, 150, 110]),
            ]:
                if all(np.linalg.norm(np.array(d_xy) - p) > 0.11 for p in (cxy, txy, pxy)):
                    _paint_box_rgbd(rgb, dep, ext, d_xy, d_sz, 0.025, d_col)
            o["front_rgb"] = rgb
            o["front_depth"] = dep

        return o


def make(env, spec: dict, log=print):
    return MoveCubeInjector(env, spec, log)
