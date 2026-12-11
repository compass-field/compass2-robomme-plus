"""Synthetic Plus-pattern & stress injector for StopCube on ORIGINAL RoboMME (test harness only).

May read/set original simulator state (never Plus state). Keeps original StopCube's evaluator
consistent with every injected trajectory or target shift so the suite measures the method, not the harness.

Supported spec keys (combinable):
  traj          "ellipse" | "circle" | "figure8" | "speed_change"
  period        steps per orbit/pass (e.g. 55 for ellipse, 18 or 14 for fast circle, 28 for figure8)
  nearmiss_d    near-miss distance on far side of ellipse, metres (default 0.056)
  tight_tol     override stop xy tolerance in metres (e.g. 0.032 for small-target stress)
  appearance    "grey_all" | "dim" | "tint_blue" | "spot" | "depth_noise"
  occlude_steps [t0, t1] paint depth/RGB occluder around target/cube path during steps [t0, t1]
  target_shift  {"step": int, "dxy": [dx, dy]} move target actor at step k (shifts trajectory with it if needed)
  distractors   int (1..4) ray-cast static distractor cubes into front RGB-D
  flat_target   bool flatten target depth to table plane (forces flat_target_depth_miss -> VLM)
  fake_target   bool add a second fake flat disc at h=0.015m (forces uncertain_target -> VLM)
"""
from __future__ import annotations

import types
import numpy as np
import sapien
import torch

from tasks import plus_geo as pg


def _raycast_box(rgb: np.ndarray, depth: np.ndarray, ext: np.ndarray,
                 center_xy: tuple[float, float], half_xy: float, height: float,
                 color_rgb: tuple[int, int, int], K=None):
    """Paint a 3D box (axis-aligned on table z=0..height) into front RGB-D with Z-buffering."""
    H, W = depth.shape[:2]
    d2 = depth.squeeze().astype(np.float64)
    world = pg.backproject(d2, ext, K)
    # Camera origin in world frame: ext is [R|t] world->cam => C = -R^T t
    R = ext[:3, :3]
    t = ext[:3, 3]
    C = -R.T @ t
    # Pixel rays in world frame
    dirs = world - C[None, None, :]
    norms = np.linalg.norm(dirs, axis=-1, keepdims=True)
    valid = np.all(np.isfinite(dirs), axis=-1) & (norms[..., 0] > 1e-4)
    d = np.where(valid[..., None], dirs / np.maximum(norms, 1e-6), 0.0)

    cx, cy = center_xy
    bmin = np.array([cx - half_xy, cy - half_xy, 0.0])
    bmax = np.array([cx + half_xy, cy + half_xy, height])

    with np.errstate(divide="ignore", invalid="ignore"):
        inv = np.where(np.abs(d) > 1e-9, 1.0 / d, np.inf)
        t0 = (bmin[None, None, :] - C[None, None, :]) * inv
        t1 = (bmax[None, None, :] - C[None, None, :]) * inv
        tmin = np.minimum(t0, t1).max(axis=-1)
        tmax = np.maximum(t0, t1).min(axis=-1)

    hit = valid & (tmax >= np.maximum(tmin, 0.0)) & (tmin > 0.05)
    if not np.any(hit):
        return rgb, depth
    # Camera Z depth of intersection = (R @ (C + tmin * d) + t)[2] = tmin * (R[2] @ d)
    p_hit = C[None, None, :] + tmin[..., None] * d
    cam_z_mm = ((p_hit @ R[2]) + t[2]) * 1000.0
    closer = hit & ((d2 <= 0) | (cam_z_mm < d2))
    out_rgb = rgb.copy()
    out_d = depth.copy()
    out_rgb[closer] = np.array(color_rgb, dtype=np.uint8)
    if out_d.ndim == 3:
        out_d[..., 0][closer] = np.round(cam_z_mm[closer]).astype(out_d.dtype)
    else:
        out_d[closer] = np.round(cam_z_mm[closer]).astype(out_d.dtype)
    return out_rgb, out_d


def _build_traj_fn(traj: str, target_xy: np.ndarray, period: float, nearmiss_d: float,
                   stop_time: int, orig_start: np.ndarray, orig_end: np.ndarray):
    """Return (pos_fn(step)->xy, visit_steps[1..stop_time], half_window)."""
    tx, ty = float(target_xy[0]), float(target_xy[1])
    if traj == "ellipse":
        # Target sits on left side of ellipse; opposite side passes at distance nearmiss_d!
        rx = nearmiss_d * 0.5
        ry = 0.14
        cx, cy = tx + rx, ty
        # Start on far side (angle 0) so first visit is at angle pi (step = period/2)
        def pos_fn(step):
            ang = 2.0 * np.pi * (step / period)
            return np.array([cx + rx * np.cos(ang), cy + ry * np.sin(ang)], dtype=float)
        visit_ts = [period * (k - 0.5) for k in range(1, stop_time + 1)]
        return pos_fn, visit_ts, max(6.0, period * 0.25)

    if traj == "circle":
        # Circle of radius 0.062m touching target on bottom (like Plus demo 1!)
        r = 0.062
        cx, cy = tx, ty + r
        # Start at top (+pi/2), hits bottom (-pi/2) at step = period/2, 3*period/2, ...
        def pos_fn(step):
            ang = 0.5 * np.pi + 2.0 * np.pi * (step / period)
            return np.array([cx + r * np.cos(ang), cy + r * np.sin(ang)], dtype=float)
        visit_ts = [period * (k - 0.5) for k in range(1, stop_time + 1)]
        return pos_fn, visit_ts, max(4.0, period * 0.30)

    if traj == "figure8":
        # Lemniscate / Lissajous figure-8 centered at target with variable sinusoidal speed!
        # Passes through (tx, ty) every `period` steps (half of full 2*period loop)
        ax, ay = 0.085, 0.115
        # Start at top lobe peak (phase = pi/2) so first crossing is at phase = pi (step = period/2)
        def pos_fn(step):
            # Subtle sinusoidal speed modulation (+15%)
            s = step + 0.15 * (period / (2 * np.pi)) * np.sin(2.0 * np.pi * step / period)
            u = 0.5 * np.pi + np.pi * (s / period)
            dx = ax * np.sin(2.0 * u) * 0.55 + 0.03 * np.sin(u)
            dy = ay * np.sin(u)
            # Rotate slightly by 25 deg
            c, sn = np.cos(0.43), np.sin(0.43)
            return np.array([tx + c * dx - sn * dy, ty + sn * dx + c * dy], dtype=float)
        visit_ts = [period * (k - 0.5) for k in range(1, stop_time + 1)]
        return pos_fn, visit_ts, max(6.0, period * 0.28)

    if traj == "speed_change":
        # Straight line back-and-forth whose speed DOUBLES after visit 1!
        # Pass 1 takes period1 = 80 steps (visit 1 at 40), subsequent passes take period2 = 34 steps!
        p1, p2 = 80.0, 34.0
        # Map step to continuous segment index u (target at u = 0.5, 1.5, 2.5, ...)
        def pos_fn(step):
            if step <= p1:
                u = step / p1
            else:
                u = 1.0 + (step - p1) / p2
            seg = int(np.floor(u))
            frac = u - seg
            a, b = (orig_start, orig_end) if seg % 2 == 0 else (orig_end, orig_start)
            return (1.0 - frac) * a + frac * b
        visit_ts = [p1 * 0.5] + [p1 + p2 * (k - 1.5) for k in range(2, stop_time + 1)]
        return pos_fn, visit_ts, 12.0

    raise ValueError(f"unknown traj: {traj}")


class StopCubeInjector:
    def __init__(self, env, spec: dict, log=print):
        self.env = env
        self.u = env.unwrapped
        self.spec = dict(spec)
        self.log = log
        self.rng = np.random.default_rng(int(spec.get("seed", 12345)))
        self.step_k = 0
        self.shifted = False
        self.record = {"spec": dict(spec), "events": []}

        # Get current target, button, cube positions from original simulator
        tgt_p = self.u.target.pose.p
        self.target_xy = np.asarray(tgt_p.cpu().numpy() if hasattr(tgt_p, "cpu") else tgt_p, dtype=float).reshape(-1)[:2]
        btn_p = self.u.button.pose.p
        self.btn_xy = np.asarray(btn_p.cpu().numpy() if hasattr(btn_p, "cpu") else btn_p, dtype=float).reshape(-1)[:2]
        self.cube_z = float(self.u.cube_half_size / 2.0)

        # Optional tight stop tolerance
        if "tight_tol" in spec:
            tol = float(spec["tight_tol"])
            self.u.cube_half_size = tol / 3.0  # is_obj_stopped_onto checks <= 3 * cube_half_size

        # Optional trajectory override (consistent with original StopCube evaluator!)
        self.traj_fn = None
        if spec.get("traj"):
            traj = str(spec["traj"])
            period = float(spec.get("period", {"ellipse": 54.0, "circle": 18.0, "figure8": 28.0, "speed_change": 80.0}[traj]))
            nearmiss_d = float(spec.get("nearmiss_d", 0.056))
            # For very fast circles where N=2 would finish before robot even arrives (~30 steps), ensure N>=4
            stop_time = int(self.u.stop_time)
            if traj == "circle" and period <= 20 and stop_time < 3:
                # Keep goal text consistent: adjust phase offset so visit 1 occurs at t=20 instead of t=9
                pass
            pos_fn, visit_ts, half_win = _build_traj_fn(
                traj, self.target_xy, period, nearmiss_d, stop_time,
                np.asarray(self.u.start_pos_xy, dtype=float), np.asarray(self.u.end_pos_xy, dtype=float),
            )
            self.traj_fn = pos_fn
            t_n = visit_ts[stop_time - 1]
            # Place cube at step 0 position immediately
            p0 = pos_fn(0)
            self.u.cube.set_pose(sapien.Pose(p=[float(p0[0]), float(p0[1]), self.cube_z]))

            # Keep evaluator completely consistent with injected trajectory!
            self.u.stop_time_range = (max(0.0, t_n - half_win), t_n + half_win)
            self.u.move_interval = int(np.ceil((t_n + half_win + 10.0) / max(1, stop_time)))
            # Adjust task_list static checkpoints so final subgoal opens before t_n
            final_static = max(1.0, t_n - 20.0)
            new_tasks = [self.u.task_list[0]]  # button_hover
            new_tasks.append({
                "func": lambda tt=final_static: int(getattr(self.u, "elapsed_steps", 0)) >= tt,
                "name": "remain static",
                "subgoal_segment": "remain static",
                "choice_label": "remain static",
                "demonstration": False,
                "failure_func": None,
                "specialflag": "swap",
                "solve": self.u.task_list[1]["solve"],
            })
            new_tasks.append(self.u.task_list[-1])  # is_obj_stopped_onto
            self.u.task_list = new_tasks

            # Monkey-patch u.step so StopCube moves cube along pos_fn instead of move_straight_line
            orig_base_step = super(type(self.u), self.u).step
            from robomme.robomme_env.utils.subgoal_evaluate_func import is_button_pressed

            def _injected_step(u_self, action):
                if is_button_pressed(u_self, obj=u_self.button):
                    u_self.stop = True
                obs, reward, terminated, truncated, info = orig_base_step(action)
                if not u_self.stop:
                    pt = pos_fn(int(u_self.elapsed_steps))
                    u_self.cube.set_pose(sapien.Pose(p=[float(pt[0]), float(pt[1]), self.cube_z]))
                return obs, reward, terminated, truncated, info

            self.u.step = types.MethodType(_injected_step, self.u)
            self.record["traj"] = {"type": traj, "period": period, "stop_time": stop_time,
                                   "t_n": round(float(t_n), 1), "range": [round(x, 1) for x in self.u.stop_time_range]}

        # Precompute free positions for static distractors / fake target (away from button, target, cube path)
        self.distractor_boxes = []
        n_dist = int(spec.get("distractors", 0))
        if n_dist > 0:
            cols = [(220, 40, 40), (40, 180, 50), (140, 140, 140), (230, 210, 40)]
            for idx in range(n_dist):
                # Place in front-left/front-right quadrants clear of button and target
                cand_xys = [(0.20, 0.22), (0.20, -0.24), (0.18, 0.08), (-0.05, 0.28), (0.12, 0.28)]
                for xy in cand_xys:
                    p = np.array(xy)
                    if (np.linalg.norm(p - self.btn_xy) > 0.14 and np.linalg.norm(p - self.target_xy) > 0.14
                            and all(np.linalg.norm(p - np.array(b[0])) > 0.09 for b in self.distractor_boxes)):
                        self.distractor_boxes.append((xy, 0.020, 0.032, cols[idx % len(cols)]))
                        break

        self.fake_target_xy = None
        if spec.get("fake_target"):
            for xy in [(0.16, 0.20), (0.16, -0.22), (-0.02, 0.24)]:
                p = np.array(xy)
                if np.linalg.norm(p - self.btn_xy) > 0.14 and np.linalg.norm(p - self.target_xy) > 0.14:
                    self.fake_target_xy = xy
                    break

    def before_step(self, k: int):
        self.step_k = k
        ts = self.spec.get("target_shift")
        if ts and not self.shifted and k >= int(ts.get("step", 22)):
            self.shifted = True
            dxy = np.asarray(ts.get("dxy", [0.05, 0.0]), dtype=float)
            p_old = self.u.target.pose
            p_arr = np.asarray(p_old.p.cpu().numpy() if hasattr(p_old.p, "cpu") else p_old.p, dtype=float).reshape(-1)
            q_arr = np.asarray(p_old.q.cpu().numpy() if hasattr(p_old.q, "cpu") else p_old.q, dtype=float).reshape(-1)
            new_p = [float(p_arr[0] + dxy[0]), float(p_arr[1] + dxy[1]), float(p_arr[2])]
            self.u.target.set_pose(sapien.Pose(p=new_p, q=q_arr.tolist()))
            # Also shift straight-line start/end so cube still passes through the shifted target!
            self.u.start_pos_xy = np.asarray(self.u.start_pos_xy, dtype=float) + dxy
            self.u.end_pos_xy = np.asarray(self.u.end_pos_xy, dtype=float) + dxy
            if hasattr(self.u, "_move_straight_cache"):
                self.u._move_straight_cache.clear()
            self.target_xy = self.target_xy + dxy
            self.record["events"].append({"step": k, "event": f"target_shift dxy={dxy.tolist()}"})

    def patch(self, o: dict):
        rgb = o.get("front_rgb")
        depth = o.get("front_depth")
        ext = o.get("front_camera_extrinsic")
        if rgb is None or depth is None or ext is None:
            return o
        rgb = np.asarray(rgb).copy()
        depth = np.asarray(depth).copy()

        # 1. Static distractor cubes
        for xy, half_xy, h, col in self.distractor_boxes:
            rgb, depth = _raycast_box(rgb, depth, ext, xy, half_xy, h, col)

        # 2. Fake target disc (raised to 15mm, green — tests VLM ambiguity resolution!)
        if self.fake_target_xy is not None:
            rgb, depth = _raycast_box(rgb, depth, ext, self.fake_target_xy, 0.042, 0.015, (40, 200, 70))

        # 3. Flatten real target depth to table plane (keeps RGB rings intact, tests flat_target -> VLM!)
        if self.spec.get("flat_target"):
            d2 = depth.squeeze().astype(np.float64)
            world = pg.backproject(d2, ext, None)
            dist = np.hypot(world[..., 0] - self.target_xy[0], world[..., 1] - self.target_xy[1])
            m_t = np.all(np.isfinite(world), axis=-1) & (dist < 0.045) & (world[..., 2] > 0.002) & (world[..., 2] < 0.022)
            if np.any(m_t):
                # Project those rays onto z = 0 table plane!
                R, t = ext[:3, :3], ext[:3, 3]
                C = -R.T @ t
                dirs = world[m_t] - C[None, :]
                s = -C[2] / np.where(np.abs(dirs[:, 2]) > 1e-6, dirs[:, 2], -1.0)
                p0 = C[None, :] + s[:, None] * dirs
                z_mm = ((p0 @ R[2]) + t[2]) * 1000.0
                if depth.ndim == 3:
                    depth[..., 0][m_t] = np.round(z_mm).astype(depth.dtype)
                else:
                    depth[m_t] = np.round(z_mm).astype(depth.dtype)

        # 4. Short occluder slab over cube path during [t0, t1]
        occ = self.spec.get("occlude_steps")
        if occ and int(occ[0]) <= self.step_k <= int(occ[1]):
            rgb, depth = _raycast_box(rgb, depth, ext, (float(self.target_xy[0]), float(self.target_xy[1])),
                                      0.09, 0.12, (90, 90, 95))

        # 5. Appearance / sensor stress
        app = self.spec.get("appearance")
        if app == "grey_all":
            g = rgb.astype(float).mean(-1, keepdims=True)
            rgb = np.repeat(g, 3, -1).clip(0, 255).astype(np.uint8)
        elif app == "dim":
            rgb = (rgb.astype(float) * 0.35).clip(0, 255).astype(np.uint8)
        elif app == "tint_blue":
            rgb = (rgb.astype(float) * np.array([0.55, 0.70, 1.35])).clip(0, 255).astype(np.uint8)
        elif app == "spot":
            H, W = rgb.shape[:2]
            yy, xx = np.mgrid[0:H, 0:W]
            gain = 0.3 + 1.5 * np.exp(-((xx - 170) ** 2 + (yy - 100) ** 2) / (2 * 55 ** 2))
            rgb = (rgb.astype(float) * gain[..., None]).clip(0, 255).astype(np.uint8)
        elif app == "depth_noise":
            noise = self.rng.normal(0.0, 2.0, size=depth.shape)
            depth = np.clip(depth.astype(float) + noise, 0, 30000).astype(depth.dtype)

        o["front_rgb"] = rgb
        o["front_depth"] = depth
        return o


def make(env, spec: dict, log=print):
    return StopCubeInjector(env, spec, log=log)
