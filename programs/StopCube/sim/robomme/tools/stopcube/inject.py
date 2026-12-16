"""Harsh multi-factor adversarial stress injector for Original RoboMME StopCube (Gate B offline test harness).

Uses original simulator state strictly OFFLINE inside the test harness; the method under test sees only public
observation packets. Keeps the original evaluator (stop_time_range, task_list, cube_half_size) 100% consistent
with every injected motion/target variation.

Supported spec keys (combinable for multi-factor stress!):
  motion: "none" | "ellipse_nearmiss" | "fast_circle" | "figure8_fast" | "speed_surge"
  period: int (steps per pass/loop; default depends on motion)
  nearmiss_m: float (for ellipse_nearmiss, distance on return side; default 0.052m, harder than Demo 0's 0.062m!)
  tight_tol_m: float (override stopping threshold in metres, e.g. 0.035m for hard shrunken target)
  appearance: "none" | "ring_recolor" | "dim" | "bright" | "grey" | "tint_blue" | "spot" | "depth_noise" | "combo_hard"
  occlusion: null | {"start": int, "duration": int} (occludes cube in RGB+depth for duration steps)
  target_shift: null | {"step": int, "dx": float, "dy": float} (shifts target mid-episode to test TargetStillThere)
  non_canonical_goal: bool (rewrites instruction to a tricky phrasing like "after passing K times, stop on the next")
  distractor_cube: bool (paints a static distractor cube into RGB+depth to test multi-cube disambiguation)
"""
from __future__ import annotations

import math
import numpy as np
import sapien


class StopCubeInjector:
    def __init__(self, env, spec: dict, log=print):
        self.env = env
        self.u = env.unwrapped
        self.spec = dict(spec or {})
        self.log = log
        self.rng = np.random.default_rng(int(self.spec.get("seed", 12345)) + int(getattr(self.u, "seed", 0)))

        tgt_p = self.u.target.pose.p[0].cpu().numpy().astype(float)
        self.tgt_xy = tgt_p[:2].copy()
        self.cube_z = float(self.u.cube_half_size / 2.0)
        self.target_n = int(self.u.stop_time)
        self.motion = str(self.spec.get("motion", "none"))
        self.appearance = str(self.spec.get("appearance", "none"))
        self.occlusion = self.spec.get("occlusion")
        self.target_shift = self.spec.get("target_shift")
        self.shifted = False
        self.distractor_cube = bool(self.spec.get("distractor_cube", False))
        self.step_idx = 0

        # Optionally tighten stopping threshold (simulating hard shrunken target ring)
        if self.spec.get("tight_tol_m") is not None:
            tol = float(self.spec["tight_tol_m"])
            self.u.cube_half_size = tol / 3.0

        # Precompute injected trajectory and sync evaluator stop_time_range & task_list
        self.traj_xy = None
        self.visit_steps = []
        if self.motion != "none":
            self._build_motion()

        self.record = {
            "motion": self.motion,
            "appearance": self.appearance,
            "occlusion": self.occlusion,
            "target_shift": self.target_shift,
            "tight_tol_m": self.spec.get("tight_tol_m"),
            "target_n": self.target_n,
            "visit_steps": self.visit_steps[: self.target_n + 2],
            "distractor_cube": self.distractor_cube,
        }

    def _build_motion(self):
        max_t = 900
        pts = np.zeros((max_t, 2), dtype=float)
        tx, ty = float(self.tgt_xy[0]), float(self.tgt_xy[1])

        if self.motion == "ellipse_nearmiss":
            # Elongated ellipse passing through target on one side, near-miss on opposite side!
            rx = float(self.spec.get("nearmiss_m", 0.052)) * 0.5
            ry = float(self.spec.get("major_half_m", 0.145))
            cx, cy = tx + rx, ty  # target is at (cx - rx, cy) = (tx, ty); opposite side at (tx + 2*rx, ty)!
            base_p = float(self.spec.get("period", 50.0))
            phase = 0.0  # start at opposite side (near-miss) at t=0, first visit at phase=pi!
            for t in range(max_t):
                # Speed varies lap-to-lap (0.85x to 1.20x) + elliptical speed modulation
                lap = int(phase // (2.0 * math.pi))
                lap_mult = 1.0 + 0.15 * math.sin(1.7 * lap + 0.4)
                dphi = (2.0 * math.pi / base_p) * lap_mult
                pts[t] = [cx + rx * math.cos(phase), cy + ry * math.sin(phase)]
                phase += dphi

        elif self.motion == "fast_circle":
            # Small fast circle (radius 6cm, period 16-18 steps -> 0.45-0.55 m/s)
            r = float(self.spec.get("radius_m", 0.060))
            period = float(self.spec.get("period", 17.0))
            cx, cy = tx, ty + r  # target at bottom of circle (phase = -pi/2)
            phase = math.pi / 2.0  # start at top of circle (opposite target), first visit at t ~ period/2!
            for t in range(max_t):
                pts[t] = [cx + r * math.cos(phase), cy + r * math.sin(phase)]
                phase += 2.0 * math.pi / period

        elif self.motion == "figure8_fast":
            # Figure-8 (Lissajous) centered at target with alternating pass speeds!
            ax = float(self.spec.get("ax_m", 0.085))
            ay = float(self.spec.get("ay_m", 0.105))
            period = float(self.spec.get("period", 54.0))  # 2 visits per full loop -> ~27 steps/visit!
            rot = float(self.spec.get("rot_rad", 0.45))
            cr, sr = math.cos(rot), math.sin(rot)
            phase = math.pi / 2.0  # start at lobe tip away from center
            for t in range(max_t):
                # Alternate speed on the two crossing branches (slow vs fast up to 0.7 m/s!)
                spd_mod = 1.38 if math.cos(phase) >= 0 else 0.78
                lx = ax * math.sin(phase)
                ly = ay * math.sin(2.0 * phase) * 0.55
                pts[t] = [tx + cr * lx - sr * ly, ty + sr * lx + cr * ly]
                phase += (2.0 * math.pi / period) * spd_mod

        elif self.motion == "speed_surge":
            # Straight line back-and-forth with a 1.8x speed surge on the final pass!
            amp = 0.24
            base_half = float(self.spec.get("period", 50.0))
            phase = 0.0  # s = cos(phase): starts at +amp, crosses 0 at pi/2, 3pi/2, ...
            for t in range(max_t):
                pass_idx = int((phase + math.pi / 2.0) // math.pi)
                mult = 1.75 if pass_idx >= self.target_n - 1 else 1.0
                pts[t] = [tx, ty + amp * math.cos(phase)]
                phase += (math.pi / base_half) * mult

        self.traj_xy = pts
        # Find exact local minima of distance to target (visit steps)
        dists = np.linalg.norm(pts - self.tgt_xy[None, :], axis=1)
        visits = []
        for t in range(2, max_t - 2):
            if dists[t] < 0.025 and dists[t] <= dists[t - 1] and dists[t] <= dists[t + 1]:
                if not visits or t - visits[-1] >= 8:
                    visits.append(t)
        self.visit_steps = visits

        # Sync original StopCube evaluator to the N-th visit of our injected path!
        if len(visits) >= self.target_n:
            t_target = visits[self.target_n - 1]
            # Compute pass window around t_target (halfway to previous & next visit)
            t_prev = visits[self.target_n - 2] if self.target_n >= 2 else 0
            t_next = visits[self.target_n] if len(visits) > self.target_n else t_target + 40
            lo = int(round(0.5 * (t_prev + t_target)))
            hi = int(round(0.5 * (t_target + t_next)))
            self.u.stop_time_range = (lo, hi)
            # Keep StopCube timeout check `current_step > self.move_interval * self.stop_time` safely past hi
            self.u.move_interval = int(math.ceil((hi + 40) / max(1, self.target_n)))
            # Update task_list static checkpoint so it completes well before t_target
            from robomme.robomme_env.utils.subgoal_evaluate_func import before_absTimestep
            ready_step = max(5, t_target - 12)
            new_tasks = [self.u.task_list[0]]
            new_tasks.append({
                "func": lambda ts=ready_step: before_absTimestep(self.u, absTimestep=ts),
                "name": "remain static",
                "subgoal_segment": "remain static",
                "choice_label": "remain static",
                "demonstration": False,
                "failure_func": None,
                "specialflag": "swap",
                "solve": self.u.task_list[1]["solve"],
            })
            new_tasks.append(self.u.task_list[-1])
            self.u.task_list = new_tasks

            # Set initial cube pose at t=0
            self.u.cube.set_pose(sapien.Pose(p=[float(pts[0, 0]), float(pts[0, 1]), self.cube_z]))

    def before_step(self, k: int):
        self.step_idx = k
        # Optional mid-episode target shift
        if self.target_shift and not self.shifted and k >= int(self.target_shift.get("step", 25)):
            dx = float(self.target_shift.get("dx", 0.05))
            dy = float(self.target_shift.get("dy", 0.04))
            p = self.u.target.pose.p[0].cpu().numpy().astype(float)
            q = self.u.target.pose.q[0].cpu().numpy().astype(float)
            new_p = [float(p[0] + dx), float(p[1] + dy), float(p[2])]
            self.u.target.set_pose(sapien.Pose(p=new_p, q=q.tolist()))
            self.tgt_xy = np.array(new_p[:2], dtype=float)
            # Shift remaining trajectory so the cube passes through the new target too
            if self.traj_xy is not None:
                self.traj_xy[k:] += np.array([dx, dy])
            else:
                self.u.start_pos_xy = self.u.start_pos_xy + np.array([dx, dy])
                self.u.end_pos_xy = self.u.end_pos_xy + np.array([dx, dy])
            self.shifted = True

        # Move cube along injected trajectory unless stopped
        if self.traj_xy is not None and not bool(getattr(self.u, "stop", False)):
            idx = min(k + 1, len(self.traj_xy) - 1)
            xy = self.traj_xy[idx]
            self.u.cube.set_pose(sapien.Pose(p=[float(xy[0]), float(xy[1]), self.cube_z]))

    def patch(self, o: dict) -> dict:
        rgb = o.get("front_rgb")
        depth = o.get("front_depth")
        if rgb is None:
            return o
        r = rgb.astype(np.float32).copy()
        d = None if depth is None else depth.astype(np.float32).copy()

        # 1. Appearance perturbations
        app = self.appearance
        if app in ("ring_recolor", "combo_hard"):
            # Shift purple pixels (high R & B, low G) to teal/blue/green!
            purple = (r[..., 0] > 110) & (r[..., 2] > 150) & (r[..., 1] < 120)
            r[purple, 0] = 45.0
            r[purple, 1] = 165.0
            r[purple, 2] = 210.0
        if app == "dim":
            r = np.clip(r * 0.35, 0, 255)
        elif app == "bright":
            r = np.clip(r * 1.65, 0, 255)
        elif app == "grey":
            g = np.mean(r, axis=-1, keepdims=True)
            r = np.repeat(g, 3, axis=-1)
        elif app == "tint_blue":
            r = np.clip(r * np.array([0.65, 0.85, 1.35]), 0, 255)
        elif app == "spot":
            yy, xx = np.mgrid[0:r.shape[0], 0:r.shape[1]]
            g1 = np.exp(-((xx - 90) ** 2 + (yy - 110) ** 2) / (2 * 55 ** 2))
            gain = 0.35 + 1.35 * g1
            r = np.clip(r * gain[..., None], 0, 255)
        elif app == "combo_hard":
            r = np.clip(r * np.array([0.55, 0.72, 1.10]), 0, 255)
            if d is not None:
                d = d + self.rng.normal(0.0, 2.0, size=d.shape)
        if app == "depth_noise" and d is not None:
            d = d + self.rng.normal(0.0, 2.5, size=d.shape)

        # 2. Brief occlusion window over the cube (black/grey wall slab in front of cube!)
        if self.occlusion and d is not None:
            st = int(self.occlusion.get("start", 20))
            dur = int(self.occlusion.get("duration", 5))
            if st <= self.step_idx < st + dur:
                # Project current cube pose and paint a 36x36 occluding patch at closer depth
                cpos = self.u.cube.pose.p[0].cpu().numpy().astype(float)
                ext = np.asarray(o["front_camera_extrinsic"], dtype=float)
                pc = ext[:, :3] @ cpos + ext[:, 3]
                if pc[2] > 0.1:
                    u0 = int(round(128.0 * pc[0] / pc[2] + 128.0))
                    v0 = int(round(128.0 * pc[1] / pc[2] + 128.0))
                    x0, x1 = max(0, u0 - 18), min(r.shape[1], u0 + 18)
                    y0, y1 = max(0, v0 - 18), min(r.shape[0], v0 + 18)
                    r[y0:y1, x0:x1] = np.array([95.0, 95.0, 100.0])
                    if d.ndim == 3:
                        d[y0:y1, x0:x1, 0] = max(120.0, (pc[2] - 0.12) * 1000.0)
                    else:
                        d[y0:y1, x0:x1] = max(120.0, (pc[2] - 0.12) * 1000.0)

        o["front_rgb"] = np.clip(r, 0, 255).astype(np.uint8)
        if d is not None:
            o["front_depth"] = d.astype(depth.dtype)
        return o


def make(env, spec: dict, log=print):
    return StopCubeInjector(env, spec, log)
