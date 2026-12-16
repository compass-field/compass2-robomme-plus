"""Gate B Adversarial Multi-Factor Injector for PickXtimes (Original RoboMME harness only).

Reproduces every Plus pattern observed in demos AND strictly harder unseen test
extrapolations, while keeping original RoboMME's evaluator 100% consistent with
every injected mechanism.

Supported spec keys (all optional, combinable):
  moving_target: dict(
      mode="ellipse"|"circle"|"linear"|"figure8",
      speed=0.15,              # m/s target linear speed
      rx=0.14, ry=0.08,        # semi-axes (m)
      cx=-0.05, cy=0.04,       # orbit center (m)
      freeze_when_placed=True, # freezes while cube rests on target (Plus behavior)
  )
  strict_retreat: bool | dict(retreat_z=0.095, open_finger=0.036, drop_thresh=0.045)
  strict_lift: float           # e.g. 0.070 (require cube lifted above z before place)
  shift_button: [x, y]         # move button to e.g. corner [-0.30, -0.28]
  lighting: "dim"|"bright"|"tint_warm"|"tint_blue"|"tint_green"|"tint_red"|"spot"|"grey_table"
  depth_noise_mm: float        # Gaussian depth noise std in mm (front + wrist)
  front_pad_occlude_low: bool  # occlude target pad in front camera when eef_z < 0.11m
  recolor_pad_grey: bool       # paint pad pixels achromatic grey in RGB (forces depth-first pad tracking)
"""
from __future__ import annotations

import math
import numpy as np
import sapien
import torch


def _arr(x):
    if hasattr(x, "cpu"):
        x = x.cpu().numpy()
    return np.asarray(x, dtype=float)


class PickXtimesInjector:
    def __init__(self, env, spec: dict, log=print):
        self.env = env
        self.u = env.unwrapped
        self.spec = dict(spec or {})
        self.log = log
        self.rng = np.random.default_rng(int(self.spec.get("seed", 42)))

        # Store initial target pose & orbit state
        self.target = getattr(self.u, "target", None)
        self.target_cube = getattr(self.u, "target_cube", None)
        self.button = getattr(self.u, "button", None)
        self.init_target_p = _arr(self.target.pose.p).reshape(-1)[:3] if self.target is not None else np.array([-0.1, 0.0, 0.0025])
        self.phase_t = 0.0  # accumulated moving time (pauses when cube rests on target!)
        self.step_k = 0
        self.max_pad_speed = 0.0
        self.frozen_steps = 0
        self.moving_steps = 0

        # 1. Optional shift_button (tests wider Plus workspace, e.g. corner button)
        if "shift_button" in self.spec and self.button is not None:
            bx, by = self.spec["shift_button"]
            bp = _arr(self.button.pose.p).reshape(-1)[:3]
            bq = _arr(self.button.pose.q).reshape(-1)[:4]
            self.button.set_pose(sapien.Pose(p=[float(bx), float(by), float(bp[2])], q=bq))

        # 2. Optional moving_target initial pose placement
        mt = self.spec.get("moving_target")
        if mt and self.target is not None:
            # Ensure orbit center does not collide with cubes/button
            self._mt_cfg = dict(mt)
            p0 = self._orbit_xy(0.0)
            self._set_target_xy(p0)

        # 3. Optional strict_retreat & strict_lift evaluator patches (keeps evaluator 100% honest!)
        sr = self.spec.get("strict_retreat")
        if sr:
            cfg = sr if isinstance(sr, dict) else {}
            retreat_z = float(cfg.get("retreat_z", 0.095))
            open_finger = float(cfg.get("open_finger", 0.036))
            drop_thresh = float(cfg.get("drop_thresh", 0.048))
            u = self.u
            for item in getattr(u, "task_list", []):
                if "place" in str(item.get("name", "")).lower():
                    orig_fn = item["func"]

                    def _strict_place(u=u, rz=retreat_z, of=open_finger, dt=drop_thresh):
                        obj_p = _arr(u.target_cube.pose.p).reshape(-1)[:3]
                        tgt_p = _arr(u.target.pose.p).reshape(-1)[:3]
                        hdist = float(np.linalg.norm(obj_p[:2] - tgt_p[:2]))
                        grasping = bool(u.agent.is_grasping(u.target_cube).item())
                        tcp_z = float(_arr(u.agent.tcp.pose.p).reshape(-1)[2])
                        qpos = _arr(u.agent.robot.get_qpos()).reshape(-1)
                        finger = float(np.mean(qpos[-2:]))
                        return (hdist <= dt) and (not grasping) and (obj_p[2] <= 0.045) and (finger >= of) and (tcp_z >= rz)

                    item["func"] = _strict_place

        sl = self.spec.get("strict_lift")
        if sl:
            lz = float(sl)
            u = self.u
            for item in getattr(u, "task_list", []):
                if "pick up" in str(item.get("name", "")).lower():
                    def _strict_pick(u=u, lz=lz):
                        obj_z = float(_arr(u.target_cube.pose.p).reshape(-1)[2])
                        grasping = bool(u.agent.is_grasping(u.target_cube).item())
                        return (obj_z >= lz) and grasping
                    item["func"] = _strict_pick

        self.record = {"spec": self.spec, "moving_steps": 0, "frozen_steps": 0}

    def _orbit_xy(self, t_sec: float) -> np.ndarray:
        cfg = self._mt_cfg
        mode = str(cfg.get("mode", "ellipse"))
        spd = float(cfg.get("speed", 0.14))
        rx = float(cfg.get("rx", 0.13))
        ry = float(cfg.get("ry", 0.08))
        cx = float(cfg.get("cx", -0.05))
        cy = float(cfg.get("cy", 0.04))
        # Angular speed chosen so mean linear speed ~ spd
        perim = math.pi * (3 * (rx + ry) - math.sqrt((3 * rx + ry) * (rx + 3 * ry)))
        omega = 2.0 * math.pi * spd / max(perim, 0.1)
        if cfg.get("clockwise", False):
            omega = -omega
        th = omega * t_sec + float(cfg.get("phase0", 0.0))
        if mode == "circle":
            r = 0.5 * (rx + ry)
            return np.array([cx + r * math.cos(th), cy + r * math.sin(th)])
        if mode == "linear":
            return np.array([cx + rx * math.sin(th), cy + ry * math.sin(th)])
        if mode == "figure8":
            return np.array([cx + rx * math.sin(th), cy + ry * math.sin(2.0 * th)])
        # default: ellipse
        return np.array([cx + rx * math.cos(th), cy + ry * math.sin(th)])

    def _set_target_xy(self, xy: np.ndarray):
        tp = _arr(self.target.pose.p).reshape(-1)[:3]
        tq = _arr(self.target.pose.q).reshape(-1)[:4]
        self.target.set_pose(sapien.Pose(p=[float(xy[0]), float(xy[1]), float(tp[2])], q=tq))

    def _cube_resting_on_target(self) -> bool:
        if self.target is None or self.target_cube is None:
            return False
        cp = _arr(self.target_cube.pose.p).reshape(-1)[:3]
        tp = _arr(self.target.pose.p).reshape(-1)[:3]
        grasping = bool(self.u.agent.is_grasping(self.target_cube).item())
        return (not grasping) and (cp[2] <= 0.036) and (float(np.linalg.norm(cp[:2] - tp[:2])) <= 0.055)

    def before_step(self, k: int):
        self.step_k = k
        mt = self.spec.get("moving_target")
        if mt and self.target is not None:
            freeze = bool(mt.get("freeze_when_placed", True))
            if freeze and self._cube_resting_on_target():
                self.frozen_steps += 1
            else:
                self.phase_t += 1.0 / 20.0
                self.moving_steps += 1
                self._set_target_xy(self._orbit_xy(self.phase_t))
            self.record["moving_steps"] = self.moving_steps
            self.record["frozen_steps"] = self.frozen_steps

    def _apply_lighting(self, img: np.ndarray, kind: str) -> np.ndarray:
        x = img.astype(float)
        if kind == "dim":
            x = x * 0.35
        elif kind == "bright":
            x = x * 1.50 + 30.0
        elif kind == "tint_warm":
            x = x * np.array([1.35, 1.02, 0.50])
        elif kind == "tint_blue":
            x = x * np.array([0.52, 0.85, 1.48])
        elif kind == "tint_green":
            x = x * np.array([0.55, 1.45, 0.55])
        elif kind == "tint_red":
            x = x * np.array([1.45, 0.58, 0.58])
        elif kind == "spot":
            H, W = x.shape[:2]
            yy, xx = np.mgrid[0:H, 0:W]
            g = 0.45 + 1.25 * np.exp(-((xx - 0.65 * W) ** 2 + (yy - 0.35 * H) ** 2) / (2 * (0.28 * W) ** 2))
            x = x * g[..., None]
        elif kind == "grey_table":
            # Replace warm wood hues with textured grey marble-like tone
            r, g, b = x[..., 0], x[..., 1], x[..., 2]
            wood = (r > g + 15) & (g > b + 10) & (r < 210)
            grey = (0.35 * r + 0.45 * g + 0.20 * b) + 30.0
            x[wood] = np.stack([grey[wood], grey[wood], grey[wood]], axis=-1)
        elif kind == "local_cast_amber":
            # Local non-uniform amber/orange light on tabletop (robot top stays neutral -> defeats white-balance!)
            H, W = x.shape[:2]
            yy = np.linspace(0, 1, H)[:, None]
            w = np.clip((yy - 0.15) / 0.35, 0.0, 1.0)[..., None]
            tinted = x * np.array([1.45, 0.95, 0.35]) + np.array([35.0, 15.0, 0.0])
            x = (1.0 - w) * x + w * tinted
        elif kind == "local_cast_cyan":
            # Local cyan/teal cast on tabletop (shifts green/blue close together; robot top neutral)
            H, W = x.shape[:2]
            yy = np.linspace(0, 1, H)[:, None]
            w = np.clip((yy - 0.15) / 0.35, 0.0, 1.0)[..., None]
            tinted = x * np.array([0.38, 1.25, 1.45]) + np.array([0.0, 20.0, 35.0])
            x = (1.0 - w) * x + w * tinted
        return np.clip(x, 0, 255).astype(np.uint8)

    def patch(self, obs: dict):
        light = self.spec.get("lighting")
        if light:
            for k in ("front_rgb", "wrist_rgb"):
                if k in obs and obs[k] is not None:
                    obs[k] = self._apply_lighting(obs[k], str(light))

        dnoise = float(self.spec.get("depth_noise_mm", 0.0))
        if dnoise > 0.0:
            for k in ("front_depth", "wrist_depth"):
                if k in obs and obs[k] is not None:
                    d = obs[k].astype(float)
                    valid = d > 10.0
                    noise = self.rng.normal(0.0, dnoise, size=d.shape)
                    d[valid] = np.maximum(1.0, d[valid] + noise[valid])
                    obs[k] = d.astype(obs[k].dtype)

        if self.spec.get("recolor_pad_grey"):
            for k in ("front_rgb", "wrist_rgb"):
                if k in obs and obs[k] is not None:
                    im = obs[k].copy()
                    r, g, b = im[..., 0].astype(float), im[..., 1].astype(float), im[..., 2].astype(float)
                    purp = (r > 110) & (b > 130) & ((r - g) > 30) & ((b - g) > 40)
                    v = np.clip((r + g + b) / 3.0, 0, 255).astype(np.uint8)
                    im[purp] = np.stack([v[purp], v[purp], v[purp]], axis=-1)
                    obs[k] = im

        if self.spec.get("front_pad_occlude_low") and "eef_state" in obs and obs["eef_state"] is not None:
            ez = float(np.asarray(obs["eef_state"]).ravel()[2])
            if ez < 0.115 and "front_rgb" in obs and "front_depth" in obs:
                im = obs["front_rgb"].copy()
                r, g, b = im[..., 0].astype(float), im[..., 1].astype(float), im[..., 2].astype(float)
                purp = (r > 110) & (b > 130) & ((r - g) > 30) & ((b - g) > 40)
                im[purp] = np.array([150, 150, 150], dtype=np.uint8)
                obs["front_rgb"] = im
                dep = obs["front_depth"].copy()
                dep[purp] = 0
                obs["front_depth"] = dep

        return obs


def make(env, spec: dict, log=print):
    return PickXtimesInjector(env, spec, log=log)
