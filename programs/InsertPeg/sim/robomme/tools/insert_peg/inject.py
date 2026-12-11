"""Scene-change and perceptual injector for original RoboMME InsertPeg (M5 testing only)."""
from __future__ import annotations

import math
import numpy as np
import sapien
from scipy.spatial.transform import Rotation as R


def _pose_np(actor):
    p = actor.pose.p
    q = actor.pose.q
    if hasattr(p, "cpu"):
        p = p.cpu().numpy()
    if hasattr(q, "cpu"):
        q = q.cpu().numpy()
    return np.asarray(p, dtype=float).reshape(-1)[:3], np.asarray(q, dtype=float).reshape(-1)[:4]


def _shift_actor(actor, dx=0.0, dy=0.0, dyaw_deg=0.0):
    p, q_wxyz = _pose_np(actor)
    rot = R.from_quat([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]])
    rz = R.from_euler("z", math.radians(dyaw_deg))
    q_xyzw = (rz * rot).as_quat()
    new_q = [float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2])]
    new_p = [float(p[0] + dx), float(p[1] + dy), float(p[2])]
    actor.set_pose(sapien.Pose(p=new_p, q=new_q))


class InsertPegInjector:
    def __init__(self, env, spec: dict, log=print):
        self.env = env
        self.u = env.unwrapped
        self.spec = dict(spec)
        self.log = log
        self.k = 0
        self.applied = set()
        self.record = {"spec": self.spec, "events": []}
        self._rng = np.random.default_rng(int(spec.get("rng_seed", 42)))
        # Apply step-0 scene changes immediately after reset if requested
        self._apply_at(0)

    def _apply_at(self, step: int):
        sp = self.spec
        if "shift_peg" in sp and "shift_peg" not in self.applied:
            cfg = sp["shift_peg"]
            at = int(cfg.get("at", 0))
            if step == at:
                dx = float(cfg.get("dx", 0.06))
                dy = float(cfg.get("dy", 0.0))
                dyaw = float(cfg.get("dyaw_deg", 0.0))
                _shift_actor(self.u.peg, dx=dx, dy=dy, dyaw_deg=dyaw)
                if self.u.peg.dof > 0:
                    z = np.zeros(self.u.peg.dof)
                    self.u.peg.set_qpos(z)
                    self.u.peg.set_qvel(z)
                self.applied.add("shift_peg")
                self.record["events"].append({"step": step, "what": "shift_peg", "dx": dx, "dy": dy, "dyaw": dyaw})
                self.log(f"[inject] step {step}: shift_peg ({dx:+.3f}, {dy:+.3f}, {dyaw:+.0f}deg)")

        if "shift_other_peg" in sp and "shift_other_peg" not in self.applied:
            cfg = sp["shift_other_peg"]
            at = int(cfg.get("at", 0))
            if step == at and hasattr(self.u, "pegs") and len(self.u.pegs) > 1:
                other = next((p for p in self.u.pegs if p is not self.u.peg), None)
                if other is not None:
                    dx = float(cfg.get("dx", -0.04))
                    dy = float(cfg.get("dy", 0.04))
                    dyaw = float(cfg.get("dyaw_deg", 0.0))
                    _shift_actor(other, dx=dx, dy=dy, dyaw_deg=dyaw)
                    self.applied.add("shift_other_peg")
                    self.record["events"].append({"step": step, "what": "shift_other_peg", "dx": dx, "dy": dy, "dyaw": dyaw})
                    self.log(f"[inject] step {step}: shift_other_peg ({dx:+.3f}, {dy:+.3f}, {dyaw:+.0f}deg)")

        if "shift_box" in sp and "shift_box" not in self.applied:
            cfg = sp["shift_box"]
            at = int(cfg.get("at", 0))
            if step == at:
                dx = float(cfg.get("dx", 0.0))
                dy = float(cfg.get("dy", 0.05))
                dyaw = float(cfg.get("dyaw_deg", 0.0))
                _shift_actor(self.u.box, dx=dx, dy=dy, dyaw_deg=dyaw)
                self.applied.add("shift_box")
                self.record["events"].append({"step": step, "what": "shift_box", "dx": dx, "dy": dy, "dyaw": dyaw})
                self.log(f"[inject] step {step}: shift_box ({dx:+.3f}, {dy:+.3f}, {dyaw:+.0f}deg)")

        if "drop_peg" in sp and "drop_peg" not in self.applied:
            cfg = sp["drop_peg"]
            at = int(cfg.get("at", 150))
            if step >= at:
                # Only drop once peg is actually lifted high (z > 0.12)
                p_peg, _ = _pose_np(self.u.peg)
                if p_peg[2] > 0.12:
                    tx = float(cfg.get("to_x", -0.15))
                    ty = float(cfg.get("to_y", 0.0))
                    self.u.peg.set_pose(sapien.Pose(p=[tx, ty, 0.01], q=[1, 0, 0, 0]))
                    if self.u.peg.dof > 0:
                        z = np.zeros(self.u.peg.dof)
                        self.u.peg.set_qpos(z)
                        self.u.peg.set_qvel(z)
                    self.applied.add("drop_peg")
                    self.record["events"].append({"step": step, "what": "drop_peg", "to": [tx, ty]})
                    self.log(f"[inject] step {step}: drop_peg -> ({tx:+.3f}, {ty:+.3f})")

    def before_step(self, k: int):
        self.k = k
        self._apply_at(k)

    def patch(self, obs: dict) -> dict:
        app = self.spec.get("appearance")
        if not app:
            return obs
        for key in ("front_rgb", "wrist_rgb"):
            if key not in obs or obs[key] is None:
                continue
            img = obs[key].astype(float)
            if app == "grey_all":
                g = img.mean(-1, keepdims=True)
                img = np.repeat(g, 3, -1)
            elif app == "dim":
                img = img * 0.35
            elif app == "overexposure":
                h, w = img.shape[:2]
                v, u = np.mgrid[0:h, 0:w]
                gain = 0.65 + 1.45 * np.exp(-((u - w * 0.65) ** 2 + (v - h * 0.55) ** 2) / (2 * 55.0 ** 2))
                img = img * gain[..., None]
            elif app == "tint_warm":
                img = img * np.array([1.25, 0.95, 0.65])
            elif app == "tint_blue":
                img = img * np.array([0.70, 0.90, 1.30])
            obs[key] = np.clip(img, 0, 255).astype(np.uint8)
        return obs


def make(env, spec: dict, log=print):
    return InsertPegInjector(env, spec, log=log)
