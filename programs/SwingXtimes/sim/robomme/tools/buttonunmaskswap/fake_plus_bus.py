#!/usr/bin/env python3
"""A PlusSim-like object backed by the ORIGINAL RoboMME ButtonUnmaskSwap environment (offline tests only).

Serves an original test episode through the PlusSim methods (status, reset, observe, frames, step, close) so that
plus_run_bus.run_plus_episode runs end to end without Plus starts. Packets carry one observation: obs/front_rgb,
obs/front_depth, obs/front_camera_extrinsic, obs/wrist_rgb, obs/wrist_depth, obs/wrist_camera_extrinsic,
obs/joint_state, obs/eef_state, obs/gripper_state, task_goal, max_control_steps, terminated, truncated, status.
There is no conditioning video (as in the Plus task).

Plus-pattern injection (test harness only; it reads and sets simulator poses, the method sees only the packets):
  wander   every container moves at once along a smooth random path at `speed` m/step (Plus demonstrations: median
           3.3 mm/step, 6 mm/step with the 2x variation), from step `start` for `dur` steps (dur 0 = until the end,
           the Plus hard pattern: the containers keep moving while the robot picks). Containers keep 9 cm apart and
           stay in the table area; a container that is lifted (held) is left to the robot; its cube is revealed and
           no longer follows it. Cubes under moving containers follow them.
  pillar   [x, y, half_x, half_y, height]: a box rendered into the front (and wrist) RGB-D packets, hiding the table
           behind it from the front camera as the Plus pillar does (Plus: about [0.2, -0.025, 0.015, 0.022, 0.30]).
  first    start the wander only after the original swaps (default true: the original schedule sets the swapping
           containers' poses itself until 64 + 50 * swaps).
Spec JSON on the command line: --inject '{"wander": {"speed": 0.0035, "start": 0, "dur": 0, "seed": 1},
                                           "pillar": [0.2, -0.025, 0.015, 0.022, 0.30]}'

Usage: fake_plus_bus.py <episode> <out dir> [max_steps] [--video] [--inject '<json>'] [--opts '<json>']
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from runtime import arr, make_builder  # noqa: E402

OBS_FLAGS = dict(include_front_depth=True, include_front_camera_extrinsic=True, include_front_camera_intrinsic=True,
                 include_wrist_depth=True, include_wrist_camera_extrinsic=True, include_wrist_camera_intrinsic=True)
KEYS = (("front_rgb", "front_rgb_list"), ("front_depth", "front_depth_list"), ("wrist_rgb", "wrist_rgb_list"),
        ("wrist_depth", "wrist_depth_list"), ("joint_state", "joint_state_list"), ("eef_state", "eef_state_list"),
        ("gripper_state", "gripper_state_list"), ("front_camera_extrinsic", "front_camera_extrinsic_list"),
        ("wrist_camera_extrinsic", "wrist_camera_extrinsic_list"))
K = np.array([[128.0, 0, 128.0], [0, 128.0, 128.0], [0, 0, 1.0]])


def _xyz(actor):
    return np.asarray(arr(actor.pose.p), dtype=float).reshape(-1)[:3]


def render_box(rgb, depth_mm, ext, box):
    """Draw an axis-aligned box [x, y, hx, hy, h] (on the table) into one RGB-D image (ray casting)."""
    x, y, hx, hy, h = box
    ext = np.asarray(ext, dtype=float)
    R, t = ext[:, :3], ext[:, 3]
    C = -R.T @ t
    hgt, wid = depth_mm.shape[:2]
    u, v = np.meshgrid(np.arange(wid), np.arange(hgt))
    d_cam = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, dtype=float)], -1)
    d = d_cam @ R            # world direction per unit camera depth (R^T d_cam)
    lo = np.array([x - hx, y - hy, 0.0])
    hi = np.array([x + hx, y + hy, h])
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (lo - C) / d
        t2 = (hi - C) / d
    tmin = np.nanmax(np.minimum(t1, t2), axis=-1)
    tmax = np.nanmin(np.maximum(t1, t2), axis=-1)
    hit = (tmax >= tmin) & (tmin > 0)
    dep = depth_mm.squeeze().astype(float)
    closer = hit & ((dep <= 0) | (tmin * 1000.0 < dep))
    out_d = depth_mm.copy()
    sq = out_d.reshape(hgt, wid) if out_d.ndim == 3 else out_d
    sq[closer] = np.round(tmin[closer] * 1000.0).astype(sq.dtype)
    P = C + tmin[..., None] * d
    top = closer & (np.abs(P[..., 2] - h) < 0.003)
    out_rgb = rgb.copy()
    out_rgb[closer] = (110, 115, 125)
    out_rgb[top] = (170, 175, 185)
    return out_rgb, out_d


class Wander:
    """Smooth random motion of every container at a fixed speed (harness ground truth)."""

    def __init__(self, env, spec, log=print):
        self.u = env.unwrapped
        self.spec = dict(spec)
        self.speed = float(self.spec.get("speed", 0.0035))
        self.rng = np.random.default_rng(int(self.spec.get("seed", 0)))
        self.bins = list(self.u.spawned_bins)
        self.cube_of = {id(b): c for c, b in getattr(self.u, "cube_bin_pairs", [])}
        self.z0 = {id(b): float(_xyz(b)[2]) for b in self.bins}
        self.vel = {id(b): self.rng.normal(size=2) for b in self.bins}
        self.revealed = set()
        self.buttons = []
        for name in ("button_left", "button_right"):
            try:
                self.buttons.append(_xyz(getattr(self.u, name))[:2])
            except Exception:
                pass
        self.log = log
        self.steps = 0
        self.freeze = bool(self.spec.get("freeze", True))
        self.frozen = set()

    def _set(self, actor, xy, z=None):
        import sapien
        p = _xyz(actor)
        q = np.asarray(arr(actor.pose.q), dtype=float).reshape(-1)[:4]
        actor.set_pose(sapien.Pose(p=[float(xy[0]), float(xy[1]), float(p[2] if z is None else z)], q=q.tolist()))
        try:
            actor.set_linear_velocity([0, 0, 0])
            actor.set_angular_velocity([0, 0, 0])
        except Exception:
            pass

    def step(self):
        self.steps += 1
        P = {id(b): _xyz(b) for b in self.bins}
        tcp = np.asarray(arr(self.u.agent.tcp.pose.p), dtype=float).reshape(-1)[:3]
        for b in self.bins:
            k = id(b)
            p = P[k]
            if p[2] > self.z0[k] + 0.01:          # held / lifted by the robot: leave it, its cube is revealed
                self.revealed.add(k)
                continue
            # Emulation of what the hard Plus demonstration shows (3 of 3 grasps): a container stops while the TCP
            # hovers within 1 cm above it below z 0.155, and stays stopped while the TCP stays near it.
            d = float(np.linalg.norm(p[:2] - tcp[:2]))
            if self.freeze and ((d < 0.01 and tcp[2] < 0.155) or (k in self.frozen and d < 0.04 and tcp[2] < 0.2)):
                self.frozen.add(k)
                continue
            self.frozen.discard(k)
            a = self.rng.normal(size=2) * 0.35
            for b2 in self.bins:
                if b2 is b:
                    continue
                dv = p[:2] - P[id(b2)][:2]
                dd = float(np.linalg.norm(dv))
                if dd < 0.10:
                    a += dv / max(dd, 1e-6) * (0.10 - dd) * 60
            for c in self.buttons:
                dv = p[:2] - c
                dd = float(np.linalg.norm(dv))
                if dd < 0.12:
                    a += dv / max(dd, 1e-6) * (0.12 - dd) * 60
            for c in self.revealed:                   # keep off revealed cubes
                cube = self.cube_of.get(c)
                if cube is not None:
                    dv = p[:2] - _xyz(cube)[:2]
                    dd = float(np.linalg.norm(dv))
                    if dd < 0.08:
                        a += dv / max(dd, 1e-6) * (0.08 - dd) * 60
            if p[0] < -0.30:                       # Plus motion workspace (demonstration metadata, central bounds)
                a[0] += 2.0
            if p[0] > 0.14:
                a[0] -= 2.0
            if abs(p[1]) > 0.26:
                a[1] -= 2.0 * np.sign(p[1])
            v = self.vel[k] + 0.15 * a
            v = v / max(np.linalg.norm(v), 1e-9)
            self.vel[k] = v
            nxt = np.clip(p[:2] + v * self.speed, [-0.32, -0.28], [0.16, 0.28])   # never off the table
            self._set(b, nxt)
            cube = self.cube_of.get(k)
            if cube is not None and k not in self.revealed:
                self._set(cube, nxt)


class FakePlusBus:
    def __init__(self, max_steps: int = 1300, inject: dict | None = None):
        self.builder = make_builder("ButtonUnmaskSwap", max_steps=max_steps)
        self.max_steps = max_steps
        self.inject = inject or {}
        self.env, self.last, self.goal, self.k = None, None, None, 0
        self.wander = None
        self.record = {"spec": self.inject}

    def status(self):
        return {"backend": "original RoboMME ButtonUnmaskSwap (offline test)"}

    def _packet(self, obs, extra=None):
        o = {name: np.asarray(arr(obs[key][-1])) for name, key in KEYS if key in obs}
        box = self.inject.get("pillar")
        if box:
            o["front_rgb"], o["front_depth"] = render_box(o["front_rgb"], o["front_depth"], o["front_camera_extrinsic"], box)
            o["wrist_rgb"], o["wrist_depth"] = render_box(o["wrist_rgb"], o["wrist_depth"], o["wrist_camera_extrinsic"], box)
        p = {"obs": o, "task_goal": self.goal, "max_control_steps": self.max_steps}
        p.update(extra or {})
        return p

    def reset(self, policy_revision=None, seed=None, episode=0):
        if self.env is not None:
            self.env.close()
        self.env = self.builder.make_env_for_episode(int(episode), **OBS_FLAGS)
        obs, info = self.env.reset()
        g = info["task_goal"]
        self.goal = g[0] if isinstance(g, list) else g
        self.k = 0
        self.wander = None
        u = self.env.unwrapped
        self.swap_end = int(max(s[3] for s in u.swap_schedule)) if getattr(u, "swap_schedule", None) else 0
        self.last = self._packet(obs, extra={"terminated": False, "truncated": False, "status": "ongoing"})
        return self.last

    def observe(self):
        return self.last

    def frames(self, start, count):
        raise RuntimeError("no conditioning video")

    def step(self, action):
        w = self.inject.get("wander")
        if w is not None:
            start = int(w.get("start", 0))
            if w.get("first", True):
                start = max(start, self.swap_end + 1)
            dur = int(w.get("dur", 0))
            if self.k >= start and (dur == 0 or self.k < start + dur):
                if self.wander is None:
                    self.wander = Wander(self.env, w)
                    self.record["wander_start"] = self.k
                self.wander.step()
                self.record["wander_last"] = self.k
        if self.k % 2 == 0:                         # harness ground truth for offline diagnosis only
            u = self.env.unwrapped
            col = {id(b): c for c, b in zip(getattr(u, "color_names", []), getattr(u, "selected_bins", []))}
            self.record.setdefault("gt", []).append(
                [self.k] + [[col.get(id(b), "empty")] + np.round(_xyz(b), 3).tolist() for b in u.spawned_bins])
        self.k += 1
        obs, _, term, trunc, info = self.env.step(np.asarray(action, dtype=np.float64))
        self.last = self._packet(obs, extra={"terminated": bool(term), "truncated": bool(trunc),
                                             "status": info.get("status", "unknown")})
        return self.last

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None


if __name__ == "__main__":
    args = list(sys.argv[1:])
    spec, opts = None, {}
    for flag in ("--inject", "--opts"):
        if flag in args:
            i = args.index(flag)
            val = json.loads(args[i + 1])
            del args[i:i + 2]
            if flag == "--inject":
                spec = val
            else:
                opts = val
    video = "--video" in args
    args = [a for a in args if a != "--video"]
    ep, out = int(args[0]), Path(args[1])
    from plus_run_bus import run_plus_episode
    sim = FakePlusBus(int(args[2]) if len(args) > 2 else 1300, inject=spec)
    rec = run_plus_episode(sim, out, reset_kwargs={"episode": ep}, video=video, opts=opts)
    (out / "inject.json").write_text(json.dumps(sim.record, indent=1, default=str))
    led = rec.get("ledger") or {}
    print("RESULT", ep, rec.get("status"), rec.get("steps"), rec.get("error"),
          json.dumps({k: led.get(k) for k in ("presses", "picks", "premise")}, default=str))
