#!/usr/bin/env python3
"""A PlusSim-like object backed by the ORIGINAL RoboMME BinFill environment (offline tests only).

Serves an original test episode through the PlusSim methods (status, reset, observe, frames, step, close) so that
plus_run_bf.run_plus_episode runs end to end without Plus starts. Packets are those of
tools/buttonunmaskswap/fake_plus_bus.py (front and wrist RGB-D with extrinsics, joints, eef, gripper, task_goal,
max_control_steps, terminated, truncated, status). No conditioning video (as in the Plus task).

Plus-pattern injection (test harness only; it reads and sets simulator poses, the method sees only the packets):
  conveyor  {"v": [0, 0.003], "start": 0, "y": [-0.30, 0.30]}: from step `start` every cube that stands on the table
            (centre below 3 cm, not counted into the bin yet) moves by `v` m per step, as on the Plus medium/hard
            slatted board (demonstrations: +y at 2.4 / 3.2 mm/step, all cubes at once, without stopping). A cube that
            leaves the band `y` re-enters at its other end (the Plus board brings new cubes in and lets them leave);
            a cube about to run into the bin or the button jumps past it (on Plus the bin and the button stand off the
            board). Cubes held by the gripper (lifted) are left to the robot.
            A cube between closing fingers keeps moving with the board until it is lifted (as on Plus, where
            the board drags it; the oracle keeps moving with the board while it closes).
            "x": [x0, x1] moves only cubes inside this x band (the board); "bin_to": [x, y] moves the bin
            (kinematic) there at the reset, off the band, as on Plus medium/hard where the bin stands beside the
            board (cubes no longer jump past it); "button_to": [x, y] moves the button (articulation root) likewise
            (a cube carried into the button presses it: a failed episode the method cannot cause). Suite default
            for Plus-like runs: {"conveyor": {"v": [0, 0.0032], "x": [-0.24, 0.14], "bin_to": [-0.36, 0.30],
            "button_to": [-0.36, -0.15]}}. The original scene has no
            board for the field to see (its bin and button stand in the cubes' path), so the band is handed to the
            field as its board extent (task option "board", [[x0, x1], [y0, y1]]; on Plus the field reads the board
            from the reset frame).
  perturb   {"gain": [r, g, b], "dim": f, "hue": deg, "sat": f, "noise": sigma, "depth_noise": mm, "patches": n,
            "seed": s}: image perturbations of every packet (front and wrist RGB, depth), as in the Plus test's
            perceptual variations (coloured / dim light, washed-out colours, sensor noise, coloured light patches).
            The policy sees the perturbed images too.
  max_steps is the episode step limit served to the method.
Harness ground truth of the ORIGINAL simulator (targets, cubes, cubes in the bin per step) is written to inject.json and
the RESULT line for offline diagnosis only (allowed for the original simulator; never passed to the method).
Spec JSON on the command line: --inject '{"conveyor": {"v": [0, 0.003]}}'

Usage: fake_plus_bf.py <episode> <out dir> [max_steps] [--video] [--inject '<json>'] [--opts '<json>'] [--variant V]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / "buttonunmaskswap"))

from runtime import arr, make_builder  # noqa: E402
from fake_plus_bus import KEYS, OBS_FLAGS, _xyz  # noqa: E402

TABLE_Z_MAX = 0.03          # a cube centre below this stands on the table (cube centre 0.02)


class Conveyor:
    """Moves every cube standing on the table by v per step (Plus moving board, see the module docstring)."""

    def __init__(self, env, spec):
        self.u = env.unwrapped
        self.v = np.array(list(spec.get("v", [0.0, 0.003])) + [0.0])[:3].astype(float)
        self.start = int(spec.get("start", 0))
        self.y0, self.y1 = [float(a) for a in spec.get("y", [-0.30, 0.30])]
        self.x0, self.x1 = [float(a) for a in spec.get("x", [-1.0, 1.0])]
        if spec.get("bin_to") is not None:
            import sapien
            b = self.u.board_with_hole
            q = np.asarray(arr(b.pose.q), dtype=float).reshape(-1)[:4]
            z = float(_xyz(b)[2])
            b.set_pose(sapien.Pose(p=[float(spec["bin_to"][0]), float(spec["bin_to"][1]), z], q=[float(a) for a in q]))
        if spec.get("button_to") is not None and getattr(self.u, "button", None) is not None:
            import sapien
            bt = self.u.button
            q = np.asarray(arr(bt.pose.q), dtype=float).reshape(-1)[:4]
            z = float(_xyz(bt)[2])
            bt.set_root_pose(sapien.Pose(p=[float(spec["button_to"][0]), float(spec["button_to"][1]), z],
                                         q=[float(a) for a in q]))
        self.cubes = list(getattr(self.u, "all_cubes", []))
        self.obstacles = []
        for name, half in (("board_with_hole", 0.085), ("button", 0.06)):
            a = getattr(self.u, name, None)
            if a is not None:
                self.obstacles.append((_xyz(a)[:2], half))
        self.jumps = 0
        self.wraps = 0

    def _free(self, p, me):
        for c in self.cubes:
            if c is me:
                continue
            q = _xyz(c)
            if q[2] < TABLE_Z_MAX and np.max(np.abs(q[:2] - p[:2])) < 0.05:
                return False
        return True

    def step(self, k, tcp):
        if k < self.start:
            return
        import sapien
        for c in self.cubes:
            p = _xyz(c)
            if not (0.0 < p[2] < TABLE_Z_MAX) or abs(p[0]) > 1.0 or abs(p[1]) > 1.0 or not self.x0 <= p[0] <= self.x1:
                continue                         # lifted, away (dynamic schedule) or counted into the bin
            n = p + self.v
            for xy, half in self.obstacles:
                if np.max(np.abs(n[:2] - xy)) < half and np.linalg.norm(self.v[:2]) > 0:
                    d = self.v[:2] / np.linalg.norm(self.v[:2])
                    # jump along v past the obstacle
                    s = float(np.dot(xy - n[:2], d)) + half + 0.03
                    n[:2] = n[:2] + d * s
                    self.jumps += 1
            if n[1] > self.y1 or n[1] < self.y0:
                n[1] = self.y0 if n[1] > self.y1 else self.y1
                if not self._free(n, c):
                    continue
                self.wraps += 1
            q = np.asarray(arr(c.pose.q), dtype=float).reshape(-1)[:4]
            c.set_pose(sapien.Pose(p=[float(a) for a in n], q=[float(a) for a in q]))
            try:
                c.set_linear_velocity([0, 0, 0])
                c.set_angular_velocity([0, 0, 0])
            except Exception:
                pass


def perturb_rgb(img, spec, rng, k=0, blobs=None):
    """One perturbed RGB image (see the module docstring)."""
    from PIL import Image
    x = np.asarray(img, dtype=float)
    if spec.get("hue") or spec.get("sat") is not None:
        hsv = np.asarray(Image.fromarray(x.astype(np.uint8)).convert("HSV")).astype(float)
        hsv[..., 0] = (hsv[..., 0] + float(spec.get("hue", 0)) * 255.0 / 360.0) % 255.0
        hsv[..., 1] = np.clip(hsv[..., 1] * float(spec.get("sat", 1.0)), 0, 255)
        x = np.asarray(Image.fromarray(hsv.astype(np.uint8), "HSV").convert("RGB")).astype(float)
    if spec.get("gain") is not None:
        x = x * np.asarray(spec["gain"], float)[None, None, :3]
    if spec.get("dim") is not None:
        x = x * float(spec["dim"])
    if blobs:
        H, W = x.shape[:2]
        yy, xx = np.mgrid[0:H, 0:W]
        for c, v, col, r in blobs:
            cc = c + v * k
            w = np.exp(-((xx - cc[0] % W) ** 2 + (yy - cc[1] % H) ** 2) / (2 * r * r))[..., None]
            x = x * (1 - 0.5 * w) + 0.5 * w * x * np.asarray(col)[None, None] / 128.0
    if spec.get("noise"):
        x = x + rng.normal(0, float(spec["noise"]), x.shape)
    return np.clip(x, 0, 255).astype(np.uint8)


class FakePlusBF:
    def __init__(self, max_steps: int = 1300, inject: dict | None = None):
        self.builder = make_builder("BinFill", max_steps=max_steps)
        self.max_steps = max_steps
        self.inject = inject or {}
        self.env, self.last, self.goal, self.k = None, None, None, 0
        self.record = {"spec": self.inject}
        self.conveyor = None

    def status(self):
        return {"backend": "original RoboMME BinFill (offline test)"}

    def _packet(self, obs, extra=None):
        o = {name: np.asarray(arr(obs[key][-1])) for name, key in KEYS if key in obs}
        spec = self.inject.get("perturb")
        if spec:
            if not hasattr(self, "_rng"):
                self._rng = np.random.default_rng(int(spec.get("seed", 0)))
                self._blobs = [(self._rng.uniform(0, 256, 2), self._rng.normal(0, 0.5, 2),
                                self._rng.uniform(40, 255, 3), self._rng.uniform(25, 55))
                               for _ in range(int(spec.get("patches", 0)))]
            for name in ("front_rgb", "wrist_rgb"):
                if name in o:
                    o[name] = perturb_rgb(o[name], spec, self._rng, self.k, self._blobs)
            if spec.get("depth_noise"):
                for name in ("front_depth", "wrist_depth"):
                    if name in o:
                        d = o[name].astype(float)
                        o[name] = np.where(d > 0, d + self._rng.normal(0, float(spec["depth_noise"]), d.shape),
                                           d).astype(o[name].dtype)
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
        if self.inject.get("conveyor"):
            self.conveyor = Conveyor(self.env, self.inject["conveyor"])
            if self.inject["conveyor"].get("bin_to") is not None or self.inject["conveyor"].get("button_to") is not None:
                # one hold step renders the moved bin into the first packet (not counted as a control step)
                q = np.asarray(arr(obs["joint_state_list"][-1]), dtype=float).reshape(-1)[:7]
                obs, _, _, _, info = self.env.step(np.array(list(q) + [1.0], dtype=np.float64))
        u = self.env.unwrapped
        self.record["bin"] = np.round(_xyz(u.board_with_hole), 3).tolist()
        self.record["button"] = np.round(_xyz(u.button), 3).tolist() if hasattr(u, "button") else None
        self.record["targets"] = [int(u.red_cubes_target_number), int(u.blue_cubes_target_number),
                                  int(u.green_cubes_target_number)]
        self.record["cubes"] = [len(u.red_cubes), len(u.blue_cubes), len(u.green_cubes)]
        self.last = self._packet(obs, extra={"terminated": False, "truncated": False, "status": "ongoing"})
        return self.last

    def observe(self):
        return self.last

    def frames(self, start, count):
        raise RuntimeError("no conditioning video")

    def step(self, action):
        if self.conveyor is not None:
            obs_last = self.last["obs"]
            tcp = {"p": np.asarray(obs_last["eef_state"], float).reshape(-1)[:3],
                   "closing": float(np.asarray(action).reshape(-1)[7]) < 0}
            self.conveyor.step(self.k, tcp)
        self.k += 1
        obs, _, term, trunc, info = self.env.step(np.asarray(action, dtype=np.float64))
        u = self.env.unwrapped
        inbin = [int(u.red_cubes_in_bin), int(u.blue_cubes_in_bin), int(u.green_cubes_in_bin)]
        if inbin != self.record.get("in_bin"):            # harness ground truth for offline diagnosis only
            self.record.setdefault("in_bin_steps", []).append([self.k] + inbin)
            self.record["in_bin"] = inbin
        self.last = self._packet(obs, extra={"terminated": bool(term), "truncated": bool(trunc),
                                             "status": info.get("status", "unknown")})
        return self.last

    def close(self):
        if self.conveyor is not None:
            self.record["conveyor"] = {"jumps": self.conveyor.jumps, "wraps": self.conveyor.wraps}
        if self.env is not None:
            self.env.close()
            self.env = None


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    spec, opts, variant = None, {}, None
    for flag in ("--inject", "--opts", "--variant"):
        if flag in args:
            i = args.index(flag)
            val = args[i + 1]
            del args[i:i + 2]
            if flag == "--inject":
                spec = json.loads(val)
            elif flag == "--opts":
                opts = json.loads(val)
            else:
                variant = val
    video = "--video" in args
    args = [a for a in args if a != "--video"]
    ep, out = int(args[0]), Path(args[1])
    import os
    variant = variant or os.environ.get("COMPASS_BF_VARIANT") or os.environ.get("COMPASS_VPO_VARIANT") or None
    from plus_run_bf import run_plus_episode
    sim = FakePlusBF(int(args[2]) if len(args) > 2 else 1300, inject=spec)
    if (spec or {}).get("opts"):
        opts = dict(opts, **spec["opts"])          # task options carried by a suite line (e.g. {"no_model": true})
    conv = (spec or {}).get("conveyor")
    if conv and (variant or "plus") == "plus" and "board" not in opts:
        y = conv.get("y", [-0.30, 0.30])
        x = conv.get("x", [-0.35, 0.20])
        opts = dict(opts, board=[[float(x[0]), float(x[1])], [float(y[0]), float(y[1])]])
    rec = run_plus_episode(sim, out, reset_kwargs={"episode": ep}, video=video, opts=opts, variant=variant)
    sim.close()
    (out / "inject.json").write_text(json.dumps(sim.record, indent=1, default=str))
    led = rec.get("ledger") or {}
    print("RESULT", ep, rec.get("status"), rec.get("steps"), rec.get("error"), "in_bin", sim.record.get("in_bin"),
          "targets", sim.record.get("targets"),
          json.dumps({k: led.get(k) for k in ("placed", "remaining", "premise", "discards")}, default=str))


if __name__ == "__main__":
    main()
