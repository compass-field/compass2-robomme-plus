#!/usr/bin/env python3
"""A PlusSim-like object backed by the ORIGINAL RoboMME StopCube environment (offline tests only).

Serves an original test episode through the PlusSim methods (status, reset, observe, frames, step, close) so that
plus_run_sc.run_plus_episode runs end to end without Plus starts. Packets are those of
tools/buttonunmaskswap/fake_plus_bus.py (front and wrist RGB-D with extrinsics, joints, eef, gripper, task_goal,
max_control_steps, terminated, truncated, status). No conditioning video.

Without `motion` the original episode runs unchanged and the original evaluator decides (original-RoboMME
regression). With a Plus-pattern injection the harness (not the method) moves the cube itself and judges the
episode; it reads and sets simulator poses, the method sees only the packets:
  motion   {"shape": "line"|"circle"|"loop"|"eight", "visit": steps between target visits, "jitter": lap-to-lap
           duration spread (fraction), "phase": start phase of the first lap in [0, 1) (default random), "size": m,
           "angle": deg (default random), "warp": speed modulation within a lap, "seed": int}
           Patterns seen in the three Plus demonstrations: loop (easy: an ellipse with the target on one side, the
           other side 6 cm away, slow at both ends, one visit per ~55-steps lap), circle (medium: target on a 6 cm
           circle, one visit per ~18-step lap, the speed changes from lap to lap), eight (hard: a figure eight
           centred on the target, two visits per ~55-61-step lap); line is the original back-and-forth.
  k        requested visit (the instruction's ordinal is rewritten; default: the original one)
  button   [x, y] or "auto": the button is moved there after the reset (auto: a free spot at least 0.12 m from
           the cube's path, x in [-0.38, -0.12], |y| <= 0.30, as in the Plus demonstrations)
  limit    step limit of the episode (default: the max_steps argument)
Judge of an injected episode (Plus rule as far as the README and the demonstrations show it): the first button
press must come while the cube is within 0.06 m (xy) of the target centre, at its k-th visit (the visit whose
crossing time is nearest to the press); the cube stops at the press and the episode ends there; no press by the
step limit fails.

Usage: fake_plus_sc.py <episode> <out dir> [max_steps] [--video] [--inject '<json>'] [--opts '<json>']
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / "buttonunmaskswap"))

from runtime import arr, make_builder  # noqa: E402
from fake_plus_bus import KEYS, OBS_FLAGS, _xyz  # noqa: E402

ORD = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth", "eleventh",
       "twelfth"]
VISITS_PER_LAP = {"line": 2, "circle": 1, "loop": 1, "eight": 2}


def _ss(a):
    a = min(max(a, 0.0), 1.0)
    return a * a * (3 - 2 * a)


class CubeMotion:
    """Plus-like periodic cube motion through the target, with lap-to-lap duration changes (harness only)."""

    def __init__(self, spec: dict, target_xy, rng):
        self.shape = spec.get("shape", "circle")
        self.vpl = VISITS_PER_LAP[self.shape]
        self.visit = float(spec.get("visit", 30))
        self.jitter = float(spec.get("jitter", 0.1))
        self.size = float(spec.get("size", {"line": 0.25, "circle": 0.06, "loop": 0.15, "eight": 0.09}[self.shape]))
        self.warp = float(spec.get("warp", 0.0 if self.shape in ("circle",) else 0.06))
        ang = spec.get("angle")
        self.ang = math.radians(float(ang)) if ang is not None else rng.uniform(0, 2 * math.pi)
        self.phase = float(spec["phase"]) if spec.get("phase") is not None else float(rng.uniform(0, 1))
        self.t = np.asarray(target_xy, dtype=float)
        base = self.visit * self.vpl
        self.laps = [base * (1 + self.jitter * rng.uniform(-1, 1)) for _ in range(400)]
        self.starts = [-self.phase * self.laps[0]]
        for L in self.laps[:-1]:
            self.starts.append(self.starts[-1] + L)
        self.visit_phases = {"line": [0.25, 0.75], "circle": [0.0], "loop": [0.25], "eight": [0.0, 0.5]}[self.shape]
        self.visits = []
        for st, L in zip(self.starts, self.laps):
            for v in self.visit_phases:
                tv = st + self._unwarp(v) * L
                if tv >= -1e-9:
                    self.visits.append(tv)
        self.visits.sort()

    def _warp(self, s):
        return s + self.warp * math.sin(4 * math.pi * s) / (4 * math.pi) * 4

    def _unwarp(self, v):
        lo, hi = 0.0, 1.0
        if v <= 0:
            return 0.0
        for _ in range(60):
            mid = (lo + hi) / 2
            if self._warp(mid) < v:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    def _local(self, s):
        """Offset from the target in the path frame at lap phase s (warped)."""
        A = self.size
        if self.shape == "line":
            x = -A + 2 * A * _ss(2 * s) if s < 0.5 else A - 2 * A * _ss(2 * s - 1)
            return np.array([x, 0.0])
        if self.shape == "circle":
            phi = -math.pi / 2 + 2 * math.pi * s
            return np.array([A * math.cos(phi), A + A * math.sin(phi)])
        if self.shape == "loop":
            a = 0.031
            phi = (math.pi / 2 + math.pi * _ss(2 * s)) if s < 0.5 else (-math.pi / 2 + math.pi * _ss(2 * s - 1))
            return np.array([a + a * math.cos(phi), A * math.sin(phi)])
        # eight: crossing the target at s = 0 and 0.5
        th = 2 * math.pi * s
        return np.array([A * math.sin(th), 0.55 * A * math.sin(th) * math.cos(th) * 2])

    def lap_phase(self, c):
        i = int(np.searchsorted(self.starts, c, side="right") - 1)
        i = max(i, 0)
        s = (c - self.starts[i]) / self.laps[i]
        return min(max(self._warp(min(max(s, 0.0), 1.0)), 0.0), 1.0)

    def xy(self, c):
        loc = self._local(self.lap_phase(c))
        R = np.array([[math.cos(self.ang), -math.sin(self.ang)], [math.sin(self.ang), math.cos(self.ang)]])
        return self.t + R @ loc

    def path_points(self, n=400):
        return np.array([self.xy(self.starts[1] + self.laps[1] * i / n) for i in range(n)])


class FakePlusSC:
    def __init__(self, max_steps: int = 600, inject: dict | None = None):
        self.builder = make_builder("StopCube", max_steps=max(max_steps, 2000))
        self.inject = inject or {}
        lim = self.inject.get("limit", max_steps)
        self.max_steps = int(lim) if str(lim) != "plus" else max_steps
        self.env, self.last, self.goal, self.k = None, None, None, 0
        self.record = {"spec": self.inject}
        self.motion = None

    def status(self):
        return {"backend": "original RoboMME StopCube (offline test)"}

    def _packet(self, obs, extra=None):
        o = {name: np.asarray(arr(obs[key][-1])) for name, key in KEYS if key in obs}
        p = {"obs": o, "task_goal": self.goal, "max_control_steps": self.max_steps}
        p.update(extra or {})
        return p

    def _set_cube(self, xy):
        import sapien
        u = self.env.unwrapped
        p = _xyz(u.cube)
        q = np.asarray(arr(u.cube.pose.q), dtype=float).reshape(-1)[:4]
        u.cube.set_pose(sapien.Pose(p=[float(xy[0]), float(xy[1]), float(p[2])], q=q.tolist()))

    def _move_button(self, spec, rng):
        import sapien
        u = self.env.unwrapped
        path = self.motion.path_points() if self.motion is not None else np.array([_xyz(u.cube)[:2]])
        if spec == "auto":
            best, bd = None, -1
            for _ in range(2000):
                c = np.array([rng.uniform(-0.38, -0.12), rng.uniform(-0.30, 0.30)])
                d = float(np.min(np.linalg.norm(path - c, axis=1)))
                d = min(d, float(np.linalg.norm(c - self.motion.t)) if self.motion is not None else d)
                if d >= 0.12:
                    best = c
                    break
                if d > bd:
                    best, bd = c, d
            xy = best
        else:
            xy = np.asarray(spec, dtype=float)
        root = u.button.pose if hasattr(u.button, "pose") else u.button.get_root_pose()
        p = np.asarray(arr(root.p), dtype=float).reshape(-1)[:3]
        q = np.asarray(arr(root.q), dtype=float).reshape(-1)[:4]
        u.button.set_root_pose(sapien.Pose(p=[float(xy[0]), float(xy[1]), float(p[2])], q=q.tolist()))
        self.record["button"] = np.round(xy, 3).tolist()

    def reset(self, policy_revision=None, seed=None, episode=0):
        if self.env is not None:
            self.env.close()
        self.env = self.builder.make_env_for_episode(int(episode), **OBS_FLAGS)
        obs, info = self.env.reset()
        g = info["task_goal"]
        self.goal = g[0] if isinstance(g, list) else g
        u = self.env.unwrapped
        self.k = 0
        self.ended, self.press_k, self.pressed = None, None, False
        rng = np.random.default_rng(int(self.inject.get("seed", episode)))
        self.K = int(getattr(u, "stop_time", 0))
        if "k" in self.inject:
            self.K = int(self.inject["k"])
            old = ORD[int(u.stop_time) - 1]
            self.goal = self.goal.replace(f" {old} time", f" {ORD[self.K - 1]} time")
        m = self.inject.get("motion")
        if m:
            u.move_interval = 10 ** 7                 # the original motion and its timeout stay out of the way
            t = _xyz(u.target)[:2]
            self.motion = CubeMotion(m, t, rng)
            self.record["motion"] = {"shape": self.motion.shape, "visit": self.motion.visit, "laps": [round(x, 2) for x in self.motion.laps[:12]],
                                     "phase": round(self.motion.phase, 3), "visits": [round(x, 2) for x in self.motion.visits[:14]],
                                     "target": np.round(t, 3).tolist(), "angle": round(math.degrees(self.motion.ang), 1)}
        if self.inject.get("button") is not None:
            self._move_button(self.inject["button"], rng)
        if self.motion is not None:
            self._set_cube(self.motion.xy(0.0))
            # one zero-motion step is not taken: the reset observation is re-rendered through a hold action below
        self.record["goal"] = self.goal
        self.record["K"] = self.K
        if self.motion is not None or self.inject.get("button") is not None:
            # re-render the reset frame with the injected poses (a hold action at the reset joints)
            qpos = np.asarray(arr(obs["joint_state_list"][-1]), dtype=np.float64).reshape(-1)[:7]
            obs, _, _, _, _ = self.env.step(np.concatenate([qpos, [1.0]]))
            if self.motion is not None:
                self._set_cube(self.motion.xy(0.0))
                obs, _, _, _, _ = self.env.step(np.concatenate([qpos, [1.0]]))
            self.k0 = int(getattr(u, "elapsed_steps", 0))
        if self.motion is not None and str(self.inject.get("limit")) == "plus":
            # Plus step limit: ceil(1.5 x oracle steps) + 200, the oracle pressing at the k-th visit
            tk = self.motion.visits[self.K - 1] if len(self.motion.visits) >= self.K else 300
            self.max_steps = int(math.ceil(1.5 * (tk + 2))) + 200
            self.record["limit"] = self.max_steps
        self.last = self._packet(obs, extra={"terminated": False, "truncated": False, "status": "ongoing"})
        return self.last

    def observe(self):
        return self.last

    def frames(self, start, count):
        raise RuntimeError("no conditioning video")

    def _judge(self):
        c = self.press_k
        xy = self.motion.xy(c)
        d = float(np.linalg.norm(xy - self.motion.t))
        vis = self.motion.visits
        idx = int(np.argmin([abs(v - c) for v in vis])) + 1 if vis else 0
        ok = d <= 0.06 and idx == self.K
        self.record["judge"] = {"press_step": c, "dist": round(d, 4), "visit": idx, "K": self.K,
                                "visit_time": round(vis[idx - 1], 2) if vis else None, "success": ok}
        return "success" if ok else "fail"

    def step(self, action):
        from robomme.robomme_env.utils.subgoal_evaluate_func import is_button_pressed
        u = self.env.unwrapped
        if self.ended is not None:
            return self.last
        if self.motion is not None and self.press_k is None:
            # the observation of this step shows the cube at the clock after the step (as in the original
            # environment, whose visits appear at observation step = clock); a press stops it there
            self._set_cube(self.motion.xy(self.k + 1))
        obs, _, term, trunc, info = self.env.step(np.asarray(action, dtype=np.float64))
        self.k += 1
        pressed = bool(np.asarray(arr(is_button_pressed(u, obj=u.button))).reshape(-1)[0])
        if self.motion is None:
            if pressed and self.press_k is None:
                self.press_k = self.k
                self.record["press_step"] = self.k
            status = info.get("status", "unknown")
            self.last = self._packet(obs, extra={"terminated": bool(term), "truncated": bool(trunc), "status": status})
            return self.last
        if pressed and self.press_k is None:
            self.press_k = self.k
            self.ended = self._judge()
        if self.ended is None and self.k >= self.max_steps:
            self.ended = "fail"
            self.record["judge"] = {"press_step": None, "timeout": self.k, "K": self.K}
        if self.k % 2 == 0 or self.ended:
            self.record.setdefault("gt", []).append([self.k] + np.round(self.motion.xy(min(self.k, self.press_k or self.k)), 4).tolist())
        status = self.ended or "ongoing"
        self.last = self._packet(obs, extra={"terminated": self.ended is not None, "truncated": False, "status": status})
        return self.last

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None


def main(argv):
    args = list(argv)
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
    sys.path.insert(0, str(HERE.parents[1]))
    from plus_run_sc import run_plus_episode
    sim = FakePlusSC(int(args[2]) if len(args) > 2 else 600, inject=spec)
    opts = dict((spec or {}).get("field_opts", {}), **opts)
    rec = run_plus_episode(sim, out, reset_kwargs={"episode": ep}, video=video, opts=opts)
    (out / "inject.json").write_text(json.dumps(sim.record, indent=1, default=str))
    led = rec.get("ledger") or {}
    print("RESULT", ep, rec.get("status"), rec.get("steps"), "press_step", sim.press_k, rec.get("error"),
          json.dumps({"judge": sim.record.get("judge"), "visits": led.get("visits"), "press": led.get("press")}, default=str))


if __name__ == "__main__":
    main(sys.argv[1:])
