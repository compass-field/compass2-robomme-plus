#!/usr/bin/env python3
"""A PlusSim-like object backed by the ORIGINAL RoboMME PickXtimes environment (offline tests only).

Serves an original test episode through the PlusSim methods (status, reset, observe, frames, step, close) so that
plus_run_px.run_plus_episode runs end to end without Plus starts. Packets are those of
tools/buttonunmaskswap/fake_plus_bus.py (front and wrist RGB-D with extrinsics, joints, eef, gripper, task_goal,
max_control_steps, terminated, truncated, status). No conditioning video (as in the Plus task).

Plus-pattern injection (test harness only; it reads and sets simulator poses, the method sees only the packets):
  repeat  N: the episode asks for N pick-and-place cycles (Plus: 6 or 8; original 1-5); the served instruction uses the
          Plus wording "repeating this pick-and-place action <N> times, then press the button to stop."
  disk    {"axes": [ax, ay], "period": T, "phase": deg, "centre": [cx, cy] (optional), "start": 0, "dir": 1}: the target
          disk glides along an ellipse (Plus medium/hard demonstrations: a closed loop of ~25-30 x 13-16 cm, period
          ~120-160 steps, ~3-8 mm per step) whenever the target cube is not lying on it; it stops while the cube lies on
          it (the cube, lifted before, released below 4.5 cm within R of the disk centre, or the evaluator counted the
          drop) and goes on when the cube is lifted off. Without "centre" the ellipse passes through the disk's spawn position at `phase`. The loop is clipped to
          the reachable table area.
  max_steps is the episode step limit served to the method.
Spec JSON on the command line: --inject '{"repeat": 8, "disk": {"axes": [0.14, 0.08], "period": 130}}'

Usage: fake_plus_px.py <episode> <out dir> [max_steps] [--video] [--inject '<json>'] [--opts '<json>'] [--variant V]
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

WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}
X_LIM, Y_LIM = (-0.22, 0.12), (-0.20, 0.20)     # Plus demonstrations: loops within x -0.20..0.10, y -0.03..0.14


class MovingDisk:
    """Moves the target disk along an ellipse while the cube is not lying on it (see the module docstring)."""

    def __init__(self, env, spec):
        self.u = env.unwrapped
        self.disk = self.u.target
        self.cube = self.u.target_cube
        p0 = _xyz(self.disk)
        self.z = float(p0[2])
        self.q = [float(a) for a in np.asarray(arr(self.disk.pose.q), dtype=float).reshape(-1)[:4]]
        self.ax, self.ay = [float(a) for a in spec.get("axes", [0.14, 0.08])]
        self.T = float(spec.get("period", 130))
        self.dir = float(spec.get("dir", 1))
        self.phase = np.deg2rad(float(spec.get("phase", 0.0)))
        if spec.get("centre") is not None:
            self.c = np.array(spec["centre"], float)
        else:
            self.c = p0[:2] - np.array([self.ax * np.cos(self.phase), self.ay * np.sin(self.phase)])
        # keep the loop on the reachable table
        self.c[0] = float(np.clip(self.c[0], X_LIM[0] + self.ax, X_LIM[1] - self.ax)) if 2 * self.ax < X_LIM[1] - X_LIM[0] \
            else float(np.mean(X_LIM))
        self.c[1] = float(np.clip(self.c[1], Y_LIM[0] + self.ay, Y_LIM[1] - self.ay)) if 2 * self.ay < Y_LIM[1] - Y_LIM[0] \
            else float(np.mean(Y_LIM))
        self.s = 0.0
        self.start = int(spec.get("start", 0))
        self.R = 0.04
        self.moved = 0
        self.stops = 0
        self._was_still = False
        self.armed = self.resting = False
        self._place(self.pos())

    def pos(self):
        a = self.phase + self.dir * 2 * np.pi * self.s / self.T
        return self.c + np.array([self.ax * np.cos(a), self.ay * np.sin(a)])

    def _place(self, xy):
        import sapien
        self.disk.set_pose(sapien.Pose(p=[float(xy[0]), float(xy[1]), self.z], q=self.q))
        try:
            self.disk.set_linear_velocity([0, 0, 0])
            self.disk.set_angular_velocity([0, 0, 0])
        except Exception:
            pass

    def on_disk(self):
        """The cube was put down onto the disk: lifted before (armed), now released low within R of the centre."""
        c = _xyz(self.cube)
        grasped = bool(np.asarray(arr(self.u.agent.is_grasping(self.cube))).reshape(-1)[0])
        if c[2] > 0.05 and grasped:
            self.armed, self.resting = True, False
        if self.armed and not grasped and c[2] < 0.045 and np.linalg.norm(c[:2] - self.pos()) < self.R:
            self.armed, self.resting = False, True
        if self.resting and grasped and c[2] > 0.035:
            self.resting = False             # picked up and lifted off again
        return self.resting

    def step(self, k):
        if k < self.start:
            self._place(self.pos())
            return
        if self.on_disk():
            if not self._was_still:
                self.stops += 1
            self._was_still = True
            # the disk stays under the cube (the kinematic disk would otherwise slide away under it)
            return
        self._was_still = False
        self.s += 1.0
        self.moved += 1
        self._place(self.pos())


class FakePlusPX:
    def __init__(self, max_steps: int = 1300, inject: dict | None = None):
        self.inject = inject or {}
        n = self.inject.get("repeat")
        if n:
            from robomme.robomme_env.PickXtimes import PickXtimes
            PickXtimes.configs = {k: dict(v, number_min=int(n), number_max=int(n)) for k, v in PickXtimes.configs.items()}
        self.builder = make_builder("PickXtimes", max_steps=max_steps)
        self.max_steps = max_steps
        self.env, self.last, self.goal, self.k = None, None, None, 0
        self.record = {"spec": self.inject}
        self.disk = None

    def status(self):
        return {"backend": "original RoboMME PickXtimes (offline test)"}

    def _packet(self, obs, extra=None):
        o = {name: np.asarray(arr(obs[key][-1])) for name, key in KEYS if key in obs}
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
        u = self.env.unwrapped
        if self.inject.get("repeat"):
            n = int(u.num_repeats)
            self.goal = (f"pick up the {u.target_color_name} cube and place it on the target, repeating this pick-and-place "
                         f"action {WORDS.get(n, str(n))} times, then press the button to stop.")
        self.k = 0
        if self.inject.get("disk"):
            self.disk = MovingDisk(self.env, self.inject["disk"])
            # one hold step renders the moved disk into the first packet (not counted as a control step)
            q = np.asarray(arr(obs["joint_state_list"][-1]), dtype=float).reshape(-1)[:7]
            obs, _, _, _, info = self.env.step(np.array(list(q) + [1.0], dtype=np.float64))
            self.record["loop"] = {"centre": np.round(self.disk.c, 3).tolist(), "axes": [self.disk.ax, self.disk.ay],
                                   "period": self.disk.T}
        self.record["repeat"] = int(u.num_repeats)
        self.record["colour"] = u.target_color_name
        self.record["cubes"] = len(u.all_cubes)
        self.last = self._packet(obs, extra={"terminated": False, "truncated": False, "status": "ongoing"})
        return self.last

    def observe(self):
        return self.last

    def frames(self, start, count):
        raise RuntimeError("no conditioning video")

    def step(self, action):
        if self.disk is not None:
            self.disk.step(self.k)
        self.k += 1
        obs, _, term, trunc, info = self.env.step(np.asarray(action, dtype=np.float64))
        st = info.get("status", "unknown")
        u = self.env.unwrapped
        name = getattr(u, "current_task_name", None)        # harness ground truth for offline diagnosis only
        if name is not None and name != self.record.get("subgoal"):
            if self.disk is not None and str(self.record.get("subgoal", "")).startswith("place"):
                # the evaluator counted the drop: the disk stops (Plus demonstrations: 1-2 steps after the release)
                self.disk.armed, self.disk.resting = False, True
            self.record.setdefault("subgoals", []).append([self.k, str(name)])
            self.record["subgoal"] = str(name)
        self.last = self._packet(obs, extra={"terminated": bool(term), "truncated": bool(trunc), "status": st})
        return self.last

    def close(self):
        if self.disk is not None:
            self.record["disk"] = {"moved": self.disk.moved, "stops": self.disk.stops}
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
                spec = None if val in ("none", "null", "") else json.loads(val)
            elif flag == "--opts":
                opts = json.loads(val)
            else:
                variant = val
    video = "--video" in args
    args = [a for a in args if a != "--video"]
    ep, out = int(args[0]), Path(args[1])
    import os
    variant = variant or os.environ.get("COMPASS_PX_VARIANT") or os.environ.get("COMPASS_VPO_VARIANT") or None
    from plus_run_px import run_plus_episode
    sim = FakePlusPX(int(args[2]) if len(args) > 2 else 1300, inject=spec)
    rec = run_plus_episode(sim, out, reset_kwargs={"episode": ep}, video=video, opts=opts, variant=variant)
    sim.close()
    (out / "inject.json").write_text(json.dumps(sim.record, indent=1, default=str))
    led = rec.get("ledger") or {}
    print("RESULT", ep, rec.get("status"), rec.get("steps"), rec.get("error"), "repeat", sim.record.get("repeat"),
          "subgoal", sim.record.get("subgoal"),
          json.dumps({k: led.get(k) for k in ("count", "premise", "pressed_early")}, default=str))


if __name__ == "__main__":
    main()
