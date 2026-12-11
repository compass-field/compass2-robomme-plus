#!/usr/bin/env python3
"""A PlusSim-like object backed by the ORIGINAL RoboMME environment of a task (offline tests only; no Plus start).

It serves an original RoboMME episode through the PlusSim methods (status, reset, observe, frames, step, close), so
that `plus_run.run_plus_episode` runs end to end on the free simulator. Packets are plain dicts of one observation
(obs/front_rgb, front_depth, wrist_rgb, wrist_depth, joint_state, eef_state, gripper_state, front/wrist camera
extrinsics, task_goal, max_control_steps, terminated, truncated, status). The conditioning video is the observation
history of the reset (all frames before the last one).

Scene-change injection (test harness only). A task registers an injector factory in its registry entry
(`TaskSpec.injector = "tools.<task dir>.inject:make"`). `make(env, spec, log)` returns an object with
  before_step(k)   called before execution step k; it may move objects, change lights, etc.
  patch(obs)       optional; edits the observation dict of a packet (e.g. paints an occluder into RGB-D)
  record           a JSON-able dict written to <out>/inject.json
The injector may read and set ORIGINAL simulator state (it is the harness, not the method); the method under test
sees only the packets. Keep the original environment's own success check consistent with what you inject (if an
injection moves the target, the check must follow it), or the suite measures the harness, not the method.

Usage (the pool regression runner calls exactly this; see the base README):
  fake_plus_sim.py <episode> <out dir> [max_steps] --task <Task> [--inject '<json>'] [--video]
Prints one line `RESULT <episode> <status> <steps> <error> <premises json> inject <inject record json>`.
"""
from __future__ import annotations

import importlib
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


def actor_xyz(actor):
    """World position of a simulator actor (for injectors only)."""
    return np.asarray(arr(actor.pose.p), dtype=float).reshape(-1)[:3]


def load_injector_factory(task: str):
    """The registered injector factory of `task`, or None."""
    from tasks import registry
    spec = registry.TASKS.get(task)
    if spec is None or not spec.injector:
        return None
    mod, fn = spec.injector.split(":")
    return getattr(importlib.import_module(mod), fn)


class FakePlusSim:
    def __init__(self, task: str, max_steps: int = 500, inject: dict | None = None, log=print):
        self.task = task
        self.builder = make_builder(task, max_steps=max_steps)
        self.max_steps = max_steps
        self.inject_spec, self.injector = inject, None
        self.env, self.hist, self.last, self.goal = None, None, None, None
        self.k = 0
        self.log = log

    def status(self):
        return {"backend": "original RoboMME (offline test)", "task": self.task}

    def _packet(self, obs, k=-1, extra=None):
        o = {name: np.asarray(arr(obs[key][k])) for name, key in KEYS if key in obs}
        if self.injector is not None and hasattr(self.injector, "patch"):
            o = self.injector.patch(o) or o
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
        self.hist = obs
        self.k = 0
        self.injector = None
        if self.inject_spec:
            make = load_injector_factory(self.task)
            if make is None:
                raise RuntimeError(f"{self.task}: --inject given but the registry entry names no injector")
            self.injector = make(self.env, dict(self.inject_spec), self.log)
        self.last = self._packet(obs, extra={"terminated": False, "truncated": False, "status": "ongoing"})
        return self.last

    def observe(self):
        return self.last

    def frames(self, start, count):
        n = len(self.hist["front_rgb_list"]) - 1          # the last entry is the first execution frame
        idx = range(start, min(n, start + min(count, 64)))
        return {"frames": [dict(self._packet(self.hist, k), frame_index=k) for k in idx]}

    def step(self, action):
        if self.injector is not None:
            self.injector.before_step(self.k)
        self.k += 1
        obs, _, term, trunc, info = self.env.step(np.asarray(action, dtype=np.float64))
        self.last = self._packet(obs, extra={"terminated": bool(term), "truncated": bool(trunc),
                                             "status": info.get("status", "unknown")})
        return self.last

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None


def main(argv):
    args = list(argv)
    task = None
    if "--task" in args:
        i = args.index("--task")
        task = args[i + 1]
        del args[i:i + 2]
    if task is None:
        raise SystemExit("--task <Task> is required")
    spec = None
    if "--inject" in args:
        i = args.index("--inject")
        spec = json.loads(args[i + 1])
        del args[i:i + 2]
    video = "--video" in args
    args = [a for a in args if a != "--video"]
    ep, out = int(args[0]), Path(args[1])
    from plus_run import run_plus_episode
    sim = FakePlusSim(task, int(args[2]) if len(args) > 2 else 500, inject=spec)
    rec = run_plus_episode(sim, out, task=task, reset_kwargs={"episode": ep}, video=video)
    if sim.injector is not None:
        (out / "inject.json").write_text(json.dumps(getattr(sim.injector, "record", {}), indent=1, default=str))
    print("RESULT", ep, rec.get("status"), rec.get("steps"), rec.get("error"),
          json.dumps((rec.get("ledger") or {}).get("premises"), default=str), "inject",
          json.dumps(getattr(sim.injector, "record", None) if sim.injector else None, default=str))


if __name__ == "__main__":
    main(sys.argv[1:])
