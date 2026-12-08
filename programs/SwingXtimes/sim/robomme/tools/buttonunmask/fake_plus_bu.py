#!/usr/bin/env python3
"""A PlusSim-like object backed by the ORIGINAL RoboMME ButtonUnmask environment (offline tests only).

Serves an original test episode through the PlusSim methods (status, reset, observe, frames, step, close) so that
plus_run_bu.run_plus_episode runs end to end without Plus starts. Packets are those of
tools/buttonunmaskswap/fake_plus_bus.py (front and wrist RGB-D with extrinsics, joints, eef, gripper, task_goal,
max_control_steps, terminated, truncated, status). No conditioning video.

Plus-pattern injection (test harness only; it sets simulator poses, the method sees only the packets):
  waves    {"appear": [12, 56, 100], "cover": [44, 88, 132]}: container i belongs to wave i % n. Its cube (if any)
           is away until the wave's appear step, then stands at its place; the container is away until the
           wave's cover step and then drops onto its place (the Plus demonstrations: cubes appear in waves at
           steps 12 / 56 / 100 and are covered 32 steps later; the original task shows every cube at once and
           covers them at step 32).
  pillar   [x, y, half_x, half_y, height]: a box rendered into the front and wrist RGB-D packets (as in
           fake_plus_bus.py; Plus: about [0.2, -0.025, 0.015, 0.022, 0.30]).
  press_deadline  record whether the button registered before this step (Plus: 90); the harness does not end the
           episode, the record carries `press_step`.
Spec JSON on the command line: --inject '{"waves": {"appear": [12, 56, 100], "cover": [44, 88, 132]},
                                           "pillar": [0.2, -0.025, 0.015, 0.022, 0.30]}'

Usage: fake_plus_bu.py <episode> <out dir> [max_steps] [--video] [--inject '<json>'] [--opts '<json>']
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
from fake_plus_bus import KEYS, OBS_FLAGS, render_box, _xyz  # noqa: E402

AWAY = np.array([10.0, 10.0, -5.0])     # below the floor: an away container must not count as lifted (z > 0.15)


class Waves:
    """Replaces the original lift-and-drop schedule of the containers by the Plus wave schedule."""

    def __init__(self, env, spec):
        self.u = env.unwrapped
        self.appear = [int(a) for a in spec.get("appear", [12, 56, 100])]
        self.cover = [int(c) for c in spec.get("cover", [44, 88, 132])]
        self.n = len(self.appear)
        self.bins = list(self.u.spawned_bins)
        self.cubes = {i: getattr(self.u, f"target_cube_{i}", None) for i in range(min(3, len(self.bins)))}
        self.origin = {}
        self.corigin = {}
        cache = getattr(self.u, "_lift_drop_cache", {})
        for i, b in enumerate(self.bins):
            # the original schedule has already moved the containers away at the reset; their places are in its cache
            ent = next((v for k, v in cache.items() if k[0] == id(b)), None)
            p = np.asarray(ent["origin"], dtype=float) if ent is not None else _xyz(b)
            q = np.asarray(ent["quat"], dtype=float) if ent is not None else np.asarray(arr(b.pose.q), dtype=float).reshape(-1)[:4]
            self.origin[i] = (p, q)
            c = self.cubes.get(i)
            if c is not None:
                self.corigin[i] = (_xyz(c), np.asarray(arr(c.pose.q), dtype=float).reshape(-1)[:4])
        self.wave = {i: i % self.n for i in range(len(self.bins))}

    @staticmethod
    def _tp(actor, p, q):
        import sapien
        actor.set_pose(sapien.Pose(p=[float(v) for v in p], q=[float(v) for v in q]))
        try:
            actor.set_linear_velocity([0, 0, 0])
            actor.set_angular_velocity([0, 0, 0])
        except Exception:
            pass

    def hook(self, env_self, obj, start_step, end_step, cur_step):
        """Called by the patched environment once per container and step (instead of the original schedule)."""
        cur = int(cur_step)
        i = next((k for k, b in enumerate(self.bins) if b is obj), None)
        if i is None:
            return
        w = self.wave[i]
        p0, q0 = self.origin[i]
        if cur < self.cover[w]:
            self._tp(obj, AWAY + [0.3 * i, 0, 0], q0)
        elif cur == self.cover[w]:
            self._tp(obj, p0, q0)
        c = self.cubes.get(i)
        if c is not None:
            cp, cq = self.corigin[i]
            if cur < self.appear[w]:
                self._tp(c, AWAY + [0.3 * i, 1.0, 0], cq)
            elif cur == self.appear[w]:
                self._tp(c, cp, cq)


class FakePlusBU:
    def __init__(self, max_steps: int = 1100, inject: dict | None = None):
        self.builder = make_builder("ButtonUnmask", max_steps=max_steps)
        self.max_steps = max_steps
        self.inject = inject or {}
        self.env, self.last, self.goal, self.k = None, None, None, 0
        self.record = {"spec": self.inject}
        self.waves = None

    def status(self):
        return {"backend": "original RoboMME ButtonUnmask (offline test)"}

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
        u = self.env.unwrapped
        if self.inject.get("waves"):
            self.waves = Waves(self.env, self.inject["waves"])
            mod = sys.modules[type(u).__module__]
            w = self.waves
            mod.lift_and_drop_objects_back_to_original = lambda s, obj, start_step, end_step, cur_step: \
                w.hook(s, obj, start_step, end_step, cur_step)
            self.record["waves"] = {"wave_of_bin": w.wave, "cubes": {i: c is not None for i, c in w.cubes.items()}}
        self.record["colors"] = list(getattr(u, "color_names", []))
        self.record["bins"] = [np.round(_xyz(b), 3).tolist() for b in u.spawned_bins]
        self.last = self._packet(obs, extra={"terminated": False, "truncated": False, "status": "ongoing"})
        return self.last

    def observe(self):
        return self.last

    def frames(self, start, count):
        raise RuntimeError("no conditioning video")

    def step(self, action):
        u = self.env.unwrapped
        if self.k % 2 == 0:                         # harness ground truth for offline diagnosis only
            self.record.setdefault("gt", []).append(
                [self.k] + [np.round(_xyz(b), 3).tolist() for b in u.spawned_bins[:6]])
        self.k += 1
        obs, _, term, trunc, info = self.env.step(np.asarray(action, dtype=np.float64))
        if "press_step" not in self.record:
            try:
                from robomme.robomme_env.utils.subgoal_evaluate_func import is_button_pressed
                if bool(np.asarray(arr(is_button_pressed(u, obj=u.button_left))).reshape(-1)[0]):
                    self.record["press_step"] = self.k - 1
            except Exception as exc:
                self.record["press_check_error"] = repr(exc)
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
    from plus_run_bu import run_plus_episode
    sim = FakePlusBU(int(args[2]) if len(args) > 2 else 1100, inject=spec)
    rec = run_plus_episode(sim, out, reset_kwargs={"episode": ep}, video=video, opts=opts)
    (out / "inject.json").write_text(json.dumps(sim.record, indent=1, default=str))
    led = rec.get("ledger") or {}
    print("RESULT", ep, rec.get("status"), rec.get("steps"), "press_step", sim.record.get("press_step"), rec.get("error"),
          json.dumps({k: led.get(k) for k in ("presses", "picks", "premise", "binding")}, default=str))
