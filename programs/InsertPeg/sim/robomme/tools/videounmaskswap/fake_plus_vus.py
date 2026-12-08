#!/usr/bin/env python3
"""A PlusSim-like object backed by the ORIGINAL RoboMME VideoUnmaskSwap environment (offline tests only).

Serves an original test episode through the PlusSim methods (status, reset, observe, frames, step, close) so that
plus_run_vus.run_plus_episode runs end to end without Plus starts. Packets carry one observation (front and wrist
RGB-D with extrinsics, joints, TCP, gripper), task_goal, max_control_steps, terminated, truncated, status. The
conditioning video is the observation history of the original reset (cubes, containers down, pairwise swaps).

Plus-pattern injection (test harness only; it reads and sets simulator poses, the method sees only the packets):
  video    {"steps": M, "speed": s, "seed": k}: after the original reset the robot holds still for M more steps
           while every container wanders (tools/buttonunmaskswap/fake_plus_bus.Wander: smooth random paths, 9-10 cm
           apart, cubes carried along); these frames are appended to the conditioning video (Plus: ~716 frames of
           wander after the drop, median 3.4 mm/step).
  exec     {"steps": D, "speed": s, "seed": k}: the wander continues for the first D control steps (Plus demos:
           the containers keep moving ~90-100 steps into the execution, then stop).
  pillar   [x, y, half_x, half_y, height] or a list of such boxes: rendered into the front and wrist RGB-D packets.
  ghosts   {"n": G, "seed": k, "speed": s, "settle": D}: G extra empty containers (5 cm white boxes rendered into
           both cameras, no physics) that appear when the real containers are down in the video, wander with the
           video extension and the first D control steps (default: the `exec` steps), >= 10 cm from every other
           container; more objects for the tracker and the compile, never a target.
  dataset  "test" (default), "train" or "val": the original episode list the episode index refers to.
The control step limit (`max_control_steps`) counts control steps only; the steps of the video extension are not
counted. Spec JSON: --inject '{"video": {"steps": 300, "speed": 0.0035}, "exec": {"steps": 90}, "pillar": [...]}'

Usage: fake_plus_vus.py <episode> <out dir> [max_steps] [--video] [--variant plus|c1] [--inject '<json>'] [--opts '<json>']
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / "buttonunmaskswap"))

from runtime import BenchmarkEnvBuilder, arr  # noqa: E402
from fake_plus_bus import KEYS, OBS_FLAGS, Wander, _xyz, render_box  # noqa: E402

GHOST_HALF, GHOST_TOP = 0.025, 0.073
TABLE = ((-0.30, 0.13), (-0.25, 0.25))


def _boxes(spec):
    if not spec:
        return []
    return [spec] if not isinstance(spec[0], (list, tuple)) else list(spec)


def _down(o):
    """Harness check: are container top faces (z 0.062-0.084) in this frame's front depth?"""
    from perception import backproject
    w = backproject(o["front_depth"], np.asarray(o["front_camera_extrinsic"], float))
    z = w[..., 2]
    ok = np.isfinite(z) & (z > 0.062) & (z < 0.084) & (w[..., 0] > -0.4) & (w[..., 0] < 0.3) & (np.abs(w[..., 1]) < 0.35)
    return int(ok.sum()) > 40


def _paint(rgb, depth, ext, box, side, top):
    """render_box with given colours (white containers instead of the grey pillar)."""
    r2, d2 = render_box(rgb, depth, ext, box)
    hit = np.asarray(d2).squeeze() != np.asarray(depth).squeeze()
    out = rgb.copy()
    out[hit] = side
    istop = hit & np.all(r2 == (170, 175, 185), axis=-1)
    out[istop] = top
    return out, d2


class Ghosts:
    """Rendered empty containers (harness only)."""

    def __init__(self, spec, real_xy):
        self.spec = dict(spec)
        self.rng = np.random.default_rng(int(self.spec.get("seed", 0)) + 1000)
        self.speed = float(self.spec.get("speed", 0.0035))
        self.xy, self.vel = [], []
        for _ in range(int(self.spec.get("n", 2))):
            for _try in range(400):
                p = np.array([self.rng.uniform(*TABLE[0]), self.rng.uniform(*TABLE[1])])
                if all(np.linalg.norm(p - q) > 0.11 for q in list(real_xy) + self.xy):
                    self.xy.append(p)
                    self.vel.append(self.rng.normal(size=2))
                    break
        self.visible = False

    def step(self, real_xy):
        for i, p in enumerate(self.xy):
            a = self.rng.normal(size=2) * 0.35
            for q in list(real_xy) + [x for j, x in enumerate(self.xy) if j != i]:
                dv = p - q
                dd = float(np.linalg.norm(dv))
                if dd < 0.11:
                    a += dv / max(dd, 1e-6) * (0.11 - dd) * 60
            if p[0] < TABLE[0][0]:
                a[0] += 2.0
            if p[0] > TABLE[0][1]:
                a[0] -= 2.0
            if abs(p[1]) > TABLE[1][1]:
                a[1] -= 2.0 * np.sign(p[1])
            v = self.vel[i] + 0.15 * a
            v = v / max(np.linalg.norm(v), 1e-9)
            self.vel[i] = v
            self.xy[i] = np.clip(p + v * self.speed, [TABLE[0][0] - 0.02, -0.27], [TABLE[0][1] + 0.02, 0.27])

    def paint(self, o):
        if not self.visible:
            return o
        for p in self.xy:
            box = [float(p[0]), float(p[1]), GHOST_HALF, GHOST_HALF, GHOST_TOP]
            o["front_rgb"], o["front_depth"] = _paint(o["front_rgb"], o["front_depth"], o["front_camera_extrinsic"], box,
                                                      (205, 205, 210), (238, 238, 242))
            if "wrist_rgb" in o and "wrist_depth" in o:
                o["wrist_rgb"], o["wrist_depth"] = _paint(o["wrist_rgb"], o["wrist_depth"], o["wrist_camera_extrinsic"],
                                                          box, (205, 205, 210), (238, 238, 242))
        return o


class FakePlusVus:
    def __init__(self, max_steps: int = 600, inject: dict | None = None):
        self.max_steps = max_steps
        self.inject = inject or {}
        extra = int(self.inject.get("video", {}).get("steps", 0))
        self.builder = BenchmarkEnvBuilder(env_id="VideoUnmaskSwap", dataset=self.inject.get("dataset", "test"),
                                           action_space="joint_angle", gui_render=False, max_steps=max_steps + extra + 10)
        self.env, self.last, self.goal, self.k = None, None, None, 0
        self.video, self.wander, self.ghosts = [], None, None
        self.record = {"spec": self.inject}

    def status(self):
        return {"backend": "original RoboMME VideoUnmaskSwap (offline test)"}

    def _obs1(self, obs, k=-1):
        o = {name: np.asarray(arr(obs[key][k])) for name, key in KEYS if key in obs}
        if self.ghosts is not None:
            if not self.ghosts.visible and _down(o):
                self.ghosts.visible = True
            o = self.ghosts.paint(o)
        for box in _boxes(self.inject.get("pillar")):
            o["front_rgb"], o["front_depth"] = render_box(o["front_rgb"], o["front_depth"], o["front_camera_extrinsic"], box)
            if "wrist_rgb" in o and "wrist_depth" in o:
                o["wrist_rgb"], o["wrist_depth"] = render_box(o["wrist_rgb"], o["wrist_depth"], o["wrist_camera_extrinsic"], box)
        return o

    def _real_xy(self):
        return [_xyz(b)[:2] for b in self.env.unwrapped.spawned_bins]

    def _packet(self, o, extra=None):
        p = {"obs": o, "task_goal": self.goal, "max_control_steps": self.max_steps}
        p.update(extra or {})
        return p

    def _gt(self, tag):
        u = self.env.unwrapped
        col = {id(b): c for c, b in zip(getattr(u, "color_names", []), getattr(u, "selected_bins", []))}
        self.record.setdefault("gt", []).append(
            [tag] + [[col.get(id(b), "empty")] + np.round(_xyz(b), 3).tolist() for b in u.spawned_bins]
            + ([["ghost"] + np.round(p, 3).tolist() for p in self.ghosts.xy] if self.ghosts is not None else []))

    def reset(self, policy_revision=None, seed=None, episode=0):
        if self.env is not None:
            self.env.close()
        self.env = self.builder.make_env_for_episode(int(episode), **OBS_FLAGS)
        obs, info = self.env.reset()
        g = info["task_goal"]
        self.goal = g[0] if isinstance(g, list) else g
        n = len(obs["front_rgb_list"])
        g = self.inject.get("ghosts")
        self.ghosts = Ghosts(g, self._real_xy()) if g else None
        self.video = [self._obs1(obs, k) for k in range(n - 1)]
        last = obs
        v = self.inject.get("video")
        if v:
            q = np.asarray(arr(obs["joint_state_list"][-1]), dtype=float).reshape(-1)[:7]
            hold = np.concatenate([q, [1.0]])
            w = Wander(self.env, dict(v, freeze=False))
            self.video.append(self._obs1(obs, -1))
            for i in range(int(v.get("steps", 0))):
                w.step()
                if self.ghosts is not None:
                    self.ghosts.step(self._real_xy())
                last, _, _, _, _ = self.env.step(hold)
                if i < int(v.get("steps", 0)) - 1:
                    self.video.append(self._obs1(last, -1))
            self.wander = w
        self._gt("control_start")
        self.k = 0
        self.last = self._packet(self._obs1(last, -1), extra={"terminated": False, "truncated": False, "status": "ongoing"})
        self.record["video_frames"] = len(self.video)
        return self.last

    def observe(self):
        return self.last

    def frames(self, start, count):
        idx = range(start, min(len(self.video), start + min(count, 64)))
        return {"frames": [dict(self._packet(self.video[k]), frame_index=k) for k in idx]}

    def step(self, action):
        e = self.inject.get("exec")
        if e is not None and self.k < int(e.get("steps", 0)):
            if self.wander is None or "speed" in e or "seed" in e:
                if not self.record.get("exec_wander"):
                    self.wander = Wander(self.env, dict(self.inject.get("video", {}), **e))
                    self.record["exec_wander"] = True
            self.wander.step()
        g = self.inject.get("ghosts")
        if self.ghosts is not None and self.k < int(g.get("settle", (e or {}).get("steps", 0))):
            self.ghosts.step(self._real_xy())
        if self.k % 10 == 0:
            self._gt(self.k)
        self.k += 1
        obs, _, term, trunc, info = self.env.step(np.asarray(action, dtype=np.float64))
        trunc = bool(trunc) or self.k >= self.max_steps
        self.last = self._packet(self._obs1(obs, -1), extra={"terminated": bool(term), "truncated": trunc,
                                                             "status": info.get("status", "unknown") if not (trunc and not term) else "timeout"})
        return self.last

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None


def main(argv, variant=None):
    """CLI: <episode> <out dir> [max_steps] [--video] [--variant plus|c1] [--inject '<json>'] [--opts '<json>']
    (also reached through tools/videoplacebutton/fake_plus_sim.py --task VideoUnmaskSwap, the pool runner's entry)."""
    args = list(argv)
    spec, opts = None, {}
    for flag in ("--inject", "--opts", "--variant", "--task"):
        if flag in args:
            i = args.index(flag)
            val = args[i + 1]
            del args[i:i + 2]
            if flag == "--inject":
                spec = json.loads(val)
            elif flag == "--opts":
                opts = json.loads(val)
            elif flag == "--variant":
                variant = val
    video = "--video" in args
    args = [a for a in args if a != "--video"]
    ep, out = int(args[0]), Path(args[1])
    from plus_run_vus import run_plus_episode
    sim = FakePlusVus(int(args[2]) if len(args) > 2 else 600, inject=spec)
    rec = run_plus_episode(sim, out, reset_kwargs={"episode": ep}, video=video, opts=opts, variant=variant)
    out.mkdir(parents=True, exist_ok=True)
    (out / "inject.json").write_text(json.dumps(sim.record, indent=1, default=str))
    led = rec.get("ledger") or {}
    print("RESULT", ep, rec.get("status"), rec.get("steps"), rec.get("error"),
          json.dumps({k: led.get(k) for k in ("picks", "premise")}, default=str))


if __name__ == "__main__":
    main(sys.argv[1:])
