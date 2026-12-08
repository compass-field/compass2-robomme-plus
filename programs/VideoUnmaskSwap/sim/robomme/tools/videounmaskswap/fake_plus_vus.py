#!/usr/bin/env python3
"""A PlusSim-like object backed by the ORIGINAL RoboMME VideoUnmaskSwap or VideoUnmask environment (offline tests only).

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
  pillars  [[x, y, half_x, half_y, height], ...]: several such boxes (VideoUnmask Plus medium/hard: two pillars).
  rings    {"seed": k, "period": p}: bright concentric ring patterns of light blended into the front and wrist RGB of
           every packet (video and control), drifting and switching on and off with period p frames (Plus hard
           `light_ring_pattern`; RGB only, depth unchanged).
  tip      {"step": N, "offset": [dx, dy]}: at control step N the container hiding the first cube the instruction
           names is knocked onto its side (rotated 90 degrees about the world x axis) and moved by (dx, dy) (default
           [0, 0.06]): a slipped grasp tipping the target over (Plus hard start s2, original ep 30).
  extra    {"n": N, "seed": k, "drop": f, "colours": [...]}: N phantom containers (rendered boxes, 4.75 cm, top 0.0735 m)
           on free table spots, each over a phantom cube of the given colours (default distractor colours) that is
           rendered in the video frames before fraction f of the video and covered from then on (other container and
           cube counts; the robot cannot touch them).
  split    "train" or "val": an episode of another split of the original benchmark (default: test).
  light    {"gain": [r, g, b], "scale": s, "spot": radius px, "seed": k}: coloured / dim / spot lighting of every RGB
           packet (video and control; depth unchanged).
  blind    {"from": f, "len": L}: L video frames from fraction f of the video are black with no depth (a camera
           drop-out while the containers keep moving).
  method_opts  options for the method under test (passed as run_plus_episode opts; not an injection).
  dataset  same as split ("test", "train" or "val"; the VideoUnmaskSwap suites use this key).
  goal     "three" (three ordered red / green / blue steps) or "all" ("all containers hiding <c> cubes" first) or
           "phrase" (other wording): the instruction text the method sees (the original evaluator keeps its own goal:
           success is not meaningful for these, exceptions and fallbacks are).
The control step limit (`max_control_steps`) counts control steps only; the steps of the video extension are not
counted. Spec JSON: --inject '{"video": {"steps": 300, "speed": 0.0035}, "exec": {"steps": 90}, "pillar": [...]}'

Usage: fake_plus_vus.py <episode> <out dir> [max_steps] [--video] [--variant plus|c1] [--task VideoUnmaskSwap|VideoUnmask]
       [--inject '<json>'] [--opts '<json>']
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


def light(rgb, k, spec):
    """Lighting change of an RGB image: per-channel gain and overall scale, and an optional spot light that drifts
    (spot: radius in px; dark outside it). Applied to every packet (video and control), so the policy sees it too."""
    out = rgb.astype(float) * np.asarray(spec.get("gain", [1.0, 1.0, 1.0]), float) * float(spec.get("scale", 1.0))
    r = spec.get("spot")
    if r:
        h, w = rgb.shape[:2]
        rng = np.random.default_rng(int(spec.get("seed", 0)) * 100 + k // 200)
        cu, cv = rng.uniform(0.2 * w, 0.8 * w), rng.uniform(0.2 * h, 0.8 * h)
        v, u = np.mgrid[0:h, 0:w]
        out = out * (0.3 + np.exp(-((u - cu) ** 2 + (v - cv) ** 2) / (2.0 * float(r) ** 2)))[..., None]
    return out.clip(0, 255).astype(np.uint8)


def rings(rgb, k, spec):
    """Blend bright concentric light rings into an RGB image (frame counter k; deterministic per spec seed)."""
    period = int(spec.get("period", 40))
    if (k // period) % 2 == 1:                     # off half of the time
        return rgb
    rng = np.random.default_rng(int(spec.get("seed", 0)) * 1000 + k // period)
    h, w = rgb.shape[:2]
    v, u = np.mgrid[0:h, 0:w]
    lit = np.zeros((h, w), dtype=float)
    for _ in range(int(spec.get("n", 6))):
        cu, cv = rng.uniform(0, w), rng.uniform(0, h)
        cu += (k % period) * rng.uniform(-1.5, 1.5)
        cv += (k % period) * rng.uniform(-1.5, 1.5)
        r = np.hypot(u - cu, v - cv)
        R = rng.uniform(18, 40)
        lit = np.maximum(lit, (r < R) * (np.cos(r / R * 3 * np.pi * 2) > 0.3))
    out = rgb.astype(float)
    out = out * (1 - 0.75 * lit[..., None]) + np.array([255.0, 245.0, 215.0]) * 0.75 * lit[..., None]
    return out.clip(0, 255).astype(np.uint8)


class FakePlusVus:
    def __init__(self, max_steps: int = 600, inject: dict | None = None, task: str = "VideoUnmaskSwap"):
        self.max_steps = max_steps
        self.inject = inject or {}
        self.task = task
        self.n_obs = 0
        extra = int(self.inject.get("video", {}).get("steps", 0))
        if self.inject.get("dataset", "test") != "test" and not self.inject.get("split"):
            self.inject["split"] = self.inject["dataset"]
        if self.inject.get("split"):        # another split of the original benchmark ("train": 100, "val": 50 episodes)
            import runtime
            self.builder = runtime.BenchmarkEnvBuilder(env_id=task, dataset=self.inject["split"], action_space="joint_angle",
                                                       gui_render=False, max_steps=max_steps + extra + 10)
        else:
            self.builder = make_builder(task, max_steps=max_steps + extra + 10)
        self.env, self.last, self.goal, self.k = None, None, None, 0
        self.video, self.wander, self.ghosts = [], None, None
        self.record = {"spec": self.inject}

    def status(self):
        return {"backend": f"original RoboMME {self.task} (offline test)"}

    def _obs1(self, obs, k=-1):
        o = {name: np.asarray(arr(obs[key][k])) for name, key in KEYS if key in obs}
        if self.ghosts is not None:
            if not self.ghosts.visible and _down(o):
                self.ghosts.visible = True
            o = self.ghosts.paint(o)
        boxes = _boxes(self.inject.get("pillar")) + list(self.inject.get("pillars", []))
        for box in boxes:
            o["front_rgb"], o["front_depth"] = render_box(o["front_rgb"], o["front_depth"], o["front_camera_extrinsic"], box)
            if "wrist_rgb" in o and "wrist_depth" in o:
                o["wrist_rgb"], o["wrist_depth"] = render_box(o["wrist_rgb"], o["wrist_depth"], o["wrist_camera_extrinsic"], box)
        ph = getattr(self, "phantoms", None)
        if ph:
            nv = max(1, getattr(self, "n_video", 1))
            covered = k < 0 or k >= int(float(self.inject["extra"].get("drop", 0.4)) * nv)
            for xy, colour in ph:
                for cam, dk, ek in (("front_rgb", "front_depth", "front_camera_extrinsic"),
                                    ("wrist_rgb", "wrist_depth", "wrist_camera_extrinsic")):
                    if cam not in o or dk not in o:
                        continue
                    if covered:
                        o[cam], o[dk] = render_box(o[cam], o[dk], o[ek], [xy[0], xy[1], 0.024, 0.024, 0.0735])
                    else:
                        r2, d2 = render_box(o[cam], o[dk], o[ek], [xy[0], xy[1], 0.015, 0.015, 0.03])
                        m = (r2 != o[cam]).any(-1)
                        r2[m] = colour
                        o[cam], o[dk] = r2, d2
        if self.inject.get("rings"):
            for cam in ("front_rgb", "wrist_rgb"):
                if cam in o:
                    o[cam] = rings(o[cam], self.n_obs + (0 if cam == "front_rgb" else 7), self.inject["rings"])
        lt = self.inject.get("light")
        if lt:
            for cam in ("front_rgb", "wrist_rgb"):
                if cam in o:
                    o[cam] = light(o[cam], self.n_obs, lt)
        self.n_obs += 1
        return o

    def _packet(self, o, extra=None):
        p = {"obs": o, "task_goal": self.goal, "max_control_steps": self.max_steps}
        p.update(extra or {})
        return p

    def _real_xy(self):
        return [_xyz(b)[:2] for b in self.env.unwrapped.spawned_bins]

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
        self.n_video = n - 1
        g = self.inject.get("ghosts")
        self.ghosts = Ghosts(g, self._real_xy()) if g else None
        self.phantoms = self._phantoms() if self.inject.get("extra") else None
        gm = self.inject.get("goal")
        if gm == "three":
            self.goal = ("watch the video carefully, then pick up the container hiding the red cube, followed by the one "
                         "hiding the green cube, and finally the one hiding the blue cube")
        elif gm == "all":
            self.goal = ("watch the video carefully, then pick up all containers hiding green cubes, followed by the one "
                         "hiding the red cube, and finally the one hiding the blue cube")
        elif gm == "phrase":
            self.goal = self.goal.replace("watch the video carefully, then", "after the video,").replace(
                "the container hiding", "the box that covers")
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
        bl = self.inject.get("blind")
        if bl:                      # a blind window in the video: black images, no depth (the containers keep moving)
            a = int(float(bl.get("from", 0.5)) * len(self.video))
            for i in range(a, min(len(self.video) - 1, a + int(bl.get("len", 40)))):
                o = dict(self.video[i])
                for k in ("front_rgb", "wrist_rgb"):
                    if k in o:
                        o[k] = np.zeros_like(o[k])
                for k in ("front_depth", "wrist_depth"):
                    if k in o:
                        o[k] = np.zeros_like(o[k])
                self.video[i] = o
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
        tip = self.inject.get("tip")
        if tip is not None and self.k == int(tip.get("step", 30)):
            self._tip(tip)
        if self.k % 10 == 0:
            self._gt(self.k)
        self.k += 1
        obs, _, term, trunc, info = self.env.step(np.asarray(action, dtype=np.float64))
        trunc = bool(trunc) or self.k >= self.max_steps
        self.last = self._packet(self._obs1(obs, -1), extra={"terminated": bool(term), "truncated": trunc,
                                                             "status": info.get("status", "unknown") if not (trunc and not term) else "timeout"})
        return self.last

    def _phantoms(self):
        """Free table spots (>= 10 cm from every container and each other) for the phantom containers."""
        spec = self.inject["extra"]
        rng = np.random.default_rng(int(spec.get("seed", 0)))
        names = {"orange": (255, 140, 0), "yellow": (240, 220, 30), "purple": (140, 50, 200), "black": (25, 25, 25),
                 "white": (235, 235, 235), "red": (220, 20, 20), "green": (20, 200, 40), "blue": (20, 40, 220)}
        cols = list(spec.get("colours", ["orange", "yellow", "purple", "black", "white"]))
        taken = [_xyz(b)[:2] for b in self.env.unwrapped.spawned_bins]
        out = []
        for _ in range(400):
            if len(out) >= int(spec.get("n", 3)):
                break
            xy = np.array([rng.uniform(-0.22, 0.18), rng.uniform(-0.25, 0.25)])
            if all(np.linalg.norm(xy - t) > 0.10 for t in taken):
                taken.append(xy)
                out.append((xy, names.get(cols[len(out) % len(cols)], (255, 140, 0))))
        return out

    def _tip(self, tip):
        import sapien
        u = self.env.unwrapped
        names = list(getattr(u, "color_names", []))
        words = [w.strip(".,").lower() for w in (self.goal or "").split()]
        first = next((w for w in words if w in names), None)
        if first is None:
            return
        if hasattr(u, "selected_bins"):
            b = list(u.selected_bins)[names.index(first)]
        else:                       # VideoUnmask: the container standing over target_cube_<colour>
            c = _xyz(getattr(u, f"target_cube_{first}"))
            b = min(u.spawned_bins, key=lambda x: float(np.linalg.norm(_xyz(x)[:2] - c[:2])))
        p = _xyz(b)
        q = np.asarray(arr(b.pose.q), float).reshape(-1)[:4]
        w1, x1, y1, z1 = np.cos(np.pi / 4), np.sin(np.pi / 4), 0.0, 0.0
        w2, x2, y2, z2 = q
        q2 = [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
              w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]
        dx, dy = tip.get("offset", [0.0, 0.06])
        b.set_pose(sapien.Pose(p=[float(p[0] + dx), float(p[1] + dy), float(p[2]) + 0.01], q=[float(v) for v in q2]))
        self.record["tipped"] = {"colour": first, "step": self.k, "from": np.round(p, 3).tolist()}

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None


def main(argv, variant=None):
    """CLI: <episode> <out dir> [max_steps] [--video] [--variant plus|c1] [--task T] [--inject '<json>'] [--opts '<json>']
    (also reached through tools/videoplacebutton/fake_plus_sim.py --task VideoUnmaskSwap|VideoUnmask, the pool runner's
    entry). --task VideoUnmask runs plus_run_vu.run_plus_episode on the original VideoUnmask environment."""
    args = list(argv)
    spec, opts, task = None, {}, "VideoUnmaskSwap"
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
            elif flag == "--task":
                task = val
    video = "--video" in args
    args = [a for a in args if a != "--video"]
    ep, out = int(args[0]), Path(args[1])
    if spec and "method_opts" in spec:     # method options carried by a suite line (e.g. {"no_ask": true})
        opts = dict(opts, **spec.pop("method_opts"))
    if task == "VideoUnmask":
        from plus_run_vu import run_plus_episode
    else:
        from plus_run_vus import run_plus_episode
    sim = FakePlusVus(int(args[2]) if len(args) > 2 else 600, inject=spec, task=task)
    rec = run_plus_episode(sim, out, reset_kwargs={"episode": ep}, video=video, opts=opts, variant=variant)
    out.mkdir(parents=True, exist_ok=True)
    (out / "inject.json").write_text(json.dumps(sim.record, indent=1, default=str))
    led = rec.get("ledger") or {}
    print("RESULT", ep, rec.get("status"), rec.get("steps"), rec.get("error"),
          json.dumps({k: led.get(k) for k in ("picks", "premise")}, default=str))


if __name__ == "__main__":
    main(sys.argv[1:])
