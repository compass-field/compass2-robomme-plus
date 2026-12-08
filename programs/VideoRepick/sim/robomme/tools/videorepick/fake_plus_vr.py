#!/usr/bin/env python3
"""A PlusSim-like object backed by the ORIGINAL RoboMME VideoRepick environment (offline tests only).

Serves an original test episode through the PlusSim methods (status, reset, observe, frames, step, close) so that
plus_run_vr.run_plus_episode runs end to end without Plus starts. Packets carry one observation (front and wrist RGB-D
with extrinsics, joints, TCP, gripper), task_goal, max_control_steps, terminated, truncated, status. The conditioning
video is the observation history of the original reset (the demonstration pick and put-down, then the original
pairwise exchanges in easy / medium).

Plus-pattern injection (test harness only; it reads and sets simulator poses, the method sees only the packets):
  video    {"steps": M, "speed": s, "seed": k, "pose": [x, y, z]}: after the original reset the robot holds still (at
           `pose` if given: Plus waits at TCP (0, 0, 0.2), then returns to the start pose) for M more steps while
           every cube wanders (smooth random paths, >= `sep` m apart, default 0.055; Plus demonstrations: every object
           wanders at a median 3.6 mm/frame for ~600-720 frames after the put-down); the frames are appended to the
           conditioning video.
  exec     {"steps": D}: the wander continues for the first D control steps (Plus medium / hard: ~60).
  slide    {"dist": 0.15, "steps": 8, "count": 1}: right after the robot releases the target cube (not grasped, TCP
           rising above 0.05 m after a put-down), the cube slides `dist` m in `steps` steps to a free spot (Plus easy
           demonstration: ~15 cm in ~7 steps right after the first put-down); `count` put-downs are followed by a slide.
  pillar   [x, y, half_x, half_y, height]: a box rendered into the front and wrist RGB-D packets (Plus hard: a grey
           pillar near (0.19, 0), 0.30 m tall).
  recolour {"hue": h}: every object takes one hue (crowded look-alikes from the multi-colour layouts)
  patches  {"seed": k}: drifting pink light patches blended into the RGB of every packet (Plus medium
           `light_moving_patches`; RGB only).
  recolour {"grey": "grey" | "white" | "black"}: the objects become unsaturated instead (geometry-first perception).
  tint     [r, g, b]: coloured light over the whole scene (RGB channels scaled; e.g. [1.15, 0.55, 0.45]).
  sample   N: the conditioning video uniformly sampled to at most N frames, both ends kept (frozen-test runtime
           limit: 512).
The control step limit (`max_control_steps`) counts control steps only. Spec JSON:
  --inject '{"video": {"steps": 600, "speed": 0.0036}, "exec": {"steps": 60}, "slide": {}, "pillar": [0.19, 0, 0.015, 0.022, 0.3]}'

Usage: fake_plus_vr.py <episode> <out dir> [max_steps] [--video] [--variant plus|c1] [--inject '<json>'] [--opts '<json>']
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
from fake_plus_bus import KEYS, OBS_FLAGS, _xyz, render_box  # noqa: E402


def recolour(rgb, depth_mm, ext, spec):
    """Give every object on the table one hue (crowded look-alike scenes from the original multi-colour layouts):
    saturated pixels 4-90 mm above the table take hue spec["hue"] (degrees), keeping saturation and brightness."""
    from PIL import Image
    from perception import K_DEFAULT, backproject
    w = backproject(np.asarray(depth_mm, dtype=np.float32).reshape(depth_mm.shape[:2]), np.asarray(ext, float).reshape(-1, 4)[:3],
                    K_DEFAULT)
    z = w[..., 2]
    hsv = np.asarray(Image.fromarray(np.asarray(rgb, dtype=np.uint8)).convert("HSV")).copy()
    m = np.isfinite(z) & (z > 0.004) & (z < 0.09) & (hsv[..., 1] > 0.25 * 255)
    if spec.get("grey") is not None:
        # unsaturated objects: grey (value kept), or white / black ("grey": "white" | "black")
        out = np.asarray(rgb, dtype=float).copy()
        lum = out.mean(-1)
        val = {"white": np.clip(170 + 0.4 * lum, 0, 255), "black": np.clip(18 + 0.12 * lum, 0, 255)}.get(
            spec["grey"], 0.35 * lum + 0.65 * 120.0)
        out[m] = val[m][:, None]
        return out.clip(0, 255).astype(np.uint8)
    hsv[..., 0][m] = int(float(spec.get("hue", 120)) % 360 * 255 / 360)
    return np.asarray(Image.fromarray(hsv, "HSV").convert("RGB"))


def patches(rgb, k, spec):
    """Blend drifting soft pink light patches into an RGB image (frame counter k; deterministic per spec seed)."""
    rng = np.random.default_rng(int(spec.get("seed", 0)))
    h, w = rgb.shape[:2]
    v, u = np.mgrid[0:h, 0:w]
    lit = np.zeros((h, w), dtype=float)
    for _ in range(int(spec.get("n", 7))):
        cu, cv = rng.uniform(0, w), rng.uniform(0, h)
        du, dv = rng.uniform(-0.4, 0.4, size=2)
        R = rng.uniform(15, 35)
        cu, cv = (cu + du * k) % w, (cv + dv * k) % h
        lit = np.maximum(lit, np.exp(-((u - cu) ** 2 + (v - cv) ** 2) / (2 * R ** 2)))
    out = rgb.astype(float)
    a = 0.55 * lit[..., None]
    out = out * (1 - a) + np.array([255.0, 90.0, 200.0]) * a
    return out.clip(0, 255).astype(np.uint8)


class CubeWander:
    """Smooth random motion of every cube at a fixed speed (harness ground truth)."""

    def __init__(self, env, spec, seed_offset=0):
        self.u = env.unwrapped
        self.speed = float(spec.get("speed", 0.0036))
        self.sep = float(spec.get("sep", 0.055))
        self.rng = np.random.default_rng(int(spec.get("seed", 0)) + seed_offset)
        self.cubes = list(self.u.spawned_cubes)
        self.z0 = {id(c): float(_xyz(c)[2]) for c in self.cubes}
        self.vel = {id(c): self.rng.normal(size=2) for c in self.cubes}
        self.button = _xyz(self.u.button_left)[:2]

    def step(self):
        P = {id(c): _xyz(c) for c in self.cubes}
        tcp = np.asarray(arr(self.u.agent.tcp.pose.p), dtype=float).reshape(-1)[:3]
        for c in self.cubes:
            k = id(c)
            p = P[k]
            if p[2] > self.z0[k] + 0.01 or (np.linalg.norm(p[:2] - tcp[:2]) < 0.05 and tcp[2] < 0.10):
                continue                               # lifted or under the gripper: left to the robot
            a = self.rng.normal(size=2) * 0.35
            for c2 in self.cubes:
                if c2 is c:
                    continue
                dv = p[:2] - P[id(c2)][:2]
                dd = float(np.linalg.norm(dv))
                if dd < self.sep + 0.03:
                    a += dv / max(dd, 1e-6) * (self.sep + 0.03 - dd) * 60
            dv = p[:2] - self.button
            dd = float(np.linalg.norm(dv))
            if dd < 0.12:
                a += dv / max(dd, 1e-6) * (0.12 - dd) * 60
            if p[0] < -0.28:
                a[0] += 2.0
            if p[0] > 0.12:
                a[0] -= 2.0
            if abs(p[1]) > 0.24:
                a[1] -= 2.0 * np.sign(p[1])
            v = self.vel[k] + 0.15 * a
            v = v / max(np.linalg.norm(v), 1e-9)
            self.vel[k] = v
            nxt = np.clip(p[:2] + v * self.speed, [-0.30, -0.26], [0.14, 0.26])
            # never into another cube
            if all(np.linalg.norm(nxt - P[id(c2)][:2]) > 0.045 for c2 in self.cubes if c2 is not c):
                set_xy(c, nxt)
                P[k] = np.array([nxt[0], nxt[1], p[2]])


def set_xy(actor, xy):
    import sapien
    p = _xyz(actor)
    q = np.asarray(arr(actor.pose.q), dtype=float).reshape(-1)[:4]
    actor.set_pose(sapien.Pose(p=[float(xy[0]), float(xy[1]), float(p[2])], q=q.tolist()))
    try:
        actor.set_linear_velocity([0, 0, 0])
        actor.set_angular_velocity([0, 0, 0])
    except Exception:
        pass


class FakePlusVr:
    def __init__(self, max_steps: int = 1300, inject: dict | None = None):
        self.max_steps = max_steps
        self.inject = inject or {}
        self.n_obs = 0
        extra = int(self.inject.get("video", {}).get("steps", 0))
        self.builder = make_builder("VideoRepick", max_steps=max_steps + extra + 10)
        self.env, self.last, self.goal, self.k = None, None, None, 0
        self.video, self.wander = [], None
        self.record = {"spec": self.inject, "slides": []}
        self._slide = None
        self._slides_done = 0
        self._was_grasped = False

    def status(self):
        return {"backend": "original RoboMME VideoRepick (offline test)"}

    def _obs1(self, obs, k=-1):
        o = {name: np.asarray(arr(obs[key][k])) for name, key in KEYS if key in obs}
        if self.inject.get("pillar"):
            box = self.inject["pillar"]
            o["front_rgb"], o["front_depth"] = render_box(o["front_rgb"], o["front_depth"], o["front_camera_extrinsic"], box)
            if "wrist_rgb" in o and "wrist_depth" in o:
                o["wrist_rgb"], o["wrist_depth"] = render_box(o["wrist_rgb"], o["wrist_depth"], o["wrist_camera_extrinsic"], box)
        if self.inject.get("recolour"):
            for cam, dk, ek in (("front_rgb", "front_depth", "front_camera_extrinsic"),
                                ("wrist_rgb", "wrist_depth", "wrist_camera_extrinsic")):
                if cam in o and dk in o and ek in o:
                    o[cam] = recolour(o[cam], o[dk], o[ek], self.inject["recolour"])
        if self.inject.get("tint"):
            for cam in ("front_rgb", "wrist_rgb"):
                if cam in o:
                    o[cam] = (o[cam].astype(float) * np.asarray(self.inject["tint"], float)).clip(0, 255).astype(np.uint8)
        if self.inject.get("patches"):
            for cam in ("front_rgb", "wrist_rgb"):
                if cam in o:
                    o[cam] = patches(o[cam], self.n_obs, self.inject["patches"])
        self.n_obs += 1
        return o

    def _packet(self, o, extra=None):
        p = {"obs": o, "task_goal": self.goal, "max_control_steps": self.max_steps}
        p.update(extra or {})
        return p

    def _gt(self, tag):
        u = self.env.unwrapped
        self.record.setdefault("gt", []).append(
            [tag, np.round(_xyz(u.target_cube_1), 3).tolist()] + [np.round(_xyz(c), 3).tolist() for c in u.spawned_cubes])

    def reset(self, policy_revision=None, seed=None, episode=0):
        if self.env is not None:
            self.env.close()
        self.env = self.builder.make_env_for_episode(int(episode), **OBS_FLAGS)
        obs, info = self.env.reset()
        g = info["task_goal"]
        self.goal = g[0] if isinstance(g, list) else g
        n = len(obs["front_rgb_list"])
        self.video = [self._obs1(obs, k) for k in range(n - 1)]
        last = obs
        v = self.inject.get("video")
        if v:
            q = np.asarray(arr(obs["joint_state_list"][-1]), dtype=float).reshape(-1)[:7]
            M = int(v.get("steps", 0))
            plan = [q] * M
            if v.get("pose") is not None:
                # Plus: the robot waits at TCP (0, 0, 0.2) during the wander (its arm hides the table centre from the
                # front camera, the wrist camera sees +-0.2 m), then returns to the start pose before control
                from plus_episode import PlusKinematics
                kin = PlusKinematics()
                tcp = np.asarray(arr(obs["eef_state_list"][-1]), dtype=float).reshape(-1)[:3]
                kin.calibrate(q, tcp)
                q1 = kin.ik(np.asarray(v["pose"], float), kin.fk_pose(q)[1], q)
                if q1 is not None:
                    n = 40
                    go = [q + (q1 - q) * (i + 1) / n for i in range(n)]
                    back = [q1 + (q - q1) * (i + 1) / n for i in range(n)]
                    plan = go + [q1] * max(M - 2 * n, 0) + back
            w = CubeWander(self.env, v)
            self.video.append(self._obs1(obs, -1))
            for i, qi in enumerate(plan):
                if i % 10 == 0:
                    self._gt(f"v{len(self.video)}")
                w.step()
                last, _, _, _, _ = self.env.step(np.concatenate([qi, [1.0]]))
                if i < len(plan) - 1:
                    self.video.append(self._obs1(last, -1))
            self.wander = w
        ns = int(self.inject.get("sample", 0) or 0)
        if ns and len(self.video) > ns:
            keep = sorted(set(np.linspace(0, len(self.video) - 1, ns).round().astype(int).tolist()))
            self.video = [self.video[i] for i in keep]
        self._gt("control_start")
        self.k = 0
        self.last = self._packet(self._obs1(last, -1), extra={"terminated": False, "truncated": False, "status": "ongoing"})
        self.record["video_frames"] = len(self.video)
        self.record["button_gt"] = np.round(_xyz(self.env.unwrapped.button_left), 4).tolist()
        return self.last

    def observe(self):
        return self.last

    def frames(self, start, count):
        idx = range(start, min(len(self.video), start + min(count, 64)))
        return {"frames": [dict(self._packet(self.video[k]), frame_index=k) for k in idx]}

    def _free_spot(self, p, dist):
        u = self.env.unwrapped
        others = [_xyz(c)[:2] for c in u.spawned_cubes if c is not u.target_cube_1]
        btn = _xyz(u.button_left)[:2]
        rng = np.random.default_rng(self.k)
        for _ in range(200):
            a = rng.uniform(0, 2 * np.pi)
            q = p[:2] + dist * np.array([np.cos(a), np.sin(a)])
            if not (-0.28 < q[0] < 0.12 and abs(q[1]) < 0.24):
                continue
            if np.linalg.norm(q - btn) < 0.10 or any(np.linalg.norm(q - o) < 0.07 for o in others):
                continue
            # the path must not cross another cube
            if any(np.linalg.norm(p[:2] + (q - p[:2]) * s - o) < 0.05 for o in others for s in np.linspace(0, 1, 12)):
                continue
            return q
        return None

    def _slide_step(self):
        s = self.inject.get("slide")
        if s is None:
            return
        u = self.env.unwrapped
        t = u.target_cube_1
        grasped = bool(arr(u.agent.is_grasping(t)).reshape(-1)[0])
        tcp = np.asarray(arr(u.agent.tcp.pose.p), dtype=float).reshape(-1)[:3]
        if self._slide is None and self._was_grasped and not grasped and self._slides_done < int(s.get("count", 1)) \
                and _xyz(t)[2] < 0.04:
            p = _xyz(t)
            q = self._free_spot(p, float(s.get("dist", 0.15)))
            if q is not None:
                n = int(s.get("steps", 8))
                self._slide = [p[:2] + (q - p[:2]) * (i + 1) / n for i in range(n)]
                self._slides_done += 1
                self.record["slides"].append({"step": self.k, "from": np.round(p, 3).tolist(), "to": np.round(q, 3).tolist(),
                                              "tcp": np.round(tcp, 3).tolist()})
        self._was_grasped = grasped
        if self._slide:
            set_xy(t, self._slide.pop(0))
            if not self._slide:
                self._slide = None
                self._slide_end = True

    def step(self, action):
        e = self.inject.get("exec")
        if e is not None and self.k < int(e.get("steps", 0)):
            if self.wander is None:
                self.wander = CubeWander(self.env, dict(self.inject.get("video", {}), **e))
            self.wander.step()
        self._slide_step()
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
    (also reached through tools/videoplacebutton/fake_plus_sim.py --task VideoRepick, the pool runner's entry)."""
    args = list(argv)
    spec, opts = None, {}
    for flag in ("--inject", "--opts", "--variant", "--task"):
        if flag in args:
            i = args.index(flag)
            val = args[i + 1]
            del args[i:i + 2]
            if flag == "--inject":
                spec = json.loads(val) if val not in ("none", "") else None
            elif flag == "--opts":
                opts = json.loads(val)
            elif flag == "--variant":
                variant = val
    video = "--video" in args
    args = [a for a in args if a != "--video"]
    ep, out = int(args[0]), Path(args[1])
    from plus_run_vr import run_plus_episode
    sim = FakePlusVr(int(args[2]) if len(args) > 2 else 1300, inject=spec)
    rec = run_plus_episode(sim, out, reset_kwargs={"episode": ep}, video=video, opts=opts, variant=variant)
    out.mkdir(parents=True, exist_ok=True)
    (out / "inject.json").write_text(json.dumps(sim.record, indent=1, default=str))
    led = rec.get("ledger") or {}
    print("RESULT", ep, rec.get("status"), rec.get("steps"), rec.get("error"),
          json.dumps({k: led.get(k) for k in ("cycles", "premise", "target")}, default=str))
    print("BUTTON", ep, sim.record.get("button_gt"), (rec.get("compiled") or {}).get("button"))


if __name__ == "__main__":
    main(sys.argv[1:])
