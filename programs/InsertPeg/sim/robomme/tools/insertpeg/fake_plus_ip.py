#!/usr/bin/env python3
"""A PlusSim-like object backed by the ORIGINAL RoboMME InsertPeg environment (offline tests only).

Serves an original episode through the PlusSim methods (status, reset, observe, frames, step, close) so that
plus_run_ip.run_plus_episode runs end to end without Plus starts. Packets carry one observation (front and wrist
RGB-D with extrinsics, joints, TCP, gripper), task_goal, max_control_steps, terminated, truncated, status. The
conditioning video is the observation history of the original reset (the demonstration: grasp, insertion, pegs put
back).

Plus-pattern injection (test harness only; it changes the original scene, the method sees only the packets):
  geom   {"rand": 1} draws hole, dy, dz per episode in the Plus demo ranges; or fixed
         {"hole": 0.0106, "dz": 0.012, "dy": 0.0, "pegs": 5, "peg_r": 0.01}: a tighter hole (half width, m; original
         0.017; Plus demos 0.0102-0.0115), its centre offset from the box centre (box-local y = across the axis, z =
         up; Plus demos: hole heights 0.042-0.055 m on a box of the same height), and more look-alike pegs (Plus 4-5).
         The oracle demonstration aims at the offset hole.
  lights {"seed": k, "n": 3, "r": 45}: large bright moving spotlights blended into the RGB of every packet (Plus easy
         `light_overexposure`; RGB only).
  shift  {"dist": 0.03}: after the video, the grasped peg is moved by `dist` (m) along a random direction before
         control starts (a layout that does not match the video; tests the premise check).
The control step limit (`max_control_steps`) counts control steps only. Spec JSON:
  --inject '{"geom": {"hole": 0.0106, "dz": 0.012, "pegs": 5}, "lights": {"seed": 3}}'

Usage: fake_plus_ip.py <episode> <out dir> [max_steps] [--video] [--variant plus|c1] [--inject '<json>'] [--opts '<json>']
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

_PATCHED = {}
PARK = [1.5, 1.5, -0.5]


def install_geometry(spec):
    """Patch the original InsertPeg scene builder and oracle for the Plus-like geometry of `spec` (harness only)."""
    import sapien
    import torch
    import importlib
    M = importlib.import_module("robomme.robomme_env.InsertPeg")
    if "load" not in _PATCHED:
        _PATCHED["load"] = M.InsertPeg._load_scene
        _PATCHED["insert"] = M.insert_peg
    hole = float(spec.get("hole", 0.017))
    dy, dz = float(spec.get("dy", 0.0)), float(spec.get("dz", 0.0))
    npeg = int(spec.get("pegs", 3))
    vhole = float(spec.get("video_hole", 0.017))
    vdy, vdz = float(spec.get("vdy", 0.0)), float(spec.get("vdz", 0.0))

    def _box(self, inner, center, name, park=False):
        """build_box_with_hole of the original benchmark with a name and an optional parking pose."""
        builder = self.scene.create_actor_builder()
        outer, depth = 0.04, self.length
        thickness = (outer - inner) * 0.5
        hc = [x * 0.5 for x in center]
        half_sizes = [[depth, thickness - hc[0], outer], [depth, thickness + hc[0], outer],
                      [depth, outer, thickness - hc[1]], [depth, outer, thickness + hc[1]]]
        off = thickness + inner
        poses = [sapien.Pose([0, off + hc[0], 0]), sapien.Pose([0, -off + hc[0], 0]),
                 sapien.Pose([0, 0, off + hc[1]]), sapien.Pose([0, 0, -off + hc[1]])]
        mat = sapien.render.RenderMaterial(base_color=[1.0, 0.82, 0.54, 1.0], roughness=0.5, specular=0.5)
        for hs, ps in zip(half_sizes, poses):
            builder.add_box_collision(ps, hs)
            builder.add_box_visual(ps, hs, material=mat)
        if park:
            builder.initial_pose = sapien.Pose(p=PARK)
        return builder.build_kinematic(name)
    peg_r = float(spec.get("peg_r", 0.01))

    def _load_scene(self, options):
        self.table_scene = M.TableSceneBuilder(self, robot_init_qpos_noise=0)
        self.table_scene.build()
        torch.rand(1, generator=self._hb_generator)
        torch.rand(1, generator=self._hb_generator)
        self.length, self.radius = 0.05, peg_r
        self.pegs, self.peg_heads, self.peg_tails, self._peg_initial_poses = [], [], [], []
        head = torch.rand(3, generator=self._hb_generator).tolist()
        tail = [1.0 - c for c in head]
        for k in range(npeg):
            pose = sapien.Pose(p=[self.length / 2, -0.15 - 0.1 * (1 - k), self.radius], q=[1, 0, 0, 0])
            peg, ph, pt = M.build_peg(self, length=self.length, radius=self.radius, initial_pose=pose,
                                      name=f"peg_{k}", head_color=head, tail_color=tail)
            self.pegs.append(peg)
            self.peg_heads.append(ph)
            self.peg_tails.append(pt)
            self._peg_initial_poses.append(pose)
        torch.randint(0, 3, (1,), generator=self._hb_generator)
        self.peg, self.peg_head, self.peg_tail = self.pegs[0], self.peg_heads[0], self.peg_tails[0]
        self._peg_initial_pose = self._peg_initial_poses[0]
        # hole offset: box-local y (across the axis), z (up); the box stands with its centre at 0.04.
        # Plus moves the hole between the video and the execution: the video box (the oracle inserts into it; its
        # hole keeps the original width, the oracle does not insert into a tight hole) is swapped for the
        # execution box (tight hole, other offset) right after the video (FakePlusIp.reset)
        self.box = _box(self, vhole, [vdy, vdz], "box_with_hole")
        self.box_exec = _box(self, hole, [dy, dz], "box_with_hole_exec", park=True)
        self._hole_offset = (vdy, vdz)
        self._hole_offset_exec = (dy, dz)
        self.reset_in_proecess = False

    class _BoxProxy:
        def __init__(self, box, off):
            self._box, self._off = box, off

        @property
        def pose(self):
            return self._box.pose * sapien.Pose([0.0, self._off[0], self._off[1]])

        def __getattr__(self, k):
            return getattr(self._box, k)

    def insert_peg(env, planner, *a, **kw):
        off = getattr(env, "_hole_offset", (0.0, 0.0))
        real = env.box
        env.box = _BoxProxy(real, off)
        try:
            return _PATCHED["insert"](env, planner, *a, **kw)
        finally:
            env.box = real

    M.InsertPeg._load_scene = _load_scene
    M.insert_peg = insert_peg


def uninstall_geometry():
    import importlib
    M = importlib.import_module("robomme.robomme_env.InsertPeg")
    if "load" in _PATCHED:
        M.InsertPeg._load_scene = _PATCHED["load"]
        M.insert_peg = _PATCHED["insert"]


def lights(rgb, k, spec):
    """Blend large bright moving spotlights (warm white) into an RGB image (frame counter k; deterministic)."""
    rng = np.random.default_rng(int(spec.get("seed", 0)))
    h, w = rgb.shape[:2]
    v, u = np.mgrid[0:h, 0:w]
    lit = np.zeros((h, w), dtype=float)
    for _ in range(int(spec.get("n", 3))):
        cu, cv = rng.uniform(0, w), rng.uniform(0, h)
        du, dv = rng.uniform(-0.5, 0.5, size=2)
        R = float(spec.get("r", 45)) * rng.uniform(0.8, 1.3)
        cu, cv = (cu + du * k) % w, (cv + dv * k) % h
        d2 = ((u - cu) ** 2 + (v - cv) ** 2) / R ** 2
        lit = np.maximum(lit, np.clip(1.2 - d2, 0, 1))
    out = rgb.astype(float) * (1 + 1.6 * lit[..., None]) + 60 * lit[..., None]
    return out.clip(0, 255).astype(np.uint8)


def _yaw_q(q):
    w, x, y, z = q[:4]
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


class FakePlusIp:
    def __init__(self, max_steps: int = 800, inject: dict | None = None):
        self.max_steps = max_steps
        self.inject = inject or {}
        self.n_obs = 0
        if self.inject.get("geom"):
            install_geometry(self.inject["geom"])
        else:
            uninstall_geometry()
        self.builder = make_builder("InsertPeg", max_steps=max_steps + 10)
        self.env, self.last, self.goal, self.k = None, None, None, 0
        self.video = []
        self.record = {"spec": self.inject}

    def status(self):
        return {"backend": "original RoboMME InsertPeg (offline test)"}

    def _obs1(self, obs, k=-1):
        o = {name: np.asarray(arr(obs[key][k])) for name, key in KEYS if key in obs}
        if self.inject.get("lights"):
            for cam in ("front_rgb", "wrist_rgb"):
                if cam in o:
                    o[cam] = lights(o[cam], self.n_obs, self.inject["lights"])
        self.n_obs += 1
        return o

    def _packet(self, o, extra=None):
        p = {"obs": o, "task_goal": self.goal, "max_control_steps": self.max_steps}
        p.update(extra or {})
        return p

    def _gt(self):
        u = self.env.unwrapped
        g = {"box": np.round(_xyz(u.box), 4).tolist(), "grasp_end": np.round(_xyz(u.grasp_target), 4).tolist(),
             "insert_end": np.round(_xyz(u.insert_target), 4).tolist(), "side": u.insert_way,
             "near_far": u.grasp_target_distance, "pegs": [np.round(_xyz(p), 3).tolist() for p in u.pegs],
             "hole_offset": list(getattr(u, "_hole_offset_exec", getattr(u, "_hole_offset", (0.0, 0.0)))),
             "box_yaw": round(float(np.degrees(_yaw_q(np.asarray(arr(u.box.pose.q), dtype=float).reshape(-1)))), 2)}
        return g

    def reset(self, policy_revision=None, seed=None, episode=0):
        if self.env is not None:
            self.env.close()
        geom = self.inject.get("geom")
        if geom and geom.get("rand"):
            # per-episode Plus-like hole: half width 10.2-11.6 mm, offset across +-10 mm, up 2-20 mm (demos)
            r = np.random.default_rng(1000 + int(episode))
            g = dict(geom, hole=float(r.uniform(0.0102, 0.0116)), dy=float(r.uniform(-0.010, 0.010)),
                     dz=float(r.uniform(0.002, 0.020)), vdy=float(r.uniform(-0.006, 0.006)),
                     vdz=float(r.uniform(0.0, 0.006)))
            install_geometry(g)
            self.record["geom"] = g
        self.env = self.builder.make_env_for_episode(int(episode), **OBS_FLAGS)
        obs, info = self.env.reset()
        g = info["task_goal"]
        self.goal = g[0] if isinstance(g, list) else g
        n = len(obs["front_rgb_list"])
        self.video = [self._obs1(obs, k) for k in range(n - 1)]
        last = obs
        u = self.env.unwrapped
        if getattr(u, "box_exec", None) is not None:
            import sapien
            pose = u.box.pose
            p = np.asarray(arr(pose.p), dtype=float).reshape(-1)
            q = np.asarray(arr(pose.q), dtype=float).reshape(-1)
            u.box_exec.set_pose(sapien.Pose(p=p.tolist(), q=q.tolist()))
            u.box.set_pose(sapien.Pose(p=PARK))
            u.box_video, u.box = u.box, u.box_exec
            q7 = np.asarray(arr(obs["joint_state_list"][-1]), dtype=float).reshape(-1)[:7]
            for _ in range(3):
                last, _, _, _, _ = self.env.step(np.concatenate([q7, [1.0]]))
        sh = self.inject.get("shift")
        if sh:
            import sapien
            u = self.env.unwrapped
            rng = np.random.default_rng(int(episode))
            a = rng.uniform(0, 2 * np.pi)
            p = np.asarray(arr(u.peg.pose.p), dtype=float).reshape(-1)
            q = np.asarray(arr(u.peg.pose.q), dtype=float).reshape(-1)
            d = float(sh.get("dist", 0.03))
            u.peg.set_pose(sapien.Pose(p=[p[0] + d * np.cos(a), p[1] + d * np.sin(a), p[2]], q=q.tolist()))
            for _ in range(5):
                q7 = np.asarray(arr(obs["joint_state_list"][-1]), dtype=float).reshape(-1)[:7]
                last, _, _, _, _ = self.env.step(np.concatenate([q7, [1.0]]))
        self.record["gt"] = self._gt()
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
        self.k += 1
        obs, _, term, trunc, info = self.env.step(np.asarray(action, dtype=np.float64))
        trunc = bool(trunc) or self.k >= self.max_steps
        st = info.get("status", "unknown")
        if trunc and not term:
            st = "timeout"
        self.last = self._packet(self._obs1(obs, -1), extra={"terminated": bool(term), "truncated": trunc, "status": st})
        u = self.env.unwrapped
        self.record.setdefault("traj", []).append(
            [self.k] + [round(float(x), 5) for x in np.concatenate([_xyz(u.insert_target), _xyz(u.grasp_target),
                                                                     np.asarray(arr(u.agent.tcp.pose.p), dtype=float).reshape(-1)[:3]])])
        if term or trunc:
            u = self.env.unwrapped
            self.record["end"] = {"step": self.k, "status": st, "insert_end": np.round(_xyz(u.insert_target), 4).tolist(),
                                  "grasp_end": np.round(_xyz(u.grasp_target), 4).tolist(),
                                  "tcp": np.round(np.asarray(arr(u.agent.tcp.pose.p), dtype=float).reshape(-1), 4).tolist()}
        return self.last

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None


def main(argv, variant=None):
    """CLI: <episode> <out dir> [max_steps] [--video] [--variant plus|c1] [--inject '<json>'] [--opts '<json>']
    (also reached through tools/videoplacebutton/fake_plus_sim.py --task InsertPeg, the pool runner's entry)."""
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
    from plus_run_ip import run_plus_episode
    sim = FakePlusIp(int(args[2]) if len(args) > 2 else 800, inject=spec)
    rec = run_plus_episode(sim, out, reset_kwargs={"episode": ep}, video=video, opts=opts, variant=variant)
    out.mkdir(parents=True, exist_ok=True)
    (out / "inject.json").write_text(json.dumps(sim.record, indent=1, default=str))
    led = rec.get("ledger") or {}
    print("RESULT", ep, rec.get("status"), rec.get("steps"), rec.get("error"),
          json.dumps({k: led.get(k) for k in ("stage", "grasp", "inserts", "fallbacks")}, default=str),
          "gt", json.dumps(sim.record.get("gt", {}).get("side")), json.dumps(sim.record.get("end"), default=str))


if __name__ == "__main__":
    main(sys.argv[1:])
