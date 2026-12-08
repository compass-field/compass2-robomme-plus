#!/usr/bin/env python3
"""A PlusSim-like object backed by the ORIGINAL RoboMME VideoPlaceButton or VideoPlaceOrder environment (offline tests only).

It serves an original test episode through the PlusSim methods (status, reset, observe, frames, step, close)
so that plus_run.run_plus_episode can be tested end to end without spending Plus starts. Packets are plain
dicts of one observation (obs/front_rgb, obs/front_depth, obs/wrist_rgb, obs/joint_state, obs/eef_state,
obs/gripper_state, obs/front_camera_extrinsic, task_goal, max_control_steps, terminated, truncated, status).
The conditioning video is the observation history of the reset (all frames before the last one).

Scene-change injection (test harness only): `inject` moves target disks during execution, so that the premise
path of the field (tasks/vpb_premises.py) can be exercised on the free simulator. The injector itself reads and
sets simulator poses (it is the harness, not the method); the method sees only the observation packets. The
success check of the original environment follows the disk actor, so a moved target disk must be followed.
Spec (dict, or JSON on the command line with --inject):
  kind     swap    the target disk and another disk exchange places by a half turn about their midpoint
           lane    the same pair exchanges places by the original RoboMME two-lane slide (not point-symmetric)
           move    one disk (`who`) slides in a straight line to a free spot and stays there
           move2   the target disk and another disk slide to two free spots at once
           wander  one disk (`who`) moves through free spots for `dur` steps, then stops
           endless one disk (`who`) keeps moving through free spots until the episode ends
           swap2   two pairs exchange at once: the target with one disk, two other disks with each other (as in 6 of
                   the 30 motion windows of the hard Plus demonstration's conditioning video)
           chain   the target exchanges with disk B, `gap` still steps later (default 9, the shortest still gap
                   between exchanges in the Plus demonstrations) the target, now on B's place, exchanges with C
           slidein the target slides to a free spot while another disk slides onto the target's place, starting
                   `lag` steps later (default 10)
  wide     swap/swap2/chain: half-width (m) of the half-turn path across the pair axis; default 0.6 x half the
           pair distance (v2). The Plus demonstrations swing 0.10-0.26 m across the axis (work/v3/plus_swaps.py).
  who      target | other (default target; for swap/lane, other = a pair of two non-target disks)
  dur      steps of the motion (default 30)
  at       lifted: once the target cube is held 6 cm above the table; over: once the TCP is within 5 cm (xy)
           of the target disk with the cube lifted; step: at execution step `step`
  delay    steps after the trigger (default 0)

Both tasks name their disks and cubes alike (targets, target_target, all_cubes, target_cube, cap_link), so the
injector serves both. --task VideoPlaceOrder runs the VideoPlaceOrder runner (plus_run_vpo.run_plus_episode).

Usage: fake_plus_sim.py <episode> <out dir> [max_steps] [--video] [--task <Task>] [--inject '<json>']
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from runtime import OBS_FLAGS, arr, make_builder  # noqa: E402

KEYS = (("front_rgb", "front_rgb_list"), ("front_depth", "front_depth_list"), ("wrist_rgb", "wrist_rgb_list"),
        ("joint_state", "joint_state_list"), ("eef_state", "eef_state_list"), ("gripper_state", "gripper_state_list"),
        ("front_camera_extrinsic", "front_camera_extrinsic_list"))


def _xyz(actor):
    return np.asarray(arr(actor.pose.p), dtype=float).reshape(-1)[:3]


class Injector:
    """Moves target disks of the original environment during execution (ground truth: harness only)."""

    def __init__(self, env, spec: dict, log=print):
        self.u = env.unwrapped
        self.spec = dict(spec)
        self.kind = self.spec["kind"]
        self.dur = int(self.spec.get("dur", 30))
        self.rng = np.random.default_rng(int(self.spec.get("seed", 0)))
        self.log = log
        self.t_trig, self.paths, self.done = None, None, False
        self.segs = None                  # [(offset steps, dur, [(disk, path)])]; None: one segment of self.paths
        self.record = {"spec": self.spec}

    # ---- scene geometry (ground truth) ----
    def _obstacles(self, skip=()):
        pts = [_xyz(c)[:2] for c in self.u.all_cubes]
        pts += [_xyz(d)[:2] for d in self.u.targets if all(d is not s for s in skip)]
        try:
            pts.append(_xyz(self.u.cap_link[0])[:2])
        except Exception:
            pass
        return pts

    def free_spot(self, skip=(), extra=(), clear=0.11):
        """A free table spot (x in [-0.28, 0.08], y in [-0.24, 0.24]) at least `clear` from every object."""
        obst = self._obstacles(skip) + list(extra)
        best, best_d = None, -1.0
        for _ in range(400):
            c = np.array([self.rng.uniform(-0.28, 0.08), self.rng.uniform(-0.24, 0.24)])
            d = min((float(np.linalg.norm(c - o)) for o in obst), default=1.0)
            if d >= clear:
                return c
            if d > best_d:
                best, best_d = c, d
        return best

    def _set(self, disk, xy):
        import sapien
        p = _xyz(disk)
        q = np.asarray(arr(disk.pose.q), dtype=float).reshape(-1)[:4]
        disk.set_pose(sapien.Pose(p=[float(xy[0]), float(xy[1]), float(p[2])], q=q.tolist()))

    def _other(self):
        others = [d for d in self.u.targets if d is not self.u.target_target]
        return others[int(self.rng.integers(len(others)))]

    # ---- trigger and motion ----
    def _triggered(self, k):
        at = self.spec.get("at", "lifted")
        if at == "step":
            return k >= int(self.spec.get("step", 0))
        cube = _xyz(self.u.target_cube)
        if cube[2] < 0.06:
            return False
        if at == "lifted":
            return True
        tcp = np.asarray(arr(self.u.agent.tcp.pose.p), dtype=float).reshape(-1)[:2]
        return float(np.linalg.norm(tcp - _xyz(self.u.target_target)[:2])) < 0.05

    def _plan(self):
        tgt = self.u.target_target
        who = tgt if self.spec.get("who", "target") == "target" else self._other()
        self.record.update(trigger_step=self.t_trig, mover="target" if who is tgt else "other")
        if self.kind in ("swap", "lane"):
            a, b = tgt, self._other()
            if self.spec.get("who", "target") != "target":          # a pair of two other disks
                others = [d for d in self.u.targets if d is not tgt]
                a, b = others[0], others[1]
                self.record["mover"] = "other"
            pa, pb = _xyz(a)[:2], _xyz(b)[:2]
            self.paths = [(a, ("pair", pa, pb)), (b, ("pair", pb, pa))]
            self.record.update(a=pa.round(3).tolist(), b=pb.round(3).tolist())
        elif self.kind == "move":
            dst = self.free_spot(skip=(who,))
            self.paths = [(who, ("line", [_xyz(who)[:2], dst]))]
            self.record.update(src=_xyz(who)[:2].round(3).tolist(), dst=dst.round(3).tolist())
        elif self.kind == "move2":
            b = self._other()
            d1 = self.free_spot(skip=(tgt, b))
            d2 = self.free_spot(skip=(tgt, b), extra=[d1])
            self.paths = [(tgt, ("line", [_xyz(tgt)[:2], d1])), (b, ("line", [_xyz(b)[:2], d2]))]
            self.record.update(target_dst=d1.round(3).tolist(), other_dst=d2.round(3).tolist())
        elif self.kind == "swap2":
            b = self._other()
            rest = [d for d in self.u.targets if d is not tgt and d is not b]
            c, d = rest[0], rest[1]
            P = {id(x): _xyz(x)[:2] for x in (tgt, b, c, d)}
            self.paths = [(tgt, ("pair", P[id(tgt)], P[id(b)])), (b, ("pair", P[id(b)], P[id(tgt)])),
                          (c, ("pair", P[id(c)], P[id(d)])), (d, ("pair", P[id(d)], P[id(c)]))]
            self.record.update(target_pair=[P[id(tgt)].round(3).tolist(), P[id(b)].round(3).tolist()],
                               other_pair=[P[id(c)].round(3).tolist(), P[id(d)].round(3).tolist()])
        elif self.kind == "chain":
            b = self._other()
            c = next(x for x in self.u.targets if x is not tgt and x is not b)
            pa, pb, pc = _xyz(tgt)[:2], _xyz(b)[:2], _xyz(c)[:2]
            gap = int(self.spec.get("gap", 9))
            self.segs = [(0, self.dur, [(tgt, ("pair", pa, pb)), (b, ("pair", pb, pa))]),
                         (self.dur + gap, self.dur, [(tgt, ("pair", pb, pc)), (c, ("pair", pc, pb))])]
            self.record.update(a=pa.round(3).tolist(), b=pb.round(3).tolist(), c=pc.round(3).tolist(), gap=gap)
        elif self.kind == "slidein":
            b = self._other()
            pa, pb = _xyz(tgt)[:2], _xyz(b)[:2]
            dst = self.free_spot(skip=(tgt, b), extra=[pa])
            lag = int(self.spec.get("lag", 10))
            self.segs = [(0, self.dur, [(tgt, ("line", [pa, dst]))]), (lag, self.dur, [(b, ("line", [pb, pa]))])]
            self.record.update(target_src=pa.round(3).tolist(), target_dst=dst.round(3).tolist(),
                               other_src=pb.round(3).tolist(), lag=lag)
        elif self.kind in ("wander", "endless"):
            pts = [_xyz(who)[:2]]
            for _ in range(12 if self.kind == "wander" else 200):
                pts.append(self.free_spot(skip=(who,), clear=0.10))
            self.paths = [(who, ("line", pts))]
            self.record.update(waypoints=[p.round(3).tolist() for p in pts[:8]])
        self.log(f"[inject] {self.kind} at step {self.t_trig}: {self.record}")

    def _pos(self, path, s):
        """Position along a path at normalised time s in [0, 1] (smoothstep per leg)."""
        if path[0] == "pair":
            _, p0, p1 = path
            m, h = (p0 + p1) / 2, (p0 - p1) / 2
            if self.kind == "lane":
                a = s * s * (3 - 2 * s)
                n = np.array([-(p1 - p0)[1], (p1 - p0)[0]]) / max(np.linalg.norm(p1 - p0), 1e-9)
                return p0 + (p1 - p0) * a + n * 0.1 * math.sin(math.pi * a)
            a = math.pi * (s * s * (3 - 2 * s))           # half turn about the midpoint
            u = h / max(np.linalg.norm(h), 1e-9)
            w = np.array([-u[1], u[0]])
            b = float(self.spec["wide"]) if self.spec.get("wide") else 0.6 * np.linalg.norm(h)
            return m + u * np.linalg.norm(h) * math.cos(a) + w * b * math.sin(a)
        pts = path[1]
        legs = len(pts) - 1
        x = min(s * legs, legs - 1e-9)
        i = int(x)
        f = x - i
        f = f * f * (3 - 2 * f)
        return pts[i] + (pts[i + 1] - pts[i]) * f

    def before_step(self, k):
        """Called before execution step k is simulated."""
        if self.done:
            return
        if self.t_trig is None:
            if not self._triggered(k):
                return
            self.t_trig = k + int(self.spec.get("delay", 0))
        if k < self.t_trig:
            return
        if self.paths is None and self.segs is None:
            self._plan()
        if self.segs is None:
            dur = self.dur
            if self.kind == "endless":
                dur = 25 * (len(self.paths[0][1][1]) - 1)
            self.segs = [(0, dur, self.paths)]
            self.seg_done = [False]
        if not hasattr(self, "seg_done"):
            self.seg_done = [False] * len(self.segs)
        for n, (off, dur, paths) in enumerate(self.segs):
            if self.seg_done[n] or k - self.t_trig < off:
                continue
            s = min(1.0, (k - self.t_trig - off + 1) / dur)
            for disk, path in paths:
                self._set(disk, self._pos(path, s))
            self.seg_done[n] = s >= 1.0
        if all(self.seg_done):
            self.done = True
            self.record["end_step"] = k
            self.record["final_target_xy"] = _xyz(self.u.target_target)[:2].round(3).tolist()
            self.log(f"[inject] motion ended at step {k}; target disk now at {self.record['final_target_xy']}")


class FakePlusSim:
    def __init__(self, max_steps: int = 500, inject: dict | None = None, task: str = "VideoPlaceButton"):
        self.task = task
        self.builder = make_builder(task, max_steps=max_steps)
        self.max_steps = max_steps
        self.inject_spec, self.injector = inject, None
        self.env, self.hist, self.last, self.goal = None, None, None, None
        self.k = 0

    def status(self):
        return {"backend": "original RoboMME (offline test)", "task": self.task}

    def _packet(self, obs, k=-1, extra=None):
        p = {"obs": {name: np.asarray(arr(obs[key][k])) for name, key in KEYS}, "task_goal": self.goal,
             "max_control_steps": self.max_steps}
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
        self.injector = Injector(self.env, self.inject_spec) if self.inject_spec else None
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


if __name__ == "__main__":
    if "--task" in sys.argv and sys.argv[sys.argv.index("--task") + 1] in ("VideoUnmaskSwap", "VideoUnmask"):
        # VideoUnmaskSwap and VideoUnmask have their own fake (front + wrist RGB-D, Plus-pattern injection,
        # plus_run_vus / plus_run_vu); this entry is the one the pool regression runner calls for every task
        import os
        sys.path.insert(0, str(HERE.parent / "videounmaskswap"))
        from fake_plus_vus_vu import main as vus_main
        vus_main(sys.argv[1:], variant=os.environ.get("COMPASS_VUS_VARIANT") or os.environ.get("COMPASS_VPO_VARIANT"))
        sys.exit(0)
    if "--task" in sys.argv and sys.argv[sys.argv.index("--task") + 1] == "InsertPeg":
        # InsertPeg has its own fake (original InsertPeg, Plus-pattern injection, plus_run_ip)
        import os
        sys.path.insert(0, str(HERE.parent / "insertpeg"))
        from fake_plus_ip import main as ip_main
        ip_main(sys.argv[1:], variant=os.environ.get("COMPASS_IP_VARIANT") or os.environ.get("COMPASS_VPO_VARIANT"))
        sys.exit(0)
    if "--task" in sys.argv and sys.argv[sys.argv.index("--task") + 1] == "VideoRepick":
        # VideoRepick has its own fake (front + wrist RGB-D, Plus-pattern injection, plus_run_vr)
        import os
        sys.path.insert(0, str(HERE.parent / "videorepick"))
        from fake_plus_vr import main as vr_main
        vr_main(sys.argv[1:], variant=os.environ.get("COMPASS_VR_VARIANT") or os.environ.get("COMPASS_VPO_VARIANT"))
        sys.exit(0)
    args = [a for a in sys.argv[1:]]
    task = "VideoPlaceButton"
    if "--task" in args:
        i = args.index("--task")
        task = args[i + 1]
        del args[i:i + 2]
    if task == "BinFill":
        # BinFill has its own original-RoboMME harness (tools/binfill/fake_plus_bf.py, same arguments)
        sys.path.insert(0, str(HERE.parent / "binfill"))
        from fake_plus_bf import main as bf_main
        bf_main(args)
        sys.exit(0)
    if task == "ButtonUnmask":
        # the pool regression entry (robomme_pool shard.sh) runs this file for every task: ButtonUnmask has its
        # own original-RoboMME harness (tools/buttonunmask/fake_plus_bu.py, same arguments)
        import runpy
        sys.argv = [str(HERE.parent / "buttonunmask" / "fake_plus_bu.py")] + args
        runpy.run_path(sys.argv[0], run_name="__main__")
        sys.exit(0)
    if task == "SwingXtimes":
        # SwingXtimes has its own original-RoboMME harness (tools/swingxtimes/fake_plus_sx.py, same arguments)
        import os
        sys.path.insert(0, str(HERE.parent / "swingxtimes"))
        from fake_plus_sx import main as sx_main
        sx_main(args, variant=os.environ.get("COMPASS_SX_VARIANT") or os.environ.get("COMPASS_VPO_VARIANT"))
        sys.exit(0)
    if task == "PickHighlight":
        # PickHighlight has its own original-RoboMME harness (tools/pickhighlight/fake_plus_ph.py, same arguments)
        import runpy
        sys.argv = [str(HERE.parent / "pickhighlight" / "fake_plus_ph.py")] + args
        runpy.run_path(sys.argv[0], run_name="__main__")
        sys.exit(0)
    if task == "VideoPlaceOrder":
        from plus_run_vpo import run_plus_episode
    else:
        from plus_run import run_plus_episode
    spec = None
    if "--inject" in args:
        i = args.index("--inject")
        spec = json.loads(args[i + 1])
        del args[i:i + 2]
    video = "--video" in args
    args = [a for a in args if a != "--video"]
    ep, out = int(args[0]), Path(args[1])
    sim = FakePlusSim(int(args[2]) if len(args) > 2 else 500, inject=spec, task=task)
    rec = run_plus_episode(sim, out, reset_kwargs={"episode": ep}, video=video)
    if sim.injector is not None:
        (out / "inject.json").write_text(json.dumps(sim.injector.record, indent=1, default=str))
    print("RESULT", ep, rec.get("status"), rec.get("steps"), rec.get("error"),
          json.dumps((rec.get("ledger") or {}).get("premises")), "inject",
          json.dumps(sim.injector.record if sim.injector else None, default=str))
