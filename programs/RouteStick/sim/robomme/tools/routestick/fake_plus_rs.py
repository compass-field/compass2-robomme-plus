#!/usr/bin/env python3
"""A PlusSim-like object backed by the ORIGINAL RoboMME RouteStick environment (offline tests only).

Serves an original test episode through the PlusSim methods (status, reset, observe, frames, step, close) so that
plus_run_rs.run_plus_episode runs end to end without Plus starts. frames() serves the original conditioning video
(the demonstration frames of the reset observation). Packets are those of tools/buttonunmaskswap/fake_plus_bus.py
(front and wrist RGB-D with extrinsics and intrinsics, joints, eef, gripper, task_goal, max_control_steps, terminated,
truncated, status).

Without --inject the original task, wording, start pose (tip on the first target) and evaluator are served unchanged.

Plus-pattern injection (test harness only; the harness reads and sets simulator poses, the method sees only packets).
Patterns measured on the three released Plus demonstrations (work/ana/, no simulator start):
  plus     {}: Plus execution: after the video the robot is at the Plus home pose (TCP (-0.06, 0, 0.475)) and must go
           to the starting target itself; the Plus wording; boards 1.3x taller (raised: top at 0.13 m); the harness
           judge replaces the original evaluator (below); the step limit is ceil(1.5 oracle) + 200 with the oracle
           estimated as 100 + per_hop * hops (per_hop 70, or 140 with a short stick: the expert's unwinds)
  layout   {"scale": 0.94, "yaw_deg": -6.5, "shift": [0, 0.05]}: the execution layout is the video layout scaled,
           rotated and shifted about the row centre (Plus medium / hard: 0.94 / 0.90, -6.5 / 9.9 deg, 5 cm); any value
           may be "rand" (scale 0.97-1.18: the Plus demos have target spacings 0.145-0.164 m against 0.14 in the original, yaw -12..12 deg, shift up to 5 cm)
  stick    {"short": 0.063}: the stick is shorter by this much (Plus medium / hard 0.063 / 0.053); the native TCP
           (eef_state) stays 0.15 m below the hand, the judge uses the real tip
  route    {"length": [6, 10]}: route lengths (hops) of the original generator (Plus easy: 10 hops)
  activation {"dwell": 15}: a target registers after the tip has stayed this many steps (Plus easy
           `longer_activation`; base 1)
  moving   {"board": "rand", "dist": 0.07, "out": 40, "hold": 30, "back": 40, "trig": 0.03, "side": "rand"}: Plus hard
           `arrival_boards`: when the tip arrives within `trig` of a target next to the board, the board slides `dist`
           across the row (side +1 / -1 of the row normal) in `out` steps, holds, and returns
  gap      {"max": 120}: more than `max` steps without valid drawing (tip below z 0.10) after the first registration
           fail ("prolonged gaps in valid drawing fail")
  seed     random seed of the injection
Judge (with "plus"): a target registers when the real tip is within 0.03 m (xy) and below z 0.08 for `dwell` steps;
the hop's side is the sign of the mean cross product (B - A) x (tip - A) over the tip trace since the previous
registration (original rule; positive = clockwise); a wrong side fails; the tip within 0.01 m (xy) and below z 0.10
of a target other than the hop's two fails; all hops registered: success. The highlight is drawn by the harness on the
target disk (red, 40 steps) at each registration (the original TCP highlight is switched off).

Usage: fake_plus_rs.py <episode> <out dir> [max_steps] [--video] [--inject '<json>'] [--opts '<json>']
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / "buttonunmaskswap"))
sys.path.insert(0, str(HERE))

from runtime import arr, make_builder  # noqa: E402
from fake_plus_bus import KEYS, OBS_FLAGS, _xyz  # noqa: E402

PLUS_HOME_Q = np.array([0.0, 0.0, 0.0, -1.571, 0.0, 1.571, 0.785])
PLUS_GOAL = ("Watch the video carefully, then use the drawing stick attached to the robot to reproduce the same drawn "
             "path.")
K_CONST = np.array([[128.0, 0, 128.0], [0, 128.0, 128.0], [0, 0, 1.0]])


def _quat_xyzw_to_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _pose(actor):
    p = np.asarray(arr(actor.pose.p), dtype=float).reshape(-1)[:3]
    q = np.asarray(arr(actor.pose.q), dtype=float).reshape(-1)[:4]
    return p, q


def _set_pose(actor, p, q):
    import sapien
    actor.set_pose(sapien.Pose(p=[float(v) for v in p], q=[float(v) for v in q]))


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def short_stick_urdf(short: float) -> str:
    """A copy of panda_stick.urdf whose stick is `short` m shorter (mount at hand z 0.05; native TCP unchanged)."""
    import mani_skill
    src = Path(mani_skill.__file__).parent / "assets" / "robots" / "panda" / "panda_stick.urdf"
    txt = src.read_text()
    L = 0.1 - short
    zc = 0.05 + L / 2
    txt = txt.replace('<origin xyz="0 0 0.1" rpy="0 0 0"/>', f'<origin xyz="0 0 {zc:.4f}" rpy="0 0 0"/>')
    txt = txt.replace('<cylinder radius="0.008" length="0.1"/>', f'<cylinder radius="0.008" length="{L:.4f}"/>')
    d = Path(tempfile.gettempdir()) / f"rs_short_stick_{os.getuid()}"
    d.mkdir(exist_ok=True)
    for sub in src.parent.iterdir():          # mesh folders next to the copy (mplib resolves them relative to it)
        if sub.is_dir() and not (d / sub.name).exists():
            (d / sub.name).symlink_to(sub)
    out = d / f"panda_stick_short_{int(round(short * 1000))}.urdf"
    out.write_text(txt)
    srdf = src.with_suffix(".srdf")
    if srdf.exists():
        out.with_suffix(".srdf").write_text(srdf.read_text())
    return str(out)


class Judge:
    """Plus-like registration, side, wrong-touch and gap rules on the real tip (harness ground truth)."""

    def __init__(self, u, spec, short, log=print):
        self.u, self.log = u, log
        self.route = [next(i for i, g in enumerate(u.buttons_grid) if g is b) // 2 for b in u.selected_buttons]
        self.dirs = list(u.swing_directions)
        self.short = short
        self.dwell = int((spec.get("activation") or {}).get("dwell", 1))
        self.gap_max = int((spec.get("gap") or {}).get("max", 120))
        # Plus fails "a white-trace curve [that] extends too far from the line between its targets" (seen on a
        # start: a 0.145 m excursion failed; the expert's arcs bulge 0.09-0.10 m); the threshold here is a guess
        self.bulge_max = float((spec.get("bulge") or {}).get("max", 0.12))
        self.max_bulge = 0.0
        self.reg = []              # (route index, step)
        self.n_in = 0
        self.trace = []
        self.started = False
        self.gap = 0
        self.max_gap = 0
        self.fail = None
        self.lit = {}              # target -> steps left
        self.k = 0                 # next route index to register (0 = the start)

    def targets(self):
        return np.array([_pose(self.u.buttons_grid[2 * j])[0][:2] for j in range(5)])

    def tip(self):
        p, q = _pose(self.u.agent.tcp)
        R = _quat_xyzw_to_R(q)
        return p - R[:, 2] * self.short

    def after_step(self, step):
        if self.fail or self.k >= len(self.route):
            return
        T = self.targets()
        tip = self.tip()
        for j in list(self.lit):
            self.lit[j] -= 1
            if self.lit[j] <= 0:
                del self.lit[j]
        if self.started:
            self.trace.append(tip[:2].copy())
            self.gap = 0 if tip[2] < 0.10 else self.gap + 1
            self.max_gap = max(self.max_gap, self.gap)
            if self.gap > self.gap_max:
                self.fail = f"gap in drawing: {self.gap} steps without the tip below 0.10 m"
                return
        want = self.route[self.k]
        prev = self.route[self.k - 1] if self.k > 0 else None
        d = np.linalg.norm(T - tip[:2], axis=1)
        if self.started and prev is not None and tip[2] < 0.10:
            l = T[want] - T[prev]
            l = l / max(np.linalg.norm(l), 1e-9)
            off = abs(float(l[0] * (tip[1] - T[prev][1]) - l[1] * (tip[0] - T[prev][0])))
            self.max_bulge = max(self.max_bulge, off)
            if off > self.bulge_max:
                self.fail = f"hop {self.k} T{prev}->T{want}: trace {off:.3f} m off the line between its targets"
                return
        if self.started:
            for j in range(5):
                if j not in (want, prev) and d[j] < 0.01 and tip[2] < 0.10:
                    self.fail = f"wrong target T{j} touched at step {step}"
                    return
        if d[want] < 0.03 and tip[2] < 0.08:
            self.n_in += 1
        else:
            self.n_in = 0
        if self.n_in >= self.dwell:
            if self.k > 0 and self.trace:
                A, B = T[prev], T[want]
                l = B - A
                rel = np.array(self.trace) - A
                cr = float(np.mean(l[0] * rel[:, 1] - l[1] * rel[:, 0]))
                side = "clockwise" if cr > 0 else "counterclockwise"
                if side != self.dirs[self.k - 1]:
                    self.fail = f"hop {self.k} T{prev}->T{want}: side {side}, expected {self.dirs[self.k - 1]}"
                    return
            self.reg.append((self.k, step))
            self.log(f"[judge] T{want} registered ({self.k}/{len(self.route) - 1}) at step {step}")
            self.lit[want] = 40
            self.k += 1
            self.n_in = 0
            self.trace = []
            self.started = True

    @property
    def success(self):
        return self.fail is None and self.k >= len(self.route)


class Mover:
    """Plus `arrival_boards`: the board next to an arrival slides across the row and comes back."""

    def __init__(self, u, spec, rng, judge):
        self.u, self.judge = u, judge
        s = dict({"board": "rand", "dist": 0.07, "out": 40, "hold": 30, "back": 40, "trig": 0.03, "side": "rand"}, **spec)
        self.board = int(rng.integers(0, 4)) if s["board"] == "rand" else int(s["board"])
        self.side = (1 if rng.random() < 0.5 else -1) if s["side"] == "rand" else int(s["side"])
        self.s = s
        self.actor = u.cubes_on_targets[self.board]
        self.p0, self.q0 = _pose(self.actor)
        T = judge.targets()
        l = T[4] - T[0]
        l = l / np.linalg.norm(l)
        self.n = np.array([-l[1], l[0]]) * self.side
        self.t0 = None
        self.armed = True
        self.events = []

    def tick(self, step):
        T = self.judge.targets()
        tip = self.judge.tip()
        near = min(np.linalg.norm(T[self.board] - tip[:2]), np.linalg.norm(T[self.board + 1] - tip[:2])) < self.s["trig"] \
            and tip[2] < 0.10
        if self.t0 is None:
            if near and self.armed:
                self.t0 = step
                self.armed = False
                self.events.append({"step": step, "board": self.board})
            elif not near:
                self.armed = True
            return
        k = step - self.t0
        o, h, b = self.s["out"], self.s["hold"], self.s["back"]
        if k <= o:
            f = k / o
        elif k <= o + h:
            f = 1.0
        elif k <= o + h + b:
            f = 1.0 - (k - o - h) / b
        else:
            f = 0.0
            self.t0 = None
            self.armed = not near
        f = f * f * (3 - 2 * f)
        p = self.p0.copy()
        p[:2] = self.p0[:2] + f * self.s["dist"] * self.n
        _set_pose(self.actor, p, self.q0)


class FakePlusRS:
    def __init__(self, max_steps: int = 1300, inject: dict | None = None):
        self.inject = inject or {}
        self.max_steps = max_steps
        self.builder = make_builder("RouteStick", max_steps=max_steps + 600)
        self.env, self.last, self.goal, self.k = None, None, None, 0
        self.judge, self.mover, self.ended = None, None, None
        self.video = []
        self.record = {"spec": self.inject}
        self.short = float((self.inject.get("stick") or {}).get("short", 0.0))

    def status(self):
        return {"backend": "original RoboMME RouteStick (offline test)"}

    def _obs_dict(self, obs, i):
        o = {name: np.asarray(arr(obs[key][i])) for name, key in KEYS if key in obs}
        for cam in ("front", "wrist"):
            key = f"{cam}_camera_intrinsic_list"
            o[f"{cam}_camera_intrinsic"] = np.asarray(arr(obs[key][i])) if key in obs else K_CONST
        return o

    def _highlight(self, o):
        if self.judge is None or not self.judge.lit:
            return o
        from perception import backproject
        T = self.judge.targets()
        for cam in ("front", "wrist"):
            try:
                d = np.asarray(o[f"{cam}_depth"], dtype=float).squeeze()
                K = np.asarray(o[f"{cam}_camera_intrinsic"], dtype=float).reshape(3, 3)
                W = backproject(d, np.asarray(o[f"{cam}_camera_extrinsic"], dtype=float), K)
                img = np.array(o[f"{cam}_rgb"], copy=True)
                for j in self.judge.lit:
                    m = (np.linalg.norm(W[..., :2] - T[j], axis=-1) < 0.02) & (W[..., 2] < 0.03) & (d > 1)
                    img[m] = (230, 20, 20)
                o[f"{cam}_rgb"] = img
            except Exception:
                pass
        return o

    def _packet(self, obs, extra=None, i=-1):
        o = self._highlight(self._obs_dict(obs, i))
        p = {"obs": o, "task_goal": self.goal, "max_control_steps": self.limit}
        p.update(extra or {})
        return p

    def reset(self, policy_revision=None, seed=None, episode=0):
        if self.env is not None:
            self.env.close()
        rng = np.random.default_rng(int(self.inject.get("seed", 0)) * 1000 + int(episode))
        plus = "plus" in self.inject
        import importlib
        mod = importlib.import_module("robomme.robomme_env.RouteStick")
        cls = mod.RouteStick
        if not hasattr(cls, "_orig_configs"):
            cls._orig_configs = {k: dict(v) for k, v in cls.configs.items()}
        route = self.inject.get("route")
        if route:
            cls.configs = {k: dict(v, length=list(route.get("length", v["length"])),
                                   backtrack=bool(route.get("backtrack", True))) for k, v in cls._orig_configs.items()}
            cls.config_easy = cls.configs["easy"]
        else:
            cls.configs = {k: dict(v) for k, v in cls._orig_configs.items()}
            cls.config_easy = cls.configs["easy"]
        from mani_skill.agents.robots.panda import panda_stick
        if not hasattr(panda_stick.PandaStick, "_orig_urdf"):
            panda_stick.PandaStick._orig_urdf = panda_stick.PandaStick.urdf_path
        panda_stick.PandaStick.urdf_path = short_stick_urdf(self.short) if self.short > 0 else panda_stick.PandaStick._orig_urdf
        if plus:
            if not hasattr(mod, "_rs_orig_highlight"):
                mod._rs_orig_highlight = mod.highlight_obj
            mod.highlight_obj = lambda *a, **k: None
        elif hasattr(mod, "_rs_orig_highlight"):
            mod.highlight_obj = mod._rs_orig_highlight
        self.env = self.builder.make_env_for_episode(int(episode), **OBS_FLAGS)
        obs, info = self.env.reset()
        g = info["task_goal"]
        self.goal = g[0] if isinstance(g, list) else g
        u = self.env.unwrapped
        n = len(obs["front_rgb_list"])
        self.video = [{"obs": self._obs_dict(obs, i), "frame_index": i} for i in range(max(0, n - 1))]
        self.k, self.ended = 0, None
        self.limit = self.max_steps
        self.judge, self.mover = None, None
        if plus:
            self._plus_scene(u, rng)
            obs, _, _, _, _ = self.env.step(np.concatenate([PLUS_HOME_Q]))
            self.goal = PLUS_GOAL
            self.judge = Judge(u, self.inject, self.short, log=lambda m: print(m, flush=True))
            hops = len(self.judge.route) - 1
            per = 140 if self.short > 0.015 else 70
            self.limit = min(self.max_steps, int(math.ceil(1.5 * (100 + per * hops))) + 200)
            if self.inject.get("moving") is not None:
                self.mover = Mover(u, self.inject["moving"], rng, self.judge)
            self.record.update(route=self.judge.route, dirs=self.judge.dirs, limit=self.limit,
                               targets=np.round(self.judge.targets(), 4).tolist(),
                               moving_board=None if self.mover is None else self.mover.board)
        self.record["goal"] = self.goal
        self.last = self._packet(obs, extra={"terminated": False, "truncated": False, "status": "ongoing"})
        return self.last

    def _plus_scene(self, u, rng):
        """Plus execution scene: taller boards, transformed layout, robot at home."""
        lay = self.inject.get("layout") or {}

        def val(key, default, lo, hi):
            v = lay.get(key, default)
            return float(rng.uniform(lo, hi)) if v == "rand" else v
        s = float(val("scale", 1.0, 0.97, 1.18))
        yaw = math.radians(float(val("yaw_deg", 0.0, -12, 12)))
        sh = lay.get("shift", [0.0, 0.0])
        if sh == "rand":
            a = rng.uniform(0, 2 * math.pi)
            sh = (rng.uniform(0, 0.05) * np.array([math.cos(a), math.sin(a)])).tolist()
        sh = np.asarray(sh, dtype=float)
        actors = list(u.buttons_grid) + list(u.cubes_on_targets)
        c = np.mean([_pose(a)[0][:2] for a in u.buttons_grid], axis=0)
        R = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
        qz = np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
        for a in actors:
            p, q = _pose(a)
            p2 = p.copy()
            p2[:2] = c + R @ (s * (p[:2] - c)) + sh
            if a in u.cubes_on_targets:
                p2[2] = p[2] + 0.03           # taller boards: top at 0.13 m (Plus x1.3)
            _set_pose(a, p2, _qmul(qz, q))
        u.agent.robot.set_qpos(np.asarray(PLUS_HOME_Q, dtype=np.float32)[None])
        self.record["layout"] = {"scale": s, "yaw_deg": round(math.degrees(yaw), 2), "shift": sh.round(4).tolist()}

    def observe(self):
        return self.last

    def frames(self, start, count):
        if not self.video:
            raise RuntimeError("no conditioning video")
        if start >= len(self.video):
            return []
        return self.video[start:start + count]

    def step(self, action):
        if self.ended is not None:
            return self.last
        act = np.asarray(action, dtype=np.float64).reshape(-1)[:7]
        if self.mover is not None:
            self.mover.tick(self.k)
        self.k += 1
        obs, _, term, trunc, info = self.env.step(act)
        status = info.get("status", "unknown")
        if self.judge is not None:
            j = self.judge
            j.after_step(self.k)
            term = False
            status = "ongoing"
            if j.fail:
                status, term = "fail", True
                self.record["fail_reason"] = j.fail
            elif j.success:
                status, term = "success", True
            if self.k >= self.limit and status == "ongoing":
                status, trunc = "fail", True
                self.record["fail_reason"] = f"step limit {self.limit} ({j.k - 1}/{len(j.route) - 1} hops registered)"
            self.record["registrations"] = j.reg
            self.record["max_gap"] = j.max_gap
            self.record["max_bulge"] = round(j.max_bulge, 3)
            if self.mover is not None:
                self.record["board_moves"] = self.mover.events
        if status in ("success", "fail"):
            self.ended = status
            self.record["end"] = {"step": self.k, "status": status}
            term = True
        self.last = self._packet(obs, extra={"terminated": bool(term), "truncated": bool(trunc), "status": status})
        return self.last

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None


def main(argv, variant=None):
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
    from plus_run_rs import run_plus_episode
    sim = FakePlusRS(int(args[2]) if len(args) > 2 else 1800, inject=spec)
    opts = dict((spec or {}).get("field_opts", {}), **opts)
    rec = run_plus_episode(sim, out, reset_kwargs={"episode": ep}, video=video, opts=opts, variant=variant)
    (out / "inject.json").write_text(json.dumps(sim.record, indent=1, default=str))
    led = rec.get("ledger") or {}
    print("RESULT", ep, rec.get("status"), rec.get("steps"), rec.get("error"), "hops",
          len(led.get("hops") or []), "done", led.get("k"), "judge",
          json.dumps({k: sim.record.get(k) for k in ("route", "dirs", "limit", "fail_reason", "max_gap", "max_bulge", "layout")},
                     default=str),
          "calls", rec.get("compile_calls"), "route_source", (rec.get("compile") or {}).get("plan", {}).get("route_source"),
          "fallback", led.get("policy_fallback"))


if __name__ == "__main__":
    main(sys.argv[1:], variant=os.environ.get("COMPASS_RS_VARIANT"))
