#!/usr/bin/env python3
"""A PlusSim-like object backed by the ORIGINAL RoboMME PickHighlight environment (offline tests only).

Serves an original test episode through the PlusSim methods (status, reset, observe, frames, step, close) so that
plus_run_ph.run_plus_episode runs end to end without Plus starts. Packets are those of
tools/buttonunmaskswap/fake_plus_bus.py (front and wrist RGB-D with extrinsics, joints, eef, gripper, task_goal,
max_control_steps, terminated, truncated, status). No conditioning video.

Plus-pattern injection (test harness only; it reads and sets simulator poses, the method sees only the packets):
  highlight  [start, end]: the white disks are shown during these execution steps instead of the original 10-100
             (Plus demonstrations: 10-55 easy, 10-49 medium, 10-34 hard).
  bursts     {"first": 38, "period": 80, "dur": 34, "k": 3, "near": 0.10, "dist": [0.05, 0.16], "swap": 0.0}:
             motion bursts as in the Plus demonstrations (the cubes stand still, then every `period` steps from step
             `first` 1..k cubes slide for `dur` steps to a free spot `dist` away; cubes within `near` (3D) of the TCP
             and a held cube never move; demonstrations: period ~140 / 100 / 80 steps, ~34 steps per burst, 1-8
             cubes per burst, 3-20 cm). `swap` is the probability that a burst also exchanges a target with a
             non-target cube within 15 cm by a half turn about their midpoint (identity stress test).
  cubes      [spawn, pickup]: cubes on the table and targets for every difficulty (Plus: 12-18 and 5-6; original
             3-6 and 1-3, colours red / green / blue, so many cubes share a colour); cubes that do not fit are left out
             by the original spawner.
  final_press  true: the Plus wording ("..., finally press the button to stop") is served and the episode ends only
             at a second button press: success if every target had been picked up before it (original rule),
             failure otherwise; a wrong-cube pickup fails as in the original.
Spec JSON on the command line: --inject '{"highlight": [10, 34], "bursts": {"first": 38, "period": 80}}'

Usage: fake_plus_ph.py <episode> <out dir> [max_steps] [--video] [--inject '<json>'] [--opts '<json>']
"""
from __future__ import annotations

import json
import os
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / "buttonunmaskswap"))

from runtime import arr, make_builder  # noqa: E402
from fake_plus_bus import KEYS, OBS_FLAGS, _xyz  # noqa: E402

X_RANGE, Y_RANGE = (-0.30, 0.08), (-0.25, 0.25)


class Bursts:
    """Plus-like motion bursts of the cubes (ground truth: harness only)."""

    def __init__(self, env, spec: dict, log=print):
        self.u = env.unwrapped
        self.first = int(spec.get("first", 38))
        self.period = int(spec.get("period", 80))
        self.dur = int(spec.get("dur", 34))
        self.k = int(spec.get("k", 3))
        self.near = float(spec.get("near", 0.10))
        self.dist = tuple(spec.get("dist", (0.05, 0.16)))
        self.swap = float(spec.get("swap", 0.0))
        self.rng = np.random.default_rng(int(spec.get("seed", 0)))
        self.log = log
        self.moves = []           # active: (cube, path kind, data, start step)
        self.record = []

    def _tcp(self):
        return np.asarray(arr(self.u.agent.tcp.pose.p), dtype=float).reshape(-1)[:3]

    def _held(self, c):
        try:
            return bool(np.asarray(arr(self.u.agent.is_grasping(c))).reshape(-1)[0])
        except Exception:
            return False

    def _free(self, c):
        p = _xyz(c)
        return p[2] < 0.03 and not self._held(c) and np.linalg.norm(p - self._tcp()) > self.near

    def _clear_path(self, a, b, others, clear=0.05):
        for s in np.linspace(0, 1, 12):
            q = a + (b - a) * s
            if any(np.linalg.norm(q - o) < clear for o in others):
                return False
        return True

    def _plan(self, k):
        cubes = list(self.u.all_cubes)
        btn = _xyz(self.u.button)[:2] if hasattr(self.u, "button") else np.array([-0.2, 0.0])
        free = [c for c in cubes if self._free(c)]
        self.rng.shuffle(free)
        n = int(self.rng.integers(1, self.k + 1))
        dests = []
        tcp = self._tcp()
        burst = {"step": k, "moves": []}
        if self.swap > 0 and self.rng.random() < self.swap:
            tg = [c for c in free if any(c is t for t in self.u.target_cubes)]
            for t in tg:
                nt = [c for c in free if not any(c is x for x in self.u.target_cubes)
                      and np.linalg.norm(_xyz(c)[:2] - _xyz(t)[:2]) < 0.15]
                if nt:
                    o = nt[0]
                    pa, pb = _xyz(t)[:2], _xyz(o)[:2]
                    self.moves += [(t, ("pair", pa, pb), k), (o, ("pair", pb, pa), k)]
                    burst["moves"].append({"swap": [pa.round(3).tolist(), pb.round(3).tolist()]})
                    free = [c for c in free if c is not t and c is not o]
                    dests += [pa, pb]
                    break
        for c in free[:n]:
            p = _xyz(c)[:2]
            others = [_xyz(o)[:2] for o in cubes if o is not c] + dests + [btn]
            for _ in range(200):
                ang = self.rng.uniform(0, 2 * math.pi)
                d = self.rng.uniform(*self.dist)
                q = p + d * np.array([math.cos(ang), math.sin(ang)])
                if not (X_RANGE[0] < q[0] < X_RANGE[1] and Y_RANGE[0] < q[1] < Y_RANGE[1]):
                    continue
                if np.linalg.norm(np.r_[q, 0.02] - tcp) < self.near + 0.03:
                    continue
                if any(np.linalg.norm(q - o) < 0.065 for o in others):
                    continue
                if not self._clear_path(p, q, [o for o in others if np.linalg.norm(o - p) > 0.045]):
                    continue
                self.moves.append((c, ("line", p, q), k))
                dests.append(q)
                burst["moves"].append({"from": p.round(3).tolist(), "to": q.round(3).tolist(),
                                       "target": any(c is t for t in self.u.target_cubes)})
                break
        self.record.append(burst)
        self.log(f"[inject] burst at step {k}: {burst['moves']}")

    @staticmethod
    def _set(c, xy):
        import sapien
        p = _xyz(c)
        q = np.asarray(arr(c.pose.q), dtype=float).reshape(-1)[:4]
        c.set_pose(sapien.Pose(p=[float(xy[0]), float(xy[1]), float(p[2])], q=q.tolist()))
        try:
            c.set_linear_velocity([0, 0, 0])
            c.set_angular_velocity([0, 0, 0])
        except Exception:
            pass

    def before_step(self, k):
        if k >= self.first and (k - self.first) % self.period == 0:
            self._plan(k)
        keep = []
        for c, path, t0 in self.moves:
            s = min(1.0, (k - t0 + 1) / self.dur)
            if self._held(c) or _xyz(c)[2] > 0.03:
                continue                      # grasped meanwhile: the harness lets go of it
            a = s * s * (3 - 2 * s)
            if path[0] == "line":
                xy = path[1] + (path[2] - path[1]) * a
            else:
                p0, p1 = path[1], path[2]
                m, h = (p0 + p1) / 2, (p0 - p1) / 2
                u = h / max(np.linalg.norm(h), 1e-9)
                w = np.array([-u[1], u[0]])
                ang = math.pi * a
                xy = m + u * np.linalg.norm(h) * math.cos(ang) + w * 0.6 * np.linalg.norm(h) * math.sin(ang)
            self._set(c, xy)
            if s < 1.0:
                keep.append((c, path, t0))
        self.moves = keep


class FakePlusPH:
    def __init__(self, max_steps: int = 1300, inject: dict | None = None):
        self.builder = make_builder("PickHighlight", max_steps=max_steps)
        self.max_steps = max_steps
        self.inject = inject or {}
        self.env, self.last, self.goal, self.k = None, None, None, 0
        self.record = {"spec": self.inject}
        self.bursts = None

    def status(self):
        return {"backend": "original RoboMME PickHighlight (offline test)"}

    def _packet(self, obs, extra=None):
        o = {name: np.asarray(arr(obs[key][-1])) for name, key in KEYS if key in obs}
        p = {"obs": o, "task_goal": self.goal, "max_control_steps": self.max_steps}
        p.update(extra or {})
        return p

    def reset(self, policy_revision=None, seed=None, episode=0):
        if self.env is not None:
            self.env.close()
        cubes = self.inject.get("cubes")
        if cubes:
            import importlib
            ph_mod = importlib.import_module("robomme.robomme_env.PickHighlight")
            ph_mod = sys.modules.get("robomme.robomme_env.PickHighlight", ph_mod)
            cls = ph_mod if isinstance(ph_mod, type) else getattr(ph_mod, "PickHighlight")
            cls.configs = {d: {"spawn": int(cubes[0]), "pickup": int(cubes[1])} for d in ("easy", "medium", "hard")}
        self.env = self.builder.make_env_for_episode(int(episode), **OBS_FLAGS)
        obs, info = self.env.reset()
        g = info["task_goal"]
        self.goal = g[0] if isinstance(g, list) else g
        self.final = bool(self.inject.get("final_press"))
        if self.final:
            self.goal = "first press the button, then pick up all highlighted cubes one by one, finally press the button to stop"
        self.presses, self._was_pressed, self.orig_success, self.ended = [], False, None, None
        self.k = 0
        u = self.env.unwrapped
        hl = self.inject.get("highlight")
        if hl:
            mod = sys.modules[type(u).__module__]
            orig = mod.highlight_obj
            a, b = int(hl[0]), int(hl[1])
            mod.highlight_obj = lambda s, obj, start_step, end_step, cur_step, **kw: \
                orig(s, obj, start_step=a, end_step=b, cur_step=cur_step, **kw)
        if self.inject.get("bursts"):
            self.bursts = Bursts(self.env, self.inject["bursts"])
        self.record["cubes"] = [np.round(_xyz(c), 3).tolist() for c in u.all_cubes]
        self.record["targets"] = [np.round(_xyz(c), 3).tolist() for c in u.target_cubes]
        self.record["button"] = np.round(_xyz(u.button), 3).tolist() if hasattr(u, "button") else None
        self.last = self._packet(obs, extra={"terminated": False, "truncated": False, "status": "ongoing"})
        return self.last

    def observe(self):
        return self.last

    def frames(self, start, count):
        raise RuntimeError("no conditioning video")

    def step(self, action):
        u = self.env.unwrapped
        if self.bursts is not None:
            self.bursts.before_step(self.k)
        if self.k % 5 == 0:                         # harness ground truth for offline diagnosis only
            self.record.setdefault("gt", []).append(
                [self.k] + [np.round(_xyz(c), 3).tolist() for c in u.target_cubes])
        self.k += 1
        if self.ended is not None:
            return self.last
        obs, _, term, trunc, info = self.env.step(np.asarray(action, dtype=np.float64))
        rec_dir = os.environ.get("PH_RECORD_OBS")
        if rec_dir:                                 # harness ground truth of every cube, for offline tracker tests
            with open(os.path.join(rec_dir, "gt_all.jsonl"), "a") as f:
                f.write(json.dumps({"k": self.k, "cubes": [np.round(_xyz(c), 4).tolist() + [
                    int(any(c is t for t in u.target_cubes))] for c in u.all_cubes]}) + "\n")
        pressed = False
        try:
            from robomme.robomme_env.utils.subgoal_evaluate_func import is_button_pressed
            pressed = bool(np.asarray(arr(is_button_pressed(u, obj=u.button))).reshape(-1)[0])
        except Exception as exc:
            self.record["press_check_error"] = repr(exc)
        if pressed and not self._was_pressed:
            self.presses.append(self.k - 1)
            self.record["presses"] = self.presses
        self._was_pressed = pressed
        if pressed and "press_step" not in self.record:
            self.record["press_step"] = self.k - 1
        status = info.get("status", "unknown")
        if status == "fail" and "fail_info" not in self.record:
            u_ = self.env.unwrapped
            self.record["fail_info"] = {"step": self.k - 1, "info": {k: str(v)[:200] for k, v in info.items()},
                                        "task": str(getattr(u_, "current_task_name", None)),
                                        "attrs": {a: str(getattr(u_, a))[:200] for a in dir(u_)
                                                  if "task" in a.lower() and not a.startswith("__")
                                                  and not callable(getattr(u_, a, None))}}
        if self.final:
            # the original episode ends at success; here it continues until the second press
            if status == "success" and self.orig_success is None:
                self.orig_success = self.k - 1
                self.record["all_picked_step"] = self.orig_success
            if status == "fail":
                self.ended = "fail"
            elif len(self.presses) >= 2:
                self.ended = "success" if self.orig_success is not None else "fail"
                self.record["final_press_step"] = self.presses[1]
            term = self.ended is not None
            status = self.ended or "ongoing"
            trunc = bool(trunc) and not term
        self.last = self._packet(obs, extra={"terminated": bool(term), "truncated": bool(trunc), "status": status})
        return self.last

    def close(self):
        if self.bursts is not None:
            self.record["bursts"] = self.bursts.record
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
    from plus_run_ph import run_plus_episode
    sim = FakePlusPH(int(args[2]) if len(args) > 2 else 1300, inject=spec)
    opts = dict((spec or {}).get("field_opts", {}), **opts)     # pool suites carry field options in the spec
    rec = run_plus_episode(sim, out, reset_kwargs={"episode": ep}, video=video, opts=opts)
    (out / "inject.json").write_text(json.dumps(sim.record, indent=1, default=str))
    led = rec.get("ledger") or {}
    print("RESULT", ep, rec.get("status"), rec.get("steps"), "press_step", sim.record.get("press_step"), rec.get("error"),
          json.dumps({k: led.get(k) for k in ("presses", "picks", "premise", "binding")}, default=str))
