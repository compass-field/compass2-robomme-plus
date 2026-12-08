#!/usr/bin/env python3
"""A PlusSim-like object backed by the ORIGINAL RoboMME SwingXtimes environment (offline tests only).

Serves an original test episode through the PlusSim methods (status, reset, observe, frames, step, close) so that
plus_run_sx.run_plus_episode runs end to end without Plus starts. Packets are those of
tools/buttonunmaskswap/fake_plus_bus.py (front and wrist RGB-D with extrinsics, joints, eef, gripper, task_goal,
max_control_steps, terminated, truncated, status). No conditioning video.

Without --inject the original task, wording and evaluator are served unchanged (baseline runs).

Plus-pattern injection (test harness only; it reads and sets simulator poses, the method sees only the packets).
The patterns were measured on the three released Plus demonstrations (work/ana/, no simulator start):
  plus      {"n": 5, "start": "left"}: the Plus wording ("pick up the <c> cube, move it to the <s1>-side target and
            then to the <s2>-side target, repeating this <s1>-to-<s2> swing motion <n> times, then put down the cube
            and press the button to stop"), n swings (Plus: 4-6) starting on side `start` (Plus: right or left). The
            harness judge replaces the original sequence: the landings must alternate starting on `start`, exactly
            2n of them (a landing is the original entry rule: cube within 0.03 m (xy) of the disk centre and below
            z 0.12, exit hysteresis 0.04 / 0.30), then put down, then press. More than 2n landings fail at once; a
            press with a wrong landing sequence fails. `n` and `start` may be "rand" (drawn from `seed`).
  dodge     {"max": 2, "min": 0, "trig": 0.045, "dist": [0.045, 0.07], "dur": 4, "cool": 16, "settle": 6}: the
            disks dodge the approaching cube (Plus medium / hard: 0-2 / 0-4 dodges per visit, ~6 cm in 4 steps, at
            least ~16 steps apart, triggered when the cube comes within ~4-5 cm): when the carried cube comes within
            `trig` (xy, cube below z 0.15) of a disk with dodges left for this visit, the disk slides `dist` m to a
            free spot in `dur` steps. A landing counts only on a settled disk: not moving, no dodge left, `settle`
            steps after the last dodge ended (README: "visits count after target dodges settle"). The highlight
            (red rings) is drawn by the original code on a counted landing only.
  disco     {"dark": 0.6, "spots": 3, "r": 22, "alpha": 0.55}: a dark scene with moving coloured light spots drawn
            into both RGB images (Plus medium `light_disco`).
  drop      {"after": [80, 300], "dur": 6, "z": 0.06}: open the gripper for `dur` steps once the cube has been above
            z `z` for `after[i]` steps (i-th forced drop; tests the method's drop handling).
  seed      random seed of the injection.
Spec JSON on the command line: --inject '{"plus": {"n": 5, "start": "left"}, "dodge": {"max": 2}, "disco": {}}'

Usage: fake_plus_sx.py <episode> <out dir> [max_steps] [--video] [--inject '<json>'] [--opts '<json>']
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / "buttonunmaskswap"))

from runtime import arr, make_builder  # noqa: E402
from fake_plus_bus import KEYS, OBS_FLAGS, _xyz  # noqa: E402

WORDS = {4: "four", 5: "five", 6: "six", 1: "one", 2: "two", 3: "three", 7: "seven"}
X_RANGE, Y_ABS = (-0.30, 0.06), (0.08, 0.32)


def plus_goal(colour, n, start):
    other = "left" if start == "right" else "right"
    return (f"pick up the {colour} cube, move it to the {start}-side target and then to the {other}-side target, "
            f"repeating this {start}-to-{other} swing motion {WORDS.get(n, str(n))} times, then put down the cube "
            f"and press the button to stop")


class Judge:
    """Plus-like landing rules on the original environment (ground truth: harness only)."""

    def __init__(self, env, spec: dict, rng, log=print):
        self.u = env.unwrapped
        self.rng, self.log = rng, log
        plus = spec.get("plus") or {}
        n = plus.get("n", "rand")
        self.n = int(rng.integers(4, 7)) if n == "rand" else int(n)
        st = plus.get("start", "rand")
        self.start = ("right" if rng.random() < 0.5 else "left") if st == "rand" else st
        d = spec.get("dodge")
        self.dodge = None if d is None else dict({"max": 2, "min": 0, "trig": 0.045, "dist": [0.045, 0.07], "dur": 4,
                                                  "cool": 16, "settle": 6}, **d)
        self.disks = {"right": self.u.target_right, "left": self.u.target_left}
        self.left_n = {s: self._draw() for s in self.disks}     # dodges left for the coming visit of each disk
        self.moving = {}                                        # side -> (path start, end, step0)
        self.last_end = {s: -999 for s in self.disks}
        self.landings, self.dodges = [], []
        self.k = 0
        self.was = {"right": False, "left": False}

    def _draw(self):
        if self.dodge is None:
            return 0
        return int(self.rng.integers(int(self.dodge["min"]), int(self.dodge["max"]) + 1))

    def settled(self, side) -> bool:
        if self.dodge is None:
            return True
        return side not in self.moving and self.left_n[side] == 0 and \
            self.k - self.last_end[side] >= int(self.dodge["settle"])

    def expected(self):
        other = "left" if self.start == "right" else "right"
        return [self.start if i % 2 == 0 else other for i in range(2 * self.n)]

    def _obstacles(self, skip):
        pts = [_xyz(c)[:2] for c in self.u.all_cubes if _xyz(c)[2] < 0.03]
        pts += [_xyz(d)[:2] for s, d in self.disks.items() if s != skip]
        try:
            pts.append(_xyz(self.u.button)[:2])
        except Exception:
            pts.append(np.array([-0.2, 0.0]))
        return pts

    def _spot(self, side, cube_xy):
        p = _xyz(self.disks[side])[:2]
        obst = self._obstacles(side)
        best = None
        for _ in range(300):
            ang = self.rng.uniform(0, 2 * math.pi)
            if self.rng.random() < 0.6:                        # Plus dodges are mostly along x or y
                ang = self.rng.integers(4) * math.pi / 2
            q = p + self.rng.uniform(*self.dodge["dist"]) * np.array([math.cos(ang), math.sin(ang)])
            ys = q[1] if side == "left" else -q[1]
            if not (X_RANGE[0] < q[0] < X_RANGE[1] and Y_ABS[0] < ys < Y_ABS[1]):
                continue
            if any(np.linalg.norm(q - o) < 0.10 for o in obst):
                continue
            if np.linalg.norm(q - cube_xy) < 0.05:
                continue
            best = q
            break
        return best

    @staticmethod
    def _set(disk, xy):
        import sapien
        p = _xyz(disk)
        q = np.asarray(arr(disk.pose.q), dtype=float).reshape(-1)[:4]
        disk.set_pose(sapien.Pose(p=[float(xy[0]), float(xy[1]), float(p[2])], q=q.tolist()))

    def before_step(self, k):
        self.k = k
        if self.dodge is None:
            return
        cube = _xyz(self.u.target_cube)
        for side, disk in self.disks.items():
            if side in self.moving:
                a, b, k0 = self.moving[side]
                s = min(1.0, (k - k0 + 1) / int(self.dodge["dur"]))
                self._set(disk, a + (b - a) * (s * s * (3 - 2 * s)))
                if s >= 1.0:
                    del self.moving[side]
                    self.last_end[side] = k
                continue
            if self.left_n[side] <= 0 or k - self.last_end[side] < int(self.dodge["cool"]):
                continue
            if cube[2] > 0.15 or cube[2] < 0.03:
                continue
            if np.linalg.norm(cube[:2] - _xyz(disk)[:2]) < float(self.dodge["trig"]):
                dst = self._spot(side, cube[:2])
                if dst is None:
                    self.left_n[side] = 0
                    continue
                self.left_n[side] -= 1
                self.moving[side] = (_xyz(disk)[:2].copy(), dst, k)
                self.dodges.append({"step": k, "side": side, "from": np.round(_xyz(disk)[:2], 3).tolist(),
                                    "to": np.round(dst, 3).tolist()})

    def after_step(self, k):
        """Record landings (entries counted by the original step, gated by `settled`)."""
        for side, attr in (("right", "_was_on_right"), ("left", "_was_on_left")):
            now = bool(getattr(self.u, attr, False))
            if now and not self.was[side]:
                self.landings.append({"step": k, "side": side})
                self.left_n[side] = self._draw()
                self.log(f"[judge] landing {len(self.landings)} on {side} at step {k}")
            self.was[side] = now

    def sequence_ok(self) -> bool:
        return [x["side"] for x in self.landings] == self.expected()


class Disco:
    def __init__(self, spec, rng):
        self.dark = float(spec.get("dark", 0.6))
        self.r = float(spec.get("r", 22))
        self.alpha = float(spec.get("alpha", 0.55))
        cols = [(255, 40, 40), (60, 255, 60), (255, 220, 40), (255, 60, 200), (60, 120, 255)]
        n = int(spec.get("spots", 3))
        self.spots = [{"c": np.array(cols[i % len(cols)], float), "p": rng.uniform(30, 226, 2),
                       "v": rng.uniform(-1.5, 1.5, 2)} for i in range(n)]
        yy, xx = np.mgrid[0:256, 0:256]
        self.grid = (xx, yy)

    def tick(self):
        for s in self.spots:
            s["p"] = s["p"] + s["v"]
            for i in range(2):
                if not 10 < s["p"][i] < 246:
                    s["v"][i] = -s["v"][i]

    def apply(self, rgb):
        img = rgb.astype(float) * self.dark
        xx, yy = self.grid
        for s in self.spots:
            w = np.exp(-((xx - s["p"][0]) ** 2 + (yy - s["p"][1]) ** 2) / (2 * self.r ** 2))[..., None] * self.alpha
            img = img * (1 - w) + (img * 0.4 + s["c"] * 0.6) * w
        return np.clip(img, 0, 255).astype(np.uint8)


class FakePlusSX:
    def __init__(self, max_steps: int = 1300, inject: dict | None = None):
        self.inject = inject or {}
        self.builder = make_builder("SwingXtimes", max_steps=max_steps)
        self.max_steps = max_steps
        self.env, self.last, self.goal, self.k = None, None, None, 0
        self.judge, self.disco, self.ended = None, None, None
        self.record = {"spec": self.inject}

    def status(self):
        return {"backend": "original RoboMME SwingXtimes (offline test)"}

    def _packet(self, obs, extra=None):
        o = {name: np.asarray(arr(obs[key][-1])) for name, key in KEYS if key in obs}
        if self.disco is not None:
            o["front_rgb"] = self.disco.apply(o["front_rgb"])
            o["wrist_rgb"] = self.disco.apply(o["wrist_rgb"])
        p = {"obs": o, "task_goal": self.goal, "max_control_steps": self.max_steps}
        p.update(extra or {})
        return p

    def reset(self, policy_revision=None, seed=None, episode=0):
        if self.env is not None:
            self.env.close()
        rng = np.random.default_rng(int(self.inject.get("seed", 0)) * 1000 + int(episode))
        plus = "plus" in self.inject
        mod = sys.modules.get("robomme.robomme_env.SwingXtimes")
        if mod is None:
            import importlib
            mod = importlib.import_module("robomme.robomme_env.SwingXtimes")
        cls = mod.SwingXtimes
        if plus:
            # one original swing: the original sequence (pick, right, left, put down, press) is then always satisfied
            # by an alternating Plus sequence; the judge checks the Plus count and order
            if not hasattr(cls, "_orig_configs"):
                cls._orig_configs = {k: dict(v) for k, v in cls.configs.items()}
            cls.configs = {k: dict(v, number_min=1, number_max=1) for k, v in cls._orig_configs.items()}
        else:
            if hasattr(cls, "_orig_configs"):
                cls.configs = {k: dict(v) for k, v in cls._orig_configs.items()}
            if getattr(mod, "_sx_orig_swing", None) is not None:
                mod.is_obj_swing_onto = mod._sx_orig_swing
        self.env = self.builder.make_env_for_episode(int(episode), **OBS_FLAGS)
        u = self.env.unwrapped
        self.judge = None
        if plus:
            judge_box = {}
            orig = getattr(mod, "_sx_orig_swing", None) or mod.is_obj_swing_onto
            mod._sx_orig_swing = orig

            def gated(s, obj, target, *a, **kw):
                ok = orig(s, obj, target, *a, **kw)
                j = judge_box.get("j")
                if j is None or not bool(ok):
                    return ok
                side = "right" if target is s.target_right else "left"
                return ok if j.settled(side) else False
            mod.is_obj_swing_onto = gated
            self._judge_box = judge_box
        obs, info = self.env.reset()
        g = info["task_goal"]
        self.goal = g[0] if isinstance(g, list) else g
        self.k, self.ended = 0, None
        if plus:
            self.judge = Judge(self.env, self.inject, rng)
            self._judge_box["j"] = self.judge
            u.max_swings = 2 * self.judge.n
            self.goal = plus_goal(u.target_color_name, self.judge.n, self.judge.start)
            self.record.update(n=self.judge.n, start=self.judge.start)
        if self.inject.get("disco") is not None:
            self.disco = Disco(self.inject["disco"], rng)
        self.record["goal"] = self.goal
        self.record["targets0"] = {"right": np.round(_xyz(u.target_right), 3).tolist(),
                                   "left": np.round(_xyz(u.target_left), 3).tolist()}
        self.record["button"] = np.round(_xyz(u.button), 3).tolist() if hasattr(u, "button") else None
        self.record["cube"] = np.round(_xyz(u.target_cube), 3).tolist()
        self.last = self._packet(obs, extra={"terminated": False, "truncated": False, "status": "ongoing"})
        return self.last

    def observe(self):
        return self.last

    def frames(self, start, count):
        raise RuntimeError("no conditioning video")

    def step(self, action):
        u = self.env.unwrapped
        if self.ended is not None:
            return self.last
        if self.judge is not None:
            self.judge.before_step(self.k)
        if self.disco is not None:
            self.disco.tick()
        if self.k % 5 == 0:                     # harness ground truth for offline diagnosis only
            self.record.setdefault("gt", []).append(
                [self.k, np.round(_xyz(u.target_right)[:2], 3).tolist(), np.round(_xyz(u.target_left)[:2], 3).tolist(),
                 np.round(_xyz(u.target_cube), 3).tolist()])
        act = np.array(action, dtype=np.float64)
        drop = self.inject.get("drop")
        if drop:
            # test of the method's drop handling: open the gripper for `dur` steps once the cube has been carried
            # `after` steps above z `z` (the k-th carry of the list), like a cube slipping out of the hand
            cz = float(_xyz(u.target_cube)[2])
            self._carry = getattr(self, "_carry", 0) + 1 if cz > drop.get("z", 0.06) else 0
            self._drops_done = getattr(self, "_drops_done", 0)
            if self._drops_done < len(drop.get("after", [])) and self._carry >= drop["after"][self._drops_done]:
                self._drop_left, self._drops_done, self._carry = int(drop.get("dur", 6)), self._drops_done + 1, 0
                self.record.setdefault("drops", []).append(self.k)
                print(f"[judge] forced drop at step {self.k}", flush=True)
            if getattr(self, "_drop_left", 0) > 0:
                self._drop_left -= 1
                act[-1] = 1.0
        self.k += 1
        obs, _, term, trunc, info = self.env.step(act)
        status = info.get("status", "unknown")
        if self.judge is not None:
            j = self.judge
            j.after_step(self.k - 1)
            if len(j.landings) > 2 * j.n:
                status, term = "fail", True
                self.record["fail_reason"] = f"too many landings ({len(j.landings)} > {2 * j.n})"
            elif status == "success":
                if not j.sequence_ok():
                    status = "fail"
                    self.record["fail_reason"] = (f"landing sequence {[x['side'] for x in j.landings]} != "
                                                  f"{j.expected()}")
            elif status == "fail":
                self.record["fail_reason"] = "original failure (wrong cube or early press)"
            self.record["landings"] = j.landings
            self.record["dodges"] = j.dodges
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
    from plus_run_sx import run_plus_episode
    sim = FakePlusSX(int(args[2]) if len(args) > 2 else 1300, inject=spec)
    opts = dict((spec or {}).get("field_opts", {}), **opts)     # pool suites carry field options in the spec
    rec = run_plus_episode(sim, out, reset_kwargs={"episode": ep}, video=video, opts=opts, variant=variant)
    (out / "inject.json").write_text(json.dumps(sim.record, indent=1, default=str))
    led = rec.get("ledger") or {}
    print("RESULT", ep, rec.get("status"), rec.get("steps"), rec.get("error"), "visits",
          len(led.get("visits") or led.get("landings") or []), "judge",
          json.dumps({k: sim.record.get(k) for k in ("n", "start", "fail_reason")}, default=str),
          "landings", len(sim.record.get("landings") or []), "dodges", len(sim.record.get("dodges") or []))


if __name__ == "__main__":
    import os
    main(sys.argv[1:], variant=os.environ.get("COMPASS_VPO_VARIANT"))
