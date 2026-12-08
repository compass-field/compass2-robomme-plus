#!/usr/bin/env python3
"""A PlusSim-like object backed by the ORIGINAL RoboMME PatternLock environment (offline tests only).

Serves an original episode through the PlusSim methods (status, reset, observe, frames, step, close) so that
plus_run_pl.run_plus_episode runs end to end without Plus starts. Packets carry front and wrist RGB-D with
extrinsics, joints, eef, gripper, task_goal, max_control_steps, terminated, truncated, status; frames() serves the
reset history (the conditioning video: every frame before the first execution frame, with frame_index). step()
takes the PlusSim 8-value joint action and sends the 7 joints (stick robot).

Without --inject the original task, wording, start pose (stick on the first node) and evaluator are served unchanged
(baseline runs).

Plus-pattern injection (test harness only; it reads and sets simulator state, the method sees only the packets).
The patterns were measured on the three released Plus demonstrations (work/ana):
  home   true: the execution starts at the home pose (the robot is put back to the reset pose after the video, as in
         Plus, where the expert draws to the first node from home).
  stick  {"angle": deg, "azim": deg, "len": m}: the stick is mounted at `angle` from the hand axis (Plus demos 0 / 13.7 /
         29.4), toward azimuth `azim` in the hand frame, `len` m long from its mount (top of the original cylinder,
         hand z 0.05; Plus demos ~0.10 / 0.07 / 0.045). Built as a copy of panda_stick.urdf whose stick cylinder
         and panda_hand_tcp are moved: the evaluator (agent.tcp) judges the real tip. The packets' eef_state is the
         native TCP of the ORIGINAL model (hand + 0.15 m on its z axis) in execution, as in Plus, and the real tip in
         the video (the Plus video stick is straight). Values "rand" are drawn from `seed`.
  grid   {"scale": s, "rot": deg, "shift": [dx, dy]}: after the video the disks are moved to the grid scaled by `s` and
         rotated by `rot` about its centre, then shifted (Plus demos: x1.0 / 0.9 / 1.2, rotation 0 / 6.3 / -10.7
         deg, shift up to 0.1 m). "rand" values are drawn from `seed`.
  judge  {"seq": [[r, c], ...]}: a forced long pattern (Plus: 3-10 segments with jumps over nodes) replaces the
         video's for the field (field_opts force_seq, test only) and a harness judge replaces the original evaluator
         (which fails any pass-over): see FakePlusPL._judge. For step-budget tests.
  seed   random seed of the injection.
Spec JSON on the command line: --inject '{"home": true, "stick": {"angle": 20, "azim": 90, "len": 0.07}}'

Usage: fake_plus_pl.py <episode> <out dir> [max_steps] [--video] [--inject '<json>'] [--opts '<json>']
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / "buttonunmaskswap"))

from runtime import arr, make_builder  # noqa: E402
from fake_plus_bus import KEYS, OBS_FLAGS, _xyz  # noqa: E402

URDF_DIR = Path(os.environ.get("PL_INJECT_URDF_DIR", "/tmp/pl_inject_urdf"))


def _rpy_from_R(R):
    """URDF rpy (fixed X, then Y, then Z) of a rotation matrix."""
    p = math.asin(-max(-1.0, min(1.0, R[2, 0])))
    if abs(math.cos(p)) > 1e-6:
        r = math.atan2(R[2, 1], R[2, 2])
        y = math.atan2(R[1, 0], R[0, 0])
    else:
        r, y = math.atan2(-R[1, 2], R[1, 1]), 0.0
    return r, p, y


def stick_urdf(angle_deg, azim_deg, length):
    """Write a panda_stick.urdf copy with an angled stick; return its path and the tip in the hand frame."""
    import mani_skill
    src_dir = Path(mani_skill.__file__).parent / "assets" / "robots" / "panda"
    src = (src_dir / "panda_stick.urdf").read_text()
    th, ph = math.radians(angle_deg), math.radians(azim_deg)
    d = np.array([math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)])
    m = np.array([0.0, 0.0, 0.05])
    c, tip = m + d * length / 2, m + d * length
    z = np.array([0.0, 0.0, 1.0])
    ax = np.cross(z, d)
    if np.linalg.norm(ax) < 1e-9:
        R = np.eye(3)
    else:
        ax = ax / np.linalg.norm(ax)
        K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        R = np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K
    r, p, y = _rpy_from_R(R)
    old = '<origin xyz="0 0 0.1" rpy="0 0 0"/>\n      <geometry>\n        <cylinder radius="0.008" length="0.1"/>'
    new = (f'<origin xyz="{c[0]:.6f} {c[1]:.6f} {c[2]:.6f}" rpy="{r:.6f} {p:.6f} {y:.6f}"/>\n      <geometry>\n'
           f'        <cylinder radius="0.008" length="{length:.4f}"/>')
    assert src.count(old) == 2, "unexpected panda_stick.urdf"
    out = src.replace(old, new).replace('<origin rpy="0 0 0" xyz="0 0 0.15"/>',
                                        f'<origin rpy="0 0 0" xyz="{tip[0]:.6f} {tip[1]:.6f} {tip[2]:.6f}"/>')
    URDF_DIR.mkdir(parents=True, exist_ok=True)
    for entry in src_dir.iterdir():               # mesh folders are referenced relative to the urdf
        if entry.is_dir() and not (URDF_DIR / entry.name).exists():
            (URDF_DIR / entry.name).symlink_to(entry)
    srdf = URDF_DIR / "panda_stick_inject.srdf"
    if not srdf.exists():
        srdf.write_text((src_dir / "panda_stick.srdf").read_text())
    f = URDF_DIR / f"panda_stick_inject_{os.getpid()}.urdf"
    f.write_text(out)
    # mplib looks for <name>.srdf next to the urdf
    s2 = f.with_suffix(".srdf")
    if not s2.exists():
        s2.write_text(srdf.read_text())
    return f, tip


class FakePlusPL:
    def __init__(self, max_steps: int = 1300, inject: dict | None = None):
        self.inject = dict(inject or {})
        self.rng = np.random.default_rng(int(self.inject.get("seed", 0)))
        self.record = {"inject": self.inject}
        st = self.inject.get("stick")
        if st:
            def val(k, lo, hi):
                v = st.get(k, "rand")
                return float(self.rng.uniform(lo, hi)) if v == "rand" else float(v)
            ang, az, ln = val("angle", 5, 32), val("azim", 0, 360), val("len", 0.045, 0.10)
            path, tip = stick_urdf(ang, az, ln)
            from mani_skill.agents.robots.panda.panda_stick import PandaStick
            PandaStick.urdf_path = str(path)
            self.record["stick"] = {"angle": round(ang, 2), "azim": round(az, 1), "len": round(ln, 4),
                                    "tip_h": np.round(tip, 4).tolist()}
        self.builder = make_builder("PatternLock", max_steps=max_steps)
        self.max_steps = max_steps
        self.env, self.hist, self.last, self.goal = None, None, None, None
        self.k = 0
        self.exec_native = False       # report the original model's TCP instead of agent.tcp (angled stick)
        js = self.inject.get("judge")
        self.judge = None if not js else {"seq": [list(map(int, rc)) for rc in js["seq"]], "counted": [], "prev": None}
        self.ended = None

    def status(self):
        return {"backend": "original RoboMME PatternLock (offline test)", "task": "PatternLock"}

    def _native_tcp(self):
        u = self.env.unwrapped
        hand = u.agent.robot.links_map["panda_hand"].pose
        p = np.asarray(arr(hand.p), dtype=float).reshape(-1)[:3]
        q = np.asarray(arr(hand.q), dtype=float).reshape(-1)[:4]
        w, x, y, z = q / np.linalg.norm(q)
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        return p + R @ np.array([0.0, 0.0, 0.15])

    def _packet(self, obs, k=-1, extra=None):
        o = {name: np.asarray(arr(obs[key][k])) for name, key in KEYS if key in obs}
        if self.exec_native and "eef_state" in o:
            e = np.asarray(o["eef_state"], dtype=float).reshape(-1).copy()
            e[:3] = self._native_tcp()
            o["eef_state"] = e
        p = {"obs": o, "task_goal": self.goal, "max_control_steps": self.max_steps}
        p.update(extra or {})
        return p

    def _grid(self, spec):
        u = self.env.unwrapped
        import sapien

        def val(k, lo, hi, default):
            v = spec.get(k, default)
            return float(self.rng.uniform(lo, hi)) if v == "rand" else float(v)
        s, rot = val("scale", 0.85, 1.15, 1.0), math.radians(val("rot", -15, 15, 0.0))
        sh = spec.get("shift", [0.0, 0.0])
        sh = self.rng.uniform(-0.03, 0.03, 2) if sh == "rand" else np.asarray(sh, dtype=float)
        P = np.array([_xyz(b) for b in u.buttons_grid])
        c = P[:, :2].mean(0)
        Rm = np.array([[math.cos(rot), -math.sin(rot)], [math.sin(rot), math.cos(rot)]])
        for b, p in zip(u.buttons_grid, P):
            xy = c + s * (Rm @ (p[:2] - c)) + sh
            q = np.asarray(arr(b.pose.q), dtype=float).reshape(-1)[:4]
            b.set_pose(sapien.Pose(p=[float(xy[0]), float(xy[1]), float(p[2])], q=q.tolist()))
        self.record["grid"] = {"scale": round(s, 3), "rot": round(math.degrees(rot), 2), "shift": np.round(sh, 3).tolist()}

    def reset(self, policy_revision=None, seed=None, episode=0):
        if self.env is not None:
            self.env.close()
        self.env = self.builder.make_env_for_episode(int(episode), **OBS_FLAGS)
        obs, info = self.env.reset()
        g = info["task_goal"]
        self.goal = g[0] if isinstance(g, list) else g
        self.hist = obs
        self.k = 0
        u = self.env.unwrapped
        try:
            self.record["seq"] = [int(u.buttons_grid.index(b)) for b in u.selected_buttons]
            self.record["n"] = int(round(math.sqrt(len(u.buttons_grid))))
        except Exception:
            pass
        if self.inject.get("grid"):
            self._grid(self.inject["grid"])
        if self.inject.get("stick"):
            self.exec_native = True
        if self.inject.get("home") or self.inject.get("grid"):
            # Plus starts the execution at home: put the robot back to the reset pose, then one still step
            from robomme.robomme_env.utils import reset_panda
            q = np.asarray(arr(reset_panda.get_reset_panda_param("qpos", gripper="stick")), dtype=float).reshape(-1)[:7]
            if self.inject.get("home"):
                u.agent.reset(q)
                act = q
            else:
                act = np.asarray(arr(obs["joint_state_list"][-1]), dtype=float).reshape(-1)[:7]
            obs, _, _, _, info = self.env.step(act)
            self.record["start"] = "home" if self.inject.get("home") else "first node (grid moved)"
            self.last = self._packet(obs, extra={"terminated": False, "truncated": False, "status": "ongoing"})
        else:
            self.last = self._packet(obs, extra={"terminated": False, "truncated": False, "status": "ongoing"})
        return self.last

    def observe(self):
        return self.last

    def frames(self, start, count):
        n = len(self.hist["front_rgb_list"]) - 1          # the last entry is the first execution frame
        idx = range(start, min(n, start + min(count, 64)))
        ex = self.exec_native
        self.exec_native = False                           # the video stick is straight: eef_state = the real tip
        try:
            return {"frames": [dict(self._packet(self.hist, k), frame_index=k) for k in idx]}
        finally:
            self.exec_native = ex

    def step(self, action):
        if self.ended is not None:
            return self.last
        act = np.asarray(action, dtype=np.float64).reshape(-1)[:7]
        self.k += 1
        obs, _, term, trunc, info = self.env.step(act)
        status = info.get("status", "unknown")
        u = self.env.unwrapped
        if self.k % 5 == 0:
            try:
                tcp = np.asarray(arr(u.agent.tcp.pose.p), dtype=float).reshape(-1)[:3]
                self.record.setdefault("tip", []).append([self.k, np.round(tcp, 4).tolist()])
            except Exception:
                pass
        try:
            self.record["achieved"] = [int(u.buttons_grid.index(b)) for b in u.achieved_list]
        except Exception:
            pass
        if self.judge is not None:
            status, term = self._judge(u), False
        if status in ("success", "fail"):
            self.ended = status
            self.record["end"] = {"step": self.k, "status": status}
            term = True
        self.last = self._packet(obs, extra={"terminated": bool(term), "truncated": bool(trunc), "status": status})
        return self.last

    def _judge(self, u):
        """Long-pattern judge (harness only): a node counts when the real tip rests on it (within 1 cm xy, below
        z 0.10, moving < 4 mm per step); passing over a node does not count. Success when the counted nodes equal
        the forced pattern; a counted node off the pattern fails."""
        j = self.judge
        tip = np.asarray(arr(u.agent.tcp.pose.p), dtype=float).reshape(-1)[:3]
        v = 9.0 if j.get("prev") is None else float(np.linalg.norm(tip - j["prev"]))
        j["prev"] = tip
        P = np.array([_xyz(b)[:2] for b in u.buttons_grid])
        n = int(round(math.sqrt(len(P))))
        d = np.linalg.norm(P - tip[:2], axis=1)
        i = int(d.argmin())
        if d[i] < 0.01 and tip[2] < 0.10 and v < 0.004:
            rc = [i // n + 1, i % n + 1]
            if not j["counted"] or j["counted"][-1] != rc:
                j["counted"].append(rc)
                self.record["judge"] = {"seq": j["seq"], "counted": j["counted"]}
        c, want = j["counted"], j["seq"]
        if c and c != want[:len(c)]:
            self.record["fail_reason"] = f"counted {c} vs pattern {want}"
            return "fail"
        if c == want:
            return "success"
        return "ongoing"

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
    from plus_run_pl import run_plus_episode
    sim = FakePlusPL(int(args[2]) if len(args) > 2 else 1300, inject=spec)
    opts = dict((spec or {}).get("field_opts", {}), **opts)
    rec = run_plus_episode(sim, out, reset_kwargs={"episode": ep}, video=video, opts=opts, variant=variant)
    out.mkdir(parents=True, exist_ok=True)
    (out / "inject.json").write_text(json.dumps(sim.record, indent=1, default=str))
    led = rec.get("ledger") or {}
    print("RESULT", ep, rec.get("status"), rec.get("steps"), rec.get("error"), "seq", sim.record.get("seq"),
          "achieved", sim.record.get("achieved"), "lit", led.get("lit"), "skipped", len(led.get("skipped") or []),
          "errors", led.get("n_errors"), "stick", json.dumps(sim.record.get("stick")), "grid", json.dumps(sim.record.get("grid")),
          "calls", rec.get("compile_calls"))


if __name__ == "__main__":
    main(sys.argv[1:], variant=os.environ.get("COMPASS_PL_VARIANT") or os.environ.get("COMPASS_VPO_VARIANT"))
