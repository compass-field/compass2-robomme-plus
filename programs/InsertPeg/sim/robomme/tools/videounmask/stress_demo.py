#!/usr/bin/env python3
"""Offline stress test of the Plus VideoUnmask pipeline on the released demonstrations with perturbations (no Plus
start, no simulator: DemoSim replays the demonstration open loop and a dummy policy holds still; the model calls are
real). Counts exceptions (escaped: the episode record ends in "error"; caught: preparation, control loop or field
exceptions turned into a fallback), the fallbacks taken, and whether the resolved targets match the demonstration's
oracle grasps.

Usage: stress_demo.py <code dir> <h5> <out root> <demo episode> <variant name>...   (variants: VARIANTS below)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

CODE = Path(sys.argv[1]).resolve()
R = CODE / "sim" / "robomme"
for p in (R, R / "tools" / "videounmaskswap", R / "tools" / "videounmask", R / "tools" / "buttonunmaskswap"):
    sys.path.insert(0, str(p))

from plus_demo_sim import DemoSim  # noqa: E402

P2 = [[0.2, 0.0445, 0.015, 0.0224, 0.30], [0.2, -0.0445, 0.015, 0.0224, 0.30]]
VARIANTS = {
    "base": {},
    "occlude": {"occlude": {"frac": 0.35, "size": 70}},
    "crop": {"crop": 24},
    "drop30": {"drop": 0.3},
    "drop60": {"drop": 0.6},
    "trim_start": {"trim_start": 30},
    "trim_end": {"trim_end": 25},
    "fast": {"stride": 2},
    "slow": {"repeat": 2},
    "jitter": {"jitter": {"gain": 0.25, "chan": 0.12}},
    "dark": {"jitter": {"gain": 0.0, "chan": 0.0, "scale": 0.6}},
    "rings": {"rings": {"seed": 5, "period": 20}},
    "rings_dense": {"rings": {"seed": 9, "period": 6}},
    "pillars_moved": {"pillars": [[0.12, 0.10, 0.015, 0.0224, 0.30], [0.05, -0.12, 0.015, 0.0224, 0.30]]},
    "pillars_wide": {"pillars": [[0.2, 0.0445, 0.03, 0.04, 0.30], [0.2, -0.0445, 0.03, 0.04, 0.30]]},
    "boxes": {"boxes": {"xy": [[-0.15, -0.2], [0.0, 0.22], [0.15, 0.2]], "from": 40}},
    "goal_one": {"goal": "first"},
    "goal_missing": {"goal": "missing"},
    "goal_phrase": {"goal": "phrase"},
    "noisy_all": {"drop": 0.3, "jitter": {"gain": 0.2, "chan": 0.1}, "rings": {"seed": 3, "period": 12},
                  "occlude": {"frac": 0.2, "size": 50}},
}


class PDemo(DemoSim):
    def __init__(self, h5, ep, spec, seed=0):
        super().__init__(h5, ep)
        self.spec = spec
        self.rng = np.random.default_rng(seed)
        idx = list(range(self.nv))
        if spec.get("trim_start"):
            idx = idx[spec["trim_start"]:]
        if spec.get("trim_end"):
            idx = idx[:-spec["trim_end"]]
        if spec.get("stride"):
            idx = idx[::spec["stride"]]
        if spec.get("repeat"):
            idx = [i for i in idx for _ in range(spec["repeat"])]
        if spec.get("drop"):
            keep = self.rng.random(len(idx)) >= spec["drop"]
            idx = [i for i, k in zip(idx, keep) if k]
        self.vidx = idx
        self.n_obs = 0
        g = spec.get("goal")
        if g == "first":          # one step only
            self.goal = self.goal.split(", followed")[0].split(", and finally")[0].rstrip(".") + "."
        elif g == "missing":      # a colour that is in no scene
            self.goal = self.goal.replace("red", "pink") if "red" in self.goal else self.goal + " Then the one hiding the pink cube."
        elif g == "phrase":       # other wording
            self.goal = (self.goal.replace("containers hiding", "containers that hide").replace("the one hiding", "the container that conceals")
                         .replace("Watch the video carefully, then", "After watching the video,"))

    def _perturb(self, pk, video_t=None):
        o = dict(pk["obs"])
        s = self.spec
        self.n_obs += 1
        from fake_plus_bus import render_box
        from fake_plus_vus_vu import rings
        for cam, dk, ek in (("front_rgb", "front_depth", "front_camera_extrinsic"), ("wrist_rgb", "wrist_depth", "wrist_camera_extrinsic")):
            rgb = np.array(o[cam]).copy()
            dep = np.array(o[dk]).copy()
            sq = rgb
            dq = dep.reshape(dep.shape[0], dep.shape[1])      # a view: (H, W) or (H, W, 1) depth
            H, W = sq.shape[:2]
            boxes = list(s.get("pillars", []))
            bx = s.get("boxes")
            if bx and (video_t is None or video_t >= bx.get("from", 0)):
                boxes += [[x, y, 0.024, 0.024, 0.0735] for x, y in bx["xy"]]
            for b in boxes:
                r2, d2 = render_box(sq, dq, np.asarray(o[ek], float).reshape(-1, 4)[:3], b)
                sq[...] = r2
                dq[...] = d2.reshape(dq.shape)
            if s.get("crop"):
                c = s["crop"]
                for sl in ((slice(0, c), slice(None)), (slice(H - c, H), slice(None)), (slice(None), slice(0, c)), (slice(None), slice(W - c, W))):
                    sq[sl] = 0
                    dq[sl] = 0
            if s.get("occlude") and video_t is not None and self.rng.random() < s["occlude"]["frac"]:
                z = s["occlude"]["size"]
                u, v = self.rng.integers(0, W - z), self.rng.integers(0, H - z)
                sq[v:v + z, u:u + z] = 0
                dq[v:v + z, u:u + z] = 0
            if s.get("jitter"):
                j = s["jitter"]
                g = j.get("scale", 1.0) * (1 + self.rng.uniform(-j["gain"], j["gain"]))
                ch = 1 + self.rng.uniform(-j["chan"], j["chan"], 3)
                sq[...] = np.clip(sq.astype(float) * g * ch, 0, 255).astype(sq.dtype)
            if s.get("rings"):
                sq[...] = rings(sq, self.n_obs + (0 if cam == "front_rgb" else 7), s["rings"])
            o[cam] = rgb
            o[dk] = dep
        return dict(pk, obs=o, task_goal=self.goal)

    def reset(self, **kw):
        return self._perturb(super().reset(**kw))

    def observe(self):
        return self._perturb(super().observe())

    def step(self, action):
        return self._perturb(super().step(action))

    def frames(self, start, count):
        idx = range(start, min(len(self.vidx), start + min(count, 64)))
        return {"frames": [dict(self._perturb(self._packet(self.vidx[k]), video_t=self.vidx[k]), frame_index=k) for k in idx]}


class HoldClient:
    """Dummy policy: hold the current joints, gripper open (DemoSim ignores actions anyway)."""

    def reset(self, *a, **k):
        return {"reset_finished": True}

    def infer(self, obs):
        s = np.asarray(obs["observation/state"], float).reshape(-1)
        a = np.concatenate([s[:7], [1.0]])
        return {"actions": np.tile(a, (16, 1))}


def oracle_grasps(h5, ep):
    from plus_episode import parse_packet
    sim = DemoSim(h5, ep)
    out, prev = [], 0.04
    for s, pk in sim.exec_packets():
        p = parse_packet(pk)
        tcp = np.asarray(p["eef"], float)[:3]
        if prev > 0.035 and p["finger"] < 0.035 and tcp[2] < 0.1:
            out.append(tcp[:2])
        prev = p["finger"]
    return out


def main():
    h5, root, ep = sys.argv[2], Path(sys.argv[3]), int(sys.argv[4])
    names = sys.argv[5:] or list(VARIANTS)
    import plus_run_vu
    og = oracle_grasps(h5, ep)
    for name in names:
        out = root / f"d{ep}_{name}"
        sim = PDemo(h5, ep, VARIANTS[name], seed=ep * 100 + len(name))
        t = time.time()
        try:
            rec = plus_run_vu.run_plus_episode(sim, out, reset_kwargs={}, client=HoldClient(), video=False)
            esc = rec.get("status") == "error"
            err = rec.get("error")
        except Exception as exc:          # outside run_plus_episode's own guard
            rec, esc, err = {}, True, repr(exc)
        caught = int(bool(rec.get("prep_error"))) + int(bool(rec.get("control_error"))) + len(rec.get("field_errors", []))
        txy = rec.get("target_xy") or []
        ok = None
        if not VARIANTS[name].get("goal"):
            ok = len(txy) == len(og) and all(np.linalg.norm(np.asarray(a) - b) < 0.035 for a, b in zip(txy, og))
        line = {"demo": ep, "variant": name, "escaped": esc, "error": err, "caught": caught,
                "fallbacks": [f["kind"] for f in rec.get("fallbacks", [])], "steps": rec.get("steps"),
                "calls": rec.get("compile_calls"), "targets": rec.get("targets"), "targets_match_oracle": ok,
                "wall": round(time.time() - t, 1)}
        print(json.dumps(line), flush=True)
        with open(root / "stress.jsonl", "a") as f:
            f.write(json.dumps(line, default=str) + "\n")


if __name__ == "__main__":
    main()
