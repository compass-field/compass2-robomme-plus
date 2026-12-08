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
    # v3 robustness: target colour changed to unsaturated / unseen colours (instruction word changed with it)
    "rc_grey": {"recolour": {"hue": [190, 260], "rgb": [128, 128, 128], "word": ["blue", "grey"]}},
    "rc_white": {"recolour": {"hue": [190, 260], "rgb": [236, 236, 236], "word": ["blue", "white"]}},
    "rc_black": {"recolour": {"hue": [190, 260], "rgb": [28, 28, 28], "word": ["blue", "black"]}},
    "rc_pink": {"recolour": {"hue": [190, 260], "rgb": [240, 130, 190], "word": ["blue", "pink"]}},
    # lighting: coloured light, a spot light, dim light, low contrast
    "tint_warm": {"tint": [1.3, 1.0, 0.55]},
    "tint_green": {"tint": [0.7, 1.25, 0.75]},
    "spot": {"spot": {"u": 0.45, "v": 0.55, "r": 0.35, "floor": 0.25}},
    "dim": {"jitter": {"gain": 0.0, "chan": 0.0, "scale": 0.33}},
    "lowcontrast": {"contrast": 0.45},
    # more, denser objects: rendered cubes in waves (distractor colours), each covered by a rendered container
    "dense": {"cubes": {"n": 6, "seed": 1}},
    "dense_grey": {"cubes": {"n": 6, "seed": 2}, "recolour": {"hue": [190, 260], "rgb": [128, 128, 128], "word": ["blue", "grey"]}},
    "dark_tint_dense": {"cubes": {"n": 4, "seed": 3}, "tint": [1.2, 1.0, 0.7], "jitter": {"gain": 0.0, "chan": 0.0, "scale": 0.5}},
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
        rc = spec.get("recolour")
        if rc and rc.get("word"):
            a, b = rc["word"]
            self.goal = self.goal.replace(a, b).replace(a.capitalize(), b.capitalize())
        self.extra_cubes = self._extra_cubes(spec["cubes"]) if spec.get("cubes") else []
        g = spec.get("goal")
        if g == "first":          # one step only
            self.goal = self.goal.split(", followed")[0].split(", and finally")[0].rstrip(".") + "."
        elif g == "missing":      # a colour that is in no scene
            self.goal = self.goal.replace("red", "pink") if "red" in self.goal else self.goal + " Then the one hiding the pink cube."
        elif g == "phrase":       # other wording
            self.goal = (self.goal.replace("containers hiding", "containers that hide").replace("the one hiding", "the container that conceals")
                         .replace("Watch the video carefully, then", "After watching the video,"))

    def _extra_cubes(self, spec):
        """Free table spots (>= 9 cm from every container top of the first control frame, found by the harness from
        depth) for extra cubes; each appears at a wave frame and is covered by a container 30 frames later."""
        from tasks.plus_containers import top_faces
        o = self._packet(self.nv)["obs"]
        tops = [np.asarray(d["xy"], float) for d in top_faces(np.asarray(o["front_depth"], float).squeeze(),
                                                               np.asarray(o["front_camera_extrinsic"], float).reshape(-1, 4)[:3])]
        tops += [np.asarray(d["xy"], float) for d in top_faces(np.asarray(o["wrist_depth"], float).squeeze(),
                                                                np.asarray(o["wrist_camera_extrinsic"], float).reshape(-1, 4)[:3])]
        rng = np.random.default_rng(int(spec.get("seed", 0)))
        cols = [(255, 140, 0), (240, 220, 30), (140, 50, 200), (25, 25, 25), (235, 235, 235), (120, 70, 30)]
        out = []
        for _ in range(2000):
            if len(out) >= int(spec.get("n", 4)):
                break
            p = np.array([rng.uniform(-0.22, 0.12), rng.uniform(-0.24, 0.24)])
            if all(np.linalg.norm(p - q) > 0.09 for q in tops + [c[0] for c in out]):
                t0 = int(rng.integers(5, max(6, self.nv - 45)))
                out.append((p, cols[len(out) % len(cols)], t0, t0 + 30))
        return out

    def _perturb(self, pk, video_t=None):
        o = dict(pk["obs"])
        s = self.spec
        self.n_obs += 1
        from fake_plus_bus import render_box
        from fake_plus_vus import rings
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
            E3 = np.asarray(o[ek], float).reshape(-1, 4)[:3]
            for p, col, t0, t1 in self.extra_cubes:
                if video_t is not None and video_t < t0:
                    continue
                if video_t is not None and video_t < t1:
                    r2, d2 = render_box(sq, dq, E3, [p[0], p[1], 0.016, 0.016, 0.032])
                    m = d2.reshape(dq.shape) != dq
                    sq[m] = col
                else:
                    r2, d2 = render_box(sq, dq, E3, [p[0], p[1], 0.025, 0.025, 0.0735])
                    m = d2.reshape(dq.shape) != dq
                    top = m & np.all(r2 == (170, 175, 185), axis=-1)
                    sq[m] = (200, 200, 206)
                    sq[top] = (238, 238, 240)
                dq[...] = d2.reshape(dq.shape)
            if s.get("recolour"):
                rc = s["recolour"]
                from PIL import Image
                hsv = np.array(Image.fromarray(sq).convert("HSV")).astype(float)
                hue, sat, val = hsv[..., 0] * 360 / 255, hsv[..., 1] / 255, hsv[..., 2] / 255
                lo, hi = rc["hue"]
                m = (hue >= lo) & (hue <= hi) & (sat > 0.35) & (val > 0.12)
                shade = np.clip(val[m] / 0.8, 0.35, 1.15)[:, None]
                sq[m] = np.clip(np.asarray(rc["rgb"], float)[None] * shade, 0, 255).astype(sq.dtype)
            if s.get("tint"):
                sq[...] = np.clip(sq.astype(float) * np.asarray(s["tint"], float)[None, None], 0, 255).astype(sq.dtype)
            if s.get("spot"):
                sp = s["spot"]
                v_, u_ = np.mgrid[0:H, 0:W]
                r = np.hypot(u_ / W - sp["u"], v_ / H - sp["v"]) / sp["r"]
                g = np.clip(sp.get("floor", 0.25) + (1 - sp.get("floor", 0.25)) * np.exp(-r ** 2) * 1.4, 0, 1.6)
                sq[...] = np.clip(sq.astype(float) * g[..., None], 0, 255).astype(sq.dtype)
            if s.get("contrast"):
                c = float(s["contrast"])
                f = sq.astype(float)
                sq[...] = np.clip((f - f.mean()) * c + f.mean(), 0, 255).astype(sq.dtype)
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
            # the same containers as the demonstration's grasps (order free: "all" steps have no order; a re-grasp of
            # the same container in the demonstration counts once)
            og1 = []
            for g in og:
                if all(np.linalg.norm(g - h) > 0.035 for h in og1):
                    og1.append(g)
            ok = len(txy) == len(og1) and all(any(np.linalg.norm(np.asarray(a) - b) < 0.035 for b in og1) for a in txy)
        line = {"demo": ep, "variant": name, "escaped": esc, "error": err, "caught": caught,
                "fallbacks": [f["kind"] for f in rec.get("fallbacks", [])], "steps": rec.get("steps"),
                "calls": rec.get("compile_calls"), "targets": rec.get("targets"), "targets_match_oracle": ok,
                "wall": round(time.time() - t, 1)}
        print(json.dumps(line), flush=True)
        with open(root / "stress.jsonl", "a") as f:
            f.write(json.dumps(line, default=str) + "\n")


if __name__ == "__main__":
    main()
