#!/usr/bin/env python3
"""Offline stress test of the Plus VideoUnmaskSwap runner on the released demonstrations (no simulator, no start).

The demonstration is served through the PlusSim interface (DemoSim): frames() is its conditioning video, the
control observations are the demonstration's own execution frames (the oracle's motion; the actions sent are
ignored), so the whole runner runs end to end: evidence, compile (model call), binding, field, every control step.
Each variant perturbs the frames (camera images and timing) before they are served. Per run it reports whether
anything raised out of the episode, the runner's fallbacks, field errors, and the identity check: at every oracle
grasp the field tracker's nearest container must be the one of the reference run (matched by the cube position
seen before the drop, so a different inventory numbering does not matter).

Usage: stress_demos.py <demo.npz> <out root> <variant> [<variant> ...]     (variant "ref" first; "all" = every one)
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
os.environ.setdefault("COMPASS_LLM_BROKER_INLINE", "1")

VARIANTS = ["ref", "dark", "bright", "jitter", "tint", "noise", "occl_front", "occl_wrist", "crop", "drop10",
            "drop_burst", "stutter", "start20", "start45", "end150", "combo", "reword",
            # v3 appearance stress (perception must not depend on the demos' look)
            "pale", "colourlight", "dim", "spot", "lowcontrast", "greydistract", "darklight"]
HUES = {"red": (330, 20), "green": (75, 165), "blue": (195, 265), "yellow": (45, 70), "orange": (15, 45),
        "purple": (265, 330)}


def _band_mask(o, cam, lo=0.012, hi=0.055):
    """Pixels of camera cam in the cube height band (depth only; the objects themselves, no simulator state)."""
    from perception import K_DEFAULT, backproject
    dk, ek, kk = (("front_depth", "front_camera_extrinsic", "front_camera_intrinsic") if cam == "front_rgb" else
                  ("wrist_depth", "wrist_camera_extrinsic", "wrist_camera_intrinsic"))
    K = o.get(kk)
    K = K_DEFAULT if K is None or np.asarray(K).shape != (3, 3) else np.asarray(K, float)
    w = backproject(np.asarray(o[dk], float).squeeze(), np.asarray(o[ek], float), K)
    return np.isfinite(w[..., 2]) & (w[..., 2] > lo) & (w[..., 2] < hi)


def perturb(name, rng, goal=""):
    """Returns (frame function f(i, obs) -> obs, video index function idx(n) -> list, exec prefix count)."""
    def ident(i, o):
        return o

    def rgbmap(fn):
        def f(i, o):
            o = dict(o)
            for k in ("front_rgb", "wrist_rgb"):
                o[k] = np.clip(fn(i, o[k].astype(float)), 0, 255).astype(np.uint8)
            return o
        return f

    gains = {}

    def jit(i, x):
        if i not in gains:
            gains[i] = (rng.uniform(0.8, 1.2, 3), rng.uniform(-15, 15))
        g, b = gains[i]
        return x * g + b

    def noise(i, o):
        o = dict(o)
        for k in ("front_depth", "wrist_depth"):
            d = o[k].astype(float) + rng.normal(0, 3, o[k].shape)
            d[rng.random(o[k].shape) < 0.02] = 0
            o[k] = d.astype(o[k].dtype)
        for k in ("front_rgb", "wrist_rgb"):
            o[k] = np.clip(o[k].astype(float) + rng.normal(0, 8, o[k].shape), 0, 255).astype(np.uint8)
        return o

    box = {"front": (int(rng.integers(40, 150)), int(rng.integers(60, 150))),
           "wrist": (int(rng.integers(40, 150)), int(rng.integers(40, 150)))}

    def occl(cam, a=100, b=400, size=60):
        def f(i, o):
            if not (a <= i < b):
                return o
            o = dict(o)
            y, x = box[cam]
            o[f"{cam}_rgb"] = o[f"{cam}_rgb"].copy()
            o[f"{cam}_rgb"][y:y + size, x:x + size] = 0
            o[f"{cam}_depth"] = o[f"{cam}_depth"].copy()
            o[f"{cam}_depth"][y:y + size, x:x + size] = 0
            return o
        return f

    def crop(i, o):
        o = dict(o)
        for cam in ("front", "wrist"):
            for k in (f"{cam}_rgb", f"{cam}_depth"):
                a = o[k].copy()
                a[:24], a[-24:], a[:, :24], a[:, -24:] = 0, 0, 0, 0
                o[k] = a
        return o

    every = lambda n: list(range(n))  # noqa: E731
    spots = {}

    def spot(i, x):
        if i // 150 not in spots:
            spots[i // 150] = (rng.uniform(40, 216), rng.uniform(40, 216), rng.uniform(50, 110))
        cu, cv, r = spots[i // 150]
        v, u = np.mgrid[0:x.shape[0], 0:x.shape[1]]
        g = 0.3 + 1.0 * np.exp(-((u - cu) ** 2 + (v - cv) ** 2) / (2 * r ** 2))
        return x * g[..., None]

    def greydist(i, o):
        """Cubes whose hue is none of the instruction's colours become grey, white or black (by brightness)."""
        import re
        from PIL import Image
        words = set(re.findall(r"\b(red|green|blue|yellow|orange|purple)\b", goal.lower()))
        o = dict(o)
        for k in ("front_rgb", "wrist_rgb"):
            m = _band_mask(o, k)
            if not m.any():
                continue
            x = o[k].copy()
            hsv = np.array(Image.fromarray(x).convert("HSV")).astype(float)
            hue = hsv[..., 0] * 360 / 255
            keep = np.zeros(m.shape, bool)
            for w in words:
                a, b = HUES[w]
                keep |= ((hue >= a) & (hue < b)) if a < b else ((hue >= a) | (hue < b))
            keep &= hsv[..., 1] > 0.25 * 255
            ch = m & ~keep
            v = hsv[..., 2]
            lvl = np.where(v > 170, 235, np.where(v > 90, 128, 30))
            x[ch] = lvl[ch][:, None]
            o[k] = x
        return o
    if name == "ref":
        return ident, every, 0
    if name == "dark":
        return rgbmap(lambda i, x: x * 0.6), every, 0
    if name == "bright":
        return rgbmap(lambda i, x: x * 1.35 + 10), every, 0
    if name == "jitter":
        return rgbmap(jit), every, 0
    if name == "tint":
        return rgbmap(lambda i, x: x * np.array([1.15, 1.0, 0.82])), every, 0
    if name == "noise":
        return noise, every, 0
    if name == "occl_front":
        return occl("front"), every, 0
    if name == "occl_wrist":
        return occl("wrist"), every, 0
    if name == "crop":
        return crop, every, 0
    if name == "drop10":
        return ident, lambda n: [i for i in range(n) if i < 5 or rng.random() > 0.10], 0
    if name == "drop_burst":
        return ident, lambda n: [i for i in range(n) if not (300 <= i < 330 or 500 <= i < 530)], 0
    if name == "stutter":       # frozen for 15 frames, then a jump, every 100 frames
        return ident, lambda n: [i if (i % 100) >= 15 or i < 50 else i - (i % 100) for i in range(n)], 0
    if name == "start20":
        return ident, lambda n: list(range(20, n)), 0
    if name == "start45":
        return ident, lambda n: list(range(45, n)), 0
    if name == "end150":        # control starts 150 frames earlier (the containers wander longer into control)
        return ident, lambda n: list(range(n - 150)), 150
    if name == "reword":        # the instruction in other words (frames unchanged; DemoSim rewrites the goal)
        return ident, every, 0
    if name == "pale":           # desaturated scene (unsaturated objects)
        return rgbmap(lambda i, x: x.mean(-1, keepdims=True) * 0.7 + x * 0.3), every, 0
    if name == "colourlight":    # strong coloured (warm) light
        return rgbmap(lambda i, x: x * np.array([1.35, 0.85, 0.6]) + np.array([25, 0, 0])), every, 0
    if name == "darklight":      # dim, blue-tinted light
        return rgbmap(lambda i, x: x * np.array([0.3, 0.35, 0.5])), every, 0
    if name == "dim":
        return rgbmap(lambda i, x: x * 0.35), every, 0
    if name == "spot":           # a moving spot light, dark elsewhere
        return rgbmap(spot), every, 0
    if name == "lowcontrast":
        return rgbmap(lambda i, x: (x - 128) * 0.4 + 128), every, 0
    if name == "greydistract":   # distractor cubes recoloured grey / white / black
        return greydist, every, 0
    if name == "combo":
        f1, f2, f3 = rgbmap(jit), noise, occl("front")
        return (lambda i, o: f3(i, f2(i, f1(i, o)))), (lambda n: [i for i in range(n) if i < 5 or rng.random() > 0.10]), 0
    raise ValueError(name)


class DemoSim:
    def __init__(self, z, variant, seed=0):
        self.z = z
        rng = np.random.default_rng(seed)
        self.fn, idx, pre = perturb(variant, rng, goal=str(z["goal"]))
        nv = int(z["is_video"].sum())
        self.vidx = idx(nv)
        self.eidx = list(range(nv - pre, len(z["subgoal"])))
        self.goal = str(z["goal"])
        if variant == "reword":
            import re
            g = re.sub(r"container hiding the (\w+) cube", r"box that covers the \1 block", self.goal)
            g = re.sub(r"one hiding the (\w+) cube", r"box over the \1 block", g)
            g = re.sub(r"containers hiding (\w+) cubes", r"boxes that cover \1 blocks", g)
            self.goal = g.replace("pick up", "lift").replace("Watch the video carefully, then", "After the video,")
        self.k = 0
        self.grasps = []
        self.field = None
        self._armed, self._sub, self._held = False, None, False

    def _obs(self, t):
        z = self.z
        o = {"front_rgb": z["front_rgb"][t], "front_depth": z["front_depth"][t], "wrist_rgb": z["wrist_rgb"][t],
             "wrist_depth": z["wrist_depth"][t], "front_camera_extrinsic": z["front_camera_extrinsic"][t],
             "wrist_camera_extrinsic": z["wrist_camera_extrinsic"][t], "joint_state": z["joint_state"][t],
             "eef_state": z["eef_state"][t], "gripper_state": z["gripper_state"][t],
             "front_camera_intrinsic": z["front_K"], "wrist_camera_intrinsic": z["wrist_K"]}
        return self.fn(t, o)

    def _packet(self, t, **extra):
        p = {"obs": self._obs(t), "task_goal": self.goal, "max_control_steps": len(self.eidx) - 1}
        p.update(extra)
        return p

    def status(self):
        return {"backend": "demo replay"}

    def reset(self, **kw):
        self.k = 0
        return self.observe()

    def observe(self):
        return self._packet(self.eidx[self.k], terminated=False, truncated=False, status="ongoing")

    def frames(self, start, count):
        return {"frames": [dict(self._packet(self.vidx[i]), frame_index=i)
                           for i in range(start, min(len(self.vidx), start + min(count, 64)))]}

    def step(self, action):
        self.k = min(self.k + 1, len(self.eidx) - 1)
        t = self.eidx[self.k]
        self._oracle(t)
        end = self.k >= len(self.eidx) - 1
        return self._packet(t, terminated=False, truncated=end, status="timeout" if end else "ongoing")

    def _oracle(self, t):
        """Oracle grasps (gripper closing during a pick subgoal): the field tracker's nearest container then."""
        z = self.z
        sub, g = str(z["subgoal"][t]), float(z["gripper_state"][t][0])
        if sub != self._sub:
            self._sub, self._armed = sub, False
        if not sub.startswith("pick") or self._held:
            if self._held and g > 0.038:
                self._held = False
            return
        if g > 0.038:
            self._armed = True
        elif self._armed and g < 0.036:
            self._held, self._armed = True, False
            fld = getattr(self.field, "inner", self.field)
            tr = getattr(fld, "tracker", None)
            tcp = np.asarray(z["eef_state"][t][:2], float)
            rec = {"k": self.k, "subgoal": sub}
            if tr is not None:
                d = {t2.key: float(np.linalg.norm(t2.pos - tcp)) for t2 in tr.tracks}
                near = min(d, key=d.get) if d else None
                rec.update(nearest=None if near is None else str(near), d=None if near is None else round(d[near], 3),
                           field_target=str(getattr(fld, "key", None)))
            self.grasps.append(rec)

    def close(self):
        pass


class DummyClient:
    def reset(self):
        return {"reset_finished": True}

    def infer(self, obs):
        s = np.asarray(obs["observation/state"], float).reshape(-1)
        a = np.concatenate([s[:7], [1.0]])
        return {"actions": np.tile(a, (16, 1))}


def main():
    npz, root = sys.argv[1], Path(sys.argv[2])
    names = sys.argv[3:] or ["all"]
    if names == ["all"]:
        names = VARIANTS
    import runtime
    import plus_run_vus
    z = dict(np.load(npz))
    root.mkdir(parents=True, exist_ok=True)
    ref_path = root / "ref_picks.json"
    orig = runtime.run_episode
    for name in names:
        out = root / name
        sim = DemoSim(z, name, seed=hash(name) % 1000)

        def run_ep(ep, task, *a, **kw):
            sim.field = task
            return orig(ep, task, *a, **kw)
        runtime.run_episode = run_ep
        t0 = time.time()
        raised = None
        try:
            rec = plus_run_vus.run_plus_episode(sim, out, reset_kwargs=None, client=DummyClient(), video=False)
        except Exception as exc:          # noqa: BLE001 - counted: an exception out of the episode
            rec, raised = {}, repr(exc) + "\n" + traceback.format_exc()[-1500:]
        inv = {}
        try:
            inv = {str(c["id"]): c["xy"] for c in json.loads((out / "dump" / "ep0" / "inventory.json").read_text())}
        except Exception:
            pass
        picks = [dict(g, xy=inv.get(g.get("nearest"))) for g in sim.grasps]
        if name == "ref":
            ref_path.write_text(json.dumps(picks, indent=1))
        ref = json.loads(ref_path.read_text()) if ref_path.exists() else []
        ok = []
        for j, g in enumerate(picks):
            r = ref[j] if j < len(ref) else None
            ok.append(bool(r and g.get("xy") and r.get("xy") and np.linalg.norm(np.array(g["xy"]) - np.array(r["xy"])) < 0.03))
        led = rec.get("ledger") or {}
        res = {"demo": Path(npz).stem, "variant": name, "status": rec.get("status"), "steps": rec.get("steps"),
               "raised": raised, "error": rec.get("error") or rec.get("error_before_control"),
               "fallbacks": [f"{f['stage']}: {f['kind']}" for f in rec.get("fallbacks", [])],
               "field_errors": len(led.get("field_errors") or []), "policy_mode": led.get("policy_mode") or led.get("policy_fallback"),
               "targets": (rec.get("compiled") or {}).get("targets"), "n_cubes": len(inv),
               "model_calls": len(rec.get("model_calls") or []) + int(rec.get("compile_calls") or 0),
               "picks_ok": ok, "picks": [(g.get("nearest"), g.get("field_target")) for g in picks],
               "recovered": led.get("recovered"), "triggers": [t.get("trigger") for t in rec.get("triggers") or []],
               "checks": sum((t.get("checks") or [] for t in rec.get("triggers") or []), []),
               "calls": [c.get("kind") for c in rec.get("model_calls") or []], "breaks": [b.get("kind") for b in (led.get("premise") or {}).get("breaks", [])],
               "wall_s": round(time.time() - t0, 1)}
        with open(root / "results.jsonl", "a") as f:
            f.write(json.dumps(res, default=str) + "\n")
        print("STRESS", json.dumps(res, default=str), flush=True)
    runtime.run_episode = orig


if __name__ == "__main__":
    main()
