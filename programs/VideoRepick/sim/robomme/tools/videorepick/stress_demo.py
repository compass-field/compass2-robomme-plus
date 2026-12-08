#!/usr/bin/env python3
"""Offline stress test of the VideoRepick Plus runner on a perturbed Plus demonstration (no simulator start, no GPU).

The demonstration is replayed (tools/videounmask/plus_demo_sim.DemoSim) through run_plus_episode with a stub policy
(the replay follows the oracle whatever the actions), after a perturbation of the video and / or every observation:

  none          the demonstration as recorded
  occlude       grey box over the gripper in both cameras during video frames 40-200 (the pick)
  crop          the front camera's top 30% and right 20% blanked in every frame
  drop          15% of the video frames dropped at random
  shift         images 3 frames ahead of the robot state in the video
  early, late   the pick earlier (first 40 video frames cut) or later (first frame repeated 150 times)
  hue, dark, bright   hue rotated 25 degrees / brightness x0.65 / x1.35 in every frame
  light         moving coloured light patches (random colours) in every frame
  noproprio     no TCP / finger state in the video (the grasp event cannot be seen)
  sparse        every third video frame only (objects jump ~1 cm between frames)
  hue120, pale  hue rotated 120 degrees / saturation x0.4, brightness x1.15 (pale objects)
  lightstrong   the light patches at 75 % opacity
  noise         RGB noise (sigma 12) and depth noise (sigma 3 mm) in every frame
  nowrist       no wrist camera image or depth in the video
  grey, white, black   the objects (pixels 6-90 mm above the table, from the observation's depth) recoloured
                unsaturated grey / white / black
  texture       a saturated striped texture on the table
  tint          red-orange light over the whole scene (channels x1.15, 0.55, 0.45)
  spot          a moving spot light (bright centre, the rest at 25 %)
  dim           brightness x0.3 with RGB noise
  greylight     grey objects under the light patches at 60 % opacity
  s512, s512grey   the video sampled at 512 uniform timestamps (runtime limit of the frozen tests), grey objects

Checks: no exception escapes the runner; at every oracle grasp in the execution the field's target is the object
under the TCP (within 3 cm). Prints one RESULT json line.

Usage: stress_demo.py <h5> <episode> <variant> <out dir> [seed]
"""
from __future__ import annotations

import colorsys
import json
import sys
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT, HERE, HERE.parent / "videounmask"):
    sys.path.insert(0, str(p))

from plus_demo_sim import DemoSim  # noqa: E402

APPEARANCE = ("grey", "white", "black", "texture", "tint", "spot", "dim", "greylight", "s512grey")


class StubClient:
    def reset(self):
        return {"reset_finished": True}

    def infer(self, obs):
        s = np.asarray(obs["observation/state"], dtype=float).reshape(-1)[:8]
        a = s.copy()
        a[7] = 1.0
        return {"actions": np.tile(a, (10, 1))}


def _hsv_shift(rgb, dh=0.0, sv=1.0, v=1.0):
    from PIL import Image
    hsv = np.asarray(Image.fromarray(rgb).convert("HSV")).astype(float)
    hsv[..., 0] = (hsv[..., 0] + dh * 255.0 / 360.0) % 255.0
    hsv[..., 1] = np.clip(hsv[..., 1] * sv, 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] * v, 0, 255)
    return np.asarray(Image.fromarray(hsv.astype(np.uint8), "HSV").convert("RGB"))


class PerturbSim(DemoSim):
    def __init__(self, h5, ep, variant, seed=0):
        super().__init__(h5, ep)
        self.variant, self.rng = variant, np.random.default_rng(seed)
        v = list(range(self.nv))
        if variant == "drop":
            v = [i for i in v if i in (0, self.nv - 1) or self.rng.random() > 0.15]
        elif variant == "early":
            v = v[40:]
        elif variant == "late":
            v = [0] * 150 + v
        elif variant == "sparse":
            v = v[::3] + ([v[-1]] if v[-1] % 3 else [])
        elif variant.startswith("s512"):
            # the runtime limit of the frozen tests: at most 512 uniformly sampled video timestamps, both endpoints
            v = sorted(set(np.linspace(0, self.nv - 1, 512).round().astype(int).tolist()))
        self.vidx = v
        self.blobs = [(self.rng.uniform(0, 256, 2), self.rng.normal(0, 1.5, 2), self.rng.uniform(0, 360), self.rng.uniform(25, 55))
                      for _ in range(4)]

    def _objmask(self, o, cam):
        """Harness only: pixels 6-90 mm above the table (the objects, the button cap, low robot parts), from the
        observation's own depth (no simulator state)."""
        from perception import K_DEFAULT, backproject
        dk, ek, kk = f"{cam}_depth", f"{cam}_camera_extrinsic", f"{cam}_camera_intrinsic"
        if dk not in o or ek not in o:
            return None
        K = np.asarray(o.get(kk, K_DEFAULT), float).reshape(3, 3)
        w = backproject(np.asarray(o[dk], float).squeeze(), np.asarray(o[ek], float).reshape(-1, 4)[:3], K)
        z = w[..., 2]
        return np.isfinite(z) & (z > 0.006) & (z < 0.09) & (np.abs(w[..., 1]) < 0.4), np.isfinite(z) & (z < 0.004)

    def _appearance(self, o, t):
        """Object / table appearance variants (geometry unchanged): grey, white, black objects, textured table,
        coloured global light, a moving spot light, dim light."""
        v = self.variant
        for cam in ("front", "wrist"):
            k = f"{cam}_rgb"
            if k not in o:
                continue
            m = self._objmask(o, cam)
            if m is None:
                continue
            obj, table = m
            rgb = np.array(o[k], dtype=float, copy=True)
            lum = rgb.mean(-1, keepdims=True)
            if v in ("grey", "greylight", "s512grey"):
                rgb[obj] = (0.35 * lum + 0.65 * 120.0)[obj] * np.ones(3)
            elif v == "white":
                rgb[obj] = np.clip(170 + 0.4 * lum, 0, 255)[obj] * np.ones(3)
            elif v == "black":
                rgb[obj] = np.clip(18 + 0.12 * lum, 0, 255)[obj] * np.ones(3)
            elif v == "texture":
                yy, xx = np.mgrid[0:rgb.shape[0], 0:rgb.shape[1]]
                tex = np.stack([(np.sin(xx / 5.0) > 0) * 200 + 30, (np.sin(yy / 7.0 + xx / 11.0) > 0) * 180 + 40,
                                (np.cos(yy / 4.0) > 0) * 160 + 50], -1).astype(float)
                rgb[table] = tex[table]
            if v == "tint":
                rgb = rgb * np.array([1.15, 0.55, 0.45])
            elif v == "spot":
                yy, xx = np.mgrid[0:rgb.shape[0], 0:rgb.shape[1]]
                c = np.array([128 + 70 * np.sin(t / 60.0), 128 + 70 * np.cos(t / 45.0)])
                g = np.exp(-((yy - c[0]) ** 2 + (xx - c[1]) ** 2) / (2 * 45.0 ** 2))[..., None]
                rgb = rgb * (0.25 + 1.1 * g)
            elif v == "dim":
                rgb = rgb * 0.3 + self.rng.normal(0, 4, rgb.shape)
            o[k] = np.clip(rgb, 0, 255).astype(np.uint8)
        if v == "greylight":
            for cam in ("front_rgb", "wrist_rgb"):
                if cam in o:
                    o[cam] = self._img_light(o[cam], t, 0.6)
        return o

    def _img_light(self, rgb, t, a):
        yy, xx = np.mgrid[0:rgb.shape[0], 0:rgb.shape[1]]
        out = rgb.astype(float)
        for c, v, h, r in self.blobs:
            cc = (c + v * t) % 256
            m = np.exp(-((yy - cc[0]) ** 2 + (xx - cc[1]) ** 2) / (2 * r * r))[..., None]
            col = np.array(colorsys.hsv_to_rgb(h / 360.0, 0.6, 1.0)) * 255
            out = out * (1 - a * m) + col * a * m
        return np.clip(out, 0, 255).astype(np.uint8)

    def _img(self, rgb, t, cam):
        rgb = np.array(rgb, dtype=np.uint8, copy=True)
        if self.variant == "hue":
            return _hsv_shift(rgb, dh=25.0)
        if self.variant == "hue120":
            return _hsv_shift(rgb, dh=120.0)
        if self.variant == "pale":
            return _hsv_shift(rgb, sv=0.4, v=1.15)
        if self.variant == "noise":
            return np.clip(rgb.astype(float) + self.rng.normal(0, 12, rgb.shape), 0, 255).astype(np.uint8)
        if self.variant == "dark":
            return np.clip(rgb * 0.65, 0, 255).astype(np.uint8)
        if self.variant == "bright":
            return np.clip(rgb.astype(float) * 1.35, 0, 255).astype(np.uint8)
        if self.variant == "crop" and cam == "front":
            rgb[: int(0.3 * rgb.shape[0])] = 0
            rgb[:, int(0.8 * rgb.shape[1]):] = 0
        if self.variant in ("light", "lightstrong"):
            a = 0.45 if self.variant == "light" else 0.75
            yy, xx = np.mgrid[0:rgb.shape[0], 0:rgb.shape[1]]
            out = rgb.astype(float)
            for c, v, h, r in self.blobs:
                cc = (c + v * t) % 256
                m = np.exp(-((yy - cc[0]) ** 2 + (xx - cc[1]) ** 2) / (2 * r * r))[..., None]
                col = np.array(colorsys.hsv_to_rgb(h / 360.0, 0.6, 1.0)) * 255
                out = out * (1 - a * m) + col * a * m
            return np.clip(out, 0, 255).astype(np.uint8)
        return rgb

    def _occlude(self, o):
        from perception import K_DEFAULT, project
        p = np.asarray(o["eef_state"], float).reshape(-1)[:3]
        try:
            E = np.asarray(o["front_camera_extrinsic"], float).reshape(-1, 4)[:3]
            K = np.asarray(o.get("front_camera_intrinsic", K_DEFAULT), float).reshape(3, 3)
            u, v = project(np.array([p[0], p[1], max(p[2] - 0.03, 0.0)]), E, K)
            f = np.array(o["front_rgb"], copy=True)
            f[max(0, int(v) - 28):int(v) + 28, max(0, int(u) - 28):int(u) + 28] = 128
            o["front_rgb"] = f
        except Exception:
            pass
        w = np.array(o["wrist_rgb"], copy=True)
        h, wd = w.shape[:2]
        w[int(0.35 * h):, int(0.2 * wd):int(0.8 * wd)] = 128
        o["wrist_rgb"] = w

    def _pk(self, t, extra=None, video_pos=None):
        p = self._packet(t, extra)
        o = dict(p["obs"])
        if video_pos is not None and self.variant == "shift":
            t2 = min(t + 3, self.nv - 1)
            src = self.T[t2]
            for k in ("front_rgb", "wrist_rgb", "front_depth", "wrist_depth"):
                o[k] = src[f"obs/{k}"][()]
        if video_pos is not None and self.variant == "occlude" and 40 <= t <= 200:
            self._occlude(o)
        if self.variant == "noise":
            for k in ("front_depth", "wrist_depth"):
                dd = np.asarray(o[k], dtype=float)
                o[k] = np.clip(dd + self.rng.normal(0, 3, dd.shape), 0, 32000).astype(np.asarray(o[k]).dtype)
        if video_pos is not None and self.variant == "nowrist":
            for k in ("wrist_depth", "wrist_rgb"):
                o[k] = np.zeros_like(np.asarray(o[k]))
        if video_pos is not None and self.variant == "noproprio":
            for k in ("eef_state", "gripper_state"):
                o.pop(k, None)
        tt = video_pos if video_pos is not None else len(self.vidx) + t - self.nv
        if self.variant in APPEARANCE:
            o = self._appearance(o, tt)
        o["front_rgb"] = self._img(o["front_rgb"], tt, "front")
        o["wrist_rgb"] = self._img(o["wrist_rgb"], tt, "wrist")
        p["obs"] = o
        return p

    def reset(self, **kw):
        self.k = self.nv
        return self._pk(self.k, {"terminated": False, "truncated": False, "status": "ongoing"})

    def observe(self):
        return self._pk(self.k, {"terminated": False, "truncated": False, "status": "ongoing"})

    def frames(self, start, count):
        idx = range(start, min(len(self.vidx), start + min(count, 64)))
        return {"frames": [dict(self._pk(self.vidx[k], video_pos=k), frame_index=k) for k in idx]}

    def step(self, action):
        self.k = min(self.k + 1, len(self.T) - 1)
        end = self.k >= len(self.T) - 1
        return self._pk(self.k, {"terminated": end, "truncated": False, "status": "success" if end else "ongoing"})


def oracle_grasps(sim):
    """Execution steps where the oracle's fingers stop closed on an object below 7 cm: (step, tcp xy)."""
    out, prev, held = [], None, False
    for k, t in enumerate(range(sim.nv, len(sim.T))):
        x = sim.T[t]
        p = np.asarray(x["obs/eef_state"][()], float).reshape(-1)[:3]
        g = float(np.asarray(x["obs/gripper_state"][()]).reshape(-1)[0])
        if not held and p[2] < 0.07 and 0.003 < g < 0.034 and prev is not None and abs(g - prev) < 0.0004:
            out.append((k, p[:2]))
            held = True
        elif held and g > 0.036:
            held = False
        prev = g
    return out


def main():
    h5, ep, variant, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
    seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    out.mkdir(parents=True, exist_ok=True)
    res = {"episode": ep, "variant": variant, "seed": seed}
    try:
        sim = PerturbSim(h5, ep, variant, seed)
        n_exec = len(sim.T) - sim.nv
        import plus_run_vr
        import os
        rec = plus_run_vr.run_plus_episode(sim, out, reset_kwargs={}, client=StubClient(), video=False,
                                           max_steps=n_exec - 1, opts=json.loads(os.environ.get("STRESS_OPTS", "{}")))
        res.update(status=rec.get("status"), error=rec.get("error"), steps=rec.get("steps"),
                   fallbacks=rec.get("fallbacks"), model_calls=len(rec.get("model_calls") or []),
                   field_failure=((rec.get("ledger") or {}).get("field_failure") or {}).get("error"),
                   pick_from=(rec.get("compiled") or {}).get("pick_from"),
                   looks=[{k: c.get(k) for k in ("kind", "wall_s", "answer", "skipped")} for c in rec.get("model_calls") or []],
                   triggers=(rec.get("ledger") or {}).get("triggers"))
        tr = {}
        pt = out / "premise_trace.jsonl"
        if pt.exists():
            for line in pt.read_text().splitlines():
                d = json.loads(line)
                tr[d["step"]] = d
        checks = []
        for k, xy in oracle_grasps(sim):
            d = tr.get(k) or tr.get(k + 1) or tr.get(k - 1)
            e = None if d is None or d.get("tpos") is None else float(np.linalg.norm(np.asarray(d["tpos"]) - xy))
            checks.append(None if e is None else round(e, 3))
        res["grasp_err"] = checks
        res["ok"] = bool(checks) and all(c is not None and c < 0.03 for c in checks)
    except Exception as exc:
        res.update(status="harness exception", error=repr(exc), traceback=traceback.format_exc()[-1500:])
    (out / "stress.json").write_text(json.dumps(res, indent=1, default=str))
    print("RESULT", json.dumps({k: res.get(k) for k in ("episode", "variant", "status", "error", "ok", "grasp_err",
                                                         "pick_from", "fallbacks", "model_calls", "field_failure", "triggers", "looks")},
                               default=str))


if __name__ == "__main__":
    main()
