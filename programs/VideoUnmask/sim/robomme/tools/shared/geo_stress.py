#!/usr/bin/env python3
"""Appearance stress suite for tasks/plus_geo.py on Plus demo frames (no simulator, no ground truth).

For sampled frames of every task demo (front and wrist; first execution frame, middle and last), the baseline
detection is compared with detections after appearance changes:
  grey_all      desaturate the whole image
  obj_grey      recolour every detected object grey (150) and the table grey (140): grey on grey
  obj_white     recolour objects white (235)
  dim / bright  brightness x0.35 / x1.7 (clipped); low_contrast: contrast x0.4
  tint_warm / tint_blue   coloured light (per-channel gains)
  spot          two spot lights: radial brightness gradients x0.3..x1.8
  depth_noise   Gaussian depth noise sigma 2 mm (sensor noise; the only change that touches depth)
  add3 / add6   3 / 6 extra boxes (2.5-5 cm, random colours including grey/white/black) ray-cast into depth and
                RGB at free table spots seen by the camera; expected count = baseline + boxes that were visible
Reports per transform: frames whose object count equals the expected count, mean |count error|, colour-name
agreement for matched objects (appearance changes only; the name should follow the recolouring), suspect false
positives (objects touching the robot mask above 8 cm; objects taller than 0.12 m kept) and exceptions.

Usage: geo_stress.py --out DIR [--per-ep 3] [--glob '<dev dir>/demos/h5/*.h5']
(default glob: $COMPASS_DEMO_GLOB, else the demos of this checkout's own dev dir)
"""
import argparse, glob, json, os, sys, time, traceback
from pathlib import Path
import numpy as np
import h5py
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tasks import plus_geo as pg
from scipy import ndimage

RNG = np.random.default_rng(7)


def hsv_desat(rgb):
    g = rgb.astype(float).mean(-1, keepdims=True)
    return np.repeat(g, 3, -1).clip(0, 255).astype(np.uint8)


def spot(rgb):
    H, W = rgb.shape[:2]
    v, u = np.mgrid[0:H, 0:W]
    gain = np.full((H, W), 0.3)
    for _ in range(2):
        cu, cv, r = RNG.uniform(40, W - 40), RNG.uniform(40, H - 40), RNG.uniform(30, 80)
        gain += 1.5 * np.exp(-((u - cu) ** 2 + (v - cv) ** 2) / (2 * r * r))
    return (rgb.astype(float) * gain[..., None]).clip(0, 255).astype(np.uint8)


def recolour(fr, sc, obj_val, table_val=None):
    rgb = fr.rgb.copy()
    lab = sc.labels if sc.labels is not None else np.zeros(rgb.shape[:2], int)
    m = ndimage.binary_dilation(lab > 0, iterations=1)
    shade = rgb.astype(float).mean(-1) / max(1.0, rgb.astype(float).mean(-1)[m].mean() if m.any() else 1.0)
    if table_val is not None:
        rob = sc.robot if sc.robot is not None else np.zeros_like(m)
        t = ~m & ~rob
        rgb[t] = np.clip(table_val * shade[t, None], 0, 255).astype(np.uint8)
    rgb[m] = np.clip(obj_val * shade[m, None], 0, 255).astype(np.uint8)
    return rgb


def add_boxes(fr, sc, n):
    """Ray-cast n boxes into depth and RGB at free table spots. Returns (frame, boxes visible)."""
    K = pg.K_DEFAULT if fr.K is None else np.asarray(fr.K, float)
    E = np.asarray(fr.extrinsic, float)
    R, t = E[:, :3], E[:, 3]
    C = -R.T @ t
    H, W = np.asarray(fr.depth).squeeze().shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    d = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones((H, W))], -1) @ R   # world ray, cam-z = 1
    depth = np.asarray(fr.depth).squeeze().astype(float) / 1000.0
    depth[depth <= 0] = np.inf
    world = pg.backproject(fr.depth, E, fr.K)
    table = np.isfinite(world[..., 2]) & (np.abs(world[..., 2]) < 0.004) & ~(sc.robot if sc.robot is not None else False)
    tab_xy = world[table][:, :2]
    tab_xy = tab_xy[(tab_xy[:, 0] > -0.35) & (tab_xy[:, 0] < 0.3) & (np.abs(tab_xy[:, 1]) < 0.35)]
    occupied = [np.asarray(o.xy) for o in sc.objects + sc.dropped]
    rgb = fr.rgb.copy()
    cols = [(150, 150, 150), (235, 235, 235), (30, 30, 30), (200, 40, 40), (40, 160, 60), (50, 70, 200), (220, 200, 40)]
    placed, vis = [], 0
    tries = 0
    while len(placed) < n and len(tab_xy) and tries < 200:
        tries += 1
        xy = tab_xy[RNG.integers(len(tab_xy))]
        hs = RNG.uniform(0.0125, 0.025)
        if any(np.linalg.norm(xy - o) < 0.08 for o in occupied + placed):
            continue
        h = RNG.uniform(0.025, 0.05)
        lo, hi = np.array([xy[0] - hs, xy[1] - hs, 0.0]), np.array([xy[0] + hs, xy[1] + hs, h])
        with np.errstate(divide="ignore", invalid="ignore"):
            t1, t2 = (lo - C) / d, (hi - C) / d
        tn = np.nanmax(np.minimum(t1, t2), axis=-1)
        tf = np.nanmin(np.maximum(t1, t2), axis=-1)
        m = (tn <= tf) & (tn > 0) & (tn < depth)
        if m.sum() < 12:
            continue
        depth = np.where(m, tn, depth)
        c = np.array(cols[RNG.integers(len(cols))], float)
        # simple shading: top face brighter than the sides
        P = C + tn[..., None] * d
        top = np.abs(P[..., 2] - h) < 0.002
        rgb[m] = np.clip(c * np.where(top[m], 1.0, 0.7)[:, None], 0, 255).astype(np.uint8)
        placed.append(xy)
        vis += 1
    dm = np.where(np.isfinite(depth), depth * 1000, 0).astype(np.int16)[..., None]
    return pg.Frame(rgb, dm, fr.extrinsic, fr.K, fr.q, fr.eef, fr.finger, fr.cam, fr.step), vis


TRANSFORMS = ["grey_all", "obj_grey", "obj_white", "dim", "bright", "low_contrast", "tint_warm", "tint_blue", "spot",
              "depth_noise", "add3", "add6"]


def apply(name, fr, sc):
    f = lambda rgb: pg.Frame(rgb, fr.depth, fr.extrinsic, fr.K, fr.q, fr.eef, fr.finger, fr.cam, fr.step)
    x = fr.rgb.astype(float)
    if name == "grey_all":
        return f(hsv_desat(fr.rgb)), 0
    if name == "obj_grey":
        return f(recolour(fr, sc, np.array([150, 150, 150.]), np.array([140, 140, 140.]))), 0
    if name == "obj_white":
        return f(recolour(fr, sc, np.array([235, 235, 235.]))), 0
    if name == "dim":
        return f((x * 0.35).clip(0, 255).astype(np.uint8)), 0
    if name == "bright":
        return f((x * 1.7).clip(0, 255).astype(np.uint8)), 0
    if name == "low_contrast":
        return f(((x - x.mean()) * 0.4 + x.mean()).clip(0, 255).astype(np.uint8)), 0
    if name == "tint_warm":
        return f((x * np.array([1.35, 0.85, 0.6])).clip(0, 255).astype(np.uint8)), 0
    if name == "tint_blue":
        return f((x * np.array([0.6, 0.8, 1.4])).clip(0, 255).astype(np.uint8)), 0
    if name == "spot":
        return f(spot(fr.rgb)), 0
    if name == "depth_noise":
        dn = np.asarray(fr.depth).astype(float) + RNG.normal(0, 2.0, np.asarray(fr.depth).shape)
        return pg.Frame(fr.rgb, np.where(np.asarray(fr.depth) > 0, dn, 0).astype(np.int16), fr.extrinsic, fr.K, fr.q,
                        fr.eef, fr.finger, fr.cam, fr.step), 0
    if name.startswith("add"):
        return add_boxes(fr, sc, int(name[3:]))
    raise ValueError(name)


def suspects(sc):
    n_rob = 0
    if sc.robot is not None and sc.labels is not None:
        rd = ndimage.binary_dilation(sc.robot, iterations=3)
        for o in sc.objects:
            if o.top > 0.08 and (rd & (sc.labels == o.id)).any():
                n_rob += 1
    n_tall = sum(1 for o in sc.objects if o.top > 0.12)
    return n_rob, n_tall


def match_colours(a, b):
    """Fraction of objects of `a` whose nearest object in `b` (within 2 cm) has the same colour name."""
    if not a.objects:
        return None
    ok = tot = 0
    for o in a.objects:
        d = [(np.linalg.norm(np.asarray(o.xy) - np.asarray(p.xy)), p) for p in b.objects]
        if not d:
            continue
        dist, p = min(d, key=lambda z: z[0])
        if dist < 0.02:
            tot += 1
            ok += o.colour["name"] == p.colour["name"]
    return ok / tot if tot else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--glob", default=os.environ.get("COMPASS_DEMO_GLOB", str(Path(__file__).resolve().parents[5] / "demos" / "h5" / "*.h5")))
    ap.add_argument("--tasks", default="")
    ap.add_argument("--kw", default="{}", help="JSON keyword arguments for plus_geo.detect")
    a = ap.parse_args()
    kw = json.loads(a.kw)
    os.makedirs(a.out, exist_ok=True)
    want = set(filter(None, a.tasks.split(",")))
    stats = {k: {"frames": 0, "count_ok": 0, "abs_err": 0.0, "colour_same": [], "rob_fp": 0, "tall_fp": 0,
                 "exc": 0, "added": 0} for k in TRANSFORMS}
    base_fp = {"rob_fp": 0, "tall_fp": 0, "frames": 0}
    rows = []
    for path in sorted(glob.glob(a.glob)):
        task = os.path.basename(path)[len("record_dataset_"):-3]
        if want and task not in want:
            continue
        f = h5py.File(path, "r")
        for ep in sorted(f.keys()):
            e = f[ep]
            n = len([k for k in e.keys() if k.startswith("timestep")])
            nv = sum(bool(e[f"timestep_{t}/info/is_video_demo"][()]) for t in range(n))
            for t in sorted({nv, nv + (n - nv) // 2, n - 1}):
                for cam in ("front", "wrist"):
                    fr = pg.frame_from_h5(e[f"timestep_{t}"], cam, t)
                    base = pg.detect(fr, **kw)
                    r1, r2 = suspects(base)
                    base_fp["rob_fp"] += r1
                    base_fp["tall_fp"] += r2
                    base_fp["frames"] += 1
                    for name in TRANSFORMS:
                        s = stats[name]
                        try:
                            fr2, added = apply(name, fr, base)
                            sc = pg.detect(fr2, **kw)
                            exp = len(base.objects) + added
                            s["frames"] += 1
                            s["added"] += added
                            s["count_ok"] += int(len(sc.objects) == exp)
                            s["abs_err"] += abs(len(sc.objects) - exp)
                            if name in ("dim", "bright", "low_contrast", "spot", "depth_noise"):
                                cs = match_colours(base, sc)
                                if cs is not None:
                                    s["colour_same"].append(cs)
                            q1, q2 = suspects(sc)
                            s["rob_fp"] += q1
                            s["tall_fp"] += q2
                            rows.append(dict(task=task, ep=ep, t=t, cam=cam, tr=name, base=len(base.objects),
                                             added=added, n=len(sc.objects)))
                        except Exception:
                            s["exc"] += 1
                            traceback.print_exc()
        print(task, "done", flush=True)
    out = {}
    for k, s in stats.items():
        nfr = max(1, s["frames"])
        out[k] = {"frames": s["frames"], "count_equal": round(s["count_ok"] / nfr, 3),
                  "mean_abs_err": round(s["abs_err"] / nfr, 3), "boxes_added": s["added"],
                  "colour_name_kept": round(float(np.mean(s["colour_same"])), 3) if s["colour_same"] else None,
                  "robot_fp": s["rob_fp"], "tall_kept": s["tall_fp"], "exceptions": s["exc"]}
    out["_baseline"] = base_fp
    json.dump({"summary": out, "kw": kw, "rows": rows}, open(f"{a.out}/geo_stress.json", "w"), indent=0)
    for k, v in out.items():
        print(k, v)


if __name__ == "__main__":
    main()
