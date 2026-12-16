#!/usr/bin/env python3
"""Deep trajectory, fusion, occlusion, and post-settle analysis on the 3 VideoUnmaskSwap Plus demos."""
from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from tasks import plus_geo as pg

H5_PATH = Path("<DEV_ROOT>/vus/demos/h5/record_dataset_VideoUnmaskSwap.h5")


def analyze_front_wrist_fusion(g, ep_name):
    print(f"\n==================== {ep_name} ====================")
    ts = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda x: int(x.split("_")[1]))
    n = len(ts)
    demo_flags = np.array([int(g[f"timestep_{t}/info/is_video_demo"][()]) for t in range(n)])
    n_vid = int((demo_flags == 1).sum())

    # 1. Exact unmask / cover frames (t=0..45)
    for t in range(0, 42):
        fr_f = pg.frame_from_h5(g[f"timestep_{t}"], "front", t)
        fr_w = pg.frame_from_h5(g[f"timestep_{t}"], "wrist", t)
        sc_m = pg.detect_views([fr_f, fr_w])
        if sc_m.objects:
            tops = [round(o.top, 3) for o in sc_m.objects]
            med_top = float(np.median(tops))
        else:
            med_top = 0.0
        if t in (0, 1, 2, 3, 4, 34, 35, 36, 37, 38, 39, 40, 41):
            print(f"  t={t:2d}: n_m={len(sc_m.objects):2d} med_top={med_top:.3f}")

    # 2. Check why n_m was 11..13 at t=745..790: compare front vs wrist xy offsets!
    print("  --- Front vs Wrist xy alignment check at t=756 (reset) and t=825 (settled) ---")
    for t in (20, 756, 825):
        fr_f = pg.frame_from_h5(g[f"timestep_{t}"], "front", t)
        fr_w = pg.frame_from_h5(g[f"timestep_{t}"], "wrist", t)
        sc_f = pg.detect(fr_f)
        sc_w = pg.detect(fr_w)
        # match each wrist obj to nearest front obj
        errs = []
        for ow in sc_w.objects:
            if not sc_f.objects:
                continue
            ds = [float(np.linalg.norm(np.array(ow.xy) - np.array(of.xy))) for of in sc_f.objects]
            errs.append((min(ds), ow.xy, sc_f.objects[int(np.argmin(ds))].xy, ow.area, sc_f.objects[int(np.argmin(ds))].area))
        errs.sort(key=lambda x: x[0])
        print(f"    t={t}: n_f={len(sc_f.objects)} n_w={len(sc_w.objects)} | nn dists front-wrist: {[round(e[0], 4) for e in errs]}")
        for e in errs:
            if e[0] > 0.020:
                print(f"      LARGE OFFSET {e[0]:.4f}m: wrist={e[1]} (a={e[3]:.1f}) vs front={e[2]} (a={e[4]:.1f})")

    # 3. Check if ANY container moves after t=825 (between picks!)
    # Compare settled wrist objects at t=825 with all static frames before each pick
    print("  --- Check motion after t=825 (t=825..end, every 20 steps) ---")
    fr_f0 = pg.frame_from_h5(g[f"timestep_825"], "front", 825)
    fr_w0 = pg.frame_from_h5(g[f"timestep_825"], "wrist", 825)
    sc_w0 = pg.detect(fr_w0)
    base_pts = np.array([o.xy for o in sc_w0.objects])
    print(f"    t=825 wrist objects: n={len(base_pts)}")
    # Check front RGB diff outside robot mask from t=825..n-1
    # Easier: check front objects at every subgoal boundary
    prev_sg = None
    for t in range(n_vid, n):
        sg = g[f"timestep_{t}/info/simple_subgoal"][()]
        if isinstance(sg, bytes): sg = sg.decode("utf-8", "replace")
        if sg != prev_sg:
            prev_sg = sg
            if t >= 825:
                fr_f = pg.frame_from_h5(g[f"timestep_{t}"], "front", t)
                sc_f = pg.detect(fr_f)
                # compare each front obj with nearest base_pt
                if sc_f.objects and len(base_pts):
                    ds = [float(np.linalg.norm(np.array(o.xy) - base_pts, axis=1).min()) for o in sc_f.objects]
                    print(f"    t={t:4d} ({sg[:38]:38s}): n_f={len(sc_f.objects):2d} max_nn_to_825={max(ds):.4f} med={np.median(ds):.4f}")

    # 4. Check container & cube footprint + top height stats at t=20 and t=825
    fr_w20 = pg.frame_from_h5(g["timestep_20"], "wrist", 20)
    fr_f20 = pg.frame_from_h5(g["timestep_20"], "front", 20)
    sc_m20 = pg.detect_views([fr_f20, fr_w20])
    print("  --- Geometry summary ---")
    print(f"    Cubes (t=20): n={len(sc_m20.objects)}, top=[{min(o.top for o in sc_m20.objects):.3f},{max(o.top for o in sc_m20.objects):.3f}], area=[{min(o.area for o in sc_m20.objects):.1f},{max(o.area for o in sc_m20.objects):.1f}]")
    print(f"    Bins  (t=825 wrist): n={len(sc_w0.objects)}, top=[{min(o.top for o in sc_w0.objects):.3f},{max(o.top for o in sc_w0.objects):.3f}], area=[{min(o.area for o in sc_w0.objects):.1f},{max(o.area for o in sc_w0.objects):.1f}]")

    # 5. Check tall occluder exact bounding box / 3D extent if present
    fr_f825 = pg.frame_from_h5(g["timestep_825"], "front", 825)
    sc_f825 = pg.detect(fr_f825)
    for d in sc_f825.dropped:
        if d.kind == "tall":
            print(f"    Tall occluder (front): xy=({d.xy[0]:+.3f},{d.xy[1]:+.3f}) top={d.top:.3f} LxW={d.length:.3f}x{d.width:.3f} col={d.colour['name']}")
    for d in sc_w0.dropped:
        if d.kind == "tall":
            print(f"    Tall occluder (wrist): xy=({d.xy[0]:+.3f},{d.xy[1]:+.3f}) top={d.top:.3f} LxW={d.length:.3f}x{d.width:.3f} col={d.colour['name']}")

    # 6. Check exact motion stop frame (t=810..835 frame-by-frame)
    print("  --- Exact stop frame (t=810..832) ---")
    prev_p = None
    for t in range(810, min(833, n)):
        fr_w = pg.frame_from_h5(g[f"timestep_{t}"], "wrist", t)
        sc_w = pg.detect(fr_w)
        pts = np.array([o.xy for o in sc_w.objects])
        if prev_p is not None and len(pts) == len(prev_p):
            cost = np.linalg.norm(prev_p[:, None] - pts[None, :], axis=-1)
            r, c = linear_sum_assignment(cost)
            step_d = cost[r, c]
            eef = g[f"timestep_{t}/obs/eef_state"][()]
            print(f"    t={t:4d} (exec+{t-n_vid:2d}): max_move={step_d.max()*1000:5.2f}mm med_move={np.median(step_d)*1000:5.2f}mm eef_z={eef[2]:.4f}")
        prev_p = pts


def main():
    with h5py.File(H5_PATH, "r") as f:
        for ek in sorted(f.keys()):
            analyze_front_wrist_fusion(f[ek], ek)


if __name__ == "__main__":
    main()
