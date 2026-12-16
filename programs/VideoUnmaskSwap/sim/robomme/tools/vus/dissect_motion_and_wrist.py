#!/usr/bin/env python3
"""Inspect wrist camera during conditioning video + container motion timeline through execution."""
from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from tasks import plus_geo as pg

H5_PATH = Path("<DEV_ROOT>/vus/demos/h5/record_dataset_VideoUnmaskSwap.h5")
OUT_DIR = Path("<DEV_ROOT>/vus/work/ana/m1")


def check_ep(g, ep_name):
    print(f"\n==================== {ep_name} ====================")
    ts = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda x: int(x.split("_")[1]))
    n = len(ts)
    demo_flags = np.array([int(g[f"timestep_{t}/info/is_video_demo"][()]) for t in range(n)])
    n_vid = int((demo_flags == 1).sum())

    # 1. Check wrist vs front at t=20 (unmask) and t=0..45
    for t in (0, 2, 4, 10, 20, 35, 36, 37, 38, 40, 45):
        fr_f = pg.frame_from_h5(g[f"timestep_{t}"], "front", t)
        fr_w = pg.frame_from_h5(g[f"timestep_{t}"], "wrist", t)
        sc_f = pg.detect(fr_f)
        sc_w = pg.detect(fr_w)
        sc_m = pg.detect_views([fr_f, fr_w])
        if t in (0, 4, 20, 36, 38, 40):
            fc = [o.colour["name"][:3] for o in sc_f.objects]
            wc = [o.colour["name"][:3] for o in sc_w.objects]
            mc = [o.colour["name"][:3] for o in sc_m.objects]
            print(f"  t={t:2d}: front n={len(sc_f.objects):2d} {fc} | wrist n={len(sc_w.objects):2d} {wc} | merged n={len(sc_m.objects):2d} {mc}")

    # Save front + wrist at t=20 (unmask) side-by-side with plus_geo overlays
    fr_f20 = pg.frame_from_h5(g[f"timestep_20"], "front", 20)
    fr_w20 = pg.frame_from_h5(g[f"timestep_20"], "wrist", 20)
    sc_f20 = pg.detect(fr_f20)
    sc_w20 = pg.detect(fr_w20)
    im_f = pg.draw_candidates(fr_f20.rgb, sc_f20.objects, scale=2)
    im_w = pg.draw_candidates(fr_w20.rgb, sc_w20.objects, scale=2)
    comb = Image.new("RGB", (im_f.width + im_w.width, im_f.height))
    comb.paste(im_f, (0, 0))
    comb.paste(im_w, (im_f.width, 0))
    comb.save(OUT_DIR / f"{ep_name}_t20_front_wrist.jpg", quality=92)

    # Also print detailed cubes at t=20 from merged views
    sc_m20 = pg.detect_views([fr_f20, fr_w20])
    print(f"  --- t=20 merged objects (n={len(sc_m20.objects)}) ---")
    for o in sc_m20.objects:
        print(f"    id={o.id:2d} xy=({o.xy[0]:+.3f},{o.xy[1]:+.3f}) top={o.top:.3f} col={o.colour['name']:7s} rgb={o.colour['rgb']}")

    # 2. Check robot EEF and container motion from t=700 to t=900 (across video->exec boundary!)
    print("  --- Boundary & early execution motion (t=740..860) ---")
    prev_pts = None
    for t in range(740, min(880, n), 5):
        fr_f = pg.frame_from_h5(g[f"timestep_{t}"], "front", t)
        fr_w = pg.frame_from_h5(g[f"timestep_{t}"], "wrist", t)
        sc_m = pg.detect_views([fr_f, fr_w])
        pts = np.array([o.xy for o in sc_m.objects]) if sc_m.objects else np.zeros((0, 2))
        eef = g[f"timestep_{t}/obs/eef_state"][()]
        native = int(g[f"timestep_{t}/info/native_control_step"][()])
        # compute max nearest-neighbor shift from previous sampled frame
        shift = 0.0
        if prev_pts is not None and len(pts) > 0 and len(prev_pts) > 0:
            d = np.linalg.norm(pts[:, None] - prev_pts[None, :], axis=-1)
            shift = float(np.median(d.min(axis=1)))
            max_sh = float(d.min(axis=1).max())
        else:
            max_sh = 0.0
        prev_pts = pts
        print(f"    t={t:4d} (nat={native:4d} vid={demo_flags[t]}): n_m={len(sc_m.objects):2d} (f={len(pg.detect(fr_f).objects):2d},w={len(pg.detect(fr_w).objects):2d}) med_shift={shift:.4f} max_shift={max_sh:.4f} eef=({eef[0]:+.3f},{eef[1]:+.3f},{eef[2]:.3f})")

    # 3. Check container speed during conditioning video (t=40..755)
    print("  --- Video motion speed & displacement (t=40..755, step=5) ---")
    shifts = []
    min_dists = []
    prev_pts = None
    for t in range(40, n_vid, 5):
        fr_w = pg.frame_from_h5(g[f"timestep_{t}"], "wrist", t)
        fr_f = pg.frame_from_h5(g[f"timestep_{t}"], "front", t)
        sc_m = pg.detect_views([fr_f, fr_w])
        pts = np.array([o.xy for o in sc_m.objects]) if sc_m.objects else np.zeros((0, 2))
        if len(pts) >= 2:
            dm = np.linalg.norm(pts[:, None] - pts[None, :], axis=-1)
            np.fill_diagonal(dm, 999.0)
            min_dists.append((t, float(dm.min()), len(pts)))
        if prev_pts is not None and len(pts) > 0 and len(prev_pts) > 0:
            d = np.linalg.norm(pts[:, None] - prev_pts[None, :], axis=-1)
            shifts.append((t, float(np.median(d.min(axis=1))), float(d.min(axis=1).max())))
        prev_pts = pts
    if shifts:
        meds = [s[1] for s in shifts]
        maxs = [s[2] for s in shifts]
        print(f"    5-frame median shift: min={min(meds):.4f} med={np.median(meds):.4f} max={max(meds):.4f} m (speed ~ {np.median(meds)/(5/20):.3f} m/s)")
        print(f"    5-frame max shift:    med={np.median(maxs):.4f} p95={np.percentile(maxs,95):.4f} max={max(maxs):.4f} m")
        # check when motion stops or pauses
        still_ts = [s[0] for s in shifts if s[2] < 0.004]
        print(f"    still frames (max_shift<4mm): count={len(still_ts)}, sample={still_ts[:10]}..{still_ts[-5:]}")
    if min_dists:
        md = min(min_dists, key=lambda x: x[1])
        print(f"    closest pairwise dist during video: {md[1]:.4f} m at t={md[0]} (n={md[2]})")

    # 4. Check robot EEF during video (does wrist camera stay fixed during video?)
    eef_vid = np.stack([g[f"timestep_{t}/obs/eef_state"][()] for t in range(n_vid)])
    print(f"  Video EEF range: x=[{eef_vid[:,0].min():.4f},{eef_vid[:,0].max():.4f}] y=[{eef_vid[:,1].min():.4f},{eef_vid[:,1].max():.4f}] z=[{eef_vid[:,2].min():.4f},{eef_vid[:,2].max():.4f}]")
    eef_t0_exec = g[f"timestep_{n_vid}/obs/eef_state"][()]
    print(f"  Exec t={n_vid} EEF: ({eef_t0_exec[0]:.4f}, {eef_t0_exec[1]:.4f}, {eef_t0_exec[2]:.4f})")


def main():
    with h5py.File(H5_PATH, "r") as f:
        for ek in sorted(f.keys()):
            check_ep(f[ek], ek)


if __name__ == "__main__":
    main()
