#!/usr/bin/env python3
"""Verify height-sliced cube tracking (no merging with target!) and button cap localization on all 3 Plus StopCube demos."""
import sys, time
from pathlib import Path
import h5py
import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tasks import plus_geo as pg

H5_PATH = Path("<PLUS_DEMOS_DIR>/h5/record_dataset_StopCube.h5")


def fast_high_blobs(depth, extrinsic, K, plane, h_thresh, x_range=(-0.44, 0.40), y_range=(-0.45, 0.45), z_max=0.10):
    """Fast (~2ms) 3D blob detection strictly above h_thresh (below z_max to exclude arm/gripper)."""
    world = pg.backproject(np.asarray(depth).squeeze(), extrinsic, K)
    h = world[..., 2] - (plane[0] * world[..., 0] + plane[1] * world[..., 1] + plane[2])
    m = (np.all(np.isfinite(world), axis=-1) &
         (world[..., 0] > x_range[0]) & (world[..., 0] < x_range[1]) &
         (world[..., 1] > y_range[0]) & (world[..., 1] < y_range[1]) &
         (h > h_thresh) & (h < z_max))
    lbl, n = ndimage.label(m, structure=np.ones((3, 3)))
    blobs = []
    for i in range(1, n + 1):
        mi = lbl == i
        cnt = int(mi.sum())
        if cnt < 8:
            continue
        pts = world[mi]
        hi = h[mi]
        top = float(np.percentile(hi, 95))
        # Top-face centroid (within 4mm of top) removes oblique side-face shift!
        mt = hi >= top - 0.004
        xy_top = pts[mt, :2].mean(axis=0)
        xy_all = pts[:, :2].mean(axis=0)
        blobs.append({"xy": xy_all, "top_xy": xy_top, "top": top, "px": cnt})
    return blobs


with h5py.File(H5_PATH, "r") as f:
    for ep_name in sorted(f.keys()):
        g = f[ep_name]
        n = len([k for k in g.keys() if k.startswith("timestep_")])
        goal = g["setup/task_goal"][0].decode()
        diff = g["setup/difficulty"][()].decode()
        print(f"\n=== {ep_name} ({diff}, n={n}) | {goal} ===")

        fr0 = pg.frame_from_h5(g["timestep_0"], "front", 0)
        sc0 = pg.detect(fr0)
        plane = sc0.plane
        print("  plane:", np.round(plane, 5))
        print("  t=0 front objs:", [(np.round(o.xy,4).tolist(), round(o.top,3), round(o.area*1e4,1), o.colour["name"]) for o in sc0.objects])

        low_objs = [o for o in sc0.objects if o.top <= 0.022]
        target_xy = low_objs[0].xy.copy()
        target_top = float(low_objs[0].top)
        target_r = float(np.sqrt(low_objs[0].area / np.pi))

        hi_objs = [o for o in sc0.objects if o.top > 0.022]
        hi_objs.sort(key=lambda o: -o.area)
        btn_xy_full = hi_objs[0].xy.copy()

        # Check button top-face centroid in front view vs wrist view vs expert press xy!
        b_hi = fast_high_blobs(fr0.depth, fr0.extrinsic, fr0.K, plane, h_thresh=0.024)
        b_btn = min(b_hi, key=lambda b: np.linalg.norm(b["xy"] - btn_xy_full))
        eef_end = np.array(g[f"timestep_{n-1}/obs/eef_state"][()], dtype=float)
        fr0w = pg.frame_from_h5(g["timestep_0"], "wrist", 0)
        sc0w = pg.detect(fr0w)
        w_btn = min(sc0w.objects, key=lambda o: np.linalg.norm(np.asarray(o.xy, dtype=float) - btn_xy_full))
        print(f"  Button front_full={np.round(btn_xy_full,4)} front_cap={np.round(b_btn['top_xy'],4)} "
              f"wrist_full={np.round(np.asarray(w_btn.xy, dtype=float),4)} expert_press={np.round(eef_end[:2],4)}")
        print(f"    err: front_full={np.linalg.norm(btn_xy_full - eef_end[:2]):.4f}m "
              f"front_cap={np.linalg.norm(b_btn['top_xy'] - eef_end[:2]):.4f}m "
              f"wrist_full={np.linalg.norm(np.asarray(w_btn.xy, dtype=float) - eef_end[:2]):.4f}m")
        print(f"  Target: xy={np.round(target_xy,4)} top={target_top:.4f} r={target_r:.4f}m")

        # Track cube across all frames using fast_high_blobs at h_thresh = target_top + 0.005
        h_slice = target_top + 0.005
        t0 = time.time()
        cube_xy = []
        dists = []
        for t in range(n):
            ts = g[f"timestep_{t}/obs"]
            blobs = fast_high_blobs(ts["front_depth"][()], np.asarray(ts["front_camera_extrinsic"][()], dtype=float),
                                    None, plane, h_thresh=h_slice)
            # Exclude button and anything within 0.06m of button
            cands = [b for b in blobs if np.linalg.norm(b["top_xy"] - b_btn["top_xy"]) > 0.06]
            if cands:
                if cube_xy and cube_xy[-1] is not None:
                    c = min(cands, key=lambda b: np.linalg.norm(b["top_xy"] - cube_xy[-1]))
                else:
                    c = min(cands, key=lambda b: abs(b["top"] - 0.03))
                xy = c["top_xy"]
            else:
                xy = None
            cube_xy.append(xy)
            dists.append(float(np.linalg.norm(xy - target_xy)) if xy is not None else np.nan)
        dt_ms = (time.time() - t0) * 1000.0 / n

        dists = np.array(dists)
        valid_cnt = int(np.sum(~np.isnan(dists)))
        mins = []
        for t in range(1, n - 1):
            if np.isfinite(dists[t]) and dists[t] <= dists[t-1] and dists[t] <= dists[t+1] and dists[t] < 0.085:
                if not mins or t - mins[-1][0] >= 5:
                    mins.append((t, dists[t]))
        if np.isfinite(dists[-1]) and dists[-1] < 0.05 and (not mins or (n - 1) - mins[-1][0] >= 5):
            mins.append((n - 1, dists[-1]))
        print(f"  High-slice cube tracked: {valid_cnt}/{n} frames ({dt_ms:.2f} ms/frame). ALL local minima < 0.085m:")
        for t, d in mins:
            xy = cube_xy[t]
            tag = "<-- REAL VISIT" if d < 0.035 else "    (near-miss!)"
            print(f"    t={t:3d}: d={d:.4f}m  xy=({xy[0]:+.4f},{xy[1]:+.4f})  {tag}")
