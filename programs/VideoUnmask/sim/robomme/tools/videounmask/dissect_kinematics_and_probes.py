#!/usr/bin/env python3
"""Detailed kinematics, clearances, and container-anchored 3D cylinder probing on all 3 VideoUnmask Plus demos."""
from __future__ import annotations

import sys
from pathlib import Path
import h5py
import numpy as np

CODE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_DIR))
from tasks import plus_geo as pg  # noqa: E402

H5_PATH = Path("<DEV_ROOT>/vu/demos/h5/record_dataset_VideoUnmask.h5")


def fuse_containers_clean(fr_f: pg.Frame, fr_w: pg.Frame):
    """Fuse front and wrist detections at exec0, preferring clean overhead wrist detections and avoiding clipped dupes."""
    sc_w = pg.detect(fr_w)
    sc_f = pg.detect(fr_f)
    w_bins = [o for o in sc_w.objects if 0.050 <= o.top <= 0.115 and o.area >= 12e-4]
    f_bins = [o for o in sc_f.objects if 0.050 <= o.top <= 0.115 and o.area >= 12e-4]
    merged = list(w_bins)
    for fo in f_bins:
        if all(np.hypot(fo.xy[0] - mo.xy[0], fo.xy[1] - mo.xy[1]) > 0.048 for mo in merged):
            merged.append(fo)
    tall = []
    for o in list(sc_w.dropped) + list(sc_f.dropped):
        if o.kind == "tall" and all(np.hypot(o.xy[0] - to.xy[0], o.xy[1] - to.xy[1]) > 0.04 for to in tall):
            tall.append(o)
    return merged, tall, sc_w, sc_f


def rgb_to_color_name(rgb_pixels: np.ndarray, white_scale: np.ndarray | None = None):
    if len(rgb_pixels) == 0:
        return "none", [0, 0, 0], (0.0, 0.0, 0.0)
    px = rgb_pixels.astype(np.float64)
    if white_scale is not None:
        px = np.clip(px * white_scale[None, :], 0, 255)
    lum = px.mean(axis=1)
    keep = lum >= np.percentile(lum, 50)
    px_hi = px[keep] if keep.any() else px
    med = np.median(px_hi, axis=0)
    r, g, b = med / 255.0
    mx, mn = max(r, g, b), min(r, g, b)
    df = mx - mn
    s = 0.0 if mx < 1e-6 else df / mx
    v = mx
    if df < 1e-6:
        h = 0.0
    elif mx == r:
        h = (60 * ((g - b) / df) + 360) % 360
    elif mx == g:
        h = (60 * ((b - r) / df) + 120) % 360
    else:
        h = (60 * ((r - g) / df) + 240) % 360

    if s < 0.25 or df < 0.12:
        if v < 0.30:
            name = "black"
        elif v > 0.72:
            name = "white"
        else:
            name = "grey"
    else:
        if h < 18 or h >= 340:
            name = "red"
        elif h < 42:
            name = "orange"
        elif h < 75:
            name = "yellow"
        elif h < 165:
            name = "green"
        elif h < 200:
            name = "cyan"
        elif h < 260:
            name = "blue"
        elif h < 315:
            name = "purple"
        else:
            name = "pink"
    return name, [int(round(x)) for x in med], (round(h, 1), round(s, 2), round(v, 2))


with h5py.File(H5_PATH, "r") as f:
    for ep_key in sorted(f.keys()):
        g = f[ep_key]
        n = len([k for k in g.keys() if k.startswith("timestep_")])
        demo_ts = [t for t in range(n) if bool(g[f"timestep_{t}/info/is_video_demo"][()])]
        exec_t0 = demo_ts[-1] + 1
        goal = g["setup/task_goal"][0].decode() if hasattr(g["setup/task_goal"][0], "decode") else str(g["setup/task_goal"][0])
        print(f"\n==================== {ep_key} ====================")
        print("GOAL:", goal)

        fr_f0 = pg.frame_from_h5(g[f"timestep_{exec_t0}"], "front", exec_t0)
        fr_w0 = pg.frame_from_h5(g[f"timestep_{exec_t0}"], "wrist", exec_t0)
        bins, tall, sc_w0, sc_f0 = fuse_containers_clean(fr_f0, fr_w0)
        print(f"Clean containers at exec0: {len(bins)} (wrist={len(sc_w0.objects)}, front={len(sc_f0.objects)}), tall occluders={len(tall)}")
        for to in tall:
            print(f"  TALL: xy=({to.xy[0]:+.3f},{to.xy[1]:+.3f}) h={to.top:.3f} L={to.length:.3f} W={to.width:.3f}")

        xy = np.array([b.xy for b in bins])
        if len(xy) >= 2:
            dmat = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=-1)
            np.fill_diagonal(dmat, 99.0)
            min_d = dmat.min(axis=1)
            print(f"Container center-to-center min dist: global_min={min_d.min():.3f}m, median_nn={np.median(min_d):.3f}m, max_nn={min_d.max():.3f}m")
            print(f"Container dimensions: top=[{min(b.top for b in bins):.3f}, {max(b.top for b in bins):.3f}], "
                  f"L=[{min(b.length for b in bins):.3f}, {max(b.length for b in bins):.3f}], "
                  f"W=[{min(b.width for b in bins):.3f}, {max(b.width for b in bins):.3f}], "
                  f"area=[{min(b.area for b in bins)*1e4:.1f}, {max(b.area for b in bins)*1e4:.1f}] cm2")
            if tall:
                txy = np.array([t.xy for t in tall])
                td = np.linalg.norm(xy[:, None, :] - txy[None, :, :], axis=-1).min(axis=1)
                print(f"Container to tall-pillar min dist: {td.min():.3f}m")

        # Probe each container across conditioning video (every 4 frames) using BOTH front & wrist raw depth+RGB
        probe_ts = list(range(0, len(demo_ts), 4))
        cube_evidence = {i: [] for i in range(len(bins))}
        for t in probe_ts:
            for cam in ("wrist", "front"):
                fr = pg.frame_from_h5(g[f"timestep_{t}"], cam, t)
                h, w = fr.depth.shape[:2]
                d = fr.depth.astype(np.float64)
                if d.ndim == 3:
                    d = d[..., 0]
                if d.max() > 20.0:
                    d = d * 0.001
                K = np.array([[128.0, 0.0, 128.0], [0.0, 128.0, 128.0], [0.0, 0.0, 1.0]])
                v, u = np.mgrid[0:h, 0:w]
                valid = (d > 0.05) & (d < 3.0)
                xc = (u - K[0, 2]) * d / K[0, 0]
                yc = (v - K[1, 2]) * d / K[1, 1]
                R = fr.extrinsic[:3, :3]
                tv = fr.extrinsic[:3, 3]
                pts_w = np.einsum("ij,hwj->hwi", R.T, np.stack([xc, yc, d], axis=-1) - tv)
                for i, b in enumerate(bins):
                    dx = pts_w[..., 0] - b.xy[0]
                    dy = pts_w[..., 1] - b.xy[1]
                    in_cyl = valid & ((dx * dx + dy * dy) <= 0.022 ** 2)
                    if not np.any(in_cyl):
                        continue
                    zs = pts_w[..., 2][in_cyl]
                    n_bin = int(np.sum((zs >= 0.055) & (zs <= 0.105)))
                    if n_bin >= 5:
                        continue  # covered
                    cube_mask = in_cyl & (pts_w[..., 2] >= 0.022) & (pts_w[..., 2] <= 0.044)
                    n_cube = int(np.sum(cube_mask))
                    if n_cube >= 6:
                        rgbs = fr.rgb[cube_mask]
                        cname, med, hsv = rgb_to_color_name(rgbs)
                        cube_evidence[i].append((t, cam, n_cube, cname, med, hsv))

        print("  Container-anchored 3D cylinder probe results:")
        for i, b in enumerate(bins):
            ev = cube_evidence[i]
            if not ev:
                print(f"    bin#{i:2d} xy=({b.xy[0]:+.3f},{b.xy[1]:+.3f}): EMPTY (0 reveal hits)")
            else:
                ts_hit = sorted(set(x[0] for x in ev))
                cams_hit = sorted(set(x[1] for x in ev))
                counts = {}
                for _, _, nc, cn, _, _ in ev:
                    counts[cn] = counts.get(cn, 0) + nc
                best_col = max(counts, key=counts.get)
                best_hit = max([x for x in ev if x[3] == best_col], key=lambda x: x[2])
                print(f"    bin#{i:2d} xy=({b.xy[0]:+.3f},{b.xy[1]:+.3f}): {best_col:7s} "
                      f"t=[{ts_hit[0]:3d}..{ts_hit[-1]:3d}] ({len(ts_hit):2d} frames) cams={cams_hit} "
                      f"max_px={best_hit[2]:3d} rgb={best_hit[4]} hsv={best_hit[5]} votes={counts}")

        eefs = np.array([np.asarray(g[f"timestep_{t}/obs/eef_state"][()], dtype=float) for t in range(exec_t0, n)])
        fingers = np.array([float(np.mean(g[f"timestep_{t}/obs/gripper_state"][()])) for t in range(exec_t0, n)])
        cmd_g = np.array([float(g[f"timestep_{t}/action/joint_action"][()][-1]) for t in range(exec_t0, n)])
        sgs = [g[f"timestep_{t}/info/simple_subgoal"][()].decode() for t in range(exec_t0, n)]
        print("  Expert execution subgoal breakdown:")
        prev = None
        start = 0
        for idx, sg in enumerate(sgs + ["<END>"]):
            if sg != prev:
                if prev is not None:
                    seg_eef = eefs[start:idx]
                    seg_f = fingers[start:idx]
                    print(f"    steps[{start:3d}..{idx-1:3d}] (len={idx-start:3d}) z=[{seg_eef[:,2].min():.3f},{seg_eef[:,2].max():.3f}] "
                          f"end_eef={np.round(seg_eef[-1,:3],3).tolist()} end_f={seg_f[-1]:.4f} | {prev}")
                prev = sg
                start = idx
