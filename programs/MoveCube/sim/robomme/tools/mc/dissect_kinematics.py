#!/usr/bin/env python3
"""Deep phase-by-phase kinematic & geometric dissection of all 5 MoveCube Plus demos."""
from __future__ import annotations

import h5py
import numpy as np

H5_PATH = "<DEV_ROOT>/mc/demos/h5/record_dataset_MoveCube.h5"


def decode_str(v):
    if isinstance(v, bytes):
        return v.decode("utf-8", errors="replace")
    if isinstance(v, np.ndarray) and v.ndim == 0:
        return decode_str(v.item())
    return str(v)


def unproject_mask(depth_mm, K, ext, mask):
    ys, xs = np.where(mask & (depth_mm > 50) & (depth_mm < 3000))
    if len(xs) == 0:
        return np.zeros((0, 3))
    z = depth_mm[ys, xs].astype(float) / 1000.0
    x_c = (xs - K[0, 2]) * z / K[0, 0]
    y_c = (ys - K[1, 2]) * z / K[1, 1]
    pts_c = np.stack([x_c, y_c, z], axis=1)
    R = ext[:3, :3]
    t = ext[:3, 3]
    # p_c = R p_w + t  =>  p_w = R^T (p_c - t)
    pts_w = (pts_c - t[None, :]) @ R
    return pts_w


def detect_color_objects(rgb, depth_mm, K, ext):
    r = rgb[..., 0].astype(float)
    g = rgb[..., 1].astype(float)
    b = rgb[..., 2].astype(float)
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    sat = (mx - mn) / (mx + 1e-6)

    masks = {
        "red_cube": (r > 130) & (g < 70) & (b < 70),
        "purple_target": (r > 110) & (b > 130) & (g < r - 20) & (g < b - 20),
        "blue_ramp": (b > 110) & (b > r + 25) & (g > 75) & (g < b + 15) & (r < 140),
        "yellow_ball": (r > 140) & (g > 115) & (b < 90) & ((r - g) < 55) & (sat > 0.35),
        "teal_handle": (g > 85) & (b > 80) & (r < 90) & ((g - r) > 20) & ((b - r) > 15),
    }
    out = {}
    for name, m in masks.items():
        pts = unproject_mask(depth_mm, K, ext, m)
        if len(pts) >= 5:
            # filter z > -0.02 and table region
            pts = pts[(pts[:, 2] > -0.03) & (pts[:, 2] < 0.35) & (np.abs(pts[:, 0]) < 0.65) & (np.abs(pts[:, 1]) < 0.65)]
        if len(pts) >= 5:
            out[name] = {
                "n": int(len(pts)),
                "mean": np.round(pts.mean(axis=0), 4).tolist(),
                "min": np.round(pts.min(axis=0), 4).tolist(),
                "max": np.round(pts.max(axis=0), 4).tolist(),
                "z_p95": round(float(np.percentile(pts[:, 2], 95)), 4),
            }
        else:
            out[name] = None
    return out


with h5py.File(H5_PATH, "r") as f:
    for epk in sorted(f.keys()):
        g = f[epk]
        variant = decode_str(g["setup/variant"][()])
        K_f = np.asarray(g["setup/front_camera_intrinsic"][()], dtype=float)
        K_w = np.asarray(g["setup/wrist_camera_intrinsic"][()], dtype=float)
        ts = sorted(int(k.split("_")[1]) for k in g.keys() if k.startswith("timestep_"))
        demo_ts = [i for i in ts if bool(g[f"timestep_{i}/info/is_video_demo"][()])]
        exec_ts = [i for i in ts if not bool(g[f"timestep_{i}/info/is_video_demo"][()])]

        print(f"\n==================== {epk} ({variant}) ====================")
        for ph, idxs in [("DEMO", demo_ts), ("EXEC", exec_ts)]:
            t0 = g[f"timestep_{idxs[0]}/obs"]
            objs_f = detect_color_objects(t0["front_rgb"][()], t0["front_depth"][()][..., 0], K_f, t0["front_camera_extrinsic"][()])
            objs_w = detect_color_objects(t0["wrist_rgb"][()], t0["wrist_depth"][()][..., 0], K_w, t0["wrist_camera_extrinsic"][()])
            print(f"  [{ph} t=0] Front detections:")
            for k, v in objs_f.items():
                if v:
                    print(f"    front {k:14s}: n={v['n']:5d} mean={v['mean']} min={v['min']} max={v['max']}")
            print(f"  [{ph} t=0] Wrist detections:")
            for k, v in objs_w.items():
                if v:
                    print(f"    wrist {k:14s}: n={v['n']:5d} mean={v['mean']} min={v['min']} max={v['max']}")

            # Trajectory summary every ~25 steps + key events
            eefs = np.array([g[f"timestep_{i}/obs/eef_state"][()] for i in idxs], dtype=float)
            fings = np.array([float(np.mean(g[f"timestep_{i}/obs/gripper_state"][()])) for i in idxs])
            ja = np.array([g[f"timestep_{i}/action/joint_action"][()] for i in idxs], dtype=float)
            qs = np.array([g[f"timestep_{i}/obs/joint_state"][()] for i in idxs], dtype=float)
            spd = np.concatenate([[0.0], np.linalg.norm(np.diff(eefs[:, :3], axis=0), axis=1) * 20.0])
            print(f"  [{ph} TRAJ] sampled keypoints (rel_t, x, y, z, roll, pitch, yaw, f, spd, |dq_cmd|):")
            step_stride = max(1, len(idxs) // 22)
            key_rel = set(range(0, len(idxs), step_stride))
            key_rel.add(len(idxs) - 1)
            # add high-speed frames and gripper flips
            for r in range(1, len(idxs)):
                if (ja[r, -1] > 0) != (ja[r - 1, -1] > 0):
                    for d in (-2, 0, 2, 10):
                        if 0 <= r + d < len(idxs):
                            key_rel.add(r + d)
                if spd[r] > 0.30:
                    key_rel.add(r)
            for r in sorted(key_rel):
                dqm = float(np.max(np.abs(ja[r, :7] - qs[r, :7])))
                e = eefs[r]
                print(f"    t={r:4d}: p=({e[0]:+.3f},{e[1]:+.3f},{e[2]:+.3f}) rpy=({e[3]:+.2f},{e[4]:+.2f},{e[5]:+.2f}) f={fings[r]:.3f} g={ja[r,-1]:+.0f} v={spd[r]:.2f} dq={dqm:.3f}")
