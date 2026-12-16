#!/usr/bin/env python3
"""Check EXEC delta-red highlights, white trail dots, and wrist visibility during drawing on ep0, ep1, ep2."""
import json, re
from pathlib import Path
import h5py
import numpy as np
from scipy import ndimage

H5_PATH = Path("<DEV_ROOT>/pl/demos/h5/record_dataset_PatternLock.h5")

def unproject(depth_mm, K, ext34):
    H, W = depth_mm.shape
    z = depth_mm.astype(np.float64) * 0.001
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    xc = (u - K[0, 2]) * z / K[0, 0]
    yc = (v - K[1, 2]) * z / K[1, 1]
    Pc = np.stack([xc, yc, z], axis=-1)
    Rm = ext34[:, :3]
    t = ext34[:, 3]
    Pw = np.einsum("ij,hwj->hwi", Rm.T, Pc - t)
    return Pw, z > 0.01

def read_str(v):
    if isinstance(v, bytes): return v.decode("utf-8", errors="replace")
    if isinstance(v, np.ndarray): return read_str(v.reshape(-1)[0])
    return str(v)

def get_grid_masks(obs0, K_f):
    ext0 = np.asarray(obs0["front_camera_extrinsic"][()], dtype=float)
    Pw0, v0 = unproject(np.asarray(obs0["front_depth"][()], dtype=np.float64).squeeze(), K_f, ext0)
    roi = v0 & (Pw0[..., 0] > -0.45) & (Pw0[..., 0] < 0.30) & (Pw0[..., 1] > -0.45) & (Pw0[..., 1] < 0.45)
    tz = float(np.median(Pw0[..., 2][roi & (Pw0[..., 2] > -0.02) & (Pw0[..., 2] < 0.008)]))
    lbl, n = ndimage.label(roi & ((Pw0[..., 2] - tz) > 0.004) & ((Pw0[..., 2] - tz) < 0.035))
    pts, masks = [], []
    for i in range(1, n + 1):
        vs, us = np.where(lbl == i)
        if len(vs) < 8 or len(vs) > 600: continue
        p = Pw0[vs, us]
        top = p[p[:, 2] >= np.percentile(p[:, 2], 40)]
        pts.append([float(np.median(top[:, 0])), float(np.median(top[:, 1]))])
        masks.append((vs, us))
    pts = np.array(pts)
    D = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    np.fill_diagonal(D, 1e9)
    nn = np.median(D.min(axis=1))
    vecs = np.array([pts[j] - pts[i] for i in range(len(pts)) for j in range(len(pts)) if 0.85*nn <= D[i, j] <= 1.15*nn])
    th = float(np.median(((np.arctan2(vecs[:, 1], vecs[:, 0]) + np.pi/4) % (np.pi/2)) - np.pi/4))
    er, ec = np.array([np.cos(th), np.sin(th)]), np.array([-np.sin(th), np.cos(th)])
    c = pts.mean(0)
    rr = (np.round(((pts - c) @ er) / nn)).astype(int); rr = rr - rr.min() + 1
    cc = (np.round(((pts - c) @ ec) / nn)).astype(int); cc = cc - cc.min() + 1
    return {(int(rr[i]), int(cc[i])): masks[i] for i in range(len(pts))}

with h5py.File(H5_PATH, "r") as f:
    for ep_name in sorted(f.keys()):
        ep = f[ep_name]
        meta = json.loads(read_str(ep["setup"]["episode_metadata"][()]))
        K_f = np.asarray(ep["setup"]["front_camera_intrinsic"][()], dtype=float)
        t_keys = sorted([k for k in ep.keys() if k.startswith("timestep_")], key=lambda s: int(s.split("_")[1]))
        is_demo = np.array([bool(ep[tk]["info"]["is_video_demo"][()]) for tk in t_keys])
        exec_idx = np.where(~is_demo)[0]
        obs0 = ep[t_keys[exec_idx[0]]]["obs"]
        rgb0 = np.asarray(obs0["front_rgb"][()], dtype=np.float32)
        red0 = rgb0[..., 0] - np.maximum(rgb0[..., 1], rgb0[..., 2])
        node_masks = get_grid_masks(obs0, K_f)

        active = set()
        events = []
        for k, idx in enumerate(exec_idx):
            rgb = np.asarray(ep[t_keys[idx]]["obs"]["front_rgb"][()], dtype=np.float32)
            red = rgb[..., 0] - np.maximum(rgb[..., 1], rgb[..., 2])
            dred = red - red0
            for rc, (vs, us) in node_masks.items():
                n_red = int(((dred[vs, us] > 80) & (red[vs, us] > 100)).sum())
                if n_red >= 8:
                    if rc not in active:
                        sg = read_str(ep[t_keys[idx]]["info"]["simple_subgoal"][()])
                        events.append((k, int(idx), rc, n_red, sg))
                        active.add(rc)
                elif n_red <= 2 and rc in active:
                    active.discard(rc)
        print(f"\n=== {ep_name} ({meta['difficulty']}) EXEC delta-red highlights ===")
        for k, idx, rc, nr, sg in events:
            print(f"  exec_k={k:3d} (t={idx:4d}) node={rc} red_px={nr:2d} | sg={sg}")

        # Also check subgoal transitions in EXEC
        prev = None
        sgs = []
        for k, idx in enumerate(exec_idx):
            sg = read_str(ep[t_keys[idx]]["info"]["simple_subgoal"][()])
            if sg != prev:
                sgs.append((k, sg))
                prev = sg
        print(f"  EXEC subgoal count: {len(sgs)}, delta-red events: {len(events)}")
