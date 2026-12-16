#!/usr/bin/env python3
"""Test 3D stick fitting in panda_hand frame from front_depth + wrist_depth,
and check delta-redness highlights + white trail onset across all 3 PatternLock demos."""
import json, re, sys
from pathlib import Path
import h5py
import numpy as np
from scipy.spatial.transform import Rotation as R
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

def project(Pw, K, ext34):
    Pc = Pw @ ext34[:, :3].T + ext34[:, 3]
    u = K[0, 0] * Pc[..., 0] / Pc[..., 2] + K[0, 2]
    v = K[1, 1] * Pc[..., 1] / Pc[..., 2] + K[1, 2]
    return u, v

def read_str(v):
    if isinstance(v, bytes): return v.decode("utf-8", errors="replace")
    if isinstance(v, np.ndarray): return read_str(v.reshape(-1)[0])
    return str(v)

def hand_frame_from_eef(eef_pos, quat_wxyz):
    """Return panda_hand origin (in world) and R_world_from_hand.
    Note: in panda_stick.urdf, panda_hand_tcp is at [0, 0, +0.15] in panda_hand frame!"""
    Rm = R.from_quat([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]]).as_matrix()
    p_hand = eef_pos - Rm @ np.array([0.0, 0.0, 0.15])
    return p_hand, Rm

def fit_stick_from_frame(obs, K_f, K_w):
    """Segment stick points in panda_hand frame (origin at panda_hand, palm ends at z_h ~ 0.058m)."""
    eef = np.asarray(obs["eef_state"][()], dtype=float)[:3]
    q = np.asarray(obs["eef_state_raw"]["quat"][()], dtype=float)
    p_hand, Rm = hand_frame_from_eef(eef, q)

    pts_h_all = []
    # Front depth
    fdep = np.asarray(obs["front_depth"][()], dtype=np.float64).squeeze()
    fext = np.asarray(obs["front_camera_extrinsic"][()], dtype=float)
    Pw_f, fv = unproject(fdep, K_f, fext)
    # Exclude table & discs (z > 0.035) and far points (> 0.25m from p_hand)
    mf = fv & (Pw_f[..., 2] > 0.035) & (np.linalg.norm(Pw_f - p_hand, axis=-1) < 0.22)
    if mf.any():
        Ph_f = (Pw_f[mf] - p_hand) @ Rm
        # Stick starts at palm front face z_h ~ 0.058m (panda_hand mesh ends at z_h=0.058m)
        # Keep points with z_h > 0.062m!
        sf = Ph_f[(Ph_f[:, 2] > 0.062) & (np.linalg.norm(Ph_f[:, :2], axis=1) < 0.14)]
        if len(sf):
            pts_h_all.append(("front", sf))

    # Wrist depth
    wdep = np.asarray(obs["wrist_depth"][()], dtype=np.float64).squeeze()
    wext = np.asarray(obs["wrist_camera_extrinsic"][()], dtype=float)
    Pw_w, wv = unproject(wdep, K_w, wext)
    mw = wv & (wdep * 0.001 > 0.02) & (wdep * 0.001 < 0.35) & (Pw_w[..., 2] > 0.035)
    if mw.any():
        Ph_w = (Pw_w[mw] - p_hand) @ Rm
        sw = Ph_w[(Ph_w[:, 2] > 0.062) & (np.linalg.norm(Ph_w[:, :2], axis=1) < 0.14)]
        if len(sw):
            pts_h_all.append(("wrist", sw))

    return p_hand, Rm, pts_h_all

with h5py.File(H5_PATH, "r") as f:
    for ep_name in sorted(f.keys()):
        ep = f[ep_name]
        meta = json.loads(read_str(ep["setup"]["episode_metadata"][()]))
        K_f = np.asarray(ep["setup"]["front_camera_intrinsic"][()], dtype=float)
        K_w = np.asarray(ep["setup"]["wrist_camera_intrinsic"][()], dtype=float)
        t_keys = sorted([k for k in ep.keys() if k.startswith("timestep_")], key=lambda s: int(s.split("_")[1]))
        is_demo = np.array([bool(ep[tk]["info"]["is_video_demo"][()]) for tk in t_keys])
        demo_idx = np.where(is_demo)[0]
        exec_idx = np.where(~is_demo)[0]

        print(f"\n==================== {ep_name} ({meta['difficulty']}) ====================")
        # Ground-truth stick axis from expert drawing orientation:
        obsm = ep[t_keys[exec_idx[min(100, len(exec_idx)-1)]]]["obs"]
        qm = np.asarray(obsm["eef_state_raw"]["quat"][()], dtype=float)
        Rm_gt = R.from_quat([qm[1], qm[2], qm[3], qm[0]]).as_matrix()
        u_gt = Rm_gt.T @ np.array([0.0, 0.0, -1.0])
        print(f"  GT stick axis in panda_hand frame: {np.round(u_gt, 4).tolist()} (angle={np.rad2deg(np.arccos(np.clip(u_gt[2],-1,1))):.2f} deg)")

        # Test stick segmentation across several EXEC frames (descent + drawing)
        for k in [0, 45, 50, 55, 65, 100]:
            if k >= len(exec_idx): continue
            obs = ep[t_keys[exec_idx[k]]]["obs"]
            p_hand, Rm, parts = fit_stick_from_frame(obs, K_f, K_w)
            summary = []
            for src, pts in parts:
                # Try fitting ray from mount point p_base = [0, 0, 0.050] through all stick points!
                # Also try PCA on points!
                p_base = np.array([0.0, 0.0, 0.050])
                vecs = pts - p_base
                norms = np.linalg.norm(vecs, axis=1)
                # Weight farther points more or use unit vectors
                u_ray = np.median(vecs / np.maximum(norms[:, None], 1e-6), axis=0)
                u_ray /= np.linalg.norm(u_ray)
                ang_err_ray = np.rad2deg(np.arccos(np.clip(np.dot(u_ray, u_gt), -1.0, 1.0)))
                L_est = float(np.percentile(norms, 98))
                # Also PCA
                c = pts.mean(0)
                _, S, Vt = np.linalg.svd(pts - c, full_matrices=False)
                u_pca = Vt[0] if Vt[0][2] > 0 else -Vt[0]
                ang_err_pca = np.rad2deg(np.arccos(np.clip(np.dot(u_pca, u_gt), -1.0, 1.0)))
                summary.append(f"{src}(n={len(pts)}, z_h=[{pts[:,2].min():.3f},{pts[:,2].max():.3f}], "
                               f"ray_err={ang_err_ray:.2f}deg L={L_est:.3f}m, pca_err={ang_err_pca:.2f}deg, u_ray={np.round(u_ray,3).tolist()})")
            print(f"  EXEC k={k:3d} (p_hand_z={p_hand[2]:.3f}): " + " | ".join(summary))

        # Check delta-redness on DEMO frames!
        obs0 = ep[t_keys[demo_idx[0]]]["obs"]
        rgb0 = np.asarray(obs0["front_rgb"][()], dtype=np.float32)
        red0 = rgb0[..., 0] - np.maximum(rgb0[..., 1], rgb0[..., 2])
        ext0 = np.asarray(obs0["front_camera_extrinsic"][()], dtype=float)
        # Detect grid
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
        node_masks = {(int(rr[i]), int(cc[i])): masks[i] for i in range(len(pts))}

        active = set()
        events = []
        for idx in demo_idx:
            rgb = np.asarray(ep[t_keys[idx]]["obs"]["front_rgb"][()], dtype=np.float32)
            red = rgb[..., 0] - np.maximum(rgb[..., 1], rgb[..., 2])
            dred = red - red0
            for rc, (vs, us) in node_masks.items():
                # High delta redness inside disc pixels
                n_red = int(((dred[vs, us] > 80) & (red[vs, us] > 100)).sum())
                if n_red >= 8:
                    if rc not in active:
                        events.append((int(idx), rc, n_red))
                        active.add(rc)
                elif n_red <= 2 and rc in active:
                    active.discard(rc)
        print("  DEMO delta-red highlight sequence:", [(t, rc) for t, rc, _ in events])
