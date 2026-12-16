#!/usr/bin/env python3
"""Exact 3D stick geometry in panda_hand frame across ep0, ep1, ep2:
- Inspect ALL points near the stick in wrist_depth (t=0) and front_depth (t=100)
- Check the stick cylinder centerline, mount point, length, and tip!
- Save zoomed crops of the stick in front_rgb and wrist_rgb."""
import json
from pathlib import Path
import h5py
import numpy as np
from scipy.spatial.transform import Rotation as R
from PIL import Image

H5_PATH = Path("<DEV_ROOT>/pl/demos/h5/record_dataset_PatternLock.h5")
OUT = Path("<DEV_ROOT>/pl/work/ana")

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
    Rm = R.from_quat([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]]).as_matrix()
    p_hand = eef_pos - Rm @ np.array([0.0, 0.0, 0.15])
    return p_hand, Rm

with h5py.File(H5_PATH, "r") as f:
    for ep_name in sorted(f.keys()):
        ep = f[ep_name]
        meta = json.loads(read_str(ep["setup"]["episode_metadata"][()]))
        K_f = np.asarray(ep["setup"]["front_camera_intrinsic"][()], dtype=float)
        K_w = np.asarray(ep["setup"]["wrist_camera_intrinsic"][()], dtype=float)
        t_keys = sorted([k for k in ep.keys() if k.startswith("timestep_")], key=lambda s: int(s.split("_")[1]))
        is_demo = np.array([bool(ep[tk]["info"]["is_video_demo"][()]) for tk in t_keys])
        exec_idx = np.where(~is_demo)[0]

        print(f"\n==================== {ep_name} ({meta['difficulty']}) ====================")
        obs0 = ep[t_keys[exec_idx[0]]]["obs"]
        obsm = ep[t_keys[exec_idx[min(100, len(exec_idx)-1)]]]["obs"]
        qm = np.asarray(obsm["eef_state_raw"]["quat"][()], dtype=float)
        Rm_gt = R.from_quat([qm[1], qm[2], qm[3], qm[0]]).as_matrix()
        u_gt = Rm_gt.T @ np.array([0.0, 0.0, -1.0])
        eefm = np.asarray(obsm["eef_state"][()], dtype=float)[:3]
        p_hand_m, Rm_m = hand_frame_from_eef(eefm, qm)

        # In front_depth at t=100, grab ALL points in world z in [0.025, 0.16] near eefm xy (within 15cm)
        fdep = np.asarray(obsm["front_depth"][()], dtype=np.float64).squeeze()
        fext = np.asarray(obsm["front_camera_extrinsic"][()], dtype=float)
        Pw_f, fv = unproject(fdep, K_f, fext)
        mf = fv & (Pw_f[..., 2] > 0.025) & (Pw_f[..., 2] < 0.25) & (np.linalg.norm(Pw_f[..., :2] - eefm[:2], axis=-1) < 0.18)
        Ph_f = (Pw_f[mf] - p_hand_m) @ Rm_m
        # Also compute projection along u_gt!
        s_gt = Ph_f @ u_gt
        perp_gt = np.linalg.norm(Ph_f - s_gt[:, None] * u_gt[None, :], axis=1)
        # Find points near the line s*u_gt (say within 1.5cm of the ray from [0,0,0.05] along u_gt)!
        for p0_z in [0.0, 0.05, 0.058, 0.065]:
            p0 = np.array([0.0, 0.0, p0_z])
            rel = Ph_f - p0
            s = rel @ u_gt
            perp = np.linalg.norm(rel - s[:, None] * u_gt[None, :], axis=1)
            in_cyl = (s > 0.01) & (perp < 0.014)
            if in_cyl.any():
                print(f"  front t=100 cyl from p0=[0,0,{p0_z:.3f}] along u_gt: n={in_cyl.sum():3d}, s=[{s[in_cyl].min():.4f}, {s[in_cyl].max():.4f}], med_perp={np.median(perp[in_cyl])*1000:.2f}mm")

        # Better: fit the EXACT 3D point cloud of the stick in front_depth by excluding the known panda_hand box!
        # Wait: what is the bounding box of panda_hand (WITHOUT stick)? In panda_hand frame:
        # palm is z_h in [0.0, 0.060], y_h in [-0.105, +0.105], x_h in [-0.035, +0.035]!
        # Let's check ALL points with z_h > 0.060 in front_depth AND wrist_depth!
        sf = Ph_f[Ph_f[:, 2] > 0.060]
        # What is the coordinate of the lowest world-z point of sf?
        sf_w = p_hand_m + sf @ Rm_m.T
        tip_idx = np.argmin(sf_w[:, 2])
        print(f"  front t=100 (z_h > 0.060): n={len(sf)}, world_z=[{sf_w[:,2].min():.4f}, {sf_w[:,2].max():.4f}], "
              f"lowest_world={np.round(sf_w[tip_idx],4).tolist()}, lowest_hand={np.round(sf[tip_idx],4).tolist()}")

        # Wait! What if the stick goes BELOW z_h=0.060 or ABOVE? Print points in world_z bins [0.025..0.14] AND their hand coords!
        print("  front t=100 lowest 15 points (sorted by world z):")
        order = np.argsort(Pw_f[mf][:, 2])[:15]
        for j in order:
            pw = Pw_f[mf][j]
            ph = Ph_f[j]
            print(f"    w={np.round(pw,4).tolist()}  h={np.round(ph,4).tolist()}")

        # NOW check wrist_depth at t=0! Remember wrist camera pose in panda_hand frame is FIXED!
        wdep0 = np.asarray(obs0["wrist_depth"][()], dtype=np.float64).squeeze()
        wext0 = np.asarray(obs0["wrist_camera_extrinsic"][()], dtype=float)
        eef0 = np.asarray(obs0["eef_state"][()], dtype=float)[:3]
        q0 = np.asarray(obs0["eef_state_raw"]["quat"][()], dtype=float)
        p_hand_0, Rm_0 = hand_frame_from_eef(eef0, q0)
        Pw_w0, wv0 = unproject(wdep0, K_w, wext0)
        # Camera center of wrist cam in hand frame!
        cam_w_pos = -wext0[:, :3].T @ wext0[:, 3]
        cam_h_pos = (cam_w_pos - p_hand_0) @ Rm_0
        print(f"  wrist cam pos in panda_hand frame: {np.round(cam_h_pos, 4).tolist()}")
        mw0 = wv0 & (wdep0 * 0.001 > 0.02) & (wdep0 * 0.001 < 0.35) & (Pw_w0[..., 2] > 0.15)
        Ph_w0 = (Pw_w0[mw0] - p_hand_0) @ Rm_0
        # Correct for cylinder radius (0.008m) along viewing ray from cam_h_pos!!
        rays = Ph_w0 - cam_h_pos[None, :]
        rays_u = rays / np.linalg.norm(rays, axis=1, keepdims=True)
        Ph_w0_corr = Ph_w0 + 0.008 * rays_u
        # Fit line (PCA) to Ph_w0_corr!
        c = Ph_w0_corr.mean(0)
        _, S, Vt = np.linalg.svd(Ph_w0_corr - c, full_matrices=False)
        u_pca = Vt[0] if Vt[0][2] > 0 else -Vt[0]
        # Also fit ray from [0, 0, 0.058] through Ph_w0_corr!
        for p0_z in [0.050, 0.058, 0.062]:
            p0 = np.array([0.0, 0.0, p0_z])
            v = Ph_w0_corr - p0
            v_u = v / np.linalg.norm(v, axis=1, keepdims=True)
            u_m = np.median(v_u, axis=0); u_m /= np.linalg.norm(u_m)
            err = np.rad2deg(np.arccos(np.clip(np.dot(u_m, u_gt), -1.0, 1.0)))
            print(f"  wrist t=0 radius-corrected ray from [0,0,{p0_z:.3f}]: u={np.round(u_m,4).tolist()}, err={err:.2f} deg")
        # Save zoomed front crop around eefm at t=100!
        frgb = np.asarray(obsm["front_rgb"][()], dtype=np.uint8)
        u, v = project(p_hand_m[None, :], K_f, fext)
        uc, vc = int(round(u[0])), int(round(v[0]))
        crop = frgb[max(0, vc-45):min(256, vc+65), max(0, uc-55):min(256, uc+55)]
        Image.fromarray(crop).resize((crop.shape[1]*3, crop.shape[0]*3), Image.NEAREST).save(OUT / f"{ep_name}_stick_crop.png")
