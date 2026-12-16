#!/usr/bin/env python3
"""Measure the exact 3D stick geometry in hand frame from wrist_depth + front_depth,
and analyze path geometry (straight vs curved, passing over intermediate nodes, red highlights, white dots)."""
import json, re
from pathlib import Path
import h5py
import numpy as np
from scipy.spatial.transform import Rotation as R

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

def world_to_hand(Pw, eef_pos, quat_wxyz):
    Rm = R.from_quat([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]]).as_matrix()
    return (Pw - eef_pos) @ Rm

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
        # Check stick point cloud in hand frame from wrist_depth at exec_step=0 AND from front_depth when lowered!
        # At exec_step=0:
        obs0 = ep[t_keys[exec_idx[0]]]["obs"]
        eef0 = np.asarray(obs0["eef_state"][()], dtype=float).reshape(-1)
        q0 = np.asarray(obs0["eef_state_raw"]["quat"][()], dtype=float).reshape(-1)
        wdep0 = np.asarray(obs0["wrist_depth"][()], dtype=np.float64).squeeze()
        wext0 = np.asarray(obs0["wrist_camera_extrinsic"][()], dtype=float)
        Pw_w0, wv0 = unproject(wdep0, K_w, wext0)
        zc_w0 = wdep0 * 0.001
        near_w0 = wv0 & (zc_w0 > 0.02) & (zc_w0 < 0.35) & (Pw_w0[..., 2] > 0.15)
        Ph_w0 = world_to_hand(Pw_w0[near_w0], eef0[:3], q0)
        print(f"  EXEC t=0 wrist_depth stick pts in hand frame (n={len(Ph_w0)}):")
        print(f"    hand xyz min={np.round(Ph_w0.min(0),4).tolist()}, max={np.round(Ph_w0.max(0),4).tolist()}")
        # PCA on Ph_w0
        c = Ph_w0.mean(0)
        U, S, Vt = np.linalg.svd(Ph_w0 - c, full_matrices=False)
        axis = Vt[0]
        if axis[2] < 0: axis = -axis
        print(f"    PCA axis (wrist t=0): {np.round(axis,4).tolist()}, angle from +Z_hand={np.rad2deg(np.arccos(np.clip(axis[2],-1,1))):.2f} deg, sv={np.round(S,4).tolist()}")

        # Now check FRONT depth at a mid-execution frame (e.g. exec_idx[100]) where the stick is clearly visible in front view!
        mid_k = min(100, len(exec_idx) - 1)
        obsm = ep[t_keys[exec_idx[mid_k]]]["obs"]
        eefm = np.asarray(obsm["eef_state"][()], dtype=float).reshape(-1)
        qm = np.asarray(obsm["eef_state_raw"]["quat"][()], dtype=float).reshape(-1)
        fdep = np.asarray(obsm["front_depth"][()], dtype=np.float64).squeeze()
        fext = np.asarray(obsm["front_camera_extrinsic"][()], dtype=float)
        Pw_f, fv = unproject(fdep, K_f, fext)
        # Look at points below the hand (in world frame: near eef xy within 15cm, and z in [0.025, 0.20])
        near_f = fv & (Pw_f[..., 2] > 0.025) & (Pw_f[..., 2] < 0.16) & (np.linalg.norm(Pw_f[..., :2] - eefm[:2], axis=-1) < 0.12)
        pts_fw = Pw_f[near_f]
        if len(pts_fw) > 10:
            # Separate thin stick (lower z) from wider panda_hand (higher z)
            print(f"  EXEC t={mid_k} front_depth near hand (n={len(pts_fw)}): world z=[{pts_fw[:,2].min():.4f}, {pts_fw[:,2].max():.4f}]")
            # Bin by z every 1.5cm to see cross-section width & center!
            for zlo in np.arange(0.02, 0.16, 0.015):
                sel = (pts_fw[:, 2] >= zlo) & (pts_fw[:, 2] < zlo + 0.015)
                if sel.sum() > 2:
                    p = pts_fw[sel]
                    wx = p[:, 0].max() - p[:, 0].min()
                    wy = p[:, 1].max() - p[:, 1].min()
                    print(f"    z=[{zlo:.3f},{zlo+0.015:.3f}): n={sel.sum():3d}, med_xy={np.round(np.median(p[:,:2],0),4).tolist()}, span_xy=({wx:.3f},{wy:.3f})")
            # Convert low thin stick points (z < 0.10 and narrow) to hand frame
            # Actually find lowest 20 points = stick tip!
            low_idx = np.argsort(pts_fw[:, 2])[:25]
            tip_w = np.median(pts_fw[low_idx], axis=0)
            tip_h = world_to_hand(tip_w[None, :], eefm[:3], qm)[0]
            print(f"    Lowest front pts (tip) world={np.round(tip_w,4).tolist()}, hand_frame={np.round(tip_h,4).tolist()}")

        # Also check DEMO t=0 wrist_depth stick pts in hand frame for comparison!
        obsd0 = ep[t_keys[demo_idx[0]]]["obs"]
        eefd0 = np.asarray(obsd0["eef_state"][()], dtype=float).reshape(-1)
        qd0 = np.asarray(obsd0["eef_state_raw"]["quat"][()], dtype=float).reshape(-1)
        wdepd0 = np.asarray(obsd0["wrist_depth"][()], dtype=np.float64).squeeze()
        wextd0 = np.asarray(obsd0["wrist_camera_extrinsic"][()], dtype=float)
        Pw_wd0, wvd0 = unproject(wdepd0, K_w, wextd0)
        zc_wd0 = wdepd0 * 0.001
        near_wd0 = wvd0 & (zc_wd0 > 0.02) & (zc_wd0 < 0.35) & (Pw_wd0[..., 2] > 0.15)
        Ph_wd0 = world_to_hand(Pw_wd0[near_wd0], eefd0[:3], qd0)
        print(f"  DEMO t=0 wrist_depth stick pts in hand frame (n={len(Ph_wd0)}):")
        print(f"    hand xyz min={np.round(Ph_wd0.min(0),4).tolist()}, max={np.round(Ph_wd0.max(0),4).tolist()}")

        # Check path straightness in EXEC between consecutive subgoals!
        print("  --- EXEC segment path deviations from straight line ---")
        segs = []
        prev_sg, seg_start = None, exec_idx[0]
        for idx in exec_idx:
            sg = read_str(ep[t_keys[idx]]["info"]["simple_subgoal"][()])
            if sg != prev_sg:
                if prev_sg is not None:
                    segs.append((prev_sg, seg_start, idx))
                prev_sg, seg_start = sg, idx
        segs.append((prev_sg, seg_start, exec_idx[-1]))
        for sg, a, b in segs[1:]:
            pts = np.array([np.asarray(ep[t_keys[i]]["obs"]["eef_state"][()], dtype=float)[:3] for i in range(a, b + 1)])
            p0, p1 = pts[0, :2], pts[-1, :2]
            v = p1 - p0
            L = np.linalg.norm(v)
            if L > 1e-4:
                u = v / L
                perp = np.abs((pts[:, 0] - p0[0]) * (-u[1]) + (pts[:, 1] - p0[1]) * u[0])
                max_dev = perp.max() * 1000.0
            else:
                max_dev = 0.0
            dp = np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1)
            print(f"    [{a:4d}..{b:4d}] ({b-a:3d} steps) L={L:.3f}m max_perp_dev={max_dev:5.1f}mm z=[{pts[:,2].min():.4f},{pts[:,2].max():.4f}] dp_med={np.median(dp)*1000:.2f}mm : {sg}")
