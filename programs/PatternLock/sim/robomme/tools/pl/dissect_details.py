#!/usr/bin/env python3
"""Inspect:
1. Red highlights on ALL 25 grid nodes across DEMO & EXEC frames (do passed-through nodes highlight red?).
2. Dwell time & velocity profile at vertices vs passed-through nodes.
3. Exact stick geometry in panda_hand frame during descent (when does stick enter front_depth FOV?).
4. FK check: PandaStick vs panda_v3 vs recorded eef_state.
"""
import json, re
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

def detect_grid_from_frame(depth_mm, K, ext34):
    Pw, valid = unproject(depth_mm, K, ext34)
    in_roi = valid & (Pw[..., 0] > -0.45) & (Pw[..., 0] < 0.30) & (Pw[..., 1] > -0.45) & (Pw[..., 1] < 0.45)
    z_vals = Pw[..., 2][in_roi]
    table_z = float(np.median(z_vals[(z_vals > -0.02) & (z_vals < 0.008)]))
    h = Pw[..., 2] - table_z
    disc_mask = in_roi & (h > 0.004) & (h < 0.035)
    lbl, n = ndimage.label(disc_mask)
    pts = []
    for i in range(1, n + 1):
        vs, us = np.where(lbl == i)
        if len(vs) < 8 or len(vs) > 600: continue
        p = Pw[vs, us]
        top = p[p[:, 2] >= np.percentile(p[:, 2], 40)]
        pts.append([float(np.median(top[:, 0])), float(np.median(top[:, 1])), float(np.percentile(p[:, 2], 90))])
    pts = np.array(pts)
    D = np.linalg.norm(pts[:, None, :2] - pts[None, :, :2], axis=-1)
    np.fill_diagonal(D, 1e9)
    nn = np.median(D.min(axis=1))
    vecs = [pts[j, :2] - pts[i, :2] for i in range(len(pts)) for j in range(len(pts)) if 0.85*nn <= D[i, j] <= 1.15*nn]
    vecs = np.array(vecs)
    a4 = ((np.arctan2(vecs[:, 1], vecs[:, 0]) + np.pi/4) % (np.pi/2)) - np.pi/4
    th = float(np.median(a4))
    er, ec = np.array([np.cos(th), np.sin(th)]), np.array([-np.sin(th), np.cos(th)])
    c = pts[:, :2].mean(0)
    rr = np.round(((pts[:, :2] - c) @ er) / nn)
    cc = np.round(((pts[:, :2] - c) @ ec) / nn)
    rr = (rr - rr.min()).astype(int) + 1
    cc = (cc - cc.min()).astype(int) + 1
    return {(int(rr[k]), int(cc[k])): pts[k] for k in range(len(pts))}

def read_str(v):
    if isinstance(v, bytes): return v.decode("utf-8", errors="replace")
    if isinstance(v, np.ndarray): return read_str(v.reshape(-1)[0])
    return str(v)

def parse_subgoal_nodes(sg):
    return [(int(a), int(b)) for a, b in re.findall(r"\((\d+),\s*(\d+)\)", sg)]

with h5py.File(H5_PATH, "r") as f:
    for ep_name in sorted(f.keys()):
        ep = f[ep_name]
        meta = json.loads(read_str(ep["setup"]["episode_metadata"][()]))
        K_f = np.asarray(ep["setup"]["front_camera_intrinsic"][()], dtype=float)
        t_keys = sorted([k for k in ep.keys() if k.startswith("timestep_")], key=lambda s: int(s.split("_")[1]))
        is_demo = np.array([bool(ep[tk]["info"]["is_video_demo"][()]) for tk in t_keys])
        demo_idx = np.where(is_demo)[0]
        exec_idx = np.where(~is_demo)[0]

        print(f"\n==================== {ep_name} ({meta['difficulty']}) ====================")
        # Build DEMO grid
        obs0 = ep[t_keys[demo_idx[0]]]["obs"]
        ext = np.asarray(obs0["front_camera_extrinsic"][()], dtype=float)
        gD = detect_grid_from_frame(np.asarray(obs0["front_depth"][()], dtype=np.float64).squeeze(), K_f, ext)
        # Project each DEMO node to front image (u, v)
        node_uv = {}
        for rc, p3 in gD.items():
            u, v = project(p3[None, :], K_f, ext)
            node_uv[rc] = (int(round(u[0])), int(round(v[0])))

        # Scan DEMO frames for redness at each node AND eef proximity to each node!
        red_onset = []  # (t, rc, red_score)
        red_active = set()
        eef_traj = []
        for idx in demo_idx:
            obs = ep[t_keys[idx]]["obs"]
            rgb = np.asarray(obs["front_rgb"][()], dtype=np.float32)
            eef = np.asarray(obs["eef_state"][()], dtype=float)[:3]
            eef_traj.append(eef)
            for rc, (u, v) in node_uv.items():
                patch = rgb[max(0, v-4):v+5, max(0, u-4):u+5]
                # Redness = R - max(G, B)
                red_px = ((patch[..., 0] - np.maximum(patch[..., 1], patch[..., 2])) > 55).sum()
                if red_px >= 6:
                    if rc not in red_active:
                        red_onset.append((int(idx), rc, int(red_px)))
                        red_active.add(rc)
                elif red_px <= 1 and rc in red_active:
                    red_active.discard(rc)
        print("  DEMO red highlight onsets (front RGB):")
        for t, rc, px in red_onset:
            sg = read_str(ep[t_keys[t]]["info"]["simple_subgoal"][()])
            print(f"    t={t:4d} node={rc} red_px={px:2d} | sg={sg}")

        # Check eef_traj proximity (< 0.015m) to ALL nodes during DEMO!
        eef_traj = np.array(eef_traj)
        print("  DEMO eef proximity (<15mm, z<0.10) to ANY grid node:")
        cur_near = None
        runs = []
        for k, idx in enumerate(demo_idx):
            p = eef_traj[k]
            if p[2] > 0.10: continue
            best_rc, best_d = None, 1e9
            for rc, p3 in gD.items():
                d = float(np.linalg.norm(p[:2] - p3[:2]))
                if d < best_d:
                    best_d, best_rc = d, rc
            if best_d < 0.018:
                if cur_near is None or cur_near[0] != best_rc:
                    cur_near = [best_rc, int(idx), int(idx), best_d]
                    runs.append(cur_near)
                else:
                    cur_near[2] = int(idx)
                    cur_near[3] = min(cur_near[3], best_d)
            else:
                cur_near = None
        for rc, t0, t1, md in runs:
            # speed around t0..t1
            k0, k1 = t0 - demo_idx[0], t1 - demo_idx[0]
            vels = np.linalg.norm(np.diff(eef_traj[max(0,k0-1):min(len(eef_traj),k1+2), :2], axis=0), axis=1)
            min_v = float(vels.min()) if len(vels) else 0.0
            sg0 = read_str(ep[t_keys[t0]]["info"]["simple_subgoal"][()])
            sg1 = read_str(ep[t_keys[t1]]["info"]["simple_subgoal"][()])
            print(f"    node={rc} t=[{t0:4d}..{t1:4d}] ({t1-t0+1:2d}f) min_d={md*1000:4.1f}mm min_v={min_v*1000:4.2f}mm/f | sg: {sg0} -> {sg1}")

        # Also check: when does the white trail appear in DEMO & EXEC?
        # Check RGB diff vs frame 0 near eef projection during EXEC descent!
        obs_e0 = ep[t_keys[exec_idx[0]]]["obs"]
        rgb_e0 = np.asarray(obs_e0["front_rgb"][()], dtype=np.float32)
        ext_e = np.asarray(obs_e0["front_camera_extrinsic"][()], dtype=float)
        # Check front depth visibility of robot+stick during EXEC descent (steps 0..70 every 5 steps)
        print("  EXEC descent: stick visibility in front_depth (points with z in [0.04, 0.45]):")
        for k in range(0, min(75, len(exec_idx)), 5):
            idx = exec_idx[k]
            obs = ep[t_keys[idx]]["obs"]
            eef = np.asarray(obs["eef_state"][()], dtype=float)[:3]
            fdep = np.asarray(obs["front_depth"][()], dtype=np.float64).squeeze()
            Pw, fv = unproject(fdep, K_f, ext_e)
            # Exclude robot base (x < -0.45)
            m = fv & (Pw[..., 2] > 0.03) & (Pw[..., 2] < 0.55) & (Pw[..., 0] > -0.45) & (Pw[..., 0] < 0.30)
            pts = Pw[m]
            if len(pts) > 0:
                print(f"    k={k:2d} eef_z={eef[2]:.3f}: n_pts={len(pts):4d}, z=[{pts[:,2].min():.3f}, {pts[:,2].max():.3f}]")
            else:
                print(f"    k={k:2d} eef_z={eef[2]:.3f}: n_pts=0")
