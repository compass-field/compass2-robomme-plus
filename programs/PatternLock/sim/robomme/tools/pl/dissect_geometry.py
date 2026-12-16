#!/usr/bin/env python3
"""Deep geometric dissection of PatternLock Plus H5 demos."""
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

def detect_grid_from_frame(rgb, depth_mm, K, ext34):
    Pw, valid = unproject(depth_mm, K, ext34)
    in_roi = valid & (Pw[..., 0] > -0.45) & (Pw[..., 0] < 0.30) & (Pw[..., 1] > -0.45) & (Pw[..., 1] < 0.45)
    z_vals = Pw[..., 2][in_roi]
    table_z = float(np.median(z_vals[(z_vals > -0.02) & (z_vals < 0.008)]))
    h = Pw[..., 2] - table_z
    disc_mask = in_roi & (h > 0.004) & (h < 0.035)
    lbl, n = ndimage.label(disc_mask)
    nodes = []
    for i in range(1, n + 1):
        vs, us = np.where(lbl == i)
        if len(vs) < 8 or len(vs) > 600:
            continue
        pts = Pw[vs, us]
        # Top-surface points (top 60% of z) give cleaner XY center without side-wall bias
        z_cut = np.percentile(pts[:, 2], 40)
        top_pts = pts[pts[:, 2] >= z_cut]
        cx, cy = float(np.median(top_pts[:, 0])), float(np.median(top_pts[:, 1]))
        top_z = float(np.percentile(pts[:, 2], 90))
        rad_x = 0.5 * (top_pts[:, 0].max() - top_pts[:, 0].min())
        rad_y = 0.5 * (top_pts[:, 1].max() - top_pts[:, 1].min())
        nodes.append((cx, cy, top_z, len(vs), float(rad_x), float(rad_y)))
    return table_z, nodes

def fit_grid(nodes):
    pts = np.array([[n[0], n[1]] for n in nodes])
    N = len(pts)
    side = int(round(np.sqrt(N)))
    D = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    np.fill_diagonal(D, 1e9)
    nn_dist = np.median(D.min(axis=1))
    vecs = []
    for i in range(N):
        for j in range(N):
            if 0.85 * nn_dist <= D[i, j] <= 1.15 * nn_dist:
                vecs.append(pts[j] - pts[i])
    vecs = np.array(vecs)
    angs = np.arctan2(vecs[:, 1], vecs[:, 0])
    a4 = ((angs + np.pi / 4) % (np.pi / 2)) - np.pi / 4
    theta = float(np.median(a4))
    e_row = np.array([np.cos(theta), np.sin(theta)])
    e_col = np.array([-np.sin(theta), np.cos(theta)])
    center = pts.mean(axis=0)
    pr = (pts - center) @ e_row
    pc = (pts - center) @ e_col
    rr = np.round(pr / nn_dist)
    cc = np.round(pc / nn_dist)
    rr = (rr - rr.min()).astype(int) + 1
    cc = (cc - cc.min()).astype(int) + 1
    A = np.column_stack([np.ones(N), rr - 1, cc - 1])
    coef, _, _, _ = np.linalg.lstsq(A, pts, rcond=None)
    origin, v_row, v_col = coef[0], coef[1], coef[2]
    pred = A @ coef
    err = np.linalg.norm(pts - pred, axis=1)
    grid_map = {(int(rr[k]), int(cc[k])): pts[k] for k in range(N)}
    return {
        "n": N, "side": side,
        "spacing": float(0.5 * (np.linalg.norm(v_row) + np.linalg.norm(v_col))),
        "spacing_row": float(np.linalg.norm(v_row)), "spacing_col": float(np.linalg.norm(v_col)),
        "angle_deg": float(np.rad2deg(np.arctan2(v_row[1], v_row[0]))),
        "center": center, "origin": origin, "v_row": v_row, "v_col": v_col,
        "max_fit_err_mm": float(err.max() * 1000.0), "map": grid_map
    }

def read_str(v):
    if isinstance(v, bytes): return v.decode("utf-8", errors="replace")
    if isinstance(v, np.ndarray): return read_str(v.reshape(-1)[0])
    return str(v)

def parse_subgoal_nodes(sg):
    ms = re.findall(r"\((\d+),\s*(\d+)\)", sg)
    return [(int(a), int(b)) for a, b in ms]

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
        print(f"meta: grid_scale={meta.get('execution_grid_scale')}, stick_angle_deg={meta.get('execution_stick_angle_deg')}, pv={meta.get('perceptual_variation')}")

        grids = {}
        for phase, idx0 in [("DEMO", demo_idx[0]), ("EXEC", exec_idx[0])]:
            obs = ep[t_keys[idx0]]["obs"]
            rgb = np.asarray(obs["front_rgb"][()], dtype=np.uint8)
            dep = np.asarray(obs["front_depth"][()], dtype=np.float64).squeeze()
            ext = np.asarray(obs["front_camera_extrinsic"][()], dtype=float)
            tz, nodes = detect_grid_from_frame(rgb, dep, K_f, ext)
            g = fit_grid(nodes)
            grids[phase] = g
            print(f"  {phase} grid: n={g['n']}, table_z={tz:.4f}, spacing=({g['spacing_row']:.4f}, {g['spacing_col']:.4f}), "
                  f"angle={g['angle_deg']:.2f} deg, center={np.round(g['center'],4).tolist()}, max_fit_err={g['max_fit_err_mm']:.2f} mm")
            pxs = [n[3] for n in nodes]
            tops = [n[2] for n in nodes]
            rads = [0.5*(n[4]+n[5]) for n in nodes]
            print(f"    node pixels=[{min(pxs)}, {max(pxs)}], top_z=[{min(tops):.4f}, {max(tops):.4f}], rad_m=[{min(rads):.4f}, {max(rads):.4f}]")

        gD, gE = grids["DEMO"], grids["EXEC"]
        print(f"  EXEC/DEMO ratio: spacing_ratio={gE['spacing']/gD['spacing']:.4f}, d_angle={gE['angle_deg']-gD['angle_deg']:.2f} deg, d_center={np.round(gE['center']-gD['center'],4).tolist()}")

        for phase, idxs in [("DEMO", demo_idx), ("EXEC", exec_idx)]:
            g = grids[phase]
            prev_sg = None
            offsets_world = []
            quats = []
            print(f"  --- {phase} node visits & stick offset ---")
            for idx in idxs:
                sg = read_str(ep[t_keys[idx]]["info"]["simple_subgoal"][()])
                if sg != prev_sg:
                    if prev_sg is not None:
                        prev_nodes = parse_subgoal_nodes(prev_sg)
                        reached = prev_nodes[-1]
                        obs = ep[t_keys[idx]]["obs"]
                        eef = np.asarray(obs["eef_state"][()], dtype=float).reshape(-1)
                        q_raw = np.asarray(obs["eef_state_raw"]["quat"][()], dtype=float).reshape(-1)
                        if reached in g["map"]:
                            nxy = g["map"][reached]
                            dxy = nxy - eef[:2]
                            offsets_world.append(np.array([dxy[0], dxy[1], -eef[2]]))
                            quats.append(q_raw)
                            print(f"    t={idx:4d} reached {reached}: node_xy={np.round(nxy,4).tolist()}, eef_xyz={np.round(eef[:3],4).tolist()}, "
                                  f"dxy(node-eef)={np.round(dxy,4).tolist()}, quat_wxyz={np.round(q_raw,4).tolist()}")
                    prev_sg = sg
            last_idx = idxs[-1]
            last_nodes = parse_subgoal_nodes(prev_sg)
            reached = last_nodes[-1]
            obs = ep[t_keys[last_idx]]["obs"]
            eef = np.asarray(obs["eef_state"][()], dtype=float).reshape(-1)
            q_raw = np.asarray(obs["eef_state_raw"]["quat"][()], dtype=float).reshape(-1)
            if reached in g["map"]:
                nxy = g["map"][reached]
                dxy = nxy - eef[:2]
                offsets_world.append(np.array([dxy[0], dxy[1], -eef[2]]))
                quats.append(q_raw)
                print(f"    t={last_idx:4d} FINAL   {reached}: node_xy={np.round(nxy,4).tolist()}, eef_xyz={np.round(eef[:3],4).tolist()}, "
                      f"dxy(node-eef)={np.round(dxy,4).tolist()}, quat_wxyz={np.round(q_raw,4).tolist()}")
            if offsets_world:
                ow = np.array(offsets_world)
                print(f"    Mean world (node_xy - eef_xy, -eef_z): {np.round(ow.mean(0), 4).tolist()} (std_xy={np.round(ow[:,:2].std(0)*1000,2).tolist()} mm)")
                q_med = np.median(np.array(quats), axis=0)
                q_med /= np.linalg.norm(q_med)
                Rm = R.from_quat([q_med[1], q_med[2], q_med[3], q_med[0]]).as_matrix()
                print(f"    Hand R_world_from_hand during drawing:\n{np.round(Rm, 4)}")
                print(f"    Hand +Z axis in world: {np.round(Rm[:,2], 4)} (angle from -Z_world: {np.rad2deg(np.arccos(np.clip(-Rm[2,2],-1,1))):.2f} deg)")
                stick_dir_hand = Rm.T @ np.array([0.0, 0.0, -1.0])
                print(f"    Inferred stick axis in hand frame (Rm.T @ [0,0,-1]): {np.round(stick_dir_hand, 4)} "
                      f"(angle from +Z_hand: {np.rad2deg(np.arccos(np.clip(stick_dir_hand[2],-1,1))):.2f} deg)")

        print("  --- EXEC first 95 steps (sampled every 10) ---")
        for k in range(0, min(95, len(exec_idx)), 10):
            idx = exec_idx[k]
            obs = ep[t_keys[idx]]["obs"]
            eef = np.asarray(obs["eef_state"][()], dtype=float).reshape(-1)
            q_raw = np.asarray(obs["eef_state_raw"]["quat"][()], dtype=float).reshape(-1)
            Rm = R.from_quat([q_raw[1], q_raw[2], q_raw[3], q_raw[0]]).as_matrix()
            tilt = np.rad2deg(np.arccos(np.clip(-Rm[2, 2], -1.0, 1.0)))
            print(f"    exec_step={k:3d}: eef_xyz={np.round(eef[:3],4).tolist()}, hand_tilt_from_down={tilt:.2f} deg, rpy_deg={np.round(np.rad2deg(eef[3:6]),1).tolist()}")

        print("  --- Stick visibility in wrist & front depth at EXEC_START ---")
        for k in [0, 20, 40]:
            if k >= len(exec_idx): continue
            idx = exec_idx[k]
            obs = ep[t_keys[idx]]["obs"]
            wdep = np.asarray(obs["wrist_depth"][()], dtype=np.float64).squeeze()
            wext = np.asarray(obs["wrist_camera_extrinsic"][()], dtype=float)
            Pw_w, wv = unproject(wdep, K_w, wext)
            eef = np.asarray(obs["eef_state"][()], dtype=float).reshape(-1)
            zc_w = wdep * 0.001
            near_w = wv & (zc_w > 0.02) & (zc_w < 0.32) & (Pw_w[..., 2] > 0.05)
            fdep = np.asarray(obs["front_depth"][()], dtype=np.float64).squeeze()
            fext = np.asarray(obs["front_camera_extrinsic"][()], dtype=float)
            Pw_f, fv = unproject(fdep, K_f, fext)
            above_f = fv & (Pw_f[..., 2] > 0.04) & (Pw_f[..., 2] < 0.55) & (Pw_f[..., 0] > -0.40) & (Pw_f[..., 0] < 0.25)
            print(f"    exec_step={k:2d} (eef_z={eef[2]:.3f}): wrist near_pts={int(near_w.sum())}, front above_table_pts={int(above_f.sum())}")
            if near_w.sum() > 10:
                pts_w = Pw_w[near_w]
                print(f"      wrist near world xyz min={np.round(pts_w.min(0),3).tolist()}, max={np.round(pts_w.max(0),3).tolist()}")
            if above_f.sum() > 10:
                pts_f = Pw_f[above_f]
                print(f"      front above world xyz min={np.round(pts_f.min(0),3).tolist()}, max={np.round(pts_f.max(0),3).tolist()}")
