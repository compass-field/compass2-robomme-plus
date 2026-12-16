#!/usr/bin/env python3
"""Measure exact per-method geometry, tool dimensions, ramp/cue geometry, and cube trajectories from H5 RGB-D."""
from __future__ import annotations

import h5py
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import label

H5_PATH = "<DEV_ROOT>/mc/demos/h5/record_dataset_MoveCube.h5"
OUT_CROP = "<DEV_ROOT>/mc/work/ana/demo_sheets"


def unproject_all(depth_mm, K, ext):
    H, W = depth_mm.shape
    vs, us = np.mgrid[0:H, 0:W]
    valid = (depth_mm > 50) & (depth_mm < 3000)
    z = depth_mm.astype(float) / 1000.0
    x_c = (us - K[0, 2]) * z / K[0, 0]
    y_c = (vs - K[1, 2]) * z / K[1, 1]
    pts_c = np.stack([x_c, y_c, z], axis=-1)
    R = ext[:3, :3]
    t = ext[:3, 3]
    pts_w = (pts_c - t[None, None, :]) @ R
    return pts_w, valid


def segment_teal_handles(rgb, pts_w, valid):
    r, g, b = rgb[..., 0].astype(float), rgb[..., 1].astype(float), rgb[..., 2].astype(float)
    # Teal handles: green-blue, low red, low z (< 0.05) on table (exclude blue ramp which has higher b > g + 15)
    m = valid & (r < 95) & (g > 90) & (b > 80) & ((g - r) > 25) & ((b - r) > 15) & ((b - g) < 25) & (pts_w[..., 2] > 0.004) & (pts_w[..., 2] < 0.055)
    lbl, n = label(m)
    out = []
    for k in range(1, n + 1):
        mk = lbl == k
        if mk.sum() < 15:
            continue
        p = pts_w[mk]
        c = p.mean(axis=0)
        # PCA in xy
        xy = p[:, :2] - c[:2]
        cov = np.cov(xy.T) if len(xy) > 2 else np.eye(2)
        evals, evecs = np.linalg.eigh(cov)
        axis = evecs[:, 1]
        proj = xy @ axis
        perp = xy @ evecs[:, 0]
        out.append({
            "n": int(mk.sum()),
            "center": c,
            "length": float(proj.max() - proj.min()),
            "width": float(perp.max() - perp.min()),
            "z_max": float(p[:, 2].max()),
            "axis": axis,
            "yaw": float(np.arctan2(axis[1], axis[0])),
        })
    return out


def measure_ramp(rgb, pts_w, valid):
    r, g, b = rgb[..., 0].astype(float), rgb[..., 1].astype(float), rgb[..., 2].astype(float)
    # Blue ramp: clearly blue (b > r + 25, b > 100), exclude small blobs
    m = valid & (b > 110) & (b > r + 25) & (g > 85) & (pts_w[..., 2] > 0.005) & (pts_w[..., 2] < 0.25)
    lbl, n = label(m)
    best = None
    for k in range(1, n + 1):
        mk = lbl == k
        if mk.sum() > 300:
            if best is None or mk.sum() > best.sum():
                best = mk
    if best is None:
        return None
    p = pts_w[best]
    # Fit inclined plane z = a*x + b*y + c on top surface (use upper envelope or RANSAC/median)
    # Use cells in 5mm grid, take max z per cell to get top surface only (ignore vertical side walls!)
    gx = np.round(p[:, 0] / 0.005).astype(int)
    gy = np.round(p[:, 1] / 0.005).astype(int)
    cells = {}
    for pt, ix, iy in zip(p, gx, gy):
        key = (int(ix), int(iy))
        if key not in cells or pt[2] > cells[key][2]:
            cells[key] = pt
    top_pts = np.array(list(cells.values()))
    # Keep interior points with z > 0.015 to avoid table edge
    in_pts = top_pts[top_pts[:, 2] > 0.015]
    if len(in_pts) < 20:
        in_pts = top_pts
    # Plane fit z = A x + B y + C
    X = np.column_stack([in_pts[:, 0], in_pts[:, 1], np.ones(len(in_pts))])
    coef, _, _, _ = np.linalg.lstsq(X, in_pts[:, 2], rcond=None)
    # Refine with inliers (residual < 5mm)
    res = np.abs(X @ coef - in_pts[:, 2])
    inl = in_pts[res < 0.005]
    if len(inl) >= 20:
        X2 = np.column_stack([inl[:, 0], inl[:, 1], np.ones(len(inl))])
        coef, _, _, _ = np.linalg.lstsq(X2, inl[:, 2], rcond=None)
        in_pts = inl
    grad = coef[:2]
    slope = float(np.linalg.norm(grad))
    grade_deg = float(np.rad2deg(np.arctan(slope)))
    uphill = grad / (slope + 1e-9)
    downhill = -uphill
    perp = np.array([-downhill[1], downhill[0]])
    # Project inliers onto uphill/downhill and perp
    s_up = in_pts[:, :2] @ uphill
    s_perp = in_pts[:, :2] @ perp
    s_min, s_max = float(np.percentile(s_up, 2)), float(np.percentile(s_up, 98))
    w_min, w_max = float(np.percentile(s_perp, 2)), float(np.percentile(s_perp, 98))
    c_perp = 0.5 * (w_min + w_max)
    # Toe is where plane hits z=0 along centerline
    # a*x + b*y + c = 0 => slope * s_toe + c = 0 => s_toe = -c / slope
    s_toe = -float(coef[2]) / (slope + 1e-9)
    toe_xy = s_toe * uphill + c_perp * perp
    heel_xy = s_max * uphill + c_perp * perp
    length_xy = float(s_max - s_toe)
    width = float(w_max - w_min)
    z_max = float(np.percentile(in_pts[:, 2], 98))
    return {
        "n_cells": len(in_pts),
        "grade_deg": round(grade_deg, 2),
        "slope": round(slope, 4),
        "length_xy": round(length_xy, 4),
        "length_3d": round(length_xy / np.cos(np.deg2rad(grade_deg)), 4),
        "width": round(width, 4),
        "z_max": round(z_max, 4),
        "downhill": np.round(downhill, 4).tolist(),
        "toe_xy": np.round(toe_xy, 4).tolist(),
        "heel_xy": np.round(heel_xy, 4).tolist(),
        "plane_coef": np.round(coef, 5).tolist(),
    }


def detect_cube_xy(rgb, pts_w, valid):
    r, g, b = rgb[..., 0].astype(float), rgb[..., 1].astype(float), rgb[..., 2].astype(float)
    m = valid & (r > 130) & (g < 70) & (b < 70) & (pts_w[..., 2] > 0.003) & (pts_w[..., 2] < 0.30)
    if m.sum() < 10:
        return None
    p = pts_w[m]
    return np.median(p, axis=0)


def detect_target_xy(rgb, pts_w, valid):
    r, g, b = rgb[..., 0].astype(float), rgb[..., 1].astype(float), rgb[..., 2].astype(float)
    m = valid & (r > 110) & (b > 130) & (g < r - 20) & (g < b - 20) & (pts_w[..., 2] > -0.01) & (pts_w[..., 2] < 0.03)
    if m.sum() < 10:
        return None
    p = pts_w[m]
    return np.median(p, axis=0)


def detect_cue_fixture(rgb, pts_w, valid):
    # Cue handle sticks up to z ~ 0.11-0.145m, dark grey/blue-grey
    # Look for pixels with z in [0.075, 0.155] that are NOT red cube and NOT blue ramp
    r, g, b = rgb[..., 0].astype(float), rgb[..., 1].astype(float), rgb[..., 2].astype(float)
    # Wooden cue stick: tan/beige rod at z ~ 0.015..0.055; dark grey grip at z ~ 0.08..0.145
    grip_m = valid & (pts_w[..., 2] > 0.075) & (pts_w[..., 2] < 0.155) & (np.abs(r - g) < 35) & (r < 140) & (b < 160) & (np.abs(pts_w[..., 0]) < 0.55) & (np.abs(pts_w[..., 1]) < 0.55)
    lbl, n = label(grip_m)
    best = None
    for k in range(1, n + 1):
        mk = lbl == k
        if mk.sum() >= 15 and (best is None or mk.sum() > best.sum()):
            best = mk
    if best is None:
        return None
    p = pts_w[best]
    # Top of grip
    top_p = p[p[:, 2] > np.percentile(p[:, 2], 70)]
    return {
        "n": int(best.sum()),
        "center": np.round(p.mean(axis=0), 4).tolist(),
        "top_center": np.round(top_p.mean(axis=0), 4).tolist(),
        "z_range": [round(float(p[:, 2].min()), 4), round(float(p[:, 2].max()), 4)],
    }


with h5py.File(H5_PATH, "r") as f:
    for epk in sorted(f.keys()):
        g = f[epk]
        var = g["setup/variant"][()].decode() if isinstance(g["setup/variant"][()], bytes) else str(g["setup/variant"][()])
        K_f = np.asarray(g["setup/front_camera_intrinsic"][()], dtype=float)
        K_w = np.asarray(g["setup/wrist_camera_intrinsic"][()], dtype=float)
        ts = sorted(int(k.split("_")[1]) for k in g.keys() if k.startswith("timestep_"))
        demo_ts = [i for i in ts if bool(g[f"timestep_{i}/info/is_video_demo"][()])]
        exec_ts = [i for i in ts if not bool(g[f"timestep_{i}/info/is_video_demo"][()])]

        print(f"\n================ {epk} ({var}) ================")
        for ph, idxs in [("DEMO", demo_ts), ("EXEC", exec_ts)]:
            obs0 = g[f"timestep_{idxs[0]}/obs"]
            pts_w_w, val_w = unproject_all(obs0["wrist_depth"][()][..., 0], K_w, obs0["wrist_camera_extrinsic"][()])
            pts_w_f, val_f = unproject_all(obs0["front_depth"][()][..., 0], K_f, obs0["front_camera_extrinsic"][()])
            wrgb, frgb = obs0["wrist_rgb"][()], obs0["front_rgb"][()]

            cube0 = detect_cube_xy(wrgb, pts_w_w, val_w)
            targ0 = detect_target_xy(wrgb, pts_w_w, val_w)
            handles = segment_teal_handles(wrgb, pts_w_w, val_w)
            ramp = measure_ramp(wrgb, pts_w_w, val_w)
            if ramp is None:
                ramp = measure_ramp(frgb, pts_w_f, val_f)
            cue_g = detect_cue_fixture(wrgb, pts_w_w, val_w)
            if cue_g is None:
                cue_g = detect_cue_fixture(frgb, pts_w_f, val_f)

            dist_ct = float(np.linalg.norm(targ0[:2] - cube0[:2])) if (cube0 is not None and targ0 is not None) else -1
            dir_ct = (targ0[:2] - cube0[:2]) / (dist_ct + 1e-9) if dist_ct > 0 else np.zeros(2)
            print(f"  [{ph}] cube={np.round(cube0,4).tolist() if cube0 is not None else None} target={np.round(targ0,4).tolist() if targ0 is not None else None} dist={dist_ct:.4f} dir={np.round(dir_ct,3).tolist()}")
            print(f"    teal handles ({len(handles)}):")
            for h in handles:
                print(f"      n={h['n']:3d} c={np.round(h['center'],4).tolist()} L={h['length']:.3f} W={h['width']:.3f} zmax={h['z_max']:.3f} yaw={h['yaw']:+.2f}")
            if ramp:
                print(f"    ramp: {ramp}")
            if cue_g:
                print(f"    cue_grip: {cue_g}")

            # Method-specific quantitative measurements
            eefs = np.array([g[f"timestep_{i}/obs/eef_state"][()] for i in idxs], dtype=float)
            ja = np.array([g[f"timestep_{i}/action/joint_action"][()] for i in idxs], dtype=float)
            # Find grasp step
            close_ts = [r for r in range(1, len(idxs)) if ja[r, -1] < 0 and ja[r - 1, -1] > 0]
            open_ts = [r for r in range(1, len(idxs)) if ja[r, -1] > 0 and ja[r - 1, -1] < 0]
            if close_ts:
                tc = close_ts[0]
                print(f"    GRASP at rel_t={tc}: eef={np.round(eefs[tc], 4).tolist()}")
            if open_ts:
                to = open_ts[0]
                print(f"    RELEASE at rel_t={to}: eef={np.round(eefs[to], 4).tolist()}")
                if var == "ball" and ramp is not None:
                    rel_p = eefs[to, :3]
                    uphill = -np.array(ramp["downhill"])
                    toe = np.array(ramp["toe_xy"])
                    s_rel = float(np.dot(rel_p[:2] - toe, uphill))
                    perp = np.array([-ramp["downhill"][1], ramp["downhill"][0]])
                    lat_rel = float(np.dot(rel_p[:2] - toe, perp))
                    coef = np.array(ramp["plane_coef"])
                    z_surf = float(coef[0] * rel_p[0] + coef[1] * rel_p[1] + coef[2])
                    frac = s_rel / (ramp["length_xy"] + 1e-9)
                    print(f"    BALL RELEASE ON RAMP: s_rel={s_rel:.4f}m / L_xy={ramp['length_xy']:.4f}m (frac={frac:.3f}), lat={lat_rel:+.4f}m, z_tcp={rel_p[2]:.4f}, z_surf={z_surf:.4f}, dz={rel_p[2]-z_surf:.4f}m, h_drop={z_surf:.4f}m, dist_ct/h_drop={dist_ct/(z_surf+1e-9):.2f}")

            if var == "cue":
                # Detailed strike window (every single step around peak speed!)
                spd = np.concatenate([[0.0], np.linalg.norm(np.diff(eefs[:, :3], axis=0), axis=1) * 20.0])
                pk = int(np.argmax(spd))
                print(f"    CUE STRIKE WINDOW around peak rel_t={pk} (max_v={spd[pk]:.3f} m/s):")
                for r in range(max(0, pk - 10), min(len(idxs), pk + 12)):
                    e = eefs[r]
                    # also detect cube position in front camera
                    obsr = g[f"timestep_{idxs[r]}/obs"]
                    pf, vf = unproject_all(obsr["front_depth"][()][..., 0], K_f, obsr["front_camera_extrinsic"][()])
                    cb = detect_cube_xy(obsr["front_rgb"][()], pf, vf)
                    cb_s = np.round(cb[:2], 4).tolist() if cb is not None else None
                    print(f"      t={r:3d}: p=({e[0]:+.4f},{e[1]:+.4f},{e[2]:+.4f}) yaw={e[5]:+.3f} v={spd[r]:.3f} cube={cb_s}")
                # Check pivot center from aiming arc (between grasp+10 and pk-10)
                if close_ts:
                    arc_p = eefs[close_ts[0] + 10 : pk - 10, :2]
                    arc_yaw = eefs[close_ts[0] + 10 : pk - 10, 5]
                    if len(arc_p) > 5:
                        # Solve circle center: (x - cx)^2 + (y - cy)^2 = R^2
                        A = np.column_stack([2 * arc_p[:, 0], 2 * arc_p[:, 1], np.ones(len(arc_p))])
                        b_vec = arc_p[:, 0] ** 2 + arc_p[:, 1] ** 2
                        sol, _, _, _ = np.linalg.lstsq(A, b_vec, rcond=None)
                        cx, cy = sol[0], sol[1]
                        rad = float(np.sqrt(max(0, sol[2] + cx**2 + cy**2)))
                        # Strike displacement vector
                        p_pre = eefs[pk - 5, :2]
                        p_post = eefs[min(len(idxs) - 1, pk + 8), :2]
                        d_vec = p_post - p_pre
                        stroke_len = float(np.linalg.norm(d_vec))
                        strike_dir = d_vec / (stroke_len + 1e-9)
                        print(f"    CUE ARC FIT: pivot≈({cx:+.4f},{cy:+.4f}), grip_radius≈{rad:.4f}m, stroke_len={stroke_len:.4f}m, strike_dir={np.round(strike_dir,3).tolist()} vs cube->target={np.round(dir_ct,3).tolist()}, cos={float(np.dot(strike_dir, dir_ct)):.4f}")

            if var in ("hook", "poke"):
                # Measure offset from TCP to cube when cube starts moving!
                c0 = cube0[:2]
                first_move = None
                for r in range(close_ts[0] if close_ts else 0, len(idxs), 5):
                    obsr = g[f"timestep_{idxs[r]}/obs"]
                    pf, vf = unproject_all(obsr["front_depth"][()][..., 0], K_f, obsr["front_camera_extrinsic"][()])
                    cb = detect_cube_xy(obsr["front_rgb"][()], pf, vf)
                    if cb is not None and np.linalg.norm(cb[:2] - c0) > 0.015:
                        first_move = (r, cb[:2], eefs[r])
                        break
                if first_move:
                    r_m, cb_m, e_m = first_move
                    vec_tc = cb_m - e_m[:2]
                    d_tc = float(np.linalg.norm(vec_tc))
                    u_tc = vec_tc / (d_tc + 1e-9)
                    print(f"    {var.upper()} FIRST CUBE MOVE at t={r_m}: tcp={np.round(e_m[:3],4).tolist()} yaw={e_m[5]:+.3f}, cube={np.round(cb_m,4).tolist()}, |tcp->cube|={d_tc:.4f}m, dir_tc={np.round(u_tc,3).tolist()} vs cube->targ={np.round(dir_ct,3).tolist()}, dot={float(np.dot(u_tc, dir_ct)):+.3f}")

            if var == "scoop":
                # Measure scoop contact with cube & ramp, and dump position relative to target
                # Find peak pitch (dump) and min z during scoop
                pitches = eefs[:, 4]
                t_dump = int(np.argmax(pitches))
                # Find loading phase (after lift at t~140, before lift at t~440/540)
                t_load_end = None
                for r in range(close_ts[0] + 50, len(idxs)):
                    if eefs[r, 2] < 0.06:
                        t_load_end = r
                if t_load_end:
                    e_l = eefs[t_load_end]
                    print(f"    SCOOP LOAD END t={t_load_end}: tcp={np.round(e_l[:3],4).tolist()} rpy={np.round(e_l[3:],3).tolist()} dist_to_cube0={float(np.linalg.norm(e_l[:2]-cube0[:2])):.4f}m")
                e_d = eefs[t_dump]
                d_dt = targ0[:2] - e_d[:2]
                print(f"    SCOOP DUMP PEAK t={t_dump}: tcp={np.round(e_d[:3],4).tolist()} rpy={np.round(e_d[3:],3).tolist()} vec(tcp->target)={np.round(d_dt,4).tolist()} dist={float(np.linalg.norm(d_dt)):.4f}m")
