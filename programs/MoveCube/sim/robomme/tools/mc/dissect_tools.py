#!/usr/bin/env python3
"""Measure exact tool geometries (handle -> shaft -> head/tip/pan) from wrist+front RGB-D in all 5 demos."""
from __future__ import annotations

import h5py
import numpy as np
from scipy.ndimage import label

H5_PATH = "<DEV_ROOT>/mc/demos/h5/record_dataset_MoveCube.h5"


def unproject_all(depth_mm, K, ext):
    H, W = depth_mm.shape
    vs, us = np.mgrid[0:H, 0:W]
    valid = (depth_mm > 50) & (depth_mm < 3000)
    z = depth_mm.astype(float) / 1000.0
    x_c = (us - K[0, 2]) * z / K[0, 0]
    y_c = (vs - K[1, 2]) * z / K[1, 1]
    pts_c = np.stack([x_c, y_c, z], axis=-1)
    R, t = ext[:3, :3], ext[:3, 3]
    pts_w = (pts_c - t[None, None, :]) @ R
    return pts_w, valid


def analyze_scene_tools(rgb, pts_w, valid, cam_name):
    # All non-table pixels with z in [0.006, 0.065] inside workspace
    r, g, b = rgb[..., 0].astype(float), rgb[..., 1].astype(float), rgb[..., 2].astype(float)
    z = pts_w[..., 2]
    # Exclude blue ramp (b > r + 25 & b > 100 & g > 85) and red cube (r > 130 & g < 70 & b < 70) and yellow ball
    is_ramp = (b > 110) & (b > r + 25) & (g > 85)
    is_cube = (r > 130) & (g < 70) & (b < 70)
    is_ball = (r > 140) & (g > 115) & (b < 90) & ((r - g) < 55)
    # Tool handles: teal pixels at low z (< 0.045)
    is_teal = valid & (r < 95) & (g > 90) & (b > 80) & ((g - r) > 25) & ((b - r) > 15) & ((b - g) < 25) & (z > 0.005) & (z < 0.042)
    # Salmon/peach heads (hook head, poke ball tip, scoop pan interior): warm reddish-orange/peach, not wood table
    # Wait: wood table has z ~ 0! So ANY pixel with z > 0.006 (and not ramp/cube/ball/cue) is a tool!
    # Let's segment connected components in 2D world grid (3mm cells) of all non-ramp, non-cube, non-ball points with z in [0.006, 0.055]!
    m_tool = valid & (~is_ramp) & (~is_cube) & (~is_ball) & (z > 0.006) & (z < 0.055) & (np.abs(pts_w[..., 0]) < 0.60) & (np.abs(pts_w[..., 1]) < 0.60)
    # Also mark teal handles and salmon pixels
    is_salmon = m_tool & (r > 140) & (g > 75) & (g < 175) & (b > 55) & (b < 160) & ((r - b) > 25)
    # Build 4mm world occupancy grid for tool components
    cell = 0.004
    x0, y0 = -0.60, -0.60
    N = int(round(1.20 / cell))
    grid = np.zeros((N, N), dtype=bool)
    teal_grid = np.zeros((N, N), dtype=bool)
    salm_grid = np.zeros((N, N), dtype=bool)
    pts_t = pts_w[m_tool]
    if len(pts_t) == 0:
        return []
    ix = np.clip(((pts_t[:, 0] - x0) / cell).astype(int), 0, N - 1)
    iy = np.clip(((pts_t[:, 1] - y0) / cell).astype(int), 0, N - 1)
    grid[ix, iy] = True
    pt_teal = pts_w[is_teal]
    if len(pt_teal):
        teal_grid[np.clip(((pt_teal[:, 0] - x0) / cell).astype(int), 0, N - 1),
                  np.clip(((pt_teal[:, 1] - y0) / cell).astype(int), 0, N - 1)] = True
    pt_salm = pts_w[is_salmon]
    if len(pt_salm):
        salm_grid[np.clip(((pt_salm[:, 0] - x0) / cell).astype(int), 0, N - 1),
                  np.clip(((pt_salm[:, 1] - y0) / cell).astype(int), 0, N - 1)] = True

    # Dilate slightly (1 cell = 4mm) to bridge thin rod gaps
    from scipy.ndimage import binary_dilation
    grid_d = binary_dilation(grid, iterations=1)
    lbl, n = label(grid_d)
    tools = []
    for k in range(1, n + 1):
        mk = (lbl == k) & grid
        if mk.sum() < 20:
            continue
        t_cells = mk & teal_grid
        if t_cells.sum() < 5:
            continue  # not a teal-handled tool (e.g. cue stick or stray rim)
        xs, ys = np.where(mk)
        xy = np.column_stack([x0 + (xs + 0.5) * cell, y0 + (ys + 0.5) * cell])
        txs, tys = np.where(t_cells)
        txy = np.column_stack([x0 + (txs + 0.5) * cell, y0 + (tys + 0.5) * cell])
        handle_c = txy.mean(axis=0)
        # Tool axis: from handle_c toward the farthest cells of the component!
        d_from_h = np.linalg.norm(xy - handle_c[None, :], axis=1)
        far_mask = d_from_h > np.percentile(d_from_h, 80)
        head_c = xy[far_mask].mean(axis=0)
        axis = head_c - handle_c
        axis_len = float(np.linalg.norm(axis))
        if axis_len < 0.04:
            continue
        u = axis / axis_len
        v = np.array([-u[1], u[0]])
        rel = xy - handle_c[None, :]
        along = rel @ u
        lat = rel @ v
        total_len = float(along.max() - along.min())
        # Head region: last 6cm along u
        head_m = along > (along.max() - 0.065)
        head_lat = lat[head_m]
        head_along = along[head_m]
        head_width = float(head_lat.max() - head_lat.min()) if len(head_lat) else 0.0
        head_lat_min, head_lat_max = (float(head_lat.min()), float(head_lat.max())) if len(head_lat) else (0.0, 0.0)
        head_area_cm2 = float(head_m.sum() * (cell * 100) ** 2)
        # Fill ratio in head bounding box
        head_span_a = max(0.01, float(head_along.max() - head_along.min()))
        head_bbox_cm2 = (head_span_a * 100) * (max(0.01, head_width) * 100)
        head_fill = head_area_cm2 / head_bbox_cm2 if head_bbox_cm2 > 0 else 0.0
        # Classify tool by geometry!
        # scoop: short total length (< 0.24m) and large solid head (width > 0.055m, area > 25cm2, fill > 0.45)
        # hook: wide head (width > 0.050m) with hollow/L-shape (fill < 0.55) or asymmetric head, longer rod
        # poke: narrow round tip (width < 0.048m)
        if head_width < 0.048:
            kind = "poke"
        elif head_area_cm2 > 22.0 and head_fill > 0.50 and total_len < 0.27:
            kind = "scoop"
        else:
            kind = "hook"
        tools.append({
            "kind": kind,
            "handle_xy": np.round(handle_c, 4).tolist(),
            "u": np.round(u, 3).tolist(),
            "yaw_u": round(float(np.arctan2(u[1], u[0])), 3),
            "tip_dist": round(float(along.max()), 4),
            "total_len": round(total_len, 4),
            "head_w": round(head_width, 4),
            "head_lat": [round(head_lat_min, 4), round(head_lat_max, 4)],
            "head_area_cm2": round(head_area_cm2, 1),
            "head_fill": round(head_fill, 2),
        })
    return tools


with h5py.File(H5_PATH, "r") as f:
    for epk in sorted(f.keys()):
        g = f[epk]
        var = g["setup/variant"][()].decode() if isinstance(g["setup/variant"][()], bytes) else str(g["setup/variant"][()])
        K_w = np.asarray(g["setup/wrist_camera_intrinsic"][()], dtype=float)
        K_f = np.asarray(g["setup/front_camera_intrinsic"][()], dtype=float)
        ts = sorted(int(k.split("_")[1]) for k in g.keys() if k.startswith("timestep_"))
        demo_ts = [i for i in ts if bool(g[f"timestep_{i}/info/is_video_demo"][()])]
        exec_ts = [i for i in ts if not bool(g[f"timestep_{i}/info/is_video_demo"][()])]
        print(f"\n=== {epk} ({var}) ===")
        for ph, idxs in [("DEMO", demo_ts), ("EXEC", exec_ts)]:
            obs0 = g[f"timestep_{idxs[0]}/obs"]
            pts_w, val_w = unproject_all(obs0["wrist_depth"][()][..., 0], K_w, obs0["wrist_camera_extrinsic"][()])
            tools_w = analyze_scene_tools(obs0["wrist_rgb"][()], pts_w, val_w, "wrist")
            pts_f, val_f = unproject_all(obs0["front_depth"][()][..., 0], K_f, obs0["front_camera_extrinsic"][()])
            tools_f = analyze_scene_tools(obs0["front_rgb"][()], pts_f, val_f, "front")
            print(f"  [{ph}] wrist tools ({len(tools_w)}):")
            for t in tools_w:
                print(f"    {t}")
            print(f"  [{ph}] front tools ({len(tools_f)}):")
            for t in tools_f:
                print(f"    {t}")
