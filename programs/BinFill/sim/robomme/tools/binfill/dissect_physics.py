"""Quantitative physics, belt geometry, velocity, color, and kinematics dissection for BinFill Plus demos."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy import ndimage

sys.path.insert(0, "<DEV_ROOT>/bf/code/sim/robomme")
from tasks import plus_geo as pg


def backproject_front(g_ts, K):
    rgb = np.asarray(g_ts["obs/front_rgb"][()])
    depth = np.asarray(g_ts["obs/front_depth"][()], dtype=np.float32)
    if depth.ndim == 3:
        depth = depth[..., 0]
    depth_m = depth * 0.001 if np.nanmedian(depth[depth > 0]) > 20 else depth
    ext = np.asarray(g_ts["obs/front_camera_extrinsic"][()], dtype=np.float64)
    # world->cam [R|t]
    R = ext[:3, :3]
    t = ext[:3, 3]
    H, W = depth_m.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    z = depth_m
    xc = (u - cx) * z / fx
    yc = (v - cy) * z / fy
    pts_c = np.stack([xc, yc, z], axis=-1)
    # p_c = R p_w + t => p_w = R^T (p_c - t)
    pts_w = np.einsum("ij,hwj->hwi", R.T, pts_c - t)
    valid = (z > 0.05) & (z < 3.0)
    return rgb, pts_w, valid


def rgb_to_hsv_vec(rgb_u8):
    r, g, b = rgb_u8[..., 0] / 255.0, rgb_u8[..., 1] / 255.0, rgb_u8[..., 2] / 255.0
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    d = mx - mn
    h = np.zeros_like(mx)
    m = d > 1e-6
    mr = m & (mx == r)
    mg = m & (mx == g) & ~mr
    mb = m & ~mr & ~mg
    h[mr] = (60.0 * ((g[mr] - b[mr]) / d[mr])) % 360.0
    h[mg] = 60.0 * ((b[mg] - r[mg]) / d[mg]) + 120.0
    h[mb] = 60.0 * ((r[mb] - g[mb]) / d[mb]) + 240.0
    s = np.where(mx > 1e-6, d / mx, 0.0)
    v = mx
    return h, s, v


def detect_cubes_above_surface(rgb, pts_w, valid, z_base, box_xy, h_lo=0.015, h_hi=0.065):
    x0, x1, y0, y1 = box_xy
    m = (
        valid
        & (pts_w[..., 0] >= x0) & (pts_w[..., 0] <= x1)
        & (pts_w[..., 1] >= y0) & (pts_w[..., 1] <= y1)
        & (pts_w[..., 2] >= z_base + h_lo) & (pts_w[..., 2] <= z_base + h_hi)
    )
    # Build 4mm grid
    cell = 0.004
    nx = int(np.ceil((x1 - x0) / cell))
    ny = int(np.ceil((y1 - y0) / cell))
    ix = np.clip(((pts_w[m, 0] - x0) / cell).astype(int), 0, nx - 1)
    iy = np.clip(((pts_w[m, 1] - y0) / cell).astype(int), 0, ny - 1)
    grid = np.zeros((nx, ny), dtype=bool)
    grid[ix, iy] = True
    # Erode slightly to separate touching cubes
    lbl, ncomp = ndimage.label(grid)
    cubes = []
    # Map pixels to grid cells
    px_ix = np.clip(((pts_w[..., 0] - x0) / cell).astype(int), 0, nx - 1)
    px_iy = np.clip(((pts_w[..., 1] - y0) / cell).astype(int), 0, ny - 1)
    for c in range(1, ncomp + 1):
        cm = (lbl == c)
        area_cm2 = cm.sum() * (cell * 100) ** 2
        if area_cm2 < 6.0 or area_cm2 > 60.0:
            continue
        pm = m & cm[px_ix, px_iy]
        if pm.sum() < 10:
            continue
        pw = pts_w[pm]
        # Top face pixels (within 10mm of 95th percentile z)
        z95 = np.percentile(pw[:, 2], 95)
        top_m = pw[:, 2] >= z95 - 0.010
        cols = rgb[pm][top_m]
        med_rgb = np.median(cols, axis=0)
        h, s, v = rgb_to_hsv_vec(med_rgb[None, :])
        xy = np.median(pw[top_m, :2], axis=0)
        cubes.append({
            "xy": xy, "z_top": float(z95), "area_cm2": float(area_cm2),
            "rgb": med_rgb.round(1).tolist(),
            "hsv": [round(float(h[0]), 1), round(float(s[0]), 2), round(float(v[0]), 2)],
        })
    return cubes


def main():
    h5_path = Path("<DEV_ROOT>/bf/demos/h5/record_dataset_BinFill.h5")
    with h5py.File(h5_path, "r") as f:
        for ep in sorted(f.keys()):
            g = f[ep]
            K = np.asarray(g["setup/front_camera_intrinsic"][()], dtype=np.float64)
            ts = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda s: int(s.split("_")[1]))
            n = len(ts)
            rgb0, pts0, val0 = backproject_front(g[ts[0]], K)

            print(f"\n==================== {ep} (n={n}) ====================")
            # Table height
            z_vals = pts0[val0, 2]
            hist, edges = np.histogram(z_vals, bins=200, range=(-0.05, 0.15))
            table_z = 0.5 * (edges[np.argmax(hist)] + edges[np.argmax(hist) + 1])
            print(f"Table z peak: {table_z:.4f} m")

            # Check for conveyor belt (large flat region at z ~ 0.010..0.025)
            belt_m = val0 & (pts0[..., 2] > table_z + 0.008) & (pts0[..., 2] < table_z + 0.025) & (pts0[..., 0] > -0.25) & (pts0[..., 0] < 0.35)
            belt_pts = pts0[belt_m]
            if len(belt_pts) > 3000:
                bx0, bx1 = np.percentile(belt_pts[:, 0], [1, 99])
                by0, by1 = np.percentile(belt_pts[:, 1], [1, 99])
                bz = np.median(belt_pts[:, 2])
                print(f"CONVEYOR BELT DETECTED: x=[{bx0:.4f}, {bx1:.4f}] (dx={bx1-bx0:.3f}m), y=[{by0:.4f}, {by1:.4f}] (dy={by1-by0:.3f}m), z={bz:.4f}m, n_px={len(belt_pts)}")
                # Measure cube velocities across belt from t=20 to t=600 every 5 steps
                tracks = []  # list of [(t, xy, hsv, rgb)]
                next_id = 0
                active = {}  # id -> last (t, xy, hsv, rgb)
                history = {}
                for t in range(0, min(n, 700), 5):
                    rgb_t, pts_t, val_t = backproject_front(g[ts[t]], K)
                    # Mask out robot crudely via plus_geo? Here just filter z <= bz + 0.055 and robot arm not above?
                    eef = np.asarray(g[ts[t]]["obs/eef_state"][()], dtype=float)
                    cubes = detect_cubes_above_surface(rgb_t, pts_t, val_t, bz, (bx0 - 0.02, bx1 + 0.02, by0 - 0.02, by1 + 0.02), h_lo=0.015, h_hi=0.050)
                    # Drop any cube close to low EEF
                    cubes = [c for c in cubes if np.linalg.norm(c["xy"] - eef[:2]) > 0.07 or eef[2] > 0.25]
                    used = set()
                    new_active = {}
                    for cid, (lt, lxy, lhsv, lrgb) in active.items():
                        if t - lt > 15:
                            continue
                        best_j, best_d = None, 0.05
                        for j, c in enumerate(cubes):
                            if j in used:
                                continue
                            # expect motion along +y or -y
                            d = np.linalg.norm(c["xy"] - lxy)
                            if d < best_d:
                                best_d, best_j = d, j
                        if best_j is not None:
                            used.add(best_j)
                            c = cubes[best_j]
                            new_active[cid] = (t, c["xy"], c["hsv"], c["rgb"])
                            history[cid].append((t, c["xy"], c["hsv"], c["rgb"]))
                    for j, c in enumerate(cubes):
                        if j not in used:
                            cid = next_id; next_id += 1
                            new_active[cid] = (t, c["xy"], c["hsv"], c["rgb"])
                            history[cid] = [(t, c["xy"], c["hsv"], c["rgb"])]
                    active = new_active

                # Analyze tracks with >= 5 observations
                vels = []
                color_hsvs = []
                for cid, hlist in history.items():
                    if len(hlist) < 5:
                        continue
                    t0_c, xy0, _, _ = hlist[0]
                    t1_c, xy1, _, _ = hlist[-1]
                    dt = t1_c - t0_c
                    if dt <= 0:
                        continue
                    vxy = (xy1 - xy0) / dt  # m/step
                    vels.append(vxy)
                    med_h = np.median([x[2][0] for x in hlist])
                    med_s = np.median([x[2][1] for x in hlist])
                    med_v = np.median([x[2][2] for x in hlist])
                    med_rgb = np.median([x[3] for x in hlist], axis=0)
                    color_hsvs.append((cid, len(hlist), t0_c, t1_c, xy0.round(3).tolist(), xy1.round(3).tolist(), round(med_h, 1), round(med_s, 2), round(med_v, 2), med_rgb.round(0).astype(int).tolist()))
                vels = np.array(vels)
                med_v = np.median(vels, axis=0)
                print(f"Tracked {len(vels)} cubes (>=5 obs): median vel = ({med_v[0]:.6f}, {med_v[1]:.6f}) m/step = ({med_v[0]*20:.4f}, {med_v[1]*20:.4f}) m/s")
                print(f"  vel std = ({vels[:,0].std():.6f}, {vels[:,1].std():.6f}) m/step, p10/p90 vy = {np.percentile(vels[:,1], [10, 90]).round(6)}")
                # Cluster hues
                print("Sample tracked cube colors (hue, sat, val, rgb, t0..t1, y0->y1):")
                for row in sorted(color_hsvs, key=lambda r: r[6]):
                    print(f"  id={row[0]:2d} n={row[1]:2d} t={row[2]:3d}..{row[3]:3d} y={row[4][1]:+.3f}->{row[5][1]:+.3f} x={row[4][0]:+.3f} H={row[6]:5.1f} S={row[7]:.2f} V={row[8]:.2f} RGB={row[9]}")
            else:
                print("NO conveyor belt (standard table)")
                # Check colors of cubes at t=200
                rgb2, pts2, val2 = backproject_front(g[ts[min(200, n-1)]], K)
                cubes = detect_cubes_above_surface(rgb2, pts2, val2, table_z, (-0.35, 0.25, -0.35, 0.35), h_lo=0.015, h_hi=0.045)
                for i, c in enumerate(cubes):
                    xy_s, zt, ar, hsv_c, rgb_c = c["xy"].round(3).tolist(), c["z_top"], c["area_cm2"], c["hsv"], c["rgb"]; print(f"  cube {i}: xy={xy_s} z_top={zt:.4f} area={ar:.1f} H={hsv_c[0]:5.1f} S={hsv_c[1]:.2f} V={hsv_c[2]:.2f} RGB={rgb_c}")

            # Analyze expert grasp trajectories around each grasp event
            eefs = np.array([np.asarray(g[k]["obs/eef_state"][()], dtype=float) for k in ts])
            grips = np.array([np.asarray(g[k]["obs/gripper_state"][()], dtype=float) for k in ts])
            w = grips[:, 0]
            closed = w < 0.030
            grasp_steps = [i for i in range(1, n) if closed[i] and not closed[i - 1]]
            rel_steps = [i for i in range(1, n) if (not closed[i]) and closed[i - 1]]
            print("\nExpert grasp & release kinematics:")
            for gi in grasp_steps[:-1]:  # exclude button press close
                pre = eefs[max(0, gi - 15):gi + 1]
                post = eefs[gi:min(n, gi + 25)]
                # horizontal velocity during last 10 steps before grasp
                v_pre = (eefs[gi, :2] - eefs[max(0, gi - 10), :2]) / max(1, min(10, gi))
                print(f"  grasp t={gi:4d}: xy={eefs[gi,:2].round(3).tolist()} z={eefs[gi,2]:.4f} z_min_around={eefs[max(0,gi-5):min(n,gi+15),2].min():.4f} v_xy_pre10=({v_pre[0]:+.4f},{v_pre[1]:+.4f})m/step w_after10={w[min(n-1,gi+10)]:.4f}")
            for ri in rel_steps:
                print(f"  release t={ri:4d}: xy={eefs[ri,:2].round(3).tolist()} z={eefs[ri,2]:.4f} z_before5={eefs[max(0,ri-5),2]:.4f} xy_after15={eefs[min(n-1,ri+15),:2].round(3).tolist()} z_after15={eefs[min(n-1,ri+15),2]:.4f}")

            # Analyze bin & button depth profiles at t=0
            sc0 = pg.detect(pg.frame_from_h5(g[ts[0]], "front", 0))
            print("\nBin & Button depth profiles at t=0:")
            for ob in sc0.objects:
                if ob.kind == "large":
                    continue
                cx, cy = ob.xy
                # Check center hole (within 2cm of xy) vs rim (2cm..5.5cm of xy)
                d_xy = np.hypot(pts0[..., 0] - cx, pts0[..., 1] - cy)
                m_in = val0 & (d_xy < 0.020)
                m_rim = val0 & (d_xy >= 0.025) & (d_xy <= 0.055)
                z_in = float(np.median(pts0[m_in, 2])) if m_in.any() else -1.0
                z_rim = float(np.percentile(pts0[m_rim, 2], 90)) if m_rim.any() else -1.0
                rgb_in = np.median(rgb0[m_in], axis=0).round(0).astype(int).tolist() if m_in.any() else []
                rgb_rim = np.median(rgb0[m_rim], axis=0).round(0).astype(int).tolist() if m_rim.any() else []
                print(f"  obj id={ob.id} xy=({cx:+.3f},{cy:+.3f}) top={ob.top:.4f} area={ob.area*1e4:5.1f}cm2 | z_in={z_in:.4f} z_rim={z_rim:.4f} (rim-in={z_rim-z_in:+.4f}) | rgb_in={rgb_in} rgb_rim={rgb_rim}")

if __name__ == "__main__":
    main()
