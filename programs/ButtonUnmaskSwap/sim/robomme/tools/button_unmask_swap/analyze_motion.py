#!/usr/bin/env python3
"""Fast every-frame (20 Hz) container & occluder motion analysis across all 3 Plus demos."""
import sys, time
from pathlib import Path
import h5py
import numpy as np
from scipy import ndimage

sys.path.insert(0, "<DEV_ROOT>/bus/code/sim/robomme")
from tasks import plus_geo as pg

H5_PATH = Path("<DEV_ROOT>/bus/demos/h5/record_dataset_ButtonUnmaskSwap.h5")


def fast_containers_and_tall(depth_mm, ext, K, q, eef, finger, table_z=0.0):
    """Fast (~3-5 ms) container + tall occluder detector from one RGB-D view."""
    world = pg.backproject(depth_mm, ext, K); valid = (depth_mm > 50) & (depth_mm < 5000) & np.isfinite(world[..., 2])
    rmask = pg.robot_mask(world, q, eef=eef, finger=finger, margin=0.015)
    ok = valid & (~rmask)
    x = world[..., 0]
    y = world[..., 1]
    z = world[..., 2] - table_z
    in_ws = ok & (x >= -0.44) & (x <= 0.30) & (y >= -0.40) & (y <= 0.40)
    # Tall occluder: z > 0.14 (higher than table containers, excluding lifted container near eef)
    tall_px = in_ws & (z > 0.14) & (x > 0.14)
    tall_xy = None
    if int(tall_px.sum()) > 15:
        tall_xy = (float(np.median(x[tall_px])), float(np.median(y[tall_px])),
                   float(np.min(y[tall_px])), float(np.max(y[tall_px])))
    # Container tops: z in [0.045, 0.105] (containers have top ~0.072m, buttons/cubes ~0.033m!)
    # Project onto 4mm grid
    cell = 0.004
    x0, y0 = -0.44, -0.40
    nx, ny = int(round(0.70 / cell)), int(round(0.80 / cell))
    c_px = in_ws & (z >= 0.045) & (z <= 0.105) & (x < 0.18)
    if not np.any(c_px):
        return [], tall_xy
    ix = np.clip(((x[c_px] - x0) / cell).astype(int), 0, nx - 1)
    iy = np.clip(((y[c_px] - y0) / cell).astype(int), 0, ny - 1)
    grid = np.zeros((nx, ny), dtype=bool)
    grid[ix, iy] = True
    # Fill 1-cell aliasing gaps only (closing with 3x3 cross)
    grid = ndimage.binary_closing(grid, structure=ndimage.generate_binary_structure(2, 1))
    # Erode slightly? Check raw 8-connected components first
    lab, n = ndimage.label(grid)
    objs = []
    for k in range(1, n + 1):
        m = lab == k
        cnt = int(m.sum())
        area_cm2 = cnt * (cell * 100) ** 2
        if area_cm2 < 8.0:
            continue
        xs, ys = np.where(m)
        cx = x0 + (xs.mean() + 0.5) * cell
        cy = y0 + (ys.mean() + 0.5) * cell
        objs.append((cx, cy, area_cm2))
    return objs, tall_xy


def main():
    with h5py.File(H5_PATH, "r") as f:
        for epk in sorted(f.keys()):
            g = f[epk]
            diff = g["setup"]["difficulty"][()]
            if isinstance(diff, bytes): diff = diff.decode()
            K = g["setup"]["front_camera_intrinsic"][()].astype(float)
            Kw = g["setup"]["wrist_camera_intrinsic"][()].astype(float)
            ts = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda x: int(x.split("_")[1]))
            T = len(ts)
            t0 = time.time()
            # Measure table_z from t=0
            st0 = g[ts[0]]
            fr0 = pg.frame_from_h5(st0, "front", 0)
            sc0 = pg.detect(fr0)
            tz = float(sc0.plane[2]) if sc0.plane is not None else 0.0

            counts_f, counts_m = [], []
            min_dists = []
            max_step_disp = 0.0
            prev_pts = None
            tall_ys = []
            # Also trace ep2 target motion right before pickup!
            ep2_log = []
            for t, tk in enumerate(ts):
                st = g[tk]
                obs = st["obs"]
                q = obs["joint_state"][()].astype(float)
                eef = obs["eef_state"][()].astype(float)[:3]
                finger = float(np.mean(obs["gripper_state"][()]))
                fd = obs["front_depth"][()].squeeze().astype(float)
                fe = obs["front_camera_extrinsic"][()].astype(float)
                objs_f, tall = fast_containers_and_tall(fd, fe, K, q, eef, finger, tz)
                # Merge with wrist when z > 0.14
                objs_m = list(objs_f)
                if eef[2] > 0.14:
                    wd = obs["wrist_depth"][()].squeeze().astype(float)
                    we = obs["wrist_camera_extrinsic"][()].astype(float)
                    objs_w, _ = fast_containers_and_tall(wd, we, Kw, q, eef, finger, tz)
                    for wx, wy, wa in objs_w:
                        if all((wx - fx)**2 + (wy - fy)**2 > 0.035**2 for fx, fy, _ in objs_m):
                            objs_m.append((wx, wy, wa))
                if t >= 10:
                    counts_f.append(len(objs_f))
                    counts_m.append(len(objs_m))
                    if len(objs_m) >= 2:
                        P = np.array([[o[0], o[1]] for o in objs_m])
                        D = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=-1)
                        np.fill_diagonal(D, 9.9)
                        min_dists.append(float(np.min(D)))
                    if prev_pts is not None and len(objs_m) > 0 and len(prev_pts) > 0:
                        P = np.array([[o[0], o[1]] for o in objs_m])
                        d = np.min(np.linalg.norm(P[:, None, :] - prev_pts[None, :, :], axis=-1), axis=1)
                        v = d[d < 0.04]
                        if len(v):
                            max_step_disp = max(max_step_disp, float(np.max(v)))
                    prev_pts = np.array([[o[0], o[1]] for o in objs_m]) if objs_m else None
                if tall is not None:
                    tall_ys.append((t, tall[0], tall[1], tall[2], tall[3]))
                if epk == "episode_2" and t in range(300, 385, 4):
                    # print nearest container to (-0.026, -0.233)
                    best = min(objs_m, key=lambda o: (o[0]+0.026)**2 + (o[1]+0.233)**2) if objs_m else (np.nan, np.nan, 0)
                    ep2_log.append((t, eef[0], eef[1], eef[2], best[0], best[1], best[2]))
            dt = time.time() - t0
            print(f"{epk} ({diff}, T={T}): processed in {dt:.2f}s ({dt/T*1000:.1f} ms/frame)")
            print(f"  containers front: min={min(counts_f)} med={np.median(counts_f):.1f} max={max(counts_f)} | "
                  f"merged: min={min(counts_m)} med={np.median(counts_m):.1f} max={max(counts_m)}")
            print(f"  min pairwise dist: min={min(min_dists):.3f}m p05={np.percentile(min_dists,5):.3f}m med={np.median(min_dists):.3f}m | max 1-step disp={max_step_disp:.4f}m")
            if tall_ys:
                ty = np.array(tall_ys)
                print(f"  tall occluder: x_med={np.median(ty[:,1]):.3f} y_range=[{ty[:,2].min():+.3f},{ty[:,2].max():+.3f}] width_y={np.median(ty[:,4]-ty[:,3]):.3f}m")
            if ep2_log:
                print("  ep2 green container approach (t, eef_x, eef_y, eef_z -> cont_x, cont_y, area):")
                for row in ep2_log:
                    print(f"    t={row[0]:3d}: eef=({row[1]:+.3f},{row[2]:+.3f},{row[3]:.3f}) -> cont=({row[4]:+.3f},{row[5]:+.3f}) area={row[6]:.1f}cm2")

if __name__ == "__main__":
    main()
