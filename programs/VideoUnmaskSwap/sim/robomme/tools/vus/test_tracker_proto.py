#!/usr/bin/env python3
"""Prototype fast fused front+wrist height-map tracker on all 3 VideoUnmaskSwap Plus demos (full & 512-sampled)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import h5py
import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from tasks import plus_geo as pg

H5_PATH = Path("<DEV_ROOT>/vus/demos/h5/record_dataset_VideoUnmaskSwap.h5")


def backproject_world(depth_mm, extrinsic, K=None):
    """Return (H, W, 3) world coordinates and valid mask."""
    d = np.asarray(depth_mm, dtype=np.float32).squeeze()
    if d.max() > 20.0:
        z = d / 1000.0
    else:
        z = d
    H, W = z.shape
    if K is None:
        fx = fy = W / 2.0
        cx = cy = W / 2.0
    else:
        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    valid = (z > 0.05) & (z < 2.5)
    v, u = np.nonzero(valid)
    zv = z[v, u]
    xc = (u - cx) * zv / fx
    yc = (v - cy) * zv / fy
    Pc = np.stack([xc, yc, zv], axis=-1)  # (N, 3)
    R = extrinsic[:3, :3].astype(np.float32)
    t = extrinsic[:3, 3].astype(np.float32)
    Pw = (Pc - t) @ R  # R^T (Pc - t)
    return Pw


def detect_containers_fused(front_d, front_ext, wrist_d, wrist_ext, K_f, K_w,
                            table_z=0.0, h_lo=0.045, h_hi=0.105,
                            tall_boxes=(), expected_n=None, cell=0.004,
                            x_range=(-0.38, 0.32), y_range=(-0.38, 0.38)):
    """Fast fused front+wrist tabletop container detector on a 4mm height grid."""
    nx = int(round((x_range[1] - x_range[0]) / cell))
    ny = int(round((y_range[1] - y_range[0]) / cell))
    hmap = np.full((nx, ny), -1.0, dtype=np.float32)
    occ_tall = np.zeros((nx, ny), dtype=bool)

    pts_list = []
    if front_d is not None and front_ext is not None:
        pts_list.append(backproject_world(front_d, front_ext, K_f))
    if wrist_d is not None and wrist_ext is not None:
        pts_list.append(backproject_world(wrist_d, wrist_ext, K_w))
    if not pts_list:
        return []
    P = np.concatenate(pts_list, axis=0)
    h = P[:, 2] - table_z
    in_xy = (P[:, 0] >= x_range[0]) & (P[:, 0] < x_range[1]) & (P[:, 1] >= y_range[0]) & (P[:, 1] < y_range[1])
    P = P[in_xy]
    h = h[in_xy]
    ix = ((P[:, 0] - x_range[0]) / cell).astype(np.int32)
    iy = ((P[:, 1] - y_range[0]) / cell).astype(np.int32)

    # Mark tall cells (> 0.12 m, e.g. robot or occluder pillar) and container-top cells
    # Note: keep h in [h_lo, h_hi] for container tops; exclude tall_boxes xy footprints!
    mask_c = (h >= h_lo) & (h <= h_hi)
    if np.any(mask_c):
        np.maximum.at(hmap, (ix[mask_c], iy[mask_c]), h[mask_c])

    # Mask out tall static boxes (pillars)
    for (tx, ty, rad) in tall_boxes:
        gx = x_range[0] + (np.arange(nx) + 0.5) * cell
        gy = y_range[0] + (np.arange(ny) + 0.5) * cell
        d2 = (gx[:, None] - tx) ** 2 + (gy[None, :] - ty) ** 2
        hmap[d2 <= rad * rad] = -1.0

    # Fill tiny 1-cell aliasing gaps in height map
    bw = hmap >= h_lo
    bw = ndimage.binary_closing(bw, iterations=1)
    # Remove very small noise (< 12 cells ~ 1.9 cm^2)
    lbl, ncomp = ndimage.label(bw)
    dets = []
    # Expected container top area ~ 30-50 cm^2 (~200-350 cells at 4mm), min ~ 40 cells
    for cid in range(1, ncomp + 1):
        xs, ys = np.nonzero(lbl == cid)
        area_cells = len(xs)
        if area_cells < 30:
            continue
        # If component is huge (2+ touching containers, > 420 cells or elongated > 0.105m), split via distance transform peaks
        wx = x_range[0] + (xs + 0.5) * cell
        wy = y_range[0] + (ys + 0.5) * cell
        span = max(wx.max() - wx.min(), wy.max() - wy.min())
        if area_cells > 420 or span > 0.105:
            comp_mask = (lbl == cid)
            dist = ndimage.distance_transform_edt(comp_mask)
            # Find local maxima separated by at least 12 cells (4.8 cm)
            loc_max = (dist == ndimage.maximum_filter(dist, size=13)) & (dist >= 3.5)
            px, py = np.nonzero(loc_max)
            if len(px) >= 2:
                # Assign each cell to nearest peak
                c_pts = np.stack([xs, ys], axis=-1)[:, None, :]
                p_pts = np.stack([px, py], axis=-1)[None, :, :]
                nearest = np.argmin(np.sum((c_pts - p_pts) ** 2, axis=-1), axis=-1)
                for k in range(len(px)):
                    sel = nearest == k
                    if sel.sum() >= 25:
                        dets.append((float(wx[sel].mean()), float(wy[sel].mean()), int(sel.sum())))
                continue
        dets.append((float(wx.mean()), float(wy.mean()), area_cells))
    return dets


def run_demo_tracking(g, ep_name, sample_512=False):
    ts = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda x: int(x.split("_")[1]))
    n = len(ts)
    demo_flags = np.array([int(g[f"timestep_{t}/info/is_video_demo"][()]) for t in range(n)])
    n_vid = int((demo_flags == 1).sum())
    K_f = np.asarray(g["setup/front_camera_intrinsic"][()], dtype=float)
    K_w = np.asarray(g["setup/wrist_camera_intrinsic"][()], dtype=float)

    t0_wall = time.time()
    # Select video frame indices
    if sample_512 and n_vid > 512:
        vid_idx = np.linspace(0, n_vid - 1, 512).round().astype(int).tolist()
    else:
        vid_idx = list(range(n_vid))

    # 1. Find unmask frame (highest count of low objects ~0.03m, before containers ~0.07m)
    unmask_t = None
    cover_i = None
    tall_boxes = []
    cubes = []
    for i, t in enumerate(vid_idx):
        fr_f = pg.frame_from_h5(g[f"timestep_{t}"], "front", t)
        fr_w = pg.frame_from_h5(g[f"timestep_{t}"], "wrist", t)
        sc_m = pg.detect_views([fr_f, fr_w], merge_dist=0.03)
        if not sc_m.objects:
            continue
        med_top = float(np.median([o.top for o in sc_m.objects]))
        if 0.015 < med_top < 0.050:
            unmask_t = t
            cubes = sc_m.objects
            # record any tall dropped objects
            for d in sc_m.dropped:
                if d.kind == "tall":
                    tall_boxes.append((float(d.xy[0]), float(d.xy[1]), max(d.length, d.width) * 0.6 + 0.015))
        elif med_top >= 0.055 and unmask_t is not None:
            cover_i = i
            break

    # Deduplicate tall_boxes
    uniq_tall = []
    for tb in tall_boxes:
        if all(np.hypot(tb[0] - u[0], tb[1] - u[1]) > 0.05 for u in uniq_tall):
            uniq_tall.append(tb)
    tall_boxes = uniq_tall

    # Re-read unmask frame cleanly (use frame midway through unmask window for clean static cubes)
    # Initialize tracks from cubes!
    n_obj = len(cubes)
    tracks = {}
    for idx, c in enumerate(cubes):
        tracks[idx] = {
            "color": c.colour["name"],
            "rgb": c.colour["rgb"],
            "xy": np.array(c.xy, dtype=float),
            "vel": np.zeros(2, dtype=float),
            "unseen": 0,
            "max_unseen": 0,
            "max_jump": 0.0,
            "min_margin": 999.0,
        }

    # 2. Track through conditioning video (from cover_i to end of vid_idx) + execution frames (n_vid..825)
    # Note: track with dt awareness (src_index delta!)
    seq = [(t, True) for t in vid_idx[cover_i:]] + [(t, False) for t in range(n_vid, min(830, n))]
    prev_t = unmask_t
    n_ambig = 0
    n_unmatched = 0
    min_pair_dist = 999.0

    for t, is_vid in seq:
        dt = max(1, t - prev_t)
        prev_t = t
        o = g[f"timestep_{t}/obs"]
        fd = o["front_depth"][()]
        fe = o["front_camera_extrinsic"][()]
        wd = o["wrist_depth"][()]
        we = o["wrist_camera_extrinsic"][()]
        # Mask out low robot hand? During video z=0.200 (>0.105!), during exec z=0.521 (>0.105!). So h_hi=0.105 naturally excludes the robot!
        dets = detect_containers_fused(fd, fe, wd, we, K_f, K_w, tall_boxes=tall_boxes, expected_n=n_obj)
        det_xy = np.array([[d[0], d[1]] for d in dets], dtype=float) if dets else np.zeros((0, 2))

        # Predict track positions with damped constant velocity
        tids = list(tracks.keys())
        preds = np.array([tracks[k]["xy"] + tracks[k]["vel"] * min(dt, 4) for k in tids])

        # Track pairwise distance check
        if len(preds) >= 2:
            dm = np.linalg.norm(preds[:, None] - preds[None, :], axis=-1)
            np.fill_diagonal(dm, 999.0)
            min_pair_dist = min(min_pair_dist, float(dm.min()))

        if len(det_xy) == 0:
            for k in tids:
                tracks[k]["unseen"] += 1
                tracks[k]["max_unseen"] = max(tracks[k]["max_unseen"], tracks[k]["unseen"])
            continue

        # Hungarian assignment with velocity-predicted position
        cost = np.linalg.norm(preds[:, None] - det_xy[None, :], axis=-1)
        # Gate per track: base 0.032 + 0.008 * dt + 0.006 * unseen
        BIG = 1e6
        gated_cost = cost.copy()
        for r, k in enumerate(tids):
            gate = min(0.085, 0.028 + 0.007 * dt + 0.006 * tracks[k]["unseen"])
            gated_cost[r, cost[r] > gate] = BIG

        row_ind, col_ind = linear_sum_assignment(gated_cost)
        matched = set()
        for r, c in zip(row_ind, col_ind):
            k = tids[r]
            if gated_cost[r, c] < BIG:
                new_xy = det_xy[c]
                jump = float(np.linalg.norm(new_xy - tracks[k]["xy"]))
                # Compute assignment margin (2nd best det for this track minus best)
                if len(det_xy) >= 2:
                    row_sorted = np.sort(cost[r])
                    margin = float(row_sorted[1] - row_sorted[0])
                    tracks[k]["min_margin"] = min(tracks[k]["min_margin"], margin)
                    if margin < 0.015:
                        n_ambig += 1
                # Update velocity smoothly
                inst_vel = (new_xy - tracks[k]["xy"]) / float(dt)
                if tracks[k]["unseen"] == 0:
                    tracks[k]["vel"] = 0.55 * tracks[k]["vel"] + 0.45 * inst_vel
                else:
                    tracks[k]["vel"] = 0.3 * tracks[k]["vel"] + 0.7 * inst_vel
                # Clamp velocity magnitude (max ~0.012 m/step = 0.24 m/s)
                vnorm = float(np.linalg.norm(tracks[k]["vel"]))
                if vnorm > 0.012:
                    tracks[k]["vel"] *= 0.012 / vnorm
                tracks[k]["xy"] = new_xy
                tracks[k]["unseen"] = 0
                tracks[k]["max_jump"] = max(tracks[k]["max_jump"], jump)
                matched.add(k)
        for k in tids:
            if k not in matched:
                tracks[k]["xy"] = tracks[k]["xy"] + tracks[k]["vel"] * min(dt, 2)
                tracks[k]["vel"] *= 0.85
                tracks[k]["unseen"] += 1
                tracks[k]["max_unseen"] = max(tracks[k]["max_unseen"], tracks[k]["unseen"])
                n_unmatched += 1

    dt_wall = time.time() - t0_wall

    # 3. Compare tracked final positions at t=825 against ACTUAL expert pick XY positions!
    # Extract expert pick positions from subgoals
    prev_sg = None
    sg_runs = []
    s0 = n_vid
    for t in range(n_vid, n):
        sg = g[f"timestep_{t}/info/simple_subgoal"][()]
        if isinstance(sg, bytes): sg = sg.decode("utf-8", "replace")
        if sg != prev_sg:
            if prev_sg is not None:
                sg_runs.append((prev_sg, s0, t - 1))
            prev_sg, s0 = sg, t
    sg_runs.append((prev_sg, s0, n - 1))

    mode_str = "512-SAMPLED" if sample_512 else "FULL-756"
    print(f"\n[{ep_name} | {mode_str}] wall={dt_wall:.2f}s n_obj={n_obj} unmask_t={unmask_t} cover_t={vid_idx[cover_i]} tall={len(tall_boxes)} min_pair={min_pair_dist:.3f}m ambig={n_ambig} unmatched={n_unmatched}")
    all_ok = True
    for sg, a, b in sg_runs:
        if not sg.startswith("pick up"):
            continue
        # find minZ EEF xy in this pick
        ees = np.stack([g[f"timestep_{t}/obs/eef_state"][()] for t in range(a, b + 1)])
        im = int(np.argmin(ees[:, 2]))
        pick_xy = ees[im, :2]
        # find nearest tracked object
        best_k = min(tracks.keys(), key=lambda k: float(np.linalg.norm(tracks[k]["xy"] - pick_xy)))
        dist = float(np.linalg.norm(tracks[best_k]["xy"] - pick_xy))
        tr_col = tracks[best_k]["color"]
        # check if expected color in subgoal
        want_col = next((c for c in ("red", "green", "blue", "yellow", "purple", "white", "black", "orange") if c in sg), "?")
        ok = (tr_col == want_col) and (dist < 0.030)
        if not ok:
            all_ok = False
        print(f"  pick {want_col:6s} expert_xy=({pick_xy[0]:+.3f},{pick_xy[1]:+.3f}) -> track#{best_k} col={tr_col:6s} dist={dist*1000:5.1f}mm max_unseen={tracks[best_k]['max_unseen']} min_margin={tracks[best_k]['min_margin']*1000:4.1f}mm | {'OK' if ok else 'FAIL!!!'}")
    print(f"  ==> RESULT: {'ALL MATCH!' if all_ok else 'MISMATCH!'}")


def main():
    with h5py.File(H5_PATH, "r") as f:
        for ek in sorted(f.keys()):
            run_demo_tracking(f[ek], ek, sample_512=False)
            run_demo_tracking(f[ek], ek, sample_512=True)


if __name__ == "__main__":
    main()
