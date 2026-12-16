#!/usr/bin/env python3
"""Test improved occlusion-aware, count-conserving multi-view tracker on all 3 Plus demos at 756, 512, 384, 256 frames."""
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


def backproject_fast(depth_mm, extrinsic, K=None):
    d = np.asarray(depth_mm, dtype=np.float32).squeeze()
    z = d * 0.001 if d.max() > 20.0 else d
    H, W = z.shape
    if K is None:
        fx = fy = W * 0.5
        cx = cy = W * 0.5
    else:
        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    valid = (z > 0.05) & (z < 2.5)
    v, u = np.nonzero(valid)
    zv = z[v, u]
    Pc = np.empty((len(zv), 3), dtype=np.float32)
    Pc[:, 0] = (u - cx) * zv / fx
    Pc[:, 1] = (v - cy) * zv / fy
    Pc[:, 2] = zv
    R = extrinsic[:3, :3].astype(np.float32)
    t = extrinsic[:3, 3].astype(np.float32)
    return (Pc - t) @ R


def build_height_grid(front_d, front_ext, wrist_d, wrist_ext, K_f, K_w,
                      table_z=0.0, h_lo=0.042, h_hi=0.105,
                      tall_boxes=(), cell=0.004,
                      x_range=(-0.38, 0.32), y_range=(-0.38, 0.38)):
    nx = int(round((x_range[1] - x_range[0]) / cell))
    ny = int(round((y_range[1] - y_range[0]) / cell))
    hmap = np.full((nx, ny), -1.0, dtype=np.float32)
    pts_list = []
    if front_d is not None and front_ext is not None:
        pts_list.append(backproject_fast(front_d, front_ext, K_f))
    if wrist_d is not None and wrist_ext is not None:
        pts_list.append(backproject_fast(wrist_d, wrist_ext, K_w))
    if not pts_list:
        return hmap
    P = np.concatenate(pts_list, axis=0)
    h = P[:, 2] - table_z
    m = (P[:, 0] >= x_range[0]) & (P[:, 0] < x_range[1]) & (P[:, 1] >= y_range[0]) & (P[:, 1] < y_range[1]) & (h >= h_lo) & (h <= h_hi)
    if np.any(m):
        ix = ((P[m, 0] - x_range[0]) / cell).astype(np.int32)
        iy = ((P[m, 1] - y_range[0]) / cell).astype(np.int32)
        np.maximum.at(hmap, (ix, iy), h[m])
    for (tx, ty, rad) in tall_boxes:
        gx = x_range[0] + (np.arange(nx) + 0.5) * cell
        gy = y_range[0] + (np.arange(ny) + 0.5) * cell
        hmap[(gx[:, None] - tx) ** 2 + (gy[None, :] - ty) ** 2 <= rad * rad] = -1.0
    return hmap


def extract_dets_from_grid(hmap, h_lo=0.042, single_area=200.0, preds=None, cell=0.004,
                           x_range=(-0.38, 0.32), y_range=(-0.38, 0.38)):
    bw = ndimage.binary_closing(hmap >= h_lo, iterations=1)
    lbl, ncomp = ndimage.label(bw)
    dets = []
    for cid in range(1, ncomp + 1):
        xs, ys = np.nonzero(lbl == cid)
        area = len(xs)
        if area < 25:
            continue
        wx = x_range[0] + (xs + 0.5) * cell
        wy = y_range[0] + (ys + 0.5) * cell
        span = max(wx.max() - wx.min(), wy.max() - wy.min())
        # Check how many predicted tracks fall near this component's cells
        inside_preds = []
        if preds is not None and len(preds) > 0:
            for pi, p in enumerate(preds):
                dmin = float(np.min(np.hypot(wx - p[0], wy - p[1])))
                if dmin < 0.032:
                    inside_preds.append(p)
        need_split = (area > single_area * 1.45) or (span > 0.098) or (len(inside_preds) >= 2 and area > single_area * 1.15)
        if need_split:
            k_target = max(2, len(inside_preds)) if len(inside_preds) >= 2 else max(2, int(round(area / single_area)))
            # Initialize k-means with inside_preds if count matches, else EDT peaks
            pts = np.stack([wx, wy], axis=-1)
            if len(inside_preds) >= 2:
                centers = np.array(inside_preds, dtype=float)
            else:
                comp_mask = (lbl == cid)
                dist = ndimage.distance_transform_edt(comp_mask)
                loc = (dist == ndimage.maximum_filter(dist, size=11)) & (dist >= 2.5)
                px, py = np.nonzero(loc)
                if len(px) >= 2:
                    order = np.argsort(-dist[px, py])[:k_target]
                    centers = np.stack([x_range[0] + (px[order] + 0.5) * cell,
                                        y_range[0] + (py[order] + 0.5) * cell], axis=-1)
                else:
                    # PCA split along major axis
                    c0 = pts.mean(axis=0)
                    _, _, vt = np.linalg.svd(pts - c0, full_matrices=False)
                    d0 = vt[0] * (span * 0.25)
                    centers = np.array([c0 - d0, c0 + d0])
            # Run 6 iterations of Lloyd k-means (clamped to component)
            for _ in range(6):
                dm = np.linalg.norm(pts[:, None, :] - centers[None, :, :], axis=-1)
                assign = np.argmin(dm, axis=1)
                for j in range(len(centers)):
                    sel = assign == j
                    if sel.sum() >= 15:
                        centers[j] = pts[sel].mean(axis=0)
            dm = np.linalg.norm(pts[:, None, :] - centers[None, :, :], axis=-1)
            assign = np.argmin(dm, axis=1)
            for j in range(len(centers)):
                sel = assign == j
                if sel.sum() >= 20:
                    dets.append((float(pts[sel, 0].mean()), float(pts[sel, 1].mean()), int(sel.sum())))
            continue
        dets.append((float(wx.mean()), float(wy.mean()), area))
    return dets


def run_demo(g, ep_name, n_sample=None):
    ts = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda x: int(x.split("_")[1]))
    n = len(ts)
    demo_flags = np.array([int(g[f"timestep_{t}/info/is_video_demo"][()]) for t in range(n)])
    n_vid = int((demo_flags == 1).sum())
    K_f = np.asarray(g["setup/front_camera_intrinsic"][()], dtype=float)
    K_w = np.asarray(g["setup/wrist_camera_intrinsic"][()], dtype=float)

    t0_wall = time.time()
    if n_sample is not None and n_vid > n_sample:
        vid_idx = np.linspace(0, n_vid - 1, n_sample).round().astype(int).tolist()
    else:
        vid_idx = list(range(n_vid))

    # Fast unmask & cover finder: probe every 8th frame first, then refine
    def probe_med_top(t):
        fr_f = pg.frame_from_h5(g[f"timestep_{t}"], "front", t)
        fr_w = pg.frame_from_h5(g[f"timestep_{t}"], "wrist", t)
        sc = pg.detect_views([fr_f, fr_w], merge_dist=0.03)
        med = float(np.median([o.top for o in sc.objects])) if sc.objects else 0.0
        return sc, med

    # Scan early frames sparsely to find unmask (0.015 < med < 0.05) and cover (>= 0.055)
    unmask_i = None
    cover_i = None
    unmask_sc = None
    for i in range(0, min(len(vid_idx), 120), 4):
        sc, med = probe_med_top(vid_idx[i])
        if 0.015 < med < 0.050:
            unmask_i = i
            unmask_sc = sc
        elif med >= 0.055 and unmask_i is not None:
            cover_i = i
            break
    # Refine exact boundary between unmask_i and cover_i
    for i in range(unmask_i + 1, cover_i + 1):
        sc, med = probe_med_top(vid_idx[i])
        if 0.015 < med < 0.050:
            unmask_i = i
            unmask_sc = sc
        elif med >= 0.055:
            cover_i = i
            break

    unmask_t = vid_idx[unmask_i]
    cubes = unmask_sc.objects
    tall_boxes = []
    for d in unmask_sc.dropped:
        if d.kind == "tall":
            tb = (float(d.xy[0]), float(d.xy[1]), max(d.length, d.width) * 0.6 + 0.015)
            if all(np.hypot(tb[0] - u[0], tb[1] - u[1]) > 0.05 for u in tall_boxes):
                tall_boxes.append(tb)

    # Measure container height and single area from cover frame + reset frame
    o_cov = g[f"timestep_{vid_idx[cover_i]}/obs"]
    sc_cov = pg.detect_views([pg.frame_from_h5(g[f"timestep_{vid_idx[cover_i]}"], "front", vid_idx[cover_i]),
                              pg.frame_from_h5(g[f"timestep_{vid_idx[cover_i]}"], "wrist", vid_idx[cover_i])], merge_dist=0.03)
    cont_top = float(np.median([o.top for o in sc_cov.objects])) if sc_cov.objects else 0.072
    h_lo = max(0.038, cont_top - 0.028)
    h_hi = cont_top + 0.033

    # Estimate single container cell area from first clean frame
    hm0 = build_height_grid(o_cov["front_depth"][()], o_cov["front_camera_extrinsic"][()],
                            o_cov["wrist_depth"][()], o_cov["wrist_camera_extrinsic"][()],
                            K_f, K_w, h_lo=h_lo, h_hi=h_hi, tall_boxes=tall_boxes)
    lbl0, nc0 = ndimage.label(ndimage.binary_closing(hm0 >= h_lo, iterations=1))
    areas0 = [int((lbl0 == c).sum()) for c in range(1, nc0 + 1) if (lbl0 == c).sum() >= 30]
    single_area = float(np.median(areas0)) if areas0 else 200.0

    # Initialize tracks from cubes
    n_obj = len(cubes)
    tracks = {
        idx: {
            "color": c.colour["name"],
            "rgb": c.colour["rgb"],
            "xy": np.array(c.xy, dtype=float),
            "vel": np.zeros(2, dtype=float),
            "unseen": 0,
            "max_unseen": 0,
            "min_margin": 999.0,
        }
        for idx, c in enumerate(cubes)
    }

    seq = [(t, True) for t in vid_idx[cover_i:]] + [(t, False) for t in range(n_vid, min(830, n))]
    prev_t = unmask_t
    n_ambig = 0
    n_unmatched = 0
    min_pair = 999.0
    tids = list(tracks.keys())

    for t, is_vid in seq:
        dt = max(1, t - prev_t)
        prev_t = t
        o = g[f"timestep_{t}/obs"]
        preds = np.array([tracks[k]["xy"] + tracks[k]["vel"] * min(dt, 4) for k in tids])

        hm = build_height_grid(o["front_depth"][()], o["front_camera_extrinsic"][()],
                               o["wrist_depth"][()], o["wrist_camera_extrinsic"][()],
                               K_f, K_w, h_lo=h_lo, h_hi=h_hi, tall_boxes=tall_boxes)
        dets = extract_dets_from_grid(hm, h_lo=h_lo, single_area=single_area, preds=preds)
        det_xy = np.array([[d[0], d[1]] for d in dets], dtype=float) if dets else np.zeros((0, 2))

        if len(det_xy) == 0:
            for k in tids:
                tracks[k]["unseen"] += 1
                tracks[k]["max_unseen"] = max(tracks[k]["max_unseen"], tracks[k]["unseen"])
            continue

        # Global assignment with growing gate (never permanently abandon a track: second pass for long-unseen!)
        cost = np.linalg.norm(preds[:, None] - det_xy[None, :], axis=-1)
        BIG = 1e6
        gated = cost.copy()
        for r, k in enumerate(tids):
            gate = min(0.12, 0.030 + 0.008 * dt + 0.008 * tracks[k]["unseen"])
            gated[r, cost[r] > gate] = BIG
        row_ind, col_ind = linear_sum_assignment(gated)
        matched_r, matched_c = set(), set()
        for r, c in zip(row_ind, col_ind):
            if gated[r, c] < BIG:
                matched_r.add(r)
                matched_c.add(c)
                k = tids[r]
                new_xy = det_xy[c]
                if len(det_xy) >= 2:
                    rs = np.sort(cost[r])
                    mg = float(rs[1] - rs[0])
                    tracks[k]["min_margin"] = min(tracks[k]["min_margin"], mg)
                    if mg < 0.015:
                        n_ambig += 1
                inst_vel = (new_xy - tracks[k]["xy"]) / float(dt)
                alpha = 0.50 if tracks[k]["unseen"] == 0 else 0.70
                tracks[k]["vel"] = (1 - alpha) * tracks[k]["vel"] + alpha * inst_vel
                vn = float(np.linalg.norm(tracks[k]["vel"]))
                if vn > 0.012:
                    tracks[k]["vel"] *= 0.012 / vn
                tracks[k]["xy"] = new_xy
                tracks[k]["unseen"] = 0

        # Conservation pass: if any unmatched tracks AND unmatched detections remain (e.g. re-emergence from behind pillar!)
        rem_r = [r for r in range(len(tids)) if r not in matched_r]
        rem_c = [c for c in range(len(det_xy)) if c not in matched_c]
        if rem_r and rem_c:
            sub_cost = cost[np.ix_(rem_r, rem_c)]
            sr, sc_idx = linear_sum_assignment(sub_cost)
            for rr, cc in zip(sr, sc_idx):
                r, c = rem_r[rr], rem_c[cc]
                if sub_cost[rr, cc] < 0.16:
                    k = tids[r]
                    new_xy = det_xy[c]
                    tracks[k]["vel"] = np.clip((new_xy - tracks[k]["xy"]) / max(dt, 1), -0.010, 0.010)
                    tracks[k]["xy"] = new_xy
                    tracks[k]["unseen"] = 0
                    matched_r.add(r)
                    matched_c.add(c)

        for r, k in enumerate(tids):
            if r not in matched_r:
                tracks[k]["xy"] = tracks[k]["xy"] + tracks[k]["vel"] * min(dt, 2)
                tracks[k]["vel"] *= 0.85
                tracks[k]["unseen"] += 1
                tracks[k]["max_unseen"] = max(tracks[k]["max_unseen"], tracks[k]["unseen"])
                n_unmatched += 1

        # Physical non-overlap soft repulsion for coasting tracks (rigid containers cannot occupy same spot!)
        for i, ki in enumerate(tids):
            if tracks[ki]["unseen"] == 0:
                continue
            for j, kj in enumerate(tids):
                if i == j:
                    continue
                diff = tracks[ki]["xy"] - tracks[kj]["xy"]
                dist = float(np.linalg.norm(diff))
                if 1e-6 < dist < 0.052:
                    tracks[ki]["xy"] += (diff / dist) * (0.052 - dist) * 0.6

        cur_pts = np.array([tracks[k]["xy"] for k in tids])
        if len(cur_pts) >= 2:
            dm = np.linalg.norm(cur_pts[:, None] - cur_pts[None, :], axis=-1)
            np.fill_diagonal(dm, 999.0)
            min_pair = min(min_pair, float(dm.min()))

    dt_wall = time.time() - t0_wall

    # Evaluate against expert picks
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

    ok_cnt, tot_cnt = 0, 0
    bad = []
    max_un = max(tr["max_unseen"] for tr in tracks.values())
    for sg, a, b in sg_runs:
        if not sg.startswith("pick up"):
            continue
        tot_cnt += 1
        ees = np.stack([g[f"timestep_{t}/obs/eef_state"][()] for t in range(a, b + 1)])
        pick_xy = ees[int(np.argmin(ees[:, 2])), :2]
        best_k = min(tracks.keys(), key=lambda k: float(np.linalg.norm(tracks[k]["xy"] - pick_xy)))
        dist = float(np.linalg.norm(tracks[best_k]["xy"] - pick_xy))
        tr_col = tracks[best_k]["color"]
        want_col = next((c for c in ("red", "green", "blue", "yellow", "purple", "white", "black", "orange") if c in sg), "?")
        if tr_col == want_col and dist < 0.030:
            ok_cnt += 1
        else:
            bad.append(f"{want_col}->{tr_col}({dist*1000:.1f}mm)")
    tag = f"{n_sample}-SAMP" if n_sample else "FULL756"
    print(f"[{ep_name} | {tag:8s}] {ok_cnt}/{tot_cnt} wall={dt_wall:5.2f}s area={single_area:.0f} min_pair={min_pair:.3f}m max_unseen={max_un:2d} unmatched={n_unmatched:3d} ambig={n_ambig:2d} {bad}")


def main():
    with h5py.File(H5_PATH, "r") as f:
        for ek in sorted(f.keys()):
            for ns in (None, 512, 384, 256):
                run_demo(f[ek], ek, n_sample=ns)


if __name__ == "__main__":
    main()
