#!/usr/bin/env python3
"""Fast (~1-2ms/frame) depth-based cube tracker benchmark on all 3 PickHighlight Plus demos."""
import sys, time
from pathlib import Path
import h5py
import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tasks import plus_geo as pg

H5_PATH = Path('<PLUS_DEMOS_DIR>/h5/record_dataset_PickHighlight.h5')

def mask_points_capsules(pts, q, eef, finger, margin=0.015):
    """Vectorized capsule mask on ONLY the N candidate points (N ~ 2000 instead of 65536)."""
    if len(pts) == 0:
        return np.zeros(0, dtype=bool)
    caps = pg.robot_capsules(q, eef=eef, finger=finger, margin=margin)
    m = np.zeros(len(pts), dtype=bool)
    tcp_z = float(eef[2]) if eef is not None else 0.5
    for c in caps:
        # robot_capsules returns (a, b, r) or (a, b, r, z_min)
        if len(c) == 4:
            a, b, r, z_min = c
        else:
            a, b, r = c
            z_min = -1e9
        a = np.asarray(a, float); b = np.asarray(b, float)
        ab = b - a
        denom = float(np.dot(ab, ab))
        if denom < 1e-12:
            d2 = np.sum((pts - a) ** 2, axis=1)
        else:
            t = np.clip(((pts - a) @ ab) / denom, 0.0, 1.0)
            proj = a + t[:, None] * ab
            d2 = np.sum((pts - proj) ** 2, axis=1)
        hit = (d2 <= r * r) & (pts[:, 2] >= z_min)
        m |= hit
    return m

def fast_cubes(fr, plane, btn_xy, cell=0.004, x_range=(-0.44, 0.30), y_range=(-0.38, 0.38)):
    H, W = fr.depth.shape[:2]
    f = W / 2.0
    z = fr.depth.astype(np.float64).squeeze() / 1000.0
    v, u = np.mgrid[0:H, 0:W]
    Pc = np.stack([(u - W/2.0)*z/f, (v - H/2.0)*z/f, z], axis=-1)
    R, t = fr.extrinsic[:3, :3], fr.extrinsic[:3, 3]
    Pw = (Pc - t) @ R
    h = Pw[..., 2] - (plane[0]*Pw[..., 0] + plane[1]*Pw[..., 1] + plane[2])
    cand = (z > 0.05) & (h > 0.024) & (h < 0.075) & (Pw[..., 0] > x_range[0]) & (Pw[..., 0] < x_range[1]) & (Pw[..., 1] > y_range[0]) & (Pw[..., 1] < y_range[1])
    pts = Pw[cand]
    if len(pts) == 0:
        return []
    rob = pg.robot_mask(pts[None, :, :], fr.q, fr.eef, fr.finger, margin=0.015)[0]
    pts = pts[~rob]
    if len(pts) == 0:
        return []
    nx = int(np.ceil((x_range[1] - x_range[0]) / cell))
    ny = int(np.ceil((y_range[1] - y_range[0]) / cell))
    ix = np.clip(((pts[:, 0] - x_range[0]) / cell).astype(int), 0, nx - 1)
    iy = np.clip(((pts[:, 1] - y_range[0]) / cell).astype(int), 0, ny - 1)
    grid = np.zeros((nx, ny), dtype=bool)
    grid[ix, iy] = True
    lab, nlab = ndimage.label(grid, structure=np.ones((3, 3)))
    out = []
    for k in range(1, nlab + 1):
        xs, ys = np.where(lab == k)
        area = len(xs) * cell * cell
        if area < 0.0004:
            continue
        cx = x_range[0] + (xs.mean() + 0.5) * cell
        cy = y_range[0] + (ys.mean() + 0.5) * cell
        if np.hypot(cx - btn_xy[0], cy - btn_xy[1]) < 0.045:
            continue
        if area > 0.0028:
            n_split = max(2, int(round(area / 0.0018)))
            cpts = np.stack([x_range[0] + (xs + 0.5)*cell, y_range[0] + (ys + 0.5)*cell], axis=1)
            centers = [cpts[0]]
            for _ in range(n_split - 1):
                d = np.min([np.linalg.norm(cpts - c, axis=1) for c in centers], axis=0)
                centers.append(cpts[int(np.argmax(d))])
            centers = np.array(centers)
            for _ in range(5):
                lbl = np.argmin(np.linalg.norm(cpts[:, None, :] - centers[None, :, :], axis=-1), axis=1)
                for j in range(n_split):
                    if (lbl == j).any():
                        centers[j] = cpts[lbl == j].mean(axis=0)
            for j in range(n_split):
                if (lbl == j).sum() * cell * cell >= 0.0004:
                    out.append((centers[j], float((lbl == j).sum() * cell * cell)))
        else:
            out.append((np.array([cx, cy]), float(area)))
    return out

with h5py.File(H5_PATH, 'r') as f:
    for ep_name in sorted(f.keys()):
        g = f[ep_name]
        n = len([k for k in g.keys() if k.startswith('timestep_')])
        diff = g['setup/difficulty'][()].decode()
        fr0 = pg.frame_from_h5(g['timestep_0'], 'front', 0)
        sc0 = pg.detect(fr0)
        btn = [o for o in sc0.objects if o.area > 0.0035][0]
        cubes0 = [o for o in sc0.objects if o.area <= 0.0035]
        btn_xy = np.array(btn.xy)
        plane = sc0.plane

        # Identify highlighted cubes at t=15 using annulus
        ext0 = fr0.extrinsic
        H, W = fr0.depth.shape[:2]
        f_len = W / 2.0
        v, u = np.mgrid[0:H, 0:W]
        z0 = fr0.depth.astype(np.float64).squeeze() / 1000.0
        Pw0 = (np.stack([(u-W/2)*z0/f_len, (v-H/2)*z0/f_len, z0], -1) - ext0[:3,3]) @ ext0[:3,:3]
        rgb0 = fr0.rgb.astype(np.float32)
        fr15 = pg.frame_from_h5(g['timestep_15'], 'front', 15)
        z15 = fr15.depth.astype(np.float64).squeeze() / 1000.0
        Pw15 = (np.stack([(u-W/2)*z15/f_len, (v-H/2)*z15/f_len, z15], -1) - ext0[:3,3]) @ ext0[:3,:3]
        rgb15 = fr15.rgb.astype(np.float32)
        hl_set = set()
        for idx, c in enumerate(cubes0):
            dxy = np.linalg.norm(Pw0[..., :2] - np.array(c.xy), axis=-1)
            other_min = np.full(dxy.shape, 1e9)
            for j, c2 in enumerate(cubes0):
                if j == idx: continue
                other_min = np.minimum(other_min, np.linalg.norm(Pw0[..., :2] - np.array(c2.xy), axis=-1))
            m = (dxy >= 0.024) & (dxy <= 0.052) & (dxy < other_min - 0.004) & (Pw0[..., 2] < 0.020) & (Pw15[..., 2] < 0.030)
            bf = float((((rgb15.mean(-1)-rgb0.mean(-1))[m] > 40) & (rgb15[m].min(-1) > 190)).mean()) if m.sum() >= 5 else 0.0
            dz = float(np.median((Pw15[...,2]-Pw0[...,2])[m])) if m.sum() >= 5 else 0.0
            if bf > 0.25 or dz > 0.006:
                hl_set.add(idx)

        t0 = time.time()
        tracks = {i: {'xy': np.array(c.xy, float), 'vel': np.zeros(2), 'unseen': 0, 'hl': i in hl_set, 'picked': False} for i, c in enumerate(cubes0)}
        min_pair_dist = 999.0
        max_step_v = 0.0
        held_id = None
        pick_verdicts = []
        sgs = [g[f'timestep_{t}/info/simple_subgoal'][()].decode() for t in range(n)]
        for t in range(1, n):
            fr = pg.frame_from_h5(g[f'timestep_{t}'], 'front', t)
            dets = fast_cubes(fr, plane, btn_xy)
            d_xys = [d[0] for d in dets]
            if len(d_xys) >= 2:
                arr_xy = np.array(d_xys)
                pd = np.linalg.norm(arr_xy[:, None, :] - arr_xy[None, :, :], axis=-1)
                np.fill_diagonal(pd, 999.0)
                min_pair_dist = min(min_pair_dist, float(pd.min()))

            eef_p = fr.eef[:3]
            if held_id is None and 0.012 < fr.finger < 0.026 and eef_p[2] > 0.055:
                best_id = min(tracks.keys(), key=lambda tid: np.linalg.norm(tracks[tid]['xy'] - eef_p[:2]))
                dist_g = float(np.linalg.norm(tracks[best_id]['xy'] - eef_p[:2]))
                held_id = best_id
                pick_verdicts.append((t, best_id, tracks[best_id]['hl'], tracks[best_id]['picked'], round(dist_g, 3), sgs[t]))
                tracks[best_id]['picked'] = True
            elif held_id is not None and fr.finger > 0.032:
                tracks[held_id]['xy'] = eef_p[:2].copy()
                tracks[held_id]['vel'] = np.zeros(2)
                tracks[held_id]['unseen'] = 0
                held_id = None

            active_ids = [tid for tid in tracks if tid != held_id]
            if held_id is not None:
                tracks[held_id]['xy'] = eef_p[:2].copy()
                tracks[held_id]['vel'] = np.zeros(2)
            if active_ids and d_xys:
                preds = np.array([tracks[tid]['xy'] + tracks[tid]['vel'] * min(tracks[tid]['unseen'] + 1, 3) for tid in active_ids])
                D = np.linalg.norm(preds[:, None, :] - np.array(d_xys)[None, :, :], axis=-1)
                cost = D.copy()
                for ri, tid in enumerate(active_ids):
                    gate = min(0.10, 0.045 + 0.004 * tracks[tid]['unseen'])
                    cost[ri, D[ri] > gate] = 1e6
                row_ind, col_ind = linear_sum_assignment(cost)
                matched = set()
                for ri, ci in zip(row_ind, col_ind):
                    if cost[ri, ci] < 1e5:
                        tid = active_ids[ri]
                        new_xy = d_xys[ci]
                        dt = tracks[tid]['unseen'] + 1
                        v_est = (new_xy - tracks[tid]['xy']) / dt
                        if dt == 1:
                            max_step_v = max(max_step_v, float(np.linalg.norm(v_est)))
                        tracks[tid]['vel'] = 0.6 * v_est + 0.4 * tracks[tid]['vel'] if np.linalg.norm(v_est) > 0.002 else np.zeros(2)
                        tracks[tid]['xy'] = new_xy
                        tracks[tid]['unseen'] = 0
                        matched.add(tid)
                for tid in active_ids:
                    if tid not in matched:
                        tracks[tid]['unseen'] += 1
                        if tracks[tid]['unseen'] > 5:
                            tracks[tid]['vel'] *= 0.8
        dt_wall = time.time() - t0
        n_ok = sum(1 for _, _, hl, was_p, _, _ in pick_verdicts if hl and not was_p)
        print(f'{ep_name} ({diff}): {n} frames in {dt_wall:.1f}s ({dt_wall/n*1000:.1f}ms/f), min_pair_dist={min_pair_dist*100:.2f}cm, max_step_v={max_step_v*100:.2f}cm/step, hl_count={len(hl_set)}', flush=True)
        print(f'  Expert picks matched to highlighted tracks: {n_ok}/{len(pick_verdicts)} (expected {len(hl_set)}):', flush=True)
        for pv in pick_verdicts:
            print(f'    t={pv[0]:4d} tid={pv[1]:2d} is_hl={pv[2]} was_picked={pv[3]} dist={pv[4]} sg={pv[5]}', flush=True)
