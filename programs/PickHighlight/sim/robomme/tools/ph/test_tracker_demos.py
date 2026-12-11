#!/usr/bin/env python3
"""Validate fast per-step depth+colour tracker on all 3 PickHighlight Plus demos (exact grasp/release detection)."""
import sys, time
from pathlib import Path
import h5py
import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tasks import plus_geo as pg

H5_PATH = Path('<PLUS_DEMOS_DIR>/h5/record_dataset_PickHighlight.h5')

def fast_cubes_with_rgb(fr, plane, btn_xy, cell=0.004, x_range=(-0.44, 0.30), y_range=(-0.38, 0.38)):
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
    rgbs = fr.rgb[cand].astype(np.float32)
    if len(pts) == 0:
        return []
    rob = pg.robot_mask(pts[None, :, :], fr.q, fr.eef, fr.finger, margin=0.015)[0]
    pts = pts[~rob]
    rgbs = rgbs[~rob]
    if len(pts) == 0:
        return []
    nx = int(np.ceil((x_range[1] - x_range[0]) / cell))
    ny = int(np.ceil((y_range[1] - y_range[0]) / cell))
    ix = np.clip(((pts[:, 0] - x_range[0]) / cell).astype(int), 0, nx - 1)
    iy = np.clip(((pts[:, 1] - y_range[0]) / cell).astype(int), 0, ny - 1)
    grid = np.zeros((nx, ny), dtype=bool)
    grid[ix, iy] = True
    lab, nlab = ndimage.label(grid, structure=np.ones((3, 3)))
    pt_lab = lab[ix, iy]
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
        col = np.median(rgbs[pt_lab == k], axis=0) if (pt_lab == k).any() else np.zeros(3)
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
            p_k = pts[pt_lab == k, :2]
            r_k = rgbs[pt_lab == k]
            p_lbl = np.argmin(np.linalg.norm(p_k[:, None, :] - centers[None, :, :], axis=-1), axis=1)
            for j in range(n_split):
                if (lbl == j).sum() * cell * cell >= 0.0004:
                    cj = np.median(r_k[p_lbl == j], axis=0) if (p_lbl == j).any() else col
                    out.append((centers[j], float((lbl == j).sum() * cell * cell), cj))
        else:
            out.append((np.array([cx, cy]), float(area), col))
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

        # Highlight detection at t=15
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

        # Init tracks with t=0 RGB from fast_cubes_with_rgb
        dets0 = fast_cubes_with_rgb(fr0, plane, btn_xy)
        tracks = {}
        for i, c in enumerate(cubes0):
            # match color from dets0
            col = np.array(c.colour['rgb'], float) if 'rgb' in c.colour else np.zeros(3)
            if dets0:
                j = min(range(len(dets0)), key=lambda k: np.linalg.norm(dets0[k][0] - np.array(c.xy)))
                if np.linalg.norm(dets0[j][0] - np.array(c.xy)) < 0.03:
                    col = dets0[j][2]
            tracks[i] = {'xy': np.array(c.xy, float), 'vel': np.zeros(2), 'unseen': 0, 'hl': i in hl_set, 'picked': False, 'rgb': col}

        t0 = time.time()
        held_id = None
        prev_finger = fr0.finger
        pick_verdicts = []
        sgs = [g[f'timestep_{t}/info/simple_subgoal'][()].decode() for t in range(n)]
        for t in range(1, n):
            fr = pg.frame_from_h5(g[f'timestep_{t}'], 'front', t)
            dets = fast_cubes_with_rgb(fr, plane, btn_xy)
            d_xys = [d[0] for d in dets]
            d_rgbs = [d[2] for d in dets]

            eef_p = fr.eef[:3]
            # True grasp detection: closing gripper on a cube (finger in 0.015..0.024 AND low z < 0.045 AND near a track < 0.04)
            if held_id is None and 0.014 < fr.finger < 0.026 and eef_p[2] < 0.045:
                best_id = min(tracks.keys(), key=lambda tid: np.linalg.norm(tracks[tid]['xy'] - eef_p[:2]))
                dist_g = float(np.linalg.norm(tracks[best_id]['xy'] - eef_p[:2]))
                if dist_g < 0.035:
                    held_id = best_id
                    pick_verdicts.append((t, best_id, tracks[best_id]['hl'], tracks[best_id]['picked'], round(dist_g, 3), sgs[t]))
                    tracks[best_id]['picked'] = True
            elif held_id is not None and fr.finger > 0.025:
                tracks[held_id]['xy'] = eef_p[:2].copy()
                tracks[held_id]['vel'] = np.zeros(2)
                tracks[held_id]['unseen'] = 0
                held_id = None

            active_ids = [tid for tid in tracks if tid != held_id]
            if held_id is not None:
                tracks[held_id]['xy'] = eef_p[:2].copy()
                tracks[held_id]['vel'] = np.zeros(2)
            if active_ids and d_xys:
                preds = np.array([tracks[tid]['xy'] + tracks[tid]['vel'] * min(tracks[tid]['unseen'] + 1, 2) for tid in active_ids])
                D = np.linalg.norm(preds[:, None, :] - np.array(d_xys)[None, :, :], axis=-1)
                # Add soft RGB tie-breaker (normalized to ~0.005m max weight for large diff, helps during occlusion re-acq)
                t_rgb = np.array([tracks[tid]['rgb'] for tid in active_ids])
                d_rgb = np.array(d_rgbs)
                C_rgb = np.linalg.norm(t_rgb[:, None, :] - d_rgb[None, :, :], axis=-1) / 255.0 * 0.03
                cost = D + C_rgb
                for ri, tid in enumerate(active_ids):
                    gate = min(0.12, 0.045 + 0.005 * tracks[tid]['unseen'])
                    cost[ri, D[ri] > gate] = 1e6
                row_ind, col_ind = linear_sum_assignment(cost)
                matched = set()
                for ri, ci in zip(row_ind, col_ind):
                    if cost[ri, ci] < 1e5:
                        tid = active_ids[ri]
                        new_xy = d_xys[ci]
                        dt = tracks[tid]['unseen'] + 1
                        v_est = (new_xy - tracks[tid]['xy']) / dt
                        tracks[tid]['vel'] = 0.6 * v_est + 0.4 * tracks[tid]['vel'] if (dt <= 3 and np.linalg.norm(v_est) > 0.0015) else np.zeros(2)
                        tracks[tid]['xy'] = new_xy
                        tracks[tid]['unseen'] = 0
                        matched.add(tid)
                for tid in active_ids:
                    if tid not in matched:
                        tracks[tid]['unseen'] += 1
                        if tracks[tid]['unseen'] > 4:
                            tracks[tid]['vel'] *= 0.7
            prev_finger = fr.finger
        dt_wall = time.time() - t0
        n_ok = sum(1 for _, _, hl, was_p, _, _ in pick_verdicts if hl and not was_p)
        print(f'{ep_name} ({diff}): {n} frames in {dt_wall:.1f}s ({dt_wall/n*1000:.1f}ms/f), hl_count={len(hl_set)}, matched_unique_hl={n_ok}/{len(pick_verdicts)}', flush=True)
        for pv in pick_verdicts:
            print(f'    t={pv[0]:4d} tid={pv[1]:2d} is_hl={pv[2]} was_picked={pv[3]} dist={pv[4]} sg={pv[5]}', flush=True)
