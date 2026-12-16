#!/usr/bin/env python3
"""Inspect moving-target trajectories during simultaneous 4-slot swaps and occluded swaps, and test trajectory-based permutation solver on full & 512-frame downsampled videos."""
from __future__ import annotations

import itertools
import sys, time
from pathlib import Path

import h5py
import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))

from tasks import plus_geo as pg  # noqa: E402
from tasks.answer_sheet import gripper_events  # noqa: E402

H5_PATH = Path("<DEV_ROOT>/vpo/demos/h5/record_dataset_VideoPlaceOrder.h5")


def _dec(v):
    return v.decode("utf-8", errors="replace") if isinstance(v, bytes) else str(v)


class FastDepthScene:
    def __init__(self, K, extrinsic, H=256, W=256):
        self.K = np.asarray(K, dtype=np.float64)
        self.R = np.asarray(extrinsic[:3, :3], dtype=np.float64)
        self.t = np.asarray(extrinsic[:3, 3], dtype=np.float64)
        u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
        fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
        ray_c = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u)], axis=-1)
        self.ray_w = np.einsum("ji,hwj->hwi", self.R, ray_c)
        self.origin_w = -self.R.T @ self.t

    def xyz(self, depth_raw):
        d = np.asarray(depth_raw, dtype=np.float64)
        if d.ndim == 3:
            d = d[..., 0]
        if d.max() > 10.0:
            d = d * 1e-3
        pts = d[..., None] * self.ray_w + self.origin_w
        valid = (d > 0.05) & (d < 3.0)
        return pts, valid

    def project(self, xyz):
        pc = self.R @ np.asarray(xyz, dtype=np.float64) + self.t
        u = int(round(self.K[0, 0] * pc[0] / pc[2] + self.K[0, 2]))
        v = int(round(self.K[1, 1] * pc[1] / pc[2] + self.K[1, 2]))
        return u, v

    def flat_blobs(self, pts, valid, x_range=(-0.50, 0.45), y_range=(-0.55, 0.55)):
        px, py, pz = pts[..., 0], pts[..., 1], pts[..., 2]
        m = (valid & (pz >= 0.0045) & (pz <= 0.0145)
             & (px >= x_range[0]) & (px <= x_range[1])
             & (py >= y_range[0]) & (py <= y_range[1]))
        lbl, n = ndimage.label(m)
        blobs = []
        for k in range(1, n + 1):
            mk = lbl == k
            cnt = int(mk.sum())
            if cnt < 18:
                continue
            xs, ys = px[mk], py[mk]
            blobs.append((np.array([float(xs.mean()), float(ys.mean())]), cnt))
        return blobs


def expected_two_lane_curve(p_a, p_b, s, lane_offset=0.10):
    """Smooth two-lane arc from p_a to p_b (or p_b to p_a) at progress s in [0, 1].
    Returns both possible lane signs (+1 and -1)."""
    # Smoothstep / cosine ease
    u = 0.5 - 0.5 * np.cos(np.pi * s)
    d = p_b - p_a
    L = float(np.linalg.norm(d))
    if L < 1e-6:
        return p_a, p_a
    perp = np.array([-d[1], d[0]]) / L
    bump = np.sin(np.pi * s) * lane_offset
    base = (1.0 - u) * p_a + u * p_b
    return base + bump * perp, base - bump * perp


def score_pairing(pairs, window_blobs, slots, ts_win, t_start, t_end):
    """Score a candidate set of disjoint pairs [(a, b), ...] against observed moving blobs in [t_start..t_end].
    Each pair (a, b) moves a->b on one lane (+ or -) and b->a on the opposite lane (- or +).
    We try lane_offset in {0.06, 0.09, 0.12} and both lane signs, measuring how well every observed off-slot blob
    is explained AND how well every predicted moving target position has a nearby blob (or is occluded)."""
    total_cost = 0.0
    n_pts = 0
    # Flatten all observed off-slot blobs across window frames
    for idx_f, t in enumerate(ts_win):
        s = np.clip((t - t_start) / max(1.0, (t_end - t_start)), 0.0, 1.0)
        if s < 0.08 or s > 0.92:
            continue
        blobs = window_blobs[idx_f]
        if not blobs:
            continue
        # For each pair, evaluate best lane_offset and sign
        pred_pts = []
        for a, b in pairs:
            pa, pb = slots[a], slots[b]
            # Wait: lane_offset is shared across the whole swap! Let's optimize lane_offset per pair outside frame loop.
            pass
    # Optimize per-pair lane_offset and sign across the whole window:
    pair_preds = []
    for a, b in pairs:
        pa, pb = slots[a], slots[b]
        best_pair_cost = 1e9
        best_pred_series = None
        for lo in (0.05, 0.08, 0.10, 0.13):
            for sign in (1.0, -1.0):
                # Predict positions of target_from_a and target_from_b at each frame
                series = []
                c_sum = 0.0
                c_cnt = 0
                for idx_f, t in enumerate(ts_win):
                    s = np.clip((t - t_start) / max(1.0, (t_end - t_start)), 0.0, 1.0)
                    p1_pos, p1_neg = expected_two_lane_curve(pa, pb, s, lo)
                    p2_pos, p2_neg = expected_two_lane_curve(pb, pa, s, lo)
                    # Note: perp(pb-pa) = -perp(pa-pb), so if a->b takes +perp(b-a), b->a takes +perp(a-b) = -perp(b-a)!
                    # That means BOTH take the same `sign` relative to their own forward direction!
                    qa = p1_pos if sign > 0 else p1_neg
                    qb = p2_pos if sign > 0 else p2_neg
                    series.append((qa, qb))
                    if 0.12 <= s <= 0.88:
                        blobs = window_blobs[idx_f]
                        if blobs:
                            da = min(float(np.linalg.norm(bx - qa)) for bx, _ in blobs)
                            db = min(float(np.linalg.norm(bx - qb)) for bx, _ in blobs)
                            c_sum += min(da, 0.08) + min(db, 0.08)
                            c_cnt += 2
                avg = c_sum / max(1, c_cnt)
                if avg < best_pair_cost:
                    best_pair_cost = avg
                    best_pred_series = series
        pair_preds.append((best_pair_cost, best_pred_series))

    # Now compute BOTH directions: (1) predicted -> nearest observed blob, AND (2) observed off-slot blob -> nearest predicted!
    # Direction (2) ensures EVERY moving blob on the table is explained by some pair!
    pred_to_obs = sum(c for c, _ in pair_preds) / max(1, len(pairs))
    obs_to_pred_sum = 0.0
    obs_to_pred_cnt = 0
    for idx_f, t in enumerate(ts_win):
        s = np.clip((t - t_start) / max(1.0, (t_end - t_start)), 0.0, 1.0)
        if s < 0.12 or s > 0.88:
            continue
        all_preds = []
        for _, series in pair_preds:
            qa, qb = series[idx_f]
            all_preds.append(qa)
            all_preds.append(qb)
        for bx, _ in window_blobs[idx_f]:
            # Only score off-slot blobs (> 2.5cm from all resting slots)
            if min(float(np.linalg.norm(bx - sl)) for sl in slots) > 0.025:
                d = min(float(np.linalg.norm(bx - qp)) for qp in all_preds)
                obs_to_pred_sum += min(d, 0.12)
                obs_to_pred_cnt += 1
    obs_to_pred = obs_to_pred_sum / max(1, obs_to_pred_cnt)
    return pred_to_obs + 1.5 * obs_to_pred, pred_to_obs, obs_to_pred


def all_perfect_matchings(items):
    items = list(items)
    if len(items) == 0:
        yield []
        return
    if len(items) % 2 != 0:
        return
    first = items[0]
    for i in range(1, len(items)):
        pair = (first, items[i])
        rest = items[1:i] + items[i + 1:]
        for sub in all_perfect_matchings(rest):
            yield [pair] + sub


def solve_episode(g, ep_name, max_frames=None):
    t_wall = time.time()
    setup = g["setup"]
    goal = _dec(setup["task_goal"][()])
    K = setup["front_camera_intrinsic"][()]
    ts_keys = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda s: int(s.split("_")[1]))
    is_demo = [bool(g[k]["info"]["is_video_demo"][()]) for k in ts_keys]
    n_demo = sum(is_demo)

    # Subsample video frames exactly like Plus RUNTIME.md (uniform up to 512 timestamps, endpoints retained)
    if max_frames is not None and n_demo > max_frames:
        sample_idx = np.linspace(0, n_demo - 1, max_frames)
        sample_idx = np.unique(np.round(sample_idx).astype(int))
    else:
        sample_idx = np.arange(n_demo, dtype=int)

    N_s = len(sample_idx)
    dt_med = float(np.median(np.diff(sample_idx))) if N_s > 1 else 1.0

    eefs = np.array([g[ts_keys[t]]["obs"]["eef_state"][()] for t in sample_idx], dtype=np.float64)
    grips = np.array([g[ts_keys[t]]["obs"]["gripper_state"][()] for t in sample_idx], dtype=np.float64)
    ext0 = g[ts_keys[0]]["obs"]["front_camera_extrinsic"][()]
    fds = FastDepthScene(K, ext0)

    sc0 = pg.detect(pg.frame_from_h5(g[ts_keys[0]], "front", 0), h_min=0.005, white_balance=True)
    slots = sorted([np.asarray(o.xy, dtype=float) for o in sc0.objects if 0.004 <= o.top <= 0.018 and o.area >= 30e-4],
                   key=lambda p: (round(p[0], 2), round(p[1], 2)))
    cubes0 = [o for o in sc0.objects if 0.025 <= o.top <= 0.065 and o.area <= 32e-4]
    M = len(slots)
    slot_uv = [fds.project([s[0], s[1], 0.008]) for s in slots]

    empty_mat = np.zeros((N_s, M), dtype=bool)
    occ_mat = np.zeros((N_s, M), dtype=bool)
    blobs_per_frame = []

    for idx_s, t in enumerate(sample_idx):
        d_raw = g[ts_keys[t]]["obs"]["front_depth"][()]
        pts, valid = fds.xyz(d_raw)
        pz = pts[..., 2]
        for i, (u, v) in enumerate(slot_uv):
            patch_z = pz[max(0, v - 3):v + 4, max(0, u - 3):u + 4]
            patch_v = valid[max(0, v - 3):v + 4, max(0, u - 3):u + 4]
            if not patch_v.any():
                occ_mat[idx_s, i] = True
                continue
            med_z = float(np.median(patch_z[patch_v]))
            if med_z < 0.0045:
                empty_mat[idx_s, i] = True
            elif med_z > 0.015:
                occ_mat[idx_s, i] = True
        if empty_mat[idx_s].any():
            blobs_per_frame.append(fds.flat_blobs(pts, valid))
        else:
            blobs_per_frame.append([])

    # Find swap windows where any slot is empty!
    # Close tiny gaps (~6 native ticks)
    close_k = max(1, int(round(6.0 / dt_med)))
    any_empty = ndimage.binary_closing(empty_mat.any(axis=1), structure=np.ones(2 * close_k + 1))
    lbl, n_win = ndimage.label(any_empty)

    swaps_resolved = []
    ambiguous_windows = 0
    for w in range(1, n_win + 1):
        idxs = np.where(lbl == w)[0]
        if len(idxs) == 0:
            continue
        t_start = int(sample_idx[idxs[0]]) - int(round(3.5))  # empty starts ~4 ticks after motion starts
        t_end = int(sample_idx[idxs[-1]]) + int(round(3.5))
        dur_ticks = sample_idx[idxs[-1]] - sample_idx[idxs[0]]
        if dur_ticks < 6 and len(idxs) < 2:
            continue
        # Which slots were empty during this window?
        active = [i for i in range(M) if empty_mat[idxs, i].sum() >= max(1, int(round(6.0 / dt_med)))]
        # Pad window by 1 sampled frame on each side for blob trajectories
        i0 = max(0, idxs[0] - 1)
        i1 = min(N_s - 1, idxs[-1] + 1)
        win_idxs = list(range(i0, i1 + 1))
        ts_win = [int(sample_idx[k]) for k in win_idxs]
        # Ensure blobs extracted for boundary frames too
        win_blobs = []
        for k in win_idxs:
            if blobs_per_frame[k]:
                win_blobs.append(blobs_per_frame[k])
            else:
                pts, valid = fds.xyz(g[ts_keys[sample_idx[k]]]["obs"]["front_depth"][()])
                win_blobs.append(fds.flat_blobs(pts, valid))

        # Check if odd number of active slots (means 1 partner was occluded by arm/cube!)
        # Or even if even, check if any occluded slot also moved!
        occ_cands = [i for i in range(M) if i not in active and occ_mat[idxs, i].mean() > 0.35]

        # Build candidate slot sets: if len(active) is even, try active itself AND (if any large unexplained blob) active + 2 occluded?
        # If len(active) is odd, MUST add 1 occluded slot from occ_cands (or any slot if occ_cands empty)!
        cand_matchings = []
        if len(active) % 2 == 0 and len(active) >= 2:
            for m in all_perfect_matchings(active):
                cand_matchings.append(m)
            # Also if len(occ_cands) >= 2 and unexplained off-slot blobs > len(active):
            # (rare: an entire pair was occluded)
        elif len(active) % 2 == 1:
            pool = occ_cands if occ_cands else [i for i in range(M) if i not in active]
            for oc in pool:
                for m in all_perfect_matchings(active + [oc]):
                    cand_matchings.append(m)

        if not cand_matchings:
            continue

        scored = []
        for m in cand_matchings:
            tot, p2o, o2p = score_pairing(m, win_blobs, slots, ts_win, t_start, t_end)
            scored.append((tot, p2o, o2p, m))
        scored.sort(key=lambda x: x[0])
        best_tot, best_p2o, best_o2p, best_m = scored[0]
        margin = (scored[1][0] - best_tot) if len(scored) > 1 else 9.9
        if len(scored) > 1 and margin < 0.015:
            ambiguous_windows += 1
        t_mid = 0.5 * (sample_idx[idxs[0]] + sample_idx[idxs[-1]])
        for a, b in best_m:
            swaps_resolved.append((t_mid, int(sample_idx[idxs[0]]), int(sample_idx[idxs[-1]]), a, b, best_tot, margin))

    # Replay placements + swaps!
    # Note: gripper_events on downsampled frames needs min_len=1 if dt_med > 2!
    min_len = 1 if dt_med > 2.5 else 3
    demo_ev = gripper_events(grips[:, 0], closed=0.032, min_len=min_len)
    cube_pos = {o.colour["name"]: np.asarray(o.xy, dtype=float) for o in cubes0}

    events = []
    for t_mid, t0, t1, a, b, cost, margin in swaps_resolved:
        events.append((t_mid, "swap", (a, b)))
    for idx_e, kind in demo_ev:
        # Lowest z around idx_e
        rad = max(2, int(round(10.0 / dt_med)))
        win = slice(max(0, idx_e - rad), min(N_s, idx_e + rad + 1))
        z_min_i = win.start + int(np.argmin(eefs[win, 2]))
        xy = eefs[z_min_i, :2].copy()
        events.append((float(sample_idx[idx_e]), kind, xy))
    events.sort(key=lambda x: x[0])

    slot_owner = list(range(M))
    held_cube = None
    cube_visits = {c: [] for c in cube_pos}
    for t_ev, kind, data in events:
        if kind == "swap":
            a, b = data
            slot_owner[a], slot_owner[b] = slot_owner[b], slot_owner[a]
        elif kind == "grasp":
            best_c, best_d = None, 1e9
            for c, cp in cube_pos.items():
                d = float(np.linalg.norm(cp - data))
                if d < best_d:
                    best_c, best_d = c, d
            held_cube = best_c if best_d < 0.06 else None
        elif kind == "release":
            if held_cube is not None:
                cube_pos[held_cube] = data.copy()
                dists = [float(np.linalg.norm(s - data)) for s in slots]
                si = int(np.argmin(dists))
                if dists[si] < 0.06:
                    cube_visits[held_cube].append((int(t_ev), si, slot_owner[si]))
                held_cube = None

    owner_to_final = {tid: s for s, tid in enumerate(slot_owner)}

    # Actual expert exec drop
    ex_grips = np.array([g[k]["obs"]["gripper_state"][()][0] for k in ts_keys[n_demo:]])
    ex_eefs = np.array([g[k]["obs"]["eef_state"][()] for k in ts_keys[n_demo:]])
    ex_ev = gripper_events(ex_grips, closed=0.032, min_len=2)
    ex_rel = [t for t, k in ex_ev if k == "release"][-1]
    ex_drop_xy = ex_eefs[ex_rel, :2]
    sf_actual = int(np.argmin([np.linalg.norm(s - ex_drop_xy) for s in slots]))

    # Parse color & ordinal from goal
    goal_s = goal[0] if isinstance(goal, list) else str(goal)
    ords = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8}
    req_ord = next((v for k, v in ords.items() if k in goal_s.lower()), None)
    req_col = next((c for c in ("red", "green", "blue", "yellow", "orange", "purple") if f" {c} " in f" {goal_s.lower()} "), None)
    vis = cube_visits.get(req_col, [])
    pred_sf = owner_to_final[vis[req_ord - 1][2]] if (req_ord and len(vis) >= req_ord) else -1
    ok = (pred_sf == sf_actual)
    tag = f"max={max_frames}" if max_frames else "FULL"
    print(f"[{ep_name} {tag:7s}] N={N_s:4d} (dt={dt_med:.1f}) swaps={len(swaps_resolved):2d} ambig={ambiguous_windows} "
          f"col={req_col} ord={req_ord} visits={len(vis)} pred=S{pred_sf} actual=S{sf_actual} "
          f"MATCH={ok} wall={time.time()-t_wall:.2f}s")
    if not ok or max_frames is None:
        for c, cv in cube_visits.items():
            if cv:
                print(f"    {c}: " + ", ".join(f"#{i+1}@t{tv}:S{si}(id={tid})->S{owner_to_final[tid]}" for i, (tv, si, tid) in enumerate(cv)))


def main():
    with h5py.File(H5_PATH, "r") as f:
        for max_f in (None, 512, 256):
            print(f"\n=== Testing max_frames={max_f} ===")
            for ep_name in sorted(f.keys()):
                solve_episode(f[ep_name], ep_name, max_frames=max_f)


if __name__ == "__main__":
    main()
