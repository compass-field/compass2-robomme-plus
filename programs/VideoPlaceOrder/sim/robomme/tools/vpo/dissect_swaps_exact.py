#!/usr/bin/env python3
"""Exact 1-frame-resolution dissection of all target swaps, slot occupancy, and cube placements in all 3 Plus demos."""
from __future__ import annotations

import sys, time
from pathlib import Path

import h5py
import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))

from tasks import plus_geo as pg  # noqa: E402
from tasks.answer_sheet import gripper_events  # noqa: E402

H5_PATH = Path("<DEV_ROOT>/vpo/demos/h5/record_dataset_VideoPlaceOrder.h5")


def _dec(v):
    return v.decode("utf-8", errors="replace") if isinstance(v, bytes) else str(v)


class FastDepthScene:
    """Vectorized ~2ms/frame world XYZ + target-mask + cube-mask extractor for fixed front camera."""

    def __init__(self, K, extrinsic, H=256, W=256):
        self.K = np.asarray(K, dtype=np.float64)
        self.R = np.asarray(extrinsic[:3, :3], dtype=np.float64)
        self.t = np.asarray(extrinsic[:3, 3], dtype=np.float64)
        u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
        fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
        # Ray in cam frame: [(u-cx)/fx, (v-cy)/fy, 1]
        ray_c = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u)], axis=-1)
        # p_w = R.T @ (d * ray_c - t) = d * (R.T @ ray_c) - R.T @ t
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

    def slot_occupancy(self, pts, valid, slots_xy, radius=0.032):
        """For each resting slot xy, return (frac_target_height, frac_occluded_high, med_z)."""
        # Table region pixels
        res = []
        px, py, pz = pts[..., 0], pts[..., 1], pts[..., 2]
        for sx, sy in slots_xy:
            d2 = (px - sx) ** 2 + (py - sy) ** 2
            m = valid & (d2 < radius ** 2)
            n = int(m.sum())
            if n < 5:
                # Could be occluded by arm/cube -> check rays that would hit (sx, sy, 0.008)
                res.append((0.0, 1.0, 999.0))
                continue
            zs = pz[m]
            f_tgt = float(((zs >= 0.0045) & (zs <= 0.015)).mean())
            f_tbl = float((zs < 0.0045).mean())
            f_hi = float((zs > 0.015).mean())
            res.append((f_tgt, f_hi, float(np.median(zs))))
        return res

    def flat_blobs(self, pts, valid, x_range=(-0.48, 0.42), y_range=(-0.55, 0.55)):
        """Detect all flat disc blobs (4.5mm <= z <= 14mm) in world coordinates."""
        px, py, pz = pts[..., 0], pts[..., 1], pts[..., 2]
        m = (valid & (pz >= 0.0045) & (pz <= 0.0145)
             & (px >= x_range[0]) & (px <= x_range[1])
             & (py >= y_range[0]) & (py <= y_range[1]))
        lbl, n = ndimage.label(m)
        blobs = []
        for k in range(1, n + 1):
            mk = lbl == k
            cnt = int(mk.sum())
            if cnt < 20:
                continue
            xs, ys, zs = px[mk], py[mk], pz[mk]
            # Approximate world area from bounding spread or pixel count
            xy = np.array([float(xs.mean()), float(ys.mean())])
            span = np.array([float(xs.max() - xs.min()), float(ys.max() - ys.min())])
            blobs.append({"xy": xy, "px": cnt, "span": span, "z": float(np.median(zs))})
        return blobs


def dissect_episode(g, ep_name):
    t_wall = time.time()
    setup = g["setup"]
    K = setup["front_camera_intrinsic"][()]
    ts_keys = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda s: int(s.split("_")[1]))
    is_demo = [bool(g[k]["info"]["is_video_demo"][()]) for k in ts_keys]
    n_demo = sum(is_demo)
    sgs = [_dec(g[k]["info"]["simple_subgoal"][()]) for k in ts_keys]
    eefs = np.array([g[k]["obs"]["eef_state"][()] for k in ts_keys], dtype=np.float64)
    grips = np.array([g[k]["obs"]["gripper_state"][()] for k in ts_keys], dtype=np.float64)

    ext0 = g[ts_keys[0]]["obs"]["front_camera_extrinsic"][()]
    fds = FastDepthScene(K, ext0)

    # Get initial slots from t=0 and exec_t0 using plus_geo
    sc0 = pg.detect(pg.frame_from_h5(g[ts_keys[0]], "front", 0), h_min=0.005, white_balance=True)
    sc_ex = pg.detect(pg.frame_from_h5(g[ts_keys[n_demo]], "front", n_demo), h_min=0.005, white_balance=True)
    slots0 = sorted([np.asarray(o.xy, dtype=float) for o in sc0.objects if 0.004 <= o.top <= 0.018 and o.area >= 30e-4],
                    key=lambda p: (round(p[0], 2), round(p[1], 2)))
    slots_ex = sorted([np.asarray(o.xy, dtype=float) for o in sc_ex.objects if 0.004 <= o.top <= 0.018 and o.area >= 30e-4],
                      key=lambda p: (round(p[0], 2), round(p[1], 2)))

    # Check if slots_ex == slots0 (up to ~5mm)
    max_slot_diff = max(min(np.linalg.norm(p - q) for q in slots_ex) for p in slots0)
    print(f"\n{'=' * 80}")
    print(f"{ep_name}: n_demo={n_demo}, {len(slots0)} slots, max_slot_diff(t0 vs exec_t0)={max_slot_diff*1000:.1f}mm")
    for i, s in enumerate(slots0):
        print(f"  S{i}: ({s[0]:+.3f}, {s[1]:+.3f})")

    # Scan EVERY frame of demo (stride=1!) for slot emptiness and off-slot blobs!
    # A slot is "clearly empty" when f_tgt < 0.25 and f_hi < 0.25 (i.e. bare table is visible at the slot!).
    # Wait: what if robot arm occludes a slot? Then f_hi is high (not bare table!).
    # Wait: if robot arm is high above table, pixels at (sx,sy) in world XYZ won't exist because depth hits the arm (different xy)!
    # So check BOTH: world points near (sx,sy) AND projected pixel (u,v) of (sx,sy,0.008)!
    M = len(slots0)
    # Project each slot center into image (u,v)
    slot_uv = []
    for sx, sy in slots0:
        pc = fds.R @ np.array([sx, sy, 0.008]) + fds.t
        u = int(round(K[0, 0] * pc[0] / pc[2] + K[0, 2]))
        v = int(round(K[1, 1] * pc[1] / pc[2] + K[1, 2]))
        slot_uv.append((u, v, float(pc[2])))

    empty_mat = np.zeros((n_demo, M), dtype=bool)
    occ_mat = np.zeros((n_demo, M), dtype=bool)
    present_mat = np.zeros((n_demo, M), dtype=bool)
    off_slot_count = np.zeros(n_demo, dtype=int)
    min_y_blob = 0.0
    max_y_blob = 0.0
    min_x_blob = 0.0
    max_x_blob = 0.0

    for t in range(n_demo):
        d_raw = g[ts_keys[t]]["obs"]["front_depth"][()]
        pts, valid = fds.xyz(d_raw)
        pz = pts[..., 2]
        for i, (u, v, zc_exp) in enumerate(slot_uv):
            patch_z = pz[max(0, v - 3):v + 4, max(0, u - 3):u + 4]
            patch_v = valid[max(0, v - 3):v + 4, max(0, u - 3):u + 4]
            if not patch_v.any():
                occ_mat[t, i] = True
                continue
            zs = patch_z[patch_v]
            # Check if bare table (z < 4.5mm), target (4.5..14mm), or higher (cube/arm > 14mm)
            med_z = float(np.median(zs))
            if med_z < 0.0045:
                empty_mat[t, i] = True
            elif med_z <= 0.015:
                present_mat[t, i] = True
            else:
                occ_mat[t, i] = True

        # Check blobs outside slots (only when any slot is empty or every 5 frames)
        if empty_mat[t].any():
            blobs = fds.flat_blobs(pts, valid)
            off = 0
            for b in blobs:
                d_min = min(float(np.linalg.norm(b["xy"] - s)) for s in slots0)
                if d_min > 0.025:
                    off += 1
                    min_y_blob = min(min_y_blob, b["xy"][1])
                    max_y_blob = max(max_y_blob, b["xy"][1])
                    min_x_blob = min(min_x_blob, b["xy"][0])
                    max_x_blob = max(max_x_blob, b["xy"][0])
            off_slot_count[t] = off

    print(f"  Scanned {n_demo} frames in {time.time() - t_wall:.2f}s! Off-slot bounds: x=[{min_x_blob:+.3f},{max_x_blob:+.3f}] y=[{min_y_blob:+.3f},{max_y_blob:+.3f}]")

    # Find contiguous swap windows: intervals where ANY slot is empty (with small gap tolerance of 5 frames)
    any_empty = empty_mat.any(axis=1)
    # Close gaps up to 6 frames
    filled = ndimage.binary_closing(any_empty, structure=np.ones(9))
    lbl, n_win = ndimage.label(filled)
    print(f"  Detected {n_win} swap/empty-slot windows:")
    # Maintain slot -> original target id permutation!
    # Wait: if a window has exactly 2 empty slots, it's a pairwise swap (unless 2 sequential swaps overlap -> check per-slot empty intervals!)
    for w in range(1, n_win + 1):
        ts_w = np.where(lbl == w)[0]
        t0, t1 = int(ts_w[0]), int(ts_w[-1])
        if t1 - t0 < 3:
            continue
        # For each slot, find its empty intervals inside [t0, t1]
        slot_spans = []
        for i in range(M):
            es = np.where(empty_mat[t0:t1 + 1, i])[0]
            if len(es) >= 3:
                # split if gap > 8
                em_i = ndimage.binary_closing(empty_mat[t0:t1 + 1, i], structure=np.ones(9))
                li, ni = ndimage.label(em_i)
                for k in range(1, ni + 1):
                    idx_k = np.where(li == k)[0]
                    if len(idx_k) >= 3:
                        slot_spans.append((t0 + int(idx_k[0]), t0 + int(idx_k[-1]), i))
        slot_spans.sort()
        print(f"    Window #{w}: t=[{t0:4d}..{t1:4d}] (dur={t1-t0+1:3d}) sg={sgs[t0]!r} -> {sgs[t1]!r}")
        for a, b, i in slot_spans:
            print(f"      S{i} empty t=[{a:4d}..{b:4d}] (dur={b-a+1:2d})")

    # Now pair up concurrent slot_spans (overlapping by > 50%) to reconstruct EVERY pairwise swap!
    # Collect all per-slot empty events across the whole video
    all_spans = []
    for i in range(M):
        em_i = ndimage.binary_closing(empty_mat[:, i], structure=np.ones(11))
        li, ni = ndimage.label(em_i)
        for k in range(1, ni + 1):
            idx_k = np.where(li == k)[0]
            if len(idx_k) >= 8:
                all_spans.append([int(idx_k[0]), int(idx_k[-1]), i, False])
    all_spans.sort()
    swaps = []
    for a_idx in range(len(all_spans)):
        if all_spans[a_idx][3]:
            continue
        a0, a1, si, _ = all_spans[a_idx]
        best_b, best_ov = None, 0.0
        for b_idx in range(a_idx + 1, len(all_spans)):
            if all_spans[b_idx][3]:
                continue
            b0, b1, sj, _ = all_spans[b_idx]
            if sj == si:
                continue
            ov = max(0, min(a1, b1) - max(a0, b0) + 1)
            union = max(a1, b1) - min(a0, b0) + 1
            iou = ov / max(1, union)
            if iou > best_ov:
                best_ov, best_b = iou, b_idx
        if best_b is not None and best_ov > 0.35:
            b0, b1, sj, _ = all_spans[best_b]
            all_spans[a_idx][3] = True
            all_spans[best_b][3] = True
            swaps.append((min(a0, b0), max(a1, b1), si, sj, round(best_ov, 2)))
        else:
            print(f"    WARNING: unmatched empty span S{si} [{a0}..{a1}] (best_ov={best_ov:.2f})")

    swaps.sort()
    print(f"\n  Reconstructed {len(swaps)} pairwise swaps from slot vacancy:")
    for t0, t1, si, sj, iou in swaps:
        print(f"    t=[{t0:4d}..{t1:4d}] (dur={t1-t0+1:2d}) S{si} <-> S{sj} (iou={iou:.2f})")

    # Now simulate target identities through placements + swaps!
    # Each target starts at its initial slot: slot_owner[s] = s
    # Find all demo drops (releases near a slot!)
    demo_ev = gripper_events(grips[:n_demo, 0], closed=0.032, min_len=3)
    # Pair each grasp with its following release to know WHICH cube was picked!
    cubes0 = [o for o in sc0.objects if 0.025 <= o.top <= 0.065 and o.area <= 32e-4]
    cube_pos = {o.colour["name"]: np.asarray(o.xy, dtype=float) for o in cubes0}
    print(f"\n  Initial cubes: { {k: v.round(3).tolist() for k, v in cube_pos.items()} }")

    # Replay timeline of swaps and drop events!
    # Wait: check exact timestamp of each swap midpoint vs each drop
    slot_owner = list(range(M))  # slot_owner[s] = target_id currently at slot s
    # Build sorted event list: ("swap", t_mid, si, sj) and ("grasp", t, xy) / ("release", t, xy)
    events = []
    for t0, t1, si, sj, iou in swaps:
        events.append((0.5 * (t0 + t1), "swap", (t0, t1, si, sj)))
    for t, kind in demo_ev:
        win = slice(max(0, t - 10), min(n_demo, t + 10))
        z_min_idx = win.start + int(np.argmin(eefs[win, 2]))
        xy = eefs[z_min_idx, :2].copy()
        events.append((float(t), kind, xy))
    events.sort(key=lambda x: x[0])

    held_cube = None
    cube_visits = {c: [] for c in cube_pos}
    for t_ev, kind, data in events:
        if kind == "swap":
            t0, t1, si, sj = data
            slot_owner[si], slot_owner[sj] = slot_owner[sj], slot_owner[si]
        elif kind == "grasp":
            # Nearest cube (within 5cm)
            best_c, best_d = None, 1e9
            for c, cp in cube_pos.items():
                d = float(np.linalg.norm(cp - data))
                if d < best_d:
                    best_c, best_d = c, d
            if best_d < 0.055:
                held_cube = best_c
            else:
                held_cube = None
        elif kind == "release":
            if held_cube is not None:
                cube_pos[held_cube] = data.copy()
                # Is it on a target slot?
                dists = [float(np.linalg.norm(s - data)) for s in slots0]
                si = int(np.argmin(dists))
                if dists[si] < 0.055:
                    tid = slot_owner[si]
                    cube_visits[held_cube].append((int(t_ev), si, tid))
                held_cube = None

    # Find final slot of every target_id
    owner_to_final_slot = {tid: s for s, tid in enumerate(slot_owner)}
    print("\n  Reconstructed placement history per cube -> FINAL slot at exec_t0:")
    for c, vis in cube_visits.items():
        if not vis:
            continue
        print(f"    Cube {c} ({len(vis)} placements):")
        for ord_i, (tv, si_then, tid) in enumerate(vis, 1):
            sf = owner_to_final_slot[tid]
            print(f"      #{ord_i}: t={tv:4d} dropped@S{si_then} (target_id={tid}) -> FINAL S{sf} xy=({slots0[sf][0]:+.3f},{slots0[sf][1]:+.3f})")

    # Compare with actual execution drop!
    ex_grip = grips[n_demo:, 0]
    ex_ev = gripper_events(ex_grip, closed=0.032, min_len=2)
    ex_rel = [t for t, k in ex_ev if k == "release"]
    if ex_rel:
        tr = n_demo + ex_rel[-1]
        ex_drop_xy = eefs[tr, :2]
        dists = [float(np.linalg.norm(s - ex_drop_xy)) for s in slots0]
        sf_actual = int(np.argmin(dists))
        print(f"  ACTUAL EXPERT EXEC DROP: xy=({ex_drop_xy[0]:+.3f},{ex_drop_xy[1]:+.3f}) -> S{sf_actual} (err={dists[sf_actual]*1000:.1f}mm)")


def main():
    with h5py.File(H5_PATH, "r") as f:
        for ep_name in sorted(f.keys()):
            dissect_episode(f[ep_name], ep_name)


if __name__ == "__main__":
    main()
