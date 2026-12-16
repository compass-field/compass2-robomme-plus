#!/usr/bin/env python3
"""Deep M1 analysis: exact route sequences, dwell/highlight timing, yaw-vs-arc rule, lift-z rule, stick length, board motion."""
import json
from pathlib import Path
import h5py
import numpy as np
from scipy import ndimage

H5_PATH = Path("<DEV_ROOT>/rs/demos/h5/record_dataset_RouteStick.h5")


def backproject(depth_mm, K, ext):
    d = np.asarray(depth_mm, dtype=np.float64).squeeze() / 1000.0
    H, W = d.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    valid = (d > 0.02) & (d < 3.0)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    pts_c = np.stack([(u - cx) * d / fx, (v - cy) * d / fy, d], axis=-1)
    R, t = ext[:, :3], ext[:, 3]
    return np.einsum("ij,hwj->hwi", R.T, pts_c - t), valid


def find_targets_5(depth_mm, rgb, K, ext):
    """Find the 5 gray-white target disks reliably from front RGB-D."""
    pts_w, valid = backproject(depth_mm, K, ext)
    ws = valid & (pts_w[..., 0] > -0.35) & (pts_w[..., 0] < 0.25) & (pts_w[..., 1] > -0.45) & (pts_w[..., 1] < 0.45)
    table_z = float(np.median(pts_w[ws & (pts_w[..., 2] < 0.025), 2]))
    r, g, b = rgb[..., 0].astype(float), rgb[..., 1].astype(float), rgb[..., 2].astype(float)
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    sat = (mx - mn) / (mx + 1e-5)
    # Target top is at z ~ table_z + 0.015 (radius 0.02, z_pos=0.01, half_len=0.005 -> top ~0.015)
    # Exclude boards (z > table_z + 0.025)
    t_mask = ws & (pts_w[..., 2] > table_z + 0.005) & (pts_w[..., 2] < table_z + 0.025) & (sat < 0.22) & (mx > 130)
    lbl, n = ndimage.label(t_mask)
    cands = []
    for k in range(1, n + 1):
        c = lbl == k
        if c.sum() < 15:
            continue
        pw = pts_w[c]
        cands.append((np.median(pw[:, :2], axis=0), int(c.sum())))
    # Fit a line to collinear 5 targets if >5 candidates (e.g. a gray board base)
    # Better: filter out any candidate within 2.5cm of a board (z > 0.05)
    b_mask = ws & (pts_w[..., 2] > table_z + 0.05) & (pts_w[..., 2] < table_z + 0.22)
    b_xy = pts_w[b_mask, :2]
    clean = []
    for xy, npx in cands:
        if len(b_xy) > 0:
            d_board = np.linalg.norm(b_xy - xy[None, :], axis=1).min()
            if d_board < 0.025:
                continue
        clean.append(xy)
    clean.sort(key=lambda p: p[1])
    return np.array(clean)


def extract_route(eef_xy, targets):
    """Extract sequence of (target_idx, direction_cw_ccw, start_step, end_step, dwell_steps, max_lat_m, arc_side)."""
    # Find visits where tcp is within 0.028 m of a target
    dists = np.linalg.norm(eef_xy[:, None, :] - targets[None, :, :], axis=-1)
    nearest = np.argmin(dists, axis=1)
    min_d = dists[np.arange(len(eef_xy)), nearest]

    visits = []  # list of (target_idx, t_enter, t_leave, min_dist)
    in_t = None
    t_enter = None
    best_d = 999.0
    for t in range(len(eef_xy)):
        if min_d[t] < 0.028:
            ti = int(nearest[t])
            if in_t is None:
                in_t, t_enter, best_d = ti, t, float(min_d[t])
            elif ti == in_t:
                best_d = min(best_d, float(min_d[t]))
            else:
                visits.append((in_t, t_enter, t - 1, best_d))
                in_t, t_enter, best_d = ti, t, float(min_d[t])
        else:
            if in_t is not None:
                visits.append((in_t, t_enter, t - 1, best_d))
                in_t = None
    if in_t is not None:
        visits.append((in_t, t_enter, len(eef_xy) - 1, best_d))

    # Merge consecutive visits to the SAME target if gap was tiny (< 10 steps) and didn't go around a board
    merged = []
    for v in visits:
        if merged and merged[-1][0] == v[0] and (v[1] - merged[-1][2]) < 15:
            p = merged[-1]
            merged[-1] = (p[0], p[1], v[2], min(p[3], v[3]))
        else:
            merged.append(v)

    hops = []
    for i in range(len(merged) - 1):
        t1, e1, l1, _ = merged[i]
        t2, e2, l2, _ = merged[i + 1]
        seg = eef_xy[l1:e2 + 1]
        p1, p2 = targets[t1], targets[t2]
        line_vec = p2 - p1
        L = np.linalg.norm(line_vec) + 1e-9
        rel = seg - p1[None, :]
        cross = line_vec[0] * rel[:, 1] - line_vec[1] * rel[:, 0]
        avg_cross = float(np.mean(cross))
        lat = cross / L
        # In RouteStick.py: avg_cross > 0 => "clockwise", avg_cross < 0 => "counterclockwise"
        direction = "clockwise" if avg_cross > 0 else "counterclockwise"
        max_lat = float(np.max(np.abs(lat)))
        hops.append({
            "from": t1, "to": t2, "dir": direction,
            "t_leave": l1, "t_arrive": e2, "dt": e2 - l1,
            "dwell_at_end": l2 - e2 + 1, "max_lat": round(max_lat, 4),
            "avg_lat": round(float(np.mean(lat)), 4),
        })
    return merged, hops


def analyze_red_highlights(rgbs, depths, K, ext, targets):
    """For each timestep, measure redness near each target disk in front RGB."""
    # Project each target to front pixel
    R, t = ext[:, :3], ext[:, 3]
    uvs = []
    for xy in targets:
        pw = np.array([xy[0], xy[1], 0.015])
        pc = R @ pw + t
        u = int(round(K[0, 0] * pc[0] / pc[2] + K[0, 2]))
        v = int(round(K[1, 1] * pc[1] / pc[2] + K[1, 2]))
        uvs.append((u, v))
    red_scores = np.zeros((len(rgbs), len(targets)))
    for i, rgb in enumerate(rgbs):
        rf = rgb.astype(float)
        redness = rf[..., 0] - np.maximum(rf[..., 1], rf[..., 2])
        for j, (u, v) in enumerate(uvs):
            patch = redness[max(0, v - 5):v + 6, max(0, u - 5):u + 6]
            red_scores[i, j] = float(np.percentile(patch, 90))
    return red_scores


def main():
    with h5py.File(H5_PATH, "r") as f:
        for ep in sorted(f.keys()):
            g = f[ep]
            s = g["setup"]
            raw_meta = s["episode_metadata"][()]
            meta = json.loads(raw_meta.decode() if isinstance(raw_meta, (bytes, np.bytes_)) else str(raw_meta))
            K_f = np.asarray(s["front_camera_intrinsic"][()], dtype=float)
            K_w = np.asarray(s["wrist_camera_intrinsic"][()], dtype=float)
            tkeys = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda x: int(x.split("_")[1]))
            is_vid = np.array([bool(g[tk]["info/is_video_demo"][()]) for tk in tkeys])
            n_vid = int(is_vid.sum())
            eef = np.array([g[tk]["obs/eef_state"][()] for tk in tkeys])
            ext_f = np.asarray(g[tkeys[0]]["obs/front_camera_extrinsic"][()], dtype=float)

            t_vid = find_targets_5(g[tkeys[0]]["obs/front_depth"][()], g[tkeys[0]]["obs/front_rgb"][()], K_f, ext_f)
            t_exe = find_targets_5(g[tkeys[n_vid]]["obs/front_depth"][()], g[tkeys[n_vid]]["obs/front_rgb"][()], K_f, ext_f)

            print(f"\n==================== {ep} ({meta.get('difficulty')}) ====================")
            print(f"vid targets ({len(t_vid)}): {np.round(t_vid, 4).tolist()}")
            print(f"exe targets ({len(t_exe)}): {np.round(t_exe, 4).tolist()}")

            v_vis, v_hops = extract_route(eef[:n_vid, :2], t_vid)
            e_vis, e_hops = extract_route(eef[n_vid:, :2], t_exe)
            print(f"VID visits ({len(v_vis)}): {[(v[0], v[1], v[2], v[2]-v[1]+1) for v in v_vis]}")
            for idx, h in enumerate(v_hops):
                print(f"  VID hop {idx}: T{h['from']}->T{h['to']} {h['dir']:16s} dt={h['dt']:3d} dwell={h['dwell_at_end']:2d} max_lat={h['max_lat']:.3f}")
            print(f"EXE visits ({len(e_vis)}): {[(v[0], v[1], v[2], v[2]-v[1]+1) for v in e_vis]}")
            for idx, h in enumerate(e_hops):
                print(f"  EXE hop {idx}: T{h['from']}->T{h['to']} {h['dir']:16s} dt={h['dt']:3d} dwell={h['dwell_at_end']:2d} max_lat={h['max_lat']:.3f}")

            # Check match between vid route and exe route!
            v_seq = [(h["from"], h["to"], h["dir"]) for h in v_hops]
            e_seq = [(h["from"], h["to"], h["dir"]) for h in e_hops]
            print(f"ROUTE EXACT MATCH (vid == exe): {v_seq == e_seq}")

            # Check red highlight timing on exec visits!
            rgbs_e = [g[tk]["obs/front_rgb"][()] for tk in tkeys[n_vid:]]
            reds = analyze_red_highlights(rgbs_e, None, K_f, ext_f, t_exe)
            print("  Highlight onset vs visit arrival (redness > 60):")
            for v in e_vis:
                ti, te, tl, bd = v
                win = reds[max(0, te - 5):min(len(reds), tl + 25), ti]
                on = np.where(win > 60)[0]
                t_on = (max(0, te - 5) + int(on[0])) if len(on) else None
                t_off = (max(0, te - 5) + int(on[-1])) if len(on) else None
                print(f"    T{ti} enter={te:4d} leave={tl:4d} (dur={tl-te+1:2d}) red_on={t_on} (delay={None if t_on is None else t_on-te}) red_off={t_off}")

            # Analyze yaw relative to board center during arcs in ep1 and ep2!
            if ep in ("episode_1", "episode_2"):
                pe = eef[n_vid:, :3]
                ye = eef[n_vid:, 5]
                print("  Yaw vs board-center radial angle during exec hops:")
                for idx, h in enumerate(e_hops[:3]):
                    p1, p2 = t_exe[h["from"]], t_exe[h["to"]]
                    b_ctr = 0.5 * (p1 + p2)
                    t_mid = (h["t_leave"] + h["t_arrive"]) // 2
                    for tt in np.linspace(h["t_leave"], h["t_arrive"], 5).round().astype(int):
                        rad = pe[tt, :2] - b_ctr
                        ang_rad = float(np.arctan2(rad[1], rad[0]))
                        # Wrap diff
                        diff = (ye[tt] - ang_rad + np.pi) % (2 * np.pi) - np.pi
                        print(f"    hop{idx} t={tt:4d}: z={pe[tt,2]:.3f} dist_b={np.linalg.norm(rad):.3f} radial={np.degrees(ang_rad):+6.1f}deg yaw={np.degrees(ye[tt]):+6.1f}deg (yaw-rad={np.degrees(diff):+6.1f}deg)")

                # Analyze lift intervals (z > z_draw + 0.015 and z < 0.12)
                z_draw = float(np.percentile(pe[:, 2], 20))
                lifted = (pe[:, 2] > z_draw + 0.015) & (pe[:, 2] < 0.12)
                lbl, nl = ndimage.label(lifted)
                print(f"  Lift intervals (z_draw={z_draw:.4f}, z in [{z_draw+0.015:.3f}, 0.12]): {nl}")
                for k in range(1, nl + 1):
                    idx_l = np.where(lbl == k)[0]
                    if idx_l[0] < 95:
                        continue
                    print(f"    lift {k}: e=[{idx_l[0]:4d}..{idx_l[-1]:4d}] dur={len(idx_l):2d} z_max={pe[idx_l,2].max():.4f} yaw: {np.degrees(ye[idx_l[0]]):+6.1f} -> {np.degrees(ye[idx_l[-1]]):+6.1f} deg, xy_disp={np.linalg.norm(pe[idx_l[-1],:2]-pe[idx_l[0],:2]):.4f}")

            # Check wrist-camera stick measurement more precisely across ep0, ep1, ep2
            # Wait: check BOTH wrist_depth AND front_depth when robot moves down!
            # At exec0, what is the lowest z of the stick in wrist depth AND what is stick cylinder length?
            dw0 = g[tkeys[n_vid]]["obs/wrist_depth"][()]
            extw0 = np.asarray(g[tkeys[n_vid]]["obs/wrist_camera_extrinsic"][()], dtype=float)
            pts_w, val_w = backproject(dw0, K_w, extw0)
            tcp0 = eef[n_vid, :3]
            dxy0 = np.hypot(pts_w[..., 0] - tcp0[0], pts_w[..., 1] - tcp0[1])
            # Panda hand is at z = tcp0[2] + 0.15 = 0.6245; camera is at z ~ 0.5885; stick is below hand (z < 0.57)
            stick_px = val_w & (dxy0 < 0.04) & (pts_w[..., 2] > 0.20) & (pts_w[..., 2] < 0.57)
            if stick_px.any():
                zs = pts_w[stick_px, 2]
                print(f"  [stick wrist_depth exec0] z_min={zs.min():.4f}, p0.1={np.percentile(zs,0.1):.4f}, p1={np.percentile(zs,1):.4f}, p5={np.percentile(zs,5):.4f}, n={stick_px.sum()}")

if __name__ == "__main__":
    main()
