#!/usr/bin/env python3
"""Complete M1 quantitative measurements for ButtonUnmask Plus demos."""
from __future__ import annotations

import sys
from pathlib import Path
import h5py
import numpy as np

CODE_DIR = Path("<DEV_ROOT>/bu/code/sim/robomme")
sys.path.insert(0, str(CODE_DIR))
from tasks import plus_geo as pg

H5_PATH = Path("<DEV_ROOT>/bu/demos/h5/record_dataset_ButtonUnmask.h5")

def cluster_pts(obs_list, r=0.045):
    clusters = []
    for item in obs_list:
        xy = np.asarray(item["xy"], dtype=float)
        matched = None
        for c in clusters:
            if np.linalg.norm(xy - c["xy"]) < r:
                matched = c
                break
        if matched is None:
            clusters.append({"xy": xy.copy(), "items": [item]})
        else:
            matched["items"].append(item)
            matched["xy"] = np.mean([it["xy"] for it in matched["items"]], axis=0)
    return clusters

with h5py.File(H5_PATH, "r") as f:
    for ep in sorted(f.keys()):
        g = f[ep]
        ts = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda x: int(x.split("_")[1]))
        n = len(ts)
        diff = g["setup"]["difficulty"][()].decode()
        goal = g["setup"]["task_goal"][()][0].decode()
        print(f"\n==================== {ep} ({diff}, n={n}) ====================")
        print(f"Goal: {goal}")

        # 1. Button at t=0
        sc0_f = pg.detect(pg.frame_from_h5(g[ts[0]], "front", 0))
        sc0_w = pg.detect(pg.frame_from_h5(g[ts[0]], "wrist", 0))
        btn_f = sc0_f.objects[0]
        btn_w = sc0_w.objects[0]
        btn_xy = np.asarray(btn_w.xy, dtype=float)
        print(f"Button t=0: front={np.round(btn_f.xy,4)} (top={btn_f.top*100:.2f}cm, A={btn_f.area*1e4:.1f}), wrist={np.round(btn_w.xy,4)} (top={btn_w.top*100:.2f}cm, A={btn_w.area*1e4:.1f})")

        # 2. Exact frame-by-frame wave timing + cube & bin & pillar catalog across t=0..160
        cube_obs = []
        bin_obs_t155 = []
        pillar_traj = []
        prev_cubes = 0
        prev_bins = 0
        for t in range(0, min(n, 165)):
            if t > 150 and t not in (155, 160):
                continue
            fr_f = pg.frame_from_h5(g[ts[t]], "front", t)
            sc_f = pg.detect(fr_f)
            # Check pillar in dropped
            for d in sc_f.dropped:
                if d.kind == "tall":
                    pillar_traj.append((t, round(d.xy[0], 4), round(d.xy[1], 4), round(d.top*100, 1), round(d.length*100, 1), round(d.width*100, 1)))
            # Detect wrist too every 2 steps (or every step around transitions)
            run_w = (t % 2 == 0) or (t in range(10, 16)) or (t in range(41, 47)) or (t in range(54, 62)) or (t in range(85, 92)) or (t in range(97, 105)) or (t in range(129, 136))
            sc_w = pg.detect(pg.frame_from_h5(g[ts[t]], "wrist", t)) if run_w else None

            n_c_f, n_b_f = 0, 0
            for cam, sc in [("front", sc_f)] + ([("wrist", sc_w)] if sc_w else []):
                for o in sc.objects:
                    xy = np.asarray(o.xy, dtype=float)
                    if np.linalg.norm(xy - btn_xy) < 0.055:
                        continue
                    if 0.022 <= o.top <= 0.048 and 0.0004 <= o.area <= 0.0024:
                        if cam == "front": n_c_f += 1
                        cube_obs.append({"t": t, "cam": cam, "xy": xy, "top": o.top, "area": o.area,
                                         "col": o.colour["name"], "rgb": o.colour["rgb"], "h": o.colour["h"], "s": o.colour["s"], "v": o.colour["v"]})
                    elif o.top >= 0.058 and o.area >= 0.0012:
                        if cam == "front": n_b_f += 1
                        if t in (150, 155, 160):
                            bin_obs_t155.append({"t": t, "cam": cam, "xy": xy, "top": o.top, "area": o.area})
            if n_c_f != prev_cubes or n_b_f != prev_bins:
                if t <= 145:
                    print(f"  [front count change] t={t:3d}: cubes {prev_cubes}->{n_c_f}, bins {prev_bins}->{n_b_f}")
                prev_cubes, prev_bins = n_c_f, n_b_f

        if pillar_traj:
            ys = [p[2] for p in pillar_traj]
            # find when y starts and stops changing
            y0 = pillar_traj[0][2]
            t_move_start = next((p[0] for p in pillar_traj if abs(p[2] - y0) > 0.001), None)
            yf = pillar_traj[-1][2]
            t_move_end = next((p[0] for p in pillar_traj if abs(p[2] - yf) <= 0.001 and (t_move_start is not None and p[0] >= t_move_start)), None)
            print(f"Pillar: x={pillar_traj[0][1]}, y: {y0}->{yf} (moves t={t_move_start}..{t_move_end}), top={pillar_traj[0][3]}cm, LxW={pillar_traj[0][4]}x{pillar_traj[0][5]}cm")
        else:
            print("Pillar: NONE")

        # Cluster bins at t=150..160
        bin_clusters = cluster_pts(bin_obs_t155, r=0.045)
        cube_clusters = cluster_pts(cube_obs, r=0.045)
        # Filter cube clusters with >= 3 sightings (and ignore grey/bin-edge artifacts with top>0.040 or late t>135)
        real_cubes = []
        for c in cube_clusters:
            items = [it for it in c["items"] if it["t"] <= 135 and it["top"] <= 0.040]
            if len(items) >= 3:
                ts_seen = sorted(set(it["t"] for it in items))
                cams = sorted(set(it["cam"] for it in items))
                cols = [it["col"] for it in items]
                # majority color
                col = max(set(cols), key=cols.count)
                rgb_med = np.median([it["rgb"] for it in items], axis=0).astype(int).tolist()
                h_med = float(np.median([it["h"] for it in items]))
                s_med = float(np.median([it["s"] for it in items]))
                v_med = float(np.median([it["v"] for it in items]))
                real_cubes.append({"xy": np.mean([it["xy"] for it in items], axis=0),
                                   "t0": ts_seen[0], "t1": ts_seen[-1], "n": len(items),
                                   "cams": cams, "col": col, "rgb": rgb_med, "hsv": (round(h_med,1), round(s_med,2), round(v_med,2))})

        print(f"Settled bins ({len(bin_clusters)}) matched to revealed cubes ({len(real_cubes)}):")
        for idx, bc in enumerate(sorted(bin_clusters, key=lambda c: (round(c["xy"][0],2), round(c["xy"][1],2)))):
            bxy = bc["xy"]
            best_c, best_d = None, 9.9
            for rc in real_cubes:
                d = float(np.linalg.norm(rc["xy"] - bxy))
                if d < best_d:
                    best_d, best_c = d, rc
            if best_c is not None and best_d < 0.045:
                print("  Bin %2d xy=(%+.3f,%+.3f) <- CUBE %-7s rgb=%s hsv=%s t=%3d..%3d cams=%s d=%.1fcm" % (idx, bxy[0], bxy[1], best_c["col"], best_c["rgb"], best_c["hsv"], best_c["t0"], best_c["t1"], best_c["cams"], best_d*100))
            else:
                print(f"  Bin {idx:2d} xy=({bxy[0]:+.3f},{bxy[1]:+.3f}) <- NO CUBE SEEN (empty or fully occluded in demo!)")

        # Check if any non-grasped bin moves after t=155 (check at t=n-1 vs t=155)
        fr_end = pg.frame_from_h5(g[ts[n-1]], "front", n-1)
        sc_end = pg.detect(fr_end)
        bins_end = [np.asarray(o.xy) for o in sc_end.objects if o.top >= 0.058]
        matched_end = sum(1 for bc in bin_clusters if any(np.linalg.norm(bc["xy"] - exy) < 0.03 for exy in bins_end))
        print(f"Static bin check (t={n-1} vs t=155): {matched_end}/{len(bin_clusters)} bins still within 3cm of original xy (front view)")
