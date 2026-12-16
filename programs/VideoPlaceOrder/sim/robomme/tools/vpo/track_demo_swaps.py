#!/usr/bin/env python3
"""Track every target and cube across the entire conditioning video of all 3 Plus demos."""
from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))

from tasks import plus_geo as pg  # noqa: E402

H5_PATH = Path("<DEV_ROOT>/vpo/demos/h5/record_dataset_VideoPlaceOrder.h5")


def _dec(v):
    return v.decode("utf-8", errors="replace") if isinstance(v, bytes) else str(v)


def is_target_obj(ob):
    # Targets are flat discs: top ~0.8cm (0.4-1.8cm), area ~35-65 cm2
    return (0.004 <= ob.top <= 0.018) and (30e-4 <= ob.area <= 75e-4)


def is_cube_obj(ob):
    # Cubes: top ~3.2-5.5cm, area ~10-30 cm2 (excluding button which has area ~50-65cm2)
    return (0.025 <= ob.top <= 0.065) and (8e-4 <= ob.area <= 32e-4)


def analyze_video(g, ep_name, stride=5):
    ts_keys = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda s: int(s.split("_")[1]))
    is_demo = [bool(g[k]["info"]["is_video_demo"][()]) for k in ts_keys]
    n_demo = sum(is_demo)
    sgs = [_dec(g[k]["info"]["simple_subgoal"][()]) for k in ts_keys[:n_demo]]

    # Initial frame t=0
    fr0 = pg.frame_from_h5(g[ts_keys[0]], "front", 0)
    sc0 = pg.detect(fr0, h_min=0.005, white_balance=True)
    targets = [ob for ob in sc0.objects if is_target_obj(ob)]
    cubes = [ob for ob in sc0.objects if is_cube_obj(ob)]
    print(f"\n{'=' * 80}")
    print(f"{ep_name} (n_demo={n_demo}, stride={stride}): {len(targets)} targets, {len(cubes)} cubes")
    for idx, t in enumerate(targets):
        print(f"  T{idx}: xy=({t.xy[0]:+.3f},{t.xy[1]:+.3f}) top={t.top*100:.1f}cm area={t.area*1e4:.1f}cm2")
    for idx, c in enumerate(cubes):
        print(f"  C{idx}: xy=({c.xy[0]:+.3f},{c.xy[1]:+.3f}) col={c.colour['name']} rgb={c.colour['rgb']}")

    # Maintain target tracks with constant velocity + Hungarian assignment
    tracks = {i: {"xy": np.asarray(t.xy, dtype=float), "vel": np.zeros(2), "hist": [(0, np.asarray(t.xy, dtype=float))], "unseen": 0}
              for i, t in enumerate(targets)}
    t_indices = list(range(0, n_demo, stride))
    if t_indices[-1] != n_demo - 1:
        t_indices.append(n_demo - 1)

    moving_events = []  # track intervals when any target moves > 1.5 cm from resting
    rest_xy = {i: tracks[i]["xy"].copy() for i in tracks}
    in_motion = False
    motion_start = None
    motion_who = set()

    for t in t_indices[1:]:
        fr = pg.frame_from_h5(g[ts_keys[t]], "front", t)
        sc = pg.detect(fr, h_min=0.005, white_balance=True)
        dets = [ob for ob in sc.objects if is_target_obj(ob)]

        tids = sorted(tracks.keys())
        if dets:
            cost = np.full((len(tids), len(dets)), 1e6)
            for ri, tid in enumerate(tids):
                tr = tracks[tid]
                dt = t - tr["hist"][-1][0]
                pred = tr["xy"] + tr["vel"] * min(dt, 15) * 0.6
                gate = 0.05 + 0.008 * min(tr["unseen"], 15)
                for ci, d in enumerate(dets):
                    dist = float(np.linalg.norm(np.asarray(d.xy, dtype=float) - pred))
                    dist_raw = float(np.linalg.norm(np.asarray(d.xy, dtype=float) - tr["xy"]))
                    eff_d = min(dist, dist_raw)
                    if eff_d < gate:
                        cost[ri, ci] = eff_d
            r_ind, c_ind = linear_sum_assignment(cost)
            matched = set()
            for r, c in zip(r_ind, c_ind):
                if cost[r, c] < 1e5:
                    tid = tids[r]
                    new_xy = np.asarray(dets[c].xy, dtype=float)
                    dt = max(1, t - tracks[tid]["hist"][-1][0])
                    v = (new_xy - tracks[tid]["xy"]) / dt
                    tracks[tid]["vel"] = 0.5 * tracks[tid]["vel"] + 0.5 * v
                    tracks[tid]["xy"] = new_xy
                    tracks[tid]["hist"].append((t, new_xy))
                    tracks[tid]["unseen"] = 0
                    matched.add(tid)
            for tid in tids:
                if tid not in matched:
                    tracks[tid]["unseen"] += stride
                    tracks[tid]["vel"] *= 0.8
        else:
            for tid in tids:
                tracks[tid]["unseen"] += stride

        # Check who is currently moving (step displacement > 3mm/frame or > 1.5cm from rest)
        movers = []
        for tid in tids:
            hist = tracks[tid]["hist"]
            if len(hist) >= 2:
                dt_s = max(1, hist[-1][0] - hist[-2][0])
                spd = float(np.linalg.norm(hist[-1][1] - hist[-2][1])) / dt_s
                if spd > 0.0015 and hist[-1][0] == t:
                    movers.append((tid, spd))
        if movers:
            if not in_motion:
                in_motion = True
                motion_start = t
                motion_who = set()
                rest_before = {tid: rest_xy[tid].copy() for tid in tids}
            for tid, spd in movers:
                motion_who.add(tid)
        else:
            if in_motion:
                # Check if settled for 2 consecutive samples
                settled = True
                for tid in motion_who:
                    hist = tracks[tid]["hist"]
                    if len(hist) >= 2 and np.linalg.norm(hist[-1][1] - hist[-2][1]) > 0.003:
                        settled = False
                if settled:
                    # Report motion episode!
                    disps = {}
                    for tid in sorted(motion_who):
                        d_tot = float(np.linalg.norm(tracks[tid]["xy"] - rest_before[tid]))
                        if d_tot > 0.015:
                            disps[tid] = (rest_before[tid].round(3).tolist(), tracks[tid]["xy"].round(3).tolist(), round(d_tot, 3))
                    if disps:
                        print(f"  [MOTION t={motion_start:4d}..{t:4d}] sg={sgs[motion_start]!r} -> {sgs[t]!r}:")
                        for tid, (p0, p1, dm) in disps.items():
                            # Find max speed during interval
                            pts_iv = [(tt, p) for tt, p in tracks[tid]["hist"] if motion_start - stride <= tt <= t]
                            spds = [np.linalg.norm(pts_iv[k][1] - pts_iv[k-1][1]) / max(1, pts_iv[k][0] - pts_iv[k-1][0])
                                    for k in range(1, len(pts_iv))]
                            max_spd = max(spds) if spds else 0.0
                            print(f"    T{tid}: {p0} -> {p1} (disp={dm:.3f}m, max_spd={max_spd*20:.3f}m/s)")
                        moving_events.append((motion_start, t, disps))
                    for tid in tids:
                        rest_xy[tid] = tracks[tid]["xy"].copy()
                    in_motion = False
                    motion_who = set()

    # Flush if still in motion at end
    if in_motion and motion_who:
        print(f"  [MOTION_END t={motion_start}..{n_demo-1}]")
        for tid in sorted(motion_who):
            print(f"    T{tid}: {rest_xy[tid].round(3).tolist()} -> {tracks[tid]['xy'].round(3).tolist()}")

    # Final mapping of T0..Tk at exec_t0!
    print("\n  Final target positions vs initial positions (permutation):")
    init_xys = np.array([t.xy for t in targets])
    for tid in sorted(tracks.keys()):
        p_end = tracks[tid]["xy"]
        dists = np.linalg.norm(init_xys - p_end, axis=1)
        nearest_slot = int(np.argmin(dists))
        unseen_max = max(0, tracks[tid]["unseen"])
        print(f"    T{tid}: start=({init_xys[tid,0]:+.3f},{init_xys[tid,1]:+.3f}) -> end=({p_end[0]:+.3f},{p_end[1]:+.3f}) "
              f"(now at init slot T{nearest_slot}, err={dists[nearest_slot]*100:.1f}cm, n_obs={len(tracks[tid]['hist'])})")


def main():
    with h5py.File(H5_PATH, "r") as f:
        for ep_name in sorted(f.keys()):
            analyze_video(f[ep_name], ep_name, stride=5)


if __name__ == "__main__":
    main()
