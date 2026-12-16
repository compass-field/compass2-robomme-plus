#!/usr/bin/env python3
"""Detailed trajectory & kinematics dissection of all 3 VideoRepick Plus demos."""
import sys
from pathlib import Path
import h5py
import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tasks import plus_geo as pg

H5_PATH = Path("<DEV_ROOT>/vr/demos/h5/record_dataset_VideoRepick.h5")


def merge_front_wrist(sf, sw, button_xy=None, merge_r=0.025):
    def keep_movable(objs):
        out = []
        for o in objs:
            if o.area * 1e4 > 22.0:
                continue
            if button_xy is not None and np.linalg.norm(np.asarray(o.xy) - np.asarray(button_xy)) < 0.045:
                continue
            if o.top < 0.015 or o.top > 0.12:
                continue
            out.append(o)
        return out

    f_objs = keep_movable(sf.objects)
    w_objs = keep_movable(sw.objects)
    merged = []
    for o in w_objs:
        if o.area * 1e4 < 3.5 and o.edge:
            continue
        merged.append(("W", o))
    for o in f_objs:
        if o.area * 1e4 < 3.5 and o.edge:
            continue
        dists = [np.linalg.norm(np.asarray(o.xy) - np.asarray(m.xy)) for _, m in merged]
        if dists and min(dists) < merge_r:
            continue
        merged.append(("F", o))
    return [m for _, m in merged], len(f_objs), len(w_objs)


def find_button(sc):
    cands = [o for o in sc.objects if o.area * 1e4 >= 22.0 and 0.018 <= o.top <= 0.06]
    if not cands:
        return None
    cands.sort(key=lambda o: -o.area)
    return cands[0]


def analyze_ep(f, ep_name):
    g = f[ep_name]
    ts = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda x: int(x.split("_")[1]))
    n = len(ts)
    demo_flags = [bool(g[k]["info"]["is_video_demo"][()]) for k in ts]
    n_demo = sum(demo_flags)
    diff = g["setup"]["difficulty"][()]
    if isinstance(diff, bytes):
        diff = diff.decode()
    print(f"\n==================== {ep_name} ({diff}) ====================")

    sf0 = pg.detect(pg.frame_from_h5(g[ts[0]], "front", 0))
    sw0 = pg.detect(pg.frame_from_h5(g[ts[0]], "wrist", 0))
    btn = find_button(sw0) or find_button(sf0)
    btn_xy = np.asarray(btn.xy, dtype=float) if btn else None
    print(f"Button at t=0: xy={np.round(btn_xy, 4).tolist() if btn_xy is not None else None}, top={btn.top*1000:.1f}mm, A={btn.area*1e4:.1f}cm2")

    # Exec depth diff (check if objects move during execution before robot touches)
    d0 = np.asarray(g[ts[n_demo]]["obs"]["front_depth"][()], dtype=float)
    d50 = np.asarray(g[ts[n_demo + 50]]["obs"]["front_depth"][()], dtype=float)
    print(f"Exec front_depth diff t=0->t=50: max={np.abs(d0-d50).max():.1f}mm, p99={np.percentile(np.abs(d0-d50), 99):.1f}mm")

    # Sample conditioning video at 512 frames (exact Plus runtime sampling!)
    sample_idx = np.unique(np.round(np.linspace(0, n_demo - 1, min(512, n_demo))).astype(int))
    print(f"Conditioning sampled frames: {len(sample_idx)} (max gap={np.diff(sample_idx).max()} native steps)")

    fingers = np.array([float(np.asarray(g[ts[t]]["obs"]["gripper_state"][()], dtype=float).mean()) for t in sample_idx])
    eefs = np.array([np.asarray(g[ts[t]]["obs"]["eef_state"][()], dtype=float).ravel() for t in sample_idx])
    closed = np.where(fingers < 0.032)[0]
    i_grasp, i_release = int(closed[0]), int(closed[-1])
    t_grasp, t_release = int(sample_idx[i_grasp]), int(sample_idx[i_release])
    after_drop = np.where((np.arange(len(sample_idx)) > i_release) & (eefs[:, 2] > 0.16) & (fingers > 0.038))[0]
    i_track_start = int(after_drop[0]) if len(after_drop) else i_release + 5
    t_track_start = int(sample_idx[i_track_start])
    print(f"Demo grasp: t={t_grasp} eef={np.round(eefs[i_grasp,:3],4).tolist()} f={fingers[i_grasp]:.4f}")
    print(f"Demo release: t={t_release} eef={np.round(eefs[i_release,:3],4).tolist()} f={fingers[i_release]:.4f}")
    print(f"Track start (post-drop clear): t={t_track_start} (sample idx {i_track_start})")

    init_objs, _, _ = merge_front_wrist(
        pg.detect(pg.frame_from_h5(g[ts[0]], "front", 0)),
        pg.detect(pg.frame_from_h5(g[ts[0]], "wrist", 0)),
        btn_xy,
    )
    grasp_xy = eefs[i_grasp, :2]
    release_xy = eefs[i_release, :2]
    print(f"Initial t=0 movable count: {len(init_objs)}, grasp->release dist={np.linalg.norm(grasp_xy-release_xy)*1000:.1f}mm")

    start_objs, _, _ = merge_front_wrist(
        pg.detect(pg.frame_from_h5(g[ts[t_track_start]], "front", t_track_start)),
        pg.detect(pg.frame_from_h5(g[ts[t_track_start]], "wrist", t_track_start)),
        btn_xy,
    )
    tracks = []
    for k_i, o in enumerate(start_objs):
        tracks.append({"id": k_i, "xy": np.asarray(o.xy, dtype=float), "vel": np.zeros(2), "miss": 0, "max_miss": 0, "hist": [(t_track_start, np.asarray(o.xy, dtype=float))]})
    dists_rel = [np.linalg.norm(tr["xy"] - release_xy) for tr in tracks]
    tgt_idx = int(np.argmin(dists_rel))
    tgt_xy0 = tracks[tgt_idx]["xy"]
    print(f"Target track init at t={t_track_start}: xy={np.round(tgt_xy0,4).tolist()}, dist_to_release={dists_rel[tgt_idx]*1000:.1f}mm (2nd={sorted(dists_rel)[1]*1000:.1f}mm)")

    det_counts, f_counts, w_counts = [], [], []
    max_step_disp = 0.0
    min_pair_sep = 999.0
    min_tgt_sep = 999.0
    min_tgt_sep_t = -1
    close_events = []

    seq = list(sample_idx[i_track_start + 1:]) + [n_demo]
    prev_t = t_track_start
    for t in seq:
        dt = max(1, t - prev_t)
        sf = pg.detect(pg.frame_from_h5(g[ts[t]], "front", t))
        sw = pg.detect(pg.frame_from_h5(g[ts[t]], "wrist", t))
        objs, nf, nw = merge_front_wrist(sf, sw, btn_xy)
        det_counts.append(len(objs))
        f_counts.append(nf)
        w_counts.append(nw)
        preds = np.array([tr["xy"] + tr["vel"] * dt * (0.5 if tr["miss"] > 0 else 1.0) for tr in tracks])
        if objs:
            obs_xy = np.array([o.xy for o in objs], dtype=float)
            cost = np.linalg.norm(preds[:, None, :] - obs_xy[None, :, :], axis=-1)
            ri, ci = linear_sum_assignment(cost)
            matched = set()
            for r, c in zip(ri, ci):
                gate = 0.045 + 0.008 * tracks[r]["miss"]
                if cost[r, c] <= gate:
                    new_xy = obs_xy[c]
                    step_d = float(np.linalg.norm(new_xy - tracks[r]["xy"]))
                    max_step_disp = max(max_step_disp, step_d / dt)
                    inst_v = (new_xy - tracks[r]["xy"]) / dt
                    tracks[r]["vel"] = 0.6 * inst_v + 0.4 * tracks[r]["vel"]
                    tracks[r]["xy"] = new_xy.copy()
                    tracks[r]["miss"] = 0
                    tracks[r]["hist"].append((t, new_xy.copy()))
                    matched.add(r)
            for r in range(len(tracks)):
                if r not in matched:
                    tracks[r]["miss"] += 1
                    tracks[r]["max_miss"] = max(tracks[r]["max_miss"], tracks[r]["miss"])
                    tracks[r]["xy"] = tracks[r]["xy"] + tracks[r]["vel"] * dt * 0.5
        if len(tracks) >= 2:
            pts = np.array([tr["xy"] for tr in tracks])
            dmat = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
            np.fill_diagonal(dmat, 999.0)
            mp = float(dmat.min())
            if mp < min_pair_sep:
                min_pair_sep = mp
            td = float(dmat[tgt_idx].min())
            if td < min_tgt_sep:
                min_tgt_sep = td
                min_tgt_sep_t = t
            if td < 0.055:
                close_events.append((t, round(td * 1000, 1)))
        prev_t = t

    exec_eefs = np.array([np.asarray(g[ts[t]]["obs"]["eef_state"][()], dtype=float).ravel() for t in range(n_demo, n)])
    exec_f = np.array([float(np.asarray(g[ts[t]]["obs"]["gripper_state"][()], dtype=float).mean()) for t in range(n_demo, n)])
    exec_closed = np.where(exec_f < 0.030)[0]
    expert_pick1_xy = exec_eefs[exec_closed[0], :2]
    pred_tgt_xy = tracks[tgt_idx]["xy"]
    err = float(np.linalg.norm(pred_tgt_xy - expert_pick1_xy))
    tgt_max_miss = tracks[tgt_idx]["max_miss"]
    all_max_miss = max(tr["max_miss"] for tr in tracks)
    print(f"512-frame Hungarian tracker result:")
    print(f"  det_counts: min={min(det_counts)}, p10={np.percentile(det_counts,10):.1f}, med={np.median(det_counts):.1f}, max={max(det_counts)} (front_med={np.median(f_counts):.1f}, wrist_med={np.median(w_counts):.1f})")
    print(f"  max_vel={max_step_disp*20:.3f} m/s ({max_step_disp*1000:.2f} mm/step)")
    print(f"  min_pair_sep={min_pair_sep*1000:.1f}mm, min_tgt_sep={min_tgt_sep*1000:.1f}mm @ t={min_tgt_sep_t}, close(<55mm) frames={len(close_events)}")
    print(f"  target max_miss={tgt_max_miss}, all_max_miss={all_max_miss}")
    print(f"  PREDICTED target xy={np.round(pred_tgt_xy,4).tolist()} vs EXPERT pick1 xy={np.round(expert_pick1_xy,4).tolist()} -> ERR={err*1000:.1f}mm!")


def main():
    with h5py.File(H5_PATH, "r") as f:
        for ep in sorted(f.keys()):
            analyze_ep(f, ep)


if __name__ == "__main__":
    main()
