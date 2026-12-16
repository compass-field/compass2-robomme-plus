#!/usr/bin/env python3
"""Deep frame-by-frame dissection of VideoRepick Plus demos:
- Front vs Wrist plus_geo coverage (especially behind occluders!)
- Exact motion windows, velocities, closest approaches, object counts
- Occluder 3D geometry from depth
- Expert grasp/putdown/button kinematics
"""
import sys
from pathlib import Path
import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tasks import plus_geo as pg

H5_PATH = Path("<DEV_ROOT>/vr/demos/h5/record_dataset_VideoRepick.h5")


def analyze_ep(f, ep_name):
    g = f[ep_name]
    ts = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda x: int(x.split("_")[1]))
    n = len(ts)
    demo_flags = [bool(g[k]["info"]["is_video_demo"][()]) for k in ts]
    n_demo = sum(demo_flags)
    diff = g["setup"]["difficulty"][()]
    if isinstance(diff, bytes):
        diff = diff.decode()
    print(f"\n==================== {ep_name} ({diff}) n_demo={n_demo} n_exec={n-n_demo} ====================")

    # Check front + wrist detections at t=0, t=218 (start of static), t=n_demo-1, t=n_demo (exec0)
    for label, t in [("demo_start", 0), ("post_drop", 215), ("static_start", 225),
                     ("static_mid", 550), ("demo_end", n_demo - 1), ("exec_start", n_demo)]:
        ff = pg.frame_from_h5(g[ts[t]], "front", t)
        fw = pg.frame_from_h5(g[ts[t]], "wrist", t)
        sf = pg.detect(ff)
        sw = pg.detect(fw)
        sb = pg.detect_views([ff, fw])
        print(f"  {label:12s} t={t:4d}: front={len(sf.objects)} (drop={len(sf.dropped)}), "
              f"wrist={len(sw.objects)} (drop={len(sw.dropped)}), merged={len(sb.objects)} (drop={len(sb.dropped)})")
        if label in ("demo_start", "static_start", "exec_start"):
            for tag, sc in [("F", sf), ("W", sw), ("M", sb)]:
                s = ", ".join(
                    f"({o.xy[0]:+.3f},{o.xy[1]:+.3f},h={o.top*1000:.0f}mm,A={o.area*1e4:.1f},{o.colour.get(chr(110)+chr(97)+chr(109)+chr(101), chr(63))})"
                    for o in sc.objects
                )
                d = ", ".join(
                    f"DROP({o.xy[0]:+.3f},{o.xy[1]:+.3f},h={o.top*1000:.0f}mm,A={o.area*1e4:.1f})"
                    for o in sc.dropped
                )
                print(f"    [{tag}] {s}")
                if d:
                    print(f"    [{tag}-dropped] {d}")

    # Measure motion every 5 frames during static (t=200..n_demo-1) using detect_views([front, wrist])
    # Also check raw depth/RGB motion during exec (when robot is away)
    print("\n  Motion scan (every 10 frames from t=190 to n_demo-1) using merged front+wrist:")
    prev_pts = None
    motion_start, motion_end = None, None
    max_disp_per_10 = 0.0
    counts = []
    min_pair_dists = []
    for t in range(190, n_demo, 10):
        ff = pg.frame_from_h5(g[ts[t]], "front", t)
        fw = pg.frame_from_h5(g[ts[t]], "wrist", t)
        sb = pg.detect_views([ff, fw])
        # Separate button (area > 20 cm2) from movable objects (area < 20 cm2)
        objs = [o for o in sb.objects if o.area * 1e4 < 20.0]
        counts.append((t, len(objs)))
        pts = np.array([o.xy for o in objs]) if objs else np.zeros((0, 2))
        if len(pts) >= 2:
            dmat = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
            np.fill_diagonal(dmat, 999.0)
            min_pair_dists.append((t, float(dmat.min())))
        if prev_pts is not None and len(pts) > 0 and len(prev_pts) > 0:
            # nearest-neighbor median/max displacement
            dmat = np.linalg.norm(pts[:, None, :] - prev_pts[None, :, :], axis=-1)
            nn = dmat.min(axis=1)
            med_d = float(np.median(nn))
            max_d = float(np.max(nn))
            if max_d > 0.006:
                if motion_start is None:
                    motion_start = t
                motion_end = t
                max_disp_per_10 = max(max_disp_per_10, max_d)
        prev_pts = pts
    cnt_vals = [c for _, c in counts]
    print(f"  Movable obj count across static (every 10f): min={min(cnt_vals)}, median={np.median(cnt_vals):.1f}, max={max(cnt_vals)}")
    print(f"  Motion window: start~t={motion_start}, end~t={motion_end}, max_disp_per_10f={max_disp_per_10:.4f}m (~{max_disp_per_10*2:.3f}m/s)")
    if min_pair_dists:
        mp_t, mp_d = min(min_pair_dists, key=lambda x: x[1])
        print(f"  Closest pair distance during static: {mp_d*1000:.1f}mm at t={mp_t}")

    # Check if objects move between demo_end (n_demo-1) and exec_start (n_demo), and during exec[0..50]
    def get_objs(t):
        ff = pg.frame_from_h5(g[ts[t]], "front", t)
        fw = pg.frame_from_h5(g[ts[t]], "wrist", t)
        sb = pg.detect_views([ff, fw])
        return [o for o in sb.objects if o.area * 1e4 < 20.0]

    o_dend = get_objs(n_demo - 1)
    o_e0 = get_objs(n_demo)
    o_e40 = get_objs(min(n - 1, n_demo + 40))
    def match_disp(a, b):
        if not a or not b:
            return None
        pa = np.array([o.xy for o in a])
        pb = np.array([o.xy for o in b])
        d = np.linalg.norm(pa[:, None, :] - pb[None, :, :], axis=-1)
        return float(d.min(axis=1).max()), len(a), len(b)
    print(f"  demo_end -> exec0 max nn disp: {match_disp(o_dend, o_e0)}")
    print(f"  exec0 -> exec+40 max nn disp:  {match_disp(o_e0, o_e40)}")

    # Check occluder/dropped static objects 3D bounds from front depth at t=0
    ff0 = pg.frame_from_h5(g[ts[0]], "front", 0)
    sf0 = pg.detect(ff0)
    if sf0.dropped:
        print("  Dropped (occluder/static) objects at t=0 front:")
        for o in sf0.dropped:
            print(f"    xy=({o.xy[0]:.3f},{o.xy[1]:.3f}), top={o.top*1000:.0f}mm, L={o.length*1000:.0f}mm, W={o.width*1000:.0f}mm, A={o.area*1e4:.1f}cm2, bbox={o.bbox}")

    # Measure exact button press kinematics at end of exec
    eefs = np.array([np.asarray(g[k]["obs"]["eef_state"][()], dtype=float).ravel() for k in ts])
    fingers = np.array([float(np.asarray(g[k]["obs"]["gripper_state"][()], dtype=float).mean()) for k in ts])
    # Button press: last 60 steps
    print(f"  Button press tail (last 10 steps): z={np.round(eefs[-10:, 2], 3).tolist()}, f={np.round(fingers[-10:], 4).tolist()}")
    print(f"  Final TCP xyz={np.round(eefs[-1, :3], 4).tolist()}, rpy={np.round(eefs[-1, 3:6], 3).tolist()}")


def main():
    with h5py.File(H5_PATH, "r") as f:
        for ep in sorted(f.keys()):
            analyze_ep(f, ep)


if __name__ == "__main__":
    main()
