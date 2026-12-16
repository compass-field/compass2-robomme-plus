#!/usr/bin/env python3
"""Track all targets and cubes across the entire conditioning video of all 3 Plus H5 demos."""
import sys
from pathlib import Path
import h5py
import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))
from tasks import plus_geo as pg

H5_PATH = Path("<DEV_ROOT>/vpb/demos/h5/record_dataset_VideoPlaceButton.h5")


def classify_objects(sc):
    targets, cubes, buttons = [], [], []
    for o in sc.objects:
        if o.top < 0.018 and o.area > 0.0025:
            targets.append(o)
        elif o.top >= 0.028 and o.area < 0.0032:
            cubes.append(o)
        elif o.top >= 0.020 and o.area >= 0.0035:
            buttons.append(o)
    return targets, cubes, buttons


def track_targets_and_check_motion(ep_name, g, stride=4):
    n_demo = int(g.attrs["demonstration_frames"])
    diff = g["setup"]["difficulty"][()].decode()
    print(f"\n================ {ep_name} ({diff}) n_demo={n_demo} stride={stride} ================")

    ts0 = g["timestep_0"]
    sc0 = pg.detect(pg.frame_from_h5(ts0, "front"), h_min=0.004)
    targets0, cubes0, buttons0 = classify_objects(sc0)
    print(f"t=0: {len(targets0)} targets, {len(cubes0)} cubes, {len(buttons0)} buttons")
    for i, t_obj in enumerate(targets0):
        print(f"  T{i}: xy=({t_obj.xy[0]:+.3f},{t_obj.xy[1]:+.3f}) top={t_obj.top:.3f} area={t_obj.area:.5f} col={t_obj.colour['name']} rgb={tuple(int(x) for x in t_obj.colour['rgb'])}")
    for i, c_obj in enumerate(cubes0):
        print(f"  C{i}: xy=({c_obj.xy[0]:+.3f},{c_obj.xy[1]:+.3f}) top={c_obj.top:.3f} area={c_obj.area:.5f} col={c_obj.colour['name']} rgb={tuple(int(x) for x in c_obj.colour['rgb'])}")
    for i, b_obj in enumerate(buttons0):
        print(f"  B{i}: xy=({b_obj.xy[0]:+.3f},{b_obj.xy[1]:+.3f}) top={b_obj.top:.3f} area={b_obj.area:.5f} col={b_obj.colour['name']}")

    tracks = {i: [np.array(t_obj.xy, dtype=float)] for i, t_obj in enumerate(targets0)}
    last_xy = {i: np.array(t_obj.xy, dtype=float) for i, t_obj in enumerate(targets0)}
    last_t = {i: 0 for i in range(len(targets0))}
    vel = {i: np.zeros(2) for i in range(len(targets0))}
    moving_windows = []

    for t in range(stride, n_demo, stride):
        ts = g[f"timestep_{t}"]
        sc = pg.detect(pg.frame_from_h5(ts, "front"), h_min=0.004)
        tgts, cbs, _ = classify_objects(sc)
        if not tgts:
            continue
        tids = sorted(last_xy.keys())
        pts = np.array([o.xy for o in tgts], dtype=float)
        pred = np.array([last_xy[i] + vel[i] * min(t - last_t[i], 10) for i in tids], dtype=float)
        D = np.linalg.norm(pred[:, None, :] - pts[None, :, :], axis=2)
        ri, ci = linear_sum_assignment(D)
        moved = []
        for r, c in zip(ri, ci):
            tid = tids[r]
            if D[r, c] < 0.08:
                new_xy = pts[c]
                dt = max(1, t - last_t[tid])
                disp = float(np.linalg.norm(new_xy - last_xy[tid]))
                v = (new_xy - last_xy[tid]) / dt
                if disp > 0.006:
                    moved.append((tid, round(disp, 4), [round(float(x), 3) for x in last_xy[tid]], [round(float(x), 3) for x in new_xy]))
                vel[tid] = 0.5 * vel[tid] + 0.5 * v if disp > 0.003 else np.zeros(2)
                last_xy[tid] = new_xy
                last_t[tid] = t
                tracks[tid].append(new_xy)
        if moved:
            sg = ts["info"]["simple_subgoal"][()]
            sg = sg.decode() if isinstance(sg, bytes) else str(sg)
            moving_windows.append((t, len(tgts), moved, sg))

    print(f"\n--- Target motion events (disp > 6mm over {stride} frames) ---")
    for t, nt, mv, sg in moving_windows:
        s = ", ".join(f"T{tid}:{d:.3f}m({p0[0]:+.3f},{p0[1]:+.3f}->{p1[0]:+.3f},{p1[1]:+.3f})" for tid, d, p0, p1 in mv)
        print(f"  t={t:4d} (n_tgts={nt}) [{sg[:26]:26s}]: {s}")

    print("\n--- Final Target Mapping (t=0 -> t=end) ---")
    for i in range(len(targets0)):
        p0 = targets0[i].xy
        p1 = last_xy[i]
        d = np.linalg.norm(np.array(p0) - p1)
        dists = [np.linalg.norm(p1 - np.array(targets0[j].xy)) for j in range(len(targets0))]
        j_end = int(np.argmin(dists))
        print(f"  T{i} start=({p0[0]:+.3f},{p0[1]:+.3f}) -> end=({p1[0]:+.3f},{p1[1]:+.3f}) moved={d:.3f}m (now at slot T{j_end}, err={dists[j_end]:.3f}m)")


def main():
    with h5py.File(H5_PATH, "r") as f:
        for ep in sorted(f.keys()):
            track_targets_and_check_motion(ep, f[ep], stride=4)


if __name__ == "__main__":
    main()
