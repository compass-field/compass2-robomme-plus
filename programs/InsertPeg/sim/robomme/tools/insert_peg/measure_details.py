#!/usr/bin/env python3
"""Detailed geometric & kinematic measurements on InsertPeg Plus demos."""
import json
import sys
from pathlib import Path
import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tasks import plus_geo as pg

H5_PATH = Path("<PLUS_DEMOS_DIR>/h5/record_dataset_InsertPeg.h5")


def rot_yaw(rpy):
    return float(rpy[2])


def measure_ep(f, ep_name):
    g = f[ep_name]
    meta = json.loads(g["setup/episode_metadata"][()])
    tkeys = [k for k in g.keys() if k.startswith("timestep_")]
    n = len(tkeys)
    is_vid = np.array([bool(g[f"timestep_{t}/info/is_video_demo"][()]) for t in range(n)])
    nv = int(is_vid.sum())
    eefs = np.array([g[f"timestep_{t}/obs/eef_state"][()] for t in range(n)], dtype=float)
    fingers = np.array([np.mean(g[f"timestep_{t}/obs/gripper_state"][()]) for t in range(n)], dtype=float)
    sgs = []
    for t in range(n):
        s = g[f"timestep_{t}/info/simple_subgoal"][()]
        sgs.append(s.decode() if isinstance(s, bytes) else s)

    # Compare t=0 (VID start) vs t=nv (EXE start) objects
    sc_v0 = pg.detect(pg.frame_from_h5(g["timestep_0"], "front", step=0))
    sc_e0 = pg.detect(pg.frame_from_h5(g[f"timestep_{nv}"], "front", step=nv))

    print(f"\n=== {ep_name} ({meta.get('difficulty')}) nv={nv} n={n} ===")
    print(f"V0 objs={len(sc_v0.objects)}, E0 objs={len(sc_e0.objects)}")
    for ob_v in sc_v0.objects:
        # match nearest in E0
        best = min(sc_e0.objects, key=lambda o: np.linalg.norm(np.array(o.xy) - np.array(ob_v.xy)))
        d = np.linalg.norm(np.array(best.xy) - np.array(ob_v.xy))
        print(f"  V0#{ob_v.id} -> E0#{best.id} dist={d*1000:.1f}mm | xy=({ob_v.xy[0]:+.3f},{ob_v.xy[1]:+.3f}) top={ob_v.top:.3f} L={ob_v.length*100:.1f}cm W={ob_v.width*100:.1f}cm yaw={np.degrees(ob_v.yaw):+.1f}deg col={ob_v.colour['name']}")

    # Find grasp & insert phases in VID and EXE
    for phase_name, t0, t1 in [("VID", 0, nv), ("EXE", nv, n)]:
        closed_idx = np.where(fingers[t0:t1] < 0.025)[0] + t0
        g_close = int(closed_idx[0]) if len(closed_idx) else -1
        # When does z start rising after g_close?
        lift_start = -1
        if g_close >= 0:
            z0 = eefs[g_close, 2]
            for t in range(g_close, t1):
                if eefs[t, 2] > z0 + 0.003:
                    lift_start = t
                    break
        # Max z during carry
        carry_slice = eefs[g_close:t1, 2] if g_close >= 0 else eefs[t0:t1, 2]
        max_z = float(carry_slice.max())
        # When does z drop back below 0.08 during insert?
        ins_start = -1
        if g_close >= 0:
            peak_t = int(np.argmax(eefs[g_close:t1, 2])) + g_close
            for t in range(peak_t, t1):
                if eefs[t, 2] < 0.08:
                    ins_start = t
                    break
        print(f"  [{phase_name}] close={g_close} (z={eefs[g_close,2]:.4f}, rpy={np.round(eefs[g_close,3:],3)}) "
              f"dwell={lift_start-g_close if lift_start>=0 else -1} lift_max_z={max_z:.4f}")
        if ins_start >= 0:
            # Find box in E0 (top > 0.05)
            boxes = [o for o in sc_e0.objects if o.top > 0.05]
            box = boxes[0]
            p_start = eefs[ins_start, :3]
            p_end = eefs[t1 - 1, :3]
            move_vec = p_end[:2] - p_start[:2]
            print(f"    insert_low@{ins_start}: p_start={np.round(p_start,4)} -> p_end={np.round(p_end,4)} "
                  f"delta_xy={np.round(move_vec,4)} (dist={np.linalg.norm(move_vec)*100:.1f}cm) "
                  f"rpy_end={np.round(eefs[t1-1,3:],3)} | box_xy={np.round(box.xy,4)} box_yaw={np.degrees(box.yaw):+.1f}deg")
            # Also check z during insertion low phase
            z_low = eefs[ins_start:t1, 2]
            print(f"    insert z min={z_low.min():.4f} max={z_low.max():.4f} final={z_low[-1]:.4f}")
            # Check subgoal at grasp and end
            print(f"    sg@close={sgs[g_close]!r}, sg@end={sgs[t1-1]!r}")


with h5py.File(H5_PATH, "r") as f:
    for ep in sorted(f.keys()):
        measure_ep(f, ep)
