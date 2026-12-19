#!/usr/bin/env python3
"""Offline analysis of all 25 training demonstrations for VideoPlaceOrder."""
from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]  # sim/robomme
sys.path.insert(0, str(ROOT))

from tasks import plus_geo  # noqa: E402

H5_PATH = Path("$ROBOMME_STD_DIR/tasks/t1_vpo/demos/record_dataset_VideoPlaceOrder.h5")


def gripper_events(fingers: np.ndarray, tcp: np.ndarray, close_th=0.025, open_th=0.035):
    """Find close/open transitions in a trajectory segment."""
    f = fingers[:, 0]
    events = []
    closed = f[0] < close_th
    for t in range(1, len(f)):
        if not closed and f[t] < close_th:
            closed = True
            events.append(("CLOSE", t, tcp[t, :3].copy(), float(f[t])))
        elif closed and f[t] > open_th:
            closed = False
            events.append(("OPEN", t, tcp[t, :3].copy(), float(f[t])))
    return events


def main():
    with h5py.File(H5_PATH, "r") as f:
        ep_names = sorted(f.keys(), key=lambda s: int(s.split("_")[1]))
        print(f"Total episodes: {len(ep_names)}\n")

        goals = []
        demo_lens, exec_lens = [], []
        exec_grasp_zs, exec_lift_zs, exec_place_zs, exec_finger_closed = [], [], [], []

        for name in ep_names:
            g = f[name]
            goal = str(g.attrs["goal"])
            diff = str(g.attrs.get("difficulty", ""))
            is_demo = np.asarray(g["is_demo"][()], dtype=bool)
            n_demo = int(is_demo.sum())
            n_exec = int((~is_demo).sum())
            demo_lens.append(n_demo)
            exec_lens.append(n_exec)
            goals.append((name, diff, goal))

            tcp = np.asarray(g["tcp"][()], dtype=float)
            fingers = np.asarray(g["fingers"][()], dtype=float)
            joints = np.asarray(g["joints"][()], dtype=float)
            rgb = np.asarray(g["front_rgb"][()])
            depth = np.asarray(g["front_depth"][()])
            ext = np.asarray(g["front_extrinsic"][()], dtype=float)
            K = np.asarray(g["front_K"][()], dtype=float)

            demo_ev = gripper_events(fingers[:n_demo], tcp[:n_demo])
            exec_ev = gripper_events(fingers[n_demo:], tcp[n_demo:])

            # Detect objects at reset frame (first exec frame)
            r_idx = n_demo
            fr = plus_geo.Frame(
                rgb=rgb[r_idx], depth=depth[r_idx], extrinsic=ext[r_idx], K=K,
                q=joints[r_idx], eef=tcp[r_idx], finger=float(fingers[r_idx, 0]), cam="front", step=0
            )
            sc = plus_geo.detect(fr)

            print(f"=== {name} [{diff}] demo={n_demo} exec={n_exec} ===")
            print(f"  goal: {goal}")
            print(f"  demo events ({len(demo_ev)}):")
            for kind, t, p, fg in demo_ev:
                print(f"    t={t:4d} {kind:5s} p=({p[0]:+.3f}, {p[1]:+.3f}, {p[2]:+.3f}) f={fg:.4f}")
            print(f"  exec events ({len(exec_ev)}):")
            for kind, t, p, fg in exec_ev:
                print(f"    t={t:4d} {kind:5s} p=({p[0]:+.3f}, {p[1]:+.3f}, {p[2]:+.3f}) f={fg:.4f}")

            # Collect exec kinematics stats
            if len(exec_ev) >= 2:
                t_cl = exec_ev[0][1]
                t_op = exec_ev[1][1]
                exec_grasp_zs.append(exec_ev[0][2][2])
                exec_place_zs.append(exec_ev[1][2][2])
                exec_lift_zs.append(float(tcp[n_demo + t_cl : n_demo + t_op, 2].max()))
                exec_finger_closed.append(float(np.median(fingers[n_demo + t_cl + 5 : n_demo + t_op - 2, 0])))

            print(f"  reset plus_geo objects ({len(sc.objects)}, dropped={len(sc.dropped)}, plane={np.round(sc.plane,4)}):")
            for o in sc.objects:
                print(f"    id={o.id} xy=({o.xy[0]:+.3f},{o.xy[1]:+.3f}) top={o.top*1000:.1f}mm "
                      f"area={o.area*1e4:.1f}cm2 L={o.length*1000:.0f}mm W={o.width*1000:.0f}mm "
                      f"kind={o.kind} shape={o.shape} col={o.colour['name']} rgb={o.colour['rgb']}")
            if sc.dropped:
                for o in sc.dropped:
                    print(f"    [DROP] xy=({o.xy[0]:+.3f},{o.xy[1]:+.3f}) top={o.top*1000:.1f}mm "
                          f"area={o.area*1e4:.1f}cm2 kind={o.kind} col={o.colour['name']}")

        print("\n=== SUMMARY ===")
        print(f"demo_len: min={min(demo_lens)}, max={max(demo_lens)}, median={np.median(demo_lens):.0f}")
        print(f"exec_len: min={min(exec_lens)}, max={max(exec_lens)}, median={np.median(exec_lens):.0f}")
        if exec_grasp_zs:
            print(f"exec grasp z: min={min(exec_grasp_zs):.4f}, max={max(exec_grasp_zs):.4f}, med={np.median(exec_grasp_zs):.4f}")
            print(f"exec lift  z: min={min(exec_lift_zs):.4f}, max={max(exec_lift_zs):.4f}, med={np.median(exec_lift_zs):.4f}")
            print(f"exec place z: min={min(exec_place_zs):.4f}, max={max(exec_place_zs):.4f}, med={np.median(exec_place_zs):.4f}")
            print(f"exec closed finger: min={min(exec_finger_closed):.4f}, max={max(exec_finger_closed):.4f}, med={np.median(exec_finger_closed):.4f}")
        print("\nAll unique goal patterns:")
        for _, d, gl in goals:
            print(f"  [{d:6s}] {gl}")


if __name__ == "__main__":
    main()
