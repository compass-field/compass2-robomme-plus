#!/usr/bin/env python3
"""Dissect all 25 offline training demos of PickXtimes from record_dataset_PickXtimes.h5."""
from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tasks import plus_geo as geo

H5_PATH = Path("$ROBOMME_STD_DIR/tasks/t1_px/demos/record_dataset_PickXtimes.h5")


def make_frame(ep, t: int, cam: str = "front") -> geo.Frame:
    return geo.Frame(
        rgb=np.asarray(ep[f"{cam}_rgb"][t]),
        depth=np.asarray(ep[f"{cam}_depth"][t]),
        extrinsic=np.asarray(ep[f"{cam}_extrinsic"][t], dtype=float),
        K=np.asarray(ep[f"{cam}_K"][()], dtype=float),
        q=np.asarray(ep["joints"][t], dtype=float),
        eef=np.asarray(ep["tcp"][t], dtype=float),
        finger=float(ep["fingers"][t, 0]),
        cam=cam,
        step=int(t),
    )


def analyze_trajectory(ep, exec_start: int):
    tcp = np.asarray(ep["tcp"][exec_start:], dtype=float)
    fingers = np.asarray(ep["fingers"][exec_start:, 0], dtype=float)
    cmd_g = np.asarray(ep["joint_action"][exec_start:, 7], dtype=float)
    n = len(tcp)

    # Detect close/open transitions in commanded gripper
    closes = []
    opens = []
    for t in range(1, n):
        if cmd_g[t - 1] > 0 and cmd_g[t] < 0:
            # Find settled finger width a few steps later
            f_after = float(np.min(fingers[t : min(n, t + 20)]))
            closes.append((t, tcp[t, :3].round(4).tolist(), round(float(fingers[t]), 4), round(f_after, 4)))
        elif cmd_g[t - 1] < 0 and cmd_g[t] > 0:
            opens.append((t, tcp[t, :3].round(4).tolist(), round(float(fingers[t]), 4)))

    # Detect lowest z dips after the last open (or overall) to find button press
    last_open_t = opens[-1][0] if opens else 0
    post_z = tcp[last_open_t:, 2]
    min_z_rel = int(np.argmin(post_z))
    press_t = last_open_t + min_z_rel
    press_p = tcp[press_t, :3].round(4).tolist()
    press_g = float(cmd_g[press_t])
    press_f = float(fingers[press_t])

    # Max z during lift phases (between each close and next open)
    lift_zs = []
    for i, (ct, _, _, _) in enumerate(closes):
        next_ot = next((ot for ot, _, _ in opens if ot > ct), n - 1)
        if next_ot > ct:
            lift_zs.append(round(float(np.max(tcp[ct:next_ot, 2])), 4))

    return {
        "n_exec": n,
        "start_tcp": tcp[0, :3].round(4).tolist(),
        "closes": closes,
        "opens": opens,
        "lift_zs": lift_zs,
        "press": (press_t, press_p, round(press_g, 2), round(press_f, 4)),
    }


def main():
    with h5py.File(H5_PATH, "r") as f:
        ep_names = sorted(f.keys(), key=lambda s: int(s.split("_")[1]))
        print(f"Total episodes: {len(ep_names)}")
        goals = set()
        diffs = {}
        demo_lens = []
        exec_lens = []
        k_front_ref = None
        k_wrist_ref = None

        all_close_xy_err = []
        all_press_xy_err = []
        all_table_z = []

        for name in ep_names:
            ep = f[name]
            goal = str(ep.attrs["goal"])
            diff = str(ep.attrs["difficulty"])
            goals.add(goal)
            diffs[diff] = diffs.get(diff, 0) + 1
            is_demo = np.asarray(ep["is_demo"][()], dtype=bool)
            n_demo = int(is_demo.sum())
            n_exec = int((~is_demo).sum())
            demo_lens.append(n_demo)
            exec_lens.append(n_exec)
            exec_start = int(np.argmax(~is_demo))

            fk = np.asarray(ep["front_K"][()], dtype=float)
            wk = np.asarray(ep["wrist_K"][()], dtype=float)
            if k_front_ref is None:
                k_front_ref, k_wrist_ref = fk, wk

            fr = make_frame(ep, exec_start, "front")
            sc = geo.detect(fr)
            all_table_z.append(sc.plane[2])
            traj = analyze_trajectory(ep, exec_start)

            print(f"\n=== {name} (diff={diff}, demo={n_demo}, exec={n_exec}) ===")
            print(f"  goal: {goal}")
            print(f"  plane: {[round(x, 4) for x in sc.plane]} inliers={sc.plane_inliers:.3f} warn={sc.warnings}")
            print(f"  objects ({len(sc.objects)}):")
            for o in sc.objects:
                print(
                    f"    id={o.id} xy={[round(x, 3) for x in o.xy]} top={o.top:.3f} "
                    f"area={o.area*1e4:.1f}cm2 L={o.length:.3f} W={o.width:.3f} "
                    f"shape={o.shape} kind={o.kind} col={o.colour['name']} "
                    f"rgb={o.colour['rgb']} hsv=({o.colour['h']},{o.colour['s']},{o.colour['v']}) "
                    f"split={o.split!r} edge={o.edge}"
                )
            if sc.dropped:
                print(f"  dropped ({len(sc.dropped)}):")
                for o in sc.dropped:
                    print(
                        f"    kind={o.kind} xy={[round(x, 3) for x in o.xy]} top={o.top:.3f} "
                        f"area={o.area*1e4:.1f}cm2 col={o.colour['name']}"
                    )
            print(f"  start_tcp={traj['start_tcp']} lift_zs={traj['lift_zs']}")
            print(f"  closes ({len(traj['closes'])}): {traj['closes']}")
            print(f"  opens  ({len(traj['opens'])}): {traj['opens']}")
            print(f"  press: {traj['press']}")

        print("\n================ SUMMARY ================")
        print(f"Difficulties: {diffs}")
        print(f"Demo lengths: min={min(demo_lens)}, max={max(demo_lens)}")
        print(f"Exec lengths: min={min(exec_lens)}, max={max(exec_lens)}")
        print(f"Table z: min={min(all_table_z):.4f}, max={max(all_table_z):.4f}")
        print(f"front_K:\n{k_front_ref}")
        print(f"wrist_K:\n{k_wrist_ref}")
        print(f"Unique goals ({len(goals)}):")
        for g in sorted(goals):
            print(f"  - {g}")


if __name__ == "__main__":
    main()
