#!/usr/bin/env python3
"""Inspect 4-slot swaps, occluded swaps, cube trajectories, and episode_2 t=860..1060."""
import sys
from pathlib import Path
import h5py
import numpy as np

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))
from tasks import plus_geo as pg

H5_PATH = Path("<DEV_ROOT>/vpb/demos/h5/record_dataset_VideoPlaceButton.h5")


def inspect_window(g, ep_name, t0, t1, slots, ring_rgb):
    K = np.asarray(g["setup"]["front_camera_intrinsic"][()], dtype=float)
    ext = np.asarray(g["timestep_0"]["obs"]["front_camera_extrinsic"][()], dtype=float)
    print(f"\n--- {ep_name} swap window t={t0}..{t1} ---")
    for t in range(t0, t1 + 1, 4):
        obs = g[f"timestep_{t}"]["obs"]
        fr = pg.frame_from_h5(g[f"timestep_{t}"], "front")
        sc = pg.detect(fr, h_min=0.004)
        tgts = [o for o in sc.objects if o.top < 0.018 and o.area > 0.0025]
        # Find detected targets that are NOT near any fixed slot (> 2.5cm away) -> moving targets!
        moving = []
        at_slot = []
        for o in tgts:
            xy = np.array(o.xy)
            dists = np.linalg.norm(slots - xy, axis=1)
            j = int(np.argmin(dists))
            if dists[j] < 0.025:
                at_slot.append(f"S{j}")
            else:
                moving.append((round(float(xy[0]), 3), round(float(xy[1]), 3), f"nearS{j}({dists[j]:.2f})"))
        missing = [f"S{i}" for i in range(len(slots)) if f"S{i}" not in at_slot]
        print(f"  t={t:4d}: missing={missing} moving({len(moving)})={moving}")


def main():
    with h5py.File(H5_PATH, "r") as f:
        # 1) episode_1 4-slot swap at t=628..650
        g1 = f["episode_1"]
        sc1 = pg.detect(pg.frame_from_h5(g1["timestep_0"], "front"), h_min=0.004)
        slots1 = np.array([o.xy for o in sc1.objects if o.top < 0.018 and o.area > 0.0025])
        rgb1 = np.median([o.colour["rgb"] for o in sc1.objects if o.top < 0.018 and o.area > 0.0025], axis=0)
        inspect_window(g1, "episode_1 (4-slot)", 616, 664, slots1, rgb1)

        # 2) episode_2 4-slot swap at t=936..956 and occluded swap at t=1444..1484 and t=1490..1530
        g2 = f["episode_2"]
        sc2 = pg.detect(pg.frame_from_h5(g2["timestep_0"], "front"), h_min=0.004)
        slots2 = np.array([o.xy for o in sc2.objects if o.top < 0.018 and o.area > 0.0025])
        rgb2 = np.median([o.colour["rgb"] for o in sc2.objects if o.top < 0.018 and o.area > 0.0025], axis=0)
        inspect_window(g2, "episode_2 (4-slot t=936)", 924, 972, slots2, rgb2)
        inspect_window(g2, "episode_2 (occluded t=1452)", 1440, 1484, slots2, rgb2)
        inspect_window(g2, "episode_2 (occluded t=1498)", 1486, 1532, slots2, rgb2)

        # 3) Check episode_2 green cube pick/drop at t=850..1060
        print("\n--- episode_2 green cube EEF trajectory t=860..1050 ---")
        for t in range(860, 1051, 15):
            obs = g2[f"timestep_{t}"]["obs"]
            eef = obs["eef_state"][()][:3]
            g_w = obs["gripper_state"][()][0]
            sg = g2[f"timestep_{t}"]["info"]["simple_subgoal"][()].decode()
            print(f"  t={t:4d}: eef=({eef[0]:+.3f},{eef[1]:+.3f},{eef[2]:+.3f}) grip={g_w:.3f} | {sg}")


if __name__ == "__main__":
    main()
