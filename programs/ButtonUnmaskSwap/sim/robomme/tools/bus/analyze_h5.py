#!/usr/bin/env python3
"""Comprehensive analysis of all 25 offline training demos of ButtonUnmaskSwap."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import h5py
import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT))

from tasks import plus_geo as geo

H5_PATH = Path("$ROBOMME_STD_DIR/tasks/t1_bus/demos/record_dataset_ButtonUnmaskSwap.h5")


def make_frame(ep, idx, cam="front"):
    return geo.Frame(
        rgb=np.asarray(ep[f"{cam}_rgb"][idx]),
        depth=np.asarray(ep[f"{cam}_depth"][idx]),
        extrinsic=np.asarray(ep[f"{cam}_extrinsic"][idx], dtype=float),
        K=np.asarray(ep[f"{cam}_K"][()], dtype=float),
        q=np.asarray(ep["joints"][idx], dtype=float),
        eef=np.asarray(ep["tcp"][idx], dtype=float),
        finger=float(ep["fingers"][idx, 0]),
        cam=cam,
        step=int(idx),
    )


def parse_goal(goal: str) -> list[str]:
    """Extract ordered target cube colours from the task goal string."""
    return re.findall(r"hiding the (\w+) cube", goal.lower())


def analyze_all():
    with h5py.File(H5_PATH, "r") as f:
        ep_keys = sorted(f.keys(), key=lambda s: int(s.split("_")[1]))
        print(f"=== Analyzing {len(ep_keys)} episodes ===\n")

        btn_areas, btn_tops, btn_xs = [], [], []
        cube_areas, cube_tops, cube_xs = [], [], []
        cont_areas, cont_tops, cont_xs = [], [], []
        grasp_zs, grasp_fingers, lift_zs, press_zs, press_fingers = [], [], [], [], []
        mask_appear_steps = []

        for k in ep_keys:
            ep = f[k]
            goal = str(ep.attrs["goal"])
            diff = str(ep.attrs["difficulty"])
            targets = parse_goal(goal)
            n = len(ep["tcp"])
            tcp = np.asarray(ep["tcp"])
            fingers = np.asarray(ep["fingers"][:, 0])
            cmd_g = np.asarray(ep["joint_action"][:, 7])

            # Frame 0 detection
            sc0 = geo.detect(make_frame(ep, 0, "front"))
            btns0 = [o for o in sc0.objects if o.colour["achromatic"] and o.area > 0.0025]
            cubes0 = [o for o in sc0.objects if not o.colour["achromatic"]]
            other0 = [o for o in sc0.objects if o not in btns0 and o not in cubes0]
            for b in btns0:
                btn_areas.append(b.area * 1e4)
                btn_tops.append(b.top)
                btn_xs.append(b.xy[0])
            for c in cubes0:
                cube_areas.append(c.area * 1e4)
                cube_tops.append(c.top)
                cube_xs.append(c.xy[0])

            # Find exact step when containers appear (cubes become covered / achromatic count jumps)
            t_mask = None
            n_cont = 0
            for t in range(1, min(100, n)):
                sc = geo.detect(make_frame(ep, t, "front"))
                # Count non-button objects (or objects not within 0.04m of btns0)
                non_btn = [o for o in sc.objects if all(np.linalg.norm(np.array(o.xy) - np.array(b.xy)) > 0.05 for b in btns0)]
                achrom_non_btn = [o for o in non_btn if o.colour["achromatic"] and o.top > 0.04]
                if len(achrom_non_btn) >= len(cubes0):
                    t_mask = t
                    n_cont = len(achrom_non_btn)
                    for co in achrom_non_btn:
                        cont_areas.append(co.area * 1e4)
                        cont_tops.append(co.top)
                        cont_xs.append(co.xy[0])
                    break
            mask_appear_steps.append(t_mask)

            # Find button press events (tcp near buttons and low z)
            presses = []
            for bi, b in enumerate(btns0):
                d_xy = np.linalg.norm(tcp[:, :2] - np.array(b.xy)[None], axis=1)
                near = np.where((d_xy < 0.04) & (tcp[:, 2] < 0.06))[0]
                if len(near):
                    tmin = near[np.argmin(tcp[near, 2])]
                    presses.append((int(tmin), float(tcp[tmin, 2]), float(fingers[tmin]), float(d_xy[tmin])))
                    press_zs.append(float(tcp[tmin, 2]))
                    press_fingers.append(float(fingers[tmin]))

            # Find grasp events (cmd_g transitions from +1 to -1 while tcp away from buttons)
            grasps = []
            for t in range(1, n):
                if cmd_g[t - 1] > 0 and cmd_g[t] < 0:
                    d_btn = min(np.linalg.norm(tcp[t, :2] - np.array(b.xy)) for b in btns0) if btns0 else 1.0
                    if d_btn > 0.06:
                        # check finger 10 steps later
                        t_chk = min(t + 10, n - 1)
                        grasps.append((t, float(tcp[t, 0]), float(tcp[t, 1]), float(tcp[t, 2]), float(fingers[t_chk])))
                        if fingers[t_chk] > 0.005:  # actually holding something
                            grasp_zs.append(float(tcp[t, 2]))
                            grasp_fingers.append(float(fingers[t_chk]))
                            # find max z in next 40 steps
                            lift_zs.append(float(tcp[t:min(t + 40, n), 2].max()))

            cube_cols = sorted(c.colour["name"] for c in cubes0)
            print(f"{k:11s} ({diff:6s}) targets={targets} | t0: {len(btns0)} btns, {len(cubes0)} cubes({','.join(cube_cols)}), "
                  f"other={len(other0)} | mask@t={t_mask} ({n_cont} conts) | "
                  f"presses={[(p[0], round(p[1],3)) for p in sorted(presses)]} | "
                  f"grasps={[(g[0], round(g[3],3), round(g[4],4)) for g in grasps]}")

        print("\n=== Geometry & Kinematics Summary ===")
        print(f"Buttons:    area={np.min(btn_areas):.1f}..{np.max(btn_areas):.1f} cm2, "
              f"top={np.min(btn_tops):.3f}..{np.max(btn_tops):.3f} m, x={np.min(btn_xs):.3f}..{np.max(btn_xs):.3f}")
        print(f"Cubes:      area={np.min(cube_areas):.1f}..{np.max(cube_areas):.1f} cm2, "
              f"top={np.min(cube_tops):.3f}..{np.max(cube_tops):.3f} m, x={np.min(cube_xs):.3f}..{np.max(cube_xs):.3f}")
        print(f"Containers: area={np.min(cont_areas):.1f}..{np.max(cont_areas):.1f} cm2, "
              f"top={np.min(cont_tops):.3f}..{np.max(cont_tops):.3f} m, x={np.min(cont_xs):.3f}..{np.max(cont_xs):.3f}")
        print(f"Mask appear steps: {sorted(set(mask_appear_steps))}")
        print(f"Button press z: {np.min(press_zs):.4f}..{np.max(press_zs):.4f}, finger: {np.min(press_fingers):.4f}..{np.max(press_fingers):.4f}")
        print(f"Container grasp z: {np.min(grasp_zs):.4f}..{np.max(grasp_zs):.4f}, "
              f"held finger: {np.min(grasp_fingers):.4f}..{np.max(grasp_fingers):.4f}, "
              f"lift z: {np.min(lift_zs):.4f}..{np.max(lift_zs):.4f}")


if __name__ == "__main__":
    analyze_all()
