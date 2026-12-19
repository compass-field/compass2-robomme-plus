#!/usr/bin/env python3
"""Dissect all 25 offline training demonstrations in record_dataset_BinFill.h5."""
from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np

ROB_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROB_DIR))

from tasks.plus_geo import Frame, detect  # noqa: E402

H5_PATH = Path("$ROBOMME_STD_DIR/tasks/t1_bf/demos/record_dataset_BinFill.h5")


def make_frame(ep, t, cam="front"):
    return Frame(
        rgb=np.asarray(ep[f"{cam}_rgb"][t]),
        depth=np.asarray(ep[f"{cam}_depth"][t]),
        extrinsic=np.asarray(ep[f"{cam}_extrinsic"][t], dtype=float),
        K=np.asarray(ep[f"{cam}_K"][()], dtype=float),
        q=np.asarray(ep["joints"][t], dtype=float),
        eef=np.asarray(ep["tcp"][t], dtype=float),
        finger=float(ep["fingers"][t][0]),
        cam=cam,
        step=int(t),
    )


def analyze():
    with h5py.File(H5_PATH, "r") as f:
        ep_names = sorted(f.keys(), key=lambda s: int(s.split("_")[1]))
        print(f"Total episodes: {len(ep_names)}\n")

        goals = []
        demo_lens = []
        exec_lens = []
        bin_xys, btn_xys = [], []
        cube_tops, cube_areas = [], []
        grasp_zs, lift_zs, drop_zs, press_zs = [], [], [], []
        hold_fingers = []

        for name in ep_names:
            ep = f[name]
            goal = ep.attrs["goal"]
            diff = ep.attrs["difficulty"]
            is_demo = np.asarray(ep["is_demo"][()], dtype=bool)
            n_total = len(is_demo)
            n_demo = int(is_demo.sum())
            t0 = n_demo  # first execution step
            goals.append((name, diff, n_demo, n_total - n_demo, goal))
            demo_lens.append(n_demo)
            exec_lens.append(n_total - n_demo)

            tcp = np.asarray(ep["tcp"][()], dtype=float)
            fingers = np.asarray(ep["fingers"][()], dtype=float)[:, 0]
            jact = np.asarray(ep["joint_action"][()], dtype=float)
            gcmd = jact[:, 7]

            # Detect on reset frame t0 (and frame 0 if demo exists)
            fr0 = make_frame(ep, t0, "front")
            sc0 = detect(fr0)

            # Find gripper close/open transitions during execution
            exec_gcmd = gcmd[t0:]
            exec_tcp = tcp[t0:]
            exec_f = fingers[t0:]
            closes = np.where((exec_gcmd[:-1] > 0) & (exec_gcmd[1:] < 0))[0] + 1
            opens = np.where((exec_gcmd[:-1] < 0) & (exec_gcmd[1:] > 0))[0] + 1

            # Also check end-of-episode low-z motion (button press)
            # Find local minima in z during execution
            print(f"=== {name} ({diff}) | demo={n_demo}, exec={n_total - n_demo} | goal: {goal!r}")
            print(f"  front_K diag: {np.diag(ep['front_K'][()]).tolist()}, wrist_K diag: {np.diag(ep['wrist_K'][()]).tolist()}")
            print(f"  reset tcp={np.round(exec_tcp[0, :3], 4).tolist()}, finger={exec_f[0]:.4f}")
            print(f"  plane={np.round(sc0.plane, 4).tolist()} inliers={sc0.plane_inliers:.3f} warns={sc0.warnings}")
            print(f"  detected ({len(sc0.objects)} objs, {len(sc0.dropped)} dropped):")
            for o in sc0.objects:
                print(f"    id={o.id:2d} kind={o.kind:6s} shape={o.shape:9s} col={o.colour['name']:7s} "
                      f"rgb={o.colour['rgb']} xy={np.round(o.xy, 3).tolist()} top={o.top:.3f} "
                      f"area={o.area*1e4:.1f}cm2 L={o.length:.3f} W={o.width:.3f} split={o.split!r}")
            for o in sc0.dropped:
                print(f"    [DROP] kind={o.kind:8s} shape={o.shape:9s} col={o.colour['name']:7s} "
                      f"xy={np.round(o.xy, 3).tolist()} top={o.top:.3f} area={o.area*1e4:.1f}cm2")

            print(f"  closes at exec steps: {closes.tolist()}, opens at: {opens.tolist()}")
            for c in closes:
                c_end = min(len(exec_tcp) - 1, c + 15)
                f_after = float(np.median(exec_f[c + 5:c_end + 1])) if c + 5 < len(exec_f) else float(exec_f[c])
                grasp_zs.append(float(exec_tcp[c, 2]))
                if f_after > 0.01:
                    hold_fingers.append(f_after)
                print(f"    CLOSE t={c:3d}: tcp={np.round(exec_tcp[c, :3], 4).tolist()} finger_after={f_after:.4f}")
            for o_idx in opens:
                drop_zs.append(float(exec_tcp[o_idx, 2]))
                print(f"    OPEN  t={o_idx:3d}: tcp={np.round(exec_tcp[o_idx, :3], 4).tolist()}")

            # Last 80 steps min z (likely button press)
            tail_start = max(0, len(exec_tcp) - 100)
            min_z_idx = tail_start + int(np.argmin(exec_tcp[tail_start:, 2]))
            press_zs.append(float(exec_tcp[min_z_idx, 2]))
            print(f"    TAIL MIN_Z t={min_z_idx:3d}: tcp={np.round(exec_tcp[min_z_idx, :3], 4).tolist()} "
                  f"gcmd={exec_gcmd[min_z_idx]:.1f} finger={exec_f[min_z_idx]:.4f}")

            # If there is a demo video, check what happens in the demo video!
            if n_demo > 0:
                demo_tcp = tcp[:n_demo]
                demo_gcmd = gcmd[:n_demo]
                d_closes = np.where((demo_gcmd[:-1] > 0) & (demo_gcmd[1:] < 0))[0] + 1
                d_opens = np.where((demo_gcmd[:-1] < 0) & (demo_gcmd[1:] > 0))[0] + 1
                print(f"  DEMO video: len={n_demo}, closes={d_closes.tolist()}, opens={d_opens.tolist()}")

        print("\n=== SUMMARY ===")
        print(f"Unique goals ({len(set(g[4] for g in goals))}):")
        for g in sorted(set(g[4] for g in goals)):
            cnt = sum(1 for x in goals if x[4] == g)
            print(f"  [{cnt:2d}x] {g!r}")
        print(f"Demo lens: min={min(demo_lens)}, max={max(demo_lens)}")
        print(f"Exec lens: min={min(exec_lens)}, max={max(exec_lens)}, med={np.median(exec_lens):.0f}")
        if grasp_zs:
            print(f"Grasp Z: min={min(grasp_zs):.4f}, med={np.median(grasp_zs):.4f}, max={max(grasp_zs):.4f}")
        if hold_fingers:
            print(f"Hold finger: min={min(hold_fingers):.4f}, med={np.median(hold_fingers):.4f}, max={max(hold_fingers):.4f}")
        if drop_zs:
            print(f"Drop Z: min={min(drop_zs):.4f}, med={np.median(drop_zs):.4f}, max={max(drop_zs):.4f}")
        if press_zs:
            print(f"Tail min Z (press): min={min(press_zs):.4f}, med={np.median(press_zs):.4f}, max={max(press_zs):.4f}")


if __name__ == "__main__":
    analyze()
