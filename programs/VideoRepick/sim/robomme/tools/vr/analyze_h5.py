#!/usr/bin/env python3
"""Offline analysis of all 25 training demonstrations for VideoRepick."""
from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np

CODE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_DIR))

from tasks import plus_geo  # noqa: E402

H5_PATH = Path("$ROBOMME_STD_DIR/tasks/t1_vr/demos/record_dataset_VideoRepick.h5")


def make_frame(ep, idx: int, cam: str = "front") -> plus_geo.Frame:
    return plus_geo.Frame(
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


def find_grasp_events(tcp: np.ndarray, fingers: np.ndarray, cmd: np.ndarray | None = None):
    """Find closed-gripper segments (grasps) and low-z button presses."""
    f = fingers[:, 0]
    # Find intervals where finger drops below 0.032 (closing/grasping)
    closed = f < 0.032
    segs = []
    i = 0
    n = len(f)
    while i < n:
        if closed[i]:
            j = i
            while j < n and closed[j]:
                j += 1
            if j - i >= 5:
                seg_tcp = tcp[i:j]
                seg_f = f[i:j]
                # Find point of initial closure (when finger crosses 0.032)
                min_z_idx = int(np.argmin(seg_tcp[:, 2]))
                max_z_idx = int(np.argmax(seg_tcp[:, 2]))
                segs.append({
                    "start": i,
                    "end": j,
                    "len": j - i,
                    "start_xyz": tcp[i, :3],
                    "end_xyz": tcp[j - 1, :3],
                    "min_z": float(seg_tcp[min_z_idx, 2]),
                    "min_z_xy": seg_tcp[min_z_idx, :2],
                    "max_z": float(seg_tcp[max_z_idx, 2]),
                    "med_finger": float(np.median(seg_f)),
                    "min_finger": float(np.min(seg_f)),
                })
            i = j
        else:
            i += 1
    return segs


def main():
    with h5py.File(H5_PATH, "r") as hf:
        ep_names = sorted(hf.keys(), key=lambda s: int(s.split("_")[1]))
        print(f"Total episodes: {len(ep_names)}")
        goals = {}
        diffs = {}
        for name in ep_names:
            ep = hf[name]
            goal = str(ep.attrs["goal"])
            diff = str(ep.attrs["difficulty"])
            goals[goal] = goals.get(goal, 0) + 1
            diffs[diff] = diffs.get(diff, 0) + 1

        print("\n=== Difficulties ===")
        for k, v in sorted(diffs.items()):
            print(f"  {k}: {v}")
        print("\n=== Unique Goals ===")
        for g, c in sorted(goals.items(), key=lambda x: -x[1]):
            print(f"  [{c:2d}] {g}")

        print("\n=== Per-Episode Summary ===")
        for name in ep_names:
            ep = hf[name]
            is_demo = np.asarray(ep["is_demo"][()], dtype=bool)
            n_demo = int(is_demo.sum())
            n_exec = int((~is_demo).sum())
            tcp = np.asarray(ep["tcp"][()], dtype=float)
            fingers = np.asarray(ep["fingers"][()], dtype=float)
            goal = str(ep.attrs["goal"])
            diff = str(ep.attrs["difficulty"])

            demo_segs = find_grasp_events(tcp[:n_demo], fingers[:n_demo])
            exec_segs = find_grasp_events(tcp[n_demo:], fingers[n_demo:])

            # Inspect reset frame (first exec frame = n_demo) with plus_geo
            fr0 = make_frame(ep, n_demo, "front")
            sc0 = plus_geo.detect(fr0)
            objs_str = ", ".join(
                f"({o.colour['name']}:{o.kind}:xy=({o.xy[0]:.3f},{o.xy[1]:.3f}),top={o.top:.3f},a={o.area*1e4:.1f}cm2)"
                for o in sc0.objects
            )
            print(f"\n{name} [{diff}] demo={n_demo} exec={n_exec} | goal={goal}")
            print(f"  demo grasps ({len(demo_segs)}):")
            for s in demo_segs:
                print(f"    [{s['start']:3d}-{s['end']:3d}] start_xy=({s['start_xyz'][0]:.3f},{s['start_xyz'][1]:.3f},z={s['start_xyz'][2]:.3f}) "
                      f"end_xy=({s['end_xyz'][0]:.3f},{s['end_xyz'][1]:.3f},z={s['end_xyz'][2]:.3f}) "
                      f"z=[{s['min_z']:.3f},{s['max_z']:.3f}] f_med={s['med_finger']:.4f} f_min={s['min_finger']:.4f}")
            print(f"  exec grasps ({len(exec_segs)}):")
            for s in exec_segs:
                print(f"    [{s['start']:3d}-{s['end']:3d}] start_xy=({s['start_xyz'][0]:.3f},{s['start_xyz'][1]:.3f},z={s['start_xyz'][2]:.3f}) "
                      f"end_xy=({s['end_xyz'][0]:.3f},{s['end_xyz'][1]:.3f},z={s['end_xyz'][2]:.3f}) "
                      f"z=[{s['min_z']:.3f},{s['max_z']:.3f}] f_med={s['med_finger']:.4f} f_min={s['min_finger']:.4f}")
            # Also check last 60 frames of exec for button press (even if gripper stays open or closed)
            tail_tcp = tcp[n_demo + max(0, n_exec - 80):]
            min_tail = int(np.argmin(tail_tcp[:, 2]))
            print(f"  exec tail min_z={tail_tcp[min_tail, 2]:.3f} at xy=({tail_tcp[min_tail, 0]:.3f},{tail_tcp[min_tail, 1]:.3f}) "
                  f"f={fingers[n_demo + max(0, n_exec - 80) + min_tail, 0]:.4f}")
            print(f"  reset geo ({len(sc0.objects)} objs, plane_z={sc0.plane[2]:.4f}): {objs_str}")


if __name__ == "__main__":
    main()
