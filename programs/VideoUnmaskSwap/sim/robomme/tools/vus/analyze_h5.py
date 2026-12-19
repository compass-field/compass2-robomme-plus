#!/usr/bin/env python3
"""Dissect all 25 training episodes of VideoUnmaskSwap from the offline H5 file."""
from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np

CODE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_DIR))

from tasks.plus_geo import Frame, detect, GeoTracker, backproject, fit_table

H5_PATH = Path("$ROBOMME_STD_DIR/tasks/t1_vus/demos/record_dataset_VideoUnmaskSwap.h5")


def make_frame(ep, t: int, cam: str = "front") -> Frame:
    return Frame(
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


def analyze_exec(ep):
    is_demo = np.asarray(ep["is_demo"][:], dtype=bool)
    exec_idx = np.nonzero(~is_demo)[0]
    tcp = np.asarray(ep["tcp"][exec_idx], dtype=float)
    fingers = np.asarray(ep["fingers"][exec_idx, 0], dtype=float)
    ja = np.asarray(ep["joint_action"][exec_idx], dtype=float)
    grip_cmd = ja[:, 7]

    # Find close transitions (grip_cmd < 0)
    closes = np.nonzero(grip_cmd < 0)[0]
    first_close = int(closes[0]) if len(closes) else -1
    opens_after = np.nonzero((np.arange(len(grip_cmd)) > first_close) & (grip_cmd > 0))[0] if first_close >= 0 else []

    grasp_xyz = tcp[first_close, :3] if first_close >= 0 else np.full(3, np.nan)
    min_z_idx = int(np.argmin(tcp[:, 2]))
    max_z_after = float(tcp[first_close:, 2].max()) if first_close >= 0 else float(tcp[:, 2].max())
    min_finger = float(fingers[first_close:].min()) if first_close >= 0 else float(fingers.min())
    end_finger = float(fingers[-1])
    end_xyz = tcp[-1, :3]

    return {
        "n_demo": int(is_demo.sum()),
        "n_exec": int((~is_demo).sum()),
        "start_xyz": tcp[0, :3],
        "first_close_rel": first_close,
        "grasp_xyz": grasp_xyz,
        "min_z": float(tcp[min_z_idx, 2]),
        "min_z_xyz": tcp[min_z_idx, :3],
        "max_z_after_close": max_z_after,
        "end_xyz": end_xyz,
        "min_finger_after_close": min_finger,
        "end_finger": end_finger,
        "n_opens_after_close": len(opens_after),
    }


def main():
    with h5py.File(H5_PATH, "r") as f:
        ep_names = sorted(f.keys(), key=lambda s: int(s.split("_")[1]))
        print(f"Total episodes: {len(ep_names)}")
        goals = set()
        diffs = {}
        grasp_zs, min_zs, max_zs, end_zs, min_fs, end_fs = [], [], [], [], [], []

        for name in ep_names:
            ep = f[name]
            goal = str(ep.attrs["goal"])
            diff = str(ep.attrs["difficulty"])
            goals.add(goal)
            diffs[diff] = diffs.get(diff, 0) + 1
            info = analyze_exec(ep)
            grasp_zs.append(info["grasp_xyz"][2])
            min_zs.append(info["min_z"])
            max_zs.append(info["max_z_after_close"])
            end_zs.append(info["end_xyz"][2])
            min_fs.append(info["min_finger_after_close"])
            end_fs.append(info["end_finger"])

            print(
                f"{name:10s} [{diff:6s}] demo={info['n_demo']:3d} exec={info['n_exec']:3d} "
                f"close@{info['first_close_rel']:3d} grasp=({info['grasp_xyz'][0]:+.3f},{info['grasp_xyz'][1]:+.3f},{info['grasp_xyz'][2]:.3f}) "
                f"maxZ={info['max_z_after_close']:.3f} endZ={info['end_xyz'][2]:.3f} "
                f"minF={info['min_finger_after_close']:.4f} endF={info['end_finger']:.4f} "
                f"opensAfter={info['n_opens_after_close']} | {goal}"
            )

        print("\n--- Summary ---")
        print("Difficulties:", diffs)
        print("Unique goals:")
        for g in sorted(goals):
            print("  ", repr(g))
        print(f"grasp_z: min={np.nanmin(grasp_zs):.4f} med={np.nanmedian(grasp_zs):.4f} max={np.nanmax(grasp_zs):.4f}")
        print(f"min_z:   min={np.nanmin(min_zs):.4f} med={np.nanmedian(min_zs):.4f} max={np.nanmax(min_zs):.4f}")
        print(f"max_z:   min={np.nanmin(max_zs):.4f} med={np.nanmedian(max_zs):.4f} max={np.nanmax(max_zs):.4f}")
        print(f"end_z:   min={np.nanmin(end_zs):.4f} med={np.nanmedian(end_zs):.4f} max={np.nanmax(end_zs):.4f}")
        print(f"min_f:   min={np.nanmin(min_fs):.4f} med={np.nanmedian(min_fs):.4f} max={np.nanmax(min_fs):.4f}")
        print(f"end_f:   min={np.nanmin(end_fs):.4f} med={np.nanmedian(end_fs):.4f} max={np.nanmax(end_fs):.4f}")

        # Inspect camera K and extrinsic of episode_0
        ep0 = f[ep_names[0]]
        print("\nfront_K:\n", ep0["front_K"][()])
        print("front_extrinsic[0]:\n", ep0["front_extrinsic"][0])
        print("wrist_K:\n", ep0["wrist_K"][()])

        # Inspect plus_geo detections on episode_0 at start of demo, middle, and first exec frame
        is_demo = np.asarray(ep0["is_demo"][:], dtype=bool)
        t_exec0 = int(np.nonzero(~is_demo)[0][0])
        print(f"\n--- Episode 0 detections (t_exec0={t_exec0}) ---")
        for t in [0, 5, 10, t_exec0 // 4, t_exec0 // 2, (3 * t_exec0) // 4, t_exec0 - 1, t_exec0]:
            fr = make_frame(ep0, t, "front")
            sc = detect(fr)
            print(f"t={t:3d} (demo={bool(is_demo[t])}): plane={np.round(sc.plane, 4)} n_obj={len(sc.objects)} n_drop={len(sc.dropped)}")
            for o in sc.objects:
                print(
                    f"   id={o.id} kind={o.kind:6s} xy=({o.xy[0]:+.3f},{o.xy[1]:+.3f}) top={o.top:.3f} "
                    f"area={o.area*1e4:.1f}cm2 L={o.length:.3f} W={o.width:.3f} shape={o.shape:9s} "
                    f"col={o.colour['name']:7s} rgb={o.colour['rgb']} h={o.colour['h']} s={o.colour['s']} v={o.colour['v']}"
                )


if __name__ == "__main__":
    main()
