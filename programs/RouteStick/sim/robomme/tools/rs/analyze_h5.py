#!/usr/bin/env python3
"""Deep dissection of all 25 training demonstrations of RouteStick."""
from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROBOMME_DIR = HERE.parents[1]
sys.path.insert(0, str(ROBOMME_DIR))

from tasks import plus_geo  # noqa: E402

H5_PATH = Path("$ROBOMME_STD_DIR/tasks/t1_rs/demos/record_dataset_RouteStick.h5")
VIS_DIR = Path("$ROBOMME_STD_DIR/tasks/t1_rs/work/vis")


def make_frame(ep, t: int, cam: str = "front") -> plus_geo.Frame:
    return plus_geo.Frame(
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


def main():
    VIS_DIR.mkdir(parents=True, exist_ok=True)
    with h5py.File(H5_PATH, "r") as f:
        eps = sorted([k for k in f.keys() if k.startswith("episode_")], key=lambda s: int(s.split("_")[1]))

        max_traj_diffs = []
        mean_traj_diffs = []
        fk_offsets = []
        z_mins, z_maxs = [], []
        rpy_ranges = []
        step_dists = []

        for idx, ep_name in enumerate(eps):
            ep = f[ep_name]
            diff = str(ep.attrs.get("difficulty", ""))
            is_demo = np.asarray(ep["is_demo"][()], dtype=bool)
            tcp = np.asarray(ep["tcp"][()], dtype=float)
            joints = np.asarray(ep["joints"][()], dtype=float)
            fingers = np.asarray(ep["fingers"][()], dtype=float)
            jact = np.asarray(ep["joint_action"][()], dtype=float)

            vid_tcp = tcp[is_demo]
            exec_tcp = tcp[~is_demo]
            vid_j = joints[is_demo]
            exec_j = joints[~is_demo]

            # Check FK offset (Panda gripper FK vs recorded TCP)
            _, T0 = plus_geo.panda_fk(joints[0])
            fk0 = T0[:3, 3] + plus_geo.BASE_DEFAULT
            fk_off = tcp[0, :3] - fk0
            fk_offsets.append(fk_off)

            # Compare vid_tcp vs exec_tcp
            n = min(len(vid_tcp), len(exec_tcp))
            pos_diff = np.linalg.norm(vid_tcp[:n, :3] - exec_tcp[:n, :3], axis=1)
            max_traj_diffs.append(float(pos_diff.max()))
            mean_traj_diffs.append(float(pos_diff.mean()))

            # Step sizes in execution
            ds = np.linalg.norm(np.diff(exec_tcp[:, :3], axis=0), axis=1)
            step_dists.append((float(ds.min()), float(np.median(ds)), float(ds.max())))

            z_mins.append(float(exec_tcp[:, 2].min()))
            z_maxs.append(float(exec_tcp[:, 2].max()))

            rpy_diff = np.max(np.abs(exec_tcp[:, 3:6] - exec_tcp[0, 3:6]), axis=0)
            rpy_ranges.append(rpy_diff)

            # Check plus_geo on first frame of demo and first frame of exec
            t_exec0 = int(np.where(~is_demo)[0][0])
            sc_v = plus_geo.detect(make_frame(ep, 0, "front"))
            sc_e = plus_geo.detect(make_frame(ep, t_exec0, "front"))

            # Check if scene changed between video start and exec start
            rgb_diff = np.abs(ep["front_rgb"][0].astype(float) - ep["front_rgb"][t_exec0].astype(float)).mean()

            # Print summary
            print(
                f"{ep_name:10s} [{diff:6s}] n={n:3d} "
                f"vid_vs_exec max={pos_diff.max()*1000:5.1f}mm mean={pos_diff.mean()*1000:4.1f}mm | "
                f"z=[{exec_tcp[:,2].min():.3f},{exec_tcp[:,2].max():.3f}] "
                f"ds_med={np.median(ds)*1000:4.1f}mm max={ds.max()*1000:4.1f}mm | "
                f"objs(v/e)={len(sc_v.objects)}/{len(sc_e.objects)} drop(v/e)={len(sc_v.dropped)}/{len(sc_e.dropped)} "
                f"rgb_diff={rgb_diff:4.1f} fk_off={np.round(fk_off, 4).tolist()}"
            )

            # Save sample images for first 3 episodes (easy, medium, hard)
            if idx < 3:
                Image.fromarray(ep["front_rgb"][0]).save(VIS_DIR / f"{ep_name}_vid0_front.png")
                Image.fromarray(ep["front_rgb"][t_exec0]).save(VIS_DIR / f"{ep_name}_exec0_front.png")
                Image.fromarray(ep["front_rgb"][t_exec0 + n // 2]).save(VIS_DIR / f"{ep_name}_exec_mid_front.png")
                Image.fromarray(ep["wrist_rgb"][t_exec0]).save(VIS_DIR / f"{ep_name}_exec0_wrist.png")

        print("\n=== AGGREGATE STATS (25 episodes) ===")
        print(f"vid vs exec TCP pos diff: max across all eps = {max(max_traj_diffs)*1000:.2f} mm, mean = {np.mean(mean_traj_diffs)*1000:.2f} mm")
        print(f"exec Z range: [{min(z_mins):.4f}, {max(z_maxs):.4f}]")
        fk_offsets = np.array(fk_offsets)
        print(f"FK offset (tcp - panda_gripper_fk): mean={np.round(fk_offsets.mean(0), 4)}, std={np.round(fk_offsets.std(0), 5)}")
        rpy_ranges = np.array(rpy_ranges)
        print(f"Max RPY deviation from start (rad): {np.round(rpy_ranges.max(0), 4)}")
        print(f"joint_action[0, 7] (8th channel) in ep0: min={f[eps[0]]['joint_action'][:,7].min()}, max={f[eps[0]]['joint_action'][:,7].max()}")
        print(f"fingers in ep0: min={f[eps[0]]['fingers'][:].min()}, max={f[eps[0]]['fingers'][:].max()}")

        # Detailed object dump for episode 0, 2, 3
        for ep_name in eps[:3]:
            ep = f[ep_name]
            is_demo = np.asarray(ep["is_demo"][()], dtype=bool)
            t_exec0 = int(np.where(~is_demo)[0][0])
            sc = plus_geo.detect(make_frame(ep, t_exec0, "front"), drop=())
            print(f"\n--- {ep_name} (exec0) ALL objects (drop=()) ---")
            print("plane:", sc.plane, "inliers:", round(sc.plane_inliers, 3), "warnings:", sc.warnings)
            for o in sc.objects:
                print(
                    f"  id={o.id} kind={o.kind:8s} shape={o.shape:9s} xy={np.round(o.xy, 3).tolist()} "
                    f"top={o.top:.3f} L={o.length:.3f} W={o.width:.3f} area={o.area*1e4:.1f}cm2 "
                    f"col={o.colour['name']} edge={o.edge}"
                )


if __name__ == "__main__":
    main()
