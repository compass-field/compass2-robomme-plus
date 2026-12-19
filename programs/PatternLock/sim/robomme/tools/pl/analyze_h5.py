#!/usr/bin/env python3
"""Offline analysis of all 25 PatternLock training demonstrations (no simulator)."""
from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np

CODE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_DIR))

from tasks.plus_geo import backproject, detect, Frame, panda_fk, BASE_DEFAULT

H5_PATH = Path("$ROBOMME_STD_DIR/tasks/t1_pl/demos/record_dataset_PatternLock.h5")


def analyze_all():
    with h5py.File(H5_PATH, "r") as f:
        ep_keys = sorted(f.keys(), key=lambda s: int(s.split("_")[1]))
        print(f"Total episodes: {len(ep_keys)}")

        all_demo_z = []
        all_exec_z = []
        all_fk_diffs = []
        all_quat_diffs = []

        for ek in ep_keys:
            ep = f[ek]
            is_demo = ep["is_demo"][:].astype(bool)
            tcp = ep["tcp"][:]                      # (T, 6)
            quat = ep["tcp_quaternion_wxyz"][:]     # (T, 4)
            joints = ep["joints"][:]                # (T, 7)
            jact = ep["joint_action"][:]            # (T, 8)
            fingers = ep["fingers"][:]              # (T, 2)
            ext = ep["front_extrinsic"][:]          # (T, 3, 4)
            K = ep["front_K"][:]                    # (3, 3)

            demo_idx = np.nonzero(is_demo)[0]
            exec_idx = np.nonzero(~is_demo)[0]

            d_tcp = tcp[demo_idx]
            e_tcp = tcp[exec_idx]
            d_q = joints[demo_idx]
            e_q = joints[exec_idx]

            # Compare demo vs exec TCP trajectories
            pos_diff = np.linalg.norm(d_tcp[:, :3] - e_tcp[:, :3], axis=1)
            q_diff = np.linalg.norm(d_q - e_q, axis=1)

            # Check orientation variation
            q0 = quat[exec_idx[0]]
            dots = np.abs(quat[exec_idx] @ q0)
            max_ang_deg = float(np.rad2deg(2 * np.arccos(np.clip(dots.min(), -1.0, 1.0))))
            all_quat_diffs.append(max_ang_deg)

            # Check FK vs TCP offset
            fk_pos0 = panda_fk(e_q[0])[1][:3, 3] + BASE_DEFAULT
            offset0 = e_tcp[0, :3] - fk_pos0
            fk_errs = []
            for t in range(len(e_q)):
                fp = panda_fk(e_q[t])[1][:3, 3] + BASE_DEFAULT + offset0
                fk_errs.append(np.linalg.norm(fp - e_tcp[t, :3]))
            max_fk_err = float(max(fk_errs))
            all_fk_diffs.append((offset0, max_fk_err))

            # Check waypoint_action if valid
            wp = ep["waypoint_action"][:]
            wpv = ep["waypoint_action_valid"][:]

            all_demo_z.append((float(d_tcp[:, 2].min()), float(d_tcp[:, 2].max())))
            all_exec_z.append((float(e_tcp[:, 2].min()), float(e_tcp[:, 2].max())))

            print(
                f"{ek:11s} ({ep.attrs['difficulty']:6s}): "
                f"T={len(is_demo):3d} (demo={len(demo_idx):3d}, exec={len(exec_idx):3d}) | "
                f"demo_vs_exec max_pos={pos_diff.max():.4f}m mean={pos_diff.mean():.4f}m | "
                f"z_exec=[{e_tcp[:,2].min():.4f}, {e_tcp[:,2].max():.4f}] | "
                f"start_p={np.round(e_tcp[0,:3], 3).tolist()} | "
                f"end_p={np.round(e_tcp[-1,:3], 3).tolist()} | "
                f"ang={max_ang_deg:.1f}deg fk_err={max_fk_err*1000:.2f}mm | "
                f"jact7=[{jact[:,7].min():.1f},{jact[:,7].max():.1f}] fing=[{fingers.min():.3f},{fingers.max():.3f}]"
            )

        print("\nSummary:")
        print(f"  Max orientation deviation across all execs: {max(all_quat_diffs):.2f} deg")
        offs = np.array([x[0] for x in all_fk_diffs])
        errs = np.array([x[1] for x in all_fk_diffs])
        print(f"  FK offset mean={offs.mean(0).round(4)} std={offs.std(0).round(4)}, max residual={errs.max()*1000:.2f} mm")

        # Inspect episode_0 scene geometry using plus_geo
        print("\n--- Scene Geometry on first exec frame of first 5 episodes ---")
        for ek in ep_keys[:5]:
            ep = f[ek]
            is_demo = ep["is_demo"][:].astype(bool)
            t0 = int(np.nonzero(~is_demo)[0][0])
            fr = Frame(
                rgb=ep["front_rgb"][t0],
                depth=ep["front_depth"][t0],
                extrinsic=ep["front_extrinsic"][t0],
                K=ep["front_K"][:],
                q=ep["joints"][t0],
                eef=ep["tcp"][t0],
                finger=float(ep["fingers"][t0, 0]),
                cam="front",
                step=0,
            )
            sc = detect(fr)
            print(f"{ek} t={t0}: plane={np.round(sc.plane, 4)} inl={sc.plane_inliers:.2f} n_obj={len(sc.objects)} dropped={len(sc.dropped)}")
            for o in sc.objects[:12]:
                print(f"   obj {o.id}: xy={np.round(o.xy, 3).tolist()} top={o.top:.3f} area={o.area*1e4:.2f}cm2 shape={o.shape} kind={o.kind} col={o.colour['name']}")


if __name__ == "__main__":
    analyze_all()
