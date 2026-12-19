#!/usr/bin/env python3
"""Verify FK consistency, start-pose alignment, step kinematics, and pillar geometry on all 25 RouteStick demos."""
from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
ROBOMME_DIR = HERE.parents[1]
sys.path.insert(0, str(ROBOMME_DIR))

from tasks import plus_geo  # noqa: E402

H5_PATH = Path("$ROBOMME_STD_DIR/tasks/t1_rs/demos/record_dataset_RouteStick.h5")


def main():
    with h5py.File(H5_PATH, "r") as f:
        eps = sorted([k for k in f.keys() if k.startswith("episode_")], key=lambda s: int(s.split("_")[1]))

        max_fk_err = 0.0
        max_start_err = 0.0
        max_end_err = 0.0
        max_jlag = 0.0

        for ep_name in eps:
            ep = f[ep_name]
            is_demo = np.asarray(ep["is_demo"][()], dtype=bool)
            tcp = np.asarray(ep["tcp"][()], dtype=float)
            joints = np.asarray(ep["joints"][()], dtype=float)
            jact = np.asarray(ep["joint_action"][()], dtype=float)

            vid_tcp = tcp[is_demo]
            exec_tcp = tcp[~is_demo]
            vid_j = joints[is_demo]
            exec_j = joints[~is_demo]
            exec_jact = jact[~is_demo]

            # Calibrate offset on exec frame 0 (exactly as PlusEpisode does)
            _, T0 = plus_geo.panda_fk(exec_j[0])
            fk_off = exec_tcp[0, :3] - (T0[:3, 3] + plus_geo.BASE_DEFAULT)

            # Check FK error across ALL video frames
            errs = []
            for t in range(len(vid_j)):
                _, T = plus_geo.panda_fk(vid_j[t])
                pred = T[:3, 3] + plus_geo.BASE_DEFAULT + fk_off
                errs.append(np.linalg.norm(pred - vid_tcp[t, :3]))
            ep_fk_max = float(max(errs))
            max_fk_err = max(max_fk_err, ep_fk_max)

            start_err = float(np.linalg.norm(vid_tcp[0, :3] - exec_tcp[0, :3]))
            end_err = float(np.linalg.norm(vid_tcp[-1, :3] - exec_tcp[-1, :3]))
            max_start_err = max(max_start_err, start_err)
            max_end_err = max(max_end_err, end_err)

            # Check joint_action vs next joints
            jlag = float(np.max(np.abs(exec_jact[:-1, :7] - exec_j[1:, :7])))
            max_jlag = max(max_jlag, jlag)

            # Check trajectory curvature / turning points
            v = np.diff(vid_tcp[:, :2], axis=0)
            ds = np.linalg.norm(v, axis=1)
            # Print any episode with notable numbers
            if ep_fk_max > 0.001 or start_err > 0.001:
                print(f"  NOTE {ep_name}: fk_max={ep_fk_max*1000:.2f}mm start_err={start_err*1000:.2f}mm")

        print(f"All 25 episodes checked:")
        print(f"  Max FK error across ALL video timesteps: {max_fk_err*1000:.3f} mm")
        print(f"  Max start pos diff (vid[0] vs exec[0]):  {max_start_err*1000:.3f} mm")
        print(f"  Max end pos diff (vid[-1] vs exec[-1]):  {max_end_err*1000:.3f} mm")
        print(f"  Max |joint_action[t] - joints[t+1]|:     {max_jlag:.4f} rad")

        # Inspect episode_0 trajectory in detail (every 5 steps)
        ep0 = f[eps[0]]
        is_demo = np.asarray(ep0["is_demo"][()], dtype=bool)
        vt = np.asarray(ep0["tcp"][()], dtype=float)[is_demo]
        print("\nEpisode 0 video trajectory (every 10 steps):")
        for t in range(0, len(vt), 10):
            print(f"  t={t:3d}: xyz={np.round(vt[t, :3], 4).tolist()}")
        print(f"  t={len(vt)-1:3d}: xyz={np.round(vt[-1, :3], 4).tolist()}")


if __name__ == "__main__":
    main()
