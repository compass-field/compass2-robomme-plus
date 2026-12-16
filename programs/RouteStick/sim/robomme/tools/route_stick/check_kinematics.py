#!/usr/bin/env python3
"""Check joint limits, joint7 behavior, yaw convention, and PlusKinematics IK across all 3 RouteStick Plus demos."""
import sys
from pathlib import Path
import h5py
import numpy as np

sys.path.insert(0, "<DEV_ROOT>/rs/code/sim/robomme")
from plus_episode import PlusKinematics

H5_PATH = Path("<DEV_ROOT>/rs/demos/h5/record_dataset_RouteStick.h5")


def quat_from_rpy_zdown(yaw):
    """Quaternion (w, x, y, z) for rpy = (-pi, 0, yaw) in world/base frame (base_q is identity)."""
    # R = Rz(yaw) @ Rx(-pi)
    # Rx(-pi): (w=0, x=-1, y=0, z=0) or (0, 1, 0, 0) since q == -q
    # Rz(yaw): (cos(y/2), 0, 0, sin(y/2))
    # q = qz * qx: w = 0, x = cos(y/2), y = sin(y/2), z = 0
    # Wait: let's verify against H5 obs/eef_state_raw/quat and kin.fk_pose!
    return np.array([0.0, np.cos(yaw / 2.0), np.sin(yaw / 2.0), 0.0])


def main():
    kin = PlusKinematics()
    with h5py.File(H5_PATH, "r") as f:
        for ep in sorted(f.keys()):
            g = f[ep]
            tkeys = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda x: int(x.split("_")[1]))
            is_vid = np.array([bool(g[tk]["info/is_video_demo"][()]) for tk in tkeys])
            nv = int(is_vid.sum())
            q = np.array([g[tk]["obs/joint_state"][()] for tk in tkeys[nv:]])
            eef = np.array([g[tk]["obs/eef_state"][()] for tk in tkeys[nv:]])
            quat_h5 = np.array([g[tk]["obs/eef_state_raw/quat"][()] for tk in tkeys[nv:]])
            kin.calibrate(q[0], eef[0, :3])

            print(f"\n=== {ep} ===")
            print("joint min:", np.round(q.min(0), 3).tolist())
            print("joint max:", np.round(q.max(0), 3).tolist())
            print("max |dq|/step:", np.round(np.abs(np.diff(q, axis=0)).max(0), 3).tolist())

            # Compare quat_from_rpy_zdown(yaw) vs kin.fk_pose(q)[1] vs quat_h5
            errs_fk, errs_h5 = [], []
            ik_fails, ik_max_dq = 0, 0.0
            seed = q[0].copy()
            for i in range(0, len(q), 5):
                p_fk, q_fk = kin.fk_pose(q[i])
                q_pred = quat_from_rpy_zdown(eef[i, 5])
                d_fk = 1.0 - abs(float(np.dot(q_fk, q_pred)))
                d_h5 = 1.0 - abs(float(np.dot(quat_h5[i], q_pred)))
                errs_fk.append(d_fk)
                errs_h5.append(d_h5)
                sol = kin.ik(eef[i, :3], q_pred, seed)
                if sol is None:
                    ik_fails += 1
                else:
                    ik_max_dq = max(ik_max_dq, float(np.max(np.abs(sol - seed))))
                    seed = sol
            print(f"quat_from_rpy_zdown error vs fk_pose max={max(errs_fk):.6f}, vs h5 max={max(errs_h5):.6f}")
            print(f"IK replay (every 5 steps, {len(range(0,len(q),5))} pts): fails={ik_fails}, max_dq={ik_max_dq:.3f} rad")

            # Print joint7 during lift-turns for ep1 & ep2
            if ep in ("episode_1", "episode_2"):
                print("Sample (step, z, yaw_deg, j1, j7):")
                for i in range(100, min(len(q), 550), 25):
                    print(f"  e={i:4d}: z={eef[i,2]:.3f} yaw={np.degrees(eef[i,5]):+6.1f}deg  j1={q[i,0]:+.2f} j7={q[i,6]:+.2f} (yaw+j1-j7={eef[i,5]+q[i,0]-q[i,6]:+.2f})")

if __name__ == "__main__":
    main()
