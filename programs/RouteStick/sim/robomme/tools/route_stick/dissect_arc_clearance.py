#!/usr/bin/env python3
"""Measure exact arc geometry (board-local frame), yaw law, lift-z law, and stick-tip height across all 3 Plus demos."""
from pathlib import Path
import h5py
import numpy as np

H5_PATH = Path("<DEV_ROOT>/rs/demos/h5/record_dataset_RouteStick.h5")

# Import find_targets_5 from dissect_deep
import sys
sys.path.insert(0, "<DEV_ROOT>/rs/code/sim/robomme/tools/route_stick")
from dissect_deep import find_targets_5, backproject


def main():
    with h5py.File(H5_PATH, "r") as f:
        for ep in sorted(f.keys()):
            g = f[ep]
            K_f = np.asarray(g["setup/front_camera_intrinsic"][()], dtype=float)
            K_w = np.asarray(g["setup/wrist_camera_intrinsic"][()], dtype=float)
            tkeys = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda x: int(x.split("_")[1]))
            is_vid = np.array([bool(g[tk]["info/is_video_demo"][()]) for tk in tkeys])
            nv = int(is_vid.sum())
            eef = np.array([g[tk]["obs/eef_state"][()] for tk in tkeys[nv:]])
            ext_f = np.asarray(g[tkeys[nv]]["obs/front_camera_extrinsic"][()], dtype=float)
            targets = find_targets_5(g[tkeys[nv]]["obs/front_depth"][()], g[tkeys[nv]]["obs/front_rgb"][()], K_f, ext_f)

            # Line frame: u along T0->T4, v = (-u_y, u_x) (left of T0->T4)
            u_vec = targets[-1] - targets[0]
            u_vec = u_vec / np.linalg.norm(u_vec)
            v_vec = np.array([-u_vec[1], u_vec[0]])
            spacing = float(np.mean(np.linalg.norm(np.diff(targets, axis=0), axis=1)))
            print(f"\n=== {ep}: spacing={spacing:.4f}, u={u_vec.round(3).tolist()}, v={v_vec.round(3).tolist()} ===")

            # Measure actual stick tip z from FRONT depth when stick is at z_draw (e.g. mid-arc)
            # and from WRIST depth at exec0!
            dw0 = g[tkeys[nv]]["obs/wrist_depth"][()]
            extw0 = np.asarray(g[tkeys[nv]]["obs/wrist_camera_extrinsic"][()], dtype=float)
            pts_w, val_w = backproject(dw0, K_w, extw0)
            tcp0 = eef[0, :3]
            dxy0 = np.hypot(pts_w[..., 0] - tcp0[0], pts_w[..., 1] - tcp0[1])
            # Look at stick cylinder pixels in wrist depth at exec0: z in [0.40, 0.565], dxy < 0.03
            sm = val_w & (dxy0 < 0.03) & (pts_w[..., 2] > 0.40) & (pts_w[..., 2] < 0.565)
            zs = pts_w[sm, 2]
            # Also check what the wrist camera sees of the stick vs hand!
            # Hand bottom is at tcp0[2] + 0.15 - 0.05 = 0.5745; stick cylinder is z in [tip_z, 0.5745]
            z_p05 = float(np.percentile(zs, 0.5))
            z_min = float(zs.min())
            z_draw = float(np.percentile(eef[:, 2], 20))
            print(f"  wrist stick z_min={z_min:.4f}, z_p05={z_p05:.4f}, tcp0_z={tcp0[2]:.4f}, dL_raw={z_min - tcp0[2]:.4f}, z_draw={z_draw:.4f}, z_draw+dL_raw={z_draw + (z_min - tcp0[2]):.4f}")

            # Check actual stick lowest point in FRONT depth at mid-arc step k=140
            k_mid = 140
            df = g[tkeys[nv + k_mid]]["obs/front_depth"][()]
            pts_f, val_f = backproject(df, K_f, ext_f)
            tcpm = eef[k_mid, :3]
            dxym = np.hypot(pts_f[..., 0] - tcpm[0], pts_f[..., 1] - tcpm[1])
            # Stick pixels right above table (z > 0.025, z < 0.25, dxy < 0.02)
            fm = val_f & (dxym < 0.015) & (pts_f[..., 2] > 0.025) & (pts_f[..., 2] < 0.25)
            if fm.any():
                fz = pts_f[fm, 2]
                print(f"  front stick at e={k_mid} (tcp_z={tcpm[2]:.4f}): z_min={fz.min():.4f}, z_p5={np.percentile(fz,5):.4f}, tip_above_tcp={fz.min()-tcpm[2]:.4f}")

            # Check arc shape (u_rel, v_rel) around board during first full hop
            # Find first full hop
            dists = np.linalg.norm(eef[:, None, :2] - targets[None, :, :], axis=-1)
            low = eef[:, 2] < z_draw + 0.015
            # Find first target reached at low z
            low_idx = np.where(low)[0]
            if len(low_idx) > 100:
                t_start_i = int(np.argmin(dists[low_idx[10]]))
                # Look at next 100 steps
                for k in range(low_idx[10], min(len(eef), low_idx[10] + 180), 8):
                    ti = int(np.argmin(dists[k]))
                    dmin = float(dists[k, ti])
                    # Project onto board-line frame relative to T0
                    rel = eef[k, :2] - targets[0]
                    u_c = float(rel @ u_vec) / spacing
                    v_c = float(rel @ v_vec)
                    print(f"    e={k:3d}: u/sp={u_c:+.3f} v={v_c:+.4f} z={eef[k,2]:.4f} yaw={np.degrees(eef[k,5]):+6.1f}deg (nearest T{ti} d={dmin:.3f})")

if __name__ == "__main__":
    main()
