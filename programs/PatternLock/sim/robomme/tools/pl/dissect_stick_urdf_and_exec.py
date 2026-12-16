#!/usr/bin/env python3
"""1. Check panda_stick URDF & FK vs H5 eef_state.
2. Check EXACT stick segment in panda_hand frame across ep0, ep1, ep2 from front_depth + wrist_depth.
3. Check EXEC velocity/dwell at vertices & white trail onset height."""
import json, os, re
from pathlib import Path
import h5py
import numpy as np
from scipy.spatial.transform import Rotation as R

H5_PATH = Path("<DEV_ROOT>/pl/demos/h5/record_dataset_PatternLock.h5")

# 1. Inspect panda_stick URDF
import mani_skill
ms_dir = Path(mani_skill.__file__).parent
for urdf in sorted(ms_dir.rglob("*stick*.urdf")):
    print("Found URDF:", urdf)
    txt = urdf.read_text()
    for line in txt.splitlines():
        if any(k in line.lower() for k in ("stick", "tcp", "hand", "origin", "cylinder", "box", "joint")):
            print("  ", line.strip())

# Check PlusKinematics (panda_v3) vs H5 eef_state!
import sys
sys.path.insert(0, "<DEV_ROOT>/pl/code/sim/robomme")
from plus_episode import PlusKinematics
pk = PlusKinematics()

def unproject(depth_mm, K, ext34):
    H, W = depth_mm.shape
    z = depth_mm.astype(np.float64) * 0.001
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    xc = (u - K[0, 2]) * z / K[0, 0]
    yc = (v - K[1, 2]) * z / K[1, 1]
    Pc = np.stack([xc, yc, z], axis=-1)
    Rm = ext34[:, :3]
    t = ext34[:, 3]
    Pw = np.einsum("ij,hwj->hwi", Rm.T, Pc - t)
    return Pw, z > 0.01

def read_str(v):
    if isinstance(v, bytes): return v.decode("utf-8", errors="replace")
    if isinstance(v, np.ndarray): return read_str(v.reshape(-1)[0])
    return str(v)

def world_to_hand(Pw, eef_pos, quat_wxyz):
    Rm = R.from_quat([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]]).as_matrix()
    return (Pw - eef_pos) @ Rm

with h5py.File(H5_PATH, "r") as f:
    for ep_name in sorted(f.keys()):
        ep = f[ep_name]
        meta = json.loads(read_str(ep["setup"]["episode_metadata"][()]))
        K_f = np.asarray(ep["setup"]["front_camera_intrinsic"][()], dtype=float)
        K_w = np.asarray(ep["setup"]["wrist_camera_intrinsic"][()], dtype=float)
        t_keys = sorted([k for k in ep.keys() if k.startswith("timestep_")], key=lambda s: int(s.split("_")[1]))
        is_demo = np.array([bool(ep[tk]["info"]["is_video_demo"][()]) for tk in t_keys])
        exec_idx = np.where(~is_demo)[0]
        print(f"\n==================== {ep_name} ({meta['difficulty']}) ====================")

        # Check FK error of PlusKinematics (panda_v3) across EXEC!
        pk.offset = np.zeros(3)
        obs0 = ep[t_keys[exec_idx[0]]]["obs"]
        q0 = np.asarray(obs0["joint_state"][()], dtype=float)
        eef0 = np.asarray(obs0["eef_state"][()], dtype=float)[:3]
        qr0 = np.asarray(obs0["eef_state_raw"]["quat"][()], dtype=float)
        p_fk0, q_fk0 = pk.fk_pose(q0)
        # Compute local offset in panda_v3 hand frame!
        R_fk0 = R.from_quat([q_fk0[1], q_fk0[2], q_fk0[3], q_fk0[0]]).as_matrix()
        local_off = R_fk0.T @ (eef0 - p_fk0)
        world_off = eef0 - p_fk0
        print(f"  t=0: eef0={np.round(eef0,4)}, panda_v3_fk0={np.round(p_fk0,4)}, diff_world={np.round(world_off,4)}, diff_local={np.round(local_off,4)}")
        print(f"       qr0={np.round(qr0,4)}, q_fk0={np.round(q_fk0,4)}")

        # Compare at mid-execution (when hand IS tilted in ep1, ep2!)
        obsm = ep[t_keys[exec_idx[min(100, len(exec_idx)-1)]]]["obs"]
        qm = np.asarray(obsm["joint_state"][()], dtype=float)
        eefm = np.asarray(obsm["eef_state"][()], dtype=float)[:3]
        qrm = np.asarray(obsm["eef_state_raw"]["quat"][()], dtype=float)
        p_fkm, q_fkm = pk.fk_pose(qm)
        R_fkm = R.from_quat([q_fkm[1], q_fkm[2], q_fkm[3], q_fkm[0]]).as_matrix()
        pred_world_const = p_fkm + world_off
        pred_local_const = p_fkm + R_fkm @ local_off
        print(f"  t=100: eefm={np.round(eefm,4)}, p_fkm={np.round(p_fkm,4)}")
        print(f"         err(const world off)={np.linalg.norm(eefm - pred_world_const)*1000:.2f} mm, err(const local off)={np.linalg.norm(eefm - pred_local_const)*1000:.2f} mm")
        print(f"         qrm={np.round(qrm,4)}, q_fkm={np.round(q_fkm,4)}")

        # Check front_depth stick points at EXEC t=100 transformed to panda_v3 hand frame (p_fkm, R_fkm)!
        fdep = np.asarray(obsm["front_depth"][()], dtype=np.float64).squeeze()
        fext = np.asarray(obsm["front_camera_extrinsic"][()], dtype=float)
        Pw_f, fv = unproject(fdep, K_f, fext)
        # Filter points near stick (z in [0.05, 0.16], within 15cm of eefm)
        m = fv & (Pw_f[..., 2] > 0.05) & (Pw_f[..., 2] < 0.22) & (np.linalg.norm(Pw_f[..., :2] - eefm[:2], axis=-1) < 0.15)
        pts = Pw_f[m]
        Ph = (pts - p_fkm) @ R_fkm  # in panda_v3 panda_hand_tcp frame!
        # In panda_v3: panda_hand is at z_hand = -0.1034 (relative to panda_hand_tcp)
        # Print Ph z distribution in 1cm bins!
        print(f"  Stick + hand points in panda_v3 TCP frame (t=100, n={len(Ph)}):")
        for zlo in np.arange(-0.14, 0.12, 0.02):
            sel = (Ph[:, 2] >= zlo) & (Ph[:, 2] < zlo + 0.02)
            if sel.sum() > 2:
                q = Ph[sel]
                print(f"    z_h=[{zlo:+.2f},{zlo+0.02:+.2f}): n={sel.sum():3d}, med_xy=({np.median(q[:,0]):+.4f},{np.median(q[:,1]):+.4f}), span_xy=({q[:,0].max()-q[:,0].min():.3f},{q[:,1].max()-q[:,1].min():.3f})")

        # Check EXEC dwell/speed at every vertex
        print("  EXEC vertex timings & dwell:")
        prev_sg = None
        trans = []
        for k, idx in enumerate(exec_idx):
            sg = read_str(ep[t_keys[idx]]["info"]["simple_subgoal"][()])
            if sg != prev_sg:
                trans.append((k, idx, sg))
                prev_sg = sg
        eefs_e = np.array([np.asarray(ep[t_keys[i]]["obs"]["eef_state"][()], dtype=float)[:3] for i in exec_idx])
        vs = np.linalg.norm(np.diff(eefs_e[:, :2], axis=0), axis=1)
        for j in range(1, len(trans)):
            k = trans[j][0]
            # window around k: k-15..k+10
            w = vs[max(0, k-10):min(len(vs), k+5)] * 1000.0
            print(f"    trans k={k:3d} ({trans[j][2]}): speeds[k-10..k+4] mm/step = {[round(x,1) for x in w]}")
