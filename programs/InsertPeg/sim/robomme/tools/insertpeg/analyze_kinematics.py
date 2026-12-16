#!/usr/bin/env python3
"""Measure exact peg/box/hole/trajectory kinematics from InsertPeg Plus H5 demos."""
from __future__ import annotations

import sys
from pathlib import Path
import h5py
import numpy as np
from scipy.spatial.transform import Rotation as R

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from tasks import plus_geo as pg
from tasks.answer_sheet import gripper_events

H5_PATH = Path("<DEV_ROOT>/ip/demos/h5/record_dataset_InsertPeg.h5")


def backproject_frame(obs_grp, cam="front", K=None):
    rgb = np.asarray(obs_grp[f"{cam}_rgb"][()])
    depth = np.asarray(obs_grp[f"{cam}_depth"][()], dtype=float)
    if depth.ndim == 3:
        depth = depth[..., 0]
    w2c = np.asarray(obs_grp[f"{cam}_camera_extrinsic"][()], dtype=float)
    H, W = depth.shape
    if K is None:
        K = np.array([[128.0, 0.0, 128.0], [0.0, 128.0, 128.0], [0.0, 0.0, 1.0]])
    z = depth * 0.001
    valid = (z > 0.05) & (z < 2.5)
    v, u = np.where(valid)
    zv = z[v, u]
    xc = (u - K[0, 2]) * zv / K[0, 0]
    yc = (v - K[1, 2]) * zv / K[1, 1]
    pc = np.stack([xc, yc, zv], axis=1)
    R_wc = w2c[:3, :3]
    t_wc = w2c[:3, 3]
    pw = (pc - t_wc) @ R_wc  # since pc = R_wc @ pw + t_wc => pw = R_wc^T (pc - t_wc)
    return pw, rgb[v, u], (v, u)


def analyze_ep(ep_grp, name):
    setup = ep_grp["setup"]
    diff = setup["difficulty"][()].decode() if isinstance(setup["difficulty"][()], bytes) else str(setup["difficulty"][()])
    K_f = np.asarray(setup["front_camera_intrinsic"][()], dtype=float)
    K_w = np.asarray(setup["wrist_camera_intrinsic"][()], dtype=float)
    ts_keys = sorted([k for k in ep_grp.keys() if k.startswith("timestep_")], key=lambda s: int(s.split("_")[1]))
    n = len(ts_keys)

    is_vid = np.array([bool(ep_grp[k]["info/is_video_demo"][()]) for k in ts_keys])
    eef = np.array([np.asarray(ep_grp[k]["obs/eef_state"][()], dtype=float).ravel()[:6] for k in ts_keys])
    grip = np.array([float(np.asarray(ep_grp[k]["obs/gripper_state"][()], dtype=float).ravel()[0]) for k in ts_keys])
    vid_idx = np.where(is_vid)[0]
    exe_idx = np.where(~is_vid)[0]
    v0, v1 = int(vid_idx[0]), int(vid_idx[-1])
    e0, e1 = int(exe_idx[0]), int(exe_idx[-1])

    print(f"\n================ {name} ({diff}) ================")
    # 1. Detect all objects at v0 and e0
    fr_v0 = pg.frame_from_h5(ep_grp[f"timestep_{v0}"], "front", v0)
    fr_e0 = pg.frame_from_h5(ep_grp[f"timestep_{e0}"], "front", e0)
    sc_v0 = pg.detect(fr_v0)
    sc_e0 = pg.detect(fr_e0)

    box_v0 = max(sc_v0.objects, key=lambda o: o.top)
    pegs_v0 = [o for o in sc_v0.objects if o.id != box_v0.id]
    box_e0 = max(sc_e0.objects, key=lambda o: o.top)
    pegs_e0 = [o for o in sc_e0.objects if o.id != box_e0.id]

    print(f"Box v0: xy={np.round(box_v0.xy, 4)} top={box_v0.top:.4f} L={box_v0.length:.4f} W={box_v0.width:.4f} yaw={np.degrees(box_v0.yaw):.2f}deg")
    print(f"Box e0: xy={np.round(box_e0.xy, 4)} top={box_e0.top:.4f} L={box_e0.length:.4f} W={box_e0.width:.4f} yaw={np.degrees(box_e0.yaw):.2f}deg")
    print(f"Box delta (e0 - v0): dxy={np.round(np.asarray(box_e0.xy) - np.asarray(box_v0.xy), 5)} dyaw={np.degrees(box_e0.yaw - box_v0.yaw):.2f}deg")

    # Check raw point cloud of the box at v0
    pw_v0, col_v0, _ = backproject_frame(ep_grp[f"timestep_{v0}/obs"], "front", K_f)
    bmask = (np.linalg.norm(pw_v0[:, :2] - box_v0.xy, axis=1) < 0.08) & (pw_v0[:, 2] > 0.005)
    bpts = pw_v0[bmask]
    btop = bpts[bpts[:, 2] > bpts[:, 2].max() - 0.005]
    print(f"Box raw cloud: z_max={bpts[:,2].max():.4f}, top_pts={len(btop)}, top_xy_mean={np.round(btop[:,:2].mean(0), 4)}, "
          f"top_span_x={btop[:,0].ptp():.4f}, top_span_y={btop[:,1].ptp():.4f}")

    # 2. Grasp event in video
    ev_vid = gripper_events(grip[vid_idx])
    t_grasp = v0 + ev_vid[0][0]
    # Find frame where finger settles closed
    t_closed = t_grasp
    while t_closed < v1 and grip[t_closed] > 0.012:
        t_closed += 1
    p_grasp = eef[t_closed, :3]
    rpy_grasp = eef[t_closed, 3:6]
    # Find which peg is closest to p_grasp
    target_peg = min(pegs_v0, key=lambda o: np.linalg.norm(o.xy - p_grasp[:2]))
    # Compute peg raw point cloud at v0
    pmask = (np.linalg.norm(pw_v0[:, :2] - target_peg.xy, axis=1) < 0.07) & (pw_v0[:, 2] > 0.005) & (pw_v0[:, 2] < 0.035)
    ppts = pw_v0[pmask]
    pcol = col_v0[pmask]
    # PCA on peg xy points
    p_mean = ppts[:, :2].mean(0)
    cov = np.cov((ppts[:, :2] - p_mean).T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    axis = eigvecs[:, 1]  # major axis
    proj = (ppts[:, :2] - p_mean) @ axis
    peg_len = proj.max() - proj.min()
    perp = np.array([-axis[1], axis[0]])
    peg_wid = ((ppts[:, :2] - p_mean) @ perp).ptp()
    peg_zmax = ppts[:, 2].max()
    # Measure colors of +axis half and -axis half
    c_pos = np.median(pcol[proj > 0.005], axis=0)
    c_neg = np.median(pcol[proj < -0.005], axis=0)
    grasp_along = float((p_grasp[:2] - p_mean) @ axis)
    grasp_perp = float((p_grasp[:2] - p_mean) @ perp)
    print(f"Target peg (id={target_peg.id}): center={np.round(p_mean, 4)} len={peg_len:.4f}m wid={peg_wid:.4f}m z_max={peg_zmax:.4f}m")
    print(f"  +axis color={np.round(c_pos).astype(int).tolist()} | -axis color={np.round(c_neg).astype(int).tolist()}")
    print(f"  Grasp @ t={t_closed} (v+{t_closed-v0}): p={np.round(p_grasp, 4)} rpy_deg={np.round(np.degrees(rpy_grasp), 2)} finger={grip[t_closed]:.4f}")
    print(f"  Grasp relative to peg center: along_axis={grasp_along:+.4f}m, perp={grasp_perp:+.4f}m (peg half-len={peg_len/2:.4f}m)")
    # Which direction does gripper local X point?
    R_grasp = R.from_euler("xyz", rpy_grasp).as_matrix()
    # Check relationship between R_grasp axes and peg axis
    print(f"  R_grasp col0 (TCP X)={np.round(R_grasp[:,0], 3)} col1 (TCP Y)={np.round(R_grasp[:,1], 3)} col2 (TCP Z)={np.round(R_grasp[:,2], 3)}")
    print(f"  peg axis={np.round(axis, 3)}, dot(TCP_X, peg_axis)={np.dot(R_grasp[:2,0], axis):+.3f}, dot(TCP_Y, peg_axis)={np.dot(R_grasp[:2,1], axis):+.3f}")

    # 3. Insertion trajectory in video (after lift, find where z drops to constant insertion height)
    vid_eef = eef[v0:v1+1]
    z_end = vid_eef[-1, 2]
    # Find all frames near z_end after t_closed + 50
    ins_frames = [t for t in range(t_closed + 50, v1 + 1) if abs(eef[t, 2] - z_end) < 0.005]
    if ins_frames:
        ti0, ti1 = ins_frames[0], ins_frames[-1]
        p0, p1 = eef[ti0, :3], eef[ti1, :3]
        delta = p1 - p0
        dist = np.linalg.norm(delta)
        unit = delta / max(dist, 1e-9)
        print(f"Video insertion flat phase: t=[{ti0}..{ti1}] ({ti1-ti0+1} frames), z={z_end:.4f}m (z_std={eef[ti0:ti1+1,2].std():.5f})")
        print(f"  p_start={np.round(p0, 4)} -> p_end={np.round(p1, 4)} | dist={dist:.4f}m | dir={np.round(unit, 4)}")
        print(f"  rpy_start_deg={np.round(np.degrees(eef[ti0, 3:6]), 2)} -> rpy_end_deg={np.round(np.degrees(eef[ti1, 3:6]), 2)}")
        # Check TCP axes during insertion vs insertion direction!
        R_ins = R.from_euler("xyz", eef[ti1, 3:6]).as_matrix()
        print(f"  R_ins col0 (TCP X)={np.round(R_ins[:,0], 3)} col1 (TCP Y)={np.round(R_ins[:,1], 3)}")
        print(f"  dot(TCP_X, ins_dir)={np.dot(R_ins[:2,0], unit[:2]):+.4f}, dot(TCP_Y, ins_dir)={np.dot(R_ins[:2,1], unit[:2]):+.4f}")
        # Compute where the peg tip (opposite end from grasp) is at ti0 and ti1!
        # Vector from TCP to peg center in TCP frame at grasp:
        v_tcp_to_peg_world = np.array([p_mean[0] - p_grasp[0], p_mean[1] - p_grasp[1], peg_zmax / 2.0 - p_grasp[2]])
        v_tcp_to_peg_local = R_grasp.T @ v_tcp_to_peg_world
        # Vector from TCP to insert tip (opposite end of peg, ~0.05m past peg center)
        sign_to_insert = -1.0 if grasp_along > 0 else 1.0
        insert_tip_world = np.array([p_mean[0] + sign_to_insert * (peg_len / 2.0) * axis[0],
                                     p_mean[1] + sign_to_insert * (peg_len / 2.0) * axis[1],
                                     peg_zmax / 2.0])
        v_tip_local = R_grasp.T @ (insert_tip_world - p_grasp)
        tip_at_ti0 = p0 + R_ins @ v_tip_local
        tip_at_ti1 = p1 + R_ins @ v_tip_local
        print(f"  v_tcp_to_peg_local={np.round(v_tcp_to_peg_local, 4)} | v_tip_local={np.round(v_tip_local, 4)}")
        print(f"  Estimated insert tip @ ti0={np.round(tip_at_ti0, 4)} | @ ti1={np.round(tip_at_ti1, 4)} | box_top_xy={np.round(btop[:,:2].mean(0), 4)}")
        # Check perpendicular distance of insertion line from box_top_xy
        b_ctr = btop[:, :2].mean(0)
        perp_ins = np.array([-unit[1], unit[0]])
        lat_off = float(np.dot(tip_at_ti1[:2] - b_ctr, perp_ins))
        along_off = float(np.dot(tip_at_ti1[:2] - b_ctr, unit[:2]))
        print(f"  Insert tip @ ti1 relative to box_top_xy: along={along_off:+.4f}m, lateral={lat_off:+.4f}m, z={tip_at_ti1[2]:.4f}m (box_z_mid={bpts[:,2].max()/2:.4f}m)")

    # 4. Also check exec trajectory flat phase vs video trajectory flat phase!
    exe_eef = eef[e0:e1+1]
    ez_end = exe_eef[-1, 2]
    eins = [t for t in range(e0 + 180, e1 + 1) if abs(eef[t, 2] - ez_end) < 0.005]
    if eins:
        ei0, ei1 = eins[0], eins[-1]
        print(f"Exec insertion flat phase: t=[{ei0}..{ei1}] ({ei1-ei0+1} frames), z={ez_end:.4f}m")
        print(f"  p_start={np.round(eef[ei0,:3], 4)} -> p_end={np.round(eef[ei1,:3], 4)}")
        print(f"  diff vs video end: dp={np.round(eef[ei1,:3] - eef[ti1,:3], 5)}, drpy_deg={np.round(np.degrees(eef[ei1,3:6] - eef[ti1,3:6]), 2)}")

    # 5. Check wrist depth of the held peg right after lift (e.g., t_closed + 70)
    t_lifted = min(v1, t_closed + 70)
    pw_w, col_w, _ = backproject_frame(ep_grp[f"timestep_{t_lifted}/obs"], "wrist", K_w)
    # Transform wrist cloud into TCP frame at t_lifted
    p_l = eef[t_lifted, :3]
    R_l = R.from_euler("xyz", eef[t_lifted, 3:6]).as_matrix()
    ploc = (pw_w - p_l) @ R_l
    # Points near TCP (within 15cm, excluding table z < 0.05)
    near = (pw_w[:, 2] > 0.06) & (np.linalg.norm(ploc, axis=1) < 0.14) & (ploc[:, 2] > -0.025) & (ploc[:, 2] < 0.025)
    if near.sum() > 20:
        # Look at protruding part: along major axis (> 0.025m from TCP)
        print(f"  Wrist cloud near held peg @ t={t_lifted} (z={p_l[2]:.3f}): {near.sum()} pts, "
              f"local_x=[{ploc[near,0].min():+.3f},{ploc[near,0].max():+.3f}] "
              f"local_y=[{ploc[near,1].min():+.3f},{ploc[near,1].max():+.3f}] "
              f"local_z=[{ploc[near,2].min():+.3f},{ploc[near,2].max():+.3f}]")


def main():
    with h5py.File(H5_PATH, "r") as f:
        for k in sorted(f.keys()):
            analyze_ep(f[k], k)


if __name__ == "__main__":
    main()
