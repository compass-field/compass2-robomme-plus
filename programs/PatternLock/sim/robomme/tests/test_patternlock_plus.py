"""Offline unit & demo-dry-run tests for PatternLock Compass2 fine skill (zero Plus starts)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from tasks import registry  # noqa: F401
from tasks import patternlock_plus as pl
from tasks import plus_geo as pg


def test_lattice_fit_transforms_and_stress():
    rng = np.random.default_rng(7)
    for R, C, sp, ang_deg, n_drop, n_dist in [
        (3, 3, 0.10, 0.0, 0, 0),
        (4, 4, 0.085, 14.5, 1, 2),
        (5, 5, 0.115, -18.0, 3, 4),
        (5, 5, 0.078, 22.0, 2, 3),
    ]:
        ang = np.deg2rad(ang_deg)
        ux = np.array([np.cos(ang), np.sin(ang)])
        uy = np.array([-np.sin(ang), np.cos(ang)])
        origin = np.array([-0.30, -0.18])
        true_pts = {}
        obs = []
        for r in range(R):
            for c in range(C):
                p = origin + r * sp * ux + c * sp * uy
                true_pts[(r + 1, c + 1)] = p
                obs.append(p + rng.normal(0, 0.0012, size=2))
        if n_drop:
            keep = rng.choice(len(obs), size=len(obs) - n_drop, replace=False)
            obs = [obs[i] for i in keep]
        for _ in range(n_dist):
            obs.append(origin + np.array([rng.uniform(-0.2, 0.6), rng.uniform(-0.2, 0.6)]))
        g = pl.fit_lattice(np.array(obs))
        assert g.ok, f"lattice fit failed for {R}x{C}: {g.reasons}"
        assert (g.rows, g.cols) == (R, C), f"shape {(g.rows, g.cols)} != {(R, C)}"
        assert abs(g.spacing - sp) < 0.004, f"spacing {g.spacing} vs {sp}"
        assert abs(g.angle_deg - ang_deg) < 1.5, f"angle {g.angle_deg} vs {ang_deg}"
        max_err = max(np.linalg.norm(g.points[k] - true_pts[k]) for k in true_pts)
        assert max_err < 0.005, f"max dot err {max_err:.4f}m"
    print("ok test_lattice_fit_transforms_and_stress")


def test_minimal_vertical_orientation():
    R_home = np.diag([1.0, -1.0, -1.0])
    for tilt_deg in (0.0, 12.0, 25.0, 38.0):
        for az_deg in (0, 45, 90, 135, 180, 225, 270, 315):
            th = np.deg2rad(tilt_deg)
            ph = np.deg2rad(az_deg)
            a_h = np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
            R_v, q_v = pl.minimal_vertical_orientation(R_home, a_h)
            a_w = R_v @ a_h
            assert np.allclose(a_w, [0.0, 0.0, -1.0], atol=1e-6), f"not vertical: {a_w}"
            assert np.allclose(pl.quat_to_rot(q_v), R_v, atol=1e-6)
            R_y = pl.rot_z(np.deg2rad(37.0)) @ R_v
            assert np.allclose(R_y @ a_h, [0.0, 0.0, -1.0], atol=1e-6)
    print("ok test_minimal_vertical_orientation")


def test_kinematic_pattern_passthrough_and_downsample():
    pts = {(r, c): np.array([-0.2 + (r - 1) * 0.1, -0.2 + (c - 1) * 0.1])
           for r in range(1, 6) for c in range(1, 6)}
    g = pl.GridModel(5, 5, pts, 0.1, 0.0, np.array([-0.2, -0.2]),
                     np.array([0.1, 0.0]), np.array([0.0, 0.1]), 25, 25, 0.0, True)
    gt = [(1, 1), (4, 1), (4, 4), (2, 2)]
    traj = []
    for k, rc in enumerate(gt):
        p = pts[rc]
        if k > 0:
            p0 = pts[gt[k - 1]]
            steps = int(np.ceil(np.linalg.norm(p - p0) / 0.008))
            for s in range(1, steps):
                xy = p0 + (s / steps) * (p - p0)
                traj.append([xy[0], xy[1], 0.07])
        for _ in range(12):
            traj.append([p[0], p[1], 0.07])
    traj = np.array(traj)
    src = np.arange(len(traj))
    nodes, _, _ = pl.extract_kinematic_pattern(traj, src, g, 0, len(traj))
    assert nodes == gt, f"full rate {nodes} != {gt}"
    idx = np.linspace(0, len(traj) - 1, len(traj) // 2).round().astype(int)
    nodes_ds, _, _ = pl.extract_kinematic_pattern(traj[idx], src[idx], g, 0, len(idx))
    assert nodes_ds == gt, f"downsampled {nodes_ds} != {gt}"
    print("ok test_kinematic_pattern_passthrough_and_downsample")


def test_kinematic_ignores_grazing_dot():
    pts = {(r, c): np.array([-0.2 + (r - 1) * 0.1, -0.2 + (c - 1) * 0.1])
           for r in range(1, 6) for c in range(1, 6)}
    g = pl.GridModel(5, 5, pts, 0.1, 0.0, np.array([-0.2, -0.2]),
                     np.array([0.1, 0.0]), np.array([0.0, 0.1]), 25, 25, 0.0, True)
    # Segment (5,1)->(4,4) passes near (4,3) while moving fast; must not register (4,3)
    gt = [(5, 1), (4, 4), (2, 2)]
    traj = []
    for k, rc in enumerate(gt):
        p = pts[rc]
        if k > 0:
            p0 = pts[gt[k - 1]]
            steps = int(np.ceil(np.linalg.norm(p - p0) / 0.009))
            for s in range(1, steps):
                xy = p0 + (s / steps) * (p - p0)
                traj.append([xy[0], xy[1], 0.07])
        for _ in range(12):
            traj.append([p[0], p[1], 0.07])
    traj = np.array(traj)
    src = np.arange(len(traj))
    nodes, _, _ = pl.extract_kinematic_pattern(traj, src, g, 0, len(traj))
    assert nodes == gt, f"grazing false positive: {nodes} != {gt}"
    print("ok test_kinematic_ignores_grazing_dot")


def test_plus_demos_offline_dry_run():
    h5_path = Path("<PLUS_DEMOS_DIR>/h5/record_dataset_PatternLock.h5")
    if not h5_path.exists():
        print("skip test_plus_demos_offline_dry_run (H5 not found)")
        return
    import h5py
    from plus_episode import PlusKinematics

    kin = PlusKinematics()
    with h5py.File(h5_path, "r") as f:
        for ep_key in sorted(f.keys()):
            g = f[ep_key]
            ts = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda s: int(s.split("_")[1]))
            K_f = g["setup"]["front_camera_intrinsic"][()]
            K_w = g["setup"]["wrist_camera_intrinsic"][()]
            demo_ts = [tk for tk in ts if bool(g[tk]["info"]["is_video_demo"][()])]
            exec_ts = [tk for tk in ts if not bool(g[tk]["info"]["is_video_demo"][()])]

            if len(demo_ts) > 512:
                ds_idx = np.linspace(0, len(demo_ts) - 1, 512).round().astype(int)
            else:
                ds_idx = np.arange(len(demo_ts))

            vid_rgb = np.stack([g[demo_ts[i]]["obs"]["front_rgb"][()] for i in ds_idx])
            vid_depth = np.stack([g[demo_ts[i]]["obs"]["front_depth"][()].squeeze() for i in ds_idx])
            vid_eef = np.stack([g[demo_ts[i]]["obs"]["eef_state"][()] for i in ds_idx])
            vid_q = np.stack([g[demo_ts[i]]["obs"]["joint_state"][()] for i in ds_idx])
            ext0 = np.asarray(g[demo_ts[0]]["obs"]["front_camera_extrinsic"][()], dtype=float)

            sample_i = sorted(set(np.linspace(0, len(ds_idx) - 1, min(12, len(ds_idx))).round().astype(int).tolist()))
            d_frs = [pg.Frame(rgb=vid_rgb[i], depth=vid_depth[i], extrinsic=ext0, K=K_f, q=vid_q[i], eef=vid_eef[i])
                     for i in sample_i]
            dgrid = pl.detect_grid_multi(d_frs)
            assert dgrid.ok and (dgrid.rows, dgrid.cols) == (5, 5), f"{ep_key} demo grid failed: {dgrid}"

            e0 = g[exec_ts[0]]["obs"]
            e_frs = [
                pg.Frame(rgb=e0["front_rgb"][()], depth=e0["front_depth"][()].squeeze(),
                         extrinsic=e0["front_camera_extrinsic"][()], K=K_f, q=e0["joint_state"][()], eef=e0["eef_state"][()]),
                pg.Frame(rgb=e0["wrist_rgb"][()], depth=e0["wrist_depth"][()].squeeze(),
                         extrinsic=e0["wrist_camera_extrinsic"][()], K=K_w, q=e0["joint_state"][()], eef=e0["eef_state"][()]),
            ]
            egrid = pl.detect_grid_multi(e_frs, expected_rc=(dgrid.rows, dgrid.cols))
            assert egrid.ok and (egrid.rows, egrid.cols) == (5, 5), f"{ep_key} exec grid failed: {egrid}"

            q0 = np.asarray(e0["joint_state"][()], dtype=float)
            p_fk0, q_fk0 = kin.fk_pose(q0)
            R_fk0 = kin._rot(q_fk0)
            stick = pl.fit_stick_from_depth(e0["wrist_depth"][()].squeeze(), e0["wrist_camera_extrinsic"][()],
                                            K_w, p_fk0, R_fk0, table_z=egrid.table_z, source="wrist")
            assert stick.ok, f"{ep_key} stick fit failed: {stick.reasons}"

            i0, i1, tip_xyz = pl._isolate_drawing_phase(vid_eef, vid_q, kin)
            vis_n, _, _ = pl.extract_visual_pattern(vid_rgb, tip_xyz, dgrid, ext0, K_f, i0, i1)
            kin_n, _, _ = pl.extract_kinematic_pattern(tip_xyz, ds_idx, dgrid, i0, i1)
            assert vis_n == kin_n and len(vis_n) >= 4, f"{ep_key} mismatch vis={vis_n} kin={kin_n}"

            R_v, _ = pl.minimal_vertical_orientation(R_fk0, stick.axis_h)
            seed = q0.copy()
            for rc in vis_n:
                xy = egrid.points[rc]
                p_tip = np.array([xy[0], xy[1], 0.068])
                ok_ik = False
                for yaw_deg in (0, 15, -15, 30, -30, 45, -45):
                    R_u = pl.rot_z(np.deg2rad(yaw_deg)) @ R_v
                    q_u = pl.rot_to_quat(R_u)
                    p_v3 = p_tip - R_u @ stick.tip_h
                    sol = kin.ik(p_v3, q_u, seed)
                    if sol is not None:
                        seed = sol
                        ok_ik = True
                        break
                assert ok_ik, f"{ep_key}: IK failed at {rc} xy={xy}"
            print(f"  demo {ep_key}: grid=5x5 sp={egrid.spacing:.4f}m ang={egrid.angle_deg:.1f}deg "
                  f"stick={stick.angle_deg:.1f}deg L={stick.length * 1000:.0f}mm pattern({len(vis_n)})={vis_n} OK")
    print("ok test_plus_demos_offline_dry_run")


if __name__ == "__main__":
    test_lattice_fit_transforms_and_stress()
    test_minimal_vertical_orientation()
    test_kinematic_pattern_passthrough_and_downsample()
    test_kinematic_ignores_grazing_dot()
    test_plus_demos_offline_dry_run()
