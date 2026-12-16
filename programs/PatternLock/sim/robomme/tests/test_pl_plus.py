"""Unit tests for PatternLock COMPASS2-High fine skill (tasks/pl_plus.py)."""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tasks import registry  # noqa: F401
from tasks import pl_plus as pl


def test_target_draw_R_vertical_across_tilts():
    rng = np.random.default_rng(7)
    for _ in range(40):
        ang = rng.uniform(0.0, np.deg2rad(45.0))
        az = rng.uniform(-np.pi, np.pi)
        u = np.array([math.sin(ang) * math.cos(az), math.sin(ang) * math.sin(az), math.cos(ang)])
        for yaw in (0.0, 0.3, -0.5):
            Rm = pl.target_draw_R(u, yaw_world_rad=yaw)
            assert np.allclose(Rm.T @ Rm, np.eye(3), atol=1e-6)
            assert abs(np.linalg.det(Rm) - 1.0) < 1e-6
            world_axis = Rm @ u
            assert np.allclose(world_axis, np.array([0.0, 0.0, -1.0]), atol=1e-6)


def test_stick_calib_roundtrip_and_palm_clearance():
    u = np.array([-0.15, 0.47, math.sqrt(1.0 - 0.15**2 - 0.47**2)])
    calib = pl.StickCalib(
        u_stick_h=u, length=0.045, radius=0.008, rms_mm=0.2, n_inliers=500,
        axial_span=0.03, length_clipped=False, confident=True, source="test",
        xy_bias=np.array([0.004, -0.006]),
    )
    Rm = pl.target_draw_R(u)
    p_tip = np.array([-0.22, -0.15, 0.068])
    p_eef = calib.eef_for_tip_world(p_tip, Rm)
    p_tip_back = calib.tip_from_eef_world(p_eef, Rm)
    assert np.allclose(p_tip, p_tip_back, atol=1e-9)
    z_min = calib.min_safe_eef_z(Rm, table_z=0.0)
    assert -0.05 < z_min < 0.10


def test_fit_stick_cylinder_synthetic_one_sided_views():
    rng = np.random.default_rng(99)
    for ang_deg, az_deg, L_true, r_true in [
        (0.0, 0.0, 0.100, 0.008),
        (18.0, 125.0, 0.072, 0.008),
        (35.0, -110.0, 0.045, 0.007),
        (42.0, 45.0, 0.135, 0.010),
    ]:
        ang, az = math.radians(ang_deg), math.radians(az_deg)
        u_true = np.array([math.sin(ang) * math.cos(az), math.sin(ang) * math.sin(az), math.cos(ang)])
        # Build orthonormal frame around u_true
        t1 = np.cross(u_true, np.array([1.0, 0.0, 0.0]) if abs(u_true[0]) < 0.8 else np.array([0.0, 1.0, 0.0]))
        t1 /= np.linalg.norm(t1)
        t2 = np.cross(u_true, t1)
        # Simulate one-sided camera view (phi in [-pi/2, +pi/2]) with 0.5mm noise
        n = 400
        s = rng.uniform(0.015, L_true, size=n)
        phi = rng.uniform(-0.45 * np.pi, 0.45 * np.pi, size=n)
        pts = (
            pl.STICK_BASE_H[None, :]
            + s[:, None] * u_true[None, :]
            + r_true * (np.cos(phi)[:, None] * t1[None, :] + np.sin(phi)[:, None] * t2[None, :])
            + rng.normal(0.0, 0.0004, size=(n, 3))
        )
        c = pl.fit_stick_cylinder(pts, length_clipped=False, source="synth", fixed_r=None)
        err_deg = math.degrees(math.acos(float(np.clip(np.dot(c.u_stick_h, u_true), -1.0, 1.0))))
        assert err_deg < 1.5, f"err={err_deg:.2f}deg for ({ang_deg},{az_deg},{L_true})"
        assert abs(c.length - L_true) < 0.004, f"dL={c.length - L_true}"
        assert c.confident


def test_fit_stick_cylinder_empty_never_raises():
    c = pl.fit_stick_cylinder(np.zeros((0, 3)), source="empty")
    assert not c.confident
    assert c.n_inliers == 0


def test_kinematic_sequence_downsampled_passthrough():
    # 5x5 grid spacing 0.10m
    nodes_xy = {(r, c): np.array([-0.3 + (r - 1) * 0.1, -0.2 + (c - 1) * 0.1]) for r in range(1, 6) for c in range(1, 6)}
    grid = pl.GridModel(
        rows=5, cols=5, origin=np.array([-0.3, -0.2]), v_row=np.array([0.1, 0.0]), v_col=np.array([0.0, 0.1]),
        nodes_xy=nodes_xy, node_uv={}, node_masks={}, spacing=0.1, spacing_row=0.1, spacing_col=0.1,
        angle_deg=0.0, table_z=0.0, fit_err_mm=0.0, n_raw=25, n_inliers=25,
    )
    # Path: (1,1) -> (1,5) passing straight through (1,2),(1,3),(1,4) at 5mm/tick, then dwell at (1,5), then -> (4,5)
    traj = []
    # Dwell 15 ticks at (1,1)
    for _ in range(15):
        traj.append([*nodes_xy[(1, 1)], 0.07])
    # Move smoothly (1,1) -> (1,5) in 80 ticks (5mm/tick)
    for k in range(1, 81):
        p = nodes_xy[(1, 1)] + (k / 80.0) * (nodes_xy[(1, 5)] - nodes_xy[(1, 1)])
        traj.append([*p, 0.07])
    # Dwell 15 ticks at (1,5)
    for _ in range(15):
        traj.append([*nodes_xy[(1, 5)], 0.07])
    # Move smoothly (1,5) -> (4,5) in 60 ticks (5mm/tick)
    for k in range(1, 61):
        p = nodes_xy[(1, 5)] + (k / 60.0) * (nodes_xy[(4, 5)] - nodes_xy[(1, 5)])
        traj.append([*p, 0.07])
    for _ in range(10):
        traj.append([*nodes_xy[(4, 5)], 0.07])
    traj = np.array(traj)
    # Test both native and 2x downsampled!
    for stride in (1, 2):
        idx = np.arange(0, len(traj), stride)
        verts, passthroughs, _ = pl._extract_kinematic_sequence(traj[idx], idx, grid)
        assert [v["rc"] for v in verts] == [(1, 1), (1, 5), (4, 5)]
        assert len(passthroughs) >= 4

if __name__ == "__main__":
    for _n, _f in sorted(globals().items()):
        if _n.startswith("test_") and callable(_f):
            _f()
            print("ok", _n)
