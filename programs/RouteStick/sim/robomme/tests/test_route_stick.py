#!/usr/bin/env python3
"""NumPy-only unit tests for RouteStick orientation, arc geometry, joint7 unwinding, and cartesian_to_joint(quats)."""
import math, sys
from pathlib import Path
from collections import Counter
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tasks.registry  # noqa: F401
from tasks.route_stick_plus import quat_from_yaw, yaw_from_quat, build_hop_arc, choose_unwind_delta_yaw, wrap_angle
from runtime import cartesian_to_joint, StepObs


def test_yaw_quat_roundtrip():
    for y in np.linspace(-math.pi + 0.05, math.pi - 0.05, 19):
        q = quat_from_yaw(y)
        assert abs(np.linalg.norm(q) - 1.0) < 1e-9
        y2 = yaw_from_quat(q)
        assert abs(wrap_angle(y - y2)) < 1e-6, f"mismatch {y} vs {y2}"
    print("ok test_yaw_quat_roundtrip")


def test_arc_direction_and_yaw_continuity():
    t0 = np.array([-0.15, -0.10])
    t1 = np.array([-0.15, 0.05])
    bc = 0.5 * (t0 + t1)
    for direction, sign in [("clockwise", 1.0), ("counterclockwise", -1.0)]:
        pts, yaws, n_out = build_hop_arc(t0, t1, bc, direction, 0.02, 0.10, need_yaw=True, n_pts=60)
        line_vec = t1 - t0
        rel = pts[:, :2] - t0[None, :]
        cross = line_vec[0] * rel[:, 1] - line_vec[1] * rel[:, 0]
        assert np.mean(cross) * sign > 0.005, f"wrong sign for {direction}: {np.mean(cross)}"
        # Continuous yaw (no 2pi jumps) and midpoint in [-pi/2, +pi/2]
        assert np.max(np.abs(np.diff(yaws))) < 0.15
        assert abs(yaws[len(yaws) // 2]) <= 0.5 * math.pi + 1e-6
    print("ok test_arc_direction_and_yaw_continuity")


def test_joint7_unwind():
    # Near upper limit j7=+2.5, turning by 180 deg must DECREASE j7 (positive dyaw since dj7 ~= -dyaw)
    d1 = choose_unwind_delta_yaw(cur_yaw=-1.5, target_yaw=1.64, cur_j7=2.5)
    assert d1 > 0 and -2.7 <= (2.5 - d1) <= 2.7, f"bad d1={d1}"
    # Near lower limit j7=-1.5, turning by 180 deg must INCREASE j7 (negative dyaw)
    d2 = choose_unwind_delta_yaw(cur_yaw=2.0, target_yaw=-1.14, cur_j7=-1.5)
    assert d2 < 0 and -2.7 <= (-1.5 - d2) <= 2.7, f"bad d2={d2}"
    print("ok test_joint7_unwind")


def test_cartesian_to_joint_quats():
    class DummyKin:
        def __init__(self):
            self.seen_quats = []
        def fk_pose(self, q):
            return np.array([0.0, 0.0, 0.1]), quat_from_yaw(0.0)
        def ik(self, p, quat, seed):
            self.seen_quats.append(quat.copy())
            return seed.copy()
    class DummyEp:
        kin = DummyKin()
        home_quat = quat_from_yaw(0.0)
        restore_orientation = True
    o = StepObs(0, np.zeros(3), np.zeros(3), np.zeros(7), 0.0, -1.0, None, None, None, None)
    qs = [quat_from_yaw(0.3), quat_from_yaw(0.6)]
    out = cartesian_to_joint(DummyEp(), o, np.zeros((2, 3)), [-1.0, -1.0], Counter(), quats=qs)
    assert out.shape == (2, 8)
    assert np.allclose(DummyEp.kin.seen_quats[0], qs[0])
    assert np.allclose(DummyEp.kin.seen_quats[1], qs[1])
    print("ok test_cartesian_to_joint_quats")




def test_detect_wrist_red_and_trail():
    from tasks.route_stick_plus import detect_wrist_red_and_trail
    # Synthetic wood table (256x256)
    img = np.full((256, 256, 3), [155, 92, 52], dtype=np.uint8)
    depth_mm = np.full((256, 256), 160.0, dtype=np.float32)
    # No red target yet
    nr, nt = detect_wrist_red_and_trail(img, depth_mm)
    assert nr == 0 and nt == 0, (nr, nt)
    # Add bright red vertical board in upper ROI (closer to camera: 60mm vs 160mm table) -> MUST be rejected by depth!
    img[110:145, 60:110] = [230, 20, 20]
    depth_mm[110:145, 60:110] = 60.0
    nr_b, _ = detect_wrist_red_and_trail(img, depth_mm)
    assert nr_b == 0, f"red board leaked through depth filter: {nr_b}"
    # Add activated red target disk at table depth (160mm) centered at (150, 130)
    yy, xx = np.mgrid[0:256, 0:256]
    disk = ((yy - 150) ** 2 + (xx - 130) ** 2) <= 14 ** 2
    img[disk] = [220, 20, 20]
    depth_mm[disk] = 160.0
    nr_t, nt_t = detect_wrist_red_and_trail(img, depth_mm)
    assert nr_t >= 400 and nt_t == 0, (nr_t, nt_t)
    # Add white trail beads outside target disk (distance ~25..40px from target center)
    img[146:154, 92:108] = [245, 245, 245]
    nr2, nt2 = detect_wrist_red_and_trail(img, depth_mm)
    assert nr2 >= 400 and nt2 >= 60, (nr2, nt2)
    # Verify scale invariance under 0.55x dim lighting
    nr_d, nt_d = detect_wrist_red_and_trail((img.astype(float) * 0.55).astype(np.uint8), depth_mm)
    assert nr_d >= 350 and nt_d >= 60, (nr_d, nt_d)
    print("ok test_detect_wrist_red_and_trail")

if __name__ == "__main__":
    test_yaw_quat_roundtrip()
    test_arc_direction_and_yaw_continuity()
    test_joint7_unwind()
    test_cartesian_to_joint_quats()
    test_detect_wrist_red_and_trail()
