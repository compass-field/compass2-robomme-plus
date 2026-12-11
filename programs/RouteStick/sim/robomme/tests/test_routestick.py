"""Unit tests for general Stage orientation/step extensions and RouteStick fine skill."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import field
import runtime
from tasks import registry, routestick_plus as rs


def test_stage_quat_and_step_defaults():
    g = np.array([0.0, 0.0, 0.1])
    s0 = field.Stage("base", g, [0.02, 0.02, 0.02], field.Workspace(g, 0.05, 0.2))
    assert s0.quat is None and s0.quat_tol == 0.0 and s0.rot_step is None and s0.max_step is None

    q = np.array([0.0, 2.0, 0.0, 0.0])
    s1 = field.Stage("rot", g, [0.02, 0.02, 0.02], field.Workspace(g, 0.0, 0.0),
                     quat=q, quat_tol=0.15, rot_step=math.radians(4.0), max_step=0.005)
    assert abs(np.linalg.norm(s1.quat) - 1.0) < 1e-9
    assert s1.quat_tol == 0.15 and s1.max_step == 0.005


def test_quat_angle_and_quat_for_yaw():
    q_home = np.array([0.0, 1.0, 0.0, 0.0])
    assert runtime.quat_angle(q_home, q_home) < 1e-9
    assert runtime.quat_angle(q_home, -q_home) < 1e-9
    q90 = rs.quat_for_yaw(math.pi / 2, q_home)
    assert abs(runtime.quat_angle(q_home, q90) - math.pi / 2) < 1e-6
    q180 = rs.quat_for_yaw(math.pi, q_home)
    assert abs(runtime.quat_angle(q_home, q180) - math.pi) < 1e-6


def test_route_extraction_and_cw_ccw_convention():
    # 5 targets along +y (spacing 0.15), 4 boards between them
    targs = np.array([[0.0, -0.30 + 0.15 * i] for i in range(5)], dtype=float)
    boards = np.array([[0.0, -0.225 + 0.15 * i] for i in range(4)], dtype=float)
    lay = rs.SceneLayout(targs, boards, np.array([0.0, 1.0]), 0.0, 0.15, 0.13, 0.035, 0.02)

    # Synthetic EEF: start at 1, go 1->2 CW (rel_x < 0 -> cross > 0), then 2->3 CCW (rel_x > 0 -> cross < 0)
    def arc(a, b, sign, n=25):
        chord = b - a
        du = chord / np.linalg.norm(chord)
        perp = np.array([-du[1], du[0]])
        ctrl = 0.5 * (a + b) + sign * 0.20 * perp
        us = np.linspace(0.0, 1.0, n)
        xy = np.array([((1 - u) ** 2) * a + 2 * (1 - u) * u * ctrl + (u ** 2) * b for u in us])
        return np.column_stack([xy, np.full(n, 0.07), np.zeros((n, 3))])

    traj = np.vstack([
        np.array([[-0.06, 0.0, 0.47, -3.14, 0.0, 0.0]]),
        arc(targs[1], targs[2], +1.0),
        arc(targs[2], targs[3], -1.0),
    ])
    route = rs._extract_route_from_eef(traj, lay)
    assert route is not None and not route.uncertain_reasons
    assert route.start_idx == 1
    assert [(h.from_idx, h.to_idx, h.direction) for h in route.hops] == [
        (1, 2, "clockwise"), (2, 3, "counterclockwise"),
    ]


def test_tool_geometry_short_and_standard():
    # Standard stick: tip at z=0.4755 when eef z=0.4745 -> dz=+0.001 -> z_draw=0.069, needs_yaw=False for 0.131 board
    # Short stick: tip at z=0.5375 -> dz=+0.063 -> z_draw=0.015, needs_yaw=True for 0.131 board
    wK = np.array([[128.0, 0.0, 128.0], [0.0, 128.0, 128.0], [0.0, 0.0, 1.0]])
    wE = np.array([[0.0, -1.0, 0.0, 0.02], [-1.0, 0.0, 0.0, -0.014], [0.0, 0.0, -1.0, 0.5885]])
    for d_mm, expect_yaw in [(113.0, False), (51.0, True)]:
        wd = np.full((256, 256), 588.0, dtype=float)
        wd[160:175, 145:160] = d_mm
        pkt = {"eef": np.array([-0.0605, 0.0, 0.4745, -3.1416, 0.0, 0.0]),
               "wrist_depth": wd, "wrist_extrinsic": wE, "wrist_intrinsics": wK}
        tp = rs.measure_tool_geometry(pkt, board_top=0.131)
        assert tp.needs_yaw is expect_yaw, f"d_mm={d_mm}: got {tp}"


def test_registry_and_fresh_bumps():
    assert "RouteStick" in registry.TASKS
    assert registry.TASKS["RouteStick"].robot == "tool"
    # Verify Bump objects are never shared across stages
    targs = np.array([[0.0, -0.30 + 0.15 * i] for i in range(5)], dtype=float)
    boards = np.array([[0.0, -0.225 + 0.15 * i] for i in range(4)], dtype=float)
    lay = rs.SceneLayout(targs, boards, np.array([0.0, 1.0]), 0.0, 0.15, 0.13, 0.035, 0.02)
    b1 = [field.Bump(f"b{i}", np.array([xy[0], xy[1], 0.06]), np.array([0.028, 0.028, 0.08])) for i, xy in enumerate(lay.boards)]
    b2 = [field.Bump(f"b{i}", np.array([xy[0], xy[1], 0.06]), np.array([0.028, 0.028, 0.08])) for i, xy in enumerate(lay.boards)]
    s1 = field.Stage("s1", np.array([0.0, -0.30, 0.07]), [0.02, 0.02, 0.02], field.Workspace([0, 0, 0], 0, 0), b1)
    s2 = field.Stage("s2", np.array([0.0, +0.30, 0.07]), [0.02, 0.02, 0.02], field.Workspace([0, 0, 0], 0, 0), b2)
    assert s1.bumps[0] is not s2.bumps[0]
    assert s1.bumps[0].kappa != s2.bumps[0].kappa



def test_stage_tau_rejects_hover():
    g = np.array([0.1, 0.0, 0.07])
    start = np.array([0.0, 0.0, 0.07])
    hover = np.tile(start, (8, 1))
    s_def = field.Stage("def", g, [0.02, 0.02, 0.02], field.Workspace(g, 0.0, 0.0))
    s_req = field.Stage("req", g, [0.02, 0.02, 0.02], field.Workspace(g, 0.0, 0.0), min_drop_frac=0.30)
    assert field.chunk_decision(s_def, start, hover)["accept"] is True
    assert field.chunk_decision(s_req, start, hover)["accept"] is False
    # Brisk progress toward goal is still accepted even with min_drop_frac=0.30
    prog = np.linspace(start, g, 8)
    assert field.chunk_decision(s_req, start, prog)["accept"] is True

if __name__ == "__main__":
    for fn in [test_stage_quat_and_step_defaults, test_quat_angle_and_quat_for_yaw,
               test_route_extraction_and_cw_ccw_convention, test_tool_geometry_short_and_standard,
               test_registry_and_fresh_bumps, test_stage_tau_rejects_hover]:
        fn()
        print("ok", fn.__name__)


def test_elliptical_arc_symmetry_and_reversal():
    """Verify elliptical arc endpoints are row-perpendicular, back/front branches stay centered,
    and same-side reversals match yaws exactly with zero cusp."""
    import math
    import numpy as np
    import tasks.registry  # noqa: F401
    import tasks.routestick_plus as rp

    # Rotated layout matching Plus episode_2 geometry (~34 deg)
    u = np.array([-0.542, 0.8404], dtype=float)
    u = u / np.linalg.norm(u)
    t_xy = np.array([np.array([0.04, -0.16]) + k * 0.144 * u for k in range(5)])
    b_xy = 0.5 * (t_xy[:-1] + t_xy[1:])
    row_ang = rp._wrap_pi(math.atan2(float(u[1]), float(u[0])) - 0.5 * math.pi)
    lay = rp.SceneLayout(t_xy, b_xy, u, row_ang, 0.144, 0.131, 0.039, 0.016, 5, 4, 0.001)

    dummy = object.__new__(rp.RouteStickField)
    dummy.layout = lay
    dummy.extra_apex = 0.0

    # Front-side 3->4 CCW and its reverse 4->3 CW must have identical reversed pts & yaws
    pf, yf = dummy._arc_pts_and_yaws(3, 4, "counterclockwise", needs_yaw=True)
    pr, yr = dummy._arc_pts_and_yaws(4, 3, "clockwise", needs_yaw=True)
    assert len(pf) == 15 and len(pr) == 15
    assert np.allclose(pf, pr[::-1], atol=1e-6)
    assert np.allclose(yf, yr[::-1], atol=1e-6)
    # Endpoints must sit in [row_ang - pi/2, row_ang + pi/2] (exact +/- pi/2 from row_ang)
    assert abs(abs(yf[0] - row_ang) - 0.5 * math.pi) < 1e-3
    assert abs(abs(yf[-1] - row_ang) - 0.5 * math.pi) < 1e-3

    # Back-side 1->2 CW must ALSO keep midpoint yaw centered at row_ang (not row_ang +/- pi)
    pb, yb = dummy._arc_pts_and_yaws(1, 2, "clockwise", needs_yaw=True)
    assert abs(yb[len(yb) // 2] - row_ang) < 1e-3
    assert abs(yb[0] - row_ang) <= 0.5 * math.pi + 1e-3
    assert abs(yb[-1] - row_ang) <= 0.5 * math.pi + 1e-3
