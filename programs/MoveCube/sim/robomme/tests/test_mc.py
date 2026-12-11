"""NumPy-only unit tests for MoveCube geometry, video analyzer, and field builders."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tasks import registry  # noqa: F401,E402
from tasks import mc_plus as mp  # noqa: E402
from tasks import mc_video as mv  # noqa: E402


def _make_rect_cloud(x0, x1, y0, y1, z=0.025, n=25):
    xs = np.linspace(x0, x1, n)
    ys = np.linspace(y0, y1, max(5, int(n * (y1 - y0) / max(x1 - x0, 1e-3))))
    X, Y = np.meshgrid(xs, ys)
    return np.column_stack([X.ravel(), Y.ravel(), np.full(X.size, z)])


def test_extract_tool_geometry_kinds():
    # Poke: straight shaft + small handle
    poke = _make_rect_cloud(-0.14, 0.14, -0.012, 0.012)
    rgb_p = np.zeros((len(poke), 3))
    rgb_p[poke[:, 0] < -0.06] = [40, 170, 180]  # teal handle on -x
    rgb_p[poke[:, 0] > 0.06] = [220, 150, 120]  # peach tip on +x
    gp = mv.extract_tool_geometry(poke, rgb_p)
    assert gp["kind_geom"] == "poke", gp
    assert gp["grasp_xy"][0] < -0.08, gp

    # Hook: straight shaft + asymmetric L-bend at +x end
    shaft = _make_rect_cloud(-0.14, 0.14, -0.010, 0.010)
    bend = _make_rect_cloud(0.11, 0.14, 0.010, 0.070, n=10)
    hook = np.vstack([shaft, bend])
    gh = mv.extract_tool_geometry(hook)
    assert gh["kind_geom"] == "hook", gh
    assert gh["grasp_xy"][0] < -0.08, gh
    assert abs(gh["hook_bend_vec"][1]) > 0.015, gh

    # Scoop: shorter with wide symmetric pan at +x end
    handle = _make_rect_cloud(-0.10, 0.0, -0.012, 0.012, n=15)
    pan = _make_rect_cloud(0.0, 0.09, -0.045, 0.045, n=15)
    scoop = np.vstack([handle, pan])
    gs = mv.extract_tool_geometry(scoop)
    assert gs["kind_geom"] == "scoop", gs
    assert gs["grasp_xy"][0] < -0.04, gs


def test_extract_cue_and_ramp_geometry():
    # Cue: butt holder at (-0.28, 0.44, z=0.12), bridge at (-0.20, 0.41, z=0.045), tip to (-0.05, 0.35, z=0.025)
    shaft = np.column_stack([np.linspace(-0.28, -0.05, 40), np.linspace(0.44, 0.35, 40), np.linspace(0.10, 0.025, 40)])
    butt = np.column_stack([np.full(15, -0.28) + np.linspace(-0.01, 0.01, 15), np.full(15, 0.44), np.full(15, 0.135)])
    bridge = np.column_stack([np.full(15, -0.20) + np.linspace(-0.01, 0.01, 15), np.full(15, 0.41), np.full(15, 0.046)])
    cue = np.vstack([shaft, butt, bridge])
    gc = mv.extract_cue_geometry(cue, cube_xy=[0.0, 0.32])
    assert np.linalg.norm(np.array(gc["grasp_xy"]) - np.array([-0.28, 0.44])) < 0.025, gc
    assert np.linalg.norm(np.array(gc["pivot_xy"]) - np.array([-0.20, 0.41])) < 0.025, gc

    # Ramp: sloped from x=-0.40 (z=0.12) down to x=-0.20 (z=0.02)
    xs = np.linspace(-0.40, -0.20, 20)
    ys = np.linspace(-0.08, 0.08, 15)
    X, Y = np.meshgrid(xs, ys)
    Z = 0.12 - (X + 0.40) / 0.20 * 0.10
    ramp_pts = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    gr = mv.extract_ramp_geometry(ramp_pts)
    assert gr["hi_xy"][0] < gr["lo_xy"][0]
    assert abs(mv.ramp_height_at(gr, [-0.30, 0.0]) - 0.07) < 0.015


def test_quat_and_fresh_bumps():
    q0 = mp._quat_yaw_pitch(0.0, 0.0)
    assert np.allclose(q0, [0.0, 1.0, 0.0, 0.0])
    qp = mp._quat_yaw_pitch(-0.5, 0.3)
    assert abs(np.linalg.norm(qp) - 1.0) < 1e-8
    scene_info = {"cube": {"xy": [0.1, 0.1]}, "tools": [{"xy": [-0.1, -0.1], "grasp_xy": [-0.1, -0.1], "width": 0.03}]}
    b1 = mp._make_bumps(scene_info)
    b2 = mp._make_bumps(scene_info)
    assert len(b1) == 2 and len(b2) == 2 and b1[0] is not b2[0]


def test_find_held_peach_tip_rgbd_synthetic():
    from types import SimpleNamespace
    from tasks import plus_geo as pg
    H, W = 64, 64
    K = np.array([[50.0, 0.0, 32.0], [0.0, 50.0, 32.0], [0.0, 0.0, 1.0]])
    ext = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.80]])
    # Synthetic world point at [-0.10, -0.14, 0.14]: in cam frame = E[:, :3] @ p + E[:, 3] = [-0.10, 0.14, 0.66]
    depth = np.full((H, W), 800.0, dtype=float)
    rgb = np.full((H, W, 3), 120, dtype=np.uint8)
    # Place 5x5 peach block near u=24..28, v=41..45 at depth=660mm -> world [-0.10, -0.14, 0.14]
    depth[41:46, 24:29] = 660.0
    rgb[41:46, 24:29] = [210, 145, 100]
    fr = pg.Frame(rgb=rgb, depth=depth, extrinsic=ext, K=K)
    sc = SimpleNamespace(plane=(0.0, 0.0, 0.0), robot=np.zeros((H, W), dtype=bool))
    tip = mv.find_held_peach_tip_rgbd(fr, sc, [-0.30, 0.05], 0.14)
    assert tip is not None and abs(tip[0] - (-0.08)) < 0.05 and abs(tip[1] - (-0.14)) < 0.05, tip


def test_ramp_clearance_and_cue_pick_floor():
    ramp = {"xy": [-0.115, -0.176], "lo_xy": [-0.05, -0.10], "hi_xy": [-0.15, -0.25]}
    assert mp._ramp_clearance([-0.208, -0.306], ramp) < 0.12
    assert mp._ramp_clearance([-0.347, -0.262], ramp) > 0.18


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
