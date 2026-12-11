"""Unit tests and offline Plus-demo dry runs for VideoPlaceButton (no simulator, no model calls)."""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from tasks import registry
from tasks import vpb_video as vv
from tasks import vpb_plus as vp


def test_registry():
    assert "VideoPlaceButton" in registry.TASKS
    spec = registry.get("VideoPlaceButton")
    assert spec.build_plus == "tasks.vpb_plus:build_plus"
    assert spec.skill == "videoplacebutton"
    print("ok test_registry")


def test_parse_instruction():
    cases = [
        ("watch the video carefully, then place the red cube on the target right before the button was pressed",
         "red", "before", 0, True, True),
        ("watch the video carefully, and place the blue cube on the target where it was placed immediately after the button was pressed",
         "blue", "after", 0, False, True),
        ("watch the video carefully, then place the green cube on the target where it was last placed before the button was pressed",
         "green", "before", 0, True, True),
        ("watch the video carefully, then place the red cube on the target where it was first placed after the button was pressed",
         "red", "after", 0, False, True),
        ("watch the video carefully, then place the yellow cube on the second target after the button was pressed",
         "yellow", "after", 1, False, True),
        ("do something mysterious without mentioning a color",
         None, "after", 0, False, False),
    ]
    for g, col, rel, ord_, fend, ok in cases:
        p = vv.parse_vpb_instruction(g)
        assert p.cube_color == col, (g, p)
        assert p.relation == rel, (g, p)
        assert p.ordinal == ord_, (g, p)
        assert p.from_end == fend, (g, p)
        assert p.parsed_ok == ok, (g, p)
    print("ok test_parse_instruction")


def test_solve_swap_window_synthetic():
    slots = [np.array([-0.2, -0.1]), np.array([0.0, 0.1]), np.array([0.2, -0.1]), np.array([0.0, -0.2])]
    # Simulate clean 2-pair simultaneous swap: 0<->1 and 2<->3 over 10 frames along opposite curved lanes
    ts = list(range(0, 33, 3))
    win = []
    for idx, t in enumerate(ts):
        s = idx / (len(ts) - 1)
        # curved lane offset
        arch = 0.08 * np.sin(np.pi * s)
        p0 = (1 - s) * slots[0] + s * slots[1] + np.array([0.0, arch])
        p1 = (1 - s) * slots[1] + s * slots[0] + np.array([0.0, -arch])
        p2 = (1 - s) * slots[2] + s * slots[3] + np.array([arch, 0.0])
        p3 = (1 - s) * slots[3] + s * slots[2] + np.array([-arch, 0.0])
        dets = [(p0, 200), (p1, 200), (p2, 200), (p3, 200)]
        states = ["EMPTY"] * 4 if 0 < idx < len(ts) - 1 else ["DISC"] * 4
        win.append((idx, states, dets))
    perm, unc, why = vv.solve_swap_window(win, {0, 1, 2, 3}, slots, ts)
    assert perm == {0: 1, 1: 0, 2: 3, 3: 2}, (perm, unc, why)
    assert not unc, why
    print("ok test_solve_swap_window_synthetic")


def test_fresh_bumps_not_shared():
    specs = [("b0", [0.1, 0.1, 0.02], [0.04, 0.04, 0.06], 1.2)]
    b1 = vp._fresh_bumps(specs)
    b2 = vp._fresh_bumps(specs)
    assert b1[0] is not b2[0]
    b1[0].fit(np.array([0.0, 0.0, 0.02]))
    b2[0].fit(np.array([0.5, 0.5, 0.02]))
    assert b1[0].kappa != b2[0].kappa
    print("ok test_fresh_bumps_not_shared")


def test_offline_plus_demos():
    import h5py
    h5_path = Path("<PLUS_DEMOS_DIR>/h5/record_dataset_VideoPlaceButton.h5")
    if not h5_path.exists():
        print("skip test_offline_plus_demos (no demos)")
        return
    with h5py.File(h5_path, "r") as f:
        for epk in sorted(f.keys()):
            g = f[epk]
            n = len([k for k in g.keys() if k.startswith("timestep_")])
            nv = sum(1 for t in range(n) if bool(g[f"timestep_{t}/info/is_video_demo"][()]))
            vid_idx = np.linspace(0, nv - 1, min(nv, 512)).round().astype(int).tolist()
            all_idx = vid_idx + [nv]
            npz = {
                "rgb": np.stack([g[f"timestep_{t}/obs/front_rgb"][()] for t in all_idx]),
                "depth": np.stack([g[f"timestep_{t}/obs/front_depth"][()].squeeze() for t in all_idx]),
                "eef": np.stack([g[f"timestep_{t}/obs/eef_state"][()] for t in all_idx]),
                "gripper": np.stack([g[f"timestep_{t}/obs/gripper_state"][()] for t in all_idx]),
                "joints": np.stack([g[f"timestep_{t}/obs/joint_state"][()] for t in all_idx]),
                "src_index": np.array(all_idx),
            }
            reset_pkt = {
                "rgb": npz["rgb"][-1],
                "depth": npz["depth"][-1],
                "extrinsic": np.asarray(g[f"timestep_{nv}/obs/front_camera_extrinsic"][()], dtype=float),
                "intrinsics": np.asarray(g["setup/front_camera_intrinsic"][()], dtype=float),
                "eef": npz["eef"][-1],
                "joints": npz["joints"][-1],
                "finger": float(npz["gripper"][-1, 0]),
            }
            goal_raw = g["setup/task_goal"][()][0]
            goal = goal_raw.decode() if isinstance(goal_raw, bytes) else str(goal_raw)
            ana = vv.analyze_vpb_video(npz, reset_pkt, goal)
            expert_xy = np.asarray(g[f"timestep_{n - 1}/obs/eef_state"][()][:2], dtype=float)
            err = float(np.linalg.norm(ana.target_xy - expert_xy))
            assert ana.evidence_cube.ok, f"{epk} cube evidence failed: {ana.evidence_cube.reasons}"
            assert ana.evidence_target.ok, f"{epk} target evidence failed: {ana.evidence_target.reasons}"
            assert err < 0.025, f"{epk} target mismatch: err={err:.4f}m"
            print(f"ok test_offline_plus_demos {epk}: err={err:.4f}m swaps={len(ana.swaps)} wall={ana.wall_s}s")


if __name__ == "__main__":
    test_registry()
    test_parse_instruction()
    test_solve_swap_window_synthetic()
    test_fresh_bumps_not_shared()
    test_offline_plus_demos()
