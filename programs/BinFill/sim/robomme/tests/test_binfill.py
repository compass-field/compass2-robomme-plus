#!/usr/bin/env python3
"""Unit & offline-demo tests for BinFill Compass2 fine skill."""
import sys
from pathlib import Path
from types import SimpleNamespace
import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tasks import plus_geo as pg
from tasks import registry
from tasks.binfill_plus import (
    CubeTracker,
    classify_held_wrist,
    classify_hsv,
    detect_fixtures,
    parse_instruction,
)

H5 = Path("<PLUS_DEMOS_DIR>/h5/record_dataset_BinFill.h5")


def test_registry():
    assert "BinFill" in registry.TASKS
    print("ok test_registry")


def test_parse_instruction():
    assert parse_instruction("put three red cubes and three blue cubes into the bin, then press the button to stop") == {"red": 3, "blue": 3}
    assert parse_instruction("put one red cube, one green cube and two blue cubes into the bin, then press the button to stop") == {"red": 1, "green": 1, "blue": 2}
    assert parse_instruction("put 2 yellow blocks and a purple cube into the bin") == {"yellow": 2, "purple": 1}
    assert parse_instruction("put two magenta cubes and one gray cube into the bin") == {"purple": 2, "grey": 1}
    print("ok test_parse_instruction")


def test_demos_fixtures_tracking_and_wrist():
    if not H5.exists():
        print("skip test_demos (H5 missing)")
        return
    with h5py.File(H5, "r") as f:
        for ep_name in sorted(f.keys()):
            g = f[ep_name]
            n = len([k for k in g.keys() if k.startswith("timestep_")])
            goal = g["setup/task_goal"][()]
            if hasattr(goal, "__len__"):
                goal = goal[0]
            if isinstance(goal, bytes):
                goal = goal.decode("utf-8", "replace")
            req = parse_instruction(goal)
            assert len(req) >= 1, f"failed parse {goal}"

            fr0 = pg.frame_from_h5(g["timestep_0"], "front", 0)
            fx = detect_fixtures(fr0, sheet=None)
            print(f"  {ep_name}: req={req} belt={fx['belt'] is not None} "
                  f"bin={np.round(fx['bin_xy'],3).tolist()}(sc={fx['bin_score']:.2f}) "
                  f"btn={np.round(fx['button_xy'],3).tolist()}(sc={fx['btn_score']:.2f}) "
                  f"uncertain={fx['uncertain']} reasons={fx['reasons']}")
            assert not fx["uncertain"], f"{ep_name} fixtures uncertain: {fx['reasons']}"
            if ep_name == "episode_0":
                assert fx["belt"] is None
                assert np.linalg.norm(fx["bin_xy"] - np.array([0.030, -0.146])) < 0.03
                assert np.linalg.norm(fx["button_xy"] - np.array([-0.217, -0.077])) < 0.03
            elif ep_name == "episode_1":
                assert fx["belt"] is not None
                assert np.linalg.norm(fx["bin_xy"] - np.array([-0.361, 0.336])) < 0.03
                assert np.linalg.norm(fx["button_xy"] - np.array([-0.256, -0.091])) < 0.03
            elif ep_name == "episode_2":
                assert fx["belt"] is not None
                assert np.linalg.norm(fx["bin_xy"] - np.array([-0.257, -0.017])) < 0.03
                assert np.linalg.norm(fx["button_xy"] - np.array([-0.388, 0.317])) < 0.03

            # Test CubeTracker across first 240 steps (every 5 steps)
            tr = CubeTracker(fx["belt"], fx["bin_xy"], fx["button_xy"])
            for t in range(0, min(n, 240), 5):
                o_h5 = g[f"timestep_{t}/obs"]
                obs = SimpleNamespace(
                    step=t,
                    rgb=np.asarray(o_h5["front_rgb"][()]),
                    depth=np.asarray(o_h5["front_depth"][()]),
                    extrinsic=np.asarray(o_h5["front_camera_extrinsic"][()], dtype=float),
                    q=np.asarray(o_h5["joint_state"][()], dtype=float),
                    p=np.asarray(o_h5["eef_state"][()], dtype=float)[:3],
                    finger=float(np.asarray(o_h5["gripper_state"][()]).ravel()[0]),
                )
                tr.update(obs, t)
            print(f"    tracker@240: is_moving={tr.is_moving} v_belt={np.round(tr.v_belt, 5).tolist()} active={len(tr.active_tracks(240))}")
            if ep_name == "episode_0":
                assert not tr.is_moving
            else:
                assert tr.is_moving and tr.v_belt[1] > 0.0020

            # Test wrist held-cube verification on every put-in-bin subgoal
            bounds = []
            prev_sg = None
            for t in range(n):
                sg = g[f"timestep_{t}/info/simple_subgoal"][()]
                if isinstance(sg, bytes): sg = sg.decode("utf-8", "replace")
                if sg != prev_sg:
                    bounds.append((t, sg))
                    prev_sg = sg
            for bi, (t0, sg) in enumerate(bounds):
                if "put" in sg and bi > 0:
                    prev_pick = bounds[bi - 1][1]
                    exp_col = next(c for c in ("red", "green", "blue") if c in prev_pick)
                    t_chk = min(t0 + 15, (bounds[bi + 1][0] if bi + 1 < len(bounds) else n) - 1)
                    o_h5 = g[f"timestep_{t_chk}/obs"]
                    obs = SimpleNamespace(
                        wrist=np.asarray(o_h5["wrist_rgb"][()]),
                        wrist_depth=np.asarray(o_h5["wrist_depth"][()]),
                    )
                    col, conf, npx = classify_held_wrist(obs)
                    assert col == exp_col and conf > 0.3, f"{ep_name} t={t_chk}: got {col}({conf:.2f}) expected {exp_col}"
    print("ok test_demos_fixtures_tracking_and_wrist")


if __name__ == "__main__":
    test_registry()
    test_parse_instruction()
    test_demos_fixtures_tracking_and_wrist()
