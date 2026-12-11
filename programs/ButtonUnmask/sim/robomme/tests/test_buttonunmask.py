#!/usr/bin/env python3
"""Unit tests + offline demo-replay verification for ButtonUnmask."""
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tasks import registry
from tasks import buttonunmask_plus as bu
from tasks import registry


def test_registry():
    assert "ButtonUnmask" in registry.TASKS
    spec = registry.get("ButtonUnmask")
    assert spec.build_plus == "tasks.buttonunmask_plus:build_plus"
    print("ok test_registry")


def test_parse_instruction():
    cases = [
        (
            "first press the button, then pick up the container hiding the red cube",
            [("red", "one", 1)], False,
        ),
        (
            "first press the button, then pick up the container hiding the blue cube, finally pick up another container hiding the green cube",
            [("blue", "one", 1), ("green", "one", 1)], False,
        ),
        (
            "First press the button, then pick up the container hiding the blue cube, followed by the one hiding the green cube, and finally the one hiding the red cube.",
            [("blue", "one", 1), ("green", "one", 1), ("red", "one", 1)], False,
        ),
        (
            "First press the button, then pick up the container hiding the red cube, followed by the one hiding the blue cube, and finally all containers hiding green cubes.",
            [("red", "one", 1), ("blue", "one", 1), ("green", "all", 0)], False,
        ),
        (
            "First press the button, then pick up both containers hiding orange cubes, finally pick up the purple one.",
            [("orange", "count", 2), ("purple", "one", 1)], False,
        ),
        (
            "First press the button, then pick up all containers except the red one.",
            [("red", "all", 0)], True,
        ),
    ]
    for text, exp, exp_unc in cases:
        p = bu.parse_instruction(text)
        got = [(r["color"], r["mode"], r["count"]) for r in p["requests"]]
        assert got == exp, f"{text!r} -> {got} != {exp}"
        assert p["uncertain"] == exp_unc, f"{text!r} uncertain={p['uncertain']} != {exp_unc}"
    print("ok test_parse_instruction")


def test_classify_colour():
    samples = [
        ([231, 7, 7], "red"),
        ([231, 160, 5], "orange"),
        ([231, 231, 8], "yellow"),
        ([6, 231, 6], "green"),
        ([5, 5, 231], "blue"),
        ([176, 81, 214], "purple"),
        ([222, 222, 222], "white"),
        ([53, 53, 53], "black"),
    ]
    for rgb, exp in samples:
        name, margin, _ = bu.classify_colour(rgb)
        assert name == exp, f"{rgb} -> {name} != {exp}"
        assert margin > 0.4, f"{rgb} margin too low: {margin}"
    print("ok test_classify_colour")


def test_offline_demo_memory():
    """Replay the 3 released Plus H5 demos through SceneMemory (no simulator, no ground truth)."""
    import h5py
    h5_path = Path("<PLUS_DEMOS_DIR>/h5/record_dataset_ButtonUnmask.h5")
    if not h5_path.exists():
        print("skip test_offline_demo_memory (no demos)")
        return
    f = h5py.File(h5_path, "r")
    for ep_name in sorted(f.keys()):
        g = f[ep_name]
        goal = g["setup/task_goal"][()][0]
        if isinstance(goal, bytes):
            goal = goal.decode()
        parsed = bu.parse_instruction(goal)
        assert not parsed["uncertain"], f"{ep_name}: unexpected uncertain parse"
        n = len([k for k in g.keys() if k.startswith("timestep_")])
        mem = bu.SceneMemory()
        for t in range(0, min(n, 155), 2):
            ob = g[f"timestep_{t}/obs"]
            eef = np.asarray(ob["eef_state"][()], dtype=float)
            o = SimpleNamespace(
                step=t,
                p=eef[:3],
                rpy=eef[3:6],
                q=np.asarray(ob["joint_state"][()], dtype=float),
                finger=float(np.asarray(ob["gripper_state"][()]).ravel()[0]),
                cmd_gripper=1.0,
                rgb=np.asarray(ob["front_rgb"][()]),
                wrist=np.asarray(ob["wrist_rgb"][()]),
                depth=np.asarray(ob["front_depth"][()]),
                extrinsic=np.asarray(ob["front_camera_extrinsic"][()], dtype=float),
                wrist_depth=np.asarray(ob["wrist_depth"][()]),
                wrist_extrinsic=np.asarray(ob["wrist_camera_extrinsic"][()], dtype=float),
                wrist_K=None,
            )
            mem.update(o, step=t, allow_button_fit=(t <= 10))
        assert mem.button_xy is not None, f"{ep_name}: button not found"
        found_by_col = {}
        for b in mem.containers:
            c = mem.cube_of(b)
            if c is not None:
                cn, m, _, _ = c.colour_summary()
                found_by_col.setdefault(cn, []).append((b.bid, b.xy.round(3).tolist(), round(m, 2)))
        print(f"  {ep_name}: btn={mem.button_xy.round(3).tolist()} occ={mem.has_occluder} "
              f"bins={len(mem.containers)} cubes={len(mem.cubes)} found={found_by_col}")
        for r in parsed["requests"]:
            col = r["color"]
            assert col in found_by_col, f"{ep_name}: missing requested colour {col}!"
            if r["mode"] == "all":
                assert len(found_by_col[col]) >= 3, f"{ep_name}: expected >=3 {col} cubes, got {found_by_col[col]}"
    print("ok test_offline_demo_memory")


if __name__ == "__main__":
    test_registry()
    test_parse_instruction()
    test_classify_colour()
    test_offline_demo_memory()
