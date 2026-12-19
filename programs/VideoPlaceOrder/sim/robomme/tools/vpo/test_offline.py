#!/usr/bin/env python3
"""Offline verification suite for `VideoPlaceOrder` (Tier 1, 0 simulator rollouts)."""
from __future__ import annotations

import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]  # sim/robomme
sys.path.insert(0, str(ROOT))

from field import chunk_decision, correction_path  # noqa: E402
from tasks import registry  # noqa: E402
from tasks.safe_field import SafeField  # noqa: E402
from tasks.vpo_plus import (  # noqa: E402
    VpoField,
    build_plus,
    compile_video_memory,
    parse_instruction,
)

H5_PATH = Path("$ROBOMME_STD_DIR/tasks/t1_vpo/demos/record_dataset_VideoPlaceOrder.h5")


@dataclass
class _MockObs:
    step: int
    p: np.ndarray
    rpy: np.ndarray
    q: np.ndarray
    finger: float
    cmd_gripper: float
    rgb: np.ndarray = None
    wrist: np.ndarray = None
    depth: np.ndarray = None
    extrinsic: np.ndarray = None


@dataclass
class _MockCtx:
    dump: Path
    instruction: str
    reset: dict
    video_len: int
    step_limit: int = 1300
    log: object = None


def _expert_grasp_and_place(tcp_exec: np.ndarray, fingers_exec: np.ndarray):
    cl = fingers_exec[:, 0] < 0.025
    grasp_xy, place_xy = None, None
    i = 0
    while i < len(cl):
        if cl[i]:
            j = i
            while j < len(cl) and cl[j]:
                j += 1
            if float(np.median(fingers_exec[i:j, 0])) > 0.008:
                grasp_xy = tcp_exec[i, :2].copy()
                place_xy = tcp_exec[min(j, len(tcp_exec) - 1), :2].copy()
            i = j
        else:
            i += 1
    return grasp_xy, place_xy


def test_registry_registration():
    spec = registry.get("VideoPlaceOrder")
    assert spec.name == "VideoPlaceOrder"
    assert spec.robot == "gripper"
    assert spec.opts.get("max_model_calls") == 0
    fn = registry.resolve(spec.build_plus)
    assert fn is build_plus


def test_instruction_parsing():
    assert parse_instruction("watch the video carefully, then place the blue cube on the first target it was previously placed on") == ("blue", 1)
    assert parse_instruction("watch the video carefully, then place the red cube on the second target it was previously placed on") == ("red", 2)
    assert parse_instruction("watch the video carefully, then place the green cube on the third target it was previously placed on") == ("green", 3)
    assert parse_instruction("place the blue cube on the fourth target") == ("blue", 4)
    assert parse_instruction("place the red cube on the last target") == ("red", -1)
    with pytest.raises(ValueError):
        parse_instruction("do something unrelated")


def test_all_25_demos_offline():
    assert H5_PATH.exists(), f"missing H5 file: {H5_PATH}"
    cube_errs = []
    target_errs = []
    hard_swaps = 0

    with h5py.File(H5_PATH, "r") as f:
        ep_names = sorted(f.keys(), key=lambda s: int(s.split("_")[1]))
        assert len(ep_names) == 25

        for idx, name in enumerate(ep_names):
            g = f[name]
            goal = str(g.attrs["goal"])
            diff = str(g.attrs["difficulty"])
            is_demo = np.asarray(g["is_demo"][()], dtype=bool)
            n_demo = int(is_demo.sum())

            rgb = np.asarray(g["front_rgb"][: n_demo + 1])
            depth = np.asarray(g["front_depth"][: n_demo + 1])
            tcp = np.asarray(g["tcp"][: n_demo + 1], dtype=float)
            fingers = np.asarray(g["fingers"][: n_demo + 1], dtype=float)
            joints = np.asarray(g["joints"][: n_demo + 1], dtype=float)
            ext = np.asarray(g["front_extrinsic"][n_demo], dtype=float)
            K = np.asarray(g["front_K"][()], dtype=float)

            # Test compile_video_memory directly
            mem = compile_video_memory(
                rgb_seq=rgb, depth_seq=depth, eef_seq=tcp, gripper_seq=fingers,
                joints_seq=joints, extrinsic=ext, K=K, instruction=goal, n_video=n_demo,
            )

            ex_grasp, ex_place = _expert_grasp_and_place(
                np.asarray(g["tcp"][n_demo:], dtype=float),
                np.asarray(g["fingers"][n_demo:], dtype=float),
            )
            assert ex_grasp is not None and ex_place is not None

            c_err_mm = float(np.linalg.norm(mem["cube_xy"] - ex_grasp) * 1000.0)
            t_err_mm = float(np.linalg.norm(mem["target_xy"] - ex_place) * 1000.0)
            cube_errs.append(c_err_mm)
            target_errs.append(t_err_mm)

            assert c_err_mm < 15.0, f"{name}: cube_err={c_err_mm:.1f}mm >= 15mm"
            assert t_err_mm < 15.0, f"{name}: target_err={t_err_mm:.1f}mm >= 15mm"

            if diff == "hard":
                assert len(mem["moving_pads"]) == 2, f"{name} [hard]: expected 2 moving pads"
                hard_swaps += 1
            else:
                assert len(mem["moving_pads"]) == 0, f"{name} [{diff}]: expected 0 moving pads"

            # Exercise build_plus + stage/workspace/bump construction on first 3 episodes (incl. NaN eef FK fallback)
            if idx < 3:
                with tempfile.TemporaryDirectory() as td:
                    tdp = Path(td)
                    eef_dump = np.full_like(tcp, np.nan) if idx == 2 else tcp
                    np.savez_compressed(
                        tdp / "demo.npz",
                        rgb=rgb, depth=depth, eef=eef_dump, gripper=fingers, joints=joints,
                    )
                    ctx = _MockCtx(
                        dump=tdp,
                        instruction=goal,
                        reset={"extrinsic": ext, "intrinsics": K},
                        video_len=n_demo,
                    )
                    fld = build_plus(ctx)
                    sf = SafeField(fld, goal)
                    st = sf.stage()
                    assert st.name == "approach_cube"
                    # Check chunk_decision and correction_path run cleanly on stage
                    start_p = tcp[n_demo, :3]
                    path, cinfo = correction_path(st, start_p, 16)
                    assert path.shape == (16, 3)
                    dec = chunk_decision(st, start_p, path)
                    assert "accept" in dec
                    led = sf.ledger()
                    assert led["model_calls"] == 0
                    assert led["policy_fallback"] is None

    assert hard_swaps == 8
    print(f"\n[25/25 PASS] cube_err max={max(cube_errs):.1f}mm med={np.median(cube_errs):.1f}mm | "
          f"target_err max={max(target_errs):.1f}mm med={np.median(target_errs):.1f}mm | hard_swaps={hard_swaps}/8")


def _make_dummy_field():
    ctx = _MockCtx(
        dump=Path("."),
        instruction="watch the video carefully, then place the blue cube on the first target it was previously placed on",
        reset={"extrinsic": np.eye(3, 4), "intrinsics": None},
        video_len=100,
    )
    mem = {
        "color": "blue",
        "ordinal": 1,
        "cube_xy": np.array([-0.10, 0.00]),
        "target_xy": np.array([0.10, 0.12]),
        "chosen_pad": 0,
        "moving_pads": [],
        "placements": [(100, 0), (200, 1)],
        "obstacles": [{"name": "grey_button", "xy": np.array([0.08, -0.05]), "half": np.array([0.055, 0.055, 0.05])}],
    }
    return VpoField(ctx, mem)


def test_stage_machine_happy_path():
    fld = _make_dummy_field()
    q0 = np.zeros(7)
    rpy0 = np.zeros(3)

    assert fld.stage().name == "approach_cube"
    # Move to approach goal
    ev = fld.update(_MockObs(1, np.array([-0.10, 0.00, 0.14]), rpy0, q0, 0.04, 1.0))
    assert fld.stage().name == "grasp_cube"
    assert fld.stage_changed()

    # Policy grasps cube (4 ticks with finger ~0.018 and cmd < 0)
    for t in range(4):
        fld.update(_MockObs(2 + t, np.array([-0.10, 0.00, 0.019]), rpy0, q0, 0.0183, -1.0))
    assert fld.stage().name == "lift_cube"
    assert fld.gripper(_MockObs(6, np.array([-0.10, 0.00, 0.05]), rpy0, q0, 0.0183, 1.0), 1.0) == -1.0
    plan = fld.forced_plan(_MockObs(6, np.array([-0.10, 0.00, 0.02]), rpy0, q0, 0.0183, -1.0))
    assert plan is not None and plan["name"] == "lift_cube_channel"

    # Reaches lift height
    fld.update(_MockObs(20, np.array([-0.10, 0.00, 0.155]), rpy0, q0, 0.0183, -1.0))
    assert fld.stage().name == "transit_to_target"
    plan = fld.forced_plan(_MockObs(21, np.array([-0.10, 0.00, 0.155]), rpy0, q0, 0.0183, -1.0))
    assert plan is not None and plan["name"] == "transit_to_target_channel"

    # Reaches above target
    fld.update(_MockObs(40, np.array([0.10, 0.12, 0.16]), rpy0, q0, 0.0183, -1.0))
    assert fld.stage().name == "place_on_target"
    plan = fld.forced_plan(_MockObs(41, np.array([0.10, 0.12, 0.16]), rpy0, q0, 0.0183, -1.0))
    assert plan is not None and plan["name"] == "place_and_release"

    # Releases cube and retreats
    fld.update(_MockObs(60, np.array([0.10, 0.12, 0.020]), rpy0, q0, 0.039, 1.0))
    fld.update(_MockObs(80, np.array([0.10, 0.12, 0.155]), rpy0, q0, 0.040, 1.0))
    assert fld.stage().name == "done"
    assert fld.ledger()["model_calls"] == 0


def test_stage_machine_retries_and_slip():
    fld = _make_dummy_field()
    q0 = np.zeros(7)
    rpy0 = np.zeros(3)

    # Enter grasp_cube
    fld.update(_MockObs(1, np.array([-0.10, 0.00, 0.14]), rpy0, q0, 0.04, 1.0))
    assert fld.stage().name == "grasp_cube"

    # Simulate empty close (6 ticks with finger=0.000)
    for t in range(6):
        fld.update(_MockObs(2 + t, np.array([-0.10, 0.00, 0.02]), rpy0, q0, 0.000, -1.0))
    assert fld.retries.count("grasp") == 1
    p_retry = fld.forced_plan(_MockObs(8, np.array([-0.10, 0.00, 0.02]), rpy0, q0, 0.000, -1.0))
    assert p_retry is not None and p_retry["name"] == "retry_open_and_lift"

    # Simulate hover timeout (90 steps) -> triggers field contact grasp on 2nd failure
    for t in range(90):
        fld.update(_MockObs(10 + t, np.array([-0.10, 0.00, 0.14]), rpy0, q0, 0.04, 1.0))
    assert fld.retries.count("grasp") == 2
    p_contact = fld.forced_plan(_MockObs(100, np.array([-0.10, 0.00, 0.14]), rpy0, q0, 0.04, 1.0))
    assert p_contact is not None and "contact" in p_contact["name"]

    # Grasp succeeds, then slips during lift -> returns to approach_cube
    for t in range(4):
        fld.update(_MockObs(101 + t, np.array([-0.10, 0.00, 0.02]), rpy0, q0, 0.018, -1.0))
    assert fld.stage().name == "lift_cube"
    for t in range(4):
        fld.update(_MockObs(105 + t, np.array([-0.10, 0.00, 0.08]), rpy0, q0, 0.001, -1.0))
    assert fld.stage().name == "approach_cube"
    assert fld.retries.count("lift") == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-s"]))
