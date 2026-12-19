#!/usr/bin/env python3
"""Offline verification & unit test suite for BinFill (Tier 1, 0 simulator rollouts)."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

ROB_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROB_DIR))

from field import chunk_decision  # noqa: E402
from tasks import registry  # noqa: E402
from tasks.bf_plus import (  # noqa: E402
    BinFillField,
    build_plus,
    detect_cubes,
    locate_fixtures,
    parse_goal,
    select_next_cube,
)
from tasks.plus_geo import Frame  # noqa: E402

H5_PATH = Path("$ROBOMME_STD_DIR/tasks/t1_bf/demos/record_dataset_BinFill.h5")


def _dummy_ctx(instruction: str, reset: dict):
    return SimpleNamespace(
        instruction=instruction,
        reset=reset,
        log=lambda _msg: None,
        trace=lambda _d: None,
        calls=[],
        opts={"max_model_calls": 0},
    )


def _step_obs(step: int, p, finger: float, cmd_gripper: float, rgb=None, depth=None, extrinsic=None, q=None,
              wrist=None, wrist_depth=None, wrist_extrinsic=None, wrist_K=None):
    return SimpleNamespace(
        step=step,
        p=np.asarray(p, dtype=float),
        rpy=np.zeros(3, dtype=float),
        q=np.zeros(7, dtype=float) if q is None else np.asarray(q, dtype=float),
        finger=float(finger),
        cmd_gripper=float(cmd_gripper),
        rgb=rgb,
        depth=depth,
        extrinsic=extrinsic,
        wrist=wrist,
        wrist_depth=wrist_depth,
        wrist_extrinsic=wrist_extrinsic,
        wrist_K=wrist_K,
    )


def test_registry_binfill():
    spec = registry.get("BinFill")
    assert spec.name == "BinFill"
    assert spec.build_plus == "tasks.bf_plus:build_plus"
    assert spec.robot == "gripper"
    assert spec.skill is None
    assert spec.opts.get("max_model_calls") == 0
    fn = registry.resolve(spec.build_plus)
    assert fn is build_plus


def test_parse_goal_variants():
    assert parse_goal("put one red cube into the bin, then press the button to stop") == {"red": 1}
    assert parse_goal("put two red cubes and two green cubes into the bin, then press the button to stop") == {
        "red": 2, "green": 2
    }
    assert parse_goal("put 3 blue cubes and 1 yellow cube into the bin") == {"blue": 3, "yellow": 1}
    assert parse_goal("put a gray cube into the bin") == {"grey": 1}
    assert parse_goal("invalid instruction") == {}


def test_state_machine_full_lifecycle():
    """Exercise approach -> grasp -> empty_close -> recover -> retry -> grasp -> slip -> drop -> wait_spawn -> press."""
    bin_xy = np.array([0.08, 0.15])
    btn_xy = np.array([-0.22, -0.15])
    init_cubes = [
        {"xy": np.array([0.02, -0.04]), "xy_raw": np.array([0.025, -0.04]), "color": "red", "top": 0.04,
         "area": 0.0019, "edge": False, "obj": None},
        {"xy": np.array([-0.10, -0.08]), "xy_raw": np.array([-0.095, -0.08]), "color": "blue", "top": 0.04,
         "area": 0.0019, "edge": False, "obj": None},
    ]
    ctx = _dummy_ctx("put one red cube and one green cube into the bin, then press the button to stop", {})
    field = BinFillField(ctx, {"red": 1, "green": 1}, bin_xy, btn_xy, init_cubes)

    assert field.state == "approach"
    assert field.target_color == "red"
    assert field.stage_changed() is True

    # Forced plan for approach
    o0 = _step_obs(0, [-0.06, 0.0, 0.50], 0.04, 1.0)
    fp = field.forced_plan(o0)
    assert fp is not None and len(fp["points"]) > 0
    assert all(g == 1.0 for g in fp["grippers"])

    # Arrive at approach pose -> transition to grasp
    o1 = _step_obs(20, [0.02, -0.04, 0.135], 0.04, 1.0)
    ev = field.update(o1)
    assert field.state == "grasp"
    assert field.stage_changed() is True
    assert field.forced_plan(o1) is None  # pi0.5 controls contact grasping!

    # Chunk test inside workspace passes
    st = field.stage()
    dec = chunk_decision(st, np.array([0.02, -0.04, 0.13]), np.array([[0.02, -0.04, 0.08], [0.02, -0.04, 0.02]]))
    assert dec["accept"] is True and dec["inside_workspace"] is True

    # Simulate empty close (6 steps with finger=0.001, cmd=-1.0) -> recover
    for k in range(6):
        field.update(_step_obs(25 + k, [0.02, -0.04, 0.02], 0.001, -1.0))
    assert field.state == "recover"
    fp_rec = field.forced_plan(_step_obs(31, [0.02, -0.04, 0.02], 0.001, 1.0))
    assert fp_rec is not None and fp_rec["grippers"][-1] == 1.0

    # Simulate grasp success -> lift_drop -> release -> wait_spawn (since no green cube yet)
    field._set_state("grasp")
    for k in range(4):
        field.update(_step_obs(40 + k, [0.02, -0.04, 0.02], 0.0183, -1.0))
    assert field.state == "lift_drop"
    assert field.gripper(_step_obs(45, [0.02, -0.04, 0.10], 0.0183, 1.0), 1.0) == -1.0

    fp_lift = field.forced_plan(_step_obs(45, [0.02, -0.04, 0.02], 0.0183, -1.0))
    assert fp_lift is not None and all(g == -1.0 for g in fp_lift["grippers"])

    # Arrive over bin -> release
    field.update(_step_obs(60, [bin_xy[0], bin_xy[1], 0.20], 0.0183, -1.0))
    assert field.substate == "release"
    assert field.gripper(_step_obs(61, [bin_xy[0], bin_xy[1], 0.20], 0.0183, -1.0), -1.0) == 1.0
    fp_rel = field.forced_plan(_step_obs(61, [bin_xy[0], bin_xy[1], 0.20], 0.0183, 1.0))
    assert fp_rel is not None and all(g == 1.0 for g in fp_rel["grippers"])

    # Open fingers -> placed["red"] == 1 -> wait_spawn (no depth in dummy obs so 0 cubes detected)
    for k in range(4):
        field.update(_step_obs(65 + k, [bin_xy[0], bin_xy[1], 0.20], 0.039, 1.0))
    assert field.placed["red"] == 1
    assert field.state == "wait_spawn"

    # Place green cube -> press_button
    field.placed["green"] = 1
    ev_btn = field._choose_next_or_wait([])
    assert "press_button" in ev_btn
    assert field.state == "press_button"
    fp_btn = field.forced_plan(_step_obs(100, [bin_xy[0], bin_xy[1], 0.20], 0.04, 1.0))
    assert fp_btn is not None and "contact" in fp_btn["name"]
    assert float(fp_btn["points"][:, 2].min()) <= 0.023
    assert float(fp_btn["points"][-1, 2]) >= 0.15

    # Ledger sanity
    led = field.ledger()
    assert led["placed"] == {"red": 1, "green": 1}
    assert led["state"] == "press_button"


def test_all_25_h5_demos_offline():
    """Verify instruction parsing, fixture/cube localization (<1.5 cm), color accuracy, and field build on all 25 demos."""
    assert H5_PATH.exists(), f"Missing H5 file: {H5_PATH}"

    btn_errs = []
    bin_errs = []
    cube_errs = []
    total_grasps = 0
    matched_grasps = 0
    color_matched_grasps = 0
    episodes_ok = 0

    with h5py.File(H5_PATH, "r") as f:
        ep_names = sorted(f.keys(), key=lambda s: int(s.split("_")[1]))
        assert len(ep_names) == 25

        for name in ep_names:
            ep = f[name]
            goal = ep.attrs["goal"]
            req = parse_goal(goal)
            assert req and sum(req.values()) >= 1, f"{name}: failed to parse {goal!r}"

            tcp = np.asarray(ep["tcp"][()], dtype=float)
            fingers = np.asarray(ep["fingers"][()], dtype=float)[:, 0]
            gcmd = np.asarray(ep["joint_action"][()], dtype=float)[:, 7]

            reset_pkt = {
                "rgb": np.asarray(ep["front_rgb"][0]),
                "depth": np.asarray(ep["front_depth"][0]),
                "extrinsic": np.asarray(ep["front_extrinsic"][0], dtype=float),
                "intrinsics": np.asarray(ep["front_K"][()], dtype=float),
                "joints": np.asarray(ep["joints"][0], dtype=float),
                "eef": tcp[0],
                "finger": float(fingers[0]),
            }
            ctx = _dummy_ctx(goal, reset_pkt)
            field = build_plus(ctx)
            assert len(ctx.calls) == 0
            assert field.required == req

            # Verify stage, workspace, bumps, and forced_plan build cleanly on reset frame
            st = field.stage()
            assert st is not None
            o0 = _step_obs(0, tcp[0, :3], float(fingers[0]), 1.0,
                           rgb=reset_pkt["rgb"], depth=reset_pkt["depth"],
                           extrinsic=reset_pkt["extrinsic"], q=reset_pkt["joints"])
            fp0 = field.forced_plan(o0)
            assert fp0 is not None and len(fp0["points"]) > 0

            # Verify button localization vs expert button press
            t_tail = max(0, len(tcp) - 100)
            tp = t_tail + int(np.argmin(tcp[t_tail:, 2]))
            btn_err = float(np.linalg.norm(tcp[tp, :2] - field.btn_xy))
            btn_errs.append(btn_err)

            # Verify bin localization vs expert drops
            opens = np.where((gcmd[:-1] < 0) & (gcmd[1:] > 0))[0] + 1
            for o_idx in opens:
                d_bin = float(np.linalg.norm(tcp[o_idx, :2] - field.bin_xy))
                if d_bin < 0.06:
                    bin_errs.append(d_bin)

            # Verify cube localization & color vs every expert grasp
            closes = np.where((gcmd[:-1] > 0) & (gcmd[1:] < 0))[0] + 1
            ep_grasps = 0
            for c_idx in closes:
                c_end = min(len(tcp) - 1, c_idx + 15)
                f_after = float(np.median(fingers[c_idx + 5:c_end + 1])) if c_idx + 5 < len(fingers) else float(fingers[c_idx])
                if f_after > 0.012:
                    total_grasps += 1
                    ep_grasps += 1
                    t_pre = max(0, c_idx - 40)
                    fr_pre = Frame(
                        rgb=np.asarray(ep["front_rgb"][t_pre]),
                        depth=np.asarray(ep["front_depth"][t_pre]),
                        extrinsic=np.asarray(ep["front_extrinsic"][t_pre], dtype=float),
                        K=np.asarray(ep["front_K"][()], dtype=float),
                        q=np.asarray(ep["joints"][t_pre], dtype=float),
                        eef=tcp[t_pre],
                        finger=float(fingers[t_pre]),
                        cam="front",
                        step=int(t_pre),
                    )
                    cubes = detect_cubes(fr_pre, field.bin_xy, field.btn_xy)
                    assert len(cubes) >= 1, f"{name} t={c_idx}: no cubes detected"
                    best = min(cubes, key=lambda c: float(np.linalg.norm(tcp[c_idx, :2] - c["xy"])))
                    err = float(np.linalg.norm(tcp[c_idx, :2] - best["xy"]))
                    cube_errs.append(err)
                    if err < 0.015:
                        matched_grasps += 1
                    if best["color"] in req:
                        color_matched_grasps += 1

            assert ep_grasps == sum(req.values()), f"{name}: ep_grasps={ep_grasps} != req={sum(req.values())}"
            episodes_ok += 1

    btn_cm = np.array(btn_errs) * 100.0
    bin_cm = np.array(bin_errs) * 100.0
    cube_cm = np.array(cube_errs) * 100.0
    print(
        f"\n[BinFill 25-Demo Offline Verification]\n"
        f"  Episodes compiled & verified : {episodes_ok}/25\n"
        f"  Expert grasps matched (<1.5cm): {matched_grasps}/{total_grasps}\n"
        f"  Grasp color in goal           : {color_matched_grasps}/{total_grasps}\n"
        f"  Cube XY err  (cm): med={np.median(cube_cm):.2f}, p95={np.percentile(cube_cm, 95):.2f}, max={cube_cm.max():.2f}\n"
        f"  Btn  XY err  (cm): med={np.median(btn_cm):.2f}, p95={np.percentile(btn_cm, 95):.2f}, max={btn_cm.max():.2f}\n"
        f"  Bin  XY err  (cm): med={np.median(bin_cm):.2f}, p95={np.percentile(bin_cm, 95):.2f}, max={bin_cm.max():.2f}"
    )

    assert episodes_ok == 25
    assert matched_grasps == total_grasps
    assert color_matched_grasps == total_grasps
    assert float(np.median(cube_cm)) < 1.5
    assert float(np.median(btn_cm)) < 1.5
    assert float(np.median(bin_cm)) < 1.5
    assert float(cube_cm.max()) < 1.5
    assert float(btn_cm.max()) < 1.5


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-s"]))
