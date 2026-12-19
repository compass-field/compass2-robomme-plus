#!/usr/bin/env python3
"""Offline verification and unit test suite for SwingXtimes (Tier 1, 0 simulator rollouts)."""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pytest

ROB_DIR = Path(__file__).resolve().parents[2]
if str(ROB_DIR) not in sys.path:
    sys.path.insert(0, str(ROB_DIR))

from field import chunk_decision, correction_path  # noqa: E402
from tasks import registry, sx_plus  # noqa: E402

H5_PATH = Path("$ROBOMME_STD_DIR/tasks/t1_sx/demos/record_dataset_SwingXtimes.h5")


@dataclass
class DummyObs:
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
    wrist_depth: np.ndarray = None
    wrist_extrinsic: np.ndarray = None
    wrist_K: np.ndarray = None


@dataclass
class DummyCtx:
    instruction: str
    reset: dict
    log: object = None
    step_limit: int = 1300


def _make_reset_dict(ep, t: int = 0) -> dict:
    return {
        "rgb": np.asarray(ep["front_rgb"][t]),
        "wrist": np.asarray(ep["wrist_rgb"][t]),
        "depth": np.asarray(ep["front_depth"][t], dtype=np.float64),
        "extrinsic": np.asarray(ep["front_extrinsic"][t], dtype=np.float64),
        "intrinsics": np.asarray(ep["front_K"], dtype=np.float64),
        "wrist_depth": np.asarray(ep["wrist_depth"][t], dtype=np.float64),
        "wrist_extrinsic": np.asarray(ep["wrist_extrinsic"][t], dtype=np.float64),
        "wrist_intrinsics": np.asarray(ep["wrist_K"], dtype=np.float64),
        "joints": np.asarray(ep["joints"][t, :7], dtype=np.float64),
        "eef": np.asarray(ep["tcp"][t], dtype=np.float64),
        "finger": float(ep["fingers"][t, 0]),
    }


def _extract_expert_targets(ep):
    """Extract expert grasp, right-swing, left-swing, and button-press XY from waypoint_action."""
    wp = np.asarray(ep["waypoint_action"])
    wpv = np.asarray(ep["waypoint_action_valid"])
    wps = []
    for t in range(len(wp)):
        if wpv[t]:
            if not wps or np.linalg.norm(wp[t, :3] - wps[-1][:3]) > 0.01:
                wps.append(wp[t])
    # Swing waypoints: z around 0.100
    s_idx = [i for i, w in enumerate(wps) if 0.085 <= w[2] <= 0.115]
    first_swing_i = s_idx[0]
    # Successful grasp waypoint is the last z <= 0.03, grip < 0 waypoint BEFORE the first swing
    g_cands = [w for w in wps[:first_swing_i] if w[2] <= 0.03 and w[6] < 0]
    grasp_xy = g_cands[-1][:2]
    right_xy = wps[s_idx[0]][:2]
    left_xy = wps[s_idx[1]][:2]
    # Button press: last z <= 0.03 waypoint AFTER swings
    b_cands = [w for w in wps[s_idx[-1] :] if w[2] <= 0.03]
    btn_xy = b_cands[-1][:2]
    return grasp_xy, right_xy, left_xy, btn_xy, len(s_idx)


def test_registry_registration():
    spec = registry.get("SwingXtimes")
    assert spec.name == "SwingXtimes"
    assert spec.robot == "gripper"
    assert spec.opts.get("max_model_calls") == 0
    fn = registry.resolve(spec.build_plus)
    assert fn is sx_plus.build_plus


def test_instruction_parser():
    p1 = sx_plus.parse_instruction(
        "pick up the green cube, move it to the top of the right-side target, "
        "then put it down on the left-side target, finally press the button to stop"
    )
    assert p1["target_color"] == "green"
    assert p1["n_cycles"] == 1
    assert p1["first_side"] == "right"
    assert p1["second_side"] == "left"
    assert p1["putdown_side"] == "left"

    p2 = sx_plus.parse_instruction(
        "pick up the red cube, move it to the top of the right-side target, "
        "then move it to the top of the left-side target, repeating this back and forth motion two times, "
        "finally press the button to stop"
    )
    assert p2["target_color"] == "red"
    assert p2["n_cycles"] == 2

    p3 = sx_plus.parse_instruction(
        "pick up the blue cube, move it to the top of the right-side target, "
        "then move it to the top of the left-side target, repeating this back and forth motion three times, "
        "finally press the button to stop"
    )
    assert p3["target_color"] == "blue"
    assert p3["n_cycles"] == 3

    p_rev = sx_plus.parse_instruction(
        "pick up the blue cube, move it to the top of the left-side target, "
        "then move it to the top of the right-side target, repeating this back and forth motion 4 times, "
        "finally press the button to stop"
    )
    assert p_rev["n_cycles"] == 4
    assert p_rev["first_side"] == "left"
    assert p_rev["second_side"] == "right"
    assert p_rev["putdown_side"] == "right"


def test_all_25_demos_compile_and_localize():
    assert H5_PATH.exists(), f"Missing H5 file: {H5_PATH}"
    cube_errs, right_errs, left_errs, btn_errs = [], [], [], []
    with h5py.File(H5_PATH, "r") as f:
        ep_names = sorted(f.keys(), key=lambda s: int(s.split("_")[1]))
        assert len(ep_names) == 25
        for name in ep_names:
            ep = f[name]
            goal = ep.attrs["goal"]
            if isinstance(goal, bytes):
                goal = goal.decode()
            ctx = DummyCtx(instruction=goal, reset=_make_reset_dict(ep, 0))
            field = sx_plus.build_plus(ctx)

            # Verify stage, workspace, bumps, chunk_decision, correction_path
            st = field.stage()
            assert st.name == "approach_cube"
            p0 = np.asarray(ep["tcp"][0, :3], dtype=float)
            path, info = correction_path(st, p0, 16)
            assert path.shape == (16, 3)
            dec = chunk_decision(st, p0, path)
            assert "accept" in dec

            # Compare localization vs expert waypoints
            g_xy, r_xy, l_xy, b_xy, n_swings = _extract_expert_targets(ep)
            assert len(field.swing_plan) == n_swings, f"{name}: swing_plan {len(field.swing_plan)} != {n_swings}"

            ec = float(np.linalg.norm(field.cube_xy - g_xy))
            er = float(np.linalg.norm(field.right_xy - r_xy))
            el = float(np.linalg.norm(field.left_xy - l_xy))
            eb = float(np.linalg.norm(field.button_xy - b_xy))
            cube_errs.append(ec)
            right_errs.append(er)
            left_errs.append(el)
            btn_errs.append(eb)

            assert ec < 0.015, f"{name}: cube err {ec*100:.2f} cm"
            assert er < 0.015, f"{name}: right err {er*100:.2f} cm"
            assert el < 0.015, f"{name}: left err {el*100:.2f} cm"
            assert eb < 0.015, f"{name}: button err {eb*100:.2f} cm"

    print(
        f"\n[25/25 demos] Localization errors (cm): "
        f"cube mean={np.mean(cube_errs)*100:.2f} max={np.max(cube_errs)*100:.2f} | "
        f"right mean={np.mean(right_errs)*100:.2f} max={np.max(right_errs)*100:.2f} | "
        f"left mean={np.mean(left_errs)*100:.2f} max={np.max(left_errs)*100:.2f} | "
        f"btn mean={np.mean(btn_errs)*100:.2f} max={np.max(btn_errs)*100:.2f}"
    )


def test_all_25_demos_stage_machine_replay():
    """Replay every H5 demo's measured TCP/finger trace through SwingXtimesField and verify full completion."""
    with h5py.File(H5_PATH, "r") as f:
        ep_names = sorted(f.keys(), key=lambda s: int(s.split("_")[1]))
        completed = 0
        for name in ep_names:
            ep = f[name]
            goal = ep.attrs["goal"]
            if isinstance(goal, bytes):
                goal = goal.decode()
            ctx = DummyCtx(instruction=goal, reset=_make_reset_dict(ep, 0))
            field = sx_plus.build_plus(ctx)

            tcp = np.asarray(ep["tcp"], dtype=float)
            f0 = np.asarray(ep["fingers"][:, 0], dtype=float)
            ja = np.asarray(ep["joint_action"], dtype=float)
            joints = np.asarray(ep["joints"], dtype=float)

            visited_phases = [field.phase]
            for t in range(len(tcp)):
                o = DummyObs(
                    step=t,
                    p=tcp[t, :3],
                    rpy=tcp[t, 3:6],
                    q=joints[t, :7],
                    finger=float(f0[t]),
                    cmd_gripper=float(np.sign(ja[t, 7]) or 1.0),
                )
                # Ensure forced_plan never raises
                fp = field.forced_plan(o)
                if fp is not None:
                    assert len(fp["points"]) == len(fp["grippers"]) > 0
                field.update(o)
                if field.phase != visited_phases[-1]:
                    visited_phases.append(field.phase)

            assert field.phase == "done", f"{name}: ended at {field.phase}, visited={visited_phases}"
            assert field.swing_idx == 2 * field.n_cycles
            completed += 1
        assert completed == 25


def test_wrist_refinement_on_h5_frame():
    with h5py.File(H5_PATH, "r") as f:
        ep = f["episode_12"]
        goal = ep.attrs["goal"]
        if isinstance(goal, bytes):
            goal = goal.decode()
        ctx = DummyCtx(instruction=goal, reset=_make_reset_dict(ep, 0))
        field = sx_plus.build_plus(ctx)
        # Perturb cube_xy by 1 cm and verify wrist camera refines it back
        true_xy = field.cube_xy.copy()
        field.cube_xy = true_xy + np.array([0.01, -0.01])
        r45 = _make_reset_dict(ep, 45)
        o45 = DummyObs(
            step=45,
            p=r45["eef"][:3],
            rpy=r45["eef"][3:6],
            q=r45["joints"],
            finger=r45["finger"],
            cmd_gripper=1.0,
            rgb=r45["rgb"],
            wrist=r45["wrist"],
            depth=r45["depth"],
            extrinsic=r45["extrinsic"],
            wrist_depth=r45["wrist_depth"],
            wrist_extrinsic=r45["wrist_extrinsic"],
            wrist_K=r45["wrist_intrinsics"],
        )
        ev = field.before_query(o45)
        assert field.wrist_refined is True
        assert any("wrist-refined" in e for e in ev)
        assert float(np.linalg.norm(field.cube_xy - true_xy)) < 0.005


def test_retry_and_drop_recovery_unit():
    with h5py.File(H5_PATH, "r") as f:
        ep = f["episode_24"]
        goal = ep.attrs["goal"]
        if isinstance(goal, bytes):
            goal = goal.decode()
        ctx = DummyCtx(instruction=goal, reset=_make_reset_dict(ep, 0))
        field = sx_plus.build_plus(ctx)

    # 1. Reach approach -> grasp_cube
    cxy = field.cube_xy
    o = DummyObs(step=1, p=np.array([cxy[0], cxy[1], sx_plus.APPROACH_Z]), rpy=np.zeros(3), q=np.zeros(7), finger=0.04, cmd_gripper=1.0)
    field.update(o)
    assert field.phase == "grasp_cube"
    assert field.gripper(o, -1.0) == -1.0  # policy controls gripper during grasp_cube

    # 2. Simulate empty close -> retry_retreat -> approach_cube with shifted offset
    for s in range(6):
        o = DummyObs(step=10 + s, p=np.array([cxy[0], cxy[1], 0.02]), rpy=np.zeros(3), q=np.zeros(7), finger=0.002, cmd_gripper=-1.0)
        field.update(o)
    assert field.phase == "retry_retreat"
    assert field.retries.count("cube") == 1
    fp = field.forced_plan(o)
    assert fp is not None and fp["name"] == "retry retreat"

    # Retreat completes -> back to approach_cube with non-zero offset
    o = DummyObs(step=25, p=np.array([cxy[0], cxy[1], 0.16]), rpy=np.zeros(3), q=np.zeros(7), finger=0.04, cmd_gripper=1.0)
    field.update(o)
    assert field.phase == "approach_cube"
    assert np.linalg.norm(field.retry_offset) > 0.001

    # 3. Simulate 2 more failures -> count == 3 -> adaptive W_k contact grasp fallback enabled
    field.retries.fail("cube", approach=(0.008, 0.0), why="hover_timeout")
    field.retries.fail("cube", approach=(-0.008, 0.0), why="hover_timeout")
    assert field.retries.count("cube") == 3
    field._set_phase("grasp_cube", [])
    fp = field.forced_plan(o)
    assert fp is not None and "contact" in fp["name"]

    # 4. Simulate successful grasp -> lift -> swing -> drop -> retry_retreat
    for s in range(4):
        o = DummyObs(step=50 + s, p=np.array([cxy[0], cxy[1], 0.02]), rpy=np.zeros(3), q=np.zeros(7), finger=0.0183, cmd_gripper=-1.0)
        field.update(o)
    assert field.phase == "lift_cube"
    assert field.gripper(o, 1.0) == -1.0  # gripper locked closed during lift

    o = DummyObs(step=60, p=np.array([cxy[0], cxy[1], 0.145]), rpy=np.zeros(3), q=np.zeros(7), finger=0.0183, cmd_gripper=-1.0)
    field.update(o)
    assert field.phase == "swing_0"
    assert field.gripper(o, 1.0) == -1.0  # gripper locked closed during swing

    # Drop cube during swing -> resets swing_idx and enters retry_retreat
    for s in range(6):
        o = DummyObs(step=70 + s, p=np.array([0.0, 0.0, 0.10]), rpy=np.zeros(3), q=np.zeros(7), finger=0.001, cmd_gripper=-1.0)
        field.update(o)
    assert field.phase == "retry_retreat"
    assert field.swing_idx == 0

    # 5. Button retry from done
    field._set_phase("done", [])
    for s in range(46):
        o = DummyObs(step=200 + s, p=np.array([field.button_xy[0], field.button_xy[1], 0.15]), rpy=np.zeros(3), q=np.zeros(7), finger=0.0, cmd_gripper=-1.0)
        field.update(o)
    assert field.phase == "press_button"
    assert field.button_retry_idx == 1
    assert isinstance(field.ledger(), dict)


if __name__ == "__main__":
    raise SystemExit(pytest.main(["-s", __file__]))
