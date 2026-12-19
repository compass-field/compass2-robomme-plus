"""Offline verification suite for ButtonUnmask (Tier 1, 0 simulator rollouts).

Verifies:
  1. Registry registration and zero-VLM TaskSpec configuration.
  2. All 25 H5 training demos: instruction parsing, t=0 perception & memory compilation,
     3D localization error vs expert button press and container grasps (< 1.5 cm),
     stage/workspace/bump geometry, distractor rejection, and full episode state-machine
     replay through SafeField with 0 exceptions.
  3. Unit tests for FailureCounter retries (empty close, hover timeout, lift slip) and
     gripper overrides.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pytest

CODE_ROBOMME = Path(__file__).resolve().parents[2]
if str(CODE_ROBOMME) not in sys.path:
    sys.path.insert(0, str(CODE_ROBOMME))

from field import chunk_decision  # noqa: E402
from tasks import registry, bu_plus  # noqa: E402
from tasks.safe_field import SafeField  # noqa: E402

H5_PATH = Path("$ROBOMME_STD_DIR/tasks/t1_bu/demos/record_dataset_ButtonUnmask.h5")


@dataclass
class DummyObs:
    step: int
    p: np.ndarray
    rpy: np.ndarray
    q: np.ndarray
    finger: float
    cmd_gripper: float
    rgb: np.ndarray
    wrist: np.ndarray
    depth: np.ndarray
    extrinsic: np.ndarray
    wrist_depth: np.ndarray = None
    wrist_extrinsic: np.ndarray = None
    wrist_K: np.ndarray = None


@dataclass
class DummyCtx:
    instruction: str
    reset: dict
    dump: Path | None = None
    video_len: int = 0
    log: object = None


def _ep_reset_dict(ep) -> dict:
    return {
        "rgb": np.asarray(ep["front_rgb"][0]),
        "wrist": np.asarray(ep["wrist_rgb"][0]),
        "depth": np.asarray(ep["front_depth"][0], dtype=float),
        "extrinsic": np.asarray(ep["front_extrinsic"][0], dtype=float),
        "intrinsics": np.asarray(ep["front_K"][()], dtype=float),
        "joints": np.asarray(ep["joints"][0], dtype=float),
        "eef": np.asarray(ep["tcp"][0], dtype=float),
        "finger": float(ep["fingers"][0, 0]),
    }


def _ep_step_obs(ep, t: int) -> DummyObs:
    tcp = np.asarray(ep["tcp"][t], dtype=float)
    g_cmd = float(np.sign(ep["joint_action"][t, 7]) or 1.0)
    return DummyObs(
        step=t,
        p=tcp[:3],
        rpy=tcp[3:6],
        q=np.asarray(ep["joints"][t], dtype=float),
        finger=float(ep["fingers"][t, 0]),
        cmd_gripper=g_cmd,
        rgb=np.asarray(ep["front_rgb"][t]),
        wrist=np.asarray(ep["wrist_rgb"][t]),
        depth=np.asarray(ep["front_depth"][t], dtype=float),
        extrinsic=np.asarray(ep["front_extrinsic"][t], dtype=float),
        wrist_depth=np.asarray(ep["wrist_depth"][t], dtype=float),
        wrist_extrinsic=np.asarray(ep["wrist_extrinsic"][t], dtype=float),
        wrist_K=np.asarray(ep["wrist_K"][()], dtype=float),
    )


def _find_grasp_segments(ep) -> list[tuple[int, int]]:
    fin = np.asarray(ep["fingers"][:, 0], dtype=float)
    act_g = np.asarray(ep["joint_action"][:, 7], dtype=float)
    holding = (fin > 0.010) & (fin < 0.030) & (act_g < 0)
    segs, in_seg, s0 = [], False, 0
    for t in range(len(fin)):
        if holding[t] and not in_seg:
            in_seg, s0 = True, t
        elif not holding[t] and in_seg:
            in_seg = False
            if t - s0 >= 8:
                segs.append((s0, t - 1))
    if in_seg and len(fin) - s0 >= 8:
        segs.append((s0, len(fin) - 1))
    return segs


# --------------------------------------------------------------------------------------
# 1. Registry & instruction tests
# --------------------------------------------------------------------------------------
def test_registry():
    spec = registry.get("ButtonUnmask")
    assert spec.name == "ButtonUnmask"
    assert spec.skill is None
    assert spec.opts.get("max_model_calls") == 0
    fn = registry.resolve(spec.build_plus)
    assert fn is bu_plus.build_plus


def test_parse_instruction():
    assert bu_plus.parse_instruction("first press the button, then pick up the container hiding the red cube") == ["red"]
    assert bu_plus.parse_instruction(
        "first press the button, then pick up the container hiding the blue cube, "
        "finally pick up another container hiding the green cube"
    ) == ["blue", "green"]


# --------------------------------------------------------------------------------------
# 2. All 25 H5 demos: perception, localization, geometry, and full replay
# --------------------------------------------------------------------------------------
def test_all_25_demos_perception_and_replay():
    assert H5_PATH.exists(), f"Missing demo H5 file: {H5_PATH}"

    btn_errs = []
    grasp_errs = []
    replayed_done = 0

    with h5py.File(H5_PATH, "r") as f:
        ep_keys = sorted(f.keys(), key=lambda s: int(s.split("_")[1]))
        assert len(ep_keys) == 25

        for ek in ep_keys:
            ep = f[ek]
            goal = str(ep.attrs["goal"])
            diff = str(ep.attrs["difficulty"])
            tcp = np.asarray(ep["tcp"][()], dtype=float)
            T = len(tcp)

            ctx = DummyCtx(instruction=goal, reset=_ep_reset_dict(ep))
            field = bu_plus.build_plus(ctx)
            safe = SafeField(field, goal)

            # Check target count matches difficulty
            expected_n = 2 if diff == "hard" else 1
            assert len(field.targets) == expected_n, f"{ek}: expected {expected_n} targets, got {field.targets}"
            assert set(field.cubes.keys()) == {"red", "green", "blue"}, f"{ek}: missing cubes {field.cubes.keys()}"

            # Check button localization vs expert button press
            t_btn = int(np.argmin(tcp[:130, 2]))
            btn_err = float(np.linalg.norm(tcp[t_btn, :2] - field.button_xy))
            btn_errs.append(btn_err)
            assert btn_err < 0.015, f"{ek}: button err {btn_err*100:.2f} cm >= 1.5 cm"

            # Check target cube localization vs expert container grasps
            segs = _find_grasp_segments(ep)
            assert len(segs) == expected_n, f"{ek}: expected {expected_n} grasp segs, got {len(segs)}"
            for idx, (s0, _s1) in enumerate(segs):
                col = field.targets[idx]
                g_err = float(np.linalg.norm(tcp[s0, :2] - field.cubes[col]))
                grasp_errs.append(g_err)
                assert g_err < 0.015, f"{ek} target {idx} ({col}): err {g_err*100:.2f} cm >= 1.5 cm"

            # Replay every timestep of the expert trajectory through SafeField
            seen_phases = {field.phase}
            for t in range(T):
                o = _ep_step_obs(ep, t)
                st = safe.stage()
                assert st is not None
                # Bumps must vanish at stage goal
                assert float(st.phi(st.goal)) < 1e-4, f"{ek} t={t} {st.name}: bump active at goal"

                # Check forced_plan, before_query, gripper, update all run cleanly
                fp = safe.forced_plan(o)
                if fp is not None:
                    assert len(fp["points"]) == len(fp["grippers"]) and len(fp["points"]) > 0
                safe.before_query(o)
                _ = safe.gripper(o, o.cmd_gripper)
                safe.update(o)
                _ = safe.stage_changed()
                seen_phases.add(field.phase)

            assert safe.failed is None, f"{ek}: SafeField failed: {safe.failed}"
            assert len(safe.errors) == 0, f"{ek}: SafeField errors: {safe.errors}"
            assert field._containers_scanned, f"{ek}: containers never scanned"
            assert field._btn_pressed, f"{ek}: button press never detected"
            assert "grasp_container" in seen_phases, f"{ek}: never entered grasp_container"
            assert "lift_container" in seen_phases, f"{ek}: never entered lift_container"
            if diff == "hard":
                assert "putdown_container" in seen_phases, f"{ek}: hard ep never entered putdown_container"
            if field.phase == "done":
                replayed_done += 1

            # Verify grasp_container workspace accepts expert grasp and rejects distractor excursion
            field.target_idx = 0
            field._retry_offset = np.zeros(2)
            field._set_phase("grasp_container")
            gst = field.stage()
            g_pos = tcp[segs[0][0], :3]
            assert gst.workspace.contains(g_pos), f"{ek}: expert grasp {g_pos} outside W_k"
            # Chunk starting at hover above target and straying to a non-target container must be rejected
            hover = np.array([gst.goal[0], gst.goal[1], 0.19])
            other = [c for c in field.containers if np.linalg.norm(c - gst.goal[:2]) > 0.08]
            assert other, f"{ek}: no distractor containers found"
            bad_chunk = np.linspace(hover, np.array([other[0][0], other[0][1], 0.08]), 16)
            dec = chunk_decision(gst, hover, bad_chunk)
            assert not dec["accept"], f"{ek}: chunk toward distractor should be rejected"

    print(
        f"\n[25-demo offline summary] button err: mean={np.mean(btn_errs)*100:.2f}cm max={np.max(btn_errs)*100:.2f}cm | "
        f"grasp err ({len(grasp_errs)} grasps): mean={np.mean(grasp_errs)*100:.2f}cm max={np.max(grasp_errs)*100:.2f}cm | "
        f"replayed_done={replayed_done}/25"
    )
    assert replayed_done == 25, f"Expected 25/25 episodes to reach done on replay, got {replayed_done}/25"


# --------------------------------------------------------------------------------------
# 3. Retry & failure recovery unit tests
# --------------------------------------------------------------------------------------
def _make_dummy_field() -> bu_plus.ButtonUnmaskField:
    ctx = DummyCtx(
        instruction="first press the button, then pick up the container hiding the red cube",
        reset={},
    )
    return bu_plus.ButtonUnmaskField(
        ctx=ctx,
        button_xy=np.array([-0.18, 0.0]),
        button_top=0.033,
        cubes={"red": np.array([0.05, 0.10]), "green": np.array([0.05, -0.10]), "blue": np.array([0.18, 0.0])},
        targets=["red"],
    )


def _dummy_obs(step, p, finger=0.04, cmd_gripper=1.0) -> DummyObs:
    return DummyObs(
        step=step,
        p=np.asarray(p, dtype=float),
        rpy=np.zeros(3),
        q=np.zeros(7),
        finger=finger,
        cmd_gripper=cmd_gripper,
        rgb=np.zeros((8, 8, 3), dtype=np.uint8),
        wrist=np.zeros((8, 8, 3), dtype=np.uint8),
        depth=None,
        extrinsic=None,
    )


def test_empty_close_triggers_retry_with_offset():
    f = _make_dummy_field()
    f._set_phase("grasp_container")
    init_offset = f._retry_offset.copy()
    for s in range(6):
        f.update(_dummy_obs(150 + s, [0.05, 0.10, 0.065], finger=0.001, cmd_gripper=-1.0))
    assert f.phase == "approach_container"
    assert f.fc.count("target_0") == 1
    assert not np.allclose(f._retry_offset, init_offset)


def test_hover_timeout_triggers_retry():
    f = _make_dummy_field()
    f._set_phase("grasp_container")
    for s in range(140):
        f.update(_dummy_obs(150 + s, [0.05, 0.10, 0.19], finger=0.04, cmd_gripper=1.0))
    assert f.phase == "approach_container"
    assert f.fc.count("target_0") == 1


def test_lift_slip_triggers_retry_and_gripper_override():
    f = _make_dummy_field()
    f._set_phase("lift_container")
    o_hold = _dummy_obs(200, [0.05, 0.10, 0.12], finger=0.018, cmd_gripper=1.0)
    assert f.gripper(o_hold, 1.0) == -1.0
    for s in range(4):
        f.update(_dummy_obs(201 + s, [0.05, 0.10, 0.14], finger=0.001, cmd_gripper=-1.0))
    assert f.phase == "approach_container"
    assert f.fc.count("target_0") == 1
