#!/usr/bin/env python3
"""Offline unit & 25-demo replay verification suite for ButtonUnmaskSwap (Tier 1, 0 rollouts)."""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pytest

CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT))

from field import chunk_decision  # noqa: E402
from tasks import registry  # noqa: E402
from tasks import bus_plus  # noqa: E402
from tasks.safe_field import SafeField  # noqa: E402

H5_PATH = Path("$ROBOMME_STD_DIR/tasks/t1_bus/demos/record_dataset_ButtonUnmaskSwap.h5")


@dataclass
class _DummyObs:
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


class _DummyCtx:
    def __init__(self, instruction: str, reset: dict):
        self.instruction = instruction
        self.reset = reset
        self.step_limit = 1300
        self.opts = {}
        self.calls = []
        self.log = lambda msg: None
        self.trace = lambda d: None


def test_registry_registration():
    spec = registry.get("ButtonUnmaskSwap")
    assert spec.name == "ButtonUnmaskSwap"
    assert spec.robot == "gripper"
    assert spec.opts.get("max_model_calls") == 0
    fn = registry.resolve(spec.build_plus)
    assert fn is bus_plus.build_plus


def test_parse_bus_goal():
    assert bus_plus.parse_bus_goal(
        "first press both buttons on the table, then pick up the container hiding the blue cube, "
        "finally pick up another container hiding the green cube"
    ) == ["blue", "green"]
    assert bus_plus.parse_bus_goal(
        "first press both buttons on the table, then pick up the container hiding the red cube"
    ) == ["red"]


def test_stage_machine_two_targets_and_retries():
    # Synthetic scene: 2 buttons, 3 cubes
    btns = [np.array([-0.20, 0.09]), np.array([-0.20, -0.09])]
    cubes = {"blue": np.array([0.00, -0.12]), "green": np.array([0.00, 0.00]), "red": np.array([0.00, 0.12])}
    tracker = bus_plus.BusTracker(btns, cubes, (0.0, 0.0, 0.0))
    # Pre-bind tracks
    for i, (c, xy) in enumerate(cubes.items()):
        tracker.tracks[i] = {"top_xy": xy.copy(), "grasp_xy": xy.copy(), "vel": np.zeros(2), "color": c, "missed": 0}
    tracker.bound = True
    tracker.bound_step = 32
    tracker.stationary_steps = 25
    tracker.update = lambda *a, **kw: None  # synthetic test without rendered depth

    goal = ("first press both buttons on the table, then pick up the container hiding the blue cube, "
            "finally pick up another container hiding the green cube")
    ctx = _DummyCtx(goal, {})
    field = bus_plus.ButtonUnmaskSwapField(ctx, ["blue", "green"], tracker)
    safe = SafeField(field, goal)

    empty_depth = np.zeros((16, 16), dtype=np.int16)
    ext = np.eye(3, 4)

    def make_obs(step, p, finger=0.04, cmd_g=1.0):
        return _DummyObs(step=step, p=np.array(p, dtype=float), rpy=np.zeros(3), q=np.zeros(7),
                         finger=finger, cmd_gripper=cmd_g, rgb=np.zeros((16, 16, 3), np.uint8),
                         wrist=np.zeros((16, 16, 3), np.uint8), depth=empty_depth, extrinsic=ext)

    # 1. Press button 0 and button 1
    assert safe.stage().name == "press_btn_0"
    for bi in range(2):
        bxy = btns[bi]
        fp = safe.forced_plan(make_obs(bi * 20 + 1, [-0.06, 0.0, 0.50]))
        assert fp is not None and f"btn_{bi}" in fp["name"]
        safe.update(make_obs(bi * 20 + 2, [bxy[0], bxy[1], bus_plus.BTN_HOVER_Z], 0.0, -1.0))
        safe.update(make_obs(bi * 20 + 3, [bxy[0], bxy[1], bus_plus.BTN_PRESS_Z], 0.0, -1.0))
        for h in range(4):
            safe.update(make_obs(bi * 20 + 4 + h, [bxy[0], bxy[1], bus_plus.BTN_PRESS_Z], 0.0, -1.0))
        safe.update(make_obs(bi * 20 + 10, [bxy[0], bxy[1], bus_plus.BTN_HOVER_Z], 0.0, -1.0))

    assert field.phase == "wait_swaps"
    # Before step 220, stay in wait_swaps
    tracker.stationary_steps = 25
    safe.update(make_obs(150, bus_plus.WAIT_HOVER_POS))
    assert field.phase == "wait_swaps"
    # At step 225 with stationary_steps >= 20 -> approach_0
    tracker.stationary_steps = 25
    safe.update(make_obs(225, bus_plus.WAIT_HOVER_POS))
    assert field.phase == "approach" and safe.stage().name == "approach_0"

    # Approach target 0 (blue)
    b0 = cubes["blue"]
    safe.update(make_obs(235, [b0[0], b0[1], bus_plus.APPROACH_Z]))
    assert field.phase == "grasp" and safe.stage().name == "grasp_0"
    # Verify non-target bumps exist (green & red) and forced_plan is None (handed to pi0.5)
    st = safe.stage()
    assert len(st.bumps) == 2
    assert safe.forced_plan(make_obs(236, [b0[0], b0[1], bus_plus.APPROACH_Z])) is None
    # Verify chunk_decision accepts inside W_k toward target and rejects chunk toward non-target green
    dec_ok = chunk_decision(st, np.array([b0[0], b0[1], 0.14]), np.array([[b0[0], b0[1], 0.08]]))
    assert dec_ok["accept"] is True
    dec_bad = chunk_decision(st, np.array([b0[0], b0[1], 0.14]), np.array([[0.0, 0.0, 0.08]]))
    assert dec_bad["accept"] is False

    # Test empty_close retry -> goes back to approach_0 with new offset
    for s in range(10):
        safe.update(make_obs(240 + s, [b0[0], b0[1], 0.065], finger=0.001, cmd_g=-1.0))
    assert field.phase == "approach"
    assert field.retry.count("grasp_0") == 1

    # Re-approach and succeed grasp_0
    txy = field._current_target_xy()
    safe.update(make_obs(255, [txy[0], txy[1], bus_plus.APPROACH_Z]))
    assert field.phase == "grasp"
    for s in range(4):
        safe.update(make_obs(260 + s, [txy[0], txy[1], 0.064], finger=0.0183, cmd_g=-1.0))
    assert field.phase == "lift" and tracker.held_colour == "blue"

    # Lift 0 -> putdown 0 -> approach 1
    for s in range(14):
        safe.update(make_obs(270 + s, [txy[0], txy[1], bus_plus.LIFT_Z], finger=0.0183, cmd_g=-1.0))
    assert field.phase == "putdown"
    safe.update(make_obs(290, [txy[0], txy[1], bus_plus.PUTDOWN_Z], finger=0.0183, cmd_g=-1.0))
    for s in range(6):
        safe.update(make_obs(291 + s, [txy[0], txy[1], bus_plus.PUTDOWN_Z], finger=0.040, cmd_g=1.0))
    assert tracker.held_colour is None
    safe.update(make_obs(300, [txy[0], txy[1], bus_plus.APPROACH_Z], finger=0.040, cmd_g=1.0))
    assert field.phase == "approach" and field.tgt_idx == 1

    # Approach 1 (green) -> grasp 1 -> lift 1 -> done
    g1 = cubes["green"]
    safe.update(make_obs(310, [g1[0], g1[1], bus_plus.APPROACH_Z]))
    assert field.phase == "grasp"
    for s in range(4):
        safe.update(make_obs(315 + s, [g1[0], g1[1], 0.064], finger=0.0183, cmd_g=-1.0))
    assert field.phase == "lift"
    for s in range(14):
        safe.update(make_obs(325 + s, [g1[0], g1[1], bus_plus.LIFT_Z], finger=0.0183, cmd_g=-1.0))
    assert field.phase == "done"
    assert safe.failed is None
    assert len(ctx.calls) == 0


def test_all_25_demos_offline():
    """Replay all 25 offline H5 demos through build_plus + BusTracker and verify accuracy."""
    assert H5_PATH.exists(), f"Missing H5 dataset at {H5_PATH}"

    btn_errs_cm = []
    grasp_errs_cm = []
    ep_passed = 0

    with h5py.File(H5_PATH, "r") as f:
        ep_keys = sorted(f.keys(), key=lambda s: int(s.split("_")[1]))
        assert len(ep_keys) == 25

        for k in ep_keys:
            ep = f[k]
            goal = str(ep.attrs["goal"])
            tcp = np.asarray(ep["tcp"])
            fingers = np.asarray(ep["fingers"][:, 0])
            cmd_g = np.asarray(ep["joint_action"][:, 7])
            K = np.asarray(ep["front_K"][()], dtype=float)
            ext0 = np.asarray(ep["front_extrinsic"][0], dtype=float)

            reset = {
                "rgb": np.asarray(ep["front_rgb"][0]),
                "depth": np.asarray(ep["front_depth"][0]),
                "extrinsic": ext0,
                "intrinsics": K,
                "joints": np.asarray(ep["joints"][0], dtype=float),
                "eef": tcp[0],
                "finger": float(fingers[0]),
            }
            ctx = _DummyCtx(goal, reset)
            field = bus_plus.build_plus(ctx)
            assert len(ctx.calls) == 0
            assert len(field.targets) in (1, 2)
            assert len(field.tracker.buttons) == 2
            assert set(field.tracker.initial_cubes.keys()) == {"red", "green", "blue"}

            # Verify button localization accuracy vs expert button press XY
            for bxy in field.tracker.buttons:
                d = np.linalg.norm(tcp[:, :2] - bxy[None], axis=1)
                near = np.where((d < 0.04) & (tcp[:, 2] < 0.06))[0]
                assert len(near) > 0, f"{k}: no expert press near button {bxy}"
                tmin = near[np.argmin(tcp[near, 2])]
                err = float(np.linalg.norm(bxy - tcp[tmin, :2])) * 100.0
                btn_errs_cm.append(err)
                assert err < 1.0, f"{k}: button err {err:.2f} cm >= 1.0 cm"

            # Find expert container grasps
            grasps = []
            for t in range(1, len(tcp)):
                if cmd_g[t - 1] > 0 and cmd_g[t] < 0:
                    d_btn = min(np.linalg.norm(tcp[t, :2] - b) for b in field.tracker.buttons)
                    if d_btn > 0.06 and fingers[min(t + 10, len(tcp) - 1)] > 0.01:
                        grasps.append((t, tcp[t, :2].copy()))
            assert len(grasps) == len(field.targets), f"{k}: expected {len(field.targets)} grasps, found {len(grasps)}"

            # Replay frames from t=30 through last grasp
            preds = {}
            for t in range(30, grasps[-1][0]):
                field.tracker.update(
                    t, ep["front_depth"][t], ext0,
                    ep["joints"][t], tcp[t], float(fingers[t]),
                )
                for gi, (gt, _) in enumerate(grasps):
                    if t == gt - 15:
                        col = field.targets[gi]
                        preds[gi] = field.tracker.target_xy(col)

            assert field.tracker.bound is True, f"{k}: tracker never bound"
            ep_ok = True
            for gi, (gt, gt_xy) in enumerate(grasps):
                pred_xy = preds[gi]
                assert pred_xy is not None
                err = float(np.linalg.norm(pred_xy - gt_xy)) * 100.0
                grasp_errs_cm.append(err)
                if err >= 1.5:
                    ep_ok = False
                assert err < 1.5, f"{k} grasp {gi} ({field.targets[gi]}): err {err:.2f} cm >= 1.5 cm"
            if ep_ok:
                ep_passed += 1

            # Verify stage/workspace/bump construction for every target with 0 exceptions
            for gi in range(len(field.targets)):
                field.tgt_idx = gi
                field._transition("grasp")
                st = field.stage()
                assert len(st.bumps) == len(field.tracker.tracks) - 1

    print(f"\n[25-demo offline replay] passed={ep_passed}/25 | "
          f"button err: mean={np.mean(btn_errs_cm):.2f} cm, max={np.max(btn_errs_cm):.2f} cm | "
          f"grasp err ({len(grasp_errs_cm)} grasps): mean={np.mean(grasp_errs_cm):.2f} cm, "
          f"max={np.max(grasp_errs_cm):.2f} cm")
    assert ep_passed == 25


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-s"]))
