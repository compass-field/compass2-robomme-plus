#!/usr/bin/env python3
"""Offline verification suite for VideoUnmaskSwap (Tier 1, 0 simulator rollouts)."""
from __future__ import annotations

import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

CODE_DIR = Path(__file__).resolve().parents[2]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from field import chunk_decision, correction_path
from tasks import registry
from tasks.safe_field import SafeField
from tasks.vus_plus import (
    APPROACH_Z,
    GRASP_Z,
    LIFT_Z,
    PUTDOWN_Z,
    VideoUnmaskSwapField,
    build_plus,
    compile_video,
    parse_goal,
)

H5_PATH = Path("$ROBOMME_STD_DIR/tasks/t1_vus/demos/record_dataset_VideoUnmaskSwap.h5")


@dataclass
class FakeStepObs:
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


def _obs(step, p, finger=0.04, cmd=1.0, depth=None, extrinsic=None, q=None):
    return FakeStepObs(
        step=step,
        p=np.asarray(p, dtype=float),
        rpy=np.array([-np.pi, 0.0, 0.0]),
        q=np.zeros(7) if q is None else np.asarray(q, dtype=float),
        finger=float(finger),
        cmd_gripper=float(cmd),
        depth=depth,
        extrinsic=extrinsic,
    )


def _expert_successful_grasps(ep) -> list[np.ndarray]:
    is_demo = np.asarray(ep["is_demo"][:], dtype=bool)
    ex = np.nonzero(~is_demo)[0]
    tcp = np.asarray(ep["tcp"][ex], dtype=float)
    fin = np.asarray(ep["fingers"][ex, 0], dtype=float)
    gc = np.asarray(ep["joint_action"][ex, 7], dtype=float)
    grasps = []
    in_close = False
    start = 0
    for i in range(len(gc)):
        if gc[i] < 0 and not in_close:
            in_close = True
            start = i
        elif (gc[i] > 0 or i == len(gc) - 1) and in_close:
            end = i if gc[i] > 0 else i + 1
            if np.any((tcp[start:end, 2] > 0.14) & (fin[start:end] > 0.012)):
                grasps.append(tcp[start, :3].copy())
            in_close = False
    return grasps


def test_registry_and_spec():
    spec = registry.get("VideoUnmaskSwap")
    assert spec.name == "VideoUnmaskSwap"
    assert spec.skill is None
    assert spec.opts.get("max_model_calls") == 0
    fn = registry.resolve(spec.build_plus)
    assert fn is build_plus


def test_parse_goal():
    assert parse_goal("watch the video carefully, then pick up the container hiding the green cube") == ["green"]
    assert parse_goal(
        "watch the video carefully, then pick up the container hiding the blue cube, "
        "finally pick up another container hiding the red cube"
    ) == ["blue", "red"]
    assert parse_goal("invalid instruction") == []


def test_single_target_state_machine():
    compiled = {
        "plane": (0.0, 0.0, 0.001),
        "z_thresh": 0.064,
        "t_cov": 32,
        "n_frames": 115,
        "n_cubes": 3,
        "n_containers": 4,
        "color_to_xy": {"green": np.array([0.02, 0.05]), "red": np.array([0.15, -0.10]), "blue": np.array([-0.12, 0.08])},
        "all_containers": [
            np.array([0.02, 0.05]),
            np.array([0.15, -0.10]),
            np.array([-0.12, 0.08]),
            np.array([-0.05, -0.15]),
        ],
        "max_step_disp": 0.008,
        "max_miss": 0,
    }
    ctx = SimpleNamespace(log=None)
    field = SafeField(VideoUnmaskSwapField(ctx, compiled, ["green"]), "pick green")

    assert field.stage().name == "approach_0"
    assert len(field.stage().bumps) == 3
    fp = field.forced_plan(_obs(0, [-0.06, 0.0, 0.52]))
    assert fp is not None and fp["name"] == "approach_0"

    # Arrive at approach pose -> grasp_0
    ev = field.update(_obs(10, [0.02, 0.05, APPROACH_Z], finger=0.04, cmd=1.0))
    assert any("grasp_0" in e for e in ev)
    assert field.stage().name == "grasp_0"
    assert field.forced_plan(_obs(11, [0.02, 0.05, APPROACH_Z])) is None  # handed to pi0.5!

    # Policy closes and holds container for 6 steps -> lift_0
    for k in range(6):
        ev = field.update(_obs(20 + k, [0.02, 0.05, GRASP_Z], finger=0.0183, cmd=-1.0))
    assert any("lift_0" in e for e in ev)
    assert field.stage().name == "lift_0"
    assert field.gripper(_obs(26, [0.02, 0.05, 0.10]), 1.0) == -1.0

    # Lift held at z >= 0.195 for 8 steps -> done
    for k in range(8):
        ev = field.update(_obs(40 + k, [0.02, 0.05, LIFT_Z], finger=0.0183, cmd=-1.0))
    assert any("done" in e for e in ev)
    assert field.stage().name == "done"
    assert field.failed is None


def test_two_target_and_retry_state_machine():
    compiled = {
        "plane": (0.0, 0.0, 0.001),
        "z_thresh": 0.064,
        "t_cov": 32,
        "n_frames": 169,
        "n_cubes": 3,
        "n_containers": 3,
        "color_to_xy": {"blue": np.array([-0.08, 0.14]), "red": np.array([0.12, 0.04]), "green": np.array([0.0, -0.14])},
        "all_containers": [np.array([-0.08, 0.14]), np.array([0.12, 0.04]), np.array([0.0, -0.14])],
        "max_step_disp": 0.009,
        "max_miss": 0,
    }
    ctx = SimpleNamespace(log=None)
    f = VideoUnmaskSwapField(ctx, compiled, ["blue", "red"])

    # Target 0: approach -> grasp
    f.update(_obs(10, [-0.08, 0.14, APPROACH_Z], finger=0.04, cmd=1.0))
    assert f.phase == "grasp"

    # Simulate 2 empty-close failures to verify retry offsets and contact fallback
    for attempt in range(2):
        for k in range(8):
            f.update(_obs(20 + attempt * 30 + k, [-0.08, 0.14, GRASP_Z], finger=0.001, cmd=-1.0))
        assert f.phase == "retreat"
        f.update(_obs(35 + attempt * 30, [-0.08, 0.14, 0.21], finger=0.04, cmd=1.0))
        assert f.phase == "approach"
        f.update(_obs(40 + attempt * 30, [-0.08, 0.14, APPROACH_Z], finger=0.04, cmd=1.0))
        assert f.phase == "grasp"

    # After 2 failures, deterministic contact fallback triggers
    fp = f.forced_plan(_obs(100, [-0.08, 0.14, APPROACH_Z], finger=0.04, cmd=1.0))
    assert fp is not None and "contact" in fp["name"]

    # Confirm grasp 0 -> lift 0 -> putdown 0 -> retreat 0 -> approach 1
    for k in range(6):
        f.update(_obs(110 + k, [-0.08, 0.14, GRASP_Z], finger=0.0183, cmd=-1.0))
    assert f.phase == "lift"
    for k in range(8):
        f.update(_obs(130 + k, [-0.08, 0.14, LIFT_Z], finger=0.0183, cmd=-1.0))
    assert f.phase == "putdown"
    for k in range(4):
        f.update(_obs(150 + k, [-0.08, 0.14, PUTDOWN_Z], finger=0.039, cmd=1.0))
    assert f.phase == "retreat"
    f.update(_obs(170, [-0.08, 0.14, 0.21], finger=0.04, cmd=1.0))
    assert f.phase == "approach" and f.idx == 1 and f.cur_color == "red"

    # Target 1: approach -> grasp -> lift -> done
    f.update(_obs(190, [0.12, 0.04, APPROACH_Z], finger=0.04, cmd=1.0))
    assert f.phase == "grasp"
    for k in range(6):
        f.update(_obs(200 + k, [0.12, 0.04, GRASP_Z], finger=0.0183, cmd=-1.0))
    assert f.phase == "lift"
    for k in range(8):
        f.update(_obs(220 + k, [0.12, 0.04, LIFT_Z], finger=0.0183, cmd=-1.0))
    assert f.phase == "done"


@pytest.mark.skipif(not H5_PATH.exists(), reason="offline H5 dataset not present")
def test_all_25_h5_demos():
    errs = []
    n_targets_total = 0
    with h5py.File(H5_PATH, "r") as f:
        ep_names = sorted(f.keys(), key=lambda s: int(s.split("_")[1]))
        assert len(ep_names) == 25
        for name in ep_names:
            ep = f[name]
            goal = str(ep.attrs["goal"])
            targets = parse_goal(goal)
            grasps = _expert_successful_grasps(ep)
            assert len(targets) == len(grasps), f"{name}: targets={targets} vs grasps={len(grasps)}"

            is_demo = np.asarray(ep["is_demo"][:], dtype=bool)
            n_demo = int(is_demo.sum())
            # Build demo.npz matching plus_episode.write_layout_dump (demo frames + reset frame)
            sl = slice(0, n_demo + 1)
            with tempfile.TemporaryDirectory() as td:
                dump = Path(td)
                np.savez(
                    dump / "demo.npz",
                    rgb=np.asarray(ep["front_rgb"][sl]),
                    depth=np.asarray(ep["front_depth"][sl]),
                    eef=np.asarray(ep["tcp"][sl], dtype=float),
                    gripper=np.asarray(ep["fingers"][sl], dtype=float),
                    joints=np.asarray(ep["joints"][sl], dtype=float),
                )
                ctx = SimpleNamespace(
                    dump=dump,
                    instruction=goal,
                    reset={
                        "extrinsic": np.asarray(ep["front_extrinsic"][n_demo], dtype=float),
                        "intrinsics": np.asarray(ep["front_K"][()], dtype=float),
                    },
                    log=None,
                )
                field = build_plus(ctx)

            # Verify target localization accuracy (< 1.5 cm)
            for col, xy, g in zip(targets, field.target_xys, grasps):
                err = float(np.linalg.norm(xy - g[:2]))
                errs.append(err)
                n_targets_total += 1
                assert err < 0.015, f"{name} target {col}: err={err*1000:.1f}mm >= 15mm"

            # Verify Stage, Workspace, Bump geometry & chunk_decision / correction_path
            st = field.stage()
            start = np.asarray(ep["tcp"][n_demo, :3], dtype=float)
            path, info = correction_path(st, start, 16)
            assert path.shape == (16, 3) and np.all(np.isfinite(path))
            dec = chunk_decision(st, start, path)
            assert isinstance(dec["accept"], bool)
            led = field.ledger()
            assert led["task"] == "VideoUnmaskSwap"
            assert led["targets"] == targets

    print(
        f"\n25/25 demos passed ({n_targets_total} targets): "
        f"median={np.median(errs)*1000:.1f}mm, max={np.max(errs)*1000:.1f}mm"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main(["-s", "-v", __file__]))
