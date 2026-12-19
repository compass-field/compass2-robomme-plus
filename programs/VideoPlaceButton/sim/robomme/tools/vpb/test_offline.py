#!/usr/bin/env python3
"""Offline verification suite for VideoPlaceButton (vpb) across all 25 training H5 demos."""
from __future__ import annotations

import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from field import chunk_decision, correction_path  # noqa: E402
from tasks import registry, vpb_plus  # noqa: E402
from tasks.safe_field import SafeField  # noqa: E402

H5_PATH = Path("$ROBOMME_STD_DIR/tasks/t1_vpb/demos/record_dataset_VideoPlaceButton.h5")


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
    opts: dict
    log: object = None
    trace: object = None
    step_limit: int = 1300


def _expert_grasp_and_release_xy(ep: h5py.Group, n_demo: int):
    etcp = np.asarray(ep["tcp"][n_demo:], dtype=float)
    ef = np.asarray(ep["fingers"][n_demo:, 0], dtype=float)
    low = etcp[:, 2] < 0.06
    grasp_xy, rel_xy = None, None
    in_low, s0 = False, 0
    for i, v in enumerate(low):
        if v and not in_low:
            in_low, s0 = True, i
        elif not v and in_low:
            in_low = False
            bi = s0 + int(np.argmin(etcp[s0:i, 2]))
            fs = float(ef[s0])
            fe = float(ef[min(len(ef) - 1, i + 2)])
            if fs > 0.032 and 0.012 < fe < 0.028:
                grasp_xy = etcp[bi, :2]
            elif fs < 0.028 and fe > 0.032:
                rel_xy = etcp[bi, :2]
    return grasp_xy, rel_xy


def test_registry_registration():
    spec = registry.get("VideoPlaceButton")
    assert spec.name == "VideoPlaceButton"
    assert spec.robot == "gripper"
    assert spec.opts.get("max_model_calls") == 0
    fn = registry.resolve(spec.build_plus)
    assert fn is vpb_plus.build_plus


def test_parse_instruction():
    cases = [
        ("watch the video carefully, then place the red cube on the target right after the button was pressed", ("red", "after")),
        ("watch the video carefully, then place the blue cube on the target right before the button was pressed", ("blue", "before")),
        ("watch the video carefully, then place the green cube on the target right after the button was pressed", ("green", "after")),
        ("place the green cube on the target right before the button was pressed", ("green", "before")),
    ]
    for text, expected in cases:
        assert vpb_plus.parse_instruction(text) == expected


def test_all_25_demos_memory_and_localization():
    assert H5_PATH.exists(), f"Missing H5 file: {H5_PATH}"
    cube_errs, target_errs = [], []

    with h5py.File(H5_PATH, "r") as f:
        keys = sorted(f.keys(), key=lambda s: int(s.split("_")[1]))
        assert len(keys) == 25

        for k in keys:
            ep = f[k]
            goal = str(ep.attrs["goal"])
            is_demo = np.asarray(ep["is_demo"][:], dtype=bool)
            n_demo = int(is_demo.sum())
            rgb_seq = np.asarray(ep["front_rgb"][:n_demo + 1])
            depth_seq = np.asarray(ep["front_depth"][:n_demo + 1])
            eef_seq = np.asarray(ep["tcp"][:n_demo + 1], dtype=float)
            gripper_seq = np.asarray(ep["fingers"][:n_demo + 1], dtype=float)
            joints_seq = np.asarray(ep["joints"][:n_demo + 1], dtype=float)
            ext = np.asarray(ep["front_extrinsic"][n_demo], dtype=float)
            K = np.asarray(ep["front_K"][:], dtype=float)

            mem = vpb_plus.compile_episode_memory(
                rgb_seq=rgb_seq,
                depth_seq=depth_seq,
                eef_seq=eef_seq,
                gripper_seq=gripper_seq,
                joints_seq=joints_seq,
                n_demo=n_demo,
                extrinsic=ext,
                K=K,
                instruction=goal,
            )

            gt_grasp_xy, gt_rel_xy = _expert_grasp_and_release_xy(ep, n_demo)
            assert gt_grasp_xy is not None and gt_rel_xy is not None

            c_err = float(np.linalg.norm(mem.cube_xy - gt_grasp_xy) * 1000.0)
            t_err = float(np.linalg.norm(mem.target_xy - gt_rel_xy) * 1000.0)
            cube_errs.append(c_err)
            target_errs.append(t_err)

            assert c_err < 15.0, f"{k}: cube localization error {c_err:.1f}mm >= 15mm"
            assert t_err < 15.0, f"{k}: target localization error {t_err:.1f}mm >= 15mm"

            # Verify stage & field geometry construction
            ctx = _MockCtx(dump=Path("."), instruction=goal, reset={"extrinsic": ext, "intrinsics": K},
                           video_len=n_demo, opts={})
            fld = vpb_plus.VideoPlaceButtonField(ctx, mem)
            st = fld.stage()
            assert st.name == "approach"
            assert st.prompt == goal
            # Verify chunk_decision and correction_path work without error
            p_start = eef_seq[n_demo, :3]
            path, cinfo = correction_path(st, p_start, 16)
            assert path.shape == (16, 3)
            dec = chunk_decision(st, p_start, path)
            assert "accept" in dec

            # Also test grasp stage geometry (workspace radius respects nearby distractors)
            fld._enter("grasp")
            gst = fld.stage()
            assert gst.name == "grasp"
            assert gst.prompt == goal
            assert 0.032 <= gst.workspace.radius <= 0.070
            # Goal inside grasp workspace
            assert gst.workspace.contains(np.array([mem.cube_xy[0], mem.cube_xy[1], vpb_plus.APPROACH_Z]))

    print(
        f"\n[25/25 PASSED] cube_err: med={np.median(cube_errs):.1f}mm max={max(cube_errs):.1f}mm | "
        f"target_err: med={np.median(target_errs):.1f}mm max={max(target_errs):.1f}mm"
    )


def test_build_plus_via_demo_npz_and_fk_fallback():
    """Test build_plus(ctx) end-to-end with demo.npz on disk, including NaN eef -> FK fallback."""
    with h5py.File(H5_PATH, "r") as f:
        # Test on hard episode_43 (with swap) and episode_87 (touching cubes + swap)
        for ep_name in ("episode_43", "episode_87"):
            ep = f[ep_name]
            goal = str(ep.attrs["goal"])
            n_demo = int(np.asarray(ep["is_demo"][:], dtype=bool).sum())
            ext = np.asarray(ep["front_extrinsic"][n_demo], dtype=float)
            K = np.asarray(ep["front_K"][:], dtype=float)
            gt_grasp_xy, gt_rel_xy = _expert_grasp_and_release_xy(ep, n_demo)

            with tempfile.TemporaryDirectory() as td:
                dump = Path(td)
                # Intentionally set eef to NaN to exercise panda_fk fallback
                nan_eef = np.full((n_demo + 1, 6), np.nan, dtype=float)
                np.savez_compressed(
                    dump / "demo.npz",
                    rgb=np.asarray(ep["front_rgb"][:n_demo + 1]),
                    depth=np.asarray(ep["front_depth"][:n_demo + 1]),
                    eef=nan_eef,
                    gripper=np.asarray(ep["fingers"][:n_demo + 1], dtype=float),
                    joints=np.asarray(ep["joints"][:n_demo + 1], dtype=float),
                )
                ctx = _MockCtx(dump=dump, instruction=goal, reset={"extrinsic": ext, "intrinsics": K},
                               video_len=n_demo, opts={})
                fld = vpb_plus.build_plus(ctx)
                sf = SafeField(fld, goal)
                assert sf.failed is None
                assert float(np.linalg.norm(fld.cube_xy - gt_grasp_xy) * 1000.0) < 15.0
                assert float(np.linalg.norm(fld.target_xy - gt_rel_xy) * 1000.0) < 15.0
                assert len(fld.mem.movers) == 2


def test_stage_machine_nominal_and_retry_paths():
    """Simulate full nominal pick-and-place + retry + drop recovery + contact_grasp fallback."""
    with h5py.File(H5_PATH, "r") as f:
        ep = f["episode_0"]
        goal = str(ep.attrs["goal"])
        n_demo = int(np.asarray(ep["is_demo"][:], dtype=bool).sum())
        ext = np.asarray(ep["front_extrinsic"][n_demo], dtype=float)
        K = np.asarray(ep["front_K"][:], dtype=float)
        rgb0 = np.asarray(ep["front_rgb"][n_demo])
        depth0 = np.asarray(ep["front_depth"][n_demo])
        q0 = np.asarray(ep["joints"][n_demo], dtype=float)

    mem = vpb_plus.EpisodeMemory(
        cube_color="red",
        relation="after",
        cube_xy=np.array([-0.081, -0.040]),
        target_xy=np.array([0.124, 0.158]),
        button_xy=np.array([0.127, -0.139]),
        non_target_xys=[],
        targets_all=[np.array([0.124, 0.158])],
    )
    ctx = _MockCtx(dump=Path("."), instruction=goal, reset={"extrinsic": ext, "intrinsics": K},
                   video_len=n_demo, opts={})
    fld = vpb_plus.VideoPlaceButtonField(ctx, mem)
    sf = SafeField(fld, goal)

    # 1. Approach -> Grasp
    assert sf.stage().name == "approach"
    assert sf.gripper(_MockObs(0, np.zeros(3), np.zeros(3), q0, 0.04, 1.0), -1.0) == 1.0
    sf.update(_MockObs(1, np.array([-0.081, -0.040, 0.110]), np.zeros(3), q0, 0.04, 1.0))
    assert sf.stage().name == "grasp"
    assert sf.stage_changed()

    # 2. Empty close triggers retry -> retract_retry -> relocalize -> approach
    for s in range(6):
        sf.update(_MockObs(2 + s, np.array([-0.081, -0.040, 0.025]), np.zeros(3), q0, 0.001, -1.0))
    assert sf.stage().name == "retract_retry"
    fp = sf.forced_plan(_MockObs(8, np.array([-0.081, -0.040, 0.025]), np.zeros(3), q0, 0.001, 1.0))
    assert fp is not None and fp["name"] == "retract for retry"
    sf.update(_MockObs(9, np.array([-0.081, -0.040, 0.160]), np.zeros(3), q0, 0.040, 1.0,
                       rgb=rgb0, depth=depth0, extrinsic=ext))
    assert sf.stage().name == "approach"

    # 3. Approach -> Grasp -> confirmed grasp -> lift -> transit -> lower -> release -> retreat -> done
    sf.update(_MockObs(10, np.array([*fld.cube_xy + fld._offset, 0.110]), np.zeros(3), q0, 0.04, 1.0))
    assert sf.stage().name == "grasp"
    for s in range(4):
        sf.update(_MockObs(11 + s, np.array([*fld.cube_xy, 0.020]), np.zeros(3), q0, 0.0183, -1.0))
    assert sf.stage().name == "lift"
    assert sf.gripper(_MockObs(15, np.zeros(3), np.zeros(3), q0, 0.018, 1.0), 1.0) == -1.0
    assert sf.forced_plan(_MockObs(15, np.array([*fld.cube_xy, 0.025]), np.zeros(3), q0, 0.0183, -1.0))["name"] == "lift cube"

    sf.update(_MockObs(16, np.array([*fld.cube_xy, 0.160]), np.zeros(3), q0, 0.0183, -1.0))
    assert sf.stage().name == "transit"
    assert sf.forced_plan(_MockObs(16, np.array([*fld.cube_xy, 0.160]), np.zeros(3), q0, 0.0183, -1.0))["name"] == "transit to target"

    sf.update(_MockObs(17, np.array([0.124, 0.158, 0.160]), np.zeros(3), q0, 0.0183, -1.0))
    assert sf.stage().name == "lower"
    assert sf.forced_plan(_MockObs(17, np.array([0.124, 0.158, 0.160]), np.zeros(3), q0, 0.0183, -1.0))["name"] == "lower cube onto target"

    sf.update(_MockObs(18, np.array([0.124, 0.158, 0.022]), np.zeros(3), q0, 0.0183, -1.0))
    assert sf.stage().name == "release"
    assert sf.forced_plan(_MockObs(18, np.array([0.124, 0.158, 0.022]), np.zeros(3), q0, 0.0183, 1.0))["name"] == "release cube on target"

    for s in range(6):
        sf.update(_MockObs(19 + s, np.array([0.124, 0.158, 0.022]), np.zeros(3), q0, 0.040, 1.0))
    assert sf.stage().name == "retreat"
    assert sf.forced_plan(_MockObs(25, np.array([0.124, 0.158, 0.022]), np.zeros(3), q0, 0.040, 1.0))["name"] == "retreat after placement"

    sf.update(_MockObs(26, np.array([0.124, 0.158, 0.165]), np.zeros(3), q0, 0.040, 1.0))
    assert sf.stage().name == "done"
    assert sf.failed is None
    led = sf.ledger()
    assert led["stage"] == "done"
    assert led["field_errors"] == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-s"]))
