#!/usr/bin/env python3
"""Offline verification & unit test suite for MoveCube (Tier 1, 0 simulator rollouts)."""
from __future__ import annotations

import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

CODE_ROBOMME = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROBOMME))

from field import Stage, chunk_decision  # noqa: E402
from tasks import registry, mc_plus, plus_geo  # noqa: E402

H5_PATH = Path("$ROBOMME_STD_DIR/tasks/t1_mc/demos/record_dataset_MoveCube.h5")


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


def _make_dump_and_ctx(ep, tmpdir: Path):
    """Build a dump/ep0 directory matching plus_episode.write_layout_dump and a mock PlusContext."""
    is_demo = np.asarray(ep["is_demo"][()], dtype=bool)
    n_demo = int(is_demo.sum())
    dump = tmpdir / "dump" / "ep0"
    dump.mkdir(parents=True, exist_ok=True)

    # demo.npz has video frames + reset frame (n_demo + 1 frames)
    sl = slice(0, n_demo + 1)
    np.savez_compressed(
        dump / "demo.npz",
        rgb=np.asarray(ep["front_rgb"][sl]),
        depth=np.asarray(ep["front_depth"][sl]),
        eef=np.asarray(ep["tcp"][sl], dtype=float),
        gripper=np.asarray(ep["fingers"][sl], dtype=float),
        joints=np.asarray(ep["joints"][sl], dtype=float),
        src_index=np.arange(n_demo + 1),
    )

    reset_packet = {
        "rgb": np.asarray(ep["front_rgb"][n_demo]),
        "depth": np.asarray(ep["front_depth"][n_demo], dtype=float),
        "extrinsic": np.asarray(ep["front_extrinsic"][n_demo], dtype=float),
        "intrinsics": np.asarray(ep["front_K"][()], dtype=float),
        "joints": np.asarray(ep["joints"][n_demo], dtype=float),
        "eef": np.asarray(ep["tcp"][n_demo], dtype=float),
        "finger": float(ep["fingers"][n_demo, 0]),
    }

    fake_ep = SimpleNamespace(
        home_quat=np.asarray(ep["tcp_quaternion_wxyz"][n_demo], dtype=float).copy(),
        restore_orientation=True,
    )
    ctx = SimpleNamespace(
        task="MoveCube",
        spec=registry.get("MoveCube"),
        out=tmpdir,
        dump=dump,
        instruction=str(ep.attrs["goal"]),
        reset=reset_packet,
        episode=fake_ep,
        step_limit=1300,
        regions=[],
        video_len=n_demo,
        opts={"max_model_calls": 0},
        log=lambda msg: None,
        trace=lambda d: None,
        calls=[],
        max_calls=0,
    )
    return ctx, n_demo


def test_registry():
    spec = registry.get("MoveCube")
    assert spec.name == "MoveCube"
    assert spec.build_plus == "tasks.mc_plus:build_plus"
    assert spec.robot == "gripper"
    assert spec.opts.get("max_model_calls") == 0
    fn = registry.resolve(spec.build_plus)
    assert fn is mc_plus.build_plus


def test_yaw_quat_against_h5():
    with h5py.File(H5_PATH, "r") as f:
        ep = f["episode_0"]
        n_demo = int(np.asarray(ep["is_demo"][()], dtype=bool).sum())
        tcp = np.asarray(ep["tcp"][n_demo:], dtype=float)
        q_wxyz = np.asarray(ep["tcp_quaternion_wxyz"][n_demo:], dtype=float)
        q0 = q_wxyz[0]
        for idx in (30, 60, 120, 160):
            pred = mc_plus.yaw_quat(float(tcp[idx, 5]), q0)
            actual = q_wxyz[idx]
            if np.dot(pred, actual) < 0:
                pred = -pred
            assert np.linalg.norm(pred - actual) < 0.01


def test_all_25_demos_offline():
    """Verify 25/25 manner classification, < 1.5 cm 3D localization, and 0-exception field build."""
    assert H5_PATH.exists(), f"Missing H5 file: {H5_PATH}"
    pick_g_errs, pick_p_errs, push_e_errs, stick_g_errs, stick_e_errs = [], [], [], [], []
    manner_counts = {"pick": 0, "push": 0, "stick": 0}

    with h5py.File(H5_PATH, "r") as f:
        keys = sorted(f.keys(), key=lambda s: int(s.split("_")[1]))
        assert len(keys) == 25
        for k in keys:
            ep = f[k]
            with tempfile.TemporaryDirectory() as td:
                ctx, n_demo = _make_dump_and_ctx(ep, Path(td))
                field = mc_plus.build_plus(ctx)
                assert len(ctx.calls) == 0  # strictly 0 VLM calls

                # Ground truth manner from execution phase finger opening
                exec_fin = np.asarray(ep["fingers"][n_demo:], dtype=float)[:, 0]
                efmin = float(exec_fin.min())
                gt_mode = "push" if efmin < 0.0045 else ("stick" if efmin < 0.0135 else "pick")
                assert field.manner == gt_mode, f"{k}: predicted {field.manner}, expected {gt_mode}"
                assert field.manner_info["primary"] == gt_mode
                assert field.manner_info["secondary"] == gt_mode
                manner_counts[gt_mode] += 1

                # Verify localization against expert execution actions (< 15 mm)
                tcp = np.asarray(ep["tcp"][n_demo:], dtype=float)
                gcmd = np.asarray(ep["joint_action"][n_demo:], dtype=float)[:, 7]
                cl_idx = np.where(gcmd < 0)[0]
                t_cl, t_end = int(cl_idx[0]), int(cl_idx[-1])

                if gt_mode == "pick":
                    err_g = float(np.linalg.norm(field.cube_xy - tcp[t_cl, :2]) * 1000.0)
                    err_p = float(np.linalg.norm(field.target_xy - tcp[t_end, :2]) * 1000.0)
                    pick_g_errs.append(err_g)
                    pick_p_errs.append(err_p)
                    assert err_g < 15.0, f"{k} pick grasp err {err_g:.2f} mm"
                    assert err_p < 15.0, f"{k} pick place err {err_p:.2f} mm"
                elif gt_mode == "push":
                    pg = mc_plus.compute_push_geometry(field.cube_xy, field.target_xy)
                    err_e = float(np.linalg.norm(pg["p_end"] - tcp[t_end, :2]) * 1000.0)
                    push_e_errs.append(err_e)
                    assert err_e < 15.0, f"{k} push end err {err_e:.2f} mm"
                else:
                    err_g = float(np.linalg.norm(field.stick_grasp_xy - tcp[t_cl, :2]) * 1000.0)
                    sg = mc_plus.compute_stick_push_geometry(field.cube_xy, field.target_xy)
                    err_e = float(np.linalg.norm(sg["tcp_end"] - tcp[t_end, :2]) * 1000.0)
                    stick_g_errs.append(err_g)
                    stick_e_errs.append(err_e)
                    assert err_g < 15.0, f"{k} stick grasp err {err_g:.2f} mm"
                    assert err_e < 15.0, f"{k} stick end err {err_e:.2f} mm"

                # Verify stage, workspace, bumps, forced_plan, and ledger construction
                st = field.stage()
                assert isinstance(st, Stage)
                assert field.stage_changed() is True
                assert field.stage_changed() is False
                o0 = DummyObs(
                    step=0,
                    p=np.asarray(ep["tcp"][n_demo, :3], dtype=float),
                    rpy=np.asarray(ep["tcp"][n_demo, 3:6], dtype=float),
                    q=np.asarray(ep["joints"][n_demo], dtype=float),
                    finger=float(ep["fingers"][n_demo, 0]),
                    cmd_gripper=1.0,
                    rgb=np.asarray(ep["front_rgb"][n_demo]),
                    wrist=np.asarray(ep["wrist_rgb"][n_demo]),
                    depth=np.asarray(ep["front_depth"][n_demo], dtype=float),
                    extrinsic=np.asarray(ep["front_extrinsic"][n_demo], dtype=float),
                )
                fp = field.forced_plan(o0)
                assert fp is not None and len(fp["points"]) == len(fp["grippers"]) and len(fp["points"]) > 0
                dec = chunk_decision(st, o0.p, fp["points"][: min(16, len(fp["points"]))])
                assert "accept" in dec
                led = field.ledger()
                assert led["manner"] == gt_mode

    assert manner_counts == {"pick": 6, "push": 9, "stick": 10}
    print(f"\n25/25 MoveCube offline metrics:")
    print(f"  pick  grasp err: mean={np.mean(pick_g_errs):.2f}mm max={np.max(pick_g_errs):.2f}mm (n={len(pick_g_errs)})")
    print(f"  pick  place err: mean={np.mean(pick_p_errs):.2f}mm max={np.max(pick_p_errs):.2f}mm (n={len(pick_p_errs)})")
    print(f"  push  end   err: mean={np.mean(push_e_errs):.2f}mm max={np.max(push_e_errs):.2f}mm (n={len(push_e_errs)})")
    print(f"  stick grasp err: mean={np.mean(stick_g_errs):.2f}mm max={np.max(stick_g_errs):.2f}mm (n={len(stick_g_errs)})")
    print(f"  stick end   err: mean={np.mean(stick_e_errs):.2f}mm max={np.max(stick_e_errs):.2f}mm (n={len(stick_e_errs)})")


def _make_obs(ep, n_demo, p, finger=0.04, cmd_gripper=1.0, rpy=(np.pi, 0.0, 0.0), step=1):
    return DummyObs(
        step=step,
        p=np.asarray(p, dtype=float),
        rpy=np.asarray(rpy, dtype=float),
        q=np.asarray(ep["joints"][n_demo], dtype=float),
        finger=float(finger),
        cmd_gripper=float(cmd_gripper),
        rgb=np.asarray(ep["front_rgb"][n_demo]),
        wrist=np.asarray(ep["wrist_rgb"][n_demo]),
        depth=np.asarray(ep["front_depth"][n_demo], dtype=float),
        extrinsic=np.asarray(ep["front_extrinsic"][n_demo], dtype=float),
    )


def test_pick_state_machine_and_retries():
    with h5py.File(H5_PATH, "r") as f, tempfile.TemporaryDirectory() as td:
        ep = f["episode_14"]
        ctx, n_demo = _make_dump_and_ctx(ep, Path(td))
        field = mc_plus.build_plus(ctx)
        assert field.manner == "pick"
        assert field.stage().name == "pick_approach"

        # Arrive above cube -> pick_grasp
        ev = field.update(_make_obs(ep, n_demo, [field.cube_xy[0], field.cube_xy[1], 0.14]))
        assert ev and field.stage().name == "pick_grasp"
        assert field.stage_changed() is True

        # Empty close 6 steps -> retry 1 (back to pick_approach with policy)
        for s in range(6):
            ev = field.update(_make_obs(ep, n_demo, [field.cube_xy[0], field.cube_xy[1], 0.02], finger=0.001, cmd_gripper=-1.0, step=s))
        assert ev and field.stage().name == "pick_approach"
        assert field._force_contact_grasp is False

        # Arrive again -> empty close 6 steps -> retry 2 switches to forced contact grasp
        field.update(_make_obs(ep, n_demo, [field.cube_xy[0] + field._grasp_offset[0], field.cube_xy[1] + field._grasp_offset[1], 0.14]))
        assert field.stage().name == "pick_grasp"
        for s in range(6):
            ev = field.update(_make_obs(ep, n_demo, [field.cube_xy[0], field.cube_xy[1], 0.02], finger=0.001, cmd_gripper=-1.0, step=s))
        assert ev and field.stage().name == "pick_approach"
        assert field._force_contact_grasp is True

        # Arrive -> forced contact plan issued -> grasp succeeds -> lift -> transit -> place
        field.update(_make_obs(ep, n_demo, [field.cube_xy[0], field.cube_xy[1], 0.14]))
        assert field.stage().name == "pick_grasp"
        fp = field.forced_plan(_make_obs(ep, n_demo, [field.cube_xy[0], field.cube_xy[1], 0.14]))
        assert fp is not None and "contact" in fp["name"]
        for s in range(4):
            ev = field.update(_make_obs(ep, n_demo, [field.cube_xy[0], field.cube_xy[1], 0.02], finger=0.018, cmd_gripper=-1.0, step=s))
        assert ev and field.stage().name == "pick_lift"
        assert field.gripper(_make_obs(ep, n_demo, [0, 0, 0.1]), 1.0) == -1.0

        # Lift -> transit -> place
        ev = field.update(_make_obs(ep, n_demo, [field.cube_xy[0], field.cube_xy[1], 0.15], finger=0.018, cmd_gripper=-1.0))
        assert ev and field.stage().name == "pick_transit"
        ev = field.update(_make_obs(ep, n_demo, [field.target_xy[0], field.target_xy[1], 0.15], finger=0.018, cmd_gripper=-1.0))
        assert ev and field.stage().name == "pick_place"


def test_push_state_machine():
    with h5py.File(H5_PATH, "r") as f, tempfile.TemporaryDirectory() as td:
        ep = f["episode_3"]
        ctx, n_demo = _make_dump_and_ctx(ep, Path(td))
        field = mc_plus.build_plus(ctx)
        assert field.manner == "push"
        assert field.stage().name == "push_approach"

        pg = mc_plus.compute_push_geometry(field.cube_xy, field.target_xy)
        ev = field.update(_make_obs(ep, n_demo, [pg["p_pre"][0], pg["p_pre"][1], 0.020], finger=0.000, cmd_gripper=-1.0))
        assert ev and field.stage().name == "push_stroke"

        fp = field.forced_plan(_make_obs(ep, n_demo, [pg["p_pre"][0], pg["p_pre"][1], 0.020], finger=0.000, cmd_gripper=-1.0))
        assert fp is not None
        # Verify gripper opens at end of push stroke and is NOT overridden by gripper()
        assert fp["grippers"][0] == -1.0 and fp["grippers"][-1] == 1.0
        assert field.gripper(_make_obs(ep, n_demo, [pg["p_end"][0], pg["p_end"][1], 0.020]), 1.0) == 1.0

        ev = field.update(_make_obs(ep, n_demo, [pg["p_end"][0], pg["p_end"][1], 0.020], finger=0.038, cmd_gripper=1.0))
        assert ev and field.stage().name == "push_check"


def test_stick_state_machine():
    with h5py.File(H5_PATH, "r") as f, tempfile.TemporaryDirectory() as td:
        ep = f["episode_0"]
        ctx, n_demo = _make_dump_and_ctx(ep, Path(td))
        field = mc_plus.build_plus(ctx)
        assert field.manner == "stick"
        assert field.stage().name == "stick_approach"

        # Approach -> grasp
        ev = field.update(_make_obs(ep, n_demo, [field.stick_grasp_xy[0], field.stick_grasp_xy[1], 0.14]))
        assert ev and field.stage().name == "stick_grasp"

        # Grasp stick (finger = 0.009) -> lift
        for s in range(4):
            ev = field.update(_make_obs(ep, n_demo, [field.stick_grasp_xy[0], field.stick_grasp_xy[1], 0.012],
                                        finger=0.009, cmd_gripper=-1.0, rpy=(-np.pi, 0.0, field.stick_grasp_yaw), step=s))
        assert ev and field.stage().name == "stick_lift"

        # Lift -> position
        ev = field.update(_make_obs(ep, n_demo, [field.stick_grasp_xy[0], field.stick_grasp_xy[1], 0.20], finger=0.009, cmd_gripper=-1.0))
        assert ev and field.stage().name == "stick_position"

        # Position -> push
        sg = mc_plus.compute_stick_push_geometry(field.cube_xy, field.target_xy, field._stick_arm_len)
        fp_pos = field.forced_plan(_make_obs(ep, n_demo, [field.stick_grasp_xy[0], field.stick_grasp_xy[1], 0.20], finger=0.009, cmd_gripper=-1.0))
        assert fp_pos is not None and len(fp_pos["points"]) > 10
        ev = field.update(_make_obs(ep, n_demo, [sg["tcp_start"][0], sg["tcp_start"][1], 0.020], finger=0.009, cmd_gripper=-1.0))
        assert ev and field.stage().name == "stick_push"

        # Push opens gripper at end and is not overridden
        fp_push = field.forced_plan(_make_obs(ep, n_demo, [sg["tcp_start"][0], sg["tcp_start"][1], 0.020], finger=0.009, cmd_gripper=-1.0))
        assert fp_push["grippers"][0] == -1.0 and fp_push["grippers"][-1] == 1.0
        assert field.gripper(_make_obs(ep, n_demo, [sg["tcp_end"][0], sg["tcp_end"][1], 0.020]), 1.0) == 1.0
        ev = field.update(_make_obs(ep, n_demo, [sg["tcp_end"][0], sg["tcp_end"][1], 0.020], finger=0.038, cmd_gripper=1.0))
        assert ev and field.stage().name == "stick_check"


if __name__ == "__main__":
    raise SystemExit(pytest.main(["-s", __file__]))
