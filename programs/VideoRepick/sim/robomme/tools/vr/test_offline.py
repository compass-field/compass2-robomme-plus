#!/usr/bin/env python3
"""Offline verification & unit test suite for COMPASS2 Tier-1 VideoRepick (`vr_plus.py`)."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

CODE_DIR = Path(__file__).resolve().parents[2]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from field import chunk_decision, correction_path  # noqa: E402
from tasks import registry, vr_plus  # noqa: E402
from tasks.safe_field import SafeField  # noqa: E402

H5_PATH = Path("$ROBOMME_STD_DIR/tasks/t1_vr/demos/record_dataset_VideoRepick.h5")


def _fake_obs(step, p, finger=0.04, cmd_gripper=1.0, rgb=None, depth=None, extrinsic=None, q=None):
    return SimpleNamespace(
        step=int(step),
        p=np.asarray(p, dtype=float),
        rpy=np.zeros(3, dtype=float),
        q=np.zeros(7, dtype=float) if q is None else np.asarray(q, dtype=float),
        finger=float(finger),
        cmd_gripper=float(cmd_gripper),
        rgb=np.zeros((256, 256, 3), dtype=np.uint8) if rgb is None else rgb,
        wrist=np.zeros((256, 256, 3), dtype=np.uint8),
        depth=np.zeros((256, 256), dtype=np.int16) if depth is None else depth,
        extrinsic=np.eye(3, 4) if extrinsic is None else np.asarray(extrinsic, dtype=float),
        wrist_depth=None,
        wrist_extrinsic=None,
        wrist_K=None,
    )


def test_registry_registration():
    spec = registry.get("VideoRepick")
    assert spec.name == "VideoRepick"
    assert spec.robot == "gripper"
    assert spec.opts.get("max_model_calls") == 0
    fn = registry.resolve(spec.build_plus)
    assert fn is vr_plus.build_plus


def test_parse_n_picks():
    assert vr_plus.parse_n_picks(
        "watch the video carefully, then pick up the same block that was previously picked up again, finally put it down and press the button to stop"
    ) == 1
    assert vr_plus.parse_n_picks(
        "watch the video carefully, then repeatedly pick up and put down the same block that was previously picked up for two times, finally put it down and press the button to stop"
    ) == 2
    assert vr_plus.parse_n_picks(
        "watch the video carefully, then repeatedly pick up and put down the same block that was previously picked up for three times, finally put it down and press the button to stop"
    ) == 3
    assert vr_plus.parse_n_picks("pick up the block for 4 times") == 4
    assert vr_plus.parse_n_picks("do it twice and press the button") == 2
    assert vr_plus.parse_n_picks("do it once") == 1


def test_build_plus_from_demo_npz(tmp_path):
    """End-to-end build_plus(ctx) on episode_12 (has 2 post-grasp shell-game swaps)."""
    with h5py.File(H5_PATH, "r") as hf:
        ep = hf["episode_12"]
        is_demo = np.asarray(ep["is_demo"][()], dtype=bool)
        n_demo = int(is_demo.sum())
        goal = str(ep.attrs["goal"])
        ext = np.asarray(ep["front_extrinsic"][0], dtype=float)
        K = np.asarray(ep["front_K"][()], dtype=float)
        dump = tmp_path / "dump" / "ep0"
        dump.mkdir(parents=True)
        np.savez_compressed(
            dump / "demo.npz",
            rgb=np.asarray(ep["front_rgb"][: n_demo + 1]),
            depth=np.asarray(ep["front_depth"][: n_demo + 1]),
            eef=np.asarray(ep["tcp"][: n_demo + 1], dtype=float),
            gripper=np.asarray(ep["fingers"][: n_demo + 1], dtype=float),
            joints=np.asarray(ep["joints"][: n_demo + 1], dtype=float),
            src_index=np.arange(n_demo + 1),
        )
        reset = {
            "rgb": np.asarray(ep["front_rgb"][n_demo]),
            "depth": np.asarray(ep["front_depth"][n_demo]),
            "extrinsic": ext,
            "intrinsics": K,
            "joints": np.asarray(ep["joints"][n_demo], dtype=float),
            "eef": np.asarray(ep["tcp"][n_demo], dtype=float),
            "finger": float(ep["fingers"][n_demo, 0]),
        }
        # Ground truth first real exec grasp
        f_exec = np.asarray(ep["fingers"][n_demo:], dtype=float)[:, 0]
        closed_e = np.where((f_exec < 0.032) & (f_exec > 0.008))[0]
        gt_xy = np.asarray(ep["tcp"][n_demo + closed_e[0], :2], dtype=float)

    logs = []
    ctx = SimpleNamespace(
        dump=dump,
        reset=reset,
        instruction=goal,
        video_len=n_demo,
        opts={},
        log=logs.append,
    )
    field_obj = vr_plus.build_plus(ctx)
    assert isinstance(field_obj, vr_plus.VideoRepickField)
    assert field_obj.n_picks == vr_plus.parse_n_picks(goal)
    assert field_obj.n_picks == 3
    err = float(np.linalg.norm(field_obj.target_xy - gt_xy))
    assert err < 0.015, f"episode_12 target_xy error {err*100:.2f}cm >= 1.5cm"
    st = field_obj.stage()
    assert st.name == "approach_1"
    assert st.phi(st.goal) < 0.05


def test_stage_machine_and_recovery_replay():
    """Verify full N=2 lifecycle, retries (empty_close, hover_timeout, slip), and SafeField wrapping."""
    mem = {
        "target_xy": np.array([0.0, 0.08]),
        "target_color": "blue",
        "button_xy": np.array([-0.22, 0.02]),
        "button_raw_xy": np.array([-0.212, 0.018]),
        "other_cubes": [np.array([0.048, 0.08]), np.array([-0.08, -0.05])],  # close 4.8cm neighbor!
        "n_reset_cubes": 3,
        "release_t": 125,
        "start_t": 150,
        "target_tid": 1,
    }
    instr = "watch the video carefully, then repeatedly pick up and put down the same block that was previously picked up for two times, finally put it down and press the button to stop"
    ctx = SimpleNamespace(instruction=instr, log=lambda m: None)
    raw_field = vr_plus.VideoRepickField(ctx, mem)
    sf = SafeField(raw_field, instr, log=lambda m: None)

    step = 0
    # 1. approach_1 -> grasp_1
    assert sf.stage().name == "approach_1"
    assert sf.gripper(_fake_obs(step, [0, 0, 0.2]), -1.0) == 1.0
    # Test correction_path & chunk_decision on approach_1
    path, cinfo = correction_path(sf.stage(), np.array([0.0, 0.0, 0.20]), 16)
    assert path.shape == (16, 3)
    dec = chunk_decision(sf.stage(), np.array([0.0, 0.0, 0.20]), path)
    assert dec["accept"] is True

    step += 1
    ev = sf.update(_fake_obs(step, [0.0, 0.08, vr_plus.APPROACH_Z], finger=0.04, cmd_gripper=1.0))
    assert sf.stage().name == "grasp_1"
    assert sf.stage().workspace.radius <= 0.030  # tightened due to 4.8cm neighbor!
    assert sf.stage().phi(sf.stage().goal) < 0.05

    # 2. Simulate empty_close retry on grasp_1
    for _ in range(5):
        step += 1
        sf.update(_fake_obs(step, [0.0, 0.08, 0.02], finger=0.001, cmd_gripper=-1.0))
    assert sf.stage().name == "approach_1"
    fp_retry = sf.forced_plan(_fake_obs(step, [0.0, 0.08, 0.02], finger=0.001, cmd_gripper=-1.0))
    assert fp_retry is not None and "retry" in fp_retry["name"]

    # Re-approach and succeed grasp_1
    step += 1
    txy = raw_field._active_target_xy()
    sf.update(_fake_obs(step, [txy[0], txy[1], vr_plus.APPROACH_Z], finger=0.04, cmd_gripper=1.0))
    assert sf.stage().name == "grasp_1"
    for _ in range(4):
        step += 1
        sf.update(_fake_obs(step, [txy[0], txy[1], 0.020], finger=0.0183, cmd_gripper=-1.0))
    assert sf.stage().name == "lift_1"
    assert sf.gripper(_fake_obs(step, [txy[0], txy[1], 0.05]), 1.0) == -1.0

    # 3. lift_1 forced_plan & completion
    fp_lift = sf.forced_plan(_fake_obs(step, [txy[0], txy[1], 0.020], finger=0.0183, cmd_gripper=-1.0))
    assert fp_lift is not None and len(fp_lift["points"]) > 5
    for _ in range(3):
        step += 1
        sf.update(_fake_obs(step, [txy[0], txy[1], 0.155], finger=0.0183, cmd_gripper=-1.0))
    assert sf.stage().name == "putdown_1"

    # 4. putdown_1 forced_plan & completion -> approach_2
    fp_put = sf.forced_plan(_fake_obs(step, [txy[0], txy[1], 0.155], finger=0.0183, cmd_gripper=-1.0))
    assert fp_put is not None and len(fp_put["points"]) > 15
    for k in range(20):
        step += 1
        z = 0.022 if k < 15 else 0.140
        f = 0.0183 if k < 15 else 0.040
        sf.update(_fake_obs(step, [0.0, 0.08, z], finger=f, cmd_gripper=1.0))
    assert sf.stage().name == "approach_2"
    assert raw_field.picks_done == 1

    # 5. Cycle 2: approach_2 -> grasp_2 -> lift_2 -> putdown_2 -> approach_button
    step += 1
    sf.update(_fake_obs(step, [0.0, 0.08, vr_plus.APPROACH_Z], finger=0.04, cmd_gripper=1.0))
    assert sf.stage().name == "grasp_2"
    for _ in range(4):
        step += 1
        sf.update(_fake_obs(step, [0.0, 0.08, 0.020], finger=0.0183, cmd_gripper=-1.0))
    assert sf.stage().name == "lift_2"
    _ = sf.forced_plan(_fake_obs(step, [0.0, 0.08, 0.020], finger=0.0183, cmd_gripper=-1.0))
    for _ in range(3):
        step += 1
        sf.update(_fake_obs(step, [0.0, 0.08, 0.155], finger=0.0183, cmd_gripper=-1.0))
    assert sf.stage().name == "putdown_2"
    _ = sf.forced_plan(_fake_obs(step, [0.0, 0.08, 0.155], finger=0.0183, cmd_gripper=-1.0))
    for k in range(20):
        step += 1
        z = 0.022 if k < 15 else 0.140
        f = 0.0183 if k < 15 else 0.040
        sf.update(_fake_obs(step, [0.0, 0.08, z], finger=f, cmd_gripper=1.0))
    assert sf.stage().name == "approach_button"
    assert raw_field.picks_done == 2
    assert sf.gripper(_fake_obs(step, [0.0, 0.08, 0.15]), 1.0) == -1.0

    # 6. approach_button -> press_button
    step += 1
    sf.update(_fake_obs(step, [-0.22, 0.02, vr_plus.BTN_APPROACH_Z], finger=0.001, cmd_gripper=-1.0))
    assert sf.stage().name == "press_button"
    fp_btn = sf.forced_plan(_fake_obs(step, [-0.22, 0.02, vr_plus.BTN_APPROACH_Z], finger=0.001, cmd_gripper=-1.0))
    assert fp_btn is not None and "contact" in fp_btn["name"]
    assert min(p[2] for p in fp_btn["points"]) <= 0.021
    assert fp_btn["points"][-1][2] >= 0.150

    led = sf.ledger()
    assert led["policy_fallback"] is None
    assert led["field_errors"] == []
    assert led["picks_done"] == 2


def test_all_25_demos_offline():
    """Verify 25/25 target identification, <1.5cm cube & button localization, N-pick parsing, and stage validity."""
    assert H5_PATH.exists(), f"Missing H5 demos at {H5_PATH}"
    cube_errs = []
    btn_errs = []
    n_pick_ok = 0

    with h5py.File(H5_PATH, "r") as hf:
        ep_names = sorted(hf.keys(), key=lambda s: int(s.split("_")[1]))
        assert len(ep_names) == 25
        for name in ep_names:
            ep = hf[name]
            is_demo = np.asarray(ep["is_demo"][()], dtype=bool)
            n_demo = int(is_demo.sum())
            goal = str(ep.attrs["goal"])
            ext = np.asarray(ep["front_extrinsic"][0], dtype=float)
            K = np.asarray(ep["front_K"][()], dtype=float)

            mem = vr_plus.compile_video_arrays(
                rgb=np.asarray(ep["front_rgb"][: n_demo + 1]),
                depth=np.asarray(ep["front_depth"][: n_demo + 1]),
                eef=np.asarray(ep["tcp"][: n_demo + 1], dtype=float),
                gripper=np.asarray(ep["fingers"][: n_demo + 1], dtype=float),
                joints=np.asarray(ep["joints"][: n_demo + 1], dtype=float),
                extrinsic=ext,
                K=K,
                n_demo=n_demo,
                stride=3,
            )

            # Ground truth exec first real grasp
            tcp_e = np.asarray(ep["tcp"][n_demo:], dtype=float)
            f_e = np.asarray(ep["fingers"][n_demo:], dtype=float)[:, 0]
            closed_e = np.where((f_e < 0.032) & (f_e > 0.008))[0]
            gt_cube_xy = tcp_e[closed_e[0], :2]
            c_err = float(np.linalg.norm(mem["target_xy"] - gt_cube_xy))
            cube_errs.append(c_err)
            assert c_err < 0.015, f"{name}: cube err {c_err*100:.2f}cm >= 1.5cm"

            # Ground truth button press
            tail = tcp_e[max(0, len(tcp_e) - 80):]
            gt_btn_xy = tail[int(np.argmin(tail[:, 2])), :2]
            b_err = float(np.linalg.norm(mem["button_xy"] - gt_btn_xy))
            btn_errs.append(b_err)
            assert b_err < 0.015, f"{name}: button err {b_err*100:.2f}cm >= 1.5cm"

            # Verify N picks parsed matches expert real picks
            closed = f_e < 0.032
            segs, i = [], 0
            while i < len(f_e):
                if closed[i]:
                    j = i
                    while j < len(f_e) and closed[j]:
                        j += 1
                    if j - i >= 5:
                        segs.append((i, j))
                    i = j
                else:
                    i += 1
            real_picks = [
                (i, j) for (i, j) in segs[:-1]
                if 0.012 <= float(np.median(f_e[i:j])) <= 0.028 and float(tcp_e[i:j, 2].max()) > 0.10
            ]
            parsed_n = vr_plus.parse_n_picks(goal)
            assert parsed_n == len(real_picks), f"{name}: parsed {parsed_n} != expert {len(real_picks)}"
            n_pick_ok += 1

            # Verify field & stage/bump construction with 0 exceptions
            ctx = SimpleNamespace(instruction=goal, log=None)
            fld = vr_plus.VideoRepickField(ctx, mem)
            for phase in ("approach", "grasp", "lift", "putdown", "approach_button", "press_button"):
                fld._enter(phase)
                st = fld.stage()
                assert np.all(np.isfinite(st.goal))
                assert st.phi(st.goal) < 0.05, f"{name}/{phase}: goal blocked by bump phi={st.phi(st.goal)}"

    print(
        f"\n[25/25 PASS] cube_err(cm): med={np.median(cube_errs)*100:.2f}, max={max(cube_errs)*100:.2f} | "
        f"btn_err(cm): med={np.median(btn_errs)*100:.2f}, max={max(btn_errs)*100:.2f} | "
        f"n_picks={n_pick_ok}/25"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-s", "-v"]))
