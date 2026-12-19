"""Offline verification suite for Tier 1 PickXtimes (0 simulator rollouts, 0 VLM calls)."""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from field import chunk_decision, correction_path
from tasks import plus_geo as geo
from tasks import registry, px_plus
from tasks.safe_field import SafeField

H5_PATH = Path("$ROBOMME_STD_DIR/tasks/t1_px/demos/record_dataset_PickXtimes.h5")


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
    log: object = None
    opts: dict = None


def _reset_dict_from_ep(ep, t: int = 0) -> dict:
    return {
        "rgb": np.asarray(ep["front_rgb"][t]),
        "wrist": np.asarray(ep["wrist_rgb"][t]),
        "depth": np.asarray(ep["front_depth"][t], dtype=np.float64),
        "extrinsic": np.asarray(ep["front_extrinsic"][t], dtype=float),
        "intrinsics": np.asarray(ep["front_K"][()], dtype=float),
        "joints": np.asarray(ep["joints"][t], dtype=float),
        "eef": np.asarray(ep["tcp"][t], dtype=float),
        "finger": float(ep["fingers"][t, 0]),
    }


def _obs_from_ep(ep, t: int, p_override=None, finger_override=None, cmd_override=None) -> DummyObs:
    tcp = np.asarray(ep["tcp"][t], dtype=float)
    p = np.asarray(p_override, dtype=float) if p_override is not None else tcp[:3]
    finger = float(finger_override) if finger_override is not None else float(ep["fingers"][t, 0])
    cmd = float(cmd_override) if cmd_override is not None else float(np.sign(ep["joint_action"][t, 7]) or 1.0)
    return DummyObs(
        step=int(t),
        p=p,
        rpy=tcp[3:6],
        q=np.asarray(ep["joints"][t], dtype=float),
        finger=finger,
        cmd_gripper=cmd,
        rgb=np.asarray(ep["front_rgb"][t]),
        wrist=np.asarray(ep["wrist_rgb"][t]),
        depth=np.asarray(ep["front_depth"][t], dtype=np.float64),
        extrinsic=np.asarray(ep["front_extrinsic"][t], dtype=float),
    )


def test_registry_pickxtimes():
    spec = registry.get("PickXtimes")
    assert spec.name == "PickXtimes"
    assert spec.build_plus == "tasks.px_plus:build_plus"
    assert spec.robot == "gripper"
    assert spec.opts.get("max_model_calls") == 0
    fn = registry.resolve(spec.build_plus)
    assert fn is px_plus.build_plus


@pytest.mark.parametrize(
    "text,exp_col,exp_n",
    [
        ("pick up the red cube and place it on the target, then press the button to stop", "red", 1),
        ("pick up the green cube and place it on the target, repeating this action two times, then press the button to stop", "green", 2),
        ("pick up the blue cube and place it on the target, repeating this action five times, then press the button to stop", "blue", 5),
        ("pick up the red cube and place it on the target, repeating this action 4 times, then press the button to stop", "red", 4),
        ("pick up the blue cube and place it on the target twice, then press the button", "blue", 2),
    ],
)
def test_parse_instruction_cases(text, exp_col, exp_n):
    col, n = px_plus.parse_instruction(text)
    assert (col, n) == (exp_col, exp_n)


def test_all_25_demos_perception_and_localization():
    assert H5_PATH.exists(), f"Missing H5 file: {H5_PATH}"
    cube_errs, target_errs, btn_errs, post_errs = [], [], [], []
    n_episodes = 0
    n_count_match = 0
    n_post_total = 0

    with h5py.File(H5_PATH, "r") as f:
        ep_names = sorted(f.keys(), key=lambda s: int(s.split("_")[1]))
        assert len(ep_names) == 25

        for name in ep_names:
            n_episodes += 1
            ep = f[name]
            goal = str(ep.attrs["goal"])
            is_demo = np.asarray(ep["is_demo"][()], dtype=bool)
            exec_start = int(np.argmax(~is_demo))

            ctx = DummyCtx(instruction=goal, reset=_reset_dict_from_ep(ep, exec_start))
            field_obj = px_plus.build_plus(ctx)

            # Verify stage, workspace, bumps, and chunk_decision work with 0 exceptions
            st = field_obj.stage()
            assert st.name == "approach_cube_0"
            p0 = np.asarray(ep["tcp"][exec_start, :3], dtype=float)
            path, _ = correction_path(st, p0, 16)
            dec = chunk_decision(st, p0, path)
            assert isinstance(dec["accept"], bool)

            # Extract expert action ground truth from trajectory (for offline evaluation only)
            tcp = np.asarray(ep["tcp"][exec_start:], dtype=float)
            cmd_g = np.asarray(ep["joint_action"][exec_start:, 7], dtype=float)
            fingers = np.asarray(ep["fingers"][exec_start:, 0], dtype=float)
            closes = [t for t in range(1, len(tcp)) if cmd_g[t - 1] > 0 and cmd_g[t] < 0]
            opens = [t for t in range(1, len(tcp)) if cmd_g[t - 1] < 0 and cmd_g[t] > 0]
            real_closes = [t for t in closes if float(np.min(fingers[t : min(len(tcp), t + 25)])) > 0.012]
            real_opens = [t for t in opens if tcp[t, 2] < 0.05]

            assert len(real_closes) == field_obj.repeats, f"{name}: parsed {field_obj.repeats} != {len(real_closes)}"
            n_count_match += 1

            first_grasp_xy = tcp[real_closes[0], :2]
            first_place_xy = tcp[real_opens[0], :2]
            last_c = closes[-1]
            press_t = last_c + int(np.argmin(tcp[last_c:, 2]))
            press_xy = tcp[press_t, :2]

            c_err = float(np.linalg.norm(field_obj.cube_xy - first_grasp_xy))
            t_err = float(np.linalg.norm(field_obj.target_xy - first_place_xy))
            b_err = float(np.linalg.norm(field_obj.button_xy - press_xy))
            cube_errs.append(c_err)
            target_errs.append(t_err)
            btn_errs.append(b_err)

            assert c_err < 0.015, f"{name}: cube err {c_err*100:.2f}cm >= 1.5cm"
            assert t_err < 0.015, f"{name}: target err {t_err*100:.2f}cm >= 1.5cm"
            assert b_err < 0.015, f"{name}: button err {b_err*100:.2f}cm >= 1.5cm"

            # Check post-place cube re-localization for multi-cycle demos
            if len(real_closes) >= 2:
                n_post_total += 1
                t_check = real_opens[0] + 25
                while t_check < real_closes[1] and tcp[t_check, 2] < 0.13:
                    t_check += 1
                obs_post = _obs_from_ep(ep, exec_start + t_check)
                ok_reloc = field_obj._relocalize_cube(obs_post, near_xy=field_obj.target_xy)
                assert ok_reloc, f"{name}: post-place re-localization failed"
                p_err = float(np.linalg.norm(field_obj.cube_xy - tcp[real_closes[1], :2]))
                post_errs.append(p_err)

    assert n_episodes == 25
    assert n_count_match == 25
    assert len(post_errs) == n_post_total
    print(
        f"\n25-demo offline metrics:\n"
        f"  Target/Count accuracy : {n_count_match}/25 (100%)\n"
        f"  Cube XY error         : mean={np.mean(cube_errs)*100:.2f} cm, max={np.max(cube_errs)*100:.2f} cm\n"
        f"  Target XY error       : mean={np.mean(target_errs)*100:.2f} cm, max={np.max(target_errs)*100:.2f} cm\n"
        f"  Button XY error       : mean={np.mean(btn_errs)*100:.2f} cm, max={np.max(btn_errs)*100:.2f} cm\n"
        f"  Post-place reloc      : {len(post_errs)}/{n_post_total}, mean={np.mean(post_errs)*100:.2f} cm, max={np.max(post_errs)*100:.2f} cm"
    )


def test_state_machine_full_cycle_and_retries():
    """Simulate a full 3-cycle episode including an empty-close retry, a hover timeout, and a lift drop."""
    with h5py.File(H5_PATH, "r") as f:
        ep = f["episode_0"]
        goal = "pick up the red cube and place it on the target, repeating this action three times, then press the button to stop"
        ctx = DummyCtx(instruction=goal, reset=_reset_dict_from_ep(ep, 0))
        inner = px_plus.build_plus(ctx)
        field_obj = SafeField(inner, goal)

        # Helper to step through forced_plan
        p = np.asarray(ep["tcp"][0, :3], dtype=float)
        finger = 0.04
        cmd_g = 1.0
        step = 0

        def make_obs(p_cur, f_cur, g_cur):
            nonlocal step
            step += 1
            return _obs_from_ep(ep, 0, p_override=p_cur, finger_override=f_cur, cmd_override=g_cur)

        def exec_forced(max_iters=20, stop_on_btn_press=True):
            nonlocal p, finger, cmd_g
            for _ in range(max_iters):
                if stop_on_btn_press and inner._btn_pressed_once:
                    return
                o = make_obs(p, finger, cmd_g)
                fp = field_obj.forced_plan(o)
                if fp is None:
                    return
                for pt, g in zip(fp["points"], fp["grippers"]):
                    p = np.asarray(pt, dtype=float)
                    cmd_g = float(g)
                    if g > 0:
                        finger = 0.04
                    elif inner.state in ("lift_cube", "carry_to_target", "place_cube"):
                        finger = 0.0183
                    else:
                        finger = 0.0
                    o = make_obs(p, finger, cmd_g)
                    field_obj.update(o)
                    if field_obj.stage_changed():
                        break

        # Cycle 0: approach -> grasp -> simulate empty_close -> retry -> grasp confirmed -> lift -> carry -> place -> retreat
        exec_forced()
        assert inner.state == "grasp_cube"

        # Simulate 8 empty-close steps
        for _ in range(8):
            field_obj.update(make_obs(p, 0.001, -1.0))
        assert inner.state == "approach_cube"
        assert inner.retry.count("cycle_0") == 1
        assert np.linalg.norm(inner._offset) > 0.0

        # Execute retry lift-and-open + re-approach
        exec_forced()
        assert inner.state == "grasp_cube"

        # Now simulate successful grasp (4 steps with held finger 0.0183)
        for _ in range(4):
            field_obj.update(make_obs(np.array([inner.cube_xy[0], inner.cube_xy[1], 0.020]), 0.0183, -1.0))
        assert inner.state == "lift_cube"
        assert field_obj.gripper(make_obs(p, 0.0183, 1.0), 1.0) == -1.0

        # Execute lift -> carry -> place -> retreat -> approach_cube (cycle 1)
        exec_forced()
        assert inner.completed_cycles == 1
        assert inner.state == "grasp_cube"

        # Cycle 1 & Cycle 2
        for exp_done in (2, 3):
            for _ in range(4):
                field_obj.update(make_obs(np.array([inner.cube_xy[0], inner.cube_xy[1], 0.021]), 0.0183, -1.0))
            assert inner.state == "lift_cube"
            exec_forced()
            assert inner.completed_cycles == exp_done

        # After 3rd placement + retreat, should transition to approach_button -> press_button
        assert inner.state == "press_button"
        assert inner._btn_pressed_once is True
        led = field_obj.ledger()
        assert led["completed_cycles"] == 3
        assert led["policy_fallback"] is None
        assert led["field_errors"] == []

        # Verify button-press retry triggers if episode does not terminate
        for _ in range(20):
            field_obj.update(make_obs(np.array([inner.button_xy[0], inner.button_xy[1], px_plus.HOVER_Z]), 0.0, -1.0))
            if inner.state == "approach_button":
                break
        assert inner.state == "approach_button"
        assert inner._btn_attempts == 1


def test_hover_timeout_and_lift_drop_recovery():
    with h5py.File(H5_PATH, "r") as f:
        ep = f["episode_0"]
        goal = str(ep.attrs["goal"])
        ctx = DummyCtx(instruction=goal, reset=_reset_dict_from_ep(ep, 0))
        inner = px_plus.build_plus(ctx)

        # Enter grasp_cube directly
        inner._set_state("grasp_cube")
        p = np.array([inner.cube_xy[0], inner.cube_xy[1], px_plus.HOVER_Z])
        for _ in range(95):
            inner.update(_obs_from_ep(ep, 0, p_override=p, finger_override=0.04, cmd_override=1.0))
        assert inner.state == "approach_cube"
        assert inner.retry.count("cycle_0") == 1

        # Simulate lift drop
        inner._set_state("lift_cube")
        for _ in range(5):
            inner.update(_obs_from_ep(ep, 0, p_override=np.array([inner.cube_xy[0], inner.cube_xy[1], 0.08]),
                                     finger_override=0.002, cmd_override=-1.0))
        assert inner.state == "approach_cube"
        assert inner.retry.count("cycle_0") == 2
