#!/usr/bin/env python3
"""Offline unit and 25-demo replay verification suite for StopCube (Tier 1)."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
ROBOMME_DIR = HERE.parents[1]
if str(ROBOMME_DIR) not in sys.path:
    sys.path.insert(0, str(ROBOMME_DIR))

from field import chunk_decision, correction_path  # noqa: E402
from tasks import registry, sc_plus  # noqa: E402
from tasks.safe_field import SafeField  # noqa: E402

DEFAULT_H5 = Path("$ROBOMME_STD_DIR/tasks/t1_sc/demos/record_dataset_StopCube.h5")


def _make_obs(step: int, p: np.ndarray, finger: float, ep, t: int):
    return SimpleNamespace(
        step=int(step),
        p=np.asarray(p, dtype=float),
        rpy=np.zeros(3, dtype=float),
        q=np.asarray(ep["joints"][t], dtype=float),
        finger=float(finger),
        cmd_gripper=-1.0,
        rgb=np.asarray(ep["front_rgb"][t]),
        wrist=np.asarray(ep["wrist_rgb"][t]),
        depth=np.asarray(ep["front_depth"][t]),
        extrinsic=np.asarray(ep["front_extrinsic"][t], dtype=float),
        wrist_depth=np.asarray(ep["wrist_depth"][t]),
        wrist_extrinsic=np.asarray(ep["wrist_extrinsic"][t], dtype=float),
        wrist_K=np.asarray(ep["wrist_K"][()], dtype=float),
    )


def _make_ctx(ep, goal: str):
    reset = {
        "rgb": np.asarray(ep["front_rgb"][0]),
        "depth": np.asarray(ep["front_depth"][0]),
        "extrinsic": np.asarray(ep["front_extrinsic"][0], dtype=float),
        "intrinsics": np.asarray(ep["front_K"][()], dtype=float),
        "joints": np.asarray(ep["joints"][0], dtype=float),
        "eef": np.asarray(ep["tcp"][0], dtype=float),
        "finger": float(ep["fingers"][0, 0]),
    }
    return SimpleNamespace(
        task="StopCube",
        spec=sc_plus.SPEC,
        instruction=goal,
        reset=reset,
        step_limit=1300,
        opts={"max_model_calls": 0},
        log=None,
        trace=None,
        calls=[],
    )


def test_registry_registration():
    spec = registry.get("StopCube")
    assert spec.name == "StopCube"
    assert spec.robot == "gripper"
    assert spec.opts.get("max_model_calls") == 0
    fn = registry.resolve(spec.build_plus)
    assert fn is sc_plus.build_plus


def test_parse_target_count():
    cases = [
        ("press the button to stop the cube just as it reaches the target for the first time", 1),
        ("press the button to stop the cube just as it reaches the target for the second time", 2),
        ("press the button to stop the cube just as it reaches the target for the third time", 3),
        ("press the button to stop the cube just as it reaches the target for the fourth time", 4),
        ("press the button to stop the cube just as it reaches the target for the fifth time", 5),
        ("stop it when it reaches the target for the 6th time", 6),
        ("press once", 1),
        ("press twice", 2),
    ]
    for text, expected in cases:
        assert sc_plus.parse_target_count(text) == expected, f"Failed on {text!r}"


def test_all_25_demos_offline_replay():
    assert DEFAULT_H5.exists(), f"Missing H5 file: {DEFAULT_H5}"
    btn_errs_cm = []
    stop_dists_cm = []
    timing_errs = []
    exact_crossing_hits = 0

    with h5py.File(DEFAULT_H5, "r") as f:
        names = sorted(f.keys(), key=lambda s: int(s.split("_")[1]))
        assert len(names) == 25

        for name in names:
            ep = f[name]
            goal = str(ep.attrs["goal"])
            T = ep["front_rgb"].shape[0]
            tcp_demo = np.asarray(ep["tcp"][:], dtype=float)
            z_min_idx = int(np.argmin(tcp_demo[:, 2]))
            press_xy_demo = tcp_demo[z_min_idx, :2]

            ctx = _make_ctx(ep, goal)
            field_obj = sc_plus.build_plus(ctx)
            safe = SafeField(field_obj, goal, log=None)

            # 1. Button localization accuracy vs expert press_xy
            btn_err = float(np.linalg.norm(field_obj.btn_xy - press_xy_demo)) * 100.0
            btn_errs_cm.append(btn_err)
            assert btn_err < 1.5, f"{name}: button XY error {btn_err:.2f} cm >= 1.5 cm"

            # 2. Check Stage / Workspace / Bump / chunk_decision / correction_path
            st0 = safe.stage()
            dec = chunk_decision(st0, tcp_demo[0, :3], np.repeat(st0.goal[None], 4, axis=0))
            assert isinstance(dec["accept"], bool)
            cpath, _ = correction_path(st0, tcp_demo[0, :3], 8)
            assert cpath.shape == (8, 3)

            # 3. Kinematic closed-loop replay over the real H5 depth frames
            p_sim = tcp_demo[0, :3].copy()
            finger_sim = float(ep["fingers"][0, 0])
            plan_pts = []

            # Precompute true cube signed positions on the demo frames up to z_min_idx
            true_s = {}
            for t in range(min(T, z_min_idx + 8)):
                if not plan_pts:
                    o_pre = _make_obs(t, p_sim, finger_sim, ep, t)
                    fp = safe.forced_plan(o_pre)
                    assert fp is not None and len(fp["points"]) >= 1
                    plan_pts = [np.asarray(pt, dtype=float) for pt in fp["points"]]
                nxt_p = plan_pts.pop(0)
                # Simple first-order PD lag simulation (matches measured ~1.3 step lag)
                p_sim = 0.25 * p_sim + 0.75 * nxt_p
                finger_sim = max(0.0, finger_sim - 0.005)

                o = _make_obs(t, p_sim, finger_sim, ep, t)
                safe.update(o)
                true_s[t] = field_obj.tracker.s
                if safe.stage_changed():
                    plan_pts.clear()

            assert safe.failed is None, f"{name}: SafeField caught error: {safe.failed}"
            assert field_obj.trigger_step is not None, f"{name}: field never triggered press!"
            assert field_obj.press_attempts == 1, f"{name}: unexpected press_attempts={field_obj.press_attempts}"

            # Predicted button activation step (~3.5-4 steps after trigger from Z_HOVER)
            t_act = field_obj.trigger_step + 4
            # Infer true N-th crossing step from the first observed crossing H (since crossing k is at (2k-1)*H)
            # Every demo has N >= 2, so crossing_steps[0] is the unperturbed first crossing near H.
            H_est = round(field_obj.tracker.crossing_steps[0] / 5.0) * 5
            t_true_N = (2 * field_obj.target_count - 1) * H_est
            t_err = t_act - t_true_N
            timing_errs.append(t_err)

            # Estimated cube distance to target at t_act (using unstopped velocity if demo stopped early)
            s_trig = true_s[field_obj.trigger_step]
            v_trig = (true_s[field_obj.trigger_step] - true_s[max(0, field_obj.trigger_step - 4)]) / 4.0
            s_pred_act_cm = abs(s_trig + 4.0 * v_trig) * 100.0
            stop_dists_cm.append(s_pred_act_cm)

            if abs(t_err) <= 2 and s_pred_act_cm < 2.0:
                exact_crossing_hits += 1

            led = safe.ledger()
            assert led["policy_fallback"] is None
            assert led["target_count"] == sc_plus.parse_target_count(goal)

            print(
                f"  {name:11s} N={field_obj.target_count} H={H_est:2d} btn_err={btn_err:.2f}cm "
                f"trig@{field_obj.trigger_step:3d} act@{t_act:3d} true_N@{t_true_N:3d} (dt={t_err:+d}) "
                f"|s_pred(act)|={s_pred_act_cm:.2f}cm"
            )

    print(
        f"\nSUMMARY (25 demos): hits={exact_crossing_hits}/25 | "
        f"btn_err mean={np.mean(btn_errs_cm):.2f}cm max={np.max(btn_errs_cm):.2f}cm | "
        f"|dt| mean={np.mean(np.abs(timing_errs)):.2f}st max={np.max(np.abs(timing_errs))}st | "
        f"|s_pred(act)| mean={np.mean(stop_dists_cm):.2f}cm max={np.max(stop_dists_cm):.2f}cm"
    )
    assert exact_crossing_hits == 25, f"Only {exact_crossing_hits}/25 exact crossing hits!"
    assert max(btn_errs_cm) < 1.5
    assert max(stop_dists_cm) < 2.0


def test_retry_on_unstopped_cube():
    """Verify FailureCounter retry shifts button XY and re-arms if cube keeps moving after lift."""
    with h5py.File(DEFAULT_H5, "r") as f:
        ep = f["episode_0"]
        goal = str(ep.attrs["goal"])
        ctx = _make_ctx(ep, goal)
        field_obj = sc_plus.build_plus(ctx)

        # Force phase to verify at step 100 while feeding moving cube frames (t = 20..35)
        field_obj._set_phase("verify", 20)
        orig_btn = field_obj.btn_xy.copy()
        for t in range(20, 35):
            o = _make_obs(t, np.array([orig_btn[0], orig_btn[1], sc_plus.Z_LIFT]), 0.0, ep, t)
            field_obj.update(o)
            if field_obj.phase == "approach":
                break

        assert field_obj.phase == "approach", "Field should retry by returning to approach when cube is still moving"
        assert field_obj.failures.count("button") == 1
        assert not np.allclose(field_obj.btn_xy, orig_btn), "Retry should apply a new XY offset"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
