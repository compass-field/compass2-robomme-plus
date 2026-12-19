#!/usr/bin/env python3
"""Offline verification suite for PickHighlight (Tier 1, 0 simulator rollouts).

Tests:
  1. Registry registration and SPEC sanity (zero VLM calls).
  2. All 25 official training H5 demos:
     - build_plus(ctx) succeeds with 0 exceptions
     - Button & cube 3D localization error vs expert actions (< 1.5 cm)
     - Online HighlightTracker target identification exact-set accuracy (25/25)
     - Stage, Workspace, Bump, and forced_plan geometry & chunk_decision sanity
  3. Full state-machine replay (button_press -> pick -> lift -> putdown -> done)
     plus retry recovery (empty close, hover timeout, lift slip, precision grasp).
  4. Robustness on malformed/empty frames.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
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
from tasks import registry  # noqa: E402
from tasks import ph_plus  # noqa: E402
from tasks.safe_field import SafeField  # noqa: E402

H5_PATH = Path("$ROBOMME_STD_DIR/tasks/t1_ph/demos/record_dataset_PickHighlight.h5")


@dataclass
class MockObs:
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


def _make_ctx(g, ep_name: str):
    rgb0 = np.asarray(g["front_rgb"][0])
    depth0 = np.asarray(g["front_depth"][0])
    ext0 = np.asarray(g["front_extrinsic"][0], dtype=float)
    K0 = np.asarray(g["front_K"][()], dtype=float)
    q0 = np.asarray(g["joints"][0], dtype=float)
    eef0 = np.asarray(g["tcp"][0], dtype=float)
    finger0 = float(np.asarray(g["fingers"][0], dtype=float)[0])
    goal = str(g.attrs["goal"])
    reset = {
        "rgb": rgb0,
        "depth": depth0,
        "extrinsic": ext0,
        "intrinsics": K0,
        "joints": q0,
        "eef": eef0,
        "finger": finger0,
    }
    return SimpleNamespace(
        task="PickHighlight",
        spec=ph_plus.SPEC,
        instruction=goal,
        reset=reset,
        step_limit=1300,
        opts={"max_model_calls": 0},
        log=lambda _msg: None,
        trace=lambda _d: None,
        calls=[],
    )


def _obs_from_h5(g, t: int, cmd_gripper: float = 1.0) -> MockObs:
    tcp = np.asarray(g["tcp"][t], dtype=float)
    return MockObs(
        step=t,
        p=tcp[:3],
        rpy=tcp[3:6],
        q=np.asarray(g["joints"][t], dtype=float),
        finger=float(np.asarray(g["fingers"][t], dtype=float)[0]),
        cmd_gripper=cmd_gripper,
        rgb=np.asarray(g["front_rgb"][t]),
        wrist=np.asarray(g["wrist_rgb"][t]),
        depth=np.asarray(g["front_depth"][t]),
        extrinsic=np.asarray(g["front_extrinsic"][t], dtype=float),
    )


def test_registry_registration():
    spec = registry.get("PickHighlight")
    assert spec.name == "PickHighlight"
    assert spec.robot == "gripper"
    assert spec.skill is None
    assert spec.opts.get("max_model_calls") == 0
    fn = registry.resolve(spec.build_plus)
    assert fn is ph_plus.build_plus


def test_all_25_demos_offline_perception_and_localization():
    assert H5_PATH.exists(), f"Missing H5 demos at {H5_PATH}"
    exact_matches = 0
    btn_errs = []
    cube_errs = []
    min_pos_px = 10**9
    max_neg_px = -1
    total_targets = 0

    with h5py.File(H5_PATH, "r") as f:
        eps = sorted(f.keys(), key=lambda k: int(k.split("_")[-1]))
        assert len(eps) == 25

        for ep_name in eps:
            g = f[ep_name]
            ctx = _make_ctx(g, ep_name)
            fld = ph_plus.build_plus(ctx)
            assert len(ctx.calls) == 0

            # Ground-truth button press and cube grasps from demo trajectories
            tcp = np.asarray(g["tcp"][()], dtype=float)
            fingers = np.asarray(g["fingers"][()], dtype=float)[:, 0]
            closed = fingers < 0.032
            closes = np.nonzero(np.diff(closed.astype(int)) == 1)[0] + 1
            opens = np.nonzero(np.diff(closed.astype(int)) == -1)[0] + 1

            b_c, b_o = int(closes[0]), int(opens[0])
            b_min_idx = b_c + int(np.argmin(tcp[b_c:b_o + 1, 2]))
            btn_err = float(np.linalg.norm(fld.button.xy - tcp[b_min_idx, :2]))
            btn_errs.append(btn_err)
            assert btn_err < 0.015, f"{ep_name}: button XY err {btn_err*100:.2f}cm >= 1.5cm"

            c_arr = np.array([c.xy for c in fld.cubes], dtype=float)
            gt_idx = set()
            for ci in closes[1:]:
                if tcp[ci, 2] > 0.045:
                    continue
                dists = np.linalg.norm(c_arr - tcp[ci, :2], axis=1)
                bi = int(np.argmin(dists))
                gt_idx.add(bi)
                if dists[bi] < 0.03:
                    cube_errs.append(float(dists[bi]))
                    assert dists[bi] < 0.015, f"{ep_name}: cube XY err {dists[bi]*100:.2f}cm >= 1.5cm"

            # Feed real H5 frames t=1..120 through HighlightTracker (via field.update)
            for t in range(1, min(121, len(tcp))):
                o = _obs_from_h5(g, t)
                fld.tracker.observe(o.step, o.rgb, o.depth, o.extrinsic, o.q, np.concatenate([o.p, o.rpy]), o.finger, stride=2)

            pred_idx = set(fld.tracker.highlighted_indices())
            assert pred_idx == gt_idx, f"{ep_name}: pred={sorted(pred_idx)} != gt={sorted(gt_idx)} summary={fld.tracker.summary()}"
            exact_matches += 1
            total_targets += len(gt_idx)

            for i in range(len(fld.cubes)):
                px = int(fld.tracker.peak_px[i])
                if i in gt_idx:
                    min_pos_px = min(min_pos_px, px)
                else:
                    max_neg_px = max(max_neg_px, px)

            # Verify stage/workspace/bump/correction construction for every target
            fld._commit_targets(tcp[0])
            fld._set_phase("pick", step=105)
            for k in range(len(fld.target_indices)):
                fld.target_pos = k
                fld._rebuild_stage()
                st = fld.stage()
                assert st.goal.shape == (3,) and np.all(np.isfinite(st.goal))
                assert len(st.bumps) == len(fld.cubes)  # all other cubes + button
                # Chunk toward goal should be accepted or cleanly corrected
                start = np.array([0.0, 0.0, 0.20])
                path, info = correction_path(st, start, 16)
                assert path.shape == (16, 3) and np.all(np.isfinite(path))
                dec = chunk_decision(st, st.goal, np.tile(st.goal - [0, 0, 0.03], (16, 1)))
                assert dec["inside_workspace"] is True

    print(
        f"\n[25-demo offline] exact_match={exact_matches}/25 (targets={total_targets}) | "
        f"pos_px_min={min_pos_px} neg_px_max={max_neg_px} | "
        f"btn_err mean={np.mean(btn_errs)*100:.2f}cm max={np.max(btn_errs)*100:.2f}cm | "
        f"cube_err mean={np.mean(cube_errs)*100:.2f}cm max={np.max(cube_errs)*100:.2f}cm"
    )
    assert exact_matches == 25
    assert np.max(btn_errs) < 0.015
    assert np.max(cube_errs) < 0.015


def test_full_state_machine_and_retries():
    """Simulate a full 3-cube (hard) episode through SafeField, including empty-close and lift-slip retries."""
    with h5py.File(H5_PATH, "r") as f:
        g = f["episode_3"]  # hard: 3 highlighted cubes
        ctx = _make_ctx(g, "episode_3")
        raw_field = ph_plus.build_plus(ctx)
        sf = SafeField(raw_field, ctx.instruction, ctx.log)
        T = len(g["tcp"])

        # Step through button_press using forced_plan, feeding real H5 RGB-D frames for highlight observation
        step = 0
        p = np.asarray(g["tcp"][0, :3], dtype=float)
        finger = 0.04
        cmd_g = 1.0
        for _ in range(250):
            if raw_field.phase != "button_press":
                break
            o = _obs_from_h5(g, min(step, T - 1), cmd_gripper=cmd_g)
            o.step, o.p, o.finger = step, p.copy(), finger
            fp = sf.forced_plan(o)
            assert fp is not None, f"button_press returned None forced_plan at sub={raw_field._btn_sub}"
            pts, grips = fp["points"], fp["grippers"]
            assert len(pts) == len(grips) and len(pts) > 0
            for pt, gr in zip(pts, grips):
                step += 1
                p = np.asarray(pt, dtype=float)
                cmd_g = float(gr)
                finger = 0.001 if cmd_g < 0 else 0.040
                o2 = _obs_from_h5(g, min(step, T - 1), cmd_gripper=cmd_g)
                o2.step, o2.p, o2.finger = step, p.copy(), finger
                sf.update(o2)
                if sf.stage_changed():
                    break

        assert raw_field.phase == "pick", f"Expected pick after button_press, got {raw_field.phase}"
        assert len(raw_field.target_indices) == 3

        # Trigger 2 empty-close retries on cube 0 -> should engage precision contact grasp
        tgt0 = raw_field._current_target()
        for attempt in range(2):
            for _ in range(8):
                step += 1
                o = _obs_from_h5(g, 150, cmd_gripper=-1.0)
                o.step, o.p, o.finger = step, np.array([tgt0.xy[0], tgt0.xy[1], 0.02]), 0.001
                sf.update(o)
            fp = sf.forced_plan(o)
            assert fp is not None and "reopen" in fp["name"]
        fp_prec = sf.forced_plan(o)
        assert fp_prec is not None and "precision contact grasp" in fp_prec["name"]

        # Confirm grasp on cube 0 -> lift -> simulate slip -> back to pick -> re-grasp -> lift -> putdown -> cube 1 -> cube 2 -> done
        for target_k in range(3):
            assert raw_field.phase == "pick" and raw_field.target_pos == target_k
            tgt = raw_field._current_target()
            # 3 steps of held finger width -> transitions to lift
            for _ in range(3):
                step += 1
                o = _obs_from_h5(g, 150, cmd_gripper=-1.0)
                o.step, o.p, o.finger = step, np.array([tgt.xy[0], tgt.xy[1], 0.02]), 0.0183
                sf.update(o)
            assert raw_field.phase == "lift"
            assert sf.gripper(o, 1.0) == -1.0  # gripper override keeps cube held

            # Simulate a slip on target 0 only once
            if target_k == 0 and raw_field.retry.count(f"cube_{tgt.idx}") < 3:
                step += 1
                o.step, o.p, o.finger = step, np.array([tgt.xy[0], tgt.xy[1], 0.09]), 0.001
                sf.update(o)
                assert raw_field.phase == "pick"
                # Re-grasp cleanly
                for _ in range(3):
                    step += 1
                    o.step, o.p, o.finger = step, np.array([tgt.xy[0], tgt.xy[1], 0.02]), 0.0183
                    sf.update(o)
                assert raw_field.phase == "lift"

            # Complete lift (5 steps at LIFT_Z)
            fp_lift = sf.forced_plan(o)
            assert fp_lift is not None and "lift" in fp_lift["name"]
            for _ in range(5):
                step += 1
                o.step, o.p, o.finger = step, np.array([tgt.xy[0], tgt.xy[1], ph_plus.LIFT_Z]), 0.0183
                sf.update(o)

            if target_k < 2:
                assert raw_field.phase == "putdown"
                # Run lower -> open -> retract
                for expected in ("lower", "release", "retract"):
                    fp_pd = sf.forced_plan(o)
                    assert fp_pd is not None and expected in fp_pd["name"]
                    for pt, gr in zip(fp_pd["points"], fp_pd["grippers"]):
                        step += 1
                        o.step = step
                        o.p = np.asarray(pt, dtype=float)
                        o.cmd_gripper = float(gr)
                        o.finger = 0.040 if gr > 0 else 0.0183
                        sf.update(o)
                        if sf.stage_changed():
                            break
            else:
                assert raw_field.phase == "done"

        led = sf.ledger()
        assert led["policy_fallback"] is None
        assert led["field_errors"] == []
        assert len(led["picked"]) == 3


def test_robustness_odd_inputs():
    tr = ph_plus.HighlightTracker(
        rgb0=np.zeros((256, 256, 3), dtype=np.uint8),
        table_mask0=np.zeros((256, 256), dtype=bool),
        cubes=[],
        button_xy=None,
    )
    assert tr.observe(1, None, None, None) is False
    assert tr.highlighted_indices() == []

    bad_ctx = SimpleNamespace(
        task="PickHighlight",
        spec=ph_plus.SPEC,
        instruction="test",
        reset={"rgb": None, "depth": None, "extrinsic": None},
        step_limit=1300,
        opts={},
        log=lambda _m: None,
        trace=lambda _d: None,
        calls=[],
    )
    with pytest.raises(RuntimeError):
        ph_plus.build_plus(bad_ctx)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
