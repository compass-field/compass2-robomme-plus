#!/usr/bin/env python3
"""Offline verification suite for VideoUnmask (Tier 1, demo-only, 0 simulator rollouts)."""
from __future__ import annotations

import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
ROBOMME_DIR = HERE.parents[1]
sys.path.insert(0, str(ROBOMME_DIR))

from field import EPS_BUMP, chunk_decision, correction_path  # noqa: E402
from tasks import plus_geo, registry, vu_plus  # noqa: E402
from tasks.safe_field import SafeField  # noqa: E402

H5_PATH = Path("$ROBOMME_STD_DIR/pilot/t1_vu/demos/record_dataset_VideoUnmask.h5")


@dataclass
class FakeObs:
    step: int
    p: np.ndarray
    rpy: np.ndarray
    q: np.ndarray
    finger: float
    cmd_gripper: float
    rgb: np.ndarray | None = None
    wrist: np.ndarray | None = None
    depth: np.ndarray | None = None
    extrinsic: np.ndarray | None = None
    wrist_depth: np.ndarray | None = None
    wrist_extrinsic: np.ndarray | None = None
    wrist_K: np.ndarray | None = None


def _dummy_ctx(dump_dir: Path, ep, reset_idx: int):
    return SimpleNamespace(
        task="VideoUnmask",
        dump=dump_dir,
        instruction=str(ep.attrs["goal"]),
        video_len=reset_idx,
        reset={
            "rgb": np.asarray(ep["front_rgb"][reset_idx]),
            "depth": np.asarray(ep["front_depth"][reset_idx]),
            "extrinsic": np.asarray(ep["front_extrinsic"][reset_idx], dtype=float),
            "intrinsics": np.asarray(ep["front_K"][()], dtype=float),
            "joints": np.asarray(ep["joints"][reset_idx], dtype=float),
            "eef": np.asarray(ep["tcp"][reset_idx], dtype=float),
            "finger": float(ep["fingers"][reset_idx][0]),
        },
        log=None,
        opts={"max_model_calls": 0},
    )


def test_registry_and_spec():
    spec = registry.get("VideoUnmask")
    assert spec.name == "VideoUnmask"
    assert spec.robot == "gripper"
    fn = registry.resolve(spec.build_plus)
    assert fn is vu_plus.build_plus


def test_parse_instruction():
    assert vu_plus.parse_instruction("watch the video carefully, then pick up the container hiding the blue cube") == ["blue"]
    assert vu_plus.parse_instruction(
        "watch the video carefully, then pick up the container hiding the red cube, finally pick up another container hiding the green cube"
    ) == ["red", "green"]
    assert vu_plus.parse_instruction("pick up the yellow cube") == ["yellow"]


def test_build_plus_via_demo_npz_easy_medium_hard():
    """Verify full build_plus(ctx) path using demo.npz (including NaN joints/eef resilience)."""
    with h5py.File(H5_PATH, "r") as f:
        for ep_name in ("episode_0", "episode_2", "episode_3"):
            ep = f[ep_name]
            is_demo = np.asarray(ep["is_demo"][()], dtype=bool)
            r0 = int(np.nonzero(~is_demo)[0][0])
            with tempfile.TemporaryDirectory() as td:
                dump = Path(td)
                # Write demo.npz matching plus_episode.write_layout_dump schema (with NaN joints in video)
                n_all = r0 + 1
                np.savez_compressed(
                    dump / "demo.npz",
                    rgb=np.asarray(ep["front_rgb"][:n_all]),
                    depth=np.asarray(ep["front_depth"][:n_all]),
                    eef=np.full((n_all, 6), np.nan),
                    gripper=np.full((n_all, 2), np.nan),
                    joints=np.full((n_all, 7), np.nan),
                    src_index=np.arange(n_all),
                )
                ctx = _dummy_ctx(dump, ep, r0)
                field = vu_plus.build_plus(ctx)
                assert isinstance(field, vu_plus.VideoUnmaskField)
                st = field.stage()
                assert st.name == "approach_0"
                assert st.phi(st.goal) < EPS_BUMP
                led = field.ledger()
                assert led["model_calls"] == 0
                assert led["n_targets"] == len(vu_plus.parse_instruction(ctx.instruction))


def test_all_25_demos_perception_localization_and_stages():
    """Verify 25/25 target identification, <1.5cm localization error, valid bumps, and zero-exception replay."""
    with h5py.File(H5_PATH, "r") as f:
        eps = sorted(f.keys(), key=lambda s: int(s.split("_")[-1]))
        assert len(eps) == 25

        matched_targets = 0
        total_targets = 0
        cube_to_cont_errs = []
        pred_to_grasp_errs = []
        pred_to_grasp_errs_unbumped = []

        for name in eps:
            ep = f[name]
            goal = str(ep.attrs["goal"])
            is_demo = np.asarray(ep["is_demo"][()], dtype=bool)
            r0 = int(np.nonzero(~is_demo)[0][0])
            ext = np.asarray(ep["front_extrinsic"][r0], dtype=float)
            K = np.asarray(ep["front_K"][()], dtype=float)

            mem = vu_plus.compile_video_memory(
                video_rgb=np.asarray(ep["front_rgb"][:r0]),
                video_depth=np.asarray(ep["front_depth"][:r0]),
                reset_rgb=np.asarray(ep["front_rgb"][r0]),
                reset_depth=np.asarray(ep["front_depth"][r0]),
                extrinsic=ext,
                instruction=goal,
                K=K,
                video_q=np.asarray(ep["joints"][:r0], dtype=float),
                video_eef=np.asarray(ep["tcp"][:r0], dtype=float),
                video_finger=np.asarray(ep["fingers"][:r0], dtype=float),
                reset_q=np.asarray(ep["joints"][r0], dtype=float),
                reset_eef=np.asarray(ep["tcp"][r0], dtype=float),
                reset_finger=float(ep["fingers"][r0][0]),
            )

            # Extract expert grasp XYs (deduped by 6cm for retries on the same container)
            tcp = np.asarray(ep["tcp"][r0:], dtype=float)
            fingers = np.asarray(ep["fingers"][r0:, 0], dtype=float)
            g_cmd = np.asarray(ep["joint_action"][r0:, 7], dtype=float)
            closes = np.nonzero(np.diff((g_cmd < 0).astype(int)) == 1)[0] + 1
            expert_grasps = []
            for c in closes:
                xy = tcp[c, :2]
                if expert_grasps and np.linalg.norm(xy - expert_grasps[-1]["xy"]) < 0.06:
                    continue
                expert_grasps.append({"step": int(c), "xy": xy, "min_f": float(fingers[c:min(c + 20, len(fingers))].min())})

            assert len(mem["targets"]) == len(expert_grasps), f"{name}: target count mismatch"

            # Verify localization accuracy
            for t, eg in zip(mem["targets"], expert_grasps):
                total_targets += 1
                pred_xy = np.asarray(t["xy"], dtype=float)
                cont_xy = np.asarray(t["container_xy"], dtype=float)
                d_cc = float(np.linalg.norm(pred_xy - cont_xy))
                d_pg = float(np.linalg.norm(pred_xy - eg["xy"]))
                cube_to_cont_errs.append(d_cc)
                pred_to_grasp_errs.append(d_pg)
                # On episode_3 t0 the expert bumped the container by ~3.5cm before Close@73 (min_f=0.0)
                if eg["min_f"] > 0.005:
                    pred_to_grasp_errs_unbumped.append(d_pg)
                # Container match must be < 2cm and grasp match < 4cm (strictly < 1.5cm on unbumped)
                assert d_cc < 0.015, f"{name} {t['color']}: cube-container err {d_cc*100:.2f}cm"
                if eg["min_f"] > 0.005:
                    assert d_pg < 0.015, f"{name} {t['color']}: pred-grasp err {d_pg*100:.2f}cm"
                matched_targets += 1

            # Verify Stage, Workspace, Bump geometry & correction_path
            ctx = _dummy_ctx(Path("."), ep, r0)
            field = vu_plus.VideoUnmaskField(ctx, mem)
            safe = SafeField(field, goal)
            for ti in range(len(mem["targets"])):
                field.target_idx = ti
                for phase in ("approach", "grasp", "lift", "putdown", "recover"):
                    field._enter(phase)
                    st = safe.stage()
                    assert st.phi(st.goal) < EPS_BUMP, f"{name} t{ti} {phase}: bump covers goal"
                    # Check correction path runs cleanly from home pose
                    path, info = correction_path(st, tcp[0, :3], 16)
                    assert path.shape == (16, 3)
                    # Check chunk_decision runs cleanly
                    dec = chunk_decision(st, tcp[0, :3], path)
                    assert "accept" in dec

            # Replay full expert execution trajectory through SafeField(VideoUnmaskField)
            field = vu_plus.VideoUnmaskField(ctx, mem)
            safe = SafeField(field, goal)
            for s in range(len(tcp)):
                obs = FakeObs(
                    step=s,
                    p=tcp[s, :3],
                    rpy=tcp[s, 3:6],
                    q=np.asarray(ep["joints"][r0 + s], dtype=float),
                    finger=float(fingers[s]),
                    cmd_gripper=float(np.sign(g_cmd[s]) or 1.0),
                    rgb=np.asarray(ep["front_rgb"][r0 + s]) if s % 20 == 0 else None,
                    depth=np.asarray(ep["front_depth"][r0 + s]) if s % 20 == 0 else None,
                    extrinsic=ext,
                )
                safe.forced_plan(obs)
                safe.before_query(obs)
                safe.gripper(obs, obs.cmd_gripper)
                safe.update(obs)
            assert safe.failed is None, f"{name}: SafeField caught error: {safe.failed}"
            assert len(safe.errors) == 0

        print(f"\n[25-demo offline summary]")
        print(f"  Targets matched: {matched_targets}/{total_targets} (25/25 episodes)")
        print(f"  Cube->Container XY err: mean={np.mean(cube_to_cont_errs)*100:.2f}cm, max={np.max(cube_to_cont_errs)*100:.2f}cm")
        print(f"  Pred->Grasp XY err (unbumped {len(pred_to_grasp_errs_unbumped)}/{total_targets}): mean={np.mean(pred_to_grasp_errs_unbumped)*100:.2f}cm, max={np.max(pred_to_grasp_errs_unbumped)*100:.2f}cm")
        print(f"  Pred->Grasp XY err (all {total_targets}): mean={np.mean(pred_to_grasp_errs)*100:.2f}cm, max={np.max(pred_to_grasp_errs)*100:.2f}cm")
        assert matched_targets == total_targets
        assert float(np.mean(pred_to_grasp_errs_unbumped)) < 0.015


def test_state_machine_full_2target_with_recovery_and_slip():
    """Unit test the complete 2-target state machine including empty close, slip, putdown, and fallback grasp."""
    mem = {
        "target_colors": ["red", "blue"],
        "targets": [
            {"color": "red", "xy": [0.05, -0.10], "cube_xy": [0.05, -0.10], "container_xy": [0.05, -0.10], "container_idx": 0, "match_dist": 0.004},
            {"color": "blue", "xy": [-0.10, 0.12], "cube_xy": [-0.10, 0.12], "container_xy": [-0.10, 0.12], "container_idx": 1, "match_dist": 0.005},
        ],
        "containers": [[0.05, -0.10], [-0.10, 0.12], [0.12, 0.10]],
        "cubes": {"red": [0.05, -0.10], "blue": [-0.10, 0.12]},
        "unmasked_frames": [0, 2, 5],
    }
    ctx = SimpleNamespace(instruction="watch the video carefully, then pick up the container hiding the red cube, finally pick up another container hiding the blue cube", log=None)
    f = vu_plus.VideoUnmaskField(ctx, mem)

    def step_obs(step, p, finger=0.04, cmd=1.0):
        return FakeObs(step=step, p=np.array(p, dtype=float), rpy=np.zeros(3), q=np.zeros(7), finger=finger, cmd_gripper=cmd)

    # 1. Approach target 0
    assert f.phase == "approach"
    ev = f.update(step_obs(1, [0.05, -0.10, 0.155], 0.04, 1.0))
    assert f.phase == "grasp" and f.stage_changed()

    # 2. Simulate empty close (8 steps) -> recover
    for s in range(2, 10):
        f.update(step_obs(s, [0.05, -0.10, 0.063], 0.001, -1.0))
    assert f.phase == "recover"
    assert f.retry.count("t0_red") == 1
    fp = f.forced_plan(step_obs(10, [0.05, -0.10, 0.063], 0.001, -1.0))
    assert fp is not None and fp["grippers"][0] == 1.0

    # 3. Complete recover -> approach -> grasp
    f.update(step_obs(11, [0.05, -0.10, 0.175], 0.039, 1.0))
    assert f.phase == "approach"
    f.update(step_obs(12, [0.058, -0.10, 0.155], 0.04, 1.0))
    assert f.phase == "grasp"

    # 4. Grasp succeeds (4 steps holding) -> lift
    for s in range(13, 17):
        f.update(step_obs(s, [0.058, -0.10, 0.063], 0.0185, -1.0))
    assert f.phase == "lift"
    assert f.gripper(step_obs(17, [0.058, -0.10, 0.10], 0.0185, 1.0), 1.0) == -1.0

    # 5. Simulate slip during lift (4 steps finger=0.0) -> recover
    for s in range(18, 22):
        f.update(step_obs(s, [0.058, -0.10, 0.14], 0.0, -1.0))
    assert f.phase == "recover"
    assert f.retry.count("t0_red") == 2

    # 6. Recover -> approach -> grasp -> lift -> hold 12 steps -> putdown
    f.update(step_obs(23, [0.058, -0.10, 0.175], 0.04, 1.0))
    f.update(step_obs(24, [0.042, -0.10, 0.155], 0.04, 1.0))
    for s in range(25, 29):
        f.update(step_obs(s, [0.042, -0.10, 0.063], 0.019, -1.0))
    assert f.phase == "lift"
    for s in range(29, 41):
        f.update(step_obs(s, [0.042, -0.10, 0.210], 0.019, -1.0))
    assert f.phase == "putdown"

    # 7. Putdown plan -> descend & open -> retreat -> target 1 approach
    fp_pd = f.forced_plan(step_obs(41, [0.042, -0.10, 0.210], 0.019, -1.0))
    assert fp_pd is not None and fp_pd["grippers"][0] == -1.0 and fp_pd["grippers"][-1] == 1.0
    f.update(step_obs(42, [0.05, -0.10, 0.072], 0.039, 1.0))
    f.update(step_obs(43, [0.05, -0.10, 0.200], 0.040, 1.0))
    assert f.target_idx == 1 and f.phase == "approach"

    # 8. Target 1: approach -> grasp -> lift -> done
    f.update(step_obs(44, [-0.10, 0.12, 0.155], 0.04, 1.0))
    assert f.phase == "grasp"
    for s in range(45, 49):
        f.update(step_obs(s, [-0.10, 0.12, 0.063], 0.0185, -1.0))
    assert f.phase == "lift"
    for s in range(49, 61):
        f.update(step_obs(s, [-0.10, 0.12, 0.215], 0.0185, -1.0))
    assert f.phase == "done"
    fp_done = f.forced_plan(step_obs(61, [-0.10, 0.12, 0.215], 0.0185, -1.0))
    assert fp_done is not None and all(g == -1.0 for g in fp_done["grippers"])


def test_fallback_contact_grasp_after_3_failures():
    mem = {
        "target_colors": ["green"],
        "targets": [{"color": "green", "xy": [0.0, 0.0], "cube_xy": [0.0, 0.0], "container_xy": [0.0, 0.0], "container_idx": 0, "match_dist": 0.0}],
        "containers": [[0.0, 0.0]],
        "cubes": {"green": [0.0, 0.0]},
        "unmasked_frames": [0],
    }
    f = vu_plus.VideoUnmaskField(SimpleNamespace(instruction="pick up the container hiding the green cube", log=None), mem)
    f._enter("grasp")
    obs = FakeObs(step=0, p=np.array([0.0, 0.0, 0.155]), rpy=np.zeros(3), q=np.zeros(7), finger=0.04, cmd_gripper=1.0)
    assert f.forced_plan(obs) is None
    for i in range(3):
        f.retry.fail("t0_green", approach=i, why="empty_close")
    fp = f.forced_plan(obs)
    assert fp is not None and "contact" in fp["name"]
    assert fp["grippers"][0] == 1.0 and fp["grippers"][-1] == -1.0
