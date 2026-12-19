#!/usr/bin/env python3
"""Offline unit & 25-demo closed-loop replay verification suite for RouteStick (Tier 1, 0 rollouts)."""
from __future__ import annotations

import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
ROBOMME_DIR = HERE.parents[1]
if str(ROBOMME_DIR) not in sys.path:
    sys.path.insert(0, str(ROBOMME_DIR))

from field import chunk_decision  # noqa: E402
from tasks import registry  # noqa: E402
from tasks.rs_plus import (  # noqa: E402
    RouteStickField,
    SPEC,
    build_plus,
    extract_video_trajectory,
    resample_polyline,
)
from tasks.safe_field import SafeField  # noqa: E402

H5_PATH = Path("$ROBOMME_STD_DIR/tasks/t1_rs/demos/record_dataset_RouteStick.h5")


@dataclass
class DummyObs:
    step: int
    p: np.ndarray
    rpy: np.ndarray = field(default_factory=lambda: np.zeros(3))
    q: np.ndarray = field(default_factory=lambda: np.zeros(7))
    finger: float = 0.0
    cmd_gripper: float = -1.0


@dataclass
class DummyCtx:
    dump: Path
    instruction: str
    reset: dict
    video_len: int
    opts: dict = field(default_factory=dict)
    calls: list = field(default_factory=list)
    logs: list = field(default_factory=list)

    def log(self, msg: str):
        self.logs.append(msg)


def _dump_episode_npz(ep, dump_dir: Path, stride: int = 1, drop_eef: bool = False) -> tuple[DummyCtx, np.ndarray]:
    is_demo = np.asarray(ep["is_demo"][()], dtype=bool)
    vid_idx = np.where(is_demo)[0][::stride]
    exec_idx = np.where(~is_demo)[0]
    t_reset = int(exec_idx[0])

    all_idx = np.concatenate([vid_idx, [t_reset]])
    rgb = np.asarray(ep["front_rgb"][all_idx])
    depth = np.asarray(ep["front_depth"][all_idx]).astype(np.int16)
    eef = np.asarray(ep["tcp"][all_idx], dtype=float)
    if drop_eef:
        eef_vid_nan = eef.copy()
        eef_vid_nan[:-1] = np.nan
        eef_save = eef_vid_nan
    else:
        eef_save = eef
    joints = np.asarray(ep["joints"][all_idx], dtype=float)
    gripper = np.asarray(ep["fingers"][all_idx], dtype=float)
    np.savez_compressed(
        dump_dir / "demo.npz",
        rgb=rgb,
        depth=depth,
        eef=eef_save,
        gripper=gripper,
        joints=joints,
        src_index=all_idx,
    )
    reset = {
        "rgb": np.asarray(ep["front_rgb"][t_reset]),
        "depth": np.asarray(ep["front_depth"][t_reset], dtype=float),
        "extrinsic": np.asarray(ep["front_extrinsic"][t_reset], dtype=float),
        "intrinsics": np.asarray(ep["front_K"][()], dtype=float),
        "joints": np.asarray(ep["joints"][t_reset], dtype=float),
        "eef": np.asarray(ep["tcp"][t_reset], dtype=float),
        "finger": float(ep["fingers"][t_reset, 0]),
    }
    ctx = DummyCtx(
        dump=dump_dir,
        instruction=str(ep.attrs.get("goal", "")),
        reset=reset,
        video_len=len(vid_idx),
    )
    exec_tcp = np.asarray(ep["tcp"][exec_idx], dtype=float)[:, :3]
    return ctx, exec_tcp


def _simulate_closed_loop(field_obj: RouteStickField, start_p: np.ndarray, max_steps: int = 1300,
                          noise_std: float = 0.0005, seed: int = 0) -> dict:
    """Simulate runtime.run_episode's forced_plan -> step -> update loop offline."""
    rng = np.random.default_rng(seed)
    p = np.asarray(start_p, dtype=float).copy()
    traj = [p.copy()]
    plan = []
    step = 0
    reached_route_done_step = None
    reached_policy_step = None
    max_step_jump = 0.0

    while step < max_steps:
        o = DummyObs(step=step, p=p.copy())
        if not plan:
            fp = field_obj.forced_plan(o)
            if fp is None:
                reached_policy_step = step
                break
            assert "contact" not in fp["name"] and "closes the gripper" not in fp["name"]
            pts = np.asarray(fp["points"], dtype=float)
            grips = fp["grippers"]
            assert len(pts) == len(grips) and len(pts) >= 1
            for g in grips:
                assert field_obj.gripper(o, float(g)) == -1.0
            plan = [pt.copy() for pt in pts]

        nxt = plan.pop(0)
        jump = float(np.linalg.norm(nxt - p))
        max_step_jump = max(max_step_jump, jump)
        # First-order lag + small sensor/tracking noise
        p = 0.92 * nxt + 0.08 * p + rng.normal(0.0, noise_std, size=3)
        step += 1
        traj.append(p.copy())
        o_next = DummyObs(step=step, p=p.copy())
        field_obj.update(o_next)
        if field_obj._route_done and reached_route_done_step is None:
            reached_route_done_step = step
        if field_obj.stage_changed():
            plan.clear()

    return {
        "traj": np.asarray(traj, dtype=float),
        "route_done_step": reached_route_done_step,
        "policy_step": reached_policy_step,
        "max_step_jump": max_step_jump,
        "ledger": field_obj.ledger(),
    }


def _directed_hausdorff_mean_max(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    d = np.min(np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2), axis=1)
    return float(d.mean()), float(d.max())


def test_registry_and_spec():
    spec = registry.get("RouteStick")
    assert spec is SPEC
    assert spec.name == "RouteStick"
    assert spec.robot == "tool"
    assert spec.skill is None
    assert spec.opts["max_model_calls"] == 0
    fn = registry.resolve(spec.build_plus)
    assert fn is build_plus


def test_all_25_demos_offline_compile_and_replay():
    assert H5_PATH.exists(), f"Missing H5 dataset: {H5_PATH}"
    with h5py.File(H5_PATH, "r") as f:
        eps = sorted([k for k in f.keys() if k.startswith("episode_")], key=lambda s: int(s.split("_")[1]))
        assert len(eps) == 25

        summary_rows = []
        for i, ep_name in enumerate(eps):
            ep = f[ep_name]
            with tempfile.TemporaryDirectory() as td:
                ctx, exec_tcp = _dump_episode_npz(ep, Path(td))
                field_obj = build_plus(ctx)

                # Zero runtime VLM calls
                assert len(ctx.calls) == 0
                assert field_obj.traj_source == "eef"
                assert len(field_obj.pillars) == 4, f"{ep_name}: expected 4 pillars, got {len(field_obj.pillars)}"
                assert field_obj.min_pillar_clearance is not None and field_obj.min_pillar_clearance > 0.050

                # Validate Stage / Workspace / Bump construction
                st0 = field_obj.stage()
                assert np.isfinite(st0.V(exec_tcp[0]))
                assert st0.phi(exec_tcp[0]) < 0.05

                # Closed-loop replay
                sim = _simulate_closed_loop(field_obj, exec_tcp[0], max_steps=1300, noise_std=0.0005, seed=i)
                assert sim["route_done_step"] is not None, f"{ep_name}: did not finish route"
                assert sim["route_done_step"] < 600, f"{ep_name}: too many steps ({sim['route_done_step']})"
                assert sim["policy_step"] is not None, f"{ep_name}: did not transition to policy_finish"
                assert sim["max_step_jump"] < 0.012, f"{ep_name}: step jump too large ({sim['max_step_jump']:.4f}m)"

                # Measure trajectory accuracy vs expert execution
                exec_traj = sim["traj"][:sim["route_done_step"] + 1]
                mean_ab, max_ab = _directed_hausdorff_mean_max(exec_traj, exec_tcp)
                mean_ba, max_ba = _directed_hausdorff_mean_max(exec_tcp, exec_traj)
                sym_max = max(max_ab, max_ba)
                end_err = float(np.linalg.norm(exec_traj[-1] - exec_tcp[-1]))

                assert sym_max < 0.005, f"{ep_name}: path error {sym_max*1000:.2f}mm >= 5mm"
                assert end_err < 0.012, f"{ep_name}: endpoint error {end_err*1000:.2f}mm >= 12mm"

                # Check zero pillar collision along executed trajectory
                p_arr = np.asarray(field_obj.pillars, dtype=float)
                min_exec_clr = float(np.linalg.norm(exec_traj[:, None, :2] - p_arr[None, :, :], axis=2).min())
                assert min_exec_clr > 0.050, f"{ep_name}: clearance {min_exec_clr*1000:.1f}mm <= 50mm"

                summary_rows.append((ep_name, sim["route_done_step"], len(exec_tcp), sym_max * 1000.0, end_err * 1000.0, min_exec_clr * 1000.0))

        assert len(summary_rows) == 25
        max_sym = max(r[3] for r in summary_rows)
        mean_sym = float(np.mean([r[3] for r in summary_rows]))
        max_end = max(r[4] for r in summary_rows)
        min_clr = min(r[5] for r in summary_rows)
        print(
            f"\n[25/25 PASS] sym_path_err: mean={mean_sym:.2f}mm max={max_sym:.2f}mm | "
            f"max_end_err={max_end:.2f}mm | min_pillar_clr={min_clr:.1f}mm"
        )


def test_fk_fallback_across_all_25_demos():
    """Verify FK trajectory reconstruction when EEF is missing/NaN in demo.npz."""
    with h5py.File(H5_PATH, "r") as f:
        eps = sorted([k for k in f.keys() if k.startswith("episode_")], key=lambda s: int(s.split("_")[1]))
        for ep_name in eps:
            ep = f[ep_name]
            with tempfile.TemporaryDirectory() as td:
                ctx, exec_tcp = _dump_episode_npz(ep, Path(td), drop_eef=True)
                raw_fk, src = extract_video_trajectory(Path(td) / "demo.npz", ctx.video_len, reset=ctx.reset)
                assert src == "fk"
                assert len(raw_fk) == len(exec_tcp)
                max_err = float(np.max(np.linalg.norm(raw_fk - exec_tcp, axis=1)))
                assert max_err < 0.001, f"{ep_name}: FK fallback max error {max_err*1000:.3f}mm >= 1mm"


def test_subsampled_video_and_start_offset_bridge():
    """Verify stride-4 subsampled conditioning video + 3cm start offset bridge smoothly."""
    with h5py.File(H5_PATH, "r") as f:
        ep = f["episode_15"]  # hardest 7-segment looping demo
        with tempfile.TemporaryDirectory() as td:
            ctx, exec_tcp = _dump_episode_npz(ep, Path(td), stride=4)
            field_obj = build_plus(ctx)
            # Check resampled spacing <= max_step
            ds = np.linalg.norm(np.diff(field_obj.path, axis=0), axis=1)
            assert float(ds.max()) <= SPEC.opts["max_step"] + 1e-6
            # Start 3cm away from exec_tcp[0]
            offset_start = exec_tcp[0] + np.array([0.025, -0.015, 0.010])
            sim = _simulate_closed_loop(field_obj, offset_start, max_steps=1300, noise_std=0.0005, seed=42)
            assert sim["route_done_step"] is not None
            assert sim["max_step_jump"] <= 0.010
            end_err = float(np.linalg.norm(sim["traj"][sim["route_done_step"]] - exec_tcp[-1]))
            assert end_err < 0.012


def test_stall_recovery_and_policy_finish_bump_guard():
    """Verify stall recovery advances cursor and policy_finish rejects pillar collisions."""
    with h5py.File(H5_PATH, "r") as f:
        ep = f["episode_0"]
        with tempfile.TemporaryDirectory() as td:
            ctx, exec_tcp = _dump_episode_npz(ep, Path(td))
            field_obj = build_plus(ctx)
            # Freeze robot far from path[0] for stall_steps + 2 steps
            frozen = exec_tcp[0] + np.array([0.08, 0.08, 0.0])
            c0 = field_obj._cursor
            for s in range(field_obj.stall_steps + 2):
                field_obj.update(DummyObs(step=s, p=frozen))
            assert field_obj._cursor > c0
            assert field_obj.retries.count("wp_0") >= 1

            # Force transition to policy_finish and verify chunk_decision
            field_obj._route_done = True
            field_obj._settle_count = field_obj.settle_steps
            field_obj._policy_mode = True
            st = field_obj.stage()
            assert st.name == "policy_finish"
            assert field_obj.forced_plan(DummyObs(step=200, p=exec_tcp[-1])) is None
            # In-workspace chunk near final target is accepted
            good_chunk = np.repeat(exec_tcp[-1][None, :], 8, axis=0)
            dec_good = chunk_decision(st, exec_tcp[-1], good_chunk)
            assert dec_good["accept"] is True
            # Chunk diving straight into nearest pillar is rejected
            nearest_p = min(field_obj.pillars, key=lambda q: np.linalg.norm(q - exec_tcp[-1, :2]))
            bad_target = np.array([nearest_p[0], nearest_p[1], 0.06])
            bad_chunk = np.linspace(exec_tcp[-1], bad_target, 8)
            dec_bad = chunk_decision(st, exec_tcp[-1], bad_chunk)
            assert dec_bad["accept"] is False


def test_safe_field_on_missing_dump():
    with tempfile.TemporaryDirectory() as td:
        ctx = DummyCtx(dump=Path(td), instruction="RouteStick test", reset={}, video_len=0)
        with pytest.raises(RuntimeError):
            build_plus(ctx)
        sf = SafeField(None, ctx.instruction, ctx.log, why="missing demo.npz")
        assert sf.stage().prompt == ctx.instruction


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
