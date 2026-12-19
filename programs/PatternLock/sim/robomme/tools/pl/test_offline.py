#!/usr/bin/env python3
"""Offline unit & 25-demo replay verification suite for PatternLock (zero simulator calls)."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

CODE_DIR = Path(__file__).resolve().parents[2]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from field import EPS_BUMP  # noqa: E402
from tasks import registry  # noqa: E402
from tasks import pl_plus  # noqa: E402
from tasks.safe_field import SafeField  # noqa: E402

H5_PATH = Path("$ROBOMME_STD_DIR/tasks/t1_pl/demos/record_dataset_PatternLock.h5")


def _gt_grid(difficulty: str) -> np.ndarray:
    if difficulty == "easy":
        xs, ys = np.array([-0.20, -0.10, 0.00]), np.array([-0.10, 0.00, 0.10])
    elif difficulty == "medium":
        xs, ys = np.array([-0.25, -0.15, -0.05, 0.05]), np.array([-0.15, -0.05, 0.05, 0.15])
    else:
        xs, ys = np.array([-0.30, -0.20, -0.10, 0.00, 0.10]), np.array([-0.20, -0.10, 0.00, 0.10, 0.20])
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    return np.stack([gx.ravel(), gy.ravel()], axis=1)


def _visited_sequence(xy: np.ndarray, grid: np.ndarray, hit_radius: float = 0.025) -> list[int]:
    seq: list[int] = []
    for p in xy:
        d = np.linalg.norm(grid - p, axis=1)
        idx = int(np.argmin(d))
        if d[idx] < hit_radius and (not seq or seq[-1] != idx):
            seq.append(idx)
    return seq


def _make_ctx_from_h5_ep(ep, dump_dir: Path, drop_eef: bool = False):
    is_demo = ep["is_demo"][:].astype(bool)
    demo_idx = np.nonzero(is_demo)[0]
    t0 = int(np.nonzero(~is_demo)[0][0])
    sel = np.append(demo_idx, t0)

    rgb = ep["front_rgb"][sel]
    depth = ep["front_depth"][sel]
    eef = ep["tcp"][sel].astype(float)
    if drop_eef:
        eef = np.full_like(eef, np.nan)
    joints = ep["joints"][sel].astype(float)
    fingers = ep["fingers"][sel].astype(float)

    dump_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        dump_dir / "demo.npz",
        rgb=rgb,
        depth=depth,
        eef=eef,
        gripper=fingers,
        joints=joints,
        src_index=np.arange(len(sel)),
    )
    reset_pkt = {
        "rgb": ep["front_rgb"][t0],
        "depth": ep["front_depth"][t0],
        "extrinsic": ep["front_extrinsic"][t0].astype(float),
        "intrinsics": ep["front_K"][:].astype(float),
        "joints": ep["joints"][t0].astype(float),
        "eef": ep["tcp"][t0].astype(float),
        "finger": float(ep["fingers"][t0, 0]),
    }
    return SimpleNamespace(
        task="PatternLock",
        spec=registry.get("PatternLock"),
        dump=dump_dir,
        instruction=str(ep.attrs["goal"]),
        reset=reset_pkt,
        episode=None,
        step_limit=1300,
        regions=[],
        video_len=len(demo_idx),
        opts={"max_model_calls": 0},
        log=None,
        trace=None,
    )


def test_registry_patternlock():
    spec = registry.get("PatternLock")
    assert spec.name == "PatternLock"
    assert spec.robot == "tool"
    assert spec.build_plus == "tasks.pl_plus:build_plus"
    assert spec.opts.get("max_model_calls") == 0
    fn = registry.resolve(spec.build_plus)
    assert fn is pl_plus.build_plus


def test_all_25_demos_compile_and_replay():
    assert H5_PATH.exists(), f"Missing H5 file: {H5_PATH}"
    rng = np.random.default_rng(42)

    max_wp_err_eef = 0.0
    max_wp_err_fk = 0.0
    max_replay_steps = 0
    exact_compile = 0
    exact_fk = 0
    exact_replay = 0
    total_eps = 0

    with h5py.File(H5_PATH, "r") as f, tempfile.TemporaryDirectory() as td:
        ep_keys = sorted(f.keys(), key=lambda s: int(s.split("_")[1]))
        total_eps = len(ep_keys)
        assert total_eps == 25

        for ek in ep_keys:
            ep = f[ek]
            diff = str(ep.attrs["difficulty"])
            grid = _gt_grid(diff)
            is_demo = ep["is_demo"][:].astype(bool)
            e_xy = ep["tcp"][~is_demo, :2]
            gt_seq = _visited_sequence(e_xy, grid)
            gt_pts = grid[gt_seq]

            # 1. Primary compilation from demo.npz (eef)
            ctx = _make_ctx_from_h5_ep(ep, Path(td) / ek / "eef", drop_eef=False)
            field_obj = pl_plus.build_plus(ctx)
            assert field_obj.source == "demo_eef"
            assert field_obj.ledger()["model_calls"] == 0
            assert len(field_obj.waypoints) == len(gt_pts), f"{ek}: {len(field_obj.waypoints)} != {len(gt_pts)}"
            errs = np.linalg.norm(field_obj.waypoints[:, :2] - gt_pts, axis=1)
            max_wp_err_eef = max(max_wp_err_eef, float(errs.max()))
            assert errs.max() < 0.015, f"{ek}: max waypoint err {errs.max():.4f}m >= 1.5cm"
            exact_compile += 1

            # Verify every stage geometry has zero bump value at its own goal
            for st in field_obj._stages:
                assert float(st.phi(st.goal)) < EPS_BUMP, f"{ek} stage {st.name}: bump overlaps goal"
                assert st.gripper == -1.0

            # 2. Secondary compilation from demo.npz (joints + Panda FK fallback)
            ctx_fk = _make_ctx_from_h5_ep(ep, Path(td) / ek / "fk", drop_eef=True)
            field_fk = pl_plus.build_plus(ctx_fk)
            assert field_fk.source == "demo_joints_fk"
            assert len(field_fk.waypoints) == len(gt_pts)
            errs_fk = np.linalg.norm(field_fk.waypoints[:, :2] - gt_pts, axis=1)
            max_wp_err_fk = max(max_wp_err_fk, float(errs_fk.max()))
            assert errs_fk.max() < 0.015, f"{ek} (FK): max err {errs_fk.max():.4f}m"
            exact_fk += 1

            # 3. Closed-loop kinematic replay through SafeField with PD lag + noise
            sf = SafeField(field_obj, ctx.instruction)
            p = ctx.reset["eef"][:3].copy()
            traj = [p[:2].copy()]
            plan: list[np.ndarray] = []
            steps = 0
            while steps < 1300 and sf.stage().name != "done":
                o = SimpleNamespace(step=steps, p=p.copy())
                if not plan:
                    fp = sf.forced_plan(o)
                    assert fp is not None
                    assert all(g == -1.0 for g in fp["grippers"])
                    plan = [np.asarray(pt, dtype=float) for pt in fp["points"]]
                cmd_p = plan.pop(0)
                assert sf.gripper(o, 1.0) == -1.0
                # Simulate 1-step PD lag + 0.5 mm noise
                p = 0.65 * cmd_p + 0.35 * p + rng.normal(0.0, 0.0005, size=3)
                steps += 1
                traj.append(p[:2].copy())
                sf.update(SimpleNamespace(step=steps, p=p.copy()))
                if sf.stage_changed():
                    plan.clear()

            assert sf.failed is None, f"{ek}: SafeField failed: {sf.failed}"
            assert sf.stage().name == "done", f"{ek}: did not reach done in {steps} steps"
            assert steps < 500, f"{ek}: took too many steps ({steps})"
            max_replay_steps = max(max_replay_steps, steps)

            replay_seq = _visited_sequence(np.asarray(traj), grid, hit_radius=0.025)
            assert replay_seq == gt_seq, f"{ek}: replay seq {replay_seq} != gt {gt_seq}"
            exact_replay += 1

    print(
        f"\nOffline 25-demo summary: compile={exact_compile}/{total_eps} "
        f"(max_err={max_wp_err_eef * 1000:.2f}mm), "
        f"fk_fallback={exact_fk}/{total_eps} (max_err={max_wp_err_fk * 1000:.2f}mm), "
        f"replay={exact_replay}/{total_eps} (max_steps={max_replay_steps})"
    )


def test_stagnation_retry_and_terminal_recenter():
    wps = np.array([[-0.10, 0.10, 0.07], [-0.10, 0.00, 0.07]], dtype=float)
    fld = pl_plus.PatternLockField(wps, wps[0], "retrace the pattern")
    assert fld.stage().name == "trace_0"

    # Simulate 121 stagnant steps away from target -> triggers retry
    stuck = SimpleNamespace(step=0, p=np.array([-0.10, 0.08, 0.07]))
    events = []
    for s in range(122):
        stuck.step = s
        events.extend(fld.update(stuck))
    assert any("retry waypoint 0" in e for e in events)
    assert fld.retry.count("wp_0") == 1

    # Reach target -> transitions to done
    at_goal = SimpleNamespace(step=123, p=np.array([-0.10, 0.00, 0.07]))
    ev = fld.update(at_goal)
    assert any("reached waypoint 0" in e for e in ev)
    assert fld.stage().name == "done"

    # Hold 40 steps at done -> triggers terminal micro-recenter
    for s in range(40):
        fld.update(SimpleNamespace(step=124 + s, p=np.array([-0.10, 0.00, 0.07])))
    fp = fld.forced_plan(SimpleNamespace(step=165, p=np.array([-0.10, 0.00, 0.07])))
    assert fp["name"] == "final recenter"


if __name__ == "__main__":
    raise SystemExit(pytest.main(["-s", __file__]))
