#!/usr/bin/env python3
"""Unit tests & offline dry-runs on Plus demos for InsertPeg fine skill (no simulator needed)."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from tasks import plus_geo as pg  # noqa: E402
from tasks import registry  # noqa: E402
from tasks.insert_peg_plus import (  # noqa: E402
    BoxStillThere,
    PegStillHeld,
    TargetPegStillThere,
    _dedup_pegs,
    _peg_effective_ends,
    _quat_from_topdown_yaw,
    _refine_box_top,
    _split_box_and_pegs,
    build_plus,
)
from tasks.premises import BROKEN, OK, UNKNOWN  # noqa: E402


def test_registry_spec():
    assert "InsertPeg" in registry.TASKS
    spec = registry.TASKS["InsertPeg"]
    assert spec.skill == "insert_peg"
    assert spec.injector == "tools.insert_peg.inject:make"
    print("ok test_registry_spec")


def test_quat_and_dedup():
    q = _quat_from_topdown_yaw(0.0)
    assert np.allclose(q, [0.0, 1.0, 0.0, 0.0])
    box = SimpleNamespace(id=1, xy=[0.0, 0.0], top=0.08, area=0.0085, length=0.11, width=0.09, yaw=1.57)
    p_long = SimpleNamespace(id=2, xy=[-0.10, 0.0], top=0.02, area=0.0022, length=0.108, width=0.03, yaw=0.0)
    p_short = SimpleNamespace(id=3, xy=[-0.12, 0.0], top=0.02, area=0.0012, length=0.065, width=0.03, yaw=0.0)
    p_other = SimpleNamespace(id=4, xy=[0.10, 0.15], top=0.02, area=0.0022, length=0.105, width=0.03, yaw=0.5)
    out = _dedup_pegs([box, p_short, p_long, p_other])
    assert len(out) == 3
    assert p_long in out and p_other in out and p_short not in out
    print("ok test_quat_and_dedup")


def test_occluded_peg_reconstruction():
    p_trunc = SimpleNamespace(id=2, xy=[-0.104, -0.074], top=0.02, area=0.0014, length=0.068, width=0.03, yaw=0.0)
    c, e1, e2 = _peg_effective_ends(p_trunc, np.array([0.031, -0.097]), full_len=0.108)
    # Extended toward +X (toward box at +0.031): shift = 0.5*(0.108-0.068) = +0.020 -> -0.084
    assert abs(c[0] - (-0.084)) < 1e-6
    assert abs(max(e1[0], e2[0]) - (-0.084 + 0.27 * 0.108)) < 1e-6
    print("ok test_occluded_peg_reconstruction")


def test_premises_behavior():
    # Minimal mock field for PegStillHeld and TargetPegStillThere
    st_name = ["pre_insert"]
    mock_f = SimpleNamespace(
        stage=lambda: SimpleNamespace(name=st_name[0]),
        target_peg=SimpleNamespace(xy=np.array([-0.15, 0.10]), top=0.02, length=0.105),
        pegs=[],
        box_xy=np.array([0.05, 0.0]),
    )
    p_held = PegStillHeld(mock_f)
    o_ok = SimpleNamespace(finger=0.009, p=np.array([0.0, 0.0, 0.15]))
    o_drop = SimpleNamespace(finger=0.000, p=np.array([0.0, 0.0, 0.15]))
    assert p_held.check(o_ok, 1).verdict == OK
    assert p_held.check(o_drop, 2).verdict == OK
    assert p_held.check(o_drop, 3).verdict == OK
    assert p_held.check(o_drop, 4).verdict == BROKEN

    st_name[0] = "approach_peg"
    p_there = TargetPegStillThere(mock_f)
    o_close = SimpleNamespace(p=np.array([-0.15, 0.10, 0.08]), finger=0.04)
    assert p_there.check(o_close, 1).verdict == UNKNOWN
    print("ok test_premises_behavior")


def test_offline_dry_run_on_plus_demos():
    h5_path = Path("<PLUS_DEMOS_DIR>/h5/record_dataset_InsertPeg.h5")
    if not h5_path.exists():
        print("skip test_offline_dry_run_on_plus_demos (no H5)")
        return
    import tempfile
    with h5py.File(h5_path, "r") as f, tempfile.TemporaryDirectory() as td:
        for ep_name in sorted(f.keys()):
            g = f[ep_name]
            n = len([k for k in g.keys() if k.startswith("timestep_")])
            is_vid = [bool(g[f"timestep_{t}/info/is_video_demo"][()]) for t in range(n)]
            nv = sum(is_vid)
            # Subsample demo frames up to nv + 1 (last is reset)
            idx = sorted(set(list(range(0, nv, 2)) + [nv - 1, nv]))
            rgbs = np.stack([g[f"timestep_{t}/obs/front_rgb"][()] for t in idx])
            depths = np.stack([np.squeeze(g[f"timestep_{t}/obs/front_depth"][()]).astype(np.int16) for t in idx])
            eefs = np.stack([g[f"timestep_{t}/obs/eef_state"][()] for t in idx])
            grips = np.stack([g[f"timestep_{t}/obs/gripper_state"][()] for t in idx])
            joints = np.stack([g[f"timestep_{t}/obs/joint_state"][()] for t in idx])
            dump_dir = Path(td) / ep_name / "dump" / "ep0"
            dump_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(dump_dir / "demo.npz", rgb=rgbs, depth=depths, eef=eefs, gripper=grips, joints=joints)
            ts_r = g[f"timestep_{nv}"]
            reset = {
                "rgb": ts_r["obs/front_rgb"][()],
                "depth": np.squeeze(ts_r["obs/front_depth"][()]),
                "extrinsic": ts_r["obs/front_camera_extrinsic"][()],
                "wrist": ts_r["obs/wrist_rgb"][()],
                "wrist_depth": np.squeeze(ts_r["obs/wrist_depth"][()]),
                "wrist_extrinsic": ts_r["obs/wrist_camera_extrinsic"][()],
                "wrist_intrinsics": g["setup/wrist_camera_intrinsic"][()],
                "joints": ts_r["obs/joint_state"][()],
                "eef": ts_r["obs/eef_state"][()],
                "finger": float(np.mean(ts_r["obs/gripper_state"][()])),
            }
            ep_mock = SimpleNamespace(home_quat=None, restore_orientation=True, obs=None)
            ctx = SimpleNamespace(
                task="InsertPeg",
                spec=registry.TASKS["InsertPeg"],
                out=Path(td) / ep_name,
                dump=dump_dir,
                instruction=g["setup/task_goal"][()][0].decode(),
                reset=reset,
                episode=ep_mock,
                step_limit=1000,
                regions=[],
                video_len=len(idx) - 1,
                opts={"max_model_calls": 0, "reserve_steps": 160},
                log=lambda m: None,
                trace=lambda d: None,
                skill=None,
            )
            field = build_plus(ctx)
            led = field.ledger()
            assert led["stage"] == "approach_peg"
            assert led["answer_sheet"]["calls"] == 0
            print(f"  dry-run {ep_name}: grasp_xy={np.round(field.grasp_xy,3)} ({field.near_far}), side={field.side_str}, u_app={np.round(field.u_app,3)}")
    print("ok test_offline_dry_run_on_plus_demos")


if __name__ == "__main__":
    test_registry_spec()
    test_quat_and_dedup()
    test_occluded_peg_reconstruction()
    test_premises_behavior()
    test_offline_dry_run_on_plus_demos()
