"""Unit tests for RouteStick (rs_plus) field."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from tasks import registry, rs_plus  # noqa: E402


def _fake_obs(p, step=0):
    rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    depth = np.full((64, 64), 1000, dtype=np.int16)
    ext = np.eye(3, 4, dtype=float)
    return SimpleNamespace(
        step=step,
        p=np.asarray(p, dtype=float),
        rpy=np.array([np.pi, 0.0, 0.0]),
        q=np.zeros(7, dtype=float),
        finger=0.0,
        cmd_gripper=-1.0,
        rgb=rgb,
        wrist=rgb,
        depth=depth,
        extrinsic=ext,
        wrist_depth=depth,
        wrist_extrinsic=ext,
        wrist_K=np.eye(3, dtype=float),
    )


def test_registered():
    assert "RouteStick" in registry.TASKS
    assert registry.TASKS["RouteStick"].robot == "tool"
    print("ok test_registered")


def test_route_execution_and_closed_loop_recovery():
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        t = np.linspace(0.0, np.pi, 100)
        eef = np.zeros((101, 6), dtype=float)
        eef[:100, 0] = -0.1 + 0.06 * np.sin(t)
        eef[:100, 1] = -0.1 + 0.2 * (t / np.pi)
        eef[:100, 2] = 0.070
        eef[100] = eef[0]
        # Inject one NaN frame to test repair/dropping
        eef[5, :3] = np.nan
        np.savez_compressed(
            d / "demo.npz",
            rgb=np.zeros((101, 64, 64, 3), dtype=np.uint8),
            depth=np.full((101, 64, 64), 1000, dtype=np.int16),
            eef=eef,
            gripper=np.zeros((101, 2), dtype=float),
            joints=np.zeros((101, 7), dtype=float),
        )
        obs0 = _fake_obs(eef[0, :3], step=0)
        ctx = SimpleNamespace(
            task="RouteStick",
            spec=rs_plus.SPEC,
            out=d,
            dump=d,
            instruction="Follow the same path around the sticks.",
            reset={},
            episode=SimpleNamespace(obs=obs0, kin=None),
            step_limit=1300,
            regions=[],
            video_len=100,
            opts={"max_model_calls": 2, "reserve_steps": 50},
            log=lambda m: None,
            trace=lambda x: None,
            calls=[],
        )
        fld = rs_plus.build_plus(ctx)
        assert len(fld.route_pts) == 99

        # Simulate a stall on the first chunk, then normal tracking
        o = obs0
        fp0 = fld.forced_plan(o)
        assert fp0 is not None and len(fp0["points"]) > 0
        # Keep o at start (simulate stall > 2.5 cm error)
        fp_retry = fld.forced_plan(o)
        assert fp_retry is not None
        assert fld.fc.summary()

        # Now track cleanly to completion
        steps = 0
        fp = fp_retry
        while fp is not None:
            for pt in fp["points"]:
                steps += 1
                o = _fake_obs(pt, step=steps)
                fld.update(o)
            fp = fld.forced_plan(o)
            if steps > 500:
                raise AssertionError("too many steps")
        assert np.linalg.norm(o.p - fld.route_pts[-1]) < 1e-3
        led = fld.ledger()
        assert led["wp_idx"] == len(fld.route_pts)
        print("ok test_route_execution_and_closed_loop_recovery")


if __name__ == "__main__":
    test_registered()
    test_route_execution_and_closed_loop_recovery()
