#!/usr/bin/env python3
"""Offline verification & unit test suite for InsertPeg (Tier 1, 0 simulator rollouts)."""
from __future__ import annotations

import math
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pytest

CODE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_DIR))

from field import chunk_decision, correction_path  # noqa: E402
from tasks import registry  # noqa: E402
from tasks import ip_plus  # noqa: E402
from tasks.safe_field import SafeField  # noqa: E402

H5_PATH = Path("$ROBOMME_STD_DIR/tasks/t1_ip/demos/record_dataset_InsertPeg.h5")


@dataclass
class DummyObs:
    step: int
    p: np.ndarray
    rpy: np.ndarray
    q: np.ndarray
    finger: float
    cmd_gripper: float = 1.0
    rgb: np.ndarray = None
    wrist: np.ndarray = None
    depth: np.ndarray = None
    extrinsic: np.ndarray = None


class DummyEpisode:
    def __init__(self, home_quat):
        self.home_quat = np.asarray(home_quat, dtype=float).copy()
        self.restore_orientation = True
        self.kin = None


class DummyCtx:
    def __init__(self, dump: Path, instruction: str, reset: dict, ep: DummyEpisode, video_len: int):
        self.task = "InsertPeg"
        self.spec = registry.get("InsertPeg")
        self.out = dump.parent
        self.dump = dump
        self.instruction = instruction
        self.reset = reset
        self.episode = ep
        self.step_limit = 1300
        self.regions = []
        self.video_len = video_len
        self.opts = dict(self.spec.opts)
        self.calls = []
        self.max_calls = 0
        self.logs = []

    def log(self, msg):
        self.logs.append(str(msg))

    def trace(self, d):
        pass


def _build_ctx_from_h5(ep_group, tmpdir: Path):
    is_demo = np.asarray(ep_group["is_demo"][:], dtype=bool)
    n_vid = int(is_demo.sum())
    exec0 = int(np.nonzero(~is_demo)[0][0])

    # Build demo.npz matching plus_episode.write_layout_dump (video + reset frame)
    idx_all = list(range(n_vid)) + [exec0]
    eef = np.asarray(ep_group["tcp"][idx_all], dtype=float)
    fingers = np.asarray(ep_group["fingers"][idx_all], dtype=float)
    joints = np.asarray(ep_group["joints"][idx_all], dtype=float)

    dump = tmpdir / "ep0"
    dump.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dump / "demo.npz", eef=eef, gripper=fingers, joints=joints)

    reset = {
        "rgb": np.asarray(ep_group["front_rgb"][exec0]),
        "depth": np.asarray(ep_group["front_depth"][exec0], dtype=float),
        "extrinsic": np.asarray(ep_group["front_extrinsic"][exec0], dtype=float),
        "intrinsics": np.asarray(ep_group["front_K"][:], dtype=float),
        "joints": np.asarray(ep_group["joints"][exec0], dtype=float),
        "eef": np.asarray(ep_group["tcp"][exec0], dtype=float),
        "finger": float(np.asarray(ep_group["fingers"][exec0]).ravel()[0]),
    }
    home_quat = np.asarray(ep_group["tcp_quaternion_wxyz"][exec0], dtype=float)
    ep = DummyEpisode(home_quat=home_quat)
    goal = str(ep_group.attrs["goal"])
    ctx = DummyCtx(dump=dump, instruction=goal, reset=reset, ep=ep, video_len=n_vid)
    return ctx, is_demo, exec0


def test_registry_insert_peg():
    spec = registry.get("InsertPeg")
    assert spec.name == "InsertPeg"
    assert spec.robot == "gripper"
    assert spec.skill is None
    assert spec.opts.get("max_model_calls") == 0
    fn = registry.resolve(spec.build_plus)
    assert fn is ip_plus.build_plus


def test_all_25_demos_compile_localization_and_replay():
    assert H5_PATH.exists(), f"missing H5 file: {H5_PATH}"
    grasp_errs, insert_errs, g_qerrs, i_qerrs = [], [], [], []
    with h5py.File(H5_PATH, "r") as f:
        ep_names = sorted(f.keys(), key=lambda s: int(s.split("_")[1]))
        assert len(ep_names) == 25
        for name in ep_names:
            ep_g = f[name]
            with tempfile.TemporaryDirectory() as td:
                ctx, is_demo, exec0 = _build_ctx_from_h5(ep_g, Path(td))
                field_obj = ip_plus.build_plus(ctx)
                assert len(ctx.calls) == 0

                mem = field_obj.mem
                assert mem.box_verified, f"{name}: box not verified"
                assert mem.peg_verified, f"{name}: target peg not verified"

                # Compare against expert execution trajectory
                etcp = np.asarray(ep_g["tcp"][~is_demo], dtype=float)
                ef = np.asarray(ep_g["fingers"][~is_demo], dtype=float)[:, 0]
                eq = np.asarray(ep_g["tcp_quaternion_wxyz"][~is_demo], dtype=float)
                ec = np.nonzero(ef < 0.032)[0]
                eg_i, er_i = int(ec[0]), int(ec[-1])

                g_err = float(np.linalg.norm(mem.p_grasp[:2] - etcp[eg_i, :2]))
                r_err = float(np.linalg.norm(mem.p_insert[:2] - etcp[er_i, :2]))
                grasp_errs.append(g_err)
                insert_errs.append(r_err)
                assert g_err < 0.015, f"{name}: grasp XY err {g_err*1000:.1f}mm >= 15mm"
                assert r_err < 0.015, f"{name}: insert XY err {r_err*1000:.1f}mm >= 15mm"

                # Check quaternion accuracy against recorded wxyz
                gq_err = ip_plus._q_angle_deg(field_obj.grasp_quat, eq[eg_i])
                epk = eg_i + int(np.argmax(etcp[eg_i : er_i + 1, 2]))
                ez_after = etcp[epk : er_i + 1, 2]
                ez_low = float(np.quantile(ez_after[ez_after < 0.07], 0.35))
                epre = epk + int(np.nonzero(ez_after <= ez_low + 0.008)[0][0])
                iq_err = ip_plus._q_angle_deg(field_obj.insert_quat, eq[epre])
                g_qerrs.append(gq_err)
                i_qerrs.append(iq_err)
                assert gq_err < 3.0, f"{name}: grasp quat err {gq_err:.2f}deg"
                assert iq_err < 3.0, f"{name}: insert quat err {iq_err:.2f}deg"

                # Verify stage geometry & bumps do not overlap stage goal
                st0 = field_obj.stage()
                assert st0.phi(st0.goal) < 1e-6, f"{name}: bump overlaps approach goal"

                # Offline 5-stage replay wrapped in SafeField
                sf = SafeField(field_obj, ctx.instruction)
                p0 = ctx.reset["eef"][:3]
                rpy0 = ctx.reset["eef"][3:6]
                q0 = ctx.reset["joints"]
                o = DummyObs(step=0, p=p0, rpy=rpy0, q=q0, finger=0.04, cmd_gripper=1.0)

                # Stage 1: approach_peg -> forced_plan -> arrive
                fp = sf.forced_plan(o)
                assert fp is not None and "approach" in fp["name"]
                assert sf.gripper(o, -1.0) == 1.0
                p_end = np.asarray(fp["points"][-1])
                o = DummyObs(step=1, p=p_end, rpy=mem.rpy_grasp, q=q0, finger=0.04, cmd_gripper=1.0)
                sf.update(o)
                assert sf.stage().name == "grasp_peg"
                assert sf.stage().phi(sf.stage().goal) < 1e-6

                # Verify chunk_decision + correction_path inside grasp_peg
                dec = chunk_decision(sf.stage(), o.p, np.tile(sf.stage().goal, (16, 1)))
                assert dec["accept"] is True
                cpath, _ = correction_path(sf.stage(), o.p, 16)
                assert cpath.shape == (16, 3)

                # Stage 2: grasp_peg -> 4 steps of holding -> lift_peg
                for s in range(4):
                    o = DummyObs(step=2 + s, p=mem.p_grasp.copy(), rpy=mem.rpy_grasp, q=q0, finger=0.0088, cmd_gripper=-1.0)
                    sf.update(o)
                assert sf.stage().name == "lift_peg"
                assert sf.gripper(o, 1.0) == -1.0

                # Stage 3: lift_peg -> forced_plan -> align_pre_insert
                fp = sf.forced_plan(o)
                assert fp is not None and "lift" in fp["name"]
                o = DummyObs(step=10, p=np.asarray(fp["points"][-1]), rpy=mem.rpy_grasp, q=q0, finger=0.0088, cmd_gripper=-1.0)
                sf.update(o)
                assert sf.stage().name == "align_pre_insert"

                # Stage 4: align_pre_insert -> forced_plan -> insert_peg
                fp = sf.forced_plan(o)
                assert fp is not None and "pre-insert" in fp["name"]
                o = DummyObs(step=20, p=np.asarray(fp["points"][-1]), rpy=mem.rpy_pre, q=q0, finger=0.0088, cmd_gripper=-1.0)
                sf.update(o)
                assert sf.stage().name == "insert_peg"

                # Stage 5: insert_peg -> forced_plan
                fp = sf.forced_plan(o)
                assert fp is not None and "contact: insert" in fp["name"]
                led = sf.ledger()
                assert led["policy_fallback"] is None
                assert led["field_errors"] == []

    print(
        f"\n[25/25 PASS] max_grasp_err={max(grasp_errs)*1000:.2f}mm, "
        f"max_insert_err={max(insert_errs)*1000:.2f}mm, "
        f"max_grasp_qerr={max(g_qerrs):.2f}deg, max_insert_qerr={max(i_qerrs):.2f}deg"
    )


def _make_synthetic_field():
    mem = ip_plus.InsertPegMemory(
        p_grasp=np.array([0.0, -0.15, 0.010]),
        rpy_grasp=np.array([-math.pi, 0.0, 0.0]),
        q_grasp=np.full(7, np.nan),
        p_pre=np.array([0.0, 0.05, 0.040]),
        rpy_pre=np.array([-math.pi, 0.0, math.pi / 2]),
        q_pre=np.full(7, np.nan),
        p_insert=np.array([0.0, 0.15, 0.040]),
        u_insert=np.array([0.0, 1.0]),
        z_lift=0.195,
        z_ins=0.040,
        f_hold=0.0088,
        grasp_idx=75,
        peak_idx=110,
        pre_idx=180,
        end_idx=220,
        home_yaw=0.0,
        box_xy=np.array([0.0, 0.20]),
        box_top=0.085,
        other_pegs_xy=[np.array([-0.15, -0.15])],
        peg_verified=True,
        box_verified=True,
    )
    ep = DummyEpisode(home_quat=[0.0, 1.0, 0.0, 0.0])
    ctx = DummyCtx(dump=Path("/tmp"), instruction="insert peg", reset={}, ep=ep, video_len=220)
    return ip_plus.InsertPegField(ctx, mem)


def test_rigid_body_grasp_compensation():
    f = _make_synthetic_field()
    # Grasp shifted by +10 mm in +X, +5 mm in Z, and +5 deg in yaw.
    # Since yaw_pre - yaw_grasp = +90 deg, +10 mm in +X rotates to +10 mm in +Y!
    o = DummyObs(
        step=10,
        p=np.array([0.010, -0.15, 0.015]),
        rpy=np.array([-math.pi, 0.0, math.radians(5.0)]),
        q=np.zeros(7),
        finger=0.0088,
        cmd_gripper=-1.0,
    )
    f._apply_grasp_compensation(o)
    assert np.allclose(f._p_pre_act, [0.0, 0.060, 0.045], atol=1e-5)
    assert np.allclose(f._p_ins_act, [0.0, 0.160, 0.045], atol=1e-5)
    assert abs(ip_plus._q_angle_deg(f._insert_quat_act, f.insert_quat) - 5.0) < 0.2


def test_empty_close_and_hover_recovery():
    f = _make_synthetic_field()
    f._enter("grasp_peg")
    # 1st empty close (6 steps) -> retract
    for s in range(6):
        o = DummyObs(step=s, p=np.array([0.0, -0.15, 0.012]), rpy=np.array([-math.pi, 0, 0]), q=np.zeros(7), finger=0.001, cmd_gripper=-1.0)
        f.update(o)
    fp = f.forced_plan(o)
    assert fp is not None and "retract" in fp["name"]

    # 2nd empty close (6 steps) -> precision contact grasp fallback
    for s in range(6):
        f.update(o)
    fp = f.forced_plan(o)
    assert fp is not None and "contact:" in fp["name"]

    # Hover timeout -> contact grasp fallback
    f2 = _make_synthetic_field()
    f2._enter("grasp_peg")
    oh = DummyObs(step=0, p=np.array([0.0, -0.15, 0.12]), rpy=np.array([-math.pi, 0, 0]), q=np.zeros(7), finger=0.04, cmd_gripper=1.0)
    for s in range(75):
        f2.update(oh)
    fp2 = f2.forced_plan(oh)
    assert fp2 is not None and "contact:" in fp2["name"]


def test_drop_during_lift_and_insert_retry():
    f = _make_synthetic_field()
    f._enter("lift_peg")
    od = DummyObs(step=0, p=np.array([0.0, -0.15, 0.08]), rpy=np.array([-math.pi, 0, 0]), q=np.zeros(7), finger=0.001, cmd_gripper=-1.0)
    for _ in range(8):
        f.update(od)
    assert f.phase == "approach_peg"

    # Insert retry triggers after 90 steps without termination
    f._enter("insert_peg")
    oi = DummyObs(step=0, p=f._p_pre_act.copy(), rpy=f.mem.rpy_pre, q=np.zeros(7), finger=0.0088, cmd_gripper=-1.0)
    fp0 = f.forced_plan(oi)
    assert fp0 is not None and "try 0" in fp0["name"]
    for _ in range(90):
        f.update(oi)
    fp1 = f.forced_plan(oi)
    assert fp1 is not None and "try 1" in fp1["name"]


if __name__ == "__main__":
    raise SystemExit(pytest.main(["-v", "-s", __file__]))
