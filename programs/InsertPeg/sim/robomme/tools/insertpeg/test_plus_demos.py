#!/usr/bin/env python3
"""Gate A: Offline Plus-Demo Replay + Perturbation + VLM Prompt Validation for InsertPeg."""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation as Rot

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from runtime import StepObs
from tasks import registry  # noqa: F401
from tasks import insertpeg_plus as ip
from plus_episode import write_layout_dump
import model_call

H5_PATH = Path("<DEV_ROOT>/ip/demos/h5/record_dataset_InsertPeg.h5")
SKILLS_DIR = HERE.parents[3] / "skills" / "sim" / "robomme" / "insertpeg"


def _load_demo_episode(ep_grp):
    ts = sorted([k for k in ep_grp.keys() if k.startswith("timestep_")], key=lambda s: int(s.split("_")[1]))
    n = len(ts)
    is_vid = np.array([bool(ep_grp[f"timestep_{t}/info/is_video_demo"][()]) for t in range(n)])
    vid_idx = np.where(is_vid)[0]
    exe_idx = np.where(~is_vid)[0]
    v0, v1 = int(vid_idx[0]), int(vid_idx[-1])
    e0, e1 = int(exe_idx[0]), int(exe_idx[-1])

    def _pack(t):
        o = ep_grp[f"timestep_{t}/obs"]
        return {
            "rgb": np.asarray(o["front_rgb"][()]),
            "wrist": np.asarray(o["wrist_rgb"][()]),
            "depth": np.asarray(o["front_depth"][()], dtype=float).squeeze(),
            "extrinsic": np.asarray(o["front_camera_extrinsic"][()], dtype=float),
            "wrist_depth": np.asarray(o["wrist_depth"][()], dtype=float).squeeze(),
            "wrist_extrinsic": np.asarray(o["wrist_camera_extrinsic"][()], dtype=float),
            "wrist_intrinsics": np.asarray(ep_grp["setup/wrist_camera_intrinsic"][()], dtype=float),
            "eef": np.asarray(o["eef_state"][()], dtype=float).ravel()[:6],
            "joints": np.asarray(o["joint_state"][()], dtype=float).ravel()[:7],
            "finger": float(np.asarray(o["gripper_state"][()], dtype=float).ravel()[0]),
            "src_index": t,
        }

    vid_frames = [_pack(t) for t in range(v0, v1 + 1)]
    reset_pkt = _pack(e0)
    goal_raw = ep_grp["setup/task_goal"][()]
    goal = goal_raw[0].decode() if isinstance(goal_raw, np.ndarray) and isinstance(goal_raw[0], bytes) else str(goal_raw)
    demo_npz = {
        "rgb": np.stack([f["rgb"] for f in vid_frames] + [reset_pkt["rgb"]]),
        "depth": np.stack([f["depth"].astype(np.int16) for f in vid_frames] + [reset_pkt["depth"].astype(np.int16)]),
        "eef": np.stack([f["eef"] for f in vid_frames] + [reset_pkt["eef"]]),
        "gripper": np.array([[f["finger"], f["finger"]] for f in vid_frames] + [[reset_pkt["finger"], reset_pkt["finger"]]]),
        "joints": np.stack([f["joints"] for f in vid_frames] + [reset_pkt["joints"]]),
        "src_index": np.array([f["src_index"] for f in vid_frames] + [reset_pkt["src_index"]]),
    }
    return {
        "diff": ep_grp["setup/difficulty"][()].decode() if isinstance(ep_grp["setup/difficulty"][()], bytes) else str(ep_grp["setup/difficulty"][()]),
        "goal": goal,
        "vid_frames": vid_frames,
        "reset_pkt": reset_pkt,
        "demo_npz": demo_npz,
        "n_vid": len(vid_frames),
        "e0": e0,
        "e1": e1,
        "ep_grp": ep_grp,
    }


def _perturb_rgb(rgb: np.ndarray, kind: str) -> np.ndarray:
    x = rgb.astype(float)
    if kind == "dim":
        x = x * 0.45
    elif kind == "bright":
        x = x * 1.55 + 25.0
    elif kind == "tint_warm":
        x = x * np.array([1.25, 0.95, 0.72])
    elif kind == "tint_blue":
        x = x * np.array([0.75, 0.92, 1.28])
    elif kind == "spot":
        H, W = x.shape[:2]
        yy, xx = np.mgrid[0:H, 0:W]
        r2 = ((xx - W * 0.55) ** 2 + (yy - H * 0.45) ** 2) / (55.0 ** 2)
        x = x + 180.0 * np.exp(-r2)[..., None]
    return np.clip(x, 0, 255).astype(np.uint8)


def _check_against_demo(ep_data, plan: ip.CompiledPlan):
    g = ep_data["ep_grp"]
    e0, e1 = ep_data["e0"], ep_data["e1"]
    eef_exe = np.array([np.asarray(g[f"timestep_{t}/obs/eef_state"][()], dtype=float).ravel()[:6] for t in range(e0, e1 + 1)])
    grip_exe = np.array([float(np.asarray(g[f"timestep_{t}/obs/gripper_state"][()], dtype=float).ravel()[0]) for t in range(e0, e1 + 1)])
    eg = int(np.where(grip_exe < 0.015)[0][0])
    p_grasp_gt = eef_exe[eg, :3]
    R_grasp_gt = Rot.from_euler("xyz", eef_exe[eg, 3:6]).as_matrix()
    R_ins_gt = Rot.from_euler("xyz", eef_exe[-1, 3:6]).as_matrix()
    ins_dir_gt = R_ins_gt[:2, 0] / np.linalg.norm(R_ins_gt[:2, 0])

    # 1. Target peg grasp XY match
    pred_grasp_xy = plan.target_peg.end_xy(plan.grasp_end, plan.grasp_frac)
    grasp_err = float(np.linalg.norm(pred_grasp_xy - p_grasp_gt[:2]))
    # 2. Grasped end matches: vector from grasp end to insert end aligns with R_grasp_gt[:, 0]!
    pred_ins_peg = plan.target_peg.insert_dir(plan.grasp_end)
    end_dot = float(pred_ins_peg @ (R_grasp_gt[:2, 0] / np.linalg.norm(R_grasp_gt[:2, 0])))
    # 3. Insertion direction angle error
    ins_ang_deg = float(np.degrees(np.arccos(np.clip(plan.ins_dir @ ins_dir_gt, -1.0, 1.0))))

    # 4. In-hand calibration check on lifted exec frame
    t_lift = e0 + eg + int(np.argmax(eef_exe[eg:min(len(eef_exe), eg + 100), 2]))
    lo = g[f"timestep_{t_lift}/obs"]
    obs_lift = StepObs(
        step=t_lift - e0,
        p=np.asarray(lo["eef_state"][()], dtype=float).ravel()[:3],
        rpy=np.asarray(lo["eef_state"][()], dtype=float).ravel()[3:6],
        q=np.asarray(lo["joint_state"][()], dtype=float).ravel()[:7],
        finger=float(np.asarray(lo["gripper_state"][()], dtype=float).ravel()[0]),
        cmd_gripper=-1.0,
        rgb=np.asarray(lo["front_rgb"][()]),
        wrist=np.asarray(lo["wrist_rgb"][()]),
        depth=np.asarray(lo["front_depth"][()], dtype=float).squeeze(),
        extrinsic=np.asarray(lo["front_camera_extrinsic"][()], dtype=float),
        wrist_depth=np.asarray(lo["wrist_depth"][()], dtype=float).squeeze(),
        wrist_extrinsic=np.asarray(lo["wrist_camera_extrinsic"][()], dtype=float),
        wrist_K=np.asarray(g["setup/wrist_camera_intrinsic"][()], dtype=float),
    )
    cal = ip.calibrate_inhand_peg(obs_lift, table_z=plan.box_e0.table_z)
    ok = (grasp_err < 0.025) and (end_dot > 0.90) and (ins_ang_deg < 4.0) and (cal is not None)
    return {
        "ok": ok,
        "grasp_err_mm": round(grasp_err * 1000.0, 2),
        "end_dot": round(end_dot, 4),
        "ins_ang_deg": round(ins_ang_deg, 2),
        "inhand_ok": cal is not None,
        "inhand": cal,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vlm", action="store_true", help="Run live high-effort VLM prompt validation via broker")
    args = ap.parse_args()

    h5 = h5py.File(H5_PATH, "r")
    total_checks, total_pass, exceptions = 0, 0, 0
    vlm_pass, vlm_total = 0, 0

    for ep_name in sorted(h5.keys()):
        ep = _load_demo_episode(h5[ep_name])
        print(f"\n=== Gate A: {ep_name} ({ep['diff']}) ===")
        # 1. Clean demo replay
        try:
            plan, _ = ip.analyze_video_and_scene(ep["demo_npz"], ep["n_vid"], ep["reset_pkt"], ep["reset_pkt"]["extrinsic"])
            res = _check_against_demo(ep, plan)
            total_checks += 1
            total_pass += int(res["ok"])
            print(f"  [clean] ok={res['ok']} grasp_err={res['grasp_err_mm']}mm end_dot={res['end_dot']} "
                  f"ins_ang={res['ins_ang_deg']}deg inhand={res['inhand_ok']} reasons={plan.evidence_reasons}")
        except Exception as exc:
            exceptions += 1
            total_checks += 1
            print(f"  [clean] EXCEPTION: {exc!r}")
            continue

        # 2. Appearance + depth perturbations on execution reset frame
        rng = np.random.default_rng(42)
        for pkind in ("dim", "bright", "tint_warm", "tint_blue", "spot", "depth_noise"):
            total_checks += 1
            try:
                rp = dict(ep["reset_pkt"])
                if pkind == "depth_noise":
                    rp["depth"] = np.clip(rp["depth"] + rng.normal(0.0, 1.5, rp["depth"].shape), 0, 5000)
                else:
                    rp["rgb"] = _perturb_rgb(rp["rgb"], pkind)
                p2, _ = ip.analyze_video_and_scene(ep["demo_npz"], ep["n_vid"], rp, rp["extrinsic"])
                r2 = _check_against_demo(ep, p2)
                total_pass += int(r2["ok"])
                print(f"  [{pkind:11s}] ok={r2['ok']} grasp_err={r2['grasp_err_mm']}mm end_dot={r2['end_dot']} ins_ang={r2['ins_ang_deg']}deg")
            except Exception as exc:
                exceptions += 1
                print(f"  [{pkind:11s}] EXCEPTION: {exc!r}")

        # 3. Optional live high-effort VLM prompt validation (M4.4)
        if args.vlm:
            vlm_total += 1
            with tempfile.TemporaryDirectory(prefix=f"gatea_{ep_name}_") as td:
                root = Path(td)
                d = root / "ep0"
                write_layout_dump(d, ep["vid_frames"], ep["reset_pkt"], ep["goal"], task="InsertPeg")
                ip.render_compile_evidence(d, plan, ep["demo_npz"], ep["n_vid"], ep["reset_pkt"], ep["reset_pkt"]["extrinsic"])
                os.environ["COMPILE_EFFORT"] = "high"
                os.environ["COMPILE_TIMEOUT"] = "110"
                os.environ["COMPASS_LLM_BROKER_INLINE"] = "1"
                calls = []
                t0 = time.time()
                ans = model_call.call_skill(root, SKILLS_DIR, print, calls, kind="gatea_vlm", retries=1, max_calls=2)
                dt = time.time() - t0
                kin_t = (plan.target_peg.id, plan.grasp_end, plan.ins_side_label)
                vlm_t = (ans.get("target_peg_id"), ans.get("grasp_end"), ans.get("insert_side")) if isinstance(ans, dict) else None
                ok_v = bool(isinstance(ans, dict) and ans.get("confident") and vlm_t == kin_t)
                vlm_pass += int(ok_v)
                print(f"  [VLM high] ok={ok_v} dt={dt:.1f}s vlm={vlm_t} expected={kin_t} notes={ans.get('notes','') if isinstance(ans, dict) else ans}")

    print(f"\n=== GATE A SUMMARY ===")
    print(f"Replay+Perturb checks: {total_pass}/{total_checks} passed, exceptions={exceptions}")
    if args.vlm:
        print(f"VLM high-effort validation: {vlm_pass}/{vlm_total} exact match")
    sys.exit(0 if (total_pass == total_checks and exceptions == 0 and (not args.vlm or vlm_pass == vlm_total)) else 1)


if __name__ == "__main__":
    main()
