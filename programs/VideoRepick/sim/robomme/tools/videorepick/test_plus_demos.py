#!/usr/bin/env python3
"""Gate A: Offline Plus-demo replay & VLM validation for VideoRepick (0 Plus starts).

Tests the exact runtime compile_videorepick() pipeline over all 3 released Plus H5 demos:
  1. Standard 512-frame downsampled replay (matching RUNTIME.md)
  2. Harsh 256-frame downsampled replay
  3. Perturbed appearance + depth-noise replay (dim, greyscale, +2mm depth noise)
  4. Optional live high-effort VLM validation (--vlm) via COMPASS_LLM_BROKER
"""
import argparse
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tasks import registry  # noqa: F401
from tasks.videorepick_plus import VRVLMVerifier, compile_videorepick

H5_PATH = Path("<DEV_ROOT>/vr/demos/h5/record_dataset_VideoRepick.h5")


def load_demo_packets(g, max_vid_frames=512, perturb=None):
    ts = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda x: int(x.split("_")[1]))
    demo_flags = [bool(g[k]["info"]["is_video_demo"][()]) for k in ts]
    n_demo = sum(demo_flags)
    goal = g["setup"]["task_goal"][()][0]
    if isinstance(goal, bytes):
        goal = goal.decode()
    diff = g["setup"]["difficulty"][()]
    if isinstance(diff, bytes):
        diff = diff.decode()
    fK = np.asarray(g["setup"]["front_camera_intrinsic"][()], dtype=float)
    wK = np.asarray(g["setup"]["wrist_camera_intrinsic"][()], dtype=float)

    rng = np.random.default_rng(42)

    def make_pkt(t_idx):
        o = g[ts[t_idx]]["obs"]
        rgb = np.asarray(o["front_rgb"][()], dtype=np.uint8)
        wrgb = np.asarray(o["wrist_rgb"][()], dtype=np.uint8)
        dep = np.asarray(o["front_depth"][()], dtype=np.float64).squeeze()
        wdep = np.asarray(o["wrist_depth"][()], dtype=np.float64).squeeze()
        if perturb == "grey_dim":
            rgb = np.clip(rgb.mean(-1, keepdims=True) * 0.45, 0, 255).repeat(3, -1).astype(np.uint8)
            wrgb = np.clip(wrgb.mean(-1, keepdims=True) * 0.45, 0, 255).repeat(3, -1).astype(np.uint8)
        elif perturb == "depth_noise":
            dep = np.where(dep > 0, dep + rng.normal(0.0, 2.0, dep.shape), 0.0)
            wdep = np.where(wdep > 0, wdep + rng.normal(0.0, 2.0, wdep.shape), 0.0)
        return {
            "rgb": rgb,
            "wrist": wrgb,
            "depth": dep,
            "wrist_depth": wdep,
            "extrinsic": np.asarray(o["front_camera_extrinsic"][()], dtype=float),
            "wrist_extrinsic": np.asarray(o["wrist_camera_extrinsic"][()], dtype=float),
            "intrinsics": fK,
            "wrist_intrinsics": wK,
            "joints": np.asarray(o["joint_state"][()], dtype=float)[:7],
            "eef": np.asarray(o["eef_state"][()], dtype=float)[:6],
            "finger": float(np.asarray(o["gripper_state"][()], dtype=float).mean()),
            "src_index": int(t_idx),
        }

    vid_idxs = np.unique(np.round(np.linspace(0, n_demo - 1, min(max_vid_frames, n_demo))).astype(int))
    video_frames = [make_pkt(int(i)) for i in vid_idxs]
    reset_frame = make_pkt(n_demo)

    # Observed expert targets from execution trajectory (public trajectory only)
    exec_eefs = np.array([np.asarray(g[ts[t]]["obs"]["eef_state"][()], dtype=float).ravel() for t in range(n_demo, len(ts))])
    exec_f = np.array([float(np.asarray(g[ts[t]]["obs"]["gripper_state"][()], dtype=float).mean()) for t in range(n_demo, len(ts))])
    closed = np.where(exec_f < 0.030)[0]
    expert_pick1_xy = exec_eefs[closed[0], :2]
    expert_btn_xy = exec_eefs[-1, :2]
    return diff, goal, video_frames, reset_frame, expert_pick1_xy, expert_btn_xy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vlm", action="store_true", help="Run live high-effort VLM verification on all 3 demos")
    args = ap.parse_args()

    os.environ.setdefault("COMPASS_LLM_BROKER", "http://127.0.0.1:8770")
    os.environ.setdefault("COMPASS_LLM_BROKER_INLINE", "1")

    modes = [
        ("512f_clean", 512, None, False),
        ("256f_clean", 256, None, False),
        ("512f_grey_dim", 512, "grey_dim", False),
        ("512f_depth_noise", 512, "depth_noise", False),
    ]
    if args.vlm:
        modes.append(("512f_VLM_HIGH", 512, None, True))

    all_ok = True
    with h5py.File(H5_PATH, "r") as f:
        for mode_name, n_max, perturb, use_vlm in modes:
            print(f"\n================ GATE A MODE: {mode_name} ================")
            for ep in sorted(f.keys()):
                t0 = time.time()
                diff, goal, vid, rst, exp_pick, exp_btn = load_demo_packets(f[ep], n_max, perturb)
                vlm = VRVLMVerifier(max_calls=6, effort="high", timeout=110, enabled=use_vlm, log=print)
                geom, tgt_xy, dists, rep, meta = compile_videorepick(vid, rst, goal, vlm, log=print)
                wall = time.time() - t0
                tgt_err = float(np.linalg.norm(tgt_xy - exp_pick)) * 1000.0
                btn_err = float(np.linalg.norm(geom.button_xy - exp_btn)) * 1000.0
                ok = (tgt_err < 25.0) and (btn_err < 25.0) and (rep == 2)
                all_ok = all_ok and ok
                print(
                    f"  [{ 'PASS' if ok else 'FAIL' }] {ep} ({diff}): wall={wall:.1f}s "
                    f"tgt_err={tgt_err:.1f}mm btn_err={btn_err:.1f}mm rep={rep} "
                    f"vlm_calls={vlm.n_calls} notes={meta['vlm_notes']} risky={meta['risky_events']}"
                )
    print("\nGATE A OVERALL:", "PASS" if all_ok else "FAIL")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
