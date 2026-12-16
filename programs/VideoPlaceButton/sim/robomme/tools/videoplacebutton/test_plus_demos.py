#!/usr/bin/env python3
"""Gate A: Offline Plus-Demo Replay Test + Appearance Stress + Offline High-Effort VLM Validation.

Replays the full VideoPlaceButton perception, layout, event extraction, 2-solver swap tracking,
and High-Effort VLM verification over ALL 3 released Plus H5 demos (full rate, 512-frame runtime
subsampling, synthetic "before" queries traversing 4-slot & arm-occluded swaps, and appearance
perturbations). Zero simulator starts used; zero privileged ground truth used.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))

from tasks import vpb_perception as vp
from tasks.answer_sheet import AnswerSheet

H5_PATH = Path("<DEV_ROOT>/vpb/demos/h5/record_dataset_VideoPlaceButton.h5")


def load_demo_arrays(g, max_vid_frames: int | None = None):
    n = int(g.attrs["frames"])
    n_demo = int(g.attrs["demonstration_frames"])
    goal = g["setup"]["task_goal"][0].decode()
    diff = g["setup"]["difficulty"][()].decode()
    K = np.asarray(g["setup"]["front_camera_intrinsic"][()], dtype=float)
    ext = np.asarray(g["timestep_0"]["obs"]["front_camera_extrinsic"][()], dtype=float)

    if max_vid_frames is not None and n_demo > max_vid_frames:
        vid_idx = np.unique(np.linspace(0, n_demo - 1, max_vid_frames).round().astype(int))
    else:
        vid_idx = np.arange(n_demo, dtype=int)

    # Append reset frame (first exec frame = n_demo) just like demo.npz!
    all_idx = np.concatenate([vid_idx, [n_demo]])
    rgbs, depths, eefs, grips, joints = [], [], [], [], []
    for t in all_idx:
        obs = g[f"timestep_{int(t)}"]["obs"]
        rgbs.append(obs["front_rgb"][()])
        depths.append(obs["front_depth"][()][..., 0])
        eefs.append(obs["eef_state"][()])
        grips.append(obs["gripper_state"][()])
        joints.append(obs["joint_state"][()])

    # Extract observed expert exec grasp & release XY from exec phase of H5 (evaluation reference only!)
    ex_eef = np.array([g[f"timestep_{t}"]["obs"]["eef_state"][()][:3] for t in range(n_demo, n)])
    ex_grip = np.array([g[f"timestep_{t}"]["obs"]["gripper_state"][()][0] for t in range(n_demo, n)])
    g_idx = [i for i in range(1, len(ex_grip)) if ex_grip[i - 1] >= 0.030 and ex_grip[i] < 0.030]
    r_idx = [i for i in range(1, len(ex_grip)) if ex_grip[i - 1] < 0.030 and ex_grip[i] >= 0.030]
    obs_grasp_xy = ex_eef[g_idx[0], :2] if g_idx else None
    obs_release_xy = ex_eef[r_idx[0], :2] if r_idx else None

    return {
        "diff": diff,
        "goal": goal,
        "K": K,
        "ext": ext,
        "rgb": np.stack(rgbs),
        "depth": np.stack(depths),
        "eef": np.stack(eefs),
        "gripper": np.stack(grips),
        "joints": np.stack(joints),
        "src_index": all_idx,
        "obs_grasp_xy": obs_grasp_xy,
        "obs_release_xy": obs_release_xy,
    }


def apply_perturbation(rgb_seq, depth_seq, mode, rng):
    rgb = rgb_seq.astype(np.float32)
    depth = depth_seq.copy()
    if mode == "dim":
        rgb = np.clip(rgb * 0.35, 0, 255)
    elif mode == "bright":
        rgb = np.clip(rgb * 1.65, 0, 255)
    elif mode == "tint_warm":
        rgb = np.clip(rgb * np.array([1.3, 1.0, 0.65])[None, None, None, :], 0, 255)
    elif mode == "tint_blue":
        rgb = np.clip(rgb * np.array([0.65, 0.95, 1.35])[None, None, None, :], 0, 255)
    elif mode == "spot":
        H, W = rgb.shape[1:3]
        yy, xx = np.mgrid[0:H, 0:W]
        g1 = np.exp(-((xx - 80) ** 2 + (yy - 90) ** 2) / (2 * 55 ** 2))
        g2 = np.exp(-((xx - 185) ** 2 + (yy - 160) ** 2) / (2 * 50 ** 2))
        gain = 0.4 + 1.3 * np.clip(g1 + g2, 0, 1)
        rgb = np.clip(rgb * gain[None, :, :, None], 0, 255)
    elif mode == "depth_noise":
        noise = rng.normal(0, 2.0, size=depth.shape)
        depth = np.clip(depth.astype(np.float32) + noise, 0, 32000).astype(np.int16)
    elif mode == "wood_rings":
        # Recolor purple/pink ring bands to table-like brown wood (tests depth-first vacancy!)
        r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        is_ring = ((b > 140) & (r > 120) & (g < 145)) | ((r > 170) & (g > 75) & (g < 120) & (b > 105) & (b < 160))
        rgb[is_ring] = np.array([150.0, 102.0, 68.0], dtype=np.float32)
    return rgb.astype(np.uint8), depth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vlm", action="store_true", help="Run live offline High-Effort VLM prompt validation")
    ap.add_argument("--perturb", action="store_true", help="Run appearance/depth perturbation stress tests")
    args = ap.parse_args()

    passed, total = 0, 0
    exceptions = 0

    with h5py.File(H5_PATH, "r") as f:
        print("=== 1. Standard Replay (Full-rate 1x & Runtime 512-frame & Aggressive 330-frame) ===")
        for sub_name, max_f in [("1x_full", None), ("512_runtime", 512), ("330_stress", 330)]:
            for ep in sorted(f.keys()):
                total += 1
                t0 = time.time()
                d = load_demo_arrays(f[ep], max_vid_frames=max_f)
                try:
                    res = vp.analyze_conditioning_video(
                        d["rgb"], d["depth"], d["eef"], d["gripper"], d["joints"],
                        d["src_index"], d["ext"], d["K"], d["goal"], enable_vlm=False,
                    )
                    c_err = float(np.linalg.norm(res["cube_xy"] - d["obs_grasp_xy"])) if res["cube_xy"] is not None else 9.9
                    t_err = float(np.linalg.norm(res["target_xy"] - d["obs_release_xy"])) if res["target_xy"] is not None else 9.9
                    ok = (c_err < 0.025) and (t_err < 0.025)
                    passed += int(ok)
                    print(f"  [{'PASS' if ok else 'FAIL'}] {sub_name:11s} {ep} ({d['diff']:6s}) "
                          f"cube_err={c_err*1000:4.1f}mm tgt_err={t_err*1000:4.1f}mm "
                          f"S{res['init_slot']}->S{res['final_slot']} "
                          f"wins={res['swaps']['n_windows']} unc={len(res['swaps']['uncertain_windows'])} "
                          f"vlm_ev={res['events']['needs_vlm_event_check']} dt={time.time()-t0:.1f}s")
                except Exception as exc:
                    exceptions += 1
                    print(f"  [EXC ] {sub_name:11s} {ep}: {exc!r}")

        print("\n=== 2. Synthetic 'BEFORE' Query (Traversing 4-slot simultaneous & arm-occluded swaps!) ===")
        before_ref = {}
        for sub_name, max_f in [("1x_full", None), ("512_runtime", 512)]:
            for ep in sorted(f.keys()):
                total += 1
                d = load_demo_arrays(f[ep], max_vid_frames=max_f)
                col = vp.parse_instruction(d["goal"])["color"]
                before_goal = f"watch the video carefully, then place the {col} cube on the target where it was last placed before the button was pressed"
                res = vp.analyze_conditioning_video(
                    d["rgb"], d["depth"], d["eef"], d["gripper"], d["joints"],
                    d["src_index"], d["ext"], d["K"], before_goal, enable_vlm=False,
                )
                if sub_name == "1x_full":
                    before_ref[ep] = res["final_slot"]
                    ok = res["final_slot"] is not None
                else:
                    ok = (res["final_slot"] == before_ref[ep])
                passed += int(ok)
                unc_desc = [(w["win"], w["participating"], w["reasons"], f"S{w['cur_before']}->S{w['cur_after']}") for w in res["swaps"]["uncertain_windows"]]
                print(f"  [{'PASS' if ok else 'FAIL'}] {sub_name:11s} {ep} BEFORE: S{res['init_slot']}->S{res['final_slot']} "
                      f"(ref=S{before_ref[ep]}) wins={res['swaps']['n_windows']} unc={unc_desc}")

        if args.perturb:
            print("\n=== 3. Appearance & Depth Perturbations on 512-frame Demos (VLM-OFF geometric baseline) ===")
            rng = np.random.default_rng(42)
            for mode in ("dim", "bright", "tint_warm", "tint_blue", "spot", "depth_noise", "wood_rings"):
                m_ok = 0
                for ep in sorted(f.keys()):
                    total += 1
                    d = load_demo_arrays(f[ep], max_vid_frames=512)
                    p_rgb, p_depth = apply_perturbation(d["rgb"], d["depth"], mode, rng)
                    res = vp.analyze_conditioning_video(
                        p_rgb, p_depth, d["eef"], d["gripper"], d["joints"],
                        d["src_index"], d["ext"], d["K"], d["goal"], enable_vlm=False,
                    )
                    c_err = float(np.linalg.norm(res["cube_xy"] - d["obs_grasp_xy"])) if res["cube_xy"] is not None else 9.9
                    t_err = float(np.linalg.norm(res["target_xy"] - d["obs_release_xy"])) if res["target_xy"] is not None else 9.9
                    ok = (c_err < 0.025) and (t_err < 0.025)
                    passed += int(ok)
                    m_ok += int(ok)
                    if not ok:
                        print(f"    [FAIL] {mode} {ep}: c_err={c_err:.3f} t_err={t_err:.3f} "
                              f"anom={res['layout']['lighting_anomalous']} unc={res['events']['uncertain_reasons']}")
                print(f"  perturb={mode:12s}: {m_ok}/3 passed (VLM-OFF)")

        if args.vlm:
            print("\n=== 4. Live Offline High-Effort VLM Validation (COMPASS_LLM_BROKER, effort='high') ===")
            broker = os.environ.get("COMPASS_LLM_BROKER", "http://127.0.0.1:8770")
            cache_dir = Path("<DEV_ROOT>/vpb/work/ana/vlm_gate_a")
            cache_dir.mkdir(parents=True, exist_ok=True)
            for ep in sorted(f.keys()):
                total += 1
                d = load_demo_arrays(f[ep], max_vid_frames=512)
                sheet = AnswerSheet(broker=broker, effort="high", max_calls=6, max_seconds=360,
                                    timeout=110, retries=0, cache_dir=cache_dir, log=print)
                res = vp.analyze_conditioning_video(
                    d["rgb"], d["depth"], d["eef"], d["gripper"], d["joints"],
                    d["src_index"], d["ext"], d["K"], d["goal"], sheet=sheet, enable_vlm=True, log=print,
                )
                c_err = float(np.linalg.norm(res["cube_xy"] - d["obs_grasp_xy"])) if res["cube_xy"] is not None else 9.9
                t_err = float(np.linalg.norm(res["target_xy"] - d["obs_release_xy"])) if res["target_xy"] is not None else 9.9
                ok = (c_err < 0.025) and (t_err < 0.025)
                passed += int(ok)
                print(f"  [{'PASS' if ok else 'FAIL'}] VLM-ON 512 {ep} ({d['diff']}): "
                      f"c_err={c_err*1000:.1f}mm t_err={t_err*1000:.1f}mm stats={sheet.stats()}")

            # Also test VLM on ep1 BEFORE (4-slot simultaneous swap!) and ep2 BEFORE (arm-occluded swap!)
            for ep in ("episode_1", "episode_2"):
                total += 1
                d = load_demo_arrays(f[ep], max_vid_frames=512)
                col = vp.parse_instruction(d["goal"])["color"]
                before_goal = f"watch the video carefully, then place the {col} cube on the target where it was last placed before the button was pressed"
                sheet = AnswerSheet(broker=broker, effort="high", max_calls=6, max_seconds=360,
                                    timeout=110, retries=0, cache_dir=cache_dir, log=print)
                res = vp.analyze_conditioning_video(
                    d["rgb"], d["depth"], d["eef"], d["gripper"], d["joints"],
                    d["src_index"], d["ext"], d["K"], before_goal, sheet=sheet, enable_vlm=True, log=print,
                )
                ok = (res["final_slot"] == before_ref[ep])
                passed += int(ok)
                print(f"  [{'PASS' if ok else 'FAIL'}] VLM-ON 512 {ep} BEFORE: S{res['init_slot']}->S{res['final_slot']} "
                      f"(ref=S{before_ref[ep]}) stats={sheet.stats()}")

    print(f"\n=== GATE A SUMMARY: {passed}/{total} passed, exceptions={exceptions} ===")
    sys.exit(0 if (passed == total and exceptions == 0) else 1)


if __name__ == "__main__":
    main()
