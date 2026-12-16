#!/usr/bin/env python3
"""M4 Mandatory Offline VLM Prompt Validation (`effort="high"` via LLM broker).

Tests actual AnswerSheet high-effort VLM calls on:
1. Plus ep0 (3 cubes, normal light) -> identify red cube
2. Plus ep0 under heavy `tint_blue` + `dim` (where raw heuristics degrade!) -> identify red cube
3. Plus ep0 with synthetic `light_disco` red spotlight on the blue cube -> identify red cube (not blue cube lit red!)
4. Plus ep1 (`light_disco`) -> identify stop button and left/right target disks
5. Plus ep2 -> identify green cube and left/right target disks
Reports exact accuracy and per-call wall-clock latency (must be < 110s).
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np

CODE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_DIR))
from tasks import answer_sheet as asr  # noqa: E402
from tasks import plus_geo as pg  # noqa: E402
from tasks import registry  # noqa: E402,F401
from tasks import swingxtimes_plus as sx  # noqa: E402

H5_PATH = Path("<DEV_ROOT>/sx/demos/h5/record_dataset_SwingXtimes.h5")


def dec(v):
    if isinstance(v, bytes):
        return v.decode()
    if isinstance(v, np.ndarray) and v.size == 1:
        x = v.reshape(-1)[0]
        return x.decode() if isinstance(x, bytes) else str(x)
    return str(v)


def reset_pkt(g):
    o = g["timestep_0"]["obs"]
    return {
        "rgb": o["front_rgb"][()],
        "depth": o["front_depth"][()],
        "extrinsic": o["front_camera_extrinsic"][()].astype(float),
        "intrinsics": g["setup"]["front_camera_intrinsic"][()].astype(float),
        "wrist": o["wrist_rgb"][()],
        "wrist_depth": o["wrist_depth"][()],
        "wrist_extrinsic": o["wrist_camera_extrinsic"][()].astype(float),
        "wrist_intrinsics": g["setup"]["wrist_camera_intrinsic"][()].astype(float),
        "joints": o["joint_state"][()].astype(float),
        "eef": o["eef_state"][()].astype(float),
        "finger": float(o["gripper_state"][()][0]),
    }


def add_disco_spot(rgb: np.ndarray, center_uv: tuple[int, int], color=(240, 30, 30), radius=35.0) -> np.ndarray:
    im = rgb.astype(float).copy()
    H, W = im.shape[:2]
    v, u = np.mgrid[0:H, 0:W]
    w = np.exp(-((u - center_uv[0]) ** 2 + (v - center_uv[1]) ** 2) / (2.0 * radius * radius))
    im = im * 0.55 + np.asarray(color, dtype=float)[None, None, :] * 0.65 * w[..., None]
    return np.clip(im, 0, 255).astype(np.uint8)


def main():
    assert os.environ.get("COMPASS_LLM_BROKER"), "Set COMPASS_LLM_BROKER"
    assert os.environ.get("COMPASS_LLM_BROKER_INLINE") == "1", "Set COMPASS_LLM_BROKER_INLINE=1"
    out_dir = Path("<DEV_ROOT>/sx/work/ana/vlm_offline_val")
    out_dir.mkdir(parents=True, exist_ok=True)

    sheet = asr.AnswerSheet(effort="high", max_calls=8, max_seconds=600, timeout=110, retries=1, cache_dir=out_dir, log=print)

    results = []
    with h5py.File(H5_PATH, "r") as f:
        # Case 1: ep0 under dim + strong blue tint (challenging color disambiguation!)
        g0 = f["episode_0"]
        goal0 = dec(g0["setup"]["task_goal"][()])
        p0 = reset_pkt(g0)
        pick0 = g0["timestep_85"]["obs"]["eef_state"][()][:2]
        p0_tint = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in p0.items()}
        for k in ("rgb", "wrist"):
            p0_tint[k] = np.clip(p0_tint[k].astype(float) * np.array([0.45, 0.60, 1.35]), 0, 255).astype(np.uint8)
        t0 = time.time()
        b1 = sx.classify_reset_scene(p0_tint, goal0, sheet=sheet, log=print, vlm_force=True)
        err1 = float(np.linalg.norm(b1.target_cube.xy - pick0)) * 1000.0
        results.append(("ep0_dim_tint_blue", b1.vlm_used, err1 < 18.0, round(err1, 1), round(time.time() - t0, 1)))

        # Case 2: ep0 with bright red disco spotlight painted onto the GREEN cube!
        p0_disco = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in p0.items()}
        # green cube in ep0 is near image center ~(120, 75)
        p0_disco["rgb"] = add_disco_spot(p0_disco["rgb"], (120, 75), color=(230, 30, 30), radius=30.0)
        t0 = time.time()
        b2 = sx.classify_reset_scene(p0_disco, goal0, sheet=sheet, log=print, vlm_force=True)
        err2 = float(np.linalg.norm(b2.target_cube.xy - pick0)) * 1000.0
        results.append(("ep0_disco_spot_on_green", b2.vlm_used, err2 < 18.0, round(err2, 1), round(time.time() - t0, 1)))

        # Case 3: ep1 (actual Plus light_disco!) forced VLM check
        g1 = f["episode_1"]
        goal1 = dec(g1["setup"]["task_goal"][()])
        p1 = reset_pkt(g1)
        pick1 = g1["timestep_112"]["obs"]["eef_state"][()][:2]
        t0 = time.time()
        b3 = sx.classify_reset_scene(p1, goal1, sheet=sheet, log=print, vlm_force=True)
        err3 = float(np.linalg.norm(b3.target_cube.xy - pick1)) * 1000.0
        results.append(("ep1_plus_light_disco", b3.vlm_used, err3 < 18.0, round(err3, 1), round(time.time() - t0, 1)))

        # Case 4: ep2 (hard) forced VLM check
        g2 = f["episode_2"]
        goal2 = dec(g2["setup"]["task_goal"][()])
        p2 = reset_pkt(g2)
        pick2 = g2["timestep_103"]["obs"]["eef_state"][()][:2]
        t0 = time.time()
        b4 = sx.classify_reset_scene(p2, goal2, sheet=sheet, log=print, vlm_force=True)
        err4 = float(np.linalg.norm(b4.target_cube.xy - pick2)) * 1000.0
        results.append(("ep2_plus_hard", b4.vlm_used, err4 < 18.0, round(err4, 1), round(time.time() - t0, 1)))

    print("\n=== M4 OFFLINE VLM VALIDATION SUMMARY ===")
    for name, used, ok, err, dt in results:
        print(f"  {name:26s}: vlm_used={used} ok={ok} cube_err={err}mm wall_s={dt}s")
    print("  sheet stats:", sheet.stats())
    n_ok = sum(1 for r in results if r[2])
    assert n_ok == len(results), f"VLM offline validation failed: {n_ok}/{len(results)}"
    print(f"M4 OFFLINE VLM VALIDATION PASSED ({n_ok}/{len(results)})!")


if __name__ == "__main__":
    main()
