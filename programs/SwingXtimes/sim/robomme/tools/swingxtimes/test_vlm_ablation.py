#!/usr/bin/env python3
"""Gate B VLM-on vs VLM-off ablation on genuinely ambiguous multi-cube lighting perturbations.

Constructs 4 hard multi-cube cases on Plus ep0 (3 cubes: red, green, blue) where localized spotlights
or extreme color casts fool raw/WB heuristics (`vlm_off`), and tests whether proactive high-effort VLM
(`effort="high"`, `vlm_on`) rescues target cube identification.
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


def project_xy(xy, z, ext, K):
    p = ext[:, :3] @ np.array([xy[0], xy[1], z]) + ext[:, 3]
    u = int(round(K[0, 0] * p[0] / p[2] + K[0, 2]))
    v = int(round(K[1, 1] * p[1] / p[2] + K[1, 2]))
    return u, v


def paint_spot(rgb, uv, color, rad=26.0, strength=0.85, dim_bg=0.55):
    im = rgb.astype(float) * dim_bg
    H, W = im.shape[:2]
    v, u = np.mgrid[0:H, 0:W]
    w = np.exp(-((u - uv[0]) ** 2 + (v - uv[1]) ** 2) / (2.0 * rad * rad))
    im = im * (1.0 - 0.5 * w[..., None]) + np.asarray(color, dtype=float)[None, None, :] * strength * w[..., None]
    return np.clip(im, 0, 255).astype(np.uint8)


def main():
    assert os.environ.get("COMPASS_LLM_BROKER"), "Set COMPASS_LLM_BROKER"
    assert os.environ.get("COMPASS_LLM_BROKER_INLINE") == "1", "Set COMPASS_LLM_BROKER_INLINE=1"
    out_dir = Path("<DEV_ROOT>/sx/work/ana/vlm_ablation")
    out_dir.mkdir(parents=True, exist_ok=True)
    sheet = asr.AnswerSheet(effort="high", max_calls=8, max_seconds=600, timeout=110, retries=1, cache_dir=out_dir, log=print)

    with h5py.File(H5_PATH, "r") as f:
        g0 = f["episode_0"]
        p0 = reset_pkt(g0)
        ext_f, K_f = p0["extrinsic"], p0["intrinsics"]
        ext_w, K_w = p0["wrist_extrinsic"], p0["wrist_intrinsics"]

        # Known demo cube positions in ep0 (observed from t=0):
        # red=(0.022, 0.082), green=(-0.181, -0.018), blue=(-0.313, -0.222)
        red_xy = np.array([0.022, 0.082])
        green_xy = np.array([-0.181, -0.018])
        blue_xy = np.array([-0.313, -0.222])

        cases = []
        # Case 1: Ask for red cube; paint strong red spotlight onto GREEN cube + dark shadow over red cube
        c1 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in p0.items()}
        c1["rgb"] = paint_spot(c1["rgb"], project_xy(green_xy, 0.04, ext_f, K_f), (255, 10, 10), rad=28, strength=0.95, dim_bg=0.45)
        c1["wrist"] = paint_spot(c1["wrist"], project_xy(green_xy, 0.04, ext_w, K_w), (255, 10, 10), rad=28, strength=0.95, dim_bg=0.45)
        cases.append(("red_spot_on_green", c1, "pick up the red cube, move it to the right-side target and then to the left-side target, repeating six times, then press the button", red_xy))

        # Case 2: Ask for blue cube; paint bright blue spotlight onto RED cube + warm tint
        c2 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in p0.items()}
        c2["rgb"] = paint_spot(c2["rgb"], project_xy(red_xy, 0.04, ext_f, K_f), (15, 20, 255), rad=30, strength=0.95, dim_bg=0.50)
        c2["wrist"] = paint_spot(c2["wrist"], project_xy(red_xy, 0.04, ext_w, K_w), (15, 20, 255), rad=30, strength=0.95, dim_bg=0.50)
        cases.append(("blue_spot_on_red", c2, "pick up the blue cube, move it to the left-side target and then to the right-side target, repeating four times, then press the button", blue_xy))

        # Case 3: Ask for green cube; paint bright green spotlight onto BLUE cube + dim scene
        c3 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in p0.items()}
        c3["rgb"] = paint_spot(c3["rgb"], project_xy(blue_xy, 0.04, ext_f, K_f), (15, 255, 15), rad=28, strength=0.95, dim_bg=0.45)
        c3["wrist"] = paint_spot(c3["wrist"], project_xy(blue_xy, 0.04, ext_w, K_w), (15, 255, 15), rad=28, strength=0.95, dim_bg=0.45)
        cases.append(("green_spot_on_blue", c3, "pick up the green cube, move it to the right-side target and then to the left-side target, repeating five times, then press the button", green_xy))

        # Case 4: Strong red+green ambient wash (orange/yellow wash) asking for green cube
        c4 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in p0.items()}
        for k in ("rgb", "wrist"):
            im = c4[k].astype(float)
            im = im * np.array([1.45, 0.65, 0.40]) + np.array([45.0, 25.0, 0.0])
            c4[k] = np.clip(im, 0, 255).astype(np.uint8)
        cases.append(("heavy_amber_wash_green", c4, "pick up the green cube, move it to the left-side target and then to the right-side target, repeating three times, then press the button", green_xy))

        off_ok, on_ok = 0, 0
        print("\n=== GATE B: VLM-OFF vs VLM-ON (effort=high) ABLATION ===")
        for name, pkt, goal, true_xy in cases:
            b_off = sx.classify_reset_scene(pkt, goal, sheet=None)
            err_off = float(np.linalg.norm(b_off.target_cube.xy - true_xy)) * 1000.0
            ok_off = err_off < 25.0
            off_ok += int(ok_off)

            t0 = time.time()
            b_on = sx.classify_reset_scene(pkt, goal, sheet=sheet)
            dt = time.time() - t0
            err_on = float(np.linalg.norm(b_on.target_cube.xy - true_xy)) * 1000.0
            ok_on = err_on < 25.0
            on_ok += int(ok_on)
            print(f"  {name:24s} | VLM-OFF: ok={str(ok_off):5s} ({err_off:5.1f}mm) | VLM-ON: ok={str(ok_on):5s} ({err_on:5.1f}mm, vlm={b_on.vlm_used}, {dt:.1f}s)")
        print(f"TOTAL: VLM-OFF={off_ok}/{len(cases)} vs VLM-ON(effort=high)={on_ok}/{len(cases)} | stats={sheet.stats()}")


if __name__ == "__main__":
    main()
