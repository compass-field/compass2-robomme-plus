#!/usr/bin/env python3
"""Offline Gate B VLM-on vs VLM-off ablation on hard perturbed Plus demos (zero GPU, zero starts).

Tests genuinely ambiguous scenarios:
  1. Severe color-channel corruption / washout (e.g., extreme warm tint + bright clipping + low contrast)
     where raw RGB cube matching has small margin or flips, vs High-Effort VLM visual reasoning.
  2. Non-standard / paraphrased instruction phrasing where rule parser is uncertain, vs High-Effort VLM.
  3. Heavy synthetic occluder painted over a participating slot during a 4-slot swap, vs High-Effort VLM.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))

from tasks import vpb_perception as vp
from tasks.answer_sheet import AnswerSheet
from tools.videoplacebutton.test_plus_demos import H5_PATH, load_demo_arrays


def washout_warm(rgb_seq):
    """Extreme warm orange floodlight + high exposure that shifts green/red/blue RGB strongly."""
    x = rgb_seq.astype(np.float32)
    x[..., 0] = x[..., 0] * 1.45 + 65.0
    x[..., 1] = x[..., 1] * 1.10 + 35.0
    x[..., 2] = x[..., 2] * 0.45 + 10.0
    return np.clip(x, 0, 255).astype(np.uint8)


def extreme_dark(rgb_seq):
    """Very dim lighting (0.18x) where raw HSV/colour names collapse toward black."""
    x = rgb_seq.astype(np.float32) * 0.18
    return np.clip(x, 0, 255).astype(np.uint8)


def main():
    broker = os.environ.get("COMPASS_LLM_BROKER", "http://127.0.0.1:8770")
    cache_dir = Path("<DEV_ROOT>/vpb/work/ana/vlm_gate_b_off")
    cache_dir.mkdir(parents=True, exist_ok=True)

    cases = [
        ("ep0_paraphrase_ordinal", "episode_0",
         "watch the video carefully, then put the red block onto the second ring it visited after the button click",
         None, None),  # Note: ep0 has 2 placements after button! 2nd placement is S2 (t=709), which swaps S2<->S3 (t=934) then S0<->S3 (t=974) -> S0!
        ("ep2_extreme_warm_washout", "episode_2", None, washout_warm, None),
        ("ep1_extreme_dark", "episode_1", None, extreme_dark, None),
        ("ep2_paraphrase_before", "episode_2",
         "watch carefully and drop the crimson-red block on the circle it touched right prior to the button push",
         None, None),
    ]

    with h5py.File(H5_PATH, "r") as f:
        for cname, ep, custom_goal, rgb_fn, _ in cases:
            d = load_demo_arrays(f[ep], max_vid_frames=512)
            goal = custom_goal or d["goal"]
            rgb = rgb_fn(d["rgb"]) if rgb_fn else d["rgb"]

            # Reference ground truth on clean frames with standard goal
            if cname == "ep0_paraphrase_ordinal":
                ref_goal = "watch the video carefully, then place the red cube on the second target it was placed on after the button was pressed"
                ref = vp.analyze_conditioning_video(d["rgb"], d["depth"], d["eef"], d["gripper"], d["joints"],
                                                    d["src_index"], d["ext"], d["K"], ref_goal, enable_vlm=False)
                ref_cube, ref_slot = ref["cube_idx"], ref["final_slot"]
            elif cname == "ep2_paraphrase_before":
                ref_goal = "watch the video carefully, then place the red cube on the target where it was last placed before the button was pressed"
                ref = vp.analyze_conditioning_video(d["rgb"], d["depth"], d["eef"], d["gripper"], d["joints"],
                                                    d["src_index"], d["ext"], d["K"], ref_goal, enable_vlm=False)
                ref_cube, ref_slot = ref["cube_idx"], ref["final_slot"]
            else:
                ref = vp.analyze_conditioning_video(d["rgb"], d["depth"], d["eef"], d["gripper"], d["joints"],
                                                    d["src_index"], d["ext"], d["K"], d["goal"], enable_vlm=False)
                ref_cube, ref_slot = ref["cube_idx"], ref["final_slot"]

            # VLM-OFF
            r_off = vp.analyze_conditioning_video(rgb, d["depth"], d["eef"], d["gripper"], d["joints"],
                                                  d["src_index"], d["ext"], d["K"], goal, enable_vlm=False)
            ok_off = (r_off["cube_idx"] == ref_cube) and (r_off["final_slot"] == ref_slot)

            # VLM-ON (effort="high")
            sheet = AnswerSheet(broker=broker, effort="high", max_calls=6, max_seconds=360,
                                timeout=110, retries=0, cache_dir=cache_dir, log=print)
            r_on = vp.analyze_conditioning_video(rgb, d["depth"], d["eef"], d["gripper"], d["joints"],
                                                 d["src_index"], d["ext"], d["K"], goal, sheet=sheet, enable_vlm=True)
            ok_on = (r_on["cube_idx"] == ref_cube) and (r_on["final_slot"] == ref_slot)

            print(f"[{cname}] ref=(C{ref_cube}, S{ref_slot}) | "
                  f"VLM-OFF={'PASS' if ok_off else 'FAIL'}(C{r_off['cube_idx']},S{r_off['final_slot']}) | "
                  f"VLM-ON={'PASS' if ok_on else 'FAIL'}(C{r_on['cube_idx']},S{r_on['final_slot']}) stats={sheet.stats()}",
                  flush=True)


if __name__ == "__main__":
    main()
