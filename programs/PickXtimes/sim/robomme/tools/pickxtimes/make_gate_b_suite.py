#!/usr/bin/env python3
"""Generate Gate B multi-factor adversarial stress suite + VLM-on/off ablation."""
import json
from pathlib import Path

CASES = [
    # 1. Moving target: demo medium/hard & strictly faster/non-elliptical
    ("mv_med_ep2", 2, "plus", {"moving_target": {"mode": "ellipse", "speed": 0.11, "rx": 0.11, "ry": 0.06}, "strict_retreat": True, "strict_lift": 0.07}),
    ("mv_med_ep5", 5, "plus", {"moving_target": {"mode": "ellipse", "speed": 0.11, "rx": 0.11, "ry": 0.06}, "strict_retreat": True, "strict_lift": 0.07}),
    ("mv_med_ep8", 8, "plus", {"moving_target": {"mode": "ellipse", "speed": 0.11, "rx": 0.11, "ry": 0.06}, "strict_retreat": True, "strict_lift": 0.07}),
    ("mv_hard_ep2", 2, "plus", {"moving_target": {"mode": "ellipse", "speed": 0.18, "rx": 0.14, "ry": 0.08}, "strict_retreat": True, "strict_lift": 0.07}),
    ("mv_hard_ep5", 5, "plus", {"moving_target": {"mode": "ellipse", "speed": 0.18, "rx": 0.14, "ry": 0.08, "clockwise": True}, "strict_retreat": True, "strict_lift": 0.07}),
    ("mv_hard_ep11", 11, "plus", {"moving_target": {"mode": "ellipse", "speed": 0.18, "rx": 0.14, "ry": 0.08}, "strict_retreat": True, "strict_lift": 0.07}),
    ("mv_fast_ep2", 2, "plus", {"moving_target": {"mode": "ellipse", "speed": 0.24, "rx": 0.14, "ry": 0.08, "clockwise": True}, "strict_retreat": True}),
    ("mv_fast_ep5", 5, "plus", {"moving_target": {"mode": "ellipse", "speed": 0.24, "rx": 0.14, "ry": 0.08}, "strict_retreat": True}),
    ("mv_fig8_ep5", 5, "plus", {"moving_target": {"mode": "figure8", "speed": 0.17, "rx": 0.13, "ry": 0.07}, "strict_retreat": True}),
    ("mv_lin_ep8", 8, "plus", {"moving_target": {"mode": "linear", "speed": 0.18, "rx": 0.13, "ry": 0.07}, "strict_retreat": True}),
    ("mv_circ_ep11", 11, "plus", {"moving_target": {"mode": "circle", "speed": 0.18, "rx": 0.10, "ry": 0.10}, "strict_retreat": True}),

    # 2. Perceptual, lighting, depth noise, grey pad, front occlusion
    ("perc_dim_ep5", 5, "plus", {"lighting": "dim", "strict_retreat": True}),
    ("perc_bright_ep8", 8, "plus", {"lighting": "bright", "strict_retreat": True}),
    ("perc_warm_ep11", 11, "plus", {"lighting": "tint_warm", "strict_retreat": True}),
    ("perc_blue_ep14", 14, "plus", {"lighting": "tint_blue", "strict_retreat": True}),
    ("perc_marble_ep5", 5, "plus", {"lighting": "grey_table", "depth_noise_mm": 5.0, "strict_retreat": True}),
    ("perc_dnoise_ep8", 8, "plus", {"depth_noise_mm": 7.0, "strict_retreat": True}),
    ("perc_greypad_ep11", 11, "plus", {"recolor_pad_grey": True, "moving_target": {"mode": "ellipse", "speed": 0.12, "rx": 0.11, "ry": 0.06}, "strict_retreat": True}),
    ("perc_focc_ep2", 2, "plus", {"front_pad_occlude_low": True, "moving_target": {"mode": "ellipse", "speed": 0.15, "rx": 0.12, "ry": 0.07}, "strict_retreat": True}),

    # 3. Wider workspace corner button + moving target

    # 4. Combined Multi-Factor Extreme Stress
    ("mf_ext1_ep2", 2, "plus", {"moving_target": {"mode": "ellipse", "speed": 0.18, "rx": 0.14, "ry": 0.08}, "strict_retreat": True, "lighting": "tint_warm", "depth_noise_mm": 4.5}),
    ("mf_ext2_ep5", 5, "plus", {"moving_target": {"mode": "ellipse", "speed": 0.20, "rx": 0.14, "ry": 0.08, "clockwise": True}, "strict_retreat": True, "lighting": "dim", "front_pad_occlude_low": True}),
    ("mf_ext3_ep8", 8, "plus", {"moving_target": {"mode": "figure8", "speed": 0.17, "rx": 0.12, "ry": 0.07}, "strict_retreat": True, "lighting": "tint_blue", "depth_noise_mm": 5.0}),
    ("mf_ext4_ep11", 11, "plus", {"moving_target": {"mode": "circle", "speed": 0.20, "rx": 0.10, "ry": 0.10}, "strict_retreat": True, "lighting": "grey_table", "recolor_pad_grey": True, "depth_noise_mm": 4.0}),
    ("mf_ext5_ep14", 14, "plus", {"moving_target": {"mode": "ellipse", "speed": 0.22, "rx": 0.13, "ry": 0.07}, "strict_retreat": True, "lighting": "spot", "front_pad_occlude_low": True}),
    ("mf_ext6_ep17", 17, "plus", {"moving_target": {"mode": "linear", "speed": 0.19, "rx": 0.12, "ry": 0.07}, "strict_retreat": True, "lighting": "tint_green", "depth_noise_mm": 5.0}),

    # 5. VLM-on vs VLM-off Ablation on ambiguous strong-tint / dim multi-cube episodes
    ("abl_on_warm_ep5", 5, "plus", {"lighting": "tint_warm", "strict_retreat": True}),
    ("abl_off_warm_ep5", 5, "no_vlm", {"lighting": "tint_warm", "strict_retreat": True}),
    ("abl_on_green_ep8", 8, "plus", {"lighting": "tint_green", "strict_retreat": True}),
    ("abl_off_green_ep8", 8, "no_vlm", {"lighting": "tint_green", "strict_retreat": True}),
    ("abl_on_red_ep11", 11, "plus", {"lighting": "tint_red", "strict_retreat": True}),
    ("abl_off_red_ep11", 11, "no_vlm", {"lighting": "tint_red", "strict_retreat": True}),
    ("abl_on_blue_ep14", 14, "plus", {"lighting": "tint_blue", "strict_retreat": True}),
    ("abl_off_blue_ep14", 14, "no_vlm", {"lighting": "tint_blue", "strict_retreat": True}),
    ("abl_on_dim_ep17", 17, "plus", {"lighting": "dim", "strict_retreat": True}),
    ("abl_off_dim_ep17", 17, "no_vlm", {"lighting": "dim", "strict_retreat": True}),
    ("abl_on_lcast_amb_ep2", 2, "plus", {"lighting": "local_cast_amber", "strict_retreat": True}),
    ("abl_off_lcast_amb_ep2", 2, "no_vlm", {"lighting": "local_cast_amber", "strict_retreat": True}),
    ("abl_on_lcast_cyn_ep5", 5, "plus", {"lighting": "local_cast_cyan", "strict_retreat": True}),
    ("abl_off_lcast_cyn_ep5", 5, "no_vlm", {"lighting": "local_cast_cyan", "strict_retreat": True}),
    ("abl_on_lcast_cyn_ep11", 11, "plus", {"lighting": "local_cast_cyan", "strict_retreat": True}),
    ("abl_off_lcast_cyn_ep11", 11, "no_vlm", {"lighting": "local_cast_cyan", "strict_retreat": True}),
]

out = Path("<DEV_ROOT>/px/work/ana/gate_b_suite.txt")
lines = [f"{name} {ep} {var} {json.dumps(spec, separators=(',', ':'))}" for name, ep, var, spec in CASES]
out.write_text("\n".join(lines) + "\n")
print(f"Wrote {len(lines)} Gate B cases to {out}")
