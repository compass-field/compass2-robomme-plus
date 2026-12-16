#!/usr/bin/env python3
"""Generate Gate B multi-factor adversarial stress suite (JuiceFS format: name ep variant spec-json)."""
import json
import sys
from pathlib import Path


def build_suite():
    lines = []
    # 1. Moving wide tall occluder (6 eps: widths 0.07-0.095m, strictly wider than 0.045m demo pillar!)
    for ep, w in [(0, 0.070), (1, 0.075), (2, 0.080), (4, 0.085), (5, 0.090), (8, 0.095)]:
        spec = {"tall_occluder": True, "tall_width": w, "tall_amp": 0.11, "tall_freq": 0.04, "seed": 100 + ep}
        lines.append(f"occ_ep{ep} {ep} plus {json.dumps(spec)}")

    # 2. Fast swaps 2.5x (4 eps: faster than demo's 2x!)
    for ep in [0, 1, 3, 6]:
        spec = {"swap_speed_mult": 2.5, "seed": 200 + ep}
        lines.append(f"fast_ep{ep} {ep} plus {json.dumps(spec)}")

    # 3. Continuous orbital motion at 0.15-0.20 m/s (6 eps: reproducing Plus hard continuous_motion & faster!)
    for ep, spd in [(0, 0.14), (1, 0.16), (2, 0.18), (3, 0.15), (7, 0.18), (9, 0.20)]:
        spec = {"continuous_drift_mps": spd, "drift_freeze_z": 0.135, "seed": 300 + ep}
        lines.append(f"cont_ep{ep} {ep} plus {json.dumps(spec)}")

    # 4. Harsh lighting ablation (VLM-on vs VLM-off on dim_blue & low_contrast!)
    for ep, light in [(0, "dim_blue"), (1, "dim_blue"), (2, "warm"), (4, "low_contrast"), (5, "dim_blue"), (6, "green")]:
        spec = {"lighting": light, "tall_occluder": True, "tall_width": 0.075, "seed": 400 + ep}
        lines.append(f"light_vlmon_ep{ep} {ep} plus {json.dumps(spec)}")
        lines.append(f"light_vlmoff_ep{ep} {ep} no_vlm {json.dumps(spec)}")

    # 5. Combined multi-factor extreme stress (occluder + fast swaps + continuous drift + lighting + 4mm depth noise!)
    for ep, light in [(0, "dim_blue"), (1, "warm"), (2, "dim"), (3, "dim_blue"), (4, "low_contrast"), (5, "dim_blue")]:
        spec = {
            "tall_occluder": True,
            "tall_width": 0.080,
            "tall_amp": 0.10,
            "swap_speed_mult": 2.0,
            "continuous_drift_mps": 0.16,
            "lighting": light,
            "depth_noise_mm": 4.0,
            "seed": 500 + ep,
        }
        lines.append(f"multi_vlmon_ep{ep} {ep} plus {json.dumps(spec)}")
        lines.append(f"multi_vlmoff_ep{ep} {ep} no_vlm {json.dumps(spec)}")

    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/bus_stress_v1.txt")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build_suite())
    print(f"wrote {len(build_suite().splitlines())} stress runs to {out}")
