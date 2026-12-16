#!/usr/bin/env python3
"""Deep post-mortem analyzer for any VideoUnmaskSwap rollout (Plus or fake_plus_sim)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def analyze_run(run_dir: Path, out_sheet: Path | None = None):
    rec = json.loads((run_dir / "record.json").read_text())
    status = rec.get("status")
    steps = rec.get("steps", 0)
    limit = rec.get("step_limit") or rec.get("max_steps") or 1200
    margin_pct = 100.0 * (limit - steps) / float(limit) if limit else 0.0
    print(f"=== POST-MORTEM: {run_dir.name} ===")
    print(f"Status: {status} | Steps: {steps}/{limit} (spare margin: {margin_pct:.1f}%) | Wall: {rec.get('wall_s')}s (build: {rec.get('t_build_s')}s)")
    print(f"Instruction: {rec.get('instruction')}")
    print(f"Final packet: {rec.get('final_packet')}")
    print(f"Counts: {rec.get('counts')}")
    calls = rec.get("model_calls") or []
    print(f"VLM calls ({len(calls)}):")
    for i, c in enumerate(calls, 1):
        print(f"  #{i} kind={c.get('kind')} effort={c.get('effort')} wall={c.get('wall_s')}s usage={c.get('usage')} ans={str(c.get('answer'))[:220]}")
    led = rec.get("ledger") or {}
    print(f"Ledger: phase={led.get('phase')} stage={led.get('stage')} pick_idx={led.get('pick_idx')} settle_step={led.get('settle_step')} dyn={led.get('dynamic_mode')}")
    print(f"  pick_plan: {led.get('pick_plan')}")
    print(f"  tracker_health: {led.get('tracker_health')}")
    print(f"  retries: {led.get('retries')}")
    print(f"  ladder: {led.get('ladder')}")
    print(f"  premises: {led.get('premises')}")
    print(f"  meta: {led.get('meta')}")
    events = rec.get("events") or []
    print(f"Events ({len(events)}):")
    for e in events:
        print(f"  step {e['step']:4d}: {e['event']}")

    # Analyze per-stage step durations & hover/reject stats from decisions
    decs = rec.get("decisions") or []
    stage_stats = {}
    for d in decs:
        st = d.get("stage", "?")
        s = stage_stats.setdefault(st, {"queries": 0, "accepted": 0, "rejected": 0, "min_z": 9.9, "max_z": -9.9})
        s["queries"] += 1
        if d.get("accept"):
            s["accepted"] += 1
        else:
            s["rejected"] += 1
        z = float(d["start"][2])
        s["min_z"] = min(s["min_z"], z)
        s["max_z"] = max(s["max_z"], z)
    print("Stage query breakdown:")
    for st, s in stage_stats.items():
        print(f"  {st:22s}: q={s['queries']:3d} acc={s['accepted']:3d} rej={s['rejected']:3d} z=[{s['min_z']:.3f},{s['max_z']:.3f}]")

    # Extract key frames from episode.mp4 if available
    mp4 = run_dir / "episode.mp4"
    if out_sheet is not None and mp4.exists():
        try:
            import imageio.v2 as imageio
            rdr = imageio.get_reader(str(mp4))
            frames = [fr for fr in rdr]
            rdr.close()
            if frames:
                key_steps = sorted(set(
                    [0, len(frames) - 1]
                    + [min(len(frames) - 1, int(e["step"])) for e in events]
                ))
                if len(key_steps) > 24:
                    idx = np.linspace(0, len(key_steps) - 1, 24).round().astype(int)
                    key_steps = [key_steps[i] for i in sorted(set(idx))]
                cols = 4
                rows = (len(key_steps) + cols - 1) // cols
                th, tw = 160, 320  # front|wrist aspect 2:1
                canvas = Image.new("RGB", (cols * tw, rows * th), (0, 0, 0))
                for i, st in enumerate(key_steps):
                    im = Image.fromarray(frames[st]).resize((tw, th))
                    dr = ImageDraw.Draw(im)
                    dr.rectangle([0, 0, 110, 14], fill=(0, 0, 0))
                    dr.text((3, 1), f"step {st}", fill=(255, 255, 0))
                    canvas.paste(im, ((i % cols) * tw, (i // cols) * th))
                out_sheet.parent.mkdir(parents=True, exist_ok=True)
                canvas.save(out_sheet, quality=88)
                print(f"Saved keyframe sheet: {out_sheet} ({len(key_steps)} tiles)")
        except Exception as exc:
            print(f"Sheet skipped: {exc!r}")


if __name__ == "__main__":
    rd = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    analyze_run(rd, out)
