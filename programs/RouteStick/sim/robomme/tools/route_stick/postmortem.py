#!/usr/bin/env python3
"""Deep frame-by-frame post-mortem for a RoboMME-Plus RouteStick rollout directory."""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import imageio


def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: postmortem.py <plus_run_dir> [out_sheet.png]")
    d = Path(sys.argv[1])
    rec = json.loads((d / "record.json").read_text())
    status = rec.get("status")
    steps = int(rec.get("steps") or 0)
    limit = int(rec.get("step_limit") or 0)
    margin_pct = 100.0 * (limit - steps) / limit if limit > 0 else 0.0
    led = rec.get("ledger") or {}
    counts = rec.get("counts") or {}
    calls = rec.get("model_calls") or []
    trace = rec.get("trace") or {}
    ps = np.asarray(trace.get("p") or [], dtype=float)

    print(f"=== POST-MORTEM: {d.name} ===")
    print(f"status={status} steps={steps}/{limit} (spare margin: {margin_pct:.1f}%) wall_s={rec.get('wall_s')} t_build_s={rec.get('t_build_s')}")
    print(f"final_packet={rec.get('final_packet')}")
    print(f"counts={counts}")
    print(f"stick={led.get('stick')}")
    print(f"layout={led.get('layout')}")
    print(f"route: start=T{led.get('start_idx')} hops={led.get('n_hops')} completed_hop_idx={led.get('hop_idx')} phase={led.get('phase')}")
    print(f"yield_steps={led.get('yield_steps')} stall_recoveries={led.get('stall_recoveries')} widen_extra={led.get('widen_extra')}")
    print(f"premises={led.get('premises')}")
    print(f"model_calls ({len(calls)}):")
    for i, c in enumerate(calls):
        print(f"  call {i+1}: kind={c.get('kind')} wall_s={c.get('wall_s')} ans={c.get('answer')}")
    if len(ps) > 5:
        zs = ps[:, 2]
        dp = np.linalg.norm(np.diff(ps[:, :2], axis=0), axis=1)
        print(f"TCP trace ({len(ps)} pts): z min={zs.min():.4f} p10={np.percentile(zs,10):.4f} p50={np.median(zs):.4f} p90={np.percentile(zs,90):.4f} max={zs.max():.4f}")
        print(f"XY speed: med={np.median(dp):.4f} p95={np.percentile(dp,95):.4f} max={dp.max():.4f} m/step, hover(<0.5mm)={(dp<0.0005).sum()} steps")
    print("events:")
    for e in (rec.get("events") or []):
        print(f"  step {e['step']:4d}: {e['event']}")

    # Extract contact sheet from episode.mp4 (24 frames spanning entire episode + around failure/end)
    mp4 = d / "episode.mp4"
    out_img = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(f"<DEV_ROOT>/rs/work/ana/pm_{d.name}.png")
    if mp4.exists():
        rdr = imageio.get_reader(str(mp4))
        frames = [fr for fr in rdr]
        rdr.close()
        if frames:
            n = len(frames)
            idxs = np.unique(np.linspace(0, n - 1, min(24, n)).round().astype(int))
            h, w = frames[0].shape[:2]
            # Keep front view (left half) at 256x256 for crisp readable 6x4 contact sheet
            fw = w // 2 if w >= 2 * h else w
            cols = 6
            rows = (len(idxs) + cols - 1) // cols
            canvas = Image.new("RGB", (cols * fw, rows * h), (15, 15, 15))
            for k, fi in enumerate(idxs):
                im = Image.fromarray(frames[fi][:, :fw])
                dr = ImageDraw.Draw(im)
                dr.rectangle([0, 0, 140, 14], fill=(0, 0, 0))
                zv = ps[fi, 2] if fi < len(ps) else -1.0
                dr.text((2, 1), f"s={fi} z={zv:.3f}", fill=(255, 255, 0))
                canvas.paste(im, ((k % cols) * fw, (k // cols) * h))
            out_img.parent.mkdir(parents=True, exist_ok=True)
            canvas.save(out_img)
            print(f"saved contact sheet: {out_img} ({n} video frames)")

if __name__ == "__main__":
    main()
