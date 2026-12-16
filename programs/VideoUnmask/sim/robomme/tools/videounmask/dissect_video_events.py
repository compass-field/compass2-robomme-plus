#!/usr/bin/env python3
"""Frame-by-frame front + wrist analysis of VideoUnmask Plus demos."""
from __future__ import annotations

import sys
from pathlib import Path
import h5py
import numpy as np
from PIL import Image, ImageDraw

CODE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_DIR))
from tasks import plus_geo as pg  # noqa: E402

H5_PATH = Path("<DEV_ROOT>/vu/demos/h5/record_dataset_VideoUnmask.h5")
OUT_DIR = Path("<DEV_ROOT>/vu/work/ana/m1_demos")


def make_sheet(frames: list[tuple[str, np.ndarray]], cols: int = 6, tile: int = 256) -> Image.Image:
    rows = (len(frames) + cols - 1) // cols
    bar = 18
    canvas = Image.new("RGB", (cols * tile, rows * (tile + bar)), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    for i, (label, img_arr) in enumerate(frames):
        r, c = divmod(i, cols)
        im = Image.fromarray(img_arr)
        if im.size != (tile, tile):
            im = im.resize((tile, tile))
        canvas.paste(im, (c * tile, r * (tile + bar) + bar))
        draw.text((c * tile + 4, r * (tile + bar) + 2), label[:36], fill=(255, 255, 100))
    return canvas


with h5py.File(H5_PATH, "r") as f:
    for ep_key in sorted(f.keys()):
        g = f[ep_key]
        ts_keys = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda s: int(s.split("_")[1]))
        n = len(ts_keys)
        demo_ts = [t for t in range(n) if bool(g[f"timestep_{t}/info/is_video_demo"][()])]
        exec_t0 = demo_ts[-1] + 1
        print(f"\n==================== {ep_key} (demo=0..{demo_ts[-1]}, exec0={exec_t0}) ====================")

        # Check robot eef and wrist camera pose during demo vs exec0
        eef_d0 = np.asarray(g["timestep_0/obs/eef_state"][()], dtype=float)
        eef_d1 = np.asarray(g[f"timestep_{demo_ts[-1]}/obs/eef_state"][()], dtype=float)
        eef_e0 = np.asarray(g[f"timestep_{exec_t0}/obs/eef_state"][()], dtype=float)
        wext_d0 = np.asarray(g["timestep_0/obs/wrist_camera_extrinsic"][()], dtype=float)
        wext_dlast = np.asarray(g[f"timestep_{demo_ts[-1]}/obs/wrist_camera_extrinsic"][()], dtype=float)
        wext_e0 = np.asarray(g[f"timestep_{exec_t0}/obs/wrist_camera_extrinsic"][()], dtype=float)
        print(f"EEF demo[0]={np.round(eef_d0[:3],3)} demo[-1]={np.round(eef_d1[:3],3)} exec[0]={np.round(eef_e0[:3],3)}")
        # Check if robot moves at all during demo
        eefs_demo = np.array([np.asarray(g[f"timestep_{t}/obs/eef_state"][()], dtype=float)[:3] for t in demo_ts])
        print(f"EEF demo range: min={np.round(eefs_demo.min(0),3)} max={np.round(eefs_demo.max(0),3)}")
        # Save wrist demo contact sheet too!
        d_pick = np.linspace(demo_ts[0], demo_ts[-1], min(24, len(demo_ts)), dtype=int)
        make_sheet([(f"t={t} w", np.asarray(g[f"timestep_{t}/obs/wrist_rgb"][()])) for t in d_pick], cols=6).save(
            OUT_DIR / f"{ep_key}_demo_wrist.jpg", quality=88
        )

        # Detect front, wrist, and fused objects at exec0
        fr_f = pg.frame_from_h5(g[f"timestep_{exec_t0}"], "front", exec_t0)
        fr_w = pg.frame_from_h5(g[f"timestep_{exec_t0}"], "wrist", exec_t0)
        sc_f = pg.detect(fr_f)
        sc_w = pg.detect(fr_w)
        sc_b = pg.detect_views([fr_f, fr_w])
        print(f"At exec0 (t={exec_t0}): front={len(sc_f.objects)} (drop={len(sc_f.dropped)}), "
              f"wrist={len(sc_w.objects)} (drop={len(sc_w.dropped)}), fused={len(sc_b.objects)} (drop={len(sc_b.dropped)})")
        print("  Fused objects at exec0:")
        for o in sc_b.objects:
            print(f"    id={o.id:2d} xy=({o.xy[0]:+.3f},{o.xy[1]:+.3f}) h={o.top:.3f} a={o.area*1e4:5.1f}cm2 L={o.length:.3f} W={o.width:.3f} kind={o.kind} col={o.colour['name']}")
        print("  Front dropped at exec0:")
        for o in sc_f.dropped:
            print(f"    drop kind={o.kind} xy=({o.xy[0]:+.3f},{o.xy[1]:+.3f}) h={o.top:.3f} a={o.area*1e4:5.1f}cm2 L={o.length:.3f} W={o.width:.3f}")
        print("  Wrist dropped at exec0:")
        for o in sc_w.dropped:
            print(f"    drop kind={o.kind} xy=({o.xy[0]:+.3f},{o.xy[1]:+.3f}) h={o.top:.3f} a={o.area*1e4:5.1f}cm2 L={o.length:.3f} W={o.width:.3f}")

        # Sample every 4 frames of demo with fused front+wrist (and white_balance=True) to see EVERY cube reveal!
        print("  Fused detections every 4 demo frames (height < 0.055 = cube, height >= 0.055 = container):")
        seen_cubes = []
        for t in range(0, len(demo_ts), 4):
            ff = pg.frame_from_h5(g[f"timestep_{t}"], "front", t)
            fw = pg.frame_from_h5(g[f"timestep_{t}"], "wrist", t)
            sb = pg.detect_views([ff, fw], white_balance=True)
            cubes = [o for o in sb.objects if o.top < 0.055]
            bins = [o for o in sb.objects if o.top >= 0.055]
            if cubes:
                c_str = ", ".join(
                    f"{o.colour['name']}(rgb={o.colour['rgb']},h={o.top:.3f},a={o.area*1e4:.1f},xy=({o.xy[0]:+.3f},{o.xy[1]:+.3f}))"
                    for o in cubes
                )
                print(f"    t={t:3d} bins={len(bins):2d} cubes={len(cubes)}: {c_str}")
            else:
                print(f"    t={t:3d} bins={len(bins):2d} cubes=0")
