#!/usr/bin/env python3
"""Inspect ButtonUnmask Plus H5 demos: timelines, geometry, heights, motion, and contact sheets."""
import os
import sys
from pathlib import Path
import h5py
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2]))
from tasks import plus_geo as pg


def main():
    h5_path = Path("<PLUS_DEMOS_DIR>/h5/record_dataset_ButtonUnmask.h5")
    out_dir = Path("<WORK_DIR>/ana/demos")
    out_dir.mkdir(parents=True, exist_ok=True)
    f = h5py.File(h5_path, "r")
    for ep_name in sorted(f.keys()):
        g = f[ep_name]
        setup = g["setup"]
        goal = setup["task_goal"][()]
        if isinstance(goal, np.ndarray):
            goal = [x.decode() if isinstance(x, bytes) else str(x) for x in goal]
        diff = setup["difficulty"][()]
        if isinstance(diff, bytes):
            diff = diff.decode()
        seed = int(setup["seed"][()])
        n = len([k for k in g.keys() if k.startswith("timestep_")])
        print(f"=== {ep_name} | diff={diff} | seed={seed} | n={n} ===")
        print(f"  goal: {goal}")

        prev_sg = None
        transitions = []
        for t in range(n):
            sg = g[f"timestep_{t}/info/simple_subgoal"][()]
            if isinstance(sg, bytes):
                sg = sg.decode()
            vid = bool(g[f"timestep_{t}/info/is_video_demo"][()])
            if (vid, sg) != prev_sg:
                eef = g[f"timestep_{t}/obs/eef_state"][()]
                grip = g[f"timestep_{t}/obs/gripper_state"][()]
                transitions.append((t, vid, sg, eef[:3].round(4).tolist(), grip.round(4).tolist()))
                print(f"  t={t:4d} vid={vid} sg={sg!r} eef={eef[:3].round(3)} grip={grip.round(4)}")
                prev_sg = (vid, sg)

        print("  -- Geo detection timeline --")
        sample_ts = sorted(set(
            [0, 1, 2, 5, 10, 20, 30, 35, 45, 60, 70, 78, 80, 82, 85, 90, 95, 100, 110, 120, 140, 160]
            + [tr[0] for tr in transitions]
        ))
        sample_ts = [t for t in sample_ts if t < n]
        for t in sample_ts:
            fr = pg.frame_from_h5(g[f"timestep_{t}"], "front", t)
            sc = pg.detect(fr)
            parts = []
            for o in sc.objects:
                cn = o.colour["name"][:3]
                parts.append(f"#{o.id}({cn},xy=({o.xy[0]:.2f},{o.xy[1]:.2f}),h={o.top*100:.1f}cm,a={o.area*1e4:.0f}cm2)")
            dparts = [f"D({o.kind},xy=({o.xy[0]:.2f},{o.xy[1]:.2f}),h={o.top*100:.1f}cm)" for o in sc.dropped]
            print(f"    t={t:3d}: n={len(sc.objects)} [{', '.join(parts)}] dropped=[{', '.join(dparts)}]")

        # Save contact sheet of front frames
        sheet_ts = sorted(set(
            [0, 5, 15, 30, 45, 60, 70, 78, 82, 86, 92, 100, 115, 130, 160, 200]
            + [tr[0] for tr in transitions]
            + [n - 1]
        ))
        sheet_ts = [t for t in sheet_ts if t < n]
        # pick at most 24 evenly if >24
        if len(sheet_ts) > 24:
            idx = np.linspace(0, len(sheet_ts) - 1, 24).astype(int)
            sheet_ts = [sheet_ts[i] for i in idx]
        cols = 4
        rows = (len(sheet_ts) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * 256, rows * 256))
        for i, t in enumerate(sheet_ts):
            rgb = g[f"timestep_{t}/obs/front_rgb"][()]
            im = Image.fromarray(rgb)
            d = ImageDraw.Draw(im)
            sg = g[f"timestep_{t}/info/simple_subgoal"][()]
            if isinstance(sg, bytes):
                sg = sg.decode()
            d.rectangle([0, 0, 256, 22], fill=(0, 0, 0))
            d.text((2, 2), f"t={t} {sg[:32]}", fill=(255, 255, 0))
            sheet.paste(im, ((i % cols) * 256, (i // cols) * 256))
        sheet.save(out_dir / f"{ep_name}_sheet.jpg", quality=90)


if __name__ == "__main__":
    main()
