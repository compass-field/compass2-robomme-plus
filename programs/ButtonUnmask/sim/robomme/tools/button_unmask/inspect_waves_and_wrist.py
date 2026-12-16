#!/usr/bin/env python3
"""Deep M1 dissection of reveal waves, wrist visibility behind occluder, button geometry, and execution."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw

CODE_DIR = Path("<DEV_ROOT>/bu/code/sim/robomme")
sys.path.insert(0, str(CODE_DIR))
from tasks import plus_geo as pg

H5_PATH = Path("<DEV_ROOT>/bu/demos/h5/record_dataset_ButtonUnmask.h5")
OUT_DIR = Path("<DEV_ROOT>/bu/work/ana")


def make_sheet(frames_labeled, cols=6, tile=192):
    rows = (len(frames_labeled) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile, rows * (tile + 18)), (15, 15, 15))
    draw = ImageDraw.Draw(sheet)
    for idx, (label, rgb) in enumerate(frames_labeled):
        r, c = divmod(idx, cols)
        im = Image.fromarray(rgb).resize((tile, tile))
        sheet.paste(im, (c * tile, r * (tile + 18) + 18))
        draw.text((c * tile + 3, r * (tile + 18) + 2), label[:30], fill=(255, 255, 100))
    return sheet


def inspect_ep(f, ep_name):
    g = f[ep_name]
    ts = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda x: int(x.split("_")[1]))
    n = len(ts)
    diff = g["setup"]["difficulty"][()].decode()
    goal = g["setup"]["task_goal"][()][0].decode()
    print(f"\n==================== {ep_name} ({diff}, n={n}) ====================")
    print(f"Goal: {goal}")

    # Collect subgoals and target pickup XY from expert trajectory
    subgoals = []
    eefs = []
    grips = []
    for i, tk in enumerate(ts):
        sg = g[tk]["info"]["simple_subgoal"][()]
        if isinstance(sg, bytes): sg = sg.decode()
        subgoals.append(sg)
        eefs.append(np.asarray(g[tk]["obs"]["eef_state"][()], dtype=float).ravel())
        grips.append(float(np.asarray(g[tk]["obs"]["gripper_state"][()], dtype=float).ravel()[0]))
    eefs = np.array(eefs)
    grips = np.array(grips)

    # Extract each pickup target XY (where grip drops to ~0.018-0.021 at min z during pick subgoal)
    targets = []
    start = 0
    for i in range(1, n + 1):
        if i == n or subgoals[i] != subgoals[start]:
            sg = subgoals[start]
            if sg.startswith("pick up"):
                seg = eefs[start:i]
                seg_g = grips[start:i]
                # Find grasp moment (when grip drops below 0.025)
                grasp_idx = next((j for j in range(len(seg_g)) if 0.012 < seg_g[j] < 0.026 and seg[j, 2] < 0.12), int(np.argmin(seg[:, 2])))
                xy = seg[grasp_idx, :2]
                targets.append((start, i - 1, sg, xy, seg[grasp_idx, 2]))
            start = i
    print("Expert pickup targets:")
    for a, b, sg, xy, gz in targets:
        print(f"  t={a:3d}..{b:3d}: xy=({xy[0]:+.4f}, {xy[1]:+.4f}) grasp_z={gz:.4f} | {sg}")

    # Scan t=0..165 every 1 step to find exact wave transitions (using both front and wrist plus_geo every 3 steps)
    print("\n--- Front + Wrist plus_geo scan across t=0..165 ---")
    # Track every cube (height 2.0..5.0cm, area 4..25cm2, not button) seen in front or wrist
    wave_frames = list(range(0, min(n, 165), 3))
    target_sightings = {idx: {"front": [], "wrist": []} for idx in range(len(targets))}
    for t in wave_frames:
        fr_f = pg.frame_from_h5(g[ts[t]], "front", t)
        fr_w = pg.frame_from_h5(g[ts[t]], "wrist", t)
        sc_f = pg.detect(fr_f)
        sc_w = pg.detect(fr_w)
        # Check which target XYs have a cube-height object (top < 0.055) vs bin-height object (top > 0.055)
        for idx, (_, _, sg, txy, _) in enumerate(targets):
            for cam_name, sc in [("front", sc_f), ("wrist", sc_w)]:
                best = None
                for ob in sc.objects:
                    d = float(np.linalg.norm(ob.xy - txy))
                    if d < 0.045:
                        if best is None or d < best[0]:
                            best = (d, ob)
                if best is not None:
                    d, ob = best
                    if 0.015 < ob.top < 0.055:  # cube height!
                        target_sightings[idx][cam_name].append((t, ob.colour["name"], round(ob.top*100,1), round(ob.area*1e4,1), round(d*100,1)))

        # Print compact summary when cubes (top < 0.05 and area < 22 cm2) are visible
        cubes_f = [(o.colour["name"], tuple(np.round(o.xy, 3)), round(o.area*1e4,1)) for o in sc_f.objects if 0.02 < o.top < 0.05 and o.area*1e4 < 25]
        cubes_w = [(o.colour["name"], tuple(np.round(o.xy, 3)), round(o.area*1e4,1)) for o in sc_w.objects if 0.02 < o.top < 0.05 and o.area*1e4 < 25]
        bins_f = [o for o in sc_f.objects if o.top >= 0.055]
        bins_w = [o for o in sc_w.objects if o.top >= 0.055]
        if t in (0, 12, 15, 18, 30, 42, 45, 57, 60, 63, 75, 84, 87, 90, 99, 102, 114, 129, 138, 141, 150) or (cubes_f or cubes_w):
            if t % 6 == 0 or t in (12, 15, 42, 45, 57, 60, 84, 87, 90, 99, 102, 138, 141):
                print(f"  t={t:3d} ({subgoals[t][:14]:14s}) F:bins={len(bins_f)} cubes={len(cubes_f)} {cubes_f[:5]} | W:bins={len(bins_w)} cubes={len(cubes_w)} {cubes_w[:5]}")

    print("\n--- Target cube sightings (cube height 1.5..5.5cm within 4.5cm of target XY) ---")
    for idx, (_, _, sg, txy, _) in enumerate(targets):
        fs = target_sightings[idx]["front"]
        ws = target_sightings[idx]["wrist"]
        print(f"  Target {idx} ({sg}, xy={np.round(txy,3)}):")
        print(f"    FRONT ({len(fs)} frames): {fs[:6]} ... {fs[-2:] if len(fs) > 6 else []}")
        print(f"    WRIST ({len(ws)} frames): {ws[:6]} ... {ws[-2:] if len(ws) > 6 else []}")

    # Inspect button at t=0 in BOTH front and wrist
    fr0_f = pg.frame_from_h5(g[ts[0]], "front", 0)
    fr0_w = pg.frame_from_h5(g[ts[0]], "wrist", 0)
    sc0_f = pg.detect(fr0_f)
    sc0_w = pg.detect(fr0_w)
    print("\n--- Button geometry at t=0 ---")
    for name, sc in [("front", sc0_f), ("wrist", sc0_w)]:
        for o in sc.objects:
            print(f"  {name} obj {o.id}: xy={np.round(o.xy,4)}, top={o.top*100:.2f}cm, LxW={o.length*100:.2f}x{o.width*100:.2f}cm, area={o.area*1e4:.1f}cm2, col={o.colour}")
        for o in sc.dropped:
            print(f"  {name} DROPPED ({o.kind}): xy={np.round(o.xy,4)}, top={o.top*100:.2f}cm, LxW={o.length*100:.2f}x{o.width*100:.2f}cm, area={o.area*1e4:.1f}cm2")

    # Inspect settled layout at t=155 (front + wrist) — check clearances between all bins!
    t_settle = min(n - 1, 155)
    sc_set = pg.detect_views([pg.frame_from_h5(g[ts[t_settle]], "front", t_settle),
                              pg.frame_from_h5(g[ts[t_settle]], "wrist", t_settle)])
    bins = [o for o in sc_set.objects if o.top >= 0.055]
    print(f"\n--- Settled bins at t={t_settle} (front+wrist merged): {len(bins)} bins ---")
    if len(bins) >= 2:
        dists = []
        for i in range(len(bins)):
            for j in range(i + 1, len(bins)):
                dists.append(float(np.linalg.norm(np.asarray(bins[i].xy) - np.asarray(bins[j].xy))))
        print(f"  min center-to-center bin dist: {min(dists)*100:.2f} cm, median: {np.median(dists)*100:.2f} cm")
    for b in bins:
        print(f"  bin {b.id:2d}: xy=({b.xy[0]:+.3f},{b.xy[1]:+.3f}) top={b.top*100:.1f}cm LxW={b.length*100:.1f}x{b.width*100:.1f}cm area={b.area*1e4:.1f}cm2")

    # Render WRIST contact sheet for t=0..165
    wrist_ts = [0, 15, 20, 25, 30, 35, 40, 44, 50, 60, 65, 70, 75, 80, 85, 88, 95, 100, 105, 110, 115, 120, 125, 130, 135, 140, 145, 150, 155, 160]
    wrist_ts = [t for t in wrist_ts if t < n]
    w_frames = [(f"W t={t} z={eefs[t,2]:.2f}", np.asarray(g[ts[t]]["obs"]["wrist_rgb"][()], dtype=np.uint8)) for t in wrist_ts]
    make_sheet(w_frames, cols=6, tile=192).save(OUT_DIR / f"{ep_name}_{diff}_wrist_early.png")

    # Also render execution contact sheet (front)
    exec_ts = list(range(160, n, max(1, (n - 160) // 24)))[:24]
    e_frames = [(f"t={t} g={grips[t]:.3f} {subgoals[t][:10]}", np.asarray(g[ts[t]]["obs"]["front_rgb"][()], dtype=np.uint8)) for t in exec_ts]
    make_sheet(e_frames, cols=6, tile=192).save(OUT_DIR / f"{ep_name}_{diff}_exec_sheet.png")


def main():
    with h5py.File(H5_PATH, "r") as f:
        for ep in sorted(f.keys()):
            inspect_ep(f, ep)


if __name__ == "__main__":
    main()
