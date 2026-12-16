#!/usr/bin/env python3
"""Deep quantitative and visual dissection of VideoUnmaskSwap Plus H5 demos (no ground truth / no train_plan)."""
from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from tasks import plus_geo as pg

H5_PATH = Path("<DEV_ROOT>/vus/demos/h5/record_dataset_VideoUnmaskSwap.h5")
OUT_DIR = Path("<DEV_ROOT>/vus/work/ana/m1")


def make_sheet(frames_with_labels, cols=8, tile_size=192):
    n = len(frames_with_labels)
    if n == 0:
        return Image.new("RGB", (tile_size, tile_size), "black")
    rows = (n + cols - 1) // cols
    canvas = Image.new("RGB", (cols * tile_size, rows * tile_size), "black")
    for i, (rgb, label) in enumerate(frames_with_labels):
        im = Image.fromarray(rgb).resize((tile_size, tile_size))
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, min(tile_size, 7 * len(label) + 6), 14], fill=(0, 0, 0))
        d.text((3, 1), label, fill=(255, 255, 0))
        canvas.paste(im, ((i % cols) * tile_size, (i // cols) * tile_size))
    return canvas


def analyze_episode(g, ep_name: str):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ts = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda x: int(x.split("_")[1]))
    n = len(ts)
    demo_flags = np.array([int(g[f"timestep_{t}/info/is_video_demo"][()]) for t in range(n)])
    n_vid = int((demo_flags == 1).sum())
    goal = g["setup/task_goal"][()]
    if isinstance(goal, np.ndarray):
        goal = goal[0]
    if isinstance(goal, bytes):
        goal = goal.decode("utf-8", "replace")
    diff = g["setup/difficulty"][()]
    if isinstance(diff, bytes):
        diff = diff.decode("utf-8", "replace")
    seed = int(g["setup/seed"][()])

    print(f"\n==================== {ep_name} ({diff}, seed={seed}) ====================")
    print(f"Goal: {goal}")
    print(f"Total frames: {n}, video_demo: {n_vid}, exec: {n - n_vid}")

    rgbs = np.stack([g[f"timestep_{t}/obs/front_rgb"][()] for t in range(n_vid + 1)])
    depths = np.stack([g[f"timestep_{t}/obs/front_depth"][()].squeeze() for t in range(n_vid + 1)])
    diffs = np.abs(rgbs[1:].astype(np.float32) - rgbs[:-1].astype(np.float32)).mean(axis=(1, 2, 3))
    ddiffs = np.abs(depths[1:].astype(np.float32) - depths[:-1].astype(np.float32)).mean(axis=(1, 2))
    active = diffs > 0.25
    segs = []
    in_seg = False
    s0 = 0
    for t in range(len(active)):
        if active[t] and not in_seg:
            in_seg, s0 = True, t
        elif not active[t] and in_seg:
            if t - s0 >= 2:
                segs.append((s0, t, round(float(diffs[s0:t].max()), 2)))
            in_seg = False
    if in_seg:
        segs.append((s0, len(active), round(float(diffs[s0:].max()), 2)))
    print(f"Video motion segments (start, end, max_rgb_diff): {segs}")
    print(f"Video->Exec transition diff (t={n_vid-1}->{n_vid}): rgb={diffs[-1]:.3f}, depth={ddiffs[-1]:.3f}")
    # Also check high-diff frames in video
    peaks = np.where(diffs > 1.5)[0]
    print(f"High-diff frames (diff>1.5): count={len(peaks)}, first10={peaks[:10].tolist()}, last10={peaks[-10:].tolist()}")

    # Scan plus_geo over video
    sample_ts = sorted(set(list(range(0, n_vid, 20)) + [0, 10, 20, 30, 35, 40, 50, 60, 70, 80, 100, 120, n_vid - 1, n_vid]))
    sample_ts = [t for t in sample_ts if t <= n_vid]
    print("\n--- plus_geo scan over video (drop=()) ---")
    for t in sample_ts:
        fr = pg.frame_from_h5(g[f"timestep_{t}"], "front", t)
        sc = pg.detect(fr, drop=())
        objs_str = ", ".join(f"{o.kind[0]}:{o.colour['name'][:3]}(z={o.top:.3f},a={o.area:.0f})" for o in sc.objects[:12])
        if t in (0, 20, 35, 40, 50, 60, 80, 100, 120, 200, 300, 400, 500, 600, 700, n_vid - 1, n_vid):
            print(f"  t={t:3d}: n={len(sc.objects):2d} warn={sc.warnings} | {objs_str}")

    # Detailed table at reset (t = n_vid) front and wrist
    fr_f = pg.frame_from_h5(g[f"timestep_{n_vid}"], "front", n_vid)
    fr_w = pg.frame_from_h5(g[f"timestep_{n_vid}"], "wrist", n_vid)
    sc_f = pg.detect(fr_f)
    sc_w = pg.detect(fr_w)
    print(f"\n--- Reset (t={n_vid}) front objects (n={len(sc_f.objects)}, dropped={len(sc_f.dropped)}) ---")
    for o in sc_f.objects:
        cname = o.colour["name"]
        crgb = o.colour["rgb"]
        print(f"  id={o.id:2d} xy=({o.xy[0]:+.3f},{o.xy[1]:+.3f}) top={o.top:.3f} area={o.area:5.1f} LxW={o.length:.3f}x{o.width:.3f} col={cname} rgb={crgb} kind={o.kind} split={o.split}")
    if sc_f.dropped:
        print("  dropped:")
        for o in sc_f.dropped:
            print(f"    xy=({o.xy[0]:+.3f},{o.xy[1]:+.3f}) top={o.top:.3f} area={o.area:5.1f} col={o.colour['name']} kind={o.kind}")
    if len(sc_f.objects) >= 2:
        pts = np.array([o.xy for o in sc_f.objects])
        dmat = np.linalg.norm(pts[:, None] - pts[None, :], axis=-1)
        np.fill_diagonal(dmat, 999.0)
        print(f"  min pairwise xy dist at reset: {dmat.min():.4f} m, median nn dist: {np.median(dmat.min(axis=1)):.4f} m")

    # Execution phase analysis
    print("\n--- Execution phase analysis ---")
    prev_sg = None
    sg_runs = []
    cur_start = n_vid
    for t in range(n_vid, n):
        sg = g[f"timestep_{t}/info/simple_subgoal"][()]
        if isinstance(sg, bytes):
            sg = sg.decode("utf-8", "replace")
        if sg != prev_sg:
            if prev_sg is not None:
                sg_runs.append((prev_sg, cur_start, t - 1))
            prev_sg, cur_start = sg, t
    sg_runs.append((prev_sg, cur_start, n - 1))

    eef_exec = np.stack([g[f"timestep_{t}/obs/eef_state"][()] for t in range(n_vid, n)])
    grip_exec = np.stack([g[f"timestep_{t}/obs/gripper_state"][()] for t in range(n_vid, n)])
    for sg, s0, s1 in sg_runs:
        sl = slice(s0 - n_vid, s1 - n_vid + 1)
        ee = eef_exec[sl]
        gr = grip_exec[sl, 0]
        i_minz = int(np.argmin(ee[:, 2]))
        i_maxz = int(np.argmax(ee[:, 2]))
        closed_idx = np.where(gr < 0.032)[0]
        c_info = f"closed_rel=[{closed_idx[0]}..{closed_idx[-1]}] min_f={gr.min():.4f}" if len(closed_idx) else f"open(min_f={gr.min():.4f})"
        print(f"  [{s0:4d}..{s1:4d}] ({s1-s0+1:3d} steps) {sg!r}")
        print(f"     start=({ee[0,0]:+.3f},{ee[0,1]:+.3f},{ee[0,2]:.3f}) end=({ee[-1,0]:+.3f},{ee[-1,1]:+.3f},{ee[-1,2]:.3f})")
        print(f"     minZ={ee[i_minz,2]:.3f} at ({ee[i_minz,0]:+.3f},{ee[i_minz,1]:+.3f}) rel+{i_minz} | maxZ={ee[i_maxz,2]:.3f} rel+{i_maxz} | {c_info}")

    # Save visual contact sheets
    idx_ov = np.linspace(0, n_vid, 48).round().astype(int)
    make_sheet([(rgbs[i], f"t={i}") for i in idx_ov], cols=8, tile_size=192).save(OUT_DIR / f"{ep_name}_video_overview.jpg", quality=88)

    idx_early = list(range(0, min(160, n_vid), 4))
    make_sheet([(rgbs[i], f"t={i}") for i in idx_early], cols=8, tile_size=192).save(OUT_DIR / f"{ep_name}_early_unmask.jpg", quality=88)

    im_f = pg.draw_candidates(fr_f.rgb, sc_f.objects, scale=2)
    im_w = pg.draw_candidates(fr_w.rgb, sc_w.objects, scale=2)
    comb = Image.new("RGB", (im_f.width + im_w.width, im_f.height))
    comb.paste(im_f, (0, 0))
    comb.paste(im_w, (im_f.width, 0))
    comb.save(OUT_DIR / f"{ep_name}_reset_geo.jpg", quality=90)

    exec_tiles = []
    for sg, s0, s1 in sg_runs:
        short = "PU" if "pick" in sg else "PD"
        for tag, tt in [(f"{short}s:{s0}", s0), (f"{short}m:{(s0+s1)//2}", (s0+s1)//2), (f"{short}e:{s1}", s1)]:
            rgb_f = g[f"timestep_{tt}/obs/front_rgb"][()]
            exec_tiles.append((rgb_f, tag))
    make_sheet(exec_tiles, cols=6, tile_size=192).save(OUT_DIR / f"{ep_name}_exec_keyframes.jpg", quality=88)


def main():
    with h5py.File(H5_PATH, "r") as f:
        for ek in sorted(f.keys()):
            analyze_episode(f[ek], ek)


if __name__ == "__main__":
    main()
