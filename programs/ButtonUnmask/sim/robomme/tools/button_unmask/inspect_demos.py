#!/usr/bin/env python3
"""M1 Deep Quantitative & Visual Demo Dissection for ButtonUnmask Plus H5 demos."""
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
    if not frames_labeled:
        return None
    rows = (len(frames_labeled) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile, rows * (tile + 18)), (15, 15, 15))
    draw = ImageDraw.Draw(sheet)
    for idx, (label, rgb) in enumerate(frames_labeled):
        r, c = divmod(idx, cols)
        im = Image.fromarray(rgb).resize((tile, tile))
        sheet.paste(im, (c * tile, r * (tile + 18) + 18))
        draw.text((c * tile + 3, r * (tile + 18) + 2), label[:28], fill=(255, 255, 100))
    return sheet


def analyze_episode(f, ep_name):
    g = f[ep_name]
    ts = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda x: int(x.split("_")[1]))
    n = len(ts)
    setup = g["setup"]
    diff = setup["difficulty"][()].decode() if isinstance(setup["difficulty"][()], bytes) else str(setup["difficulty"][()])
    goal_raw = setup["task_goal"][()]
    goal = goal_raw[0].decode() if isinstance(goal_raw[0], bytes) else str(goal_raw[0])
    meta = json.loads(setup["episode_metadata"][()].decode() if isinstance(setup["episode_metadata"][()], bytes) else str(setup["episode_metadata"][()]))
    K_front = np.asarray(setup["front_camera_intrinsic"][()], dtype=float)

    print(f"\n==================== {ep_name} ({diff}, n={n}) ====================")
    print(f"Goal: {goal}")
    print(f"Metadata: {meta}")

    # Extract per-step summary
    eefs, grips, cmds, subgoals, depths_mean, rgb_diff = [], [], [], [], [], []
    prev_rgb = None
    front_rgbs = {}
    wrist_rgbs = {}
    for i, tk in enumerate(ts):
        obs = g[tk]["obs"]
        act = g[tk]["action"]
        inf = g[tk]["info"]
        eef = np.asarray(obs["eef_state"][()], dtype=float).ravel()
        grip = np.asarray(obs["gripper_state"][()], dtype=float).ravel()
        ja = np.asarray(act["joint_action"][()], dtype=float).ravel()
        sg = inf["simple_subgoal"][()]
        if isinstance(sg, bytes):
            sg = sg.decode()
        eefs.append(eef)
        grips.append(grip[0])
        cmds.append(ja[-1])
        subgoals.append(str(sg))
        rgb = np.asarray(obs["front_rgb"][()], dtype=np.uint8)
        d = np.asarray(obs["front_depth"][()], dtype=np.int32).squeeze()
        depths_mean.append(float(d[d > 0].mean()) if (d > 0).any() else 0.0)
        if prev_rgb is None:
            rgb_diff.append(0.0)
        else:
            rgb_diff.append(float(np.abs(rgb.astype(float) - prev_rgb.astype(float)).mean()))
        prev_rgb = rgb
        # Store frames at key steps
        if i <= 180 or i % 10 == 0 or i == n - 1:
            front_rgbs[i] = rgb
            wrist_rgbs[i] = np.asarray(obs["wrist_rgb"][()], dtype=np.uint8)

    eefs = np.array(eefs)
    grips = np.array(grips)
    cmds = np.array(cmds)
    rgb_diff = np.array(rgb_diff)

    # Detect big visual jumps (bins lifting/dropping or occluders)
    big_jumps = [int(i) for i in range(1, n) if rgb_diff[i] > 1.8]
    print(f"Big front_rgb frame-to-frame jumps (>5.0 MAD): {big_jumps[:40]}")
    for i in big_jumps[:25]:
        print(f"  jump t={i:4d}: mad={rgb_diff[i]:.2f}, eef={np.round(eefs[i,:3],3)}, grip={grips[i]:.4f}, sg={subgoals[i]}")

    # Run plus_geo on t=0 and several reveal frames
    print("\n--- plus_geo on key frames ---")
    check_ts = sorted(set([0, 10, 30, 50, 75, 80, 85, 90, 95, 100, 110, 120, 130, 140, 150] + [t for t in big_jumps if t < 200] + [t + 2 for t in big_jumps if t + 2 < 200]))
    check_ts = [t for t in check_ts if t < n]
    for t in check_ts:
        fr = pg.frame_from_h5(g[ts[t]], "front", t)
        sc = pg.detect(fr)
        objs_summary = [(o.id, o.colour["name"], round(o.top*100, 1), round(o.area*1e4, 1), tuple(np.round(o.xy, 3))) for o in sc.objects]
        drop_summary = [(o.kind, o.colour["name"], round(o.top*100, 1), round(o.area*1e4, 1), tuple(np.round(o.xy, 3))) for o in sc.dropped]
        print(f"  t={t:3d} ({subgoals[t][:26]:26s}): {len(sc.objects)} objs, {len(sc.dropped)} dropped | {objs_summary[:8]}")
        if len(objs_summary) > 8:
            print(f"        ... +{len(objs_summary)-8} more: {objs_summary[8:]}")
        if drop_summary:
            print(f"        dropped: {drop_summary}")

    # Analyze button press kinematics (t=0 until subgoal leaves "press the button")
    t_press_end = next((i for i, s in enumerate(subgoals) if "press" not in s.lower()), 0)
    print(f"\n--- Button press phase: t=0..{t_press_end} ---")
    min_z_idx = int(np.argmin(eefs[:max(1, t_press_end+10), 2]))
    print(f"  min EEF z in press phase: z={eefs[min_z_idx,2]:.4f} at t={min_z_idx}, xy={np.round(eefs[min_z_idx,:2],4)}, grip={grips[min_z_idx]:.4f}, cmd={cmds[min_z_idx]:.1f}")
    # Also find when gripper first closes
    t_close = next((i for i in range(t_press_end+1) if cmds[i] < 0), None)
    print(f"  gripper first cmd<0 at t={t_close}; eef at t_press_end={np.round(eefs[t_press_end,:3],4)}, z_after_10={eefs[min(n-1,t_press_end+10),2]:.4f}")

    # Analyze each pick and putdown phase
    print("\n--- Subgoal phase kinematics ---")
    phases = []
    start = 0
    for i in range(1, n + 1):
        if i == n or subgoals[i] != subgoals[start]:
            phases.append((start, i - 1, subgoals[start]))
            start = i
    for a, b, sg in phases:
        seg_eef = eefs[a:b+1]
        seg_g = grips[a:b+1]
        min_z = seg_eef[:, 2].min()
        max_z = seg_eef[:, 2].max()
        t_minz = a + int(np.argmin(seg_eef[:, 2]))
        t_maxz = a + int(np.argmax(seg_eef[:, 2]))
        print(f"  t={a:3d}..{b:3d} ({b-a+1:3d} steps) | {sg}")
        print(f"     start={np.round(seg_eef[0,:3],3)} end={np.round(seg_eef[-1,:3],3)} | min_z={min_z:.3f}@t={t_minz} (xy={np.round(eefs[t_minz,:2],3)}, g={grips[t_minz]:.4f}) | max_z={max_z:.3f}@t={t_maxz} | g=[{seg_g.min():.4f},{seg_g.max():.4f}]")

    # Render contact sheet 1: t=0..160 (every 4 or 5 steps + key jumps)
    sheet1_ts = list(range(0, min(n, 165), 5))
    for j in big_jumps:
        if j < 180:
            for dt in (-1, 0, 1, 2):
                if 0 <= j + dt < n:
                    sheet1_ts.append(j + dt)
    sheet1_ts = sorted(set(sheet1_ts))
    # Cap to 36 frames by picking evenly if too many
    if len(sheet1_ts) > 36:
        idx = np.linspace(0, len(sheet1_ts) - 1, 36).round().astype(int)
        sheet1_ts = [sheet1_ts[k] for k in sorted(set(idx))]
    frames1 = []
    for t in sheet1_ts:
        rgb = np.asarray(g[ts[t]]["obs"]["front_rgb"][()], dtype=np.uint8)
        frames1.append((f"t={t} {subgoals[t][:16]}", rgb))
    im1 = make_sheet(frames1, cols=6, tile=192)
    im1.save(OUT_DIR / f"{ep_name}_{diff}_early.png")

    # Render contact sheet 2: full episode execution highlights (subgoal starts, min_z of each phase, ends)
    sheet2_ts = []
    for a, b, sg in phases:
        seg_eef = eefs[a:b+1]
        t_minz = a + int(np.argmin(seg_eef[:, 2]))
        sheet2_ts.extend([a, t_minz, (a + b) // 2, b])
    sheet2_ts = sorted(set(sheet2_ts))
    if len(sheet2_ts) > 36:
        idx = np.linspace(0, len(sheet2_ts) - 1, 36).round().astype(int)
        sheet2_ts = [sheet2_ts[k] for k in sorted(set(idx))]
    frames2 = []
    for t in sheet2_ts:
        rgb = np.asarray(g[ts[t]]["obs"]["front_rgb"][()], dtype=np.uint8)
        frames2.append((f"t={t} g={grips[t]:.3f} {subgoals[t][:12]}", rgb))
    im2 = make_sheet(frames2, cols=6, tile=192)
    im2.save(OUT_DIR / f"{ep_name}_{diff}_exec.png")

    # Render plus_geo candidate overlay at t=0 and at peak reveal frame
    fr0 = pg.frame_from_h5(g[ts[0]], "front", 0)
    sc0 = pg.detect(fr0)
    pg.draw_candidates(fr0.rgb, sc0.objects).save(OUT_DIR / f"{ep_name}_{diff}_geo_t0.png")

    # Find best reveal frame (in remain static or after button press)
    t_rev_start = t_press_end
    t_rev_end = min(n - 1, t_press_end + 80)
    # Also save wrist+front side-by-side for t=0 and reveal midpoint
    t_rev_mid = min(n - 1, t_press_end + 10)
    for t_pick, tag in [(t_rev_mid, "rev1"), (min(n - 1, t_press_end + 25), "rev2"), (min(n - 1, t_press_end + 45), "rev3")]:
        fr = pg.frame_from_h5(g[ts[t_pick]], "front", t_pick)
        sc = pg.detect(fr)
        pg.draw_candidates(fr.rgb, sc.objects).save(OUT_DIR / f"{ep_name}_{diff}_geo_{tag}_t{t_pick}.png")

    print(f"Saved visual sheets to {OUT_DIR}/{ep_name}_{diff}_*.png")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with h5py.File(H5_PATH, "r") as f:
        for ep in sorted(f.keys()):
            analyze_episode(f, ep)


if __name__ == "__main__":
    main()
