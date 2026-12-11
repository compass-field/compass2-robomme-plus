#!/usr/bin/env python3
"""Analyze PickHighlight Plus H5 demos (observations & actions only; never reads train_plan.json)."""
import json
import os
import sys
from pathlib import Path
import h5py
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tasks import plus_geo as pg

H5_PATH = Path('<PLUS_DEMOS_DIR>/h5/record_dataset_PickHighlight.h5')
OUT_DIR = Path('<WORK_DIR>/ana/demos')
OUT_DIR.mkdir(parents=True, exist_ok=True)

def _s(v):
    if isinstance(v, bytes):
        return v.decode('utf-8', errors='replace')
    if isinstance(v, np.ndarray):
        if v.ndim == 0:
            return _s(v.item())
        return [_s(x) for x in v.tolist()]
    return str(v)

def make_sheet(frames, labels, path, cols=5, scale=1):
    if not frames:
        return
    h, w = frames[0].shape[:2]
    tw, th = w * scale, h * scale
    rows = (len(frames) + cols - 1) // cols
    canvas = Image.new('RGB', (cols * tw, rows * th), (20, 20, 20))
    for i, (rgb, lbl) in enumerate(zip(frames, labels)):
        im = Image.fromarray(rgb)
        if scale != 1:
            im = im.resize((tw, th), Image.NEAREST)
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, tw, 14], fill=(0, 0, 0))
        d.text((2, 1), lbl[:42], fill=(255, 255, 0))
        r, c = divmod(i, cols)
        canvas.paste(im, (c * tw, r * th))
    canvas.save(path)

with h5py.File(H5_PATH, 'r') as f:
    for ep_name in sorted(f.keys()):
        g = f[ep_name]
        s = g['setup']
        seed = int(s['seed'][()])
        diff = _s(s['difficulty'][()])
        goal = _s(s['task_goal'][()])
        n = len([k for k in g.keys() if k.startswith('timestep_')])
        print(f'================ {ep_name} (seed={seed}, diff={diff}, n={n}) ================')
        print(f'Goal: {goal}')

        vid_flags = []
        subgoals = []
        eefs = []
        grips = []
        rgbs = []
        nat_steps = []
        for t in range(n):
            ts = g[f'timestep_{t}']
            vid_flags.append(bool(ts['info/is_video_demo'][()]))
            sg = _s(ts['info/simple_subgoal'][()])
            subgoals.append(sg)
            nat_steps.append(int(ts['info/native_control_step'][()]))
            eefs.append(np.asarray(ts['obs/eef_state'][()], dtype=float))
            grips.append(np.asarray(ts['obs/gripper_state'][()], dtype=float))
            rgbs.append(np.asarray(ts['obs/front_rgb'][()], dtype=np.uint8))
        eefs = np.array(eefs)
        grips = np.array(grips)
        rgbs = np.array(rgbs)
        grip_w = grips.mean(axis=1)
        print(f'is_video_demo count: {sum(vid_flags)} / {n}')
        print(f'native_control_step range: {nat_steps[0]} .. {nat_steps[-1]}')

        # Subgoal timeline
        print('Subgoal timeline:')
        prev = None
        start_t = 0
        boundaries = []
        for t, sg in enumerate(subgoals):
            if sg != prev:
                if prev is not None:
                    print(f'  [{start_t:4d}..{t-1:4d}] ({t-start_t:4d} steps, eef_z={eefs[start_t:t,2].min():.3f}..{eefs[start_t:t,2].max():.3f}, grip={grip_w[start_t:t].min():.3f}..{grip_w[start_t:t].max():.3f}): {prev}')
                prev = sg
                start_t = t
                boundaries.append(t)
        print(f'  [{start_t:4d}..{n-1:4d}] ({n-start_t:4d} steps, eef_z={eefs[start_t:,2].min():.3f}..{eefs[start_t:,2].max():.3f}, grip={grip_w[start_t:].min():.3f}..{grip_w[start_t:].max():.3f}): {prev}')

        # Detect scene changes / flashes in front_rgb over first 400 frames and whole episode
        # Compute per-frame diff from frame 0 in table region (avoid robot)
        # Also detect bright pixels / RGB diffs frame-to-frame
        diffs_prev = np.abs(rgbs[1:].astype(np.float32) - rgbs[:-1].astype(np.float32)).mean(axis=(1, 2, 3))
        top_jumps = np.argsort(diffs_prev)[::-1][:15]
        print('Top frame-to-frame RGB mean diffs (t -> t+1):')
        for idx in sorted(top_jumps):
            print(f'  t={idx:4d}->{idx+1:4d}: mean_abs_diff={diffs_prev[idx]:.2f}, max_diff={np.abs(rgbs[idx+1].astype(int)-rgbs[idx].astype(int)).max()}, subgoal={subgoals[idx+1]}')

        # Run plus_geo on t=0 and several frames across the episode
        sample_ts = sorted(set([0, 10, 30, 60, 100, 150, 200, 300, 500, n-1] + boundaries))
        sample_ts = [t for t in sample_ts if t < n]
        print('plus_geo detections at key frames:')
        sheet_frames, sheet_labels = [], []
        for t in sample_ts[:25]:
            fr = pg.frame_from_h5(g[f'timestep_{t}'], 'front', t)
            sc = pg.detect(fr)
            objs_str = ', '.join(
                f'#{o.id}({o.colour["name"]},xy=[{o.xy[0]:+.3f},{o.xy[1]:+.3f}],top={o.top:.3f},area={o.area*1e4:.1f}cm2,{o.kind})'
                for o in sc.objects
            )
            print(f'  t={t:4d} (n={len(sc.objects)}): {objs_str}')
            im = np.asarray(pg.draw_candidates(fr.rgb, sc.objects, scale=1))
            sheet_frames.append(im)
            sheet_labels.append(f't={t} n={len(sc.objects)}')
        make_sheet(sheet_frames, sheet_labels, OUT_DIR / f'{ep_name}_timeline.png', cols=5, scale=1)

        # Also make a dense sheet of first 250 frames (every 5 or 10 steps) to see highlights & rearrangements!
        early_ts = list(range(0, min(n, 300), 10))
        early_frames = [rgbs[t] for t in early_ts]
        early_labels = [f't={t}' for t in early_ts]
        make_sheet(early_frames, early_labels, OUT_DIR / f'{ep_name}_early300.png', cols=6, scale=1)
