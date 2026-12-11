#!/usr/bin/env python3
"""Inspect VideoPlaceButton Plus demos: geometry, events, swaps, expert execution, contact sheets."""
import json
import sys
from pathlib import Path
import h5py
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2]))
from tasks import plus_geo as pg

H5_PATH = Path('<PLUS_DEMOS_DIR>/h5/record_dataset_VideoPlaceButton.h5')
OUT_DIR = Path('<WORK_DIR>/ana/demos')
OUT_DIR.mkdir(parents=True, exist_ok=True)


def classify_objects(scene):
    cubes, targets, buttons, other = [], [], [], []
    for o in scene.objects:
        if 0.004 <= o.top <= 0.016 and 30.0 <= o.area * 1e4 <= 85.0:
            targets.append(o)
        elif 0.025 <= o.top <= 0.055 and 8.0 <= o.area * 1e4 <= 32.0:
            cubes.append(o)
        elif 0.020 <= o.top <= 0.055 and 35.0 <= o.area * 1e4 <= 90.0:
            buttons.append(o)
        else:
            other.append(o)
    return cubes, targets, buttons, other


def make_sheet(frames_with_labels, cols=4, scale=1):
    if not frames_with_labels:
        return None
    w, h = frames_with_labels[0][0].shape[1] * scale, frames_with_labels[0][0].shape[0] * scale
    rows = (len(frames_with_labels) + cols - 1) // cols
    canvas = Image.new('RGB', (cols * w, rows * h), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    for idx, (rgb, label) in enumerate(frames_with_labels):
        r, c = divmod(idx, cols)
        im = Image.fromarray(rgb)
        if scale != 1:
            im = im.resize((w, h), Image.NEAREST)
        canvas.paste(im, (c * w, r * h))
        draw.rectangle([c * w, r * h, c * w + w, r * h + 14], fill=(0, 0, 0))
        draw.text((c * w + 3, r * h + 1), label[:42], fill=(255, 255, 0))
    return canvas


def inspect_episode(ep_key, g):
    meta = json.loads(g['setup/episode_metadata'][()].decode() if isinstance(g['setup/episode_metadata'][()], bytes) else g['setup/episode_metadata'][()])
    goal_raw = g['setup/task_goal'][()]
    goal = goal_raw[0].decode() if isinstance(goal_raw[0], bytes) else str(goal_raw[0])
    ts_keys = sorted([k for k in g.keys() if k.startswith('timestep_')], key=lambda s: int(s.split('_')[1]))
    n = len(ts_keys)

    is_demo = np.array([bool(g[f'timestep_{t}/info/is_video_demo'][()]) for t in range(n)])
    nv = int(is_demo.sum())
    eefs = np.array([g[f'timestep_{t}/obs/eef_state'][()] for t in range(n)], dtype=float)
    grips = np.array([g[f'timestep_{t}/obs/gripper_state'][()] for t in range(n)], dtype=float)
    widths = grips.sum(axis=1)
    actions = np.array([g[f'timestep_{t}/action/eef_action'][()] for t in range(n)], dtype=float)
    sgs = []
    for t in range(n):
        v = g[f'timestep_{t}/info/simple_subgoal'][()]
        sgs.append(v.decode() if isinstance(v, bytes) else str(v))

    print(f'================ {ep_key} (seed={meta["seed"]}, diff={meta["difficulty"]}, var={meta.get("perceptual_variation") or meta.get("mechanism_variation")}) ================')
    print(f'Goal: {goal}')
    print(f'Total frames: {n} (video={nv}, exec={n-nv})')

    # Inspect objects at t=0, t=nv-1, t=nv (first exec), t=n-1 (last exec)
    for label, t in [('vid_start', 0), ('vid_end', nv - 1), ('exec_start', nv), ('exec_end', n - 1)]:
        fr = pg.frame_from_h5(g[f'timestep_{t}'], 'front', t)
        sc = pg.detect(fr)
        cubes, targets, buttons, other = classify_objects(sc)
        print(f'  [{label} t={t}] total={len(sc.objects)} cubes={len(cubes)} targets={len(targets)} buttons={len(buttons)} other={len(other)} warnings={sc.warnings}')
        for tag, lst in [('cube', cubes), ('target', targets), ('button', buttons), ('other', other)]:
            for o in lst:
                print(f'    {tag:6s} id={o.id:2d} xy=({o.xy[0]:+.3f},{o.xy[1]:+.3f}) top={o.top:.3f} area={o.area*1e4:5.1f} shape={o.shape:9s} col={o.colour["name"]:7s} rgb={o.colour["rgb"]} sat={o.colour["s"]:.2f}')

    # Measure gripper events and button press in conditioning video
    print('  --- Video events (gripper close/open & low-z touches) ---')
    closed = widths[:nv] < 0.05
    # transitions
    for t in range(1, nv):
        if closed[t] and not closed[t - 1]:
            print(f'    t={t:4d} CLOSE width={widths[t]:.4f} eef=({eefs[t,0]:+.3f},{eefs[t,1]:+.3f},{eefs[t,2]:+.3f}) sg={sgs[t]}')
        elif not closed[t] and closed[t - 1]:
            print(f'    t={t:4d} OPEN  width={widths[t]:.4f} eef=({eefs[t,0]:+.3f},{eefs[t,1]:+.3f},{eefs[t,2]:+.3f}) sg={sgs[t]}')

    # Check when objects move in the conditioning video (sample every 10 frames)
    print('  --- Video target/object motion check (every 10 frames) ---')
    sample_ts = list(range(0, nv, 10))
    if (nv - 1) not in sample_ts:
        sample_ts.append(nv - 1)
    # Track targets across video
    prev_targets = None
    motion_events = []
    for t in sample_ts:
        fr = pg.frame_from_h5(g[f'timestep_{t}'], 'front', t)
        sc = pg.detect(fr)
        _, targets, _, _ = classify_objects(sc)
        t_xys = np.array([o.xy for o in targets]) if targets else np.zeros((0, 2))
        if prev_targets is not None and len(t_xys) and len(prev_targets):
            # nearest distance from each current target to previous
            dists = np.linalg.norm(t_xys[:, None, :] - prev_targets[None, :, :], axis=-1)
            min_d = dists.min(axis=1)
            max_move = float(min_d.max()) if len(min_d) else 0.0
            if max_move > 0.015:
                motion_events.append((t, len(targets), round(max_move, 3), sgs[t]))
        prev_targets = t_xys
    for me in motion_events:
        print(f'    target motion at t={me[0]:4d}: n_targets={me[1]} max_d={me[2]:.3f}m sg={me[3]}')

    # Check if targets move DURING execution!
    print('  --- Execution trajectory & motion check ---')
    exec_eefs = eefs[nv:]
    exec_widths = widths[nv:]
    exec_actions = actions[nv:]
    print(f'    exec start eef={exec_eefs[0,:3].round(3)} width={exec_widths[0]:.4f}')
    # find pick and release during execution
    for i in range(1, len(exec_eefs)):
        if exec_widths[i] < 0.05 and exec_widths[i-1] >= 0.05:
            print(f'    exec step {i:3d} CLOSE eef={exec_eefs[i,:3].round(3)} width={exec_widths[i]:.4f} sg={sgs[nv+i]}')
        if exec_widths[i] >= 0.05 and exec_widths[i-1] < 0.05:
            print(f'    exec step {i:3d} OPEN  eef={exec_eefs[i,:3].round(3)} width={exec_widths[i]:.4f} sg={sgs[nv+i]}')
    # Detailed tail of execution (last 35 steps) to see release + upward retreat!
    print('    exec last 30 steps (step, z, width, action_grip):')
    start_tail = max(0, len(exec_eefs) - 30)
    for i in range(start_tail, len(exec_eefs), 3):
        print(f'      step {i:3d}: xy=({exec_eefs[i,0]:+.3f},{exec_eefs[i,1]:+.3f}) z={exec_eefs[i,2]:.3f} w={exec_widths[i]:.4f} ag={exec_actions[i,6]:+.2f} sg={sgs[nv+i]}')
    i = len(exec_eefs) - 1
    print(f'      FINAL {i:3d}: xy=({exec_eefs[i,0]:+.3f},{exec_eefs[i,1]:+.3f}) z={exec_eefs[i,2]:.3f} w={exec_widths[i]:.4f} ag={exec_actions[i,6]:+.2f} sg={sgs[nv+i]}')

    # Check target motion during execution
    prev_t = None
    for i in range(0, len(exec_eefs), 10):
        fr = pg.frame_from_h5(g[f'timestep_{nv + i}'], 'front', nv + i)
        sc = pg.detect(fr)
        _, targets, _, _ = classify_objects(sc)
        t_xys = np.array([o.xy for o in targets]) if targets else np.zeros((0, 2))
        if prev_t is not None and len(t_xys) and len(prev_t):
            dists = np.linalg.norm(t_xys[:, None, :] - prev_t[None, :, :], axis=-1)
            max_move = float(dists.min(axis=1).max())
            if max_move > 0.015:
                print(f'    EXEC target motion at exec_step={i:3d}: max_d={max_move:.3f}m')
        prev_t = t_xys

    # Build contact sheet of key video frames + execution frames
    picks = [0]
    prev_sg = sgs[0]
    for t in range(1, n):
        if sgs[t] != prev_sg or t in (nv - 1, nv, n - 1):
            picks.append(t)
            prev_sg = sgs[t]
    # Also add frames during wait for final target swaps
    for t in range(nv):
        if 'swap' in sgs[t].lower() and (t % 20 == 0):
            picks.append(t)
    picks = sorted(set(picks))
    # Cap to 24 frames evenly if too many
    if len(picks) > 24:
        idx = np.linspace(0, len(picks) - 1, 24).astype(int)
        picks = [picks[i] for i in idx]
    tiles = []
    for t in picks:
        rgb = np.asarray(g[f'timestep_{t}/obs/front_rgb'][()])
        phase = 'V' if t < nv else 'E'
        lbl = f'{phase} t={t} {sgs[t][:26]}'
        tiles.append((rgb, lbl))
    sheet = make_sheet(tiles, cols=4)
    sheet.save(OUT_DIR / f'{ep_key}_sheet.jpg', quality=90)
    print(f'  Saved contact sheet to {OUT_DIR / (ep_key + "_sheet.jpg")} ({len(tiles)} frames)')


def main():
    with h5py.File(H5_PATH, 'r') as f:
        for epk in sorted(f.keys()):
            inspect_episode(epk, f[epk])


if __name__ == '__main__':
    main()
