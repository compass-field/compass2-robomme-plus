#!/usr/bin/env python3
import json, sys
from pathlib import Path
import h5py
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tasks import plus_geo as pg

H5 = Path('<PLUS_DEMOS_DIR>/h5/record_dataset_BinFill.h5')
OUT = Path('<DEV_RUNS_DIR>')
OUT.mkdir(parents=True, exist_ok=True)


def make_sheet(ep_name, g, ts_list, out_path, cam='front', scale=1):
    cols = 6
    rows = (len(ts_list) + cols - 1) // cols
    W = 256 * scale
    H = 256 * scale + 28
    canvas = Image.new('RGB', (cols * W, rows * H), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)
    for i, t in enumerate(ts_list):
        r, c = divmod(i, cols)
        rgb = g[f'timestep_{t}/obs/{cam}_rgb'][()]
        sg = g[f'timestep_{t}/info/simple_subgoal'][()]
        if isinstance(sg, bytes):
            sg = sg.decode('utf-8', 'replace')
        eef = g[f'timestep_{t}/obs/eef_state'][()]
        grip = g[f'timestep_{t}/obs/gripper_state'][()]
        im = Image.fromarray(rgb)
        if scale != 1:
            im = im.resize((W, 256 * scale), Image.NEAREST)
        canvas.paste(im, (c * W, r * H + 28))
        lbl = f't={t} z={eef[2]:.2f} g={np.mean(grip):.3f}'
        draw.text((c * W + 4, r * H + 2), lbl, fill=(255, 255, 0))
        draw.text((c * W + 4, r * H + 14), sg[:38], fill=(180, 255, 180))
    canvas.save(out_path, quality=92)


with h5py.File(H5, 'r') as f:
    for ep_name in sorted(f.keys()):
        g = f[ep_name]
        n = len([k for k in g.keys() if k.startswith('timestep_')])
        goal = g['setup/task_goal'][()]
        if hasattr(goal, '__len__'):
            goal = goal[0]
        if isinstance(goal, bytes):
            goal = goal.decode('utf-8', 'replace')
        diff = g['setup/difficulty'][()]
        if isinstance(diff, bytes):
            diff = diff.decode('utf-8', 'replace')
        print(f'\n================ {ep_name} ({diff}, n={n}) ================')
        print('Goal:', goal)

        # Collect subgoal boundaries
        bounds = []
        prev_sg = None
        for t in range(n):
            sg = g[f'timestep_{t}/info/simple_subgoal'][()]
            if isinstance(sg, bytes):
                sg = sg.decode('utf-8', 'replace')
            if sg != prev_sg:
                bounds.append((t, sg))
                prev_sg = sg

        # Sample frames: every 40 steps + subgoal boundaries
        sample_ts = sorted(set(list(range(0, n, max(1, n // 24))) + [b[0] for b in bounds] + [n - 1]))
        # Trim to 30 frames max evenly
        if len(sample_ts) > 30:
            idxs = np.linspace(0, len(sample_ts) - 1, 30).astype(int)
            sample_ts = [sample_ts[i] for i in idxs]
        make_sheet(ep_name, g, sample_ts, OUT / f'{ep_name}_front.jpg', cam='front', scale=1)

        # Analyze trajectories per subgoal
        for bi, (t0, sg) in enumerate(bounds):
            t1 = bounds[bi + 1][0] if bi + 1 < len(bounds) else n
            eefs = np.array([g[f'timestep_{t}/obs/eef_state'][()] for t in range(t0, t1)])
            grips = np.array([np.mean(g[f'timestep_{t}/obs/gripper_state'][()]) for t in range(t0, t1)])
            acts = np.array([g[f'timestep_{t}/action/joint_action'][()] for t in range(t0, t1)])
            # find min z, gripper transitions
            z_min_i = int(np.argmin(eefs[:, 2]))
            z_max_i = int(np.argmax(eefs[:, 2]))
            # gripper open/close transitions
            g_cmd = acts[:, 7]
            close_ts = np.where(g_cmd < 0)[0]
            open_ts = np.where(g_cmd > 0)[0]
            print(f'  [{t0:4d}..{t1:4d}] ({t1-t0:3d} steps) {sg:32s} | '
                  f'end_xy=({eefs[-1,0]:+.3f},{eefs[-1,1]:+.3f}) z={eefs[-1,2]:.3f} | '
                  f'min_z={eefs[z_min_i,2]:.3f}@+{z_min_i} xy=({eefs[z_min_i,0]:+.3f},{eefs[z_min_i,1]:+.3f}) | '
                  f'g_end={grips[-1]:.3f} g_min={grips.min():.3f} g_max={grips.max():.3f}')

        # Run plus_geo on t=0 and several frames to measure objects, bin, button, motion
        for t in [0, min(50, n-1), min(150, n-1), min(300, n-1), n-1]:
            fr = pg.frame_from_h5(g[f'timestep_{t}'], 'front', t)
            sc = pg.detect(fr, white_balance=True)
            print(f'  plus_geo(front, wb=True) t={t:4d}: n={len(sc.objects)} dropped={len(sc.dropped)} warns={sc.warnings}')
            for ob in sc.objects:
                print(f'    id={ob.id:2d} xy=({ob.xy[0]:+.3f},{ob.xy[1]:+.3f}) top={ob.top:.3f} '
                      f'area={ob.area:6.1f} LxW={ob.length:.3f}x{ob.width:.3f} '
                      f'kind={ob.kind:6s} shape={ob.shape:9s} col={ob.colour["name"]:7s} '
                      f'rgb={ob.colour["rgb"]} hsv=({ob.colour["h"]:.0f},{ob.colour["s"]:.2f},{ob.colour["v"]:.2f})')
