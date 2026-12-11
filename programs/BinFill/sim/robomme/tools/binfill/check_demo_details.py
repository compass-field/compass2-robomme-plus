#!/usr/bin/env python3
import sys
from pathlib import Path
import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tasks import plus_geo as pg

H5 = Path('<PLUS_DEMOS_DIR>/h5/record_dataset_BinFill.h5')

def rgb_to_hsv_np(rgb):
    # rgb shape (..., 3) in [0, 255]
    arr = rgb.astype(np.float32) / 255.0
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    df = mx - mn
    h = np.zeros_like(mx)
    m = df > 1e-5
    mr = m & (mx == r)
    mg = m & (mx == g) & ~mr
    mb = m & (mx == b) & ~mr & ~mg
    h[mr] = (60.0 * ((g[mr] - b[mr]) / df[mr])) % 360.0
    h[mg] = (60.0 * ((b[mg] - r[mg]) / df[mg]) + 120.0) % 360.0
    h[mb] = (60.0 * ((r[mb] - g[mb]) / df[mb]) + 240.0) % 360.0
    s = np.where(mx > 1e-5, df / np.maximum(mx, 1e-5), 0.0)
    return h, s, mx

def classify_hue(h, s, v):
    if s < 0.28:
        return 'grey' if v > 0.25 else 'black'
    if h < 18 or h >= 340: return 'red'
    if h < 42: return 'orange'
    if h < 75: return 'yellow'
    if h < 155: return 'green'
    if h < 205: return 'cyan'
    if h < 268: return 'blue'
    return 'magenta'

with h5py.File(H5, 'r') as f:
    for ep_name in sorted(f.keys()):
        g = f[ep_name]
        n = len([k for k in g.keys() if k.startswith('timestep_')])
        print(f'\n=== {ep_name} ===')
        bounds = []
        prev_sg = None
        for t in range(n):
            sg = g[f'timestep_{t}/info/simple_subgoal'][()]
            if isinstance(sg, bytes): sg = sg.decode('utf-8', 'replace')
            if sg != prev_sg:
                bounds.append((t, sg))
                prev_sg = sg
        # Check wrist camera during 'put it into the bin' (10 steps after pickup transition)
        for bi, (t0, sg) in enumerate(bounds):
            if 'put' in sg:
                prev_pick = bounds[bi-1][1] if bi > 0 else ''
                t_chk = min(t0 + 15, (bounds[bi+1][0] if bi+1 < len(bounds) else n) - 1)
                wrgb = g[f'timestep_{t_chk}/obs/wrist_rgb'][()]
                wdep = g[f'timestep_{t_chk}/obs/wrist_depth'][()][..., 0]
                # Held cube is close to wrist camera (depth < 180mm) in lower half of image!
                roi_rgb = wrgb[128:256, 48:208]
                roi_dep = wdep[128:256, 48:208]
                h, s, v = rgb_to_hsv_np(roi_rgb)
                mask = (roi_dep > 20) & (roi_dep < 180) & (s > 0.45) & (v > 0.15)
                if mask.sum() > 20:
                    # circular mean of hue
                    ang = np.deg2rad(h[mask])
                    mh = (np.rad2deg(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) + 360) % 360
                    ms = float(np.median(s[mask]))
                    mv = float(np.median(v[mask]))
                    cname = classify_hue(mh, ms, mv)
                    print(f'  t={t_chk:4d} ({prev_pick:28s}): wrist close-sat px={int(mask.sum()):5d} -> {cname:8s} (H={mh:.1f}, S={ms:.2f}, V={mv:.2f})')
                else:
                    print(f'  t={t_chk:4d} ({prev_pick:28s}): NO close-sat px ({int(mask.sum())})')

        # Check belt x/y bounds if belt exists
        fr0 = pg.frame_from_h5(g['timestep_0'], 'front', 0)
        sc0 = pg.detect(fr0, white_balance=True)
        belts = [o for o in sc0.objects if o.kind == 'large' and o.area > 0.05]
        if belts:
            belt = belts[0]
            h_min = belt.top + 0.012
            xs, ys = [], []
            n_cubes_list = []
            for t in range(100, n - 80, 20):
                fr = pg.frame_from_h5(g[f'timestep_{t}'], 'front', t)
                sc = pg.detect(fr, h_min=h_min, white_balance=True)
                cubes = [o for o in sc.objects if 0.0005 < o.area < 0.0050 and belt.top + 0.020 < o.top < belt.top + 0.060]
                n_cubes_list.append(len(cubes))
                for c in cubes:
                    xs.append(c.xy[0]); ys.append(c.xy[1])
            print(f'  Belt cubes detected (t=100..{n-80} step 20): min={min(n_cubes_list)} med={np.median(n_cubes_list):.1f} max={max(n_cubes_list)}')
            print(f'  Cube XY range on belt: x=[{min(xs):+.3f}, {max(xs):+.3f}], y=[{min(ys):+.3f}, {max(ys):+.3f}]')
