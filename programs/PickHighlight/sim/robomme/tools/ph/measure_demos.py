#!/usr/bin/env python3
"""Fast measurement of PickHighlight Plus demos (highlights, rearrangements, button press, pick/place kinematics)."""
import sys
from pathlib import Path
import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tasks import plus_geo as pg

H5_PATH = Path('<PLUS_DEMOS_DIR>/h5/record_dataset_PickHighlight.h5')

def _s(v):
    if isinstance(v, bytes): return v.decode('utf-8', errors='replace')
    if isinstance(v, np.ndarray) and v.ndim == 0: return _s(v.item())
    return str(v)

with h5py.File(H5_PATH, 'r') as f:
    for ep_name in sorted(f.keys()):
        g = f[ep_name]
        s = g['setup']
        seed = int(s['seed'][()])
        diff = _s(s['difficulty'][()])
        n = len([k for k in g.keys() if k.startswith('timestep_')])
        print(f'================ {ep_name} (seed={seed}, diff={diff}, n={n}) ================', flush=True)

        fr0 = pg.frame_from_h5(g['timestep_0'], 'front', 0)
        sc0 = pg.detect(fr0)
        btn = [o for o in sc0.objects if o.area > 0.0035]
        cubes0 = [o for o in sc0.objects if o.area <= 0.0035]
        print(f't=0: {len(cubes0)} cubes (top={np.median([c.top for c in cubes0]):.4f}, area={np.median([c.area for c in cubes0])*1e4:.1f}cm2), {len(btn)} button(s): {[(np.round(b.xy,3).tolist(), round(b.top,3), round(b.area*1e4,1)) for b in btn]}', flush=True)

        # 1. Exact highlight window frame-by-frame in t=0..120
        rgb0 = np.asarray(g['timestep_0/obs/front_rgb'][()], dtype=np.float32)
        cube_hl_frames = []
        for t in range(min(n, 120)):
            rgb = np.asarray(g[f'timestep_{t}/obs/front_rgb'][()], dtype=np.float32)
            hl_cubes = []
            for idx, c in enumerate(cubes0):
                u0, v0, u1, v1 = c.bbox
                ru0, rv0 = max(0, u0 - 10), max(0, v0 - 8)
                ru1, rv1 = min(256, u1 + 10), min(256, v1 + 10)
                patch = rgb[rv0:rv1, ru0:ru1]
                patch0 = rgb0[rv0:rv1, ru0:ru1]
                mask = np.ones(patch.shape[:2], dtype=bool)
                mask[max(0, v0-rv0):max(0, v1-rv0), max(0, u0-ru0):max(0, u1-ru0)] = False
                bright_delta = (patch.min(axis=-1) > 200) & (patch0.min(axis=-1) < 190) & mask
                if int(bright_delta.sum()) >= 12:
                    hl_cubes.append(idx)
            if hl_cubes:
                cube_hl_frames.append((t, hl_cubes))
        if cube_hl_frames:
            print(f'Cube highlight window: t={cube_hl_frames[0][0]}..{cube_hl_frames[-1][0]} (len={len(cube_hl_frames)}), n_cubes_hl={len(cube_hl_frames[0][1])}, ids={cube_hl_frames[0][1]}', flush=True)
            sets = set(tuple(x[1]) for x in cube_hl_frames)
            print(f'  Unique highlight sets across window: {len(sets)} (sample: {list(sets)[:3]})', flush=True)

        # 2. Sample every 5 frames with plus_geo (h_min=0.020) to detect rearrangement windows and speeds
        prev_xy = None
        motion_windows = []
        in_motion = False
        m_start, m_max_v, m_n_moving = 0, 0.0, 0
        step_stride = 5
        for t in range(0, n, step_stride):
            fr = pg.frame_from_h5(g[f'timestep_{t}'], 'front', t)
            sc = pg.detect(fr, h_min=0.020)
            cxy = np.array([o.xy for o in sc.objects if o.area < 0.0035 and 0.032 < o.top < 0.060])
            if prev_xy is not None and len(cxy) > 0 and len(prev_xy) > 0:
                dists = np.linalg.norm(cxy[:, None, :] - prev_xy[None, :, :], axis=-1)
                min_d = dists.min(axis=1)
                moving = min_d[(min_d > 0.008) & (min_d < 0.08)]
                n_mov = int(len(moving))
                max_v = float(moving.max() / step_stride) if n_mov > 0 else 0.0
                if n_mov >= 2 and max_v > 0.0025:
                    if not in_motion:
                        in_motion, m_start, m_max_v, m_n_moving = True, t, max_v, n_mov
                    else:
                        m_max_v = max(m_max_v, max_v)
                        m_n_moving = max(m_n_moving, n_mov)
                else:
                    if in_motion:
                        motion_windows.append((m_start, t-step_stride, m_n_moving, round(m_max_v*20, 3)))
                        in_motion = False
            prev_xy = cxy
        if in_motion:
            motion_windows.append((m_start, n-1, m_n_moving, round(m_max_v*20, 3)))
        print(f'Cube motion windows (start, end, max_moving, peak_m_s): {motion_windows}', flush=True)

        # 3. Kinematics of button press and pick/place
        eefs = np.array([np.asarray(g[f'timestep_{t}/obs/eef_state'][()], dtype=float) for t in range(n)])
        grips = np.array([np.asarray(g[f'timestep_{t}/obs/gripper_state'][()], dtype=float).mean() for t in range(n)])
        sgs = [_s(g[f'timestep_{t}/info/simple_subgoal'][()]) for t in range(n)]
        print(f'  t=0..50 eef_z: t0={eefs[0,2]:.3f}, t20={eefs[20,2]:.3f}, t30={eefs[30,2]:.3f}, t40={eefs[40,2]:.3f}, t50={eefs[50,2]:.3f}', flush=True)
        b1_ts = [t for t, sg in enumerate(sgs) if sg == 'press the button' and t < 200]
        b2_ts = [t for t, sg in enumerate(sgs) if sg == 'press the button' and t > 200]
        for lbl, ts in [('btn1', b1_ts), ('btn2', b2_ts)]:
            if ts:
                zs = eefs[ts, 2]
                t_min = ts[int(np.argmin(zs))]
                print(f'  {lbl}: t={ts[0]}..{ts[-1]}, min_z={zs.min():.4f} at t={t_min}, xy={np.round(eefs[t_min,:2],3).tolist()}, grip_at_min={grips[t_min]:.4f}', flush=True)
        pick_max_z, place_min_z = [], []
        prev, st = None, 0
        for t, sg in enumerate(sgs + ['END']):
            if sg != prev:
                if prev is not None and 'pick up' in prev:
                    pick_max_z.append(round(float(eefs[st:t, 2].max()), 3))
                if prev is not None and 'place' in prev:
                    place_min_z.append(round(float(eefs[st:t, 2].min()), 3))
                prev, st = sg, t
        print(f'  pick max_z: {pick_max_z}, place min_z: {place_min_z}', flush=True)
