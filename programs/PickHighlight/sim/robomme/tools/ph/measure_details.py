#!/usr/bin/env python3
"""Exact measurements of highlight disks, swap trajectories, and button/pick/place kinematics on the 3 demos."""
import sys
from pathlib import Path
import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tasks import plus_geo as pg

H5_PATH = Path('<PLUS_DEMOS_DIR>/h5/record_dataset_PickHighlight.h5')

def backproject(depth_mm, ext, K=None):
    H, W = depth_mm.shape[:2]
    if K is None:
        f = W / 2.0
        K = np.array([[f, 0, W/2.0], [0, f, H/2.0], [0, 0, 1.0]])
    z = depth_mm.astype(np.float64) / 1000.0
    v, u = np.mgrid[0:H, 0:W]
    x = (u - K[0, 2]) * z / K[0, 0]
    y = (v - K[1, 2]) * z / K[1, 1]
    Pc = np.stack([x, y, z], axis=-1) # (H,W,3)
    R = ext[:3, :3]
    t = ext[:3, 3]
    Pw = (Pc - t) @ R # since Pc = Pw @ R.T + t => Pw = (Pc - t) @ R
    return Pw

with h5py.File(H5_PATH, 'r') as f:
    for ep_name in sorted(f.keys()):
        g = f[ep_name]
        n = len([k for k in g.keys() if k.startswith('timestep_')])
        diff = g['setup/difficulty'][()].decode()
        print(f'================ {ep_name} ({diff}, n={n}) ================', flush=True)

        # Frame 0 baseline
        fr0 = pg.frame_from_h5(g['timestep_0'], 'front', 0)
        sc0 = pg.detect(fr0)
        btn = [o for o in sc0.objects if o.area > 0.0035][0]
        cubes0 = [o for o in sc0.objects if o.area <= 0.0035]
        ext0 = fr0.extrinsic
        Pw0 = backproject(fr0.depth.squeeze(), ext0)
        rgb0 = fr0.rgb.astype(np.float32)

        # For each cube at t=0, compute world-space annulus mask around cube xy (r in [0.026, 0.048] m, z < 0.025m)
        # Note: cube half_size ~ 0.02m (corner at 0.028m), highlight disk radius ~ 0.05m!
        annuli = []
        for c in cubes0:
            dxy = np.linalg.norm(Pw0[..., :2] - np.array(c.xy), axis=-1)
            # Also exclude pixels closer to another cube than to c!
            other_min = np.full(dxy.shape, 1e9)
            for c2 in cubes0:
                if c2.id == c.id: continue
                other_min = np.minimum(other_min, np.linalg.norm(Pw0[..., :2] - np.array(c2.xy), axis=-1))
            m = (dxy >= 0.024) & (dxy <= 0.052) & (dxy < other_min - 0.004) & (Pw0[..., 2] < 0.020) & (Pw0[..., 2] > -0.015)
            annuli.append(m)

        # Check brightness change in each cube's annulus for t=0..70
        # Highlight disk makes annulus pixels brighter and less saturated (white) AND depth rises by ~1-2mm (or 5-10mm? Earlier top=0.011!)
        print('Per-frame highlight detection (t=0..70):', flush=True)
        active_ts = []
        for t in range(min(n, 70)):
            rgb = np.asarray(g[f'timestep_{t}/obs/front_rgb'][()], dtype=np.float32)
            dep = np.asarray(g[f'timestep_{t}/obs/front_depth'][()], dtype=np.float32).squeeze()
            Pw = backproject(dep, ext0)
            dz = Pw[..., 2] - Pw0[..., 2] # height rise
            drgb = rgb.mean(axis=-1) - rgb0.mean(axis=-1)
            scores = []
            hl_ids = []
            for idx, m in enumerate(annuli):
                if m.sum() == 0:
                    scores.append((0.0, 0.0))
                    continue
                # Ignore pixels occluded by robot (Pw[...,2] > 0.05)
                vis = m & (Pw[..., 2] < 0.03)
                if vis.sum() < 5:
                    scores.append((0.0, 0.0))
                    continue
                # Fraction of annulus pixels that became much brighter (>+40) or white (min_rgb>200 & drgb>30)
                bright_frac = float(((drgb[vis] > 40) & (rgb[vis].min(axis=-1) > 190)).mean())
                dz_med = float(np.median(dz[vis]))
                scores.append((round(bright_frac, 2), round(dz_med*1000, 1)))
                if bright_frac > 0.25:
                    hl_ids.append(idx)
            if hl_ids:
                active_ts.append((t, hl_ids, [scores[i] for i in hl_ids]))
        if active_ts:
            print(f'  Exact highlight frames: t={active_ts[0][0]}..{active_ts[-1][0]} (duration={active_ts[-1][0]-active_ts[0][0]+1} steps)', flush=True)
            print(f'  Highlighted cube indices at t={active_ts[0][0]}: {active_ts[0][1]} (count={len(active_ts[0][1])})', flush=True)
            print(f'  Sample scores (bright_frac, dz_mm) at t={active_ts[0][0]}: {active_ts[0][2]}', flush=True)
            # Check non-highlighted max score at t=active_ts[0][0]
            t_mid = active_ts[len(active_ts)//2][0]
            rgb = np.asarray(g[f'timestep_{t_mid}/obs/front_rgb'][()], dtype=np.float32)
            dep = np.asarray(g[f'timestep_{t_mid}/obs/front_depth'][()], dtype=np.float32).squeeze()
            Pw = backproject(dep, ext0)
            drgb = rgb.mean(axis=-1) - rgb0.mean(axis=-1)
            non_hl = []
            for idx, m in enumerate(annuli):
                if idx in active_ts[0][1]: continue
                vis = m & (Pw[..., 2] < 0.03)
                bf = float(((drgb[vis] > 40) & (rgb[vis].min(axis=-1) > 190)).mean()) if vis.sum() >= 5 else 0.0
                dz_med = float(np.median((Pw[...,2]-Pw0[...,2])[vis]))*1000 if vis.sum() >= 5 else 0.0
                non_hl.append((idx, round(bf, 2), round(dz_med, 1)))
            print(f'  Non-hl scores at t={t_mid}: {non_hl}', flush=True)

        # Check button press 1 & 2 exact z trajectory near button xy
        eefs = np.array([np.asarray(g[f'timestep_{t}/obs/eef_state'][()], dtype=float) for t in range(n)])
        grips = np.array([np.asarray(g[f'timestep_{t}/obs/gripper_state'][()], dtype=float).mean() for t in range(n)])
        sgs = [g[f'timestep_{t}/info/simple_subgoal'][()].decode() for t in range(n)]
        bxy = np.array(btn.xy)
        for lbl, cond in [('btn1', lambda t: t < 200), ('btn2', lambda t: t > n - 200)]:
            near = [t for t in range(n) if cond(t) and np.linalg.norm(eefs[t, :2] - bxy) < 0.04 and eefs[t, 2] < 0.08]
            if near:
                zs = eefs[near, 2]
                t_min = near[int(np.argmin(zs))]
                print(f'  {lbl} near button {np.round(bxy,3).tolist()}: t={near[0]}..{near[-1]} (dur={len(near)}), min_z={zs.min():.4f} at t={t_min}, offset={np.round(eefs[t_min,:2]-bxy,3).tolist()}, grip={grips[t_min]:.4f}', flush=True)

        # Inspect first swap window frame-by-frame (every 2 steps) to see swap geometry (arc vs straight, pair vs cycle, speed, min separation)
        # Find first frame after t=40 where any cube moves > 0.005m from t=0
        # Use fast connected components on height > 0.025m!
        print('  Checking first rearrangement (t=40..105, every 3 steps):', flush=True)
        prev_pts = np.array([c.xy for c in cubes0])
        for t in range(40, min(n, 105), 3):
            fr = pg.frame_from_h5(g[f'timestep_{t}'], 'front', t)
            sc = pg.detect(fr, h_min=0.022)
            pts = np.array([o.xy for o in sc.objects if o.area < 0.0035 and 0.032 < o.top < 0.060])
            if len(pts) == 0: continue
            d0 = np.linalg.norm(pts[:, None, :] - np.array([c.xy for c in cubes0])[None, :, :], axis=-1).min(axis=1)
            dp = np.linalg.norm(pts[:, None, :] - prev_pts[None, :, :], axis=-1).min(axis=1)
            n_moved_from_0 = int((d0 > 0.015).sum())
            n_moving_now = int(((dp > 0.005) & (dp < 0.06)).sum())
            if n_moving_now > 0 or n_moved_from_0 > 0:
                print(f'    t={t:3d}: n_det={len(pts):2d}, moved_from_t0={n_moved_from_0:2d}, moving_now={n_moving_now:2d}, max_step_disp={dp[dp<0.06].max()*100 if (dp<0.06).any() else 0:.2f}cm/3steps', flush=True)
            prev_pts = pts
