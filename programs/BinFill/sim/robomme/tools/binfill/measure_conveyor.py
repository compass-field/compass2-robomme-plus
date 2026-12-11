#!/usr/bin/env python3
import sys
from pathlib import Path
import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tasks import plus_geo as pg

H5 = Path('<PLUS_DEMOS_DIR>/h5/record_dataset_BinFill.h5')

with h5py.File(H5, 'r') as f:
    for ep_name in sorted(f.keys()):
        g = f[ep_name]
        n = len([k for k in g.keys() if k.startswith('timestep_')])
        print(f'\n================ {ep_name} (n={n}) ================')
        # Frame 0: check for large conveyor belt
        fr0 = pg.frame_from_h5(g['timestep_0'], 'front', 0)
        sc0 = pg.detect(fr0, white_balance=True)
        belts = [o for o in sc0.objects if o.kind == 'large' and o.area > 0.05]
        print(f't=0 objects: {len(sc0.objects)}, large belts: {len(belts)}')
        for o in sc0.objects:
            # Inspect RGB inside bbox: check center pixel brightness vs rim
            u0, v0, u1, v1 = o.bbox
            crop = fr0.rgb[v0:v1+1, u0:u1+1]
            ch, cw = crop.shape[:2]
            inner = crop[ch//4:max(ch//4+1, 3*ch//4), cw//4:max(cw//4+1, 3*cw//4)]
            dark_frac = float(np.mean(inner.max(axis=-1) < 45)) if inner.size else 0.0
            bright_frac = float(np.mean(inner.min(axis=-1) > 150)) if inner.size else 0.0
            print(f'  id={o.id} xy=({o.xy[0]:+.3f},{o.xy[1]:+.3f}) top={o.top:.3f} area={o.area*1e4:6.1f}cm2 '
                  f'LxW={o.length:.3f}x{o.width:.3f} kind={o.kind:6s} col={o.colour["name"]:7s} '
                  f'dark_in={dark_frac:.2f} bright_in={bright_frac:.2f}')

        if belts:
            belt = belts[0]
            belt_z = belt.top
            print(f'Conveyor belt detected: xy={belt.xy}, top={belt_z:.4f}, L={belt.length:.3f}, W={belt.width:.3f}')
            # Test plus_geo with h_min = belt_z + 0.012 to segment cubes ON TOP of belt!
            # Also track cubes across t=50..250 every 5 steps to measure velocity!
            h_min = belt_z + 0.012
            prev_objs = None
            vels = []
            color_stats = {}
            for t in range(40, min(n, 300), 5):
                fr = pg.frame_from_h5(g[f'timestep_{t}'], 'front', t)
                sc = pg.detect(fr, h_min=h_min, white_balance=True)
                # Keep cube-sized objects in belt x/y range
                cubes = [o for o in sc.objects if o.area * 1e4 < 45 and o.top > belt_z + 0.025 and o.top < belt_z + 0.055 and abs(o.xy[0] - belt.xy[0]) < 0.20]
                for c in cubes:
                    cname = c.colour['name']
                    color_stats.setdefault(cname, []).append((c.colour['h'], c.colour['s'], c.colour['v'], tuple(c.colour['rgb'])))
                if prev_objs is not None:
                    for c in cubes:
                        best_d = 999
                        best_dv = None
                        for p in prev_objs:
                            if p.colour['name'] != c.colour['name']:
                                continue
                            d = np.linalg.norm(np.array(c.xy) - np.array(p.xy))
                            if d < best_d:
                                best_d = d
                                best_dv = np.array(c.xy) - np.array(p.xy)
                        if best_d < 0.05:
                            vels.append(best_dv / 5.0) # metres per step (at 20 Hz)
                prev_objs = cubes
            if vels:
                vels = np.array(vels)
                med_v = np.median(vels, axis=0)
                print(f'Measured cube velocity (N={len(vels)}): vx={med_v[0]:+.5f}, vy={med_v[1]:+.5f} m/step '
                      f'= ({med_v[0]*20:+.4f}, {med_v[1]*20:+.4f}) m/s | p10/p90 vy=({np.percentile(vels[:,1],10):+.5f}, {np.percentile(vels[:,1],90):+.5f})')
            print('Detected cube colors on belt (t=40..300, step 5):')
            for cname, vals in sorted(color_stats.items()):
                hs = [v[0] for v in vals]
                ss = [v[1] for v in vals]
                vs = [v[2] for v in vals]
                print(f'  {cname:8s}: n={len(vals):3d} H=[{min(hs):.0f},{max(hs):.0f}] S=[{min(ss):.2f},{max(ss):.2f}] V=[{min(vs):.2f},{max(vs):.2f}] sample_rgb={vals[0][3]}')

        # Detailed expert trajectory at pickup and drop
        bounds = []
        prev_sg = None
        for t in range(n):
            sg = g[f'timestep_{t}/info/simple_subgoal'][()]
            if isinstance(sg, bytes): sg = sg.decode('utf-8', 'replace')
            if sg != prev_sg:
                bounds.append((t, sg))
                prev_sg = sg
        print('Detailed pick/drop/press analysis:')
        for bi, (t0, sg) in enumerate(bounds):
            t1 = bounds[bi+1][0] if bi+1 < len(bounds) else n
            eefs = np.array([g[f'timestep_{t}/obs/eef_state'][()] for t in range(t0, t1)])
            grips = np.array([np.mean(g[f'timestep_{t}/obs/gripper_state'][()]) for t in range(t0, t1)])
            if 'pick' in sg:
                # find first frame gripper closes below 0.030
                ci = np.where(grips < 0.030)[0]
                ci = int(ci[0]) if len(ci) else -1
                if ci >= 0:
                    # measure xy motion during descent (ci-15..ci)
                    i0 = max(0, ci - 15)
                    dxy = eefs[ci, :2] - eefs[i0, :2]
                    print(f'  PICK {sg:28s}: close@+{ci:3d} (t={t0+ci:3d}) xy=({eefs[ci,0]:+.3f},{eefs[ci,1]:+.3f}) z={eefs[ci,2]:.3f} '
                          f'lead_dxy=({dxy[0]:+.3f},{dxy[1]:+.3f}) end_z={eefs[-1,2]:.3f}')
            elif 'put' in sg:
                # find first frame gripper opens > 0.025
                oi = np.where(grips > 0.025)[0]
                oi = int(oi[0]) if len(oi) else -1
                if oi >= 0:
                    print(f'  PUT  {sg:28s}: open@+{oi:3d} (t={t0+oi:3d}) xy=({eefs[oi,0]:+.3f},{eefs[oi,1]:+.3f}) z={eefs[oi,2]:.3f} '
                          f'end_z={eefs[-1,2]:.3f} max_z={eefs[:,2].max():.3f}')
            elif 'button' in sg:
                zi = int(np.argmin(eefs[:, 2]))
                print(f'  BTN  {sg:28s}: min_z={eefs[zi,2]:.3f}@+{zi:3d} xy=({eefs[zi,0]:+.3f},{eefs[zi,1]:+.3f}) g={grips[zi]:.3f}')
