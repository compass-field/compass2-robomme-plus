#!/usr/bin/env python3
"""Inspect exact cube positions during swap 1 (t=55..100) and swap 2 (t=195..240) of episode_0."""
import sys
from pathlib import Path
import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tasks import plus_geo as pg

H5_PATH = Path('<PLUS_DEMOS_DIR>/h5/record_dataset_PickHighlight.h5')

with h5py.File(H5_PATH, 'r') as f:
    g = f['episode_0']
    fr0 = pg.frame_from_h5(g['timestep_0'], 'front', 0)
    sc0 = pg.detect(fr0)
    btn = [o for o in sc0.objects if o.area > 0.0035][0]
    cubes0 = [o for o in sc0.objects if o.area <= 0.0035]
    print('t=0 cubes:', [(i, np.round(c.xy, 3).tolist(), c.colour['name']) for i, c in enumerate(cubes0)])
    for lbl, t_range in [('SWAP 1 (55..98)', range(55, 99, 3)), ('SWAP 2 (195..240)', range(195, 241, 3))]:
        print(f'=== {lbl} ===')
        for t in t_range:
            fr = pg.frame_from_h5(g[f'timestep_{t}'], 'front', t)
            sc = pg.detect(fr, h_min=0.022)
            cs = [o for o in sc.objects if o.area < 0.0035 and np.hypot(o.xy[0]-btn.xy[0], o.xy[1]-btn.xy[1]) > 0.04]
            pts = [np.round(o.xy, 3).tolist() for o in cs]
            print(f'  t={t:3d} eef={np.round(fr.eef[:3],3).tolist()} grip={fr.finger:.3f} n={len(cs)}: {pts}')
