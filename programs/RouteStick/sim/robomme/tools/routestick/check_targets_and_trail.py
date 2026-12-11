import sys
sys.path.insert(0, '<DEV_ROOT>')
from pathlib import Path
import h5py
import numpy as np
from tasks import plus_geo as pg

H5 = Path('<PLUS_DEMOS_DIR>/h5/record_dataset_RouteStick.h5')

def detect_layout(fr):
    sc_t = pg.detect(fr) # default drops tall > 0.12 -> gets circular targets!
    sc_all = pg.detect(fr, drop=('fragment',), tall=0.05) # keeps tall > 0.05 too
    targs = [o for o in sc_all.objects if o.top < 0.04 and 0.0005 < o.area < 0.004]
    boards = [o for o in sc_all.objects if o.top >= 0.05]
    targs.sort(key=lambda o: o.xy[1])
    boards.sort(key=lambda o: o.xy[1])
    return targs, boards

with h5py.File(H5, 'r') as f:
    for ep in sorted(f.keys()):
        g = f[ep]
        ts = sorted([k for k in g.keys() if k.startswith('timestep_')], key=lambda x: int(x.split('_')[1]))
        v0 = [i for i, tk in enumerate(ts) if bool(g[tk]['info']['is_video_demo'][()])][0]
        e0 = [i for i, tk in enumerate(ts) if not bool(g[tk]['info']['is_video_demo'][()])][0]
        print(f'=== {ep} ===')
        for name, idx in [('v0', v0), ('e0', e0)]:
            fr = pg.frame_from_h5(g[ts[idx]], 'front')
            targs, boards = detect_layout(fr)
            print(f'  {name}: n_targs={len(targs)}, n_boards={len(boards)}, board_tops={[round(b.top,3) for b in boards]}, board_LW={[(round(b.length,3), round(b.width,3)) for b in boards]}')
            if len(targs) >= 2 and len(boards) >= 2:
                txy = np.array([t.xy for t in targs])
                bxy = np.array([b.xy for b in boards])
                # Check midpoint consistency between targets and boards
                mids = 0.5 * (txy[:-1] + txy[1:])
                if len(mids) == len(bxy):
                    err = np.linalg.norm(mids - bxy, axis=1)
                    print(f'    |mid(t_i, t_next) - b_i| = {np.round(err, 4)} (max={err.max():.4f})')
                # Check spacing uniformity
                tsp = np.linalg.norm(np.diff(txy, axis=0), axis=1)
                print(f'    target spacings = {np.round(tsp, 4)}')
        # Check exact eef xy at target visits vs plus_geo target xy at e0
        fr_e = pg.frame_from_h5(g[ts[e0]], 'front')
        targs_e, boards_e = detect_layout(fr_e)
        txy_e = np.array([t.xy for t in targs_e])
        eef_e = np.array([g[tk]['obs']['eef_state'][()] for tk in ts[e0:]], dtype=float)
        # Check minimum distance of eef_e to each visited target
        min_d = [float(np.linalg.norm(eef_e[:, :2] - t, axis=1).min()) for t in txy_e]
        print(f'  min_dist(exec_eef, detected_targets) = {[round(d, 4) for d in min_d]}')
        # Check yaw at start/mid/end of first arc in ep1 and ep2
        if ep in ('episode_1', 'episode_2'):
            zmin = np.percentile(eef_e[:, 2], 10)
            # Find where stick arrives at start target (first time z < zmin + 0.005)
            k_start = int(np.where(eef_e[:, 2] < zmin + 0.005)[0][0])
            print(f'  descent to start ends at e{k_start}: xy={np.round(eef_e[k_start,:2],3)}, z={eef_e[k_start,2]:.4f}, yaw={eef_e[k_start,5]:+.3f}')
            # Print yaw and tangent angle every 10 frames during first arc
            for k in range(k_start, min(k_start+100, len(eef_e)-1), 10):
                dxy = eef_e[k+1, :2] - eef_e[k, :2]
                hdg = float(np.arctan2(dxy[1], dxy[0])) if np.linalg.norm(dxy) > 1e-4 else float('nan')
                yaw = float(eef_e[k, 5])
                diff = float(np.angle(np.exp(1j*(yaw - hdg)))) if np.isfinite(hdg) else float('nan')
                print(f'    e{k:3d}: xy=({eef_e[k,0]:+.3f},{eef_e[k,1]:+.3f}) z={eef_e[k,2]:.3f} hdg={hdg:+.2f} yaw={yaw:+.2f} yaw-hdg={diff:+.2f}')
