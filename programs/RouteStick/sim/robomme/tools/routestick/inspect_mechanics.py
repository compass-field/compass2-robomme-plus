from pathlib import Path
import h5py
import numpy as np
from scipy.ndimage import label

H5 = Path('<PLUS_DEMOS_DIR>/h5/record_dataset_RouteStick.h5')

def backproject(depth_mm, K, ext):
    h, w = depth_mm.shape
    ys, xs = np.mgrid[0:h, 0:w]
    d = depth_mm.astype(float) / 1000.0
    fx, fy, cx, cy = K[0,0], K[1,1], K[0,2], K[1,2]
    Pc = np.stack([(xs - cx) * d / fx, (ys - cy) * d / fy, d], axis=-1)
    R, t = ext[:3, :3], ext[:3, 3]
    return (Pc - t) @ R

def get_boards(depth_mm, K, ext):
    Pw = backproject(depth_mm, K, ext)
    z = Pw[..., 2]
    m = (depth_mm > 0) & (z > 0.035) & (z < 0.25) & (Pw[..., 0] > -0.42) & (Pw[..., 0] < 0.35)
    lbl, n = label(m)
    boards = []
    for i in range(1, n+1):
        bm = (lbl == i)
        if bm.sum() < 15: continue
        pts = Pw[bm]
        boards.append(dict(xy=pts[:,:2].mean(0), zmax=float(pts[:,2].max()),
                           xmin=float(pts[:,0].min()), xmax=float(pts[:,0].max()),
                           ymin=float(pts[:,1].min()), ymax=float(pts[:,1].max()), n=int(bm.sum())))
    boards.sort(key=lambda b: b['xy'][1])
    return boards

def get_targets_from_boards(boards):
    # 4 boards at indices 1,3,5,7 -> 5 targets at midpoints and extrapolated ends
    pts = np.array([b['xy'] for b in boards])
    # Fit line
    mean = pts.mean(0)
    diffs = np.diff(pts, axis=0)
    step = diffs.mean(0) # vector from board i to board i+1
    # targets are at boards[0]-0.5*step, midpoints, boards[-1]+0.5*step
    targs = [pts[0] - 0.5 * step]
    for i in range(len(pts)-1):
        targs.append(0.5 * (pts[i] + pts[i+1]))
    targs.append(pts[-1] + 0.5 * step)
    return np.array(targs), step

with h5py.File(H5, 'r') as f:
    for ep in sorted(f.keys()):
        g = f[ep]
        s = g['setup']
        K = np.asarray(s['front_camera_intrinsic'][()], dtype=float)
        ts = sorted([k for k in g.keys() if k.startswith('timestep_')], key=lambda x: int(x.split('_')[1]))
        vid_idx = [i for i, tk in enumerate(ts) if bool(g[tk]['info']['is_video_demo'][()])]
        exe_idx = [i for i, tk in enumerate(ts) if not bool(g[tk]['info']['is_video_demo'][()])]
        ext = np.asarray(g[ts[exe_idx[0]]]['obs']['front_camera_extrinsic'][()], dtype=float)
        
        bv = get_boards(np.asarray(g[ts[vid_idx[0]]]['obs']['front_depth'][()]).squeeze(), K, ext)
        be = get_boards(np.asarray(g[ts[exe_idx[0]]]['obs']['front_depth'][()]).squeeze(), K, ext)
        tv, sv = get_targets_from_boards(bv)
        te, se = get_targets_from_boards(be)
        
        print(f'================ {ep} ================')
        print(f'  VIDEO step={np.linalg.norm(sv):.4f}, board heights={[round(b["zmax"],4) for b in bv]}')
        print(f'  EXEC  step={np.linalg.norm(se):.4f}, board heights={[round(b["zmax"],4) for b in be]}')
        
        # Check target positions vs eef positions at target visits!
        for phase, idxs, targs, boards in [('VIDEO', vid_idx, tv, bv), ('EXEC', exe_idx, te, be)]:
            eefs = np.array([np.asarray(g[ts[i]]['obs']['eef_state'][()], dtype=float).reshape(-1) for i in idxs])
            # Wait: find frames where eef is within 0.035m of a target (after initial descent)
            # First descent ends when z reaches near min z
            zmin = np.percentile(eefs[:,2], 10)
            low = np.where(eefs[:,2] < zmin + 0.015)[0]
            start_k = low[0] if len(low) else 0
            visits = []
            for k in range(start_k, len(eefs)):
                dists = np.linalg.norm(targs - eefs[k, :2], axis=1)
                j = int(np.argmin(dists))
                if dists[j] < 0.03:
                    if not visits or visits[-1][0] != j:
                        visits.append((j, k, float(dists[j]), eefs[k, :3].copy(), float(eefs[k, 5])))
            # For each consecutive visit pair, compute signed cross product (CW vs CCW) and max lateral distance from board
            print(f'  {phase} zmin={zmin:.4f}, visits ({len(visits)}): {[v[0] for v in visits]}')
            for vi in range(len(visits)-1):
                j0, k0, d0, p0, y0 = visits[vi]
                j1, k1, d1, p1, y1 = visits[vi+1]
                seg = eefs[k0:k1+1]
                line_vec = targs[j1] - targs[j0]
                rel = seg[:, :2] - targs[j0]
                cross = line_vec[0]*rel[:,1] - line_vec[1]*rel[:,0]
                avg_c = float(cross.mean())
                side = 'CW(+)' if avg_c > 0 else 'CCW(-)'
                # Board between j0 and j1
                b_idx = min(j0, j1)
                b_xy = boards[b_idx]['xy']
                min_b_dist = float(np.linalg.norm(seg[:, :2] - b_xy, axis=1).min())
                max_lat = float(np.max(np.abs(cross)) / (np.linalg.norm(line_vec) + 1e-9))
                # Check yaw vs motion tangent during drawing (when z is low)
                low_seg = seg[seg[:,2] < zmin + 0.01]
                yaw_range = (float(low_seg[:,5].min()), float(low_seg[:,5].max())) if len(low_seg) else (0,0)
                # Compute heading vs yaw difference
                if len(low_seg) > 5:
                    dxy = np.diff(low_seg[:, :2], axis=0)
                    spd = np.linalg.norm(dxy, axis=1)
                    mv = spd > 0.001
                    if mv.any():
                        hdg = np.arctan2(dxy[mv, 1], dxy[mv, 0])
                        dyaw = np.angle(np.exp(1j * (low_seg[:-1, 5][mv] - hdg)))
                        dyaw_med = float(np.median(dyaw))
                        dyaw_std = float(np.std(dyaw))
                    else:
                        dyaw_med, dyaw_std = 0.0, 0.0
                else:
                    dyaw_med, dyaw_std = 0.0, 0.0
                z_max_seg = float(seg[:,2].max())
                n_high = int((seg[:,2] > zmin + 0.015).sum())
                print(f'    {j0}->{j1} [{k0:4d}..{k1:4d}] ({k1-k0:3d}f) {side} min_b={min_b_dist:.3f} max_lat={max_lat:.3f} zmax={z_max_seg:.3f} high_f={n_high:2d} yaw-hdg={dyaw_med:+.2f}+/-{dyaw_std:.2f}')
