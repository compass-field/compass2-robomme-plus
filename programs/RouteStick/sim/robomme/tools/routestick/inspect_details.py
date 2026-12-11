from pathlib import Path
import h5py
import numpy as np

H5 = Path('<PLUS_DEMOS_DIR>/h5/record_dataset_RouteStick.h5')

def backproject(depth_mm, K, ext):
    h, w = depth_mm.shape
    ys, xs = np.mgrid[0:h, 0:w]
    d = depth_mm.astype(float) / 1000.0
    fx, fy, cx, cy = K[0,0], K[1,1], K[0,2], K[1,2]
    xc = (xs - cx) * d / fx
    yc = (ys - cy) * d / fy
    zc = d
    Pc = np.stack([xc, yc, zc], axis=-1) # (H,W,3)
    R = ext[:3, :3]
    t = ext[:3, 3]
    Pw = (Pc - t) @ R
    return Pw

def detect_boards_and_targets(rgb, depth_mm, K, ext):
    Pw = backproject(depth_mm, K, ext)
    z = Pw[..., 2]
    # Table is around z=0. Boards are tall (z > 0.03 and z < 0.25, away from robot base x > -0.45)
    # Exclude robot base near top (x < -0.4)
    board_mask = (depth_mm > 0) & (z > 0.035) & (z < 0.25) & (Pw[..., 0] > -0.42) & (Pw[..., 0] < 0.35)
    # Connected components by simple flood/grid or scipy
    from scipy.ndimage import label
    lbl, n = label(board_mask)
    boards = []
    for i in range(1, n+1):
        m = (lbl == i)
        if m.sum() < 15:
            continue
        pts = Pw[m]
        # centroid xy and max z
        boards.append((pts[:,0].mean(), pts[:,1].mean(), pts[:,2].max(), int(m.sum())))
    boards.sort(key=lambda b: b[1]) # sort by y
    return boards

with h5py.File(H5, 'r') as f:
    for ep in sorted(f.keys()):
        g = f[ep]
        s = g['setup']
        K = np.asarray(s['front_camera_intrinsic'][()], dtype=float)
        ts = sorted([k for k in g.keys() if k.startswith('timestep_')], key=lambda x: int(x.split('_')[1]))
        vid_idx = [i for i, tk in enumerate(ts) if bool(g[tk]['info']['is_video_demo'][()])]
        exe_idx = [i for i, tk in enumerate(ts) if not bool(g[tk]['info']['is_video_demo'][()])]
        
        v0, e0 = vid_idx[0], exe_idx[0]
        ext = np.asarray(g[ts[e0]]['obs']['front_camera_extrinsic'][()], dtype=float)
        
        b_v = detect_boards_and_targets(np.asarray(g[ts[v0]]['obs']['front_rgb'][()]),
                                        np.asarray(g[ts[v0]]['obs']['front_depth'][()]).squeeze(), K, ext)
        b_e = detect_boards_and_targets(np.asarray(g[ts[e0]]['obs']['front_rgb'][()]),
                                        np.asarray(g[ts[e0]]['obs']['front_depth'][()]).squeeze(), K, ext)
        print(f'================ {ep} ================')
        print(f'  VIDEO boards ({len(b_v)}):')
        for b in b_v:
            print(f'    xy=({b[0]:+.4f}, {b[1]:+.4f}) max_z={b[2]:.4f} n={b[3]}')
        print(f'  EXEC  boards ({len(b_e)}):')
        for b in b_e:
            print(f'    xy=({b[0]:+.4f}, {b[1]:+.4f}) max_z={b[2]:.4f} n={b[3]}')
        if len(b_v) >= 2 and len(b_e) >= 2:
            pv = np.array([[b[0], b[1]] for b in b_v])
            pe = np.array([[b[0], b[1]] for b in b_e])
            ang_v = np.degrees(np.arctan2(pv[-1,0]-pv[0,0], pv[-1,1]-pv[0,1]))
            ang_e = np.degrees(np.arctan2(pe[-1,0]-pe[0,0], pe[-1,1]-pe[0,1]))
            sp_v = np.linalg.norm(np.diff(pv, axis=0), axis=1)
            sp_e = np.linalg.norm(np.diff(pe, axis=0), axis=1)
            print(f'  VIDEO line: center={pv.mean(0).round(4)} angle_deg={ang_v:.2f} spacings={sp_v.round(4)}')
            print(f'  EXEC  line: center={pe.mean(0).round(4)} angle_deg={ang_e:.2f} spacings={sp_e.round(4)}')
            
        # Inspect EXEC eef trajectory profile: when does z change, when does yaw change?
        eef_e = np.array([np.asarray(g[ts[i]]['obs']['eef_state'][()], dtype=float).reshape(-1) for i in exe_idx])
        eef_v = np.array([np.asarray(g[ts[i]]['obs']['eef_state'][()], dtype=float).reshape(-1) for i in vid_idx])
        # Sample every 15 frames of exec after reaching starting target
        print('  EXEC trajectory trace (every 20 frames):')
        for k in range(0, len(eef_e), 25):
            e = eef_e[k]
            sg = g[ts[exe_idx[k]]]['info']['simple_subgoal'][()]
            if isinstance(sg, bytes): sg = sg.decode()
            print(f'    e{k:4d}: xyz=({e[0]:+.3f},{e[1]:+.3f},{e[2]:+.3f}) rpy=({e[3]:+.2f},{e[4]:+.2f},{e[5]:+.2f}) | {sg[:45]}')
