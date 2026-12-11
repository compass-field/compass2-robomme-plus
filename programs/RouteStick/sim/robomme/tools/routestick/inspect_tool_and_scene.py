from pathlib import Path
import h5py
import numpy as np
from PIL import Image, ImageDraw

H5 = Path('<PLUS_DEMOS_DIR>/h5/record_dataset_RouteStick.h5')
OUT = Path('<WORK_DIR>/ana')

with h5py.File(H5, 'r') as f:
    for ep in sorted(f.keys()):
        g = f[ep]
        ts = sorted([k for k in g.keys() if k.startswith('timestep_')], key=lambda x: int(x.split('_')[1]))
        vid_idx = [i for i, tk in enumerate(ts) if bool(g[tk]['info']['is_video_demo'][()])]
        exe_idx = [i for i, tk in enumerate(ts) if not bool(g[tk]['info']['is_video_demo'][()])]
        
        v0, e0 = vid_idx[0], exe_idx[0]
        fr_v0 = np.asarray(g[ts[v0]]['obs']['front_rgb'][()])
        fr_e0 = np.asarray(g[ts[e0]]['obs']['front_rgb'][()])
        wr_v0 = np.asarray(g[ts[v0]]['obs']['wrist_rgb'][()])
        wr_e0 = np.asarray(g[ts[e0]]['obs']['wrist_rgb'][()])
        wd_v0 = np.asarray(g[ts[v0]]['obs']['wrist_depth'][()]).squeeze()
        wd_e0 = np.asarray(g[ts[e0]]['obs']['wrist_depth'][()]).squeeze()
        fd_v0 = np.asarray(g[ts[v0]]['obs']['front_depth'][()]).squeeze()
        fd_e0 = np.asarray(g[ts[e0]]['obs']['front_depth'][()]).squeeze()
        
        diff_front = np.abs(fr_v0.astype(int) - fr_e0.astype(int)).mean()
        diff_depth = np.abs(fd_v0.astype(float) - fd_e0.astype(float)).mean()
        diff_wrist = np.abs(wr_v0.astype(int) - wr_e0.astype(int)).mean()
        print(f'=== {ep} ===')
        print(f'  v0 vs e0 mean abs diff: front_rgb={diff_front:.2f}, front_depth={diff_depth:.2f}mm, wrist_rgb={diff_wrist:.2f}')
        print(f'  v0 wrist depth min/p5/p50/max: {np.percentile(wd_v0[wd_v0>0], [0, 5, 50, 100])}')
        print(f'  e0 wrist depth min/p5/p50/max: {np.percentile(wd_e0[wd_e0>0], [0, 5, 50, 100])}')
        
        # Save side-by-side comparison: [v0_front, e0_front, v0_wrist, e0_wrist]
        # and also a mid-exec frame [front, wrist]
        emid = exe_idx[min(150, len(exe_idx)-1)]
        emid2 = exe_idx[min(300, len(exe_idx)-1)]
        fr_m1 = np.asarray(g[ts[emid]]['obs']['front_rgb'][()])
        wr_m1 = np.asarray(g[ts[emid]]['obs']['wrist_rgb'][()])
        fr_m2 = np.asarray(g[ts[emid2]]['obs']['front_rgb'][()])
        wr_m2 = np.asarray(g[ts[emid2]]['obs']['wrist_rgb'][()])
        
        row1 = np.concatenate([fr_v0, fr_e0, wr_v0, wr_e0], axis=1)
        row2 = np.concatenate([fr_m1, wr_m1, fr_m2, wr_m2], axis=1)
        im = Image.fromarray(np.concatenate([row1, row2], axis=0))
        d = ImageDraw.Draw(im)
        for col, txt in enumerate(['v0_front', 'e0_front', 'v0_wrist', 'e0_wrist']):
            d.text((col*256+4, 4), txt, fill=(255,255,0))
        for col, txt in enumerate([f'e{emid-e0}_front', f'e{emid-e0}_wrist', f'e{emid2-e0}_front', f'e{emid2-e0}_wrist']):
            d.text((col*256+4, 260), txt, fill=(255,255,0))
        im.save(OUT / f'{ep}_tool_compare.png')

        # Also check wrist_camera_extrinsic and wrist_camera_intrinsic
        wK = np.asarray(g['setup']['wrist_camera_intrinsic'][()], dtype=float)
        wE_v0 = np.asarray(g[ts[v0]]['obs']['wrist_camera_extrinsic'][()], dtype=float)
        wE_e0 = np.asarray(g[ts[e0]]['obs']['wrist_camera_extrinsic'][()], dtype=float)
        eef_e0 = np.asarray(g[ts[e0]]['obs']['eef_state'][()], dtype=float).reshape(-1)
        q_e0 = np.asarray(g[ts[e0]]['obs']['joint_state'][()], dtype=float).reshape(-1)
        print(f'  e0 eef={np.round(eef_e0, 4)} q={np.round(q_e0, 4)}')
        print(f'  wK:\n{wK}')
        print(f'  wE_e0:\n{np.round(wE_e0, 4)}')
        # Check close pixels in wrist_depth at v0 and e0 (< 250 mm -> likely the stick!)
        for label, wd, wE in [('v0', wd_v0, wE_v0), ('e0', wd_e0, wE_e0)]:
            close = (wd > 10) & (wd < 320)
            if close.any():
                ys, xs = np.where(close)
                ds = wd[close].astype(float) / 1000.0
                # Backproject to camera frame then world frame
                fx, fy, cx, cy = wK[0,0], wK[1,1], wK[0,2], wK[1,2]
                xc = (xs - cx) * ds / fx
                yc = (ys - cy) * ds / fy
                zc = ds
                Pc = np.stack([xc, yc, zc], axis=1)
                R = wE[:3, :3]
                t = wE[:3, 3]
                # world -> cam: Pc = R Pw + t  =>  Pw = R^T (Pc - t)
                Pw = (Pc - t) @ R
                print(f'  {label} wrist close pts (<320mm): n={len(Pw)}, world x=[{Pw[:,0].min():.3f},{Pw[:,0].max():.3f}] y=[{Pw[:,1].min():.3f},{Pw[:,1].max():.3f}] z=[{Pw[:,2].min():.3f},{Pw[:,2].max():.3f}]')
                # Find lowest z point (tip of tool!)
                imin = np.argmin(Pw[:, 2])
                tip_p = Pw[imin]
                rel = tip_p - eef_e0[:3]
                print(f'    lowest point (tip?): world={np.round(tip_p, 4)}, rel_to_eef={np.round(rel, 4)}, uv=({xs[imin]},{ys[imin]}), d={ds[imin]*1000:.0f}mm')
            else:
                print(f'  {label} wrist close pts: NONE')
