from pathlib import Path
import h5py
import numpy as np
from PIL import Image, ImageDraw

H5 = Path('<PLUS_DEMOS_DIR>/h5/record_dataset_RouteStick.h5')
OUT = Path('<WORK_DIR>/ana')

with h5py.File(H5, 'r') as f:
    for ep in ['episode_0', 'episode_1', 'episode_2']:
        g = f[ep]
        s = g['setup']
        wK = np.asarray(s['wrist_camera_intrinsic'][()], dtype=float)
        ts = sorted([k for k in g.keys() if k.startswith('timestep_')], key=lambda x: int(x.split('_')[1]))
        vid_idx = [i for i, tk in enumerate(ts) if bool(g[tk]['info']['is_video_demo'][()])]
        exe_idx = [i for i, tk in enumerate(ts) if not bool(g[tk]['info']['is_video_demo'][()])]
        
        # Measure stick geometry from wrist depth at e0
        e0 = exe_idx[0]
        wd = np.asarray(g[ts[e0]]['obs']['wrist_depth'][()]).squeeze()
        wE = np.asarray(g[ts[e0]]['obs']['wrist_camera_extrinsic'][()], dtype=float)
        eef0 = np.asarray(g[ts[e0]]['obs']['eef_state'][()], dtype=float).reshape(-1)
        
        # Backproject all points with depth < 350mm
        ys, xs = np.where((wd > 10) & (wd < 350))
        d = wd[ys, xs].astype(float) / 1000.0
        fx, fy, cx, cy = wK[0,0], wK[1,1], wK[0,2], wK[1,2]
        Pc = np.stack([(xs - cx)*d/fx, (ys - cy)*d/fy, d], axis=1)
        Pw = (Pc - wE[:3, 3]) @ wE[:3, :3]
        # Notice robot hand/link might be at bottom of image; stick extends along -z from hand
        # Let's inspect z histogram of Pw!
        z_rel = Pw[:, 2] - eef0[2]
        print(f'=== {ep} stick profile at e0 (eef z={eef0[2]:.4f}) ===')
        print(f'  Pw x=[{Pw[:,0].min():.4f},{Pw[:,0].max():.4f}] y=[{Pw[:,1].min():.4f},{Pw[:,1].max():.4f}] z=[{Pw[:,2].min():.4f},{Pw[:,2].max():.4f}]')
        # Separate stick (close to x=-0.06, y=0) vs camera mount
        # Sort by z ascending (lowest 50 pixels = tip!)
        order = np.argsort(Pw[:, 2])
        tip50 = Pw[order[:50]]
        print(f'  lowest 50 pts: x_med={np.median(tip50[:,0]):.4f}, y_med={np.median(tip50[:,1]):.4f}, z_min={tip50[:,2].min():.4f}, z_p10={np.percentile(tip50[:,2],10):.4f}, rel_z_min={tip50[:,2].min()-eef0[2]:+.4f}')
        
        # Check FK of panda_hand_tcp vs actual link positions using PlusKinematics?
        # Also inspect the lift+spin in ep1 (around e183..260) and ep2 (around e171..260)
        if ep in ['episode_1', 'episode_2']:
            eef_e = np.array([np.asarray(g[ts[i]]['obs']['eef_state'][()], dtype=float).reshape(-1) for i in exe_idx])
            # Find first lift after drawing started
            zmin = np.percentile(eef_e[:,2], 10)
            low_start = np.where(eef_e[:,2] < zmin + 0.01)[0][0]
            lift = np.where((np.arange(len(eef_e)) > low_start) & (eef_e[:,2] > zmin + 0.015))[0]
            if len(lift):
                k0 = max(low_start, lift[0] - 10)
                k1 = min(len(eef_e)-1, lift[0] + 75)
                print(f'  First lift window e{k0}..e{k1} (zmin={zmin:.4f}):')
                for k in range(k0, k1+1, 5):
                    e = eef_e[k]
                    print(f'    e{k:3d}: xy=({e[0]:+.4f},{e[1]:+.4f}) z={e[2]:.4f} yaw={e[5]:+.3f}')
                # Save wrist & front frames during lift
                picks = list(range(k0, k1+1, 8))[:12]
                imgs = []
                for k in picks:
                    fr = np.asarray(g[ts[exe_idx[k]]]['obs']['front_rgb'][()])
                    wr = np.asarray(g[ts[exe_idx[k]]]['obs']['wrist_rgb'][()])
                    comb = np.concatenate([fr, wr], axis=1)
                    im = Image.fromarray(comb)
                    ImageDraw.Draw(im).text((4,4), f'e{k} z={eef_e[k,2]:.3f} yaw={eef_e[k,5]:+.2f}', fill=(255,255,0))
                    imgs.append(np.asarray(im))
                # tile 2 cols x 6 rows
                rows = (len(imgs)+1)//2
                h, w = imgs[0].shape[:2]
                canvas = Image.new('RGB', (2*w, rows*h), 'black')
                for idx_i, im_a in enumerate(imgs):
                    canvas.paste(Image.fromarray(im_a), ((idx_i%2)*w, (idx_i//2)*h))
                canvas.save(OUT / f'{ep}_lift_spin.png')
