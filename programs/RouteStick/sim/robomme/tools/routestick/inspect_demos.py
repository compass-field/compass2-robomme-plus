import json
from pathlib import Path
import h5py
import numpy as np
from PIL import Image, ImageDraw

H5 = Path('<PLUS_DEMOS_DIR>/h5/record_dataset_RouteStick.h5')
OUT = Path('<WORK_DIR>/ana')
OUT.mkdir(parents=True, exist_ok=True)

def _s(v):
    if isinstance(v, bytes):
        return v.decode('utf-8', errors='replace')
    if isinstance(v, np.ndarray) and v.ndim == 0:
        return _s(v.item())
    return str(v)

def make_sheet(imgs, labels, path, cols=6):
    if not imgs:
        return
    h, w = imgs[0].shape[:2]
    rows = (len(imgs) + cols - 1) // cols
    canvas = Image.new('RGB', (cols * w, rows * h), 'black')
    for i, (im_arr, lbl) in enumerate(zip(imgs, labels)):
        im = Image.fromarray(im_arr)
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, w, 16], fill=(0, 0, 0))
        d.text((3, 2), lbl[:38], fill=(255, 255, 0))
        canvas.paste(im, ((i % cols) * w, (i // cols) * h))
    canvas.save(path)

with h5py.File(H5, 'r') as f:
    for ep in sorted(f.keys()):
        g = f[ep]
        s = g['setup']
        goal = _s(s['task_goal'][()])
        diff = _s(s['difficulty'][()])
        seed = int(s['seed'][()])
        K_front = np.asarray(s['front_camera_intrinsic'][()], dtype=float)
        ts = sorted([k for k in g.keys() if k.startswith('timestep_')], key=lambda x: int(x.split('_')[1]))
        vid_idx, exe_idx = [], []
        eefs, joints, subgoals, boundaries = [], [], [], []
        for i, tk in enumerate(ts):
            t = g[tk]
            is_v = bool(t['info']['is_video_demo'][()])
            if is_v:
                vid_idx.append(i)
            else:
                exe_idx.append(i)
            eefs.append(np.asarray(t['obs']['eef_state'][()], dtype=float).reshape(-1))
            joints.append(np.asarray(t['obs']['joint_state'][()], dtype=float).reshape(-1))
            sg = _s(t['info']['simple_subgoal'][()])
            bd = bool(t['info']['is_subgoal_boundary'][()])
            subgoals.append(sg)
            boundaries.append(bd)
        eefs = np.asarray(eefs)
        joints = np.asarray(joints)
        print(f'=== {ep} (diff={diff}, seed={seed}) ===')
        print(f'  goal: {goal}')
        print(f'  total={len(ts)}, video_demo={len(vid_idx)} [{vid_idx[0]}..{vid_idx[-1]}], exec={len(exe_idx)} [{exe_idx[0]}..{exe_idx[-1]}]')
        print(f'  front K:\n{K_front}')
        # Print subgoal segments
        for phase, idxs in [('VIDEO', vid_idx), ('EXEC', exe_idx)]:
            segs = []
            cur = None
            for i in idxs:
                sg = subgoals[i]
                if cur is None or sg != cur[0] or boundaries[i]:
                    if cur is not None:
                        cur[2] = i - 1
                        segs.append(cur)
                    cur = [sg, i, i]
                else:
                    cur[2] = i
            if cur is not None:
                segs.append(cur)
            print(f'  {phase} subgoals ({len(segs)}):')
            for sg, a, b in segs:
                pa, pb = eefs[a, :3], eefs[b, :3]
                zs = eefs[a:b+1, 2]
                dp = np.linalg.norm(np.diff(eefs[a:b+1, :3], axis=0), axis=1) if b > a else np.array([0.0])
                print(f'    [{a:4d}..{b:4d}] ({b-a+1:3d}f) z=[{zs.min():.3f},{zs.max():.3f}] med_dp={np.median(dp):.4f} max_dp={dp.max():.4f} p_start=({pa[0]:.3f},{pa[1]:.3f},{pa[2]:.3f}) p_end=({pb[0]:.3f},{pb[1]:.3f},{pb[2]:.3f}) | {sg}')
        # Check video vs exec stats
        v_eef = eefs[vid_idx]
        e_eef = eefs[exe_idx]
        print(f'  VIDEO eef start={np.round(v_eef[0], 3)} end={np.round(v_eef[-1], 3)} z_med={np.median(v_eef[:,2]):.4f} z_range=[{v_eef[:,2].min():.4f},{v_eef[:,2].max():.4f}]')
        print(f'  EXEC  eef start={np.round(e_eef[0], 3)} end={np.round(e_eef[-1], 3)} z_med={np.median(e_eef[:,2]):.4f} z_range=[{e_eef[:,2].min():.4f},{e_eef[:,2].max():.4f}]')
        print(f'  VIDEO rpy med={np.round(np.median(v_eef[:,3:6], axis=0), 3)} std={np.round(np.std(v_eef[:,3:6], axis=0), 3)}')
        print(f'  EXEC  rpy med={np.round(np.median(e_eef[:,3:6], axis=0), 3)} std={np.round(np.std(e_eef[:,3:6], axis=0), 3)}')
        # Check camera extrinsics diff between video[0] and exec[0]
        ext_v = np.asarray(g[ts[vid_idx[0]]]['obs']['front_camera_extrinsic'][()], dtype=float)
        ext_e = np.asarray(g[ts[exe_idx[0]]]['obs']['front_camera_extrinsic'][()], dtype=float)
        print(f'  front extrinsic diff max={np.max(np.abs(ext_v - ext_e)):.6f}')
        print(f'  front extrinsic exec[0]:\n{np.round(ext_e, 4)}')
        # Save contact sheets (18 frames for video, 18 frames for exec)
        v_pick = np.unique(np.linspace(vid_idx[0], vid_idx[-1], 18).round().astype(int))
        e_pick = np.unique(np.linspace(exe_idx[0], exe_idx[-1], 18).round().astype(int))
        make_sheet([np.asarray(g[ts[i]]['obs']['front_rgb'][()]) for i in v_pick],
                   [f'v{i} z={eefs[i,2]:.2f}' for i in v_pick], OUT / f'{ep}_video_sheet.png')
        make_sheet([np.asarray(g[ts[i]]['obs']['front_rgb'][()]) for i in e_pick],
                   [f'e{i-exe_idx[0]} z={eefs[i,2]:.2f}' for i in e_pick], OUT / f'{ep}_exec_sheet.png')
        # Also save first frame of video and first frame of exec
        Image.fromarray(np.asarray(g[ts[vid_idx[0]]]['obs']['front_rgb'][()])).save(OUT / f'{ep}_video0.png')
        Image.fromarray(np.asarray(g[ts[exe_idx[0]]]['obs']['front_rgb'][()])).save(OUT / f'{ep}_exec0.png')
        Image.fromarray(np.asarray(g[ts[vid_idx[-1]]]['obs']['front_rgb'][()])).save(OUT / f'{ep}_video_last.png')
        Image.fromarray(np.asarray(g[ts[exe_idx[-1]]]['obs']['front_rgb'][()])).save(OUT / f'{ep}_exec_last.png')
