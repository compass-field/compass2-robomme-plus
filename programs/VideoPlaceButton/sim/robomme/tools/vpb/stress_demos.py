#!/usr/bin/env python3
"""Offline appearance, depth-noise, and temporal-subsampling stress test on the 3 Plus demos."""
import sys, time
from pathlib import Path
import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tasks import vpb_video as vv

H5 = Path('<PLUS_DEMOS_DIR>/h5/record_dataset_VideoPlaceButton.h5')
RNG = np.random.default_rng(42)


def transform_rgb_batch(rgbs, mode):
    if mode == 'clean':
        return rgbs
    a = rgbs.astype(np.float32)
    if mode == 'dim':
        a *= 0.35
    elif mode == 'bright':
        a *= 1.65
    elif mode == 'tint_warm':
        a *= np.array([1.25, 0.98, 0.65], dtype=np.float32)
    elif mode == 'tint_blue':
        a *= np.array([0.68, 0.96, 1.28], dtype=np.float32)
    elif mode == 'spot':
        H, W = a.shape[1], a.shape[2]
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        gain = 0.35 + 1.35 * np.exp(-((xx - W * 0.3) ** 2 + (yy - H * 0.4) ** 2) / (2 * 55.0 ** 2))
        a *= gain[None, ..., None]
    elif mode == 'grey_all':
        g = a.mean(axis=-1, keepdims=True)
        a = np.repeat(g, 3, axis=-1)
    return np.clip(a, 0, 255).astype(np.uint8)


def main():
    modes = [
        ('clean_512', 'clean', 512, 0.0),
        ('dim', 'dim', 512, 0.0),
        ('bright', 'bright', 512, 0.0),
        ('tint_warm', 'tint_warm', 512, 0.0),
        ('tint_blue', 'tint_blue', 512, 0.0),
        ('spot', 'spot', 512, 0.0),
        ('grey_all', 'grey_all', 512, 0.0),
        ('depth_noise_2mm', 'clean', 512, 2.0),
        ('subsample_256', 'clean', 256, 0.0),
        ('subsample_180', 'clean', 180, 0.0),
    ]
    pre = {}
    with h5py.File(H5, 'r') as f:
        eps = sorted(f.keys())
        for epk in eps:
            g = f[epk]
            n = len([k for k in g.keys() if k.startswith('timestep_')])
            nv = sum(1 for t in range(n) if bool(g[f'timestep_{t}/info/is_video_demo'][()]))
            goal_raw = g['setup/task_goal'][()][0]
            goal = goal_raw.decode() if isinstance(goal_raw, bytes) else str(goal_raw)
            expert_xy = np.asarray(g[f'timestep_{n-1}/obs/eef_state'][()][:2], dtype=float)
            ext = np.asarray(g[f'timestep_{nv}/obs/front_camera_extrinsic'][()], dtype=float)
            K = np.asarray(g['setup/front_camera_intrinsic'][()], dtype=float)
            vid_idx = np.linspace(0, nv - 1, min(nv, 512)).round().astype(int).tolist()
            all_idx = vid_idx + [nv]
            base = {
                'rgb': np.stack([g[f'timestep_{t}/obs/front_rgb'][()] for t in all_idx]),
                'depth': np.stack([g[f'timestep_{t}/obs/front_depth'][()].squeeze() for t in all_idx]),
                'eef': np.stack([g[f'timestep_{t}/obs/eef_state'][()] for t in all_idx]),
                'gripper': np.stack([g[f'timestep_{t}/obs/gripper_state'][()] for t in all_idx]),
                'joints': np.stack([g[f'timestep_{t}/obs/joint_state'][()] for t in all_idx]),
                'src_index': np.array(all_idx),
            }
            pre[epk] = (base, goal, expert_xy, ext, K)

    print(f'{"mode":18s} | {"match":5s} | {"exc":3s} | {"cube_ok":7s} | {"targ_ok":7s} | {"wall_s":6s} | details')
    print('-' * 95)
    for name, rgb_mode, mf, d_sigma in modes:
        t0 = time.time()
        ok_cnt, exc_cnt, cok, tok = 0, 0, 0, 0
        errs = []
        for epk in sorted(pre.keys()):
            base, goal, expert_xy, ext, K = pre[epk]
            try:
                nv_b = len(base['rgb']) - 1
                if mf < nv_b:
                    sel = np.linspace(0, nv_b - 1, mf).round().astype(int).tolist() + [nv_b]
                    npz = {k: v[sel] for k, v in base.items()}
                else:
                    npz = dict(base)
                rgbs = transform_rgb_batch(npz['rgb'], rgb_mode)
                deps = npz['depth']
                if d_sigma > 0:
                    deps = np.clip(deps.astype(np.float32) + RNG.normal(0.0, d_sigma, deps.shape), 0, 30000).astype(np.int16)
                npz = dict(npz, rgb=rgbs, depth=deps)
                reset_pkt = {
                    'rgb': rgbs[-1], 'depth': deps[-1], 'extrinsic': ext, 'intrinsics': K,
                    'eef': npz['eef'][-1], 'joints': npz['joints'][-1], 'finger': float(npz['gripper'][-1, 0]),
                }
                ana = vv.analyze_vpb_video(npz, reset_pkt, goal)
                err = float(np.linalg.norm(ana.target_xy - expert_xy)) if ana.target_xy is not None else 9.99
                if err < 0.03:
                    ok_cnt += 1
                if ana.evidence_cube.ok:
                    cok += 1
                if ana.evidence_target.ok:
                    tok += 1
                errs.append(f'{epk[-1]}:{err:.3f}')
            except Exception as e:
                exc_cnt += 1
                errs.append(f'{epk[-1]}:EXC({e!r})')
        print(f'{name:18s} | {ok_cnt}/3   | {exc_cnt:3d} | {cok}/3     | {tok}/3     | {time.time()-t0:5.1f}s | {" ".join(errs)}')


if __name__ == '__main__':
    main()
