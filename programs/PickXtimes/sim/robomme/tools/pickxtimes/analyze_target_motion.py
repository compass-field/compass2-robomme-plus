#!/usr/bin/env python3
"""Measure target pad, cube, and EEF trajectories + kinematics across PickXtimes Plus demos."""
import json
import sys
from pathlib import Path
import h5py
import numpy as np

CODE = Path("<DEV_ROOT>/px/code/sim/robomme")
sys.path.insert(0, str(CODE))
from tasks import plus_geo as pg

H5_PATH = Path("<DEV_ROOT>/px/demos/h5/record_dataset_PickXtimes.h5")


def decode_str(v):
    if isinstance(v, bytes):
        return v.decode("utf-8", "replace")
    if isinstance(v, np.ndarray) and v.size > 0:
        x = v.ravel()[0]
        return x.decode("utf-8", "replace") if isinstance(x, bytes) else str(x)
    return str(v)


def detect_target_pad_rgb_depth(rgb, depth, K, ext):
    r = rgb[:, :, 0].astype(float)
    g = rgb[:, :, 1].astype(float)
    b = rgb[:, :, 2].astype(float)
    purple = (r > 120) & (b > 140) & ((r - g) > 35) & ((b - g) > 45)
    ys, xs = np.where(purple)
    if len(xs) < 10:
        return None, 0
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    R = ext[:, :3]
    t = ext[:, 3]
    ds = depth[ys, xs].astype(float) / 1000.0
    ok = (ds > 0.1) & (ds < 2.0)
    if ok.sum() < 5:
        return None, len(xs)
    xs_ok, ys_ok, ds_ok = xs[ok], ys[ok], ds[ok]
    pc = np.stack([(xs_ok - cx) * ds_ok / fx, (ys_ok - cy) * ds_ok / fy, ds_ok], axis=1)
    pw = (pc - t[None, :]) @ R
    return np.median(pw, axis=0), int(ok.sum())


with h5py.File(H5_PATH, "r") as f:
    for epk in sorted(f.keys()):
        g = f[epk]
        meta = json.loads(decode_str(g["setup/episode_metadata"][()]))
        K = np.array(g["setup/front_camera_intrinsic"][()], dtype=float)
        ts = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda x: int(x.split("_")[1]))
        T = len(ts)
        diff = meta.get("difficulty")
        print(f"\n==================== {epk} ({diff}, T={T}) ====================")

        steps = list(range(0, T, 2))
        t_pos = []
        eef_pos = []
        fingers = []
        subgoals = []
        for s in steps:
            tg = g[ts[s]]
            rgb = np.array(tg["obs/front_rgb"][()], dtype=np.uint8)
            depth = np.array(tg["obs/front_depth"][()], dtype=np.int16)
            if depth.ndim == 3:
                depth = depth[:, :, 0]
            ext = np.array(tg["obs/front_camera_extrinsic"][()], dtype=float)
            pos, cnt = detect_target_pad_rgb_depth(rgb, depth, K, ext)
            t_pos.append(pos)
            eef_pos.append(np.array(tg["obs/eef_state"][()], dtype=float).ravel()[:3])
            fingers.append(float(np.mean(tg["obs/gripper_state"][()])))
            subgoals.append(decode_str(tg["info/simple_subgoal"][()]))

        # Compute smoothed velocities over 10-step (0.5s) windows to filter cube-partial-occlusion jitter
        print("  Target XY every 20 steps (1s) with speed:")
        prev_p = None
        prev_s = None
        move_speeds = []
        for i in range(0, len(steps), 10):  # every 20 steps = 1.0s
            s = steps[i]
            p = t_pos[i]
            if p is not None and prev_p is not None:
                v = np.linalg.norm(p[:2] - prev_p[:2]) / ((s - prev_s) / 20.0)
                if v > 0.02:
                    move_speeds.append(v)
                flag = "MOV" if v > 0.02 else "   "
                print(f"    t={s:4d}: target={np.round(p[:2],3)} v={v:.3f}m/s {flag} | eef={np.round(eef_pos[i],3)} f={fingers[i]:.3f} | {subgoals[i][:32]}")
            elif p is not None:
                print(f"    t={s:4d}: target={np.round(p[:2],3)} v=  ---     | eef={np.round(eef_pos[i],3)} f={fingers[i]:.3f} | {subgoals[i][:32]}")
            else:
                print(f"    t={s:4d}: target=OCCLUDED          | eef={np.round(eef_pos[i],3)} f={fingers[i]:.3f} | {subgoals[i][:32]}")
            if p is not None:
                prev_p, prev_s = p, s

        if move_speeds:
            ms = np.array(move_speeds)
            print(f"  1s-window moving speeds (>0.02 m/s): count={len(ms)}, med={np.median(ms):.3f}, max={ms.max():.3f} m/s")
        else:
            print("  1s-window moving speeds: NONE (stationary!)")

        # Step-by-step around 1st grasp and 1st place
        act_g = [float(np.array(g[tk]["action/joint_action"][()]).ravel()[-1]) for tk in ts]
        t_c = next(i for i, a in enumerate(act_g) if a < 0)
        t_o = next(i for i in range(t_c, T) if act_g[i] > 0)
        print(f"  First grasp window around t_close={t_c}:")
        for t in range(max(0, t_c - 3), min(T, t_c + 36), 3):
            tg = g[ts[t]]
            e = np.array(tg["obs/eef_state"][()]).ravel()[:3]
            fg = float(np.mean(tg["obs/gripper_state"][()]))
            sg = decode_str(tg["info/simple_subgoal"][()])
            print(f"    t={t:4d}: eef={np.round(e,3)} f={fg:.4f} act_g={act_g[t]:+.1f} sg={sg}")
        print(f"  First release/retreat window around t_open={t_o}:")
        for t in range(max(0, t_o - 3), min(T, t_o + 36), 3):
            tg = g[ts[t]]
            e = np.array(tg["obs/eef_state"][()]).ravel()[:3]
            fg = float(np.mean(tg["obs/gripper_state"][()]))
            sg = decode_str(tg["info/simple_subgoal"][()])
            print(f"    t={t:4d}: eef={np.round(e,3)} f={fg:.4f} act_g={act_g[t]:+.1f} sg={sg}")
