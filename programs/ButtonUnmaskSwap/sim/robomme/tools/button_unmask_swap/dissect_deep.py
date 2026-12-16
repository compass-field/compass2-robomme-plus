#!/usr/bin/env python3
"""Deep frame-by-frame quantitative dissection of all 3 Plus ButtonUnmaskSwap demos."""
import sys, json
from pathlib import Path
import h5py
import numpy as np

sys.path.insert(0, "<DEV_ROOT>/bus/code/sim/robomme")
from tasks import plus_geo as pg

H5_PATH = Path("<DEV_ROOT>/bus/demos/h5/record_dataset_ButtonUnmaskSwap.h5")
OUT_DIR = Path("<DEV_ROOT>/bus/work/ana/demo_dissect")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def analyze_episode(g, epk):
    s = g["setup"]
    diff = s["difficulty"][()].decode() if isinstance(s["difficulty"][()], bytes) else str(s["difficulty"][()])
    seed = int(s["seed"][()])
    ts = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda x: int(x.split("_")[1]))
    T = len(ts)
    print("=" * 90)
    print(f"{epk} ({diff}, seed={seed}, T={T})")

    # 1. Detailed object inventory at t=0..25 using front, wrist, and merged detect_views
    for t in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20]:
        step = g[ts[t]]
        ff = pg.frame_from_h5(step, "front", step=t)
        wf = pg.frame_from_h5(step, "wrist", step=t)
        sf = pg.detect(ff)
        sw = pg.detect(wf)
        sb = pg.detect_views([ff, wf])
        # Also inspect dropped (tall occluder!)
        tall_f = [(np.round(o.xy, 3).tolist(), round(o.top, 3), round(o.area*1e4, 1), o.kind) for o in sf.dropped if o.kind == "tall"]
        tops_w = [round(o.top, 3) for o in sw.objects]
        print(f"  t={t:2d}: front={len(sf.objects):2d} wrist={len(sw.objects):2d} merged={len(sb.objects):2d} | "
              f"wrist tops=[{min(tops_w) if tops_w else 0:.3f}..{max(tops_w) if tops_w else 0:.3f}] | tall_f={tall_f}")

    # Print full object table at t=0 (wrist & merged) and t=15 (merged)
    for t_label, t in [("t=0 (unmasked)", 0), ("t=15 (covered)", 15)]:
        step = g[ts[t]]
        ff = pg.frame_from_h5(step, "front", step=t)
        wf = pg.frame_from_h5(step, "wrist", step=t)
        sb = pg.detect_views([ff, wf])
        sw = pg.detect(wf)
        sf = pg.detect(ff)
        print(f"  --- Objects at {t_label}: merged={len(sb.objects)}, wrist={len(sw.objects)}, front={len(sf.objects)} ---")
        for ob in sb.objects:
            print(f"    id={ob.id:2d} xy=({ob.xy[0]:+.3f},{ob.xy[1]:+.3f}) top={ob.top:.3f}m "
                  f"area={ob.area*1e4:5.1f}cm2 LxW={ob.length*100:.1f}x{ob.width*100:.1f}cm "
                  f"kind={ob.kind:6s} col={ob.colour['name']:7s} rgb={np.round(ob.colour['rgb'],0).astype(int).tolist()}")
        if sf.dropped:
            print(f"    front dropped: {[(round(o.xy[0],3), round(o.xy[1],3), round(o.top,3), round(o.area*1e4,1), o.kind) for o in sf.dropped]}")

    # 2. Detailed EEF & gripper profile around button presses (t=0..200) and pickups/putdowns
    eefs = np.array([g[tk]["obs"]["eef_state"][()].astype(float) for tk in ts])
    grips = np.array([float(np.mean(g[tk]["obs"]["gripper_state"][()])) for tk in ts])
    cmds = np.array([g[tk]["action"]["joint_action"][()][-1] for tk in ts])
    sgs = []
    for tk in ts:
        v = g[tk]["info"]["simple_subgoal"][()]
        sgs.append(v.decode() if isinstance(v, bytes) else str(v))

    # Print transitions and exact kinematics around each subgoal boundary
    print("  --- Detailed phase kinematics ---")
    prev = None
    spans = []
    for t, sg in enumerate(sgs):
        if sg != prev:
            spans.append([t, t, sg])
            prev = sg
        else:
            spans[-1][1] = t
    for t0, t1, sg in spans:
        seg_p = eefs[t0:t1+1, :3]
        seg_rpy = eefs[t0:t1+1, 3:6]
        seg_f = grips[t0:t1+1]
        seg_c = cmds[t0:t1+1]
        idx_zmin = int(np.argmin(seg_p[:, 2])) + t0
        idx_zmax = int(np.argmax(seg_p[:, 2])) + t0
        # speed
        dp = np.linalg.norm(np.diff(seg_p, axis=0), axis=1) if len(seg_p) > 1 else np.array([0.0])
        # Find gripper close/open transitions
        close_ts = [t for t in range(t0+1, t1+1) if cmds[t] < 0 and cmds[t-1] >= 0]
        open_ts = [t for t in range(t0+1, t1+1) if cmds[t] > 0 and cmds[t-1] <= 0]
        print(f"    [{t0:4d}..{t1:4d}] {sg}")
        print(f"      zmin={eefs[idx_zmin,2]:.3f}@t={idx_zmin} xy={np.round(eefs[idx_zmin,:2],3).tolist()} | "
              f"zmax={eefs[idx_zmax,2]:.3f}@t={idx_zmax} | p_end={np.round(eefs[t1,:3],3).tolist()} | "
              f"dp_max={dp.max():.4f}m/st med={np.median(dp):.4f} | close={close_ts} open={open_ts}")

    # 3. Track containers & tall occluder across the whole episode (every 2 steps) to measure motion speed & schedule!
    print("  --- Motion & occluder timeline (sampled every 2 steps, front camera) ---")
    prev_objs = None
    prev_tall = None
    motion_buckets = []
    tall_traj = []
    # Find non-button objects (containers have top ~ 0.05-0.06m vs buttons top ~ 0.025-0.035m? Let us verify!)
    for t in range(10, T, 2):
        step = g[ts[t]]
        ff = pg.frame_from_h5(step, "front", step=t)
        sf = pg.detect(ff)
        # tall occluder
        talls = [o for o in sf.dropped if o.kind == "tall"]
        if talls:
            tb = max(talls, key=lambda o: o.area)
            tall_traj.append((t, float(tb.xy[0]), float(tb.xy[1]), float(tb.top), float(tb.width), float(tb.length)))
        # containers: top > 0.04 and area > 10 cm^2
        conts = [o.xy for o in sf.objects if o.top > 0.04 and o.area > 0.001]
        if prev_objs is not None and conts and prev_objs:
            # nearest-neighbor displacement per object
            A = np.array(prev_objs)
            B = np.array(conts)
            dmat = np.linalg.norm(A[:, None, :] - B[None, :, :], axis=-1)
            nn = np.min(dmat, axis=1)
            # ignore large jumps from appearing/disappearing behind occluder (>0.08m in 2 steps)
            valid = nn[nn < 0.08]
            max_v = float(np.max(valid)) / 0.1 if len(valid) else 0.0 # m/s (2 steps = 0.1s)
            n_moving = int(np.sum(valid > 0.003)) # > 3cm/s
            motion_buckets.append((t, len(conts), n_moving, round(max_v, 3)))
        prev_objs = conts

    # Summarize motion in 25-step windows
    for w0 in range(10, T, 25):
        w1 = min(T, w0 + 25)
        sub = [m for m in motion_buckets if w0 <= m[0] < w1]
        if not sub:
            continue
        max_mv = max(m[2] for m in sub)
        max_spd = max(m[3] for m in sub)
        avg_n = np.mean([m[1] for m in sub])
        tsub = [x for x in tall_traj if w0 <= x[0] < w1]
        t_str = f"tall_y=[{min(x[2] for x in tsub):+.2f},{max(x[2] for x in tsub):+.2f}] x={np.mean([x[1] for x in tsub]):+.2f}" if tsub else "no_tall"
        print(f"    t=[{w0:4d}..{w1:4d}): avg_cont={avg_n:4.1f} max_moving={max_mv:2d} max_speed={max_spd:.3f}m/s | {t_str}")

    if tall_traj:
        arr = np.array(tall_traj)
        dt = np.diff(arr[:, 0]) * 0.05
        dy = np.diff(arr[:, 2])
        vy = np.abs(dy / np.maximum(dt, 1e-3))
        print(f"  Tall occluder summary: x=[{arr[:,1].min():+.3f},{arr[:,1].max():+.3f}] "
              f"y=[{arr[:,2].min():+.3f},{arr[:,2].max():+.3f}] top={np.median(arr[:,3]):.3f}m "
              f"W={np.median(arr[:,4]):.3f}m L={np.median(arr[:,5]):.3f}m max_vy={np.percentile(vy,95):.3f}m/s")


def main():
    with h5py.File(H5_PATH, "r") as f:
        for epk in sorted(f.keys()):
            analyze_episode(f[epk], epk)


if __name__ == "__main__":
    main()
