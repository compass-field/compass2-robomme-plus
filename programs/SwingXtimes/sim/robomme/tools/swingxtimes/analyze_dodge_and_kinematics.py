#!/usr/bin/env python3
"""1-step resolution analysis of target dodges, visit highlights, disco lighting, and kinematics."""
from __future__ import annotations
import sys
from pathlib import Path
import h5py
import numpy as np

CODE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_DIR))
from tasks import plus_geo as pg

H5_PATH = Path("<DEV_ROOT>/sx/demos/h5/record_dataset_SwingXtimes.h5")

def dec(v):
    if isinstance(v, bytes): return v.decode()
    if isinstance(v, np.ndarray):
        if v.size == 1:
            x = v.reshape(-1)[0]
            return x.decode() if isinstance(x, bytes) else str(x)
    return str(v)

def fast_disk_detect(rgb, depth_mm, K, ext, q, eef, finger, plane_z=0.0012):
    """Fast per-frame disk detector using backprojection + robot masking from plus_geo."""
    fr = pg.Frame(rgb=rgb, depth=depth_mm, extrinsic=ext, K=K, q=q, eef=eef, finger=finger, cam="front")
    sc = pg.detect(fr, h_min=0.0025)
    disks = [ob for ob in sc.objects if 0.002 <= ob.top <= 0.016 and 0.0012 <= ob.area <= 0.012]
    disks.sort(key=lambda o: o.xy[1])
    return sc, disks

with h5py.File(H5_PATH, "r") as f:
    for ep_name in ["episode_0", "episode_1", "episode_2"]:
        g = f[ep_name]
        ts = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda x: int(x.split("_")[1]))
        n = len(ts)
        K_f = g["setup"]["front_camera_intrinsic"][()].astype(float)
        K_w = g["setup"]["wrist_camera_intrinsic"][()].astype(float)
        sgs = [dec(g[tk]["info"]["simple_subgoal"][()]) for tk in ts]
        eefs = np.array([g[tk]["obs"]["eef_state"][()] for tk in ts], dtype=float)
        grips = np.array([g[tk]["obs"]["gripper_state"][()] for tk in ts], dtype=float)

        bounds = [0] + [i for i in range(1, n) if sgs[i] != sgs[i-1]] + [n]
        print(f"\n==================== {ep_name} (N={n}) ====================")

        # 1. Button press analysis
        b_s, b_e = bounds[-2], bounds[-1]
        print(f"Button segment [{b_s}..{b_e-1}]:")
        print(f"  start eef={np.round(eefs[b_s,:3],3)} grip={grips[b_s,0]:.4f}")
        min_z_idx = b_s + int(np.argmin(eefs[b_s:b_e, 2]))
        print(f"  min_z at t={min_z_idx}: eef={np.round(eefs[min_z_idx,:3],3)} grip={grips[min_z_idx,0]:.4f}")
        print(f"  end   at t={b_e-1}: eef={np.round(eefs[b_e-1,:3],3)} grip={grips[b_e-1,0]:.4f}")

        # 2. Putdown analysis
        p_s, p_e = bounds[-3], bounds[-2]
        print(f"Putdown segment [{p_s}..{p_e-1}]:")
        # find first step grip opens > 0.030
        open_steps = [t for t in range(p_s, p_e) if grips[t, 0] > grips[p_s, 0] + 0.005]
        print(f"  start eef={np.round(eefs[p_s,:3],3)} max_z={eefs[p_s:p_e,2].max():.3f} min_z={eefs[p_s:p_e,2].min():.3f}")
        print(f"  end   eef={np.round(eefs[p_e-1,:3],3)} grip_end={grips[p_e-1,0]:.4f} first_open={open_steps[0] if open_steps else None}")

        # 3. 1-step analysis of EVERY swing segment in ep1 and ep2, and first 2 in ep0
        swing_segs = [(s, e) for s, e in zip(bounds[:-1], bounds[1:]) if "move to the top of" in sgs[s]]
        if ep_name == "episode_0":
            swing_segs = swing_segs[:3]

        # Track left and right disk positions across the episode
        fr0 = pg.frame_from_h5(g[ts[0]], "front", 0)
        sc0 = pg.detect(fr0, h_min=0.0025)
        d0 = sorted([ob for ob in sc0.objects if 0.002 <= ob.top <= 0.016 and 0.0015 <= ob.area <= 0.012], key=lambda o: o.xy[1])
        # right = lower y, left = higher y
        right_xy = np.array(d0[0].xy, dtype=float)
        left_xy = np.array(d0[1].xy, dtype=float)
        print(f"Init disks: right={np.round(right_xy,3)} left={np.round(left_xy,3)}")

        for seg_i, (s, e) in enumerate(swing_segs):
            side = "right" if "right-side" in sgs[s] else "left"
            cur_xy = right_xy.copy() if side == "right" else left_xy.copy()
            dodges = []
            moving = False
            move_start = None
            move_p0 = None
            prev_p = cur_xy.copy()
            hi_steps = []
            occl_steps = 0
            for t in range(s, min(n, e + 2)):
                fr = pg.frame_from_h5(g[ts[t]], "front", t)
                sc = pg.detect(fr, h_min=0.0025)
                disks = [ob for ob in sc.objects if 0.002 <= ob.top <= 0.016 and 0.0012 <= ob.area <= 0.012]
                # match nearest disk to cur_xy within 12cm (and on right/left side)
                cand = None
                best_d = 0.15
                for ob in disks:
                    d = float(np.linalg.norm(np.array(ob.xy) - prev_p))
                    if d < best_d:
                        best_d = d
                        cand = ob
                if cand is None:
                    occl_steps += 1
                    continue
                p = np.array(cand.xy, dtype=float)
                step_disp = float(np.linalg.norm(p - prev_p))
                # Check highlight: top > 0.0086 OR bright red
                r, gr, b = cand.colour["rgb"]
                is_top_hi = cand.top > 0.0086
                is_red = (r > 130 and r > gr * 1.6 and r > b * 1.6)
                if is_top_hi:
                    hi_steps.append((t, round(cand.top, 4), cand.colour["name"], [int(r), int(gr), int(b)]))
                if step_disp > 0.004 and cand.area > 0.0040:
                    if not moving:
                        moving = True
                        move_start = t
                        move_p0 = prev_p.copy()
                        d2_trig = float(np.linalg.norm(eefs[t, :2] - prev_p))
                        d3_trig = float(np.linalg.norm(eefs[t, :3] - np.array([prev_p[0], prev_p[1], 0.008])))
                        z_trig = float(eefs[t, 2])
                        dodges.append({"t0": t, "p0": np.round(prev_p, 3).tolist(), "d2_trig": round(d2_trig, 3), "d3_trig": round(d3_trig, 3), "z_trig": round(z_trig, 3)})
                elif moving and step_disp < 0.002 and cand.area > 0.0040:
                    moving = False
                    dodges[-1]["t1"] = t
                    dodges[-1]["p1"] = np.round(p, 3).tolist()
                    dodges[-1]["disp"] = round(float(np.linalg.norm(p - move_p0)), 3)
                if cand.area > 0.0040:
                    prev_p = p
            if moving and dodges:
                dodges[-1]["t1"] = e
                dodges[-1]["p1"] = np.round(prev_p, 3).tolist()
                dodges[-1]["disp"] = round(float(np.linalg.norm(prev_p - move_p0)), 3)

            if side == "right":
                right_xy = prev_p.copy()
            else:
                left_xy = prev_p.copy()

            end_eef = eefs[e-1, :3]
            end_d2 = float(np.linalg.norm(end_eef[:2] - prev_p))
            print(f"  seg{seg_i:2d} [{s:4d}..{e-1:4d}] {side:5s}: n_dodges={len(dodges)} occl={occl_steps:2d} end_d2={end_d2:.3f} end_z={end_eef[2]:.3f} hi_at={hi_steps[:3]}")
            for dg in dodges:
                print(f"     dodge: {dg}")
