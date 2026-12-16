#!/usr/bin/env python3
"""Frame-by-frame motion, rearrangement, highlight, and kinematics dissection for PickHighlight demos."""
import json
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tasks import plus_geo as pg

H5_PATH = Path("<DEV_ROOT>/ph/demos/h5/record_dataset_PickHighlight.h5")


def dec(v):
    if isinstance(v, bytes):
        return v.decode("utf-8", errors="replace")
    return v


def analyze_ep(f, ep_name):
    g = f[ep_name]
    ts = sorted([k for k in g.keys() if k.startswith("timestep_")], key=lambda x: int(x.split("_")[1]))
    n = len(ts)
    meta = json.loads(dec(g["setup/episode_metadata"][()]))
    diff = meta.get("difficulty")
    print(f"\n================ {ep_name} ({diff}, n={n}) ================")

    # 1. Exact button + cubes at t=0
    fr0 = pg.frame_from_h5(g["timestep_0"], "front", 0)
    sc0 = pg.detect(fr0)
    btns = [o for o in sc0.objects if o.area > 0.0035]
    cubes0 = [o for o in sc0.objects if o.area <= 0.0035]
    btn_xy = np.array(btns[0].xy) if btns else np.array([-0.2, 0.0])
    print(f"t=0: {len(btns)} button(s) at {btn_xy.round(3).tolist()} (area={btns[0].area:.5f}, top={btns[0].top:.3f}), {len(cubes0)} cubes")

    # 2. Check highlight per cube across t=0..150 by measuring ring brightness delta around each cube vs t=0
    rgb0 = np.asarray(g["timestep_0/obs/front_rgb"][()], dtype=np.float32)
    ext0 = np.asarray(g["timestep_0/obs/front_camera_extrinsic"][()], dtype=float)
    K = np.asarray(g["setup/front_camera_intrinsic"][()], dtype=float)

    def ring_pixels(xy, r_in=0.026, r_out=0.052):
        xs = np.linspace(xy[0] - r_out, xy[0] + r_out, 31)
        ys = np.linspace(xy[1] - r_out, xy[1] + r_out, 31)
        gx, gy = np.meshgrid(xs, ys)
        rr = np.hypot(gx - xy[0], gy - xy[1])
        m = (rr >= r_in) & (rr <= r_out)
        pts = np.stack([gx[m], gy[m], np.full(m.sum(), 0.001), np.ones(m.sum())], axis=1)
        cam = (ext0 @ pts.T).T
        u = np.round(K[0, 0] * cam[:, 0] / cam[:, 2] + K[0, 2]).astype(int)
        v = np.round(K[1, 1] * cam[:, 1] / cam[:, 2] + K[1, 2]).astype(int)
        ok = (u >= 0) & (u < 256) & (v >= 0) & (v < 256)
        uv = np.unique(np.stack([v[ok], u[ok]], axis=1), axis=0)
        return uv[:, 0], uv[:, 1]

    rings = [ring_pixels(c.xy) for c in cubes0]
    hl_scores = np.zeros((len(cubes0), min(n, 120)))
    for t in range(min(n, 120)):
        rgb = np.asarray(g[f"timestep_{t}/obs/front_rgb"][()], dtype=np.float32)
        d = rgb - rgb0
        for ci, (vs, us) in enumerate(rings):
            dv = d[vs, us]
            rv = rgb[vs, us]
            white_on = (dv.min(axis=1) > 25) & (rv.mean(axis=1) > 180)
            hl_scores[ci, t] = white_on.mean()

    print("Highlight scores per cube (max over t=0..120, and [first_t..last_t] where score>0.25):")
    hl_cube_idxs = []
    for ci, c in enumerate(cubes0):
        mx = hl_scores[ci].max()
        active = np.where(hl_scores[ci] > 0.25)[0]
        span = f"[{active[0]}..{active[-1]}] (len={len(active)})" if len(active) else "none"
        if mx > 0.25:
            hl_cube_idxs.append(ci)
        cname = c.colour["name"]
        print(f"  cube_idx={ci:2d} id={c.id:2d} xy=({c.xy[0]:+.3f},{c.xy[1]:+.3f}) col={cname:8s} max_hl={mx:.3f} span={span}")
    print(f"Detected highlighted count: {len(hl_cube_idxs)} -> {hl_cube_idxs}")

    # 3. Dense frame-by-frame tracking over the WHOLE episode
    tracks = {ci: {"xy": np.array(c.xy, dtype=float), "hl": ci in hl_cube_idxs, "hist": [(0, tuple(np.round(c.xy, 4)))], "miss": 0} for ci, c in enumerate(cubes0)}
    moving_windows = []
    min_pair_dist_ever = 99.0
    min_pair_t = 0
    step_list = list(range(1, min(n, 120))) + list(range(120, n, 3))
    prev_pos = {ci: tracks[ci]["xy"].copy() for ci in tracks}
    max_speed_per_step = 0.0
    max_speed_info = None
    last_t = 0

    for t in step_list:
        dt = t - last_t
        fr = pg.frame_from_h5(g[f"timestep_{t}"], "front", t)
        sc = pg.detect(fr)
        eef = np.asarray(g[f"timestep_{t}/obs/eef_state"][()], dtype=float).reshape(-1)[:3]
        dets = [o for o in sc.objects if o.area <= 0.0035 and np.linalg.norm(np.array(o.xy) - btn_xy) > 0.05]
        tids = sorted(tracks.keys())
        if dets:
            cost = np.full((len(tids), len(dets)), 1.0)
            for i, tid in enumerate(tids):
                for j, d in enumerate(dets):
                    cost[i, j] = float(np.linalg.norm(tracks[tid]["xy"] - np.array(d.xy)))
            ri, ci_arr = linear_sum_assignment(cost)
            matched_t = set()
            moved = []
            for r, c_idx in zip(ri, ci_arr):
                tid = tids[r]
                gate = 0.03 + 0.006 * min(tracks[tid]["miss"] + dt, 20)
                if cost[r, c_idx] < gate:
                    new_xy = np.array(dets[c_idx].xy, dtype=float)
                    disp = float(np.linalg.norm(new_xy - prev_pos[tid]))
                    spd = disp / max(dt, 1)
                    if np.linalg.norm(new_xy - eef[:2]) > 0.055 and disp > 0.004:
                        moved.append((tid, round(disp, 4), round(spd, 4)))
                        if spd > max_speed_per_step:
                            max_speed_per_step = spd
                            max_speed_info = (t, tid, round(disp, 4), dt)
                    tracks[tid]["xy"] = new_xy
                    tracks[tid]["miss"] = 0
                    tracks[tid]["hist"].append((t, tuple(np.round(new_xy, 4))))
                    prev_pos[tid] = new_xy.copy()
                    matched_t.add(tid)
            for tid in tids:
                if tid not in matched_t:
                    tracks[tid]["miss"] += dt
            if len(moved) >= 2:
                moving_windows.append((t, len(moved), max(m[1] for m in moved), [m[0] for m in moved]))
            if len(dets) >= 2:
                pts = np.array([d.xy for d in dets])
                dm = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
                np.fill_diagonal(dm, 99.0)
                md = float(dm.min())
                if md < min_pair_dist_ever:
                    min_pair_dist_ever = md
                    min_pair_t = t
        last_t = t

    print(f"Max non-EE cube speed: {max_speed_per_step:.5f} m/step at {max_speed_info}")
    print(f"Min pairwise det distance across entire episode: {min_pair_dist_ever:.4f} m at t={min_pair_t}")
    if moving_windows:
        groups = []
        cur = [moving_windows[0]]
        for w in moving_windows[1:]:
            if w[0] - cur[-1][0] <= 12:
                cur.append(w)
            else:
                groups.append(cur)
                cur = [w]
        groups.append(cur)
        print(f"Rearrangement episodes ({len(groups)}):")
        for gi, grp in enumerate(groups):
            t0_g, t1_g = grp[0][0], grp[-1][0]
            all_ids = sorted(set(i for gitem in grp for i in gitem[3]))
            hl_in = [i for i in all_ids if tracks[i]["hl"]]
            print(f"  rearr #{gi+1}: t=[{t0_g:4d}..{t1_g:4d}] ({t1_g-t0_g:3d} st) moved_cubes({len(all_ids)})={all_ids} (hl={hl_in})")

    print("\nTotal cube displacement (start -> final):")
    for tid in sorted(tracks):
        p0 = np.array(tracks[tid]["hist"][0][1])
        p1 = np.array(tracks[tid]["hist"][-1][1])
        pts = np.array([h[1] for h in tracks[tid]["hist"]])
        path_len = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1))) if len(pts) > 1 else 0.0
        net = float(np.linalg.norm(p1 - p0))
        if tracks[tid]["hl"] or net > 0.02:
            print(f"  cube {tid:2d} (hl={int(tracks[tid]['hl'])}): start={p0.round(3).tolist()} -> end={p1.round(3).tolist()} net={net:.3f}m path={path_len:.3f}m")

    # 4. Exact kinematics of button press, pick, lift, putdown
    print("\nDetailed button press & pick/putdown kinematics:")
    prev_sg = None
    phases = []
    for i in range(n):
        sgs = dec(g[f"timestep_{i}/info/simple_subgoal"][()])
        if sgs != prev_sg:
            phases.append((i, sgs))
            prev_sg = sgs
    for idx, (ts0, sgs) in enumerate(phases):
        ts1 = phases[idx + 1][0] if idx + 1 < len(phases) else n
        eefs = np.array([g[f"timestep_{t}/obs/eef_state"][()] for t in range(ts0, ts1)], dtype=float)
        fings = np.array([g[f"timestep_{t}/obs/gripper_state"][()] for t in range(ts0, ts1)], dtype=float).mean(axis=1)
        if "button" in sgs:
            iz = int(np.argmin(eefs[:, 2]))
            print(f"  BUTTON [{ts0:4d}..{ts1:4d}] ({ts1-ts0:3d}st): end_z={eefs[-1,2]:.4f} min_z={eefs[iz,2]:.4f}@{ts0+iz} xy={eefs[iz,:2].round(3).tolist()} btn_xy={btn_xy.round(3).tolist()} dist_xy={np.linalg.norm(eefs[iz,:2]-btn_xy):.4f} end_finger={fings[-1]:.4f}")
        elif "pick up" in sgs:
            grasp_ts = np.where(fings < 0.03)[0]
            gt = int(grasp_ts[0]) if len(grasp_ts) else -1
            gxy = eefs[gt, :2] if gt >= 0 else eefs[-1, :2]
            best_tid, best_d = None, 99.0
            t_check = ts0 + max(gt, 0)
            for tid, tr in tracks.items():
                hxy = tr["hist"][0][1]
                for ht, hp in tr["hist"]:
                    if ht <= t_check:
                        hxy = hp
                    else:
                        break
                dd = float(np.linalg.norm(np.array(hxy) - gxy))
                if dd < best_d:
                    best_d, best_tid = dd, tid
            hl_str = tracks[best_tid]["hl"] if best_tid is not None else "?"
            print(f"  PICK   [{ts0:4d}..{ts1:4d}] ({ts1-ts0:3d}st): grasp@{ts0+gt if gt>=0 else -1} z={eefs[gt,2] if gt>=0 else -1:.3f} xy={gxy.round(3).tolist()} end_z={eefs[-1,2]:.3f} -> matched track={best_tid} (hl={hl_str}, d={best_d:.3f}m)")
        elif "place" in sgs:
            open_ts = np.where(fings > 0.025)[0]
            ot = int(open_ts[0]) if len(open_ts) else -1
            print(f"  PLACE  [{ts0:4d}..{ts1:4d}] ({ts1-ts0:3d}st): max_z={eefs[:,2].max():.3f} min_z={eefs[:,2].min():.3f} open@{ts0+ot if ot>=0 else -1} z_open={eefs[ot,2] if ot>=0 else -1:.3f} end_z={eefs[-1,2]:.3f}")


with h5py.File(H5_PATH, "r") as f:
    for ep in sorted(f.keys()):
        analyze_ep(f, ep)
