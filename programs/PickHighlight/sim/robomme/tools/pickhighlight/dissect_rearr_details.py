#!/usr/bin/env python3
"""Check exact highlight detector, highlight-time plus_geo behavior, button cap offset, and rearrangement kinematics."""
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
    return v.decode("utf-8", errors="replace") if isinstance(v, bytes) else v

with h5py.File(H5_PATH, "r") as f:
    for ep_name in sorted(f.keys()):
        g = f[ep_name]
        n = len([k for k in g.keys() if k.startswith("timestep_")])
        meta = json.loads(dec(g["setup/episode_metadata"][()]))
        print(f"\n================ {ep_name} ({meta.get('difficulty')}, n={n}) ================")

        fr0 = pg.frame_from_h5(g["timestep_0"], "front", 0)
        sc0 = pg.detect(fr0)
        fr15 = pg.frame_from_h5(g["timestep_15"], "front", 15)
        sc15 = pg.detect(fr15)
        print(f"t=0 objects: {len(sc0.objects)}, t=15 (during highlight) objects: {len(sc15.objects)}")
        if len(sc15.objects) != len(sc0.objects):
            pts0 = np.array([o.xy for o in sc0.objects])
            for o in sc15.objects:
                d = float(np.linalg.norm(pts0 - np.array(o.xy), axis=1).min())
                if d > 0.02:
                    print(f"  EXTRA at t=15: id={o.id} xy={np.round(o.xy,3).tolist()} top={o.top:.4f} area={o.area:.5f} col={o.colour['name']} d_to_t0={d:.3f}")

        # Check button cap center (highest pixels of button) vs button footprint center
        btns = [o for o in sc0.objects if o.area > 0.0035]
        if btns:
            b = btns[0]
            # Backproject pixels inside button bbox and take top 15% z points
            W = pg.backproject(fr0.depth, fr0.extrinsic, fr0.K)
            u0, v0, u1, v1 = b.bbox
            patch_w = W[max(0, v0-2):min(256, v1+2), max(0, u0-2):min(256, u1+2)]
            pts = patch_w.reshape(-1, 3)
            pts = pts[np.all(np.isfinite(pts), axis=1)]
            z_top = np.percentile(pts[:, 2], 95)
            cap = pts[pts[:, 2] >= z_top - 0.004]
            cap_xy = cap[:, :2].mean(axis=0)
            # Compare with expert button press min_z xy!
            eefs_btn = np.array([g[f"timestep_{t}/obs/eef_state"][()] for t in range(0, 90)], dtype=float)
            iz = int(np.argmin(eefs_btn[:, 2]))
            exp_xy = eefs_btn[iz, :2]
            print(f"Button: geo_xy={np.round(b.xy,4).tolist()}, cap_xy={np.round(cap_xy,4).tolist()}, expert_press_xy={np.round(exp_xy,4).tolist()} (err_geo={np.linalg.norm(b.xy-exp_xy):.4f}, err_cap={np.linalg.norm(cap_xy-exp_xy):.4f})")

        # Improved highlight detector test: white-ring check (L2 RGB delta + whiteness + low saturation)
        cubes0 = [o for o in sc0.objects if o.area <= 0.0035]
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
        # Exclude pixels that belong to ANY OTHER cube's bbox or robot mask!
        cube_mask = np.zeros((256, 256), dtype=bool)
        for c in sc0.objects:
            u0, v0, u1, v1 = c.bbox
            cube_mask[max(0, v0-1):min(256, v1+1), max(0, u0-1):min(256, u1+1)] = True

        scores = np.zeros((len(cubes0), 80))
        for t in range(80):
            rgb = np.asarray(g[f"timestep_{t}/obs/front_rgb"][()], dtype=np.float32)
            # L2 diff + bright white (mean > 185, chroma < 40, brightness gain > 15 OR L2 diff > 35)
            d = rgb - rgb0
            l2 = np.linalg.norm(d, axis=-1)
            mean_rgb = rgb.mean(axis=-1)
            chroma = rgb.max(axis=-1) - rgb.min(axis=-1)
            mean0 = rgb0.mean(axis=-1)
            hl_pix = (mean_rgb > 185) & (chroma < 40) & ((l2 > 35) | (mean_rgb - mean0 > 20)) & (~cube_mask)
            for ci, (vs, us) in enumerate(rings):
                scores[ci, t] = hl_pix[vs, us].mean()

        mx = scores.max(axis=1)
        hl_ids = [i for i in range(len(cubes0)) if mx[i] > 0.20]
        non_hl_max = max([mx[i] for i in range(len(cubes0)) if i not in hl_ids] or [0.0])
        hl_min = min([mx[i] for i in hl_ids] or [0.0])
        print(f"Improved HL detector: count={len(hl_ids)} ids={hl_ids} | min_pos={hl_min:.3f} vs max_neg={non_hl_max:.3f} (margin={hl_min - non_hl_max:.3f})")
        for ci in range(len(cubes0)):
            if mx[ci] > 0.05:
                act = np.where(scores[ci] > 0.20)[0]
                sp = f"[{act[0]}..{act[-1]}]" if len(act) else "none"
                print(f"  cube {ci:2d} xy={np.round(cubes0[ci].xy,3).tolist()} max_score={mx[ci]:.3f} span={sp}")

        # Inspect first rearrangement wave at 1-step resolution (t=35..95)
        t_start_r = 35 if ep_name == "episode_2" else (48 if ep_name == "episode_1" else 54)
        t_end_r = t_start_r + 45
        prev_xy = np.array([c.xy for c in cubes0])
        btn_xy = np.array(btns[0].xy)
        step_speeds = []
        min_d_wave = 99.0
        for t in range(t_start_r, min(n, t_end_r)):
            fr = pg.frame_from_h5(g[f"timestep_{t}"], "front", t)
            sc = pg.detect(fr)
            dets = [o for o in sc.objects if o.area <= 0.0035 and np.linalg.norm(np.array(o.xy) - btn_xy) > 0.05]
            if len(dets) >= 2:
                pts = np.array([d.xy for d in dets])
                dm = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
                np.fill_diagonal(dm, 99.0)
                min_d_wave = min(min_d_wave, float(dm.min()))
                cost = np.linalg.norm(prev_xy[:, None, :] - pts[None, :, :], axis=-1)
                ri, ci = linear_sum_assignment(cost)
                spds = [float(cost[r, c]) for r, c in zip(ri, ci) if cost[r, c] < 0.03]
                if spds:
                    step_speeds.append((t, round(max(spds), 4), sum(1 for s in spds if s > 0.002)))
                for r, c in zip(ri, ci):
                    if cost[r, c] < 0.03:
                        prev_xy[r] = pts[c]
        moving_steps = [x for x in step_speeds if x[1] > 0.0025]
        print(f"Wave 1 (1-step res, t={t_start_r}..{t_end_r}): min_intercube_dist={min_d_wave:.4f}m, active_steps={len(moving_steps)}, max_1step_speed={max([x[1] for x in moving_steps] or [0]):.4f}m/step")
        if moving_steps:
            print(f"  first 10 active steps (t, max_spd, n_moving): {moving_steps[:10]}")
            print(f"  last  5 active steps: {moving_steps[-5:]}")
