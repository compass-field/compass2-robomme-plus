#!/usr/bin/env python3
"""Verify h_min=0.018 cube detection, front vs wrist xy bias, and dual RGB+depth highlight detector."""
import json
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tasks import plus_geo as pg

H5_PATH = Path("<DEV_ROOT>/ph/demos/h5/record_dataset_PickHighlight.h5")

def dec(v):
    return v.decode("utf-8", errors="replace") if isinstance(v, bytes) else v

with h5py.File(H5_PATH, "r") as f:
    for ep_name in sorted(f.keys()):
        g = f[ep_name]
        meta = json.loads(dec(g["setup/episode_metadata"][()]))
        print(f"\n=== {ep_name} ({meta.get('difficulty')}) ===")

        # 1. Compare t=0 and t=15 with h_min=0.018
        fr0 = pg.frame_from_h5(g["timestep_0"], "front", 0)
        fr0w = pg.frame_from_h5(g["timestep_0"], "wrist", 0)
        fr15 = pg.frame_from_h5(g["timestep_15"], "front", 15)
        sc0_def = pg.detect(fr0)
        sc0_hi = pg.detect(fr0, h_min=0.018)
        sc0_w = pg.detect(fr0w, h_min=0.018)
        sc15_hi = pg.detect(fr15, h_min=0.018)
        print(f"Counts: t0_def={len(sc0_def.objects)}, t0_h18={len(sc0_hi.objects)}, t0_wrist_h18={len(sc0_w.objects)}, t15_h18={len(sc15_hi.objects)}")

        # Compare front vs wrist xy for button and cubes
        btns_def = [o for o in sc0_def.objects if o.area > 0.0035]
        btn_def_xy = np.array(btns_def[0].xy)
        # Find matching button in wrist (closest to btn_def_xy)
        btn_w = min(sc0_w.objects, key=lambda o: np.linalg.norm(np.array(o.xy) - btn_def_xy))
        btn_f18 = min(sc0_hi.objects, key=lambda o: np.linalg.norm(np.array(o.xy) - btn_def_xy))
        eefs_btn = np.array([g[f"timestep_{t}/obs/eef_state"][()] for t in range(0, 90)], dtype=float)
        exp_btn_xy = eefs_btn[int(np.argmin(eefs_btn[:, 2])), :2]
        print(
            f"Button xy: front_def={btn_def_xy.round(4).tolist()} (err={np.linalg.norm(btn_def_xy-exp_btn_xy):.4f}), "
            f"front_h18={np.round(btn_f18.xy,4).tolist()} (err={np.linalg.norm(btn_f18.xy-exp_btn_xy):.4f}, area={btn_f18.area:.5f}, top={btn_f18.top:.3f}), "
            f"wrist_h18={np.round(btn_w.xy,4).tolist()} (err={np.linalg.norm(btn_w.xy-exp_btn_xy):.4f}, area={btn_w.area:.5f}, top={btn_w.top:.3f}), "
            f"expert={exp_btn_xy.round(4).tolist()}"
        )

        # Check front vs wrist offset across all cubes
        cubes_f = [o for o in sc0_hi.objects if o.id != btn_f18.id]
        cubes_w = [o for o in sc0_w.objects if o.id != btn_w.id]
        diffs = []
        for cf in cubes_f:
            cw = min(cubes_w, key=lambda o: np.linalg.norm(np.array(o.xy) - np.array(cf.xy)))
            diffs.append(np.array(cf.xy) - np.array(cw.xy))
        diffs = np.array(diffs)
        print(f"Cube (front_h18 - wrist_h18) mean={diffs.mean(axis=0).round(4).tolist()} std={diffs.std(axis=0).round(4).tolist()}")

        # 2. Test visible-ring RGB + depth highlight detector!
        rgb0 = np.asarray(g["timestep_0/obs/front_rgb"][()], dtype=np.float32)
        d0 = np.asarray(g["timestep_0/obs/front_depth"][()], dtype=np.float32).squeeze()
        W0 = pg.backproject(d0, fr0.extrinsic, fr0.K)
        z0 = W0[:, :, 2]
        # Mask out pixels above table at t=0 (cubes + button + robot)
        table_mask = np.isfinite(z0) & (z0 < 0.008)

        ext0 = fr0.extrinsic
        K = pg.K_DEFAULT

        def ring_pixels(xy, r_in=0.025, r_out=0.052):
            xs = np.linspace(xy[0] - r_out, xy[0] + r_out, 35)
            ys = np.linspace(xy[1] - r_out, xy[1] + r_out, 35)
            gx, gy = np.meshgrid(xs, ys)
            rr = np.hypot(gx - xy[0], gy - xy[1])
            m = (rr >= r_in) & (rr <= r_out)
            pts = np.stack([gx[m], gy[m], np.full(m.sum(), 0.002), np.ones(m.sum())], axis=1)
            cam = (ext0 @ pts.T).T
            u = np.round(K[0, 0] * cam[:, 0] / cam[:, 2] + K[0, 2]).astype(int)
            v = np.round(K[1, 1] * cam[:, 1] / cam[:, 2] + K[1, 2]).astype(int)
            ok = (u >= 0) & (u < 256) & (v >= 0) & (v < 256)
            uv = np.unique(np.stack([v[ok], u[ok]], axis=1), axis=0)
            # Keep only pixels that are visible table at t=0!
            vis = table_mask[uv[:, 0], uv[:, 1]]
            return uv[vis, 0], uv[vis, 1]

        rings = [ring_pixels(c.xy) for c in cubes_f]
        rgb_scores = np.zeros((len(cubes_f), 70))
        dep_scores = np.zeros((len(cubes_f), 70))
        for t in range(70):
            rgb = np.asarray(g[f"timestep_{t}/obs/front_rgb"][()], dtype=np.float32)
            dep = np.asarray(g[f"timestep_{t}/obs/front_depth"][()], dtype=np.float32).squeeze()
            Wt = pg.backproject(dep, fr0.extrinsic, fr0.K)
            zt = Wt[:, :, 2]
            # Mask robot in frame t using q
            q = np.asarray(g[f"timestep_{t}/obs/joint_state"][()], dtype=float)
            eef = np.asarray(g[f"timestep_{t}/obs/eef_state"][()], dtype=float)
            rmask = pg.robot_mask(Wt, q, eef)
            d = rgb - rgb0
            l2 = np.linalg.norm(d, axis=-1)
            mean_rgb = rgb.mean(axis=-1)
            chroma = rgb.max(axis=-1) - rgb.min(axis=-1)
            mean0 = rgb0.mean(axis=-1)
            hl_rgb = (~rmask) & (mean_rgb > 180) & (chroma < 42) & ((l2 > 30) | (mean_rgb - mean0 > 18))
            hl_dep = (~rmask) & np.isfinite(zt) & ((zt - z0) > 0.005) & ((zt - z0) < 0.022)
            for ci, (vs, us) in enumerate(rings):
                if len(vs) > 0:
                    rgb_scores[ci, t] = hl_rgb[vs, us].mean()
                    dep_scores[ci, t] = hl_dep[vs, us].mean()

        # Combined score = 0.6*rgb + 0.4*dep (or max of both)
        comb = np.maximum(rgb_scores, 0.5 * rgb_scores + 0.5 * dep_scores)
        mx_rgb = rgb_scores.max(axis=1)
        mx_dep = dep_scores.max(axis=1)
        mx_c = comb.max(axis=1)
        hl_ids = [i for i in range(len(cubes_f)) if mx_c[i] > 0.25]
        pos_min = min([mx_c[i] for i in hl_ids] or [0.0])
        neg_max = max([mx_c[i] for i in range(len(cubes_f)) if i not in hl_ids] or [0.0])
        print(f"Visible-ring RGB+Depth HL: count={len(hl_ids)} ids={hl_ids} | pos_min={pos_min:.3f} vs neg_max={neg_max:.3f} (margin={pos_min-neg_max:.3f})")
        for ci in range(len(cubes_f)):
            if mx_c[ci] > 0.08:
                print(f"  cube {ci:2d} n_vis={len(rings[ci][0]):3d} max_rgb={mx_rgb[ci]:.3f} max_dep={mx_dep[ci]:.3f} comb={mx_c[ci]:.3f}")
