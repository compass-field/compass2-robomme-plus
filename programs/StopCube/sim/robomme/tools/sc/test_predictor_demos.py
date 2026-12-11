#!/usr/bin/env python3
"""Offline test of visit counting + quadratic TTA press trigger on the 3 Plus StopCube demos."""
import sys
from pathlib import Path
import h5py
import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tasks import plus_geo as pg

H5_PATH = Path("<PLUS_DEMOS_DIR>/h5/record_dataset_StopCube.h5")


def fast_high_blobs(depth, extrinsic, K, plane, h_thresh, x_range=(-0.48, 0.45), y_range=(-0.48, 0.48), z_max=0.10):
    world = pg.backproject(np.asarray(depth).squeeze(), extrinsic, K)
    h = world[..., 2] - (plane[0] * world[..., 0] + plane[1] * world[..., 1] + plane[2])
    m = (np.all(np.isfinite(world), axis=-1) &
         (world[..., 0] > x_range[0]) & (world[..., 0] < x_range[1]) &
         (world[..., 1] > y_range[0]) & (world[..., 1] < y_range[1]) &
         (h > h_thresh) & (h < z_max))
    lbl, n = ndimage.label(m, structure=np.ones((3, 3)))
    blobs = []
    for i in range(1, n + 1):
        mi = lbl == i
        cnt = int(mi.sum())
        if cnt < 8:
            continue
        pts = world[mi]
        hi = h[mi]
        top = float(np.percentile(hi, 95))
        mt = hi >= top - 0.004
        xy_top = pts[mt, :2].mean(axis=0)
        blobs.append({"top_xy": xy_top, "top": top, "px": cnt})
    return blobs


def seg_point_dist(a, b, p):
    ab = b - a
    l2 = float(np.dot(ab, ab))
    if l2 < 1e-12:
        return float(np.linalg.norm(p - a)), 0.0
    u = float(np.clip(np.dot(p - a, ab) / l2, 0.0, 1.0))
    return float(np.linalg.norm(p - (a + u * ab))), u


def predict_arrival(hist, target_xy, max_tau=8.0):
    """Fit quadratic p(tau) = c0 + c1*tau + c2*tau^2 to last k (<=5) points (tau=0 is now)."""
    k = min(len(hist), 5)
    if k < 3:
        return None, 999.0
    pts = np.array(hist[-k:], dtype=float)
    ts = np.arange(-(k - 1), 1, dtype=float)  # e.g. [-4, -3, -2, -1, 0]
    deg = 2 if k >= 4 else 1
    # Weighted fit favoring recent points
    w = np.linspace(0.5, 1.0, k)
    cx = np.polyfit(ts, pts[:, 0], deg, w=w)
    cy = np.polyfit(ts, pts[:, 1], deg, w=w)
    taus = np.linspace(0.0, max_tau, int(max_tau * 10) + 1)
    px = np.polyval(cx, taus)
    py = np.polyval(cy, taus)
    ds = np.hypot(px - target_xy[0], py - target_xy[1])
    idx = int(np.argmin(ds))
    return float(taus[idx]), float(ds[idx])


GOALS_N = {"episode_0": 5, "episode_1": 5, "episode_2": 9}

with h5py.File(H5_PATH, "r") as f:
    for ep_name in sorted(f.keys()):
        g = f[ep_name]
        n = len([k for k in g.keys() if k.startswith("timestep_")])
        want_n = GOALS_N[ep_name]
        fr0 = pg.frame_from_h5(g["timestep_0"], "front", 0)
        sc0 = pg.detect(fr0)
        plane = sc0.plane
        low_objs = [o for o in sc0.objects if o.top <= 0.022]
        target_xy = np.asarray(low_objs[0].xy, dtype=float)
        target_top = float(low_objs[0].top)
        target_r = float(np.sqrt(low_objs[0].area / np.pi))
        hi_objs = sorted([o for o in sc0.objects if o.top > 0.022], key=lambda o: -o.area)
        btn_xy = np.asarray(hi_objs[0].xy, dtype=float)

        enter_r = float(np.clip(target_r * 0.85, 0.020, 0.032))
        exit_r = max(enter_r + 0.020, 0.048)

        hist = []
        visits = 0
        in_visit = False
        min_d_in_visit = 999.0
        visit_ts = []
        print(f"\n=== {ep_name} (want N={want_n}, enter_r={enter_r:.3f}, exit_r={exit_r:.3f}) ===")
        for lead in [3.0, 4.0]:
            pass
        triggered = {}
        for t in range(n):
            ts = g[f"timestep_{t}/obs"]
            blobs = fast_high_blobs(ts["front_depth"][()], np.asarray(ts["front_camera_extrinsic"][()], dtype=float),
                                    None, plane, h_thresh=target_top + 0.005)
            cands = [b for b in blobs if np.linalg.norm(b["top_xy"] - btn_xy) > 0.06]
            if not cands:
                continue
            if hist:
                c = min(cands, key=lambda b: np.linalg.norm(b["top_xy"] - hist[-1]))
            else:
                c = cands[0]
            xy = c["top_xy"]
            d_now = float(np.linalg.norm(xy - target_xy))
            d_seg = seg_point_dist(hist[-1], xy, target_xy)[0] if hist else d_now
            hist.append(xy)

            # Visit state machine
            if not in_visit:
                if d_seg <= enter_r and (not visit_ts or t - visit_ts[-1] >= 5):
                    in_visit = True
                    visits += 1
                    min_d_in_visit = d_seg
                    visit_ts.append(t)
                    print(f"  t={t:3d}: VISIT #{visits} entered (d_seg={d_seg:.4f}, d_now={d_now:.4f})")
            else:
                min_d_in_visit = min(min_d_in_visit, d_now)
                if d_now >= exit_r or (d_now - min_d_in_visit >= 0.022 and d_now > enter_r):
                    in_visit = False

            # Check press trigger when waiting for visit N (visits == want_n - 1 and not in_visit)
            if visits == want_n - 1 and not in_visit:
                tau, d_miss = predict_arrival(hist, target_xy, max_tau=8.0)
                if d_miss < 0.032:
                    print(f"  [wait N={want_n}] t={t:3d}: d_now={d_now:.4f} -> pred tau={tau:.2f} d_miss={d_miss:.4f}")
                for L in [3.0, 4.0]:
                    if L not in triggered and tau is not None and d_miss <= 0.028 and tau <= L + 0.35:
                        triggered[L] = (t, tau, d_miss)
        for L, (tt, tau, dm) in triggered.items():
            # What is actual cube distance at tt + int(round(L))?
            t_hit = min(n - 1, tt + int(round(L)))
            d_hit = float(np.linalg.norm(hist[t_hit] - target_xy))
            print(f"  => Lead L={L:.0f}: trigger at t={tt} (tau={tau:.2f}, d_miss={dm:.4f}) -> hits at t={t_hit}, actual d={d_hit:.4f}m")
