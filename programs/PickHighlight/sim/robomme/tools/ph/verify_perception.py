#!/usr/bin/env python3
"""Verify highlight detection accuracy & margins, button press profile, and pick-lift-putdown kinematics across all 25 demos."""
from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
ROBOMME_DIR = HERE.parents[1]
sys.path.insert(0, str(ROBOMME_DIR))

from tasks import plus_geo  # noqa: E402

H5_PATH = Path("$ROBOMME_STD_DIR/tasks/t1_ph/demos/record_dataset_PickHighlight.h5")


def cube_top_xy(world, rgb, depth, ext, K, geo_obj):
    """Compute top-face XY center of a cube/button from backprojected depth near geo_obj.xy."""
    dx = world[..., 0] - geo_obj.xy[0]
    dy = world[..., 1] - geo_obj.xy[1]
    r = np.hypot(dx, dy)
    z = world[..., 2]
    # Top face pixels within 4.5cm of geo_obj.xy and within 6mm of top
    m = np.isfinite(z) & (r < 0.045) & (z > geo_obj.top - 0.006) & (z < geo_obj.top + 0.010)
    if m.sum() >= 6:
        pts = world[m][:, :2]
        lo, hi = pts.min(0), pts.max(0)
        return np.array([(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0])
    return np.asarray(geo_obj.xy, dtype=float)


def main():
    with h5py.File(H5_PATH, "r") as f:
        eps = sorted(f.keys(), key=lambda k: int(k.split("_")[-1]))

        exact_matches = 0
        min_pos_score = 1e9
        max_neg_score = -1.0
        min_cube_sep = 1e9
        btn_errs_top = []
        cube_errs_top = []

        # Also inspect button press & lift dwell profiles on first 3 episodes
        for ep_idx, ep_name in enumerate(eps):
            g = f[ep_name]
            rgb = np.asarray(g["front_rgb"][()])
            depth = np.asarray(g["front_depth"][()])
            ext = np.asarray(g["front_extrinsic"][0], dtype=float)
            K = np.asarray(g["front_K"][()], dtype=float)
            joints = np.asarray(g["joints"][()], dtype=float)
            tcp = np.asarray(g["tcp"][()], dtype=float)
            fingers = np.asarray(g["fingers"][()], dtype=float)[:, 0]
            T = len(rgb)

            fr0 = plus_geo.Frame(rgb=rgb[0], depth=depth[0], extrinsic=ext, K=K, q=joints[0], eef=tcp[0], finger=float(fingers[0]))
            sc0 = plus_geo.detect(fr0)
            w0 = plus_geo.backproject(depth[0], ext, K)
            r0 = rgb[0].astype(np.int16)

            buttons = [o for o in sc0.objects if o.area > 0.0030]
            cubes = [o for o in sc0.objects if o.area <= 0.0030]
            assert len(buttons) == 1, f"{ep_name}: expected 1 button, got {len(buttons)}"
            btn = buttons[0]
            btn_xy = cube_top_xy(w0, rgb[0], depth[0], ext, K, btn)

            cube_xys = [cube_top_xy(w0, rgb[0], depth[0], ext, K, cb) for cb in cubes]
            for i in range(len(cube_xys)):
                for j in range(i + 1, len(cube_xys)):
                    d = float(np.linalg.norm(cube_xys[i] - cube_xys[j]))
                    if d < min_cube_sep:
                        min_cube_sep = d

            # Ground-truth grasps & button press
            closed = fingers < 0.032
            closes = np.nonzero(np.diff(closed.astype(int)) == 1)[0] + 1
            opens = np.nonzero(np.diff(closed.astype(int)) == -1)[0] + 1
            b_c, b_o = int(closes[0]), int(opens[0])
            b_min_idx = b_c + int(np.argmin(tcp[b_c:b_o + 1, 2]))
            btn_errs_top.append(float(np.linalg.norm(btn_xy - tcp[b_min_idx, :2])))

            gt_idx = set()
            for ci in closes[1:]:
                if tcp[ci, 2] > 0.045:
                    continue
                gxy = tcp[ci, :2]
                dists = [float(np.linalg.norm(xy - gxy)) for xy in cube_xys]
                bi = int(np.argmin(dists))
                gt_idx.add(bi)
                if dists[bi] < 0.03:
                    cube_errs_top.append(dists[bi])

            # Online highlight detection: sample frames (e.g. every 2nd step from 1..120)
            # For each cube, look in an annulus [0.022, 0.055] m around cube_xy for white highlight pixels:
            # rgb near bright white (min>215, max-min<18), changed from rgb0 by >45, and backprojected z in [0.005, 0.024]
            # Wait: to avoid false positives from a neighboring highlighted cube's disc, assign each white disc pixel
            # to its NEAREST cube (within 0.065m)!
            tbl0 = np.all(np.isfinite(w0), axis=-1) & (w0[..., 2] < 0.010) & (w0[..., 0] > -0.40) & (w0[..., 0] < 0.40)
            max_votes = np.zeros(len(cubes), dtype=float)
            peak_frame_votes = np.zeros(len(cubes), dtype=int)

            # Check every 5th frame (simulating lightweight online check)
            for t in range(5, min(120, T), 5):
                rt = rgb[t].astype(np.int16)
                is_w = (rt.min(-1) > 215) & ((rt.max(-1) - rt.min(-1)) < 18)
                changed = np.abs(rt - r0).max(-1) > 45
                cand = tbl0 & is_w & changed
                if cand.sum() < 20:
                    continue
                wt = plus_geo.backproject(depth[t], ext, K)
                low = np.isfinite(wt[..., 2]) & (wt[..., 2] > 0.005) & (wt[..., 2] < 0.024)
                wpx = cand & low
                if wpx.sum() < 20:
                    continue
                pts_xy = wt[wpx][:, :2]  # (N, 2)
                # Nearest cube for each white disc pixel
                c_arr = np.array(cube_xys)  # (M, 2)
                dists = np.linalg.norm(pts_xy[:, None, :] - c_arr[None, :, :], axis=-1)  # (N, M)
                nearest = np.argmin(dists, axis=1)
                min_d = dists[np.arange(len(pts_xy)), nearest]
                # Exclude pixels near the button just in case
                d_btn = np.linalg.norm(pts_xy - btn_xy[None, :], axis=-1)
                valid_px = (min_d < 0.062) & (d_btn > 0.055)
                counts = np.bincount(nearest[valid_px], minlength=len(cubes))
                peak_frame_votes = np.maximum(peak_frame_votes, counts)

            pred_idx = {i for i, v in enumerate(peak_frame_votes) if v >= 35}
            ok = (pred_idx == gt_idx)
            if ok:
                exact_matches += 1
            for i, v in enumerate(peak_frame_votes):
                if i in gt_idx:
                    min_pos_score = min(min_pos_score, v)
                else:
                    max_neg_score = max(max_neg_score, v)
            if not ok or ep_idx < 3:
                print(f"{ep_name:10s} ok={ok} gt={sorted(gt_idx)} pred={sorted(pred_idx)} votes={peak_frame_votes.tolist()}")

            if ep_idx == 0:
                print("\n--- episode_0 button press Z trajectory (steps 45..130, stride 5) ---")
                for t in range(45, 131, 5):
                    print(f"  t={t:3d} xy=({tcp[t,0]:+.3f},{tcp[t,1]:+.3f}) z={tcp[t,2]:.4f} f={fingers[t]:.4f}")
                print("\n--- episode_0 cube grasp-lift Z trajectory (steps 255..307, stride 4) ---")
                for t in range(255, T, 4):
                    print(f"  t={t:3d} xy=({tcp[t,0]:+.3f},{tcp[t,1]:+.3f}) z={tcp[t,2]:.4f} f={fingers[t]:.4f}")

        print("\n=== Summary ===")
        print(f"Highlight exact-set match: {exact_matches}/{len(eps)}")
        print(f"Min positive peak vote: {min_pos_score} px | Max negative peak vote: {max_neg_score} px")
        print(f"Min cube-to-cube separation: {min_cube_sep*100:.2f} cm")
        print(f"Button top-face XY err: mean={np.mean(btn_errs_top)*100:.2f}cm, max={np.max(btn_errs_top)*100:.2f}cm")
        print(f"Cube top-face XY err:   mean={np.mean(cube_errs_top)*100:.2f}cm, max={np.max(cube_errs_top)*100:.2f}cm")


if __name__ == "__main__":
    main()
