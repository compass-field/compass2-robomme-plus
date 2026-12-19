#!/usr/bin/env python3
"""Deep dissection of PickHighlight mechanics across all 25 training demos:
- White highlight temporal dynamics & 3D geometry
- Button geometry, press trajectory, and press-detection signal
- Cube localization error (plus_geo vs top-face vs expert grasp XY)
- Lift height, putdown height, and sequence order
"""
from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
ROBOMME_DIR = HERE.parents[1]
sys.path.insert(0, str(ROBOMME_DIR))

from tasks import plus_geo  # noqa: E402
import perception  # noqa: E402

H5_PATH = Path("$ROBOMME_STD_DIR/tasks/t1_ph/demos/record_dataset_PickHighlight.h5")


def analyze_highlights_and_button():
    with h5py.File(H5_PATH, "r") as f:
        eps = sorted(f.keys(), key=lambda k: int(k.split("_")[-1]))

        btn_dx_geo = []
        btn_dy_geo = []
        btn_dx_top = []
        btn_dy_top = []
        btn_min_zs = []
        btn_press_steps = []
        hi_disappear_steps = []

        cube_errs_geo = []
        cube_errs_top = []
        lift_max_zs = []
        grasp_zs = []
        putdown_zs = []
        last_cube_max_zs = []

        n_perfect_hi_match = 0
        total_targets = 0

        for ep_name in eps:
            g = f[ep_name]
            diff = str(g.attrs.get("difficulty", "?"))
            rgb = np.asarray(g["front_rgb"][()])
            depth = np.asarray(g["front_depth"][()])
            ext = np.asarray(g["front_extrinsic"][0], dtype=float)
            K = np.asarray(g["front_K"][()], dtype=float)
            joints = np.asarray(g["joints"][()], dtype=float)
            tcp = np.asarray(g["tcp"][()], dtype=float)
            fingers = np.asarray(g["fingers"][()], dtype=float)[:, 0]
            T = len(rgb)

            # Frame 0 detection
            fr0 = plus_geo.Frame(rgb=rgb[0], depth=depth[0], extrinsic=ext, K=K, q=joints[0], eef=tcp[0], finger=float(fingers[0]))
            sc0 = plus_geo.detect(fr0)
            regs0 = perception.detect_regions(rgb[0], depth[0], ext, K)

            world0 = plus_geo.backproject(depth[0], ext, K)
            a, b, c = sc0.plane
            h0 = world0[..., 2] - (a * world0[..., 0] + b * world0[..., 1] + c)
            rmask0 = plus_geo.robot_mask(world0, joints[0], tcp[0], float(fingers[0]))
            in_ws = (np.all(np.isfinite(world0), axis=-1) & ~rmask0
                     & (world0[..., 0] > -0.44) & (world0[..., 0] < 0.40)
                     & (world0[..., 1] > -0.45) & (world0[..., 1] < 0.45))

            # Identify button and cubes from sc0
            buttons = [o for o in sc0.objects if o.area > 0.0030]  # > 30 cm^2
            cubes = [o for o in sc0.objects if o.area <= 0.0030]

            # Find button press trajectory: first local min of z while gripper is closed near button
            btn = buttons[0] if buttons else None
            # Find first close-open cycle (button press)
            # In all demos, steps 0..130 is button press. Let's find exact min z during first close-open
            closed = fingers < 0.032
            # Transitions
            closes = np.nonzero(np.diff(closed.astype(int)) == 1)[0] + 1
            opens = np.nonzero(np.diff(closed.astype(int)) == -1)[0] + 1

            # First close-open is button press
            b_c = int(closes[0])
            b_o = int(opens[0])
            b_seg_z = tcp[b_c:b_o + 1, 2]
            b_min_idx = b_c + int(np.argmin(b_seg_z))
            b_min_xyz = tcp[b_min_idx, :3]
            btn_min_zs.append(float(b_min_xyz[2]))
            btn_press_steps.append(b_min_idx)

            # Check when white highlight disappears on the table!
            # Measure bright unsaturated table pixels (near z=0, not robot, S < 0.15, V > 0.75)
            table_mask0 = in_ws & (np.abs(h0) < 0.006)
            w_series = []
            for t in range(0, min(T, b_o + 30)):
                img_t = rgb[t].astype(np.float32)
                mx = img_t.max(-1)
                mn = img_t.min(-1)
                sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
                wpx = table_mask0 & (sat < 0.18) & (mx > 200)
                w_series.append(int(wpx.sum()))
            w_series = np.array(w_series)
            # Also check at end of episode
            img_end = rgb[-1].astype(np.float32)
            mx_e, mn_e = img_end.max(-1), img_end.min(-1)
            sat_e = np.where(mx_e > 0, (mx_e - mn_e) / np.maximum(mx_e, 1e-6), 0.0)
            w_end = int((table_mask0 & (sat_e < 0.18) & (mx_e > 200)).sum())

            # Find step where w_series drops below 20% of w_series[0]
            drop_idx = None
            if w_series[0] > 20:
                below = np.nonzero(w_series < 0.2 * w_series[0])[0]
                if len(below):
                    drop_idx = int(below[0])
            hi_disappear_steps.append(drop_idx)

            # Measure white pixels AROUND each cube at frame 0!
            img0 = rgb[0].astype(np.float32)
            mx0, mn0 = img0.max(-1), img0.min(-1)
            sat0 = np.where(mx0 > 0, (mx0 - mn0) / np.maximum(mx0, 1e-6), 0.0)
            white_tbl0 = table_mask0 & (sat0 < 0.18) & (mx0 > 200)

            # For each cube, count white table pixels within annulus [0.015, 0.075] m around cube xy
            cube_white_scores = []
            for cb in cubes:
                dx = world0[..., 0] - cb.xy[0]
                dy = world0[..., 1] - cb.xy[1]
                r = np.hypot(dx, dy)
                ann = white_tbl0 & (r < 0.075)
                cube_white_scores.append((cb, int(ann.sum())))

            # Also check perception.detect_regions flat white regions!
            flat_white = [r for r in regs0 if r.kind == "flat" and r.colour == "white"]

            # Button error: plus_geo vs top-face
            if btn is not None:
                btn_dx_geo.append(float(btn.xy[0] - b_min_xyz[0]))
                btn_dy_geo.append(float(btn.xy[1] - b_min_xyz[1]))
                # Find button region in regs0 (nearest to btn.xy)
                b_regs = [r for r in regs0 if r.kind == "raised" and np.hypot(r.centre[0] - btn.xy[0], r.centre[1] - btn.xy[1]) < 0.05]
                if b_regs:
                    br = min(b_regs, key=lambda r: np.hypot(r.centre[0] - btn.xy[0], r.centre[1] - btn.xy[1]))
                    btn_dx_top.append(float(br.centre[0] - b_min_xyz[0]))
                    btn_dy_top.append(float(br.centre[1] - b_min_xyz[1]))

            # Find actual grasped cubes from subsequent closes (where z < 0.045)
            actual_grasps = []
            for ci_idx, ci in enumerate(closes[1:]):
                # Find matching open (or end of episode)
                next_opens = opens[opens > ci]
                oi = int(next_opens[0]) if len(next_opens) else T - 1
                z_at_close = float(tcp[ci, 2])
                if z_at_close > 0.045:
                    continue  # failed high close (like ep0 step 204)
                max_z = float(tcp[ci:oi + 1, 2].max())
                grasp_xy = tcp[ci, :2]
                grasp_zs.append(z_at_close)
                lift_max_zs.append(max_z)
                if oi < T - 1:
                    putdown_zs.append(float(tcp[oi, 2]))
                else:
                    last_cube_max_zs.append(max_z)
                actual_grasps.append((int(ci), int(oi), grasp_xy, max_z))

            # Match actual grasps to frame-0 cubes
            gt_highlighted = set()
            for ci, oi, gxy, mz in actual_grasps:
                dists = [np.hypot(cb.xy[0] - gxy[0], cb.xy[1] - gxy[1]) for cb in cubes]
                bi = int(np.argmin(dists))
                gt_highlighted.add(bi)
                # Compute geo error and top-face error for clean grasps (dist < 0.03)
                if dists[bi] < 0.03:
                    cube_errs_geo.append(float(dists[bi]))
                    # top-face from regs0
                    c_regs = [r for r in regs0 if r.kind == "raised" and np.hypot(r.centre[0] - cubes[bi].xy[0], r.centre[1] - cubes[bi].xy[1]) < 0.03]
                    if c_regs:
                        cr = min(c_regs, key=lambda r: np.hypot(r.centre[0] - cubes[bi].xy[0], r.centre[1] - cubes[bi].xy[1]))
                        cube_errs_top.append(float(np.hypot(cr.centre[0] - gxy[0], cr.centre[1] - gxy[1])))

            # Predict highlighted cubes by white_tbl0 score > threshold (say 25 px)
            pred_highlighted = {i for i, (cb, sc) in enumerate(cube_white_scores) if sc >= 25}
            match = (pred_highlighted == gt_highlighted)
            if match:
                n_perfect_hi_match += 1
            total_targets += len(gt_highlighted)

            scores_str = [(i, cubes[i].colour["name"][0], sc, "*" if i in gt_highlighted else "") for i, (cb, sc) in enumerate(cube_white_scores)]
            print(f"{ep_name:10s} [{diff:6s}] w0={w_series[0]:4d} w_end={w_end:3d} drop@{str(drop_idx):>4s} btn@{b_min_idx:3d} z={b_min_xyz[2]:.3f} | "
                  f"n_gt={len(gt_highlighted)} match={match} | scores={scores_str}")

        print("\n=== Aggregate Metrics ===")
        print(f"Highlight exact-set match: {n_perfect_hi_match}/{len(eps)} episodes (total target cubes: {total_targets})")
        print(f"White drop step vs btn minZ step: diffs={[d - b for d, b in zip(hi_disappear_steps, btn_press_steps) if d is not None]}")
        print(f"Button press min Z: min={min(btn_min_zs):.4f}, med={np.median(btn_min_zs):.4f}, max={max(btn_min_zs):.4f}")
        print(f"Button XY offset (plus_geo - expert): dx mean={np.mean(btn_dx_geo):+.4f} (std={np.std(btn_dx_geo):.4f}), dy mean={np.mean(btn_dy_geo):+.4f} (std={np.std(btn_dy_geo):.4f})")
        print(f"Button XY offset (top_face - expert): dx mean={np.mean(btn_dx_top):+.4f} (std={np.std(btn_dx_top):.4f}), dy mean={np.mean(btn_dy_top):+.4f} (std={np.std(btn_dy_top):.4f})")
        print(f"Cube XY err (plus_geo): mean={np.mean(cube_errs_geo)*100:.2f}cm, max={np.max(cube_errs_geo)*100:.2f}cm (n={len(cube_errs_geo)})")
        print(f"Cube XY err (top_face): mean={np.mean(cube_errs_top)*100:.2f}cm, max={np.max(cube_errs_top)*100:.2f}cm (n={len(cube_errs_top)})")
        print(f"Grasp Z: min={min(grasp_zs):.4f}, med={np.median(grasp_zs):.4f}, max={max(grasp_zs):.4f}")
        print(f"Lift max Z (all): min={min(lift_max_zs):.4f}, med={np.median(lift_max_zs):.4f}, max={max(lift_max_zs):.4f}")
        print(f"Lift max Z (last cube): min={min(last_cube_max_zs):.4f}, med={np.median(last_cube_max_zs):.4f}, max={max(last_cube_max_zs):.4f}")
        print(f"Putdown Z: min={min(putdown_zs):.4f}, med={np.median(putdown_zs):.4f}, max={max(putdown_zs):.4f}")


if __name__ == "__main__":
    analyze_highlights_and_button()
