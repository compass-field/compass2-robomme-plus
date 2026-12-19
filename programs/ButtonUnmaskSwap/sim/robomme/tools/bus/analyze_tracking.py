#!/usr/bin/env python3
"""Analyze swap timing, occlusion, and container tracking across all 25 ButtonUnmaskSwap demos."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy.optimize import linear_sum_assignment

CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT))

from tasks import plus_geo as geo

H5_PATH = Path("$ROBOMME_STD_DIR/tasks/t1_bus/demos/record_dataset_ButtonUnmaskSwap.h5")


def make_frame(ep, idx, cam="front"):
    return geo.Frame(
        rgb=np.asarray(ep[f"{cam}_rgb"][idx]),
        depth=np.asarray(ep[f"{cam}_depth"][idx]),
        extrinsic=np.asarray(ep[f"{cam}_extrinsic"][idx], dtype=float),
        K=np.asarray(ep[f"{cam}_K"][()], dtype=float),
        q=np.asarray(ep["joints"][idx], dtype=float),
        eef=np.asarray(ep["tcp"][idx], dtype=float),
        finger=float(ep["fingers"][idx, 0]),
        cam=cam,
        step=int(idx),
    )


def parse_goal(goal: str) -> list[str]:
    return re.findall(r"hiding the (\w+) cube", goal.lower())


def fast_detect_containers(fr: geo.Frame, btn_xys: list[np.ndarray], h_min=0.042, h_max=0.10,
                           x_min=-0.12, x_max=0.35, y_min=-0.35, y_max=0.35):
    """Fast depth-based container top-face detector (runs in ~1 ms/frame).

    Containers have top height ~0.073 m, whereas buttons and cubes are ~0.033 m.
    Thresholding world z in [h_min, h_max] (table is z~0.001) isolates containers cleanly
    without needing full plus_geo heightmap + splitting on every step!
    """
    from scipy import ndimage
    world = geo.backproject(fr.depth, fr.extrinsic, fr.K)
    fin = np.all(np.isfinite(world), axis=-1)
    inside = (fin
              & (world[..., 0] > x_min) & (world[..., 0] < x_max)
              & (world[..., 1] > y_min) & (world[..., 1] < y_max)
              & (world[..., 2] > h_min) & (world[..., 2] < h_max))
    if fr.q is not None:
        rmask = geo.robot_mask(world, fr.q[:7], fr.eef, fr.finger, margin=0.015)
        inside &= ~rmask
    # Exclude buttons (just in case)
    for bxy in btn_xys:
        d2 = (world[..., 0] - bxy[0]) ** 2 + (world[..., 1] - bxy[1]) ** 2
        inside &= (d2 > 0.055 ** 2)

    # Project into a 4mm 2D grid for clean connected-component separation
    cell = 0.004
    nx = int(round((x_max - x_min) / cell))
    ny = int(round((y_max - y_min) / cell))
    vi = np.nonzero(inside)
    if len(vi[0]) < 15:
        return []
    wx = world[vi[0], vi[1], 0]
    wy = world[vi[0], vi[1], 1]
    wz = world[vi[0], vi[1], 2]
    ix = np.clip(((wx - x_min) / cell).astype(int), 0, nx - 1)
    iy = np.clip(((wy - y_min) / cell).astype(int), 0, ny - 1)
    occ = np.zeros((nx, ny), dtype=bool)
    hmap = np.zeros((nx, ny), dtype=float)
    occ[ix, iy] = True
    np.maximum.at(hmap, (ix, iy), wz)
    occ = ndimage.binary_closing(occ, iterations=1)
    lab, n = ndimage.label(occ, structure=np.ones((3, 3)))
    out = []
    for i in range(1, n + 1):
        m = lab == i
        nc = int(m.sum())
        area = nc * cell * cell
        if area < 0.0006:  # < 6 cm^2 is noise/sliver
            continue
        cells = np.argwhere(m)
        xy = (cells + 0.5) * cell + np.array([x_min, y_min])
        cen = xy.mean(0)
        top = float(np.quantile(hmap[m], 0.95))
        # Check if component is actually 2 touching containers (area > 0.0048 m^2)
        if area > 0.0048:
            # Split by top plateau (hmap > 0.062) or erosion
            er = ndimage.binary_erosion(m, iterations=2)
            el, en = ndimage.label(er, structure=np.ones((3, 3)))
            if en >= 2:
                for j in range(1, en + 1):
                    sm = el == j
                    if sm.sum() * cell * cell >= 0.0003:
                        sc = (np.argwhere(sm) + 0.5) * cell + np.array([x_min, y_min])
                        out.append({"xy": sc.mean(0), "top": float(hmap[sm].max()), "area": float(sm.sum() * cell * cell)})
                continue
        out.append({"xy": cen, "top": top, "area": area})
    return out


def run_analysis():
    with h5py.File(H5_PATH, "r") as f:
        ep_keys = sorted(f.keys(), key=lambda s: int(s.split("_")[1]))
        ok_count = 0
        all_errs = []

        for k in ep_keys:
            ep = f[k]
            goal = str(ep.attrs["goal"])
            diff = str(ep.attrs["difficulty"])
            targets = parse_goal(goal)
            n = len(ep["tcp"])
            tcp = np.asarray(ep["tcp"])
            fingers = np.asarray(ep["fingers"][:, 0])
            cmd_g = np.asarray(ep["joint_action"][:, 7])

            # Step 0: detect buttons and colored cubes
            sc0 = geo.detect(make_frame(ep, 0, "front"))
            btns = [np.array(o.xy) for o in sc0.objects if o.colour["achromatic"] and o.area > 0.0025]
            cubes = {o.colour["name"]: np.array(o.xy) for o in sc0.objects if not o.colour["achromatic"]}

            # Find button press times
            press_ts = []
            for bxy in btns:
                d = np.linalg.norm(tcp[:, :2] - bxy[None], axis=1)
                near = np.where((d < 0.04) & (tcp[:, 2] < 0.06))[0]
                if len(near):
                    press_ts.append(int(near[np.argmin(tcp[near, 2])]))
            press_ts.sort()

            # Find actual container grasps (cmd_g +1 -> -1 and finger 10 steps later > 0.01)
            grasps = []
            for t in range(1, n):
                if cmd_g[t - 1] > 0 and cmd_g[t] < 0:
                    d_btn = min(np.linalg.norm(tcp[t, :2] - bxy) for bxy in btns)
                    t_chk = min(t + 10, n - 1)
                    if d_btn > 0.06 and fingers[t_chk] > 0.01:
                        grasps.append((t, tcp[t, :2].copy()))

            # Track containers from t=32 up to first grasp (and beyond)
            # Initialize tracks at first frame where containers appear
            tracks = {}  # tid -> {"xy": arr, "vel": arr, "color": str or None, "missed": int}
            inited = False
            swap_steps = []
            max_vel = 0.0
            min_pair_dist = 9.9
            n_dropped_frames = 0
            grasp_preds = {}

            for t in range(25, n):
                dets = fast_detect_containers(make_frame(ep, t, "front"), btns)
                if not inited:
                    if len(dets) >= len(cubes):
                        # Match cubes to containers by nearest XY
                        det_xys = np.array([d["xy"] for d in dets])
                        cube_cols = list(cubes.keys())
                        cube_xys = np.array([cubes[c] for c in cube_cols])
                        cost = np.linalg.norm(cube_xys[:, None, :] - det_xys[None, :, :], axis=2)
                        ri, ci = linear_sum_assignment(cost)
                        col_for_det = {}
                        for r, c in zip(ri, ci):
                            if cost[r, c] < 0.04:
                                col_for_det[c] = cube_cols[r]
                        for i, d in enumerate(dets):
                            tracks[i] = {"xy": d["xy"].copy(), "vel": np.zeros(2),
                                         "color": col_for_det.get(i), "missed": 0}
                        inited = True
                    continue

                # Predict with velocity
                tids = list(tracks.keys())
                pred = np.array([tracks[tid]["xy"] + tracks[tid]["vel"] for tid in tids])
                if len(dets) == 0:
                    n_dropped_frames += 1
                    for tid in tids:
                        tracks[tid]["missed"] += 1
                        tracks[tid]["vel"] *= 0.5
                else:
                    det_xys = np.array([d["xy"] for d in dets])
                    cost = np.linalg.norm(pred[:, None, :] - det_xys[None, :, :], axis=2)
                    ri, ci = linear_sum_assignment(cost)
                    matched = set()
                    step_moved = 0.0
                    for r, c in zip(ri, ci):
                        if cost[r, c] < 0.06:
                            tid = tids[r]
                            old = tracks[tid]["xy"]
                            new = det_xys[c]
                            v = new - old
                            step_moved = max(step_moved, float(np.linalg.norm(v)))
                            tracks[tid]["vel"] = 0.7 * v + 0.3 * tracks[tid]["vel"]
                            tracks[tid]["xy"] = new.copy()
                            tracks[tid]["missed"] = 0
                            matched.add(tid)
                    for tid in tids:
                        if tid not in matched:
                            tracks[tid]["missed"] += 1
                            tracks[tid]["vel"] *= 0.5
                    if step_moved > 0.005 and t < (grasps[0][0] if grasps else n):
                        swap_steps.append(t)
                        max_vel = max(max_vel, step_moved)
                    # Check min pairwise distance
                    if len(tids) >= 2 and t < (grasps[0][0] if grasps else n):
                        cur = np.array([tracks[tid]["xy"] for tid in tids])
                        dm = np.linalg.norm(cur[:, None, :] - cur[None, :, :], axis=2) + np.eye(len(tids)) * 9.0
                        min_pair_dist = min(min_pair_dist, float(dm.min()))

                # Record prediction right before each grasp
                for gi, (gt, gxy) in enumerate(grasps):
                    if t == gt - 1:
                        grasp_preds[gi] = {tracks[tid]["color"]: tracks[tid]["xy"].copy()
                                           for tid in tids if tracks[tid]["color"] is not None}

            # Evaluate accuracy vs expert grasps
            ep_ok = True
            errs = []
            for gi, col in enumerate(targets):
                if gi >= len(grasps) or gi not in grasp_preds or col not in grasp_preds[gi]:
                    ep_ok = False
                    errs.append(999.0)
                    continue
                pred_xy = grasp_preds[gi][col]
                gt_xy = grasps[gi][1]
                err = float(np.linalg.norm(pred_xy - gt_xy))
                errs.append(err * 100.0)  # cm
                all_errs.append(err * 100.0)
                # Also check if nearest container is actually the right one
                if err > 0.025:
                    ep_ok = False
            if ep_ok:
                ok_count += 1

            sw_range = f"{swap_steps[0]}..{swap_steps[-1]} ({len(swap_steps)}st)" if swap_steps else "NONE"
            print(f"{k:11s} ({diff:6s}) ok={str(ep_ok):5s} errs_cm={[round(e,2) for e in errs]} "
                  f"| presses={press_ts} swaps={sw_range} max_v={max_vel*100:.2f}cm/st min_d={min_pair_dist*100:.1f}cm")

        print(f"\n=== Tracking Accuracy: {ok_count}/{len(ep_keys)} ===")
        if all_errs:
            print(f"Grasp XY error (cm): mean={np.mean(all_errs):.2f}, median={np.median(all_errs):.2f}, "
                  f"max={np.max(all_errs):.2f}")


if __name__ == "__main__":
    run_analysis()
