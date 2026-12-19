#!/usr/bin/env python3
"""Fast (<10s) analysis of XY bias (containers & buttons) and exact swap intervals across all 25 demos."""
from __future__ import annotations

import re
import sys
import time
from pathlib import Path

import h5py
import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT))

from tasks import plus_geo as geo

H5_PATH = Path("$ROBOMME_STD_DIR/tasks/t1_bus/demos/record_dataset_ButtonUnmaskSwap.h5")


def parse_goal(goal: str) -> list[str]:
    return re.findall(r"hiding the (\w+) cube", goal.lower())


def fast_world(depth, extrinsic, K):
    return geo.backproject(depth, extrinsic, K)


def fast_detect_containers(depth, extrinsic, K, q, eef, finger, btn_xys,
                           h_min=0.042, h_max=0.10, top_z=0.062):
    """Fast (~0.5ms) container detector: only runs capsule check on points in the container z-band."""
    world = fast_world(depth, extrinsic, K)
    x_min, x_max, y_min, y_max = -0.12, 0.35, -0.35, 0.35
    fin = np.all(np.isfinite(world), axis=-1)
    inside = (fin
              & (world[..., 0] > x_min) & (world[..., 0] < x_max)
              & (world[..., 1] > y_min) & (world[..., 1] < y_max)
              & (world[..., 2] > h_min) & (world[..., 2] < h_max))
    vi = np.nonzero(inside)
    if len(vi[0]) < 15:
        return []
    pts = world[vi[0], vi[1]]  # (N, 3) - only a few hundred points!
    keep = np.ones(len(pts), dtype=bool)
    if q is not None:
        caps, _ = geo.robot_capsules(q[:7], eef, finger, margin=0.015)
        keep &= ~geo._capsule_mask(pts, caps)
    for bxy in btn_xys:
        d2 = (pts[:, 0] - bxy[0]) ** 2 + (pts[:, 1] - bxy[1]) ** 2
        keep &= (d2 > 0.055 ** 2)
    pts = pts[keep]
    if len(pts) < 15:
        return []

    cell = 0.004
    nx = int(round((x_max - x_min) / cell))
    ny = int(round((y_max - y_min) / cell))
    ix = np.clip(((pts[:, 0] - x_min) / cell).astype(int), 0, nx - 1)
    iy = np.clip(((pts[:, 1] - y_min) / cell).astype(int), 0, ny - 1)
    occ = np.zeros((nx, ny), dtype=bool)
    hmap = np.zeros((nx, ny), dtype=float)
    occ[ix, iy] = True
    np.maximum.at(hmap, (ix, iy), pts[:, 2])
    occ = ndimage.binary_closing(occ, iterations=1)
    lab, n = ndimage.label(occ, structure=np.ones((3, 3)))
    out = []
    for i in range(1, n + 1):
        m = lab == i
        area = int(m.sum()) * cell * cell
        if area < 0.0006:
            continue
        if area > 0.0048:
            er = ndimage.binary_erosion(m, iterations=2)
            el, en = ndimage.label(er, structure=np.ones((3, 3)))
            if en >= 2:
                for j in range(1, en + 1):
                    sm = el == j
                    if sm.sum() * cell * cell >= 0.0003:
                        out.append(_comp_info(sm, hmap, x_min, y_min, cell, top_z))
                continue
        out.append(_comp_info(m, hmap, x_min, y_min, cell, top_z))
    return out


def _comp_info(m, hmap, x_min, y_min, cell, top_z):
    cells = np.argwhere(m)
    xy = (cells + 0.5) * cell + np.array([x_min, y_min])
    cen = xy.mean(0)
    # Top-face / handle centroid (cells above top_z)
    hi = m & (hmap >= top_z)
    if hi.sum() >= 3:
        hc = (np.argwhere(hi) + 0.5) * cell + np.array([x_min, y_min])
        top_cen = hc.mean(0)
    else:
        top_cen = cen
    # Bounding-box midpoint (less sensitive to oblique front-face area bias!)
    bbox_mid = 0.5 * (xy.min(0) + xy.max(0))
    return {
        "xy": cen,
        "top_xy": top_cen,
        "bbox_xy": bbox_mid,
        "top": float(np.quantile(hmap[m], 0.95)),
        "area": float(m.sum() * cell * cell),
    }


def main():
    t0 = time.time()
    with h5py.File(H5_PATH, "r") as f:
        ep_keys = sorted(f.keys(), key=lambda s: int(s.split("_")[1]))
        btn_diffs = []
        cont_diffs_cen, cont_diffs_top, cont_diffs_bbox = [], [], []
        ok_top = 0

        for k in ep_keys:
            ep = f[k]
            targets = parse_goal(str(ep.attrs["goal"]))
            n = len(ep["tcp"])
            tcp = np.asarray(ep["tcp"])
            fingers = np.asarray(ep["fingers"][:, 0])
            cmd_g = np.asarray(ep["joint_action"][:, 7])
            K = np.asarray(ep["front_K"][()], dtype=float)
            ext0 = np.asarray(ep["front_extrinsic"][0], dtype=float)

            # Frame 0 detection
            fr0 = geo.Frame(rgb=np.asarray(ep["front_rgb"][0]), depth=np.asarray(ep["front_depth"][0]),
                            extrinsic=ext0, K=K, q=np.asarray(ep["joints"][0], dtype=float),
                            eef=tcp[0], finger=float(fingers[0]), cam="front", step=0)
            sc0 = geo.detect(fr0)
            btns = [np.array(o.xy) for o in sc0.objects if o.colour["achromatic"] and o.area > 0.0025]
            cubes = {o.colour["name"]: np.array(o.xy) for o in sc0.objects if not o.colour["achromatic"]}

            # Button press signed diffs
            for bxy in btns:
                d = np.linalg.norm(tcp[:, :2] - bxy[None], axis=1)
                near = np.where((d < 0.04) & (tcp[:, 2] < 0.06))[0]
                if len(near):
                    tmin = near[np.argmin(tcp[near, 2])]
                    btn_diffs.append(bxy - tcp[tmin, :2])

            # Actual grasps
            grasps = []
            for t in range(1, n):
                if cmd_g[t - 1] > 0 and cmd_g[t] < 0:
                    d_btn = min(np.linalg.norm(tcp[t, :2] - bxy) for bxy in btns)
                    t_chk = min(t + 10, n - 1)
                    if d_btn > 0.06 and fingers[t_chk] > 0.01:
                        grasps.append((t, tcp[t, :2].copy()))

            tracks = {}
            inited = False
            grasp_preds = {}
            real_swaps = []

            for t in range(30, n):
                dets = fast_detect_containers(
                    ep["front_depth"][t], ext0, K, ep["joints"][t], tcp[t], float(fingers[t]), btns
                )
                if not inited:
                    if len(dets) >= len(cubes):
                        det_xys = np.array([d["top_xy"] for d in dets])
                        cube_cols = list(cubes.keys())
                        cube_xys = np.array([cubes[c] for c in cube_cols])
                        cost = np.linalg.norm(cube_xys[:, None, :] - det_xys[None, :, :], axis=2)
                        ri, ci = linear_sum_assignment(cost)
                        col_for_det = {c: cube_cols[r] for r, c in zip(ri, ci) if cost[r, c] < 0.04}
                        for i, d in enumerate(dets):
                            tracks[i] = {"xy": d["xy"].copy(), "top_xy": d["top_xy"].copy(),
                                         "bbox_xy": d["bbox_xy"].copy(), "vel": np.zeros(2),
                                         "color": col_for_det.get(i), "missed": 0}
                        inited = True
                    continue

                tids = list(tracks.keys())
                pred = np.array([tracks[tid]["top_xy"] + tracks[tid]["vel"] for tid in tids])
                if dets:
                    det_xys = np.array([d["top_xy"] for d in dets])
                    cost = np.linalg.norm(pred[:, None, :] - det_xys[None, :, :], axis=2)
                    ri, ci = linear_sum_assignment(cost)
                    matched = set()
                    moving = 0
                    for r, c in zip(ri, ci):
                        if cost[r, c] < 0.06:
                            tid = tids[r]
                            v = det_xys[c] - tracks[tid]["top_xy"]
                            # Only count as real swap if TCP is NOT right on top of this container
                            if np.linalg.norm(v) > 0.004 and np.linalg.norm(tcp[t, :2] - det_xys[c]) > 0.08:
                                moving += 1
                            tracks[tid]["vel"] = 0.7 * v + 0.3 * tracks[tid]["vel"]
                            tracks[tid]["xy"] = dets[c]["xy"].copy()
                            tracks[tid]["top_xy"] = dets[c]["top_xy"].copy()
                            tracks[tid]["bbox_xy"] = dets[c]["bbox_xy"].copy()
                            tracks[tid]["missed"] = 0
                            matched.add(tid)
                    for tid in tids:
                        if tid not in matched:
                            tracks[tid]["missed"] += 1
                            tracks[tid]["vel"] *= 0.5
                    if moving >= 2:
                        real_swaps.append(t)

                for gi, (gt, _) in enumerate(grasps):
                    if t == gt - 15:  # 15 steps before grasp, before robot arm occludes it!
                        grasp_preds[gi] = {
                            tracks[tid]["color"]: (tracks[tid]["xy"].copy(), tracks[tid]["top_xy"].copy(), tracks[tid]["bbox_xy"].copy())
                            for tid in tids if tracks[tid]["color"] is not None
                        }

            ep_ok = True
            for gi, col in enumerate(targets):
                if gi not in grasp_preds or col not in grasp_preds[gi]:
                    ep_ok = False
                    continue
                cen, top_xy, bbox_xy = grasp_preds[gi][col]
                gt_xy = grasps[gi][1]
                cont_diffs_cen.append(cen - gt_xy)
                cont_diffs_top.append(top_xy - gt_xy)
                cont_diffs_bbox.append(bbox_xy - gt_xy)
                if np.linalg.norm(top_xy - gt_xy) > 0.015:
                    ep_ok = False
            if ep_ok:
                ok_top += 1

            # Group real_swaps into contiguous segments
            segs = []
            for st in real_swaps:
                if not segs or st > segs[-1][1] + 5:
                    segs.append([st, st])
                else:
                    segs[-1][1] = st
            print(f"{k:11s} swap_segs={segs}")

        btn_diffs = np.array(btn_diffs)
        cont_diffs_cen = np.array(cont_diffs_cen)
        cont_diffs_top = np.array(cont_diffs_top)
        cont_diffs_bbox = np.array(cont_diffs_bbox)

        print(f"\nElapsed: {time.time() - t0:.1f}s")
        print(f"Button (det - expert_press) cm:  mean=({btn_diffs[:,0].mean()*100:+.2f}, {btn_diffs[:,1].mean()*100:+.2f}), "
              f"norm mean={np.linalg.norm(btn_diffs, axis=1).mean()*100:.2f}, max={np.linalg.norm(btn_diffs, axis=1).max()*100:.2f}")
        for name, arr in [("cen(z>42mm)", cont_diffs_cen), ("top(z>62mm)", cont_diffs_top), ("bbox_mid", cont_diffs_bbox)]:
            norms = np.linalg.norm(arr, axis=1) * 100
            print(f"Container {name:12s} (det - expert_grasp) cm: "
                  f"mean=({arr[:,0].mean()*100:+.2f}, {arr[:,1].mean()*100:+.2f}) "
                  f"std=({arr[:,0].std()*100:.2f}, {arr[:,1].std()*100:.2f}) "
                  f"norm mean={norms.mean():.2f} max={norms.max():.2f}")
        print(f"Episodes with ALL grasps < 1.5 cm using top_xy: {ok_top}/{len(ep_keys)}")


if __name__ == "__main__":
    main()
