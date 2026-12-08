"""PatternLock grid geometry from the front camera: disk tops, lattice fit, node highlight.

RoboMME-Plus PatternLock draws on a square grid of identical flat disks (5 x 5 in the Plus demos and subgoal texts;
3 x 3 / 4 x 4 / 5 x 5 in original RoboMME). In Plus the execution grid differs from the one in the conditioning video
(demos: spacing 0.0897 m in the videos, x0.9 / x1.2 in execution, rotated by 6.3 / -10.7 deg, shifted), so the grid is
measured in every scene it is used in:

  disk_tops    raised flat blobs at disk height in the back-projected front depth (top-face centroid)
  fit_lattice  square lattice (spacing, rotation in [-45, 45) deg, offset) through the blobs; rows along the rotated
               world +x (front image top -> bottom), columns along the rotated +y (image left -> right); the grid
               size is the extent of the matched cells, at most `n_max` per side
  red_counts   saturated red pixels at disk height around each node (the benchmark's node highlight)

Back-projection uses pixel centres (u + 0.5, v + 0.5): with it the conditioning-video disks of the three Plus demos
sit within 0.5 mm (y) of the expert's TCP at its touches; with integer pixel coordinates they are 2 mm off in y.
Only observations (front RGB-D and its calibration) are read.
"""
from __future__ import annotations

import math

import numpy as np
from PIL import Image
from scipy import ndimage

K_FRONT = np.array([[128.0, 0, 128.0], [0, 128.0, 128.0], [0, 0, 1.0]])
DISK_Z = (0.004, 0.030)     # m: band of the disk blobs (disk tops at 0.0166 m in the Plus demos)
TOP_BAND = 0.0015           # m: the top face of a blob
LAT_TOL = 0.012             # m: a blob within this distance of a lattice node is on the lattice
RED_MIN = 10                # red disk-height pixels for a lit node (Compass1 value, checked on the Plus demos)


def backproject_c(depth_mm, extrinsic, K=None):
    """Per-pixel world coordinates (H, W, 3) from a depth image in millimetres, pixel centres at (u+0.5, v+0.5)."""
    K = K_FRONT if K is None else np.asarray(K, dtype=float)
    d = np.asarray(depth_mm, dtype=np.float64).squeeze() / 1000.0
    h, w = d.shape
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    cam = np.stack([(u - K[0, 2]) / K[0, 0] * d, (v - K[1, 2]) / K[1, 1] * d, d], axis=-1)
    E = np.asarray(extrinsic, dtype=float)
    world = (cam - E[:, 3]) @ E[:, :3]
    world[d <= 0] = np.nan
    return world


def disk_tops(world, zband=DISK_Z, min_px=6):
    """(N, 4) [x, y, top z, pixels] of the raised flat blobs in a back-projected frame."""
    z = np.nan_to_num(world[..., 2], nan=-1.0)
    m = (z > zband[0]) & (z < zband[1])
    lab, n = ndimage.label(m)
    out = []
    for i in range(1, n + 1):
        mm = lab == i
        if mm.sum() < min_px:
            continue
        p = world[mm]
        top = p[p[:, 2] > p[:, 2].max() - TOP_BAND]
        if len(top) < 3:
            top = p[p[:, 2] > p[:, 2].max() - 0.003]
        if len(top) < 3:
            continue
        # a blob much wider than a disk (arm shadow, merged objects) is not a disk
        ext = np.ptp(p[:, :2], axis=0)
        if ext.max() > 0.08:
            continue
        out.append([top[:, 0].mean(), top[:, 1].mean(), p[:, 2].max(), mm.sum()])
    return np.array(out, dtype=float).reshape(-1, 4)


def _cells(P, ang, s, ph):
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    g = (P @ R) / s - ph
    gi = np.round(g).astype(int)
    ok = np.linalg.norm(g - gi, axis=1) * s < LAT_TOL
    return gi, ok


def _window(gi, ok, n_max):
    """Best window of at most n_max x n_max cells: (distinct cells, r0, c0, nr, nc)."""
    cells = gi[ok]
    if len(cells) == 0:
        return None
    rmin, cmin = cells.min(0)
    rmax, cmax = cells.max(0)
    nr, nc = min(rmax - rmin + 1, n_max), min(cmax - cmin + 1, n_max)
    best = None
    for r0 in range(rmin, rmax - nr + 2):
        for c0 in range(cmin, cmax - nc + 2):
            inw = (cells[:, 0] >= r0) & (cells[:, 0] < r0 + nr) & (cells[:, 1] >= c0) & (cells[:, 1] < c0 + nc)
            k = len({tuple(c) for c in cells[inw]})
            if best is None or k > best[0]:
                best = (k, r0, c0, nr, nc)
    return best


def fit_lattice(P, n_max=5, s_range=(0.05, 0.16)):
    """Fit a square lattice to 2-D points (disk centres) and return the grid it spans.

    Returns:
        dict(nodes (nr*nc, 2) row-major, nr, nc, centre, spacing, angle (rad), inliers, outliers, resid (m),
        cells (distinct matched cells)) or None.
    """
    P = np.asarray(P, dtype=float).reshape(-1, P.shape[-1] if np.ndim(P) == 2 else 2)[:, :2]
    if len(P) < 4:
        return None
    cands = []
    for ang in np.radians(np.arange(-45, 45, 0.5)):
        R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        G0 = P @ R
        for s in np.arange(s_range[0], s_range[1], 0.001):
            g = G0 / s
            ph = np.angle(np.exp(2j * np.pi * g).mean(0)) / (2 * np.pi)
            r = g - ph - np.round(g - ph)
            cost = np.minimum(np.linalg.norm(r, axis=1) * s, LAT_TOL).sum()
            cands.append((cost, ang, s, ph))
    cands.sort(key=lambda c: c[0])
    best = None
    for cost, ang, s, ph in cands[:80]:
        gi, ok = _cells(P, ang, s, ph)
        w = _window(gi, ok, n_max)
        if w is None:
            continue
        # matched cells minus half the holes of the window (a 45-deg lattice at s / sqrt(2) also passes through
        # every disk, with an extra blob it can even match more cells, but its window is half empty); then the
        # larger spacing, then the lower cost
        holes = w[3] * w[4] - w[0]
        key = (w[0] - 0.5 * holes, round(s, 3), -cost)
        if best is None or key > best[0]:
            best = (key, ang, s, ph, gi, ok, w)
    if best is None:
        return None
    _, ang, s, ph, gi, ok, (k, r0, c0, nr, nc) = best
    sel = ok & (gi[:, 0] >= r0) & (gi[:, 0] < r0 + nr) & (gi[:, 1] >= c0) & (gi[:, 1] < c0 + nc)
    G = (gi[sel] - [r0, c0]).astype(float) - [(nr - 1) / 2, (nc - 1) / 2]
    if len(G) < 3:
        return None
    A = np.zeros((2 * len(G), 4))
    b = np.zeros(2 * len(G))
    A[0::2] = np.c_[G[:, 0], -G[:, 1], np.ones(len(G)), np.zeros(len(G))]
    A[1::2] = np.c_[G[:, 1], G[:, 0], np.zeros(len(G)), np.ones(len(G))]
    b[0::2], b[1::2] = P[sel, 0], P[sel, 1]
    a_, b_, tx, ty = np.linalg.lstsq(A, b, rcond=None)[0]
    M = np.array([[a_, -b_], [b_, a_]])
    ij = np.array([(i, j) for i in range(nr) for j in range(nc)], dtype=float) - [(nr - 1) / 2, (nc - 1) / 2]
    nodes = ij @ M.T + [tx, ty]
    pred = G @ M.T + [tx, ty]
    return {"nodes": nodes, "nr": int(nr), "nc": int(nc), "centre": np.array([tx, ty]),
            "spacing": float(np.hypot(a_, b_)), "angle": float(np.arctan2(b_, a_)), "inliers": int(sel.sum()),
            "outliers": int(len(P) - sel.sum()), "resid": float(np.linalg.norm(pred - P[sel], axis=1).max()),
            "cells": int(k)}


def fit_frames(frames, n_max=5):
    """Fit the lattice on a few frames (dicts with depth, extrinsic) and keep the fit with the most matched cells.

    Returns:
        (fit, frame index) or (None, None).
    """
    best = (None, None)
    for k, f in frames:
        try:
            w = backproject_c(f["depth"], f["extrinsic"])
            D = disk_tops(w)
            L = fit_lattice(D, n_max=n_max)
        except Exception:
            L = None
        if L is None:
            continue
        L["disk_top_z"] = float(np.median(D[:, 2])) if len(D) else None
        if best[0] is None or (L["cells"], -L["resid"]) > (best[0]["cells"], -best[0]["resid"]):
            best = (L, k)
        if L["cells"] >= n_max * n_max and L["resid"] < 0.004:
            break
    return best


def merge_tops(tops_list, r=0.015):
    """Union of the disk blobs of several frames: blobs within `r` (xy) are one disk; returns (N, 3) [x, y, frames
    seen]. Frames see different disks when the arm occludes some of them."""
    cl = []                       # [sum x, sum y, count]
    for T in tops_list:
        for x, y in np.asarray(T, dtype=float).reshape(-1, 4)[:, :2]:
            for c in cl:
                if math.hypot(c[0] / c[2] - x, c[1] / c[2] - y) < r:
                    c[0] += x
                    c[1] += y
                    c[2] += 1
                    break
            else:
                cl.append([x, y, 1])
    return np.array([[c[0] / c[2], c[1] / c[2], c[2]] for c in cl], dtype=float).reshape(-1, 3)


def fit_union(frames, n_max=5, min_seen=None):
    """Fit the lattice on the union of the disks seen in several frames (dicts with depth, extrinsic).

    A disk must be seen in `min_seen` frames (default: 2 when 4 or more frames are given, else 1).

    Returns:
        (fit, number of merged disks) or (None, 0).
    """
    tops, zs = [], []
    for f in frames:
        try:
            D = disk_tops(backproject_c(f["depth"], f["extrinsic"]))
        except Exception:
            continue
        tops.append(D)
        zs.extend(D[:, 2].tolist())
    if not tops:
        return None, 0
    U = merge_tops(tops)
    need = min_seen if min_seen is not None else (2 if len(tops) >= 4 else 1)
    U = U[U[:, 2] >= need]
    try:
        L = fit_lattice(U[:, :2], n_max=n_max)
    except Exception:
        L = None
    if L is not None:
        L["disk_top_z"] = float(np.median(zs)) if zs else None
        L["frames"] = len(tops)
    return L, len(U)


def red_mask(rgb):
    """Saturated red pixels (the benchmark's node highlight)."""
    hsv = np.array(Image.fromarray(np.ascontiguousarray(rgb)).convert("HSV")).astype(float)
    h, s, v = hsv[..., 0] * 360 / 255, hsv[..., 1] / 255, hsv[..., 2] / 255
    return ((h < 15) | (h > 345)) & (s > 0.5) & (v > 0.25)


def red_counts(rgb, world, nodes_xy, radius=0.026):
    """Red pixels at disk height (z < 0.03 m) within `radius` of each node."""
    near_z = np.nan_to_num(world[..., 2], nan=9.0) < 0.03
    xy = np.nan_to_num(world[..., :2], nan=9.0)
    red = red_mask(rgb) & near_z
    if not red.any():
        return np.zeros(len(nodes_xy), dtype=int)
    pts = xy[red]
    d = np.linalg.norm(pts[:, None, :] - np.asarray(nodes_xy)[None, :, :2], axis=-1)
    return (d < radius).sum(0).astype(int)
