#!/usr/bin/env python3
"""InsertPeg Plus run-time geometry from RGB-D: the box (top face), the hole (seen from the wrist camera), the peg in
the hand. Depth only (robust to coloured or bright light); no simulator state.

Plus pattern (3 released demos, work/ana/demo_hole.py): the box stays where the video shows it, but the hole is NOT
where the video inserted: its height and lateral position inside the box differ between the conditioning video and
the execution (easy: video hole across -7 mm / floor 49.6 mm, execution -17.6 mm / 42.2 mm; medium +7 / 40.5 vs
+1.7 / 31.6; hard -7.3 / 51.3 vs +0.5 / 45.8). The hole must be measured at run time. From above and outside the box
the wrist camera sees into the hole entrance (its floor and side walls).

  box_top(depth, E, K)            -> {"centre", "axis" (unit xy, long side = hole axis), "half" (along, across),
                                      "top_z", "n"} or None
  hole(depth, E, K, box, side_u)  -> {"across" (centre, m, box frame), "width", "floor_z", "z" (centre height),
                                      "n", "lo", "hi"} or None
  peg_in_hand(depth, E, K, tcp, yaw) -> {"dyaw" (deg, peg axis minus hand x, mod 180), "lateral" (m), "n"} or None

Box frame: origin at the top-face centre (xy), `axis` = a (hole axis, +y component), n = (-a_y, a_x) = across.
"""
from __future__ import annotations

import numpy as np

from perception import K_DEFAULT, backproject


def _world(depth, E, K):
    d = np.asarray(depth, dtype=np.float32)
    d = d.reshape(d.shape[:2])
    return backproject(d, np.asarray(E, dtype=float), K_DEFAULT if K is None else np.asarray(K, dtype=float))


def _rect(pts, step=0.25):
    """Minimum-area rectangle of 2-D points: (angle deg, extents (2,), centre (2,), rotation R)."""
    best = None
    for deg in np.arange(0.0, 90.0, 1.0):
        t = np.radians(deg)
        R = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
        q = pts @ R.T
        a = np.prod(q.max(0) - q.min(0))
        if best is None or a < best[0]:
            best = (a, deg)
    lo = best[1]
    for deg in np.arange(lo - 1.0, lo + 1.0 + 1e-9, step):
        t = np.radians(deg)
        R = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
        q = pts @ R.T
        # robust extents (1st / 99th percentiles) against stray edge pixels
        mn, mx = np.percentile(q, 1, axis=0), np.percentile(q, 99, axis=0)
        a = np.prod(mx - mn)
        if a < best[0] or deg == lo - 1.0:
            best = (a, deg, mx - mn, R.T @ ((mx + mn) / 2), R)
    return best[1], best[2], best[3], best[4]


def box_top(depth, E, K=None, near=None, radius=0.25, z_band=(0.05, 0.16)):
    """The box's top face: the largest flat raised patch on the table (depth only).

    Args:
        near: optional xy (m) the box is expected near (e.g. from the region table); patches farther than `radius`
            are ignored.
    """
    from scipy import ndimage
    w = _world(depth, E, K)
    z = w[..., 2]
    m = np.isfinite(z) & (z > z_band[0]) & (z < z_band[1]) & (w[..., 0] > -0.45) & (w[..., 0] < 0.35) \
        & (np.abs(w[..., 1]) < 0.45)
    if near is not None:
        m &= np.linalg.norm(w[..., :2] - np.asarray(near)[:2], axis=-1) < radius
    lab, n = ndimage.label(m)
    best = None
    for k in range(1, n + 1):
        sel = lab == k
        if sel.sum() < 30:
            continue
        zz = z[sel]
        top = float(np.percentile(zz, 90))
        flat = sel & (np.abs(z - top) < 0.006)
        pts = w[flat][:, :2]
        if len(pts) < 30:
            continue
        ext = np.ptp(pts, axis=0)
        if max(ext) > 0.25:              # not a box (an arm link, a long patch)
            continue
        if best is None or len(pts) > best[1]:
            best = (pts, len(pts), top)
    if best is None:
        return None
    pts, npts, top = best
    deg, ext, c, R = _rect(pts)
    e1, e2 = R[0], R[1]
    if ext[0] > 1.1 * ext[1]:
        ax, half = e1, (ext[0] / 2, ext[1] / 2)
    elif ext[1] > 1.1 * ext[0]:
        ax, half = e2, (ext[1] / 2, ext[0] / 2)
    else:                                # square top: the edge nearest world y (original rule)
        ax = e1 if abs(e1[1]) > abs(e2[1]) else e2
        half = (ext[0] / 2, ext[1] / 2) if ax is e1 else (ext[1] / 2, ext[0] / 2)
    ax = ax if ax[1] > 0 else -ax
    return {"centre": c.tolist(), "axis": ax.tolist(), "half": [float(half[0]), float(half[1])], "top_z": top,
            "n": int(npts), "angle_from_y": float(np.degrees(np.arctan2(ax[0], ax[1])))}


def box_frame(box, p):
    """(along, across) of xy point(s) p in the box frame."""
    a = np.asarray(box["axis"], dtype=float)
    nrm = np.array([-a[1], a[0]])
    rel = np.asarray(p, dtype=float)[..., :2] - np.asarray(box["centre"], dtype=float)
    return rel @ a, rel @ nrm


def hole(depth, E, K, box, side=None, margin=0.003):
    """The hole entrance seen from outside the box: depth points inside the box's footprint and below its top face
    (the floor and side walls of the hole). Returns the across centre and width (box frame), the floor height and
    the centre height (floor + width / 2, square hole), or None with fewer than 15 points.

    Args:
        side: +1 / -1 to keep only points on that half of the box along the axis (the entrance the camera looks
            into), or None for both.
    """
    w = _world(depth, E, K)
    z = w[..., 2]
    al, ac = box_frame(box, w)
    hl, hw = box["half"]
    m = np.isfinite(z) & (np.abs(al) < hl - margin) & (np.abs(ac) < hw + 0.002) & (z > 0.002) & (z < box["top_z"] - margin)
    if side is not None:
        m &= side * al > 0
    if m.sum() < 15:
        return None
    c, zz = ac[m], z[m]
    lo, hi = np.percentile(c, 3), np.percentile(c, 97)
    width = float(hi - lo)
    # floor: the dominant low surface (points within 4 mm of the 15th height percentile)
    z15 = np.percentile(zz, 15)
    floor = float(np.median(zz[zz < z15 + 0.004]))
    return {"across": float((lo + hi) / 2), "width": width, "floor_z": floor, "z": floor + width / 2,
            "n": int(m.sum()), "lo": float(lo), "hi": float(hi), "across_median": float(np.median(c)),
            "along_median": float(np.median(al[m]))}


def peg_in_hand(depth, E, K, tcp, yaw, reach=(0.035, 0.10), lateral=0.025):
    """Direction of the held peg in the hand from the wrist depth: points at peg height (TCP z -2..+2.5 cm) that lie
    3.5-10 cm from the TCP along the hand x axis (either side) and within 2.5 cm of it across. Returns the peg axis
    minus hand x (deg, mod 180), the lateral offset of the peg line at the TCP (m), the side of the hand on which the
    longer part lies (+1 / -1), or None."""
    w = _world(depth, E, K)
    p = np.asarray(tcp, dtype=float)
    hx = np.array([np.cos(yaw), np.sin(yaw)])
    hy = np.array([-hx[1], hx[0]])
    rel = w[..., :2] - p[:2]
    a, c = rel @ hx, rel @ hy
    dz = w[..., 2] - p[2]
    m = np.isfinite(dz) & (dz > -0.02) & (dz < 0.025) & (np.abs(a) > reach[0]) & (np.abs(a) < reach[1]) & (np.abs(c) < lateral)
    if m.sum() < 12:
        return None
    A, C = a[m], c[m]
    side = 1.0 if np.sum(A > 0) >= np.sum(A < 0) else -1.0
    keep = (A * side) > 0
    A, C = A[keep], C[keep]
    if len(A) < 10 or np.ptp(A) < 0.02:
        return None
    k, b = np.polyfit(A, C, 1)
    return {"dyaw": float(np.degrees(np.arctan(k))), "lateral": float(b), "n": int(len(A)), "side": side,
            "length_seen": float(np.ptp(A))}


def hole_face(depth, E, K, box, side, band=0.002, gap_min=0.008, width=(0.014, 0.030)):
    """The hole as a gap in the box's entrance face (depth points on the face plane on the `side` of the box).

    Rows of the face (2 mm bands in z) whose widest internal gap (bounded by face points on both sides) is
    14-30 mm wide give the hole's lateral edges; the lowest face point above the gap rows over the gap gives its top
    edge. A square hole: centre height = top edge - width / 2. Occlusion by the held peg can hide the face below or
    beside the hole; such regions are open to one side and are not internal gaps.

    Returns {"across", "width", "top", "z", "bottom" (None if hidden), "rows", "n"} or None.
    """
    w = _world(depth, E, K)
    z = w[..., 2]
    al, ac = box_frame(box, w)
    hl, hw = box["half"]
    m = np.isfinite(z) & (np.abs(side * al - hl) < 0.004) & (np.abs(ac) < hw + 0.003) & (z > 0.003) \
        & (z < box["top_z"] - 0.002)
    if m.sum() < 40:
        return None
    C, Z = ac[m], z[m]
    rows = []
    for z0 in np.arange(0.004, box["top_z"] - 0.004, band):
        s = np.sort(C[(Z >= z0) & (Z < z0 + band)])
        if len(s) < 4:
            continue
        d = np.diff(s)
        k = int(np.argmax(d))
        if d[k] < gap_min:
            continue
        lo, hi = s[k], s[k + 1]
        if width[0] <= hi - lo <= width[1]:
            rows.append((z0, lo, hi))
    if len(rows) < 3:
        return None
    cen = np.array([(r[1] + r[2]) / 2 for r in rows])
    med = np.median(cen)
    rows = [r for r, c in zip(rows, cen) if abs(c - med) < 0.004]
    if len(rows) < 3:
        return None
    lo = float(np.median([r[1] for r in rows]))
    hi = float(np.median([r[2] for r in rows]))
    wd = hi - lo
    c = (lo + hi) / 2
    inner = (C > lo + 0.002) & (C < hi - 0.002)
    ztop_rows = max(r[0] for r in rows) + band
    zbot_rows = min(r[0] for r in rows)
    above = Z[inner & (Z >= ztop_rows - band)]
    top = float(np.min(above)) if len(above) else float(ztop_rows)
    below = Z[inner & (Z < zbot_rows + band)]
    bottom = float(np.max(below)) if len(below) else None
    zc = top - wd / 2
    return {"across": float(c), "width": float(wd), "top": top, "bottom": bottom, "z": float(zc), "rows": len(rows),
            "n": int(m.sum()), "z_from_bottom": None if bottom is None else float(bottom + wd / 2)}


def pegs(depth, E, K=None, z_band=(0.006, 0.032), length=(0.06, 0.14)):
    """Lying pegs from depth: connected peg-height patches that are elongated. Returns a list of
    {"centre", "axis" (unit xy), "length", "ends" ([xy, xy] at +-length/4 along the axis: the two half centres), "n"}."""
    from scipy import ndimage
    w = _world(depth, E, K)
    z = w[..., 2]
    m = np.isfinite(z) & (z > z_band[0]) & (z < z_band[1]) & (w[..., 0] > -0.45) & (w[..., 0] < 0.30) \
        & (np.abs(w[..., 1]) < 0.40)
    lab, n = ndimage.label(m)
    out = []
    for k in range(1, n + 1):
        pts = w[lab == k][:, :2]
        if len(pts) < 8:
            continue
        c = pts.mean(0)
        _, s, vt = np.linalg.svd(pts - c, full_matrices=False)
        ax = vt[0]
        q = (pts - c) @ ax
        L = float(np.percentile(q, 98) - np.percentile(q, 2))
        if not (length[0] <= L <= length[1]):
            continue
        mid = (np.percentile(q, 98) + np.percentile(q, 2)) / 2
        cc = c + ax * mid
        out.append({"centre": cc.tolist(), "axis": ax.tolist(), "length": L,
                    "ends": [(cc + ax * L / 4).tolist(), (cc - ax * L / 4).tolist()], "n": int(len(pts))})
    return out


def peg_held(depth, E, K, tcp, yaw, sigma, reach=(-0.045, 0.095), fingers=0.013, lateral=0.015, band=0.0025):
    """The held peg from a depth image: its top face, as seen from above, on both sides of the fingers (the wrist
    camera sits 4.65 cm along hand +x: it sees the insert half when the insert end is on hand +x, else only the
    grasp half). Coordinates: a along hand x * sigma (m from the TCP, insert side positive), c along the matching
    hand y. Fits the top height z(a) = z0 + kz * a (relative to the TCP height) and the centre line
    c(a) = c0 + kc * a, from points with fingers < |a| and reach[0] < a < reach[1].

    Returns {"z0", "kz", "c0", "kc", "n", "a_max" (furthest top-face point on the insert side, m), "a_min"} or None."""
    w = _world(depth, E, K)
    p = np.asarray(tcp, dtype=float)
    hx = np.array([np.cos(yaw), np.sin(yaw)]) * float(sigma)
    hy = np.array([-hx[1], hx[0]])
    rel = w[..., :2] - p[:2]
    a, c = rel @ hx, rel @ hy
    dz = w[..., 2] - p[2]
    m = np.isfinite(dz) & (dz > -0.02) & (dz < 0.02) & (a > reach[0]) & (a < reach[1]) & (np.abs(a) > fingers) \
        & (np.abs(c) < lateral)
    if m.sum() < 15:
        return None
    A, C, Z = a[m], c[m], dz[m]
    top = np.percentile(Z, 90)
    t = Z > top - band
    A, C, Z = A[t], C[t], Z[t]
    if len(A) < 12 or np.ptp(A) < 0.012:
        return None
    kz, z0 = np.polyfit(A, Z, 1)
    # centre line from the lateral extents of the top face in 4 mm bins along the peg
    bins = np.arange(A.min(), A.max() + 1e-9, 0.004)
    xs, ys = [], []
    for b0 in bins:
        q = (A >= b0) & (A < b0 + 0.004)
        if q.sum() >= 3:
            xs.append(float(np.mean(A[q])))
            ys.append(float((np.min(C[q]) + np.max(C[q])) / 2))
    if len(xs) < 4:
        return None
    kc, c0 = np.polyfit(xs, ys, 1)
    return {"z0": float(z0), "kz": float(kz), "c0": float(c0), "kc": float(kc), "n": int(len(A)),
            "a_max": float(A.max()), "a_min": float(A.min())}
