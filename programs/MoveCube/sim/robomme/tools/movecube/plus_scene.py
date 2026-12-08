"""Scene reading for RoboMME-Plus MoveCube from one front RGB-D frame and its calibration (no simulator state).

Objects, by colour and height (measured on the released demonstration frames, work/ana/pix.py):
  cube      saturated red, top face 0.03-0.05 m
  target    purple disk (with white rings) lying on the table
  ball      yellow sphere
  ramp      light blue inclined plate (hue ~200, brighter than the tool handles)
  handles   teal boxes of the hand tools (hook, poke stick, scoop) lying on the table; a grey shaft runs from the
            handle to a salmon head (hook: an L bar, poke: a small ball, scoop: a pan with a grey rim)
  cue       a pivoted stick: dark slate grip raised about 0.11 m above the table, a tan stick, a teal pivot block
            on the stick line, a light-blue tip

`read_scene(rgb, depth_mm, extrinsic)` returns a dict of plain values (JSON-serialisable) with what was found;
missing objects are None. Positions are world-frame metres.
"""
from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage

from perception import backproject

ROBOT_XMIN = -0.50     # pixels behind this x belong to the robot base / arm at reset


def hsv_world(rgb, depth_mm, extrinsic, K=None):
    """Per-pixel hue (deg), saturation, value and world coordinates."""
    hsv = np.array(Image.fromarray(np.asarray(rgb, dtype=np.uint8)).convert("HSV")).astype(np.float64)
    h, s, v = hsv[..., 0] * 360 / 255, hsv[..., 1] / 255, hsv[..., 2] / 255
    W = backproject(depth_mm, extrinsic) if K is None else backproject(depth_mm, extrinsic, K)
    return h, s, v, W


def masks(rgb, depth_mm, extrinsic, K=None):
    """Colour/height masks of the scene parts (boolean images) and the world coordinates."""
    h, s, v, W = hsv_world(rgb, depth_mm, extrinsic, K)
    z = W[..., 2]
    ok = np.isfinite(z) & (W[..., 0] > ROBOT_XMIN - 0.2)
    m = {
        "cube": ok & ((h < 8) | (h > 352)) & (s > 0.8) & (v > 0.25) & (z > 0.005) & (z < 0.30),
        "target": ok & (h > 262) & (h < 305) & (s > 0.25) & (v > 0.45) & (z < 0.03),
        "ball": ok & (h > 36) & (h < 60) & (s > 0.45) & (v > 0.45) & (z > 0.004),
        "ramp": ok & (h > 190) & (h < 215) & (s > 0.2) & (s < 0.65) & (v > 0.58) & (z > 0.002),
        "teal": ok & (h > 170) & (h < 196) & (s > 0.32) & (v > 0.25) & (v < 0.62) & (z > 0.004),
        "grey": ok & (s < 0.16) & (v > 0.45) & (z > 0.003) & (z < 0.06),
        "salmon": ok & (h > 6) & (h < 21) & (s > 0.33) & (s < 0.60) & (v > 0.45) & (z > 0.0025) & (z < 0.06),
        "slate": ok & (h > 190) & (h < 225) & (s > 0.08) & (s < 0.35) & (v > 0.22) & (v < 0.52) & (z > 0.06) & (z < 0.2),
        "tan": ok & (h > 26) & (h < 44) & (s > 0.25) & (s < 0.5) & (v > 0.5) & (z > 0.008) & (z < 0.06),
        "tip": ok & (h > 186) & (h < 200) & (s > 0.45) & (v > 0.5) & (z > 0.005) & (z < 0.06),
        "pivot": ok & (h > 188) & (h < 212) & (s > 0.17) & (s < 0.37) & (v > 0.3) & (v < 0.62) & (z > 0.01) & (z < 0.055),
    }
    return m, W


def _blobs(mask, W, min_px=3):
    lab, n = ndimage.label(mask)
    out = []
    for i in range(1, n + 1):
        sel = lab == i
        if sel.sum() < min_px:
            continue
        P = W[sel]
        P = P[np.isfinite(P).all(1)]
        if len(P) < min_px:
            continue
        out.append({"n": int(sel.sum()), "pts": P, "xy": np.median(P[:, :2], 0), "zmax": float(np.percentile(P[:, 2], 95))})
    return sorted(out, key=lambda b: -b["n"])


def cube_xy(m, W, near=None, radius=0.15):
    """Centre (x, y) and top height of the red cube (top-face pixels), or None."""
    sel = m["cube"]
    P = W[sel]
    if near is not None and len(P):
        P = P[np.linalg.norm(P[:, :2] - np.asarray(near)[:2], axis=1) < radius]
    if len(P) < 4:
        return None
    top = P[P[:, 2] > np.percentile(P[:, 2], 60) - 0.004]
    return np.array([*np.median(top[:, :2], 0), float(np.percentile(P[:, 2], 95))])


CAM_EYE = np.array([0.3, 0.0, 0.4])      # front camera centre (world), from the calibration: -R^T t


def ball_xyz(m, W, near=None, radius=0.2, cam=CAM_EYE):
    b = _blobs(m["ball"], W, 4)
    if near is not None:
        b = [x for x in b if np.linalg.norm(x["xy"] - np.asarray(near)[:2]) < radius]
    if not b:
        return None
    P = b[0]["pts"]
    top = float(np.percentile(P[:, 2], 97))
    r = 0.5 * top if top < 0.07 else 0.021         # a ball on the table: radius from its top
    ray = P - cam
    ray /= np.linalg.norm(ray, axis=1, keepdims=True)
    C = np.median(P + r * ray, 0)                  # visible surface point + r along the viewing ray = centre
    return {"xyz": [float(C[0]), float(C[1]), float(C[2])], "radius": r, "n": b[0]["n"]}


def target_xy(m, W):
    P = W[m["target"]]
    if len(P) < 4:
        return None
    lab = _blobs(m["target"], W, 2)
    c = lab[0]["xy"]
    P = P[np.linalg.norm(P[:, :2] - c, axis=1) < 0.06]
    lo, hi = P[:, :2].min(0), P[:, :2].max(0)
    return ((lo + hi) / 2).tolist()


def fit_ramp(m, W):
    """Plane fit of the ramp: downhill unit vector, grade, toe and top lines, lateral extent."""
    b = _blobs(m["ramp"], W, 60)
    if not b:
        return None
    P = b[0]["pts"]
    P = P[P[:, 2] > 0.004]
    if len(P) < 60:
        return None
    A = np.c_[P[:, 0], P[:, 1], np.ones(len(P))]
    coef, *_ = np.linalg.lstsq(A, P[:, 2], rcond=None)
    for _ in range(2):                               # drop outliers (side faces, edges)
        res = np.abs(A @ coef - P[:, 2])
        keep = res < max(0.004, np.percentile(res, 80))
        coef, *_ = np.linalg.lstsq(A[keep], P[keep, 2], rcond=None)
    g = coef[:2]
    if np.linalg.norm(g) < 0.05:
        return None
    down = -g / np.linalg.norm(g)
    lat = np.array([-down[1], down[0]])
    s = P[:, :2] @ down
    t = P[:, :2] @ lat
    s_top, s_toe = float(np.percentile(s, 1)), float(np.percentile(s, 99))
    t_lo, t_hi = float(np.percentile(t, 2)), float(np.percentile(t, 98))
    tc = (t_lo + t_hi) / 2
    toe = down * s_toe + lat * tc
    top = down * s_top + lat * tc
    return {"down": down.tolist(), "lat": lat.tolist(), "plane": coef.tolist(), "grade_deg": float(np.degrees(np.arctan(np.linalg.norm(g)))),
            "toe_xy": toe.tolist(), "top_xy": top.tolist(), "length_xy": s_toe - s_top, "width": t_hi - t_lo,
            "top_z": float(coef @ [top[0], top[1], 1.0]), "n": len(P)}


def ramp_z(ramp, xy):
    """Ramp surface height at (x, y) from the plane fit (no clipping)."""
    c = ramp["plane"]
    return float(c[0] * xy[0] + c[1] * xy[1] + c[2])


def _coverage(Pmask, a, b, width=0.009):
    """Fraction of the segment a->b (xy) covered by mask points within `width` of it (2 cm bins)."""
    d = b - a
    L = float(np.linalg.norm(d))
    if L < 0.04 or not len(Pmask):
        return 0.0
    d = d / L
    rel = Pmask[:, :2] - a
    al, ac = rel @ d, rel @ np.array([-d[1], d[0]])
    on = (np.abs(ac) < width) & (al > 0.03) & (al < L - 0.01)
    bins = np.arange(0.03, L - 0.01, 0.02)
    if len(bins) == 0:
        return 0.0
    hit = np.zeros(len(bins), bool)
    idx = np.clip(((al[on] - 0.03) / 0.02).astype(int), 0, len(bins) - 1)
    hit[idx] = True
    return float(hit.mean())


def tools(m, W):
    """Hand tools: each teal handle on the table joined by a grey shaft to a salmon head.

    For every handle the head is the salmon blob whose straight connection to the handle is best covered by
    shaft (grey) pixels. The shaft direction runs from the handle centre to the head's nearest point.
    """
    out = []
    G = W[m["grey"]]
    heads = _blobs(m["salmon"], W, 3)
    for b in _blobs(m["teal"], W, 8):
        if b["zmax"] > 0.05:
            continue
        c = b["xy"]
        best = None
        for hb in heads:
            H = hb["pts"][:, :2]
            dist = np.linalg.norm(H - c, axis=1)
            if dist.min() > 0.45 or dist.min() < 0.06:
                continue
            # the shaft joins the head somewhere along it (an L-shaped hook joins at one end of its bar): the joint
            # is the head point whose straight line from the handle is best covered by shaft pixels (nearest on ties)
            order = np.argsort(dist)
            cand = H[order[:: max(1, len(order) // 40)]]
            covs = [(_coverage(G, c, q), -float(np.linalg.norm(q - c)), k) for k, q in enumerate(cand)]
            cov, _, k = max(covs)
            near = cand[k]
            if best is None or cov > best[0]:
                best = (cov, hb, near)
        if best is None or best[0] < 0.5:
            continue
        cov, hb, near = best
        d = (near - c) / np.linalg.norm(near - c)
        lat = np.array([-d[1], d[0]])
        rel = hb["pts"][:, :2] - c
        al, ac = rel @ d, rel @ lat
        head = {"n": hb["n"], "centre": [*np.median(hb["pts"][:, :2], 0).tolist(), float(np.median(hb["pts"][:, 2]))],
                "along": [float(al.min()), float(al.max())], "across": [float(ac.min()), float(ac.max())],
                "zmax": hb["zmax"]}
        out.append({"handle_xy": c.tolist(), "handle_top": b["zmax"], "handle_px": b["n"], "dir": d.tolist(),
                    "yaw_deg": float(np.degrees(np.arctan2(d[1], d[0]))), "shaft_len": float(np.linalg.norm(near - c)),
                    "shaft_cover": cov, "tip_xy": (c + d * al.max()).tolist(), "head": head, "kind_guess": classify_head(head)})
    return out


def classify_head(head):
    """Mechanical guess of the tool from its head: poke (small round), hook (bar across the shaft), scoop (pan)."""
    if head is None:
        return "unknown"
    la = head["along"][1] - head["along"][0]
    wa = head["across"][1] - head["across"][0]
    if la < 0.04 and wa < 0.04:
        return "poke"
    if wa > 1.4 * la:
        return "hook"
    if la > 0.035 and wa > 0.035:
        return "scoop"
    return "unknown"


def stick_line(m, W, centre_xy, toward_xy, radius=0.45):
    """The cue stick as a line from its tan pixels near `centre_xy`: (point, unit direction toward `toward_xy`, n)."""
    T = W[m["tan"]]
    if len(T) < 15:
        return None
    q = T[:, :2]
    q = q[np.linalg.norm(q - np.asarray(centre_xy)[:2], axis=1) < radius]
    if len(q) < 15:
        return None
    mu = q.mean(0)
    _, sv, vt = np.linalg.svd(q - mu, full_matrices=False)
    d = vt[0] / np.linalg.norm(vt[0])
    if (np.asarray(toward_xy)[:2] - mu) @ d < 0:
        d = -d
    a = (q - mu) @ d
    return {"point": mu, "dir": d, "n": len(q), "spread": float(sv[1] / np.sqrt(len(q))),
            "far": (mu + d * float(np.percentile(a, 99))).tolist()}


def cue(m, W):
    """The pivoted cue: raised slate grip, tan stick, pivot block on the stick line and tip."""
    g = [b for b in _blobs(m["slate"], W, 6) if b["xy"][0] > ROBOT_XMIN]
    if not g:
        return None
    grip = g[0]
    gc = grip["xy"]
    T = W[m["tan"]]
    if len(T) < 8:
        return None
    # stick direction: tan pixels as a line, oriented away from the grip
    q = T[:, :2]
    near = np.linalg.norm(q - gc, axis=1) < 0.45
    q = q[near]
    if len(q) < 8:
        return None
    mu = q.mean(0)
    _, _, vt = np.linalg.svd(q - mu, full_matrices=False)
    d = vt[0] / np.linalg.norm(vt[0])
    if (mu - gc) @ d < 0:
        d = -d
    lat = np.array([-d[1], d[0]])
    # the stick line passes through the stick pixels; the grip lies behind it
    off = float(np.median((q - gc) @ lat))
    a = (q - gc) @ d
    tip_far = gc + d * float(np.percentile(a, 99)) + lat * off
    # pivot: the low blue-grey block on the stick line next to the grip
    Tl = W[m["pivot"]]
    pivot = None
    if len(Tl):
        rel = Tl[:, :2] - gc
        al, ac = rel @ d, rel @ lat
        sel = (np.abs(ac - off) < 0.04) & (al > -0.06) & (al < 0.20)
        if sel.sum() >= 4:
            pivot = [*np.median(Tl[sel, :2], 0).tolist(), float(np.percentile(Tl[sel, 2], 95))]
    tp = W[m["tip"]]
    tip = None
    if len(tp):
        rel = tp[:, :2] - gc
        al, ac = rel @ d, rel @ lat
        sel = (np.abs(ac - off) < 0.03) & (al > 0.1)
        if sel.sum() >= 2:
            tip = np.median(tp[sel, :2], 0).tolist()
    return {"grip_xy": gc.tolist(), "grip_top": grip["zmax"], "grip_px": grip["n"], "dir": d.tolist(),
            "yaw_deg": float(np.degrees(np.arctan2(d[1], d[0]))), "line_offset": off, "pivot": pivot,
            "tip_xy": tip if tip is not None else tip_far.tolist()}


def read_scene(rgb, depth_mm, extrinsic, K=None):
    """Read every MoveCube-Plus object from one front RGB-D frame."""
    m, W = masks(rgb, depth_mm, extrinsic, K)
    c = cube_xy(m, W)
    out = {"cube": None if c is None else c.tolist(), "target": target_xy(m, W), "ball": ball_xyz(m, W),
           "ramp": fit_ramp(m, W), "tools": tools(m, W), "cue": cue(m, W)}
    return out
