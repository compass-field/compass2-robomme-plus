"""Perception, color binding, multi-view fused container tracking, and high-effort VLM verification for VideoUnmaskSwap."""
from __future__ import annotations

import base64
import colorsys
import hashlib
import io
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from tasks import plus_geo as pg

# ---------------------------------------------------------------------------------------------------------
# Color canonicalization & HSV classification
# ---------------------------------------------------------------------------------------------------------
COLOR_ALIASES = {
    "red": "red", "crimson": "red", "maroon": "red", "scarlet": "red",
    "orange": "orange", "amber": "orange",
    "yellow": "yellow", "gold": "yellow", "lime": "green",
    "green": "green", "emerald": "green",
    "cyan": "cyan", "teal": "cyan", "aqua": "cyan", "turquoise": "cyan", "light blue": "cyan",
    "blue": "blue", "navy": "blue", "indigo": "blue",
    "purple": "purple", "violet": "purple", "magenta": "purple", "lavender": "purple",
    "pink": "pink", "rose": "pink",
    "white": "white", "silver": "white",
    "gray": "gray", "grey": "gray",
    "black": "black", "dark": "black", "charcoal": "black",
    "brown": "brown", "tan": "brown",
}

KNOWN_COLORS = tuple(sorted(set(COLOR_ALIASES.values())))

COMPLEX_INSTRUCTION_WORDS = (
    "except", "not ", "other than", "instead", "twice", "three times", "leftmost", "rightmost",
    "closest", "farthest", "tallest", "largest", "smallest", "empty", "neither", "skip",
    "reverse", "backwards", "same color", "remaining",
)


def canon_color(name: str) -> str:
    s = (name or "").strip().lower()
    return COLOR_ALIASES.get(s, s)


def classify_rgb_fine(rgb) -> tuple[str, float, dict]:
    """Classify an RGB triplet (0..255) into a fine color name with confidence margin [0..1]."""
    r, g, b = [float(np.clip(c, 0, 255)) / 255.0 for c in rgb[:3]]
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    h_deg = h * 360.0
    info = {"h": round(h_deg, 1), "s": round(s, 3), "v": round(v, 3), "rgb": [int(round(c)) for c in rgb[:3]]}

    # Achromatic check
    if v < 0.28 and (s < 0.35 or v < 0.16):
        margin = min(1.0, (0.28 - v) / 0.18)
        return "black", float(max(0.1, margin)), info
    if s < 0.22:
        if v >= 0.72:
            margin = min(1.0, (0.22 - s) / 0.15, (v - 0.72) / 0.15)
            return "white", float(max(0.1, margin)), info
        if v <= 0.34:
            return "black", 0.45, info
        margin = min(1.0, (0.22 - s) / 0.15, min(v - 0.34, 0.72 - v) / 0.15)
        return "gray", float(max(0.1, margin)), info

    # Brown: low-to-mid value orange/reddish
    if 10.0 <= h_deg < 45.0 and v < 0.52 and s > 0.25:
        return "brown", float(min(1.0, (0.52 - v) / 0.18)), info

    # Pink: high value, moderate saturation in red/magenta hue
    if (h_deg >= 315.0 or h_deg < 12.0) and v > 0.65 and s < 0.62:
        return "pink", float(min(1.0, (0.62 - s) / 0.25)), info

    # Chromatic hue sectors (ordered around 0..360)
    sectors = [
        ("red", 0.0, 14.0),
        ("orange", 14.0, 46.0),
        ("yellow", 46.0, 74.0),
        ("green", 74.0, 165.0),
        ("cyan", 165.0, 205.0),
        ("blue", 205.0, 258.0),
        ("purple", 258.0, 322.0),
        ("pink", 322.0, 338.0),
        ("red", 338.0, 360.0),
    ]
    for cname, lo, hi in sectors:
        if lo <= h_deg < hi or (hi == 360.0 and h_deg >= lo):
            # distance to nearest boundary in degrees
            d_lo = h_deg - lo if lo > 0 else min(h_deg + (360.0 - 338.0), 360.0)
            d_hi = hi - h_deg if hi < 360.0 else (14.0 + 360.0 - h_deg)
            edge_deg = min(d_lo, d_hi)
            sat_m = min(1.0, (s - 0.22) / 0.25)
            hue_m = min(1.0, edge_deg / 12.0)
            return cname, float(max(0.05, min(sat_m, hue_m))), info
    return "gray", 0.1, info



CANON_HUE = {
    "red": 0.0, "orange": 28.0, "yellow": 58.0, "green": 120.0,
    "cyan": 185.0, "blue": 235.0, "purple": 285.0, "pink": 330.0,
}


def pick_best_cube_for_color(cubes_subset: list[CubeDetection], color: str) -> CubeDetection:
    """Choose the single cube in `cubes_subset` that best matches canonical `color` (using white-balanced RGB)."""
    c = canon_color(color)
    def score(cb: CubeDetection):
        rgb = cb.rgb_wb if cb.rgb_wb else cb.rgb_raw
        r, g, b = [float(np.clip(x, 0, 255)) / 255.0 for x in rgb[:3]]
        h, s, v = colorsys.rgb_to_hsv(r, g, b)
        h_deg = h * 360.0
        if c == "white":
            return (1.0 - s) * 2.0 + v
        if c == "black":
            return -v * 2.0 - s * 0.5
        if c == "gray":
            return (1.0 - s) * 2.0 - abs(v - 0.5)
        if c in CANON_HUE:
            dh = abs((h_deg - CANON_HUE[c] + 180.0) % 360.0 - 180.0)
            # Prefer close hue and strong saturation
            return -dh / 30.0 + s * 1.5
        return cb.color_margin
    return max(cubes_subset, key=score)

# ---------------------------------------------------------------------------------------------------------
# Instruction parsing
# ---------------------------------------------------------------------------------------------------------
@dataclass
class PickGroup:
    color: str
    pick_all: bool = False
    raw: str = ""
    cube_ids: list[int] = field(default_factory=list)


def parse_instruction(instruction: str) -> tuple[list[PickGroup], bool, list[str]]:
    """Deterministically parse VideoUnmaskSwap instruction into ordered PickGroups.

    Returns:
        (groups, uncertain, reasons)
    """
    text = (instruction or "").strip()
    low = text.lower()
    reasons = []
    uncertain = False

    if not text:
        return [], True, ["empty instruction"]

    for w in COMPLEX_INSTRUCTION_WORDS:
        if w in low:
            uncertain = True
            reasons.append(f"complex phrase {w!r}")

    # Strip leading "watch the video carefully, then"
    body = re.sub(r"^\s*watch\s+the\s+video\s+carefully\s*,?\s*(then\s+)?", "", low).strip()
    # Split clauses on sequence connectors
    parts = re.split(r"\s*(?:,\s*followed\s+by\s+|,\s*and\s+finally\s+|,\s*finally\s+|,\s*then\s+|\s+then\s+|,\s*after\s+that\s+|;\s*)", body)
    parts = [p.strip(" .") for p in parts if p.strip(" .")]

    # Color token regex (longest first)
    color_keys = sorted(COLOR_ALIASES.keys(), key=len, reverse=True)
    col_pat = r"\b(" + "|".join(re.escape(c) for c in color_keys) + r")\b"

    groups: list[PickGroup] = []
    for cl in parts:
        # ignore pure put-down clauses if ever stated explicitly
        if re.match(r"^(put\s+down|place\s+down|release)\b", cl) and "pick" not in cl and "hiding" not in cl:
            continue
        matches = re.findall(col_pat, cl)
        if not matches:
            uncertain = True
            reasons.append(f"no color in clause {cl!r}")
            continue
        if len(set(canon_color(m) for m in matches)) > 1:
            uncertain = True
            reasons.append(f"multiple colors in clause {cl!r}")
        col = canon_color(matches[0])
        pick_all = bool(re.search(r"\b(all|every|both|each)\b", cl)) or bool(re.search(r"\bcontainers\b|\bcubes\b", cl))
        groups.append(PickGroup(color=col, pick_all=pick_all, raw=cl))

    if not groups:
        uncertain = True
        reasons.append("no pick groups parsed")
    return groups, uncertain, reasons


# ---------------------------------------------------------------------------------------------------------
# Fast fused front+wrist height-grid container detection
# ---------------------------------------------------------------------------------------------------------
def backproject_fast(depth_mm, extrinsic, K=None):
    d = np.asarray(depth_mm, dtype=np.float32).squeeze()
    if d.ndim != 2 or d.size == 0:
        return np.zeros((0, 3), dtype=np.float32)
    z = d * 0.001 if float(np.nanmax(d)) > 20.0 else d
    H, W = z.shape
    if K is None:
        fx = fy = W * 0.5
        cx = cy = W * 0.5
    else:
        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    valid = np.isfinite(z) & (z > 0.04) & (z < 2.5)
    v, u = np.nonzero(valid)
    if len(v) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    zv = z[v, u]
    Pc = np.empty((len(zv), 3), dtype=np.float32)
    Pc[:, 0] = (u - cx) * zv / fx
    Pc[:, 1] = (v - cy) * zv / fy
    Pc[:, 2] = zv
    R = np.asarray(extrinsic[:3, :3], dtype=np.float32)
    t = np.asarray(extrinsic[:3, 3], dtype=np.float32)
    return (Pc - t) @ R


def build_height_grid(front_d, front_ext, wrist_d, wrist_ext, K_f=None, K_w=None,
                      table_z=0.0, h_lo=0.014, h_hi=0.105,
                      tall_boxes=(), robot_xy_mask=None, cell=0.004,
                      x_range=(-0.40, 0.34), y_range=(-0.40, 0.40)):
    nx = int(round((x_range[1] - x_range[0]) / cell))
    ny = int(round((y_range[1] - y_range[0]) / cell))
    hmap = np.full((nx, ny), -1.0, dtype=np.float32)
    pts_list = []
    if front_d is not None and front_ext is not None:
        pts_list.append(backproject_fast(front_d, front_ext, K_f))
    if wrist_d is not None and wrist_ext is not None:
        pts_list.append(backproject_fast(wrist_d, wrist_ext, K_w))
    if not pts_list:
        return hmap
    P = np.concatenate(pts_list, axis=0)
    if len(P) == 0:
        return hmap
    h = P[:, 2] - float(table_z)
    m = ((P[:, 0] >= x_range[0]) & (P[:, 0] < x_range[1]) &
         (P[:, 1] >= y_range[0]) & (P[:, 1] < y_range[1]) &
         (h >= h_lo) & (h <= h_hi))
    if np.any(m):
        ix = ((P[m, 0] - x_range[0]) / cell).astype(np.int32)
        iy = ((P[m, 1] - y_range[0]) / cell).astype(np.int32)
        np.maximum.at(hmap, (ix, iy), h[m])
    gx = x_range[0] + (np.arange(nx) + 0.5) * cell
    gy = y_range[0] + (np.arange(ny) + 0.5) * cell
    for (tx, ty, rad) in tall_boxes:
        hmap[(gx[:, None] - tx) ** 2 + (gy[None, :] - ty) ** 2 <= rad * rad] = -1.0
    if robot_xy_mask is not None:
        rx, ry, rrad = robot_xy_mask
        hmap[(gx[:, None] - rx) ** 2 + (gy[None, :] - ry) ** 2 <= rrad * rrad] = -1.0
    return hmap


def extract_dets_from_grid(hmap, h_lo=0.042, single_area=200.0, preds=None, cell=0.004,
                           x_range=(-0.40, 0.34), y_range=(-0.40, 0.40), min_cells=25):
    """Extract container (x, y, area_cells, top_z) detections, splitting touching blobs using track predictions or EDT."""
    bw = ndimage.binary_closing(hmap >= h_lo, iterations=1)
    lbl, ncomp = ndimage.label(bw)
    dets = []
    for cid in range(1, ncomp + 1):
        xs, ys = np.nonzero(lbl == cid)
        area = len(xs)
        if area < min_cells:
            continue
        wx = x_range[0] + (xs + 0.5) * cell
        wy = y_range[0] + (ys + 0.5) * cell
        span = float(max(wx.max() - wx.min(), wy.max() - wy.min()))
        inside_preds = []
        if preds is not None and len(preds) > 0:
            for p in preds:
                if float(np.min(np.hypot(wx - p[0], wy - p[1]))) < 0.032:
                    inside_preds.append(p)
        need_split = (area > single_area * 1.45) or (span > 0.098) or (len(inside_preds) >= 2 and area > single_area * 1.15)
        if need_split:
            k_target = max(2, len(inside_preds)) if len(inside_preds) >= 2 else max(2, int(round(area / max(single_area, 50.0))))
            pts = np.stack([wx, wy], axis=-1)
            if len(inside_preds) >= 2:
                centers = np.array(inside_preds, dtype=float)
            else:
                comp_mask = (lbl == cid)
                dist = ndimage.distance_transform_edt(comp_mask)
                loc = (dist == ndimage.maximum_filter(dist, size=11)) & (dist >= 2.5)
                px, py = np.nonzero(loc)
                if len(px) >= 2:
                    order = np.argsort(-dist[px, py])[:k_target]
                    centers = np.stack([x_range[0] + (px[order] + 0.5) * cell,
                                        y_range[0] + (py[order] + 0.5) * cell], axis=-1)
                else:
                    c0 = pts.mean(axis=0)
                    _, _, vt = np.linalg.svd(pts - c0, full_matrices=False)
                    d0 = vt[0] * (span * 0.25)
                    centers = np.array([c0 - d0, c0 + d0])
            for _ in range(6):
                dm = np.linalg.norm(pts[:, None, :] - centers[None, :, :], axis=-1)
                assign = np.argmin(dm, axis=1)
                for j in range(len(centers)):
                    sel = assign == j
                    if sel.sum() >= 15:
                        centers[j] = pts[sel].mean(axis=0)
            dm = np.linalg.norm(pts[:, None, :] - centers[None, :, :], axis=-1)
            assign = np.argmin(dm, axis=1)
            for j in range(len(centers)):
                sel = assign == j
                if sel.sum() >= max(18, min_cells - 5):
                    top_z = float(np.percentile(hmap[xs[sel], ys[sel]], 90))
                    dets.append((float(pts[sel, 0].mean()), float(pts[sel, 1].mean()), int(sel.sum()), top_z))
            continue
        top_z = float(np.percentile(hmap[xs, ys], 90))
        dets.append((float(wx.mean()), float(wy.mean()), area, top_z))
    return dets



def wrap_pi2(ang: float) -> float:
    """Wrap orientation angle into [-pi/4, +pi/4] (4-fold symmetry of square container)."""
    import math
    return (ang + math.pi / 4.0) % (math.pi / 2.0) - math.pi / 4.0


def fit_top_face_obb(depth_mm, extrinsic, K, approx_xy, cont_top: float = 0.072, table_z: float = 0.0):
    """Fit min-area 2D oriented bounding box to a container's flat top face from overhead depth.

    Returns (center_xy: np.ndarray, yaw_rad: float) or (None, 0.0) if insufficient top-face points.
    """
    import math
    if depth_mm is None or extrinsic is None:
        return None, 0.0
    P = backproject_fast(depth_mm, extrinsic, K)
    if len(P) == 0:
        return None, 0.0
    h = P[:, 2] - float(table_z)
    ax, ay = float(approx_xy[0]), float(approx_xy[1])
    m = (h >= cont_top - 0.008) & (h <= cont_top + 0.012) & (np.hypot(P[:, 0] - ax, P[:, 1] - ay) < 0.048)
    pts = P[m, :2]
    if len(pts) < 18:
        return None, 0.0
    best_area = 1e9
    best_ang = 0.0
    best_c = pts.mean(axis=0)
    for deg in range(90):
        th = math.radians(deg)
        c, s = math.cos(th), math.sin(th)
        R = np.array([[c, s], [-s, c]], dtype=float)
        q = pts @ R.T
        lo, hi = q.min(axis=0), q.max(axis=0)
        ar = float((hi[0] - lo[0]) * (hi[1] - lo[1]))
        if ar < best_area:
            best_area = ar
            best_ang = th
            best_c = (0.5 * (lo + hi)) @ R
    return np.asarray(best_c, dtype=float), float(wrap_pi2(best_ang))

# ---------------------------------------------------------------------------------------------------------
# Unified unmask & cover detector (Plus spawn-then-cover + Original lift-and-drop + staggered)
# ---------------------------------------------------------------------------------------------------------
@dataclass
class CubeDetection:
    cid: int                # 1-based candidate id
    xy: np.ndarray
    top: float
    color: str
    color_margin: float
    rgb_raw: list[int]
    rgb_wb: list[int]
    color_raw: str
    color_wb: str
    views: list[str]
    front_bbox: list[int] | None = None
    wrist_bbox: list[int] | None = None
    frame_idx: int = 0


def _detect_pg_frame(rgb, depth, ext, K, q, eef, finger, cam, step, white_balance=False):
    fr = pg.Frame(rgb=rgb, depth=depth, extrinsic=ext, K=K, q=q, eef=eef, finger=finger, cam=cam, step=step)
    return pg.detect(fr, white_balance=white_balance)


def find_unmask_and_cover(video_data: dict, log=print) -> dict:
    """Analyze conditioning video to find unmask frame(s), cubes, tall occluders, and cover frame.

    Works on:
      - Plus spawn-then-cover (t=0 empty, t=1..36 cubes, t=37 containers)
      - Original RoboMME lift-and-drop (t=0 bins, t=15..48 lifted bins revealing cubes, t=64 bins back)
      - Staggered / delayed unmask (cubes appearing at different frames)
    """
    n_vid = len(video_data["front_rgb"])
    K_f = video_data.get("front_K")
    K_w = video_data.get("wrist_K")
    has_wrist = video_data.get("wrist_depth") is not None and video_data.get("wrist_ext") is not None

    # 1. Estimate table_z and tall static obstacles from first/last/mid frame via plus_geo
    probe_idx = sorted(set([0, min(15, n_vid - 1), min(30, n_vid - 1), n_vid - 1]))
    table_zs = []
    tall_boxes = []
    for i in probe_idx:
        q = video_data["joints"][i]
        eef = video_data["eef"][i]
        fin = float(video_data["finger"][i])
        sc_f = _detect_pg_frame(video_data["front_rgb"][i], video_data["front_depth"][i],
                                video_data["front_ext"][i], K_f, q, eef, fin, "front", i)
        if sc_f.plane is not None:
            table_zs.append(float(-sc_f.plane[3] / sc_f.plane[2]) if abs(sc_f.plane[2]) > 0.5 else 0.0)
        for d in sc_f.dropped:
            if d.kind == "tall" and d.top > 0.16:
                tb = (float(d.xy[0]), float(d.xy[1]), max(d.length, d.width) * 0.6 + 0.018, float(d.top), float(d.length), float(d.width))
                if all(np.hypot(tb[0] - u[0], tb[1] - u[1]) > 0.05 for u in tall_boxes):
                    tall_boxes.append(tb)
    table_z = float(np.median(table_zs)) if table_zs else 0.0
    tall_xyr = [(b[0], b[1], b[2]) for b in tall_boxes]

    # 2. Fast scan across video frames (stride 1 if <=260 else stride 2 for early half, sparse for late)
    # Count cube-height (0.016..0.052m) and container-height (0.054..0.105m) components
    scan_stride = 1 if n_vid <= 260 else 2
    scan_indices = list(range(0, n_vid, scan_stride))
    if scan_indices[-1] != n_vid - 1:
        scan_indices.append(n_vid - 1)

    low_counts = []
    cont_counts = []
    for i in scan_indices:
        fd = video_data["front_depth"][i]
        fe = video_data["front_ext"][i]
        wd = video_data["wrist_depth"][i] if has_wrist else None
        we = video_data["wrist_ext"][i] if has_wrist else None
        hm = build_height_grid(fd, fe, wd, we, K_f, K_w, table_z=table_z, h_lo=0.015, h_hi=0.135, tall_boxes=tall_xyr)
        # container blobs: cells >= 0.054
        bw_c = ndimage.binary_closing(hm >= 0.054, iterations=1)
        lbl_c, nc = ndimage.label(bw_c)
        n_c = sum(1 for cid in range(1, nc + 1) if (lbl_c == cid).sum() >= 35)
        # low cube blobs: cells in [0.016, 0.052] excluding dilated container footprint
        cont_dil = ndimage.binary_dilation(bw_c, iterations=2)
        bw_l = (hm >= 0.016) & (hm <= 0.052) & (~cont_dil)
        lbl_l, nl = ndimage.label(bw_l)
        n_l = sum(1 for cid in range(1, nl + 1) if 12 <= (lbl_l == cid).sum() <= 160)
        low_counts.append(n_l)
        cont_counts.append(n_c)

    # Prefer clean unmask frames where low cubes dominate containers (n_cont <= 1 or n_low > n_cont)
    clean_low = [nl if (nc <= 1 or nl > nc) else 0 for nl, nc in zip(low_counts, cont_counts)]
    max_low = max(clean_low) if clean_low else 0
    if max_low == 0:
        max_low = max(low_counts) if low_counts else 0
        clean_low = list(low_counts)
    # Find contiguous runs where clean_low >= max(1, max_low - (1 if max_low >= 5 else 0))
    thr_low = max(1, max_low - (1 if max_low >= 5 else 0))
    runs = []
    cur_r = []
    for p, nl in enumerate(clean_low):
        if nl >= thr_low:
            cur_r.append(p)
        else:
            if cur_r:
                runs.append(cur_r)
                cur_r = []
    if cur_r:
        runs.append(cur_r)

    unmask_scan_pos = []
    if not runs:
        log("WARNING: no unmasked cubes detected in height scan; falling back to early frame")
        unmask_i = min(15, n_vid - 1)
        cover_i = min(unmask_i + 1, n_vid - 1)
    else:
        # Choose the best unmask run (highest peak low count, then longest run, then earliest)
        best_run = max(runs, key=lambda r: (max(clean_low[p] for p in r), len(r), -r[0]))
        unmask_scan_pos = best_run
        peak_val = max(clean_low[p] for p in best_run)
        best_pos = [p for p in best_run if clean_low[p] == peak_val]
        unmask_p = best_pos[len(best_pos) // 2]
        unmask_i = scan_indices[unmask_p]
        last_unmask_i = scan_indices[best_run[-1]]
        # Find exact cover frame immediately after best_run!
        cover_i = None
        for i in range(last_unmask_i, min(n_vid, last_unmask_i + 80)):
            fd = video_data["front_depth"][i]
            fe = video_data["front_ext"][i]
            wd = video_data["wrist_depth"][i] if has_wrist else None
            we = video_data["wrist_ext"][i] if has_wrist else None
            hm = build_height_grid(fd, fe, wd, we, K_f, K_w, table_z=table_z, h_lo=0.052, h_hi=0.135, tall_boxes=tall_xyr)
            bw_c = ndimage.binary_closing(hm >= 0.054, iterations=1)
            lbl_c, nc = ndimage.label(bw_c)
            n_c = sum(1 for cid in range(1, nc + 1) if (lbl_c == cid).sum() >= 35)
            if n_c >= max(1, peak_val - 1):
                cover_i = i
                break
        if cover_i is None:
            after_c = [(scan_indices[p], cont_counts[p]) for p in range(best_run[-1] + 1, len(scan_indices)) if cont_counts[p] > 0]
            cover_i = after_c[0][0] if after_c else min(unmask_i + 1, n_vid - 1)

    # 3. Full plus_geo detection (both raw and white-balanced!) on unmask_i in BOTH front and wrist views
    def detect_cubes_at(i):
        q = video_data["joints"][i]
        eef = video_data["eef"][i]
        fin = float(video_data["finger"][i])
        fr_f = pg.Frame(rgb=video_data["front_rgb"][i], depth=video_data["front_depth"][i],
                        extrinsic=video_data["front_ext"][i], K=K_f, q=q, eef=eef, finger=fin, cam="front", step=i)
        sc_f_raw = pg.detect(fr_f, white_balance=False)
        sc_f_wb = pg.detect(fr_f, white_balance=True)
        # Filter to cube-height objects (0.014..0.054m) so any lifted/neighboring bin is excluded
        f_objs = [o for o in sc_f_raw.objects if 0.014 <= o.top <= 0.055]
        f_wb_objs = [o for o in sc_f_wb.objects if 0.014 <= o.top <= 0.055]

        w_objs, w_wb_objs = [], []
        if has_wrist:
            fr_w = pg.Frame(rgb=video_data["wrist_rgb"][i], depth=video_data["wrist_depth"][i],
                            extrinsic=video_data["wrist_ext"][i], K=K_w, q=q, eef=eef, finger=fin, cam="wrist", step=i)
            sc_w_raw = pg.detect(fr_w, white_balance=False)
            sc_w_wb = pg.detect(fr_w, white_balance=True)
            w_objs = [o for o in sc_w_raw.objects if 0.014 <= o.top <= 0.055]
            w_wb_objs = [o for o in sc_w_wb.objects if 0.014 <= o.top <= 0.055]
            for d in sc_w_raw.dropped:
                if d.kind == "tall" and d.top > 0.16:
                    tb = (float(d.xy[0]), float(d.xy[1]), max(d.length, d.width) * 0.6 + 0.018, float(d.top), float(d.length), float(d.width))
                    if all(np.hypot(tb[0] - u[0], tb[1] - u[1]) > 0.05 for u in tall_boxes):
                        tall_boxes.append(tb)

        # Merge wrist + front (preferring wrist when both see it, keeping both bboxes for VLM rendering!)
        merged: list[CubeDetection] = []

        def find_wb_rgb(o, wb_list):
            if not wb_list:
                return o.colour["rgb"]
            best = min(wb_list, key=lambda x: float(np.linalg.norm(np.asarray(x.xy) - np.asarray(o.xy))))
            if float(np.linalg.norm(np.asarray(best.xy) - np.asarray(o.xy))) < 0.03:
                return best.colour["rgb"]
            return o.colour["rgb"]

        for o in w_objs:
            rgb_raw = list(o.colour["rgb"])
            rgb_wb = list(find_wb_rgb(o, w_wb_objs))
            c_raw, m_raw, _ = classify_rgb_fine(rgb_raw)
            c_wb, m_wb, _ = classify_rgb_fine(rgb_wb)
            # Use raw if raw & wb agree; if tint shifts them, prefer wb only when wb increases saturation clarity
            col, margin = (c_raw, max(m_raw, m_wb)) if c_raw == c_wb else (c_wb if m_wb > m_raw + 0.1 else c_raw, min(m_raw, m_wb) * 0.6)
            merged.append(CubeDetection(
                cid=0, xy=np.asarray(o.xy, dtype=float), top=float(o.top),
                color=col, color_margin=float(margin), rgb_raw=rgb_raw, rgb_wb=rgb_wb,
                color_raw=c_raw, color_wb=c_wb, views=["wrist"],
                front_bbox=None, wrist_bbox=[int(x) for x in o.bbox], frame_idx=i,
            ))

        for o in f_objs:
            near = [m for m in merged if float(np.linalg.norm(m.xy - np.asarray(o.xy))) < 0.035]
            if near:
                near[0].views.append("front")
                near[0].front_bbox = [int(x) for x in o.bbox]
                continue
            rgb_raw = list(o.colour["rgb"])
            rgb_wb = list(find_wb_rgb(o, f_wb_objs))
            c_raw, m_raw, _ = classify_rgb_fine(rgb_raw)
            c_wb, m_wb, _ = classify_rgb_fine(rgb_wb)
            col, margin = (c_raw, max(m_raw, m_wb)) if c_raw == c_wb else (c_wb if m_wb > m_raw + 0.1 else c_raw, min(m_raw, m_wb) * 0.6)
            merged.append(CubeDetection(
                cid=0, xy=np.asarray(o.xy, dtype=float), top=float(o.top),
                color=col, color_margin=float(margin), rgb_raw=rgb_raw, rgb_wb=rgb_wb,
                color_raw=c_raw, color_wb=c_wb, views=["front"],
                front_bbox=[int(x) for x in o.bbox], wrist_bbox=None, frame_idx=i,
            ))
        return merged

    cubes = detect_cubes_at(unmask_i)

    # Staggered-unmask check: sample up to 3 other frames with n_low > 0 to catch cubes revealed at different times
    if unmask_scan_pos:
        other_ps = sorted(set([unmask_scan_pos[0], unmask_scan_pos[-1]]))
        for p in other_ps:
            ti = scan_indices[p]
            if abs(ti - unmask_i) < 4 or ti >= cover_i:
                continue
            extra_cubes = detect_cubes_at(ti)
            for ec in extra_cubes:
                if all(float(np.linalg.norm(ec.xy - c.xy)) > 0.042 for c in cubes):
                    cubes.append(ec)

    # Sort cubes deterministically (row-major by x, then y) and assign 1-based candidate IDs
    cubes.sort(key=lambda c: (round(float(c.xy[0]), 2), round(float(c.xy[1]), 2)))
    for idx, c in enumerate(cubes, start=1):
        c.cid = idx

    # 4. Measure container top height and single-container area at cover_i
    tall_xyr = [(b[0], b[1], b[2]) for b in tall_boxes]
    fd_c = video_data["front_depth"][cover_i]
    fe_c = video_data["front_ext"][cover_i]
    wd_c = video_data["wrist_depth"][cover_i] if has_wrist else None
    we_c = video_data["wrist_ext"][cover_i] if has_wrist else None
    hm_c = build_height_grid(fd_c, fe_c, wd_c, we_c, K_f, K_w, table_z=table_z, h_lo=0.048, h_hi=0.135, tall_boxes=tall_xyr)
    dets_c = extract_dets_from_grid(hm_c, h_lo=0.050, single_area=200.0, preds=[c.xy for c in cubes])
    cont_top = float(np.median([d[3] for d in dets_c])) if dets_c else 0.072
    areas_c = [d[2] for d in dets_c if d[2] >= 60]
    single_area = float(np.median(areas_c)) if areas_c else 200.0
    # Clamp single_area to plausible container footprint (120..360 cells at 4mm = 19..58 cm^2)
    single_area = float(np.clip(single_area, 120.0, 360.0))

    # Measure lighting / appearance anomaly indicators on unmask frame
    rgb_u = video_data["front_rgb"][unmask_i].astype(float)
    img_mean = float(rgb_u.mean())
    img_std = float(rgb_u.std())
    lighting_unusual = (img_mean < 65.0) or (img_mean > 195.0) or (img_std < 28.0)
    color_disagree = any(c.color_raw != c.color_wb for c in cubes)
    min_color_margin = min((c.color_margin for c in cubes), default=0.0)

    log(f"unmask_i={unmask_i} (src={video_data['src_index'][unmask_i]}), cover_i={cover_i} (src={video_data['src_index'][cover_i]}), "
        f"cubes={len(cubes)}, cont_dets={len(dets_c)}, cont_top={cont_top:.3f}m, single_area={single_area:.0f}, "
        f"tall={len(tall_boxes)}, table_z={table_z:.4f}, img_mean={img_mean:.1f}, min_col_margin={min_color_margin:.2f}")

    return {
        "unmask_i": unmask_i,
        "cover_i": cover_i,
        "cubes": cubes,
        "cover_dets": dets_c,
        "table_z": table_z,
        "cont_top": cont_top,
        "single_area": single_area,
        "tall_boxes": tall_boxes,       # (x, y, rad, top, length, width)
        "lighting_unusual": lighting_unusual,
        "color_disagree": color_disagree,
        "min_color_margin": min_color_margin,
    }


# ---------------------------------------------------------------------------------------------------------
# Occlusion-aware count-conserving multi-view container tracker
# ---------------------------------------------------------------------------------------------------------
@dataclass
class TrackState:
    tid: int
    cid: int | None             # matched CubeDetection.cid (None if empty container!)
    color: str
    xy: np.ndarray
    vel: np.ndarray
    unseen: int = 0
    max_unseen: int = 0
    min_margin: float = 999.0
    merges: int = 0
    history: list[tuple[int, float, float]] = field(default_factory=list)


class ContainerTracker:
    """Tracks all containers continuously through conditioning video AND live execution frames."""

    def __init__(self, unmask_info: dict, K_f=None, K_w=None):
        self.table_z = float(unmask_info["table_z"])
        self.cont_top = float(unmask_info["cont_top"])
        self.h_lo = max(0.038, self.cont_top - 0.028)
        self.h_hi = self.cont_top + 0.033
        self.single_area = float(unmask_info["single_area"])
        self.tall_boxes = list(unmask_info["tall_boxes"])
        self.tall_xyr = [(b[0], b[1], b[2]) for b in self.tall_boxes]
        self.K_f = K_f
        self.K_w = K_w

        self.tracks: dict[int, TrackState] = {}
        self.ambiguity_events: list[dict] = []
        self.last_src_t: int | None = None
        self.min_pair_dist: float = 999.0
        self.total_unmatched: int = 0
        self.recent_max_moves: list[float] = []
        self._recent_pos_ring: list[dict[int, np.ndarray]] = []
        self._init_tracks(unmask_info)

    def _init_tracks(self, info: dict):
        cubes: list[CubeDetection] = info["cubes"]
        cover_dets = info["cover_dets"]
        # Initialize one track per unmasked cube first
        tid = 0
        used_dets = set()
        for c in cubes:
            xy = c.xy.copy()
            # Snap to matching cover detection if right on top
            if cover_dets:
                ds = [float(np.hypot(d[0] - xy[0], d[1] - xy[1])) for d in cover_dets]
                j = int(np.argmin(ds))
                if ds[j] < 0.045:
                    used_dets.add(j)
            self.tracks[tid] = TrackState(tid=tid, cid=c.cid, color=c.color, xy=xy, vel=np.zeros(2, dtype=float))
            tid += 1
        # Also initialize tracks for any EMPTY containers present at cover_i (e.g. original RoboMME 4th bin!)
        for j, d in enumerate(cover_dets):
            if j in used_dets or d[2] < self.single_area * 0.50:
                continue
            dxy = np.array([d[0], d[1]], dtype=float)
            if all(float(np.linalg.norm(dxy - tr.xy)) > 0.055 for tr in self.tracks.values()):
                self.tracks[tid] = TrackState(tid=tid, cid=None, color="empty", xy=dxy, vel=np.zeros(2, dtype=float))
                tid += 1

    def update_colors_from_vlm(self, cid_to_color: dict[int, str]):
        for tr in self.tracks.values():
            if tr.cid is not None and tr.cid in cid_to_color:
                tr.color = canon_color(cid_to_color[tr.cid])

    def step_frame(self, src_t: int, front_d, front_ext, wrist_d=None, wrist_ext=None,
                   eef_p=None, record_history=False, frame_idx: int | None = None) -> dict:
        """Advance all container tracks by one observation frame."""
        if self.last_src_t is None:
            dt = 1
        else:
            dt = max(1, min(12, int(src_t) - int(self.last_src_t)))
        self.last_src_t = int(src_t)

        tids = sorted(self.tracks.keys())
        if not tids:
            return {"n_dets": 0, "max_move": 0.0, "med_move": 0.0, "moved_cnt": 0, "max_win_disp": 0.0, "moved_win_cnt": 0}

        preds = np.array([self.tracks[k].xy + self.tracks[k].vel * min(dt, 4) for k in tids], dtype=float)
        robot_xy_mask = None
        if eef_p is not None and float(eef_p[2]) < 0.165:
            robot_xy_mask = (float(eef_p[0]), float(eef_p[1]), 0.055)

        hm = build_height_grid(front_d, front_ext, wrist_d, wrist_ext, self.K_f, self.K_w,
                               table_z=self.table_z, h_lo=self.h_lo, h_hi=self.h_hi,
                               tall_boxes=self.tall_xyr, robot_xy_mask=robot_xy_mask)
        dets = extract_dets_from_grid(hm, h_lo=self.h_lo, single_area=self.single_area, preds=preds)
        det_xy = np.array([[d[0], d[1]] for d in dets], dtype=float) if dets else np.zeros((0, 2), dtype=float)

        prev_xy = {k: self.tracks[k].xy.copy() for k in tids}
        matched_r, matched_c = set(), set()

        if len(det_xy) > 0:
            cost = np.linalg.norm(preds[:, None] - det_xy[None, :], axis=-1)
            BIG = 1e6
            gated = cost.copy()
            for r, k in enumerate(tids):
                gate = min(0.125, 0.032 + 0.008 * dt + 0.008 * self.tracks[k].unseen)
                gated[r, cost[r] > gate] = BIG
            row_ind, col_ind = linear_sum_assignment(gated)
            for r, c in zip(row_ind, col_ind):
                if gated[r, c] < BIG:
                    matched_r.add(r)
                    matched_c.add(c)
                    k = tids[r]
                    tr = self.tracks[k]
                    new_xy = det_xy[c]
                    if len(det_xy) >= 2:
                        rs = np.sort(cost[r])
                        mg = float(rs[1] - rs[0])
                        tr.min_margin = min(tr.min_margin, mg)
                        if mg < 0.011:
                            tr.merges += 1
                            self._log_ambiguity(frame_idx if frame_idx is not None else src_t, k, tids, cost[r], det_xy, "close_margin")
                    inst_vel = (new_xy - tr.xy) / float(dt)
                    alpha = 0.50 if tr.unseen == 0 else 0.70
                    tr.vel = (1.0 - alpha) * tr.vel + alpha * inst_vel
                    vn = float(np.linalg.norm(tr.vel))
                    if vn > 0.014:
                        tr.vel *= 0.014 / vn
                    tr.xy = new_xy
                    tr.unseen = 0

            # Conservation second pass for unmatched tracks + unmatched detections
            rem_r = [r for r in range(len(tids)) if r not in matched_r]
            rem_c = [c for c in range(len(det_xy)) if c not in matched_c]
            if rem_r and rem_c:
                sub = cost[np.ix_(rem_r, rem_c)]
                sr, sc_idx = linear_sum_assignment(sub)
                for rr, cc in zip(sr, sc_idx):
                    if sub[rr, cc] < 0.16:
                        r, c = rem_r[rr], rem_c[cc]
                        k = tids[r]
                        tr = self.tracks[k]
                        new_xy = det_xy[c]
                        tr.vel = np.clip((new_xy - tr.xy) / float(max(dt, 1)), -0.012, 0.012)
                        tr.xy = new_xy
                        if tr.unseen >= 3:
                            self._log_ambiguity(frame_idx if frame_idx is not None else src_t, k, tids, cost[r], det_xy, f"reacquired_after_{tr.unseen}")
                        tr.unseen = 0
                        matched_r.add(r)
                        matched_c.add(c)

        for r, k in enumerate(tids):
            if r not in matched_r:
                tr = self.tracks[k]
                tr.xy = tr.xy + tr.vel * min(dt, 2)
                tr.vel *= 0.85
                tr.unseen += 1
                tr.max_unseen = max(tr.max_unseen, tr.unseen)
                self.total_unmatched += 1

        # Physical non-overlap soft repulsion for coasting tracks
        for i, ki in enumerate(tids):
            if self.tracks[ki].unseen == 0:
                continue
            for j, kj in enumerate(tids):
                if i == j:
                    continue
                diff = self.tracks[ki].xy - self.tracks[kj].xy
                dist = float(np.linalg.norm(diff))
                if 1e-6 < dist < 0.052:
                    self.tracks[ki].xy += (diff / dist) * (0.052 - dist) * 0.6

        cur_pts = np.array([self.tracks[k].xy for k in tids], dtype=float)
        if len(cur_pts) >= 2:
            dm = np.linalg.norm(cur_pts[:, None] - cur_pts[None, :], axis=-1)
            np.fill_diagonal(dm, 999.0)
            self.min_pair_dist = min(self.min_pair_dist, float(dm.min()))

        moves = [float(np.linalg.norm(self.tracks[k].xy - prev_xy[k])) / float(dt) for k in tids]
        max_move = max(moves) if moves else 0.0
        med_move = float(np.median(moves)) if moves else 0.0
        self.recent_max_moves.append(max_move)
        if len(self.recent_max_moves) > 12:
            self.recent_max_moves.pop(0)

        if record_history:
            f_tag = frame_idx if frame_idx is not None else int(src_t)
            for k in tids:
                self.tracks[k].history.append((f_tag, float(self.tracks[k].xy[0]), float(self.tracks[k].xy[1])))

        self._recent_pos_ring.append({k: self.tracks[k].xy.copy() for k in tids})
        if len(self._recent_pos_ring) > 9:
            self._recent_pos_ring.pop(0)
        win_disps = []
        if len(self._recent_pos_ring) >= 6:
            old_pos = self._recent_pos_ring[0]
            win_disps = [float(np.linalg.norm(self.tracks[k].xy - old_pos[k])) for k in tids if k in old_pos]
        max_win_disp = max(win_disps) if win_disps else 0.0
        moved_win_cnt = sum(1 for wd in win_disps if wd > 0.012)
        moved_cnt = sum(1 for mv in moves if mv > 0.0035)
        return {
            "n_dets": len(dets), "max_move": max_move, "med_move": med_move,
            "moved_cnt": moved_cnt, "max_win_disp": max_win_disp, "moved_win_cnt": moved_win_cnt,
        }

    def _log_ambiguity(self, frame_idx: int, tid: int, tids: list[int], row_cost, det_xy, reason: str):
        # Find nearest other track
        me = self.tracks[tid].xy
        others = sorted([(float(np.linalg.norm(self.tracks[k].xy - me)), k) for k in tids if k != tid])
        near_k = others[0][1] if others else None
        # Merge into existing open window if close in time and same track pair
        for ev in self.ambiguity_events:
            if tid in ev["tids"] and abs(frame_idx - ev["t_end"]) <= 12:
                ev["t_end"] = max(ev["t_end"], frame_idx)
                if near_k is not None and near_k not in ev["tids"]:
                    ev["tids"].append(near_k)
                return
        self.ambiguity_events.append({
            "t_start": frame_idx,
            "t_end": frame_idx,
            "tids": [tid] + ([near_k] if near_k is not None else []),
            "reason": reason,
        })

    def track_video(self, video_data: dict, cover_i: int):
        n_vid = len(video_data["front_rgb"])
        has_wrist = video_data.get("wrist_depth") is not None and video_data.get("wrist_ext") is not None
        src_idx = video_data["src_index"]
        self.last_src_t = int(src_idx[max(0, cover_i - 1)])
        for i in range(cover_i, n_vid):
            fd = video_data["front_depth"][i]
            fe = video_data["front_ext"][i]
            wd = video_data["wrist_depth"][i] if has_wrist else None
            we = video_data["wrist_ext"][i] if has_wrist else None
            eef = video_data["eef"][i] if video_data.get("eef") is not None else None
            self.step_frame(int(src_idx[i]), fd, fe, wd, we, eef_p=eef, record_history=True, frame_idx=i)

    def health(self, target_tids: list[int] | None = None) -> dict:
        keys = target_tids if target_tids is not None else sorted(self.tracks.keys())
        return {
            "started": bool(self.tracks),
            "merges": sum(self.tracks[k].merges for k in keys if k in self.tracks),
            "births": 0,
            "unseen": {k: self.tracks[k].max_unseen for k in keys if k in self.tracks},
            "min_margin": {k: round(self.tracks[k].min_margin, 4) for k in keys if k in self.tracks},
            "min_pair_dist": round(self.min_pair_dist, 4),
            "total_unmatched": self.total_unmatched,
            "ambiguity_events": len(self.ambiguity_events),
        }



def _point_to_segment_dist(pt, a, b) -> float:
    pa = pt - a
    ba = b - a
    denom = float(np.dot(ba, ba))
    if denom < 1e-9:
        return float(np.linalg.norm(pa))
    t = float(np.clip(np.dot(pa, ba) / denom, 0.0, 1.0))
    return float(np.linalg.norm(pa - t * ba))


def count_unobstructed_bg_moves(tracker: ContainerTracker, front_d, front_ext, wrist_d, wrist_ext,
                                arm_xy: np.ndarray, disp_thresh: float = 0.018, arm_clear: float = 0.13) -> int:
    """Read-only check: how many containers far from the robot arm shaft moved > disp_thresh from their tracked xy?"""
    base_xy = np.array([-0.615, 0.0], dtype=float)
    tcp_xy = np.asarray(arm_xy[:2], dtype=float)
    # Build height grid (masking tall pillars, no side effects on tracker!)
    hm = build_height_grid(front_d, front_ext, wrist_d, wrist_ext, tracker.K_f, tracker.K_w,
                           table_z=tracker.table_z, h_lo=tracker.h_lo, h_hi=tracker.h_hi,
                           tall_boxes=tracker.tall_xyr)
    tids = sorted(tracker.tracks.keys())
    if not tids:
        return 0
    preds = np.array([tracker.tracks[k].xy for k in tids], dtype=float)
    dets = extract_dets_from_grid(hm, h_lo=tracker.h_lo, single_area=tracker.single_area, preds=preds)
    if len(dets) < 2:
        return 0
    det_xy = np.array([[d[0], d[1]] for d in dets], dtype=float)
    moved = 0
    for k in tids:
        txy = tracker.tracks[k].xy
        # Skip any container near the robot arm shaft or near a tall occluder
        if _point_to_segment_dist(txy, base_xy, tcp_xy) < arm_clear:
            continue
        if any(np.hypot(txy[0] - bx, txy[1] - by) < br + 0.05 for (bx, by, br) in tracker.tall_xyr):
            continue
        # Check distance to nearest current detection
        dmin = float(np.linalg.norm(det_xy - txy[None, :], axis=-1).min())
        if disp_thresh < dmin < 0.095:
            moved += 1
    return moved

# ---------------------------------------------------------------------------------------------------------
# High-Effort VLM Verification Client (effort="high", timeout=110s, images_inline, strict JSON schema)
# ---------------------------------------------------------------------------------------------------------
UNMASK_SCHEMA = {
    "type": "object",
    "properties": {
        "cube_colors": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "color": {"type": "string"},
                },
                "required": ["id", "color"],
                "additionalProperties": False,
            },
        },
        "pick_groups": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "color": {"type": "string"},
                    "pick_all": {"type": "boolean"},
                    "cube_ids": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["color", "pick_all", "cube_ids"],
                "additionalProperties": False,
            },
        },
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
        "reason": {"type": "string"},
    },
    "required": ["cube_colors", "pick_groups", "confidence", "reason"],
    "additionalProperties": False,
}

EVENT_TRACE_SCHEMA = {
    "type": "object",
    "properties": {
        "exit_id": {"type": "integer"},
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
        "reason": {"type": "string"},
    },
    "required": ["exit_id", "confidence", "reason"],
    "additionalProperties": False,
}


def _png_bytes(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def _annotate_cubes(rgb: np.ndarray, cubes: list[CubeDetection], bbox_attr: str, title: str, scale: int = 3) -> Image.Image:
    im = Image.fromarray(np.asarray(rgb, dtype=np.uint8)).resize((rgb.shape[1] * scale, rgb.shape[0] * scale))
    d = ImageDraw.Draw(im)
    for c in cubes:
        bb = getattr(c, bbox_attr, None)
        if bb is None:
            continue
        u0, v0, u1, v1 = [int(x) * scale for x in bb]
        d.rectangle([u0 - 2, v0 - 2, u1 + 2, v1 + 2], outline=(255, 255, 0), width=2)
        tag = str(c.cid)
        tx = min(im.width - 18, u1 + 3)
        ty = max(0, v0 - 2)
        d.rectangle([tx - 1, ty - 1, tx + 8 * len(tag) + 3, ty + 13], fill=(0, 0, 0))
        d.text((tx + 1, ty), tag, fill=(255, 255, 0))
    d.rectangle([0, 0, min(im.width, 7 * len(title) + 8), 14], fill=(0, 0, 0))
    d.text((3, 1), title, fill=(255, 255, 255))
    return im


def _make_cube_crops(front_rgb: np.ndarray, wrist_rgb: np.ndarray | None, cubes: list[CubeDetection], half: int = 18, scale: int = 4) -> Image.Image:
    cell = 2 * half * scale
    cols = min(5, max(1, len(cubes)))
    rows = (len(cubes) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * (cell + 6), rows * (cell + 18)), (0, 0, 0))
    d = ImageDraw.Draw(sheet)
    for idx, c in enumerate(cubes):
        # Prefer wrist crop if available (top-down, unoccluded by front pillar!), else front
        if c.wrist_bbox is not None and wrist_rgb is not None:
            rgb = wrist_rgb
            u0, v0, u1, v1 = c.wrist_bbox
            src_tag = "W"
        elif c.front_bbox is not None:
            rgb = front_rgb
            u0, v0, u1, v1 = c.front_bbox
            src_tag = "F"
        else:
            continue
        cu, cv = (u0 + u1) // 2, (v0 + v1) // 2
        H, W = rgb.shape[:2]
        pad = np.zeros((H + 2 * half, W + 2 * half, 3), dtype=np.uint8)
        pad[half:half + H, half:half + W] = rgb
        crop = pad[cv:cv + 2 * half, cu:cu + 2 * half]
        r, q = divmod(idx, cols)
        x0, y0 = q * (cell + 6), r * (cell + 18)
        sheet.paste(Image.fromarray(crop).resize((cell, cell)), (x0, y0 + 16))
        d.text((x0 + 2, y0 + 1), f"#{c.cid} ({src_tag})", fill=(255, 255, 0))
    return sheet


def call_broker_vlm(prompt: str, blobs: list[tuple[str, bytes]], schema: dict,
                    calls_list: list | None = None, max_calls: int = 6,
                    effort: str = "high", timeout: int = 110,
                    cache_dir: Path | None = None, tag: str = "vus_vlm", log=print) -> tuple[dict | None, dict]:
    """Direct broker /call with effort='high', images_inline, strict schema, SHA-1 cache, never raises."""
    broker = os.environ.get("COMPASS_LLM_BROKER", "")
    model = os.environ.get("COMPILE_MODEL", "gpt-6.1-sol")
    if not broker:
        log(f"vlm {tag}: no COMPASS_LLM_BROKER set")
        return None, {}
    if calls_list is not None and len(calls_list) >= max_calls:
        log(f"vlm {tag}: call budget ({max_calls}) exhausted")
        return None, {}

    h = hashlib.sha1(prompt.encode())
    for n, b in blobs:
        h.update(n.encode())
        h.update(b)
    key = h.hexdigest()[:16]
    if cache_dir is not None:
        cp = Path(cache_dir) / f"{tag}_{key}.json"
        if cp.exists():
            try:
                rec = json.loads(cp.read_text())
                if rec.get("out") is not None:
                    log(f"vlm {tag}: cache hit {key}")
                    return rec["out"], rec.get("usage", {})
            except Exception:
                pass

    body = {
        "id": f"{tag}-{key}",
        "prompt": prompt,
        "model": model,
        "effort": effort,
        "timeout": int(timeout),
        "schema": schema,
        "images_inline": [{"name": n, "b64": base64.b64encode(b).decode()} for n, b in blobs],
    }
    t0 = time.time()
    out, usage, err = None, {}, None
    try:
        req = urllib.request.Request(
            broker.rstrip("/") + "/call",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=int(timeout) + 35) as r:
            res = json.load(r)
        for line in (res.get("events") or "").splitlines():
            try:
                ev = json.loads(line)
                if ev.get("type") == "turn.completed":
                    usage = ev.get("usage", {}) or {}
            except Exception:
                continue
        raw_out = res.get("output")
        if raw_out is not None:
            out = json.loads(raw_out) if isinstance(raw_out, str) else raw_out
        else:
            err = f"no output rc={res.get('returncode')} stderr={(res.get('stderr') or '')[-160:]}"
    except Exception as exc:
        err = repr(exc)[:200]

    wall = round(time.time() - t0, 1)
    if calls_list is not None:
        calls_list.append({"kind": tag, "effort": effort, "wall_s": wall, "answer": out if out is not None else {"error": err}, "usage": usage})
    log(f"vlm {tag} (effort={effort}) {wall}s: {json.dumps(out)[:320] if out is not None else err}")

    if cache_dir is not None:
        try:
            Path(cache_dir).mkdir(parents=True, exist_ok=True)
            (Path(cache_dir) / f"{tag}_{key}.json").write_text(json.dumps({"out": out, "err": err, "wall_s": wall, "usage": usage}, indent=1))
            (Path(cache_dir) / f"{tag}_{key}_prompt.txt").write_text(prompt)
            for n, b in blobs:
                (Path(cache_dir) / f"{tag}_{key}_{n}").write_bytes(b)
        except Exception:
            pass
    return out, usage


def verify_unmask_binding_vlm(instruction: str, video_data: dict, unmask_info: dict,
                              calls_list: list | None = None, max_calls: int = 6,
                              cache_dir: Path | None = None, log=print) -> dict | None:
    """Proactive unbiased effort='high' VLM call to identify cube colors and parse ordered pick groups."""
    cubes: list[CubeDetection] = unmask_info["cubes"]
    if not cubes:
        return None
    ui = unmask_info["unmask_i"]
    front_rgb = video_data["front_rgb"][ui]
    wrist_rgb = video_data["wrist_rgb"][ui] if video_data.get("wrist_rgb") is not None else None

    blobs: list[tuple[str, bytes]] = []
    im_f = _annotate_cubes(front_rgb, cubes, "front_bbox", f"Front camera (unmask frame {ui})", scale=3)
    blobs.append(("unmask_front.png", _png_bytes(im_f)))
    img_desc = ["1. unmask_front.png: Front camera view of the unmasked cubes (some cubes may be behind a tall pillar)."]

    if wrist_rgb is not None:
        im_w = _annotate_cubes(wrist_rgb, cubes, "wrist_bbox", f"Wrist camera (unmask frame {ui})", scale=3)
        blobs.append(("unmask_wrist.png", _png_bytes(im_w)))
        img_desc.append("2. unmask_wrist.png: Overhead wrist camera view at the same instant (shows cubes hidden behind any pillar in front view).")

    im_crops = _make_cube_crops(front_rgb, wrist_rgb, cubes)
    blobs.append(("cube_crops.png", _png_bytes(im_crops)))
    img_desc.append(f"{len(blobs)}. cube_crops.png: Zoomed 4x close-ups of every numbered cube #1..#{len(cubes)} from its clearest camera.")

    valid_ids = [c.cid for c in cubes]
    prompt = (
        "You are inspecting a robot tabletop scene right before identical white/gray containers cover colored cubes.\n"
        "Images provided in order:\n" + "\n".join(img_desc) + "\n\n"
        f"Task instruction: {instruction!r}\n"
        f"Detected cube candidate IDs: {valid_ids}\n\n"
        "Inspect the raw images and zoomed crops carefully (account for any global lighting tint or dimness using the robot gripper and wooden table as white/color references).\n"
        "Notice carefully: orange cubes vs yellow cubes, red vs pink/orange, purple vs blue, white vs gray vs black.\n"
        "1. For EVERY candidate ID in the list above, identify its true cube color (one word: red, orange, yellow, green, cyan, blue, purple, pink, white, gray, black, or brown).\n"
        "2. Parse the task instruction into the exact ordered sequence of pick groups.\n"
        "   - Each group has: color (canonical single word), pick_all (true if the instruction asks for ALL/every/multiple containers of that color, else false), and cube_ids (the list of matching candidate IDs for that group).\n"
        "   - IMPORTANT: When pick_all is false (singular: 'the container hiding the X cube' or 'the one hiding the X cube'), cube_ids MUST contain EXACTLY ONE ID: pick the purest / most saturated X cube (e.g., under blue/cool tint, yellow cubes can look yellowish-green while the true green cube has minimal red/blue).\n"
        "   - If the instruction asks for 'all containers hiding X cubes', cube_ids lists ALL IDs of color X.\n"
        "Return strict JSON matching the schema."
    )
    out, _ = call_broker_vlm(prompt, blobs, UNMASK_SCHEMA, calls_list=calls_list, max_calls=max_calls,
                             effort="high", timeout=110, cache_dir=cache_dir, tag="unmask_bind", log=log)
    if not isinstance(out, dict):
        return None
    # Validate cube IDs
    valid_set = set(valid_ids)
    groups = out.get("pick_groups") or []
    if not groups:
        return None
    for g in groups:
        cids = [int(x) for x in g.get("cube_ids", []) if int(x) in valid_set]
        if not cids:
            return None
        g["cube_ids"] = cids
        g["color"] = canon_color(g.get("color", ""))
    return out


def verify_tracking_window_vlm(video_data: dict, tracker: ContainerTracker, event: dict,
                               focus_tid: int, calls_list: list | None = None, max_calls: int = 6,
                               cache_dir: Path | None = None, log=print) -> int | None:
    """Unbiased effort='high' VLM check over zoomed dense local frames spanning a real occlusion/dropout window.

    Uses top-down wrist view whenever visible, crops tightly around the local crossing region (~2.5x zoom),
    and labels ONLY nearby competing exit candidates with radially-separated non-overlapping callouts.
    Returns the verified exit tid (matching focus_tid's entry container) or None if inconclusive.
    """
    n_vid = len(video_data["front_rgb"])
    t0 = max(0, int(event["t_start"]) - 4)
    t1 = min(n_vid - 1, int(event["t_end"]) + 4)
    if t1 <= t0 + 1:
        return None

    sample_ts = sorted(set(np.linspace(t0, t1, 6).round().astype(int).tolist()))

    def track_xy_at(tid, fi):
        hist = tracker.tracks[tid].history
        if not hist:
            return tracker.tracks[tid].xy
        best = min(hist, key=lambda h: abs(h[0] - fi))
        return np.array([best[1], best[2]], dtype=float)

    def proj_uv(xy, ext, K_mat, H_img, W_img):
        fx = float(K_mat[0, 0]) if K_mat is not None else W_img * 0.5
        fy = float(K_mat[1, 1]) if K_mat is not None else H_img * 0.5
        cx = float(K_mat[0, 2]) if K_mat is not None else W_img * 0.5
        cy = float(K_mat[1, 2]) if K_mat is not None else H_img * 0.5
        Pw = np.array([xy[0], xy[1], tracker.table_z + tracker.cont_top * 0.8], dtype=float)
        Pc = ext[:3, :3] @ Pw + ext[:3, 3]
        if Pc[2] <= 0.05:
            return None
        u = float(fx * Pc[0] / Pc[2] + cx)
        v = float(fy * Pc[1] / Pc[2] + cy)
        if 4 <= u < W_img - 4 and 4 <= v < H_img - 4:
            return (u, v)
        return None

    # Prefer top-down wrist camera (zero front/back overlap!) whenever focus_tid is in FOV
    use_wrist = bool(video_data.get("wrist_rgb") is not None and video_data.get("wrist_ext") is not None)
    cam_rgb = video_data["wrist_rgb"] if use_wrist else video_data["front_rgb"]
    cam_ext = video_data["wrist_ext"] if use_wrist else video_data["front_ext"]
    K_cam = video_data.get("wrist_K" if use_wrist else "front_K")
    H_img, W_img = cam_rgb[t0].shape[:2]

    xy_enter = track_xy_at(focus_tid, t0)
    xy_exit_focus = track_xy_at(focus_tid, t1)
    uv_enter = proj_uv(xy_enter, cam_ext[t0], K_cam, H_img, W_img)
    if uv_enter is None and use_wrist:
        use_wrist = False
        cam_rgb, cam_ext, K_cam = video_data["front_rgb"], video_data["front_ext"], video_data.get("front_K")
        H_img, W_img = cam_rgb[t0].shape[:2]
        uv_enter = proj_uv(xy_enter, cam_ext[t0], K_cam, H_img, W_img)
    if uv_enter is None:
        return None

    # Restrict exit candidates to local competitors within 0.18m of entry/exit (plus explicit event tids)
    ev_tids = set(event.get("tids", []))
    exit_cands = []
    for k in sorted(tracker.tracks.keys()):
        xy_k = track_xy_at(k, t1)
        d_local = min(float(np.linalg.norm(xy_k - xy_exit_focus)), float(np.linalg.norm(xy_k - xy_enter)))
        if k == focus_tid or k in ev_tids or d_local <= 0.18:
            uv = proj_uv(xy_k, cam_ext[t1], K_cam, H_img, W_img)
            if uv is not None:
                exit_cands.append((len(exit_cands) + 1, k, uv))
    if len(exit_cands) < 2:
        return None

    # Compute tight zoomed crop spanning uv_enter + all exit_cands
    all_u = [uv_enter[0]] + [c[2][0] for c in exit_cands]
    all_v = [uv_enter[1]] + [c[2][1] for c in exit_cands]
    cu = 0.5 * (min(all_u) + max(all_u))
    cv = 0.5 * (min(all_v) + max(all_v))
    half = max(56.0, 0.5 * max(max(all_u) - min(all_u), max(all_v) - min(all_v)) + 34.0)
    half = min(half, 0.5 * min(W_img, H_img))
    x0 = int(round(np.clip(cu - half, 0, max(0, W_img - 2 * half))))
    y0 = int(round(np.clip(cv - half, 0, max(0, H_img - 2 * half))))
    x1 = int(round(min(W_img, x0 + 2 * half)))
    y1 = int(round(min(H_img, y0 + 2 * half)))
    crop_w = max(1, x1 - x0)
    crop_h = max(1, y1 - y0)

    tile = 256
    def to_crop(uv):
        return (int(round((uv[0] - x0) * tile / crop_w)), int(round((uv[1] - y0) * tile / crop_h)))

    cols = 3
    rows = (len(sample_ts) + cols - 1) // cols
    strip = Image.new("RGB", (cols * tile, rows * tile), (0, 0, 0))
    palette = [(255, 255, 0), (0, 255, 255), (255, 110, 255), (255, 165, 0), (140, 255, 140), (255, 90, 90)]
    c_pts = [to_crop(c[2]) for c in exit_cands]
    mean_u = float(np.mean([p[0] for p in c_pts]))
    mean_v = float(np.mean([p[1] for p in c_pts]))

    for idx, fi in enumerate(sample_ts):
        crop_im = Image.fromarray(cam_rgb[fi][y0:y1, x0:x1]).resize((tile, tile), Image.BILINEAR)
        d = ImageDraw.Draw(crop_im)
        d.rectangle([0, 0, 145, 16], fill=(0, 0, 0))
        d.text((3, 2), f"frame {fi} ({idx+1}/{len(sample_ts)})", fill=(255, 255, 255))
        if idx == 0:
            u, v = to_crop(uv_enter)
            d.ellipse([u - 16, v - 16, u + 16, v + 16], outline=(0, 255, 0), width=3)
            d.rectangle([max(2, u - 22), max(18, v - 32), min(tile - 2, u + 22), max(32, v - 18)], fill=(0, 0, 0))
            d.text((max(4, u - 18), max(19, v - 31)), "START", fill=(0, 255, 0))
        elif idx == len(sample_ts) - 1:
            for ci, (disp_id, _, uv) in enumerate(exit_cands):
                u, v = to_crop(uv)
                col = palette[ci % len(palette)]
                d.ellipse([u - 14, v - 14, u + 14, v + 14], outline=col, width=3)
                du, dv = u - mean_u, v - mean_v
                nrm = float(np.hypot(du, dv))
                if nrm < 1.0:
                    ang = 2.0 * np.pi * ci / max(1, len(exit_cands))
                    du, dv = np.cos(ang), np.sin(ang)
                else:
                    du, dv = du / nrm, dv / nrm
                lu = int(np.clip(u + du * 30, 14, tile - 20))
                lv = int(np.clip(v + dv * 30, 22, tile - 16))
                d.line([(u, v), (lu, lv)], fill=col, width=2)
                d.rectangle([lu - 9, lv - 8, lu + 11, lv + 8], fill=(0, 0, 0), outline=col)
                d.text((lu - 4, lv - 6), str(disp_id), fill=col)
        strip.paste(crop_im, ((idx % cols) * tile, (idx // cols) * tile))

    valid_disp = [x[0] for x in exit_cands]
    disp_to_tid = {x[0]: x[1] for x in exit_cands}
    prompt = (
        "You are tracking ONE moving container across a zoomed consecutive video sequence (left-to-right, top-to-bottom).\n"
        f"In frame 1 (frame {sample_ts[0]}), the target container is circled in GREEN and labeled START.\n"
        "Middle frames show its continuous motion without overlays.\n"
        f"In the final frame (frame {sample_ts[-1]}), nearby candidate containers are circled and numbered with leader lines: {valid_disp}.\n"
        "Trace the GREEN-circled container smoothly through every frame from frame 1 to the final frame.\n"
        'Return strict JSON: {"exit_id": <number in the final frame>, "confidence": "high|medium|low", "reason": "short explanation"}.'
    )
    out, _ = call_broker_vlm(prompt, [("event_strip.png", _png_bytes(strip))], EVENT_TRACE_SCHEMA,
                             calls_list=calls_list, max_calls=max_calls, effort="high", timeout=110,
                             cache_dir=cache_dir, tag=f"trace_ev_{t0}_{t1}", log=log)
    if not isinstance(out, dict):
        return None
    eid = out.get("exit_id")
    if isinstance(eid, int) and eid in disp_to_tid and out.get("confidence") == "high":
        return disp_to_tid[eid]
    return None
