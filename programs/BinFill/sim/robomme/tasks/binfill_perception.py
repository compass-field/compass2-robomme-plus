"""Geometry-first perception, color classification, and moving-cube tracking for BinFill (table + conveyor)."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from tasks import plus_geo as pg

# Canonical color names and HSV hue centers (degrees, [0, 360))
HUE_CENTERS = {
    "red": 0.0,
    "orange": 38.0,
    "yellow": 60.0,
    "green": 120.0,
    "cyan": 180.0,
    "blue": 240.0,
    "purple": 300.0,
}

COLOR_ALIASES = {
    "red": "red",
    "crimson": "red",
    "scarlet": "red",
    "orange": "orange",
    "amber": "orange",
    "yellow": "yellow",
    "gold": "yellow",
    "green": "green",
    "lime": "green",
    "cyan": "cyan",
    "teal": "cyan",
    "aqua": "cyan",
    "turquoise": "cyan",
    "light blue": "cyan",
    "blue": "blue",
    "navy": "blue",
    "purple": "purple",
    "magenta": "purple",
    "violet": "purple",
    "pink": "purple",
    "white": "white",
    "black": "black",
    "grey": "grey",
    "gray": "grey",
}

NUM_WORDS = {
    "a": 1, "an": 1, "one": 1, "single": 1, "1": 1,
    "two": 2, "2": 2,
    "three": 3, "3": 3,
    "four": 4, "4": 4,
    "five": 5, "5": 5,
    "six": 6, "6": 6,
    "seven": 7, "7": 7,
    "eight": 8, "8": 8,
    "nine": 9, "9": 9,
    "ten": 10, "10": 10,
}


def parse_binfill_instruction(instruction: str) -> tuple[dict[str, int], list[str], bool]:
    """Parse target color counts and preferred order from instruction text.

    Returns (counts_dict, preferred_order, confident).
    """
    text = (instruction or "").lower()
    num_pat = "|".join(sorted(NUM_WORDS.keys(), key=len, reverse=True))
    col_pat = "|".join(sorted(COLOR_ALIASES.keys(), key=len, reverse=True))
    pat = re.compile(rf"\b({num_pat})\s+({col_pat})(?:\s+(?:cube|cubes|block|blocks|object|objects))?\b")
    counts: dict[str, int] = {}
    order: list[str] = []
    matched = 0
    for m in pat.finditer(text):
        n = NUM_WORDS[m.group(1)]
        c = COLOR_ALIASES[m.group(2)]
        counts[c] = counts.get(c, 0) + n
        if c not in order:
            order.append(c)
        matched += 1
    # Guard against unusual phrasing, negations, or unrecognized color synonyms before "cube/block"
    tricky = bool(re.search(r"\b(except|without|not|pair|couple|half|every|each|all|remaining|rest|dozen)\b", text))
    # Count how many "<num> <word> cube/block" clauses appear in the text
    any_clause = re.findall(rf"\b({num_pat})\s+[a-z]+(?:\s+[a-z]+)?\s+(?:cube|cubes|block|blocks|object|objects)\b", text)
    unmatched_clause = len(any_clause) > matched
    confident = (len(counts) > 0 and sum(counts.values()) > 0 and (not tricky) and (not unmatched_clause))
    return counts, order, confident


def rgb_to_hsv(rgb_f: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized RGB [0..255] -> (H in [0,360), S in [0,1], V in [0,1])."""
    r = rgb_f[..., 0] / 255.0
    g = rgb_f[..., 1] / 255.0
    b = rgb_f[..., 2] / 255.0
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    d = mx - mn
    h = np.zeros_like(mx)
    m = d > 1e-6
    mr = m & (mx == r)
    mg = m & (mx == g) & ~mr
    mb = m & ~mr & ~mg
    h[mr] = (60.0 * ((g[mr] - b[mr]) / d[mr])) % 360.0
    h[mg] = 60.0 * ((b[mg] - r[mg]) / d[mg]) + 120.0
    h[mb] = 60.0 * ((r[mb] - g[mb]) / d[mb]) + 240.0
    s = np.divide(d, np.where(mx > 1e-6, mx, 1.0), out=np.zeros_like(mx), where=mx > 1e-6)
    v = mx
    return h, s, v


def hue_dist_deg(h1: float, h2: float) -> float:
    d = abs(float(h1) - float(h2)) % 360.0
    return min(d, 360.0 - d)


def classify_rgb(rgb_med: np.ndarray, wb_gain: Optional[np.ndarray] = None) -> tuple[str, float, tuple[float, float, float]]:
    """Classify a median RGB vector into canonical color name + hue margin (degrees) + (H, S, V).

    Handles dim light cleanly: a dark but saturated pixel (S >= 0.40, max_rgb >= 20) keeps its chromatic hue
    rather than collapsing to black.
    """
    raw = np.asarray(rgb_med, dtype=float).ravel()[:3]
    if wb_gain is not None:
        corr = np.clip(raw * np.asarray(wb_gain, dtype=float), 0.0, 255.0)
    else:
        corr = raw
    h, s, v = rgb_to_hsv(corr[None, :])
    H, S, V = float(h[0]), float(s[0]), float(v[0])
    if S < 0.28 or (V < 0.07 and S < 0.45):
        if V < 0.22:
            return "black", 0.0, (H, S, V)
        if V > 0.72:
            return "white", 0.0, (H, S, V)
        return "grey", 0.0, (H, S, V)
    dists = sorted([(hue_dist_deg(H, hc), name) for name, hc in HUE_CENTERS.items()])
    best_d, best_name = dists[0]
    second_d = dists[1][0]
    margin = 0.5 * (second_d - best_d)
    return best_name, float(margin), (H, S, V)


def backproject_frame(fr: pg.Frame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Backproject Frame depth into world coordinates (H, W, 3) and validity mask (H, W)."""
    rgb = np.asarray(fr.rgb)[..., :3]
    depth = np.asarray(fr.depth, dtype=np.float64)
    if depth.ndim == 3:
        depth = depth[..., 0]
    pos = depth > 0
    if not np.any(pos):
        return rgb, np.zeros(depth.shape + (3,), dtype=np.float64), np.zeros(depth.shape, dtype=bool)
    scale = 0.001 if float(np.median(depth[pos])) > 20.0 else 1.0
    z = depth * scale
    H, W = z.shape
    if fr.K is not None:
        K = np.asarray(fr.K, dtype=np.float64)
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    else:
        fx = fy = W * 0.5
        cx = W * 0.5
        cy = H * 0.5
    u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    xc = (u - cx) * z / fx
    yc = (v - cy) * z / fy
    pts_c = np.stack([xc, yc, z], axis=-1)
    ext = np.asarray(fr.extrinsic, dtype=np.float64)
    R = ext[:3, :3]
    t = ext[:3, 3]
    pts_w = np.einsum("ij,hwj->hwi", R.T, pts_c - t)
    valid = (z > 0.05) & (z < 2.8) & np.isfinite(pts_w).all(axis=-1)
    return rgb, pts_w, valid


def robot_pixel_mask(fr: pg.Frame, pts_w: np.ndarray, valid: np.ndarray, margin: float = 0.018) -> np.ndarray:
    """Boolean mask of pixels belonging to the Panda robot, using plus_geo FK capsules."""
    if fr.q is None or fr.eef is None:
        return np.zeros(valid.shape, dtype=bool)
    try:
        flat_pts = pts_w[valid]
        m_flat = pg._robot_mask(flat_pts, fr.q, fr.eef, fr.finger, margin=margin)
        out = np.zeros(valid.shape, dtype=bool)
        out[valid] = m_flat
        return out
    except Exception:
        return np.zeros(valid.shape, dtype=bool)


def estimate_white_balance(rgb: np.ndarray, pts_w: np.ndarray, valid: np.ndarray,
                           rob_mask: np.ndarray, belt_mask: Optional[np.ndarray] = None) -> tuple[np.ndarray, float]:
    """Estimate multiplicative RGB white-balance gain from neutral white/grey references (robot or belt)."""
    ref_pixels = []
    if belt_mask is not None and int(belt_mask.sum()) > 500:
        bp = rgb[belt_mask].astype(float)
        lum = bp.mean(axis=1)
        keep = (lum > 30) & (lum < 230)
        if keep.sum() > 200:
            ref_pixels.append(np.median(bp[keep], axis=0))
    if rob_mask is not None:
        rm = rob_mask & valid & (pts_w[..., 2] > 0.12)
        if int(rm.sum()) > 150:
            rp = rgb[rm].astype(float)
            lum = rp.mean(axis=1)
            q75 = np.percentile(lum, 75)
            keep = lum >= max(35.0, q75)
            if keep.sum() > 50:
                ref_pixels.append(np.median(rp[keep], axis=0))
    if not ref_pixels:
        return np.ones(3, dtype=float), 0.0
    ref = np.mean(ref_pixels, axis=0)
    mean_c = float(np.mean(ref))
    if mean_c < 15.0:
        return np.ones(3, dtype=float), 0.0
    gain = mean_c / np.maximum(ref, 1.0)
    gain = np.clip(gain, 0.55, 1.85)
    tint_strength = float(np.max(np.abs(gain - 1.0)))
    if tint_strength < 0.08:
        return np.ones(3, dtype=float), tint_strength
    return gain, tint_strength


@dataclass
class BeltInfo:
    present: bool = False
    x_min: float = -0.35
    x_max: float = 0.25
    y_min: float = -0.35
    y_max: float = 0.35
    z_surface: float = 0.0
    area_cm2: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    vel_ready: bool = False
    vel_samples: int = 0


@dataclass
class FixtureInfo:
    kind: str  # "bin" or "button"
    xy: np.ndarray
    top_z: float
    area_cm2: float
    rim_minus_in: float
    in_lum: float
    confidence: float
    bbox: list[int] = field(default_factory=list)


@dataclass
class CubeDet:
    xy: np.ndarray
    z_top: float
    area_cm2: float
    color: str
    hue_margin: float
    hsv: tuple[float, float, float]
    rgb: list[float]
    on_belt: bool
    yaw: float = 0.0
    yaw_valid: bool = True
    bbox: list[int] = field(default_factory=list)


@dataclass
class SceneLayout:
    table_z: float
    belt: BeltInfo
    bin_info: Optional[FixtureInfo]
    button_info: Optional[FixtureInfo]
    wb_gain: np.ndarray
    tint_strength: float
    mean_lum: float
    candidates: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def fit_table_z(pts_w: np.ndarray, valid: np.ndarray, rob_mask: np.ndarray) -> float:
    m = valid & (~rob_mask) & (pts_w[..., 2] > -0.05) & (pts_w[..., 2] < 0.08)
    if int(m.sum()) < 200:
        return 0.0
    zv = pts_w[m, 2]
    hist, edges = np.histogram(zv, bins=130, range=(-0.05, 0.08))
    peak = int(np.argmax(hist))
    z0 = 0.5 * (edges[peak] + edges[peak + 1])
    inliers = zv[np.abs(zv - z0) < 0.005]
    return float(np.median(inliers)) if len(inliers) > 50 else float(z0)


def detect_belt(pts_w: np.ndarray, valid: np.ndarray, rob_mask: np.ndarray, table_z: float) -> tuple[BeltInfo, Optional[np.ndarray]]:
    """Detect a large raised flat conveyor belt slab above the table (without merging nearby fixtures)."""
    m = (
        valid
        & (~rob_mask)
        & (pts_w[..., 0] > -0.35) & (pts_w[..., 0] < 0.35)
        & (pts_w[..., 1] > -0.45) & (pts_w[..., 1] < 0.45)
        & (pts_w[..., 2] > table_z + 0.007) & (pts_w[..., 2] < table_z + 0.045)
    )
    if int(m.sum()) < 2500:
        return BeltInfo(present=False, z_surface=table_z), None
    # Find dominant flat surface height FIRST so taller fixtures (bin/button) never bridge into belt
    zv = pts_w[m, 2]
    hist, edges = np.histogram(zv, bins=40, range=(table_z + 0.006, table_z + 0.046))
    pk = int(np.argmax(hist))
    z_pk = 0.5 * (edges[pk] + edges[pk + 1])
    flat_m = m & (np.abs(pts_w[..., 2] - z_pk) < 0.005)
    if int(flat_m.sum()) < 2000:
        return BeltInfo(present=False, z_surface=table_z), None
    cell = 0.008
    x0, y0 = -0.40, -0.50
    nx, ny = 100, 125
    ix = np.clip(((pts_w[flat_m, 0] - x0) / cell).astype(int), 0, nx - 1)
    iy = np.clip(((pts_w[flat_m, 1] - y0) / cell).astype(int), 0, ny - 1)
    grid = np.zeros((nx, ny), dtype=bool)
    grid[ix, iy] = True
    # Slight opening removes thin bridges to nearby fixtures; then label
    grid_open = ndimage.binary_opening(grid, iterations=1)
    lbl, ncomp = ndimage.label(grid_open)
    best_c, best_area = 0, 0.0
    for c in range(1, ncomp + 1):
        area = float((lbl == c).sum()) * (cell * 100) ** 2
        if area > best_area:
            best_area, best_c = area, c
    if best_area < 400.0:
        return BeltInfo(present=False, z_surface=table_z), None
    # Dilate back 1 cell within original grid so edges stay accurate without bridging
    cm = ndimage.binary_dilation(lbl == best_c, iterations=1) & grid
    px_ix = np.clip(((pts_w[..., 0] - x0) / cell).astype(int), 0, nx - 1)
    px_iy = np.clip(((pts_w[..., 1] - y0) / cell).astype(int), 0, ny - 1)
    surf_m = flat_m & cm[px_ix, px_iy]
    if int(surf_m.sum()) < 1500:
        return BeltInfo(present=False, z_surface=table_z), None
    spts = pts_w[surf_m]
    z_surf = float(np.median(spts[:, 2]))
    bx0, bx1 = float(np.percentile(spts[:, 0], 1)), float(np.percentile(spts[:, 0], 99))
    by0, by1 = float(np.percentile(spts[:, 1], 1)), float(np.percentile(spts[:, 1], 99))
    return BeltInfo(
        present=True, x_min=bx0, x_max=bx1, y_min=by0, y_max=by1,
        z_surface=z_surf, area_cm2=best_area,
    ), surf_m


def _bbox_of_mask(mask: np.ndarray) -> list[int]:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return [0, 0, 0, 0]
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def fit_scene_layout(fr: pg.Frame) -> SceneLayout:
    """Fit table plane, conveyor belt, bin, button, and white balance from a front RGB-D frame."""
    rgb, pts_w, valid = backproject_frame(fr)
    rob_mask = robot_pixel_mask(fr, pts_w, valid, margin=0.018)
    table_z = fit_table_z(pts_w, valid, rob_mask)
    belt, belt_surf_mask = detect_belt(pts_w, valid, rob_mask, table_z)
    wb_gain, tint = estimate_white_balance(rgb, pts_w, valid, rob_mask, belt_surf_mask)
    mean_lum = float(rgb[valid & (~rob_mask)].mean()) if np.any(valid & (~rob_mask)) else float(rgb.mean())

    warnings: list[str] = []
    sc = pg.detect(fr, white_balance=False)
    bins: list[FixtureInfo] = []
    buttons: list[FixtureInfo] = []
    candidates: list[dict] = []

    for ob in sc.objects:
        area_cm2 = float(ob.area * 1e4)
        if area_cm2 > 300.0:
            continue
        cx, cy = float(ob.xy[0]), float(ob.xy[1])
        if belt.present and (belt.x_min - 0.01 <= cx <= belt.x_max + 0.01) and (belt.y_min - 0.01 <= cy <= belt.y_max + 0.01):
            continue
        d_xy = np.hypot(pts_w[..., 0] - cx, pts_w[..., 1] - cy)
        m_local = valid & (~rob_mask) & (d_xy < 0.070)
        m_in = m_local & (d_xy < 0.022)
        m_rim = m_local & (d_xy >= 0.024) & (d_xy <= 0.056)
        if int(m_in.sum()) < 8 or int(m_rim.sum()) < 15:
            continue
        z_in = float(np.median(pts_w[m_in, 2]))
        z_rim = float(np.percentile(pts_w[m_rim, 2], 90))
        rim_minus_in = z_rim - z_in
        in_lum = float(np.median(rgb[m_in].mean(axis=1)))
        col_name, _, (_, sat_in, _) = classify_rgb(np.median(rgb[m_in], axis=0), wb_gain)
        candidates.append({
            "id": ob.id, "xy": [round(cx, 4), round(cy, 4)], "top": round(float(ob.top), 4),
            "area_cm2": round(area_cm2, 1), "rim_minus_in": round(rim_minus_in, 4),
            "in_lum": round(in_lum, 1), "bbox": list(ob.bbox), "color": col_name,
        })

        # Bin signature: hollow square hole (rim higher than interior) and dark interior
        if area_cm2 >= 42.0 and (rim_minus_in >= 0.008 or (rim_minus_in >= 0.002 and in_lum < 25.0)):
            # Use top-rim bounding box midpoint (eliminates both oblique front-wall bias and far-corner hole occlusion!)
            m_rim_hi = m_local & (pts_w[..., 2] >= z_rim - 0.008)
            if int(m_rim_hi.sum()) >= 20:
                rp = pts_w[m_rim_hi]
                bin_xy = np.array([
                    0.5 * (float(np.percentile(rp[:, 0], 2)) + float(np.percentile(rp[:, 0], 98))),
                    0.5 * (float(np.percentile(rp[:, 1], 2)) + float(np.percentile(rp[:, 1], 98))),
                ], dtype=float)
            else:
                bin_xy = np.array([cx, cy], dtype=float)
            score = 1.0 + 25.0 * max(0.0, rim_minus_in) + (0.6 if in_lum < 30.0 else 0.0)
            bins.append(FixtureInfo("bin", bin_xy, float(z_rim - table_z), area_cm2, rim_minus_in, in_lum, score, list(ob.bbox)))
            continue

        # Button signature: solid raised circular cap on wider base
        if area_cm2 >= 28.0 and area_cm2 <= 95.0 and rim_minus_in <= -0.006 and (z_in - table_z) >= 0.020:
            z_cap_hi = float(np.percentile(pts_w[m_local, 2], 96))
            m_cap = m_local & (pts_w[..., 2] >= z_cap_hi - 0.005)
            if int(m_cap.sum()) >= 10:
                cp = pts_w[m_cap]
                btn_xy = np.array([
                    0.5 * (float(np.percentile(cp[:, 0], 5)) + float(np.percentile(cp[:, 0], 95))),
                    0.5 * (float(np.percentile(cp[:, 1], 5)) + float(np.percentile(cp[:, 1], 95))),
                ], dtype=float)
            else:
                btn_xy = np.array([cx, cy], dtype=float)
            score = 1.0 + 25.0 * max(0.0, -rim_minus_in) + (0.5 if sat_in < 0.35 else 0.0)
            buttons.append(FixtureInfo("button", btn_xy, float(z_cap_hi - table_z), area_cm2, rim_minus_in, in_lum, score, list(ob.bbox)))

    bins.sort(key=lambda f: f.confidence, reverse=True)
    buttons.sort(key=lambda f: f.confidence, reverse=True)
    bin_info = bins[0] if bins else None
    button_info = buttons[0] if buttons else None
    if bin_info is None:
        warnings.append("bin_not_found")
    if button_info is None:
        warnings.append("button_not_found")
    if bin_info and button_info and np.linalg.norm(bin_info.xy - button_info.xy) < 0.08:
        warnings.append("bin_button_too_close")
    if len(bins) >= 2 and (bins[0].confidence - bins[1].confidence) < 0.35:
        warnings.append("bin_ambiguous")
    if len(buttons) >= 2 and (buttons[0].confidence - buttons[1].confidence) < 0.35:
        warnings.append("button_ambiguous")

    return SceneLayout(
        table_z=table_z, belt=belt, bin_info=bin_info, button_info=button_info,
        wb_gain=wb_gain, tint_strength=tint, mean_lum=mean_lum,
        candidates=candidates, warnings=warnings,
    )


def estimate_square_yaw(xy_pts: np.ndarray) -> float:
    """Estimate orientation of a 2D square point cloud in [-pi/4, pi/4) via minimum bounding-box area."""
    if len(xy_pts) < 10:
        return 0.0
    c = xy_pts - np.median(xy_pts, axis=0)
    best_a, best_ang = 1e9, 0.0
    for deg in np.linspace(-45.0, 42.5, 36):
        rad = float(np.deg2rad(deg))
        co, si = np.cos(rad), np.sin(rad)
        rx = c[:, 0] * co + c[:, 1] * si
        ry = -c[:, 0] * si + c[:, 1] * co
        w = float(np.percentile(rx, 96) - np.percentile(rx, 4))
        h = float(np.percentile(ry, 96) - np.percentile(ry, 4))
        area = w * h
        if area < best_a:
            best_a, best_ang = area, rad
    return float(best_ang)


def detect_cubes(fr: pg.Frame, layout: SceneLayout, expected_area_cm2: float = 16.5) -> list[CubeDet]:
    """Detect individual cubes on the table AND/OR conveyor belt, robot-masked and fixture-excluded."""
    rgb, pts_w, valid = backproject_frame(fr)
    rob_mask = robot_pixel_mask(fr, pts_w, valid, margin=0.016)
    base_m = valid & (~rob_mask)

    if layout.bin_info is not None:
        bx, by = layout.bin_info.xy
        base_m &= (np.hypot(pts_w[..., 0] - bx, pts_w[..., 1] - by) > 0.072)
    if layout.button_info is not None:
        bx, by = layout.button_info.xy
        base_m &= (np.hypot(pts_w[..., 0] - bx, pts_w[..., 1] - by) > 0.055)

    z_base = np.full(valid.shape, layout.table_z, dtype=np.float64)
    if layout.belt.present:
        b = layout.belt
        in_belt = (
            (pts_w[..., 0] >= b.x_min - 0.015) & (pts_w[..., 0] <= b.x_max + 0.015)
            & (pts_w[..., 1] >= b.y_min - 0.015) & (pts_w[..., 1] <= b.y_max + 0.015)
        )
        z_base = np.where(in_belt, b.z_surface, layout.table_z)

    h_above = pts_w[..., 2] - z_base
    cube_px = (
        base_m
        & (h_above >= 0.014) & (h_above <= 0.062)
        & (pts_w[..., 0] > -0.44) & (pts_w[..., 0] < 0.36)
        & (pts_w[..., 1] > -0.45) & (pts_w[..., 1] < 0.45)
    )
    if int(cube_px.sum()) < 15:
        return []

    # 6mm grid + 8-connectivity matches front-camera pixel pitch at back row (x <= -0.05)
    # so distant rotated cubes stay single unfragmented components instead of horizontal stripes.
    cell = 0.006
    x0, y0 = -0.44, -0.45
    nx, ny = 134, 150
    px_ix = np.clip(((pts_w[..., 0] - x0) / cell).astype(int), 0, nx - 1)
    px_iy = np.clip(((pts_w[..., 1] - y0) / cell).astype(int), 0, ny - 1)

    grid = np.zeros((nx, ny), dtype=bool)
    grid[px_ix[cube_px], px_iy[cube_px]] = True
    lbl, ncomp = ndimage.label(grid, structure=np.ones((3, 3), dtype=int))
    dets: list[CubeDet] = []

    def _emit_component(comp_grid: np.ndarray):
        area_cm2 = float(comp_grid.sum()) * (cell * 100) ** 2
        if area_cm2 < 5.0 or area_cm2 > 52.0:
            return
        pm = cube_px & comp_grid[px_ix, px_iy]
        if int(pm.sum()) < 8:
            return
        pw = pts_w[pm]
        z95 = float(np.percentile(pw[:, 2], 95))
        hb_med = float(np.median(z_base[pm]))
        top_h = z95 - hb_med
        if top_h < 0.024 or top_h > 0.060:
            return
        top_m = pw[:, 2] >= z95 - 0.008
        if int(top_m.sum()) < 5:
            top_m = np.ones(len(pw), dtype=bool)
        top_xy = np.median(pw[top_m, :2], axis=0)
        yaw_valid = bool(int(top_m.sum()) >= 16 and area_cm2 >= 11.0)
        yaw = estimate_square_yaw(pw[top_m, :2]) if yaw_valid else 0.0
        cols = rgb[pm][top_m]
        _, sats, _ = rgb_to_hsv(cols.astype(float))
        sat_keep = sats >= np.percentile(sats, 40)
        med_rgb = np.median(cols[sat_keep], axis=0) if np.any(sat_keep) else np.median(cols, axis=0)
        cname, h_margin, hsv = classify_rgb(med_rgb, layout.wb_gain)
        on_belt = bool(
            layout.belt.present
            and (layout.belt.x_min - 0.02 <= top_xy[0] <= layout.belt.x_max + 0.02)
            and (layout.belt.y_min - 0.02 <= top_xy[1] <= layout.belt.y_max + 0.02)
        )
        dets.append(CubeDet(
            xy=top_xy.astype(float), z_top=z95, area_cm2=area_cm2,
            color=cname, hue_margin=h_margin, hsv=hsv,
            rgb=med_rgb.round(1).tolist(), on_belt=on_belt,
            yaw=yaw, yaw_valid=yaw_valid, bbox=_bbox_of_mask(pm),
        ))

    for c in range(1, ncomp + 1):
        cm = lbl == c
        area_cm2 = float(cm.sum()) * (cell * 100) ** 2
        if area_cm2 < 5.0:
            continue
        if area_cm2 > 31.0:
            eroded = ndimage.binary_erosion(cm, iterations=1)
            elbl, en = ndimage.label(eroded)
            if en >= 2:
                _, nearest = ndimage.distance_transform_edt(elbl == 0, return_indices=True)
                assign = elbl[nearest[0], nearest[1]]
                for sub_id in range(1, en + 1):
                    _emit_component(cm & (assign == sub_id))
                continue
            elif area_cm2 > 40.0:
                k = max(2, int(round(area_cm2 / 20.0)))
                coords = np.argwhere(cm).astype(float)
                mean_c = coords.mean(axis=0)
                _, _, vt = np.linalg.svd(coords - mean_c, full_matrices=False)
                proj = (coords - mean_c) @ vt[0]
                edges = np.linspace(proj.min(), proj.max() + 1e-6, k + 1)
                for j in range(k):
                    sub = np.zeros_like(cm)
                    sel = coords[(proj >= edges[j]) & (proj < edges[j + 1])].astype(int)
                    if len(sel) > 0:
                        sub[sel[:, 0], sel[:, 1]] = True
                        _emit_component(sub)
                continue
        _emit_component(cm)
    return dets


def classify_held_cube_wrist(wrist_rgb: np.ndarray, wb_gain: Optional[np.ndarray] = None) -> tuple[str, float, float, list[float]]:
    """Inspect the bottom-center of the wrist camera image to identify the color of a held cube.

    Returns (color_name, hue_margin, sat_frac, med_rgb).
    """
    H, W = wrist_rgb.shape[:2]
    v0, v1 = int(H * 0.78), int(H * 0.99)
    u0, u1 = int(W * 0.36), int(W * 0.64)
    patch = wrist_rgb[v0:v1, u0:u1, :3].reshape(-1, 3).astype(float)
    if wb_gain is not None:
        patch_wb = np.clip(patch * np.asarray(wb_gain, dtype=float), 0.0, 255.0)
    else:
        patch_wb = patch
    _, s, v = rgb_to_hsv(patch_wb)
    chrom = (s >= 0.62) & (v >= 0.14)
    sat_frac = float(chrom.mean())
    if sat_frac < 0.08:
        chrom = (s >= 0.42) & (v >= 0.12)
        sat_frac = float(chrom.mean())
    if int(chrom.sum()) < 15:
        med = np.median(patch, axis=0)
        return "unknown", 0.0, sat_frac, med.round(1).tolist()
    s_thr = np.percentile(s[chrom], 50)
    pure = chrom & (s >= s_thr)
    med_raw = np.median(patch[pure], axis=0)
    cname, margin, _ = classify_rgb(med_raw, wb_gain)
    return cname, margin, sat_frac, med_raw.round(1).tolist()


def refine_fixture_wrist(fr_wrist: pg.Frame, kind: str, approx_xy: np.ndarray, table_z: float) -> Optional[np.ndarray]:
    """Refine bin or button XY using the top-down wrist camera (eliminates oblique front-camera parallax)."""
    if fr_wrist is None or fr_wrist.depth is None or fr_wrist.extrinsic is None:
        return None
    rgb, pts_w, valid = backproject_frame(fr_wrist)
    d = np.hypot(pts_w[..., 0] - approx_xy[0], pts_w[..., 1] - approx_xy[1])
    local = valid & (d < 0.065) & (pts_w[..., 2] < table_z + 0.09)
    if int(local.sum()) < 40:
        return None
    if kind == "button":
        z95 = float(np.percentile(pts_w[local, 2], 95))
        if z95 < table_z + 0.020:
            return None
        cap = local & (pts_w[..., 2] >= z95 - 0.005)
        if int(cap.sum()) < 25:
            return None
        xy = np.median(pts_w[cap, :2], axis=0)
    elif kind == "bin":
        lum = rgb.mean(axis=-1)
        z90 = float(np.percentile(pts_w[local, 2], 90))
        hole = local & (lum < 35.0) & (pts_w[..., 2] < z90 - 0.008)
        if int(hole.sum()) < 40:
            return None
        xy = np.median(pts_w[hole, :2], axis=0)
    else:
        return None
    if float(np.linalg.norm(xy - approx_xy)) > 0.035:
        return None
    return xy.astype(float)


@dataclass
class CubeTrack:
    tid: int
    xy: np.ndarray
    vx: float
    vy: float
    z_top: float
    color: str
    hue_margin: float
    on_belt: bool
    first_step: int
    last_step: int
    age: int = 1
    missed: int = 0
    color_votes: dict[str, int] = field(default_factory=dict)
    hist_xy: list[tuple[int, np.ndarray]] = field(default_factory=list)
    yaw: float = 0.0
    hist_yaw: list[float] = field(default_factory=list)

    @property
    def best_yaw(self) -> float:
        """Circular mean modulo pi/2 of recent yaw estimates in [-pi/4, pi/4)."""
        if not self.hist_yaw:
            return float(self.yaw)
        ang4 = 4.0 * np.asarray(self.hist_yaw, dtype=float)
        return float(0.25 * np.arctan2(np.mean(np.sin(ang4)), np.mean(np.cos(ang4))))

    @property
    def best_color(self) -> str:
        if not self.color_votes:
            return self.color
        return max(self.color_votes.items(), key=lambda kv: kv[1])[0]

    def predict(self, step: int, global_vel: Optional[np.ndarray] = None) -> np.ndarray:
        dt = max(0, step - self.last_step)
        if global_vel is not None and self.on_belt:
            v = global_vel
        else:
            v = np.array([self.vx, self.vy], dtype=float)
        return self.xy + v * dt


class CubeTracker:
    """Multi-frame tracker for static and moving cubes with global belt velocity estimation."""

    def __init__(self, belt: BeltInfo):
        self.belt = belt
        self.tracks: dict[int, CubeTrack] = {}
        self.next_id = 1
        self.vel_history: list[np.ndarray] = []
        self.merges = 0
        self.last_step = -1

    @property
    def global_vel(self) -> np.ndarray:
        return np.array([self.belt.vx, self.belt.vy], dtype=float)

    def update(self, step: int, dets: list[CubeDet]) -> list[CubeTrack]:
        self.last_step = step
        active_ids = list(self.tracks.keys())
        used_dets = set()
        gvel = self.global_vel if self.belt.vel_ready else None

        if active_ids and dets:
            cost = np.full((len(active_ids), len(dets)), 1e3, dtype=float)
            for i, tid in enumerate(active_ids):
                tr = self.tracks[tid]
                pred = tr.predict(step, gvel)
                dt = max(1, step - tr.last_step)
                gate = min(0.085, 0.035 + 0.005 * dt)
                for j, d in enumerate(dets):
                    dist = float(np.linalg.norm(d.xy - pred))
                    if dist <= gate:
                        col_pen = 0.0 if d.color == tr.best_color else 0.015
                        cost[i, j] = dist + col_pen
            rows, cols = linear_sum_assignment(cost)
            for r, c in zip(rows, cols):
                if cost[r, c] < 100.0:
                    tid = active_ids[r]
                    d = dets[c]
                    tr = self.tracks[tid]
                    dt = max(1, step - tr.last_step)
                    disp = d.xy - tr.xy
                    if dt <= 10:
                        iv = disp / dt
                        alpha = 0.35 if tr.age > 2 else 0.6
                        tr.vx = (1 - alpha) * tr.vx + alpha * float(iv[0])
                        tr.vy = (1 - alpha) * tr.vy + alpha * float(iv[1])
                        if d.on_belt and np.linalg.norm(iv) < 0.020:
                            self.vel_history.append(iv)
                            if len(self.vel_history) > 120:
                                self.vel_history.pop(0)
                    tr.xy = d.xy.copy()
                    tr.z_top = 0.7 * tr.z_top + 0.3 * d.z_top
                    tr.color = d.color
                    tr.hue_margin = max(tr.hue_margin, d.hue_margin)
                    tr.on_belt = d.on_belt
                    tr.last_step = step
                    tr.age += 1
                    tr.missed = 0
                    tr.color_votes[d.color] = tr.color_votes.get(d.color, 0) + 1
                    tr.hist_xy.append((step, d.xy.copy()))
                    if len(tr.hist_xy) > 30:
                        tr.hist_xy.pop(0)
                    if d.yaw_valid:
                        tr.yaw = float(d.yaw)
                        tr.hist_yaw.append(float(d.yaw))
                        if len(tr.hist_yaw) > 12:
                            tr.hist_yaw.pop(0)
                    used_dets.add(c)

        for tid in list(self.tracks.keys()):
            tr = self.tracks[tid]
            if tr.last_step < step:
                tr.missed += 1
                pred = tr.predict(step, gvel)
                off_belt = (
                    tr.on_belt and self.belt.present and (
                        pred[1] < self.belt.y_min - 0.03 or pred[1] > self.belt.y_max + 0.03
                        or pred[0] < self.belt.x_min - 0.03 or pred[0] > self.belt.x_max + 0.03
                    )
                )
                if tr.missed > 15 or off_belt:
                    del self.tracks[tid]

        for j, d in enumerate(dets):
            if j in used_dets:
                continue
            tid = self.next_id
            self.next_id += 1
            vx0 = self.belt.vx if (d.on_belt and self.belt.vel_ready) else 0.0
            vy0 = self.belt.vy if (d.on_belt and self.belt.vel_ready) else 0.0
            self.tracks[tid] = CubeTrack(
                tid=tid, xy=d.xy.copy(), vx=vx0, vy=vy0, z_top=d.z_top,
                color=d.color, hue_margin=d.hue_margin, on_belt=d.on_belt,
                first_step=step, last_step=step, age=1, missed=0,
                color_votes={d.color: 1}, hist_xy=[(step, d.xy.copy())],
                yaw=float(d.yaw) if d.yaw_valid else 0.0,
                hist_yaw=[float(d.yaw)] if d.yaw_valid else [],
            )

        slopes = []
        for tr in self.tracks.values():
            if len(tr.hist_xy) >= 4 and (tr.on_belt or not self.belt.present):
                t0, p0 = tr.hist_xy[0]
                t1, p1 = tr.hist_xy[-1]
                if t1 - t0 >= 4:
                    slopes.append((p1 - p0) / (t1 - t0))
        if len(slopes) >= 2:
            arr_v = np.array(slopes)
            med_v = np.median(arr_v, axis=0)
            speed = float(np.linalg.norm(med_v))
            if speed > 0.0005 or self.belt.present:
                self.belt.vx = float(med_v[0])
                self.belt.vy = float(med_v[1])
                self.belt.vel_samples = len(slopes)
                self.belt.vel_ready = True
        elif len(self.vel_history) >= 6:
            arr_v = np.array(self.vel_history[-40:])
            med_v = np.median(arr_v, axis=0)
            self.belt.vx = float(med_v[0])
            self.belt.vy = float(med_v[1])
            self.belt.vel_samples = len(self.vel_history)
            self.belt.vel_ready = True

        return list(self.tracks.values())
