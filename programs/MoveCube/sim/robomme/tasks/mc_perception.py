"""Geometry-first, multi-view (front + wrist) perception for MoveCube (Original & Plus).

Strictly uses public observations (RGB-D, camera intrinsics/extrinsics, robot joint state).
Handles all 5 Plus methods (hook, poke, scoop, ball, cue) + 3 Original methods (peg_push,
gripper_push, grasp_putdown), including dim/tinted/recolored appearance variations.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.ndimage import binary_dilation, label

DEFAULT_K = np.array([[128.0, 0.0, 128.0], [0.0, 128.0, 128.0], [0.0, 0.0, 1.0]], dtype=float)


@dataclass
class RampInfo:
    toe_xy: np.ndarray
    heel_xy: np.ndarray
    downhill: np.ndarray       # unit 2D vector pointing down the ramp
    uphill: np.ndarray         # unit 2D vector pointing up the ramp
    perp: np.ndarray           # unit 2D vector perpendicular to downhill ([-dy, dx])
    grade_deg: float
    slope: float
    length_xy: float
    width: float
    z_max: float
    plane_coef: np.ndarray     # [A, B, C] where z = A*x + B*y + C
    s_min: float               # min projection along uphill
    s_max: float               # max projection along uphill
    w_min: float               # min projection along perp
    w_max: float               # max projection along perp

    def z_at(self, xy) -> float:
        return float(self.plane_coef[0] * xy[0] + self.plane_coef[1] * xy[1] + self.plane_coef[2])

    def contains_xy(self, pts_xy: np.ndarray, margin: float = 0.015) -> np.ndarray:
        s = pts_xy @ self.uphill
        w = pts_xy @ self.perp
        return (s >= self.s_min - margin) & (s <= self.s_max + margin) & (w >= self.w_min - margin) & (w <= self.w_max + margin)


@dataclass
class CueInfo:
    grip_xy: np.ndarray
    grip_z: float              # recommended TCP grasp height (~0.115 m)
    grip_z_max: float
    pivot_xy: np.ndarray
    parked_dir: np.ndarray     # unit 2D vector from grip through pivot toward tip
    grip_radius: float         # |grip_xy - pivot_xy|
    tip_dist: float
    pivot_source: str = "collar"


@dataclass
class BallInfo:
    xy: np.ndarray
    radius: float
    z_max: float
    score: float = 1.0


@dataclass
class ToolInfo:
    kind: str                  # "hook" | "poke" | "scoop" | "orig_peg"
    handle_xy: np.ndarray
    u_tool: np.ndarray         # unit 2D vector from handle toward head/tip
    yaw: float
    tip_dist: float            # distance from handle_xy to farthest tip of tool
    pan_center_dist: float     # distance from handle_xy to head/pan center
    head_width: float
    head_area_cm2: float
    head_fill: float
    handle_z_max: float
    head_lat: float = 0.0      # signed lateral offset of head/pocket center along v_tool = [-u_tool[1], u_tool[0]]
    candidate_id: int = 0


@dataclass
class SceneState:
    is_plus: bool
    cube_xy: Optional[np.ndarray]
    cube_z_max: float
    target_xy: Optional[np.ndarray]
    ramp: Optional[RampInfo]
    ball: Optional[BallInfo]
    cue: Optional[CueInfo]
    tools: list[ToolInfo] = field(default_factory=list)
    table_rgb: np.ndarray = field(default_factory=lambda: np.array([150.0, 95.0, 58.0]))
    warnings: list[str] = field(default_factory=list)

    def tool_by_kind(self, kind: str) -> Optional[ToolInfo]:
        for t in self.tools:
            if t.kind == kind:
                return t
        return None


def unproject_view(depth_mm: np.ndarray, K: Optional[np.ndarray], ext: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unproject 2D depth map (mm) to world 3D points (H, W, 3) and valid mask."""
    if depth_mm is None or ext is None:
        return np.zeros((0, 0, 3)), np.zeros((0, 0), dtype=bool)
    d = np.asarray(depth_mm)
    if d.ndim == 3:
        d = d[..., 0]
    H, W = d.shape
    Km = DEFAULT_K if K is None else np.asarray(K, dtype=float)
    if Km.shape != (3, 3):
        Km = DEFAULT_K
    valid = (d > 50) & (d < 3000)
    z = d.astype(float) / 1000.0
    vs, us = np.mgrid[0:H, 0:W]
    x_c = (us - Km[0, 2]) * z / Km[0, 0]
    y_c = (vs - Km[1, 2]) * z / Km[1, 1]
    pts_c = np.stack([x_c, y_c, z], axis=-1)
    R = np.asarray(ext[:3, :3], dtype=float)
    t = np.asarray(ext[:3, 3], dtype=float)
    pts_w = (pts_c - t[None, None, :]) @ R
    return pts_w, valid


def _estimate_wb_gain(rgb: np.ndarray, pts_w: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Estimate per-channel white-balance gain from tabletop wood median (handles dim, bright, warm, cool tints)."""
    m_tab = valid & (np.abs(pts_w[..., 2]) < 0.008) & (np.abs(pts_w[..., 0]) < 0.45) & (np.abs(pts_w[..., 1]) < 0.45)
    if m_tab.sum() < 100:
        return np.ones(3, dtype=float)
    tab_med = np.median(rgb[m_tab].astype(float), axis=0)
    # Reference RoboMME wood table median RGB
    ref = np.array([155.0, 96.0, 58.0], dtype=float)
    # If table looks achromatic (e.g. unseen grey/white table), only normalize overall brightness
    if float(np.max(tab_med) - np.min(tab_med)) < 22.0:
        mean_v = float(np.mean(tab_med))
        if 70.0 <= mean_v <= 165.0:
            return np.ones(3, dtype=float)
        return np.full(3, float(np.clip(115.0 / max(mean_v, 10.0), 0.55, 2.5)), dtype=float)
    # Check if already close to normal wood lighting
    rel_err = np.abs(tab_med - ref) / ref
    if float(np.max(rel_err)) < 0.25:
        return np.ones(3, dtype=float)
    gain = np.clip(ref / np.maximum(tab_med, 12.0), 0.55, 2.5)
    return gain


def _table_rgb_stats(rgb_all: np.ndarray, pts_all: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = (np.abs(pts_all[:, 2]) < 0.006) & (np.abs(pts_all[:, 0]) < 0.45) & (np.abs(pts_all[:, 1]) < 0.45)
    if m.sum() < 100:
        return np.array([155.0, 96.0, 58.0]), np.array([30.0, 22.0, 18.0])
    c = rgb_all[m].astype(float)
    return np.median(c, axis=0), np.maximum(np.std(c, axis=0), 12.0)


def _detect_ramp(pts_all: np.ndarray, rgb_all: np.ndarray) -> Optional[RampInfo]:
    """Geometry-first inclined ramp detector using 5mm upper-envelope grid + IRLS plane fit."""
    # Filter to tabletop region below robot arm home height
    m = (pts_all[:, 2] > 0.008) & (pts_all[:, 2] < 0.26) & (np.abs(pts_all[:, 0]) < 0.62) & (np.abs(pts_all[:, 1]) < 0.62)
    pts = pts_all[m]
    rgb = rgb_all[m].astype(float)
    if len(pts) < 100:
        return None

    # Build 5mm 2D grid taking max z per cell (upper envelope eliminates vertical ramp side walls!)
    cell = 0.005
    x0, y0 = -0.62, -0.62
    N = int(round(1.24 / cell)) + 1
    ix = np.clip(((pts[:, 0] - x0) / cell).astype(int), 0, N - 1)
    iy = np.clip(((pts[:, 1] - y0) / cell).astype(int), 0, N - 1)
    flat = ix * N + iy

    # Sort by z ascending so last write per cell is max z
    order = np.argsort(pts[:, 2])
    pts_s, rgb_s, flat_s = pts[order], rgb[order], flat[order]
    uniq_flat, last_idx = np.unique(flat_s, return_index=False), None
    # Fast max-z lookup using reverse unique
    rev_u, rev_i = np.unique(flat_s[::-1], return_index=True)
    idx_max = len(flat_s) - 1 - rev_i
    top_pts = pts_s[idx_max]
    top_rgb = rgb_s[idx_max]
    top_ix = rev_u // N
    top_iy = rev_u % N

    # Candidate ramp cells: elevated z > 0.015 m (exclude small objects by connected component area >= 100 cm^2 = 400 cells)
    occ = np.zeros((N, N), dtype=bool)
    hi = top_pts[:, 2] > 0.014
    occ[top_ix[hi], top_iy[hi]] = True
    lbl, n = label(binary_dilation(occ, iterations=1))

    best_ramp = None
    best_score = -1.0
    # Also check blue-biased component in case ramp is right next to another object
    cand_masks = []
    for k in range(1, n + 1):
        comp_cells = (lbl[top_ix, top_iy] == k) & hi
        if comp_cells.sum() >= 300:  # >= 75 cm^2
            cand_masks.append(("geom", comp_cells))
    blue_m = hi & (top_rgb[:, 2] > top_rgb[:, 0] + 18) & (top_rgb[:, 2] > 90)
    if blue_m.sum() >= 250:
        cand_masks.append(("blue", blue_m))

    for tag, cm in cand_masks:
        cp = top_pts[cm]
        if len(cp) < 150:
            continue
        # Plane fit z = A x + B y + C with IRLS (3 iterations)
        inl = cp
        coef = np.zeros(3)
        for thr in (0.015, 0.008, 0.005):
            if len(inl) < 60:
                break
            X = np.column_stack([inl[:, 0], inl[:, 1], np.ones(len(inl))])
            coef, _, _, _ = np.linalg.lstsq(X, inl[:, 2], rcond=None)
            res = np.abs(np.column_stack([cp[:, 0], cp[:, 1], np.ones(len(cp))]) @ coef - cp[:, 2])
            inl = cp[res < thr]
        if len(inl) < 120:
            continue
        inlier_frac = len(inl) / len(cp)
        grad = coef[:2]
        slope = float(np.linalg.norm(grad))
        if not (0.12 <= slope <= 1.35) or inlier_frac < 0.50:
            continue
        uphill = grad / slope
        downhill = -uphill
        perp = np.array([-downhill[1], downhill[0]])
        s_up = inl[:, :2] @ uphill
        s_perp = inl[:, :2] @ perp
        s_min, s_max = float(np.percentile(s_up, 2)), float(np.percentile(s_up, 98))
        w_min, w_max = float(np.percentile(s_perp, 2)), float(np.percentile(s_perp, 98))
        s_toe = -float(coef[2]) / slope
        # Ensure s_toe is near s_min (within 6 cm)
        if abs(s_toe - s_min) > 0.08:
            s_toe = s_min
        length_xy = float(s_max - s_toe)
        width = float(w_max - w_min)
        if length_xy < 0.09 or width < 0.09 or length_xy > 0.45 or width > 0.45:
            continue
        c_perp = 0.5 * (w_min + w_max)
        toe_xy = s_toe * uphill + c_perp * perp
        heel_xy = s_max * uphill + c_perp * perp
        z_max = float(np.percentile(inl[:, 2], 98))
        score = len(inl) * inlier_frac * (1.2 if tag == "blue" else 1.0)
        if score > best_score:
            best_score = score
            best_ramp = RampInfo(
                toe_xy=toe_xy,
                heel_xy=heel_xy,
                downhill=downhill,
                uphill=uphill,
                perp=perp,
                grade_deg=float(np.rad2deg(np.arctan(slope))),
                slope=slope,
                length_xy=length_xy,
                width=width,
                z_max=z_max,
                plane_coef=coef,
                s_min=min(s_toe, s_min),
                s_max=s_max,
                w_min=w_min,
                w_max=w_max,
            )
    return best_ramp


def _detect_cue(pts_all: np.ndarray, rgb_all: np.ndarray, ramp: Optional[RampInfo],
                cube_xy: Optional[np.ndarray], target_xy: Optional[np.ndarray]) -> Optional[CueInfo]:
    """Geometry-first cue fixture detector: vertical grip (z ~ 0.14m) outside ramp + shaft + pivot collar."""
    m = (pts_all[:, 2] > 0.078) & (pts_all[:, 2] < 0.168) & (np.abs(pts_all[:, 0]) < 0.58) & (np.abs(pts_all[:, 1]) < 0.58)
    if ramp is not None:
        m = m & (~ramp.contains_xy(pts_all[:, :2], margin=0.022))
    pg = pts_all[m]
    if len(pg) < 20:
        return None
    # Cluster in 1cm 2D grid to isolate narrow vertical grip pillar
    cell = 0.01
    x0, y0 = -0.60, -0.60
    N = 121
    ix = np.clip(((pg[:, 0] - x0) / cell).astype(int), 0, N - 1)
    iy = np.clip(((pg[:, 1] - y0) / cell).astype(int), 0, N - 1)
    grid = np.zeros((N, N), dtype=bool)
    grid[ix, iy] = True
    lbl, n = label(binary_dilation(grid, iterations=1))
    best_pg = None
    for k in range(1, n + 1):
        mk = lbl[ix, iy] == k
        pk = pg[mk]
        if len(pk) < 20:
            continue
        span = np.ptp(pk[:, :2], axis=0)
        if max(span) > 0.10 or pk[:, 2].max() < 0.105:
            continue
        if best_pg is None or len(pk) > len(best_pg):
            best_pg = pk
    if best_pg is None:
        return None

    z_max = float(np.percentile(best_pg[:, 2], 98))
    top_p = best_pg[best_pg[:, 2] > z_max - 0.020]
    grip_xy = np.median(top_p[:, :2], axis=0) if len(top_p) >= 5 else np.median(best_pg[:, :2], axis=0)
    grip_z = float(np.clip(z_max - 0.025, 0.095, 0.125))

    # Trace cue shaft + pivot collar radiating from grip_xy (outside ramp & cube!)
    m_rod = (pts_all[:, 2] > 0.013) & (pts_all[:, 2] < 0.062) & (np.abs(pts_all[:, 0]) < 0.60) & (np.abs(pts_all[:, 1]) < 0.60)
    if ramp is not None:
        m_rod = m_rod & (~ramp.contains_xy(pts_all[:, :2], margin=0.012))
    if cube_xy is not None:
        m_rod = m_rod & (np.linalg.norm(pts_all[:, :2] - cube_xy[None, :], axis=1) > 0.038)
    pr = pts_all[m_rod]
    dv = pr[:, :2] - grip_xy[None, :]
    d_g = np.linalg.norm(dv, axis=1)
    in_ring = (d_g > 0.030) & (d_g < 0.38)
    pr, dv, d_g = pr[in_ring], dv[in_ring], d_g[in_ring]
    if len(pr) < 15:
        return None

    # Angular histogram (2-deg bins, smoothed) to find parked cue axis
    ang = np.arctan2(dv[:, 1], dv[:, 0])
    bins = np.linspace(-np.pi, np.pi, 181)
    hist, edges = np.histogram(ang, bins=bins)
    # Circular boxcar smooth width 3
    hist_s = np.roll(hist, -1) + hist + np.roll(hist, 1)
    best_bin = int(np.argmax(hist_s))
    best_ang = 0.5 * (edges[best_bin] + edges[best_bin + 1])
    u_cue = np.array([np.cos(best_ang), np.sin(best_ang)])
    v_cue = np.array([-u_cue[1], u_cue[0]])
    along = dv @ u_cue
    lat = np.abs(dv @ v_cue)
    on_ray = (along > 0.025) & (along < 0.38) & (lat < 0.025)
    if on_ray.sum() < 10:
        return None
    # Refine u_cue by weighted PCA / least-squares line through grip_xy
    ray_dv = dv[on_ray]
    # Fit line through origin (grip_xy)
    _, _, vt = np.linalg.svd(ray_dv)
    u_ref = vt[0]
    if float(np.dot(u_ref, u_cue)) < 0:
        u_ref = -u_ref
    u_cue = u_ref / (np.linalg.norm(u_ref) + 1e-9)
    v_cue = np.array([-u_cue[1], u_cue[0]])
    along = dv @ u_cue
    lat = np.abs(dv @ v_cue)
    on_ray = (along > 0.025) & (along < 0.38) & (lat < 0.025)
    tip_dist = float(np.percentile(along[on_ray], 98))

    # Pivot collar: localized bump z in [0.036, 0.058] along ray at distance [0.045, 0.145] from grip!
    m_piv = (along > 0.045) & (along < 0.145) & (lat < 0.028) & (pr[:, 2] > 0.036) & (pr[:, 2] < 0.058)
    piv_source = "collar"
    if m_piv.sum() >= 10:
        piv_pts = pr[m_piv]
        # Take median of upper-z collar points (z > p50)
        z_cut = float(np.percentile(piv_pts[:, 2], 40))
        piv_xy = np.median(piv_pts[piv_pts[:, 2] >= z_cut, :2], axis=0)
    else:
        # Geometric fallback: intersect parked cue ray with target->cube line!
        piv_xy = None
        if cube_xy is not None and target_xy is not None:
            u_ct = target_xy - cube_xy
            n_ct = float(np.linalg.norm(u_ct))
            if n_ct > 0.03:
                u_ct = u_ct / n_ct
                # Solve grip_xy + s * u_cue = cube_xy - t * u_ct
                A = np.column_stack([u_cue, u_ct])
                if abs(np.linalg.det(A)) > 0.15:
                    st = np.linalg.solve(A, cube_xy - grip_xy)
                    if 0.05 <= st[0] <= 0.14:
                        piv_xy = grip_xy + st[0] * u_cue
                        piv_source = "ray_intersect"
        if piv_xy is None:
            piv_xy = grip_xy + 0.085 * u_cue
            piv_source = "default_offset"

    grip_radius = float(np.linalg.norm(piv_xy - grip_xy))
    return CueInfo(
        grip_xy=grip_xy,
        grip_z=grip_z,
        grip_z_max=z_max,
        pivot_xy=piv_xy,
        parked_dir=u_cue,
        grip_radius=grip_radius,
        tip_dist=tip_dist,
        pivot_source=piv_source,
    )


def _detect_cube(pts_all: np.ndarray, rgb_all: np.ndarray, ramp: Optional[RampInfo],
                 cue: Optional[CueInfo], prev_xy: Optional[np.ndarray] = None,
                 allow_elevated: bool = False) -> tuple[Optional[np.ndarray], float]:
    """Detect the red cube (with color-adaptive + geometry fallback)."""
    z_hi = 0.28 if allow_elevated else 0.062
    m = (pts_all[:, 2] > 0.008) & (pts_all[:, 2] < z_hi) & (np.abs(pts_all[:, 0]) < 0.58) & (np.abs(pts_all[:, 1]) < 0.58)
    if ramp is not None and not allow_elevated:
        m = m & (~ramp.contains_xy(pts_all[:, :2], margin=0.004))
    if cue is not None:
        m = m & (np.linalg.norm(pts_all[:, :2] - cue.grip_xy[None, :], axis=1) > 0.035)
    pts = pts_all[m]
    rgb = rgb_all[m].astype(float)
    if len(pts) < 10:
        return None, 0.0

    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    # Primary: strong red (works across normal, dim, bright, warm/cool tint via relative redness)
    redness = r - 0.5 * (g + b)
    rel_red = redness / (r + g + b + 15.0)
    m_red = (redness > 45.0) & (rel_red > 0.22) & (r > g + 35.0) & (r > b + 35.0)
    if m_red.sum() < 12:
        # Relaxed redness for dark/tinted scenes
        m_red = (redness > 25.0) & (rel_red > 0.16) & (r > g + 18.0) & (r > b + 18.0)
    if m_red.sum() >= 10:
        pr = pts[m_red]
        # Cluster in 1cm grid to reject stray red noise
        cell = 0.01
        x0, y0 = -0.60, -0.60
        N = 121
        ix = np.clip(((pr[:, 0] - x0) / cell).astype(int), 0, N - 1)
        iy = np.clip(((pr[:, 1] - y0) / cell).astype(int), 0, N - 1)
        grid = np.zeros((N, N), dtype=bool)
        grid[ix, iy] = True
        lbl, n = label(binary_dilation(grid, iterations=1))
        best_c, best_sc = None, -1e9
        for k in range(1, n + 1):
            pk = pr[lbl[ix, iy] == k]
            if len(pk) < 10:
                continue
            c = np.median(pk, axis=0)
            span = np.ptp(pk[:, :2], axis=0)
            z_top = float(np.percentile(pk[:, 2], 95))
            z_med = float(np.median(pk[:, 2]))
            if max(span) > 0.10 or z_top < 0.024 or z_med < 0.013:
                continue
            sc = float(len(pk))
            if prev_xy is not None:
                sc -= 200.0 * float(np.linalg.norm(c[:2] - prev_xy))
            if sc > best_sc:
                best_sc = sc
                best_c = pk
        if best_c is not None:
            return np.median(best_c[:, :2], axis=0), float(np.percentile(best_c[:, 2], 95))

    # Geometry-only fallback (e.g. grey/recolored cube): compact ~4cm square block with z_top ~ 0.04m
    m_blk = (pts[:, 2] > 0.012) & (pts[:, 2] < 0.052)
    pb = pts[m_blk]
    if len(pb) < 20:
        return None, 0.0
    cell = 0.006
    x0, y0 = -0.60, -0.60
    N = 201
    ix = np.clip(((pb[:, 0] - x0) / cell).astype(int), 0, N - 1)
    iy = np.clip(((pb[:, 1] - y0) / cell).astype(int), 0, N - 1)
    grid = np.zeros((N, N), dtype=bool)
    grid[ix, iy] = True
    lbl, n = label(grid)
    best_c, best_sc = None, -1e9
    for k in range(1, n + 1):
        pk = pb[lbl[ix, iy] == k]
        if len(pk) < 20:
            continue
        span = np.ptp(pk[:, :2], axis=0)
        z_top = float(np.percentile(pk[:, 2], 95))
        if not (0.025 <= min(span) <= 0.065 and 0.025 <= max(span) <= 0.070 and 0.032 <= z_top <= 0.049):
            continue
        c = np.median(pk[:, :2], axis=0)
        sc = -abs(z_top - 0.040) * 100.0 - abs(max(span) - 0.042) * 50.0
        if prev_xy is not None:
            sc -= 20.0 * float(np.linalg.norm(c - prev_xy))
        if sc > best_sc:
            best_sc = sc
            best_c = (c, z_top)
    return best_c if best_c is not None else (None, 0.0)


def _detect_target(pts_all: np.ndarray, rgb_all: np.ndarray, ramp: Optional[RampInfo],
                   cube_xy: Optional[np.ndarray], table_rgb: np.ndarray) -> Optional[np.ndarray]:
    """Detect the flat purple/white bullseye target on the table (with recolor fallback)."""
    m = (pts_all[:, 2] > -0.015) & (pts_all[:, 2] < 0.016) & (np.abs(pts_all[:, 0]) < 0.55) & (np.abs(pts_all[:, 1]) < 0.55)
    if ramp is not None:
        m = m & (~ramp.contains_xy(pts_all[:, :2], margin=0.012))
    if cube_xy is not None:
        m = m & (np.linalg.norm(pts_all[:, :2] - cube_xy[None, :], axis=1) > 0.035)
    pts = pts_all[m]
    rgb = rgb_all[m].astype(float)
    if len(pts) < 15:
        return None
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    # Primary: purple/magenta signature (high R & B relative to G)
    m_purp = ((r - g) > 16.0) & ((b - g) > 20.0) & (b > 85.0) & (r > 70.0)
    if m_purp.sum() < 12:
        # Relaxed for dim/tinted scenes
        m_purp = ((b - g) > 12.0) & ((r - g) > 8.0) & (b > 55.0)
    if m_purp.sum() >= 10:
        pp = pts[m_purp]
        # Cluster in 1cm grid
        cell = 0.01
        x0, y0 = -0.60, -0.60
        N = 121
        ix = np.clip(((pp[:, 0] - x0) / cell).astype(int), 0, N - 1)
        iy = np.clip(((pp[:, 1] - y0) / cell).astype(int), 0, N - 1)
        grid = np.zeros((N, N), dtype=bool)
        grid[ix, iy] = True
        lbl, n = label(binary_dilation(grid, iterations=1))
        best_p = None
        for k in range(1, n + 1):
            pk = pp[lbl[ix, iy] == k]
            if len(pk) < 8:
                continue
            span = np.ptp(pk[:, :2], axis=0)
            if max(span) > 0.10:
                continue
            if best_p is None or len(pk) > len(best_p):
                best_p = pk
        if best_p is not None:
            return np.median(best_p[:, :2], axis=0)

    # Fallback: bright white/cool flat disc distinct from brown wood table (e.g. recolored target)
    diff = np.linalg.norm(rgb - table_rgb[None, :], axis=1)
    # Specifically white ring pixels have high b relative to wood table
    m_flat = (diff > 55.0) & (b > table_rgb[2] + 40.0) & (pts[:, 2] > 0.002) & (pts[:, 2] < 0.013)
    if m_flat.sum() >= 15:
        pf = pts[m_flat]
        return np.median(pf[:, :2], axis=0)
    return None


def _detect_ball(pts_all: np.ndarray, rgb_all: np.ndarray, ramp: Optional[RampInfo],
                 cube_xy: Optional[np.ndarray], cue: Optional[CueInfo]) -> Optional[BallInfo]:
    """Detect the yellow ball (and measure its radius from depth z_max / 2)."""
    m = (pts_all[:, 2] > 0.008) & (pts_all[:, 2] < 0.080) & (np.abs(pts_all[:, 0]) < 0.58) & (np.abs(pts_all[:, 1]) < 0.58)
    if ramp is not None:
        m = m & (~ramp.contains_xy(pts_all[:, :2], margin=0.010))
    if cube_xy is not None:
        m = m & (np.linalg.norm(pts_all[:, :2] - cube_xy[None, :], axis=1) > 0.032)
    if cue is not None:
        m = m & (np.linalg.norm(pts_all[:, :2] - cue.grip_xy[None, :], axis=1) > 0.035)
    pts = pts_all[m]
    rgb = rgb_all[m].astype(float)
    if len(pts) < 15:
        return None
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    # Primary: yellow sphere (high R and G, low B, R and G close)
    m_yel = (r > 110) & (g > 90) & (b < 95) & ((r - b) > 45) & ((g - b) > 35) & (np.abs(r - g) < 60)
    if m_yel.sum() < 12:
        m_yel = ((r - b) > 30) & ((g - b) > 22) & (np.abs(r - g) < 55) & (r > 70)
    if m_yel.sum() >= 12:
        py = pts[m_yel]
        cell = 0.01
        x0, y0 = -0.60, -0.60
        N = 121
        ix = np.clip(((py[:, 0] - x0) / cell).astype(int), 0, N - 1)
        iy = np.clip(((py[:, 1] - y0) / cell).astype(int), 0, N - 1)
        grid = np.zeros((N, N), dtype=bool)
        grid[ix, iy] = True
        lbl, n = label(binary_dilation(grid, iterations=1))
        best_b = None
        for k in range(1, n + 1):
            pk = py[lbl[ix, iy] == k]
            if len(pk) < 12:
                continue
            span = np.ptp(pk[:, :2], axis=0)
            z_top = float(np.percentile(pk[:, 2], 98))
            if max(span) > 0.095 or z_top < 0.028 or z_top > 0.078:
                continue
            if best_b is None or len(pk) > len(best_b):
                best_b = pk
        if best_b is not None:
            z_max = float(np.percentile(best_b[:, 2], 98))
            rad = float(np.clip(z_max / 2.0, 0.016, 0.036))
            # Top dome pixels give most accurate xy center (unbiased by front-camera side view!)
            top_b = best_b[best_b[:, 2] > z_max - 0.012]
            xy = np.median(top_b[:, :2], axis=0) if len(top_b) >= 6 else np.median(best_b[:, :2], axis=0)
            return BallInfo(xy=xy, radius=rad, z_max=z_max, score=float(len(best_b)))
    return None


def _detect_tools(pts_all: np.ndarray, rgb_all: np.ndarray, ramp: Optional[RampInfo],
                  cube_xy: Optional[np.ndarray], target_xy: Optional[np.ndarray],
                  ball: Optional[BallInfo], cue: Optional[CueInfo],
                  table_rgb: np.ndarray, table_std: np.ndarray) -> list[ToolInfo]:
    """Detect all handheld tools (hook, poke, scoop, or original RoboMME peg) from merged front+wrist RGB-D."""
    # Exclude known non-tool structures
    valid = (np.abs(pts_all[:, 0]) < 0.60) & (np.abs(pts_all[:, 1]) < 0.60) & (pts_all[:, 2] > -0.005) & (pts_all[:, 2] < 0.060)
    if ramp is not None:
        valid = valid & (~ramp.contains_xy(pts_all[:, :2], margin=0.014))
    if cube_xy is not None:
        valid = valid & (np.linalg.norm(pts_all[:, :2] - cube_xy[None, :], axis=1) > 0.036)
    if target_xy is not None:
        valid = valid & (np.linalg.norm(pts_all[:, :2] - target_xy[None, :], axis=1) > 0.038)
    if ball is not None:
        valid = valid & (np.linalg.norm(pts_all[:, :2] - ball.xy[None, :], axis=1) > ball.radius + 0.018)
    if cue is not None:
        # Exclude cue shaft & grip band
        dv_c = pts_all[:, :2] - cue.grip_xy[None, :]
        along_c = dv_c @ cue.parked_dir
        lat_c = np.abs(dv_c @ np.array([-cue.parked_dir[1], cue.parked_dir[0]]))
        on_cue = (along_c > -0.04) & (along_c < cue.tip_dist + 0.04) & (lat_c < 0.035)
        valid = valid & (~on_cue)

    pts = pts_all[valid]
    rgb = rgb_all[valid].astype(float)
    if len(pts) < 20:
        return []

    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]

    # Step 1: Find Plus handles: relative teal mask UNION geometry-first elevated rectangular handle blocks (z > 0.0175m)
    tot_c = r + g + b + 15.0
    m_teal = (pts[:, 2] > 0.008) & (pts[:, 2] < 0.038) & (((g - r) / tot_c) > 0.035) & (((b - r) / tot_c) > 0.020) & (g > 40.0)
    cell = 0.004
    x0, y0 = -0.60, -0.60
    N = int(round(1.20 / cell)) + 1

    def _cluster_handles(mask_h, max_L=0.13):
        ph = pts[mask_h]
        if len(ph) < 15:
            return []
        ix = np.clip(((ph[:, 0] - x0) / cell).astype(int), 0, N - 1)
        iy = np.clip(((ph[:, 1] - y0) / cell).astype(int), 0, N - 1)
        grid = np.zeros((N, N), dtype=bool)
        grid[ix, iy] = True
        lbl, n = label(binary_dilation(grid, iterations=1))
        out = []
        for k in range(1, n + 1):
            pk = ph[lbl[ix, iy] == k]
            if len(pk) < 18:
                continue
            z_top = float(np.percentile(pk[:, 2], 95))
            z_med = float(np.median(pk[:, 2]))
            if not (0.016 <= z_top <= 0.038) or z_med < 0.011:
                continue
            # Use top-surface points (z > z_top - 0.010) for unbiased xy centroid and PCA
            ptop = pk[pk[:, 2] > z_top - 0.010]
            if len(ptop) < 10:
                ptop = pk
            c = np.median(ptop[:, :2], axis=0)
            xy = ptop[:, :2] - c[None, :]
            cov = np.cov(xy.T) if len(xy) > 3 else np.eye(2)
            evals, evecs = np.linalg.eigh(cov)
            axis = evecs[:, 1]
            L = float(np.ptp(xy @ axis))
            W = float(np.ptp(xy @ evecs[:, 0]))
            if 0.030 <= L <= max_L and 0.008 <= W <= 0.048:
                out.append((c, axis, L, W, z_top))
        return out

    handles = _cluster_handles(m_teal)
    is_plus_style = len(handles) > 0 or ramp is not None or ball is not None or cue is not None

    # Original RoboMME orange peg detection if no Plus handles/fixtures found
    if not is_plus_style:
        m_peg = (pts[:, 2] > 0.008) & (pts[:, 2] < 0.035)
        peg_handles = _cluster_handles(m_peg, max_L=0.28)
        tools = []
        for idx, (c, axis, L, W, z_top) in enumerate(peg_handles, start=1):
            tools.append(ToolInfo(
                kind="orig_peg",
                handle_xy=c,
                u_tool=axis / (np.linalg.norm(axis) + 1e-9),
                yaw=float(np.arctan2(axis[1], axis[0])),
                tip_dist=L / 2.0,
                pan_center_dist=0.0,
                head_width=W,
                head_area_cm2=L * W * 1e4,
                head_fill=0.85,
                handle_z_max=z_top,
                candidate_id=idx,
            ))
        return tools

    # Geometry-first rectangular handle fallback ONLY when teal handle detection finds nothing (e.g. greyscale/recolored),
    # with strict aspect >= 1.6 so spherical poke ball-tips are never misclassified as handles!
    if len(handles) == 0:
        m_geo_h = (pts[:, 2] > 0.0195) & (pts[:, 2] < 0.036)
        for gh in _cluster_handles(m_geo_h, max_L=0.085):
            hc, axis, hL, hW, hz = gh
            if hL >= 0.038 and hW <= 0.034 and (hL / max(hW, 0.005)) >= 1.60:
                if all(np.linalg.norm(hc - eh[0]) > 0.045 for eh in handles):
                    handles.append(gh)

    # Step 2: Depth-first elevated tool map (z > 0.0065m avoids all flat wood-table shadows/reflections!)
    is_elev = (pts[:, 2] > 0.0065) & (pts[:, 2] < 0.055)
    ps = pts[is_elev]
    if len(ps) < 20:
        return []
    ix_s = np.clip(((ps[:, 0] - x0) / cell).astype(int), 0, N - 1)
    iy_s = np.clip(((ps[:, 1] - y0) / cell).astype(int), 0, N - 1)
    surf_grid = np.zeros((N, N), dtype=bool)
    surf_grid[ix_s, iy_s] = True
    gx_s, gy_s = np.where(surf_grid)
    surf_xy = np.column_stack([x0 + (gx_s + 0.5) * cell, y0 + (gy_s + 0.5) * cell])

    tools = []
    # For each handle, trace both +axis and -axis corridors (strip width ±0.075 m, length up to 0.44 m)
    for h_idx, (hc, axis, hL, hW, hz) in enumerate(handles, start=1):
        axis = axis / (np.linalg.norm(axis) + 1e-9)
        best_dir = None
        best_score = -1.0
        for sign in (+1.0, -1.0):
            u = sign * axis
            v = np.array([-u[1], u[0]])
            rel = surf_xy - hc[None, :]
            along = rel @ u
            lat = rel @ v
            # Check rod corridor right in front of handle (along in [0.03, 0.14], |lat| < 0.020)
            rod_m = (along > 0.030) & (along < 0.140) & (np.abs(lat) < 0.022)
            # Exclude other handles from corridor scoring!
            for j, (ohc, *_rest) in enumerate(handles):
                if j == h_idx - 1:
                    continue
                rod_m = rod_m & (np.linalg.norm(surf_xy - ohc[None, :], axis=1) > 0.032)
            sc = float(rod_m.sum())
            if sc > best_score:
                best_score = sc
                best_dir = u
        if best_dir is None or best_score < 2:
            continue
        u = best_dir
        v = np.array([-u[1], u[0]])
        rel = surf_xy - hc[None, :]
        along = rel @ u
        lat = rel @ v

        # Isolate connected tool cells starting from handle along +u (up to 0.44 m, |lat| < 0.085 m)
        # Mask out other handles and narrow gap between parallel tools (clip |lat| dynamically to half dist to neighbor handle!)
        lat_cap = 0.082
        for j, (ohc, *_rest) in enumerate(handles):
            if j == h_idx - 1:
                continue
            d_o = np.linalg.norm(ohc - hc)
            lat_o = abs(float((ohc - hc) @ v))
            along_o = float((ohc - hc) @ u)
            if abs(along_o) < 0.12 and lat_o > 0.03:
                lat_cap = min(lat_cap, max(0.030, lat_o * 0.55))

        # Use tight lat_cap along the shaft (along < 0.16m) to avoid neighboring handles,
        # and slightly wider allowance (up to 0.068m) at the far head so U-hooks are never clipped!
        # Also explicitly exclude cells within 2.5cm of any OTHER handle!
        not_other_h = np.ones(len(surf_xy), dtype=bool)
        for j, (ohc, *_rest) in enumerate(handles):
            if j != h_idx - 1:
                not_other_h &= (np.linalg.norm(surf_xy - ohc[None, :], axis=1) > 0.032)
        in_corr = not_other_h & (along > -0.04) & (along < 0.44) & (
            ((along < 0.16) & (np.abs(lat) < lat_cap)) |
            ((along >= 0.16) & (np.abs(lat) < min(0.068, max(lat_cap, 0.058))))
        )
        corr_grid = np.zeros((N, N), dtype=bool)
        corr_grid[gx_s[in_corr], gy_s[in_corr]] = True
        # Dilate by 2 cells (8mm) to bridge thin silver rod depth gaps
        corr_d = binary_dilation(corr_grid, iterations=1)
        clbl, cn = label(corr_d)
        # Find component containing handle center
        hix = int(np.clip((hc[0] - x0) / cell, 0, N - 1))
        hiy = int(np.clip((hc[1] - y0) / cell, 0, N - 1))
        hid = int(clbl[hix, hiy])
        if hid == 0:
            # Find nearest labeled cell to handle
            near = in_corr & (np.hypot(along, lat) < 0.035)
            if near.any():
                ids = clbl[gx_s[near], gy_s[near]]
                ids = ids[ids > 0]
                hid = int(np.bincount(ids).argmax()) if len(ids) else 0
        if hid == 0:
            continue
        t_mask = in_corr & (clbl[gx_s, gy_s] == hid)
        if t_mask.sum() < 15:
            continue

        # Bridge small thin-rod gaps (< 5cm) to capture ball-tip / hook-head along the same ray!
        cur_max = float(np.percentile(along[t_mask], 99))
        bridge = in_corr & (along > cur_max - 0.01) & (along < min(0.43, cur_max + 0.08)) & (np.abs(lat) < 0.035)
        if bridge.sum() >= 3:
            t_mask = t_mask | bridge
        t_along = along[t_mask]
        t_lat = lat[t_mask]
        tip_dist = float(np.percentile(t_along, 99))
        if tip_dist < 0.06:
            continue

        # Refine u strictly along the SHAFT (avoiding asymmetric hook heads that tilt handle->head by 3-7 deg!)
        shaft_m = (t_along > 0.06) & (t_along < max(0.10, tip_dist - 0.085)) & (np.abs(t_lat) < 0.024)
        if tip_dist >= 0.17 and shaft_m.sum() >= 6:
            sh_far = shaft_m & (t_along > max(0.08, (tip_dist - 0.085) * 0.55))
            ref_pts = surf_xy[t_mask][sh_far] if sh_far.sum() >= 4 else surf_xy[t_mask][shaft_m]
            u2 = np.median(ref_pts, axis=0) - hc
            if np.linalg.norm(u2) > 0.05:
                u = u2 / np.linalg.norm(u2)
                v = np.array([-u[1], u[0]])
                t_along = (surf_xy[t_mask] - hc[None, :]) @ u
                t_lat = (surf_xy[t_mask] - hc[None, :]) @ v
                tip_dist = float(np.percentile(t_along, 99))
        else:
            # Short tools (e.g. scoop): symmetric head -> refine via handle -> head centroid
            far_m = t_along > max(0.05, tip_dist - 0.075)
            if far_m.sum() >= 5:
                head_xy_mean = surf_xy[t_mask][far_m].mean(axis=0)
                u2 = head_xy_mean - hc
                if np.linalg.norm(u2) > 0.05:
                    u = u2 / np.linalg.norm(u2)
                    v = np.array([-u[1], u[0]])
                    t_along = (surf_xy[t_mask] - hc[None, :]) @ u
                    t_lat = (surf_xy[t_mask] - hc[None, :]) @ v
                    tip_dist = float(np.percentile(t_along, 99))

        # Measure head shape & signed lateral offset in last 7.5 cm of tool!
        head_m = t_along > (tip_dist - 0.075)
        h_along = t_along[head_m]
        h_lat = t_lat[head_m]
        if len(h_lat) >= 4:
            lat_lo = float(np.percentile(h_lat, 2))
            lat_hi = float(np.percentile(h_lat, 98))
            head_w = lat_hi - lat_lo
            raw_lat = 0.5 * (lat_lo + lat_hi)
            # Exact midpoint of empty C-pocket interior between shaft inner wall (+r) and far prong inner wall (lat_hi - r) is 0.5 * lat_hi!
            if abs(raw_lat) >= 0.010:
                pocket_mid = 0.5 * lat_hi if raw_lat > 0 else 0.5 * lat_lo
                head_lat = float(np.clip(pocket_mid, -0.045, 0.045))
            else:
                head_lat = 0.0
        else:
            head_w = 0.02
            head_lat = 0.0
        head_l = max(0.015, float(np.percentile(h_along, 98) - np.percentile(h_along, 2))) if len(h_along) >= 4 else 0.02
        head_area_cm2 = float(head_m.sum() * (cell * 100.0) ** 2)
        head_fill = head_area_cm2 / max(1.0, (head_w * 100.0) * (head_l * 100.0))
        pan_center_dist = float(np.median(h_along)) if len(h_along) else tip_dist - 0.03

        # Check interior of head bounding box in ALL table points (z > -0.002) for solid salmon/pale pan floor vs wood!
        rel_all = pts[:, :2] - hc[None, :]
        al_all = rel_all @ u
        la_all = rel_all @ v
        in_pan_box = (al_all > tip_dist - 0.068) & (al_all < tip_dist - 0.012) & (np.abs(la_all) < max(0.020, head_w * 0.35))
        pan_floor_frac = 0.0
        if in_pan_box.sum() >= 10:
            pc_rgb = rgb[in_pan_box]
            # Pan floor is lighter & higher-B salmon/peach/grey than dark brown wood (wood has low B ~ 55, pan has B > 95 & R > 150)
            is_pan = (pc_rgb[:, 0] > table_rgb[0] + 15.0) & (pc_rgb[:, 2] > table_rgb[2] + 35.0)
            pan_floor_frac = float(is_pan.mean())

        # Classify: scoop vs hook vs poke!
        # poke: narrow ball tip (head_w < 0.048m)
        # scoop: short (tip_dist < 0.22m) + wide head (head_w >= 0.050m) + solid pan floor (pan_floor_frac > 0.35 or tip_dist < 0.195)
        # hook: wide open U-head (head_w >= 0.048m), longer rod or hollow wood interior
        if tip_dist < 0.175 and (head_w >= 0.032 or pan_floor_frac > 0.20):
            kind = "scoop"
        elif head_w < 0.048:
            kind = "poke"
        elif tip_dist < 0.225 and (pan_floor_frac > 0.30 or tip_dist < 0.195):
            kind = "scoop"
        else:
            kind = "hook"

        tools.append(ToolInfo(
            kind=kind,
            handle_xy=hc,
            u_tool=u,
            yaw=float(np.arctan2(u[1], u[0])),
            tip_dist=tip_dist,
            pan_center_dist=pan_center_dist,
            head_width=head_w,
            head_area_cm2=head_area_cm2,
            head_fill=round(float(pan_floor_frac if kind == 'scoop' else min(1.0, head_fill)), 2),
            handle_z_max=hz,
            head_lat=head_lat if kind == "hook" else 0.0,
            candidate_id=h_idx,
        ))
    return tools


def parse_scene(front_rgb, front_depth, front_ext,
                wrist_rgb=None, wrist_depth=None, wrist_ext=None,
                K_front=None, K_wrist=None,
                prev_cube_xy=None) -> SceneState:
    """Parse full tabletop scene from front (+ optional wrist) RGB-D."""
    warnings = []
    pts_list, rgb_list = [], []

    wrist_flags = []
    if front_rgb is not None and front_depth is not None and front_ext is not None:
        pf, vf = unproject_view(front_depth, K_front, front_ext)
        if vf.any():
            gain_f = _estimate_wb_gain(front_rgb, pf, vf)
            rgb_f = np.clip(front_rgb.astype(float) * gain_f[None, None, :], 0, 255)
            pts_list.append(pf[vf])
            rgb_list.append(rgb_f[vf])
            wrist_flags.append(np.zeros(int(vf.sum()), dtype=bool))
    if wrist_rgb is not None and wrist_depth is not None and wrist_ext is not None:
        pw, vw = unproject_view(wrist_depth, K_wrist, wrist_ext)
        if vw.any():
            gain_w = _estimate_wb_gain(wrist_rgb, pw, vw)
            rgb_w = np.clip(wrist_rgb.astype(float) * gain_w[None, None, :], 0, 255)
            pts_list.append(pw[vw])
            rgb_list.append(rgb_w[vw])
            wrist_flags.append(np.ones(int(vw.sum()), dtype=bool))

    if not pts_list:
        return SceneState(False, None, 0.0, None, None, None, None, [], warnings=["no_valid_depth"])

    pts_all = np.vstack(pts_list)
    rgb_all = np.vstack(rgb_list)
    is_wrist_all = np.concatenate(wrist_flags)
    # Exclude robot base pedestal near (-0.615, 0, z)
    not_base = np.hypot(pts_all[:, 0] + 0.615, pts_all[:, 1]) > 0.17
    pts_all, rgb_all, is_wrist_all = pts_all[not_base], rgb_all[not_base], is_wrist_all[not_base]
    table_rgb, table_std = _table_rgb_stats(rgb_all, pts_all)

    ramp = _detect_ramp(pts_all, rgb_all)
    # Preliminary cube & target (needed for cue fallback intersection)
    cube_xy, cube_z = _detect_cube(pts_all, rgb_all, ramp, None, prev_xy=prev_cube_xy)
    target_xy = _detect_target(pts_all, rgb_all, ramp, cube_xy, table_rgb)
    cue = _detect_cue(pts_all, rgb_all, ramp, cube_xy, target_xy)
    if cue is not None and cube_xy is not None and np.linalg.norm(cube_xy - cue.grip_xy) < 0.04:
        cube_xy, cube_z = _detect_cube(pts_all, rgb_all, ramp, cue, prev_xy=prev_cube_xy)
    ball = _detect_ball(pts_all, rgb_all, ramp, cube_xy, cue)
    tools = _detect_tools(pts_all, rgb_all, ramp, cube_xy, target_xy, ball, cue, table_rgb, table_std)

    # Refine xy centers using top-down wrist-camera top-face points (eliminates ~10mm front-cam +x side-face bias!)
    if is_wrist_all.any():
        wpts = pts_all[is_wrist_all]
        def _refine_xy_wrist(xy, z_lo, z_hi, rad=0.032):
            if xy is None:
                return None
            d = np.linalg.norm(wpts[:, :2] - xy[None, :], axis=1)
            m = (d < rad) & (wpts[:, 2] >= z_lo) & (wpts[:, 2] <= z_hi)
            if m.sum() >= 12:
                pw_m = wpts[m]
                zt = float(np.percentile(pw_m[:, 2], 95))
                top = pw_m[pw_m[:, 2] > zt - 0.008]
                if len(top) >= 8:
                    return np.median(top[:, :2], axis=0)
            return xy
        cube_xy = _refine_xy_wrist(cube_xy, 0.025, 0.050, rad=0.032)
        if ball is not None:
            ball.xy = _refine_xy_wrist(ball.xy, ball.z_max - 0.015, ball.z_max + 0.010, rad=ball.radius + 0.015)
        if cue is not None:
            cue.grip_xy = _refine_xy_wrist(cue.grip_xy, cue.grip_z_max - 0.020, cue.grip_z_max + 0.010, rad=0.035)
            cue.grip_radius = float(np.linalg.norm(cue.pivot_xy - cue.grip_xy))
        for t in tools:
            if t.kind in ("hook", "poke", "scoop"):
                t.handle_xy = _refine_xy_wrist(t.handle_xy, 0.015, 0.035, rad=0.034)

    is_plus = (ramp is not None) or (ball is not None) or (cue is not None) or any(t.kind in ("hook", "poke", "scoop") for t in tools)
    if cube_xy is None:
        warnings.append("cube_missing")
    if target_xy is None:
        warnings.append("target_missing")
    return SceneState(
        is_plus=is_plus,
        cube_xy=cube_xy,
        cube_z_max=cube_z,
        target_xy=target_xy,
        ramp=ramp,
        ball=ball,
        cue=cue,
        tools=tools,
        table_rgb=table_rgb,
        warnings=warnings,
    )


def track_cube_live(o, ramp: Optional[RampInfo] = None, cue: Optional[CueInfo] = None,
                    prev_xy: Optional[np.ndarray] = None, allow_elevated: bool = False,
                    K_front=None) -> tuple[Optional[np.ndarray], float]:
    """Fast live cube tracker using fixed front RGB-D (< 15 ms per call)."""
    if o.rgb is None or o.depth is None or o.extrinsic is None:
        return None, 0.0
    pf, vf = unproject_view(o.depth, K_front, o.extrinsic)
    if not vf.any():
        return None, 0.0
    gain = _estimate_wb_gain(o.rgb, pf, vf)
    rgb = np.clip(o.rgb.astype(float) * gain[None, None, :], 0, 255)
    return _detect_cube(pf[vf], rgb[vf], ramp, cue, prev_xy=prev_xy, allow_elevated=allow_elevated)


def check_cube_in_scoop_wrist(o) -> bool:
    """Check wrist RGB upper-center region (where the held dustpan sits) for red cube pixels."""
    if o.wrist is None:
        return False
    w = o.wrist
    H, W = w.shape[:2]
    # In wrist view, the held scoop pan sits in the upper-middle region (rows 0..0.45*H, cols 0.25..0.75*W)
    roi = w[: int(H * 0.48), int(W * 0.20) : int(W * 0.80)].astype(float)
    r, g, b = roi[..., 0], roi[..., 1], roi[..., 2]
    red = ((r - 0.5 * (g + b)) > 40.0) & (r > g + 30.0) & (r > b + 30.0)
    return int(red.sum()) >= 35
