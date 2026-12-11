"""Compass2 fine skill for RoboMME-Plus PatternLock (from scratch).

Handles both original RoboMME PatternLock and RoboMME-Plus variations:
  - Geometry-first grid lattice detection (depth height-map + robust affine/similarity lattice fit)
    invariant to table texture, lighting, grid size (RxC), scale, translation, rotation, and distractors.
  - 3D stick cylinder calibration from wrist depth (with front-depth cross-check & active mid-air fallback)
    handling arbitrary stick bend angle and length while keeping the stick strictly vertical.
  - Dual-stream conditioning-video pattern extraction (visual highlight onsets + kinematic dwell vertices)
    with evidence self-checks, AnswerSheet look-and-answer escalation on disagreement/uncertainty,
    and memory-preserving FallbackLadder.
  - Channel-potential stroke stages on field.py (empty policy workspace) with smooth vertical-stick IK,
    automatic world-Z yaw fallback for workspace corners, live red-highlight hit confirmation with
    bounded residual-offset micro-nudge, and PremiseMonitor for stick verticality and grid stationarity.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field as dc_field
from typing import Optional

import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares

import perception
from field import Bump, Stage, Workspace, correction_path
from runtime import ROT_STEP, slerp_limited
from tasks import answer_sheet as asr
from tasks import evidence_check as ec
from tasks import plus_geo as pg
from tasks.plus_retry import FallbackLadder
from tasks.premises import BROKEN, OK, UNKNOWN, Check, Premise, PremiseMonitor, Resolution
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="PatternLock",
    build_plus="tasks.patternlock_plus:build_plus",
    robot="tool",
    skill="patternlock",
    injector="tools.pl.inject:make",
    opts={"max_model_calls": 4, "reserve_steps": 120},
)

# Stick attachment pivot on Panda hand in panda_v3 panda_hand_tcp coordinates:
# panda_hand origin is at z = -0.1034 m from panda_v3 panda_hand_tcp, and the stick mounts at z = +0.05 m on panda_hand.
P_PIVOT = np.array([0.0, 0.0, -0.0534], dtype=float)
DEFAULT_STICK_LEN = 0.100
DEFAULT_STICK_AXIS = np.array([0.0, 0.0, 1.0], dtype=float)


# ---------------------------------------------------------------------------------------------------------
# Rotation / quaternion helpers (w, x, y, z)
# ---------------------------------------------------------------------------------------------------------
def rot_to_quat(R: np.ndarray) -> np.ndarray:
    R = np.asarray(R, dtype=float)
    tr = float(np.trace(R))
    if tr > 0.0:
        s = 2.0 * np.sqrt(tr + 1.0)
        q = np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(max(1e-12, 1.0 + R[0, 0] - R[1, 1] - R[2, 2]))
        q = np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(max(1e-12, 1.0 + R[1, 1] - R[0, 0] - R[2, 2]))
        q = np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s])
    else:
        s = 2.0 * np.sqrt(max(1e-12, 1.0 + R[2, 2] - R[0, 0] - R[1, 1]))
        q = np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s])
    return q / (np.linalg.norm(q) + 1e-12)


def quat_to_rot(q: np.ndarray) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=float) / (np.linalg.norm(q) + 1e-12)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=float)


def rot_z(psi: float) -> np.ndarray:
    c, s = np.cos(psi), np.sin(psi)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def minimal_vertical_orientation(R_ref: np.ndarray, stick_axis_h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Minimal rotation from R_ref that aligns stick_axis_h (in hand frame) with world [0, 0, -1]."""
    a = np.asarray(stick_axis_h, dtype=float)
    a = a / (np.linalg.norm(a) + 1e-12)
    u = R_ref @ a
    v = np.array([0.0, 0.0, -1.0])
    cross = np.cross(u, v)
    s = float(np.linalg.norm(cross))
    c = float(np.dot(u, v))
    if s < 1e-8:
        R_corr = np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    else:
        k = cross / s
        K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
        R_corr = np.eye(3) + s * K + (1.0 - c) * (K @ K)
    R_tgt = R_corr @ R_ref
    return R_tgt, rot_to_quat(R_tgt)


def direction_label(prev_xy: np.ndarray, cur_xy: np.ndarray) -> str:
    """Original RoboMME 8-direction label for stage prompt."""
    d = np.asarray(cur_xy, dtype=float) - np.asarray(prev_xy, dtype=float)
    n = float(np.linalg.norm(d))
    if n < 1e-6:
        return "forward"
    u = d / n
    diag = np.sqrt(2.0)
    dirs = {
        "forward": np.array([1.0, 0.0]),
        "backward": np.array([-1.0, 0.0]),
        "left": np.array([0.0, 1.0]),
        "right": np.array([0.0, -1.0]),
        "forward-left": np.array([1.0, 1.0]) / diag,
        "forward-right": np.array([1.0, -1.0]) / diag,
        "backward-left": np.array([-1.0, 1.0]) / diag,
        "backward-right": np.array([-1.0, -1.0]) / diag,
    }
    return max(dirs.items(), key=lambda kv: float(np.dot(u, kv[1])))[0]


# ---------------------------------------------------------------------------------------------------------
# 1. Geometry-first grid detection and robust RxC lattice fitting
# ---------------------------------------------------------------------------------------------------------
@dataclass
class GridModel:
    rows: int
    cols: int
    points: dict                        # (r, c) in 1..R x 1..C -> np.ndarray([x, y])
    spacing: float
    angle_deg: float
    origin: np.ndarray
    vx: np.ndarray                      # step vector for +1 row
    vy: np.ndarray                      # step vector for +1 col
    n_inliers: int
    n_raw: int
    rms: float
    ok: bool
    reasons: list = dc_field(default_factory=list)
    table_z: float = 0.0

    def rc_to_id(self, rc: tuple[int, int]) -> int:
        return (rc[0] - 1) * self.cols + rc[1]

    def id_to_rc(self, idx: int) -> Optional[tuple[int, int]]:
        if idx < 1 or idx > self.rows * self.cols:
            return None
        r, c = divmod(idx - 1, self.cols)
        return (r + 1, c + 1)

    def candidates(self, extrinsic: np.ndarray, K: np.ndarray | None = None, z_top: float = 0.015) -> list[dict]:
        """Build numbered candidate dicts for AnswerSheet (1 .. R*C)."""
        out = []
        for r in range(1, self.rows + 1):
            for c in range(1, self.cols + 1):
                xy = self.points[(r, c)]
                uv = pg.project(np.array([[xy[0], xy[1], z_top]]), extrinsic, K)[0]
                u, v = int(round(uv[0])), int(round(uv[1]))
                rad = 6
                out.append({
                    "id": self.rc_to_id((r, c)),
                    "bbox": [max(0, u - rad), max(0, v - rad), min(255, u + rad), min(255, v + rad)],
                    "grid": f"({r},{c})",
                    "xy": [round(float(xy[0]), 3), round(float(xy[1]), 3)],
                })
        return out


def _detect_disk_xy(frame: pg.Frame) -> tuple[np.ndarray, float]:
    """Detect target disk centroids from one RGB-D frame via plus_geo (geometry-first)."""
    sc = pg.detect(frame, h_min=0.004, min_area=0.00004, split=False, tall=0.08, large=0.02)
    table_z = float(sc.plane[3]) if hasattr(sc, "plane") and sc.plane is not None and len(sc.plane) >= 4 else 0.0
    cands = [o for o in sc.objects if o.top <= 0.055 and 0.00025 <= o.area <= 0.0055]
    if len(cands) >= 4:
        med_a = float(np.median([o.area for o in cands]))
        cands = [o for o in cands if 0.35 * med_a <= o.area <= 2.6 * med_a]
    pts = np.array([o.xy for o in cands], dtype=float) if cands else np.zeros((0, 2), dtype=float)
    return pts, table_z


def _merge_xy_points(point_sets: list[np.ndarray], tol: float = 0.025) -> np.ndarray:
    """Merge multi-frame XY detections by clustering points within `tol` metres."""
    clusters = []
    for pts in point_sets:
        for p in pts:
            best_i, best_d = -1, tol
            for i, (s, n) in enumerate(clusters):
                d = float(np.linalg.norm(p - s / n))
                if d < best_d:
                    best_i, best_d = i, d
            if best_i >= 0:
                clusters[best_i][0] = clusters[best_i][0] + p
                clusters[best_i][1] += 1
            else:
                clusters.append([p.copy(), 1])
    if not clusters:
        return np.zeros((0, 2), dtype=float)
    return np.array([s / n for s, n in clusters], dtype=float)


def fit_lattice(pts: np.ndarray, table_z: float = 0.0, expected_rc: tuple[int, int] | None = None) -> GridModel:
    """Fit a regular R x C 2D lattice (with rotation, scale, translation) to detected dot XY points."""
    pts = np.asarray(pts, dtype=float).reshape(-1, 2)
    n_raw = len(pts)
    if n_raw < 4:
        return GridModel(0, 0, {}, 0.0, 0.0, np.zeros(2), np.array([0.1, 0.0]), np.array([0.0, 0.1]),
                         0, n_raw, 999.0, False, [f"too few dot detections ({n_raw})"], table_z=table_z)

    D = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    np.fill_diagonal(D, 999.0)
    nn = np.min(D, axis=1)
    valid_nn = nn[(nn >= 0.035) & (nn <= 0.20)]
    if len(valid_nn) < 3:
        return GridModel(0, 0, {}, 0.0, 0.0, np.zeros(2), np.array([0.1, 0.0]), np.array([0.0, 0.1]),
                         0, n_raw, 999.0, False, ["no plausible nearest-neighbor spacing"], table_z=table_z)
    spacing = float(np.median(valid_nn))

    angles = []
    for i in range(n_raw):
        for j in range(n_raw):
            if i != j and 0.80 * spacing <= D[i, j] <= 1.20 * spacing:
                v = pts[j] - pts[i]
                ang = float(np.arctan2(v[1], v[0])) % (np.pi / 2.0)
                if ang > np.pi / 4.0:
                    ang -= np.pi / 2.0
                angles.append(ang)
    if not angles:
        return GridModel(0, 0, {}, spacing, 0.0, np.zeros(2), np.array([spacing, 0.0]), np.array([0.0, spacing]),
                         0, n_raw, 999.0, False, ["could not estimate grid angle"], table_z=table_z)
    a_arr = np.asarray(angles)
    theta = 0.25 * float(np.arctan2(np.mean(np.sin(4.0 * a_arr)), np.mean(np.cos(4.0 * a_arr))))
    ux = np.array([np.cos(theta), np.sin(theta)])
    uy = np.array([-np.sin(theta), np.cos(theta)])

    tol = 0.24 * spacing
    best_inl, best_rc_all = [], None
    for i in range(n_raw):
        rel = pts - pts[i]
        iu = np.round((rel @ ux) / spacing).astype(int)
        iv = np.round((rel @ uy) / spacing).astype(int)
        pred = pts[i] + iu[:, None] * (spacing * ux) + iv[:, None] * (spacing * uy)
        err = np.linalg.norm(pts - pred, axis=1)
        inl = np.where(err <= tol)[0]
        if len(inl) > len(best_inl):
            best_inl = inl
            best_rc_all = np.stack([iu, iv], axis=-1)

    if len(best_inl) < 4:
        return GridModel(0, 0, {}, spacing, float(np.rad2deg(theta)), np.zeros(2),
                         spacing * ux, spacing * uy, len(best_inl), n_raw, 999.0, False,
                         [f"lattice fit found only {len(best_inl)} inliers"], table_z=table_z)

    rc_in = best_rc_all[best_inl]
    pts_in = pts[best_inl]
    rc_in = rc_in - rc_in.min(axis=0)

    if expected_rc is not None:
        R_exp, C_exp = expected_rc
        best_win, best_cnt = (0, 0), -1
        rmax, cmax = int(rc_in[:, 0].max()), int(rc_in[:, 1].max())
        for rs in range(0, max(1, rmax - R_exp + 2)):
            for cs in range(0, max(1, cmax - C_exp + 2)):
                cnt = int(np.sum((rc_in[:, 0] >= rs) & (rc_in[:, 0] < rs + R_exp) &
                                 (rc_in[:, 1] >= cs) & (rc_in[:, 1] < cs + C_exp)))
                if cnt > best_cnt:
                    best_cnt = cnt
                    best_win = (rs, cs)
        rs, cs = best_win
        keep = (rc_in[:, 0] >= rs) & (rc_in[:, 0] < rs + R_exp) & (rc_in[:, 1] >= cs) & (rc_in[:, 1] < cs + C_exp)
        rc_in = rc_in[keep] - np.array([rs, cs])
        pts_in = pts_in[keep]
        rows, cols = R_exp, C_exp
    else:
        for axis in (0, 1):
            vals, cnts = np.unique(rc_in[:, axis], return_counts=True)
            if len(vals) >= 3 and np.max(cnts) >= 2:
                good = vals[cnts >= max(2, int(0.4 * np.max(cnts)))]
                if len(good) >= 2:
                    lo, hi = int(good.min()), int(good.max())
                    keep = (rc_in[:, axis] >= lo) & (rc_in[:, axis] <= hi)
                    rc_in = rc_in[keep]
                    pts_in = pts_in[keep]
        rc_in = rc_in - rc_in.min(axis=0)
        rows = int(rc_in[:, 0].max()) + 1
        cols = int(rc_in[:, 1].max()) + 1

    if len(pts_in) < 4:
        return GridModel(rows, cols, {}, spacing, float(np.rad2deg(theta)), np.zeros(2),
                         spacing * ux, spacing * uy, len(pts_in), n_raw, 999.0, False,
                         ["insufficient inliers after pruning"], table_z=table_z)

    A = np.column_stack([np.ones(len(rc_in)), rc_in[:, 0], rc_in[:, 1]])
    coef, _, _, _ = np.linalg.lstsq(A, pts_in, rcond=None)
    origin, vx, vy = coef[0], coef[1], coef[2]
    pred_in = A @ coef
    rms = float(np.sqrt(np.mean(np.sum((pts_in - pred_in) ** 2, axis=1))))
    sp_x, sp_y = float(np.linalg.norm(vx)), float(np.linalg.norm(vy))
    sp_fit = 0.5 * (sp_x + sp_y)
    ang_fit = float(np.rad2deg(np.arctan2(vx[1], vx[0])))

    obs_map = {}
    for (r, c), p in zip(rc_in, pts_in):
        key = (int(r) + 1, int(c) + 1)
        p_lat = origin + r * vx + c * vy
        if float(np.linalg.norm(p - p_lat)) <= 0.18 * sp_fit:
            if key not in obs_map or np.linalg.norm(p - p_lat) < np.linalg.norm(obs_map[key] - p_lat):
                obs_map[key] = p
    points = {}
    for r in range(1, rows + 1):
        for c in range(1, cols + 1):
            p_lat = origin + (r - 1) * vx + (c - 1) * vy
            points[(r, c)] = 0.5 * obs_map[(r, c)] + 0.5 * p_lat if (r, c) in obs_map else p_lat

    reasons = []
    if rows < 2 or cols < 2 or rows > 8 or cols > 8:
        reasons.append(f"implausible grid shape {rows}x{cols}")
    min_frac = 0.45 if (expected_rc is not None and rms < 0.006) else 0.65
    if len(obs_map) < max(4, int(min_frac * rows * cols)):
        reasons.append(f"only {len(obs_map)}/{rows * cols} lattice cells observed")
    if rms > 0.008:
        reasons.append(f"high lattice residual {rms * 1000:.1f} mm")
    if not (0.04 <= sp_fit <= 0.18):
        reasons.append(f"implausible grid spacing {sp_fit:.3f} m")
    if sp_x > 0 and sp_y > 0 and abs(sp_x - sp_y) / max(sp_x, sp_y) > 0.15:
        reasons.append(f"anisotropic spacing sx={sp_x:.3f} sy={sp_y:.3f}")
    ortho = abs(float(np.dot(vx, vy))) / (sp_x * sp_y + 1e-9)
    if ortho > 0.15:
        reasons.append(f"non-orthogonal lattice axes (cos={ortho:.2f})")
    return GridModel(rows, cols, points, sp_fit, ang_fit, origin, vx, vy,
                     len(obs_map), n_raw, rms, len(reasons) == 0, reasons, table_z=table_z)


def detect_grid_multi(frames: list[pg.Frame], expected_rc: tuple[int, int] | None = None) -> GridModel:
    """Detect grid from one or more frames (front and/or wrist), merging across frames if needed."""
    sets, tzs = [], []
    for fr in frames:
        try:
            pts, tz = _detect_disk_xy(fr)
            if len(pts):
                sets.append(pts)
                tzs.append(tz)
        except Exception:
            continue
    tz_med = float(np.median(tzs)) if tzs else 0.0
    if not sets:
        return fit_lattice(np.zeros((0, 2)), table_z=tz_med, expected_rc=expected_rc)
    cands = [fit_lattice(st, table_z=tz_med, expected_rc=expected_rc) for st in sets]
    if len(sets) > 1:
        merged = _merge_xy_points(sets, tol=0.022)
        cands.append(fit_lattice(merged, table_z=tz_med, expected_rc=expected_rc))
    return max(cands, key=lambda g: (bool(g.ok), int(g.n_inliers), -float(g.rms)))


# ---------------------------------------------------------------------------------------------------------
# 2. 3D stick cylinder calibration (wrist_depth and/or front_depth)
# ---------------------------------------------------------------------------------------------------------
@dataclass
class StickCalib:
    axis_h: np.ndarray                  # unit vector in panda_v3 panda_hand_tcp frame (+z is straight)
    length: float                       # stick length from P_PIVOT, metres
    radius: float                       # cylinder radius, metres
    tip_h: np.ndarray                   # P_PIVOT + length * axis_h
    angle_deg: float                    # bend angle from hand +z
    n_pts: int
    resid_med: float
    tip_clipped: bool
    source: str
    ok: bool
    reasons: list = dc_field(default_factory=list)


def default_stick_calib(source: str = "default") -> StickCalib:
    ax = DEFAULT_STICK_AXIS.copy()
    return StickCalib(ax, DEFAULT_STICK_LEN, 0.008, P_PIVOT + DEFAULT_STICK_LEN * ax,
                      0.0, 0, 0.0, False, source, False, ["default fallback"])


def fit_stick_from_depth(
    depth_mm: np.ndarray,
    extrinsic: np.ndarray,
    K: np.ndarray | None,
    p_fk: np.ndarray,
    R_fk: np.ndarray,
    table_z: float = 0.0,
    source: str = "wrist",
) -> StickCalib:
    """Fit 3D stick cylinder (axis_h, radius, length) anchored at P_PIVOT from one RGB-D view."""
    if depth_mm is None or extrinsic is None:
        return default_stick_calib(source)
    d = np.asarray(depth_mm, dtype=np.float64).squeeze()
    E = np.asarray(extrinsic, dtype=float)
    if d.ndim != 2 or E.shape != (3, 4):
        return default_stick_calib(source)
    H, W = d.shape
    world = pg.backproject(d, E, K)
    hand = (world - p_fk) @ R_fk
    cam_w = -E[:, :3].T @ E[:, 3]
    cam_h = R_fk.T @ (cam_w - p_fk)

    z_floor = max(table_z + 0.025, 0.15 if p_fk[2] > 0.35 else table_z + 0.025)
    v_piv = hand - P_PIVOT
    dist_piv = np.linalg.norm(v_piv, axis=-1)
    mask = (
        np.isfinite(world[..., 2])
        & (d > 10.0)
        & (world[..., 2] > z_floor)
        & (world[..., 2] < p_fk[2] + 0.06)
        & (hand[..., 2] > -0.044)
        & (dist_piv > 0.008)
        & (dist_piv < 0.20)
    )
    # Keep largest 2D connected component in image space to discard isolated depth-noise spikes
    if np.any(mask):
        lbl, n_cc = ndimage.label(mask)
        if n_cc > 1:
            sizes = ndimage.sum(mask, lbl, range(1, n_cc + 1))
            mask = lbl == (int(np.argmax(sizes)) + 1)
    pts_h = hand[mask]
    vs_px, us_px = np.where(mask)
    n_pts = int(len(pts_h))
    min_pts = 80 if source == "wrist" else 20
    if n_pts < min_pts:
        return StickCalib(DEFAULT_STICK_AXIS.copy(), DEFAULT_STICK_LEN, 0.008,
                          P_PIVOT + DEFAULT_STICK_LEN * DEFAULT_STICK_AXIS, 0.0, n_pts, 999.0, False,
                          source, False, [f"{source}: too few stick depth pts ({n_pts} < {min_pts})"])

    v = pts_h - P_PIVOT
    dist = np.linalg.norm(v, axis=1)
    far_m = dist >= np.percentile(dist, 80)
    vd = pts_h[far_m] - cam_h
    vd = vd / (np.linalg.norm(vd, axis=1, keepdims=True) + 1e-9)
    p_init = np.median(pts_h[far_m] + 0.008 * vd, axis=0) - P_PIVOT
    a0 = p_init / (np.linalg.norm(p_init) + 1e-9)
    a0[2] = max(a0[2], 0.3)
    a0 = a0 / np.linalg.norm(a0)

    side = (dist > np.percentile(dist, 5)) & (dist < np.percentile(dist, 95))
    vs = v[side] if int(side.sum()) >= 15 else v
    if len(vs) > 600:
        vs = vs[np.linspace(0, len(vs) - 1, 600).astype(int)]

    def resid(x):
        ax, ay, rad = x[0], x[1], x[2]
        n2 = ax * ax + ay * ay
        if n2 >= 0.94:
            return np.full(len(vs), 1.0)
        a = np.array([ax, ay, np.sqrt(1.0 - n2)])
        proj = vs @ a
        perp = vs - proj[:, None] * a[None, :]
        return np.linalg.norm(perp, axis=1) - rad

    sol = least_squares(
        resid,
        [float(np.clip(a0[0], -0.8, 0.8)), float(np.clip(a0[1], -0.8, 0.8)), 0.008],
        bounds=([-0.85, -0.85, 0.003], [0.85, 0.85, 0.022]),
        loss="soft_l1",
        f_scale=0.001,
    )
    ax, ay, rad = float(sol.x[0]), float(sol.x[1]), float(sol.x[2])
    a = np.array([ax, ay, np.sqrt(max(1e-6, 1.0 - ax * ax - ay * ay))], dtype=float)
    a = a / np.linalg.norm(a)
    rms_med = float(np.median(np.abs(resid(sol.x))))

    proj_all = v @ a
    perp_all = np.linalg.norm(v - proj_all[:, None] * a[None, :], axis=1)
    inliers = perp_all <= rad + 0.004
    if int(inliers.sum()) >= 8:
        p_in = proj_all[inliers]
        # Contiguous axial histogram (3mm bins): stops at true tip even under heavy depth noise
        bin_w = 0.003
        lo_b = max(0.0, float(np.percentile(p_in, 2)))
        hi_b = min(0.185, float(p_in.max()) + bin_w)
        edges = np.arange(lo_b, hi_b + bin_w, bin_w)
        if len(edges) >= 3:
            cnts, _ = np.histogram(p_in, bins=edges)
            min_bin = 6 if source == "wrist" else 2
            last_good = len(cnts) - 1
            seen_body = False
            gap = 0
            for bi, c in enumerate(cnts):
                if c >= min_bin:
                    seen_body = True
                    gap = 0
                    last_good = bi
                elif seen_body:
                    gap += 1
                    if gap >= 2:
                        break
            p_cap = float(edges[min(last_good + 1, len(edges) - 1)])
            body = inliers & (proj_all <= p_cap + 0.001)
            L_raw = float(np.percentile(proj_all[body], 99.5)) if int(body.sum()) >= 5 else p_cap
            distal = body & (proj_all >= np.percentile(proj_all[body], 92)) if int(body.sum()) >= 5 else inliers
        else:
            L_raw = float(np.percentile(p_in, 99.5))
            distal = inliers & (proj_all >= np.percentile(proj_all[inliers], 92))
    else:
        L_raw = float(np.percentile(proj_all, 99.0))
        distal = proj_all >= np.percentile(proj_all, 92)
    L = float(np.clip(L_raw + 0.003, 0.035, 0.165))

    du, dv = us_px[distal], vs_px[distal]
    tip_clipped = bool(
        len(du) > 0 and (du.min() <= 2 or du.max() >= W - 3 or dv.min() <= 2 or dv.max() >= H - 3)
    )
    ang = float(np.rad2deg(np.arccos(np.clip(a[2], -1.0, 1.0))))
    tip_h = P_PIVOT + L * a

    reasons = []
    if rms_med > 0.003:
        reasons.append(f"high cylinder residual {rms_med * 1000:.2f} mm")
    if not (0.0035 <= rad <= 0.020):
        reasons.append(f"unusual stick radius {rad * 1000:.1f} mm")
    if not (0.035 <= L <= 0.165):
        reasons.append(f"unusual stick length {L * 1000:.1f} mm")
    if tip_clipped:
        reasons.append("distal stick tip clipped at camera border")
    if ang > 55.0:
        reasons.append(f"extreme fitted bend {ang:.1f} deg")
    return StickCalib(a, L, rad, tip_h, ang, n_pts, rms_med, tip_clipped, source, len(reasons) == 0, reasons)


# ---------------------------------------------------------------------------------------------------------
# 3. Dual-stream conditioning video pattern extraction (visual highlight + kinematic dwell)
# ---------------------------------------------------------------------------------------------------------
def _isolate_drawing_phase(eef: np.ndarray, joints: np.ndarray, kin) -> tuple[int, int, np.ndarray]:
    """Return (i_start, i_end, tip_xyz) for the FIRST continuous low-z drawing segment of the video."""
    n = len(eef)
    if n == 0:
        return 0, 0, np.zeros((0, 3))
    xyz = eef[:, :3].copy()
    bad = ~np.all(np.isfinite(xyz), axis=1)
    if np.any(bad) and kin is not None and len(joints) == n:
        for i in np.where(bad)[0]:
            if np.all(np.isfinite(joints[i])):
                p_fk, q_fk = kin.fk_pose(joints[i])
                xyz[i] = p_fk + quat_to_rot(q_fk) @ np.array([0.0, 0.0, 0.0466])
    z = xyz[:, 2]
    low = np.where(z < 0.14)[0]
    if len(low) == 0:
        return 0, n, xyz
    i0 = int(low[0])
    i1 = n
    for t in range(i0 + 5, n):
        if z[t] > 0.22:
            i1 = t
            break
    return i0, i1, xyz


def _dot_red_scores(rgb_seq: np.ndarray, grid: GridModel, extrinsic: np.ndarray, K: np.ndarray | None,
                    rgb_ref: np.ndarray, z_top: float = 0.015) -> dict[tuple[int, int], np.ndarray]:
    """Per-dot redness jump over temporal+spatial baseline (handles dots red for an entire short video)."""
    H, W = rgb_ref.shape[1:3] if rgb_ref.ndim == 4 else rgb_ref.shape[:2]
    if rgb_ref.ndim == 4 and len(rgb_ref) >= 3:
        samp = rgb_ref[np.linspace(0, len(rgb_ref) - 1, min(16, len(rgb_ref))).round().astype(int)].astype(float)
        reds = samp[..., 0] - np.maximum(samp[..., 1], samp[..., 2])
        base_red = np.percentile(reds, 15, axis=0)
    else:
        r0 = (rgb_ref[0] if rgb_ref.ndim == 4 else rgb_ref).astype(float)
        base_red = r0[..., 0] - np.maximum(r0[..., 1], r0[..., 2])
    scores = {}
    uvs = {}
    dot_base_vals = {}
    for rc, xy in grid.points.items():
        uv = pg.project(np.array([[xy[0], xy[1], z_top]]), extrinsic, K)[0]
        u, v = int(round(uv[0])), int(round(uv[1]))
        uvs[rc] = (u, v)
        scores[rc] = np.zeros(len(rgb_seq), dtype=float)
        bp = base_red[max(0, v - 3):min(H, v + 4), max(0, u - 3):min(W, u + 4)]
        dot_base_vals[rc] = float(np.median(bp)) if bp.size else 0.0
    spatial_med = float(np.median(list(dot_base_vals.values()))) if dot_base_vals else 0.0
    for t in range(len(rgb_seq)):
        rf = rgb_seq[t].astype(float)
        red = rf[..., 0] - np.maximum(rf[..., 1], rf[..., 2])
        for rc, (u, v) in uvs.items():
            patch = red[max(0, v - 3):min(H, v + 4), max(0, u - 3):min(W, u + 4)]
            bpatch = np.minimum(base_red[max(0, v - 3):min(H, v + 4), max(0, u - 3):min(W, u + 4)], spatial_med + 15.0)
            if patch.size:
                scores[rc][t] = float(np.percentile(patch - bpatch, 85))
    return scores


def extract_visual_pattern(
    rgb_seq: np.ndarray,
    tip_xyz: np.ndarray,
    grid: GridModel,
    extrinsic: np.ndarray,
    K: np.ndarray | None,
    i0: int,
    i1: int,
) -> tuple[list[tuple[int, int]], list[int], dict]:
    """Stream A: extract ordered vertex sequence from visual red-highlight onsets in the drawing phase."""
    if i1 <= i0 or not grid.points:
        return [], [], {"max_red": 0.0, "muted": True}
    scores = _dot_red_scores(rgb_seq[i0:i1], grid, extrinsic, K, rgb_seq)
    max_red = max((float(np.max(v)) for v in scores.values()), default=0.0)
    if max_red < 45.0:
        return [], [], {"max_red": round(max_red, 1), "muted": True}

    hi_thr = float(np.clip(0.35 * max_red, 45.0, 70.0))
    lo_thr = 0.45 * hi_thr
    events = []
    for rc, arr in scores.items():
        armed = True
        cool = 0
        for dt_i in range(len(arr)):
            val = float(arr[dt_i])
            t_abs = i0 + dt_i
            if armed and val >= hi_thr:
                if np.linalg.norm(tip_xyz[t_abs, :2] - grid.points[rc]) <= max(0.05, 0.7 * grid.spacing):
                    events.append((t_abs, rc, val))
                    armed = False
                    cool = 0
            elif not armed:
                dist_now = float(np.linalg.norm(tip_xyz[t_abs, :2] - grid.points[rc]))
                if val < lo_thr or dist_now > max(0.04, 0.55 * grid.spacing):
                    cool += 1
                else:
                    cool = 0
                if cool >= 3 and val < lo_thr:
                    armed = True
    events.sort(key=lambda x: x[0])
    nodes, frames = [], []
    for t_abs, rc, _sc in events:
        if not nodes or nodes[-1] != rc:
            nodes.append(rc)
            frames.append(t_abs)
    return nodes, frames, {"max_red": round(max_red, 1), "muted": False, "n_events": len(events)}


def extract_kinematic_pattern(
    tip_xyz: np.ndarray,
    src_index: np.ndarray,
    grid: GridModel,
    i0: int,
    i1: int,
) -> tuple[list[tuple[int, int]], list[int], dict]:
    """Stream B: extract ordered vertex sequence from kinematic stop/dwell/turn visits."""
    if i1 <= i0 or not grid.points:
        return [], [], {"n_visits": 0}
    xy = tip_xyz[i0:i1, :2]
    src = src_index[i0:i1] if len(src_index) >= i1 else np.arange(i0, i1)
    n = len(xy)
    spd = np.zeros(n, dtype=float)
    if n >= 2:
        dt = np.maximum(1.0, np.diff(src).astype(float))
        step_d = np.linalg.norm(np.diff(xy, axis=0), axis=1) / dt
        spd[:-1] = step_d
        spd[-1] = step_d[-1]

    rad_visit = min(0.024, 0.30 * grid.spacing)
    rc_list = list(grid.points.keys())
    dot_xy = np.array([grid.points[rc] for rc in rc_list], dtype=float)

    visits = []
    for k in range(n):
        dists = np.linalg.norm(dot_xy - xy[k], axis=1)
        j = int(np.argmin(dists))
        if dists[j] <= rad_visit:
            rc = rc_list[j]
            if not visits or visits[-1][0] != rc or k - visits[-1][2] > 4:
                visits.append([rc, k, k, k, float(spd[k]), float(dists[j])])
            else:
                v = visits[-1]
                v[2] = k
                if spd[k] < v[4]:
                    v[4] = float(spd[k])
                    v[3] = k
                if dists[j] < v[5]:
                    v[5] = float(dists[j])

    if not visits:
        return [], [], {"n_visits": 0}

    nodes, frames = [], []
    for idx, v in enumerate(visits):
        rc, ks, ke, kmin, min_spd, min_d = v
        is_end = (idx == 0) or (idx == len(visits) - 1)
        is_dwell = min_spd < 0.0014
        is_turn = False
        if 0 < idx < len(visits) - 1:
            p_prev = grid.points[visits[idx - 1][0]]
            p_cur = grid.points[rc]
            p_next = grid.points[visits[idx + 1][0]]
            v1 = p_cur - p_prev
            v2 = p_next - p_cur
            n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
            if n1 > 1e-4 and n2 > 1e-4:
                cos_a = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
                if np.rad2deg(np.arccos(cos_a)) > 22.0:
                    is_turn = True
        if is_end or is_dwell or (is_turn and min_d < 0.012 and min_spd < 0.0025):
            if not nodes or nodes[-1] != rc:
                nodes.append(rc)
                frames.append(i0 + kmin)
    return nodes, frames, {"n_visits": len(visits), "n_kept": len(nodes)}


# ---------------------------------------------------------------------------------------------------------
# 4. Runtime Premises (checked every step without model calls)
# ---------------------------------------------------------------------------------------------------------
class StickVerticalPremise(Premise):
    """While at drawing height, the calibrated stick axis must stay near vertical and within valid z."""
    name = "stick_vertical"
    cost = 0
    stale_after = None

    def __init__(self, field_ref):
        self.f = field_ref

    def check(self, o, step: int) -> Check:
        if not self.f.in_drawing_zone(o):
            return Check(OK)
        tilt = self.f.stick_tilt_deg(o.q)
        tip = self.f.stick_tip_world(o.q)
        if tilt > 8.5:
            return Check(BROKEN, f"stick tilt {tilt:.1f} deg > 8.5 deg", {"tilt": tilt, "tip_z": float(tip[2])})
        if tip[2] > 0.095 or tip[2] < 0.025:
            return Check(BROKEN, f"stick tip z={tip[2]:.3f}m out of drawing band", {"tilt": tilt, "tip_z": float(tip[2])})
        return Check(OK)

    def resolve(self, window) -> Optional[Resolution]:
        return Resolution(True, {"restore_vertical": True}, "evidence:restore_vertical")

    def best_guess(self, window) -> Optional[Resolution]:
        return Resolution(True, {"restore_vertical": True}, "best_guess:restore_vertical", uncertain=True)


class GridStationaryPremise(Premise):
    """Unoccluded grid dots must stay consistent with the fitted execution grid."""
    name = "grid_stationary"
    cost = 1
    stale_after = None

    def __init__(self, field_ref, check_every: int = 2):
        self.f = field_ref
        self.check_every = check_every

    def check(self, o, step: int) -> Check:
        if step == 0 or (step % self.check_every) != 0:
            return Check(OK)
        if o.depth is None or o.extrinsic is None:
            return Check(UNKNOWN, "no front depth")
        try:
            fr = pg.Frame(rgb=o.rgb, depth=o.depth, extrinsic=o.extrinsic, K=self.f.front_K, q=o.q, eef=o.p)
            pts, _ = _detect_disk_xy(fr)
            if len(pts) < 5:
                return Check(UNKNOWN, f"only {len(pts)} visible dots (arm occlusion)")
            grid_pts = np.array(list(self.f.exec_grid.points.values()), dtype=float)
            dmin = np.min(np.linalg.norm(pts[:, None, :] - grid_pts[None, :, :], axis=-1), axis=1)
            matched = int(np.sum(dmin <= 0.018))
            med_err = float(np.median(dmin))
            if matched < max(4, int(0.55 * len(pts))) and med_err > 0.018:
                return Check(BROKEN, f"grid shifted (matched {matched}/{len(pts)}, med_err={med_err * 1000:.1f}mm)",
                             {"matched": matched, "total": len(pts), "med_err": med_err})
            return Check(OK)
        except Exception as exc:
            return Check(UNKNOWN, f"grid check err: {exc!r}")

    def resolve(self, window) -> Optional[Resolution]:
        frs = []
        for _st, ob in window.frames[-4:]:
            if ob.depth is not None and ob.extrinsic is not None:
                frs.append(pg.Frame(rgb=ob.rgb, depth=ob.depth, extrinsic=ob.extrinsic,
                                    K=self.f.front_K, q=ob.q, eef=ob.p))
        g_new = detect_grid_multi(frs, expected_rc=(self.f.exec_grid.rows, self.f.exec_grid.cols))
        if g_new.ok:
            return Resolution(True, g_new, "evidence:refit_grid")
        return None

    def best_guess(self, window) -> Optional[Resolution]:
        return Resolution(True, self.f.exec_grid, "best_guess:keep_grid", uncertain=True)


# ---------------------------------------------------------------------------------------------------------
# 5. Task Field
# ---------------------------------------------------------------------------------------------------------
class PatternLockField:
    """Staged channel-potential field for PatternLock with bent/varied stick & transformed grid."""

    def __init__(
        self,
        ctx,
        demo_grid: GridModel,
        exec_grid: GridModel,
        pattern_rc: list[tuple[int, int]],
        stick: StickCalib,
        front_K: np.ndarray,
        wrist_K: np.ndarray | None,
        compile_info: dict,
    ):
        self.ctx = ctx
        self.ep = ctx.episode
        self.log = ctx.log
        self.demo_grid = demo_grid
        self.exec_grid = exec_grid
        self.pattern_rc = list(pattern_rc)
        self.stick = stick
        self.front_K = np.asarray(front_K, dtype=float)
        self.wrist_K = None if wrist_K is None else np.asarray(wrist_K, dtype=float)
        self.compile_info = dict(compile_info)

        opts = ctx.opts or {}
        self.z_draw = float(opts.get("z_draw", 0.068))
        self.z_approach = float(opts.get("z_approach", 0.145))
        self.draw_step = float(opts.get("draw_step", 0.010))
        self.approach_step = float(opts.get("approach_step", 0.013))
        self.chunk_len = int(opts.get("chunk_len", 6))

        _, q_init = self.ep.kin.fk_pose(self.ep.obs.q)
        self.R_home_ref = self.ep.kin._rot(q_init).copy()
        self.R_vert_base = self.R_home_ref.copy()
        self.active_yaw = 0.0
        self._apply_stick_orientation()

        self.exec_rgb0 = np.asarray(self.ep.obs.rgb, dtype=float).copy()
        self.exec_base_red = self.exec_rgb0[..., 0] - np.maximum(self.exec_rgb0[..., 1], self.exec_rgb0[..., 2])
        self.exec_extrinsic = np.asarray(self.ep.obs.extrinsic, dtype=float).copy()

        self.xy_offset = np.zeros(2, dtype=float)
        self.red_confirmed_ever = False
        self.confirmed_nodes: list[tuple[int, int]] = []
        self.front_stick_checked = False

        tip0 = self.stick_tip_world(self.ep.obs.q)
        node0_xy = self._node_xy(0)
        self.started_at_node0 = bool(tip0[2] < 0.115 and np.linalg.norm(tip0[:2] - node0_xy) < 0.032)

        self.phases: list[tuple[str, int]] = []
        if not self.started_at_node0:
            if not self.stick.ok:
                self.phases.append(("calibrate_stick", 0))
            self.phases.append(("approach_above", 0))
            self.phases.append(("descend", 0))
        for k in range(1, len(self.pattern_rc)):
            self.phases.append(("draw", k))
        self.phases.append(("hold_final", len(self.pattern_rc) - 1))

        self.phase_idx = 0
        self._changed = True
        self.steps_in_phase = 0
        self.dwell_steps = 0
        self.nudge_idx = 0
        self.nudge_offsets = [
            np.array([0.005, 0.0]),
            np.array([-0.005, 0.0]),
            np.array([0.0, 0.005]),
            np.array([0.0, -0.005]),
            np.array([0.0, 0.0]),
        ]
        self.ik_yaw_adjusts = 0
        self.micro_nudges = 0
        self.recalibs = 0

        self.monitor = PremiseMonitor(
            [StickVerticalPremise(self), GridStationaryPremise(self)],
            step_limit=ctx.step_limit,
            reserve=int(opts.get("reserve_steps", 120)),
            quiet=1,
            quiet_max=8,
            max_rebuilds=2,
            rebuild=self._rebuild_premise,
            on_resolved=self._on_premise_resolved,
            log=ctx.log,
            trace=ctx.trace,
        )
        self._stage = self._build_current_stage()
        self.log(
            f"PatternLockField: grid={exec_grid.rows}x{exec_grid.cols} sp={exec_grid.spacing:.4f}m "
            f"ang={exec_grid.angle_deg:.1f}deg | pattern({len(self.pattern_rc)})={self.pattern_rc} | "
            f"stick={self.stick.angle_deg:.1f}deg L={self.stick.length * 1000:.0f}mm ok={self.stick.ok} | "
            f"started_at_node0={self.started_at_node0}"
        )

    def _apply_stick_orientation(self, yaw: float = 0.0):
        R_v, _ = minimal_vertical_orientation(self.R_home_ref, self.stick.axis_h)
        self.R_vert_base = R_v
        self.active_yaw = float(yaw)
        R_use = rot_z(self.active_yaw) @ self.R_vert_base
        self.ep.home_quat = rot_to_quat(R_use)
        self.ep.restore_orientation = True

    def stick_tip_world(self, q7: np.ndarray) -> np.ndarray:
        p_fk, q_fk = self.ep.kin.fk_pose(q7)
        R_fk = self.ep.kin._rot(self.ep.kin.base_q) @ self.ep.kin._rot(q_fk)
        return p_fk + R_fk @ self.stick.tip_h

    def stick_tilt_deg(self, q7: np.ndarray) -> float:
        _, q_fk = self.ep.kin.fk_pose(q7)
        R_fk = self.ep.kin._rot(self.ep.kin.base_q) @ self.ep.kin._rot(q_fk)
        a_w = R_fk @ self.stick.axis_h
        return float(np.rad2deg(np.arccos(np.clip(np.dot(a_w, [0.0, 0.0, -1.0]), -1.0, 1.0))))

    def in_drawing_zone(self, o) -> bool:
        kind, _ = self.phases[min(self.phase_idx, len(self.phases) - 1)]
        return kind in ("draw", "hold_final")

    def _node_xy(self, node_idx: int) -> np.ndarray:
        rc = self.pattern_rc[min(max(0, node_idx), len(self.pattern_rc) - 1)]
        return self.exec_grid.points[rc] + self.xy_offset

    def _dot_is_red(self, o, node_idx: int) -> bool:
        rc = self.pattern_rc[node_idx]
        xy = self.exec_grid.points[rc]
        if o.rgb is not None:
            H, W = o.rgb.shape[:2]
            uv = pg.project(np.array([[xy[0], xy[1], self.exec_grid.table_z + 0.015]]),
                            self.exec_extrinsic, self.front_K)[0]
            u, v = int(round(uv[0])), int(round(uv[1]))
            if 0 <= u < W and 0 <= v < H:
                rf = o.rgb[max(0, v - 3):min(H, v + 4), max(0, u - 3):min(W, u + 4)].astype(float)
                b0 = self.exec_base_red[max(0, v - 3):min(H, v + 4), max(0, u - 3):min(W, u + 4)]
                red = rf[..., 0] - np.maximum(rf[..., 1], rf[..., 2])
                if float(np.percentile(red - b0, 85)) >= 95.0 and float(np.percentile(rf[..., 0], 85)) >= 165.0:
                    return True
        if o.wrist is not None and o.wrist_extrinsic is not None:
            H, W = o.wrist.shape[:2]
            uv = pg.project(np.array([[xy[0], xy[1], self.exec_grid.table_z + 0.015]]),
                            o.wrist_extrinsic, self.wrist_K)[0]
            u, v = int(round(uv[0])), int(round(uv[1]))
            if 2 <= u < W - 2 and 2 <= v < H - 2:
                wf = o.wrist[max(0, v - 4):min(H, v + 5), max(0, u - 4):min(W, u + 5)].astype(float)
                red_w = wf[..., 0] - np.maximum(wf[..., 1], wf[..., 2])
                # Subtract local wrist baseline redness so red-tinted lighting never triggers false positives
                ring = o.wrist[max(0, v - 18):min(H, v + 19), max(0, u - 18):min(W, u + 19)].astype(float)
                ring_red = float(np.percentile(ring[..., 0] - np.maximum(ring[..., 1], ring[..., 2]), 25))
                if float(np.percentile(red_w - ring_red, 85)) >= 85.0 and float(np.percentile(wf[..., 0], 85)) >= 165.0:
                    return True
        return False

    def _build_current_stage(self) -> Stage:
        kind, node_idx = self.phases[min(self.phase_idx, len(self.phases) - 1)]
        if kind == "calibrate_stick":
            c = np.mean(list(self.exec_grid.points.values()), axis=0)
            goal = np.array([float(np.clip(c[0], -0.20, 0.05)), float(np.clip(c[1], -0.10, 0.10)), 0.22])
            return Stage("calibrate_stick", goal, [0.015, 0.015, 0.015], Workspace(goal, 0.0, 0.0), [],
                         prompt=self.ctx.instruction, gripper=-1.0, transit_z=0.25, floor_z=0.14)

        xy = self._node_xy(node_idx)
        if kind == "approach_above":
            goal = np.array([xy[0], xy[1], self.z_approach])
            return Stage(f"approach_above_n{node_idx}", goal, [0.010, 0.010, 0.012],
                         Workspace(goal, 0.0, 0.0), [], prompt=self.ctx.instruction,
                         gripper=-1.0, transit_z=0.22, floor_z=0.12)

        if kind == "descend":
            nudge = self.nudge_offsets[self.nudge_idx - 1] if self.nudge_idx > 0 else np.zeros(2)
            goal = np.array([xy[0] + nudge[0], xy[1] + nudge[1], self.z_draw])
            return Stage(f"descend_n{node_idx}", goal, [0.006, 0.006, 0.008],
                         Workspace(goal, 0.0, 0.0), [], prompt=self.ctx.instruction,
                         gripper=-1.0, transit_z=self.z_approach, floor_z=0.04)

        nudge = self.nudge_offsets[self.nudge_idx - 1] if self.nudge_idx > 0 else np.zeros(2)
        goal = np.array([xy[0] + nudge[0], xy[1] + nudge[1], self.z_draw])
        prev_xy = self._node_xy(max(0, node_idx - 1))
        d_label = direction_label(prev_xy, xy)

        bumps = []
        seg = goal[:2] - prev_xy
        seg_len = float(np.linalg.norm(seg))
        if kind == "draw" and seg_len > 1e-4:
            u = seg / seg_len
            for rc, dxy in self.exec_grid.points.items():
                if rc in (self.pattern_rc[node_idx], self.pattern_rc[max(0, node_idx - 1)]):
                    continue
                t_p = float(np.clip(np.dot(dxy - prev_xy, u), 0.0, seg_len))
                perp_d = float(np.linalg.norm(dxy - (prev_xy + t_p * u)))
                if perp_d > 0.045:
                    bumps.append(Bump(
                        name=f"dot_{rc[0]}_{rc[1]}",
                        centre=np.array([dxy[0], dxy[1], self.z_draw]),
                        half=np.array([0.016, 0.016, 0.030]),
                        weight=0.5,
                    ))
        return Stage(
            f"{kind}_n{node_idx}",
            goal,
            [0.008, 0.008, 0.010],
            Workspace(goal, 0.0, 0.0),
            bumps,
            prompt=f"move {d_label}",
            gripper=-1.0,
            transit_z=self.z_draw,
            floor_z=0.035,
        )

    def _rebuild_premise(self, window, info):
        text = (f"Why: {info['reason']}; broken: {info['broken']}; readings: {info['why']}\n"
                f"Current stage: {self._stage.name}; pattern: {self.pattern_rc}\n")
        ans, _regions = self.ctx.rebuild(window.frames, text)
        if not ans or ans.get("confident") is False:
            return None
        return Resolution(True, ans, "model")

    def _on_premise_resolved(self, name: str, r: Resolution):
        if name == "stick_vertical":
            self._apply_stick_orientation(self.active_yaw)
            self._stage = self._build_current_stage()
            self._changed = True
        elif name == "grid_stationary" and isinstance(r.value, GridModel):
            self.exec_grid = r.value
            if self.ep.obs.rgb is not None:
                rf0 = np.asarray(self.ep.obs.rgb, dtype=float)
                self.exec_base_red = np.minimum(rf0[..., 0] - np.maximum(rf0[..., 1], rf0[..., 2]), 25.0)
            self._stage = self._build_current_stage()
            self._changed = True

    def _tip_points_to_ep_points(self, o, tip_points: np.ndarray) -> np.ndarray:
        """Convert desired stick-tip world points into target points for runtime.cartesian_to_joint."""
        q_now_quat = self.ep.kin.fk_pose(o.q)[1]
        base_R = self.ep.kin._rot(self.ep.kin.base_q)

        def build_for_quat(target_quat):
            ep_pts = []
            seed = o.q.copy()
            ok_all = True
            for k, pt in enumerate(tip_points, start=1):
                qk = slerp_limited(q_now_quat, target_quat, k * ROT_STEP) if self.ep.restore_orientation else q_now_quat
                R_k = base_R @ self.ep.kin._rot(qk)
                p_v3 = pt - R_k @ self.stick.tip_h
                p_ep = p_v3 + self.ep.kin.offset
                sol = self.ep.kin.ik(p_ep, qk, seed)
                if sol is None or float(np.max(np.abs(sol - seed))) > 0.35:
                    ok_all = False
                else:
                    seed = sol
                ep_pts.append(p_ep)
            return np.asarray(ep_pts, dtype=float), ok_all

        ep_pts, ok = build_for_quat(self.ep.home_quat)
        if ok:
            return ep_pts

        for deg in (15, -15, 30, -30, 45, -45, 60, -60, 90, -90):
            cand_yaw = self.active_yaw + np.deg2rad(deg)
            cand_q = rot_to_quat(rot_z(cand_yaw) @ self.R_vert_base)
            ep_pts_c, ok_c = build_for_quat(cand_q)
            if ok_c:
                self.active_yaw = float(cand_yaw)
                self.ep.home_quat = cand_q
                self.ik_yaw_adjusts += 1
                self.log(f"  IK yaw adjust to {np.rad2deg(cand_yaw):.0f} deg for {self._stage.name}")
                return ep_pts_c
        return ep_pts

    def stage(self) -> Stage:
        return self._stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def gripper(self, o, cmd: float) -> float:
        return -1.0

    def forced_plan(self, o):
        """Channel-potential stroke motion on field.py with empty policy workspace."""
        kind, _ = self.phases[min(self.phase_idx, len(self.phases) - 1)]
        tip_now = self.stick_tip_world(o.q)
        max_step = self.approach_step if kind in ("calibrate_stick", "approach_above") else self.draw_step
        n_steps = self.chunk_len

        tip_path, _info = correction_path(self._stage, tip_now, n_steps, max_step=max_step, budget=max_step * n_steps)

        if kind == "approach_above" and self.stick_tilt_deg(o.q) > 8.0:
            tip_path[:, 2] = np.maximum(tip_path[:, 2], self.z_approach + 0.04)

        ep_pts = self._tip_points_to_ep_points(o, tip_path)
        return {
            "name": f"stroke:{self._stage.name}",
            "points": ep_pts,
            "grippers": [-1.0] * len(ep_pts),
        }

    def _try_front_stick_calib(self, o) -> Optional[StickCalib]:
        if o.depth is None or o.extrinsic is None:
            return None
        p_fk, q_fk = self.ep.kin.fk_pose(o.q)
        R_fk = self.ep.kin._rot(self.ep.kin.base_q) @ self.ep.kin._rot(q_fk)
        return fit_stick_from_depth(o.depth, o.extrinsic, self.front_K, p_fk, R_fk,
                                    table_z=self.exec_grid.table_z, source="front")

    def _advance_phase(self, reason: str) -> list[str]:
        self.phase_idx = min(self.phase_idx + 1, len(self.phases) - 1)
        self.steps_in_phase = 0
        self.dwell_steps = 0
        self.nudge_idx = 0
        self._stage = self._build_current_stage()
        self._changed = True
        return [f"{reason} -> {self._stage.name}"]

    def update(self, o) -> list[str]:
        ev = []
        self.steps_in_phase += 1
        self.monitor.update(o, o.step)

        kind, node_idx = self.phases[min(self.phase_idx, len(self.phases) - 1)]
        tip = self.stick_tip_world(o.q)

        if kind == "calibrate_stick":
            dist = float(np.linalg.norm(tip - self._stage.goal))
            if dist < 0.025 or self.steps_in_phase >= 35:
                sc_f = self._try_front_stick_calib(o)
                if sc_f is not None and (sc_f.ok or sc_f.n_pts >= 20):
                    self.stick = sc_f
                    self._apply_stick_orientation(0.0)
                    self.recalibs += 1
                    ev.append(f"front stick calib: ang={sc_f.angle_deg:.1f}deg L={sc_f.length * 1000:.0f}mm (n={sc_f.n_pts})")
                else:
                    ev.append("front stick calib fallback: keep prior")
                ev.extend(self._advance_phase("calibrate_stick done"))
            return ev

        if kind == "approach_above":
            if not self.front_stick_checked and 0.14 <= tip[2] <= 0.24:
                sc_f = self._try_front_stick_calib(o)
                if sc_f is not None and sc_f.ok and sc_f.n_pts >= 35:
                    ang_diff = float(np.rad2deg(np.arccos(np.clip(np.dot(sc_f.axis_h, self.stick.axis_h), -1.0, 1.0))))
                    self.front_stick_checked = True
                    if ang_diff > 6.5:
                        self.stick = sc_f
                        self._apply_stick_orientation(0.0)
                        self.recalibs += 1
                        ev.append(f"front cross-check recalib (diff={ang_diff:.1f}deg -> {sc_f.angle_deg:.1f}deg)")
                        self._stage = self._build_current_stage()
                        self._changed = True
            dist_xy = float(np.linalg.norm(tip[:2] - self._stage.goal[:2]))
            dist_z = abs(float(tip[2] - self._stage.goal[2]))
            tilt = self.stick_tilt_deg(o.q)
            if (dist_xy < 0.012 and dist_z < 0.018 and tilt < 4.0) or self.steps_in_phase >= 60:
                ev.extend(self._advance_phase(f"above node0 (xy={dist_xy:.3f} tilt={tilt:.1f}deg)"))
            return ev

        if kind in ("descend", "draw"):
            target_xy = self._node_xy(node_idx)
            dist_xy_nom = float(np.linalg.norm(tip[:2] - target_xy))
            dist_xy_goal = float(np.linalg.norm(tip[:2] - self._stage.goal[:2]))
            dist_z = abs(float(tip[2] - self.z_draw))

            is_red = False
            if dist_xy_nom < 0.014 and dist_z < 0.022:
                is_red = self._dot_is_red(o, node_idx)

            if is_red:
                self.red_confirmed_ever = True
                rc = self.pattern_rc[node_idx]
                self.confirmed_nodes.append(rc)
                if self.nudge_idx > 0:
                    err_xy = tip[:2] - self.exec_grid.points[rc]
                    if float(np.linalg.norm(err_xy)) <= 0.015:
                        self.xy_offset = 0.7 * err_xy + 0.3 * self.xy_offset
                        ev.append(f"learned xy_offset={self.xy_offset.round(4).tolist()}")
                ev.extend(self._advance_phase(f"hit {rc} confirmed RED (d={dist_xy_nom * 1000:.1f}mm)"))
                return ev

            if dist_xy_goal < 0.007 and dist_z < 0.015:
                self.dwell_steps += 1
                # Hold steady >= 15 steps at center so Plus stop-registration (~8-12 steps) completes cleanly
                # (when RED fires at step ~8-10, or step 1 on original RoboMME, we advance immediately above).
                if self.nudge_idx == 0 and self.dwell_steps >= 15:
                    rem_steps = (self.ctx.step_limit - o.step) if self.ctx.step_limit else 500
                    rem_nodes = max(1, len(self.pattern_rc) - node_idx)
                    can_nudge = (self.red_confirmed_ever or node_idx == 0) and (rem_steps > 40 * rem_nodes)
                    if can_nudge:
                        self.nudge_idx = 1
                        self.dwell_steps = 0
                        self.micro_nudges += 1
                        self._stage = self._build_current_stage()
                        self._changed = True
                        ev.append(f"micro-nudge {self.nudge_idx} on {self.pattern_rc[node_idx]}")
                        return ev
                    else:
                        ev.extend(self._advance_phase(f"arrived {self.pattern_rc[node_idx]} (geom)"))
                        return ev
                elif self.nudge_idx > 0 and self.dwell_steps >= 12:
                    if self.nudge_idx < len(self.nudge_offsets):
                        self.nudge_idx += 1
                        self.dwell_steps = 0
                        self._stage = self._build_current_stage()
                        self._changed = True
                        return ev
                    else:
                        ev.extend(self._advance_phase(f"arrived {self.pattern_rc[node_idx]} (after nudge)"))
                        return ev

            seg_budget = 120 if kind == "draw" else 90
            if self.steps_in_phase >= seg_budget:
                ev.extend(self._advance_phase(f"stage timeout ({self.steps_in_phase} steps)"))
            return ev

        if kind == "hold_final":
            if self.steps_in_phase in (16, 28, 40, 52, 64):
                self.nudge_idx = min(len(self.nudge_offsets), self.nudge_idx + 1)
                self._stage = self._build_current_stage()
                self._changed = True
                ev.append(f"final micro-nudge {self.nudge_idx}")
        return ev

    def ledger(self) -> dict:
        return {
            "stage": self._stage.name,
            "phase_idx": self.phase_idx,
            "n_phases": len(self.phases),
            "pattern_rc": [list(rc) for rc in self.pattern_rc],
            "confirmed_nodes": [list(rc) for rc in self.confirmed_nodes],
            "grid": {
                "rows": self.exec_grid.rows,
                "cols": self.exec_grid.cols,
                "spacing": round(self.exec_grid.spacing, 4),
                "angle_deg": round(self.exec_grid.angle_deg, 2),
                "n_inliers": self.exec_grid.n_inliers,
                "rms_mm": round(self.exec_grid.rms * 1000, 2),
            },
            "stick": {
                "angle_deg": round(self.stick.angle_deg, 2),
                "length_mm": round(self.stick.length * 1000, 1),
                "source": self.stick.source,
                "ok": self.stick.ok,
                "recalibs": self.recalibs,
            },
            "xy_offset_mm": [round(float(x) * 1000, 2) for x in self.xy_offset],
            "micro_nudges": self.micro_nudges,
            "ik_yaw_adjusts": self.ik_yaw_adjusts,
            "compile": self.compile_info,
            "premises": self.monitor.ledger(),
        }


# ---------------------------------------------------------------------------------------------------------
# 6. Build entry point (called once after reset, video fetch, and layout dump)
# ---------------------------------------------------------------------------------------------------------
def build_plus(ctx):
    log = ctx.log
    ep = ctx.episode
    front_K = np.asarray(ctx.reset.get("intrinsics") if ctx.reset.get("intrinsics") is not None else perception.K_DEFAULT, dtype=float)
    wrist_K = ctx.reset.get("wrist_intrinsics")
    if wrist_K is not None:
        wrist_K = np.asarray(wrist_K, dtype=float)

    npz = np.load(ctx.dump / "demo.npz")
    n_vid = int(ctx.video_len)
    vid_rgb = npz["rgb"][:n_vid]
    vid_depth = npz["depth"][:n_vid]
    vid_eef = npz["eef"][:n_vid]
    vid_joints = npz["joints"][:n_vid]
    vid_src = npz["src_index"][:n_vid] if "src_index" in npz else np.arange(n_vid)
    ext0 = np.asarray(ctx.reset["extrinsic"], dtype=float)

    i0, i1, tip_xyz = _isolate_drawing_phase(vid_eef, vid_joints, ep.kin)
    demo_end = max(1, i1) if n_vid > 0 else 0
    # Also trim trailing frame if identical to exec_t0 (PlusSim.frames() appends the first execution frame)
    if demo_end >= 2 and np.array_equal(vid_rgb[demo_end - 1], ep.obs.rgb):
        demo_end -= 1
    demo_frames = []
    if demo_end > 0:
        sample_idx = sorted(set(np.linspace(0, demo_end - 1, min(12, demo_end)).round().astype(int).tolist()))
        for i in sample_idx:
            demo_frames.append(pg.Frame(rgb=vid_rgb[i], depth=vid_depth[i], extrinsic=ext0,
                                        K=front_K, q=vid_joints[i], eef=vid_eef[i]))
    demo_grid = detect_grid_multi(demo_frames)

    exec_frames = [
        pg.Frame(rgb=ep.obs.rgb, depth=ep.obs.depth, extrinsic=ep.obs.extrinsic,
                 K=front_K, q=ep.obs.q, eef=ep.obs.p)
    ]
    if ep.obs.wrist is not None and ep.obs.wrist_depth is not None and ep.obs.wrist_extrinsic is not None:
        exec_frames.append(pg.Frame(rgb=ep.obs.wrist, depth=ep.obs.wrist_depth,
                                    extrinsic=ep.obs.wrist_extrinsic, K=wrist_K, q=ep.obs.q, eef=ep.obs.p))
    exp_rc = (demo_grid.rows, demo_grid.cols) if demo_grid.ok else None
    exec_grid = detect_grid_multi(exec_frames, expected_rc=exp_rc)
    if not demo_grid.ok and exec_grid.ok:
        demo_grid = detect_grid_multi(demo_frames, expected_rc=(exec_grid.rows, exec_grid.cols))
    # If exec_t0 has partial arm occlusion (fewer observed dots than demo_grid) AND all visible exec dots
    # match demo_grid within 1.5 cm, the grid did not move: reuse demo_grid to prevent row/col shift!
    if demo_grid.ok and (not exec_grid.ok or exec_grid.n_inliers < demo_grid.rows * demo_grid.cols):
        try:
            e_pts, e_tz = _detect_disk_xy(exec_frames[0])
            if len(e_pts) >= 4:
                d_arr = np.array(list(demo_grid.points.values()), dtype=float)
                dmin = np.min(np.linalg.norm(e_pts[:, None, :] - d_arr[None, :, :], axis=-1), axis=1)
                matched = int(np.sum(dmin <= 0.015))
                if matched >= max(4, int(0.80 * len(e_pts))) and float(np.median(dmin)) <= 0.008:
                    log(f"exec_grid matched demo_grid ({matched}/{len(e_pts)} visible dots, med_err={np.median(dmin)*1000:.1f}mm); reusing demo_grid")
                    exec_grid = GridModel(
                        demo_grid.rows, demo_grid.cols, {k: v.copy() for k, v in demo_grid.points.items()},
                        demo_grid.spacing, demo_grid.angle_deg, demo_grid.origin.copy(),
                        demo_grid.vx.copy(), demo_grid.vy.copy(), matched, len(e_pts),
                        float(np.median(dmin)), True, [], table_z=e_tz,
                    )
        except Exception:
            pass
    if not demo_grid.ok or not exec_grid.ok:
        raise RuntimeError(f"grid detection failed: demo_ok={demo_grid.ok}({demo_grid.reasons}) "
                           f"exec_ok={exec_grid.ok}({exec_grid.reasons})")
    if (demo_grid.rows, demo_grid.cols) != (exec_grid.rows, exec_grid.cols):
        exec_grid = detect_grid_multi(exec_frames, expected_rc=(demo_grid.rows, demo_grid.cols))

    p_fk0, q_fk0 = ep.kin.fk_pose(ep.obs.q)
    R_fk0 = ep.kin._rot(ep.kin.base_q) @ ep.kin._rot(q_fk0)
    stick = fit_stick_from_depth(ep.obs.wrist_depth, ep.obs.wrist_extrinsic, wrist_K,
                                 p_fk0, R_fk0, table_z=exec_grid.table_z, source="wrist")
    log(f"stick wrist_t0: ok={stick.ok} ang={stick.angle_deg:.2f}deg L={stick.length * 1000:.1f}mm "
        f"R={stick.radius * 1000:.1f}mm n={stick.n_pts} resid={stick.resid_med * 1000:.2f}mm why={stick.reasons}")
    if not stick.ok and ep.obs.p[2] < 0.25:
        sc_f = fit_stick_from_depth(ep.obs.depth, ep.obs.extrinsic, front_K,
                                    p_fk0, R_fk0, table_z=exec_grid.table_z, source="front")
        if sc_f.ok:
            stick = sc_f
            log(f"stick front_t0: ok={stick.ok} ang={stick.angle_deg:.2f}deg L={stick.length * 1000:.1f}mm")

    i1 = min(i1, demo_end)
    vis_nodes, vis_frames, vis_meta = extract_visual_pattern(vid_rgb[:demo_end], tip_xyz[:demo_end], demo_grid, ext0, front_K, i0, i1)
    kin_nodes, kin_frames, kin_meta = extract_kinematic_pattern(tip_xyz[:demo_end], vid_src[:demo_end], demo_grid, i0, i1)
    log(f"video pattern (phase {i0}..{i1}/{n_vid}): vis={vis_nodes} ({vis_meta}) | kin={kin_nodes} ({kin_meta})")

    force_model = os.environ.get("COMPASS_PL_FORCE_MODEL", "0") == "1"
    no_model = os.environ.get("COMPASS_PL_NO_MODEL", "0") == "1" or os.environ.get("COMPASS_VPO_VARIANT", "") == "nomodel"

    ok_ev, ev_reasons = ec.all_ok(
        ec.count_plausible(len(vis_nodes), lo=2, hi=25, what="visual pattern length"),
        ec.count_plausible(len(kin_nodes), lo=2, hi=25, what="kinematic pattern length"),
        (vis_nodes == kin_nodes, [] if vis_nodes == kin_nodes else [f"vis {vis_nodes} != kin {kin_nodes}"]),
        (not force_model, [] if not force_model else ["forced model check"]),
    )

    ladder = FallbackLadder(log=log)
    triggers = []
    model_used = False

    def ask_pattern():
        nonlocal model_used
        if no_model:
            return asr.Answer(ok=False, reason="model disabled by variant")
        triggers.append("pattern_uncertain:" + "; ".join(ev_reasons))
        sheet = asr.AnswerSheet(
            max_calls=max(1, ctx.max_calls - len(ctx.calls)),
            timeout=100,
            retries=0,
            cache_dir=ctx.dump / "answer_sheet",
            log=log,
        )
        cands = demo_grid.candidates(ext0, front_K, z_top=demo_grid.table_z + 0.015)
        key_idx = sorted(set(vis_frames + kin_frames))
        if not key_idx and i1 > i0:
            key_idx = np.linspace(i0, i1 - 1, min(8, i1 - i0)).round().astype(int).tolist()
        if len(key_idx) > 16:
            sel = np.linspace(0, len(key_idx) - 1, 16).round().astype(int)
            key_idx = [key_idx[j] for j in sel]
        keys = [(f"video frame {k}", vid_rgb[k]) for k in key_idx]
        vis_ids = [demo_grid.rc_to_id(rc) for rc in vis_nodes]
        kin_ids = [demo_grid.rc_to_id(rc) for rc in kin_nodes]
        hint = f"visual_red={vis_ids}, kinematic_dwell={kin_ids}"
        q = ("List in exact chronological order the candidate numbers of the grid dots that are the vertices "
             "of the pattern drawn by the stick in the video (dots where the stick stops or highlights red; "
             "do not include intermediate dots passed straight over without stopping).")
        ans = sheet.ask(
            q,
            candidates=cands,
            current=vid_rgb[0] if n_vid > 0 else ep.obs.rgb,
            keys=keys,
            hint=hint,
            mark_keys=True,
            blends=False,
            crops=0,
            tag="pattern_compile",
        )
        if sheet.records:
            ctx.calls.extend(sheet.records)
        model_used = True
        return ans

    def accept_pattern_ans(ans) -> bool:
        if not ans.ids or len(ans.ids) < 2 or ans.confidence == "low":
            return False
        rcs = [demo_grid.id_to_rc(int(i)) for i in ans.ids]
        return all(rc is not None for rc in rcs)

    def heuristic_pattern():
        if vis_meta.get("muted") and len(kin_nodes) >= 2:
            return kin_nodes
        if len(vis_nodes) >= 2 and vis_meta.get("max_red", 0.0) >= 100.0:
            return vis_nodes
        if len(kin_nodes) >= 2:
            return kin_nodes
        return vis_nodes if len(vis_nodes) >= 2 else None

    best_mem = kin_nodes if len(kin_nodes) >= len(vis_nodes) else vis_nodes
    ev_obj = ec.Evidence(vis_nodes if ok_ev else None, (ok_ev, ev_reasons))
    dec = ladder.decide(
        "pattern",
        needs_memory=True,
        evidence=ev_obj,
        ask=ask_pattern,
        heuristic=heuristic_pattern,
        heuristic_keeps_memory=True,
        memory_guess=best_mem,
        accept=accept_pattern_ans,
    )

    if dec.route == "model":
        pattern_rc = [demo_grid.id_to_rc(int(i)) for i in dec.value]
        dedup = []
        for rc in pattern_rc:
            if rc is not None and (not dedup or dedup[-1] != rc):
                dedup.append(rc)
        pattern_rc = dedup
    else:
        pattern_rc = list(dec.value or [])

    if len(pattern_rc) < 2:
        raise RuntimeError(f"could not extract valid pattern (>=2 nodes): {pattern_rc}")

    compile_info = {
        "route": dec.route,
        "uncertain": dec.uncertain,
        "reasons": dec.reasons,
        "triggers": triggers,
        "model_used": model_used,
        "fallback_counts": ladder.counts(),
        "vis_len": len(vis_nodes),
        "kin_len": len(kin_nodes),
        "vis_max_red": vis_meta.get("max_red", 0.0),
    }
    return PatternLockField(ctx, demo_grid, exec_grid, pattern_rc, stick, front_K, wrist_K, compile_info)
