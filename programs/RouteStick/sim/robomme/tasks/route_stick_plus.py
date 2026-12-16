"""COMPASS2-High fine skill for RoboMME-Plus RouteStick.

Geometry-first multi-view layout fitting (front + wrist RGB-D -> 9-slot collinear lattice),
wrist-depth tool-length calibration (short / normal / long sticks), conditioning-video route
parsing with red-highlight cross-check, high-effort VLM layout/tool/route verification,
radial-yaw obstacle-clearing elliptical arc stages with joint7-unwinding in-place lift-turns,
longer-activation target dwell, and live moving-board tracking + reactive yield/widening.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

import perception
from field import Bump, Stage, Workspace
from plus_episode import PlusKinematics
from tasks import evidence_check as ec
from tasks import plus_geo as pg
from tasks.premises import BROKEN, OK, UNKNOWN, Check, Premise, PremiseMonitor, Resolution
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="RouteStick",
    build_plus="tasks.route_stick_plus:build_plus",
    robot="tool",
    skill="route_stick",
    injector="tools.route_stick.inject:make",
    opts={"max_model_calls": 6, "reserve_steps": 160, "vlm_verify": True},
)

WS_X = (-0.42, 0.30)
WS_Y = (-0.46, 0.46)
J7_NEUTRAL = 0.7854
J7_MIN = -2.72
J7_MAX = 2.72


# ---------------------------------------------------------------------------
# Basic geometry & orientation helpers
# ---------------------------------------------------------------------------
def wrap_angle(a: float) -> float:
    return float((a + math.pi) % (2.0 * math.pi) - math.pi)


def quat_from_yaw(yaw: float) -> np.ndarray:
    """Base-frame unit quaternion (w, x, y, z) for vertical downward stick rpy=(-pi, 0, yaw)."""
    return np.array([0.0, math.cos(0.5 * yaw), math.sin(0.5 * yaw), 0.0], dtype=float)


def yaw_from_quat(q: np.ndarray) -> float:
    """Extract yaw from vertical downward stick quaternion [0, cos(y/2), sin(y/2), 0]."""
    q = np.asarray(q, dtype=float)
    # Handle sign ambiguity q == -q: in rpy=(-pi, 0, yaw), q = +- [0, cos(y/2), sin(y/2), 0]
    # More generally from rotation matrix of quaternion (w, x, y, z):
    w, x, y, z = q
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r10 = 2.0 * (x * y + z * w)
    return float(math.atan2(r10, r00))


def backproject(depth_mm: np.ndarray, K: np.ndarray, ext: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Back-project depth (millimetres or metres) into world xyz (H, W, 3) + valid mask."""
    d = np.asarray(depth_mm, dtype=np.float64).squeeze()
    if d.ndim != 2:
        return np.zeros((1, 1, 3)), np.zeros((1, 1), dtype=bool)
    if np.nanmax(d) > 20.0:
        d = d / 1000.0
    H, W = d.shape
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    valid = np.isfinite(d) & (d > 0.03) & (d < 3.0)
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    pts_c = np.stack([(u - cx) * d / fx, (v - cy) * d / fy, d], axis=-1)
    R = np.asarray(ext, dtype=np.float64)[:, :3]
    t = np.asarray(ext, dtype=np.float64)[:, 3]
    pts_w = np.einsum("ij,hwj->hwi", R.T, pts_c - t)
    return pts_w, valid


def project_world(p_w: np.ndarray, K: np.ndarray, ext: np.ndarray) -> tuple[float, float] | None:
    R = np.asarray(ext, dtype=np.float64)[:, :3]
    t = np.asarray(ext, dtype=np.float64)[:, 3]
    pc = R @ np.asarray(p_w, dtype=np.float64) + t
    if pc[2] <= 0.02:
        return None
    u = float(K[0, 0] * pc[0] / pc[2] + K[0, 2])
    v = float(K[1, 1] * pc[1] / pc[2] + K[1, 2])
    return u, v


def _robot_stick_mask(pts_w: np.ndarray, q: np.ndarray | None, tcp: np.ndarray | None,
                      yaw: float = 0.0, hand_margin: float = 0.025, full_arm: bool = True) -> np.ndarray:
    """Boolean mask of world points belonging to the robot arm, hand, camera mount, or stick."""
    mask = np.zeros(pts_w.shape[:2], dtype=bool)
    if full_arm and q is not None and np.all(np.isfinite(q)):
        try:
            eef_v3 = None if tcp is None else (np.asarray(tcp, dtype=float)[:3] + np.array([0.0, 0.0, 0.0466]))
            mask |= pg.robot_mask(pts_w, q, eef=eef_v3, finger=0.0, margin=max(0.012, hand_margin))
        except Exception:
            pass
    if tcp is None or not np.all(np.isfinite(tcp)):
        return mask
    tx, ty, tz = float(tcp[0]), float(tcp[1]), float(tcp[2])
    # 1. Stick vertical cylinder around tcp: from tz - 0.02 up to tz + 0.16
    dxy = np.hypot(pts_w[..., 0] - tx, pts_w[..., 1] - ty)
    mask |= (dxy < 0.026) & (pts_w[..., 2] > max(0.032, tz - 0.015)) & (pts_w[..., 2] < tz + 0.16)
    # 2. Oriented panda_hand + wrist camera box: local X in [-0.045, +0.075], local Y in [-0.115, +0.115],
    #    z in [tz + 0.085, tz + 0.24]
    dx = pts_w[..., 0] - tx
    dy = pts_w[..., 1] - ty
    c, s = math.cos(yaw), math.sin(yaw)
    lx = c * dx + s * dy
    ly = -s * dx + c * dy
    mask |= (
        (lx > -0.035 - hand_margin) & (lx < 0.062 + hand_margin)
        & (np.abs(ly) < 0.095 + hand_margin)
        & (pts_w[..., 2] > tz + 0.095) & (pts_w[..., 2] < tz + 0.25)
    )
    # 3. Upper arm / robot base links
    mask |= (pts_w[..., 2] > tz + 0.20)
    mask |= (pts_w[..., 0] < -0.36) & (np.abs(pts_w[..., 1]) < 0.18) & (pts_w[..., 2] > 0.03)
    return mask


# ---------------------------------------------------------------------------
# Multi-view depth-first 9-slot collinear layout fitting
# ---------------------------------------------------------------------------
@dataclass
class RouteLayout:
    targets: np.ndarray            # (5, 2) world xy of T0..T4
    boards: np.ndarray             # (4, 2) world xy of B0..B3
    board_heights: np.ndarray      # (4,) height above table_z
    board_half_len: np.ndarray     # (4,) half-length perpendicular to target line
    board_half_wid: np.ndarray     # (4,) half-width along target line
    board_rgbs: np.ndarray         # (4, 3) median RGB of each board top face
    table_z: float
    origin: np.ndarray             # (2,) world xy of T0
    u_dir: np.ndarray              # (2,) unit vector along T0 -> T4
    v_dir: np.ndarray              # (2,) left normal (-u_y, u_x)
    spacing: float                 # target-to-target spacing (~0.145 - 0.160 m)
    n_obs_targets: int
    n_obs_boards: int
    fit_rms: float
    extra_distractors: int
    front_occluded_targets: list[int] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _extract_view_candidates(rgb: np.ndarray, depth_mm: np.ndarray, K: np.ndarray, ext: np.ndarray,
                             q: np.ndarray | None, tcp: np.ndarray | None,
                             yaw: float = 0.0) -> tuple[float, list[dict], list[dict]]:
    """Detect target-disk candidates and tall-board candidates from one RGB-D view."""
    pts_w, valid = backproject(depth_mm, K, ext)
    in_ws = (
        valid
        & (pts_w[..., 0] > WS_X[0]) & (pts_w[..., 0] < WS_X[1])
        & (pts_w[..., 1] > WS_Y[0]) & (pts_w[..., 1] < WS_Y[1])
    )
    rob = _robot_stick_mask(pts_w, q, tcp, yaw=yaw)
    ws = in_ws & (~rob)
    low_pts = pts_w[ws & (pts_w[..., 2] > -0.04) & (pts_w[..., 2] < 0.025), 2]
    table_z = float(np.median(low_pts)) if len(low_pts) > 50 else 0.0

    # Grid height map (4mm cells) for geometry-first connected components
    cell = 0.004
    nx = int(round((WS_X[1] - WS_X[0]) / cell))
    ny = int(round((WS_Y[1] - WS_Y[0]) / cell))

    # --- Boards: height in [0.055, 0.28] m above table_z
    b_mask = ws & (pts_w[..., 2] > table_z + 0.055) & (pts_w[..., 2] < table_z + 0.28)
    bhmap = np.full((nx, ny), -1.0)
    if b_mask.any():
        ix = np.clip(((pts_w[b_mask, 0] - WS_X[0]) / cell).astype(int), 0, nx - 1)
        iy = np.clip(((pts_w[b_mask, 1] - WS_Y[0]) / cell).astype(int), 0, ny - 1)
        np.maximum.at(bhmap, (ix, iy), pts_w[b_mask, 2] - table_z)
    # Dilate by 1 cell to bridge perspective aliasing stripes on board tops
    b_bin = ndimage.binary_closing(bhmap > 0.055, iterations=1)
    blbl, nbl = ndimage.label(b_bin)
    boards = []
    for k in range(1, nbl + 1):
        c = (blbl == k) & (bhmap > 0.055)
        if c.sum() < 8:
            continue
        hs = bhmap[c]
        top_h = float(np.percentile(hs, 92))
        # Use top-face cells to avoid perspective side-wall centroid bias
        top_c = c & (bhmap >= top_h - 0.014)
        if top_c.sum() < 4:
            top_c = c
        xs = WS_X[0] + (np.where(top_c)[0] + 0.5) * cell
        ys = WS_Y[0] + (np.where(top_c)[1] + 0.5) * cell
        pts2 = np.column_stack([xs, ys])
        ctr = np.median(pts2, axis=0)
        area_cm2 = float(top_c.sum()) * (cell * 100.0) ** 2
        if area_cm2 > 95.0:
            continue
        # Extract median RGB of top-face pixels
        px_sel = b_mask & (pts_w[..., 2] >= table_z + top_h - 0.015) & (
            np.hypot(pts_w[..., 0] - ctr[0], pts_w[..., 1] - ctr[1]) < 0.045
        )
        med_rgb = np.median(rgb[px_sel], axis=0) if px_sel.sum() >= 5 else np.array([128.0, 128.0, 128.0])
        boards.append({
            "xy": ctr,
            "top_h": top_h,
            "pts2": pts2,
            "area_cm2": area_cm2,
            "rgb": med_rgb,
        })

    # --- Targets: height in [0.006, 0.036] m above table_z (geometry-first via plus_geo + height map!)
    t_mask = ws & (pts_w[..., 2] > table_z + 0.006) & (pts_w[..., 2] < table_z + 0.036)
    thmap = np.full((nx, ny), -1.0)
    if t_mask.any():
        ix = np.clip(((pts_w[t_mask, 0] - WS_X[0]) / cell).astype(int), 0, nx - 1)
        iy = np.clip(((pts_w[t_mask, 1] - WS_Y[0]) / cell).astype(int), 0, ny - 1)
        np.maximum.at(thmap, (ix, iy), pts_w[t_mask, 2] - table_z)
    # Exclude cells near detected boards (side-wall bases of tall boards)
    b_excl = ndimage.binary_dilation(bhmap > 0.055, iterations=3)
    t_bin = (thmap > 0.006) & (thmap < 0.036) & (~b_excl)
    t_bin = ndimage.binary_closing(t_bin, iterations=1)
    tlbl, ntl = ndimage.label(t_bin)
    targets = []
    for k in range(1, ntl + 1):
        c = (tlbl == k) & (thmap > 0.006)
        n_cells = int(c.sum())
        area_cm2 = n_cells * (cell * 100.0) ** 2
        if area_cm2 < 3.5 or area_cm2 > 45.0:
            continue
        xs = WS_X[0] + (np.where(c)[0] + 0.5) * cell
        ys = WS_Y[0] + (np.where(c)[1] + 0.5) * cell
        pts2 = np.column_stack([xs, ys])
        ctr = np.median(pts2, axis=0)
        # Aspect ratio sanity check (targets are round disks)
        cov = np.cov((pts2 - ctr).T) if len(pts2) > 3 else np.eye(2)
        evals = np.maximum(np.linalg.eigvalsh(cov), 1e-8)
        aspect = float(math.sqrt(evals[1] / evals[0]))
        if aspect > 2.6:
            continue
        # Low-saturation bonus (don't reject tinted targets under colored light, only track as attribute)
        px_sel = t_mask & (np.hypot(pts_w[..., 0] - ctr[0], pts_w[..., 1] - ctr[1]) < 0.024)
        med_rgb = np.median(rgb[px_sel], axis=0) if px_sel.sum() >= 4 else np.array([180.0, 180.0, 180.0])
        mx = float(np.max(med_rgb)) + 1e-5
        sat = float((np.max(med_rgb) - np.min(med_rgb)) / mx)
        targets.append({
            "xy": ctr,
            "top_h": float(np.percentile(thmap[c], 85)),
            "area_cm2": area_cm2,
            "aspect": aspect,
            "rgb": med_rgb,
            "sat": sat,
        })
    return table_z, boards, targets


def _merge_candidates(primary: list[dict], secondary: list[dict], merge_dist: float = 0.032) -> list[dict]:
    """Merge detections across views (primary preferred when overlapping, e.g. wrist over front for targets)."""
    out = [dict(c) for c in primary]
    for s in secondary:
        if all(np.linalg.norm(s["xy"] - p["xy"]) > merge_dist for p in out):
            out.append(dict(s))
    return out


def _fit_9slot_lattice(boards: list[dict], targets: list[dict],
                       ref_u: np.ndarray | None = None,
                       ref_board_rgbs: np.ndarray | None = None) -> dict:
    """Fit a regular 9-slot collinear alternating lattice (T0, B0, T1, B1, T2, B2, T3, B3, T4).

    Rejects off-line distractors via RANSAC over candidate pairs and fills occluded slots from the lattice.
    """
    all_pts = [b["xy"] for b in boards] + [t["xy"] for t in targets]
    all_kind = ["B"] * len(boards) + ["T"] * len(targets)
    if len(all_pts) < 2:
        # Emergency fallback to default centered line
        u = np.array([0.0, 1.0]) if ref_u is None else ref_u / (np.linalg.norm(ref_u) + 1e-9)
        orig = np.array([-0.10, -0.30])
        sp = 0.15
        return {"origin": orig, "u": u, "spacing": sp, "inlier_b": [], "inlier_t": [], "rms": 99.0}

    pts = np.array(all_pts, dtype=float)
    best_score = (-1, -1, -1e9)
    best_line = (pts[0], np.array([0.0, 1.0]))

    # RANSAC over all pairs separated by at least 5 cm
    n = len(pts)
    for i in range(n):
        for j in range(i + 1, n):
            d = pts[j] - pts[i]
            L = float(np.linalg.norm(d))
            if L < 0.05:
                continue
            u = d / L
            v = np.array([-u[1], u[0]])
            perp = np.abs((pts - pts[i]) @ v)
            inl = perp < 0.028
            nb = sum(1 for k, ok in enumerate(inl) if ok and all_kind[k] == "B")
            nt = sum(1 for k, ok in enumerate(inl) if ok and all_kind[k] == "T")
            # Boards are tall & distinctive, prioritize lines explaining up to 4 boards + 5 targets
            score_cnt = min(nb, 4) * 2 + min(nt, 5)
            rms = float(np.sqrt(np.mean(perp[inl] ** 2))) if inl.any() else 1.0
            sc = (score_cnt, min(nb, 4), -rms)
            if sc > best_score:
                best_score = sc
                best_line = (pts[i], u)

    p0, u0 = best_line
    v0 = np.array([-u0[1], u0[0]])
    inl_idx = [k for k in range(n) if abs(float((pts[k] - p0) @ v0)) < 0.030]
    inl_pts = pts[inl_idx]
    ctr = inl_pts.mean(axis=0)
    if len(inl_pts) >= 2:
        _, _, vt = np.linalg.svd(inl_pts - ctr)
        u = vt[0]
    else:
        u = u0
    u = u / (np.linalg.norm(u) + 1e-12)
    # Default canonical orientation: u[1] > 0 (from -y to +y) unless ref_u specifies continuity
    if ref_u is not None:
        if float(np.dot(u, ref_u)) < 0:
            u = -u
    elif u[1] < 0 or (abs(u[1]) < 0.15 and u[0] > 0):
        u = -u
    v = np.array([-u[1], u[0]])

    inlier_b = [b for b in boards if abs(float((b["xy"] - ctr) @ v)) < 0.030]
    inlier_t = [t for t in targets if abs(float((t["xy"] - ctr) @ v)) < 0.030]

    sb = sorted([float((b["xy"] - ctr) @ u) for b in inlier_b])
    st = sorted([float((t["xy"] - ctr) @ u) for t in inlier_t])

    # Estimate half_spacing (slot distance between T_i and B_i)
    diffs = []
    for arr_s in (sb, st):
        for a, b in zip(arr_s[:-1], arr_s[1:]):
            ds = b - a
            if 0.095 <= ds <= 0.22:
                diffs.append(0.5 * ds)
            elif 0.19 <= ds <= 0.44:
                diffs.append(0.25 * ds)
    for sa in st:
        for sbi in sb:
            ds = abs(sa - sbi)
            if 0.048 <= ds <= 0.11:
                diffs.append(ds)
    half_sp_init = float(np.median(diffs)) if diffs else 0.075
    half_sp_init = float(np.clip(half_sp_init, 0.050, 0.105))

    # Grid search (s0, half_sp) to align even slots {0,2,4,6,8} -> st and odd slots {1,3,5,7} -> sb
    cand_s0 = []
    for s in st:
        for slot in (0, 2, 4, 6, 8):
            cand_s0.append(s - slot * half_sp_init)
    for s in sb:
        for slot in (1, 3, 5, 7):
            cand_s0.append(s - slot * half_sp_init)
    if not cand_s0:
        cand_s0 = [-4.0 * half_sp_init]

    best_lat = None
    best_obj = (999, 1e9)
    for hsp in np.linspace(max(0.048, half_sp_init - 0.012), min(0.108, half_sp_init + 0.012), 17):
        for s0_try in cand_s0:
            # Match each observed target to nearest even slot, each board to nearest odd slot
            used_t, used_b = set(), set()
            err2 = 0.0
            n_match = 0
            for s in st:
                slot = int(round((s - s0_try) / (2.0 * hsp))) * 2
                if 0 <= slot <= 8:
                    e = abs(s - (s0_try + slot * hsp))
                    if e < 0.025 and slot not in used_t:
                        used_t.add(slot)
                        err2 += e * e
                        n_match += 1
            for s in sb:
                slot = int(round((s - s0_try - hsp) / (2.0 * hsp))) * 2 + 1
                if 1 <= slot <= 7:
                    e = abs(s - (s0_try + slot * hsp))
                    if e < 0.025 and slot not in used_b:
                        used_b.add(slot)
                        err2 += 1.5 * e * e
                        n_match += 2  # boards carry higher weight
            obj = (-n_match, err2)
            if obj < best_obj:
                best_obj = obj
                best_lat = (s0_try, hsp)

    s0, hsp = best_lat
    # Refine (s0, hsp) by linear least squares on matched (slot_k, s_obs)
    ks, ss = [], []
    for s in st:
        slot = int(round((s - s0) / (2.0 * hsp))) * 2
        if 0 <= slot <= 8 and abs(s - (s0 + slot * hsp)) < 0.025:
            ks.append(slot)
            ss.append(s)
    for s in sb:
        slot = int(round((s - s0 - hsp) / (2.0 * hsp))) * 2 + 1
        if 1 <= slot <= 7 and abs(s - (s0 + slot * hsp)) < 0.025:
            ks.append(slot)
            ss.append(s)
    if len(set(ks)) >= 2:
        A = np.column_stack([np.ones(len(ks)), np.asarray(ks, dtype=float)])
        sol, _, _, _ = np.linalg.lstsq(A, np.asarray(ss, dtype=float), rcond=None)
        if 0.048 <= sol[1] <= 0.11:
            s0, hsp = float(sol[0]), float(sol[1])

    # Re-project 2D origin accurately using perpendicular median of matched inliers
    matched_xy = []
    for b in inlier_b:
        slot = int(round((float((b["xy"] - ctr) @ u) - s0 - hsp) / (2.0 * hsp))) * 2 + 1
        if 1 <= slot <= 7 and abs(float((b["xy"] - ctr) @ u) - (s0 + slot * hsp)) < 0.028:
            matched_xy.append(b["xy"])
    for t in inlier_t:
        slot = int(round((float((t["xy"] - ctr) @ u) - s0) / (2.0 * hsp))) * 2
        if 0 <= slot <= 8 and abs(float((t["xy"] - ctr) @ u) - (s0 + slot * hsp)) < 0.028:
            matched_xy.append(t["xy"])
    if matched_xy:
        mpts = np.array(matched_xy)
        v_off = float(np.median((mpts - ctr) @ v))
        ctr = ctr + v_off * v
        rms = float(np.sqrt(np.mean(((mpts - ctr) @ v) ** 2)))
    else:
        rms = 0.05

    origin = ctr + s0 * u
    # Optional board-color sequence verification against reference video boards (handles >90 deg rotations!)
    if ref_board_rgbs is not None and len(inlier_b) >= 3:
        # Compute observed board RGBs at slots 1,3,5,7
        obs_rgbs = np.full((4, 3), np.nan)
        for bi in range(4):
            slot_xy = origin + (2 * bi + 1) * hsp * u
            cands = [b for b in inlier_b if np.linalg.norm(b["xy"] - slot_xy) < 0.032]
            if cands:
                obs_rgbs[bi] = min(cands, key=lambda b: np.linalg.norm(b["xy"] - slot_xy))["rgb"]
        valid_b = ~np.isnan(obs_rgbs[:, 0])
        if valid_b.sum() >= 3 and ref_u is not None:
            # Check if color sequence is strongly reversed ONLY when line yaw changed by > 55 deg
            ang_diff = abs(math.acos(np.clip(float(np.dot(u, ref_u)), -1.0, 1.0)))
            if ang_diff > math.radians(55.0):
                d_fwd = np.nanmean(np.linalg.norm(obs_rgbs - ref_board_rgbs, axis=1))
                d_rev = np.nanmean(np.linalg.norm(obs_rgbs[::-1] - ref_board_rgbs, axis=1))
                if d_rev + 25.0 < d_fwd:
                    origin = origin + 8.0 * hsp * u
                    u = -u

    return {
        "origin": origin,
        "u": u,
        "spacing": 2.0 * hsp,
        "inlier_b": inlier_b,
        "inlier_t": inlier_t,
        "rms": rms,
    }


def fit_route_layout(front_rgb: np.ndarray, front_depth: np.ndarray, K_f: np.ndarray, ext_f: np.ndarray,
                     wrist_rgb: np.ndarray | None = None, wrist_depth: np.ndarray | None = None,
                     K_w: np.ndarray | None = None, ext_w: np.ndarray | None = None,
                     q: np.ndarray | None = None, tcp: np.ndarray | None = None,
                     ref_layout: RouteLayout | None = None) -> RouteLayout:
    """Fit the 5 targets + 4 boards from front (+ wrist when high) RGB-D."""
    yaw = 0.0
    tz_f, boards_f, targets_f = _extract_view_candidates(front_rgb, front_depth, K_f, ext_f, q, tcp, yaw=yaw)

    # Fuse wrist view when available and camera is high enough to see the whole board line
    boards_all = boards_f
    targets_all = targets_f
    use_wrist = (
        wrist_rgb is not None and wrist_depth is not None and ext_w is not None
        and (tcp is None or float(tcp[2]) > 0.25)
    )
    if use_wrist:
        Kw = K_w if K_w is not None else K_f
        _, boards_w, targets_w = _extract_view_candidates(wrist_rgb, wrist_depth, Kw, ext_w, q, tcp, yaw=yaw)
        # Wrist view is top-down: never occluded by tall boards! Prefer wrist for targets, front for tall boards.
        targets_all = _merge_candidates(targets_w, targets_f, merge_dist=0.032)
        boards_all = _merge_candidates(boards_f, boards_w, merge_dist=0.035)

    # Also cross-check with shared plus_geo.detect on front view (captures low-contrast / grey-on-grey)
    try:
        pg_fr = pg.Frame(front_rgb, front_depth, ext_f, K_f, q=q, eef=tcp, cam="front")
        pg_sc = pg.detect(pg_fr, drop=("fragment",))
        pg_t, pg_b = [], []
        for ob in pg_sc.objects:
            xy = np.asarray(ob.xy, dtype=float)
            if 0.006 <= ob.top <= 0.036 and 3.5 <= ob.area <= 45.0:
                pg_t.append({"xy": xy, "top_h": ob.top, "area_cm2": ob.area, "aspect": ob.length / max(ob.width, 1e-3),
                             "rgb": np.array(ob.colour.get("rgb", [180, 180, 180]), dtype=float), "sat": 0.1})
            elif 0.055 <= ob.top <= 0.28 and ob.area <= 95.0:
                pg_b.append({"xy": xy, "top_h": ob.top, "pts2": np.array([xy]), "area_cm2": ob.area,
                             "rgb": np.array(ob.colour.get("rgb", [128, 128, 128]), dtype=float)})
        targets_all = _merge_candidates(targets_all, pg_t, merge_dist=0.032)
        boards_all = _merge_candidates(boards_all, pg_b, merge_dist=0.035)
    except Exception:
        pass

    fit = _fit_9slot_lattice(
        boards_all,
        targets_all,
        ref_u=None if ref_layout is None else ref_layout.u_dir,
        ref_board_rgbs=None if ref_layout is None else ref_layout.board_rgbs,
    )
    origin = fit["origin"]
    u = fit["u"]
    v = np.array([-u[1], u[0]])
    sp = fit["spacing"]
    hsp = 0.5 * sp

    targets_xy = np.array([origin + (2 * i) * hsp * u for i in range(5)], dtype=float)
    boards_xy = np.array([origin + (2 * i + 1) * hsp * u for i in range(4)], dtype=float)

    # Measure per-board height, half-len (perp), half-wid (along), and RGB from matched detections
    board_h = np.full(4, 0.10, dtype=float)
    board_hl = np.full(4, 0.032, dtype=float)
    board_hw = np.full(4, 0.017, dtype=float)
    board_rgbs = np.full((4, 3), 128.0, dtype=float)
    n_obs_b = 0
    for bi in range(4):
        cands = [b for b in boards_all if np.linalg.norm(b["xy"] - boards_xy[bi]) < 0.038]
        if cands:
            n_obs_b += 1
            b = min(cands, key=lambda x: np.linalg.norm(x["xy"] - boards_xy[bi]))
            board_h[bi] = float(b["top_h"])
            board_rgbs[bi] = np.asarray(b["rgb"], dtype=float)
            pts2 = b.get("pts2")
            if pts2 is not None and len(pts2) >= 6:
                rel = pts2 - boards_xy[bi][None, :]
                pv = rel @ v
                pu = rel @ u
                board_hl[bi] = float(np.clip(0.5 * (np.percentile(pv, 95) - np.percentile(pv, 5)) + 0.004, 0.022, 0.075))
                board_hw[bi] = float(np.clip(0.5 * (np.percentile(pu, 95) - np.percentile(pu, 5)) + 0.004, 0.012, 0.045))
    obs_hs = [board_h[i] for i in range(4) if any(np.linalg.norm(b["xy"] - boards_xy[i]) < 0.038 for b in boards_all)]
    if obs_hs:
        med_h = float(np.median(obs_hs))
        for bi in range(4):
            if abs(board_h[bi] - med_h) > 0.022 or all(np.linalg.norm(b["xy"] - boards_xy[bi]) >= 0.038 for b in boards_all):
                board_h[bi] = med_h
    elif ref_layout is not None:
        board_h[:] = ref_layout.board_heights

    # Count observed targets (overall and front-only to flag front occlusion!)
    n_obs_t = 0
    front_occluded = []
    for ti in range(5):
        if any(np.linalg.norm(t["xy"] - targets_xy[ti]) < 0.032 for t in targets_all):
            n_obs_t += 1
        if not any(np.linalg.norm(t["xy"] - targets_xy[ti]) < 0.035 for t in targets_f):
            front_occluded.append(ti)

    # Count off-line distractors
    extra_d = (len(boards_all) - len(fit["inlier_b"])) + (len(targets_all) - len(fit["inlier_t"]))
    warnings = []
    if n_obs_t < 4:
        warnings.append(f"only {n_obs_t}/5 targets observed directly")
    if n_obs_b < 4:
        warnings.append(f"only {n_obs_b}/4 boards observed directly")
    if fit["rms"] > 0.012:
        warnings.append(f"collinearity rms {fit['rms']:.4f} m")
    if front_occluded:
        warnings.append(f"front-occluded targets {front_occluded}")
    if extra_d > 0:
        warnings.append(f"{extra_d} off-line distractor candidates")

    return RouteLayout(
        targets=targets_xy,
        boards=boards_xy,
        board_heights=board_h,
        board_half_len=board_hl,
        board_half_wid=board_hw,
        board_rgbs=board_rgbs,
        table_z=tz_f,
        origin=origin,
        u_dir=u,
        v_dir=v,
        spacing=sp,
        n_obs_targets=n_obs_t,
        n_obs_boards=n_obs_b,
        fit_rms=fit["rms"],
        extra_distractors=extra_d,
        front_occluded_targets=front_occluded,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# Tool (stick) geometry measurement from wrist depth at reset
# ---------------------------------------------------------------------------
@dataclass
class StickGeometry:
    found: bool
    dL: float               # >0 means shorter stick than standard 10cm stick, <0 means longer
    z_draw: float           # desired TCP z during drawing
    z_lift: float           # desired TCP z during in-place yaw flip
    need_yaw_avoid: bool    # True when panda_hand bottom at z_draw could collide with boards
    n_px: int
    lat_offset: float
    source: str


def measure_stick_geometry(reset: dict, board_top_h: float, table_z: float) -> StickGeometry:
    """Measure actual stick shortening/elongation from wrist depth at exec0 and derive z_draw / z_lift."""
    tcp = np.asarray(reset["eef"][:3], dtype=float) if reset.get("eef") is not None else np.array([-0.06, 0.0, 0.4745])
    tcp_z = float(tcp[2])

    # Case 1: Original RoboMME starts already lowered on T_start (tcp_z <= 0.16 m)
    if tcp_z <= 0.16:
        z_draw = float(np.clip(tcp_z, 0.015, 0.090))
        need_yaw = (z_draw + 0.100) < (table_z + board_top_h + 0.025)
        z_lift = float(np.clip(max(z_draw + 0.035, table_z + board_top_h - 0.076), z_draw + 0.025, 0.115))
        return StickGeometry(True, 0.0, z_draw, z_lift, need_yaw, 0, 0.0, "start_on_target")

    # Case 2: Plus execution starts at home pose (tcp_z ~ 0.4745 m); measure stick in wrist depth!
    wd = reset.get("wrist_depth")
    wext = reset.get("wrist_extrinsic")
    wK = reset.get("wrist_intrinsics")
    if wK is None:
        wK = reset.get("intrinsics") if reset.get("intrinsics") is not None else perception.K_DEFAULT

    if wd is not None and wext is not None:
        pts_w, valid = backproject(wd, np.asarray(wK, dtype=float), np.asarray(wext, dtype=float))
        d_m = np.asarray(wd, dtype=np.float64).squeeze()
        if np.nanmax(d_m) > 20.0:
            d_m = d_m / 1000.0
        dxy = np.hypot(pts_w[..., 0] - tcp[0], pts_w[..., 1] - tcp[1])
        # Stick lies below panda_hand bottom (tcp_z + 0.100) and above boards (> 0.22 m)
        m = valid & (d_m > 0.04) & (d_m < 0.42) & (dxy < 0.045) & (pts_w[..., 2] > 0.22) & (pts_w[..., 2] < tcp_z + 0.095)
        if int(m.sum()) >= 50:
            zs = pts_w[m, 2]
            z_min = float(np.percentile(zs, 0.3))
            # Standard stick has z_min = tcp_z + 0.001 m
            dL = z_min - (tcp_z + 0.001)
            tip_m = m & (pts_w[..., 2] <= z_min + 0.012)
            tip_xy = pts_w[tip_m, :2].mean(axis=0)
            lat_off = float(np.linalg.norm(tip_xy - tcp[:2]))
            if dL > 0.012:
                # Shortened stick: keep physical tip safely inside valid drawing envelope (~2.5mm below ceiling)
                z_draw = float(np.clip(0.0750 - dL, 0.012, 0.068))
            elif dL < -0.012:
                # Longer stick: raise TCP so tip stays safely at ~0.068 m above table
                z_draw = float(np.clip(0.0680 - dL, 0.068, 0.132))
            else:
                dL = 0.0
                z_draw = 0.0680
            hand_bottom = z_draw + 0.100
            need_yaw = hand_bottom < (table_z + board_top_h + 0.025)
            max_lift = min(table_z + 0.135, table_z + 0.155 - max(dL, 0.0))
            z_lift = float(np.clip(max(z_draw + 0.035, table_z + board_top_h - 0.076), z_draw + 0.025, max(z_draw + 0.028, max_lift)))
            return StickGeometry(True, round(dL, 4), round(z_draw, 4), round(z_lift, 4), need_yaw, int(m.sum()), round(lat_off, 4), "wrist_depth")

    # Fallback if wrist depth unavailable
    z_draw = float(table_z + 0.070)
    need_yaw = (z_draw + 0.100) < (table_z + board_top_h + 0.025)
    z_lift = float(np.clip(max(z_draw + 0.035, table_z + board_top_h - 0.076), z_draw + 0.025, 0.115))
    return StickGeometry(False, 0.0, z_draw, z_lift, need_yaw, 0, 0.0, "fallback_default")


# ---------------------------------------------------------------------------
# Conditioning-video route parser (EEF + FK fallback + red-highlight cross-check)
# ---------------------------------------------------------------------------
@dataclass
class RouteHop:
    src: int
    dst: int
    direction: str          # "clockwise" | "counterclockwise"
    max_lat: float
    avg_lat: float
    n_frames: int
    apex_frame: int = 0


@dataclass
class ParsedRoute:
    start_idx: int
    hops: list[RouteHop]
    highlight_seq: list[int]
    agree_highlight: bool
    warnings: list[str]


def parse_video_route(vid_eef: np.ndarray, vid_joints: np.ndarray, vid_rgb: np.ndarray,
                      vid_layout: RouteLayout, K_f: np.ndarray, ext_f: np.ndarray,
                      kin: PlusKinematics | None = None) -> ParsedRoute:
    """Extract topological route (start_idx, [(src, dst, cw/ccw), ...]) from conditioning video."""
    warnings = []
    n = len(vid_eef)
    if n < 3:
        return ParsedRoute(2, [], [], False, ["video too short"])

    pos = np.asarray(vid_eef[:, :3], dtype=float).copy()
    # Fill any NaN EEF rows via FK if joints are available
    if np.isnan(pos).any() and vid_joints is not None and len(vid_joints) == n:
        if kin is None:
            kin = PlusKinematics()
        for i in range(n):
            if np.isnan(pos[i]).any() and not np.isnan(vid_joints[i]).any():
                pos[i] = kin.fk(vid_joints[i])

    # Identify drawing-plane frames (exclude initial descent from home and reset-to-home at end)
    valid_z = np.isfinite(pos[:, 2])
    low_vals = pos[valid_z & (pos[:, 2] < 0.145), 2]
    z_draw_vid = float(np.percentile(low_vals, 20)) if len(low_vals) >= 5 else 0.070
    in_draw = valid_z & (pos[:, 2] < z_draw_vid + 0.038)

    # Use longest contiguous drawing block (drops any post-demo reset lift or pre-demo descent)
    lbl, nl = ndimage.label(in_draw)
    if nl == 0:
        return ParsedRoute(2, [], [], False, ["no low-z frames in conditioning video"])
    best_blk = max(range(1, nl + 1), key=lambda k: int((lbl == k).sum()))
    draw_idx = np.where(lbl == best_blk)[0]

    # Detect target visits within visit_r of T0..T4 inside draw_idx
    visit_r = max(0.028, min(0.038, 0.23 * vid_layout.spacing))
    targets = vid_layout.targets
    visits: list[tuple[int, int, int, float]] = []  # (ti, first_idx, last_idx, min_d)
    cur_t = None
    t_first, t_last, best_d = -1, -1, 999.0
    for idx in draw_idx:
        dists = np.linalg.norm(targets - pos[idx, :2][None, :], axis=1)
        ti = int(np.argmin(dists))
        d = float(dists[ti])
        if d <= visit_r:
            if cur_t is None:
                cur_t, t_first, t_last, best_d = ti, int(idx), int(idx), d
            elif ti == cur_t:
                t_last = int(idx)
                best_d = min(best_d, d)
            else:
                visits.append((cur_t, t_first, t_last, best_d))
                cur_t, t_first, t_last, best_d = ti, int(idx), int(idx), d
        else:
            if cur_t is not None:
                visits.append((cur_t, t_first, t_last, best_d))
                cur_t = None
    if cur_t is not None:
        visits.append((cur_t, t_first, t_last, best_d))

    # Merge consecutive visits to the SAME target if the stick never swung around a board in between
    merged: list[tuple[int, int, int, float]] = []
    for v in visits:
        if merged and merged[-1][0] == v[0]:
            seg = pos[merged[-1][2]:v[1] + 1, :2]
            max_disp = float(np.max(np.linalg.norm(seg - targets[v[0]][None, :], axis=1))) if len(seg) else 0.0
            if max_disp < 0.055:
                p = merged[-1]
                merged[-1] = (p[0], p[1], v[2], min(p[3], v[3]))
                continue
        merged.append(v)

    # Expand any 2-step skip (e.g. if a very fast downsampled video missed a brief touch on intermediate target)
    expanded: list[tuple[int, int, int, float]] = []
    for v in merged:
        if expanded and abs(v[0] - expanded[-1][0]) > 1:
            a, _, l1, _ = expanded[-1]
            b, e2, _, _ = v
            step_dir = 1 if b > a else -1
            cur_l = l1
            for mid_t in range(a + step_dir, b, step_dir):
                seg = pos[cur_l:e2 + 1, :2]
                if len(seg) > 0:
                    dm = np.linalg.norm(seg - targets[mid_t][None, :], axis=1)
                    k_mid = cur_l + int(np.argmin(dm))
                    expanded.append((mid_t, k_mid, k_mid, float(dm.min())))
                    cur_l = k_mid
                    warnings.append(f"interpolated fast touch on T{mid_t} (d={dm.min():.3f}m)")
        expanded.append(v)

    hops: list[RouteHop] = []
    for i in range(len(expanded) - 1):
        a, _, l1, _ = expanded[i]
        b, e2, _, _ = expanded[i + 1]
        if a == b:
            continue
        seg = pos[l1:e2 + 1, :2]
        if len(seg) < 2:
            warnings.append(f"hop {i} T{a}->T{b} has <2 frames")
            continue
        p1, p2 = targets[a], targets[b]
        line_vec = p2 - p1
        L = float(np.linalg.norm(line_vec)) + 1e-9
        rel = seg - p1[None, :]
        # Exact RouteStick.py sign convention: cross > 0 => clockwise, cross < 0 => counterclockwise
        cross = line_vec[0] * rel[:, 1] - line_vec[1] * rel[:, 0]
        lat = cross / L
        avg_lat = float(np.mean(lat))
        max_lat = float(np.max(np.abs(lat)))
        direction = "clockwise" if avg_lat > 0 else "counterclockwise"
        if abs(avg_lat) < 0.018 or max_lat < 0.042:
            warnings.append(f"hop {i} T{a}->T{b} weak lateral signal avg={avg_lat:.3f} max={max_lat:.3f}")
        k_apex = int(l1 + int(np.argmax(np.abs(lat))))
        hops.append(RouteHop(a, b, direction, round(max_lat, 4), round(avg_lat, 4), len(seg), k_apex))

    # Independent front-RGB red-highlight verification: confirm each EEF-visited target lights up red near its visit
    hl_seq: list[int] = []
    missed_hl: list[int] = []
    if vid_rgb is not None and len(vid_rgb) == n and expanded:
        uvs = [project_world(np.array([xy[0], xy[1], vid_layout.table_z + 0.015]), K_f, ext_f) for xy in targets]
        if all(u is not None for u in uvs):
            for (ti, f_enter, f_leave, _) in expanded:
                u, v = uvs[ti]
                ui, vi = int(round(u)), int(round(v))
                w_lo, w_hi = max(0, f_enter - 4), min(n, f_leave + 8)
                peak_red = 0.0
                for idx in range(w_lo, w_hi, max(1, (w_hi - w_lo) // 8)):
                    rf = vid_rgb[idx].astype(float)
                    patch = rf[max(0, vi - 6):vi + 7, max(0, ui - 6):ui + 7]
                    if patch.size:
                        red = patch[..., 0] - np.maximum(patch[..., 1], patch[..., 2])
                        peak_red = max(peak_red, float(np.percentile(red, 90)))
                if peak_red > 45.0:
                    hl_seq.append(ti)
                else:
                    missed_hl.append(ti)

    agree_hl = (len(missed_hl) == 0)
    if not agree_hl:
        warnings.append(f"targets {missed_hl} lacked red highlight during video visit")
    if len(hops) == 0:
        warnings.append("no hops extracted from video")

    start_idx = expanded[0][0] if expanded else 2
    return ParsedRoute(start_idx, hops, hl_seq, agree_hl, warnings)


# ---------------------------------------------------------------------------
# Evidence sheets for high-effort VLM verification (M4)
# ---------------------------------------------------------------------------
def _draw_layout_markers(img_rgb: np.ndarray, layout: RouteLayout, K: np.ndarray, ext: np.ndarray,
                         title: str) -> Image.Image:
    im = Image.fromarray(img_rgb).resize((384, 384), Image.BILINEAR)
    dr = ImageDraw.Draw(im)
    sx = 384.0 / img_rgb.shape[1]
    sy = 384.0 / img_rgb.shape[0]
    for i, xy in enumerate(layout.targets):
        uv = project_world(np.array([xy[0], xy[1], layout.table_z + 0.015]), K, ext)
        if uv is not None:
            u, v = uv[0] * sx, uv[1] * sy
            dr.ellipse([u - 9, v - 9, u + 9, v + 9], outline=(0, 255, 255), width=2)
            dr.rectangle([u + 8, v - 9, u + 26, v + 5], fill=(0, 0, 0))
            dr.text((u + 10, v - 8), f"T{i}", fill=(0, 255, 255))
    for i, xy in enumerate(layout.boards):
        uv = project_world(np.array([xy[0], xy[1], layout.table_z + layout.board_heights[i]]), K, ext)
        if uv is not None:
            u, v = uv[0] * sx, uv[1] * sy
            dr.rectangle([u - 8, v - 8, u + 8, v + 8], outline=(255, 230, 0), width=2)
            dr.rectangle([u - 12, v - 22, u + 10, v - 9], fill=(0, 0, 0))
            dr.text((u - 10, v - 21), f"B{i}", fill=(255, 230, 0))
    dr.rectangle([0, 0, 260, 16], fill=(0, 0, 0))
    dr.text((4, 2), title, fill=(255, 255, 255))
    return im


def write_vlm_evidence(dump_dir: Path, vid0_rgb: np.ndarray, exec0_rgb: np.ndarray,
                       exec0_wrist: np.ndarray | None, vid_rgb: np.ndarray, vid_eef: np.ndarray,
                       vid_layout: RouteLayout, exec_layout: RouteLayout, stick: StickGeometry,
                       route: ParsedRoute, K_f: np.ndarray, ext_f: np.ndarray,
                       K_w: np.ndarray | None, ext_w: np.ndarray | None,
                       reasons: list[str]) -> None:
    """Write layout_compare.png, route_evidence.png, and route_summary.txt into ctx.dump."""
    tl = _draw_layout_markers(vid0_rgb, vid_layout, K_f, ext_f, "VIDEO start (front)")
    tr = _draw_layout_markers(exec0_rgb, exec_layout, K_f, ext_f, "EXEC start (front)")
    if exec0_wrist is not None and ext_w is not None:
        Kw = K_w if K_w is not None else K_f
        br = _draw_layout_markers(exec0_wrist, exec_layout, Kw, ext_w, "EXEC start (wrist)")
    elif exec0_wrist is not None:
        br = Image.fromarray(exec0_wrist).resize((384, 384), Image.BILINEAR)
    else:
        br = Image.new("RGB", (384, 384), (30, 30, 30))
    # Bottom-left: video mid-frame (showing stick clearly)
    mid_i = min(len(vid_rgb) - 1, max(0, len(vid_rgb) // 2))
    bl = _draw_layout_markers(vid_rgb[mid_i], vid_layout, K_f, ext_f, f"VIDEO mid f={mid_i} (front)")
    grid = Image.new("RGB", (768, 768), (15, 15, 15))
    grid.paste(tl, (0, 0))
    grid.paste(tr, (384, 0))
    grid.paste(bl, (0, 384))
    grid.paste(br, (384, 384))
    grid.save(dump_dir / "layout_compare.png")

    # route_evidence.png: exact apex keyframes for every hop (up to 10 hops + start + end; always shows final hop!)
    panels: list[tuple[int, str]] = []
    if route.hops:
        n_h = len(route.hops)
        hop_sel = list(range(n_h)) if n_h <= 10 else (list(range(5)) + list(range(n_h - 5, n_h)))
        panels.append((0, "start f=0"))
        for hi in hop_sel:
            fi = int(np.clip(route.hops[hi].apex_frame, 0, len(vid_rgb) - 1))
            panels.append((fi, f"hop{hi} apex f={fi}"))
        panels.append((len(vid_rgb) - 1, f"end f={len(vid_rgb) - 1}"))
    else:
        n_k = min(12, len(vid_rgb))
        for fi in np.unique(np.linspace(0, len(vid_rgb) - 1, n_k).round().astype(int)):
            panels.append((int(fi), f"f={int(fi)}"))
    cols = 4
    rows = (len(panels) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 256, rows * 256), (15, 15, 15))
    for k, (fi, lbl) in enumerate(panels):
        im = Image.fromarray(vid_rgb[fi])
        dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, 165, 14], fill=(0, 0, 0))
        dr.text((2, 1), lbl, fill=(255, 255, 0))
        sheet.paste(im, ((k % cols) * 256, (k // cols) * 256))
    sheet.save(dump_dir / "route_evidence.png")

    hop_lines = [f"  hop {i}: T{h.src} -> T{h.dst} ({h.direction}, max_lat={h.max_lat:.3f}m)" for i, h in enumerate(route.hops)]
    ang_deg = math.degrees(math.acos(np.clip(float(np.dot(vid_layout.u_dir, exec_layout.u_dir)), -1.0, 1.0)))
    shift_m = float(np.linalg.norm(exec_layout.targets.mean(0) - vid_layout.targets.mean(0)))
    summary = "\n".join([
        f"Trigger reasons: {reasons}",
        f"Video layout: {vid_layout.n_obs_targets}/5 targets, {vid_layout.n_obs_boards}/4 boards, spacing={vid_layout.spacing:.4f}m, rms={vid_layout.fit_rms:.4f}m",
        f"Exec  layout: {exec_layout.n_obs_targets}/5 targets, {exec_layout.n_obs_boards}/4 boards, spacing={exec_layout.spacing:.4f}m, rms={exec_layout.fit_rms:.4f}m",
        f"Layout shift: delta_center={shift_m:.4f}m, delta_yaw={ang_deg:.1f}deg, scale={exec_layout.spacing/max(vid_layout.spacing,1e-4):.3f}",
        f"Board heights: {np.round(exec_layout.board_heights, 3).tolist()} m",
        f"Stick (wrist depth): found={stick.found}, dL={stick.dL:+.4f}m, z_draw={stick.z_draw:.4f}m, z_lift={stick.z_lift:.4f}m, need_yaw={stick.need_yaw_avoid}",
        f"Extracted route (start=T{route.start_idx}, {len(route.hops)} hops, hl_agree={route.agree_highlight}):",
        *hop_lines,
    ])
    (dump_dir / "route_summary.txt").write_text(summary + "\n")


# ---------------------------------------------------------------------------
# Live moving-board tracker & Premise
# ---------------------------------------------------------------------------
def detect_wrist_red_and_trail(wrist_rgb: np.ndarray | None,
                               wrist_depth: np.ndarray | None = None) -> tuple[int, int]:
    """Detect table-level activated red target pixels and outside-target white trail pixels in wrist view."""
    if wrist_rgb is None:
        return 0, 0
    roi = np.asarray(wrist_rgb[105:190, 20:236], dtype=float)
    r, g, b = roi[:, :, 0], roi[:, :, 1], roi[:, :, 2]
    red = (r > 70.0) & (r > 1.85 * g + 22.0) & (r > 1.85 * b + 22.0) & ((r - g) > 45.0)
    if wrist_depth is not None:
        wd = np.asarray(wrist_depth, dtype=float).squeeze()
        if wd.ndim == 2 and wd.shape[0] >= 190 and wd.shape[1] >= 236:
            wd_roi = wd[105:190, 20:236]
            if np.nanmax(wd_roi) > 20.0:
                wd_roi = wd_roi / 1000.0
            valid = np.isfinite(wd_roi) & (wd_roi > 0.02) & (wd_roi < 1.5)
            if int(valid.sum()) >= 100:
                table_d = float(np.percentile(wd_roi[valid], 90))
                # Reject vertical boards (>= 3.2 cm closer to wrist camera than table surface)
                table_mask = valid & (wd_roi >= table_d - 0.032)
                red = red & table_mask
    n_red = int(red.sum())
    if n_red >= 30:
        ys, xs = np.where(red)
        cy, cx = float(np.median(ys)), float(np.median(xs))
        dists = np.sqrt((ys - cy) ** 2 + (xs - cx) ** 2)
        rad = min(26.0, float(np.percentile(dists, 98)) + 3.0)
        yy, xx = np.mgrid[0:roi.shape[0], 0:roi.shape[1]]
        d2 = (yy - cy) ** 2 + (xx - cx) ** 2
        ring = (d2 > (rad ** 2)) & (d2 <= (54.0 ** 2))
    else:
        ring = np.zeros(roi.shape[:2], dtype=bool)
    mx = np.max(roi, axis=-1)
    mn = np.min(roi, axis=-1)
    sat = (mx - mn) / (mx + 1e-5)
    thr = min(215.0, max(110.0, 0.85 * float(np.percentile(mx, 99.5))))
    trail = (mx > thr) & (sat < 0.14) & ring
    return n_red, int(trail.sum())


def track_board_live(o, b_rest: np.ndarray, b_prev: np.ndarray, board_h: float, table_z: float,
                     b_rgb: np.ndarray, cur_yaw: float, K_f: np.ndarray,
                     min_px: int = 12, u_dir: np.ndarray | None = None,
                     v_dir: np.ndarray | None = None) -> tuple[np.ndarray | None, int]:
    """Track one board's live top-face 2D center from front depth (with robot hand/stick masked)."""
    if o.depth is None or o.extrinsic is None:
        return None, 0
    pts_w, valid = backproject(o.depth, K_f, o.extrinsic)
    # Search window around rest/prev position (covers up to +-14 cm board stroke!)
    cx, cy = float(b_rest[0]), float(b_rest[1])
    z_lo = table_z + max(0.055, board_h - 0.012)
    z_hi = table_z + board_h + 0.015
    win = (
        valid
        & (np.abs(pts_w[..., 0] - cx) < 0.16)
        & (np.abs(pts_w[..., 1] - cy) < 0.16)
        & (pts_w[..., 2] >= z_lo) & (pts_w[..., 2] <= z_hi)
    )
    if not win.any():
        return None, 0
    # Mask out robot hand + camera mount + stick
    # If board is colored (sat > 0.14), white robot hand is already excluded by color; keep tight mask
    mx_b0 = float(np.max(b_rgb)) + 1e-5
    sat_b0 = float((np.max(b_rgb) - np.min(b_rgb)) / mx_b0)
    hm = 0.004 if (sat_b0 > 0.14 and o.rgb is not None) else 0.012
    rob = _robot_stick_mask(pts_w, o.q, o.p, yaw=cur_yaw, hand_margin=hm, full_arm=(sat_b0 <= 0.14))
    m = win & (~rob)
    if not m.any():
        return None, 0

    # If board has noticeable color saturation, exclude bright achromatic white/silver robot reflections
    mx_b = float(np.max(b_rgb)) + 1e-5
    sat_b = float((np.max(b_rgb) - np.min(b_rgb)) / mx_b)
    if sat_b > 0.14 and o.rgb is not None:
        rf = o.rgb.astype(float)
        # Keep pixels whose RGB is reasonably close to board RGB (rejects bright white robot hand)
        col_d = np.linalg.norm(rf - b_rgb[None, None, :], axis=-1)
        m_col = m & (col_d < 75.0)
        if int(m_col.sum()) >= 8:
            m = m_col

    if int(m.sum()) < 8:
        return None, int(m.sum())

    # Pick connected component closest to b_prev (avoids jumping to an adjacent board!)
    lbl, nl = ndimage.label(m)
    best_xy, best_n, best_d = None, 0, 999.0
    for k in range(1, nl + 1):
        c = lbl == k
        nc = int(c.sum())
        if nc < max(8, int(min_px)):
            continue
        xy = np.median(pts_w[c, :2], axis=0)
        # Allow up to 0.17 m perpendicular motion (|dv|) while keeping |du| <= 0.065 m so it never jumps to adjacent boards
        rel_b = xy - b_rest
        if u_dir is not None and v_dir is not None:
            if abs(float(np.dot(rel_b, u_dir))) > 0.055 or abs(float(np.dot(rel_b, v_dir))) > 0.16:
                continue
        elif float(np.linalg.norm(rel_b)) > 0.125:
            continue
        d_prev = float(np.linalg.norm(xy - b_prev))
        if d_prev < best_d:
            best_d = d_prev
            best_xy = xy
            best_n = nc
    return best_xy, best_n


class BoardClearancePremise(Premise):
    """Checks that the active obstacle board has not shifted into the robot's arc corridor."""

    name = "board_clearance"
    cost = 0
    stale_after = None

    def __init__(self, field_ref):
        self.f = field_ref
        self.last_disp = 0.0

    def check(self, o, step):
        if self.f.active_board_idx is None:
            return Check(OK)
        bi = self.f.active_board_idx
        b_live = self.f.board_live[bi]
        b_rest = self.f.board_rest[bi]
        disp = float(np.linalg.norm(b_live - b_rest))
        self.last_disp = disp
        if self.f.board_blocked_steps >= 95:
            return Check(BROKEN, f"board B{bi} blocking path for {self.f.board_blocked_steps} steps (disp={disp:.3f}m)")
        return Check(OK)

    def resolve(self, window):
        # Mechanical resolution: if board moved back to rest, proceed; if held displaced, widen arc!
        bi = self.f.active_board_idx
        if bi is None:
            return Resolution(True, {"action": "proceed", "extra_clearance_m": 0.0}, "evidence:no_board")
        disp = float(np.linalg.norm(self.f.board_live[bi] - self.f.board_rest[bi]))
        if disp < 0.015:
            return Resolution(True, {"action": "proceed", "extra_clearance_m": 0.0}, "evidence:board_returned")
        # If displaced strongly and stayed long, let VLM verify (return None) if budget allows
        return None

    def best_guess(self, window):
        bi = self.f.active_board_idx
        disp = float(np.linalg.norm(self.f.board_live[bi] - self.f.board_rest[bi])) if bi is not None else 0.0
        extra = float(np.clip(disp + 0.025, 0.03, 0.075))
        return Resolution(True, {"action": "widen_arc", "extra_clearance_m": extra}, "best_guess:widen_arc")


# ---------------------------------------------------------------------------
# Elliptical arc & yaw planner
# ---------------------------------------------------------------------------
def build_hop_arc(t_from: np.ndarray, t_to: np.ndarray, b_center: np.ndarray,
                  direction: str, z_draw: float, lat_amp: float,
                  need_yaw: bool, n_pts: int = 60) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build smooth elliptical arc (points Nx3, yaws N, outward normal 2) from t_from to t_to."""
    line_vec = t_to - t_from
    L = float(np.linalg.norm(line_vec)) + 1e-9
    e_f = line_vec / L
    e_L = np.array([-e_f[1], e_f[0]])
    side = 1.0 if direction == "clockwise" else -1.0
    n_out = side * e_L
    mid = 0.5 * (t_from + t_to)
    half_L = 0.5 * L

    phis = np.linspace(0.0, math.pi, n_pts)
    pts = np.zeros((n_pts, 3), dtype=float)
    yaws = np.zeros(n_pts, dtype=float)

    radial_mid = math.atan2(float(n_out[1]), float(n_out[0]))
    yaw_offset = 0.0 if abs(wrap_angle(radial_mid)) <= 0.5 * math.pi else math.pi

    for k, phi in enumerate(phis):
        xy = mid - math.cos(phi) * half_L * e_f + math.sin(phi) * lat_amp * n_out
        pts[k] = [xy[0], xy[1], z_draw]
        if need_yaw:
            # Outward normal to the ellipse tangent: keeps wide panda_hand (+-Y) strictly tangent to curve
            # and parallel to adjacent boards while entering/exiting targets (matches expert to ~1.5 deg!)
            nrm = -math.cos(phi) * lat_amp * e_f + math.sin(phi) * half_L * n_out
            ang = math.atan2(float(nrm[1]), float(nrm[0]))
            yaws[k] = wrap_angle(ang + yaw_offset)
        else:
            yaws[k] = 0.0

    if need_yaw:
        # Unwrap continuously so yaw never jumps by +-2pi mid-arc
        yaws = np.unwrap(yaws)
        # Shift by multiples of 2pi so midpoint yaw lies in [-pi/2, +pi/2]
        y_mid = yaws[n_pts // 2]
        shift = round(y_mid / (2.0 * math.pi)) * 2.0 * math.pi
        yaws = yaws - shift
    return pts, yaws, n_out


def choose_unwind_delta_yaw(cur_yaw: float, target_yaw: float, cur_j7: float) -> float:
    """Choose delta_yaw matching target_yaw (mod 2pi) that keeps joint7 centered & away from limits."""
    base = wrap_angle(target_yaw - cur_yaw)
    cands = [base, base + 2.0 * math.pi, base - 2.0 * math.pi]
    # Note: on Panda with vertical downward hand, dj7 ~= -dyaw!
    valid = []
    for d in cands:
        if abs(d) > 1.15 * math.pi:
            continue
        pred_j7 = cur_j7 - d
        if J7_MIN <= pred_j7 <= J7_MAX:
            valid.append((abs(pred_j7 - J7_NEUTRAL), abs(d), d))
    if valid:
        valid.sort()
        return float(valid[0][2])
    # Fallback: minimize distance to J7_NEUTRAL
    best = min(cands, key=lambda d: abs((cur_j7 - d) - J7_NEUTRAL))
    return float(best)


# ---------------------------------------------------------------------------
# RouteStick Task Field
# ---------------------------------------------------------------------------
class RouteStickField:
    """Stage-based potential-field controller for RouteStick (original & Plus)."""

    def __init__(self, ctx, layout: RouteLayout, stick: StickGeometry, route: ParsedRoute,
                 vlm_ans: dict | None = None, evidence_reasons: list[str] | None = None):
        self.ctx = ctx
        self.log = ctx.log
        self.layout = layout
        self.stick = stick
        self.route = route
        self.vlm_ans = vlm_ans
        self.evidence_reasons = evidence_reasons or []
        self.K_f = (
            np.asarray(ctx.reset["intrinsics"], dtype=float)
            if ctx.reset.get("intrinsics") is not None
            else perception.K_DEFAULT.copy()
        )

        # Live board tracking state (calibrate rest top-face baseline with exact same tracker to eliminate perspective bias)
        self.board_rest = layout.boards.copy()
        self.board_rest_npx = [40] * 4
        class _InitObs:
            pass
        _io = _InitObs()
        _io.rgb = ctx.reset.get("rgb")
        _io.depth = ctx.reset.get("depth")
        _io.extrinsic = np.asarray(ctx.reset["extrinsic"], dtype=float)
        _io.q = np.asarray(ctx.reset["joints"][:7], dtype=float) if ctx.reset.get("joints") is not None else np.zeros(7)
        _io.p = np.asarray(ctx.reset["eef"][:3], dtype=float) if ctx.reset.get("eef") is not None else np.array([-0.06, 0.0, 0.4745])
        for _bi in range(4):
            _xy, _n = track_board_live(_io, layout.boards[_bi], layout.boards[_bi],
                                       float(layout.board_heights[_bi]), layout.table_z,
                                       layout.board_rgbs[_bi], 0.0, self.K_f, min_px=8)
            if _xy is not None and _n >= 10:
                self.board_rest[_bi] = _xy
                self.board_rest_npx[_bi] = int(_n)
        self.board_live = self.board_rest.copy()
        self.board_vel = np.zeros_like(layout.boards)
        self.board_seen = [0] * 4
        self.board_unseen = [0] * 4
        self.hop_yield_steps: dict[int, int] = {}
        self.active_board_idx: int | None = None
        self.board_blocked_steps = 0
        self.total_yield_steps = 0
        self.stall_count = 0
        self.stall_recoveries = 0
        self.widen_extra: dict[int, float] = {}
        self.suppress_yield_hop: dict[int, int] = {}
        self.last_step = 0
        self.trail_checked = False
        self.trail_adjusts = 0
        self.dwell_red_streak = 0
        self.red_activation_seen = False

        # Determine starting phase (home descent vs already at starting target on original RoboMME)
        tcp0 = np.asarray(ctx.reset["eef"][:3], dtype=float) if ctx.reset.get("eef") is not None else np.array([-0.06, 0.0, 0.4745])
        t0_xy = layout.targets[route.start_idx]
        already_at_start = (float(tcp0[2]) <= 0.14) and (float(np.linalg.norm(tcp0[:2] - t0_xy)) < 0.045)
        self.already_at_start = already_at_start

        # State machine: phase in ("to_start", "start_dwell", "lift_turn", "arc", "dwell", "done")
        self.hop_idx = 0
        self.phase = "arc" if (already_at_start and len(route.hops) > 0) else ("to_start" if not already_at_start else "done")
        self.phase_step = 0
        self.arc_cursor = 0
        self.arc_pts: np.ndarray | None = None
        self.arc_yaws: np.ndarray | None = None
        self.arc_nout: np.ndarray | None = None
        self.turn_plan_pts: np.ndarray | None = None
        self.turn_plan_yaws: np.ndarray | None = None
        self.turn_cursor = 0
        self.desc_plan_pts: np.ndarray | None = None
        self.desc_plan_yaws: np.ndarray | None = None
        self.desc_cursor = 0
        self.last_cmd_p: np.ndarray | None = None
        self.bad_track_steps = 0
        self._changed = True
        self._stage = self._make_stage()

        # Premise monitor (handles prolonged board blockage via evidence -> high-effort VLM -> widen_arc)
        self.monitor = PremiseMonitor(
            [BoardClearancePremise(self)],
            step_limit=ctx.step_limit,
            reserve=int(ctx.opts.get("reserve_steps", 160)),
            rebuild=self._rebuild,
            on_resolved=self._resolved,
            quiet=3,
            quiet_max=25,
            log=ctx.log,
            trace=ctx.trace,
        )

    def _base_lat_amp(self, hop_idx: int) -> float:
        h = self.route.hops[hop_idx]
        bi = min(h.src, h.dst)
        hl = float(self.layout.board_half_len[bi])
        # Hand clearance: ~0.068m from stick axis when wide face is tangent to arc
        base = max(0.098, hl + (0.070 if self.stick.need_yaw_avoid else 0.065))
        extra = float(self.widen_extra.get(hop_idx, 0.0))
        return float(np.clip(base + extra, 0.095, 0.175))

    def _prepare_hop_arc(self, hop_idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        h = self.route.hops[hop_idx]
        bi = min(h.src, h.dst)
        t_from = self.layout.targets[h.src]
        t_to = self.layout.targets[h.dst]
        lat = self._base_lat_amp(hop_idx)
        kin = getattr(getattr(self.ctx, "episode", None), "kin", None)
        seed_q = getattr(getattr(getattr(self.ctx, "episode", None), "obs", None), "q", None)
        # Shrink lat_amp if the arc apex exceeds Panda's reachable workspace or fails IK
        for _ in range(8):
            arc_len = math.pi * 0.5 * (0.5 * self.layout.spacing + lat)
            n_pts = int(np.clip(round(arc_len / 0.0052), 44, 88))
            pts, yaws, n_out = build_hop_arc(t_from, t_to, self.layout.boards[bi], h.direction, self.stick.z_draw,
                                             lat, self.stick.need_yaw_avoid, n_pts=n_pts)
            apex = pts[n_pts // 2]
            reach_r = float(np.linalg.norm(apex - np.array([-0.615, 0.0, 0.333])))
            ok = (reach_r <= 0.78) and (float(apex[0]) >= -0.34)
            if ok and kin is not None and seed_q is not None:
                sol = kin.ik(apex, quat_from_yaw(float(yaws[n_pts // 2])), seed_q)
                ok = sol is not None
            if ok or lat <= 0.085:
                return pts, yaws, n_out
            lat = max(0.085, lat - 0.015)
        return pts, yaws, n_out

    def _fresh_bumps(self, allowed_targets: set[int]) -> list[Bump]:
        """Create fresh per-stage Bump objects (never shared across stages!)."""
        bumps = []
        for bi in range(4):
            xy = self.board_live[bi]
            h = float(self.layout.board_heights[bi])
            r_xy = max(float(self.layout.board_half_len[bi]), float(self.layout.board_half_wid[bi])) + 0.025
            bumps.append(Bump(f"board_{bi}", np.array([xy[0], xy[1], self.layout.table_z + 0.5 * h]),
                              np.array([r_xy, r_xy, 0.5 * h + 0.02]), weight=2.0))
        for ti in range(5):
            if ti in allowed_targets:
                continue
            xy = self.layout.targets[ti]
            bumps.append(Bump(f"wrong_target_{ti}", np.array([xy[0], xy[1], self.layout.table_z + 0.03]),
                              np.array([0.042, 0.042, 0.09]), weight=3.0))
        return bumps

    def _make_stage(self) -> Stage:
        if self.phase in ("to_start", "start_dwell"):
            ti = self.route.start_idx
            g = np.array([self.layout.targets[ti, 0], self.layout.targets[ti, 1], self.stick.z_draw])
            return Stage(f"{self.phase}_T{ti}", g, [0.015, 0.015, 0.02], Workspace(g, 0.0, 0.0),
                         self._fresh_bumps({ti}), prompt="move to the starting target", gripper=-1.0,
                         transit_z=max(0.24, float(self.layout.board_heights.max()) + 0.11), floor_z=0.012)
        if self.hop_idx < len(self.route.hops):
            h = self.route.hops[self.hop_idx]
            ti = h.src if self.phase == "lift_turn" else h.dst
            g = np.array([self.layout.targets[ti, 0], self.layout.targets[ti, 1], self.stick.z_draw])
            side_word = "left" if (h.dst > h.src) else "right"
            prompt = f"move to the nearest {side_word} target by circling around the stick {h.direction}"
            return Stage(f"hop{self.hop_idx}_{self.phase}_T{h.src}_T{h.dst}_{h.direction[:2]}",
                         g, [0.015, 0.015, 0.02], Workspace(g, 0.0, 0.0),
                         self._fresh_bumps({h.src, h.dst}), prompt=prompt, gripper=-1.0,
                         transit_z=self.stick.z_lift, floor_z=0.012)
        # Done: hold final target
        ti = self.route.hops[-1].dst if self.route.hops else self.route.start_idx
        g = np.array([self.layout.targets[ti, 0], self.layout.targets[ti, 1], self.stick.z_draw])
        return Stage(f"done_T{ti}", g, [0.015, 0.015, 0.02], Workspace(g, 0.0, 0.0),
                     self._fresh_bumps({ti}), prompt=self.ctx.instruction, gripper=-1.0)

    def _set_phase(self, new_phase: str) -> None:
        self.phase = new_phase
        self.phase_step = 0
        self.dwell_red_streak = 0
        self.board_blocked_steps = 0
        self.bad_track_steps = 0
        self._stage = self._make_stage()
        self._changed = True

    def _current_yaw(self, o) -> float:
        if hasattr(self.ctx, "episode") and getattr(self.ctx.episode, "kin", None) is not None:
            return yaw_from_quat(self.ctx.episode.kin.fk_pose(o.q)[1])
        return float(o.rpy[2]) if np.isfinite(o.rpy[2]) else 0.0

    # ---- Premise rebuild / resolution
    def _rebuild(self, window, info):
        bi = self.active_board_idx
        disp = float(np.linalg.norm(self.board_live[bi] - self.board_rest[bi])) if bi is not None else 0.0
        text = (
            f"Active hop {self.hop_idx}, circling board B{bi} ({self.route.hops[self.hop_idx].direction}).\n"
            f"Board rest={self.layout.boards[bi].round(4).tolist()}, live={self.board_live[bi].round(4).tolist()}, disp={disp:.4f}m.\n"
            f"Blocked for {self.board_blocked_steps} steps; broken={info.get('broken')}; why={info.get('why')}.\n"
        )
        ans, _ = self.ctx.rebuild(window.frames, text)
        if not ans or ans.get("confident") is False:
            return None
        return Resolution(True, ans, "model")

    def _resolved(self, name: str, r: Resolution):
        if name == "board_clearance" and isinstance(r.value, dict):
            act = r.value.get("action")
            if act == "widen_arc":
                extra = float(np.clip(r.value.get("extra_clearance_m", 0.045), 0.025, 0.075))
                self.widen_extra[self.hop_idx] = max(self.widen_extra.get(self.hop_idx, 0.0), extra)
                self.arc_pts = None  # force arc rebuild with wider clearance
                self.suppress_yield_hop[self.hop_idx] = self.last_step + 80
                self.board_blocked_steps = 0
                self._changed = True
            elif act == "proceed":
                bi = self.active_board_idx
                if bi is not None:
                    self.board_live[bi] = self.board_rest[bi].copy()
                    self.board_vel[bi] = 0.0
                self.suppress_yield_hop[self.hop_idx] = self.last_step + 120
                self.board_blocked_steps = 0

    # ---- Runtime interface
    def stage(self) -> Stage:
        return self._stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def _check_board_clearance(self, pts: np.ndarray, bi: int) -> tuple[bool, float]:
        """Check whether candidate arc points clear live board B_i's footprint + hand clearance."""
        if pts is None or len(pts) == 0:
            return True, 999.0
        if self.suppress_yield_hop.get(self.hop_idx, -1) > self.last_step:
            return True, 999.0
        b_live = self.board_live[bi]
        b_rest = self.board_rest[bi]
        disp = float(np.linalg.norm(b_live - b_rest))
        if disp < 0.020:
            return True, 999.0
        # Predict board 0.25s ahead using velocity
        b_pred = b_live + np.clip(self.board_vel[bi] * 5.0, -0.025, 0.025)
        u, v = self.layout.u_dir, self.layout.v_dir
        hl = float(self.layout.board_half_len[bi])
        hw = float(self.layout.board_half_wid[bi])
        # Required radial clearance from board box edge to stick axis
        margin = 0.048 if self.stick.need_yaw_avoid else 0.028
        min_clr = 999.0
        for b_pos in (b_live, b_pred):
            rel = pts[:, :2] - b_pos[None, :]
            du = np.abs(rel @ u) - hw
            dv = np.abs(rel @ v) - hl
            # Signed box distance (positive outside)
            out_d = np.hypot(np.maximum(du, 0.0), np.maximum(dv, 0.0)) + np.minimum(np.maximum(du, dv), 0.0)
            min_clr = min(min_clr, float(np.min(out_d)))
        return (min_clr >= margin), min_clr

    def _build_descent_plan(self, o) -> None:
        """Build safe two-segment descent from home to T_start: high transit + yaw align -> vertical descent."""
        ti = self.route.start_idx
        t_xy = self.layout.targets[ti]
        # Desired arrival yaw = start yaw of hop 0 (if any)
        if self.route.hops and self.stick.need_yaw_avoid:
            _, yaws0, _ = self._prepare_hop_arc(0)
            target_yaw = float(yaws0[0])
        else:
            target_yaw = 0.0
        cur_yaw = self._current_yaw(o)
        dyaw = choose_unwind_delta_yaw(cur_yaw, target_yaw, float(o.q[6])) if self.stick.need_yaw_avoid else 0.0
        end_yaw = cur_yaw + dyaw

        p0 = o.p.copy()
        z_hi = max(0.24, float(self.layout.board_heights.max()) + 0.11, min(float(p0[2]), 0.30))
        p_above = np.array([t_xy[0], t_xy[1], z_hi])
        p_goal = np.array([t_xy[0], t_xy[1], self.stick.z_draw])

        # Segment 1: home -> above T_start while rotating yaw smoothly high above boards
        n1 = max(22, int(math.ceil(float(np.linalg.norm(p_above - p0)) / 0.0095)), int(math.ceil(abs(dyaw) / math.radians(4.5))))
        s1 = np.linspace(0.0, 1.0, n1 + 1)[1:]
        pts1 = p0[None, :] + s1[:, None] * (p_above - p0)[None, :]
        yaws1 = cur_yaw + s1 * dyaw

        # Segment 2: vertical descent straight down onto T_start at end_yaw
        n2 = max(16, int(math.ceil(abs(z_hi - self.stick.z_draw) / 0.0075)))
        s2 = np.linspace(0.0, 1.0, n2 + 1)[1:]
        pts2 = p_above[None, :] + s2[:, None] * (p_goal - p_above)[None, :]
        yaws2 = np.full(n2, end_yaw, dtype=float)

        self.desc_plan_pts = np.vstack([pts1, pts2])
        self.desc_plan_yaws = np.concatenate([yaws1, yaws2])
        self.desc_cursor = 0

    def _build_lift_turn_plan(self, o, target_yaw: float) -> None:
        """In-place lift -> joint7-unwinding yaw turn -> lower right over current target."""
        h = self.route.hops[self.hop_idx]
        t_xy = self.layout.targets[h.src]
        cur_yaw = self._current_yaw(o)
        dyaw = choose_unwind_delta_yaw(cur_yaw, target_yaw, float(o.q[6]))
        z0 = float(o.p[2])
        z_lift = self.stick.z_lift
        z_draw = self.stick.z_draw

        # 1. Lift straight up (10 steps)
        n_up = max(8, int(math.ceil(abs(z_lift - z0) / 0.004)))
        s_up = np.linspace(0.0, 1.0, n_up + 1)[1:]
        p_up = np.column_stack([np.full(n_up, t_xy[0]), np.full(n_up, t_xy[1]), z0 + s_up * (z_lift - z0)])
        y_up = np.full(n_up, cur_yaw)

        # 2. Rotate yaw smoothly at z_lift (<= 4.0 deg/step -> ~45 steps for 180 deg)
        n_rot = max(12, int(math.ceil(abs(dyaw) / math.radians(4.6))))
        s_rot = np.linspace(0.0, 1.0, n_rot + 1)[1:]
        p_rot = np.column_stack([np.full(n_rot, t_xy[0]), np.full(n_rot, t_xy[1]), np.full(n_rot, z_lift)])
        y_rot = cur_yaw + s_rot * dyaw

        # 3. Lower straight down back to z_draw (10 steps)
        n_dn = max(8, int(math.ceil(abs(z_lift - z_draw) / 0.004)))
        s_dn = np.linspace(0.0, 1.0, n_dn + 1)[1:]
        p_dn = np.column_stack([np.full(n_dn, t_xy[0]), np.full(n_dn, t_xy[1]), z_lift + s_dn * (z_draw - z_lift)])
        y_dn = np.full(n_dn, cur_yaw + dyaw)

        self.turn_plan_pts = np.vstack([p_up, p_rot, p_dn])
        self.turn_plan_yaws = np.concatenate([y_up, y_rot, y_dn])
        self.turn_cursor = 0

    def forced_plan(self, o) -> dict | None:
        """Emit short-horizon (4-6 step) Cartesian channel-potential segments with synchronized yaw."""
        CHUNK = 4
        if self.phase == "to_start":
            if self.desc_plan_pts is None:
                self._build_descent_plan(o)
            end = min(self.desc_cursor + 6, len(self.desc_plan_pts))
            pts = self.desc_plan_pts[self.desc_cursor:end]
            yaws = self.desc_plan_yaws[self.desc_cursor:end]
            self.desc_cursor = end
            if len(pts) == 0:
                pts = np.array([[self.layout.targets[self.route.start_idx, 0],
                                 self.layout.targets[self.route.start_idx, 1], self.stick.z_draw]])
                yaws = np.array([self._current_yaw(o)])
            self.last_cmd_p = pts[-1].copy()
            return {"name": "channel_descend_start", "points": pts, "grippers": [-1.0] * len(pts),
                    "quats": [quat_from_yaw(y) for y in yaws]}

        if self.phase == "start_dwell":
            ti = self.route.start_idx
            t_xy = self.layout.targets[ti]
            cur_yaw = self._current_yaw(o)
            pts = np.tile(np.array([t_xy[0], t_xy[1], self.stick.z_draw]), (CHUNK, 1))
            quats = [quat_from_yaw(cur_yaw)] * CHUNK
            self.last_cmd_p = pts[-1].copy()
            return {"name": "channel_start_dwell", "points": pts, "grippers": [-1.0] * CHUNK, "quats": quats}

        if self.phase == "lift_turn":
            if self.turn_plan_pts is None:
                _, yaws_arc, _ = self._prepare_hop_arc(self.hop_idx)
                self._build_lift_turn_plan(o, float(yaws_arc[0]))
            end = min(self.turn_cursor + 6, len(self.turn_plan_pts))
            pts = self.turn_plan_pts[self.turn_cursor:end]
            yaws = self.turn_plan_yaws[self.turn_cursor:end]
            self.turn_cursor = end
            if len(pts) == 0:
                pts = np.array([o.p.copy()])
                yaws = np.array([self._current_yaw(o)])
            self.last_cmd_p = pts[-1].copy()
            return {"name": "channel_lift_turn", "points": pts, "grippers": [-1.0] * len(pts),
                    "quats": [quat_from_yaw(y) for y in yaws]}

        if self.phase == "arc":
            h = self.route.hops[self.hop_idx]
            bi = min(h.src, h.dst)
            self.active_board_idx = bi
            if self.arc_pts is None:
                self.arc_pts, self.arc_yaws, self.arc_nout = self._prepare_hop_arc(self.hop_idx)
                # Find closest cursor ahead along rebuilt arc
                d_all = np.linalg.norm(self.arc_pts[:, :2] - o.p[:2][None, :], axis=1)
                self.arc_cursor = min(int(np.argmin(d_all)), len(self.arc_pts) - 1)
                # Check if we need a lift-turn before starting this arc!
                if self.stick.need_yaw_avoid and self.arc_cursor <= 3:
                    cur_yaw = self._current_yaw(o)
                    if abs(wrap_angle(float(self.arc_yaws[0]) - cur_yaw)) > math.radians(26.0):
                        self.turn_plan_pts = None
                        self._set_phase("lift_turn")
                        return self.forced_plan(o)

            # Check live moving-board clearance over the next 12 steps along the arc!
            look_end = min(self.arc_cursor + 12, len(self.arc_pts))
            look_pts = self.arc_pts[self.arc_cursor:look_end]
            ok_clr, min_clr = self._check_board_clearance(look_pts, bi)

            # Budget guard: never wait if remaining step budget is tight!
            rem_steps = (self.ctx.step_limit - o.step) if self.ctx.step_limit else 9999
            est_needed = (len(self.route.hops) - self.hop_idx) * 110 + 40
            hop_y = self.hop_yield_steps.get(self.hop_idx, 0)
            can_wait = (rem_steps > est_needed + 40) and (self.board_blocked_steps < 100) and (hop_y < 105)

            if not ok_clr and can_wait:
                self.board_blocked_steps += CHUNK
                self.total_yield_steps += CHUNK
                self.hop_yield_steps[self.hop_idx] = self.hop_yield_steps.get(self.hop_idx, 0) + CHUNK
                # Check if board is getting dangerously close to OUR CURRENT POSITION -> step radially outward!
                ok_here, _ = self._check_board_clearance(o.p[None, :], bi)
                hold_p = o.p.copy()
                hold_p[2] = self.stick.z_draw
                if not ok_here and self.arc_nout is not None:
                    # Step gently outward along arc normal (stays at z_draw, avoids wrong targets)
                    cand = hold_p[:2] + 0.012 * self.arc_nout
                    if all(np.linalg.norm(cand - self.layout.targets[ti]) > 0.045
                           for ti in range(5) if ti not in (h.src, h.dst)):
                        hold_p[:2] = cand
                cur_yaw = self._current_yaw(o)
                pts = np.tile(hold_p, (CHUNK, 1))
                self.last_cmd_p = pts[-1].copy()
                return {"name": "channel_board_yield", "points": pts, "grippers": [-1.0] * CHUNK,
                        "quats": [quat_from_yaw(cur_yaw)] * CHUNK}

            if not ok_clr and not can_wait:
                # Board stayed displaced past wait budget: widen arc dynamically!
                disp = float(np.linalg.norm(self.board_live[bi] - self.board_rest[bi]))
                new_extra = float(np.clip(disp + 0.025, 0.03, 0.075))
                if new_extra > self.widen_extra.get(self.hop_idx, 0.0) + 0.005:
                    self.widen_extra[self.hop_idx] = new_extra
                    self.arc_pts, self.arc_yaws, self.arc_nout = self._prepare_hop_arc(self.hop_idx)
                    d_all = np.linalg.norm(self.arc_pts[:, :2] - o.p[:2][None, :], axis=1)
                    self.arc_cursor = min(int(np.argmin(d_all)), len(self.arc_pts) - 1)
                    self.log(f"  step {o.step}: hop {self.hop_idx} widening arc by +{new_extra:.3f}m around shifted B{bi}")
                self.suppress_yield_hop[self.hop_idx] = self.last_step + 80
                self.board_blocked_steps = 0

            if ok_clr:
                self.board_blocked_steps = max(0, self.board_blocked_steps - 2)

            # Advance along arc smoothly from current o.p to next waypoints
            end = min(self.arc_cursor + CHUNK, len(self.arc_pts))
            pts = self.arc_pts[self.arc_cursor:end].copy()
            yaws = self.arc_yaws[self.arc_cursor:end].copy()
            self.arc_cursor = end
            if len(pts) == 0:
                t_to = self.layout.targets[h.dst]
                goal_p = np.array([t_to[0], t_to[1], self.stick.z_draw])
                diff = goal_p - o.p
                dist = float(np.linalg.norm(diff))
                n_s = min(CHUNK, max(1, int(math.ceil(dist / 0.006))))
                step_vec = diff * (min(dist, 0.006 * n_s) / (dist + 1e-9))
                fracs = np.linspace(1.0 / n_s, 1.0, n_s)
                pts = o.p[None, :] + fracs[:, None] * step_vec[None, :]
                yaws = np.full(n_s, self._current_yaw(o))
            self.last_cmd_p = pts[-1].copy()
            return {"name": "channel_route_arc", "points": pts, "grippers": [-1.0] * len(pts),
                    "quats": [quat_from_yaw(y) for y in yaws]}

        if self.phase in ("dwell", "done"):
            if self.phase == "dwell":
                ti = self.route.hops[self.hop_idx].dst
            else:
                ti = self.route.hops[-1].dst if self.route.hops else self.route.start_idx
            t_xy = self.layout.targets[ti]
            cur_yaw = self._current_yaw(o)
            pts = np.tile(np.array([t_xy[0], t_xy[1], self.stick.z_draw]), (CHUNK, 1))
            self.last_cmd_p = pts[-1].copy()
            return {"name": "channel_target_dwell", "points": pts, "grippers": [-1.0] * CHUNK,
                    "quats": [quat_from_yaw(cur_yaw)] * CHUNK}

        return None

    def update(self, o) -> list[str]:
        ev = []
        self.phase_step += 1
        self.last_step = int(o.step)

        # 1. Update live board tracking for active board (and neighboring board on target arrival!)
        cur_yaw = self._current_yaw(o)
        if self.hop_idx < len(self.route.hops):
            h = self.route.hops[self.hop_idx]
            bi = min(h.src, h.dst)
            self.active_board_idx = bi
            b_xy, npx = track_board_live(o, self.board_rest[bi], self.board_live[bi],
                                         float(self.layout.board_heights[bi]), self.layout.table_z,
                                         self.layout.board_rgbs[bi], cur_yaw, self.K_f,
                                         min_px=max(14, int(0.55 * self.board_rest_npx[bi])),
                                         u_dir=self.layout.u_dir, v_dir=self.layout.v_dir)
            if b_xy is not None:
                prev = self.board_live[bi].copy()
                self.board_live[bi] = 0.55 * self.board_live[bi] + 0.45 * b_xy
                self.board_vel[bi] = 0.6 * self.board_vel[bi] + 0.4 * (self.board_live[bi] - prev)
                self.board_seen[bi] += 1
                self.board_unseen[bi] = 0
            else:
                self.board_unseen[bi] += 1
                if self.board_unseen[bi] >= 40:
                    # Occluded behind robot arm for >= 2.0s: gently relax stale estimate toward rest
                    self.board_live[bi] = 0.92 * self.board_live[bi] + 0.08 * self.board_rest[bi]
                    self.board_vel[bi] *= 0.8

        self.monitor.update(o, o.step)

        # 2. Contact-stall detection during arc (if board unexpectedly collides with hand/stick!)
        if self.phase == "arc" and self.last_cmd_p is not None and self.board_blocked_steps == 0:
            err = float(np.linalg.norm(o.p[:2] - self.last_cmd_p[:2]))
            if err > 0.020:
                self.bad_track_steps += 1
                self.stall_count += 1
            else:
                self.bad_track_steps = 0
            if self.bad_track_steps >= 8 and self.widen_extra.get(self.hop_idx, 0.0) < 0.045:
                self.bad_track_steps = 0
                self.stall_recoveries += 1
                self.widen_extra[self.hop_idx] = self.widen_extra.get(self.hop_idx, 0.0) + 0.025
                self.arc_pts = None
                self._changed = True
                ev.append(f"contact_stall_recovery hop={self.hop_idx} widen=+{self.widen_extra[self.hop_idx]:.3f}m")

        # 3. Phase transitions
        if self.phase == "to_start":
            t_xy = self.layout.targets[self.route.start_idx]
            d_xy = float(np.linalg.norm(o.p[:2] - t_xy))
            dz = abs(float(o.p[2]) - self.stick.z_draw)
            if (self.desc_plan_pts is not None and self.desc_cursor >= len(self.desc_plan_pts) and d_xy < 0.018 and dz < 0.006) or (d_xy < 0.010 and dz < 0.005):
                self._set_phase("start_dwell")
                ev.append(f"arrived T{self.route.start_idx} (z={o.p[2]:.3f})")

        elif self.phase == "start_dwell":
            # Closed-loop table-level red-target activation check: leaves promptly after activation (~5 steps
            # on instant activation, ~16 steps on longer_activation) and waits up to 42 steps for unseen extra-long activation.
            n_red, _ = detect_wrist_red_and_trail(o.wrist, getattr(o, "wrist_depth", None))
            if n_red >= 90:
                self.dwell_red_streak += 1
                self.red_activation_seen = True
            else:
                self.dwell_red_streak = 0
            done_start = (self.dwell_red_streak >= 3 and self.phase_step >= 5) or (self.phase_step >= 42)
            if done_start:
                dw_s = self.phase_step
                if len(self.route.hops) > 0:
                    self.arc_pts = None
                    self._set_phase("arc")
                    ev.append(f"start_dwell done (s={dw_s}, red={n_red}) -> hop 0 T{self.route.hops[0].src}->T{self.route.hops[0].dst} ({self.route.hops[0].direction})")
                else:
                    self._set_phase("done")
                    ev.append("no hops -> done")

        elif self.phase == "lift_turn":
            if self.turn_plan_pts is not None and self.turn_cursor >= len(self.turn_plan_pts) and abs(float(o.p[2]) - self.stick.z_draw) < 0.005:
                self.arc_pts = None
                self._set_phase("arc")
                ev.append(f"lift_turn done (yaw={math.degrees(cur_yaw):+.1f}deg, j7={o.q[6]:+.2f}) -> arc hop {self.hop_idx}")

        elif self.phase == "arc":
            h = self.route.hops[self.hop_idx]
            # Closed-loop outside-target white-trail verification on hop 0 (right after clearing 2.2cm target disk):
            # detects missing white trail (0 px vs 21..129 px when drawing) and steps z_draw down -4mm in-place.
            if (not self.already_at_start and self.hop_idx == 0 and not self.trail_checked
                    and self.trail_adjusts < 2 and 4 <= self.phase_step <= 12 and o.wrist is not None):
                t_from = self.layout.targets[h.src]
                d_from = float(np.linalg.norm(o.p[:2] - t_from))
                if 0.029 <= d_from <= 0.040:
                    n_red, n_trail = detect_wrist_red_and_trail(o.wrist, getattr(o, "wrist_depth", None))
                    if n_red >= 80 and n_trail < 6 and self.stick.z_draw > 0.010:
                        old_z = self.stick.z_draw
                        self.stick.z_draw = max(0.008, round(self.stick.z_draw - 0.004, 4))
                        self.trail_adjusts += 1
                        if self.arc_pts is not None:
                            self.arc_pts[:, 2] = self.stick.z_draw
                        self._changed = True
                        ev.append(f"closed_loop_trail_drop z_draw {old_z:.4f}->{self.stick.z_draw:.4f} (red={n_red}, trail={n_trail})")
                    elif n_trail >= 6:
                        self.trail_checked = True
            t_to = self.layout.targets[h.dst]
            d_xy = float(np.linalg.norm(o.p[:2] - t_to))
            if self.arc_pts is not None and self.arc_cursor >= len(self.arc_pts) and d_xy < 0.024:
                self._set_phase("dwell")
                ev.append(f"hop {self.hop_idx} reached T{h.dst} (d={d_xy:.3f}m)")

        elif self.phase == "dwell":
            # Closed-loop red-target activation confirmation (runs BEFORE any lift_turn too, so unseen
            # short_stick + longer_activation episodes never lift off a target before it activates!).
            has_next = (self.hop_idx + 1) < len(self.route.hops)
            n_red, _ = detect_wrist_red_and_trail(o.wrist, getattr(o, "wrist_depth", None))
            if n_red >= 90:
                self.dwell_red_streak += 1
                self.red_activation_seen = True
            else:
                self.dwell_red_streak = 0
            if not has_next:
                done_dwell = (self.dwell_red_streak >= 4 and self.phase_step >= 8) or (self.phase_step >= 42)
            elif self.already_at_start:
                done_dwell = (self.dwell_red_streak >= 2 and self.phase_step >= 4) or (self.phase_step >= 22)
            elif self.red_activation_seen:
                done_dwell = (self.dwell_red_streak >= 3 and self.phase_step >= 5) or (self.phase_step >= 42)
            else:
                # Fallback if target color was never red (e.g. grayscale/recolored)
                done_dwell = self.phase_step >= 22
            if done_dwell:
                dw_s = self.phase_step
                if has_next:
                    self.hop_idx += 1
                    self.arc_pts = None
                    h = self.route.hops[self.hop_idx]
                    self._set_phase("arc")
                    ev.append(f"dwell done (s={dw_s}, red={n_red}) -> hop {self.hop_idx} T{h.src}->T{h.dst} ({h.direction})")
                else:
                    self._set_phase("done")
                    ev.append("all hops complete -> hold final target")

        return ev

    def ledger(self) -> dict:
        return {
            "phase": self.phase,
            "hop_idx": self.hop_idx,
            "n_hops": len(self.route.hops),
            "route": [(h.src, h.dst, h.direction) for h in self.route.hops],
            "start_idx": self.route.start_idx,
            "stick": {
                "found": self.stick.found,
                "dL": self.stick.dL,
                "z_draw": self.stick.z_draw,
                "z_lift": self.stick.z_lift,
                "need_yaw_avoid": self.stick.need_yaw_avoid,
                "source": self.stick.source,
            },
            "layout": {
                "spacing": round(self.layout.spacing, 4),
                "n_obs_targets": self.layout.n_obs_targets,
                "n_obs_boards": self.layout.n_obs_boards,
                "board_heights": np.round(self.layout.board_heights, 4).tolist(),
                "fit_rms": round(self.layout.fit_rms, 4),
                "front_occluded": self.layout.front_occluded_targets,
                "extra_distractors": self.layout.extra_distractors,
            },
            "evidence_reasons": self.evidence_reasons,
            "vlm_ans": self.vlm_ans,
            "yield_steps": self.total_yield_steps,
            "stall_recoveries": self.stall_recoveries,
            "widen_extra": self.widen_extra,
            "premises": self.monitor.ledger(),
        }


# ---------------------------------------------------------------------------
# Entry point: build_plus(ctx)
# ---------------------------------------------------------------------------
def build_plus(ctx) -> RouteStickField:
    """Compile RouteStick from conditioning video + execution reset RGB-D (+ high-effort VLM verification)."""
    npz = np.load(ctx.dump / "demo.npz")
    all_rgb = npz["rgb"]
    all_depth = npz["depth"]
    all_eef = npz["eef"]
    all_joints = npz["joints"]
    n_vid = max(0, int(ctx.video_len))
    vid_rgb = all_rgb[:n_vid] if n_vid > 0 else all_rgb[:1]
    vid_depth = all_depth[:n_vid] if n_vid > 0 else all_depth[:1]
    vid_eef = all_eef[:n_vid] if n_vid > 0 else all_eef[:1]
    vid_joints = all_joints[:n_vid] if n_vid > 0 else all_joints[:1]

    K_f = (
        np.asarray(ctx.reset["intrinsics"], dtype=float)
        if ctx.reset.get("intrinsics") is not None
        else perception.K_DEFAULT.copy()
    )
    ext_f = np.asarray(ctx.reset["extrinsic"], dtype=float)
    K_w = ctx.reset.get("wrist_intrinsics")
    ext_w = ctx.reset.get("wrist_extrinsic")

    # 1. Fit conditioning-video layout (at vid frame 0 when arm is at home)
    vid_tcp0 = vid_eef[0, :3] if np.isfinite(vid_eef[0, :3]).all() else None
    vid_q0 = vid_joints[0] if np.isfinite(vid_joints[0]).all() else None
    vid_layout = fit_route_layout(vid_rgb[0], vid_depth[0], K_f, ext_f, q=vid_q0, tcp=vid_tcp0)

    # 2. Fit execution layout (front + wrist RGB-D at exec0)
    exec_tcp0 = np.asarray(ctx.reset["eef"][:3], dtype=float) if ctx.reset.get("eef") is not None else None
    exec_q0 = np.asarray(ctx.reset["joints"][:7], dtype=float) if ctx.reset.get("joints") is not None else None
    exec_layout = fit_route_layout(
        ctx.reset["rgb"], ctx.reset["depth"], K_f, ext_f,
        wrist_rgb=ctx.reset.get("wrist"), wrist_depth=ctx.reset.get("wrist_depth"),
        K_w=K_w, ext_w=ext_w, q=exec_q0, tcp=exec_tcp0, ref_layout=vid_layout,
    )

    # 3. Measure stick geometry from wrist depth at exec0
    max_bh = float(np.max(exec_layout.board_heights))
    stick = measure_stick_geometry(ctx.reset, max_bh, exec_layout.table_z)

    # 4. Parse conditioning-video route
    kin = ctx.episode.kin if (ctx.episode is not None and hasattr(ctx.episode, "kin")) else None
    route = parse_video_route(vid_eef, vid_joints, vid_rgb, vid_layout, K_f, ext_f, kin=kin)

    # 5. Evidence self-checks (tasks/evidence_check.py)
    checks = [
        ec.count_plausible(vid_layout.n_obs_targets, lo=3, hi=5, what="vid_targets"),
        ec.count_plausible(exec_layout.n_obs_targets, lo=3, hi=5, what="exec_targets"),
        ec.count_plausible(exec_layout.n_obs_boards, lo=3, hi=4, what="exec_boards"),
        ec.count_plausible(len(route.hops), lo=1, hi=25, what="route_hops"),
    ]
    ev = ec.Evidence(route, *checks)
    reasons = list(ev.reasons) + list(vid_layout.warnings) + list(exec_layout.warnings) + list(route.warnings)

    # Proactive high-effort VLM trigger for non-trivial Plus conditions (shift/rotation/short-stick/clutter/occlusion)
    shift_m = float(np.linalg.norm(exec_layout.targets.mean(0) - vid_layout.targets.mean(0)))
    ang_deg = math.degrees(math.acos(np.clip(float(np.dot(vid_layout.u_dir, exec_layout.u_dir)), -1.0, 1.0)))
    scale_ratio = exec_layout.spacing / max(vid_layout.spacing, 1e-4)
    proactive_reasons = []
    if shift_m > 0.025 or ang_deg > 4.0 or abs(scale_ratio - 1.0) > 0.04:
        proactive_reasons.append(f"layout_changed(shift={shift_m:.3f}m,yaw={ang_deg:.1f}deg,scale={scale_ratio:.2f})")
    if abs(stick.dL) > 0.012 or not stick.found:
        proactive_reasons.append(f"non_default_stick(dL={stick.dL:+.3f}m,found={stick.found})")
    if max_bh > 0.115:
        proactive_reasons.append(f"tall_boards(h={max_bh:.3f}m)")
    if len(route.hops) >= 6:
        proactive_reasons.append(f"long_route({len(route.hops)}_hops)")

    all_reasons = reasons + proactive_reasons
    vlm_ans = None
    has_broker = bool(os.environ.get("COMPASS_LLM_BROKER"))
    vlm_enabled = bool(ctx.opts.get("vlm_verify", True)) and ctx.skill is not None and has_broker

    if vlm_enabled and (len(all_reasons) > 0):
        write_vlm_evidence(
            ctx.dump, vid_rgb[0], ctx.reset["rgb"], ctx.reset.get("wrist"),
            vid_rgb, vid_eef, vid_layout, exec_layout, stick, route,
            K_f, ext_f, K_w, ext_w, all_reasons,
        )
        vlm_ans = ctx.compile(retries=1)
        if isinstance(vlm_ans, dict) and vlm_ans.get("confident") is True:
            # Apply VLM order-reversal correction if flagged with confidence!
            if vlm_ans.get("order_reversed") is True:
                ctx.log("VLM flagged order_reversed=True: flipping execution T0..T4 and B0..B3 order")
                exec_layout.targets = exec_layout.targets[::-1].copy()
                exec_layout.boards = exec_layout.boards[::-1].copy()
                exec_layout.board_heights = exec_layout.board_heights[::-1].copy()
                exec_layout.board_half_len = exec_layout.board_half_len[::-1].copy()
                exec_layout.board_half_wid = exec_layout.board_half_wid[::-1].copy()
                exec_layout.board_rgbs = exec_layout.board_rgbs[::-1].copy()
                exec_layout.u_dir = -exec_layout.u_dir
                exec_layout.v_dir = -exec_layout.v_dir
                exec_layout.origin = exec_layout.targets[0].copy()
            # If wrist depth failed to measure stick, use VLM stick_class as safe fallback!
            if not stick.found and vlm_ans.get("stick_class") == "shorter":
                ctx.log("VLM flagged stick_class=shorter with missing wrist depth: enabling conservative short-stick mode")
                stick = StickGeometry(False, 0.055, exec_layout.table_z + 0.023,
                                      exec_layout.table_z + 0.058, True, 0, 0.0, "vlm_fallback")

    ctx.log(
        f"RouteStick compiled: start=T{route.start_idx} hops={len(route.hops)} "
        f"spacing={exec_layout.spacing:.4f}m board_h={max_bh:.3f}m "
        f"stick(dL={stick.dL:+.4f} z_draw={stick.z_draw:.4f} z_lift={stick.z_lift:.4f} yaw_avoid={stick.need_yaw_avoid}) "
        f"vlm={None if vlm_ans is None else {k: vlm_ans.get(k) for k in ('layout_ok', 'order_reversed', 'stick_class', 'route_ok', 'confident')}}"
    )
    return RouteStickField(ctx, exec_layout, stick, route, vlm_ans=vlm_ans, evidence_reasons=all_reasons)
