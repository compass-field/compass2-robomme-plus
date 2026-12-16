"""COMPASS2-High fine skill for RoboMME-Plus PatternLock.

Architecture:
  1. StickKinematics: hand-local calibrated Panda FK/IK with joint-continuity anti-flip
     selection and vertical-axis yaw fallback (0.00 mm FK error at arbitrary stick tilt).
  2. GridDetector: depth-first bullseye disc detector (table-plane height threshold +
     multi-frame robot erasure on conditioning video) + RANSAC/LS regular R x C lattice
     fitter supporting arbitrary grid size, scale, translation, and rotation.
  3. PatternDecoder: multi-signal conditioning-video pattern extractor fusing
     (A) baseline-subtracted, lighting-normalized delta-red highlight sequence,
     (B) src_index-normalized 3D EEF dwell/corner trajectory (separating true vertices
         from fast straight pass-throughs over intermediate nodes), and
     (C) evidence self-checks + proactive high-effort VLM verification (effort="high").
  4. StickCalibrator: exact 3D cylinder-surface least-squares fit on wrist_depth (t=0)
     fused with passive/active front_depth above drawing height, measuring arbitrary
     stick tilt vector u_stick_h and stick length L_stick in panda_hand frame.
  5. PatternLockField: channel-potential field.Stage sequence (empty policy workspace,
     bounded descent via field.correction_path, strictly vertical stick before entering
     drawing height, constant z_tip without drawing gaps), live closed-loop delta-red
     hit confirmation with arm-occlusion check, bounded local micro-search + online
     xy_bias self-calibration, and PremiseMonitor (verticality, grid-static, progress).
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field as dc_field
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

from field import Stage, Workspace, correction_path
from tasks.evidence_check import Evidence
from tasks.premises import BROKEN, OK, UNKNOWN, Check, Premise, PremiseMonitor, Resolution
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="PatternLock",
    build_plus="tasks.pl_plus:build_plus",
    robot="tool",
    skill="pl",
    injector="tools.pl.inject:make",
    opts={
        "max_model_calls": 6,
        "reserve_steps": 80,
        "vlm_effort": "high",
        "vlm_timeout": 110,
    },
)

# Standard Panda stick mount constants (panda_stick.urdf: palm ends ~0.058m, stick base at 0.050m, nominal tcp at 0.150m)
HAND_TCP_Z = 0.150
STICK_BASE_H = np.array([0.0, 0.0, 0.050], dtype=float)
DRAW_TIP_Z = 0.068          # Expert tip height ~0.070m (trigger threshold is z < 0.10m; 0.068 gives huge margin)
SAFE_HIGH_TIP_Z = 0.135     # Safely above z=0.10m drawing zone while visible in front camera
HOME_R = np.diag([1.0, -1.0, -1.0])


# ---------------------------------------------------------------------------------------------------------
# Geometry & Rotation Helpers
# ---------------------------------------------------------------------------------------------------------
def quat_wxyz_to_R(q_wxyz: np.ndarray) -> np.ndarray:
    q = np.asarray(q_wxyz, dtype=float).reshape(4)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return HOME_R.copy()
    q = q / n
    return R.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def R_to_quat_wxyz(Rm: np.ndarray) -> np.ndarray:
    xyzw = R.from_matrix(Rm).as_quat()
    q = np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=float)
    if q[1] < 0 and abs(q[0]) < 0.5:
        q = -q
    return q / np.linalg.norm(q)


def minimal_rot_between(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    a = np.asarray(v_from, dtype=float)
    b = np.asarray(v_to, dtype=float)
    a = a / max(float(np.linalg.norm(a)), 1e-12)
    b = b / max(float(np.linalg.norm(b)), 1e-12)
    c = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if c > 1.0 - 1e-10:
        return np.eye(3)
    if c < -1.0 + 1e-10:
        axis = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = axis - np.dot(axis, a) * a
        axis /= np.linalg.norm(axis)
        return R.from_rotvec(np.pi * axis).as_matrix()
    axis = np.cross(a, b)
    s = float(np.linalg.norm(axis))
    axis /= s
    ang = float(np.arctan2(s, c))
    return R.from_rotvec(ang * axis).as_matrix()


PANDA_Q_LO = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
PANDA_Q_HI = np.array([ 2.8973,  1.7628,  2.8973, -0.0698,  2.8973,  3.7525,  2.8973])


def choose_best_draw_yaw(kin, calib, target_xys, q_seed, table_z: float = 0.0) -> tuple[float, np.ndarray]:
    """Choose constant world-Z yaw (keeping stick strictly vertical) maximizing IK reachability & joint-limit margin."""
    best = None
    pts = list(target_xys)
    # Prefer 0 deg if all targets pass with comfortable joint-limit margin (> 0.15 rad)
    for yaw_deg in (0.0, 30.0, -30.0, 60.0, -60.0, 90.0, -90.0, 120.0, -120.0, 150.0, -150.0, 180.0):
        R_draw = target_draw_R(calib.u_stick_h, math.radians(yaw_deg))
        q_draw = R_to_quat_wxyz(R_draw)
        z_min = calib.min_safe_eef_z(R_draw, table_z)
        n_ok = 0
        min_margin = 1e9
        seed = np.asarray(q_seed, dtype=float)[:7].copy()
        for xy in pts:
            goal = calib.eef_for_tip_world(np.array([xy[0], xy[1], DRAW_TIP_Z]), R_draw)
            goal[2] = max(goal[2], z_min)
            Rm = quat_wxyz_to_R(q_draw)
            p_v3 = goal - Rm @ kin.local_offset
            R_base = kin.base._rot(kin.base_q)
            g_ik = np.concatenate([R_base.T @ (p_v3 - kin.base_p), q_draw])
            status, sols = kin.pl.IK(g_ik, np.concatenate([seed, [0.04, 0.04]]))
            if status == "Success" and len(sols) > 0:
                sol = min([np.asarray(sv[:7], dtype=float) for sv in sols],
                          key=lambda sv: float(np.max(np.abs(sv - seed))))
                margin = float(np.min(np.minimum(sol - PANDA_Q_LO, PANDA_Q_HI - sol)))
                n_ok += 1
                min_margin = min(min_margin, margin)
                seed = sol
        if yaw_deg == 0.0 and n_ok == len(pts) and min_margin >= 0.15:
            return 0.0, R_draw
        sc = (n_ok, round(min_margin, 2) if n_ok else -1.0, -abs(yaw_deg))
        if best is None or sc > best[0]:
            best = (sc, yaw_deg, R_draw)
    return best[1], best[2]


def target_draw_R(u_stick_h: np.ndarray, yaw_world_rad: float = 0.0) -> np.ndarray:
    """Hand rotation R_world_from_hand that aligns stick axis u_stick_h with world -Z [0,0,-1]."""
    u = np.asarray(u_stick_h, dtype=float)
    u = u / max(float(np.linalg.norm(u)), 1e-12)
    if u[2] < 0:
        u = -u
    v_cur = HOME_R @ u
    R_corr = minimal_rot_between(v_cur, np.array([0.0, 0.0, -1.0]))
    Rz = R.from_euler("z", yaw_world_rad).as_matrix() if abs(yaw_world_rad) > 1e-9 else np.eye(3)
    return Rz @ R_corr @ HOME_R


def unproject(depth_mm: np.ndarray, K: np.ndarray, ext34: np.ndarray):
    """Unproject (H,W) depth in mm to world (H,W,3) metres using OpenCV world->cam extrinsic."""
    d = np.asarray(depth_mm, dtype=np.float64).squeeze()
    H, W = d.shape
    z = d * 0.001
    u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    xc = (u - K[0, 2]) * z / K[0, 0]
    yc = (v - K[1, 2]) * z / K[1, 1]
    Pc = np.stack([xc, yc, z], axis=-1)
    Rm = ext34[:, :3]
    t = ext34[:, 3]
    Pw = np.einsum("ij,hwj->hwi", Rm.T, Pc - t)
    valid = np.isfinite(z) & (z > 0.01) & (z < 5.0)
    return Pw, valid


def project_world(Pw: np.ndarray, K: np.ndarray, ext34: np.ndarray):
    Pc = Pw @ ext34[:, :3].T + ext34[:, 3]
    zc = np.maximum(Pc[..., 2], 1e-6)
    u = K[0, 0] * Pc[..., 0] / zc + K[0, 2]
    v = K[1, 1] * Pc[..., 1] / zc + K[1, 2]
    return u, v


# ---------------------------------------------------------------------------------------------------------
# 1. Hand-Local Stick Kinematics (fixes tilted-hand offset error in PlusKinematics)
# ---------------------------------------------------------------------------------------------------------
class StickKinematics:
    """Exact hand-local calibrated Panda FK/IK wrapper with joint continuity & yaw fallback."""

    def __init__(self, base_kin, q0: np.ndarray, measured_p0: np.ndarray):
        self.base = base_kin
        self.pl = base_kin.pl
        self.model = base_kin.model
        self.link = base_kin.link
        self.base_p = base_kin.base_p.copy()
        self.base_q = base_kin.base_q.copy()
        # Reset base world offset to 0 and calibrate in hand-local frame!
        self.base.offset = np.zeros(3)
        p_raw, q_raw = self.base.fk_pose(q0)
        R_raw = quat_wxyz_to_R(q_raw)
        self.local_offset = R_raw.T @ (np.asarray(measured_p0, dtype=float) - p_raw)
        self.offset = np.zeros(3)
        self._u_stick_h = np.array([0.0, 0.0, 1.0], dtype=float)
        self._allow_yaw_fallback = False

    def set_stick_axis(self, u_stick_h: np.ndarray, allow_yaw_fallback: bool = True):
        u = np.asarray(u_stick_h, dtype=float)
        self._u_stick_h = u / max(float(np.linalg.norm(u)), 1e-12)
        self._allow_yaw_fallback = allow_yaw_fallback

    def fk_pose(self, q7):
        p_raw, q_raw = self.base.fk_pose(q7)
        R_raw = quat_wxyz_to_R(q_raw)
        return p_raw + R_raw @ self.local_offset, q_raw

    def fk(self, q7):
        return self.fk_pose(q7)[0]

    def hand_origin_and_R(self, q7):
        p_eef, q_wxyz = self.fk_pose(q7)
        Rm = quat_wxyz_to_R(q_wxyz)
        p_hand = p_eef - Rm @ np.array([0.0, 0.0, HAND_TCP_Z])
        return p_hand, Rm

    def _solve_ik_once(self, p_eef_world, quat_base, seed_q7):
        Rm = quat_wxyz_to_R(quat_base)
        p_v3 = np.asarray(p_eef_world, dtype=float) - Rm @ self.local_offset
        R_base = self.base._rot(self.base_q)
        goal = np.concatenate([R_base.T @ (p_v3 - self.base_p), quat_base])
        seed7 = np.asarray(seed_q7, dtype=np.float64)[:7]
        seed = np.concatenate([seed7, [0.04, 0.04]])
        status, sols = self.pl.IK(goal, seed)
        if status != "Success" or len(sols) == 0:
            return None
        # Choose closest solution with penalty on large wrist/elbow jumps
        def score(s):
            dq = np.abs(np.asarray(s[:7]) - seed7)
            jump_pen = 5.0 * float(np.maximum(0.0, dq - 0.6).sum())
            return float(np.max(dq)) + 0.25 * float(np.linalg.norm(dq)) + jump_pen
        best = min(sols, key=score)
        best7 = np.asarray(best[:7], dtype=float)
        if float(np.max(np.abs(best7 - seed7))) > 1.2:
            return None
        return best7

    def ik(self, p_world, quat_base, seed_q7):
        sol = self._solve_ik_once(p_world, quat_base, seed_q7)
        if sol is not None:
            return sol
        if self._allow_yaw_fallback:
            # Try small vertical-axis yaw rotations keeping the stick strictly vertical!
            for deg in (8.0, -8.0, 16.0, -16.0, 25.0, -25.0, 35.0, -35.0):
                Rz = R.from_euler("z", np.deg2rad(deg)).as_matrix()
                R_alt = Rz @ quat_wxyz_to_R(quat_base)
                q_alt = R_to_quat_wxyz(R_alt)
                sol = self._solve_ik_once(p_world, q_alt, seed_q7)
                if sol is not None:
                    return sol
        return None


# ---------------------------------------------------------------------------------------------------------
# 2. Geometry-First Grid Detector & Regular Lattice Fitter
# ---------------------------------------------------------------------------------------------------------
@dataclass
class GridModel:
    rows: int
    cols: int
    origin: np.ndarray
    v_row: np.ndarray
    v_col: np.ndarray
    nodes_xy: dict       # (r, c) -> np.ndarray([x, y])
    node_uv: dict        # (r, c) -> (u, v) int pixel
    node_masks: dict     # (r, c) -> (vs, us) pixel indices for highlight check
    spacing: float
    spacing_row: float
    spacing_col: float
    angle_deg: float
    table_z: float
    fit_err_mm: float
    n_raw: int
    n_inliers: int
    interpolated: list = dc_field(default_factory=list)


def _extract_disc_blobs(depth_mm: np.ndarray, K: np.ndarray, ext34: np.ndarray):
    """Detect bullseye disc candidates purely from height above fitted table plane."""
    Pw, valid = unproject(depth_mm, K, ext34)
    in_roi = (
        valid
        & (Pw[..., 0] > -0.48)
        & (Pw[..., 0] < 0.34)
        & (Pw[..., 1] > -0.48)
        & (Pw[..., 1] < 0.48)
    )
    z_roi = Pw[..., 2][in_roi]
    if z_roi.size < 200:
        return 0.0, [], Pw
    low = z_roi[(z_roi > -0.04) & (z_roi < 0.02)]
    table_z = float(np.median(low)) if low.size >= 50 else float(np.percentile(z_roi, 15))
    h = Pw[..., 2] - table_z
    def _collect(h_lo: float, h_hi: float, min_px: int, max_px: int,
                 min_span: float, max_span: float, max_aspect: float):
        disc_mask = in_roi & (h > h_lo) & (h < h_hi)
        lbl, n = ndimage.label(disc_mask)
        out = []
        for i in range(1, n + 1):
            vs, us = np.where(lbl == i)
            if len(vs) < min_px or len(vs) > max_px:
                continue
            pts = Pw[vs, us]
            span_x = float(pts[:, 0].max() - pts[:, 0].min())
            span_y = float(pts[:, 1].max() - pts[:, 1].min())
            if max(span_x, span_y) > max_span or min(span_x, span_y) < min_span:
                continue
            if max(span_x, span_y) / max(min(span_x, span_y), 1e-4) > max_aspect:
                continue
            z_cut = float(np.percentile(pts[:, 2], 40))
            top = pts[pts[:, 2] >= z_cut]
            cx, cy = float(np.median(top[:, 0])), float(np.median(top[:, 1]))
            top_z = float(np.percentile(pts[:, 2], 90))
            out.append({"xy": np.array([cx, cy]), "top_z": top_z, "vs": vs, "us": us, "n": len(vs)})
        return out

    blobs = _collect(0.0040, 0.036, 8, 650, 0.010, 0.085, 2.4)
    if len(blobs) < 9:
        blobs = _collect(0.0028, 0.045, 6, 900, 0.008, 0.095, 2.5)
    return table_z, blobs, Pw


def fit_grid_from_depths(depth_list: list, K: np.ndarray, ext34: np.ndarray,
                         expected_shape: tuple[int, int] | None = None,
                         ref_grid: Optional[GridModel] = None,
                         anchor_xy: Optional[np.ndarray] = None) -> Optional[GridModel]:
    """Fit regular R x C lattice from one or more front depth frames (max/90p depth erases moving arm)."""
    if not depth_list:
        return None
    if len(depth_list) == 1:
        dep_clean = np.asarray(depth_list[0], dtype=np.float64).squeeze()
    else:
        stack = np.stack([np.asarray(d, dtype=np.float64).squeeze() for d in depth_list], axis=0)
        # Robot arm is closer to camera (smaller depth) than table/discs -> 90th percentile depth recovers background!
        valid = stack > 10.0
        stack_masked = np.where(valid, stack, np.nan)
        dep_clean = np.nanpercentile(stack_masked, 90, axis=0)
        dep_clean = np.where(np.isfinite(dep_clean), dep_clean, 0.0)

    table_z, blobs, _ = _extract_disc_blobs(dep_clean, K, ext34)
    if len(blobs) < 4:
        return None

    pts = np.array([b["xy"] for b in blobs], dtype=float)
    N = len(pts)
    D = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    np.fill_diagonal(D, 1e9)
    nn_dists = D.min(axis=1)
    # Filter obvious outlier blobs far from any neighbor
    nn_med = float(np.median(nn_dists))
    if nn_med < 0.03 or nn_med > 0.25:
        return None
    keep = nn_dists < 1.65 * nn_med
    if keep.sum() < 4:
        keep = np.ones(N, dtype=bool)
    pts_k = pts[keep]
    blobs_k = [b for b, k in zip(blobs, keep) if k]
    Nk = len(pts_k)

    Dk = np.linalg.norm(pts_k[:, None, :] - pts_k[None, :, :], axis=-1)
    np.fill_diagonal(Dk, 1e9)
    nn = float(np.median(Dk.min(axis=1)))

    # Collect nearest-neighbor edge vectors within [0.80, 1.22] * nn
    vecs = []
    for i in range(Nk):
        for j in range(Nk):
            if 0.80 * nn <= Dk[i, j] <= 1.22 * nn:
                vecs.append(pts_k[j] - pts_k[i])
    if len(vecs) < 4:
        return None
    vecs = np.array(vecs)
    angs = np.arctan2(vecs[:, 1], vecs[:, 0])
    # Circular median mod pi/2 (multiply by 4 to map pi/2 -> 2*pi!)
    z4 = np.exp(4j * angs)
    theta = float(np.angle(np.mean(z4)) / 4.0)
    # Normalize theta into (-pi/4, pi/4] so e_row aligns with +X_world and e_col with +Y_world
    theta = float(((theta + np.pi / 4.0) % (np.pi / 2.0)) - np.pi / 4.0)
    e_row = np.array([np.cos(theta), np.sin(theta)])
    e_col = np.array([-np.sin(theta), np.cos(theta)])

    # RANSAC anchor selection for lattice origin (handles occluded/extra points cleanly)
    best_inliers = []
    best_rc = None
    best_coef = None
    for i in range(Nk):
        p0 = pts_k[i]
        pr = ((pts_k - p0) @ e_row) / nn
        pc = ((pts_k - p0) @ e_col) / nn
        ri = np.round(pr).astype(int)
        ci = np.round(pc).astype(int)
        err = np.hypot(pr - ri, pc - ci) * nn
        inl = np.where(err < min(0.018, 0.22 * nn))[0]
        if len(inl) > len(best_inliers):
            best_inliers = inl
            best_rc = (ri, ci)

    if len(best_inliers) < 4:
        return None
    ri_all, ci_all = best_rc
    ri_in = ri_all[best_inliers]
    ci_in = ci_all[best_inliers]
    # Deduplicate any colliding (r, c) keeping closest to lattice
    pts_in = pts_k[best_inliers]
    r_min, c_min = int(ri_in.min()), int(ci_in.min())
    rr = ri_in - r_min + 1
    cc = ci_in - c_min + 1

    # Least-squares affine lattice fit: p = origin + (r-1)*v_row + (c-1)*v_col
    A = np.column_stack([np.ones(len(best_inliers)), rr - 1, cc - 1])
    coef, _, _, _ = np.linalg.lstsq(A, pts_in, rcond=None)
    origin, v_row, v_col = coef[0], coef[1], coef[2]
    pred = A @ coef
    fit_errs = np.linalg.norm(pts_in - pred, axis=1)

    # Re-prune inliers with tight 10mm threshold and refit
    tight = fit_errs < 0.012
    if tight.sum() >= 4:
        rr, cc, pts_in = rr[tight], cc[tight], pts_in[tight]
        best_inliers = best_inliers[tight]
        A = np.column_stack([np.ones(len(rr)), rr - 1, cc - 1])
        coef, _, _, _ = np.linalg.lstsq(A, pts_in, rcond=None)
        origin, v_row, v_col = coef[0], coef[1], coef[2]
        fit_errs = np.linalg.norm(pts_in - A @ coef, axis=1)

    # Prune spurious outlier blobs separated by an empty row/col gap (e.g. noise blob near robot base)
    def _largest_contig_range(vals):
        uniq = sorted(set(int(x) for x in vals))
        best_run, cur_run = [], []
        for u in uniq:
            if not cur_run or u == cur_run[-1] + 1:
                cur_run.append(u)
            else:
                if sum(1 for v in vals if v in cur_run) > sum(1 for v in vals if v in best_run):
                    best_run = cur_run
                cur_run = [u]
        if sum(1 for v in vals if v in cur_run) > sum(1 for v in vals if v in best_run):
            best_run = cur_run
        return set(best_run)

    keep_r = _largest_contig_range(rr)
    keep_c = _largest_contig_range(cc)
    m_core = np.array([(int(r) in keep_r and int(c) in keep_c) for r, c in zip(rr, cc)], dtype=bool)
    if m_core.sum() >= 4 and not m_core.all():
        rr, cc, pts_in, best_inliers = rr[m_core], cc[m_core], pts_in[m_core], best_inliers[m_core]
        rr = rr - int(rr.min()) + 1
        cc = cc - int(cc.min()) + 1
        A = np.column_stack([np.ones(len(rr)), rr - 1, cc - 1])
        coef, _, _, _ = np.linalg.lstsq(A, pts_in, rcond=None)
        origin, v_row, v_col = coef[0], coef[1], coef[2]
        fit_errs = np.linalg.norm(pts_in - A @ coef, axis=1)

    rows = int(rr.max())
    cols = int(cc.max())
    if expected_shape is not None:
        er, ec = expected_shape
        if (rows < er or cols < ec) and rows <= er and cols <= ec:
            # One or more border rows/cols were occluded (e.g., low robot arm standing on border row).
            # Choose integer shift (dr, dc) that best aligns with ref_grid center and/or low-start anchor_xy!
            best_shift = (0, 0)
            best_cost = 1e9
            for dr in range(er - rows + 1):
                for dc in range(ec - cols + 1):
                    cand_orig = origin - dr * v_row - dc * v_col
                    cost = 0.0
                    if ref_grid is not None:
                        cand_ctr = cand_orig + 0.5 * (er - 1) * v_row + 0.5 * (ec - 1) * v_col
                        ref_ctr = ref_grid.origin + 0.5 * (ref_grid.rows - 1) * ref_grid.v_row + 0.5 * (ref_grid.cols - 1) * ref_grid.v_col
                        cost += float(np.linalg.norm(cand_ctr - ref_ctr))
                    if anchor_xy is not None:
                        # Anchor (low-start stick) must lie right on one of the lattice nodes!
                        dmin = min(
                            float(np.linalg.norm(cand_orig + (r_i - 1) * v_row + (c_i - 1) * v_col - anchor_xy))
                            for r_i in range(1, er + 1) for c_i in range(1, ec + 1)
                        )
                        cost += 4.0 * dmin
                    if cost < best_cost:
                        best_cost = cost
                        best_shift = (dr, dc)
            dr, dc = best_shift
            if dr != 0 or dc != 0:
                rr = rr + dr
                cc = cc + dc
                origin = origin - dr * v_row - dc * v_col
            rows, cols = er, ec

    # Build full R x C node map (use detected centroid when present, lattice prediction when occluded)
    obs_map = {}
    mask_map = {}
    for idx_in, r_val, c_val in zip(best_inliers, rr, cc):
        key = (int(r_val), int(c_val))
        obs_map[key] = blobs_k[idx_in]["xy"]
        mask_map[key] = (blobs_k[idx_in]["vs"], blobs_k[idx_in]["us"])

    nodes_xy = {}
    node_uv = {}
    node_masks = {}
    interpolated = []
    H, W = dep_clean.shape
    for r_i in range(1, rows + 1):
        for c_i in range(1, cols + 1):
            key = (r_i, c_i)
            p_pred = origin + (r_i - 1) * v_row + (c_i - 1) * v_col
            if key in obs_map:
                # Blend 70% lattice + 30% raw centroid to reduce 256x256 quantization noise
                xy = 0.7 * p_pred + 0.3 * obs_map[key]
                nodes_xy[key] = xy
                node_masks[key] = mask_map[key]
            else:
                nodes_xy[key] = p_pred
                interpolated.append(key)
            u, v = project_world(np.array([[nodes_xy[key][0], nodes_xy[key][1], table_z + 0.015]]), K, ext34)
            ui, vi = int(round(float(u[0]))), int(round(float(v[0])))
            node_uv[key] = (ui, vi)
            if key not in node_masks:
                # Synthetic circular pixel mask around projected (ui, vi)
                yy, xx = np.ogrid[max(0, vi - 4):min(H, vi + 5), max(0, ui - 4):min(W, ui + 5)]
                vv, uu = np.where((yy - vi) ** 2 + (xx - ui) ** 2 <= 18)
                node_masks[key] = (vv + max(0, vi - 4), uu + max(0, ui - 4))

    s_row = float(np.linalg.norm(v_row))
    s_col = float(np.linalg.norm(v_col))
    return GridModel(
        rows=rows,
        cols=cols,
        origin=origin,
        v_row=v_row,
        v_col=v_col,
        nodes_xy=nodes_xy,
        node_uv=node_uv,
        node_masks=node_masks,
        spacing=0.5 * (s_row + s_col),
        spacing_row=s_row,
        spacing_col=s_col,
        angle_deg=float(np.rad2deg(np.arctan2(v_row[1], v_row[0]))),
        table_z=table_z,
        fit_err_mm=float(fit_errs.max() * 1000.0) if len(fit_errs) else 0.0,
        n_raw=N,
        n_inliers=len(best_inliers),
        interpolated=interpolated,
    )


def grid_evidence_check(g: Optional[GridModel], name: str = "grid") -> tuple[bool, list[str]]:
    reasons = []
    if g is None:
        return False, [f"{name}: failed to detect grid"]
    if g.rows < 2 or g.cols < 2 or g.rows > 8 or g.cols > 8:
        reasons.append(f"{name}: implausible grid shape {g.rows}x{g.cols}")
    if g.n_inliers < max(4, int(0.65 * g.rows * g.cols)):
        reasons.append(f"{name}: low inliers {g.n_inliers}/{g.rows*g.cols}")
    if g.fit_err_mm > 10.0:
        reasons.append(f"{name}: high fit error {g.fit_err_mm:.1f}mm")
    if abs(g.spacing_row - g.spacing_col) / max(g.spacing, 1e-4) > 0.14:
        reasons.append(f"{name}: anisotropic spacing ({g.spacing_row:.3f}, {g.spacing_col:.3f})")
    return len(reasons) == 0, reasons


# ---------------------------------------------------------------------------------------------------------
# 3. Multi-Signal Conditioning-Video Pattern Decoder + Proactive High-Effort VLM Verification
# ---------------------------------------------------------------------------------------------------------
def _extract_red_sequence(rgb_seq: np.ndarray, grid: GridModel) -> tuple[list[tuple[int, tuple[int, int], float]], dict]:
    """Extract red-highlight onset events from conditioning video RGB frames."""
    T = len(rgb_seq)
    if T == 0:
        return [], {}
    # Compute per-node redness time series: median of top-25% reddest pixels in node mask
    keys = sorted(grid.node_masks.keys())
    series = {k: np.zeros(T, dtype=np.float32) for k in keys}
    for t in range(T):
        fr = rgb_seq[t].astype(np.float32)
        red = fr[..., 0] - np.maximum(fr[..., 1], fr[..., 2])
        for k in keys:
            vs, us = grid.node_masks[k]
            if len(vs) == 0:
                continue
            vals = red[vs, us]
            # Use 80th percentile of disc pixels -> robust to partial stick occlusion!
            series[k][t] = float(np.percentile(vals, 80))

    # Baseline for each node = 20th percentile over the video (immune to warm wood, steel, tint, or frame-0 highlight!)
    events = []
    active = set()
    peak_deltas = {}
    for k in keys:
        base = float(np.percentile(series[k], 20))
        d = series[k] - base
        peak_deltas[k] = float(d.max())

    # Adaptive threshold: works on normal brightness AND dimmed/tinted scenes!
    max_all = max(peak_deltas.values()) if peak_deltas else 0.0
    thr_on = max(35.0, min(70.0, 0.45 * max_all)) if max_all >= 40.0 else 55.0
    thr_off = 0.45 * thr_on

    for t in range(T):
        # Collect all nodes crossing thr_on on frame t; order by delta strength if simultaneous
        new_t = []
        for k in keys:
            base = float(np.percentile(series[k], 20))
            delta = float(series[k][t] - base)
            if delta >= thr_on and series[k][t] >= 45.0:
                if k not in active:
                    new_t.append((delta, k))
                    active.add(k)
            elif delta <= thr_off and k in active:
                active.discard(k)
        new_t.sort(reverse=True)
        for delta, k in new_t:
            events.append((t, k, delta))
    return events, {"max_delta_red": round(max_all, 1), "thr_on": round(thr_on, 1)}


def _extract_kinematic_sequence(eef_seq: np.ndarray, src_index: np.ndarray, grid: GridModel):
    """Extract visited pattern vertices from 3D EEF trajectory, filtering out fast pass-throughs."""
    T = len(eef_seq)
    if T < 2 or not np.isfinite(eef_seq[:, :3]).any():
        return [], [], []
    p = eef_seq[:, :3]
    src = np.asarray(src_index, dtype=float)
    if len(src) != T:
        src = np.arange(T, dtype=float)
    dt = np.maximum(1.0, np.diff(src))
    # Per-native-tick horizontal speed (m/tick)
    v_step = np.zeros(T, dtype=float)
    v_step[1:] = np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1) / dt
    v_step[0] = v_step[1]

    rad = min(0.024, 0.30 * grid.spacing)
    keys = list(grid.nodes_xy.keys())
    pts_g = np.array([grid.nodes_xy[k] for k in keys])

    # Find contiguous low-z runs near any node
    runs = []
    cur = None
    for t in range(T):
        if not np.isfinite(p[t]).all() or p[t, 2] > 0.105:
            cur = None
            continue
        dists = np.linalg.norm(pts_g - p[t, :2], axis=1)
        j = int(np.argmin(dists))
        d = float(dists[j])
        if d <= rad:
            rc = keys[j]
            if cur is None or cur["rc"] != rc:
                cur = {"rc": rc, "t0": t, "t1": t, "min_d": d, "t_closest": t}
                runs.append(cur)
            else:
                cur["t1"] = t
                if d < cur["min_d"]:
                    cur["min_d"] = d
                    cur["t_closest"] = t
        else:
            cur = None

    if not runs:
        return [], [], []

    # Merge tiny 1-frame flickers on same node
    merged = [runs[0]]
    for r in runs[1:]:
        if r["rc"] == merged[-1]["rc"] and (src[r["t0"]] - src[merged[-1]["t1"]]) <= 6:
            merged[-1]["t1"] = r["t1"]
            if r["min_d"] < merged[-1]["min_d"]:
                merged[-1]["min_d"] = r["min_d"]
                merged[-1]["t_closest"] = r["t_closest"]
        else:
            merged.append(r)

    # Classify each run as TRUE VERTEX vs FAST PASS-THROUGH
    vertices = []
    passthroughs = []
    borderline = []
    for idx_r, r in enumerate(merged):
        t0, t1 = r["t0"], r["t1"]
        dwell_ticks = float(src[t1] - src[t0] + 1.0)
        # Minimum speed around [t0..t1]
        v_win = v_step[max(0, t0):min(T, t1 + 1)]
        min_v = float(np.min(v_win)) if len(v_win) else 0.0
        med_v = float(np.median(v_win)) if len(v_win) else 0.0
        # Incoming/outgoing direction change (corner angle)
        turn_deg = 0.0
        t_in = max(0, t0 - 6)
        t_out = min(T - 1, t1 + 6)
        vin = p[r["t_closest"], :2] - p[t_in, :2]
        vout = p[t_out, :2] - p[r["t_closest"], :2]
        if np.linalg.norm(vin) > 0.015 and np.linalg.norm(vout) > 0.015:
            cos_a = float(np.clip(np.dot(vin, vout) / (np.linalg.norm(vin) * np.linalg.norm(vout)), -1.0, 1.0))
            turn_deg = float(np.rad2deg(np.arccos(cos_a)))

        is_endpoint = (idx_r == 0) or (idx_r == len(merged) - 1)
        # True vertices stop (min_v < 1.5 mm/tick) or turn sharply (> 22 deg) or are endpoints
        is_vertex = is_endpoint or (min_v < 0.0018) or (med_v < 0.0022 and dwell_ticks >= 12.0) or (turn_deg > 22.0)
        is_border = (not is_endpoint) and ((0.0012 <= min_v <= 0.0030) or (min_v < 0.0035 and 12.0 <= turn_deg <= 26.0))
        info = {
            "rc": r["rc"], "t": int(r["t_closest"]), "t0": int(t0), "t1": int(t1),
            "dwell_ticks": round(dwell_ticks, 1), "min_v_mm": round(min_v * 1000.0, 2),
            "med_v_mm": round(med_v * 1000.0, 2), "turn_deg": round(turn_deg, 1),
            "min_d_mm": round(r["min_d"] * 1000.0, 1),
        }
        if is_border:
            borderline.append(info)
        if is_vertex:
            vertices.append(info)
        else:
            passthroughs.append(info)
    return vertices, passthroughs, borderline


def _render_vlm_evidence(dump_dir: Path, rgb_seq: np.ndarray, grid: GridModel,
                         red_events: list, kin_verts: list, kin_pass: list,
                         extra_note: str = ""):
    """Write pl_grid_labeled.png, pl_events_sheet.png, and pl_evidence.txt for high-effort VLM check."""
    # 1. Labeled grid image (upscaled 3x for crystal-clear reading)
    scale = 3
    im = Image.fromarray(rgb_seq[0]).resize((rgb_seq.shape[2] * scale, rgb_seq.shape[1] * scale))
    draw = ImageDraw.Draw(im)
    for (r, c), (u, v) in sorted(grid.node_uv.items()):
        ux, vy = u * scale, v * scale
        draw.ellipse([ux - 10, vy - 10, ux + 10, vy + 10], outline=(0, 255, 255), width=2)
        tag = f"({r},{c})"
        draw.rectangle([ux - 16, vy - 24, ux + 18, vy - 11], fill=(0, 0, 0))
        draw.text((ux - 15, vy - 23), tag, fill=(255, 255, 0))
    im.save(dump_dir / "pl_grid_labeled.png")

    # 2. Chronological event frames sheet (covering every candidate vertex & pass-through!)
    cand_ts = []
    for t, rc, _ in red_events:
        cand_ts.append((t, f"red? {rc}"))
    for v in kin_verts:
        cand_ts.append((v["t"], f"stop? {v['rc']} v={v['min_v_mm']}"))
    for p in kin_pass:
        cand_ts.append((p["t"], f"pass? {p['rc']} v={p['min_v_mm']}"))
    cand_ts.append((len(rgb_seq) - 1, "END"))
    # Deduplicate frames within 4 indices of each other
    cand_ts.sort(key=lambda x: x[0])
    chosen = []
    for t, lab in cand_ts:
        if not chosen or t - chosen[-1][0] >= 5:
            chosen.append((t, lab))
    # Ensure dense chronological coverage (at least 12 frames across the video) even if heuristics found 0 events!
    if len(chosen) < 12 and len(rgb_seq) > 1:
        fill_n = min(16, len(rgb_seq))
        base_ts = np.unique(np.linspace(0, len(rgb_seq) - 1, fill_n).round().astype(int))
        have = {t for t, _ in chosen}
        for bt in base_ts:
            if all(abs(int(bt) - ht) >= 3 for ht in have):
                chosen.append((int(bt), "vid"))
                have.add(int(bt))
        chosen.sort(key=lambda x: x[0])
    max_tiles = 25 if len(chosen) > 16 else 16
    if len(chosen) > max_tiles:
        idx = np.linspace(0, len(chosen) - 1, max_tiles).round().astype(int)
        chosen = [chosen[i] for i in sorted(set(idx))]

    cols = 5 if len(chosen) > 16 else 4
    rows = (len(chosen) + cols - 1) // cols
    tw, th = 256, 256
    canvas = Image.new("RGB", (cols * tw, max(1, rows) * th), (0, 0, 0))
    for k, (t, lab) in enumerate(chosen):
        tile = Image.fromarray(rgb_seq[min(t, len(rgb_seq) - 1)]).copy()
        d = ImageDraw.Draw(tile)
        d.rectangle([0, 0, 255, 16], fill=(0, 0, 0))
        d.text((3, 2), f"#{k+1} f={t} {lab}", fill=(255, 255, 0))
        canvas.paste(tile, ((k % cols) * tw, (k // cols) * th))
    canvas.save(dump_dir / "pl_events_sheet.png")

    # 3. Evidence text summary (provided as cross-check hint after independent visual reading)
    lines = [
        f"Detected grid: {grid.rows} rows x {grid.cols} cols (spacing={grid.spacing:.4f}m, fit_err={grid.fit_err_mm:.1f}mm).",
        "Cross-check hints (verify independently against the images above — heuristics can miss or misclassify):",
        f"  Red-highlight candidate sequence ({len(red_events)}): {[rc for _, rc, _ in red_events]}",
        f"  Kinematic-stop candidate sequence ({len(kin_verts)}): {[v['rc'] for v in kin_verts]}",
    ]
    if kin_pass:
        lines.append(f"  Fast pass-through nodes excluded by speed ({len(kin_pass)}): "
                     + ", ".join(f"{p['rc']}@f={p['t']}(v={p['min_v_mm']}mm/t,turn={p['turn_deg']}deg)" for p in kin_pass))
    if extra_note:
        lines.append(f"  Trigger reason: {extra_note}")
    (dump_dir / "pl_evidence.txt").write_text("\n".join(lines) + "\n")


def decode_demo_pattern(ctx, rgb_seq: np.ndarray, eef_seq: np.ndarray, src_index: np.ndarray,
                        demo_grid: GridModel, exec_grid: GridModel, log=print) -> tuple[list[tuple[int, int]], dict]:
    """Decode exact (row, col) vertex sequence using dual signals + proactive high-effort VLM verification."""
    red_events, red_meta = _extract_red_sequence(rgb_seq, demo_grid)
    kin_verts, kin_pass, kin_border = _extract_kinematic_sequence(eef_seq, src_index, demo_grid)

    seq_red = [rc for _, rc, _ in red_events]
    seq_kin = [v["rc"] for v in kin_verts]

    # Check lighting / contrast on frame 0
    fr0 = rgb_seq[0].astype(np.float32)
    mean_lum = float(fr0.mean())
    sat = float((fr0.max(-1) - fr0.min(-1)).mean())
    unusual_lighting = (mean_lum < 65.0) or (mean_lum > 215.0) or (sat < 18.0)

    # Check if DEMO had tilted stick (unseen variation!)
    demo_tilted = False
    if eef_seq.shape[1] >= 6 and np.isfinite(eef_seq[:, 3:5]).any():
        # Home rpy is [-pi, 0, 0]
        dr = np.abs(np.abs(eef_seq[:, 3]) - np.pi)
        dp = np.abs(eef_seq[:, 4])
        if np.nanpercentile(dr, 90) > 0.12 or np.nanpercentile(dp, 90) > 0.12:
            demo_tilted = True

    # Determine whether to invoke high-effort VLM verification (COMPASS2-High Proactive Policy!)
    vlm_reasons = []
    if len(seq_red) < 2 or len(seq_kin) < 2:
        vlm_reasons.append(f"short_signal(red={len(seq_red)},kin={len(seq_kin)})")
    if seq_red != seq_kin:
        vlm_reasons.append(f"signal_disagreement(red={len(seq_red)},kin={len(seq_kin)})")
    if kin_border:
        vlm_reasons.append(f"borderline_nodes({len(kin_border)})")
    if demo_tilted:
        vlm_reasons.append("demo_stick_tilted")
    lum_scale = max(0.30, min(1.0, mean_lum / 115.0))
    red_snr_ok = red_meta.get("max_delta_red", 0.0) >= 60.0 * lum_scale
    if not red_snr_ok:
        vlm_reasons.append(f"weak_red_signal({red_meta.get('max_delta_red')})")
    if demo_grid.interpolated or exec_grid.interpolated:
        vlm_reasons.append("interpolated_grid_nodes")
    # Proactive verification on complex / jump / steel-or-unusual-lighting scenes!
    has_jumps = len(kin_pass) > 0 or any(
        max(abs(a[0] - b[0]), abs(a[1] - b[1])) > 1 for a, b in zip(seq_kin, seq_kin[1:])
    )
    if has_jumps:
        vlm_reasons.append("proactive_complex_pattern")
    elif unusual_lighting and len(seq_kin) >= 4:
        vlm_reasons.append("proactive_unusual_lighting")

    # Fuse heuristic best guess first (never loses memory!)
    if seq_red == seq_kin and len(seq_red) >= 2:
        heur_seq = list(seq_red)
    elif len(seq_red) >= 2 and demo_tilted:
        # Red highlights are immune to stick tilt in DEMO!
        heur_seq = list(seq_red)
    elif len(seq_red) >= 2 and len(seq_kin) >= 2:
        # Check if seq_red is missing ONLY the very last node (e.g. demo ended on exact contact frame)
        if len(seq_kin) == len(seq_red) + 1 and seq_kin[:-1] == seq_red:
            heur_seq = list(seq_kin)
            # Minor trailing-frame mismatch only; clear disagreement if otherwise crisp and no jumps
            if len(vlm_reasons) == 1 and vlm_reasons[0].startswith("signal_disagreement") and not has_jumps:
                vlm_reasons = []
        elif len(seq_red) > max(len(seq_kin) + 4, int(1.8 * len(seq_kin))):
            heur_seq = list(seq_kin)
        else:
            heur_seq = list(seq_red) if red_meta.get("max_delta_red", 0.0) >= 75.0 * lum_scale else list(seq_kin)
    else:
        heur_seq = list(seq_kin) if len(seq_kin) >= 2 else list(seq_red)

    # Call high-effort VLM if triggered and broker available
    vlm_used = False
    vlm_seq = None
    vlm_conf = None
    variant = os.environ.get("COMPASS_VARIANT", "plus").lower()
    allow_vlm = bool(ctx is not None and ctx.skill is not None and ctx.opts.get("use_vlm", True) and variant != "novlm")
    if vlm_reasons and allow_vlm:
        try:
            _render_vlm_evidence(ctx.dump, rgb_seq, demo_grid, red_events, kin_verts, kin_pass,
                                 extra_note=", ".join(vlm_reasons))
            old_eff = os.environ.get("COMPILE_EFFORT")
            old_to = os.environ.get("COMPILE_TIMEOUT")
            os.environ["COMPILE_EFFORT"] = str(ctx.opts.get("vlm_effort", "high"))
            os.environ["COMPILE_TIMEOUT"] = str(int(ctx.opts.get("vlm_timeout", 110)))
            try:
                ans = ctx.compile(retries=1)
            finally:
                if old_eff is None:
                    os.environ.pop("COMPILE_EFFORT", None)
                else:
                    os.environ["COMPILE_EFFORT"] = old_eff
                if old_to is None:
                    os.environ.pop("COMPILE_TIMEOUT", None)
                else:
                    os.environ["COMPILE_TIMEOUT"] = old_to
            if ans and isinstance(ans.get("pattern"), list) and len(ans["pattern"]) >= 2:
                cand = [(int(p["row"]), int(p["col"])) for p in ans["pattern"]]
                if all(1 <= r <= exec_grid.rows and 1 <= c <= exec_grid.cols for r, c in cand):
                    vlm_used = True
                    vlm_seq = cand
                    vlm_conf = bool(ans.get("confident", False))
                    log(f"pl VLM compile ({vlm_reasons}): confident={vlm_conf} seq={vlm_seq} notes={ans.get('notes','')[:160]}")
        except Exception as exc:  # noqa: BLE001
            log(f"pl VLM compile error: {exc!r}")

    # Arbitrate final sequence:
    # - If both signals agreed (proactive check) and VLM agrees -> locked high confidence.
    # - If signals disagreed / weak red / borderline -> trust confident VLM!
    # - If both signals strongly agreed with huge margin and VLM disagrees with low confidence -> keep agreed signals;
    #   if VLM is confident and signals disagreed or weak -> take VLM!
    final_seq = list(heur_seq)
    route = "evidence"
    if vlm_used and vlm_seq is not None:
        if seq_red == seq_kin and len(seq_red) >= 2 and not kin_border and red_meta.get("max_delta_red", 0.0) >= 75.0 * lum_scale:
            if vlm_seq == seq_red:
                route = "evidence+vlm_confirmed"
            elif vlm_conf:
                # Both red and kin agreed strongly; log discrepancy carefully and trust VLM if red was weak or kin had pass-throughs
                if len(kin_pass) > 0 and set(vlm_seq) != set(seq_red):
                    # Double check if VLM caught a missed vertex or rejected a false positive
                    final_seq = vlm_seq
                    route = "vlm_override_complex"
                else:
                    route = "evidence_over_vlm"
        elif vlm_conf or len(heur_seq) < 2:
            final_seq = vlm_seq
            route = "vlm" if vlm_conf else "vlm_fallback"
        elif vlm_seq == seq_kin or vlm_seq == seq_red:
            final_seq = vlm_seq
            route = "vlm_2of3_consensus"
        else:
            route = "heuristic_vlm_lowconf"
    elif vlm_reasons:
        route = "heuristic_no_vlm"

    # Remove consecutive duplicates if any
    cleaned = []
    for rc in final_seq:
        if not cleaned or cleaned[-1] != rc:
            cleaned.append(rc)

    info = {
        "route": route,
        "seq_red": seq_red,
        "seq_kin": seq_kin,
        "vlm_reasons": vlm_reasons,
        "vlm_used": vlm_used,
        "vlm_conf": vlm_conf,
        "vlm_seq": vlm_seq,
        "kin_pass": [p["rc"] for p in kin_pass],
        "kin_border": [b["rc"] for b in kin_border],
        "red_meta": red_meta,
        "unusual_lighting": unusual_lighting,
        "demo_tilted": demo_tilted,
    }
    return cleaned, info


# ---------------------------------------------------------------------------------------------------------
# 4. Runtime 3D Stick Calibrator (Exact Cylinder-Surface Least Squares)
# ---------------------------------------------------------------------------------------------------------
@dataclass
class StickCalib:
    u_stick_h: np.ndarray     # unit axis in panda_hand frame (points from palm toward tip, u[2] > 0)
    length: float             # length from STICK_BASE_H ([0,0,0.050]) to tip (metres)
    radius: float             # fitted cylinder radius (metres)
    rms_mm: float
    n_inliers: int
    axial_span: float
    length_clipped: bool
    confident: bool
    source: str
    xy_bias: np.ndarray = dc_field(default_factory=lambda: np.zeros(2, dtype=float))
    z_bias: float = 0.0

    def tip_from_eef_world(self, p_eef: np.ndarray, Rm: np.ndarray) -> np.ndarray:
        """Predict actual 3D stick tip position in world frame given panda_hand_tcp pos and R_world_from_hand."""
        p_hand = np.asarray(p_eef, dtype=float) - Rm @ np.array([0.0, 0.0, HAND_TCP_Z])
        p_tip_h = STICK_BASE_H + self.length * self.u_stick_h
        tip_w = p_hand + Rm @ p_tip_h
        tip_w[:2] += self.xy_bias
        tip_w[2] += self.z_bias
        return tip_w

    def eef_for_tip_world(self, p_tip_des: np.ndarray, Rm: np.ndarray) -> np.ndarray:
        """Compute required panda_hand_tcp world position to place actual stick tip at p_tip_des."""
        tip_adj = np.asarray(p_tip_des, dtype=float).copy()
        tip_adj[:2] -= self.xy_bias
        tip_adj[2] -= self.z_bias
        p_tip_h = STICK_BASE_H + self.length * self.u_stick_h
        p_hand = tip_adj - Rm @ p_tip_h
        return p_hand + Rm @ np.array([0.0, 0.0, HAND_TCP_Z])

    def min_safe_eef_z(self, Rm: np.ndarray, table_z: float = 0.0) -> float:
        """Minimum eef_z so lowest corner of tilted panda_hand palm clears table by >= 2.2cm."""
        # Palm bounding corners in panda_hand frame: x in [-0.035, 0.035], y in [-0.105, 0.105], z in [0.0, 0.060]
        corners = np.array([
            [sx * 0.035, sy * 0.105, sz]
            for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (0.0, 0.060)
        ])
        rel_from_tcp = corners - np.array([0.0, 0.0, HAND_TCP_Z])
        world_dz = (rel_from_tcp @ Rm.T)[:, 2]
        min_dz = float(world_dz.min())
        return table_z + 0.015 - min_dz


def _extract_wrist_stick_pts(wdep_mm, wK, wext, p_hand, Rm):
    if wdep_mm is None or wK is None or wext is None:
        return np.zeros((0, 3)), False
    Pw, v = unproject(wdep_mm, wK, wext)
    d_m = np.asarray(wdep_mm, dtype=np.float64).squeeze() * 0.001
    m = v & (d_m > 0.02) & (d_m < 0.36) & (Pw[..., 2] > 0.04)
    if not m.any():
        return np.zeros((0, 3)), False
    vs, us = np.where(m)
    Ph = (Pw[vs, us] - p_hand) @ Rm
    keep = (Ph[:, 2] > 0.062) & (np.linalg.norm(Ph[:, :2], axis=1) < 0.15)
    Ph = Ph[keep]
    vs, us = vs[keep], us[keep]
    if len(Ph) == 0:
        return np.zeros((0, 3)), False
    H, W = d_m.shape
    clipped = bool((vs >= H - 4).any() or (vs <= 3).any() or (us <= 3).any() or (us >= W - 4).any())
    return Ph, clipped


def _extract_front_stick_pts(fdep_mm, fK, fext, p_hand, Rm, table_z=0.0):
    if fdep_mm is None or fK is None or fext is None:
        return np.zeros((0, 3))
    Pw, v = unproject(fdep_mm, fK, fext)
    m = v & (Pw[..., 2] > table_z + 0.035) & (np.linalg.norm(Pw - p_hand, axis=-1) < 0.24)
    if not m.any():
        return np.zeros((0, 3))
    Ph = (Pw[m] - p_hand) @ Rm
    # Strictly below palm front face (z_h > 0.064) and within 16cm radial span
    Ph = Ph[(Ph[:, 2] > 0.064) & (np.linalg.norm(Ph[:, :2], axis=1) < 0.16)]
    return Ph


def fit_stick_cylinder(pts_h: np.ndarray, length_clipped: bool = False, source: str = "wrist",
                       fixed_r: Optional[float] = None) -> StickCalib:
    """Fit stick cylinder axis u_stick_h and length L from 3D points in panda_hand frame."""
    if len(pts_h) < 15:
        return StickCalib(
            u_stick_h=np.array([0.0, 0.0, 1.0]), length=0.100, radius=0.008,
            rms_mm=99.0, n_inliers=0, axial_span=0.0, length_clipped=True,
            confident=False, source=f"{source}:empty",
        )
    rel = pts_h - STICK_BASE_H[None, :]
    m = rel.mean(axis=0)
    mn = float(np.linalg.norm(m))
    m = m / mn if mn > 1e-6 else np.array([0.0, 0.0, 1.0])
    if m[2] < 0.2:
        m = np.array([0.0, 0.0, 1.0])

    def resid(params):
        ux, uy = params[0], params[1]
        r = fixed_r if fixed_r is not None else params[2]
        n2 = ux * ux + uy * uy
        if n2 > 0.85:
            return np.full(len(rel), 1.0)
        u = np.array([ux, uy, math.sqrt(1.0 - n2)])
        s = rel @ u
        perp = np.linalg.norm(rel - s[:, None] * u[None, :], axis=1)
        return perp - r

    try:
        x0 = [float(np.clip(m[0], -0.7, 0.7)), float(np.clip(m[1], -0.7, 0.7))]
        if fixed_r is None:
            x0.append(0.008)
            bounds = ([-0.82, -0.82, 0.0065], [0.82, 0.82, 0.0115])
        else:
            bounds = ([-0.82, -0.82], [0.82, 0.82])
        res = least_squares(resid, x0, bounds=bounds, loss="soft_l1", f_scale=0.002, max_nfev=80)
        ux, uy = float(res.x[0]), float(res.x[1])
        rf = float(fixed_r if fixed_r is not None else res.x[2])
        u = np.array([ux, uy, math.sqrt(max(0.01, 1.0 - ux * ux - uy * uy))], dtype=float)
        u /= np.linalg.norm(u)
    except Exception:  # noqa: BLE001
        u, rf = np.array([0.0, 0.0, 1.0]), 0.008

    s = rel @ u
    perp = np.linalg.norm(rel - s[:, None] * u[None, :], axis=1)
    inliers = (np.abs(perp - rf) < 0.0045) & (s > 0.005)
    nin = int(inliers.sum())
    if nin >= 10:
        s_in = s[inliers]
        L = float(np.clip(np.percentile(s_in, 99), 0.032, 0.180))
        span = float(np.percentile(s_in, 98) - np.percentile(s_in, 5))
        rms = float(np.sqrt(np.mean((perp[inliers] - rf) ** 2))) * 1000.0
    else:
        L = float(np.clip(np.percentile(s, 99), 0.032, 0.180))
        span = float(s.max() - s.min())
        rms = float(np.sqrt(np.mean((perp - rf) ** 2))) * 1000.0

    # If clipped at wrist image border and near straight (0 deg), nominal stick is 0.100m until front refines it
    if length_clipped and L > 0.088 and u[2] > 0.99:
        L = max(L, 0.098)

    # Confidence criteria: enough inliers, real axial length visible, tight cylinder RMS
    conf = (nin >= 100 and span >= 0.009 and rms < 2.2) or (source.startswith("front") and nin >= 20 and span >= 0.012 and rms < 2.5)
    return StickCalib(
        u_stick_h=u, length=L, radius=rf, rms_mm=round(rms, 2), n_inliers=nin,
        axial_span=round(span, 4), length_clipped=length_clipped, confident=conf, source=source,
    )


# ---------------------------------------------------------------------------------------------------------
# 5. Premises (tasks/premises.py)
# ---------------------------------------------------------------------------------------------------------
class StickVerticalPremise(Premise):
    """During drawing (z_tip < 0.105m), the stick axis must stay near vertical (< 8 deg)."""
    name = "stick_vertical"
    cost = 0
    stale_after = None

    def __init__(self, field_ref):
        self.f = field_ref

    def check(self, o, step):
        if not self.f.in_drawing_phase:
            return Check(OK)
        _, Rm = self.f.kin.hand_origin_and_R(o.q)
        stick_w = Rm @ self.f.calib.u_stick_h
        ang = float(np.rad2deg(np.arccos(np.clip(np.dot(stick_w, np.array([0.0, 0.0, -1.0])), -1.0, 1.0))))
        if ang > 9.0:
            return Check(BROKEN, f"stick tilt {ang:.1f}deg > 9deg")
        return Check(OK, f"tilt={ang:.1f}deg")

    def resolve(self, window):
        # Mechanical fix: immediately re-assert target vertical orientation on ep.home_quat
        self.f._apply_draw_orientation()
        return Resolution(True, "reassert_vertical", "mechanical:vertical")

    def best_guess(self, window):
        return Resolution(True, "reassert_vertical", "best_guess:vertical")


class GridStaticPremise(Premise):
    """Periodically verify visible unoccluded grid nodes have not shifted > 12mm."""
    name = "grid_static"
    cost = 0
    stale_after = None

    def __init__(self, field_ref):
        self.f = field_ref
        self._last_check = -100

    def check(self, o, step):
        if step - self._last_check < 15 or o.depth is None:
            return Check(OK)
        self._last_check = step
        try:
            g_now = fit_grid_from_depths([o.depth], self.f.K_front, o.extrinsic,
                                         expected_shape=(self.f.exec_grid.rows, self.f.exec_grid.cols))
            if g_now is None or g_now.n_inliers < max(6, int(0.5 * self.f.exec_grid.rows * self.f.exec_grid.cols)):
                return Check(UNKNOWN, "too few visible grid nodes")
            # Compare centers and spacings
            dc = float(np.linalg.norm(g_now.origin - self.f.exec_grid.origin))
            ds = abs(g_now.spacing - self.f.exec_grid.spacing)
            if dc > 0.015 or ds > 0.008:
                self._latest_grid = g_now
                return Check(BROKEN, f"grid shifted dc={dc*1000:.1f}mm ds={ds*1000:.1f}mm")
            return Check(OK)
        except Exception:  # noqa: BLE001
            return Check(UNKNOWN, "grid check skipped")

    def resolve(self, window):
        g = getattr(self, "_latest_grid", None)
        if g is not None:
            return Resolution(True, g, "mechanical:refit_grid")
        return None

    def best_guess(self, window):
        return Resolution(True, None, "best_guess:keep_grid")


# ---------------------------------------------------------------------------------------------------------
# 6. PatternLock Field (Channel-Potential Stages + Closed-Loop Confirmation & Micro-Search)
# ---------------------------------------------------------------------------------------------------------
class PatternLockField:
    """Compiled 3D potential field for PatternLock."""

    def __init__(self, ctx, kin: StickKinematics, demo_grid: GridModel, exec_grid: GridModel,
                 pattern: list[tuple[int, int]], calib: StickCalib, decode_info: dict,
                 K_front: np.ndarray, K_wrist: Optional[np.ndarray], rgb0_exec: np.ndarray,
                 depth0_exec: np.ndarray, wrist_t0_pts: Optional[np.ndarray] = None):
        self.ctx = ctx
        self.log = ctx.log
        self.ep = ctx.episode
        self.kin = kin
        self.demo_grid = demo_grid
        self.exec_grid = exec_grid
        self.pattern = list(pattern)
        self.calib = calib
        self.decode_info = decode_info
        self.K_front = K_front
        self.K_wrist = K_wrist
        self.rgb0_exec = np.asarray(rgb0_exec, dtype=np.float32)
        self.red0_exec = self.rgb0_exec[..., 0] - np.maximum(self.rgb0_exec[..., 1], self.rgb0_exec[..., 2])
        self.depth0_exec = np.asarray(depth0_exec, dtype=np.float64).squeeze()
        self.step_limit = ctx.step_limit or 1200

        # Replace episode kinematics with hand-local calibrated StickKinematics!
        self.ep.kin = self.kin
        self.ep.restore_orientation = True
        self.R_draw = target_draw_R(self.calib.u_stick_h)
        self._apply_draw_orientation()

        # Execution phase machine:
        #   calib_probe (only if wrist t=0 failed confidence)
        #   -> align_high (only if reset is high, z > 0.15m)
        #   -> descend_0
        #   -> draw (index idx = 0 .. len(pattern)-1)
        #   -> finish_hold
        o0 = self.ep.obs
        self.started_high = bool(o0.p[2] > 0.15)
        self.in_drawing_phase = not self.started_high
        self.front_pts_accum = []
        self.wrist_t0_pts = wrist_t0_pts if wrist_t0_pts is not None else np.zeros((0, 3))
        self.calib_refined = False

        if self.started_high:
            if not self.calib.confident:
                self.phase = "calib_probe"
            else:
                self.phase = "align_high"
            self.node_idx = 0
        else:
            # Original RoboMME starts already on node 0 at z=0.070!
            self.phase = "draw"
            p_tip0 = self.calib.tip_from_eef_world(o0.p, self.kin.hand_origin_and_R(o0.q)[1])
            d0 = float(np.linalg.norm(p_tip0[:2] - self.exec_grid.nodes_xy[self.pattern[0]]))
            self.node_idx = 1 if (d0 < 0.022 and len(self.pattern) > 1) else 0

        self._changed = True
        self.phase_steps = 0
        self.arrive_steps = 0
        self.node_red_confirmed = False
        self.search_idx = -1
        self.search_offsets = [
            np.array([0.006, 0.0, 0.0]), np.array([-0.006, 0.0, 0.0]),
            np.array([0.0, 0.006, 0.0]), np.array([0.0, -0.006, 0.0]),
            np.array([0.0, 0.0, -0.015]),
            np.array([0.009, 0.009, 0.0]), np.array([-0.009, 0.009, 0.0]),
            np.array([-0.009, -0.009, 0.0]), np.array([0.009, -0.009, 0.0]),
        ]
        self.probe_sub = 0
        self.hits_log = []
        self.micro_searches = 0
        demo_max_red = float((decode_info.get("red_meta") or {}).get("max_delta_red", 100.0))
        self.demo_max_red = demo_max_red
        self.red_reliable = (demo_max_red >= 35.0)
        self.exec_dred_thr = max(22.0, min(55.0, 0.35 * demo_max_red))
        self.exec_abs_red_thr = max(28.0, min(68.0, 0.40 * demo_max_red))

        self.monitor = PremiseMonitor(
            [StickVerticalPremise(self), GridStaticPremise(self)],
            step_limit=ctx.step_limit,
            reserve=int(ctx.opts.get("reserve_steps", 80)),
            rebuild=None,
            on_resolved=self._on_resolved,
            log=ctx.log,
            trace=ctx.trace,
        )
        self._cur_stage = self._build_stage()

    def _apply_draw_orientation(self):
        target_xys = [self.exec_grid.nodes_xy[rc] for rc in self.pattern]
        yaw_deg, R_draw = choose_best_draw_yaw(
            self.kin, self.calib, target_xys, self.ep.obs.q, self.exec_grid.table_z
        )
        self.draw_yaw_deg = yaw_deg
        self.R_draw = R_draw
        self.ep.home_quat = R_to_quat_wxyz(self.R_draw)
        self.kin.set_stick_axis(self.calib.u_stick_h, allow_yaw_fallback=True)
        if abs(yaw_deg) > 1e-3:
            self.log(f"pl selected optimal vertical-stick yaw={yaw_deg:+.0f}deg for full IK reachability")

    def _on_resolved(self, name: str, r: Resolution):
        if name == "grid_static" and isinstance(r.value, GridModel):
            self.exec_grid = r.value
            self._cur_stage = self._build_stage()
            self._changed = True
            self.log(f"pl grid_static resolved: updated exec grid (origin={np.round(r.value.origin, 4).tolist()})")

    def _target_eef_for_node(self, rc: tuple[int, int], tip_z: float, offset_xy: np.ndarray | None = None) -> np.ndarray:
        xy = self.exec_grid.nodes_xy[rc].copy()
        tz = tip_z
        if offset_xy is not None:
            xy = xy + offset_xy[:2]
            if len(offset_xy) >= 3:
                tz = tz + float(offset_xy[2])
        p_eef = self.calib.eef_for_tip_world(np.array([xy[0], xy[1], tz]), self.R_draw)
        # Enforce palm clearance above table
        z_min = self.calib.min_safe_eef_z(self.R_draw, self.exec_grid.table_z)
        if p_eef[2] < z_min:
            p_eef[2] = z_min
        return p_eef

    def _build_stage(self) -> Stage:
        rc = self.pattern[min(self.node_idx, len(self.pattern) - 1)]
        if self.phase == "calib_probe":
            # Two-level safe front-camera probe: start high (z_hand=0.28) so long 15cm sticks stay > 0.10m,
            # lower to z_hand=0.245 only if stick not yet visible in front view!
            z_hand = 0.280 if self.probe_sub == 0 else 0.245
            g = np.array([-0.05, 0.0, z_hand - HAND_TCP_Z], dtype=float)
            return Stage("calib_probe", g, [0.01, 0.01, 0.01], Workspace(g, 0.0, -1.0), [],
                         prompt=self.ctx.instruction, gripper=0.0, floor_z=0.02)
        if self.phase == "align_high":
            g = self._target_eef_for_node(self.pattern[0], SAFE_HIGH_TIP_Z)
            return Stage("align_high", g, [0.008, 0.008, 0.008], Workspace(g, 0.0, -1.0), [],
                         prompt=f"move to grid {self.pattern[0]}", gripper=0.0, floor_z=0.02)
        if self.phase == "descend_0":
            g = self._target_eef_for_node(self.pattern[0], DRAW_TIP_Z)
            return Stage("descend_0", g, [0.004, 0.004, 0.004], Workspace(g, 0.0, -1.0), [],
                         prompt=f"move to grid {self.pattern[0]}", gripper=0.0, floor_z=0.012)
        if self.phase == "draw":
            off = self.search_offsets[self.search_idx] if 0 <= self.search_idx < len(self.search_offsets) else None
            g = self._target_eef_for_node(rc, DRAW_TIP_Z, offset_xy=off)
            prev_rc = self.pattern[self.node_idx - 1] if self.node_idx > 0 else rc
            pr = f"move from grid {prev_rc} to grid {rc}" if self.node_idx > 0 else f"move to grid {rc}"
            return Stage(f"draw_{self.node_idx}_{rc[0]}_{rc[1]}", g, [0.004, 0.004, 0.004],
                         Workspace(g, 0.0, -1.0), [], prompt=pr, gripper=0.0, floor_z=0.010)
        # finish_hold
        off = self.search_offsets[self.search_idx] if 0 <= self.search_idx < len(self.search_offsets) else None
        g = self._target_eef_for_node(self.pattern[-1], DRAW_TIP_Z, offset_xy=off)
        return Stage("finish_hold", g, [0.004, 0.004, 0.004], Workspace(g, 0.0, -1.0), [],
                     prompt=self.ctx.instruction, gripper=0.0, floor_z=0.010)

    def _node_red_and_occluded(self, o, rc: tuple[int, int]) -> tuple[bool, bool, int]:
        """Check whether node rc is currently highlighted bright red in front_rgb, and whether it is arm-occluded."""
        vs, us = self.exec_grid.node_masks[rc]
        if len(vs) == 0 or o.rgb is None:
            return False, True, 0
        # Occlusion check from depth: if depth is >= 28mm closer than reset depth on >55% of disc pixels -> occluded
        occluded = False
        if o.depth is not None and self.depth0_exec.shape == o.depth.shape:
            d_now = np.asarray(o.depth, dtype=np.float64).squeeze()[vs, us]
            d_0 = self.depth0_exec[vs, us]
            valid = (d_now > 10.0) & (d_0 > 10.0)
            if valid.any():
                occ_frac = float(((d_0[valid] - d_now[valid]) > 28.0).mean())
                occluded = occ_frac > 0.55

        fr = o.rgb.astype(np.float32)
        red = fr[..., 0] - np.maximum(fr[..., 1], fr[..., 2])
        dred = red[vs, us] - self.red0_exec[vs, us]
        n_red = int(((dred > self.exec_dred_thr) & (red[vs, us] > self.exec_abs_red_thr)).sum())
        is_red = n_red >= 6
        return is_red, occluded, n_red

    def _passive_front_stick_update(self, o):
        """Accumulate front_depth stick points while above drawing zone and refine L_stick (and axis if needed)."""
        if o.depth is None or self.calib_refined:
            return
        p_hand, Rm = self.kin.hand_origin_and_R(o.q)
        pts_f = _extract_front_stick_pts(o.depth, self.K_front, o.extrinsic, p_hand, Rm, self.exec_grid.table_z)
        if len(pts_f) >= 12:
            self.front_pts_accum.append(pts_f)
        # Refine once we have >= 40 front points (typically 1-2 frames in front camera view)
        total_f = sum(len(x) for x in self.front_pts_accum)
        if total_f >= 40:
            pf = np.vstack(self.front_pts_accum)
            if not self.calib.confident:
                # Fuse any partial wrist_t0 points with front_depth for 2-view triangulation!
                fused = np.vstack([pf, self.wrist_t0_pts[:120]]) if len(self.wrist_t0_pts) >= 15 else pf
                c_new = fit_stick_cylinder(fused, length_clipped=False, source="front+wrist_probe", fixed_r=0.008)
                if c_new.n_inliers >= 20:
                    self.calib = c_new
                    self._apply_draw_orientation()
                    self.calib_refined = True
                    self.log(f"pl stick calibrated from front_probe: u={np.round(c_new.u_stick_h,4).tolist()} "
                             f"L={c_new.length:.4f}m rms={c_new.rms_mm}mm inl={c_new.n_inliers}")
            elif self.calib.length_clipped:
                # Keep sub-degree wrist axis, refine clipped stick length from unobstructed front view!
                rel = pf - STICK_BASE_H[None, :]
                u = self.calib.u_stick_h
                s = rel @ u
                perp = np.linalg.norm(rel - s[:, None] * u[None, :], axis=1)
                inl = (np.abs(perp - self.calib.radius) < 0.005) & (s > 0.005)
                if inl.sum() >= 15:
                    L_new = float(np.clip(np.percentile(s[inl], 99), 0.032, 0.180))
                    self.calib.length = L_new
                    self.calib.length_clipped = False
                    self.calib_refined = True
                    self.log(f"pl refined clipped L_stick from front_depth -> {L_new:.4f}m")
            else:
                self.calib_refined = True

    def _draw_step_size(self, step: int, dist_xy: float) -> float:
        """Compute drawing step size (m/step): smooth imitation (~5.5mm/step), adapting if budget is tight."""
        # Estimate remaining path length
        rem_len = dist_xy
        for i in range(self.node_idx, len(self.pattern) - 1):
            a = self.exec_grid.nodes_xy[self.pattern[i]]
            b = self.exec_grid.nodes_xy[self.pattern[i + 1]]
            rem_len += float(np.linalg.norm(b - a))
        rem_nodes = max(1, len(self.pattern) - self.node_idx)
        rem_steps = max(40, self.step_limit - step - 30 - 8 * rem_nodes)
        needed_speed = rem_len / rem_steps
        base_speed = float(np.clip(max(0.0065, 1.40 * needed_speed), 0.0055, 0.0090))
        if dist_xy < 0.012:
            return min(base_speed, 0.0025)
        if dist_xy < 0.025:
            return min(base_speed, 0.0042)
        return base_speed

    # ---- runtime interface
    def stage(self) -> Stage:
        return self._cur_stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def forced_plan(self, o):
        """Channel-potential bounded descent step chunk computed via field.correction_path."""
        st = self._cur_stage
        dist = float(np.linalg.norm(st.goal - o.p))
        if self.phase == "calib_probe":
            step_m, n_pts = 0.012, 8
        elif self.phase == "align_high":
            step_m, n_pts = 0.013, 8
        elif self.phase == "descend_0":
            step_m, n_pts = 0.008, 6
        elif self.phase == "draw":
            dist_xy = float(np.linalg.norm(st.goal[:2] - o.p[:2]))
            step_m = self._draw_step_size(o.step, dist_xy)
            n_pts = 4 if dist_xy < 0.025 else 8
        else:  # finish_hold
            step_m, n_pts = 0.0025, 4

        pts, _ = correction_path(st, o.p, n_pts, max_step=step_m, budget=max(0.15, n_pts * step_m))
        return {"name": f"channel:{st.name}", "points": pts, "grippers": [0.0] * len(pts)}

    def update(self, o) -> list[str]:
        ev = []
        self.phase_steps += 1
        self.monitor.update(o, o.step)

        _, Rm = self.kin.hand_origin_and_R(o.q)
        stick_w = Rm @ self.calib.u_stick_h
        tilt_err_deg = float(np.rad2deg(np.arccos(np.clip(np.dot(stick_w, np.array([0.0, 0.0, -1.0])), -1.0, 1.0))))
        st = self._cur_stage
        dist = float(np.linalg.norm(st.goal - o.p))
        dist_xy = float(np.linalg.norm(st.goal[:2] - o.p[:2]))

        if self.phase == "calib_probe":
            self._passive_front_stick_update(o)
            if (not self.calib_refined) and self.probe_sub == 0 and (dist < 0.02 or self.phase_steps >= 22):
                self.probe_sub = 1
                self._cur_stage = self._build_stage()
                self._changed = True
                return ev
            if self.calib_refined or (self.probe_sub == 1 and dist < 0.02 and self.phase_steps >= 35) or self.phase_steps >= 55:
                if not self.calib_refined and self.front_pts_accum:
                    pf = np.vstack(self.front_pts_accum)
                    c_new = fit_stick_cylinder(pf, length_clipped=False, source="front_probe_partial", fixed_r=0.008)
                    if c_new.n_inliers >= 12:
                        self.calib = c_new
                        self._apply_draw_orientation()
                self.phase = "align_high"
                self.phase_steps = 0
                self._cur_stage = self._build_stage()
                self._changed = True
                ev.append(f"calib_probe done (L={self.calib.length:.3f}m)")
            return ev

        if self.phase == "align_high":
            self._passive_front_stick_update(o)
            # Wait until above node 0 AND stick orientation is aligned (< 2.5 deg from vertical)
            ah_cap = max(75, int(abs(getattr(self, "draw_yaw_deg", 0.0)) / 1.5) + 45)
            if (dist < 0.015 and tilt_err_deg < 2.5) or self.phase_steps >= ah_cap:
                self.phase = "descend_0"
                self.phase_steps = 0
                self._cur_stage = self._build_stage()
                self._changed = True
                ev.append(f"align_high done (tilt={tilt_err_deg:.1f}deg)")
            return ev

        if self.phase == "descend_0":
            self.in_drawing_phase = True
            if dist < 0.008 or self.phase_steps >= 30:
                self.phase = "draw"
                self.phase_steps = 0
                self.arrive_steps = 0
                self.node_red_confirmed = False
                self.search_idx = -1
                self._cur_stage = self._build_stage()
                self._changed = True
                ev.append(f"descend_0 done -> node 0 {self.pattern[0]}")
            return ev

        if self.phase == "draw":
            self.in_drawing_phase = True
            rc = self.pattern[self.node_idx]
            is_last = (self.node_idx == len(self.pattern) - 1)
            is_red, occluded, n_red = self._node_red_and_occluded(o, rc)

            # Live red confirmation while near target node!
            if is_red and dist_xy < 0.018:
                if not self.node_red_confirmed:
                    self.node_red_confirmed = True
                    # If we found node via micro-search, learn residual xy_bias for all future nodes!
                    if 0 <= self.search_idx < len(self.search_offsets):
                        p_tip_nom = self.calib.tip_from_eef_world(o.p, Rm)
                        resid_xy = self.exec_grid.nodes_xy[rc] - p_tip_nom[:2]
                        new_bias = np.clip(self.calib.xy_bias + resid_xy, -0.016, 0.016)
                        self.log(f"pl closed-loop xy_bias learned on {rc}: {np.round(self.calib.xy_bias*1000,1).tolist()} -> {np.round(new_bias*1000,1).tolist()} mm")
                        self.calib.xy_bias = new_bias
                        if float(self.search_offsets[self.search_idx][2]) < -0.005:
                            self.calib.z_bias = float(np.clip(self.calib.z_bias - float(self.search_offsets[self.search_idx][2]), -0.025, 0.025))
                            self.log(f"pl closed-loop z_bias learned on {rc}: {self.calib.z_bias*1000:.1f} mm")
                    ev.append(f"node {self.node_idx} {rc} RED confirmed (px={n_red})")

            if dist_xy < 0.006:
                self.arrive_steps += 1

            # Decide when to advance to next node!
            advance = False
            why = ""
            if self.node_red_confirmed and self.arrive_steps >= 2:
                advance, why = True, "red+dwell"
            elif self.node_red_confirmed and self.phase_steps >= 15:
                advance, why = True, "red"
            elif (occluded or not self.red_reliable) and self.arrive_steps >= 14:
                advance, why = True, ("occluded+kin_dwell" if occluded else "no_red_lighting+kin_dwell")
            elif (not is_red) and (not occluded) and self.arrive_steps >= 12:
                # Visible and NOT red -> bounded closed-loop local micro-search!
                if self.search_idx + 1 < len(self.search_offsets):
                    self.search_idx += 1
                    self.arrive_steps = 0
                    self.micro_searches += 1
                    self._cur_stage = self._build_stage()
                    self._changed = True
                    ev.append(f"node {self.node_idx} {rc} micro-search #{self.search_idx}")
                    return ev
                else:
                    advance, why = True, "post_search_advance"
            elif self.phase_steps >= 140:
                advance, why = True, "stage_timeout"

            if advance:
                self.hits_log.append({"idx": self.node_idx, "rc": rc, "step": o.step, "why": why, "red": self.node_red_confirmed})
                if is_last:
                    self.phase = "finish_hold"
                    self.phase_steps = 0
                    self.arrive_steps = 0
                    self.search_idx = -1
                    self._cur_stage = self._build_stage()
                    self._changed = True
                    ev.append(f"final node {rc} reached ({why}) -> finish_hold")
                else:
                    self.node_idx += 1
                    self.phase_steps = 0
                    self.arrive_steps = 0
                    self.node_red_confirmed = False
                    self.search_idx = -1
                    self._cur_stage = self._build_stage()
                    self._changed = True
                    ev.append(f"advance -> node {self.node_idx}/{len(self.pattern)-1} {self.pattern[self.node_idx]} ({why})")
            return ev

        # finish_hold: keep holding at final node; micro-search if still running after 10 steps
        if self.phase == "finish_hold":
            if dist_xy < 0.005:
                self.arrive_steps += 1
            if self.arrive_steps >= 8 and self.search_idx + 1 < len(self.search_offsets):
                self.search_idx += 1
                self.arrive_steps = 0
                self.micro_searches += 1
                self._cur_stage = self._build_stage()
                self._changed = True
                ev.append(f"finish_hold micro-search #{self.search_idx}")
        return ev

    def ledger(self) -> dict:
        return {
            "phase": self.phase,
            "node_idx": self.node_idx,
            "pattern": self.pattern,
            "demo_grid": {"shape": [self.demo_grid.rows, self.demo_grid.cols], "spacing": round(self.demo_grid.spacing, 4),
                          "angle_deg": round(self.demo_grid.angle_deg, 2), "fit_err_mm": round(self.demo_grid.fit_err_mm, 2),
                          "inliers": self.demo_grid.n_inliers},
            "exec_grid": {"shape": [self.exec_grid.rows, self.exec_grid.cols], "spacing": round(self.exec_grid.spacing, 4),
                          "angle_deg": round(self.exec_grid.angle_deg, 2), "fit_err_mm": round(self.exec_grid.fit_err_mm, 2),
                          "inliers": self.exec_grid.n_inliers},
            "stick": {"u": np.round(self.calib.u_stick_h, 4).tolist(),
                      "angle_deg": round(float(np.rad2deg(np.arccos(np.clip(self.calib.u_stick_h[2], -1, 1)))), 2),
                      "length": round(self.calib.length, 4), "rms_mm": self.calib.rms_mm,
                      "n_inliers": self.calib.n_inliers, "source": self.calib.source,
                      "xy_bias_mm": np.round(self.calib.xy_bias * 1000.0, 2).tolist()},
            "decode": self.decode_info,
            "hits": self.hits_log,
            "micro_searches": self.micro_searches,
            "premises": self.monitor.ledger(),
        }


# ---------------------------------------------------------------------------------------------------------
# 7. Entry Point: build_plus(ctx)
# ---------------------------------------------------------------------------------------------------------
def build_plus(ctx) -> PatternLockField:
    t0 = time.time()
    log = ctx.log
    ep = ctx.episode
    reset = ctx.reset

    # Camera intrinsics
    import perception
    K_front = reset.get("intrinsics")
    if K_front is None or np.asarray(K_front).shape != (3, 3):
        K_front = perception.K_DEFAULT.copy()
    else:
        K_front = np.asarray(K_front, dtype=float)
    K_wrist = reset.get("wrist_intrinsics")
    if K_wrist is not None and np.asarray(K_wrist).shape == (3, 3):
        K_wrist = np.asarray(K_wrist, dtype=float)
    else:
        # Standard RoboMME wrist intrinsics match front 256x256 (fx=fy=128, cx=cy=128)
        K_wrist = np.array([[128.0, 0.0, 128.0], [0.0, 128.0, 128.0], [0.0, 0.0, 1.0]], dtype=float)

    # Load conditioning video from dump/ep0/demo.npz (all frames except the last which is reset)
    npz = np.load(ctx.dump / "demo.npz")
    n_vid = int(ctx.video_len)
    rgb_vid = npz["rgb"][:n_vid]
    dep_vid = npz["depth"][:n_vid]
    eef_vid = npz["eef"][:n_vid]
    src_vid = npz["src_index"][:n_vid] if "src_index" in npz else np.arange(n_vid)
    # Strip trailing execution-reset frame(s) returned at the tail of Plus frames() (identical to reset
    # or jumped back to home z > 0.25 after low-z drawing — otherwise the shifted EXEC grid pollutes
    # DEMO grid fitting and causes false red-highlight triggers on wood!).
    trimmed = 0
    reset_rgb_f = np.asarray(reset["rgb"], dtype=np.float32)
    had_low = bool(n_vid > 5 and np.isfinite(eef_vid[:max(1, n_vid - 2), 2]).any()
                   and np.nanmin(eef_vid[:max(1, n_vid - 2), 2]) < 0.12)
    while len(rgb_vid) > 2:
        last_dup = float(np.abs(rgb_vid[-1].astype(np.float32) - reset_rgb_f).mean()) < 1.0
        last_jumped_home = had_low and np.isfinite(eef_vid[-1, 2]) and float(eef_vid[-1, 2]) > 0.25
        if last_dup or last_jumped_home:
            rgb_vid = rgb_vid[:-1]
            dep_vid = dep_vid[:-1]
            eef_vid = eef_vid[:-1]
            src_vid = src_vid[:-1]
            trimmed += 1
        else:
            break
    n_vid = len(rgb_vid)
    if trimmed:
        log(f"pl trimmed {trimmed} trailing reset-copy frame(s) from conditioning video (kept {n_vid})")
    ext_front = np.asarray(reset["extrinsic"], dtype=float)

    # 1. Calibrate hand-local StickKinematics
    kin = StickKinematics(ep.kin, ep.obs.q, ep.obs.p)
    log(f"pl StickKinematics local_offset={np.round(kin.local_offset, 4).tolist()}")

    # 2. Detect & fit DEMO grid (multi-frame 90p depth strips away moving arm!)
    if n_vid >= 6:
        sample_idx = np.unique(np.linspace(0, n_vid - 1, 8).round().astype(int))
        demo_depths = [dep_vid[i] for i in sample_idx]
    elif n_vid >= 1:
        demo_depths = [dep_vid[0]]
    else:
        demo_depths = [reset["depth"]]
    demo_grid = fit_grid_from_depths(demo_depths, K_front, ext_front)
    ok_d, reasons_d = grid_evidence_check(demo_grid, "demo_grid")
    if not ok_d:
        log(f"pl demo_grid warning: {reasons_d}")

    # 3. Detect & fit EXEC grid from reset frame
    exp_shape = (demo_grid.rows, demo_grid.cols) if demo_grid is not None else None
    anchor_xy = ep.obs.p[:2] if ep.obs.p[2] < 0.15 else None
    exec_grid = fit_grid_from_depths([reset["depth"]], K_front, ext_front, expected_shape=exp_shape,
                                     ref_grid=demo_grid, anchor_xy=anchor_xy)
    ok_e, reasons_e = grid_evidence_check(exec_grid, "exec_grid")
    if not ok_e:
        log(f"pl exec_grid warning: {reasons_e}")
    if exec_grid is None and demo_grid is not None:
        exec_grid = demo_grid
    if demo_grid is None and exec_grid is not None:
        demo_grid = exec_grid
    if demo_grid is None or exec_grid is None:
        raise RuntimeError(f"grid detection failed: demo={reasons_d}, exec={reasons_e}")

    log(f"pl DEMO grid {demo_grid.rows}x{demo_grid.cols} sp={demo_grid.spacing:.4f}m ang={demo_grid.angle_deg:.2f}deg "
        f"err={demo_grid.fit_err_mm:.1f}mm inl={demo_grid.n_inliers} | "
        f"EXEC grid {exec_grid.rows}x{exec_grid.cols} sp={exec_grid.spacing:.4f}m ang={exec_grid.angle_deg:.2f}deg "
        f"err={exec_grid.fit_err_mm:.1f}mm inl={exec_grid.n_inliers}")

    # 4. Decode pattern from conditioning video (dual signals + proactive high-effort VLM)
    pattern, decode_info = decode_demo_pattern(ctx, rgb_vid, eef_vid, src_vid, demo_grid, exec_grid, log=log)
    if len(pattern) < 2:
        raise RuntimeError(f"pattern decoding failed: {decode_info}")
    log(f"pl pattern ({len(pattern)} nodes, route={decode_info['route']}): {pattern}")

    # 5. Calibrate 3D stick geometry from wrist_depth at exec_step=0 (0 robot steps!)
    p_hand0, Rm0 = kin.hand_origin_and_R(ep.obs.q)
    w_pts, w_clipped = _extract_wrist_stick_pts(
        reset.get("wrist_depth"), K_wrist, reset.get("wrist_extrinsic"), p_hand0, Rm0
    )
    calib = fit_stick_cylinder(w_pts, length_clipped=w_clipped, source="wrist_t0", fixed_r=None)
    # On original RoboMME (starts low at z=0.07), stick is straight nominal 0.100m; if wrist saw table/noise when low, keep nominal
    if ep.obs.p[2] < 0.15 and not calib.confident:
        calib = StickCalib(
            u_stick_h=np.array([0.0, 0.0, 1.0]), length=0.100, radius=0.008,
            rms_mm=0.0, n_inliers=0, axial_span=0.0, length_clipped=False,
            confident=True, source="low_reset_nominal",
        )
    ang_deg = float(np.rad2deg(np.arccos(np.clip(calib.u_stick_h[2], -1.0, 1.0))))
    log(f"pl stick calib ({calib.source}): u={np.round(calib.u_stick_h,4).tolist()} ang={ang_deg:.2f}deg "
        f"L={calib.length:.4f}m r={calib.radius*1000:.2f}mm rms={calib.rms_mm}mm inl={calib.n_inliers} "
        f"clipped={calib.length_clipped} conf={calib.confident} ({time.time()-t0:.2f}s)")

    return PatternLockField(
        ctx=ctx, kin=kin, demo_grid=demo_grid, exec_grid=exec_grid,
        pattern=pattern, calib=calib, decode_info=decode_info,
        K_front=K_front, K_wrist=K_wrist, rgb0_exec=reset["rgb"], depth0_exec=reset["depth"],
        wrist_t0_pts=w_pts,
    )
