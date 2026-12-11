"""Compass2 fine skill for RoboMME-Plus RouteStick.

Architecture:
1. Geometry-first perception (tasks/plus_geo.py): detects circular targets and tall obstacle boards
   from depth across multiple conditioning-video frames and the initial execution frame, fits the
   1D alternating target-board lattice (invariant to colour, lighting, table texture, board count,
   layout shift/rotation/spacing), and measures execution stick tip geometry from wrist depth.
2. Evidence-first route extraction with self-checks (tasks/evidence_check.py): extracts the target
   visit sequence and CW/CCW direction around each board from conditioning-video EEF trajectories
   (with a visual red-highlight/trail fallback if EEF is absent or noisy). Calls the VLM only when
   evidence self-checks fail or a hop/layout is ambiguous (tasks/answer_sheet.py + ctx.compile()).
3. Channel-potential field stages (field.py + runtime.py): executes each approach, arc stroke, and
   (when hand clearance requires it) board-clearing yaw unwind as channel-potential stages with
   empty policy workspace W_k, fresh non-target bumps per stage (protecting obstacle boards and
   non-target circles), original-phrasing stage prompts, and tool gripper channel fixed to -1.
4. Runtime premises (tasks/premises.py) + retries (tasks/plus_retry.py): monitors unoccluded board
   positions (re-fitting layout without a model call if shifted, escalating to ctx.rebuild() only
   if evidence fails) and stroke progress (changing approach on stalls via FailureCounter).
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field as dc_field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from field import Bump, Stage, Workspace
from runtime import quat_angle
from tasks import answer_sheet as asr
from tasks import evidence_check as ec
from tasks import plus_geo as pg
from tasks import plus_retry as pr
from tasks.premises import BROKEN, OK, UNKNOWN, Check, Premise, PremiseMonitor, Resolution
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="RouteStick",
    build_plus="tasks.routestick_plus:build_plus",
    robot="tool",
    skill="routestick",
    injector="tools.routestick.inject:make",
    opts={"max_model_calls": 6, "reserve_steps": 160},
)

# Physical constants from robot calibration (panda_stick URDF):
# panda_hand mesh bottom sits ~0.092 m above nominal panda_hand_tcp when stick points vertically down.
HAND_BOTTOM_ABOVE_TCP = 0.092
STICK_RADIUS = 0.008


def _variant() -> str:
    return (os.environ.get("COMPASS_RS_VARIANT")
            or os.environ.get("COMPASS_VARIANT")
            or os.environ.get("COMPASS_VPO_VARIANT")
            or "").strip().lower()


def _wrap_pi(a: float) -> float:
    return float((a + math.pi) % (2.0 * math.pi) - math.pi)


def _wrap_near(a: float, ref: float) -> float:
    return float(ref + _wrap_pi(a - ref))


def _qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=float)


def quat_for_yaw(yaw: float, home_quat: np.ndarray) -> np.ndarray:
    """Base-frame quaternion obtained by rotating vertical home_quat by `yaw` about world Z."""
    qz = np.array([math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)], dtype=float)
    q = _qmul(qz, np.asarray(home_quat, dtype=float))
    return q / (np.linalg.norm(q) + 1e-12)


# -------------------------------------------------------------------------------------- layout perception
@dataclass
class SceneLayout:
    targets: np.ndarray          # (N_t, 2) world XY ordered along u_line
    boards: np.ndarray           # (N_b, 2) world XY ordered along u_line (N_b = N_t - 1)
    u_line: np.ndarray           # (2,) unit vector along row (typically +y)
    row_angle: float             # wrap_pi(atan2(u_y, u_x) - pi/2), ~0 for horizontal row
    step: float                  # target-to-target spacing (m)
    board_top: float             # max measured height of boards above table (m)
    board_trans_half: float      # half-extent of board perpendicular to row (m)
    board_row_half: float        # half-extent of board along row (m)
    n_det_targets: int = 0
    n_det_boards: int = 0
    fit_residual: float = 0.0
    warnings: list = dc_field(default_factory=list)


def _cluster_objects(obs_lists, merge_r=0.030, min_votes=1):
    """Merge detections across frames by XY proximity; return list of dicts with median geometry."""
    clusters = []
    for objs in obs_lists:
        for o in objs:
            xy = np.asarray(o.xy, dtype=float)
            placed = False
            for c in clusters:
                if np.linalg.norm(xy - c["xy_mean"]) < merge_r:
                    c["xys"].append(xy)
                    c["tops"].append(float(o.top))
                    c["lens"].append(float(o.length))
                    c["wids"].append(float(o.width))
                    c["areas"].append(float(o.area))
                    c["xy_mean"] = np.mean(c["xys"], axis=0)
                    placed = True
                    break
            if not placed:
                clusters.append({
                    "xys": [xy], "tops": [float(o.top)], "lens": [float(o.length)],
                    "wids": [float(o.width)], "areas": [float(o.area)], "xy_mean": xy.copy(),
                })
    out = []
    for c in clusters:
        if len(c["xys"]) < min_votes:
            continue
        out.append({
            "xy": np.median(c["xys"], axis=0),
            "top": float(np.median(c["tops"])),
            "length": float(np.median(c["lens"])),
            "width": float(np.median(c["wids"])),
            "area": float(np.median(c["areas"])),
            "votes": len(c["xys"]),
        })
    return out


def _detect_parts_in_frame(fr):
    """Detect candidate targets (low circular discs) and obstacle boards (tall pillars) from depth."""
    sc = pg.detect(fr, drop=("fragment",), tall=0.05)
    targs, boards = [], []
    for o in sc.objects:
        if o.xy[0] < -0.42 or o.xy[0] > 0.38 or abs(o.xy[1]) > 0.44:
            continue
        if 0.004 <= o.top <= 0.042 and 0.00035 <= o.area <= 0.0055:
            targs.append(o)
        elif 0.048 <= o.top <= 0.28 and 0.0004 <= o.area <= 0.018:
            boards.append(o)
    return targs, boards, sc


def fit_scene_layout(frames, ref_u=None) -> tuple[SceneLayout | None, list[str]]:
    """Fit alternating 1D lattice of targets and obstacle boards across one or more plus_geo Frames."""
    warn = []
    t_lists, b_lists = [], []
    for fr in frames:
        t, b, _ = _detect_parts_in_frame(fr)
        t_lists.append(t)
        b_lists.append(b)
    n_f = len(frames)
    # Require >= 2 votes when sampling many frames so transient stick/hand blobs are dropped.
    min_votes = 2 if n_f >= 4 else 1
    ct = _cluster_objects(t_lists, merge_r=0.028, min_votes=min_votes)
    cb = _cluster_objects(b_lists, merge_r=0.032, min_votes=min_votes)
    if not cb and min_votes > 1:
        cb = _cluster_objects(b_lists, merge_r=0.032, min_votes=1)
    if not ct and min_votes > 1:
        ct = _cluster_objects(t_lists, merge_r=0.028, min_votes=1)

    # Filter out obvious off-line outliers using RANSAC-style line consensus over boards (+ targets if few boards)
    pts_all = np.array([c["xy"] for c in (cb if len(cb) >= 2 else cb + ct)], dtype=float)
    if len(pts_all) < 2:
        return None, [f"too few layout detections: {len(ct)} targets, {len(cb)} boards"]

    # Find best line through pairs of points maximizing inliers within 0.022 m
    best_inliers, best_u, best_c = -1, None, None
    all_pts = np.array([c["xy"] for c in cb + ct], dtype=float)
    for i in range(len(pts_all)):
        for j in range(i + 1, len(pts_all)):
            v = pts_all[j] - pts_all[i]
            nv = float(np.linalg.norm(v))
            if nv < 0.05:
                continue
            u = v / nv
            perp = np.array([-u[1], u[0]])
            d = np.abs((all_pts - pts_all[i]) @ perp)
            nin = int(np.sum(d < 0.025))
            if nin > best_inliers:
                best_inliers, best_u, best_c = nin, u, pts_all[i]
    if best_u is None:
        return None, ["failed to fit board line"]

    perp0 = np.array([-best_u[1], best_u[0]])
    ct = [c for c in ct if abs(float((c["xy"] - best_c) @ perp0)) < 0.028]
    cb = [c for c in cb if abs(float((c["xy"] - best_c) @ perp0)) < 0.028]
    if len(cb) < 1:
        return None, ["no inlier obstacle boards"]

    # Refine line axis via SVD over all inliers
    inlier_pts = np.array([c["xy"] for c in cb + ct], dtype=float)
    center = inlier_pts.mean(axis=0)
    _, _, vt = np.linalg.svd(inlier_pts - center)
    u = vt[0]
    if ref_u is not None:
        if float(np.dot(u, ref_u)) < 0:
            u = -u
    else:
        # Canonical direction: +y (left-to-right in front view), tie-break +x
        if u[1] < -1e-4 or (abs(u[1]) <= 1e-4 and u[0] < 0):
            u = -u
    u = u / (np.linalg.norm(u) + 1e-12)
    perp = np.array([-u[1], u[0]])

    # Sort boards and targets along u
    cb.sort(key=lambda c: float((c["xy"] - center) @ u))
    ct.sort(key=lambda c: float((c["xy"] - center) @ u))

    # Estimate uniform lattice step from consecutive board spacings (and target spacings)
    spacings = []
    if len(cb) >= 2:
        bs = np.array([float((c["xy"] - center) @ u) for c in cb])
        spacings.extend(np.diff(bs).tolist())
    if len(ct) >= 2:
        ts = np.array([float((c["xy"] - center) @ u) for c in ct])
        spacings.extend(np.diff(ts).tolist())
    # Filter plausible spacing [0.08, 0.25] m (handles a single missing board if needed)
    good_sp = [s for s in spacings if 0.08 <= s <= 0.25]
    if not good_sp:
        good_sp = [s / 2.0 for s in spacings if 0.18 <= s <= 0.45]
    if not good_sp:
        return None, [f"implausible lattice spacings: {spacings}"]
    step = float(np.median(good_sp))

    # Reconstruct full contiguous alternating lattice from UNION of detected boards AND targets.
    # Anchor on the highest-voted/tallest board (or cb[0]); boards sit at integer k*step, targets at (k-0.5)*step.
    anchor_b = max(cb, key=lambda c: (c["votes"], c["top"]))
    b_anchor = anchor_b["xy"].copy()
    s_b0 = float((b_anchor - center) @ u)
    # Project anchor onto fitted line center + s*u so extrapolation stays strictly collinear
    p_b0 = center + s_b0 * u

    b_indices = [int(round((float((c["xy"] - center) @ u) - s_b0) / step)) for c in cb]
    t_indices = [int(round((float((c["xy"] - center) @ u) - (s_b0 - 0.5 * step)) / step)) for c in ct]

    idx_lo = min(b_indices + t_indices) if t_indices else min(b_indices)
    idx_hi = max([b + 1 for b in b_indices] + t_indices) if t_indices else max(b_indices) + 1
    if idx_hi - idx_lo > 12:
        # Guard against far outlier corrupting lattice span
        idx_lo = min(b_indices)
        idx_hi = max(b_indices) + 1
        warn.append("clamped outlier lattice span to boards")

    det_bxy = [c["xy"] for c in cb]
    det_txy = [c["xy"] for c in ct]
    residuals = []

    boards_xy = []
    for k in range(idx_lo, idx_hi):
        ib = p_b0 + k * step * u
        dists = [float(np.linalg.norm(d - ib)) for d in det_bxy]
        j = int(np.argmin(dists))
        if dists[j] < 0.030:
            boards_xy.append(det_bxy[j].copy())
            residuals.append(dists[j])
        else:
            boards_xy.append(ib.copy())
            warn.append(f"reconstructed occluded board {k - idx_lo}")
    boards_xy = np.array(boards_xy, dtype=float)

    targets_xy = []
    for k in range(idx_lo, idx_hi + 1):
        it = p_b0 + (k - 0.5) * step * u
        if det_txy:
            dists = [float(np.linalg.norm(d - it)) for d in det_txy]
            j = int(np.argmin(dists))
            if dists[j] < 0.030:
                targets_xy.append(det_txy[j].copy())
                residuals.append(dists[j])
                continue
        targets_xy.append(it.copy())
        warn.append(f"reconstructed occluded target {k - idx_lo}")
    targets_xy = np.array(targets_xy, dtype=float)

    # Also check line transverse residuals
    trans_err = [abs(float((p - center) @ perp)) for p in np.vstack([boards_xy, targets_xy])]
    fit_res = float(max(residuals + trans_err)) if (residuals or trans_err) else 0.0

    board_top = float(max(c["top"] for c in cb))
    board_trans_half = float(np.clip(0.5 * max(c["length"] for c in cb), 0.025, 0.075))
    board_row_half = float(np.clip(0.5 * max(c["width"] for c in cb), 0.012, 0.050))
    row_angle = _wrap_pi(math.atan2(float(u[1]), float(u[0])) - 0.5 * math.pi)

    return SceneLayout(
        targets=targets_xy,
        boards=boards_xy,
        u_line=u,
        row_angle=row_angle,
        step=step,
        board_top=board_top,
        board_trans_half=board_trans_half,
        board_row_half=board_row_half,
        n_det_targets=len(ct),
        n_det_boards=len(cb),
        fit_residual=fit_res,
        warnings=warn,
    ), warn


# -------------------------------------------------------------------------------------- tool geometry
@dataclass
class ToolProfile:
    dz_tip: float          # z_tip_measured - z_eef0 (positive when stick is shorter than nominal)
    z_eef_draw: float      # target eef z during drawing
    needs_yaw: bool        # True when panda_hand would be below board_top + margin at z_eef_draw
    z_spin: float          # eef z for board-clearing yaw unwind at cusps
    n_stick_pts: int = 0
    note: str = ""


def measure_tool_geometry(reset_pkt: dict, board_top: float) -> ToolProfile:
    """Measure drawing stick length offset from wrist depth at execution reset (home pose)."""
    eef0 = np.asarray(reset_pkt.get("eef"), dtype=float).reshape(-1)
    z_eef0 = float(eef0[2]) if eef0.size >= 3 and np.isfinite(eef0[2]) else 0.475

    # Original RoboMME starts already lowered at drawing height (z ~ 0.07): no wrist clearance to isolate stick
    if z_eef0 < 0.25:
        z_draw = float(np.clip(z_eef0, 0.015, 0.14))
        needs_yaw = (z_draw + HAND_BOTTOM_ABOVE_TCP) < (board_top + 0.018)
        z_spin = float(max(z_draw + 0.035, board_top - HAND_BOTTOM_ABOVE_TCP + 0.022))
        return ToolProfile(0.0, z_draw, needs_yaw, z_spin, 0, "started_low")

    wd = reset_pkt.get("wrist_depth")
    wE = reset_pkt.get("wrist_extrinsic")
    wK = reset_pkt.get("wrist_intrinsics")
    if wd is None or wE is None:
        z_draw = 0.070
        needs_yaw = (z_draw + HAND_BOTTOM_ABOVE_TCP) < (board_top + 0.018)
        z_spin = float(max(z_draw + 0.035, board_top - HAND_BOTTOM_ABOVE_TCP + 0.022))
        return ToolProfile(0.0, z_draw, needs_yaw, z_spin, 0, "no_wrist_depth_fallback")

    wd = np.asarray(wd, dtype=float).squeeze()
    wE = np.asarray(wE, dtype=float)
    wK = pg.K_DEFAULT if wK is None else np.asarray(wK, dtype=float)

    # Stick points are close to wrist camera (10..320 mm), well above table (~588 mm at home)
    mask = np.isfinite(wd) & (wd > 10.0) & (wd < 340.0)
    if not mask.any():
        z_draw = 0.070
        needs_yaw = (z_draw + HAND_BOTTOM_ABOVE_TCP) < (board_top + 0.018)
        z_spin = float(max(z_draw + 0.035, board_top - HAND_BOTTOM_ABOVE_TCP + 0.022))
        return ToolProfile(0.0, z_draw, needs_yaw, z_spin, 0, "no_close_wrist_pts")

    ys, xs = np.where(mask)
    ds = wd[ys, xs] / 1000.0
    fx, fy, cx, cy = wK[0, 0], wK[1, 1], wK[0, 2], wK[1, 2]
    Pc = np.stack([(xs - cx) * ds / fx, (ys - cy) * ds / fy, ds], axis=1)
    Pw = (Pc - wE[:3, 3]) @ wE[:3, :3]

    # Keep points within 6 cm of stick axis in XY and below hand mount
    ax_dist = np.linalg.norm(Pw[:, :2] - eef0[:2], axis=1)
    stick = Pw[(ax_dist < 0.06) & (Pw[:, 2] < z_eef0 + 0.095)]
    if len(stick) < 20:
        z_draw = 0.070
        needs_yaw = (z_draw + HAND_BOTTOM_ABOVE_TCP) < (board_top + 0.018)
        z_spin = float(max(z_draw + 0.035, board_top - HAND_BOTTOM_ABOVE_TCP + 0.022))
        return ToolProfile(0.0, z_draw, needs_yaw, z_spin, len(stick), "few_stick_pts")

    z_tip_e0 = float(np.median(np.sort(stick[:, 2])[:min(15, len(stick))]))
    dz_tip = z_tip_e0 - z_eef0
    if not (-0.10 <= dz_tip <= 0.095):
        z_draw = 0.070
        needs_yaw = (z_draw + HAND_BOTTOM_ABOVE_TCP) < (board_top + 0.018)
        z_spin = float(max(z_draw + 0.035, board_top - HAND_BOTTOM_ABOVE_TCP + 0.022))
        return ToolProfile(0.0, z_draw, needs_yaw, z_spin, len(stick), f"implausible_dz({dz_tip:+.3f})_fallback")
    # Nominal stick has dz_tip ~ +0.001 m; shortened sticks have dz_tip > +0.015 m; longer sticks dz_tip < -0.010 m
    z_tip_target = 0.078 if dz_tip > 0.015 else 0.070
    z_draw = float(np.clip(z_tip_target - dz_tip, 0.012, 0.16))
    needs_yaw = (z_draw + HAND_BOTTOM_ABOVE_TCP) < (board_top + 0.018)
    z_spin = float(max(z_draw + 0.035, board_top - HAND_BOTTOM_ABOVE_TCP + 0.022))
    return ToolProfile(dz_tip, z_draw, needs_yaw, z_spin, len(stick), "measured_wrist_depth")


# -------------------------------------------------------------------------------------- route extraction
@dataclass
class RouteHop:
    from_idx: int
    to_idx: int
    direction: str          # "clockwise" | "counterclockwise"
    mean_lat: float = 0.0
    peak_lat: float = 0.0
    t_start: int = 0
    t_end: int = 0
    uncertain: bool = False
    reason: str = ""


@dataclass
class ExtractedRoute:
    start_idx: int
    hops: list[RouteHop]
    source: str             # "video_eef" | "visual_fallback" | "model"
    uncertain_reasons: list[str] = dc_field(default_factory=list)


def _extract_route_from_eef(video_eef: np.ndarray, layout: SceneLayout) -> ExtractedRoute | None:
    if video_eef is None or len(video_eef) < 5:
        return None
    if not np.all(np.isfinite(video_eef[:, :3])):
        # Keep finite frames if only a few are NaN
        good = np.all(np.isfinite(video_eef[:, :3]), axis=1)
        if good.sum() < 5:
            return None
        video_eef = video_eef[good]

    # Check if EEF actually moved in XY
    xy_span = float(np.linalg.norm(video_eef[:, :2].max(axis=0) - video_eef[:, :2].min(axis=0)))
    if xy_span < 0.05:
        return None

    z_min = float(np.percentile(video_eef[:, 2], 15))
    low = np.where(video_eef[:, 2] < z_min + 0.030)[0]
    start_k = int(low[0]) if len(low) else 0

    targs = layout.targets
    touch_r = min(0.036, 0.30 * layout.step)

    # Track visits: record entry frame and closest frame for each target visit
    visits = []  # list of [target_idx, best_frame, best_dist]
    for k in range(start_k, len(video_eef)):
        dists = np.linalg.norm(targs - video_eef[k, :2], axis=1)
        j = int(np.argmin(dists))
        if dists[j] <= touch_r:
            if not visits or visits[-1][0] != j:
                visits.append([j, k, float(dists[j])])
            elif dists[j] < visits[-1][2]:
                visits[-1][1] = k
                visits[-1][2] = float(dists[j])

    if len(visits) < 2:
        return None

    # Expand any non-adjacent jump if the trajectory passed close to intermediate targets (e.g. downsampled video)
    expanded = [visits[0]]
    for v in visits[1:]:
        prev_j, prev_k, _ = expanded[-1]
        cur_j, cur_k, _ = v
        if abs(cur_j - prev_j) > 1 and cur_k > prev_k + 1:
            step_dir = 1 if cur_j > prev_j else -1
            seg_k0 = prev_k
            for mid_j in range(prev_j + step_dir, cur_j, step_dir):
                sub = video_eef[seg_k0:cur_k + 1, :2]
                if len(sub) == 0:
                    break
                md = np.linalg.norm(sub - targs[mid_j], axis=1)
                mi = int(np.argmin(md))
                if md[mi] < 0.055:
                    mk = seg_k0 + mi
                    expanded.append([mid_j, mk, float(md[mi])])
                    seg_k0 = mk
        expanded.append(v)

    hops, reasons = [], []
    for i in range(len(expanded) - 1):
        j0, k0, _ = expanded[i]
        j1, k1, _ = expanded[i + 1]
        seg = video_eef[k0:k1 + 1, :2]
        line_vec = targs[j1] - targs[j0]
        llen = float(np.linalg.norm(line_vec))
        if llen < 1e-5 or len(seg) < 2:
            hops.append(RouteHop(j0, j1, "clockwise", 0.0, 0.0, k0, k1, True, "degenerate_segment"))
            reasons.append(f"hop {i} ({j0}->{j1}) degenerate")
            continue
        rel = seg - targs[j0]
        cross = line_vec[0] * rel[:, 1] - line_vec[1] * rel[:, 0]
        norm_c = cross / llen
        mean_lat = float(norm_c.mean())
        peak_idx = int(np.argmax(np.abs(norm_c)))
        peak_lat = float(norm_c[peak_idx])
        direction = "clockwise" if mean_lat > 0 else "counterclockwise"
        unc, why = False, ""
        if abs(j1 - j0) != 1:
            unc, why = True, f"non_adjacent({j0}->{j1})"
        elif abs(mean_lat) < 0.015 or abs(peak_lat) < 0.035:
            unc, why = True, f"weak_lateral(mean={mean_lat:.3f},peak={peak_lat:.3f})"
        elif (mean_lat > 0) != (peak_lat > 0):
            unc, why = True, f"sign_flip(mean={mean_lat:.3f},peak={peak_lat:.3f})"
        if unc:
            reasons.append(f"hop {i}: {why}")
        hops.append(RouteHop(j0, j1, direction, mean_lat, peak_lat, k0, k1, unc, why))

    return ExtractedRoute(start_idx=expanded[0][0], hops=hops, source="video_eef", uncertain_reasons=reasons)


def _project_xy(xy: np.ndarray, z: float, ext: np.ndarray, K: np.ndarray) -> tuple[int, int]:
    p = np.array([xy[0], xy[1], z], dtype=float)
    pc = ext[:3, :3] @ p + ext[:3, 3]
    u = int(round(K[0, 0] * pc[0] / pc[2] + K[0, 2]))
    v = int(round(K[1, 1] * pc[1] / pc[2] + K[1, 2]))
    return u, v


def _extract_route_visual_fallback(video_rgb: np.ndarray, ext: np.ndarray, K: np.ndarray,
                                   layout: SceneLayout) -> ExtractedRoute | None:
    """Fallback route extractor using red target highlights + white trail in front RGB when EEF is unavailable."""
    if video_rgb is None or len(video_rgb) < 5:
        return None
    H, W = video_rgb.shape[1:3]
    t_uv = [_project_xy(t, 0.015, ext, K) for t in layout.targets]
    # Detect red highlight flashes relative to frame 0 (invariant to reddish wood-grain table)
    base_im = video_rgb[0].astype(np.int16)
    base_red = base_im[..., 0] - np.maximum(base_im[..., 1], base_im[..., 2])
    visits = []
    for k in range(len(video_rgb)):
        im = video_rgb[k].astype(np.int16)
        red = im[..., 0] - np.maximum(im[..., 1], im[..., 2])
        dred = red - base_red
        best_j, best_score = -1, 0.0
        for j, (u, v) in enumerate(t_uv):
            u0, u1 = max(0, u - 5), min(W, u + 6)
            v0, v1 = max(0, v - 5), min(H, v + 6)
            if u1 <= u0 or v1 <= v0:
                continue
            score = float(np.mean((dred[v0:v1, u0:u1] > 45) & (red[v0:v1, u0:u1] > 80)))
            if score > best_score:
                best_score, best_j = score, j
        if best_score > 0.20:
            if not visits or visits[-1][0] != best_j:
                visits.append([best_j, k, best_score])
    if len(visits) < 2:
        return None
    # Determine CW/CCW per hop by checking bright white trail pixels on front (+x) vs back (-x) side of board
    hops, reasons = [], []
    base_rgb = video_rgb[0].astype(np.int16)
    for i in range(len(visits) - 1):
        j0, k0, _ = visits[i]
        j1, k1, _ = visits[i + 1]
        if abs(j1 - j0) != 1:
            hops.append(RouteHop(j0, j1, "clockwise", 0.0, 0.0, k0, k1, True, "visual_non_adjacent"))
            reasons.append(f"visual hop {i} non_adjacent")
            continue
        t0, t1 = layout.targets[j0], layout.targets[j1]
        lv = t1 - t0
        du = lv / (np.linalg.norm(lv) + 1e-9)
        perp = np.array([-du[1], du[0]])
        mid = 0.5 * (t0 + t1)
        p_cw = _project_xy(mid + 0.085 * perp, 0.01, ext, K)
        p_ccw = _project_xy(mid - 0.085 * perp, 0.01, ext, K)
        cw_score, ccw_score = 0.0, 0.0
        for k in range(k0, min(len(video_rgb), k1 + 1), max(1, (k1 - k0) // 10)):
            im = video_rgb[k].astype(np.int16)
            diff = np.mean(np.abs(im - base_rgb), axis=-1)
            bright = (im[..., 0] > 180) & (im[..., 1] > 180) & (im[..., 2] > 180) & (diff > 35)
            for sc_name, (u, v) in (("cw", p_cw), ("ccw", p_ccw)):
                u0, u1 = max(0, u - 14), min(W, u + 15)
                v0, v1 = max(0, v - 14), min(H, v + 15)
                val = float(bright[v0:v1, u0:u1].sum())
                if sc_name == "cw":
                    cw_score += val
                else:
                    ccw_score += val
        direction = "clockwise" if cw_score >= ccw_score else "counterclockwise"
        margin = abs(cw_score - ccw_score) / (cw_score + ccw_score + 1e-6)
        unc = (cw_score + ccw_score < 6) or (margin < 0.25)
        why = f"visual_margin={margin:.2f}(cw={cw_score:.0f},ccw={ccw_score:.0f})"
        if unc:
            reasons.append(f"hop {i}: {why}")
        hops.append(RouteHop(j0, j1, direction, margin if direction == "clockwise" else -margin,
                             0.0, k0, k1, unc, why))
    return ExtractedRoute(start_idx=visits[0][0], hops=hops, source="visual_fallback", uncertain_reasons=reasons)


def _render_route_key_sheet(video_rgb: np.ndarray, layout: SceneLayout, ext: np.ndarray, K: np.ndarray,
                            route: ExtractedRoute | None, path: Path):
    """Render annotated key frames from the conditioning video with numbered targets 0..N-1 for VLM compile."""
    n = len(video_rgb)
    if n == 0:
        return
    picks = [0]
    if route and route.hops:
        for h in route.hops:
            picks.append(int(0.5 * (h.t_start + h.t_end)))
            picks.append(min(n - 1, h.t_end))
    else:
        picks = np.unique(np.linspace(0, n - 1, 12).round().astype(int)).tolist()
    picks = sorted(set(int(np.clip(i, 0, n - 1)) for i in picks))
    if len(picks) > 18:
        idx = np.linspace(0, len(picks) - 1, 18).round().astype(int)
        picks = [picks[i] for i in idx]
    t_uv = [_project_xy(t, 0.015, ext, K) for t in layout.targets]
    cols = min(6, len(picks))
    rows = (len(picks) + cols - 1) // cols
    h_im, w_im = video_rgb[0].shape[:2]
    canvas = Image.new("RGB", (cols * w_im, rows * h_im), "black")
    for idx_i, f_i in enumerate(picks):
        im = Image.fromarray(video_rgb[f_i].copy())
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, 72, 15], fill=(0, 0, 0))
        d.text((3, 2), f"frame {f_i}", fill=(255, 255, 0))
        for j, (u, v) in enumerate(t_uv):
            d.ellipse([u - 7, v - 7, u + 7, v + 7], outline=(0, 255, 255), width=2)
            d.text((u - 3, v - 18), str(j), fill=(0, 255, 255))
        canvas.paste(im, ((idx_i % cols) * w_im, (idx_i // cols) * h_im))
    canvas.save(path)


# -------------------------------------------------------------------------------------- premises
class BoardsStillThere(Premise):
    """Premise: unoccluded obstacle boards stay near their fitted execution positions."""
    name = "boards_still_there"
    cost = 0
    stale_after = 60

    def __init__(self, layout: SceneLayout, check_every: int = 4, shift_tol: float = 0.032):
        self.layout = layout
        self.check_every = check_every
        self.shift_tol = shift_tol
        self._last_check = -999
        self._last_res = Check(OK, "init")

    def check(self, o, step):
        if step - self._last_check < self.check_every:
            return self._last_res
        self._last_check = step
        fr = pg.frame_from_obs(o, "front")
        _, boards, _ = _detect_parts_in_frame(fr)
        if not boards:
            self._last_res = Check(UNKNOWN, "no boards visible")
            return self._last_res
        # Occlusion-safe check: a missing board under the robot forearm/wrist is occluded (UNKNOWN),
        # NOT shifted! Only flag BROKEN if detected boards away from the arm appear at NEW positions
        # (> shift_tol from every expected board), indicating the board layout actually moved.
        exp_xy = self.layout.boards
        matched, displaced = 0, []
        for b in boards:
            bxy = np.asarray(b.xy, dtype=float)
            # Ignore robot-adjacent fragments near TCP or along arm line from base (-0.615, 0) to TCP
            if np.linalg.norm(bxy - o.p[:2]) < 0.085:
                continue
            d_min = float(np.linalg.norm(exp_xy - bxy, axis=1).min())
            if d_min <= self.shift_tol:
                matched += 1
            else:
                displaced.append((np.round(bxy, 3).tolist(), round(d_min, 3)))
        if displaced and (len(displaced) >= 2 or (matched == 0 and len(displaced) >= 1)):
            self._last_res = Check(BROKEN, f"boards displaced: {displaced[:3]}")
        elif matched == 0:
            self._last_res = Check(UNKNOWN, "no unoccluded expected boards matched")
        else:
            self._last_res = Check(OK, f"{matched} boards verified")
        return self._last_res

    def resolve(self, window):
        frames = [pg.frame_from_obs(o, "front") for _, o in window.frames[-6:]]
        new_layout, warn = fit_scene_layout(frames, ref_u=self.layout.u_line)
        if (new_layout is not None
                and len(new_layout.boards) == len(self.layout.boards)
                and new_layout.fit_residual < 0.025):
            return Resolution(True, new_layout, f"refit_layout(res={new_layout.fit_residual:.3f})")
        return None

    def best_guess(self, window):
        return Resolution(True, self.layout, "best_guess:keep_layout")


class StrokeProgress(Premise):
    """Premise: the tool tip makes steady progress toward the active stage goal (not stuck on an obstacle)."""
    name = "stroke_progress"
    cost = 0
    stale_after = None

    def __init__(self, field_ref, stall_steps: int = 24):
        self.field_ref = field_ref
        self.stall_steps = stall_steps
        self._stage_key = None
        self._best_metric = 1e9
        self._since_improve = 0

    def reset_timer(self):
        self._stage_key = None
        self._best_metric = 1e9
        self._since_improve = 0

    def check(self, o, step):
        if self.field_ref.monitor.hold:
            return Check(OK, "holding")
        st = self.field_ref.stage()
        meta = self.field_ref._stage_meta[min(self.field_ref.k, len(self.field_ref._stage_meta) - 1)]
        if meta.get("kind") in ("done", "dwell"):
            return Check(OK, meta.get("kind"))
        key = (self.field_ref.k, st.name)
        pos_err = float(np.linalg.norm(o.p - st.goal))
        ang_err = 0.0
        if st.quat is not None:
            q_cur = self.field_ref.ctx.episode.kin.fk_pose(o.q)[1]
            ang_err = quat_angle(q_cur, st.quat)
        metric = pos_err + 0.05 * ang_err
        if key != self._stage_key:
            self._stage_key = key
            self._best_metric = metric
            self._since_improve = 0
            return Check(OK, "new stage")
        if metric < self._best_metric - 0.004:
            self._best_metric = metric
            self._since_improve = 0
            return Check(OK, "progressing")
        self._since_improve += 1
        if self._since_improve >= self.stall_steps:
            return Check(BROKEN, f"stalled {self._since_improve} steps on {st.name} (err={pos_err:.3f}m,{math.degrees(ang_err):.1f}deg)")
        return Check(OK, f"dwell {self._since_improve}")

    def resolve(self, window):
        act = self.field_ref.retry.fail(
            f"hop_{self.field_ref.current_hop_idx()}",
            approach=self.field_ref.current_approach,
            why="stroke stalled",
        )
        nxt = self.field_ref.retry.next_approach(
            f"hop_{self.field_ref.current_hop_idx()}",
            ["nominal", "widen_arc", "enable_yaw_and_lift", "wide_high_spin"],
        )
        if nxt is not None and act != "give_up":
            self.reset_timer()
            return Resolution(True, {"approach": nxt, "action": act}, f"retry_approach:{nxt}")
        return None

    def best_guess(self, window):
        self.reset_timer()
        return Resolution(True, {"approach": "skip_waypoint", "action": "best_guess"}, "best_guess:advance_wp")


# -------------------------------------------------------------------------------------- RouteStick Field
class RouteStickField:
    """Channel-potential stage machine for RouteStick with adaptive tool clearance and premises."""

    def __init__(self, ctx, exec_layout: SceneLayout, tool: ToolProfile, route: ExtractedRoute,
                 ladder: pr.FallbackLadder, compile_meta: dict):
        self.ctx = ctx
        self.log = ctx.log
        self.layout = exec_layout
        self.tool = tool
        self.route = route
        self.ladder = ladder
        self.compile_meta = compile_meta
        self.retry = pr.FailureCounter(reperceive_after=2, give_up_after=4, log=ctx.log)
        self.current_approach = "nominal"
        self.extra_apex = 0.0
        self.force_yaw = False
        self.extra_spin_z = 0.0
        self.home_quat = ctx.episode.home_quat.copy()

        self.k = 0
        self._changed = True
        self._stage_steps = 0
        self._dwell_on_target = 0
        self._dwell_on_target = 0
        self._seen_grey_for_target = {}
        self._stages: list[Stage] = []
        self._stage_meta: list[dict] = []
        ext0 = np.asarray(ctx.reset["extrinsic"], dtype=float)
        K0 = ctx.reset.get("intrinsics")
        self._ext0 = ext0
        self._K0 = pg.K_DEFAULT if K0 is None else np.asarray(K0, dtype=float)
        self._target_uv = [_project_xy(t, 0.015, self._ext0, self._K0) for t in self.layout.targets]

        self.boards_premise = BoardsStillThere(self.layout)
        self.progress_premise = StrokeProgress(self, stall_steps=26)
        self.monitor = PremiseMonitor(
            [self.boards_premise, self.progress_premise],
            step_limit=ctx.step_limit,
            reserve=int(ctx.opts.get("reserve_steps", 160)),
            rebuild=self._rebuild,
            on_resolved=self._resolved,
            log=ctx.log,
            trace=ctx.trace,
        )
        self._build_all_stages(start_hop=0, cur_p=ctx.episode.obs.p, cur_q=ctx.episode.obs.q)

    def current_hop_idx(self) -> int:
        if 0 <= self.k < len(self._stage_meta):
            return int(self._stage_meta[self.k].get("hop", 0))
        return max(0, len(self.route.hops) - 1)

    def _fresh_bumps(self, allowed_targets: set[int]) -> list[Bump]:
        """Build a FRESH list of Bump objects per stage (never share Bump instances across stages!)."""
        bumps = []
        # Bound bump half-axes relative to lattice spacing so 2.5*r_board <= 0.375*step < 0.5*step:
        # every board core is guarded while neighboring targets always have phi == 0 (no spurious detours).
        r_board = float(min(0.020, 0.15 * self.layout.step))
        r_targ = float(min(0.024, 0.18 * self.layout.step))
        hz_board = 0.5 * self.layout.board_top + 0.015
        for bi, bxy in enumerate(self.layout.boards):
            bumps.append(Bump(
                name=f"board_{bi}",
                centre=np.array([bxy[0], bxy[1], 0.5 * self.layout.board_top], dtype=float),
                half=np.array([r_board, r_board, hz_board], dtype=float),
                weight=1.2,
            ))
        for ti, txy in enumerate(self.layout.targets):
            if ti in allowed_targets:
                continue
            bumps.append(Bump(
                name=f"target_{ti}",
                centre=np.array([txy[0], txy[1], 0.035], dtype=float),
                half=np.array([r_targ, r_targ, 0.080], dtype=float),
                weight=1.0,
            ))
        return bumps

    def _arc_pts_and_yaws(self, j0: int, j1: int, direction: str, needs_yaw: bool = False):
        """Elliptical arc around the board between targets j0 and j1 with tangent-aligned wrist yaws.

        Using an ellipse (semi-axes a = half target spacing, b = lateral clearance) and its outward
        normal aligns the wide panda_hand Y-axis strictly tangent to the curve, perpendicular to the
        board row at both endpoints. Choosing the {0, pi} symmetry branch closest to layout.row_angle
        keeps joint 7 centered on both front and back arcs, and identical (reversed) on same-side
        backtracks so consecutive opposing hops reverse without a cusp or board contact.
        """
        t0 = self.layout.targets[j0]
        t1 = self.layout.targets[j1]
        mid = 0.5 * (t0 + t1)
        a_semi = 0.5 * float(np.linalg.norm(t1 - t0)) + 1e-9
        du = (t1 - t0) / (2.0 * a_semi)
        perp = np.array([-du[1], du[0]])
        out_dir = (1.0 if direction == "clockwise" else -1.0) * perp
        if needs_yaw:
            r_perp = max(0.114, self.layout.board_trans_half + 0.074) + self.extra_apex
            n_seg = 14
        else:
            r_perp = max(0.095, self.layout.board_trans_half + 0.055) + self.extra_apex
            n_seg = 6
        thetas = np.linspace(math.pi, 0.0, n_seg + 1)
        pts = np.array([mid + a_semi * math.cos(th) * du + r_perp * math.sin(th) * out_dir for th in thetas])
        nrm = np.array([r_perp * math.cos(th) * du + a_semi * math.sin(th) * out_dir for th in thetas])
        raw_yaws = np.arctan2(nrm[:, 1], nrm[:, 0])
        mid_i = len(thetas) // 2
        cand0 = _wrap_near(float(raw_yaws[mid_i]), self.layout.row_angle)
        cand1 = _wrap_near(float(raw_yaws[mid_i]) + math.pi, self.layout.row_angle)
        if abs(cand1 - self.layout.row_angle) < abs(cand0 - self.layout.row_angle):
            raw_yaws = raw_yaws + math.pi
        yaws = np.zeros_like(raw_yaws)
        yaws[mid_i] = _wrap_near(float(raw_yaws[mid_i]), self.layout.row_angle)
        for i in range(mid_i + 1, len(thetas)):
            yaws[i] = _wrap_near(float(raw_yaws[i]), float(yaws[i - 1]))
        for i in range(mid_i - 1, -1, -1):
            yaws[i] = _wrap_near(float(raw_yaws[i]), float(yaws[i + 1]))
        return pts, yaws

    def _target_is_red(self, o, tidx: int) -> bool:
        # Measured red target highlight separation: wood grain max(R-max(G,B)) <= 117, red bullseye > 130
        if o.wrist is not None:
            wr = np.asarray(o.wrist, dtype=np.int16)[50:240, 40:216]
            wred = wr[..., 0] - np.maximum(wr[..., 1], wr[..., 2])
            if int((wred > 130).sum()) >= 35:
                return True
        if o.rgb is not None and 0 <= tidx < len(self._target_uv):
            u, v = self._target_uv[tidx]
            H, W = o.rgb.shape[:2]
            u0, u1 = max(0, u - 5), min(W, u + 6)
            v0, v1 = max(0, v - 5), min(H, v + 6)
            if u1 > u0 and v1 > v0:
                fr = np.asarray(o.rgb[v0:v1, u0:u1], dtype=np.int16)
                fred = fr[..., 0] - np.maximum(fr[..., 1], fr[..., 2])
                if int((fred > 130).sum()) >= 6:
                    return True
        return False

    def _append_dwell(self, stages, metas, t_xy, tidx, z_draw, z_transit, floor_z, q_hold, h_idx, allowed, label):
        g = np.array([t_xy[0], t_xy[1], z_draw], dtype=float)
        stages.append(Stage(
            label, g, [0.006, 0.006, 0.005], Workspace(g, 0.0, 0.0),
            self._fresh_bumps(allowed),
            prompt="hold stick on target", gripper=-1.0, transit_z=z_transit, floor_z=floor_z,
            quat=q_hold, quat_tol=0.16, rot_step=math.radians(4.2), max_step=0.006,
        ))
        metas.append({
            "hop": h_idx, "kind": "dwell", "target_idx": int(tidx),
            "tol": 0.010, "z_tol": 0.008, "check_quat": False,
        })

    def _build_all_stages(self, start_hop: int, cur_p: np.ndarray, cur_q: np.ndarray):
        stages, metas = [], []
        needs_yaw = self.tool.needs_yaw or self.force_yaw
        z_draw = self.tool.z_eef_draw
        z_spin = self.tool.z_spin + self.extra_spin_z
        z_transit = max(self.layout.board_top + 0.05, z_spin + 0.04, 0.18)
        floor_z = min(0.010, z_draw - 0.002)

        # Determine initial yaw for start_hop
        hops = self.route.hops[start_hop:]
        if not hops:
            g = np.array([cur_p[0], cur_p[1], z_draw], dtype=float)
            stages.append(Stage("done", g, [0.02, 0.02, 0.02], Workspace(g, 0.0, 0.0), [],
                                prompt=self.ctx.instruction, gripper=-1.0, floor_z=floor_z))
            metas.append({"hop": start_hop, "kind": "done", "tol": 0.02})
            self._stages, self._stage_meta, self.k, self._changed = stages, metas, 0, True
            return

        first_hop = hops[0]
        _, first_yaws = self._arc_pts_and_yaws(first_hop.from_idx, first_hop.to_idx, first_hop.direction, needs_yaw=needs_yaw)
        yaw_init = float(first_yaws[0]) if needs_yaw else 0.0
        q_init = quat_for_yaw(yaw_init, self.home_quat) if needs_yaw else self.home_quat.copy()

        t_start = self.layout.targets[first_hop.from_idx]
        # If robot is above drawing height (Plus starts at home z=0.475) or far from start target, approach safely
        if float(cur_p[2]) > z_draw + 0.035 or float(np.linalg.norm(cur_p[:2] - t_start)) > 0.045:
            g_hi = np.array([t_start[0], t_start[1], z_transit], dtype=float)
            stages.append(Stage(
                "approach_start_high", g_hi, [0.02, 0.02, 0.02], Workspace(g_hi, 0.0, 0.0),
                self._fresh_bumps({first_hop.from_idx}),
                prompt="move to the starting target", gripper=-1.0, transit_z=z_transit, floor_z=floor_z,
                quat=q_init, quat_tol=0.18 if needs_yaw else 0.25,
                rot_step=math.radians(4.2), min_drop_frac=0.30, max_step=0.010,
            ))
            metas.append({"hop": start_hop, "kind": "approach_high", "target_idx": int(first_hop.from_idx), "tol": 0.020, "check_quat": needs_yaw})

            g_lo = np.array([t_start[0], t_start[1], z_draw], dtype=float)
            stages.append(Stage(
                "descend_start", g_lo, [0.015, 0.015, 0.010], Workspace(g_lo, 0.0, 0.0),
                self._fresh_bumps({first_hop.from_idx}),
                prompt="move to the starting target", gripper=-1.0, transit_z=z_transit, floor_z=floor_z,
                quat=q_init, quat_tol=0.12 if needs_yaw else 0.25,
                rot_step=math.radians(4.2), min_drop_frac=0.30, max_step=0.008,
            ))
            metas.append({"hop": start_hop, "kind": "descend_start", "target_idx": int(first_hop.from_idx), "tol": 0.009, "z_tol": 0.006, "check_quat": needs_yaw})
            self._append_dwell(stages, metas, t_start, first_hop.from_idx, z_draw, z_transit, floor_z,
                               q_init, start_hop, {first_hop.from_idx}, f"dwell_start_t{first_hop.from_idx}")
            prev_yaw = yaw_init
        else:
            # Already low at start target (e.g., original RoboMME)
            prev_yaw = 0.0
            if needs_yaw and abs(yaw_init - prev_yaw) > 0.45:
                self._append_lift_spin(stages, metas, t_start, z_draw, z_spin, z_transit, floor_z,
                                       prev_yaw, yaw_init, start_hop, {first_hop.from_idx})
                prev_yaw = yaw_init

        for h_off, hop in enumerate(hops):
            h_idx = start_hop + h_off
            pts, yaws = self._arc_pts_and_yaws(hop.from_idx, hop.to_idx, hop.direction, needs_yaw=needs_yaw)
            t0 = self.layout.targets[hop.from_idx]
            side_word = "left" if self.layout.targets[hop.to_idx][1] > t0[1] else "right"
            prompt = f"move to the nearest {side_word} target by circling around the stick {hop.direction}"
            allowed = {hop.from_idx, hop.to_idx}

            if needs_yaw:
                yaw_need = float(yaws[0])
                if abs(yaw_need - prev_yaw) > 0.45:
                    self._append_lift_spin(stages, metas, t0, z_draw, z_spin, z_transit, floor_z,
                                           prev_yaw, yaw_need, h_idx, allowed)
                prev_yaw = float(yaws[-1])

            step_cap = 0.0055 if needs_yaw else 0.0075
            for wi in range(1, len(pts)):
                g = np.array([pts[wi, 0], pts[wi, 1], z_draw], dtype=float)
                is_end = (wi == len(pts) - 1)
                q_wp = quat_for_yaw(float(yaws[wi]), self.home_quat) if needs_yaw else self.home_quat.copy()
                if needs_yaw:
                    seg_len = float(np.linalg.norm(pts[wi] - pts[wi - 1]))
                    seg_dy = abs(float(yaws[wi] - yaws[wi - 1]))
                    est_steps = max(1.0, seg_len / step_cap)
                    seg_rstep = float(np.clip(seg_dy / est_steps * 1.08, math.radians(1.5), math.radians(5.0)))
                else:
                    seg_rstep = math.radians(4.2)
                stages.append(Stage(
                    f"hop{h_idx}_{hop.from_idx}to{hop.to_idx}_{hop.direction[:3]}_w{wi}",
                    g, [0.015, 0.015, 0.010], Workspace(g, 0.0, 0.0),
                    self._fresh_bumps(allowed),
                    prompt=prompt, gripper=-1.0, transit_z=z_transit, floor_z=floor_z,
                    quat=q_wp, quat_tol=0.16 if needs_yaw else 0.25,
                    rot_step=seg_rstep, min_drop_frac=0.30, max_step=step_cap,
                ))
                metas.append({
                    "hop": h_idx,
                    "kind": "target" if is_end else "arc",
                    "target_idx": int(hop.to_idx),
                    "tol": 0.009 if is_end else (0.008 if needs_yaw else 0.018),
                    "z_tol": 0.008 if is_end else (0.010 if needs_yaw else 0.014),
                    "check_quat": needs_yaw,
                    "ang_tol": 0.14 if is_end else 0.16,
                })
                if is_end:
                    self._append_dwell(stages, metas, self.layout.targets[hop.to_idx], hop.to_idx,
                                       z_draw, z_transit, floor_z, q_wp, h_idx, allowed,
                                       f"hop{h_idx}_dwell_t{hop.to_idx}")

        # Hold final target cleanly until simulator terminates
        t_last = self.layout.targets[hops[-1].to_idx]
        g_fin = np.array([t_last[0], t_last[1], z_draw], dtype=float)
        q_fin = quat_for_yaw(prev_yaw, self.home_quat) if needs_yaw else self.home_quat.copy()
        stages.append(Stage(
            "finish_hold", g_fin, [0.015, 0.015, 0.010], Workspace(g_fin, 0.0, 0.0),
            self._fresh_bumps({hops[-1].to_idx}),
            prompt=self.ctx.instruction, gripper=-1.0, transit_z=z_transit, floor_z=floor_z,
            quat=q_fin, quat_tol=0.20, rot_step=math.radians(4.0), max_step=0.005,
        ))
        metas.append({"hop": len(self.route.hops) - 1, "kind": "done", "tol": 0.005, "check_quat": False})

        self._stages = stages
        self._stage_meta = metas
        self.k = 0
        self._changed = True
        self._stage_steps = 0

    def _append_lift_spin(self, stages, metas, t_xy, z_draw, z_spin, z_transit, floor_z,
                          yaw_from, yaw_to, h_idx, allowed):
        """Board-clearing lift + two-step yaw unwind through row_angle + lower back to z_draw."""
        g_up = np.array([t_xy[0], t_xy[1], z_spin], dtype=float)
        q_from = quat_for_yaw(yaw_from, self.home_quat)
        stages.append(Stage(
            f"hop{h_idx}_lift_spin", g_up, [0.015, 0.015, 0.010], Workspace(g_up, 0.0, 0.0),
            self._fresh_bumps(allowed),
            prompt="lift stick above obstacle", gripper=-1.0, transit_z=z_transit, floor_z=floor_z,
            quat=q_from, quat_tol=0.18, rot_step=math.radians(4.2), min_drop_frac=0.30, max_step=0.008,
        ))
        metas.append({"hop": h_idx, "kind": "lift_spin", "tol": 0.010, "z_tol": 0.008, "check_quat": False})

        # Two-step unwind passing midway between yaw_from and yaw_to (guaranteed to stay inside joint 7 limits)
        yaw_mid = 0.5 * (yaw_from + yaw_to)
        for s_i, y_tgt in enumerate((yaw_mid, yaw_to), start=1):
            q_tgt = quat_for_yaw(y_tgt, self.home_quat)
            stages.append(Stage(
                f"hop{h_idx}_spin_{s_i}", g_up, [0.015, 0.015, 0.010], Workspace(g_up, 0.0, 0.0),
                self._fresh_bumps(allowed),
                prompt="rotate stick orientation", gripper=-1.0, transit_z=z_transit, floor_z=floor_z,
                quat=q_tgt, quat_tol=0.07, rot_step=math.radians(5.0), min_drop_frac=0.30, max_step=0.005,
            ))
            metas.append({"hop": h_idx, "kind": "spin", "tol": 0.018, "z_tol": 0.015, "check_quat": True, "ang_tol": 0.09})

        g_dn = np.array([t_xy[0], t_xy[1], z_draw], dtype=float)
        q_to = quat_for_yaw(yaw_to, self.home_quat)
        stages.append(Stage(
            f"hop{h_idx}_lower_spin", g_dn, [0.015, 0.015, 0.010], Workspace(g_dn, 0.0, 0.0),
            self._fresh_bumps(allowed),
            prompt="lower stick to target", gripper=-1.0, transit_z=z_transit, floor_z=floor_z,
            quat=q_to, quat_tol=0.14, rot_step=math.radians(4.2), min_drop_frac=0.30, max_step=0.008,
        ))
        metas.append({"hop": h_idx, "kind": "lower_spin", "tol": 0.010, "z_tol": 0.008, "check_quat": False})

    # ---- premise resolution
    def _rebuild(self, window, info):
        if _variant() == "no_model" or "boards_still_there" not in (info.get("broken") or ()):
            return None
        why_r, brk, rdg = info.get("reason"), info.get("broken"), info.get("why")
        text = (f"Why: {why_r}; broken: {brk}; readings: {rdg}\n"
                f"Expected {len(self.layout.targets)} targets and {len(self.layout.boards)} boards.\n")
        ans, regions = self.ctx.rebuild(window.frames, text)
        if not ans or ans.get("confident") is False:
            return None
        reg_map = {r["id"]: r for r in regions}
        t_ids = ans.get("target_regions") or []
        b_ids = ans.get("board_regions") or []
        if len(b_ids) == len(self.layout.boards) and all(i in reg_map for i in b_ids):
            b_xy = np.array([reg_map[i]["centre"][:2] for i in b_ids], dtype=float)
            u = b_xy[-1] - b_xy[0]
            u = u / (np.linalg.norm(u) + 1e-12)
            if float(np.dot(u, self.layout.u_line)) < 0:
                u = -u
                b_xy = b_xy[::-1]
            step = float(np.median(np.linalg.norm(np.diff(b_xy, axis=0), axis=1))) if len(b_xy) > 1 else self.layout.step
            if len(t_ids) == len(self.layout.targets) and all(i in reg_map for i in t_ids):
                t_xy = np.array([reg_map[i]["centre"][:2] for i in t_ids], dtype=float)
            else:
                t_xy = np.array([b_xy[0] - 0.5 * step * u]
                                + [0.5 * (b_xy[i] + b_xy[i + 1]) for i in range(len(b_xy) - 1)]
                                + [b_xy[-1] + 0.5 * step * u], dtype=float)
            nl = SceneLayout(
                targets=t_xy, boards=b_xy, u_line=u,
                row_angle=_wrap_pi(math.atan2(float(u[1]), float(u[0])) - 0.5 * math.pi),
                step=step, board_top=self.layout.board_top,
                board_trans_half=self.layout.board_trans_half,
                board_row_half=self.layout.board_row_half,
                n_det_targets=len(t_xy), n_det_boards=len(b_xy), fit_residual=0.0,
            )
            return Resolution(True, nl, "model_rebuild_layout")
        return None

    def _resolved(self, name: str, r: Resolution):
        if name == "boards_still_there" and isinstance(r.value, SceneLayout):
            self.layout = r.value
            self.boards_premise.layout = r.value
            self._target_uv = [_project_xy(t, 0.015, self._ext0, self._K0) for t in self.layout.targets]
            cur_hop = self.current_hop_idx()
            self._build_all_stages(cur_hop, self.ctx.episode.obs.p, self.ctx.episode.obs.q)
            self.progress_premise.reset_timer()
            self.log(f"[rs] layout updated via {r.how}; rebuilt from hop {cur_hop}")
        elif name == "stroke_progress" and isinstance(r.value, dict):
            app = r.value.get("approach")
            if app == "skip_waypoint":
                if self.k + 1 < len(self._stages):
                    self.k += 1
                    self._changed = True
                    self._stage_steps = 0
                return
            self.current_approach = app
            if app == "widen_arc":
                self.extra_apex = max(self.extra_apex, 0.025)
            elif app == "enable_yaw_and_lift":
                self.force_yaw = True
                self.extra_apex = max(self.extra_apex, 0.025)
                self.extra_spin_z = max(self.extra_spin_z, 0.015)
            elif app == "wide_high_spin":
                self.force_yaw = True
                self.extra_apex = max(self.extra_apex, 0.045)
                self.extra_spin_z = max(self.extra_spin_z, 0.025)
            cur_hop = self.current_hop_idx()
            self._build_all_stages(cur_hop, self.ctx.episode.obs.p, self.ctx.episode.obs.q)
            self.log(f"[rs] retry approach -> {app} from hop {cur_hop}")

    # ---- runtime interface
    def stage(self) -> Stage:
        return self._stages[min(self.k, len(self._stages) - 1)]

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def gripper(self, o, g: float) -> float:
        return -1.0

    def update(self, o) -> list[str]:
        ev = []
        self._stage_steps += 1
        self.monitor.update(o, o.step)
        if self.monitor.hold:
            return ev
        st = self.stage()
        meta = self._stage_meta[min(self.k, len(self._stage_meta) - 1)]
        if meta["kind"] == "done":
            return ev

        pos_err = float(np.linalg.norm(o.p[:2] - st.goal[:2]))
        z_err = abs(float(o.p[2] - st.goal[2]))
        z_tol = float(meta.get("z_tol", 0.020))

        # Track whether upcoming target was non-red before we reached it (prevents stale red glow false-exits)
        tidx = meta.get("target_idx")
        if tidx is not None and meta["kind"] != "dwell":
            t_xy = self.layout.targets[tidx]
            if float(np.linalg.norm(o.p[:2] - t_xy)) > 0.045 or float(o.p[2]) > self.tool.z_eef_draw + 0.03:
                if not self._target_is_red(o, tidx):
                    self._seen_grey_for_target[(meta["hop"], tidx)] = True

        if meta["kind"] == "dwell":
            if pos_err <= meta["tol"] and z_err <= z_tol:
                self._dwell_on_target += 1
            seen_grey = self._seen_grey_for_target.get((meta["hop"], tidx), False)
            # Early exit once confirmed red flash (after >=3 centered steps), else dwell full 18 steps (0.9s)
            red_ok = (self._dwell_on_target >= 3 and seen_grey and self._target_is_red(o, tidx))
            reached = (self._dwell_on_target >= 18) or red_ok
            stage_cap = 36
            why_ok = f"red_confirmed({self._dwell_on_target})" if red_ok else f"dwelled({self._dwell_on_target})"
        else:
            ang_ok = True
            if meta.get("check_quat") and st.quat is not None:
                q_cur = self.ctx.episode.kin.fk_pose(o.q)[1]
                ang_ok = quat_angle(q_cur, st.quat) < float(meta.get("ang_tol", 0.14))
            reached = (pos_err <= meta["tol"] and z_err <= z_tol and ang_ok)
            stage_cap = 110 if meta["kind"] in ("approach_high", "spin") else 75
            why_ok = "reached"

        if reached or self._stage_steps >= stage_cap:
            why = why_ok if reached else f"cap({self._stage_steps})"
            if self.k + 1 < len(self._stages):
                prev_name = st.name
                self.k += 1
                self._changed = True
                self._stage_steps = 0
                self._dwell_on_target = 0
                ev.append(f"{prev_name} {why} -> {self.stage().name}")
        return ev

    def ledger(self) -> dict:
        return {
            "stage": self.stage().name,
            "stage_idx": self.k,
            "n_stages": len(self._stages),
            "route_source": self.route.source,
            "n_hops": len(self.route.hops),
            "tool": {
                "dz_tip": round(self.tool.dz_tip, 4),
                "z_eef_draw": round(self.tool.z_eef_draw, 4),
                "needs_yaw": self.tool.needs_yaw or self.force_yaw,
                "z_spin": round(self.tool.z_spin + self.extra_spin_z, 4),
                "note": self.tool.note,
            },
            "layout": {
                "n_targets": len(self.layout.targets),
                "n_boards": len(self.layout.boards),
                "step": round(self.layout.step, 4),
                "board_top": round(self.layout.board_top, 4),
                "row_angle_deg": round(math.degrees(self.layout.row_angle), 2),
            },
            "compile": self.compile_meta,
            "ladder": self.ladder.counts(),
            "retry": self.retry.summary(),
            "premises": self.monitor.ledger(),
        }


# -------------------------------------------------------------------------------------- build_plus
def _load_demo_npz(dump: Path):
    p = dump / "demo.npz"
    if not p.exists():
        return None
    return np.load(p)


def build_plus(ctx):
    """Build RouteStickField from conditioning video + first execution observation."""
    log = ctx.log
    variant = _variant()
    ladder = pr.FallbackLadder(log=log)
    demo = _load_demo_npz(ctx.dump)
    ext0 = np.asarray(ctx.reset["extrinsic"], dtype=float)
    K0 = ctx.reset.get("intrinsics")
    K0 = pg.K_DEFAULT if K0 is None else np.asarray(K0, dtype=float)

    # 1. Fit VIDEO layout across multiple frames of conditioning video
    vid_rgb = demo["rgb"][:-1] if demo is not None and len(demo["rgb"]) > 1 else np.empty((0,))
    vid_dep = demo["depth"][:-1] if demo is not None and len(demo["depth"]) > 1 else np.empty((0,))
    vid_eef = demo["eef"][:-1] if demo is not None and len(demo["eef"]) > 1 else np.empty((0,))
    vid_jnt = demo["joints"][:-1] if demo is not None and len(demo["joints"]) > 1 else np.empty((0,))

    n_vid = len(vid_rgb)
    sample_idx = np.unique(np.linspace(0, max(0, n_vid - 1), min(10, max(1, n_vid))).round().astype(int)).tolist()
    vid_frames = [
        pg.Frame(
            rgb=vid_rgb[i], depth=vid_dep[i], extrinsic=ext0, K=K0,
            q=vid_jnt[i] if len(vid_jnt) > i else None,
            eef=vid_eef[i] if len(vid_eef) > i else None,
            cam="front", step=int(i),
        )
        for i in sample_idx if n_vid > 0
    ]
    vid_layout, vid_warn = fit_scene_layout(vid_frames) if vid_frames else (None, ["empty video"])

    # 2. Fit EXEC layout from first execution frame
    e0_frame = pg.frame_from_obs(ctx.episode.obs, "front")
    exec_layout, exec_warn = fit_scene_layout([e0_frame], ref_u=vid_layout.u_line if vid_layout else None)
    if (vid_layout is not None and exec_layout is not None
            and len(exec_layout.boards) < len(vid_layout.boards)):
        # Check if every detected exec board matches a video board within 2.2 cm (arm occluded an end in e0)
        matched_v = [float(np.linalg.norm(vid_layout.boards - b, axis=1).min()) for b in exec_layout.boards]
        if matched_v and max(matched_v) < 0.022:
            log(f"[rs] e0 occluded end board(s) ({len(exec_layout.boards)}<{len(vid_layout.boards)}); matched video layout (max err={max(matched_v):.4f}m)")
            exec_layout = vid_layout

    # Evidence check on layouts: tuples (ok, reasons) per evidence_check.py
    layout_checks = [
        (vid_layout is not None, [] if vid_layout is not None else [f"video layout failed: {vid_warn}"]),
        (exec_layout is not None, [] if exec_layout is not None else [f"exec layout failed: {exec_warn}"]),
    ]
    if vid_layout is not None and exec_layout is not None:
        cnt_ok = (len(vid_layout.boards) == len(exec_layout.boards))
        layout_checks.append((
            cnt_ok,
            [] if cnt_ok else [f"board counts mismatch: video={len(vid_layout.boards)} vs exec={len(exec_layout.boards)}"],
        ))
        res_ok = (exec_layout.fit_residual < 0.032)
        layout_checks.append((
            res_ok,
            [] if res_ok else [f"exec lattice residual high: {exec_layout.fit_residual:.4f}"],
        ))

    if exec_layout is None and vid_layout is not None:
        exec_layout = vid_layout
    if vid_layout is None and exec_layout is not None:
        vid_layout = exec_layout
    if exec_layout is None:
        raise RuntimeError(f"RouteStick layout perception failed: {vid_warn}; {exec_warn}")

    # 3. Measure tool geometry from wrist depth at e0
    tool = measure_tool_geometry(ctx.reset, exec_layout.board_top)
    log(f"[rs] layout: n_t={len(exec_layout.targets)} n_b={len(exec_layout.boards)} step={exec_layout.step:.4f} "
        f"board_top={exec_layout.board_top:.3f} ang={math.degrees(exec_layout.row_angle):.1f}deg; "
        f"tool: dz={tool.dz_tip:+.4f} z_draw={tool.z_eef_draw:.4f} needs_yaw={tool.needs_yaw} z_spin={tool.z_spin:.4f} ({tool.note})")

    # 4. Extract route from conditioning video (EEF first, visual fallback second)
    route_eef = _extract_route_from_eef(vid_eef, vid_layout)
    route_vis = None
    if route_eef is None or route_eef.uncertain_reasons:
        route_vis = _extract_route_visual_fallback(vid_rgb, ext0, K0, vid_layout)
    route_cand = route_eef if route_eef is not None else route_vis

    has_hops = route_cand is not None and len(route_cand.hops) >= 1
    hops_clear = route_cand is not None and not route_cand.uncertain_reasons
    all_checks = layout_checks + [
        (has_hops, [] if has_hops else ["no route hops extracted"]),
        (hops_clear, [] if hops_clear else list(route_cand.uncertain_reasons if route_cand else ["no route"])),
    ]
    route_ev = ec.Evidence(route_cand, *all_checks)

    def _ask_vlm_route():
        if variant == "no_model":
            return asr.Answer(ok=False, ids=[], confidence="low", reason="disabled by no_model variant")
        _render_route_key_sheet(vid_rgb, vid_layout, ext0, K0, route_cand, ctx.dump / "route_keys.png")
        hint_lines = [
            f"Targets numbered 0..{len(vid_layout.targets)-1} from left to right in front view.",
            f"Layout issues: {[r for ok_c, rs in layout_checks if not ok_c for r in rs]}",
        ]
        if route_cand is not None:
            hint_lines.append(f"Mechanical reading ({route_cand.source}): start={route_cand.start_idx}, "
                              f"hops={[(h.from_idx, h.to_idx, h.direction, h.reason) for h in route_cand.hops]}")
        else:
            hint_lines.append("Mechanical reading failed to extract hops.")
        (ctx.dump / "route_hint.txt").write_text("\n".join(hint_lines) + "\n")
        ans = ctx.compile(retries=1)
        if not ans or ans.get("confident") is False:
            return asr.Answer(ok=False, ids=[], confidence="low", reason="compile answer missing or unconfident")
        st_idx = int(ans["start_target"])
        raw_hops = ans.get("hops") or []
        if not raw_hops or not (0 <= st_idx < len(exec_layout.targets)):
            return asr.Answer(ok=False, ids=[], confidence="low", reason="invalid start_target or empty hops")
        hops_out, cur = [], st_idx
        for rh in raw_hops:
            nxt = int(rh["to_target"])
            if not (0 <= nxt < len(exec_layout.targets)) or nxt == cur:
                return asr.Answer(ok=False, ids=[], confidence="low", reason="invalid hop in compile answer")
            if "side" in rh:
                side = str(rh["side"]).lower()
                if side not in ("front", "back"):
                    return asr.Answer(ok=False, ids=[], confidence="low", reason="invalid side in compile answer")
                # Moving +u (left->right in front image): back (-x) is CW, front (+x) is CCW.
                # Moving -u (right->left in front image): front (+x) is CW, back (-x) is CCW.
                if nxt > cur:
                    d = "clockwise" if side == "back" else "counterclockwise"
                else:
                    d = "clockwise" if side == "front" else "counterclockwise"
            else:
                d = str(rh.get("direction", "")).lower()
                if d not in ("clockwise", "counterclockwise"):
                    return asr.Answer(ok=False, ids=[], confidence="low", reason="invalid direction in compile answer")
            hops_out.append(RouteHop(cur, nxt, d))
            cur = nxt
        r_mod = ExtractedRoute(start_idx=st_idx, hops=hops_out, source="model")
        return asr.Answer(ok=True, ids=r_mod, confidence="high", reason="model compile")

    dec = ladder.decide(
        "extract drawn route from conditioning video",
        needs_memory=True,
        evidence=route_ev,
        ask=_ask_vlm_route,
        memory_guess=route_cand,
    )
    route_final = dec.value
    if route_final is None or not route_final.hops:
        raise RuntimeError(f"RouteStick failed to determine route (ladder={dec.route}, reasons={dec.reasons})")

    log(f"[rs] route ({route_final.source}, ladder={dec.route}, unc={dec.uncertain}): "
        f"start={route_final.start_idx} hops={[(h.from_idx, h.to_idx, h.direction) for h in route_final.hops]}")

    compile_meta = {
        "route_decision": dec.route,
        "uncertain": dec.uncertain,
        "reasons": dec.reasons,
        "vid_warn": vid_warn,
        "exec_warn": exec_warn,
        "variant": variant,
    }
    return RouteStickField(ctx, exec_layout, tool, route_final, ladder, compile_meta)
