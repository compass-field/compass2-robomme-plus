"""COMPASS2-High fine skill for RoboMME-Plus VideoUnmask.

Architecture:
  1. Multi-view geometry-first container & tall-occluder detection at execution reset (`exec0`),
     fusing overhead wrist RGB-D + front RGB-D (defeating tall static occluders and pillar-clipped
     front fragments). Dynamically measures container height, footprint, and clearances.
  2. Full conditioning-video multi-view (front + wrist) 3D cylinder probing anchored at every
     exec0 container (plus a free-table cube fallback if any container shifted), with adaptive
     top-brightest pixel aggregation and neutral white-balance to resist lighting rings/tints.
  3. Evidence self-checks (`tasks/evidence_check.py`) + proactive high-effort VLM verification
     (`effort="high"`, unbiased zoomed reveal-crop sheet + overhead map + peak wave frames).
  4. Per-target staged task field (`field.py`):
       approach (high-clearance channel potential + live wrist-depth handle centering)
       -> grasp (pi0.5 contact closure inside tight W_k with fresh non-target container & pillar bumps
                 + wrong-XY lift guard + hover-stall assist + FailureCounter retries)
       -> lift (vertical channel potential with restore_orientation=False to prevent corner clipping)
       -> putdown_descend -> putdown_release -> retreat (for every pick except the last)
       -> hold_done (final pick).
  5. Runtime premises (`tasks/premises.py`): TargetContainerPresent + GraspIntact + StepBudgetPremise.
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image, ImageDraw

from field import Bump, Stage, Workspace, correction_path
from plus_episode import fetch_video
from tasks import evidence_check as ec
from tasks import plus_geo as pg
from tasks import plus_retry as pr
from tasks.premises import BROKEN, OK, UNKNOWN, Check, Premise, PremiseMonitor, Resolution
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="VideoUnmask",
    build_plus="tasks.videounmask_plus:build_plus",
    skill="videounmask",
    injector="tools.videounmask.inject:make",
    opts={
        "max_model_calls": 6,
        "reserve_steps": 130,
        "vlm_mode": "proactive",
        "vlm_effort": "high",
        "vlm_timeout": 110,
    },
)

DEFAULT_K = np.array([[128.0, 0.0, 128.0], [0.0, 128.0, 128.0], [0.0, 0.0, 1.0]], dtype=float)

COLOR_ALIASES = {
    "red": "red",
    "crimson": "red",
    "maroon": "red",
    "green": "green",
    "lime": "green",
    "emerald": "green",
    "blue": "blue",
    "navy": "blue",
    "cobalt": "blue",
    "yellow": "yellow",
    "gold": "yellow",
    "orange": "orange",
    "amber": "orange",
    "purple": "purple",
    "violet": "purple",
    "magenta": "purple",
    "lavender": "purple",
    "cyan": "cyan",
    "teal": "cyan",
    "aqua": "cyan",
    "turquoise": "cyan",
    "pink": "pink",
    "rose": "pink",
    "white": "white",
    "black": "black",
    "dark": "black",
    "grey": "grey",
    "gray": "grey",
    "silver": "grey",
    "brown": "brown",
    "tan": "brown",
}

ALL_COLOR_WORDS = sorted(COLOR_ALIASES.keys(), key=len, reverse=True)
POLICY_NATIVE_COLORS = ("red", "green", "blue")
COUNT_WORDS = {
    "one": 1,
    "a": 1,
    "an": 1,
    "single": 1,
    "two": 2,
    "both": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
}


# ---------------------------------------------------------------------------------------------------------
# Instruction parsing
# ---------------------------------------------------------------------------------------------------------
def canonical_color(name: str) -> str:
    s = str(name or "").strip().lower()
    return COLOR_ALIASES.get(s, s)


def parse_instruction(goal: str) -> tuple[list[dict], list[str]]:
    """Parse VideoUnmask instruction into ordered color groups.

    Returns:
        (groups, flags) where each group is {"color": str, "all": bool, "count": int | None, "clause": str},
        and flags notes any unusual phrasing requiring VLM attention.
    """
    text = str(goal or "").strip()
    low = text.lower()
    flags = []
    if not low:
        return [], ["empty_instruction"]

    # Check for non-standard semantics (negation, spatial/ordinal qualifiers without color, etc.)
    for kw in ("except", "not ", "without", "largest", "smallest", "tallest", "empty", "no cube", "first revealed",
               "last revealed", "leftmost", "rightmost", "nearest", "farthest"):
        if kw in low:
            flags.append(f"special_phrasing:{kw.strip()}")

    # Split into ordered clauses on standard sequential connectors
    clauses = re.split(
        r"\s*(?:,\s*(?:and\s+)?finally\b|,\s*(?:and\s+)?then\b|,\s*followed\s+by\b|,\s*after\s+that\b|"
        r"\bfollowed\s+by\b|\band\s+finally\b|\bfinally\b|\bthen\b|\bafter\s+that\b|\bnext\b|;|,)\s*",
        low,
    )

    color_pat = re.compile(r"\b(" + "|".join(re.escape(w) for w in ALL_COLOR_WORDS) + r")\b")
    groups: list[dict] = []
    for cl in clauses:
        cl = cl.strip()
        if not cl:
            continue
        # Ignore intro clauses like "watch the video carefully"
        if "watch" in cl and not color_pat.search(cl):
            continue
        matches = color_pat.findall(cl)
        if not matches:
            continue
        # Usually one color per clause; if multiple colors joined by "and", emit in order
        is_all = bool(re.search(r"\b(all|every|each)\b", cl))
        cnt = None
        if not is_all:
            if re.search(r"\b(both|two)\b", cl):
                cnt = 2
            elif re.search(r"\bthree\b", cl):
                cnt = 3
            elif re.search(r"\bfour\b", cl):
                cnt = 4
            elif re.search(r"\b(cubes|containers|ones)\b", cl) and not re.search(r"\b(the\s+container|the\s+one|another\s+container)\b", cl):
                is_all = True
            else:
                cnt = 1
        for m in matches:
            col = canonical_color(m)
            groups.append({"color": col, "all": is_all, "count": cnt, "clause": cl})

    if not groups:
        flags.append("no_color_parsed")
    return groups, flags


# ---------------------------------------------------------------------------------------------------------
# Geometry & multi-view perception
# ---------------------------------------------------------------------------------------------------------
@dataclass
class ContainerInfo:
    id: int
    xy: np.ndarray
    top: float
    area: float
    length: float
    width: float
    bbox_wrist: Optional[tuple[int, int, int, int]] = None
    bbox_front: Optional[tuple[int, int, int, int]] = None
    source: str = "wrist"
    # Populated by video probing
    cube_color: str = "empty"
    cube_rgb_raw: list[int] = field(default_factory=lambda: [0, 0, 0])
    cube_rgb_wb: list[int] = field(default_factory=lambda: [0, 0, 0])
    cube_hsv: tuple[float, float, float] = (0.0, 0.0, 0.0)
    cube_votes: dict[str, int] = field(default_factory=dict)
    color_margin: float = 1.0
    n_reveal_frames: int = 0
    max_cube_px: int = 0
    best_t: Optional[int] = None
    best_cam: Optional[str] = None
    reveal_window: tuple[int, int] = (-1, -1)
    uncovered_frames: int = 0


def _frame_from_packet(pkt: dict, cam: str, step: int = 0) -> Optional[pg.Frame]:
    if cam == "wrist":
        rgb = pkt.get("wrist")
        dep = pkt.get("wrist_depth")
        ext = pkt.get("wrist_extrinsic")
        K = pkt.get("wrist_intrinsics")
    else:
        rgb = pkt.get("rgb")
        dep = pkt.get("depth")
        ext = pkt.get("extrinsic")
        K = pkt.get("intrinsics")
    if rgb is None or dep is None or ext is None:
        return None
    eef = pkt.get("eef")
    if eef is not None and len(eef) < 6:
        eef = np.concatenate([np.asarray(eef, dtype=float), np.zeros(6 - len(eef))])
    return pg.Frame(
        rgb=np.asarray(rgb, dtype=np.uint8),
        depth=np.asarray(dep, dtype=np.float64),
        extrinsic=np.asarray(ext, dtype=float),
        K=None if K is None else np.asarray(K, dtype=float),
        q=None if pkt.get("joints") is None else np.asarray(pkt["joints"], dtype=float)[:7],
        eef=None if eef is None else np.asarray(eef, dtype=float)[:6],
        finger=float(pkt.get("finger") if pkt.get("finger") is not None else 0.04),
        cam=cam,
        step=step,
    )


def project_world_to_pixel(xyz: np.ndarray, ext: np.ndarray, K: Optional[np.ndarray] = None) -> Optional[tuple[float, float]]:
    K = DEFAULT_K if K is None else np.asarray(K, dtype=float)
    p_cam = ext[:3, :3] @ np.asarray(xyz, dtype=float) + ext[:3, 3]
    if p_cam[2] <= 0.05:
        return None
    u = float(K[0, 0] * p_cam[0] / p_cam[2] + K[0, 2])
    v = float(K[1, 1] * p_cam[1] / p_cam[2] + K[1, 2])
    return (u, v)


def backproject_frame(fr: pg.Frame, table_z: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Return (pts_world (H, W, 3) with z relative to table_z, valid_mask (H, W))."""
    d = np.asarray(fr.depth, dtype=np.float64)
    if d.ndim == 3:
        d = d[..., 0]
    if np.nanmax(d) > 20.0:
        d = d * 0.001
    h, w = d.shape[:2]
    K = DEFAULT_K if fr.K is None else np.asarray(fr.K, dtype=float)
    v, u = np.mgrid[0:h, 0:w]
    valid = np.isfinite(d) & (d > 0.05) & (d < 3.0)
    xc = (u - K[0, 2]) * d / K[0, 0]
    yc = (v - K[1, 2]) * d / K[1, 1]
    R = fr.extrinsic[:3, :3]
    t = fr.extrinsic[:3, 3]
    pts_w = np.einsum("ij,hwj->hwi", R.T, np.stack([xc, yc, d], axis=-1) - t)
    pts_w[..., 2] -= table_z
    return pts_w, valid


def _detect_containers_single(fr: pg.Frame) -> tuple[list, list, float]:
    """Detect containers and tall static occluders in one view; split merged flush pairs if any."""
    sc = pg.detect(fr)
    table_z = float(sc.plane[3]) if (sc.plane is not None and len(sc.plane) >= 4) else 0.0
    # Check if any container-height object looks like a merged flush pair (>1.65x median or >62 cm^2)
    cand = [o for o in sc.objects if 0.045 <= o.top <= 0.125 and o.area >= 9e-4]
    if cand:
        areas = sorted(o.area for o in cand)
        med_area = float(np.median(areas))
        if any(o.area > max(62e-4, 1.65 * med_area) for o in cand):
            exp_a = float(np.clip(med_area, 28e-4, 44e-4))
            sc2 = pg.detect(fr, expected_area=exp_a)
            cand2 = [o for o in sc2.objects if 0.045 <= o.top <= 0.125 and o.area >= 9e-4]
            if len(cand2) >= len(cand):
                sc, cand = sc2, cand2
    tall = [o for o in list(sc.dropped) + list(sc.objects) if o.kind == "tall" or o.top > 0.125]
    return cand, tall, table_z


def detect_exec0_layout(reset_pkt: dict, log=None) -> tuple[list[ContainerInfo], list[dict], float]:
    """Detect all containers and tall static occluders at exec0 by fusing overhead wrist + front RGB-D."""
    fr_w = _frame_from_packet(reset_pkt, "wrist", step=0)
    fr_f = _frame_from_packet(reset_pkt, "front", step=0)

    w_bins, w_tall, tz_w = _detect_containers_single(fr_w) if fr_w is not None else ([], [], 0.0)
    f_bins, f_tall, tz_f = _detect_containers_single(fr_f) if fr_f is not None else ([], [], 0.0)
    table_z = tz_w if fr_w is not None and w_bins else tz_f

    # Prefer overhead wrist detections when available; merge front detections within 0.048m
    merged: list[ContainerInfo] = []
    for o in w_bins:
        merged.append(ContainerInfo(
            id=0,
            xy=np.asarray(o.xy, dtype=float),
            top=float(o.top),
            area=float(o.area),
            length=float(o.length),
            width=float(o.width),
            bbox_wrist=tuple(int(x) for x in o.bbox),
            source="wrist",
        ))

    for fo in f_bins:
        fxy = np.asarray(fo.xy, dtype=float)
        # Match to nearest wrist container within 0.050m (clipped front fragments shift up to ~3.5cm)
        best_j, best_d = None, 0.050
        for j, m in enumerate(merged):
            d = float(np.linalg.norm(fxy - m.xy))
            if d < best_d:
                best_d, best_j = d, j
        if best_j is not None:
            merged[best_j].bbox_front = tuple(int(x) for x in fo.bbox)
            # If wrist detection was partial/clipped at FOV edge while front is fuller, prefer front xy
            if fo.area > 1.35 * merged[best_j].area and fo.area >= 26e-4:
                merged[best_j].xy = fxy
                merged[best_j].top = float(fo.top)
                merged[best_j].area = float(fo.area)
                merged[best_j].source = "front+wrist"
        else:
            # Front-only container (outside wrist FOV); ignore tiny pillar-clipped slivers < 13 cm^2
            if fo.area >= 13e-4:
                merged.append(ContainerInfo(
                    id=0,
                    xy=fxy,
                    top=float(fo.top),
                    area=float(fo.area),
                    length=float(fo.length),
                    width=float(fo.width),
                    bbox_front=tuple(int(x) for x in fo.bbox),
                    source="front",
                ))

    # Deterministic spatial numbering (front-to-back / row-major in world xy so IDs are clean & stable)
    merged.sort(key=lambda c: (round(float(c.xy[0]), 2), round(float(c.xy[1]), 2)))
    for idx, c in enumerate(merged, start=1):
        c.id = idx

    # Deduplicate tall occluders
    tall_out: list[dict] = []
    for o in w_tall + f_tall:
        oxy = np.asarray(o.xy, dtype=float)
        if all(np.linalg.norm(oxy - np.asarray(t["xy"])) > 0.045 for t in tall_out):
            tall_out.append({
                "xy": oxy.tolist(),
                "top": float(o.top),
                "length": float(o.length),
                "width": float(o.width),
                "area": float(o.area),
            })

    if log:
        log(f"exec0 layout: {len(merged)} containers (wrist={len(w_bins)}, front={len(f_bins)}), "
            f"tall_occluders={len(tall_out)}, table_z={table_z:.4f}")
    return merged, tall_out, table_z


# ---------------------------------------------------------------------------------------------------------
# Color classification & white-balance estimation
# ---------------------------------------------------------------------------------------------------------
def rgb_to_hsv_vec(rgb: np.ndarray) -> tuple[float, float, float]:
    r, g, b = [float(x) / 255.0 for x in rgb]
    mx, mn = max(r, g, b), min(r, g, b)
    df = mx - mn
    s = 0.0 if mx < 1e-6 else df / mx
    v = mx
    if df < 1e-6:
        h = 0.0
    elif mx == r:
        h = (60.0 * ((g - b) / df) + 360.0) % 360.0
    elif mx == g:
        h = (60.0 * ((b - r) / df) + 120.0) % 360.0
    else:
        h = (60.0 * ((r - g) / df) + 240.0) % 360.0
    return h, s, v


def classify_rgb_color(med_rgb: np.ndarray) -> tuple[str, tuple[float, float, float], float]:
    """Classify a median RGB vector into canonical color name, (H, S, V), and margin in [0, 1]."""
    h, s, v = rgb_to_hsv_vec(med_rgb)
    r, g, b = [float(x) / 255.0 for x in med_rgb]
    df = max(r, g, b) - min(r, g, b)

    if s < 0.24 or df < 0.10:
        # Achromatic: black vs grey vs white
        if v < 0.30:
            margin = min(1.0, (0.30 - v) / 0.15)
            return "black", (round(h, 1), round(s, 2), round(v, 2)), round(margin, 2)
        if v > 0.68:
            margin = min(1.0, (v - 0.68) / 0.18)
            return "white", (round(h, 1), round(s, 2), round(v, 2)), round(margin, 2)
        margin = min(abs(v - 0.30), abs(v - 0.68)) / 0.18
        return "grey", (round(h, 1), round(s, 2), round(v, 2)), round(min(1.0, margin), 2)

    # Chromatic hue boundaries (degrees):
    # red: [342, 360) U [0, 18), orange: [18, 48), yellow: [48, 76),
    # green: [76, 165), cyan: [165, 202), blue: [202, 260), purple: [260, 315), pink: [315, 342)
    sectors = [
        ("red", 0.0, 18.0),
        ("orange", 18.0, 48.0),
        ("yellow", 48.0, 76.0),
        ("green", 76.0, 165.0),
        ("cyan", 165.0, 202.0),
        ("blue", 202.0, 260.0),
        ("purple", 260.0, 315.0),
        ("pink", 315.0, 342.0),
        ("red", 342.0, 360.0),
    ]
    name = "red"
    dist_edge = 18.0
    for sname, lo, hi in sectors:
        if lo <= h < hi:
            name = sname
            if sname == "red":
                d1 = h - 342.0 if h >= 342.0 else h + 18.0
                d2 = 18.0 - h if h < 18.0 else 360.0 - h + 18.0
                dist_edge = min(d1, d2)
            else:
                dist_edge = min(h - lo, hi - h)
            break
    # Brown check: low-value orange/red
    if name in ("orange", "red") and v < 0.38 and s < 0.75:
        name = "brown"
    # Pink check: truly pastel desaturated red/rose only (not low-contrast red)
    if name == "red" and s < 0.36 and v > 0.80:
        name = "pink"
    hue_margin = min(1.0, dist_edge / 12.0)
    sat_margin = min(1.0, (s - 0.24) / 0.25)
    return name, (round(h, 1), round(s, 2), round(v, 2)), round(min(hue_margin, sat_margin), 2)


def _estimate_white_scale_from_containers(reset_pkt: dict, containers: list[ContainerInfo], table_z: float) -> tuple[np.ndarray, dict]:
    """Estimate neutral white-balance gain from exec0 container tops & overall scene lighting stats."""
    fr = _frame_from_packet(reset_pkt, "wrist") or _frame_from_packet(reset_pkt, "front")
    stats = {"mean_luma": 128.0, "tint_ratio": 1.0, "wb_scale": [1.0, 1.0, 1.0], "lighting_anomaly": False}
    if fr is None:
        return np.ones(3, dtype=float), stats
    stats["mean_luma"] = round(float(fr.rgb.mean()), 1)
    pts_w, valid = backproject_frame(fr, table_z)
    top_med = float(np.median([c.top for c in containers])) if containers else 0.072
    pxs = []
    for c in containers:
        dx = pts_w[..., 0] - c.xy[0]
        dy = pts_w[..., 1] - c.xy[1]
        m = valid & ((dx * dx + dy * dy) <= 0.022 ** 2) & (pts_w[..., 2] >= top_med - 0.015) & (pts_w[..., 2] <= top_med + 0.020)
        if np.sum(m) >= 5:
            pxs.append(fr.rgb[m])
    if not pxs:
        return np.ones(3, dtype=float), stats
    all_px = np.concatenate(pxs, axis=0).astype(np.float64)
    # Use 75th percentile (brightest well-lit container pixels) as neutral white reference
    lum = all_px.mean(axis=1)
    hi = all_px[lum >= np.percentile(lum, 65)]
    ref = np.median(hi, axis=0)
    # Only treat containers as neutral white reference if their saturation is low (<0.30) or uniform
    mx, mn = float(ref.max()), float(ref.min())
    tint_ratio = mx / max(mn, 1.0)
    stats["ref_rgb"] = [round(float(x), 1) for x in ref]
    stats["tint_ratio"] = round(tint_ratio, 3)
    # Compute per-channel white-balance scale bringing neutral container reference toward 225.
    # Only skip per-channel WB if containers are strongly colored while the robot's own white links are neutral!
    _, ref_s, _ = rgb_to_hsv_vec(ref)
    scale = np.ones(3, dtype=float)
    if mx > 35.0:
        robot_neutral = False
        if ref_s > 0.45:
            try:
                sc_rob = pg.detect(fr)
                if sc_rob.robot is not None and int(np.sum(sc_rob.robot)) >= 80:
                    rpx = fr.rgb[sc_rob.robot].astype(np.float64)
                    rl = rpx.mean(axis=1)
                    rmed = np.median(rpx[rl >= np.percentile(rl, 75)], axis=0)
                    _, rob_s, _ = rgb_to_hsv_vec(rmed)
                    robot_neutral = rob_s < 0.22
            except Exception:
                robot_neutral = False
        if robot_neutral:
            g = float(np.clip(225.0 / mx, 0.70, 2.2))
            scale = np.array([g, g, g], dtype=float)
        else:
            scale = np.clip(225.0 / np.maximum(ref, 25.0), 0.55, 2.6)
    stats["wb_scale"] = [round(float(x), 3) for x in scale]
    if stats["mean_luma"] < 105.0 or stats["mean_luma"] > 175.0 or tint_ratio > 1.20 or mx < 165.0:
        stats["lighting_anomaly"] = True
    return scale, stats


# ---------------------------------------------------------------------------------------------------------
# Full conditioning-video 3D probing + wave extraction
# ---------------------------------------------------------------------------------------------------------
def analyze_conditioning_video(
    vid_packets: list[dict],
    reset_pkt: dict,
    containers: list[ContainerInfo],
    table_z: float,
    log=None,
) -> dict:
    """Probe every container across the entire conditioning video using BOTH wrist and front RGB-D.

    Returns diagnostic metadata including peak reveal wave timestamps and lighting variation stats.
    """
    n_vid = len(vid_packets)
    if n_vid == 0 or not containers:
        return {"n_vid": n_vid, "waves": [], "lighting": {}, "brightness_std": 0.0}

    wb_scale, light_stats = _estimate_white_scale_from_containers(reset_pkt, containers, table_z)
    top_med = float(np.median([c.top for c in containers]))
    bin_z_lo = max(0.048, top_med - 0.018)
    bin_z_hi = top_med + 0.040
    cube_z_lo = 0.011
    cube_z_hi = min(0.052, max(0.044, top_med - 0.018))

    # Dense sampling: every frame if <= 80, every 2 frames if <= 280, else ~140 frames
    stride = 1 if n_vid <= 80 else (2 if n_vid <= 280 else max(2, n_vid // 140))
    sample_ts = list(range(0, n_vid, stride))
    if (n_vid - 1) not in sample_ts:
        sample_ts.append(n_vid - 1)

    c_xy = np.array([c.xy for c in containers], dtype=float)
    n_c = len(containers)

    # Per-container accumulated evidence
    # list of (t, cam, n_px, raw_pixels_Nx3, wb_pixels_Nx3, score)
    hits: list[list[tuple]] = [[] for _ in range(n_c)]
    uncovered_cnt = np.zeros(n_c, dtype=int)
    frame_active_cubes: list[tuple[int, int, list[int]]] = []  # (t, count_active, container_indices)
    front_lumas = []

    # First pass: radius 0.022 m around each container center
    r2_tight = 0.022 ** 2
    for t in sample_ts:
        pkt = vid_packets[t]
        if pkt.get("rgb") is not None:
            front_lumas.append(float(np.mean(pkt["rgb"])))
        active_here = set()
        for cam in ("wrist", "front"):
            fr = _frame_from_packet(pkt, cam, step=t)
            if fr is None:
                continue
            pts_w, valid = backproject_frame(fr, table_z)
            # Exclude robot fingers at very bottom of wrist view (usually z > 0.10 anyway, cube_z_hi <= 0.050)
            xs = pts_w[..., 0]
            ys = pts_w[..., 1]
            zs = pts_w[..., 2]
            for i in range(n_c):
                dx = xs - c_xy[i, 0]
                dy = ys - c_xy[i, 1]
                in_cyl = valid & ((dx * dx + dy * dy) <= r2_tight)
                if not np.any(in_cyl):
                    continue
                z_cyl = zs[in_cyl]
                if int(np.sum((z_cyl >= bin_z_lo) & (z_cyl <= bin_z_hi))) >= 5:
                    continue  # Container is covering this spot
                uncovered_cnt[i] += 1
                cmask = in_cyl & (zs >= cube_z_lo) & (zs <= cube_z_hi)
                n_px = int(np.sum(cmask))
                if n_px >= 6:
                    raw_px = fr.rgb[cmask]
                    # Also sample a small local neighborhood white-balance? Use global wb_scale
                    wb_px = np.clip(raw_px.astype(np.float64) * wb_scale[None, :], 0, 255).astype(np.uint8)
                    # Prefer frames with more pixels AND higher brightness (resists dark light-ring frames!)
                    bright = float(np.percentile(raw_px.mean(axis=1), 75))
                    score = n_px * (0.5 + bright / 255.0)
                    hits[i].append((t, cam, n_px, raw_px, wb_px, score))
                    active_here.add(i)
        if active_here:
            frame_active_cubes.append((t, len(active_here), sorted(active_here)))

    # Temporal brightness variance (detects flickering / moving light rings!)
    b_std = float(np.std(front_lumas)) if len(front_lumas) >= 4 else 0.0
    if b_std > 3.5:
        light_stats["lighting_anomaly"] = True
    light_stats["temporal_luma_std"] = round(b_std, 2)

    # Aggregate evidence per container
    for i, c in enumerate(containers):
        c.uncovered_frames = int(uncovered_cnt[i])
        ev = hits[i]
        if not ev:
            c.cube_color = "empty"
            continue
        ts_hit = sorted(set(x[0] for x in ev))
        c.n_reveal_frames = len(ts_hit)
        c.reveal_window = (int(ts_hit[0]), int(ts_hit[-1]))
        best = max(ev, key=lambda x: x[5])
        c.best_t = int(best[0])
        c.best_cam = str(best[1])
        c.max_cube_px = int(max(x[2] for x in ev))

        # Pool ALL raw and WB pixels across all reveal frames & views; take top-35% brightest pixels!
        # This defeats dark ring shadows AND dim edge frames simultaneously!
        all_raw = np.concatenate([x[3] for x in ev], axis=0).astype(np.float64)
        all_wb = np.concatenate([x[4] for x in ev], axis=0).astype(np.float64)
        lum_raw = all_raw.mean(axis=1)
        keep = lum_raw >= np.percentile(lum_raw, 65)
        raw_hi = all_raw[keep] if keep.any() else all_raw
        wb_hi = all_wb[keep] if keep.any() else all_wb
        med_raw = np.median(raw_hi, axis=0)
        med_wb = np.median(wb_hi, axis=0)

        # Classify using WB-corrected median (and check raw agreement)
        col_wb, hsv_wb, margin_wb = classify_rgb_color(med_wb)
        col_raw, hsv_raw, margin_raw = classify_rgb_color(med_raw)
        c.cube_rgb_raw = [int(round(x)) for x in med_raw]
        c.cube_rgb_wb = [int(round(x)) for x in med_wb]
        c.cube_hsv = hsv_wb

        # Frame-level pixel-weighted votes (using WB pixels)
        votes: dict[str, int] = {}
        for _, _, n_px, _, wb_px, _ in ev:
            l = wb_px.mean(axis=1)
            hi = wb_px[l >= np.percentile(l, 50)]
            cn, _, _ = classify_rgb_color(np.median(hi, axis=0))
            votes[cn] = votes.get(cn, 0) + int(n_px)
        c.cube_votes = votes

        # Pick color: med_wb is primary; if raw & wb disagree on achromatic vs chromatic or close hue, lower margin
        c.cube_color = col_wb
        if col_wb != col_raw:
            margin_wb = min(margin_wb, 0.35)
        # Check vote consensus
        tot_v = max(1, sum(votes.values()))
        top_v = votes.get(col_wb, 0) / tot_v
        if top_v < 0.75:
            margin_wb = min(margin_wb, round(top_v * 0.5, 2))
        c.color_margin = round(float(margin_wb), 2)

    # Identify distinct reveal wave peaks (for vu_waves.png VLM overview)
    waves: list[int] = []
    if frame_active_cubes:
        # Cluster active timestamps separated by >= 8 frames (or distinct active sets)
        clusters: list[list[tuple[int, int, list[int]]]] = [[frame_active_cubes[0]]]
        for item in frame_active_cubes[1:]:
            prev_t, _, prev_set = clusters[-1][-1]
            if item[0] - prev_t <= max(6, stride * 3) and set(item[2]) == set(prev_set):
                clusters[-1].append(item)
            else:
                clusters.append([item])
        for cl in clusters:
            # Pick middle frame of each wave cluster (highest active count, brightest)
            mid = cl[len(cl) // 2]
            waves.append(int(mid[0]))
        # Deduplicate waves that are within 10 frames of each other
        dedup_waves: list[int] = []
        for wt in waves:
            if not dedup_waves or wt - dedup_waves[-1] >= 10:
                dedup_waves.append(wt)
        waves = dedup_waves[:8]

    if log:
        non_empty = [c for c in containers if c.cube_color != "empty"]
        log(f"video probe: {n_vid} frames (stride={stride}), {len(non_empty)}/{len(containers)} non-empty, "
            f"waves={waves}, lighting={light_stats}")
        for c in non_empty:
            log(f"  bin#{c.id:2d} ({c.xy[0]:+.3f},{c.xy[1]:+.3f}): {c.cube_color:7s} margin={c.color_margin:.2f} "
                f"t={c.reveal_window} best=({c.best_t},{c.best_cam}) px={c.max_cube_px} "
                f"raw={c.cube_rgb_raw} wb={c.cube_rgb_wb} hsv={c.cube_hsv}")

    return {"n_vid": n_vid, "waves": waves, "lighting": light_stats, "stride": stride}


# ---------------------------------------------------------------------------------------------------------
# Visual sheets & high-effort unbiased VLM verification
# ---------------------------------------------------------------------------------------------------------
def _draw_numbered_view(rgb: np.ndarray, containers: list[ContainerInfo], ext: np.ndarray, K: Optional[np.ndarray],
                        cam: str, scale: int = 3) -> Image.Image:
    im = Image.fromarray(rgb).resize((rgb.shape[1] * scale, rgb.shape[0] * scale), Image.NEAREST)
    draw = ImageDraw.Draw(im)
    h, w = rgb.shape[:2]
    for c in containers:
        uv = project_world_to_pixel(np.array([c.xy[0], c.xy[1], c.top]), ext, K)
        if uv is None:
            continue
        u, v = uv
        if not (-10 <= u <= w + 10 and -10 <= v <= h + 10):
            continue
        bb = c.bbox_wrist if cam == "wrist" else c.bbox_front
        if bb is not None:
            x0, y0, x1, y1 = [int(z * scale) for z in bb]
        else:
            rad = 14 * scale
            x0, y0, x1, y1 = int(u * scale - rad), int(v * scale - rad), int(u * scale + rad), int(v * scale + rad)
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(w * scale - 1, x1), min(h * scale - 1, y1)
        draw.rectangle([x0, y0, x1, y1], outline=(0, 255, 255), width=2)
        tag = str(c.id)
        tx, ty = max(0, x0), max(0, y0 - 14)
        tw = 8 * len(tag) + 6
        draw.rectangle([tx, ty, tx + tw, ty + 14], fill=(0, 0, 0))
        draw.text((tx + 3, ty + 1), tag, fill=(255, 255, 0))
    return im


def _crop_around(rgb: np.ndarray, u: float, v: float, half: int = 26, out_size: int = 128,
                 crosshair: bool = False, auto_expose: bool = False) -> Image.Image:
    h, w = rgb.shape[:2]
    iu, iv = int(round(u)), int(round(v))
    x0, y0 = iu - half, iv - half
    x1, y1 = iu + half, iv + half
    pad_l, pad_t = max(0, -x0), max(0, -y0)
    pad_r, pad_b = max(0, x1 - w), max(0, y1 - h)
    sub = rgb[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
    if auto_expose and sub.size > 0:
        # Uniform scalar gain on dim crops preserves exact R:G:B hue ratios while revealing dark yellow/green/blue
        p92 = float(np.percentile(sub.max(axis=-1), 92))
        if 8.0 < p92 < 120.0:
            gain = min(3.2, 185.0 / p92)
            sub = np.clip(sub.astype(np.float64) * gain, 0, 255).astype(np.uint8)
    if pad_l or pad_t or pad_r or pad_b:
        sub = np.pad(sub, ((pad_t, pad_b), (pad_l, pad_r), (0, 0)), mode="constant", constant_values=0)
    im = Image.fromarray(sub).resize((out_size, out_size), Image.NEAREST)
    if crosshair:
        d = ImageDraw.Draw(im)
        mid = out_size // 2
        d.line([(mid - 10, mid), (mid - 3, mid)], fill=(0, 255, 0), width=1)
        d.line([(mid + 3, mid), (mid + 10, mid)], fill=(0, 255, 0), width=1)
        d.line([(mid, mid - 10), (mid, mid - 3)], fill=(0, 255, 0), width=1)
        d.line([(mid, mid + 3), (mid, mid + 10)], fill=(0, 255, 0), width=1)
    return im


def render_vlm_evidence_sheets(
    vid_packets: list[dict],
    reset_pkt: dict,
    containers: list[ContainerInfo],
    waves: list[int],
    table_z: float,
) -> tuple[bytes, bytes, bytes]:
    """Render (vu_overhead.png, vu_reveals.png, vu_waves.png) as PNG byte blobs."""
    # 1. Overhead wrist + front numbered map
    panels = []
    if reset_pkt.get("wrist") is not None and reset_pkt.get("wrist_extrinsic") is not None:
        panels.append(("WRIST OVERHEAD (exec0)", _draw_numbered_view(
            reset_pkt["wrist"], containers, np.asarray(reset_pkt["wrist_extrinsic"], float),
            reset_pkt.get("wrist_intrinsics"), "wrist", scale=2,
        )))
    if reset_pkt.get("rgb") is not None and reset_pkt.get("extrinsic") is not None:
        panels.append(("FRONT VIEW (exec0)", _draw_numbered_view(
            reset_pkt["rgb"], containers, np.asarray(reset_pkt["extrinsic"], float),
            reset_pkt.get("intrinsics"), "front", scale=2,
        )))
    if not panels:
        ov_im = Image.new("RGB", (256, 256), (0, 0, 0))
    else:
        pw, ph = panels[0][1].size
        ov_im = Image.new("RGB", (pw * len(panels), ph + 20), (15, 15, 15))
        d = ImageDraw.Draw(ov_im)
        for idx, (title, pim) in enumerate(panels):
            d.text((idx * pw + 6, 3), title, fill=(255, 255, 255))
            ov_im.paste(pim, (idx * pw, 20))

    # 2. Zoomed reveal crop sheet for every non-empty container (and if few containers, all of them)
    show = [c for c in containers if c.best_t is not None]
    if not show:
        show = list(containers)
    cols = min(4, max(1, len(show)))
    rows = (len(show) + cols - 1) // cols
    cell_w, cell_h, bar = 260, 128, 18
    rev_im = Image.new("RGB", (cols * cell_w, rows * (cell_h + bar)), (25, 25, 25))
    d = ImageDraw.Draw(rev_im)
    for idx, c in enumerate(show):
        r, col = divmod(idx, cols)
        ox, oy = col * cell_w, r * (cell_h + bar)
        cam = c.best_cam or "wrist"
        t = c.best_t if (c.best_t is not None and 0 <= c.best_t < len(vid_packets)) else 0
        pkt = vid_packets[t] if vid_packets else reset_pkt
        # Reveal crop (from best_cam at best_t)
        rgb_r = pkt.get("wrist") if cam == "wrist" else pkt.get("rgb")
        ext_r = pkt.get("wrist_extrinsic") if cam == "wrist" else pkt.get("extrinsic")
        K_r = pkt.get("wrist_intrinsics") if cam == "wrist" else pkt.get("intrinsics")
        if rgb_r is None or ext_r is None:
            rgb_r, ext_r, K_r, cam = pkt.get("rgb"), pkt.get("extrinsic"), pkt.get("intrinsics"), "front"
        uv_r = project_world_to_pixel(np.array([c.xy[0], c.xy[1], table_z + 0.032]), np.asarray(ext_r, float), K_r)
        if uv_r is not None and rgb_r is not None:
            crop_r = _crop_around(rgb_r, uv_r[0], uv_r[1], half=24, out_size=128, crosshair=True, auto_expose=True)
        else:
            crop_r = Image.new("RGB", (128, 128), (40, 40, 40))

        # Covered exec0 crop (prefer overhead wrist)
        rgb_c = reset_pkt.get("wrist") if reset_pkt.get("wrist") is not None else reset_pkt.get("rgb")
        ext_c = reset_pkt.get("wrist_extrinsic") if reset_pkt.get("wrist_extrinsic") is not None else reset_pkt.get("extrinsic")
        K_c = reset_pkt.get("wrist_intrinsics") if reset_pkt.get("wrist_extrinsic") is not None else reset_pkt.get("intrinsics")
        uv_c = project_world_to_pixel(np.array([c.xy[0], c.xy[1], table_z + c.top]), np.asarray(ext_c, float), K_c) if ext_c is not None else None
        if uv_c is not None and rgb_c is not None:
            crop_c = _crop_around(rgb_c, uv_c[0], uv_c[1], half=24, out_size=128, crosshair=False)
        else:
            crop_c = Image.new("RGB", (128, 128), (40, 40, 40))

        d.text((ox + 4, oy + 2), f"#{c.id} t={t} ({cam}) REVEAL | COVERED", fill=(255, 255, 100))
        rev_im.paste(crop_r, (ox + 1, oy + bar))
        rev_im.paste(crop_c, (ox + 131, oy + bar))

    # 3. Wave peak snapshots (wrist + front side-by-side per wave, max 6 waves)
    wave_ts = waves[:6] if waves else ([0, len(vid_packets) // 2] if vid_packets else [])
    wave_ts = [t for t in wave_ts if 0 <= t < len(vid_packets)]
    if not wave_ts:
        wav_im = Image.new("RGB", (256, 256), (0, 0, 0))
    else:
        wcols = min(3, len(wave_ts))
        wrows = (len(wave_ts) + wcols - 1) // wcols
        tile_w, tile_h, bar = 320, 160, 18
        wav_im = Image.new("RGB", (wcols * tile_w, wrows * (tile_h + bar)), (15, 15, 15))
        d = ImageDraw.Draw(wav_im)
        for idx, wt in enumerate(wave_ts):
            r, col = divmod(idx, wcols)
            ox, oy = col * tile_w, r * (tile_h + bar)
            pkt = vid_packets[wt]
            d.text((ox + 4, oy + 2), f"wave t={wt} (wrist | front)", fill=(255, 255, 100))
            if pkt.get("wrist") is not None:
                wav_im.paste(Image.fromarray(pkt["wrist"]).resize((160, 160)), (ox, oy + bar))
            if pkt.get("rgb") is not None:
                wav_im.paste(Image.fromarray(pkt["rgb"]).resize((160, 160)), (ox + 160, oy + bar))

    def _to_png(im: Image.Image) -> bytes:
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        return buf.getvalue()

    return _to_png(ov_im), _to_png(rev_im), _to_png(wav_im)


def call_vlm_compile(
    ctx,
    vid_packets: list[dict],
    containers: list[ContainerInfo],
    probe_meta: dict,
    table_z: float,
    geo_groups: list[dict],
    reasons: list[str],
) -> Optional[dict]:
    """Unbiased high-effort VLM compile call via COMPASS_LLM_BROKER."""
    broker = os.environ.get("COMPASS_LLM_BROKER", "").strip()
    if not broker:
        ctx.log("vlm_compile: COMPASS_LLM_BROKER not set; skipping")
        return None
    if len(ctx.calls) >= ctx.max_calls:
        ctx.log(f"vlm_compile: call budget ({ctx.max_calls}) exhausted")
        return None

    skill_dir = ctx.skill
    prompt_base = (skill_dir / "compile_prompt.md").read_text() if (skill_dir and (skill_dir / "compile_prompt.md").exists()) else ""
    schema = json.loads((skill_dir / "compiled.schema.json").read_text()) if (skill_dir and (skill_dir / "compiled.schema.json").exists()) else None

    ov_png, rev_png, wav_png = render_vlm_evidence_sheets(
        vid_packets, ctx.reset, containers, probe_meta.get("waves", []), table_z
    )
    # Save evidence sheets to dump dir for audit & post-mortem
    vlm_dir = ctx.out / "vlm_compile"
    try:
        vlm_dir.mkdir(parents=True, exist_ok=True)
        (vlm_dir / "vu_overhead.png").write_bytes(ov_png)
        (vlm_dir / "vu_reveals.png").write_bytes(rev_png)
        (vlm_dir / "vu_waves.png").write_bytes(wav_png)
    except Exception:
        pass

    # Build unbiased text summary (container geometry + reveal timings, NO color guesses to avoid anchoring!)
    lines = [
        f"TASK INSTRUCTION: {ctx.instruction}",
        f"Total detected containers at execution: {len(containers)}",
        "Containers (world xy, top height, and whether a cube-height object was observed underneath in the video):",
    ]
    for c in containers:
        if c.best_t is not None:
            lines.append(
                f"  - Container #{c.id}: xy=({c.xy[0]:+.3f}, {c.xy[1]:+.3f}), top={c.top:.3f}m, "
                f"object revealed during frames t={c.reveal_window[0]}..{c.reveal_window[1]} "
                f"(best crop at t={c.best_t} from {c.best_cam} camera, {c.max_cube_px} px; "
                f"measured cube top raw RGB={c.cube_rgb_raw}, white-balanced RGB={c.cube_rgb_wb})."
            )
        else:
            lines.append(
                f"  - Container #{c.id}: xy=({c.xy[0]:+.3f}, {c.xy[1]:+.3f}), top={c.top:.3f}m, "
                f"no cube-height object detected in depth (likely empty; verify in vu_waves.png if occluded)."
            )
    if probe_meta.get("lighting", {}).get("lighting_anomaly"):
        lines.append("NOTE: Perceptual/lighting variation detected (dim, tinted, or ring light pattern). Judge true cube colors relative to neutral white/grey containers and wood table.")
    summary_text = "\n".join(lines)
    full_prompt = prompt_base.strip() + "\n\n" + summary_text

    effort = str(ctx.opts.get("vlm_effort", "high"))
    timeout = int(ctx.opts.get("vlm_timeout", 110))
    model = os.environ.get("COMPILE_MODEL", "gpt-6.1-sol")
    blobs = [("vu_overhead.png", ov_png), ("vu_reveals.png", rev_png), ("vu_waves.png", wav_png)]
    body = {
        "id": f"vu_compile_{int(time.time())}",
        "prompt": full_prompt,
        "model": model,
        "effort": effort,
        "timeout": timeout,
        "schema": schema,
        "images_inline": [{"name": n, "b64": base64.b64encode(b).decode()} for n, b in blobs],
    }

    t0 = time.time()
    ans, usage, err = None, {}, None
    try:
        req = urllib.request.Request(
            broker.rstrip("/") + "/call",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout + 30) as resp:
            res = json.load(resp)
        for line in (res.get("events") or "").splitlines():
            try:
                ev = json.loads(line)
                if ev.get("type") == "turn.completed":
                    usage = ev.get("usage", {}) or {}
            except Exception:
                continue
        outp = res.get("output")
        if outp is None:
            err = f"no output (rc={res.get('returncode')}: {(res.get('stderr') or '')[-200:]})"
        else:
            ans = json.loads(outp) if isinstance(outp, str) else outp
    except Exception as exc:  # noqa: BLE001
        err = repr(exc)[:240]

    wall = round(time.time() - t0, 1)
    rec = {
        "kind": "vlm_compile",
        "effort": effort,
        "wall_s": wall,
        "reasons": reasons,
        "answer": ans if ans is not None else {"error": err},
        "usage": usage,
    }
    ctx.calls.append(rec)
    try:
        (vlm_dir / "prompt.txt").write_text(full_prompt)
        (vlm_dir / "result.json").write_text(json.dumps(rec, indent=2, default=str))
    except Exception:
        pass
    ctx.log(f"vlm_compile ({effort}, {wall}s): err={err} ans={json.dumps(ans)[:400]}")
    return ans if isinstance(ans, dict) else None


# ---------------------------------------------------------------------------------------------------------
# Target binding (geometric + VLM reconciliation)
# ---------------------------------------------------------------------------------------------------------
def bind_targets_from_geometry(containers: list[ContainerInfo], parsed_groups: list[dict]) -> tuple[list[dict], list[str]]:
    """Map parsed color groups to container IDs from geometric 3D probing."""
    issues = []
    by_color: dict[str, list[ContainerInfo]] = {}
    for c in containers:
        if c.cube_color != "empty":
            by_color.setdefault(canonical_color(c.cube_color), []).append(c)

    out_groups = []
    used_ids: set[int] = set()
    for grp in parsed_groups:
        col = canonical_color(grp["color"])
        cands = [c for c in by_color.get(col, []) if c.id not in used_ids]
        if not cands:
            issues.append(f"missing_color:{col}")
            out_groups.append({"color": col, "ids": []})
            continue
        if grp["all"]:
            chosen = [c.id for c in cands]
        else:
            need = grp["count"] or 1
            if len(cands) > need:
                # Prefer highest pixel count & margin
                cands.sort(key=lambda c: (c.color_margin, c.max_cube_px), reverse=True)
                issues.append(f"extra_candidates:{col}:{len(cands)}>{need}")
            elif len(cands) < need:
                issues.append(f"fewer_candidates:{col}:{len(cands)}<{need}")
            chosen = [c.id for c in cands[:need]]
        used_ids.update(chosen)
        out_groups.append({"color": col, "ids": chosen})
    return out_groups, issues


def validate_vlm_groups(vlm_ans: Optional[dict], containers: list[ContainerInfo]) -> Optional[list[dict]]:
    if not isinstance(vlm_ans, dict) or vlm_ans.get("confident") is not True:
        return None
    raw_groups = vlm_ans.get("ordered_target_groups")
    if not isinstance(raw_groups, list) or not raw_groups:
        return None
    valid_ids = {c.id for c in containers}
    cleaned = []
    seen_ids: set[int] = set()
    for g in raw_groups:
        if not isinstance(g, dict):
            return None
        col = canonical_color(g.get("color", ""))
        ids = []
        for x in (g.get("ids") or []):
            try:
                ix = int(x)
            except Exception:
                continue
            if ix in valid_ids and ix not in seen_ids:
                ids.append(ix)
                seen_ids.add(ix)
        if ids:
            cleaned.append({"color": col or "red", "ids": ids})
    return cleaned if cleaned else None


# ---------------------------------------------------------------------------------------------------------
# Premises (tasks/premises.py)
# ---------------------------------------------------------------------------------------------------------
class TargetContainerPresent(Premise):
    """During approach, verify that a container-height object is still present near the target xy."""
    name = "target_container_present"
    cost = 0
    stale_after = None

    def __init__(self, field_ref):
        self.field_ref = field_ref

    def check(self, o, step: int) -> Check:
        f = self.field_ref
        if f.phase != "approach" or f.current_target_id is None:
            return Check(OK, "not_in_approach")
        # Only check when wrist camera is reasonably high (z >= 0.22) and looking down at the target
        if o.wrist_depth is None or o.wrist_extrinsic is None or o.p[2] < 0.20:
            return Check(UNKNOWN, "wrist_too_low_or_missing")
        c = f.containers_by_id[f.current_target_id]
        # Check if target xy projects inside wrist image with margin
        uv = project_world_to_pixel(np.array([c.xy[0], c.xy[1], f.table_z + c.top]), o.wrist_extrinsic, o.wrist_K)
        if uv is None or not (20 <= uv[0] <= 236 and 20 <= uv[1] <= 236):
            return Check(UNKNOWN, "target_outside_wrist_fov")
        # Check depth pixels inside 3cm cylinder around target xy
        fr_w = pg.frame_from_obs(o, "wrist")
        pts_w, valid = backproject_frame(fr_w, f.table_z)
        dx = pts_w[..., 0] - c.xy[0]
        dy = pts_w[..., 1] - c.xy[1]
        in_cyl = valid & ((dx * dx + dy * dy) <= 0.030 ** 2)
        if int(np.sum(in_cyl)) < 10:
            return Check(UNKNOWN, "few_valid_depth_pixels")
        zs = pts_w[..., 2][in_cyl]
        n_high = int(np.sum((zs >= max(0.042, c.top - 0.025)) & (zs <= c.top + 0.035)))
        if n_high >= 8:
            return Check(OK, f"container_seen({n_high}px)")
        return Check(BROKEN, f"no_container_at_target(high_px={n_high})", {"target_id": c.id})

    def resolve(self, window) -> Optional[Resolution]:
        if not window.frames:
            return None
        _, o = window.frames[-1]
        f = self.field_ref
        if o.wrist_depth is None or o.wrist_extrinsic is None or f.current_target_id is None:
            return None
        c = f.containers_by_id[f.current_target_id]
        fr_w = pg.frame_from_obs(o, "wrist")
        sc = pg.detect(fr_w)
        cands = [ob for ob in sc.objects if 0.045 <= ob.top <= 0.125 and ob.area >= 12e-4]
        if not cands:
            return None
        # Find nearest container within 0.06m (container slightly nudged)
        nearest = min(cands, key=lambda ob: float(np.hypot(ob.xy[0] - c.xy[0], ob.xy[1] - c.xy[1])))
        dist = float(np.hypot(nearest.xy[0] - c.xy[0], nearest.xy[1] - c.xy[1]))
        if dist <= 0.060:
            return Resolution(True, {"xy": [float(nearest.xy[0]), float(nearest.xy[1])]}, f"evidence:shifted_{dist*100:.1f}cm")
        return None

    def best_guess(self, window) -> Optional[Resolution]:
        f = self.field_ref
        if f.current_target_id is None:
            return None
        c = f.containers_by_id[f.current_target_id]
        return Resolution(True, {"xy": c.xy.tolist()}, "best_guess:keep_original_xy", uncertain=True)


# ---------------------------------------------------------------------------------------------------------
# Task Field (runtime interface)
# ---------------------------------------------------------------------------------------------------------
def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=float)


def _rotate_quat_z(base_quat: np.ndarray, dyaw: float) -> np.ndarray:
    if abs(dyaw) < 1e-4:
        return np.asarray(base_quat, dtype=float).copy()
    qz = np.array([np.cos(0.5 * dyaw), 0.0, 0.0, np.sin(0.5 * dyaw)], dtype=float)
    q = _quat_mul(qz, np.asarray(base_quat, dtype=float))
    return q / max(1e-9, float(np.linalg.norm(q)))


RETRY_APPROACHES = [
    ("direct", (-0.004, 0.0), 0.0, 0.0),
    ("shift_neg_x", (-0.011, 0.0), 0.0, -0.018),
    ("recenter_overhead", (-0.005, 0.0), 0.0, 0.0),
    ("yaw_pos_neg_x", (-0.008, 0.0), +0.55, -0.015),
    ("yaw_neg_neg_x", (-0.008, 0.0), -0.55, -0.015),
    ("shift_pos_y", (-0.006, +0.010), +0.40, -0.015),
    ("shift_neg_y", (-0.006, -0.010), -0.40, -0.015),
]


class VideoUnmaskField:
    """Staged potential-field controller for multi-target VideoUnmask."""

    def __init__(
        self,
        ctx,
        containers: list[ContainerInfo],
        tall_occluders: list[dict],
        target_groups: list[dict],
        table_z: float,
        binding_meta: dict,
    ):
        self.ctx = ctx
        self.log = ctx.log
        self.containers = containers
        self.containers_by_id = {c.id: c for c in containers}
        self.tall_occluders = tall_occluders
        self.table_z = float(table_z)
        self.binding_meta = binding_meta

        # Measured geometry
        self.container_top = float(np.median([c.top for c in containers])) if containers else 0.072
        self.container_rad = float(np.median([0.5 * max(c.length, c.width) for c in containers])) if containers else 0.040
        self.approach_z = self.table_z + self.container_top + 0.065    # ~0.137m
        self.grasp_z = self.table_z + self.container_top - 0.008       # ~0.064m
        self.lift_z = max(self.table_z + self.container_top + 0.138, 0.208)  # matches expert ~0.20m, clears obj.z>0.15m
        self.putdown_z = self.table_z + self.container_top - 0.002     # ~0.070m (matches expert 0.068-0.072)
        self.retreat_z = max(self.table_z + self.container_top + 0.128, 0.200)

        # Target group queue: list of {"color": str, "remaining": [id, ...]}
        self.groups = [{"color": g["color"], "remaining": list(g["ids"])} for g in target_groups if g.get("ids")]
        self.group_idx = 0
        self.current_target_id: Optional[int] = None
        self.current_color: str = "red"
        self.picked_ids: list[int] = []
        self.total_targets = sum(len(g["remaining"]) for g in self.groups)

        # Stage state machine
        self.phase = "approach"  # approach | grasp | lift | putdown_descend | putdown_release | retreat | hold_done
        self.stage_steps = 0
        self.grasp_ok_streak = 0
        self.empty_close_streak = 0
        self.slip_streak = 0
        self.lift_ok_streak = 0
        self.putdown_stall_streak = 0
        self.release_ok_streak = 0
        self.hover_assisted = False
        self.grasp_xy: Optional[np.ndarray] = None
        self.cur_approach_name: str = "direct"
        self.cur_approach_dyaw: float = 0.0
        self.cur_approach_dz: float = 0.0
        self.needs_overhead_recenter: bool = False
        self._orig_home_quat = (
            np.asarray(ctx.episode.home_quat, dtype=float).copy()
            if hasattr(ctx, "episode") and ctx.episode is not None and hasattr(ctx.episode, "home_quat")
            else None
        )
        self.last_p = np.asarray(ctx.episode.obs.p, dtype=float).copy()
        self._changed = True

        # Retry & premise monitor
        self.fc = pr.FailureCounter(reperceive_after=2, give_up_after=6, log=ctx.log)
        self.monitor = PremiseMonitor(
            [TargetContainerPresent(self)],
            step_limit=ctx.step_limit,
            reserve=int(ctx.opts.get("reserve_steps", 130)),
            quiet=6,
            quiet_max=30,
            max_rebuilds=1,
            rebuild=None,
            on_resolved=self._on_premise_resolved,
            log=ctx.log,
            trace=ctx.trace,
        )

        # Select first target
        self._select_next_target(self.last_p)
        self._cur_stage = self._build_stage()
        self._sync_orientation_mode()

    def _remaining_targets_count(self) -> int:
        rem = sum(len(g["remaining"]) for g in self.groups[self.group_idx:])
        return rem + (1 if self.current_target_id is not None else 0)

    def _is_last_target(self) -> bool:
        return sum(len(g["remaining"]) for g in self.groups[self.group_idx:]) == 0

    def _select_next_target(self, cur_p: np.ndarray) -> bool:
        while self.group_idx < len(self.groups) and not self.groups[self.group_idx]["remaining"]:
            self.group_idx += 1
        if self.group_idx >= len(self.groups):
            self.current_target_id = None
            self.phase = "hold_done"
            return False
        grp = self.groups[self.group_idx]
        # Nearest container within current color group minimizes transit distance & collision risk
        rem = grp["remaining"]
        best_id = min(
            rem,
            key=lambda cid: float(np.linalg.norm(self.containers_by_id[cid].xy - cur_p[:2])),
        )
        rem.remove(best_id)
        self.current_target_id = best_id
        self.current_color = grp["color"]
        self.grasp_xy = self.containers_by_id[best_id].xy + np.array([-0.004, 0.0], dtype=float)
        self.cur_approach_name = "direct"
        self.cur_approach_dyaw = 0.0
        self.cur_approach_dz = 0.0
        self.needs_overhead_recenter = False
        self.phase = "approach"
        self._reset_stage_counters(reset_hover=True)
        self.log(
            f"target selected: container #{best_id} ({self.current_color}) at "
            f"({self.grasp_xy[0]:+.3f}, {self.grasp_xy[1]:+.3f}); last={self._is_last_target()}"
        )
        return True

    def _reset_stage_counters(self, reset_hover: bool = False):
        self.stage_steps = 0
        self.grasp_ok_streak = 0
        self.empty_close_streak = 0
        self.slip_streak = 0
        self.lift_ok_streak = 0
        self.putdown_stall_streak = 0
        self.release_ok_streak = 0
        if reset_hover:
            self.hover_assisted = False

    def _sync_orientation_mode(self):
        # Keep exact grasp yaw during lift & putdown so rotated containers never clip neighbors!
        if hasattr(self.ctx, "episode") and self.ctx.episode is not None:
            ep = self.ctx.episode
            ep.restore_orientation = self.phase not in ("lift", "putdown_descend", "putdown_release")
            if self._orig_home_quat is not None and hasattr(ep, "home_quat"):
                if self.phase == "approach":
                    ep.home_quat = _rotate_quat_z(self._orig_home_quat, self.cur_approach_dyaw)
                elif self.phase in ("retreat", "hold_done"):
                    ep.home_quat = self._orig_home_quat.copy()

    def _make_bumps(self, exclude_id: Optional[int]) -> list[Bump]:
        """Construct FRESH Bump instances for the current stage (never share Bump objects!)."""
        bumps: list[Bump] = []
        # Non-target containers
        for c in self.containers:
            if c.id == exclude_id:
                continue
            # Keep bump tight enough to avoid crushing target when neighbors are 8.6cm apart
            bumps.append(Bump(
                name=f"bin_{c.id}",
                centre=np.array([c.xy[0], c.xy[1], self.table_z + 0.5 * c.top]),
                half=np.array([0.036, 0.036, 0.5 * c.top + 0.030]),
                weight=1.0,
            ))
        # Tall static occluders (pillars)
        for j, to in enumerate(self.tall_occluders):
            tx, ty = float(to["xy"][0]), float(to["xy"][1])
            th = float(to["top"])
            half_xy = max(0.035, 0.5 * max(float(to["length"]), float(to["width"])) + 0.020)
            bumps.append(Bump(
                name=f"pillar_{j}",
                centre=np.array([tx, ty, self.table_z + 0.5 * th]),
                half=np.array([half_xy, half_xy, 0.5 * th + 0.030]),
                weight=1.4,
            ))
        return bumps

    def _transit_z_to(self, target_xy: np.ndarray) -> float:
        tz = max(self.retreat_z, 0.225)
        # If any tall pillar sits close to the horizontal line segment from last_p to target_xy, raise transit_z above it
        p0 = self.last_p[:2]
        p1 = target_xy[:2]
        seg = p1 - p0
        seg_l2 = float(np.dot(seg, seg))
        for to in self.tall_occluders:
            q = np.asarray(to["xy"], dtype=float)
            t_proj = 0.0 if seg_l2 < 1e-8 else float(np.clip(np.dot(q - p0, seg) / seg_l2, 0.0, 1.0))
            dist = float(np.linalg.norm(p0 + t_proj * seg - q))
            if dist < 0.085:
                tz = max(tz, self.table_z + float(to["top"]) + 0.055)
        return float(min(tz, 0.42))

    def _native_prompt(self) -> str:
        col = self.current_color if self.current_color in POLICY_NATIVE_COLORS else "red"
        return f"watch the video carefully, then pick up the container hiding the {col} cube"

    def _build_stage(self) -> Stage:
        if self.current_target_id is None or self.phase == "hold_done":
            g = np.array([self.last_p[0], self.last_p[1], self.lift_z])
            return Stage(
                name="hold_done",
                goal=g,
                sigma=np.array([0.015, 0.015, 0.015]),
                workspace=Workspace(g, 0.0, 0.0),
                bumps=[],
                prompt=self._native_prompt(),
                gripper=-1.0,
                transit_z=self.lift_z,
            )

        tx, ty = float(self.grasp_xy[0]), float(self.grasp_xy[1])
        cid = self.current_target_id
        bumps = self._make_bumps(exclude_id=cid)
        tz = self._transit_z_to(self.grasp_xy)

        if self.phase == "approach":
            if self.needs_overhead_recenter:
                az = max(self.retreat_z + 0.04, 0.255)
            else:
                az = self.approach_z + self.cur_approach_dz - (0.028 if self.hover_assisted else 0.0)
            g = np.array([tx, ty, az])
            return Stage(
                name=f"approach_{cid}",
                goal=g,
                sigma=np.array([0.008, 0.008, 0.060]),
                workspace=Workspace(g, 0.0, 0.0),
                bumps=bumps,
                prompt=self._native_prompt(),
                gripper=1.0,
                transit_z=tz,
            )

        if self.phase == "grasp":
            g = np.array([tx, ty, self.grasp_z])
            # Tight W_k centered on target handle prevents drifting off edge; floor_z keeps corrections above rim
            return Stage(
                name=f"grasp_{cid}",
                goal=g,
                sigma=np.array([0.010, 0.010, 0.020]),
                workspace=Workspace(np.array([tx, ty, self.grasp_z]), radius=0.026, z_max=self.approach_z + 0.05, guard=0.35),
                bumps=bumps,
                prompt=self._native_prompt(),
                gripper=1.0,
                transit_z=tz,
                floor_z=max(0.046, self.table_z + self.container_top - 0.024),
            )

        if self.phase == "lift":
            g = np.array([tx, ty, self.lift_z])
            return Stage(
                name=f"lift_{cid}",
                goal=g,
                sigma=np.array([0.008, 0.008, 0.025]),
                workspace=Workspace(g, 0.0, 0.0),
                bumps=bumps,
                prompt=self._native_prompt(),
                gripper=-1.0,
                transit_z=self.lift_z,
            )

        if self.phase == "putdown_descend":
            g = np.array([tx, ty, self.putdown_z])
            return Stage(
                name=f"putdown_descend_{cid}",
                goal=g,
                sigma=np.array([0.008, 0.008, 0.015]),
                workspace=Workspace(g, 0.0, 0.0),
                bumps=bumps,
                prompt=self._native_prompt(),
                gripper=-1.0,
                transit_z=tz,
            )

        if self.phase == "putdown_release":
            g = np.array([tx, ty, self.putdown_z + 0.004])
            return Stage(
                name=f"putdown_release_{cid}",
                goal=g,
                sigma=np.array([0.010, 0.010, 0.010]),
                workspace=Workspace(g, 0.0, 0.0),
                bumps=bumps,
                prompt=self._native_prompt(),
                gripper=1.0,
                transit_z=tz,
            )

        # retreat
        g = np.array([tx, ty, self.retreat_z])
        return Stage(
            name=f"retreat_{cid}",
            goal=g,
            sigma=np.array([0.010, 0.010, 0.020]),
            workspace=Workspace(g, 0.0, 0.0),
            bumps=bumps,
            prompt=self._native_prompt(),
            gripper=1.0,
            transit_z=tz,
        )

    def _refine_handle_xy_from_wrist(self, o) -> Optional[np.ndarray]:
        """Closed-loop local handle centering from live wrist depth directly above the target container."""
        if o.wrist_depth is None or o.wrist_extrinsic is None or self.grasp_xy is None:
            return None
        try:
            fr_w = pg.frame_from_obs(o, "wrist")
            pts_w, valid = backproject_frame(fr_w, self.table_z)
            dx = pts_w[..., 0] - self.grasp_xy[0]
            dy = pts_w[..., 1] - self.grasp_xy[1]
            # Top handle face sits in [container_top - 0.008, container_top + 0.012]
            m = (
                valid
                & ((dx * dx + dy * dy) <= 0.028 ** 2)
                & (pts_w[..., 2] >= self.container_top - 0.008)
                & (pts_w[..., 2] <= self.container_top + 0.012)
            )
            if int(np.sum(m)) < 12:
                return None
            new_xy = np.array([float(np.median(pts_w[..., 0][m])), float(np.median(pts_w[..., 1][m]))])
            shift = float(np.linalg.norm(new_xy - self.grasp_xy))
            if shift <= 0.016:
                return new_xy
        except Exception:
            return None
        return None

    def _on_premise_resolved(self, name: str, r: Resolution):
        if name == "target_container_present" and isinstance(r.value, dict) and "xy" in r.value:
            self.grasp_xy = np.asarray(r.value["xy"], dtype=float)
            self._cur_stage = self._build_stage()
            self._changed = True

    def _choose_next_retry_approach(self, cid: int, o, reason: str, events: list[str]):
        act = self.fc.fail(f"bin_{cid}", approach=self.cur_approach_name, why=reason)
        base_xy = self.containers_by_id[cid].xy.copy()
        names = [a[0] for a in RETRY_APPROACHES]
        nxt = self.fc.next_approach(f"bin_{cid}", names)
        if act == "give_up" or nxt is None:
            # NEVER skip to a different color group (picking wrong color is instant failure)!
            # If another unpicked container exists in the SAME color group, defer cid and try sibling first.
            same_rem = self.groups[self.group_idx]["remaining"] if self.group_idx < len(self.groups) else []
            if same_rem:
                same_rem.append(cid)
                self.fc.success(f"bin_{cid}")
                self._select_next_target(o.p)
                self._cur_stage = self._build_stage()
                self._sync_orientation_mode()
                self._changed = True
                events.append(f"bin_{cid} deferred -> same-color sibling #{self.current_target_id}")
                return
            # Last container in current color group: reset approach cycle and re-detect overhead!
            self.fc.success(f"bin_{cid}")
            nxt = "recenter_overhead"

        spec = next((a for a in RETRY_APPROACHES if a[0] == nxt), RETRY_APPROACHES[1])
        self.cur_approach_name = spec[0]
        self.grasp_xy = base_xy + np.array(spec[1], dtype=float)
        self.cur_approach_dyaw = float(spec[2])
        self.cur_approach_dz = float(spec[3])
        self.needs_overhead_recenter = (spec[0] == "recenter_overhead")
        self.hover_assisted = False
        self._set_phase(
            "approach",
            events,
            f"retry bin_{cid} ({act}, {reason}) -> {self.cur_approach_name}(dxy={spec[1]}, dyaw={spec[2]:+.2f})",
        )

    def _set_phase(self, phase: str, events: list[str], msg: str):
        self.phase = phase
        self._reset_stage_counters()
        self._cur_stage = self._build_stage()
        self._sync_orientation_mode()
        self._changed = True
        events.append(msg)

    # ---- runtime interface
    def stage(self) -> Stage:
        return self._cur_stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def forced_plan(self, o):
        """Channel-potential descent on field.py for non-grasp transit & post-grasp transport stages.
        Never runs during `grasp` (100% of grasp closures belong to pi0.5 inside W_k).
        """
        if self.phase == "grasp":
            return None
        st = self._cur_stage
        grip = float(st.gripper if st.gripper is not None else o.cmd_gripper)
        if self.phase == "putdown_release":
            pts = np.repeat(np.asarray(st.goal, dtype=float)[None, :], 8, axis=0)
            return {"name": f"channel_{self.phase}", "points": pts, "grippers": [1.0] * len(pts)}
        if self.phase == "hold_done":
            pts = np.repeat(np.asarray(st.goal, dtype=float)[None, :], 12, axis=0)
            return {"name": "channel_hold_done", "points": pts, "grippers": [-1.0] * len(pts)}
        n_pts = 12 if self.phase == "approach" else 14
        pts, _ = correction_path(st, o.p, n_pts)
        return {"name": f"channel_{self.phase}", "points": pts, "grippers": [grip] * len(pts)}

    def gripper(self, o, cmd: float) -> float:
        if self.phase in ("approach", "putdown_release", "retreat"):
            return 1.0
        if self.phase in ("lift", "putdown_descend", "hold_done"):
            return -1.0
        if self.phase == "grasp" and self.grasp_xy is not None:
            if cmd < 0:
                # Guard 1: never close > 3.6cm laterally away from target (prevents grabbing neighbor!)
                if float(np.linalg.norm(o.p[:2] - self.grasp_xy[:2])) > 0.036:
                    return 1.0
                # Guard 2: never close in mid-air > 2.8cm above container top (eliminates mid-air empty closes!)
                if float(o.p[2]) > self.table_z + self.container_top + 0.028:
                    return 1.0
        return cmd

    def update(self, o) -> list[str]:
        self.last_p = np.asarray(o.p, dtype=float).copy()
        self.stage_steps += 1
        events: list[str] = []

        self.monitor.update(o, o.step)
        if self.phase == "hold_done" or self.current_target_id is None:
            return events

        xy_err = float(np.linalg.norm(o.p[:2] - self.grasp_xy[:2]))
        z_now = float(o.p[2])
        cid = self.current_target_id

        if self.phase == "approach":
            goal_z = float(self._cur_stage.goal[2])
            open_ok = o.finger >= 0.033
            if (xy_err <= 0.018 and abs(z_now - goal_z) <= 0.022 and open_ok and not self.monitor.hold) or self.stage_steps >= 75:
                if self.needs_overhead_recenter:
                    # Re-detect nearest container from overhead wrist view in case it got nudged!
                    self.needs_overhead_recenter = False
                    if o.wrist_depth is not None and o.wrist_extrinsic is not None:
                        try:
                            sc_w = pg.detect(pg.frame_from_obs(o, "wrist"))
                            cands = [ob for ob in sc_w.objects if 0.045 <= ob.top <= 0.125 and ob.area >= 12e-4]
                            if cands:
                                c0 = self.containers_by_id[cid]
                                other_xys = [oc.xy for oc in self.containers if oc.id != cid]
                                # Exclude detections that sit directly on another known static container!
                                free_cands = [
                                    ob for ob in cands
                                    if all(float(np.hypot(ob.xy[0] - ox[0], ob.xy[1] - ox[1])) > 0.032 for ox in other_xys)
                                ]
                                pool = free_cands if free_cands else cands
                                near = min(pool, key=lambda ob: float(np.hypot(ob.xy[0] - c0.xy[0], ob.xy[1] - c0.xy[1])))
                                dist = float(np.hypot(near.xy[0] - c0.xy[0], near.xy[1] - c0.xy[1]))
                                # Allow wider recovery (up to 18 cm) ONLY when candidate is strictly free of all other static bins
                                max_rec = 0.18 if free_cands else 0.072
                                if dist <= max_rec:
                                    c0.xy = np.asarray(near.xy, dtype=float)
                                    self.grasp_xy = c0.xy + np.array([-0.005, 0.0])
                                    events.append(f"overhead_recenter(d={dist*1000:.1f}mm,free={len(free_cands)})")
                        except Exception:
                            pass
                    self._set_phase("approach", events, f"overhead_recenter_{cid} -> descend")
                    return events
                # Refine handle XY only on initial direct approach (preserve explicit retry offsets!)
                if self.cur_approach_name == "direct" and xy_err <= 0.022:
                    ref_xy = self._refine_handle_xy_from_wrist(o)
                    if ref_xy is not None:
                        delta = float(np.linalg.norm(ref_xy - self.grasp_xy))
                        if 0.003 <= delta <= 0.012:
                            self.grasp_xy = ref_xy
                            events.append(f"wrist_refined_xy(+{delta*1000:.1f}mm)")
                self._set_phase("grasp", events, f"approach_{cid} ({self.cur_approach_name}) done -> grasp_{cid}")
            return events

        if self.phase == "grasp":
            # Check measured grasp confirmation on handle/upper-collar:
            # centered grasps (xy_err <= 20mm) can grip handle/collar down to z=0.033; off-center requires z >= 0.044.
            z_min_grasp = (
                max(0.033, self.table_z + self.container_top - 0.038)
                if xy_err <= 0.020
                else max(0.044, self.table_z + self.container_top - 0.028)
            )
            holding_handle = (
                o.cmd_gripper < 0
                and 0.011 <= o.finger <= 0.0355
                and z_min_grasp <= z_now <= self.table_z + self.container_top + 0.055
                and xy_err <= 0.035
            )
            if holding_handle:
                self.grasp_ok_streak += 1
                self.empty_close_streak = 0
                if self.grasp_ok_streak >= 5:
                    self.grasp_xy = np.asarray(o.p[:2], dtype=float).copy()
                    self._set_phase("lift", events, f"grasp_{cid} confirmed (f={o.finger:.4f}, z={z_now:.3f}) -> lift_{cid}")
                    return events
            else:
                self.grasp_ok_streak = 0

            # Detect empty closure OR plunging below handle height (z < 0.042 while closing!)
            bad_close = o.cmd_gripper < 0 and (o.finger < 0.009 or z_now < z_min_grasp)
            if bad_close:
                self.empty_close_streak += 1
            else:
                self.empty_close_streak = 0

            if self.empty_close_streak >= 6:
                self._choose_next_retry_approach(
                    cid, o, f"empty_close(f={o.finger:.4f},z={z_now:.3f},xy={xy_err:.3f})", events
                )
                return events

            # Hover stall assist: only when gripper is OPEN (never force-open a closing/holding grasp!)
            if self.stage_steps >= 32 and not self.hover_assisted and o.cmd_gripper > 0 and z_now > self.table_z + self.container_top + 0.030:
                self.hover_assisted = True
                self._set_phase("approach", events, f"grasp_{cid} hover_stall({self.stage_steps}) -> lower pre-grasp")
                return events

            if self.stage_steps >= 65:
                self._choose_next_retry_approach(cid, o, f"timeout(z={z_now:.3f},f={o.finger:.4f})", events)
                return events
            return events

        if self.phase == "lift":
            if o.finger < 0.009:
                self.slip_streak += 1
                if self.slip_streak >= 4:
                    self._choose_next_retry_approach(cid, o, f"lift_slipped(z={z_now:.3f},f={o.finger:.4f})", events)
                    return events
            else:
                self.slip_streak = 0

            if (z_now >= self.lift_z - 0.015 and o.finger >= 0.010) or self.stage_steps >= 55:
                self.lift_ok_streak += 1
                if self.lift_ok_streak >= 6 or self.stage_steps >= 55:
                    self.picked_ids.append(cid)
                    if self._is_last_target():
                        self._set_phase("hold_done", events, f"lift_{cid} final target complete (z={z_now:.3f}) -> hold_done")
                    else:
                        self._set_phase("putdown_descend", events, f"lift_{cid} complete (z={z_now:.3f}) -> putdown_descend_{cid}")
            return events

        if self.phase == "putdown_descend":
            # Stop descending when at putdown_z, or if container already dropped/released, or contact stalled
            if z_now <= self.putdown_z + 0.010 or o.finger < 0.008:
                self._set_phase("putdown_release", events, f"putdown_descend_{cid} reached z={z_now:.3f} -> release")
                return events
            if z_now <= self.putdown_z + 0.022 and self.stage_steps >= 18:
                self.putdown_stall_streak += 1
                if self.putdown_stall_streak >= 6:
                    self._set_phase("putdown_release", events, f"putdown_descend_{cid} contact_stall z={z_now:.3f} -> release")
                    return events
            if self.stage_steps >= 50:
                self._set_phase("putdown_release", events, f"putdown_descend_{cid} timeout z={z_now:.3f} -> release")
            return events

        if self.phase == "putdown_release":
            if o.finger >= 0.034:
                self.release_ok_streak += 1
                if self.release_ok_streak >= 4:
                    self._set_phase("retreat", events, f"putdown_release_{cid} open (f={o.finger:.4f}) -> retreat_{cid}")
                    return events
            if self.stage_steps >= 25:
                self._set_phase("retreat", events, f"putdown_release_{cid} timeout (f={o.finger:.4f}) -> retreat_{cid}")
            return events

        if self.phase == "retreat":
            if z_now >= self.retreat_z - 0.015 or self.stage_steps >= 45:
                if self._select_next_target(o.p):
                    self._cur_stage = self._build_stage()
                    self._sync_orientation_mode()
                    self._changed = True
                    events.append(f"retreat_{cid} done -> approach_{self.current_target_id}")
                else:
                    self._set_phase("hold_done", events, f"retreat_{cid} done -> hold_done")
            return events

        return events

    def ledger(self) -> dict:
        return {
            "stage": self._cur_stage.name,
            "phase": self.phase,
            "picked_ids": self.picked_ids,
            "total_targets": self.total_targets,
            "binding": self.binding_meta,
            "retries": self.fc.summary(),
            "premises": self.monitor.ledger(),
        }


# ---------------------------------------------------------------------------------------------------------
# Entrypoint: build_plus(ctx)
# ---------------------------------------------------------------------------------------------------------
def _load_video_packets(ctx) -> list[dict]:
    """Load full multi-view (front + wrist) conditioning video packets via sim.frames(), fallback to demo.npz."""
    sim = getattr(getattr(ctx, "episode", None), "sim", None)
    if sim is not None and hasattr(sim, "frames"):
        try:
            vid, _ = fetch_video(sim, log=ctx.log)
            if vid:
                return vid
        except Exception as exc:  # noqa: BLE001
            ctx.log(f"video fetch from sim failed ({exc!r}); falling back to demo.npz")
    npz_path = Path(ctx.dump) / "demo.npz"
    if npz_path.exists():
        d = np.load(npz_path)
        n = max(0, len(d["rgb"]) - 1)
        ext = np.asarray(ctx.reset["extrinsic"], dtype=float)
        K = ctx.reset.get("intrinsics")
        return [
            {
                "rgb": d["rgb"][i],
                "depth": d["depth"][i].astype(np.float64),
                "extrinsic": ext,
                "intrinsics": K,
                "wrist": None,
                "wrist_depth": None,
                "wrist_extrinsic": None,
                "wrist_intrinsics": None,
                "joints": d["joints"][i] if "joints" in d else None,
                "eef": d["eef"][i] if "eef" in d else None,
            }
            for i in range(n)
        ]
    return []


def build_plus(ctx) -> VideoUnmaskField:
    """Compile VideoUnmask task field from conditioning video, exec0 multi-view RGB-D, and VLM verification."""
    # 1. Detect all containers & tall static occluders at exec0 (overhead wrist + front)
    containers, tall_occluders, table_z = detect_exec0_layout(ctx.reset, log=ctx.log)
    if not containers:
        raise RuntimeError("No containers detected at exec0")

    # 2. Load full multi-view conditioning video and probe every container in 3D
    vid_packets = _load_video_packets(ctx)
    probe_meta = analyze_conditioning_video(vid_packets, ctx.reset, containers, table_z, log=ctx.log)

    # 3. Parse instruction and bind targets geometrically
    parsed_groups, instr_flags = parse_instruction(ctx.instruction)
    geo_groups, geo_issues = bind_targets_from_geometry(containers, parsed_groups)

    # 4. Run evidence self-checks
    needed_colors = [g["color"] for g in parsed_groups]
    n_non_empty = sum(1 for c in containers if c.cube_color != "empty")
    low_margin = [c.id for c in containers if c.cube_color != "empty" and c.color_margin < 0.45]
    few_px = [c.id for c in containers if c.cube_color != "empty" and c.max_cube_px < 35]
    checks = [
        ec.count_plausible(len(containers), lo=1, hi=30, what="containers"),
        ec.count_plausible(n_non_empty, lo=max(1, len(needed_colors)), hi=len(containers), what="revealed_cubes"),
        (len(instr_flags) == 0, instr_flags),
        (len(geo_issues) == 0, geo_issues),
        (len(low_margin) == 0, [f"low_color_margin:{low_margin}"]),
        (len(few_px) == 0, [f"few_cube_pixels:{few_px}"]),
    ]
    ev = ec.Evidence(geo_groups, *checks)

    # 5. Decide whether to invoke proactive high-effort VLM verification (COMPASS2-High policy)
    vlm_mode = str(ctx.opts.get("vlm_mode", "proactive")).lower()
    variant = os.environ.get("COMPASS_VARIANT", "").strip().lower()
    if variant in ("c1", "vlm_off", "no_vlm", "geo_only"):
        vlm_mode = "off"
    elif variant in ("vlm_on", "always"):
        vlm_mode = "always"
    lighting_anom = bool(probe_meta.get("lighting", {}).get("lighting_anomaly", False))
    non_rgb_present = any(
        c.cube_color not in ("empty", "red", "green", "blue") for c in containers
    ) or any(col not in ("red", "green", "blue") for col in needed_colors)
    is_plus_scale = len(containers) >= 5 or len(tall_occluders) > 0 or len(parsed_groups) >= 3

    vlm_reasons = list(ev.reasons)
    if lighting_anom:
        vlm_reasons.append("lighting_anomaly")
    if len(tall_occluders) > 0:
        vlm_reasons.append(f"tall_occluders:{len(tall_occluders)}")
    if non_rgb_present:
        vlm_reasons.append("non_rgb_colors_present")
    if is_plus_scale:
        vlm_reasons.append(f"proactive_plus_scale(n={len(containers)},groups={len(parsed_groups)})")

    should_call_vlm = False
    if vlm_mode == "always":
        should_call_vlm = True
    elif vlm_mode == "proactive":
        should_call_vlm = ev.uncertain or lighting_anom or len(tall_occluders) > 0 or non_rgb_present or is_plus_scale
    elif vlm_mode == "reactive":
        should_call_vlm = ev.uncertain or lighting_anom
    # vlm_mode == "off" -> False

    # 6. FallbackLadder: Evidence (when clean & non-proactive) / Proactive VLM -> Geometric memory-preserving fallback
    ladder = pr.FallbackLadder(log=ctx.log)
    vlm_groups = None
    vlm_raw = None
    route = "geometry"
    if should_call_vlm:
        vlm_raw = call_vlm_compile(ctx, vid_packets, containers, probe_meta, table_z, geo_groups, vlm_reasons)
        vlm_groups = validate_vlm_groups(vlm_raw, containers)
        if vlm_groups is not None:
            # Cross-check: warn if VLM and geometry disagree, trust high-effort VLM on color/instruction
            geo_flat = [(g["color"], sorted(g["ids"])) for g in geo_groups]
            vlm_flat = [(g["color"], sorted(g["ids"])) for g in vlm_groups]
            if geo_flat != vlm_flat:
                ctx.log(f"VLM vs Geometry diff! VLM={vlm_flat} vs GEO={geo_flat} -> using high-effort VLM")
            else:
                ctx.log(f"VLM and Geometry AGREE 100%: {vlm_flat}")
            final_groups = vlm_groups
            route = "vlm_verified"
        else:
            # VLM unavailable or not confident -> memory-preserving geometric binding via FallbackLadder
            d = ladder.decide(
                "target_groups",
                needs_memory=True,
                evidence=ev,
                heuristic=lambda: geo_groups if any(g["ids"] for g in geo_groups) else None,
                heuristic_keeps_memory=True,
                memory_guess=geo_groups,
            )
            final_groups = d.value or geo_groups
            route = f"geo_after_vlm_skip:{d.route}"
    else:
        final_groups = geo_groups
        route = "geometry_only"

    # Drop any empty groups; if everything is empty, pick first non-empty container as last-resort memory guess
    final_groups = [g for g in final_groups if g.get("ids")]
    if not final_groups:
        fallback_ids = [c.id for c in containers if c.cube_color != "empty"][:max(1, len(parsed_groups))]
        if not fallback_ids:
            fallback_ids = [containers[0].id]
        final_groups = [{"color": parsed_groups[0]["color"] if parsed_groups else "red", "ids": fallback_ids}]
        route = "emergency_fallback"

    binding_meta = {
        "route": route,
        "vlm_mode": vlm_mode,
        "vlm_called": vlm_raw is not None or (should_call_vlm and bool(os.environ.get("COMPASS_LLM_BROKER"))),
        "vlm_reasons": vlm_reasons,
        "evidence_ok": ev.ok,
        "evidence_reasons": ev.reasons,
        "geo_groups": geo_groups,
        "final_groups": final_groups,
        "n_containers": len(containers),
        "n_tall_occluders": len(tall_occluders),
        "lighting": probe_meta.get("lighting", {}),
        "ladder_counts": ladder.counts(),
    }
    ctx.log(f"binding finalized [{route}]: {final_groups}")
    return VideoUnmaskField(ctx, containers, tall_occluders, final_groups, table_z, binding_meta)
