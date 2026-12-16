"""COMPASS2-High fine skill for RoboMME-Plus SwingXtimes.

Architecture:
1. Instruction parser + geometry-first multi-view reset perception (`plus_geo` front raw/WB + wrist fusion)
   with stepped-cap button detection, lighting-anomaly detection (`light_disco`/dim/tint), `evidence_check`
   self-checks, and proactive `effort="high"` VLM verification (`AnswerSheet`).
2. Fast (~4 ms/step) plane-based `TargetDiskTracker` on front RGB-D with:
   - tight static obstacle exclusion (button + non-target cubes),
   - circle-arc center recovery under partial arm/cube occlusion,
   - dual-signal visit highlight confirmation (depth height jump + pure-red contrast, immune to `light_disco`)
     plus a bounded dead-center settled-dwell fallback.
3. Field state machine (`SwingXtimesField`) using `field.py` `Stage` + fresh per-stage `Bump` lists +
   `field.correction_path`:
   - `pick`: policy-controlled grasp closure inside `W_pick` with hover pre-positioning and `FailureCounter`
     re-perception / VLM verification after 2 empty closures;
   - `lift`: vertical clear lift while confirming `CubeHeld`;
   - `swing`: closed-loop target chasing at `swing_z` (reacting within 1 tick to reactive multi-step target
     dodges via `stage_changed()` clearing `plan`) with `PremiseMonitor` (`CubeHeld`, `TargetVisible`);
   - `putdown`: vertical exit -> guaranteed-clear empty table placement -> release -> vertical retreat;
   - `button`: closed-gripper vertical press with overhead wrist-depth + spiral refinement if a press misses.
"""
from __future__ import annotations

import math
import os
import time
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from scipy import ndimage

from field import Bump, Stage, Workspace, correction_path
from tasks import answer_sheet as asr
from tasks import evidence_check as ec
from tasks import plus_geo as pg
from tasks import plus_retry as pr
from tasks.premises import BROKEN, OK, UNKNOWN, Check, Premise, PremiseMonitor, Resolution
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="SwingXtimes",
    build_plus="tasks.swingxtimes_plus:build_plus",
    skill="swingxtimes",
    injector="tools.swingxtimes.inject:make",
    opts={
        "max_model_calls": 6,
        "reserve_steps": 140,
        "swing_z": 0.072,
        "lift_z": 0.170,
        "max_step_swing": 0.0185,
        "max_step_transit": 0.016,
        "vlm_effort": "high",
        "vlm_timeout": 110,
    },
)

# -------------------------------------------------------------------------------------------------
# Instruction parsing
# -------------------------------------------------------------------------------------------------
_WORDS_TO_INT = {
    "once": 1, "one": 1, "1": 1,
    "twice": 2, "two": 2, "2": 2,
    "thrice": 3, "three": 3, "3": 3,
    "four": 4, "4": 4,
    "five": 5, "5": 5,
    "six": 6, "6": 6,
    "seven": 7, "7": 7,
    "eight": 8, "8": 8,
    "nine": 9, "9": 9,
    "ten": 10, "10": 10,
    "eleven": 11, "11": 11,
    "twelve": 12, "12": 12,
    "thirteen": 13, "13": 13,
    "fourteen": 14, "14": 14,
    "fifteen": 15, "15": 15,
    "sixteen": 16, "16": 16,
    "seventeen": 17, "17": 17,
    "eighteen": 18, "18": 18,
    "nineteen": 19, "19": 19,
    "twenty": 20, "20": 20,
}

_KNOWN_COLORS = (
    "red", "green", "blue", "yellow", "orange", "purple", "violet",
    "magenta", "pink", "cyan", "teal", "white", "black", "grey", "gray", "brown",
)

_COLOR_ALIAS = {"gray": "grey", "violet": "purple", "teal": "cyan", "pink": "magenta"}

# Expected HSV hue centers (degrees, 0..360) for chromatic colors
_COLOR_HUE = {
    "red": 0.0, "orange": 28.0, "yellow": 55.0, "green": 120.0,
    "cyan": 180.0, "blue": 240.0, "purple": 280.0, "magenta": 315.0,
}


@dataclass
class ParsedInstruction:
    target_color: Optional[str]
    first_side: str                 # "right" or "left"
    second_side: str                # "left" or "right"
    num_repeats: int
    confident: bool
    reasons: list[str] = field(default_factory=list)


def parse_instruction(text: str) -> ParsedInstruction:
    """Parse target cube color, swing order (right/left first), and repetition count."""
    s = (text or "").lower().strip()
    reasons = []

    # 1. Color
    color = None
    m = re.search(r"pick\s+up\s+(?:the\s+)?([a-z\-]+)\s+(?:cube|block|object)", s)
    if m and m.group(1) in _KNOWN_COLORS:
        color = m.group(1)
    if color is None:
        for c in _KNOWN_COLORS:
            if re.search(rf"\b{c}\b", s):
                color = c
                break
    if color is None:
        reasons.append("no_color_in_instruction")
    else:
        color = _COLOR_ALIAS.get(color, color)

    # 2. Swing order (which target comes first)
    first_side = None
    if re.search(r"left[\s\-]+to[\s\-]+right", s):
        first_side = "left"
    elif re.search(r"right[\s\-]+to[\s\-]+left", s):
        first_side = "right"
    else:
        ml = re.search(r"\bleft(?:-side)?\s+target\b", s)
        mr = re.search(r"\bright(?:-side)?\s+target\b", s)
        if ml and mr:
            first_side = "left" if ml.start() < mr.start() else "right"
        else:
            # fallback: first mention of left vs right after "move"
            tail = s[s.find("move"):] if "move" in s else s
            ml2 = re.search(r"\bleft\b", tail)
            mr2 = re.search(r"\bright\b", tail)
            if ml2 and mr2:
                first_side = "left" if ml2.start() < mr2.start() else "right"
            elif ml2:
                first_side = "left"
            elif mr2:
                first_side = "right"
    if first_side is None:
        first_side = "right"
        reasons.append("ambiguous_swing_order")
    second_side = "left" if first_side == "right" else "right"

    # 3. Repeat count
    num_repeats = None
    # Match "... repeating ... <num> times" or "<num> times" or "once"/"twice"
    m_rep = re.search(r"repeat\w*[^,\.]*?\b(\d+|" + "|".join(_WORDS_TO_INT.keys()) + r")\b", s)
    if m_rep:
        num_repeats = _WORDS_TO_INT.get(m_rep.group(1)) or int(m_rep.group(1))
    if num_repeats is None:
        m_t = re.search(r"\b(\d+|" + "|".join(_WORDS_TO_INT.keys()) + r")\s+times?\b", s)
        if m_t:
            num_repeats = _WORDS_TO_INT.get(m_t.group(1)) or int(m_t.group(1))
    if num_repeats is None:
        if re.search(r"\bonce\b", s):
            num_repeats = 1
        elif re.search(r"\btwice\b", s):
            num_repeats = 2
        elif ("put it down" in s or "put down" in s) and ("repeat" not in s) and ("times" not in s):
            # Original repeats==1 phrasing: "move it to the right-side target, then put it down on the left-side target"
            num_repeats = 1
        else:
            num_repeats = 1
            reasons.append("ambiguous_repeat_count")

    return ParsedInstruction(
        target_color=color,
        first_side=first_side,
        second_side=second_side,
        num_repeats=int(num_repeats),
        confident=len(reasons) == 0,
        reasons=reasons,
    )


# -------------------------------------------------------------------------------------------------
# Geometry & color helpers
# -------------------------------------------------------------------------------------------------
def _rgb_to_hsv_deg(rgb) -> tuple[float, float, float]:
    r, g, b = [float(x) / 255.0 for x in rgb]
    mx, mn = max(r, g, b), min(r, g, b)
    d = mx - mn
    if d < 1e-6:
        h = 0.0
    elif mx == r:
        h = (60.0 * ((g - b) / d)) % 360.0
    elif mx == g:
        h = 60.0 * ((b - r) / d + 2.0)
    else:
        h = 60.0 * ((r - g) / d + 4.0)
    s = 0.0 if mx < 1e-6 else d / mx
    return h, s, mx


def _hue_dist(h1: float, h2: float) -> float:
    d = abs(h1 - h2) % 360.0
    return min(d, 360.0 - d)


def color_match_score(rgb, target_color: str, col_name: str | None = None) -> float:
    """Return a [0, 1] match score between an RGB triple and a canonical color name."""
    if not target_color:
        return 0.0
    tc = _COLOR_ALIAS.get(target_color.lower(), target_color.lower())
    h, s, v = _rgb_to_hsv_deg(rgb)
    if tc in ("white", "grey", "black"):
        achrom = max(0.0, 1.0 - s / 0.35)
        if tc == "white":
            val_score = max(0.0, (v - 0.55) / 0.45)
        elif tc == "black":
            val_score = max(0.0, (0.35 - v) / 0.35)
        else:
            val_score = max(0.0, 1.0 - abs(v - 0.55) / 0.45)
        return float(0.5 * achrom + 0.5 * val_score)
    if tc == "brown":
        hd = _hue_dist(h, 25.0)
        return float(max(0.0, 1.0 - hd / 35.0) * min(1.0, s / 0.25) * max(0.0, 1.0 - abs(v - 0.40) / 0.40))
    if tc in _COLOR_HUE:
        hd = _hue_dist(h, _COLOR_HUE[tc])
        # Smooth hue similarity + saturation bonus
        hue_sim = max(0.0, 1.0 - hd / 55.0)
        sat_sim = min(1.0, s / 0.30)
        val_sim = min(1.0, v / 0.18)
        bonus = 0.15 if (col_name and _COLOR_ALIAS.get(col_name, col_name) == tc) else 0.0
        return float(min(1.0, hue_sim * (0.35 + 0.65 * sat_sim) * (0.4 + 0.6 * val_sim) + bonus))
    return 0.15 if (col_name and _COLOR_ALIAS.get(col_name, col_name) == tc) else 0.0


def detect_lighting_anomaly(rgb: np.ndarray, pts_w: np.ndarray, plane: tuple[float, float, float]) -> tuple[bool, list[str]]:
    """Detect dim/bright/tinted lighting or moving colored spotlights (`light_disco`) on the table."""
    reasons = []
    if rgb is None or pts_w is None:
        return False, reasons
    a, b, c = plane
    h = pts_w[..., 2] - (a * pts_w[..., 0] + b * pts_w[..., 1] + c)
    valid = np.isfinite(pts_w[..., 2])
    tab = (
        valid & (np.abs(h) < 0.0025)
        & (pts_w[..., 0] > -0.35) & (pts_w[..., 0] < 0.25)
        & (pts_w[..., 1] > -0.38) & (pts_w[..., 1] < 0.38)
    )
    if int(tab.sum()) < 400:
        return False, reasons
    trgb = rgb[tab].astype(float)
    mean_rgb = trgb.mean(axis=0)
    brightness = float(mean_rgb.mean())
    if brightness < 95.0:
        reasons.append(f"dim_table:{brightness:.0f}")
    elif brightness > 175.0:
        reasons.append(f"bright_table:{brightness:.0f}")
    # Check color ratio anomalies vs normal wood table (normal R/B ~ 2.68)
    r_m, g_m, b_m = mean_rgb
    rb = r_m / max(b_m, 1.0)
    if rb < 1.80 or rb > 3.80 or g_m > r_m * 0.92:
        reasons.append(f"tinted_table:rb={rb:.2f}")
    # Check spatial color patch spread (detects disco spotlights even under normal brightness!)
    s_sum = np.maximum(trgb.sum(axis=1, keepdims=True), 1.0)
    chrom = trgb / s_sum
    chrom_p99 = float(np.percentile(np.linalg.norm(chrom - chrom.mean(axis=0), axis=1), 99))
    if chrom_p99 > 0.038:
        reasons.append(f"spotlight_p99:{chrom_p99:.3f}")
    return len(reasons) > 0, reasons


def _refine_top_centroid(
    pts_w: np.ndarray,
    xy: np.ndarray,
    radius: float,
    band: float = 0.005,
    z_max: float = 0.075,
) -> tuple[np.ndarray, float]:
    """Compute centroid and top z of the highest `band` metres within `radius` of `xy`, excluding robot/arm points above `z_max`."""
    valid = np.isfinite(pts_w[..., 2]) & (pts_w[..., 2] > 0.004) & (pts_w[..., 2] < z_max)
    m = valid & (np.hypot(pts_w[..., 0] - xy[0], pts_w[..., 1] - xy[1]) < radius)
    if int(m.sum()) < 8:
        return np.asarray(xy, dtype=float), 0.0
    zs = pts_w[m, 2]
    top_z = float(np.percentile(zs, 98))
    top_m = m & (pts_w[..., 2] >= top_z - band)
    if int(top_m.sum()) < 4:
        return np.asarray(xy, dtype=float), top_z
    return pts_w[top_m, :2].mean(axis=0).astype(float), top_z


def _button_profile_score(pts_w: np.ndarray, plane: tuple[float, float, float], ob) -> float:
    """Score how well an object matches the stepped cap-over-square-base 3D button geometry."""
    a, b, c = plane
    valid = np.isfinite(pts_w[..., 2])
    m = valid & (np.hypot(pts_w[..., 0] - ob.xy[0], pts_w[..., 1] - ob.xy[1]) < 0.075)
    if int(m.sum()) < 25:
        return 0.0
    h = pts_w[m, 2] - (a * pts_w[m, 0] + b * pts_w[m, 1] + c)
    # Button has base tier (~0.008..0.020) and raised cap tier (~0.022..0.050)
    above = h[h > 0.004]
    if above.size < 20:
        return 0.0
    top_h = float(np.percentile(above, 98))
    cap_frac = float(np.mean(above > top_h - 0.008))
    base_frac = float(np.mean((above > 0.004) & (above < top_h - 0.010)))
    score = 0.0
    # Large footprint (button ~45-60 cm^2 vs cube ~18-24 cm^2)
    if ob.area >= 0.0032:
        score += 1.2
    elif ob.area >= 0.0026:
        score += 0.5
    # Stepped two-tier height profile (cap is ~15-50% of pixels, base is ~25-80%)
    if 0.08 <= cap_frac <= 0.58 and base_frac >= 0.25:
        score += 1.0
    # Reasonable button height (1.6 cm .. 5.5 cm)
    if 0.016 <= top_h <= 0.055:
        score += 0.4
    # Achromatic (grey/white) bonus, mild so colored lighting doesn't break geometry
    if ob.colour.get("achromatic", False) or ob.colour.get("name") in ("grey", "white"):
        score += 0.4
    return score


@dataclass
class CubeInfo:
    id: int
    xy: np.ndarray
    top: float
    area: float
    radius: float
    col_raw: str
    col_wb: str
    rgb_raw: list[int]
    rgb_wb: list[int]
    score: float = 0.0


@dataclass
class SceneBindings:
    parsed: ParsedInstruction
    plane: tuple[float, float, float]
    target_cube: CubeInfo
    other_cubes: list[CubeInfo]
    right_disk_xy: np.ndarray
    left_disk_xy: np.ndarray
    disk_top_base: float
    disk_radius: float
    disk_area_base: float
    button_xy: np.ndarray
    button_top: float
    button_radius: float
    lighting_anomaly: bool
    lighting_reasons: list[str]
    vlm_used: bool
    evidence_reasons: list[str]
    all_objects_t0: list


# -------------------------------------------------------------------------------------------------
# Fast per-step target disk tracker + highlight detector
# -------------------------------------------------------------------------------------------------
@dataclass
class DiskTrack:
    side: str                       # "right" or "left"
    xy: np.ndarray
    vel: np.ndarray
    top_base: float                 # rolling median height when unhighlighted & unoccluded
    radius: float
    area_base: float
    last_seen_step: int = 0
    unseen_steps: int = 0
    settled_steps: int = 0
    last_move_step: int = -100
    highlighted: bool = False
    hi_delta_top: float = 0.0
    hi_pure_red: bool = False
    partial_occluded: bool = False
    dodges_observed: int = 0
    _moving: bool = False


class TargetDiskTracker:
    """Fast (~3-4 ms/step) front RGB-D tracker for the two flat circular target disks."""

    def __init__(
        self,
        plane: tuple[float, float, float],
        right_xy: np.ndarray,
        left_xy: np.ndarray,
        top_base: float,
        radius: float,
        area_base: float,
        static_obstacles: list[tuple[np.ndarray, float]],
    ):
        self.plane = tuple(float(x) for x in plane)
        self.static_obstacles = [(np.asarray(xy, dtype=float).copy(), float(r)) for xy, r in static_obstacles]
        self.tracks: dict[str, DiskTrack] = {
            "right": DiskTrack("right", np.asarray(right_xy, dtype=float).copy(), np.zeros(2), float(top_base), float(radius), float(area_base)),
            "left": DiskTrack("left", np.asarray(left_xy, dtype=float).copy(), np.zeros(2), float(top_base), float(radius), float(area_base)),
        }
        self._base_area = float(max(area_base, 0.0020))
        self._base_radius = float(np.clip(radius, 0.025, 0.075))
        self.merges = 0
        self.rescans = 0

    def set_static_obstacles(self, obs_list: list[tuple[np.ndarray, float]]):
        self.static_obstacles = [(np.asarray(xy, dtype=float).copy(), float(r)) for xy, r in obs_list]

    def _fit_partial_circle(self, comp_mask: np.ndarray, table_mask: np.ndarray, high_mask: np.ndarray, pts_w: np.ndarray, raw_xy: np.ndarray) -> np.ndarray:
        """Estimate circle center of known radius R from unoccluded outer-rim pixels."""
        # Pixels in comp_mask adjacent to table_mask (true outer edge) and NOT adjacent to high_mask (occlusion boundary)
        adj_table = ndimage.binary_dilation(table_mask, iterations=1)
        adj_high = ndimage.binary_dilation(high_mask, iterations=2)
        rim = comp_mask & adj_table & (~adj_high)
        if int(rim.sum()) < 6:
            return raw_xy
        rim_xy = pts_w[rim, :2]
        # Direction from occlusion shadow toward visible pixels
        occ = comp_mask & adj_high
        R = self._base_radius
        c = raw_xy.copy()
        if int(occ.sum()) >= 3:
            occ_xy = pts_w[occ, :2].mean(axis=0)
            # Initial guess pushed toward occlusion side by ~R/2
            v = occ_xy - rim_xy.mean(axis=0)
            vn = float(np.linalg.norm(v))
            if vn > 1e-4:
                c = raw_xy + (v / vn) * min(0.025, 0.5 * R)
        # 6 iterations of Gauss-Newton circle fit with fixed radius R
        for _ in range(6):
            diff = rim_xy - c[None, :]
            d = np.linalg.norm(diff, axis=1)
            ok = d > 1e-4
            if int(ok.sum()) < 5:
                break
            diff, d = diff[ok], d[ok]
            res = d - R
            # J = -(rim_xy - c) / d
            J = -diff / d[:, None]
            # Regularize weakly toward raw_xy so small arcs don't explode
            H = J.T @ J + 0.8 * np.eye(2)
            rhs = -(J.T @ res + 0.8 * (c - raw_xy))
            step = np.linalg.solve(H, rhs)
            c = c + step
            if float(np.linalg.norm(step)) < 5e-4:
                break
        if float(np.linalg.norm(c - raw_xy)) > R * 1.15:
            return raw_xy
        return c

    def _detect_components(self, o) -> list[dict]:
        """Extract low flat disk candidates from front RGB-D."""
        pts_w = pg.backproject(o.depth, o.extrinsic, pg.K_DEFAULT)
        a, b, c = self.plane
        valid = np.isfinite(pts_w[..., 2])
        x, y, z = pts_w[..., 0], pts_w[..., 1], pts_w[..., 2]
        h = z - (a * x + b * y + c)

        roi = valid & (x > -0.45) & (x < 0.35) & (y > -0.45) & (y < 0.45)
        table_mask = roi & (np.abs(h) <= 0.0022)
        high_mask = roi & (h > 0.022)
        disk_mask = roi & (h >= 0.0026) & (h <= 0.0180)

        # Exclude tight static obstacle footprints (button + static non-target cubes)
        for oxy, orad in self.static_obstacles:
            disk_mask &= (np.hypot(x - oxy[0], y - oxy[1]) > orad)

        labels, n_comp = ndimage.label(disk_mask, structure=np.ones((3, 3), dtype=int))
        cands = []
        if n_comp == 0:
            return cands

        counts = np.bincount(labels.ravel())
        for cid in range(1, n_comp + 1):
            npix = int(counts[cid])
            if npix < 7:
                continue
            cm = labels == cid
            xy_pts = pts_w[cm, :2]
            h_pts = h[cm]
            # Approximate world area from bounding box / pixel density
            dx = float(xy_pts[:, 0].max() - xy_pts[:, 0].min())
            dy = float(xy_pts[:, 1].max() - xy_pts[:, 1].min())
            if dx > 0.16 or dy > 0.16:
                continue
            # Estimate area from median pixel spacing (~2.5-4mm in front view -> ~1.1e-5 m^2/px)
            # More accurately: use world 4mm grid cell count
            gx = np.floor(xy_pts[:, 0] / 0.004).astype(int)
            gy = np.floor(xy_pts[:, 1] / 0.004).astype(int)
            n_cells = len(set(zip(gx.tolist(), gy.tolist())))
            area = n_cells * (0.004 ** 2)
            if area < 0.00045 or area > 0.016:
                continue

            raw_xy = xy_pts.mean(axis=0).astype(float)
            partial = False
            if area < 0.72 * self._base_area and bool((ndimage.binary_dilation(cm, iterations=2) & high_mask).any()):
                xy = self._fit_partial_circle(cm, table_mask, high_mask, pts_w, raw_xy)
                partial = True
            else:
                xy = raw_xy

            top_med = float(np.median(h_pts))
            top_p85 = float(np.percentile(h_pts, 85))
            rgb_pts = o.rgb[cm].astype(float)
            med_rgb = np.median(rgb_pts, axis=0)
            # Also check top-red quartile in case part of disk is shaded or has concentric white rings
            r_c, g_c, b_c = rgb_pts[:, 0], rgb_pts[:, 1], rgb_pts[:, 2]
            pure_red_px = (r_c >= 110.0) & (g_c <= 35.0) & (b_c <= 35.0) & (r_c >= 3.2 * np.maximum(g_c, b_c) + 20.0)
            pure_red_frac = float(np.mean(pure_red_px))
            cands.append({
                "xy": xy,
                "raw_xy": raw_xy,
                "area": area,
                "npix": npix,
                "top_med": top_med,
                "top_p85": top_p85,
                "med_rgb": med_rgb,
                "pure_red_frac": pure_red_frac,
                "partial": partial,
            })
        return cands

    def update(self, o, step: int) -> dict[str, dict]:
        """Update both disk tracks from current StepObs. Returns per-side step diagnostics."""
        cands = self._detect_components(o)
        sides = ["right", "left"]
        # Predict expected positions
        preds = {s: self.tracks[s].xy for s in sides}
        gates = {s: min(0.24, 0.14 + 0.015 * self.tracks[s].unseen_steps) for s in sides}

        # Optimal assignment of up to 2 tracks to cands
        assigned: dict[str, Optional[dict]] = {"right": None, "left": None}
        if len(cands) == 1:
            d_r = float(np.linalg.norm(cands[0]["xy"] - preds["right"]))
            d_l = float(np.linalg.norm(cands[0]["xy"] - preds["left"]))
            if d_r <= d_l and d_r <= gates["right"]:
                assigned["right"] = cands[0]
            elif d_l <= gates["left"]:
                assigned["left"] = cands[0]
        elif len(cands) >= 2:
            # Find best pair (i != j) minimizing total distance
            best_cost = 1e9
            best_pair = (None, None)
            # Also allow assigning only one track if the other is unseen
            for i in range(len(cands)):
                dr = float(np.linalg.norm(cands[i]["xy"] - preds["right"]))
                if dr <= gates["right"] and dr + 0.30 < best_cost:
                    best_cost = dr + 0.30
                    best_pair = (i, None)
                dl = float(np.linalg.norm(cands[i]["xy"] - preds["left"]))
                if dl <= gates["left"] and dl + 0.30 < best_cost:
                    best_cost = dl + 0.30
                    best_pair = (None, i)
            for i in range(len(cands)):
                dr = float(np.linalg.norm(cands[i]["xy"] - preds["right"]))
                if dr > gates["right"]:
                    continue
                for j in range(len(cands)):
                    if i == j:
                        continue
                    dl = float(np.linalg.norm(cands[j]["xy"] - preds["left"]))
                    if dl > gates["left"]:
                        continue
                    cost = dr + dl
                    if cost < best_cost:
                        best_cost = cost
                        best_pair = (i, j)
            if best_pair[0] is not None:
                assigned["right"] = cands[best_pair[0]]
            if best_pair[1] is not None:
                assigned["left"] = cands[best_pair[1]]

        diag = {}
        for s in sides:
            tr = self.tracks[s]
            c = assigned[s]
            if c is None:
                tr.unseen_steps += 1
                tr.highlighted = False
                tr.partial_occluded = True
                diag[s] = {"seen": False, "unseen": tr.unseen_steps, "xy": tr.xy.round(4).tolist()}
                continue

            old_xy = tr.xy.copy()
            new_xy = c["xy"]
            disp = float(np.linalg.norm(new_xy - old_xy))
            # Smooth sub-1cm jitter (from depth noise or partial occlusion) while reacting immediately to real dodges
            if disp < 0.011:
                tr.xy = 0.65 * tr.xy + 0.35 * new_xy
                disp = float(np.linalg.norm(tr.xy - old_xy))
            elif c["partial"] and disp < 0.016:
                tr.xy = 0.7 * tr.xy + 0.3 * new_xy
                disp = float(np.linalg.norm(tr.xy - old_xy))
            else:
                tr.xy = new_xy.copy()
            tr.vel = tr.xy - old_xy
            tr.last_seen_step = step
            tr.unseen_steps = 0
            tr.partial_occluded = bool(c["partial"])

            # Track dodge motion & settling (real dodges move ~15mm/step -> 60mm in 4 ticks)
            if disp >= 0.0085 and (not c["partial"] or disp >= 0.018):
                if not tr._moving:
                    tr._moving = True
                    tr.dodges_observed += 1
                tr.last_move_step = step
                tr.settled_steps = 0
            else:
                if tr._moving and disp < 0.004:
                    tr._moving = False
                tr.settled_steps += 1

            # Dual-signal highlight detection (depth height jump + pure-red fraction, immune to light_disco!)
            delta_top = float(c["top_p85"] - tr.top_base)
            is_depth_hi = delta_top >= 0.00095
            is_pure_red = c["pure_red_frac"] >= 0.32
            # True highlight has BOTH +1.5mm depth jump AND pure red (R>=110, G<=35, B<=35).
            # Accept depth_hi alone (immune to greyscale/recolor/disco!) OR (pure_red with mild depth rise >= 0.35mm).
            tr.hi_delta_top = delta_top
            tr.hi_pure_red = is_pure_red
            is_ultra_red = (c["pure_red_frac"] >= 0.58)
            tr.highlighted = bool(is_depth_hi or (is_pure_red and delta_top >= 0.00035) or is_ultra_red)

            # Slowly update baseline top_base only when unhighlighted & unoccluded
            if not tr.highlighted and not c["partial"] and abs(delta_top) < 0.0008:
                tr.top_base = 0.96 * tr.top_base + 0.04 * float(c["top_p85"])

            diag[s] = {
                "seen": True,
                "xy": tr.xy.round(4).tolist(),
                "disp": round(disp, 4),
                "delta_top": round(delta_top, 4),
                "pure_red": round(c["pure_red_frac"], 2),
                "hi": tr.highlighted,
                "partial": tr.partial_occluded,
                "settled": tr.settled_steps,
            }
        return diag

    def full_rescan(self, o, step: int) -> bool:
        """Fallback full plus_geo scan when a disk jumped outside the fast gate."""
        self.rescans += 1
        fr = pg.frame_from_obs(o, "front")
        sc = pg.detect(fr, h_min=0.0025)
        disks = [ob for ob in sc.objects if 0.0020 <= ob.top <= 0.017 and 0.0010 <= ob.area <= 0.015]
        # Exclude static obstacles
        clean = []
        for ob in disks:
            oxy = np.asarray(ob.xy, dtype=float)
            if any(np.linalg.norm(oxy - sxy) < srad for sxy, srad in self.static_obstacles):
                continue
            clean.append(ob)
        if len(clean) == 2:
            # Match to right/left minimizing total displacement (or by y if both lost)
            p0, p1 = np.asarray(clean[0].xy, dtype=float), np.asarray(clean[1].xy, dtype=float)
            r_old, l_old = self.tracks["right"].xy, self.tracks["left"].xy
            c_keep = np.linalg.norm(p0 - r_old) + np.linalg.norm(p1 - l_old)
            c_swap = np.linalg.norm(p1 - r_old) + np.linalg.norm(p0 - l_old)
            if c_keep <= c_swap:
                self.tracks["right"].xy, self.tracks["left"].xy = p0, p1
            else:
                self.tracks["right"].xy, self.tracks["left"].xy = p1, p0
            for s in ("right", "left"):
                self.tracks[s].unseen_steps = 0
                self.tracks[s].last_seen_step = step
            return True
        return False

    def health(self) -> dict:
        return {
            "started": True,
            "merges": self.merges,
            "lost": sum(1 for t in self.tracks.values() if t.unseen_steps > 15),
            "tracks": {
                s: {
                    "unseen": t.unseen_steps,
                    "xy": t.xy.round(4).tolist(),
                    "dodges": t.dodges_observed,
                }
                for s, t in self.tracks.items()
            },
        }


# -------------------------------------------------------------------------------------------------
# Premises (tasks/premises.py)
# -------------------------------------------------------------------------------------------------
class CubeHeldPremise(Premise):
    """During lift/swing/putdown, the target cube must remain grasped between the gripper fingers."""
    name = "cube_held"
    cost = 0
    stale_after = None

    def __init__(self, field_ref):
        self.field_ref = field_ref
        self._empty_streak = 0

    def check(self, o, step):
        if not self.field_ref.expects_holding():
            self._empty_streak = 0
            return Check(OK)
        if o.finger < 0.0045:
            self._empty_streak += 1
            if self._empty_streak >= 3:
                return Check(BROKEN, f"gripper closed empty (finger={o.finger:.4f})")
            return Check(UNKNOWN, f"low finger reading {o.finger:.4f} ({self._empty_streak}/3)")
        self._empty_streak = 0
        return Check(OK)

    def resolve(self, window):
        # Mechanical resolution: trigger re-localize & re-grasp
        return Resolution(True, "re_grasp", "evidence:cube_dropped")

    def best_guess(self, window):
        return Resolution(True, "re_grasp", "best_guess:re_grasp")


class TargetTrackedPremise(Premise):
    """During swing stages, the active target disk must remain tracked (re-scan if lost)."""
    name = "target_tracked"
    cost = 0
    stale_after = 14

    def __init__(self, field_ref):
        self.field_ref = field_ref

    def check(self, o, step):
        side = self.field_ref.active_swing_side()
        if side is None:
            return Check(OK)
        tr = self.field_ref.tracker.tracks[side]
        if tr.unseen_steps == 0:
            return Check(OK)
        if tr.unseen_steps >= 14:
            return Check(BROKEN, f"{side} target unseen for {tr.unseen_steps} steps")
        return Check(UNKNOWN, f"{side} target occluded ({tr.unseen_steps} steps)")

    def resolve(self, window):
        if not window.frames:
            return None
        step, o = window.frames[-1]
        if self.field_ref.tracker.full_rescan(o, step):
            side = self.field_ref.active_swing_side()
            return Resolution(True, self.field_ref.tracker.tracks[side].xy.tolist(), "evidence:full_rescan")
        return None

    def best_guess(self, window):
        side = self.field_ref.active_swing_side() or "right"
        return Resolution(True, self.field_ref.tracker.tracks[side].xy.tolist(), "best_guess:last_seen")


# -------------------------------------------------------------------------------------------------
# Reset scene classification + proactive high-effort VLM binding
# -------------------------------------------------------------------------------------------------
def _frame_from_reset(reset_pkt: dict, cam: str = "front") -> Optional[pg.Frame]:
    if cam == "front":
        rgb, depth, ext = reset_pkt.get("rgb"), reset_pkt.get("depth"), reset_pkt.get("extrinsic")
        K = reset_pkt.get("intrinsics")
    else:
        rgb, depth, ext = reset_pkt.get("wrist"), reset_pkt.get("wrist_depth"), reset_pkt.get("wrist_extrinsic")
        K = reset_pkt.get("wrist_intrinsics")
    if rgb is None or depth is None or ext is None:
        return None
    return pg.Frame(
        rgb=rgb, depth=depth, extrinsic=ext, K=K,
        q=reset_pkt.get("joints"), eef=reset_pkt.get("eef"),
        finger=float(reset_pkt.get("finger", 0.04)), cam=cam, step=0,
    )


def classify_reset_scene(
    reset_pkt: dict,
    instruction: str,
    sheet: Optional[asr.AnswerSheet] = None,
    log=None,
    vlm_force: bool = False,
) -> SceneBindings:
    """Detect and classify cubes, target disks, and button at reset; call high-effort VLM if uncertain."""
    parsed = parse_instruction(instruction)
    fr_front = _frame_from_reset(reset_pkt, "front")
    fr_wrist = _frame_from_reset(reset_pkt, "wrist")
    if fr_front is None:
        raise RuntimeError("reset packet missing front RGB-D")

    sc_f = pg.detect(fr_front, h_min=0.0025)
    sc_wb = pg.detect(fr_front, h_min=0.0025, white_balance=True)
    sc_w = pg.detect(fr_wrist, h_min=0.0025) if fr_wrist is not None else None
    plane = sc_f.plane if sc_f.plane is not None else (0.0, 0.0, 0.0)

    pts_f = pg.backproject(fr_front.depth, fr_front.extrinsic, fr_front.K)
    pts_w = pg.backproject(fr_wrist.depth, fr_wrist.extrinsic, fr_wrist.K) if fr_wrist is not None else None
    light_anom, light_reasons = detect_lighting_anomaly(fr_front.rgb, pts_f, plane)

    objs = list(sc_f.objects)
    # Match WB objects by xy proximity
    wb_by_id = {}
    for ob in objs:
        best_wb = min(sc_wb.objects, key=lambda w: np.linalg.norm(np.asarray(w.xy) - np.asarray(ob.xy)), default=None)
        if best_wb is not None and np.linalg.norm(np.asarray(best_wb.xy) - np.asarray(ob.xy)) < 0.03:
            wb_by_id[ob.id] = best_wb

    # Match wrist objects by xy proximity (wrist overhead gives sub-3mm accuracy!)
    wrist_by_id = {}
    if sc_w is not None:
        for ob in objs:
            best_w = min(sc_w.objects, key=lambda w: np.linalg.norm(np.asarray(w.xy) - np.asarray(ob.xy)), default=None)
            if best_w is not None and np.linalg.norm(np.asarray(best_w.xy) - np.asarray(ob.xy)) < 0.035:
                wrist_by_id[ob.id] = best_w

    # 1. Separate low flat target disks (top <= 0.0175m)
    disk_cands = [ob for ob in objs if 0.0018 <= ob.top <= 0.0175 and 0.0008 <= ob.area <= 0.0160]
    if len(disk_cands) < 2:
        sc_low = pg.detect(fr_front, h_min=0.0018)
        extra = [ob for ob in sc_low.objects if 0.0015 <= ob.top <= 0.0185 and 0.0008 <= ob.area <= 0.0160]
        if len(extra) >= len(disk_cands):
            disk_cands = extra

    # If > 2 flat candidates, prefer round compact ones around 15-90 cm^2
    if len(disk_cands) > 2:
        def _disk_rank(ob):
            aspect = max(ob.length, ob.width) / max(min(ob.length, ob.width), 1e-3)
            return (0 if ob.shape == "round" else 1, abs(ob.area - 0.0050) + 0.002 * max(0.0, aspect - 1.3))
        disk_cands = sorted(disk_cands, key=_disk_rank)[:2]

    disk_ids = {ob.id for ob in disk_cands}
    tall_objs = [ob for ob in objs if ob.id not in disk_ids and ob.top > 0.016]

    # 2. Identify the stop button among tall_objs
    btn_scores = [(ob, _button_profile_score(pts_f, plane, ob)) for ob in tall_objs]
    btn_scores.sort(key=lambda kv: kv[1], reverse=True)
    btn_obj = btn_scores[0][0] if btn_scores else None
    btn_margin = (btn_scores[0][1] - btn_scores[1][1]) if len(btn_scores) >= 2 else (btn_scores[0][1] if btn_scores else 0.0)

    # 3. Remaining tall objects are cubes
    cube_objs = [ob for ob in tall_objs if btn_obj is None or ob.id != btn_obj.id]

    # Build CubeInfo with multi-view color scoring
    cubes: list[CubeInfo] = []
    for ob in cube_objs:
        wob = wrist_by_id.get(ob.id)
        wbob = wb_by_id.get(ob.id)
        # Prefer wrist xy if available (no oblique x-shift), else top-face centroid from front
        if wob is not None and pts_w is not None:
            c_xy, _ = _refine_top_centroid(pts_w, np.asarray(wob.xy), radius=0.055, band=0.006)
        else:
            c_xy, _ = _refine_top_centroid(pts_f, np.asarray(ob.xy), radius=0.055, band=0.006)
            # Small oblique depth bias correction (-4mm in x) only when front-only
            c_xy = c_xy + np.array([-0.004, 0.0])

        rgb_raw = list(ob.colour["rgb"])
        rgb_wb = list(wbob.colour["rgb"]) if wbob is not None else rgb_raw
        col_raw = ob.colour["name"]
        col_wb = wbob.colour["name"] if wbob is not None else col_raw

        s_raw = color_match_score(rgb_raw, parsed.target_color or "", col_raw)
        s_wb = color_match_score(rgb_wb, parsed.target_color or "", col_wb)
        s_w = color_match_score(wob.colour["rgb"], parsed.target_color or "", wob.colour["name"]) if wob is not None else s_raw
        # Under lighting anomaly, trust white-balanced + wrist more
        score = (0.25 * s_raw + 0.45 * s_wb + 0.30 * s_w) if light_anom else (0.45 * s_raw + 0.25 * s_wb + 0.30 * s_w)
        cubes.append(CubeInfo(
            id=ob.id, xy=c_xy, top=float(ob.top), area=float(ob.area),
            radius=float(max(ob.length, ob.width) * 0.5),
            col_raw=col_raw, col_wb=col_wb, rgb_raw=rgb_raw, rgb_wb=rgb_wb, score=score,
        ))
    cubes.sort(key=lambda c: c.score, reverse=True)

    # 4. Evidence self-checks
    ev_reasons = []
    ok_d, r_d = ec.count_plausible(len(disk_cands), expected=2, tol=0, what="target_disks")
    if not ok_d:
        ev_reasons.extend(r_d)
    ok_b, r_b = ec.count_plausible(1 if btn_obj is not None else 0, expected=1, tol=0, what="button")
    if not ok_b:
        ev_reasons.extend(r_b)
    if btn_margin < 0.45 and len(tall_objs) >= 2:
        ev_reasons.append(f"button_margin_low:{btn_margin:.2f}")
    ok_c, r_c = ec.count_plausible(len(cubes), lo=1, hi=12, what="cubes")
    if not ok_c:
        ev_reasons.extend(r_c)
    if not parsed.confident:
        ev_reasons.extend(parsed.reasons)

    # Check cube color ambiguity when multiple cubes exist
    cube_ambiguous = False
    if len(cubes) >= 2:
        top_s = cubes[0].score
        sec_s = cubes[1].score
        if top_s < 0.60:
            cube_ambiguous = True
            ev_reasons.append(f"low_top_cube_score:{top_s:.2f}")
        if top_s - sec_s < 0.45:
            cube_ambiguous = True
            ev_reasons.append(f"close_cube_scores:{top_s:.2f}_vs_{sec_s:.2f}")
        if light_anom:
            cube_ambiguous = True
            ev_reasons.append("multi_cube_under_lighting_anomaly")
        if len(cubes) >= 4:
            cube_ambiguous = True
            ev_reasons.append(f"high_cube_clutter:{len(cubes)}")
        if parsed.target_color not in ("red", "green", "blue"):
            cube_ambiguous = True
            ev_reasons.append(f"unseen_target_color:{parsed.target_color}")
        if any(c.col_raw != c.col_wb for c in cubes):
            cube_ambiguous = True
            ev_reasons.append("raw_vs_wb_color_disagreement")
    elif len(cubes) == 1 and parsed.target_color and cubes[0].score < 0.25 and not light_anom:
        ev_reasons.append(f"single_cube_color_mismatch:{cubes[0].col_raw}_vs_{parsed.target_color}")

    # 5. Proactive high-effort VLM verification whenever evidence is uncertain or ambiguous
    vlm_used = False
    need_vlm = vlm_force or bool(ev_reasons) or cube_ambiguous
    if need_vlm and sheet is not None and len(objs) >= 2:
        if log:
            log(f"reset evidence triggers high-effort VLM check: {ev_reasons or ['forced']}")
        keys = []
        if fr_wrist is not None:
            keys.append(("wrist camera overhead view at reset", fr_wrist.rgb))
        # Ask for target cube ID if multi-cube or low confidence
        if (cube_ambiguous or len(cubes) == 0 or vlm_force) and len(objs) >= 1:
            q = (
                f"Task instruction: {instruction}\n"
                f"Which numbered object is the {parsed.target_color or 'target'} cube to pick up? "
                f"Remember colored disco lights or ambient tints may cast colored patches on objects; "
                f"judge the cube's intrinsic color and compact cube shape (not the flat circular target disks or the square white/grey stop button)."
            )
            hint = f"geometric top candidate: {cubes[0].id} ({cubes[0].col_wb})" if cubes else ""
            ans = sheet.ask(q, candidates=objs, current=fr_front.rgb, keys=keys, hint=hint, n_answers=1, crops=1)
            vlm_used = True
            if ans.ok and ans.ids:
                vid = ans.ids[0]
                match = [c for c in cubes if c.id == vid]
                if match:
                    chosen = match[0]
                    cubes = [chosen] + [c for c in cubes if c.id != vid]
                    if log:
                        log(f"VLM selected target cube #{vid} ({ans.reason})")
                else:
                    # VLM picked an object we had classified as button or disk -> re-bind!
                    ob_v = next((o for o in objs if o.id == vid), None)
                    if ob_v is not None:
                        c_xy, _ = _refine_top_centroid(pts_f, np.asarray(ob_v.xy), radius=0.055, band=0.006)
                        chosen = CubeInfo(
                            id=ob_v.id, xy=c_xy + np.array([-0.004, 0.0]), top=float(ob_v.top),
                            area=float(ob_v.area), radius=float(max(ob_v.length, ob_v.width) * 0.5),
                            col_raw=ob_v.colour["name"], col_wb=ob_v.colour["name"],
                            rgb_raw=list(ob_v.colour["rgb"]), rgb_wb=list(ob_v.colour["rgb"]), score=1.0,
                        )
                        cubes = [chosen] + [c for c in cubes if c.id != vid]
                        if btn_obj is not None and btn_obj.id == vid:
                            btn_obj = next((o for o in tall_objs if o.id != vid), None)
                        if log:
                            log(f"VLM overrode classification -> target cube #{vid} ({ans.reason})")
        # If button or target disks were uncertain, verify them too
        if (not ok_b or btn_margin < 0.45) and len(objs) >= 2:
            q_btn = "Which numbered object is the stop button (square base with raised circular cap)?"
            ans_b = sheet.ask(q_btn, candidates=objs, current=fr_front.rgb, keys=keys, n_answers=1, crops=1)
            vlm_used = True
            if ans_b.ok and ans_b.ids:
                bid = ans_b.ids[0]
                ob_b = next((o for o in objs if o.id == bid), None)
                if ob_b is not None:
                    btn_obj = ob_b
                    cubes = [c for c in cubes if c.id != bid]
                    if log:
                        log(f"VLM selected button #{bid} ({ans_b.reason})")

        if not ok_d and len(objs) >= 2:
            q_dk = "Which TWO numbered objects are the two flat circular target disks on the table? List both IDs."
            ans_d = sheet.ask(q_dk, candidates=objs, current=fr_front.rgb, keys=keys, n_answers=2, crops=1)
            vlm_used = True
            if ans_d.ok and len(ans_d.ids) == 2:
                d_objs = [o for o in objs if o.id in ans_d.ids]
                if len(d_objs) == 2:
                    disk_cands = d_objs
                    if log:
                        log(f"VLM selected target disks {ans_d.ids} ({ans_d.reason})")

    if len(disk_cands) < 2:
        raise RuntimeError(f"found only {len(disk_cands)} target disks at reset")
    if btn_obj is None:
        raise RuntimeError("stop button not found at reset")
    if not cubes:
        raise RuntimeError("no cubes found at reset")

    # Sort the 2 target disks by world y: smaller y = right-side target, larger y = left-side target
    disk_cands.sort(key=lambda o: float(o.xy[1]))
    right_disk, left_disk = disk_cands[0], disk_cands[1]

    # Refine disk centers from wrist view if available
    def _disk_xy(ob):
        wob = wrist_by_id.get(ob.id)
        return np.asarray(wob.xy, dtype=float) if wob is not None else np.asarray(ob.xy, dtype=float)

    right_xy = _disk_xy(right_disk)
    left_xy = _disk_xy(left_disk)
    disk_top_base = float(0.5 * (right_disk.top + left_disk.top))
    disk_area_base = float(0.5 * (right_disk.area + left_disk.area))
    disk_radius = float(math.sqrt(max(disk_area_base, 0.0015) / math.pi))

    # Refine button cap centroid (prefer wrist overhead cap if seen)
    wb_btn = wrist_by_id.get(btn_obj.id)
    if wb_btn is not None and pts_w is not None:
        btn_xy, btn_top_w = _refine_top_centroid(pts_w, np.asarray(wb_btn.xy), radius=0.070, band=0.005)
        btn_top = float(btn_obj.top) if btn_top_w <= 0.01 else float(btn_top_w - (plane[0] * btn_xy[0] + plane[1] * btn_xy[1] + plane[2]))
    else:
        btn_xy, _ = _refine_top_centroid(pts_f, np.asarray(btn_obj.xy), radius=0.070, band=0.005)
        btn_xy = btn_xy + np.array([-0.005, 0.0])
        btn_top = float(btn_obj.top)
    btn_radius = float(max(btn_obj.length, btn_obj.width) * 0.5)

    return SceneBindings(
        parsed=parsed,
        plane=plane,
        target_cube=cubes[0],
        other_cubes=cubes[1:],
        right_disk_xy=right_xy,
        left_disk_xy=left_xy,
        disk_top_base=disk_top_base,
        disk_radius=disk_radius,
        disk_area_base=disk_area_base,
        button_xy=btn_xy,
        button_top=btn_top,
        button_radius=btn_radius,
        lighting_anomaly=light_anom,
        lighting_reasons=light_reasons,
        vlm_used=vlm_used,
        evidence_reasons=ev_reasons,
        all_objects_t0=objs,
    )


# -------------------------------------------------------------------------------------------------
# Task Field (SwingXtimesField)
# -------------------------------------------------------------------------------------------------
class SwingXtimesField:
    """Closed-loop COMPASS2-High field for SwingXtimes."""

    def __init__(self, ctx, bindings: SceneBindings, sheet: asr.AnswerSheet):
        self.ctx = ctx
        self.log = ctx.log
        self.b = bindings
        self.sheet = sheet
        self.opts = ctx.opts

        self.num_repeats = bindings.parsed.num_repeats
        self.total_visits = 2 * self.num_repeats
        self.first_side = bindings.parsed.first_side
        self.second_side = bindings.parsed.second_side

        self.swing_z = float(np.clip(max(float(self.opts.get("swing_z", 0.072)), bindings.target_cube.top * 0.5 + 0.050), 0.068, 0.095))
        self.lift_z = float(self.opts.get("lift_z", 0.170))
        self.max_step_swing = float(self.opts.get("max_step_swing", 0.0185))
        self.max_step_transit = float(self.opts.get("max_step_transit", 0.016))

        # Dynamic state
        self.cube_init_xy = bindings.target_cube.xy.copy()
        self.cube_xy = bindings.target_cube.xy.copy()
        self.cube_top = bindings.target_cube.top
        self.cube_r = bindings.target_cube.radius
        self.other_cubes = [CubeInfo(**vars(c)) for c in bindings.other_cubes]
        self.btn_xy = bindings.button_xy.copy()
        self.btn_top = bindings.button_top
        self.btn_r = bindings.button_radius
        self.drop_xy = self.cube_init_xy.copy()

        # Static obstacle list for disk tracker (button + non-target cubes; tight radii)
        static_obs = [(self.btn_xy, self.btn_r + 0.005)] + [(c.xy, c.radius + 0.005) for c in self.other_cubes]
        self.tracker = TargetDiskTracker(
            plane=bindings.plane,
            right_xy=bindings.right_disk_xy,
            left_xy=bindings.left_disk_xy,
            top_base=bindings.disk_top_base,
            radius=bindings.disk_radius,
            area_base=bindings.disk_area_base,
            static_obstacles=static_obs,
        )

        # Stage machine
        self.phase = "pick"          # pick -> lift -> swing -> putdown -> button -> swing_high -> swing_chase -> putdown_lift -> putdown_move -> putdown_down -> putdown_open -> putdown_retreat -> btn_approach -> btn_press -> btn_retry_lift
        self.visit_idx = 0
        self.phase_step = 0
        self._changed = True
        self._stage: Optional[Stage] = None

        # Grasp & retry bookkeeping
        self._grasp_streak = 0
        self._empty_close_streak = 0
        self._in_ws_steps = 0
        self._pick_prepos_count = 0
        self._pick_retreat_steps = 0
        self._pick_reject_streak = 0
        self.policy_resets = 0
        self.fail_counter = pr.FailureCounter(reperceive_after=2, give_up_after=6, log=ctx.log)

        # Swing confirmation bookkeeping
        self._last_goal_xy = self.tracker.tracks[self.first_side].xy.copy()
        self._center_dwell = 0
        self._hi_seen_streak = 0
        self._putdown_open_streak = 0
        self._btn_attempts = 0
        self._btn_stall_steps = 0
        self._pick_reject_streak = 0
        self._btn_last_z = 1.0
        self._btn_offsets = [
            np.array([0.0, 0.0]),
            np.array([0.012, 0.0]),
            np.array([-0.012, 0.0]),
            np.array([0.0, 0.012]),
            np.array([0.0, -0.012]),
        ]
        self.visit_log = []

        # Premise monitor
        self.monitor = PremiseMonitor(
            [CubeHeldPremise(self), TargetTrackedPremise(self)],
            step_limit=ctx.step_limit,
            reserve=int(self.opts.get("reserve_steps", 140)),
            rebuild=self._rebuild,
            on_resolved=self._on_resolved,
            log=ctx.log,
            trace=ctx.trace,
        )

        self._rebuild_stage()

    # ---- helpers for premises
    def expects_holding(self) -> bool:
        return self.phase in ("lift", "swing_high", "swing_chase", "putdown_lift", "putdown_move", "putdown_down")

    def active_swing_side(self) -> Optional[str]:
        if self.phase in ("swing_high", "swing_chase"):
            return self.first_side if (self.visit_idx % 2 == 0) else self.second_side
        return None

    def _policy_pick_prompt(self) -> str:
        c = self.b.parsed.target_color or self.b.target_cube.col_wb or "red"
        # pi0.5 was trained on red/green/blue prompts; if a non-RGB unseen color hovers/retries, fall back to generic
        if c not in ("red", "green", "blue") and (self.policy_resets >= 1 or self._pick_prepos_count >= 1):
            return "pick up the cube"
        return f"pick up the {c} cube"

    def _fresh_bumps(self, include_other_target: bool = False, include_placed_cube: bool = False, tight_z: bool = False) -> list[Bump]:
        """Always construct FRESH Bump objects per stage (Stage.__post_init__ mutates kappa in place)."""
        bumps = []
        z_pad_btn = 0.018 if tight_z else 0.035
        z_pad_cube = 0.016 if tight_z else 0.030
        xy_pad = 0.016 if tight_z else 0.024
        # Button bump (avoid accidental early press!)
        bumps.append(Bump(
            "button",
            np.array([self.btn_xy[0], self.btn_xy[1], self.btn_top * 0.5]),
            np.array([self.btn_r + xy_pad, self.btn_r + xy_pad, self.btn_top * 0.5 + z_pad_btn]),
            weight=1.5,
        ))
        # Non-target cubes
        for i, oc in enumerate(self.other_cubes):
            bumps.append(Bump(
                f"other_cube_{i}",
                np.array([oc.xy[0], oc.xy[1], oc.top * 0.5]),
                np.array([oc.radius + xy_pad, oc.radius + xy_pad, oc.top * 0.5 + z_pad_cube]),
                weight=1.3,
            ))
        if include_other_target:
            side = self.active_swing_side()
            if side is not None:
                other = "left" if side == "right" else "right"
                oxy = self.tracker.tracks[other].xy
                bumps.append(Bump(
                    f"wrong_target_{other}",
                    np.array([oxy[0], oxy[1], 0.055]),
                    np.array([0.055, 0.055, 0.065]),
                    weight=1.4,
                ))
        if include_placed_cube:
            bumps.append(Bump(
                "placed_cube",
                np.array([self.drop_xy[0], self.drop_xy[1], self.cube_top * 0.5]),
                np.array([self.cube_r + 0.025, self.cube_r + 0.025, self.cube_top * 0.5 + 0.035]),
                weight=1.3,
            ))
        return bumps

    def _clamp_xy(self, xy: np.ndarray) -> np.ndarray:
        return np.array([
            float(np.clip(xy[0], -0.40, 0.25)),
            float(np.clip(xy[1], -0.40, 0.40)),
        ], dtype=float)

    def _choose_drop_spot(self, cur_p: np.ndarray) -> np.ndarray:
        """Choose a guaranteed-clear empty table spot away from both targets, button, and cubes."""
        avoid = [
            (self.tracker.tracks["right"].xy, 0.115),
            (self.tracker.tracks["left"].xy, 0.115),
            (self.btn_xy, self.btn_r + 0.085),
        ] + [(c.xy, c.radius + 0.085) for c in self.other_cubes]

        def _min_clearance(pt):
            return min(float(np.linalg.norm(pt - axy)) - ar for axy, ar in avoid)

        # Prefer original cube pickup location if clear (matches ep1/ep2 demos!)
        if _min_clearance(self.cube_init_xy) >= 0.0:
            return self.cube_init_xy.copy()

        # Grid search over reachable table region
        best_pt = self.cube_init_xy.copy()
        best_score = -1e9
        for gx in np.linspace(-0.34, 0.06, 21):
            for gy in np.linspace(-0.32, 0.32, 33):
                pt = np.array([gx, gy], dtype=float)
                clr = _min_clearance(pt)
                # Prefer clear spots closest to current TCP
                dist_cur = float(np.linalg.norm(pt - cur_p[:2]))
                sc = (min(clr, 0.06) * 5.0 - 0.15 * dist_cur) if clr >= 0.0 else (clr * 10.0)
                if sc > best_score:
                    best_score = sc
                    best_pt = pt
        return best_pt

    def _rebuild_stage(self, cur_p: Optional[np.ndarray] = None):
        p = np.asarray(cur_p if cur_p is not None else [0.0, 0.0, 0.20], dtype=float)
        empty_ws = lambda g: Workspace(g, 0.0, 0.0)

        # Preserve pi0.5's aligned wrist yaw during pick corrections; restore home orientation for transport/press
        ep_obj = getattr(self.ctx, "episode", None)
        if ep_obj is not None:
            ep_obj.restore_orientation = (self.phase != "pick")

        if self.phase == "pick":
            g = np.array([self.cube_xy[0], self.cube_xy[1], self.cube_top + 0.045])
            self._stage = Stage(
                "pick", g, [0.018, 0.018, 0.030],
                Workspace(g, radius=0.036, z_max=0.22, guard=0.15),
                self._fresh_bumps(),
                prompt=self._policy_pick_prompt(),
                gripper=1.0,
                transit_z=self.lift_z,
                floor_z=0.014,
            )
        elif self.phase == "pick_retreat":
            # Return cleanly to home-like overhead pose so pi0.5 approaches from its training distribution on retry!
            g = np.array([-0.06, 0.0, 0.44])
            self._stage = Stage("pick_retreat", g, [0.025, 0.025, 0.025], empty_ws(g), [],
                                prompt=self._policy_pick_prompt(), gripper=1.0, transit_z=0.45)
        elif self.phase == "lift":
            g = np.array([p[0], p[1], self.lift_z])
            self._stage = Stage("lift", g, [0.02, 0.02, 0.02], empty_ws(g), [],
                                prompt=self.ctx.instruction, gripper=-1.0, transit_z=self.lift_z)
        elif self.phase == "swing_high":
            side = self.active_swing_side()
            txy = self._clamp_xy(self.tracker.tracks[side].xy)
            g = np.array([txy[0], txy[1], self.lift_z])
            self._stage = Stage(f"swing_high_{self.visit_idx}_{side}", g, [0.02, 0.02, 0.02], empty_ws(g),
                                self._fresh_bumps(include_other_target=True),
                                prompt=self.ctx.instruction, gripper=-1.0, transit_z=self.lift_z)
        elif self.phase == "swing_chase":
            side = self.active_swing_side()
            txy = self._clamp_xy(self.tracker.tracks[side].xy)
            self._last_goal_xy = txy.copy()
            # Ensure swing_z clears table and stays below evaluation z-threshold (demos use 0.072-0.075)
            z_tgt = self.swing_z
            g = np.array([txy[0], txy[1], z_tgt])
            # Bumps on button + non-target cubes (and wrong target on first swing)
            max_obs = max([self.btn_top] + [c.top for c in self.other_cubes], default=0.04)
            tz = max(0.125, max_obs + 0.075)
            self._stage = Stage(f"swing_{self.visit_idx}_{side}", g, [0.015, 0.015, 0.015], empty_ws(g),
                                self._fresh_bumps(include_other_target=(self.visit_idx == 0), tight_z=True),
                                prompt=self.ctx.instruction, gripper=-1.0, transit_z=tz, floor_z=0.055)
        elif self.phase == "putdown_lift":
            g = np.array([p[0], p[1], self.lift_z])
            self._stage = Stage("putdown_lift", g, [0.02, 0.02, 0.02], empty_ws(g), [],
                                prompt=self.ctx.instruction, gripper=-1.0, transit_z=self.lift_z)
        elif self.phase == "putdown_move":
            g = np.array([self.drop_xy[0], self.drop_xy[1], self.lift_z])
            self._stage = Stage("putdown_move", g, [0.02, 0.02, 0.02], empty_ws(g), self._fresh_bumps(),
                                prompt=self.ctx.instruction, gripper=-1.0, transit_z=self.lift_z)
        elif self.phase == "putdown_down":
            z_drop = max(0.046, self.cube_top + 0.010)
            g = np.array([self.drop_xy[0], self.drop_xy[1], z_drop])
            self._stage = Stage("putdown_down", g, [0.015, 0.015, 0.015], empty_ws(g), [],
                                prompt=self.ctx.instruction, gripper=-1.0, transit_z=self.lift_z, floor_z=0.035)
        elif self.phase == "putdown_open":
            z_drop = max(0.046, self.cube_top + 0.010)
            g = np.array([self.drop_xy[0], self.drop_xy[1], z_drop])
            self._stage = Stage("putdown_open", g, [0.015, 0.015, 0.015], empty_ws(g), [],
                                prompt=self.ctx.instruction, gripper=1.0, transit_z=self.lift_z, floor_z=0.035)
        elif self.phase == "putdown_retreat":
            g = np.array([self.drop_xy[0], self.drop_xy[1], 0.155])
            self._stage = Stage("putdown_retreat", g, [0.02, 0.02, 0.02], empty_ws(g), [],
                                prompt=self.ctx.instruction, gripper=1.0, transit_z=0.16)
        elif self.phase == "btn_approach":
            off = self._btn_offsets[min(self._btn_attempts, len(self._btn_offsets) - 1)]
            bxy = self._clamp_xy(self.btn_xy + off)
            g = np.array([bxy[0], bxy[1], 0.135])
            # Button is the goal here, so bumps only on cubes (including placed cube)!
            bumps = [Bump(f"other_cube_{i}", np.array([oc.xy[0], oc.xy[1], oc.top * 0.5]),
                          np.array([oc.radius + 0.022, oc.radius + 0.022, oc.top * 0.5 + 0.030]), weight=1.2)
                     for i, oc in enumerate(self.other_cubes)]
            bumps.append(Bump("placed_cube", np.array([self.drop_xy[0], self.drop_xy[1], self.cube_top * 0.5]),
                              np.array([self.cube_r + 0.025, self.cube_r + 0.025, self.cube_top * 0.5 + 0.035]), weight=1.2))
            self._stage = Stage("btn_approach", g, [0.015, 0.015, 0.02], empty_ws(g), bumps,
                                prompt="press the button", gripper=-1.0, transit_z=0.16)
        elif self.phase == "btn_press":
            off = self._btn_offsets[min(self._btn_attempts, len(self._btn_offsets) - 1)]
            bxy = self._clamp_xy(self.btn_xy + off)
            z_press = max(0.014, self.btn_top - 0.018)
            g = np.array([bxy[0], bxy[1], z_press])
            self._stage = Stage("btn_press", g, [0.012, 0.012, 0.012], empty_ws(g), [],
                                prompt="press the button", gripper=-1.0, transit_z=0.14, floor_z=0.012)
        elif self.phase == "btn_retry_lift":
            g = np.array([p[0], p[1], 0.11])
            self._stage = Stage("btn_retry_lift", g, [0.02, 0.02, 0.02], empty_ws(g), [],
                                prompt="press the button", gripper=-1.0, transit_z=0.14)
        self._changed = True

    def _set_phase(self, new_phase: str, cur_p: np.ndarray):
        self.phase = new_phase
        self.phase_step = 0
        self._center_dwell = 0
        self._hi_seen_streak = 0
        self._btn_stall_steps = 0
        self._rebuild_stage(cur_p)

    # ---- premise callbacks
    def _rebuild(self, window, info):
        if "target_tracked" in info.get("broken", []) and window.frames:
            step, o = window.frames[-1]
            side = self.active_swing_side() or "right"
            fr = pg.frame_from_obs(o, "front")
            sc = pg.detect(fr, h_min=0.0025)
            q = (
                f"Which numbered object is the {side}-side flat circular target disk? "
                f"(Remember: robot's right-side target has smaller world y / left of front image; "
                f"left-side target has larger world y / right of front image.)"
            )
            ans = self.sheet.ask(q, candidates=sc.objects, current=o.rgb, n_answers=1, crops=1)
            if ans.ok and ans.ids:
                ob = next((x for x in sc.objects if x.id == ans.ids[0]), None)
                if ob is not None:
                    return Resolution(True, np.asarray(ob.xy, dtype=float).tolist(), "model")
        return None

    def _on_resolved(self, name: str, res: Resolution):
        if name == "cube_held" and res.value == "re_grasp":
            if self.log:
                self.log(f"premise cube_held broken -> re-localizing cube to resume at visit {self.visit_idx}/{self.total_visits}")
            self._grasp_streak = 0
            self._empty_close_streak = 0
            self._in_ws_steps = 0
            self._pick_prepos_count = 0
            self._pending_reloc_after_retreat = True
            self._pending_reloc_vlm = False
            self._set_phase("pick_retreat", self._last_obs_p)
        elif name == "target_tracked" and isinstance(res.value, list) and len(res.value) == 2:
            side = self.active_swing_side()
            if side is not None:
                self.tracker.tracks[side].xy = np.asarray(res.value, dtype=float)
                self.tracker.tracks[side].unseen_steps = 0
                self._rebuild_stage(self._last_obs_p)

    def _relocalize_cube(self, o, verify_with_vlm: bool = False):
        """Re-detect the target cube from current front RGB-D (and optionally verify via high-effort VLM)."""
        fr = pg.frame_from_obs(o, "front")
        sc = pg.detect(fr, h_min=0.0025, white_balance=self.b.lighting_anomaly)
        # Filter to cube-like objects (exclude button & disks)
        cands = [
            ob for ob in sc.objects
            if ob.top > 0.018 and np.linalg.norm(np.asarray(ob.xy) - self.btn_xy) > self.btn_r + 0.02
            and ob.area < 0.0038
            and all(np.linalg.norm(np.asarray(ob.xy) - oc.xy) > 0.045 for oc in self.other_cubes)
        ]
        if not cands:
            return
        # Score by target color & proximity to last known cube position
        tc = self.b.parsed.target_color or self.b.target_cube.col_wb or ""
        best = max(
            cands,
            key=lambda ob: color_match_score(ob.colour["rgb"], tc, ob.colour["name"])
            - 1.2 * float(np.linalg.norm(np.asarray(ob.xy) - self.cube_xy)),
        )
        if verify_with_vlm and len(cands) >= 2:
            status, k2 = pr.verify_target(
                self.sheet, best.id, sc.objects, o.rgb,
                f"the {tc} cube to pick up", counter=self.fail_counter,
            )
            if status == "replaced" and k2 is not None:
                ov = next((x for x in sc.objects if x.id == k2), None)
                if ov is not None:
                    best = ov
        pts_f = pg.backproject(o.depth, o.extrinsic, pg.K_DEFAULT)
        c_xy, _ = _refine_top_centroid(pts_f, np.asarray(best.xy), radius=0.055, band=0.006)
        self.cube_xy = c_xy + np.array([-0.004, 0.0])
        self.cube_top = float(best.top)
        if self.log:
            self.log(f"re-localized target cube to {self.cube_xy.round(3).tolist()} (top={self.cube_top:.3f})")

    def _reset_policy_client(self):
        """Clear pi0.5 internal temporal state after a failed/stalled grasp attempt."""
        client = getattr(getattr(self.ctx, "episode", None), "client", None)
        if client is None:
            return
        try:
            resp = client.reset()
            t0 = time.time()
            while isinstance(resp, dict) and not resp.get("reset_finished", True) and time.time() - t0 < 5.0:
                time.sleep(0.05)
            self.policy_resets += 1
            if self.log:
                self.log(f"policy client reset (#{self.policy_resets}) for fresh grasp attempt")
        except Exception as exc:
            if self.log:
                self.log(f"policy client reset skipped: {exc!r}")

    def on_decision(self, dec: dict):
        if self.phase == "pick":
            if dec.get("accept"):
                self._pick_reject_streak = 0
            elif dec.get("reason") in ("leaves workspace", "potential increases", "enters non-target region"):
                self._pick_reject_streak += 1
        else:
            self._pick_reject_streak = 0

    # ---- runtime interface
    def stage(self) -> Stage:
        return self._stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def forced_plan(self, o):
        """Return short channel-potential field segments on empty-W_k transport/swing/press stages."""
        if self.phase == "pick":
            # Only intervene on hover (policy inside W_pick for >32 steps without descending/closing)
            # Only intervene on genuine hover (stayed high in W_pick for >= 60 ticks without descending!)
            if self._in_ws_steps >= 80 and self._pick_prepos_count < 2 and o.finger > 0.032 and o.p[2] > self.cube_top + 0.065:
                self._pick_prepos_count += 1
                self._in_ws_steps = 0
                # Bring open gripper cleanly to pi0.5's sweet-spot centered pre-grasp height (or slightly lower on retry)
                z_off = 0.070 if self._pick_prepos_count == 1 else (0.045 if self._pick_prepos_count == 2 else 0.095)
                g_pre = np.array([self.cube_xy[0], self.cube_xy[1], self.cube_top + z_off])
                pre_stage = Stage("pick_prepos", g_pre, [0.012, 0.012, 0.012], Workspace(g_pre, 0.0, 0.0),
                                  self._fresh_bumps(), prompt=self._policy_pick_prompt(), gripper=1.0,
                                  transit_z=0.15, floor_z=0.025)
                pts, _ = correction_path(pre_stage, o.p, 10, max_step=0.015)
                return {"name": f"pick open-gripper pre-position #{self._pick_prepos_count}", "points": pts, "grippers": [1.0] * len(pts)}
            return None

        if self.phase == "putdown_open":
            pts = np.tile(np.asarray(o.p, dtype=float), (4, 1))
            return {"name": "putdown open gripper", "points": pts, "grippers": [1.0] * 4}

        st = self._stage
        if self.phase == "swing_chase":
            n_steps = 4
            mstep = self.max_step_swing
            grip = -1.0
            name = f"field swing chase {self.active_swing_side()}"
        elif self.phase == "btn_press":
            n_steps = 4
            mstep = 0.012
            grip = -1.0
            name = "button contact press"
        elif self.phase == "pick_retreat":
            n_steps, mstep, grip, name = 6, 0.020, 1.0, "field pick_retreat"
        elif self.phase in ("lift", "swing_high", "putdown_lift", "putdown_move", "putdown_down", "putdown_retreat", "btn_approach", "btn_retry_lift"):
            n_steps = 6
            mstep = self.max_step_transit
            grip = float(st.gripper)
            name = f"field {self.phase}"
        else:
            return None

        pts, _ = correction_path(st, o.p, n_steps, max_step=mstep, budget=0.25)
        return {"name": name, "points": pts, "grippers": [grip] * len(pts)}

    def gripper(self, o, cmd: float) -> float:
        """Keep gripper strictly closed during lift/swing/putdown-transport/button-press."""
        if self.phase in ("lift", "swing_high", "swing_chase", "putdown_lift", "putdown_move", "putdown_down", "btn_approach", "btn_press", "btn_retry_lift"):
            return -1.0
        if self.phase in ("putdown_open", "putdown_retreat", "pick_retreat", "pick_approach"):
            return 1.0
        return cmd

    def update(self, o) -> list[str]:
        self._last_obs_p = np.asarray(o.p, dtype=float).copy()
        self.phase_step += 1
        ev = []

        # Always track target disks in real time (even during pick/lift so positions are fresh!)
        tdiag = self.tracker.update(o, o.step)

        # Update premises (CubeHeld, TargetTracked)
        self.monitor.update(o, o.step)
        if getattr(self, "_relocalize_cube_from_latest", False):
            self._relocalize_cube_from_latest = False
            self._relocalize_cube(o, verify_with_vlm=False)
            self._rebuild_stage(o.p)

        # ---- Phase transitions ----
        if self.phase == "pick":
            d2 = float(np.linalg.norm(o.p[:2] - self.cube_xy))
            if self._stage.workspace.contains(o.p):
                self._in_ws_steps += 1
            else:
                self._in_ws_steps = 0

            # Check grasp confirmation: closed onto cube width
            if o.cmd_gripper < 0 and 0.0055 <= o.finger <= 0.0345 and d2 < 0.065 and o.p[2] < self.cube_top + 0.075:
                self._grasp_streak += 1
                self._empty_close_streak = 0
            elif o.cmd_gripper < 0 and o.finger < 0.0045 and o.p[2] < self.cube_top + 0.09:
                self._empty_close_streak += 1
                self._grasp_streak = 0
            else:
                self._grasp_streak = 0
                self._empty_close_streak = 0

            if self._grasp_streak >= 3:
                ev.append(f"grasp confirmed (finger={o.finger:.4f}, z={o.p[2]:.3f})")
                self._set_phase("lift", o.p)
                return ev

            # Stale-policy rescue: if pi0.5 tries to leave W_pick 3x in a row, reset policy & re-approach!
            if self._pick_reject_streak >= 3:
                self._pick_reject_streak = 0
                self._pending_reloc_vlm = False
                self._pending_reloc_after_retreat = True
                self._pick_prepos_count = 0
                ev.append("pick rejected 3x (stale policy state) -> retreat, reset policy & retry")
                self._set_phase("pick_retreat", o.p)
                return ev

            # Empty close recovery via FailureCounter
            if self._empty_close_streak >= 4:
                self._empty_close_streak = 0
                act = self.fail_counter.fail("target_cube", approach="policy_grasp", why="closed_empty")
                self._pending_reloc_vlm = (act == "reperceive")
                self._pending_reloc_after_retreat = True
                self._pick_prepos_count = 0
                ev.append(f"empty grasp ({act}) -> retreat, reset policy & retry")
                self._set_phase("pick_retreat", o.p)
                return ev

        elif self.phase == "pick_retreat":
            d_home = float(np.linalg.norm(o.p - np.array([-0.06, 0.0, 0.44])))
            if (o.p[2] >= 0.40 and d_home <= 0.08) or self.phase_step >= 42:
                if getattr(self, "_pending_reloc_after_retreat", False):
                    self._pending_reloc_after_retreat = False
                    self._relocalize_cube(o, verify_with_vlm=bool(getattr(self, "_pending_reloc_vlm", False)))
                self._reset_policy_client()
                self._pick_reject_streak = 0
                self._in_ws_steps = 0
                self._grasp_streak = 0
                self._empty_close_streak = 0
                ev.append("pick retreat home done -> fresh pick")
                self._set_phase("pick", o.p)
                return ev

        elif self.phase == "lift":
            if o.p[2] >= self.lift_z - 0.015 or self.phase_step >= 20:
                if o.finger < 0.0045:
                    self._relocalize_cube(o, verify_with_vlm=False)
                    ev.append("cube slipped on lift -> retry pick")
                    self._set_phase("pick_retreat", o.p)
                else:
                    side = self.first_side if (self.visit_idx % 2 == 0) else self.second_side
                    ev.append(f"lift done -> swing_high {self.visit_idx}/{self.total_visits} ({side})")
                    self._set_phase("swing_high", o.p)
                return ev

        elif self.phase == "swing_high":
            side = self.active_swing_side()
            tr = self.tracker.tracks[side]
            txy = self._clamp_xy(tr.xy)
            d2 = float(np.linalg.norm(o.p[:2] - txy))
            if float(np.linalg.norm(txy - self._stage.goal[:2])) > 0.012:
                self._rebuild_stage(o.p)
                ev.append(f"swing_high retarget {side} -> {txy.round(3).tolist()}")
            if d2 <= 0.075 or self.phase_step >= 45:
                ev.append(f"above {side} (d2={d2:.3f}) -> descend & chase")
                self._set_phase("swing_chase", o.p)
                return ev

        elif self.phase == "swing_chase":
            side = self.active_swing_side()
            tr = self.tracker.tracks[side]
            txy = self._clamp_xy(tr.xy)
            d2 = float(np.linalg.norm(o.p[:2] - txy))

            # 1. Check visit registration via highlight (depth jump OR pure red)
            if self.phase_step >= 3 and tr.highlighted and d2 <= 0.068 and o.p[2] <= 0.125:
                self._hi_seen_streak += 1
            else:
                self._hi_seen_streak = 0

            # 2. Settled dead-center fallback (in case highlight is occluded or suppressed in an unseen test)
            if self.phase_step >= 5 and d2 <= 0.022 and o.p[2] <= 0.095 and (tr.settled_steps >= 4 or tr.unseen_steps >= 4):
                self._center_dwell += 1
            else:
                self._center_dwell = 0

            visit_confirmed = (self._hi_seen_streak >= 1) or (self._center_dwell >= 12)
            # Also safety cap per visit so an episode never gets permanently stuck on one swing
            if not visit_confirmed and self.phase_step >= 180 and d2 <= 0.045 and o.p[2] <= 0.095:
                visit_confirmed = True
                ev.append(f"visit {self.visit_idx} timeout-confirm at d2={d2:.3f}")

            if visit_confirmed:
                why = f"hi(dz={tr.hi_delta_top*1000:.1f}mm,red={tr.hi_pure_red})" if self._hi_seen_streak >= 1 else f"dwell({self._center_dwell})"
                self.visit_log.append({
                    "visit": self.visit_idx, "side": side, "step": o.step, "why": why,
                    "d2": round(d2, 3), "z": round(float(o.p[2]), 3),
                    "target_xy": txy.round(3).tolist(), "dodges": tr.dodges_observed,
                })
                ev.append(f"visit {self.visit_idx + 1}/{self.total_visits} ({side}) confirmed via {why}")
                self.visit_idx += 1
                if self.visit_idx >= self.total_visits:
                    self.drop_xy = self._choose_drop_spot(o.p)
                    ev.append(f"all {self.total_visits} visits complete -> putdown at {self.drop_xy.round(3).tolist()}")
                    self._set_phase("putdown_lift", o.p)
                else:
                    # Direct brisk chase to opposite target (matching expert z=0.072-0.075!)
                    self._set_phase("swing_chase", o.p)
                return ev

            # 3. Reactive dodge tracking: if active target moved > 1.0cm, immediately clear plan & replan!
            if float(np.linalg.norm(txy - self._last_goal_xy)) > 0.010:
                self._rebuild_stage(o.p)
                ev.append(f"{side} dodged -> {txy.round(3).tolist()}")
                return ev

        elif self.phase == "putdown_lift":
            if o.p[2] >= self.lift_z - 0.015 or self.phase_step >= 16:
                self.drop_xy = self._choose_drop_spot(o.p)
                ev.append(f"putdown_lift done -> move to {self.drop_xy.round(3).tolist()}")
                self._set_phase("putdown_move", o.p)
                return ev

        elif self.phase == "putdown_move":
            d2 = float(np.linalg.norm(o.p[:2] - self.drop_xy))
            if d2 <= 0.018 or self.phase_step >= 45:
                ev.append("above drop spot -> lower")
                self._set_phase("putdown_down", o.p)
                return ev

        elif self.phase == "putdown_down":
            z_drop = max(0.046, self.cube_top + 0.010)
            if o.p[2] <= z_drop + 0.010 or self.phase_step >= 25:
                self._putdown_open_streak = 0
                ev.append("at drop height -> open gripper")
                self._set_phase("putdown_open", o.p)
                return ev

        elif self.phase == "putdown_open":
            if o.finger >= 0.035:
                self._putdown_open_streak += 1
            if self._putdown_open_streak >= 3 or self.phase_step >= 14:
                ev.append(f"released cube (finger={o.finger:.4f}) -> retreat")
                self._set_phase("putdown_retreat", o.p)
                return ev

        elif self.phase == "putdown_retreat":
            if o.p[2] >= 0.140 or self.phase_step >= 16:
                ev.append("retreat done -> approach button")
                self._set_phase("btn_approach", o.p)
                return ev

        elif self.phase == "btn_approach":
            off = self._btn_offsets[min(self._btn_attempts, len(self._btn_offsets) - 1)]
            bxy = self._clamp_xy(self.btn_xy + off)
            d2 = float(np.linalg.norm(o.p[:2] - bxy))
            if d2 <= 0.015 and o.finger <= 0.012 and o.p[2] <= 0.155:
                # Optional overhead wrist-depth refinement on attempt 0
                if self._btn_attempts == 0 and o.wrist_depth is not None and o.wrist_extrinsic is not None:
                    pts_w = pg.backproject(o.wrist_depth, o.wrist_extrinsic, o.wrist_K)
                    w_xy, w_top = _refine_top_centroid(pts_w, self.btn_xy, radius=0.060, band=0.005, z_max=self.btn_top + 0.018)
                    if w_top > 0.015 and float(np.linalg.norm(w_xy - self.btn_xy)) < 0.020:
                        self.btn_xy = w_xy
                self._btn_last_z = float(o.p[2])
                ev.append(f"over button {self.btn_xy.round(3).tolist()} (try {self._btn_attempts}) -> press")
                self._set_phase("btn_press", o.p)
                return ev
            if self.phase_step >= 55:
                self._btn_last_z = float(o.p[2])
                ev.append("btn_approach timeout -> press")
                self._set_phase("btn_press", o.p)
                return ev

        elif self.phase == "btn_press":
            if o.p[2] < self._btn_last_z - 0.0015:
                self._btn_last_z = float(o.p[2])
                self._btn_stall_steps = 0
            elif o.p[2] <= self.btn_top + 0.032:
                self._btn_stall_steps += 1
            if self._btn_stall_steps >= 10 or self.phase_step >= 30:
                self._btn_attempts = (self._btn_attempts + 1) % len(self._btn_offsets)
                ev.append(f"btn_press stalled at z={o.p[2]:.3f} -> lift & retry offset #{self._btn_attempts}")
                self._set_phase("btn_retry_lift", o.p)
                return ev

        elif self.phase == "btn_retry_lift":
            if o.p[2] >= 0.095 or self.phase_step >= 14:
                ev.append("btn_retry_lift done -> re-approach button")
                self._set_phase("btn_approach", o.p)
                return ev

        return ev

    def ledger(self) -> dict:
        return {
            "phase": self.phase,
            "visit_idx": self.visit_idx,
            "total_visits": self.total_visits,
            "first_side": self.first_side,
            "num_repeats": self.num_repeats,
            "target_color": self.b.parsed.target_color,
            "lighting_anomaly": self.b.lighting_anomaly,
            "lighting_reasons": self.b.lighting_reasons,
            "vlm_used_reset": self.b.vlm_used,
            "evidence_reasons": self.b.evidence_reasons,
            "tracker": self.tracker.health(),
            "visits": self.visit_log,
            "policy_resets": self.policy_resets,
            "failures": self.fail_counter.summary(),
            "answer_sheet": self.sheet.stats(),
            "premises": self.monitor.ledger(),
        }


def build_plus(ctx) -> SwingXtimesField:
    """Build the SwingXtimes task field from the reset observation and instruction."""
    effort = str(ctx.opts.get("vlm_effort", "high"))
    timeout = int(ctx.opts.get("vlm_timeout", 110))
    variant = os.environ.get("COMPASS_VARIANT", "plus").strip().lower()
    vlm_off = bool(ctx.opts.get("vlm_off")) or os.environ.get("COMPASS_SX_VLM_OFF") == "1" or variant == "vlm_off"
    max_calls = 0 if vlm_off else int(ctx.opts.get("max_model_calls", 6))
    sheet = asr.AnswerSheet(
        effort=effort,
        max_calls=max_calls,
        max_seconds=400,
        timeout=timeout,
        retries=1,
        cache_dir=ctx.out / "looks",
        log=ctx.log,
    )
    vlm_force = bool(ctx.opts.get("force_vlm", False)) or variant == "force_vlm"
    bindings = classify_reset_scene(ctx.reset, ctx.instruction, sheet=sheet, log=ctx.log, vlm_force=vlm_force)
    if ctx.log:
        ctx.log(
            f"SwingXtimes compiled: color={bindings.parsed.target_color} order={bindings.parsed.first_side}->{bindings.parsed.second_side} "
            f"repeats={bindings.parsed.num_repeats} cube={bindings.target_cube.xy.round(3).tolist()} "
            f"right={bindings.right_disk_xy.round(3).tolist()} left={bindings.left_disk_xy.round(3).tolist()} "
            f"btn={bindings.button_xy.round(3).tolist()} light_anom={bindings.lighting_anomaly} vlm={bindings.vlm_used}"
        )
    return SwingXtimesField(ctx, bindings, sheet)
