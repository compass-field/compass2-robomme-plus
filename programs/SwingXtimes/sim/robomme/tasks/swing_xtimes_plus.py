"""Compass2 fine skill for RoboMME-Plus SwingXtimes.

Design summary:
- Instruction parser extracts (target_color, first_side, second_side, num_repeats) with evidence self-checks
  and a compile model fallback when wording is ambiguous.
- Geometry-first scene perception (plus_geo) classifies the 2 target disks (top ~0.008 m, round), the stop
  button (top ~0.033 m, wide footprint), and graspable cubes (top ~0.040 m), using both raw and white-balanced
  colour scoring. Ambiguous classification or colour matching invokes AnswerSheet via FallbackLadder.
- A fast low-band depth tracker (DiskTracker, ~5 ms/step) tracks both target disks every step even under
  robot/held-cube occlusion and moving spotlights, detecting target dodges and saturated-red visit highlights.
- Stages:
  1. pick (+ hover-bounded pick_pregrasp assist & pick_lift): policy grasps target cube inside W_pick while
     non-target bumps protect all other cubes and the stop button.
  2. swing_0 .. swing_{2N-1}: channel-potential transport stages on field.py carrying the grasped cube at
     z=0.075 m to each target in sequence; ActiveTargetPremise tracks dodges in real time and holds visit
     confirmation until dodges settle (confirmed by saturated red highlight or stationary dwell).
  3. putdown_lift -> putdown_transit -> putdown_place -> putdown_release -> putdown_retreat: carry cube at
     z=0.165 m to a clear table spot (pickup_xy or clearest reachable spot away from targets/button/cubes),
     lower to z=0.052 m, open gripper, and retreat upward.
  4. press_approach -> press_button: close gripper above the detected stop button and press straight down via
     a channel-potential contact stage, with re-perception retry if not terminated.
"""
from __future__ import annotations

import colorsys
import os
import re
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy import ndimage

import field as F
from field import Bump, Stage, Workspace
from tasks import answer_sheet as asr
from tasks import evidence_check as evc
from tasks import plus_geo as pg
from tasks import plus_retry as pr
from tasks.premises import BROKEN, OK, UNKNOWN, Check, Premise, PremiseMonitor, Resolution
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="SwingXtimes",
    build_plus="tasks.swing_xtimes_plus:build_plus",
    skill="swing_xtimes",
    injector="tools.swing_xtimes.inject:make",
    opts={"max_model_calls": 6, "reserve_steps": 140},
)

# ---------------------------------------------------------------------------------------------------------
# Instruction parsing
_WORD_NUMS = {
    "once": 1, "one": 1, "single": 1,
    "twice": 2, "two": 2,
    "three": 3, "thrice": 3,
    "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
}

_KNOWN_COLORS = (
    "red", "blue", "green", "yellow", "orange", "purple", "violet", "magenta",
    "pink", "cyan", "teal", "white", "black", "grey", "gray", "brown",
)

_COLOR_HUE = {
    "red": 0.0, "orange": 0.08, "yellow": 0.16, "green": 0.33,
    "cyan": 0.50, "teal": 0.48, "blue": 0.66, "purple": 0.78,
    "violet": 0.78, "magenta": 0.85, "pink": 0.93,
}


@dataclass
class ParsedGoal:
    target_color: Optional[str]
    first_side: Optional[str]      # "right" | "left"
    second_side: Optional[str]     # "right" | "left"
    num_repeats: Optional[int]
    raw: str
    reasons: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return (
            bool(self.target_color)
            and self.first_side in ("right", "left")
            and self.second_side in ("right", "left")
            and self.first_side != self.second_side
            and isinstance(self.num_repeats, int)
            and 1 <= self.num_repeats <= 20
            and not self.reasons
        )


def parse_instruction(text: str) -> ParsedGoal:
    """Deterministically parse SwingXtimes instruction into color, side order, and repeat count."""
    s = (text or "").lower().strip()
    reasons = []

    # 1. Target colour
    color = None
    m_col = re.search(
        r"pick\s+up\s+(?:the\s+)?(" + "|".join(_KNOWN_COLORS) + r")\b",
        s,
    )
    if m_col:
        color = m_col.group(1)
    else:
        for c in _KNOWN_COLORS:
            if re.search(rf"\b{c}\b", s):
                color = c
                break
    if color == "gray":
        color = "grey"
    if not color:
        reasons.append("target_color not parsed")

    # 2. First and second target side
    first_side, second_side = None, None
    sides = re.findall(r"\b(left|right)(?:-side|\s+side)?\s+target\b", s)
    if len(sides) >= 2 and sides[0] != sides[1]:
        first_side, second_side = sides[0], sides[1]
    else:
        m_dir = re.search(r"\b(left|right)-to-(left|right)\b", s)
        if m_dir and m_dir.group(1) != m_dir.group(2):
            first_side, second_side = m_dir.group(1), m_dir.group(2)
    if first_side is None or second_side is None or first_side == second_side:
        reasons.append(f"swing direction unclear (sides={sides})")

    # Cross-check explicit X-to-Y motion phrase if present
    m_dir2 = re.search(r"\b(left|right)-to-(left|right)\b", s)
    if m_dir2 and first_side is not None:
        if (m_dir2.group(1), m_dir2.group(2)) != (first_side, second_side):
            reasons.append(f"direction conflict: {first_side}->{second_side} vs {m_dir2.group(0)}")

    # 3. Repetition count
    num_repeats = None
    m_rep = re.search(
        r"(?:repeat(?:ing)?\b[^.,;]*?\b|motion\s+)(\d+|" + "|".join(_WORD_NUMS.keys()) + r")\s*(?:times?|cycles?)\b",
        s,
    )
    if not m_rep:
        m_rep = re.search(
            r"\b(\d+|" + "|".join(_WORD_NUMS.keys()) + r")\s+(?:times?|cycles?)\b",
            s,
        )
    if m_rep:
        tok = m_rep.group(1)
        num_repeats = int(tok) if tok.isdigit() else _WORD_NUMS.get(tok)
    elif re.search(r"\b(once|twice|thrice)\b", s):
        num_repeats = _WORD_NUMS[re.search(r"\b(once|twice|thrice)\b", s).group(1)]
    elif "repeat" not in s and re.search(r"put\s+it\s+down\s+on\s+the\s+(?:left|right)", s):
        # Original RoboMME 1-cycle wording: "move it to the top of the right-side target, then put it down on the left-side target"
        num_repeats = 1
    if num_repeats is None or not (1 <= num_repeats <= 20):
        reasons.append(f"num_repeats not parsed ({num_repeats})")

    return ParsedGoal(color, first_side, second_side, num_repeats, text or "", reasons)


# ---------------------------------------------------------------------------------------------------------
# Colour matching & scene classification (geometry-first)
def _color_score(rgb, target_color: str) -> float:
    """Continuous [0, 1] similarity between an object's RGB and target_color."""
    if not target_color:
        return 0.5
    tc = "grey" if target_color == "gray" else target_color.lower()
    r, g, b = [float(x) / 255.0 for x in rgb]
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    if tc in ("white", "grey", "black"):
        achrom = max(0.0, 1.0 - s / 0.35)
        if tc == "white":
            val_ok = np.clip((v - 0.45) / 0.4, 0.0, 1.0)
        elif tc == "black":
            val_ok = np.clip((0.35 - v) / 0.3, 0.0, 1.0)
        else:
            val_ok = 1.0 - min(1.0, abs(v - 0.52) / 0.4)
        return float(0.6 * achrom + 0.4 * val_ok)
    if tc == "brown":
        dh = min(abs(h - 0.08), 1.0 - abs(h - 0.08))
        return float(np.clip(1.0 - dh / 0.10, 0.0, 1.0) * np.clip(s / 0.25, 0.0, 1.0) * np.clip(1.0 - max(0.0, v - 0.65) / 0.35, 0.0, 1.0))
    if tc not in _COLOR_HUE:
        return 0.5
    th = _COLOR_HUE[tc]
    dh = min(abs(h - th), 1.0 - abs(h - th))
    hue_sim = max(0.0, 1.0 - dh / 0.14)
    sat_sim = min(1.0, s / 0.28)
    val_sim = min(1.0, v / 0.15)
    return float(hue_sim * (0.3 + 0.7 * sat_sim) * (0.4 + 0.6 * val_sim))


def _is_disk_candidate(ob: pg.GeoObject) -> bool:
    return (ob.top < 0.020) and (0.042 <= max(ob.length, ob.width) <= 0.150) and (ob.area >= 0.0014)


def _button_score(ob: pg.GeoObject) -> float:
    """Geometry-first score for the stop button (square base ~9-11 cm, top ~3.3 cm, usually achromatic)."""
    if ob.top < 0.018 or ob.top > 0.055:
        return 0.0
    mx = max(ob.length, ob.width)
    mn = min(ob.length, ob.width)
    # Button footprint is notably larger than standard 4-5 cm cubes
    size_s = float(np.clip((mx - 0.068) / 0.028, 0.0, 1.0))
    area_s = float(np.clip((ob.area - 0.0038) / 0.0035, 0.0, 1.0))
    top_s = float(max(0.0, 1.0 - abs(ob.top - 0.033) / 0.018))
    sq_s = float(np.clip(mn / max(mx, 1e-6), 0.0, 1.0))
    achrom = 1.0 if ob.colour.get("achromatic", False) else 0.35
    return 0.35 * size_s + 0.30 * area_s + 0.20 * top_s + 0.10 * achrom + 0.05 * sq_s


@dataclass
class SceneRoles:
    scene: pg.Scene
    target_cube: Optional[pg.GeoObject]
    other_cubes: list
    button: Optional[pg.GeoObject]
    right_disk: Optional[pg.GeoObject]
    left_disk: Optional[pg.GeoObject]
    plane_z: float
    uncertain_parts: list = field(default_factory=list)
    reasons: list = field(default_factory=list)
    cube_scores: dict = field(default_factory=dict)


def detect_scene_robust(front_frame: pg.Frame, wrist_frame: Optional[pg.Frame] = None) -> tuple[pg.Scene, pg.Scene]:
    """Run plus_geo on front frame (with h_min retry for thin disks) plus a white-balanced pass."""
    sc = pg.detect(front_frame)
    disks = [o for o in sc.objects if _is_disk_candidate(o)]
    if len(disks) < 2:
        sc_low = pg.detect(front_frame, h_min=0.0042)
        if len([o for o in sc_low.objects if _is_disk_candidate(o)]) > len(disks):
            sc = sc_low
    sc_wb = pg.detect(front_frame, h_min=0.0042 if len(disks) < 2 else pg.DEFAULTS["h_min"], white_balance=True)
    # If front view is missing objects (e.g. near base), supplement from wrist view into a merged scene only if needed
    if wrist_frame is not None and len(sc.objects) < 4:
        sc_m = pg.detect_views([front_frame, wrist_frame])
        if len(sc_m.objects) > len(sc.objects):
            sc = sc_m
    return sc, sc_wb


def classify_scene(sc: pg.Scene, sc_wb: Optional[pg.Scene], target_color: Optional[str]) -> SceneRoles:
    """Classify objects into 2 target disks (R/L), 1 stop button, target cube, and other cubes."""
    objs = list(sc.objects)
    plane_z = float(sc.plane[2]) if sc.plane is not None and len(sc.plane) >= 3 else 0.0
    uncertain, reasons = [], []

    # 1. Target disks (low flat circular targets, top ~0.008 m)
    disk_cands = [o for o in objs if _is_disk_candidate(o)]
    if len(disk_cands) > 2:
        disk_cands.sort(key=lambda o: (abs(o.top - 0.008) * 10.0 + abs(max(o.length, o.width) - 0.084) * 5.0 + (0.0 if o.shape == "round" else 0.3)))
        disks = disk_cands[:2]
        uncertain.append("disks")
        reasons.append(f"more than 2 disk candidates ({len(disk_cands)})")
    else:
        disks = disk_cands
    if len(disks) != 2:
        uncertain.append("disks")
        reasons.append(f"expected 2 target disks, found {len(disks)}")
    disk_ids = {o.id for o in disks}
    disks_sorted = sorted(disks, key=lambda o: o.xy[1])
    right_disk = disks_sorted[0] if len(disks_sorted) >= 1 else None
    left_disk = disks_sorted[-1] if len(disks_sorted) >= 2 else None

    # 2. Stop button among non-disk objects
    rem = [o for o in objs if o.id not in disk_ids]
    btn_scores = {o.id: _button_score(o) for o in rem}
    button = None
    if rem:
        ranked_btn = sorted(rem, key=lambda o: btn_scores[o.id], reverse=True)
        best_b = ranked_btn[0]
        if btn_scores[best_b.id] >= 0.42:
            button = best_b
            if len(ranked_btn) >= 2 and btn_scores[best_b.id] - btn_scores[ranked_btn[1].id] < 0.18:
                uncertain.append("button")
                reasons.append(f"ambiguous button candidates ({best_b.id}:{btn_scores[best_b.id]:.2f} vs {ranked_btn[1].id}:{btn_scores[ranked_btn[1].id]:.2f})")
        else:
            # Weak button match; keep highest-area candidate as guess but mark uncertain
            button = best_b
            uncertain.append("button")
            reasons.append(f"weak button geometry score ({btn_scores[best_b.id]:.2f})")
    else:
        uncertain.append("button")
        reasons.append("no non-disk objects for button")

    btn_id = button.id if button is not None else -1
    cubes = [o for o in rem if o.id != btn_id and o.top >= 0.018]

    # 3. Match target cube using raw + white-balanced colour scores
    wb_by_xy = list(sc_wb.objects) if sc_wb is not None else []
    cube_scores = {}
    for c in cubes:
        s_raw = _color_score(c.colour["rgb"], target_color)
        s_wb = s_raw
        if wb_by_xy:
            nearest = min(wb_by_xy, key=lambda w: np.linalg.norm(np.asarray(w.xy) - np.asarray(c.xy)))
            if np.linalg.norm(np.asarray(nearest.xy) - np.asarray(c.xy)) < 0.03:
                s_wb = _color_score(nearest.colour["rgb"], target_color)
        # Also boost exact colour-name match from plus_geo
        cname = c.colour.get("name", "")
        tc_norm = "grey" if target_color == "gray" else (target_color or "").lower()
        name_bonus = 0.10 if (cname == tc_norm and tc_norm) else 0.0
        cube_scores[c.id] = float(min(1.0, max(s_raw, s_wb) + name_bonus))

    target_cube = None
    if not cubes:
        uncertain.append("cube")
        reasons.append("no cube candidates detected")
    elif len(cubes) == 1:
        target_cube = cubes[0]
        # Single cube is unambiguously the graspable object, unless colour strongly contradicts in normal light
        if target_color and cube_scores[target_cube.id] < 0.20:
            uncertain.append("cube")
            reasons.append(f"single cube colour mismatch ({target_cube.colour['name']} vs {target_color}, score={cube_scores[target_cube.id]:.2f})")
    else:
        ok_unamb, r_unamb = evc.unambiguous(cube_scores, margin=0.20, what="target cube")
        ranked_c = sorted(cubes, key=lambda o: cube_scores[o.id], reverse=True)
        target_cube = ranked_c[0]
        if not ok_unamb:
            uncertain.append("cube")
            reasons.extend(r_unamb)
        if cube_scores[target_cube.id] < 0.45:
            uncertain.append("cube")
            reasons.append(f"low best cube colour score ({cube_scores[target_cube.id]:.2f} for {target_color})")

    other_cubes = [c for c in cubes if target_cube is None or c.id != target_cube.id]
    return SceneRoles(
        scene=sc,
        target_cube=target_cube,
        other_cubes=other_cubes,
        button=button,
        right_disk=right_disk,
        left_disk=left_disk,
        plane_z=plane_z,
        uncertain_parts=sorted(set(uncertain)),
        reasons=reasons,
        cube_scores=cube_scores,
    )


# ---------------------------------------------------------------------------------------------------------
# Fast real-time target disk tracker (~5 ms/frame)
@dataclass
class DiskState:
    xy: np.ndarray
    prev_xy: np.ndarray
    seen: bool = True
    still_steps: int = 0
    unseen_steps: int = 0
    is_red: bool = False
    red_steps: int = 0
    last_disp: float = 0.0
    dodge_count: int = 0
    last_move_step: int = -100


class DiskTracker:
    """Tracks the right and left target disks every step from low-band depth (0.0042..0.0175 m)."""

    def __init__(self, right_xy, left_xy, plane_z: float, static_masks: list[tuple[float, float, float]], K=None, base_gb_ratio: float = 0.95):
        self.plane_z = float(plane_z)
        self.K = pg.K_DEFAULT if K is None else np.asarray(K, dtype=float)
        self.static_masks = list(static_masks)  # (x, y, radius) for button and non-target cubes
        self.base_gb_ratio = float(np.clip(base_gb_ratio, 0.10, 1.0))
        r_xy = np.asarray(right_xy, dtype=float)[:2]
        l_xy = np.asarray(left_xy, dtype=float)[:2]
        self.sides = {
            "right": DiskState(xy=r_xy.copy(), prev_xy=r_xy.copy()),
            "left": DiskState(xy=l_xy.copy(), prev_xy=l_xy.copy()),
        }

    def set_static_masks(self, masks: list[tuple[float, float, float]]):
        self.static_masks = list(masks)

    def pos(self, side: str) -> np.ndarray:
        return self.sides[side].xy.copy()

    def _detect_low_band(self, rgb, depth, extrinsic, K):
        if rgb is None or depth is None or extrinsic is None:
            return []
        world = pg.backproject(depth, extrinsic, K)
        ok = np.isfinite(world[..., 0])
        x = world[..., 0]
        y = world[..., 1]
        h = world[..., 2] - self.plane_z
        low_px = ok & (x >= -0.44) & (x <= 0.38) & (y >= -0.45) & (y <= 0.45) & (h >= 0.0042) & (h <= 0.0175)
        if int(np.sum(low_px)) < 12:
            return []
        cell = 0.004
        x0, y0 = -0.44, -0.45
        nx, ny = int(round(0.82 / cell)), int(round(0.90 / cell))
        grid = np.zeros((nx, ny), dtype=bool)
        px_x = x[low_px]
        px_y = y[low_px]
        ix = np.clip(((px_x - x0) / cell).astype(int), 0, nx - 1)
        iy = np.clip(((px_y - y0) / cell).astype(int), 0, ny - 1)
        grid[ix, iy] = True
        grid = ndimage.binary_closing(grid, structure=np.ones((3, 3)))
        gx = x0 + (np.arange(nx) + 0.5) * cell
        gy = y0 + (np.arange(ny) + 0.5) * cell
        for sx, sy, sr in self.static_masks:
            m = ((gx[:, None] - sx) ** 2 + (gy[None, :] - sy) ** 2) <= sr * sr
            grid[m] = False
        lbl, n = ndimage.label(grid, structure=np.ones((3, 3)))
        if n == 0:
            return []
        px_rgb = rgb[low_px].astype(float)
        cands = []
        for k in range(1, n + 1):
            xs_i, ys_i = np.where(lbl == k)
            area = len(xs_i) * cell * cell
            if area < 0.0014 or area > 0.016:
                continue
            cx = float(x0 + (xs_i.mean() + 0.5) * cell)
            cy = float(y0 + (ys_i.mean() + 0.5) * cell)
            lx = float((xs_i.max() - xs_i.min() + 1) * cell)
            ly = float((ys_i.max() - ys_i.min() + 1) * cell)
            if max(lx, ly) > 0.145 or max(lx, ly) < 0.042:
                continue
            dm = ((px_x - cx) ** 2 + (px_y - cy) ** 2) <= 0.045 ** 2
            if int(np.sum(dm)) >= 5:
                med_rgb = np.median(px_rgb[dm], axis=0)
                r, g, b = float(med_rgb[0]), float(med_rgb[1]), float(med_rgb[2])
                # Saturated red highlight separates cleanly from spotlights AND heavy red global tints
                gb_ratio = max(g, b) / max(r, 1.0)
                is_red = (r > 72.0) and ((r - max(g, b)) > 55.0) and (gb_ratio < min(0.20, 0.45 * self.base_gb_ratio))
            else:
                is_red = False
            cands.append((np.array([cx, cy], dtype=float), area, is_red))
        return cands

    def update(self, o, step: int, active_side: Optional[str] = None):
        cands = self._detect_low_band(o.rgb, o.depth, o.extrinsic, self.K)
        # Supplement from wrist view if active side is missing in front view
        matched = self._assign(cands)
        if active_side is not None and matched[active_side] is None and o.wrist_depth is not None and o.wrist_extrinsic is not None:
            wcands = self._detect_low_band(o.wrist, o.wrist_depth, o.wrist_extrinsic, o.wrist_K)
            if wcands:
                wmatch = self._assign(wcands)
                if wmatch[active_side] is not None:
                    matched[active_side] = wmatch[active_side]

        for side in ("right", "left"):
            st = self.sides[side]
            m = matched[side]
            if m is None:
                st.seen = False
                st.unseen_steps += 1
                st.still_steps = 0
                st.is_red = False
                st.red_steps = 0
                st.last_disp = 0.0
                continue
            new_xy, _area, is_red = m
            disp = float(np.linalg.norm(new_xy - st.xy))
            st.prev_xy = st.xy.copy()
            # Smooth tiny depth jitter (< 4 mm) while immediately tracking real motion (>= 6 mm)
            if disp < 0.005:
                st.xy = 0.7 * st.xy + 0.3 * new_xy
            else:
                st.xy = new_xy.copy()
            st.seen = True
            st.unseen_steps = 0
            st.last_disp = disp
            if disp >= 0.010:
                if step - st.last_move_step > 6:
                    st.dodge_count += 1
                st.last_move_step = step
                st.still_steps = 0
            else:
                st.still_steps += 1
            st.is_red = bool(is_red)
            st.red_steps = st.red_steps + 1 if is_red else 0

    def _assign(self, cands):
        matched = {"right": None, "left": None}
        if not cands:
            return matched
        r_prev = self.sides["right"].xy
        l_prev = self.sides["left"].xy
        r_gate = 0.13 + 0.025 * min(self.sides["right"].unseen_steps, 8)
        l_gate = 0.13 + 0.025 * min(self.sides["left"].unseen_steps, 8)
        if len(cands) == 1:
            xy = cands[0][0]
            dr = float(np.linalg.norm(xy - r_prev))
            dl = float(np.linalg.norm(xy - l_prev))
            r_side_ok = xy[1] < l_prev[1] - 0.10
            l_side_ok = xy[1] > r_prev[1] + 0.10
            if dr <= dl and dr < r_gate and r_side_ok:
                matched["right"] = cands[0]
            elif dl < l_gate and l_side_ok:
                matched["left"] = cands[0]
            return matched
        # Jointly pick best distinct pair (avoid swapping or assigning same blob to both)
        best_cost = 1e9
        best_pair = (None, None)
        for i in range(len(cands)):
            dr = float(np.linalg.norm(cands[i][0] - r_prev))
            r_ok = (dr < r_gate) and (cands[i][0][1] < l_prev[1] - 0.08)
            ri = i if r_ok else None
            for j in range(len(cands)):
                if i == j:
                    continue
                dl = float(np.linalg.norm(cands[j][0] - l_prev))
                l_ok = (dl < l_gate) and (cands[j][0][1] > r_prev[1] + 0.08)
                lj = j if l_ok else None
                if ri is not None and lj is not None and cands[ri][0][1] >= cands[lj][0][1] - 0.08:
                    continue
                cost = (dr if ri is not None else 0.5) + (dl if lj is not None else 0.5)
                if cost < best_cost:
                    best_cost = cost
                    best_pair = (ri, lj)
        if best_pair[0] is not None:
            matched["right"] = cands[best_pair[0]]
        if best_pair[1] is not None:
            matched["left"] = cands[best_pair[1]]
        return matched

    def force_update(self, side: str, xy):
        st = self.sides[side]
        st.prev_xy = st.xy.copy()
        st.xy = np.asarray(xy, dtype=float)[:2].copy()
        st.seen = True
        st.unseen_steps = 0
        st.still_steps = 0


# ---------------------------------------------------------------------------------------------------------
# Premises (tasks/premises.py)
class ActiveTargetPremise(Premise):
    """During swing stages, the active target disk must remain visible and near the current stage goal."""

    name = "active_target"
    cost = 0
    stale_after = 15

    def __init__(self, field_obj: "SwingXtimesField"):
        self.f = field_obj

    def check(self, o, step: int) -> Check:
        if self.f.phase != "swing":
            return Check(OK)
        side = self.f.active_swing_side()
        if side is None:
            return Check(OK)
        st = self.f.tracker.sides[side]
        if not st.seen:
            return Check(UNKNOWN, f"{side} target occluded (unseen={st.unseen_steps})")
        if st.last_disp >= 0.020:
            return Check(BROKEN, f"{side} target dodging (disp={st.last_disp:.3f}m)", {"side": side, "xy": st.xy.tolist()})
        goal_xy = self.f.active_target_xy
        if goal_xy is not None and float(np.linalg.norm(st.xy - goal_xy)) > 0.025:
            return Check(BROKEN, f"{side} target shifted to {st.xy.round(3).tolist()}", {"side": side, "xy": st.xy.tolist()})
        return Check(OK)

    def resolve(self, window):
        side = self.f.active_swing_side()
        if side is None:
            return Resolution(True, None, "evidence:not_swinging")
        st = self.f.tracker.sides[side]
        if st.seen:
            return Resolution(True, {"side": side, "xy": st.xy.tolist()}, "evidence:disk_tracker")
        # Stale / lost in fast tracker: try full plus_geo on front + wrist
        if window.frames:
            _step, last_o = window.frames[-1]
            fr = pg.frame_from_obs(last_o, "front")
            wf = pg.frame_from_obs(last_o, "wrist") if last_o.wrist_depth is not None else None
            sc, _ = detect_scene_robust(fr, wf)
            disks = [ob for ob in sc.objects if _is_disk_candidate(ob)]
            if disks:
                other = "left" if side == "right" else "right"
                other_xy = self.f.tracker.pos(other)
                cand = [
                    d for d in disks
                    if float(np.linalg.norm(np.asarray(d.xy) - other_xy)) > 0.14
                    and ((d.xy[1] < other_xy[1] - 0.10) if side == "right" else (d.xy[1] > other_xy[1] + 0.10))
                ]
                if cand:
                    cand.sort(key=lambda d: float(np.linalg.norm(np.asarray(d.xy) - st.xy)))
                    return Resolution(True, {"side": side, "xy": list(cand[0].xy)}, "evidence:plus_geo_reacquire")
        return None

    def best_guess(self, window):
        side = self.f.active_swing_side()
        if side is None:
            return Resolution(True, None, "best_guess:noop")
        return Resolution(True, {"side": side, "xy": self.f.tracker.pos(side).tolist()}, "best_guess:last_disk")


class CubeInHandPremise(Premise):
    """During swing and putdown transport, the target cube must remain grasped between the fingers."""

    name = "cube_in_hand"
    cost = 1
    stale_after = None

    def __init__(self, field_obj: "SwingXtimesField"):
        self.f = field_obj
        self.drop_run = 0

    def check(self, o, step: int) -> Check:
        if not self.f.expects_cube_in_hand():
            self.drop_run = 0
            return Check(OK)
        holding = (0.0055 < o.finger < 0.0365)
        if holding:
            self.drop_run = 0
            return Check(OK)
        self.drop_run += 1
        if self.drop_run >= 4:
            return Check(BROKEN, f"cube lost from gripper (finger={o.finger:.4f})")
        return Check(UNKNOWN, f"finger transient ({o.finger:.4f})")

    def resolve(self, window):
        if not window.frames:
            return None
        _step, last_o = window.frames[-1]
        fr = pg.frame_from_obs(last_o, "front")
        wf = pg.frame_from_obs(last_o, "wrist") if last_o.wrist_depth is not None else None
        sc, sc_wb = detect_scene_robust(fr, wf)
        roles = classify_scene(sc, sc_wb, self.f.target_color)
        if roles.target_cube is not None:
            cxy = np.asarray(roles.target_cube.xy, dtype=float)[:2]
            if not any(float(np.linalg.norm(cxy - oxy)) < 0.045 for oxy in self.f.other_cubes_xy):
                how = "evidence:repick_geo" if "cube" not in roles.uncertain_parts else "evidence:repick_best"
                return Resolution(True, {"action": "repick", "xy": list(roles.target_cube.xy)}, how)
        return None

    def best_guess(self, window):
        return Resolution(True, {"action": "repick", "xy": self.f.cube_xy.tolist()}, "best_guess:repick_last")


# ---------------------------------------------------------------------------------------------------------
# Field class
class SwingXtimesField:
    """Full Compass2 stage machine and potential field for SwingXtimes."""

    def __init__(
        self,
        ctx,
        target_color: str,
        first_side: str,
        second_side: str,
        num_repeats: int,
        cube_xy,
        other_cubes_xy: list,
        button_xy,
        right_xy,
        left_xy,
        plane_z: float,
        sheet: Optional[asr.AnswerSheet],
        ladder: pr.FallbackLadder,
        build_info: dict,
        allow_model: bool = True,
        base_gb_ratio: float = 0.95,
    ):
        self.ctx = ctx
        self.log = ctx.log
        self.target_color = target_color
        self.first_side = first_side
        self.second_side = second_side
        self.num_repeats = int(num_repeats)
        self.total_swings = 2 * self.num_repeats
        self.cube_xy = np.asarray(cube_xy, dtype=float)[:2]
        self.pickup_xy = self.cube_xy.copy()
        self.other_cubes_xy = [np.asarray(xy, dtype=float)[:2] for xy in other_cubes_xy]
        self.button_xy = np.asarray(button_xy, dtype=float)[:2]
        self.plane_z = float(plane_z)
        self.sheet = sheet
        self.ladder = ladder
        self.build_info = dict(build_info)
        self.allow_model = bool(allow_model)

        # Static obstacle masks for the disk tracker (button + non-target cubes)
        self.tracker = DiskTracker(
            right_xy,
            left_xy,
            plane_z=self.plane_z,
            static_masks=self._static_masks(include_target_cube=False),
            base_gb_ratio=base_gb_ratio,
        )
        self.fc = pr.FailureCounter(reperceive_after=2, give_up_after=6, log=self.log)

        # Phase state
        self.phase = "pick"
        self.swing_idx = 0
        self.active_target_xy: Optional[np.ndarray] = None
        self.peek_goal: Optional[np.ndarray] = None
        self.putdown_xy: Optional[np.ndarray] = None
        self._changed = True
        self._stage: Optional[Stage] = None

        # Per-phase timers & counters
        self.phase_steps = 0
        self.hover_steps = 0
        self.hold_steps = 0
        self.empty_close_steps = 0
        self.at_target_steps = 0
        self.red_at_target_steps = 0
        self.release_steps = 0
        self.press_low_steps = 0
        self.press_retries = 0
        self.pregrasp_used = 0
        self.visit_log = []
        self.fallback_counts = {}

        # Premise monitor
        reserve = int(ctx.opts.get("reserve_steps", 140))
        self.monitor = PremiseMonitor(
            [ActiveTargetPremise(self), CubeInHandPremise(self)],
            step_limit=ctx.step_limit,
            reserve=reserve,
            quiet=4,
            quiet_max=30,
            keep_every=2,
            max_frames=30,
            max_rebuilds=3 if self.allow_model else 0,
            rebuild=self._rebuild,
            on_resolved=self._on_resolved,
            log=self.log,
            trace=ctx.trace,
        )
        self._rebuild_stage()

    # ---- helpers
    def _static_masks(self, include_target_cube: bool = False):
        masks = [(float(self.button_xy[0]), float(self.button_xy[1]), 0.052)]
        for cxy in self.other_cubes_xy:
            masks.append((float(cxy[0]), float(cxy[1]), 0.032))
        if include_target_cube:
            masks.append((float(self.cube_xy[0]), float(self.cube_xy[1]), 0.032))
        return masks

    def active_swing_side(self) -> Optional[str]:
        if self.phase not in ("swing", "swing_peek"):
            return None
        return self.first_side if (self.swing_idx % 2 == 0) else self.second_side

    def expects_cube_in_hand(self) -> bool:
        return self.phase in ("swing", "swing_peek", "putdown_lift", "putdown_transit", "putdown_place")

    def _pick_prompt(self) -> str:
        # Phrased like the original RoboMME SwingXtimes training prompts so pi0.5 grasps reliably.
        col = self.target_color or "red"
        return (
            f"pick up the {col} cube, move it to the top of the right-side target, "
            f"then move it to the top of the left-side target, repeating this back-and-forth motion two times, "
            f"finally press the button to stop"
        )

    def _make_bumps(self, include_button=True, include_other_cubes=True, include_putdown_cube=False,
                    avoid_side: Optional[str] = None, height: float = 0.070) -> list[Bump]:
        """Build FRESH Bump instances per stage (never share Bump objects across stages)."""
        bumps = []
        if include_button:
            bumps.append(Bump("button", np.array([self.button_xy[0], self.button_xy[1], 0.02]),
                              np.array([0.058, 0.058, height])))
        if include_other_cubes:
            for i, cxy in enumerate(self.other_cubes_xy):
                bumps.append(Bump(f"cube_{i}", np.array([cxy[0], cxy[1], 0.02]),
                                  np.array([0.044, 0.044, height])))
        if include_putdown_cube and self.putdown_xy is not None:
            bumps.append(Bump("putdown_cube", np.array([self.putdown_xy[0], self.putdown_xy[1], 0.02]),
                              np.array([0.045, 0.045, height])))
        if avoid_side is not None:
            axy = self.tracker.pos(avoid_side)
            bumps.append(Bump(f"avoid_{avoid_side}", np.array([axy[0], axy[1], 0.04]),
                              np.array([0.042, 0.042, 0.050])))
        return bumps

    def _choose_putdown_xy(self) -> np.ndarray:
        """Choose a clear spot on the table (prefer initial pickup_xy, away from targets, button, and cubes)."""
        r_xy = self.tracker.pos("right")
        l_xy = self.tracker.pos("left")
        obs_pts = [r_xy, l_xy, self.button_xy] + list(self.other_cubes_xy)

        def min_clear(pt):
            d_t = min(float(np.linalg.norm(pt - r_xy)), float(np.linalg.norm(pt - l_xy)))
            d_b = float(np.linalg.norm(pt - self.button_xy))
            d_c = min([float(np.linalg.norm(pt - c)) for c in self.other_cubes_xy] + [1.0])
            return min(d_t, d_b, d_c + 0.02)

        if min_clear(self.pickup_xy) >= 0.095:
            return self.pickup_xy.copy()
        best_pt = self.pickup_xy.copy()
        best_c = min_clear(best_pt)
        for gx in np.linspace(-0.30, 0.04, 10):
            for gy in np.linspace(-0.24, 0.24, 13):
                pt = np.array([gx, gy], dtype=float)
                c = min_clear(pt)
                if c > best_c:
                    best_c, best_pt = c, pt
        return best_pt

    def _set_phase(self, phase: str, ev: list, msg: str = ""):
        self.phase = phase
        self.phase_steps = 0
        self.hover_steps = 0
        self.empty_close_steps = 0
        self.at_target_steps = 0
        self.red_at_target_steps = 0
        self.release_steps = 0
        self.press_low_steps = 0
        if phase != "pick":
            self.hold_steps = 0
        self._rebuild_stage()
        self._changed = True
        if msg:
            ev.append(msg)

    def _rebuild_stage(self):
        if self.phase == "pick":
            goal = np.array([self.cube_xy[0], self.cube_xy[1], 0.085])
            ws = Workspace(np.array([self.cube_xy[0], self.cube_xy[1], 0.0]), radius=0.080, z_max=0.165, guard=0.25)
            self._stage = Stage(
                name="pick",
                goal=goal,
                sigma=np.array([0.04, 0.04, 0.04]),
                workspace=ws,
                bumps=self._make_bumps(include_button=True, include_other_cubes=True, height=0.075),
                prompt=self._pick_prompt(),
                gripper=1.0,
                transit_z=0.18,
            )
        elif self.phase == "pick_pregrasp":
            # Open-gripper descent to pre-grasp height (contact/closing stays with policy)
            goal = np.array([self.cube_xy[0], self.cube_xy[1], 0.036])
            self._stage = Stage(
                name="pick_pregrasp",
                goal=goal,
                sigma=np.array([0.02, 0.02, 0.02]),
                workspace=Workspace(goal, radius=0.0, z_max=0.0),
                bumps=self._make_bumps(include_button=True, include_other_cubes=True, height=0.065),
                prompt=self._pick_prompt(),
                gripper=1.0,
                transit_z=0.15,
            )
        elif self.phase == "pick_retry_retreat":
            goal = np.array([self.cube_xy[0], self.cube_xy[1], 0.135])
            self._stage = Stage(
                name="pick_retry_retreat",
                goal=goal,
                sigma=np.array([0.03, 0.03, 0.03]),
                workspace=Workspace(goal, radius=0.0, z_max=0.0),
                bumps=self._make_bumps(include_button=True, include_other_cubes=True, height=0.065),
                prompt=self._pick_prompt(),
                gripper=1.0,
                transit_z=0.18,
            )
        elif self.phase == "pick_lift":
            goal = np.array([self.cube_xy[0], self.cube_xy[1], 0.115])
            self._stage = Stage(
                name="pick_lift",
                goal=goal,
                sigma=np.array([0.025, 0.025, 0.025]),
                workspace=Workspace(goal, radius=0.0, z_max=0.0),
                bumps=[],
                prompt=self._pick_prompt(),
                gripper=-1.0,
                transit_z=0.15,
            )
        elif self.phase == "swing":
            side = self.active_swing_side()
            txy = self.tracker.pos(side)
            self.active_target_xy = txy.copy()
            goal = np.array([txy[0], txy[1], 0.075])
            other = "left" if side == "right" else "right"
            # Avoid accidentally sweeping through the OTHER target on the first leg from pickup
            avoid_other = other if self.swing_idx == 0 else None
            # Keep button bump low (0.045) so flying at z=0.075 over the table is unobstructed unless dipping low
            self._stage = Stage(
                name=f"swing_{self.swing_idx}_{side}",
                goal=goal,
                sigma=np.array([0.022, 0.022, 0.018]),
                workspace=Workspace(goal, radius=0.0, z_max=0.0),
                bumps=self._make_bumps(include_button=True, include_other_cubes=True, avoid_side=avoid_other, height=0.048),
                prompt=f"move to the top of the {side}-side target",
                gripper=-1.0,
                transit_z=0.185,
            )
        elif self.phase == "swing_peek":
            pg_goal = self.peek_goal if self.peek_goal is not None else np.array([-0.10, 0.0, 0.180])
            self._stage = Stage(
                name=f"swing_peek_{self.swing_idx}",
                goal=pg_goal,
                sigma=np.array([0.025, 0.025, 0.025]),
                workspace=Workspace(pg_goal, radius=0.0, z_max=0.0),
                bumps=[],
                prompt=f"move to the top of the {self.active_swing_side()}-side target",
                gripper=-1.0,
                transit_z=0.185,
            )
        elif self.phase == "putdown_lift":
            cur = self.active_target_xy if self.active_target_xy is not None else self.pickup_xy
            goal = np.array([cur[0], cur[1], 0.165])
            self._stage = Stage(
                name="putdown_lift",
                goal=goal,
                sigma=np.array([0.025, 0.025, 0.025]),
                workspace=Workspace(goal, radius=0.0, z_max=0.0),
                bumps=[],
                prompt=f"put the {self.target_color} cube on the table",
                gripper=-1.0,
                transit_z=0.17,
            )
        elif self.phase == "putdown_transit":
            pxy = self.putdown_xy if self.putdown_xy is not None else self.pickup_xy
            goal = np.array([pxy[0], pxy[1], 0.165])
            self._stage = Stage(
                name="putdown_transit",
                goal=goal,
                sigma=np.array([0.025, 0.025, 0.025]),
                workspace=Workspace(goal, radius=0.0, z_max=0.0),
                bumps=[],
                prompt=f"put the {self.target_color} cube on the table",
                gripper=-1.0,
                transit_z=0.17,
            )
        elif self.phase == "putdown_place":
            pxy = self.putdown_xy if self.putdown_xy is not None else self.pickup_xy
            goal = np.array([pxy[0], pxy[1], 0.052])
            self._stage = Stage(
                name="putdown_place",
                goal=goal,
                sigma=np.array([0.02, 0.02, 0.02]),
                workspace=Workspace(goal, radius=0.0, z_max=0.0),
                bumps=self._make_bumps(include_button=True, include_other_cubes=True, height=0.055),
                prompt=f"put the {self.target_color} cube on the table",
                gripper=-1.0,
                transit_z=0.165,
            )
        elif self.phase == "putdown_release":
            pxy = self.putdown_xy if self.putdown_xy is not None else self.pickup_xy
            goal = np.array([pxy[0], pxy[1], 0.055])
            self._stage = Stage(
                name="putdown_release",
                goal=goal,
                sigma=np.array([0.02, 0.02, 0.02]),
                workspace=Workspace(goal, radius=0.0, z_max=0.0),
                bumps=[],
                prompt=f"put the {self.target_color} cube on the table",
                gripper=1.0,
                transit_z=0.16,
            )
        elif self.phase == "putdown_retreat":
            pxy = self.putdown_xy if self.putdown_xy is not None else self.pickup_xy
            goal = np.array([pxy[0], pxy[1], 0.165])
            self._stage = Stage(
                name="putdown_retreat",
                goal=goal,
                sigma=np.array([0.025, 0.025, 0.025]),
                workspace=Workspace(goal, radius=0.0, z_max=0.0),
                bumps=[],
                prompt="press the button",
                gripper=1.0,
                transit_z=0.16,
            )
        elif self.phase == "press_approach":
            offs = [(0.0, 0.0), (0.010, 0.0), (-0.010, 0.0), (0.0, 0.010), (0.0, -0.010)]
            dx, dy = offs[self.press_retries % len(offs)]
            goal = np.array([self.button_xy[0] + dx, self.button_xy[1] + dy, 0.120])
            self._stage = Stage(
                name="press_approach",
                goal=goal,
                sigma=np.array([0.02, 0.02, 0.02]),
                workspace=Workspace(goal, radius=0.0, z_max=0.0),
                bumps=self._make_bumps(include_button=False, include_other_cubes=True, include_putdown_cube=True, height=0.048),
                prompt="press the button",
                gripper=-1.0,
                transit_z=0.215,
            )
        elif self.phase == "press_button":
            offs = [(0.0, 0.0), (0.010, 0.0), (-0.010, 0.0), (0.0, 0.010), (0.0, -0.010)]
            dx, dy = offs[self.press_retries % len(offs)]
            goal = np.array([self.button_xy[0] + dx, self.button_xy[1] + dy, 0.024])
            # Degenerate channel-potential press stage (empty workspace; fallback workspace if contact refused)
            self._stage = Stage(
                name="press_button",
                goal=goal,
                sigma=np.array([0.015, 0.015, 0.015]),
                workspace=Workspace(np.array([goal[0], goal[1], 0.0]), radius=0.055, z_max=0.13),
                bumps=self._make_bumps(include_button=False, include_other_cubes=True, include_putdown_cube=True, height=0.055),
                prompt="press the button",
                gripper=-1.0,
                transit_z=0.135,
            )

    # ---- Premise callbacks
    def _rebuild(self, window, info):
        if not self.allow_model or self.sheet is None or not window.frames:
            return None
        _st, last_o = window.frames[-1]
        fr = pg.frame_from_obs(last_o, "front")
        sc = pg.detect(fr, h_min=0.0042)
        if not sc.objects:
            return None
        res = {}
        broken = info.get("broken", [])
        if "active_target" in broken:
            side = self.active_swing_side()
            if side is not None:
                q = (
                    f"Which numbered object is the {side}-side flat round target disk? "
                    f"(Robot's right-side is on the LEFT of the image; robot's left-side is on the RIGHT.)"
                )
                ans = self.sheet.ask(q, sc.objects, last_o.rgb, keys=(), n_answers=1, tag=f"rebuild_{side}")
                if ans.ok and ans.ids:
                    ob = next((o for o in sc.objects if o.id == ans.ids[0]), None)
                    if ob is not None:
                        other = "left" if side == "right" else "right"
                        other_xy = self.tracker.pos(other)
                        ob_xy = np.asarray(ob.xy, dtype=float)[:2]
                        side_ok = (ob_xy[1] < other_xy[1] - 0.10) if side == "right" else (ob_xy[1] > other_xy[1] + 0.10)
                        if side_ok and float(np.linalg.norm(ob_xy - other_xy)) > 0.14:
                            res["active_target"] = Resolution(True, {"side": side, "xy": list(ob.xy)}, "model:answer_sheet")
        if "cube_in_hand" in broken:
            q = f"Which numbered object is the {self.target_color} cube to pick up?"
            ans = self.sheet.ask(q, sc.objects, last_o.rgb, keys=(), n_answers=1, tag="rebuild_cube")
            if ans.ok and ans.ids:
                ob = next((o for o in sc.objects if o.id == ans.ids[0]), None)
                if ob is not None:
                    res["cube_in_hand"] = Resolution(True, {"action": "repick", "xy": list(ob.xy)}, "model:answer_sheet")
        return res or None

    def _on_resolved(self, name: str, r: Resolution):
        if name == "active_target" and isinstance(r.value, dict) and r.value.get("xy") is not None:
            side = r.value["side"]
            self.tracker.force_update(side, r.value["xy"])
            if self.phase == "swing" and self.active_swing_side() == side:
                self._rebuild_stage()
                self._changed = True
                self.at_target_steps = 0
                self.red_at_target_steps = 0
        elif name == "cube_in_hand" and isinstance(r.value, dict) and r.value.get("action") == "repick":
            self.cube_xy = np.asarray(r.value["xy"], dtype=float)[:2]
            self.phase = "pick"
            self.phase_steps = 0
            self.hover_steps = 0
            self.hold_steps = 0
            self.empty_close_steps = 0
            self._rebuild_stage()
            self._changed = True
            self.fallback_counts["repick_after_drop"] = self.fallback_counts.get("repick_after_drop", 0) + 1

    # ---- Runtime interface
    def stage(self) -> Stage:
        return self._stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def gripper(self, o, cmd: float) -> float:
        if self.expects_cube_in_hand() or self.phase in ("pick_lift", "press_approach", "press_button"):
            return -1.0
        if self.phase in ("pick_pregrasp", "pick_retry_retreat", "putdown_release", "putdown_retreat"):
            return 1.0
        return cmd

    def forced_plan(self, o):
        """Channel-potential execution on field.py for pure transport / pre-grasp / press stages."""
        if self.phase == "pick":
            return None  # Contact / grasp belongs strictly to the policy inside W_pick!
        st = self._stage
        if self.phase == "putdown_release":
            pts = np.repeat(st.goal[None, :], 6, axis=0)
            return {"name": "channel_putdown_release", "points": pts, "grippers": [1.0] * len(pts)}
        if self.phase == "press_button":
            pts, _ = F.correction_path(st, o.p, steps=8, max_step=0.012, budget=0.20)
            return {"name": "channel_press_contact", "points": pts, "grippers": [-1.0] * len(pts)}
        # Pure transport / approach / open-gripper pre-grasp using field.correction_path
        max_step = 0.016 if self.phase in ("swing", "swing_peek", "putdown_lift", "putdown_transit", "press_approach") else 0.012
        n_steps = 8
        pts, _ = F.correction_path(st, o.p, steps=n_steps, max_step=max_step, budget=0.25)
        grip = st.gripper if st.gripper is not None else o.cmd_gripper
        return {"name": f"channel_{self.phase}", "points": pts, "grippers": [grip] * len(pts)}

    def _reperceive_cube(self, o, allow_far: bool = False) -> bool:
        """Re-localize target cube on table after a failed grasp attempt (never hijack onto a non-target cube)."""
        fr = pg.frame_from_obs(o, "front")
        wf = pg.frame_from_obs(o, "wrist") if o.wrist_depth is not None else None
        sc, sc_wb = detect_scene_robust(fr, wf)
        roles = classify_scene(sc, sc_wb, self.target_color)
        if roles.target_cube is None:
            return False
        cand = roles.target_cube
        cand_xy = np.asarray(cand.xy, dtype=float)[:2]
        # Reject if candidate is actually a known non-target cube (e.g. target cube is occluded by arm)
        if any(float(np.linalg.norm(cand_xy - oxy)) < 0.045 for oxy in self.other_cubes_xy):
            return False
        dist_old = float(np.linalg.norm(cand_xy - self.cube_xy))
        if self.fc.fails.get("target_cube", 0) == 2 and (len(self.other_cubes_xy) > 0 or "cube" in roles.uncertain_parts) and self.allow_model and self.sheet is not None:
            status, k2 = pr.verify_target(
                self.sheet, cand.id, sc.objects, o.rgb,
                f"the {self.target_color} cube to pick up", keys=(), counter=self.fc,
            )
            if status == "replaced" and k2 is not None:
                rep = next((ob for ob in sc.objects if ob.id == k2), None)
                if rep is not None:
                    cand = rep
                    cand_xy = np.asarray(cand.xy, dtype=float)[:2]
                    dist_old = 0.0  # model explicitly verified replacement
            elif status == "rejected":
                return False
        if (not allow_far) and dist_old > 0.075:
            return False
        self.cube_xy = cand_xy
        return True

    def _reperceive_button(self, o) -> bool:
        fr = pg.frame_from_obs(o, "front")
        sc, _ = detect_scene_robust(fr, None)
        roles = classify_scene(sc, None, self.target_color)
        if roles.button is None or "button" in roles.uncertain_parts:
            return False
        if _button_score(roles.button) < 0.55:
            return False
        bxy = np.asarray(roles.button.xy, dtype=float)[:2]
        if self.putdown_xy is not None and float(np.linalg.norm(bxy - self.putdown_xy)) < 0.075:
            return False
        if any(float(np.linalg.norm(bxy - oxy)) < 0.065 for oxy in self.other_cubes_xy):
            return False
        self.button_xy = bxy
        return True

    def update(self, o) -> list[str]:
        ev = []
        self.phase_steps += 1

        # Update disk tracker on every step
        self.tracker.update(o, o.step, active_side=self.active_swing_side())

        # During swing, track target dodges immediately without stalling control
        if self.phase == "swing":
            side = self.active_swing_side()
            st = self.tracker.sides[side]
            if st.seen and self.active_target_xy is not None:
                shift = float(np.linalg.norm(st.xy - self.active_target_xy))
                if shift > 0.012:
                    self.active_target_xy = st.xy.copy()
                    self._rebuild_stage()
                    self._changed = True
                    self.at_target_steps = 0
                    self.red_at_target_steps = 0
                    ev.append(f"{side} target moved -> {st.xy.round(3).tolist()}")

        # Run PremiseMonitor (handles stale/lost target rebuilds & dropped-cube recovery)
        self.monitor.update(o, o.step)

        # ---- Phase state machine
        if self.phase == "pick":
            holding = (0.011 < o.finger < 0.0350) and (o.cmd_gripper < 0)
            if holding:
                self.hold_steps += 1
                self.hover_steps = 0
                self.empty_close_steps = 0
                if self.hold_steps >= 5 and o.p[2] > 0.068:
                    self.pickup_xy = self.cube_xy.copy()
                    self._set_phase("swing", ev, f"pick confirmed (z={o.p[2]:.3f}, finger={o.finger:.4f}) -> swing 0/{self.total_swings}")
                elif self.hold_steps >= 8:
                    self.pickup_xy = self.cube_xy.copy()
                    self.cube_xy = o.p[:2].copy()
                    self._set_phase("pick_lift", ev, f"grasped low (z={o.p[2]:.3f}); lifting cleanly")
            else:
                self.hold_steps = 0
                # Detect empty gripper close -> retry with re-perception
                if o.finger < 0.0055 and o.cmd_gripper < 0 and o.p[2] < 0.095:
                    self.empty_close_steps += 1
                else:
                    self.empty_close_steps = 0
                if self.empty_close_steps >= 6:
                    act = self.fc.fail("target_cube", approach=f"grasp_{self.pregrasp_used}", why="empty close")
                    self._reperceive_cube(o)
                    self.fallback_counts["pick_retry"] = self.fallback_counts.get("pick_retry", 0) + 1
                    self._set_phase("pick_retry_retreat", ev, f"missed grasp ({act}); retreating & re-perceiving cube {self.cube_xy.round(3).tolist()}")
                else:
                    # Bound policy hover over unfamiliar objects -> open-gripper pre-grasp descent
                    dxy = float(np.linalg.norm(o.p[:2] - self.cube_xy))
                    if dxy < 0.085 and o.p[2] > 0.052 and o.p[2] < 0.19:
                        self.hover_steps += 1
                    else:
                        self.hover_steps = 0
                    if (self.hover_steps >= 55 or (self.phase_steps >= 130 and o.p[2] > 0.055)) and self.pregrasp_used < 4:
                        self.pregrasp_used += 1
                        self.fallback_counts["pick_pregrasp"] = self.fallback_counts.get("pick_pregrasp", 0) + 1
                        self._set_phase("pick_pregrasp", ev, f"bounded hover ({self.hover_steps} steps); open-gripper pre-grasp descent")

        elif self.phase == "pick_pregrasp":
            d = float(np.linalg.norm(o.p - self._stage.goal))
            if d < 0.015 or self.phase_steps >= 28:
                self._set_phase("pick", ev, f"pre-grasp reached (z={o.p[2]:.3f}); handing grasp to policy")

        elif self.phase == "pick_retry_retreat":
            if (o.p[2] > 0.115 and o.finger > 0.032) or self.phase_steps >= 22:
                self._reperceive_cube(o, allow_far=False)
                if self.fc.fails.get("target_cube", 0) >= 2:
                    self._set_phase("pick_pregrasp", ev, f"retry retreat done -> centered pre-grasp {self.cube_xy.round(3).tolist()}")
                else:
                    self._set_phase("pick", ev, f"retry retreat done -> pick {self.cube_xy.round(3).tolist()}")

        elif self.phase == "pick_lift":
            if o.p[2] > 0.082 or self.phase_steps >= 20:
                self._set_phase("swing", ev, f"lifted to z={o.p[2]:.3f} -> swing 0/{self.total_swings}")

        elif self.phase == "swing":
            side = self.active_swing_side()
            st = self.tracker.sides[side]
            txy = st.xy
            dxy = float(np.linalg.norm(o.p[:2] - txy))
            z = float(o.p[2])
            settled = st.seen and (st.still_steps >= 2) and (not self.monitor.hold)

            if settled and dxy <= 0.028 and z <= 0.100 and st.is_red:
                self.red_at_target_steps += 1
            else:
                self.red_at_target_steps = 0

            if settled and dxy <= 0.025 and z <= 0.095:
                self.at_target_steps += 1
            else:
                self.at_target_steps = 0

            # Never confirm a visit when the target is unseen (it may have dodged behind the arm/cube!).
            # Instead, lift briefly to unocclude the tabletop and re-acquire the active target disk.
            if (not st.seen) and st.unseen_steps >= 6:
                px = float(np.clip(o.p[0] + 0.04, -0.25, 0.08))
                py = float(o.p[1] * 0.75)
                self.peek_goal = np.array([px, py, 0.180], dtype=float)
                self.fallback_counts["swing_peek"] = self.fallback_counts.get("swing_peek", 0) + 1
                self._set_phase("swing_peek", ev, f"{side} target occluded ({st.unseen_steps} steps); lifting to unocclude")
                return ev

            confirmed = None
            if self.red_at_target_steps >= 2:
                confirmed = "red_highlight"
            elif self.at_target_steps >= 14:
                confirmed = "geometry_dwell"

            if confirmed is not None:
                self.visit_log.append({
                    "idx": self.swing_idx, "side": side, "step": o.step, "how": confirmed,
                    "dxy": round(dxy, 4), "z": round(z, 4), "xy": np.round(txy, 4).tolist(),
                })
                self.swing_idx += 1
                if self.swing_idx >= self.total_swings:
                    self.putdown_xy = self._choose_putdown_xy()
                    self._set_phase("putdown_lift", ev,
                                    f"swing {self.swing_idx}/{self.total_swings} ({side}, {confirmed}) done -> putdown at {self.putdown_xy.round(3).tolist()}")
                else:
                    nxt = self.active_swing_side()
                    self._set_phase("swing", ev,
                                    f"swing {self.swing_idx}/{self.total_swings} ({side}, {confirmed}) -> next {nxt}")

        elif self.phase == "swing_peek":
            side = self.active_swing_side()
            st = self.tracker.sides[side]
            if st.seen and o.p[2] >= 0.125:
                self.active_target_xy = st.xy.copy()
                self._set_phase("swing", ev, f"unoccluded {side} target at {st.xy.round(3).tolist()} -> resuming swing")
            elif self.phase_steps >= 18:
                # Wide plus_geo re-acquisition from unobstructed height
                fr = pg.frame_from_obs(o, "front")
                sc_p = pg.detect(fr, h_min=0.0042)
                disks = [ob for ob in sc_p.objects if _is_disk_candidate(ob)]
                other = "left" if side == "right" else "right"
                other_xy = self.tracker.pos(other)
                cand = [
                    d for d in disks
                    if float(np.linalg.norm(np.asarray(d.xy) - other_xy)) > 0.14
                    and ((d.xy[1] < other_xy[1] - 0.08) if side == "right" else (d.xy[1] > other_xy[1] + 0.08))
                ]
                if cand:
                    cand.sort(key=lambda d: float(np.linalg.norm(np.asarray(d.xy) - st.xy)))
                    self.tracker.force_update(side, cand[0].xy)
                    self.active_target_xy = self.tracker.pos(side)
                self._set_phase("swing", ev, f"peek done -> resuming {side} swing at {self.tracker.pos(side).round(3).tolist()}")

        elif self.phase == "putdown_lift":
            if o.p[2] >= 0.145 or self.phase_steps >= 22:
                self._set_phase("putdown_transit", ev, f"putdown lift z={o.p[2]:.3f} -> transit")

        elif self.phase == "putdown_transit":
            dxy = float(np.linalg.norm(o.p[:2] - self.putdown_xy))
            if dxy <= 0.018 or self.phase_steps >= 85:
                self._set_phase("putdown_place", ev, f"over putdown spot (dxy={dxy:.3f}) -> lower")

        elif self.phase == "putdown_place":
            d = float(np.linalg.norm(o.p - self._stage.goal))
            if d <= 0.018 or o.p[2] <= 0.058 or self.phase_steps >= 28:
                self._set_phase("putdown_release", ev, f"lowered to z={o.p[2]:.3f} -> release")

        elif self.phase == "putdown_release":
            if o.finger >= 0.034:
                self.release_steps += 1
            if self.release_steps >= 3 or self.phase_steps >= 18:
                self._set_phase("putdown_retreat", ev, f"released (finger={o.finger:.4f}) -> retreat")

        elif self.phase == "putdown_retreat":
            if o.p[2] >= 0.145 or self.phase_steps >= 24:
                self._reperceive_button(o)
                self._set_phase("press_approach", ev, f"retreated z={o.p[2]:.3f} -> press button {self.button_xy.round(3).tolist()}")

        elif self.phase == "press_approach":
            d = float(np.linalg.norm(o.p - self._stage.goal))
            dxy = float(np.linalg.norm(o.p[:2] - self._stage.goal[:2]))
            if (d <= 0.018 and o.finger <= 0.010) or (dxy <= 0.032 and self.phase_steps >= 60) or self.phase_steps >= 100:
                self._set_phase("press_button", ev, f"above button (d={d:.3f}, finger={o.finger:.4f}) -> press")

        elif self.phase == "press_button":
            if o.p[2] <= 0.044:
                self.press_low_steps += 1
            if self.press_low_steps >= 12 or self.phase_steps >= 36:
                self.press_retries += 1
                self._reperceive_button(o)
                self.fallback_counts["press_retry"] = self.fallback_counts.get("press_retry", 0) + 1
                self._set_phase("press_approach", ev, f"button press retry #{self.press_retries} at {self.button_xy.round(3).tolist()}")

        return ev

    def ledger(self) -> dict:
        return {
            "phase": self.phase,
            "swing_idx": self.swing_idx,
            "total_swings": self.total_swings,
            "target_color": self.target_color,
            "order": [self.first_side, self.second_side],
            "num_repeats": self.num_repeats,
            "dodges": {s: self.tracker.sides[s].dodge_count for s in ("right", "left")},
            "visits": self.visit_log,
            "build": self.build_info,
            "fallbacks": self.fallback_counts,
            "ladder": self.ladder.counts(),
            "retries": self.fc.summary(),
            "sheet": self.sheet.stats() if self.sheet is not None else {},
            "premises": self.monitor.ledger(),
        }


# ---------------------------------------------------------------------------------------------------------
# Entry point: build_plus(ctx)
def _variant(ctx) -> str:
    return (
        ctx.opts.get("variant")
        or os.environ.get("COMPASS_SX_VARIANT")
        or os.environ.get("COMPASS_VPO_VARIANT")
        or "plus"
    ).strip().lower()


def build_plus(ctx) -> SwingXtimesField:
    """Compile SwingXtimes plan and initial geometry from the first execution observation."""
    variant = _variant(ctx)
    allow_model = variant not in ("nomodel", "no_model", "offline")
    max_calls = int(ctx.opts.get("max_model_calls", 6)) if allow_model else 0

    sheet = asr.AnswerSheet(
        max_calls=max(0, min(max_calls, 4)),
        max_seconds=240.0,
        timeout=95,
        retries=0,
        cache_dir=ctx.out / "looks",
        log=ctx.log,
    )
    ladder = pr.FallbackLadder(log=ctx.log)

    # 1. Parse instruction (deterministic first; compile model call only when uncertain)
    parsed = parse_instruction(ctx.instruction)
    build_info = {"variant": variant, "parsed_ok": parsed.ok, "parsed_reasons": list(parsed.reasons), "model_triggers": []}

    target_color = parsed.target_color
    first_side = parsed.first_side
    second_side = parsed.second_side
    num_repeats = parsed.num_repeats

    if not parsed.ok and allow_model and ctx.skill is not None:
        build_info["model_triggers"].append(f"instruction:{';'.join(parsed.reasons)}")
        ans = ctx.compile(retries=0)
        if isinstance(ans, dict) and ans.get("confident", True):
            target_color = ans.get("target_color") or target_color
            first_side = ans.get("first_side") or first_side
            second_side = ans.get("second_side") or second_side
            if isinstance(ans.get("num_repeats"), int) and 1 <= ans["num_repeats"] <= 20:
                num_repeats = int(ans["num_repeats"])
            build_info["compile_used"] = True

    # Safe defaults only if both parser and model could not resolve
    if not target_color:
        target_color = "red"
    if first_side not in ("right", "left"):
        first_side = "right"
    if second_side not in ("right", "left") or second_side == first_side:
        second_side = "left" if first_side == "right" else "right"
    if not isinstance(num_repeats, int) or num_repeats < 1:
        num_repeats = 2

    # 2. Geometry-first scene detection & classification
    o0 = ctx.episode.obs
    fr0 = pg.frame_from_obs(o0, "front")
    wf0 = pg.frame_from_obs(o0, "wrist") if o0.wrist_depth is not None else None
    sc, sc_wb = detect_scene_robust(fr0, wf0)
    roles = classify_scene(sc, sc_wb, target_color)
    build_info["n_objects"] = len(sc.objects)
    build_info["uncertain_parts"] = list(roles.uncertain_parts)
    build_info["scene_reasons"] = list(roles.reasons)

    objs_by_id = {ob.id: ob for ob in sc.objects}

    # 3. Uncertainty-driven look-and-answer calls for any uncertain scene role
    target_cube = roles.target_cube
    button = roles.button
    right_disk = roles.right_disk
    left_disk = roles.left_disk

    if "cube" in roles.uncertain_parts and sc.objects:
        build_info["model_triggers"].append("uncertain_cube")
        ev_c = evc.Evidence(target_cube.id if target_cube else None, (False, roles.reasons))
        d = ladder.decide(
            "target_cube",
            needs_memory=False,
            evidence=ev_c,
            ask=(lambda: sheet.ask(
                f"Which numbered object is the {target_color} cube to pick up?",
                sc.objects, o0.rgb, keys=(),
                hint=f"geometry candidate: {target_cube.id if target_cube else 'none'}",
                n_answers=1, tag="init_cube",
            )) if allow_model else None,
            heuristic=(lambda: target_cube.id if target_cube else None),
            memory_guess=(target_cube.id if target_cube else None),
        )
        if d.value in objs_by_id:
            target_cube = objs_by_id[d.value]

    if "button" in roles.uncertain_parts and sc.objects:
        build_info["model_triggers"].append("uncertain_button")
        ev_b = evc.Evidence(button.id if button else None, (False, roles.reasons))
        d = ladder.decide(
            "button",
            needs_memory=False,
            evidence=ev_b,
            ask=(lambda: sheet.ask(
                "Which numbered object is the stop button (square base with round cap)?",
                sc.objects, o0.rgb, keys=(),
                hint=f"geometry candidate: {button.id if button else 'none'}",
                n_answers=1, tag="init_button",
            )) if allow_model else None,
            heuristic=(lambda: button.id if button else None),
            memory_guess=(button.id if button else None),
        )
        if d.value in objs_by_id:
            button = objs_by_id[d.value]

    if "disks" in roles.uncertain_parts and len(sc.objects) >= 2:
        build_info["model_triggers"].append("uncertain_disks")
        ev_d = evc.Evidence(
            [right_disk.id, left_disk.id] if (right_disk and left_disk) else None,
            (False, roles.reasons),
        )
        d = ladder.decide(
            "target_disks",
            needs_memory=False,
            evidence=ev_d,
            ask=(lambda: sheet.ask(
                "Which TWO numbered objects are the flat round target disks on the table?",
                sc.objects, o0.rgb, keys=(),
                hint=f"geometry candidates: {[x.id for x in (right_disk, left_disk) if x]}",
                n_answers=2, tag="init_disks",
            )) if allow_model else None,
            heuristic=(lambda: [right_disk.id, left_disk.id] if (right_disk and left_disk) else None),
            memory_guess=([right_disk.id, left_disk.id] if (right_disk and left_disk) else None),
        )
        if isinstance(d.value, list) and len(d.value) == 2 and all(x in objs_by_id for x in d.value):
            pair = sorted([objs_by_id[d.value[0]], objs_by_id[d.value[1]]], key=lambda o: o.xy[1])
            right_disk, left_disk = pair[0], pair[1]

    # Record any AnswerSheet calls in ctx.calls for unified accounting
    for rec in sheet.records:
        ctx.calls.append({"kind": f"answer_sheet:{rec.get('tag', '')}", "latency": rec.get("latency"), "usage": rec.get("usage", {})})

    if target_cube is None or button is None or right_disk is None or left_disk is None:
        raise RuntimeError(
            f"SwingXtimes incomplete scene: cube={target_cube is not None} btn={button is not None} "
            f"R={right_disk is not None} L={left_disk is not None} (objs={len(sc.objects)})"
        )

    exclude_ids = {target_cube.id, button.id, right_disk.id, left_disk.id}
    other_cubes_xy = [ob.xy for ob in sc.objects if ob.id not in exclude_ids and ob.top >= 0.018]

    ctx.log(
        f"SwingXtimes compiled: color={target_color} order={first_side}->{second_side} x{num_repeats} "
        f"cube={np.round(target_cube.xy,3).tolist()} R={np.round(right_disk.xy,3).tolist()} "
        f"L={np.round(left_disk.xy,3).tolist()} btn={np.round(button.xy,3).tolist()} "
        f"others={len(other_cubes_xy)} triggers={build_info['model_triggers']}"
    )

    disk_ratios = []
    for dk in (right_disk, left_disk):
        rgb = dk.colour.get("rgb", [160, 160, 160])
        disk_ratios.append(max(float(rgb[1]), float(rgb[2])) / max(float(rgb[0]), 1.0))
    base_gb_ratio = float(min(disk_ratios)) if disk_ratios else 0.95

    return SwingXtimesField(
        ctx=ctx,
        target_color=target_color,
        first_side=first_side,
        second_side=second_side,
        num_repeats=num_repeats,
        cube_xy=target_cube.xy,
        other_cubes_xy=other_cubes_xy,
        button_xy=button.xy,
        right_xy=right_disk.xy,
        left_xy=left_disk.xy,
        plane_z=roles.plane_z,
        sheet=sheet,
        ladder=ladder,
        build_info=build_info,
        allow_model=allow_model,
        base_gb_ratio=base_gb_ratio,
    )
