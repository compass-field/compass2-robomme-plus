"""COMPASS2-High fine skill for RoboMME-Plus VideoPlaceOrder.

Architecture:
  1. Geometry-first scene perception (plus_geo + table-plane-corrected vectorized FastDepthScene):
     - Detects flat circular targets (depth height 0.3..1.85cm, area 22..85cm2), cubes (2.2..7.0cm,
       7..35cm2), and distractor button(s) purely from 3D depth without assuming target color.
     - Fuses front + wrist views with white-balanced + relative chromaticity cube color binding.
  2. Target-focused conditioning-video swap & placement solver (<=512 frames, <4s):
     - Tracks every cube across all (grasp, release) pairs (filtering out empty-fist button presses
       via measured finger width) so distractor cube placement sequences never corrupt target order.
     - Identifies (t_drop, s_drop) for the requested ordinal placement of the requested cube, then
       tracks ONLY that target forward from t_drop to exec_t0 through post-drop swap windows that
       touch its current slot — eliminating pre-drop noise and focusing VLM budget on relevant swaps.
     - Slot-vacancy + two-lane (and straight-line fallback) trajectory permutation solver handling
       pairwise swaps, simultaneous multi-pair swaps, 3-cycles, back-to-back swaps, and arm-occluded
       swaps, with a continuous multi-frame blob tracker fallback if resting slots shift.
  3. High-Effort Uncertainty Principle (AnswerSheet, effort="high", timeout=110s, max_calls=6):
     - Proactive high-effort VLM verification on anomalous lighting (spotlights/tints/dim/bright),
       close cube-color margins, front/wrist disagreement, >3 cubes, or any ambiguous/occluded/coarse
       post-drop swap window touching the tracked target (dense local frame strip, mark_keys=False).
  4. 6-stage field.py controller (pick -> lift_cube -> transport_place -> lower_place ->
     release_dwell -> retreat_up) with policy-native pick prompt, fresh per-stage non-target Bumps,
     policy-owned grasp closure inside W_0, genuine-stall hover guard, expert-matched release dwell
     & upward retreat, plus live PremiseMonitor (TargetCubePresent, TargetSlotStationary) and
     FailureCounter recovery.
"""
from __future__ import annotations

import itertools
import json
import os
import re
import time
from pathlib import Path
from typing import Optional

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from field import Bump, Stage, Workspace, correction_path
from tasks import plus_geo as pg
from tasks import premises as pr
from tasks.answer_sheet import AnswerSheet, gripper_events
from tasks.plus_retry import FailureCounter
from tasks.registry import TaskSpec

EXEC_HORIZON = 5

SPEC = TaskSpec(
    name="VideoPlaceOrder",
    build_plus="tasks.vpo_plus:build_plus",
    robot="gripper",
    skill="videoplaceorder",
    injector="tools.vpo.inject:make_injector",
    opts={
        "use_vlm": True,
        "vlm_effort": "high",
        "vlm_max_calls": 6,
        "vlm_max_seconds": 420,
        "vlm_timeout": 110,
    },
)

# -----------------------------------------------------------------------------------------------
# Instruction parsing
# -----------------------------------------------------------------------------------------------
_ORDINAL_MAP = {
    "first": 1, "1st": 1, "one": 1, "initial": 1,
    "second": 2, "2nd": 2, "two": 2,
    "third": 3, "3rd": 3, "three": 3,
    "fourth": 4, "4th": 4, "four": 4,
    "fifth": 5, "5th": 5, "five": 5,
    "sixth": 6, "6th": 6, "six": 6,
    "seventh": 7, "7th": 7, "seven": 7,
    "eighth": 8, "8th": 8, "eight": 8,
    "ninth": 9, "9th": 9, "nine": 9,
    "tenth": 10, "10th": 10, "ten": 10,
    "eleventh": 11, "11th": 11,
    "twelfth": 12, "12th": 12,
    "last": -1, "final": -1,
    "penultimate": -2, "second-to-last": -2, "second to last": -2, "second last": -2,
    "third-to-last": -3, "third to last": -3, "third last": -3,
}

_COLOR_SYNONYMS = {
    "red": "red", "crimson": "red", "scarlet": "red", "maroon": "red",
    "green": "green", "emerald": "green", "lime": "green",
    "blue": "blue", "navy": "blue", "azure": "blue", "cobalt": "blue",
    "yellow": "yellow", "gold": "yellow", "amber": "yellow",
    "orange": "orange",
    "purple": "purple", "violet": "purple", "magenta": "purple", "lavender": "purple",
    "cyan": "cyan", "teal": "cyan", "turquoise": "cyan", "aqua": "cyan",
    "pink": "pink", "rose": "pink",
    "white": "white", "black": "black", "grey": "grey", "gray": "grey", "brown": "brown",
}

_COLOR_REFS = {
    "red": np.array([1.0, 0.05, 0.05]),
    "green": np.array([0.05, 1.0, 0.05]),
    "blue": np.array([0.05, 0.05, 1.0]),
    "yellow": np.array([0.95, 0.92, 0.08]),
    "orange": np.array([0.95, 0.48, 0.05]),
    "purple": np.array([0.65, 0.20, 0.85]),
    "cyan": np.array([0.08, 0.88, 0.92]),
    "pink": np.array([0.95, 0.45, 0.65]),
    "white": np.array([0.92, 0.92, 0.92]),
    "black": np.array([0.08, 0.08, 0.08]),
    "grey": np.array([0.50, 0.50, 0.50]),
    "brown": np.array([0.55, 0.30, 0.15]),
}


def parse_instruction(instruction: str) -> tuple[Optional[str], Optional[int]]:
    """Extract (cube_color, ordinal) from the task instruction. Positive ordinal is 1-based; negative is from end."""
    s = (instruction or "").lower()
    req_ord = None
    for phrase in ("second-to-last", "second to last", "second last", "third-to-last", "third to last", "third last"):
        if phrase in s:
            req_ord = _ORDINAL_MAP[phrase]
            break
    if req_ord is None:
        for tok in re.findall(r"[a-z0-9]+", s):
            if tok in _ORDINAL_MAP:
                req_ord = _ORDINAL_MAP[tok]
                break
    req_col = None
    m = re.search(r"\b([a-z]+)\s+(?:cube|block|box|object)\b", s)
    if m and m.group(1) in _COLOR_SYNONYMS:
        req_col = _COLOR_SYNONYMS[m.group(1)]
    if req_col is None:
        for tok in re.findall(r"[a-z]+", s):
            if tok in _COLOR_SYNONYMS:
                req_col = _COLOR_SYNONYMS[tok]
                break
    return req_col, req_ord


# -----------------------------------------------------------------------------------------------
# Fast table-plane-corrected depth geometry & object classification
# -----------------------------------------------------------------------------------------------
class FastDepthScene:
    """Vectorized ~2 ms/frame world XYZ + flat-disc extractor for the fixed front camera."""

    def __init__(self, K: np.ndarray, extrinsic: np.ndarray, z_table: float = 0.0, H: int = 256, W: int = 256):
        self.K = np.asarray(K, dtype=np.float64)
        self.R = np.asarray(extrinsic[:3, :3], dtype=np.float64)
        self.t = np.asarray(extrinsic[:3, 3], dtype=np.float64)
        self.z_table = float(z_table)
        self.H, self.W = H, W
        u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
        fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
        ray_c = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u)], axis=-1)
        self.ray_w = np.einsum("ji,hwj->hwi", self.R, ray_c)
        self.origin_w = -self.R.T @ self.t

    def xyz(self, depth_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d = np.asarray(depth_raw, dtype=np.float64)
        if d.ndim == 3:
            d = d[..., 0]
        if np.nanmax(d) > 10.0:
            d = d * 1e-3
        pts = d[..., None] * self.ray_w + self.origin_w
        pts[..., 2] -= self.z_table
        valid = np.isfinite(d) & (d > 0.05) & (d < 3.0)
        return pts, valid

    def project(self, xyz: np.ndarray) -> tuple[int, int]:
        p = np.asarray(xyz, dtype=np.float64).copy()
        p[2] += self.z_table
        pc = self.R @ p + self.t
        if pc[2] <= 1e-5:
            return -1, -1
        u = int(round(self.K[0, 0] * pc[0] / pc[2] + self.K[0, 2]))
        v = int(round(self.K[1, 1] * pc[1] / pc[2] + self.K[1, 2]))
        return u, v

    def flat_blobs(self, pts: np.ndarray, valid: np.ndarray, z_lo: float = 0.0040, z_hi: float = 0.0155,
                   x_range=(-0.50, 0.45), y_range=(-0.55, 0.55), min_px: int = 16) -> list[tuple[np.ndarray, int]]:
        px, py, pz = pts[..., 0], pts[..., 1], pts[..., 2]
        m = (valid & (pz >= z_lo) & (pz <= z_hi)
             & (px >= x_range[0]) & (px <= x_range[1])
             & (py >= y_range[0]) & (py <= y_range[1]))
        lbl, n = ndimage.label(m)
        blobs = []
        for k in range(1, n + 1):
            mk = lbl == k
            cnt = int(mk.sum())
            if cnt < min_px:
                continue
            blobs.append((np.array([float(px[mk].mean()), float(py[mk].mean())]), cnt))
        return blobs


def _default_K(H: int = 256, W: int = 256) -> np.ndarray:
    return np.array([[W / 2.0, 0.0, W / 2.0], [0.0, H / 2.0, H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _estimate_table_z(K: np.ndarray, extrinsic: np.ndarray, depth_raw: np.ndarray) -> float:
    fds = FastDepthScene(K, extrinsic, z_table=0.0, H=depth_raw.shape[0], W=depth_raw.shape[1])
    pts, valid = fds.xyz(depth_raw)
    px, py, pz = pts[..., 0], pts[..., 1], pts[..., 2]
    m = valid & (px > -0.40) & (px < 0.35) & (np.abs(py) < 0.42) & (pz > -0.04) & (pz < 0.03)
    if m.sum() < 200:
        return 0.0
    zs = pz[m]
    z0 = float(np.percentile(zs, 30))
    inl = zs[np.abs(zs - z0) < 0.003]
    return float(np.median(inl)) if len(inl) >= 100 else z0


def classify_scene_objects(scene) -> tuple[list, list, list]:
    """Classify plus_geo Scene objects purely by 3D geometry into (targets, cubes, fixtures)."""
    targets, cubes, fixtures = [], [], []
    for ob in scene.objects:
        top, area = float(ob.top), float(ob.area)
        if 0.0030 <= top <= 0.0185 and 22e-4 <= area <= 85e-4:
            targets.append(ob)
        elif 0.022 <= top <= 0.070 and 7e-4 <= area <= 35e-4:
            cubes.append(ob)
        elif top >= 0.019 and area > 35e-4:
            fixtures.append(ob)
        elif top > 0.018:
            fixtures.append(ob)
    targets.sort(key=lambda o: (round(float(o.xy[0]), 2), round(float(o.xy[1]), 2)))
    cubes.sort(key=lambda o: (round(float(o.xy[0]), 2), round(float(o.xy[1]), 2)))
    return targets, cubes, fixtures


def detect_scene_robust(fr, white_balance: bool = True):
    """Geometry-first two-pass detection:
    Pass 1 (h_min=0.005, fallback 0.003): flat targets & button fixtures.
    Pass 2 (h_min=0.022, expected_area=0.0018, buttons dropped): dedicated cube slice so 50cm2 targets
    never skew median area and touching cubes are cleanly split by color and area."""
    sc = pg.detect(fr, h_min=0.005, white_balance=white_balance)
    tgts, cubes, fix = classify_scene_objects(sc)
    if len(tgts) < 2:
        sc2 = pg.detect(fr, h_min=0.003, white_balance=white_balance)
        tgts2, cubes2, fix2 = classify_scene_objects(sc2)
        if len(tgts2) > len(tgts):
            sc, tgts, cubes, fix = sc2, tgts2, cubes2, fix2
    # Identify real button fixtures (top <= 3.65cm, area >= 44cm2) vs possibly merged 4cm cubes
    buttons = [f for f in fix if float(f.top) <= 0.0365 and float(f.area) >= 44e-4]
    btn_drops = [(np.asarray(b.xy, dtype=float), 0.052) for b in buttons]
    try:
        sc_c = pg.detect(fr, h_min=0.022, expected_area=0.0018, drop_xy=btn_drops, white_balance=white_balance)
        cubes_hi = [
            o for o in sc_c.objects
            if 0.024 <= float(o.top) <= 0.070 and 6e-4 <= float(o.area) <= 38e-4
            and all(float(np.linalg.norm(np.asarray(o.xy) - bxy)) > 0.048 for bxy, _ in btn_drops)
        ]
        cubes_hi.sort(key=lambda o: (round(float(o.xy[0]), 2), round(float(o.xy[1]), 2)))
        if len(cubes_hi) >= len(cubes):
            cubes = cubes_hi
            fix = buttons
    except Exception:
        pass
    return sc, tgts, cubes, fix


# -----------------------------------------------------------------------------------------------
# Cube color scoring & lighting anomaly detection
# -----------------------------------------------------------------------------------------------
def detect_lighting_anomaly(rgb: np.ndarray, pts: np.ndarray, valid: np.ndarray) -> tuple[bool, str]:
    """Detect dim/bright/tinted/spotted lighting on the tabletop (e.g. light_static_color)."""
    px, py, pz = pts[..., 0], pts[..., 1], pts[..., 2]
    tbl = valid & (px > -0.35) & (px < 0.30) & (np.abs(py) < 0.38) & (np.abs(pz) < 0.004)
    if tbl.sum() < 200:
        return False, "insufficient table pixels"
    vals = rgb[tbl].astype(np.float64)
    mean_rgb = vals.mean(axis=0)
    lum = vals.mean(axis=1)
    reasons = []
    if mean_rgb.mean() < 95.0:
        reasons.append(f"dim(mean={mean_rgb.mean():.0f})")
    elif mean_rgb.mean() > 175.0:
        reasons.append(f"bright(mean={mean_rgb.mean():.0f})")
    lum_p90_p10 = float(np.percentile(lum, 92) - np.percentile(lum, 8))
    if lum_p90_p10 > 68.0:
        reasons.append(f"spotlight(p92-p8={lum_p90_p10:.0f})")
    if mean_rgb[2] > mean_rgb[0] * 0.90 or mean_rgb[1] > mean_rgb[0] * 0.95:
        reasons.append(f"tinted(rgb={mean_rgb.round(0).astype(int).tolist()})")
    return bool(reasons), ", ".join(reasons)


def color_match_score(ob, target_color: str) -> float:
    """Return similarity score in [-1, 1] between a GeoObject's colour and `target_color`."""
    col = ob.colour or {}
    rgb = np.asarray(col.get("rgb", [128, 128, 128]), dtype=np.float64) / 255.0
    name = str(col.get("name", "")).lower()
    norm_name = _COLOR_SYNONYMS.get(name, name)
    bonus = 0.25 if norm_name == target_color else 0.0
    ref = _COLOR_REFS.get(target_color)
    if ref is None:
        return bonus
    if target_color in ("white", "black", "grey"):
        dist = float(np.linalg.norm(rgb - ref)) / np.sqrt(3.0)
        return (1.0 - dist) + bonus
    n_rgb = np.linalg.norm(rgb)
    n_ref = np.linalg.norm(ref)
    cos = float(np.dot(rgb, ref) / (n_rgb * n_ref + 1e-8))
    sat = float((rgb.max() - rgb.min()) / (rgb.max() + 1e-6))
    return 0.65 * cos + 0.25 * sat + bonus


def match_cube_to_color(cubes_front: list, cubes_wrist: list, target_color: str,
                        lighting_anom: bool, sheet: Optional[AnswerSheet], current_rgb: np.ndarray,
                        log) -> tuple[int, bool, dict]:
    """Identify index in `cubes_front` matching `target_color`. Proactively calls high-effort VLM when uncertain."""
    if not cubes_front:
        return -1, True, {"reason": "no cubes detected"}
    if len(cubes_front) == 1:
        return 0, False, {"route": "single_cube", "color": cubes_front[0].colour.get("name")}

    scores = []
    wrist_agree = []
    for i, c in enumerate(cubes_front):
        sf = color_match_score(c, target_color)
        sw = None
        w_name = None
        if cubes_wrist:
            dists = [float(np.linalg.norm(np.asarray(c.xy) - np.asarray(w.xy))) for w in cubes_wrist]
            j = int(np.argmin(dists))
            if dists[j] < 0.045:
                sw = color_match_score(cubes_wrist[j], target_color)
                w_name = _COLOR_SYNONYMS.get(str(cubes_wrist[j].colour.get("name", "")).lower(), "")
        s_comb = 0.55 * sf + 0.45 * sw if sw is not None else sf
        scores.append(s_comb)
        f_name = _COLOR_SYNONYMS.get(str(c.colour.get("name", "")).lower(), "")
        wrist_agree.append((w_name is None) or (w_name == f_name))

    order = np.argsort(scores)[::-1]
    best_i = int(order[0])
    margin = float(scores[order[0]] - scores[order[1]]) if len(order) > 1 else 1.0
    name_matches = [i for i, c in enumerate(cubes_front)
                    if _COLOR_SYNONYMS.get(str(c.colour.get("name", "")).lower(), "") == target_color]

    reasons = []
    if lighting_anom:
        reasons.append("anomalous_lighting")
    if margin < 0.22:
        reasons.append(f"low_margin({margin:.2f})")
    if len(name_matches) != 1 or name_matches[0] != best_i:
        reasons.append(f"name_matches={name_matches}_vs_best={best_i}")
    if not all(wrist_agree):
        reasons.append("front_wrist_disagree")
    if len(cubes_front) > 3:
        reasons.append(f"extra_cubes({len(cubes_front)})")
    if target_color not in ("red", "green", "blue"):
        reasons.append(f"unseen_color({target_color})")

    info = {
        "scores": [round(float(x), 3) for x in scores],
        "margin": round(margin, 3),
        "best_geo": best_i,
        "trigger_reasons": reasons,
        "route": "evidence",
    }
    if reasons and sheet is not None:
        cands = []
        for idx, c in enumerate(cubes_front, start=1):
            cands.append({
                "id": idx,
                "bbox": c.bbox,
                "xy": f"({c.xy[0]:+.3f}, {c.xy[1]:+.3f})",
                "top_cm": f"{c.top * 100:.1f}",
            })
        q = (f"Which single numbered cube (1..{len(cands)}) is the {target_color} cube? "
             f"Look closely at the actual cube color in the image and zoomed crops, accounting for any colored "
             f"spotlights or shadows on the table. Ignore flat circular targets and any square button.")
        log(f"  vpo cube VLM verify ({', '.join(reasons)}): querying effort={sheet.effort}")
        ans = sheet.ask(q, candidates=cands, current=current_rgb, keys=[], hint=None,
                        blends=False, crops=1, n_answers=1)
        info["vlm"] = {"ok": ans.ok, "ids": ans.ids, "conf": ans.confidence, "reason": ans.reason, "lat": round(ans.latency, 1)}
        if ans.ok and ans.ids and 1 <= ans.ids[0] <= len(cubes_front):
            chosen = ans.ids[0] - 1
            info["route"] = "model"
            if chosen != best_i:
                log(f"  vpo cube VLM OVERRODE geo {best_i} -> {chosen} ({ans.reason})")
            else:
                log(f"  vpo cube VLM confirmed cube {chosen} ({ans.confidence}, {ans.latency:.1f}s)")
            return chosen, (ans.confidence == "low"), info
        log(f"  vpo cube VLM failed ({ans.reason}); keeping geo best {best_i}")
        return best_i, True, info
    return best_i, bool(reasons), info


# -----------------------------------------------------------------------------------------------
# Two-lane / general permutation swap solver + target-focused VLM ambiguity resolver
# -----------------------------------------------------------------------------------------------
def _arc_points(p_a: np.ndarray, p_b: np.ndarray, s: float, lane_offset: float) -> tuple[np.ndarray, np.ndarray]:
    u = 0.5 - 0.5 * np.cos(np.pi * s)
    d = p_b - p_a
    L = float(np.linalg.norm(d))
    base = (1.0 - u) * p_a + u * p_b
    if L < 1e-6 or lane_offset <= 1e-6:
        return base, base
    perp = np.array([-d[1], d[0]]) / L
    bump = np.sin(np.pi * s) * lane_offset
    return base + bump * perp, base - bump * perp


def _score_directed_arc(pa: np.ndarray, pb: np.ndarray, win_blobs: list, ts_win: list[int],
                        t0: float, t1: float, lo: float, sign: float) -> tuple[float, list[np.ndarray]]:
    c_sum, c_cnt = 0.0, 0
    series = []
    denom = max(1.0, t1 - t0)
    for idx_f, t in enumerate(ts_win):
        s = float(np.clip((t - t0) / denom, 0.0, 1.0))
        q_pos, q_neg = _arc_points(pa, pb, s, lo)
        q = q_pos if sign > 0 else q_neg
        series.append(q)
        if 0.08 <= s <= 0.92:
            blobs = win_blobs[idx_f]
            if blobs:
                d = min(float(np.linalg.norm(bx - q)) for bx, _ in blobs)
                c_sum += min(d, 0.08)
                c_cnt += 1
    return (c_sum / c_cnt if c_cnt > 0 else 0.08), series


def _score_permutation_at_phase(perm_edges: list[tuple[int, int]], win_blobs: list, slots: list[np.ndarray],
                                ts_win: list[int], t0: float, t1: float,
                                allow_straight: bool = False,
                                static_xy: Optional[list[np.ndarray]] = None) -> tuple[float, float, float]:
    edge_set = set(perm_edges)
    visited = set()
    all_series = []
    pred_costs = []
    lo_grid = (0.0, 0.05, 0.08, 0.10, 0.13) if allow_straight else (0.05, 0.08, 0.10, 0.13)

    for a, b in perm_edges:
        if (a, b) in visited:
            continue
        if (b, a) in edge_set:
            visited.add((a, b))
            visited.add((b, a))
            best_c, best_sa, best_sb = 1e9, None, None
            for lo in lo_grid:
                signs = (1.0,) if lo == 0.0 else (1.0, -1.0)
                for sign in signs:
                    ca, sa = _score_directed_arc(slots[a], slots[b], win_blobs, ts_win, t0, t1, lo, sign)
                    cb, sb = _score_directed_arc(slots[b], slots[a], win_blobs, ts_win, t0, t1, lo, sign)
                    c_pair = 0.5 * (ca + cb)
                    if c_pair < best_c:
                        best_c, best_sa, best_sb = c_pair, sa, sb
            pred_costs.append(best_c)
            pred_costs.append(best_c)
            all_series.append(best_sa)
            all_series.append(best_sb)
        else:
            visited.add((a, b))
            best_c, best_s = 1e9, None
            for lo in (0.0, 0.05, 0.09):
                signs = (1.0,) if lo == 0.0 else (1.0, -1.0)
                for sign in signs:
                    c, ser = _score_directed_arc(slots[a], slots[b], win_blobs, ts_win, t0, t1, lo, sign)
                    if c < best_c:
                        best_c, best_s = c, ser
            pred_costs.append(best_c)
            all_series.append(best_s)

    pred_to_obs = float(np.mean(pred_costs)) if pred_costs else 1.0
    o2p_sum, o2p_cnt = 0.0, 0
    denom = max(1.0, t1 - t0)
    for idx_f, t in enumerate(ts_win):
        s = float(np.clip((t - t0) / denom, 0.0, 1.0))
        if s < 0.12 or s > 0.88:
            continue
        preds_t = [ser[idx_f] for ser in all_series]
        if not preds_t:
            continue
        for bx, cnt in win_blobs[idx_f]:
            if cnt < 55:
                continue
            if static_xy and min(float(np.linalg.norm(bx - sx)) for sx in static_xy) <= 0.055:
                continue
            if min(float(np.linalg.norm(bx - sl)) for sl in slots) > 0.028:
                d = min(float(np.linalg.norm(bx - qp)) for qp in preds_t)
                o2p_sum += min(d, 0.12)
                o2p_cnt += 1
    obs_to_pred = o2p_sum / max(1, o2p_cnt)
    return pred_to_obs + 1.5 * obs_to_pred, pred_to_obs, obs_to_pred


def score_permutation_opt(perm_edges: list[tuple[int, int]], win_blobs: list, slots: list[np.ndarray],
                          ts_win: list[int], t_first: int, t_last: int,
                          allow_straight: bool = False,
                          static_xy: Optional[list[np.ndarray]] = None) -> tuple[float, float, float]:
    pad_grid = [(3.5, 3.5), (6.0, 2.0), (2.0, 6.0), (6.5, 6.5), (1.0, 1.0)]
    best = (1e9, 1e9, 1e9)
    for pl, pr_pad in pad_grid:
        t0, t1 = float(t_first) - pl, float(t_last) + pr_pad
        if t1 - t0 < 10.0:
            mid = 0.5 * (t0 + t1)
            t0, t1 = mid - 13.0, mid + 13.0
        res = _score_permutation_at_phase(perm_edges, win_blobs, slots, ts_win, t0, t1,
                                          allow_straight=allow_straight, static_xy=static_xy)
        if res[0] < best[0]:
            best = res
    return best


def _all_perfect_matchings(items: list[int]):
    if not items:
        yield []
        return
    if len(items) % 2 != 0:
        return
    first = items[0]
    for i in range(1, len(items)):
        pair = (first, items[i])
        rest = items[1:i] + items[i + 1:]
        for sub in _all_perfect_matchings(rest):
            yield [pair] + sub


def _matching_to_edges(matching: list[tuple[int, int]]) -> list[tuple[int, int]]:
    edges = []
    for a, b in matching:
        edges.append((a, b))
        edges.append((b, a))
    return edges


def _three_cycles(items: list[int]) -> list[list[tuple[int, int]]]:
    a, b, c = items
    return [[(a, b), (b, c), (c, a)], [(a, c), (c, b), (b, a)]]


def _split_long_window(idxs: np.ndarray, sample_idx: np.ndarray, empty_mat: np.ndarray, M: int) -> list[np.ndarray]:
    if len(idxs) < 4:
        return [idxs]
    span = int(sample_idx[idxs[-1]] - sample_idx[idxs[0]])
    if span <= 38:
        return [idxs]
    counts = empty_mat[idxs].sum(axis=1)
    best_cut, best_score = None, -1.0
    for c in range(1, len(idxs) - 1):
        t_left = sample_idx[idxs[c - 1]] - sample_idx[idxs[0]]
        t_right = sample_idx[idxs[-1]] - sample_idx[idxs[c]]
        if t_left < 8 or t_right < 8:
            continue
        left_slots = set(np.where(empty_mat[idxs[:c]].any(axis=0))[0].tolist())
        right_slots = set(np.where(empty_mat[idxs[c:]].any(axis=0))[0].tolist())
        overlap = len(left_slots & right_slots) / max(1, len(left_slots | right_slots))
        left_max = int(counts[:c].max()) if c > 0 else 0
        right_max = int(counts[c + 1:].max()) if c + 1 < len(counts) else 0
        is_zero_bridge = (int(counts[c]) == 0 and left_max >= 1 and right_max >= 1)
        is_deep_valley = (span > 44 and int(counts[c]) < min(left_max, right_max) and int(counts[c]) <= 1)
        score = (1.5 if is_zero_bridge else (1.0 - overlap)) - 0.15 * float(counts[c])
        if (overlap < 0.5 or is_zero_bridge or is_deep_valley) and score > best_score:
            best_score, best_cut = score, c
    if best_cut is not None:
        return _split_long_window(idxs[:best_cut], sample_idx, empty_mat, M) + \
               _split_long_window(idxs[best_cut:], sample_idx, empty_mat, M)
    return [idxs]


def _vlm_verify_swap_window(sheet: AnswerSheet, rgb_seq: np.ndarray, sample_idx: np.ndarray,
                            win_idxs: list[int], slots: list[np.ndarray], slot_uvs: list[tuple[int, int]],
                            active: list[int], occ_cands: list[int], n_pairs: int,
                            focus_slot: Optional[int], log) -> Optional[list[tuple[int, int]]]:
    """Query high-effort VLM with dense local frames covering the exact swap window (unbiased, mark_keys=False)."""
    if sheet is None or not win_idxs:
        return None
    pick = np.unique(np.linspace(0, len(win_idxs) - 1, min(6, len(win_idxs))).round().astype(int))
    chosen_idxs = [win_idxs[i] for i in pick]
    cands = []
    for i, (u, v) in enumerate(slot_uvs, start=1):
        u0, v0, u1, v1 = max(0, u - 14), max(0, v - 14), min(255, u + 14), min(255, v + 14)
        status = "emptied" if (i - 1) in active else ("arm_occluded" if (i - 1) in occ_cands else "stationary")
        cands.append({
            "id": i,
            "bbox": [u0, v0, u1, v1],
            "xy": f"({slots[i - 1][0]:+.3f}, {slots[i - 1][1]:+.3f})",
            "depth_status": status,
        })
    keys = [(f"swap frame t={int(sample_idx[k])}", rgb_seq[k]) for k in chosen_idxs[1:]]
    if focus_slot is not None:
        fs1 = focus_slot + 1
        participating = sorted(set(active) | set(occ_cands))
        if focus_slot in active:
            other_1b = [s + 1 for s in participating if s != focus_slot]
            q = (f"In this short clip of consecutive frames, flat circular targets slide along arcs and swap slots. "
                 f"Depth confirms slot {fs1} EMPTIED and exchanged targets with one of the other active slots {other_1b} "
                 f"(it did NOT stay at slot {fs1}). Trace the target that leaves slot {fs1} in current.png across all key "
                 f"frames from departure to arrival. Which single slot number from {other_1b} does it land on? "
                 f"Return exactly 1 slot number.")
            valid_dsts = set(s for s in participating if s != focus_slot)
        else:
            cand_1b = [s + 1 for s in participating]
            q = (f"In this short clip of consecutive frames, flat circular targets slide between numbered slots. "
                 f"Slot {fs1} was partially occluded by the robot arm. Trace whether the target at slot {fs1} swapped "
                 f"with one of {cand_1b}, or stayed stationary at slot {fs1}. Return exactly 1 slot number.")
            valid_dsts = set(participating) | {focus_slot}
        log(f"  vpo swap VLM focus S{focus_slot} (id={fs1}) t=[{int(sample_idx[win_idxs[0]])}..{int(sample_idx[win_idxs[-1]])}] "
            f"active={active} occ={occ_cands}")
        ans = sheet.ask(q, candidates=cands, current=rgb_seq[chosen_idxs[0]], keys=keys,
                        hint=None, mark_keys=False, blends=False, crops=0, n_answers=1)
        if not ans.ok or len(ans.ids) != 1 or ans.confidence == "low":
            log(f"  vpo swap VLM unusable (ok={ans.ok} ids={ans.ids} conf={ans.confidence} reason={ans.reason})")
            return None
        dst = ans.ids[0] - 1
        if dst < 0 or dst >= len(slots) or (valid_dsts and dst not in valid_dsts):
            log(f"  vpo swap VLM returned invalid/non-participating dst S{dst} (valid={sorted(valid_dsts)}); ignoring")
            return None
        log(f"  vpo swap VLM tracked S{focus_slot} -> S{dst} (conf={ans.confidence}, {ans.latency:.1f}s): {ans.reason}")
        return [(focus_slot, dst), (dst, focus_slot)] if dst != focus_slot else []
    # General multi-pair query
    n_ans = 2 * n_pairs
    q = (f"In this short clip of consecutive frames, {n_pairs} pair(s) of flat circular targets slide and exchange places. "
         f"Trace each moving target's arc independently from entry to exit. "
         f"Return {n_ans} slot numbers ordered as pairs [a1, b1, ...] where a1 swapped with b1.")
    ans = sheet.ask(q, candidates=cands, current=rgb_seq[chosen_idxs[0]], keys=keys,
                    hint=None, mark_keys=False, blends=False, crops=0, n_answers=n_ans)
    if not ans.ok or len(ans.ids) != n_ans or ans.confidence == "low":
        return None
    zero_ids = [x - 1 for x in ans.ids]
    if any(x < 0 or x >= len(slots) for x in zero_ids) or len(set(zero_ids)) != n_ans:
        return None
    return _matching_to_edges([(zero_ids[2 * k], zero_ids[2 * k + 1]) for k in range(n_pairs)])


def _solve_continuous_fallback(fds: FastDepthScene, depth_vid: np.ndarray, sample_idx: np.ndarray,
                               start_k: int, start_xy: np.ndarray, slots_ex: list[np.ndarray],
                               z_lo: float, z_hi: float) -> int:
    """Track a single target continuously from frame start_k (at start_xy) to exec_t0 if slots aren't invariant."""
    cur_xy = start_xy.copy()
    vel = np.zeros(2)
    last_t = int(sample_idx[start_k])
    unseen = 0
    for k in range(start_k + 1, len(sample_idx)):
        t = int(sample_idx[k])
        pts, valid = fds.xyz(depth_vid[k])
        dets = [b[0] for b in fds.flat_blobs(pts, valid, z_lo=z_lo, z_hi=z_hi)]
        if not dets:
            unseen += 1
            continue
        dt = max(1, t - last_t)
        pred = cur_xy + vel * min(dt, 10) * 0.5
        gate = 0.065 + 0.015 * min(unseen, 12)
        best_xy = min(dets, key=lambda xy: min(float(np.linalg.norm(xy - pred)), float(np.linalg.norm(xy - cur_xy))))
        d = min(float(np.linalg.norm(best_xy - pred)), float(np.linalg.norm(best_xy - cur_xy)))
        if d < gate:
            vel = 0.5 * vel + 0.5 * (best_xy - cur_xy) / dt
            cur_xy = best_xy.copy()
            last_t = t
            unseen = 0
        else:
            unseen += 1
            vel *= 0.7
    dists = [float(np.linalg.norm(s - cur_xy)) for s in slots_ex]
    return int(np.argmin(dists)) if dists else 0


def solve_conditioning_video(rgb_vid: np.ndarray, depth_vid: np.ndarray, eef_vid: np.ndarray,
                             grip_vid: np.ndarray, src_idx: np.ndarray, fds: FastDepthScene,
                             slots0: list[np.ndarray], slots_ex: list[np.ndarray],
                             cubes0: list, cubes_ex: list, target_cube_idx_ex: int,
                             req_ord: int, target_top_med: float,
                             sheet: Optional[AnswerSheet], log,
                             fixtures_xy: Optional[list[np.ndarray]] = None) -> dict:
    """Solve the conditioning video using target-focused forward swap tracking from the requested drop!"""
    t_start_wall = time.time()
    N_s = len(src_idx)
    dt_med = float(np.median(np.diff(src_idx))) if N_s > 1 else 1.0
    M = len(slots0)
    z_thresh = max(0.0025, min(0.0050, 0.52 * target_top_med))
    z_hi_tgt = max(0.0145, target_top_med + 0.007)

    max_slot_diff = 9.9
    if M > 0 and len(slots_ex) > 0:
        d_s0_to_ex = [min(float(np.linalg.norm(p - q)) for q in slots_ex) for p in slots0]
        if len(slots_ex) == M:
            max_slot_diff = max(d_s0_to_ex)
        else:
            # Handle single-frame occlusion/glitch at demo_t0 where slots0 is a clean subset of stationary slots_ex
            matched_frac = sum(1 for d in d_s0_to_ex if d <= 0.028) / max(1, len(d_s0_to_ex))
            if len(slots_ex) >= 2 and matched_frac >= 0.75:
                pts0, val0 = fds.xyz(depth_vid[0])
                pz0 = pts0[..., 2]
                occ_or_present = 0
                for sx in slots_ex:
                    u0, v0 = fds.project(np.array([sx[0], sx[1], max(0.005, target_top_med)]))
                    if 3 <= u0 < fds.W - 3 and 3 <= v0 < fds.H - 3:
                        pv0 = val0[v0 - 3:v0 + 4, u0 - 3:u0 + 4]
                        if (not pv0.any()) or float(np.median(pz0[v0 - 3:v0 + 4, u0 - 3:u0 + 4][pv0])) >= z_thresh:
                            occ_or_present += 1
                    else:
                        occ_or_present += 1
                if occ_or_present / len(slots_ex) >= 0.75:
                    max_slot_diff = float(np.median(d_s0_to_ex))
    slot_invariant = (len(slots_ex) >= 2 and max_slot_diff <= 0.028)
    slots = [np.asarray(s, dtype=float) for s in (slots_ex if slot_invariant else (slots0 if slots0 else slots_ex))]
    M = len(slots)

    # 1. Track EVERY cube's (grasp, release) placement events first! (Filters out button presses via finger width!)
    min_len = 1 if dt_med > 2.5 else 3
    demo_ev = gripper_events(grip_vid[:, 0], closed=0.032, min_len=min_len)
    grasp_release_pairs = []
    cur_grasp = None
    for idx_e, kind in demo_ev:
        if kind == "grasp":
            cur_grasp = idx_e
        elif kind == "release" and cur_grasp is not None:
            mid_slice = grip_vid[cur_grasp:max(cur_grasp + 1, idx_e), 0]
            if len(mid_slice) >= 4:
                mid_slice = mid_slice[1:-1]
            med_f = float(np.median(mid_slice)) if len(mid_slice) > 0 else 0.0
            if 0.006 <= med_f <= 0.034:
                grasp_release_pairs.append((cur_grasp, idx_e, med_f))
            cur_grasp = None

    n_cubes = len(cubes0)
    cube_pos = [np.asarray(c.xy, dtype=float).copy() for c in cubes0]
    cube_visits = [[] for _ in range(n_cubes)]  # [(frame_k, src_t, slot_then, drop_xy)]
    rad = max(2, int(round(10.0 / dt_med)))
    unmatched_grasps = 0

    for gi, ri, med_f in grasp_release_pairs:
        w_g = slice(max(0, gi - rad), min(N_s, gi + rad + 1))
        g_zmin = w_g.start + int(np.argmin(eef_vid[w_g, 2]))
        g_xy = eef_vid[g_zmin, :2].copy()
        w_r = slice(max(0, ri - rad), min(N_s, ri + rad + 1))
        r_zmin = w_r.start + int(np.argmin(eef_vid[w_r, 2]))
        r_xy = eef_vid[r_zmin, :2].copy()

        if n_cubes == 0:
            continue
        dists = [float(np.linalg.norm(cp - g_xy)) for cp in cube_pos]
        ci = int(np.argmin(dists))
        if dists[ci] >= 0.065:
            unmatched_grasps += 1
            continue
        cube_pos[ci] = r_xy.copy()
        if M > 0:
            s_dists = [float(np.linalg.norm(s - r_xy)) for s in slots]
            si = int(np.argmin(s_dists))
            if s_dists[si] < 0.048:
                cube_visits[ci].append((ri, int(src_idx[ri]), si, r_xy.copy()))

    # Match exec_t0 target cube to its demo_t0 cube index
    target_ci_demo = -1
    cube_match_err = 9.9
    if n_cubes > 0 and 0 <= target_cube_idx_ex < len(cubes_ex):
        ex_xy = np.asarray(cubes_ex[target_cube_idx_ex].xy, dtype=float)
        dists_end = [float(np.linalg.norm(cp - ex_xy)) for cp in cube_pos]
        target_ci_demo = int(np.argmin(dists_end))
        cube_match_err = dists_end[target_ci_demo]
        if cube_match_err > 0.08:
            dists_0 = [float(np.linalg.norm(np.asarray(c.xy, dtype=float) - ex_xy)) for c in cubes0]
            ci0 = int(np.argmin(dists_0))
            if dists_0[ci0] < cube_match_err:
                target_ci_demo, cube_match_err = ci0, dists_0[ci0]

    visits = cube_visits[target_ci_demo] if 0 <= target_ci_demo < n_cubes else []
    target_drop = None
    if visits and req_ord is not None:
        if req_ord > 0 and req_ord <= len(visits):
            target_drop = visits[req_ord - 1]
        elif req_ord < 0 and abs(req_ord) <= len(visits):
            target_drop = visits[req_ord]
    if target_drop is None and visits:
        target_drop = visits[-1]

    if target_drop is None or M == 0:
        return {
            "slot_invariant": slot_invariant, "max_slot_diff_mm": round(max_slot_diff * 1000.0, 2),
            "n_frames": N_s, "dt_med": round(dt_med, 2), "n_windows": 0, "n_swaps": 0,
            "post_drop_windows_touching": 0, "ambiguous_windows": 0, "vlm_swap_calls": 0,
            "unmatched_grasps": unmatched_grasps, "cube_match_err_mm": round(cube_match_err * 1000.0, 1),
            "target_visits": [], "chosen_slot_ex": 0, "wall_s": round(time.time() - t_start_wall, 2),
        }

    drop_k, t_drop, s_drop, drop_xy = target_drop

    # If resting slots shifted, run continuous tracker from drop_k to end
    if not slot_invariant:
        chosen_slot_ex = _solve_continuous_fallback(fds, depth_vid, src_idx, drop_k, drop_xy, slots_ex, z_thresh, z_hi_tgt)
        return {
            "slot_invariant": False, "max_slot_diff_mm": round(max_slot_diff * 1000.0, 2),
            "n_frames": N_s, "dt_med": round(dt_med, 2), "n_windows": 0, "n_swaps": 0,
            "post_drop_windows_touching": 0, "ambiguous_windows": 0, "vlm_swap_calls": 0,
            "unmatched_grasps": unmatched_grasps, "cube_match_err_mm": round(cube_match_err * 1000.0, 1),
            "target_visits": [{"ord": i + 1, "t": tv, "slot_then": si} for i, (_, tv, si, _) in enumerate(visits)],
            "chosen_slot_ex": chosen_slot_ex, "wall_s": round(time.time() - t_start_wall, 2),
        }

    # 2. Scan ONLY frames from drop_k to N_s - 1! (Pre-drop swaps CANNOT affect where s_drop goes after t_drop!)
    slot_uv = [fds.project(np.array([s[0], s[1], max(0.005, target_top_med)])) for s in slots]
    scan_start = max(0, drop_k - 1)
    L = N_s - scan_start
    empty_mat = np.zeros((L, M), dtype=bool)
    occ_mat = np.zeros((L, M), dtype=bool)
    blobs_per_frame = [[] for _ in range(L)]
    off_slot_any = np.zeros(L, dtype=bool)

    for rel_k in range(L):
        k = scan_start + rel_k
        pts, valid = fds.xyz(depth_vid[k])
        pz = pts[..., 2]
        for i, (u, v) in enumerate(slot_uv):
            if u < 0 or v < 0 or u >= fds.W or v >= fds.H:
                occ_mat[rel_k, i] = True
                continue
            pv = valid[max(0, v - 3):v + 4, max(0, u - 3):u + 4]
            if not pv.any():
                occ_mat[rel_k, i] = True
                continue
            med_z = float(np.median(pz[max(0, v - 3):v + 4, max(0, u - 3):u + 4][pv]))
            if med_z < z_thresh:
                empty_mat[rel_k, i] = True
            elif med_z > z_hi_tgt:
                occ_mat[rel_k, i] = True
        if empty_mat[rel_k].any() or int(occ_mat[rel_k].sum()) >= 2:
            blobs = fds.flat_blobs(pts, valid, z_lo=z_thresh, z_hi=z_hi_tgt)
            blobs_per_frame[rel_k] = blobs
            if not empty_mat[rel_k].any():
                for bx, cnt in blobs:
                    if cnt >= 35 and min(float(np.linalg.norm(bx - s)) for s in slots) > 0.036:
                        off_slot_any[rel_k] = True
                        break

    sub_src = src_idx[scan_start:]
    if dt_med <= 3.0:
        for i in range(M):
            for rk in range(1, L - 1):
                if not empty_mat[rk, i] and empty_mat[rk - 1, i] and empty_mat[rk + 1, i]:
                    if sub_src[rk + 1] - sub_src[rk - 1] <= 6:
                        empty_mat[rk, i] = True

    active_signal = empty_mat.any(axis=1) | off_slot_any
    lbl, n_raw_win = ndimage.label(active_signal)
    raw_windows = []
    for w in range(1, n_raw_win + 1):
        idxs = np.where(lbl == w)[0]
        if len(idxs) == 0:
            continue
        if not empty_mat[idxs].any() and len(idxs) < 2:
            continue
        raw_windows.extend(_split_long_window(idxs, sub_src, empty_mat, M))

    # 3. Track ONLY `cur_slot` forward from `s_drop` through post-drop swap windows!
    cur_slot = s_drop
    touching_windows = 0
    total_swaps_after_drop = 0
    ambiguous_touching = 0
    vlm_swap_calls = 0
    trace_hops = [{"t": t_drop, "slot": s_drop, "how": "drop"}]

    for idxs in raw_windows:
        t_first, t_last = int(sub_src[idxs[0]]), int(sub_src[idxs[-1]])
        t_mid = 0.5 * (t_first + t_last)
        if t_mid <= t_drop:
            continue
        if dt_med <= 2.5 and (t_last - t_first) < 5:
            continue
        min_hits = 1 if dt_med >= 4.0 else max(1, int(round(5.0 / dt_med)))
        active = [i for i in range(M) if empty_mat[idxs, i].sum() >= min_hits]
        occ_cands = [i for i in range(M) if i not in active and occ_mat[idxs, i].mean() > 0.30]

        # Skip any swap window that does NOT involve `cur_slot`!
        if cur_slot not in active and cur_slot not in occ_cands:
            continue

        # Fast-path: if `cur_slot` is in occ_cands ONLY and `active` already has an even count >=2 with NO extra blobs:
        # Wait: still verify if `cur_slot` actually moved (only if len(active) is odd, or empty active + off_slot)!
        if cur_slot not in active and (len(active) % 2 == 0 and len(active) >= 2):
            # All emptied slots form complete pairs; cur_slot stayed stationary under arm/cube!
            continue

        touching_windows += 1
        i0, i1 = max(0, int(idxs[0]) - 1), min(L - 1, int(idxs[-1]) + 1)
        rel_win = list(range(i0, i1 + 1))
        abs_win = [scan_start + rk for rk in rel_win]
        ts_win = [int(sub_src[rk]) for rk in rel_win]
        win_blobs = []
        for rk in rel_win:
            if blobs_per_frame[rk]:
                win_blobs.append(blobs_per_frame[rk])
            else:
                pts, valid = fds.xyz(depth_vid[scan_start + rk])
                win_blobs.append(fds.flat_blobs(pts, valid, z_lo=z_thresh, z_hi=z_hi_tgt))

        static_obs = list(fixtures_xy or []) + [np.asarray(c.xy, dtype=float) for c in cubes_ex]
        cand_perms = []
        moving_only_blobs = None
        if len(active) == 0 and len(occ_cands) >= 2 and (t_last - t_first) >= 12:
            moving_only_blobs = [
                [
                    (bx, cnt) for bx, cnt in fb
                    if cnt >= 55
                    and (not static_obs or min(float(np.linalg.norm(bx - sx)) for sx in static_obs) > 0.055)
                    and min(float(np.linalg.norm(bx - sl)) for sl in slots) > 0.035
                ]
                for fb in win_blobs
            ]
            if sum(1 for mb in moving_only_blobs if mb) >= 2:
                for a, b in itertools.combinations(occ_cands, 2):
                    cand_perms.append(([(a, b), (b, a)], "occ_pair"))
        elif len(active) % 2 == 0 and len(active) >= 2:
            for m in _all_perfect_matchings(active):
                cand_perms.append((_matching_to_edges(m), "pairs"))
        elif len(active) % 2 == 1:
            pool = occ_cands if occ_cands else [i for i in range(M) if i not in active]
            for oc in pool:
                for m in _all_perfect_matchings(active + [oc]):
                    cand_perms.append((_matching_to_edges(m), "pairs+occ"))
            if len(active) == 3:
                for cyc in _three_cycles(active):
                    cand_perms.append((cyc, "3cycle"))

        if not cand_perms:
            continue

        scored = []
        for edges, kind in cand_perms:
            blobs_use = moving_only_blobs if (kind == "occ_pair" and moving_only_blobs is not None) else win_blobs
            tot, p2o, o2p = score_permutation_opt(edges, blobs_use, slots, ts_win, t_first, t_last,
                                                  allow_straight=False, static_xy=static_obs)
            if kind == "occ_pair" and (p2o > 0.025 or o2p > 0.025):
                continue
            scored.append((tot, p2o, o2p, edges, kind))
        if scored and min(x[0] for x in scored) > 0.045:
            scored = []
            for edges, kind in cand_perms:
                blobs_use = moving_only_blobs if (kind == "occ_pair" and moving_only_blobs is not None) else win_blobs
                tot, p2o, o2p = score_permutation_opt(edges, blobs_use, slots, ts_win, t_first, t_last,
                                                      allow_straight=True, static_xy=static_obs)
                if kind == "occ_pair" and (p2o > 0.025 or o2p > 0.025):
                    continue
                scored.append((tot, p2o, o2p, edges, kind))
        if not scored:
            continue
        scored.sort(key=lambda x: x[0])
        best_tot, _, _, best_edges, best_kind = scored[0]
        # Compute margin specifically between top-2 candidates that send `cur_slot` to DIFFERENT destinations!
        def _dest_of(edges, s):
            for a, b in edges:
                if a == s:
                    return b
            return s
        best_dst = _dest_of(best_edges, cur_slot)
        alt_costs = [x[0] for x in scored[1:] if _dest_of(x[3], cur_slot) != best_dst]
        margin = (min(alt_costs) - best_tot) if alt_costs else 9.9
        how = "evidence"

        # High-effort VLM check when 3D depth trajectory is genuinely uncertain, occluded, or coarsely sampled
        need_vlm = bool(alt_costs) and (
            margin < 0.022
            or (best_tot > 0.085 and margin < 0.045)
            or (cur_slot not in active and margin < 0.040)
            or (dt_med >= 7.5 and len(active) >= 4 and margin < 0.045)
        )
        if need_vlm:
            ambiguous_touching += 1
            if sheet is not None and vlm_swap_calls < 5:
                vlm_edges = _vlm_verify_swap_window(
                    sheet, rgb_vid, src_idx, abs_win, slots, slot_uv,
                    active, occ_cands, max(1, len(best_edges) // 2), focus_slot=cur_slot, log=log,
                )
                vlm_swap_calls += 1
                if vlm_edges is not None:
                    best_dst = _dest_of(vlm_edges, cur_slot)
                    how = "model"

        total_swaps_after_drop += max(1, len(best_edges) // 2)
        if best_dst != cur_slot:
            trace_hops.append({"t0": t_first, "t1": t_last, "from": cur_slot, "to": best_dst,
                               "cost": round(best_tot, 4), "margin": round(margin, 4), "how": how})
            cur_slot = best_dst

    return {
        "slot_invariant": True,
        "max_slot_diff_mm": round(max_slot_diff * 1000.0, 2),
        "n_frames": N_s,
        "dt_med": round(dt_med, 2),
        "n_windows": len(raw_windows),
        "n_swaps": total_swaps_after_drop,
        "post_drop_windows_touching": touching_windows,
        "ambiguous_windows": ambiguous_touching,
        "vlm_swap_calls": vlm_swap_calls,
        "unmatched_grasps": unmatched_grasps,
        "cube_match_err_mm": round(cube_match_err * 1000.0, 1),
        "target_ci_demo": target_ci_demo,
        "target_visits": [{"ord": i + 1, "t": tv, "slot_then": si} for i, (_, tv, si, _) in enumerate(visits)],
        "trace_hops": trace_hops,
        "chosen_slot_ex": cur_slot,
        "wall_s": round(time.time() - t_start_wall, 2),
    }


# -----------------------------------------------------------------------------------------------
# Runtime Premises (checked every control step, zero model calls while OK)
# -----------------------------------------------------------------------------------------------
class TargetCubePresent(pr.Premise):
    name = "target_cube_present"
    cost = 0

    def __init__(self, field_obj: "VPOField"):
        self.f = field_obj
        self._missing_run = 0

    def check(self, obs, step: int) -> pr.Check:
        if self.f.stage_name() != "pick" or step % 5 != 0:
            return pr.Check(pr.OK)
        if float(np.linalg.norm(obs.p[:2] - self.f.cube_xy)) < 0.09 and obs.p[2] < 0.16:
            self._missing_run = 0
            return pr.Check(pr.UNKNOWN, "gripper near cube")
        pts, valid = self.f.fds.xyz(obs.depth)
        u, v = self.f.fds.project(np.array([self.f.cube_xy[0], self.f.cube_xy[1], 0.035]))
        if u < 3 or v < 3 or u >= self.f.fds.W - 3 or v >= self.f.fds.H - 3:
            return pr.Check(pr.UNKNOWN, "cube out of view")
        pv = valid[v - 4:v + 5, u - 4:u + 5]
        if not pv.any():
            return pr.Check(pr.UNKNOWN, "invalid depth")
        z_max = float(np.percentile(pts[v - 4:v + 5, u - 4:u + 5, 2][pv], 85))
        if z_max >= 0.022:
            self._missing_run = 0
            return pr.Check(pr.OK)
        self._missing_run += 1
        if self._missing_run >= 2:
            return pr.Check(pr.BROKEN, f"cube missing at expected xy (z85={z_max*100:.1f}cm)")
        return pr.Check(pr.OK)

    def resolve(self, window: pr.Window) -> Optional[pr.Resolution]:
        if not window.frames:
            return None
        _, obs = window.frames[-1]
        fr = pg.frame_from_obs(obs, "front")
        _, _, cubes, _ = detect_scene_robust(fr, white_balance=True)
        if not cubes:
            return None
        cand_c = [c for c in cubes if all(float(np.linalg.norm(np.asarray(c.xy) - oc)) > 0.035 for oc in self.f.other_cubes)]
        if not cand_c:
            return None
        best_c = max(cand_c, key=lambda c: color_match_score(c, self.f.cube_color) - 1.5 * float(np.linalg.norm(np.asarray(c.xy) - self.f.cube_xy)))
        return pr.Resolution(True, np.asarray(best_c.xy, dtype=float).tolist(), "evidence:reperceive_cube")


class TargetSlotStationary(pr.Premise):
    name = "target_slot_stationary"
    cost = 1

    def __init__(self, field_obj: "VPOField"):
        self.f = field_obj
        self._empty_run = 0

    def check(self, obs, step: int) -> pr.Check:
        if self.f.stage_name() in ("lower_place", "release_dwell", "retreat_up"):
            return pr.Check(pr.OK)
        if step % 2 != 0:
            return pr.Check(pr.OK)
        if float(np.linalg.norm(obs.p[:2] - self.f.target_xy)) < 0.09 and obs.p[2] < 0.22:
            self._empty_run = 0
            return pr.Check(pr.UNKNOWN, "gripper over target")
        pts, valid = self.f.fds.xyz(obs.depth)
        u, v = self.f.fds.project(np.array([self.f.target_xy[0], self.f.target_xy[1], 0.008]))
        if u < 3 or v < 3 or u >= self.f.fds.W - 3 or v >= self.f.fds.H - 3:
            return pr.Check(pr.UNKNOWN, "slot out of view")
        pv = valid[v - 3:v + 4, u - 3:u + 4]
        if not pv.any():
            return pr.Check(pr.UNKNOWN, "invalid depth")
        med_z = float(np.median(pts[v - 3:v + 4, u - 3:u + 4, 2][pv]))
        if med_z > self.f.z_hi_tgt:
            self._empty_run = 0
            return pr.Check(pr.UNKNOWN, f"occluded(z={med_z*100:.1f}cm)")
        if med_z < self.f.z_thresh:
            self._empty_run += 1
            if self._empty_run >= 2:
                return pr.Check(pr.BROKEN, f"target slot emptied live (z={med_z*1000:.1f}mm)")
            return pr.Check(pr.OK)
        self._empty_run = 0
        return pr.Check(pr.OK)

    def resolve(self, window: pr.Window) -> Optional[pr.Resolution]:
        if len(window.frames) < 2:
            return None
        # Primary: slot-vacancy matching (immune to late window opening after target already departed!)
        slots = self.f.all_slots
        if len(slots) >= 2:
            cur_idx = int(np.argmin([float(np.linalg.norm(s - self.f.target_xy)) for s in slots]))
            slot_uvs = [self.f.fds.project(np.array([s[0], s[1], 0.008])) for s in slots]
            empty_counts = np.zeros(len(slots), dtype=int)
            win_blobs = []
            ts_win = []
            for st, obs in window.frames:
                pts, valid = self.f.fds.xyz(obs.depth)
                pz = pts[..., 2]
                for i, (u, v) in enumerate(slot_uvs):
                    if 3 <= u < self.f.fds.W - 3 and 3 <= v < self.f.fds.H - 3:
                        pv = valid[v - 3:v + 4, u - 3:u + 4]
                        if pv.any() and float(np.median(pz[v - 3:v + 4, u - 3:u + 4][pv])) < self.f.z_thresh:
                            empty_counts[i] += 1
                win_blobs.append(self.f.fds.flat_blobs(pts, valid, z_lo=self.f.z_thresh, z_hi=self.f.z_hi_tgt))
                ts_win.append(int(st))
            other_emptied = [i for i in range(len(slots)) if i != cur_idx and empty_counts[i] >= 2]
            if len(other_emptied) == 1:
                dst = other_emptied[0]
                return pr.Resolution(True, slots[dst].tolist(), "evidence:live_slot_vacancy_swap")
            if len(other_emptied) > 1:
                active = sorted(set(other_emptied) | {cur_idx})
                if len(active) % 2 == 0:
                    scored = []
                    for m in _all_perfect_matchings(active):
                        edges = _matching_to_edges(m)
                        live_static = list(self.f.fixtures) + list(self.f.other_cubes) + [self.f.cube_xy]
                        tot, _, _ = score_permutation_opt(edges, win_blobs, slots, ts_win, ts_win[0], ts_win[-1],
                                                          static_xy=live_static)
                        scored.append((tot, edges))
                    if scored:
                        scored.sort()
                        for a, b in scored[0][1]:
                            if a == cur_idx:
                                return pr.Resolution(True, slots[b].tolist(), "evidence:live_multi_slot_swap")
        # Fallback: continuous blob tracking (if target drifted to an off-slot location)
        cur_xy = self.f.target_xy.copy()
        vel = np.zeros(2)
        last_t = window.frames[0][0]
        for st, obs in window.frames:
            pts, valid = self.f.fds.xyz(obs.depth)
            blobs = self.f.fds.flat_blobs(pts, valid, z_lo=self.f.z_thresh, z_hi=self.f.z_hi_tgt)
            if not blobs:
                continue
            dt = max(1, st - last_t)
            pred = cur_xy + vel * min(dt, 6) * 0.6
            best_b = min(blobs, key=lambda b: min(float(np.linalg.norm(b[0] - pred)), float(np.linalg.norm(b[0] - cur_xy))))
            d = min(float(np.linalg.norm(best_b[0] - pred)), float(np.linalg.norm(best_b[0] - cur_xy)))
            if d < 0.08:
                vel = 0.5 * vel + 0.5 * (best_b[0] - cur_xy) / dt
                cur_xy = best_b[0].copy()
                last_t = st
        if slots:
            dists = [float(np.linalg.norm(s - cur_xy)) for s in slots]
            j = int(np.argmin(dists))
            if dists[j] < 0.045:
                cur_xy = slots[j].copy()
        if float(np.linalg.norm(cur_xy - self.f.target_xy)) > 0.025:
            return pr.Resolution(True, cur_xy.tolist(), "evidence:live_track_target")
        return pr.Resolution(True, self.f.target_xy.tolist(), "evidence:target_returned")

    def best_guess(self, window: pr.Window) -> Optional[pr.Resolution]:
        return pr.Resolution(True, self.f.target_xy.tolist(), "best_guess:keep_last_target", True)


# -----------------------------------------------------------------------------------------------
# 6-Stage Field Controller
# -----------------------------------------------------------------------------------------------
class VPOField:
    STAGES = ("pick", "lift_cube", "transport_place", "lower_place", "release_dwell", "retreat_up")

    def __init__(self, ctx, fds: FastDepthScene, cube_xy: np.ndarray, cube_color: str,
                 target_xy: np.ndarray, all_slots: list[np.ndarray], other_cubes: list[np.ndarray],
                 fixtures: list[np.ndarray], z_thresh: float, z_hi_tgt: float,
                 sheet: Optional[AnswerSheet], compile_report: dict):
        self.ctx = ctx
        self.fds = fds
        self.cube_xy = np.asarray(cube_xy, dtype=float).copy()
        self.cube_color = cube_color or "red"
        self.target_xy = np.asarray(target_xy, dtype=float).copy()
        self.all_slots = [np.asarray(s, dtype=float).copy() for s in all_slots]
        self.other_cubes = [np.asarray(c, dtype=float).copy() for c in other_cubes]
        self.fixtures = [np.asarray(f, dtype=float).copy() for f in fixtures]
        self.z_thresh = z_thresh
        self.z_hi_tgt = z_hi_tgt
        self.sheet = sheet
        self.compile_report = compile_report

        self.k = 0
        self._changed = False
        self._stage_step = 0
        self._grasp_run = 0
        self._slip_run = 0
        self._open_run = 0
        self._hover_steps = 0
        self._nudge_count = 0
        self._lower_stall = 0
        self._last_z = None
        self._last_finger = None
        self._last_finger = None
        self._reperceive_needed = False
        self._pending_reperceive = False

        self.fc = FailureCounter(reperceive_after=2, give_up_after=5, log=ctx.log)
        self.monitor = pr.PremiseMonitor(
            [TargetCubePresent(self), TargetSlotStationary(self)],
            step_limit=ctx.step_limit,
            reserve=95,
            quiet=6,
            quiet_max=50,
            max_rebuilds=2,
            on_resolved=self._on_premise_resolved,
            log=ctx.log,
            trace=ctx.trace,
        )
        self._stages = self._make_stages()

    def stage_name(self) -> str:
        return self.STAGES[min(self.k, len(self.STAGES) - 1)]

    def _fresh_bumps(self, include_non_target_slots: bool = False, ref_xy: Optional[np.ndarray] = None) -> list[Bump]:
        ref = self.target_xy if (ref_xy is None and include_non_target_slots) else (self.cube_xy if ref_xy is None else ref_xy)
        bumps = []
        for i, xy in enumerate(self.other_cubes):
            d = float(np.linalg.norm(xy - ref))
            r_xy = float(np.clip(0.46 * d, 0.018, 0.045))
            bumps.append(Bump(f"cube_{i}", np.array([xy[0], xy[1], 0.02]), np.array([r_xy, r_xy, 0.055])))
        for i, xy in enumerate(self.fixtures):
            d = float(np.linalg.norm(xy - ref))
            r_xy = float(np.clip(0.52 * d, 0.024, 0.058))
            bumps.append(Bump(f"fixture_{i}", np.array([xy[0], xy[1], 0.02]), np.array([r_xy, r_xy, 0.052])))
        if include_non_target_slots:
            for i, xy in enumerate(self.all_slots):
                d = float(np.linalg.norm(xy - self.target_xy))
                if d > 0.04:
                    r_xy = float(np.clip(0.48 * d, 0.025, 0.052))
                    bumps.append(Bump(f"wrong_slot_{i}", np.array([xy[0], xy[1], 0.01]), np.array([r_xy, r_xy, 0.050])))
        return bumps

    def _pick_ws_radius(self) -> float:
        if not self.other_cubes:
            return 0.048
        d_min = min(float(np.linalg.norm(self.cube_xy - oc)) for oc in self.other_cubes)
        return float(np.clip(0.46 * d_min, 0.028, 0.046))

    def _make_stages(self) -> list[Stage]:
        cx, cy = float(self.cube_xy[0]), float(self.cube_xy[1])
        tx, ty = float(self.target_xy[0]), float(self.target_xy[1])
        # Policy-native pi0.5 VideoPlaceOrder prompt (rotates to generic grasp affordance only after >=2 severe stalls)
        if self._nudge_count == 2:
            pick_prompt = "pick up the cube"
        elif self._nudge_count >= 3:
            pick_prompt = "watch the video carefully, then place the red cube on the first target it was previously placed on"
        elif self.cube_color in ("red", "green", "blue"):
            pick_prompt = f"watch the video carefully, then place the {self.cube_color} cube on the first target it was previously placed on"
        else:
            pick_prompt = f"pick up the {self.cube_color} cube and place it on the target, then press the button to stop"
        place_prompt = pick_prompt
        empty_ws = Workspace(np.array([tx, ty, 0.0]), radius=0.0, z_max=-1.0)
        return [
            Stage(
                name="pick",
                goal=np.array([cx, cy, 0.080]),
                sigma=np.array([0.015, 0.015, 0.025]),
                workspace=Workspace(np.array([cx, cy, 0.0]), radius=self._pick_ws_radius(), z_max=0.145, guard=0.35),
                bumps=self._fresh_bumps(include_non_target_slots=False),
                prompt=pick_prompt,
                gripper=1.0,
                transit_z=0.17,
                floor_z=0.016,
            ),
            Stage(
                name="lift_cube",
                goal=np.array([cx, cy, 0.165]),
                sigma=np.array([0.012, 0.012, 0.012]),
                workspace=empty_ws,
                bumps=self._fresh_bumps(include_non_target_slots=False),
                prompt=place_prompt,
                gripper=-1.0,
                transit_z=0.175,
                floor_z=0.018,
            ),
            Stage(
                name="transport_place",
                goal=np.array([tx, ty, 0.160]),
                sigma=np.array([0.010, 0.010, 0.015]),
                workspace=empty_ws,
                bumps=self._fresh_bumps(include_non_target_slots=True),
                prompt=place_prompt,
                gripper=-1.0,
                transit_z=0.175,
                floor_z=0.040,
            ),
            Stage(
                name="lower_place",
                goal=np.array([tx, ty, 0.021]),
                sigma=np.array([0.006, 0.006, 0.010]),
                workspace=empty_ws,
                bumps=self._fresh_bumps(include_non_target_slots=True),
                prompt=place_prompt,
                gripper=-1.0,
                transit_z=0.165,
                floor_z=0.017,
            ),
            Stage(
                name="release_dwell",
                goal=np.array([tx, ty, 0.023]),
                sigma=np.array([0.008, 0.008, 0.008]),
                workspace=empty_ws,
                bumps=[],
                prompt=place_prompt,
                gripper=1.0,
                transit_z=0.165,
                floor_z=0.018,
            ),
            Stage(
                name="retreat_up",
                goal=np.array([tx, ty, 0.180]),
                sigma=np.array([0.012, 0.012, 0.012]),
                workspace=empty_ws,
                bumps=[],
                prompt=place_prompt,
                gripper=1.0,
                transit_z=0.185,
                floor_z=0.018,
            ),
        ]

    def _on_premise_resolved(self, name: str, res: pr.Resolution):
        if name == "target_cube_present" and res.decided and res.value is not None:
            new_xy = np.asarray(res.value, dtype=float)[:2]
            if float(np.linalg.norm(new_xy - self.cube_xy)) > 0.015:
                self.ctx.log(f"  vpo premise updated cube_xy {self.cube_xy.round(3).tolist()} -> {new_xy.round(3).tolist()}")
                self.cube_xy = new_xy
                self._stages = self._make_stages()
                self._changed = True
        elif name == "target_slot_stationary" and res.decided and res.value is not None:
            new_xy = np.asarray(res.value, dtype=float)[:2]
            if float(np.linalg.norm(new_xy - self.target_xy)) > 0.015:
                self.ctx.log(f"  vpo premise updated target_xy {self.target_xy.round(3).tolist()} -> {new_xy.round(3).tolist()}")
                self.target_xy = new_xy
                self._stages = self._make_stages()
                self._changed = True

    def _advance(self, new_k: int):
        self.k = new_k
        self._changed = True
        self._stage_step = 0
        self._grasp_run = 0
        self._slip_run = 0
        self._open_run = 0
        self._hover_steps = 0
        self._lower_stall = 0
        self._last_z = None

    def _reperceive_cube(self, o):
        # Defer re-perception until gripper has lifted out of front-camera occlusion!
        if float(o.p[2]) < 0.095 and float(np.linalg.norm(o.p[:2] - self.cube_xy)) < 0.09:
            self._pending_reperceive = True
            return
        self._pending_reperceive = False
        fr = pg.frame_from_obs(o, "front")
        _, _, cubes, _ = detect_scene_robust(fr, white_balance=True)
        if not cubes:
            return
        # Reject candidates sitting at known non-target cube locations!
        valid_c = [
            (i, c) for i, c in enumerate(cubes)
            if all(float(np.linalg.norm(np.asarray(c.xy) - oc)) > 0.035 for oc in self.other_cubes)
        ]
        if not valid_c:
            return
        if self._reperceive_needed and self.sheet is not None and len(cubes) > 1:
            idx_v, _, _ = match_cube_to_color(cubes, [], self.cube_color, True, self.sheet, o.rgb, self.ctx.log)
            if 0 <= idx_v < len(cubes):
                cand_xy = np.asarray(cubes[idx_v].xy, dtype=float)
                if all(float(np.linalg.norm(cand_xy - oc)) > 0.035 for oc in self.other_cubes):
                    self.cube_xy = cand_xy
                    self._stages = self._make_stages()
            self._reperceive_needed = False
            return
        best_i, best_c = max(
            valid_c,
            key=lambda ic: color_match_score(ic[1], self.cube_color) - 1.5 * float(np.linalg.norm(np.asarray(ic[1].xy) - self.cube_xy)),
        )
        if color_match_score(best_c, self.cube_color) < 0.45 and float(np.linalg.norm(np.asarray(best_c.xy) - self.cube_xy)) > 0.06:
            return
        self.cube_xy = np.asarray(best_c.xy, dtype=float)
        self._stages = self._make_stages()

    def stage(self) -> Stage:
        return self._stages[min(self.k, len(self._stages) - 1)]

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def gripper(self, o, g: float) -> float:
        st = self.stage_name()
        if st == "pick":
            if not self.stage().workspace.contains(o.p, margin=0.01):
                return 1.0
            return g
        if st in ("lift_cube", "transport_place", "lower_place"):
            return -1.0
        return 1.0

    def forced_plan(self, o) -> Optional[dict]:
        st = self.stage_name()
        if self.monitor.hold and st in ("transport_place", "lower_place"):
            hold_pt = np.array([o.p[0], o.p[1], max(0.165, float(o.p[2]))])
            pts = np.tile(hold_pt, (EXEC_HORIZON, 1))
            return {"name": "hold_for_premise", "points": pts, "grippers": [-1.0] * EXEC_HORIZON}

        if st == "pick":
            # Only pre-position open gripper after a genuine stall inside W_0 (never mid-descent from home!)
            if self._hover_steps >= 45 and self._nudge_count < 4:
                self._hover_steps = 0
                self._nudge_count += 1
                if self._nudge_count >= 2:
                    self._stages = self._make_stages()
                offsets = [(0.0, 0.0), (0.008, 0.0), (-0.008, 0.0), (0.0, 0.008)]
                ox, oy = offsets[min(self._nudge_count - 1, len(offsets) - 1)]
                pre_stage = Stage(
                    name="pre_grasp_open",
                    goal=np.array([self.cube_xy[0] + ox, self.cube_xy[1] + oy, 0.105]),
                    sigma=np.array([0.008, 0.008, 0.012]),
                    workspace=Workspace(self.cube_xy, 0.0, -1.0),
                    bumps=self._fresh_bumps(include_non_target_slots=False),
                    gripper=1.0,
                    transit_z=0.17,
                    floor_z=0.040,
                )
                pts, _ = correction_path(pre_stage, o.p, EXEC_HORIZON, max_step=0.012)
                return {"name": "pre_grasp_open_position", "points": pts, "grippers": [1.0] * len(pts)}
            return None

        stage = self.stage()
        if st == "release_dwell":
            pts = np.tile(stage.goal, (EXEC_HORIZON, 1))
            return {"name": "release_dwell", "points": pts, "grippers": [1.0] * EXEC_HORIZON}
        max_step = 0.010 if st == "lower_place" else 0.013
        pts, _ = correction_path(stage, o.p, EXEC_HORIZON, max_step=max_step)
        return {"name": f"field_{st}", "points": pts, "grippers": [stage.gripper] * len(pts)}

    def update(self, o) -> list[str]:
        ev = []
        self._stage_step += 1
        self.monitor.update(o, o.step)
        st = self.stage_name()
        d_cube_xy = float(np.linalg.norm(o.p[:2] - self.cube_xy))
        d_tgt_xy = float(np.linalg.norm(o.p[:2] - self.target_xy))
        holding = (0.008 <= o.finger <= 0.029)
        empty_closed = (o.finger < 0.007)

        if st == "pick":
            if self._pending_reperceive and float(o.p[2]) >= 0.092:
                self._reperceive_cube(o)
            finger_stable = (self._last_finger is not None and abs(o.finger - self._last_finger) < 0.0025)
            solid_grasp = (0.011 <= o.finger <= 0.027) and finger_stable
            self._last_finger = float(o.finger)
            if solid_grasp and d_cube_xy < 0.055 and o.p[2] < 0.048:
                self._grasp_run += 1
            else:
                self._grasp_run = 0
            # Genuine stall inside W_0 only (not during initial descent from z=0.52!)
            in_w = (d_cube_xy < 0.065 and o.p[2] < 0.145)
            descending = (self._last_z is not None and (self._last_z - o.p[2]) > 0.004)
            if in_w and o.finger > 0.032 and not descending:
                self._hover_steps += 1
            elif not in_w:
                self._hover_steps = 0
            self._last_z = float(o.p[2])

            if empty_closed and d_cube_xy < 0.065 and o.p[2] < 0.075:
                self._slip_run += 1
                if self._slip_run >= 6:
                    act = self.fc.fail("target_cube", approach=f"pick_{self._nudge_count}", why="closed_empty")
                    ev.append(f"pick closed empty ({act})")
                    self._slip_run = 0
                    if act == "reperceive":
                        self._reperceive_needed = True
                    self._reperceive_cube(o)
                    self._hover_steps = 45
            else:
                self._slip_run = 0

            if self._grasp_run >= 3:
                self.cube_xy = o.p[:2].copy()
                self._stages = self._make_stages()
                self._advance(1)
                ev.append(f"grasp confirmed (f={o.finger:.4f}, z={o.p[2]:.3f}) -> lift_cube")

        elif st == "lift_cube":
            self._slip_run = self._slip_run + 1 if not holding else 0
            if self._slip_run >= 4:
                act = self.fc.fail("target_cube", approach="lift", why=f"lost_grasp(f={o.finger:.4f})")
                if act == "reperceive":
                    self._reperceive_needed = True
                self._reperceive_cube(o)
                self._advance(0)
                ev.append(f"grasp lost during lift ({act}) -> pick")
            elif o.p[2] >= 0.135 or self._stage_step >= 35:
                self._advance(2)
                ev.append(f"lifted (z={o.p[2]:.3f}) -> transport_place")

        elif st == "transport_place":
            self._slip_run = self._slip_run + 1 if not holding else 0
            if self._slip_run >= 4:
                act = self.fc.fail("target_cube", approach="transport", why=f"dropped_in_transit(f={o.finger:.4f})")
                if act == "reperceive":
                    self._reperceive_needed = True
                self._reperceive_cube(o)
                self._advance(0)
                ev.append(f"grasp lost in transit ({act}) -> pick")
            elif d_tgt_xy < 0.015 and not self.monitor.hold:
                self._advance(3)
                ev.append(f"over target (err={d_tgt_xy*1000:.1f}mm) -> lower_place")

        elif st == "lower_place":
            self._slip_run = self._slip_run + 1 if (not holding and o.p[2] > 0.055) else 0
            if self._last_z is not None and abs(o.p[2] - self._last_z) < 0.001 and o.p[2] <= 0.036:
                self._lower_stall += 1
            else:
                self._lower_stall = 0
            self._last_z = float(o.p[2])
            if self._slip_run >= 4:
                act = self.fc.fail("target_cube", approach="lower", why=f"slipped_before_drop(f={o.finger:.4f})")
                self._reperceive_cube(o)
                self._advance(0)
                ev.append(f"slipped before drop ({act}) -> pick")
            elif (o.p[2] <= 0.026 and d_tgt_xy < 0.020) or self._lower_stall >= 5 or self._stage_step >= 45:
                self._advance(4)
                ev.append(f"at placement height (z={o.p[2]:.3f}, err={d_tgt_xy*1000:.1f}mm) -> release_dwell")

        elif st == "release_dwell":
            self._open_run = self._open_run + 1 if o.finger >= 0.0385 else 0
            if self._open_run >= 5 or self._stage_step >= 18:
                self._advance(5)
                ev.append(f"released (f={o.finger:.4f}, steps={self._stage_step}) -> retreat_up")

        elif st == "retreat_up":
            if o.p[2] >= 0.160 and self._stage_step >= 15:
                ev.append(f"retreat_up complete (z={o.p[2]:.3f})")

        return ev

    def ledger(self) -> dict:
        return {
            "stage": self.stage_name(),
            "cube_xy": self.cube_xy.round(4).tolist(),
            "target_xy": self.target_xy.round(4).tolist(),
            "cube_color": self.cube_color,
            "compile": self.compile_report,
            "premises": self.monitor.ledger(),
            "retries": self.fc.summary(),
            "vlm_stats": self.sheet.stats() if self.sheet is not None else None,
        }


# -----------------------------------------------------------------------------------------------
# Entry point: build_plus(ctx)
# -----------------------------------------------------------------------------------------------
def build_plus(ctx) -> VPOField:
    """Compile VideoPlaceOrder from conditioning video + reset observation (0 simulator GT)."""
    t0 = time.time()
    opts = dict(ctx.opts or {})
    variant = os.environ.get("COMPASS_VARIANT", "plus").lower()
    use_vlm = bool(opts.get("use_vlm", True)) and (variant != "no_vlm")
    effort = str(opts.get("vlm_effort", os.environ.get("VPO_VLM_EFFORT", "high")))
    sheet = None
    if use_vlm:
        sheet = AnswerSheet(
            effort=effort,
            max_calls=int(opts.get("vlm_max_calls", 6)),
            max_seconds=int(opts.get("vlm_max_seconds", 420)),
            timeout=int(opts.get("vlm_timeout", 110)),
            retries=1,
            cache_dir=ctx.out / "looks",
            log=ctx.log,
        )

    npz = np.load(ctx.dump / "demo.npz")
    rgb_all, depth_all = npz["rgb"], npz["depth"]
    eef_all, grip_all = npz["eef"], npz["gripper"]
    joints_all, src_all = npz["joints"], npz["src_index"]

    if len(rgb_all) < 2:
        raise RuntimeError("VideoPlaceOrder requires conditioning video frames")
    rgb_vid, rgb_ex = rgb_all[:-1], rgb_all[-1]
    depth_vid, depth_ex = depth_all[:-1], depth_all[-1]
    eef_vid, eef_ex = eef_all[:-1], eef_all[-1]
    grip_vid, grip_ex = grip_all[:-1], grip_all[-1]
    joints_vid, joints_ex = joints_all[:-1], joints_all[-1]
    src_vid = src_all[:-1]

    ext = np.asarray(ctx.reset["extrinsic"], dtype=np.float64)
    K = ctx.reset.get("intrinsics")
    K = np.asarray(K, dtype=np.float64) if K is not None else _default_K(rgb_ex.shape[0], rgb_ex.shape[1])
    z_table = _estimate_table_z(K, ext, depth_ex)
    fds = FastDepthScene(K, ext, z_table=z_table, H=rgb_ex.shape[0], W=rgb_ex.shape[1])

    req_col, req_ord = parse_instruction(ctx.instruction)
    if (req_col is None or req_ord is None) and sheet is not None:
        ctx.log(f"  vpo instruction regex incomplete ({req_col}, {req_ord}); using VLM fallback")
        cands = [{"id": i, "bbox": [0, 0, 10, 10], "ordinal": i} for i in range(1, 13)]
        ans = sheet.ask(f"Instruction: {ctx.instruction!r}. Which 1-based ordinal placement number (1..12) is requested?",
                        candidates=cands, current=rgb_ex, keys=[], blends=False, crops=0, n_answers=1)
        if ans.ok and ans.ids and req_ord is None:
            req_ord = ans.ids[0]
    if req_ord is None:
        req_ord = 1
    ctx.log(f"  vpo parsed instruction: color={req_col!r}, ord={req_ord} (z_table={z_table*1000:.1f}mm)")

    fr0 = pg.Frame(rgb=rgb_vid[0], depth=depth_vid[0], extrinsic=ext, K=K,
                   q=joints_vid[0], eef=eef_vid[0], finger=float(grip_vid[0, 0]), cam="front", step=0)
    fr_ex = pg.Frame(rgb=rgb_ex, depth=depth_ex, extrinsic=ext, K=K,
                     q=joints_ex, eef=eef_ex, finger=float(grip_ex[0]), cam="front", step=0)
    _, tgts0, cubes0, _ = detect_scene_robust(fr0, white_balance=True)
    _, tgts_ex, cubes_ex, fix_ex = detect_scene_robust(fr_ex, white_balance=True)

    cubes_wrist = []
    if ctx.reset.get("wrist") is not None and ctx.reset.get("wrist_depth") is not None and ctx.reset.get("wrist_extrinsic") is not None:
        wK = ctx.reset.get("wrist_intrinsics")
        wK = np.asarray(wK, dtype=np.float64) if wK is not None else _default_K(ctx.reset["wrist"].shape[0], ctx.reset["wrist"].shape[1])
        fr_w = pg.Frame(rgb=ctx.reset["wrist"], depth=ctx.reset["wrist_depth"], extrinsic=ctx.reset["wrist_extrinsic"],
                        K=wK, q=joints_ex, eef=eef_ex, finger=float(grip_ex[0]), cam="wrist", step=0)
        _, _, cubes_wrist, _ = detect_scene_robust(fr_w, white_balance=True)

    pts_ex, valid_ex = fds.xyz(depth_ex)
    lighting_anom, light_why = detect_lighting_anomaly(rgb_ex, pts_ex, valid_ex)
    if not lighting_anom and len(rgb_vid) >= 4:
        mid_k = len(rgb_vid) // 2
        pts_m, val_m = fds.xyz(depth_vid[mid_k])
        mid_anom, mid_why = detect_lighting_anomaly(rgb_vid[mid_k], pts_m, val_m)
        if mid_anom:
            lighting_anom, light_why = True, f"dynamic_lighting({mid_why})"
        else:
            delta_rgb = float(np.max(np.abs(rgb_vid[mid_k].astype(np.float64).mean(axis=(0, 1))
                                            - rgb_ex.astype(np.float64).mean(axis=(0, 1)))))
            if delta_rgb > 28.0:
                lighting_anom, light_why = True, f"dynamic_lighting(delta_rgb={delta_rgb:.0f})"
    if lighting_anom:
        ctx.log(f"  vpo lighting anomaly detected: {light_why}")

    if not cubes_ex or not tgts_ex:
        raise RuntimeError(f"vpo scene inventory incomplete: {len(cubes_ex)} cubes, {len(tgts_ex)} targets")

    target_cube_idx_ex, _, cube_info = match_cube_to_color(
        cubes_ex, cubes_wrist, req_col or "red", lighting_anom, sheet, rgb_ex, ctx.log
    )
    if target_cube_idx_ex < 0:
        target_cube_idx_ex = 0
    cube_xy = np.asarray(cubes_ex[target_cube_idx_ex].xy, dtype=float)
    other_cubes = [np.asarray(c.xy, dtype=float) for i, c in enumerate(cubes_ex) if i != target_cube_idx_ex]
    fixtures = [np.asarray(f.xy, dtype=float) for f in fix_ex]
    slots0 = [np.asarray(t.xy, dtype=float) for t in tgts0]
    slots_ex = [np.asarray(t.xy, dtype=float) for t in tgts_ex]
    target_top_med = float(np.median([t.top for t in tgts_ex]))

    vid_report = solve_conditioning_video(
        rgb_vid=rgb_vid, depth_vid=depth_vid, eef_vid=eef_vid, grip_vid=grip_vid,
        src_idx=src_vid, fds=fds, slots0=slots0, slots_ex=slots_ex,
        cubes0=cubes0, cubes_ex=cubes_ex, target_cube_idx_ex=target_cube_idx_ex,
        req_ord=req_ord, target_top_med=target_top_med, sheet=sheet, log=ctx.log,
        fixtures_xy=fixtures,
    )

    chosen_slot_ex = vid_report["chosen_slot_ex"]
    if chosen_slot_ex < 0 or chosen_slot_ex >= len(slots_ex):
        ctx.log(f"  vpo WARNING: solver returned invalid slot {chosen_slot_ex}; falling back to slot 0")
        chosen_slot_ex = 0
    target_xy = slots_ex[chosen_slot_ex]

    z_thresh = max(0.0025, min(0.0050, 0.52 * target_top_med))
    z_hi_tgt = max(0.0145, target_top_med + 0.007)

    compile_report = {
        "req_color": req_col,
        "req_ord": req_ord,
        "n_cubes": len(cubes_ex),
        "n_targets": len(slots_ex),
        "lighting_anom": lighting_anom,
        "lighting_why": light_why,
        "cube_info": cube_info,
        "video": vid_report,
        "chosen_cube_xy": cube_xy.round(4).tolist(),
        "chosen_target_xy": target_xy.round(4).tolist(),
        "compile_wall_s": round(time.time() - t0, 2),
    }
    try:
        (ctx.out / "compile_report.json").write_text(json.dumps(compile_report, indent=2, default=str))
    except Exception:
        pass

    ctx.log(f"  vpo compiled in {compile_report['compile_wall_s']:.2f}s: cube={req_col}@{cube_xy.round(3).tolist()} "
            f"-> target S{chosen_slot_ex}@{target_xy.round(3).tolist()} "
            f"(touching={vid_report['post_drop_windows_touching']}, ambig={vid_report['ambiguous_windows']}, "
            f"visits={len(vid_report['target_visits'])}, vlm_calls={sheet.calls if sheet else 0})")

    return VPOField(
        ctx=ctx, fds=fds, cube_xy=cube_xy, cube_color=req_col or "red",
        target_xy=target_xy, all_slots=slots_ex, other_cubes=other_cubes,
        fixtures=fixtures, z_thresh=z_thresh, z_hi_tgt=z_hi_tgt,
        sheet=sheet, compile_report=compile_report,
    )
