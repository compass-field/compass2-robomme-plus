"""Geometry-first conditioning-video event, cube, and target-swap analyzer for VideoPlaceButton.

Uses only RGB-D observations, camera calibration, robot state (q, eef, finger) and the language instruction.
Never reads simulator ground truth or oracle metadata.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from tasks import evidence_check as ec
from tasks import plus_geo as pg

# Canonical color prototypes in linear-ish RGB [0..255] and HSV hue centers (0..360) for relative cube matching.
COLOR_ALIASES = {
    "red": ("red", "crimson", "maroon", "scarlet"),
    "green": ("green", "lime", "emerald"),
    "blue": ("blue", "navy", "azure", "cobalt"),
    "yellow": ("yellow", "gold", "amber"),
    "orange": ("orange",),
    "purple": ("purple", "violet", "magenta", "lavender"),
    "cyan": ("cyan", "teal", "turquoise", "aqua"),
    "pink": ("pink", "rose"),
    "white": ("white",),
    "grey": ("grey", "gray", "silver"),
    "black": ("black",),
}
CANON_RGB = {
    "red": np.array([220.0, 30.0, 30.0]),
    "green": np.array([30.0, 220.0, 30.0]),
    "blue": np.array([30.0, 30.0, 220.0]),
    "yellow": np.array([220.0, 220.0, 30.0]),
    "orange": np.array([230.0, 125.0, 20.0]),
    "purple": np.array([165.0, 45.0, 210.0]),
    "cyan": np.array([30.0, 210.0, 210.0]),
    "pink": np.array([230.0, 110.0, 165.0]),
    "white": np.array([235.0, 235.0, 235.0]),
    "grey": np.array([140.0, 140.0, 140.0]),
    "black": np.array([25.0, 25.0, 25.0]),
}


@dataclass
class ParsedGoal:
    raw: str
    cube_color: Optional[str] = None
    relation: str = "after"           # "before" | "after"
    ordinal: int = 0                  # 0 = closest to button (last before / first after), 1 = second closest, ...
    from_end: bool = False            # True when "before" (count backwards from button) or "last after"
    button_index: int = 0             # 0 = first button press, -1 = last button press
    parsed_ok: bool = False
    reasons: list = field(default_factory=list)


def parse_vpb_instruction(goal: str) -> ParsedGoal:
    """Parse a VideoPlaceButton instruction into (cube_color, relation, ordinal, button_index)."""
    text = (goal or "").strip().lower()
    out = ParsedGoal(raw=goal or "")

    # Find requested cube color (prefer color right before cube/block/object if present).
    for canon, aliases in COLOR_ALIASES.items():
        for a in aliases:
            if re.search(rf"\b{a}\s+(cube|block|object|box|item|prism|cylinder)\b", text):
                out.cube_color = canon
                break
        if out.cube_color:
            break
    if out.cube_color is None:
        for canon, aliases in COLOR_ALIASES.items():
            for a in aliases:
                if re.search(rf"\b{a}\b", text):
                    out.cube_color = canon
                    break
            if out.cube_color:
                break

    has_before = bool(re.search(r"\bbefore\b", text))
    has_after = bool(re.search(r"\bafter\b", text))
    if has_before and not has_after:
        out.relation = "before"
        out.from_end = True
    elif has_after and not has_before:
        out.relation = "after"
        out.from_end = False
    else:
        out.reasons.append(f"ambiguous before/after in instruction: {text[:80]!r}")

    # Ordinals
    ord_map = {
        "first": 0, "1st": 0,
        "second": 1, "2nd": 1,
        "third": 2, "3rd": 2,
        "fourth": 3, "4th": 3,
    }
    # Check if button ordinal is specified (e.g. "second button press")
    if re.search(r"\b(second|2nd)\s+(time\s+the\s+)?button\b", text):
        out.button_index = 1
    elif re.search(r"\b(last|final)\s+(time\s+the\s+)?button\b", text):
        out.button_index = -1

    # Check placement ordinal (ignoring button-ordinal phrases)
    text_no_btn = re.sub(r"\b(first|1st|second|2nd|third|3rd|last|final)\s+(time\s+the\s+)?button\b", "button", text)
    if re.search(r"\b(right|immediately)\s+(before|after)\b", text_no_btn):
        out.ordinal = 0
    elif re.search(r"\blast\b", text_no_btn):
        out.from_end = True
        out.ordinal = 0
    else:
        for w, idx in ord_map.items():
            if re.search(rf"\b{w}\b", text_no_btn):
                out.ordinal = idx
                if out.relation == "before" and w in ("first", "1st"):
                    out.from_end = False
                break

    if out.cube_color is None:
        out.reasons.append("no cube colour found in instruction")
    if not re.search(r"\bbutton\b", text):
        out.reasons.append("instruction does not mention button")
    out.parsed_ok = len(out.reasons) == 0
    return out


def classify_scene_objects(scene: pg.Scene):
    """Geometry-first split of plus_geo detections into (targets, cubes, buttons, other).

    Targets: flat discs (top 3..19 mm, area 18..105 cm^2).
    Cubes:   compact graspable blocks (top 20..68 mm, area 6..34 cm^2).
    Buttons: wider medium-height fixtures (top 16..60 mm, area 42..115 cm^2, or 34..42 cm^2 if low-sat).
    """
    targets, cubes, buttons, other = [], [], [], []
    for ob in scene.objects:
        area_cm2 = ob.area * 1e4
        sat = float(ob.colour.get("s", 0.0)) if isinstance(ob.colour, dict) else 0.0
        if 0.003 <= ob.top <= 0.019 and 18.0 <= area_cm2 <= 105.0:
            targets.append(ob)
        elif 0.020 <= ob.top <= 0.068 and 6.0 <= area_cm2 <= 34.0:
            cubes.append(ob)
        elif 0.016 <= ob.top <= 0.060 and (area_cm2 >= 42.0 or (area_cm2 >= 34.0 and sat < 0.25)) and area_cm2 <= 115.0:
            buttons.append(ob)
        else:
            other.append(ob)
    # Sort buttons so the most button-like (low saturation, ~58cm^2, top ~33mm) comes first
    buttons.sort(key=lambda o: (float(o.colour.get("s", 0.5)) if isinstance(o.colour, dict) else 0.5,
                                abs(o.area * 1e4 - 58.0) / 30.0 + abs(o.top - 0.033) / 0.015))
    return targets, cubes, buttons, other


def detect_and_classify_with_split(frame: pg.Frame, expected_cube_area: float = 0.0019, white_balance: bool = False):
    """Detect objects and split touching cubes if a merged high blob (~2x cube area) is present."""
    sc = pg.detect(frame, white_balance=white_balance)
    targets, cubes, buttons, other = classify_scene_objects(sc)
    # Check if any 'other' OR extra/high-sat 'button' looks like 2-3 touching cubes (top > 0.024, area 26..95 cm^2)
    merged_other = [o for o in other if 0.024 <= o.top <= 0.068 and 26.0 <= o.area * 1e4 <= 95.0]
    merged_btn = [o for o in buttons if (float(o.colour.get("s", 0.0)) > 0.35 or len(buttons) >= 2) and o.top >= 0.035]
    # Filter true buttons (low sat, keep best 1 if multiple and high-sat ones are cube clusters)
    true_buttons = [o for o in buttons if float(o.colour.get("s", 0.0)) <= 0.35] or buttons[:1]
    if merged_other or merged_btn:
        sc2 = pg.detect(frame, white_balance=white_balance, expected_area=expected_cube_area)
        t2, c2, b2, o2 = classify_scene_objects(sc2)
        if len(c2) > len(cubes):
            cubes_new = [c for c in c2 if not any(float(np.linalg.norm(np.asarray(c.xy) - np.asarray(b.xy))) < 0.042 for b in true_buttons)]
            if len(cubes_new) > len(cubes):
                cubes = cubes_new
                buttons = true_buttons
    return sc, targets, cubes, buttons, other


def score_cube_color(cube: pg.GeoObject, want_color: str, cube_wb: Optional[pg.GeoObject] = None) -> float:
    """Higher is better match in [0, 1]. Uses chromaticity + saturation + colour_name agreement."""
    if not want_color:
        return 0.0
    want = want_color.lower()
    proto = CANON_RGB.get(want)
    c_info = cube_wb.colour if cube_wb is not None else cube.colour
    rgb = np.asarray(c_info.get("rgb", [128, 128, 128]), dtype=float)
    sat = float(c_info.get("s", 0.0))
    name = str(c_info.get("name", "")).lower()
    raw_name = str(cube.colour.get("name", "")).lower()
    aliases = COLOR_ALIASES.get(want, (want,))

    name_bonus = 0.0
    if name in aliases:
        name_bonus += 0.35
    if raw_name in aliases:
        name_bonus += 0.25

    if want in ("white", "grey", "black"):
        # Achromatic target: prefer low saturation + matching luminance
        dist = float(np.linalg.norm(rgb - proto)) / 442.0
        return float(np.clip((1.0 - dist) * 0.65 - 0.5 * sat + name_bonus, 0.0, 1.5))

    # Chromatic color: compare normalized RGB direction (invariant to dim/bright lighting!)
    rgb_n = rgb / max(1.0, float(np.linalg.norm(rgb)))
    proto_n = proto / max(1.0, float(np.linalg.norm(proto)))
    cos_sim = float(np.dot(rgb_n, proto_n))
    # Also channel dominance for primary colors
    score = max(0.0, cos_sim) * (0.45 + 0.35 * min(1.0, sat / 0.4)) + name_bonus
    return float(score)


def match_cube_by_color(cubes: list, want_color: Optional[str], cubes_wb: Optional[list] = None):
    """Return (best_idx, scores_dict, (ok, reasons)) matching want_color among cubes."""
    if not cubes:
        return None, {}, (False, ["no cubes detected"])
    if len(cubes) == 1 and want_color:
        # Single cube in scene: still check if color roughly matches, otherwise flag uncertain
        sc = score_cube_color(cubes[0], want_color, cubes_wb[0] if cubes_wb and len(cubes_wb) == 1 else None)
        if sc >= 0.45:
            return 0, {0: sc}, (True, [])
        return 0, {0: sc}, (False, [f"only 1 cube found and weak {want_color} match ({sc:.2f})"])
    if not want_color:
        return 0, {i: 0.0 for i in range(len(cubes))}, (False, ["no target cube colour specified"])

    # Pair wb cubes by xy if provided
    wb_map = {}
    if cubes_wb:
        for i, c in enumerate(cubes):
            best_w = min(cubes_wb, key=lambda w: float(np.linalg.norm(np.asarray(w.xy) - np.asarray(c.xy))))
            if float(np.linalg.norm(np.asarray(best_w.xy) - np.asarray(c.xy))) < 0.03:
                wb_map[i] = best_w

    scores = {i: score_cube_color(c, want_color, wb_map.get(i)) for i, c in enumerate(cubes)}
    best_i = max(scores, key=lambda k: scores[k])
    ok_margin, m_reasons = ec.unambiguous(scores, margin=0.14)
    reasons = list(m_reasons)
    if scores[best_i] < 0.50:
        ok_margin = False
        reasons.append(f"best {want_color} match score too low ({scores[best_i]:.2f})")
    return best_i, scores, (ok_margin, reasons)


def precompute_rays(H: int, W: int, K: np.ndarray, ext: np.ndarray):
    """Precompute world camera origin and unit-depth rays (H, W, 3) for fast per-frame backprojection."""
    v, u = np.mgrid[0:H, 0:W].astype(np.float32)
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    rx_c = (u - cx) / fx
    ry_c = (v - cy) / fy
    rz_c = np.ones_like(rx_c)
    R = np.asarray(ext[:3, :3], dtype=np.float32)
    t = np.asarray(ext[:3, 3], dtype=np.float32)
    cam_o = -(R.T @ t)
    ray_x = R[0, 0] * rx_c + R[1, 0] * ry_c + R[2, 0] * rz_c
    ray_y = R[0, 1] * rx_c + R[1, 1] * ry_c + R[2, 1] * rz_c
    ray_z = R[0, 2] * rx_c + R[1, 2] * ry_c + R[2, 2] * rz_c
    return cam_o, np.stack([ray_x, ray_y, ray_z], axis=-1)


def compute_slot_masks(slots: list, cam_o: np.ndarray, rays: np.ndarray, plane_z: float = 0.0, radius: float = 0.030):
    """Boolean pixel masks for each slot disc projected onto z = plane_z + 0.004."""
    z_ref = float(plane_z) + 0.004
    rz = np.where(np.abs(rays[..., 2]) > 1e-6, rays[..., 2], 1e-6)
    th = (z_ref - cam_o[2]) / rz
    wx = cam_o[0] + th * rays[..., 0]
    wy = cam_o[1] + th * rays[..., 1]
    return [((wx - float(s[0])) ** 2 + (wy - float(s[1])) ** 2) <= radius ** 2 for s in slots]


def inspect_frame_slots_and_discs(
    depth_mm: np.ndarray,
    cam_o: np.ndarray,
    rays: np.ndarray,
    slot_masks: list,
    btn_xy: Optional[np.ndarray],
    q: Optional[np.ndarray],
    eef: Optional[np.ndarray],
    finger: float,
    plane_z: float = 0.0,
):
    """Fast (~4ms) per-frame slot occupancy states and robot/tall/button-masked low disc detections."""
    d = np.asarray(depth_mm, dtype=np.float32).squeeze() * 0.001
    valid = (d > 0.05) & (d < 3.0)
    world = cam_o + d[..., None] * rays
    px, py, pz = world[..., 0], world[..., 1], world[..., 2]

    caps = None
    if q is not None and not np.isnan(q).any():
        try:
            caps, _ = pg.robot_capsules(np.asarray(q, dtype=float)[:7], eef=eef, finger=float(finger), margin=0.018)
        except Exception:
            caps = None

    states = []
    for sm in slot_masks:
        m = sm & valid
        if int(m.sum()) < 10:
            states.append("OCCLUDED")
            continue
        z = pz[m]
        f_table = float((np.abs(z - plane_z) < 0.0032).mean())
        f_disc = float(((z >= plane_z + 0.0038) & (z <= plane_z + 0.017)).mean())
        f_occ = float((z > plane_z + 0.075).mean())
        f_cube = float(((z > plane_z + 0.020) & (z <= plane_z + 0.075)).mean())
        if f_occ > 0.35:
            states.append("OCCLUDED")
        elif f_table > 0.55:
            states.append("EMPTY")
        elif f_disc > 0.35:
            states.append("DISC")
        elif f_cube > 0.40:
            pts = world[m & (pz > plane_z + 0.020) & (pz <= plane_z + 0.075)]
            if caps is not None and len(pts) > 0:
                rm = pg._capsule_mask(pts, caps)
                states.append("OCCLUDED" if float(rm.mean()) > 0.5 else "CUBE")
            else:
                states.append("CUBE")
        else:
            states.append("OCCLUDED")

    in_roi = valid & (px > -0.46) & (px < 0.42) & (py > -0.46) & (py < 0.46)
    tall = in_roi & (pz > plane_z + 0.018)
    tall_dil = ndimage.binary_dilation(tall, iterations=2)
    low = in_roi & (pz > plane_z + 0.0038) & (pz < plane_z + 0.017) & (~tall_dil)
    if btn_xy is not None:
        low &= (((px - float(btn_xy[0])) ** 2 + (py - float(btn_xy[1])) ** 2) > 0.056 ** 2)
    if low.any() and caps is not None:
        pts = world[low]
        rm = pg._capsule_mask(pts, caps)
        idx_low = np.flatnonzero(low)
        low_flat = low.ravel()
        low_flat[idx_low[rm]] = False
        low = low_flat.reshape(low.shape)

    # Opening suppresses isolated depth-noise speckles; bincount skips tiny islands in O(N) instead of O(n*H*W)
    low_clean = ndimage.binary_opening(low)
    lab, n = ndimage.label(low_clean)
    dets = []
    if n > 0:
        counts = np.bincount(lab.ravel())
        for k in np.flatnonzero(counts[1:] >= 32) + 1:
            mk = lab == k
            xy = np.median(world[mk, :2], axis=0).astype(float)
            dets.append((xy, int(counts[k])))
    return states, dets


def solve_swap_window(win_frames: list, U: set, slots: list, timestamps: list):
    """Track ONLY the participating slots U across win_frames=[(idx, states, dets), ...].

    Returns (perm_dict {old_slot: new_slot}, uncertain: bool, reason: str).
    """
    U_list = sorted(U)
    if len(U_list) < 2:
        return {s: s for s in U_list}, False, ""
    fixed_slots = [slots[s] for s in range(len(slots)) if s not in U]
    pos = {u: slots[u].copy() for u in U_list}
    vel = {u: np.zeros(2) for u in U_list}
    unseen = {u: 0 for u in U_list}
    max_unseen = {u: 0 for u in U_list}
    history = {u: [slots[u].copy()] for u in U_list}
    prev_t = float(timestamps[win_frames[0][0]])
    min_pair_sep = 999.0
    occluded_close = False

    for idx, states, dets in win_frames[1:]:
        t = float(timestamps[idx])
        dt = max(1.0, t - prev_t)
        active_dets = []
        for xy, cnt in dets:
            if fixed_slots and min(float(np.linalg.norm(xy - fs)) for fs in fixed_slots) < 0.028:
                continue
            active_dets.append((xy, cnt))
        preds = {u: pos[u] + vel[u] * dt for u in U_list}
        matched = set()
        if active_dets:
            C = np.full((len(U_list), len(active_dets)), 1e6)
            for ii, u in enumerate(U_list):
                gate = min(0.24, 0.065 + 0.024 * dt + 0.025 * min(unseen[u], 4))
                for jj, (xy, cnt) in enumerate(active_dets):
                    d_pred = float(np.linalg.norm(preds[u] - xy))
                    d_cur = float(np.linalg.norm(pos[u] - xy))
                    v_norm = float(np.linalg.norm(vel[u]))
                    cost = d_pred if v_norm > 0.002 else d_cur
                    if min(d_pred, d_cur) < gate:
                        C[ii, jj] = cost
            ri, ci = linear_sum_assignment(C)
            for ii, jj in zip(ri, ci):
                if C[ii, jj] < 1e5:
                    u = U_list[ii]
                    new_xy = active_dets[jj][0]
                    raw_v = (new_xy - pos[u]) / dt
                    vn = float(np.linalg.norm(raw_v))
                    if vn > 0.035:
                        raw_v = raw_v * (0.035 / vn)
                    vel[u] = 0.30 * vel[u] + 0.70 * raw_v
                    pos[u] = new_xy
                    unseen[u] = 0
                    matched.add(u)
        for u in U_list:
            if u not in matched:
                unseen[u] += 1
                max_unseen[u] = max(max_unseen[u], unseen[u])
                if unseen[u] <= 4:
                    pos[u] = pos[u] + vel[u] * dt * 0.75
                vel[u] *= 0.80
            history[u].append(pos[u].copy())
        for i1 in range(len(U_list)):
            for i2 in range(i1 + 1, len(U_list)):
                u1, u2 = U_list[i1], U_list[i2]
                sep = float(np.linalg.norm(pos[u1] - pos[u2]))
                min_pair_sep = min(min_pair_sep, sep)
                if sep < 0.035 and (u1 not in matched or u2 not in matched):
                    occluded_close = True
        prev_t = t

    Cs = np.array([[float(np.linalg.norm(pos[u] - slots[s])) for s in U_list] for u in U_list])
    ri, si = linear_sum_assignment(Cs)
    perm = {U_list[i]: U_list[j] for i, j in zip(ri, si)}

    reasons = []
    max_err = max(float(Cs[i, j]) for i, j in zip(ri, si))
    if max_err > 0.065:
        reasons.append(f"final snap err {max_err:.3f}m")
    if occluded_close:
        reasons.append("close crossing while occluded")
    if len(U_list) == 2:
        d0 = max(float(np.linalg.norm(p - slots[U_list[0]])) for p in history[U_list[0]])
        d1 = max(float(np.linalg.norm(p - slots[U_list[1]])) for p in history[U_list[1]])
        if perm[U_list[0]] == U_list[0] and (d0 > 0.08 or d1 > 0.08):
            reasons.append("2-slot vacated swap collapsed to identity")
    # Check if any participating track was unseen for > 65% of frames
    n_steps = max(1, len(win_frames) - 1)
    if n_steps >= 4 and max(max_unseen.values()) >= max(4, int(0.65 * n_steps)):
        reasons.append(f"heavy occlusion during swap (max_unseen={max(max_unseen.values())}/{n_steps})")
    return perm, bool(reasons), "; ".join(reasons)


def track_continuous_single_target(win_frames: list, start_xy: np.ndarray, fixed_slots: list, timestamps: list):
    """Fallback continuous tracker for a target moving to a brand-new (non-slot) position."""
    pos = np.asarray(start_xy, dtype=float).copy()
    vel = np.zeros(2)
    unseen = 0
    prev_t = float(timestamps[win_frames[0][0]])
    for idx, _states, dets in win_frames[1:]:
        t = float(timestamps[idx])
        dt = max(1.0, t - prev_t)
        pred = pos + vel * dt
        cands = []
        for xy, cnt in dets:
            if fixed_slots and min(float(np.linalg.norm(xy - fs)) for fs in fixed_slots) < 0.028:
                continue
            d = min(float(np.linalg.norm(pred - xy)), float(np.linalg.norm(pos - xy)) + 0.01)
            cands.append((d, xy))
        gate = min(0.24, 0.07 + 0.024 * dt + 0.025 * min(unseen, 4))
        if cands:
            cands.sort(key=lambda x: x[0])
            if cands[0][0] < gate:
                new_xy = cands[0][1]
                raw_v = (new_xy - pos) / dt
                vn = float(np.linalg.norm(raw_v))
                if vn > 0.035:
                    raw_v = raw_v * (0.035 / vn)
                vel = 0.3 * vel + 0.7 * raw_v
                pos = new_xy
                unseen = 0
            else:
                unseen += 1
                if unseen <= 4:
                    pos = pos + vel * dt * 0.75
                vel *= 0.8
        else:
            unseen += 1
            if unseen <= 4:
                pos = pos + vel * dt * 0.75
            vel *= 0.8
        prev_t = t
    return pos, unseen


@dataclass
class VpbAnalysis:
    parsed_goal: ParsedGoal
    plane_z: float
    slots: list                             # list[np.ndarray] (M, 2) target slot positions at exec_0
    exec_targets: list                      # list[pg.GeoObject] at exec_0
    exec_cubes: list                        # list[pg.GeoObject] at exec_0
    exec_buttons: list                      # list[pg.GeoObject] at exec_0
    btn_xy: Optional[np.ndarray]
    cube_idx: Optional[int]                 # index into exec_cubes
    target_slot: Optional[int]              # index into slots (and exec_targets if aligned)
    target_xy: Optional[np.ndarray]
    events: list                            # list of dicts
    btn_times: list                         # list of (k, src_t)
    swaps: list                             # list of dicts
    chosen_event: Optional[dict]
    target_swap_uncertain: bool
    target_swap_reasons: list
    key_frames: list                        # list of (label, rgb_ndarray) for AnswerSheet
    evidence_cube: ec.Evidence
    evidence_target: ec.Evidence
    layout_shifted: bool = False
    wall_s: float = 0.0

    def summary_text(self) -> str:
        lines = [
            f"Instruction: {self.parsed_goal.raw}",
            f"Parsed: color={self.parsed_goal.cube_color}, relation={self.parsed_goal.relation}, ord={self.parsed_goal.ordinal}, ok={self.parsed_goal.parsed_ok}",
            f"Scene at exec_0: {len(self.exec_cubes)} cubes, {len(self.exec_targets)} targets, {len(self.exec_buttons)} buttons",
            f"Button presses (k, src_t): {self.btn_times}",
            f"Placements: {[(e['src_t'], e['color'], e['slot']) for e in self.events if e['kind'] == 'place']}",
            f"Chosen placement: {self.chosen_event}",
            f"Swaps tracked: {len(self.swaps)} (target_swap_uncertain={self.target_swap_uncertain}, reasons={self.target_swap_reasons})",
            f"Derived cube idx={self.cube_idx}, target slot={self.target_slot}, target_xy={None if self.target_xy is None else np.round(self.target_xy, 3).tolist()}",
            f"Cube evidence ok={self.evidence_cube.ok} reasons={self.evidence_cube.reasons}",
            f"Target evidence ok={self.evidence_target.ok} reasons={self.evidence_target.reasons}",
        ]
        return "\n".join(lines)


def _frame_from_npz(npz, k: int, ext: np.ndarray, K: Optional[np.ndarray]):
    rgb = npz["rgb"][k]
    depth = npz["depth"][k]
    q = npz["joints"][k] if "joints" in npz else None
    eef = npz["eef"][k] if "eef" in npz else None
    g = npz["gripper"][k] if "gripper" in npz else None
    finger = float(g[0]) if g is not None and len(g) > 0 and np.isfinite(g[0]) else 0.04
    return pg.Frame(rgb=rgb, depth=depth, extrinsic=ext, K=K, q=q, eef=eef, finger=finger, cam="front", step=k)


def analyze_vpb_video(npz, reset_pkt: dict, goal: str, log=None) -> VpbAnalysis:
    """Full offline compile-time analysis of demo.npz + reset_pkt (never raises on odd inputs)."""
    t0_wall = time.time()
    parsed = parse_vpb_instruction(goal)

    ext = np.asarray(reset_pkt["extrinsic"], dtype=float)
    K = reset_pkt.get("intrinsics")
    if K is None:
        H, W = reset_pkt["rgb"].shape[:2]
        K = np.array([[W / 2.0, 0.0, W / 2.0], [0.0, H / 2.0, H / 2.0], [0.0, 0.0, 1.0]], dtype=float)
    K = np.asarray(K, dtype=float)

    # Materialize compressed npz arrays into memory ONCE (avoid re-decompressing zip per frame!)
    if not isinstance(npz, dict):
        npz = {k: npz[k] for k in npz.files}
    n_all = len(npz["rgb"])
    # Last entry in demo.npz is the first execution frame (reset); conditioning video is 0 .. n_all - 2
    n_vid = max(0, n_all - 1)
    src_idx = np.asarray(npz["src_index"]) if "src_index" in npz else np.arange(n_all)
    # If video has > 512 frames (e.g. original RoboMME unsampled), uniformly subsample to 512 for speed
    if n_vid > 512:
        sel = np.linspace(0, n_vid - 1, 512).round().astype(int).tolist()
        sel_all = sel + [n_all - 1]
        npz = {k: np.asarray(v)[sel_all] for k, v in npz.items()}
        n_all = len(sel_all)
        n_vid = len(sel)
        src_idx = np.asarray(npz["src_index"]) if "src_index" in npz else np.array(sel_all)

    # 1. Scene inventory from clean frames: exec_0 (n_all-1) and vid_0 (0)
    fr_exec = pg.Frame(
        rgb=reset_pkt["rgb"], depth=reset_pkt["depth"], extrinsic=ext, K=K,
        q=reset_pkt.get("joints"), eef=reset_pkt.get("eef"),
        finger=float(reset_pkt.get("finger") if reset_pkt.get("finger") is not None else 0.04),
        cam="front", step=0,
    )
    if n_vid > 0:
        fr_v0 = _frame_from_npz(npz, 0, ext, K)
        sc_v0, v0_targets, v0_cubes, v0_buttons, _ = detect_and_classify_with_split(fr_v0, white_balance=False)
        _, _, v0_cubes_wb, _, _ = detect_and_classify_with_split(fr_v0, white_balance=True)
    else:
        v0_targets, v0_cubes, v0_buttons, v0_cubes_wb = [], [], [], []

    cube_area_ref = float(np.median([c.area for c in v0_cubes])) if v0_cubes else 0.0019
    sc_exec, exec_targets, exec_cubes, exec_buttons, _ = detect_and_classify_with_split(
        fr_exec, expected_cube_area=cube_area_ref, white_balance=False
    )
    _, _, exec_cubes_wb, _, _ = detect_and_classify_with_split(
        fr_exec, expected_cube_area=cube_area_ref, white_balance=True
    )
    plane_z = float(sc_exec.plane[3]) if sc_exec.plane is not None and len(sc_exec.plane) >= 4 else 0.0
    if not (-0.05 <= plane_z <= 0.05):
        plane_z = 0.0
    if n_vid == 0:
        v0_targets, v0_cubes, v0_buttons, v0_cubes_wb = exec_targets, exec_cubes, exec_buttons, exec_cubes_wb

    # Prefer the cleaner target set if t=0 had partial occlusion, and check if exec_0 matches t=0 slots
    init_slots = [np.asarray(o.xy, dtype=float) for o in (v0_targets if len(v0_targets) >= len(exec_targets) else exec_targets)]
    exec_slots = [np.asarray(o.xy, dtype=float) for o in exec_targets]
    layout_shifted = False
    if init_slots and exec_slots:
        if len(init_slots) != len(exec_slots):
            layout_shifted = True
        else:
            C_lay = np.array([[float(np.linalg.norm(a - b)) for b in exec_slots] for a in init_slots])
            ri, ci = linear_sum_assignment(C_lay)
            if max(float(C_lay[i, j]) for i, j in zip(ri, ci)) > 0.035:
                layout_shifted = True

    btn_xy = None
    if exec_buttons and v0_buttons:
        # Prefer button stationary between v0 and exec_0
        for eb in exec_buttons:
            if any(float(np.linalg.norm(np.asarray(eb.xy) - np.asarray(vb.xy))) < 0.025 for vb in v0_buttons):
                btn_xy = np.asarray(eb.xy, dtype=float)
                break
    if btn_xy is None and exec_buttons:
        btn_xy = np.asarray(exec_buttons[0].xy, dtype=float)
    elif btn_xy is None and v0_buttons:
        btn_xy = np.asarray(v0_buttons[0].xy, dtype=float)

    # 2. Match target cube at exec_0
    cube_idx, cube_scores, (cube_ok, cube_reasons) = match_cube_by_color(exec_cubes, parsed.cube_color, exec_cubes_wb)
    ev_cube = ec.Evidence(
        cube_idx,
        ec.count_plausible(len(exec_cubes), lo=1, hi=8, what="cubes"),
        (cube_ok, cube_reasons),
    )

    # 3. Parse video events (button press + cube pick/place)
    events = []
    btn_times = []
    swaps = []
    chosen_event = None
    target_slot = None
    target_xy = None
    target_swap_uncertain = False
    target_swap_reasons = []
    key_frames = []

    if n_vid >= 2 and init_slots:
        eefs = np.asarray(npz["eef"][:n_vid], dtype=float)
        fingers = np.asarray(npz["gripper"][:n_vid, 0], dtype=float)
        qs = np.asarray(npz["joints"][:n_vid], dtype=float)
        vid_ts = [int(src_idx[k]) for k in range(n_vid)]

        # Initialize video cube tracks from v0_cubes (or exec_cubes if v0 had fewer)
        src_cubes = v0_cubes if len(v0_cubes) >= len(exec_cubes) else exec_cubes
        src_cubes_wb = v0_cubes_wb if len(v0_cubes) >= len(exec_cubes) else exec_cubes_wb
        cube_tracks = {}
        for i, c in enumerate(src_cubes):
            # Best wb match
            wb_c = None
            if src_cubes_wb:
                cand = min(src_cubes_wb, key=lambda w: float(np.linalg.norm(np.asarray(w.xy) - np.asarray(c.xy))))
                if float(np.linalg.norm(np.asarray(cand.xy) - np.asarray(c.xy))) < 0.03:
                    wb_c = cand
            cube_tracks[i] = {
                "xy": np.asarray(c.xy, dtype=float).copy(),
                "init_xy": np.asarray(c.xy, dtype=float).copy(),
                "col": c.colour["name"],
                "wb_col": wb_c.colour["name"] if wb_c is not None else c.colour["name"],
                "obj": c,
                "wb_obj": wb_c,
            }

        # Identify which video cube corresponds to the requested color!
        vid_cube_idx, _, (vid_cube_ok, _) = match_cube_by_color(src_cubes, parsed.cube_color, src_cubes_wb)

        state = "open"
        held_cid = None
        in_btn = False
        # Fallback button detection if btn_xy is None: track closed-empty descents
        empty_descents = []

        for k in range(n_vid):
            f = float(fingers[k]) if np.isfinite(fingers[k]) else 0.04
            p = eefs[k, :3]
            if not np.all(np.isfinite(p)):
                continue
            # Button press detection
            if btn_xy is not None:
                if f < 0.009 and float(np.linalg.norm(p[:2] - btn_xy)) < 0.075 and p[2] < plane_z + 0.105:
                    if not in_btn:
                        in_btn = True
                        btn_times.append((k, vid_ts[k]))
                elif p[2] > plane_z + 0.125:
                    in_btn = False
            else:
                if f < 0.008 and p[2] < plane_z + 0.095:
                    if not in_btn:
                        in_btn = True
                        empty_descents.append((k, vid_ts[k], p[:2].copy()))
                elif p[2] > plane_z + 0.125:
                    in_btn = False

            if state == "open" and f < 0.028:
                state = "closed"
                if p[2] < plane_z + 0.085:
                    best_c, best_d = None, 0.075
                    for cid, info in cube_tracks.items():
                        d = float(np.linalg.norm(p[:2] - info["xy"]))
                        if d < best_d:
                            best_d, best_c = d, cid
                    held_cid = best_c
                    if held_cid is not None:
                        events.append({
                            "kind": "pick", "k": k, "src_t": vid_ts[k], "cid": held_cid,
                            "color": cube_tracks[held_cid]["col"], "xy": p[:2].copy(),
                        })
            elif state == "closed" and f > 0.030:
                state = "open"
                if held_cid is not None:
                    cube_tracks[held_cid]["xy"] = p[:2].copy()
                    slot_dists = [float(np.linalg.norm(p[:2] - s)) for s in init_slots]
                    slot_i = int(np.argmin(slot_dists)) if slot_dists and min(slot_dists) < 0.062 else None
                    events.append({
                        "kind": "place", "k": k, "src_t": vid_ts[k], "cid": held_cid,
                        "color": cube_tracks[held_cid]["col"], "xy": p[:2].copy(), "slot": slot_i,
                    })
                    held_cid = None

        if not btn_times and empty_descents:
            # Pick the empty descent farthest from target slots as the button press!
            for k_ed, t_ed, xy_ed in empty_descents:
                d_s = min(float(np.linalg.norm(xy_ed - s)) for s in init_slots)
                if d_s > 0.05:
                    btn_times.append((k_ed, t_ed))
                    if btn_xy is None:
                        btn_xy = xy_ed.copy()

        # 4. Track target swaps across the conditioning video!
        H, W = npz["depth"][0].shape[:2]
        cam_o, rays = precompute_rays(H, W, K, ext)
        slot_masks = compute_slot_masks(init_slots, cam_o, rays, plane_z=plane_z, radius=0.030)
        M = len(init_slots)

        slot_to_id = {s: s for s in range(M)}
        slot_to_id_at_k = {}
        win_active = False
        win_frames = []
        win_vacated = set()
        quiet_cnt = 0
        prev_frame_data = None
        all_frame_data = []

        for k in range(n_vid):
            f = float(fingers[k]) if np.isfinite(fingers[k]) else 0.04
            states, dets = inspect_frame_slots_and_discs(
                npz["depth"][k], cam_o, rays, slot_masks, btn_xy, qs[k], eefs[k], f, plane_z=plane_z
            )
            all_frame_data.append((k, states, dets))
            empty_slots = {s for s, st in enumerate(states) if st == "EMPTY"}
            off_dets = [xy for xy, cnt in dets if min(float(np.linalg.norm(xy - s)) for s in init_slots) > 0.042]
            active_now = bool(empty_slots) or bool(off_dets)

            if active_now:
                if not win_active:
                    win_active = True
                    win_frames = [prev_frame_data] if prev_frame_data is not None else []
                    win_vacated = set()
                win_frames.append((k, states, dets))
                win_vacated |= empty_slots
                for s, st in enumerate(states):
                    if st == "OCCLUDED" and any(float(np.linalg.norm(xy - init_slots[s])) < 0.09 for xy in off_dets):
                        win_vacated.add(s)
                quiet_cnt = 0
            elif win_active:
                win_frames.append((k, states, dets))
                quiet_cnt += 1
                if quiet_cnt >= 2:
                    if len(win_vacated) >= 2:
                        perm, unc, unc_why = solve_swap_window(win_frames, win_vacated, init_slots, vid_ts)
                        new_map = dict(slot_to_id)
                        moved_ids = set()
                        changes = []
                        for old_s, new_s in perm.items():
                            tid = slot_to_id[old_s]
                            new_map[new_s] = tid
                            moved_ids.add(tid)
                            if new_s != old_s:
                                changes.append((old_s, new_s))
                        slot_to_id = new_map
                        swaps.append({
                            "k_start": win_frames[0][0], "k_end": k,
                            "t_start": vid_ts[win_frames[0][0]], "t_end": vid_ts[k],
                            "U": sorted(win_vacated), "changes": changes,
                            "moved_ids": sorted(moved_ids), "uncertain": unc, "why": unc_why,
                        })
                    win_active = False
                    win_frames = []
                    win_vacated = set()

            slot_to_id_at_k[k] = dict(slot_to_id)
            prev_frame_data = (k, states, dets)

        if win_active and len(win_vacated) >= 2:
            perm, unc, unc_why = solve_swap_window(win_frames, win_vacated, init_slots, vid_ts)
            new_map = dict(slot_to_id)
            moved_ids = set()
            changes = []
            for old_s, new_s in perm.items():
                tid = slot_to_id[old_s]
                new_map[new_s] = tid
                moved_ids.add(tid)
                if new_s != old_s:
                    changes.append((old_s, new_s))
            slot_to_id = new_map
            swaps.append({
                "k_start": win_frames[0][0], "k_end": n_vid - 1,
                "t_start": vid_ts[win_frames[0][0]], "t_end": vid_ts[n_vid - 1],
                "U": sorted(win_vacated), "changes": changes,
                "moved_ids": sorted(moved_ids), "uncertain": unc, "why": unc_why,
            })
            slot_to_id_at_k[n_vid - 1] = dict(slot_to_id)

        # 5. Select the target placement event matching the instruction!
        t_btn_k = None
        if btn_times:
            b_idx = parsed.button_index if -len(btn_times) <= parsed.button_index < len(btn_times) else 0
            t_btn_k = btn_times[b_idx][0]

        # Cross-check which video cid ended up at exec_cubes[cube_idx] (handles touching cubes at v0!)
        if cube_idx is not None and 0 <= cube_idx < len(exec_cubes) and events:
            exec_cxy = np.asarray(exec_cubes[cube_idx].xy, dtype=float)
            # Check last known position of each video cube track
            moved_cids = sorted({e["cid"] for e in events if e["kind"] == "place"})
            if moved_cids:
                best_mc = min(moved_cids, key=lambda c: float(np.linalg.norm(cube_tracks[c]["xy"] - exec_cxy)))
                if float(np.linalg.norm(cube_tracks[best_mc]["xy"] - exec_cxy)) < 0.055:
                    if vid_cube_idx is None or not any(e["cid"] == vid_cube_idx and e["slot"] is not None for e in events if e["kind"] == "place"):
                        vid_cube_idx = best_mc

        # Filter placements belonging to our target cube (by vid_cube_idx if known, else all placements on slots)
        slot_places = [e for e in events if e["kind"] == "place" and e["slot"] is not None]
        if vid_cube_idx is not None:
            cube_places = [e for e in slot_places if e["cid"] == vid_cube_idx]
        else:
            cube_places = list(slot_places)

        if t_btn_k is not None and cube_places:
            if parsed.relation == "before":
                cands = [e for e in cube_places if e["k"] < t_btn_k]
            else:
                cands = [e for e in cube_places if e["k"] > t_btn_k]
            if cands:
                if parsed.from_end:
                    idx_pick = len(cands) - 1 - parsed.ordinal
                else:
                    idx_pick = parsed.ordinal
                if 0 <= idx_pick < len(cands):
                    chosen_event = cands[idx_pick]

        # 6. Map chosen_event's slot at k_chosen -> final slot at end of video -> exec_0!
        if chosen_event is not None:
            k_ch = chosen_event["k"]
            slot_ch = chosen_event["slot"]
            if not layout_shifted:
                snap = slot_to_id_at_k.get(k_ch, slot_to_id)
                target_tid = snap[slot_ch]
                # Check if any swap AFTER k_ch that involved target_tid was uncertain!
                for sw in swaps:
                    if sw["k_end"] > k_ch and target_tid in sw["moved_ids"] and sw["uncertain"]:
                        target_swap_uncertain = True
                        target_swap_reasons.append(f"swap t={sw['t_start']}..{sw['t_end']}: {sw['why']}")
                end_init_slot = next((s for s, tid in slot_to_id.items() if tid == target_tid), slot_ch)
                pred_xy = init_slots[end_init_slot]
            else:
                # Non-slot shift: run continuous single-target tracker from k_ch to end
                sub_frames = all_frame_data[k_ch:]
                pred_xy, end_unseen = track_continuous_single_target(sub_frames, init_slots[slot_ch], [], vid_ts)
                if end_unseen > 3:
                    target_swap_uncertain = True
                    target_swap_reasons.append("layout shifted and continuous track lost")

            # Snap pred_xy to nearest detected target at exec_0
            if exec_slots:
                dists = [float(np.linalg.norm(pred_xy - s)) for s in exec_slots]
                best_s = int(np.argmin(dists))
                if dists[best_s] < 0.05:
                    target_slot = best_s
                    target_xy = exec_slots[best_s].copy()
                else:
                    target_slot = best_s
                    target_xy = pred_xy.copy()
                    target_swap_uncertain = True
                    target_swap_reasons.append(f"predicted target {np.round(pred_xy,3).tolist()} far from exec targets (d={dists[best_s]:.3f}m)")
            else:
                target_xy = pred_xy.copy()

        # 7. Build key frames for potential look-and-answer calls (never wasted if not called!)
        if btn_times:
            k_b = btn_times[0][0]
            key_frames.append((f"button press (frame {vid_ts[k_b]})", npz["rgb"][k_b]))
        for e in cube_places[:4]:
            k_e = e["k"]
            rel_tag = "before btn" if (t_btn_k is not None and k_e < t_btn_k) else "after btn"
            key_frames.append((f"{e['color']} placed {rel_tag} (frame {e['src_t']})", npz["rgb"][k_e]))
        # Include start/mid/end of last swap if uncertain
        if target_swap_uncertain and swaps:
            sw = swaps[-1]
            km = (sw["k_start"] + sw["k_end"]) // 2
            key_frames.append((f"swap mid (frame {vid_ts[km]})", npz["rgb"][km]))
        if n_vid > 0:
            key_frames.append((f"end of video (frame {vid_ts[n_vid - 1]})", npz["rgb"][n_vid - 1]))

    # 8. Target evidence self-checks
    t_checks = [
        ec.count_plausible(len(exec_targets), lo=1, hi=16, what="targets"),
        (parsed.parsed_ok, list(parsed.reasons)),
        (len(btn_times) >= 1, [] if btn_times else ["no button press detected in video"]),
        (chosen_event is not None, [] if chosen_event is not None else ["no matching cube placement found relative to button press"]),
        (not target_swap_uncertain, list(target_swap_reasons)),
        (target_xy is not None, [] if target_xy is not None else ["no final target coordinates"]),
    ]
    ev_target = ec.Evidence(target_slot, *t_checks)

    out = VpbAnalysis(
        parsed_goal=parsed,
        plane_z=plane_z,
        slots=exec_slots if exec_slots else init_slots,
        exec_targets=exec_targets,
        exec_cubes=exec_cubes,
        exec_buttons=exec_buttons,
        btn_xy=btn_xy,
        cube_idx=cube_idx,
        target_slot=target_slot,
        target_xy=target_xy,
        events=events,
        btn_times=btn_times,
        swaps=swaps,
        chosen_event=chosen_event,
        target_swap_uncertain=target_swap_uncertain,
        target_swap_reasons=target_swap_reasons,
        key_frames=key_frames,
        evidence_cube=ev_cube,
        evidence_target=ev_target,
        layout_shifted=layout_shifted,
        wall_s=round(time.time() - t0_wall, 2),
    )
    if log:
        log(f"vpb_video: {out.wall_s:.2f}s, cubes={len(exec_cubes)} targets={len(exec_targets)} swaps={len(swaps)} "
            f"cube_ok={ev_cube.ok} target_ok={ev_target.ok} cube={cube_idx} slot={target_slot} xy={None if target_xy is None else np.round(target_xy,3).tolist()}")
    return out
