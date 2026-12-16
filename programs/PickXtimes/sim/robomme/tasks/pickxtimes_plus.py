"""COMPASS2-High task field for RoboMME-Plus PickXtimes.

Geometry-first multi-view perception, proactive & reactive high-effort VLM
verification, 20 Hz dual-view (front + wrist) moving-target tracker with
rim-aware partial-occlusion fitting and circular-arc velocity prediction,
policy-owned grasping (pi0.5), field-guided lead-compensated transport,
mandatory upward retreat with post-retreat placement verification, and
closed-gripper button pressing.
"""
from __future__ import annotations

import colorsys
import math
import os
import re
from dataclasses import dataclass, field as dc_field
from pathlib import Path
from typing import Optional

import numpy as np

from field import Bump, Stage, Workspace, correction_path
from tasks import answer_sheet as asr
from tasks import evidence_check as ec
from tasks import plus_geo as pg
from tasks import plus_retry as pr
from tasks.premises import Check, Premise, PremiseMonitor, Resolution


# ---------------------------------------------------------------------------
# Instruction parsing
# ---------------------------------------------------------------------------

_WORD_TO_NUM = {
    "once": 1, "one": 1, "a single": 1, "single": 1,
    "twice": 2, "two": 2,
    "thrice": 3, "three": 3,
    "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
}

_KNOWN_COLORS = (
    "red", "green", "blue", "yellow", "orange", "purple", "violet",
    "magenta", "pink", "cyan", "teal", "white", "black", "grey", "gray", "brown",
)

# Canonical HSV (hue deg, sat, val) reference for color scoring
_COLOR_REF_HUE = {
    "red": 0.0, "orange": 28.0, "yellow": 58.0, "green": 120.0,
    "cyan": 180.0, "teal": 175.0, "blue": 240.0, "purple": 280.0,
    "violet": 275.0, "magenta": 310.0, "pink": 330.0,
}


def parse_instruction(text: str) -> tuple[str, int, bool]:
    """Return (target_color, repeats, uncertain)."""
    low = (text or "").lower().strip()
    uncertain = False

    # 1. Target color
    color = ""
    m = re.search(r"pick\s+up\s+(?:the\s+)?([a-z\- ]+?)\s+(?:cube|block|object|box)", low)
    if m:
        cand = m.group(1).strip()
        for c in _KNOWN_COLORS:
            if re.search(rf"\b{c}\b", cand):
                color = "grey" if c == "gray" else ("purple" if c == "violet" else c)
                break
        if not color:
            color = cand.split()[-1]
            uncertain = True
    else:
        for c in _KNOWN_COLORS:
            if re.search(rf"\b{c}\b", low):
                color = "grey" if c == "gray" else ("purple" if c == "violet" else c)
                break
        if not color:
            uncertain = True

    # 2. Repetitions
    repeats = None
    # Check digit before "time(s)" or "cycle(s)"
    m_num = re.search(r"\b(\d+)\s*(?:times?|cycles?|repetitions?)\b", low)
    if m_num:
        repeats = int(m_num.group(1))
    else:
        # Check word before "time(s)" or standalone "once/twice/thrice"
        for w, val in sorted(_WORD_TO_NUM.items(), key=lambda kv: -len(kv[0])):
            if w in ("once", "twice", "thrice"):
                if re.search(rf"\b{w}\b", low):
                    repeats = val
                    break
            else:
                if re.search(rf"\b{re.escape(w)}\s+(?:times?|cycles?|repetitions?)\b", low):
                    repeats = val
                    break
    if repeats is None:
        if "repeat" in low or "times" in low:
            # Mentions repetition but we didn't parse a number -> uncertain!
            repeats = 1
            uncertain = True
        else:
            repeats = 1

    if repeats < 1 or repeats > 25:
        repeats = max(1, min(25, repeats))
        uncertain = True

    return color or "green", int(repeats), uncertain


def color_match_score(rgb, target_color: str) -> float:
    """Score in [0, 1] for how well an RGB triple (0-255) matches target_color."""
    if rgb is None or len(rgb) < 3:
        return 0.0
    r, g, b = [float(np.clip(c, 0, 255)) / 255.0 for c in rgb[:3]]
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    h_deg = h * 360.0
    tc = (target_color or "").lower()
    if tc == "gray":
        tc = "grey"
    if tc == "violet":
        tc = "purple"

    if tc == "black":
        return float(np.clip(1.0 - v / 0.35, 0.0, 1.0)) * float(np.clip(1.0 - s * 0.5, 0.3, 1.0))
    if tc == "white":
        return float(np.clip((v - 0.55) / 0.35, 0.0, 1.0)) * float(np.clip(1.0 - s / 0.35, 0.0, 1.0))
    if tc == "grey":
        v_ok = 1.0 - abs(v - 0.55) / 0.45
        return float(np.clip(v_ok, 0.0, 1.0)) * float(np.clip(1.0 - s / 0.30, 0.0, 1.0))
    if tc == "brown":
        dh = min(abs(h_deg - 25.0), 360.0 - abs(h_deg - 25.0))
        h_sc = math.exp(-0.5 * (dh / 22.0) ** 2)
        s_sc = float(np.clip((s - 0.20) / 0.4, 0.0, 1.0))
        v_sc = float(np.clip(1.0 - abs(v - 0.38) / 0.35, 0.0, 1.0))
        return h_sc * s_sc * v_sc

    ref = _COLOR_REF_HUE.get(tc)
    if ref is None:
        return 0.5 if ec.same_colour(pg.colour_name(rgb), tc) else 0.1

    dh = min(abs(h_deg - ref), 360.0 - abs(h_deg - ref))
    # Wider hue tolerance for green (120 +/- 38) than yellow/orange
    sigma = 36.0 if tc == "green" else (24.0 if tc in ("yellow", "orange") else 30.0)
    h_sc = math.exp(-0.5 * (dh / sigma) ** 2)
    s_sc = float(np.clip((s - 0.15) / 0.35, 0.0, 1.0))
    v_sc = float(np.clip((v - 0.12) / 0.25, 0.0, 1.0))
    return float(h_sc * s_sc * v_sc)


def _median_object_rgb(rgb: np.ndarray, labels: np.ndarray, obj_id: int, erode: bool = True) -> np.ndarray:
    """Median RGB of an object's pixels (eroded slightly to avoid table border bleed)."""
    m = labels == obj_id
    if erode and m.sum() > 25:
        from scipy.ndimage import binary_erosion
        m2 = binary_erosion(m, iterations=1)
        if m2.sum() >= 10:
            m = m2
    px = rgb[m]
    if len(px) == 0:
        return np.array([128.0, 128.0, 128.0])
    return np.median(px.astype(float), axis=0)


def _sample_pad_ring_model(rgb: np.ndarray, labels: np.ndarray, obj_id: int) -> dict:
    """Sample appearance statistics of the verified target pad at t=0 (chromatic ring + overall)."""
    m = labels == obj_id
    px = rgb[m].astype(float)
    if len(px) < 5:
        return {"chromatic": False, "rgb": np.array([187.0, 90.0, 224.0]), "std": np.array([40.0, 40.0, 40.0]),
                "px_count": 0}
    mx = px.max(axis=1)
    mn = px.min(axis=1)
    sat = (mx - mn) / np.maximum(mx, 1.0)
    chrom = px[sat > 0.25]
    if len(chrom) >= max(8, int(0.15 * len(px))):
        med = np.median(chrom, axis=0)
        std = np.maximum(np.std(chrom, axis=0), 22.0)
        return {"chromatic": True, "rgb": med, "std": std, "px_count": int(len(px)),
                "chrom_count": int(len(chrom))}
    med = np.median(px, axis=0)
    std = np.maximum(np.std(px, axis=0), 22.0)
    return {"chromatic": False, "rgb": med, "std": std, "px_count": int(len(px)), "chrom_count": 0}


def _check_lighting_unusual(rgb: np.ndarray, rmask: np.ndarray | None) -> tuple[bool, list[str]]:
    """Detect non-standard lighting, tint, or extreme brightness from robot white reference & scene."""
    reasons = []
    if rmask is not None and rmask.sum() > 50:
        gain = pg.robot_white_gain(rgb, rmask)
        if gain is not None:
            g = np.asarray(gain, dtype=float)
            ratio = float(g.max() / max(g.min(), 1e-4))
            mean_g = float(g.mean())
            if ratio > 1.25:
                reasons.append(f"color tint detected (gain ratio {ratio:.2f})")
            if mean_g > 1.55 or mean_g < 0.62:
                reasons.append(f"unusual brightness (white gain {mean_g:.2f})")
    lum = float(np.mean(rgb))
    if lum < 48.0 or lum > 215.0:
        reasons.append(f"extreme frame luminance ({lum:.0f})")
    # Check for strong local tabletop color cast (lower half R/G/B balance far outside wood/grey norms)
    H = rgb.shape[0]
    low_rgb = rgb[int(0.35 * H):, :, :].astype(float).mean(axis=(0, 1))
    b_over_r = float(low_rgb[2] / max(low_rgb[0], 1.0))
    r_over_b = float(low_rgb[0] / max(low_rgb[2], 1.0))
    if b_over_r > 1.25:
        reasons.append(f"local blue/cyan tabletop cast (B/R={b_over_r:.2f})")
    elif r_over_b > 2.85 and low_rgb[0] > 165.0:
        reasons.append(f"local warm/red tabletop cast (R/B={r_over_b:.2f})")
    return bool(reasons), reasons


# ---------------------------------------------------------------------------
# Initial scene analysis & role binding
# ---------------------------------------------------------------------------

@dataclass
class SceneBinding:
    target_color: str
    repeats: int
    cube_xy: np.ndarray
    cube_top: float
    cube_area: float
    cube_rgb: np.ndarray
    pad_xy: np.ndarray
    pad_top: float
    pad_radius: float
    pad_model: dict
    button_xy: np.ndarray
    button_top: float
    button_half: float
    distractors: list          # list of dict(xy, top, half, rgb, colour)
    table_plane: tuple         # (a, b, c)
    vlm_used: bool = False
    vlm_reasons: list = dc_field(default_factory=list)
    scene_front: object = None


def _classify_roles(scene_f, scene_wb, rgb: np.ndarray, target_color: str):
    """Geometry-first role classification of front Scene objects into pad, button, cubes."""
    objs = list(scene_f.objects)
    wb_by_id = {o.id: o for o in (scene_wb.objects if scene_wb else [])}

    pads, buttons, cubes = [], [], []
    for o in objs:
        area = float(o.area)
        top = float(o.top)
        aspect = float(o.length) / max(float(o.width), 1e-4)
        if 0.0025 <= top <= 0.022 and 0.0018 <= area <= 0.0110 and aspect <= 1.65:
            pads.append(o)
        elif 0.020 <= top <= 0.052 and area >= 0.0030 and aspect <= 1.65:
            buttons.append(o)
        elif 0.020 <= top <= 0.080 and 0.0006 <= area < 0.0036:
            cubes.append(o)
        else:
            # Borderline object: classify by height & area closest prototype
            if top < 0.020 and area >= 0.0015:
                pads.append(o)
            elif area >= 0.0032 and top < 0.055:
                buttons.append(o)
            elif top >= 0.020 and area >= 0.0005:
                cubes.append(o)

    # Disambiguate if multiple buttons: prefer largest area + most achromatic + top near 0.033
    button = None
    if buttons:
        def _btn_score(o):
            achrom = 1.0 if o.colour.get("achromatic", False) else 0.0
            area_s = math.exp(-0.5 * ((o.area - 0.0050) / 0.0018) ** 2)
            top_s = math.exp(-0.5 * ((o.top - 0.033) / 0.010) ** 2)
            return 0.5 * achrom + 0.3 * area_s + 0.2 * top_s
        buttons.sort(key=_btn_score, reverse=True)
        button = buttons[0]
        # Any leftover smaller chromatic "buttons" might actually be oversized cubes
        for extra in buttons[1:]:
            if not extra.colour.get("achromatic", False) and extra.area < 0.0042:
                cubes.append(extra)

    # Disambiguate if multiple pads: prefer roundness + area ~ 0.0049 + top ~ 0.008
    pad = None
    if pads:
        def _pad_score(o):
            aspect = float(o.length) / max(float(o.width), 1e-4)
            area_s = math.exp(-0.5 * ((o.area - 0.0049) / 0.0018) ** 2)
            top_s = math.exp(-0.5 * ((o.top - 0.008) / 0.006) ** 2)
            rnd_s = math.exp(-0.5 * ((aspect - 1.0) / 0.25) ** 2)
            return 0.4 * area_s + 0.35 * top_s + 0.25 * rnd_s
        pads.sort(key=_pad_score, reverse=True)
        pad = pads[0]

    # Score cubes by raw & white-balanced RGB
    cube_scores_raw = {}
    cube_scores_wb = {}
    cube_rgbs = {}
    for o in cubes:
        raw_rgb = _median_object_rgb(rgb, scene_f.labels, o.id, erode=True) if scene_f.labels is not None else np.array(o.colour.get("rgb", [128, 128, 128]), dtype=float)
        cube_rgbs[o.id] = raw_rgb
        cube_scores_raw[o.id] = color_match_score(raw_rgb, target_color)
        owb = wb_by_id.get(o.id)
        wb_rgb = np.array(owb.colour.get("rgb", raw_rgb), dtype=float) if owb is not None else raw_rgb
        cube_scores_wb[o.id] = color_match_score(wb_rgb, target_color)

    return pad, button, cubes, cube_scores_raw, cube_scores_wb, cube_rgbs, pads, buttons


def _detect_pad_visual_fallback(rgb: np.ndarray, depth: np.ndarray, ext: np.ndarray, plane: tuple,
                                rmask: np.ndarray | None, exclude_xys: list) -> Optional[np.ndarray]:
    """Fallback visual bullseye/purple pad detector if depth noise drops the 8mm pad below h_min."""
    r = rgb[:, :, 0].astype(float)
    g = rgb[:, :, 1].astype(float)
    b = rgb[:, :, 2].astype(float)
    purple = (r > 110) & (b > 130) & ((r - g) > 30) & ((b - g) > 40)
    if rmask is not None:
        purple = purple & (~rmask)
    world = pg.backproject(depth, ext)
    a, bb, c = plane
    valid = np.isfinite(world[..., 2])
    z_abv = world[..., 2] - (a * world[..., 0] + bb * world[..., 1] + c)
    m = purple & valid & (z_abv > -0.008) & (z_abv < 0.025)
    for ex in exclude_xys:
        m = m & (((world[..., 0] - ex[0]) ** 2 + (world[..., 1] - ex[1]) ** 2) > 0.045 ** 2)
    if m.sum() < 12:
        return None
    pts = world[m]
    return np.median(pts[:, :2], axis=0)


def analyze_initial_scene(fr_front: pg.Frame, fr_wrist: pg.Frame | None, instruction: str,
                          sheet: asr.AnswerSheet | None = None, log=None,
                          force_vlm: bool = False) -> SceneBinding:
    """Detect & bind target cube, target pad, button, distractors, and repeats at t=0."""
    target_color, repeats, parse_uncertain = parse_instruction(instruction)

    sc_f = pg.detect(fr_front)
    sc_wb = pg.detect(fr_front, white_balance=True)
    pad, button, cubes, sc_raw, sc_wb_map, cube_rgbs, all_pads, all_btns = _classify_roles(
        sc_f, sc_wb, fr_front.rgb, target_color
    )

    # Low-height rescue if pad missed (e.g. heavy depth noise)
    if pad is None:
        sc_low = pg.detect(fr_front, h_min=0.004)
        p2, b2, c2, r2, w2, cr2, ap2, ab2 = _classify_roles(sc_low, sc_wb, fr_front.rgb, target_color)
        if p2 is not None:
            sc_f, pad, button, cubes, sc_raw, sc_wb_map, cube_rgbs, all_pads, all_btns = (
                sc_low, p2, b2 or button, c2 or cubes, r2, w2, cr2, ap2, ab2
            )

    # Evidence self-checks (tasks/evidence_check.py)
    reasons = []
    if parse_uncertain:
        reasons.append("instruction color/count uncertain")
    ok_cnt, r_cnt = ec.count_plausible(len(sc_f.objects), lo=3, hi=14, what="scene objects")
    if not ok_cnt:
        reasons.extend(r_cnt)
    if sc_f.warnings:
        reasons.append(f"geo warnings: {sc_f.warnings}")
    if len(cubes) >= 2:
        ok_sz, r_sz = ec.sizes_consistent([o.area for o in cubes], rel_tol=0.7, what="cube sizes")
        if not ok_sz:
            reasons.extend(r_sz)
    if len(cubes) >= 4:
        reasons.append(f"cluttered scene ({len(cubes)} cubes)")
    if len(all_pads) != 1:
        reasons.append(f"pad count={len(all_pads)}")
    if len(all_btns) != 1:
        reasons.append(f"button count={len(all_btns)}")
    if len(cubes) < 1:
        reasons.append("no cubes detected")

    # Combined score per cube
    comb_scores = {oid: 0.5 * sc_raw[oid] + 0.5 * sc_wb_map[oid] for oid in sc_raw}
    best_cube = None
    if cubes:
        ranked_raw = sorted(cubes, key=lambda o: sc_raw[o.id], reverse=True)
        ranked_wb = sorted(cubes, key=lambda o: sc_wb_map[o.id], reverse=True)
        ranked_comb = sorted(cubes, key=lambda o: comb_scores[o.id], reverse=True)
        best_cube = ranked_comb[0]
        if ranked_raw[0].id != ranked_wb[0].id:
            reasons.append(f"raw(#{ranked_raw[0].id}) != wb(#{ranked_wb[0].id})")
        if comb_scores[best_cube.id] < 0.55:
            reasons.append(f"low color match score ({comb_scores[best_cube.id]:.2f})")
        if len(cubes) >= 2:
            ok_u, r_u = ec.unambiguous(list(comb_scores.values()), margin=0.18, what="target cube")
            if not ok_u:
                reasons.extend(r_u)

    # Lighting / perceptual variation proactive check
    unusual_light, light_reasons = _check_lighting_unusual(fr_front.rgb, sc_f.robot)
    if unusual_light:
        reasons.extend(light_reasons)
    if target_color not in ("red", "green", "blue"):
        reasons.append(f"non-original target color '{target_color}'")

    # Proactive / reactive high-effort VLM verification
    vlm_used = False
    need_vlm = bool(force_vlm or reasons)
    if need_vlm and sheet is not None and len(sc_f.objects) >= 2:
        if log:
            log(f"  initial VLM verify triggered ({', '.join(reasons) or 'forced'})")
        # Independent unbiased questions (do NOT anchor on heuristic guess!)
        wrist_keys = [("wrist view", fr_wrist.rgb)] if (fr_wrist is not None and fr_wrist.rgb is not None) else []
        # 1. Identify target cube independently
        q_cube = (
            f"The robot instruction is: \"{instruction}\". "
            f"Look carefully at the objects on the table (accounting for lighting tints or shadows). "
            f"Which single numbered candidate is the {target_color} cube to be picked up? "
            f"Do NOT choose the flat circular bullseye target pad or the square-base stop button."
        )
        ans_c = sheet.ask(
            q_cube, sc_f.objects, fr_front.rgb, keys=wrist_keys,
            mark_keys=False, blends=False, crops=1, n_answers=1, tag="init_cube",
        )
        if ans_c.ok and ans_c.ids:
            vlm_used = True
            cid = ans_c.ids[0]
            ob_c = sc_f.by_id(cid)
            if ob_c is not None:
                best_cube = ob_c
                if ob_c not in cubes:
                    cubes.append(ob_c)
                if log:
                    log(f"  VLM target cube -> #{cid} ({ob_c.colour.get('name')}, xy={np.round(ob_c.xy,3)})")

        # 2. If pad or button count was unusual/missing, verify carefully without colliding roles
        if len(all_pads) != 1 or pad is None:
            # First check if there is ANY candidate distinct from best_cube and button
            other_cands = [o for o in sc_f.objects if o is not best_cube and o is not button]
            if other_cands:
                q_pad = (
                    "Which numbered candidate is the flat circular bullseye target pad lying on the table "
                    "(the placement target, NOT a cube and NOT the stop button)? "
                    "Return an empty list if the bullseye target pad is not numbered."
                )
                ans_p = sheet.ask(
                    q_pad, sc_f.objects, fr_front.rgb, keys=wrist_keys,
                    mark_keys=False, blends=False, crops=1, tag="init_pad",
                )
                if ans_p.ok and ans_p.ids and ans_p.confidence != "low":
                    ob_p = sc_f.by_id(ans_p.ids[0])
                    if ob_p is not None and ob_p is not button and ob_p is not best_cube:
                        vlm_used = True
                        pad = ob_p
                        if log:
                            log(f"  VLM target pad -> #{ob_p.id} (xy={np.round(ob_p.xy,3)})")

        if len(all_btns) != 1 or button is None:
            q_btn = (
                "Which single numbered candidate is the stop button on the table "
                "(the square housing with a round grey press cap in the middle)?"
            )
            ans_b = sheet.ask(
                q_btn, sc_f.objects, fr_front.rgb, keys=wrist_keys,
                mark_keys=False, blends=False, crops=1, n_answers=1, tag="init_btn",
            )
            if ans_b.ok and ans_b.ids:
                vlm_used = True
                ob_b = sc_f.by_id(ans_b.ids[0])
                if ob_b is not None:
                    button = ob_b
                    if log:
                        log(f"  VLM stop button -> #{ob_b.id} (xy={np.round(ob_b.xy,3)})")

    # Assemble fallbacks if any essential object is still None
    plane = sc_f.plane if sc_f.plane else (0.0, 0.0, 0.0)
    if best_cube is None and sc_f.objects:
        # Pick smallest-area tall object not equal to pad/button
        rem = [o for o in sc_f.objects if o is not pad and o is not button]
        best_cube = min(rem or sc_f.objects, key=lambda o: abs(o.area - 0.0019))

    if button is None:
        rem = [o for o in sc_f.objects if o is not pad and o is not best_cube]
        button = max(rem, key=lambda o: o.area) if rem else None

    if pad is None:
        excl = [np.asarray(o.xy) for o in (best_cube, button) if o is not None]
        vpad = _detect_pad_visual_fallback(fr_front.rgb, fr_front.depth, fr_front.extrinsic, plane, sc_f.robot, excl)
        pad_xy = vpad if vpad is not None else np.array([-0.10, 0.00])
        pad_top = 0.008
        pad_radius = 0.042
        pad_model = {"chromatic": True, "rgb": np.array([187.0, 90.0, 224.0]),
                     "std": np.array([35.0, 35.0, 35.0]), "px_count": 120, "chrom_count": 80}
    else:
        pad_xy = np.asarray(pad.xy, dtype=float)
        pad_top = float(pad.top)
        pad_radius = float(np.clip(0.25 * (pad.length + pad.width), 0.032, 0.060))
        pad_model = (_sample_pad_ring_model(fr_front.rgb, sc_f.labels, pad.id)
                     if sc_f.labels is not None else
                     {"chromatic": False, "rgb": np.array(pad.colour.get("rgb", [187, 90, 224]), dtype=float),
                      "std": np.array([35.0, 35.0, 35.0]), "px_count": 120, "chrom_count": 0})

    cube_xy = np.asarray(best_cube.xy, dtype=float) if best_cube is not None else np.array([0.0, 0.0])
    cube_top = float(best_cube.top) if best_cube is not None else 0.040
    cube_area = float(best_cube.area) if best_cube is not None else 0.0019
    if best_cube is not None and sc_f.labels is not None:
        cube_rgb = _median_object_rgb(fr_front.rgb, sc_f.labels, best_cube.id, erode=True)
    elif best_cube is not None:
        cube_rgb = np.array(best_cube.colour.get("rgb", [10, 220, 10]), dtype=float)
    else:
        cube_rgb = np.array([10.0, 220.0, 10.0])

    if button is not None:
        btn_xy = np.asarray(button.xy, dtype=float)
        btn_top = float(button.top)
        btn_half = float(np.clip(0.5 * max(button.length, button.width), 0.038, 0.068))
    else:
        btn_xy = np.array([-0.20, 0.00])
        btn_top = 0.033
        btn_half = 0.048

    distractors = []
    for o in sc_f.objects:
        if o is best_cube or o is pad or o is button:
            continue
        if o.top >= 0.018:
            d_rgb = (_median_object_rgb(fr_front.rgb, sc_f.labels, o.id, erode=True)
                     if sc_f.labels is not None else np.array(o.colour.get("rgb", [128, 128, 128]), dtype=float))
            distractors.append({
                "xy": np.asarray(o.xy, dtype=float),
                "top": float(o.top),
                "half": float(np.clip(0.5 * max(o.length, o.width), 0.022, 0.045)),
                "rgb": d_rgb,
                "colour": o.colour.get("name", "unknown"),
            })

    return SceneBinding(
        target_color=target_color,
        repeats=repeats,
        cube_xy=cube_xy,
        cube_top=cube_top,
        cube_area=cube_area,
        cube_rgb=cube_rgb,
        pad_xy=pad_xy,
        pad_top=pad_top,
        pad_radius=pad_radius,
        pad_model=pad_model,
        button_xy=btn_xy,
        button_top=btn_top,
        button_half=btn_half,
        distractors=distractors,
        table_plane=plane,
        vlm_used=vlm_used,
        vlm_reasons=reasons,
        scene_front=sc_f,
    )


# ---------------------------------------------------------------------------
# Fast 20 Hz Multi-View Target Pad & Cube Trackers
# ---------------------------------------------------------------------------

def _fit_rim_circle(pts_xy: np.ndarray, radius: float, prior_xy: np.ndarray,
                    occ_xy: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """Fit center (cx, cy) of a disk of known radius from partially occluded rim points.

    Returns (center_xy, angular_span_rad). Only uses true outer-rim points (not the inner
    cube-occlusion shadow edge) so descending over a target pad never pulls the estimate sideways.
    """
    if len(pts_xy) < 10:
        return np.median(pts_xy, axis=0), 0.0
    pts = pts_xy[:: max(1, len(pts_xy) // 250)] if len(pts_xy) > 250 else pts_xy
    med = np.median(pts, axis=0)
    c = prior_xy.copy() if np.linalg.norm(med - prior_xy) < radius * 2.2 else med.copy()

    # Measure angular coverage around current center estimate
    d0 = pts - c[None, :]
    ang0 = np.arctan2(d0[:, 1], d0[:, 0])
    bins0 = np.unique(np.floor((ang0 + math.pi) / (2 * math.pi) * 24).astype(int) % 24)
    # Largest gap in circular bins -> span = 2*pi - max_gap
    if len(bins0) >= 2:
        sb = np.sort(bins0)
        gaps = np.diff(np.concatenate([sb, [sb[0] + 24]]))
        span = 2.0 * math.pi * (1.0 - float(np.max(gaps) - 1) / 24.0)
    else:
        span = 0.0

    # If fewer than 160 deg of rim visible (heavily occluded crescent), apply one-sided containment
    # constraint only: keep c close to prior while ensuring visible pixels lie within disk radius R
    if span < 2.8:
        # Check if prior already explains visible points within R + 0.008m
        d_prior = np.linalg.norm(pts - prior_xy[None, :], axis=1)
        p90 = float(np.percentile(d_prior, 90))
        if p90 <= radius + 0.010:
            return prior_xy.copy(), span
        # Pull gently toward the furthest visible points just enough to satisfy ||p - c|| <= R
        over = pts[d_prior > radius + 0.004]
        if len(over) > 0:
            v = np.mean(over - prior_xy[None, :], axis=0)
            nv = float(np.linalg.norm(v))
            if nv > 1e-4:
                shift = min(0.025, max(0.0, p90 - radius))
                return prior_xy + v * (shift / nv), span
        return prior_xy.copy(), span

    # Well-conditioned rim (>= 160 deg visible): Gauss-Newton on outermost point per angular bin
    for _ in range(6):
        d = pts - c[None, :]
        r = np.linalg.norm(d, axis=1)
        ang = np.arctan2(d[:, 1], d[:, 0])
        bins = np.floor((ang + math.pi) / (2 * math.pi) * 24).astype(int) % 24
        rim = []
        for b in np.unique(bins):
            mb = bins == b
            j = int(np.argmax(r[mb]))
            p_far = pts[mb][j]
            # Reject points that are clearly on the inner shadow edge next to the occluding cube
            if occ_xy is not None and np.linalg.norm(p_far - occ_xy) < 0.024:
                continue
            rim.append(p_far)
        if len(rim) < 6:
            return prior_xy.copy(), span
        rim = np.array(rim)
        diff = rim - c[None, :]
        dist = np.maximum(np.linalg.norm(diff, axis=1), 1e-5)
        res = dist - radius
        J = -diff / dist[:, None]
        lam = 0.20 if len(rim) < 12 else 0.06
        H = J.T @ J + lam * np.eye(2)
        g = J.T @ res + lam * (c - prior_xy)
        step = -np.linalg.solve(H, g)
        if np.linalg.norm(step) > 0.025:
            step = step * (0.025 / np.linalg.norm(step))
        c = c + step
        if np.linalg.norm(step) < 4e-4:
            break
    if np.linalg.norm(c - prior_xy) > radius * 1.5 and np.linalg.norm(med - prior_xy) < radius * 1.5:
        return prior_xy.copy(), span
    return c, span


class TargetPadTracker:
    """20 Hz dual-view (front + wrist) target pad tracker with circular-arc / velocity prediction."""

    WS_X = (-0.46, 0.28)
    WS_Y = (-0.46, 0.46)

    def __init__(self, binding: SceneBinding):
        self.plane = binding.table_plane
        self.pad_radius = binding.pad_radius
        sc0 = binding.scene_front
        self.depth_noisy = bool(sc0 is not None and any("noisy" in str(w).lower() for w in (sc0.warnings or [])))
        self.pad_top = binding.pad_top
        self.pad_model = binding.pad_model
        self.static_xys = [binding.button_xy] + [d["xy"] for d in binding.distractors]
        self.static_r = [max(0.055, binding.button_half + 0.012)] + [
            max(0.038, d["half"] + 0.012) for d in binding.distractors
        ]

        self.xy = binding.pad_xy.copy()
        self.vel = np.zeros(2)
        self.omega = 0.0
        self.speed = 0.0
        self.ever_moved = False
        self.is_moving = False
        self.last_seen_step = 0
        self.unseen_steps = 0
        self.last_px_f = int(binding.pad_model.get("px_count", 100))
        self.last_px_w = 0
        self.history: list[tuple[int, np.ndarray, bool]] = [(0, self.xy.copy(), True)]
        self.seen_xy_min = self.xy.copy()
        self.seen_xy_max = self.xy.copy()

    def _pad_pixels_world(self, rgb, depth, ext, K, q, p, finger, is_wrist: bool):
        """Fast (< 2 ms) extraction of candidate target pad world XY points."""
        if rgb is None or depth is None or ext is None:
            return None, 0
        # 2x2 subsample both front & wrist (128x128 -> ~3mm/px, 4x faster!)
        rgb_s = rgb[::2, ::2]
        dep_s = depth[::2, ::2]
        from scipy.ndimage import median_filter, label as nd_label
        if self.depth_noisy:
            dep_s = median_filter(dep_s, size=3)
        Ks = np.array(K, dtype=float).copy() if K is not None else np.array([[128., 0., 128.], [0., 128., 128.], [0., 0., 1.]])
        Ks[0, :] *= 0.5
        Ks[1, :] *= 0.5

        world = pg.backproject(dep_s, ext, Ks)
        valid = np.isfinite(world[..., 2]) & (world[..., 0] > self.WS_X[0]) & (world[..., 0] < self.WS_X[1]) &                 (world[..., 1] > self.WS_Y[0]) & (world[..., 1] < self.WS_Y[1])
        a, bb, c = self.plane
        z_abv = world[..., 2] - (a * world[..., 0] + bb * world[..., 1] + c)

        h_lo = max(0.0032, self.pad_top - 0.006)
        h_hi = max(0.0175, self.pad_top + 0.009)
        band = valid & (z_abv >= -0.006) & (z_abv <= h_hi + 0.006)
        if band.sum() < 6:
            return None, 0

        # Exclude static button & distractor cubes before robot mask
        for sxy, sr in zip(self.static_xys, self.static_r):
            band = band & (((world[..., 0] - sxy[0]) ** 2 + (world[..., 1] - sxy[1]) ** 2) > sr ** 2)

        # Evaluate robot_mask ONLY on pixels in the low height band (~1000 px instead of 65536 px -> 30x faster!)
        if not is_wrist and band.any():
            ys_b, xs_b = np.where(band)
            pts_b = world[ys_b, xs_b]
            caps, _ = pg.robot_capsules(q, eef=p, finger=finger, margin=0.018)
            rm_b = pg._capsule_mask(pts_b, caps)
            if rm_b.any():
                band[ys_b[rm_b], xs_b[rm_b]] = False

        # Exclude pixels right next to tall non-robot objects (e.g. button/cube base edges) unless near low gripper
        from scipy.ndimage import binary_dilation
        tall_obj = valid & (z_abv > 0.023) & (z_abv < 0.070)
        if not is_wrist and tall_obj.any():
            ys_t, xs_t = np.where(tall_obj)
            caps_t, _ = pg.robot_capsules(q, eef=p, finger=finger, margin=0.020)
            rm_t = pg._capsule_mask(world[ys_t, xs_t], caps_t)
            if rm_t.any():
                tall_obj[ys_t[rm_t], xs_t[rm_t]] = False
            # Also ignore the cube itself if it is currently sitting on the pad (near p[:2] when low)
            if p[2] < 0.10:
                near_grip = ((world[..., 0] - p[0]) ** 2 + (world[..., 1] - p[1]) ** 2) < 0.055 ** 2
                tall_obj = tall_obj & (~near_grip)
            if tall_obj.any():
                geo_excl = ~binary_dilation(tall_obj, iterations=2)
            else:
                geo_excl = np.ones_like(band)
        else:
            geo_excl = np.ones_like(band)
        geo_m = band & geo_excl & (z_abv >= h_lo) & (z_abv <= h_hi)

        col_m = np.zeros_like(band)
        if self.pad_model.get("chromatic", False):
            ref = self.pad_model["rgb"]
            std = self.pad_model["std"]
            rf = rgb_s.astype(float)
            diff = np.abs(rf - ref[None, None, :])
            mx = rf.max(axis=2)
            mn = rf.min(axis=2)
            sat = (mx - mn) / np.maximum(mx, 1.0)
            col_ok = (np.linalg.norm(diff / (std[None, None, :] * 1.35 + 15.0), axis=2) < 2.2) & (sat > 0.20)
            col_m = band & col_ok

        both = geo_m & col_m
        min_px = 5 if not is_wrist else 10
        if self.pad_model.get("chromatic", False):
            if both.sum() >= min_px:
                use = both
            elif self.depth_noisy and col_m.sum() >= min_px:
                use = col_m
            else:
                return None, 0
        else:
            if geo_m.sum() >= min_px:
                use = geo_m
            else:
                return None, 0

        # Pick best compact connected component and merge sibling crescents of a split ring!
        lbl, n_cc = nd_label(use)
        if n_cc == 0:
            return None, 0
        pred = self.predict(0.05)
        comps = []
        best_idx, best_score = -1, -1e9
        for cid in range(1, n_cc + 1):
            cm = (lbl == cid)
            cnt = int(cm.sum())
            if cnt < max(3, min_px // 2):
                continue
            cpts = world[cm][:, :2]
            span_x = float(np.ptp(cpts[:, 0]))
            span_y = float(np.ptp(cpts[:, 1]))
            if max(span_x, span_y) > max(0.18, self.pad_radius * 4.0):
                continue
            med = np.median(cpts, axis=0)
            dist_p = float(np.linalg.norm(med - pred))
            comps.append((cpts, med, cnt, dist_p))
            if cnt >= min_px:
                sc = -dist_p * 6.0 + min(cnt, 250) * 0.005
                if sc > best_score:
                    best_score = sc
                    best_idx = len(comps) - 1
        if best_idx < 0:
            return None, 0
        best_med = comps[best_idx][1]
        merged = [cpts for cpts, med, cnt, _ in comps if np.linalg.norm(med - best_med) <= max(0.095, self.pad_radius * 2.4)]
        pts = np.concatenate(merged, axis=0)
        if len(pts) < min_px:
            return None, 0
        med = np.median(pts, axis=0)
        inliers = np.linalg.norm(pts - med[None, :], axis=1) <= max(0.075, self.pad_radius * 1.8)
        if inliers.sum() >= min_px:
            pts = pts[inliers]
        return pts, int(len(pts))

    def reset_motion_history(self, step: int, xy: np.ndarray | None = None):
        if xy is not None:
            self.xy = np.asarray(xy, dtype=float).copy()
        self.vel[:] = 0.0
        self.omega = 0.0
        self.speed = 0.0
        self.history = [(step, self.xy.copy(), True)]

    def update(self, o, holding_cube: bool = False) -> bool:
        """Update tracker with current StepObs. Returns True if observed this step."""
        step = int(o.step)
        dt_since = max(0.05, (step - self.last_seen_step) / 20.0)
        pred = self.predict(min(dt_since, 0.35))

        pts_f, nf = self._pad_pixels_world(
            o.rgb, o.depth, o.extrinsic, None, o.q, o.p, o.finger, is_wrist=False
        )
        pts_w, nw = self._pad_pixels_world(
            o.wrist, o.wrist_depth, o.wrist_extrinsic, o.wrist_K, o.q, o.p, o.finger, is_wrist=True
        )
        self.last_px_f, self.last_px_w = nf, nw

        # Is the gripper/cube close above the pad (causing partial center occlusion)?
        low_near = (o.p[2] < 0.115) and (np.linalg.norm(o.p[:2] - pred) < 0.095)
        n_ref_sub = max(12, int((self.pad_model.get("chrom_count") or self.pad_model.get("px_count", 100)) // 4))

        obs_xy = None
        clean = False

        if low_near:
            # Fuse BOTH front and wrist visible rim points together for maximum angular coverage!
            chunks = []
            if pts_f is not None and nf >= 5:
                chunks.append(pts_f)
            if pts_w is not None and nw >= 10:
                chunks.append(pts_w)
            if chunks:
                all_pts = np.concatenate(chunks, axis=0)
                cand, span = _fit_rim_circle(all_pts, self.pad_radius, pred, occ_xy=o.p[:2])
                obs_xy = cand
                clean = (span >= 3.8)  # >= 220 deg visible
        else:
            cand_f = np.median(pts_f, axis=0) if (pts_f is not None and nf >= 5) else None
            cand_w = np.median(pts_w, axis=0) if (pts_w is not None and nw >= 10) else None
            clean_f = (cand_f is not None) and (nf >= 0.55 * n_ref_sub)
            clean_w = (cand_w is not None) and ((not holding_cube) or o.p[2] > 0.13)
            if cand_f is not None and cand_w is not None:
                if clean_f:
                    obs_xy, clean = cand_f, True
                elif nf < 12 and nw >= 40:
                    obs_xy, clean = cand_w, clean_w
                elif np.linalg.norm(cand_f - cand_w) < 0.035:
                    obs_xy, clean = 0.5 * (cand_f + cand_w), (clean_f or clean_w)
                else:
                    obs_xy, clean = (cand_w, clean_w) if np.linalg.norm(cand_w - pred) < np.linalg.norm(cand_f - pred) else (cand_f, clean_f)
            elif cand_f is not None:
                obs_xy, clean = cand_f, clean_f
            elif cand_w is not None:
                obs_xy, clean = cand_w, clean_w

        if obs_xy is None:
            self.unseen_steps += 1
            if self.unseen_steps <= 12:
                self.xy = self.predict(0.05)
            return False

        jump = float(np.linalg.norm(obs_xy - self.xy))
        if self.unseen_steps <= 2 and jump > 0.18 and not clean:
            self.unseen_steps += 1
            return False

        if clean or self.unseen_steps >= 4 or jump > 0.08:
            self.xy = obs_xy.copy()
        elif not self.ever_moved and low_near:
            # Stationary pad under low gripper: don't let partial shadow shift it!
            self.xy = 0.15 * obs_xy + 0.85 * pred
        else:
            self.xy = 0.55 * obs_xy + 0.45 * pred

        self.last_seen_step = step
        self.unseen_steps = 0
        self.seen_xy_min = np.minimum(self.seen_xy_min, self.xy)
        self.seen_xy_max = np.maximum(self.seen_xy_max, self.xy)
        # Only feed kinematics with clean observations or substantial real motion (avoids occlusion jitter!)
        if clean or (not low_near) or jump > 0.012:
            self.history.append((step, self.xy.copy(), clean))
            if len(self.history) > 40:
                self.history = self.history[-40:]
            self._update_kinematics()
        return True

    def _update_kinematics(self):
        """Estimate (vx, vy) and turning rate omega from recent history."""
        if len(self.history) < 3:
            self.vel[:] = 0.0
            self.omega = 0.0
            self.speed = 0.0
            self.is_moving = False
            return

        # Use recent window (up to 0.40s = 8 steps) for velocity via linear regression
        t_now = self.history[-1][0]
        win = [h for h in self.history if t_now - h[0] <= 10]
        if len(win) < 3:
            win = self.history[-3:]
        ts = np.array([(h[0] - t_now) / 20.0 for h in win], dtype=float)
        xs = np.array([h[1][0] for h in win], dtype=float)
        ys = np.array([h[1][1] for h in win], dtype=float)
        if np.ptp(ts) < 0.08:
            return
        # Weighted least squares (newer samples weighted higher)
        w = np.exp(ts * 3.0)
        A = np.stack([np.ones_like(ts), ts], axis=1)
        Aw = A * w[:, None]
        try:
            vx = float(np.linalg.lstsq(Aw, xs * w, rcond=None)[0][1])
            vy = float(np.linalg.lstsq(Aw, ys * w, rcond=None)[0][1])
        except np.linalg.LinAlgError:
            return
        v_raw = np.array([vx, vy])
        spd = float(np.linalg.norm(v_raw))
        if spd > 0.45:
            v_raw = v_raw * (0.45 / spd)
            spd = 0.45
        if self.speed < 0.015:
            self.vel = v_raw
        else:
            self.vel = 0.70 * v_raw + 0.30 * self.vel
        self.speed = float(np.linalg.norm(self.vel))

        # Check displacement over last ~0.5s for is_moving
        old = [h for h in self.history if t_now - h[0] >= 8]
        if old:
            disp = float(np.linalg.norm(self.history[-1][1] - old[-1][1]))
            self.is_moving = (disp > 0.016) or (self.speed > 0.030)
            if disp > 0.025:
                self.ever_moved = True
        else:
            self.is_moving = self.speed > 0.030

        # Estimate turning rate omega over clean/recent ~0.8s window for curved/orbital motion
        w2 = [h for h in self.history if t_now - h[0] <= 18]
        if len(w2) >= 6 and self.speed > 0.035:
            pts = np.array([h[1] for h in w2])
            t2 = np.array([h[0] / 20.0 for h in w2])
            # Finite-difference velocities along segments of >= 3 steps
            vels, tv = [], []
            for i in range(len(w2) - 3):
                dt_i = t2[i + 3] - t2[i]
                if dt_i >= 0.10:
                    vi = (pts[i + 3] - pts[i]) / dt_i
                    if np.linalg.norm(vi) > 0.025:
                        vels.append(vi)
                        tv.append(0.5 * (t2[i] + t2[i + 3]))
            if len(vels) >= 3:
                angs = np.unwrap([math.atan2(v[1], v[0]) for v in vels])
                tv = np.array(tv)
                if np.ptp(tv) >= 0.15:
                    A2 = np.stack([np.ones_like(tv), tv - tv[-1]], axis=1)
                    try:
                        om = float(np.linalg.lstsq(A2, angs, rcond=None)[0][1])
                        om = float(np.clip(om, -2.5, 2.5))
                        if abs(self.omega) < 0.05:
                            self.omega = om
                        else:
                            self.omega = 0.65 * om + 0.35 * self.omega
                    except np.linalg.LinAlgError:
                        pass
        else:
            self.omega *= 0.7

    def predict(self, dt: float) -> np.ndarray:
        """Predict target pad XY `dt` seconds from now (circular-arc if curving, else linear)."""
        dt = float(np.clip(dt, 0.0, 1.25))
        if dt <= 1e-4 or self.speed < 0.015:
            return self.xy.copy()
        if abs(self.omega) > 0.15 and self.speed > 0.035:
            # Rotate chord velocity forward by half regression window (~0.10s) to get instantaneous tangent
            om = self.omega
            lag = om * 0.10
            c_l, s_l = math.cos(lag), math.sin(lag)
            vx = float(self.vel[0]) * c_l - float(self.vel[1]) * s_l
            vy = float(self.vel[0]) * s_l + float(self.vel[1]) * c_l
            th = om * dt
            dx = (vx * math.sin(th) - vy * (1.0 - math.cos(th))) / om
            dy = (vx * (1.0 - math.cos(th)) + vy * math.sin(th)) / om
            out = self.xy + np.array([dx, dy])
        else:
            out = self.xy + self.vel * dt
        # Clamp safely within reachable table bounds
        out[0] = float(np.clip(out[0], -0.37, 0.20))
        out[1] = float(np.clip(out[1], -0.37, 0.37))
        return out


class CubeTracker:
    """Fast 20 Hz + fallback full-geo target cube localization."""

    def __init__(self, binding: SceneBinding):
        self.plane = binding.table_plane
        self.target_color = binding.target_color
        self.cube_rgb = binding.cube_rgb.copy()
        self.cube_top = binding.cube_top
        self.button_xy = binding.button_xy.copy()
        self.button_r = max(0.055, binding.button_half + 0.010)
        self.distractors = binding.distractors

    def locate_fast(self, o, hint_xy: np.ndarray | None = None) -> tuple[Optional[np.ndarray], float]:
        """Locate target cube on the table using front depth + learned RGB. Returns (xy, conf)."""
        if o.rgb is None or o.depth is None or o.extrinsic is None:
            return None, 0.0
        world = pg.backproject(o.depth, o.extrinsic)
        valid = np.isfinite(world[..., 2]) & (world[..., 0] > -0.46) & (world[..., 0] < 0.28) & \
                (world[..., 1] > -0.46) & (world[..., 1] < 0.46)
        a, bb, c = self.plane
        z_abv = world[..., 2] - (a * world[..., 0] + bb * world[..., 1] + c)
        h_lo = max(0.018, self.cube_top * 0.45)
        h_hi = max(0.068, self.cube_top + 0.028)
        m = valid & (z_abv >= h_lo) & (z_abv <= h_hi)
        if m.any():
            ys_m, xs_m = np.where(m)
            caps, _ = pg.robot_capsules(o.q, eef=o.p, finger=o.finger, margin=0.018)
            rm_m = pg._capsule_mask(world[ys_m, xs_m], caps)
            if rm_m.any():
                m[ys_m[rm_m], xs_m[rm_m]] = False

        # Exclude static button & distractor cubes
        m = m & (((world[..., 0] - self.button_xy[0]) ** 2 + (world[..., 1] - self.button_xy[1]) ** 2) > self.button_r ** 2)
        for d in self.distractors:
            dr = max(0.036, d["half"] + 0.008)
            m = m & (((world[..., 0] - d["xy"][0]) ** 2 + (world[..., 1] - d["xy"][1]) ** 2) > dr ** 2)

        if m.sum() < 12:
            return None, 0.0

        # Color match against t=0 sampled target cube RGB
        rf = o.rgb[m].astype(float)
        pts = world[m][:, :2]
        cdist = np.linalg.norm(rf - self.cube_rgb[None, :], axis=1)
        col_ok = cdist < 75.0
        if col_ok.sum() < 10:
            col_ok = cdist < 115.0
        if col_ok.sum() < 8:
            # Fallback: use all remaining cube-height pixels if single cluster near hint
            if hint_xy is not None:
                near = np.linalg.norm(pts - hint_xy[None, :], axis=1) < 0.08
                if near.sum() >= 10:
                    return np.median(pts[near], axis=0), 0.5
            return None, 0.0

        cpts = pts[col_ok]
        med = np.median(cpts, axis=0)
        # Filter outliers
        inliers = np.linalg.norm(cpts - med[None, :], axis=1) < 0.055
        if inliers.sum() >= 8:
            cpts = cpts[inliers]
            med = np.median(cpts, axis=0)
        conf = float(np.clip(len(cpts) / 45.0, 0.3, 1.0))
        return med, conf

    def locate_full(self, o) -> tuple[Optional[np.ndarray], object]:
        """Full plus_geo detection fallback for target cube."""
        fr = pg.frame_from_obs(o, "front")
        sc = pg.detect(fr)
        best, best_s = None, -1.0
        for ob in sc.objects:
            if ob.top < 0.020 or ob.area > 0.0038:
                continue
            if np.linalg.norm(np.asarray(ob.xy) - self.button_xy) < self.button_r:
                continue
            if any(np.linalg.norm(np.asarray(ob.xy) - d["xy"]) < 0.036 for d in self.distractors):
                continue
            rgb_o = (_median_object_rgb(o.rgb, sc.labels, ob.id, erode=True)
                     if sc.labels is not None else np.array(ob.colour.get("rgb", [128, 128, 128]), dtype=float))
            d_rgb = float(np.linalg.norm(rgb_o - self.cube_rgb))
            s = max(0.0, 1.0 - d_rgb / 200.0) + 0.5 * color_match_score(rgb_o, self.target_color)
            if s > best_s:
                best, best_s = ob, s
        return (np.asarray(best.xy, dtype=float) if best is not None else None), sc


# ---------------------------------------------------------------------------
# Main Task Field
# ---------------------------------------------------------------------------

class PickXtimesField:
    """COMPASS2-High task field for PickXtimes (Original RoboMME & RoboMME-Plus)."""

    def __init__(self, ctx, binding: SceneBinding, sheet: asr.AnswerSheet | None = None):
        self.ctx = ctx
        self.binding = binding
        self.sheet = sheet
        self.log = ctx.log if ctx is not None else None
        self.opts = dict(ctx.opts) if (ctx is not None and ctx.opts) else {}
        self.step_limit = int(ctx.step_limit or 2500) if ctx is not None else 2500
        self.reserve_steps = int(self.opts.get("reserve_steps", 140))

        self.target_color = binding.target_color
        self.target_repeats = binding.repeats
        self.cycles_done = 0

        self.cube_xy = binding.cube_xy.copy()
        self.button_xy = binding.button_xy.copy()
        self.button_top = binding.button_top
        self.distractors = binding.distractors

        self.pad_tracker = TargetPadTracker(binding)
        self.cube_tracker = CubeTracker(binding)
        self.fc = pr.FailureCounter(reperceive_after=2, give_up_after=8, log=self.log)
        self.ladder = pr.FallbackLadder()

        # Native policy prompt color (pi0.5 was trained on red/green/blue; for unseen colors prefer color-free prompt!)
        if self.target_color in ("red", "green", "blue"):
            self._prompt_color = self.target_color
            self._pick_prompts = [
                f"pick up the {self._prompt_color} cube and place it on the target, repeating this action five times, then press the button to stop",
                f"pick up the {self._prompt_color} cube",
                f"put the {self._prompt_color} cube into the bin, then press the button to stop",
                "pick up the cube",
            ]
        else:
            self._prompt_color = self.target_color
            self._pick_prompts = [
                "pick up the cube",
                f"pick up the {self._prompt_color} cube and place it on the target, repeating this action five times, then press the button to stop",
                "pick up the green cube",
                "put the green cube into the bin, then press the button to stop",
            ]
        self._pick_prompt_idx = 0
        self._pick_prompt = self._pick_prompts[0]
        self._btn_prompt = "press the button to stop"

        # Stage machine state
        # Phases: pick -> lift -> transport_place -> release_open -> retreat_up -> verify_place -> btn_approach -> btn_press
        self.phase = "pick"
        self._phase_step = 0
        self._changed = True
        self._stage = self._build_stage()

        # Grasp & release counters
        self._grasp_steps = 0
        self._empty_close_steps = 0
        self._slip_steps = 0
        self._open_steps = 0
        self._verify_steps = 0
        self._hover_queries = 0
        self._hover_nudge_pending = False
        self._recover_lift_steps = 0
        self._place_stall_steps = 0
        self._btn_press_bottom_steps = 0
        self._btn_search_idx = 0
        self._drop_xy = None
        self._pad_seen_before_drop = None
        self._pad_was_moving_before_drop = False
        self._vlm_reverify_count = 0
        self._missed_placements = 0
        self._cycle_miss_streak = 0
        self._grasp_retries = 0
        self._z_rel = float(np.clip(binding.pad_top + 0.5 * binding.cube_top + 0.013, 0.036, 0.068))
        self._events_log = []

        # Premise monitor (tasks/premises.py)
        owner = self

        class _GraspHeldPremise(Premise):
            name = "grasp_held"
            cost = 0

            def check(self, o, step: int) -> Check:
                return owner._check_grasp_held(o)

            def resolve(self, window) -> Optional[Resolution]:
                o = window.frames[-1][1] if window.frames else None
                return owner._resolve_grasp_lost(o, window)

            def best_guess(self, window) -> Optional[Resolution]:
                return Resolution(True, value=owner.cube_xy.tolist(), how="best_guess")

        class _PadTrackedPremise(Premise):
            name = "pad_tracked"
            cost = 1

            def check(self, o, step: int) -> Check:
                return owner._check_pad_tracked(o)

            def resolve(self, window) -> Optional[Resolution]:
                o = window.frames[-1][1] if window.frames else None
                return owner._resolve_pad_lost(o, window)

            def best_guess(self, window) -> Optional[Resolution]:
                return Resolution(True, value=owner.pad_tracker.predict(0.05).tolist(), how="best_guess")

        self.monitor = PremiseMonitor(
            [_GraspHeldPremise(), _PadTrackedPremise()],
            step_limit=self.step_limit,
            reserve=self.reserve_steps,
            quiet=2,
            quiet_max=6,
            on_resolved=self._on_premise_resolved,
            log=self.log,
            trace=ctx.trace if ctx is not None else None,
        )

    def _on_premise_resolved(self, name: str, res: Resolution):
        if name == "grasp_held" and res.decided:
            self._say(f"premise grasp_held resolved ({res.how}) -> re-picking")
        elif name == "pad_tracked" and res.decided:
            self._say(f"premise pad_tracked resolved ({res.how})")

    def _say(self, msg: str):
        if self.log:
            self.log(f"  [px] {msg}")

    # ---- Fresh per-stage bumps (NEVER shared across stages!)
    def _make_bumps(self, include_button: bool = True, include_target_cube: bool = False) -> list[Bump]:
        bumps = []
        for idx, d in enumerate(self.distractors):
            r = max(0.038, d["half"] + 0.016)
            bumps.append(Bump(
                name=f"distractor_{idx}_{d['colour']}",
                centre=np.array([d["xy"][0], d["xy"][1], 0.025]),
                half=np.array([r, r, 0.055]),
                weight=1.6,
            ))
        if include_button:
            rb = max(0.058, self.binding.button_half + 0.014)
            bumps.append(Bump(
                name="stop_button",
                centre=np.array([self.button_xy[0], self.button_xy[1], 0.022]),
                half=np.array([rb, rb, 0.055]),
                weight=2.2,
            ))
        if include_target_cube:
            bumps.append(Bump(
                name="target_cube",
                centre=np.array([self.cube_xy[0], self.cube_xy[1], 0.025]),
                half=np.array([0.044, 0.044, 0.055]),
                weight=1.8,
            ))
        return bumps

    def _build_stage(self, goal_override: np.ndarray | None = None) -> Stage:
        """Construct the current field.Stage with fresh per-stage Bumps."""
        if self.phase == "pick":
            g = np.array([self.cube_xy[0], self.cube_xy[1], 0.085])
            # Policy owns grasp closure inside W_k around target cube!
            return Stage(
                name=f"pick_{self.cycles_done + 1}",
                goal=g,
                sigma=np.array([0.020, 0.020, 0.025]),
                workspace=Workspace(centre=g, radius=0.058, z_max=0.145, guard=0.15),
                bumps=self._make_bumps(include_button=True, include_target_cube=False),
                prompt=self._pick_prompt,
                gripper=1.0,
                transit_z=0.165,
                floor_z=0.014,
            )

        if self.phase == "lift":
            g = goal_override if goal_override is not None else np.array([self.cube_xy[0], self.cube_xy[1], 0.165])
            # Purely vertical upward lift from grasped pose: no tabletop bumps (avoids ok_bump deadlock when z < bump.centre.z)
            return Stage(
                name=f"lift_{self.cycles_done + 1}",
                goal=g,
                sigma=np.array([0.025, 0.025, 0.020]),
                workspace=Workspace(centre=g, radius=0.0, z_max=0.0),
                bumps=[],
                prompt=self._pick_prompt,
                gripper=-1.0,
                transit_z=0.165,
                floor_z=0.008,
            )

        if self.phase == "transport_place":
            g = goal_override if goal_override is not None else np.array([self.pad_tracker.xy[0], self.pad_tracker.xy[1], 0.145])
            return Stage(
                name=f"place_{self.cycles_done + 1}",
                goal=g,
                sigma=np.array([0.018, 0.018, 0.020]),
                workspace=Workspace(centre=g, radius=0.0, z_max=0.0),
                bumps=self._make_bumps(include_button=True, include_target_cube=False),
                prompt=self._pick_prompt,
                gripper=-1.0,
                transit_z=0.165,
                floor_z=0.032,
            )

        if self.phase == "release_open":
            g = goal_override if goal_override is not None else np.array([self.pad_tracker.xy[0], self.pad_tracker.xy[1], 0.040])
            return Stage(
                name=f"release_{self.cycles_done + 1}",
                goal=g,
                sigma=np.array([0.020, 0.020, 0.020]),
                workspace=Workspace(centre=g, radius=0.0, z_max=0.0),
                bumps=self._make_bumps(include_button=True, include_target_cube=False),
                prompt=self._pick_prompt,
                gripper=1.0,
                transit_z=0.165,
                floor_z=0.030,
            )

        if self.phase in ("retreat_up", "verify_place"):
            g = goal_override if goal_override is not None else np.array([self.cube_xy[0], self.cube_xy[1], 0.155])
            # Purely vertical upward retreat away from table: no tabletop bumps
            return Stage(
                name=f"retreat_{self.cycles_done + 1}",
                goal=g,
                sigma=np.array([0.025, 0.025, 0.020]),
                workspace=Workspace(centre=g, radius=0.0, z_max=0.0),
                bumps=[],
                prompt=self._pick_prompt,
                gripper=1.0,
                transit_z=0.165,
                floor_z=0.020,
            )

        if self.phase == "btn_approach":
            g = np.array([self.button_xy[0], self.button_xy[1], 0.155])
            return Stage(
                name="btn_approach",
                goal=g,
                sigma=np.array([0.015, 0.015, 0.020]),
                workspace=Workspace(centre=g, radius=0.0, z_max=0.0),
                bumps=self._make_bumps(include_button=False, include_target_cube=True),
                prompt=self._btn_prompt,
                gripper=-1.0,
                transit_z=0.165,
                floor_z=0.025,
            )

        # btn_press: purely vertical closed-gripper stroke directly over button_xy
        # (btn_approach already transited at z=0.155 with full cube bumps; bumps=[] prevents detour oscillation when a cube is within ~14cm)
        z_goal = max(0.026, self.button_top - 0.005)
        g = goal_override if goal_override is not None else np.array([self.button_xy[0], self.button_xy[1], z_goal])
        return Stage(
            name="btn_press",
            goal=g,
            sigma=np.array([0.012, 0.012, 0.012]),
            workspace=Workspace(centre=g, radius=0.0, z_max=0.0),
            bumps=[],
            prompt=self._btn_prompt,
            gripper=-1.0,
            transit_z=0.165,
            floor_z=0.022,
        )

    def _transition(self, new_phase: str, o=None, goal_override=None):
        self.phase = new_phase
        self._phase_step = 0
        self._grasp_steps = 0
        self._empty_close_steps = 0
        self._slip_steps = 0
        self._open_steps = 0
        self._verify_steps = 0
        self._hover_queries = 0
        self._hover_nudge_pending = False
        self._place_stall_steps = 0
        if new_phase == "pick":
            self._pick_prompt_idx = 0
            self._pick_prompt = self._pick_prompts[0]
            # On cycle 2+, gripper starts high at z=0.155 right above the cube on the pad:
            # immediately pre-position open gripper to pre-grasp z=0.085 so pi0.5 grasps cleanly in 1-2 chunks!
            if self.cycles_done >= 1:
                self._hover_nudge_pending = True
        self._stage = self._build_stage(goal_override=goal_override)
        self._changed = True

    # ---- Premise checks & resolutions
    def _check_grasp_held(self, o) -> Check:
        if self.phase not in ("lift", "transport_place"):
            return Check("OK")
        if o.p[2] > 0.075 and o.finger < 0.0085:
            self._slip_steps += 1
        else:
            self._slip_steps = 0
        if self._slip_steps >= 3:
            return Check("BROKEN", why=f"cube slipped (finger={o.finger:.4f} at z={o.p[2]:.3f})")
        return Check("OK")

    def _resolve_grasp_lost(self, o, window) -> Resolution:
        if o is None:
            return Resolution(False, how="no obs")
        self._grasp_retries += 1
        self.fc.fail("target_cube", why="cube slipped")
        xy, conf = self.cube_tracker.locate_fast(o)
        if xy is None:
            xy, _ = self.cube_tracker.locate_full(o)
        if xy is not None:
            self.cube_xy = xy
        self._maybe_vlm_reverify_cube(o, reason="cube slipped")
        self._recover_lift_steps = 8 if o.p[2] < 0.11 else 0
        self._transition("pick", o)
        return Resolution(True, value=self.cube_xy.tolist(), how="evidence:re_pick")

    def _check_pad_tracked(self, o) -> Check:
        if self.phase != "transport_place":
            return Check("OK")
        if self.pad_tracker.unseen_steps >= 18:
            return Check("BROKEN", why=f"target pad unseen for {self.pad_tracker.unseen_steps} steps")
        return Check("OK")

    def _resolve_pad_lost(self, o, window) -> Resolution:
        if o is None:
            return Resolution(False, how="no obs")
        fr_f = pg.frame_from_obs(o, "front")
        sc = pg.detect(fr_f, h_min=0.004)
        for ob in sc.objects:
            if 0.0025 <= ob.top <= 0.022 and 0.0018 <= ob.area <= 0.011:
                self.pad_tracker.reset_motion_history(o.step, np.asarray(ob.xy))
                return Resolution(True, value=list(ob.xy), how="evidence:full_geo")
        if self.sheet is not None and self._vlm_reverify_count < 3:
            self._vlm_reverify_count += 1
            ans = self.sheet.ask(
                "Which numbered candidate is the flat circular bullseye target pad on the table?",
                sc.objects, o.rgb, mark_keys=False, blends=False, crops=1, n_answers=1, tag="pad_lost",
            )
            self._sync_vlm_calls()
            if ans.ok and ans.ids:
                ob = sc.by_id(ans.ids[0])
                if ob is not None:
                    self.pad_tracker.reset_motion_history(o.step, np.asarray(ob.xy))
                    return Resolution(True, value=list(ob.xy), how=f"model:pad#{ob.id}")
        self._stage = self._build_stage(goal_override=np.array([o.p[0], o.p[1], 0.165]))
        self._changed = True
        return Resolution(False, how="lifting_to_clear_occlusion")

    def _sync_vlm_calls(self):
        if self.sheet is None or self.ctx is None:
            return
        seen = {c.get("key") for c in self.ctx.calls if isinstance(c, dict)}
        for r in self.sheet.records:
            if r.get("key") not in seen:
                self.ctx.calls.append({
                    "kind": f"vlm:{r.get('tag', 'ask')}",
                    "key": r.get("key"),
                    "wall_s": r.get("latency", 0.0),
                    "answer": r.get("out"),
                    "usage": r.get("usage", {}),
                })
                seen.add(r.get("key"))

    def _maybe_vlm_reverify_cube(self, o, reason: str):
        """After >=2 failures on the target cube, re-perceive and verify with high-effort VLM."""
        if not self.fc.needs_verify("target_cube"):
            return
        xy_full, sc = self.cube_tracker.locate_full(o)
        if xy_full is not None:
            self.cube_xy = xy_full
        if self.sheet is not None and len(sc.objects) >= 2 and self._vlm_reverify_count < 3:
            self._vlm_reverify_count += 1
            self._say(f"2+ grasp failures ({reason}): invoking high-effort VLM target cube verification")
            q = (
                f"The robot must pick up the {self.target_color} cube. "
                f"Look independently at all numbered candidates and choose the single candidate "
                f"that is the {self.target_color} cube now."
            )
            ans = self.sheet.ask(
                q, sc.objects, o.rgb, mark_keys=False, blends=False, crops=1, n_answers=1, tag="reverify_cube",
            )
            self._sync_vlm_calls()
            if ans.ok and ans.ids:
                ob = sc.by_id(ans.ids[0])
                if ob is not None:
                    self.cube_xy = np.asarray(ob.xy, dtype=float)
                    if sc.labels is not None:
                        self.cube_tracker.cube_rgb = _median_object_rgb(o.rgb, sc.labels, ob.id, erode=True)
                    self._say(f"VLM re-verified target cube -> #{ob.id} at {np.round(self.cube_xy, 3)}")
        self.fc.success("target_cube")

    # ---- Runtime hooks
    def stage(self) -> Stage:
        return self._stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def gripper(self, o, g: float) -> float:
        """Gripper safety term: keep closed during lift/transport/button; keep open during release/retreat."""
        if self.phase in ("lift", "transport_place", "btn_approach", "btn_press"):
            return -1.0
        if self.phase in ("release_open", "retreat_up", "verify_place"):
            return 1.0
        if self.phase == "pick":
            # Prevent accidental early closure high in the air (> 0.085m) or far from cube (> 0.045m)
            d_xy = float(np.linalg.norm(o.p[:2] - self.cube_xy))
            if g < 0 and (o.p[2] > 0.085 or d_xy > 0.048):
                return 1.0
        return g

    def on_decision(self, dec: dict):
        if self.phase != "pick":
            return
        start = dec.get("start") or [0.0, 0.0, 0.2]
        end = dec.get("chunk_end") or start
        # NEVER interrupt pi0.5 when it is already down near the cube or actively descending to grasp!
        if start[2] < 0.072 or end[2] < 0.055:
            self._hover_queries = 0
            return
        # Count high-altitude hover queries (even when oscillating across z_max boundary!)
        if start[2] > 0.075 and end[2] > 0.065:
            self._hover_queries += 1
            if self._hover_queries >= 2:
                self._hover_nudge_pending = True
        else:
            self._hover_queries = 0

    def forced_plan(self, o):
        """Channel-potential field motions via field.correction_path (never closes gripper to grasp!)."""
        # Open-gripper recovery lift after empty grasp or slip
        if self._recover_lift_steps > 0:
            n = min(4, self._recover_lift_steps)
            self._recover_lift_steps -= n
            g = np.array([o.p[0], o.p[1], 0.145])
            st = Stage("recover_lift", g, np.array([0.02, 0.02, 0.02]), Workspace(g, 0.0, 0.0),
                       [], self._pick_prompt, gripper=1.0, transit_z=0.165, floor_z=0.008)
            pts, _ = correction_path(st, o.p, n, max_step=0.014)
            return {"name": "field channel: open recovery lift", "points": pts, "grippers": [1.0] * len(pts)}

        # Open-gripper pre-grasp alignment nudge when pi0.5 hovers over cube without descending
        if self.phase == "pick" and self._hover_nudge_pending:
            self._hover_nudge_pending = False
            self._hover_queries = 0
            if o.p[2] > 0.068:
                if self._phase_step > 5:
                    self._pick_prompt_idx = (self._pick_prompt_idx + 1) % len(self._pick_prompts)
                    self._pick_prompt = self._pick_prompts[self._pick_prompt_idx]
                xy, conf = self.cube_tracker.locate_fast(o, hint_xy=self.cube_xy)
                if xy is not None and conf >= 0.4:
                    self.cube_xy = xy
                self._stage = self._build_stage()
                # Open-gripper pre-grasp alignment to z=0.082 squarely above cube, then hand back to pi0.5!
                g = np.array([self.cube_xy[0], self.cube_xy[1], 0.082])
                use_bumps = [] if float(np.linalg.norm(o.p[:2] - self.cube_xy)) < 0.06 else self._make_bumps(include_button=True)
                st = Stage("pregrasp_align", g, np.array([0.015, 0.015, 0.015]), Workspace(g, 0.0, 0.0),
                           use_bumps, self._pick_prompt, gripper=1.0, transit_z=0.165)
                n_st = 6 if o.p[2] > 0.12 else 4
                pts, _ = correction_path(st, o.p, n_st, max_step=0.016, budget=0.25)
                return {"name": "field channel: open pre-grasp alignment", "points": pts, "grippers": [1.0] * len(pts)}

        if self.phase == "pick":
            return None  # Grasp closure ALWAYS belongs to pi0.5!

        if self.phase == "lift":
            g = np.array([o.p[0], o.p[1], 0.168])
            self._stage = self._build_stage(goal_override=g)
            pts, _ = correction_path(self._stage, o.p, 4, max_step=0.014)
            return {"name": "field channel: vertical lift", "points": pts, "grippers": [-1.0] * len(pts)}

        if self.phase == "transport_place":
            return self._plan_transport_place(o)

        if self.phase == "release_open":
            # Hold steady while fingers open fully to 0.040m
            pts = np.repeat(o.p[None, :], 2, axis=0)
            return {"name": "field channel: release open hold", "points": pts, "grippers": [1.0, 1.0]}

        if self.phase == "retreat_up":
            g = np.array([o.p[0], o.p[1], 0.158])
            self._stage = self._build_stage(goal_override=g)
            pts, _ = correction_path(self._stage, o.p, 4, max_step=0.014)
            return {"name": "field channel: upward retreat", "points": pts, "grippers": [1.0] * len(pts)}

        if self.phase == "verify_place":
            # Brief 2-step hold at high altitude to visually verify placement & pad freeze
            g = np.array([o.p[0], o.p[1], max(0.155, o.p[2])])
            pts = np.repeat(g[None, :], 2, axis=0)
            return {"name": "field channel: post-retreat verify hold", "points": pts, "grippers": [1.0, 1.0]}

        if self.phase == "btn_approach":
            g = np.array([self.button_xy[0], self.button_xy[1], 0.155])
            self._stage = self._build_stage(goal_override=g)
            pts, _ = correction_path(self._stage, o.p, 4, max_step=0.014)
            return {"name": "field channel: approach button", "points": pts, "grippers": [-1.0] * len(pts)}

        if self.phase == "btn_press":
            # Closed-gripper vertical descent onto button cap (with micro-search if bottom reached without termination)
            offsets = [(0.0, 0.0), (0.014, 0.0), (-0.014, 0.0), (0.0, 0.014), (0.0, -0.014)]
            ox, oy = offsets[self._btn_search_idx % len(offsets)]
            z_goal = max(0.024, self.button_top - 0.007)
            if self._btn_press_bottom_steps >= 8:
                # Micro-lift and shift to next offset
                self._btn_search_idx += 1
                self._btn_press_bottom_steps = 0
                ox, oy = offsets[self._btn_search_idx % len(offsets)]
                g = np.array([self.button_xy[0] + ox, self.button_xy[1] + oy, 0.085])
                self._stage = self._build_stage(goal_override=g)
                pts, _ = correction_path(self._stage, o.p, 6, max_step=0.014)
                return {"name": "field channel: button search shift", "points": pts, "grippers": [-1.0] * len(pts)}
            g = np.array([self.button_xy[0] + ox, self.button_xy[1] + oy, z_goal])
            self._stage = self._build_stage(goal_override=g)
            pts, _ = correction_path(self._stage, o.p, 3, max_step=0.010)
            return {"name": "field channel: button descent", "points": pts, "grippers": [-1.0] * len(pts)}

        return None

    def _xy_clear_of_obstacles(self, xy: np.ndarray, margin: float = 0.0) -> bool:
        if any(np.linalg.norm(xy - d["xy"]) < (0.058 + margin) for d in self.distractors):
            return False
        if np.linalg.norm(xy - self.button_xy) < (0.076 + margin):
            return False
        return True

    def _choose_intercept(self, o) -> tuple[np.ndarray, float]:
        """Solve earliest feasible chord-intercept point (xy, tau_s) along predicted target trajectory."""
        pad_now = self.pad_tracker.xy.copy()
        spd = self.pad_tracker.speed
        if spd < 0.025:
            return pad_now, 0.0
        v_eff = 0.24  # effective closed-loop EEF XY speed at max_step=0.024
        z_need = max(0.0, o.p[2] - 0.044)
        t_z = z_need / 0.24
        best_xy = self.pad_tracker.predict(0.45)
        best_tau = 0.45
        for tau in (0.10, 0.20, 0.30, 0.40, 0.55, 0.70, 0.85, 1.00, 1.20):
            cand = self.pad_tracker.predict(tau)
            if not self._xy_clear_of_obstacles(cand):
                continue
            d_xy = float(np.linalg.norm(o.p[:2] - cand))
            t_req = max(d_xy / v_eff, t_z * 0.7)
            if t_req <= tau + 0.05:
                return cand, tau
            best_xy, best_tau = cand, tau
        # If target is faster than robot or far away, ambush a point ~0.75s ahead along its curve!
        return best_xy, best_tau

    def _plan_transport_place(self, o):
        """Chord-intercept + pre-descent ambush onto stationary OR fast-moving target pad."""
        pad_now = self.pad_tracker.xy.copy()
        spd = self.pad_tracker.speed
        d_now = float(np.linalg.norm(o.p[:2] - pad_now))
        z_rel = self._z_rel

        clear_now = self._xy_clear_of_obstacles(o.p[:2])

        if spd < 0.025:
            # Stationary / very slow target: clean transit then straight descent
            if o.p[2] > 0.10 and (d_now > 0.035 or not clear_now):
                goal = np.array([pad_now[0], pad_now[1], 0.148])
                self._stage = self._build_stage(goal_override=goal)
                pts, _ = correction_path(self._stage, o.p, 3, max_step=0.020, budget=0.30)
                return {"name": "field channel: transport transit", "points": pts, "grippers": [-1.0] * len(pts)}
            goal = np.array([pad_now[0], pad_now[1], z_rel])
            self._stage = self._build_stage(goal_override=goal)
            st_desc = Stage(self._stage.name, goal, self._stage.sigma, self._stage.workspace,
                            [] if (d_now <= 0.045 and clear_now) else self._make_bumps(include_button=True),
                            self._pick_prompt, gripper=-1.0, transit_z=0.165, floor_z=0.030)
            pts, _ = correction_path(st_desc, o.p, 2, max_step=0.018, budget=0.30)
            return {"name": "field channel: stationary descend", "points": pts, "grippers": [-1.0] * len(pts)}

        # Moving target: solve chord-intercept point and pre-descend to ambush altitude!
        p_int, tau_int = self._choose_intercept(o)
        d_int = float(np.linalg.norm(o.p[:2] - p_int))

        # Check if straight chord to p_int crosses a distractor/button
        seg_clear = clear_now and self._xy_clear_of_obstacles(p_int) and                     self._xy_clear_of_obstacles(0.5 * (o.p[:2] + p_int))

        if not seg_clear and o.p[2] > 0.095 and d_int > 0.06:
            # Stay high while clearing obstacles on the way to intercept point
            goal = np.array([p_int[0], p_int[1], 0.145])
            self._stage = self._build_stage(goal_override=goal)
            pts, _ = correction_path(self._stage, o.p, 3, max_step=0.024, budget=0.35)
            return {"name": "field channel: intercept transit", "points": pts, "grippers": [-1.0] * len(pts)}

        # Clear of obstacles! Pre-descend directly toward p_int (NEVER bounce back up to 0.148!)
        # As target gets close (< 0.08m), refine XY onto short-horizon 0.10s lead to lock onto center.
        if d_now < 0.075 and o.p[2] <= 0.065:
            xy_goal = self.pad_tracker.predict(0.08)
            z_goal = z_rel
        else:
            xy_goal = p_int
            # Smoothly descend to ambush hover z=0.044m while flying to p_int!
            z_goal = 0.044 if seg_clear else max(0.095, o.p[2] - 0.015)

        goal = np.array([xy_goal[0], xy_goal[1], z_goal])
        self._stage = self._build_stage(goal_override=goal)
        st_amb = Stage(self._stage.name, goal, self._stage.sigma, self._stage.workspace,
                       [] if (seg_clear and o.p[2] <= 0.11 and self._xy_clear_of_obstacles(xy_goal)) else self._make_bumps(include_button=True),
                       self._pick_prompt, gripper=-1.0, transit_z=0.165, floor_z=0.030)
        pts, _ = correction_path(st_amb, o.p, 2, max_step=0.024, budget=0.35)
        return {"name": "field channel: intercept ambush", "points": pts, "grippers": [-1.0] * len(pts)}

    def update(self, o) -> list[str]:
        """Per-step measured state update, tracker update, premise monitoring, and transitions."""
        ev = []
        self._phase_step += 1

        # 1. Update 20 Hz target pad tracker (skip while cube sits directly on top of frozen pad during cycle>=2 pick/low lift)
        holding = self.phase in ("lift", "transport_place")
        cube_on_pad_pick = (self.cycles_done >= 1) and (
            self.phase == "pick" or (self.phase == "lift" and o.p[2] < 0.085)
        )
        if self.phase not in ("btn_approach", "btn_press") and not cube_on_pad_pick:
            self.pad_tracker.update(o, holding_cube=holding)

        # 2. Run premise monitor
        self.monitor.update(o, o.step)

        # 3. Phase-specific measured transitions
        if self.phase == "pick":
            # Periodically refresh cube_xy while gripper is high and unobstructed
            if self._phase_step % 8 == 1 and o.p[2] > 0.12:
                xy, conf = self.cube_tracker.locate_fast(o, hint_xy=self.cube_xy)
                if xy is not None and conf >= 0.45 and np.linalg.norm(xy - self.cube_xy) > 0.012:
                    self.cube_xy = xy
                    self._stage = self._build_stage()
                    self._changed = True

            # Detect measured grasp closure by pi0.5
            d_xy = float(np.linalg.norm(o.p[:2] - self.cube_xy))
            if o.cmd_gripper < 0 and o.p[2] < 0.065 and d_xy < 0.055:
                if 0.009 <= o.finger <= 0.0345:
                    self._grasp_steps += 1
                    self._empty_close_steps = 0
                elif o.finger < 0.0085:
                    self._empty_close_steps += 1
                    self._grasp_steps = 0
            else:
                self._grasp_steps = 0
                self._empty_close_steps = 0

            if self._grasp_steps >= 2:
                ev.append(f"cycle {self.cycles_done + 1}/{self.target_repeats}: grasped cube (f={o.finger:.4f}, z={o.p[2]:.3f})")
                self.fc.success("target_cube")
                if self.cycles_done >= 1:
                    self.pad_tracker.reset_motion_history(o.step)
                self._transition("lift", o, goal_override=np.array([o.p[0], o.p[1], 0.168]))
            elif self._empty_close_steps >= 4:
                self._grasp_retries += 1
                self.fc.fail("target_cube", why="empty close")
                ev.append(f"empty close (f={o.finger:.4f}); lifting and re-localizing cube")
                xy, conf = self.cube_tracker.locate_fast(o)
                if xy is not None:
                    self.cube_xy = xy
                self._maybe_vlm_reverify_cube(o, reason="empty close")
                self._recover_lift_steps = 8
                self._transition("pick", o)
            elif self._phase_step > 125:
                # Timeout in pick: re-localize cube and nudge
                self._grasp_retries += 1
                self.fc.fail("target_cube", why="pick timeout")
                xy, _ = self.cube_tracker.locate_full(o)
                if xy is not None:
                    self.cube_xy = xy
                self._maybe_vlm_reverify_cube(o, reason="pick timeout")
                self._recover_lift_steps = 8 if o.p[2] < 0.10 else 0
                self._transition("pick", o)
                ev.append("pick timeout; re-localized cube")

        elif self.phase == "lift":
            if o.p[2] >= 0.145:
                if o.finger >= 0.009:
                    # Reset pad motion history if pad was frozen under cube so velocity starts clean!
                    if self.pad_tracker.speed < 0.015:
                        self.pad_tracker.reset_motion_history(o.step)
                    ev.append(f"lifted to z={o.p[2]:.3f} (f={o.finger:.4f}); transporting to pad {np.round(self.pad_tracker.xy,3)}")
                    self._transition("transport_place", o)
                else:
                    # Empty fingers at top of lift!
                    self._grasp_retries += 1
                    self.fc.fail("target_cube", why="empty after lift")
                    xy, _ = self.cube_tracker.locate_full(o)
                    if xy is not None:
                        self.cube_xy = xy
                    self._maybe_vlm_reverify_cube(o, reason="empty after lift")
                    self._transition("pick", o)
                    ev.append("empty after lift; returning to pick")

        elif self.phase == "transport_place":
            pad_now = self.pad_tracker.xy
            pad_next = self.pad_tracker.predict(0.06)
            d_now = float(np.linalg.norm(o.p[:2] - pad_now))
            d_next = float(np.linalg.norm(o.p[:2] - pad_next))
            d_rel = min(d_now, d_next)
            spd = self.pad_tracker.speed
            # Release right as cube center passes within 2.2cm (slow) or 2.8cm (fast) of target center
            rel_tol = 0.022 if spd < 0.08 else 0.028
            if o.p[2] <= (self._z_rel + 0.008) and d_rel <= rel_tol:
                self._drop_xy = o.p[:2].copy()
                self._pad_seen_before_drop = pad_now.copy()
                self._pad_was_moving_before_drop = self.pad_tracker.is_moving or self.pad_tracker.ever_moved
                ev.append(f"aligned over pad (d={d_now:.3f}m, z={o.p[2]:.3f}, pad_v={spd:.3f}); releasing")
                self._transition("release_open", o, goal_override=o.p.copy())
            elif self._phase_step > 140:
                # If stalled chasing a fast target, relax slightly if close, else re-lift to re-acquire
                if o.p[2] <= (self._z_rel + 0.012) and d_now <= 0.036:
                    self._drop_xy = o.p[:2].copy()
                    self._pad_seen_before_drop = pad_now.copy()
                    self._pad_was_moving_before_drop = self.pad_tracker.is_moving or self.pad_tracker.ever_moved
                    ev.append(f"relaxed release after {self._phase_step} steps (d={d_now:.3f}m)")
                    self._transition("release_open", o, goal_override=o.p.copy())
                else:
                    self._phase_step = 0
                    self._stage = self._build_stage(goal_override=np.array([o.p[0], o.p[1], 0.155]))
                    self._changed = True
                    ev.append("transport re-lifting to re-acquire moving pad")

        elif self.phase == "release_open":
            if o.finger >= 0.036:
                self._open_steps += 1
            if (self._open_steps >= 2 and self._phase_step >= 6) or self._phase_step >= 18:
                ev.append(f"released (f={o.finger:.4f}); retreating upward")
                self._transition("retreat_up", o, goal_override=np.array([o.p[0], o.p[1], 0.158]))

        elif self.phase == "retreat_up":
            if o.p[2] >= 0.142 or self._phase_step >= 24:
                ev.append(f"retreated to z={o.p[2]:.3f}; verifying placement")
                self._transition("verify_place", o, goal_override=np.array([o.p[0], o.p[1], max(0.155, o.p[2])]))

        elif self.phase == "verify_place":
            self._verify_steps += 1
            if self._verify_steps >= 4:
                # Visual post-retreat confirmation at unobstructed high altitude!
                cube_xy, c_conf = self.cube_tracker.locate_fast(o, hint_xy=self._drop_xy)
                if cube_xy is None:
                    cube_xy, _ = self.cube_tracker.locate_full(o)
                if cube_xy is not None:
                    self.cube_xy = cube_xy
                elif self._drop_xy is not None:
                    self.cube_xy = self._drop_xy.copy()

                # Check whether cube landed ON the target pad
                pad_now = self.pad_tracker.xy
                dist_cp = float(np.linalg.norm(self.cube_xy - pad_now))
                # If the pad was clearly detected (strong pixel count) FAR away from the cube (> 0.058m)
                # OR moving fast away from the cube, placement missed!
                pad_clearly_away = (
                    self.pad_tracker.unseen_steps == 0
                    and (self.pad_tracker.last_px_f >= 25 or self.pad_tracker.last_px_w >= 40)
                    and dist_cp > 0.056
                )
                # Distinguish genuine miss vs non-freezing/teleporting target pad mechanism variation:
                # if cube landed squarely where pad WAS at release (<=0.042m) and pad subsequently moved away
                # twice in a row on the same cycle, accept placement so we never infinite-loop!
                landed_on_prev_pad = (
                    self._pad_seen_before_drop is not None
                    and float(np.linalg.norm(self.cube_xy - self._pad_seen_before_drop)) <= 0.042
                )
                if pad_clearly_away and not (landed_on_prev_pad and self._cycle_miss_streak >= 1):
                    self._missed_placements += 1
                    self._cycle_miss_streak += 1
                    ev.append(
                        f"placement MISSED pad (cube={np.round(self.cube_xy,3)}, pad={np.round(pad_now,3)}, "
                        f"d={dist_cp:.3f}m); NOT incrementing cycle (stays {self.cycles_done}/{self.target_repeats})"
                    )
                    self._transition("pick", o)
                else:
                    # Keep stationary pad center locked without cube-shadow bias
                    if (not self.pad_tracker.is_moving) and self._pad_seen_before_drop is not None and dist_cp < 0.045:
                        self.pad_tracker.xy = self._pad_seen_before_drop.copy()
                    self._cycle_miss_streak = 0
                    self.cycles_done += 1
                    ev.append(
                        f"placement CONFIRMED: cycle {self.cycles_done}/{self.target_repeats} "
                        f"(cube={np.round(self.cube_xy,3)}, d_pad={dist_cp:.3f}m)"
                    )
                    if self.cycles_done >= self.target_repeats:
                        self._transition("btn_approach", o)
                    else:
                        self._transition("pick", o)

        elif self.phase == "btn_approach":
            d_b = float(np.linalg.norm(o.p[:2] - self.button_xy))
            if d_b < 0.016 and o.finger < 0.012:
                ev.append(f"above button (d={d_b:.3f}m, f={o.finger:.4f}); descending to press")
                self._btn_press_bottom_steps = 0
                self._btn_search_idx = 0
                self._transition("btn_press", o)
            elif self._phase_step > 60:
                ev.append(f"btn_approach timeout (d={d_b:.3f}m); descending to press")
                self._transition("btn_press", o)

        elif self.phase == "btn_press":
            z_goal = max(0.024, self.button_top - 0.007)
            if o.p[2] <= z_goal + 0.010:
                self._btn_press_bottom_steps += 1

        if ev:
            self._events_log.extend(ev)
        return ev

    def ledger(self) -> dict:
        self._sync_vlm_calls()
        return {
            "stage": self._stage.name,
            "phase": self.phase,
            "target_color": self.target_color,
            "cycles_done": self.cycles_done,
            "target_repeats": self.target_repeats,
            "pad_ever_moved": self.pad_tracker.ever_moved,
            "pad_speed": round(self.pad_tracker.speed, 4),
            "vlm_init_used": self.binding.vlm_used,
            "vlm_init_reasons": self.binding.vlm_reasons,
            "vlm_calls": self.sheet.calls if self.sheet else 0,
            "grasp_retries": self._grasp_retries,
            "missed_placements": self._missed_placements,
            "failures": self.fc.summary(),
            "premises": self.monitor.ledger(),
        }


# ---------------------------------------------------------------------------
# Entrypoint & TaskSpec registration
# ---------------------------------------------------------------------------

def build_plus(ctx):
    """Build PickXtimesField from PlusContext (0 starts, never reads simulator GT)."""
    o0 = ctx.episode.obs
    fr_f = pg.frame_from_obs(o0, "front")
    fr_w = pg.frame_from_obs(o0, "wrist") if (o0.wrist is not None and o0.wrist_depth is not None) else None

    opts = dict(ctx.opts or {})
    effort = str(opts.get("vlm_effort", "high"))
    max_calls = int(opts.get("max_model_calls", ctx.max_calls or 6))
    max_seconds = float(opts.get("max_model_seconds", 360))
    timeout = int(opts.get("vlm_timeout", 110))
    force_vlm = bool(opts.get("force_vlm", False))
    disable_vlm = bool(opts.get("disable_vlm", False)) or (os.environ.get("COMPASS_PICKXTIMES_NO_VLM") == "1") or (os.environ.get("COMPASS_VARIANT") == "no_vlm")

    sheet = None
    if not disable_vlm:
        sheet = asr.AnswerSheet(
            effort=effort,
            max_calls=max_calls,
            max_seconds=max_seconds,
            timeout=timeout,
            retries=1,
            cache_dir=ctx.out / "vlm_cache",
            log=ctx.log,
        )

    binding = analyze_initial_scene(
        fr_f, fr_w, ctx.instruction, sheet=sheet, log=ctx.log, force_vlm=force_vlm
    )

    if ctx.log:
        ctx.log(
            f"  [px] bound: color={binding.target_color} repeats={binding.repeats} "
            f"cube={np.round(binding.cube_xy,3)} pad={np.round(binding.pad_xy,3)}(r={binding.pad_radius:.3f}) "
            f"btn={np.round(binding.button_xy,3)} distractors={len(binding.distractors)} "
            f"vlm_used={binding.vlm_used}"
        )

    field_obj = PickXtimesField(ctx, binding, sheet=sheet)
    field_obj._sync_vlm_calls()
    return field_obj


def _make_spec():
    import sys
    if "tasks.registry" in sys.modules and hasattr(sys.modules["tasks.registry"], "TaskSpec"):
        cls = sys.modules["tasks.registry"].TaskSpec
    else:
        from types import SimpleNamespace as cls
    return cls(
    name="PickXtimes",
    build_plus="tasks.pickxtimes_plus:build_plus",
    robot="gripper",
    skill="pickxtimes",
    injector="tools.pickxtimes.inject:make",
    opts={
        "max_model_calls": 6,
        "max_model_seconds": 360,
        "vlm_effort": "high",
        "vlm_timeout": 110,
        "reserve_steps": 140,
    },
    )


SPEC = _make_spec()
