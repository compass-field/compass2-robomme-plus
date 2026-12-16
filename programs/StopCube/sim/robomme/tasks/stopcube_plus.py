"""COMPASS2-High fine skill for RoboMME-Plus StopCube (v2 — Top-5 Unseen-Test Hardened).

Architecture:
  1. Instruction parsing + proactive high-effort VLM compile at t=0 (0 control steps cost) cross-checked
     against geometry-first depth perception (plus_geo).
  2. Exact button cap top-face localization (front depth at t=0, refined by wrist depth while hovering) and
     measured target disc center/radius (immune to ring_colors and lighting variations).
  3. Connected-component height-sliced multi-cube tracker with color consistency tie-breaker, auto-switch
     off static distractors, adaptive cube-height slicing, ghost-free RGB-diff fallback, and occlusion coasting.
  4. Continuous segment-to-point visit counter with adaptive hysteresis + 2D circular-arc curvature-velocity
     arrival predictor with optimal integer-tick timing for BOTH ultra-fast (0.8+ m/s) AND slow (0.08 m/s) cubes.
  5. Empty-W_k channel-potential stages on field.py (approach_above -> descend_ready -> wait_ready -> press)
     with fresh per-stage Bumps, urgent early-visit direct press, closed-loop rim-stall lift-and-repress recovery,
     PremiseMonitor (ButtonStillThere, TargetStillThere, CubeTracked), and high-effort VLM rebuild.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import re
import time
import urllib.request
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image
from scipy import ndimage

from field import Bump, Stage, Workspace, correction_path
from tasks import answer_sheet as asr
from tasks import evidence_check as ec
from tasks import plus_geo as pg
from tasks import plus_retry as pr
from tasks.premises import BROKEN, OK, UNKNOWN, Check, Premise, PremiseMonitor, Resolution
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="StopCube",
    build_plus="tasks.stopcube_plus:build_plus",
    robot="gripper",
    skill="stopcube",
    injector="tools.stopcube.inject:make",
    opts={
        "max_model_calls": 6,
        "reserve_steps": 45,
        "vlm_effort": "high",
        "vlm_timeout": 110,
        "vlm_max_seconds": 360,
        "proactive_vlm": True,
        "press_lead_ticks": 2.0,
    },
)

# ---------------------------------------------------------------------------------------------------------
# Instruction parsing
# ---------------------------------------------------------------------------------------------------------
_ORDINAL_WORDS = {
    "first": 1, "1st": 1, "once": 1, "one": 1,
    "second": 2, "2nd": 2, "twice": 2, "two": 2,
    "third": 3, "3rd": 3, "three": 3, "thrice": 3,
    "fourth": 4, "4th": 4, "four": 4,
    "fifth": 5, "5th": 5, "five": 5,
    "sixth": 6, "6th": 6, "six": 6,
    "seventh": 7, "7th": 7, "seven": 7,
    "eighth": 8, "8th": 8, "eight": 8,
    "ninth": 9, "9th": 9, "nine": 9,
    "tenth": 10, "10th": 10, "ten": 10,
    "eleventh": 11, "11th": 11, "eleven": 11,
    "twelfth": 12, "12th": 12, "twelve": 12,
    "thirteenth": 13, "13th": 13, "thirteen": 13,
    "fourteenth": 14, "14th": 14, "fourteen": 14,
    "fifteenth": 15, "15th": 15, "fifteenth": 15, "fifteen": 15,
    "sixteenth": 16, "16th": 16, "sixteen": 16,
    "seventeenth": 17, "17th": 17, "seventeen": 17,
    "eighteenth": 18, "18th": 18, "eighteen": 18,
    "nineteenth": 19, "19th": 19, "nineteen": 19,
    "twentieth": 20, "20th": 20, "twenty": 20,
    "twenty-first": 21, "twenty first": 21, "21st": 21,
    "twenty-second": 22, "twenty second": 22, "22nd": 22,
    "twenty-third": 23, "twenty third": 23, "23rd": 23,
    "twenty-fourth": 24, "twenty fourth": 24, "24th": 24,
    "twenty-fifth": 25, "twenty fifth": 25, "25th": 25,
    "twenty-sixth": 26, "twenty sixth": 26, "26th": 26,
    "twenty-seventh": 27, "twenty seventh": 27, "27th": 27,
    "twenty-eighth": 28, "twenty eighth": 28, "28th": 28,
    "twenty-ninth": 29, "twenty ninth": 29, "29th": 29,
    "thirtieth": 30, "30th": 30, "thirty": 30,
}

_COLOR_WORDS = (
    "red", "blue", "green", "yellow", "purple", "violet", "magenta",
    "orange", "pink", "cyan", "teal", "white", "black", "grey", "gray", "brown",
)

_COLOUR_ALIASES = {
    "gray": "grey", "grey": "grey",
    "purple": "purple", "violet": "purple", "magenta": "purple",
    "cyan": "cyan", "teal": "cyan",
}


def _colour_matches(name: str, wanted: str) -> bool:
    a = _COLOUR_ALIASES.get((name or "").strip().lower(), (name or "").strip().lower())
    b = _COLOUR_ALIASES.get((wanted or "").strip().lower(), (wanted or "").strip().lower())
    return bool(a and b and (a == b or a in b or b in a))


def parse_stop_instruction(instruction: str) -> dict:
    """Parse visit count N and optional color hints from a StopCube instruction."""
    text = (instruction or "").strip().lower()
    visit_n: Optional[int] = None
    canonical = False

    m_after = re.search(
        r"after\s+(?:(?:the\s+[a-z]+\s+)|(?:it\s+))?(?:passes|reaches|visits|crosses|skipping)[^.;]*?\b(\d+|[a-z-]+)\s+(?:times?|visits?|passes)\b[^.;]*?\bnext\b",
        text,
    )
    if m_after:
        tok = m_after.group(1)
        val = int(tok) if tok.isdigit() else _ORDINAL_WORDS.get(tok)
        if val is not None and val >= 1:
            visit_n = val + 1

    if visit_n is None:
        m_std = re.search(
            r"(?:for\s+the|on\s+(?:its|the))\s+(twenty[\s-][a-z]+|[a-z0-9-]+)\s+(?:time|visit|pass|arrival)",
            text,
        )
        if m_std:
            tok = m_std.group(1).strip()
            val = int(re.sub(r"(st|nd|rd|th)$", "", tok)) if re.fullmatch(r"\d+(?:st|nd|rd|th)?", tok) else _ORDINAL_WORDS.get(tok)
            if val is not None and val >= 1:
                visit_n = val
                canonical = True

    if visit_n is None:
        m_num = re.search(r"\b(\d+)(?:st|nd|rd|th)\b", text)
        if m_num:
            visit_n = int(m_num.group(1))
    if visit_n is None:
        for w in sorted(_ORDINAL_WORDS.keys(), key=len, reverse=True):
            if re.search(rf"\b{re.escape(w)}\b", text):
                visit_n = _ORDINAL_WORDS[w]
                break
    if visit_n is None:
        m_int = re.search(r"\b(\d+)\b", text)
        if m_int:
            visit_n = int(m_int.group(1))

    def find_color(noun_pat: str) -> Optional[str]:
        m = re.search(rf"\b({'|'.join(_COLOR_WORDS)})\s+(?:[a-z]+\s+)?(?:{noun_pat})\b", text)
        return m.group(1) if m else None

    cube_col = find_color("cube|block|object|box")
    target_col = find_color("target|ring|pad|circle|goal|marker")
    button_col = find_color("button|switch")

    return {
        "visit_count": visit_n,
        "canonical": canonical and cube_col is None and target_col is None and button_col is None,
        "cube_color": cube_col,
        "target_color": target_col,
        "button_color": button_col,
        "raw": instruction,
    }


# ---------------------------------------------------------------------------------------------------------
# Geometry helpers (fast depth unprojection, cap refinement, segment distance)
# ---------------------------------------------------------------------------------------------------------
def _default_K(K: Optional[np.ndarray] = None) -> np.ndarray:
    if K is not None and np.asarray(K).shape == (3, 3):
        return np.asarray(K, dtype=float)
    try:
        import perception
        return np.asarray(perception.K_DEFAULT, dtype=float)
    except Exception:
        return np.array([[128.0, 0.0, 128.0], [0.0, 128.0, 128.0], [0.0, 0.0, 1.0]])


def unproject_depth(depth_mm: np.ndarray, extrinsic: np.ndarray, K: Optional[np.ndarray] = None,
                    x_range=(-0.48, 0.46), y_range=(-0.50, 0.50), z_range=(-0.05, 0.25)):
    """Vectorized depth unprojection to world coordinates; returns (Pw (N,3), uu (N,), vv (N,))."""
    d = np.asarray(depth_mm, dtype=float).squeeze()
    if d.ndim != 2:
        return np.zeros((0, 3)), np.zeros((0,), dtype=int), np.zeros((0,), dtype=int)
    d_m = d / 1000.0 if np.nanmax(d) > 20.0 else d
    h, w = d_m.shape
    Km = _default_K(K)
    ext = np.asarray(extrinsic, dtype=float)
    R, t = ext[:, :3], ext[:, 3]
    uu, vv = np.meshgrid(np.arange(w), np.arange(h))
    valid = np.isfinite(d_m) & (d_m > 0.03) & (d_m < 3.0)
    if not np.any(valid):
        return np.zeros((0, 3)), np.zeros((0,), dtype=int), np.zeros((0,), dtype=int)
    u_v, v_v, zc = uu[valid], vv[valid], d_m[valid]
    xc = (u_v - Km[0, 2]) * zc / Km[0, 0]
    yc = (v_v - Km[1, 2]) * zc / Km[1, 1]
    Pc = np.stack([xc, yc, zc], axis=-1)
    Pw = (Pc - t) @ R
    m = (
        (Pw[:, 0] >= x_range[0]) & (Pw[:, 0] <= x_range[1]) &
        (Pw[:, 1] >= y_range[0]) & (Pw[:, 1] <= y_range[1]) &
        (Pw[:, 2] >= z_range[0]) & (Pw[:, 2] <= z_range[1])
    )
    return Pw[m], u_v[m], v_v[m]


def measure_button_cap(Pw: np.ndarray, approx_xy: np.ndarray, table_z: float,
                       search_r: float = 0.08) -> tuple[np.ndarray, float, int]:
    """Extract the button cap top-face center and height from world points (eliminates oblique wall bias)."""
    if len(Pw) == 0:
        return np.asarray(approx_xy, dtype=float), table_z + 0.034, 0
    xy = np.asarray(approx_xy, dtype=float)
    d = np.linalg.norm(Pw[:, :2] - xy[None, :], axis=1)
    cap_pts = Pw[(d < search_r) & (Pw[:, 2] > table_z + 0.022) & (Pw[:, 2] < table_z + 0.075)]
    if len(cap_pts) < 8:
        cap_pts = Pw[(d < search_r) & (Pw[:, 2] > table_z + 0.015) & (Pw[:, 2] < table_z + 0.075)]
    if len(cap_pts) < 5:
        return xy, table_z + 0.034, len(cap_pts)
    cap_top = float(np.percentile(cap_pts[:, 2], 95))
    top_face = cap_pts[cap_pts[:, 2] >= cap_top - 0.0025]
    if len(top_face) < 4:
        top_face = cap_pts
    lo = np.percentile(top_face[:, :2], 5, axis=0)
    hi = np.percentile(top_face[:, :2], 95, axis=0)
    cap_xy = 0.5 * (lo + hi)
    return cap_xy, cap_top, len(top_face)


def find_target_masked_depth(Pw: np.ndarray, cap_xy: np.ndarray, cube_xy: Optional[np.ndarray],
                             table_z: float) -> Optional[tuple[np.ndarray, float, float]]:
    """Fallback flat-disc target finder when the target touches the button base or cube in plus_geo."""
    if len(Pw) == 0:
        return None
    # Select flat disc height slice (0.007..0.022m above table)
    m = (Pw[:, 2] > table_z + 0.007) & (Pw[:, 2] <= table_z + 0.022)
    # Exclude exact square button base (~4.6cm half-size around cap_xy)
    dx = np.abs(Pw[:, 0] - cap_xy[0])
    dy = np.abs(Pw[:, 1] - cap_xy[1])
    m &= ~((dx < 0.047) & (dy < 0.047))
    # Exclude robot base
    m &= Pw[:, 0] > -0.45
    if cube_xy is not None:
        m &= np.linalg.norm(Pw[:, :2] - cube_xy[None, :], axis=1) > 0.032
    pts = Pw[m]
    if len(pts) < 15:
        return None
    comps = extract_cube_components(pts, np.zeros(len(pts), int), np.zeros(len(pts), int), None, cell=0.006)
    if not comps:
        return None
    # Pick largest compact flat-disc component
    best = max(comps, key=lambda c: c["npts"])
    if best["npts"] < 15:
        return None
    # Estimate radius from points belonging to this component
    near = pts[np.linalg.norm(pts[:, :2] - best["xy"][None, :], axis=1) < 0.055]
    if len(near) < 15:
        return None
    lo, hi = np.percentile(near[:, :2], 3, axis=0), np.percentile(near[:, :2], 97, axis=0)
    cxy = 0.5 * (lo + hi)
    r = float(np.clip(0.25 * ((hi[0] - lo[0]) + (hi[1] - lo[1])), 0.018, 0.050))
    top = float(np.percentile(near[:, 2], 90))
    return cxy, top, r


def refine_button_cap_wrist(o, cap_xy: np.ndarray, cap_top: float) -> Optional[tuple[np.ndarray, float, int]]:
    """Refine button cap XY and top height using the top-down wrist camera while hovering over the button."""
    if getattr(o, "wrist_depth", None) is None or getattr(o, "wrist_extrinsic", None) is None:
        return None
    Pw, _, _ = unproject_depth(
        o.wrist_depth, o.wrist_extrinsic, getattr(o, "wrist_K", None),
        x_range=(cap_xy[0] - 0.08, cap_xy[0] + 0.08),
        y_range=(cap_xy[1] - 0.08, cap_xy[1] + 0.08),
        z_range=(cap_top - 0.012, cap_top + 0.015),
    )
    if len(Pw) < 25:
        return None
    d = np.linalg.norm(Pw[:, :2] - cap_xy[None, :], axis=1)
    near = Pw[(d < 0.045) & (Pw[:, 2] > cap_top - 0.005) & (Pw[:, 2] < cap_top + 0.008)]
    if len(near) < 25:
        return None
    w_top = float(np.percentile(near[:, 2], 92))
    top_face = near[near[:, 2] >= w_top - 0.0025]
    if len(top_face) < 15:
        return None
    lo = np.percentile(top_face[:, :2], 5, axis=0)
    hi = np.percentile(top_face[:, :2], 95, axis=0)
    w_xy = 0.5 * (lo + hi)
    if np.linalg.norm(w_xy - cap_xy) > 0.030:
        return None
    return w_xy, w_top, len(top_face)


def seg_point_dist(a: np.ndarray, b: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Minimum distance from point p to segment a->b, and fraction alpha in [0, 1] of closest point."""
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-12:
        return float(np.linalg.norm(p - a)), 0.0
    alpha = float(np.clip(np.dot(p - a, ab) / denom, 0.0, 1.0))
    closest = a + alpha * ab
    return float(np.linalg.norm(p - closest)), alpha


def wrap_angle(a: float) -> float:
    return float((a + math.pi) % (2.0 * math.pi) - math.pi)


# ---------------------------------------------------------------------------------------------------------
# Geometry-first initial scene classifier
# ---------------------------------------------------------------------------------------------------------
def classify_scene_geo(scene: pg.Scene, Pw: np.ndarray, inst_info: dict) -> dict:
    """Classify button, target ring, and moving cube purely from 3D geometry (color only as tie-breaker)."""
    objs = list(scene.objects)
    table_z = float(scene.plane[2]) if hasattr(scene, "plane") and len(scene.plane) >= 3 else 0.0
    if not objs:
        return {"button": None, "target": None, "cube": None, "table_z": table_z, "scores": {}}

    btn_scores = {}
    for o in objs:
        xy = np.asarray(o.xy, dtype=float)
        area_cm2 = float(o.area * 1e4)
        top = float(o.top)
        s = 0.0
        if 0.024 <= top <= 0.075:
            s += 2.0
        elif top < 0.020:
            s -= 3.0
        if 25.0 <= area_cm2 <= 125.0:
            s += 2.5
        elif area_cm2 < 22.0:
            s -= 1.5
        if len(Pw) > 0:
            d = np.linalg.norm(Pw[:, :2] - xy[None, :], axis=1)
            n_base = int(np.sum((d < 0.07) & (Pw[:, 2] > table_z + 0.008) & (Pw[:, 2] <= table_z + 0.022)))
            n_cap = int(np.sum((d < 0.06) & (Pw[:, 2] > table_z + 0.024) & (Pw[:, 2] < table_z + 0.065)))
            if n_base >= 20 and n_cap >= 15:
                s += 3.0
        if xy[0] < 0.05:
            s += 0.15
        if inst_info.get("button_color") and _colour_matches(o.colour.get("name", ""), inst_info["button_color"]):
            s += 1.5
        btn_scores[o.id] = s

    button = max(objs, key=lambda o: btn_scores[o.id])
    rem = [o for o in objs if o.id != button.id]

    tgt_scores = {}
    for o in rem:
        top = float(o.top)
        area_cm2 = float(o.area * 1e4)
        aspect = float(o.width / max(o.length, 1e-6))
        s = 0.0
        if 0.007 <= top <= 0.022:
            s += 3.5
        elif top <= 0.026:
            s += 0.5
        else:
            s -= 3.0
        if 8.0 <= area_cm2 <= 85.0:
            s += 1.5
        if aspect >= 0.72:
            s += 1.0
        if inst_info.get("target_color") and _colour_matches(o.colour.get("name", ""), inst_info["target_color"]):
            s += 1.5
        tgt_scores[o.id] = s

    target = None
    if rem:
        best_t = max(rem, key=lambda o: tgt_scores[o.id])
        if tgt_scores[best_t.id] > 0.0:
            target = best_t

    rem_cube = [o for o in rem if target is None or o.id != target.id]
    cube_scores = {}
    for o in rem_cube:
        top = float(o.top)
        area_cm2 = float(o.area * 1e4)
        aspect = float(o.width / max(o.length, 1e-6))
        s = 0.0
        if 0.018 <= top <= 0.065:
            s += 3.0
        if 7.0 <= area_cm2 <= 38.0:
            s += 2.0
        elif area_cm2 <= 60.0:
            s += 0.5
        if aspect >= 0.65:
            s += 0.5
        if inst_info.get("cube_color") and _colour_matches(o.colour.get("name", ""), inst_info["cube_color"]):
            s += 2.5
        cube_scores[o.id] = s

    cube = max(rem_cube, key=lambda o: cube_scores[o.id]) if rem_cube else None
    if target is None and cube is None and rem:
        cube = rem[0]

    return {
        "button": button,
        "target": target,
        "cube": cube,
        "table_z": table_z,
        "scores": {"button": btn_scores, "target": tgt_scores, "cube": cube_scores},
    }


# ---------------------------------------------------------------------------------------------------------
# Proactive high-effort VLM compile call (t=0, zero control steps spent)
# ---------------------------------------------------------------------------------------------------------
def _encode_png_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _make_candidate_crops(rgb: np.ndarray, objects: list) -> Image.Image:
    h, w = rgb.shape[:2]
    im = Image.fromarray(rgb)
    if not objects:
        return im.resize((128, 128))
    tile = 128
    cols = min(len(objects), 5)
    rows = (len(objects) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile, rows * (tile + 18)), (20, 20, 20))
    from PIL import ImageDraw
    draw = ImageDraw.Draw(sheet)
    for i, o in enumerate(objects):
        r, c = divmod(i, cols)
        u0, v0, u1, v1 = o.bbox
        pad = max(14, int(0.45 * max(u1 - u0, v1 - v0)))
        cu0, cv0 = max(0, int(u0) - pad), max(0, int(v0) - pad)
        cu1, cv1 = min(w, int(u1) + pad), min(h, int(v1) + pad)
        crop = im.crop((cu0, cv0, max(cu0 + 4, cu1), max(cv0 + 4, cv1))).resize((tile, tile), Image.NEAREST)
        sheet.paste(crop, (c * tile, r * (tile + 18) + 18))
        draw.text((c * tile + 4, r * (tile + 18) + 2), f"#{o.id} {o.colour['name']} z={o.top:.3f}", fill=(255, 255, 100))
    return sheet


def compile_stopcube_vlm(rgb: np.ndarray, objects: list, instruction: str, skill_dir: Optional[Path],
                         out_dir: Optional[Path], calls: list, log, effort: str = "high",
                         timeout: int = 110, max_calls: int = 6) -> Optional[dict]:
    """Run a structured high-effort VLM compile call at t=0 via COMPASS_LLM_BROKER (images sent inline)."""
    broker = os.environ.get("COMPASS_LLM_BROKER", "").strip()
    if not broker or len(calls) >= max_calls or not objects:
        return None
    model = os.environ.get("COMPILE_MODEL", "gpt-6.1-sol")
    schema_path = skill_dir / "compiled.schema.json" if skill_dir else None
    prompt_path = skill_dir / "compile_prompt.md" if skill_dir else None
    if schema_path and schema_path.exists():
        schema = json.loads(schema_path.read_text())
    else:
        schema = {
            "type": "object",
            "additionalProperties": False,
            "required": ["visit_count", "button_id", "target_id", "cube_id", "distractor_ids",
                         "cube_color_hint", "special_rule", "confident", "notes"],
            "properties": {
                "visit_count": {"type": "integer", "minimum": 1},
                "button_id": {"type": "integer"},
                "target_id": {"type": "integer"},
                "cube_id": {"type": "integer"},
                "distractor_ids": {"type": "array", "items": {"type": "integer"}},
                "cube_color_hint": {"type": ["string", "null"]},
                "special_rule": {"type": ["string", "null"]},
                "confident": {"type": "boolean"},
                "notes": {"type": "string"},
            },
        }
    base_prompt = (
        prompt_path.read_text().strip()
        if prompt_path and prompt_path.exists()
        else "Identify visit_count, button_id, target_id, cube_id, and distractor_ids from the instruction and images."
    )

    lines = [
        base_prompt,
        "",
        f"Task instruction: {instruction!r}",
        "",
        "Depth-detected candidates in front view (xy in metres, top height above table in metres, area in cm^2):",
    ]
    for o in objects:
        lines.append(
            f"  #{o.id}: xy=({o.xy[0]:+.3f}, {o.xy[1]:+.3f}), top={o.top:.3f}m, "
            f"area={o.area*1e4:.1f}cm^2, L={o.length:.3f}m, W={o.width:.3f}m, "
            f"colour={o.colour['name']} rgb={o.colour['rgb']}"
        )
    prompt_text = "\n".join(lines)

    raw_im = Image.fromarray(rgb).resize((rgb.shape[1] * 3, rgb.shape[0] * 3), Image.NEAREST)
    ov_im = pg.draw_candidates(rgb, objects, scale=3)
    crops_im = _make_candidate_crops(rgb, objects)

    images_inline = [
        {"name": "front.png", "b64": _encode_png_b64(raw_im)},
        {"name": "overlay.png", "b64": _encode_png_b64(ov_im)},
        {"name": "crops.png", "b64": _encode_png_b64(crops_im)},
    ]

    if out_dir is not None:
        cdir = Path(out_dir) / "compile_vlm"
        cdir.mkdir(parents=True, exist_ok=True)
        raw_im.save(cdir / "front.png")
        ov_im.save(cdir / "overlay.png")
        crops_im.save(cdir / "crops.png")
        (cdir / "prompt.txt").write_text(prompt_text)

    req_id = "sc_compile_" + hashlib.sha1((prompt_text + model + effort).encode()).hexdigest()[:10]
    body = {
        "id": req_id,
        "prompt": prompt_text,
        "model": model,
        "effort": effort,
        "timeout": int(timeout),
        "schema": schema,
        "images_inline": images_inline,
    }
    t0 = time.time()
    ans, usage, err = None, {}, None
    try:
        req = urllib.request.Request(
            broker.rstrip("/") + "/call",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=int(timeout) + 30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        for line in (payload.get("events") or "").splitlines():
            try:
                ev_line = json.loads(line)
                if ev_line.get("type") == "turn.completed":
                    usage = ev_line.get("usage", {}) or {}
            except Exception:
                pass
        if not usage and isinstance(payload.get("usage"), dict):
            usage = payload["usage"]
        outp = payload.get("output")
        if isinstance(outp, str) and outp.strip():
            ans = json.loads(outp)
        elif isinstance(outp, dict):
            ans = outp
        elif isinstance(payload.get("answer"), dict):
            ans = payload["answer"]
        else:
            err = payload.get("error") or f"rc={payload.get('returncode')} {(payload.get('stderr') or '')[-200:]}"
    except Exception as exc:  # noqa: BLE001
        err = repr(exc)

    wall_s = round(time.time() - t0, 1)
    rec = {"kind": "compile:stopcube_vlm", "effort": effort, "wall_s": wall_s,
           "answer": ans if ans is not None else {"error": err}, "usage": usage}
    calls.append(rec)
    if out_dir is not None:
        (Path(out_dir) / "compile_vlm" / "result.json").write_text(json.dumps(rec, indent=2))
    if log:
        log(f"vlm compile ({effort}, {wall_s}s): {json.dumps(rec['answer'])[:360]}")
    return ans


# ---------------------------------------------------------------------------------------------------------
# Fast per-tick multi-component cube tracker & curvature-velocity predictor
# ---------------------------------------------------------------------------------------------------------
def extract_cube_components(pts: np.ndarray, uu: np.ndarray, vv: np.ndarray,
                            rgb: Optional[np.ndarray], cell: float = 0.008) -> list[dict]:
    """Split height-sliced points into 2D connected components (prevents merging nearby distractor cubes)."""
    if len(pts) < 5:
        return []
    xy = pts[:, :2]
    lo = xy.min(axis=0)
    gx = np.floor((xy[:, 0] - lo[0]) / cell).astype(int)
    gy = np.floor((xy[:, 1] - lo[1]) / cell).astype(int)
    nx, ny = int(gx.max()) + 1, int(gy.max()) + 1
    if nx <= 0 or ny <= 0 or nx * ny > 100000:
        # Degenerate spread; treat as single cluster fallback
        top_z = float(np.percentile(pts[:, 2], 95))
        tp = pts[pts[:, 2] >= top_z - 0.004]
        if len(tp) < 4:
            tp = pts
        cxy = 0.5 * (np.percentile(tp[:, :2], 5, axis=0) + np.percentile(tp[:, :2], 95, axis=0))
        return [{"xy": cxy, "top": top_z, "npts": len(pts), "rgb": None}]

    grid = np.zeros((nx, ny), dtype=np.uint8)
    grid[gx, gy] = 1
    lab, n_comp = ndimage.label(grid, structure=np.ones((3, 3), dtype=int))
    pt_lab = lab[gx, gy]

    comps = []
    for cid in range(1, n_comp + 1):
        m = pt_lab == cid
        n = int(np.sum(m))
        if n < 5:
            continue
        c_pts = pts[m]
        top_z = float(np.percentile(c_pts[:, 2], 95))
        tp_m = c_pts[:, 2] >= top_z - 0.004
        tp = c_pts[tp_m] if int(np.sum(tp_m)) >= 4 else c_pts
        p_lo = np.percentile(tp[:, :2], 5, axis=0)
        p_hi = np.percentile(tp[:, :2], 95, axis=0)
        cxy = 0.5 * (p_lo + p_hi)
        span = float(np.max(p_hi - p_lo))
        if span > 0.14:
            # Too wide to be a single cube (e.g. accidental table/wall artifact)
            continue
        col = None
        if rgb is not None and len(uu) == len(pts):
            cu, cv = uu[m], vv[m]
            if int(np.sum(tp_m)) >= 4:
                cu, cv = cu[tp_m], cv[tp_m]
            col = np.median(rgb[cv, cu].astype(float), axis=0)
        comps.append({"xy": cxy, "top": top_z, "npts": n, "rgb": col})
    return comps


class CubeTracker:
    """Connected-component height-sliced moving-cube tracker with color consistency, static-distractor
    auto-switch, ghost-free RGB-diff fallback, occlusion coasting, and circular-arc prediction."""

    def __init__(self, init_xy: np.ndarray, cube_top: float, tgt_top: float, table_z: float,
                 btn_xy: np.ndarray, bg_rgb: np.ndarray, cube_rgb_hint: Optional[np.ndarray] = None,
                 strict_color: bool = False):
        self.init_xy = np.asarray(init_xy, dtype=float).copy()
        self.xy = self.init_xy.copy()
        self.vel = np.zeros(2, dtype=float)
        self.omega = 0.0
        self.speed = 0.0
        self.accel = 0.0
        self.cube_top = float(cube_top)
        self.tgt_top = float(tgt_top)
        self.table_z = float(table_z)
        self.btn_xy = np.asarray(btn_xy, dtype=float).copy()
        self.bg_rgb = bg_rgb.astype(np.float32).copy()
        self._bg_samples: list[np.ndarray] = [self.bg_rgb.copy()]
        self._bg_clean = False
        self.cube_rgb = None if cube_rgb_hint is None else np.asarray(cube_rgb_hint, dtype=float)
        self.strict_color = bool(strict_color)

        self.hist: list[tuple[int, np.ndarray, bool]] = [(0, self.xy.copy(), True)]
        self.unseen_streak = 0
        self.total_unseen = 0
        self.fallback_rgb_hits = 0
        self.last_seen_step = 0
        self.last_npts = 0
        self.last_source = "init"
        self.max_disp_from_init = 0.0
        self.switched_from_static = False
        self._other_init_xys: list[np.ndarray] = []

    def _predict_one(self) -> np.ndarray:
        if self.speed < 0.001:
            return self.xy.copy()
        th = math.atan2(self.vel[1], self.vel[0]) + self.omega
        return self.xy + self.speed * np.array([math.cos(th), math.sin(th)])

    def _match_component(self, comps: list[dict], pred_xy: np.ndarray, gate: float) -> Optional[dict]:
        best, best_cost = None, 1e9
        for c in comps:
            dist = float(np.linalg.norm(c["xy"] - pred_xy))
            if dist > gate:
                continue
            col_pen = 0.0
            if self.cube_rgb is not None and c["rgb"] is not None:
                # Soft color consistency tie-breaker (up to ~2.5 cm equivalent cost)
                rgb_diff = float(np.mean(np.abs(c["rgb"] - self.cube_rgb)))
                col_pen = min(0.025, 0.00025 * rgb_diff)
            cost = dist + col_pen
            if cost < best_cost:
                best, best_cost = c, cost
        return best

    def _rgb_diff_fallback(self, o, pred_xy: np.ndarray, gate: float) -> Optional[np.ndarray]:
        """Fallback when depth slice has <5 points: RGB difference against ghost-free bg projected to cube_top."""
        if o.rgb is None or o.extrinsic is None:
            return None
        diff = np.mean(np.abs(o.rgb.astype(np.float32) - self.bg_rgb), axis=-1)
        h, w = diff.shape
        Km = _default_K(None)
        ext = np.asarray(o.extrinsic, dtype=float)
        R, t = ext[:, :3], ext[:, 3]
        pc = R @ np.array([pred_xy[0], pred_xy[1], self.cube_top]) + t
        if pc[2] <= 0.05:
            return None
        uc = Km[0, 0] * pc[0] / pc[2] + Km[0, 2]
        vc = Km[1, 1] * pc[1] / pc[2] + Km[1, 2]
        rad_px = int(max(18, min(65, gate * Km[0, 0] / pc[2] + 14)))
        u0, u1 = max(0, int(uc) - rad_px), min(w, int(uc) + rad_px + 1)
        v0, v1 = max(0, int(vc) - rad_px), min(h, int(vc) + rad_px + 1)
        patch = diff[v0:v1, u0:u1]
        if patch.size == 0:
            return None
        mask = patch > 22.0
        if np.sum(mask) < 12:
            return None
        vs, us = np.nonzero(mask)
        us = us + u0
        vs = vs + v0
        ray_c = np.stack([(us - Km[0, 2]) / Km[0, 0], (vs - Km[1, 2]) / Km[1, 1], np.ones_like(us, dtype=float)], axis=-1)
        cam_w = -R.T @ t
        ray_w = ray_c @ R
        valid = np.abs(ray_w[:, 2]) > 1e-4
        if not np.any(valid):
            return None
        s = (self.cube_top - cam_w[2]) / ray_w[valid, 2]
        valid2 = s > 0.05
        if not np.any(valid2):
            return None
        Pw = cam_w[None, :] + s[valid2, None] * ray_w[valid][valid2]
        m = np.linalg.norm(Pw[:, :2] - self.btn_xy[None, :], axis=1) > 0.042
        if o.p[2] < 0.16:
            m &= np.linalg.norm(Pw[:, :2] - o.p[:2][None, :], axis=1) > 0.065
        Pw = Pw[m]
        if len(Pw) < 10:
            return None
        cxy = np.median(Pw[:, :2], axis=0)
        if np.linalg.norm(cxy - pred_xy) > gate * 1.4:
            return None
        return cxy

    def update(self, o, step: int, btn_xy: Optional[np.ndarray] = None,
               tgt_top: Optional[float] = None) -> tuple[np.ndarray, bool]:
        if btn_xy is not None:
            self.btn_xy = np.asarray(btn_xy, dtype=float).copy()
        if tgt_top is not None:
            self.tgt_top = float(tgt_top)

        # Build ghost-free median background once cube has moved away from init_xy
        if not self._bg_clean and o.rgb is not None and step in (7, 14):
            self._bg_samples.append(o.rgb.astype(np.float32).copy())
            if len(self._bg_samples) >= 3:
                self.bg_rgb = np.median(np.stack(self._bg_samples, axis=0), axis=0).astype(np.float32)
                self._bg_clean = True

        pred = self._predict_one()
        gate = min(0.18, max(0.060, 2.3 * self.speed + 0.040 + 0.015 * self.unseen_streak))

        # Adaptive height slice: handles shorter cubes (~2.2cm) and thicker targets (~1.8cm) cleanly
        z_lo = min(
            self.cube_top - 0.005,
            max(self.table_z + 0.011, self.tgt_top + 0.35 * max(0.006, self.cube_top - self.tgt_top)),
        )
        z_hi = max(self.cube_top + 0.025, self.table_z + 0.065)
        Pw, uu, vv = unproject_depth(o.depth, o.extrinsic, z_range=(z_lo, z_hi))

        found_xy = None
        found_rgb = None
        source = "none"
        npts = 0
        comps: list[dict] = []

        if len(Pw) >= 5:
            m = np.linalg.norm(Pw[:, :2] - self.btn_xy[None, :], axis=1) > 0.042
            if o.p[2] < 0.14:
                m &= np.linalg.norm(Pw[:, :2] - o.p[:2][None, :], axis=1) > 0.045
            m &= Pw[:, 0] > -0.45
            comps = extract_cube_components(Pw[m], uu[m], vv[m], o.rgb)

            # Record other cubes at step 1 to detect if our bound cube is a static distractor
            if step == 1 and len(comps) > 1:
                self._other_init_xys = [c["xy"].copy() for c in comps if np.linalg.norm(c["xy"] - self.init_xy) > 0.04]

            matched = self._match_component(comps, pred, gate)
            if matched is not None:
                found_xy = matched["xy"]
                found_rgb = matched["rgb"]
                npts = matched["npts"]
                self.cube_top = 0.85 * self.cube_top + 0.15 * matched["top"]
                source = "depth"
            elif comps and (step <= 2 or self.unseen_streak >= 5):
                # Unbounded global re-acquisition only at initial lock or after sustained loss (>=5 ticks),
                # never snapping to a static distractor during a brief 1-4 tick occlusion!
                matched_g = self._match_component(comps, pred, 2.0)
                if matched_g is not None:
                    found_xy = matched_g["xy"]
                    found_rgb = matched_g["rgb"]
                    npts = matched_g["npts"]
                    source = "depth_reacq"

        # Auto-switch off a static distractor cube if another cube is clearly moving (and color wasn't strictly specified)
        if (
            step == 8
            and not self.strict_color
            and not self.switched_from_static
            and self.max_disp_from_init < 0.015
            and len(comps) >= 2
        ):
            movers = []
            for c in comps:
                if np.linalg.norm(c["xy"] - self.init_xy) < 0.03:
                    continue
                if self._other_init_xys:
                    d_moved = min(float(np.linalg.norm(c["xy"] - ox)) for ox in self._other_init_xys)
                    if d_moved > 0.025:
                        movers.append((d_moved, c))
            if movers:
                _, best_m = max(movers, key=lambda x: x[0])
                found_xy = best_m["xy"]
                found_rgb = best_m["rgb"]
                self.cube_rgb = found_rgb
                self.switched_from_static = True
                source = "auto_switch_mover"

        if found_xy is None:
            rgb_xy = self._rgb_diff_fallback(o, pred, gate)
            if rgb_xy is not None:
                found_xy = rgb_xy
                source = "rgb_diff"
                self.fallback_rgb_hits += 1

        if found_xy is not None:
            dt = max(1, step - self.last_seen_step)
            new_vel = (found_xy - self.xy) / dt
            new_speed = float(np.linalg.norm(new_vel))
            if source == "auto_switch_mover":
                self.vel = np.zeros(2)
                self.speed = 0.0
                self.omega = 0.0
                self.accel = 0.0
            elif self.speed > 0.002 and new_speed > 0.002 and dt <= 3:
                dth = wrap_angle(math.atan2(new_vel[1], new_vel[0]) - math.atan2(self.vel[1], self.vel[0])) / dt
                dth = float(np.clip(dth, -0.60, 0.60))
                self.omega = 0.60 * dth + 0.40 * self.omega
                self.accel = float(np.clip((new_speed - self.speed) / dt, -0.004, 0.004))
                self.vel = new_vel
                self.speed = new_speed
            else:
                self.omega *= 0.5
                self.accel = 0.0
                self.vel = new_vel
                self.speed = new_speed
            self.xy = found_xy
            if found_rgb is not None:
                self.cube_rgb = found_rgb if self.cube_rgb is None else (0.85 * self.cube_rgb + 0.15 * found_rgb)
            self.max_disp_from_init = max(self.max_disp_from_init, float(np.linalg.norm(self.xy - self.init_xy)))
            self.unseen_streak = 0
            self.last_seen_step = step
            self.last_npts = npts
            self.last_source = source
            self.hist.append((step, self.xy.copy(), True))
            return self.xy.copy(), True

        self.unseen_streak += 1
        self.total_unseen += 1
        self.last_npts = 0
        self.last_source = "coast"
        self.xy = pred
        if self.speed > 0.001:
            th = math.atan2(self.vel[1], self.vel[0]) + self.omega
            self.vel = self.speed * np.array([math.cos(th), math.sin(th)])
        self.hist.append((step, self.xy.copy(), False))
        return self.xy.copy(), False

    def predict_trajectory(self, horizon: float = 8.0, du: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
        """Roll forward 2D constant-curvature + damped-acceleration trajectory from current state."""
        steps = np.arange(0.0, horizon + 1e-6, du)
        pts = np.zeros((len(steps), 2), dtype=float)
        p = self.xy.copy()
        s = self.speed
        th = math.atan2(self.vel[1], self.vel[0]) if s > 1e-5 else 0.0
        omega = self.omega
        accel = self.accel
        seen_pts = [xy for _, xy, ok in self.hist[-5:] if ok]
        if len(seen_pts) >= 3:
            v1 = seen_pts[-2] - seen_pts[-3]
            v2 = seen_pts[-1] - seen_pts[-2]
            s1, s2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
            if s1 > 0.002 and s2 > 0.002:
                dth_last = float(np.clip(wrap_angle(math.atan2(v2[1], v2[0]) - math.atan2(v1[1], v1[0])), -0.60, 0.60))
                if len(seen_pts) >= 4:
                    v0 = seen_pts[-3] - seen_pts[-4]
                    s0 = float(np.linalg.norm(v0))
                    if s0 > 0.002:
                        dth_prev = float(np.clip(wrap_angle(math.atan2(v1[1], v1[0]) - math.atan2(v0[1], v0[0])), -0.60, 0.60))
                        omega = 0.65 * dth_last + 0.35 * dth_prev
                    else:
                        omega = dth_last
                else:
                    omega = dth_last
                accel = float(np.clip(s2 - s1, -0.004, 0.004))
                s = s2
                th = math.atan2(v2[1], v2[0])

        s_lo, s_hi = max(0.001, 0.30 * s), max(0.005, 1.75 * s)
        pts[0] = p
        for i in range(1, len(steps)):
            th_mid = th + 0.5 * omega * du
            s_mid = float(np.clip(s + 0.25 * accel * du, s_lo, s_hi))
            p = p + s_mid * np.array([math.cos(th_mid), math.sin(th_mid)]) * du
            th += omega * du
            s = float(np.clip(s + 0.5 * accel * du, s_lo, s_hi))
            accel *= 0.92
            pts[i] = p
        return steps, pts


# ---------------------------------------------------------------------------------------------------------
# Visit Counter + Optimal-Tick Trigger Controller
# ---------------------------------------------------------------------------------------------------------
class VisitController:
    """Counts target visits from t=0 with hysteresis & segment-distance, and triggers on optimal tick."""

    def __init__(self, target_n: int, tgt_xy: np.ndarray, tgt_radius: float,
                 press_lead_ticks: float = 2.0):
        self.target_n = max(1, int(target_n))
        self.tgt_xy = np.asarray(tgt_xy, dtype=float).copy()
        self.tgt_radius = float(tgt_radius)
        self.press_lead_ticks = float(press_lead_ticks)
        self._update_thresholds()

        self.visits: list[dict] = []
        self.in_target = False
        self.last_visit_step = -100
        self.prev_xy: Optional[np.ndarray] = None
        self.started_on_target = False

    def _update_thresholds(self):
        self.d_enter = float(np.clip(self.tgt_radius + 0.004, 0.020, 0.038))
        self.d_exit = float(max(self.d_enter + 0.016, 0.050))
        self.d_trigger = float(min(self.d_enter, max(0.019, self.tgt_radius + 0.001)))

    def set_target(self, tgt_xy: np.ndarray, tgt_radius: Optional[float] = None):
        self.tgt_xy = np.asarray(tgt_xy, dtype=float).copy()
        if tgt_radius is not None:
            self.tgt_radius = float(tgt_radius)
        self._update_thresholds()

    def update(self, step: int, cube_xy: np.ndarray) -> Optional[dict]:
        cur = np.asarray(cube_xy, dtype=float)
        d_now = float(np.linalg.norm(cur - self.tgt_xy))
        if self.prev_xy is None:
            self.prev_xy = cur.copy()
            if d_now <= self.d_enter:
                self.started_on_target = True
                self.in_target = True
            return None

        d_seg, alpha = seg_point_dist(self.prev_xy, cur, self.tgt_xy)
        self.prev_xy = cur.copy()
        event = None

        if self.in_target:
            if self.visits and d_seg < self.visits[-1]["min_d"]:
                self.visits[-1]["min_d"] = round(d_seg, 4)
                self.visits[-1]["min_t"] = round((step - 1) + alpha, 2)
            if d_now >= self.d_exit:
                self.in_target = False
        else:
            if d_seg <= self.d_enter and (step - self.last_visit_step) >= 5:
                self.in_target = True
                self.last_visit_step = step
                event = {
                    "visit": len(self.visits) + 1,
                    "enter_step": step,
                    "min_t": round((step - 1) + alpha, 2),
                    "min_d": round(d_seg, 4),
                }
                self.visits.append(event)
                if d_now >= self.d_exit:
                    self.in_target = False
        return event

    @property
    def armed(self) -> bool:
        """True when N-1 visits have completed and exited, and we are waiting for visit N."""
        return len(self.visits) == self.target_n - 1 and not self.in_target

    @property
    def on_nth_visit(self) -> bool:
        """True when cube has just entered the N-th visit zone and has not yet exited."""
        return len(self.visits) == self.target_n and self.in_target

    def should_press(self, tracker: CubeTracker, lead_ticks: Optional[float] = None) -> tuple[bool, dict]:
        """Optimal-tick press decision for both ultra-fast (0.8+ m/s) and slow (0.08 m/s) cubes."""
        tau = self.press_lead_ticks if lead_ticks is None else float(lead_ticks)
        cur_d = float(np.linalg.norm(tracker.xy - self.tgt_xy))
        if not (self.armed or self.on_nth_visit):
            return False, {"armed": False, "visits": len(self.visits), "in_target": self.in_target}

        horizon = max(tau + 5.0, 10.0)
        du = 0.2
        us, pts = tracker.predict_trajectory(horizon=horizon, du=du)
        dists = np.linalg.norm(pts - self.tgt_xy[None, :], axis=1)
        idx = int(np.argmin(dists))
        u_best = float(us[idx])
        d_best = float(dists[idx])

        err_now = float(np.interp(tau, us, dists))
        err_wait1 = float(np.interp(tau + 1.0, us, dists))
        info = {
            "u_best": round(u_best, 2), "d_best": round(d_best, 4),
            "err_now": round(err_now, 4), "err_wait1": round(err_wait1, 4),
            "cur_d": round(cur_d, 4), "tau": round(tau, 2), "d_trig": round(self.d_trigger, 4),
        }

        # When already inside the N-th visit zone: wait if slow cube is still converging toward center
        # (u_best > tau + 0.45 and waiting 1 tick significantly improves accuracy), else fire immediately!
        if self.on_nth_visit or cur_d <= self.d_enter:
            if u_best <= tau + 0.45 or err_now <= err_wait1 + 0.0015 or tracker.speed < 0.0015:
                info["why"] = "in_nth_visit_optimal" if self.on_nth_visit else "in_target_optimal"
                return True, info
            info["why"] = "in_nth_visit_waiting_center"
            return False, info

        if d_best <= self.d_trigger and u_best <= tau + 1.15:
            if u_best <= tau + 0.15 or err_now <= err_wait1:
                info["why"] = "predicted_optimal_tick"
                return True, info
        return False, info


# ---------------------------------------------------------------------------------------------------------
# Premises (ButtonStillThere, TargetStillThere, CubeTracked)
# ---------------------------------------------------------------------------------------------------------
class ButtonStillThere(Premise):
    name = "button_still_there"
    cost = 0
    stale_after = None

    def __init__(self, field_ref):
        self.f = field_ref

    def check(self, o, step):
        if np.linalg.norm(o.p[:2] - self.f.cap_xy) < 0.085 and o.p[2] < 0.16:
            return Check(UNKNOWN, "gripper over button")
        if step % 3 != 0:
            return Check(OK)
        Pw, _, _ = unproject_depth(o.depth, o.extrinsic, z_range=(self.f.table_z + 0.020, self.f.table_z + 0.075))
        cap_xy, cap_top, npts = measure_button_cap(Pw, self.f.cap_xy, self.f.table_z, search_r=0.065)
        if npts < 6:
            return Check(BROKEN, f"button cap unseen near {self.f.cap_xy.round(3).tolist()}")
        if np.linalg.norm(cap_xy - self.f.cap_xy) > 0.030:
            return Check(BROKEN, f"button shifted to {cap_xy.round(3).tolist()}")
        return Check(OK)

    def resolve(self, window):
        if not window.frames:
            return None
        _, o = window.frames[-1]
        sc = pg.detect(pg.frame_from_obs(o, "front"))
        Pw, _, _ = unproject_depth(o.depth, o.extrinsic, z_range=(self.f.table_z + 0.005, self.f.table_z + 0.08))
        cls = classify_scene_geo(sc, Pw, self.f.inst_info)
        if cls["button"] is not None:
            cxy, ctop, npts = measure_button_cap(Pw, np.asarray(cls["button"].xy), self.f.table_z)
            if npts >= 6:
                return Resolution(True, {"cap_xy": cxy.tolist(), "cap_top": ctop}, "geo_redetect")
        return None

    def best_guess(self, window):
        return Resolution(True, {"cap_xy": self.f.cap_xy.tolist(), "cap_top": self.f.cap_top}, "best_guess:keep")


class TargetStillThere(Premise):
    name = "target_still_there"
    cost = 1
    stale_after = None

    def __init__(self, field_ref):
        self.f = field_ref

    def check(self, o, step):
        if self.f.target_missing:
            if np.linalg.norm(self.f.tracker.xy - self.f.cube0_xy) > 0.065:
                return Check(BROKEN, "target uncovered after t=0 merge")
            return Check(UNKNOWN, "waiting for cube to uncover target")
        if np.linalg.norm(self.f.tracker.xy - self.f.tgt_xy) < 0.075:
            return Check(UNKNOWN, "cube near target")
        if step % 5 != 0:
            return Check(OK)
        Pw, _, _ = unproject_depth(o.depth, o.extrinsic, z_range=(self.f.table_z + 0.008, self.f.table_z + 0.022))
        if len(Pw) == 0:
            return Check(UNKNOWN, "no low points")
        d = np.linalg.norm(Pw[:, :2] - self.f.tgt_xy[None, :], axis=1)
        n_core = int(np.sum(d < min(0.020, max(0.014, self.f.tgt_radius * 0.65))))
        if n_core < 8:
            return Check(BROKEN, f"target core missing at {self.f.tgt_xy.round(3).tolist()} (n_core={n_core})")
        near = Pw[d < self.f.tgt_radius + 0.025]
        if len(near) >= 12:
            cxy = np.median(near[:, :2], axis=0)
            if np.linalg.norm(cxy - self.f.tgt_xy) > 0.018:
                return Check(BROKEN, f"target shifted to {cxy.round(3).tolist()}")
        return Check(OK)

    def resolve(self, window):
        if not window.frames:
            return None
        _, o = window.frames[-1]
        sc = pg.detect(pg.frame_from_obs(o, "front"))
        cands = [
            ob for ob in sc.objects
            if 0.007 <= ob.top <= 0.023
            and np.linalg.norm(np.asarray(ob.xy) - self.f.cap_xy) > 0.08
            and np.linalg.norm(np.asarray(ob.xy) - self.f.tracker.xy) > 0.05
        ]
        if len(cands) == 1:
            ob = cands[0]
            r = float(np.sqrt(max(ob.area, 1e-4) / math.pi))
            return Resolution(True, {"tgt_xy": list(ob.xy), "tgt_top": float(ob.top), "tgt_radius": r}, "geo_redetect")
        Pw, _, _ = unproject_depth(o.depth, o.extrinsic, z_range=(self.f.table_z + 0.005, self.f.table_z + 0.03))
        fb = find_target_masked_depth(Pw, self.f.cap_xy, self.f.tracker.xy, self.f.table_z)
        if fb is not None:
            cxy, ctop, cr = fb
            return Resolution(True, {"tgt_xy": cxy.tolist(), "tgt_top": ctop, "tgt_radius": cr}, "geo_masked_disc")
        return None

    def best_guess(self, window):
        return Resolution(
            True,
            {"tgt_xy": self.f.tgt_xy.tolist(), "tgt_top": self.f.tgt_top, "tgt_radius": self.f.tgt_radius},
            "best_guess:keep",
        )


class CubeTracked(Premise):
    name = "cube_tracked"
    cost = 2
    stale_after = 12

    def __init__(self, field_ref):
        self.f = field_ref

    def check(self, o, step):
        if self.f.pressed:
            return Check(OK)
        if self.f.tracker.unseen_streak == 0:
            return Check(OK)
        return Check(UNKNOWN, f"cube unseen for {self.f.tracker.unseen_streak} ticks")

    def resolve(self, window):
        if not window.frames:
            return None
        _, o = window.frames[-1]
        sc = pg.detect(pg.frame_from_obs(o, "front"))
        cands = [
            ob for ob in sc.objects
            if ob.top >= 0.018
            and np.linalg.norm(np.asarray(ob.xy) - self.f.cap_xy) > 0.085
            and np.linalg.norm(np.asarray(ob.xy) - self.f.tgt_xy) > 0.01
        ]
        if len(cands) == 1:
            return Resolution(True, {"cube_xy": list(cands[0].xy)}, "geo_reacquire")
        return None

    def best_guess(self, window):
        return Resolution(True, {"cube_xy": self.f.tracker.xy.tolist()}, "best_guess:coast")


# ---------------------------------------------------------------------------------------------------------
# StopCube Task Field
# ---------------------------------------------------------------------------------------------------------
class StopCubeField:
    """Empty-W_k channel-potential field for StopCube with exact timing and closed-loop button press."""

    def __init__(self, ctx, target_n: int, cap_xy: np.ndarray, cap_top: float,
                 tgt_xy: np.ndarray, tgt_top: float, tgt_radius: float,
                 cube_xy: np.ndarray, cube_top: float, table_z: float,
                 bg_rgb: np.ndarray, inst_info: dict, cube_rgb_hint: Optional[np.ndarray] = None,
                 target_missing: bool = False, vlm_summary: Optional[dict] = None,
                 ladder: Optional[pr.FallbackLadder] = None):
        self.ctx = ctx
        self.log = ctx.log
        self.opts = ctx.opts
        self.inst_info = inst_info
        self.vlm_summary = vlm_summary or {}
        self.ladder = ladder or pr.FallbackLadder(log=ctx.log)

        self.target_n = int(target_n)
        self.table_z = float(table_z)
        self.cap_xy = np.asarray(cap_xy, dtype=float).copy()
        self.cap_top = float(cap_top)
        self.tgt_xy = np.asarray(tgt_xy, dtype=float).copy()
        self.tgt_top = float(tgt_top)
        self.tgt_radius = float(tgt_radius)
        self.cube0_xy = np.asarray(cube_xy, dtype=float).copy()
        self.target_missing = bool(target_missing)

        self.hover_offset = float(self.opts.get("hover_offset", 0.024))
        self.press_lead_ticks = float(self.opts.get("press_lead_ticks", 2.0))
        self.approach_step = float(self.opts.get("approach_step", 0.055))
        self.descend_step = float(self.opts.get("descend_step", 0.042))
        self.press_step = float(self.opts.get("press_step", 0.045))

        self.wrist_refined = False
        self.pressed = False
        self.press_start_step: Optional[int] = None
        self.press_trigger_info: dict = {}
        self.press_micro_idx = 0
        self.rim_lift_until: Optional[int] = None
        self._prev_press_z: Optional[float] = None
        self._press_stall_ticks: int = 0
        self.micro_offsets = [
            np.array([0.0, 0.0]),
            np.array([-0.009, 0.0]),
            np.array([0.009, 0.0]),
            np.array([0.0, 0.009]),
            np.array([0.0, -0.009]),
        ]

        strict_col = bool(inst_info.get("cube_color"))
        self.tracker = CubeTracker(
            init_xy=cube_xy, cube_top=cube_top, tgt_top=tgt_top, table_z=table_z,
            btn_xy=self.cap_xy, bg_rgb=bg_rgb, cube_rgb_hint=cube_rgb_hint,
            strict_color=strict_col,
        )
        self.visits = VisitController(
            target_n=self.target_n, tgt_xy=self.tgt_xy, tgt_radius=self.tgt_radius,
            press_lead_ticks=self.press_lead_ticks,
        )

        self.sheet = asr.AnswerSheet(
            effort=str(self.opts.get("vlm_effort", "high")),
            max_calls=int(self.opts.get("max_model_calls", 6)),
            max_seconds=float(self.opts.get("vlm_max_seconds", 360)),
            timeout=int(self.opts.get("vlm_timeout", 110)),
            retries=0,
            cache_dir=ctx.out / "looks" if ctx.out else None,
            log=ctx.log,
        )

        self.monitor = PremiseMonitor(
            [ButtonStillThere(self), TargetStillThere(self), CubeTracked(self)],
            step_limit=ctx.step_limit,
            reserve=int(self.opts.get("reserve_steps", 45)),
            quiet=3,
            quiet_max=10,
            max_rebuilds=2,
            rebuild=self._rebuild,
            on_resolved=self._resolved,
            log=ctx.log,
            trace=ctx.trace,
        )

        self.k = 0  # 0=approach_above, 1=descend_ready, 2=wait_ready, 3=press
        self._changed = True
        self._stages = self._make_stages()

        if self.log:
            self.log(
                f"StopCubeField init: N={self.target_n}, cap_xy={self.cap_xy.round(4).tolist()}, "
                f"cap_top={self.cap_top:.4f}, tgt_xy={self.tgt_xy.round(4).tolist()}, "
                f"tgt_r={self.tgt_radius:.4f}, d_enter={self.visits.d_enter:.4f}, "
                f"d_trig={self.visits.d_trigger:.4f}, z_ready={self.z_ready:.4f}, lead={self.press_lead_ticks}"
            )

    @property
    def z_above(self) -> float:
        return self.cap_top + 0.105

    @property
    def z_ready(self) -> float:
        return self.cap_top + self.hover_offset

    @property
    def z_press(self) -> float:
        return max(0.008, self.cap_top - 0.025)

    def _fresh_bumps(self) -> list[Bump]:
        bumps = []
        if np.linalg.norm(self.tgt_xy - self.cap_xy) > 0.14:
            bumps.append(
                Bump("target_zone", np.array([self.tgt_xy[0], self.tgt_xy[1], self.table_z + 0.03]),
                     np.array([0.055, 0.055, 0.055]), weight=0.6)
            )
        return bumps

    def _make_stages(self) -> list[Stage]:
        g_above = np.array([self.cap_xy[0], self.cap_xy[1], self.z_above])
        g_ready = np.array([self.cap_xy[0], self.cap_xy[1], self.z_ready])
        off = self.micro_offsets[self.press_micro_idx % len(self.micro_offsets)]
        z_p = self.cap_top + 0.032 if self.rim_lift_until is not None else self.z_press
        g_press = np.array([self.cap_xy[0] + off[0], self.cap_xy[1] + off[1], z_p])

        empty = lambda g: Workspace(g, radius=0.0, z_max=-1.0)
        return [
            Stage(
                "approach_above", g_above, np.array([0.02, 0.02, 0.02]), empty(g_above),
                self._fresh_bumps(), prompt="move to the top of the button to prepare",
                gripper=-1.0, transit_z=0.22, floor_z=0.04,
            ),
            Stage(
                "descend_ready", g_ready, np.array([0.012, 0.012, 0.015]), empty(g_ready),
                [], prompt="move to the top of the button to prepare",
                gripper=-1.0, transit_z=0.18, floor_z=self.z_ready - 0.005,
            ),
            Stage(
                "wait_ready", g_ready, np.array([0.008, 0.008, 0.008]), empty(g_ready),
                [], prompt="remain static",
                gripper=-1.0, transit_z=0.18, floor_z=self.z_ready - 0.005,
            ),
            Stage(
                "press", g_press, np.array([0.008, 0.008, 0.010]), empty(g_press),
                [], prompt="press the button to stop the cube on the target",
                gripper=-1.0, transit_z=0.15, floor_z=0.005,
            ),
        ]

    # ---- Premise rebuild & resolution
    def _rebuild(self, window, info):
        if not window.frames:
            return None
        _, o_last = window.frames[-1]
        sc = pg.detect(pg.frame_from_obs(o_last, "front"))
        if not sc.objects:
            return None
        step_frames = window.frames
        idxs = sorted(set(np.linspace(0, len(step_frames) - 1, min(4, len(step_frames)), dtype=int).tolist()))
        keys = [(f"step {step_frames[i][0]}", step_frames[i][1].rgb) for i in idxs[:-1]]
        out = {}
        for pname in info.get("broken", []):
            if pname == "button_still_there":
                q = "Which numbered candidate is the pressable button on the table?"
            elif pname == "target_still_there":
                q = "Which numbered candidate is the flat circular target ring on the table (ring color may vary)?"
            elif pname == "cube_tracked":
                q = "Which numbered candidate is the moving cube that must be stopped on the target?"
            else:
                continue
            ans = self.sheet.ask(
                q, sc.objects, o_last.rgb, keys=keys, mark_keys=False,
                n_answers=1, blends=0, crops=1, tag=f"rebuild_{pname}",
            )
            if ans.ok and ans.ids:
                ob = next((x for x in sc.objects if x.id == ans.ids[0]), None)
                if ob is not None:
                    if pname == "button_still_there":
                        Pw, _, _ = unproject_depth(o_last.depth, o_last.extrinsic, z_range=(self.table_z + 0.01, 0.1))
                        cxy, ctop, _ = measure_button_cap(Pw, np.asarray(ob.xy), self.table_z)
                        out[pname] = Resolution(True, {"cap_xy": cxy.tolist(), "cap_top": ctop}, "model")
                    elif pname == "target_still_there":
                        r = float(np.sqrt(max(ob.area, 1e-4) / math.pi))
                        out[pname] = Resolution(True, {"tgt_xy": list(ob.xy), "tgt_top": float(ob.top), "tgt_radius": r}, "model")
                    elif pname == "cube_tracked":
                        out[pname] = Resolution(True, {"cube_xy": list(ob.xy)}, "model")
        return out or None

    def _resolved(self, name: str, r: Resolution):
        v = r.value if isinstance(r.value, dict) else {}
        if name == "button_still_there" and "cap_xy" in v:
            self.cap_xy = np.asarray(v["cap_xy"], dtype=float)
            self.cap_top = float(v.get("cap_top", self.cap_top))
            self.wrist_refined = False
            self._stages = self._make_stages()
            if self.k >= 1 and not self.pressed:
                self.k = 0
            self._changed = True
        elif name == "target_still_there" and "tgt_xy" in v:
            self.tgt_xy = np.asarray(v["tgt_xy"], dtype=float)
            self.tgt_top = float(v.get("tgt_top", self.tgt_top))
            self.tgt_radius = float(v.get("tgt_radius", self.tgt_radius))
            self.target_missing = False
            self.visits.set_target(self.tgt_xy, self.tgt_radius)
            self._stages = self._make_stages()
        elif name == "cube_tracked" and "cube_xy" in v:
            self.tracker.xy = np.asarray(v["cube_xy"], dtype=float)
            self.tracker.unseen_streak = 0

    # ---- Runtime interface
    def stage(self) -> Stage:
        return self._stages[min(self.k, len(self._stages) - 1)]

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def forced_plan(self, o):
        """Generate 1-step channel-potential descent via field.correction_path for exact 20Hz responsiveness."""
        st = self.stage()
        if self.k == 0:
            pts, _ = correction_path(st, o.p, steps=1, max_step=self.approach_step, budget=0.10)
            return {"name": "approach channel descent", "points": pts, "grippers": [-1.0]}
        if self.k == 1:
            pts, _ = correction_path(st, o.p, steps=1, max_step=self.descend_step, budget=0.08)
            return {"name": "descend ready channel", "points": pts, "grippers": [-1.0]}
        if self.k == 2:
            pts, _ = correction_path(st, o.p, steps=1, max_step=0.008, budget=0.02)
            return {"name": "wait ready hold", "points": pts, "grippers": [-1.0]}
        pts, _ = correction_path(st, o.p, steps=1, max_step=self.press_step, budget=0.08)
        return {"name": "press channel descent", "points": pts, "grippers": [-1.0]}

    def update(self, o) -> list[str]:
        ev = []
        step = int(o.step)

        cube_xy, seen = self.tracker.update(o, step, btn_xy=self.cap_xy, tgt_top=self.tgt_top)
        if self.tracker.last_source == "auto_switch_mover":
            ev.append(f"switched off static distractor to moving cube at {cube_xy.round(3).tolist()}")
        v_ev = self.visits.update(step, cube_xy)
        if v_ev is not None:
            ev.append(f"visit #{v_ev['visit']}/{self.target_n} (min_d={v_ev['min_d']:.3f}m, spd={self.tracker.speed*20:.2f}m/s)")

        if not self.wrist_refined and not self.pressed and self.k in (0, 1, 2):
            xy_err = float(np.linalg.norm(o.p[:2] - self.cap_xy))
            if xy_err < 0.040 and 0.060 <= o.p[2] <= 0.165:
                ref = refine_button_cap_wrist(o, self.cap_xy, self.cap_top)
                if ref is not None:
                    w_xy, w_top, wn = ref
                    shift = float(np.linalg.norm(w_xy - self.cap_xy))
                    self.cap_xy = w_xy
                    self.cap_top = w_top
                    self.wrist_refined = True
                    self._stages = self._make_stages()
                    ev.append(f"wrist cap refined: shift={shift*1000:.1f}mm top={w_top:.4f} (n={wn})")

        if not self.pressed:
            self.monitor.update(o, step)

        xy_err = float(np.linalg.norm(o.p[:2] - self.cap_xy))
        if self.k == 0:
            # Urgent direct press if N=1/2 visit arrives right as arm centers above button
            if xy_err < 0.018 and o.p[2] < 0.175 and o.finger < 0.025 and not self.target_missing:
                extra_ticks = max(0.0, (o.p[2] - self.z_ready) / 0.018)
                fire, pinfo = self.visits.should_press(self.tracker, lead_ticks=self.press_lead_ticks + extra_ticks)
                if fire:
                    self.k = 3
                    self.pressed = True
                    self.press_start_step = step
                    self.press_trigger_info = pinfo
                    self._changed = True
                    ev.append(f"FIRE PRESS (urgent from approach) {pinfo}")
                    return ev
            if xy_err < 0.022 and o.p[2] < self.z_above + 0.025:
                self.k = 1
                self._changed = True
                ev.append(f"above button (xy_err={xy_err*1000:.1f}mm, z={o.p[2]:.3f})")
        elif self.k == 1:
            if xy_err < 0.020 and o.finger < 0.020 and not self.target_missing:
                extra_ticks = max(0.0, (o.p[2] - self.z_ready) / 0.018)
                fire, pinfo = self.visits.should_press(self.tracker, lead_ticks=self.press_lead_ticks + extra_ticks)
                if fire:
                    self.k = 3
                    self.pressed = True
                    self.press_start_step = step
                    self.press_trigger_info = pinfo
                    self._changed = True
                    ev.append(f"FIRE PRESS (from descend_ready) {pinfo}")
                    return ev
            if xy_err < 0.012 and abs(o.p[2] - self.z_ready) < 0.010 and o.finger < 0.015:
                self.k = 2
                self._changed = True
                ev.append(f"ready at z={o.p[2]:.4f} (visits={len(self.visits.visits)}/{self.target_n})")
        elif self.k == 2:
            if not self.target_missing:
                dz_extra = (o.p[2] - self.z_ready) / 0.018
                fire, pinfo = self.visits.should_press(self.tracker, lead_ticks=max(1.5, self.press_lead_ticks + dz_extra))
                if fire:
                    self.k = 3
                    self.pressed = True
                    self.press_start_step = step
                    self.press_trigger_info = pinfo
                    self._changed = True
                    ev.append(f"FIRE PRESS {pinfo}")
        elif self.k == 3:
            # Rim-stall lift completion -> press back down at new micro-offset
            if self.rim_lift_until is not None and step >= self.rim_lift_until:
                self.rim_lift_until = None
                self._stages = self._make_stages()
                self._changed = True
                ev.append(f"rim recovery re-press #{self.press_micro_idx}")
            elif self.press_start_step is not None and self.rim_lift_until is None:
                # Only treat as a physical stall if downward z-motion actually stopped (|dz| < 2mm)
                if self._prev_press_z is not None and abs(o.p[2] - self._prev_press_z) < 0.002:
                    self._press_stall_ticks += 1
                else:
                    self._press_stall_ticks = 0
                self._prev_press_z = float(o.p[2])
                if self._press_stall_ticks >= 3 and self.tracker.speed > 0.003:
                    self._press_stall_ticks = 0
                    if self.press_micro_idx + 1 < len(self.micro_offsets):
                        self.press_micro_idx += 1
                        if o.p[2] > self.cap_top + 0.004:
                            self.rim_lift_until = step + 2
                        self._stages = self._make_stages()
                        self._changed = True
                        ev.append(f"press stall recovery: offset #{self.press_micro_idx} (eef_z={o.p[2]:.4f})")

        return ev

    def ledger(self) -> dict:
        return {
            "stage": self.stage().name,
            "target_n": self.target_n,
            "visits_counted": len(self.visits.visits),
            "visits": self.visits.visits,
            "pressed": self.pressed,
            "press_start_step": self.press_start_step,
            "press_trigger": self.press_trigger_info,
            "cap_xy": self.cap_xy.round(4).tolist(),
            "cap_top": round(self.cap_top, 4),
            "wrist_refined": self.wrist_refined,
            "tgt_xy": self.tgt_xy.round(4).tolist(),
            "tgt_radius": round(self.tgt_radius, 4),
            "tracker_unseen_total": self.tracker.total_unseen,
            "tracker_rgb_fallbacks": self.tracker.fallback_rgb_hits,
            "switched_from_static": self.tracker.switched_from_static,
            "vlm_compile": self.vlm_summary,
            "sheet_stats": self.sheet.stats(),
            "fallback_counts": self.ladder.counts(),
            "premises": self.monitor.ledger(),
        }


# ---------------------------------------------------------------------------------------------------------
# Entrypoint: build_plus(ctx)
# ---------------------------------------------------------------------------------------------------------
def build_plus(ctx) -> StopCubeField:
    """Compile StopCube scene at t=0 (before step 0): geometry-first + proactive high-effort VLM cross-check."""
    o0 = ctx.episode.obs
    inst_info = parse_stop_instruction(ctx.instruction)
    fr0 = pg.frame_from_obs(o0, "front")
    sc0 = pg.detect(fr0)
    table_z = float(sc0.plane[2]) if hasattr(sc0, "plane") and len(sc0.plane) >= 3 else 0.0
    Pw0, _, _ = unproject_depth(o0.depth, o0.extrinsic, z_range=(table_z + 0.004, table_z + 0.12))
    geo = classify_scene_geo(sc0, Pw0, inst_info)

    ev_scene = ec.scene_ok(sc0, lo=2, hi=8)
    geo_complete = geo["button"] is not None and geo["target"] is not None and geo["cube"] is not None
    need_vlm = bool(ctx.opts.get("proactive_vlm", True)) or (not geo_complete) or (not inst_info["canonical"]) or (len(sc0.objects) != 3)

    ladder = pr.FallbackLadder(log=ctx.log)
    vlm_ans = None
    if need_vlm:
        vlm_ans = compile_stopcube_vlm(
            o0.rgb, sc0.objects, ctx.instruction, ctx.skill, ctx.out, ctx.calls, ctx.log,
            effort=str(ctx.opts.get("vlm_effort", "high")),
            timeout=int(ctx.opts.get("vlm_timeout", 110)),
            max_calls=ctx.max_calls,
        )

    by_id = {ob.id: ob for ob in sc0.objects}
    vlm_used = False
    target_n = inst_info["visit_count"]
    button_ob, target_ob, cube_ob = geo["button"], geo["target"], geo["cube"]

    if isinstance(vlm_ans, dict):
        v_n = vlm_ans.get("visit_count")
        # Decouple text visit_count from visual-overlap uncertainty!
        if isinstance(v_n, int) and v_n >= 1:
            if vlm_ans.get("confident") is True or target_n is None or not inst_info["canonical"]:
                if target_n is not None and target_n != v_n and ctx.log:
                    ctx.log(f"WARN: regex N={target_n} vs VLM N={v_n}; using VLM N={v_n}")
                target_n = v_n
                vlm_used = True

        # Object binding fusion (accept if confident OR all 3 distinct valid candidates agree with geometry sanity)
        vb = by_id.get(vlm_ans.get("button_id"))
        vt = by_id.get(vlm_ans.get("target_id"))
        vc = by_id.get(vlm_ans.get("cube_id"))
        distinct_valid = (
            vb is not None and vt is not None and vc is not None
            and len({vb.id, vt.id, vc.id}) == 3
        )
        if vlm_ans.get("confident") is True or distinct_valid:
            if vb is not None and vb.top >= 0.018:
                button_ob = vb
                vlm_used = True
            if vt is not None and vt.top <= 0.025 and (button_ob is None or vt.id != button_ob.id):
                target_ob = vt
                vlm_used = True
            if vc is not None and (button_ob is None or vc.id != button_ob.id) and (target_ob is None or vc.id != target_ob.id):
                cube_ob = vc
                vlm_used = True

    if target_n is None:
        target_n = 2
        if ctx.log:
            ctx.log("WARN: visit_count unresolved; defaulting to N=2")

    if button_ob is None:
        raise RuntimeError(f"StopCube build_plus: no button detected at t=0 (objects={len(sc0.objects)}, ev={ev_scene})")

    cap_xy, cap_top, cap_npts = measure_button_cap(Pw0, np.asarray(button_ob.xy), table_z)
    if target_ob is not None:
        tgt_xy = np.asarray(target_ob.xy, dtype=float)
        tgt_top = float(target_ob.top)
        tgt_radius = float(np.clip(np.sqrt(max(target_ob.area, 1e-4) / math.pi), 0.015, 0.055))
        target_missing = False
    else:
        cube_ref = np.asarray(cube_ob.xy, dtype=float) if cube_ob is not None else None
        fb_tgt = find_target_masked_depth(Pw0, cap_xy, cube_ref, table_z)
        if fb_tgt is not None:
            tgt_xy, tgt_top, tgt_radius = fb_tgt
            target_missing = False
            if ctx.log:
                ctx.log(f"target separated from button/cube via masked depth: xy={tgt_xy.round(4).tolist()} r={tgt_radius:.4f}")
        else:
            tgt_xy = cube_ref if cube_ref is not None else np.array([0.0, 0.0])
            tgt_top = table_z + 0.015
            tgt_radius = 0.032
            target_missing = True

    if cube_ob is not None:
        cube_xy = np.asarray(cube_ob.xy, dtype=float)
        cube_top = float(cube_ob.top)
        cube_rgb_hint = np.asarray(cube_ob.colour.get("rgb", [128, 128, 128]), dtype=float)
    else:
        cube_xy = tgt_xy.copy()
        cube_top = table_z + 0.031
        cube_rgb_hint = None

    vlm_summary = {
        "ran": vlm_ans is not None,
        "used": vlm_used,
        "confident": bool(vlm_ans.get("confident")) if isinstance(vlm_ans, dict) else False,
        "geo_ok": geo_complete,
        "scene_ev": ev_scene,
        "n_objects_t0": len(sc0.objects),
        "cap_npts": cap_npts,
        "inst_canonical": inst_info["canonical"],
    }
    return StopCubeField(
        ctx=ctx, target_n=target_n, cap_xy=cap_xy, cap_top=cap_top,
        tgt_xy=tgt_xy, tgt_top=tgt_top, tgt_radius=tgt_radius,
        cube_xy=cube_xy, cube_top=cube_top, table_z=table_z,
        bg_rgb=o0.rgb, inst_info=inst_info, cube_rgb_hint=cube_rgb_hint,
        target_missing=target_missing, vlm_summary=vlm_summary, ladder=ladder,
    )
