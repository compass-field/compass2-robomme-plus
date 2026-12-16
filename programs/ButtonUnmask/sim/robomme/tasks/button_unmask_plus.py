"""ButtonUnmask fine skill for RoboMME-Plus (COMPASS2-High).

Active-perception multi-view task field:
  1. Geometry-first button detection at t=0 (invariant to button_colors variation).
  2. High-vantage observation during early Wave 1 -> rapid closed-gripper channel press
     well before the step-90 public deadline -> immediate retract to high overhead vantage
     (z=0.45 m) so the wrist camera sees behind any tall moving occluder pillar across
     all staggered reveal waves (Wave 1, Wave 2, Wave 3, Wave 4+).
  3. Continuous front + wrist RGB-D fusion (plus_geo) with calibrated HSV + lighting/white-balance
     checks and per-wave peak frame capture.
  4. Proactive high-effort VLM verification (effort="high") before committing to irreversible
     container pickups, using aligned multi-view wave images + per-container zoomed crops
     without anchoring the VLM on heuristic guesses.
  5. Per-target pick -> lift -> (putdown -> retreat) stage machine where pi0.5 owns every
     grasp closure inside a tight guarded workspace W_k surrounded by fresh per-stage
     non-target bumps, while channel-potential stages on field.py handle safe vertical
     transit, button press, lift, and putdown.
"""
from __future__ import annotations

import base64
import colorsys
import hashlib
import io
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field as dc_field
from pathlib import Path
from typing import Optional

import numpy as np

from field import Bump, Stage, Workspace, correction_path
from tasks import evidence_check as ec
from tasks import plus_geo as pg
from tasks import plus_retry as pr
from tasks.premises import BROKEN, OK, UNKNOWN, Check, Premise, PremiseMonitor, Resolution
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="ButtonUnmask",
    build_plus="tasks.button_unmask_plus:build_plus",
    skill="button_unmask",
    injector="tools.button_unmask.inject:make",
    opts={
        "max_model_calls": 6,
        "reserve_steps": 160,
        "vlm_effort": "high",
        "vlm_timeout": 100,
        "vlm_max_seconds": 400,
        "proactive_vlm": True,
    },
)

# Native pi0.5 prompt for container grasping (VideoUnmask has identical white containers, no button).
GRASP_PROMPT = "watch the video carefully, then pick up the container hiding the red cube"

COLOR_ALIASES = {
    "red": "red", "crimson": "red", "scarlet": "red",
    "orange": "orange", "amber": "orange",
    "yellow": "yellow", "gold": "yellow",
    "green": "green", "lime": "green", "emerald": "green",
    "cyan": "cyan", "teal": "cyan", "turquoise": "cyan", "aqua": "cyan",
    "blue": "blue", "navy": "blue", "cobalt": "blue",
    "purple": "purple", "violet": "purple", "lavender": "purple",
    "pink": "pink", "magenta": "pink",
    "white": "white",
    "grey": "grey", "gray": "grey", "silver": "grey",
    "black": "black",
}
COLOR_PATTERN = re.compile(r"\b(" + "|".join(sorted(COLOR_ALIASES.keys(), key=len, reverse=True)) + r")\b", re.I)


# --------------------------------------------------------------------------- color & instruction helpers
def classify_color_rgb(rgb) -> tuple[str, dict]:
    """Calibrated HSV color classifier distinguishing orange (~41 deg) from yellow (~60 deg)."""
    arr = np.asarray(rgb, dtype=float).ravel()[:3]
    r, g, b = np.clip(arr / 255.0, 0.0, 1.0)
    h, s, v = colorsys.rgb_to_hsv(float(r), float(g), float(b))
    hd = h * 360.0
    if s < 0.22 or v < 0.16:
        if v < 0.34:
            name = "black"
        elif v < 0.72:
            name = "grey"
        else:
            name = "white"
        margin = max(0.0, 0.22 - s) if v >= 0.16 else 0.5
        return name, {"h": round(hd, 1), "s": round(s, 3), "v": round(v, 3), "margin_deg": 45.0 if margin > 0.08 else 5.0}

    # Chromatic sectors (degrees)
    sectors = [
        (0.0, 16.0, "red"),
        (16.0, 48.0, "orange"),
        (48.0, 78.0, "yellow"),
        (78.0, 165.0, "green"),
        (165.0, 198.0, "cyan"),
        (198.0, 258.0, "blue"),
        (258.0, 312.0, "purple"),
        (312.0, 342.0, "pink"),
        (342.0, 360.0, "red"),
    ]
    name = "red"
    margin_deg = 20.0
    for lo, hi, cname in sectors:
        if lo <= hd <= hi:
            name = cname
            if cname == "red":
                d_lo = hd if lo == 0.0 else (hd - 342.0)
                d_hi = (16.0 - hd) if lo == 0.0 else (360.0 - hd)
                margin_deg = min(16.0 - hd if lo == 0.0 else hd - 342.0, 30.0)
            else:
                margin_deg = min(hd - lo, hi - hd)
            break
    return name, {"h": round(hd, 1), "s": round(s, 3), "v": round(v, 3), "margin_deg": round(float(margin_deg), 1)}


def parse_instruction(text: str) -> tuple[list[dict], bool]:
    """Parse ButtonUnmask instruction into ordered pickup clauses: [{'color': str, 'mode': 'one'|'all', 'count': int|None}].

    Returns (clauses, clean_parse).
    """
    if not text or not isinstance(text, str):
        return [], False
    s = text.strip()
    # Split into sequential clauses while keeping order
    parts = re.split(r"(?:,\s*(?:and\s+)?(?:finally|then|followed by|next|after that)|;\s*|\bthen\b|\bfollowed by\b|\band finally\b|\bfinally\b|\bafter that\b)", s, flags=re.I)
    clauses = []
    unrecognized = False
    for raw in parts:
        seg = raw.strip(" .,;:")
        if not seg:
            continue
        low = seg.lower()
        if "press" in low and "button" in low and "container" not in low and "cube" not in low and "pick" not in low:
            continue
        # Remove leading button phrase if stuck in the same segment
        if "press" in low and "button" in low:
            seg = re.sub(r"^.*?button\b[, ]*", "", seg, flags=re.I).strip()
            low = seg.lower()
        cols = [COLOR_ALIASES[m.group(1).lower()] for m in COLOR_PATTERN.finditer(seg)]
        if not cols:
            if any(w in low for w in ("pick", "container", "cube", "lift", "box", "one")):
                unrecognized = True
            continue
        is_all = bool(re.search(r"\b(all|every|each)\b", low))
        is_both = bool(re.search(r"\bboth\b", low))
        cnt = None
        if is_both:
            cnt = 2
        else:
            m_num = re.search(r"\b(two|three|four|five|2|3|4|5)\b", low)
            if m_num:
                wmap = {"two": 2, "three": 3, "four": 4, "five": 5}
                cnt = wmap.get(m_num.group(1), int(m_num.group(1)) if m_num.group(1).isdigit() else None)
        if len(cols) == 1:
            clauses.append({"color": cols[0], "mode": "all" if is_all else ("count" if cnt else "one"), "count": cnt})
        else:
            # Multiple colors inside one segment (e.g. "red and blue")
            for c in cols:
                clauses.append({"color": c, "mode": "all" if is_all else "one", "count": None})
            unrecognized = True  # verify unusual phrasing
    clean = bool(clauses) and not unrecognized and not bool(re.search(r"\b(not|except|without|other than|second|third|last)\b", s, re.I))
    return clauses, clean


def estimate_lighting_anomaly(rgb: np.ndarray, q: np.ndarray, eef: np.ndarray, depth: np.ndarray, extrinsic: np.ndarray) -> tuple[bool, dict]:
    """Check table & robot brightness/tint to decide whether white_balance + VLM verification are needed."""
    try:
        a = np.asarray(rgb, dtype=float)
        mean_rgb = a.mean(axis=(0, 1))
        brightness = float(mean_rgb.mean() / 255.0)
        std = float(a.std() / 255.0)
        # Check robot white links brightness/tint if visible
        world = pg.backproject(depth, extrinsic)
        rmask = pg.robot_mask(world, q, eef=eef, margin=0.0)
        rob_info = {}
        tinted = False
        if rmask.sum() > 80:
            rpix = a[rmask]
            hi = np.percentile(rpix.mean(axis=1), 80)
            wpix = rpix[rpix.mean(axis=1) >= hi]
            if len(wpix) > 20:
                wmed = np.median(wpix, axis=0)
                wmax = max(float(wmed.max()), 1.0)
                wmin = float(wmed.min())
                tint_ratio = (wmax - wmin) / wmax
                rob_v = wmax / 255.0
                rob_info = {"rob_rgb": [round(float(x), 1) for x in wmed], "tint_ratio": round(tint_ratio, 3), "rob_v": round(rob_v, 3)}
                if tint_ratio > 0.16 or rob_v < 0.42:
                    tinted = True
        dim = brightness < 0.22 or std < 0.10
        bright = brightness > 0.78
        anom = dim or bright or tinted
        return anom, {"brightness": round(brightness, 3), "std": round(std, 3), "anom": anom, **rob_info}
    except Exception:
        return False, {"anom": False}


# --------------------------------------------------------------------------- VLM visual evidence + call
def _to_pil(rgb):
    from PIL import Image
    a = np.asarray(rgb)
    if a.dtype != np.uint8:
        a = np.clip(a, 0, 255).astype(np.uint8)
    return Image.fromarray(a[..., :3])


def _png_bytes(im) -> bytes:
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def _project_bin_bbox(xy, z_mid, extrinsic, K, half_px=12, W=256, H=256):
    """Project a world (x, y, z_mid) point into image pixel bbox [u0, v0, u1, v1], or None if outside."""
    try:
        E = np.asarray(extrinsic, dtype=float)
        pt = np.array([float(xy[0]), float(xy[1]), float(z_mid)], dtype=float)
        cam = pt @ E[:, :3].T + E[:, 3]
        if cam[2] <= 0.05:
            return None
        uv = pg.project(pt[None, :], E, K)[0]
        u, v = float(uv[0]), float(uv[1])
        if not (4 <= u <= W - 5 and 4 <= v <= H - 5):
            return None
        r = max(6, int(round(half_px)))
        return [max(0, int(u - r)), max(0, int(v - r)), min(W - 1, int(u + r)), min(H - 1, int(v + r))]
    except Exception:
        return None


def _draw_numbered_overlay(rgb, id_bboxes: list[tuple[int, list[int]]], scale=3, title="", colour=(255, 255, 0)):
    from PIL import ImageDraw
    im = _to_pil(rgb)
    im = im.resize((im.width * scale, im.height * scale))
    d = ImageDraw.Draw(im)
    for cid, (u0, v0, u1, v1) in id_bboxes:
        x0, y0, x1, y1 = u0 * scale - 2, v0 * scale - 2, (u1 + 1) * scale + 2, (v1 + 1) * scale + 2
        d.rectangle([x0, y0, x1, y1], outline=colour, width=2)
        tag = str(cid)
        tx = x1 + 2 if x1 + 18 < im.width else max(0, x0 - 18)
        ty = max(14, y0 - 2)
        d.rectangle([tx - 1, ty - 1, tx + 7 * len(tag) + 4, ty + 12], fill=(0, 0, 0))
        d.text((tx + 1, ty), tag, fill=colour)
    if title:
        d.rectangle([0, 0, min(im.width, 7 * len(title) + 8), 14], fill=(0, 0, 0))
        d.text((3, 1), title, fill=(255, 255, 255))
    return im


def _make_wave_side_by_side(front_rgb, wrist_rgb, f_boxes, w_boxes, title_f, title_w, scale=2):
    from PIL import Image
    im_f = _draw_numbered_overlay(front_rgb, f_boxes, scale=scale, title=title_f, colour=(0, 255, 255))
    if wrist_rgb is None:
        return im_f
    im_w = _draw_numbered_overlay(wrist_rgb, w_boxes, scale=scale, title=title_w, colour=(0, 255, 255))
    out = Image.new("RGB", (im_f.width + im_w.width + 6, max(im_f.height, im_w.height)), (0, 0, 0))
    out.paste(im_f, (0, 0))
    out.paste(im_w, (im_f.width + 6, 0))
    return out


def _make_container_crop_sheet(bins, settled_front, wave_records, half=18, scale=3):
    """Per container ID: [settled front | wave1 F | wave1 W | wave2 F | wave2 W | ...]."""
    from PIL import Image, ImageDraw
    if not bins:
        return None
    # Show settled front + up to 5 waves (front & wrist per wave where container projects inside)
    waves = wave_records[:5]
    cols_per_row = 1 + 2 * len(waves)
    cell = 2 * half * scale
    n_bins = len(bins)
    # 2 meta-columns if many containers (>8) to keep sheet compact
    meta_cols = 2 if n_bins > 8 else 1
    meta_rows = (n_bins + meta_cols - 1) // meta_cols
    row_w = cols_per_row * cell + 8
    row_h = cell + 18
    sheet = Image.new("RGB", (meta_cols * row_w, meta_rows * row_h), (12, 12, 12))
    draw = ImageDraw.Draw(sheet)

    def crop_at(rgb, bbox):
        if rgb is None or bbox is None:
            return Image.new("RGB", (cell, cell), (35, 35, 35))
        a = np.asarray(rgb, dtype=np.uint8)[..., :3]
        H, W = a.shape[:2]
        cu, cv = (bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2
        pad = np.zeros((H + 2 * half, W + 2 * half, 3), dtype=np.uint8)
        pad[half:half + H, half:half + W] = a
        sub = pad[cv:cv + 2 * half, cu:cu + 2 * half]
        im = Image.fromarray(sub).resize((cell, cell))
        # Draw small crosshair at center
        dd = ImageDraw.Draw(im)
        mid = cell // 2
        dd.line([(mid - 5, mid), (mid + 5, mid)], fill=(255, 255, 0), width=1)
        dd.line([(mid, mid - 5), (mid, mid + 5)], fill=(255, 255, 0), width=1)
        return im

    hdr_tags = ["NOW"] + [f"W{wi+1}{c}" for wi in range(len(waves)) for c in ("F", "W")]
    hdr_str = "|".join(hdr_tags)
    for idx, b in enumerate(bins):
        mr = idx % meta_rows
        mc = idx // meta_rows
        x0 = mc * row_w
        y0 = mr * row_h
        draw.text((x0 + 2, y0 + 1), f"#{b['id']}: {hdr_str}", fill=(255, 255, 100))
        sheet.paste(crop_at(settled_front, b.get("front_bbox")), (x0, y0 + 15))
        col_i = 1
        for w in waves:
            fb = _project_bin_bbox(b["xy"], 0.017, w["front_ext"], w.get("front_K"), half_px=10)
            wb = _project_bin_bbox(b["xy"], 0.017, w["wrist_ext"], w.get("wrist_K"), half_px=12) if w.get("wrist_rgb") is not None and w.get("wrist_ext") is not None else None
            sheet.paste(crop_at(w["front_rgb"], fb), (x0 + col_i * cell, y0 + 15))
            col_i += 1
            sheet.paste(crop_at(w.get("wrist_rgb"), wb), (x0 + col_i * cell, y0 + 15))
            col_i += 1
    return sheet


VLM_BINDING_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["ordered_target_ids", "container_colors", "confidence", "reason"],
    "properties": {
        "ordered_target_ids": {
            "type": "array",
            "items": {"type": "integer"},
            "description": "Exact ordered list of container IDs to pick up according to the instruction.",
        },
        "container_colors": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["id", "color"],
                "properties": {
                    "id": {"type": "integer"},
                    "color": {"type": "string"},
                },
            },
            "description": "Color of the cube revealed under each container ID (or 'empty' if no cube appeared).",
        },
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
        "reason": {"type": "string"},
    },
}

VLM_PARSE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["clauses", "reason"],
    "properties": {
        "clauses": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["color", "mode"],
                "properties": {
                    "color": {"type": "string"},
                    "mode": {"type": "string", "enum": ["one", "all"]},
                },
            },
        },
        "reason": {"type": "string"},
    },
}


def call_broker_json(prompt: str, images: list[tuple[str, object]], schema: dict, *,
                     model: str | None = None, effort: str = "high", timeout: int = 100,
                     req_id: str = "bu", save_dir: Path | None = None, log=None) -> tuple[dict | None, dict, float, str | None]:
    """Single bounded JSON call to COMPASS_LLM_BROKER with inline PNG images. Never raises."""
    broker = os.environ.get("COMPASS_LLM_BROKER")
    if not broker:
        return None, {}, 0.0, "no broker (COMPASS_LLM_BROKER unset)"
    model = model or os.environ.get("COMPILE_MODEL", "gpt-6.1-sol")
    t0 = time.time()
    blobs = [(name, _png_bytes(im)) for name, im in images]
    body = {
        "id": req_id,
        "prompt": prompt,
        "model": model,
        "effort": effort,
        "timeout": int(timeout),
        "schema": schema,
        "images_inline": [{"name": n, "b64": base64.b64encode(b).decode()} for n, b in blobs],
    }
    usage, err, out = {}, None, None
    try:
        req = urllib.request.Request(
            broker.rstrip("/") + "/call",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        # Keep total HTTP timeout strictly under the 180 s control-stall limit
        with urllib.request.urlopen(req, timeout=min(155, int(timeout) + 45)) as r:
            res = json.load(r)
        for line in (res.get("events") or "").splitlines():
            try:
                e = json.loads(line)
            except Exception:
                continue
            if e.get("type") == "turn.completed":
                usage = e.get("usage", {}) or {}
        outp = res.get("output")
        if outp is None:
            err = f"no output (rc={res.get('returncode')}: {(res.get('stderr') or '')[-160:]})"
        else:
            out = json.loads(outp) if isinstance(outp, str) else outp
    except urllib.error.HTTPError as exc:
        err = f"HTTP {exc.code}"
    except Exception as exc:
        err = repr(exc)[:200]
    dt = time.time() - t0
    if save_dir is not None:
        try:
            save_dir.mkdir(parents=True, exist_ok=True)
            (save_dir / f"{req_id}_prompt.txt").write_text(prompt)
            for n, b in blobs:
                (save_dir / f"{req_id}_{n}").write_bytes(b)
            (save_dir / f"{req_id}_resp.json").write_text(
                json.dumps({"out": out, "usage": usage, "error": err, "latency_s": round(dt, 2), "effort": effort}, indent=1)
            )
        except Exception:
            pass
    if log:
        log(f"  vlm[{req_id}] effort={effort} dt={dt:.1f}s err={err} out={str(out)[:180]}")
    return out, usage, dt, err


# --------------------------------------------------------------------------- SceneMemory (multi-view reveal memory)
class SceneMemory:
    """Tracks button, tall occluders, multi-wave cube reveals (front + wrist), and settled containers."""

    def __init__(self, log=None):
        self.log = log
        self.button_xy: Optional[np.ndarray] = None
        self.button_top: float = 0.033
        self.button_radius: float = 0.045
        self.tall_obstacles: list[dict] = []       # latest detected tall static/moving structures
        self.saw_tall_occluder: bool = False
        self.lighting_anomalous: bool = False
        self.lighting_info: dict = {}

        # Per-step cube and bin observations
        self.cube_clusters: list[dict] = []        # [{'xy', 'obs': [...], 'first_t', 'last_t', 'wave_id'}]
        self.seen_bin_xys: list[np.ndarray] = []   # known covered bin locations (to reject late partial-FOV fragments)
        self.wave_records: list[dict] = []         # peak frame snapshots per reveal wave (birth-segmented)
        self._last_cube_birth_step: int = -999
        self.cubes_at_t0: bool = False
        self.last_cube_step: int = -1
        self.last_bin_birth_step: int = -1
        self.total_front_bins: int = 0
        self.max_bins_seen: int = 0
        self.front_K: Optional[np.ndarray] = None

        # Settled layout (built once all waves finish)
        self.settled_bins: list[dict] = []         # [{'id', 'xy', 'top', 'front_bbox', 'wrist_bbox', 'cube', ...}]
        self.settled_front_rgb: Optional[np.ndarray] = None
        self.settled_front_ext: Optional[np.ndarray] = None
        self.settled_wrist_rgb: Optional[np.ndarray] = None
        self.settled_wrist_ext: Optional[np.ndarray] = None
        self.settled_wrist_K: Optional[np.ndarray] = None

    def _detect_view(self, o, cam: str, white_balance: bool = False):
        fr = pg.frame_from_obs(o, cam)
        if cam == "front" and self.front_K is not None:
            fr.K = self.front_K
        if fr.depth is None or fr.extrinsic is None:
            return None
        return pg.detect(fr, white_balance=white_balance)

    def init_from_reset(self, o, front_K=None):
        """Measure button geometry, lighting, tall occluders, and check whether cubes exist at t=0."""
        self.front_K = front_K
        anom, linfo = estimate_lighting_anomaly(o.rgb, o.q, np.concatenate([o.p, o.rpy]), o.depth, o.extrinsic)
        self.lighting_anomalous = anom
        self.lighting_info = linfo

        sc_f = self._detect_view(o, "front", white_balance=anom)
        sc_w = self._detect_view(o, "wrist", white_balance=anom)

        # Record any tall occluder pillar
        for sc in (sc_f, sc_w):
            if sc is None:
                continue
            for d in sc.dropped:
                if d.kind == "tall":
                    self.saw_tall_occluder = True
                    self.tall_obstacles.append({"xy": np.asarray(d.xy, dtype=float), "top": d.top, "length": d.length, "width": d.width})

        # Find button: geometry-first (height ~1.5-5.5 cm, largest footprint area, x < -0.05)
        # Prefer wrist detection when available (overhead view = zero oblique parallax)
        def pick_button(sc):
            if sc is None or not sc.objects:
                return None
            cands = [ob for ob in sc.objects if 0.015 <= ob.top <= 0.060]
            if not cands:
                return None
            # In Plus at t=0, only the button exists; in orig RoboMME, cubes (12-16 cm^2) also exist while button is 35-65 cm^2
            large_cands = [ob for ob in cands if ob.area >= 0.0022]
            pool = large_cands if large_cands else cands
            # Prefer left/robot side (x < -0.04) and largest area
            robot_side = [ob for ob in pool if ob.xy[0] < -0.04]
            pool = robot_side if robot_side else pool
            return max(pool, key=lambda ob: ob.area)

        bw = pick_button(sc_w)
        bf = pick_button(sc_f)
        chosen = bw if bw is not None else bf
        if chosen is not None:
            self.button_xy = np.asarray(chosen.xy, dtype=float)
            self.button_top = float(chosen.top)
            self.button_radius = float(max(0.035, 0.5 * max(chosen.length, chosen.width)))
        else:
            self.button_xy = np.array([-0.18, 0.0], dtype=float)
            self.button_top = 0.033

        if self.log:
            self.log(f"  scene_init: button_xy={np.round(self.button_xy, 4).tolist()} top={self.button_top*100:.2f}cm "
                     f"tall_occ={self.saw_tall_occluder} lighting={linfo}")

        # Ingest t=0 cubes if any (e.g., original RoboMME has cubes visible at t=0!)
        self.observe(o, force=True)
        if self.cube_clusters:
            self.cubes_at_t0 = True

    def refine_button_from_wrist(self, o):
        """Refine button XY/top from wrist depth when hovering directly over it (~z=0.14-0.20)."""
        if self.button_xy is None:
            return
        sc_w = self._detect_view(o, "wrist", white_balance=self.lighting_anomalous)
        if sc_w is None:
            return
        best, best_d = None, 0.055
        for ob in sc_w.objects:
            if 0.015 <= ob.top <= 0.060 and ob.area >= 0.0018:
                d = float(np.linalg.norm(np.asarray(ob.xy) - self.button_xy))
                if d < best_d:
                    best_d, best = d, ob
        if best is not None:
            new_xy = np.asarray(best.xy, dtype=float)
            if self.log:
                self.log(f"  button_wrist_refine: {np.round(self.button_xy,4).tolist()} -> {np.round(new_xy,4).tolist()} top={best.top*100:.2f}cm")
            self.button_xy = new_xy
            self.button_top = float(best.top)

    def _is_near_button(self, xy) -> bool:
        if self.button_xy is None:
            return False
        return float(np.linalg.norm(np.asarray(xy) - self.button_xy)) < max(0.055, self.button_radius + 0.015)

    def _is_already_bin(self, xy) -> bool:
        return any(float(np.linalg.norm(np.asarray(xy) - bxy)) < 0.045 for bxy in self.seen_bin_xys)

    def _record_bin_xy(self, xy, step: int):
        xy = np.asarray(xy, dtype=float)
        for i, bxy in enumerate(self.seen_bin_xys):
            if float(np.linalg.norm(xy - bxy)) < 0.045:
                self.seen_bin_xys[i] = 0.8 * bxy + 0.2 * xy
                return False
        self.seen_bin_xys.append(xy.copy())
        self.last_bin_birth_step = step
        return True

    def _add_cube_obs(self, xy, top, area, rgb, cam: str, step: int, wave_id: int) -> bool:
        """Add cube observation to existing cluster or create new cluster. Returns True if a NEW cluster was born."""
        xy = np.asarray(xy, dtype=float)
        cname, hsv = classify_color_rgb(rgb)
        item = {"t": step, "cam": cam, "xy": xy, "top": float(top), "area": float(area),
                "rgb": [int(x) for x in rgb], "col": cname, "hsv": hsv}
        for c in self.cube_clusters:
            if float(np.linalg.norm(xy - c["xy"])) < 0.045:
                c["obs"].append(item)
                c["last_t"] = step
                # Prefer wrist XY when available for tighter centering
                w_xys = [it["xy"] for it in c["obs"] if it["cam"] == "wrist" and it["area"] >= 0.0008]
                all_xys = [it["xy"] for it in c["obs"] if it["area"] >= 0.0008] or [it["xy"] for it in c["obs"]]
                c["xy"] = np.mean(w_xys if w_xys else all_xys, axis=0)
                return False
        self.cube_clusters.append({"xy": xy.copy(), "obs": [item], "first_t": step, "last_t": step, "wave_id": wave_id})
        return True

    def observe(self, o, force: bool = False):
        """Ingest front + wrist RGB-D at current step; track cubes, bins, waves, and tall occluders."""
        step = int(o.step)
        sc_f = self._detect_view(o, "front", white_balance=self.lighting_anomalous)
        # Only run wrist detection when wrist is above z=0.11 (below that, wrist sees only the button/floor)
        sc_w = self._detect_view(o, "wrist", white_balance=self.lighting_anomalous) if (force or o.p[2] >= 0.11) else None

        # Update tall obstacles
        talls = []
        if sc_f is not None:
            for d in sc_f.dropped:
                if d.kind == "tall":
                    self.saw_tall_occluder = True
                    talls.append({"xy": np.asarray(d.xy, dtype=float), "top": d.top, "length": d.length, "width": d.width})
        if talls:
            self.tall_obstacles = talls

        # 1) First register bins in this frame so partial-FOV bin edges are not mistaken for cubes
        bins_f = 0
        for cam, sc in (("front", sc_f), ("wrist", sc_w)):
            if sc is None:
                continue
            for ob in sc.objects:
                if self._is_near_button(ob.xy):
                    continue
                if ob.top >= 0.056 and ob.area >= 0.0014:
                    if cam == "front":
                        bins_f += 1
                    self._record_bin_xy(ob.xy, step)
        self.total_front_bins = bins_f
        self.max_bins_seen = max(self.max_bins_seen, len(self.seen_bin_xys))

        # 2) Detect cubes (height 2.0-4.4 cm, area 4-24 cm^2, not button, not already covered by a bin)
        # Birth-based wave bucketing: whenever a new cube appears >= 10 steps after the previous wave started,
        # open a fresh wave bucket so stray partial-FOV fragments never merge two distinct waves!
        cur_cubes_f, cur_cubes_w = [], []
        new_birth = False
        for cam, sc in (("front", sc_f), ("wrist", sc_w)):
            if sc is None:
                continue
            for ob in sc.objects:
                if self._is_near_button(ob.xy):
                    continue
                if self._is_already_bin(ob.xy):
                    continue
                if 0.020 <= ob.top <= 0.044 and 0.00035 <= ob.area <= 0.0024:
                    # Reject tiny partial-edge grey slivers near FOV border
                    if ob.area < 0.0007 and ob.colour.get("name") == "grey" and ob.top > 0.036:
                        continue
                    # Determine wave_id: open a new wave bucket if this is a genuinely new cube after a gap
                    is_existing = any(float(np.linalg.norm(np.asarray(ob.xy) - c["xy"])) < 0.045 for c in self.cube_clusters)
                    if not is_existing and (not self.wave_records or (step - self._last_cube_birth_step >= 10)):
                        self.wave_records.append({
                            "wave_id": len(self.wave_records) + 1,
                            "start_step": step,
                            "step": step,
                            "score_f": -1.0,
                            "score_w": -1.0,
                            "n_f": 0,
                            "n_w": 0,
                            "eef_z_w": -1.0,
                            "front_rgb": None,
                            "front_ext": None,
                            "front_K": None,
                            "wrist_rgb": None,
                            "wrist_ext": None,
                            "wrist_K": None,
                        })
                        self._last_cube_birth_step = step
                    wid = len(self.wave_records) if self.wave_records else 1
                    born = self._add_cube_obs(ob.xy, ob.top, ob.area, ob.colour.get("rgb", [128, 128, 128]), cam, step, wid)
                    if born:
                        new_birth = True
                    if cam == "front":
                        cur_cubes_f.append(ob)
                    else:
                        cur_cubes_w.append(ob)

        if cur_cubes_f or cur_cubes_w:
            self.last_cube_step = step
            if self.wave_records:
                wr = self.wave_records[-1]
                # Only update this wave's snapshots while within 34 steps of its start_step
                if step - wr["start_step"] <= 34:
                    # Independently capture the best FRONT frame and best WRIST frame for this wave!
                    # Prefer frames with more visible cubes AND higher arm (less arm occlusion in front / wider wrist FOV)
                    sf = len(cur_cubes_f) * 10.0 + min(float(o.p[2]), 0.52) * 5.0
                    if cur_cubes_f and sf > wr["score_f"]:
                        wr["score_f"] = sf
                        wr["step"] = step
                        wr["n_f"] = len(cur_cubes_f)
                        wr["front_rgb"] = o.rgb.copy()
                        wr["front_ext"] = o.extrinsic.copy()
                        wr["front_K"] = None if self.front_K is None else self.front_K.copy()
                    # Also ensure front_rgb is populated even if all cubes in this wave are behind the pillar (wrist-only wave!)
                    if wr["front_rgb"] is None:
                        wr["front_rgb"] = o.rgb.copy()
                        wr["front_ext"] = o.extrinsic.copy()
                        wr["front_K"] = None if self.front_K is None else self.front_K.copy()
                        wr["step"] = step
                    if o.wrist is not None and o.wrist_extrinsic is not None:
                        sw = len(cur_cubes_w) * 10.0 + float(o.p[2]) * 18.0
                        if (cur_cubes_w or wr["wrist_rgb"] is None) and sw > wr["score_w"]:
                            wr["score_w"] = sw
                            wr["n_w"] = len(cur_cubes_w)
                            wr["eef_z_w"] = float(o.p[2])
                            wr["wrist_rgb"] = o.wrist.copy()
                            wr["wrist_ext"] = o.wrist_extrinsic.copy()
                            wr["wrist_K"] = None if o.wrist_K is None else o.wrist_K.copy()

    def flush_active_wave(self):
        # Keep only waves that have a valid front or wrist snapshot
        self.wave_records = [w for w in self.wave_records if w.get("front_rgb") is not None or w.get("wrist_rgb") is not None]

    def finalize_settled_layout(self, obs_frames: list):
        """Build clean deduplicated settled container list (IDs 1..M) from high-vantage frames, and bind revealed cubes."""
        self.flush_active_wave()
        bin_obs = []
        last_o = obs_frames[-1]
        self.settled_front_rgb = last_o.rgb.copy()
        self.settled_front_ext = last_o.extrinsic.copy()
        if last_o.wrist is not None and last_o.wrist_extrinsic is not None:
            self.settled_wrist_rgb = last_o.wrist.copy()
            self.settled_wrist_ext = last_o.wrist_extrinsic.copy()
            self.settled_wrist_K = None if last_o.wrist_K is None else last_o.wrist_K.copy()

        for o in obs_frames:
            for cam in ("front", "wrist"):
                sc = self._detect_view(o, cam, white_balance=self.lighting_anomalous)
                if sc is None:
                    continue
                for ob in sc.objects:
                    if self._is_near_button(ob.xy):
                        continue
                    if ob.top >= 0.054 and ob.area >= 0.0012:
                        bin_obs.append({"cam": cam, "xy": np.asarray(ob.xy, dtype=float), "top": float(ob.top),
                                        "area": float(ob.area), "bbox": list(ob.bbox)})

        # Cluster bins with 4.5 cm merge radius (avoids front/wrist parallax double-counting!)
        clusters = []
        for it in bin_obs:
            matched = None
            best_d = 0.048
            for c in clusters:
                d = float(np.linalg.norm(it["xy"] - c["xy"]))
                if d < best_d:
                    best_d, matched = d, c
            if matched is None:
                clusters.append({"xy": it["xy"].copy(), "items": [it]})
            else:
                matched["items"].append(it)
                # Prefer overhead wrist XY when available for tighter physical grasp centering
                w_pts = [x["xy"] for x in matched["items"] if x["cam"] == "wrist" and x["area"] >= 0.0018]
                all_pts = [x["xy"] for x in matched["items"]]
                matched["xy"] = np.mean(w_pts if w_pts else all_pts, axis=0)

        # Also include any bin from seen_bin_xys that might currently be behind the tall occluder pillar!
        for bxy in self.seen_bin_xys:
            if not any(float(np.linalg.norm(bxy - c["xy"])) < 0.048 for c in clusters):
                clusters.append({"xy": bxy.copy(), "items": [{"cam": "hist", "xy": bxy.copy(), "top": 0.072, "area": 0.0032, "bbox": None}]})

        # Sort deterministically in image/world order (row x, then y) and assign IDs 1..M
        clusters.sort(key=lambda c: (round(float(c["xy"][0]), 2), round(float(c["xy"][1]), 2)))
        bins = []
        for idx, c in enumerate(clusters, start=1):
            xy = c["xy"]
            top = float(np.median([x["top"] for x in c["items"]]))
            # Compute front and wrist bboxes via exact projection (consistent even behind occluder)
            f_bboxes = [x["bbox"] for x in c["items"] if x["cam"] == "front" and x["bbox"] is not None]
            fb = f_bboxes[-1] if f_bboxes else _project_bin_bbox(xy, top * 0.5, self.settled_front_ext, self.front_K, half_px=11)
            wb = _project_bin_bbox(xy, top * 0.5, self.settled_wrist_ext, self.settled_wrist_K, half_px=13) if self.settled_wrist_ext is not None else None
            bins.append({"id": idx, "xy": xy, "top": top, "front_bbox": fb, "wrist_bbox": wb, "cube": None})

        # Summarize reliable cube clusters (>= 2 sightings, or >= 1 high-area sighting if brief wave)
        summary_cubes = []
        for cc in self.cube_clusters:
            obs = cc["obs"]
            if len(obs) < 2 and max(it["area"] for it in obs) < 0.0009:
                continue
            # Prefer full-area sightings (>= 8 cm^2) for color estimation so pillar-clipped edges don't skew color
            good = [it for it in obs if it["area"] >= 0.0008] or obs
            rgb_med = np.median([it["rgb"] for it in good], axis=0)
            cname, hsv = classify_color_rgb(rgb_med)
            cams = sorted(set(it["cam"] for it in obs))
            cols_per_cam = {}
            for cam in cams:
                cobs = [it for it in good if it["cam"] == cam] or [it for it in obs if it["cam"] == cam]
                cols_per_cam[cam] = classify_color_rgb(np.median([it["rgb"] for it in cobs], axis=0))[0]
            view_disagree = len(set(cols_per_cam.values())) > 1
            summary_cubes.append({
                "xy": cc["xy"],
                "color": cname,
                "rgb": [int(round(x)) for x in rgb_med],
                "hsv": hsv,
                "n_obs": len(obs),
                "cams": cams,
                "view_disagree": view_disagree,
                "wave_id": cc["wave_id"],
                "t0": cc["first_t"],
                "t1": cc["last_t"],
                "top": float(np.median([it["top"] for it in good])),
            })

        # Match each cube to its nearest settled container (within 4.8 cm)
        used_cubes = set()
        for b in bins:
            best_i, best_d = None, 0.048
            for ci, rc in enumerate(summary_cubes):
                if ci in used_cubes:
                    continue
                d = float(np.linalg.norm(b["xy"] - rc["xy"]))
                if d < best_d:
                    best_d, best_i = d, ci
            if best_i is not None:
                used_cubes.add(best_i)
                b["cube"] = summary_cubes[best_i]
                b["cube_dist"] = round(best_d, 4)

        self.settled_bins = bins
        if self.log:
            self.log(f"  settled_layout: {len(bins)} containers, {len(used_cubes)} matched to revealed cubes, {len(self.wave_records)} wave snapshots")
            for b in bins:
                c = b["cube"]
                if c:
                    self.log(f"    #{b['id']:2d} xy=({b['xy'][0]:+.3f},{b['xy'][1]:+.3f}) <- {c['color']:7s} rgb={c['rgb']} hsv={c['hsv']} n={c['n_obs']} cams={c['cams']} w={c['wave_id']}")
                else:
                    self.log(f"    #{b['id']:2d} xy=({b['xy'][0]:+.3f},{b['xy'][1]:+.3f}) <- EMPTY/UNSEEN")

    def solve_plan_geometric(self, clauses: list[dict]) -> tuple[list[int], list[str]]:
        """Derive ordered target container IDs from geometric SceneMemory and return (ids, uncertainty_reasons)."""
        reasons = []
        plan_ids = []
        used = set()
        for cl in clauses:
            col = cl["color"]
            mode = cl["mode"]
            matches = [b for b in self.settled_bins if b["cube"] is not None and b["cube"]["color"] == col and b["id"] not in used]
            if not matches:
                reasons.append(f"no geometric match for requested color {col!r}")
                continue
            if mode == "all":
                # Pick closest-first or deterministic ID order
                for b in matches:
                    plan_ids.append(b["id"])
                    used.add(b["id"])
            elif mode == "count" and cl.get("count"):
                k = int(cl["count"])
                if len(matches) < k:
                    reasons.append(f"only {len(matches)}/{k} matches for {col!r}")
                for b in matches[:k]:
                    plan_ids.append(b["id"])
                    used.add(b["id"])
            else:
                # Single requested container
                if len(matches) > 1:
                    reasons.append(f"multiple ({len(matches)}) containers matched single clause {col!r}")
                # Prefer highest observation count & margin
                matches.sort(key=lambda b: (-b["cube"]["n_obs"], -b["cube"]["hsv"]["margin_deg"]))
                plan_ids.append(matches[0]["id"])
                used.add(matches[0]["id"])

        # Evidence self-checks across all bound containers
        if self.lighting_anomalous:
            reasons.append(f"lighting anomaly detected ({self.lighting_info})")
        for b in self.settled_bins:
            c = b["cube"]
            if c is None:
                continue
            if c["view_disagree"]:
                reasons.append(f"container #{b['id']} front/wrist color disagreement")
            if c["hsv"]["margin_deg"] < 8.0 and c["color"] in {cl["color"] for cl in clauses}:
                reasons.append(f"container #{b['id']} ({c['color']}) near hue boundary ({c['hsv']['margin_deg']} deg)")
        n_empty = sum(1 for b in self.settled_bins if b["cube"] is None)
        if n_empty > 0 and self.saw_tall_occluder:
            reasons.append(f"{n_empty} container(s) had no depth cube sighting with tall occluder present")
        return plan_ids, reasons


# --------------------------------------------------------------------------- Premises
class TargetContainerPresentPremise(Premise):
    """Checks that the current target container is still present near its expected XY."""
    name = "target_container_present"
    cost = 0
    stale_after = None

    def __init__(self, target_xy, front_K=None, radius=0.055):
        self.xy = np.asarray(target_xy, dtype=float)
        self.front_K = front_K
        self.radius = radius
        self.active = False

    def set_target(self, xy, active: bool = True):
        self.xy = np.asarray(xy, dtype=float)
        self.active = active

    def check(self, o, step):
        if not self.active:
            return Check(OK)
        # Only check when wrist is above z=0.14 over the target or every 8 steps in front view
        if step % 8 != 0:
            return Check(OK)
        try:
            fr = pg.frame_from_obs(o, "front")
            if self.front_K is not None:
                fr.K = self.front_K
            sc = pg.detect(fr)
            # If target is occluded by arm or pillar, return UNKNOWN rather than BROKEN
            if np.linalg.norm(o.p[:2] - self.xy) < 0.08 and o.p[2] < 0.16:
                return Check(UNKNOWN, "arm near target")
            for ob in sc.objects:
                if ob.top >= 0.050 and float(np.linalg.norm(np.asarray(ob.xy) - self.xy)) <= self.radius:
                    return Check(OK)
            return Check(UNKNOWN, "target bin not visible in front (may be occluded)")
        except Exception:
            return Check(UNKNOWN, "check error")

    def resolve(self, window):
        return None

    def best_guess(self, window):
        return Resolution(True, self.xy.tolist(), "stay_at_known_bin_xy")


# --------------------------------------------------------------------------- Main Task Field
class ButtonUnmaskField:
    """Active-perception multi-stage task field for ButtonUnmask."""

    def __init__(self, ctx, mem: SceneMemory, clauses: list[dict], parse_clean: bool):
        self.ctx = ctx
        self.log = ctx.log
        self.mem = mem
        self.clauses = clauses
        self.parse_clean = parse_clean
        self.opts = ctx.opts or {}
        self.vlm_effort = str(self.opts.get("vlm_effort", "high"))
        self.vlm_timeout = int(self.opts.get("vlm_timeout", 100))
        self.vlm_max_seconds = float(self.opts.get("vlm_max_seconds", 400))
        self.proactive_vlm = bool(self.opts.get("proactive_vlm", True))
        self.vlm_spent_s = 0.0

        # Phase state machine:
        #   watch_w1 -> press_align -> press_stroke -> retract_watch ->
        #   (bind + proactive VLM) -> per target: approach -> grasp -> lift -> [putdown_lower -> putdown_release -> putdown_retreat] -> done
        self.phase = "watch_w1"
        self.phase_step = 0
        self._changed = True

        # Button press tracking
        self.button_pressed = False
        self.press_dwell = 0
        self.press_stall = 0
        self.prev_z = float(ctx.reset["eef"][2]) if ctx.reset.get("eef") is not None else 0.52
        self.press_contact_seen = False

        # Watch / settle tracking
        self._settle_obs_buf = []
        self.watch_ready_step = None

        # Target execution tracking
        self.target_ids: list[int] = []
        self.target_idx: int = 0
        self.cur_target_xy: Optional[np.ndarray] = None
        self.grasp_xy: Optional[np.ndarray] = None
        self.prev_finger: float = 0.04
        self.grasp_hold_steps: int = 0
        self.grasp_hover_steps: int = 0
        self.grasp_empty_steps: int = 0
        self.lift_hold_steps: int = 0
        self.release_steps: int = 0
        self.pregrasp_done: bool = False
        self.pregrasp_count: int = 0
        self.done_retry_count: int = 0
        self.cur_approach_name: str = "center"
        self.approach_offset: np.ndarray = np.zeros(2, dtype=float)
        self.fail_counter = pr.FailureCounter(reperceive_after=2, give_up_after=6, log=ctx.log)
        self.fallback_ladder = pr.FallbackLadder(log=ctx.log)

        # Diagnostics for ledger
        self.vlm_summary: list[dict] = []
        self.binding_route: str = "pending"
        self.binding_reasons: list[str] = []
        self.press_registered_step: Optional[int] = None

        # Premise monitor
        self.target_premise = TargetContainerPresentPremise([0.0, 0.0], front_K=mem.front_K)
        self.monitor = PremiseMonitor(
            [self.target_premise],
            step_limit=ctx.step_limit,
            reserve=int(self.opts.get("reserve_steps", 160)),
            rebuild=self._rebuild,
            on_resolved=self._on_resolved,
            log=ctx.log,
            trace=ctx.trace,
        )

        # Build initial stage
        self._stage = self._build_stage()

    # ---- helpers
    def _non_target_bumps(self, exclude_id: Optional[int] = None, include_button: bool = True) -> list[Bump]:
        """Always construct FRESH Bump objects per stage (Stage.__post_init__ mutates kappa in place)."""
        bumps = []
        for b in self.mem.settled_bins:
            if exclude_id is not None and b["id"] == exclude_id:
                continue
            xy = b["xy"]
            top = max(0.072, float(b.get("top", 0.072)))
            # 3.9cm half-width protects down to ~6.8cm tight packing without blocking vertical descent on target
            bumps.append(Bump(f"bin_{b['id']}", np.array([xy[0], xy[1], top * 0.5]), np.array([0.039, 0.039, top * 0.65 + 0.02]), weight=1.2))
        if include_button and self.mem.button_xy is not None:
            bxy = self.mem.button_xy
            bumps.append(Bump("button", np.array([bxy[0], bxy[1], 0.02]), np.array([0.045, 0.045, 0.04]), weight=0.8))
        for ti, obs in enumerate(self.mem.tall_obstacles):
            xy = obs["xy"]
            bumps.append(Bump(f"tall_{ti}", np.array([xy[0], xy[1], 0.15]), np.array([0.06, 0.06, 0.18]), weight=1.5))
        return bumps

    def _build_stage(self) -> Stage:
        bxy = self.mem.button_xy if self.mem.button_xy is not None else np.array([-0.18, 0.0])
        btop = float(self.mem.button_top)

        if self.phase == "watch_w1":
            # Stay high overhead (z=0.45) centered slightly toward the button so wrist FOV covers entire table
            g = np.array([0.5 * (-0.06 + bxy[0]), 0.5 * bxy[1], 0.45])
            return Stage("watch_w1", g, [0.02, 0.02, 0.02], Workspace(g, 0.0, 0.0), [], prompt=self.ctx.instruction, gripper=1.0, transit_z=0.45)

        if self.phase == "press_align":
            g = np.array([bxy[0], bxy[1], 0.14])
            return Stage("press_align", g, [0.02, 0.02, 0.02], Workspace(g, 0.0, 0.0), [], prompt=self.ctx.instruction, gripper=-1.0, transit_z=0.25)

        if self.phase == "press_stroke":
            press_z = max(0.012, btop - 0.015)
            g = np.array([bxy[0], bxy[1], press_z])
            return Stage("press_stroke", g, [0.025, 0.025, 0.025], Workspace(g, 0.0, 0.0), [], prompt=self.ctx.instruction, gripper=-1.0, transit_z=0.20, floor_z=0.010)

        if self.phase == "retract_watch":
            # High overhead vantage centered over the workspace (maximum wrist FOV behind tall pillar!)
            g = np.array([-0.04, 0.0, 0.45])
            return Stage("retract_watch", g, [0.02, 0.02, 0.02], Workspace(g, 0.0, 0.0), [], prompt=self.ctx.instruction, gripper=1.0, transit_z=0.45)

        if self.cur_target_xy is not None:
            tx, ty = float(self.cur_target_xy[0]), float(self.cur_target_xy[1])
            tid = self.target_ids[self.target_idx] if self.target_idx < len(self.target_ids) else None
            bumps = self._non_target_bumps(exclude_id=tid, include_button=True)

            if self.phase == "approach":
                g = np.array([tx + self.approach_offset[0], ty + self.approach_offset[1], 0.20])
                return Stage(f"approach_{self.target_idx}", g, [0.02, 0.02, 0.02], Workspace(g, 0.0, 0.0), bumps, prompt=GRASP_PROMPT, gripper=1.0, transit_z=0.22)

            if self.phase == "pregrasp":
                # Open-gripper vertical pre-position if pi0.5 hovers too high; slightly lower on retries after empty-air close
                pz = 0.105 if (tid is not None and self.fail_counter.count(tid) >= 1) else 0.110
                g = np.array([tx + self.approach_offset[0], ty + self.approach_offset[1], pz])
                return Stage(f"pregrasp_{self.target_idx}", g, [0.02, 0.02, 0.02], Workspace(g, 0.0, 0.0), bumps, prompt=GRASP_PROMPT, gripper=1.0, transit_z=0.22)

            if self.phase == "grasp":
                g = np.array([tx, ty, 0.064])
                # Tight XY guarded workspace around ONLY the target container; z_max=0.22 allows pi0.5's grasp-and-lift chunk!
                w = Workspace(np.array([tx, ty, 0.064]), radius=0.042, z_max=0.22, guard=0.12)
                return Stage(f"grasp_{self.target_idx}", g, [0.02, 0.02, 0.02], w, bumps, prompt=GRASP_PROMPT, gripper=1.0, transit_z=0.22)

            # Strictly vertical lift & putdown over actual grasp XY (zero lateral drag into close neighbors!)
            gx = float(self.grasp_xy[0]) if self.grasp_xy is not None else tx
            gy = float(self.grasp_xy[1]) if self.grasp_xy is not None else ty

            if self.phase == "lift":
                g = np.array([gx, gy, 0.215])
                return Stage(f"lift_{self.target_idx}", g, [0.02, 0.02, 0.02], Workspace(g, 0.0, 0.0), bumps, prompt=GRASP_PROMPT, gripper=-1.0, transit_z=0.22)

            if self.phase == "putdown_lower":
                g = np.array([gx, gy, 0.068])
                return Stage(f"putdown_lower_{self.target_idx}", g, [0.02, 0.02, 0.02], Workspace(g, 0.0, 0.0), bumps, prompt=GRASP_PROMPT, gripper=-1.0, transit_z=0.22)

            if self.phase == "putdown_release":
                g = np.array([gx, gy, 0.070])
                return Stage(f"putdown_release_{self.target_idx}", g, [0.02, 0.02, 0.02], Workspace(g, 0.0, 0.0), bumps, prompt=GRASP_PROMPT, gripper=1.0, transit_z=0.22)

            if self.phase == "putdown_retreat":
                g = np.array([gx, gy, 0.215])
                return Stage(f"putdown_retreat_{self.target_idx}", g, [0.02, 0.02, 0.02], Workspace(g, 0.0, 0.0), bumps, prompt=GRASP_PROMPT, gripper=1.0, transit_z=0.22)

        # Done / hold
        g = np.array([0.0, 0.0, 0.24]) if self.cur_target_xy is None else np.array([float(self.cur_target_xy[0]), float(self.cur_target_xy[1]), 0.225])
        return Stage("done", g, [0.02, 0.02, 0.02], Workspace(g, 0.0, 0.0), [], prompt=GRASP_PROMPT, gripper=-1.0, transit_z=0.24)

    def _set_phase(self, new_phase: str):
        self.phase = new_phase
        self.phase_step = 0
        self._stage = self._build_stage()
        self._changed = True

    def _set_current_target(self, idx: int):
        self.target_idx = idx
        if idx < len(self.target_ids):
            tid = self.target_ids[idx]
            b = next((x for x in self.mem.settled_bins if x["id"] == tid), None)
            if b is not None:
                self.cur_target_xy = np.asarray(b["xy"], dtype=float)
                self.grasp_xy = self.cur_target_xy.copy()
                self.target_premise.set_target(self.cur_target_xy, active=True)
                self.grasp_hold_steps = 0
                self.grasp_hover_steps = 0
                self.grasp_empty_steps = 0
                self.lift_hold_steps = 0
                self.release_steps = 0
                self.pregrasp_done = False
                self.pregrasp_count = 0
                self.done_retry_count = 0
                self.cur_approach_name = "center"
                self.approach_offset = np.zeros(2, dtype=float)
                return True
        self.target_premise.set_target([0.0, 0.0], active=False)
        return False

    def _refine_target_xy_from_wrist(self, o, expanded: bool = False):
        """When hovering at z~0.20 directly over target container, refine XY using overhead wrist (and front if expanded)."""
        if self.cur_target_xy is None:
            return
        tid = self.target_ids[self.target_idx] if self.target_idx < len(self.target_ids) else None
        other_xys = [b["xy"] for b in self.mem.settled_bins if b["id"] != tid]
        max_r = 0.095 if expanded else 0.042
        min_top = 0.044 if expanded else 0.052
        cams = ("wrist", "front") if expanded else ("wrist",)
        best, best_d = None, max_r
        for cam in cams:
            sc = self.mem._detect_view(o, cam, white_balance=self.mem.lighting_anomalous)
            if sc is None:
                continue
            for ob in sc.objects:
                if ob.top >= min_top and ob.area >= 0.0014:
                    oxy = np.asarray(ob.xy, dtype=float)
                    # Reject detections that clearly belong to a DIFFERENT known container
                    if any(float(np.linalg.norm(oxy - o2)) < 0.042 for o2 in other_xys):
                        continue
                    d = float(np.linalg.norm(oxy - self.cur_target_xy))
                    if d < best_d:
                        best_d, best = d, ob
        if best is not None:
            new_xy = np.asarray(best.xy, dtype=float)
            if float(np.linalg.norm(new_xy - self.cur_target_xy)) > 0.003:
                if self.log:
                    self.log(f"  target_refine ({'expanded' if expanded else 'wrist'}) #{tid}: {np.round(self.cur_target_xy,4).tolist()} -> {np.round(new_xy,4).tolist()}")
                self.cur_target_xy = new_xy
                self.target_premise.set_target(self.cur_target_xy, active=True)

    def _is_target_still_on_table(self, o, xy: Optional[np.ndarray] = None) -> bool:
        """Closed-loop lift verification: check front depth to ensure the target container actually left the table."""
        ref = self.cur_target_xy if xy is None else xy
        if ref is None:
            return False
        try:
            sc_f = self.mem._detect_view(o, "front", white_balance=self.mem.lighting_anomalous)
            if sc_f is None:
                return False
            for ob in sc_f.objects:
                if ob.top >= 0.056 and ob.area >= 0.0015:
                    if float(np.linalg.norm(np.asarray(ob.xy) - ref)) <= 0.038:
                        return True
            return False
        except Exception:
            return False


    def _pick_retry_offset(self, tid: int):
        """Cycle small XY offsets via plus_retry.FailureCounter so retries never repeat an identical stuck hover."""
        offset_map = {
            "center": np.array([0.0, 0.0]),
            "offset_px": np.array([0.010, 0.0]),
            "offset_nx": np.array([-0.010, 0.0]),
            "offset_py": np.array([0.0, 0.010]),
            "offset_ny": np.array([0.0, -0.010]),
        }
        nxt = self.fail_counter.next_approach(tid, list(offset_map.keys())) or "center"
        self.cur_approach_name = nxt
        self.approach_offset = offset_map.get(nxt, np.zeros(2))
        return nxt

    # ---- Proactive High-Effort VLM Verification
    def _should_call_vlm(self, geo_ids: list[int], geo_reasons: list[str]) -> tuple[bool, list[str]]:
        triggers = list(geo_reasons)
        if not self.parse_clean:
            triggers.append("instruction_parse_uncertain")
        if not geo_ids:
            triggers.append("no_geometric_targets")
        if self.proactive_vlm:
            if self.mem.saw_tall_occluder:
                triggers.append("proactive:tall_occluder")
            if len(self.mem.wave_records) > 1:
                triggers.append(f"proactive:multi_wave({len(self.mem.wave_records)})")
            if any(cl["mode"] != "one" for cl in self.clauses):
                triggers.append("proactive:quantifier_all_or_count")
            if len(self.mem.settled_bins) >= 6:
                triggers.append(f"proactive:clutter({len(self.mem.settled_bins)}_bins)")
            non_rgb = [cl["color"] for cl in self.clauses if cl["color"] not in ("red", "green", "blue")]
            if non_rgb:
                triggers.append(f"proactive:non_rgb_target({non_rgb})")
        return bool(triggers), triggers

    def _call_vlm_binding(self, geo_ids: list[int], triggers: list[str]) -> Optional[dict]:
        """Unbiased high-effort VLM binding using multi-view settled + wave frames + per-container crops."""
        if len(self.ctx.calls) >= self.ctx.max_calls:
            if self.log:
                self.log("  vlm_binding skipped: call budget used")
            return None
        if self.vlm_spent_s + 30.0 > self.vlm_max_seconds:
            if self.log:
                self.log("  vlm_binding skipped: wall-time budget used")
            return None

        bins = self.mem.settled_bins
        if not bins or self.mem.settled_front_rgb is None:
            return None

        images = []
        img_desc = []
        f_boxes = [(b["id"], b["front_bbox"]) for b in bins if b.get("front_bbox") is not None]
        images.append(("settled_front.png", _draw_numbered_overlay(self.mem.settled_front_rgb, f_boxes, scale=3, title="SETTLED FRONT (IDs 1..M)")))
        img_desc.append("settled_front.png: current front camera view with every container boxed and numbered.")

        if self.mem.settled_wrist_rgb is not None:
            w_boxes = [(b["id"], b["wrist_bbox"]) for b in bins if b.get("wrist_bbox") is not None]
            if w_boxes:
                images.append(("settled_wrist.png", _draw_numbered_overlay(self.mem.settled_wrist_rgb, w_boxes, scale=3, title="SETTLED WRIST OVERHEAD (same IDs)")))
                img_desc.append("settled_wrist.png: current overhead wrist camera view showing the SAME container IDs (sees behind any tall pillar).")

        for wi, w in enumerate(self.mem.wave_records[:5], start=1):
            wf_boxes = []
            ww_boxes = []
            for b in bins:
                fb = _project_bin_bbox(b["xy"], 0.017, w["front_ext"], w.get("front_K"), half_px=10)
                if fb is not None:
                    wf_boxes.append((b["id"], fb))
                if w.get("wrist_rgb") is not None and w.get("wrist_ext") is not None:
                    wb = _project_bin_bbox(b["xy"], 0.017, w["wrist_ext"], w.get("wrist_K"), half_px=12)
                    if wb is not None:
                        ww_boxes.append((b["id"], wb))
            im_w = _make_wave_side_by_side(
                w["front_rgb"], w.get("wrist_rgb"), wf_boxes, ww_boxes,
                f"WAVE {wi} FRONT (step {w['step']})", f"WAVE {wi} WRIST (step {w['step']})", scale=2
            )
            images.append((f"wave{wi}.png", im_w))
            img_desc.append(f"wave{wi}.png: reveal wave {wi} (LEFT: front camera, RIGHT: overhead wrist camera). Cyan boxes mark where each numbered container sits.")

        crop_im = _make_container_crop_sheet(bins, self.mem.settled_front_rgb, self.mem.wave_records)
        if crop_im is not None:
            images.append(("crops.png", crop_im))
            img_desc.append("crops.png: per-container close-ups across [NOW | W1 Front | W1 Wrist | W2 Front | W2 Wrist | ...]. Yellow crosshair is the exact container center.")

        # Factual depth sensor metadata ONLY (do NOT anchor on heuristic color guesses or raw RGB!)
        sensor_lines = []
        for b in bins:
            c = b["cube"]
            if c is not None:
                sensor_lines.append(
                    f"  #{b['id']}: world xy=({b['xy'][0]:+.3f}, {b['xy'][1]:+.3f}), cube detected by depth in wave {c['wave_id']} "
                    f"(steps {c['t0']}..{c['t1']}, cameras={c['cams']}, top={c['top']*100:.1f}cm)"
                )
            else:
                sensor_lines.append(
                    f"  #{b['id']}: world xy=({b['xy'][0]:+.3f}, {b['xy'][1]:+.3f}), NO cube detected by depth in any wave (likely empty or fully occluded)"
                )

        prompt = (
            "You are a precision visual perception judge for a tabletop robot task (ButtonUnmask).\n"
            "Cubes appeared on the table in one or more waves, and then identical opaque containers (typically white, though container color may vary) covered them.\n"
            "A tall grey pillar may block parts of the front camera view; the overhead WRIST camera sees behind the pillar.\n"
            "Picking a wrong container causes immediate episode failure, so inspect EVERY container carefully.\n\n"
            f"Task instruction:\n  {self.ctx.instruction}\n\n"
            "Images provided, in order:\n"
            + "\n".join(f"  {i+1}. {d}" for i, d in enumerate(img_desc))
            + "\n\nFactual depth-sensor table (container IDs and when a cube-height object was seen at that position):\n"
            + "\n".join(sensor_lines)
            + "\n\nInstructions:\n"
            "1. Examine BOTH the wave frames (front AND wrist!) and the zoomed per-container crops in crops.png.\n"
            "2. For EVERY container ID 1..M, identify the true color of the cube that appeared under its crosshair in any wave "
            "(red, orange, yellow, green, cyan, blue, purple, pink, white, grey, black, or 'empty' if no cube ever appeared there).\n"
            "   - Distinguish warm orange vs bright lemon-yellow vs red carefully.\n"
            "   - Distinguish bright off-white cubes ('white') vs mid-grey ('grey') vs dark charcoal ('black').\n"
            "   - If the front view of a container is blocked by the grey pillar, read its cube color from the WRIST view crop!\n"
            "   - Remember lighting may be dim or tinted: compare colors relative to the table and neutral containers.\n"
            "3. Follow the exact order in the task instruction to produce `ordered_target_ids`.\n"
            "   - If a clause says 'all containers hiding <color> cubes', include EVERY container hiding a cube of that color.\n"
            "   - Do NOT include the button; only container IDs from 1..M.\n"
            "4. Return strict JSON matching the schema.\n"
        )

        save_dir = self.ctx.out / "vlm_binding"
        out, usage, dt, err = call_broker_json(
            prompt, images, VLM_BINDING_SCHEMA,
            effort=self.vlm_effort, timeout=self.vlm_timeout,
            req_id=f"bind_s{len(self.ctx.calls)}", save_dir=save_dir, log=self.log,
        )
        self.vlm_spent_s += dt
        self.ctx.calls.append({"kind": "vlm_binding", "effort": self.vlm_effort, "latency_s": round(dt, 2),
                               "usage": usage, "error": err, "triggers": triggers, "out": out})
        self.vlm_summary.append({"kind": "vlm_binding", "dt": round(dt, 1), "err": err, "triggers": triggers,
                                 "ids": None if not out else out.get("ordered_target_ids"),
                                 "conf": None if not out else out.get("confidence")})
        return out

    def _call_vlm_tiebreaker(self, geo_ids: list[int], vlm_ids: list[int]) -> Optional[dict]:
        """Focused 5x zoomed high-effort tie-breaker when initial VLM disagrees with non-empty geometric binding."""
        if len(self.ctx.calls) >= self.ctx.max_calls or self.vlm_spent_s + 30.0 > self.vlm_max_seconds:
            return None
        focus_set = sorted(set(geo_ids) | set(vlm_ids))
        focus_bins = [b for b in self.mem.settled_bins if b["id"] in focus_set]
        if not focus_bins or self.mem.settled_front_rgb is None:
            return None
        crop_hi = _make_container_crop_sheet(focus_bins, self.mem.settled_front_rgb, self.mem.wave_records, half=16, scale=5)
        if crop_hi is None:
            return None
        prompt = (
            "Two perception readings disagreed on which containers to pick up for this ButtonUnmask task.\n"
            f"Task instruction:\n  {self.ctx.instruction}\n\n"
            f"Candidate sequence A (depth+HSV tracker): {geo_ids}\n"
            f"Candidate sequence B (first visual pass): {vlm_ids}\n\n"
            "The image shows 5x zoomed close-ups of ONLY the disputed container IDs across [NOW | W1F | W1W | W2F | W2W | ...].\n"
            "Yellow crosshairs mark each container's exact center. Inspect every disputed ID carefully in BOTH Front (F) and Wrist (W) crops "
            "and decide the TRUE ordered list of container IDs to pick up (you may choose A, B, or a corrected subset/order of these IDs).\n"
            "Return strict JSON matching the schema.\n"
        )
        save_dir = self.ctx.out / "vlm_binding"
        out, usage, dt, err = call_broker_json(
            prompt, [("disputed_5x_crops.png", crop_hi)], VLM_BINDING_SCHEMA,
            effort=self.vlm_effort, timeout=self.vlm_timeout,
            req_id=f"tiebreak_s{len(self.ctx.calls)}", save_dir=save_dir, log=self.log,
        )
        self.vlm_spent_s += dt
        self.ctx.calls.append({"kind": "vlm_tiebreak", "effort": self.vlm_effort, "latency_s": round(dt, 2),
                               "usage": usage, "error": err, "out": out})
        self.vlm_summary.append({"kind": "vlm_tiebreak", "dt": round(dt, 1), "err": err,
                                 "ids": None if not out else out.get("ordered_target_ids"),
                                 "conf": None if not out else out.get("confidence")})
        return out

    def _finalize_binding(self):
        """Run geometric binding, evidence self-checks, and proactive high-effort VLM verification."""
        self.mem.finalize_settled_layout(self._settle_obs_buf)
        geo_ids, geo_reasons = self.mem.solve_plan_geometric(self.clauses)
        call_vlm, triggers = self._should_call_vlm(geo_ids, geo_reasons)
        self.binding_reasons = triggers

        valid_ids = {b["id"] for b in self.mem.settled_bins}
        final_ids = list(geo_ids)
        route = "geometry_verified"

        if call_vlm:
            if self.log:
                self.log(f"  proactive/triggered VLM binding (effort={self.vlm_effort}): triggers={triggers}, geo_ids={geo_ids}")
            vlm_out = self._call_vlm_binding(geo_ids, triggers)
            if vlm_out and isinstance(vlm_out.get("ordered_target_ids"), list):
                v_ids = [int(x) for x in vlm_out["ordered_target_ids"] if int(x) in valid_ids]
                seen, v_uniq = set(), []
                for x in v_ids:
                    if x not in seen:
                        seen.add(x)
                        v_uniq.append(x)
                if v_uniq:
                    if v_uniq == geo_ids:
                        route = "vlm_agrees_with_geo"
                        final_ids = v_uniq
                    else:
                        if self.log:
                            self.log(f"  VLM vs GEO DISAGREEMENT: vlm={v_uniq} (conf={vlm_out.get('confidence')}) vs geo={geo_ids}; reason={vlm_out.get('reason')}")
                        # When BOTH geo and VLM produced non-empty conflicting plans, run 1 focused 5x tie-breaker!
                        if geo_ids and set(v_uniq) != set(geo_ids):
                            tb = self._call_vlm_tiebreaker(geo_ids, v_uniq)
                            if tb and isinstance(tb.get("ordered_target_ids"), list):
                                tb_ids = [int(x) for x in tb["ordered_target_ids"] if int(x) in valid_ids]
                                seen2, tb_uniq = set(), []
                                for x in tb_ids:
                                    if x not in seen2:
                                        seen2.add(x)
                                        tb_uniq.append(x)
                                if tb_uniq:
                                    final_ids = tb_uniq
                                    route = "vlm_tiebreak_resolved"
                                    self.target_ids = final_ids
                                    self.binding_route = route
                                    if self.log:
                                        self.log(f"  FINAL BINDING [{route}]: target_ids={self.target_ids} (geo={geo_ids}, vlm1={v_uniq})")
                                    return
                        if vlm_out.get("confidence") in ("high", "medium") or not geo_ids or self.mem.lighting_anomalous or not self.parse_clean:
                            route = "vlm_override"
                            final_ids = v_uniq
                        else:
                            route = "geo_kept_over_low_conf_vlm"
                            final_ids = geo_ids
                else:
                    route = "geo_fallback_vlm_empty"
            else:
                route = "geo_fallback_vlm_failed"

        if not final_ids and self.mem.settled_bins:
            # Last-resort memory-preserving fallback: pick first container(s) that had a cube sighting
            non_empty = [b["id"] for b in self.mem.settled_bins if b["cube"] is not None]
            final_ids = non_empty[:max(1, len(self.clauses))] or [self.mem.settled_bins[0]["id"]]
            route = "memory_guess_fallback"

        self.target_ids = final_ids
        self.binding_route = route
        if self.log:
            self.log(f"  FINAL BINDING [{route}]: target_ids={self.target_ids} (geo={geo_ids})")

    # ---- premise monitor callbacks
    def _rebuild(self, window, info):
        return None, []

    def _on_resolved(self, name, res):
        pass

    # ---- runtime interface
    def stage(self) -> Stage:
        return self._stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def forced_plan(self, o):
        """Channel-potential motions on field.py with empty W_k; grasp closure strictly belongs to pi0.5."""
        if self.phase == "grasp":
            return None
        stage = self._stage
        # Choose smooth continuous channel segments matching expert kinematics (max ~0.015 m/step)
        # Longer segments avoid PD-controller restart lag; stage_changed() clears plan immediately on transition.
        if self.phase == "press_align":
            pts, _ = correction_path(stage, o.p, steps=20, max_step=0.016, budget=0.35)
            return {"name": "press_align", "points": pts, "grippers": [-1.0] * len(pts)}
        if self.phase == "press_stroke":
            pts, _ = correction_path(stage, o.p, steps=16, max_step=0.015, budget=0.22)
            return {"name": "press_button contact", "points": pts, "grippers": [-1.0] * len(pts)}
        if self.phase == "putdown_release":
            pts = np.repeat(o.p[None, :], 8, axis=0)
            return {"name": "putdown_release", "points": pts, "grippers": [1.0] * len(pts)}
        if self.phase == "watch_w1":
            pts, _ = correction_path(stage, o.p, steps=16, max_step=0.016, budget=0.28)
            return {"name": self.phase, "points": pts, "grippers": [stage.gripper] * len(pts)}
        if self.phase == "retract_watch":
            # Fast vertical retract back to z=0.45 overhead vantage to maximize Wave 2 wrist coverage!
            pts, _ = correction_path(stage, o.p, steps=16, max_step=0.018, budget=0.30)
            return {"name": self.phase, "points": pts, "grippers": [stage.gripper] * len(pts)}
        if self.phase in ("approach", "pregrasp", "lift", "putdown_lower", "putdown_retreat", "done"):
            pts, _ = correction_path(stage, o.p, steps=14, max_step=0.015, budget=0.22)
            return {"name": self.phase, "points": pts, "grippers": [stage.gripper] * len(pts)}
        return None

    def gripper(self, o, cmd: float) -> float:
        """Keep gripper strictly closed during press/lift/putdown_lower and strictly open during approach/pregrasp/release."""
        if self.phase in ("press_align", "press_stroke", "lift", "putdown_lower"):
            return -1.0
        if self.phase == "retract_watch":
            return -1.0 if float(o.p[2]) < 0.12 else 1.0
        if self.phase in ("watch_w1", "approach", "pregrasp", "putdown_release", "putdown_retreat"):
            return 1.0
        return cmd

    def update(self, o) -> list[str]:
        ev = []
        step = int(o.step)
        self.phase_step += 1

        # Continuously perceive during reveal phases (every 2 steps, or every step near wave transitions)
        if self.phase in ("watch_w1", "press_align", "press_stroke", "retract_watch"):
            if step % 2 == 0 or (step - self.mem.last_cube_step <= 4) or step in (12, 13, 43, 44, 45, 56, 57, 87, 88, 89, 100, 101, 131, 132):
                self.mem.observe(o)

        # ---- Phase 1: watch_w1 (high overhead vantage for early Wave 1 / orig RoboMME cubes)
        if self.phase == "watch_w1":
            # Original RoboMME has cubes at t=0 -> 10 steps is plenty.
            # Plus: wait until Wave 1 cubes have been seen for >=5 steps after first appearance (normally t=12+5=17),
            # or adapt up to t=28 if Wave 1 is delayed (still pressing by ~t=63, well before deadline 89)!
            if self.mem.cubes_at_t0:
                ready_w1 = (step >= 10)
            else:
                first_t = min((c["first_t"] for c in self.mem.cube_clusters), default=-1)
                ready_w1 = ((first_t >= 0 and step >= max(17, first_t + 5)) or step >= 28)
            if ready_w1:
                self._set_phase("press_align")
                ev.append(f"watch_w1 done at step {step} -> press_align")

        # ---- Phase 2: press_align (descend to z=0.14 above button with gripper closing, refine button XY from wrist)
        elif self.phase == "press_align":
            bxy = self.mem.button_xy
            dist_xy = float(np.linalg.norm(o.p[:2] - bxy))
            if (dist_xy < 0.014 and o.p[2] <= 0.155 and o.finger < 0.008) or self.phase_step >= 26 or step >= 56:
                self.mem.refine_button_from_wrist(o)
                self.press_dwell = 0
                self.press_stall = 0
                self.press_contact_seen = False
                self._set_phase("press_stroke")
                ev.append(f"press_align done (xy_err={dist_xy*100:.1f}cm, z={o.p[2]:.3f}) -> press_stroke")

        # ---- Phase 3: press_stroke (single clean vertical full-stroke press before step-90 deadline)
        elif self.phase == "press_stroke":
            btop = float(self.mem.button_top)
            dz = abs(float(o.p[2]) - self.prev_z)
            if o.p[2] <= btop - 0.006:
                self.press_contact_seen = True
                self.press_dwell += 1
            elif o.p[2] <= btop - 0.003 and dz < 0.0008:
                self.press_contact_seen = True
                self.press_stall += 1
            else:
                self.press_stall = 0

            done_press = (self.press_dwell >= 4) or (self.press_stall >= 5) or (self.phase_step >= 30) or (step >= 86)
            if done_press:
                self.button_pressed = True
                self.press_registered_step = step
                self._set_phase("retract_watch")
                ev.append(f"button pressed at step {step} (z={o.p[2]:.4f}, btn_top={btop:.4f}, dwell={self.press_dwell}, stall={self.press_stall}) -> retract_watch")

        # ---- Phase 4: retract_watch (return immediately to z=0.45 overhead vantage and wait for all waves to settle)
        elif self.phase == "retract_watch":
            # Keep last 3 high-vantage frames for multi-frame settled layout fitting
            if o.p[2] >= 0.30:
                self._settle_obs_buf.append(o)
                if len(self._settle_obs_buf) > 4:
                    self._settle_obs_buf.pop(0)

            quiet_cubes = step - self.mem.last_cube_step if self.mem.last_cube_step >= 0 else step
            quiet_bins = step - self.mem.last_bin_birth_step if self.mem.last_bin_birth_step >= 0 else step
            high_enough = o.p[2] >= 0.36

            if self.mem.cubes_at_t0:
                # Original RoboMME: all bins drop at t=32 -> ready once high, bins seen, and quiet >= 14 steps (step >= 52)
                min_ready = (step >= 52) and (len(self.mem.seen_bin_xys) >= 2) and (quiet_cubes >= 14) and (quiet_bins >= 12)
            else:
                # Plus staggered waves: wait >= 18 quiet steps after last cube & last bin birth, and step >= 106
                min_ready = (step >= 106) and (len(self.mem.seen_bin_xys) >= 2) and (quiet_cubes >= 18) and (quiet_bins >= 16)

            # Extra safety: if any requested color hasn't been seen yet, wait up to 32 extra steps in case of a delayed wave
            if min_ready and step < 190:
                seen_colors = {classify_color_rgb(np.median([it["rgb"] for it in c["obs"]], axis=0))[0] for c in self.mem.cube_clusters if len(c["obs"]) >= 2}
                needed_colors = {cl["color"] for cl in self.clauses}
                missing = needed_colors - seen_colors
                if missing and quiet_cubes < 34:
                    min_ready = False

            # Support 4-5+ staggered waves cleanly without cutting off an active wave!
            wave_active = (self.mem.last_cube_step >= 0 and quiet_cubes < 22)
            force_ready = (step >= (260 if wave_active else 215))
            if (high_enough and min_ready) or force_ready:
                if not self._settle_obs_buf:
                    self._settle_obs_buf.append(o)
                self.watch_ready_step = step
                self._finalize_binding()
                if self._set_current_target(0):
                    self._set_phase("approach")
                    ev.append(f"waves settled at step {step} -> approach target #0 (bin {self.target_ids[0]})")
                else:
                    self._set_phase("done")
                    ev.append(f"waves settled at step {step} but no targets -> done")

        # ---- Phase 5: approach target container at transit_z=0.20, refine XY from wrist depth
        elif self.phase == "approach":
            tx = float(self.cur_target_xy[0] + self.approach_offset[0])
            ty = float(self.cur_target_xy[1] + self.approach_offset[1])
            d_xy = float(np.linalg.norm(o.p[:2] - np.array([tx, ty])))
            d_z = abs(float(o.p[2]) - 0.20)
            if (d_xy < 0.015 and d_z < 0.025 and o.finger >= 0.032) or self.phase_step >= 55:
                tid = self.target_ids[self.target_idx]
                expanded = (self.fail_counter.count(tid) >= 1)
                self._refine_target_xy_from_wrist(o, expanded=expanded)
                self._set_phase("grasp")
                ev.append(f"approach_{self.target_idx} done (d_xy={d_xy*100:.1f}cm, off={np.round(self.approach_offset*100,1).tolist()}cm) -> grasp_{self.target_idx}")

        # ---- Phase 5b: pregrasp (open-gripper pre-position after hover stall; grasp closure stays with pi0.5)
        elif self.phase == "pregrasp":
            tx = float(self.cur_target_xy[0] + self.approach_offset[0])
            ty = float(self.cur_target_xy[1] + self.approach_offset[1])
            d_xy = float(np.linalg.norm(o.p[:2] - np.array([tx, ty])))
            if (d_xy < 0.015 and o.p[2] <= 0.118) or self.phase_step >= 22:
                self.pregrasp_done = True
                self.pregrasp_count += 1
                self._set_phase("grasp")
                ev.append(f"pregrasp_{self.target_idx} (#{self.pregrasp_count}) done -> grasp_{self.target_idx}")

        # ---- Phase 6: grasp (pi0.5 owns grasp closure inside guarded W_k!)
        elif self.phase == "grasp":
            # Container top knob width is ~0.0183..0.0265m and upper body/flange grasp is ~0.027..0.0345m
            # (cubes are ~0.0150..0.0167m; fully open gripper is >= 0.0365m with cmd_gripper > 0).
            # Require steady finger width (|df| < 3mm) so mid-air closing transients (0.04 -> 0.00) NEVER false-trigger!
            finger_steady = abs(float(o.finger) - self.prev_finger) < 0.003
            holding = (0.0170 <= o.finger <= 0.0355) and (o.cmd_gripper < 0) and (o.p[2] >= 0.048) and finger_steady
            if holding:
                self.grasp_hold_steps += 1
            else:
                self.grasp_hold_steps = 0

            # Detect closed empty on air (or grasped small cube at finger < 0.0168)
            if ((o.finger < 0.008) or (o.p[2] < 0.052 and o.finger < 0.0168)) and o.cmd_gripper < 0:
                self.grasp_empty_steps += 1
            else:
                self.grasp_empty_steps = 0

            # Detect hovering too high with OPEN gripper (never fire pregrasp while holding a wide-flange grasp!)
            if o.p[2] > 0.132 and o.finger >= 0.036 and o.cmd_gripper > 0:
                self.grasp_hover_steps += 1
            else:
                self.grasp_hover_steps = 0

            if self.grasp_hold_steps >= 3:
                # Lock strictly vertical lift/putdown XY to actual grasp point (clamped within 2cm of target center)
                delta = o.p[:2] - self.cur_target_xy
                dn = float(np.linalg.norm(delta))
                if dn > 0.020:
                    delta = delta * (0.020 / dn)
                self.grasp_xy = self.cur_target_xy + delta
                self.lift_hold_steps = 0
                self._set_phase("lift")
                ev.append(f"grasp_{self.target_idx} confirmed (finger={o.finger:.4f}, z={o.p[2]:.3f}) -> lift_{self.target_idx}")
            elif self.grasp_empty_steps >= 8:
                tid = self.target_ids[self.target_idx]
                act = self.fail_counter.fail(tid, approach=self.cur_approach_name, why=f"bad/empty close f={o.finger:.4f} z={o.p[2]:.3f}")
                nxt = self._pick_retry_offset(tid)
                self.grasp_empty_steps = 0
                self.pregrasp_done = False
                self.pregrasp_count = 0
                self._set_phase("approach")
                ev.append(f"grasp_{self.target_idx} bad/empty close ({act}, next={nxt}) -> re-approach")
            elif self.grasp_hover_steps >= (16 if self.pregrasp_count == 0 else 28) and self.pregrasp_count < 3:
                self.grasp_hover_steps = 0
                self._set_phase("pregrasp")
                ev.append(f"grasp_{self.target_idx} hovered -> pregrasp open-gripper (#{self.pregrasp_count+1})")
            elif self.phase_step >= 120:
                tid = self.target_ids[self.target_idx]
                act = self.fail_counter.fail(tid, approach=self.cur_approach_name, why="grasp stage timeout")
                nxt = self._pick_retry_offset(tid)
                self.pregrasp_done = False
                self.pregrasp_count = 0
                self._set_phase("approach")
                ev.append(f"grasp_{self.target_idx} timeout ({act}, next={nxt}) -> re-approach")

        # ---- Phase 7: lift (vertical channel lift with gripper closed to z=0.215 + visual lift confirmation!)
        elif self.phase == "lift":
            still_holding = (0.014 <= o.finger <= 0.036)
            if not still_holding and self.phase_step >= 4:
                tid = self.target_ids[self.target_idx]
                self.fail_counter.fail(tid, approach="lift", why=f"lost grasp finger={o.finger:.4f}")
                self._pick_retry_offset(tid)
                self.pregrasp_count = 0
                self._set_phase("approach")
                ev.append(f"lift_{self.target_idx} lost grasp (finger={o.finger:.4f}) -> re-approach")
            else:
                if o.p[2] >= 0.195:
                    self.lift_hold_steps += 1
                if self.lift_hold_steps >= 4 or self.phase_step >= 35:
                    # Closed-loop check: NEVER advance to target #k+1 if container #k is still sitting on the table!
                    if self._is_target_still_on_table(o):
                        tid = self.target_ids[self.target_idx]
                        self.fail_counter.fail(tid, approach="lift_verify", why="container still on table after lift")
                        self._pick_retry_offset(tid)
                        self.pregrasp_count = 0
                        self._set_phase("approach")
                        ev.append(f"lift_{self.target_idx} FAILED visual verify (container still on table!) -> re-approach")
                    elif self.target_idx + 1 < len(self.target_ids):
                        self._set_phase("putdown_lower")
                        ev.append(f"lift_{self.target_idx} verified (z={o.p[2]:.3f}) -> putdown_lower_{self.target_idx}")
                    else:
                        self._set_phase("done")
                        ev.append(f"final lift_{self.target_idx} verified (z={o.p[2]:.3f}) -> done")

        # ---- Phase 8a: putdown_lower (lower vertically back to original XY at z=0.068)
        elif self.phase == "putdown_lower":
            if o.p[2] <= 0.074 or self.phase_step >= 30:
                self.release_steps = 0
                self._set_phase("putdown_release")
                ev.append(f"putdown_lower_{self.target_idx} at z={o.p[2]:.3f} -> putdown_release")

        # ---- Phase 8b: putdown_release (open gripper cleanly)
        elif self.phase == "putdown_release":
            if o.finger >= 0.033:
                self.release_steps += 1
            if self.release_steps >= 3 or self.phase_step >= 16:
                self._set_phase("putdown_retreat")
                ev.append(f"putdown_release_{self.target_idx} open (finger={o.finger:.4f}) -> putdown_retreat")

        # ---- Phase 8c: putdown_retreat (retract vertically to z=0.215 before horizontal transit)
        elif self.phase == "putdown_retreat":
            if o.p[2] >= 0.195 or self.phase_step >= 26:
                nxt = self.target_idx + 1
                if self._set_current_target(nxt):
                    self._set_phase("approach")
                    ev.append(f"putdown_retreat_{self.target_idx-1} done -> approach target #{nxt} (bin {self.target_ids[nxt]})")
                else:
                    self._set_phase("done")
                    ev.append("all targets complete -> done")

        # ---- Phase 9: done (verify final lift succeeded; if episode did not terminate after 20 steps, re-grasp!)
        elif self.phase == "done":
            if self.phase_step >= 20 and self.cur_target_xy is not None and self.done_retry_count < 2:
                self.done_retry_count += 1
                self.pregrasp_count = 0
                self.grasp_hold_steps = 0
                self._set_phase("approach")
                ev.append(f"done did not terminate after 20 steps (finger={o.finger:.4f}) -> retry final target #{self.target_idx}")

        # Update premise monitor & prev_z
        self.monitor.update(o, step)
        self.prev_z = float(o.p[2])
        self.prev_finger = float(o.finger)
        return ev

    def ledger(self) -> dict:
        return {
            "phase": self.phase,
            "clauses": self.clauses,
            "parse_clean": self.parse_clean,
            "button_xy": None if self.mem.button_xy is None else np.round(self.mem.button_xy, 4).tolist(),
            "button_top_cm": round(self.mem.button_top * 100.0, 2),
            "press_step": self.press_registered_step,
            "watch_ready_step": self.watch_ready_step,
            "saw_tall_occluder": self.mem.saw_tall_occluder,
            "lighting": self.mem.lighting_info,
            "n_waves": len(self.mem.wave_records),
            "n_bins": len(self.mem.settled_bins),
            "target_ids": self.target_ids,
            "target_idx": self.target_idx,
            "binding_route": self.binding_route,
            "binding_reasons": self.binding_reasons,
            "vlm_summary": self.vlm_summary,
            "vlm_spent_s": round(self.vlm_spent_s, 1),
            "retries": self.fail_counter.summary(),
            "premises": self.monitor.ledger(),
        }


def build_plus(ctx):
    """Build the ButtonUnmask active-perception field at reset (before step 0)."""
    variant = os.environ.get("COMPASS_VARIANT", "plus").strip().lower()
    if variant in ("no_vlm", "vlm_off", "geo_only"):
        ctx.max_calls = 0
        ctx.opts = dict(ctx.opts or {}, proactive_vlm=False, max_model_calls=0)
    clauses, clean = parse_instruction(ctx.instruction)
    # If deterministic instruction parser is unsure or empty, use high-effort VLM to parse the instruction cleanly
    if (not clauses or not clean) and os.environ.get("COMPASS_LLM_BROKER"):
        prompt = (
            "Parse this robot task instruction into an ordered list of target cube colors to pick up.\n"
            f"Instruction: {ctx.instruction}\n"
            "Ignore the initial 'press the button' step. For each container pickup clause, give the normalized cube color "
            "(red, orange, yellow, green, cyan, blue, purple, pink, white, grey, black) and mode ('one' or 'all').\n"
            "Return strict JSON."
        )
        out, usage, dt, err = call_broker_json(
            prompt, [], VLM_PARSE_SCHEMA,
            effort=str((ctx.opts or {}).get("vlm_effort", "high")),
            timeout=60, req_id="parse_instr", save_dir=ctx.out / "vlm_parse", log=ctx.log,
        )
        ctx.calls.append({"kind": "vlm_parse", "latency_s": round(dt, 2), "usage": usage, "error": err, "out": out})
        if out and isinstance(out.get("clauses"), list) and out["clauses"]:
            parsed = []
            for item in out["clauses"]:
                c = COLOR_ALIASES.get(str(item.get("color", "")).lower().strip(), str(item.get("color", "")).lower().strip())
                m = "all" if item.get("mode") == "all" else "one"
                if c:
                    parsed.append({"color": c, "mode": m, "count": None})
            if parsed:
                clauses, clean = parsed, True

    if ctx.log:
        ctx.log(f"  parsed_instruction (clean={clean}): {clauses}")

    mem = SceneMemory(log=ctx.log)
    front_K = ctx.reset.get("intrinsics")
    mem.init_from_reset(ctx.episode.obs, front_K=front_K)
    return ButtonUnmaskField(ctx, mem, clauses, clean)
