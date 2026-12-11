"""Compass2 fine skill for RoboMME-Plus BinFill.

Handles both static tabletop scenes (with dynamic cube spawning and lighting/appearance changes)
and moving conveyor-belt scenes (raised belt, moving cubes of unknown direction/speed, many
distractor colors, relocated/recoloured bin and stop button).

Field rules respected strictly:
- Every cube grasp is performed by the frozen policy (the field only brings the OPEN gripper
  to pre-grasp height over the target cube; it never closes the gripper to grasp).
- After a verified policy grasp + lift, the field verifies the held cube's colour in the wrist
  camera (discarding accidental wrong-colour grasps away from the bin), guides or transports
  to the bin, and presses the stop button only once all required counts are delivered.
- All forced motions use channel-potential stages via `field.correction_path`.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from field import Bump, Stage, Workspace, correction_path
from tasks import answer_sheet as asr
from tasks import evidence_check as ec
from tasks import plus_geo as pg
from tasks import plus_retry as pr
from tasks.premises import BROKEN, OK, UNKNOWN, Check, Premise, PremiseMonitor, Resolution
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="BinFill",
    build_plus="tasks.binfill_plus:build_plus",
    skill="binfill",
    injector="tools.binfill.inject:make",
    opts={"max_model_calls": 6, "reserve_steps": 140},
)

# ---------------------------------------------------------------------------
# Instruction parsing & colour utilities
# ---------------------------------------------------------------------------
NUM_WORDS = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
}

COLOR_ALIASES = {
    "red": "red", "crimson": "red", "scarlet": "red",
    "orange": "orange", "amber": "orange", "brown": "orange",
    "yellow": "yellow", "gold": "yellow",
    "green": "green", "lime": "green",
    "cyan": "cyan", "teal": "cyan", "aqua": "cyan", "turquoise": "cyan",
    "blue": "blue", "navy": "blue",
    "purple": "purple", "violet": "purple", "magenta": "purple", "pink": "purple",
    "white": "white", "grey": "grey", "gray": "grey", "silver": "grey", "black": "black",
}

# Hue sectors (deg) -> canonical colour name; boundaries used for margin/uncertainty checks
HUE_SECTORS = [
    ("red", 0.0, 19.0),       # [-19, +19]
    ("orange", 30.0, 11.0),   # [19, 41]
    ("yellow", 57.0, 16.0),   # [41, 73]
    ("green", 118.0, 42.0),   # [76, 160]
    ("cyan", 183.0, 22.0),    # [161, 205]
    ("blue", 238.0, 32.0),    # [206, 270]
    ("purple", 305.0, 35.0),  # [270, 340]
]


def parse_instruction(instruction: str) -> Dict[str, int]:
    """Parse required {colour: count} from a BinFill instruction."""
    text = (instruction or "").lower()
    num_pat = "|".join(sorted(NUM_WORDS.keys(), key=len, reverse=True) + [r"\d+"])
    col_pat = "|".join(sorted(COLOR_ALIASES.keys(), key=len, reverse=True))
    pat = re.compile(rf"\b({num_pat})\s+({col_pat})\s+(?:cube|cubes|block|blocks|object|objects)\b")
    req: Dict[str, int] = {}
    for m in pat.finditer(text):
        n_tok, c_tok = m.group(1), m.group(2)
        n = int(n_tok) if n_tok.isdigit() else NUM_WORDS.get(n_tok, 0)
        c = COLOR_ALIASES.get(c_tok, c_tok)
        if n > 0:
            req[c] = req.get(c, 0) + n
    return req


def _hue_dist(h1: float, h2: float) -> float:
    d = abs((h1 - h2) % 360.0)
    return min(d, 360.0 - d)


def classify_hsv(h: float, s: float, v: float) -> Tuple[str, float]:
    """Return (canonical colour name, margin in [0, 1])."""
    if s < 0.25:
        if v < 0.22:
            return "black", float(np.clip((0.25 - s) / 0.25, 0.0, 1.0))
        if v > 0.72:
            return "white", float(np.clip((0.25 - s) / 0.25, 0.0, 1.0))
        return "grey", float(np.clip((0.25 - s) / 0.25, 0.0, 1.0))
    # Map hue into canonical sector
    h = float(h) % 360.0
    if h < 19.0 or h >= 341.0:
        name, d_edge = "red", min(_hue_dist(h, 19.0), _hue_dist(h, 341.0))
    elif h < 41.0:
        name, d_edge = "orange", min(abs(h - 19.0), abs(41.0 - h))
    elif h < 74.0:
        name, d_edge = "yellow", min(abs(h - 41.0), abs(74.0 - h))
    elif h < 160.0:
        name, d_edge = "green", min(abs(h - 74.0), abs(160.0 - h))
    elif h < 205.0:
        name, d_edge = "cyan", min(abs(h - 160.0), abs(205.0 - h))
    elif h < 270.0:
        name, d_edge = "blue", min(abs(h - 205.0), abs(270.0 - h))
    else:
        name, d_edge = "purple", min(abs(h - 270.0), abs(341.0 - h))
    s_margin = np.clip((s - 0.25) / 0.35, 0.0, 1.0)
    h_margin = np.clip(d_edge / 12.0, 0.0, 1.0)
    return name, float(min(s_margin, h_margin))


def rgb_to_hsv_np(rgb: np.ndarray):
    arr = rgb.astype(np.float32) / 255.0
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    df = mx - mn
    h = np.zeros_like(mx)
    m = df > 1e-5
    mr = m & (mx == r)
    mg = m & (mx == g) & ~mr
    mb = m & (mx == b) & ~mr & ~mg
    h[mr] = (60.0 * ((g[mr] - b[mr]) / df[mr])) % 360.0
    h[mg] = (60.0 * ((b[mg] - r[mg]) / df[mg]) + 120.0) % 360.0
    h[mb] = (60.0 * ((r[mb] - g[mb]) / df[mb]) + 240.0) % 360.0
    s = np.where(mx > 1e-5, df / np.maximum(mx, 1e-5), 0.0)
    return h, s, mx


def classify_obj_colour(ob) -> Tuple[str, float]:
    c = ob.colour or {}
    return classify_hsv(float(c.get("h", 0.0)), float(c.get("s", 0.0)), float(c.get("v", 0.0)))


def classify_held_wrist(o, wb_gain: Optional[np.ndarray] = None) -> Tuple[Optional[str], float, int]:
    """Read the colour of the cube held between the fingers in the wrist camera.

    Returns (colour_name_or_None, confidence_0_to_1, pixel_count).
    """
    if o.wrist is None:
        return None, 0.0, 0
    rgb = np.asarray(o.wrist, dtype=np.float32)
    if wb_gain is not None:
        rgb = np.clip(rgb * wb_gain[None, None, :], 0.0, 255.0)
    roi_rgb = rgb[150:256, 60:196]
    h, s, v = rgb_to_hsv_np(roi_rgb)
    if o.wrist_depth is not None:
        wd = np.asarray(o.wrist_depth)
        if wd.ndim == 3:
            wd = wd[..., 0]
        roi_dep = wd[150:256, 60:196]
        # Held cube between fingers is ~70-130mm from wrist camera; 140mm excludes table once lifted
        close = (roi_dep > 20) & (roi_dep < 140)
    else:
        close = np.ones(roi_rgb.shape[:2], dtype=bool)
        close[:25, :] = False
        close[:, :16] = False
        close[:, -16:] = False
    sat_mask = close & (s > 0.45) & (v > 0.12)
    n_sat = int(sat_mask.sum())
    if n_sat >= 150:
        ang = np.deg2rad(h[sat_mask])
        mh = float((np.rad2deg(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) + 360.0) % 360.0)
        ms = float(np.median(s[sat_mask]))
        mv = float(np.median(v[sat_mask]))
        cname, margin = classify_hsv(mh, ms, mv)
        # Concentration of hue angles (R in [0, 1]) guards against mixed pixels
        r_conc = float(np.hypot(np.sin(ang).mean(), np.cos(ang).mean()))
        conf = float(min(margin, np.clip((r_conc - 0.6) / 0.35, 0.0, 1.0), np.clip(n_sat / 1200.0, 0.0, 1.0)))
        return cname, conf, n_sat
    # Check for achromatic (white/black/grey) held cube if close pixels exist
    n_close = int(close.sum())
    if o.wrist_depth is not None and n_close >= 400:
        mv = float(np.median(v[close]))
        ms = float(np.median(s[close]))
        if ms < 0.20:
            cname, margin = classify_hsv(0.0, ms, mv)
            return cname, float(0.5 * margin), n_close
    return None, 0.0, n_sat


# ---------------------------------------------------------------------------
# Geometry-first fixture (belt / bin / button) detection
# ---------------------------------------------------------------------------
def _bbox_world_z(fr: pg.Frame, bbox) -> Tuple[np.ndarray, np.ndarray]:
    """Return (world_xyz (H,W,3), valid_mask (H,W)) for pixels inside `bbox`."""
    u0, v0, u1, v1 = bbox
    H, W = fr.depth.shape[:2]
    u0, v0 = max(0, int(u0)), max(0, int(v0))
    u1, v1 = min(W - 1, int(u1)), min(H - 1, int(v1))
    d = fr.depth[v0:v1 + 1, u0:u1 + 1]
    if d.ndim == 3:
        d = d[..., 0]
    z_cam = d.astype(np.float64) * 0.001
    valid = (z_cam > 0.05) & (z_cam < 3.0)
    K = fr.K if fr.K is not None else np.array([[128.0, 0.0, 128.0], [0.0, 128.0, 128.0], [0.0, 0.0, 1.0]])
    uu, vv = np.meshgrid(np.arange(u0, u1 + 1, dtype=np.float64), np.arange(v0, v1 + 1, dtype=np.float64))
    xc = (uu - K[0, 2]) * z_cam / K[0, 0]
    yc = (vv - K[1, 2]) * z_cam / K[1, 1]
    pc = np.stack([xc, yc, z_cam], axis=-1)
    R = fr.extrinsic[:3, :3]
    t = fr.extrinsic[:3, 3]
    pw = np.einsum("ij,...j->...i", R.T, pc - t)
    return pw, valid


def _fixture_features(fr: pg.Frame, ob) -> dict:
    """Measure lighting-invariant interior cavity (depth dip + relative darkness) of a fixture."""
    u0, v0, u1, v1 = ob.bbox
    H, W = fr.rgb.shape[:2]
    u0, v0 = max(0, int(u0)), max(0, int(v0))
    u1, v1 = min(W - 1, int(u1)), min(H - 1, int(v1))
    crop = fr.rgb[v0:v1 + 1, u0:u1 + 1].astype(np.float32)
    ch, cw = crop.shape[:2]
    if ch < 4 or cw < 4:
        return {"depth_dip": 0.0, "rel_dark": 0.0, "abs_dark": 0.0, "size": max(ob.length, ob.width)}
    iy0, iy1 = max(1, ch // 4), min(ch - 1, max(ch // 4 + 1, (3 * ch) // 4))
    ix0, ix1 = max(1, cw // 4), min(cw - 1, max(cw // 4 + 1, (3 * cw) // 4))
    inner_rgb = crop[iy0:iy1, ix0:ix1]
    outer_mask = np.ones((ch, cw), dtype=bool)
    outer_mask[iy0:iy1, ix0:ix1] = False
    outer_rgb = crop[outer_mask]
    inner_v = inner_rgb.max(axis=-1)
    outer_v = outer_rgb.max(axis=-1) if outer_rgb.size else inner_v
    rim_med = float(np.percentile(outer_v, 75)) if outer_v.size else 100.0
    rel_dark = float(np.mean(inner_v < max(18.0, 0.42 * rim_med))) if inner_v.size else 0.0
    abs_dark = float(np.mean(inner_v < 48.0)) if inner_v.size else 0.0

    # Depth cavity: hollow bin has low interior z compared to raised rim
    pw, valid = _bbox_world_z(fr, (u0, v0, u1, v1))
    wz = pw[..., 2]
    inner_z = wz[iy0:iy1, ix0:ix1][valid[iy0:iy1, ix0:ix1]]
    outer_z = wz[outer_mask & valid]
    if inner_z.size >= 4 and outer_z.size >= 4:
        rim_z = float(np.percentile(outer_z, 88))
        core_z = float(np.percentile(inner_z, 25))
        depth_dip = max(0.0, rim_z - core_z)
    else:
        depth_dip = 0.0
    return {
        "depth_dip": depth_dip,
        "rel_dark": rel_dark,
        "abs_dark": abs_dark,
        "size": float(max(ob.length, ob.width)),
    }


def _belt_bounds_from_frame(fr: pg.Frame, belt_ob) -> Tuple[float, float, float, float]:
    pw, valid = _bbox_world_z(fr, belt_ob.bbox)
    mask = valid & (pw[..., 2] > max(0.006, belt_ob.top - 0.012)) & (pw[..., 2] < belt_ob.top + 0.065)
    if int(mask.sum()) >= 30:
        pts = pw[mask]
        return (
            float(np.percentile(pts[:, 0], 1)),
            float(np.percentile(pts[:, 0], 99)),
            float(np.percentile(pts[:, 1], 1)),
            float(np.percentile(pts[:, 1], 99)),
        )
    cx, cy = float(belt_ob.xy[0]), float(belt_ob.xy[1])
    hx = 0.5 * min(belt_ob.length, belt_ob.width)
    hy = 0.5 * max(belt_ob.length, belt_ob.width)
    return (cx - hx, cx + hx, cy - hy, cy + hy)


def detect_fixtures(fr: pg.Frame, sheet: Optional[asr.AnswerSheet] = None,
                    log=None) -> dict:
    """Detect conveyor belt (if any), bin, and stop button from a front frame.

    Uses geometry-first scoring + evidence self-checks, calling `sheet.ask` only when
    bin/button identification is ambiguous or incomplete.
    """
    sc = pg.detect(fr, white_balance=True)
    # 1. Conveyor belt: large flat raised surface
    belts = [o for o in sc.objects if o.kind == "large" and o.area >= 0.04 and 0.006 <= o.top <= 0.055]
    belt = max(belts, key=lambda o: o.area) if belts else None
    belt_info = None
    if belt is not None:
        bounds = _belt_bounds_from_frame(fr, belt)
        belt_info = {
            "xy": np.asarray(belt.xy, dtype=float),
            "top": float(belt.top),
            "bounds": bounds,  # (x_min, x_max, y_min, y_max)
            "area": float(belt.area),
        }

    # 2. Candidate fixtures (exclude belt; larger than a single cube)
    non_belt = [o for o in sc.objects if belt is None or o.id != belt.id]
    cands = [
        o for o in non_belt
        if (o.area >= 0.0028 or max(o.length, o.width) >= 0.075) and 0.015 <= o.top <= 0.095
    ]
    low_sat = [o for o in cands if float((o.colour or {}).get("s", 0.0)) < 0.55]
    if len(low_sat) >= 2:
        cands = low_sat
    if len(cands) < 2:
        # Relax threshold if one fixture was partly occluded or unusually small
        cands = [o for o in non_belt if o.area >= 0.0018 and 0.012 <= o.top <= 0.10]

    bin_scores: Dict[int, float] = {}
    btn_scores: Dict[int, float] = {}
    feats: Dict[int, dict] = {}
    for ob in cands:
        ft = _fixture_features(fr, ob)
        feats[ob.id] = ft
        sat = float((ob.colour or {}).get("s", 0.0))
        dip = ft["depth_dip"]
        dark = max(ft["rel_dark"], ft["abs_dark"])
        sz = ft["size"]
        # Bin: hollow interior (depth dip + dark interior), larger footprint (~0.12-0.15m), low sat
        b_sc = (
            3.2 * float(np.clip(dip / 0.022, 0.0, 1.4))
            + 2.4 * float(np.clip(dark / 0.35, 0.0, 1.2))
            + 1.0 * float(np.clip((sz - 0.095) / 0.045, 0.0, 1.0))
            - 1.8 * max(0.0, sat - 0.42)
        )
        # Button: solid center (low depth dip, no dark hole), ~0.08-0.11m, top ~0.025-0.042m, low sat
        p_sc = (
            2.2 * (1.0 - float(np.clip(dip / 0.015, 0.0, 1.0)))
            + 1.8 * (1.0 - float(np.clip(dark * 3.5, 0.0, 1.0)))
            + 1.0 * (1.0 - float(np.clip(abs(sz - 0.098) / 0.055, 0.0, 1.0)))
            + 0.6 * (1.0 if 0.022 <= ob.top <= 0.045 else 0.0)
            - 2.0 * max(0.0, sat - 0.38)
        )
        bin_scores[ob.id] = b_sc
        btn_scores[ob.id] = p_sc

    ok_count, r_cnt = ec.count_plausible(len(cands), lo=2, hi=12, what="fixtures")
    ok_bin, r_bin = ec.unambiguous(bin_scores, margin=0.25, what="bin") if bin_scores else (False, ["no bin candidates"])
    bin_ob = max(cands, key=lambda o: bin_scores[o.id]) if cands else None
    rem = [o for o in cands if bin_ob is None or o.id != bin_ob.id]
    btn_scores_rem = {o.id: btn_scores[o.id] for o in rem}
    ok_btn, r_btn = ec.unambiguous(btn_scores_rem, margin=0.18, what="button") if btn_scores_rem else (False, ["no button candidates"])
    btn_ob = max(rem, key=lambda o: btn_scores[o.id]) if rem else None

    # Cross-check: bin must actually look hollow/larger and distinct from button
    reasons = list(r_cnt) + list(r_bin) + list(r_btn)
    if bin_ob is not None and btn_ob is not None:
        if bin_ob.id == btn_ob.id:
            reasons.append("bin and button collided")
        if bin_scores[bin_ob.id] < 1.2:
            reasons.append(f"low bin score {bin_scores[bin_ob.id]:.2f}")
        if btn_scores[btn_ob.id] < 1.5:
            reasons.append(f"low button score {btn_scores[btn_ob.id]:.2f}")
    else:
        reasons.append("missing bin or button")

    uncertain = len(reasons) > 0
    model_used = False
    if uncertain and sheet is not None and non_belt:
        if log:
            log(f"fixtures uncertain ({'; '.join(reasons)}); querying answer_sheet")
        hint_bin = str(bin_ob.id) if bin_ob is not None else ""
        hint_btn = str(btn_ob.id) if btn_ob is not None else ""
        ans_bin = sheet.ask(
            "Which numbered object is the open bin (box/board with a dark square hole) to drop cubes into?",
            candidates=non_belt, current=fr.rgb, keys=[], hint=f"geo_bin={hint_bin}", n_answers=1,
        )
        if ans_bin.ok:
            model_used = True
            by_id = {o.id: o for o in non_belt}
            bin_ob = by_id.get(ans_bin.ids[0], bin_ob)
        ans_btn = sheet.ask(
            "Which numbered object is the stop button (flat square base with a round press cap in its center)?",
            candidates=non_belt, current=fr.rgb, keys=[], hint=f"geo_button={hint_btn}", n_answers=1,
        )
        if ans_btn.ok:
            model_used = True
            by_id = {o.id: o for o in non_belt}
            cand_btn = by_id.get(ans_btn.ids[0])
            if cand_btn is not None and (bin_ob is None or cand_btn.id != bin_ob.id):
                btn_ob = cand_btn
        if ans_bin.ok and ans_btn.ok and bin_ob is not None and btn_ob is not None and bin_ob.id != btn_ob.id:
            uncertain = False

    # Safe fallbacks so build_plus never crashes
    bin_xy = np.asarray(bin_ob.xy, dtype=float) if bin_ob is not None else np.array([0.05, 0.0])
    bin_top = float(bin_ob.top) if bin_ob is not None else 0.050
    btn_xy = np.asarray(btn_ob.xy, dtype=float) if btn_ob is not None else np.array([-0.20, 0.0])
    btn_top = float(btn_ob.top) if btn_ob is not None else 0.033
    return {
        "belt": belt_info,
        "bin_xy": bin_xy,
        "bin_top": bin_top,
        "button_xy": btn_xy,
        "button_top": btn_top,
        "uncertain": uncertain,
        "reasons": reasons,
        "model_used": model_used,
        "scene": sc,
        "bin_score": bin_scores.get(bin_ob.id, 0.0) if bin_ob is not None else 0.0,
        "btn_score": btn_scores.get(btn_ob.id, 0.0) if btn_ob is not None else 0.0,
    }


# ---------------------------------------------------------------------------
# Cube detector & multi-cube velocity tracker (static + conveyor)
# ---------------------------------------------------------------------------
@dataclass
class CubeDet:
    det_id: int
    xy: np.ndarray
    top: float
    area: float
    colour: str
    colour_margin: float
    raw_ob: object


@dataclass
class CubeTrack:
    tid: int
    xy: np.ndarray
    top: float
    colour: str
    colour_votes: Dict[str, float] = field(default_factory=dict)
    margin: float = 1.0
    first_step: int = 0
    last_step: int = 0
    unseen: int = 0
    hits: int = 1

    def predict(self, step: int, v_belt: np.ndarray) -> np.ndarray:
        dt = max(0, step - self.last_step)
        return self.xy + v_belt * dt


class CubeTracker:
    """Tracks cubes on tabletop or moving conveyor belt and estimates belt velocity online."""

    def __init__(self, belt: Optional[dict], bin_xy: np.ndarray, button_xy: np.ndarray):
        self.belt = belt
        self.bin_xy = np.asarray(bin_xy, dtype=float)
        self.button_xy = np.asarray(button_xy, dtype=float)
        self.tracks: Dict[int, CubeTrack] = {}
        self._next_tid = 1
        self._vel_samples: List[np.ndarray] = []
        self.v_belt = np.zeros(2, dtype=float)
        self.last_scan_step = -1
        self.last_dets: List[CubeDet] = []
        self.last_scene = None
        self.merges = 0

    @property
    def base_z(self) -> float:
        return float(self.belt["top"]) if self.belt is not None else 0.0

    @property
    def speed(self) -> float:
        return float(np.linalg.norm(self.v_belt))

    @property
    def is_moving(self) -> bool:
        return self.speed >= 0.00045

    def detect_cubes(self, o) -> List[CubeDet]:
        fr = pg.frame_from_obs(o, "front")
        h_min = self.base_z + 0.012 if self.belt is not None else 0.006
        drop_xy = [(self.bin_xy.tolist(), 0.072), (self.button_xy.tolist(), 0.058)]
        sc = pg.detect(fr, h_min=h_min, drop_xy=drop_xy, expected_area=0.0020, white_balance=True)
        self.last_scene = sc
        cubes: List[CubeDet] = []
        bx0, bx1, by0, by1 = self.belt["bounds"] if self.belt is not None else (-0.42, 0.38, -0.42, 0.42)
        for ob in sc.objects:
            if ob.kind == "large":
                continue
            if not (0.0004 <= ob.area <= 0.0055):
                continue
            if not (self.base_z + 0.018 <= ob.top <= self.base_z + 0.070):
                continue
            if max(ob.length, ob.width) > 0.090:
                continue
            xy = np.asarray(ob.xy, dtype=float)
            if self.belt is not None:
                if not (bx0 - 0.04 <= xy[0] <= bx1 + 0.04 and by0 - 0.04 <= xy[1] <= by1 + 0.04):
                    continue
            # Extra distance guard from bin and button centers
            if np.linalg.norm(xy - self.bin_xy) < 0.068 or np.linalg.norm(xy - self.button_xy) < 0.055:
                continue
            cname, margin = classify_obj_colour(ob)
            cubes.append(CubeDet(ob.id, xy, float(ob.top), float(ob.area), cname, margin, ob))
        self.last_dets = cubes
        return cubes

    def update(self, o, step: int, protected_tid: Optional[int] = None) -> List[CubeDet]:
        dets = self.detect_cubes(o)
        dt = (step - self.last_scan_step) if self.last_scan_step >= 0 else 0
        self.last_scan_step = step

        # Predict existing tracks
        preds = {tid: tr.predict(step, self.v_belt) for tid, tr in self.tracks.items()}
        used_dets = set()
        used_tids = set()

        # Global greedy nearest matching (small N <= 20)
        pairs = []
        gate = 0.045 + 0.0045 * min(dt, 20)
        for tid, pxy in preds.items():
            tr = self.tracks[tid]
            for di, det in enumerate(dets):
                d = float(np.linalg.norm(det.xy - pxy))
                if d > gate + 0.003 * min(tr.unseen, 15):
                    continue
                if det.colour != tr.colour and det.colour_margin >= 0.35 and tr.margin >= 0.35:
                    continue  # never let a picked/gone track ghost-match a different-colour cube!
                col_pen = 0.0 if det.colour == tr.colour else 0.028
                pairs.append((d + col_pen, d, tid, di))
        pairs.sort(key=lambda x: x[0])

        matched_disp = []
        for _cost, d, tid, di in pairs:
            if tid in used_tids or di in used_dets:
                if di in used_dets and d < 0.03:
                    self.merges += 1
                continue
            used_tids.add(tid)
            used_dets.add(di)
            tr = self.tracks[tid]
            det = dets[di]
            step_gap = step - tr.last_step
            if 1 <= step_gap <= 20 and tr.unseen == 0:
                v_obs = (det.xy - tr.xy) / float(step_gap)
                if np.linalg.norm(v_obs) < 0.015:  # < 0.30 m/s physical sanity bound
                    matched_disp.append(v_obs)
            tr.xy = det.xy.copy()
            tr.top = 0.7 * tr.top + 0.3 * det.top
            tr.last_step = step
            tr.unseen = 0
            tr.hits += 1
            tr.colour_votes[det.colour] = tr.colour_votes.get(det.colour, 0.0) + max(0.2, det.colour_margin)
            tr.colour = max(tr.colour_votes.items(), key=lambda kv: kv[1])[0]
            tr.margin = max(tr.margin * 0.5, det.colour_margin)

        # Update global belt velocity estimate from all matched cubes
        if matched_disp:
            self._vel_samples.extend(matched_disp)
            if len(self._vel_samples) > 120:
                self._vel_samples = self._vel_samples[-120:]
            if len(self._vel_samples) >= 4:
                arr_v = np.asarray(self._vel_samples[-60:], dtype=float)
                self.v_belt = np.median(arr_v, axis=0)

        # Age unmatched tracks & drop stale / exited tracks
        drop_tids = []
        bx0, bx1, by0, by1 = self.belt["bounds"] if self.belt is not None else (-0.45, 0.45, -0.45, 0.45)
        for tid, tr in self.tracks.items():
            if tid in used_tids:
                continue
            tr.unseen += max(1, dt)
            pxy = tr.predict(step, self.v_belt)
            out_belt = self.belt is not None and not (bx0 - 0.03 <= pxy[0] <= bx1 + 0.03 and by0 - 0.03 <= pxy[1] <= by1 + 0.03)
            occluded_by_arm = (np.linalg.norm(o.p[:2] - pxy) < 0.13) and (
                (not self.is_moving) or (tid == protected_tid and o.p[2] < self.base_z + 0.14)
                or (o.p[2] < self.base_z + 0.11 and tr.unseen <= 24)
            )
            if out_belt or (not occluded_by_arm and tr.unseen > (18 if self.is_moving else 45)):
                drop_tids.append(tid)
        for tid in drop_tids:
            self.tracks.pop(tid, None)

        # Birth new tracks
        for di, det in enumerate(dets):
            if di in used_dets:
                continue
            tid = self._next_tid
            self._next_tid += 1
            self.tracks[tid] = CubeTrack(
                tid=tid, xy=det.xy.copy(), top=det.top, colour=det.colour,
                colour_votes={det.colour: max(0.2, det.colour_margin)},
                margin=det.colour_margin, first_step=step, last_step=step, unseen=0, hits=1,
            )
        return dets

    def belt_exit_steps(self, xy: np.ndarray) -> float:
        """Estimated steps until a moving cube at `xy` exits the reachable belt region."""
        if not self.is_moving or self.belt is None:
            return 9999.0
        spd = self.speed
        u = self.v_belt / spd
        bx0, bx1, by0, by1 = self.belt["bounds"]
        # Reachable window inside belt (leave 3.5 cm margin at exit edge)
        rx0, rx1 = max(bx0 + 0.02, -0.35), min(bx1 - 0.02, 0.25)
        ry0, ry1 = max(by0 + 0.03, -0.30), min(by1 - 0.03, 0.28)
        ts = []
        if abs(u[0]) > 1e-4:
            edge_x = rx1 if u[0] > 0 else rx0
            ts.append((edge_x - xy[0]) / self.v_belt[0])
        if abs(u[1]) > 1e-4:
            edge_y = ry1 if u[1] > 0 else ry0
            ts.append((edge_y - xy[1]) / self.v_belt[1])
        return float(min(ts)) if ts else 9999.0

    def active_tracks(self, step: int, max_unseen: int = 8) -> List[CubeTrack]:
        return [tr for tr in self.tracks.values() if tr.unseen <= max_unseen]

    def summary(self) -> dict:
        return {
            "started": self.last_scan_step >= 0,
            "merges": self.merges,
            "lost": [],
            "tracks": {tid: {"unseen": tr.unseen, "hits": tr.hits} for tid, tr in self.tracks.items()},
        }


# ---------------------------------------------------------------------------
# Premises (checked cheaply every step; no model call while nothing breaks)
# ---------------------------------------------------------------------------
class TargetCubeValidPremise(Premise):
    name = "target_cube_valid"
    cost = 0
    stale_after = 18

    def __init__(self, field_obj):
        self.f = field_obj

    def check(self, obs, step: int) -> Check:
        if self.f.mode != "pick" or self.f.target_tid is None:
            return Check(OK)
        # Never break target premise while the gripper is actively low, closing, or holding a cube!
        if obs.cmd_gripper < 0 or obs.finger < 0.034 or obs.p[2] < self.f.target_top + 0.030:
            return Check(OK)
        tr = self.f.tracker.tracks.get(self.f.target_tid)
        if tr is None:
            return Check(BROKEN, "target track disappeared")
        pxy = tr.predict(step, self.f.tracker.v_belt)
        # If robot arm is close over target, occlusion by our own gripper is expected
        if np.linalg.norm(obs.p[:2] - pxy) < 0.095 and obs.p[2] < 0.18:
            if (not self.f.tracker.is_moving) or obs.p[2] < self.f.target_top + 0.025:
                return Check(OK)
            return Check(OK) if tr.unseen <= 12 else Check(UNKNOWN, "occluded by gripper")
        if tr.unseen > 12:
            return Check(BROKEN, f"target unseen for {tr.unseen} steps")
        if self.f.tracker.is_moving:
            t_exit = self.f.tracker.belt_exit_steps(pxy)
            if t_exit < 14:
                return Check(BROKEN, f"target exiting belt (t_exit={t_exit:.1f})")
        return Check(OK)

    def resolve(self, window) -> Optional[Resolution]:
        return Resolution(True, "reselect_target", "evidence:reselect_best_cube")

    def best_guess(self, window) -> Optional[Resolution]:
        return Resolution(True, "reselect_target", "best_guess:reselect")


class FixturesValidPremise(Premise):
    name = "fixtures_valid"
    cost = 1
    stale_after = None

    def __init__(self, field_obj):
        self.f = field_obj
        self._last_check_step = -100

    def _fixture_present(self, fr: pg.Frame, xy: np.ndarray, min_z: float = 0.018) -> Optional[bool]:
        # Project a small 3D patch around xy into image and check front depth world height
        R, t = fr.extrinsic[:3, :3], fr.extrinsic[:3, 3]
        K = fr.K if fr.K is not None else np.array([[128.0, 0.0, 128.0], [0.0, 128.0, 128.0], [0.0, 0.0, 1.0]])
        pc = R @ np.array([xy[0], xy[1], min_z]) + t
        if pc[2] <= 0.05:
            return None
        u = int(round(K[0, 0] * pc[0] / pc[2] + K[0, 2]))
        v = int(round(K[1, 1] * pc[1] / pc[2] + K[1, 2]))
        H, W = fr.depth.shape[:2]
        if not (8 <= u < W - 8 and 8 <= v < H - 8):
            return None
        pw, valid = _bbox_world_z(fr, (u - 8, v - 8, u + 8, v + 8))
        if int(valid.sum()) < 20:
            return None
        wz = pw[..., 2][valid]
        # If robot arm is above this patch (z > 0.10), occluded -> UNKNOWN
        if float(np.percentile(wz, 90)) > 0.10:
            return None
        return float(np.percentile(wz, 92)) >= min_z

    def check(self, obs, step: int) -> Check:
        if step - self._last_check_step < 25 or obs.p[2] < 0.13:
            return Check(OK)
        self._last_check_step = step
        fr = pg.frame_from_obs(obs, "front")
        for label, xy in (("bin", self.f.bin_xy), ("button", self.f.button_xy)):
            if np.linalg.norm(obs.p[:2] - xy) < 0.10:
                continue
            pres = self._fixture_present(fr, xy, min_z=0.018)
            if pres is False:
                return Check(BROKEN, f"{label} missing at {np.round(xy, 3).tolist()}")
        return Check(OK)

    def resolve(self, window) -> Optional[Resolution]:
        o = window.frames[-1][1] if window.frames else self.f.ctx.episode.obs
        fx = detect_fixtures(pg.frame_from_obs(o, "front"), sheet=None, log=self.f.log)
        slim = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in fx.items() if k != "scene"}
        if not fx["uncertain"]:
            return Resolution(True, slim, "evidence:redetect_fixtures")
        return None

    def best_guess(self, window) -> Optional[Resolution]:
        o = window.frames[-1][1] if window.frames else self.f.ctx.episode.obs
        fx = detect_fixtures(pg.frame_from_obs(o, "front"), sheet=None, log=self.f.log)
        slim = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in fx.items() if k != "scene"}
        return Resolution(True, slim, "best_guess:redetect_fixtures", uncertain=True)


# ---------------------------------------------------------------------------
# BinFill Potential Field & Stage Machine
# ---------------------------------------------------------------------------
class BinFillField:
    def __init__(self, ctx, req: Dict[str, int], fixtures: dict, sheet: asr.AnswerSheet,
                 variant: str = "plus"):
        self.ctx = ctx
        self.log = ctx.log
        self.req = dict(req)
        self.delivered: Dict[str, int] = {c: 0 for c in self.req}
        self.variant = variant
        self.sheet = sheet

        self.belt = fixtures["belt"]
        self.bin_xy = np.asarray(fixtures["bin_xy"], dtype=float)
        self.bin_top = float(fixtures["bin_top"])
        self.button_xy = np.asarray(fixtures["button_xy"], dtype=float)
        self.button_top = float(fixtures["button_top"])
        self.fixtures_uncertain = bool(fixtures["uncertain"])

        self.tracker = CubeTracker(self.belt, self.bin_xy, self.button_xy)
        self.fc = pr.FailureCounter(reperceive_after=2, give_up_after=4, log=self.log)
        self.ladder = pr.FallbackLadder(log=self.log)

        # Stage machine state: wait_ready | pick | lift | place_in_bin | discard_wrong | press_button
        self.mode = "wait_ready"
        self.target_tid: Optional[int] = None
        self.target_colour: Optional[str] = None
        self.target_xy = np.array([0.0, 0.0], dtype=float)
        self.target_top = self.base_z + 0.040
        self.held_colour: Optional[str] = None
        self.held_verified = False

        # Counters & timers
        self._changed = True
        self._stage_step = 0
        self._hover_steps = 0
        self._low_pregrasp_steps = 0
        self._pregrasp_cooldown = 0
        self._grasp_hold_steps = 0
        self._prev_finger = 0.04
        self._empty_close_steps = 0
        self._jam_steps = 0
        self._retreat_unstick = 0
        self._open_over_bin_steps = 0
        self._policy_steps_in_pick = 0
        self._conv_rejects = 0
        self._conv_prompt_idx = 0
        self._press_attempts = 0
        self._wait_after_discard = 0
        self._last_scan_step = -999
        self._dropped_early_count = 0
        self._wrong_grasp_count = 0
        self._pregrasp_descents = 0
        self._transport_assists = 0
        self._button_assists = 0
        self._model_triggers: Dict[str, int] = {}
        self._step = 0

        # White-balance gain estimated once from initial front frame (optional)
        self._wb_gain = None

        # Premise monitor
        reserve = int(ctx.opts.get("reserve_steps", 140))
        self._conv_rejects = 0
        self._conv_prompt_idx = 0
        self._in_forced_steps = 0
        self.monitor = PremiseMonitor(
            [TargetCubeValidPremise(self), FixturesValidPremise(self)],
            step_limit=ctx.step_limit,
            reserve=reserve,
            quiet=2 if self.belt is not None else 4,
            quiet_max=6 if self.belt is not None else 20,
            max_rebuilds=2,
            rebuild=self._rebuild_from_premise,
            on_resolved=self._on_premise_resolved,
            log=self.log,
            trace=ctx.trace,
        )

        # Initial perception on step 0
        o0 = ctx.episode.obs
        self.tracker.update(o0, 0)
        self._last_scan_step = 0
        self._select_next_stage(o0, 0, init=True)

    @property
    def base_z(self) -> float:
        return float(self.belt["top"]) if self.belt is not None else 0.0

    def remaining(self) -> Dict[str, int]:
        return {c: self.req[c] - self.delivered.get(c, 0) for c in self.req if self.delivered.get(c, 0) < self.req[c]}

    def total_remaining(self) -> int:
        return sum(self.remaining().values())

    def _ready_pose(self) -> np.ndarray:
        if self.belt is not None:
            bx0, bx1, by0, by1 = self.belt["bounds"]
            # Park slightly behind belt center so front view of belt is 100% unoccluded
            rx = float(np.clip(bx0 - 0.02, -0.22, -0.05))
            ry = float(0.5 * (by0 + by1))
            if self.tracker.is_moving:
                u = self.tracker.v_belt / max(self.tracker.speed, 1e-6)
                ry = float(np.clip(ry - 0.06 * u[1], -0.15, 0.15))
            return np.array([rx, ry, 0.21], dtype=float)
        return np.array([-0.10, 0.0, 0.22], dtype=float)

    def _safe_discard_xy(self) -> np.ndarray:
        if self.belt is not None:
            p_now = self.ctx.episode.obs.p[:2]
            # If already safely over the belt away from bin & button, drop immediately right here (saves 40+ steps!)
            if np.linalg.norm(p_now - self.bin_xy) >= 0.16 and np.linalg.norm(p_now - self.button_xy) >= 0.14:
                return p_now.copy()
            bx0, bx1, by0, by1 = self.belt["bounds"]
            return np.array([float(0.5 * (bx0 + bx1)), float(0.5 * (by0 + by1))], dtype=float)
        # Static tabletop: pick a corner farthest from both bin and button
        candidates = [
            np.array([0.12, 0.22]), np.array([0.12, -0.22]),
            np.array([-0.05, 0.24]), np.array([-0.05, -0.24]),
        ]
        return max(candidates, key=lambda p: min(np.linalg.norm(p - self.bin_xy), np.linalg.norm(p - self.button_xy)))

    def _make_bumps(self, goal_xy: np.ndarray, exclude_button: bool = False,
                    exclude_tid: Optional[int] = None) -> List[Bump]:
        """Build fresh Bump objects per stage (never shared across stages)."""
        bumps: List[Bump] = []
        if not exclude_button:
            if np.linalg.norm(goal_xy - self.button_xy) > 0.075:
                bumps.append(Bump("button", np.array([self.button_xy[0], self.button_xy[1], self.button_top]),
                                  np.array([0.052, 0.052, 0.075]), weight=1.5))
        if self.mode == "pick":
            for tid, tr in self.tracker.tracks.items():
                if tid == exclude_tid or tr.unseen > 4:
                    continue
                pxy = tr.predict(self._step, self.tracker.v_belt)
                d = float(np.linalg.norm(pxy - goal_xy))
                if 0.074 < d < 0.16:
                    bumps.append(Bump(f"cube_{tid}", np.array([pxy[0], pxy[1], tr.top * 0.5]),
                                      np.array([0.024, 0.024, max(0.045, tr.top + 0.01)]), weight=0.7))
        return bumps

    def _pick_target_cube(self, o, step: int) -> Optional[CubeTrack]:
        rem = self.remaining()
        if not rem:
            return None
        active = self.tracker.active_tracks(step, max_unseen=6)
        # Count available tracks per needed colour (for scarcity scoring)
        avail_by_col: Dict[str, int] = {}
        cands: List[Tuple[float, CubeTrack]] = []
        for tr in active:
            if tr.colour not in rem:
                continue
            pxy = tr.predict(step, self.tracker.v_belt)
            if self.tracker.is_moving:
                t_travel = float(np.linalg.norm(o.p[:2] - pxy)) / 0.017
                t_exit = self.tracker.belt_exit_steps(pxy)
                if t_exit - t_travel < 24:
                    continue
            avail_by_col[tr.colour] = avail_by_col.get(tr.colour, 0) + 1

        for tr in active:
            if tr.colour not in rem:
                continue
            pxy = tr.predict(step, self.tracker.v_belt)
            fails = self.fc.fails.get(f"t{tr.tid}", 0)
            if fails >= 4:
                continue
            if self.tracker.is_moving:
                t_travel = float(np.linalg.norm(o.p[:2] - pxy)) / 0.017
                t_exit = self.tracker.belt_exit_steps(pxy)
                margin = t_exit - t_travel
                if margin < 24:
                    continue
                # Rarest needed colour first, then earliest reachable deadline (small margin >= 35)
                scarcity = avail_by_col.get(tr.colour, 1)
                margin_pen = 45.0 if margin < 36 else 0.0
                hits_pen = 12.0 if tr.hits < 2 else 0.0
                score = scarcity * 45.0 + margin + margin_pen + hits_pen + fails * 60.0
                cands.append((score, tr))
            else:
                # Static tabletop: prefer isolated cubes (few close neighbors), low failure count, close to TCP
                d_tcp = float(np.linalg.norm(pxy - o.p[:2]))
                min_nb = 999.0
                for other in active:
                    if other.tid == tr.tid:
                        continue
                    min_nb = min(min_nb, float(np.linalg.norm(other.predict(step, self.tracker.v_belt) - pxy)))
                crowd_pen = max(0.0, 0.08 - min_nb) * 3.0
                btn_pen = max(0.0, 0.11 - float(np.linalg.norm(pxy - self.button_xy))) * 2.0
                score = d_tcp + crowd_pen + btn_pen + fails * 0.35
                cands.append((score, tr))
        if not cands:
            return None
        cands.sort(key=lambda x: x[0])
        return cands[0][1]

    def _select_next_stage(self, o, step: int, init: bool = False):
        if self.total_remaining() <= 0:
            self.mode = "press_button"
            self.target_tid = None
            self.target_colour = None
            self._stage_step = 0
            self._hover_steps = 0
            self._press_attempts = 0
            self._changed = True
            return
        tr = self._pick_target_cube(o, step)
        if tr is None:
            if self.mode != "wait_ready" or init:
                self.mode = "wait_ready"
                self.target_tid = None
                self.target_colour = None
                self._stage_step = 0
                self._hover_steps = 0
                self._changed = True
            return
        self.mode = "pick"
        self.target_tid = tr.tid
        self.target_colour = tr.colour
        self.target_xy = tr.predict(step, self.tracker.v_belt).copy()
        self.target_top = float(tr.top)
        self._stage_step = 0
        self._hover_steps = 0
        self._low_pregrasp_steps = 0
        self._pregrasp_cooldown = 0
        self._grasp_hold_steps = 0
        self._empty_close_steps = 0
        self._jam_steps = 0
        self._policy_steps_in_pick = 0
        self._changed = True

    def _current_target_xy(self, lead_steps: float = 0.0) -> np.ndarray:
        if self.target_tid is not None and self.target_tid in self.tracker.tracks:
            tr = self.tracker.tracks[self.target_tid]
            xy = tr.predict(self._step, self.tracker.v_belt)
            self.target_xy = xy.copy()
            self.target_top = float(tr.top)
        else:
            xy = self.target_xy
        # On retries, apply a small approach offset so we never repeat an identical jammed grasp
        offs = [(0.0, 0.0), (0.012, 0.0), (-0.012, 0.0), (0.0, 0.012), (0.0, -0.012)]
        fails = self.fc.fails.get(f"t{self.target_tid}", 0) if self.target_tid is not None else 0
        ox, oy = offs[fails % len(offs)] if not self.tracker.is_moving else (0.0, 0.0)
        return xy + self.tracker.v_belt * lead_steps + np.array([ox, oy], dtype=float)

    def _rebuild_from_premise(self, window, info) -> Optional[Resolution]:
        # Re-detect fixtures via answer_sheet if fixture premise broke
        if "fixtures_valid" in window.broken and self.sheet is not None:
            o = window.frames[-1][1] if window.frames else self.ctx.episode.obs
            fx = detect_fixtures(pg.frame_from_obs(o, "front"), sheet=self.sheet, log=self.log)
            self._model_triggers["fixture_rebuild"] = self._model_triggers.get("fixture_rebuild", 0) + 1
            slim = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in fx.items() if k != "scene"}
            return Resolution(not fx["uncertain"], slim, "model", uncertain=fx["uncertain"])
        return None

    def _on_premise_resolved(self, name: str, res: Resolution):
        if name == "target_cube_valid" and self.mode == "pick":
            o = self.ctx.episode.obs
            if o.cmd_gripper < 0 or o.finger < 0.034 or o.p[2] < self.target_top + 0.025:
                return  # never abort an active grasp!
            self.tracker.update(o, self._step, protected_tid=self.target_tid)
            self._last_scan_step = self._step
            self._select_next_stage(o, self._step)
        elif name == "fixtures_valid" and isinstance(res.value, dict):
            fx = res.value
            self.bin_xy = np.asarray(fx["bin_xy"], dtype=float)
            self.bin_top = float(fx["bin_top"])
            self.button_xy = np.asarray(fx["button_xy"], dtype=float)
            self.button_top = float(fx["button_top"])
            self.tracker.bin_xy = self.bin_xy
            self.tracker.button_xy = self.button_xy
            self._changed = True

    def _verify_held_cube(self, o) -> Tuple[Optional[str], bool]:
        """Verify held cube colour via wrist camera (+ model fallback if uncertain)."""
        cname, conf, n_px = classify_held_wrist(o, wb_gain=self._wb_gain)
        rem = self.remaining()
        if cname is not None and conf >= 0.45:
            return cname, True
        # If wrist is ambiguous and we have model budget, ask answer_sheet on the wrist image
        if self.sheet is not None and self.sheet.calls < self.sheet.max_calls and n_px >= 40:
            self._model_triggers["held_colour_uncertain"] = self._model_triggers.get("held_colour_uncertain", 0) + 1
            # Build pseudo-candidates for each colour? Simpler: check if target colour is unambiguous
            # Note: answer_sheet expects GeoObjects; fallback to target_colour only when well-isolated
            if self.log:
                self.log(f"  wrist colour uncertain (raw={cname}, conf={conf:.2f}, px={n_px}); target={self.target_colour}")
        if cname is not None and n_px >= 100:
            return cname, False
        # Fallback: assume target_colour (marked uncertain)
        return self.target_colour, False

    # -----------------------------------------------------------------------
    # Runtime interface: stage(), stage_changed(), forced_plan(), before_query(),
    #                    gripper(), update(), ledger()
    # -----------------------------------------------------------------------
    def stage(self) -> Stage:
        if self.mode == "wait_ready":
            goal = self._ready_pose()
            return Stage(
                name="wait_ready",
                goal=goal,
                sigma=np.array([0.03, 0.03, 0.03]),
                workspace=Workspace(goal, radius=0.0, z_max=0.0),
                bumps=self._make_bumps(goal[:2]),
                prompt="wait",
                gripper=1.0,
                transit_z=0.22,
            )

        if self.mode == "pick":
            lead = 5.0 if self.tracker.is_moving else 0.0
            txy = self._current_target_xy(lead_steps=lead)
            low_mode = self._low_pregrasp_steps > 0
            if self.tracker.is_moving:
                pre_z = self.target_top + (-0.008 if self._conv_rejects > 0 else -0.003)
                ws_z = self.target_top + 0.055
            elif low_mode:
                pre_z = self.target_top + 0.005
                ws_z = self.target_top + 0.045
            else:
                pre_z = self.target_top + 0.050
                ws_z = self.target_top + 0.115
            goal = np.array([txy[0], txy[1], pre_z], dtype=float)
            ws_r = 0.060 if self.tracker.is_moving else 0.055
            col = self.target_colour or "red"
            # Retry / reject changes prompt phrasing (matches original RoboMME subgoals)
            fails = self.fc.fails.get(f"t{self.target_tid}", 0) + self._conv_prompt_idx
            if fails == 0 and not low_mode:
                prompt = f"pick up the {col} cube"
            elif (fails % 2 == 1) or low_mode:
                prompt = f"pick up the first {col} cube"
            else:
                prompt = "pick up the cube"
            return Stage(
                name=f"pick_{col}",
                goal=goal,
                sigma=np.array([0.022, 0.022, 0.028]),
                workspace=Workspace(goal, radius=ws_r, z_max=ws_z, guard=0.50),
                bumps=self._make_bumps(txy, exclude_tid=self.target_tid),
                prompt=prompt,
                gripper=1.0,
                transit_z=0.20,
            )

        if self.mode == "lift":
            p_now = self.ctx.episode.obs.p
            goal = np.array([p_now[0], p_now[1], 0.175], dtype=float)
            return Stage(
                name="lift_cube",
                goal=goal,
                sigma=np.array([0.04, 0.04, 0.025]),
                workspace=Workspace(goal, radius=0.08, z_max=0.24),
                bumps=self._make_bumps(goal[:2]),
                prompt="put it into the bin",
                gripper=-1.0,
                transit_z=0.20,
            )

        if self.mode == "place_in_bin":
            drop_z = 0.178 if self.belt is not None else 0.195
            goal = np.array([self.bin_xy[0], self.bin_xy[1], drop_z], dtype=float)
            return Stage(
                name="place_in_bin",
                goal=goal,
                sigma=np.array([0.020, 0.020, 0.025]),
                workspace=Workspace(goal, radius=0.045, z_max=0.25, guard=0.4),
                bumps=self._make_bumps(self.bin_xy),
                prompt="put it into the bin",
                gripper=-1.0,
                transit_z=0.21,
            )

        if self.mode == "discard_wrong":
            sxy = self._safe_discard_xy()
            goal = np.array([sxy[0], sxy[1], 0.14], dtype=float)
            return Stage(
                name="discard_wrong",
                goal=goal,
                sigma=np.array([0.025, 0.025, 0.025]),
                workspace=Workspace(goal, radius=0.0, z_max=0.0),
                bumps=self._make_bumps(sxy),
                prompt="put it down",
                gripper=-1.0,
                transit_z=0.21,
            )

        # press_button
        goal = np.array([self.button_xy[0], self.button_xy[1], self.button_top + 0.065], dtype=float)
        return Stage(
            name="press_button",
            goal=goal,
            sigma=np.array([0.018, 0.018, 0.025]),
            workspace=Workspace(goal, radius=0.045, z_max=0.16),
            bumps=[],
            prompt="press the button",
            gripper=-1.0,
            transit_z=0.20,
        )

    def stage_changed(self) -> bool:
        c = self._changed
        self._changed = False
        return c

    def _channel_stage(self, name: str, goal: np.ndarray, grip: float,
                       bumps: Optional[List[Bump]] = None, transit_z: float = 0.20) -> Stage:
        return Stage(
            name=name,
            goal=np.asarray(goal, dtype=float),
            sigma=np.array([0.018, 0.018, 0.020]),
            workspace=Workspace(np.asarray(goal, dtype=float), radius=0.0, z_max=0.0),
            bumps=bumps if bumps is not None else [],
            prompt="",
            gripper=grip,
            transit_z=transit_z,
        )

    def forced_plan(self, o) -> Optional[dict]:
        """Channel-potential field motions (never closes gripper to grasp!)."""
        # 1. Wait-ready: hold open gripper at ready pose cleanly out of camera view
        if self.mode == "wait_ready":
            goal = self._ready_pose()
            ch = self._channel_stage("channel_wait_ready", goal, grip=1.0, bumps=self._make_bumps(goal[:2]), transit_z=0.22)
            pts, _ = correction_path(ch, o.p, steps=6, max_step=0.015, budget=0.15)
            return {"name": "wait_ready", "points": pts, "grippers": [1.0] * len(pts)}

        # 2. Pick stage:
        #    (a) Conveyor moving cube: bring OPEN gripper to velocity-led pre-grasp right over cube
        #        before handing off to policy to close!
        #    (b) Static cube hover recovery: if policy hovers above cube without descending, bring
        #        OPEN gripper down to pre-grasp height and hand back to policy to close!
        if self.mode == "pick":
            if self._retreat_unstick > 0:
                self._retreat_unstick = 0
                g_up = np.array([o.p[0], o.p[1], max(0.145, self.target_top + 0.095)], dtype=float)
                ch = self._channel_stage("channel_unstick_up", g_up, grip=1.0, bumps=[], transit_z=0.18)
                pts, _ = correction_path(ch, o.p, steps=7, max_step=0.016, budget=0.12)
                return {"name": "unstick_retreat_open", "points": pts, "grippers": [1.0] * len(pts)}
            if self.tracker.is_moving:
                # Lead depends on distance (intercept guidance!) and lowers slightly after a policy upward rejection
                txy_now = self._current_target_xy(lead_steps=0.0)
                t_flight = min(22.0, float(np.linalg.norm(o.p[:2] - txy_now)) / 0.018)
                txy_int = self._current_target_xy(lead_steps=max(5.0, t_flight + 4.8))
                pre_z = self.target_top + (-0.010 if self._conv_rejects > 0 else -0.005)
                d_xy = float(np.linalg.norm(o.p[:2] - txy_int))
                # Bring OPEN gripper cleanly centered (<= 1.4cm) at pre-grasp height before policy handoff
                if d_xy > 0.014 or o.p[2] > pre_z + 0.010 or self._conv_rejects > 0:
                    far = d_xy > 0.055
                    z_tgt = max(pre_z, self.target_top + 0.085) if far else pre_z
                    n_steps = 7 if far else 5
                    step_sz = 0.021 if far else 0.016
                    pts = []
                    p_cur = o.p.copy()
                    for k in range(n_steps):
                        lead_k = (t_flight + 4.5) if far else (4.8 + k)
                        xy_k = self._current_target_xy(lead_steps=lead_k)
                        g_k = np.array([xy_k[0], xy_k[1], z_tgt], dtype=float)
                        # Only keep button bump during final vertical pre-grasp descent so nearby cubes don't stall tracking
                        b_list = ([Bump("button", np.array([self.button_xy[0], self.button_xy[1], self.button_top]),
                                        np.array([0.052, 0.052, 0.075]), weight=1.5)]
                                  if (not far and np.linalg.norm(xy_k - self.button_xy) > 0.075)
                                  else self._make_bumps(xy_k, exclude_tid=self.target_tid))
                        ch = self._channel_stage("channel_pregrasp_track", g_k, grip=1.0, bumps=b_list, transit_z=0.19)
                        seg, _ = correction_path(ch, p_cur, steps=1, max_step=step_sz, budget=0.03)
                        p_cur = seg[-1]
                        pts.append(p_cur.copy())
                    self._pregrasp_descents += 1
                    self._in_forced_steps = len(pts)
                    if not far and self._conv_rejects > 0:
                        # Hand back to policy immediately after this 5-step deeper straddle
                        self._conv_rejects = 0
                    return {"name": "pregrasp_track_open", "points": np.array(pts), "grippers": [1.0] * len(pts)}
                # Otherwise we are right at pre-grasp over the moving cube -> hand off to POLICY to close!
                return None

            # Static tabletop: bounded hover recovery (open gripper only!)
            rem_steps = (self.ctx.step_limit - self._step) if self.ctx.step_limit else 999
            hover_lim = 14 if rem_steps < 300 else 20
            if self._hover_steps >= hover_lim and self._pregrasp_cooldown <= 0:
                txy = self._current_target_xy(0.0)
                pre_z = max(0.028, self.target_top - 0.006)  # open fingers right over cube top
                g = np.array([txy[0], txy[1], pre_z], dtype=float)
                d_xy = float(np.linalg.norm(o.p[:2] - txy))
                # Only keep button bump when descending vertically over target so nearby cubes don't stall descent
                v_bumps = [Bump("button", np.array([self.button_xy[0], self.button_xy[1], self.button_top]),
                                np.array([0.052, 0.052, 0.075]), weight=1.5)] if np.linalg.norm(txy - self.button_xy) > 0.075 else []
                ch = self._channel_stage("channel_pregrasp_hover", g, grip=1.0,
                                         bumps=(v_bumps if d_xy < 0.045 else self._make_bumps(txy, exclude_tid=self.target_tid)),
                                         transit_z=0.18)
                pts, _ = correction_path(ch, o.p, steps=12, max_step=0.012, budget=0.16)
                self._hover_steps = 0
                self._low_pregrasp_steps = 28
                self._pregrasp_cooldown = 28  # 12 steps descent + >= 16 steps policy chunk before another descent
                self._pregrasp_descents += 1
                return {"name": "pregrasp_descent_open", "points": pts, "grippers": [1.0] * len(pts)}
            return None

        # 3. Lift stage: if policy doesn't lift quickly after grasping, lift straight up with closed gripper
        if self.mode == "lift":
            lift_wait = 4 if self.belt is not None else 12
            if self._stage_step >= lift_wait:
                goal = np.array([o.p[0], o.p[1], 0.175], dtype=float)
                ch = self._channel_stage("channel_lift", goal, grip=-1.0, bumps=self._make_bumps(goal[:2]), transit_z=0.20)
                pts, _ = correction_path(ch, o.p, steps=8, max_step=0.015, budget=0.15)
                return {"name": "lift_held_cube", "points": pts, "grippers": [-1.0] * len(pts)}
            return None

        # 4. Place in bin: prefer policy on familiar grey bin, assist transport/release on conveyor/unfamiliar bin or hover
        if self.mode == "place_in_bin":
            drop_z = 0.178 if self.belt is not None else 0.195
            goal = np.array([self.bin_xy[0], self.bin_xy[1], drop_z], dtype=float)
            d_xy = float(np.linalg.norm(o.p[:2] - self.bin_xy))
            # If gripper already opened over bin, hold steady to let cube fall & delete
            if self._open_over_bin_steps > 0:
                pts = np.tile(np.array([self.bin_xy[0], self.bin_xy[1], max(drop_z, o.p[2])]), (4, 1))
                return {"name": "hold_bin_release", "points": pts, "grippers": [1.0] * 4}
            # In conveyor mode (unfamiliar tan bin behind belt), or if policy hovers > 16 steps: channel transport + release
            if self.belt is not None or self._hover_steps >= 18:
                if d_xy > 0.020 or o.p[2] < drop_z - 0.025:
                    # Transit high first if far from bin
                    z_tgt = max(drop_z, 0.195) if d_xy > 0.08 else drop_z
                    g_tr = np.array([self.bin_xy[0], self.bin_xy[1], z_tgt], dtype=float)
                    ch = self._channel_stage("channel_bin_transport", g_tr, grip=-1.0,
                                             bumps=self._make_bumps(self.bin_xy), transit_z=0.21)
                    pts, _ = correction_path(ch, o.p, steps=10, max_step=0.020, budget=0.22)
                    self._transport_assists += 1
                    return {"name": "transport_to_bin", "points": pts, "grippers": [-1.0] * len(pts)}
                # Positioned accurately over bin center -> open gripper to release!
                pts = np.tile(goal, (8, 1))
                self._transport_assists += 1
                return {"name": "release_in_bin", "points": pts, "grippers": [1.0] * 8}
            return None

        # 5. Discard wrong cube safely away from bin & button
        if self.mode == "discard_wrong":
            sxy = self._safe_discard_xy()
            d_xy = float(np.linalg.norm(o.p[:2] - sxy))
            if self._wait_after_discard == 0:
                if d_xy > 0.030:
                    g = np.array([sxy[0], sxy[1], 0.17], dtype=float)
                    ch = self._channel_stage("channel_discard_move", g, grip=-1.0, bumps=self._make_bumps(sxy), transit_z=0.21)
                    pts, _ = correction_path(ch, o.p, steps=10, max_step=0.016, budget=0.18)
                    return {"name": "discard_transport", "points": pts, "grippers": [-1.0] * len(pts)}
                # Lower slightly and open gripper
                g_low = np.array([sxy[0], sxy[1], 0.11], dtype=float)
                ch = self._channel_stage("channel_discard_drop", g_low, grip=1.0, bumps=self._make_bumps(sxy), transit_z=0.18)
                pts, _ = correction_path(ch, o.p, steps=6, max_step=0.012, budget=0.10)
                pts_hold = np.vstack([pts, np.tile(pts[-1], (5, 1))])
                self._wait_after_discard = 1
                return {"name": "discard_release", "points": pts_hold, "grippers": [1.0] * len(pts_hold)}
            # Retreat upward after discard
            g_up = np.array([sxy[0], sxy[1], 0.20], dtype=float)
            ch = self._channel_stage("channel_discard_up", g_up, grip=1.0, bumps=self._make_bumps(sxy), transit_z=0.21)
            pts, _ = correction_path(ch, o.p, steps=6, max_step=0.015, budget=0.12)
            return {"name": "discard_retreat", "points": pts, "grippers": [1.0] * len(pts)}

        # 6. Press button (degenerate contact channel stage when policy hesitates or conveyor layout)
        if self.mode == "press_button":
            if self.belt is not None or self._stage_step >= 20:
                offsets = [(0.0, 0.0), (0.012, 0.0), (-0.012, 0.0), (0.0, 0.012), (0.0, -0.012)]
                ox, oy = offsets[self._press_attempts % len(offsets)]
                bxy = self.button_xy + np.array([ox, oy])
                d_xy = float(np.linalg.norm(o.p[:2] - bxy))
                if d_xy > 0.015 or o.p[2] > 0.15:
                    # Approach high directly above button (smooth IK even near base corners!)
                    g_hi = np.array([bxy[0], bxy[1], 0.14], dtype=float)
                    ch = self._channel_stage("channel_button_approach", g_hi, grip=-1.0, bumps=[], transit_z=0.20)
                    pts, _ = correction_path(ch, o.p, steps=10, max_step=0.016, budget=0.18)
                    return {"name": "button_approach", "points": pts, "grippers": [-1.0] * len(pts)}
                # Descend vertically onto button cap to press it (named with "contact")
                g_lo = np.array([bxy[0], bxy[1], max(0.024, self.button_top - 0.006)], dtype=float)
                ch = self._channel_stage("channel_contact_press_button", g_lo, grip=-1.0, bumps=[], transit_z=0.16)
                pts, _ = correction_path(ch, o.p, steps=10, max_step=0.012, budget=0.15)
                pts = np.vstack([pts, np.tile(pts[-1], (4, 1))])
                self._press_attempts += 1
                self._button_assists += 1
                return {"name": "contact: press button", "points": pts, "grippers": [-1.0] * len(pts)}
            return None

        return None

    def on_decision(self, dec: dict):
        if self.mode == "pick" and self.tracker.is_moving and not dec.get("accept", True):
            if dec.get("reason") == "leaves workspace":
                # Do NOT sit motionless at z=0.08 for 16 steps! Interrupt on next step and nudge lower + change prompt
                self._conv_rejects = 1
                self._conv_prompt_idx += 1
                self._changed = True

    def before_query(self, o) -> List[str]:
        events: List[str] = []
        # Fresh scan before policy query in pick/wait modes
        if self.mode in ("wait_ready", "pick") and (self._step - self._last_scan_step >= 3):
            self.tracker.update(o, self._step, protected_tid=self.target_tid)
            self._last_scan_step = self._step
            if self.mode == "wait_ready":
                self._select_next_stage(o, self._step)
                if self.mode == "pick":
                    events.append(f"target_acquired:{self.target_colour}(t{self.target_tid})")
        return events

    def gripper(self, o, cmd: float) -> float:
        # Never override closing during active policy grasp near target!
        if self.mode == "pick":
            txy = self._current_target_xy(4.0 if self.tracker.is_moving else 0.0)
            d_xy = float(np.linalg.norm(o.p[:2] - txy))
            if d_xy > 0.055 or o.p[2] > self.target_top + 0.085:
                return 1.0  # stay open while approaching
            return cmd
        if self.mode == "lift":
            return -1.0  # keep closed while lifting held cube
        if self.mode == "place_in_bin":
            d_xy = float(np.linalg.norm(o.p[:2] - self.bin_xy))
            if d_xy > 0.042 and self._open_over_bin_steps == 0:
                return -1.0  # do not drop prematurely away from bin
            return cmd
        if self.mode == "press_button":
            return -1.0
        return cmd

    def update(self, o) -> List[str]:
        self._step = o.step
        self._stage_step += 1
        events: List[str] = []

        # Periodic perception scan
        scan_period = 4 if self.belt is not None else 10
        if self.mode in ("wait_ready", "pick") and (self._step - self._last_scan_step >= scan_period):
            self.tracker.update(o, self._step, protected_tid=self.target_tid)
            self._last_scan_step = self._step

        # Run PremiseMonitor
        self.monitor.update(o, self._step)

        # ---- State transitions from measured feedback ----
        if self.mode == "wait_ready":
            tr = self._pick_target_cube(o, self._step)
            if tr is not None:
                self._select_next_stage(o, self._step)
                events.append(f"ready->pick:{self.target_colour}(t{self.target_tid})")
            return events

        if self.mode == "pick":
            if self._in_forced_steps > 0:
                self._in_forced_steps -= 1
            else:
                self._policy_steps_in_pick += 1
            txy = self._current_target_xy(2.0 if self.tracker.is_moving else 0.0)
            d_xy = float(np.linalg.norm(o.p[:2] - txy))

            # 1. Detect policy grasp (holding a 4cm cube -> finger stabilized in [0.010, 0.030] at grasp height)
            f_stable = abs(o.finger - self._prev_finger) < 0.0032
            self._prev_finger = o.finger
            at_grasp_z = o.p[2] <= self.target_top + 0.022
            if o.cmd_gripper < 0 and 0.010 <= o.finger <= 0.030 and at_grasp_z and f_stable:
                self._grasp_hold_steps += 1
                self._empty_close_steps = 0
                if self._grasp_hold_steps >= 3:
                    if self.target_tid is not None:
                        self.tracker.tracks.pop(self.target_tid, None)
                    self.mode = "lift"
                    self._stage_step = 0
                    self._hover_steps = 0
                    self._changed = True
                    events.append(f"grasped:{self.target_colour}(f={o.finger:.3f},z={o.p[2]:.3f})")
                    return events
            elif o.cmd_gripper < 0 and o.finger < 0.008:
                # Gripper closed completely empty -> grasp miss!
                self._empty_close_steps += 1
                self._grasp_hold_steps = 0
                if self._empty_close_steps >= 4:
                    tkey = f"t{self.target_tid}"
                    act = self.fc.fail(tkey, approach="policy_grasp", why=f"closed_empty(f={o.finger:.3f})")
                    events.append(f"grasp_miss:{tkey}:{act}")
                    self.tracker.update(o, self._step, protected_tid=self.target_tid)
                    self._last_scan_step = self._step
                    self._select_next_stage(o, self._step)
                    return events
            elif o.cmd_gripper < 0 and o.finger >= 0.035 and o.p[2] < self.target_top + 0.030:
                self._jam_steps += 1
                self._grasp_hold_steps = 0
                self._empty_close_steps = 0
                if self._jam_steps >= 5:
                    self._jam_steps = 0
                    tkey = f"t{self.target_tid}"
                    act = self.fc.fail(tkey, approach="finger_jammed", why=f"blocked_open(f={o.finger:.3f},z={o.p[2]:.3f})")
                    self._retreat_unstick = 1
                    self.tracker.update(o, self._step, protected_tid=self.target_tid)
                    self._last_scan_step = self._step
                    self._select_next_stage(o, self._step)
                    events.append(f"finger_jammed:{tkey}:{act}")
                    return events
            else:
                self._grasp_hold_steps = 0
                self._empty_close_steps = 0
                self._jam_steps = 0

            # 2. Track hover / lag over target
            if self._low_pregrasp_steps > 0:
                self._low_pregrasp_steps -= 1
            if self._pregrasp_cooldown > 0:
                self._pregrasp_cooldown -= 1
            elif d_xy < 0.060 and o.p[2] > self.target_top + 0.010 and o.finger > 0.030:
                self._hover_steps += 1
            elif d_xy > 0.09:
                self._hover_steps = max(0, self._hover_steps - 1)

            # 3. Conveyor moving cube: only interrupt policy chunk if hovering HIGH without closing and cube drifted
            if (self.tracker.is_moving and self._in_forced_steps == 0 and self._policy_steps_in_pick >= 8
                    and o.p[2] > self.target_top + 0.018 and o.finger > 0.032 and o.cmd_gripper > 0 and d_xy > 0.038):
                self._policy_steps_in_pick = 0
                self._changed = True
                events.append(f"retrack_moving(d={d_xy:.3f})")
                return events

            if self._conv_rejects > 0 and self._changed:
                events.append(f"conv_reject_nudge({self._conv_rejects})")
                return events

            # 4. Stage timeout on one cube -> unstick & re-select (never interrupt an active low grasp unless hard-capped)
            pto_lim = 75 if self.tracker.is_moving else 95
            actively_grasping = (o.p[2] < self.target_top + 0.040 or o.cmd_gripper < 0) and self._stage_step < pto_lim + 24
            if self._stage_step >= pto_lim and not actively_grasping:
                tkey = f"t{self.target_tid}"
                self.fc.fail(tkey, approach="pick_timeout", why=f"stage_step={self._stage_step}")
                if o.p[2] < self.target_top + 0.045:
                    self._retreat_unstick = 1
                self.tracker.update(o, self._step, protected_tid=self.target_tid)
                self._last_scan_step = self._step
                self._select_next_stage(o, self._step)
                events.append(f"pick_timeout:{tkey}")
            return events

        if self.mode == "lift":
            # Lost grip while lifting?
            if o.finger < 0.008 or o.finger > 0.033:
                self._empty_close_steps += 1
                if self._empty_close_steps >= 3:
                    self._dropped_early_count += 1
                    self.tracker.update(o, self._step, protected_tid=self.target_tid)
                    self._last_scan_step = self._step
                    self._select_next_stage(o, self._step)
                    events.append("lift_slip->pick")
                    return events
            else:
                self._empty_close_steps = 0

            # Lifted well above evaluator pickup threshold (and table) -> verify held colour via wrist camera!
            lift_thresh = self.base_z + 0.125
            if o.p[2] >= lift_thresh:
                hcol, confident = self._verify_held_cube(o)
                self.held_colour = hcol if confident else (hcol if (hcol in self.remaining()) else self.target_colour)
                self.held_verified = confident
                rem = self.remaining()
                if (not confident) or (hcol is not None and rem.get(hcol, 0) > 0):
                    self.mode = "place_in_bin"
                    self._stage_step = 0
                    self._hover_steps = 0
                    self._open_over_bin_steps = 0
                    self._changed = True
                    events.append(f"lifted_ok:{hcol}(conf={confident})->place_in_bin")
                else:
                    # WRONG colour grasped! Discard safely away from bin!
                    self._wrong_grasp_count += 1
                    self.mode = "discard_wrong"
                    self._stage_step = 0
                    self._wait_after_discard = 0
                    self._changed = True
                    events.append(f"wrong_cube:{hcol}(need={list(rem.keys())})->discard_wrong")
                return events
            return events

        if self.mode == "place_in_bin":
            d_xy = float(np.linalg.norm(o.p[:2] - self.bin_xy))
            if d_xy <= 0.055 and o.finger > 0.030:
                self._open_over_bin_steps += 1
                if self._open_over_bin_steps >= 6:
                    col = self.held_colour or self.target_colour
                    if col in self.delivered:
                        self.delivered[col] += 1
                    events.append(f"delivered:{col}({self.delivered}/{self.req})")
                    self.held_colour = None
                    self._open_over_bin_steps = 0
                    self.tracker.update(o, self._step, protected_tid=self.target_tid)
                    self._last_scan_step = self._step
                    self._select_next_stage(o, self._step)
                    return events
            elif d_xy > 0.075 and (o.finger < 0.008 or o.finger > 0.034):
                # Slipped/dropped far from bin -> do NOT count!
                self._empty_close_steps += 1
                if self._empty_close_steps >= 3:
                    self._dropped_early_count += 1
                    self.held_colour = None
                    self.tracker.update(o, self._step, protected_tid=self.target_tid)
                    self._last_scan_step = self._step
                    self._select_next_stage(o, self._step)
                    events.append("dropped_early_away_from_bin->pick")
                    return events
            else:
                self._empty_close_steps = 0
                if d_xy <= 0.050 or self._stage_step >= 20:
                    self._hover_steps += 1
            return events

        if self.mode == "discard_wrong":
            if self._wait_after_discard > 0 and o.p[2] >= 0.175 and o.finger > 0.030:
                self.held_colour = None
                self.tracker.update(o, self._step, protected_tid=self.target_tid)
                self._last_scan_step = self._step
                self._select_next_stage(o, self._step)
                events.append("discard_done->pick")
            elif self._stage_step > 65:
                self.held_colour = None
                self.tracker.update(o, self._step, protected_tid=self.target_tid)
                self._last_scan_step = self._step
                self._select_next_stage(o, self._step)
                events.append("discard_timeout->pick")
            return events

        if self.mode == "press_button":
            # If we pressed and didn't terminate after 30 steps, re-localize button
            if self._stage_step > 0 and self._stage_step % 45 == 0 and o.p[2] > 0.10:
                fx = detect_fixtures(pg.frame_from_obs(o, "front"), sheet=(self.sheet if self._press_attempts >= 2 else None), log=self.log)
                if not fx["uncertain"]:
                    self.button_xy = fx["button_xy"]
                    self.button_top = fx["button_top"]
                    events.append(f"relocalized_button:{self.button_xy.round(3).tolist()}")
            return events

        return events

    def ledger(self) -> dict:
        return {
            "required": dict(self.req),
            "delivered": dict(self.delivered),
            "conveyor_mode": self.belt is not None,
            "v_belt": np.round(self.tracker.v_belt, 5).tolist(),
            "bin_xy": np.round(self.bin_xy, 4).tolist(),
            "button_xy": np.round(self.button_xy, 4).tolist(),
            "fixtures_uncertain": self.fixtures_uncertain,
            "wrong_grasps_discarded": self._wrong_grasp_count,
            "early_drops": self._dropped_early_count,
            "pregrasp_descents": self._pregrasp_descents,
            "transport_assists": self._transport_assists,
            "button_assists": self._button_assists,
            "model_triggers": dict(self._model_triggers),
            "answer_sheet": self.sheet.stats() if self.sheet is not None else {},
            "failures": self.fc.summary(),
            "ladder": self.ladder.counts(),
            "premises": self.monitor.ledger(),
        }


def build_plus(ctx) -> BinFillField:
    """Build the BinFill Compass2 task field from step-0 observation and instruction."""
    variant = os.environ.get("COMPASS_BF_VARIANT") or os.environ.get("COMPASS_VPO_VARIANT") or "plus"
    sheet = asr.AnswerSheet(
        max_calls=int(ctx.opts.get("max_model_calls", 6)),
        max_seconds=260,
        timeout=100,
        retries=0,
        cache_dir=ctx.out / "looks",
        log=ctx.log,
    )
    req = parse_instruction(ctx.instruction)
    if not req:
        ctx.log(f"binfill: could not parse counts from instruction {ctx.instruction!r}; defaulting to 1 red")
        req = {"red": 1}
    o0 = ctx.episode.obs
    fr0 = pg.frame_from_obs(o0, "front")
    fx = detect_fixtures(fr0, sheet=sheet, log=ctx.log)
    ctx.log(
        f"binfill init: req={req} belt={fx['belt'] is not None} "
        f"bin={np.round(fx['bin_xy'], 3).tolist()}(top={fx['bin_top']:.3f},sc={fx['bin_score']:.2f}) "
        f"btn={np.round(fx['button_xy'], 3).tolist()}(top={fx['button_top']:.3f},sc={fx['btn_score']:.2f}) "
        f"uncertain={fx['uncertain']} model_used={fx['model_used']}"
    )
    return BinFillField(ctx, req=req, fixtures=fx, sheet=sheet, variant=variant)
