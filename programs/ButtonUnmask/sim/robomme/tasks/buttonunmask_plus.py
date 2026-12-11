"""Compass2 fine skill for RoboMME-Plus ButtonUnmask.

Design overview:
- Geometry-first perception (`tasks.plus_geo`) fusing BOTH front and wrist RGB-D views on live frames.
  ButtonUnmask has no conditioning video; cubes are revealed live in one or more staggered waves and then
  covered by containers. A tall occluder pillar may hide cubes and containers from the front camera, so the
  field keeps the wrist camera at high altitude (`z ~ 0.44-0.48 m`) during observation and after the button
  press to maintain an unoccluded top-down view of the entire table.
- Stages (channel-potential stages with empty policy workspace for approach/press/retract/lift/putdown;
  frozen pi0.5 policy in control inside workspace `W_k` for container grasping, with bounded hover-assist
  pre-grasp and `FailureCounter` retries):
    observe_wave1 -> press_approach -> press_down -> press_retreat -> retract_observe
    -> [per target: pick_approach -> pick_grasp (-> pick_pregrasp / pick_lift) -> putdown_*] -> done
- Premises (`tasks.premises`):
    * TargetContainerPresent: verifies target container is still at its place (UNKNOWN when occluded).
    * NoNewRevealWave: catches late reveal waves during picking, settles, and updates memory/plan.
    * NoContainerShift: detects significant container displacement and re-tracks.
- Evidence self-checks (`tasks.evidence_check`) + Look-and-answer (`tasks.answer_sheet`):
    0 model calls when evidence is unambiguous; calls `AnswerSheet` (1 attempt, timeout 100 s, per-episode
    cap) when requested colours are missing, borderline, ambiguous, or occluded, or when a premise breaks
    and cannot be resolved mechanically. Fallbacks always retain memory (`tasks.plus_retry`).
"""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from field import Bump, Stage, Workspace, correction_path
from tasks import answer_sheet, evidence_check, plus_geo as pg, plus_retry
from tasks.premises import BROKEN, OK, UNKNOWN, Check, Premise, PremiseMonitor, Resolution
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="ButtonUnmask",
    build_plus="tasks.buttonunmask_plus:build_plus",
    skill="buttonunmask",
    injector="tools.buttonunmask.inject:make",
    opts={"max_model_calls": 4, "reserve_steps": 140},
)

# ----------------------------------------------------------------------------------------------- colour & parsing
CANONICAL_COLOURS = (
    "red", "orange", "yellow", "green", "cyan", "blue", "purple", "pink", "white", "grey", "black", "brown",
)
COLOUR_SYNONYMS = {
    "gray": "grey", "silver": "grey",
    "violet": "purple", "lavender": "purple",
    "magenta": "pink",
    "teal": "cyan", "turquoise": "cyan",
}
COUNT_WORDS = {"one": 1, "a": 1, "an": 1, "the": 1, "two": 2, "both": 2, "three": 3, "four": 4, "five": 5}
ALL_WORDS = ("all", "every", "each")


def canonical_colour(name: str) -> str:
    n = str(name or "").strip().lower()
    return COLOUR_SYNONYMS.get(n, n)


def rgb_to_hsv_deg(rgb) -> tuple[float, float, float]:
    """Convert RGB in [0, 255] to (H in [0, 360), S in [0, 1], V in [0, 1])."""
    r, g, b = [float(x) / 255.0 for x in rgb[:3]]
    mx, mn = max(r, g, b), min(r, g, b)
    d = mx - mn
    if d < 1e-6:
        h = 0.0
    elif mx == r:
        h = (60.0 * ((g - b) / d)) % 360.0
    elif mx == g:
        h = (60.0 * ((b - r) / d) + 120.0) % 360.0
    else:
        h = (60.0 * ((r - g) / d) + 240.0) % 360.0
    s = 0.0 if mx < 1e-6 else d / mx
    return h, s, mx


def classify_colour(rgb) -> tuple[str, float, tuple[float, float, float]]:
    """Classify an RGB triplet into a canonical colour name and a confidence margin in [0, 1]."""
    h, s, v = rgb_to_hsv_deg(rgb)
    # Achromatic vs chromatic separation
    if s < 0.22:
        if v < 0.30:
            name = "black"
            margin = min(1.0, (0.30 - v) / 0.15, (0.22 - s) / 0.12)
        elif v >= 0.65:
            name = "white"
            margin = min(1.0, (v - 0.65) / 0.15, (0.22 - s) / 0.12)
        else:
            name = "grey"
            margin = min(1.0, min(v - 0.30, 0.65 - v) / 0.12, (0.22 - s) / 0.12)
        return name, float(np.clip(margin, 0.0, 1.0)), (h, s, v)

    # Very dark chromatic colours are ambiguous with black
    if v < 0.16:
        return "black", 0.2, (h, s, v)

    # Chromatic sectors: (name, low_deg, high_deg)
    sectors = (
        ("red", 340.0, 360.0),
        ("red", 0.0, 18.0),
        ("orange", 18.0, 48.0),
        ("yellow", 48.0, 78.0),
        ("green", 78.0, 165.0),
        ("cyan", 165.0, 205.0),
        ("blue", 205.0, 260.0),
        ("purple", 260.0, 310.0),
        ("pink", 310.0, 340.0),
    )
    name = "red"
    edge_dist = 18.0
    for cname, lo, hi in sectors:
        if lo <= h < hi:
            name = cname
            if cname == "red":
                # wrap-around distance to 18 and 340
                d_hi = (18.0 - h) % 360.0 if h < 18.0 else (18.0 + 360.0 - h)
                d_lo = (h - 340.0) % 360.0 if h >= 340.0 else (h + 20.0)
                edge_dist = min(d_hi, d_lo)
            else:
                edge_dist = min(h - lo, hi - h)
            break
    sat_m = np.clip((s - 0.22) / 0.25, 0.0, 1.0)
    val_m = np.clip((v - 0.16) / 0.25, 0.0, 1.0)
    hue_m = np.clip(edge_dist / 10.0, 0.0, 1.0)
    return name, float(min(sat_m, val_m, hue_m)), (h, s, v)


def colour_hue_distance(hsv, target_colour: str) -> float:
    """Rough distance in [0, 1] from an (h, s, v) observation to a canonical target colour."""
    h, s, v = hsv
    tc = canonical_colour(target_colour)
    if tc == "white":
        return float(0.6 * s + 0.4 * max(0.0, 0.85 - v))
    if tc == "black":
        return float(0.5 * s + 0.5 * v)
    if tc == "grey":
        return float(0.6 * s + 0.4 * abs(v - 0.5))
    centers = {
        "red": 0.0, "orange": 36.0, "yellow": 60.0, "green": 120.0,
        "cyan": 185.0, "blue": 238.0, "purple": 283.0, "pink": 325.0, "brown": 28.0,
    }
    if tc not in centers:
        return 1.0
    c = centers[tc]
    dh = abs((h - c + 180.0) % 360.0 - 180.0) / 180.0
    ds = max(0.0, 0.35 - s)
    dv = max(0.0, 0.20 - v)
    return float(min(1.0, dh * 2.2 + ds + dv))


def parse_instruction(instruction: str) -> dict:
    """Parse ButtonUnmask instruction into an ordered list of cube-colour requests."""
    raw = str(instruction or "").strip()
    low = raw.lower()
    uncertain = False
    why = []

    # Check for tricky logical words that regex shouldn't trust alone
    for kw in ("except", "without", "not hiding", "instead of", "reverse", "skip", "unless"):
        if re.search(rf"\b{re.escape(kw)}\b", low):
            uncertain = True
            why.append(f"complex modifier {kw!r}")

    # Strip the leading button-press clause if present
    body = re.sub(r"^.*?press\s+(?:the\s+|both\s+)?buttons?(?:\s+on\s+the\s+table)?\s*[,;.]?\s*", "", low)
    if not body:
        body = low

    # Split into sequential clauses
    clauses = re.split(
        r"(?:,\s*(?:and\s+)?(?:then|followed\s+by|after\s+that|next|finally)\b|\s+\b(?:then|followed\s+by|after\s+that|finally)\b|,\s*|\s*;\s*)",
        body,
    )
    colour_alt = "|".join(sorted(list(CANONICAL_COLOURS) + list(COLOUR_SYNONYMS.keys()), key=len, reverse=True))
    col_re = re.compile(rf"\b({colour_alt})\b")

    requests = []
    for cl in clauses:
        cl = cl.strip(" .")
        if not cl:
            continue
        cols = col_re.findall(cl)
        if not cols:
            if any(w in cl for w in ("container", "cube", "box", "cup", "bin", "one")):
                # Might be a continuation clause without colour, e.g. "pick up the container" -> check if uncertain
                if not requests and ("hiding" in cl or "hide" in cl):
                    uncertain = True
                    why.append(f"unmatched clause {cl!r}")
            continue
        for c in cols:
            cn = canonical_colour(c)
            mode, cnt = "one", 1
            for w, num in COUNT_WORDS.items():
                if num >= 2 and re.search(rf"\b{w}\b", cl):
                    mode, cnt = "count", num
                    break
            if mode == "one":
                is_all = bool(re.search(r"\b(?:all|every|each)\b", cl)) or bool(
                    re.search(rf"\bcontainers?\s+(?:hiding|that\s+hide)\s+(?:the\s+)?{re.escape(c)}\s+cubes\b", cl)
                )
                if is_all:
                    mode, cnt = "all", 0
            requests.append({"color": cn, "mode": mode, "count": cnt, "raw": cl})

    if not requests:
        uncertain = True
        why.append("no colour requests parsed")

    return {"needs_button": True, "requests": requests, "uncertain": uncertain, "why": why, "raw": raw}


# ----------------------------------------------------------------------------------------------- camera projection
def project_world_to_pixel(xyz, extrinsic, K=None, img_shape=(256, 256)) -> Optional[tuple[int, int]]:
    """Project a 3D world point to (u, v) pixel coordinates; None if behind camera or out of frame."""
    try:
        if extrinsic is None:
            return None
        E = np.asarray(extrinsic, dtype=float)
        if E.shape == (4, 4):
            E = E[:3, :4]
        if E.shape != (3, 4):
            return None
        p_cam = E[:, :3] @ np.asarray(xyz, dtype=float)[:3] + E[:, 3]
        if p_cam[2] <= 0.02:
            return None
        if K is None:
            H, W = img_shape[:2]
            K = np.array([[W * 0.5, 0.0, W * 0.5], [0.0, H * 0.5, H * 0.5], [0.0, 0.0, 1.0]])
        else:
            K = np.asarray(K, dtype=float)
        uv = K @ (p_cam / p_cam[2])
        u, v = int(round(float(uv[0]))), int(round(float(uv[1])))
        H, W = img_shape[:2]
        if 0 <= u < W and 0 <= v < H:
            return u, v
        return None
    except Exception:          # noqa: BLE001
        return None


def make_projected_bbox(xyz, extrinsic, K=None, half=12, img_shape=(256, 256)):
    uv = project_world_to_pixel(xyz, extrinsic, K, img_shape)
    if uv is None:
        return None
    u, v = uv
    H, W = img_shape[:2]
    return (max(0, u - half), max(0, v - half), min(W - 1, u + half), min(H - 1, v + half))


# ----------------------------------------------------------------------------------------------- SceneMemory
@dataclass
class CubeTrack:
    cid: int
    xy_wrist: list = field(default_factory=list)
    xy_front: list = field(default_factory=list)
    rgb_samples: list = field(default_factory=list)
    cam_colours: dict = field(default_factory=lambda: {"front": [], "wrist": []})
    first_step: int = 0
    last_step: int = 0
    seen_steps: set = field(default_factory=set)
    wave_id: int = 0
    container_id: Optional[int] = None

    @property
    def xy(self) -> np.ndarray:
        if self.xy_wrist:
            return np.median(np.asarray(self.xy_wrist, dtype=float), axis=0)
        p = np.median(np.asarray(self.xy_front, dtype=float), axis=0)
        # Front camera views from +x, introducing ~6 mm +x bias on tabletop cubes
        return np.array([p[0] - 0.006, p[1]], dtype=float)

    @property
    def median_rgb(self) -> np.ndarray:
        if not self.rgb_samples:
            return np.array([128.0, 128.0, 128.0])
        return np.median(np.asarray(self.rgb_samples, dtype=float), axis=0)

    def colour_summary(self) -> tuple[str, float, tuple[float, float, float], bool]:
        """Return (name, margin, hsv, views_disagree)."""
        name, margin, hsv = classify_colour(self.median_rgb)
        disagree = False
        fc = self.cam_colours.get("front", [])
        wc = self.cam_colours.get("wrist", [])
        if fc and wc:
            fn = max(set(fc), key=fc.count)
            wn = max(set(wc), key=wc.count)
            if fn != wn:
                disagree = True
                margin = min(margin, 0.25)
        return name, margin, hsv, disagree


@dataclass
class ContainerTrack:
    bid: int
    xy_wrist: list = field(default_factory=list)
    xy_front: list = field(default_factory=list)
    first_step: int = 0
    last_step: int = 0
    last_front_step: int = -1
    last_wrist_step: int = -1
    top: float = 0.072
    bbox_front: Optional[tuple[int, int, int, int]] = None
    cube_id: Optional[int] = None
    picked: bool = False
    synthetic_from_cube: bool = False

    @property
    def xy(self) -> np.ndarray:
        if self.xy_wrist:
            return np.median(np.asarray(self.xy_wrist, dtype=float), axis=0)
        p = np.median(np.asarray(self.xy_front, dtype=float), axis=0)
        # Front camera views from +x, introducing ~9 mm +x perspective bias on 7.2 cm tall containers
        return np.array([p[0] - 0.009, p[1]], dtype=float)

    def update_xy(self, xy, cam: str, step: int, top: float = 0.072, bbox=None):
        arr = self.xy_wrist if cam == "wrist" else self.xy_front
        arr.append(np.asarray(xy, dtype=float)[:2])
        if len(arr) > 25:
            del arr[:-25]
        self.last_step = step
        if cam == "front":
            self.last_front_step = step
            if bbox is not None:
                self.bbox_front = tuple(int(v) for v in bbox)
        else:
            self.last_wrist_step = step
        self.top = 0.7 * self.top + 0.3 * float(top)
        self.synthetic_from_cube = False


class SceneMemory:
    """Fused front + wrist geometry-first memory of button, occluder, cubes, waves, and containers."""

    def __init__(self, log=None):
        self.log = log
        self.button_xy: Optional[np.ndarray] = None
        self.button_top: float = 0.033
        self.button_samples_wrist: list = []
        self.button_samples_front: list = []

        self.has_occluder: bool = False
        self.occluder_xy: Optional[np.ndarray] = None
        self.occluder_bbox_front: Optional[tuple[int, int, int, int]] = None
        self.occluder_moving: bool = False

        self.cubes: list[CubeTrack] = []
        self.containers: list[ContainerTrack] = []
        self._next_cid = 1
        self._next_bid = 1

        self.uncovered_cubes_now: int = 0
        self.uncovered_seen_ever: bool = False
        self.zero_uncovered_run: int = 0
        self.last_wave_activity_step: int = 0
        self.current_wave_id: int = 0
        self._in_wave: bool = False

        # Key frames saved per wave for look-and-answer calls
        # Each entry: {"wave": int, "step": int, "front_rgb": ndarray, "wrist_rgb": ndarray|None,
        #              "wrist_ext": ndarray|None, "wrist_K": ndarray|None, "eef_z": float, "n_cubes": int}
        self.wave_keys: list[dict] = []
        self.last_front_rgb: Optional[np.ndarray] = None
        self.last_front_ext: Optional[np.ndarray] = None
        self.last_wrist_overview: Optional[dict] = None  # high-altitude wrist frame (eef_z >= 0.32)
        self.last_front_scene = None
        self.last_wrist_scene = None
        self.last_update_step: int = -1
        self.detect_errors: int = 0

    def _say(self, msg: str):
        if self.log:
            try:
                self.log(f"  scene_mem: {msg}")
            except Exception:          # noqa: BLE001
                pass

    def _detect_view(self, o, cam: str):
        try:
            if cam == "wrist" and (o.wrist is None or o.wrist_depth is None or o.wrist_extrinsic is None):
                return None
            fr = pg.frame_from_obs(o, cam)
            return pg.detect(fr, white_balance=True)
        except Exception:              # noqa: BLE001
            self.detect_errors += 1
            return None

    def init_from_obs(self, o):
        """Initial perception at t=0: find button, occluder, and any immediately revealed cubes."""
        self.update(o, step=0, allow_button_fit=True)

    def _is_near_button(self, xy, tol=0.048) -> bool:
        if self.button_xy is None:
            return False
        return float(np.linalg.norm(np.asarray(xy[:2]) - self.button_xy[:2])) < tol

    def _find_container_near(self, xy, tol=0.048) -> Optional[ContainerTrack]:
        best, bd = None, tol
        for b in self.containers:
            d = float(np.linalg.norm(b.xy - np.asarray(xy[:2])))
            if d < bd:
                best, bd = b, d
        return best

    def _find_cube_near(self, xy, tol=0.048) -> Optional[CubeTrack]:
        best, bd = None, tol
        for c in self.cubes:
            d = float(np.linalg.norm(c.xy - np.asarray(xy[:2])))
            if d < bd:
                best, bd = c, d
        return best

    def is_front_occluded_by_pillar(self, xy, extrinsic=None) -> bool:
        """Check whether a tabletop point projects into/behind the detected tall occluder pillar in front view."""
        if not self.has_occluder or self.occluder_bbox_front is None:
            return False
        ext = extrinsic if extrinsic is not None else self.last_front_ext
        uv = project_world_to_pixel([xy[0], xy[1], 0.036], ext)
        if uv is None:
            return True
        u, v = uv
        u0, v0, u1, v1 = self.occluder_bbox_front
        return (u0 - 8 <= u <= u1 + 8) and (v0 - 8 <= v <= v1 + 8)

    def update(self, o, step: int, allow_button_fit: bool = False, holding_xy=None, ignore_cube_xys=()):
        """Update memory from current StepObs (front + wrist when high enough)."""
        self.last_update_step = step
        self.last_front_rgb = o.rgb
        self.last_front_ext = o.extrinsic

        sf = self._detect_view(o, "front")
        sw = self._detect_view(o, "wrist") if (o.p[2] >= 0.13 and o.wrist_depth is not None) else None
        self.last_front_scene = sf
        self.last_wrist_scene = sw

        # Save high-altitude wrist overview frame for occluded-object look-and-answer
        if o.wrist is not None and o.wrist_extrinsic is not None and o.p[2] >= 0.30:
            self.last_wrist_overview = {
                "step": step, "rgb": o.wrist.copy(),
                "extrinsic": np.asarray(o.wrist_extrinsic, dtype=float).copy(),
                "K": None if o.wrist_K is None else np.asarray(o.wrist_K, dtype=float).copy(),
                "eef_z": float(o.p[2]),
            }

        # 1. Occluder pillar tracking (tall dropped objects in front view)
        self.occluder_moving = False
        if sf is not None:
            talls = [d for d in sf.dropped if d.kind == "tall" and d.top >= 0.12]
            if talls:
                occ = max(talls, key=lambda d: d.area)
                new_xy = np.asarray(occ.xy, dtype=float)
                if self.occluder_xy is not None:
                    if float(np.linalg.norm(new_xy - self.occluder_xy)) > 0.0025:
                        self.occluder_moving = True
                        self.last_wave_activity_step = max(self.last_wave_activity_step, step)
                self.has_occluder = True
                self.occluder_xy = new_xy
                self.occluder_bbox_front = tuple(int(v) for v in occ.bbox)

        # 2. Button localization (t=0..10 before arm descends)
        if allow_button_fit or (self.button_xy is None and step <= 12):
            for cam, sc in (("wrist", sw), ("front", sf)):
                if sc is None:
                    continue
                # Button: tabletop height 0.016..0.052 m, larger footprint than cubes (area >= 22 cm^2)
                btns = [ob for ob in sc.objects if 0.016 <= ob.top <= 0.052 and ob.area >= 0.0022]
                if not btns and len(sc.objects) == 1 and sc.objects[0].top <= 0.055:
                    btns = [sc.objects[0]]
                if btns:
                    # Prefer largest area (button base is ~40-50 cm^2 vs cubes ~14 cm^2)
                    b = max(btns, key=lambda ob: ob.area)
                    if cam == "wrist":
                        self.button_samples_wrist.append(np.asarray(b.xy, dtype=float))
                    else:
                        self.button_samples_front.append(np.asarray(b.xy, dtype=float))
                    self.button_top = float(np.clip(b.top, 0.020, 0.055))
            if self.button_samples_wrist:
                self.button_xy = np.median(np.asarray(self.button_samples_wrist), axis=0)
            elif self.button_samples_front:
                p = np.median(np.asarray(self.button_samples_front), axis=0)
                self.button_xy = np.array([p[0] - 0.007, p[1]], dtype=float)

        # 3. Containers FIRST (so clipped container rims aren't misread as cubes!)
        prev_n_bins = len(self.containers)
        for cam, sc in (("front", sf), ("wrist", sw)):
            if sc is None:
                continue
            if cam == "wrist" and o.p[2] < 0.14:
                continue
            for ob in sc.objects:
                if not (0.055 <= ob.top <= 0.115 and 0.0012 <= ob.area <= 0.0065):
                    continue
                if self._is_near_button(ob.xy):
                    continue
                if holding_xy is not None and float(np.linalg.norm(np.asarray(ob.xy) - np.asarray(holding_xy))) < 0.055:
                    continue
                if cam == "wrist":
                    u0, v0, u1, v1 = ob.bbox
                    if u0 <= 1 or v0 <= 1 or u1 >= 254 or v1 >= 254:
                        continue
                bt = self._find_container_near(ob.xy, tol=0.050)
                if bt is None:
                    bt = ContainerTrack(bid=self._next_bid, first_step=step, last_step=step, top=float(ob.top))
                    self._next_bid += 1
                    self.containers.append(bt)
                bt.update_xy(ob.xy, cam, step, top=float(ob.top), bbox=ob.bbox if cam == "front" else None)

        if len(self.containers) > prev_n_bins:
            self.last_wave_activity_step = max(self.last_wave_activity_step, step)

        # 4. Cubes (uncovered low small objects not on button and not on an already-placed container)
        cubes_this_step = []
        for cam, sc in (("wrist", sw), ("front", sf)):
            if sc is None:
                continue
            if cam == "wrist" and o.p[2] < 0.15:
                continue
            for ob in sc.objects:
                if not (0.020 <= ob.top <= 0.048 and 0.0007 <= ob.area <= 0.0025):
                    continue
                if self._is_near_button(ob.xy, tol=0.050):
                    continue
                if cam == "wrist":
                    u0, v0, u1, v1 = ob.bbox
                    if u0 <= 3 or v0 <= 3 or u1 >= 252 or v1 >= 252:
                        continue
                # Ignore if a container is ALREADY standing on this exact spot (e.g. clipped container edge)
                existing_bin = self._find_container_near(ob.xy, tol=0.045)
                if existing_bin is not None and not existing_bin.synthetic_from_cube and (step - existing_bin.last_step) <= 6:
                    # Exception: if we are currently lifting that container, a cube underneath is expected!
                    if holding_xy is None or float(np.linalg.norm(existing_bin.xy - np.asarray(holding_xy))) > 0.06:
                        continue
                # Do not treat a newly exposed cube underneath a lifted/target container as a new wave
                if holding_xy is not None and float(np.linalg.norm(np.asarray(ob.xy) - np.asarray(holding_xy))) < 0.075:
                    continue
                if any(float(np.linalg.norm(np.asarray(ob.xy) - np.asarray(ixy))) < 0.075 for ixy in ignore_cube_xys):
                    continue
                cubes_this_step.append((cam, ob))

        # Merge cube detections into CubeTracks
        matched_cids = set()
        if cubes_this_step:
            if not self._in_wave:
                self._in_wave = True
                self.current_wave_id += 1
            for cam, ob in cubes_this_step:
                ct = self._find_cube_near(ob.xy, tol=0.048)
                if ct is None:
                    ct = CubeTrack(cid=self._next_cid, first_step=step, last_step=step, wave_id=self.current_wave_id)
                    self._next_cid += 1
                    self.cubes.append(ct)
                if cam == "wrist":
                    ct.xy_wrist.append(np.asarray(ob.xy, dtype=float))
                else:
                    ct.xy_front.append(np.asarray(ob.xy, dtype=float))
                rgb = ob.colour.get("rgb")
                if rgb is not None:
                    ct.rgb_samples.append(np.asarray(rgb, dtype=float))
                    cname, _, _ = classify_colour(rgb)
                    ct.cam_colours[cam].append(cname)
                ct.last_step = step
                ct.seen_steps.add(step)
                matched_cids.add(ct.cid)

            self.uncovered_cubes_now = len(matched_cids)
            self.uncovered_seen_ever = True
            self.zero_uncovered_run = 0
            self.last_wave_activity_step = max(self.last_wave_activity_step, step)

            # Update best key frame for this wave (prefer more visible cubes + higher wrist eef_z)
            self._maybe_save_wave_key(step, o, len(matched_cids))
        else:
            self.uncovered_cubes_now = 0
            self.zero_uncovered_run += 1
            if self.zero_uncovered_run >= 3:
                self._in_wave = False

        # 5. Bind cubes <-> containers (and create synthetic container tracks for covered cubes behind occluder)
        self._bind_cubes_to_containers(step)

    def _maybe_save_wave_key(self, step: int, o, n_cubes: int):
        wid = self.current_wave_id
        entry = next((w for w in self.wave_keys if w["wave"] == wid), None)
        score = n_cubes * 10.0 + float(o.p[2]) * 5.0
        if entry is None:
            self.wave_keys.append({
                "wave": wid, "step": step, "score": score, "n_cubes": n_cubes,
                "front_rgb": o.rgb.copy(),
                "wrist_rgb": None if o.wrist is None else o.wrist.copy(),
                "wrist_ext": None if o.wrist_extrinsic is None else np.asarray(o.wrist_extrinsic, dtype=float).copy(),
                "wrist_K": None if o.wrist_K is None else np.asarray(o.wrist_K, dtype=float).copy(),
                "eef_z": float(o.p[2]),
            })
        elif score > entry["score"]:
            entry.update(
                step=step, score=score, n_cubes=n_cubes,
                front_rgb=o.rgb.copy(),
                wrist_rgb=None if o.wrist is None else o.wrist.copy(),
                wrist_ext=None if o.wrist_extrinsic is None else np.asarray(o.wrist_extrinsic, dtype=float).copy(),
                wrist_K=None if o.wrist_K is None else np.asarray(o.wrist_K, dtype=float).copy(),
                eef_z=float(o.p[2]),
            )

    def _bind_cubes_to_containers(self, step: int):
        for c in self.cubes:
            if len(c.seen_steps) < 1:
                continue
            bt = self._find_container_near(c.xy, tol=0.052)
            if bt is not None:
                bt.cube_id = c.cid
                c.container_id = bt.bid
            elif step - c.last_step >= 4 and len(c.seen_steps) >= 2 and self.containers:
                # Cube was clearly seen, then disappeared (covered) while containers exist — if front-occluded,
                # create a container track at c.xy so we can still navigate directly over it and refine with wrist!
                if self.is_front_occluded_by_pillar(c.xy):
                    bt = ContainerTrack(
                        bid=self._next_bid, xy_wrist=[c.xy.copy()], first_step=step, last_step=step,
                        cube_id=c.cid, synthetic_from_cube=True,
                    )
                    self._next_bid += 1
                    self.containers.append(bt)
                    c.container_id = bt.bid

    def cube_of(self, bt: ContainerTrack) -> Optional[CubeTrack]:
        if bt.cube_id is None:
            return None
        return next((c for c in self.cubes if c.cid == bt.cube_id), None)

    def refine_container_with_wrist(self, o, target_bid: int) -> Optional[np.ndarray]:
        """Fine top-down wrist-camera re-localization when hovering directly over target container."""
        bt = next((b for b in self.containers if b.bid == target_bid), None)
        if bt is None or o.wrist is None or o.wrist_depth is None or o.wrist_extrinsic is None:
            return None
        sw = self._detect_view(o, "wrist")
        if sw is None:
            return None
        cands = [ob for ob in sw.objects if 0.045 <= ob.top <= 0.115 and ob.area >= 0.0008]
        if not cands:
            return None
        best = min(cands, key=lambda ob: float(np.linalg.norm(np.asarray(ob.xy) - bt.xy)))
        if float(np.linalg.norm(np.asarray(best.xy) - bt.xy)) < 0.050:
            bt.update_xy(best.xy, "wrist", o.step, top=float(best.top))
            return bt.xy
        return None

    def summary_lines(self) -> list[str]:
        lines = []
        for b in self.containers:
            c = self.cube_of(b)
            if c is not None:
                cn, m, _, dis = c.colour_summary()
                lines.append(
                    f"#{b.bid} xy=({b.xy[0]:+.3f},{b.xy[1]:+.3f}) cube={cn}(m={m:.2f}{',disagree' if dis else ''},n={len(c.seen_steps)})"
                )
            else:
                lines.append(f"#{b.bid} xy=({b.xy[0]:+.3f},{b.xy[1]:+.3f}) cube=empty/unseen")
        return lines


# ----------------------------------------------------------------------------------------------- Premises
class TargetContainerPresent(Premise):
    """Premise: the current target container is still present near its remembered xy."""
    name = "target_container_present"
    cost = 0
    stale_after = 36

    def __init__(self, field_ref: "ButtonUnmaskField"):
        self.f = field_ref
        self._miss_ticks = 0
        self._last_checked_upd = -1

    def _robot_occludes_target(self, sf, bt, extrinsic) -> bool:
        if sf is None or sf.robot is None:
            return False
        bb = bt.bbox_front or make_projected_bbox([bt.xy[0], bt.xy[1], 0.04], extrinsic, half=12)
        if bb is None:
            return False
        H, W = sf.robot.shape[:2]
        u0, v0, u1, v1 = max(0, bb[0] - 8), max(0, bb[1] - 8), min(W, bb[2] + 9), min(H, bb[3] + 9)
        return bool(np.any(sf.robot[v0:v1, u0:u1]))

    def check(self, o, step: int) -> Check:
        if self.f.phase != "pick_approach":
            self._miss_ticks = 0
            return Check(OK)
        bt = self.f.current_target()
        if bt is None:
            return Check(OK)
        if float(np.linalg.norm(o.p[:2] - bt.xy)) < 0.09 and o.p[2] < 0.22:
            self._miss_ticks = 0
            return Check(OK)
        sf = self.f.mem.last_front_scene
        sw = self.f.mem.last_wrist_scene
        if sf is None and sw is None:
            return Check(UNKNOWN, "no recent scene")
        for sc in (sw, sf):
            if sc is None:
                continue
            for ob in sc.objects:
                if ob.top >= 0.050 and float(np.linalg.norm(np.asarray(ob.xy) - bt.xy)) < 0.055:
                    self._miss_ticks = 0
                    return Check(OK)
        if self.f.mem.is_front_occluded_by_pillar(bt.xy, o.extrinsic):
            return Check(UNKNOWN, "behind occluder pillar")
        if self._robot_occludes_target(sf, bt, o.extrinsic):
            return Check(UNKNOWN, "arm occludes target")
        if step - self.f.mem.last_update_step > 4:
            return Check(UNKNOWN, "waiting for next perception tick")
        if self.f.mem.last_update_step != self._last_checked_upd:
            self._last_checked_upd = self.f.mem.last_update_step
            self._miss_ticks += 1
        if self._miss_ticks < 2:
            return Check(UNKNOWN, "single-frame miss")
        return Check(BROKEN, f"container #{bt.bid} not seen near ({bt.xy[0]:+.3f},{bt.xy[1]:+.3f})")

    def resolve(self, window) -> Optional[Resolution]:
        bt = self.f.current_target()
        if bt is None:
            return None
        sf = self.f.mem.last_front_scene
        sw = self.f.mem.last_wrist_scene
        # 1. If target is visible again at its original spot after settling, no model call needed!
        for sc in (sw, sf):
            if sc is None:
                continue
            for ob in sc.objects:
                if ob.top >= 0.050 and float(np.linalg.norm(np.asarray(ob.xy) - bt.xy)) < 0.055:
                    return Resolution(True, {"bid": bt.bid, "xy": bt.xy.tolist()}, "evidence:reappeared")
        # 2. Check if a container shifted nearby (appeared after window opened or after bt was last seen)
        # Only exclude pre-existing stationary containers (first_step < bt.last_step - 2)
        cur_step = self.f.mem.last_update_step
        stationary_xys = [
            b.xy for b in self.f.mem.containers
            if b.bid != bt.bid and b.first_step < max(1, window.opened - 10) and (cur_step - b.last_step) <= 10
        ]
        # Prefer newly created ContainerTracks that appeared near bt.xy
        new_tracks = [
            b for b in self.f.mem.containers
            if b.bid != bt.bid and b.first_step >= max(1, window.opened - 10)
            and float(np.linalg.norm(b.xy - bt.xy)) < 0.14
            and all(float(np.linalg.norm(b.xy - ox)) > 0.045 for ox in stationary_xys)
        ]
        if len(new_tracks) == 1:
            nb = new_tracks[0]
            return Resolution(True, {"bid": nb.bid, "old_bid": bt.bid, "xy": nb.xy.tolist()}, "evidence:shifted_track")
        cands = []
        for sc in (sw, sf):
            if sc is None:
                continue
            for ob in sc.objects:
                if ob.top < 0.055:
                    continue
                d_self = float(np.linalg.norm(np.asarray(ob.xy) - bt.xy))
                if d_self < 0.14 and all(float(np.linalg.norm(np.asarray(ob.xy) - ox)) > 0.045 for ox in stationary_xys):
                    cands.append((d_self, np.asarray(ob.xy, dtype=float)))
        if len(cands) == 1:
            return Resolution(True, {"bid": bt.bid, "xy": cands[0][1].tolist()}, "evidence:shifted_track")
        return None

    def best_guess(self, window) -> Optional[Resolution]:
        bt = self.f.current_target()
        if bt is None:
            return None
        return Resolution(True, {"bid": bt.bid, "xy": bt.xy.tolist()}, "best_guess:keep_memory", True)


class NoNewRevealWave(Premise):
    """Premise: no unexpected new uncovered reveal wave appears once picking has started."""
    name = "no_new_reveal_wave"
    cost = 1
    stale_after = None

    def __init__(self, field_ref: "ButtonUnmaskField"):
        self.f = field_ref

    def check(self, o, step: int) -> Check:
        if self.f.phase not in ("pick_approach", "pick_grasp", "pick_pregrasp"):
            return Check(OK)
        if self.f.mem.uncovered_cubes_now > 0:
            return Check(BROKEN, f"{self.f.mem.uncovered_cubes_now} uncovered cube(s) appeared during picking")
        return Check(OK)

    def resolve(self, window) -> Optional[Resolution]:
        # Window settled (no uncovered cubes for `quiet` steps): re-plan remaining picks from updated memory!
        return Resolution(True, {"replan": True}, "evidence:wave_settled")

    def best_guess(self, window) -> Optional[Resolution]:
        return Resolution(True, {"replan": True}, "best_guess:replan_from_memory", True)


# ----------------------------------------------------------------------------------------------- Task Field
class ButtonUnmaskField:
    """Compass2 stage machine + fused perception + premises + look-and-answer for ButtonUnmask."""

    def __init__(self, ctx, mem: SceneMemory, parsed: dict):
        self.ctx = ctx
        self.log = ctx.log
        self.mem = mem
        self.parsed = parsed
        self.variant = (
            os.environ.get("COMPASS_BU_VARIANT")
            or os.environ.get("COMPASS_VPO_VARIANT")
            or ctx.opts.get("variant")
            or "plus"
        ).strip().lower()

        self.max_calls = int(ctx.opts.get("max_model_calls", 4))
        self.sheet = answer_sheet.AnswerSheet(
            max_calls=self.max_calls, max_seconds=350, timeout=100, retries=0,
            cache_dir=ctx.out / "answer_sheet", log=ctx.log,
        )
        self.retry = plus_retry.FailureCounter(reperceive_after=2, give_up_after=5)
        self.triggers: list[str] = []
        self.fallbacks: list[str] = []
        self.evidence_reports: list[dict] = []

        # Ordered list of container bids to pick: [{"bid": int, "color": str, "uncertain": bool}]
        self.pick_queue: list[dict] = []
        self.pick_idx: int = 0
        self.picked_bids: set[int] = set()

        # Stage machine state
        self.phase: str = "observe_wave1"
        self.phase_enter_step: int = 0
        self._changed: bool = True
        self._stage: Optional[Stage] = None

        # Counters for button press & grasp/lift confirmation
        self._press_low_run: int = 0
        self._press_stall_run: int = 0
        self._press_last_z: float = 1.0
        self.button_pressed_step: Optional[int] = None
        self._overview_high_run: int = 0

        self._hover_run: int = 0
        self._hold_run: int = 0
        self._hold_low_run: int = 0
        self._lift_run: int = 0
        self._miss_run: int = 0
        self._release_run: int = 0
        self._wrist_refined_for_idx: int = -1
        self._grasp_offset: np.ndarray = np.zeros(2)

        reserve = int(ctx.opts.get("reserve_steps", 140))
        self.monitor = PremiseMonitor(
            [TargetContainerPresent(self), NoNewRevealWave(self)],
            step_limit=ctx.step_limit,
            reserve=reserve,
            quiet=10,
            quiet_max=45,
            keep_every=2,
            max_rebuilds=2,
            rebuild=self._rebuild,
            on_resolved=self._on_resolved,
            log=ctx.log,
            trace=ctx.trace,
        )
        self._stage = self._build_stage()

    # ---- helpers
    def _say(self, msg: str):
        if self.log:
            try:
                self.log(f"  bu: {msg}")
            except Exception:          # noqa: BLE001
                pass

    def _record_sheet_call(self, kind: str, trigger: str, ans):
        self.triggers.append(trigger)
        if not ans.cached:
            self.ctx.calls.append({
                "kind": kind, "trigger": trigger, "ok": ans.ok, "ids": ans.ids,
                "confidence": ans.confidence, "reason": ans.reason,
                "latency_s": round(ans.latency, 2), "usage": ans.usage,
            })

    def current_target(self) -> Optional[ContainerTrack]:
        if 0 <= self.pick_idx < len(self.pick_queue):
            bid = self.pick_queue[self.pick_idx]["bid"]
            return next((b for b in self.mem.containers if b.bid == bid), None)
        return None

    def current_color(self) -> str:
        if 0 <= self.pick_idx < len(self.pick_queue):
            return self.pick_queue[self.pick_idx]["color"]
        return "red"

    def _button_xy(self) -> np.ndarray:
        if self.mem.button_xy is not None:
            return self.mem.button_xy.copy()
        return np.array([-0.19, 0.0], dtype=float)

    def _fresh_bumps(self, exclude_bid: Optional[int] = None, exclude_button: bool = False) -> list[Bump]:
        """Build a FRESH list of Bump objects per stage (never shared across stages)."""
        bumps = []
        for b in self.mem.containers:
            if exclude_bid is not None and b.bid == exclude_bid:
                continue
            bumps.append(Bump(
                name=f"bin_{b.bid}",
                centre=np.array([b.xy[0], b.xy[1], 0.042], dtype=float),
                half=np.array([0.042, 0.042, 0.056], dtype=float),
                weight=1.2,
            ))
        if not exclude_button and self.mem.button_xy is not None:
            bumps.append(Bump(
                name="button",
                centre=np.array([self.mem.button_xy[0], self.mem.button_xy[1], 0.025], dtype=float),
                half=np.array([0.045, 0.045, 0.040], dtype=float),
                weight=1.0,
            ))
        return bumps

    def _pick_prompt(self, color: str) -> str:
        # Original pi0.5 training prompts: VideoUnmask wording focuses purely on picking up the container
        if self.variant == "prompt_btn":
            return f"first press the button, then pick up the container hiding the {color} cube"
        return f"watch the video carefully, then pick up the container hiding the {color} cube"

    def _build_stage(self) -> Stage:
        btn = self._button_xy()
        empty_ws = lambda g: Workspace(g, 0.0, -1.0)
        p = self.phase

        if p == "observe_wave1":
            # Stay high near center-table so wrist camera sees the entire table (including behind any occluder)
            g = np.array([max(-0.12, min(-0.04, 0.5 * btn[0] - 0.03)), 0.5 * btn[1], 0.48], dtype=float)
            return Stage("observe_wave1", g, [0.010, 0.010, 0.010], empty_ws(g), [],
                         prompt="press the button", gripper=-1.0, transit_z=0.48)

        if p == "press_approach":
            g = np.array([btn[0], btn[1], 0.14], dtype=float)
            return Stage("press_approach", g, [0.008, 0.008, 0.020], empty_ws(g),
                         self._fresh_bumps(exclude_button=True),
                         prompt="press the button", gripper=-1.0, transit_z=0.25)

        if p == "press_down":
            z_press = float(max(0.012, self.mem.button_top - 0.015))
            g = np.array([btn[0], btn[1], z_press], dtype=float)
            return Stage("press_down", g, [0.006, 0.006, 0.025], empty_ws(g),
                         self._fresh_bumps(exclude_button=True),
                         prompt="press the button", gripper=-1.0, transit_z=0.20, floor_z=0.010)

        if p == "press_retreat":
            g = np.array([btn[0], btn[1], 0.24], dtype=float)
            return Stage("press_retreat", g, [0.012, 0.012, 0.012], empty_ws(g), [],
                         prompt="press the button", gripper=1.0, transit_z=0.24)

        if p == "retract_observe":
            # High centered overview so wrist camera sees Wave 2 / Wave 3 even behind an occluder pillar
            g = np.array([-0.04, 0.0, 0.44], dtype=float)
            return Stage("retract_observe", g, [0.012, 0.012, 0.012], empty_ws(g), [],
                         prompt=self.ctx.instruction, gripper=1.0, transit_z=0.44)

        # Target-specific stages
        bt = self.current_target()
        col = self.current_color()
        tx, ty = (bt.xy[0], bt.xy[1]) if bt is not None else (0.0, 0.0)
        bid = bt.bid if bt is not None else None
        gx, gy = tx + float(self._grasp_offset[0]), ty + float(self._grasp_offset[1])

        if p == "pick_approach":
            g = np.array([gx, gy, 0.165], dtype=float)
            return Stage(f"pick_approach_{self.pick_idx}", g, [0.008, 0.008, 0.020], empty_ws(g),
                         self._fresh_bumps(exclude_bid=bid),
                         prompt=self._pick_prompt(col), gripper=1.0, transit_z=0.25)

        if p == "pick_pregrasp":
            # Bounded hover-assist: lower open gripper to pre-grasp height over knob, then hand closing to policy
            g = np.array([gx, gy, 0.072], dtype=float)
            return Stage(f"pick_pregrasp_{self.pick_idx}", g, [0.006, 0.006, 0.020], empty_ws(g),
                         self._fresh_bumps(exclude_bid=bid),
                         prompt=self._pick_prompt(col), gripper=1.0, transit_z=0.22)

        if p == "pick_grasp":
            g = np.array([gx, gy, 0.068], dtype=float)
            ws = Workspace(g, radius=0.055, z_max=0.23, guard=0.25)
            return Stage(f"pick_grasp_{self.pick_idx}", g, [0.018, 0.018, 0.025], ws,
                         self._fresh_bumps(exclude_bid=bid),
                         prompt=self._pick_prompt(col), gripper=1.0, transit_z=0.24)

        if p == "pick_lift":
            # Transport after confirmed policy grasp
            g = np.array([tx, ty, 0.215], dtype=float)
            return Stage(f"pick_lift_{self.pick_idx}", g, [0.012, 0.012, 0.015], empty_ws(g),
                         self._fresh_bumps(exclude_bid=bid),
                         prompt=self._pick_prompt(col), gripper=-1.0, transit_z=0.24)

        if p == "putdown_lower":
            g = np.array([tx, ty, 0.066], dtype=float)
            return Stage(f"putdown_lower_{self.pick_idx}", g, [0.008, 0.008, 0.020], empty_ws(g),
                         self._fresh_bumps(exclude_bid=bid),
                         prompt="put down the container", gripper=-1.0, transit_z=0.22)

        if p == "putdown_release":
            g = np.array([tx, ty, 0.068], dtype=float)
            return Stage(f"putdown_release_{self.pick_idx}", g, [0.008, 0.008, 0.008], empty_ws(g),
                         self._fresh_bumps(exclude_bid=bid),
                         prompt="put down the container", gripper=1.0, transit_z=0.22)

        if p == "putdown_retreat":
            g = np.array([tx, ty, 0.215], dtype=float)
            return Stage(f"putdown_retreat_{self.pick_idx}", g, [0.012, 0.012, 0.012], empty_ws(g), [],
                         prompt="put down the container", gripper=1.0, transit_z=0.22)

        # done: hold final lifted container cleanly
        g = np.array([tx, ty, 0.22], dtype=float)
        return Stage("done", g, [0.015, 0.015, 0.015], empty_ws(g), [],
                     prompt=self._pick_prompt(col), gripper=-1.0, transit_z=0.24)

    def _enter(self, phase: str, step: int, note: str = "") -> str:
        self.phase = phase
        self.phase_enter_step = step
        self._changed = True
        if phase in ("pick_approach", "pick_grasp"):
            self._hover_run = 0
            self._hold_run = 0
            self._hold_low_run = 0
            self._lift_run = 0
            self._miss_run = 0
        if phase == "putdown_release":
            self._release_run = 0
        self._stage = self._build_stage()
        return f"stage->{phase}" + (f" ({note})" if note else "")

    # ---- target resolution + evidence self-checks + AnswerSheet
    def _build_candidates_for_sheet(self, cam: str, extrinsic, K=None):
        """Return candidate dicts with id=bid, bbox in `cam`, and descriptive fields."""
        cands = []
        for b in self.mem.containers:
            if cam == "front" and b.bbox_front is not None:
                bb = b.bbox_front
            else:
                bb = make_projected_bbox([b.xy[0], b.xy[1], 0.036], extrinsic, K, half=12)
            if bb is None:
                continue
            c = self.mem.cube_of(b)
            cn = c.colour_summary()[0] if c is not None else "unknown"
            cands.append({
                "id": b.bid, "bbox": bb, "world_xy": f"({b.xy[0]:+.3f},{b.xy[1]:+.3f})",
                "tracker_cube": cn,
            })
        return cands

    def _ask_sheet_for_request(self, req: dict, exclude_bids: set[int], reason: str, live_only: bool = False) -> Optional[list[int]]:
        """Look-and-answer call on decisive raw wave key frames + current container-numbered frame."""
        if self.variant == "nomodel":
            self.fallbacks.append(f"nomodel_skip:{reason}")
            return None
        if not self.mem.containers or self.mem.last_front_rgb is None:
            return None

        col = req["color"]
        mode = req["mode"]
        cnt = req["count"]

        # Choose view: if occluder is present and we have a high wrist overview + wrist wave frames, include wrist
        use_wrist = bool(
            self.mem.has_occluder
            and self.mem.last_wrist_overview is not None
            and any(w.get("wrist_rgb") is not None and w.get("eef_z", 0.0) >= 0.22 for w in self.mem.wave_keys)
        )

        if use_wrist:
            wo = self.mem.last_wrist_overview
            cands = self._build_candidates_for_sheet("wrist", wo["extrinsic"], wo["K"])
            # Pre-annotate each wrist wave key frame with projected candidate boxes using that frame's own pose
            keys = []
            for w in self.mem.wave_keys:
                if w.get("wrist_rgb") is not None and w.get("wrist_ext") is not None and w.get("eef_z", 0.0) >= 0.20:
                    w_cands = self._build_candidates_for_sheet("wrist", w["wrist_ext"], w.get("wrist_K"))
                    ann = answer_sheet.numbered(w["wrist_rgb"], w_cands, colour=(0, 255, 255),
                                                title=f"WRIST WAVE {w['wave']} (t={w['step']})")
                    keys.append((f"wrist wave {w['wave']} step {w['step']} (cubes uncovered)", np.asarray(ann)))
            current_rgb = wo["rgb"]
            mark_keys = False
            blends = False
            crops = 0
        else:
            cands = self._build_candidates_for_sheet("front", self.mem.last_front_ext)
            keys = [(f"front wave {w['wave']} step {w['step']} (cubes uncovered)", w["front_rgb"])
                    for w in self.mem.wave_keys if w.get("front_rgb") is not None]
            current_rgb = self.mem.last_front_rgb
            if live_only:
                cur_step = self.mem.last_update_step
                live_ids = {b.bid for b in self.mem.containers if (cur_step - b.last_step) <= 10}
                cands = [c for c in cands if c["id"] in live_ids] or cands
            mark_keys = not live_only
            blends = False if live_only else min(2, len(keys))
            crops = 0 if live_only else min(2, len(keys))

        if not cands:
            return None

        cands = [c for c in cands if c["id"] not in exclude_bids]
        if not cands:
            return None

        if mode == "all":
            q = f"Which numbered container(s) are hiding ALL {col} cube(s)?"
            n_ans = None
        elif mode == "count" and cnt > 1:
            q = f"Which {cnt} numbered containers are hiding {col} cubes?"
            n_ans = cnt
        else:
            q = f"Which numbered container is hiding the {col} cube?"
            n_ans = 1

        hint = "; ".join(self.mem.summary_lines()[:16])
        ans = self.sheet.ask(
            q, candidates=cands, current=current_rgb, keys=keys, hint=hint,
            mark_keys=mark_keys, blends=blends, crops=crops, n_answers=n_ans,
            extra_text=f"Trigger reason: {reason}. Ignore containers without a {col} cube underneath.",
        )
        self._record_sheet_call("look_and_answer", reason, ans)
        if ans.ok and ans.ids and ans.confidence != "low":
            valid_ids = {c["id"] for c in cands}
            chosen = [i for i in ans.ids if i in valid_ids]
            if chosen:
                return chosen
        return None

    def _resolve_plan(self, step: int, keep_picked: bool = True) -> list[str]:
        """Compile ordered pick queue from SceneMemory with evidence self-checks and look-and-answer on uncertainty."""
        ev = []
        used = set(self.picked_bids) if keep_picked else set()
        reqs = list(self.parsed.get("requests", []))

        # Check instruction uncertainty (if regex parser flagged ambiguity)
        if self.parsed.get("uncertain") and self.variant != "nomodel" and self.ctx.skill is not None:
            ans = self.ctx.compile()
            self.triggers.append("instruction_uncertain")
            if ans and ans.get("confident") and ans.get("requests"):
                reqs = ans["requests"]
                self.parsed["requests"] = reqs
                ev.append(f"llm parsed {len(reqs)} requests")

        # Evidence self-checks across all observed cubes & containers
        cube_objs = []
        for b in self.mem.containers:
            c = self.mem.cube_of(b)
            if c is not None:
                cn, margin, hsv, disagree = c.colour_summary()
                cube_objs.append({"bid": b.bid, "colour": {"name": cn}, "margin": margin,
                                  "hsv": hsv, "disagree": disagree, "area": 0.0014, "xy": b.xy})
        needed_colours = [r["color"] for r in reqs]
        needed_counts = {}
        for r in reqs:
            needed_counts[r["color"]] = needed_counts.get(r["color"], 0) + max(1, int(r.get("count", 1)))

        ok_ev, ev_reasons = evidence_check.all_ok(
            evidence_check.count_plausible(len(self.mem.containers), lo=max(1, len(reqs)), what="containers"),
            evidence_check.colours_found(cube_objs, needed=needed_colours, counts=needed_counts),
        )
        self.evidence_reports.append({"step": step, "ok": ok_ev, "reasons": ev_reasons,
                                      "n_containers": len(self.mem.containers), "n_cubes": len(self.mem.cubes)})
        self._say(f"resolve_plan: {len(self.mem.containers)} bins, {len(self.mem.cubes)} cubes, "
                  f"ev_ok={ok_ev} ({ev_reasons}); " + " | ".join(self.mem.summary_lines()))

        new_queue = []
        last_xy = self._button_xy()
        for r in reqs:
            col = canonical_colour(r["color"])
            mode = r.get("mode", "one")
            cnt = int(r.get("count", 1)) if mode != "all" else 0

            # Exact canonical matches not yet used
            matches = [x for x in cube_objs if x["bid"] not in used and x["colour"]["name"] == col]
            # Check uncertainty conditions for this request
            req_reasons = []
            if not matches:
                req_reasons.append(f"no_{col}_found")
            elif mode == "count" and len(matches) < cnt:
                req_reasons.append(f"few_{col}:{len(matches)}<{cnt}")
            elif mode == "one" and len(matches) > 1:
                req_reasons.append(f"multiple_{col}:{len(matches)}")
            if any(x["margin"] < 0.35 or x["disagree"] for x in matches):
                req_reasons.append(f"low_margin_{col}")
            # Near-miss non-matched cube in HSV space (e.g. dim/tinted light or orange/yellow border)
            near_miss = [
                x for x in cube_objs
                if x["bid"] not in used and x["colour"]["name"] != col and colour_hue_distance(x["hsv"], col) < 0.24
            ]
            if near_miss:
                req_reasons.append(f"near_miss_{col}:{[x['bid'] for x in near_miss]}")
            # If "all" mode and there are containers with no observed cube AND occluder was present
            if mode == "all" and self.mem.has_occluder:
                unseen_occ = [
                    b for b in self.mem.containers
                    if b.bid not in used and b.cube_id is None and self.mem.is_front_occluded_by_pillar(b.xy)
                ]
                if unseen_occ:
                    req_reasons.append(f"occluded_unseen_bins:{[b.bid for b in unseen_occ]}")

            chosen_bids = []
            uncertain_flag = False
            if req_reasons:
                reason_str = ",".join(req_reasons)
                ev.append(f"uncertain({col}): {reason_str}")
                ans_bids = self._ask_sheet_for_request(r, used, reason_str)
                if ans_bids:
                    chosen_bids = ans_bids
                    ev.append(f"answer_sheet({col})->{chosen_bids}")
                else:
                    uncertain_flag = True
                    self.fallbacks.append(f"heuristic_color:{col}:{reason_str}")

            if not chosen_bids:
                if matches:
                    if mode == "all":
                        chosen_bids = [x["bid"] for x in matches]
                    else:
                        # Prefer highest confidence margin, then closest
                        matches.sort(key=lambda x: (-x["margin"], float(np.linalg.norm(x["xy"] - last_xy))))
                        chosen_bids = [x["bid"] for x in matches[:max(1, cnt)]]
                else:
                    # Fallback that KEEPS memory: rank observed cubes by HSV distance to requested colour
                    avail_cubes = [x for x in cube_objs if x["bid"] not in used]
                    if avail_cubes:
                        avail_cubes.sort(key=lambda x: colour_hue_distance(x["hsv"], col))
                        chosen_bids = [x["bid"] for x in avail_cubes[:max(1, cnt)]]
                    else:
                        avail_bins = [b for b in self.mem.containers if b.bid not in used]
                        if avail_bins:
                            chosen_bids = [avail_bins[0].bid]
                    uncertain_flag = True

            # Order multiple picks (e.g. "all green") greedily by nearest-next to save steps
            ordered = []
            rem = list(chosen_bids)
            while rem:
                rem.sort(key=lambda bid: float(np.linalg.norm(
                    next(b.xy for b in self.mem.containers if b.bid == bid) - last_xy
                )))
                nxt = rem.pop(0)
                ordered.append(nxt)
                last_xy = next(b.xy for b in self.mem.containers if b.bid == nxt)
            for bid in ordered:
                if bid not in used:
                    used.add(bid)
                    new_queue.append({"bid": bid, "color": col, "uncertain": uncertain_flag})

        if keep_picked:
            prefix = self.pick_queue[:self.pick_idx]
            self.pick_queue = prefix + new_queue
        else:
            self.pick_queue = new_queue
            self.pick_idx = 0
        ev.append("plan=" + ",".join(f"#{q['bid']}:{q['color']}" for q in self.pick_queue))
        return ev

    # ---- premise callbacks
    def _rebuild(self, window, info):
        if self.variant == "nomodel":
            self.fallbacks.append("nomodel_skip:rebuild")
            return None
        bt = self.current_target()
        if bt is None or self.mem.last_front_rgb is None:
            return None
        col = self.current_color()
        chosen = self._ask_sheet_for_request({"color": col, "mode": "one", "count": 1},
                                             self.picked_bids, f"premise_rebuild:{info.get('broken')}", live_only=True)
        if chosen:
            nb = next((b for b in self.mem.containers if b.bid == chosen[0]), None)
            if nb is not None:
                return Resolution(True, {"bid": nb.bid, "xy": nb.xy.tolist()}, "model")
        return None

    def _on_resolved(self, name: str, r: Resolution):
        if not r.decided or r.value is None:
            return
        if name == "no_new_reveal_wave" and isinstance(r.value, dict) and r.value.get("replan"):
            self._resolve_plan(self.mem.last_update_step, keep_picked=True)
            self._stage = self._build_stage()
            self._changed = True
        elif name == "target_container_present" and isinstance(r.value, dict):
            bid = r.value.get("bid")
            old_bid = r.value.get("old_bid")
            xy = r.value.get("xy")
            if bid is not None and 0 <= self.pick_idx < len(self.pick_queue):
                if old_bid is not None and old_bid != bid:
                    old_bt = next((b for b in self.mem.containers if b.bid == old_bid), None)
                    new_bt = next((b for b in self.mem.containers if b.bid == bid), None)
                    if old_bt is not None and new_bt is not None:
                        if new_bt.cube_id is None:
                            new_bt.cube_id = old_bt.cube_id
                        self.mem.containers = [b for b in self.mem.containers if b.bid != old_bid]
                self.pick_queue[self.pick_idx]["bid"] = bid
                bt = next((b for b in self.mem.containers if b.bid == bid), None)
                if bt is not None and xy is not None:
                    bt.update_xy(xy, "front", self.mem.last_update_step)
                self._wrist_refined_for_idx = -1
                self._grasp_offset = np.zeros(2)
                self._stage = self._build_stage()
                self._changed = True

    # ---- runtime interface
    def stage(self) -> Stage:
        return self._stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def forced_plan(self, o):
        """Channel-potential descent (`field.correction_path`) for empty-workspace stages; grasping stays with pi0.5."""
        if self.phase == "pick_grasp" or self.monitor.hold:
            return None
        st = self._stage
        if st is None:
            return None
        if self.phase == "press_down":
            name = "channel button press contact"
            max_step, steps = 0.014, 8
        elif self.phase in ("press_approach", "press_retreat", "retract_observe", "pick_approach", "putdown_retreat"):
            name = f"channel {self.phase}"
            max_step, steps = 0.018, 8
        elif self.phase in ("observe_wave1", "putdown_release", "done"):
            name = f"channel {self.phase}"
            max_step, steps = 0.012, 6
        else:
            # pick_pregrasp, pick_lift, putdown_lower
            name = f"channel {self.phase}"
            max_step, steps = 0.013, 8
        pts, _info = correction_path(st, o.p, steps, max_step=max_step, budget=max_step * steps + 0.02)
        g_val = self.gripper(o, float(st.gripper if st.gripper is not None else 1.0))
        return {"name": name, "points": pts, "grippers": [g_val] * len(pts)}

    def gripper(self, o, g: float) -> float:
        """Enforce gripper channel on non-grasp channel-potential stages; leave grasping to policy."""
        if self.phase in ("observe_wave1", "press_approach", "press_down", "pick_lift", "putdown_lower", "done"):
            return -1.0
        if self.phase in ("press_retreat", "retract_observe", "pick_approach", "pick_pregrasp",
                          "putdown_release", "putdown_retreat"):
            return 1.0
        return g

    def update(self, o) -> list[str]:
        ev = []
        step = o.step
        stage_steps = step - self.phase_enter_step

        # 1. Perception tick (frequent during reveal/observe; periodic during picking)
        holding_xy = None
        if self.phase in ("pick_lift", "putdown_lower", "putdown_release", "done") or self._hold_run >= 3:
            bt = self.current_target()
            if bt is not None:
                holding_xy = bt.xy
        if self.phase in ("observe_wave1", "press_approach", "press_down", "press_retreat", "retract_observe"):
            should_detect = (step % 2 == 0)
        else:
            should_detect = (step % 4 == 0) or (stage_steps == 0)
        ignore_xys = [b.xy for b in self.mem.containers if b.picked]
        if self.phase in ("pick_grasp", "pick_lift", "putdown_lower", "putdown_release", "putdown_retreat", "done"):
            bt_cur = self.current_target()
            if bt_cur is not None:
                ignore_xys.append(bt_cur.xy)
        if should_detect:
            self.mem.update(o, step, allow_button_fit=(step <= 10), holding_xy=holding_xy, ignore_cube_xys=ignore_xys)

        # 2. Premise monitor (only active during picking phases)
        if self.phase in ("pick_approach", "pick_grasp", "pick_pregrasp"):
            self.monitor.update(o, step)
            if self.monitor.hold:
                return ev

        # 3. Stage transitions
        if self.phase == "observe_wave1":
            # Observe initial / Wave 1 cubes from high wrist altitude, then descend in plenty of time for step<90
            if (step >= 18 and self.mem.uncovered_seen_ever) or step >= 24:
                ev.append(self._enter("press_approach", step,
                                      f"btn=({self._button_xy()[0]:+.3f},{self._button_xy()[1]:+.3f})"))
            return ev

        if self.phase == "press_approach":
            btn = self._button_xy()
            xy_err = float(np.linalg.norm(o.p[:2] - btn[:2]))
            if (xy_err < 0.015 and o.p[2] < 0.17) or step >= 50:
                self._press_low_run = 0
                self._press_stall_run = 0
                self._press_last_z = float(o.p[2])
                ev.append(self._enter("press_down", step, f"xy_err={xy_err*100:.1f}cm"))
            return ev

        if self.phase == "press_down":
            btn = self._button_xy()
            xy_err = float(np.linalg.norm(o.p[:2] - btn[:2]))
            confirm_z = self.mem.button_top - 0.0055
            if xy_err < 0.030 and o.p[2] <= confirm_z:
                self._press_low_run += 1
            else:
                self._press_low_run = 0
            if xy_err < 0.030 and o.p[2] <= self.mem.button_top + 0.002 and abs(float(o.p[2]) - self._press_last_z) < 0.0012:
                self._press_stall_run += 1
            else:
                self._press_stall_run = 0
            self._press_last_z = float(o.p[2])
            if self._press_low_run >= 4 or self._press_stall_run >= 6 or step >= 84:
                self.button_pressed_step = step
                ev.append(self._enter("press_retreat", step, f"z={o.p[2]:.4f}"))
            return ev

        if self.phase == "press_retreat":
            if o.p[2] >= 0.21 or stage_steps >= 20:
                self._overview_high_run = 0
                ev.append(self._enter("retract_observe", step, f"z={o.p[2]:.3f}"))
            return ev

        if self.phase == "retract_observe":
            # Wait for all reveal waves to complete & settle while keeping wrist camera high
            if o.p[2] >= 0.36:
                self._overview_high_run += 1
            quiet_needed = 22
            high_ok = (self._overview_high_run >= 6) if self.mem.has_occluder else (o.p[2] >= 0.24 or stage_steps >= 10)
            quiet_ok = (self.mem.zero_uncovered_run >= 4) and (step - self.mem.last_wave_activity_step >= quiet_needed)
            have_bins = len(self.mem.containers) >= 1
            # Never wait past step 240 or step_limit - reserve
            cap_step = 240
            if self.ctx.step_limit is not None:
                cap_step = min(cap_step, max(120, self.ctx.step_limit - 180))
            if (high_ok and quiet_ok and have_bins) or (have_bins and step >= cap_step):
                self.mem.update(o, step, allow_button_fit=False)
                ev.extend(self._resolve_plan(step, keep_picked=False))
                if self.pick_queue:
                    ev.append(self._enter("pick_approach", step, f"target #{self.pick_queue[0]['bid']}:{self.pick_queue[0]['color']}"))
                else:
                    ev.append(self._enter("done", step, "empty plan"))
            return ev

        # ---- Per-target pick / putdown stages
        bt = self.current_target()
        if bt is None:
            if self.phase != "done":
                ev.append(self._enter("done", step, "no remaining target"))
            return ev

        if self.phase == "pick_approach":
            xy_err = float(np.linalg.norm(o.p[:2] - (bt.xy + self._grasp_offset)))
            # Once hovering cleanly over container, refine container xy with top-down wrist view!
            if xy_err < 0.025 and 0.13 <= o.p[2] <= 0.21 and self._wrist_refined_for_idx != self.pick_idx:
                ref = self.mem.refine_container_with_wrist(o, bt.bid)
                self._wrist_refined_for_idx = self.pick_idx
                if ref is not None:
                    self._stage = self._build_stage()
                    ev.append(f"wrist_refine #{bt.bid}->({ref[0]:+.3f},{ref[1]:+.3f})")
                    xy_err = float(np.linalg.norm(o.p[:2] - (bt.xy + self._grasp_offset)))
            if (xy_err < 0.015 and 0.135 <= o.p[2] <= 0.185 and o.finger >= 0.030) or stage_steps >= 48:
                ev.append(self._enter("pick_grasp", step, f"#{bt.bid} xy_err={xy_err*100:.1f}cm"))
            return ev

        if self.phase == "pick_pregrasp":
            xy_err = float(np.linalg.norm(o.p[:2] - (bt.xy + self._grasp_offset)))
            if (o.p[2] <= 0.082 and xy_err < 0.018) or stage_steps >= 24:
                ev.append(self._enter("pick_grasp", step, f"pregrasp_done z={o.p[2]:.3f}"))
            return ev

        if self.phase == "pick_grasp":
            # Measure grasp / lift / hover / miss strictly from robot state feedback
            holding = (o.cmd_gripper < 0.0) and (0.007 <= o.finger <= 0.033)
            closed_empty = (o.cmd_gripper < 0.0) and (o.finger < 0.007) and (o.p[2] < 0.105)

            if holding:
                self._hold_run += 1
                self._miss_run = 0
                self._hover_run = 0
                if o.p[2] >= 0.195:
                    self._lift_run += 1
                    self._hold_low_run = 0
                else:
                    self._lift_run = 0
                    self._hold_low_run += 1
            else:
                self._hold_run = 0
                self._hold_low_run = 0
                self._lift_run = 0
                if closed_empty:
                    self._miss_run += 1
                else:
                    self._miss_run = 0
                if o.p[2] > 0.105:
                    self._hover_run += 1
                else:
                    self._hover_run = 0

            # 1. Pickup confirmed (holding + clearly above 0.15m evaluator threshold -> tcp z >= 0.195m)
            if self._lift_run >= 4:
                return self._on_pick_confirmed(step, bt, ev)

            # 2. Policy grasped the container but stalled low -> transport-lift with field channel!
            if self._hold_run >= 6 and self._hold_low_run >= 18:
                ev.append(self._enter("pick_lift", step, f"assist_lift finger={o.finger:.4f} z={o.p[2]:.3f}"))
                return ev

            # 3. Hover guard (Lesson 7): policy hovers without descending -> pre-grasp assist (open gripper!)
            if self._hover_run >= 24:
                self._hover_run = 0
                ev.append(self._enter("pick_pregrasp", step, f"hover_assist z={o.p[2]:.3f}"))
                return ev

            # 4. Grasp miss (closed on air) or stage timeout -> FailureCounter retry with changed approach
            if self._miss_run >= 8 or stage_steps >= 130:
                sig = f"off={self._grasp_offset.round(3).tolist()}"
                act = self.retry.fail(bt.bid, sig, "closed_empty" if self._miss_run >= 8 else "grasp_timeout")
                ev.append(f"retry #{bt.bid} ({act}, fails={self.retry.count(bt.bid)})")
                if act == "reperceive":
                    self.mem.update(o, step, allow_button_fit=False)
                    self._wrist_refined_for_idx = -1
                offsets = [np.array([0.0, 0.0]), np.array([-0.008, 0.0]), np.array([0.008, 0.0]),
                           np.array([0.0, -0.008]), np.array([0.0, 0.008])]
                nxt_sig = self.retry.next_approach(bt.bid, [f"off={x.round(3).tolist()}" for x in offsets])
                if nxt_sig is not None:
                    for x in offsets:
                        if f"off={x.round(3).tolist()}" == nxt_sig:
                            self._grasp_offset = x
                            break
                else:
                    self._grasp_offset = np.zeros(2)
                ev.append(self._enter("pick_approach", step, f"reapproach off={self._grasp_offset.round(3).tolist()}"))
            return ev

        if self.phase == "pick_lift":
            if o.finger < 0.007 and stage_steps >= 6:
                self.retry.fail(bt.bid, "lift_slip", "dropped_during_lift")
                ev.append(self._enter("pick_approach", step, "dropped during lift -> retry"))
                return ev
            if o.p[2] >= 0.195:
                self._lift_run += 1
            else:
                self._lift_run = 0
            if self._lift_run >= 4 or stage_steps >= 32:
                return self._on_pick_confirmed(step, bt, ev)
            return ev

        if self.phase == "putdown_lower":
            if o.p[2] <= 0.075 or stage_steps >= 26:
                ev.append(self._enter("putdown_release", step, f"z={o.p[2]:.3f}"))
            return ev

        if self.phase == "putdown_release":
            if o.finger >= 0.030:
                self._release_run += 1
            else:
                self._release_run = 0
            if self._release_run >= 3 or stage_steps >= 14:
                ev.append(self._enter("putdown_retreat", step, f"finger={o.finger:.4f}"))
            return ev

        if self.phase == "putdown_retreat":
            if o.p[2] >= 0.185 or stage_steps >= 22:
                self.pick_idx += 1
                self._grasp_offset = np.zeros(2)
                self._wrist_refined_for_idx = -1
                if self.pick_idx < len(self.pick_queue):
                    nxt = self.pick_queue[self.pick_idx]
                    ev.append(self._enter("pick_approach", step, f"next #{nxt['bid']}:{nxt['color']}"))
                else:
                    ev.append(self._enter("done", step, "all picks complete"))
            return ev

        return ev

    def _on_pick_confirmed(self, step: int, bt: ContainerTrack, ev: list[str]) -> list[str]:
        bt.picked = True
        self.picked_bids.add(bt.bid)
        self.retry.success(bt.bid)
        ev.append(f"picked #{bt.bid}:{self.current_color()} (idx {self.pick_idx + 1}/{len(self.pick_queue)})")
        if self.pick_idx + 1 >= len(self.pick_queue):
            ev.append(self._enter("done", step, "final pick lifted"))
        else:
            ev.append(self._enter("putdown_lower", step, f"putdown #{bt.bid}"))
        return ev

    def ledger(self) -> dict:
        return {
            "stage": self._stage.name if self._stage else self.phase,
            "variant": self.variant,
            "button_xy": None if self.mem.button_xy is None else self.mem.button_xy.round(4).tolist(),
            "button_pressed_step": self.button_pressed_step,
            "has_occluder": self.mem.has_occluder,
            "n_containers": len(self.mem.containers),
            "n_cubes": len(self.mem.cubes),
            "n_waves": len(self.mem.wave_keys),
            "parsed": self.parsed,
            "pick_queue": self.pick_queue,
            "pick_idx": self.pick_idx,
            "triggers": self.triggers,
            "fallbacks": self.fallbacks,
            "evidence": self.evidence_reports[-5:],
            "retry": self.retry.summary(),
            "sheet_calls": self.sheet.calls,
            "detect_errors": self.mem.detect_errors,
            "premises": self.monitor.ledger(),
        }


def build_plus(ctx):
    """Build ButtonUnmaskField from the initial observation packet and instruction (0 LLM calls when clear)."""
    mem = SceneMemory(log=ctx.log)
    mem.init_from_obs(ctx.episode.obs)
    parsed = parse_instruction(ctx.instruction)
    ctx.log(f"ButtonUnmask build_plus: button={None if mem.button_xy is None else mem.button_xy.round(3).tolist()} "
            f"occluder={mem.has_occluder} init_cubes={len(mem.cubes)} parsed={parsed['requests']} "
            f"uncertain={parsed['uncertain']}")
    return ButtonUnmaskField(ctx, mem, parsed)
