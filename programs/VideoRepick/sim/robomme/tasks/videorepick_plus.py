"""COMPASS2-High fine skill for RoboMME-Plus VideoRepick.

Architecture:
  1. Multi-view (front + wrist) geometry-first perception (`plus_geo` + fast above-table capsule masking).
     - Fuses wrist (overhead, sees behind front-camera occluders) and front (wide table coverage).
     - Detects static button, tall static occluders (3D obstacle bumps), and movable target/distractor objects.
     - Measures object height, footprint area, and expected count at runtime (never hardcoded to cubes).
  2. Full-video multi-view global Hungarian + constant-velocity tracker (up to 512 sampled frames + exec reset).
     - Identifies demo grasp/release from proprioception, tracks every object simultaneously with split-on-merge,
       and logs every risky event (close pass, component merge, dropout, low assignment margin) on the target.
  3. High-effort VLM verification & event-localized disambiguation (`gpt-6.1-sol`, `effort="high"`).
     - Proactive unbiased initial binding + repeat-count check on dense grasp/drop frames (best unobstructed view).
     - Event-localized dense-window tracing across every risky close-pass / dropout / occlusion window (never
       anchoring on the tracker guess; updates track ID forward if VLM corrects a swap).
     - Final scene sanity check & reactive runtime rebuild on premise break or repeated grasp failures.
  4. Pure `field.py` stage machine (zero scripted joint arrays; fresh per-stage non-target + button + occluder
     `Bump`s; policy-owned grasp closure with hover pre-positioning and misaligned-grasp safety guard; measured
     lift/drop/re-localization after every put-down; closed-gripper vertical button press with rim-stall search).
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
import urllib.error
import urllib.request
from dataclasses import dataclass, field as dc_field
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from field import Bump, Stage, Workspace
from plus_episode import FRONT_EXTRINSIC, fetch_video
from tasks import evidence_check as ec
from tasks import plus_geo as pg
from tasks.plus_retry import FailureCounter, FallbackLadder
from tasks.premises import BROKEN, OK, UNKNOWN, Check, Premise, PremiseMonitor, Resolution
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="VideoRepick",
    build_plus="tasks.videorepick_plus:build_plus",
    skill="videorepick",
    injector="tools.videorepick.inject:make",
    opts={
        "max_model_calls": 6,
        "reserve_steps": 140,
        "use_vlm": True,
        "vlm_effort": "high",
        "vlm_timeout": 110,
        "vlm_max_seconds": 360.0,
    },
)

PICK_PROMPT = (
    "watch the video carefully, then pick up the same block that was previously picked up again, "
    "finally put it down and press the button to stop"
)

_NUM_WORDS = {
    "once": 1, "one": 1, "single": 1, "again": 1,
    "twice": 2, "two": 2,
    "thrice": 3, "three": 3,
    "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}


# ----------------------------------------------------------------------------------------------- instruction parsing
def parse_repeats(instruction: str) -> tuple[int, bool]:
    """Parse how many pick-and-put-down cycles are requested. Returns (repeats, confident)."""
    text = (instruction or "").lower().strip()
    if not text:
        return 1, False
    m = re.search(r"\b(\d+)\s+times?\b", text)
    if m:
        v = int(m.group(1))
        if 1 <= v <= 10:
            return v, True
    m = re.search(r"\b(one|two|three|four|five|six|seven|eight|nine|ten)\s+times?\b", text)
    if m:
        return _NUM_WORDS[m.group(1)], True
    if re.search(r"\bthrice\b", text):
        return 3, True
    if re.search(r"\btwice\b", text):
        return 2, True
    if re.search(r"\bonce\b", text):
        return 1, True
    if re.search(r"\bagain\b", text) and not re.search(r"\brepeatedly\b", text):
        return 1, True
    if ("pick up" in text or "repick" in text) and not re.search(r"\brepeatedly\b|\btimes\b", text):
        return 1, True
    return 1, False


# ----------------------------------------------------------------------------------------------- data structures
@dataclass
class DetObj:
    xy: np.ndarray
    top: float
    area: float
    length: float = 0.04
    width: float = 0.04
    bbox: tuple = (0, 0, 0, 0)
    edge: bool = False
    cam: str = "front"
    colour: dict = dc_field(default_factory=lambda: {"name": "unknown", "achromatic": False})


@dataclass
class Occluder:
    xy: np.ndarray
    half_xy: np.ndarray
    top: float
    area: float


@dataclass
class SceneGeom:
    plane: tuple
    button_xy: np.ndarray
    button_top: float
    button_radius: float
    occluders: list
    expected_area: float
    expected_top: float
    n_expected: int
    front_occluded: bool
    lighting_unusual: bool
    front_K: Optional[np.ndarray] = None
    wrist_K: Optional[np.ndarray] = None


@dataclass
class RiskyEvent:
    i_enter: int
    i_exit: int
    kind: str               # "close_pass" | "merge" | "dropout" | "low_margin"
    competitors: list
    min_dist: float
    target_xy_enter: np.ndarray
    target_xy_exit: np.ndarray


@dataclass
class TrackResult:
    tracks: list
    target_id: int
    init_frame_idx: int
    init_margin: float
    init_d1: float
    final_xy: np.ndarray
    exec0_objs: list
    risky_events: list
    min_tgt_sep: float
    total_target_disp: float
    count_ok_frac: float
    evidence_ok: bool
    reasons: list


# ----------------------------------------------------------------------------------------------- perception helpers
def _frame_from_dict(pkt: dict, cam: str = "front", step: int = 0) -> pg.Frame | None:
    if cam == "wrist":
        depth = pkt.get("wrist_depth")
        ext = pkt.get("wrist_extrinsic")
        rgb = pkt.get("wrist")
        K = pkt.get("wrist_intrinsics")
    else:
        depth = pkt.get("depth")
        ext = pkt.get("extrinsic")
        rgb = pkt.get("rgb")
        K = pkt.get("intrinsics")
    if depth is None or ext is None:
        return None
    return pg.Frame(
        rgb=rgb,
        depth=depth,
        extrinsic=np.asarray(ext, dtype=float),
        K=None if K is None else np.asarray(K, dtype=float),
        q=pkt.get("joints"),
        eef=pkt.get("eef"),
        finger=pkt.get("finger", 0.04) if pkt.get("finger") is not None else 0.04,
        cam=cam,
        step=step,
    )


def _find_button_in_scene(sc: pg.Scene, near_xy=None) -> Optional[pg.GeoObject]:
    cands = []
    for o in sc.objects:
        area_cm2 = o.area * 1e4
        if area_cm2 < 18.0 or not (0.015 <= o.top <= 0.080):
            continue
        score = area_cm2
        if o.colour.get("achromatic", False):
            score += 25.0
        if near_xy is not None:
            d = float(np.linalg.norm(np.asarray(o.xy) - np.asarray(near_xy)))
            if d < 0.06:
                score += 40.0
            else:
                score -= 200.0 * d
        cands.append((score, o))
    if not cands:
        return None
    cands.sort(key=lambda x: -x[0])
    return cands[0][1]


def _extract_occluders(scenes: list[pg.Scene]) -> list[Occluder]:
    raw = []
    for sc in scenes:
        for o in sc.dropped:
            if o.top >= 0.095 and o.area * 1e4 >= 3.0:
                xy = np.asarray(o.xy, dtype=float)
                hx = max(0.025, 0.5 * float(o.length))
                hy = max(0.025, 0.5 * float(o.width))
                raw.append(Occluder(xy=xy, half_xy=np.array([hx, hy]), top=float(o.top), area=float(o.area)))
    merged = []
    for oc in sorted(raw, key=lambda z: -z.top):
        matched = False
        for m in merged:
            if np.linalg.norm(oc.xy - m.xy) < 0.06:
                m.xy = 0.5 * (m.xy + oc.xy)
                m.half_xy = np.maximum(m.half_xy, oc.half_xy)
                m.top = max(m.top, oc.top)
                m.area = max(m.area, oc.area)
                matched = True
                break
        if not matched:
            merged.append(oc)
    return merged


def _check_unusual_lighting(rgb_list: list) -> bool:
    """Detect dim/bright/tinted/moving-spotlight appearance shifts on table frames."""
    valid = [np.asarray(im, dtype=float) for im in rgb_list if im is not None]
    if not valid:
        return False
    im0 = valid[0]
    mean_lum = float(im0.mean())
    if mean_lum < 60.0 or mean_lum > 205.0:
        return True
    if len(valid) >= 3:
        strip_diffs = []
        for a, b in zip(valid[:-1], valid[1:]):
            diff = np.abs(a[190:245, 20:236] - b[190:245, 20:236]).mean()
            strip_diffs.append(float(diff))
        if max(strip_diffs) > 8.0:
            return True
    bot = im0[190:245, 20:236]
    if float((bot[..., 2] - bot[..., 1]).mean()) > 15.0:
        return True
    return False


def fast_detect_view(
    depth,
    extrinsic,
    K,
    q,
    eef,
    finger,
    plane,
    button_xy=None,
    button_radius=0.045,
    occluders=(),
    expected_area=0.0010,
    cam="front",
    x_range=(-0.44, 0.40),
    y_range=(-0.45, 0.45),
    h_min=0.008,
    cell=0.004,
    cap_cache=None,
) -> list[DetObj]:
    """Fast above-table height-map object detector (15x faster than full plus_geo.detect, bit-exact robot mask)."""
    if depth is None or extrinsic is None:
        return []
    world = pg.backproject(depth, extrinsic, K)
    H, W = world.shape[:2]
    fin = np.all(np.isfinite(world), axis=-1)
    x0, x1 = x_range
    y0, y1 = y_range
    inside = fin & (world[..., 0] > x0) & (world[..., 0] < x1) & (world[..., 1] > y0) & (world[..., 1] < y1)
    a, b, c_pl = plane
    h = world[..., 2] - (a * world[..., 0] + b * world[..., 1] + c_pl)

    # Robot mask ONLY on pixels above table (h > 4mm) -> ~15x speedup, bit-exact for objects!
    above = inside & (h > 0.004)
    rmask = np.zeros((H, W), dtype=bool)
    if q is not None and len(np.asarray(q).ravel()) >= 7 and above.any():
        qv = np.asarray(q, dtype=float).ravel()[:7]
        fv = float(finger) if finger is not None else 0.04
        caps = None
        if cap_cache is not None and cap_cache.get("q") is not None:
            if np.max(np.abs(qv - cap_cache["q"])) < 0.008 and abs(fv - cap_cache["f"]) < 0.002:
                caps = cap_cache["caps"]
        if caps is None:
            caps, _ = pg.robot_capsules(qv, eef, fv, 0.015)
            if cap_cache is not None:
                cap_cache["q"] = qv.copy()
                cap_cache["f"] = fv
                cap_cache["caps"] = caps
        pts_above = world[above]
        rm_above = pg._capsule_mask(pts_above, caps)
        rmask[above] = rm_above

    valid = inside & ~rmask
    nx, ny = int(round((x1 - x0) / cell)), int(round((y1 - y0) / cell))
    vi = np.nonzero(valid & (h > 0.002))
    if len(vi[0]) < 8:
        return []

    wx = world[vi[0], vi[1], 0]
    wy = world[vi[0], vi[1], 1]
    wh = h[vi[0], vi[1]]
    ix = np.clip(((wx - x0) / cell).astype(int), 0, nx - 1)
    iy = np.clip(((wy - y0) / cell).astype(int), 0, ny - 1)

    hmap = np.full((nx, ny), -1.0)
    np.maximum.at(hmap, (ix, iy), wh)
    occ = hmap > h_min
    occ = ndimage.binary_closing(occ, structure=np.ones((3, 3)))
    # Mask out known tall occluder footprints BEFORE labeling so nearby objects don't merge with pillar!
    for oc in occluders:
        ox0 = max(0, int((oc.xy[0] - oc.half_xy[0] - 0.012 - x0) / cell))
        ox1 = min(nx, int((oc.xy[0] + oc.half_xy[0] + 0.012 - x0) / cell) + 1)
        oy0 = max(0, int((oc.xy[1] - oc.half_xy[1] - 0.012 - y0) / cell))
        oy1 = min(ny, int((oc.xy[1] + oc.half_xy[1] + 0.012 - y0) / cell) + 1)
        occ[ox0:ox1, oy0:oy1] = False

    if button_xy is not None:
        br_m = button_radius + 0.006
        bx0 = max(0, int((button_xy[0] - br_m - x0) / cell))
        bx1 = min(nx, int((button_xy[0] + br_m - x0) / cell) + 1)
        by0 = max(0, int((button_xy[1] - br_m - y0) / cell))
        by1 = min(ny, int((button_xy[1] + br_m - y0) / cell) + 1)
        occ[bx0:bx1, by0:by1] = False
    lab, n_comp = ndimage.label(occ, structure=np.ones((3, 3)))
    if n_comp == 0:
        return []

    pix_on_border = np.zeros((nx, ny), dtype=bool)
    bmask = (vi[0] <= 2) | (vi[0] >= H - 3) | (vi[1] <= 2) | (vi[1] >= W - 3)
    if bmask.any():
        pix_on_border[ix[bmask], iy[bmask]] = True

    min_cells = max(4, int(0.00010 / (cell * cell)))
    out = []
    for cid in range(1, n_comp + 1):
        m = lab == cid
        nc = int(m.sum())
        if nc < min_cells:
            continue
        area = nc * cell * cell
        vals = hmap[m]
        vals = vals[vals > 0]
        if len(vals) == 0:
            continue
        top = float(np.percentile(vals, 95))
        if top < 0.014 or top > 0.115:
            continue
        xs, ys = np.nonzero(m)
        cx = x0 + (float(xs.mean()) + 0.5) * cell
        cy = y0 + (float(ys.mean()) + 0.5) * cell
        xy = np.array([cx, cy], dtype=float)
        if button_xy is not None:
            if np.linalg.norm(xy - button_xy) < button_radius + 0.012:
                continue
        elif area * 1e4 > 22.0:
            continue
        is_edge = bool(pix_on_border[m].any())
        if is_edge and area * 1e4 < 3.5:
            continue

        if expected_area > 0.0002 and area >= 1.60 * expected_area and area <= 8.5 * expected_area:
            k_split = max(2, int(round(area / expected_area)))
            sub = _split_component(m, x0, y0, cell, k_split, hmap)
            for s_xy, s_area, s_top in sub:
                if button_xy is not None and np.linalg.norm(s_xy - button_xy) < button_radius + 0.010:
                    continue
                out.append(DetObj(xy=s_xy, top=s_top, area=s_area, edge=is_edge, cam=cam))
        else:
            L = float((xs.max() - xs.min() + 1) * cell)
            W_d = float((ys.max() - ys.min() + 1) * cell)
            out.append(DetObj(xy=xy, top=top, area=area, length=max(L, W_d), width=min(L, W_d), edge=is_edge, cam=cam))
    return out


def _split_component(mask, x0, y0, cell, k, hmap):
    """Split a merged height-map blob into k sub-objects via erosion cores or deterministic k-means."""
    er = ndimage.binary_erosion(mask, iterations=1)
    elab, en = ndimage.label(er)
    if en >= k:
        pts_all = np.column_stack(np.nonzero(mask)).astype(float)
        centers = []
        for i in range(1, en + 1):
            em = elab == i
            if em.sum() >= 2:
                ex, ey = np.nonzero(em)
                centers.append((em.sum(), np.array([ex.mean(), ey.mean()])))
        centers.sort(key=lambda z: -z[0])
        if len(centers) >= k:
            cent = np.array([c[1] for c in centers[:k]])
            return _kmeans_split(pts_all, cent, x0, y0, cell, hmap)
    pts = np.column_stack(np.nonzero(mask)).astype(float)
    mu = pts.mean(0)
    cov = np.cov((pts - mu).T) if len(pts) > 2 else np.eye(2)
    vals, vecs = np.linalg.eigh(cov)
    axis = vecs[:, -1]
    proj = (pts - mu) @ axis
    qs = np.linspace(0.2, 0.8, k)
    cent = np.array([pts[np.argmin(np.abs(proj - np.quantile(proj, q)))] for q in qs])
    return _kmeans_split(pts, cent, x0, y0, cell, hmap)


def _kmeans_split(pts, cent, x0, y0, cell, hmap):
    cent = np.asarray(cent, dtype=float).copy()
    for _ in range(8):
        d = np.linalg.norm(pts[:, None, :] - cent[None, :, :], axis=-1)
        assign = np.argmin(d, axis=1)
        for j in range(len(cent)):
            sel = pts[assign == j]
            if len(sel) > 0:
                cent[j] = sel.mean(0)
    out = []
    d = np.linalg.norm(pts[:, None, :] - cent[None, :, :], axis=-1)
    assign = np.argmin(d, axis=1)
    for j in range(len(cent)):
        sel = pts[assign == j]
        if len(sel) < 3:
            continue
        cx = x0 + (float(sel[:, 0].mean()) + 0.5) * cell
        cy = y0 + (float(sel[:, 1].mean()) + 0.5) * cell
        hs = hmap[sel[:, 0].astype(int), sel[:, 1].astype(int)]
        hs = hs[hs > 0]
        top = float(np.percentile(hs, 95)) if len(hs) else 0.04
        out.append((np.array([cx, cy], dtype=float), len(sel) * cell * cell, top))
    return out


def merge_front_wrist_dets(f_objs: list[DetObj], w_objs: list[DetObj], merge_r: float = 0.024) -> list[DetObj]:
    """Fuse wrist (preferred overhead, sees behind occluders) + front (wide edges)."""
    merged = list(w_objs)
    for o in f_objs:
        dists = [float(np.linalg.norm(o.xy - m.xy)) for m in merged]
        if dists and min(dists) < merge_r:
            continue
        merged.append(o)
    return merged


def fit_scene_geometry(video_frames: list[dict], reset_frame: dict, log=print) -> SceneGeom:
    """Multi-frame front+wrist scene fit at demo start + exec reset: plane, button, occluders, expected size."""
    sample_pkts = []
    if video_frames:
        sample_pkts.append((0, video_frames[0]))
        if len(video_frames) > 2:
            sample_pkts.append((len(video_frames) - 1, video_frames[-1]))
    sample_pkts.append((len(video_frames), reset_frame))

    f_scenes, w_scenes = [], []
    for step, pkt in sample_pkts:
        ff = _frame_from_dict(pkt, "front", step)
        fw = _frame_from_dict(pkt, "wrist", step)
        if ff is not None:
            f_scenes.append(pg.detect(ff))
        if fw is not None:
            w_scenes.append(pg.detect(fw))

    all_sc = f_scenes + w_scenes
    best_pl = max(all_sc, key=lambda s: s.plane_inliers) if all_sc else None
    plane = best_pl.plane if best_pl and best_pl.plane_inliers > 0.3 else (0.0, 0.0, 0.0)

    occluders = _extract_occluders(all_sc)

    btn_candidates = []
    for sc in (w_scenes[:1] + w_scenes[-1:] + f_scenes[:1] + f_scenes[-1:]):
        b = _find_button_in_scene(sc)
        if b is not None:
            btn_candidates.append(b)
    if btn_candidates:
        ref = btn_candidates[0]
        agree = [b for b in btn_candidates if np.linalg.norm(np.asarray(b.xy) - np.asarray(ref.xy)) < 0.045]
        button_xy = np.median([b.xy for b in agree], axis=0).astype(float)
        button_top = float(np.median([b.top for b in agree]))
        button_radius = float(np.clip(0.5 * max(ref.length, ref.width), 0.032, 0.055))
    else:
        button_xy = np.array([-0.20, 0.0], dtype=float)
        button_top = 0.033
        button_radius = 0.042

    def movables(sc: pg.Scene):
        out = []
        for o in sc.objects:
            if o.area * 1e4 > 20.0:
                continue
            if np.linalg.norm(np.asarray(o.xy) - button_xy) < button_radius + 0.015:
                continue
            if o.top < 0.014 or o.top > 0.115:
                continue
            out.append(o)
        return out

    f0_m = movables(f_scenes[0]) if f_scenes else []
    w0_m = movables(w_scenes[0]) if w_scenes else []
    fe_m = movables(f_scenes[-1]) if f_scenes else []
    we_m = movables(w_scenes[-1]) if w_scenes else []

    def merge_geo(fo, wo):
        m = [DetObj(xy=np.asarray(o.xy, float), top=o.top, area=o.area, cam="wrist") for o in wo]
        for o in fo:
            xy = np.asarray(o.xy, float)
            if not any(np.linalg.norm(xy - x.xy) < 0.025 for x in m):
                m.append(DetObj(xy=xy, top=o.top, area=o.area, cam="front"))
        return m

    m0 = merge_geo(f0_m, w0_m)
    me = merge_geo(fe_m, we_m)
    all_m = m0 + me
    expected_area = float(np.median([o.area for o in all_m])) if all_m else 0.0010
    expected_top = float(np.median([o.top for o in all_m])) if all_m else 0.040
    n_expected = max(len(m0), len(me), 1)
    front_occluded = bool(occluders) or (len(w0_m) > len(f0_m)) or (len(we_m) > len(fe_m))

    rgbs = []
    if video_frames:
        idxs = np.unique(np.linspace(0, len(video_frames) - 1, min(6, len(video_frames))).astype(int))
        rgbs = [video_frames[i].get("rgb") for i in idxs]
    rgbs.append(reset_frame.get("rgb"))
    lighting_unusual = _check_unusual_lighting(rgbs)

    geom = SceneGeom(
        plane=plane,
        button_xy=button_xy,
        button_top=button_top,
        button_radius=button_radius,
        occluders=occluders,
        expected_area=expected_area,
        expected_top=expected_top,
        n_expected=n_expected,
        front_occluded=front_occluded,
        lighting_unusual=lighting_unusual,
        front_K=reset_frame.get("intrinsics"),
        wrist_K=reset_frame.get("wrist_intrinsics"),
    )
    log(
        f"VR geom: plane={np.round(plane,4).tolist()} btn={np.round(button_xy,3).tolist()}(h={button_top*1000:.0f}mm) "
        f"n_exp={n_expected} area={expected_area*1e4:.1f}cm2 top={expected_top*1000:.0f}mm "
        f"occluders={len(occluders)} front_occ={front_occluded} light_unusual={lighting_unusual}"
    )
    return geom


# ----------------------------------------------------------------------------------------------- demo events & tracker
def find_demo_events(video_frames: list[dict], log=print) -> dict:
    """Locate demo grasp, release, and post-drop clear frame from proprioception."""
    n = len(video_frames)
    if n == 0:
        return {"i_grasp": 0, "i_release": 0, "i_clear": 0, "grasp_xy": np.zeros(2), "release_xy": np.zeros(2)}
    fingers = np.array([
        float(f["finger"]) if f.get("finger") is not None else 0.04 for f in video_frames
    ], dtype=float)
    eefs = np.array([
        np.asarray(f["eef"], dtype=float)[:3] if f.get("eef") is not None else np.array([0.0, 0.0, 0.5])
        for f in video_frames
    ], dtype=float)

    closed = np.where(fingers < 0.033)[0]
    if len(closed) >= 2:
        i_grasp = int(closed[0])
        lo, hi = max(0, i_grasp - 6), min(n, i_grasp + 6)
        i_low = lo + int(np.argmin(eefs[lo:hi, 2]))
        i_release = int(closed[-1])
        lo2, hi2 = max(0, i_release - 6), min(n, i_release + 6)
        i_rel_low = lo2 + int(np.argmin(eefs[lo2:hi2, 2]))
        grasp_xy = eefs[i_low, :2].copy()
        release_xy = eefs[i_rel_low, :2].copy()
    else:
        half = max(1, n // 2)
        i_grasp = int(np.argmin(eefs[:half, 2]))
        i_release = min(n - 1, i_grasp + 15)
        grasp_xy = eefs[i_grasp, :2].copy()
        release_xy = eefs[i_release, :2].copy()

    after = np.where((np.arange(n) > i_release) & (eefs[:, 2] > 0.145) & (fingers > 0.036))[0]
    if len(after):
        i_clear = int(after[0])
    else:
        i_clear = min(n - 1, i_release + 8)

    log(
        f"VR demo events: grasp@{i_grasp} xy={np.round(grasp_xy,3).tolist()} "
        f"release@{i_release} xy={np.round(release_xy,3).tolist()} clear@{i_clear} (n_vid={n})"
    )
    if i_release > i_grasp + 2:
        i_lifted = i_grasp + int(np.argmax(eefs[i_grasp:i_release + 1, 2]))
    else:
        i_lifted = i_grasp
    return {
        "i_grasp": i_grasp,
        "i_release": i_release,
        "i_lifted": i_lifted,
        "i_clear": i_clear,
        "grasp_xy": grasp_xy,
        "release_xy": release_xy,
    }


def _detect_pkt_merged(pkt: dict, geom: SceneGeom, f_cache: dict, w_cache: dict) -> list[DetObj]:
    f_objs = fast_detect_view(
        pkt.get("depth"), pkt.get("extrinsic"), (geom.front_K if pkt.get("intrinsics") is None else pkt.get("intrinsics")),
        pkt.get("joints"), pkt.get("eef"), pkt.get("finger"),
        geom.plane, geom.button_xy, geom.button_radius, geom.occluders,
        geom.expected_area, cam="front", cap_cache=f_cache,
    )
    w_objs = fast_detect_view(
        pkt.get("wrist_depth"), pkt.get("wrist_extrinsic"), (geom.wrist_K if pkt.get("wrist_intrinsics") is None else pkt.get("wrist_intrinsics")),
        pkt.get("joints"), pkt.get("eef"), pkt.get("finger"),
        geom.plane, geom.button_xy, geom.button_radius, geom.occluders,
        geom.expected_area, cam="wrist", cap_cache=w_cache,
    )
    return merge_front_wrist_dets(f_objs, w_objs)


def track_video_objects(
    video_frames: list[dict],
    reset_frame: dict,
    geom: SceneGeom,
    events: dict,
    log=print,
) -> TrackResult:
    """Multi-view global Hungarian + constant-velocity tracker from post-drop through exec0."""
    t0 = time.time()
    all_frames = list(video_frames) + [reset_frame]
    n_all = len(all_frames)
    f_cache, w_cache = {}, {}

    exec0_objs = _detect_pkt_merged(reset_frame, geom, {}, {})

    i_clear = min(events["i_clear"], n_all - 1)
    best_i, best_objs, best_score = i_clear, [], -999
    scan_end = min(n_all, i_clear + 18)
    for idx in range(i_clear, scan_end):
        objs = _detect_pkt_merged(all_frames[idx], geom, f_cache, w_cache)
        if not objs:
            continue
        d_rel = min(float(np.linalg.norm(o.xy - events["release_xy"])) for o in objs)
        cnt_pen = abs(len(objs) - geom.n_expected)
        sc = -10.0 * cnt_pen - (0.0 if d_rel < 0.045 else 40.0) - 80.0 * min(d_rel, 0.15) - 0.02 * (idx - i_clear)
        if sc > best_score:
            best_score, best_i, best_objs = sc, idx, objs
        if cnt_pen == 0 and d_rel < 0.040:
            break

    if not best_objs:
        best_objs = exec0_objs
        best_i = n_all - 1

    tracks = []
    for k_i, o in enumerate(best_objs):
        tracks.append({
            "id": k_i,
            "xy": o.xy.copy(),
            "vel": np.zeros(2, dtype=float),
            "miss": 0,
            "max_miss": 0,
            "total_miss": 0,
            "hist": [(best_i, o.xy.copy())],
        })

    dists_rel = [float(np.linalg.norm(tr["xy"] - events["release_xy"])) for tr in tracks]
    order = np.argsort(dists_rel)
    target_id = int(order[0])
    init_d1 = dists_rel[order[0]]
    init_d2 = dists_rel[order[1]] if len(order) > 1 else 0.5
    init_margin = init_d2 - init_d1

    def _src_t(idx):
        if idx < len(video_frames):
            return int(video_frames[idx].get("src_index", idx))
        last_src = int(video_frames[-1].get("src_index", len(video_frames) - 1)) if video_frames else 0
        return last_src + 2

    prev_src = _src_t(best_i)
    count_ok = 0
    total_steps = 0
    min_tgt_sep = 999.0
    risky_events: list[RiskyEvent] = []
    cur_risk = None

    for idx in range(best_i + 1, n_all):
        src_t = _src_t(idx)
        dt = max(1, min(10, src_t - prev_src))
        objs = exec0_objs if idx == n_all - 1 else _detect_pkt_merged(all_frames[idx], geom, f_cache, w_cache)
        total_steps += 1
        if abs(len(objs) - geom.n_expected) <= 1:
            count_ok += 1

        preds = np.array([
            np.clip(tr["xy"] + tr["vel"] * dt * (0.5 if tr["miss"] > 0 else 1.0), [-0.42, -0.43], [0.38, 0.43])
            for tr in tracks
        ])

        tgt_low_margin = False
        if objs:
            obs_xy = np.array([o.xy for o in objs], dtype=float)
            cost = np.linalg.norm(preds[:, None, :] - obs_xy[None, :, :], axis=-1)
            ri, ci = linear_sum_assignment(cost)
            matched_r = set()
            for r, c in zip(ri, ci):
                gate = min(0.11, 0.038 + 0.008 * dt + 0.006 * tracks[r]["miss"])
                if cost[r, c] <= gate:
                    new_xy = obs_xy[c]
                    inst_v = (new_xy - tracks[r]["xy"]) / dt
                    spd = float(np.linalg.norm(inst_v))
                    if spd > 0.030:
                        inst_v = inst_v * (0.030 / spd)
                    tracks[r]["vel"] = 0.60 * inst_v + 0.40 * tracks[r]["vel"]
                    tracks[r]["xy"] = new_xy.copy()
                    tracks[r]["miss"] = 0
                    tracks[r]["hist"].append((idx, new_xy.copy()))
                    matched_r.add(r)
                    if r == target_id and len(objs) > 1:
                        row_sorted = np.sort(cost[r])
                        if float(row_sorted[1] - row_sorted[0]) < 0.015:
                            tgt_low_margin = True
            for r in range(len(tracks)):
                if r not in matched_r:
                    tracks[r]["miss"] += 1
                    tracks[r]["total_miss"] += 1
                    tracks[r]["max_miss"] = max(tracks[r]["max_miss"], tracks[r]["miss"])
                    tracks[r]["xy"] = preds[r].copy()
                    tracks[r]["vel"] *= 0.80
        else:
            for r in range(len(tracks)):
                tracks[r]["miss"] += 1
                tracks[r]["total_miss"] += 1
                tracks[r]["max_miss"] = max(tracks[r]["max_miss"], tracks[r]["miss"])
                tracks[r]["xy"] = preds[r].copy()

        pts = np.array([tr["xy"] for tr in tracks])
        if len(pts) >= 2:
            d_tgt = np.linalg.norm(pts - pts[target_id], axis=-1)
            d_tgt[target_id] = 999.0
            near_id = int(np.argmin(d_tgt))
            near_d = float(d_tgt[near_id])
            min_tgt_sep = min(min_tgt_sep, near_d)
        else:
            near_id, near_d = -1, 999.0

        is_risky = (near_d < 0.048) or (tracks[target_id]["miss"] >= 2) or tgt_low_margin
        if is_risky:
            kind = "dropout" if tracks[target_id]["miss"] >= 2 else ("low_margin" if tgt_low_margin else "close_pass")
            if cur_risk is None:
                cur_risk = {
                    "i_enter": max(best_i, idx - 2),
                    "i_exit": idx,
                    "kind": kind,
                    "competitors": {near_id} if near_id >= 0 and near_d < 0.08 else set(),
                    "min_dist": near_d,
                    "xy_enter": tracks[target_id]["xy"].copy(),
                    "xy_exit": tracks[target_id]["xy"].copy(),
                    "quiet": 0,
                }
            else:
                cur_risk["i_exit"] = idx
                cur_risk["min_dist"] = min(cur_risk["min_dist"], near_d)
                cur_risk["xy_exit"] = tracks[target_id]["xy"].copy()
                cur_risk["quiet"] = 0
                if near_id >= 0 and near_d < 0.08:
                    cur_risk["competitors"].add(near_id)
                if kind == "dropout":
                    cur_risk["kind"] = "dropout"
        elif cur_risk is not None:
            cur_risk["quiet"] += 1
            if cur_risk["quiet"] >= 4:
                risky_events.append(RiskyEvent(
                    i_enter=cur_risk["i_enter"],
                    i_exit=min(n_all - 1, cur_risk["i_exit"] + 2),
                    kind=cur_risk["kind"],
                    competitors=sorted(cur_risk["competitors"]),
                    min_dist=cur_risk["min_dist"],
                    target_xy_enter=cur_risk["xy_enter"],
                    target_xy_exit=cur_risk["xy_exit"],
                ))
                cur_risk = None
        prev_src = src_t

    if cur_risk is not None:
        risky_events.append(RiskyEvent(
            i_enter=cur_risk["i_enter"],
            i_exit=min(n_all - 1, cur_risk["i_exit"] + 1),
            kind=cur_risk["kind"],
            competitors=sorted(cur_risk["competitors"]),
            min_dist=cur_risk["min_dist"],
            target_xy_enter=cur_risk["xy_enter"],
            target_xy_exit=cur_risk["xy_exit"],
        ))

    final_xy = tracks[target_id]["xy"].copy()
    if exec0_objs:
        ex_dists = [float(np.linalg.norm(o.xy - final_xy)) for o in exec0_objs]
        if min(ex_dists) < 0.045:
            final_xy = exec0_objs[int(np.argmin(ex_dists))].xy.copy()

    hist = tracks[target_id]["hist"]
    total_disp = float(sum(np.linalg.norm(hist[k][1] - hist[k - 1][1]) for k in range(1, len(hist))))
    count_ok_frac = count_ok / max(1, total_steps)

    reasons = []
    if init_d1 > 0.035:
        reasons.append(f"init_d1={init_d1*1000:.1f}mm")
    if init_margin < 0.025:
        reasons.append(f"init_margin={init_margin*1000:.1f}mm")
    if tracks[target_id]["max_miss"] >= 2:
        reasons.append(f"tgt_max_miss={tracks[target_id]['max_miss']}")
    if min_tgt_sep < 0.045:
        reasons.append(f"min_tgt_sep={min_tgt_sep*1000:.1f}mm")
    if risky_events:
        reasons.append(f"risky_events={len(risky_events)}")
    if count_ok_frac < 0.85:
        reasons.append(f"count_ok={count_ok_frac:.2f}")
    if exec0_objs and min(float(np.linalg.norm(o.xy - final_xy)) for o in exec0_objs) > 0.030:
        reasons.append("final_not_snapped")

    evidence_ok = len(reasons) == 0
    wall_s = time.time() - t0
    log(
        f"VR track ({wall_s:.1f}s): init@{best_i} d1={init_d1*1000:.1f}mm margin={init_margin*1000:.1f}mm "
        f"final={np.round(final_xy,3).tolist()} disp={total_disp:.2f}m "
        f"min_sep={min_tgt_sep*1000:.1f}mm tgt_max_miss={tracks[target_id]['max_miss']} "
        f"risky={len(risky_events)} count_ok={count_ok_frac:.2f} ok={evidence_ok} reasons={reasons}"
    )
    return TrackResult(
        tracks=tracks,
        target_id=target_id,
        init_frame_idx=best_i,
        init_margin=init_margin,
        init_d1=init_d1,
        final_xy=final_xy,
        exec0_objs=exec0_objs,
        risky_events=risky_events,
        min_tgt_sep=min_tgt_sep,
        total_target_disp=total_disp,
        count_ok_frac=count_ok_frac,
        evidence_ok=evidence_ok,
        reasons=reasons,
    )


# ----------------------------------------------------------------------------------------------- High-Effort VLM
def _to_png_bytes(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _project_xy(xy, extrinsic, K, z=0.025):
    pt = np.array([[xy[0], xy[1], z]], dtype=float)
    uv = pg.project(pt, extrinsic, K)[0]
    return float(uv[0]), float(uv[1])


def _annotate_candidates_on_pkt(
    pkt: dict,
    objs: list[DetObj],
    geom: SceneGeom,
    cam: str = "front",
    scale: int = 2,
    circle_xy=None,
    mark_button: bool = False,
) -> Image.Image:
    rgb = pkt.get("wrist") if cam == "wrist" else pkt.get("rgb")
    ext = pkt.get("wrist_extrinsic") if cam == "wrist" else pkt.get("extrinsic")
    K = ((geom.wrist_K if pkt.get("wrist_intrinsics") is None else pkt.get("wrist_intrinsics"))) if cam == "wrist" else ((geom.front_K if pkt.get("intrinsics") is None else pkt.get("intrinsics")))
    if rgb is None:
        rgb = pkt.get("rgb")
        ext = pkt.get("extrinsic")
        K = (geom.front_K if pkt.get("intrinsics") is None else pkt.get("intrinsics"))
    H, W = rgb.shape[:2]
    im = Image.fromarray(rgb).resize((W * scale, H * scale), Image.BILINEAR)
    draw = ImageDraw.Draw(im)
    if circle_xy is not None and ext is not None:
        u, v = _project_xy(circle_xy, ext, K, z=geom.plane[2] + 0.025)
        if 0 <= u < W and 0 <= v < H:
            r = 14 * scale
            draw.ellipse([u * scale - r, v * scale - r, u * scale + r, v * scale + r], outline=(0, 255, 0), width=3)
    if mark_button and ext is not None:
        u, v = _project_xy(geom.button_xy, ext, K, z=geom.plane[2] + geom.button_top)
        if 0 <= u < W and 0 <= v < H:
            r = 14 * scale
            draw.rectangle([u * scale - r, v * scale - r, u * scale + r, v * scale + r], outline=(0, 200, 255), width=2)
            draw.text((u * scale - 10, v * scale - r - 12), "BTN", fill=(0, 200, 255))
    for k, o in enumerate(objs, start=1):
        if ext is None:
            continue
        u, v = _project_xy(o.xy, ext, K, z=geom.plane[2] + 0.025)
        if not (-5 <= u < W + 5 and -5 <= v < H + 5):
            continue
        r = 10 * scale
        Ws, Hs = W * scale, H * scale
        x0 = max(0, min(Ws - 4, int(u * scale - r)))
        y0 = max(0, min(Hs - 4, int(v * scale - r)))
        x1 = max(x0 + 2, min(Ws - 1, int(u * scale + r)))
        y1 = max(y0 + 2, min(Hs - 1, int(v * scale + r)))
        draw.rectangle([x0, y0, x1, y1], outline=(255, 255, 0), width=2)
        ty0 = max(0, y0 - 13) if y0 >= 14 else min(Hs - 14, y1 + 1)
        ty1 = min(Hs - 1, ty0 + 13)
        tx1 = min(Ws - 1, x0 + 22)
        if tx1 > x0 and ty1 > ty0:
            draw.rectangle([x0, ty0, tx1, ty1], fill=(0, 0, 0))
            draw.text((x0 + 3, ty0 + 1), str(k), fill=(255, 255, 0))
    return im


def _make_strip(labeled_imgs: list[tuple[str, Image.Image]], cols: int = 4) -> Image.Image:
    if not labeled_imgs:
        return Image.new("RGB", (256, 256), (0, 0, 0))
    w, h = labeled_imgs[0][1].size
    rows = (len(labeled_imgs) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * w, rows * h), (15, 15, 15))
    draw = ImageDraw.Draw(canvas)
    for i, (lbl, im) in enumerate(labeled_imgs):
        r, c = divmod(i, cols)
        if im.size != (w, h):
            im = im.resize((w, h), Image.BILINEAR)
        canvas.paste(im, (c * w, r * h))
        draw.rectangle([c * w, r * h, c * w + w, r * h + 16], fill=(0, 0, 0))
        draw.text((c * w + 4, r * h + 2), lbl, fill=(255, 255, 0))
    return canvas


def _crop_around_world_box(pkt, world_pts, geom, cam="front", pad_px=42, out_size=256):
    rgb = pkt.get("wrist") if cam == "wrist" else pkt.get("rgb")
    ext = pkt.get("wrist_extrinsic") if cam == "wrist" else pkt.get("extrinsic")
    K = ((geom.wrist_K if pkt.get("wrist_intrinsics") is None else pkt.get("wrist_intrinsics"))) if cam == "wrist" else ((geom.front_K if pkt.get("intrinsics") is None else pkt.get("intrinsics")))
    if rgb is None or ext is None:
        return Image.fromarray(pkt["rgb"]).resize((out_size, out_size)), (0, 0, 256, 256)
    H, W = rgb.shape[:2]
    uvs = [_project_xy(p, ext, K, z=geom.plane[2] + 0.025) for p in world_pts]
    us = [u for u, v in uvs]
    vs = [v for u, v in uvs]
    u0 = max(0, int(min(us) - pad_px))
    u1 = min(W, int(max(us) + pad_px))
    v0 = max(0, int(min(vs) - pad_px))
    v1 = min(H, int(max(vs) + pad_px))
    side = max(80, u1 - u0, v1 - v0)
    cu, cv = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
    u0 = max(0, min(W - side, int(cu - 0.5 * side)))
    v0 = max(0, min(H - side, int(cv - 0.5 * side)))
    u1, v1 = min(W, u0 + side), min(H, v0 + side)
    crop = Image.fromarray(rgb[v0:v1, u0:u1]).resize((out_size, out_size), Image.BILINEAR)
    return crop, (u0, v0, u1, v1)


class VRVLMVerifier:
    """High-effort VLM verifier using inline images via the Compass LLM broker (never raises)."""

    def __init__(
        self,
        max_calls: int = 6,
        effort: str = "high",
        timeout: int = 110,
        max_seconds: float = 360.0,
        enabled: bool = True,
        calls_list: list | None = None,
        log=print,
        cache_dir: Path | None = None,
    ):
        self.broker = os.environ.get("COMPASS_LLM_BROKER", "http://127.0.0.1:8770")
        self.model = os.environ.get("COMPILE_MODEL", "gpt-6.1-sol")
        self.effort = effort
        self.timeout = int(timeout)
        self.max_calls = int(max_calls)
        self.max_seconds = float(max_seconds)
        variant = os.environ.get("COMPASS_VARIANT", "").lower()
        self.enabled = bool(enabled) and os.environ.get("COMPASS_VR_VLM", "1") != "0" and variant not in ("novlm", "c1")
        self.calls = calls_list if calls_list is not None else []
        self.log = log
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.spent = 0.0
        self.n_calls = 0

    def can_call(self) -> bool:
        return self.enabled and (len(self.calls) < self.max_calls) and (self.spent < self.max_seconds)

    def _call_json(self, tag: str, prompt: str, images: list[tuple[str, bytes]], schema: dict) -> dict | None:
        if not self.can_call():
            self.log(f"VR VLM [{tag}]: skipped (enabled={self.enabled}, calls={len(self.calls)}/{self.max_calls}, spent={self.spent:.1f}s)")
            return None
        t0 = time.time()
        h = hashlib.sha256(prompt.encode())
        for n, b in images:
            h.update(n.encode())
            h.update(b)
        req_id = f"vr_{tag}_{h.hexdigest()[:10]}"
        body = {
            "id": req_id,
            "prompt": prompt,
            "model": self.model,
            "effort": self.effort,
            "timeout": self.timeout,
            "schema": schema,
            "images_inline": [{"name": n, "b64": base64.b64encode(b).decode()} for n, b in images],
        }
        out_obj, usage, err = None, {}, None
        try:
            req = urllib.request.Request(
                self.broker.rstrip("/") + "/call",
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=self.timeout + 35) as r:
                res = json.load(r)
            for line in (res.get("events") or "").splitlines():
                try:
                    ev = json.loads(line)
                    if ev.get("type") == "turn.completed":
                        usage = ev.get("usage", {}) or {}
                except Exception:
                    pass
            outp = res.get("output")
            if outp is not None:
                out_obj = json.loads(outp) if isinstance(outp, str) else outp
            else:
                err = f"no output rc={res.get('returncode')}"
        except Exception as exc:
            err = repr(exc)[:200]
        dt = round(time.time() - t0, 1)
        self.spent += dt
        self.n_calls += 1
        rec = {"kind": f"vr:{tag}", "wall_s": dt, "answer": out_obj if out_obj is not None else {"error": err}, "usage": usage}
        self.calls.append(rec)
        self.log(f"VR VLM [{tag}] ({dt}s, effort={self.effort}): {json.dumps(rec['answer'])[:320]}")
        return out_obj if isinstance(out_obj, dict) else None

    def verify_initial_binding(
        self,
        video_frames: list[dict],
        events: dict,
        init_idx: int,
        init_objs: list[DetObj],
        geom: SceneGeom,
        instruction: str,
    ) -> dict | None:
        """Unbiased high-effort VLM verification of which object was picked & dropped, plus repeat count."""
        if not self.can_call() or not video_frames or not init_objs:
            return None
        cam = "wrist" if geom.front_occluded and video_frames[init_idx].get("wrist") is not None else "front"
        n = len(video_frames)
        init_idx = max(0, min(n - 1, int(init_idx)))
        ig = max(0, min(n - 1, int(events["i_grasp"])))
        ir = max(0, min(n - 1, int(events["i_release"])))
        pick_frames = sorted(set([
            0,
            max(0, ig - 5),
            ig,
            min(n - 1, ig + 6),
            max(0, ir - 3),
            ir,
            min(n - 1, ir + 4),
            init_idx,
        ]))
        strip_items = []
        for idx in pick_frames:
            rgb = video_frames[idx].get("wrist") if cam == "wrist" else video_frames[idx].get("rgb")
            if rgb is None:
                rgb = video_frames[idx]["rgb"]
            strip_items.append((f"f={idx} ({cam})", Image.fromarray(rgb)))
        strip = _make_strip(strip_items, cols=4)
        cand_img = _annotate_candidates_on_pkt(video_frames[init_idx], init_objs, geom, cam=cam, scale=2, mark_button=True)

        schema = {
            "type": "object",
            "properties": {
                "target_id": {"type": "integer"},
                "repeats": {"type": "integer"},
                "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                "reason": {"type": "string"},
            },
            "required": ["target_id", "repeats", "confidence", "reason"],
            "additionalProperties": False,
        }
        prompt = (
            f"You are analyzing a robot manipulation conditioning video.\n"
            f"Task instruction: {instruction!r}\n"
            f"Image 1 (`pick_drop_strip.png`): chronological frames from the {cam} camera showing the robot picking up ONE object and placing it back on the table.\n"
            f"Image 2 (`init_candidates.png`): frame {init_idx} right after the robot lifted away, with every movable object boxed and numbered 1..{len(init_objs)} (and the button marked BTN).\n"
            f"Do NOT guess randomly; examine which object the gripper grasped and released.\n"
            f"1) Which numbered candidate (1..{len(init_objs)}) is the exact object that the robot picked up and placed back down?\n"
            f"2) According to the instruction, how many times (integer >= 1) should the robot pick up and put down that object before pressing the button?\n"
            f"Return JSON with target_id, repeats, confidence, and a concise reason."
        )
        ans = self._call_json(
            "init_binding",
            prompt,
            [("pick_drop_strip.png", _to_png_bytes(strip)), ("init_candidates.png", _to_png_bytes(cand_img))],
            schema,
        )
        if ans and 1 <= int(ans.get("target_id", -1)) <= len(init_objs):
            return ans
        return None

    def verify_risky_event(
        self,
        all_frames: list[dict],
        ev: RiskyEvent,
        tracks: list[dict],
        target_id: int,
        geom: SceneGeom,
    ) -> int | None:
        """Unbiased dense-window VLM trace across a close-pass / dropout event. Returns corrected track_id or None."""
        if not self.can_call():
            return None
        n = len(all_frames)
        i0 = max(0, ev.i_enter - 3)
        i1 = min(n - 1, ev.i_exit + 3)
        idxs = np.unique(np.linspace(i0, i1, min(9, max(3, i1 - i0 + 1))).round().astype(int)).tolist()

        cam = "wrist" if geom.front_occluded and all_frames[i1].get("wrist") is not None else "front"
        cand_ids = [target_id] + [c for c in ev.competitors if c != target_id]

        def track_xy_at(tr, frame_i):
            best = tr["hist"][0][1]
            for fi, xy in tr["hist"]:
                if fi <= frame_i:
                    best = xy
                else:
                    break
            return best

        tgt_xy_end = track_xy_at(tracks[target_id], i1)
        near_rad = 0.30 if ev.kind == "dropout" else 0.12
        by_dist = sorted(
            [(float(np.linalg.norm(track_xy_at(tr, i1) - tgt_xy_end)), tr["id"]) for tr in tracks if tr["id"] != target_id]
        )
        for d_c, cid in by_dist:
            if cid not in cand_ids and (d_c < near_rad or len(cand_ids) < 3):
                cand_ids.append(cid)
            if len(cand_ids) >= 5:
                break
        cand_ids = sorted(set(cand_ids))
        if len(cand_ids) < 2:
            return None

        world_pts = []
        for cid in cand_ids:
            world_pts.append(track_xy_at(tracks[cid], i0))
            world_pts.append(track_xy_at(tracks[cid], i1))

        _, (u0, v0, u1, v1) = _crop_around_world_box(all_frames[i0], world_pts, geom, cam=cam, pad_px=38, out_size=224)
        strip_items = []
        side = max(1, u1 - u0)
        scale_c = 224.0 / side
        for k_idx, fi in enumerate(idxs):
            pkt = all_frames[fi]
            rgb = pkt.get("wrist") if cam == "wrist" else pkt.get("rgb")
            ext = pkt.get("wrist_extrinsic") if cam == "wrist" else pkt.get("extrinsic")
            K = ((geom.wrist_K if pkt.get("wrist_intrinsics") is None else pkt.get("wrist_intrinsics"))) if cam == "wrist" else ((geom.front_K if pkt.get("intrinsics") is None else pkt.get("intrinsics")))
            if rgb is None:
                rgb = pkt["rgb"]
                ext = pkt["extrinsic"]
                K = (geom.front_K if pkt.get("intrinsics") is None else pkt.get("intrinsics"))
            im = Image.fromarray(rgb[v0:v1, u0:u1]).resize((224, 224), Image.BILINEAR)
            draw = ImageDraw.Draw(im)
            if k_idx == 0 and ext is not None:
                u, v = _project_xy(track_xy_at(tracks[target_id], fi), ext, K, z=geom.plane[2] + 0.025)
                cx, cy = (u - u0) * scale_c, (v - v0) * scale_c
                draw.ellipse([cx - 22, cy - 22, cx + 22, cy + 22], outline=(0, 255, 0), width=4)
            if k_idx == len(idxs) - 1 and ext is not None:
                for local_k, cid in enumerate(cand_ids, start=1):
                    u, v = _project_xy(track_xy_at(tracks[cid], fi), ext, K, z=geom.plane[2] + 0.025)
                    cx, cy = (u - u0) * scale_c, (v - v0) * scale_c
                    bx0, by0 = max(0, min(220, int(cx - 18))), max(0, min(220, int(cy - 18)))
                    bx1, by1 = max(bx0 + 2, min(223, int(cx + 18))), max(by0 + 2, min(223, int(cy + 18)))
                    draw.rectangle([bx0, by0, bx1, by1], outline=(255, 255, 0), width=3)
                    ty0 = max(0, by0 - 14) if by0 >= 15 else min(209, by1 + 1)
                    ty1 = min(223, ty0 + 14)
                    tx1 = min(223, bx0 + 22)
                    if tx1 > bx0 and ty1 > ty0:
                        draw.rectangle([bx0, ty0, tx1, ty1], fill=(0, 0, 0))
                        draw.text((bx0 + 4, ty0 + 1), str(local_k), fill=(255, 255, 0))
            strip_items.append((f"f={fi}", im))
        strip = _make_strip(strip_items, cols=3)

        schema = {
            "type": "object",
            "properties": {
                "choice": {"type": "integer"},
                "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                "reason": {"type": "string"},
            },
            "required": ["choice", "confidence", "reason"],
            "additionalProperties": False,
        }
        prompt = (
            f"You are tracing ONE moving object across a short dense sequence of {len(idxs)} consecutive frames "
            f"(frames {i0} to {i1}, zoomed {cam} view) during a close pass / occlusion event ({ev.kind}).\n"
            f"On the FIRST frame (f={i0}), the target object is marked with a GREEN CIRCLE.\n"
            f"On the LAST frame (f={i1}), all local candidate objects are boxed and numbered 1..{len(cand_ids)}.\n"
            f"Trace the green-circled object smoothly step-by-step from f={i0} to f={i1} following its motion direction.\n"
            f"Which numbered candidate (1..{len(cand_ids)}) on the LAST frame is the SAME physical object?\n"
            f"Return JSON with choice (1..{len(cand_ids)}), confidence, and a concise reason."
        )
        ans = self._call_json(f"event_{ev.kind}_{i0}_{i1}", prompt, [("event_strip.png", _to_png_bytes(strip))], schema)
        if not ans:
            return None
        ch = int(ans.get("choice", -1))
        if 1 <= ch <= len(cand_ids) and ans.get("confidence") in ("high", "medium"):
            return cand_ids[ch - 1]
        return None

    def verify_static_or_final(
        self,
        video_frames: list[dict],
        reset_frame: dict,
        events: dict,
        exec0_objs: list[DetObj],
        geom: SceneGeom,
        is_static: bool,
    ) -> dict | None:
        """For static/zero-swap scenes, independently identify the target at exec0."""
        if not self.can_call() or not exec0_objs:
            return None
        cam = "wrist" if geom.front_occluded and reset_frame.get("wrist") is not None else "front"
        cand_img = _annotate_candidates_on_pkt(reset_frame, exec0_objs, geom, cam=cam, scale=2, mark_button=True)
        if is_static and video_frames:
            n = len(video_frames)
            ig, ir = events["i_grasp"], events["i_release"]
            pts = sorted(set([0, max(0, ig - 4), ig, min(n - 1, ig + 5), ir, n - 1]))
            items = []
            for idx in pts:
                rgb = video_frames[idx].get("wrist") if cam == "wrist" else video_frames[idx].get("rgb")
                if rgb is None:
                    rgb = video_frames[idx]["rgb"]
                items.append((f"f={idx}", Image.fromarray(rgb)))
            strip = _make_strip(items, cols=3)
            schema = {
                "type": "object",
                "properties": {
                    "target_id": {"type": "integer"},
                    "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                    "reason": {"type": "string"},
                },
                "required": ["target_id", "confidence", "reason"],
                "additionalProperties": False,
            }
            prompt = (
                f"The objects did NOT swap positions after the robot put the object down.\n"
                f"Image 1 (`demo_strip.png`): frames from the conditioning video ({cam} view) showing the robot picking up and putting down ONE object.\n"
                f"Image 2 (`exec0_candidates.png`): current execution start frame with all objects numbered 1..{len(exec0_objs)} (button marked BTN).\n"
                f"Which numbered candidate (1..{len(exec0_objs)}) is the object that was picked up in the video?\n"
                f"Return JSON with target_id, confidence, and reason."
            )
            ans = self._call_json(
                "static_final",
                prompt,
                [("demo_strip.png", _to_png_bytes(strip)), ("exec0_candidates.png", _to_png_bytes(cand_img))],
                schema,
            )
            if ans and 1 <= int(ans.get("target_id", -1)) <= len(exec0_objs):
                return ans
        return None

    def verify_post_drop_target(
        self,
        window_frames: list,
        cur_objs: list[DetObj],
        geom: SceneGeom,
    ) -> int | None:
        """Reactive runtime VLM check when target went missing after put-down or repeated failed grasps."""
        if not self.can_call() or not window_frames or not cur_objs:
            return None
        last_step, last_o = window_frames[-1]
        cam = "wrist" if geom.front_occluded and last_o.wrist is not None else "front"
        pkt_last = {
            "rgb": last_o.rgb, "wrist": last_o.wrist,
            "extrinsic": last_o.extrinsic, "wrist_extrinsic": last_o.wrist_extrinsic,
            "intrinsics": geom.front_K, "wrist_intrinsics": (geom.wrist_K if last_o.wrist_K is None else last_o.wrist_K),
        }
        cand_img = _annotate_candidates_on_pkt(pkt_last, cur_objs, geom, cam=cam, scale=2, mark_button=True)
        idxs = np.unique(np.linspace(0, len(window_frames) - 1, min(6, len(window_frames))).round().astype(int))
        items = []
        for idx in idxs:
            st, ob = window_frames[idx]
            rgb = ob.wrist if cam == "wrist" and ob.wrist is not None else ob.rgb
            items.append((f"step={st}", Image.fromarray(rgb)))
        strip = _make_strip(items, cols=3)
        schema = {
            "type": "object",
            "properties": {
                "target_id": {"type": "integer"},
                "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                "reason": {"type": "string"},
            },
            "required": ["target_id", "confidence", "reason"],
            "additionalProperties": False,
        }
        prompt = (
            f"The robot just released or attempted to grasp the target object during execution.\n"
            f"Image 1 (`recent_strip.png`): recent {cam} camera frames.\n"
            f"Image 2 (`current_candidates.png`): current frame with objects numbered 1..{len(cur_objs)} (button marked BTN).\n"
            f"Which numbered object (1..{len(cur_objs)}) is the object the robot just released / was targeting?\n"
            f"Return JSON with target_id, confidence, and reason."
        )
        ans = self._call_json(
            "runtime_reacquire",
            prompt,
            [("recent_strip.png", _to_png_bytes(strip)), ("current_candidates.png", _to_png_bytes(cand_img))],
            schema,
        )
        if ans and 1 <= int(ans.get("target_id", -1)) <= len(cur_objs) and ans.get("confidence") in ("high", "medium"):
            return int(ans["target_id"]) - 1
        return None


# ----------------------------------------------------------------------------------------------- Premises
class TargetStillPresent(Premise):
    """Checks that the target object is still visible near its tracked XY when the gripper is clear above it."""
    name = "target_still_present"
    cost = 0
    stale_after = None

    def __init__(self, field_ref):
        self.field_ref = field_ref

    def check(self, o, step):
        f = self.field_ref
        if f.phase not in ("approach", "pick"):
            return Check(OK, "not checking in current phase")
        if o.p[2] < 0.125 or o.finger < 0.032:
            return Check(UNKNOWN, "gripper low or closing")
        if step - f._last_check_step < 4 and f._last_check_res is not None:
            return f._last_check_res
        objs = f.detect_live(o)
        f._last_check_step = step
        if not objs:
            res = Check(UNKNOWN, "no live detections")
            f._last_check_res = res
            return res
        d_min = min(float(np.linalg.norm(ob.xy - f.target_xy)) for ob in objs)
        if d_min < 0.038:
            best = min(objs, key=lambda ob: float(np.linalg.norm(ob.xy - f.target_xy)))
            if np.linalg.norm(best.xy - f.target_xy) < 0.025:
                f.target_xy = 0.7 * f.target_xy + 0.3 * best.xy
            f._update_distractors(objs)
            res = Check(OK, f"target seen d={d_min*1000:.1f}mm")
        elif not f.is_spot_unoccluded(o, f.target_xy):
            res = Check(UNKNOWN, f"target spot occluded/out-of-FOV at {np.round(f.target_xy,3).tolist()}")
        else:
            res = Check(BROKEN, f"target missing at {np.round(f.target_xy,3).tolist()} (nearest={d_min*1000:.1f}mm)")
        f._last_check_res = res
        return res

    def resolve(self, window):
        f = self.field_ref
        if not window.frames:
            return None
        _, o_last = window.frames[-1]
        objs = f.detect_live(o_last)
        if not objs:
            return None
        novel = []
        for ob in objs:
            if not any(np.linalg.norm(ob.xy - d) < 0.032 for d in f.distractor_xys):
                novel.append(ob)
        if len(novel) == 1 and np.linalg.norm(novel[0].xy - f.target_xy) < 0.14:
            return Resolution(True, novel[0].xy.tolist(), "mechanical:unique_moved_obj")
        dists = sorted((float(np.linalg.norm(ob.xy - f.target_xy)), ob) for ob in objs)
        if dists[0][0] < 0.055 and (len(dists) == 1 or dists[1][0] - dists[0][0] > 0.030):
            return Resolution(True, dists[0][1].xy.tolist(), "mechanical:nearest_shifted")
        return None

    def best_guess(self, window):
        f = self.field_ref
        if window.frames:
            _, o_last = window.frames[-1]
            objs = f.detect_live(o_last)
            if objs:
                best = min(objs, key=lambda ob: float(np.linalg.norm(ob.xy - f.target_xy)))
                if np.linalg.norm(best.xy - f.target_xy) < 0.15:
                    return Resolution(True, best.xy.tolist(), "best_guess:nearest_live")
        return Resolution(True, f.target_xy.tolist(), "best_guess:stay")


# ----------------------------------------------------------------------------------------------- Task Field
class VideoRepickField:
    """Complete multi-cycle pick/put-down + closed-gripper button-press field for VideoRepick."""

    def __init__(
        self,
        ctx,
        geom: SceneGeom,
        target_xy: np.ndarray,
        distractor_xys: list[np.ndarray],
        num_repeats: int,
        vlm: VRVLMVerifier,
        compile_meta: dict,
    ):
        self.ctx = ctx
        self.log = ctx.log
        self.geom = geom
        self.target_xy = np.asarray(target_xy, dtype=float).copy()
        self.distractor_xys = [np.asarray(d, dtype=float).copy() for d in distractor_xys]
        self.num_repeats = max(1, int(num_repeats))
        self.vlm = vlm
        self.compile_meta = compile_meta

        self.cycle = 0
        self.phase = "approach"
        self.phase_step = 0
        self.total_step = 0
        self._changed = True
        self._stage = None
        self.drop_xy = self.target_xy.copy()
        self.hover_rescues = 0
        self.pick_grasp_steps = 0
        self.lift_hold_steps = 0
        self.lower_stall_steps = 0
        self.release_open_steps = 0
        self.btn_press_stall = 0
        self.btn_search_idx = 0
        self._prev_z = 0.5
        self._last_check_step = -99
        self._last_check_res = None
        self._live_f_cache = {}
        self._live_w_cache = {}
        self._pick_start_xy = self.target_xy.copy()
        self._recent_obs = []

        self.fc = FailureCounter(reperceive_after=2, give_up_after=6, log=self.log)
        self.ladder = FallbackLadder(log=self.log)
        self.monitor = PremiseMonitor(
            [TargetStillPresent(self)],
            step_limit=ctx.step_limit,
            reserve=int(ctx.opts.get("reserve_steps", 140)),
            quiet=5,
            quiet_max=20,
            rebuild=self._rebuild_premise,
            on_resolved=self._on_premise_resolved,
            log=ctx.log,
            trace=ctx.trace,
        )
        self._build_stage()

    def is_spot_unoccluded(self, o, xy) -> bool:
        """Return True iff (xy, table) is inside FOV and not blocked by an occluder/arm in front OR wrist."""
        pt = np.array([[float(xy[0]), float(xy[1]), self.geom.plane[2] + 0.020]], dtype=float)
        views = [
            (o.depth, o.extrinsic, self.geom.front_K),
            (o.wrist_depth, o.wrist_extrinsic, self.geom.wrist_K if o.wrist_K is None else o.wrist_K),
        ]
        for dep, ext, K in views:
            if dep is None or ext is None:
                continue
            d2 = np.asarray(dep, dtype=float).squeeze()
            if d2.ndim != 2:
                continue
            H, W = d2.shape
            E = np.asarray(ext, dtype=float)
            cam_pt = pt[0] @ E[:, :3].T + E[:, 3]
            if cam_pt[2] <= 0.05:
                continue
            uv = pg.project(pt, E, K)[0]
            u, v = int(round(uv[0])), int(round(uv[1]))
            if not (12 <= u < W - 12 and 12 <= v < H - 12):
                continue
            patch = d2[max(0, v - 3):min(H, v + 4), max(0, u - 3):min(W, u + 4)]
            valid = patch[patch > 0]
            if len(valid) == 0:
                continue
            meas_m = float(np.median(valid)) / (1000.0 if np.nanmax(d2) > 20.0 else 1.0)
            # If measured depth is >= expected_depth - 45mm, line of sight reaches the table cleanly!
            if meas_m >= float(cam_pt[2]) - 0.045:
                return True
        return False

    def detect_live(self, o) -> list[DetObj]:
        pkt = {
            "depth": o.depth, "extrinsic": o.extrinsic, "intrinsics": self.geom.front_K,
            "wrist_depth": o.wrist_depth, "wrist_extrinsic": o.wrist_extrinsic, "wrist_intrinsics": (self.geom.wrist_K if o.wrist_K is None else o.wrist_K),
            "joints": o.q, "eef": np.concatenate([o.p, o.rpy]), "finger": o.finger,
        }
        return _detect_pkt_merged(pkt, self.geom, self._live_f_cache, self._live_w_cache)

    def _update_distractors(self, objs: list[DetObj]):
        self.distractor_xys = [ob.xy.copy() for ob in objs if np.linalg.norm(ob.xy - self.target_xy) > 0.032]

    def _fresh_bumps(self, include_target: bool = False, include_button: bool = True) -> list[Bump]:
        """Construct fresh per-stage Bump objects (NEVER share Bump instances across stages!)."""
        bumps = []
        z0 = self.geom.plane[2]
        obj_h = max(0.042, self.geom.expected_top + 0.008)
        for idx, dxy in enumerate(self.distractor_xys):
            if not include_target and np.linalg.norm(dxy - self.target_xy) < 0.032:
                continue
            bumps.append(Bump(
                name=f"dist_{idx}",
                centre=np.array([dxy[0], dxy[1], z0 + 0.5 * obj_h]),
                half=np.array([0.026, 0.026, 0.5 * obj_h + 0.015]),
                weight=1.0,
            ))
        if include_target:
            bumps.append(Bump(
                name="target_avoid",
                centre=np.array([self.target_xy[0], self.target_xy[1], z0 + 0.5 * obj_h]),
                half=np.array([0.028, 0.028, 0.5 * obj_h + 0.015]),
                weight=1.0,
            ))
        if include_button:
            br = max(0.042, self.geom.button_radius + 0.006)
            bh = max(0.045, self.geom.button_top + 0.015)
            bumps.append(Bump(
                name="button_protect",
                centre=np.array([self.geom.button_xy[0], self.geom.button_xy[1], z0 + 0.5 * bh]),
                half=np.array([br, br, 0.5 * bh + 0.015]),
                weight=1.6,
            ))
        for idx, oc in enumerate(self.geom.occluders):
            bumps.append(Bump(
                name=f"occluder_{idx}",
                centre=np.array([oc.xy[0], oc.xy[1], z0 + 0.5 * oc.top]),
                half=np.array([oc.half_xy[0] + 0.016, oc.half_xy[1] + 0.016, 0.5 * oc.top + 0.012]),
                weight=1.1,
                kappa=1.5,
            ))
        return bumps

    def _nearest_distractor_dist(self, xy) -> float:
        if not self.distractor_xys:
            return 0.5
        return min(float(np.linalg.norm(np.asarray(xy) - d)) for d in self.distractor_xys)

    def _transit_height(self) -> float:
        return 0.21

    def _build_stage(self):
        z0 = self.geom.plane[2]
        obj_top = self.geom.expected_top
        tx, ty = float(self.target_xy[0]), float(self.target_xy[1])
        bx, by = float(self.geom.button_xy[0]), float(self.geom.button_xy[1])
        tz = self._transit_height()

        if self.phase == "approach":
            az = z0 + max(0.072, obj_top + 0.032)
            g = np.array([tx, ty, az])
            self._stage = Stage(
                name=f"c{self.cycle}_approach",
                goal=g,
                sigma=np.array([0.015, 0.015, 0.025]),
                workspace=Workspace(g, 0.0, 0.0),
                bumps=self._fresh_bumps(include_target=False, include_button=True),
                prompt=PICK_PROMPT,
                gripper=1.0,
                transit_z=tz,
                floor_z=z0 + 0.018,
            )
        elif self.phase == "pregrasp":
            pz = z0 + (obj_top * 0.65 if self.hover_rescues >= 2 else obj_top + 0.025)
            g = np.array([tx, ty, pz])
            self._stage = Stage(
                name=f"c{self.cycle}_pregrasp_{self.hover_rescues}",
                goal=g,
                sigma=np.array([0.010, 0.010, 0.015]),
                workspace=Workspace(g, 0.0, 0.0),
                bumps=self._fresh_bumps(include_target=False, include_button=True),
                prompt=PICK_PROMPT,
                gripper=1.0,
                transit_z=tz,
                floor_z=z0 + 0.014,
            )
        elif self.phase == "pick":
            gz = z0 + max(0.018, obj_top * 0.50)
            g = np.array([tx, ty, gz])
            nd = self._nearest_distractor_dist(self.target_xy)
            w_rad = float(np.clip(0.55 * nd, 0.032, 0.052))
            self._stage = Stage(
                name=f"c{self.cycle}_pick",
                goal=g,
                sigma=np.array([0.018, 0.018, 0.035]),
                workspace=Workspace(g, w_rad, z0 + obj_top + (0.052 if self.hover_rescues == 0 else (0.036 if self.hover_rescues == 1 else 0.022)), guard=0.45),
                bumps=self._fresh_bumps(include_target=False, include_button=True),
                prompt=PICK_PROMPT,
                gripper=1.0,
                transit_z=tz,
                floor_z=z0 + 0.012,
            )
        elif self.phase == "lift":
            g = np.array([tx, ty, z0 + 0.150])
            self._stage = Stage(
                name=f"c{self.cycle}_lift",
                goal=g,
                sigma=np.array([0.020, 0.020, 0.020]),
                workspace=Workspace(g, 0.0, 0.0),
                bumps=self._fresh_bumps(include_target=False, include_button=True),
                prompt=PICK_PROMPT,
                gripper=-1.0,
                transit_z=tz,
                floor_z=z0 + 0.012,
            )
        elif self.phase == "lower":
            dx, dy = float(self.drop_xy[0]), float(self.drop_xy[1])
            dz = z0 + max(0.022, obj_top * 0.55)
            g = np.array([dx, dy, dz])
            self._stage = Stage(
                name=f"c{self.cycle}_lower",
                goal=g,
                sigma=np.array([0.015, 0.015, 0.015]),
                workspace=Workspace(g, 0.0, 0.0),
                bumps=self._fresh_bumps(include_target=False, include_button=True),
                prompt=PICK_PROMPT,
                gripper=-1.0,
                transit_z=tz,
                floor_z=z0 + 0.014,
            )
        elif self.phase == "release":
            dx, dy = float(self.drop_xy[0]), float(self.drop_xy[1])
            dz = z0 + max(0.025, obj_top * 0.60)
            g = np.array([dx, dy, dz])
            self._stage = Stage(
                name=f"c{self.cycle}_release",
                goal=g,
                sigma=np.array([0.015, 0.015, 0.015]),
                workspace=Workspace(g, 0.0, 0.0),
                bumps=self._fresh_bumps(include_target=False, include_button=True),
                prompt=PICK_PROMPT,
                gripper=1.0,
                transit_z=tz,
                floor_z=z0 + 0.014,
            )
        elif self.phase == "retract":
            dx, dy = float(self.drop_xy[0]), float(self.drop_xy[1])
            g = np.array([dx, dy, z0 + 0.155])
            self._stage = Stage(
                name=f"c{self.cycle}_retract",
                goal=g,
                sigma=np.array([0.020, 0.020, 0.020]),
                workspace=Workspace(g, 0.0, 0.0),
                bumps=self._fresh_bumps(include_target=False, include_button=True),
                prompt=PICK_PROMPT,
                gripper=1.0,
                transit_z=tz,
                floor_z=z0 + 0.014,
            )
        elif self.phase == "button_approach":
            g = np.array([bx, by, z0 + 0.140])
            self._stage = Stage(
                name="button_approach",
                goal=g,
                sigma=np.array([0.012, 0.012, 0.020]),
                workspace=Workspace(g, 0.0, 0.0),
                bumps=self._fresh_bumps(include_target=True, include_button=False),
                prompt=PICK_PROMPT,
                gripper=-1.0,
                transit_z=0.22,
                floor_z=z0 + 0.018,
            )
        elif self.phase == "button_press":
            offsets = [(0.0, 0.0), (0.008, 0.0), (-0.008, 0.0), (0.0, 0.008), (0.0, -0.008), (0.012, 0.012), (-0.012, -0.012)]
            ox, oy = offsets[self.btn_search_idx % len(offsets)]
            pz = z0 + max(0.016, self.geom.button_top - 0.018)
            g = np.array([bx + ox, by + oy, pz])
            bp_bumps = [
                b for b in self._fresh_bumps(include_target=True, include_button=False)
                if not b.name.startswith("occluder_") or float(np.linalg.norm(b.centre[:2] - g[:2])) < float(b.half[:2].max()) + 0.045
            ]
            self._stage = Stage(
                name=f"button_press_{self.btn_search_idx}",
                goal=g,
                sigma=np.array([0.010, 0.010, 0.010]),
                workspace=Workspace(g, 0.0, 0.0),
                bumps=bp_bumps,
                prompt=PICK_PROMPT,
                gripper=-1.0,
                transit_z=0.22,
                floor_z=z0 + 0.010,
            )
        self._changed = True

    def _set_phase(self, new_phase: str):
        self.phase = new_phase
        self.phase_step = 0
        self.pick_grasp_steps = 0
        self.lift_hold_steps = 0
        self.lower_stall_steps = 0
        self.release_open_steps = 0
        self.btn_press_stall = 0
        self._build_stage()

    def _rebuild_premise(self, window, info):
        if not window.frames:
            return None
        _, last_o = window.frames[-1]
        objs = self.detect_live(last_o)
        if not objs:
            return None
        idx = self.vlm.verify_post_drop_target(window.frames, objs, self.geom)
        if idx is not None and 0 <= idx < len(objs):
            return Resolution(True, objs[idx].xy.tolist(), "vlm:reacquire")
        return None

    def _on_premise_resolved(self, name, r: Resolution):
        if name == "target_still_present" and r.value is not None:
            new_xy = np.asarray(r.value, dtype=float)[:2]
            if np.linalg.norm(new_xy - self.target_xy) > 0.005:
                self.log(f"VR premise resolved ({r.how}): target {np.round(self.target_xy,3).tolist()} -> {np.round(new_xy,3).tolist()}")
                self.target_xy = new_xy
                self.drop_xy = new_xy.copy()
                self._last_check_step = -99
                self._last_check_res = None
                self._build_stage()

    def stage(self) -> Stage:
        return self._stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def gripper(self, o, cmd: float) -> float:
        """Safety guard on gripper channel: prevents misaligned closure onto a distractor during pick."""
        if self.phase in ("approach", "pregrasp", "release", "retract"):
            return 1.0
        if self.phase in ("lift", "lower", "button_approach", "button_press"):
            return -1.0
        if self.phase == "pick":
            if cmd < 0.0:
                d_tgt = float(np.linalg.norm(o.p[:2] - self.target_xy))
                d_dist = self._nearest_distractor_dist(o.p[:2])
                if d_tgt > 0.034 or (d_dist < d_tgt - 0.003) or o.p[2] > self.geom.plane[2] + self.geom.expected_top + 0.055:
                    return 1.0
            return cmd
        return cmd

    def _refine_target_post_drop(self, o) -> str:
        """Re-localize the dropped target object right after vertical retraction (handles rolling crescents!)."""
        objs = self.detect_live(o)
        if not objs:
            return "no live objs post-drop"
        novel = [ob for ob in objs if not any(np.linalg.norm(ob.xy - d) < 0.030 for d in self.distractor_xys)]
        if len(novel) == 1 and np.linalg.norm(novel[0].xy - self.drop_xy) < 0.22:
            old = self.target_xy.copy()
            self.target_xy = novel[0].xy.copy()
            self._update_distractors(objs)
            return f"re-localized unique dropped obj {np.round(old,3).tolist()}->{np.round(self.target_xy,3).tolist()}"
        dists = sorted((float(np.linalg.norm(ob.xy - self.drop_xy)), ob) for ob in objs)
        if dists[0][0] < 0.065 and (len(dists) == 1 or dists[1][0] - dists[0][0] > 0.020):
            self.target_xy = dists[0][1].xy.copy()
            self._update_distractors(objs)
            return f"re-localized nearest post-drop d={dists[0][0]*1000:.1f}mm"
        idx = self.vlm.verify_post_drop_target(self._recent_obs[-12:], objs, self.geom)
        if idx is not None and 0 <= idx < len(objs):
            self.target_xy = objs[idx].xy.copy()
            self._update_distractors(objs)
            return f"re-localized via VLM -> {np.round(self.target_xy,3).tolist()}"
        pool = novel if novel else objs
        best = min(pool, key=lambda ob: float(np.linalg.norm(ob.xy - self.drop_xy)))
        self.target_xy = best.xy.copy()
        self._update_distractors(objs)
        return f"re-localized fallback -> {np.round(self.target_xy,3).tolist()}"

    def _refine_button_overhead(self, o):
        """Refine button center from wrist depth when hovering directly over the button."""
        if o.wrist_depth is None or o.wrist_extrinsic is None:
            return
        fr = pg.frame_from_obs(o, "wrist")
        sc = pg.detect(fr)
        btn = _find_button_in_scene(sc, near_xy=self.geom.button_xy)
        if btn is not None and np.linalg.norm(np.asarray(btn.xy) - self.geom.button_xy) < 0.035:
            old = self.geom.button_xy.copy()
            self.geom.button_xy = 0.5 * self.geom.button_xy + 0.5 * np.asarray(btn.xy, dtype=float)
            self.geom.button_top = float(btn.top)
            self.log(f"VR button refined overhead: {np.round(old,3).tolist()} -> {np.round(self.geom.button_xy,3).tolist()} (h={btn.top*1000:.0f}mm)")

    def update(self, o) -> list[str]:
        ev = []
        self.total_step += 1
        self.phase_step += 1
        if self.total_step % 3 == 0 or self.phase in ("release", "retract"):
            self._recent_obs.append((o.step, o))
            if len(self._recent_obs) > 20:
                self._recent_obs.pop(0)

        self.monitor.update(o, o.step)
        if self.monitor.hold:
            return ev

        z0 = self.geom.plane[2]
        p = np.asarray(o.p, dtype=float)
        g = self._stage.goal

        if self.phase == "approach":
            xy_err = float(np.linalg.norm(p[:2] - g[:2]))
            z_err = abs(float(p[2] - g[2]))
            if (xy_err < 0.016 and z_err < 0.025) or self.phase_step >= 85:
                if p[2] >= z0 + 0.115:
                    objs = self.detect_live(o)
                    if objs:
                        best = min(objs, key=lambda ob: float(np.linalg.norm(ob.xy - self.target_xy)))
                        if np.linalg.norm(best.xy - self.target_xy) < 0.018:
                            self.target_xy = best.xy.copy()
                            self._update_distractors(objs)
                self._pick_start_xy = self.target_xy.copy()
                self.hover_rescues = 0
                self._set_phase("pick")
                ev.append(f"c{self.cycle} approach->pick xy={np.round(self.target_xy,3).tolist()}")

        elif self.phase == "pregrasp":
            xy_err = float(np.linalg.norm(p[:2] - g[:2]))
            z_err = abs(float(p[2] - g[2]))
            if (xy_err < 0.012 and z_err < 0.015) or self.phase_step >= 28:
                self._set_phase("pick")
                ev.append(f"c{self.cycle} pregrasp->pick (rescue #{self.hover_rescues})")

        elif self.phase == "pick":
            d_tgt = float(np.linalg.norm(p[:2] - self.target_xy))
            low_enough = p[2] < z0 + self.geom.expected_top + 0.045
            if 0.0015 <= o.finger < 0.033 and low_enough and d_tgt < 0.042:
                self.pick_grasp_steps += 1
            else:
                self.pick_grasp_steps = 0

            if self.pick_grasp_steps >= 3:
                self.drop_xy = self.target_xy.copy()
                self._set_phase("lift")
                ev.append(f"c{self.cycle} grasp detected f={o.finger:.4f} z={p[2]:.3f} -> lift")
            elif self.phase_step >= 16 and o.finger > 0.035 and p[2] > z0 + self.geom.expected_top + 0.010 and self.hover_rescues < 2:
                self.hover_rescues += 1
                self._set_phase("pregrasp")
                ev.append(f"c{self.cycle} hover rescue #{self.hover_rescues} (z={p[2]:.3f})")
            elif self.phase_step >= 70:
                act = self.fc.fail(f"c{self.cycle}_target", approach=f"rescue_{self.hover_rescues}", why="pick timeout")
                objs = self.detect_live(o)
                if act == "reperceive" and objs:
                    idx = self.vlm.verify_post_drop_target(self._recent_obs[-10:], objs, self.geom)
                    if idx is not None and 0 <= idx < len(objs):
                        cand_xy = objs[idx].xy.copy()
                        if np.linalg.norm(cand_xy - self.target_xy) < 0.055:
                            self.target_xy = cand_xy
                            self._update_distractors(objs)
                self._set_phase("approach")
                ev.append(f"c{self.cycle} pick timeout ({act}) -> retry approach")

        elif self.phase == "lift":
            if p[2] >= z0 + 0.115:
                self.lift_hold_steps += 1
            if self.lift_hold_steps >= 3 or self.phase_step >= 45:
                empty_grasp = (o.finger < 0.0015)
                if empty_grasp:
                    act = self.fc.fail(f"c{self.cycle}_target", approach=f"rescue_{self.hover_rescues}", why="empty grasp")
                    objs = self.detect_live(o)
                    if objs:
                        best = min(objs, key=lambda ob: float(np.linalg.norm(ob.xy - self._pick_start_xy)))
                        if np.linalg.norm(best.xy - self._pick_start_xy) < 0.045:
                            self.target_xy = best.xy.copy()
                            self._update_distractors(objs)
                    if act == "reperceive" and objs:
                        idx = self.vlm.verify_post_drop_target(self._recent_obs[-10:], objs, self.geom)
                        if idx is not None and 0 <= idx < len(objs):
                            cand_xy = objs[idx].xy.copy()
                            if np.linalg.norm(cand_xy - self._pick_start_xy) < 0.055:
                                self.target_xy = cand_xy
                                self._update_distractors(objs)
                    self._set_phase("approach")
                    ev.append(f"c{self.cycle} EMPTY GRASP detected (f={o.finger:.4f}) -> retry ({act})")
                else:
                    self._set_phase("lower")
                    ev.append(f"c{self.cycle} lift confirmed z={p[2]:.3f} f={o.finger:.4f} -> lower")

        elif self.phase == "lower":
            dz_goal = float(g[2])
            if p[2] <= dz_goal + 0.012:
                self._set_phase("release")
                ev.append(f"c{self.cycle} lowered z={p[2]:.3f} -> release")
            else:
                if abs(p[2] - self._prev_z) < 0.0015 and p[2] < z0 + 0.055:
                    self.lower_stall_steps += 1
                else:
                    self.lower_stall_steps = 0
                if self.lower_stall_steps >= 5 or self.phase_step >= 40:
                    self._set_phase("release")
                    ev.append(f"c{self.cycle} lower contact z={p[2]:.3f} -> release")

        elif self.phase == "release":
            if o.finger >= 0.035:
                self.release_open_steps += 1
            if self.release_open_steps >= 3 or self.phase_step >= 16:
                self._set_phase("retract")
                ev.append(f"c{self.cycle} released f={o.finger:.4f} -> retract")

        elif self.phase == "retract":
            if p[2] >= z0 + 0.130 or self.phase_step >= 40:
                self.cycle += 1
                if self.cycle >= self.num_repeats:
                    self._set_phase("button_approach")
                    ev.append(f"all {self.num_repeats} cycles done -> button_approach")
                else:
                    msg = self._refine_target_post_drop(o)
                    self._set_phase("approach")
                    ev.append(f"cycle {self.cycle}/{self.num_repeats} retract done ({msg}) -> approach")

        elif self.phase == "button_approach":
            xy_err = float(np.linalg.norm(p[:2] - g[:2]))
            z_err = abs(float(p[2] - g[2]))
            if (xy_err < 0.014 and z_err < 0.025) or self.phase_step >= 90:
                self._refine_button_overhead(o)
                self.btn_search_idx = 0
                self._set_phase("button_press")
                ev.append(f"button_approach -> button_press xy={np.round(self.geom.button_xy,3).tolist()}")

        elif self.phase == "button_press":
            if abs(p[2] - self._prev_z) < 0.0012 and self.phase_step >= 18:
                self.btn_press_stall += 1
            else:
                self.btn_press_stall = 0
            if self.btn_press_stall >= 12 or self.phase_step >= 55:
                self.btn_search_idx += 1
                self._set_phase("button_approach")
                ev.append(f"button_press stalled at z={p[2]:.3f} -> retry offset #{self.btn_search_idx}")

        self._prev_z = float(p[2])
        return ev

    def ledger(self) -> dict:
        return {
            "stage": self._stage.name if self._stage else "none",
            "cycle": self.cycle,
            "num_repeats": self.num_repeats,
            "target_xy": np.round(self.target_xy, 4).tolist(),
            "button_xy": np.round(self.geom.button_xy, 4).tolist(),
            "compile": self.compile_meta,
            "retries": self.fc.summary(),
            "ladder": self.ladder.counts(),
            "vlm_calls": self.vlm.n_calls,
            "vlm_seconds": round(self.vlm.spent, 1),
            "premises": self.monitor.ledger(),
        }


# ----------------------------------------------------------------------------------------------- Entry point
def compile_videorepick(
    video_frames: list[dict],
    reset_frame: dict,
    instruction: str,
    vlm: VRVLMVerifier,
    log=print,
) -> tuple[SceneGeom, np.ndarray, list[np.ndarray], int, dict]:
    """Full offline-testable compile pipeline: geometry -> tracker -> proactive/event high-effort VLM."""
    geom = fit_scene_geometry(video_frames, reset_frame, log=log)
    repeats, rep_conf = parse_repeats(instruction)
    events = find_demo_events(video_frames, log=log)
    tr = track_video_objects(video_frames, reset_frame, geom, events, log=log)

    target_id = tr.target_id
    all_frames = list(video_frames) + [reset_frame]
    vlm_notes = []

    need_init_vlm = (
        (geom.n_expected >= 3)
        or geom.front_occluded
        or geom.lighting_unusual
        or (not rep_conf)
        or (tr.init_d1 > 0.025)
        or (tr.init_margin < 0.045)
        or (len(video_frames) > 150)
    )
    if need_init_vlm and video_frames and tr.tracks:
        init_objs = [DetObj(xy=t["hist"][0][1].copy(), top=geom.expected_top, area=geom.expected_area) for t in tr.tracks]
        ans = vlm.verify_initial_binding(all_frames, events, min(tr.init_frame_idx, len(all_frames) - 1), init_objs, geom, instruction)
        if ans is not None:
            v_tid = int(ans["target_id"]) - 1
            v_rep = int(ans.get("repeats", repeats))
            v_conf = ans.get("confidence", "low")
            if 1 <= v_rep <= 10 and (not rep_conf or (v_conf == "high" and v_rep != repeats)):
                log(f"VR VLM updated repeats: {repeats} -> {v_rep} ({ans.get('reason','')})")
                repeats = v_rep
            if 0 <= v_tid < len(tr.tracks):
                if v_tid == target_id:
                    vlm_notes.append(f"init_confirmed:{v_tid}({v_conf})")
                else:
                    # Physical conservation check at t_lifted: the picked object VANISHES from the table while held in air!
                    i_lift = min(len(video_frames) - 1, max(0, int(events.get("i_lifted", events["i_grasp"]))))
                    lifted_objs = _detect_pkt_merged(video_frames[i_lift], geom, {}, {}) if video_frames else []
                    xy_eef = tr.tracks[target_id]["hist"][0][1]
                    xy_vlm = tr.tracks[v_tid]["hist"][0][1]
                    eef_still_on_table = any(float(np.linalg.norm(o.xy - xy_eef)) < 0.032 for o in lifted_objs)
                    vlm_still_on_table = any(float(np.linalg.norm(o.xy - xy_vlm)) < 0.032 for o in lifted_objs)
                    log(
                        f"VR init disagree check (eef={target_id} vs vlm={v_tid}, conf={v_conf}): "
                        f"d1={tr.init_d1*1000:.1f}mm margin={tr.init_margin*1000:.1f}mm "
                        f"on_table@lift(eef={eef_still_on_table}, vlm={vlm_still_on_table})"
                    )
                    if eef_still_on_table and not vlm_still_on_table:
                        # Independent physical proof: EEF candidate NEVER left the table, VLM candidate DID!
                        log(f"VR TABLE-ABSENCE + VLM OVERRODE silent EEF error: {target_id} -> {v_tid}")
                        target_id = v_tid
                        vlm_notes.append(f"init_absence_override:{v_tid}({v_conf})")
                    elif not eef_still_on_table and vlm_still_on_table and tr.init_d1 < 0.035:
                        # Independent physical proof: EEF candidate physically left the table while VLM candidate stayed!
                        log(f"VR TABLE-ABSENCE CONFIRMED EEF={target_id} (rejected VLM slip {v_tid})")
                        vlm_notes.append(f"init_absence_kept_eef:{target_id}(vlm={v_tid})")
                    elif v_conf == "high" and (tr.init_d1 > 0.025 or tr.init_margin < 0.040):
                        log(f"VR VLM OVERRODE ambiguous initial target: {target_id} -> {v_tid}")
                        target_id = v_tid
                        vlm_notes.append(f"init_overridden:{v_tid}({v_conf})")
                    else:
                        vlm_notes.append(f"init_disagree_kept_eef:vlm={v_tid},eef={target_id}")

    is_static = tr.total_target_disp < 0.045
    if is_static and (geom.n_expected >= 4 or geom.front_occluded or not tr.evidence_ok):
        ans = vlm.verify_static_or_final(video_frames, reset_frame, events, tr.exec0_objs, geom, is_static=True)
        if ans is not None:
            v_idx = int(ans["target_id"]) - 1
            v_conf = ans.get("confidence", "low")
            if 0 <= v_idx < len(tr.exec0_objs):
                v_xy = tr.exec0_objs[v_idx].xy
                tr_xy = tr.tracks[target_id]["xy"] if tr.tracks else tr.final_xy
                if np.linalg.norm(v_xy - tr_xy) < 0.035:
                    vlm_notes.append(f"static_confirmed({v_conf})")
                elif v_conf == "high" and (tr.init_d1 > 0.025 or tr.init_margin < 0.035):
                    if tr.tracks:
                        target_id = int(np.argmin([np.linalg.norm(t["xy"] - v_xy) for t in tr.tracks]))
                    vlm_notes.append(f"static_overridden({v_conf})")
    elif tr.risky_events:
        max_event_calls = max(1, vlm.max_calls - len(vlm.calls) - 2)
        for ev in tr.risky_events[:max_event_calls]:
            new_tid = vlm.verify_risky_event(all_frames, ev, tr.tracks, target_id, geom)
            if new_tid is not None and 0 <= new_tid < len(tr.tracks):
                if new_tid != target_id:
                    log(f"VR VLM event ({ev.kind} {ev.i_enter}..{ev.i_exit}) CORRECTED track: {target_id} -> {new_tid}")
                    target_id = new_tid
                    vlm_notes.append(f"event_corrected:{ev.kind}:{new_tid}")
                else:
                    vlm_notes.append(f"event_confirmed:{ev.kind}:{target_id}")

    if tr.tracks:
        final_xy = tr.tracks[target_id]["xy"].copy()
    else:
        final_xy = tr.final_xy.copy()
    if tr.exec0_objs:
        dists = [float(np.linalg.norm(o.xy - final_xy)) for o in tr.exec0_objs]
        if min(dists) < 0.050:
            final_xy = tr.exec0_objs[int(np.argmin(dists))].xy.copy()
    distractor_xys = [o.xy.copy() for o in tr.exec0_objs if np.linalg.norm(o.xy - final_xy) > 0.032]

    meta = {
        "repeats": repeats,
        "repeats_conf": rep_conf,
        "n_expected": geom.n_expected,
        "front_occluded": geom.front_occluded,
        "lighting_unusual": geom.lighting_unusual,
        "occluders": len(geom.occluders),
        "init_d1_mm": round(tr.init_d1 * 1000, 1),
        "init_margin_mm": round(tr.init_margin * 1000, 1),
        "min_tgt_sep_mm": round(tr.min_tgt_sep * 1000, 1),
        "total_disp_m": round(tr.total_target_disp, 3),
        "risky_events": len(tr.risky_events),
        "evidence_ok": tr.evidence_ok,
        "reasons": tr.reasons,
        "vlm_notes": vlm_notes,
        "target_xy": np.round(final_xy, 4).tolist(),
        "button_xy": np.round(geom.button_xy, 4).tolist(),
    }
    return geom, final_xy, distractor_xys, repeats, meta


def build_plus(ctx):
    """Framework entry point called by plus_run.run_plus_episode."""
    log = ctx.log
    t0 = time.time()
    try:
        video_frames, _ = fetch_video(ctx.episode.sim, log=log)
    except Exception as exc:
        log(f"VR fetch_video failed ({exc!r}); falling back to demo.npz front-only")
        video_frames = []
        npz = ctx.dump / "demo.npz"
        if npz.exists():
            d = np.load(npz)
            n = max(0, len(d["rgb"]) - 1)
            for i in range(n):
                video_frames.append({
                    "rgb": d["rgb"][i],
                    "depth": d["depth"][i].astype(float),
                    "extrinsic": ctx.reset["extrinsic"],
                    "intrinsics": ctx.reset.get("intrinsics"),
                    "eef": d["eef"][i],
                    "finger": float(d["gripper"][i, 0]),
                    "joints": d["joints"][i],
                    "src_index": int(d["src_index"][i]) if "src_index" in d else i,
                })
    log(f"VR build_plus: loaded {len(video_frames)} full multi-view frames in {time.time() - t0:.1f}s")

    vlm = VRVLMVerifier(
        max_calls=int(ctx.opts.get("max_model_calls", ctx.max_calls)),
        effort=str(ctx.opts.get("vlm_effort", "high")),
        timeout=int(ctx.opts.get("vlm_timeout", 110)),
        max_seconds=float(ctx.opts.get("vlm_max_seconds", 360.0)),
        enabled=bool(ctx.opts.get("use_vlm", True)),
        calls_list=ctx.calls,
        log=log,
    )
    geom, target_xy, distractor_xys, repeats, meta = compile_videorepick(
        video_frames, ctx.reset, ctx.instruction, vlm, log=log
    )
    log(f"VR compiled: repeats={repeats} target={np.round(target_xy,3).tolist()} btn={np.round(geom.button_xy,3).tolist()} n_dist={len(distractor_xys)} vlm={vlm.n_calls}")
    return VideoRepickField(ctx, geom, target_xy, distractor_xys, repeats, vlm, meta)
