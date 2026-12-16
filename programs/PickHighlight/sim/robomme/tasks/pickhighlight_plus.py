"""COMPASS2-High fine skill for RoboMME-Plus PickHighlight.

Architecture:
  1. Geometry-first perception (plus_geo + fast fixed-plane depth heightmap with h_min=0.018):
     - Separates the grey push-button (base area ~0.005 m^2, cap top ~0.033 m) from 4 cm cubes (top ~0.040 m).
     - Using h_min=0.018 completely excludes 10 mm highlight disks from geometric cube segmentation,
       falling back to full plus_geo.detect(split=True, expected_area=0.0019) whenever any blob merges.
  2. Dual-modal HighlightWatcher (RGB whiteness/change + depth elevation on unoccluded cube rings):
     - Supports simultaneous, sequential, short-duration, low-contrast, colored-highlight, and static-at-t0 cues.
     - Captures per-burst peak frames + enhanced diff image for high-effort VLM confirmation.
  3. Continuous every-step CubeTracker (constant-velocity Hungarian assignment):
     - Tracks all cubes across periodic sliding/swapping rearrangement waves.
     - Detects active rearrangement waves, arm occlusions, and close passes; maintains dense local frame buffer.
  4. Proactive High-Effort VLM verification (AnswerSheet, effort="high", timeout=110s, max_calls=8):
     - Call Site 1: Unbiased highlight-set verification on complex/similar-color scenes or uncertain evidence.
     - Call Site 2: Dense-window pre-grasp identity disambiguation after occlusion/close-pass or 2 grasp failures.
  5. Safe stage machine (field.py channel potentials + policy workspace W_k for grasps + PremiseMonitor):
     - Holds high during highlights and rearrangement waves so the front camera stays 100% unobstructed.
     - Fresh per-stage non-target Bump lists; wrong-object gripper-open safety guard; clear-spot placement.
"""
from __future__ import annotations

import os
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from field import Bump, Stage, Workspace, correction_path
from tasks import answer_sheet, evidence_check as ec, plus_geo as pg, plus_retry
from tasks.premises import BROKEN, OK, UNKNOWN, Check, Premise, PremiseMonitor, Resolution
from tasks.registry import TaskSpec
from tasks.safe_field import SafeField

SPEC = TaskSpec(
    name="PickHighlight",
    build_plus="tasks.pickhighlight_plus:build_plus",
    skill="pickhighlight",
    injector="tools.pickhighlight.inject:make",
    opts={
        "max_model_calls": 8,
        "max_model_seconds": 420.0,
        "vlm_effort": "high",
        "vlm_timeout": 110,
        "proactive_vlm_min_cubes": 8,
        "reserve_steps": 160,
    },
)

# Policy-native cube grasp prompts (pi05_baseline training vocabulary)
PROMPT_PH_NATIVE = "first press the button, then pick up all cubes that have been highlighteted with white areas on the table"
PROMPT_PICK_COLOR = {
    "red": "pick up the red cube and place it on the target, repeating this action two times, then press the button to stop",
    "green": "pick up the green cube and place it on the target, repeating this action two times, then press the button to stop",
    "blue": "pick up the blue cube and place it on the target, repeating this action three times, then press the button to stop",
}

CUBE_H_MIN = 0.018
CUBE_EXPECTED_AREA = 0.0019
CELL_M = 0.004
X_RANGE = (-0.43, 0.36)
Y_RANGE = (-0.42, 0.42)


# ---------------------------------------------------------------------------------------------------------
# Fast hybrid depth-first cube detector (plus_geo plane + robot mask + automatic plus_geo splitting)
# ---------------------------------------------------------------------------------------------------------
@dataclass
class DetCube:
    xy: np.ndarray
    top: float
    area: float
    rgb: np.ndarray
    bbox: tuple
    pixel: tuple
    colour_name: str = "unknown"


def _plane_heights(world: np.ndarray, plane) -> np.ndarray:
    """Height above table plane (a, b, c) where z_table = a*x + b*y + c."""
    if plane is None or len(plane) != 3:
        return world[:, :, 2]
    a, b, c = plane
    return world[:, :, 2] - (a * world[:, :, 0] + b * world[:, :, 1] + c)


def _fast_robot_mask_subset(world: np.ndarray, mask_cand: np.ndarray, q, eef, finger=0.04, margin=0.016) -> np.ndarray:
    """Apply plus_geo.robot_capsules only to candidate pixels (20x faster than full-image)."""
    out = np.zeros(mask_cand.shape, dtype=bool)
    ys, xs = np.where(mask_cand)
    if len(ys) == 0 or q is None:
        return out
    try:
        caps, _ = pg.robot_capsules(q, eef, finger, margin)
        pts = world[ys, xs]
        ok = np.all(np.isfinite(pts), axis=1)
        if not ok.any():
            return out
        m = pg._capsule_mask(pts[ok], caps)
        out[ys[ok], xs[ok]] = m
    except Exception:  # noqa: BLE001
        pass
    return out


def detect_cubes_fast(
    rgb: np.ndarray,
    depth: np.ndarray,
    extrinsic: np.ndarray,
    q: np.ndarray,
    eef: np.ndarray,
    finger: float,
    plane,
    btn_xy: Optional[np.ndarray],
    h_min: float = CUBE_H_MIN,
    expected_area: float = CUBE_EXPECTED_AREA,
    force_full: bool = False,
) -> tuple[list[DetCube], np.ndarray, np.ndarray, bool]:
    """Detect all non-button cubes from front RGB-D.

    Returns:
        (cubes, world_xyz, rmask_above, used_full_split)
    """
    world = pg.backproject(depth, extrinsic, pg.K_DEFAULT)
    h = _plane_heights(world, plane)
    valid = (
        np.isfinite(h)
        & (h >= h_min)
        & (h <= 0.11)
        & (world[:, :, 0] >= X_RANGE[0])
        & (world[:, :, 0] <= X_RANGE[1])
        & (world[:, :, 1] >= Y_RANGE[0])
        & (world[:, :, 1] <= Y_RANGE[1])
    )
    rmask = _fast_robot_mask_subset(world, valid, q, eef, finger=finger, margin=0.016)
    obj_pix = valid & (~rmask)

    if force_full:
        fr = pg.Frame(rgb=rgb, depth=depth, extrinsic=extrinsic, K=pg.K_DEFAULT, q=q, eef=eef, finger=finger, cam="front")
        sc = pg.detect(fr, h_min=h_min, expected_area=expected_area, split=True)
        cubes = _cubes_from_scene(sc, rgb, btn_xy)
        return cubes, world, rmask, True

    # Build full table+object seen mask & heightmap exactly like plus_geo.py (bridges oblique pixel-aliasing gaps!)
    in_roi = (
        np.isfinite(h)
        & (world[:, :, 0] >= X_RANGE[0])
        & (world[:, :, 0] <= X_RANGE[1])
        & (world[:, :, 1] >= Y_RANGE[0])
        & (world[:, :, 1] <= Y_RANGE[1])
        & (~rmask)
    )
    nx = int(round((X_RANGE[1] - X_RANGE[0]) / CELL_M))
    ny = int(round((Y_RANGE[1] - Y_RANGE[0]) / CELL_M))
    wx_all = np.nan_to_num(world[:, :, 0], nan=X_RANGE[0])
    wy_all = np.nan_to_num(world[:, :, 1], nan=Y_RANGE[0])
    ix_all = np.clip(((wx_all - X_RANGE[0]) / CELL_M).astype(int), 0, nx - 1)
    iy_all = np.clip(((wy_all - Y_RANGE[0]) / CELL_M).astype(int), 0, ny - 1)

    hmap = np.full((nx, ny), -1.0, dtype=np.float32)
    seen = np.zeros((nx, ny), dtype=bool)
    vi = np.nonzero(in_roi)
    if len(vi[0]) < 20:
        return [], world, rmask, False
    np.maximum.at(hmap, (ix_all[vi], iy_all[vi]), h[vi])
    seen[ix_all[vi], iy_all[vi]] = True

    # Bridge single-cell oblique aliasing gaps between seen cells
    k3 = np.ones((3, 3), dtype=np.float32)
    nb_n = ndimage.convolve(seen.astype(np.float32), k3, mode="constant")
    nb_s = ndimage.convolve(np.where(seen, hmap, 0.0), k3, mode="constant")
    opp = (np.roll(seen, 1, 0) & np.roll(seen, -1, 0)) | (np.roll(seen, 1, 1) & np.roll(seen, -1, 1))
    fill = (~seen) & opp & (nb_n >= 2)
    hmap[fill] = nb_s[fill] / nb_n[fill]
    seen = seen | fill

    occ = (hmap > h_min) & (hmap < 0.095)
    occ = occ | (ndimage.binary_closing(occ) & (~seen))
    lbl, ncomp = ndimage.label(occ, structure=np.ones((3, 3), dtype=int))
    if ncomp == 0:
        return [], world, rmask, False

    ys, xs = np.where(obj_pix)
    if len(ys) < 4:
        return [], world, rmask, False
    wx = world[ys, xs, 0]
    wy = world[ys, xs, 1]
    wh = h[ys, xs]
    ix = ix_all[ys, xs]
    iy = iy_all[ys, xs]
    pix_lbl = lbl[ix, iy]

    cubes: list[DetCube] = []
    need_split = False
    for c_id in range(1, ncomp + 1):
        comp_cells = np.nonzero(lbl == c_id)
        cells = len(comp_cells[0])
        area = cells * (CELL_M * CELL_M)
        if area < 0.00055:
            continue
        m = pix_lbl == c_id
        if m.sum() < 4:
            continue
        top = float(np.percentile(wh[m], 95))
        if top < 0.025 or top > 0.062:
            continue
        # Center of occupied cells (matches plus_geo footprint center, less oblique pixel bias!)
        cx = float(X_RANGE[0] + (comp_cells[0].mean() + 0.5) * CELL_M)
        cy = float(Y_RANGE[0] + (comp_cells[1].mean() + 0.5) * CELL_M)
        if btn_xy is not None and float(np.hypot(cx - btn_xy[0], cy - btn_xy[1])) < 0.048:
            continue
        if area > 0.00295:
            need_split = True
            break
        u_vals = xs[m]
        v_vals = ys[m]
        patch_rgb = rgb[v_vals, u_vals].astype(float)
        mrgb = np.median(patch_rgb, axis=0)
        cubes.append(
            DetCube(
                xy=np.array([cx, cy], dtype=float),
                top=top,
                area=area,
                rgb=mrgb,
                bbox=(int(u_vals.min()), int(v_vals.min()), int(u_vals.max()) + 1, int(v_vals.max()) + 1),
                pixel=(int(round(float(u_vals.mean()))), int(round(float(v_vals.mean())))),
                colour_name=_rough_color_name(mrgb),
            )
        )

    if need_split:
        fr = pg.Frame(rgb=rgb, depth=depth, extrinsic=extrinsic, K=pg.K_DEFAULT, q=q, eef=eef, finger=finger, cam="front")
        sc = pg.detect(fr, h_min=h_min, expected_area=expected_area, split=True)
        cubes = _cubes_from_scene(sc, rgb, btn_xy)
        return cubes, world, rmask, True

    cubes.sort(key=lambda c: (round(c.xy[0], 2), round(c.xy[1], 2)))
    return cubes, world, rmask, False


def _rough_color_name(rgb: np.ndarray) -> str:
    r, g, b = [float(x) / 255.0 for x in rgb]
    mx, mn = max(r, g, b), min(r, g, b)
    if mx - mn < 0.12:
        return "grey"
    if r >= g and r >= b:
        return "red" if g < 0.55 * r else "orange"
    if g >= r and g >= b:
        return "green"
    return "blue"


def _cubes_from_scene(sc, rgb: np.ndarray, btn_xy: Optional[np.ndarray]) -> list[DetCube]:
    cubes = []
    for o in sc.objects:
        if o.kind not in ("object", "large"):
            continue
        xy = np.asarray(o.xy, dtype=float)
        if btn_xy is not None and float(np.linalg.norm(xy - btn_xy)) < 0.048:
            continue
        if o.top < 0.023 or o.top > 0.095 or o.area < 0.00035 or o.area > 0.0065:
            continue
        u0, v0, u1, v1 = [int(x) for x in o.bbox]
        patch = rgb[max(0, v0):min(rgb.shape[0], v1), max(0, u0):min(rgb.shape[1], u1)]
        mrgb = np.median(patch.reshape(-1, 3), axis=0) if patch.size else np.array([128.0, 128.0, 128.0])
        cname = o.colour["name"] if isinstance(o.colour, dict) else str(o.colour)
        cubes.append(
            DetCube(
                xy=xy,
                top=float(o.top),
                area=float(o.area),
                rgb=mrgb,
                bbox=(u0, v0, u1, v1),
                pixel=(int(o.pixel[0]), int(o.pixel[1])),
                colour_name=cname,
            )
        )
    cubes.sort(key=lambda c: (round(c.xy[0], 2), round(c.xy[1], 2)))
    return cubes


def detect_button_and_init(o_dict: dict) -> tuple[np.ndarray, float, object, list[DetCube], dict]:
    """Identify push-button (xy, top), table plane, and initial cubes from reset observation (front + wrist)."""
    rgb = np.asarray(o_dict["rgb"], dtype=np.uint8)
    depth = np.asarray(o_dict["depth"], dtype=float)
    ext = np.asarray(o_dict["extrinsic"], dtype=float)
    q = np.asarray(o_dict["joints"], dtype=float)
    eef = np.asarray(o_dict["eef"], dtype=float) if o_dict.get("eef") is not None else None
    finger = float(o_dict.get("finger", 0.04) or 0.04)

    fr0 = pg.Frame(rgb=rgb, depth=depth, extrinsic=ext, K=pg.K_DEFAULT, q=q, eef=eef, finger=finger, cam="front", step=0)
    sc_low = pg.detect(fr0, h_min=0.006)
    sc_hi = pg.detect(fr0, h_min=CUBE_H_MIN, expected_area=CUBE_EXPECTED_AREA, split=True)
    plane = getattr(sc_low, "plane", None)

    # Wrist frame if available
    sc_w = None
    if o_dict.get("wrist") is not None and o_dict.get("wrist_depth") is not None and o_dict.get("wrist_extrinsic") is not None:
        fr_w = pg.Frame(
            rgb=np.asarray(o_dict["wrist"], dtype=np.uint8),
            depth=np.asarray(o_dict["wrist_depth"], dtype=float),
            extrinsic=np.asarray(o_dict["wrist_extrinsic"], dtype=float),
            K=o_dict.get("wrist_K") if o_dict.get("wrist_K") is not None else pg.K_DEFAULT,
            q=q,
            eef=eef,
            finger=finger,
            cam="wrist",
            step=0,
        )
        sc_w = pg.detect(fr_w, h_min=CUBE_H_MIN, expected_area=CUBE_EXPECTED_AREA, split=True)

    # Identify button from sc_low: base area ~0.0048-0.0055 m^2 (> 1.6x cube area) & top ~0.030-0.037m
    btn_xy = np.array([-0.20, 0.0], dtype=float)
    btn_top = 0.033
    btn_method = "fallback_default"
    objs_low = [ob for ob in sc_low.objects if ob.kind in ("object", "large")]
    if objs_low:
        areas = [ob.area for ob in objs_low]
        med_area = float(np.median(areas))
        # Candidate scoring: large base area + lower top (~0.033 vs cube 0.040) + achromatic/grey
        best_b, best_s = None, -1e9
        for ob in objs_low:
            s = 0.0
            if ob.area >= 0.0032:
                s += 5.0
            elif ob.area >= 1.5 * med_area:
                s += 3.0
            if 0.025 <= ob.top <= 0.037:
                s += 2.0
            col = ob.colour if isinstance(ob.colour, dict) else {}
            if col.get("achromatic") or col.get("name") in ("grey", "white"):
                s += 1.5
            s += ob.area * 200.0
            if s > best_s:
                best_s, best_b = s, ob
        if best_b is not None and (best_b.area >= 0.0028 or best_s >= 4.0):
            btn_xy = np.asarray(best_b.xy, dtype=float)
            btn_top = float(best_b.top)
            btn_method = "geo_base"

            # Refine button center using h_min=0.018 cap detection (front + wrist)
            cap_cands = []
            for ob in sc_hi.objects:
                if float(np.linalg.norm(np.asarray(ob.xy) - btn_xy)) < 0.055:
                    # Front view has small ~4mm +x bias on cap; shift slightly toward -x
                    cap_cands.append(np.asarray(ob.xy, dtype=float) + np.array([-0.004, 0.0]))
                    btn_top = float(ob.top)
                    break
            if sc_w is not None and sc_w.objects:
                cw = min(sc_w.objects, key=lambda ob: float(np.linalg.norm(np.asarray(ob.xy) - btn_xy)))
                if float(np.linalg.norm(np.asarray(cw.xy) - btn_xy)) < 0.055:
                    cap_cands.append(np.asarray(cw.xy, dtype=float))
                    btn_method = "geo_cap_front_wrist"
            if cap_cands:
                btn_xy = np.mean(cap_cands, axis=0)

    cubes = _cubes_from_scene(sc_hi, rgb, btn_xy)
    # Cross-check wrist count
    wrist_n = None
    if sc_w is not None:
        wrist_cubes = [ob for ob in sc_w.objects if float(np.linalg.norm(np.asarray(ob.xy) - btn_xy)) >= 0.048]
        wrist_n = len(wrist_cubes)
    info = {
        "btn_xy": btn_xy.round(4).tolist(),
        "btn_top": round(btn_top, 4),
        "btn_method": btn_method,
        "front_cubes": len(cubes),
        "wrist_cubes": wrist_n,
        "warnings": list(sc_hi.warnings or []),
    }
    return btn_xy, btn_top, plane, cubes, info


# ---------------------------------------------------------------------------------------------------------
# Continuous Multi-Object Cube Tracker + Dual-Modal Highlight Watcher
# ---------------------------------------------------------------------------------------------------------
@dataclass
class CubeTrack:
    tid: int
    xy: np.ndarray
    vel: np.ndarray
    rgb: np.ndarray
    top: float
    bbox: tuple
    pixel: tuple
    colour_name: str
    highlighted: bool = False
    picked: bool = False
    miss: int = 0
    miss_occluded: int = 0
    ambiguous: bool = False
    ambiguity_reason: str = ""
    ambiguity_window_start: int = -1
    moving_now: bool = False
    moving_streak: int = 0
    last_disp: float = 0.0
    # Highlight evidence accumulators
    hl_max_rgb: float = 0.0
    hl_max_dep: float = 0.0
    hl_max_comb: float = 0.0
    hl_active_frames: int = 0
    hl_first_t: int = -1
    hl_last_t: int = -1
    hl_now: float = 0.0
    history: deque = field(default_factory=lambda: deque(maxlen=80))


class CubeTrackerAndHL:
    """Tracks every cube every step and accumulates dual-modal (RGB + Depth) highlight evidence."""

    def __init__(self, reset_dict: dict, btn_xy: np.ndarray, btn_top: float, plane, init_cubes: list[DetCube]):
        self.btn_xy = np.asarray(btn_xy, dtype=float)
        self.btn_top = float(btn_top)
        self.plane = plane
        self.rgb0 = np.asarray(reset_dict["rgb"], dtype=np.uint8).copy()
        self.rgb0_f = self.rgb0.astype(np.float32)
        self.ext0 = np.asarray(reset_dict["extrinsic"], dtype=float).copy()
        self.world0 = pg.backproject(np.asarray(reset_dict["depth"], dtype=float), self.ext0, pg.K_DEFAULT)
        self.h0 = _plane_heights(self.world0, plane)
        self.table_mask0 = np.isfinite(self.h0) & (self.h0 < 0.008)

        self.tracks: dict[int, CubeTrack] = {}
        for idx, c in enumerate(init_cubes, start=1):
            tr = CubeTrack(
                tid=idx,
                xy=c.xy.copy(),
                vel=np.zeros(2, dtype=float),
                rgb=c.rgb.copy(),
                top=c.top,
                bbox=c.bbox,
                pixel=c.pixel,
                colour_name=c.colour_name,
            )
            tr.history.append((0, c.xy.copy()))
            self.tracks[idx] = tr

        self.step = 0
        self.scene_moving = False
        self.quiet_steps = 0
        self.n_moving_cubes = 0
        self.max_cube_disp = 0.0
        self.n_merges = 0
        self.n_splits_used = 0
        self.held_tid: Optional[int] = None

        # Highlight state
        self.hl_seen_any = False
        self.hl_active_now = False
        self.hl_quiet_steps = 0
        self.hl_bursts: list[dict] = []  # [{"start_t", "end_t", "peak_t", "peak_sum", "peak_rgb", "tids"}]
        self._cur_burst: Optional[dict] = None
        self.hl_locked = False
        self.hl_static_fallback_used = False

        # Dense local frame ring buffer for VLM occlusion/swap disambiguation
        self.frame_buf: deque = deque(maxlen=180)
        self.frame_buf.append((0, self.rgb0.copy(), {tid: tr.xy.copy() for tid, tr in self.tracks.items()}))
        self.last_rgb = self.rgb0.copy()
        self.last_dets: list[DetCube] = list(init_cubes)

        # Precompute ring offsets (in world meters)
        r_in, r_out = 0.024, 0.045
        xs = np.linspace(-r_out, r_out, 27)
        ys = np.linspace(-r_out, r_out, 27)
        gx, gy = np.meshgrid(xs, ys)
        rr = np.hypot(gx, gy)
        m = (rr >= r_in) & (rr <= r_out)
        self._ring_offsets = np.stack([gx[m], gy[m]], axis=1)  # (M, 2)

    def _project_ring(self, xy: np.ndarray, extrinsic: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pts = np.empty((len(self._ring_offsets), 4), dtype=float)
        pts[:, 0] = xy[0] + self._ring_offsets[:, 0]
        pts[:, 1] = xy[1] + self._ring_offsets[:, 1]
        pts[:, 2] = 0.002
        pts[:, 3] = 1.0
        cam = (extrinsic @ pts.T).T
        z = np.maximum(cam[:, 2], 1e-6)
        u = np.round(pg.K_DEFAULT[0, 0] * cam[:, 0] / z + pg.K_DEFAULT[0, 2]).astype(int)
        v = np.round(pg.K_DEFAULT[1, 1] * cam[:, 1] / z + pg.K_DEFAULT[1, 2]).astype(int)
        ok = (u >= 0) & (u < 256) & (v >= 0) & (v < 256)
        if not ok.any():
            return np.zeros(0, dtype=int), np.zeros(0, dtype=int)
        uv = np.unique(np.stack([v[ok], u[ok]], axis=1), axis=0)
        return uv[:, 0], uv[:, 1]

    def update_from_obs(self, step: int, rgb: np.ndarray, depth: np.ndarray, extrinsic: np.ndarray,
                        q: np.ndarray, eef: np.ndarray, finger: float, watch_hl: bool = True):
        """Update tracker and highlight evidence for one live step."""
        self.step = int(step)
        self.last_rgb = rgb
        dets, world, rmask_above, used_split = detect_cubes_fast(
            rgb, depth, extrinsic, q, eef, finger, self.plane, self.btn_xy
        )
        if used_split:
            self.n_splits_used += 1
        self.last_dets = dets
        eef_xy = np.asarray(eef[:2], dtype=float) if eef is not None else np.array([99.0, 99.0])
        eef_z = float(eef[2]) if eef is not None and len(eef) >= 3 else 0.5

        # 1. Track matching (constant-velocity Hungarian assignment)
        active_tids = [tid for tid in sorted(self.tracks) if tid != self.held_tid]
        # Filter out detections that are clearly the held cube right at TCP
        usable_dets = []
        for d in dets:
            if self.held_tid is not None and eef_z < 0.08 and float(np.linalg.norm(d.xy - eef_xy)) < 0.045:
                continue
            usable_dets.append(d)

        preds = {}
        for tid in active_tids:
            tr = self.tracks[tid]
            damp = 0.7 if tr.miss == 0 else (0.4 if tr.miss <= 4 else 0.0)
            preds[tid] = tr.xy + damp * tr.vel

        matched_tids = set()
        moving_tids = []
        max_disp = 0.0

        def _apply_match(tid: int, d: DetCube, dist_real: float):
            nonlocal max_disp
            tr = self.tracks[tid]
            disp = float(np.linalg.norm(d.xy - tr.xy))
            near_ee = float(np.linalg.norm(d.xy - eef_xy)) < (0.11 if eef_z < 0.22 else 0.05)
            # Check if robot mask overlaps cube bbox margin (arm edge clipping causes 4-8mm centroid jitter!)
            u0, v0, u1, v1 = d.bbox
            arm_clipped = bool(
                rmask_above[max(0, v0 - 6):min(256, v1 + 6), max(0, u0 - 6):min(256, u1 + 6)].any()
            )
            if arm_clipped and disp < 0.015:
                # Keep stable pre-clip centroid so arm passing overhead does not shake target xy!
                tr.vel *= 0.5
                tr.last_disp = 0.0
                tr.moving_streak = 0
                tr.moving_now = False
            else:
                new_vel = (d.xy - tr.xy) / max(1, tr.miss + 1)
                tr.vel = 0.55 * new_vel + 0.45 * tr.vel
                tr.xy = d.xy.copy()
                tr.top = 0.7 * tr.top + 0.3 * d.top
                tr.bbox = d.bbox
                tr.pixel = d.pixel
                disp3 = disp if len(tr.history) < 3 else float(np.linalg.norm(d.xy - tr.history[-3][1]))
                disp5 = disp3 if len(tr.history) < 5 else float(np.linalg.norm(d.xy - tr.history[-5][1]))
                tr.last_disp = disp
                if (not near_ee) and (disp > 0.0032 or disp3 > 0.0095):
                    tr.moving_streak += 1
                else:
                    tr.moving_streak = 0
                # Sustained real motion: >= 2 consecutive moving frames (disp3 >= 9.5mm) OR >= 15mm over 5 steps
                tr.moving_now = (not near_ee) and ((tr.moving_streak >= 2 and disp3 > 0.0095) or disp5 > 0.015)
                if tr.moving_now:
                    moving_tids.append(tid)
                    max_disp = max(max_disp, disp)
            if tr.highlighted and not tr.picked and tr.miss_occluded >= 8 and dist_real > 0.035:
                tr.ambiguous = True
                tr.ambiguity_reason = f"reacquired after {tr.miss_occluded}st occlusion (jump={dist_real:.3f}m)"
                self.n_merges += 1
            tr.miss = 0
            tr.miss_occluded = 0
            tr.history.append((self.step, tr.xy.copy()))
            matched_tids.add(tid)

        if active_tids and usable_dets:
            matched_det_idxs = set()
            # Stage 1: Visible tracks (miss <= 2) match with tight gate (0.028m) first so occluded tracks NEVER steal them!
            vis_tids = [tid for tid in active_tids if self.tracks[tid].miss <= 2]
            if vis_tids:
                cost1 = np.full((len(vis_tids), len(usable_dets)), 10.0, dtype=float)
                for i, tid in enumerate(vis_tids):
                    p_pred = preds[tid]
                    for j, d in enumerate(usable_dets):
                        dist = float(np.linalg.norm(p_pred - d.xy))
                        if dist <= 0.032:
                            cdiff = float(np.linalg.norm(self.tracks[tid].rgb - d.rgb)) / 442.0
                            cost1[i, j] = dist + 0.002 * cdiff
                ri, ci = linear_sum_assignment(cost1)
                for r, c_idx in zip(ri, ci):
                    tid = vis_tids[r]
                    d = usable_dets[c_idx]
                    dist_real = float(np.linalg.norm(preds[tid] - d.xy))
                    if dist_real <= 0.028:
                        _apply_match(tid, d, dist_real)
                        matched_det_idxs.add(c_idx)

            # Stage 2: Unmatched tracks match ONLY against leftover unclaimed detections!
            rem_tids = [tid for tid in active_tids if tid not in matched_tids]
            rem_dets = [j for j in range(len(usable_dets)) if j not in matched_det_idxs]
            if rem_tids and rem_dets:
                cost2 = np.full((len(rem_tids), len(rem_dets)), 10.0, dtype=float)
                for i, tid in enumerate(rem_tids):
                    tr = self.tracks[tid]
                    p_pred = preds[tid]
                    # Keep gate tighter for stationary cube under gripper so it waits for reveal
                    under_ee = float(np.linalg.norm(tr.xy - eef_xy)) < 0.085
                    gate = 0.045 if (under_ee and not self.scene_moving) else min(0.11, 0.035 + 0.006 * min(tr.miss, 12))
                    for jj, j in enumerate(rem_dets):
                        dist = float(np.linalg.norm(p_pred - usable_dets[j].xy))
                        if dist <= gate:
                            cdiff = float(np.linalg.norm(tr.rgb - usable_dets[j].rgb)) / 442.0
                            cost2[i, jj] = dist + 0.002 * cdiff
                ri2, ci2 = linear_sum_assignment(cost2)
                for r, c_pos in zip(ri2, ci2):
                    if cost2[r, c_pos] < 5.0:
                        tid = rem_tids[r]
                        d = usable_dets[rem_dets[c_pos]]
                        dist_real = float(np.linalg.norm(preds[tid] - d.xy))
                        _apply_match(tid, d, dist_real)

        # Unmatched tracks
        for tid in active_tids:
            if tid not in matched_tids:
                tr = self.tracks[tid]
                tr.miss += 1
                tr.moving_now = False
                tr.moving_streak = 0
                # Check if projected track position is covered by robot mask or low gripper
                uv = pg.project(np.array([[tr.xy[0], tr.xy[1], 0.03]]), extrinsic, pg.K_DEFAULT)[0]
                u_i, v_i = int(round(uv[0])), int(round(uv[1]))
                near_ee = float(np.linalg.norm(tr.xy - eef_xy)) < 0.085
                arm_cov = False
                if 0 <= u_i < 256 and 0 <= v_i < 256:
                    patch_r = rmask_above[max(0, v_i - 6):min(256, v_i + 7), max(0, u_i - 6):min(256, u_i + 7)]
                    arm_cov = bool(patch_r.any())
                if near_ee or arm_cov:
                    if tr.miss_occluded == 0:
                        tr.ambiguity_window_start = max(0, self.step - 6)
                    tr.miss_occluded += 1
                # Slowly decay velocity when unseen
                tr.vel *= 0.6

        # Update held cube position with TCP
        if self.held_tid is not None and self.held_tid in self.tracks:
            htr = self.tracks[self.held_tid]
            htr.xy = eef_xy.copy()
            htr.vel = np.zeros(2, dtype=float)
            htr.miss = 0
            htr.moving_now = False

        # Close-pass check between moving highlighted tracks and non-highlighted tracks
        if moving_tids:
            hl_active = [tid for tid in active_tids if self.tracks[tid].highlighted and not self.tracks[tid].picked]
            non_hl = [tid for tid in active_tids if not self.tracks[tid].highlighted]
            for htid in hl_active:
                htr = self.tracks[htid]
                for ntid in non_hl:
                    ntr = self.tracks[ntid]
                    if htr.moving_now or ntr.moving_now:
                        d_pair = float(np.linalg.norm(htr.xy - ntr.xy))
                        if d_pair < 0.036 or (d_pair < 0.048 and (htr.miss > 0 or ntr.miss > 0)):
                            htr.ambiguous = True
                            htr.ambiguity_reason = f"close_pass {d_pair:.3f}m with cube {ntid} at step {self.step}"
                            if htr.ambiguity_window_start < 0:
                                htr.ambiguity_window_start = max(0, self.step - 12)
                            self.n_merges += 1

        self.n_moving_cubes = len(moving_tids)
        self.max_cube_disp = max_disp
        self.scene_moving = (self.n_moving_cubes >= 2) or (self.n_moving_cubes == 1 and max_disp > 0.006)
        if self.scene_moving:
            self.quiet_steps = 0
        else:
            self.quiet_steps += 1

        # Store dense frame buffer (keep every frame in last 90 steps)
        self.frame_buf.append((self.step, rgb.copy(), {tid: tr.xy.copy() for tid, tr in self.tracks.items()}))

        # 2. Dual-modal Highlight Watcher (ONLY before highlights are locked, and never during active cube motion!)
        if watch_hl and (not self.hl_locked) and (self.step <= 240) and (not self.scene_moving or not self.hl_seen_any):
            self._update_highlights(rgb, world, extrinsic, q, eef, finger)

    def _update_highlights(self, rgb: np.ndarray, world: np.ndarray, extrinsic: np.ndarray,
                           q: np.ndarray, eef: np.ndarray, finger: float):
        rgb_f = rgb.astype(np.float32)
        h_t = _plane_heights(world, self.plane)
        # Robot mask on whole frame only when watching highlights (check pixels above table or bright)
        # Fast robot mask: project robot capsules onto pixels with height > 0.004 or bright delta
        d_rgb = rgb_f - self.rgb0_f
        l2 = np.linalg.norm(d_rgb, axis=-1)
        mean_rgb = rgb_f.mean(axis=-1)
        mean0 = self.rgb0_f.mean(axis=-1)
        chroma = rgb_f.max(axis=-1) - rgb_f.min(axis=-1)

        hl_rgb_raw = ((l2 > 28.0) | (mean_rgb - mean0 > 16.0)) & (((mean_rgb > 165.0) & (chroma < 55.0)) | (l2 > 55.0)) & (h_t < 0.020)
        hl_dep_raw = np.isfinite(h_t) & np.isfinite(self.h0) & ((h_t - self.h0) > 0.0045) & ((h_t - self.h0) < 0.0175) & (h_t < 0.019)
        cand_mask = hl_rgb_raw | hl_dep_raw
        rmask_hl = _fast_robot_mask_subset(world, cand_mask, q, eef, finger=finger, margin=0.022)

        hl_rgb = hl_rgb_raw & (~rmask_hl)
        hl_dep = hl_dep_raw & (~rmask_hl)
        cur_table = np.isfinite(h_t) & (h_t < 0.020)

        any_active = False
        burst_sum = 0.0
        burst_tids = []

        for tid, tr in self.tracks.items():
            if tr.miss > 3:
                tr.hl_now = 0.0
                continue
            vs, us = self._project_ring(tr.xy, extrinsic)
            if len(vs) == 0:
                tr.hl_now = 0.0
                continue
            # Keep pixels that are table (not covered by another cube) and not robot
            vis = self.table_mask0[vs, us] & cur_table[vs, us] & (~rmask_hl[vs, us])
            if int(vis.sum()) < 8:
                tr.hl_now = 0.0
                continue
            v_vis, u_vis = vs[vis], us[vis]
            s_rgb = float(hl_rgb[v_vis, u_vis].mean())
            s_dep = float(hl_dep[v_vis, u_vis].mean())
            s_comb = max(0.5 * s_rgb + 0.5 * s_dep, 0.85 * s_rgb, 0.85 * s_dep)
            tr.hl_now = s_comb
            if s_rgb > tr.hl_max_rgb:
                tr.hl_max_rgb = s_rgb
            if s_dep > tr.hl_max_dep:
                tr.hl_max_dep = s_dep
            if s_comb > tr.hl_max_comb:
                tr.hl_max_comb = s_comb
            if s_comb > 0.28:
                tr.hl_active_frames += 1
                if tr.hl_first_t < 0:
                    tr.hl_first_t = self.step
                tr.hl_last_t = self.step
                any_active = True
                burst_sum += s_comb
                burst_tids.append(tid)
                # Never mutate locked targets after WAIT_HIGHLIGHT

        self.hl_active_now = any_active
        if any_active:
            self.hl_seen_any = True
            self.hl_quiet_steps = 0
            if self._cur_burst is None:
                self._cur_burst = {
                    "start_t": self.step,
                    "end_t": self.step,
                    "peak_t": self.step,
                    "peak_sum": burst_sum,
                    "peak_rgb": rgb.copy(),
                    "tids": set(burst_tids),
                }
            else:
                self._cur_burst["end_t"] = self.step
                self._cur_burst["tids"] |= set(burst_tids)
                if burst_sum > self._cur_burst["peak_sum"]:
                    self._cur_burst["peak_sum"] = burst_sum
                    self._cur_burst["peak_t"] = self.step
                    self._cur_burst["peak_rgb"] = rgb.copy()
        else:
            if self.hl_seen_any:
                self.hl_quiet_steps += 1
            if self._cur_burst is not None and self.hl_quiet_steps >= 2:
                self._cur_burst["tids"] = sorted(self._cur_burst["tids"])
                self.hl_bursts.append(self._cur_burst)
                self._cur_burst = None

    def check_static_t0_highlights(self) -> list[int]:
        """Fallback if highlights were already ON at t=0 (zero temporal delta)."""
        mean0 = self.rgb0_f.mean(axis=-1)
        chroma0 = self.rgb0_f.max(axis=-1) - self.rgb0_f.min(axis=-1)
        white0 = (mean0 > 205.0) & (chroma0 < 28.0) & self.table_mask0
        hits = []
        for tid, tr in self.tracks.items():
            vs, us = self._project_ring(tr.xy, self.ext0)
            vis = self.table_mask0[vs, us]
            if int(vis.sum()) >= 8:
                sc = float(white0[vs[vis], us[vis]].mean())
                if sc > 0.30:
                    hits.append(tid)
                    tr.hl_max_comb = max(tr.hl_max_comb, sc)
        if hits:
            self.hl_static_fallback_used = True
        return hits

    def evaluate_highlights(self) -> tuple[list[int], ec.Evidence, dict]:
        """Compute highlight candidates + Evidence self-check."""
        if self._cur_burst is not None:
            b = dict(self._cur_burst)
            b["tids"] = sorted(b["tids"])
            self.hl_bursts.append(b)
            self._cur_burst = None

        pos_comb = [
            tid for tid, tr in sorted(self.tracks.items())
            if tr.hl_max_comb > 0.30 and (tr.hl_active_frames >= 2 or tr.hl_max_comb > 0.45)
        ]
        pos_rgb = [
            tid for tid, tr in sorted(self.tracks.items())
            if tr.hl_max_rgb > 0.28 and (tr.hl_active_frames >= 2 or tr.hl_max_rgb > 0.45)
        ]
        pos_dep = [
            tid for tid, tr in sorted(self.tracks.items())
            if tr.hl_max_dep > 0.28 and (tr.hl_active_frames >= 2 or tr.hl_max_dep > 0.45)
        ]

        if not pos_comb:
            static_hits = self.check_static_t0_highlights()
            if static_hits:
                pos_comb = static_hits

        pos_scores = [self.tracks[t].hl_max_comb for t in pos_comb]
        neg_scores = [tr.hl_max_comb for tid, tr in self.tracks.items() if tid not in pos_comb]
        pos_min = min(pos_scores) if pos_scores else 0.0
        neg_max = max(neg_scores) if neg_scores else 0.0
        margin = pos_min - neg_max

        checks = [
            ec.count_plausible(len(pos_comb), lo=1, hi=max(1, len(self.tracks)), what="highlighted_cubes"),
        ]
        if set(pos_rgb) != set(pos_dep):
            checks.append((False, [f"rgb/depth highlight mismatch: rgb={pos_rgb} vs dep={pos_dep}"]))
        if margin < 0.25:
            checks.append((False, [f"low highlight margin: pos_min={pos_min:.3f} neg_max={neg_max:.3f} (margin={margin:.3f})"]))
        if self.hl_static_fallback_used:
            checks.append((False, ["used static-at-t0 highlight fallback"]))

        ev = ec.Evidence(pos_comb, *checks)
        summary = {
            "pos_comb": pos_comb,
            "pos_rgb": pos_rgb,
            "pos_dep": pos_dep,
            "pos_min": round(pos_min, 3),
            "neg_max": round(neg_max, 3),
            "margin": round(margin, 3),
            "n_bursts": len(self.hl_bursts),
            "n_cubes": len(self.tracks),
            "ev_ok": ev.ok,
            "ev_reasons": list(ev.reasons),
        }
        return pos_comb, ev, summary

    def similar_colors(self) -> bool:
        """True if cubes share similar colors (low RGB std across cubes -> cannot distinguish by color)."""
        if len(self.tracks) < 3:
            return False
        rgbs = np.array([tr.rgb for tr in self.tracks.values()], dtype=float)
        return float(np.mean(np.std(rgbs, axis=0))) < 42.0

    def health_dict(self) -> dict:
        return {
            "started": True,
            "n_merges": self.n_merges,
            "tracks": {tid: {"miss": tr.miss, "ambiguous": tr.ambiguous} for tid, tr in self.tracks.items()},
        }


# ---------------------------------------------------------------------------------------------------------
# High-Effort VLM Verification (AnswerSheet, unbiased prompts, dense event windows)
# ---------------------------------------------------------------------------------------------------------
def _tracks_to_candidates(tracks: dict[int, CubeTrack], extrinsic: np.ndarray) -> list[pg.GeoObject]:
    """Convert tracked cubes to lightweight GeoObjects for AnswerSheet numbering."""
    cands = []
    for tid in sorted(tracks):
        tr = tracks[tid]
        uv = pg.project(np.array([[tr.xy[0], tr.xy[1], 0.025]]), extrinsic, pg.K_DEFAULT)[0]
        u, v = int(np.clip(round(uv[0]), 6, 249)), int(np.clip(round(uv[1]), 6, 249))
        bbox = [max(0, u - 8), max(0, v - 8), min(255, u + 8), min(255, v + 8)]
        cands.append(
            pg.GeoObject(
                id=tid,
                xy=tr.xy.tolist(),
                top=tr.top,
                area=0.0019,
                length=0.04,
                width=0.04,
                yaw=0.0,
                shape="box",
                kind="object",
                n_cells=100,
                pixel=[u, v],
                bbox=bbox,
                n_pixels=100,
                colour={"name": tr.colour_name, "rgb": tr.rgb.astype(int).tolist(), "h": 0, "s": 0, "v": 0, "achromatic": False},
            )
        )
    return cands


class PickHighlightVLM:
    """Proactive high-effort VLM verifier for highlight confirmation and post-occlusion identity tracking."""

    def __init__(self, out_dir: Path, log, max_calls: int = 8, max_seconds: float = 420.0,
                 effort: str = "high", timeout: int = 110):
        self.log = log
        self.sheet = answer_sheet.AnswerSheet(
            model=os.environ.get("COMPILE_MODEL", "gpt-6.1-sol"),
            effort=effort,
            max_calls=max_calls,
            max_seconds=max_seconds,
            timeout=timeout,
            retries=1,
            cache_dir=out_dir / "vlm_cache",
            log=log,
        )
        self.events: list[dict] = []

    def verify_highlights(self, tracker: CubeTrackerAndHL, pos_comb: list[int], ev: ec.Evidence, margin: float = 0.0) -> tuple[list[int], dict]:
        """Unbiased high-effort VLM identification of all highlighted cubes."""
        # Use t=0 candidate positions (since highlights occur while cubes are at t=0 positions, or show per-burst frames)
        t0_tracks = {}
        for tid, tr in tracker.tracks.items():
            # Use position at start of first highlight burst (or t=0)
            p0 = tr.history[0][1] if tr.history else tr.xy
            t0_tracks[tid] = CubeTrack(
                tid=tid, xy=p0.copy(), vel=np.zeros(2), rgb=tr.rgb, top=tr.top,
                bbox=tr.bbox, pixel=tr.pixel, colour_name=tr.colour_name
            )
        cands = _tracks_to_candidates(t0_tracks, tracker.ext0)

        # Build key frames: every distinct highlight burst + enhanced diff image!
        keys = []
        if tracker.hl_bursts:
            if len(tracker.hl_bursts) <= 2:
                for bi, b in enumerate(tracker.hl_bursts):
                    pk_rgb = b["peak_rgb"]
                    keys.append((f"highlight_burst_{bi + 1}_t{b['peak_t']}", pk_rgb))
                    diff_vis = np.clip((pk_rgb.astype(np.float32) - tracker.rgb0_f) * 2.5 + 128.0, 0, 255).astype(np.uint8)
                    keys.append((f"diff_burst_{bi + 1}_vs_t0", diff_vis))
            else:
                # Composite all sequential highlight bursts into one clean union frame + diff frame
                best_l2 = np.zeros(tracker.rgb0.shape[:2], dtype=np.float32)
                comp_rgb = tracker.rgb0.copy()
                for b in tracker.hl_bursts:
                    pk = b["peak_rgb"]
                    l2 = np.linalg.norm(pk.astype(np.float32) - tracker.rgb0_f, axis=-1)
                    take = l2 > best_l2
                    best_l2 = np.where(take, l2, best_l2)
                    comp_rgb[take] = pk[take]
                diff_vis = np.clip((comp_rgb.astype(np.float32) - tracker.rgb0_f) * 2.5 + 128.0, 0, 255).astype(np.uint8)
                keys.append((f"all_{len(tracker.hl_bursts)}_highlight_bursts_union", comp_rgb))
                keys.append((f"diff_all_{len(tracker.hl_bursts)}_bursts_vs_t0", diff_vis))
        else:
            # No temporal burst detected (e.g., static-at-t0 or turn-off-after-t0) -> show early frames + abs diff!
            buf_map = {s: im for s, im, _ in tracker.frame_buf}
            for ts_pick in (10, 20, 40):
                if ts_pick in buf_map:
                    keys.append((f"early_t{ts_pick}", buf_map[ts_pick]))
            if tracker.frame_buf:
                last_t, last_im, _ = tracker.frame_buf[-1]
                abs_diff = np.clip(np.abs(last_im.astype(np.float32) - tracker.rgb0_f) * 3.0, 0, 255).astype(np.uint8)
                keys.append((f"abs_diff_t{last_t}_vs_t0", abs_diff))

        # Note: cubes haven't moved during simultaneous highlights at t=10..54, so mark_keys=True on burst frames
        # helps the VLM directly read the exact candidate IDs sitting inside each white ring!
        # If multiple bursts occurred after motion, use mark_keys=False.
        moved_before_hl = any(b["peak_t"] > 60 for b in tracker.hl_bursts)
        question = (
            "Look at the numbered cube candidates on the table (the grey push-button is NOT numbered). "
            "Compare the baseline frame (t=0) against the highlight frame(s) and difference image(s). "
            "Some cubes have a bright white (or colored) circular highlight disk underneath their base on the table. "
            "Note: highlight disks may appear in the highlight frames OR may already be visible in the baseline frame (t=0) and disappear later. "
            "Carefully inspect EVERY numbered cube — including cubes near the edges or partially behind another cube — "
            "and return the complete list of ALL numbered cube IDs that were highlighted at any point. "
            "Do NOT include unhighlighted cubes."
        )
        ans = self.sheet.ask(
            question=question,
            candidates=cands,
            current=tracker.rgb0,
            keys=keys,
            hint=None,  # Unbiased! Do not anchor VLM on detector guess.
            n_answers=None,
            mark_keys=(not moved_before_hl),
            tag="verify_highlights",
        )
        rec = {
            "kind": "verify_highlights",
            "ok": ans.ok,
            "vlm_ids": list(ans.ids),
            "det_ids": list(pos_comb),
            "confidence": ans.confidence,
            "latency": round(ans.latency, 1),
            "reason": ans.reason[:200],
        }
        self.events.append(rec)
        if not ans.ok or not ans.ids:
            if self.log:
                self.log(f"  vlm highlight verify failed/empty ({ans.reason}); keeping detector={pos_comb}")
            return pos_comb, rec

        # Smart evidence fusion between high-effort VLM and dual-modal RGB+Depth detector
        vlm_set = set(ans.ids)
        det_set = set(pos_comb)
        if vlm_set == det_set:
            if self.log:
                self.log(f"  vlm highlight verify UNANIMOUS: {sorted(vlm_set)} ({ans.latency:.1f}s)")
            return sorted(vlm_set), rec

        # Reconcile any discrepancy per cube
        fused = set()
        all_ids = sorted(vlm_set | det_set)
        for tid in all_ids:
            tr = tracker.tracks.get(tid)
            if tr is None:
                continue
            in_vlm = tid in vlm_set
            in_det = tid in det_set
            if in_vlm and in_det:
                fused.add(tid)
            elif in_vlm and not in_det:
                # Trust VLM addition if detector was uncertain/static OR cube shows real depth/RGB highlight signal.
                # Do NOT let RGB-only VLM hallucinate a false cube on white/dim tables when depth+RGB saw 0 ring
                # and the bimodal split margin was crisp (ev.ok and ev.margin >= 0.35).
                if (
                    (not ev.ok)
                    or (not tracker.hl_bursts)
                    or (tr.hl_max_dep >= 0.14)
                    or (tr.hl_max_rgb >= 0.22)
                    or (ans.confidence == "high" and margin < 0.35)
                ):
                    fused.add(tid)
            elif in_det and not in_vlm:
                # Depth ring (>=0.50 over >=5 frames) is physically unmistakable even on white/dim tables where RGB fails.
                # RGB-only glare (low depth) defers to VLM.
                if (
                    (tr.hl_max_dep >= 0.50 and tr.hl_active_frames >= 5)
                    or (tr.hl_max_rgb >= 0.55 and tr.hl_max_dep >= 0.30 and tr.hl_active_frames >= 5)
                ):
                    fused.add(tid)
        if not fused:
            fused = vlm_set if vlm_set else det_set
        res = sorted(fused)
        if self.log:
            self.log(f"  vlm highlight verify FUSED: det={sorted(det_set)} vlm={sorted(vlm_set)} -> {res} ({ans.latency:.1f}s)")
        return res, rec

    def disambiguate_target(self, tracker: CubeTrackerAndHL, target_tid: int, extrinsic: np.ndarray, why: str) -> tuple[int, dict]:
        """Dense-window unbiased VLM verification when a target track had occlusion/close-pass or 2 grasp failures."""
        tr = tracker.tracks.get(target_tid)
        if tr is None:
            return target_tid, {"kind": "disambiguate", "ok": False, "reason": "missing_track"}

        cands = _tracks_to_candidates(tracker.tracks, extrinsic)
        # Gather dense local frames covering the occlusion/close-pass window from entry to current!
        t_start = tr.ambiguity_window_start if tr.ambiguity_window_start >= 0 else max(0, tracker.step - 36)
        oldest_buf = tracker.frame_buf[0][0] if tracker.frame_buf else 0
        if t_start < oldest_buf - 4:
            # Event happened long ago (already past frame_buf); don't ask VLM to trace from a post-event frame!
            tr.ambiguous = False
            return target_tid, {"kind": "disambiguate", "target_tid": target_tid, "why": why, "ok": False, "vlm_ids": [], "confidence": "none", "latency": 0.0, "reason": f"stale_window(t_start={t_start}<buf={oldest_buf})"}
        buf_list = [(s, im, pos_map) for s, im, pos_map in tracker.frame_buf if s >= t_start]
        if len(buf_list) < 2:
            buf_list = list(tracker.frame_buf)[-8:]

        # Pick 6 evenly spaced frames across the event window from entry to exit
        n_pick = min(6, len(buf_list))
        idxs = np.linspace(0, len(buf_list) - 1, n_pick, dtype=int)
        keys = []
        # On the ENTRY frame (before occlusion/close-pass), draw a green circle around the target's known entry position!
        s_entry, im_entry, pos_entry = buf_list[idxs[0]]
        entry_im = Image.fromarray(im_entry.copy())
        if target_tid in pos_entry:
            uv = pg.project(np.array([[pos_entry[target_tid][0], pos_entry[target_tid][1], 0.025]]), extrinsic, pg.K_DEFAULT)[0]
            u, v = int(round(uv[0])), int(round(uv[1]))
            dr = ImageDraw.Draw(entry_im)
            dr.ellipse([u - 12, v - 12, u + 12, v + 12], outline=(0, 255, 0), width=3)
        keys.append((f"entry_t{s_entry}_target_circled_green", np.asarray(entry_im)))
        for idx in idxs[1:-1]:
            s_k, im_k, _ = buf_list[idx]
            keys.append((f"motion_t{s_k}", im_k))

        question = (
            "Track the cube circled in GREEN in the first key frame (entry frame) across the subsequent motion frames "
            "to the current numbered frame. Objects may have slid, swapped places, or passed behind the robot arm. "
            "Which numbered cube ID in the current frame is that exact same cube? "
            "Trace the trajectory independently from the images and return the single best candidate ID."
        )
        ans = self.sheet.ask(
            question=question,
            candidates=cands,
            current=tracker.last_rgb,
            keys=keys,
            hint=None,  # Unbiased! Do not anchor on tracker's current ID.
            n_answers=1,
            mark_keys=False,  # Objects moved!
            tag=f"disambiguate_t{target_tid}",
        )
        rec = {
            "kind": "disambiguate",
            "target_tid": target_tid,
            "why": why,
            "ok": ans.ok,
            "vlm_ids": list(ans.ids),
            "confidence": ans.confidence,
            "latency": round(ans.latency, 1),
            "reason": ans.reason[:200],
        }
        self.events.append(rec)
        if ans.ok and len(ans.ids) == 1 and ans.ids[0] in tracker.tracks:
            new_tid = ans.ids[0]
            if new_tid != target_tid:
                old_tr = tracker.tracks[target_tid]
                new_tr = tracker.tracks[new_tid]
                if ans.confidence == "low":
                    if self.log:
                        self.log(f"  vlm disambiguate IGNORED low-confidence reassignment {target_tid}->{new_tid} ({ans.latency:.1f}s)")
                    old_tr.ambiguous = False
                    return target_tid, rec
                if new_tr.picked:
                    if self.log:
                        self.log(f"  vlm disambiguate IGNORED reassignment {target_tid}->{new_tid} (already picked! {ans.latency:.1f}s)")
                    old_tr.ambiguous = False
                    return target_tid, rec
                entry_p = pos_entry.get(target_tid)
                if entry_p is not None and float(np.linalg.norm(new_tr.xy - entry_p)) > 0.32:
                    if self.log:
                        self.log(f"  vlm disambiguate IGNORED implausible jump {target_tid}->{new_tid} (d={np.linalg.norm(new_tr.xy - entry_p):.3f}m)")
                    old_tr.ambiguous = False
                    return target_tid, rec
                if self.log:
                    self.log(f"  vlm disambiguate REASSIGNED target {target_tid} -> {new_tid} ({why}, conf={ans.confidence}, {ans.latency:.1f}s)")
                if not new_tr.highlighted:
                    new_tr.highlighted = True
                    new_tr.picked = False
                    old_tr.highlighted = False
                new_tr.ambiguous = False
                old_tr.ambiguous = False
                return new_tid, rec
            else:
                tr.ambiguous = False
                if self.log:
                    self.log(f"  vlm disambiguate CONFIRMED target {target_tid} ({ans.latency:.1f}s)")
                return target_tid, rec
        return target_tid, rec


# ---------------------------------------------------------------------------------------------------------
# Premises (tasks/premises.py)
# ---------------------------------------------------------------------------------------------------------
class SceneSettledPremise(Premise):
    """Premise: target cube and nearby cubes are stationary before committing to grasp."""
    name = "scene_settled"
    cost = 0
    stale_after = None

    def __init__(self, field_ref):
        self.f = field_ref

    def check(self, o, step):
        if self.f.phase not in ("APPROACH_CUBE", "GRASP_CUBE"):
            return Check(OK)
        tid = self.f.cur_tid
        if tid is None or tid not in self.f.tracker.tracks:
            return Check(OK)
        tr = self.f.tracker.tracks[tid]
        # Only break if target itself moved OR a neighbor within 9cm is actively moving while gripper is open
        if o.finger < 0.030:
            return Check(OK)
        if tr.moving_now:
            return Check(BROKEN, f"target cube {tid} moving (disp={tr.last_disp:.4f}m)")
        for otid, otr in self.f.tracker.tracks.items():
            if otid != tid and otr.moving_now and float(np.linalg.norm(otr.xy - tr.xy)) < 0.095:
                return Check(BROKEN, f"neighbor cube {otid} moving near target {tid}")
        return Check(OK)

    def resolve(self, window):
        if self.f.tracker.quiet_steps >= 3:
            return Resolution(True, "settled", "tracker_settled")
        return None

    def best_guess(self, window):
        return Resolution(True, "settled", "best_guess:proceed")


class TargetPresentPremise(Premise):
    """Premise: current target cube is still near the planned grasp xy."""
    name = "target_present"
    cost = 0
    stale_after = None

    def __init__(self, field_ref):
        self.f = field_ref

    def check(self, o, step):
        if self.f.phase not in ("APPROACH_CUBE", "GRASP_CUBE") or self.f.cur_tid is None:
            return Check(OK)
        if o.finger < 0.030:
            return Check(OK)
        tr = self.f.tracker.tracks.get(self.f.cur_tid)
        if tr is None:
            return Check(BROKEN, "target track missing")
        # Robot hand directly above the target naturally occludes/shadows it from front cam
        if float(np.linalg.norm(o.p[:2] - tr.xy)) < 0.095:
            if tr.miss > 0:
                return Check(OK)
            if self.f.planned_xy is not None and float(np.linalg.norm(tr.xy - self.f.planned_xy)) <= 0.028:
                return Check(OK)
        if tr.miss > 0:
            return Check(UNKNOWN, f"target {self.f.cur_tid} occluded ({tr.miss}st)")
        if self.f.planned_xy is not None:
            drift = float(np.linalg.norm(tr.xy - self.f.planned_xy))
            if drift > 0.026:
                return Check(BROKEN, f"target {self.f.cur_tid} drifted {drift:.3f}m from planned grasp")
        return Check(OK)

    def resolve(self, window):
        tr = self.f.tracker.tracks.get(self.f.cur_tid)
        if tr is not None and tr.miss == 0:
            return Resolution(True, tr.xy.tolist(), "tracker_retarget")
        return None

    def best_guess(self, window):
        tr = self.f.tracker.tracks.get(self.f.cur_tid)
        xy = tr.xy.tolist() if tr is not None else (self.f.planned_xy.tolist() if self.f.planned_xy is not None else [0.0, 0.0])
        return Resolution(True, xy, "best_guess:last_known")


# ---------------------------------------------------------------------------------------------------------
# Main PickHighlight Task Field
# ---------------------------------------------------------------------------------------------------------
class PickHighlightField:
    """Complete stage machine + tracker + VLM verifier + safety guards for PickHighlight."""

    def __init__(self, ctx, tracker: CubeTrackerAndHL, vlm: PickHighlightVLM, init_info: dict):
        self.ctx = ctx
        self.log = ctx.log
        self.tracker = tracker
        self.vlm = vlm
        self.init_info = init_info

        # Parse instruction (final button press required in Plus; also safe in orig RoboMME since orig terminates early)
        instr_l = (ctx.instruction or "").lower()
        self.need_first_button = ("button" in instr_l)
        self.need_final_button = ("finally" in instr_l and "button" in instr_l) or ("stop" in instr_l) or ("again" in instr_l)
        self.proactive_vlm_min_cubes = int(ctx.opts.get("proactive_vlm_min_cubes", 8))

        # Initial robot home position
        eef0 = ctx.reset.get("eef")
        self.home_p = np.asarray(eef0[:3], dtype=float) if eef0 is not None else np.array([-0.10, 0.0, 0.42])
        self.safe_hold_z = max(0.32, min(0.46, float(self.home_p[2]) - 0.02))

        # State machine
        self.phase = "WAIT_HIGHLIGHT"
        self.sub = 0  # sub-phase inside channel stages
        self.sub_steps = 0
        self.phase_steps = 0
        self._changed = True
        self._stage: Stage = self._build_stage()

        self.cur_tid: Optional[int] = None
        self.planned_xy: Optional[np.ndarray] = None
        self.place_xy: Optional[np.ndarray] = None
        self.press_min_z = 99.0
        self.press_prev_z = 99.0
        self.press_contact_steps = 0
        self.btn_retries = 0
        self.grasp_hold_steps = 0
        self.grasp_min_z = 99.0
        self.already_lifted_steps = 0
        self.prev_finger = 0.04
        self.empty_close_steps = 0
        self.hover_steps = 0
        self.open_grasp_steps = 0
        self.hover_assisted = False
        self.grasp_total_steps = 0
        self.hover_assist_z = 0.090
        self.lift_confirmed_steps = 0
        self.wrong_grasp_blocks = 0
        self.wave_waits = 0
        self.wave_cooldown_until = 0
        self.hl_summary: dict = {}
        self.vlm_records: list[dict] = []
        self.fail_counter = plus_retry.FailureCounter(reperceive_after=2, give_up_after=5, log=ctx.log)
        self.given_up_tids: set[int] = set()
        self.step_now = 0

        self.monitor = PremiseMonitor(
            [SceneSettledPremise(self), TargetPresentPremise(self)],
            step_limit=ctx.step_limit,
            reserve=int(ctx.opts.get("reserve_steps", 160)),
            quiet=3,
            quiet_max=60,
            rebuild=None,
            on_resolved=self._on_premise_resolved,
            log=ctx.log,
            trace=ctx.trace,
        )

    # ---- helpers
    def _make_bumps(self, exclude_tid: Optional[int] = None, include_button: bool = True, margin: float = 0.0) -> list[Bump]:
        """Fresh per-stage Bump list (NEVER shared across Stage instances!)."""
        bumps = []
        for tid, tr in self.tracker.tracks.items():
            if tid == exclude_tid:
                continue
            bumps.append(
                Bump(
                    name=f"cube_{tid}",
                    centre=np.array([tr.xy[0], tr.xy[1], 0.022], dtype=float),
                    half=np.array([0.029 + margin, 0.029 + margin, 0.052], dtype=float),
                    weight=1.0,
                )
            )
        if include_button:
            bumps.append(
                Bump(
                    name="button",
                    centre=np.array([self.tracker.btn_xy[0], self.tracker.btn_xy[1], 0.020], dtype=float),
                    half=np.array([0.052, 0.052, 0.052], dtype=float),
                    weight=1.0,
                )
            )
        return bumps

    def _set_phase(self, phase: str, sub: int = 0):
        self.phase = phase
        self.sub = sub
        self.sub_steps = 0
        self.phase_steps = 0
        self._stage = self._build_stage()
        self._changed = True

    def _grasp_prompt(self, tid: int) -> str:
        fails = self.fail_counter.count(tid)
        if self.hover_assisted or fails >= 1:
            tr = self.tracker.tracks.get(tid)
            cname = tr.colour_name if tr is not None else "red"
            order = ["red", "green", "blue"]
            if cname in ("green",):
                base_idx = 1
            elif cname in ("blue", "purple"):
                base_idx = 2
            else:
                base_idx = 0
            # On repeated retries (e.g. unseen cube colors like yellow/orange/grey), cycle across trained color prompts
            idx = (base_idx + max(0, fails - 1)) % 3
            return PROMPT_PICK_COLOR[order[idx]]
        return PROMPT_PH_NATIVE

    def _build_stage(self) -> Stage:
        empty_ws = lambda g: Workspace(g, 0.0, 0.0)

        if self.phase == "WAIT_HIGHLIGHT":
            g = np.array([self.home_p[0], self.home_p[1], self.safe_hold_z], dtype=float)
            return Stage("wait_highlight", g, [0.02, 0.02, 0.02], empty_ws(g), [], prompt=PROMPT_PH_NATIVE, gripper=1.0, transit_z=self.safe_hold_z)

        if self.phase == "HOLD_WAVE":
            g = np.array([self.home_p[0], self.home_p[1], 0.30], dtype=float)
            return Stage("hold_wave", g, [0.02, 0.02, 0.02], empty_ws(g), [], prompt=PROMPT_PH_NATIVE, gripper=1.0, transit_z=0.30)

        if self.phase in ("PRESS_BUTTON_START", "PRESS_BUTTON_END"):
            bx, by = float(self.tracker.btn_xy[0]), float(self.tracker.btn_xy[1])
            # Full-stroke press down to physical bottom-out (~0.024m on standard 0.033m cap; actuation ~0.0366m)
            press_z = max(0.018, min(0.023, self.tracker.btn_top - 0.011))
            if self.sub == 0:  # Transit high over button (0.165 on retry for clean overhead wrist refinement)
                z_tr = 0.165 if self.btn_retries > 0 else 0.20
                g = np.array([bx, by, z_tr], dtype=float)
                return Stage(f"{self.phase.lower()}_transit", g, [0.012, 0.012, 0.015], empty_ws(g),
                             self._make_bumps(include_button=False), prompt=PROMPT_PH_NATIVE, gripper=-1.0, transit_z=0.22)
            elif self.sub == 1:  # Descend straight down onto button cap
                g = np.array([bx, by, press_z], dtype=float)
                return Stage(f"{self.phase.lower()}_press", g, [0.010, 0.010, 0.008], empty_ws(g),
                             self._make_bumps(include_button=False), prompt=PROMPT_PH_NATIVE, gripper=-1.0, transit_z=0.20, floor_z=0.010)
            else:  # Retreat straight up
                g = np.array([bx, by, 0.26], dtype=float)
                return Stage(f"{self.phase.lower()}_retreat", g, [0.015, 0.015, 0.020], empty_ws(g),
                             self._make_bumps(include_button=False), prompt=PROMPT_PH_NATIVE, gripper=1.0, transit_z=0.26)

        if self.phase == "APPROACH_CUBE":
            tx, ty = float(self.planned_xy[0]), float(self.planned_xy[1])
            z_app = 0.125 if self.sub == 0 else self.hover_assist_z
            g = np.array([tx, ty, z_app], dtype=float)
            return Stage(f"approach_c{self.cur_tid}", g, [0.012, 0.012, 0.015], empty_ws(g),
                         self._make_bumps(exclude_tid=self.cur_tid, include_button=True),
                         prompt=self._grasp_prompt(self.cur_tid), gripper=1.0, transit_z=0.23)

        if self.phase == "GRASP_CUBE":
            tx, ty = float(self.planned_xy[0]), float(self.planned_xy[1])
            g = np.array([tx, ty, 0.022], dtype=float)
            # Tight policy workspace; two-tier hover ceiling: 0.095m first (preserves wrist FOV to center), then 0.068m!
            if not self.hover_assisted:
                z_ceil = 0.155
            elif self.hover_assist_z >= 0.065:
                z_ceil = 0.095
            else:
                z_ceil = 0.068
            ws = Workspace(g, radius=0.042, z_max=z_ceil, guard=0.22)
            return Stage(f"grasp_c{self.cur_tid}", g, [0.014, 0.014, 0.022], ws,
                         self._make_bumps(exclude_tid=self.cur_tid, include_button=True),
                         prompt=self._grasp_prompt(self.cur_tid), gripper=1.0, transit_z=0.20)

        if self.phase == "LIFT_AND_PLACE":
            px, py = float(self.place_xy[0]), float(self.place_xy[1])
            if self.sub == 0:  # Vertical lift to confirm pickup
                g = np.array([px, py, 0.145], dtype=float)
                return Stage(f"lift_c{self.cur_tid}", g, [0.015, 0.015, 0.015], empty_ws(g), [],
                             prompt=PROMPT_PH_NATIVE, gripper=-1.0, transit_z=0.18)
            elif self.sub == 1:  # Move/lower to clear table spot
                g = np.array([px, py, 0.020], dtype=float)
                return Stage(f"lower_c{self.cur_tid}", g, [0.012, 0.012, 0.010], empty_ws(g),
                             self._make_bumps(exclude_tid=self.cur_tid, include_button=True),
                             prompt=PROMPT_PH_NATIVE, gripper=-1.0, transit_z=0.16, floor_z=0.012)
            elif self.sub == 2:  # Open gripper and dwell briefly
                g = np.array([px, py, 0.022], dtype=float)
                return Stage(f"release_c{self.cur_tid}", g, [0.015, 0.015, 0.015], empty_ws(g), [],
                             prompt=PROMPT_PH_NATIVE, gripper=1.0, transit_z=0.16)
            else:  # Retreat straight up high for unobstructed view
                g = np.array([px, py, 0.27], dtype=float)
                return Stage(f"retreat_c{self.cur_tid}", g, [0.015, 0.015, 0.020], empty_ws(g), [],
                             prompt=PROMPT_PH_NATIVE, gripper=1.0, transit_z=0.27)

        # DONE fallback hold
        g = np.array([self.home_p[0], self.home_p[1], 0.28], dtype=float)
        return Stage("done", g, [0.02, 0.02, 0.02], empty_ws(g), [], prompt=PROMPT_PH_NATIVE, gripper=1.0, transit_z=0.28)

    def _on_premise_resolved(self, name: str, r: Resolution):
        if name == "target_present" and r.decided and isinstance(r.value, list) and len(r.value) == 2:
            if self.phase in ("APPROACH_CUBE", "GRASP_CUBE") and self.cur_tid is not None:
                self.planned_xy = np.asarray(r.value, dtype=float)
                self._stage = self._build_stage()
                self._changed = True

    def _remaining_targets(self) -> list[int]:
        return [
            tid for tid, tr in sorted(self.tracker.tracks.items())
            if tr.highlighted and not tr.picked and tid not in self.given_up_tids
        ]

    def _finalize_highlights(self) -> list[str]:
        ev_msgs = []
        pos_comb, ev, summary = self.tracker.evaluate_highlights()
        self.hl_summary = summary
        use_vlm = (
            ev.uncertain
            or len(self.tracker.tracks) >= self.proactive_vlm_min_cubes
            or self.tracker.similar_colors()
            or len(pos_comb) == 0
        )
        final_ids = list(pos_comb)
        if use_vlm and os.environ.get("COMPASS_NO_VLM", "0") != "1":
            final_ids, vrec = self.vlm.verify_highlights(self.tracker, pos_comb, ev, margin=float(summary.get("margin", 0.0)))
            self.vlm_records.append(vrec)
            ev_msgs.append(f"vlm_hl={final_ids} (det={pos_comb}, ok={vrec.get('ok')})")
        else:
            ev_msgs.append(f"det_hl={final_ids} (margin={summary['margin']:.3f})")

        for tid, tr in self.tracker.tracks.items():
            tr.highlighted = tid in final_ids
        self.tracker.hl_locked = True
        self.hl_summary["final_ids"] = final_ids
        self.hl_summary["vlm_called"] = bool(use_vlm and os.environ.get("COMPASS_NO_VLM", "0") != "1")
        return ev_msgs

    def _select_next_target(self, o) -> list[str]:
        ev_msgs = []
        rem = self._remaining_targets()
        if not rem:
            if self.need_final_button:
                self.press_min_z = 99.0
                self.btn_retries = 0
                self._set_phase("PRESS_BUTTON_END", sub=0)
                ev_msgs.append("all targets picked -> PRESS_BUTTON_END")
            else:
                self._set_phase("DONE", sub=0)
                ev_msgs.append("all targets picked -> DONE")
            return ev_msgs

        # If scene is actively moving right now, wait high first!
        if self.tracker.scene_moving and self.wave_waits < 14 and not self._past_budget_tight():
            self.wave_waits += 1
            self._set_phase("HOLD_WAVE", sub=0)
            ev_msgs.append(f"wave active ({self.tracker.n_moving_cubes} moving) -> HOLD_WAVE")
            return ev_msgs

        # Prefer unambiguous, visible, well-separated, closest target
        def score_tid(tid: int):
            tr = self.tracker.tracks[tid]
            other_d = [
                float(np.linalg.norm(tr.xy - otr.xy))
                for otid, otr in self.tracker.tracks.items()
                if otid != tid
            ]
            other_d.append(float(np.linalg.norm(tr.xy - self.tracker.btn_xy)))
            min_clr = min(other_d) if other_d else 0.2
            dist_ee = float(np.linalg.norm(tr.xy - o.p[:2]))
            return (
                1 if tr.ambiguous else 0,
                1 if tr.miss > 0 else 0,
                self.fail_counter.count(tid),
                -min(min_clr, 0.12),
                dist_ee,
            )

        rem.sort(key=score_tid)
        chosen = rem[0]
        tr = self.tracker.tracks[chosen]

        # Proactive high-effort VLM disambiguation if chosen target is flagged ambiguous (and scene unobstructed)!
        if tr.ambiguous and tr.miss == 0 and o.p[2] >= 0.20 and os.environ.get("COMPASS_NO_VLM", "0") != "1":
            new_tid, vrec = self.vlm.disambiguate_target(self.tracker, chosen, o.extrinsic, tr.ambiguity_reason)
            self.vlm_records.append(vrec)
            ev_msgs.append(f"vlm_disambig {chosen}->{new_tid} ({tr.ambiguity_reason})")
            chosen = new_tid
            tr = self.tracker.tracks[chosen]

        self.cur_tid = chosen
        self.planned_xy = tr.xy.copy()
        self.place_xy = tr.xy.copy()
        self.grasp_hold_steps = 0
        self.empty_close_steps = 0
        self.hover_steps = 0
        self.open_grasp_steps = 0
        self.hover_assisted = False
        self.grasp_total_steps = 0
        self.hover_assist_z = 0.090
        self.lift_confirmed_steps = 0
        self._set_phase("APPROACH_CUBE", sub=0)
        ev_msgs.append(f"select target cube {chosen} at {tr.xy.round(3).tolist()} (rem={len(rem)})")
        return ev_msgs

    def _past_budget_tight(self) -> bool:
        if self.ctx.step_limit is None:
            return False
        rem_targets = len(self._remaining_targets())
        need = max(140, rem_targets * 95 + 70)
        return (self.ctx.step_limit - self.step_now) < need

    def _refine_xy_from_wrist(self, o, approx_xy: np.ndarray) -> np.ndarray:
        """Use wrist camera depth right above the target cube for ~3mm xy accuracy."""
        if o.wrist is None or o.wrist_depth is None or o.wrist_extrinsic is None:
            return approx_xy
        # Never refine at low z (<0.090m) where gripper fingers occlude the cube and bias the depth centroid!
        if not (0.090 <= float(o.p[2]) <= 0.175):
            return approx_xy
        try:
            fr_w = pg.Frame(
                rgb=o.wrist,
                depth=o.wrist_depth,
                extrinsic=o.wrist_extrinsic,
                K=o.wrist_K if o.wrist_K is not None else pg.K_DEFAULT,
                q=o.q,
                eef=np.concatenate([o.p, o.rpy]),
                finger=o.finger,
                cam="wrist",
                step=o.step,
            )
            sc_w = pg.detect(fr_w, h_min=CUBE_H_MIN, expected_area=CUBE_EXPECTED_AREA, split=True)
            if not sc_w.objects:
                return approx_xy
            best = min(sc_w.objects, key=lambda ob: float(np.linalg.norm(np.asarray(ob.xy) - approx_xy)))
            d = float(np.linalg.norm(np.asarray(best.xy) - approx_xy))
            if d < 0.018 and best.area < 0.0032:
                return 0.65 * np.asarray(best.xy, dtype=float) + 0.35 * approx_xy
        except Exception:  # noqa: BLE001
            pass
        return approx_xy

    def _find_clear_place_xy(self, orig_xy: np.ndarray) -> np.ndarray:
        """Return orig_xy if still free of other cubes/button, else nearest clear table spot."""
        def is_clear(xy: np.ndarray) -> bool:
            if not (-0.34 <= xy[0] <= 0.14 and -0.28 <= xy[1] <= 0.28):
                return False
            if float(np.linalg.norm(xy - self.tracker.btn_xy)) < 0.075:
                return False
            for tid, tr in self.tracker.tracks.items():
                if tid == self.cur_tid:
                    continue
                if float(np.linalg.norm(xy - tr.xy)) < 0.062:
                    return False
            return True

        if is_clear(orig_xy):
            return orig_xy.copy()
        for r in (0.065, 0.085, 0.11, 0.14):
            for ang in np.linspace(0, 2 * np.pi, 16, endpoint=False):
                cand = orig_xy + np.array([r * np.cos(ang), r * np.sin(ang)])
                if is_clear(cand):
                    return cand
        return orig_xy.copy()

    # ---- runtime interface
    def stage(self) -> Stage:
        return self._stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def forced_plan(self, o):
        """Channel-potential motions for non-grasp stages (all via field.correction_path, never scripted joints)."""
        if self.phase == "GRASP_CUBE":
            return None
        st = self._stage
        if self.phase in ("WAIT_HIGHLIGHT", "HOLD_WAVE", "DONE"):
            # 1-step hold so we react immediately on the exact step highlights/waves finish
            pts, _ = correction_path(st, o.p, 1, max_step=0.015)
            return {"name": f"channel_{self.phase.lower()}", "points": pts, "grippers": [st.gripper]}
        if self.phase in ("PRESS_BUTTON_START", "PRESS_BUTTON_END"):
            if self.sub == 1:
                pts, _ = correction_path(st, o.p, 3, max_step=0.012)
                return {"name": "channel_button_press", "points": pts, "grippers": [-1.0] * len(pts)}
            pts, _ = correction_path(st, o.p, 4, max_step=0.016)
            return {"name": f"channel_button_sub{self.sub}", "points": pts, "grippers": [st.gripper] * len(pts)}
        if self.phase == "APPROACH_CUBE":
            pts, _ = correction_path(st, o.p, 4, max_step=0.016)
            return {"name": "channel_approach", "points": pts, "grippers": [1.0] * len(pts)}
        if self.phase == "LIFT_AND_PLACE":
            if self.sub == 2:  # Open gripper dwell
                pts = np.tile(o.p, (3, 1))
                return {"name": "channel_release", "points": pts, "grippers": [1.0] * 3}
            n_st = 4 if self.sub in (0, 3) else 3
            spd = 0.015 if self.sub in (0, 3) else 0.012
            pts, _ = correction_path(st, o.p, n_st, max_step=spd)
            return {"name": f"channel_lp_sub{self.sub}", "points": pts, "grippers": [st.gripper] * len(pts)}
        return None

    def gripper(self, o, cmd: float) -> float:
        """Safety gripper invariant: refuse wrong-object closure; enforce closed/open during channel stages."""
        if self.phase == "GRASP_CUBE" and self.cur_tid is not None and self.planned_xy is not None:
            if cmd < 0.0:
                d_tgt = float(np.linalg.norm(o.p[:2] - self.planned_xy))
                # Check if closer to any non-target cube than our target!
                d_other = min(
                    [float(np.linalg.norm(o.p[:2] - tr.xy)) for tid, tr in self.tracker.tracks.items() if tid != self.cur_tid]
                    or [99.0]
                )
                if d_tgt > 0.030 and d_other < d_tgt + 0.008:
                    self.wrong_grasp_blocks += 1
                    return 1.0  # Refuse wrong-object grasp!
                if d_tgt > 0.042:
                    self.wrong_grasp_blocks += 1
                    return 1.0
            return cmd
        if self.phase in ("PRESS_BUTTON_START", "PRESS_BUTTON_END"):
            return -1.0 if self.sub in (0, 1) else 1.0
        if self.phase == "LIFT_AND_PLACE":
            return -1.0 if self.sub in (0, 1) else 1.0
        return 1.0

    def update(self, o) -> list[str]:
        ev = []
        self.step_now = o.step
        self.phase_steps += 1
        self.sub_steps += 1

        # 1. Always update continuous tracker & highlight watcher
        self.tracker.update_from_obs(
            step=o.step,
            rgb=o.rgb,
            depth=o.depth,
            extrinsic=o.extrinsic,
            q=o.q,
            eef=np.concatenate([o.p, o.rpy]),
            finger=o.finger,
            watch_hl=True,
        )
        self.monitor.update(o, o.step)

        # 2. Stage transitions
        if self.phase == "WAIT_HIGHLIGHT":
            # Wait until highlights appear and turn off + 10 quiet steps (for sequential bursts / wave 1 start),
            # and if wave 1 started, wait until wave 1 settles!
            hl_done = self.tracker.hl_seen_any and self.tracker.hl_quiet_steps >= 12
            wave_settled = (not self.tracker.scene_moving) and (self.tracker.quiet_steps >= 4 or self.phase_steps >= 135)
            timeout_no_hl = (not self.tracker.hl_seen_any) and self.phase_steps >= 65
            hard_cap = self.phase_steps >= (240 if (self.tracker.hl_active_now or (self.tracker.hl_seen_any and self.tracker.hl_quiet_steps < 10)) else 150)
            if (hl_done and wave_settled) or timeout_no_hl or hard_cap:
                ev.extend(self._finalize_highlights())
                if self.need_first_button:
                    self.press_min_z = 99.0
                    self.btn_retries = 0
                    self._set_phase("PRESS_BUTTON_START", sub=0)
                    ev.append("WAIT_HIGHLIGHT done -> PRESS_BUTTON_START")
                else:
                    ev.extend(self._select_next_target(o))
            return ev

        if self.phase == "HOLD_WAVE":
            if (not self.tracker.scene_moving and self.tracker.quiet_steps >= 4) or self.phase_steps >= 65:
                self.wave_cooldown_until = self.step_now + 10
                ev.append(f"HOLD_WAVE settled after {self.phase_steps}st")
                ev.extend(self._select_next_target(o))
            return ev

        if self.phase in ("PRESS_BUTTON_START", "PRESS_BUTTON_END"):
            bx, by = float(self.tracker.btn_xy[0]), float(self.tracker.btn_xy[1])
            xy_err = float(np.hypot(o.p[0] - bx, o.p[1] - by))
            if self.sub == 0:
                wave_busy = (self.phase == "PRESS_BUTTON_START" and self.tracker.n_moving_cubes >= 2 and self.sub_steps < 35)
                if (not wave_busy) and ((xy_err < 0.015 and o.p[2] <= 0.225 and o.finger < 0.015) or self.sub_steps >= 55):
                    if self.btn_retries > 0:
                        self.tracker.btn_xy = self._refine_xy_from_wrist(o, self.tracker.btn_xy)
                    self.sub = 1
                    self.sub_steps = 0
                    self.press_min_z = 99.0
                    self.press_prev_z = float(o.p[2])
                    self.press_contact_steps = 0
                    self._stage = self._build_stage()
                    self._changed = True
            elif self.sub == 1:
                cur_z = float(o.p[2])
                dz = abs(cur_z - float(self.press_prev_z))
                self.press_prev_z = cur_z
                self.press_min_z = min(self.press_min_z, cur_z)
                press_z = max(0.018, min(0.023, self.tracker.btn_top - 0.011))
                # Require genuine full-stroke compression past actuation (~0.0366m) down to bottom-out (~0.024m),
                # OR physical bottom-out stall (dz < 1.2mm below btn_top) held for 4 steps!
                at_depth = (cur_z <= press_z + 0.007)
                at_bottom_stop = (cur_z <= self.tracker.btn_top - 0.002 and dz < 0.0012 and self.sub_steps >= 18)
                if xy_err < 0.022 and (at_depth or at_bottom_stop):
                    self.press_contact_steps += 1
                elif cur_z > press_z + 0.014:
                    self.press_contact_steps = 0
                if self.press_contact_steps >= 4 or self.sub_steps >= 48:
                    # Retry if gripper never got below 0.036m (button actuation threshold ~0.0366m)
                    if self.press_min_z > 0.036 and self.btn_retries < 1:
                        self.btn_retries += 1
                        self.tracker.btn_xy = self._refine_xy_from_wrist(o, self.tracker.btn_xy)
                        self.sub = 0
                        self.sub_steps = 0
                        self._stage = self._build_stage()
                        self._changed = True
                        ev.append(f"{self.phase} shallow press (min_z={self.press_min_z:.3f}) -> refined retry")
                    else:
                        self.sub = 2
                        self.sub_steps = 0
                        self._stage = self._build_stage()
                        self._changed = True
                        ev.append(f"{self.phase} pressed (min_z={self.press_min_z:.3f}, csteps={self.press_contact_steps}, xy_err={xy_err:.3f})")
            else:  # sub == 2: retreat high
                if o.p[2] >= 0.23 or self.sub_steps >= 28:
                    if self.phase == "PRESS_BUTTON_START":
                        ev.extend(self._select_next_target(o))
                    else:
                        # If episode hasn't ended after PRESS_BUTTON_END, maybe button press missed slightly -> refine once
                        if self.btn_retries < 1:
                            self.btn_retries += 1
                            # Re-locate button with wrist/front
                            self.tracker.btn_xy = self._refine_xy_from_wrist(o, self.tracker.btn_xy)
                            self.sub = 0
                            self.sub_steps = 0
                            self._stage = self._build_stage()
                            self._changed = True
                            ev.append("PRESS_BUTTON_END still ongoing -> refined retry")
                        else:
                            self._set_phase("DONE", sub=0)
                            ev.append("PRESS_BUTTON_END complete -> DONE")
            return ev

        if self.phase == "APPROACH_CUBE":
            # Rearrangement guard: if target or nearby cube moves -> HOLD_WAVE!
            if self.monitor.hold and (self.step_now >= self.wave_cooldown_until or self.tracker.n_moving_cubes >= 2) and not self._past_budget_tight():
                self.wave_waits += 1
                self._set_phase("HOLD_WAVE", sub=0)
                ev.append(f"rearrangement during approach c{self.cur_tid} -> HOLD_WAVE")
                return ev
            tr = self.tracker.tracks.get(self.cur_tid)
            if tr is not None and tr.miss == 0:
                if float(np.linalg.norm(tr.xy - self.planned_xy)) > 0.008:
                    self.planned_xy = tr.xy.copy()
                    self._stage = self._build_stage()
            xy_err = float(np.linalg.norm(o.p[:2] - self.planned_xy))
            z_tgt = float(self._stage.goal[2])
            if (xy_err < 0.018 and abs(o.p[2] - z_tgt) < 0.025) or self.sub_steps >= 50:
                # Refine target xy from wrist camera right above cube before handing off to pi0.5!
                refined = self._refine_xy_from_wrist(o, self.planned_xy)
                self.planned_xy = refined
                self.place_xy = refined.copy()
                self.grasp_hold_steps = 0
                self.grasp_min_z = 99.0
                self.already_lifted_steps = 0
                self.empty_close_steps = 0
                self.hover_steps = 0
                self.open_grasp_steps = 0
                self._set_phase("GRASP_CUBE", sub=0)
                ev.append(f"approach c{self.cur_tid} ready (xy={refined.round(3).tolist()}) -> GRASP_CUBE")
            return ev

        if self.phase == "GRASP_CUBE":
            tr = self.tracker.tracks.get(self.cur_tid)
            # Rearrangement abort while gripper is still open
            if o.finger > 0.032 and self.monitor.hold and not self._past_budget_tight():
                self.wave_waits += 1
                self._set_phase("HOLD_WAVE", sub=0)
                ev.append(f"rearrangement during grasp c{self.cur_tid} -> HOLD_WAVE")
                return ev
            if tr is not None and tr.miss == 0 and o.finger > 0.032:
                drift = float(np.linalg.norm(tr.xy - self.planned_xy))
                if drift > 0.018:
                    self.wave_waits += 1
                    self._set_phase("HOLD_WAVE", sub=0)
                    ev.append(f"c{self.cur_tid} shifted {drift:.3f}m during grasp -> HOLD_WAVE")
                    return ev

            # Check steady grasp confirmation (4cm cube -> finger ~0.0183m steady, never a closing empty gripper!)
            d_xy = float(np.linalg.norm(o.p[:2] - self.planned_xy))
            df = abs(float(o.finger) - float(self.prev_finger))
            self.prev_finger = float(o.finger)
            self.grasp_min_z = min(self.grasp_min_z, float(o.p[2]))
            holding = (0.012 <= o.finger <= 0.0275) and (df < 0.0022) and (o.p[2] < 0.075) and (d_xy < 0.040)
            if holding:
                self.grasp_hold_steps += 1
                self.empty_close_steps = 0
            else:
                self.grasp_hold_steps = 0

            # Also handle case where pi0.5 already started lifting the right cube itself (ONLY after descending < 0.050m, held >=3 steps!)
            already_lifted_now = (
                (self.grasp_min_z < 0.050)
                and (0.012 <= o.finger <= 0.0275)
                and (df < 0.0025)
                and (o.p[2] >= 0.065)
                and (d_xy < 0.055)
            )
            if already_lifted_now:
                self.already_lifted_steps += 1
            else:
                self.already_lifted_steps = 0
            if self.grasp_hold_steps >= 4 or self.already_lifted_steps >= 3:
                self.tracker.held_tid = self.cur_tid
                self.place_xy = self.planned_xy.copy()
                self.lift_confirmed_steps = 0
                self._set_phase("LIFT_AND_PLACE", sub=0)
                ev.append(f"grasped c{self.cur_tid} (f={o.finger:.4f}, z={o.p[2]:.3f}) -> LIFT_AND_PLACE")
                return ev

            # Empty close detection
            if o.finger < 0.0065:
                self.empty_close_steps += 1
            else:
                self.empty_close_steps = 0

            self.grasp_total_steps += 1
            # Hover & yo-yo assist: catch BOTH steady hovering (hover_steps>=18) AND vertical yo-yoing
            # (open_grasp_steps>=26 where field correction dips z to 0.022 and pi0.5 shoots back up to 0.15!).
            if o.p[2] > 0.056 and o.finger > 0.032:
                self.hover_steps += 1
            else:
                self.hover_steps = 0
            if o.finger > 0.030:
                self.open_grasp_steps += 1
            else:
                self.open_grasp_steps = 0

            if (self.hover_steps >= 18 or self.open_grasp_steps >= 26) and self.grasp_total_steps < 115:
                why_ha = "hover" if self.hover_steps >= 18 else "yoyo"
                self.hover_steps = 0
                self.open_grasp_steps = 0
                self.hover_assisted = True
                self.hover_assist_z = 0.075 if self.hover_assist_z > 0.080 else 0.048
                zc = 0.095 if self.hover_assist_z >= 0.065 else 0.068
                self._set_phase("APPROACH_CUBE", sub=1)
                ev.append(f"hover_assist({why_ha}) c{self.cur_tid} -> lower to z={self.hover_assist_z:.3f} (z_ceil={zc:.3f})")
                return ev

            # Failure / retry via FailureCounter
            if self.empty_close_steps >= 6 or self.phase_steps >= 105 or self.grasp_total_steps >= 135:
                why = "empty_close" if self.empty_close_steps >= 6 else "grasp_timeout"
                act = self.fail_counter.fail(self.cur_tid, approach=f"z{self.hover_assist_z:.2f}", why=why)
                ev.append(f"grasp c{self.cur_tid} failed ({why}) -> {act}")
                if act == "give_up":
                    self.given_up_tids.add(self.cur_tid)
                    self.cur_tid = None
                    ev.extend(self._select_next_target(o))
                elif act == "reperceive":
                    # Re-perceive and VLM verify after 2 failures on same target!
                    if self.cur_tid in self.tracker.tracks:
                        self.tracker.tracks[self.cur_tid].ambiguous = True
                        self.tracker.tracks[self.cur_tid].ambiguity_reason = f"2x grasp failure ({why})"
                    self._set_phase("HOLD_WAVE", sub=0)  # Retreat high, then _select_next_target triggers VLM!
                else:
                    self.hover_assist_z = 0.075
                    self.hover_assisted = True
                    self.grasp_total_steps = 0
                    self.open_grasp_steps = 0
                    self._set_phase("APPROACH_CUBE", sub=0)
            return ev

        if self.phase == "LIFT_AND_PLACE":
            if self.sub == 0:  # Lifting
                holding = (0.010 <= o.finger <= 0.030)
                if o.p[2] >= 0.072 and holding:
                    self.lift_confirmed_steps += 1
                # Slip check: if empty/dropped at z>=0.055 before confirmed pickup, OR timed out without holding!
                slipped_early = (o.p[2] >= 0.055 and not holding and self.lift_confirmed_steps < 3 and self.sub_steps >= 7)
                timed_out_empty = (self.sub_steps >= 26 and self.lift_confirmed_steps < 3)
                if slipped_early or timed_out_empty:
                    self.tracker.held_tid = None
                    act = self.fail_counter.fail(self.cur_tid, approach="lift", why=f"slipped_during_lift(f={o.finger:.4f})")
                    ev.append(f"c{self.cur_tid} slipped during lift (f={o.finger:.4f}, z={o.p[2]:.3f}, lc={self.lift_confirmed_steps}) -> {act}")
                    if act == "give_up":
                        self.given_up_tids.add(self.cur_tid)
                        self.cur_tid = None
                    self._set_phase("HOLD_WAVE", sub=0)
                    return ev
                if (o.p[2] >= 0.125 and self.lift_confirmed_steps >= 4) or (self.sub_steps >= 26 and self.lift_confirmed_steps >= 3):
                    if self.cur_tid in self.tracker.tracks:
                        self.tracker.tracks[self.cur_tid].picked = True
                    self.fail_counter.success(self.cur_tid)
                    # Check that place spot is still clear of other cubes!
                    self.place_xy = self._find_clear_place_xy(self.place_xy)
                    self.sub = 1
                    self.sub_steps = 0
                    self._stage = self._build_stage()
                    self._changed = True
                    ev.append(f"CONFIRMED PICKUP c{self.cur_tid} (z={o.p[2]:.3f}, f={o.finger:.4f}) -> place at {self.place_xy.round(3).tolist()}")
            elif self.sub == 1:  # Lowering to table
                xy_err = float(np.linalg.norm(o.p[:2] - self.place_xy))
                if (o.p[2] <= 0.028 and xy_err < 0.022) or (o.p[2] <= 0.034 and self.sub_steps >= 14) or self.sub_steps >= 24:
                    self.sub = 2
                    self.sub_steps = 0
                    self._stage = self._build_stage()
                    self._changed = True
            elif self.sub == 2:  # Opening gripper
                if (o.finger >= 0.034 and self.sub_steps >= 4) or self.sub_steps >= 10:
                    if self.cur_tid in self.tracker.tracks:
                        self.tracker.tracks[self.cur_tid].xy = self.place_xy.copy()
                    self.tracker.held_tid = None
                    self.sub = 3
                    self.sub_steps = 0
                    self._stage = self._build_stage()
                    self._changed = True
            else:  # sub == 3: Retreat straight up high
                if o.p[2] >= 0.24 or self.sub_steps >= 25:
                    ev.append(f"retreated after c{self.cur_tid} (picked={sum(1 for t in self.tracker.tracks.values() if t.picked)}/{sum(1 for t in self.tracker.tracks.values() if t.highlighted)})")
                    self.cur_tid = None
                    ev.extend(self._select_next_target(o))
            return ev

        return ev

    def ledger(self) -> dict:
        picked = sorted(tid for tid, tr in self.tracker.tracks.items() if tr.picked)
        targets = sorted(tid for tid, tr in self.tracker.tracks.items() if tr.highlighted)
        return {
            "phase": self.phase,
            "stage": self._stage.name,
            "init": self.init_info,
            "highlights": self.hl_summary,
            "targets": targets,
            "picked": picked,
            "given_up": sorted(self.given_up_tids),
            "wave_waits": self.wave_waits,
            "wrong_grasp_blocks": self.wrong_grasp_blocks,
            "tracker_merges": self.tracker.n_merges,
            "tracker_splits": self.tracker.n_splits_used,
            "vlm_stats": self.vlm.sheet.stats(),
            "vlm_events": self.vlm_records,
            "retries": self.fail_counter.summary(),
            "premises": self.monitor.ledger(),
        }


# ---------------------------------------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------------------------------------
def build_plus(ctx):
    variant = os.environ.get("COMPASS_VARIANT", "plus").strip().lower()
    if variant == "policy":
        return SafeField(None, ctx.instruction, ctx.log, why="policy_floor")
    if variant == "novlm":
        os.environ["COMPASS_NO_VLM"] = "1"

    btn_xy, btn_top, plane, init_cubes, init_info = detect_button_and_init(ctx.reset)
    if ctx.log:
        ctx.log(
            f"PickHighlight init: btn={init_info['btn_xy']} (top={init_info['btn_top']}, {init_info['btn_method']}), "
            f"cubes={init_info['front_cubes']} (wrist={init_info['wrist_cubes']})"
        )
    tracker = CubeTrackerAndHL(ctx.reset, btn_xy, btn_top, plane, init_cubes)
    vlm = PickHighlightVLM(
        out_dir=ctx.out,
        log=ctx.log,
        max_calls=int(ctx.opts.get("max_model_calls", 8)),
        max_seconds=float(ctx.opts.get("max_model_seconds", 420.0)),
        effort=str(ctx.opts.get("vlm_effort", "high")),
        timeout=int(ctx.opts.get("vlm_timeout", 110)),
    )
    return PickHighlightField(ctx, tracker, vlm, init_info)
