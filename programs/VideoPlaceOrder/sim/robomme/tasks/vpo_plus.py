"""Compass2 fine skill for RoboMME-Plus VideoPlaceOrder.

Architecture (following compass2-meta-v3):
  1. Geometry-first perception (tasks/plus_geo.py): detects flat circular targets (top ~5-12 mm, area ~30-75 cm^2),
     cubes (top ~25-60 mm, area ~8-34 cm^2), and static button distractor (top ~18-50 mm, area >= 36 cm^2) from
     depth, masking the robot via Panda FK capsules. Color is used only as an attribute with white-balance & relative
     chromaticity scoring.
  2. Occlusion-aware slot-anchored video target tracker: tracks all N identical targets continuously across the
     conditioning video (up to 512 uniformly sampled frames) through single and simultaneous multi-pair swaps,
     distinguishing arm/cube occlusion from truly vacated slots via front-camera depth ray checks, using velocity-gated
     anchoring so targets passing over empty slots mid-flight keep their momentum, and adapting slots if a target
     settles at a new resting spot.
  3. Cube placement sequence extraction: extracts low-z grasp/release events from video EEF + gripper feedback,
     tracks which cube is held (filtering out distractor cube sequences and return-to-table releases), and binds
     each target placement to its tracked target identity.
  4. Evidence self-checks (tasks/evidence_check.py) + uncertainty-triggered look-and-answer calls
     (tasks/answer_sheet.py) + fallback ladder (tasks/plus_retry.py): 0 model calls on clean unambiguous scenes;
     calls AnswerSheet (timeout=95s, 1 attempt, capped at max_model_calls) when cube color binding is ambiguous,
     ordinal is out of range, tracker bijection fails, or target identity is uncertain.
  5. Runtime premises (tasks/premises.py): TargetStillThere (live occlusion-aware target tracking across execution
     premise windows -> 0 model calls if resolved mechanically, else 1 model rebuild) and CubeStillThere (re-localizes
     target cube if nudged/moved before pick), plus dropped-cube recovery.
  6. Potential-field control (field.py): fresh non-shared Bump lists per stage, policy-controlled grasp inside W_k
     with hover-bound pre-grasp descent and retry with approach switching, verified lift, protected carry with
     gripper safety guard, policy-preferred placement with timeout fallback, 10-step open release dwell, and
     straight-up retreat to satisfy Plus's "release and retreat upward after placement" requirement.
"""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field as dc_field
from pathlib import Path
from typing import Optional

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from field import Bump, Stage, Workspace, correction_path
from tasks import answer_sheet as asr
from tasks import evidence_check as evc
from tasks import plus_geo as pg
from tasks import plus_retry as retry
from tasks.premises import BROKEN, OK, UNKNOWN, Check, Premise, PremiseMonitor, Resolution
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="VideoPlaceOrder",
    build_plus="tasks.vpo_plus:build_plus",
    skill="vpo",
    injector="tools.vpo.inject:make",
    opts={"max_model_calls": 4, "reserve_steps": 130},
)

# ---------------------------------------------------------------------------------------------------------
# Constants & instruction parsing
# ---------------------------------------------------------------------------------------------------------
ORDINALS = {
    "first": 1, "1st": 1,
    "second": 2, "2nd": 2,
    "third": 3, "3rd": 3,
    "fourth": 4, "4th": 4,
    "fifth": 5, "5th": 5,
    "sixth": 6, "6th": 6,
    "seventh": 7, "7th": 7,
    "eighth": 8, "8th": 8,
    "ninth": 9, "9th": 9,
    "tenth": 10, "10th": 10,
}

COLOR_WORDS = (
    "red", "green", "blue", "yellow", "orange", "purple", "violet",
    "magenta", "cyan", "pink", "white", "grey", "gray", "black", "brown",
)


def parse_instruction(text: str) -> dict:
    """Parse ordinal index (1-based or negative from end) and requested cube color from the instruction."""
    s = (text or "").lower()
    want_ord = None
    ord_raw = None
    if re.search(r"\b(second[- ]to[- ]last|penultimate)\b", s):
        want_ord, ord_raw = -2, "second-to-last"
    elif re.search(r"\b(last|final)\s+target\b", s):
        want_ord, ord_raw = -1, "last"
    else:
        for word, idx in ORDINALS.items():
            if re.search(rf"\b{re.escape(word)}\b", s):
                want_ord, ord_raw = idx, word
                break
        if want_ord is None:
            m = re.search(r"\btarget\s*#?\s*(\d+)\b", s)
            if m:
                want_ord, ord_raw = int(m.group(1)), m.group(0)

    want_color = None
    # Prefer color directly modifying cube / block / object
    for c in COLOR_WORDS:
        if re.search(rf"\b{c}\s+(cube|block|object|box)\b", s):
            want_color = "grey" if c == "gray" else c
            break
    if want_color is None:
        for c in COLOR_WORDS:
            if re.search(rf"\b{c}\b", s):
                want_color = "grey" if c == "gray" else c
                break
    return {"ordinal": want_ord, "ord_raw": ord_raw, "color": want_color}


# ---------------------------------------------------------------------------------------------------------
# Geometry-first scene parsing & lighting-robust color scoring
# ---------------------------------------------------------------------------------------------------------
def detect_scene_vpo(frame: pg.Frame, white_balance: bool = True, button_xy=None) -> dict:
    """Two-pass geometry-first scene detection:
    Pass 1 (h_min=0.003): detects flat circular targets (5-12 mm) and identifies the static button (top ~33 mm, area >=42 cm^2).
    Pass 2 (h_min=0.022, expected_area=0.0020, button excluded): detects and cleanly splits adjacent/touching 4 cm cubes
    even when 4-8 large targets would otherwise raise the frame's median area above two merged cubes.
    """
    sc_all = pg.detect(frame, h_min=0.003, min_area=0.0008, white_balance=white_balance)
    targets = [o for o in sc_all.objects if o.top <= 0.018 and 0.0018 <= o.area <= 0.0110]
    # Button: broad medium-height static fixture (top ~0.020-0.0375m, area >=0.0040m^2; never 4cm merged cubes with top>=0.0385)
    buttons = []
    if button_xy is not None:
        b_near = [o for o in sc_all.objects if float(np.linalg.norm(np.asarray(o.xy) - np.asarray(button_xy))) < 0.045]
        if b_near:
            buttons = [b_near[0]]
    if not buttons:
        cand_btns = [o for o in sc_all.objects if 0.018 <= o.top <= 0.0375 and o.area >= 0.0040]
        if not cand_btns:
            cand_btns = [o for o in sc_all.objects if o.top >= 0.018 and o.area >= 0.0048]
        if cand_btns:
            # Prefer largest area with height closest to ~0.033m
            buttons = [max(cand_btns, key=lambda o: o.area - 0.5 * abs(o.top - 0.033))]
    bxy = np.asarray(buttons[0].xy, dtype=float) if buttons else (np.asarray(button_xy, dtype=float) if button_xy is not None else None)
    drop_xy = [(bxy.tolist(), 0.052)] if bxy is not None else ()
    sc_cubes = pg.detect(frame, h_min=0.022, min_area=0.0007, expected_area=0.0020, drop_xy=drop_xy, white_balance=white_balance)
    cubes = [o for o in sc_cubes.objects if o.top >= 0.022 and 0.0006 <= o.area <= 0.0038]
    # Re-assign unique contiguous IDs across targets/cubes/buttons for AnswerSheet clarity
    for idx, o in enumerate(cubes, start=1):
        o.id = idx
    for idx, o in enumerate(targets, start=1):
        o.id = idx
    return {"scene": sc_all, "plane": sc_all.plane, "targets": targets, "cubes": cubes, "buttons": buttons, "other": []}


def classify_objects(objs: list) -> dict:
    """Classify GeoObjects purely by geometry (top height and footprint area), independent of color/lighting."""
    targets, cubes, buttons, other = [], [], [], []
    for o in objs:
        if o.top <= 0.018 and 0.0018 <= o.area <= 0.0110:
            targets.append(o)
        elif o.top >= 0.022 and 0.0006 <= o.area <= 0.0038:
            cubes.append(o)
        elif o.top >= 0.018 and o.area > 0.0038:
            buttons.append(o)
        else:
            other.append(o)
    return {"targets": targets, "cubes": cubes, "buttons": buttons, "other": other}


def color_match_score(obj: pg.GeoObject, want_color: str) -> float:
    """Return a continuous [0, 1] match score for `want_color` combining HSV/RGB dominance & colour name."""
    if not want_color:
        return 0.5
    want = "grey" if want_color == "gray" else want_color
    col = obj.colour or {}
    rgb = np.asarray(col.get("rgb", [128, 128, 128]), dtype=float)
    r, g, b = float(rgb[0]), float(rgb[1]), float(rgb[2])
    tot = max(r + g + b, 1.0)
    rn, gn, bn = r / tot, g / tot, b / tot
    sat = float(col.get("s", 0.0))
    val = float(col.get("v", 0.5))
    name = str(col.get("name", ""))
    name_bonus = 0.25 if evc.same_colour(name, want) else 0.0

    if want == "red":
        dom = max(0.0, rn - max(gn, bn))
        return float(np.clip(dom * 1.4 + (0.2 if sat > 0.3 else 0.0) + name_bonus, 0.0, 1.0))
    if want == "green":
        dom = max(0.0, gn - max(rn, bn))
        return float(np.clip(dom * 1.4 + (0.2 if sat > 0.3 else 0.0) + name_bonus, 0.0, 1.0))
    if want == "blue":
        dom = max(0.0, bn - max(rn, gn))
        return float(np.clip(dom * 1.4 + (0.2 if sat > 0.3 else 0.0) + name_bonus, 0.0, 1.0))
    if want == "yellow":
        dom = max(0.0, min(rn, gn) - bn)
        return float(np.clip(dom * 2.0 + (0.2 if sat > 0.25 else 0.0) + name_bonus, 0.0, 1.0))
    if want == "cyan":
        dom = max(0.0, min(gn, bn) - rn)
        return float(np.clip(dom * 2.0 + (0.2 if sat > 0.25 else 0.0) + name_bonus, 0.0, 1.0))
    if want in ("purple", "violet", "magenta"):
        dom = max(0.0, min(rn, bn) - gn)
        return float(np.clip(dom * 2.0 + (0.2 if sat > 0.25 else 0.0) + name_bonus, 0.0, 1.0))
    if want == "orange":
        dom = max(0.0, rn - bn) * (1.0 - abs(gn / max(rn, 1e-3) - 0.5))
        return float(np.clip(dom * 1.2 + name_bonus, 0.0, 1.0))
    if want == "white":
        return float(np.clip((1.0 - sat) * val + name_bonus, 0.0, 1.0))
    if want == "black":
        return float(np.clip((1.0 - val) * (1.0 - 0.5 * sat) + name_bonus, 0.0, 1.0))
    if want == "grey":
        return float(np.clip((1.0 - sat) * (1.0 - abs(val - 0.5) * 1.5) + name_bonus, 0.0, 1.0))
    return 0.75 if evc.same_colour(name, want) else 0.1


def select_target_cube(cubes_wb: list, cubes_raw: list, want_color: Optional[str]) -> tuple:
    """Match the requested cube among detected cubes; return (idx_or_None, scores, evidence_checks)."""
    if len(cubes_wb) == 0:
        return None, {}, [(False, ["no cubes detected"])]
    if len(cubes_wb) == 1:
        if not want_color:
            return 0, {0: 1.0}, [(True, [])]
        s0 = color_match_score(cubes_wb[0], want_color)
        if cubes_raw:
            near = min(cubes_raw, key=lambda cr: float(np.linalg.norm(np.asarray(cr.xy) - np.asarray(cubes_wb[0].xy))))
            if float(np.linalg.norm(np.asarray(near.xy) - np.asarray(cubes_wb[0].xy))) < 0.03:
                s0 = 0.6 * s0 + 0.4 * color_match_score(near, want_color)
        ok = s0 >= 0.35
        return 0, {0: s0}, [(ok, [] if ok else [f"single cube colour mismatch ({cubes_wb[0].colour.get('name')} vs {want_color}, score={s0:.2f})"])]
    if not want_color:
        return None, {i: 0.5 for i in range(len(cubes_wb))}, [(False, ["multiple cubes but no color in instruction"])]

    scores = {}
    for i, c_wb in enumerate(cubes_wb):
        s_wb = color_match_score(c_wb, want_color)
        # Pair with nearest raw cube detection to blend white-balanced and raw scores
        s_raw = s_wb
        if cubes_raw:
            near = min(cubes_raw, key=lambda cr: float(np.linalg.norm(np.asarray(cr.xy) - np.asarray(c_wb.xy))))
            if float(np.linalg.norm(np.asarray(near.xy) - np.asarray(c_wb.xy))) < 0.03:
                s_raw = color_match_score(near, want_color)
        scores[i] = 0.6 * s_wb + 0.4 * s_raw

    best_i = max(scores, key=lambda k: scores[k])
    checks = [
        evc.unambiguous(scores, margin=0.22, what=f"cube colour '{want_color}'"),
        (scores[best_i] >= 0.40, [] if scores[best_i] >= 0.40 else [f"weak colour score {scores[best_i]:.2f} for '{want_color}'"]),
    ]
    return best_i, scores, checks


# ---------------------------------------------------------------------------------------------------------
# Fast depth-based target detector & occlusion-aware slot-anchored tracker
# ---------------------------------------------------------------------------------------------------------
def fast_detect_targets(
    depth_mm: np.ndarray,
    extrinsic: np.ndarray,
    K: np.ndarray,
    plane: tuple,
    q: Optional[np.ndarray],
    eef: Optional[np.ndarray],
    finger: float,
    slots: list,
    button_xy: Optional[np.ndarray] = None,
    h_range: tuple = (0.0028, 0.0165),
    min_area: float = 0.0016,
    expected_area: float = 0.0050,
) -> tuple[list, list, bool]:
    """Detect flat targets and classify each slot's visibility ('present' | 'empty' | 'occluded').

    Returns: (dets_xy_list, slot_status_list, had_split)
    """
    P = pg.backproject(depth_mm, extrinsic, K)
    a, b, c = plane
    h = P[..., 2] - (a * P[..., 0] + b * P[..., 1] + c)
    x0, x1 = -0.44, 0.40
    y0, y1 = -0.45, 0.45
    cell = 0.004
    nx = int(round((x1 - x0) / cell))
    ny = int(round((y1 - y0) / cell))

    ok = (
        np.isfinite(h) & (h > -0.01) & (h < 0.12)
        & (P[..., 0] >= x0) & (P[..., 0] < x1)
        & (P[..., 1] >= y0) & (P[..., 1] < y1)
    )
    ys, xs = np.where(ok)
    pts3 = P[ys, xs] if len(xs) else np.zeros((0, 3))
    hs = h[ys, xs] if len(xs) else np.zeros((0,))

    # Mask robot capsules ONLY on points above the table (> 2.5 mm) for ~20x speedup
    hi_mask = hs >= max(0.0022, h_range[0] - 0.0005)
    if q is not None and hi_mask.any() and np.all(np.isfinite(q[:7])):
        caps, _ = pg.robot_capsules(q, eef, finger, margin=0.012)
        rm_hi = pg._capsule_mask(pts3[hi_mask], caps)
        keep = np.ones(len(pts3), dtype=bool)
        keep[hi_mask] = ~rm_hi
        pts3 = pts3[keep]
        hs = hs[keep]

    hmap = np.full((nx, ny), -1.0, dtype=np.float32)
    if len(pts3):
        ix = np.clip(((pts3[:, 0] - x0) / cell).astype(int), 0, nx - 1)
        iy = np.clip(((pts3[:, 1] - y0) / cell).astype(int), 0, ny - 1)
        np.maximum.at(hmap, (ix, iy), hs.astype(np.float32))

    tmask = (hmap >= h_range[0]) & (hmap <= h_range[1])
    if button_xy is not None:
        gx = x0 + (np.arange(nx) + 0.5) * cell
        gy = y0 + (np.arange(ny) + 0.5) * cell
        d2 = (gx[:, None] - float(button_xy[0])) ** 2 + (gy[None, :] - float(button_xy[1])) ** 2
        tmask &= d2 > (0.056 ** 2)
    tmask = ndimage.binary_closing(tmask, iterations=1)

    lab, nc = ndimage.label(tmask, structure=np.ones((3, 3)))
    dets = []
    had_split = False
    for k in range(1, nc + 1):
        m = lab == k
        area = float(m.sum()) * (cell * cell)
        if area < min_area:
            continue
        cx, cy = np.where(m)
        if area > 1.45 * expected_area:
            had_split = True
            nk = max(2, int(round(area / expected_area)))
            pts = np.stack([x0 + (cx + 0.5) * cell, y0 + (cy + 0.5) * cell], axis=1)
            c0 = pts[0]
            centers = [pts[int(np.argmax(np.linalg.norm(pts - c0, axis=1)))]]
            for _ in range(nk - 1):
                dmin = np.min([np.linalg.norm(pts - ctr, axis=1) for ctr in centers], axis=0)
                centers.append(pts[int(np.argmax(dmin))])
            centers = np.array(centers)
            for _ in range(10):
                dmat = np.linalg.norm(pts[:, None, :] - centers[None, :, :], axis=-1)
                asgn = np.argmin(dmat, axis=1)
                for j in range(nk):
                    if (asgn == j).any():
                        centers[j] = pts[asgn == j].mean(axis=0)
            for j in range(nk):
                sub = pts[asgn == j]
                if len(sub) * cell * cell >= min_area * 0.65:
                    dets.append(centers[j])
        else:
            dets.append(np.array([x0 + (cx.mean() + 0.5) * cell, y0 + (cy.mean() + 0.5) * cell]))

    # Classify each slot's visibility via depth ray check
    slot_status = []
    H_img, W_img = depth_mm.shape[:2]
    d_m = np.asarray(depth_mm, dtype=float).squeeze() / 1000.0
    for s in slots:
        if any(float(np.linalg.norm(d - s)) < 0.030 for d in dets):
            slot_status.append("present")
            continue
        z_s = a * float(s[0]) + b * float(s[1]) + c + 0.004
        pt_w = np.array([[float(s[0]), float(s[1]), z_s]])
        uv = pg.project(pt_w, extrinsic, K)[0]
        cam_p = extrinsic[:, :3] @ pt_w[0] + extrinsic[:, 3]
        exp_d = float(cam_p[2])
        u, v = int(round(uv[0])), int(round(uv[1]))
        if 3 <= u < W_img - 3 and 3 <= v < H_img - 3:
            patch_d = d_m[v - 3:v + 4, u - 3:u + 4]
            patch_h = h[v - 3:v + 4, u - 3:u + 4]
            valid_p = np.isfinite(patch_d) & (patch_d > 0.05)
            if valid_p.any():
                occl_frac = float(np.mean(patch_d[valid_p] < exp_d - 0.015))
                table_frac = float(np.mean((patch_h[valid_p] >= -0.004) & (patch_h[valid_p] <= max(0.0025, h_range[0] - 0.0003))))
                if table_frac >= 0.45 and occl_frac < 0.35:
                    slot_status.append("empty")
                else:
                    slot_status.append("occluded")
            else:
                slot_status.append("occluded")
        else:
            slot_status.append("occluded")
    return dets, slot_status, had_split


@dataclass
class TargetTrack:
    tid: int
    pos: np.ndarray
    vel: np.ndarray
    slot: Optional[int]
    mode: str = "anchored"       # "anchored" | "moving"
    unseen: int = 0
    last_seen: int = 0
    dwell_slot: Optional[int] = None
    dwell_cnt: int = 0
    off_dwell_pos: Optional[np.ndarray] = None
    off_dwell_cnt: int = 0
    swap_count: int = 0
    ambiguous_events: int = 0


class SlotTargetTracker:
    """Occlusion-aware slot-anchored multi-target tracker for VideoPlaceOrder (video & live execution)."""

    def __init__(self, init_slots: list):
        self.slots = [np.asarray(s, dtype=float)[:2].copy() for s in init_slots]
        self.tracks = [
            TargetTrack(tid=i, pos=self.slots[i].copy(), vel=np.zeros(2), slot=i, mode="anchored")
            for i in range(len(self.slots))
        ]
        self.history: dict[int, list] = {i: [] for i in range(len(self.slots))}
        self.swap_events = 0
        self.ambiguous_snaps = 0
        self.split_frames = 0
        self.last_t = 0

    def step(self, t_idx: int, dets: list, sstat: list, had_split: bool = False):
        if had_split:
            self.split_frames += 1
        dt_f = max(1, min(10, int(t_idx - self.last_t))) if t_idx > self.last_t else 1
        self.last_t = t_idx
        N = len(self.slots)

        # 1) Partition detections into slot-aligned vs off-slot
        slot_dets = {}
        free_det_idxs = []
        for j, d in enumerate(dets):
            dists = [float(np.linalg.norm(d - s)) for s in self.slots]
            ns = int(np.argmin(dists)) if dists else -1
            if ns >= 0 and dists[ns] < 0.030 and ns not in slot_dets:
                slot_dets[ns] = j
            else:
                free_det_idxs.append(j)

        # 2) Update anchored tracks; occluded anchored tracks STAY anchored (never stolen!)
        used_dets = set()
        moving_ids = []
        for tr in self.tracks:
            if tr.mode == "anchored":
                sid = tr.slot
                if sid is not None and sid in slot_dets:
                    j = slot_dets[sid]
                    tr.pos = dets[j].copy()
                    tr.vel = np.zeros(2)
                    tr.unseen = 0
                    tr.last_seen = t_idx
                    used_dets.add(j)
                elif sid is not None and sid < len(sstat) and sstat[sid] == "occluded":
                    tr.vel = np.zeros(2)
                else:
                    # Slot is truly empty -> track departed!
                    tr.mode = "moving"
                    tr.slot = None
                    tr.unseen = 0
                    tr.dwell_slot = None
                    tr.dwell_cnt = 0
                    tr.off_dwell_pos = None
                    tr.off_dwell_cnt = 0
                    tr.swap_count += 1
                    moving_ids.append(tr.tid)
            else:
                moving_ids.append(tr.tid)

        # 3) Match moving tracks to remaining detections via constant-velocity Hungarian assignment
        rem_dets = [j for j in range(len(dets)) if j not in used_dets]
        if moving_ids and rem_dets:
            preds = [
                self.tracks[i].pos + self.tracks[i].vel * min(dt_f, 10) * (0.85 ** self.tracks[i].unseen)
                for i in moving_ids
            ]
            cost = np.full((len(moving_ids), len(rem_dets)), 1e6)
            for a_idx, i in enumerate(moving_ids):
                gate = 0.14 + 0.03 * min(self.tracks[i].unseen, 8)
                for b_idx, j in enumerate(rem_dets):
                    dist = float(np.linalg.norm(dets[j] - preds[a_idx]))
                    if dist <= gate:
                        cost[a_idx, b_idx] = dist
            ri, ci = linear_sum_assignment(cost)
            matched_m = set()
            for a_idx, b_idx in zip(ri, ci):
                if cost[a_idx, b_idx] < 1e5:
                    i = moving_ids[a_idx]
                    j = rem_dets[b_idx]
                    tr = self.tracks[i]
                    xy = dets[j]
                    dt_s = max(1, t_idx - tr.last_seen) if t_idx > tr.last_seen else 1
                    v = (xy - tr.pos) / dt_s
                    spd = float(np.linalg.norm(v))
                    tr.vel = 0.6 * v + 0.4 * tr.vel if tr.unseen == 0 else v
                    tr.pos = xy.copy()
                    tr.unseen = 0
                    tr.last_seen = t_idx
                    matched_m.add(i)

                    # Velocity-gated anchoring onto a free slot (prevents mid-flight pass-over anchoring!)
                    dists = [float(np.linalg.norm(xy - s)) for s in self.slots]
                    ns = int(np.argmin(dists)) if dists else -1
                    occ_slots = {t.slot for t in self.tracks if t.mode == "anchored"}
                    if ns >= 0 and dists[ns] < 0.025 and ns not in occ_slots:
                        if tr.dwell_slot == ns:
                            tr.dwell_cnt += 1
                        else:
                            tr.dwell_slot = ns
                            tr.dwell_cnt = 1
                        # Frame-rate invariant stopping check: NEVER anchor mid-flight while moving fast!
                        if spd < 0.0035 or (tr.dwell_cnt >= 2 and spd < 0.0065 and dists[ns] < 0.015):
                            tr.mode = "anchored"
                            tr.slot = ns
                            tr.vel = np.zeros(2)
                            self.swap_events += 1
                        tr.off_dwell_pos = None
                        tr.off_dwell_cnt = 0
                    else:
                        tr.dwell_slot = None
                        tr.dwell_cnt = 0
                        # Non-slot resting adaptation: if target stops cleanly at a new place for >=4 frames
                        if tr.off_dwell_pos is not None and float(np.linalg.norm(xy - tr.off_dwell_pos)) < 0.015:
                            tr.off_dwell_cnt += 1
                        else:
                            tr.off_dwell_pos = xy.copy()
                            tr.off_dwell_cnt = 1
                        if tr.off_dwell_cnt >= 4 and spd < 0.002:
                            # Claim an empty unused slot coordinate by updating it to this new resting position
                            free_slots = [s_i for s_i in range(N) if s_i not in occ_slots and (s_i >= len(sstat) or sstat[s_i] == "empty")]
                            if free_slots:
                                chosen_s = min(free_slots, key=lambda s_i: float(np.linalg.norm(self.slots[s_i] - xy)))
                                self.slots[chosen_s] = xy.copy()
                                tr.mode = "anchored"
                                tr.slot = chosen_s
                                tr.vel = np.zeros(2)
                                tr.off_dwell_cnt = 0
            for i in moving_ids:
                if i not in matched_m:
                    self.tracks[i].unseen += 1
                    if self.tracks[i].unseen > 5:
                        self.tracks[i].vel *= 0.7
        elif moving_ids:
            for i in moving_ids:
                self.tracks[i].unseen += 1

        # 4) Quiet-frame global snap when all off-slot motion has ended
        still_moving = [tr for tr in self.tracks if tr.mode == "moving"]
        if still_moving and len(free_det_idxs) == 0:
            occ_slots = {t.slot for t in self.tracks if t.mode == "anchored"}
            free_slots = [s_i for s_i in range(N) if s_i not in occ_slots]
            if len(still_moving) == len(free_slots) and all(s_i < len(sstat) and sstat[s_i] != "empty" for s_i in free_slots):
                cost = np.zeros((len(still_moving), len(free_slots)))
                for a_idx, tr in enumerate(still_moving):
                    pr = tr.pos + tr.vel * min(dt_f, 10)
                    for b_idx, s_i in enumerate(free_slots):
                        cost[a_idx, b_idx] = float(np.linalg.norm(self.slots[s_i] - pr))
                ri, ci = linear_sum_assignment(cost)
                # Check ambiguity if >= 2 tracks snapped simultaneously with close alternative cost
                if len(still_moving) >= 2:
                    best_c = float(sum(cost[a, b] for a, b in zip(ri, ci)))
                    # Check swapped cost for 2 tracks
                    if len(still_moving) == 2:
                        alt_c = float(cost[0, 1 - ci[0]] + cost[1, 1 - ci[1]]) if ci[0] != ci[1] else 1e9
                        if alt_c - best_c < 0.03:
                            self.ambiguous_snaps += 1
                            for tr in still_moving:
                                tr.ambiguous_events += 1
                for a_idx, b_idx in zip(ri, ci):
                    tr = still_moving[a_idx]
                    s_i = free_slots[b_idx]
                    tr.mode = "anchored"
                    tr.slot = s_i
                    tr.pos = self.slots[s_i].copy()
                    tr.vel = np.zeros(2)
                    tr.unseen = 0
                    self.swap_events += 1

        for tr in self.tracks:
            self.history[tr.tid].append((t_idx, tr.pos.copy(), tr.slot))

    def pos_at(self, tid: int, t_idx: int) -> np.ndarray:
        hist = self.history[tid]
        if not hist:
            return self.tracks[tid].pos.copy()
        best = min(hist, key=lambda x: abs(x[0] - t_idx))
        return best[1]

    def bijection_ok(self) -> bool:
        anchored_slots = [tr.slot for tr in self.tracks if tr.mode == "anchored" and tr.slot is not None]
        return len(anchored_slots) == len(self.slots) and len(set(anchored_slots)) == len(self.slots)

    def health(self) -> dict:
        return {
            "started": len(self.slots) > 0,
            "n_tracks": len(self.tracks),
            "anchored": sum(1 for tr in self.tracks if tr.mode == "anchored"),
            "bijection_ok": self.bijection_ok(),
            "swap_events": self.swap_events,
            "ambiguous_snaps": self.ambiguous_snaps,
            "split_frames": self.split_frames,
            "merges": self.ambiguous_snaps,
            "max_unseen": max((tr.unseen for tr in self.tracks), default=0),
            "tracks": {
                tr.tid: {"unseen": tr.unseen, "lost": tr.mode != "anchored", "swaps": tr.swap_count, "amb": tr.ambiguous_events}
                for tr in self.tracks
            },
        }


# ---------------------------------------------------------------------------------------------------------
# Video analysis (runs in build_plus)
# ---------------------------------------------------------------------------------------------------------
def extract_gripper_events(eefs: np.ndarray, grips: np.ndarray, src_indices: np.ndarray) -> list:
    """Extract low-z GRASP and RELEASE events from sampled conditioning video EEF + gripper series."""
    if len(grips) < 2:
        return []
    w = np.nanmean(grips, axis=1) if grips.ndim == 2 else grips.astype(float)
    # Adaptive hysteresis around observed open/closed range (standard: open~0.04, cube grasp~0.020)
    w_max = float(np.nanmax(w)) if np.isfinite(w).any() else 0.04
    lo_thr = min(0.029, w_max * 0.72)
    hi_thr = min(0.034, w_max * 0.85)
    state = "open" if w[0] > lo_thr else "closed"
    events = []
    for k in range(1, len(w)):
        if not np.isfinite(w[k]) or not np.all(np.isfinite(eefs[k, :3])):
            continue
        if state == "open" and w[k] < lo_thr:
            state = "closed"
            events.append({"k": k, "src": int(src_indices[k]), "kind": "GRASP", "eef": eefs[k, :3].copy(), "w": float(w[k])})
        elif state == "closed" and w[k] > hi_thr:
            state = "open"
            events.append({"k": k, "src": int(src_indices[k]), "kind": "RELEASE", "eef": eefs[k, :3].copy(), "w": float(w[k])})
    return events


def analyze_video_evidence(ctx, sheet: Optional[asr.AnswerSheet], variant: str = "plus") -> dict:
    """Run geometry-first video analysis, tracking, placement extraction, evidence checks, and optional model calls."""
    t0 = time.time()
    log = ctx.log
    parsed = parse_instruction(ctx.instruction)
    want_ord = parsed["ordinal"]
    want_color = parsed["color"]

    npz = np.load(ctx.dump / "demo.npz")
    rgbs = npz["rgb"]              # (M, H, W, 3), last frame is reset (exec start)
    depths = npz["depth"]          # (M, H, W)
    eefs = npz["eef"]              # (M, 6)
    grips = npz["gripper"]         # (M, 2)
    joints = npz["joints"]         # (M, 7)
    src_idx = npz["src_index"] if "src_index" in npz else np.arange(len(rgbs))
    M = len(rgbs)
    n_vid = max(0, M - 1)          # index M-1 is the first execution frame (reset)

    E = np.asarray(ctx.reset["extrinsic"], dtype=float)
    K = np.asarray(ctx.reset["intrinsics"], dtype=float) if ctx.reset.get("intrinsics") is not None else pg.K_DEFAULT

    # Fix monotonic source index for tracker dt calculation (reset frame may have src_index=0)
    mono_src = np.asarray(src_idx, dtype=int).copy()
    for i in range(1, M):
        if mono_src[i] <= mono_src[i - 1]:
            mono_src[i] = mono_src[i - 1] + 1

    # Detect objects at t=0 (video start) and t=M-1 (execution start)
    def make_fr(idx):
        return pg.Frame(
            rgb=rgbs[idx], depth=depths[idx], extrinsic=E, K=K,
            q=joints[idx] if np.all(np.isfinite(joints[idx])) else None,
            eef=eefs[idx, :3] if np.all(np.isfinite(eefs[idx, :3])) else None,
            finger=float(np.nanmean(grips[idx])) if np.isfinite(grips[idx]).any() else 0.04,
            cam="front", step=idx,
        )

    cls_init = detect_scene_vpo(make_fr(0), white_balance=True)
    bxy0 = cls_init["buttons"][0].xy if cls_init["buttons"] else None
    cls_init_raw = detect_scene_vpo(make_fr(0), white_balance=False, button_xy=bxy0)
    cls_exec = detect_scene_vpo(make_fr(M - 1), white_balance=True, button_xy=bxy0)
    cls_exec_raw = detect_scene_vpo(make_fr(M - 1), white_balance=False, button_xy=bxy0)

    plane = cls_exec["plane"] if cls_exec["plane"] is not None else cls_init["plane"]
    if plane is None:
        plane = (0.0, 0.0, 0.0)

    # Calibrate target height range and area from detected targets (adapts to 5mm original & 8mm Plus!)
    all_init_targs = cls_init["targets"] if len(cls_init["targets"]) >= len(cls_exec["targets"]) else cls_exec["targets"]
    if all_init_targs:
        med_top = float(np.median([o.top for o in all_init_targs]))
        med_area = float(np.median([o.area for o in all_init_targs]))
    else:
        med_top, med_area = 0.008, 0.0050
    h_range = (max(0.0024, 0.40 * med_top), max(0.0155, 1.85 * med_top))
    min_area = max(0.0014, 0.34 * med_area)

    # Button coordinate (from init or exec)
    btn_xy = None
    if cls_exec["buttons"]:
        btn_xy = np.asarray(cls_exec["buttons"][0].xy, dtype=float)
    elif cls_init["buttons"]:
        btn_xy = np.asarray(cls_init["buttons"][0].xy, dtype=float)

    # Multi-frame initial slot check: if t=0 missed a target due to arm/occlusion, fill from t=1..2 or exec
    init_slots = [np.asarray(o.xy, dtype=float) for o in cls_init["targets"]]
    if len(cls_exec["targets"]) > len(init_slots):
        for o in cls_exec["targets"]:
            if not any(float(np.linalg.norm(np.asarray(o.xy) - s)) < 0.04 for s in init_slots):
                init_slots.append(np.asarray(o.xy, dtype=float))

    # Run occlusion-aware slot-anchored tracker across ALL M frames (video + first execution frame)
    tracker = SlotTargetTracker(init_slots)
    for k in range(M):
        q_k = joints[k] if np.all(np.isfinite(joints[k])) else None
        eef_k = eefs[k, :3] if np.all(np.isfinite(eefs[k, :3])) else None
        fin_k = float(np.nanmean(grips[k])) if np.isfinite(grips[k]).any() else 0.04
        dets, sstat, had_split = fast_detect_targets(
            depths[k], E, K, plane, q_k, eef_k, fin_k, tracker.slots,
            button_xy=btn_xy, h_range=h_range, min_area=min_area, expected_area=med_area,
        )
        tracker.step(int(mono_src[k]), dets, sstat, had_split=had_split)

    t_track = time.time() - t0
    log(f"vpo track: {M} frames in {t_track:.2f}s, N={len(init_slots)} targets, "
        f"bijection={tracker.bijection_ok()}, swaps={tracker.swap_events}, amb={tracker.ambiguous_snaps}")

    # Identify cubes at t=0 and t=M-1 (execution)
    exec_cubes = cls_exec["cubes"]
    init_cubes = cls_init["cubes"]
    ladder = retry.FallbackLadder(log=log)
    use_model = (variant != "no_model") and (sheet is not None)

    # Track cube grasp/release events across the video first so we know which cube(s) actually moved!
    cube_tracks = [{"id": i, "xy": np.asarray(o.xy, dtype=float).copy(), "obj": o, "first_grasp_k": None} for i, o in enumerate(init_cubes)]
    v_events = extract_gripper_events(eefs[:n_vid], grips[:n_vid], mono_src[:n_vid])
    placements_by_cube: dict[int, list] = {i: [] for i in range(len(cube_tracks))}
    all_placements = []
    held_cid = None

    for ev in v_events:
        p = ev["eef"]
        if p[2] > 0.085:
            continue
        if btn_xy is not None and float(np.linalg.norm(p[:2] - btn_xy)) < 0.055:
            continue
        if ev["kind"] == "GRASP":
            if cube_tracks:
                best_c = min(cube_tracks, key=lambda ct: float(np.linalg.norm(ct["xy"] - p[:2])))
                dc = float(np.linalg.norm(best_c["xy"] - p[:2]))
                held_cid = best_c["id"] if dc < 0.075 else None
                if held_cid is not None and cube_tracks[held_cid]["first_grasp_k"] is None:
                    cube_tracks[held_cid]["first_grasp_k"] = ev["k"]
        elif ev["kind"] == "RELEASE":
            if held_cid is not None:
                cube_tracks[held_cid]["xy"] = p[:2].copy()
            if len(tracker.tracks) > 0:
                dists = [(tr.tid, float(np.linalg.norm(tracker.pos_at(tr.tid, ev["src"]) - p[:2]))) for tr in tracker.tracks]
                tid, dt = min(dists, key=lambda x: x[1])
                if dt < 0.068:
                    rec = {"k": ev["k"], "src": ev["src"], "cid": held_cid, "tid": tid, "xy": p[:2].copy(), "dist": dt}
                    all_placements.append(rec)
                    if held_cid is not None:
                        placements_by_cube[held_cid].append(rec)
            held_cid = None

    active_cids = [cid for cid, seq in placements_by_cube.items() if len(seq) > 0]
    active_exec_idxs = []
    for cid in active_cids:
        if exec_cubes:
            ei = int(np.argmin([float(np.linalg.norm(np.asarray(c.xy) - cube_tracks[cid]["xy"])) for c in exec_cubes]))
            if float(np.linalg.norm(np.asarray(exec_cubes[ei].xy) - cube_tracks[cid]["xy"])) < 0.08:
                active_exec_idxs.append((cid, ei))

    # 1) Select target cube at execution start (colour evidence + video-activity evidence + AnswerSheet fallback)
    cube_idx, cube_scores, cube_checks = select_target_cube(exec_cubes, cls_exec_raw["cubes"], want_color)
    moved_hint_idx = active_exec_idxs[0][1] if len(active_exec_idxs) == 1 else None
    cube_ev = evc.Evidence(cube_idx, *cube_checks)
    if cube_ev.uncertain:
        log(f"vpo cube uncertain: {cube_ev.reasons}; scores={cube_scores}, active_exec_idxs={active_exec_idxs}")

    def ask_cube():
        if not use_model or not exec_cubes:
            return asr.Answer(False, reason="model disabled or no cubes")
        keys = [("start of video", rgbs[0])]
        for cid, ei in active_exec_idxs[:2]:
            gk = cube_tracks[cid]["first_grasp_k"]
            if gk is not None:
                keys.append((f"robot grasps cube (now candidate {exec_cubes[ei].id})", rgbs[max(0, min(n_vid - 1, gk))]))
        hint_id = exec_cubes[moved_hint_idx].id if moved_hint_idx is not None else (exec_cubes[cube_idx].id if cube_idx is not None else "none")
        q_txt = (
            f"Instruction: {ctx.instruction}\n"
            f"Which single numbered cube is the cube that should be picked up and placed? "
            f"Note: only a cube that was placed on targets in the video can be the target cube."
        )
        ans = sheet.ask(
            q_txt, candidates=exec_cubes, current=rgbs[M - 1], keys=keys,
            hint=f"candidate id {hint_id} (moved_in_video={[exec_cubes[ei].id for _, ei in active_exec_idxs]}, colour_scores={cube_scores})",
            n_answers=1, mark_keys=False, blends=False, crops=1, tag="cube_bind",
        )
        _sync_sheet_calls(ctx, sheet)
        return ans

    heur_idx = moved_hint_idx if moved_hint_idx is not None else cube_idx
    cube_dec = ladder.decide(
        "target_cube", needs_memory=True, evidence=cube_ev,
        ask=ask_cube if use_model else None,
        heuristic=(lambda: heur_idx) if heur_idx is not None else None,
        heuristic_keeps_memory=(moved_hint_idx is not None),
        memory_guess=heur_idx if heur_idx is not None else (0 if exec_cubes else None),
    )
    if cube_dec.route == "model" and isinstance(cube_dec.value, list) and cube_dec.value:
        cid_ans = cube_dec.value[0]
        chosen_exec_cube_idx = next((i for i, c in enumerate(exec_cubes) if c.id == cid_ans), heur_idx)
    else:
        chosen_exec_cube_idx = cube_dec.value
    chosen_exec_cube = exec_cubes[chosen_exec_cube_idx] if (chosen_exec_cube_idx is not None and chosen_exec_cube_idx < len(exec_cubes)) else None

    # Match chosen_exec_cube back to its tracked cube id (by final xy proximity after video!)
    chosen_cid = None
    if chosen_exec_cube is not None and cube_tracks:
        best_ct = min(cube_tracks, key=lambda ct: float(np.linalg.norm(ct["xy"] - np.asarray(chosen_exec_cube.xy))))
        if float(np.linalg.norm(best_ct["xy"] - np.asarray(chosen_exec_cube.xy))) < 0.08:
            chosen_cid = best_ct["id"]
    if chosen_cid is None and cube_tracks:
        # Fallback: match by color among init_cubes
        ci0, _, _ = select_target_cube(init_cubes, cls_init_raw["cubes"], want_color)
        chosen_cid = ci0

    # Select placement sequence for the requested cube
    cube_seq = placements_by_cube.get(chosen_cid, []) if chosen_cid is not None else []
    # Fallback: if cube_seq is empty (e.g. cube moved/occluded at t=0), use all_placements if only one cube moved
    if not cube_seq and len(active_cids) == 1:
        chosen_cid = active_cids[0]
        cube_seq = placements_by_cube[chosen_cid]

    log(f"vpo sequence: parsed={parsed}, chosen_cid={chosen_cid}, active_cids={active_cids}, "
        f"seq_tids={[r['tid'] for r in cube_seq]}, all_len={len(all_placements)}")

    # Resolve the ordinal target track
    pred_tid = None
    ord_ok = False
    ord_reason = []
    if want_ord is None:
        ord_reason.append("ordinal not parsed from instruction")
    elif not cube_seq:
        ord_reason.append("no placements found for target cube")
    else:
        idx0 = (want_ord - 1) if want_ord > 0 else (len(cube_seq) + want_ord)
        if 0 <= idx0 < len(cube_seq):
            pred_tid = cube_seq[idx0]["tid"]
            ord_ok = True
        else:
            ord_reason.append(f"ordinal {want_ord} out of range for {len(cube_seq)} placements")

    # Map pred_tid to execution-frame detected target GeoObject (for AnswerSheet candidate IDs)
    exec_targets = cls_exec["targets"]
    pred_exec_target_idx = None
    if pred_tid is not None and exec_targets:
        tr_xy = tracker.tracks[pred_tid].pos
        pred_exec_target_idx = int(np.argmin([float(np.linalg.norm(np.asarray(o.xy) - tr_xy)) for o in exec_targets]))
        d_snap = float(np.linalg.norm(np.asarray(exec_targets[pred_exec_target_idx].xy) - tr_xy))
    else:
        d_snap = 9.9

    # Evidence self-checks on target decision
    h_tr = tracker.health()
    # Remember SKILL.md Section 4: stills model cannot follow many swaps of look-alikes, so only treat
    # tracker health as uncertain if bijection failed, snap failed, target track had an ambiguous snap,
    # or ordinal/count failed!
    target_track_amb = bool(pred_tid is not None and tracker.tracks[pred_tid].ambiguous_events > 0)
    target_checks = [
        (ord_ok, ord_reason),
        (len(exec_targets) >= 2, [] if len(exec_targets) >= 2 else [f"too few exec targets ({len(exec_targets)})"]),
        (h_tr["bijection_ok"], [] if h_tr["bijection_ok"] else [f"tracker bijection failed ({h_tr['anchored']}/{h_tr['n_tracks']})"]),
        (d_snap < 0.045, [] if d_snap < 0.045 else [f"tracked target far from exec target (d={d_snap:.3f}m)"]),
        (not target_track_amb, [] if not target_track_amb else ["ambiguous swap snap on target track"]),
    ]
    target_ev = evc.Evidence(pred_exec_target_idx, *target_checks)

    # Decide target with FallbackLadder (needs_memory=True!)
    def ask_target():
        if not use_model or not exec_targets:
            return None
        # Build key frames around the cube's placements + final video frame
        keys = []
        if cube_seq:
            for pi, rec in enumerate(cube_seq[:4], start=1):
                k_f = max(0, min(n_vid - 1, rec["k"]))
                keys.append((f"placement #{pi} (frame {rec['src']})", rgbs[k_f]))
        elif all_placements:
            for pi, rec in enumerate(all_placements[:4], start=1):
                k_f = max(0, min(n_vid - 1, rec["k"]))
                keys.append((f"placement #{pi} (frame {rec['src']})", rgbs[k_f]))
        else:
            for ki in asr.pick_key_frames(n_vid, [], max_frames=4):
                keys.append((f"video frame {ki}", rgbs[ki]))
        moved = tracker.swap_events > 0
        hint_id = exec_targets[pred_exec_target_idx].id if pred_exec_target_idx is not None else "none"
        q_txt = (
            f"Instruction: {ctx.instruction}\n"
            f"The numbered circular pads are the current placement targets on the table. "
            f"Which single numbered target should the cube be placed on?"
        )
        ans = sheet.ask(
            q_txt, candidates=exec_targets, current=rgbs[M - 1], keys=keys,
            hint=f"tracker estimate: id {hint_id} (swaps={tracker.swap_events}, seq_len={len(cube_seq)})",
            n_answers=1, mark_keys=(not moved), blends=(not moved), crops=1, tag="target_bind",
        )
        _sync_sheet_calls(ctx, sheet)
        return ans

    target_dec = ladder.decide(
        "target_pad", needs_memory=True, evidence=target_ev,
        ask=ask_target if use_model else None,
        heuristic=(lambda: pred_exec_target_idx) if pred_exec_target_idx is not None else None,
        heuristic_keeps_memory=True,
        memory_guess=pred_exec_target_idx if pred_exec_target_idx is not None else (0 if exec_targets else None),
    )
    if target_dec.route == "model" and isinstance(target_dec.value, list) and target_dec.value:
        tid_ans = target_dec.value[0]
        final_t_idx = next((i for i, ob in enumerate(exec_targets) if ob.id == tid_ans), pred_exec_target_idx)
    else:
        final_t_idx = target_dec.value
    if final_t_idx is None or final_t_idx >= len(exec_targets):
        raise RuntimeError("no target pad resolved")

    target_xy = np.asarray(exec_targets[final_t_idx].xy, dtype=float).copy()
    # Find which tracker tid corresponds to this final_t_idx (in case model overrode pred_tid)
    final_tid = int(np.argmin([float(np.linalg.norm(tr.pos - target_xy)) for tr in tracker.tracks])) if tracker.tracks else 0

    if chosen_exec_cube is None:
        raise RuntimeError("no target cube resolved")
    cube_xy = np.asarray(chosen_exec_cube.xy, dtype=float).copy()
    cube_top = float(chosen_exec_cube.top)
    other_cubes_xy = [np.asarray(c.xy, dtype=float).copy() for i, c in enumerate(exec_cubes) if i != chosen_exec_cube_idx]
    other_targets_xy = [np.asarray(t.xy, dtype=float).copy() for i, t in enumerate(exec_targets) if i != final_t_idx]

    return {
        "parsed": parsed,
        "plane": plane,
        "E": E,
        "K": K,
        "h_range": h_range,
        "min_area": min_area,
        "med_area": med_area,
        "btn_xy": btn_xy,
        "cube_xy": cube_xy,
        "cube_top": cube_top,
        "cube_color": want_color or chosen_exec_cube.colour.get("name", ""),
        "other_cubes_xy": other_cubes_xy,
        "target_xy": target_xy,
        "other_targets_xy": other_targets_xy,
        "exec_targets": exec_targets,
        "tracker": tracker,
        "target_tid": final_tid,
        "ladder": ladder,
        "cube_dec": cube_dec,
        "target_dec": target_dec,
        "tracker_health": h_tr,
        "seq_len": len(cube_seq),
        "t_analyze_s": round(time.time() - t0, 2),
    }


def _sync_sheet_calls(ctx, sheet: asr.AnswerSheet):
    """Mirror AnswerSheet calls into ctx.calls so record.json captures every model call."""
    if sheet is None:
        return
    already = sum(1 for c in ctx.calls if c.get("kind", "").startswith("sheet:"))
    for rec in sheet.records[already:]:
        ctx.calls.append({
            "kind": f"sheet:{rec.get('tag', 'ask')}",
            "latency_s": rec.get("latency", 0.0),
            "usage": rec.get("usage", {}),
            "ok": rec.get("out") is not None,
            "error": rec.get("error"),
        })


# ---------------------------------------------------------------------------------------------------------
# Runtime Premises (checked every step without model calls)
# ---------------------------------------------------------------------------------------------------------
class TargetStillThere(Premise):
    """Premise: the chosen target pad is still at its tracked xy (resolves execution swaps without model calls!)."""
    name = "target_still_there"
    cost = 0
    stale_after = 65

    def __init__(self, field_ref: "VPOField"):
        self.f = field_ref
        self._last_motion_step = -100
        self._prev_pos = None

    def check(self, o, step: int) -> Check:
        # Once already released / retreating, target motion no longer matters
        if self.f.phase in ("release_dwell", "retreat_up", "done"):
            return Check(OK)
        # Keep live tracker running on EVERY execution step (cheap ~5ms)
        dets, sstat, had_split = fast_detect_targets(
            o.depth, o.extrinsic, self.f.K, self.f.plane, o.q, o.p, o.finger,
            self.f.live_tracker.slots, button_xy=self.f.btn_xy,
            h_range=self.f.h_range, min_area=self.f.min_area, expected_area=self.f.med_area,
        )
        self.f.live_tracker.step(self.f.live_t0 + step + 1, dets, sstat, had_split=had_split)

        tr = self.f.live_tracker.tracks[self.f.target_tid]
        step_move = float(np.linalg.norm(tr.pos - self._prev_pos)) if self._prev_pos is not None else 0.0
        self._prev_pos = tr.pos.copy()
        disp = float(np.linalg.norm(tr.pos - self.f.target_xy))
        if tr.mode == "moving":
            self._last_motion_step = step
            return Check(BROKEN, f"target track T{tr.tid} is moving (disp={disp:.3f}m)", {"pos": tr.pos.tolist()})
        # While a window is already open, report OK once target settled so the window closes cleanly after  steps!
        if self.f.monitor.win is not None:
            if step_move > 0.005:
                return Check(BROKEN, f"target track T{tr.tid} still moving (step={step_move:.3f}m)", {"pos": tr.pos.tolist()})
            return Check(OK, "target settled at new spot")
        if disp > 0.035:
            self._last_motion_step = step
            return Check(BROKEN, f"target track T{tr.tid} shifted to {tr.pos.round(3).tolist()} (disp={disp:.3f}m)",
                         {"pos": tr.pos.tolist()})
        # Also check visibility of our target's current slot
        sid = tr.slot
        if sid is not None and sid < len(sstat):
            if sstat[sid] == "present":
                return Check(OK)
            if sstat[sid] == "occluded":
                return Check(UNKNOWN, "target slot occluded by arm/cube")
            return Check(BROKEN, f"target slot S{sid} observed empty")
        return Check(UNKNOWN, "target slot unmapped")

    def resolve(self, window) -> Optional[Resolution]:
        """Resolve execution target motion directly from our live occlusion-aware tracker (0 model calls!)."""
        lt = self.f.live_tracker
        tr = lt.tracks[self.f.target_tid]
        if tr.mode == "anchored" and lt.bijection_ok() and tr.ambiguous_events == 0:
            new_xy = tr.pos.copy()
            other_xys = [t.pos.copy() for t in lt.tracks if t.tid != tr.tid]
            return Resolution(True, {"target_xy": new_xy.tolist(), "other_targets_xy": [x.tolist() for x in other_xys]},
                              "evidence:live_tracker")
        return None

    def best_guess(self, window) -> Optional[Resolution]:
        lt = self.f.live_tracker
        tr = lt.tracks[self.f.target_tid]
        other_xys = [t.pos.copy() for t in lt.tracks if t.tid != tr.tid]
        return Resolution(True, {"target_xy": tr.pos.tolist(), "other_targets_xy": [x.tolist() for x in other_xys]},
                          "best_guess:live_tracker")


class CubeStillThere(Premise):
    """Premise (active before grasp): the target cube is still near cube_xy."""
    name = "cube_still_there"
    cost = 1
    stale_after = None

    def __init__(self, field_ref: "VPOField"):
        self.f = field_ref

    def check(self, o, step: int) -> Check:
        if self.f.phase not in ("approach_cube", "pick_cube", "pre_grasp_descent"):
            return Check(OK)
        # Only check every 4 steps (and when gripper is not right on top of the cube)
        if float(np.linalg.norm(o.p[:2] - self.f.cube_xy)) < 0.085 and o.p[2] < 0.14:
            return Check(UNKNOWN, "gripper near cube")
        if step % 4 != 0:
            return Check(OK)
        # Fast depth check at cube_xy: is there a ~2.5-6cm object within 3.5cm of cube_xy?
        P = pg.backproject(o.depth, o.extrinsic, self.f.K)
        a, b, c = self.f.plane
        h = P[..., 2] - (a * P[..., 0] + b * P[..., 1] + c)
        dx = P[..., 0] - self.f.cube_xy[0]
        dy = P[..., 1] - self.f.cube_xy[1]
        near = np.isfinite(h) & (dx * dx + dy * dy <= 0.038 ** 2)
        if not near.any():
            return Check(UNKNOWN, "cube region unseen")
        hs = h[near]
        # Occluded by arm if high points (>0.07m) dominate
        if float(np.mean(hs > 0.075)) > 0.35:
            return Check(UNKNOWN, "cube occluded by arm")
        if int(np.sum((hs >= 0.022) & (hs <= 0.065))) >= 6:
            return Check(OK)
        return Check(BROKEN, f"target cube not seen near {self.f.cube_xy.round(3).tolist()}")

    def resolve(self, window) -> Optional[Resolution]:
        if not window.frames:
            return None
        _, o = window.frames[-1]
        fr = pg.frame_from_obs(o, "front")
        cls_wb = detect_scene_vpo(fr, white_balance=True, button_xy=self.f.btn_xy)
        cls_raw = detect_scene_vpo(fr, white_balance=False, button_xy=self.f.btn_xy)
        cubes_wb = cls_wb["cubes"]
        cubes_raw = cls_raw["cubes"]
        idx, _, checks = select_target_cube(cubes_wb, cubes_raw, self.f.cube_color)
        ev = evc.Evidence(idx, *checks)
        if ev.ok and idx is not None:
            new_xy = np.asarray(cubes_wb[idx].xy).tolist()
            others = [np.asarray(c.xy).tolist() for i, c in enumerate(cubes_wb) if i != idx]
            return Resolution(True, {"cube_xy": new_xy, "other_cubes_xy": others}, "evidence:reperceive_cube")
        return None

    def best_guess(self, window) -> Optional[Resolution]:
        if not window.frames:
            return Resolution(True, {"cube_xy": self.f.cube_xy.tolist()}, "best_guess:stay")
        _, o = window.frames[-1]
        fr = pg.frame_from_obs(o, "front")
        cubes = detect_scene_vpo(fr, white_balance=True, button_xy=self.f.btn_xy)["cubes"]
        if not cubes:
            return Resolution(True, {"cube_xy": self.f.cube_xy.tolist()}, "best_guess:stay")
        near = min(cubes, key=lambda c: float(np.linalg.norm(np.asarray(c.xy) - self.f.cube_xy)))
        others = [np.asarray(c.xy).tolist() for c in cubes if c is not near]
        return Resolution(True, {"cube_xy": np.asarray(near.xy).tolist(), "other_cubes_xy": others}, "best_guess:nearest_cube")


# ---------------------------------------------------------------------------------------------------------
# Potential-field controller for VideoPlaceOrder
# ---------------------------------------------------------------------------------------------------------
class VPOField:
    """Staged potential-field controller for VideoPlaceOrder with live premise monitoring and Plus retreat."""

    def __init__(self, ctx, ev: dict, sheet: Optional[asr.AnswerSheet], variant: str = "plus"):
        self.ctx = ctx
        self.log = ctx.log
        self.sheet = sheet
        self.variant = variant
        self.plane = ev["plane"]
        self.K = ev["K"]
        self.h_range = ev["h_range"]
        self.min_area = ev["min_area"]
        self.med_area = ev["med_area"]
        self.btn_xy = ev["btn_xy"]

        self.cube_xy = ev["cube_xy"].copy()
        self.cube_top = float(ev["cube_top"])
        self.cube_color = ev["cube_color"]
        self.other_cubes_xy = [x.copy() for x in ev["other_cubes_xy"]]
        self.target_xy = ev["target_xy"].copy()
        self.other_targets_xy = [x.copy() for x in ev["other_targets_xy"]]

        self.live_tracker: SlotTargetTracker = ev["tracker"]
        self.live_t0 = int(self.live_tracker.last_t)
        self.target_tid = int(ev["target_tid"])
        self.ladder: retry.FallbackLadder = ev["ladder"]
        self.fail_counter = retry.FailureCounter(reperceive_after=2, give_up_after=5, log=ctx.log)

        self.phase = "approach_cube"
        self.phase_steps = 0
        self.hover_steps = 0
        self.grasp_hold_steps = 0
        self.empty_close_steps = 0
        self.retry_offset = np.zeros(2)
        self.dwell_steps = 0
        self.release_p = None
        self.hover_triggers = 0
        self.grasp_retries = 0
        self.drop_recoveries = 0
        self.place_fallback_triggers = 0
        self.rebuilds = 0
        self._changed = True
        self._stage = None

        self.monitor = PremiseMonitor(
            [TargetStillThere(self), CubeStillThere(self)],
            step_limit=ctx.step_limit,
            reserve=int(ctx.opts.get("reserve_steps", 130)),
            quiet=8,
            quiet_max=55,
            keep_every=2,
            max_frames=120,
            max_rebuilds=2,
            rebuild=self._rebuild,
            on_resolved=self._on_resolved,
            log=ctx.log,
            trace=ctx.trace,
        )
        self._build_stage()

    # ---- fresh bumps per stage (NEVER share Bump objects between stages!)
    def _pick_bumps(self) -> list:
        bumps = []
        for i, xy in enumerate(self.other_cubes_xy):
            bumps.append(Bump(f"other_cube_{i}", np.array([xy[0], xy[1], 0.03]), np.array([0.045, 0.045, 0.065]), weight=1.5))
        if self.btn_xy is not None:
            bumps.append(Bump("button", np.array([self.btn_xy[0], self.btn_xy[1], 0.03]), np.array([0.055, 0.055, 0.065]), weight=1.5))
        return bumps

    def _place_bumps(self) -> list:
        bumps = []
        for i, xy in enumerate(self.other_targets_xy):
            bumps.append(Bump(f"other_target_{i}", np.array([xy[0], xy[1], 0.02]), np.array([0.050, 0.050, 0.065]), weight=1.5))
        for i, xy in enumerate(self.other_cubes_xy):
            bumps.append(Bump(f"other_cube_{i}", np.array([xy[0], xy[1], 0.03]), np.array([0.042, 0.042, 0.065]), weight=1.5))
        if self.btn_xy is not None:
            bumps.append(Bump("button", np.array([self.btn_xy[0], self.btn_xy[1], 0.03]), np.array([0.055, 0.055, 0.065]), weight=1.5))
        return bumps

    def _pick_prompt(self) -> str:
        # Original RoboMME subgoal prompt pi0.5 was trained on!
        return "pick up the cube"

    def _place_prompt(self) -> str:
        return "place the cube onto the correct target"

    def _build_stage(self):
        cxy = self.cube_xy + self.retry_offset
        txy = self.target_xy
        grasp_z = max(0.018, self.cube_top * 0.50)

        if self.phase == "approach_cube":
            g = np.array([cxy[0], cxy[1], 0.14])
            self._stage = Stage(
                "approach_cube", g, [0.020, 0.020, 0.025],
                Workspace(g, 0.0, -1.0), self._pick_bumps(),
                prompt=self._pick_prompt(), gripper=1.0, transit_z=0.20,
            )
        elif self.phase == "pick_cube":
            g = np.array([cxy[0], cxy[1], grasp_z])
            self._stage = Stage(
                "pick_cube", g, [0.020, 0.020, 0.025],
                Workspace(g, 0.055, 0.21, guard=0.15), self._pick_bumps(),
                prompt=self._pick_prompt(), gripper=None, transit_z=0.18,
            )
        elif self.phase == "pre_grasp_descent":
            # Hover-bound channel-potential descent to pre-grasp height (open gripper, hands closing back to policy)
            g = np.array([cxy[0], cxy[1], max(0.026, grasp_z + 0.008)])
            self._stage = Stage(
                "pre_grasp_descent", g, [0.015, 0.015, 0.015],
                Workspace(g, 0.0, -1.0), self._pick_bumps(),
                prompt=self._pick_prompt(), gripper=1.0, transit_z=0.18,
            )
        elif self.phase == "lift_cube":
            g = np.array([cxy[0], cxy[1], 0.16])
            self._stage = Stage(
                "lift_cube", g, [0.020, 0.020, 0.020],
                Workspace(g, 0.0, -1.0), [],
                prompt=self._place_prompt(), gripper=-1.0, transit_z=0.20,
            )
        elif self.phase == "carry_to_target":
            g = np.array([txy[0], txy[1], 0.15])
            self._stage = Stage(
                "carry_to_target", g, [0.020, 0.020, 0.025],
                Workspace(g, 0.0, -1.0), self._place_bumps(),
                prompt=self._place_prompt(), gripper=-1.0, transit_z=0.20,
            )
        elif self.phase == "place_on_target":
            g = np.array([txy[0], txy[1], 0.022])
            self._stage = Stage(
                "place_on_target", g, [0.018, 0.018, 0.020],
                Workspace(g, 0.032, 0.18, guard=0.12), self._place_bumps(),
                prompt=self._place_prompt(), gripper=-1.0, transit_z=0.18,
            )
        elif self.phase == "lower_to_target":
            g = np.array([txy[0], txy[1], 0.020])
            self._stage = Stage(
                "lower_to_target", g, [0.015, 0.015, 0.015],
                Workspace(g, 0.0, -1.0), self._place_bumps(),
                prompt=self._place_prompt(), gripper=-1.0, transit_z=0.18,
            )
        elif self.phase == "release_dwell":
            rp = self.release_p if self.release_p is not None else np.array([txy[0], txy[1], 0.020])
            g = np.array([rp[0], rp[1], max(0.018, rp[2])])
            self._stage = Stage(
                "release_dwell", g, [0.015, 0.015, 0.015],
                Workspace(g, 0.0, -1.0), [],
                prompt=self._place_prompt(), gripper=1.0, transit_z=0.18,
            )
        elif self.phase == "retreat_up":
            rp = self.release_p if self.release_p is not None else np.array([txy[0], txy[1], 0.020])
            g = np.array([rp[0], rp[1], 0.16])
            self._stage = Stage(
                "retreat_up", g, [0.015, 0.015, 0.015],
                Workspace(g, 0.0, -1.0), [],
                prompt=self._place_prompt(), gripper=1.0, transit_z=0.18,
            )
        else:  # done
            rp = self.release_p if self.release_p is not None else np.array([txy[0], txy[1], 0.16])
            g = np.array([rp[0], rp[1], 0.16])
            self._stage = Stage(
                "done", g, [0.020, 0.020, 0.020],
                Workspace(g, 0.0, -1.0), [],
                prompt=self._place_prompt(), gripper=1.0, transit_z=0.18,
            )

    def _enter(self, new_phase: str):
        self.phase = new_phase
        self.phase_steps = 0
        self.hover_steps = 0
        self.grasp_hold_steps = 0
        self.empty_close_steps = 0
        if new_phase == "release_dwell":
            self.dwell_steps = 0
        self._build_stage()
        self._changed = True

    # ---- Premise monitor callbacks
    def _rebuild(self, window, info):
        if self.variant == "no_model" or self.sheet is None or not window.frames:
            return None
        self.rebuilds += 1
        _, o_last = window.frames[-1]
        fr = pg.frame_from_obs(o_last, "front")
        cls = detect_scene_vpo(fr, white_balance=True, button_xy=self.btn_xy)
        broken = set(info.get("broken", []))
        out = {}

        if "target_still_there" in broken and cls["targets"]:
            keys = [(f"step {s}", ob.rgb) for s, ob in window.frames[::max(1, len(window.frames) // 3)][:3]]
            ans = self.sheet.ask(
                f"The placement targets moved during execution. Instruction: {self.ctx.instruction}\n"
                f"Which numbered target pad is now the target we were aiming for?",
                candidates=cls["targets"], current=o_last.rgb, keys=keys,
                hint=f"live tracker estimate: {self.live_tracker.tracks[self.target_tid].pos.round(3).tolist()}",
                n_answers=1, mark_keys=False, blends=False, crops=1, tag="rebuild_target",
            )
            _sync_sheet_calls(self.ctx, self.sheet)
            if ans.ok and ans.ids:
                cid = ans.ids[0]
                chosen = next((t for t in cls["targets"] if t.id == cid), None)
                if chosen is not None:
                    others = [np.asarray(t.xy).tolist() for t in cls["targets"] if t is not chosen]
                    out["target_still_there"] = Resolution(
                        True, {"target_xy": np.asarray(chosen.xy).tolist(), "other_targets_xy": others}, "model:answer_sheet",
                    )

        if "cube_still_there" in broken and cls["cubes"]:
            keys = [(f"step {s}", ob.rgb) for s, ob in window.frames[:2]]
            ans = self.sheet.ask(
                f"The target cube moved during execution. Instruction: {self.ctx.instruction}\n"
                f"Which numbered cube is the {self.cube_color} target cube now?",
                candidates=cls["cubes"], current=o_last.rgb, keys=keys,
                hint=f"old xy: {self.cube_xy.round(3).tolist()}",
                n_answers=1, mark_keys=False, blends=False, crops=1, tag="rebuild_cube",
            )
            _sync_sheet_calls(self.ctx, self.sheet)
            if ans.ok and ans.ids:
                cid = ans.ids[0]
                chosen = next((c for c in cls["cubes"] if c.id == cid), None)
                if chosen is not None:
                    others = [np.asarray(c.xy).tolist() for c in cls["cubes"] if c is not chosen]
                    out["cube_still_there"] = Resolution(
                        True, {"cube_xy": np.asarray(chosen.xy).tolist(), "other_cubes_xy": others}, "model:answer_sheet",
                    )
        return out or None

    def _on_resolved(self, name: str, r: Resolution):
        if not r.decided or not isinstance(r.value, dict):
            return
        if name == "target_still_there" and "target_xy" in r.value:
            self.target_xy = np.asarray(r.value["target_xy"], dtype=float)[:2]
            if "other_targets_xy" in r.value:
                self.other_targets_xy = [np.asarray(x, dtype=float)[:2] for x in r.value["other_targets_xy"]]
            # Re-bind target_tid to closest track
            if self.live_tracker.tracks:
                self.target_tid = int(np.argmin([float(np.linalg.norm(t.pos - self.target_xy)) for t in self.live_tracker.tracks]))
            self.phase_steps = 0
            if self.phase in ("place_on_target", "lower_to_target"):
                self._enter("carry_to_target")
            else:
                self._build_stage()
                self._changed = True
        elif name == "cube_still_there" and "cube_xy" in r.value:
            self.cube_xy = np.asarray(r.value["cube_xy"], dtype=float)[:2]
            if "other_cubes_xy" in r.value:
                self.other_cubes_xy = [np.asarray(x, dtype=float)[:2] for x in r.value["other_cubes_xy"]]
            self.retry_offset = np.zeros(2)
            if self.phase in ("pick_cube", "pre_grasp_descent"):
                self._enter("approach_cube")
            else:
                self._build_stage()
                self._changed = True

    def _reperceive_cube(self, o) -> bool:
        """Re-localize the target cube from current front observation (e.g., after grasp miss or drop)."""
        fr = pg.frame_from_obs(o, "front")
        cls_wb = detect_scene_vpo(fr, white_balance=True, button_xy=self.btn_xy)
        cls_raw = detect_scene_vpo(fr, white_balance=False, button_xy=self.btn_xy)
        cubes_wb = cls_wb["cubes"]
        cubes_raw = cls_raw["cubes"]
        idx, _, checks = select_target_cube(cubes_wb, cubes_raw, self.cube_color)
        if idx is not None:
            self.cube_xy = np.asarray(cubes_wb[idx].xy, dtype=float).copy()
            self.cube_top = float(cubes_wb[idx].top)
            self.other_cubes_xy = [np.asarray(c.xy, dtype=float).copy() for i, c in enumerate(cubes_wb) if i != idx]
            return True
        return False

    # ---- Runtime interface
    def stage(self) -> Stage:
        return self._stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def forced_plan(self, o):
        """Channel-potential field motion for non-contact transit, pre-grasp descent, release dwell & retreat."""
        # Hold safely at transit height if a premise window is holding during placement
        if self.monitor.hold and self.phase in ("carry_to_target", "place_on_target", "lower_to_target"):
            hold_stage = Stage(
                "hold_wait", np.array([o.p[0], o.p[1], max(0.16, float(o.p[2]))]),
                [0.02, 0.02, 0.02], Workspace(o.p, 0.0, -1.0), [], gripper=-1.0,
            )
            pts, _ = correction_path(hold_stage, o.p, 8, max_step=0.010)
            return {"name": "premise_hold", "points": pts, "grippers": [-1.0] * len(pts)}

        if self.phase in ("approach_cube", "pre_grasp_descent", "lift_cube", "carry_to_target", "lower_to_target"):
            n_steps = 10 if self.phase in ("pre_grasp_descent", "lower_to_target") else 12
            max_step = 0.010 if self.phase in ("pre_grasp_descent", "lower_to_target") else 0.014
            pts, _ = correction_path(self._stage, o.p, n_steps, max_step=max_step)
            grip = float(self._stage.gripper)
            return {"name": f"channel_{self.phase}", "points": pts, "grippers": [grip] * len(pts)}

        if self.phase == "release_dwell":
            # Open gripper cleanly over target and dwell (matching expert +10 steps open before lifting)
            pts = np.repeat(self._stage.goal[None, :], 6, axis=0)
            return {"name": "channel_release_dwell", "points": pts, "grippers": [1.0] * 6}

        if self.phase in ("retreat_up", "done"):
            pts, _ = correction_path(self._stage, o.p, 12, max_step=0.012)
            return {"name": f"channel_{self.phase}", "points": pts, "grippers": [1.0] * len(pts)}

        return None

    def gripper(self, o, cmd: float) -> float:
        """Gripper safety guard: protect carried cube and forbid premature drop onto wrong targets."""
        if self.phase in ("approach_cube", "pre_grasp_descent", "release_dwell", "retreat_up", "done"):
            return 1.0
        if self.phase in ("lift_cube", "carry_to_target", "lower_to_target"):
            return -1.0
        if self.phase == "place_on_target":
            dist_xy = float(np.linalg.norm(o.p[:2] - self.target_xy))
            if self.monitor.hold or dist_xy > 0.032 or o.p[2] > 0.065:
                return -1.0
            return cmd
        # pick_cube: full control stays with the policy!
        return cmd

    def update(self, o) -> list:
        ev = []
        self.monitor.update(o, o.step)
        if not self.monitor.hold:
            self.phase_steps += 1

        cxy = self.cube_xy + self.retry_offset
        dist_cube = float(np.linalg.norm(o.p[:2] - cxy))
        dist_targ = float(np.linalg.norm(o.p[:2] - self.target_xy))
        holding = (0.010 <= o.finger <= 0.031)
        empty_closed = (o.finger < 0.008)
        open_now = (o.finger >= 0.034)
        steps_left = (self.ctx.step_limit - o.step) if self.ctx.step_limit else 999

        if self.phase == "approach_cube":
            if dist_cube < 0.025 and abs(o.p[2] - 0.14) < 0.030:
                self._enter("pick_cube")
                ev.append("approach_cube -> pick_cube")
            elif self.phase_steps >= 55:
                self._enter("pick_cube")
                ev.append("approach_cube timeout -> pick_cube")

        elif self.phase == "pick_cube":
            # 1) Confirmed lift by policy (object clearly above 5cm evaluator threshold!)
            if holding and o.p[2] >= 0.068:
                self.fail_counter.success("cube")
                self._enter("lift_cube")
                ev.append(f"pick confirmed (z={o.p[2]:.3f}, w={o.finger:.4f}) -> lift_cube")
            # 2) Policy grasped cube low on table and holds it steady -> field lifts safely!
            elif holding and o.cmd_gripper < 0 and dist_cube < 0.055 and o.p[2] <= 0.058:
                self.grasp_hold_steps += 1
                if self.grasp_hold_steps >= 8:
                    self.fail_counter.success("cube")
                    self._enter("lift_cube")
                    ev.append(f"low grasp confirmed (z={o.p[2]:.3f}, w={o.finger:.4f}) -> lift_cube")
            else:
                self.grasp_hold_steps = 0

            # 3) Empty close detection -> retry with re-perception and changed approach!
            if empty_closed and o.cmd_gripper < 0:
                self.empty_close_steps += 1
            else:
                self.empty_close_steps = 0

            if self.empty_close_steps >= 8:
                self.grasp_retries += 1
                act = self.fail_counter.fail("cube", approach=f"retry_{self.grasp_retries}", why="gripper closed empty")
                self._reperceive_cube(o)
                # Alternate small xy micro-offset on retries so we never repeat an identical failing attempt
                offsets = [np.array([0.0, 0.0]), np.array([0.008, 0.0]), np.array([-0.008, 0.0]), np.array([0.0, 0.008])]
                self.retry_offset = offsets[self.grasp_retries % len(offsets)]
                self._enter("approach_cube")
                ev.append(f"grasp miss ({act}) -> reperceive & approach_cube")
            else:
                # 4) Hover bound (SKILL.md Section 7 lesson #2): if policy hovers over target without descending
                if o.p[2] > 0.070 and dist_cube < 0.065:
                    self.hover_steps += 1
                else:
                    self.hover_steps = max(0, self.hover_steps - 2)
                hover_cap = 35 if steps_left < 220 else 48
                if self.hover_steps >= hover_cap:
                    self.hover_triggers += 1
                    self._reperceive_cube(o)
                    self._enter("pre_grasp_descent")
                    ev.append(f"hover bound ({hover_cap} steps) -> pre_grasp_descent")

        elif self.phase == "pre_grasp_descent":
            # Descend open gripper to pre-grasp height, then hand closing right back to policy!
            if (o.p[2] <= max(0.034, self.cube_top * 0.50 + 0.015) and dist_cube < 0.025) or self.phase_steps >= 28:
                self._enter("pick_cube")
                ev.append(f"pre_grasp_descent done (z={o.p[2]:.3f}) -> pick_cube")

        elif self.phase == "lift_cube":
            if empty_closed and self.phase_steps >= 6:
                self.drop_recoveries += 1
                self._reperceive_cube(o)
                self._enter("approach_cube")
                ev.append("lost cube during lift -> approach_cube")
            elif o.p[2] >= 0.135 or self.phase_steps >= 24:
                self._enter("carry_to_target")
                ev.append(f"lift_cube done (z={o.p[2]:.3f}) -> carry_to_target")

        elif self.phase == "carry_to_target":
            if empty_closed and self.phase_steps >= 8:
                self.drop_recoveries += 1
                self._reperceive_cube(o)
                self._enter("approach_cube")
                ev.append("dropped cube during carry -> approach_cube")
            elif not self.monitor.hold and dist_targ < 0.024 and o.p[2] <= 0.175:
                # If steps are tight, go straight to lower_to_target; else let policy place first!
                if steps_left < 85:
                    self.place_fallback_triggers += 1
                    self._enter("lower_to_target")
                    ev.append("carry_to_target (tight budget) -> lower_to_target")
                else:
                    self._enter("place_on_target")
                    ev.append("carry_to_target -> place_on_target")
            elif not self.monitor.hold and self.phase_steps >= 65:
                self._enter("lower_to_target")
                ev.append("carry_to_target timeout -> lower_to_target")

        elif self.phase == "place_on_target":
            if open_now and dist_targ <= 0.045 and o.p[2] <= 0.060:
                self.release_p = o.p.copy()
                self._enter("release_dwell")
                ev.append(f"policy released cube on target (d={dist_targ:.3f}, z={o.p[2]:.3f}) -> release_dwell")
            elif not self.monitor.hold and (self.phase_steps >= 45 or steps_left < 65):
                psteps = self.phase_steps
                self.place_fallback_triggers += 1
                self._enter("lower_to_target")
                ev.append(f"place_on_target timeout ({psteps} steps) -> lower_to_target")

        elif self.phase == "lower_to_target":
            if not self.monitor.hold:
                if (dist_targ < 0.024 and o.p[2] <= 0.028) or (self.phase_steps >= 28 and dist_targ <= 0.042):
                    self.release_p = o.p.copy()
                    self._enter("release_dwell")
                    ev.append(f"lower_to_target reached (d={dist_targ:.3f}, z={o.p[2]:.3f}) -> release_dwell")
                elif self.phase_steps >= 28 and dist_targ > 0.042:
                    self._enter("carry_to_target")
                    ev.append(f"lower_to_target too far (d={dist_targ:.3f}) -> carry_to_target")

        elif self.phase == "release_dwell":
            if open_now:
                self.dwell_steps += 1
            if self.dwell_steps >= 10 or self.phase_steps >= 22:
                self._enter("retreat_up")
                ev.append(f"release_dwell done (w={o.finger:.4f}) -> retreat_up")

        elif self.phase == "retreat_up":
            if o.p[2] >= 0.140 or self.phase_steps >= 30:
                self._enter("done")
                ev.append(f"retreat_up done (z={o.p[2]:.3f}) -> done")

        return ev

    def ledger(self) -> dict:
        return {
            "stage": self.phase,
            "cube_xy": self.cube_xy.round(4).tolist(),
            "target_xy": self.target_xy.round(4).tolist(),
            "target_tid": self.target_tid,
            "hover_triggers": self.hover_triggers,
            "grasp_retries": self.grasp_retries,
            "drop_recoveries": self.drop_recoveries,
            "place_fallback_triggers": self.place_fallback_triggers,
            "rebuilds": self.rebuilds,
            "fallbacks": self.ladder.counts(),
            "failures": self.fail_counter.summary(),
            "tracker": self.live_tracker.health(),
            "sheet": self.sheet.stats() if self.sheet is not None else {},
            "premises": self.monitor.ledger(),
        }


# ---------------------------------------------------------------------------------------------------------
# Entry point called by plus_run.py
# ---------------------------------------------------------------------------------------------------------
def build_plus(ctx) -> VPOField:
    variant = os.environ.get("COMPASS_VPO_VARIANT") or os.environ.get("COMPASS_VARIANT") or "plus"
    max_calls = int(ctx.opts.get("max_model_calls", 4))
    sheet = asr.AnswerSheet(
        max_calls=max_calls,
        max_seconds=240,
        timeout=95,
        retries=0,           # 1 attempt per call so a backend stall never violates the 180s progress limit
        cache_dir=ctx.out / "looks",
        log=ctx.log,
    )
    ev = analyze_video_evidence(ctx, sheet=sheet, variant=variant)
    ctx.log(
        f"vpo build_plus ready in {ev['t_analyze_s']}s: cube={ev['cube_color']}@{ev['cube_xy'].round(3).tolist()} "
        f"-> target=T{ev['target_tid']}@{ev['target_xy'].round(3).tolist()} "
        f"(cube_route={ev['cube_dec'].route}, target_route={ev['target_dec'].route}, variant={variant})"
    )
    return VPOField(ctx, ev, sheet=sheet, variant=variant)
