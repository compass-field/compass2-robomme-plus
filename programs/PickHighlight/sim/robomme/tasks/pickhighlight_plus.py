"""Compass2 fine skill for RoboMME-Plus PickHighlight.

Control uses only observations (front/wrist RGB-D, camera extrinsics), robot state and the instruction.
No simulator ground truth is ever read.

Architecture:
1. Initial scene perception (t=0): two-pass geometry-first detection (tasks/plus_geo.py) on front + wrist
   views: pass 1 (default) identifies the whole button (~50 cm^2, top ~0.033 m); pass 2 drops the button
   and detects all cubes (~19 cm^2, top ~0.040 m, splitting flush pairs with expected_area=0.0019).
2. Early highlight capture (observe_highlights): robot stays high (z >= 0.45 m) for unobstructed viewing
   while a world-space annulus detector measures BOTH physical highlight-disk elevation (dz ~ 10 mm,
   illumination-invariant) AND white/brightness delta vs t=0. Evidence self-checks verify count & score
   margin; only ambiguous/occluded cases call AnswerSheet.ask on the peak highlight frame.
3. Per-step multi-object cube tracker (CubeTracker): fast (~10 ms/step) masked-depth heightmap detector +
   constant-velocity Hungarian assignment with stationary-vs-moving gating (tight 3.2 cm gate when
   stationary so arm-occluded cubes never jump), held-cube detection exclusion, robot-occlusion awareness,
   soft RGB tie-breaking, and explicit identity-uncertainty flagging across periodic rearrangements.
4. Premise monitor (tasks/premises.py):
   - SceneStationary: detects active cube rearrangements, holds irreversible actions and retreats arm high
     (z >= 0.34 m) for zero-occlusion tracking until settled, resolving from tracker evidence (0 model calls)
     or falling back to AnswerSheet when identities are uncertain.
   - TargetStillThere: checks target proximity during approach/grasp, rebuilding stages/bumps on displacement.
5. Potential-field stages (field.py): fresh per-stage non-target bumps (never shared), channel-potential
   button presses (closed gripper, matching expert), policy contact grasps inside guarded W_k with
   wrong-object gripper guard and hover-bounded open-gripper pre-grasp descent, confirmed lift (>0.125 m),
   safe clear-spot placement (>= 9.5 cm from button), and final stop-button press.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from field import Bump, Stage, Workspace
from tasks import answer_sheet as asr
from tasks import evidence_check as ec
from tasks import plus_geo as pg
from tasks import plus_retry as pr
from tasks.premises import BROKEN, OK, UNKNOWN, Check, Premise, PremiseMonitor, Resolution
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="PickHighlight",
    build_plus="tasks.pickhighlight_plus:build_plus",
    skill="pickhighlight",
    injector="tools.ph.inject:make",
    opts={"max_model_calls": 4, "reserve_steps": 160},
)

STD_POLICY_COLORS = {"red", "blue", "green"}


# ---------------------------------------------------------------------------------------------------------
# Geometry & detection helpers (no ground truth)
# ---------------------------------------------------------------------------------------------------------
def _backproject(depth_mm: np.ndarray, extrinsic: np.ndarray, K: Optional[np.ndarray] = None) -> np.ndarray:
    """Back-project depth (mm, HxW) into world XYZ (H, W, 3) in metres."""
    d = np.asarray(depth_mm, dtype=np.float64).squeeze()
    H, W = d.shape[:2]
    if K is None:
        f = W / 2.0
        cx, cy = W / 2.0, H / 2.0
        fx = fy = f
    else:
        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    z = d / 1000.0
    v, u = np.mgrid[0:H, 0:W]
    Pc = np.stack([(u - cx) * z / fx, (v - cy) * z / fy, z], axis=-1)
    R = np.asarray(extrinsic[:3, :3], dtype=np.float64)
    t = np.asarray(extrinsic[:3, 3], dtype=np.float64)
    return (Pc - t) @ R


def _plane_z(plane, x, y):
    return plane[0] * x + plane[1] * y + plane[2]


def _make_bumps(
    cube_xys: list[np.ndarray],
    btn_xy: Optional[np.ndarray] = None,
    exclude_xy: Optional[np.ndarray] = None,
    exclude_r: float = 0.038,
    cube_half=(0.025, 0.025, 0.040),
    btn_half=(0.038, 0.038, 0.040),
    weight: float = 1.6,
) -> list[Bump]:
    """Always construct FRESH Bump objects per stage (Stage.__post_init__ mutates bump.kappa in place)."""
    bumps = []
    for i, xy in enumerate(cube_xys):
        xy = np.asarray(xy, dtype=float)[:2]
        if exclude_xy is not None and np.linalg.norm(xy - exclude_xy[:2]) < exclude_r:
            continue
        bumps.append(Bump(f"cube_{i}", np.array([xy[0], xy[1], 0.020]), np.array(cube_half, dtype=float), weight=weight))
    if btn_xy is not None:
        bxy = np.asarray(btn_xy, dtype=float)[:2]
        if exclude_xy is None or np.linalg.norm(bxy - exclude_xy[:2]) >= exclude_r + 0.015:
            bumps.append(Bump("button", np.array([bxy[0], bxy[1], 0.020]), np.array(btn_half, dtype=float), weight=weight))
    return bumps


def _fast_cubes_with_rgb(
    o,
    plane: tuple,
    btn_xy: np.ndarray,
    cell: float = 0.005,
    x_range=(-0.44, 0.30),
    y_range=(-0.38, 0.38),
    h_lo: float = 0.022,
    h_hi: float = 0.075,
    expected_area: float = 0.0019,
):
    """Fast (~10 ms) masked-depth cube detector on the front camera with aliasing fill."""
    d = np.asarray(o.depth, dtype=np.float64).squeeze()
    Pw = _backproject(d, o.extrinsic)
    z = d / 1000.0
    h = Pw[..., 2] - _plane_z(plane, Pw[..., 0], Pw[..., 1])
    inside = (
        (z > 0.05)
        & np.all(np.isfinite(Pw), axis=-1)
        & (Pw[..., 0] > x_range[0])
        & (Pw[..., 0] < x_range[1])
        & (Pw[..., 1] > y_range[0])
        & (Pw[..., 1] < y_range[1])
    )
    cand = inside & (h > h_lo) & (h < h_hi)
    pts = Pw[cand]
    if len(pts) == 0:
        return [], np.zeros(0, dtype=bool)
    rgbs = np.asarray(o.rgb, dtype=np.float32)[cand]
    eef6 = np.concatenate([np.asarray(o.p, dtype=float), np.asarray(getattr(o, "rpy", np.zeros(3)), dtype=float)])
    rob = pg.robot_mask(pts[None, :, :], o.q, eef=eef6, finger=o.finger, margin=0.015)[0]
    pts = pts[~rob]
    rgbs = rgbs[~rob]
    if len(pts) == 0:
        return [], rob

    nx = int(np.ceil((x_range[1] - x_range[0]) / cell))
    ny = int(np.ceil((y_range[1] - y_range[0]) / cell))
    # Build seen mask from all inside pixels below h_hi (table + cubes) so aliasing gaps fill without bridging wide shadows
    table_seen = inside & (h > -0.04) & (h < h_hi)
    ts_pts = Pw[table_seen]
    s_ix = np.clip(((ts_pts[:, 0] - x_range[0]) / cell).astype(int), 0, nx - 1)
    s_iy = np.clip(((ts_pts[:, 1] - y_range[0]) / cell).astype(int), 0, ny - 1)
    seen = np.zeros((nx, ny), dtype=bool)
    seen[s_ix, s_iy] = True

    ix = np.clip(((pts[:, 0] - x_range[0]) / cell).astype(int), 0, nx - 1)
    iy = np.clip(((pts[:, 1] - y_range[0]) / cell).astype(int), 0, ny - 1)
    occ = np.zeros((nx, ny), dtype=bool)
    occ[ix, iy] = True
    # Fill 1-cell perspective-aliasing gaps between cube pixels (matches plus_geo.py)
    k3 = np.ones((3, 3))
    opp = (np.roll(occ, 1, 0) & np.roll(occ, -1, 0)) | (np.roll(occ, 1, 1) & np.roll(occ, -1, 1))
    occ = occ | (opp & ~seen)
    occ = occ | (ndimage.binary_closing(occ, structure=k3) & ~seen)
    lab, nlab = ndimage.label(occ, structure=k3)
    pt_lab = lab[ix, iy]
    out = []
    for k in range(1, nlab + 1):
        xs, ys = np.where(lab == k)
        area = len(xs) * cell * cell
        if area < 0.00035:
            continue
        cx = x_range[0] + (xs.mean() + 0.5) * cell
        cy = y_range[0] + (ys.mean() + 0.5) * cell
        if btn_xy is not None and math.hypot(cx - btn_xy[0], cy - btn_xy[1]) < 0.036:
            continue
        mask_k = pt_lab == k
        col = np.median(rgbs[mask_k], axis=0) if mask_k.any() else np.zeros(3)
        if area > expected_area * 1.65:
            n_split = max(2, int(round(area / expected_area)))
            cpts = np.stack([x_range[0] + (xs + 0.5) * cell, y_range[0] + (ys + 0.5) * cell], axis=1)
            centers = [cpts[0]]
            for _ in range(n_split - 1):
                dd = np.min([np.linalg.norm(cpts - c, axis=1) for c in centers], axis=0)
                centers.append(cpts[int(np.argmax(dd))])
            centers = np.array(centers)
            lbl = np.zeros(len(cpts), dtype=int)
            for _ in range(5):
                lbl = np.argmin(np.linalg.norm(cpts[:, None, :] - centers[None, :, :], axis=-1), axis=1)
                for j in range(n_split):
                    if (lbl == j).any():
                        centers[j] = cpts[lbl == j].mean(axis=0)
            p_k = pts[mask_k, :2]
            r_k = rgbs[mask_k]
            p_lbl = np.argmin(np.linalg.norm(p_k[:, None, :] - centers[None, :, :], axis=-1), axis=1)
            for j in range(n_split):
                a_j = float((lbl == j).sum() * cell * cell)
                if a_j >= 0.00035:
                    if btn_xy is not None and math.hypot(centers[j][0] - btn_xy[0], centers[j][1] - btn_xy[1]) < 0.036:
                        continue
                    cj = np.median(r_k[p_lbl == j], axis=0) if (p_lbl == j).any() else col
                    out.append((centers[j].copy(), a_j, cj))
        else:
            out.append((np.array([cx, cy], dtype=float), float(area), col))
    return out, rob


def _detect_button_and_cubes(fr_front: pg.Frame, fr_wrist: Optional[pg.Frame] = None):
    """Two-pass geometry-first separation: pass 1 (default) finds whole button; pass 2 drops button & splits flush cubes."""
    sc_front = pg.detect(fr_front)
    objs = list(sc_front.objects)
    if not objs:
        return None, [], sc_front
    btn_cands = [o for o in objs if o.area >= 0.0032 and o.top <= 0.046]
    if btn_cands:
        btn = max(btn_cands, key=lambda o: (o.area - 0.05 * abs(o.top - 0.033)))
    else:
        btn = max(objs, key=lambda o: (o.area, -o.top))
    btn_xy = np.asarray(btn.xy, dtype=float).copy()

    # Refine button xy from wrist view at t=0 (top-down, minimal perspective bias)
    if fr_wrist is not None:
        try:
            sc_w = pg.detect(fr_wrist)
            w_btns = [o for o in sc_w.objects if o.area >= 0.0032 and np.linalg.norm(np.asarray(o.xy) - btn_xy) < 0.045]
            if w_btns:
                wb = min(w_btns, key=lambda o: np.linalg.norm(np.asarray(o.xy) - btn_xy))
                btn_xy = 0.5 * btn_xy + 0.5 * np.asarray(wb.xy, dtype=float)
        except Exception:  # noqa: BLE001
            pass

    # Pass 2: drop the button disc and detect cubes with expected_area splitting (in case 2 cubes touch flush)
    sc_cubes = pg.detect(fr_front, drop_xy=[(btn_xy.tolist(), 0.048)], expected_area=0.0019)
    cubes = [
        o for o in sc_cubes.objects
        if 0.0005 <= o.area <= 0.0040 and 0.020 <= o.top <= 0.070
        and np.linalg.norm(np.asarray(o.xy) - btn_xy) >= 0.045
    ]
    return btn_xy, cubes, sc_front, sc_cubes


# ---------------------------------------------------------------------------------------------------------
# Per-step Multi-Object Cube Tracker & Highlight Observer
# ---------------------------------------------------------------------------------------------------------
@dataclass
class CubeTrack:
    tid: int
    xy: np.ndarray
    rgb: np.ndarray
    color_name: str = "cube"
    vel: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=float))
    unseen: int = 0
    occluded_by_robot: bool = False
    highlighted: bool = False
    hl_votes: int = 0
    hl_max_dz: float = 0.0
    hl_max_bf: float = 0.0
    picked: bool = False
    pick_attempts: int = 0
    uncertain_id: bool = False
    last_disp: float = 0.0


class CubeTracker:
    """Per-step geometry-first tracker for all cubes across rearrangements & robot occlusions."""

    def __init__(self, cubes0: list[pg.GeoObject], plane: tuple, btn_xy: np.ndarray, o0):
        self.plane = plane
        self.btn_xy = np.asarray(btn_xy, dtype=float).copy()
        self.tracks: dict[int, CubeTrack] = {}
        dets0, _ = _fast_cubes_with_rgb(o0, plane, btn_xy)
        for i, c in enumerate(cubes0):
            xy = np.asarray(c.xy, dtype=float).copy()
            col = np.asarray(c.colour.get("rgb", [128, 128, 128]), dtype=np.float32)
            if dets0:
                j = min(range(len(dets0)), key=lambda k: np.linalg.norm(dets0[k][0] - xy))
                if np.linalg.norm(dets0[j][0] - xy) < 0.03:
                    col = dets0[j][2]
            cname = str(c.colour.get("name", "cube"))
            self.tracks[i] = CubeTrack(tid=i, xy=xy, rgb=col, color_name=cname)

        self._prev_det_xys: list[np.ndarray] = [d[0].copy() for d in dets0]
        self.held_id: Optional[int] = None
        self.is_moving: bool = False
        self.moving_count: int = 0
        self.quiet_steps: int = 10
        self.swap_events: int = 0
        self.merges: int = 0
        self.lost_events: int = 0
        self._was_moving: bool = False
        self._move_streak: int = 0
        self._prev_full_xys: list[np.ndarray] = [d[0].copy() for d in dets0 if d[1] >= 0.0012]

        # Baseline for highlight detection
        self.Pw0 = _backproject(o0.depth, o0.extrinsic)
        self.rgb0 = np.asarray(o0.rgb, dtype=np.float32)
        self.z0 = self.Pw0[..., 2].copy()
        self.hl_seen_steps: int = 0
        self.hl_active_now: bool = False
        self.hl_ever_seen: bool = False
        self.hl_locked: bool = False
        self.hl_uncertain: bool = False
        self.hl_reasons: list[str] = []
        self.peak_hl_score: float = 0.0
        self.peak_hl_step: int = 0
        self.peak_hl_rgb: Optional[np.ndarray] = None
        self.peak_hl_xys: dict[int, np.ndarray] = {}
        self._hl_history: list[tuple[int, ...]] = []
        self._stable_hl_run: int = 0

    def _is_occluded_by_robot(self, xy: np.ndarray, o) -> bool:
        eef6 = np.concatenate([np.asarray(o.p, dtype=float), np.asarray(getattr(o, "rpy", np.zeros(3)), dtype=float)])
        p_test = np.array([[[xy[0], xy[1], 0.035], [xy[0], xy[1], 0.065]]], dtype=float)
        rm = pg.robot_mask(p_test, o.q, eef=eef6, finger=o.finger, margin=0.025)[0]
        if bool(rm.any()):
            return True
        if np.linalg.norm(o.p[:2] - xy[:2]) < 0.055 and o.p[2] < 0.18:
            return True
        # Front-camera line-of-sight occlusion check (robot arm or foreground object blocking the ray)
        if getattr(o, "depth", None) is not None and getattr(o, "extrinsic", None) is not None:
            d = np.asarray(o.depth, dtype=np.float64).squeeze()
            H, W = d.shape[:2]
            f = W / 2.0
            R = np.asarray(o.extrinsic[:3, :3], dtype=np.float64)
            t = np.asarray(o.extrinsic[:3, 3], dtype=np.float64)
            pc = R @ np.array([float(xy[0]), float(xy[1]), 0.030]) + t
            if pc[2] > 0.08:
                u = int(round(f * pc[0] / pc[2] + W / 2.0))
                v = int(round(f * pc[1] / pc[2] + H / 2.0))
                if 0 <= u < W and 0 <= v < H:
                    patch = d[max(0, v - 2) : min(H, v + 3), max(0, u - 2) : min(W, u + 3)] / 1000.0
                    valid_p = patch[patch > 0.05]
                    if valid_p.size > 0 and float(valid_p.min()) < float(pc[2]) - 0.045:
                        return True
        return False

    def observe_highlights(self, o, step: int) -> None:
        """Detect highlight disks around tracked cubes using BOTH depth rise (dz) AND brightness delta."""
        if step > 85 or self.hl_locked:
            return
        Pw = _backproject(o.depth, o.extrinsic)
        rgb = np.asarray(o.rgb, dtype=np.float32)
        dz_map = Pw[..., 2] - self.z0
        lum0 = self.rgb0.mean(axis=-1)
        lum = rgb.mean(axis=-1)
        dlum = lum - lum0
        chroma = rgb.max(axis=-1) - rgb.min(axis=-1)
        bright_mask = ((dlum > 32.0) & (rgb.min(axis=-1) > 175.0)) | ((dlum > 48.0) & (chroma < 65.0))
        table_vis = (self.z0 < 0.022) & (self.z0 > -0.020) & (Pw[..., 2] < 0.030)

        tids = sorted(self.tracks.keys())
        xys = np.array([self.tracks[tid].xy for tid in tids])
        if len(tids) == 0:
            return
        active_tids = []
        total_score = 0.0
        for idx, tid in enumerate(tids):
            tr = self.tracks[tid]
            dxy = np.linalg.norm(self.Pw0[..., :2] - tr.xy[None, None, :], axis=-1)
            other_min = np.full(dxy.shape, 1e9)
            for j, tid2 in enumerate(tids):
                if j == idx:
                    continue
                other_min = np.minimum(other_min, np.linalg.norm(self.Pw0[..., :2] - xys[j][None, None, :], axis=-1))
            m = (dxy >= 0.024) & (dxy <= 0.052) & (dxy < other_min - 0.003) & table_vis
            if int(m.sum()) < 5:
                continue
            bf = float(bright_mask[m].mean())
            dz = float(np.median(dz_map[m]))
            tr.hl_max_bf = max(tr.hl_max_bf, bf)
            tr.hl_max_dz = max(tr.hl_max_dz, dz)
            is_hl_now = (dz >= 0.0055) or (bf >= 0.25) or (dz >= 0.0035 and bf >= 0.14)
            if is_hl_now:
                tr.hl_votes += 1
                active_tids.append(tid)
                total_score += bf + max(0.0, dz * 80.0)

        self.hl_active_now = len(active_tids) > 0
        if active_tids:
            self.hl_ever_seen = True
            self.hl_seen_steps += 1
            cur_tuple = tuple(sorted(active_tids))
            if self._hl_history and self._hl_history[-1] == cur_tuple:
                self._stable_hl_run += 1
            else:
                self._stable_hl_run = 1
            self._hl_history.append(cur_tuple)
            if total_score > self.peak_hl_score:
                self.peak_hl_score = total_score
                self.peak_hl_step = step
                self.peak_hl_rgb = np.asarray(o.rgb, dtype=np.uint8).copy()
                self.peak_hl_xys = {tid: self.tracks[tid].xy.copy() for tid in self.tracks}

    def finalize_highlights(self) -> tuple[list[int], bool, list[str]]:
        """Decide highlighted cubes and run evidence self-checks. Returns (hl_tids, uncertain, reasons)."""
        hl_tids = []
        ambiguous = []
        min_votes = max(1, min(3, self.hl_seen_steps // 2))
        scene_has_3d = any(tr.hl_max_dz >= 0.006 for tr in self.tracks.values())
        for tid, tr in sorted(self.tracks.items()):
            strong_dz = tr.hl_max_dz >= 0.0055
            strong_bf = tr.hl_max_bf >= 0.28
            weak_dz = 0.0025 <= tr.hl_max_dz < 0.0055
            weak_bf = (0.18 <= tr.hl_max_bf < 0.28) if scene_has_3d else (0.10 <= tr.hl_max_bf < 0.28)
            if tr.hl_votes >= min_votes and (strong_dz or strong_bf or (tr.hl_max_dz >= 0.0035 and tr.hl_max_bf >= 0.14)):
                tr.highlighted = True
                hl_tids.append(tid)
            else:
                tr.highlighted = False
                if weak_dz or weak_bf:
                    ambiguous.append(tid)
        ok_cnt, r_cnt = ec.count_plausible(len(hl_tids), lo=1, hi=len(self.tracks), what="highlighted cubes")
        reasons = list(r_cnt)
        if ambiguous:
            reasons.append(f"ambiguous highlight scores on tracks {ambiguous}")
        if not self.hl_ever_seen:
            reasons.append("no highlight frames detected")
        uncertain = (not ok_cnt) or bool(ambiguous) or (not self.hl_ever_seen)
        self.hl_locked = True
        self.hl_uncertain = uncertain
        self.hl_reasons = reasons
        return hl_tids, uncertain, reasons

    def update(self, o, step: int) -> None:
        """Update all cube tracks from the latest StepObs (occlusion-aware gate + 1-to-1 orphan re-acq)."""
        dets, _ = _fast_cubes_with_rgb(o, self.plane, self.btn_xy)
        # Exclude detections right under the gripper when holding a cube so occluded tracks never steal it
        if self.held_id is not None:
            filtered = [d for d in dets if np.linalg.norm(d[0] - o.p[:2]) >= 0.048]
        else:
            filtered = dets
        d_xys = [d[0] for d in filtered]
        d_rgbs = [d[2] for d in filtered]

        # Independent frame-to-frame motion detector on FULL-AREA detections clear of the low gripper
        full_xys = [
            d[0] for d in filtered
            if d[1] >= 0.0012 and (o.p[2] >= 0.22 or np.linalg.norm(d[0] - o.p[:2]) >= 0.068)
        ]
        raw_moving = 0
        if step >= 2 and full_xys and self._prev_full_xys:
            P = np.array(self._prev_full_xys)
            C = np.array(full_xys)
            md = np.linalg.norm(C[:, None, :] - P[None, :, :], axis=-1).min(axis=1)
            raw_moving = int(((md > 0.0050) & (md < 0.045)).sum())
        # Also count full-area cubes near the gripper if moving strongly (> 8 mm/step, clearly sliding)
        if step >= 2 and d_xys and self._prev_det_xys:
            near_full = [d[0] for d in filtered if d[1] >= 0.0012 and o.p[2] < 0.22 and np.linalg.norm(d[0] - o.p[:2]) < 0.068]
            if near_full:
                P2 = np.array(self._prev_det_xys)
                C2 = np.array(near_full)
                md2 = np.linalg.norm(C2[:, None, :] - P2[None, :, :], axis=-1).min(axis=1)
                raw_moving += int(((md2 > 0.008) & (md2 < 0.045)).sum())
        self._prev_full_xys = [x.copy() for x in full_xys]
        self._prev_det_xys = [x.copy() for x in d_xys]

        if self.held_id is not None and self.held_id in self.tracks:
            self.tracks[self.held_id].xy = np.asarray(o.p[:2], dtype=float).copy()
            self.tracks[self.held_id].vel = np.zeros(2, dtype=float)
            self.tracks[self.held_id].unseen = 0
            self.tracks[self.held_id].last_disp = 0.0

        active_ids = [tid for tid in sorted(self.tracks.keys()) if tid != self.held_id]
        matched_tids = set()
        matched_cols = set()
        n_moving_now = 0
        if active_ids and d_xys:
            preds = np.array(
                [self.tracks[tid].xy + self.tracks[tid].vel * min(self.tracks[tid].unseen + 1, 2) for tid in active_ids]
            )
            D = np.linalg.norm(preds[:, None, :] - np.array(d_xys)[None, :, :], axis=-1)
            t_rgb = np.array([self.tracks[tid].rgb for tid in active_ids])
            d_rgb = np.array(d_rgbs)
            C_rgb = np.linalg.norm(t_rgb[:, None, :] - d_rgb[None, :, :], axis=-1) / 255.0 * 0.025
            cost = D + C_rgb
            for ri, tid in enumerate(active_ids):
                tr = self.tracks[tid]
                # Stay tightly anchored (3.0 cm) when hidden behind the robot arm in a stationary scene;
                # otherwise allow smooth motion tracking even for 1-pair swaps!
                if tr.occluded_by_robot and not self.is_moving:
                    gate = 0.030
                else:
                    gate = min(0.11, 0.048 + 0.005 * tr.unseen)
                cost[ri, D[ri] > gate] = 1e6
            row_ind, col_ind = linear_sum_assignment(cost)
            for ri, ci in zip(row_ind, col_ind):
                if cost[ri, ci] < 1e5:
                    tid = active_ids[ri]
                    tr = self.tracks[tid]
                    new_xy = d_xys[ci]
                    dt = tr.unseen + 1
                    disp = float(np.linalg.norm(new_xy - tr.xy))
                    v_est = (new_xy - tr.xy) / dt
                    if self.is_moving and tr.unseen >= 8 and len(d_xys) >= 2:
                        row_d = np.sort(D[ri])
                        if row_d[0] > 0.035 and row_d[1] < row_d[0] * 1.25:
                            tr.uncertain_id = True
                            self.merges += 1
                    tr.last_disp = disp / dt
                    if step >= 2 and dt <= 3 and disp / dt > 0.0040:
                        n_moving_now += 1
                        tr.vel = 0.65 * v_est + 0.35 * tr.vel
                    elif step >= 2 and dt <= 3 and disp / dt > 0.0018:
                        tr.vel = 0.5 * v_est + 0.5 * tr.vel
                    else:
                        tr.vel = np.zeros(2, dtype=float)
                    tr.xy = new_xy.copy()
                    tr.unseen = 0
                    tr.occluded_by_robot = False
                    if disp < 0.004:
                        tr.rgb = 0.9 * tr.rgb + 0.1 * d_rgbs[ci]
                    matched_tids.add(tid)
                    matched_cols.add(ci)

            # Conservative Stage-2: ONLY 1-to-1 conservation match for a single unoccluded orphan during/right after motion
            unm_tids = [
                tid for tid in active_ids
                if tid not in matched_tids and not self._is_occluded_by_robot(self.tracks[tid].xy, o)
            ]
            unm_cols = [ci for ci in range(len(d_xys)) if ci not in matched_cols]
            if len(unm_tids) == 1 and len(unm_cols) == 1 and (self.is_moving or raw_moving >= 1 or self.quiet_steps <= 5):
                tid = unm_tids[0]
                ci = unm_cols[0]
                tr = self.tracks[tid]
                min_other = min(
                    (float(np.linalg.norm(d_xys[ci] - self.tracks[mt].xy)) for mt in matched_tids),
                    default=1.0,
                )
                extrap = tr.xy + tr.vel * min(tr.unseen + 1, 8)
                if tr.unseen <= 15 and min_other >= 0.042 and np.linalg.norm(extrap - d_xys[ci]) < 0.14:
                    tr.xy = d_xys[ci].copy()
                    tr.vel = np.zeros(2, dtype=float)
                    tr.unseen = 0
                    tr.occluded_by_robot = False
                    matched_tids.add(tid)

        for tid in active_ids:
            if tid not in matched_tids:
                tr = self.tracks[tid]
                tr.unseen += 1
                tr.last_disp = 0.0
                tr.occluded_by_robot = self._is_occluded_by_robot(tr.xy, o)
                if tr.unseen > 4:
                    tr.vel *= 0.7
                if tr.unseen == 25 and not tr.occluded_by_robot and self.is_moving:
                    self.lost_events += 1
                    if tr.highlighted and not tr.picked:
                        tr.uncertain_id = True

        # Check close crossings between tracks of DIFFERENT (highlighted, picked) labels while moving & unseen
        if n_moving_now > 0:
            for i, tid1 in enumerate(active_ids):
                t1 = self.tracks[tid1]
                for tid2 in active_ids[i + 1 :]:
                    t2 = self.tracks[tid2]
                    if (t1.highlighted, t1.picked) == (t2.highlighted, t2.picked):
                        continue
                    if np.linalg.norm(t1.xy - t2.xy) < 0.030 and (t1.unseen > 3 or t2.unseen > 3):
                        t1.uncertain_id = True
                        t2.uncertain_id = True
                        self.merges += 1

        # Update scene motion state (2-step streak eliminates 1-step jitter while catching even 1-pair swaps)
        self.moving_count = max(raw_moving, n_moving_now) if self._was_moving else raw_moving
        if step >= 2 and (raw_moving >= 2 or (raw_moving >= 1 and n_moving_now >= 2)):
            self._move_streak += 1
        elif self._was_moving and self.moving_count >= 1:
            self._move_streak = max(self._move_streak, 2)
        else:
            self._move_streak = 0

        if self._move_streak >= 2:
            if not self._was_moving:
                self.swap_events += 1
            self.is_moving = True
            self._was_moving = True
            self.quiet_steps = 0
        else:
            self.quiet_steps += 1
            if self.quiet_steps >= 2:
                self.is_moving = False
                self._was_moving = False

    def health(self) -> dict:
        max_unseen = max((t.unseen for t in self.tracks.values() if t.tid != self.held_id and not t.occluded_by_robot), default=0)
        unseen_map = {t.tid: t.unseen for t in self.tracks.values() if t.tid != self.held_id and not t.occluded_by_robot}
        return {
            "started": len(self.tracks) > 0,
            "tracks": len(self.tracks),
            "merges": self.merges,
            "lost": self.lost_events,
            "max_unseen": max_unseen,
            "unseen": unseen_map,
            "swap_events": self.swap_events,
        }

    def unpicked_highlighted(self) -> list[CubeTrack]:
        return [t for t in self.tracks.values() if t.highlighted and not t.picked]

    def all_cube_xys(self, exclude_tid: Optional[int] = None) -> list[np.ndarray]:
        return [t.xy.copy() for t in self.tracks.values() if t.tid != exclude_tid and t.tid != self.held_id]


# ---------------------------------------------------------------------------------------------------------
# Premises (tasks/premises.py)
# ---------------------------------------------------------------------------------------------------------
class SceneStationaryPremise(Premise):
    """Checks that no cube rearrangement is currently underway."""

    name = "scene_stationary"
    cost = 0
    stale_after = None

    def __init__(self, tracker: CubeTracker):
        self.tracker = tracker

    def check(self, obs, step: int) -> Check:
        if self.tracker.is_moving:
            return Check(BROKEN, f"rearrangement active ({self.tracker.moving_count} cubes moving)")
        return Check(OK)

    def resolve(self, window) -> Optional[Resolution]:
        unc = [t.tid for t in self.tracker.unpicked_highlighted() if t.uncertain_id]
        if not unc:
            return Resolution(True, {"action": "resume", "uncertain_tids": []}, "evidence:tracker")
        return None

    def best_guess(self, window) -> Optional[Resolution]:
        return Resolution(True, {"action": "resume", "uncertain_tids": []}, "best_guess:tracker", uncertain=True)


class TargetStillTherePremise(Premise):
    """Checks that the currently selected target cube is still near its stage goal."""

    name = "target_still_there"
    cost = 1
    stale_after = None

    def __init__(self, field_ref):
        self.f = field_ref

    def check(self, obs, step: int) -> Check:
        if self.f.phase not in ("approach_target", "grasp_target", "pregrasp_lower"):
            return Check(OK)
        tid = self.f.cur_tid
        if tid is None or tid not in self.f.tracker.tracks:
            return Check(UNKNOWN, "no target selected")
        tr = self.f.tracker.tracks[tid]
        if tr.occluded_by_robot or obs.p[2] < 0.080 or tr.unseen > 0:
            return Check(UNKNOWN, "target under gripper/arm or unseen")
        if self.f.stage_target_xy is not None:
            drift = float(np.linalg.norm(tr.xy - self.f.stage_target_xy))
            if drift > 0.022:
                return Check(BROKEN, f"target drifted {drift:.3f}m", {"drift": drift, "new_xy": tr.xy.tolist()})
        return Check(OK)

    def resolve(self, window) -> Optional[Resolution]:
        tid = self.f.cur_tid
        if tid is not None and tid in self.f.tracker.tracks:
            tr = self.f.tracker.tracks[tid]
            if not tr.uncertain_id:
                return Resolution(True, {"tid": tid, "xy": tr.xy.tolist()}, "evidence:tracker_reloc")
        return None

    def best_guess(self, window) -> Optional[Resolution]:
        tid = self.f.cur_tid
        if tid is not None and tid in self.f.tracker.tracks:
            return Resolution(True, {"tid": tid, "xy": self.f.tracker.tracks[tid].xy.tolist()}, "best_guess:tracker", uncertain=True)
        return Resolution(True, None, "best_guess:keep", uncertain=True)


# ---------------------------------------------------------------------------------------------------------
# PickHighlight Compass2 Field
# ---------------------------------------------------------------------------------------------------------
class PickHighlightField:
    """Complete Compass2 field for RoboMME-Plus PickHighlight."""

    def __init__(self, ctx, tracker: CubeTracker, btn_xy: np.ndarray, o0, sheet: asr.AnswerSheet, ladder: pr.FallbackLadder):
        self.ctx = ctx
        self.log = ctx.log
        self.tracker = tracker
        self.btn_xy = np.asarray(btn_xy, dtype=float).copy()
        self.sheet = sheet
        self.ladder = ladder
        self.fc = pr.FailureCounter(reperceive_after=2, give_up_after=4, log=ctx.log)

        self.home_p = np.array([float(o0.p[0]), float(o0.p[1]), max(float(o0.p[2]), 0.45)], dtype=float)
        self.phase = "observe_highlights"
        self.phase_step = 0
        self.cur_tid: Optional[int] = None
        self.stage_target_xy: Optional[np.ndarray] = None
        self.pickup_xy: Optional[np.ndarray] = None
        self.place_xy: Optional[np.ndarray] = None
        self.btn_press_dwell = 0
        self.lift_ok_steps = 0
        self.release_dwell = 0
        self.grasp_hover_steps = 0
        self.grasp_min_z = 1.0
        self.grasp_steps = 0
        self.grasp_hold_steps = 0
        self._prev_finger = float(o0.finger)
        self.pregrasp_used = False
        self._target_fast_pregrasp = False
        self.prompt_idx = 0
        self.btn2_attempts = 0
        self._holding_for_swap = False
        self._pre_swap_phase: Optional[str] = None
        self._changed = True
        self._stage: Optional[Stage] = None
        self.model_triggers: list[str] = []
        self.wrong_close_blocked = 0

        reserve = int(ctx.opts.get("reserve_steps", 160))
        self.monitor = PremiseMonitor(
            [SceneStationaryPremise(self.tracker), TargetStillTherePremise(self)],
            step_limit=ctx.step_limit,
            reserve=reserve,
            quiet=3,
            quiet_max=55,
            keep_every=3,
            max_frames=30,
            max_rebuilds=int(ctx.opts.get("max_rebuilds", 2)),
            rebuild=self._rebuild,
            on_resolved=self._resolved,
            log=ctx.log,
            trace=ctx.trace,
        )
        self._rebuild_stage(o0.p)

    # ---- stage builders (ALWAYS build fresh bumps!)
    def _pick_prompt(self, tr: CubeTrack) -> str:
        c = tr.color_name.lower()
        prompts = []
        if c in STD_POLICY_COLORS:
            prompts.append(f"pick up the {c} cube")
        prompts.append("pick up the cube")
        prompts.append("pick up the highlighted cube")
        if c in STD_POLICY_COLORS:
            prompts.append(f"pick up the highlighted cube, which is {c}")
        return prompts[self.prompt_idx % len(prompts)]

    def _empty_ws(self, g: np.ndarray) -> Workspace:
        return Workspace(g, radius=0.0, z_max=-1.0)

    def _safe_place_xy(self, o_p: np.ndarray) -> np.ndarray:
        """Choose a collision-free placement xy on the table (strictly >= 9.5 cm from button)."""
        others = self.tracker.all_cube_xys(exclude_tid=self.cur_tid)
        if self.pickup_xy is not None:
            d_other = min((np.linalg.norm(self.pickup_xy - x) for x in others), default=1.0)
            d_btn = float(np.linalg.norm(self.pickup_xy - self.btn_xy))
            if d_other >= 0.052 and d_btn >= 0.072:
                return self.pickup_xy.copy()
        ref = self.pickup_xy if self.pickup_xy is not None else o_p[:2]
        best_xy, best_score = None, -1e9
        for gx in np.linspace(-0.29, 0.05, 15):
            for gy in np.linspace(-0.24, 0.24, 19):
                cand = np.array([gx, gy])
                d_b = float(np.linalg.norm(cand - self.btn_xy))
                if d_b < 0.095:
                    continue
                d_c = min((np.linalg.norm(cand - x) for x in others), default=1.0)
                if d_c < 0.058:
                    continue
                score = min(d_c, 0.095) * 2.0 - float(np.linalg.norm(cand - ref)) * 0.5
                if score > best_score:
                    best_score = score
                    best_xy = cand
        if best_xy is not None:
            return best_xy
        # Relaxed fallback (still stay >= 0.090 m from button)
        best_xy, best_d = np.array([0.02, 0.0]), -1.0
        for gx in np.linspace(-0.30, 0.06, 13):
            for gy in np.linspace(-0.24, 0.24, 15):
                cand = np.array([gx, gy])
                d_b = float(np.linalg.norm(cand - self.btn_xy))
                if d_b < 0.088:
                    continue
                d_c = min((np.linalg.norm(cand - x) for x in others), default=1.0)
                if d_c > best_d:
                    best_d = d_c
                    best_xy = cand
        return best_xy

    def _select_next_target(self, cur_xy: np.ndarray) -> Optional[int]:
        cands = self.tracker.unpicked_highlighted()
        if not cands:
            return None
        others_all = {t.tid: t.xy for t in self.tracker.tracks.values()}

        def score(tr: CubeTrack):
            min_d = min((np.linalg.norm(tr.xy - xy) for tid2, xy in others_all.items() if tid2 != tr.tid), default=0.5)
            d_btn = float(np.linalg.norm(tr.xy - self.btn_xy))
            clear = min(min_d, d_btn)
            dist = float(np.linalg.norm(tr.xy - cur_xy))
            return (
                1 if tr.uncertain_id else 0,
                tr.pick_attempts,
                0 if clear >= 0.065 else 1,
                dist - 0.5 * min(clear, 0.12),
            )

        best = min(cands, key=score)
        return best.tid

    def _rebuild_stage(self, cur_p: np.ndarray) -> None:
        all_cubes = self.tracker.all_cube_xys()
        if self.phase == "observe_highlights":
            g = self.home_p.copy()
            self._stage = Stage("observe_highlights", g, [0.03, 0.03, 0.03], self._empty_ws(g), [], prompt=self.ctx.instruction, gripper=1.0)
        elif self.phase == "hold_for_swap":
            gx = float(np.clip(cur_p[0], -0.32, -0.05))
            gy = float(np.clip(cur_p[1], -0.20, 0.20))
            hz = 0.28 if getattr(self, "_hold_high", False) else 0.23
            g = np.array([gx, gy, hz], dtype=float)
            grip = -1.0 if self.tracker.held_id is not None else 1.0
            self._stage = Stage("hold_for_swap", g, [0.03, 0.03, 0.03], self._empty_ws(g), [], prompt=self.ctx.instruction, gripper=grip)
        elif self.phase in ("btn1_approach", "btn2_approach"):
            g = np.array([self.btn_xy[0], self.btn_xy[1], 0.13], dtype=float)
            bumps = _make_bumps(all_cubes, btn_xy=None, exclude_xy=self.btn_xy, exclude_r=0.045)
            self._stage = Stage(self.phase, g, [0.02, 0.02, 0.03], self._empty_ws(g), bumps, prompt="press the button", gripper=-1.0, transit_z=0.16)
        elif self.phase in ("btn1_press", "btn2_press"):
            g = np.array([self.btn_xy[0], self.btn_xy[1], 0.021], dtype=float)
            bumps = _make_bumps(all_cubes, btn_xy=None, exclude_xy=self.btn_xy, exclude_r=0.045)
            self._stage = Stage(self.phase, g, [0.015, 0.015, 0.015], self._empty_ws(g), bumps, prompt="press the button", gripper=-1.0, floor_z=0.016, transit_z=0.15)
        elif self.phase in ("btn1_retreat", "btn2_retreat"):
            g = np.array([self.btn_xy[0], self.btn_xy[1], 0.195], dtype=float)
            self._stage = Stage(self.phase, g, [0.03, 0.03, 0.03], self._empty_ws(g), [], prompt="press the button", gripper=1.0)
        elif self.phase == "approach_target":
            tr = self.tracker.tracks[self.cur_tid]
            self.stage_target_xy = tr.xy.copy()
            g = np.array([tr.xy[0], tr.xy[1], 0.13], dtype=float)
            bumps = _make_bumps(self.tracker.all_cube_xys(exclude_tid=self.cur_tid), btn_xy=self.btn_xy, exclude_xy=tr.xy, exclude_r=0.035)
            self._stage = Stage("approach_target", g, [0.02, 0.02, 0.03], self._empty_ws(g), bumps, prompt=self._pick_prompt(tr), gripper=1.0, transit_z=0.16)
        elif self.phase == "pregrasp_lower":
            tr = self.tracker.tracks[self.cur_tid]
            self.stage_target_xy = tr.xy.copy()
            g = np.array([tr.xy[0], tr.xy[1], 0.032], dtype=float)
            bumps = _make_bumps(self.tracker.all_cube_xys(exclude_tid=self.cur_tid), btn_xy=self.btn_xy, exclude_xy=tr.xy, exclude_r=0.035, cube_half=(0.025, 0.025, 0.042))
            self._stage = Stage("pregrasp_lower", g, [0.015, 0.015, 0.02], self._empty_ws(g), bumps, prompt=self._pick_prompt(tr), gripper=1.0, floor_z=0.026, transit_z=0.16)
        elif self.phase == "grasp_target":
            tr = self.tracker.tracks[self.cur_tid]
            self.stage_target_xy = tr.xy.copy()
            g = np.array([tr.xy[0], tr.xy[1], 0.025], dtype=float)
            ws = Workspace(g, radius=0.055, z_max=0.19, guard=0.18)
            bumps = _make_bumps(self.tracker.all_cube_xys(exclude_tid=self.cur_tid), btn_xy=self.btn_xy, exclude_xy=tr.xy, exclude_r=0.034, cube_half=(0.026, 0.026, 0.045), weight=1.8)
            self._stage = Stage("grasp_target", g, [0.025, 0.025, 0.04], ws, bumps, prompt=self._pick_prompt(tr), gripper=1.0, floor_z=0.016, transit_z=0.16)
        elif self.phase == "lift_target":
            g = np.array([float(cur_p[0]), float(cur_p[1]), 0.175], dtype=float)
            self._stage = Stage("lift_target", g, [0.02, 0.02, 0.025], self._empty_ws(g), [], prompt="pick up the highlighted cube", gripper=-1.0)
        elif self.phase == "place_approach":
            g = np.array([self.place_xy[0], self.place_xy[1], 0.15], dtype=float)
            bumps = _make_bumps(self.tracker.all_cube_xys(exclude_tid=self.cur_tid), btn_xy=self.btn_xy, exclude_xy=self.place_xy, exclude_r=0.040)
            self._stage = Stage("place_approach", g, [0.02, 0.02, 0.03], self._empty_ws(g), bumps, prompt="place the cube onto the table", gripper=-1.0, transit_z=0.16)
        elif self.phase == "place_lower":
            g = np.array([self.place_xy[0], self.place_xy[1], 0.025], dtype=float)
            bumps = _make_bumps(self.tracker.all_cube_xys(exclude_tid=self.cur_tid), btn_xy=self.btn_xy, exclude_xy=self.place_xy, exclude_r=0.040)
            self._stage = Stage("place_lower", g, [0.02, 0.02, 0.02], self._empty_ws(g), bumps, prompt="place the cube onto the table", gripper=-1.0, floor_z=0.020, transit_z=0.16)
        elif self.phase == "release_retreat":
            g = np.array([self.place_xy[0], self.place_xy[1], 0.030 if self.release_dwell < 4 else 0.195], dtype=float)
            self._stage = Stage("release_retreat", g, [0.025, 0.025, 0.025], self._empty_ws(g), [], prompt="place the cube onto the table", gripper=1.0, floor_z=0.022)
        else:
            g = self.home_p.copy()
            self._stage = Stage("done", g, [0.05, 0.05, 0.05], self._empty_ws(g), [], prompt=self.ctx.instruction, gripper=1.0)
        self._changed = True

    def _set_phase(self, new_phase: str, cur_p: np.ndarray) -> None:
        self.phase = new_phase
        self.phase_step = 0
        if new_phase in ("btn1_press", "btn2_press"):
            self.btn_press_dwell = 0
        if new_phase == "grasp_target":
            self.grasp_hover_steps = 0
            self.grasp_min_z = float(cur_p[2])
            self.grasp_steps = 0
            self.grasp_hold_steps = 0
        if new_phase == "lift_target":
            self.lift_ok_steps = 0
        if new_phase == "release_retreat":
            self.release_dwell = 0
        self._rebuild_stage(cur_p)

    # ---- Look-and-answer calls (only when evidence is uncertain!)
    def _ask_highlights_model(self, o) -> asr.Answer:
        if self.tracker.peak_hl_rgb is None:
            return asr.Answer(False, [], reason="no peak highlight frame")
        fr_peak = pg.frame_from_obs(o, "front")
        fr_peak = pg.Frame(
            rgb=self.tracker.peak_hl_rgb, depth=fr_peak.depth, extrinsic=fr_peak.extrinsic, K=fr_peak.K,
            q=fr_peak.q, eef=fr_peak.eef, finger=fr_peak.finger, cam="front", step=self.tracker.peak_hl_step,
        )
        sc = pg.detect(fr_peak, drop_xy=[(self.btn_xy.tolist(), 0.048)], h_min=0.022)
        cands = []
        cand_to_tid = {}
        cid = 1
        for obj in sc.objects:
            if np.linalg.norm(np.asarray(obj.xy) - self.btn_xy) < 0.045:
                continue
            best_tid = min(
                self.tracker.tracks.keys(),
                key=lambda tid: np.linalg.norm(self.tracker.peak_hl_xys.get(tid, self.tracker.tracks[tid].xy) - np.asarray(obj.xy)),
            )
            if np.linalg.norm(self.tracker.peak_hl_xys.get(best_tid, self.tracker.tracks[best_tid].xy) - np.asarray(obj.xy)) < 0.035:
                obj.id = cid
                cands.append(obj)
                cand_to_tid[cid] = best_tid
                cid += 1
        if not cands:
            return asr.Answer(False, [], reason="no candidates")
        hint_cids = [c for c, tid in cand_to_tid.items() if self.tracker.tracks[tid].highlighted]
        self.model_triggers.append(f"highlight_uncertain:{';'.join(self.tracker.hl_reasons)}")
        ans = self.sheet.ask(
            "Which numbered cubes have a white highlight disk/circle underneath them in the current image? "
            "List ALL highlighted cube numbers and exclude non-highlighted cubes and the button.",
            candidates=cands,
            current=self.tracker.peak_hl_rgb,
            keys=[("frame before highlights appeared", self.tracker.rgb0.astype(np.uint8))],
            hint=f"geometry+brightness detector found {sorted(hint_cids)}",
            n_answers=None,
            blends=1,
            crops=1,
        )
        if ans.ok and ans.ids:
            mapped = sorted(set(cand_to_tid[c] for c in ans.ids if c in cand_to_tid))
            if mapped:
                return asr.Answer(ok=True, ids=mapped, confidence=ans.confidence, reason=ans.reason, raw=ans.raw, usage=ans.usage, latency=ans.latency, cached=ans.cached)
        return ans

    def _rebuild(self, window, info):
        """Called by PremiseMonitor ONLY when tracker evidence could not resolve a premise break."""
        if not window.frames:
            return None
        _, o_last = window.frames[-1]
        fr = pg.frame_from_obs(o_last, "front")
        sc = pg.detect(fr, drop_xy=[(self.btn_xy.tolist(), 0.048)], h_min=0.022)
        cands = []
        cand_to_tid = {}
        cid = 1
        for obj in sc.objects:
            if np.linalg.norm(np.asarray(obj.xy) - self.btn_xy) < 0.045:
                continue
            best_tid = min(self.tracker.tracks.keys(), key=lambda tid: np.linalg.norm(self.tracker.tracks[tid].xy - np.asarray(obj.xy)))
            if np.linalg.norm(self.tracker.tracks[best_tid].xy - np.asarray(obj.xy)) < 0.045:
                obj.id = cid
                cands.append(obj)
                cand_to_tid[cid] = best_tid
                cid += 1
        if not cands:
            return None
        expected_rem = len(self.tracker.unpicked_highlighted())
        min_vis = len(self.tracker.tracks) - (1 if self.tracker.held_id is not None else 0)
        if len(cands) < min_vis:
            return None  # do not let partial occlusion drop a hidden target from the highlight set!
        hint_cids = [c for c, tid in cand_to_tid.items() if self.tracker.tracks[tid].highlighted and not self.tracker.tracks[tid].picked]
        if len(hint_cids) != expected_rem:
            return None
        keys = []
        if len(window.frames) >= 2:
            keys.append((f"start of window step {window.frames[0][0]}", window.frames[0][1].rgb))
            if len(window.frames) >= 4:
                mid = window.frames[len(window.frames) // 2]
                keys.append((f"mid window step {mid[0]}", mid[1].rgb))
        elif self.tracker.peak_hl_rgb is not None:
            keys.append(("peak highlight frame", self.tracker.peak_hl_rgb))
        self.model_triggers.append(f"premise_rebuild:{info.get('reason')}")
        ans = self.sheet.ask(
            "Cubes rearranged briefly while partially occluded. Follow the moving cubes across the window frames "
            "and confirm which numbered cubes now correspond to the remaining unpicked highlighted cubes. "
            "Prefer the tracker hint unless the frames clearly show a swap.",
            candidates=cands,
            current=o_last.rgb,
            keys=keys,
            hint=f"tracker remaining targets: {sorted(hint_cids)}",
            mark_keys=False,
            blends=0,
            crops=0,
        )
        if ans.ok and ans.ids and ans.confidence == "high" and len(ans.ids) == len(hint_cids):
            tids = [cand_to_tid[c] for c in ans.ids if c in cand_to_tid]
            if len(tids) == len(hint_cids):
                return Resolution(True, {"action": "override_remaining", "tids": sorted(set(tids))}, "model")
        return None

    def _resolved(self, name: str, r: Resolution) -> None:
        val = r.value
        if isinstance(val, dict) and val.get("action") == "override_remaining":
            tids = set(val.get("tids", []))
            expected_rem = len(self.tracker.unpicked_highlighted())
            # Conservation invariant: NEVER drop or invent remaining target count!
            if len(tids) == expected_rem:
                for tid, tr in self.tracker.tracks.items():
                    if not tr.picked:
                        tr.highlighted = tid in tids
            for tr in self.tracker.tracks.values():
                tr.uncertain_id = False
        else:
            for tr in self.tracker.tracks.values():
                tr.uncertain_id = False
        if name == "target_still_there" and self.phase in ("approach_target", "grasp_target", "pregrasp_lower"):
            if self.cur_tid is not None and self.cur_tid in self.tracker.tracks:
                self.stage_target_xy = self.tracker.tracks[self.cur_tid].xy.copy()
                self._rebuild_stage(self.home_p)

    # ---- runtime interface
    def stage(self) -> Stage:
        return self._stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def gripper(self, o, cmd: float) -> float:
        """Gripper safety guard: prevent closing on a wrong cube inside grasp_target!"""
        if self.phase == "grasp_target" and cmd < 0 and self.cur_tid is not None:
            tr = self.tracker.tracks[self.cur_tid]
            xy_dist = float(np.linalg.norm(o.p[:2] - tr.xy[:2]))
            if xy_dist > 0.025:
                self.wrong_close_blocked += 1
                return 1.0
        if self.phase in ("lift_target", "place_approach", "place_lower"):
            return -1.0
        if self.phase == "hold_for_swap":
            return -1.0 if self.tracker.held_id is not None else 1.0
        if self.phase in ("btn1_approach", "btn1_press", "btn2_approach", "btn2_press"):
            return -1.0
        if self.phase in ("observe_highlights", "btn1_retreat", "btn2_retreat", "approach_target", "pregrasp_lower", "release_retreat"):
            return 1.0
        return cmd

    def _finish_highlights_and_advance(self, o) -> list[str]:
        hl_tids, uncertain, reasons = self.tracker.finalize_highlights()
        ev = [f"highlights_finalized: tids={hl_tids} uncertain={uncertain}"]
        if uncertain:
            d = self.ladder.decide(
                "identify highlighted cubes",
                needs_memory=True,
                evidence=ec.Evidence(hl_tids, (not uncertain, reasons)),
                ask=lambda: self._ask_highlights_model(o),
                heuristic=lambda: hl_tids if hl_tids else [sorted(self.tracker.tracks.keys())[0]] if self.tracker.tracks else [],
                heuristic_keeps_memory=True,
                memory_guess=hl_tids,
            )
            if isinstance(d.value, list) and d.value:
                chosen = set(d.value)
                for tid, tr in self.tracker.tracks.items():
                    tr.highlighted = tid in chosen
                ev.append(f"highlights_ladder({d.route}): tids={sorted(chosen)}")
        else:
            self.ladder.decide(
                "identify highlighted cubes",
                needs_memory=True,
                evidence=ec.Evidence(hl_tids, (True, [])),
                memory_guess=hl_tids,
            )
        self._set_phase("btn1_approach", o.p)
        return ev

    def update(self, o) -> list[str]:
        ev = []
        self.phase_step += 1
        if self.phase != "grasp_target":
            self._prev_finger = float(o.finger)

        # 1. Always track cubes & observe early highlights on every step
        self.tracker.update(o, o.step)
        if not self.tracker.hl_locked:
            self.tracker.observe_highlights(o, o.step)

        # 2. Check premises (no model calls unless window closes unresolved)
        self.monitor.update(o, o.step)

        # 3. Active rearrangement handling: hold high ONLY when scene_stationary is broken (cubes actively moving!)
        can_pause_for_swap = (
            self.phase in ("btn1_approach", "approach_target", "grasp_target", "pregrasp_lower", "place_approach", "place_lower", "btn2_approach")
            or (self.phase in ("btn1_press", "btn2_press") and o.p[2] > 0.065)
        )
        win_b = self.monitor.win.broken if self.monitor.win is not None else set()
        swap_broken = self.monitor.hold and (("scene_stationary" in win_b) or ("target_still_there" in win_b))
        threatens_action = True
        self._hold_high = False
        if swap_broken and ("target_still_there" not in win_b):
            moving_tracks = [t for t in self.tracker.tracks.values() if t.tid != self.tracker.held_id and t.last_disp > 0.0035]
            other_occ = [
                t for t in self.tracker.tracks.values()
                if t.tid != self.tracker.held_id and t.tid != self.cur_tid and t.occluded_by_robot and t.unseen >= 2
            ]
            occ_threat = (not moving_tracks) or any(
                float(np.linalg.norm(mt.xy - ot.xy)) < 0.13
                for mt in moving_tracks
                for ot in other_occ
            )
            cur_moving = (
                self.cur_tid is not None
                and self.cur_tid in self.tracker.tracks
                and self.tracker.tracks[self.cur_tid].last_disp > 0.0035
            )
            ref_pts = [o.p[:2]]
            if self.phase in ("btn1_approach", "btn1_press", "btn2_approach", "btn2_press"):
                ref_pts.append(self.btn_xy)
            elif self.phase in ("approach_target", "grasp_target", "pregrasp_lower") and self.cur_tid in self.tracker.tracks:
                ref_pts.append(self.tracker.tracks[self.cur_tid].xy)
            elif self.phase in ("place_approach", "place_lower") and self.place_xy is not None:
                ref_pts.append(self.place_xy)
            near_moving = any(
                float(np.linalg.norm(t.xy - rp)) < 0.105
                for t in moving_tracks
                for rp in ref_pts
            )
            self._hold_high = bool(occ_threat)
            threatens_action = bool(occ_threat or cur_moving or near_moving)
        if swap_broken and threatens_action and can_pause_for_swap and not self._holding_for_swap:
            if self.phase == "pregrasp_lower" or (self.phase == "grasp_target" and self.grasp_steps >= 12):
                self.prompt_idx += 1
                self._target_fast_pregrasp = True
            if self.phase in ("grasp_target", "pregrasp_lower"):
                self.pregrasp_used = False
            self._holding_for_swap = True
            self._pre_swap_phase = self.phase
            self._set_phase("hold_for_swap", o.p)
            ev.append(f"hold_for_swap from {self._pre_swap_phase} (moving={self.tracker.moving_count})")
            return ev
        if self._holding_for_swap:
            if not self.monitor.hold and not self.tracker.is_moving:
                resume_phase = self._pre_swap_phase or "approach_target"
                self._holding_for_swap = False
                self._pre_swap_phase = None
                if resume_phase in ("grasp_target", "pregrasp_lower"):
                    self.pregrasp_used = False
                    resume_phase = "approach_target"
                elif resume_phase == "place_lower":
                    self.place_xy = self._safe_place_xy(o.p)
                    resume_phase = "place_approach"
                elif resume_phase == "btn1_press":
                    resume_phase = "btn1_approach"
                elif resume_phase == "btn2_press":
                    resume_phase = "btn2_approach"
                self._set_phase(resume_phase, o.p)
                ev.append(f"swap_settled -> {resume_phase}")
                return ev
            return ev

        # 4. Stage transitions
        if self.phase == "observe_highlights":
            hl_stable = self.tracker.hl_seen_steps >= 6 and self.tracker._stable_hl_run >= 5 and o.step >= 16
            hl_ended = self.tracker.hl_ever_seen and not self.tracker.hl_active_now and self.tracker.hl_seen_steps >= 2
            swap_started = self.tracker.is_moving and self.tracker.hl_ever_seen
            if hl_stable or hl_ended or swap_started or o.step >= 55:
                ev.extend(self._finish_highlights_and_advance(o))
            return ev

        if self.phase == "btn1_approach":
            dxy = float(np.linalg.norm(o.p[:2] - self.btn_xy))
            if (dxy < 0.016 and o.p[2] < 0.155) or self.phase_step >= 70:
                self._set_phase("btn1_press", o.p)
                ev.append("btn1_approach done -> btn1_press")
            return ev

        if self.phase == "btn1_press":
            if o.p[2] < 0.033:
                self.btn_press_dwell += 1
            if self.btn_press_dwell >= 3 or self.phase_step >= 45:
                self._set_phase("btn1_retreat", o.p)
                ev.append(f"btn1 pressed (z={o.p[2]:.3f}) -> btn1_retreat")
            return ev

        if self.phase == "btn1_retreat":
            if o.p[2] > 0.175 or self.phase_step >= 26:
                nxt = self._select_next_target(o.p[:2])
                if nxt is not None:
                    self.cur_tid = nxt
                    self.pregrasp_used = False
                    self._target_fast_pregrasp = False
                    self.prompt_idx = 0
                    self._set_phase("approach_target", o.p)
                    ev.append(f"btn1_retreat done -> target tid={nxt} xy={np.round(self.tracker.tracks[nxt].xy, 3).tolist()}")
                else:
                    self._set_phase("btn2_approach", o.p)
                    ev.append("no targets left -> btn2_approach")
            return ev

        if self.phase == "approach_target":
            tr = self.tracker.tracks[self.cur_tid]
            dxy = float(np.linalg.norm(o.p[:2] - tr.xy))
            if (dxy < 0.018 and 0.095 < o.p[2] < 0.155 and o.finger > 0.030) or self.phase_step >= 65:
                use_fast_pg = (not self.pregrasp_used) and self._target_fast_pregrasp
                if use_fast_pg:
                    self._set_phase("pregrasp_lower", o.p)
                    ev.append(f"approach_target tid={self.cur_tid} done -> pregrasp_lower (fast)")
                else:
                    self._set_phase("grasp_target", o.p)
                    ev.append(f"approach_target tid={self.cur_tid} done -> grasp_target")
            return ev

        if self.phase == "pregrasp_lower":
            tr = self.tracker.tracks[self.cur_tid]
            dxy = float(np.linalg.norm(o.p[:2] - tr.xy))
            if (dxy < 0.020 and o.p[2] < 0.043) or self.phase_step >= 28:
                self.pregrasp_used = True
                self._set_phase("grasp_target", o.p)
                ev.append(f"pregrasp_lower done (z={o.p[2]:.3f}) -> grasp_target")
            return ev

        if self.phase == "grasp_target":
            tr = self.tracker.tracks[self.cur_tid]
            self.grasp_steps += 1
            dxy = float(np.linalg.norm(o.p[:2] - tr.xy))
            df = abs(float(o.finger) - self._prev_finger)
            self._prev_finger = float(o.finger)
            if 0.014 < o.finger < 0.026 and df < 0.0025 and o.p[2] < 0.075 and dxy < 0.028:
                self.grasp_hold_steps += 1
            else:
                self.grasp_hold_steps = 0
            if self.grasp_hold_steps >= 4:
                self.tracker.held_id = self.cur_tid
                self.pickup_xy = tr.xy.copy()
                self._set_phase("lift_target", o.p)
                ev.append(f"policy grasped tid={self.cur_tid} (finger={o.finger:.3f}, z={o.p[2]:.3f}, dxy={dxy:.3f}) -> lift_target")
                return ev
            if o.finger < 0.008 and o.p[2] < 0.055 and self.grasp_steps >= 10:
                act = self.fc.fail(f"tid_{self.cur_tid}", approach=f"p{self.prompt_idx}_pg{int(self.pregrasp_used)}", why="closed empty")
                tr.pick_attempts += 1
                self.prompt_idx += 1
                if act == "give_up":
                    nxt = self._select_next_target(o.p[:2])
                    if nxt is not None and nxt != self.cur_tid:
                        self.cur_tid = nxt
                        self.pregrasp_used = False
                        self._target_fast_pregrasp = False
                        self.prompt_idx = 0
                self._set_phase("approach_target", o.p)
                ev.append(f"grasp empty ({act}) -> retry approach_target tid={self.cur_tid}")
                return ev
            if o.p[2] < self.grasp_min_z - 0.012:
                self.grasp_min_z = float(o.p[2])
                self.grasp_hover_steps = 0
            elif o.p[2] > 0.042:
                self.grasp_hover_steps += 1
            hv_lim = 10
            st_lim = 14
            if (self.grasp_hover_steps >= hv_lim or (self.grasp_steps >= st_lim and o.finger > 0.032)) and not self.pregrasp_used:
                self._target_fast_pregrasp = True
                self._set_phase("pregrasp_lower", o.p)
                ev.append(f"policy hover bound ({self.grasp_hover_steps} steps, z={o.p[2]:.3f}) -> pregrasp_lower")
                return ev
            if self.grasp_steps >= 36:
                act = self.fc.fail(f"tid_{self.cur_tid}", approach=f"p{self.prompt_idx}_pg{int(self.pregrasp_used)}", why="grasp timeout")
                tr.pick_attempts += 1
                self.prompt_idx += 1
                self.pregrasp_used = False
                if act == "give_up":
                    nxt = self._select_next_target(o.p[:2])
                    if nxt is not None and nxt != self.cur_tid:
                        self.cur_tid = nxt
                        self._target_fast_pregrasp = False
                        self.prompt_idx = 0
                self._set_phase("approach_target", o.p)
                ev.append(f"grasp timeout ({act}) -> retry approach_target tid={self.cur_tid}")
            return ev

        if self.phase == "lift_target":
            if o.finger < 0.008 and self.phase_step >= 5:
                self.tracker.held_id = None
                tr = self.tracker.tracks[self.cur_tid]
                act = self.fc.fail(f"tid_{self.cur_tid}", approach="lift_slip", why="cube slipped during lift")
                tr.pick_attempts += 1
                self.prompt_idx += 1
                self._set_phase("approach_target", o.p)
                ev.append(f"lift slip (finger={o.finger:.3f}, {act}) -> retry approach_target tid={self.cur_tid}")
                return ev
            if o.p[2] > 0.125 and 0.010 < o.finger < 0.030:
                self.lift_ok_steps += 1
            if self.lift_ok_steps >= 3 or (self.phase_step >= 35 and o.p[2] > 0.10):
                tr = self.tracker.tracks[self.cur_tid]
                tr.picked = True
                self.place_xy = self._safe_place_xy(o.p)
                self._set_phase("place_approach", o.p)
                rem = len(self.tracker.unpicked_highlighted())
                ev.append(f"lift confirmed tid={self.cur_tid} (z={o.p[2]:.3f}, remaining={rem}) -> place_approach {np.round(self.place_xy,3).tolist()}")
            return ev

        if self.phase == "place_approach":
            dxy = float(np.linalg.norm(o.p[:2] - self.place_xy))
            if (dxy < 0.020 and o.p[2] < 0.17) or self.phase_step >= 55:
                self._set_phase("place_lower", o.p)
                ev.append("place_approach done -> place_lower")
            return ev

        if self.phase == "place_lower":
            if o.p[2] < 0.033 or self.phase_step >= 35:
                self._set_phase("release_retreat", o.p)
                ev.append(f"place_lower done (z={o.p[2]:.3f}) -> release_retreat")
            return ev

        if self.phase == "release_retreat":
            self.release_dwell += 1
            if self.release_dwell == 4:
                if self.cur_tid is not None and self.cur_tid in self.tracker.tracks:
                    self.tracker.tracks[self.cur_tid].xy = np.asarray(o.p[:2], dtype=float).copy()
                    self.tracker.tracks[self.cur_tid].vel = np.zeros(2, dtype=float)
                    self.tracker.tracks[self.cur_tid].unseen = 0
                self.tracker.held_id = None
                self._rebuild_stage(o.p)
                ev.append(f"released tid={self.cur_tid} -> retreating")
                return ev
            if self.release_dwell > 4 and (o.p[2] > 0.175 or self.phase_step >= 26):
                nxt = self._select_next_target(o.p[:2])
                if nxt is not None:
                    self.cur_tid = nxt
                    self.pregrasp_used = False
                    self._target_fast_pregrasp = False
                    self.prompt_idx = 0
                    self._set_phase("approach_target", o.p)
                    ev.append(f"next target tid={nxt} xy={np.round(self.tracker.tracks[nxt].xy, 3).tolist()}")
                else:
                    self._set_phase("btn2_approach", o.p)
                    ev.append("all targets picked -> btn2_approach")
            return ev

        if self.phase == "btn2_approach":
            dxy = float(np.linalg.norm(o.p[:2] - self.btn_xy))
            if (dxy < 0.016 and o.p[2] < 0.155) or self.phase_step >= 70:
                self._set_phase("btn2_press", o.p)
                ev.append("btn2_approach done -> btn2_press")
            return ev

        if self.phase == "btn2_press":
            if o.p[2] < 0.032:
                self.btn_press_dwell += 1
            if self.btn_press_dwell >= 6 or self.phase_step >= 50:
                self.btn2_attempts += 1
                self._set_phase("btn2_retreat", o.p)
                ev.append(f"btn2 pressed attempt {self.btn2_attempts} (z={o.p[2]:.3f}) -> btn2_retreat")
            return ev

        if self.phase == "btn2_retreat":
            if o.p[2] > 0.175 or self.phase_step >= 26:
                if self.btn2_attempts < 3:
                    self._set_phase("btn2_approach", o.p)
                    ev.append("retry btn2_approach")
                else:
                    self._set_phase("done", o.p)
                    ev.append("done")
            return ev

        return ev

    def ledger(self) -> dict:
        return {
            "phase": self.phase,
            "btn_xy": np.round(self.btn_xy, 4).tolist(),
            "n_cubes": len(self.tracker.tracks),
            "hl_tids": sorted(t.tid for t in self.tracker.tracks.values() if t.highlighted),
            "picked_tids": sorted(t.tid for t in self.tracker.tracks.values() if t.picked),
            "tracker": self.tracker.health(),
            "premises": self.monitor.ledger(),
            "ladder": self.ladder.counts(),
            "retries": self.fc.summary(),
            "answer_sheet": self.sheet.stats(),
            "model_triggers": self.model_triggers,
            "wrong_close_blocked": self.wrong_close_blocked,
        }


# ---------------------------------------------------------------------------------------------------------
# Entry point called by plus_run.py
# ---------------------------------------------------------------------------------------------------------
def build_plus(ctx):
    """Build PickHighlightField from the initial observation (no conditioning video; 0 model calls when clear)."""
    o0 = ctx.episode.obs
    fr_front = pg.frame_from_obs(o0, "front")
    fr_wrist = None
    if getattr(o0, "wrist_depth", None) is not None and getattr(o0, "wrist_extrinsic", None) is not None:
        fr_wrist = pg.frame_from_obs(o0, "wrist")

    btn_xy, cubes0, sc_front, sc_cubes = _detect_button_and_cubes(fr_front, fr_wrist)
    variant = (os.environ.get("COMPASS_VARIANT") or os.environ.get("COMPASS_VPO_VARIANT") or "").strip().lower()
    max_calls = 0 if variant == "no_model" else int(ctx.opts.get("max_model_calls", ctx.max_calls))
    if variant == "no_model":
        ctx.opts = dict(ctx.opts, max_rebuilds=0)
    sheet = asr.AnswerSheet(
        max_calls=max_calls,
        max_seconds=240,
        timeout=90,
        retries=1,
        cache_dir=ctx.out / "looks",
        log=ctx.log,
    )
    ladder = pr.FallbackLadder(log=ctx.log)

    ok_scene, reasons_scene = ec.all_ok(
        ec.scene_ok(sc_cubes, lo=1, hi=28),
        (btn_xy is not None, [] if btn_xy is not None else ["button not detected"]),
        ec.count_plausible(len(cubes0), lo=1, hi=28, what="cubes"),
    )
    if not ok_scene:
        ctx.log(f"initial scene uncertain: {reasons_scene}")
        if btn_xy is None and sc_front.objects:
            ans = sheet.ask(
                "Which numbered object is the push button (white/grey cap on grey base)?",
                candidates=sc_front.objects,
                current=o0.rgb,
                n_answers=1,
                blends=0,
                crops=0,
            )
            if ans.ok and ans.ids:
                by_id = {ob.id: ob for ob in sc_front.objects}
                b_ob = by_id.get(ans.ids[0])
                if b_ob is not None:
                    btn_xy = np.asarray(b_ob.xy, dtype=float)
                    cubes0 = [ob for ob in sc_front.objects if ob.id != b_ob.id]
    if btn_xy is None:
        btn_xy = np.array([-0.20, 0.0], dtype=float)

    ctx.log(f"PickHighlight init: btn={np.round(btn_xy, 3).tolist()}, n_cubes={len(cubes0)}, plane={np.round(sc_front.plane, 4).tolist()}")
    tracker = CubeTracker(cubes0, sc_front.plane, btn_xy, o0)
    return PickHighlightField(ctx, tracker, btn_xy, o0, sheet, ladder)
