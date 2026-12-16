"""Compass2-High fine skill for RoboMME-Plus InsertPeg.

Architecture:
  1. Geometry-first perception (front + wrist RGB-D, robot-masked) measures the box and all pegs at
     both conditioning-video start and execution start (no hardcoded dimensions or counts).
  2. Conditioning-video kinematic analysis extracts the demonstrated peg, grasped end, grasp offset,
     and box insertion side/direction from the recorded video EEF/gripper/depth stream.
  3. Evidence self-checks + proactive high-effort VLM verification (skills/sim/robomme/insertpeg/)
     verify target peg, grasped end, and insertion side on cluttered/varied scenes or uncertain cues.
  4. Seven-stage potential-field controller (field.py + runtime.py):
       0. approach_grasp   : open-gripper channel positioning over target peg end + wrist refinement
       1. grasp_peg        : policy-owned (pi0.5) grasp closure in tight W_k with wrong-end & distractor bumps
       2. lift_calibrate   : channel lift to safe altitude + wrist-depth in-hand peg pose calibration
       3. transit_to_peek  : high-altitude transit & yaw alignment to box entry side
       4. scan_hole        : dual-offset unoccluded wrist-depth 3D scan of the box entry face & square hole
       5. align_pre_insert : exact rigid-body tip-to-hole alignment right in front of the hole mouth
       6. insert_search    : smooth closed-loop insertion along hole axis + bounded spiral micro-search on stall
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.spatial.transform import Rotation as Rot

from field import Bump, Stage, Workspace, correction_path
from tasks import evidence_check as ec
from tasks import plus_geo as pg
from tasks.answer_sheet import gripper_events
from tasks.plus_retry import FailureCounter
from tasks.premises import BROKEN, OK, UNKNOWN, Check, Premise, PremiseMonitor, Resolution

DEFAULT_K = np.array([[128.0, 0.0, 128.0], [0.0, 128.0, 128.0], [0.0, 0.0, 1.0]], dtype=float)


# ---------------------------------------------------------------------------------------------------------
# Math & rigid-body helpers
# ---------------------------------------------------------------------------------------------------------
def wrap_angle(a: float) -> float:
    return float((a + np.pi) % (2.0 * np.pi) - np.pi)


def quat_for_yaw(psi: float) -> np.ndarray:
    """World/base quaternion (wxyz) for top-down Panda TCP with +X pointing at world yaw `psi`."""
    half = 0.5 * float(psi)
    return np.array([0.0, np.cos(half), np.sin(half), 0.0], dtype=float)


def rot_for_yaw(psi: float) -> np.ndarray:
    """3x3 world rotation matrix for top-down Panda TCP with +X = [cos(psi), sin(psi), 0], +Z = [0, 0, -1]."""
    c, s = np.cos(psi), np.sin(psi)
    return np.array([[c, s, 0.0], [s, -c, 0.0], [0.0, 0.0, -1.0]], dtype=float)


def yaw_from_quat(q_wxyz: np.ndarray) -> float:
    """Extract world yaw of TCP +X from wxyz quaternion."""
    q = np.asarray(q_wxyz, dtype=float).ravel()
    R = Rot.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
    return float(np.arctan2(R[1, 0], R[0, 0]))


def backproject_depth(depth_mm: np.ndarray, w2c: np.ndarray, K: Optional[np.ndarray] = None,
                      rgb: Optional[np.ndarray] = None, d_min: float = 0.03, d_max: float = 2.5):
    """Back-project depth (millimetres) to world 3D points (metres)."""
    d = np.asarray(depth_mm, dtype=float)
    if d.ndim == 3:
        d = d[..., 0]
    d_m = d * 0.001
    K_use = DEFAULT_K if K is None else np.asarray(K, dtype=float).reshape(3, 3)
    H, W = d_m.shape
    v, u = np.mgrid[0:H, 0:W]
    valid = np.isfinite(d_m) & (d_m > d_min) & (d_m < d_max)
    if not np.any(valid):
        empty = np.zeros((0, 3), dtype=float)
        return empty, (np.zeros((0, 3), dtype=np.uint8) if rgb is not None else None), (np.zeros(0, int), np.zeros(0, int))
    zv = d_m[valid]
    uu = u[valid]
    vv = v[valid]
    pc = np.stack([(uu - K_use[0, 2]) * zv / K_use[0, 0],
                   (vv - K_use[1, 2]) * zv / K_use[1, 1],
                   zv], axis=1)
    w2c = np.asarray(w2c, dtype=float).reshape(3, 4)
    pw = (pc - w2c[:3, 3]) @ w2c[:3, :3]
    cols = np.asarray(rgb)[vv, uu] if rgb is not None else None
    return pw, cols, (vv, uu)


def project_world(p_world: np.ndarray, w2c: np.ndarray, K: Optional[np.ndarray] = None) -> tuple[float, float]:
    """Project a 3D world point into pixel (u, v)."""
    K_use = DEFAULT_K if K is None else np.asarray(K, dtype=float).reshape(3, 3)
    w2c = np.asarray(w2c, dtype=float).reshape(3, 4)
    pc = w2c[:3, :3] @ np.asarray(p_world, dtype=float).ravel()[:3] + w2c[:3, 3]
    z = max(float(pc[2]), 1e-4)
    u = float(K_use[0, 0] * pc[0] / z + K_use[0, 2])
    v = float(K_use[1, 1] * pc[1] / z + K_use[1, 2])
    return u, v


# ---------------------------------------------------------------------------------------------------------
# Scene geometry: pegs & box measurement from RGB-D
# ---------------------------------------------------------------------------------------------------------
@dataclass
class PegGeom:
    id: int
    center: np.ndarray        # (2,) world xy
    axis: np.ndarray          # (2,) canonical unit major axis (A = +axis, B = -axis)
    length: float
    width: float
    top: float
    table_z: float
    color_a: np.ndarray       # median RGB of +axis half
    color_b: np.ndarray       # median RGB of -axis half
    bbox: list                # [u0, v0, u1, v1] in front image

    def end_xy(self, end_label: str, frac: float = 0.60) -> np.ndarray:
        sign = 1.0 if end_label == "A" else -1.0
        return self.center + sign * (0.5 * self.length * frac) * self.axis

    def tip_xy(self, end_label: str) -> np.ndarray:
        sign = 1.0 if end_label == "A" else -1.0
        return self.center + sign * (0.5 * self.length) * self.axis

    def insert_dir(self, grasp_end: str) -> np.ndarray:
        """Unit 2D vector pointing FROM grasped end TOWARD protruding insert end."""
        return -self.axis if grasp_end == "A" else self.axis


@dataclass
class BoxGeom:
    center: np.ndarray        # (2,) world xy
    axis: np.ndarray          # (2,) unit major horizontal axis (approximate hole axis)
    depth: float              # extent along axis (metres)
    width: float              # extent perpendicular to axis (metres)
    top: float                # max height above table (metres)
    table_z: float
    bbox: list


def _canonical_axis(ax: np.ndarray) -> np.ndarray:
    ax = np.asarray(ax, dtype=float).ravel()[:2]
    n = np.linalg.norm(ax)
    if n < 1e-8:
        return np.array([1.0, 0.0])
    ax = ax / n
    if ax[1] < -0.15 or (abs(ax[1]) <= 0.15 and ax[0] < 0):
        ax = -ax
    return ax


def parse_table_scene(rgb: np.ndarray, depth_mm: np.ndarray, extrinsic: np.ndarray,
                      q: Optional[np.ndarray] = None, eef: Optional[np.ndarray] = None,
                      finger: float = 0.04, K: Optional[np.ndarray] = None,
                      wrist_rgb: Optional[np.ndarray] = None, wrist_depth: Optional[np.ndarray] = None,
                      wrist_extrinsic: Optional[np.ndarray] = None, wrist_K: Optional[np.ndarray] = None):
    """Detect the box and all pegs from front (+ non-duplicate wrist) RGB-D using plus_geo + raw 3D point clouds."""
    fr = pg.Frame(rgb=np.asarray(rgb), depth=np.asarray(depth_mm), extrinsic=np.asarray(extrinsic, dtype=float),
                  K=K, q=q, eef=eef, finger=finger, cam="front", step=0)
    scene = pg.detect(fr)
    all_objs = list(scene.objects)
    # Only add wrist-only objects that are truly hidden from front view (> 4.5cm from every front object)
    if wrist_rgb is not None and wrist_depth is not None and wrist_extrinsic is not None:
        fw = pg.Frame(rgb=np.asarray(wrist_rgb), depth=np.asarray(wrist_depth),
                      extrinsic=np.asarray(wrist_extrinsic, dtype=float), K=wrist_K,
                      q=q, eef=eef, finger=finger, cam="wrist", step=0)
        sc_w = pg.detect(fw)
        for wob in sc_w.objects:
            wxy = np.asarray(wob.xy, dtype=float)
            if all(np.linalg.norm(wxy - np.asarray(fob.xy, dtype=float)) > 0.045 for fob in all_objs):
                all_objs.append(wob)
    table_z = float(scene.plane[2]) if scene.plane is not None else 0.0
    pw, cols, _ = backproject_depth(depth_mm, extrinsic, K=K, rgb=rgb)
    if wrist_depth is not None and wrist_extrinsic is not None:
        pw_w, cols_w, _ = backproject_depth(wrist_depth, wrist_extrinsic, K=wrist_K, rgb=wrist_rgb)
        if len(pw_w) > 0:
            pw = np.vstack([pw, pw_w])
            if cols is not None and cols_w is not None:
                cols = np.vstack([cols, cols_w])

    box_ob = None
    tall_candidates = [ob for ob in all_objs if ob.top >= 0.042]
    if tall_candidates:
        box_ob = max(tall_candidates, key=lambda o: (o.top, o.area))

    box: Optional[BoxGeom] = None
    if box_ob is not None:
        bxy = np.asarray(box_ob.xy, dtype=float)
        bmask = (np.linalg.norm(pw[:, :2] - bxy, axis=1) < 0.095) & \
                (pw[:, 2] > table_z + box_ob.top - 0.012) & (pw[:, 2] < table_z + box_ob.top + 0.015)
        btop = pw[bmask]
        if len(btop) >= 20:
            c_xy = btop[:, :2].mean(axis=0)
            cov = np.cov((btop[:, :2] - c_xy).T)
            _, evecs = np.linalg.eigh(cov)
            ax = _canonical_axis(evecs[:, 1])
            perp = np.array([-ax[1], ax[0]])
            p_a = (btop[:, :2] - c_xy) @ ax
            p_p = (btop[:, :2] - c_xy) @ perp
            b_depth = float(np.percentile(p_a, 98) - np.percentile(p_a, 2))
            b_width = float(np.percentile(p_p, 98) - np.percentile(p_p, 2))
            b_top = float(np.percentile(btop[:, 2], 95) - table_z)
            c_xy = c_xy + 0.5 * (np.percentile(p_a, 2) + np.percentile(p_a, 98)) * ax + \
                   0.5 * (np.percentile(p_p, 2) + np.percentile(p_p, 98)) * perp
        else:
            c_xy = bxy
            ax = _canonical_axis(np.array([np.cos(box_ob.yaw), np.sin(box_ob.yaw)]))
            b_depth = max(float(box_ob.length), 0.07)
            b_width = max(float(box_ob.width), 0.06)
            b_top = float(box_ob.top)
        box = BoxGeom(center=c_xy, axis=ax, depth=b_depth, width=b_width, top=b_top, table_z=table_z, bbox=list(box_ob.bbox))

    peg_obs = [ob for ob in all_objs if (box_ob is None or ob is not box_ob) and 0.008 <= ob.top < 0.045 and ob.length >= 0.045]
    pegs: list[PegGeom] = []
    for idx, ob in enumerate(peg_obs, start=1):
        oxy = np.asarray(ob.xy, dtype=float)
        pmask = (np.linalg.norm(pw[:, :2] - oxy, axis=1) < 0.068) & \
                (pw[:, 2] > table_z + 0.005) & (pw[:, 2] < table_z + 0.042)
        if box is not None:
            pmask &= (np.linalg.norm(pw[:, :2] - box.center, axis=1) > 0.045)
        ppts = pw[pmask]
        pcols = cols[pmask] if cols is not None else None
        if len(ppts) >= 20:
            c0 = oxy
            ax0 = np.array([np.cos(ob.yaw), np.sin(ob.yaw)])
            perp0 = np.array([-ax0[1], ax0[0]])
            rel0 = ppts[:, :2] - c0
            in_ob = (np.abs(rel0 @ ax0) <= max(0.062, ob.length * 0.62)) & \
                    (np.abs(rel0 @ perp0) <= max(0.022, ob.width * 0.75))
            if in_ob.sum() >= 15:
                ppts = ppts[in_ob]
                pcols = pcols[in_ob] if pcols is not None else None
            c_xy = ppts[:, :2].mean(axis=0)
            cov = np.cov((ppts[:, :2] - c_xy).T)
            _, evecs = np.linalg.eigh(cov)
            ax = _canonical_axis(evecs[:, 1])
            perp = np.array([-ax[1], ax[0]])
            proj = (ppts[:, :2] - c_xy) @ ax
            p_perp = (ppts[:, :2] - c_xy) @ perp
            p_lo, p_hi = np.percentile(proj, [1, 99])
            w_lo, w_hi = np.percentile(p_perp, [2, 98])
            c_xy = c_xy + 0.5 * (p_lo + p_hi) * ax + 0.5 * (w_lo + w_hi) * perp
            proj = (ppts[:, :2] - c_xy) @ ax
            p_len = float(p_hi - p_lo)
            p_wid = float(w_hi - w_lo)
            p_top = float(np.percentile(ppts[:, 2], 95) - table_z)
            if pcols is not None and len(pcols) == len(proj):
                ca = np.median(pcols[proj > 0.005], axis=0) if (proj > 0.005).sum() >= 3 else np.array([128.0, 128.0, 128.0])
                cb = np.median(pcols[proj < -0.005], axis=0) if (proj < -0.005).sum() >= 3 else np.array([128.0, 128.0, 128.0])
            else:
                ca = cb = np.array([128.0, 128.0, 128.0])
        else:
            c_xy = oxy
            ax = _canonical_axis(np.array([np.cos(ob.yaw), np.sin(ob.yaw)]))
            p_len = float(ob.length)
            p_wid = float(ob.width)
            p_top = float(ob.top)
            ca = cb = np.asarray(ob.colour.get("rgb", [128, 128, 128]), dtype=float)
        pegs.append(PegGeom(id=idx, center=c_xy, axis=ax, length=p_len, width=p_wid, top=p_top,
                            table_z=table_z, color_a=ca, color_b=cb, bbox=list(ob.bbox)))
    return scene, box, pegs


# ---------------------------------------------------------------------------------------------------------
# Conditioning-video analyzer
# ---------------------------------------------------------------------------------------------------------
@dataclass
class CompiledPlan:
    box_e0: BoxGeom
    pegs_e0: list
    target_peg: PegGeom
    grasp_end: str               # "A" or "B"
    grasp_frac: float            # fraction along half-length [0.50..0.70]
    ins_dir: np.ndarray          # unit 2D world vector of insertion direction (from entry side INTO box)
    ins_side_label: str          # "S1" (+box.axis) or "S2" (-box.axis)
    insert_way_word: str         # "left" or "right" (policy-native subgoal word)
    grasp_dist_word: str         # "near" or "far" (policy-native subgoal word)
    z_ins_vid: float             # video insertion height (prior only)
    finger_vid: float            # video closed finger width
    evidence_reasons: list = field(default_factory=list)
    vlm_called: bool = False
    vlm_answer: Optional[dict] = None
    vlm_agreed: Optional[bool] = None
    lighting_anomaly: bool = False
    pegs_moved: bool = False
    box_moved: bool = False
    vid_key_indices: dict = field(default_factory=dict)


def _lighting_stats(rgb: np.ndarray) -> dict:
    arr = np.asarray(rgb, dtype=float)
    return {
        "mean": float(arr.mean()),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "sat": float((arr.max(axis=-1) - arr.min(axis=-1)).mean()),
    }


def analyze_video_and_scene(demo_npz: dict, n_vid: int, reset_pkt: dict,
                            front_extrinsic: np.ndarray, log=None) -> tuple[CompiledPlan, dict]:
    """Extract target peg, grasped end, and insertion side/direction from conditioning video + execution reset."""
    vid_rgb = demo_npz["rgb"][:n_vid]
    vid_depth = demo_npz["depth"][:n_vid]
    vid_eef = demo_npz["eef"][:n_vid]
    vid_grip = demo_npz["gripper"][:n_vid, 0]
    vid_q = demo_npz["joints"][:n_vid]

    # 1. Parse execution start scene (e0, fusing front + wrist views when available so pegs behind box are never missed)
    sc_e0, box_e0, pegs_e0 = parse_table_scene(
        reset_pkt["rgb"], reset_pkt["depth"], reset_pkt["extrinsic"],
        q=reset_pkt.get("joints"), eef=reset_pkt.get("eef"),
        finger=float(reset_pkt.get("finger") or 0.04),
        wrist_rgb=reset_pkt.get("wrist"),
        wrist_depth=reset_pkt.get("wrist_depth"),
        wrist_extrinsic=reset_pkt.get("wrist_extrinsic"),
        wrist_K=reset_pkt.get("wrist_intrinsics"),
    )

    # 2. Pick clearest settled early video frame for v0 scene (avoid t=0 mid-air spawn settling while arm is still high)
    v_clear = min(10, max(0, n_vid - 1))
    z_home = float(vid_eef[0, 2]) if np.isfinite(vid_eef[0, 2]) else 0.50
    high_frames = [
        t for t in range(min(15, n_vid))
        if np.isfinite(vid_eef[t, 2]) and vid_eef[t, 2] >= max(0.38, z_home - 0.03) and
        (not np.isfinite(vid_grip[t]) or vid_grip[t] > 0.032)
    ]
    if high_frames:
        v_clear = high_frames[-1]
    else:
        for t in range(min(30, n_vid)):
            if np.isfinite(vid_eef[t, 2]) and vid_eef[t, 2] > 0.30 and vid_grip[t] > 0.032:
                v_clear = t
                break
    sc_v0, box_v0, pegs_v0 = parse_table_scene(
        vid_rgb[v_clear], vid_depth[v_clear], front_extrinsic,
        q=vid_q[v_clear] if np.all(np.isfinite(vid_q[v_clear])) else None,
        eef=vid_eef[v_clear] if np.all(np.isfinite(vid_eef[v_clear])) else None,
        finger=float(vid_grip[v_clear]) if np.isfinite(vid_grip[v_clear]) else 0.04,
    )

    reasons = []
    if box_e0 is None:
        reasons.append("box_e0_missing")
        if box_v0 is not None:
            box_e0 = box_v0
        else:
            box_e0 = BoxGeom(center=np.array([0.0, 0.0]), axis=np.array([0.0, 1.0]), depth=0.10, width=0.08,
                             top=0.08, table_z=0.0, bbox=[100, 100, 156, 156])
    if not pegs_e0:
        reasons.append("pegs_e0_empty")
        if pegs_v0:
            pegs_e0 = pegs_v0

    # Evidence self-check via shared module
    ok_cnt, cnt_reasons = ec.count_plausible(len(pegs_e0), lo=1, hi=8, what="pegs")
    if not ok_cnt:
        reasons.extend(cnt_reasons)

    # Lighting & appearance check
    st_v0 = _lighting_stats(vid_rgb[v_clear])
    st_e0 = _lighting_stats(reset_pkt["rgb"])
    rgb_shift = float(np.abs(reset_pkt["rgb"].astype(float) - vid_rgb[v_clear].astype(float)).mean())
    lighting_anomaly = bool(
        st_e0["p95"] >= 245.0 or st_v0["p95"] >= 245.0 or
        st_e0["mean"] < 62.0 or st_v0["mean"] < 62.0 or
        st_e0["sat"] < 25.0 or rgb_shift > 18.0
    )

    # 3. Find grasp event in conditioning video
    ev = gripper_events(vid_grip, closed=0.034, min_len=2)
    t_grasp_start = ev[0][0] if ev else None
    if t_grasp_start is None:
        hi = max(10, int(0.65 * n_vid))
        z_arr = np.where(np.isfinite(vid_eef[:hi, 2]), vid_eef[:hi, 2], 9.9)
        t_grasp_start = int(np.argmin(z_arr))
        reasons.append("no_gripper_event_used_zmin")
    t_closed = t_grasp_start
    while t_closed + 1 < n_vid and t_closed < t_grasp_start + 35:
        if np.isfinite(vid_grip[t_closed]) and vid_grip[t_closed] < 0.016 and vid_eef[t_closed, 2] < 0.06:
            break
        t_closed += 1
    w_lo = max(0, t_grasp_start - 5)
    w_hi = min(n_vid, t_closed + 10)
    z_slice = np.where(np.isfinite(vid_eef[w_lo:w_hi, 2]), vid_eef[w_lo:w_hi, 2], 9.9)
    t_low_grasp = w_lo + int(np.argmin(z_slice))
    p_grasp_vid = vid_eef[t_closed, :3].copy()
    if not np.all(np.isfinite(p_grasp_vid)):
        p_grasp_vid = vid_eef[t_low_grasp, :3].copy()
    rpy_grasp_vid = vid_eef[t_closed, 3:6].copy()
    finger_vid = float(vid_grip[t_closed]) if np.isfinite(vid_grip[t_closed]) else 0.0095

    # Match grasp position to pegs_v0
    ref_pegs = pegs_v0 if pegs_v0 else pegs_e0
    dists_v0 = sorted([(float(np.linalg.norm(p.center - p_grasp_vid[:2])), p) for p in ref_pegs], key=lambda x: x[0])
    peg_v0 = dists_v0[0][1]
    d1 = dists_v0[0][0]
    d2 = dists_v0[1][0] if len(dists_v0) > 1 else 9.9
    if d1 > 0.060:
        reasons.append(f"grasp_far_from_peg({d1:.3f}m)")
    if d2 - d1 < 0.025:
        reasons.append(f"grasp_peg_margin_small({d2-d1:.3f}m)")

    along_v0 = float((p_grasp_vid[:2] - peg_v0.center) @ peg_v0.axis)
    grasp_end_v0 = "A" if along_v0 >= 0 else "B"
    if abs(along_v0) < 0.008:
        reasons.append(f"grasp_near_midpoint({along_v0:+.4f}m)")
    if np.all(np.isfinite(rpy_grasp_vid)):
        R_g = Rot.from_euler("xyz", rpy_grasp_vid).as_matrix()
        ins_dir_peg = peg_v0.insert_dir(grasp_end_v0)
        dot_gx = float(R_g[:2, 0] @ ins_dir_peg)
        # Gripper is 180-deg symmetric around Z: original RoboMME can grasp with dot=-1.0 or +1.0!
        if abs(dot_gx) < 0.55:
            reasons.append(f"grasp_yaw_mismatch(dot={dot_gx:+.2f})")
    grasp_frac = float(np.clip(abs(along_v0) / max(0.5 * peg_v0.length, 0.03), 0.50, 0.70))

    # 4. Find insertion segment in conditioning video (strictly after grasp & BEFORE any trailing reset/open frame!)
    # Note: live Plus sim appends a trailing reset home frame (z=0.521, grip=0.04) inside demo[:n_vid], so ALWAYS
    # locate t_vid_end (last peg-holding low frame) BEFORE computing t_lift_peak!
    z_box_cap = (box_v0.table_z + box_v0.top + 0.025) if box_v0 is not None else 0.110
    t_vid_end = min(n_vid - 1, max(t_closed + 5, 0))
    for t in range(n_vid - 1, t_closed, -1):
        if np.isfinite(vid_eef[t, 2]) and vid_eef[t, 2] < z_box_cap and (not np.isfinite(vid_grip[t]) or vid_grip[t] < 0.025):
            t_vid_end = t
            break
    if t_vid_end <= t_closed + 2:
        t_vid_end = max(t_closed + 1, n_vid - 1)
    # Find lift peak strictly between t_closed and t_vid_end (while holding the peg)
    z_hold = np.where(
        np.isfinite(vid_eef[t_closed:t_vid_end + 1, 2]) &
        ((~np.isfinite(vid_grip[t_closed:t_vid_end + 1])) | (vid_grip[t_closed:t_vid_end + 1] < 0.028)),
        vid_eef[t_closed:t_vid_end + 1, 2],
        -1.0,
    )
    t_lift_peak = t_closed + (int(np.argmax(z_hold)) if len(z_hold) > 0 else 0)
    t_lift_peak = min(t_lift_peak, max(t_closed, t_vid_end - 2))
    z_end = float(vid_eef[t_vid_end, 2]) if np.isfinite(vid_eef[t_vid_end, 2]) else 0.045
    z_post = vid_eef[t_lift_peak + 1:t_vid_end + 1, 2]
    z_post_fin = z_post[np.isfinite(z_post)]
    z_ins_min = float(np.min(z_post_fin)) if len(z_post_fin) > 0 else z_end
    z_ins_cap = min(max(z_end, z_ins_min) + 0.018, z_box_cap - 0.005)
    t_ins_start = t_vid_end
    for t in range(t_vid_end - 1, t_lift_peak, -1):
        if np.isfinite(vid_eef[t, 2]) and vid_eef[t, 2] <= z_ins_cap:
            t_ins_start = t
        else:
            break
    if t_vid_end - t_ins_start < 5:
        t_ins_start = max(t_lift_peak + 1, t_vid_end - 22)
    t_ins_start = int(np.clip(t_ins_start, 0, max(0, t_vid_end - 1)))
    # Skip any trailing stationary hold frames at end of insertion so we measure the actual active slide!
    t_move_end = t_vid_end
    p_end_xy = vid_eef[t_vid_end, :2]
    while t_move_end > t_ins_start + 5 and float(np.linalg.norm(vid_eef[t_move_end - 1, :2] - p_end_xy)) < 0.0015:
        t_move_end -= 1
    t_mot_start = int(np.clip(max(t_ins_start, t_move_end - 24), 0, max(0, t_move_end - 1)))
    p_ins0 = vid_eef[t_mot_start, :2]
    p_ins1 = vid_eef[t_move_end, :2]
    d_move = p_ins1 - p_ins0
    move_norm = float(np.linalg.norm(d_move))
    if move_norm < 0.015 and t_mot_start > t_ins_start:
        d_move = vid_eef[t_vid_end, :2] - vid_eef[t_ins_start, :2]
        move_norm = float(np.linalg.norm(d_move))
    ins_dir_motion = (d_move / move_norm) if move_norm > 0.015 else None

    # Median TCP +X axis across active insertion slide (avoids end-of-demo contact twist!)
    t_tcp_hi = max(t_mot_start, t_move_end - (2 if t_move_end - t_mot_start >= 6 else 0))
    tx_vecs = []
    for t_tx in range(t_mot_start, t_tcp_hi + 1):
        if np.all(np.isfinite(vid_eef[t_tx, 3:6])):
            v_tx = Rot.from_euler("xyz", vid_eef[t_tx, 3:6]).as_matrix()[:2, 0]
            n_tx = float(np.linalg.norm(v_tx))
            if n_tx > 0.5:
                v_tx = v_tx / n_tx
                if tx_vecs and float(v_tx @ tx_vecs[0]) < 0:
                    v_tx = -v_tx
                tx_vecs.append(v_tx)
    ins_dir_tcp = None
    if tx_vecs:
        v_med = np.median(np.asarray(tx_vecs, dtype=float), axis=0)
        if np.linalg.norm(v_med) > 0.5:
            ins_dir_tcp = v_med / np.linalg.norm(v_med)

    # Always resolve insertion sign from entry-side geometry (box_v0.center - p_entry points INTO the box,
    # invariant to 180-deg Panda gripper symmetry and end-of-video retraction — even if ins_dir_motion is None!)
    p_entry = vid_eef[t_ins_start, :2]
    to_box = (box_v0.center - p_entry) if (box_v0 is not None and np.all(np.isfinite(p_entry))) else None
    sign_ref = None
    if to_box is not None and np.linalg.norm(to_box) > 0.04:
        sign_ref = to_box / np.linalg.norm(to_box)
    elif ins_dir_motion is not None:
        sign_ref = ins_dir_motion

    if ins_dir_tcp is not None and sign_ref is not None and float(ins_dir_tcp @ sign_ref) < 0:
        ins_dir_tcp = -ins_dir_tcp
    if ins_dir_motion is not None and sign_ref is not None and float(ins_dir_motion @ sign_ref) < 0:
        ins_dir_motion = -ins_dir_motion

    if ins_dir_tcp is not None and ins_dir_motion is not None:
        agree = abs(float(ins_dir_tcp @ ins_dir_motion))
        # If TCP axis is cleanly aligned with box_v0 axis, trust TCP axis even if final slide was curved/retracted
        tcp_box_align = abs(float(ins_dir_tcp @ box_v0.axis)) if box_v0 is not None else 0.0
        if agree < 0.80 and tcp_box_align < 0.90:
            reasons.append(f"ins_dir_motion_vs_tcp_mismatch({agree:.2f})")
        ins_dir_vid = ins_dir_tcp if (agree >= 0.65 or tcp_box_align >= 0.90) else ins_dir_motion
    elif ins_dir_tcp is not None:
        ins_dir_vid = ins_dir_tcp
    elif ins_dir_motion is not None:
        ins_dir_vid = ins_dir_motion
    else:
        reasons.append("ins_dir_missing")
        ins_dir_vid = box_e0.axis.copy()
    if sign_ref is not None and float(ins_dir_vid @ sign_ref) < 0:
        ins_dir_vid = -ins_dir_vid

    # 5. Map target peg & box from v0 to e0
    box_moved = False
    box_dyaw = 0.0
    if box_v0 is not None and box_e0 is not None:
        box_dxy = float(np.linalg.norm(box_e0.center - box_v0.center))
        c_ang = float(np.clip(abs(box_e0.axis @ box_v0.axis), -1.0, 1.0))
        box_ang = float(np.arccos(c_ang))
        if box_dxy > 0.015 or box_ang > np.deg2rad(6.0):
            box_moved = True
            reasons.append(f"box_moved(dxy={box_dxy:.3f}m,dang={np.degrees(box_ang):.1f}deg)")
            ax_v = box_v0.axis if (box_v0.axis @ ins_dir_vid) >= 0 else -box_v0.axis
            ax_e = box_e0.axis if (box_e0.axis @ ax_v) >= 0 else -box_e0.axis
            box_dyaw = wrap_angle(float(np.arctan2(ax_e[1], ax_e[0]) - np.arctan2(ax_v[1], ax_v[0])))

    if box_moved:
        c, s = np.cos(box_dyaw), np.sin(box_dyaw)
        ins_dir_e0 = np.array([c * ins_dir_vid[0] - s * ins_dir_vid[1],
                               s * ins_dir_vid[0] + c * ins_dir_vid[1]], dtype=float)
        ins_dir_e0 /= max(np.linalg.norm(ins_dir_e0), 1e-8)
    else:
        ins_dir_e0 = ins_dir_vid.copy()

    if len(pegs_v0) != len(pegs_e0):
        reasons.append(f"peg_count_mismatch(v0={len(pegs_v0)},e0={len(pegs_e0)})")
    e0_dists = sorted([(float(np.linalg.norm(p.center - peg_v0.center)), p) for p in pegs_e0], key=lambda x: x[0])
    target_peg = e0_dists[0][1]
    peg_disp = e0_dists[0][0]
    pegs_moved = peg_disp > 0.020
    if pegs_moved:
        reasons.append(f"target_peg_moved({peg_disp:.3f}m)")

    # Handle touching/merged peg clusters (e.g. two pegs forming a T/L shape -> width > 38mm):
    # isolate the single demonstrated peg using the known grasp pose (p_grasp_vid, R_g) on the static e0 cloud!
    if not pegs_moved and target_peg.width > 0.038 and np.all(np.isfinite(rpy_grasp_vid)):
        pw_e0, cols_e0, _ = backproject_depth(reset_pkt["depth"], reset_pkt["extrinsic"], rgb=reset_pkt["rgb"])
        if reset_pkt.get("wrist_depth") is not None and reset_pkt.get("wrist_extrinsic") is not None:
            pw_ew, cols_ew, _ = backproject_depth(reset_pkt["wrist_depth"], reset_pkt["wrist_extrinsic"],
                                                  K=reset_pkt.get("wrist_intrinsics"), rgb=reset_pkt.get("wrist"))
            if len(pw_ew) > 0:
                pw_e0 = np.vstack([pw_e0, pw_ew])
                cols_e0 = np.vstack([cols_e0, cols_ew])
        R_g_dm = Rot.from_euler("xyz", rpy_grasp_vid).as_matrix()
        ax_dm = _canonical_axis(R_g_dm[:2, 0])
        pp_dm = np.array([-ax_dm[1], ax_dm[0]])
        rel_dm = pw_e0[:, :2] - p_grasp_vid[:2]
        m_dm = (np.abs(rel_dm @ ax_dm) <= 0.105) & (np.abs(rel_dm @ pp_dm) <= 0.014) & \
               (pw_e0[:, 2] > target_peg.table_z + 0.006) & (pw_e0[:, 2] < target_peg.table_z + 0.036)
        if m_dm.sum() >= 30:
            pts_dm = pw_e0[m_dm]
            c_dm = cols_e0[m_dm]
            pa = (pts_dm[:, :2] - p_grasp_vid[:2]) @ ax_dm
            pr = (pts_dm[:, :2] - p_grasp_vid[:2]) @ pp_dm
            # Clip to contiguous cluster around grasp point (avoid grabbing another peg along the same line)
            a_lo, a_hi = np.percentile(pa, [2, 98])
            if a_hi - a_lo > 0.145:
                a_lo, a_hi = max(a_lo, -0.095), min(a_hi, 0.095)
            r_lo, r_hi = np.percentile(pr, [4, 96])
            ctr_dm = p_grasp_vid[:2] + 0.5 * (a_lo + a_hi) * ax_dm + 0.5 * (r_lo + r_hi) * pp_dm
            p_len_dm = float(np.clip(a_hi - a_lo, 0.09, 0.14))
            p_wid_dm = float(np.clip(r_hi - r_lo, 0.015, 0.026))
            p_top_dm = float(np.percentile(pts_dm[:, 2], 95) - target_peg.table_z)
            proj_dm = (pts_dm[:, :2] - ctr_dm) @ ax_dm
            ca_dm = np.median(c_dm[proj_dm > 0.005], axis=0) if (proj_dm > 0.005).sum() >= 3 else target_peg.color_a
            cb_dm = np.median(c_dm[proj_dm < -0.005], axis=0) if (proj_dm < -0.005).sum() >= 3 else target_peg.color_b
            target_peg = PegGeom(id=target_peg.id, center=ctr_dm, axis=ax_dm, length=p_len_dm, width=p_wid_dm,
                                 top=p_top_dm, table_z=target_peg.table_z, color_a=ca_dm, color_b=cb_dm, bbox=target_peg.bbox)
            pegs_e0 = [target_peg if p.id == target_peg.id else p for p in pegs_e0]
            along_dm = float((p_grasp_vid[:2] - target_peg.center) @ target_peg.axis)
            grasp_end_e0 = "A" if along_dm >= 0 else "B"
            grasp_frac = float(np.clip(abs(along_dm) / max(0.5 * target_peg.length, 0.03), 0.50, 0.70))
            reasons = [r for r in reasons if not r.startswith("grasp_near_midpoint") and not r.startswith("grasp_yaw_mismatch")]
    elif not pegs_moved:
        # When scene is static, fused front+wrist target_peg in e0 is unoccluded and cleaner than front-only peg_v0
        along_e0 = float((p_grasp_vid[:2] - target_peg.center) @ target_peg.axis)
        if abs(along_e0) > abs(along_v0) + 0.004 and abs(along_e0) >= 0.008:
            grasp_end_e0 = "A" if along_e0 >= 0 else "B"
            grasp_frac = float(np.clip(abs(along_e0) / max(0.5 * target_peg.length, 0.03), 0.50, 0.70))
            reasons = [r for r in reasons if not r.startswith("grasp_near_midpoint")]
        else:
            v0_grasp_vec = peg_v0.axis if grasp_end_v0 == "A" else -peg_v0.axis
            grasp_end_e0 = "A" if (target_peg.axis @ v0_grasp_vec) >= 0 else "B"
    else:
        g_col = peg_v0.color_a if grasp_end_v0 == "A" else peg_v0.color_b
        da = float(np.linalg.norm(target_peg.color_a - g_col))
        db = float(np.linalg.norm(target_peg.color_b - g_col))
        grasp_end_e0 = "A" if da <= db else "B"

    ins_side_label = "S1" if (ins_dir_e0 @ box_e0.axis) >= 0 else "S2"

    # Policy-native subgoal words (matching original RoboMME InsertPeg.py)
    g_xy = target_peg.end_xy(grasp_end_e0, 0.5)
    other_end = "B" if grasp_end_e0 == "A" else "A"
    o_xy = target_peg.end_xy(other_end, 0.5)
    grasp_dist_word = "near" if abs(g_xy[0] - (-0.615)) <= abs(o_xy[0] - (-0.615)) else "far"
    insert_way_word = "left" if ins_dir_e0[1] < 0 else "right"

    key_idx = {
        "v_clear": int(v_clear),
        "t_grasp_start": int(t_grasp_start),
        "t_closed": int(t_closed),
        "t_ins_start": int(t_ins_start),
        "t_vid_end": int(t_vid_end),
    }

    plan = CompiledPlan(
        box_e0=box_e0,
        pegs_e0=pegs_e0,
        target_peg=target_peg,
        grasp_end=grasp_end_e0,
        grasp_frac=grasp_frac,
        ins_dir=ins_dir_e0,
        ins_side_label=ins_side_label,
        insert_way_word=insert_way_word,
        grasp_dist_word=grasp_dist_word,
        z_ins_vid=z_end,
        finger_vid=finger_vid,
        evidence_reasons=reasons,
        lighting_anomaly=lighting_anomaly,
        pegs_moved=pegs_moved,
        box_moved=box_moved,
        vid_key_indices=key_idx,
    )
    diag = {"st_v0": st_v0, "st_e0": st_e0, "rgb_shift": rgb_shift, "d1": d1, "d2": d2, "peg_disp": peg_disp}
    if log:
        log(f"InsertPeg analyze: pegs={len(pegs_e0)} target=P{target_peg.id} end={grasp_end_e0} ({grasp_dist_word}) "
            f"side={ins_side_label} ({insert_way_word}) ins_dir={np.round(ins_dir_e0, 3).tolist()} "
            f"light_anom={lighting_anomaly} moved=(peg:{pegs_moved},box:{box_moved}) reasons={reasons}")
    return plan, diag


# ---------------------------------------------------------------------------------------------------------
# High-evidence VLM sheets & proactive compile verification (M4)
# ---------------------------------------------------------------------------------------------------------
def render_compile_evidence(dump_dir: Path, plan: CompiledPlan, demo_npz: dict, n_vid: int,
                            reset_pkt: dict, front_extrinsic: np.ndarray):
    """Write unbiased high-evidence annotated images & summary into dump_dir for VLM verification."""
    scale = 3
    front_rgb = np.asarray(reset_pkt["rgb"])
    H, W = front_rgb.shape[:2]
    im_exec = Image.fromarray(front_rgb).resize((W * scale, H * scale), Image.NEAREST)
    draw = ImageDraw.Draw(im_exec)

    for peg in plan.pegs_e0:
        u0, v0, u1, v1 = [int(round(c * scale)) for c in peg.bbox]
        draw.rectangle([u0 - 3, v0 - 3, u1 + 3, v1 + 3], outline=(255, 80, 80), width=2)
        draw.rectangle([u0 - 3, max(0, v0 - 18), u0 + 26, v0 - 2], fill=(0, 0, 0))
        draw.text((u0, max(0, v0 - 16)), f"P{peg.id}", fill=(255, 255, 255))
        for lbl, col in [("A", (0, 255, 255)), ("B", (255, 230, 0))]:
            exy = peg.end_xy(lbl, 0.72)
            u, v = project_world(np.array([exy[0], exy[1], peg.table_z + peg.top]), front_extrinsic)
            us, vs = int(round(u * scale)), int(round(v * scale))
            draw.ellipse([us - 5, vs - 5, us + 5, vs + 5], fill=col, outline=(0, 0, 0))
            draw.rectangle([us + 5, vs - 7, us + 20, vs + 7], fill=(0, 0, 0))
            draw.text((us + 7, vs - 6), lbl, fill=col)

    box = plan.box_e0
    u0, v0, u1, v1 = [int(round(c * scale)) for c in box.bbox]
    draw.rectangle([u0 - 2, v0 - 2, u1 + 2, v1 + 2], outline=(0, 255, 0), width=2)
    draw.text((u0, max(0, v0 - 16)), "BOX", fill=(0, 255, 0))
    for s_lbl, sign, col in [("S1", 1.0, (80, 255, 80)), ("S2", -1.0, (255, 140, 255))]:
        p_out = box.center - sign * (0.5 * box.depth + 0.085) * box.axis
        p_in = box.center - sign * (0.5 * box.depth + 0.015) * box.axis
        uo, vo = project_world(np.array([p_out[0], p_out[1], box.table_z + box.top * 0.6]), front_extrinsic)
        ui, vi = project_world(np.array([p_in[0], p_in[1], box.table_z + box.top * 0.6]), front_extrinsic)
        uos, vos = int(round(uo * scale)), int(round(vo * scale))
        uis, vis = int(round(ui * scale)), int(round(vi * scale))
        draw.line([uos, vos, uis, vis], fill=col, width=4)
        draw.ellipse([uis - 4, vis - 4, uis + 4, vis + 4], fill=col)
        draw.rectangle([uos - 14, vos - 10, uos + 16, vos + 10], fill=(0, 0, 0))
        draw.text((uos - 11, vos - 6), s_lbl, fill=col)

    im_exec.save(dump_dir / "ip_exec_annotated.png")

    vid_rgb = demo_npz["rgb"][:n_vid]
    vid_eef = demo_npz["eef"][:n_vid]
    ki = plan.vid_key_indices
    tg = ki.get("t_closed", min(n_vid - 1, 100))
    # Find post-lift frame where picked peg is lifted high off the table (its P<id> box is EMPTY on the table!)
    z_post = np.where(np.isfinite(vid_eef[tg:min(n_vid, tg + 110), 2]), vid_eef[tg:min(n_vid, tg + 110), 2], -1.0)
    t_lifted = tg + int(np.argmax(z_post)) if len(z_post) > 0 else min(n_vid - 1, tg + 60)
    grasp_ts = sorted(set(int(np.clip(tg + d, 0, n_vid - 1)) for d in (-30, -14, -4, 0, 12)))
    sz = 224
    # Top row: 5 dense grasp frames + 1 post-lift frame with P1..PN boxes overlaid (empty box = picked peg!)
    # Bottom row: per-peg zoomed A/B crops + 2 large zoomed BEFORE vs POST-LIFT peg-cluster panels
    n_cols = max(len(grasp_ts) + 1, len(plan.pegs_e0) + 2)
    g_canvas = Image.new("RGB", (sz * n_cols, sz * 2 + 44), (20, 20, 20))
    g_draw = ImageDraw.Draw(g_canvas)
    for j, t in enumerate(grasp_ts):
        g_draw.text((j * sz + 4, 4), f"vid t={t}", fill=(255, 255, 140))
        g_canvas.paste(Image.fromarray(vid_rgb[t]).resize((sz, sz)), (j * sz, 20))
    # Post-lift annotated panel (distinct per-peg colors + non-overlapping labels)
    peg_palette = [(255, 60, 60), (60, 255, 60), (60, 220, 255), (255, 80, 255), (255, 180, 40), (220, 255, 80)]
    def _draw_peg_boxes(tile_im: Image.Image, cu0: int, cv0: int, cw: int, ch: int):
        tdraw = ImageDraw.Draw(tile_im)
        used = []
        for k_p, peg in enumerate(plan.pegs_e0):
            col = peg_palette[k_p % len(peg_palette)]
            u0 = int(round((peg.bbox[0] - cu0) * sz / max(cw, 1)))
            v0 = int(round((peg.bbox[1] - cv0) * sz / max(ch, 1)))
            u1 = int(round((peg.bbox[2] - cu0) * sz / max(cw, 1)))
            v1 = int(round((peg.bbox[3] - cv0) * sz / max(ch, 1)))
            tdraw.rectangle([u0 - 2, v0 - 2, u1 + 2, v1 + 2], outline=col, width=2)
            cands = [(u0, max(1, v0 - 13)), (u0, min(sz - 13, v1 + 3)),
                     (max(1, u0 - 22), v0), (min(sz - 22, u1 + 3), v0)]
            lx, ly = cands[0]
            for cx, cy in cands:
                if all(abs(cx - ox) > 20 or abs(cy - oy) > 12 for ox, oy in used):
                    lx, ly = cx, cy
                    break
            used.append((lx, ly))
            tdraw.rectangle([lx - 1, ly - 1, lx + 19, ly + 11], fill=(0, 0, 0), outline=col)
            tdraw.text((lx + 1, ly), f"P{peg.id}", fill=col)

    lift_im = Image.fromarray(vid_rgb[t_lifted]).resize((sz, sz), Image.NEAREST)
    _draw_peg_boxes(lift_im, 0, 0, W, H)
    j_lift = len(grasp_ts)
    g_draw.text((j_lift * sz + 4, 4), f"POST-LIFT t={t_lifted} (empty=picked)", fill=(120, 255, 120))
    g_canvas.paste(lift_im, (j_lift * sz, 20))
    for j, peg in enumerate(plan.pegs_e0):
        u0, v0, u1, v1 = [int(round(c)) for c in peg.bbox]
        pad = 14
        cu0, cv0 = max(0, u0 - pad), max(0, v0 - pad)
        cu1, cv1 = min(W, u1 + pad), min(H, v1 + pad)
        crop = Image.fromarray(front_rgb[cv0:cv1, cu0:cu1]).resize((sz, sz), Image.NEAREST)
        cdraw = ImageDraw.Draw(crop)
        cw, ch = max(cu1 - cu0, 1), max(cv1 - cv0, 1)
        for lbl, col in [("A", (0, 255, 255)), ("B", (255, 230, 0))]:
            exy = peg.end_xy(lbl, 0.72)
            u, v = project_world(np.array([exy[0], exy[1], peg.table_z + peg.top]), front_extrinsic)
            ux = int(round((u - cu0) * sz / cw))
            vy = int(round((v - cv0) * sz / ch))
            cdraw.ellipse([ux - 6, vy - 6, ux + 6, vy + 6], fill=col, outline=(0, 0, 0))
            cdraw.rectangle([ux + 7, vy - 8, ux + 24, vy + 8], fill=(0, 0, 0))
            cdraw.text((ux + 10, vy - 6), lbl, fill=col)
        g_draw.text((j * sz + 4, sz + 24), f"crop P{peg.id} (A=cyan, B=yellow)", fill=(200, 255, 200))
        g_canvas.paste(crop, (j * sz, sz + 42))
    # Zoomed BEFORE vs POST-LIFT peg-cluster comparison (high-res disambiguation for adjacent/identical-color pegs!)
    if plan.pegs_e0:
        pu0 = min(int(round(p.bbox[0])) for p in plan.pegs_e0)
        pv0 = min(int(round(p.bbox[1])) for p in plan.pegs_e0)
        pu1 = max(int(round(p.bbox[2])) for p in plan.pegs_e0)
        pv1 = max(int(round(p.bbox[3])) for p in plan.pegs_e0)
        pad_z = 22
        cx_z, cy_z = 0.5 * (pu0 + pu1), 0.5 * (pv0 + pv1)
        half_z = max(0.5 * (pu1 - pu0) + pad_z, 0.5 * (pv1 - pv0) + pad_z, 36.0)
        zu0 = int(np.clip(round(cx_z - half_z), 0, W - 2))
        zv0 = int(np.clip(round(cy_z - half_z), 0, H - 2))
        zu1 = int(np.clip(round(cx_z + half_z), zu0 + 2, W))
        zv1 = int(np.clip(round(cy_z + half_z), zv0 + 2, H))
        zw, zh = max(zu1 - zu0, 1), max(zv1 - zv0, 1)
        t_bef = int(np.clip(ki.get("v_clear", 0), 0, n_vid - 1))
        jb = len(plan.pegs_e0)
        for off_j, (t_src, hdr, hcol) in enumerate([
            (t_bef, f"ZOOM BEFORE t={t_bef}", (255, 220, 120)),
            (t_lifted, f"ZOOM POST-LIFT (EMPTY=PICKED)", (120, 255, 120)),
        ]):
            z_im = Image.fromarray(vid_rgb[t_src][zv0:zv1, zu0:zu1]).resize((sz, sz), Image.NEAREST)
            _draw_peg_boxes(z_im, zu0, zv0, zw, zh)
            g_draw.text(((jb + off_j) * sz + 4, sz + 24), hdr, fill=hcol)
            g_canvas.paste(z_im, ((jb + off_j) * sz, sz + 42))
    g_canvas.save(dump_dir / "ip_video_grasp.png")

    ti0 = ki.get("t_ins_start", max(0, n_vid - 60))
    ti1 = ki.get("t_vid_end", n_vid - 1)
    ins_ts = sorted(set(int(round(x)) for x in np.linspace(max(0, ti0 - 15), ti1, 6)))
    i_canvas = Image.new("RGB", (sz * len(ins_ts), sz + 22), (20, 20, 20))
    i_draw = ImageDraw.Draw(i_canvas)
    for j, t in enumerate(ins_ts):
        i_draw.text((j * sz + 4, 4), f"vid t={t}", fill=(140, 255, 255))
        i_canvas.paste(Image.fromarray(vid_rgb[t]).resize((sz, sz)), (j * sz, 20))
    i_canvas.save(dump_dir / "ip_video_insert.png")

    lines = [
        f"Measured execution table objects ({len(plan.pegs_e0)} pegs + 1 box):",
        f"  BOX: xy=({box.center[0]:+.3f},{box.center[1]:+.3f}), top={box.top:.3f}m, "
        f"S1 enters toward ({box.axis[0]:+.2f},{box.axis[1]:+.2f}), S2 enters toward ({-box.axis[0]:+.2f},{-box.axis[1]:+.2f})",
    ]
    for peg in plan.pegs_e0:
        lines.append(
            f"  P{peg.id}: xy=({peg.center[0]:+.3f},{peg.center[1]:+.3f}), len={peg.length:.3f}m, "
            f"end A rgb={np.round(peg.color_a).astype(int).tolist()}, end B rgb={np.round(peg.color_b).astype(int).tolist()}"
        )
    (dump_dir / "ip_summary.txt").write_text("\n".join(lines) + "\n")


def run_compile_vlm(ctx, plan: CompiledPlan, demo_npz: dict, n_vid: int, front_extrinsic: np.ndarray):
    """Run proactive/reactive high-effort VLM verification of (target_peg, grasp_end, insert_side)."""
    variant = str(ctx.opts.get("variant") or os.environ.get("COMPASS_VARIANT", "plus")).strip().lower()
    if ctx.opts.get("disable_vlm") or os.environ.get("COMPASS_DISABLE_VLM") == "1" or variant in ("no_vlm", "novlm", "vlm_off", "c1"):
        return plan
    force = (os.environ.get("COMPASS_FORCE_VLM") == "1") or (variant in ("force_vlm", "vlm_on"))
    need_vlm = bool(
        force or
        len(plan.evidence_reasons) > 0 or
        len(plan.pegs_e0) >= 4 or
        plan.lighting_anomaly or
        plan.pegs_moved or
        plan.box_moved
    )
    if not need_vlm or ctx.skill is None:
        return plan

    render_compile_evidence(ctx.dump, plan, demo_npz, n_vid, ctx.reset, front_extrinsic)
    prev_eff = os.environ.get("COMPILE_EFFORT")
    prev_to = os.environ.get("COMPILE_TIMEOUT")
    os.environ["COMPILE_EFFORT"] = "high"
    os.environ["COMPILE_TIMEOUT"] = "110"
    try:
        ans = ctx.compile(retries=1)
    finally:
        if prev_eff is None:
            os.environ.pop("COMPILE_EFFORT", None)
        else:
            os.environ["COMPILE_EFFORT"] = prev_eff
        if prev_to is None:
            os.environ.pop("COMPILE_TIMEOUT", None)
        else:
            os.environ["COMPILE_TIMEOUT"] = prev_to

    plan.vlm_called = True
    plan.vlm_answer = ans
    if not isinstance(ans, dict) or not ans.get("confident", False):
        if ctx.log:
            ctx.log(f"InsertPeg VLM compile inconclusive: {ans}; keeping kinematic binding")
        return plan

    peg_map = {p.id: p for p in plan.pegs_e0}
    vid_id = ans.get("target_peg_id")
    vid_end = ans.get("grasp_end")
    vid_side = ans.get("insert_side")
    if vid_id not in peg_map or vid_end not in ("A", "B") or vid_side not in ("S1", "S2"):
        if ctx.log:
            ctx.log(f"InsertPeg VLM compile invalid fields: {ans}")
        return plan

    kin_tuple = (plan.target_peg.id, plan.grasp_end, plan.ins_side_label)
    vlm_tuple = (vid_id, vid_end, vid_side)
    plan.vlm_agreed = (kin_tuple == vlm_tuple)
    if ctx.log:
        ctx.log(f"InsertPeg VLM compile (high): vlm={vlm_tuple} vs kin={kin_tuple} agreed={plan.vlm_agreed} notes={ans.get('notes','')}")

    # Field-scoped VLM adoption: only override fields whose kinematic cue is genuinely uncertain!
    peg_uncertain = bool(plan.pegs_moved or any(
        k in r for r in plan.evidence_reasons for k in (
            "far_from_peg", "margin_small", "peg_count_mismatch", "target_peg_moved",
            "no_gripper_event", "eef_missing", "pegs_e0_empty"
        )
    ))
    end_uncertain = bool(peg_uncertain or any(
        k in r for r in plan.evidence_reasons for k in ("midpoint", "grasp_yaw_mismatch")
    ))
    side_uncertain = bool(plan.box_moved or any(
        k in r for r in plan.evidence_reasons for k in ("ins_dir", "no_gripper_event", "eef_missing", "box_e0_missing")
    ))
    if not plan.vlm_agreed and (peg_uncertain or end_uncertain or side_uncertain):
        adopted = []
        if peg_uncertain and vid_id != plan.target_peg.id:
            plan.target_peg = peg_map[vid_id]
            adopted.append(f"peg->P{vid_id}")
        if end_uncertain and vid_end != plan.grasp_end:
            plan.grasp_end = vid_end
            adopted.append(f"end->{vid_end}")
        if side_uncertain and vid_side != plan.ins_side_label:
            plan.ins_side_label = vid_side
            sign = 1.0 if vid_side == "S1" else -1.0
            if any("ins_dir" in r for r in plan.evidence_reasons):
                plan.ins_dir = (sign * plan.box_e0.axis).copy()
            elif (plan.ins_dir @ (sign * plan.box_e0.axis)) < 0:
                plan.ins_dir = -plan.ins_dir
            adopted.append(f"side->{vid_side}")
        if adopted:
            if ctx.log:
                ctx.log(f"InsertPeg: adopting VLM overrides {adopted} because kinematics uncertain ({plan.evidence_reasons})")
            g_xy = plan.target_peg.end_xy(plan.grasp_end, 0.5)
            o_xy = plan.target_peg.end_xy("B" if plan.grasp_end == "A" else "A", 0.5)
            plan.grasp_dist_word = "near" if abs(g_xy[0] + 0.615) <= abs(o_xy[0] + 0.615) else "far"
            plan.insert_way_word = "left" if plan.ins_dir[1] < 0 else "right"
    return plan


# ---------------------------------------------------------------------------------------------------------
# Wrist-depth in-hand peg calibration & 3D hole localization
# ---------------------------------------------------------------------------------------------------------
def calibrate_inhand_peg(o, table_z: float = 0.0) -> Optional[dict]:
    """Measure the held peg exact 3D centerline and tip in TCP frame from live wrist depth."""
    if o.wrist_depth is None or o.wrist_extrinsic is None:
        return None
    pw, _, _ = backproject_depth(o.wrist_depth, o.wrist_extrinsic, K=o.wrist_K, d_min=0.03, d_max=1.5)
    if len(pw) < 100:
        return None
    R_tcp = Rot.from_euler("xyz", o.rpy).as_matrix()
    ploc = (pw - o.p) @ R_tcp
    m = (pw[:, 2] > table_z + 0.095) & (ploc[:, 0] > 0.022) & (ploc[:, 0] < 0.125) & \
        (np.abs(ploc[:, 1]) < 0.028) & (np.abs(ploc[:, 2]) < 0.028)
    pts = ploc[m]
    if len(pts) < 120:
        return None
    # Select top-face points robustly (within 6mm of upper surface, then take UNBIASED median on center strip!)
    z_p15 = float(np.percentile(pts[:, 2], 15))
    top_pts = pts[(pts[:, 2] >= z_p15 - 0.003) & (pts[:, 2] <= z_p15 + 0.0032)]
    if len(top_pts) < 60:
        top_pts = pts[(pts[:, 2] >= z_p15 - 0.005) & (pts[:, 2] <= z_p15 + 0.005)]
    if len(top_pts) < 80:
        return None
    xs, ys = top_pts[:, 0], top_pts[:, 1]
    x_tip = float(np.percentile(xs, 99))
    if not (0.045 <= x_tip <= 0.12):
        return None
    bx, by, bw = [], [], []
    for x0 in np.arange(0.028, x_tip - 0.005, 0.004):
        sl = (xs >= x0) & (xs < x0 + 0.004)
        if sl.sum() >= 12:
            lo, hi = np.percentile(ys[sl], [4, 96])
            bx.append(x0 + 0.002)
            by.append(0.5 * (lo + hi))
            bw.append(hi - lo)
    if len(bx) < 4:
        return None
    slope, intercept = np.polyfit(bx, by, 1)
    peg_w = float(np.median(bw))
    if not (0.011 <= peg_w <= 0.034) or abs(slope) > 0.30:
        return None
    # Unbiased z_top_loc: median of points strictly on the center strip of the top face (avoids edge/noise bias!)
    y_center_line = slope * top_pts[:, 0] + intercept
    center_strip = top_pts[(top_pts[:, 0] > 0.030) & (top_pts[:, 0] < x_tip - 0.006) & (np.abs(top_pts[:, 1] - y_center_line) < 0.0055)]
    if len(center_strip) >= 30:
        z_top_loc = float(np.median(center_strip[:, 2]))
    else:
        z_top_loc = float(np.median(top_pts[:, 2]))
    # Parallel Panda finger pads physically center the square peg laterally (|y_tip| < 0.3mm);
    # the offset wrist camera (y_cam=-20mm) creates perspective side-wall bias (~1.1mm), so keep y_tip=0 unless gross skew!
    yaw_comp = float(np.arctan(slope)) if abs(np.arctan(slope)) > np.deg2rad(5.0) else 0.0
    y_tip = float(np.clip(slope * x_tip + intercept, -0.0018, 0.0018)) if abs(yaw_comp) > 0.0 else 0.0
    z_ctr_loc = float(z_top_loc + 0.5 * peg_w)
    if abs(z_ctr_loc) > 0.018:
        return None
    return {
        "x_tip": x_tip,
        "y_tip": y_tip,
        "z_ctr_loc": z_ctr_loc,
        "slope": float(slope),
        "yaw_err_rad": yaw_comp,
        "peg_w": peg_w,
        "n_pts": int(len(top_pts)),
    }


def extract_box_face_scan(o, box: BoxGeom, ins_dir: np.ndarray, peg_calib: dict, tcp_sign: int = 1) -> Optional[dict]:
    """Extract box entry vertical face plane and hole pixels in (lat, z) from one wrist-depth frame."""
    if o.wrist_depth is None or o.wrist_extrinsic is None:
        return None
    pw, _, _ = backproject_depth(o.wrist_depth, o.wrist_extrinsic, K=o.wrist_K, d_min=0.04, d_max=1.5)
    if len(pw) < 150:
        return None
    ins_3 = np.array([ins_dir[0], ins_dir[1], 0.0], dtype=float)
    ins_3 /= max(np.linalg.norm(ins_3), 1e-9)
    lat_3 = np.array([-ins_3[1], ins_3[0], 0.0], dtype=float)
    b_origin = np.array([box.center[0], box.center[1], 0.0], dtype=float)

    R_tcp = Rot.from_euler("xyz", o.rpy).as_matrix()
    ploc = (pw - o.p) @ R_tcp
    x_tip = float(peg_calib.get("x_tip", 0.085))
    z_ctr_loc = float(peg_calib.get("z_ctr_loc", 0.0))
    # Mask out BOTH the held peg (centered at z_ctr_loc) AND the Panda gripper fingers (±46mm wide)
    px_signed = ploc[:, 0] * float(tcp_sign)
    peg_mask = (px_signed > -0.060) & (px_signed < x_tip + 0.022) & \
               (np.abs(ploc[:, 1]) < 0.046) & (np.abs(ploc[:, 2] - z_ctr_loc) < 0.036)

    rel = pw - b_origin
    along = rel @ ins_3
    lat = rel @ lat_3
    zz = pw[:, 2]

    z_lo = box.table_z + 0.006
    z_hi = box.table_z + box.top - 0.004
    a_lo = -max(0.5 * box.depth + 0.030, 0.080)
    cand = (~peg_mask) & (along > a_lo) & (along < 0.02) & \
           (np.abs(lat) < box.width * 0.65 + 0.015) & (zz > z_lo) & (zz < z_hi)
    if cand.sum() < 40:
        return None

    # Fit the actual tilted vertical entry face plane: along_plane(lat) = a_face + face_slope * lat
    # Using front-most (15th percentile) along per 5mm lateral slice is immune to interior hole points
    # AND handles box-vs-ins_dir tilts up to +-20 deg without splitting the face or mislabeling wall as hole!
    a_front = float(np.percentile(along[cand], 10))
    band = cand & (along >= a_front - 0.008) & (along <= a_front + 0.022)
    if band.sum() < 40:
        return None
    lb, ab = lat[band], along[band]
    bl_lo, bl_hi = np.percentile(lb, [2, 98])
    sl_lats, sl_as = [], []
    for l0 in np.arange(bl_lo, bl_hi - 0.002, 0.005):
        sm = (lb >= l0) & (lb < l0 + 0.005)
        if sm.sum() >= 6:
            sl_lats.append(float(np.median(lb[sm])))
            sl_as.append(float(np.percentile(ab[sm], 15)))
    if len(sl_lats) >= 4:
        sl_l = np.asarray(sl_lats, dtype=float)
        sl_a = np.asarray(sl_as, dtype=float)
        face_slope, a_face = np.polyfit(sl_l, sl_a, 1)
        res_sl = np.abs(sl_a - (a_face + face_slope * sl_l))
        inl_sl = res_sl < max(0.003, float(np.median(res_sl)) * 2.5)
        if inl_sl.sum() >= 4:
            face_slope, a_face = np.polyfit(sl_l[inl_sl], sl_a[inl_sl], 1)
        face_slope = float(np.clip(face_slope, -0.35, 0.35))
        a_face = float(a_face)
    else:
        face_slope = 0.0
        a_face = float(np.percentile(ab, 20))

    behind_all = along - (a_face + face_slope * lat)
    on_face = cand & (np.abs(behind_all) < 0.0045)
    if on_face.sum() < 40:
        return None
    # Re-refine plane on all wall inliers for sub-mm precision
    lf, af = lat[on_face], along[on_face]
    if np.ptp(lf) > 0.030:
        face_slope, a_face = np.polyfit(lf, af, 1)
        face_slope = float(np.clip(face_slope, -0.35, 0.35))
        a_face = float(a_face)
        behind_all = along - (a_face + face_slope * lat)
        on_face = cand & (np.abs(behind_all) < 0.0040)
        if on_face.sum() < 35:
            return None
        lf = lat[on_face]

    l_min, l_max = np.percentile(lf, [1, 99])
    z_min, z_max = np.percentile(zz[on_face], [1, 99])

    # Exact ray intersection with the tilted entry plane: (p - b_origin) . (ins_3 - face_slope * lat_3) = a_face
    w2c = np.asarray(o.wrist_extrinsic, dtype=float).reshape(3, 4)
    c_w = -(w2c[:3, :3].T @ w2c[:3, 3])
    dirs_w = pw - c_w
    n_plane = ins_3 - face_slope * lat_3
    denom = dirs_w @ n_plane
    num = a_face - float((c_w - b_origin) @ n_plane)
    s = num / np.where(np.abs(denom) > 1e-6, denom, 1e-6)
    p_hit = c_w + s[:, None] * dirs_w
    l_hit = (p_hit - b_origin) @ lat_3
    z_hit = p_hit[:, 2]

    in_rect = (~peg_mask) & (s > 0.05) & (l_hit > l_min + 0.003) & (l_hit < l_max - 0.003) & \
              (z_hit > max(box.table_z + 0.005, z_min + 0.003)) & (z_hit < min(box.table_z + box.top - 0.003, z_max - 0.003))
    # Actual 3D point is > 2.5mm behind tilted entry plane => ray passed THROUGH the hole opening!
    is_hole = in_rect & (s < 0.992) & (behind_all > 0.0025)
    is_wall = in_rect & (np.abs(behind_all) <= 0.0025)
    # 3D floor points inside the through-hole give exact z_bot (independent of ray slant!)
    in_tunnel = is_hole & (behind_all > 0.003) & (behind_all < box.depth - 0.003) & (zz > box.table_z + 0.005)
    floor_z = zz[in_tunnel] if in_tunnel.any() else np.zeros(0, dtype=float)

    return {
        "a_face": a_face,
        "face_slope": face_slope,
        "l_range": (float(l_min), float(l_max)),
        "z_range": (float(z_min), float(z_max)),
        "hole_lz": np.stack([l_hit[is_hole], z_hit[is_hole]], axis=1) if is_hole.any() else np.zeros((0, 2)),
        "wall_lz": np.stack([l_hit[is_wall], z_hit[is_wall]], axis=1) if is_wall.any() else np.zeros((0, 2)),
        "floor_z": floor_z,
        "n_face": int(on_face.sum()),
    }


def fuse_hole_scans(scans: list, box: BoxGeom) -> Optional[dict]:
    """Fuse multiple wrist-depth scans on a 1mm (lat, z) grid to find the exact unoccluded square hole."""
    valid = [s for s in scans if s is not None and s["n_face"] >= 40]
    if not valid:
        return None
    a_face = float(np.median([s["a_face"] for s in valid]))
    face_slope = float(np.median([s["face_slope"] for s in valid]))
    l_min = float(min(s["l_range"][0] for s in valid))
    l_max = float(max(s["l_range"][1] for s in valid))
    z_min = float(min(s["z_range"][0] for s in valid))
    z_max = float(max(s["z_range"][1] for s in valid))

    hole_pts = np.vstack([s["hole_lz"] for s in valid if len(s["hole_lz"]) > 0]) if any(len(s["hole_lz"]) > 0 for s in valid) else np.zeros((0, 2))
    wall_pts = np.vstack([s["wall_lz"] for s in valid if len(s["wall_lz"]) > 0]) if any(len(s["wall_lz"]) > 0 for s in valid) else np.zeros((0, 2))
    floor_zs = np.concatenate([s["floor_z"] for s in valid if len(s.get("floor_z", ())) > 0]) if any(len(s.get("floor_z", ())) > 0 for s in valid) else np.zeros(0)
    if len(hole_pts) < 20:
        return None

    res = 0.001
    nl = max(10, int(np.ceil((l_max - l_min) / res)) + 1)
    nz = max(10, int(np.ceil((z_max - z_min) / res)) + 1)
    h_grid = np.zeros((nl, nz), dtype=int)
    w_grid = np.zeros((nl, nz), dtype=int)

    hi = np.clip(((hole_pts[:, 0] - l_min) / res).astype(int), 0, nl - 1)
    hj = np.clip(((hole_pts[:, 1] - z_min) / res).astype(int), 0, nz - 1)
    np.add.at(h_grid, (hi, hj), 1)
    if len(wall_pts) > 0:
        wi = np.clip(((wall_pts[:, 0] - l_min) / res).astype(int), 0, nl - 1)
        wj = np.clip(((wall_pts[:, 1] - z_min) / res).astype(int), 0, nz - 1)
        np.add.at(w_grid, (wi, wj), 1)

    mask = (h_grid > 0) & (h_grid >= w_grid)
    mask = ndimage.binary_closing(mask, iterations=2)
    mask = ndimage.binary_opening(mask, iterations=1)
    lbl, n_cc = ndimage.label(mask)
    if n_cc == 0:
        return None

    best = None
    for cid in range(1, n_cc + 1):
        ii, jj = np.where(lbl == cid)
        area_mm2 = len(ii)
        if area_mm2 < 70:
            continue
        l0, l1 = l_min + ii.min() * res, l_min + (ii.max() + 1) * res
        z0, z1 = z_min + jj.min() * res, z_min + (jj.max() + 1) * res
        wl, wz = l1 - l0, z1 - z0
        if not (0.012 <= wl <= 0.058 and 0.008 <= wz <= 0.058):
            continue
        # Refine z_bot from 3D horizontal floor plateau inside the through-hole (eliminates slant truncation!)
        z_bot = z0
        if len(floor_zs) >= 15:
            # Find the lowest dense horizontal cluster (floor of the tunnel, not side walls!)
            fz_p20 = float(np.percentile(floor_zs, 20))
            in_floor = floor_zs[np.abs(floor_zs - fz_p20) < 0.0025]
            if len(in_floor) >= 12:
                z_floor = float(np.median(in_floor))
                if z_floor < z1 - 0.014 and z_floor > box.table_z + 0.005:
                    z_bot = z_floor
        wz_full = z1 - z_bot
        # Also cross-check square hole: z_ctr_sq = z1 - 0.5 * wl
        z_ctr_bounds = 0.5 * (z_bot + z1)
        z_ctr_sq = z1 - 0.5 * wl
        if abs(wz_full - wl) <= 0.005:
            z_ctr = z_ctr_bounds
        else:
            z_ctr = 0.5 * (z_ctr_bounds + z_ctr_sq)
        aspect = max(wl, wz_full) / max(min(wl, wz_full), 1e-4)
        if aspect > 2.2:
            continue
        score = area_mm2 / (1.0 + abs(aspect - 1.0))
        if best is None or score > best["score"]:
            best = {
                "score": float(score),
                "a_face": a_face,
                "face_slope": face_slope,
                "lat_ctr": float(0.5 * (l0 + l1)),
                "z_ctr": float(z_ctr),
                "w_lat": float(wl),
                "w_z": float(wz_full),
                "area_mm2": int(area_mm2),
                "l_bounds": (float(l0), float(l1)),
                "z_bounds": (float(z_bot), float(z1)),
                "rect_l": (l_min, l_max),
                "rect_z": (z_min, z_max),
            }
    return best


def refine_peg_from_wrist(o, peg: PegGeom) -> PegGeom:
    """Refine target peg center, axis, and height from close-range overhead wrist depth."""
    if o.wrist_depth is None or o.wrist_extrinsic is None:
        return peg
    pw, _, _ = backproject_depth(o.wrist_depth, o.wrist_extrinsic, K=o.wrist_K, d_min=0.04, d_max=0.6)
    if len(pw) < 100:
        return peg
    perp = np.array([-peg.axis[1], peg.axis[0]])
    rel = pw[:, :2] - peg.center
    m = (np.abs(rel @ peg.axis) < max(0.065, peg.length * 0.65)) & \
        (np.abs(rel @ perp) < 0.024) & \
        (pw[:, 2] > peg.table_z + 0.008) & (pw[:, 2] < peg.table_z + 0.036)
    pts = pw[m]
    if len(pts) < 80:
        return peg
    c_xy = pts[:, :2].mean(axis=0)
    cov = np.cov((pts[:, :2] - c_xy).T)
    _, evecs = np.linalg.eigh(cov)
    ax = evecs[:, 1]
    ax = ax / max(np.linalg.norm(ax), 1e-9)
    if (ax @ peg.axis) < 0:
        ax = -ax
    pp = np.array([-ax[1], ax[0]])
    pa = (pts[:, :2] - c_xy) @ ax
    pr = (pts[:, :2] - c_xy) @ pp
    a0, a1 = np.percentile(pa, [1, 99])
    r0, r1 = np.percentile(pr, [2, 98])
    new_len = float(a1 - a0)
    new_wid = float(r1 - r0)
    if not (0.06 <= new_len <= 0.16 and 0.012 <= new_wid <= 0.036):
        return peg
    new_ctr = c_xy + 0.5 * (a0 + a1) * ax + 0.5 * (r0 + r1) * pp
    if np.linalg.norm(new_ctr - peg.center) > 0.025:
        return peg
    new_top = float(np.percentile(pts[:, 2], 95) - peg.table_z)
    return PegGeom(id=peg.id, center=new_ctr, axis=ax, length=new_len, width=new_wid, top=new_top,
                   table_z=peg.table_z, color_a=peg.color_a, color_b=peg.color_b, bbox=peg.bbox)


# ---------------------------------------------------------------------------------------------------------
# Premises
# ---------------------------------------------------------------------------------------------------------
class HoldingPegPremise(Premise):
    name = "holding_peg"
    cost = 0
    stale_after = None

    def __init__(self):
        self.active = False
        self.bad_streak = 0

    def check(self, o, step):
        if not self.active:
            self.bad_streak = 0
            return Check(OK, "not yet grasping")
        if 0.0032 <= o.finger <= 0.025:
            self.bad_streak = 0
            return Check(OK, f"finger={o.finger:.4f}")
        self.bad_streak += 1
        if self.bad_streak < 3:
            return Check(UNKNOWN, f"transient_finger={o.finger:.4f}")
        return Check(BROKEN, f"peg_lost finger={o.finger:.4f}")

    def resolve(self, window):
        return Resolution(True, "re_grasp", "mechanical:re_grasp")

    def best_guess(self, window):
        return Resolution(True, "re_grasp", "best_guess:re_grasp")


# ---------------------------------------------------------------------------------------------------------
# Seven-stage InsertPeg potential-field controller
# ---------------------------------------------------------------------------------------------------------
def mouth_visual_servo(o, box: BoxGeom, ins_dir: np.ndarray, a_face: float, hole_fit: dict, peg_calib: dict) -> Optional[tuple[float, float]]:
    """Differential close-range wrist visual servoing right in front of the hole mouth (~15mm).

    Measures both the held peg tip and the visible hole edges in the SAME wrist depth frame,
    canceling camera/FK/extrinsic biases. Returns (d_lat_corr, d_z_corr) or None.
    """
    if o.wrist_depth is None or o.wrist_extrinsic is None or hole_fit is None:
        return None
    pw, _, _ = backproject_depth(o.wrist_depth, o.wrist_extrinsic, K=o.wrist_K, d_min=0.03, d_max=1.0)
    if len(pw) < 150:
        return None
    ins_3 = np.array([ins_dir[0], ins_dir[1], 0.0], dtype=float)
    ins_3 /= max(np.linalg.norm(ins_3), 1e-9)
    lat_3 = np.array([-ins_3[1], ins_3[0], 0.0], dtype=float)
    b_origin = np.array([box.center[0], box.center[1], 0.0], dtype=float)

    rel = pw - b_origin
    along = rel @ ins_3
    lat = rel @ lat_3
    zz = pw[:, 2]

    # 1. Segment held peg tip right now in TCP frame
    R_tcp = Rot.from_euler("xyz", o.rpy).as_matrix()
    ploc = (pw - o.p) @ R_tcp
    x_tip = float(peg_calib.get("x_tip", 0.080))
    peg_m = (ploc[:, 0] > 0.030) & (ploc[:, 0] < x_tip + 0.008) & \
            (np.abs(ploc[:, 1]) < 0.020) & (np.abs(ploc[:, 2]) < 0.020) & (along < a_face - 0.004)
    if peg_m.sum() < 80:
        return None
    p_z = zz[peg_m]
    p_l = lat[peg_m]
    p_a = along[peg_m]
    # Top face of peg near the tip (strictly top horizontal surface within 1.5mm to avoid side-wall lateral bias!)
    tip_m = p_a > float(np.percentile(p_a, 98)) - 0.035
    if tip_m.sum() < 40:
        return None
    z_top_p = float(np.percentile(p_z[tip_m], 92))
    top_m = tip_m & (p_z >= z_top_p - 0.0018) & (p_z <= z_top_p + 0.0020)
    if top_m.sum() < 25:
        return None
    l_lo, l_hi = np.percentile(p_l[top_m], [4, 96])
    w_peg = float(l_hi - l_lo)
    if not (0.014 <= w_peg <= 0.028):
        return None
    lat_peg = 0.5 * (l_lo + l_hi)
    ctr_m = top_m & (np.abs(p_l - lat_peg) < 0.005)
    z_peg_top = float(np.median(p_z[ctr_m])) if ctr_m.sum() >= 15 else float(np.median(p_z[top_m]))
    z_peg_ctr = z_peg_top - 0.5 * w_peg

    # 2. Measure visible hole opening on vertical face a = a_face in the EXACT same frame
    w2c = np.asarray(o.wrist_extrinsic, dtype=float).reshape(3, 4)
    c_w = -(w2c[:3, :3].T @ w2c[:3, 3])
    dirs_w = pw - c_w
    denom = dirs_w @ ins_3
    num = a_face - ((c_w - b_origin) @ ins_3)
    s = num / np.where(np.abs(denom) > 1e-6, denom, 1e-6)
    p_hit = c_w + s[:, None] * dirs_w
    l_hit = (p_hit - b_origin) @ lat_3
    z_hit = p_hit[:, 2]

    hl0 = float(hole_fit["lat_ctr"])
    hz0 = float(hole_fit["z_ctr"])
    wl0 = float(hole_fit["w_lat"])
    wz0 = float(hole_fit["w_z"])
    near_hole = (~peg_m) & (s > 0.05) & (s < 0.992) & ((along - a_face) > 0.003) & \
                (np.abs(l_hit - hl0) < 0.5 * wl0 + 0.008) & (np.abs(z_hit - hz0) < 0.5 * wz0 + 0.008)
    if near_hole.sum() < 20:
        return None
    hl_lo, hl_hi = np.percentile(l_hit[near_hole], [3, 97])
    hz_hi = float(np.percentile(z_hit[near_hole], 98))
    w_vis = float(hl_hi - hl_lo)

    d_lat = 0.0
    # Lateral correction only if visible hole width matches AND peg width is clean (avoid offset-camera side bias)
    if abs(w_vis - wl0) < 0.0030 and abs(w_peg - float(peg_calib.get("peg_w", 0.020))) < 0.0020:
        d_lat = float(np.clip(0.5 * (hl_lo + hl_hi) - lat_peg, -0.0025, 0.0025))
    z_hole_ctr_now = hz_hi - 0.5 * wz0
    d_z = float(np.clip(z_hole_ctr_now - z_peg_ctr, -0.0035, 0.0035))
    return d_lat, d_z


def _build_archimedean_spiral(r_min: float = 0.0, r_max: float = 0.0036,
                              dr_per_rev: float = 0.00032, ds: float = 0.00038,
                              max_pts: int = 200) -> list[tuple[float, float]]:
    """Dense Archimedean spiral in (d_lat, d_z) covering r in [r_min, r_max]."""
    pts = []
    if r_min <= 0.0:
        pts.append((0.0, 0.0))
    theta = 0.6
    b = dr_per_rev / (2.0 * np.pi)
    while len(pts) < max_pts:
        r = b * theta
        if r > r_max:
            break
        if r >= r_min:
            pts.append((float(r * np.cos(theta)), float(r * np.sin(theta))))
        dtheta = ds / max(np.sqrt(r * r + b * b), 1e-4)
        theta += min(dtheta, 0.85)
    return pts


# 3-tier physical clearance schedules based on measured hole width w_min = min(w_lat, w_z):
# 1. Ultra-tight (<21.8mm, e.g. 20.4mm +-0.2mm): EVERY-POINT friction-free hop-and-tap [hop, probe, probe] (3 steps/pt)
#    at 0.22x0.24mm spacing (below 0.35mm opening, ZERO sideways wall friction bend!).
#    Pass 0 covers r <= 1.78mm (~155 pts = 465 steps) at yaw=0.00 deg, then +-0.80 deg yaw (~55 pts = 165 steps), then outer!
SPIRAL_TIGHT_INNER = _build_archimedean_spiral(0.0, 0.00178, dr_per_rev=0.00022, ds=0.00024, max_pts=160)
SPIRAL_TIGHT_OUTER = _build_archimedean_spiral(0.00172, 0.00265, dr_per_rev=0.00024, ds=0.00026, max_pts=110)
TIGHT_SEARCH_SCHEDULE = [
    (0.0, SPIRAL_TIGHT_INNER),
    (np.deg2rad(-0.80), SPIRAL_TIGHT_INNER[:55]),
    (np.deg2rad(+0.80), SPIRAL_TIGHT_INNER[:55]),
    (0.0, SPIRAL_TIGHT_OUTER),
    (np.deg2rad(-1.45), SPIRAL_TIGHT_INNER[:55]),
    (np.deg2rad(+1.45), SPIRAL_TIGHT_INNER[:55]),
]

# 2. Medium (21.8..26.5mm, e.g. 22.6mm +-1.3mm): fast 0.36mm spiral covers r <= 3.20mm in ~100 steps!
SPIRAL_MED = _build_archimedean_spiral(0.0, 0.00320, dr_per_rev=0.00035, ds=0.00039, max_pts=120)
MED_SEARCH_SCHEDULE = [
    (0.0, SPIRAL_MED),
    (np.deg2rad(-1.00), SPIRAL_MED[:85]),
    (np.deg2rad(+1.00), SPIRAL_MED[:85]),
    (np.deg2rad(-2.00), SPIRAL_MED[:85]),
    (np.deg2rad(+2.00), SPIRAL_MED[:85]),
]

# 3. Wide (>=26.5mm, e.g. 35mm): fast ~0.55mm continuous spiral
SPIRAL_WIDE = _build_archimedean_spiral(0.0, 0.00400, dr_per_rev=0.00052, ds=0.00058, max_pts=75)
WIDE_SEARCH_SCHEDULE = [
    (0.0, SPIRAL_WIDE),
    (np.deg2rad(-1.20), SPIRAL_WIDE[:55]),
    (np.deg2rad(+1.20), SPIRAL_WIDE[:55]),
    (np.deg2rad(-2.40), SPIRAL_WIDE[:55]),
    (np.deg2rad(+2.40), SPIRAL_WIDE[:55]),
]


def _slerp_limited_local(q0: np.ndarray, q1: np.ndarray, max_angle: float) -> np.ndarray:
    """Mirror of runtime.slerp_limited for pre-flight IK branch-jump verification."""
    q0 = np.asarray(q0, dtype=float)
    q1 = np.asarray(q1, dtype=float)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1, dot = -q1, -dot
    theta = 2.0 * np.arccos(min(dot, 1.0))
    if theta < 1e-6 or theta <= max_angle:
        return q1
    t = max_angle / theta
    half = 0.5 * theta
    out = (np.sin((1.0 - t) * half) * q0 + np.sin(t * half) * q1) / np.sin(half)
    return out / np.linalg.norm(out)


class InsertPegField:
    STAGES = ("approach_grasp", "grasp_peg", "lift_calibrate", "transit_to_peek",
              "scan_hole", "align_pre_insert", "insert_search")

    def __init__(self, ctx, plan: CompiledPlan):
        self.ctx = ctx
        self.ep = ctx.episode
        self.log = ctx.log
        self.plan = plan
        self.box = plan.box_e0
        self.pegs = list(plan.pegs_e0)
        self.peg = plan.target_peg
        self.grasp_end = plan.grasp_end
        self.grasp_frac = plan.grasp_frac
        self.ins_dir = plan.ins_dir.copy()
        self.ins_dir /= max(np.linalg.norm(self.ins_dir), 1e-9)

        self.k = 0
        self._changed = True
        self.stage_enter_step = 0
        self.approach_sub = 0       # 0: overhead (z=0.088 + wrist refine), 1: low open pre-grasp (z=top+0.012)
        self.transit_sub = 0        # 0: high-altitude move+yaw (z=0.225), 1: vertical descend to peek z
        self.grasp_closed_steps = 0
        self.grasp_hover_steps = 0
        self.grasp_retry_idx = 0
        self.wrong_end_aborts = 0
        self.peg_refined = False
        self.box_rechecked = False

        self.inhand_samples: list[dict] = []
        self.peg_calib = {
            "x_tip": 0.5 * self.peg.length * (1.0 + self.grasp_frac),
            "y_tip": 0.0,
            "z_ctr_loc": 0.0,
            "slope": 0.0,
            "yaw_err_rad": 0.0,
            "peg_w": min(max(self.peg.width, 0.018), 0.022),
            "calibrated": False,
        }

        self.peek_sub = 0
        self.hole_scans: list[dict] = []
        self.hole_fit: Optional[dict] = None
        self.hole_lat = 0.0
        self.hole_z = float(np.clip(plan.z_ins_vid, self.box.table_z + 0.020, self.box.table_z + self.box.top - 0.018))
        self.a_face = -0.5 * self.box.depth
        self.hole_vlm_used = False

        self.align_sub = 0
        self.mouth_servo_done = False
        self.pd_trim = np.zeros(3, dtype=float)
        self.insert_sub = "push"    # "push" | "spiral_glide"
        self.spiral_pass = 0
        self.spiral_idx = 0
        self.yaw_settle_steps = 0
        self.cur_lat_off = 0.0
        self.cur_z_off = 0.0
        self.cur_yaw_off = 0.0
        self.base_yaw_off = 0.0
        self.a_contact = None
        self.stall_ref_step = 0
        self.stall_ref_along = -9.9
        self.insert_retries = 0
        self._yaw_dir = 0           # +1 CCW, -1 CW, 0 geodesic/aligned
        self._yaw_mode = "simultaneous"  # "simultaneous" | "translate_first" | "rotate_first"
        self._yaw_plan_key = None
        self.tcp_sign = 1           # +1: TCP +X toward protruding peg tip; -1: 180-deg flip when +1 hits Panda joint7 dead zone

        self.hold_prem = HoldingPegPremise()
        self.fc = FailureCounter(reperceive_after=2, give_up_after=6, log=self.log)
        self.monitor = PremiseMonitor(
            [self.hold_prem],
            step_limit=ctx.step_limit,
            reserve=int(ctx.opts.get("reserve_steps", 160)),
            on_resolved=self._on_premise_resolved,
            log=self.log,
            trace=ctx.trace,
        )
        self._choose_tcp_sign(self.ep.obs)
        self._build_stages()
        self._set_stage_orientation(self.ep.obs)

    @property
    def grasp_xy(self) -> np.ndarray:
        return self.peg.end_xy(self.grasp_end, self.grasp_frac)

    @property
    def wrong_end_xy(self) -> np.ndarray:
        other = "B" if self.grasp_end == "A" else "A"
        return self.peg.end_xy(other, 0.65)

    @property
    def grasp_yaw(self) -> float:
        d = self.peg.insert_dir(self.grasp_end)
        psi = float(np.arctan2(d[1], d[0]))
        return psi if self.tcp_sign > 0 else wrap_angle(psi + np.pi)

    @property
    def insert_yaw(self) -> float:
        hole_yaw = float(np.arctan2(self.ins_dir[1], self.ins_dir[0]))
        psi = wrap_angle(hole_yaw + float(self.peg_calib.get("yaw_err_rad", 0.0)) + float(self.cur_yaw_off))
        return psi if self.tcp_sign > 0 else wrap_angle(psi + np.pi)

    @property
    def lat_dir(self) -> np.ndarray:
        return np.array([-self.ins_dir[1], self.ins_dir[0]], dtype=float)

    def _tip_world_to_tcp(self, p_tip_world: np.ndarray, psi_tcp: Optional[float] = None) -> np.ndarray:
        psi = self.insert_yaw if psi_tcp is None else float(psi_tcp)
        R_tcp = rot_for_yaw(psi)
        s = float(self.tcp_sign)
        p_tip_loc = np.array([
            s * float(self.peg_calib["x_tip"]),
            s * float(self.peg_calib["y_tip"]),
            float(self.peg_calib["z_ctr_loc"]),
        ], dtype=float)
        return np.asarray(p_tip_world, dtype=float) - R_tcp @ p_tip_loc

    def _tcp_to_tip_world(self, o) -> np.ndarray:
        R_tcp = Rot.from_euler("xyz", o.rpy).as_matrix()
        s = float(self.tcp_sign)
        p_tip_loc = np.array([
            s * float(self.peg_calib["x_tip"]),
            s * float(self.peg_calib["y_tip"]),
            float(self.peg_calib["z_ctr_loc"]),
        ], dtype=float)
        return o.p + R_tcp @ p_tip_loc

    def _hole_point(self, d_past_face: float, d_lat: float = 0.0, d_z: float = 0.0) -> np.ndarray:
        along = self.a_face + d_past_face
        lat = self.hole_lat + d_lat
        xy = self.box.center + along * self.ins_dir + lat * self.lat_dir
        z = float(np.clip(self.hole_z + d_z, self.box.table_z + 0.012, self.box.table_z + self.box.top - 0.010))
        return np.array([xy[0], xy[1], z], dtype=float)

    def _peek_tcp_goal(self, lat_offset: float, extra_back: float = 0.0, extra_z: float = 0.0) -> np.ndarray:
        # Wrist cam is +46.5mm along TCP +X; when tcp_sign=-1, TCP +X points away from box so hover higher & closer
        # so the camera still views the entry face cleanly while the peg clears the box top!
        base_back = 0.118 if self.tcp_sign > 0 else 0.028
        along = self.a_face - (base_back + extra_back)
        xy = self.box.center + along * self.ins_dir + lat_offset * self.lat_dir
        z = self.box.table_z + self.box.top + (0.008 if self.tcp_sign > 0 else 0.048) + extra_z
        return np.array([xy[0], xy[1], z], dtype=float)

    def _choose_tcp_sign(self, o):
        """Prefer tcp_sign=+1; automatically switch to 180-deg symmetric tcp_sign=-1 if +1 hits Panda joint7 dead zone."""
        p_grasp = np.array([self.grasp_xy[0], self.grasp_xy[1], 0.225], dtype=float)
        cur_yaw = yaw_from_quat(self.ep.kin.fk_pose(o.q)[1])
        for sign in (1, -1):
            self.tcp_sign = sign
            g_yaw = self.grasp_yaw
            i_yaw = self.insert_yaw
            p_peek = np.array([self._peek_tcp_goal(0.035)[0], self._peek_tcp_goal(0.035)[1], 0.225], dtype=float)
            ok1 = False
            q_mid = None
            for mode in ("simultaneous", "translate_first", "rotate_first"):
                for d in (+1, -1):
                    ok, _, _ = self._sim_ik_path(o.p, p_grasp, o.q, cur_yaw, g_yaw, d, mode)
                    if ok:
                        # Get end q at p_grasp, g_yaw
                        q_mid = self._sim_ik_end_q(o.p, p_grasp, o.q, cur_yaw, g_yaw, d, mode)
                        if q_mid is not None:
                            ok1 = True
                            break
                if ok1:
                    break
            if not ok1:
                continue
            ok2 = False
            for mode in ("simultaneous", "translate_first", "rotate_first"):
                for d in (+1, -1):
                    ok, _, _ = self._sim_ik_path(p_grasp, p_peek, q_mid, g_yaw, i_yaw, d, mode)
                    if ok:
                        ok2 = True
                        break
                if ok2:
                    break
            if ok2:
                if sign < 0 and self.log:
                    self.log("InsertPeg: selected tcp_sign=-1 (avoids Panda joint7 dead zone)")
                return
        self.tcp_sign = 1

    def _sim_ik_end_q(self, p_start: np.ndarray, p_end: np.ndarray, q_seed: np.ndarray,
                      yaw_start: float, yaw_end: float, direction: int, mode: str) -> Optional[np.ndarray]:
        arc = ((yaw_end - yaw_start) * float(direction)) % (2.0 * np.pi)
        if arc > 2.0 * np.pi - 1e-4:
            arc = 0.0
        n_rot = max(4, int(np.ceil(np.degrees(arc) / 8.0)))
        n_pos = max(4, int(np.ceil(float(np.linalg.norm(p_end - p_start)) / 0.015)))
        seed = np.asarray(q_seed, dtype=float).copy()
        steps = []
        if mode == "simultaneous":
            n = max(n_rot, n_pos)
            for i in range(1, n + 1):
                t = i / float(n)
                steps.append((p_start + t * (p_end - p_start), wrap_angle(yaw_start + direction * arc * t)))
        elif mode == "translate_first":
            for i in range(1, n_pos + 1):
                steps.append((p_start + (i / float(n_pos)) * (p_end - p_start), yaw_start))
            for i in range(1, n_rot + 1):
                steps.append((p_end, wrap_angle(yaw_start + direction * arc * (i / float(n_rot)))))
        else:
            for i in range(1, n_rot + 1):
                steps.append((p_start, wrap_angle(yaw_start + direction * arc * (i / float(n_rot)))))
            for i in range(1, n_pos + 1):
                steps.append((p_start + (i / float(n_pos)) * (p_end - p_start), yaw_end))
        for p_i, psi_i in steps:
            sol = self.ep.kin.ik(p_i, quat_for_yaw(psi_i), seed)
            if sol is None or float(np.max(np.abs(sol - seed))) > 0.36 or abs(float(sol[6])) > 2.83:
                return None
            seed = sol
        return seed

    def _fresh_bumps(self, goal: np.ndarray, include_wrong_end: bool = True, include_box: bool = True) -> list:
        bumps = []
        g = np.asarray(goal, dtype=float)
        def _maybe_add(b: Bump):
            if float(b.u(g)) > 1.15:
                bumps.append(b)
        for p in self.pegs:
            if p.id == self.peg.id:
                continue
            _maybe_add(Bump(
                name=f"peg_{p.id}",
                centre=np.array([p.center[0], p.center[1], p.table_z + 0.015]),
                half=np.array([0.032, 0.032, 0.028]),
                weight=1.2,
            ))
        if include_wrong_end:
            wxy = self.wrong_end_xy
            _maybe_add(Bump(
                name="wrong_peg_end",
                centre=np.array([wxy[0], wxy[1], self.peg.table_z + 0.012]),
                half=np.array([0.018, 0.018, 0.030]),
                weight=1.0,
            ))
        if include_box:
            _maybe_add(Bump(
                name="box",
                centre=np.array([self.box.center[0], self.box.center[1], self.box.table_z + 0.5 * self.box.top]),
                half=np.array([0.5 * self.box.depth + 0.014, 0.5 * self.box.width + 0.014, 0.5 * self.box.top + 0.014]),
                weight=1.5,
            ))
        return bumps

    def _build_stages(self):
        gxy = self.grasp_xy
        z_grasp = float(self.peg.table_z + max(0.009, 0.50 * self.peg.top))
        prompt_grasp = f"Pick up the peg by grasping the {self.plan.grasp_dist_word} end"
        prompt_insert = f"Insert the peg from the {self.plan.insert_way_word} side"

        min_other = min((float(np.linalg.norm(p.center - gxy)) for p in self.pegs if p.id != self.peg.id), default=9.9)
        # Straddle peg cleanly with open fingers (0.76..0.82 * peg.top ~ 15.5mm: below peg top so no mid-air close,
        # yet well above table so zero table-bump roll/yaw tilt!)
        z_pre_open = float(self.peg.table_z + (0.76 if min_other > 0.048 else 0.82) * self.peg.top)
        z_app = 0.088 if self.approach_sub == 0 else max(0.014, z_pre_open)
        g_app = np.array([gxy[0], gxy[1], z_app], dtype=float)
        g_grp = np.array([gxy[0], gxy[1], z_grasp], dtype=float)
        g_lft = np.array([gxy[0], gxy[1], 0.225], dtype=float)

        if self.peek_sub == 0:
            g_peek = self._peek_tcp_goal(0.035)
        elif self.peek_sub == 1:
            g_peek = self._peek_tcp_goal(-0.035)
        else:
            g_peek = self._peek_tcp_goal(0.0, extra_back=0.016, extra_z=0.008)
        g_trans = np.array([g_peek[0], g_peek[1], 0.225], dtype=float) if self.transit_sub == 0 else g_peek.copy()

        d_align = -0.038 if self.align_sub == 0 else -0.012
        g_align = self._tip_world_to_tcp(self._hole_point(d_align, self.cur_lat_off, self.cur_z_off))
        if self.align_sub == 1:
            g_align = g_align + self.pd_trim
        g_align[2] = max(g_align[2], self.box.table_z + 0.009)

        g_ins = self._tip_world_to_tcp(self._hole_point(0.072, self.cur_lat_off, self.cur_z_off)) + self.pd_trim
        g_ins[2] = max(g_ins[2], self.box.table_z + 0.009)

        empty_ws = lambda g: Workspace(g, 0.0, 0.0)
        self._stages = [
            Stage("approach_grasp", g_app, [0.02, 0.02, 0.02], empty_ws(g_app),
                  self._fresh_bumps(g_app, include_wrong_end=False, include_box=(self.approach_sub == 0)),
                  prompt=prompt_grasp, gripper=1.0, transit_z=0.22,
                  floor_z=(0.015 if self.approach_sub == 0 else 0.008)),
            Stage("grasp_peg", g_grp, [0.015, 0.015, 0.020],
                  Workspace(g_grp, radius=0.028, z_max=0.065, guard=0.45),
                  self._fresh_bumps(g_grp, include_wrong_end=True, include_box=True),
                  prompt=prompt_grasp, gripper=1.0, transit_z=0.20, floor_z=0.008),
            Stage("lift_calibrate", g_lft, [0.02, 0.02, 0.02], empty_ws(g_lft),
                  [], prompt=prompt_insert, gripper=-1.0, transit_z=0.24, floor_z=0.010),
            Stage("transit_to_peek", g_trans, [0.02, 0.02, 0.02], empty_ws(g_trans),
                  self._fresh_bumps(g_trans, include_wrong_end=False, include_box=True),
                  prompt=prompt_insert, gripper=-1.0, transit_z=0.23, floor_z=0.040),
            Stage("scan_hole", g_peek, [0.015, 0.015, 0.015], empty_ws(g_peek),
                  [], prompt=prompt_insert, gripper=-1.0, transit_z=0.22, floor_z=0.040),
            Stage("align_pre_insert", g_align, [0.01, 0.01, 0.01], empty_ws(g_align),
                  [], prompt=prompt_insert, gripper=-1.0, transit_z=0.18, floor_z=0.008),
            Stage("insert_search", g_ins, [0.01, 0.01, 0.01], empty_ws(g_ins),
                  [], prompt=prompt_insert, gripper=-1.0, transit_z=0.18, floor_z=0.008),
        ]

    def _sim_ik_path(self, p_start: np.ndarray, p_end: np.ndarray, q_seed: np.ndarray,
                     yaw_start: float, yaw_end: float, direction: int, mode: str) -> tuple[bool, float, float]:
        """Simulate Panda IK along a unidirectional yaw arc (+1 CCW or -1 CW) to guarantee zero branch flips."""
        arc = ((yaw_end - yaw_start) * float(direction)) % (2.0 * np.pi)
        if arc > 2.0 * np.pi - 1e-4:
            arc = 0.0
        n_rot = max(4, int(np.ceil(np.degrees(arc) / 8.0)))
        n_pos = max(4, int(np.ceil(float(np.linalg.norm(p_end - p_start)) / 0.015)))
        seed = np.asarray(q_seed, dtype=float).copy()
        max_dq = 0.0
        max_q6 = abs(float(seed[6]))

        def _step_ik(p_i, psi_i):
            nonlocal seed, max_dq, max_q6
            sol = self.ep.kin.ik(p_i, quat_for_yaw(psi_i), seed)
            if sol is None:
                return False
            dq = float(np.max(np.abs(sol - seed)))
            if dq > 0.36 or abs(float(sol[6])) > 2.83:
                return False
            max_dq = max(max_dq, dq)
            max_q6 = max(max_q6, abs(float(sol[6])))
            seed = sol
            return True

        if mode == "simultaneous":
            n = max(n_rot, n_pos)
            for i in range(1, n + 1):
                t = i / float(n)
                p_i = p_start + t * (p_end - p_start)
                psi_i = wrap_angle(yaw_start + direction * arc * t)
                if not _step_ik(p_i, psi_i):
                    return False, 9.9, 9.9
        elif mode == "translate_first":
            for i in range(1, n_pos + 1):
                p_i = p_start + (i / float(n_pos)) * (p_end - p_start)
                if not _step_ik(p_i, yaw_start):
                    return False, 9.9, 9.9
            for i in range(1, n_rot + 1):
                psi_i = wrap_angle(yaw_start + direction * arc * (i / float(n_rot)))
                if not _step_ik(p_end, psi_i):
                    return False, 9.9, 9.9
        else:  # rotate_first
            for i in range(1, n_rot + 1):
                psi_i = wrap_angle(yaw_start + direction * arc * (i / float(n_rot)))
                if not _step_ik(p_start, psi_i):
                    return False, 9.9, 9.9
            for i in range(1, n_pos + 1):
                p_i = p_start + (i / float(n_pos)) * (p_end - p_start)
                if not _step_ik(p_i, yaw_end):
                    return False, 9.9, 9.9
        return True, max_dq, max_q6

    def _plan_yaw_path(self, o, desired_yaw: float, p_goal: np.ndarray):
        """Choose verified jump-free yaw rotation direction (+1 CCW / -1 CW) and sequencing mode."""
        cur_yaw = yaw_from_quat(self.ep.kin.fk_pose(o.q)[1])
        diff = wrap_angle(desired_yaw - cur_yaw)
        if abs(diff) < np.deg2rad(3.0):
            self._yaw_dir = 1 if diff >= 0 else -1
            self._yaw_mode = "simultaneous"
            return
        candidates = []
        for mode in ("simultaneous", "translate_first", "rotate_first"):
            for d in (+1, -1):
                arc = ((desired_yaw - cur_yaw) * float(d)) % (2.0 * np.pi)
                ok, max_dq, max_q6 = self._sim_ik_path(o.p, p_goal, o.q, cur_yaw, desired_yaw, d, mode)
                if ok:
                    mode_pen = 0.0 if mode == "simultaneous" else 1.5
                    candidates.append((mode_pen + arc + 0.15 * max_q6, d, mode))
            if candidates:
                break
        if candidates:
            candidates.sort(key=lambda x: x[0])
            _, self._yaw_dir, self._yaw_mode = candidates[0]
        else:
            # Fallback: prefer direction that moves q[6] toward 0 (since dq6 ~ -dyaw)
            self._yaw_dir = 1 if o.q[6] >= 0.0 else -1
            self._yaw_mode = "simultaneous"

    def _desired_stage_yaw(self) -> float:
        name = self.STAGES[self.k]
        if name in ("approach_grasp", "grasp_peg", "lift_calibrate"):
            return self.grasp_yaw
        return self.insert_yaw

    def _set_stage_orientation(self, o, force_replan: bool = False):
        self.ep.restore_orientation = True
        desired_yaw = self._desired_stage_yaw()
        goal = self.stage().goal
        plan_key = (self.k, self.approach_sub, self.transit_sub, self.peek_sub, round(desired_yaw, 3))
        if force_replan or self._yaw_plan_key != plan_key:
            self._plan_yaw_path(o, desired_yaw, goal)
            self._yaw_plan_key = plan_key

        cur_yaw = yaw_from_quat(self.ep.kin.fk_pose(o.q)[1])
        if self._yaw_mode == "translate_first" and float(np.linalg.norm(o.p[:2] - goal[:2])) > 0.035:
            self.ep.home_quat = quat_for_yaw(cur_yaw)
            return
        short_diff = abs(wrap_angle(desired_yaw - cur_yaw))
        if short_diff <= np.deg2rad(25.0):
            # Already within 25 deg: lock directly onto desired_yaw (prevents 359.9-deg wrap-around on tiny overshoot!)
            self.ep.home_quat = quat_for_yaw(desired_yaw)
        else:
            d = self._yaw_dir if self._yaw_dir in (+1, -1) else (1 if wrap_angle(desired_yaw - cur_yaw) >= 0 else -1)
            # Step 32 deg ahead in the verified jump-free direction so slerp_limited NEVER takes the bad geodesic!
            self.ep.home_quat = quat_for_yaw(wrap_angle(cur_yaw + d * np.deg2rad(32.0)))

    def _guard_chunk_ik(self, o, pts: np.ndarray) -> np.ndarray:
        """Verify chunk IK rollout matches runtime.cartesian_to_joint without any branch flip (>0.38 rad jump)."""
        rot_step = np.deg2rad(2.0)
        q_now = self.ep.kin.fk_pose(o.q)[1]

        def _check(pts_arr):
            seed = o.q.copy()
            for k, p in enumerate(pts_arr, start=1):
                quat = _slerp_limited_local(q_now, self.ep.home_quat, k * rot_step) if self.ep.restore_orientation else q_now
                sol = self.ep.kin.ik(p, quat, seed)
                if sol is None or float(np.max(np.abs(sol - seed))) > 0.38:
                    return False, k - 1
                seed = sol
            return True, len(pts_arr)

        ok, bad_idx = _check(pts)
        if ok:
            return pts
        # Re-plan yaw path from live pose and retry
        self._set_stage_orientation(o, force_replan=True)
        ok, bad_idx = _check(pts)
        if ok:
            return pts
        # Try holding current yaw during this translation chunk (prevents joint7 crash during XY shift)
        cur_yaw = yaw_from_quat(q_now)
        self.ep.home_quat = quat_for_yaw(cur_yaw)
        ok, bad_idx2 = _check(pts)
        if ok:
            return pts
        keep = max(1, bad_idx2)
        return pts[:keep]

    def _transition(self, new_k: int, o, reason: str, events: list):
        self.k = new_k
        self._changed = True
        self.stage_enter_step = o.step
        self._build_stages()
        self._set_stage_orientation(o)
        events.append(f"stage->{self.STAGES[self.k]} ({reason})")

    def _on_premise_resolved(self, name: str, r: Resolution):
        if name == "holding_peg" and r.value == "re_grasp":
            self.hold_prem.active = False
            self.hold_prem.bad_streak = 0
            self.grasp_closed_steps = 0
            self.grasp_hover_steps = 0
            self.approach_sub = 0
            self.transit_sub = 0
            self._yaw_plan_key = None
            self.inhand_samples.clear()
            self.stage_enter_step = self.ep.obs.step
            self.k = 0
            self._changed = True
            self._build_stages()

    def _apply_hole_fit(self, fit: dict, o, events: list):
        self.hole_fit = fit
        # Exact 2D world vector from box.center to hole center on the tilted entry plane
        ins_old = self.ins_dir.copy()
        lat_old = self.lat_dir.copy()
        along_at_hole = float(fit["a_face"] + fit["face_slope"] * fit["lat_ctr"])
        rel_w = along_at_hole * ins_old + float(fit["lat_ctr"]) * lat_old
        self.a_face = along_at_hole
        self.hole_lat = float(fit["lat_ctr"])
        self.hole_z = fit["z_ctr"]
        # Only refine ins_dir yaw from plane-fitted face_slope when the box actually moved/rotated!
        # Static-box video ins_dir is already 0.01-deg exact; side-wall bleed in face_slope on static boxes
        # causes false 5-12 deg skews that fail final insertion alignment!
        d_ang = float(np.clip(-np.arctan(fit["face_slope"]), -np.deg2rad(15.0), np.deg2rad(15.0)))
        applied_dyaw = 0.0
        if self.plan.box_moved:
            applied_dyaw = d_ang
            c, s = np.cos(d_ang), np.sin(d_ang)
            nd = np.array([c * ins_old[0] - s * ins_old[1],
                           s * ins_old[0] + c * ins_old[1]])
            self.ins_dir = nd / np.linalg.norm(nd)
            self.a_face = float(rel_w @ self.ins_dir)
            self.hole_lat = float(rel_w @ self.lat_dir)
        events.append(
            f"hole_found(a_face={self.a_face:+.4f},lat={self.hole_lat:+.4f},z={self.hole_z:.4f},"
            f"w={fit['w_lat']*1000:.1f}x{fit['w_z']*1000:.1f}mm,dyaw={np.degrees(applied_dyaw):+.2f}deg)"
        )
        self.align_sub = 0
        self.pd_trim = np.zeros(3, dtype=float)
        self._transition(5, o, "scan_complete", events)

    def stage(self) -> Stage:
        return self._stages[min(self.k, len(self._stages) - 1)]

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def gripper(self, o, cmd: float) -> float:
        name = self.STAGES[self.k]
        if name == "approach_grasp":
            return 1.0
        if name == "grasp_peg":
            # Prevent premature empty mid-air closes; pi0.5 owns closure once straddling the peg!
            if o.p[2] > self.peg.table_z + self.peg.top + 0.001:
                return 1.0
            return cmd
        if name in ("lift_calibrate", "transit_to_peek", "scan_hole", "align_pre_insert", "insert_search"):
            return -1.0
        return cmd

    def _run_hole_vlm_fallback(self, o):
        variant = str(self.ctx.opts.get("variant") or os.environ.get("COMPASS_VARIANT", "plus")).strip().lower()
        if self.hole_vlm_used or self.ctx.opts.get("disable_vlm") or os.environ.get("COMPASS_DISABLE_VLM") == "1" or variant in ("no_vlm", "novlm", "vlm_off", "c1") or self.ctx.skill is None:
            return False
        self.hole_vlm_used = True
        wrist = np.asarray(o.wrist)
        H, W = wrist.shape[:2]
        sc = 3
        im = Image.fromarray(wrist).resize((W * sc, H * sc), Image.NEAREST)
        draw = ImageDraw.Draw(im)
        x0, y0, x1, y1 = int(0.15 * W * sc), int(0.02 * H * sc), int(0.85 * W * sc), int(0.65 * H * sc)
        gw, gh = (x1 - x0) / 5.0, (y1 - y0) / 5.0
        cid = 1
        cell_uv = {}
        for r in range(5):
            for c in range(5):
                cx0, cy0 = int(x0 + c * gw), int(y0 + r * gh)
                cx1, cy1 = int(x0 + (c + 1) * gw), int(y0 + (r + 1) * gh)
                draw.rectangle([cx0, cy0, cx1, cy1], outline=(0, 255, 255), width=1)
                draw.text((cx0 + 4, cy0 + 4), str(cid), fill=(255, 255, 0))
                cell_uv[cid] = ((cx0 + cx1) / (2.0 * sc), (cy0 + cy1) / (2.0 * sc))
                cid += 1
        k_reb = sum(1 for c in self.ctx.calls if c.get("kind") == "rebuild") + 1
        reb_dir = self.ctx.out / f"rebuild{k_reb}" / "ep0"
        reb_dir.mkdir(parents=True, exist_ok=True)
        im.save(reb_dir / "ip_hole_grid.png")
        prev_eff = os.environ.get("COMPILE_EFFORT")
        prev_to = os.environ.get("COMPILE_TIMEOUT")
        os.environ["COMPILE_EFFORT"] = "high"
        os.environ["COMPILE_TIMEOUT"] = "110"
        try:
            ans, _ = self.ctx.rebuild([(o.step, o)], "Locate the square hole center cell on the box entry face.")
        finally:
            if prev_eff is None:
                os.environ.pop("COMPILE_EFFORT", None)
            else:
                os.environ["COMPILE_EFFORT"] = prev_eff
            if prev_to is None:
                os.environ.pop("COMPILE_TIMEOUT", None)
            else:
                os.environ["COMPILE_TIMEOUT"] = prev_to
        if isinstance(ans, dict) and ans.get("confident") and ans.get("cell_id") in cell_uv and o.wrist_extrinsic is not None:
            u, v = cell_uv[ans["cell_id"]]
            K = DEFAULT_K if o.wrist_K is None else np.asarray(o.wrist_K, dtype=float).reshape(3, 3)
            w2c = np.asarray(o.wrist_extrinsic, dtype=float).reshape(3, 4)
            ray_c = np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0])
            ray_w = w2c[:3, :3].T @ ray_c
            c_w = -(w2c[:3, :3].T @ w2c[:3, 3])
            ins_3 = np.array([self.ins_dir[0], self.ins_dir[1], 0.0])
            b_orig = np.array([self.box.center[0], self.box.center[1], 0.0])
            denom = float(ray_w @ ins_3)
            if abs(denom) > 1e-4:
                s = (self.a_face - float((c_w - b_orig) @ ins_3)) / denom
                if s > 0.02:
                    p_hit = c_w + s * ray_w
                    lat_3 = np.array([self.lat_dir[0], self.lat_dir[1], 0.0])
                    self.hole_lat = float(np.clip((p_hit - b_orig) @ lat_3, -0.030, 0.030))
                    self.hole_z = float(np.clip(p_hit[2], self.box.table_z + 0.018, self.box.table_z + self.box.top - 0.015))
                    if self.log:
                        self.log(f"InsertPeg VLM hole fallback -> cell={ans['cell_id']} lat={self.hole_lat:+.4f} z={self.hole_z:.4f}")
                    return True
        return False

    def forced_plan(self, o):
        name = self.STAGES[self.k]
        st = self.stage()
        self._set_stage_orientation(o)

        if name == "grasp_peg":
            if self.grasp_hover_steps >= 10 and o.p[2] > self.peg.table_z + 0.018 and o.finger > 0.028:
                self.grasp_hover_steps = 0
                pre_goal = np.array([self.grasp_xy[0], self.grasp_xy[1], self.peg.table_z + 0.012], dtype=float)
                tmp = Stage("pre_grasp_open", pre_goal, [0.01, 0.01, 0.01], Workspace(pre_goal, 0.0, 0.0),
                            [], gripper=1.0, floor_z=0.008)
                pts, _ = correction_path(tmp, o.p, 8, max_step=0.008, budget=0.06)
                pts = self._guard_chunk_ik(o, pts)
                return {"name": "pre_grasp_open_position", "points": pts, "grippers": [1.0] * len(pts)}
            return None

        if name == "approach_grasp":
            pts, _ = correction_path(st, o.p, 12, max_step=0.012, budget=0.14)
            pts = self._guard_chunk_ik(o, pts)
            return {"name": "channel_approach_grasp", "points": pts, "grippers": [1.0] * len(pts)}

        if name == "lift_calibrate":
            pts, _ = correction_path(st, o.p, 10, max_step=0.011, budget=0.12)
            pts = self._guard_chunk_ik(o, pts)
            return {"name": "channel_lift", "points": pts, "grippers": [-1.0] * len(pts)}

        if name == "transit_to_peek":
            if self._yaw_mode == "rotate_first":
                cur_yaw = yaw_from_quat(self.ep.kin.fk_pose(o.q)[1])
                if abs(wrap_angle(cur_yaw - self.insert_yaw)) > np.deg2rad(6.0):
                    pts = np.tile(np.array([o.p[0], o.p[1], max(o.p[2], 0.220)]), (10, 1))
                    pts = self._guard_chunk_ik(o, pts)
                    return {"name": "channel_transit_rotate_in_place", "points": pts, "grippers": [-1.0] * len(pts)}
            pts, _ = correction_path(st, o.p, 12, max_step=0.012, budget=0.15)
            pts = self._guard_chunk_ik(o, pts)
            return {"name": "channel_transit_peek", "points": pts, "grippers": [-1.0] * len(pts)}

        if name == "scan_hole":
            pts, _ = correction_path(st, o.p, 8, max_step=0.010, budget=0.09)
            pts = self._guard_chunk_ik(o, pts)
            return {"name": "channel_scan_hole", "points": pts, "grippers": [-1.0] * len(pts)}

        if name == "align_pre_insert":
            pts, _ = correction_path(st, o.p, 8, max_step=0.008, budget=0.07)
            pts = self._guard_chunk_ik(o, pts)
            return {"name": "channel_align_pre_insert", "points": pts, "grippers": [-1.0] * len(pts)}

        if name == "insert_search":
            if self.insert_sub == "spiral_glide" and self.a_contact is not None:
                d_rel = self.a_contact - self.a_face
                if d_rel > 0.004:
                    # Already partially inside hole: accumulate base_yaw_off + fast micro-dither & yaw relaxation!
                    in_hole_pts = [(0.0, 0.0), (0.00035, 0.0), (-0.00035, 0.0), (0.0, 0.00035), (0.0, -0.00035),
                                   (0.0003, 0.0003), (-0.0003, 0.0003), (-0.0003, -0.0003), (0.0003, -0.0003)]
                    in_hole_dyaws = [0.0, np.deg2rad(-0.55), np.deg2rad(+0.55), np.deg2rad(-1.10), np.deg2rad(+1.10),
                                     np.deg2rad(-1.70), np.deg2rad(+1.70)]
                    p_idx = self.spiral_pass % len(in_hole_dyaws)
                    if self.spiral_idx >= len(in_hole_pts):
                        self.spiral_idx = 0
                        self.spiral_pass = (self.spiral_pass + 1) % len(in_hole_dyaws)
                        p_idx = self.spiral_pass
                    y_des = float(np.clip(self.base_yaw_off + in_hole_dyaws[p_idx], -np.deg2rad(5.0), np.deg2rad(5.0)))
                    if abs(self.cur_yaw_off - y_des) > 1e-4:
                        self.cur_yaw_off = y_des
                        self._set_stage_orientation(o, force_replan=True)
                    dl, dz = in_hole_pts[self.spiral_idx]
                    self.cur_lat_off, self.cur_z_off = dl, dz
                    self.spiral_idx += 1
                    p_clear = self._tip_world_to_tcp(self._hole_point(d_rel - 0.0014, dl, dz)) + self.pd_trim
                    p_probe = self._tip_world_to_tcp(self._hole_point(d_rel + 0.0080, dl, dz)) + self.pd_trim
                    for pp in (p_clear, p_probe):
                        pp[2] = max(pp[2], self.box.table_z + 0.008)
                    pts = np.array([p_clear, p_probe, p_probe], dtype=float)
                    pts = self._guard_chunk_ik(o, pts)
                    return {"name": "channel_insert_inhole_clear", "points": pts, "grippers": [-1.0] * len(pts)}
                w_min = min(self.hole_fit["w_lat"], self.hole_fit["w_z"]) if self.hole_fit is not None else 0.025
                if w_min < 0.0218:
                    sched = TIGHT_SEARCH_SCHEDULE
                elif w_min < 0.0265:
                    sched = MED_SEARCH_SCHEDULE
                else:
                    sched = WIDE_SEARCH_SCHEDULE
                yaw_rad, sp_pts = sched[self.spiral_pass % len(sched)]
                if self.spiral_idx >= len(sp_pts):
                    self.spiral_idx = 0
                    self.spiral_pass = (self.spiral_pass + 1) % len(sched)
                    yaw_rad, sp_pts = sched[self.spiral_pass]
                y_des = float(np.clip(self.base_yaw_off + yaw_rad, -np.deg2rad(5.0), np.deg2rad(5.0)))
                if abs(self.cur_yaw_off - y_des) > 1e-4:
                    self.cur_yaw_off = y_des
                    self._set_stage_orientation(o, force_replan=True)
                    d_hop = min(d_rel - 0.0035, -0.0030)
                    p_hold = self._tip_world_to_tcp(self._hole_point(d_hop, 0.0, 0.0)) + self.pd_trim
                    p_hold[2] = max(p_hold[2], self.box.table_z + 0.008)
                    pts = np.tile(p_hold, (3, 1))
                    pts = self._guard_chunk_ik(o, pts)
                    return {"name": "channel_insert_yaw_settle", "points": pts, "grippers": [-1.0] * len(pts)}
                if w_min < 0.0218:
                    # Ultra-tight hole (+-0.2mm): EVERY point is a friction-free hop-and-tap [hop, probe, probe]
                    # so sideways wall friction NEVER bends the peg tip off-center!
                    dl, dz = sp_pts[self.spiral_idx]
                    self.cur_lat_off, self.cur_z_off = dl, dz
                    self.spiral_idx += 1
                    d_hop = min(d_rel - 0.0018, -0.0014)
                    p_hop = self._tip_world_to_tcp(self._hole_point(d_hop, dl, dz)) + self.pd_trim
                    p_probe = self._tip_world_to_tcp(self._hole_point(d_rel + 0.0080, dl, dz)) + self.pd_trim
                    for pp in (p_hop, p_probe):
                        pp[2] = max(pp[2], self.box.table_z + 0.008)
                    pts = np.array([p_hop, p_probe, p_probe], dtype=float)
                    pts = self._guard_chunk_ik(o, pts)
                    return {"name": "channel_insert_tight_peck", "points": pts, "grippers": [-1.0] * len(pts)}
                # Medium / Wide holes (>=21.8mm): fast feather-light continuous micro-glide (4 pts/chunk + face-clearing hop)
                pts_list = []
                if (self.spiral_idx % 8) == 0:
                    dl0, dz0 = sp_pts[self.spiral_idx]
                    d_hop = min(d_rel - 0.0035, -0.0025)
                    p_hop = self._tip_world_to_tcp(self._hole_point(d_hop, dl0, dz0)) + self.pd_trim
                    p_hop[2] = max(p_hop[2], self.box.table_z + 0.008)
                    pts_list.append(p_hop)
                    if self.spiral_idx == 0:
                        # Extra settle step on initial un-wedge after stall so deflected z/lat snaps back cleanly
                        pts_list.append(p_hop.copy())
                for _ in range(4):
                    if self.spiral_idx >= len(sp_pts):
                        break
                    dl, dz = sp_pts[self.spiral_idx]
                    self.cur_lat_off, self.cur_z_off = dl, dz
                    self.spiral_idx += 1
                    p_g = self._tip_world_to_tcp(self._hole_point(d_rel + 0.0048, dl, dz)) + self.pd_trim
                    p_g[2] = max(p_g[2], self.box.table_z + 0.008)
                    pts_list.append(p_g)
                pts = np.array(pts_list, dtype=float)
                pts = self._guard_chunk_ik(o, pts)
                return {"name": "channel_insert_spiral_glide", "points": pts, "grippers": [-1.0] * len(pts)}
            pts, _ = correction_path(st, o.p, 4, max_step=0.0024, budget=0.012)
            pts = self._guard_chunk_ik(o, pts)
            return {"name": "channel_insert_push", "points": pts, "grippers": [-1.0] * len(pts)}

        return None

    def update(self, o) -> list:
        events = []
        self.monitor.update(o, o.step)
        name = self.STAGES[self.k]
        cur_yaw = yaw_from_quat(self.ep.kin.fk_pose(o.q)[1])
        age = o.step - self.stage_enter_step

        # Recheck box pose once on live step 1 (catches any box shift/rotation occurring right after reset!)
        if o.step == 1 and not self.box_rechecked:
            self.box_rechecked = True
            _, live_box, _ = parse_table_scene(o.rgb, o.depth, o.extrinsic, q=o.q, eef=np.concatenate([o.p, o.rpy]), finger=o.finger)
            if live_box is not None:
                b_dxy = float(np.linalg.norm(live_box.center - self.box.center))
                c_ang = float(np.clip(abs(live_box.axis @ self.box.axis), -1.0, 1.0))
                b_ang = float(np.arccos(c_ang))
                if b_dxy > 0.012 or b_ang > np.deg2rad(5.0):
                    ax_old = self.box.axis if (self.box.axis @ self.ins_dir) >= 0 else -self.box.axis
                    ax_new = live_box.axis if (live_box.axis @ ax_old) >= 0 else -live_box.axis
                    dyaw = wrap_angle(float(np.arctan2(ax_new[1], ax_new[0]) - np.arctan2(ax_old[1], ax_old[0])))
                    c, s = np.cos(dyaw), np.sin(dyaw)
                    self.ins_dir = np.array([c * self.ins_dir[0] - s * self.ins_dir[1],
                                             s * self.ins_dir[0] + c * self.ins_dir[1]])
                    self.ins_dir /= max(np.linalg.norm(self.ins_dir), 1e-9)
                    self.box = live_box
                    self.plan.box_moved = True
                    self._build_stages()
                    events.append(f"live_box_update(dxy={b_dxy*1000:.1f}mm,dyaw={np.degrees(dyaw):+.1f}deg)")

        if name == "approach_grasp":
            dist = float(np.linalg.norm(o.p - self.stage().goal))
            yerr = abs(wrap_angle(cur_yaw - self.grasp_yaw))
            if self.approach_sub == 0 and dist < 0.022 and yerr < np.deg2rad(5.0) and not self.peg_refined:
                refined = refine_peg_from_wrist(o, self.peg)
                d_shift = float(np.linalg.norm(refined.center - self.peg.center))
                self.peg = refined
                self.peg_refined = True
                self._build_stages()
                self._set_stage_orientation(o)
                events.append(f"wrist_refine_peg(shift={d_shift*1000:.1f}mm)")
            if self.approach_sub == 0 and ((dist < 0.016 and yerr < np.deg2rad(4.0)) or age > 150):
                self.approach_sub = 1
                self._build_stages()
                self._set_stage_orientation(o)
                self._changed = True
                events.append(f"approach_overhead_ok->descend_open")
            elif self.approach_sub == 1 and ((dist < 0.012 and yerr < np.deg2rad(3.5)) or age > 180):
                self.grasp_closed_steps = 0
                self.grasp_hover_steps = 0
                self._transition(1, o, f"dist={dist:.3f} yerr={np.degrees(yerr):.1f}deg", events)

        elif name == "grasp_peg":
            d_good = float(np.linalg.norm(o.p[:2] - self.grasp_xy))
            d_bad = float(np.linalg.norm(o.p[:2] - self.wrong_end_xy))
            if o.finger < 0.020 and o.p[2] < 0.065:
                if d_bad + 0.004 < d_good or d_good > 0.036:
                    self.wrong_end_aborts += 1
                    self.grasp_closed_steps = 0
                    self.approach_sub = 0
                    self.fc.fail("grasp", "policy", f"wrong_end_guard d_good={d_good:.3f} d_bad={d_bad:.3f}")
                    self._transition(0, o, f"abort_wrong_end(d_good={d_good:.3f})", events)
                    return events
            if 0.004 <= o.finger <= 0.018 and o.cmd_gripper < 0:
                self.grasp_closed_steps += 1
                self.grasp_hover_steps = 0
            else:
                self.grasp_closed_steps = 0
                if o.p[2] > self.peg.table_z + 0.020:
                    self.grasp_hover_steps += 1
            if o.finger < 0.0032 and o.cmd_gripper < 0 and age > 18:
                self.grasp_retry_idx += 1
                fracs = [0.58, 0.50, 0.65, 0.45]
                self.grasp_frac = fracs[self.grasp_retry_idx % len(fracs)]
                self.peg_refined = False
                self.approach_sub = 0
                self.fc.fail("grasp", "policy", "closed_empty")
                self._transition(0, o, f"empty_grasp_retry#{self.grasp_retry_idx}(frac={self.grasp_frac:.2f})", events)
                return events
            if self.grasp_closed_steps >= 4:
                # Reject rolled/corner-grasped pegs (e.g. 45-deg roll -> finger=0.0141 vs flat ~0.0090) before lifting!
                f_flat_max = max(0.0115, float(self.plan.finger_vid) + 0.0022)
                if o.finger > f_flat_max and self.grasp_retry_idx < 3:
                    self.grasp_retry_idx += 1
                    self.grasp_closed_steps = 0
                    self.approach_sub = 0
                    self.peg_refined = False
                    self.fc.fail("grasp", "policy", f"rolled_grasp(finger={o.finger:.4f}>{f_flat_max:.4f})")
                    self._transition(0, o, f"rolled_grasp_retry#{self.grasp_retry_idx}(finger={o.finger:.4f})", events)
                    return events
                # Update geometric in-hand prior from wrist-refined peg & exact grasp closure TCP pose
                # (essential when tcp_sign=-1 skips wrist-cam in-hand calib; refined by wrist calib when tcp_sign=+1)
                other_end = "B" if self.grasp_end == "A" else "A"
                tip_w = self.peg.tip_xy(other_end)
                self.peg_calib["x_tip"] = float(np.clip((tip_w - o.p[:2]) @ self.peg.insert_dir(self.grasp_end), 0.052, 0.115))
                self.peg_calib["z_ctr_loc"] = float(np.clip(o.p[2] - (self.peg.table_z + 0.5 * self.peg.top), -0.006, 0.010))
                self.hold_prem.active = True
                self.hold_prem.bad_streak = 0
                self.inhand_samples.clear()
                self._transition(2, o, f"grasped finger={o.finger:.4f} d_good={d_good:.3f}", events)

        elif name == "lift_calibrate":
            if o.finger < 0.0032 and age > 6:
                self.hold_prem.active = False
                self.approach_sub = 0
                self.fc.fail("lift", "grasp", "dropped_during_lift")
                self._transition(0, o, "dropped_peg_retry", events)
                return events
            if o.p[2] >= 0.175 and self.tcp_sign > 0:
                cal = calibrate_inhand_peg(o, table_z=self.box.table_z)
                if cal is not None:
                    self.inhand_samples.append(cal)
            if (o.p[2] >= 0.210 and (len(self.inhand_samples) >= 3 or self.tcp_sign < 0)) or age > 40:
                if self.inhand_samples:
                    self.peg_calib = {
                        "x_tip": float(np.median([c["x_tip"] for c in self.inhand_samples])),
                        "y_tip": float(np.median([c["y_tip"] for c in self.inhand_samples])),
                        "z_ctr_loc": float(np.median([c["z_ctr_loc"] for c in self.inhand_samples])),
                        "slope": float(np.median([c["slope"] for c in self.inhand_samples])),
                        "yaw_err_rad": float(np.median([c["yaw_err_rad"] for c in self.inhand_samples])),
                        "peg_w": float(np.median([c["peg_w"] for c in self.inhand_samples])),
                        "calibrated": True,
                    }
                    events.append(
                        f"inhand_calib(x_tip={self.peg_calib['x_tip']:.4f},y_tip={self.peg_calib['y_tip']:+.4f},"
                        f"z_loc={self.peg_calib['z_ctr_loc']:+.4f},yaw_err={np.degrees(self.peg_calib['yaw_err_rad']):+.2f}deg)"
                    )
                self.peek_sub = 0
                self.transit_sub = 0
                self.hole_scans.clear()
                self._transition(3, o, f"lifted z={o.p[2]:.3f}", events)

        elif name == "transit_to_peek":
            dist = float(np.linalg.norm(o.p - self.stage().goal))
            yerr = abs(wrap_angle(cur_yaw - self.insert_yaw))
            if self.transit_sub == 0 and ((dist < 0.018 and yerr < np.deg2rad(4.0)) or age > 130):
                self.transit_sub = 1
                self._build_stages()
                self._set_stage_orientation(o)
                self._changed = True
                events.append("transit_high_ok->descend_peek")
            elif self.transit_sub == 1 and ((dist < 0.015 and yerr < np.deg2rad(3.5)) or age > 170):
                self._transition(4, o, f"at_peek0 dist={dist:.3f} yerr={np.degrees(yerr):.1f}deg", events)

        elif name == "scan_hole":
            dist = float(np.linalg.norm(o.p - self.stage().goal))
            yerr = abs(wrap_angle(cur_yaw - self.insert_yaw))
            if dist < 0.016 and yerr < np.deg2rad(4.0):
                sc = extract_box_face_scan(o, self.box, self.ins_dir, self.peg_calib, tcp_sign=self.tcp_sign)
                if sc is not None:
                    self.hole_scans.append(sc)
            if self.peek_sub == 0 and (len(self.hole_scans) >= 2 or age > 15):
                self.peek_sub = 1
                self._build_stages()
                self._set_stage_orientation(o)
                self._changed = True
                events.append(f"scan_peek0_done(scans={len(self.hole_scans)})->peek1")
            elif self.peek_sub == 1 and (len(self.hole_scans) >= 4 or age > 35):
                fit = fuse_hole_scans(self.hole_scans, self.box)
                if fit is None:
                    # Try one extra centered slightly-farther scan before giving up on geometry!
                    self.peek_sub = 2
                    self._build_stages()
                    self._set_stage_orientation(o)
                    self._changed = True
                    events.append(f"scan_peek1_miss(scans={len(self.hole_scans)})->peek2_center")
                else:
                    self._apply_hole_fit(fit, o, events)
            elif self.peek_sub == 2 and (len(self.hole_scans) >= 6 or age > 55):
                fit = fuse_hole_scans(self.hole_scans, self.box)
                if fit is not None:
                    self._apply_hole_fit(fit, o, events)
                else:
                    ok_vlm = self._run_hole_vlm_fallback(o)
                    events.append(f"hole_scan_uncertain(vlm_ok={ok_vlm},fallback_z={self.hole_z:.4f})")
                    self.align_sub = 0
                    self.pd_trim = np.zeros(3, dtype=float)
                    self._transition(5, o, "scan_complete", events)

        elif name == "align_pre_insert":
            dist = float(np.linalg.norm(o.p - self.stage().goal))
            yerr = abs(wrap_angle(cur_yaw - self.insert_yaw))
            if self.align_sub == 0 and ((dist < 0.008 and yerr < np.deg2rad(2.5)) or age > 40):
                self.align_sub = 1
                self.pd_trim = np.zeros(3, dtype=float)
                self._build_stages()
                self._set_stage_orientation(o)
                self._changed = True
                events.append("align_outer_ok->close_mouth")
            elif self.align_sub == 1 and ((dist < 0.0035 and yerr < np.deg2rad(1.2)) or age > 70):
                # Do NOT bake transient align_sub 0->1 motion lag into pd_trim (zero steady-state trim keeps mouth exact!)
                self.pd_trim = np.zeros(3, dtype=float)
                tip = self._tcp_to_tip_world(o)
                along_tip = float((tip[:2] - self.box.center) @ self.ins_dir)
                self.insert_sub = "push"
                self.a_contact = None
                self.spiral_pass = 0
                self.spiral_idx = 0
                self.cur_lat_off = 0.0
                self.cur_z_off = 0.0
                self.cur_yaw_off = 0.0
                self.base_yaw_off = 0.0
                self.stall_ref_step = o.step
                self.stall_ref_along = along_tip
                self._transition(
                    6, o,
                    f"aligned_at_mouth(tip_past={(along_tip - self.a_face)*1000:+.1f}mm)",
                    events,
                )

        elif name == "insert_search":
            tip = self._tcp_to_tip_world(o)
            along_tip = float((tip[:2] - self.box.center) @ self.ins_dir)
            d_past = along_tip - self.a_face

            if self.insert_sub == "spiral_glide":
                # Check if peg popped INTO the hole (> 2.2mm past contact plane)!
                if self.a_contact is not None and along_tip > self.a_contact + 0.0022:
                    # Lock current lateral, z, and yaw offset and push straight through!
                    rel_tip = tip[:2] - self.box.center
                    self.hole_lat = float(rel_tip @ self.lat_dir)
                    self.hole_z = float(np.clip(tip[2], self.box.table_z + 0.012, self.box.table_z + self.box.top - 0.010))
                    self.base_yaw_off = self.cur_yaw_off
                    self.cur_lat_off = 0.0
                    self.cur_z_off = 0.0
                    self.insert_sub = "push"
                    self.stall_ref_step = o.step
                    self.stall_ref_along = along_tip
                    self._build_stages()
                    self._set_stage_orientation(o)
                    self._changed = True
                    events.append(
                        f"spiral_engaged(pass={self.spiral_pass},idx={self.spiral_idx},"
                        f"yaw={np.degrees(self.cur_yaw_off):+.2f}deg,d_past={d_past*1000:+.1f}mm,"
                        f"lat={self.hole_lat:+.4f},z={self.hole_z:.4f})->push"
                    )
            else:
                if o.step - self.stall_ref_step >= 4:
                    prog = along_tip - self.stall_ref_along
                    if prog < 0.0018 and -0.018 <= d_past <= 0.045:
                        rem = (self.ctx.step_limit - o.step) if self.ctx.step_limit else 200
                        if rem > 20:
                            self.insert_retries += 1
                            self.a_contact = along_tip
                            if d_past > 0.004:
                                # Fresh in-hole micro-dither + yaw relaxation from index 0
                                self.spiral_idx = 0
                                self.spiral_pass = 0
                            self.insert_sub = "spiral_glide"
                            self._changed = True
                            events.append(f"insert_stall(d_past={d_past*1000:+.1f}mm,prog={prog*1000:.1f}mm)->spiral_glide")
                    else:
                        self.stall_ref_step = o.step
                        self.stall_ref_along = along_tip

        return events

    def ledger(self) -> dict:
        return {
            "stage": self.STAGES[self.k],
            "target_peg_id": self.plan.target_peg.id,
            "grasp_end": self.grasp_end,
            "ins_side": self.plan.ins_side_label,
            "insert_way": self.plan.insert_way_word,
            "vlm_called": self.plan.vlm_called,
            "vlm_agreed": self.plan.vlm_agreed,
            "hole_vlm_used": self.hole_vlm_used,
            "inhand_calibrated": bool(self.peg_calib.get("calibrated", False)),
            "hole_found": self.hole_fit is not None,
            "hole_lat": round(self.hole_lat, 4),
            "hole_z": round(self.hole_z, 4),
            "insert_retries": self.insert_retries,
            "wrong_end_aborts": self.wrong_end_aborts,
            "evidence_reasons": list(self.plan.evidence_reasons),
            "failures": self.fc.summary(),
            "premises": self.monitor.ledger(),
        }


# ---------------------------------------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------------------------------------
def build_plus(ctx):
    meta = json.loads((ctx.dump / "meta.json").read_text())
    n_vid = int(meta.get("n_video_frames", ctx.video_len))
    front_ext = np.asarray(meta.get("front_camera_extrinsic_list_last", ctx.reset["extrinsic"]), dtype=float)
    demo = dict(np.load(ctx.dump / "demo.npz"))
    if n_vid < 5:
        raise RuntimeError(f"InsertPeg conditioning video too short ({n_vid} frames)")

    plan, _diag = analyze_video_and_scene(demo, n_vid, ctx.reset, front_ext, log=ctx.log)
    plan = run_compile_vlm(ctx, plan, demo, n_vid, front_ext)
    return InsertPegField(ctx, plan)


def _make_spec():
    from tasks.registry import TaskSpec
    return TaskSpec(
        name="InsertPeg",
        build_plus="tasks.insertpeg_plus:build_plus",
        skill="insertpeg",
        injector="tools.insertpeg.inject:make",
        opts={"max_model_calls": 6, "reserve_steps": 160},
    )


SPEC = _make_spec()
