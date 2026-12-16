"""Geometry-first perception, conditioning-video event extraction, multi-solver swap tracking,
evidence checks, and High-Effort VLM verification for RoboMME-Plus VideoPlaceButton.

Zero simulator ground truth is ever read. All inputs are public RGB-D, camera calibration,
robot proprioception (joints, eef, finger width), and the language instruction.
"""
from __future__ import annotations

import colorsys
import re
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment

from tasks import plus_geo as pg
from tasks.answer_sheet import AnswerSheet

# --------------------------------------------------------------------------- instruction parsing
COLOR_WORDS = (
    "red", "crimson", "blue", "navy", "green", "lime", "yellow", "gold",
    "orange", "amber", "purple", "violet", "pink", "magenta", "cyan", "teal",
    "white", "black", "grey", "gray", "silver", "brown",
)
COLOR_ALIAS = {
    "crimson": "red", "navy": "blue", "lime": "green", "gold": "yellow",
    "amber": "orange", "silver": "grey", "gray": "grey",
}

COLOR_REF_RGB = {
    "red": np.array([0.92, 0.08, 0.08]),
    "green": np.array([0.08, 0.92, 0.08]),
    "blue": np.array([0.08, 0.08, 0.92]),
    "yellow": np.array([0.92, 0.90, 0.08]),
    "orange": np.array([0.95, 0.50, 0.08]),
    "purple": np.array([0.65, 0.15, 0.85]),
    "violet": np.array([0.60, 0.15, 0.85]),
    "pink": np.array([0.92, 0.38, 0.62]),
    "magenta": np.array([0.88, 0.15, 0.78]),
    "cyan": np.array([0.08, 0.85, 0.90]),
    "teal": np.array([0.08, 0.65, 0.65]),
    "white": np.array([0.92, 0.92, 0.92]),
    "grey": np.array([0.52, 0.52, 0.52]),
    "gray": np.array([0.52, 0.52, 0.52]),
    "black": np.array([0.08, 0.08, 0.08]),
    "brown": np.array([0.55, 0.30, 0.15]),
}

ORDINAL_WORDS = {
    "first": 0, "1st": 0,
    "second": 1, "2nd": 1,
    "third": 2, "3rd": 2,
    "fourth": 3, "4th": 3,
    "last": -1, "final": -1,
}


def parse_instruction(instruction: str) -> dict:
    """Parse VideoPlaceButton instruction into target cube color, temporal relation, ordinal, confidence."""
    s = (instruction or "").lower().strip()
    color = None
    m = re.search(r"\b(" + "|".join(COLOR_WORDS) + r")\s+(?:cube|block|object)\b", s)
    if m:
        color = m.group(1)
    else:
        for w in COLOR_WORDS:
            if re.search(rf"\b{w}\b", s):
                color = w
                break

    if color in COLOR_ALIAS:
        color = COLOR_ALIAS[color]
    has_before = bool(re.search(r"\b(before|prior\s+to|preceding)\b", s))
    has_after = bool(re.search(r"\b(after|following)\b", s))
    relation = None
    if has_before and not has_after:
        relation = "before"
    elif has_after and not has_before:
        relation = "after"
    elif has_before and has_after:
        mb = re.search(r"(before|prior\s+to|preceding|after|following)\s+(?:the\s+)?button", s)
        if mb:
            relation = "before" if mb.group(1).startswith(("before", "prior", "preced")) else "after"

    ordinal = None
    for w, idx in ORDINAL_WORDS.items():
        if re.search(rf"\b{w}\b", s):
            ordinal = idx
            break
    if ordinal is None and relation is not None:
        ordinal = -1 if relation == "before" else 0

    confident = (color is not None) and (relation in ("before", "after")) and not (has_before and has_after)
    return {
        "color": color,
        "relation": relation,
        "ordinal": ordinal,
        "confident": confident,
        "raw": instruction,
    }


# --------------------------------------------------------------------------- geometry & scene layout
def project_xy(xy, K, ext, z=0.005):
    P = np.array([float(xy[0]), float(xy[1]), float(z), 1.0])
    cam = ext @ P
    u = float(K[0, 0] * cam[0] / cam[2] + K[0, 2])
    v = float(K[1, 1] * cam[1] / cam[2] + K[1, 2])
    return u, v


def estimate_cube_yaw(depth_img, extrinsic, K, cube_xy, table_z, neighbor_xys=None) -> float:
    """Estimate flat-face grasp yaw in [-pi/2, pi/2] via top-face min-area box + neighbor jaw clearance."""
    try:
        world = pg.backproject(depth_img, extrinsic, K)
        cx, cy = float(cube_xy[0]), float(cube_xy[1])
        dx = world[..., 0] - cx
        dy = world[..., 1] - cy
        d2 = dx * dx + dy * dy
        dz = world[..., 2] - float(table_z)
        # Tight radius (0.029 m; cube half-diagonal is 0.0283 m) avoids swallowing touching neighbor cubes
        mask = np.isfinite(dz) & (dz > 0.024) & (dz < 0.062) & (d2 < 0.029 ** 2)
        if neighbor_xys:
            for nxy in neighbor_xys:
                nx, ny = float(nxy[0]), float(nxy[1])
                if (nx - cx) ** 2 + (ny - cy) ** 2 < 0.095 ** 2:
                    nd2 = (world[..., 0] - nx) ** 2 + (world[..., 1] - ny) ** 2
                    mask &= (d2 < nd2)
        pts = world[mask][:, :2]
        if len(pts) < 10:
            return 0.0
        best_th, best_area = 0.0, 9e9
        for th in np.linspace(-np.pi / 4.0, np.pi / 4.0, 91, endpoint=False):
            c, s = np.cos(th), np.sin(th)
            rx = c * pts[:, 0] + s * pts[:, 1]
            ry = -s * pts[:, 0] + c * pts[:, 1]
            w = float(np.percentile(rx, 97) - np.percentile(rx, 3))
            h = float(np.percentile(ry, 97) - np.percentile(ry, 3))
            if w * h < best_area:
                best_area, best_th = w * h, float(th)
        # If a neighbor cube/button is close (< 0.085 m), pick whichever orthogonal flat-face jaw axis
        # (best_th vs best_th +/- pi/2) opens MORE perpendicular to the neighbor to avoid finger collision.
        if neighbor_xys:
            close = [np.asarray(nxy, dtype=float) for nxy in neighbor_xys if np.linalg.norm(np.asarray(nxy) - np.array([cx, cy])) < 0.085]
            if close:
                alt_th = (best_th + np.pi / 2.0) if best_th < 0.0 else (best_th - np.pi / 2.0)
                def _align_penalty(th):
                    jaw = np.array([-np.sin(th), np.cos(th)])
                    pen = 0.0
                    for obs in close:
                        v = obs - np.array([cx, cy])
                        dist = float(np.linalg.norm(v))
                        if dist > 1e-4:
                            pen += abs(float(np.dot(jaw, v / dist))) / max(0.035, dist)
                    return pen
                if _align_penalty(alt_th) + 1e-6 < _align_penalty(best_th):
                    return float(alt_th)
        return best_th
    except Exception:
        return 0.0


def classify_scene_objects(sc: pg.Scene):
    """Geometry-first classification into targets (flat rings), cubes, buttons, and other obstacles."""
    targets, cubes, buttons, others = [], [], [], []
    for o in sc.objects:
        sat = float(o.colour.get("s", 0.0))
        is_achrom = bool(o.colour.get("achromatic", False)) or (sat < 0.28)
        if o.top < 0.018 and o.area >= 0.0020:
            targets.append(o)
        elif 0.024 <= o.top <= 0.068 and 0.0007 <= o.area <= 0.0038:
            cubes.append(o)
        elif 0.018 <= o.top <= 0.0375 and o.area > 0.0038 and is_achrom:
            buttons.append(o)
        elif 0.024 <= o.top <= 0.068 and o.area > 0.0038:
            cubes.append(o)
        else:
            others.append(o)
    targets.sort(key=lambda o: (round(o.xy[0], 2), round(o.xy[1], 2)))
    cubes.sort(key=lambda o: (round(o.xy[0], 2), round(o.xy[1], 2)))
    buttons.sort(key=lambda o: (round(o.xy[0], 2), round(o.xy[1], 2)))
    return targets, cubes, buttons, others


def _merge_clusters(points, tol=0.032):
    clusters = []
    for xy, obj in points:
        xy = np.asarray(xy, dtype=float)
        best_i, best_d = -1, tol
        for i, cl in enumerate(clusters):
            d = float(np.linalg.norm(xy - cl["mean"]))
            if d < best_d:
                best_d, best_i = d, i
        if best_i >= 0:
            cl = clusters[best_i]
            cl["pts"].append(xy)
            cl["objs"].append(obj)
            cl["mean"] = np.median(cl["pts"], axis=0)
        else:
            clusters.append({"pts": [xy], "objs": [obj], "mean": xy.copy()})
    return clusters


def detect_layout_multiframe(
    rgb_seq: np.ndarray,
    depth_seq: np.ndarray,
    joints_seq: np.ndarray,
    eef_seq: np.ndarray,
    gripper_seq: np.ndarray,
    extrinsic: np.ndarray,
    K: np.ndarray,
    wrist_frame: pg.Frame | None = None,
    white_balance: bool = False,
) -> dict:
    """Detect static target slots, cubes (at video start AND at reset), and button(s) cleanly."""
    n = len(rgb_seq)
    clean_end = [n - 1]
    if n >= 2:
        clean_end.append(n - 2)
    if n >= 6:
        for idx in (n - 3, n - 4, n - 5):
            if idx >= 0 and (np.isnan(eef_seq[idx, 2]) or eef_seq[idx, 2] > 0.18):
                clean_end.append(idx)
    clean_end = sorted(set(clean_end))

    def _detect_at(idx, h_min=0.004, wb=white_balance):
        eef_p = eef_seq[idx, :3] if np.isfinite(eef_seq[idx, :3]).all() else None
        q = joints_seq[idx] if np.isfinite(joints_seq[idx]).all() else None
        f_w = float(gripper_seq[idx, 0]) if np.isfinite(gripper_seq[idx, 0]) else 0.04
        fr = pg.Frame(
            rgb=rgb_seq[idx], depth=depth_seq[idx], extrinsic=extrinsic, K=K,
            q=q, eef=eef_p, finger=f_w, cam="front", step=idx,
        )
        return pg.detect(fr, h_min=h_min, white_balance=wb), fr

    sc_reset, _ = _detect_at(n - 1, h_min=0.004, wb=False)
    sc_reset_hi, _ = _detect_at(n - 1, h_min=0.014, wb=False)
    sc_reset_wb, _ = _detect_at(n - 1, h_min=0.014, wb=True)
    sc_start_hi, _ = _detect_at(0, h_min=0.014, wb=False)

    tgt_pts, btn_pts, end_cube_pts = [], [], []
    all_check_idx = sorted(set([0] + clean_end))
    for idx in all_check_idx:
        sc_lo, _ = _detect_at(idx, h_min=0.004, wb=False)
        t_list, _, _, _ = classify_scene_objects(sc_lo)
        for o in t_list:
            tgt_pts.append((o.xy, o))
        sc_hi, _ = _detect_at(idx, h_min=0.014, wb=False)
        _, c_list, b_list, _ = classify_scene_objects(sc_hi)
        for o in b_list:
            btn_pts.append((o.xy, o))
        if idx in clean_end:
            for o in c_list:
                end_cube_pts.append((o.xy, o))

    if wrist_frame is not None:
        try:
            sc_w_lo = pg.detect(wrist_frame, h_min=0.004, white_balance=False)
            tw, _, _, _ = classify_scene_objects(sc_w_lo)
            for o in tw:
                tgt_pts.append((o.xy, o))
            sc_w_hi = pg.detect(wrist_frame, h_min=0.014, white_balance=False)
            _, cw, bw, _ = classify_scene_objects(sc_w_hi)
            for o in bw:
                btn_pts.append((o.xy, o))
            for o in cw:
                end_cube_pts.append((o.xy, o))
        except Exception:
            pass

    min_votes = 1 if len(all_check_idx) <= 2 else 2
    tgt_clusters = [c for c in _merge_clusters(tgt_pts, tol=0.032) if len(c["pts"]) >= min_votes]
    if not tgt_clusters:
        tgt_clusters = _merge_clusters(tgt_pts, tol=0.032)
    tgt_clusters.sort(key=lambda c: (round(float(c["mean"][0]), 2), round(float(c["mean"][1]), 2)))

    slots = np.array([c["mean"] for c in tgt_clusters], dtype=float) if tgt_clusters else np.zeros((0, 2))
    slot_objs = [c["objs"][-1] for c in tgt_clusters]

    btn_clusters = [c for c in _merge_clusters(btn_pts, tol=0.04) if len(c["pts"]) >= 1]
    btn_clusters.sort(key=lambda c: -len(c["pts"]))
    buttons = [c["mean"] for c in btn_clusters]
    button_objs = [c["objs"][-1] for c in btn_clusters]

    def _filter_non_button_cubes(cand_list):
        if not buttons:
            return cand_list
        return [o for o in cand_list if all(float(np.linalg.norm(o.xy - b)) >= 0.055 for b in buttons)]

    _, cubes_reset_raw, _, others_reset = classify_scene_objects(sc_reset_hi)
    cubes_reset_raw = _filter_non_button_cubes(cubes_reset_raw)
    if any(o.area > 0.0032 for o in cubes_reset_raw):
        fr_r = pg.Frame(rgb=rgb_seq[n - 1], depth=depth_seq[n - 1], extrinsic=extrinsic, K=K,
                        q=joints_seq[n - 1] if np.isfinite(joints_seq[n - 1]).all() else None,
                        eef=eef_seq[n - 1, :3] if np.isfinite(eef_seq[n - 1, :3]).all() else None, cam="front")
        sc_sp = pg.detect(fr_r, h_min=0.014, expected_area=0.0019, solidity=0.95)
        _, c_sp, _, _ = classify_scene_objects(sc_sp)
        c_sp = _filter_non_button_cubes(c_sp)
        if len(c_sp) > len(cubes_reset_raw):
            cubes_reset_raw = c_sp
    _, cubes_reset_wb, _, _ = classify_scene_objects(sc_reset_wb)
    cubes_reset_wb = _filter_non_button_cubes(cubes_reset_wb)
    _, cubes_start_raw, _, _ = classify_scene_objects(sc_start_hi)
    cubes_start_raw = _filter_non_button_cubes(cubes_start_raw)
    if any(o.area > 0.0032 for o in cubes_start_raw):
        fr_s = pg.Frame(rgb=rgb_seq[0], depth=depth_seq[0], extrinsic=extrinsic, K=K,
                        q=joints_seq[0] if np.isfinite(joints_seq[0]).all() else None,
                        eef=eef_seq[0, :3] if np.isfinite(eef_seq[0, :3]).all() else None, cam="front")
        sc_sp0 = pg.detect(fr_s, h_min=0.014, expected_area=0.0019, solidity=0.95)
        _, c_sp0, _, _ = classify_scene_objects(sc_sp0)
        c_sp0 = _filter_non_button_cubes(c_sp0)
        if len(c_sp0) > len(cubes_start_raw):
            cubes_start_raw = c_sp0
    # Multi-frame consensus for cubes_reset if single frame missed one under heavy depth noise
    if end_cube_pts:
        c_cl = [c for c in _merge_clusters(end_cube_pts, tol=0.032) if len(c["pts"]) >= 1]
        if len(c_cl) > len(cubes_reset_raw):
            c_cl.sort(key=lambda c: (round(float(c["mean"][0]), 2), round(float(c["mean"][1]), 2)))
            cubes_reset_raw = [c["objs"][-1] for c in c_cl]

    if len(cubes_reset_raw) == 0 and end_cube_pts:
        c_cl = _merge_clusters(end_cube_pts, tol=0.03)
        cubes_reset_raw = [c["objs"][-1] for c in c_cl]

    def _enrich_cubes(cube_list, rgb_img, depth_img, wb_list=None):
        world = pg.backproject(depth_img, extrinsic, K)
        out = []
        for idx_c, o in enumerate(cube_list):
            u, v = project_xy(o.xy, K, extrinsic, z=o.top * 0.75)
            ui, vi = int(round(u)), int(round(v))
            H, W = rgb_img.shape[:2]
            patch = rgb_img[max(0, vi - 4):min(H, vi + 5), max(0, ui - 4):min(W, ui + 5)]
            pz = world[max(0, vi - 4):min(H, vi + 5), max(0, ui - 4):min(W, ui + 5), 2]
            mask = np.isfinite(pz) & (pz >= max(0.015, o.top - 0.025))
            if mask.sum() >= 3:
                top_rgb = np.median(patch[mask], axis=0)
            else:
                top_rgb = np.asarray(o.colour["rgb"], dtype=float)
            wb_rgb = top_rgb.copy()
            if wb_list:
                dists = [float(np.linalg.norm(np.asarray(o.xy) - np.asarray(w.xy))) for w in wb_list]
                if dists and min(dists) < 0.03:
                    wb_rgb = np.asarray(wb_list[int(np.argmin(dists))].colour["rgb"], dtype=float)
            out.append({
                "idx": idx_c,
                "id": o.id,
                "xy": np.asarray(o.xy, dtype=float),
                "top": float(o.top),
                "area": float(o.area),
                "length": float(o.length),
                "width": float(o.width),
                "bbox": list(o.bbox),
                "pixel": list(o.pixel),
                "colour_name": str(o.colour.get("name", "unknown")),
                "rgb": np.asarray(o.colour["rgb"], dtype=float),
                "top_rgb": top_rgb,
                "wb_rgb": wb_rgb,
                "obj": o,
            })
        return out

    cubes_reset = _enrich_cubes(cubes_reset_raw, rgb_seq[n - 1], depth_seq[n - 1], cubes_reset_wb)
    cubes_start = _enrich_cubes(cubes_start_raw, rgb_seq[0], depth_seq[0])

    ring_rgb = np.median([o.colour["rgb"] for o in slot_objs], axis=0) if slot_objs else np.array([187.0, 90.0, 224.0])
    world_r = pg.backproject(depth_seq[n - 1], extrinsic, K)
    t_mask = np.isfinite(world_r[..., 2]) & (np.abs(world_r[..., 2] - sc_reset.plane[2]) < 0.003) & (~sc_reset.robot)
    if t_mask.sum() > 100:
        table_rgb = np.median(rgb_seq[n - 1][t_mask], axis=0)
    else:
        table_rgb = np.array([150.0, 100.0, 65.0])

    table_lum = float(np.mean(table_rgb))
    lighting_anomalous = (table_lum < 65.0) or (table_lum > 185.0)
    if cubes_reset:
        wb_shifts = [float(np.linalg.norm(c["wb_rgb"] - c["rgb"])) for c in cubes_reset]
        if max(wb_shifts) > 55.0:
            lighting_anomalous = True

    return {
        "slots": slots,
        "slot_objs": slot_objs,
        "buttons": buttons,
        "button_objs": button_objs,
        "cubes_reset": cubes_reset,
        "cubes_start": cubes_start,
        "others_reset": others_reset,
        "sc_reset": sc_reset,
        "ring_rgb": ring_rgb,
        "table_rgb": table_rgb,
        "table_z": float(sc_reset.plane[2]),
        "lighting_anomalous": lighting_anomalous,
        "extrinsic": extrinsic,
        "K": K,
    }


# --------------------------------------------------------------------------- cube color matching
def _color_distance(rgb_255: np.ndarray, target_color: str) -> float:
    ref = COLOR_REF_RGB.get(target_color)
    if ref is None:
        return 1.0
    rgb = np.clip(np.asarray(rgb_255, dtype=float) / 255.0, 0.0, 1.0)
    r_s = float(np.sum(rgb))
    t_s = float(np.sum(ref))
    h_o, s_o, v_o = colorsys.rgb_to_hsv(float(rgb[0]), float(rgb[1]), float(rgb[2]))
    h_t, s_t, v_t = colorsys.rgb_to_hsv(float(ref[0]), float(ref[1]), float(ref[2]))
    if s_t < 0.15:
        return 0.6 * s_o + 0.8 * abs(v_o - v_t)
    c_o = rgb / max(r_s, 1e-4)
    c_t = ref / max(t_s, 1e-4)
    d_chrom = float(np.linalg.norm(c_o - c_t))
    dh = abs(h_o - h_t)
    dh = min(dh, 1.0 - dh) * 2.0
    sat_pen = max(0.0, 0.25 - s_o) * 1.5
    return 0.6 * d_chrom + 0.6 * dh + sat_pen


def match_cube_color(cubes: list[dict], target_color: str | None, lighting_anomalous: bool = False) -> dict:
    if not cubes or not target_color:
        return {"idx": None, "margin": 0.0, "confident": False, "scores": [], "reason": "no cubes or color"}
    scores = []
    for c in cubes:
        d_raw = _color_distance(c["top_rgb"], target_color)
        d_wb = _color_distance(c["wb_rgb"], target_color)
        d = min(d_raw, d_wb) if lighting_anomalous else (0.7 * d_raw + 0.3 * d_wb)
        scores.append(float(d))
    order = np.argsort(scores)
    best = int(order[0])
    s0 = scores[best]
    s1 = scores[int(order[1])] if len(order) > 1 else 1.0
    margin = float(s1 - s0)
    confident = (s0 < 0.32) and (margin >= 0.18) and (not lighting_anomalous or (s0 < 0.22 and margin >= 0.25))
    return {
        "idx": best,
        "score": s0,
        "second_score": s1,
        "margin": margin,
        "confident": confident,
        "scores": [round(x, 3) for x in scores],
        "reason": f"best=C{best}(d={s0:.3f}, margin={margin:.3f}, col={cubes[best]['colour_name']})",
    }


# --------------------------------------------------------------------------- conditioning video event extraction
def _eef_xy_z(eef_seq, joints_seq, kin=None):
    p = np.asarray(eef_seq[:, :3], dtype=float).copy()
    if kin is not None and not np.isfinite(p).all():
        for i in range(len(p)):
            if not np.isfinite(p[i]).all() and np.isfinite(joints_seq[i]).all():
                p[i] = kin.fk(joints_seq[i])
    return p


def extract_video_events(
    rgb_seq: np.ndarray,
    depth_seq: np.ndarray,
    eef_seq: np.ndarray,
    gripper_seq: np.ndarray,
    joints_seq: np.ndarray,
    src_index: np.ndarray,
    layout: dict,
    parsed_instr: dict,
    kin=None,
) -> dict:
    """Extract button press(es) and all cube pick-and-place events from the conditioning video."""
    n_all = len(rgb_seq)
    n_vid = max(1, n_all - 1)
    p_all = _eef_xy_z(eef_seq[:n_vid], joints_seq[:n_vid], kin=kin)
    w = np.asarray(gripper_seq[:n_vid, 0], dtype=float)
    z = p_all[:, 2]
    xy = p_all[:, :2]
    slots = layout["slots"]
    buttons = layout["buttons"]
    extrinsic = layout["extrinsic"]
    K = layout["K"]

    if len(src_index) >= 3:
        diffs = np.diff(src_index[:n_vid])
        diffs = diffs[diffs > 0]
        stride = float(np.median(diffs)) if len(diffs) else 1.0
    else:
        stride = 1.0

    # --- 1. Button press detection ---
    # Primary: closed-fist dip (finger < 0.010 & z < 0.085) — 100% distinct from cube grasp/drop (finger >= 0.015)!
    def _scan_press(use_closed_fist_only: bool):
        out = []
        in_d, d0_ = False, 0
        primary_btns = buttons[:1] if buttons else []
        for t in range(n_vid):
            closed_fist = np.isfinite(w[t]) and (w[t] < 0.010)
            near_btn = bool(primary_btns) and float(np.linalg.norm(xy[t] - primary_btns[0])) < 0.068
            is_pf = (z[t] < 0.085) and (closed_fist if use_closed_fist_only else near_btn)
            if is_pf and not in_d:
                in_d, d0_ = True, t
            elif (not is_pf or t == n_vid - 1) and in_d:
                d1_ = t if is_pf else t - 1
                in_d = False
                tmin = d0_ + int(np.argmin(z[d0_:d1_ + 1]))
                btn_dist = min(float(np.linalg.norm(xy[tmin] - b)) for b in buttons) if buttons else 9.9
                min_w = float(np.nanmin(w[max(0, d0_ - 2):min(n_vid, d1_ + 3)]))
                out.append({
                    "t0": d0_, "t1": d1_, "t_min": tmin,
                    "src_t": int(src_index[tmin]),
                    "xy": xy[tmin].round(4).tolist(),
                    "z_min": round(float(z[tmin]), 4),
                    "min_finger": round(min_w, 4),
                    "btn_dist": round(btn_dist, 4),
                })
        return out

    press_events = _scan_press(use_closed_fist_only=True)
    if not press_events:
        press_events = _scan_press(use_closed_fist_only=False)

    merged_press = []
    for ev in press_events:
        if merged_press and (ev["src_t"] - merged_press[-1]["src_t"]) < 25:
            if ev["z_min"] < merged_press[-1]["z_min"]:
                merged_press[-1] = ev
        else:
            merged_press.append(ev)
    press_events = merged_press

    # --- 2. Cube grasp & release detection ---
    btn_mask = np.zeros(n_vid, dtype=bool)
    for ev in press_events:
        a = ev["t0"]
        while a > 0 and w[a - 1] < 0.032:
            a -= 1
        b = ev["t1"]
        while b + 1 < n_vid and w[b + 1] < 0.032:
            b += 1
        btn_mask[max(0, a - 1):min(n_vid, b + 2)] = True

    holding = np.zeros(n_vid, dtype=bool)
    state = False
    for t in range(n_vid):
        if btn_mask[t]:
            state = False
            holding[t] = False
            continue
        if not state:
            if 0.008 <= w[t] <= 0.031 and z[t] < 0.11:
                state = True
        else:
            if w[t] > 0.033 or w[t] < 0.006:
                state = False
        holding[t] = state

    transports = []
    in_h, h0 = False, 0
    for t in range(n_vid):
        if holding[t] and not in_h:
            in_h, h0 = True, t
        elif (not holding[t] or t == n_vid - 1) and in_h:
            h1 = t if holding[t] else t - 1
            in_h = False
            if (h1 - h0 + 1) >= 2:
                g_win = slice(max(0, h0 - 3), min(n_vid, h0 + 3))
                r_win = slice(max(0, h1 - 2), min(n_vid, h1 + 4))
                tg = g_win.start + int(np.argmin(z[g_win]))
                tr = r_win.start + int(np.argmin(z[r_win]))
                t_open = min(n_vid - 1, h1 + 1)
                transports.append({
                    "t_grasp": h0,
                    "t_grasp_low": tg,
                    "t_release": t_open,
                    "t_release_low": tr,
                    "src_grasp": int(src_index[h0]),
                    "src_release": int(src_index[t_open]),
                    "grasp_xy": xy[tg].copy(),
                    "release_xy": xy[tr].copy(),
                    "mid_t": (h0 + h1) // 2,
                    "finger_med": float(np.median(w[h0:h1 + 1])),
                })

    # --- 3. Identify WHICH cube was moved in each transport ---
    cubes_start = layout["cubes_start"]
    cubes_reset = layout["cubes_reset"]
    tracked_cubes = []
    if len(cubes_start) == len(cubes_reset) and len(cubes_reset) > 0:
        D = np.zeros((len(cubes_reset), len(cubes_start)))
        for i, cr in enumerate(cubes_reset):
            for j, cs in enumerate(cubes_start):
                c_r = cr["top_rgb"] / max(1.0, cr["top_rgb"].sum())
                c_s = cs["top_rgb"] / max(1.0, cs["top_rgb"].sum())
                D[i, j] = float(np.linalg.norm(c_r - c_s))
        ri, ci = linear_sum_assignment(D)
        for r, c in zip(ri, ci):
            tracked_cubes.append({
                "reset_idx": int(r),
                "xy": cubes_start[c]["xy"].copy(),
                "top_rgb": cubes_reset[r]["top_rgb"].copy(),
                "colour_name": cubes_reset[r]["colour_name"],
            })
        tracked_cubes.sort(key=lambda x: x["reset_idx"])
    else:
        for i, cr in enumerate(cubes_reset):
            tracked_cubes.append({
                "reset_idx": i,
                "xy": cr["xy"].copy(),
                "top_rgb": cr["top_rgb"].copy(),
                "colour_name": cr["colour_name"],
            })

    def _sample_cube_rgb_near(frame_idx, pt_xy):
        if frame_idx < 0 or frame_idx >= n_vid:
            return None
        world = pg.backproject(depth_seq[frame_idx], extrinsic, K)
        u, v = project_xy(pt_xy, K, extrinsic, z=0.030)
        ui, vi = int(round(u)), int(round(v))
        H, W = rgb_seq.shape[1:3]
        p_rgb = rgb_seq[frame_idx, max(0, vi - 6):min(H, vi + 7), max(0, ui - 6):min(W, ui + 7)]
        p_z = world[max(0, vi - 6):min(H, vi + 7), max(0, ui - 6):min(W, ui + 7), 2]
        q = joints_seq[frame_idx] if np.isfinite(joints_seq[frame_idx]).all() else None
        eef_p = p_all[frame_idx] if np.isfinite(p_all[frame_idx]).all() else None
        rm = pg.robot_mask(world, q, eef=eef_p, margin=0.015)[max(0, vi - 6):min(H, vi + 7), max(0, ui - 6):min(W, ui + 7)]
        mask = np.isfinite(p_z) & (p_z > 0.022) & (p_z < 0.065) & (~rm)
        if mask.sum() >= 4:
            return np.median(p_rgb[mask], axis=0)
        return None

    def _is_cube_absent_at(frame_idx, pt_xy):
        if frame_idx < 0 or frame_idx >= n_vid:
            return None
        world = pg.backproject(depth_seq[frame_idx], extrinsic, K)
        u, v = project_xy(pt_xy, K, extrinsic, z=0.020)
        ui, vi = int(round(u)), int(round(v))
        H, W = rgb_seq.shape[1:3]
        p_z = world[max(0, vi - 5):min(H, vi + 6), max(0, ui - 5):min(W, ui + 6), 2]
        q = joints_seq[frame_idx] if np.isfinite(joints_seq[frame_idx]).all() else None
        eef_p = p_all[frame_idx] if np.isfinite(p_all[frame_idx]).all() else None
        rm = pg.robot_mask(world, q, eef=eef_p, margin=0.02)[max(0, vi - 5):min(H, vi + 6), max(0, ui - 5):min(W, ui + 6)]
        if rm.mean() > 0.45:
            return None
        vis = np.isfinite(p_z) & (~rm)
        if vis.sum() < 4:
            return None
        return float(np.percentile(p_z[vis], 90)) < 0.020

    placements = []
    cubes_moved = set()
    for idx_tr, tr in enumerate(transports):
        dists = [float(np.linalg.norm(tr["grasp_xy"] - tc["xy"])) for tc in tracked_cubes]
        prox_idx = int(np.argmin(dists)) if dists else None
        prox_dist = dists[prox_idx] if prox_idx is not None else 9.9

        absent_votes = []
        for k_chk in (tr["mid_t"], min(n_vid - 1, tr["t_grasp"] + max(2, int(12 / stride)))):
            for tc in tracked_cubes:
                ab = _is_cube_absent_at(k_chk, tc["xy"])
                if ab is True:
                    absent_votes.append(tc["reset_idx"])

        rgb_before = _sample_cube_rgb_near(max(0, tr["t_grasp"] - max(2, int(25 / stride))), tr["grasp_xy"])
        rgb_after = _sample_cube_rgb_near(min(n_vid - 1, tr["t_release"] + max(2, int(25 / stride))), tr["release_xy"])
        color_votes = []
        for sample in (rgb_before, rgb_after):
            if sample is not None and tracked_cubes:
                cs = sample / max(1.0, sample.sum())
                cd = [float(np.linalg.norm(cs - tc["top_rgb"] / max(1.0, tc["top_rgb"].sum()))) for tc in tracked_cubes]
                if min(cd) < 0.25:
                    color_votes.append(int(np.argmin(cd)))

        chosen = prox_idx if prox_dist < 0.065 else None
        agree = True
        if chosen is None and color_votes:
            chosen = max(set(color_votes), key=color_votes.count)
            agree = False
        elif chosen is not None:
            if color_votes and chosen not in color_votes:
                agree = False
            if absent_votes and chosen not in absent_votes and len(set(absent_votes)) == 1:
                agree = False

        if chosen is not None:
            tracked_cubes[chosen]["xy"] = tr["release_xy"].copy()
            cubes_moved.add(chosen)

        if len(slots) > 0:
            sdists = np.linalg.norm(slots - tr["release_xy"], axis=1)
            slot_idx = int(np.argmin(sdists))
            slot_dist = float(sdists[slot_idx])
            gdists = np.linalg.norm(slots - tr["grasp_xy"], axis=1)
            g_slot = int(np.argmin(gdists)) if float(np.min(gdists)) < 0.052 else None
        else:
            slot_idx, slot_dist, g_slot = None, 9.9, None
        is_target_place = (slot_idx is not None) and (slot_dist < 0.052)

        placements.append({
            "idx": idx_tr,
            "t_grasp": tr["t_grasp"],
            "t_release": tr["t_release"],
            "src_grasp": tr["src_grasp"],
            "src_release": tr["src_release"],
            "grasp_xy": tr["grasp_xy"].round(4).tolist(),
            "release_xy": tr["release_xy"].round(4).tolist(),
            "cube_idx": chosen,
            "cube_color": tracked_cubes[chosen]["colour_name"] if chosen is not None else "unknown",
            "cube_prox_dist": round(prox_dist, 4),
            "cube_agree": agree,
            "from_slot": g_slot,
            "slot_idx": slot_idx if is_target_place else None,
            "slot_dist": round(slot_dist, 4),
            "is_target_placement": is_target_place,
        })

    # --- 4. Select target cube & target placement matching instruction ---
    cube_match = match_cube_color(layout["cubes_reset"], parsed_instr["color"], layout["lighting_anomalous"])
    target_cube_idx = cube_match["idx"]

    t_btn = press_events[0]["t_min"] if len(press_events) == 1 else (press_events[-1]["t_min"] if press_events else None)
    rel = parsed_instr["relation"]
    ordinal = parsed_instr["ordinal"]

    target_placements = [p for p in placements if p["is_target_placement"] and p["cube_idx"] == target_cube_idx]

    selected = None
    side_candidates = []
    if t_btn is not None and rel in ("before", "after"):
        if rel == "before":
            side_candidates = [p for p in target_placements if p["t_release"] < t_btn]
        else:
            side_candidates = [p for p in target_placements if p["t_release"] > t_btn]
        if side_candidates:
            try:
                selected = side_candidates[ordinal]
            except IndexError:
                selected = side_candidates[-1] if ordinal < 0 else side_candidates[0]

    uncertain_reasons = []
    if not parsed_instr["confident"]:
        uncertain_reasons.append("instruction_phrasing")
    if not cube_match["confident"]:
        uncertain_reasons.append(f"cube_color({cube_match['reason']})")
    if len(press_events) != 1:
        uncertain_reasons.append(f"button_press_count={len(press_events)}")
    if selected is None:
        uncertain_reasons.append("no_matching_placement")
    elif not selected["cube_agree"]:
        uncertain_reasons.append("cube_id_disagreement")
    if len(cubes_moved) > 1:
        uncertain_reasons.append(f"multi_cube_video({len(cubes_moved)})")
    if len(side_candidates) > 1:
        uncertain_reasons.append(f"multi_placement_on_side({len(side_candidates)})")
    # COMPASS2-High proactive event verification on complex Plus scenes (>=5 target rings or >=4x subsampling)
    if len(slots) >= 5 or stride >= 2.5:
        uncertain_reasons.append(f"proactive_complex_scene(slots={len(slots)},stride={stride:.1f})")

    return {
        "stride": round(stride, 2),
        "n_vid": n_vid,
        "press_events": press_events,
        "placements": placements,
        "target_cube_match": cube_match,
        "target_cube_idx": target_cube_idx,
        "cubes_moved": sorted(cubes_moved),
        "side_candidates": side_candidates,
        "selected_placement": selected,
        "uncertain_reasons": uncertain_reasons,
        "needs_vlm_event_check": bool(uncertain_reasons),
    }


# --------------------------------------------------------------------------- swap tracking (2-solver + vacancy)
def _patch_world_and_rmask(depth_img, extrinsic, K, u0, u1, v0, v1, q, eef_p, margin=0.018):
    """Fast backprojection + robot capsule mask strictly on a small (v0:v1, u0:u1) patch."""
    d = np.asarray(depth_img[v0:v1, u0:u1], dtype=np.float64) / 1000.0
    uu, vv = np.meshgrid(np.arange(u0, u1, dtype=np.float64), np.arange(v0, v1, dtype=np.float64))
    valid = (d > 0.05) & (d < 4.0)
    xc = (uu - K[0, 2]) * d / K[0, 0]
    yc = (vv - K[1, 2]) * d / K[1, 1]
    zc = d
    R = extrinsic[:3, :3]
    t = extrinsic[:3, 3]
    # world = R^T (cam - t)
    cam = np.stack([xc - t[0], yc - t[1], zc - t[2]], axis=-1)
    world = np.einsum("ij,...j->...i", R.T, cam)
    world[~valid] = np.nan
    rm = pg.robot_mask(world, q, eef=eef_p, margin=margin) if (q is not None or eef_p is not None) else np.zeros(d.shape, dtype=bool)
    return world, rm


def _slot_presence_series(rgb_seq, depth_seq, joints_seq, eef_seq, layout, start_idx, end_idx):
    """For each frame t in [start_idx, end_idx] and each slot s:
    0 = PRESENT, 1 = VACANT, 2 = OCCLUDED (robot), 3 = OCCUPIED_BY_CUBE.
    """
    slots = layout["slots"]
    extrinsic = layout["extrinsic"]
    K = layout["K"]
    ring_rgb = layout["ring_rgb"]
    table_rgb = layout["table_rgb"]
    table_z = layout["table_z"]
    n_slots = len(slots)
    T = end_idx - start_idx + 1
    states = np.zeros((T, n_slots), dtype=np.int8)
    scores = np.zeros((T, n_slots), dtype=float)
    slot_uv = [project_xy(s, K, extrinsic, z=0.004) for s in slots]

    H, W = rgb_seq.shape[1:3]
    base_zm = np.zeros(n_slots)
    patch_bounds = []
    for s_i, (u, v) in enumerate(slot_uv):
        ui, vi = int(round(u)), int(round(v))
        v0, v1 = max(0, vi - 5), min(H, vi + 6)
        u0, u1 = max(0, ui - 5), min(W, ui + 6)
        patch_bounds.append((v0, v1, u0, u1))
        w_b, _ = _patch_world_and_rmask(depth_seq[-1], extrinsic, K, u0, u1, v0, v1, None, None, margin=0.0)
        pzb = w_b[..., 2]
        vis_b = np.isfinite(pzb)
        base_zm[s_i] = float(np.mean(pzb[vis_b] - table_z)) if vis_b.sum() >= 4 else 0.006

    for k, t in enumerate(range(start_idx, end_idx + 1)):
        depth = depth_seq[t]
        q = joints_seq[t] if np.isfinite(joints_seq[t]).all() else None
        eef_p = eef_seq[t, :3] if np.isfinite(eef_seq[t, :3]).all() else None
        for s_i, (v0, v1, u0, u1) in enumerate(patch_bounds):
            w_p, rm_p = _patch_world_and_rmask(depth, extrinsic, K, u0, u1, v0, v1, q, eef_p, margin=0.018)
            if rm_p.mean() > 0.42:
                states[k, s_i] = 2
                continue
            pz = w_p[..., 2]
            vis = np.isfinite(pz) & (~rm_p)
            if vis.sum() < 4:
                states[k, s_i] = 2
                continue
            hz = pz[vis] - table_z
            z90 = float(np.percentile(hz, 90))
            if z90 > 0.022:
                states[k, s_i] = 3
                continue
            zm = float(np.mean(hz))
            scores[k, s_i] = zm
            # Pure depth-mean vacancy check: present ring has zm ~ 5-8mm, bare table has zm ~ 0mm (+/- 0.25mm even with 2mm depth noise!)
            thr_z = min(0.0026, max(0.0015, 0.38 * base_zm[s_i]))
            if zm < thr_z:
                states[k, s_i] = 1
            else:
                states[k, s_i] = 0
    return states, scores


def _detect_moving_rings_in_frame(rgb, depth, q, eef_p, layout, stationary_slots_xy):
    fr = pg.Frame(
        rgb=rgb, depth=depth, extrinsic=layout["extrinsic"], K=layout["K"],
        q=q if (q is not None and np.isfinite(q).all()) else None,
        eef=eef_p if (eef_p is not None and np.isfinite(eef_p).all()) else None,
        cam="front",
    )
    sc = pg.detect(fr, h_min=0.0035, min_area=0.0012)
    moving = []
    for o in sc.objects:
        if o.top < 0.020 and 0.0014 <= o.area <= 0.011:
            xy = np.asarray(o.xy, dtype=float)
            if len(stationary_slots_xy) == 0 or float(np.min(np.linalg.norm(stationary_slots_xy - xy, axis=1))) > 0.022:
                moving.append(xy)
    return moving


def _perfect_matchings(items: list[int]):
    if not items:
        yield []
        return
    first = items[0]
    for i in range(1, len(items)):
        pair = (first, items[i])
        rest = items[1:i] + items[i + 1:]
        for sub in _perfect_matchings(rest):
            yield [pair] + sub


def _score_two_lane_matching(matching, slots, blobs_per_frame, times):
    if not matching or not blobs_per_frame:
        return 9.9, {}
    t_arr = np.asarray(times, dtype=float)
    t_span = max(1.0, float(t_arr[-1] - t_arr[0]))
    lane_grid = (-0.15, -0.12, -0.10, -0.08, -0.06, -0.04, 0.0, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15)
    best_total, best_detail = 9e9, {}

    for pad0 in (-4.0, -2.0, 0.0, 2.0, 4.0):
        for pad1 in (-4.0, -2.0, 0.0, 2.0, 4.0):
            ta = float(t_arr[0]) + pad0
            tb = float(t_arr[-1]) + pad1
            if tb - ta < max(8.0, 0.4 * t_span):
                continue
            r = np.clip((t_arr - ta) / (tb - ta), 0.0, 1.0)
            s = 0.5 * (1.0 - np.cos(np.pi * r))
            arc = np.sin(np.pi * s)

            pair_preds, pair_lanes = [], {}
            for a, b in matching:
                pA, pB = slots[a], slots[b]
                d = pB - pA
                L = float(np.linalg.norm(d)) + 1e-9
                u = d / L
                n_vec = np.array([-u[1], u[0]])
                best_l, best_l_cost, best_traj = 0.10, 9e9, None
                for ell in lane_grid:
                    traj_ab = (1.0 - s[:, None]) * pA[None, :] + s[:, None] * pB[None, :] + (ell * arc)[:, None] * n_vec[None, :]
                    traj_ba = (1.0 - s[:, None]) * pB[None, :] + s[:, None] * pA[None, :] - (ell * arc)[:, None] * n_vec[None, :]
                    c_sum, n_used = 0.0, 0
                    for k, b_list in enumerate(blobs_per_frame):
                        if not b_list or r[k] <= 0.03 or r[k] >= 0.97:
                            continue
                        B = np.asarray(b_list)
                        d1 = float(np.min(np.linalg.norm(B - traj_ab[k], axis=1)))
                        d2 = float(np.min(np.linalg.norm(B - traj_ba[k], axis=1)))
                        c_sum += min(d1, 0.12) + min(d2, 0.12)
                        n_used += 2
                    mean_c = c_sum / max(1, n_used)
                    if mean_c < best_l_cost:
                        best_l_cost, best_l, best_traj = mean_c, ell, (traj_ab, traj_ba)
                pair_preds.append(best_traj)
                pair_lanes[(a, b)] = round(best_l, 3)

            frame_costs = []
            for k, b_list in enumerate(blobs_per_frame):
                if not b_list or r[k] <= 0.03 or r[k] >= 0.97:
                    continue
                preds = []
                for traj_ab, traj_ba in pair_preds:
                    preds.append(traj_ab[k])
                    preds.append(traj_ba[k])
                P_mat = np.asarray(preds)
                B_mat = np.asarray(b_list)
                D = np.linalg.norm(P_mat[:, None, :] - B_mat[None, :, :], axis=2)
                ri, ci = linear_sum_assignment(D)
                matched = [min(float(D[i, j]), 0.12) for i, j in zip(ri, ci)]
                unmatched_pen = max(0, len(preds) - len(matched)) * 0.06
                frame_costs.append((sum(matched) + unmatched_pen) / len(preds))
            if frame_costs:
                score = float(np.mean(frame_costs))
                if score < best_total:
                    best_total = score
                    best_detail = {"ta": ta, "tb": tb, "lanes": pair_lanes}
    return best_total, best_detail


def _solve_general_cv_tracker(participating: list[int], slots: np.ndarray, blobs_per_frame: list, times: list):
    if len(participating) < 2:
        return {s: s for s in participating}, 9.9
    pos = {s: slots[s].copy() for s in participating}
    vel = {s: np.zeros(2) for s in participating}
    last_t = {s: float(times[0]) for s in participating}
    residuals = []
    t_arr = np.asarray(times, dtype=float)

    for k in range(len(blobs_per_frame)):
        b_list = blobs_per_frame[k]
        if not b_list:
            continue
        tk = float(t_arr[k])
        B = np.asarray(b_list)
        sids = list(participating)
        preds = [pos[s] + vel[s] * min(12.0, max(1.0, tk - last_t[s])) for s in sids]
        P = np.asarray(preds)
        D = np.linalg.norm(P[:, None, :] - B[None, :, :], axis=2)
        ri, ci = linear_sum_assignment(D)
        for r, c in zip(ri, ci):
            s = sids[r]
            dt = max(1.0, tk - last_t[s])
            gate = min(0.18, 0.06 + 0.025 * dt)
            if D[r, c] <= gate:
                new_p = B[c]
                v_obs = (new_p - pos[s]) / dt
                vel[s] = 0.45 * vel[s] + 0.55 * v_obs
                pos[s] = new_p
                last_t[s] = tk
                residuals.append(float(D[r, c]))

    sids = list(participating)
    end_pts = np.asarray([pos[s] + vel[s] * min(8.0, max(0.0, float(t_arr[-1]) - last_t[s])) for s in sids])
    slot_pts = np.asarray([slots[s] for s in sids])
    D_end = np.linalg.norm(end_pts[:, None, :] - slot_pts[None, :, :], axis=2)
    ri, ci = linear_sum_assignment(D_end)
    perm = {sids[r]: sids[c] for r, c in zip(ri, ci)}
    end_err = float(np.mean([D_end[r, c] for r, c in zip(ri, ci)]))
    mean_res = float(np.mean(residuals)) if residuals else 0.15
    return perm, 0.5 * end_err + 0.5 * mean_res


def compute_pinned_intervals(placements: list[dict], n_vid: int) -> list[tuple[int, int, int]]:
    """Return (slot_idx, t_start, t_end) intervals where a cube is sitting on slot_idx."""
    # Track per cube_idx when it sits on a target slot
    intervals = []
    by_cube = {}
    for p in placements:
        ci = p.get("cube_idx")
        if ci is None:
            continue
        by_cube.setdefault(ci, []).append(p)
    for ci, plist in by_cube.items():
        for i, p in enumerate(plist):
            if p.get("is_target_placement") and p.get("slot_idx") is not None:
                t0 = int(p["t_release"])
                t1 = int(plist[i + 1]["t_grasp"]) if (i + 1 < len(plist)) else n_vid - 1
                intervals.append((int(p["slot_idx"]), t0, t1))
    return intervals


def track_target_through_swaps(
    rgb_seq: np.ndarray,
    depth_seq: np.ndarray,
    eef_seq: np.ndarray,
    gripper_seq: np.ndarray,
    joints_seq: np.ndarray,
    src_index: np.ndarray,
    layout: dict,
    start_idx: int,
    init_slot: int,
    pinned_intervals: list[tuple[int, int, int]] | None = None,
) -> dict:
    """Track target ring from `init_slot` at `start_idx` through all swaps to end of video."""
    n_vid = max(1, len(rgb_seq) - 1)
    slots = layout["slots"]
    n_slots = len(slots)
    if init_slot is None or n_slots == 0 or start_idx >= n_vid - 1:
        return {"init_slot": init_slot, "final_slot": init_slot, "n_windows": 0, "swaps": [], "uncertain_windows": [], "ok": init_slot is not None}

    states, _ = _slot_presence_series(rgb_seq, depth_seq, joints_seq, eef_seq, layout, start_idx, n_vid - 1)
    T = states.shape[0]
    any_vac = (states == 1).any(axis=1)

    raw_windows = []
    in_w, w0, quiet_run = False, 0, 0
    for k in range(T):
        if any_vac[k]:
            if not in_w:
                in_w, w0 = True, k
            quiet_run = 0
        elif in_w:
            quiet_run += 1
            if quiet_run >= 2:
                w1 = k - quiet_run
                if (src_index[start_idx + w1] - src_index[start_idx + w0]) >= 8:
                    raw_windows.append((w0, w1))
                in_w = False
    if in_w:
        w1 = T - 1 - quiet_run
        if w1 >= w0 and (src_index[start_idx + w1] - src_index[start_idx + w0]) >= 8:
            raw_windows.append((w0, w1))

    windows = []
    for w0, w1 in raw_windows:
        cur_a = w0
        while (src_index[start_idx + w1] - src_index[start_idx + cur_a]) > 56:
            best_k, best_cnt = None, 999
            for k in range(cur_a + 1, w1):
                dt = src_index[start_idx + k] - src_index[start_idx + cur_a]
                if 24 <= dt <= 50:
                    cnt = int((states[k] == 1).sum())
                    if cnt < best_cnt:
                        best_cnt, best_k = cnt, k
            if best_k is None:
                break
            windows.append((cur_a, best_k))
            cur_a = best_k + 1
        windows.append((cur_a, w1))

    cur_slot = int(init_slot)
    swap_log = []
    uncertain_windows = []

    for w_i, (k0, k1) in enumerate(windows):
        t_a = start_idx + k0
        t_b = start_idx + k1
        while t_a > start_idx and (src_index[start_idx + k0] - src_index[t_a]) < 12:
            t_a -= 1
        while t_b < n_vid - 1 and (src_index[t_b] - src_index[start_idx + k1]) < 12:
            t_b += 1

        sub_states = states[k0:k1 + 1]
        vac_counts = (sub_states == 1).sum(axis=0)
        occ_counts = (sub_states == 2).sum(axis=0)
        cube_counts = (sub_states == 3).sum(axis=0)

        w_t0, w_t1 = start_idx + k0, start_idx + k1
        pinned = set()
        for ps, pt0, pt1 in (pinned_intervals or []):
            ov = min(w_t1, pt1) - max(w_t0, pt0)
            if ov >= max(1, (w_t1 - w_t0) // 3):
                pinned.add(ps)
        vac_slots = [s for s in range(n_slots) if vac_counts[s] >= 1 and s not in pinned]
        occ_slots = [s for s in range(n_slots) if (s not in vac_slots) and (s not in pinned) and (occ_counts[s] >= max(1, len(sub_states) // 3)) and (cube_counts[s] == 0)]

        cur_could_move = (cur_slot in vac_slots) or (cur_slot in occ_slots)
        if not cur_could_move:
            swap_log.append({
                "win": w_i, "t_a": t_a, "t_b": t_b,
                "src_a": int(src_index[t_a]), "src_b": int(src_index[t_b]),
                "vac_slots": vac_slots, "occ_slots": occ_slots,
                "cur_before": cur_slot, "cur_after": cur_slot,
                "skipped_unaffected": True, "uncertain": False,
            })
            continue

        cand_moving_slots = sorted(set(vac_slots) | set(occ_slots))
        stat_idx = [s for s in range(n_slots) if s not in cand_moving_slots]
        stat_xy = slots[stat_idx] if stat_idx else np.zeros((0, 2))

        step_d = max(1, (t_b - t_a) // 14)
        frame_ids = list(range(t_a, t_b + 1, step_d))
        if frame_ids[-1] != t_b:
            frame_ids.append(t_b)
        times = [int(src_index[t]) for t in frame_ids]
        blobs_per_frame = []
        for t in frame_ids:
            q = joints_seq[t] if np.isfinite(joints_seq[t]).all() else None
            ep = eef_seq[t, :3] if np.isfinite(eef_seq[t, :3]).all() else None
            blobs_per_frame.append(_detect_moving_rings_in_frame(rgb_seq[t], depth_seq[t], q, ep, layout, stat_xy))

        # First check if `vac_slots` alone already cleanly explains all moving blobs!
        # Never drag an arm-occluded stationary slot into a swap if `vac_slots` is even and explains all blobs.
        n_blobs_seq = [len(bl) for bl in blobs_per_frame if bl]
        max_blobs = int(np.percentile(n_blobs_seq, 85)) if n_blobs_seq else 0
        vac_explains = False
        if len(vac_slots) in (2, 4, 6) and max_blobs <= len(vac_slots):
            v_scored = []
            for m in _perfect_matchings(vac_slots):
                c_v, _ = _score_two_lane_matching(m, slots, blobs_per_frame, times)
                v_scored.append(c_v)
            if v_scored and min(v_scored) < 0.028:
                vac_explains = True

        participating = list(vac_slots)
        if occ_slots and not vac_explains:
            early_blobs = [b for bl in blobs_per_frame[:4] for b in bl]
            late_blobs = [b for bl in blobs_per_frame[-4:] for b in bl]
            edge_blobs = early_blobs + late_blobs
            scored_occ = sorted((min((float(np.linalg.norm(b - slots[s])) for b in edge_blobs), default=9.9), s) for s in occ_slots)
            # Only add occluded slots needed to match observed moving blob count / even parity
            need_extra = max(0, max_blobs - len(participating))
            if (len(participating) + need_extra) % 2 == 1:
                need_extra += 1
            for dmin, s in scored_occ:
                if len(participating) - len(vac_slots) < need_extra and dmin < 0.14:
                    participating.append(s)
            if len(participating) % 2 == 1:
                for dmin, s in scored_occ:
                    if s not in participating:
                        participating.append(s)
                        break
        participating = sorted(set(participating))

        if cur_slot not in participating:
            is_unc = (cur_slot in occ_slots) and (not vac_explains)
            entry = {
                "win": w_i, "t_a": t_a, "t_b": t_b,
                "src_a": int(src_index[t_a]), "src_b": int(src_index[t_b]),
                "vac_slots": vac_slots, "occ_slots": occ_slots, "participating": participating,
                "cur_before": cur_slot, "cur_after": cur_slot,
                "skipped_unaffected": True, "uncertain": is_unc,
                "reasons": ["cur_slot_occluded"] if is_unc else [],
            }
            swap_log.append(entry)
            if entry["uncertain"]:
                uncertain_windows.append(entry)
            continue

        solver_a_perm, solver_a_cost, solver_a_margin = None, 9.9, 0.0
        if len(participating) in (2, 4, 6):
            scored = []
            for m in _perfect_matchings(participating):
                cost, det = _score_two_lane_matching(m, slots, blobs_per_frame, times)
                scored.append((cost, m, det))
            scored.sort(key=lambda x: x[0])
            solver_a_cost, best_m, _ = scored[0]
            solver_a_margin = (scored[1][0] - scored[0][0]) if len(scored) > 1 else 0.15
            solver_a_perm = {}
            for a, b in best_m:
                solver_a_perm[a] = b
                solver_a_perm[b] = a

        solver_b_perm, solver_b_cost = _solve_general_cv_tracker(participating, slots, blobs_per_frame, times)

        if solver_a_perm is not None and solver_a_cost < 0.055:
            next_slot = solver_a_perm.get(cur_slot, cur_slot)
            method = "two_lane"
        else:
            next_slot = solver_b_perm.get(cur_slot, cur_slot)
            method = "cv_tracker"

        b_next = solver_b_perm.get(cur_slot, cur_slot)
        disagree = (solver_a_perm is not None) and (next_slot != b_next)

        reasons = []
        if len(participating) >= 3:
            reasons.append(f"multi_slot(|P|={len(participating)})")
        if any(s in occ_slots for s in participating):
            reasons.append("arm_occluded_slot")
        if disagree:
            reasons.append(f"solver_disagree(A={next_slot},B={b_next})")
        if solver_a_perm is not None and len(participating) >= 4 and solver_a_margin < 0.015:
            reasons.append(f"small_margin({solver_a_margin:.4f})")
        if solver_a_cost > 0.045:
            reasons.append(f"high_residual({solver_a_cost:.4f})")
        if len(participating) < 2:
            reasons.append("singleton_vacancy")
        if (int(src_index[t_b]) - int(src_index[t_a])) > 54:
            reasons.append("long_or_merged_window")

        entry = {
            "win": w_i, "t_a": t_a, "t_b": t_b,
            "src_a": int(src_index[t_a]), "src_b": int(src_index[t_b]),
            "vac_slots": vac_slots, "occ_slots": occ_slots, "participating": participating,
            "cur_before": cur_slot, "cur_after": next_slot,
            "solver_a": solver_a_perm.get(cur_slot) if solver_a_perm else None,
            "solver_a_cost": round(solver_a_cost, 4),
            "solver_a_margin": round(solver_a_margin, 4),
            "solver_b": b_next,
            "solver_b_cost": round(solver_b_cost, 4),
            "method": method,
            "uncertain": bool(reasons),
            "reasons": reasons,
            "frame_ids": frame_ids,
        }
        swap_log.append(entry)
        if entry["uncertain"]:
            uncertain_windows.append(entry)
        cur_slot = next_slot

    return {
        "init_slot": int(init_slot),
        "final_slot": int(cur_slot),
        "n_windows": len(windows),
        "swaps": swap_log,
        "uncertain_windows": uncertain_windows,
        "ok": True,
    }


# --------------------------------------------------------------------------- High-Effort VLM Verification
def _annotate_numbered_slots(rgb: np.ndarray, slots: np.ndarray, K, ext, scale=2, title="", highlight_slot=None):
    im = Image.fromarray(np.asarray(rgb, dtype=np.uint8)).resize((rgb.shape[1] * scale, rgb.shape[0] * scale))
    d = ImageDraw.Draw(im)
    for i, s_xy in enumerate(slots):
        u, v = project_xy(s_xy, K, ext, z=0.005)
        cx, cy = int(round(u * scale)), int(round(v * scale))
        r = 12 * scale
        col = (0, 255, 255) if (highlight_slot is not None and i == highlight_slot) else (255, 255, 0)
        d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=col, width=2)
        tag = str(i + 1)
        tx = min(im.width - 18, max(2, cx + r + 2))
        ty = max(14, min(im.height - 14, cy - 6))
        d.rectangle([tx - 2, ty - 1, tx + 7 * len(tag) + 2, ty + 11], fill=(0, 0, 0))
        d.text((tx, ty), tag, fill=col)
    if title:
        d.rectangle([0, 0, min(im.width, 7 * len(title) + 8), 14], fill=(0, 0, 0))
        d.text((3, 1), title, fill=(255, 255, 255))
    return im


def _make_strip(pil_imgs: list[Image.Image], cols: int = 4) -> np.ndarray:
    if not pil_imgs:
        return np.zeros((64, 64, 3), dtype=np.uint8)
    w, h = pil_imgs[0].size
    rows = (len(pil_imgs) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * w, rows * h), (15, 15, 15))
    for i, im in enumerate(pil_imgs):
        r, c = divmod(i, cols)
        canvas.paste(im, (c * w, r * h))
    return np.asarray(canvas, dtype=np.uint8)


def vlm_verify_cube(sheet: AnswerSheet, layout: dict, instruction: str, reset_rgb: np.ndarray):
    cubes = layout["cubes_reset"]
    if not cubes:
        return None
    cands = [
        {"id": i + 1, "bbox": c["bbox"], "xy": [round(float(x), 3) for x in c["xy"]],
         "rough_colour": c["colour_name"], "top_cm": round(c["top"] * 100, 1)}
        for i, c in enumerate(cubes)
    ]
    q = (
        f"The robot instruction is: \"{instruction}\".\n"
        "Look at the numbered cubes on the table (ignoring flat target rings and the button). "
        "Which single numbered cube should the robot pick up according to the instruction? "
        "Judge from the actual visual appearance in the image (lighting may be dim, bright, or tinted)."
    )
    ans = sheet.ask(
        q, candidates=cands, current=reset_rgb, keys=[], hint=None,
        n_answers=1, blends=False, crops=1, tag="vpb_cube",
    )
    if ans.ok and len(ans.ids) == 1:
        return {"cube_idx": ans.ids[0] - 1, "confidence": ans.confidence, "reason": ans.reason, "latency": ans.latency}
    return None


def vlm_verify_placement_event(
    sheet: AnswerSheet,
    rgb_seq: np.ndarray,
    src_index: np.ndarray,
    layout: dict,
    events: dict,
    instruction: str,
):
    slots = layout["slots"]
    placements = [p for p in events["placements"] if p["is_target_placement"]]
    if len(slots) == 0 or not placements:
        return None

    K, ext = layout["K"], layout["extrinsic"]
    slot_cands = []
    for i, s_xy in enumerate(slots):
        u, v = project_xy(s_xy, K, ext, z=0.005)
        ui, vi = int(round(u)), int(round(v))
        slot_cands.append({
            "id": i + 1,
            "bbox": [max(0, ui - 10), max(0, vi - 10), min(255, ui + 10), min(255, vi + 10)],
            "xy": [round(float(s_xy[0]), 3), round(float(s_xy[1]), 3)],
        })

    timeline = []
    for pe in events["press_events"]:
        timeline.append((pe["t_min"], f"t={pe['src_t']} BUTTON PRESS", rgb_seq[pe["t_min"]]))
    for p in placements:
        t_rel = p["t_release"]
        t_show = min(len(rgb_seq) - 2, t_rel + 1)
        timeline.append((t_rel, f"t={p['src_release']} DROP onto slot {p['slot_idx']+1}", rgb_seq[t_show]))
    timeline.sort(key=lambda x: x[0])

    tiles = [_annotate_numbered_slots(rgb, slots, K, ext, scale=2, title=lab) for _, lab, rgb in timeline[:12]]
    event_sheet = _make_strip(tiles, cols=min(4, max(1, len(tiles))))
    q = (
        f"The robot instruction is: \"{instruction}\".\n"
        "The numbered circles 1..N mark the fixed target ring positions on the table.\n"
        "key1.png shows the chronological sequence of all cube placements onto target rings "
        "and the button press(es) during the conditioning video (each tile is labeled with its timestamp t).\n"
        "IMPORTANT: Different colored cubes may be placed onto targets in the video. "
        "Focus ONLY on the cube color requested in the instruction, and check its placement relative to the button press.\n"
        "Question: At the moment the requested cube was placed onto the target described by the instruction "
        "(BEFORE any later swaps), which target slot number (1..N) was it placed on?"
    )
    ans = sheet.ask(
        q, candidates=slot_cands, current=rgb_seq[-1],
        keys=[("Chronological button press and cube placement events (slots 1..N)", event_sheet)],
        hint=None, n_answers=1, mark_keys=False, blends=False, crops=0, tag="vpb_event",
    )
    if ans.ok and len(ans.ids) == 1:
        chosen_slot = ans.ids[0] - 1
        rel = parse_instruction(instruction)["relation"]
        t_btn = events["press_events"][0]["t_min"] if events["press_events"] else None
        matching = [p for p in placements if p["slot_idx"] == chosen_slot]
        t_cidx = events.get("target_cube_idx")
        if t_cidx is not None:
            matching = [p for p in matching if p.get("cube_idx") == t_cidx] or matching
        if t_btn is not None and rel == "before":
            matching = [p for p in matching if p["t_release"] < t_btn] or matching
        elif t_btn is not None and rel == "after":
            matching = [p for p in matching if p["t_release"] > t_btn] or matching
        picked_ev = matching[-1] if (rel == "before" and matching) else (matching[0] if matching else None)
        return {
            "init_slot": chosen_slot,
            "placement": picked_ev,
            "confidence": ans.confidence,
            "reason": ans.reason,
            "latency": ans.latency,
        }
    return None


def vlm_verify_swap_window(
    sheet: AnswerSheet,
    rgb_seq: np.ndarray,
    src_index: np.ndarray,
    layout: dict,
    win_entry: dict,
    start_slot: int,
):
    slots = layout["slots"]
    K, ext = layout["K"], layout["extrinsic"]
    t_a, t_b = int(win_entry["t_a"]), int(win_entry["t_b"])
    n_vid = len(rgb_seq) - 1
    t0 = max(0, t_a - 1)
    t1 = min(n_vid - 1, t_b + 1)
    idxs = np.unique(np.linspace(t0, t1, 8).round().astype(int))

    tiles = [
        _annotate_numbered_slots(
            rgb_seq[t], slots, K, ext, scale=2,
            title=f"F{j+1} (t={int(src_index[t])})",
            highlight_slot=start_slot if j == 0 else None,
        )
        for j, t in enumerate(idxs)
    ]
    strip = _make_strip(tiles, cols=4)

    slot_cands = []
    for i, s_xy in enumerate(slots):
        u, v = project_xy(s_xy, K, ext, z=0.005)
        ui, vi = int(round(u)), int(round(v))
        slot_cands.append({
            "id": i + 1,
            "bbox": [max(0, ui - 10), max(0, vi - 10), min(255, ui + 10), min(255, vi + 10)],
            "xy": [round(float(s_xy[0]), 3), round(float(s_xy[1]), 3)],
        })

    q = (
        f"Look closely at the {len(idxs)} sequential frames F1..F{len(idxs)} in key1.png (left-to-right, top-to-bottom), "
        f"showing a target-ring swap motion from start (F1) to finish (F{len(idxs)}).\n"
        f"The fixed slot positions are circled and numbered 1..{len(slots)}.\n"
        f"In frame F1, the target ring we are tracking starts at slot {start_slot + 1} (highlighted in cyan in F1).\n"
        f"Trace THAT SPECIFIC RING frame by frame from F1 to F{len(idxs)} along its curved path across the table "
        f"(note: other pairs of rings may also swap simultaneously; if slot {start_slot + 1} did NOT leave its position, "
        f"then it stayed at slot {start_slot + 1}).\n"
        f"Which slot number (1..{len(slots)}) does the ring that started at slot {start_slot + 1} occupy in the final frame F{len(idxs)}?"
    )
    ans = sheet.ask(
        q, candidates=slot_cands, current=rgb_seq[t1],
        keys=[(f"Dense swap sequence F1..F{len(idxs)} (t={int(src_index[t0])}..{int(src_index[t1])})", strip)],
        hint=None, n_answers=1, mark_keys=False, blends=False, crops=0, tag=f"vpb_swap_w{win_entry['win']}",
    )
    if ans.ok and len(ans.ids) == 1:
        return {"end_slot": ans.ids[0] - 1, "confidence": ans.confidence, "reason": ans.reason, "latency": ans.latency}
    return None


# --------------------------------------------------------------------------- unified compile pipeline
def analyze_conditioning_video(
    rgb_seq: np.ndarray,
    depth_seq: np.ndarray,
    eef_seq: np.ndarray,
    gripper_seq: np.ndarray,
    joints_seq: np.ndarray,
    src_index: np.ndarray,
    extrinsic: np.ndarray,
    K: np.ndarray,
    instruction: str,
    wrist_frame: pg.Frame | None = None,
    sheet: AnswerSheet | None = None,
    kin=None,
    enable_vlm: bool = True,
    log=None,
) -> dict:
    def _say(msg):
        if log:
            log(f"  vpb: {msg}")

    parsed = parse_instruction(instruction)
    layout = detect_layout_multiframe(
        rgb_seq, depth_seq, joints_seq, eef_seq, gripper_seq, extrinsic, K, wrist_frame=wrist_frame
    )
    events = extract_video_events(
        rgb_seq, depth_seq, eef_seq, gripper_seq, joints_seq, src_index, layout, parsed, kin=kin
    )

    _say(
        f"parsed={parsed['color']}/{parsed['relation']}(ord={parsed['ordinal']}) "
        f"layout: {len(layout['slots'])} slots, {len(layout['cubes_reset'])} cubes, {len(layout['buttons'])} btns "
        f"lighting_anom={layout['lighting_anomalous']} stride={events['stride']}"
    )
    _say(
        f"events: {len(events['press_events'])} presses, {len(events['placements'])} transports, "
        f"cubes_moved={events['cubes_moved']}, uncertain={events['uncertain_reasons']}"
    )

    vlm_log = []
    cube_idx = events["target_cube_idx"]
    sel_place = events["selected_placement"]

    if enable_vlm and sheet is not None:
        if (not events["target_cube_match"]["confident"]) or layout["lighting_anomalous"] or (cube_idx is None):
            vc = vlm_verify_cube(sheet, layout, instruction, rgb_seq[-1])
            vlm_log.append({"kind": "cube", "result": vc})
            if vc is not None and vc["confidence"] in ("high", "medium"):
                if vc["cube_idx"] != cube_idx:
                    _say(f"VLM cube override: {cube_idx} -> {vc['cube_idx']} ({vc['reason']})")
                    cube_idx = vc["cube_idx"]
                    t_btn = events["press_events"][0]["t_min"] if events["press_events"] else None
                    tp = [p for p in events["placements"] if p["is_target_placement"] and p["cube_idx"] == cube_idx]
                    if t_btn is not None and parsed["relation"] == "before":
                        cand = [p for p in tp if p["t_release"] < t_btn]
                    elif t_btn is not None and parsed["relation"] == "after":
                        cand = [p for p in tp if p["t_release"] > t_btn]
                    else:
                        cand = tp
                    if cand:
                        try:
                            sel_place = cand[parsed["ordinal"]]
                        except IndexError:
                            sel_place = cand[-1] if parsed["ordinal"] < 0 else cand[0]

    if enable_vlm and sheet is not None and events["needs_vlm_event_check"]:
        ve = vlm_verify_placement_event(sheet, rgb_seq, src_index, layout, events, instruction)
        vlm_log.append({"kind": "event", "result": ve})
        if ve is not None and ve["confidence"] in ("high", "medium"):
            if sel_place is None or ve["init_slot"] != sel_place["slot_idx"]:
                _say(f"VLM event override: {None if sel_place is None else sel_place['slot_idx']} -> {ve['init_slot']} ({ve['reason']})")
                if ve["placement"] is not None:
                    sel_place = ve["placement"]

    if sel_place is None:
        all_tp = [p for p in events["placements"] if p["is_target_placement"]]
        if all_tp:
            sel_place = all_tp[-1] if parsed["relation"] == "before" else all_tp[0]

    init_slot = sel_place["slot_idx"] if sel_place is not None else (0 if len(layout["slots"]) > 0 else None)
    start_track_idx = sel_place["t_release"] if sel_place is not None else 0

    pinned_intervals = compute_pinned_intervals(events["placements"], events["n_vid"])
    swap_res = track_target_through_swaps(
        rgb_seq, depth_seq, eef_seq, gripper_seq, joints_seq, src_index, layout,
        start_idx=start_track_idx, init_slot=init_slot, pinned_intervals=pinned_intervals,
    )
    final_slot = swap_res["final_slot"]
    _say(
        f"swaps from t={start_track_idx} (S{init_slot}): {swap_res['n_windows']} windows, "
        f"uncertain={len(swap_res['uncertain_windows'])}, tracker->S{final_slot}"
    )

    # Proactive VLM check on last swap affecting cur_slot when subsampling stride >= 3.5 (even if heuristic looks confident)
    if enable_vlm and sheet is not None and events["stride"] >= 3.5 and not swap_res["uncertain_windows"]:
        aff = [w for w in swap_res["swaps"] if not w.get("skipped_unaffected") and w.get("cur_before") != w.get("cur_after")]
        if aff:
            aff[-1]["uncertain"] = True
            aff[-1].setdefault("reasons", []).append(f"proactive_high_stride({events['stride']})")
            swap_res["uncertain_windows"].append(aff[-1])

    if enable_vlm and sheet is not None and swap_res["uncertain_windows"]:
        cur_track = swap_res
        checked_src = set()
        for _round in range(6):
            next_unc = next((w for w in cur_track["uncertain_windows"] if (w["src_a"], w["cur_before"]) not in checked_src), None)
            if next_unc is None:
                break
            checked_src.add((next_unc["src_a"], next_unc["cur_before"]))
            cur_s = int(next_unc["cur_before"])
            vs = vlm_verify_swap_window(sheet, rgb_seq, src_index, layout, next_unc, cur_s)
            vlm_log.append({"kind": "swap", "win": next_unc["win"], "src_a": next_unc["src_a"], "start_slot": cur_s, "result": vs})
            if vs is not None and vs["confidence"] in ("high", "medium"):
                vlm_end = int(vs["end_slot"])
                valid_set = set(next_unc.get("participating", [])) | set(next_unc.get("vac_slots", [])) | set(next_unc.get("occ_slots", [])) | {cur_s}
                if vlm_end in valid_set and vlm_end != next_unc["cur_after"]:
                    _say(f"VLM swap win#{next_unc['win']} override: S{cur_s}->S{vlm_end} (was S{next_unc['cur_after']}; {vs['reason']})")
                    # Re-track cleanly from end of this window with the corrected slot!
                    cur_track = track_target_through_swaps(
                        rgb_seq, depth_seq, eef_seq, gripper_seq, joints_seq, src_index, layout,
                        start_idx=int(next_unc["t_b"]), init_slot=vlm_end, pinned_intervals=pinned_intervals,
                    )
                    final_slot = cur_track["final_slot"]
                    _say(f"re-tracked from t={next_unc['t_b']} (S{vlm_end}) -> S{final_slot} (unc={len(cur_track['uncertain_windows'])})")

    cube_xy = layout["cubes_reset"][cube_idx]["xy"].copy() if (cube_idx is not None and cube_idx < len(layout["cubes_reset"])) else None
    nbr_xys = [c["xy"] for i, c in enumerate(layout["cubes_reset"]) if i != cube_idx] + list(layout["buttons"])
    cube_yaw = estimate_cube_yaw(depth_seq[-1], extrinsic, K, cube_xy, layout["table_z"], neighbor_xys=nbr_xys) if cube_xy is not None else 0.0
    target_xy = layout["slots"][final_slot].copy() if (final_slot is not None and final_slot < len(layout["slots"])) else None

    return {
        "cube_yaw": round(float(cube_yaw), 4),
        "parsed": parsed,
        "layout": layout,
        "events": events,
        "swaps": swap_res,
        "vlm_log": vlm_log,
        "cube_idx": cube_idx,
        "cube_xy": cube_xy,
        "init_slot": init_slot,
        "final_slot": final_slot,
        "target_xy": target_xy,
    }
