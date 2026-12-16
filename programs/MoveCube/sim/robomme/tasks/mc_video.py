"""Conditioning-video analysis, physics calibration extraction, and high-effort VLM verification for MoveCube."""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw

from tasks.evidence_check import Evidence, count_plausible
from tasks.mc_perception import DEFAULT_K, SceneState, parse_scene, unproject_view


@dataclass
class CandidateItem:
    cid: int
    kind: str                  # "hook" | "poke" | "scoop" | "ball" | "cue" | "orig_peg"
    xy: np.ndarray
    z: float
    desc: str
    obj: object                # ToolInfo | BallInfo | CueInfo


@dataclass
class VideoAnalysis:
    method: str                # hook | poke | scoop | ball | cue | peg_push | gripper_push | grasp_putdown
    confidence: float
    margin_ok: bool
    reasons: list[str] = field(default_factory=list)
    # Physics / kinematic measurements from conditioning video (for execution calibration)
    dist_demo_ct: float = 0.20
    h_drop_demo: Optional[float] = None
    s_rel_demo: Optional[float] = None
    dz_rel_demo: float = 0.025
    v_demo_peak: Optional[float] = None
    stroke_len_demo: Optional[float] = None
    grasp_z_demo: float = 0.020
    load_pitch_demo: float = 0.14
    dump_pitch_demo: float = 0.33
    key_indices: list[int] = field(default_factory=list)
    vlm_used: bool = False
    vlm_result: Optional[dict] = None
    selected_candidate_id: Optional[int] = None


def build_candidates(scene: SceneState) -> list[CandidateItem]:
    """Build deterministic numbered candidate list for execution scene tools / ball / cue."""
    items: list[CandidateItem] = []
    cid = 1
    for t in sorted(scene.tools, key=lambda x: (round(float(x.handle_xy[0]), 2), round(float(x.handle_xy[1]), 2))):
        items.append(CandidateItem(
            cid=cid,
            kind=t.kind,
            xy=t.handle_xy.copy(),
            z=t.handle_z_max,
            desc=f"{t.kind} handle xy=({t.handle_xy[0]:+.3f},{t.handle_xy[1]:+.3f}) L={t.tip_dist:.2f}m headW={t.head_width:.3f}m fill={t.head_fill:.2f}",
            obj=t,
        ))
        cid += 1
    if scene.ball is not None:
        items.append(CandidateItem(
            cid=cid,
            kind="ball",
            xy=scene.ball.xy.copy(),
            z=scene.ball.z_max,
            desc=f"ball xy=({scene.ball.xy[0]:+.3f},{scene.ball.xy[1]:+.3f}) r={scene.ball.radius:.3f}m",
            obj=scene.ball,
        ))
        cid += 1
    if scene.cue is not None:
        items.append(CandidateItem(
            cid=cid,
            kind="cue",
            xy=scene.cue.grip_xy.copy(),
            z=scene.cue.grip_z_max,
            desc=f"cue_grip xy=({scene.cue.grip_xy[0]:+.3f},{scene.cue.grip_xy[1]:+.3f}) z={scene.cue.grip_z:.3f}m piv=({scene.cue.pivot_xy[0]:+.3f},{scene.cue.pivot_xy[1]:+.3f}) R={scene.cue.grip_radius:.3f}m",
            obj=scene.cue,
        ))
        cid += 1
    return items


def _project_world_to_pixel(xyz: np.ndarray, K: np.ndarray, ext: np.ndarray, W: int = 256, H: int = 256) -> Optional[tuple[int, int]]:
    R = np.asarray(ext[:3, :3], dtype=float)
    t = np.asarray(ext[:3, 3], dtype=float)
    pc = R @ np.asarray(xyz, dtype=float) + t
    if pc[2] <= 0.05:
        return None
    u = int(round(K[0, 0] * pc[0] / pc[2] + K[0, 2]))
    v = int(round(K[1, 1] * pc[1] / pc[2] + K[1, 2]))
    if 0 <= u < W and 0 <= v < H:
        return (u, v)
    return None


def render_annotated_reset(front_rgb, front_ext, wrist_rgb, wrist_ext,
                           scene: SceneState, candidates: list[CandidateItem],
                           K_front=None, K_wrist=None, scale: int = 2) -> Image.Image:
    """Render side-by-side front + wrist annotated reset image with numbered candidates, C (cube), T (target)."""
    Kf = DEFAULT_K if K_front is None else np.asarray(K_front, dtype=float)
    Kw = DEFAULT_K if K_wrist is None else np.asarray(K_wrist, dtype=float)
    panels = []
    for name, rgb, ext, K in [("FRONT (exec reset)", front_rgb, front_ext, Kf),
                              ("WRIST (exec reset, top-down)", wrist_rgb, wrist_ext, Kw)]:
        if rgb is None:
            continue
        im = Image.fromarray(np.asarray(rgb, dtype=np.uint8)).resize((rgb.shape[1] * scale, rgb.shape[0] * scale))
        dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, im.width, 18], fill=(0, 0, 0))
        dr.text((4, 2), name, fill=(255, 255, 0))
        if ext is not None:
            # Mark cube C and target T
            if scene.cube_xy is not None:
                uv = _project_world_to_pixel(np.array([scene.cube_xy[0], scene.cube_xy[1], 0.025]), K, ext, rgb.shape[1], rgb.shape[0])
                if uv:
                    u, v = uv[0] * scale, uv[1] * scale
                    dr.ellipse([u - 10, v - 10, u + 10, v + 10], outline=(255, 80, 80), width=2)
                    dr.rectangle([u + 8, v - 10, u + 22, v + 4], fill=(180, 0, 0))
                    dr.text((u + 11, v - 9), "C", fill=(255, 255, 255))
            if scene.target_xy is not None:
                uv = _project_world_to_pixel(np.array([scene.target_xy[0], scene.target_xy[1], 0.008]), K, ext, rgb.shape[1], rgb.shape[0])
                if uv:
                    u, v = uv[0] * scale, uv[1] * scale
                    dr.ellipse([u - 10, v - 10, u + 10, v + 10], outline=(220, 80, 255), width=2)
                    dr.rectangle([u + 8, v - 10, u + 22, v + 4], fill=(130, 0, 180))
                    dr.text((u + 11, v - 9), "T", fill=(255, 255, 255))
            # Mark every numbered candidate
            for c in candidates:
                uv = _project_world_to_pixel(np.array([c.xy[0], c.xy[1], min(c.z, 0.12)]), K, ext, rgb.shape[1], rgb.shape[0])
                if uv:
                    u, v = uv[0] * scale, uv[1] * scale
                    dr.ellipse([u - 11, v - 11, u + 11, v + 11], outline=(0, 255, 255), width=2)
                    tag = f"#{c.cid}"
                    dr.rectangle([u - 10, v - 24, u + 14, v - 10], fill=(0, 0, 0))
                    dr.text((u - 8, v - 23), tag, fill=(0, 255, 255))
        panels.append(im)
    if not panels:
        return Image.new("RGB", (256, 256), (0, 0, 0))
    total_w = sum(p.width for p in panels)
    max_h = max(p.height for p in panels)
    out = Image.new("RGB", (total_w, max_h), (0, 0, 0))
    x = 0
    for p in panels:
        out.paste(p, (x, 0))
        x += p.width
    return out


def render_video_sheet(front_frames: np.ndarray, wrist_frames: Optional[np.ndarray],
                       indices: list[int], eef: Optional[np.ndarray], finger: Optional[np.ndarray]) -> Image.Image:
    """Render 8-frame conditioning video evidence sheet (front on top row, wrist on bottom row if available)."""
    picks = indices[:8]
    if not picks:
        return Image.new("RGB", (256, 256), (0, 0, 0))
    h, w = front_frames[0].shape[:2]
    cols = min(4, len(picks))
    rows_f = (len(picks) + cols - 1) // cols
    has_w = wrist_frames is not None and len(wrist_frames) == len(front_frames)
    # 2 rows of 4 front frames + 1 row of 4 key wrist frames (if available)
    n_w_picks = min(4, len(picks)) if has_w else 0
    total_rows = rows_f + (1 if n_w_picks else 0)
    canvas = Image.new("RGB", (cols * w, total_rows * h + 20), (15, 15, 15))
    dr = ImageDraw.Draw(canvas)
    dr.text((6, 3), "CONDITIONING VIDEO KEY FRAMES (front top, wrist bottom)", fill=(255, 255, 0))
    for i, idx in enumerate(picks):
        r, c = divmod(i, cols)
        x0, y0 = c * w, r * h + 20
        canvas.paste(Image.fromarray(np.asarray(front_frames[idx], dtype=np.uint8)), (x0, y0))
        lbl = f"t={idx}"
        if eef is not None and idx < len(eef):
            lbl += f" z={eef[idx,2]:.2f}"
        if finger is not None and idx < len(finger):
            lbl += f" f={finger[idx]:.2f}"
        dr.rectangle([x0, y0, x0 + w, y0 + 16], fill=(0, 0, 0))
        dr.text((x0 + 3, y0 + 1), lbl, fill=(255, 255, 255))
    if n_w_picks:
        w_picks = [picks[0], picks[len(picks) // 3], picks[(2 * len(picks)) // 3], picks[-1]]
        for c, idx in enumerate(w_picks[:cols]):
            x0, y0 = c * w, rows_f * h + 20
            canvas.paste(Image.fromarray(np.asarray(wrist_frames[idx], dtype=np.uint8)), (x0, y0))
            dr.rectangle([x0, y0, x0 + w, y0 + 16], fill=(0, 0, 0))
            dr.text((x0 + 3, y0 + 1), f"WRIST t={idx}", fill=(0, 255, 255))
    return canvas


def _detect_demo_cube_pos(front_rgb, front_depth, front_ext, ramp=None, prev_xy=None, allow_elevated=True, K_front=None):
    pf, vf = unproject_view(front_depth, K_front, front_ext)
    if not vf.any():
        return None, 0.0
    from tasks.mc_perception import _detect_cube, _estimate_wb_gain
    gain = _estimate_wb_gain(front_rgb, pf, vf)
    rgb = np.clip(front_rgb.astype(float) * gain[None, None, :], 0, 255)
    return _detect_cube(pf[vf], rgb[vf], ramp, None, prev_xy=prev_xy, allow_elevated=allow_elevated)


def analyze_conditioning_video(demo_frames: dict, exec_scene: SceneState,
                               K_front=None, K_wrist=None) -> VideoAnalysis:
    """Analyze conditioning video kinematics + geometry to classify method and extract physics priors.

    demo_frames keys: rgb (T,H,W,3), depth (T,H,W), extrinsic (T,3,4), wrist (T,H,W,3)?,
                      wrist_depth (T,H,W)?, wrist_extrinsic (T,3,4)?, eef (T,6), finger (T,), timestamps (T,)?.
    """
    rgb = demo_frames.get("rgb")
    depth = demo_frames.get("depth")
    ext = demo_frames.get("extrinsic")
    wrist = demo_frames.get("wrist")
    wdepth = demo_frames.get("wrist_depth")
    wext = demo_frames.get("wrist_extrinsic")
    eef = demo_frames.get("eef")
    finger = demo_frames.get("finger")
    ts_s = demo_frames.get("timestamps")

    T = len(rgb) if rgb is not None else 0
    if T < 3 or eef is None or finger is None:
        return VideoAnalysis(method="grasp_putdown" if not exec_scene.is_plus else "hook",
                             confidence=0.2, margin_ok=False, reasons=["short_or_missing_video"])

    eef = np.asarray(eef, dtype=float)
    finger = np.asarray(finger, dtype=float).reshape(-1)
    p = eef[:, :3]
    rpy = eef[:, 3:6] if eef.shape[1] >= 6 else np.zeros((T, 3))

    # Effective dt between retained video frames (handles <=512 subsampling!)
    if ts_s is not None and len(ts_s) == T:
        dts = np.maximum(np.diff(np.asarray(ts_s, dtype=float)), 0.01)
    else:
        dts = np.full(T - 1, 0.05, dtype=float)
    raw_spd = np.concatenate([[0.0], np.linalg.norm(np.diff(p, axis=0), axis=1) / dts])
    # Mask teleport/reset jumps (> 1.5 m/s) and boundary artifacts
    valid_spd = raw_spd.copy()
    valid_spd[valid_spd > 1.5] = 0.0
    if len(valid_spd) > 12:
        valid_spd[:4] = 0.0
        valid_spd[-4:] = 0.0
    speeds = valid_spd
    peak_speed = float(np.max(speeds))
    t_peak_speed = int(np.argmax(speeds))

    # Parse demo t=0 scene!
    d0_rgb = rgb[0]
    d0_dep = depth[0] if depth is not None else None
    d0_ext = ext[0] if ext is not None else None
    d0_w = wrist[0] if wrist is not None else None
    d0_wd = wdepth[0] if wdepth is not None else None
    d0_we = wext[0] if wext is not None else None
    demo_scene = parse_scene(d0_rgb, d0_dep, d0_ext, d0_w, d0_wd, d0_we, K_front, K_wrist)

    dist_demo_ct = 0.20
    dir_demo_ct = np.array([1.0, 0.0])
    if demo_scene.cube_xy is not None and demo_scene.target_xy is not None:
        dv = demo_scene.target_xy - demo_scene.cube_xy
        dist_demo_ct = float(np.linalg.norm(dv))
        if dist_demo_ct > 1e-4:
            dir_demo_ct = dv / dist_demo_ct

    # Detect gripper close and reopen events (hysteresis on finger opening)
    t_close = None
    for t in range(1, T):
        if finger[t - 1] > 0.028 and finger[t] <= 0.028:
            # Verify stays closed
            w_end = min(T, t + 6)
            if float(np.median(finger[t:w_end])) < 0.030:
                t_close = t
                break
    if t_close is None:
        # Fallback: first step finger drops below 0.032
        below = np.where(finger < 0.032)[0]
        if len(below):
            t_close = int(below[0])

    t_open = None
    if t_close is not None:
        for t in range(t_close + 5, T):
            if finger[t - 1] < 0.030 and finger[t] >= 0.030:
                w_end = min(T, t + 5)
                if float(np.median(finger[t:w_end])) > 0.032:
                    t_open = t
                    break

    f_held = float(np.median(finger[t_close + 2 : min(T, t_close + 20)])) if t_close is not None else 0.04
    p_close = p[t_close] if t_close is not None else p[T // 3]
    z_close = float(p_close[2])
    max_pitch = float(np.max(np.abs(rpy[:, 1]))) if eef.shape[1] >= 6 else 0.0

    # Sample cube trajectory across ~18 evenly spaced frames after t_close (for lift/pull/push check)
    cube_max_z = demo_scene.cube_z_max
    first_move_dot = None
    if depth is not None and ext is not None and demo_scene.cube_xy is not None:
        start_t = t_close if t_close is not None else 0
        sample_ts = np.unique(np.linspace(start_t, T - 1, min(22, max(2, T - start_t)), dtype=int))
        prev_c = demo_scene.cube_xy.copy()
        for t in sample_ts:
            cxy, cz = _detect_demo_cube_pos(rgb[t], depth[t], ext[t], demo_scene.ramp, prev_xy=prev_c, allow_elevated=True, K_front=K_front)
            if cxy is not None:
                prev_c = cxy
                cube_max_z = max(cube_max_z, cz)
                if first_move_dot is None and np.linalg.norm(cxy - demo_scene.cube_xy) > 0.018:
                    v_tc = cxy - p[t, :2]
                    n_tc = float(np.linalg.norm(v_tc))
                    if n_tc > 0.03:
                        first_move_dot = float(np.dot(v_tc / n_tc, dir_demo_ct))

    # Build key frame indices (8 informative frames for VLM evidence sheet!)
    k_set = {0, T - 1}
    if t_close is not None:
        k_set.add(max(0, t_close - 2))
        k_set.add(min(T - 1, t_close + 6))
    if t_open is not None:
        k_set.add(max(0, t_open - 2))
        k_set.add(min(T - 1, t_open + 6))
    k_set.add(t_peak_speed)
    for frac in (0.35, 0.55, 0.75, 0.90):
        k_set.add(int(round(frac * (T - 1))))
    key_indices = sorted(k_set)
    if len(key_indices) > 8:
        pick = np.linspace(0, len(key_indices) - 1, 8, dtype=int)
        key_indices = [key_indices[i] for i in pick]

    reasons = []
    # ==================== ORIGINAL ROBOMME (3 ways) ====================
    if not exec_scene.is_plus and not demo_scene.is_plus:
        # 3 ways: grasp_putdown, peg_push, gripper_push
        d_cube = float(np.linalg.norm(p_close[:2] - demo_scene.cube_xy)) if demo_scene.cube_xy is not None else 9.9
        d_peg = min((float(np.linalg.norm(p_close[:2] - t.handle_xy)) for t in demo_scene.tools), default=9.9)
        reasons.append(f"orig: z_close={z_close:.3f} f_held={f_held:.4f} d_cube={d_cube:.3f} d_peg={d_peg:.3f} t_open={t_open}")
        if f_held < 0.005 and z_close > 0.05:
            # Closed empty gripper in mid-air -> gripper_push!
            return VideoAnalysis(method="gripper_push", confidence=0.95, margin_ok=True, reasons=reasons,
                                 dist_demo_ct=dist_demo_ct, grasp_z_demo=z_close, key_indices=key_indices)
        if f_held < 0.005 and d_cube > 0.055 and d_peg > 0.065:
            return VideoAnalysis(method="gripper_push", confidence=0.90, margin_ok=True, reasons=reasons,
                                 dist_demo_ct=dist_demo_ct, grasp_z_demo=z_close, key_indices=key_indices)
        if d_peg < d_cube and d_peg < 0.08:
            return VideoAnalysis(method="peg_push", confidence=0.95, margin_ok=True, reasons=reasons,
                                 dist_demo_ct=dist_demo_ct, grasp_z_demo=z_close, key_indices=key_indices)
        if d_cube < 0.07 and (f_held > 0.012 or cube_max_z > 0.075):
            return VideoAnalysis(method="grasp_putdown", confidence=0.95, margin_ok=True, reasons=reasons,
                                 dist_demo_ct=dist_demo_ct, grasp_z_demo=z_close, key_indices=key_indices)
        # Fallback on finger width & cube lift
        if cube_max_z > 0.08:
            return VideoAnalysis(method="grasp_putdown", confidence=0.80, margin_ok=True, reasons=reasons,
                                 dist_demo_ct=dist_demo_ct, grasp_z_demo=z_close, key_indices=key_indices)
        if f_held < 0.006:
            return VideoAnalysis(method="gripper_push", confidence=0.80, margin_ok=True, reasons=reasons,
                                 dist_demo_ct=dist_demo_ct, grasp_z_demo=z_close, key_indices=key_indices)
        return VideoAnalysis(method="peg_push", confidence=0.70, margin_ok=False, reasons=reasons + ["weak_orig_margin"],
                             dist_demo_ct=dist_demo_ct, grasp_z_demo=z_close, key_indices=key_indices)

    # ==================== ROBOMME-PLUS (5 methods: hook, poke, scoop, ball, cue) ====================
    scores = {m: 0.0 for m in ("hook", "poke", "scoop", "ball", "cue")}
    h_drop_demo, s_rel_demo, dz_rel_demo = None, None, 0.025
    v_demo_peak, stroke_len_demo = None, None
    load_pitch_demo, dump_pitch_demo = 0.14, 0.33

    # 1. Cue cues: elevated grasp (z > 0.075), high peak speed (> 0.42 m/s), near demo cue grip
    if z_close > 0.075:
        scores["cue"] += 4.0
        reasons.append(f"z_close={z_close:.3f}>0.075(+cue)")
    if peak_speed > 0.42:
        scores["cue"] += 3.0
        reasons.append(f"peak_v={peak_speed:.2f}>0.42(+cue)")
    if demo_scene.cue is not None and np.linalg.norm(p_close[:2] - demo_scene.cue.grip_xy) < 0.07:
        scores["cue"] += 3.5
        reasons.append("p_close_near_demo_cue(+cue)")
    if scores["cue"] > 3.0:
        v_demo_peak = peak_speed
        p_pre = p[max(0, t_peak_speed - 5), :2]
        p_post = p[min(T - 1, t_peak_speed + 8), :2]
        stroke_len_demo = float(np.linalg.norm(p_post - p_pre))

    # 2. Ball cues: gripper opens mid-video (t_open), near demo ball, release over demo ramp
    if t_open is not None and t_open < T - 10:
        scores["ball"] += 4.0
        reasons.append(f"t_open={t_open}(+ball)")
        p_open = p[t_open]
        if demo_scene.ramp is not None:
            s_rel_demo = float(np.dot(p_open[:2] - demo_scene.ramp.toe_xy, demo_scene.ramp.uphill))
            z_surf = demo_scene.ramp.z_at(p_open[:2])
            if 0.005 < z_surf < demo_scene.ramp.z_max + 0.03:
                h_drop_demo = float(z_surf)
                dz_rel_demo = float(np.clip(p_open[2] - z_surf, 0.018, 0.045))
                scores["ball"] += 2.0
    if demo_scene.ball is not None and np.linalg.norm(p_close[:2] - demo_scene.ball.xy) < 0.06:
        scores["ball"] += 3.5
        reasons.append("p_close_near_demo_ball(+ball)")
    if 0.017 <= f_held <= 0.034:
        scores["ball"] += 1.0

    # 3. Scoop cues: cube lifted off table (cube_max_z > 0.08), high dump pitch (> 0.22 rad), near demo scoop
    if cube_max_z > 0.085:
        scores["scoop"] += 3.5
        reasons.append(f"cube_max_z={cube_max_z:.3f}(+scoop)")
    if max_pitch > 0.22:
        scores["scoop"] += 3.5
        dump_pitch_demo = float(np.clip(max_pitch, 0.28, 0.38))
        reasons.append(f"max_pitch={max_pitch:.2f}(+scoop)")
    # Match p_close against demo handheld tools!
    closest_tool = None
    if demo_scene.tools:
        closest_tool = min(demo_scene.tools, key=lambda t: float(np.linalg.norm(p_close[:2] - t.handle_xy)))
        d_ctool = float(np.linalg.norm(p_close[:2] - closest_tool.handle_xy))
        if d_ctool < 0.07 and closest_tool.kind in scores:
            scores[closest_tool.kind] += 3.0
            reasons.append(f"p_close_near_demo_{closest_tool.kind}(d={d_ctool:.3f})")

    # 4. Hook vs Poke kinematic separation (tcp->cube vs cube->target dot product!)
    if first_move_dot is not None:
        reasons.append(f"first_move_dot={first_move_dot:+.2f}")
        if first_move_dot < -0.35:
            scores["hook"] += 4.0
        elif first_move_dot > 0.35:
            scores["poke"] += 4.0

    # Also check execution scene availability as weak consistency check (0.5 bonus if present)
    if exec_scene.cue is not None:
        scores["cue"] += 0.5
    if exec_scene.ball is not None and exec_scene.ramp is not None:
        scores["ball"] += 0.5
    for t in exec_scene.tools:
        if t.kind in scores:
            scores[t.kind] += 0.5

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    best_m, best_s = ranked[0]
    sec_m, sec_s = ranked[1]
    margin = best_s - sec_s
    margin_ok = (best_s >= 3.5) and (margin >= 2.0)
    conf = float(np.clip(margin / 5.0, 0.2, 0.99))
    reasons.append(f"scores={ {k: round(v,1) for k,v in ranked[:3]} }")

    return VideoAnalysis(
        method=best_m,
        confidence=conf,
        margin_ok=margin_ok,
        reasons=reasons,
        dist_demo_ct=dist_demo_ct,
        h_drop_demo=h_drop_demo,
        s_rel_demo=s_rel_demo,
        dz_rel_demo=dz_rel_demo,
        v_demo_peak=v_demo_peak,
        stroke_len_demo=stroke_len_demo,
        grasp_z_demo=z_close,
        load_pitch_demo=load_pitch_demo,
        dump_pitch_demo=dump_pitch_demo,
        key_indices=key_indices,
    )


def verify_with_vlm(ctx_or_dir, skill_dir: Path, demo_frames: dict,
                    reset_front_rgb, reset_front_ext, reset_wrist_rgb, reset_wrist_ext,
                    exec_scene: SceneState, candidates: list[CandidateItem],
                    va: VideoAnalysis, calls: list, log,
                    K_front=None, K_wrist=None,
                    effort: str = "high", timeout: int = 110, max_calls: int = 6) -> VideoAnalysis:
    """Proactive high-effort VLM verification of method and execution tool candidate binding.

    Calls the LLM broker (`COMPASS_LLM_BROKER`, inline images) with `effort='high'`, `timeout=110s`.
    Gracefully returns unchanged `va` if broker is unavailable (e.g. CloudML original RoboMME runs).
    """
    broker = os.environ.get("COMPASS_LLM_BROKER")
    if not broker:
        log("vlm verify skipped: COMPASS_LLM_BROKER not set")
        return va
    if len(calls) >= max_calls:
        log(f"vlm verify skipped: call budget ({max_calls}) reached")
        return va

    out_dir = Path(ctx_or_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sheet_path = out_dir / "mc_evidence_sheet.png"
    reset_path = out_dir / "mc_reset_annotated.png"
    summary_path = out_dir / "mc_summary.txt"

    sheet_img = render_video_sheet(demo_frames["rgb"], demo_frames.get("wrist"),
                                   va.key_indices, demo_frames.get("eef"), demo_frames.get("finger"))
    sheet_img.save(sheet_path)
    reset_img = render_annotated_reset(reset_front_rgb, reset_front_ext, reset_wrist_rgb, reset_wrist_ext,
                                       exec_scene, candidates, K_front, K_wrist, scale=2)
    reset_img.save(reset_path)

    cand_lines = [f"  #{c.cid}: {c.desc}" for c in candidates] or ["  (no tool/ball/cue candidates detected)"]
    summary = (
        f"Execution scene depth-geometry summary (verify independently from images; labels may be wrong):\n"
        f"  cube C: {np.round(exec_scene.cube_xy, 3).tolist() if exec_scene.cube_xy is not None else 'MISSING'}\n"
        f"  target T: {np.round(exec_scene.target_xy, 3).tolist() if exec_scene.target_xy is not None else 'MISSING'}\n"
        f"  ramp: {'present (grade=%.1f deg, L=%.2fm)' % (exec_scene.ramp.grade_deg, exec_scene.ramp.length_xy) if exec_scene.ramp else 'absent'}\n"
        f"  candidates:\n" + "\n".join(cand_lines) + "\n"
        f"  video kinematic telemetry: z_close={va.grasp_z_demo:.3f}m, v_peak={va.v_demo_peak or 0:.2f}m/s\n"
    )
    summary_path.write_text(summary)

    prompt = (skill_dir / "compile_prompt.md").read_text() + "\n\n" + summary
    schema_path = skill_dir / "compiled.schema.json"
    images = [sheet_path, reset_path]
    model = os.environ.get("COMPILE_MODEL", "gpt-6.1-sol")

    import compile_codex
    t0 = time.time()
    ans = None
    usage = {}
    try:
        # Always send inline images on mibot / sandbox!
        prev_inline = os.environ.get("COMPASS_LLM_BROKER_INLINE")
        os.environ["COMPASS_LLM_BROKER_INLINE"] = "1"
        try:
            stdout, stderr, rc, output = compile_codex.broker_call(
                broker, prompt, images, schema_path, model, effort, timeout,
                f"mc.verify.{len(calls)+1}"
            )
        finally:
            if prev_inline is None:
                os.environ.pop("COMPASS_LLM_BROKER_INLINE", None)
            else:
                os.environ["COMPASS_LLM_BROKER_INLINE"] = prev_inline
        if output:
            ans = json.loads(output)
        usage = {"wall_s": round(time.time() - t0, 1), "model": model, "effort": effort, "rc": rc}
    except Exception as exc:  # noqa: BLE001
        ans = {"error": repr(exc)}
        usage = {"wall_s": round(time.time() - t0, 1), "model": model, "effort": effort}

    calls.append({"kind": "mc_verify", "wall_s": usage["wall_s"], "answer": ans, "usage": usage})
    log(f"vlm mc_verify ({effort}, {usage['wall_s']}s): {json.dumps(ans)[:350]}")

    if isinstance(ans, dict) and "method" in ans and "error" not in ans:
        va.vlm_used = True
        va.vlm_result = ans
        vlm_m = ans["method"]
        vlm_cid = ans.get("tool_candidate_id")
        valid_cids = {c.cid for c in candidates}
        if vlm_cid not in valid_cids:
            vlm_cid = None

        # Cross-check VLM vs kinematics!
        if vlm_m == va.method:
            va.confidence = max(va.confidence, 0.98)
            va.selected_candidate_id = vlm_cid
            va.reasons.append(f"vlm_confirmed({vlm_m}, cid={vlm_cid})")
        else:
            # Disagreement! Trust high-confidence VLM when kinematics were uncertain OR when VLM specifically fixes
            # hook/poke/scoop tool visual distinction!
            va.reasons.append(f"vlm_disagree(kin={va.method}, vlm={vlm_m}, vlm_conf={ans.get('confidence')}, cid={vlm_cid})")
            if ans.get("confidence") == "high" and (not va.margin_ok or {vlm_m, va.method} <= {"hook", "poke", "scoop"}):
                va.method = vlm_m
                va.selected_candidate_id = vlm_cid
                va.confidence = 0.90
            elif not va.margin_ok:
                va.method = vlm_m
                va.selected_candidate_id = vlm_cid
                va.confidence = 0.80
        # Even if method agreed, if VLM identified a specific tool candidate matching the method, trust VLM's handle ID!
        if vlm_cid is not None and va.selected_candidate_id is None:
            va.selected_candidate_id = vlm_cid
    return va
