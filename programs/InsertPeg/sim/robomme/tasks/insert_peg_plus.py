"""Compass2 fine skill for RoboMME / RoboMME-Plus InsertPeg."""
from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation as R

from field import Bump, Stage, Workspace, correction_path
from tasks import answer_sheet as asr
from tasks import evidence_check as ec
from tasks import plus_geo as pg
from tasks import plus_retry as pr
from tasks.premises import BROKEN, OK, UNKNOWN, Check, Premise, PremiseMonitor, Resolution
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="InsertPeg",
    build_plus="tasks.insert_peg_plus:build_plus",
    skill="insert_peg",
    injector="tools.insert_peg.inject:make",
    opts={"max_model_calls": 4, "reserve_steps": 160},
)

ROBOT_BASE_X = -0.615

# Fine spiral offsets (lateral_m, z_m, dyaw_deg) pivoted at hole mouth for tight-clearance Plus holes
_INSERT_SEARCH = [
    (0.0, 0.0, 0.0),
    (0.0012, 0.0, 0.0),
    (-0.0012, 0.0, 0.0),
    (0.0, 0.0012, 0.0),
    (0.0, -0.0012, 0.0),
    (0.0025, 0.0, 0.0),
    (-0.0025, 0.0, 0.0),
    (0.0, 0.0025, 0.0),
    (0.0, -0.0025, 0.0),
    (0.0, 0.0, -3.0),
    (0.0, 0.0, 3.0),
    (0.0, 0.0, -4.5),
    (0.0, 0.0, 4.5),
    (0.0, 0.0045, 0.0),
    (0.0045, 0.0, 0.0),
    (-0.0045, 0.0, 0.0),
    (0.002, 0.002, 0.0),
    (-0.002, 0.002, 0.0),
    (0.002, -0.002, 0.0),
    (-0.002, -0.002, 0.0),
    (0.0, -0.0045, 0.0),
    (0.006, 0.0, 0.0),
    (-0.006, 0.0, 0.0),
    (0.008, 0.0, 0.0),
    (-0.008, 0.0, 0.0),
    (0.0, 0.006, 0.0),
    (0.0, 0.0, -6.5),
    (0.0, 0.0, 6.5),
]


def _unit2(v: np.ndarray, fallback=(0.0, 1.0)) -> np.ndarray:
    v = np.asarray(v, dtype=float)[:2]
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-6 else np.asarray(fallback, dtype=float)


def _angle_diff_pi(a: float, b: float) -> float:
    d = abs((a - b) % math.pi)
    return min(d, math.pi - d)


def _quat_from_topdown_yaw(yaw: float) -> np.ndarray:
    """Base-frame wxyz quaternion for top-down panda_hand_tcp aligned to world `yaw`."""
    return np.array([0.0, math.cos(0.5 * yaw), math.sin(0.5 * yaw), 0.0], dtype=float)


def _tcp_x_axis(rpy: np.ndarray) -> np.ndarray:
    """World XY projection of TCP's local +X axis from measured euler rpy."""
    rot = R.from_euler("xyz", np.asarray(rpy, dtype=float)[:3]).as_matrix()
    return _unit2(rot[:2, 0])


def _adjust_grasp_for_box(grasp_xy: np.ndarray, other_end_xy: np.ndarray, box_xy: np.ndarray, peg_len: float) -> np.ndarray:
    """Slide grasp_xy slightly toward peg center when within 0.132m of the tall box so panda_hand clears it."""
    gxy = np.asarray(grasp_xy, dtype=float).copy()
    if float(np.linalg.norm(gxy - box_xy)) >= 0.132:
        return gxy
    center = 0.5 * (gxy + np.asarray(other_end_xy, dtype=float))
    toward_mid = _unit2(center - gxy)
    half_span = max(0.02, 0.5 * float(np.linalg.norm(np.asarray(other_end_xy) - gxy)))
    max_shift = min(0.022, max(0.0, half_span - 0.14 * max(peg_len, 0.09)))
    best = gxy
    for step_m in (0.006, 0.012, 0.018, 0.022):
        if step_m > max_shift + 1e-6:
            break
        cand = gxy + step_m * toward_mid
        if float(np.linalg.norm(cand - box_xy)) > float(np.linalg.norm(best - box_xy)):
            best = cand
        if float(np.linalg.norm(best - box_xy)) >= 0.132:
            break
    return best


def _sample_rgb_at_xy(rgb: np.ndarray, extrinsic: np.ndarray, xy: np.ndarray, z: float = 0.015, r_px: int = 4) -> np.ndarray:
    """Sample median RGB in a small patch around world (x, y, z) projected into front image."""
    uv = pg.project(np.array([[xy[0], xy[1], z]], dtype=float), extrinsic)[0]
    u, v = int(round(uv[0])), int(round(uv[1]))
    h, w = rgb.shape[:2]
    u0, u1 = max(0, u - r_px), min(w, u + r_px + 1)
    v0, v1 = max(0, v - r_px), min(h, v + r_px + 1)
    if u1 <= u0 or v1 <= v0:
        return np.array([128.0, 128.0, 128.0])
    patch = rgb[v0:v1, u0:u1].reshape(-1, 3).astype(float)
    return np.median(patch, axis=0)


def _bbox_for_world_xy(extrinsic: np.ndarray, xy: np.ndarray, z: float = 0.02, half_px: int = 12) -> list[int]:
    uv = pg.project(np.array([[xy[0], xy[1], z]], dtype=float), extrinsic)[0]
    u, v = int(round(uv[0])), int(round(uv[1]))
    return [max(0, u - half_px), max(0, v - half_px), min(255, u + half_px), min(255, v + half_px)]


def _split_box_and_pegs(objs):
    """Separate the box-with-hole from the pegs using geometry only (height & footprint)."""
    if not objs:
        return None, []
    tops = sorted(o.top for o in objs)
    med_top = float(np.median(tops))
    box_cands = [o for o in objs if o.top > max(0.045, 1.6 * med_top)]
    if not box_cands:
        box = max(objs, key=lambda o: o.area * max(o.top, 0.01))
    else:
        box = max(box_cands, key=lambda o: o.area * o.top)
    pegs = [o for o in objs if o is not box and float(o.top) < max(0.045, 0.65 * float(box.top))]
    return box, pegs


def _world_and_z(fr: pg.Frame):
    """Backproject frame depth to world XYZ and compute height above the fitted table plane."""
    world = pg.backproject(fr.depth, fr.extrinsic, fr.K)
    valid = np.isfinite(world[..., 2])
    plane, _, _ = pg.fit_table(world, valid)
    z = world[..., 2] - (plane[0] * world[..., 0] + plane[1] * world[..., 1] + plane[2])
    return world, z


def _split_merged_pegs(pegs, ext=None, fr_f=None):
    """Split two touching pegs that depth segmentation merged into one large/wide blob."""
    out = []
    world_f = None
    z_f = None
    for p in pegs:
        is_merged = float(p.length) > 0.140 or float(p.width) > 0.048 or float(p.area) > 0.0038
        if not is_merged:
            out.append(p)
            continue
        split_done = False
        if fr_f is not None:
            try:
                if world_f is None:
                    world_f, z_f = _world_and_z(fr_f)
                pxy = np.asarray(p.xy, dtype=float)
                dxy = np.linalg.norm(world_f[..., :2] - pxy, axis=-1)
                mask = np.isfinite(z_f) & (dxy < 0.13) & (z_f > 0.006) & (z_f < 0.045)
                pts = world_f[mask, :2]
                if len(pts) >= 40:
                    d_maj = np.array([math.cos(float(p.yaw)), math.sin(float(p.yaw))], dtype=float)
                    seed_off = 0.03 * d_maj if float(p.length) > 0.135 else 0.03 * np.array([-d_maj[1], d_maj[0]])
                    c1, c2 = pxy + seed_off, pxy - seed_off
                    for _ in range(10):
                        assign = np.linalg.norm(pts - c1, axis=1) <= np.linalg.norm(pts - c2, axis=1)
                        if assign.any():
                            c1 = pts[assign].mean(axis=0)
                        if (~assign).any():
                            c2 = pts[~assign].mean(axis=0)
                    for idx, m_sub in enumerate((assign, ~assign), start=1):
                        sub = pts[m_sub]
                        if len(sub) < 15:
                            continue
                        sc_xy = sub.mean(axis=0)
                        cov = np.cov((sub - sc_xy).T)
                        vals, vecs = np.linalg.eigh(cov)
                        maj = vecs[:, int(np.argmax(vals))]
                        syaw = float(math.atan2(maj[1], maj[0]))
                        proj = (sub - sc_xy) @ maj
                        slen = float(np.clip(proj.max() - proj.min(), 0.075, 0.13))
                        sub_id = int(p.id) * 100 + idx
                        bbox = _bbox_for_world_xy(ext, sc_xy, float(p.top) * 0.5, 14) if ext is not None else p.bbox
                        out.append(
                            SimpleNamespace(
                                id=sub_id, xy=sc_xy, top=p.top, area=0.5 * float(p.area),
                                length=slen, width=min(float(p.width), 0.034), yaw=syaw,
                                shape="elongated", kind=p.kind, bbox=bbox,
                                n_cells=max(1, int(getattr(p, "n_cells", 100) // 2)),
                                pixel=getattr(p, "pixel", [128, 128]),
                                n_pixels=max(1, int(getattr(p, "n_pixels", 100) // 2)),
                                colour=p.colour, cam=p.cam, extra=getattr(p, "extra", {}),
                            )
                        )
                    split_done = len(out) >= 2
            except Exception:
                split_done = False
        if not split_done:
            d = np.array([math.cos(float(p.yaw)), math.sin(float(p.yaw))], dtype=float)
            shift = 0.25 * min(float(p.length), 0.16) * d
            half_len = float(np.clip(0.5 * float(p.length), 0.08, 0.12))
            for sgn, sub_id in ((1.0, int(p.id) * 100 + 1), (-1.0, int(p.id) * 100 + 2)):
                c = np.asarray(p.xy, dtype=float) + sgn * shift
                bbox = _bbox_for_world_xy(ext, c, float(p.top) * 0.5, 14) if ext is not None else p.bbox
                out.append(
                    SimpleNamespace(
                        id=sub_id, xy=c, top=p.top, area=0.5 * float(p.area),
                        length=half_len, width=min(float(p.width), 0.034), yaw=p.yaw,
                        shape="elongated", kind=p.kind, bbox=bbox,
                        n_cells=max(1, int(getattr(p, "n_cells", 100) // 2)),
                        pixel=getattr(p, "pixel", [128, 128]),
                        n_pixels=max(1, int(getattr(p, "n_pixels", 100) // 2)),
                        colour=p.colour, cam=p.cam, extra=getattr(p, "extra", {}),
                    )
                )
    return out


def _dedup_pegs(objs, ext=None, fr_f=None):
    """Merge duplicate front/wrist detections and split merged touching pegs."""
    box, pegs = _split_box_and_pegs(objs)
    if box is None:
        return objs
    pegs = _split_merged_pegs(pegs, ext=ext, fr_f=fr_f)
    kept = []
    for p in sorted(pegs, key=lambda o: -float(o.length)):
        if any(float(np.linalg.norm(np.asarray(p.xy) - np.asarray(k.xy))) < 0.055 for k in kept):
            continue
        kept.append(p)
    return [box] + kept


def _detect_scene(rgb, depth, ext, q, eef, finger, wrist_rgb=None, wrist_depth=None, wrist_ext=None, wrist_K=None, step=0):
    """Detect scene objects using both front and wrist views when wrist depth is available."""
    fr_f = pg.Frame(rgb=rgb, depth=depth, extrinsic=ext, q=q, eef=eef, finger=finger, cam="front", step=step)
    if wrist_rgb is not None and wrist_depth is not None and wrist_ext is not None:
        fr_w = pg.Frame(rgb=wrist_rgb, depth=wrist_depth, extrinsic=wrist_ext, K=wrist_K, q=q, eef=eef, finger=finger, cam="wrist", step=step)
        sc = pg.detect_views([fr_f, fr_w])
        if sc.objects:
            sc.objects = _dedup_pegs(sc.objects, ext=ext, fr_f=fr_f)
            return sc, fr_f
    sc = pg.detect(fr_f)
    sc.objects = _dedup_pegs(sc.objects, ext=ext, fr_f=fr_f)
    return sc, fr_f


def _peg_from_points(pts_xy: np.ndarray, ref_ob, ext=None, width: float = 0.028):
    """Build a SimpleNamespace peg object from filtered 2D points around a single peg."""
    c = pts_xy.mean(axis=0)
    cov = np.cov((pts_xy - c).T)
    vals, vecs = np.linalg.eigh(cov)
    maj = vecs[:, int(np.argmax(vals))]
    yaw = float(math.atan2(maj[1], maj[0]))
    proj = (pts_xy - c) @ maj
    plen = float(np.clip(proj.max() - proj.min(), 0.075, 0.125))
    bbox = _bbox_for_world_xy(ext, c, float(ref_ob.top) * 0.5, 14) if ext is not None else ref_ob.bbox
    return SimpleNamespace(
        id=ref_ob.id, xy=c, top=ref_ob.top, area=ref_ob.area,
        length=plen, width=width, yaw=yaw, shape="elongated",
        kind=ref_ob.kind, bbox=bbox,
        n_cells=getattr(ref_ob, "n_cells", 100), pixel=getattr(ref_ob, "pixel", [128, 128]),
        n_pixels=getattr(ref_ob, "n_pixels", 100), colour=ref_ob.colour,
        cam=ref_ob.cam, extra=getattr(ref_ob, "extra", {}),
    )


def _refine_box_top(fr: pg.Frame, box) -> tuple[np.ndarray, float, float]:
    """Refine box XY, yaw, and top height from top-face depth pixels only (removes side-wall perspective bias)."""
    try:
        world, z = _world_and_z(fr)
        xy_box = np.asarray(box.xy, dtype=float)
        dxy = np.linalg.norm(world[..., :2] - xy_box, axis=-1)
        r_max = 0.65 * max(float(box.length), float(box.width), 0.10)
        mask = np.isfinite(z) & (dxy < r_max) & (z > float(box.top) - 0.016) & (z < float(box.top) + 0.015)
        if int(mask.sum()) >= 20:
            pts = world[mask]
            top_z = float(np.percentile(z[mask], 85))
            flat = np.abs(z[mask] - top_z) < 0.008
            if int(flat.sum()) >= 15:
                pts = pts[flat]
            c_xy = 0.5 * (np.percentile(pts[:, :2], 3, axis=0) + np.percentile(pts[:, :2], 97, axis=0))
            cov = np.cov((pts[:, :2] - pts[:, :2].mean(axis=0)).T)
            vals, vecs = np.linalg.eigh(cov)
            major = vecs[:, int(np.argmax(vals))]
            yaw = float(math.atan2(major[1], major[0]))
            return c_xy, yaw, top_z
    except Exception:
        pass
    return np.asarray(box.xy, dtype=float), float(box.yaw), float(box.top)


def _peg_effective_ends(ob, box_xy: np.ndarray, full_len: float, frac: float = 0.27) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reconstruct full centre and both ends if a peg was partially occluded by the box."""
    c = np.asarray(ob.xy, dtype=float)[:2]
    d = np.array([math.cos(ob.yaw), math.sin(ob.yaw)], dtype=float)
    L = float(ob.length)
    if full_len > 0.08 and L < 0.82 * full_len:
        to_box = np.asarray(box_xy, dtype=float)[:2] - c
        sign = 1.0 if float(np.dot(to_box, d)) >= 0 else -1.0
        c = c + sign * 0.5 * (full_len - L) * d
        L = full_len
    offset = frac * max(L, 0.06)
    return c, c + offset * d, c - offset * d


def _analyze_demo(ctx, log):
    """Extract target peg, grasped end, and box insertion side from conditioning video + reset using evidence + AnswerSheet."""
    demo_npz = ctx.dump / "demo.npz"
    reset = ctx.reset
    video_len = ctx.video_len

    data = np.load(demo_npz)
    rgbs = data["rgb"]
    depths = data["depth"]
    eefs = data["eef"]
    grippers = data["gripper"][:, 0]
    joints = data["joints"] if "joints" in data else None
    nv = min(int(video_len), len(rgbs) - 1) if video_len else max(1, len(rgbs) - 1)
    while nv > 10 and (
        not np.isfinite(eefs[nv - 1, 2])
        or float(eefs[nv - 1, 2]) > 0.35
        or (float(grippers[nv - 1]) > 0.032 and float(eefs[nv - 1, 2]) > 0.25)
    ):
        nv -= 1
    ext = np.asarray(reset["extrinsic"], dtype=float)
    q0 = np.asarray(reset.get("joints") if reset.get("joints") is not None else np.zeros(7), dtype=float)

    # Multi-frame early video detection (avoid single-frame arm occlusion)
    early_idx = [t for t in (0, 2, 5, 10) if t < nv]
    best_v0 = None
    v0_counts = []
    for t in early_idx:
        qt = np.asarray(joints[t], dtype=float) if joints is not None else q0
        ft = float(grippers[t]) if np.isfinite(grippers[t]) else 0.04
        sc_t, fr_t = _detect_scene(rgbs[t], depths[t], ext, qt, eefs[t], ft, step=t)
        bx_t, pg_t = _split_box_and_pegs(sc_t.objects)
        v0_counts.append(len(pg_t))
        score = (1 if bx_t is not None else 0) * 100 + len(pg_t) * 10 + (min((p.length for p in pg_t), default=0.0) * 10)
        if best_v0 is None or score > best_v0[0]:
            best_v0 = (score, t, sc_t, fr_t, bx_t, pg_t)
    _, t_v0, sc_v0, fr_v0, box_v0, pegs_v0 = best_v0

    sc_e0, fr_e0 = _detect_scene(
        reset["rgb"],
        reset["depth"],
        ext,
        q0,
        reset.get("eef"),
        float(reset.get("finger") or 0.04),
        wrist_rgb=reset.get("wrist"),
        wrist_depth=reset.get("wrist_depth"),
        wrist_ext=reset.get("wrist_extrinsic"),
        wrist_K=reset.get("wrist_intrinsics"),
        step=0,
    )
    box_e0, pegs_e0 = _split_box_and_pegs(sc_e0.objects)
    if box_v0 is None or not pegs_v0 or box_e0 is None or not pegs_e0:
        raise RuntimeError(f"scene detect incomplete: v0=({box_v0 is not None},{len(pegs_v0)}), e0=({box_e0 is not None},{len(pegs_e0)})")

    box_v0_xy, box_v0_yaw, box_v0_top = _refine_box_top(fr_v0, box_v0)
    box_e0_xy, box_e0_yaw, box_e0_top = _refine_box_top(fr_e0, box_e0)
    normal_lens = [o.length for o in pegs_v0 + pegs_e0 if 0.075 <= float(o.length) <= 0.145]
    full_peg_len = float(np.clip(np.median(normal_lens) if normal_lens else 0.108, 0.09, 0.125))

    # Grasp frame in video
    valid_g = np.isfinite(grippers[:nv])
    t_grasp = None
    if valid_g.any():
        gev = asr.gripper_events(grippers[:nv], closed=0.028, min_len=2)
        grasp_evs = [t for t, kind in gev if kind == "grasp"]
        if grasp_evs:
            t_grasp = int(grasp_evs[0])
        else:
            closed = np.where(grippers[:nv] < 0.026)[0]
            if len(closed):
                t_grasp = int(closed[0])
    if t_grasp is None:
        t_grasp = int(np.nanargmin(eefs[:nv, 2]))
    grasp_eef_xy = np.asarray(eefs[t_grasp, :2], dtype=float)

    peak_t = int(np.argmax(eefs[t_grasp:nv, 2])) + t_grasp

    def _peg_dist(ob):
        ref = grasp_eef_xy if float(np.linalg.norm(grasp_eef_xy - np.asarray(ob.xy, dtype=float))) > 0.45 * float(ob.length) else box_v0_xy
        c, e1, e2 = _peg_effective_ends(ob, ref, full_peg_len)
        return min(
            float(np.linalg.norm(c - grasp_eef_xy)),
            float(np.linalg.norm(e1 - grasp_eef_xy)),
            float(np.linalg.norm(e2 - grasp_eef_xy)),
        )

    close_v0 = [p for p in pegs_v0 if _peg_dist(p) < 0.065]
    ptsp_bg = None
    if len(close_v0) >= 2 or any(int(p.id) >= 100 for p in pegs_v0):
        try:
            from scipy.spatial import cKDTree
            qt_pk = np.asarray(joints[peak_t], dtype=float) if joints is not None else q0
            fr_pk = pg.Frame(rgb=rgbs[peak_t], depth=depths[peak_t], extrinsic=ext, q=qt_pk, eef=eefs[peak_t], finger=float(grippers[peak_t]), cam="front", step=peak_t)
            w_pk, z_pk = _world_and_z(fr_pk)
            w_v0, z_v0 = _world_and_z(fr_v0)
            m0 = np.isfinite(z_v0) & (np.linalg.norm(w_v0[..., :2] - grasp_eef_xy, axis=-1) < 0.13) & (z_v0 > 0.006) & (z_v0 < 0.040)
            mp = np.isfinite(z_pk) & (np.linalg.norm(w_pk[..., :2] - grasp_eef_xy, axis=-1) < 0.13) & (z_pk > 0.006) & (z_pk < 0.040)
            pts0, ptsp = w_v0[m0, :2], w_pk[mp, :2]
            if len(pts0) >= 40 and len(ptsp) >= 30:
                dists, _ = cKDTree(ptsp).query(pts0)
                lifted = pts0[dists > 0.014]
                if len(lifted) >= 25:
                    ptsp_bg = ptsp
                    v_best = min(pegs_v0, key=_peg_dist)
                    lifted_ob = _peg_from_points(lifted, v_best, ext=ext)
                    lc = np.asarray(lifted_ob.xy, dtype=float)
                    pegs_v0 = [lifted_ob] + [p for p in pegs_v0 if float(np.linalg.norm(np.asarray(p.xy) - lc)) > 0.045]
        except Exception:
            pass
    if len(close_v0) >= 2 and ptsp_bg is None:
        try:
            qt_pk = np.asarray(joints[peak_t], dtype=float) if joints is not None else q0
            fr_pk = pg.Frame(rgb=rgbs[peak_t], depth=depths[peak_t], extrinsic=ext, q=qt_pk, eef=eefs[peak_t], finger=float(grippers[peak_t]), cam="front", step=peak_t)
            w_pk, z_pk = _world_and_z(fr_pk)
            def _remain_px(ob):
                dxy = np.linalg.norm(w_pk[..., :2] - np.asarray(ob.xy, dtype=float), axis=-1)
                return int((np.isfinite(z_pk) & (dxy < 0.035) & (z_pk > 0.008) & (z_pk < 0.035)).sum())
            vid_peg = min(close_v0, key=lambda p: (_remain_px(p), _peg_dist(p)))
        except Exception:
            vid_peg = min(pegs_v0, key=_peg_dist)
    else:
        vid_peg = min(pegs_v0, key=_peg_dist)
    if ptsp_bg is not None and any(int(p.id) >= 100 for p in pegs_e0):
        try:
            from scipy.spatial import cKDTree
            w_e0, z_e0 = _world_and_z(fr_e0)
            me = np.isfinite(z_e0) & (np.linalg.norm(w_e0[..., :2] - grasp_eef_xy, axis=-1) < 0.13) & (z_e0 > 0.006) & (z_e0 < 0.040)
            pts_e0 = w_e0[me, :2]
            if len(pts_e0) >= 40:
                d_bg, _ = cKDTree(ptsp_bg).query(pts_e0)
                if int((d_bg <= 0.014).sum()) >= 0.55 * len(ptsp_bg):
                    lifted_e0 = pts_e0[d_bg > 0.014]
                    if len(lifted_e0) >= 25:
                        ref_ob = min(pegs_e0, key=lambda p: float(np.linalg.norm(np.asarray(p.xy) - lifted_e0.mean(axis=0))))
                        lifted_e0_ob = _peg_from_points(lifted_e0, ref_ob, ext=ext)
                        ec_l = np.asarray(lifted_e0_ob.xy, dtype=float)
                        pegs_e0 = [lifted_e0_ob] + [p for p in pegs_e0 if p is not ref_ob and float(np.linalg.norm(np.asarray(p.xy) - ec_l)) > 0.045]
        except Exception:
            pass
    vid_ref = grasp_eef_xy if float(np.linalg.norm(grasp_eef_xy - np.asarray(vid_peg.xy, dtype=float))) > 0.45 * float(vid_peg.length) else box_v0_xy
    vc, e_plus, e_minus = _peg_effective_ends(vid_peg, vid_ref, full_peg_len)
    if np.linalg.norm(e_plus - grasp_eef_xy) <= np.linalg.norm(e_minus - grasp_eef_xy):
        v_grasp_xy, v_free_xy = e_plus, e_minus
    else:
        v_grasp_xy, v_free_xy = e_minus, e_plus

    v_grasp_vec = _unit2(v_grasp_xy - vc)
    grasp_frac = float(np.clip(abs(float(np.dot(grasp_eef_xy - vc, v_grasp_vec))) / max(full_peg_len, 0.08), 0.31, 0.36))
    v_grasp_sample = grasp_eef_xy if float(np.linalg.norm(grasp_eef_xy - v_grasp_xy)) < 0.025 else v_grasp_xy
    v_grasp_rgb = _sample_rgb_at_xy(rgbs[t_v0], ext, v_grasp_sample, z=vid_peg.top * 0.5)
    v_free_rgb = _sample_rgb_at_xy(rgbs[t_v0], ext, v_free_xy, z=vid_peg.top * 0.5)

    # Evidence checks + FallbackLadder for target peg matching in E0
    sheet = asr.AnswerSheet(
        effort="low",
        max_calls=int(ctx.opts.get("max_model_calls", 4)),
        max_seconds=320,
        timeout=150,
        retries=0,
        cache_dir=ctx.out / "looks",
        log=log,
    )
    ladder = pr.FallbackLadder(log=log)

    peg_scores = {p.id: 1.0 / (float(np.linalg.norm(np.asarray(p.xy) - vc)) + 0.005) for p in pegs_e0}
    nearest_peg = max(pegs_e0, key=lambda p: peg_scores[p.id])
    peg_shift = float(np.linalg.norm(np.asarray(nearest_peg.xy) - vc))
    peg_moved = peg_shift > 0.035

    ev_peg = ec.Evidence(
        nearest_peg.id,
        ec.count_plausible(len(pegs_e0), expected=len(pegs_v0), tol=0, what="peg count"),
        ec.sizes_consistent([p.length for p in pegs_e0], rel_tol=0.38, what="peg lengths"),
        ec.unambiguous(peg_scores, margin=0.20, what="peg position match"),
        (not peg_moved, [f"nearest peg shifted {peg_shift*100:.1f} cm since video"]),
    )

    t_pre_g = max(0, t_grasp - 6)
    key_frames_peg = [
        ("start of video (all pegs visible)", rgbs[t_v0]),
        ("just before grasp in video", rgbs[t_pre_g]),
        ("at grasp in video", rgbs[t_grasp]),
    ]
    # Re-number pegs_e0 cleanly for display in AnswerSheet
    peg_by_id = {p.id: p for p in pegs_e0}

    def _ask_peg():
        return sheet.ask(
            "Which numbered peg on the table is the SAME peg that the robot grasped in the video?",
            candidates=pegs_e0,
            current=reset["rgb"],
            keys=[key_frames_peg[0], key_frames_peg[2]],
            hint=f"nearest to video grasp is {nearest_peg.id} (shift {peg_shift*100:.1f} cm)",
            mark_keys=not peg_moved,
            n_answers=1,
            blends=1,
            crops=1,
            tag="target_peg",
        )

    d_peg = ladder.decide(
        "target_peg",
        needs_memory=True,
        evidence=ev_peg,
        ask=_ask_peg,
        heuristic=lambda: nearest_peg.id,
        heuristic_keeps_memory=True,
        memory_guess=nearest_peg.id,
    )
    chosen_id = d_peg.value[0] if isinstance(d_peg.value, list) and d_peg.value else d_peg.value
    exec_peg = peg_by_id.get(chosen_id, nearest_peg)

    # Match grasped end on exec_peg (geometry if unmoved/unrotated, else color + AnswerSheet if ambiguous)
    ec_xy, ee1, ee2 = _peg_effective_ends(exec_peg, box_e0_xy, full_peg_len, frac=grasp_frac)
    geom_s1 = float(np.dot(_unit2(ee1 - ec_xy), v_grasp_vec))
    geom_s2 = float(np.dot(_unit2(ee2 - ec_xy), v_grasp_vec))
    c1 = _sample_rgb_at_xy(reset["rgb"], ext, ee1, z=exec_peg.top * 0.5)
    c2 = _sample_rgb_at_xy(reset["rgb"], ext, ee2, z=exec_peg.top * 0.5)
    col_d1 = float(np.linalg.norm(c1 - v_grasp_rgb) + np.linalg.norm(c2 - v_free_rgb))
    col_d2 = float(np.linalg.norm(c2 - v_grasp_rgb) + np.linalg.norm(c1 - v_free_rgb))

    moved_exec = float(np.linalg.norm(ec_xy - vc)) > 0.035
    rot_exec = _angle_diff_pi(float(exec_peg.yaw), float(vid_peg.yaw)) > math.radians(30)
    col_margin = abs(col_d1 - col_d2) / (col_d1 + col_d2 + 1.0)
    heur_e1 = (col_d1 <= col_d2) if (moved_exec or rot_exec) else (geom_s1 >= geom_s2)

    ev_end = ec.Evidence(
        1 if heur_e1 else 2,
        ((not moved_exec and not rot_exec) or col_margin > 0.10, [f"peg moved/rotated with low colour margin ({col_margin:.2f})"]),
    )

    def _ask_end():
        end_cands = [
            {"id": 1, "bbox": _bbox_for_world_xy(ext, ee1, exec_peg.top * 0.5, 10), "xy": ee1.round(3).tolist(), "rgb": c1.round(0).tolist()},
            {"id": 2, "bbox": _bbox_for_world_xy(ext, ee2, exec_peg.top * 0.5, 10), "xy": ee2.round(3).tolist(), "rgb": c2.round(0).tolist()},
        ]
        return sheet.ask(
            "Which numbered end of the target peg (1 or 2) matches the end that the robot grasped in the video?",
            candidates=end_cands,
            current=reset["rgb"],
            keys=[("at grasp in video", rgbs[t_grasp]), ("after lifting peg", rgbs[min(nv - 1, t_grasp + 35)])],
            hint=f"colour/geometry guess: {1 if heur_e1 else 2}",
            mark_keys=False,
            n_answers=1,
            blends=1,
            crops=1,
            tag="grasp_end",
        )

    d_end = ladder.decide(
        "grasp_end",
        needs_memory=True,
        evidence=ev_end,
        ask=_ask_end,
        heuristic=lambda: 1 if heur_e1 else 2,
        heuristic_keeps_memory=True,
        memory_guess=1 if heur_e1 else 2,
    )
    end_choice = d_end.value[0] if isinstance(d_end.value, list) and d_end.value else d_end.value
    pick_e1 = (int(end_choice) == 1)

    grasp_xy = ee1 if pick_e1 else ee2
    other_end_xy = ee2 if pick_e1 else ee1
    if not moved_exec and float(exec_peg.length) < 0.82 * full_peg_len and float(np.linalg.norm(grasp_eef_xy - grasp_xy)) < 0.03:
        grasp_xy = grasp_eef_xy.copy()
    grasp_xy = _adjust_grasp_for_box(grasp_xy, other_end_xy, box_e0_xy, full_peg_len)

    # Insertion direction from final continuous horizontal plunge in video + box orientation check
    z_after = eefs[peak_t:nv, 2]
    g_after = grippers[peak_t:nv]
    g_hold = float(np.nanmedian(grippers[min(nv - 1, t_grasp + 3) : max(t_grasp + 4, peak_t)]))
    if np.isfinite(g_hold) and g_hold >= 0.005:
        tight_held = np.abs(g_after - g_hold) <= 0.00025
        loose_held = (g_after >= 0.70 * g_hold) & (g_after <= g_hold + 0.0012)
    else:
        tight_held = loose_held = np.ones_like(z_after, dtype=bool)
    d_box = np.linalg.norm(eefs[peak_t:nv, :2] - box_v0_xy, axis=1)
    in_box = np.isfinite(z_after) & (d_box < 0.145) & (z_after < box_v0_top - 0.008)
    if (in_box & tight_held).any():
        in_box = in_box & tight_held
    elif (in_box & loose_held).any():
        in_box = in_box & loose_held
    z_min_ins = float(np.nanmin(z_after[in_box])) if in_box.any() else float(np.nanmin(z_after))
    low_mask = np.isfinite(z_after) & ((in_box & (z_after <= z_min_ins + 0.005)) if in_box.any() else (z_after <= z_min_ins + 0.005))
    if low_mask.any():
        cand_idx = np.where(low_mask)[0]
        t_deep = peak_t + int(cand_idx[int(np.argmin(d_box[cand_idx]))])
    else:
        t_deep = peak_t + int(np.argmin(d_box))
    z_deep = float(eefs[t_deep, 2])
    t_plunge_start = t_deep
    for tol in (0.0045, 0.010):
        t_walk = t_deep
        while t_walk > peak_t and abs(float(eefs[t_walk - 1, 2]) - z_deep) < tol and np.linalg.norm(eefs[t_walk - 1, :2] - box_v0_xy) < 0.28:
            t_walk -= 1
        t_plunge_start = t_walk
        if float(np.linalg.norm(eefs[t_plunge_start, :2] - eefs[t_deep, :2])) >= 0.035:
            break
    plunge_disp = float(np.linalg.norm(eefs[t_plunge_start, :2] - eefs[t_deep, :2]))
    t_dir_start = t_deep
    while t_dir_start > t_plunge_start and float(np.linalg.norm(eefs[t_dir_start, :2] - eefs[t_deep, :2])) < 0.055:
        t_dir_start -= 1
    ins_cands = [t_plunge_start, t_deep]
    if ins_cands and plunge_disp >= 0.03:
        p_start = np.asarray(eefs[t_dir_start if plunge_disp >= 0.055 else t_plunge_start, :2], dtype=float)
        p_end = np.asarray(eefs[t_deep, :2], dtype=float)
        u_app_v0 = _unit2(p_start - p_end, fallback=_unit2(p_start - box_v0_xy))
    else:
        raw_u = _unit2(np.asarray(eefs[t_deep, :2]) - box_v0_xy)
        ax_v0 = np.array([math.cos(box_v0_yaw), math.sin(box_v0_yaw)], dtype=float)
        u_app_v0 = ax_v0 if float(np.dot(ax_v0, raw_u)) >= 0 else -ax_v0

    z_grasp_vid = float(np.nanmin(eefs[max(0, t_grasp - 2) : min(nv, t_grasp + 18), 2]))
    if not (0.004 <= z_grasp_vid <= 0.035):
        z_grasp_vid = 0.010
    z_ins_vid = float(eefs[t_deep, 2])
    if not (0.015 <= z_ins_vid <= box_v0_top):
        z_ins_vid = 0.5 * box_v0_top
    perp_v0 = np.array([-u_app_v0[1], u_app_v0[0]], dtype=float)
    d_lat_v0 = float(np.dot(eefs[t_deep, :2] - box_v0_xy, perp_v0)) if plunge_disp >= 0.03 else 0.0
    if abs(d_lat_v0) > 0.025:
        d_lat_v0 = 0.0

    dyaw = (box_e0_yaw - box_v0_yaw + math.pi) % (2 * math.pi) - math.pi
    if abs(dyaw) > math.pi / 2:
        dyaw = ((dyaw + math.pi / 2) % math.pi) - math.pi / 2
    box_shift = float(np.linalg.norm(box_e0_xy - box_v0_xy))
    asp_v0 = float(box_v0.length) / max(float(box_v0.width), 0.01)
    asp_e0 = float(box_e0.length) / max(float(box_e0.width), 0.01)
    box_moved = box_shift > 0.018 or (abs(dyaw) > math.radians(15) and asp_v0 > 1.22 and asp_e0 > 1.22)
    if box_moved and (abs(dyaw) <= math.radians(35) or (asp_v0 > 1.22 and asp_e0 > 1.22)):
        ca, sa = math.cos(dyaw), math.sin(dyaw)
        u_app_heur = _unit2(np.array([ca * u_app_v0[0] - sa * u_app_v0[1], sa * u_app_v0[0] + ca * u_app_v0[1]]))
    else:
        u_app_heur = u_app_v0

    # Check if box insertion side evidence is ambiguous (short plunge or huge box rotation > 40 deg)
    ev_side = ec.Evidence(
        1,
        (plunge_disp >= 0.03, [f"video insertion plunge short ({plunge_disp*100:.1f} cm)"]),
        (abs(dyaw) <= math.radians(40), [f"box rotated {math.degrees(dyaw):.1f} deg since video"]),
    )
    ax_e0 = _unit2(u_app_heur)
    s_pos = box_e0_xy + 0.075 * ax_e0
    s_neg = box_e0_xy - 0.075 * ax_e0

    def _ask_side():
        side_cands = [
            {"id": 1, "bbox": _bbox_for_world_xy(ext, s_pos, box_e0_top * 0.5, 14), "side": "left" if s_pos[1] >= box_e0_xy[1] else "right"},
            {"id": 2, "bbox": _bbox_for_world_xy(ext, s_neg, box_e0_top * 0.5, 14), "side": "left" if s_neg[1] >= box_e0_xy[1] else "right"},
        ]
        t_pre_ins = ins_cands[0] if ins_cands else max(0, t_deep - 20)
        return sheet.ask(
            "Which numbered side of the box (1 or 2) did the robot insert the peg into in the video?",
            candidates=side_cands,
            current=reset["rgb"],
            keys=[("approaching box side", rgbs[t_pre_ins]), ("inserted into box", rgbs[t_deep])],
            hint=f"trajectory guess: side 1 ({'left' if u_app_heur[1] >= 0 else 'right'})",
            mark_keys=not box_moved,
            n_answers=1,
            blends=1,
            crops=1,
            tag="box_side",
        )

    d_side = ladder.decide(
        "box_side",
        needs_memory=True,
        evidence=ev_side,
        ask=_ask_side,
        heuristic=lambda: 1,
        heuristic_keeps_memory=True,
        memory_guess=1,
    )
    side_choice = d_side.value[0] if isinstance(d_side.value, list) and d_side.value else d_side.value
    u_app = ax_e0 if int(side_choice) == 1 else -ax_e0
    d_lat_hole = d_lat_v0 if int(side_choice) == 1 else -d_lat_v0

    side_str = "left" if u_app[1] >= 0 else "right"
    near_far = "near" if abs(grasp_xy[0] - ROBOT_BASE_X) <= abs(other_end_xy[0] - ROBOT_BASE_X) else "far"

    log(
        f"InsertPeg analyzed: peg={np.round(exec_peg.xy,3)} grasp_xy={np.round(grasp_xy,3)} ({near_far}), "
        f"box={np.round(box_e0_xy,3)} top={box_e0_top:.3f} yaw={math.degrees(box_e0_yaw):.1f}deg, "
        f"u_app={np.round(u_app,3)} ({side_str}) dlat={d_lat_hole*1000:+.1f}mm z_ins={z_ins_vid:.3f}, "
        f"ladder={ladder.counts()}, calls={sheet.calls}"
    )
    return {
        "box": box_e0,
        "box_xy": box_e0_xy,
        "box_yaw": box_e0_yaw,
        "box_top": box_e0_top,
        "z_ins_vid": z_ins_vid,
        "z_grasp_vid": z_grasp_vid,
        "d_lat_hole": d_lat_hole,
        "pegs": pegs_e0,
        "target_peg": exec_peg,
        "full_peg_len": full_peg_len,
        "grasp_frac": grasp_frac,
        "grasp_xy": grasp_xy,
        "other_end_xy": other_end_xy,
        "near_far": near_far,
        "u_app": u_app,
        "side_str": side_str,
        "sheet": sheet,
        "ladder": ladder,
        "key_frames_peg": key_frames_peg,
        "v_grasp_rgb": v_grasp_rgb,
        "v_free_rgb": v_free_rgb,
    }


# ---------------------------------------------------------------------------------------------------------
# Runtime premises (checked every step without model calls; resolved via evidence first, then rebuild)
# ---------------------------------------------------------------------------------------------------------
class TargetPegStillThere(Premise):
    """Before grasping, the chosen target peg is still seen near its compiled xy."""
    name = "target_peg_still_there"
    cost = 0
    stale_after = None

    def __init__(self, field_ref, radius=0.045):
        self.f = field_ref
        self.radius = radius
        self._last = Check(OK)
        self._last_step = -99

    def check(self, o, step: int) -> Check:
        st = self.f.stage().name
        if st not in ("approach_peg", "pre_grasp", "grasp_peg"):
            return Check(OK)
        # Arm is near/over target peg: cannot see cleanly from front camera
        if o.p[2] < 0.115 or np.linalg.norm(o.p[:2] - self.f.target_peg.xy) < 0.085:
            return Check(UNKNOWN, "arm near target peg")
        if step - self._last_step < 5:
            return self._last
        self._last_step = step
        try:
            sc, _ = _detect_scene(
                o.rgb, o.depth, o.extrinsic, o.q, o.p, o.finger,
                wrist_rgb=o.wrist, wrist_depth=o.wrist_depth,
                wrist_ext=o.wrist_extrinsic, wrist_K=o.wrist_K, step=step,
            )
            _, pegs = _split_box_and_pegs(sc.objects)
            if not pegs:
                self._last = Check(UNKNOWN, "no pegs detected")
                return self._last
            d = min(float(np.linalg.norm(np.asarray(p.xy) - np.asarray(self.f.target_peg.xy))) for p in pegs)
            self._last = Check(OK) if d <= self.radius else Check(BROKEN, f"target peg moved ({d*100:.1f} cm away)")
        except Exception as exc:
            self._last = Check(UNKNOWN, f"check error: {exc!r}")
        return self._last

    def resolve(self, window):
        if not window.frames:
            return None
        _, o = window.frames[-1]
        try:
            sc, _ = _detect_scene(o.rgb, o.depth, o.extrinsic, o.q, o.p, o.finger, step=o.step)
            _, all_pegs = _split_box_and_pegs(sc.objects)
            if not all_pegs:
                sc, _ = _detect_scene(
                    o.rgb, o.depth, o.extrinsic, o.q, o.p, o.finger,
                    wrist_rgb=o.wrist, wrist_depth=o.wrist_depth,
                    wrist_ext=o.wrist_extrinsic, wrist_K=o.wrist_K, step=o.step,
                )
                _, all_pegs = _split_box_and_pegs(sc.objects)
            pegs = [p for p in all_pegs if float(p.length) >= 0.06 and float(p.area) >= 0.0012] or all_pegs
            if not pegs:
                return None
            away_box = [p for p in pegs if float(np.linalg.norm(np.asarray(p.xy) - self.f.box_xy)) >= 0.065]
            if away_box:
                pegs = away_box
            # Find pegs that moved from previous known positions
            old_xys = [np.asarray(p.xy, dtype=float) for p in self.f.pegs]
            moved_cands = [
                p for p in pegs
                if min(float(np.linalg.norm(np.asarray(p.xy) - ox)) for ox in old_xys) > 0.03
            ]
            if len(moved_cands) == 1:
                return Resolution(True, ("peg_moved", moved_cands[0], pegs), "evidence:single_peg_moved")
            other_xys = [
                np.asarray(p.xy, dtype=float) for p in self.f.pegs
                if float(np.linalg.norm(np.asarray(p.xy) - np.asarray(self.f.target_peg.xy))) >= 0.055
            ]
            unmatched = [
                p for p in pegs
                if not other_xys or min(float(np.linalg.norm(np.asarray(p.xy) - ox)) for ox in other_xys) > 0.035
            ]
            if len(unmatched) == 1:
                return Resolution(True, ("peg_moved", unmatched[0], pegs), "evidence:unique_unmatched_peg")
        except Exception:
            pass
        return None

    def best_guess(self, window):
        if window.frames:
            _, o = window.frames[-1]
            try:
                sc, _ = _detect_scene(o.rgb, o.depth, o.extrinsic, o.q, o.p, o.finger, step=o.step)
                _, pegs = _split_box_and_pegs(sc.objects)
                if pegs:
                    other_xys = [
                        np.asarray(p.xy, dtype=float) for p in self.f.pegs
                        if float(np.linalg.norm(np.asarray(p.xy) - np.asarray(self.f.target_peg.xy))) >= 0.055
                    ]
                    cands = [
                        p for p in pegs
                        if not other_xys or min(float(np.linalg.norm(np.asarray(p.xy) - ox)) for ox in other_xys) > 0.035
                    ] or pegs
                    cand = min(cands, key=lambda p: float(np.linalg.norm(np.asarray(p.xy) - np.asarray(self.f.target_peg.xy))))
                    return Resolution(True, ("peg_moved", cand, pegs), "best_guess:moved_peg", uncertain=True)
            except Exception:
                pass
        return Resolution(True, ("stay", None, None), "best_guess:keep_peg", uncertain=True)


class PegStillHeld(Premise):
    """After grasping, fingers remain held around a peg (finger width > 3.5 mm)."""
    name = "peg_still_held"
    cost = 0
    stale_after = None

    def __init__(self, field_ref):
        self.f = field_ref
        self.empty_streak = 0

    def check(self, o, step: int) -> Check:
        st = self.f.stage().name
        if st not in ("pre_insert", "insert_align", "insert_push1", "insert_push2"):
            self.empty_streak = 0
            return Check(OK)
        if o.finger < 0.0035:
            self.empty_streak += 1
        else:
            self.empty_streak = 0
        if self.empty_streak >= 3:
            return Check(BROKEN, f"peg dropped from gripper (f={o.finger:.4f})")
        return Check(OK)

    def resolve(self, window):
        if not window.frames:
            return None
        _, o = window.frames[-1]
        try:
            sc, _ = _detect_scene(
                o.rgb, o.depth, o.extrinsic, o.q, o.p, o.finger,
                wrist_rgb=o.wrist, wrist_depth=o.wrist_depth,
                wrist_ext=o.wrist_extrinsic, wrist_K=o.wrist_K, step=o.step,
            )
            _, all_pegs = _split_box_and_pegs(sc.objects)
            pegs = [
                p for p in all_pegs
                if float(p.length) >= 0.06 and float(p.area) >= 0.0012
                and not (float(np.linalg.norm(np.asarray(p.xy) - self.f.box_xy)) < 0.045 and float(p.top) > 0.040)
            ] or all_pegs
            if not pegs:
                return None
            # If the peg was dropped, find the newly-appeared peg not among the stationary non-targets
            other_xys = [
                np.asarray(p.xy, dtype=float) for p in self.f.pegs
                if float(np.linalg.norm(np.asarray(p.xy) - np.asarray(self.f.target_peg.xy))) >= 0.055
            ]
            new_cands = [
                p for p in pegs
                if not other_xys or min(float(np.linalg.norm(np.asarray(p.xy) - ox)) for ox in other_xys) > 0.045
            ]
            if len(new_cands) == 1:
                return Resolution(True, ("reacquire", new_cands[0], pegs), "evidence:reacquire_dropped")
            if len(new_cands) > 1:
                near_new = min(new_cands, key=lambda p: float(np.linalg.norm(np.asarray(p.xy) - o.p[:2])))
                return Resolution(True, ("reacquire", near_new, pegs), "evidence:nearest_new_peg", uncertain=True)
            # Only fall back locally when close to drop site and not matching a stationary distractor
            near = min(pegs, key=lambda p: float(np.linalg.norm(np.asarray(p.xy) - o.p[:2])))
            if float(np.linalg.norm(np.asarray(near.xy) - o.p[:2])) < 0.14 and (
                not other_xys or min(float(np.linalg.norm(np.asarray(near.xy) - ox)) for ox in other_xys) > 0.040
            ):
                return Resolution(True, ("reacquire", near, pegs), "evidence:nearest_dropped_peg", uncertain=True)
            return None
        except Exception:
            return None

    def best_guess(self, window):
        return Resolution(True, ("reacquire", self.f.target_peg, self.f.pegs), "best_guess:retry_old_peg", uncertain=True)


class BoxStillThere(Premise):
    """During carry/insert, the box remains near its expected pose."""
    name = "box_still_there"
    cost = 1
    stale_after = None

    def __init__(self, field_ref, radius=0.03):
        self.f = field_ref
        self.radius = radius
        self._last = Check(OK)
        self._last_step = -99

    def check(self, o, step: int) -> Check:
        st = self.f.stage().name
        if st not in ("pre_insert", "insert_align", "insert_push1", "insert_push2"):
            return Check(OK)
        if st == "insert_push2" or np.linalg.norm(o.p[:2] - self.f.box_xy) < 0.085:
            return Check(UNKNOWN, "arm near box")
        if step - self._last_step < 5:
            return self._last
        self._last_step = step
        try:
            sc, fr_f = _detect_scene(o.rgb, o.depth, o.extrinsic, o.q, o.p, o.finger, step=step)
            box, _ = _split_box_and_pegs(sc.objects)
            if box is None or float(box.area) < 0.005 or float(box.length) > 0.165 or float(box.area) > 0.0095:
                self._last = Check(UNKNOWN, "box not cleanly visible")
                return self._last
            bxy, _, _ = _refine_box_top(fr_f, box)
            d = float(np.linalg.norm(bxy - self.f.box_xy))
            if d > self.radius:
                self._last = Check(BROKEN, f"box moved ({d*100:.1f} cm away)")
            else:
                self._last = Check(OK)
        except Exception as exc:
            self._last = Check(UNKNOWN, f"box check error: {exc!r}")
        return self._last

    def resolve(self, window):
        if not window.frames:
            return None
        _, o = window.frames[-1]
        try:
            sc, fr_f = _detect_scene(o.rgb, o.depth, o.extrinsic, o.q, o.p, o.finger, step=o.step)
            box, _ = _split_box_and_pegs(sc.objects)
            if box is not None and box.top > 0.045 and float(box.area) >= 0.005:
                bxy, byaw, btop = _refine_box_top(fr_f, box)
                return Resolution(True, ("box_moved", box, (bxy, byaw, btop)), "evidence:box_redetected")
        except Exception:
            pass
        return None

    def best_guess(self, window):
        return Resolution(True, ("stay", None, None), "best_guess:keep_box", uncertain=True)


# ---------------------------------------------------------------------------------------------------------
# Field
# ---------------------------------------------------------------------------------------------------------
class InsertPegField:
    """Multi-stage potential field for InsertPeg with premises, hover guard, and FailureCounter."""

    def __init__(self, ctx, info: dict):
        self.ctx = ctx
        self.log = ctx.log
        self.box = info["box"]
        self.box_xy = np.asarray(info["box_xy"], dtype=float)
        self.box_yaw = float(info["box_yaw"])
        self.box_top = float(info["box_top"])
        self.z_ins_vid = float(info.get("z_ins_vid", 0.5 * self.box_top))
        self.z_grasp_vid = float(info.get("z_grasp_vid", 0.010))
        self.d_lat_hole = float(info.get("d_lat_hole", 0.0))
        self.pegs = info["pegs"]
        self.target_peg = info["target_peg"]
        self.full_peg_len = float(info.get("full_peg_len", self.target_peg.length))
        self.grasp_frac = float(info.get("grasp_frac", 0.32))
        self.grasp_xy = np.asarray(info["grasp_xy"], dtype=float)
        self.other_end_xy = np.asarray(info["other_end_xy"], dtype=float)
        self.near_far = info["near_far"]
        self.u_app = np.asarray(info["u_app"], dtype=float)
        self.u_perp = np.array([-self.u_app[1], self.u_app[0]], dtype=float)
        self.side_str = info["side_str"]
        self.sheet = info["sheet"]
        self.ladder = info["ladder"]
        self.key_frames_peg = info["key_frames_peg"]
        self.v_grasp_rgb = info["v_grasp_rgb"]
        self.v_free_rgb = info["v_free_rgb"]

        self.k = 0
        self._changed = True
        self.stage_steps = 0
        self.closed_streak = 0
        self.grasp_attempts = 0
        self.insert_tries = 0
        self.sign_x = 1.0
        self.z_grasp_off = 0.0
        self.last_progress_p = None
        self.push2_start_p = None
        self.stall_steps = 0
        self.events = []
        self.fc = pr.FailureCounter(reperceive_after=2, give_up_after=5, log=ctx.log)
        self.grasp_approach_mode = "top-grasp"

        self.grasp_prompt = f"Pick up the peg by grasping the {self.near_far} end"
        self.insert_prompt = f"Insert the peg from the {self.side_str} side"

        self._peg_prem = TargetPegStillThere(self)
        self._held_prem = PegStillHeld(self)
        self._box_prem = BoxStillThere(self)
        reserve = int(ctx.opts.get("reserve_steps", 160))
        self.monitor = PremiseMonitor(
            [self._peg_prem, self._held_prem, self._box_prem],
            step_limit=ctx.step_limit,
            reserve=reserve,
            quiet=5,
            quiet_max=40,
            max_rebuilds=2,
            rebuild=self._rebuild,
            on_resolved=self._resolved,
            log=ctx.log,
            trace=ctx.trace,
        )
        self._stages = self._make_stages()
        self._set_stage(0, "init -> approach_peg")

    def _grasp_yaw(self) -> float:
        d = _unit2(self.other_end_xy - self.grasp_xy)
        y = float(math.atan2(d[1], d[0]))
        y_alt = ((y + math.pi) + math.pi) % (2 * math.pi) - math.pi
        return y if abs(y - math.radians(45)) <= abs(y_alt - math.radians(45)) else y_alt

    def _effective_u(self) -> tuple[np.ndarray, np.ndarray]:
        _, _, dyaw_deg = _INSERT_SEARCH[self.insert_tries % len(_INSERT_SEARCH)]
        if abs(dyaw_deg) < 1e-6:
            return self.u_app, self.u_perp
        a = math.radians(dyaw_deg)
        ca, sa = math.cos(a), math.sin(a)
        u = _unit2(np.array([ca * self.u_app[0] - sa * self.u_app[1], sa * self.u_app[0] + ca * self.u_app[1]]))
        return u, np.array([-u[1], u[0]], dtype=float)

    def _insert_yaw(self) -> float:
        u_eff, _ = self._effective_u()
        d = -u_eff if self.sign_x >= 0 else u_eff
        return float(math.atan2(d[1], d[0]))

    def _non_target_bumps(
        self,
        include_target_peg: bool = False,
        include_box: bool = True,
        wrong_side_bump: bool = False,
        low_peg_bumps: bool = False,
        wrong_end_bump: bool = False,
    ) -> list[Bump]:
        """Always allocate fresh Bump objects per stage (Stage.__post_init__ mutates kappa in place)."""
        bumps = []
        peg_half = np.array([0.032, 0.032, 0.014]) if low_peg_bumps else np.array([0.055, 0.055, 0.035])
        peg_cz = 0.008 if low_peg_bumps else 0.012
        for i, p in enumerate(self.pegs):
            if not include_target_peg and (
                p is self.target_peg
                or float(np.linalg.norm(np.asarray(p.xy) - np.asarray(self.target_peg.xy))) < 0.055
                or (low_peg_bumps and float(np.linalg.norm(np.asarray(p.xy) - self.grasp_xy)) < 0.045)
            ):
                continue
            bumps.append(Bump(f"peg_{i}", np.array([p.xy[0], p.xy[1], peg_cz]), peg_half.copy()))
        if wrong_end_bump:
            bumps.append(
                Bump(
                    "wrong_peg_end",
                    np.array([self.other_end_xy[0], self.other_end_xy[1], 0.012]),
                    np.array([0.025, 0.025, 0.035]),
                    weight=0.8,
                )
            )
        bx = self.box
        if include_box:
            near_grasp = float(np.linalg.norm(self.grasp_xy - self.box_xy)) < 0.145
            if not near_grasp:
                bumps.append(
                    Bump(
                        "box",
                        np.array([self.box_xy[0], self.box_xy[1], self.box_top * 0.5]),
                        np.array([max(0.042, min(0.055, bx.width * 0.55)), max(0.042, min(0.060, bx.length * 0.55)), max(0.045, self.box_top * 0.55)]),
                    )
                )
        elif wrong_side_bump:
            u_eff, _ = self._effective_u()
            ws = self.box_xy - 0.09 * u_eff
            bumps.append(
                Bump(
                    "box_wrong_side",
                    np.array([ws[0], ws[1], self.box_top * 0.5]),
                    np.array([0.045, 0.045, self.box_top + 0.02]),
                )
            )
        return bumps

    def _hole_target_xy_z(self) -> tuple[np.ndarray, float]:
        d_lat, dz, _ = _INSERT_SEARCH[self.insert_tries % len(_INSERT_SEARCH)]
        _, perp_eff = self._effective_u()
        xy = self.box_xy + self.d_lat_hole * self.u_perp + d_lat * perp_eff
        hz = float(np.clip(self.z_ins_vid + self.z_grasp_off + dz, 0.018, self.box_top + 0.012))
        return xy, hz

    def _make_stages(self) -> list[Stage]:
        gxy = self.grasp_xy
        peg_top = float(self.target_peg.top)

        g_app = np.array([gxy[0], gxy[1], 0.085])
        g_pre_grasp = np.array([gxy[0], gxy[1], max(0.010, peg_top * 0.48)])
        g_grasp = np.array([gxy[0], gxy[1], max(0.010, peg_top * 0.45)])
        g_lift = np.array([gxy[0], gxy[1], 0.21])

        base_xy, hz = self._hole_target_xy_z()
        u_eff, perp_eff = self._effective_u()
        d_lat, _, _ = _INSERT_SEARCH[self.insert_tries % len(_INSERT_SEARCH)]
        peg_len = max(float(self.target_peg.length), self.full_peg_len, 0.09)
        box_len = float(np.clip(float(self.box.length), 0.10, 0.135))
        pre_dist = 0.5 * box_len + 0.55 * peg_len + 0.045
        mid_dist = 0.5 * box_len + 0.45 * peg_len + 0.018
        push_dist = 0.5 * box_len + 0.15 * peg_len
        hole_dist = 0.5 * box_len
        # Pivot yaw search around hole entrance on box face so yaw sweeps keep the tip centered at the hole
        p_hole = self.box_xy + self.d_lat_hole * self.u_perp + d_lat * perp_eff + hole_dist * self.u_app

        g_pre = np.array([p_hole[0] + (pre_dist - hole_dist + 0.02) * u_eff[0], p_hole[1] + (pre_dist - hole_dist + 0.02) * u_eff[1], max(0.125, self.box_top + 0.045)])
        g_align = np.array([p_hole[0] + (pre_dist - hole_dist) * u_eff[0], p_hole[1] + (pre_dist - hole_dist) * u_eff[1], hz])
        g_push1 = np.array([p_hole[0] + (mid_dist - hole_dist) * u_eff[0], p_hole[1] + (mid_dist - hole_dist) * u_eff[1], hz])
        g_push2 = np.array([p_hole[0] + (push_dist - hole_dist) * u_eff[0], p_hole[1] + (push_dist - hole_dist) * u_eff[1], hz])

        return [
            Stage(
                "approach_peg",
                g_app,
                [0.003, 0.003, 0.003],
                Workspace(g_app, 0.0, -1.0),
                self._non_target_bumps(include_target_peg=False, wrong_end_bump=True),
                prompt=self.grasp_prompt,
                gripper=1.0,
            ),
            Stage(
                "pre_grasp",
                g_pre_grasp,
                [0.004, 0.004, 0.004],
                Workspace(g_pre_grasp, 0.0, -1.0),
                self._non_target_bumps(include_target_peg=False, low_peg_bumps=True, wrong_end_bump=False),
                prompt=self.grasp_prompt,
                gripper=1.0,
            ),
            Stage(
                "grasp_peg",
                g_grasp,
                [0.005, 0.005, 0.005],
                Workspace(g_grasp, 0.008, 0.06, guard=0.45),
                self._non_target_bumps(include_target_peg=False, low_peg_bumps=True, wrong_end_bump=False),
                prompt=self.grasp_prompt,
                gripper=1.0,
            ),
            Stage(
                "lift_peg",
                g_lift,
                [0.004, 0.004, 0.006],
                Workspace(g_lift, 0.0, -1.0),
                self._non_target_bumps(
                    include_target_peg=False,
                    include_box=float(np.linalg.norm(gxy - self.box_xy)) >= 0.125,
                    low_peg_bumps=True,
                ),
                prompt=self.grasp_prompt,
                gripper=-1.0,
            ),
            Stage(
                "pre_insert",
                g_pre,
                [0.010, 0.010, 0.015],
                Workspace(g_pre, 0.0, -1.0),
                self._non_target_bumps(include_target_peg=False, include_box=True, low_peg_bumps=True),
                prompt=self.insert_prompt,
                gripper=-1.0,
                transit_z=0.24,
            ),
            Stage(
                "insert_align",
                g_align,
                [0.003, 0.003, 0.003],
                Workspace(g_align, 0.0, -1.0),
                self._non_target_bumps(include_target_peg=False, include_box=False, wrong_side_bump=True, low_peg_bumps=True),
                prompt=self.insert_prompt,
                gripper=-1.0,
            ),
            Stage(
                "insert_push1",
                g_push1,
                [0.003, 0.003, 0.003],
                Workspace(g_push1, 0.0, -1.0),
                self._non_target_bumps(include_target_peg=False, include_box=False, wrong_side_bump=True, low_peg_bumps=True),
                prompt=self.insert_prompt,
                gripper=-1.0,
            ),
            Stage(
                "insert_push2",
                g_push2,
                [0.003, 0.003, 0.003],
                Workspace(g_push2, 0.0, -1.0),
                self._non_target_bumps(include_target_peg=False, include_box=False, wrong_side_bump=True, low_peg_bumps=True),
                prompt=self.insert_prompt,
                gripper=-1.0,
            ),
        ]

    def _stage_index(self, name: str) -> int:
        for i, s in enumerate(self._stages):
            if s.name == name:
                return i
        return 0

    def stage(self) -> Stage:
        return self._stages[min(self.k, len(self._stages) - 1)]

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def _bind_new_peg(self, cand, pegs, o=None):
        """Update target_peg and grasp_xy/other_end_xy preserving color end identity."""
        self.target_peg = cand
        self.pegs = pegs
        ec_xy, e1, e2 = _peg_effective_ends(cand, self.box_xy, self.full_peg_len, frac=self.grasp_frac)
        if o is not None:
            c1 = _sample_rgb_at_xy(o.rgb, o.extrinsic, e1, z=cand.top * 0.5)
            c2 = _sample_rgb_at_xy(o.rgb, o.extrinsic, e2, z=cand.top * 0.5)
            d1 = float(np.linalg.norm(c1 - self.v_grasp_rgb) + np.linalg.norm(c2 - self.v_free_rgb))
            d2 = float(np.linalg.norm(c2 - self.v_grasp_rgb) + np.linalg.norm(c1 - self.v_free_rgb))
            pick_e1 = d1 <= d2
        else:
            pick_e1 = float(np.linalg.norm(e1 - self.grasp_xy)) <= float(np.linalg.norm(e2 - self.grasp_xy))
        self.grasp_xy, self.other_end_xy = (e1, e2) if pick_e1 else (e2, e1)
        self.grasp_xy = _adjust_grasp_for_box(self.grasp_xy, self.other_end_xy, self.box_xy, self.full_peg_len)
        self.near_far = "near" if abs(self.grasp_xy[0] - ROBOT_BASE_X) <= abs(self.other_end_xy[0] - ROBOT_BASE_X) else "far"
        self.grasp_prompt = f"Pick up the peg by grasping the {self.near_far} end"
        self._stages = self._make_stages()

    def _reperceive_peg(self, o):
        """Re-detect pegs after a missed grasp; resolve unmatched dropped peg or verify via AnswerSheet."""
        try:
            sc, _ = _detect_scene(
                o.rgb, o.depth, o.extrinsic, o.q, o.p, o.finger,
                wrist_rgb=o.wrist, wrist_depth=o.wrist_depth,
                wrist_ext=o.wrist_extrinsic, wrist_K=o.wrist_K, step=o.step,
            )
            _, pegs = _split_box_and_pegs(sc.objects)
            if not pegs:
                return
            other_xys = [
                np.asarray(p.xy, dtype=float) for p in self.pegs
                if float(np.linalg.norm(np.asarray(p.xy) - np.asarray(self.target_peg.xy))) >= 0.055
            ]
            unmatched = [
                p for p in pegs
                if not other_xys or min(float(np.linalg.norm(np.asarray(p.xy) - ox)) for ox in other_xys) > 0.045
            ]
            if self.grasp_attempts >= 2 and len(unmatched) == 1:
                self._bind_new_peg(unmatched[0], pegs, o=o)
                return
            cand = min(pegs, key=lambda p: float(np.linalg.norm(np.asarray(p.xy) - np.asarray(self.target_peg.xy))))
            if self.grasp_attempts >= 2:
                st, k_new = pr.verify_target(
                    self.sheet, cand.id, pegs, o.rgb,
                    "the peg whose end was grasped in the video",
                    keys=self.key_frames_peg[:2], hint=f"nearest id {cand.id}", counter=self.fc,
                )
                if st == "replaced" and k_new is not None:
                    by_id = {p.id: p for p in pegs}
                    if k_new in by_id:
                        cand = by_id[k_new]
            if float(np.linalg.norm(np.asarray(cand.xy) - np.asarray(self.target_peg.xy))) < 0.06 or self.grasp_attempts >= 2:
                self._bind_new_peg(cand, pegs, o=o)
        except Exception:
            pass

    def _rebuild(self, window, info):
        """Model rebuild path when a premise breaks and evidence alone cannot decide."""
        if self.ctx.skill is None or not window.frames:
            return None
        _, o = window.frames[-1]
        text = (
            f"Why: {info.get('reason')}; broken: {info.get('broken')}; readings: {info.get('why')}\n"
            f"Only identify the whole target peg (or box if box moved); peg end identity is matched automatically.\n"
            f"Previous target peg xy: {np.round(self.target_peg.xy, 3).tolist()}, "
            f"box xy: {np.round(self.box_xy, 3).tolist()}\n"
        )
        ans, regions = self.ctx.rebuild(window.frames, text)
        if not ans or ans.get("confident") is False:
            return None
        tid = ans.get("target_region")
        by_id = {r["id"]: r for r in regions}
        if tid not in by_id:
            return None
        r = by_id[tid]
        r_xy = np.asarray(r["centre"][:2], dtype=float)
        sc, fr_f = _detect_scene(o.rgb, o.depth, o.extrinsic, o.q, o.p, o.finger, step=o.step)
        box, pegs = _split_box_and_pegs(sc.objects)
        if "box_still_there" in (info.get("broken") or []) and box is not None:
            bxy, byaw, btop = _refine_box_top(fr_f, box)
            return Resolution(True, ("box_moved", box, (bxy, byaw, btop)), "model")
        if pegs:
            cand = min(pegs, key=lambda p: float(np.linalg.norm(np.asarray(p.xy) - r_xy)))
            return Resolution(True, ("peg_moved", cand, pegs), "model")
        return None

    def _resolved(self, name: str, res: Resolution):
        if not res or not res.decided or res.value is None:
            return
        kind, obj, extra = res.value
        last_o = self.ctx.episode.obs
        if kind == "peg_moved" and obj is not None:
            self._bind_new_peg(obj, extra, o=last_o)
            self._peg_prem._last = Check(OK)
            self._peg_prem._last_step = -99
            self._set_stage(self._stage_index("approach_peg"), f"premise {name} ({res.how}) -> approach_peg")
        elif kind == "reacquire" and obj is not None:
            self._bind_new_peg(obj, extra, o=last_o)
            self._peg_prem._last = Check(OK)
            self._peg_prem._last_step = -99
            self._held_prem.empty_streak = 0
            self.insert_tries = 0
            self._set_stage(self._stage_index("approach_peg"), f"premise {name} ({res.how}) -> reacquire peg")
        elif kind == "box_moved" and obj is not None:
            bxy, byaw, btop = extra
            dyaw = (byaw - self.box_yaw + math.pi) % (2 * math.pi) - math.pi
            if abs(dyaw) > math.pi / 2:
                dyaw = ((dyaw + math.pi / 2) % math.pi) - math.pi / 2
            fill = float((getattr(obj, "extra", None) or {}).get("fill", 0.0))
            if abs(dyaw) < math.radians(30) and float(obj.area) >= 0.0055 and fill >= 0.68:
                ca, sa = math.cos(dyaw), math.sin(dyaw)
                self.u_app = _unit2(np.array([ca * self.u_app[0] - sa * self.u_app[1], sa * self.u_app[0] + ca * self.u_app[1]]))
                self.u_perp = np.array([-self.u_app[1], self.u_app[0]], dtype=float)
                self.box_yaw = float(byaw)
            self.box = obj
            self.box_xy = np.asarray(bxy, dtype=float)
            self.box_top = float(btop)
            self.insert_tries = 0
            self._box_prem._last = Check(OK)
            self._box_prem._last_step = -99
            self.side_str = "left" if self.u_app[1] >= 0 else "right"
            self.insert_prompt = f"Insert the peg from the {self.side_str} side"
            self._stages = self._make_stages()
            self._set_stage(self._stage_index("pre_insert"), f"premise {name} ({res.how}) -> pre_insert")

    def _set_stage(self, k: int, reason: str) -> list[str]:
        self.k = k
        self._changed = True
        self.stage_steps = 0
        self.closed_streak = 0
        self.stall_steps = 0
        self.last_progress_p = None
        self.push2_start_p = None
        st = self.stage().name
        ep = self.ctx.episode
        if st in ("approach_peg", "pre_grasp", "grasp_peg"):
            ep.home_quat = _quat_from_topdown_yaw(self._grasp_yaw())
            ep.restore_orientation = True
        elif st == "pre_insert":
            ins_yaw = self._insert_yaw()
            u_now = ((float(ep.obs.rpy[2]) - math.radians(45.0) + math.pi) % (2 * math.pi)) - math.pi
            u_ins = ((ins_yaw - math.radians(45.0) + math.pi) % (2 * math.pi)) - math.pi
            ep.home_quat = _quat_from_topdown_yaw(ins_yaw if abs(u_ins - u_now) < math.radians(168.0) else math.radians(45.0))
            ep.restore_orientation = True
        elif st in ("insert_align", "insert_push1", "insert_push2"):
            ep.home_quat = _quat_from_topdown_yaw(self._insert_yaw())
            ep.restore_orientation = True
        else:
            ep.restore_orientation = False
        self.events.append(reason)
        return [reason]

    def forced_plan(self, o):
        """Drive channel-potential transport/alignment stages along field.correction_path."""
        if self.monitor.hold:
            return None
        st = self.stage().name
        if st in ("approach_peg", "pre_grasp", "lift_peg", "pre_insert", "insert_align", "insert_push1", "insert_push2"):
            g = 1.0 if st in ("approach_peg", "pre_grasp") else -1.0
            pts, _ = correction_path(self.stage(), o.p, 16)
            return {"name": f"channel_{st}", "points": pts, "grippers": [g] * len(pts)}
        return None

    def update(self, o) -> list[str]:
        self.stage_steps += 1
        self.monitor.update(o, o.step)
        if self.monitor.hold:
            return []
        st = self.stage().name
        ev = []

        if st == "approach_peg":
            d_yaw = _angle_diff_pi(float(o.rpy[2]), self._grasp_yaw())
            if np.linalg.norm(o.p[:2] - self.grasp_xy) < 0.012 and o.p[2] < 0.096 and (d_yaw < math.radians(1.5) or self.stage_steps >= 115):
                nxt = "pre_grasp"
                ev.extend(self._set_stage(self._stage_index(nxt), f"approach_peg done (dyaw={math.degrees(d_yaw):.1f}) -> {nxt}"))

        elif st == "pre_grasp":
            g = self.stage().goal
            if np.linalg.norm(o.p - g) < 0.0045 or self.stage_steps >= 28:
                ev.extend(self._set_stage(self._stage_index("grasp_peg"), f"pre_grasp reached z={o.p[2]:.3f} -> grasp_peg"))

        elif st == "grasp_peg":
            low_or_holding = o.p[2] <= float(self.target_peg.top) + 0.025 or o.finger >= 0.0045
            if o.finger < 0.026 and o.cmd_gripper < 0 and low_or_holding:
                self.closed_streak += 1
            else:
                self.closed_streak = 0
            if self.closed_streak >= 3:
                x_ax = _tcp_x_axis(o.rpy)
                free_dir = _unit2(self.other_end_xy - self.grasp_xy)
                self.sign_x = 1.0 if float(np.dot(x_ax, free_dir)) >= 0 else -1.0
                if self.z_grasp_vid > 0.022 and o.p[2] < self.z_grasp_vid - 0.004:
                    self.z_grasp_off = float(np.clip(o.p[2] - self.z_grasp_vid, -0.015, 0.0))
                elif o.p[2] > max(0.015, self.z_grasp_vid + 0.004):
                    self.z_grasp_off = float(np.clip(o.p[2] - self.z_grasp_vid - 0.002, 0.0, 0.015))
                else:
                    self.z_grasp_off = 0.0
                self._stages = self._make_stages()
                ev.extend(self._set_stage(self._stage_index("lift_peg"), f"gripped z={o.p[2]:.3f} f={o.finger:.4f} sign_x={self.sign_x:+.0f} -> lift_peg"))
                return ev
            # Hover guard: if policy hovers high without descending, channel down to pre_grasp then hand closing back
            if (self.stage_steps >= 40 and o.p[2] > float(self.target_peg.top) + 0.032) or (self.stage_steps >= 75 and o.finger >= 0.025):
                self.grasp_approach_mode = "pre-grasp-channel"
                ev.extend(self._set_stage(self._stage_index("pre_grasp"), f"hover guard at z={o.p[2]:.3f} -> pre_grasp"))

        elif st == "lift_peg":
            if o.p[2] > 0.135:
                if o.finger < 0.0040:
                    self.grasp_attempts += 1
                    act = self.fc.fail(self.target_peg.id, self.grasp_approach_mode, f"empty gripper f={o.finger:.4f}")
                    self.grasp_approach_mode = self.fc.next_approach(
                        self.target_peg.id, ["top-grasp", "pre-grasp-channel", "offset-tip"]
                    )
                    if act != "give_up":
                        self._reperceive_peg(o)
                    ev.extend(self._set_stage(self._stage_index("approach_peg"), f"missed grasp (f={o.finger:.4f}, try={self.grasp_attempts}, next={self.grasp_approach_mode}) -> approach_peg"))
                    return ev
                if o.p[2] > 0.145:
                    ev.extend(self._set_stage(self._stage_index("pre_insert"), f"lifted z={o.p[2]:.3f} f={o.finger:.4f} -> pre_insert"))
            elif o.finger < 0.0035 and self.stage_steps > 35:
                self.grasp_attempts += 1
                self.fc.fail(self.target_peg.id, self.grasp_approach_mode, "stalled low empty")
                self.grasp_approach_mode = self.fc.next_approach(
                    self.target_peg.id, ["top-grasp", "pre-grasp-channel", "offset-tip"]
                )
                ev.extend(self._set_stage(self._stage_index("approach_peg"), f"missed grasp stalled (try={self.grasp_attempts}) -> approach_peg"))

        elif st == "pre_insert":
            g = self.stage().goal
            ins_yaw = self._insert_yaw()
            u_now = ((float(o.rpy[2]) - math.radians(45.0) + math.pi) % (2 * math.pi)) - math.pi
            u_ins = ((ins_yaw - math.radians(45.0) + math.pi) % (2 * math.pi)) - math.pi
            if abs(u_ins - u_now) < math.radians(165.0):
                self.ctx.episode.home_quat = _quat_from_topdown_yaw(ins_yaw)
            else:
                self.ctx.episode.home_quat = _quat_from_topdown_yaw(math.radians(45.0))
            d_yaw = abs((float(o.rpy[2]) - ins_yaw + math.pi) % (2 * math.pi) - math.pi)
            if np.linalg.norm(o.p - g) < 0.030 and (d_yaw < math.radians(15.0) or self.stage_steps >= 125):
                ev.extend(self._set_stage(self._stage_index("insert_align"), "pre_insert done -> insert_align"))

        elif st == "insert_align":
            g = self.stage().goal
            d_yaw = abs((float(o.rpy[2]) - self._insert_yaw() + math.pi) % (2 * math.pi) - math.pi)
            if np.linalg.norm(o.p - g) < 0.0045 and (d_yaw < math.radians(1.5) or self.stage_steps >= 65):
                ev.extend(self._set_stage(self._stage_index("insert_push1"), f"aligned at {np.round(o.p, 3)} dyaw={math.degrees(d_yaw):.1f} -> insert_push1"))

        elif st == "insert_push1":
            g = self.stage().goal
            if np.linalg.norm(o.p - g) < 0.012:
                ev.extend(self._set_stage(self._stage_index("insert_push2"), f"push1 reached {np.round(o.p, 3)} -> insert_push2"))
                return ev
            if self._stalled(o):
                self._retry_insert(o, ev)

        elif st == "insert_push2":
            if self._stalled(o):
                self._retry_insert(o, ev)

        return ev

    def _stalled(self, o) -> bool:
        if self.push2_start_p is None:
            self.push2_start_p = o.p.copy()
        if self.last_progress_p is None:
            self.last_progress_p = o.p.copy()
            return False
        if np.linalg.norm(o.p - self.last_progress_p) > 0.0018:
            self.last_progress_p = o.p.copy()
            self.stall_steps = 0
            return False
        self.stall_steps += 1
        u_eff, _ = self._effective_u()
        pen = float(np.dot(self.push2_start_p[:2] - o.p[:2], u_eff))
        if pen >= 0.012:
            return self.stall_steps >= 20 or self.stage_steps >= 100
        return self.stall_steps >= 10 or self.stage_steps >= 45

    def _retry_insert(self, o, ev: list[str]):
        self.insert_tries += 1
        if self.insert_tries % 2 == 1:
            try:
                sc, fr_f = _detect_scene(o.rgb, o.depth, o.extrinsic, o.q, o.p, o.finger, step=o.step)
                box, _ = _split_box_and_pegs(sc.objects)
                if box is not None and box.top > 0.045 and float(box.area) >= 0.005:
                    bxy, byaw, btop = _refine_box_top(fr_f, box)
                    if float(np.linalg.norm(bxy - self.box_xy)) > 0.028:
                        self._resolved("box_retry", Resolution(True, ("box_moved", box, (bxy, byaw, btop)), "retry:box_redetect"))
                        ev.append(f"box re-detected at {np.round(bxy, 3)} -> pre_insert")
                        return
            except Exception:
                pass
        self._stages = self._make_stages()
        _, hz = self._hole_target_xy_z()
        ev.extend(self._set_stage(self._stage_index("insert_align"), f"insert stall (tries={self.insert_tries}, hz={hz:.3f}) -> re-align"))

    def gripper(self, o, cmd: float) -> float:
        if self.stage().name in ("lift_peg", "pre_insert", "insert_align", "insert_push1", "insert_push2"):
            return -1.0
        return cmd

    def ledger(self) -> dict:
        return {
            "stage": self.stage().name,
            "events": self.events[-20:],
            "grasp_attempts": self.grasp_attempts,
            "insert_tries": self.insert_tries,
            "ladder": self.ladder.counts(),
            "answer_sheet": self.sheet.stats(),
            "failure_counter": self.fc.summary(),
            "premises": self.monitor.ledger(),
        }


def build_plus(ctx):
    info = _analyze_demo(ctx, ctx.log)
    return InsertPegField(ctx, info)
