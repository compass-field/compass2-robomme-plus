"""Geometry-first perception and conditioning-video analysis for MoveCube (RoboMME & RoboMME-Plus).

Reads only observations (RGB-D, camera extrinsics, robot state) — never simulator state.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import ndimage

from tasks import answer_sheet as asr
from tasks import plus_geo as pg

MC_GEO_KW = dict(
    x_range=(-0.55, 0.45),
    y_range=(-0.55, 0.55),
    drop=("fragment",),
    white_balance=True,
)


def _unit(v: np.ndarray, fallback=(1.0, 0.0)) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    if n < 1e-8:
        return np.asarray(fallback, dtype=float)
    return v / n


def _obj_cloud(fr: pg.Frame, sc: pg.Scene, obj_id: int):
    """Return (world_xyz_above_plane (N,3), rgb (N,3)) for pixels labelled `obj_id` in `sc`."""
    if sc.labels is None or fr.depth is None:
        return np.zeros((0, 3)), np.zeros((0, 3))
    m = sc.labels == obj_id
    if not m.any():
        return np.zeros((0, 3)), np.zeros((0, 3))
    world = pg.backproject(fr.depth, fr.extrinsic, fr.K)
    a, b, c = sc.plane
    W = world[m]
    ok = np.all(np.isfinite(W), axis=1)
    W = W[ok]
    if len(W) == 0:
        return np.zeros((0, 3)), np.zeros((0, 3))
    z_above = W[:, 2] - (a * W[:, 0] + b * W[:, 1] + c)
    xyz = np.column_stack([W[:, 0], W[:, 1], z_above])
    rgb = fr.rgb[m][ok] if fr.rgb is not None else np.zeros((len(W), 3))
    return xyz, rgb


def _heightmap_cloud(sc: pg.Scene, centre_xy, radius: float, z_min: float = 0.008):
    """Fallback point cloud (N, 3) from front scene heightmap within `radius` of `centre_xy`."""
    if sc.heightmap is None:
        return np.zeros((0, 3))
    hm = sc.heightmap
    nx, ny = hm.shape
    gx = MC_GEO_KW["x_range"][0] + (np.arange(nx) + 0.5) * pg.DEFAULTS["cell"]
    gy = MC_GEO_KW["y_range"][0] + (np.arange(ny) + 0.5) * pg.DEFAULTS["cell"]
    X, Y = np.meshgrid(gx, gy, indexing="ij")
    c = np.asarray(centre_xy, dtype=float)[:2]
    m = np.isfinite(hm) & (hm >= z_min) & ((X - c[0]) ** 2 + (Y - c[1]) ** 2 <= radius ** 2)
    if not m.any():
        return np.zeros((0, 3))
    return np.column_stack([X[m], Y[m], hm[m]])


def detect_mc(fr_front: pg.Frame, fr_wrist: pg.Frame | None = None, h_min: float = 0.006,
              expected_area: float | None = None, white_balance: bool = True):
    """Run geometry-first detection on front (+ optional wrist) with MoveCube's extended workspace."""
    kw = dict(MC_GEO_KW, h_min=h_min, expected_area=expected_area, white_balance=white_balance)
    sc_front = pg.detect(fr_front, **kw)
    if fr_wrist is not None and fr_wrist.depth is not None and fr_wrist.extrinsic is not None:
        sc_merged = pg.detect_views([fr_front, fr_wrist], **kw)
    else:
        sc_merged = sc_front
    return sc_front, sc_merged


def extract_tool_geometry(xyz: np.ndarray, rgb: np.ndarray | None = None) -> dict[str, Any]:
    """Extract handle_xy, tip_xy, L_tool, hook_bend_vec, and geometric kind guess from tool cloud."""
    if len(xyz) < 6:
        return {}
    xy = xyz[:, :2]
    cen = xy.mean(0)
    cov = np.cov((xy - cen).T) + np.eye(2) * 1e-9
    _, evec = np.linalg.eigh(cov)
    u = evec[:, 1]
    v = np.array([-u[1], u[0]])
    s = (xy - cen) @ u
    t = (xy - cen) @ v
    s_min, s_max = float(s.min()), float(s.max())
    L = s_max - s_min

    win = min(0.055, max(0.03, 0.25 * L))
    ma = s <= s_min + win
    mb = s >= s_max - win

    def _end_stats(mask):
        if not mask.any():
            return cen, 0.0, 0.0, 0.0, 0.0
        pts = xy[mask]
        ts = t[mask]
        w_end = float(np.quantile(ts, 0.95) - np.quantile(ts, 0.05))
        t_asym = float(np.mean(ts))
        t_max_abs = float(np.max(np.abs(ts)))
        col_score = 0.0
        if rgb is not None and len(rgb) == len(xyz):
            px = rgb[mask].astype(float)
            teal_score = float(np.mean((px[:, 1] + px[:, 2]) * 0.5 - px[:, 0]))
            peach_score = float(np.mean(px[:, 0] - px[:, 2]))
            col_score = teal_score - peach_score
        return pts.mean(0), w_end, t_asym, t_max_abs, col_score

    pa, wa, asyma, maxa, col_a = _end_stats(ma)
    pb, wb, asymb, maxb, col_b = _end_stats(mb)

    # Geometric kind:
    # - scoop: shorter (L < 0.23) with wide symmetric pan (w_end > 0.060, |asym| < 0.022)
    # - hook: asymmetric L-bend at one end (|asym| > 0.016 or max_t > 0.042 and asymmetric)
    # - poke: straight stick
    handle_is_a = True
    kind_geom = "poke"
    if max(wa, wb) > 0.060 and min(wa, wb) < 0.048:
        wide_asym = abs(asyma) if wa > wb else abs(asymb)
        if L < 0.23 and wide_asym < 0.022:
            kind_geom = "scoop"
        else:
            kind_geom = "hook"
        handle_is_a = wa < wb
    elif max(abs(asyma), abs(asymb)) > 0.015 or max(maxa, maxb) > 0.042:
        kind_geom = "hook"
        score_a_tip = abs(asyma) + 0.5 * maxa
        score_b_tip = abs(asymb) + 0.5 * maxb
        if abs(score_a_tip - score_b_tip) > 0.008:
            handle_is_a = score_b_tip > score_a_tip
        else:
            handle_is_a = col_a >= col_b
    else:
        handle_is_a = col_a >= col_b

    if handle_is_a:
        shaft_dir = u
        s_h = s_min + min(0.024, 0.12 * L)
        s_t = s_max - min(0.020, 0.10 * L)
        t_tip = asymb
    else:
        shaft_dir = -u
        s_h = s_max - min(0.024, 0.12 * L)
        s_t = s_min + min(0.020, 0.10 * L)
        t_tip = asyma

    mh = np.abs(s - s_h) < 0.022
    grasp_xy = xy[mh].mean(0) if mh.any() else (pa if handle_is_a else pb)
    tip_xy = cen + s_t * u + t_tip * v
    # Refine shaft_dir on the straight handle-half so L-hook bend does not skew grasp yaw
    m_half = (s <= 0.0) if handle_is_a else (s >= 0.0)
    if m_half.sum() >= 6:
        pts_h = xy[m_half]
        cov_h = np.cov((pts_h - pts_h.mean(0)).T) + np.eye(2) * 1e-9
        _, ev_h = np.linalg.eigh(cov_h)
        u_h = ev_h[:, 1]
        if float(np.dot(u_h, shaft_dir)) < 0:
            u_h = -u_h
        shaft_dir = u_h
    tip_vec = tip_xy - grasp_xy
    L_along = float(np.dot(tip_vec, shaft_dir))
    hook_bend_vec = tip_vec - L_along * shaft_dir
    return {
        "handle_xy": grasp_xy.tolist(),
        "grasp_xy": grasp_xy.tolist(),
        "tip_xy": tip_xy.tolist(),
        "shaft_dir": shaft_dir.tolist(),
        "L_tool": float(max(0.05, abs(L_along))),
        "hook_bend_vec": hook_bend_vec.tolist(),
        "kind_geom": kind_geom,
        "w_ends": [round(wa, 4), round(wb, 4)],
        "yaw": float(math.atan2(shaft_dir[1], shaft_dir[0])),
    }


def extract_cue_geometry(xyz: np.ndarray, cube_xy=None) -> dict[str, Any]:
    """Extract butt grasp point, grasp height, bridge pivot, and cue axis from elevated cue cloud.

    Empirically measured on the cue demos: the tallest end (z >= 0.08m, top ~0.14m) is the butt
    holder/grasp point, and the cue slopes down toward the bridge (~0.08-0.095m ahead) and tip.
    """
    if len(xyz) < 8:
        return {}
    xy = xyz[:, :2]
    z = xyz[:, 2]
    hi_mask = z > 0.022
    pts_hi = xy[hi_mask] if hi_mask.sum() >= 6 else xy
    cov = np.cov((pts_hi - pts_hi.mean(0)).T) + np.eye(2) * 1e-9
    _, evec = np.linalg.eigh(cov)
    u = evec[:, 1]

    # Tallest region (z >= 0.075) is the butt grasp stand
    z_butt = max(0.075, float(np.quantile(z, 0.88)))
    butt_pts = xy[z >= z_butt]
    grasp_xy = butt_pts.mean(0) if len(butt_pts) >= 2 else xy.mean(0)

    # Orient u from grasp_xy toward the lower tip (or toward cube_xy)
    s = (xy - grasp_xy) @ u
    pos_z = float(np.median(z[s > 0.05])) if (s > 0.05).any() else 9.0
    neg_z = float(np.median(z[s < -0.05])) if (s < -0.05).any() else 9.0
    if cube_xy is not None:
        cxy = np.asarray(cube_xy, dtype=float)[:2]
        if float(np.dot(cxy - grasp_xy, u)) < 0:
            u = -u
    elif neg_z < pos_z:
        u = -u

    # Bridge/pivot sits ~0.085m ahead of grasp_xy along u (local height ~0.046m)
    s2 = (xy - grasp_xy) @ u
    bridge_mask = (s2 > 0.055) & (s2 < 0.13) & (z > 0.032) & (z < 0.065)
    if bridge_mask.sum() >= 4:
        pivot_xy = xy[bridge_mask].mean(0)
    else:
        pivot_xy = grasp_xy + 0.090 * u
    L_pivot = float(np.clip(np.linalg.norm(pivot_xy - grasp_xy), 0.07, 0.115))
    return {
        "pivot_xy": pivot_xy.tolist(),
        "grasp_xy": grasp_xy.tolist(),
        "grasp_z": 0.115,
        "shaft_dir": u.tolist(),
        "yaw": float(math.atan2(u[1], u[0])),
        "L_pivot": L_pivot,
    }


def extract_ramp_geometry(xyz: np.ndarray, sc_front: pg.Scene | None = None) -> dict[str, Any]:
    """Extract high end, low end, slope direction, and height lookup from blue ramp."""
    if len(xyz) < 15:
        return {}
    xy, z = xyz[:, :2], xyz[:, 2]
    top = float(np.quantile(z, 0.96))
    hi_m = z >= max(0.04, np.quantile(z, 0.85))
    lo_m = (z >= 0.015) & (z <= max(0.03, np.quantile(z, 0.30)))
    hi_xy = xy[hi_m].mean(0) if hi_m.any() else xy.mean(0)
    lo_xy = xy[lo_m].mean(0) if lo_m.any() else xy.mean(0)
    slope_dir = _unit(lo_xy - hi_xy)
    return {
        "xy": xy.mean(0).tolist(),
        "top": top,
        "hi_xy": hi_xy.tolist(),
        "lo_xy": lo_xy.tolist(),
        "slope_dir": slope_dir.tolist(),
        "pts": xyz,
    }


def ramp_height_at(ramp: dict, xy) -> float:
    """Estimate ramp height at `(x, y)` from its point cloud."""
    pts = ramp.get("pts")
    if pts is None or len(pts) == 0:
        return 0.06
    p = np.asarray(xy, dtype=float)[:2]
    d2 = np.sum((pts[:, :2] - p) ** 2, axis=1)
    m = d2 <= 0.025 ** 2
    if m.any():
        return float(np.quantile(pts[m, 2], 0.90))
    idx = int(np.argmin(d2))
    return float(pts[idx, 2])


def merge_tool_chain(fr_front: pg.Frame, sc_front: pg.Scene, seed_xy, seed_dir=None, exclude_xy=()):
    """Merge colinear touching/split pieces of a segmented tool (e.g. teal handle + thin shaft + peach tip)."""
    sxy = np.asarray(seed_xy, dtype=float)[:2]
    ex = [np.asarray(p, dtype=float)[:2] for p in exclude_xy if p is not None]
    best = min(sc_front.objects, key=lambda o: np.linalg.norm(np.array(o.xy) - sxy), default=None)
    if best is None:
        return np.zeros((0, 3)), np.zeros((0, 3))
    xyz_all, rgb_all = _obj_cloud(fr_front, sc_front, best.id)
    if len(xyz_all) < 6 or best.width >= 0.065:
        return xyz_all, rgb_all
    if seed_dir is not None:
        u = _unit(np.asarray(seed_dir, dtype=float)[:2])
    else:
        xy = xyz_all[:, :2]
        cov = np.cov((xy - xy.mean(0)).T) + np.eye(2) * 1e-9
        _, evec = np.linalg.eigh(cov)
        u = evec[:, 1]
    v = np.array([-u[1], u[0]])
    clouds, rgbs = [xyz_all], [rgb_all]
    # Iteratively chain pieces within 4.5cm gap of current cloud & aligned along tool axis
    changed = True
    used = {best.id}
    while changed:
        changed = False
        cur_xy = np.vstack(clouds)[:, :2]
        for o in sc_front.objects:
            if o.id in used or o.area > 0.011 or o.top > 0.065 or o.top < 0.012:
                continue
            oxy = np.array(o.xy)
            if any(np.linalg.norm(oxy - e) < 0.045 for e in ex):
                continue
            d = oxy - sxy
            if abs(float(d @ u)) >= 0.36 or abs(float(d @ v)) >= 0.14:
                continue
            cx, cr = _obj_cloud(fr_front, sc_front, o.id)
            if len(cx) == 0:
                continue
            # Tight lateral gate unless physically touching (< 2.8 cm) so hook L-bend merges
            dmin = float(np.min(np.linalg.norm(cur_xy[:, None, :] - cx[None, ::4, :2], axis=-1)))
            v_lim = 0.14 if dmin < 0.028 else 0.055
            if abs(float(d @ v)) < v_lim and dmin < 0.045:
                clouds.append(cx)
                rgbs.append(cr)
                used.add(o.id)
                changed = True
    return np.vstack(clouds), np.vstack(rgbs)




def find_held_peach_tip_rgbd(
    fr_front: pg.Frame, sc_front: pg.Scene, eef_xy, eef_z: float
) -> np.ndarray | None:
    """Locate the held hook's peach L-bend corner in world XY from elevated pre_lower RGB-D."""
    if fr_front is None or fr_front.depth is None or fr_front.rgb is None:
        return None
    d_mm = np.asarray(fr_front.depth, dtype=float).squeeze()
    if d_mm.size == 0 or not np.isfinite(d_mm).any():
        return None
    if float(np.nanmax(d_mm)) < 20.0:
        d_mm = d_mm * 1000.0
    world = pg.backproject(d_mm, fr_front.extrinsic, fr_front.K)
    a, b, c = sc_front.plane
    h = world[..., 2] - (a * world[..., 0] + b * world[..., 1] + c)
    eef_xy = np.asarray(eef_xy, dtype=float)[:2]
    r_ee = np.hypot(world[..., 0] - eef_xy[0], world[..., 1] - eef_xy[1])
    valid = (
        np.isfinite(h)
        & (h >= max(0.065, float(eef_z) - 0.055))
        & (h <= float(eef_z) + 0.055)
        & (r_ee >= 0.14)
        & (r_ee <= 0.38)
    )
    if sc_front.robot is not None and sc_front.robot.shape == h.shape:
        valid &= ~sc_front.robot
    rgb = np.asarray(fr_front.rgb, dtype=np.int16)
    rr, gg, bb = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    peach = valid & (rr > 155) & (rr - bb > 40) & (gg > 85) & (rr > 1.15 * gg)
    if int(peach.sum()) < 8:
        return None
    pts = world[peach][:, :2]
    return np.median(pts, axis=0)


def find_red_cube_rgbd(fr_front: pg.Frame, sc_front: pg.Scene, allow_height_only: bool = False) -> dict[str, Any] | None:
    """Fallback when the red cube touches a peg/tool so depth segmentation merges them."""
    if fr_front is None or fr_front.depth is None or fr_front.rgb is None:
        return None
    d_mm = np.asarray(fr_front.depth, dtype=float).squeeze()
    if d_mm.size == 0 or not np.isfinite(d_mm).any():
        return None
    if float(np.nanmax(d_mm)) < 20.0:
        d_mm = d_mm * 1000.0
    world = pg.backproject(d_mm, fr_front.extrinsic, fr_front.K)
    a, b, c = sc_front.plane
    h = world[..., 2] - (a * world[..., 0] + b * world[..., 1] + c)
    ok = (
        np.isfinite(h)
        & (world[..., 0] >= -0.48) & (world[..., 0] <= 0.40)
        & (world[..., 1] >= -0.45) & (world[..., 1] <= 0.45)
    )
    if sc_front.robot is not None and sc_front.robot.shape == h.shape:
        ok &= ~sc_front.robot
    rgb = np.asarray(fr_front.rgb, dtype=float)
    r, g, bch = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mgb = np.maximum(g, bch)
    mask = ok & (h >= 0.018) & (h <= 0.055) & (r > 60.0) & (r > 1.70 * np.maximum(mgb, 1.0)) & ((r - mgb) > 28.0)
    if int(mask.sum()) < 8 and allow_height_only:
        # Peg height is ~0.020m; cube top is ~0.040m (safe under grey lighting when no ramp/cue/ball)
        mask = ok & (h >= 0.029) & (h <= 0.050)
    if int(mask.sum()) < 8:
        return None
    lbl, n = ndimage.label(mask)
    best = None
    best_score = -1.0
    for idx in range(1, n + 1):
        m = lbl == idx
        cnt = int(m.sum())
        if cnt < 8:
            continue
        pts = world[m]
        hs = h[m]
        span = float(max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])))
        if span > 0.09:
            continue
        sc = float(cnt) - 120.0 * abs(float(np.quantile(hs, 0.90)) - 0.040)
        if sc > best_score:
            best_score = sc
            best = (pts, hs)
    if best is None:
        return None
    pts, hs = best
    return {
        "id": -1,
        "xy": [float(np.median(pts[:, 0])), float(np.median(pts[:, 1]))],
        "top": float(np.quantile(hs, 0.90)),
        "area": 0.0016,
        "length": 0.04,
        "width": 0.04,
        "yaw": 0.0,
        "shape": "box",
        "colour": "red",
    }


def classify_scene(fr_front: pg.Frame, sc_front: pg.Scene, sc_merged: pg.Scene) -> dict[str, Any]:
    """Identify cube, target, ball, ramp, cue, and tools from geometry-first detections."""
    objs = list(sc_merged.objects)
    target_cands = [o for o in objs if o.top <= 0.019 and 0.032 <= o.length <= 0.095 and 0.032 <= o.width <= 0.095]
    if not target_cands:
        sc_low = pg.detect(fr_front, **dict(MC_GEO_KW, h_min=0.003))
        target_cands = [o for o in sc_low.objects if o.top <= 0.019 and 0.032 <= o.length <= 0.095 and 0.032 <= o.width <= 0.095]

    def _target_score(o):
        col = o.colour.get("name", "")
        s = 0.0
        if col in ("purple", "magenta", "violet", "pink"):
            s += 2.0
        if o.shape == "round":
            s += 0.8
        s += 0.5 - 30.0 * abs(o.top - 0.008)
        return s

    target = max(target_cands, key=_target_score, default=None)

    ramp_cands = [o for o in objs if o.area > 0.011 and o.top > 0.055 and o.width > 0.085]
    ramp_obj = max(ramp_cands, key=lambda o: o.area, default=None)

    compact = [
        o for o in objs
        if o is not target and o is not ramp_obj
        and 0.028 <= o.length <= 0.095 and 0.028 <= o.width <= 0.095
        and 0.025 <= o.top <= 0.068 and (o.length / max(o.width, 1e-6)) < 1.8
    ]

    def _cube_score(o):
        col = o.colour.get("name", "")
        s = 0.0
        if col == "red":
            s += 2.5
        elif col in ("orange", "magenta") and o.top < 0.046:
            s += 0.8
        if col == "yellow":
            s -= 1.5
        if o.shape in ("box", "irregular"):
            s += 0.3
        s += 0.5 - 20.0 * abs(o.top - 0.040)
        return s

    cube = max(compact, key=_cube_score, default=None)

    def _ball_score(o):
        if o is cube:
            return -999.0
        col = o.colour.get("name", "")
        s = 0.0
        if col == "yellow":
            s += 2.5
        if o.shape == "round":
            s += 0.8
        if 0.035 <= o.top <= 0.065:
            s += 0.4
        return s

    ball_cands = [o for o in compact if o is not cube]
    ball = max(ball_cands, key=_ball_score, default=None)
    if ball is not None and _ball_score(ball) < 0.5:
        ball = None

    cue_cands = [
        o for o in objs
        if o is not ramp_obj and o is not cube and o is not target and o is not ball
        and o.top > 0.075 and o.length > 0.14 and o.width < 0.11
    ]
    cue_obj = max(cue_cands, key=lambda o: o.top, default=None)

    used_ids = {id(x) for x in (target, ramp_obj, cube, ball, cue_obj) if x is not None}
    tool_objs = [
        o for o in objs
        if id(o) not in used_ids and o.length >= 0.070 and o.top >= 0.012
    ]

    def _cloud_for(o):
        best_f = min(sc_front.objects, key=lambda f: np.linalg.norm(np.array(f.xy) - np.array(o.xy)), default=None)
        if best_f is not None and np.linalg.norm(np.array(best_f.xy) - np.array(o.xy)) < 0.06:
            xyz, rgb = _obj_cloud(fr_front, sc_front, best_f.id)
            if len(xyz) >= 6:
                return xyz, rgb
        return _heightmap_cloud(sc_front, o.xy, max(0.08, 0.6 * o.length)), None

    ramp_info = None
    if ramp_obj is not None:
        r_xyz, _ = _cloud_for(ramp_obj)
        ramp_info = extract_ramp_geometry(r_xyz, sc_front)
        if ramp_info:
            ramp_info["id"] = ramp_obj.id

    cue_info = None
    if cue_obj is not None:
        c_xyz, _ = _cloud_for(cue_obj)
        cue_info = extract_cue_geometry(c_xyz, cube_xy=cube.xy if cube else None)
        if cue_info:
            cue_info["id"] = cue_obj.id
            cue_info["xy"] = list(cue_obj.xy)
            cue_info["top"] = cue_obj.top

    tools = []
    for o in tool_objs:
        if o.area > 0.0045 and o.width > 0.070 and o.top < 0.065:
            sc_split = pg.detect(fr_front, **dict(MC_GEO_KW, expected_area=0.0026))
            near = [so for so in sc_split.objects if np.linalg.norm(np.array(so.xy) - np.array(o.xy)) < 0.12 and so.length >= 0.070]
            if len(near) >= 2:
                for so in near:
                    s_xyz, s_rgb = _obj_cloud(fr_front, sc_split, so.id)
                    tg = extract_tool_geometry(s_xyz, s_rgb)
                    if tg:
                        tg.update(id=o.id, xy=list(so.xy), top=so.top, length=so.length, width=so.width,
                                  colour=so.colour.get("name", "unknown"))
                        tools.append(tg)
                continue
        t_xyz, t_rgb = _cloud_for(o)
        tg = extract_tool_geometry(t_xyz, t_rgb)
        if tg:
            tg.update(id=o.id, xy=list(o.xy), top=o.top, length=o.length, width=o.width,
                      colour=o.colour.get("name", "unknown"))
            tools.append(tg)

    def _pack_simple(o):
        if o is None:
            return None
        return {"id": o.id, "xy": [float(o.xy[0]), float(o.xy[1])], "top": float(o.top),
                "area": float(o.area), "length": float(o.length), "width": float(o.width),
                "yaw": float(o.yaw), "shape": o.shape, "colour": o.colour.get("name", "unknown")}

    cube_out = _pack_simple(cube)
    if cube_out is None:
        cube_out = find_red_cube_rgbd(fr_front, sc_front, allow_height_only=(ramp_obj is None and cue_obj is None and ball is None))
    return {
        "cube": cube_out,
        "target": _pack_simple(target),
        "ball": _pack_simple(ball),
        "ramp": ramp_info,
        "cue": cue_info,
        "tools": tools,
        "n_objs": len(objs),
    }


def analyze_video(rgb: np.ndarray, depth: np.ndarray, eef: np.ndarray, gripper: np.ndarray,
                  extrinsics: np.ndarray, n_vid: int, joints: np.ndarray | None = None) -> dict[str, Any]:
    """Mechanically classify the demonstrated method from conditioning-video frames & kinematics."""
    if n_vid < 5:
        return {"method": "hook", "confidence": "low", "reasons": ["too few video frames"], "key_frames": [0]}

    g_w = gripper[:n_vid, 0] if gripper.ndim == 2 else gripper[:n_vid]
    eef_v = eef[:n_vid]
    ev = asr.gripper_events(g_w, closed=0.034, min_len=2)
    grasps = [t for t, k in ev if k == "grasp"]
    releases = [t for t, k in ev if k == "release"]

    dp = np.linalg.norm(np.diff(eef_v[:, :3], axis=0), axis=1)
    max_dp = float(np.nanmax(dp)) if len(dp) else 0.0
    max_pitch = float(np.nanmax(np.abs(eef_v[:, 4]))) if eef_v.shape[1] >= 5 else 0.0

    q0 = joints[0] if joints is not None and len(joints) > 0 else np.zeros(7)
    fr0 = pg.Frame(rgb=rgb[0], depth=depth[0].astype(float), extrinsic=extrinsics[0], K=None,
                   q=q0, eef=eef_v[0], finger=float(g_w[0]), cam="front", step=0)
    sc0 = pg.detect(fr0, **MC_GEO_KW)
    sc0_ns = pg.detect(fr0, **dict(MC_GEO_KW, split=False))
    info0 = classify_scene(fr0, sc0, sc0)

    cube0 = info0["cube"]
    ball0 = info0["ball"]
    ramp0 = info0["ramp"]
    cue0 = info0["cue"]

    has_grasp = len(grasps) > 0
    t_grasp = grasps[0] if has_grasp else None
    grasp_xyz = eef_v[t_grasp, :3].tolist() if t_grasp is not None else None
    post_max_z = float(np.nanmax(eef_v[t_grasp:, 2])) if t_grasp is not None else float(np.nanmax(eef_v[:, 2]))

    releases_after = [t for t in releases if t_grasp is None or t > t_grasp]
    has_release = len(releases_after) > 0
    t_rel = releases_after[0] if has_release else None
    rel_xyz = eef_v[t_rel, :3].tolist() if t_rel is not None else None

    grasped_role = "none"
    grasped_tool = None
    if grasp_xyz is not None:
        gxy = np.array(grasp_xyz[:2])
        best_d = 0.09
        if cube0 and np.linalg.norm(gxy - np.array(cube0["xy"])) < best_d:
            best_d = float(np.linalg.norm(gxy - np.array(cube0["xy"])))
            grasped_role = "cube"
        if ball0 and np.linalg.norm(gxy - np.array(ball0["xy"])) < best_d:
            best_d = float(np.linalg.norm(gxy - np.array(ball0["xy"])))
            grasped_role = "ball"
        if cue0 and np.linalg.norm(gxy - np.array(cue0["grasp_xy"])) < 0.11:
            grasped_role = "cue"
        for tl in info0["tools"]:
            d_t = min(np.linalg.norm(gxy - np.array(tl["grasp_xy"])),
                      np.linalg.norm(gxy - np.array(tl["xy"])))
            if d_t < 0.12 and grasped_role not in ("cube", "ball", "cue"):
                grasped_role = "tool"
                grasped_tool = tl

    reasons = []
    method = "hook"
    confidence = "medium"

    if grasp_xyz is not None and grasp_xyz[2] > 0.070 and max_dp > 0.020:
        method = "cue"
        confidence = "high"
        reasons.append(f"elevated grasp z={grasp_xyz[2]:.3f} + fast stroke max_dp={max_dp:.3f}")
    elif grasped_role == "ball" or (
        has_release and rel_xyz is not None and rel_xyz[2] > 0.038 and ramp0 is not None
        and np.linalg.norm(np.array(rel_xyz[:2]) - np.array(ramp0["xy"])) < 0.22
    ):
        method = "ball"
        confidence = "high"
        reasons.append(f"grasped={grasped_role}, released over ramp at z={rel_xyz[2] if rel_xyz else 0:.3f}")
    elif max_pitch > 0.22 and post_max_z > 0.13 and grasped_role != "cube":
        method = "scoop"
        confidence = "high"
        reasons.append(f"scoop tilt max_pitch={max_pitch:.2f} rad, lift z={post_max_z:.2f}")
    elif (not has_grasp and float(np.min(g_w)) > 0.032) or (
        grasped_role == "cube" and post_max_z < 0.065
    ) or (not has_grasp):
        if grasp_xyz is not None and post_max_z < 0.065:
            method = "gripper_push"
            confidence = "high"
            reasons.append(f"low close near cube z_max={post_max_z:.3f}")
        elif not has_grasp and float(np.min(g_w)) < 0.030:
            method = "gripper_push"
            confidence = "medium"
            reasons.append("closed gripper briefly for push")
        else:
            method = "gripper_push"
            confidence = "low"
            reasons.append("no tool grasp detected")
    elif grasped_role == "cube" and post_max_z >= 0.065:
        method = "grasp_putdown"
        confidence = "high"
        reasons.append(f"grasped cube and lifted z={post_max_z:.3f}")
    elif grasped_role == "tool" and grasped_tool is not None:
        # Original RoboMME has <= 4 objects (cube, target, 1 solid orange/red peg, no ramp/ball)
        if info0["n_objs"] <= 4 and len(info0["tools"]) == 1 and ball0 is None and ramp0 is None and grasped_tool["colour"] in ("red", "orange"):
            method = "peg_push"
            confidence = "high"
            reasons.append(f"single original peg L={grasped_tool['length']:.3f}, n={info0['n_objs']}")
        else:
            # Check whole unsplit tool geometry near grasp_xyz
            ns_match = min(sc0_ns.objects, key=lambda o: np.linalg.norm(np.array(o.xy) - np.array(grasp_xyz[:2])), default=None)
            kind_ns = grasped_tool["kind_geom"]
            if ns_match is not None and ns_match.area < 0.012:
                ns_xyz, ns_rgb = _obj_cloud(fr0, sc0_ns, ns_match.id)
                tg_ns = extract_tool_geometry(ns_xyz, ns_rgb)
                if tg_ns:
                    kind_ns = tg_ns["kind_geom"]
            if kind_ns == "hook":
                method = "hook"
                confidence = "medium" if len(info0["tools"]) > 1 else "high"
                reasons.append("tool L-bend geom=hook")
            elif kind_ns == "scoop":
                method = "scoop"
                confidence = "medium"
                reasons.append("tool wide pan geom=scoop")
            else:
                method = "poke"
                confidence = "low" if len(info0["tools"]) > 1 else "medium"
                reasons.append(f"straight tool geom={kind_ns}")
    else:
        method = "hook"
        confidence = "low"
        reasons.append(f"ambiguous grasp role={grasped_role}")

    cand_frames = [(0, "start")]
    if t_grasp is not None:
        cand_frames.extend([(max(0, t_grasp - 20), "pre-grasp"), (t_grasp, "grasp"), (min(n_vid - 1, t_grasp + 60), "action")])
    cand_frames.append((min(n_vid - 1, int(0.6 * n_vid)), "mid"))
    if t_rel is not None:
        cand_frames.append((t_rel, "release"))
    cand_frames.append((n_vid - 1, "end"))
    key_frames = asr.pick_key_frames(n_vid, cand_frames, max_frames=6)

    return {
        "method": method,
        "confidence": confidence,
        "grasp_xyz": grasp_xyz,
        "t_grasp": t_grasp,
        "t_release": t_rel,
        "release_xyz": rel_xyz,
        "max_dp": round(max_dp, 4),
        "max_pitch": round(max_pitch, 3),
        "post_max_z": round(post_max_z, 3),
        "grasped_role": grasped_role,
        "grasped_tool": grasped_tool,
        "vid_scene": {k: v for k, v in info0.items() if k != "ramp"} | (
            {"ramp": {k: v for k, v in ramp0.items() if k != "pts"}} if ramp0 else {"ramp": None}
        ),
        "key_frames": key_frames,
        "reasons": reasons,
    }
