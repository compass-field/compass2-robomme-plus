#!/usr/bin/env python3
"""Fit the RouteStick row of targets and sticks to the reset regions and decode the demonstrated route.

Evidence tools of the compile step. The task field reuses the red-pixel count at run time.

Only observations are read: front RGB, front depth, the camera extrinsic, the reset region table and the
proprioceptive stick-tip position at reset (eef_state). No simulator attribute.

Layout (RouteStick.py:201-331, layout constants from the source): 9 slots in one straight row, spacing
0.07 m, rotated by an unknown angle in [-30, 30] deg. Even slots 0,2,4,6,8 are flat grey/white disks
(radius 0.02 m, the route targets, ids 0..4 = slot / 2); odd slots 1,3,5,7 carry upright sticks
(0.10 m tall, footprint 0.03 m along the row x 0.06 m across it). Slot index grows toward world +y
(image right; the robot's left).

Demonstration (RouteStick.py:376-438, subgoal_planner_func.py:1322-1384): the planner moves the tip from
target to neighbouring target at z 0.07 along a quadratic Bezier whose control point is 0.20 m off the
chord: the arc passes the stick ~0.10 m to one side. The evaluator (RouteStick.py:560-612) requires the
average cross product  l x (tip_xy - A)  over the tip trace of a move A -> B (l = B - A) to have the
demonstrated sign; positive = "clockwise" in the source's naming = the arc lies to the LEFT of the travel
direction. Each move's `side` is stored as +1 (left of travel) or -1 (right of travel).

Two independent trackers over the demo frames:
  tip : geometric. Static background = per-pixel farthest depth over the demo; foreground = pixels at least
        1 cm in front of it; the largest foreground component over the table is the arm, its lowest
        points are the stick tip. Visits: tip within VISIT_XY of a target. Side of a move: sign of the
        mean cross product of the tip track between leaving A and reaching B (the evaluator's own test).
  red : rendered cue. The benchmark draws a target red for 40 steps while the tip is within 0.03 m of it
        (RouteStick.py:645-663). Order of red onsets on the five targets. Gives the order only, no side.
Usage: route.py <layout dump dir> [...]
Writes route.json, route.txt (text for the compile step) and the tracker sheet route_sheet.jpg (enlarged reset
frame with numbered targets and the decoded tip track) into each episode directory, plus demo_sheet.jpg, a
JPEG copy of the demonstration contact sheet demo_sheet.png when present.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from perception import backproject, project  # noqa: E402

SPACING = 0.07           # m, slot spacing (RouteStick.py:203)
DISK_Z = 0.015           # m, disk top (centre z 0.01, thickness 0.01)
STICK_TOP = 0.10         # m, stick height
DEMO_Z = 0.07            # m, planner height (subgoal_planner_func.py:1377)
VISIT_XY = 0.02          # m; tip track: a tip within this xy distance of a target is a visit (evaluator: 0.03)
RED_MIN = 10             # red disk-height pixels for a lit target (same rule as PatternLock; calibrated on frames)


def _rc(r):
    """Return (centre, half_extent) of a region dict or a detected region object as float arrays."""
    c = r["centre"] if isinstance(r, dict) else r.centre
    h = r["half_extent"] if isinstance(r, dict) else r.half_extent
    return np.array(c, dtype=float), np.array(h, dtype=float)


def fit_row(regions, tip_xy=None):
    """Fit the 9-slot row to the reset regions.

    Sticks are raised regions with top 0.08-0.12 m and half-height above 0.035 m; disks have their top below
    0.035 m. A stick region can absorb a neighbouring disk (merged blob); its centre is still used as a stick.

    Args:
        regions: Reset region table (region dicts or detected region objects).
        tip_xy: Optional stick-tip xy at reset, added to the points of the line fit.

    Returns:
        (slots, u, info): slot positions (9, 3) in metres in the base frame (z = DISK_Z), the unit row
        direction in which the slot index increases, and fit statistics.

    Raises:
        RuntimeError: If too few row objects are found or no slot assignment explains them.
    """
    sticks, disks = [], []
    for r in regions:
        c, h = _rc(r)
        if c[0] < -0.40:                      # robot base side, not part of the row
            continue
        if 0.08 < c[2] < 0.125 and h[2] > 0.035 and max(h[0], h[1]) < 0.06:
            sticks.append(c[:2])
        elif c[2] < 0.035 and h[2] < 0.02 and max(h[0], h[1]) < 0.03:
            disks.append(c[:2])
    pts = [*sticks, *disks] + ([tip_xy] if tip_xy is not None else [])
    P = np.array(pts)
    if len(P) < 3:
        raise RuntimeError(f"too few row objects ({len(sticks)} sticks, {len(disks)} disks)")
    m = P.mean(0)
    _, _, vt = np.linalg.svd(P - m)
    u = vt[0] / np.linalg.norm(vt[0])
    if u[1] < 0:
        u = -u                                # slot index grows toward +y
    # 1-D coordinates along u: sticks sit at odd slots and disks at even slots, t = t0 + k * SPACING.
    best = None
    for k0 in range(-8, 9):                   # slot index of the first stick
        if not sticks:
            break
        t_s = (np.array(sticks) - m) @ u
        t0 = np.min(t_s) - k0 * SPACING
        ks = np.round((t_s - t0) / SPACING)
        if np.any(ks % 2 != 1) or ks.min() < 1 or ks.max() > 7:
            continue
        td = (np.array(disks) - m) @ u if disks else np.zeros(0)
        kd = np.round((td - t0) / SPACING)
        if len(kd) and (np.any(kd % 2 != 0) or kd.min() < 0 or kd.max() > 8):
            continue
        # Refine t0 by least squares over all matched points.
        t_all = np.concatenate([t_s, td])
        k_all = np.concatenate([ks, kd])
        t0r = float(np.mean(t_all - k_all * SPACING))
        perp = np.array([-u[1], u[0]])
        res = np.abs(np.concatenate([t_all - (t0r + k_all * SPACING), (P[:len(t_all)] - m) @ perp]))
        cand = (float(res.max()), k0, t0r, ks, kd)
        # Prefer the placement that explains every object with the smallest residual; ties -> the one that
        # centres the observed objects in the 9 slots.
        if best is None or cand[0] < best[0] - 1e-4:
            best = cand
    if best is None:
        raise RuntimeError("no slot assignment explains the sticks and disks")
    resid, k0, t0, ks, kd = best
    perp = np.array([-u[1], u[0]])
    off = float(np.mean((P - m) @ perp))
    base = m + off * perp
    slots = np.array([base + (t0 + k * SPACING) * u for k in range(9)])
    info = {"n_sticks": len(sticks), "n_disks": len(disks), "stick_slots": sorted(int(k) for k in ks),
            "disk_slots": sorted(int(k) for k in kd), "max_resid": round(resid, 4),
            "angle_deg": round(float(np.degrees(np.arctan2(-u[0], u[1]))), 1)}
    return np.concatenate([slots, np.full((9, 1), DISK_Z)], axis=1), u, info


def _red_mask(rgb):
    """Return a boolean mask of the saturated red pixels (the benchmark's target highlight)."""
    hsv = np.array(Image.fromarray(np.ascontiguousarray(rgb)).convert("HSV")).astype(float)
    h, s, v = hsv[..., 0] * 360 / 255, hsv[..., 1] / 255, hsv[..., 2] / 255
    return ((h < 15) | (h > 345)) & (s > 0.5) & (v > 0.25)


def red_counts(rgb, world, targets):
    """Count the red pixels at disk height (z < 0.035 m) within 2.6 cm of each target centre."""
    near_z = np.nan_to_num(world[..., 2], nan=9.0) < 0.035
    xy = np.nan_to_num(world[..., :2], nan=9.0)
    red = _red_mask(rgb) & near_z
    return [int(np.sum(red & (np.linalg.norm(xy - c[:2], axis=-1) < 0.026))) for c in targets]


def tip_track(depth_frames, extrinsic, slots):
    """Return the stick tip per frame (m, base frame), or None where no tip is found.

    The tip is the mean of the lowest points of the largest foreground component near the row; the
    background is the per-pixel farthest depth over all frames (depth in millimetres).
    """
    D = np.stack([np.asarray(d, dtype=np.float64).squeeze() for d in depth_frames])
    D[D <= 0] = np.inf
    bg = np.max(np.where(np.isfinite(D), D, -1), axis=0)
    centre = slots[4, :2]
    tips = []
    for d in D:
        dd = np.where(np.isfinite(d), d, 0)
        world = backproject(dd, extrinsic)
        z = np.nan_to_num(world[..., 2], nan=-1)
        xy = np.nan_to_num(world[..., :2], nan=9.0)
        fg = (dd > 0) & (dd < bg - 10) & (z > 0.02) & (z < 0.30) & \
             (np.linalg.norm(xy - centre, axis=-1) < 0.45) & (world[..., 0] > -0.40)
        lab, n = ndimage.label(fg)
        if n == 0:
            tips.append(None)
            continue
        sizes = ndimage.sum(fg, lab, range(1, n + 1))
        comp = lab == (int(np.argmax(sizes)) + 1)
        if sizes.max() < 15:
            tips.append(None)
            continue
        zz = z[comp]
        pts = world[comp]
        low = pts[zz <= zz.min() + 0.006]
        tips.append(low.mean(0))
    return tips


def decode(rgb_frames, depth_frames, extrinsic, slots):
    """Run both trackers over the demonstration frames.

    Returns:
        Dict with tracker A (`route_tip`, `visit_frames`, `sides`, `side_info`), tracker B (`route_red`,
        `red_frames`) and the per-frame tip positions (`tips`).
    """
    # The last frame is the episode's start state: after the demo the robot is reset and put back on the first
    # target in "NO RECORD" stages whose frames are dropped (RouteStick.py:403-422), so the tip jumps there.
    rgb_frames, depth_frames = rgb_frames[:-1], depth_frames[:-1]
    targets = slots[0::2]
    tips = tip_track(depth_frames, extrinsic, slots)
    # Tracker A, visits: the tip below 0.10 m and within VISIT_XY of a target.
    seq, frames = [], []
    for f, tp in enumerate(tips):
        if tp is None or tp[2] > 0.10:
            continue
        d = np.linalg.norm(targets[:, :2] - tp[:2], axis=1)
        k = int(d.argmin())
        if d[k] < VISIT_XY and (not seq or seq[-1] != k):
            seq.append(k)
            frames.append(f)
    # Tracker A, sides: the evaluator's cross-product test on the tip track of each move A -> B.
    sides, side_info = [], []
    for m in range(len(seq) - 1):
        A, B = targets[seq[m], :2], targets[seq[m + 1], :2]
        l = B - A
        f0 = frames[m]
        # Tip samples from the visit of A up to and including the visit of B.
        seg = [tp for tp in tips[f0:frames[m + 1] + 1] if tp is not None]
        cross = [float(l[0] * (tp[1] - A[1]) - l[1] * (tp[0] - A[0])) for tp in seg]
        perp = np.array([-l[1], l[0]]) / (np.linalg.norm(l) + 1e-9)
        lat = [float((tp[:2] - (A + B) / 2) @ perp) for tp in seg]
        mean_c = float(np.mean(cross)) if cross else 0.0
        sides.append(1 if mean_c > 0 else -1)
        side_info.append({"mean_cross": round(mean_c, 5), "max_lateral": round(max(lat, key=abs), 3) if lat else 0.0,
                          "n": len(seg)})
    # Tracker B: onsets of the red target highlight.
    red_seq, red_frames, lit_prev = [], [], np.zeros(5, bool)
    for f, (rgb, dep) in enumerate(zip(rgb_frames, depth_frames)):
        world = backproject(np.asarray(dep).squeeze(), extrinsic)
        lit = np.array(red_counts(rgb, world, targets)) >= RED_MIN
        for k in np.where(lit & ~lit_prev)[0]:
            if not red_seq or red_seq[-1] != int(k):
                red_seq.append(int(k))
                red_frames.append(f)
        lit_prev = lit
    return {"route_tip": seq, "visit_frames": frames, "sides": sides, "side_info": side_info,
            "route_red": red_seq, "red_frames": red_frames,
            "tips": [None if t is None else np.round(t, 4).tolist() for t in tips]}


def check_route(route, sides=None):
    """Return the route rules violated by a target sequence (and its sides, if given); empty if valid."""
    errs = []
    if len(route) < 2:
        errs.append("fewer than 2 targets")
    if any(not 0 <= r <= 4 for r in route):
        errs.append("target id out of range")
    elif any(abs(a - b) != 1 for a, b in zip(route[:-1], route[1:])):
        errs.append("consecutive targets not neighbours")
    if sides is not None and len(sides) != len(route) - 1:
        errs.append("one side per move needed")
    return errs


def side_word(a, b, s):
    """Image-frame description of a move's arc side (camera looks at the robot: image top = robot side)."""
    # Travel along +slot (image right) with the arc left of travel (+1) puts the arc toward the robot (image top).
    up = (b > a) == (s > 0)
    return "far side (toward the robot, image top)" if up else "near side (toward the camera, image bottom)"


def sheet(rgb, slots, tips, route, extrinsic, scale=3):
    """Render the tracker sheet: the enlarged reset frame with targets, sticks and the demonstrated tip path."""
    uv = project(slots, extrinsic)
    im = Image.fromarray(rgb).resize((256 * scale, 256 * scale), Image.NEAREST)
    dr = ImageDraw.Draw(im)
    pts = [project(np.asarray(t)[None], extrinsic)[0] * scale for t in tips if t is not None]
    for a, b in zip(pts[:-1], pts[1:]):
        dr.line([tuple(a), tuple(b)], fill=(0, 255, 255), width=2)
    for k in range(0, 9, 2):
        x, y = uv[k] * scale
        dr.ellipse([x - 5, y - 5, x + 5, y + 5], outline=(255, 255, 0), width=2)
        dr.text((x - 4, y + 8), f"T{k // 2}", fill=(255, 255, 0))
    for k in range(1, 9, 2):
        x, y = uv[k] * scale
        dr.text((x - 4, y + 8), f"s{k // 2}", fill=(255, 0, 255))
    dr.text((6, 6), "cyan: demonstrated stick-tip path; T0..T4 targets; s0..s3 sticks; route " +
            "->".join(f"T{r}" for r in route), fill=(255, 255, 255))
    return im


def main():
    """Fit the row and run both trackers on every layout dump given on the command line."""
    for d in map(Path, sys.argv[1:]):
        meta = json.loads((d / "meta.json").read_text())
        ext = np.array(meta["front_camera_extrinsic_list_last"], dtype=float).reshape(3, 4)
        regions = json.loads((d / "regions.json").read_text())
        start_tip = np.array(meta["eef_state_list_last"][:3])
        slots, u, rinfo = fit_row(regions)
        targets = slots[0::2]
        demo = np.load(d / "demo.npz")
        res = decode(demo["rgb"], demo["depth"], ext, slots)
        ds = np.linalg.norm(targets[:, :2] - start_tip[:2], axis=1)
        res.update(slots=np.round(slots, 4).tolist(), u=np.round(u, 4).tolist(), row=rinfo,
                   n_frames=int(len(demo["rgb"])), start=int(ds.argmin()), start_dist=round(float(ds.min()), 4),
                   tip_errors=check_route(res["route_tip"], res["sides"]), red_errors=check_route(res["route_red"]))
        (d / "route.json").write_text(json.dumps(res))
        rt = res["route_tip"]
        lines = [f"row: 5 targets T0..T4 (left to right in the image) with 4 sticks s0..s3 between them "
                 f"(see route_sheet.jpg); fit {rinfo}",
                 f"robot stick tip at reset: on target T{res['start']} ({res['start_dist'] * 100:.1f} cm)",
                 f"demonstration: {res['n_frames']} frames",
                 f"tracker A (stick-tip geometry): targets in order of visit {['T%d' % r for r in rt]} at demo frames "
                 f"{res['visit_frames']}" + (f"; check: {', '.join(res['tip_errors'])}" if res['tip_errors'] else "")]
        for m, (s, si) in enumerate(zip(res["sides"], res["side_info"])):
            lines.append(f"  move {m + 1}: T{rt[m]} -> T{rt[m + 1]}: arc on the {side_word(rt[m], rt[m + 1], s)}, "
                         f"largest distance from the line between the two targets {abs(si['max_lateral']) * 100:.1f} cm")
        lines.append(f"tracker B (red target highlight): targets in order of lighting "
                     f"{['T%d' % r for r in res['route_red']]} at demo frames {res['red_frames']}"
                     + (f"; check: {', '.join(res['red_errors'])}" if res['red_errors'] else ""))
        (d / "route.txt").write_text("\n".join(lines) + "\n")
        rgb0 = np.array(Image.open(d / "front.png").convert("RGB"))
        sheet(rgb0, slots, res["tips"], rt, ext).convert("RGB").save(d / "route_sheet.jpg", quality=88)
        if (d / "demo_sheet.png").exists():
            Image.open(d / "demo_sheet.png").convert("RGB").save(d / "demo_sheet.jpg", quality=88)
        print(f"{d.name}: row {rinfo} start T{res['start']} tip {rt}{res['visit_frames']} sides {res['sides']} "
              f"{[si['max_lateral'] for si in res['side_info']]} red {res['route_red']}{res['red_frames']} "
              f"errs {res['tip_errors']} {res['red_errors']}", flush=True)


if __name__ == "__main__":
    main()
