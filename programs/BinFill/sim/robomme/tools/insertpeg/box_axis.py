#!/usr/bin/env python3
"""Estimate the hole axis of the InsertPeg box from one front depth frame and the camera calibration.

The box is an 8 cm cube with a square hole along its local x axis, standing on the table with its top at 0.08 m and
yawed so that the hole axis is within about 20 degrees of world y (task rule). The top face is a square: the
orientation of its minimum-area bounding rectangle gives the box yaw modulo 90 degrees, and the hole axis is the
square's edge direction closest to world y.

Usage: box_axis.py <layout dump dir> [...]   (prints the estimate for the reset frame)
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from perception import backproject  # noqa: E402

TOP_Z = (0.07, 0.095)   # m; height band of the box's top face (top at 0.08 m)


def box_axis(depth_mm, extrinsic, box_xy, radius=0.075):
    """Fit the box top face and return its hole axis.

    Args:
        depth_mm: Front depth image in millimetres.
        extrinsic: Front camera extrinsic (3x4, world to camera).
        box_xy: Approximate box centre in world coordinates (m); only x and y are used.
        radius: Search radius around box_xy in metres.

    Returns:
        (centre_xy, axis, angle_deg, n_points): the top-face centre (m, base frame), the unit hole axis in xy
        with positive y, the angle of the axis from world y in degrees (positive when the axis leans toward +x
        as y grows), and the number of top-face points; None if fewer than 20 points are found.
    """
    w = backproject(depth_mm, extrinsic)
    z = w[..., 2]
    m = np.isfinite(z) & (z > TOP_Z[0]) & (z < TOP_Z[1]) & (np.linalg.norm(w[..., :2] - np.asarray(box_xy)[:2], axis=-1) < radius)
    pts = w[m][:, :2]
    if len(pts) < 20:
        return None
    # Minimum-area bounding rectangle of the top-face points over rotations in 1-degree steps.
    best = None
    for deg in np.arange(-45.0, 45.0, 1.0):
        t = np.deg2rad(deg)
        R = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
        q = pts @ R.T
        lo, hi = q.min(0), q.max(0)
        area = np.prod(hi - lo)
        if best is None or area < best[0]:
            best = (area, deg, (lo + hi) / 2, R)
    _, deg, c_rot, R = best
    centre = R.T @ c_rot
    # The square's edges run along the rows of R; the hole axis is the one closest to world y.
    e1, e2 = R[0], R[1]
    axis = e1 if abs(e1[1]) > abs(e2[1]) else e2
    axis = axis if axis[1] > 0 else -axis
    ang = float(np.degrees(np.arctan2(axis[0], axis[1])))     # + : the axis leans toward +x as y grows
    return centre, axis, ang, int(len(pts))


if __name__ == "__main__":
    for a in sys.argv[1:]:
        d = Path(a)
        meta = json.loads((d / "meta.json").read_text())
        comp = json.loads((d / "compiled.json").read_text())
        reg = {r["id"]: r for r in json.loads((d / "regions.json").read_text())}
        b = reg[comp["box"]]["centre"]
        res = box_axis(np.load(d / "depth.npy"), np.array(meta["front_camera_extrinsic_list_last"]), b)
        if res is None:
            print(d.name, "no top face")
            continue
        c, ax, ang, n = res
        print(d.name, f"region centre ({b[0]:+.3f},{b[1]:+.3f}) top-face centre ({c[0]:+.3f},{c[1]:+.3f}) axis {np.round(ax, 3).tolist()} "
              f"angle {ang:+.1f} deg, {n} pts, side {comp['side']}")
