"""Tracking flat target disks that move on the table, and reading their highlight, from the front and wrist RGB-D
cameras (RoboMME-Plus, shared module).

Written for RoboMME-Plus SwingXtimes (tasks/swingxtimes_plus.py); usable by any task whose targets are flat disks on
the table (RoboMME "target" rings, 8 cm across) that may move while the robot works.

What the released SwingXtimes Plus demonstrations show (work/ana/, front + wrist depth of every frame, no simulator
start):
  - two ring targets, radius 0.04 m, surface at z 0.008-0.009 m; their pixels in the 0.003-0.016 m band cover
    0.0049-0.0056 m^2 in 5 mm cells (both cameras) when unoccluded; the button's base plate is also flat (0.0036-0.0043
    m^2 in the wrist view, mostly hidden by the cap in the front view) and is excluded by position;
  - a target "dodges" the approaching cube: it slides ~4-7 cm in 4 steps (~16 mm/step), at least ~16 steps after
    the previous dodge, 0-4 times per visit;
  - a counted visit draws the target as red/white rings (red share 0.5-0.65 of the ring pixels, saturation ~0.97)
    on a disk that is 1.5-2 mm higher (front 8.7 -> 10.2 mm, wrist 8.0 -> 10.0 mm median), for ~20-40 steps. The
    height change does not depend on the lighting (medium demo: dark scene with moving coloured light spots, where a
    red light spot on a white ring gives saturation ~0.3, not ~0.97).

Detection (no model call): flat pixels (DISK_BAND) of both cameras, back-projected to 5 mm world cells, grouped into
blobs. A disk's centre is fitted to its visible cells with the known radius: among centres that keep the fewest
cells outside R + TOL, the one nearest the prediction (a partly hidden disk then stays where it was rather than
following the centroid of its visible part). Tracking: one track per named disk, nearest blob within a gate that
grows while it is unseen.
"""
from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage

from perception import K_DEFAULT, backproject

DISK_BAND = (0.003, 0.016)  # m; heights of disk-surface pixels (surface 0.008-0.010 m)
DISK_R = 0.04
TOL = 0.006                 # m; cells within DISK_R + TOL of a centre belong to the disk
CELL = 0.005
MIN_AREA = 0.0008           # m^2; smaller flat blobs are not used (an almost hidden disk coasts)
X_RANGE = (-0.45, 0.35)
Y_MAX = 0.45
GATE = 0.09                 # m; a blob farther than this from a track's prediction is not its disk ...
GATE_GROW = 0.004           # ... plus this per unseen step
GATE_MAX = 0.20
STILL_EPS = 0.003           # m of motion over STILL_WIN steps below which a disk is still
STILL_WIN = 5
HL_R = 0.03                 # m; ring pixels used for the highlight reading (inside the disk, away from its rim)
RED_SAT = 0.6
RED_VAL = 0.12


def _cam(o, cam):
    if cam == "wrist":
        dep, ext, K = getattr(o, "wrist_depth", None), getattr(o, "wrist_extrinsic", None), getattr(o, "wrist_K", None)
        rgb = getattr(o, "wrist", None)
    else:
        dep, ext, K, rgb = getattr(o, "depth", None), getattr(o, "extrinsic", None), None, getattr(o, "rgb", None)
    if dep is None or ext is None:
        return None
    dep = np.asarray(dep, dtype=float)
    if dep.ndim == 3:
        dep = dep[..., 0]
    K = K_DEFAULT if K is None else np.asarray(K, dtype=float)
    return rgb, backproject(dep, np.asarray(ext, dtype=float), K)


def flat_cells(o, exclude=(), cams=("front", "wrist"), world=None):
    """World xy cells (indices of CELL) of flat disk-height pixels of both cameras, minus `exclude` discs.

    Args:
        o: StepObs.
        exclude: (xy, radius) discs whose pixels are ignored (the button, the gripper's fingers when low).
        world: optional dict cam -> back-projected world image (reused by the caller).

    Returns:
        A set of (i, j) cell indices.
    """
    cells = set()
    for cam in cams:
        w = (world or {}).get(cam)
        if w is None:
            c = _cam(o, cam)
            if c is None:
                continue
            w = c[1]
        z = np.nan_to_num(w[..., 2], nan=-1.0)
        x = np.nan_to_num(w[..., 0], nan=9.0)
        y = np.nan_to_num(w[..., 1], nan=9.0)
        m = (z > DISK_BAND[0]) & (z < DISK_BAND[1]) & (x > X_RANGE[0]) & (x < X_RANGE[1]) & (np.abs(y) < Y_MAX)
        pts = np.stack([x[m], y[m]], -1)
        for xy, r in exclude:
            if len(pts):
                pts = pts[np.linalg.norm(pts - np.asarray(xy, dtype=float)[:2], axis=1) > r]
        if len(pts):
            cells.update(map(tuple, np.floor(pts / CELL).astype(int)))
    return cells


def flat_blobs(cells, min_area=MIN_AREA):
    """Group cells into blobs: dicts xy (mean), area (m^2), pts (cell centres, (n, 2))."""
    if not cells:
        return []
    idx = np.array(sorted(cells))
    lo = idx.min(0)
    grid = np.zeros(tuple(idx.max(0) - lo + 1), bool)
    grid[idx[:, 0] - lo[0], idx[:, 1] - lo[1]] = True
    lab, n = ndimage.label(grid, structure=np.ones((3, 3)))
    out = []
    for k in range(1, n + 1):
        ij = np.argwhere(lab == k)
        area = len(ij) * CELL ** 2
        if area < min_area:
            continue
        pts = (ij + lo + 0.5) * CELL
        out.append({"xy": pts.mean(0), "area": area, "pts": pts})
    return out


def fit_centre(pts, prior, r=DISK_R, tol=TOL, span=0.05, step=0.0025):
    """Centre of a disk of radius r from its visible cells: fewest cells outside r + tol, then nearest `prior`.

    Returns:
        (centre xy, cells outside, cells inside).
    """
    pts = np.asarray(pts, dtype=float)
    base = pts.mean(0)
    g = np.arange(-span, span + 1e-9, step)
    cx, cy = np.meshgrid(base[0] + g, base[1] + g, indexing="ij")
    cand = np.stack([cx.ravel(), cy.ravel()], -1)
    d = np.linalg.norm(cand[:, None, :] - pts[None], axis=-1)
    outside = (d > r + tol).sum(1)
    best = outside.min()
    ok = cand[outside <= best]
    pr = base if prior is None else np.asarray(prior, dtype=float)
    c = ok[np.argmin(np.linalg.norm(ok - pr, axis=1))]
    return c, int(best), int(len(pts) - best)


class DiskTrack:
    def __init__(self, name, xy, step=0):
        self.name = name
        self.xy = np.asarray(xy, dtype=float)
        self.seen_step = step
        self.hist = [(step, self.xy.copy())]
        self.area = 0.0


class DiskTracker:
    """Named flat disks (e.g. {"right": xy, "left": xy}) followed through the front and wrist RGB-D frames."""

    def __init__(self, disks: dict, exclude=(), log=None):
        self.tracks = {k: DiskTrack(k, v) for k, v in disks.items()}
        self.exclude = list(exclude)
        self.log = log
        self.step = 0
        self.events = []

    def pos(self, name):
        return self.tracks[name].xy.copy()

    def unseen(self, name) -> int:
        return self.step - self.tracks[name].seen_step

    def moved(self, name, win=STILL_WIN) -> float:
        """Distance the disk moved over the last `win` steps (m)."""
        h = self.tracks[name].hist
        old = [xy for s, xy in h if s <= self.step - win]
        ref = old[-1] if old else h[0][1]
        return float(np.linalg.norm(self.tracks[name].xy - ref))

    def still_steps(self, name, eps=STILL_EPS) -> int:
        """Number of steps the disk has stayed within `eps` of its current position."""
        t = self.tracks[name]
        n = 0
        for s, xy in reversed(t.hist):
            if np.linalg.norm(xy - t.xy) > eps:
                return self.step - s - 1
            n = self.step - s
        return n

    def observe(self, o, tcp=None):
        """Update every track from one observation; returns the blobs used (for the trace)."""
        self.step = int(o.step)
        ex = list(self.exclude)
        if tcp is not None and tcp[2] < 0.06:
            ex.append((np.asarray(tcp)[:2], 0.05))          # low fingers reach into the disk band
        blobs = flat_blobs(flat_cells(o, ex))
        used = {}
        names = sorted(self.tracks, key=lambda k: self.unseen(k))
        for name in names:
            t = self.tracks[name]
            gate = min(GATE + GATE_GROW * self.unseen(name), GATE_MAX)
            best = None
            for i, b in enumerate(blobs):
                if i in used:
                    continue
                c, out, inn = fit_centre(b["pts"], t.xy)
                if inn * CELL ** 2 < MIN_AREA:
                    continue
                d = float(np.linalg.norm(c - t.xy))
                # a blob nearer another track's disk belongs to it
                if any(float(np.linalg.norm(c - u.xy)) < d - 0.02 for k, u in self.tracks.items() if k != name):
                    continue
                if d < gate and (best is None or d < best[0]):
                    best = (d, i, c, inn * CELL ** 2)
            if best is not None:
                used[best[1]] = name
                t.xy = best[2]
                t.area = best[3]
                t.seen_step = self.step
            t.hist.append((self.step, t.xy.copy()))
            if len(t.hist) > 200:
                t.hist = t.hist[-200:]
        return [{"xy": np.round(b["xy"], 3).tolist(), "area": round(b["area"] * 1e4, 1),
                 "track": used.get(i)} for i, b in enumerate(blobs)]

    def snapshot(self) -> dict:
        return {k: {"xy": np.round(t.xy, 4).tolist(), "unseen": self.unseen(k), "area": round(t.area * 1e4, 1)}
                for k, t in self.tracks.items()}


def _hsv(rgb):
    hsv = np.array(Image.fromarray(np.ascontiguousarray(rgb)).convert("HSV")).astype(np.float64)
    return hsv[..., 0] * 360 / 255, hsv[..., 1] / 255, hsv[..., 2] / 255


def highlight_reading(o, xy, r=HL_R):
    """Read a disk's highlight in both cameras: per camera the number of disk-surface pixels within r of `xy`, their
    median height (m) and the share of saturated red among them.

    Returns:
        {cam: {"n": int, "z": float or None, "red": float or None}}
    """
    out = {}
    for cam in ("front", "wrist"):
        c = _cam(o, cam)
        if c is None or c[0] is None:
            continue
        rgb, w = c
        z = np.nan_to_num(w[..., 2], nan=-1.0)
        d = np.linalg.norm(np.nan_to_num(w[..., :2], nan=9.0) - np.asarray(xy, dtype=float)[:2], axis=-1)
        m = (d < r) & (z > DISK_BAND[0]) & (z < DISK_BAND[1])
        n = int(m.sum())
        if n < 8:
            out[cam] = {"n": n, "z": None, "red": None}
            continue
        H, S, V = _hsv(rgb)
        red = ((H < 15) | (H > 340)) & (S > RED_SAT) & (V > RED_VAL)
        out[cam] = {"n": n, "z": float(np.median(z[m])), "red": float(red[m].mean())}
    return out
