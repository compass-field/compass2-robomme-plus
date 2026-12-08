"""Tracking a flat bullseye placement target that may move over the table, from the front and wrist RGB-D cameras
(RoboMME-Plus, shared module).

Written for RoboMME-Plus PickXtimes (tasks/pickxtimes_plus.py). The target is the RoboMME purple-and-white bullseye
disk (outer radius R = 4 cm, 5 mm thick; purple rings at r in [0, 0.2R], [0.4R, 0.6R], [0.8R, R], white between).

What the released Plus demonstrations show (work/ana/, no simulator start):
  - easy: the disk stands still all episode (as in the original task);
  - medium / hard: from the first step the disk glides along a closed loop over the table (period ~160 / ~120 steps,
    ~3-8 mm per step, the loop ~25-30 cm by ~13-16 cm), as long as the cube is not lying on it; it stops when the cube
    is put down onto it and starts again when the cube is lifted off it;
  - top at z 0.008 m in depth; hue 282 degrees (sat > 0.6) on wood and on the marble table.

Detection (no model call): purple pixels at table height (z < 0.016 m) from each camera are back-projected to the table
plane; the disk centre is the point that puts the most pixels inside the purple bands (robust grid search, then a
fine search), so a disk partly hidden by the cube, the fingers or the arm is still centred. The wrist camera's fit is
preferred when it sees enough of the disk. Tracking: a constant-velocity filter over the recent fits gives the position,
the velocity, the prediction a few steps ahead and whether the disk is still.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from perception import K_DEFAULT, backproject

R_DISK = 0.04               # m; outer radius of the bullseye (RoboMME: radius = 2 x cube half size)
HUE = 282.0                 # degrees; purple of the rings (RGB 160, 32, 240)
HUE_TOL = 28.0
SAT_MIN = 0.35
VAL_MIN = 0.20
Z_MAX = 0.016               # m; disk top 0.005-0.009 m; a cube's purple-lit face stands higher
X_RANGE = (-0.42, 0.34)
Y_MAX = 0.40
MIN_PTS = 12                # purple pixels needed for a fit
MAX_PTS = 400
BAND_TOL = 0.0025           # m; slack of a pixel outside its band (depth and pixel footprint)
COARSE, COARSE_STEP = 0.045, 0.003
FINE, FINE_STEP = 0.004, 0.0004
HIST = 8                    # fits used for the velocity
STILL_V = 0.0012            # m/step; slower than this the disk is still
INL_MIN = 0.7               # fraction of the purple pixels inside the fitted bands
COVER_MIN = 0.4             # fraction of the outer ring's directions with pixels (a partly hidden disk biases the fit)
JUMP = 0.08                 # m; a fit farther than this from the prediction is a different blob (unless seen again)


def _bands(R):
    return np.array([[0.0, 0.2 * R], [0.4 * R, 0.6 * R], [0.8 * R, R]])


def purple_points(rgb, depth_mm, E, K=None, hue=HUE):
    """World xy of the disk's purple pixels in one RGB-D frame (empty array if none)."""
    if rgb is None or depth_mm is None or E is None:
        return np.zeros((0, 2))
    w = backproject(np.asarray(depth_mm, float).squeeze(), np.asarray(E, dtype=float),
                    K_DEFAULT if K is None else np.asarray(K, dtype=float))
    z = w[..., 2]
    hsv = np.asarray(Image.fromarray(np.asarray(rgb, dtype=np.uint8)).convert("HSV")).astype(float)
    h, s, v = hsv[..., 0] * 360.0 / 255.0, hsv[..., 1] / 255.0, hsv[..., 2] / 255.0
    dh = np.abs(h - hue) % 360.0
    dh = np.minimum(dh, 360.0 - dh)
    ok = np.isfinite(z) & (z < Z_MAX) & (z > -0.01) & (dh < HUE_TOL) & (s > SAT_MIN) & (v > VAL_MIN) & \
        (w[..., 0] > X_RANGE[0]) & (w[..., 0] < X_RANGE[1]) & (np.abs(w[..., 1]) < Y_MAX)
    return w[ok][:, :2]


def _cost(P, C, R):
    """Per candidate centre: number of points inside a purple band (with slack), minus points outside the disk."""
    d = np.linalg.norm(P[None, :, :] - C[:, None, :], axis=2)              # (nc, np)
    inside = np.zeros(d.shape, dtype=bool)
    for lo, hi in _bands(R):
        inside |= (d >= lo - BAND_TOL) & (d <= hi + BAND_TOL)
    outside = d > R + 2 * BAND_TOL
    return inside.sum(1) - 2.0 * outside.sum(1)


def fit_disk(P, R=R_DISK, c0=None):
    """Centre of the bullseye from its purple pixels (robust to partial occlusion).

    Returns:
        (centre xy, quality dict) or (None, quality) if there are too few pixels. Quality: n points, inlier fraction,
        angular coverage of the outer ring (0-1), spread of the inliers.
    """
    q = {"n": int(len(P)), "inl": 0.0, "cover": 0.0}
    if len(P) < MIN_PTS:
        return None, q
    if c0 is None:
        c0 = np.median(P, axis=0)
    # keep points near the bulk (another purple patch far away does not pull the fit)
    P = P[np.linalg.norm(P - np.median(P, axis=0), axis=1) < 3 * R]
    if len(P) < MIN_PTS:
        return None, q
    if len(P) > MAX_PTS:                 # a close wrist view has thousands of pixels: a regular subsample is enough
        P = P[np.linspace(0, len(P) - 1, MAX_PTS).astype(int)]
    starts = [np.asarray(c0, float), np.median(P, axis=0)]
    best, bc = None, -1e9
    g = np.arange(-COARSE, COARSE + 1e-9, COARSE_STEP)
    for s in starts:
        C = (s[None, :] + np.stack(np.meshgrid(g, g), -1).reshape(-1, 2))
        c = _cost(P, C, R)
        k = int(np.argmax(c))
        if c[k] > bc:
            best, bc = C[k], c[k]
    f = np.arange(-FINE, FINE + 1e-9, FINE_STEP)
    for _ in range(2):
        C = best[None, :] + np.stack(np.meshgrid(f, f), -1).reshape(-1, 2)
        c = _cost(P, C, R)
        # centre of the best plateau (several centres often tie)
        top = C[c >= c.max()]
        best = top.mean(0)
    d = np.linalg.norm(P - best, axis=1)
    inside = np.zeros(len(P), dtype=bool)
    for lo, hi in _bands(R):
        inside |= (d >= lo - BAND_TOL) & (d <= hi + BAND_TOL)
    outer = P[(d > 0.7 * R) & (d < R + BAND_TOL)]
    cover = 0.0
    if len(outer):
        ang = np.arctan2(outer[:, 1] - best[1], outer[:, 0] - best[0])
        cover = len(np.unique(np.floor((ang + np.pi) / (2 * np.pi) * 24).astype(int))) / 24.0
    q.update(inl=round(float(inside.mean()), 3), cover=round(cover, 3))
    return best, q


class DiskTracker:
    """Follows the bullseye target with both cameras (see the module docstring).

    Args:
        R: Outer radius of the disk.
        hue: Purple hue of the rings (degrees).
        log: Optional callable for event lines.
    """

    def __init__(self, R=R_DISK, hue=HUE, log=None):
        self.R = R
        self.hue = hue
        self.log = log or (lambda m: None)
        self.hist = []              # (step, xy, cam, quality)
        self.xy = None
        self.v = np.zeros(2)
        self.last_seen = None
        self.step = None
        self.n_obs = 0
        self.still_since = None
        self.moving_since = None
        self.max_speed = 0.0
        self.pending = None         # a fit far from the prediction, waiting for confirmation
        self.first = None           # first fitted centre
        self.travel = 0.0           # farthest fitted centre from the first one (a disk that never moved: < 2 cm)

    # ------------------------------------------------------------------ measurement
    def measure(self, o, c0=None):
        """Best disk fit of one observation: (xy, cam, quality) or None."""
        cands = []
        for cam in ("wrist", "front"):
            if cam == "wrist":
                rgb, dep, E, K = getattr(o, "wrist", None), getattr(o, "wrist_depth", None), \
                    getattr(o, "wrist_extrinsic", None), getattr(o, "wrist_K", None)
            else:
                rgb, dep, E, K = getattr(o, "rgb", None), getattr(o, "depth", None), getattr(o, "extrinsic", None), \
                    getattr(o, "K", None)
            if rgb is None or dep is None or E is None:
                continue
            P = purple_points(rgb, dep, E, K, self.hue)
            if len(P) < MIN_PTS:
                continue
            if c0 is not None:
                near = P[np.linalg.norm(P - c0, axis=1) < 2.5 * self.R]
                if len(near) >= MIN_PTS:
                    P = near
            xy, q = fit_disk(P, self.R, c0)
            if xy is None or q["inl"] < INL_MIN or q["cover"] < COVER_MIN:
                continue                 # too little of the rings seen (arm, cube or fingers in front): no fit
            # a wrist view of most of the outer ring is the most precise; the front view sees the disk at a slant
            score = q["cover"] * (1.3 if cam == "wrist" else 1.0) + min(q["n"], 200) / 400.0
            cands.append((score, xy, cam, q))
        if not cands:
            return None
        cands.sort(key=lambda c: -c[0])
        return cands[0][1], cands[0][2], cands[0][3]

    # ------------------------------------------------------------------ tracking
    def observe(self, o):
        """Update with one observation (call every step). Returns the event strings of this step."""
        ev = []
        step = int(o.step)
        self.step = step
        c0 = None if self.xy is None else self.pred(step)
        m = self.measure(o, c0)
        if m is None:
            return ev
        xy, cam, q = m
        if self.xy is not None and np.linalg.norm(xy - self.pred(step)) > JUMP:
            # far from the prediction: accept only when seen there twice in a row
            if self.pending is not None and np.linalg.norm(xy - self.pending[1]) < 0.03 and step - self.pending[0] <= 3:
                ev.append(f"target disk re-acquired at {np.round(xy, 3).tolist()} "
                          f"({np.linalg.norm(xy - self.pred(step)):.3f} m from its prediction)")
                self.hist = []
                self.pending = None
            else:
                self.pending = (step, xy)
                return ev
        self.pending = None
        self.n_obs += 1
        self.hist.append((step, np.asarray(xy, float), cam, q))
        self.hist = [h for h in self.hist if step - h[0] <= 2 * HIST][-HIST:]
        self.last_seen = step
        if self.first is None:
            self.first = np.asarray(xy, float).copy()
        self._fit()
        if len(self.hist) >= 4:
            self.travel = max(self.travel, float(np.linalg.norm(self.xy - self.first)))
        spd = float(np.linalg.norm(self.v))
        self.max_speed = max(self.max_speed, spd if len(self.hist) >= 4 else 0.0)
        if spd < STILL_V:
            if self.still_since is None:
                self.still_since = step
            self.moving_since = None
        else:
            if self.moving_since is None:
                self.moving_since = step
            self.still_since = None
        return ev

    def _fit(self):
        h = self.hist
        if len(h) < 3:
            self.xy, self.v = h[-1][1].copy(), np.zeros(2)
            return
        t = np.array([x[0] for x in h], float)
        P = np.array([x[1] for x in h])
        w = np.array([1.5 if x[2] == "wrist" else 1.0 for x in h])
        t0 = t[-1]
        A = np.stack([np.ones_like(t), t - t0], 1) * w[:, None]
        sol, *_ = np.linalg.lstsq(A, P * w[:, None], rcond=None)
        self.xy, self.v = sol[0], sol[1]
        # a still disk: the mean is better than the regression's end point
        if np.linalg.norm(self.v) < STILL_V:
            self.xy = np.average(P[-5:], axis=0, weights=w[-5:])
            self.v = np.zeros(2)

    def pred(self, step):
        """Predicted centre at `step` (constant velocity from the last fit)."""
        if self.xy is None:
            return None
        dt = step - (self.hist[-1][0] if self.hist else step)
        return self.xy + self.v * dt

    def ahead(self, k):
        """Predicted centre k steps after the last observed step."""
        return self.pred((self.step or 0) + k)

    def unseen(self, step=None) -> int:
        step = self.step if step is None else step
        return 10 ** 6 if self.last_seen is None else int(step - self.last_seen)

    def speed(self) -> float:
        return float(np.linalg.norm(self.v))

    def still_for(self, step=None) -> int:
        step = self.step if step is None else step
        return 0 if self.still_since is None else int(step - self.still_since)

    def summary(self) -> dict:
        return {"xy": None if self.xy is None else np.round(self.xy, 4).tolist(), "v": np.round(self.v, 4).tolist(),
                "observations": self.n_obs, "max_speed": round(self.max_speed, 4), "travel": round(self.travel, 3),
                "last_seen": self.last_seen}
