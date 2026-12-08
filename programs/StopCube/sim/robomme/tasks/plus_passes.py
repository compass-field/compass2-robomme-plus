"""Passes of a moving object through a target point, and their prediction (shared by the RoboMME-Plus task fields).

An object that runs round and round the same path (lap durations may change from lap to lap, as the StopCube Plus
cube does) is observed as a stream of (step, x, y) measurements. PassCounter counts its passes through a target
point (closest approach between consecutive measurements below a radius, with hysteresis); PathTrack predicts the
next pass from the path itself:
  - predict_memory: the latest earlier pass along the same stretch of path (two matched points, so the lap-to-lap
    change of the duration is measured) and the time it then needed to its next pass; any path shape;
  - fit_closest: a quadratic fit of the last measurements (short horizon; also the first pass of a kind).
No simulator state, no model calls; pure NumPy.
"""
from __future__ import annotations

import numpy as np


class PathTrack:
    """Measured positions of one moving object, (step, x, y), with pass predictors."""

    def __init__(self):
        self.obs = []

    def speed(self, i=None):
        """Speed (m/step) at measurement i (default: the latest) from its neighbours."""
        n = len(self.obs)
        i = n - 1 if i is None else i
        a, b = max(i - 1, 0), min(i + 1, n - 1)
        if b == a:
            return 0.0
        pa, pb = np.array(self.obs[a][1:]), np.array(self.obs[b][1:])
        return float(np.linalg.norm(pb - pa) / max(self.obs[b][0] - self.obs[a][0], 1))

    def _match(self, p, v, lo, hi):
        """Latest earlier time tau in (lo, hi) at which the cube passed within 1.5 cm of `p` moving the same way."""
        obs = self.obs
        sp = float(np.linalg.norm(v))
        for j in range(len(obs) - 2, -1, -1):
            s_j, s_j1 = obs[j][0], obs[j + 1][0]
            if s_j1 >= hi:
                continue
            if s_j1 <= lo:
                break
            if s_j1 - s_j > 3:
                continue
            a = np.array(obs[j][1:])
            ab = np.array(obs[j + 1][1:]) - a
            L2 = float(ab @ ab)
            if L2 < 1e-8:
                continue
            u = float(np.clip(((p - a) @ ab) / L2, 0.0, 1.0))
            if np.linalg.norm(a + u * ab - p) > 0.015:
                continue
            vj = ab / (s_j1 - s_j)
            if sp > 1e-3 and float(vj @ v) < 0.7 * float(np.linalg.norm(vj)) * sp:
                continue
            return s_j + u * (s_j1 - s_j)
        return None

    def predict_memory(self, target, visits, now, window=8, arc=0.05):
        """Path memory: the cube repeats its path, lap durations change. Match the current position and the one
        `window` steps earlier to the latest earlier pass along the same stretch of path; the time the cube then
        needed from there to its next visit, scaled by the ratio of the two passes' durations over the window,
        predicts the next visit. Returns (time of the next visit, its distance then, speed at it now) or None."""
        obs = self.obs
        if len(obs) < 8 or not visits:
            return None
        s_n = obs[-1][0]
        if now - s_n > 2:
            return None
        # the earlier measurement: the latest one at least `arc` metres of path back (so that both matches are
        # well conditioned also where the cube is slow), at most 25 steps back, no gap in between
        m, acc = None, 0.0
        for i in range(len(obs) - 2, -1, -1):
            if obs[i + 1][0] - obs[i][0] > 3 or s_n - obs[i][0] > 25:
                break
            acc += float(np.hypot(obs[i + 1][1] - obs[i][1], obs[i + 1][2] - obs[i][2]))
            if acc >= arc and s_n - obs[i][0] >= 3:
                m = i
                break
        if m is None:
            return None
        p_n, p_m = np.array(obs[-1][1:]), np.array(obs[m][1:])
        k2 = max(len(obs) - 3, 0)
        v_n = (p_n - np.array(obs[k2][1:])) / max(s_n - obs[k2][0], 1)
        v_m = (np.array(obs[min(m + 1, len(obs) - 1)][1:]) - np.array(obs[max(m - 1, 0)][1:])) / \
            max(obs[min(m + 1, len(obs) - 1)][0] - obs[max(m - 1, 0)][0], 1)
        tau_n = self._match(p_n, v_n, -1e9, s_n - 4)
        if tau_n is None:
            return None
        tau_m = self._match(p_m, v_m, tau_n - 4 * (s_n - obs[m][0]), tau_n)
        if tau_m is None or tau_n - tau_m < 1:
            return None
        r = (tau_n - tau_m) / (s_n - obs[m][0])          # earlier pass steps per step now
        if not 0.5 < r < 2.0:
            return None
        vt = [v for v in visits if v[0] > tau_n]
        if not vt or vt[0][0] > s_n - 1:
            return None
        t_v, d_v = vt[0]
        # speed at the earlier visit, scaled to now
        near = [o for o in obs if abs(o[0] - t_v) <= 1.5]
        sp_v = 0.0
        if len(near) >= 2:
            sp_v = float(np.linalg.norm(np.array(near[-1][1:]) - np.array(near[0][1:])) / max(near[-1][0] - near[0][0], 1))
        return float(s_n + (t_v - tau_n) / r), float(d_v), sp_v * r

    def fit_closest(self, target, now, horizon=8, m=5):
        """Short-horizon prediction: (time of the next closest approach to `target`, distance, speed) from a
        quadratic fit of the last `m` measurements, or None while the cube is not approaching the target. Times are
        observation steps (may be fractional)."""
        pts = [p for p in self.obs[-m:] if now - p[0] <= m + 2]
        if len(pts) < 3:
            return None
        t = np.array([p[0] for p in pts], dtype=float)
        X = np.array([[p[1], p[2]] for p in pts])
        deg = 2 if len(pts) >= 4 else 1
        tt = t - t[-1]
        cx = np.polyfit(tt, X[:, 0], deg)
        cy = np.polyfit(tt, X[:, 1], deg)
        ts = np.arange(0.0, horizon, 0.05)
        P = np.stack([np.polyval(cx, ts), np.polyval(cy, ts)], axis=1)
        d = np.linalg.norm(P - np.asarray(target), axis=1)
        i = int(np.argmin(d))
        if i == 0 or i == len(ts) - 1:
            return None                     # receding, or the approach is beyond the horizon
        dv = np.array([np.polyval(np.polyder(cx), ts[i]), np.polyval(np.polyder(cy), ts[i])])
        return float(t[-1] + ts[i]), float(d[i]), float(np.linalg.norm(dv))


class PassCounter:
    """Count the passes of a tracked object through `target` (xy).

    A pass is a closest approach to the target nearer than `r_visit` (between two consecutive measurements: the
    segment test, so a fast object between two frames still counts) after the object has been farther than
    `r_out` since the previous pass. Approaches within [r_visit, r_near) are kept as near misses. The first
    measurement starts the count: a pass counts if its closest approach comes after it (an object that is
    leaving the target at the first measurement passed it before the count started).
    """

    def __init__(self, target, r_visit=0.035, r_out=0.045, r_near=0.07):
        self.target = np.asarray(target, dtype=float)
        self.r_visit, self.r_out, self.r_near = r_visit, r_out, r_near
        self.reset()

    def reset(self):
        self.visits, self.near_misses = [], []
        self.away, self._approaching, self._prev, self._first_seg = True, False, None, False

    def intervals(self):
        t = [v[0] for v in self.visits]
        return [b - a for a, b in zip(t, t[1:])]

    def add(self, step, xy):
        """Add one measurement; return the new pass (time, closest distance) or None."""
        T = self.target
        xy = np.asarray(xy, dtype=float)
        if self._prev is None:
            self._prev = (step, xy)
            self.away, self._first_seg = True, True
            return None
        s0, a = self._prev
        ab = xy - a
        L2 = float(ab @ ab)
        da = float(np.linalg.norm(a - T))
        db = float(np.linalg.norm(xy - T))
        if L2 < 1e-8:
            self._prev = (step, xy)
            return None
        u = float(np.clip(((T - a) @ ab) / L2, 0.0, 1.0))
        cand = None
        if 0.0 < u < 1.0:
            cand = (s0 + u * (step - s0), float(np.linalg.norm(a + u * ab - T)))
        elif u <= 0.0 and self._approaching:
            cand = (float(s0), da)          # the closest approach was at the earlier measurement
        self._first_seg = False
        self._approaching = u >= 1.0
        new = None
        if cand is not None and cand[1] < self.r_visit and self.away:
            new = (round(cand[0], 2), round(cand[1], 4))
            self.visits.append(new)
            self.away = False
        elif cand is not None and cand[1] < self.r_near and self.away:
            self.near_misses.append((round(cand[0], 2), round(cand[1], 4)))
        if db > self.r_out:
            self.away = True
        self._prev = (step, xy)
        return new
