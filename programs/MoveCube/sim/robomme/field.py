"""Task field primitives for single-arm simulation benchmarks: stages, bumps, chunk test and correction.

The module follows the paper's equations: a stage potential made of a target term and compactly
supported non-target bumps (Eq. 2, 5), the chunk test (Eq. 3), the bounded descent correction with a
detour around blocking bumps (Eq. 4), and a per-stage policy workspace W_k. It handles positions only.
The orientation term lives in `runtime.py` (corrections turn back toward the home orientation), and the
gripper commands of corrections come from the stage and from task primitives.

It is a compact single-arm counterpart of `compass.potential` and `compass.arbitration` in the
repository root, with the same mechanism and no dependency beyond NumPy. All positions are in the world
frame, in metres.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

EPS_BUMP = 0.05   # inactive-bump threshold (paper Table 4)
TAU = 0.02        # tolerance on potential increase over a chunk (paper Table 4)
PATH_STEP = 0.002  # path discretisation, metres


def _quintic(kappa: float) -> np.ndarray:
    """Return the coefficients of the quintic q(u) that joins the bump core to zero on [1, kappa].

    The boundary conditions are q(1) = 0.9, q'(1) = -0.2, q''(1) = -0.2 and q = q' = q'' = 0 at kappa,
    which match the core 1 - 0.1 u^2 at u = 1 and make the bump C2 with compact support.
    """
    def rows(u):
        return [[u ** 5, u ** 4, u ** 3, u ** 2, u, 1],
                [5 * u ** 4, 4 * u ** 3, 3 * u ** 2, 2 * u, 1, 0],
                [20 * u ** 3, 12 * u ** 2, 6 * u, 2, 0, 0]]
    A = np.array(rows(1.0) + rows(kappa))
    return np.linalg.solve(A, np.array([0.9, -0.2, -0.2, 0, 0, 0]))


@dataclass
class Bump:
    """Non-target bump: a repulsive term around a non-target object (ellipsoid with a safety margin)."""

    name: str
    centre: np.ndarray
    half: np.ndarray           # semi-axes including the margin, metres
    weight: float = 1.0
    kappa: float = 2.5         # support radius in normalised units (the bump is zero for u >= kappa)
    _coef: np.ndarray = field(default=None, repr=False)

    def fit(self, goal: np.ndarray) -> "Bump":
        """Shrink the support so the bump vanishes before the stage goal (paper Eq. 5)."""
        u_goal = float(np.linalg.norm((np.asarray(goal) - self.centre) / self.half))
        self.kappa = float(np.clip(min(2.5, (1 + u_goal) / 2), 1.02, 2.5))
        self._coef = _quintic(self.kappa)
        return self

    def u(self, p):
        """Return the normalised ellipsoidal distance of `p` from the centre (1 on the ellipsoid surface)."""
        return np.linalg.norm((np.asarray(p) - self.centre) / self.half, axis=-1)

    def value(self, p):
        """Evaluate the bump at `p`: 1 - 0.1 u^2 inside the ellipsoid, a quintic blend out to kappa, then 0."""
        u = self.u(p)
        mid = np.polyval(self._coef, np.clip(u, 1.0, self.kappa))
        return self.weight * np.where(u <= 1, 1 - 0.1 * u ** 2, np.where(u < self.kappa, mid, 0.0))


@dataclass
class Workspace:
    """Policy workspace W_k: a vertical cylinder around the stage target in which the policy has full control."""

    centre: np.ndarray
    radius: float         # horizontal radius, metres
    z_max: float          # upper height limit, metres
    guard: float = 0.0    # if > 0: an in-workspace chunk is rejected when it reaches a bump above this value
    z_min: float = -np.inf  # optional lower height limit, metres (a floor under the policy, e.g. above a raised grip)

    def contains(self, p, margin: float = 0.0):
        """Return whether `p` lies in the cylinder enlarged by `margin` (metres); vectorised over points."""
        p = np.asarray(p)
        return (np.linalg.norm(p[..., :2] - self.centre[:2], axis=-1) <= self.radius + margin) & \
               (p[..., 2] <= self.z_max + margin) & (p[..., 2] >= self.z_min - margin)


@dataclass
class Stage:
    """One stage k of a task field: target term, non-target bumps, policy workspace and stage prompt."""

    name: str
    goal: np.ndarray                 # p*_k: where the field brings the gripper tip
    sigma: np.ndarray                # target tolerance (diagonal), metres
    workspace: Workspace
    bumps: list = field(default_factory=list)
    prompt: str = ""
    gripper: float = 1.0             # gripper command used by field corrections (+1 open, -1 closed)
    transit_z: float = 0.20          # height of the detour over blocking bumps
    floor_z: float = 0.012           # table clearance for corrections

    def __post_init__(self):
        self.goal = np.asarray(self.goal, dtype=float)
        self.sigma = np.asarray(self.sigma, dtype=float)
        for b in self.bumps:
            b.fit(self.goal)

    def phi(self, p):
        """Sum of the non-target bumps at `p` (vectorised over the last axis)."""
        p = np.asarray(p, dtype=float)
        out = np.zeros(p.shape[:-1])
        for b in self.bumps:
            out = out + b.value(p)
        return out

    def target(self, p):
        """Quadratic target potential, scaled per axis by the target tolerance `sigma`."""
        return 0.5 * np.sum(((np.asarray(p, dtype=float) - self.goal) / self.sigma) ** 2, axis=-1)

    def V(self, p):
        """Stage potential V = target term + non-target bumps."""
        return self.target(p) + self.phi(p)


def dense_path(start: np.ndarray, points: np.ndarray, step: float = PATH_STEP) -> np.ndarray:
    """Resample the polyline from `start` through `points` with spacing at most `step` (metres)."""
    pts = np.vstack([start[None], points])
    out = [pts[0]]
    for a, b in zip(pts[:-1], pts[1:]):
        n = max(int(np.ceil(np.linalg.norm(b - a) / step)), 1)
        out.extend(a + (b - a) * (np.arange(1, n + 1) / n)[:, None])
    return np.array(out)


def chunk_decision(stage: Stage, start: np.ndarray, chunk_pos: np.ndarray, tau: float | None = None) -> dict:
    """Apply the chunk test to a proposed action chunk.

    Outside the policy workspace the test is the paper's Eq. 3: the potential may rise by at most `tau`,
    the path may not climb into an active non-target bump, and a chunk that starts in an active bump must
    end with a lower bump value.
    Inside the workspace the chunk only has to stay inside (with a 2 cm margin), plus the optional guard
    against bumps that reach into the workspace.

    Args:
        stage: The current stage.
        start: Current end-effector position.
        chunk_pos: End-effector positions of the chunk, shape (n, 3).
        tau: Tolerance on the potential increase over the chunk.

    Returns:
        A dict with `accept`, `reason`, `inside_workspace` and the potential values used by the test.
    """
    if tau is None:
        tau = getattr(stage, "tau", TAU)       # a stage may set its own tolerance (channel stages require progress)
    start = np.asarray(start, dtype=float)
    end = chunk_pos[-1]
    inside = bool(stage.workspace.contains(start))
    info = {"inside_workspace": inside, "V_start": float(stage.V(start)), "V_end": float(stage.V(end)),
            "phi_start": float(stage.phi(start))}
    if inside:
        ok = bool(stage.workspace.contains(end, margin=0.02))
        info.update(accept=ok, reason="policy workspace" if ok else "leaves workspace")
        if ok and stage.workspace.guard > 0:
            # A neighbouring object can stand within reach of the workspace; keep the policy out of its core.
            phi_in = float(np.max(stage.phi(dense_path(start, chunk_pos))))
            if phi_in > max(stage.workspace.guard, info["phi_start"]) + 1e-3:
                info.update(accept=False, reason="enters non-target region", phi_path_max=phi_in)
        return info
    path = dense_path(start, chunk_pos)
    phi_path = float(np.max(stage.phi(path)))
    phi_end = float(stage.phi(end))
    info.update(phi_path_max=phi_path, phi_end=phi_end)
    if info["V_end"] - info["V_start"] > tau:
        info.update(accept=False, reason="potential increases")
    elif phi_path > max(EPS_BUMP, info["phi_start"]) + 1e-3:
        info.update(accept=False, reason="enters non-target region")
    elif info["phi_start"] > EPS_BUMP and not phi_end < info["phi_start"]:
        info.update(accept=False, reason="does not leave non-target region")
    else:
        info.update(accept=True, reason="descends potential")
    return info


def _blocked(stage: Stage, a: np.ndarray, b: np.ndarray) -> bool:
    """Return whether the straight segment from `a` to `b` passes through an active bump."""
    return bool(np.max(stage.phi(dense_path(a, b[None], 0.005))) > EPS_BUMP)


def correction_path(stage: Stage, start: np.ndarray, steps: int, max_step: float = 0.012,
                    budget: float = 0.20) -> tuple[np.ndarray, dict]:
    """Compute a bounded descent correction of `steps` positions from `start` (paper Eq. 4).

    Each step moves along -grad V with a backtracking line search, so that V decreases and the step
    stays out of active bumps. If the straight line to the goal crosses a bump, or descent stalls in a
    local minimum, the path first goes over the blocking bumps at `stage.transit_z` (detour).

    Args:
        stage: The current stage.
        start: Current end-effector position.
        steps: Number of positions to return (one per action).
        max_step: Maximum distance per step, metres.
        budget: Maximum total path length, metres.

    Returns:
        The positions, shape (steps, 3), and a dict with the mode (`descent` or `detour`), the distance
        travelled and the potential at the start and end.
    """
    start = np.asarray(start, dtype=float)
    if hasattr(stage, "descend"):              # channel stage: closed-form descent along its path
        return stage.descend(start, steps)
    p = start.copy()
    out, mode = [], "descent"
    waypoints = [stage.goal]
    if _blocked(stage, p, stage.goal) or stage.phi(p) > EPS_BUMP:
        mode = "detour"
        zt = max(stage.transit_z, p[2])
        waypoints = [np.array([p[0], p[1], zt]), np.array([stage.goal[0], stage.goal[1], zt]), stage.goal]
    travelled = 0.0
    for _ in range(steps):
        while len(waypoints) > 1 and np.linalg.norm(waypoints[0] - p) < 0.01:
            waypoints.pop(0)
        goal = waypoints[0]
        if mode == "descent":
            g = (p - stage.goal) / stage.sigma ** 2      # gradient of the target term
            h = 1e-4
            for b in stage.bumps:                         # numeric gradient of the bumps
                g = g + np.array([(b.value(p + h * e) - b.value(p - h * e)) / (2 * h) for e in np.eye(3)])
            direction = -g / (np.linalg.norm(g) + 1e-12)
            dist = np.linalg.norm(stage.goal - p)
        else:
            direction = (goal - p) / (np.linalg.norm(goal - p) + 1e-12)
            dist = np.linalg.norm(goal - p)
        eta = min(max_step, dist, max(budget - travelled, 0.0))
        nxt = p
        for _ in range(24):                               # backtracking line search
            cand = p + eta * direction
            cand[2] = max(cand[2], stage.floor_z)
            ok_bump = stage.phi(cand) <= max(EPS_BUMP, stage.phi(p)) + 1e-3
            ok_desc = mode == "detour" or stage.V(cand) < stage.V(p)
            if ok_bump and ok_desc:
                nxt = cand
                break
            eta *= 0.5
        if mode == "descent" and np.linalg.norm(nxt - p) < 1e-4 and dist > 0.01:
            mode = "detour"                               # stalled in a local minimum
            zt = max(stage.transit_z, p[2])
            waypoints = [np.array([p[0], p[1], zt]), np.array([stage.goal[0], stage.goal[1], zt]), stage.goal]
        travelled += float(np.linalg.norm(nxt - p))
        p = nxt
        out.append(p.copy())
    return np.array(out), {"mode": mode, "travelled": travelled, "V_start": float(stage.V(start)),
                           "V_end": float(stage.V(p))}


# ---------------------------------------------------------------------------------------------------------
# Channel stage: a degenerate stage potential whose only low ground is one path
# ---------------------------------------------------------------------------------------------------------
def _yaw_quat(yaw: float) -> np.ndarray:
    """Unit quaternion (w, x, y, z) of a rotation by `yaw` radians about the world z axis."""
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


class ChannelStage(Stage):
    """A stage whose potential is a channel: high everywhere except along one path, with an empty workspace.

    V(p) = 0.5 (d(p) / sigma_c)^2 + (L - s(p)) / sigma_s, where s(p) is the arc length of the point of the path
    nearest to p, d(p) the distance to it and L the path length. The chunk test (Eq. 3) runs with the stage's own
    tolerance `tau` < 0: a policy chunk is accepted only if it lowers V by at least |tau|, i.e. it follows the
    path at least as fast as `min_progress` metres per chunk without leaving the channel. Otherwise the bounded
    correction (Eq. 4) is the descent of V, which for this potential is the closed-form walk along the path at
    `speed` metres per step (re-entering the channel first if the gripper is off it). Every point of the path has
    a yaw; corrections carry the gripper orientation `quat0` rotated about the vertical by (yaw - yaw0), so a held
    tool turns with the path. With no workspace and a progress tolerance, the field guides the whole stage: the
    policy can only be accepted by doing the same.

    Args:
        name: Stage name.
        points: Path vertices (n, 3), world frame, metres; the first is where the stage starts.
        yaws: Yaw (radians) per vertex, or None for a constant orientation.
        quat0: Base-frame gripper orientation (w, x, y, z) at yaw `yaw0` (the orientation the path starts from).
        speed: Path speed of the correction, metres per step (array per vertex allowed: speed at that vertex).
        gripper: Gripper command of the corrections.
        min_progress: Path progress a policy chunk must make to be accepted, metres per chunk.
    """

    def __init__(self, name, points, yaws=None, quat0=None, yaw0=0.0, speed=0.006, gripper=-1.0, prompt="",
                 sigma_c=0.01, min_progress=0.02, yaw_rate=np.deg2rad(1.5)):
        pts = np.asarray(points, dtype=float)
        if len(pts) == 1:
            pts = np.vstack([pts, pts])
        self.pts = pts
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        self.cum = np.concatenate([[0.0], np.cumsum(seg)])
        self.L = float(self.cum[-1])
        self.yaws = np.zeros(len(pts)) if yaws is None else np.asarray(yaws, dtype=float)
        self.yaw0 = float(yaw0)
        self.quat0 = None if quat0 is None else np.asarray(quat0, dtype=float)
        self.speed = np.broadcast_to(np.asarray(speed, dtype=float), (len(pts),)).copy()
        self.sigma_c, self.sigma_s = float(sigma_c), 1.0
        self.tau = -float(min_progress)          # V is in metres of path along the channel axis
        self.yaw_rate = float(yaw_rate)
        super().__init__(name=name, goal=pts[-1], sigma=np.full(3, 0.02), workspace=Workspace(pts[-1], -1.0, -1.0),
                         bumps=[], prompt=prompt, gripper=gripper)

    # -- geometry of the path ----------------------------------------------------------------------------
    def project(self, p):
        """Return (s, distance, nearest point) of `p` on the path."""
        p = np.asarray(p, dtype=float)
        best = (0.0, np.inf, self.pts[0])
        for k in range(len(self.pts) - 1):
            a, b = self.pts[k], self.pts[k + 1]
            ab = b - a
            l2 = float(ab @ ab)
            t = 0.0 if l2 < 1e-12 else float(np.clip((p - a) @ ab / l2, 0.0, 1.0))
            q = a + t * ab
            d = float(np.linalg.norm(p - q))
            if d < best[1] - 1e-9:
                best = (self.cum[k] + t * np.sqrt(l2), d, q)
        return best

    def at(self, s):
        """Return the path point, yaw and speed at arc length `s`."""
        s = float(np.clip(s, 0.0, self.L))
        k = int(np.clip(np.searchsorted(self.cum, s, side="right") - 1, 0, len(self.pts) - 2))
        seg = self.cum[k + 1] - self.cum[k]
        t = 0.0 if seg < 1e-12 else (s - self.cum[k]) / seg
        return (self.pts[k] + t * (self.pts[k + 1] - self.pts[k]), self.yaws[k] + t * (self.yaws[k + 1] - self.yaws[k]),
                self.speed[k] + t * (self.speed[k + 1] - self.speed[k]))

    def V(self, p):
        p = np.asarray(p, dtype=float)
        if p.ndim > 1:
            return np.array([self.V(x) for x in p.reshape(-1, 3)]).reshape(p.shape[:-1])
        s, d, _ = self.project(p)
        return 0.5 * (d / self.sigma_c) ** 2 * 0.01 + (self.L - s) / self.sigma_s

    def target(self, p):
        return self.V(p)

    def progress(self, p):
        """Fraction of the path done at `p` (0..1) and the distance to the path."""
        s, d, _ = self.project(p)
        return (s / self.L if self.L > 1e-9 else 1.0), d

    def done(self, p, tol=0.012):
        s, d, _ = self.project(p)
        return self.L - s < tol and d < 2 * tol

    # -- the correction ----------------------------------------------------------------------------------
    def descend(self, start, steps):
        """Closed-form descent of V from `start`: back into the channel, then along it (positions per step)."""
        start = np.asarray(start, dtype=float)
        s, d, q = self.project(start)
        out, p = [], start.copy()
        self._last_s = []
        for _ in range(steps):
            _, _, v = self.at(s)
            if np.linalg.norm(p - self.at(s)[0]) > max(v, 0.004):      # off the channel: return to it first
                tgt = self.at(s)[0]
                step = min(max(v, 0.008), float(np.linalg.norm(tgt - p)))
                p = p + (tgt - p) / (np.linalg.norm(tgt - p) + 1e-12) * step
            else:
                s = min(s + v, self.L)
                p = self.at(s)[0]
            out.append(p.copy())
            self._last_s.append(s)
        return np.array(out), {"mode": "channel", "travelled": float(np.sum(np.linalg.norm(np.diff(
            np.vstack([start, out]), axis=0), axis=1))), "V_start": float(self.V(start)), "V_end": float(self.V(p))}

    def quats_for(self, points):
        """Gripper orientations (base frame) for the corrected positions, following the path yaw."""
        if self.quat0 is None:
            return None
        out = []
        for p in points:
            s, _, _ = self.project(p)
            yaw = self.at(s)[1]
            out.append(_qmul(_yaw_quat(yaw - self.yaw0), self.quat0))
        return out
