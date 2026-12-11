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

    def contains(self, p, margin: float = 0.0):
        """Return whether `p` lies in the cylinder enlarged by `margin` (metres); vectorised over points."""
        p = np.asarray(p)
        return (np.linalg.norm(p[..., :2] - self.centre[:2], axis=-1) <= self.radius + margin) & \
               (p[..., 2] <= self.z_max + margin)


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
    quat: np.ndarray | None = None   # optional target orientation (w, x, y, z) in robot base frame
    quat_tol: float = 0.0            # if > 0 with quat set, reject chunks ending further than quat_tol (rad)
    rot_step: float | None = None    # optional orientation slew limit per step (rad); None -> runtime default
    max_step: float | None = None    # optional Cartesian step cap for corrections (m); None -> 0.012
    min_drop_frac: float = 0.0       # if > 0, require V_end <= (1 - min_drop_frac) * V_start when V_start > 0.2

    def __post_init__(self):
        self.goal = np.asarray(self.goal, dtype=float)
        self.sigma = np.asarray(self.sigma, dtype=float)
        if self.quat is not None:
            q = np.asarray(self.quat, dtype=float)
            self.quat = q / (np.linalg.norm(q) + 1e-12)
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


def chunk_decision(stage: Stage, start: np.ndarray, chunk_pos: np.ndarray, tau: float = TAU) -> dict:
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
    req_drop = stage.min_drop_frac * info["V_start"] if (stage.min_drop_frac > 0 and info["V_start"] > 0.2) else -tau
    if info["V_end"] > info["V_start"] - req_drop:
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
