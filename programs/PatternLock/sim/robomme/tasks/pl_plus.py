"""Compass2 Tier-2 task field for RoboMME PatternLock (stick-tool robot).

Conditioning video analysis extracts the exact 3D stick-tip polyline from `demo.npz` (`eef[:video_len, :3]`),
verifies trajectory integrity with `evidence_check.py` (0 VLM calls on clean episodes), simplifies to
corner waypoints via Ramer-Douglas-Peucker, and retraces each segment cleanly via bounded channel primitives
with `PremiseMonitor` tracking checks and `FailureCounter` stall/final-dot recovery.
"""
from __future__ import annotations

import numpy as np

from field import Stage, Workspace
from tasks import evidence_check as ec
from tasks.plus_retry import FailureCounter
from tasks.premises import BROKEN, OK, UNKNOWN, Check, Premise, PremiseMonitor, Resolution
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="PatternLock",
    build_plus="tasks.pl_plus:build_plus",
    robot="tool",
    skill=None,
    opts={"max_model_calls": 2, "step_size": 0.006, "reach_tol": 0.004, "rdp_eps": 0.003},
)


def _rdp_indices(pts_xy: np.ndarray, eps: float) -> list[int]:
    """Ramer-Douglas-Peucker polyline simplification returning kept indices."""
    n = len(pts_xy)
    if n <= 2:
        return list(range(n))
    a, b = pts_xy[0], pts_xy[-1]
    ab = b - a
    lab = float(np.linalg.norm(ab))
    if lab < 1e-9:
        dists = np.linalg.norm(pts_xy - a, axis=1)
    else:
        t = np.clip(((pts_xy - a) @ ab) / (lab * lab), 0.0, 1.0)
        proj = a + t[:, None] * ab
        dists = np.linalg.norm(pts_xy - proj, axis=1)
    idx = int(np.argmax(dists))
    if float(dists[idx]) > eps:
        left = _rdp_indices(pts_xy[: idx + 1], eps)
        right = _rdp_indices(pts_xy[idx:], eps)
        return left[:-1] + [idx + r for r in right]
    return [0, n - 1]


def extract_demo_waypoints(
    demo_xyz: np.ndarray,
    start_p: np.ndarray | None = None,
    rdp_eps: float = 0.003,
    min_seg: float = 0.002,
) -> tuple[np.ndarray, dict]:
    """Extract ordered 3D pattern waypoints from conditioning-video TCP positions.

    Returns (waypoints (M, 3), info dict including evidence self-check results).
    """
    pts = np.asarray(demo_xyz, dtype=float)
    if pts.ndim != 2 or pts.shape[1] < 3:
        return np.zeros((0, 3), dtype=float), {"ok": False, "why": ["demo eef missing or bad shape"]}
    pts = pts[:, :3]
    finite = np.all(np.isfinite(pts), axis=1)
    pts = pts[finite]
    if len(pts) < 2:
        return np.zeros((0, 3), dtype=float), {"ok": False, "why": [f"too few finite demo frames: {len(pts)}"]}

    z_med = float(np.median(pts[:, 2]))
    z_span = float(np.max(pts[:, 2]) - np.min(pts[:, 2]))
    path_len = float(np.sum(np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1)))

    idx = _rdp_indices(pts[:, :2], eps=rdp_eps)
    raw_wps = [pts[i].copy() for i in idx]

    # Merge tiny micro-spurs while preserving exact start and end points.
    cleaned = [raw_wps[0]]
    for p in raw_wps[1:-1]:
        if float(np.linalg.norm(p[:2] - cleaned[-1][:2])) >= min_seg:
            cleaned.append(p)
    if len(cleaned) > 1 and float(np.linalg.norm(raw_wps[-1][:2] - cleaned[-1][:2])) < min_seg:
        cleaned[-1] = raw_wps[-1]
    else:
        cleaned.append(raw_wps[-1])
    wps = np.asarray(cleaned, dtype=float)
    wps[:, 2] = z_med

    checks = [
        ec.count_plausible(len(pts), lo=5, what="demo frames"),
        ec.count_plausible(len(wps), lo=2, hi=64, what="pattern waypoints"),
        (z_span <= 0.05, [] if z_span <= 0.05 else [f"demo z_span too large: {z_span:.4f} m"]),
        (path_len >= 0.04, [] if path_len >= 0.04 else [f"demo path too short: {path_len:.4f} m"]),
    ]
    start_err = None
    if start_p is not None and np.all(np.isfinite(start_p[:3])):
        start_err = float(np.linalg.norm(wps[0, :2] - np.asarray(start_p, dtype=float)[:2]))
        checks.append((start_err <= 0.05, [] if start_err <= 0.05 else [f"start mismatch: {start_err:.4f} m"]))

    ok, why = ec.all_ok(*checks)
    info = {
        "ok": ok,
        "why": why,
        "n_demo_frames": int(len(pts)),
        "n_waypoints": int(len(wps)),
        "z_med": round(z_med, 5),
        "z_span": round(z_span, 5),
        "path_len": round(path_len, 4),
        "start_err": None if start_err is None else round(start_err, 5),
    }
    return wps, info


def _point_to_segment_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    lab = float(np.linalg.norm(ab))
    if lab < 1e-9:
        return float(np.linalg.norm(p - a))
    t = float(np.clip(np.dot(p - a, ab) / (lab * lab), 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


class SegmentTrackingPremise(Premise):
    """Checks that the stick tip stays near the active segment and height plane."""

    name = "segment_tracking"
    cost = 0
    stale_after = None

    def __init__(self, a: np.ndarray, b: np.ndarray, z_plane: float, xy_tol: float = 0.04, z_tol: float = 0.03):
        self.a = np.asarray(a, dtype=float)
        self.b = np.asarray(b, dtype=float)
        self.z_plane = float(z_plane)
        self.xy_tol = float(xy_tol)
        self.z_tol = float(z_tol)

    def set_segment(self, a: np.ndarray, b: np.ndarray, z_plane: float):
        self.a = np.asarray(a, dtype=float)
        self.b = np.asarray(b, dtype=float)
        self.z_plane = float(z_plane)

    def check(self, o, step):
        p = np.asarray(o.p, dtype=float)
        if not np.all(np.isfinite(p)):
            return Check(UNKNOWN, "non-finite TCP")
        d_xy = _point_to_segment_dist(p[:2], self.a[:2], self.b[:2])
        d_z = abs(float(p[2]) - self.z_plane)
        if d_xy > self.xy_tol or d_z > self.z_tol:
            return Check(BROKEN, f"off-segment d_xy={d_xy:.4f} d_z={d_z:.4f}")
        return Check(OK)

    def resolve(self, window):
        return Resolution(True, "realign", "mechanical:realign")

    def best_guess(self, window):
        return Resolution(True, "realign", "best_guess:realign")


class PatternLockField:
    """Sequential segment-tracing field for PatternLock."""

    def __init__(self, ctx, waypoints: np.ndarray, evidence_info: dict):
        self.ctx = ctx
        self.log = ctx.log
        self.waypoints = np.asarray(waypoints, dtype=float)
        self.evidence_info = dict(evidence_info)
        self.z_plane = float(np.median(self.waypoints[:, 2]))
        self.step_size = float(ctx.opts.get("step_size", 0.006))
        self.reach_tol = float(ctx.opts.get("reach_tol", 0.004))
        self.chunk_steps = int(ctx.opts.get("chunk_steps", 12))

        self.k = 1
        self._changed = True
        self._done_dwell = 0
        self._stall_ref_p = None
        self._stall_steps = 0
        self._retry = FailureCounter(reperceive_after=2, give_up_after=5, log=ctx.log)
        self._recovery_phase = 0

        self._premise = SegmentTrackingPremise(self.waypoints[0], self.waypoints[1], self.z_plane)
        self.monitor = PremiseMonitor(
            [self._premise],
            step_limit=ctx.step_limit,
            reserve=int(ctx.opts.get("reserve_steps", 60)),
            rebuild=None,
            on_resolved=self._on_resolved,
            log=ctx.log,
            trace=ctx.trace,
        )
        self._stages = self._build_stages()

    def _build_stages(self) -> list[Stage]:
        stages = []
        for i in range(1, len(self.waypoints)):
            g = self.waypoints[i].copy()
            stages.append(
                Stage(
                    name=f"trace_{i}",
                    goal=g,
                    sigma=np.array([0.015, 0.015, 0.015]),
                    workspace=Workspace(g, 0.015, self.z_plane + 0.03),
                    bumps=[],
                    prompt=self.ctx.instruction,
                    gripper=-1.0,
                    transit_z=self.z_plane,
                    floor_z=max(0.04, self.z_plane - 0.02),
                )
            )
        return stages

    def _on_resolved(self, name, r: Resolution):
        self._changed = True

    def _current_target(self) -> np.ndarray:
        return self.waypoints[min(self.k, len(self.waypoints) - 1)]

    def stage(self) -> Stage:
        idx = min(self.k - 1, len(self._stages) - 1)
        return self._stages[max(0, idx)]

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def _interp_points(self, start: np.ndarray, goal: np.ndarray, max_steps: int) -> np.ndarray:
        vec = goal - start
        dist = float(np.linalg.norm(vec))
        if dist < 1e-5:
            return np.repeat(goal[None, :], max(1, min(4, max_steps)), axis=0)
        n = max(1, int(np.ceil(dist / self.step_size)))
        n_emit = min(n, max_steps)
        fracs = np.arange(1, n_emit + 1, dtype=float) / float(n)
        pts = start[None, :] + fracs[:, None] * vec[None, :]
        pts[:, 2] = start[2] + fracs * (goal[2] - start[2])
        return pts

    def forced_plan(self, o):
        p = np.asarray(o.p, dtype=float)
        target = self._current_target()
        is_last = self.k >= len(self.waypoints) - 1
        d_xy = float(np.linalg.norm(p[:2] - target[:2]))

        if is_last and d_xy < self.reach_tol:
            # Dwell briefly at the final dot, then if still not terminated, do a tiny local touch-up.
            if self._done_dwell < 12:
                pts = np.repeat(target[None, :], 4, axis=0)
                return {"name": "hold_final_dot", "points": pts, "grippers": [-1.0] * len(pts)}
            offsets = [
                np.array([0.008, 0.0, 0.0]),
                np.array([-0.008, 0.0, 0.0]),
                np.array([0.0, 0.008, 0.0]),
                np.array([0.0, -0.008, 0.0]),
                np.array([0.0, 0.0, -0.005]),
                np.array([0.0, 0.0, 0.0]),
            ]
            off = offsets[self._recovery_phase % len(offsets)]
            self._recovery_phase += 1
            pts = self._interp_points(p, target + off, max_steps=6)
            return {"name": "touchup_final_dot", "points": pts, "grippers": [-1.0] * len(pts)}

        pts = self._interp_points(p, target, max_steps=self.chunk_steps)
        return {"name": f"trace_seg_{self.k}", "points": pts, "grippers": [-1.0] * len(pts)}

    def update(self, o):
        ev = []
        p = np.asarray(o.p, dtype=float)
        self.monitor.update(o, o.step)

        target = self._current_target()
        d_xy = float(np.linalg.norm(p[:2] - target[:2]))

        # Stall check
        if self._stall_ref_p is None:
            self._stall_ref_p = p.copy()
            self._stall_steps = 0
        elif float(np.linalg.norm(p - self._stall_ref_p)) > 0.003:
            self._stall_ref_p = p.copy()
            self._stall_steps = 0
        else:
            self._stall_steps += 1

        if self.k < len(self.waypoints) - 1:
            if d_xy < self.reach_tol:
                ev.append(f"reached wp {self.k}/{len(self.waypoints) - 1} (d={d_xy:.4f})")
                self.k += 1
                self._changed = True
                self._stall_ref_p = p.copy()
                self._stall_steps = 0
                self._premise.set_segment(self.waypoints[self.k - 1], self.waypoints[self.k], self.z_plane)
            elif self._stall_steps >= 20 and d_xy < 0.025:
                # Close enough and stalled: advance to next waypoint.
                self._retry.fail(f"wp_{self.k}", approach="trace", why=f"stall d={d_xy:.4f}")
                ev.append(f"stall-advance wp {self.k} (d={d_xy:.4f})")
                self.k += 1
                self._changed = True
                self._stall_ref_p = p.copy()
                self._stall_steps = 0
                self._premise.set_segment(self.waypoints[self.k - 1], self.waypoints[self.k], self.z_plane)
        else:
            if d_xy < self.reach_tol:
                self._done_dwell += 1
                if self._done_dwell == 1:
                    ev.append(f"reached final wp {self.k}/{len(self.waypoints) - 1} (d={d_xy:.4f})")
        return ev

    def ledger(self) -> dict:
        return {
            "stage": self.stage().name,
            "k": self.k,
            "n_waypoints": int(len(self.waypoints)),
            "evidence": self.evidence_info,
            "retries": self._retry.summary(),
            "premises": self.monitor.ledger(),
        }


def build_plus(ctx):
    """Build PatternLockField from the conditioning video in `ctx.dump/demo.npz`."""
    npz_path = ctx.dump / "demo.npz"
    if not npz_path.exists():
        raise RuntimeError(f"missing demo.npz at {npz_path}")
    data = np.load(npz_path)
    eef = np.asarray(data["eef"], dtype=float)
    n_vid = int(ctx.video_len) if ctx.video_len and ctx.video_len > 0 else max(0, len(eef) - 1)
    demo_xyz = eef[:n_vid, :3] if n_vid > 0 else eef[:, :3]
    start_p = ctx.reset.get("eef")
    if start_p is not None:
        start_p = np.asarray(start_p, dtype=float)[:3]

    rdp_eps = float(ctx.opts.get("rdp_eps", 0.003))
    wps, info = extract_demo_waypoints(demo_xyz, start_p=start_p, rdp_eps=rdp_eps)
    ctx.log(f"PatternLock evidence: {info}")
    if not info["ok"]:
        raise RuntimeError(f"PatternLock demo evidence failed: {info['why']}")
    return PatternLockField(ctx, wps, info)
