"""RouteStick (Tier 2 v3): geometry-first + conditioning-trajectory channel potential field.

In RouteStick, the robot carries a rigid stick attached to its end-effector (constant top-down
orientation, z ~= 0.070 m) and must follow the exact path shown in the conditioning video to
navigate around the vertical sticks on the table.

Architecture:
  - Evidence extraction: reads the conditioning video TCP trajectory from `demo.npz` (`eef`,
    falling back to `kin.fk(joints)` if needed) and validates it with `evidence_check`.
  - Obstacle geometry: detects the vertical sticks (`top >= 0.06 m`) across spaced conditioning
    frames with `plus_geo` and attaches them as compactly supported `Bump`s on every `Stage`.
  - Staged channel potential: segments the conditioning path at inter-stick waypoints (velocity
    minima / 50-step arcs) and tracks each arc cleanly via `forced_plan` with closed-loop
    progress, bounded step spacing, and settling at the goal.
  - Runtime monitoring: `PremiseMonitor` (`PathTrackingPremise`) + `FailureCounter` detect and
    recover from tracking deviations without any VLM calls on clean scenes.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from field import Bump, Stage, Workspace
from tasks import evidence_check as ec
from tasks import plus_geo as pg
from tasks.plus_retry import FailureCounter
from tasks.premises import BROKEN, OK, Check, Premise, PremiseMonitor, Resolution
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="RouteStick",
    build_plus="tasks.rs_plus:build_plus",
    robot="tool",
    skill=None,
    opts={"max_model_calls": 2},
)


def _extract_trajectory(ctx, npz) -> tuple[np.ndarray, list[str]]:
    """Extract 3D TCP trajectory from conditioning video frames in `demo.npz`."""
    reasons: list[str] = []
    eef = np.asarray(npz["eef"], dtype=float)
    joints = np.asarray(npz["joints"], dtype=float) if "joints" in npz else None
    n_vid = int(ctx.video_len) if getattr(ctx, "video_len", 0) else max(0, len(eef) - 1)
    n_vid = min(n_vid, len(eef))
    if n_vid < 2:
        reasons.append(f"conditioning video too short ({n_vid} frames)")
        return np.zeros((0, 3), dtype=float), reasons

    pts = np.full((n_vid, 3), np.nan, dtype=float)
    raw = eef[:n_vid, :3]
    finite = np.all(np.isfinite(raw), axis=1)
    pts[finite] = raw[finite]

    # Fall back to calibrated FK for any frame missing `eef`.
    if not np.all(finite) and joints is not None and hasattr(ctx.episode, "kin"):
        for i in np.where(~finite)[0]:
            if i < len(joints) and np.all(np.isfinite(joints[i, :7])):
                try:
                    pts[i] = ctx.episode.kin.fk(joints[i, :7])
                except Exception:  # noqa: BLE001
                    pass

    good = np.all(np.isfinite(pts), axis=1)
    if not np.all(good):
        n_bad = int((~good).sum())
        reasons.append(f"{n_bad}/{n_vid} trajectory frames non-finite")
        pts = pts[good]

    return pts, reasons


def _segment_trajectory(traj: np.ndarray, default_len: int = 50) -> list[np.ndarray]:
    """Split a conditioning trajectory into per-arc segments at velocity minima."""
    n = len(traj)
    if n <= default_len:
        return [traj.copy()]

    speeds = np.linalg.norm(np.diff(traj[:, :2], axis=0), axis=1)
    cuts: list[int] = []
    i = 20
    while i < n - 15:
        if speeds[i] < 0.0015:
            # Find the end of this pause/corner window.
            j = i
            while j + 1 < n - 1 and speeds[j + 1] < 0.0015:
                j += 1
            cut = min(j + 1, n - 1)
            if not cuts or cut - cuts[-1] >= 20:
                cuts.append(cut)
            i = j + 20
        else:
            i += 1

    if not cuts:
        cuts = list(range(default_len, n, default_len))

    segs: list[np.ndarray] = []
    start = 0
    for c in cuts:
        if c > start:
            segs.append(traj[start : c + 1].copy())
            start = c
    if start < n - 1:
        segs.append(traj[start:].copy())
    return segs if segs else [traj.copy()]


def _detect_sticks(ctx, npz) -> list[np.ndarray]:
    """Detect vertical stick obstacles (top >= 0.06 m) across spaced conditioning frames."""
    try:
        rgb = npz["rgb"]
        depth = npz["depth"]
        eef = npz["eef"]
        joints = npz["joints"]
        ext = np.asarray(ctx.reset["extrinsic"], dtype=float)
        K = ctx.reset.get("intrinsics")
        n = len(rgb)
        if n == 0:
            return []
        idxs = sorted(set(np.linspace(0, n - 1, min(4, n)).round().astype(int).tolist()))
        raw_xy: list[np.ndarray] = []
        for idx in idxs:
            q = joints[idx, :7] if np.all(np.isfinite(joints[idx, :7])) else None
            p = eef[idx, :3] if np.all(np.isfinite(eef[idx, :3])) else None
            fr = pg.Frame(
                rgb=rgb[idx],
                depth=np.asarray(depth[idx], dtype=float),
                extrinsic=ext,
                K=K,
                q=q,
                eef=p,
                finger=0.0,
            )
            sc = pg.detect(fr, drop=())
            for ob in sc.objects:
                if ob.top >= 0.06:
                    raw_xy.append(np.asarray(ob.xy, dtype=float))
        # Cluster stick centres within 4.5 cm across frames.
        clusters: list[list[np.ndarray]] = []
        for xy in raw_xy:
            placed = False
            for cl in clusters:
                if float(np.linalg.norm(xy - np.mean(cl, axis=0))) < 0.045:
                    cl.append(xy)
                    placed = True
                    break
            if not placed:
                clusters.append([xy])
        return [np.mean(cl, axis=0) for cl in clusters]
    except Exception:  # noqa: BLE001
        return []


def _interp_bridge(p0: np.ndarray, p1: np.ndarray, max_step: float = 0.007) -> list[np.ndarray]:
    """Linearly interpolate from p0 to p1 (exclusive of p0, inclusive of p1)."""
    d = float(np.linalg.norm(p1 - p0))
    if d <= max_step:
        return [p1.copy()]
    n = max(1, int(np.ceil(d / max_step)))
    return [p0 + (p1 - p0) * (k / n) for k in range(1, n + 1)]


class PathTrackingPremise(Premise):
    """Verify that the tool tip stays near the planned conditioning trajectory."""

    name = "path_tracking"
    cost = 0
    stale_after = None

    def __init__(self, field_ref: "RouteStickField", max_err: float = 0.06):
        self.field_ref = field_ref
        self.max_err = max_err

    def check(self, obs, step: int) -> Check:
        err = self.field_ref.path_distance(obs.p)
        if err is None:
            return Check(OK)
        if err <= self.max_err:
            return Check(OK, data={"err": round(err, 4)})
        return Check(BROKEN, f"tcp deviated {err:.3f} m from path", data={"err": round(err, 4)})

    def resolve(self, window) -> Optional[Resolution]:
        if not window.frames:
            return None
        _, last_o = window.frames[-1]
        return Resolution(True, last_o.p.tolist(), "evidence:realign_to_path")

    def best_guess(self, window) -> Optional[Resolution]:
        return Resolution(True, None, "best_guess:continue", uncertain=True)


class RouteStickField:
    """Staged channel-potential field for RouteStick."""

    def __init__(
        self,
        ctx,
        traj: np.ndarray,
        segments: list[np.ndarray],
        stick_xys: list[np.ndarray],
        ev_reasons: list[str],
    ):
        self.ctx = ctx
        self.log = ctx.log
        self.traj = np.asarray(traj, dtype=float)
        self.segments = segments
        self.stick_xys = stick_xys
        self.ev_reasons = list(ev_reasons)

        self.seg_idx = 0
        self.cursor = 1 if len(segments[0]) > 1 else 0
        self.settle_steps = 0
        self.seg_wait = 0
        self._plan_rem = 0
        self.chunk_len = int(ctx.opts.get("chunk_len", 16))
        self.max_settle = int(ctx.opts.get("max_settle", 40))
        self._changed = True

        self.fc = FailureCounter(reperceive_after=2, give_up_after=6, log=ctx.log)
        self.monitor = PremiseMonitor(
            [PathTrackingPremise(self, max_err=0.06)],
            step_limit=ctx.step_limit,
            reserve=60,
            quiet=4,
            quiet_max=20,
            max_rebuilds=0,
            on_resolved=self._on_resolved,
            log=ctx.log,
            trace=ctx.trace,
        )
        self._stages = self._build_stages()

    def _make_bumps(self) -> list[Bump]:
        return [
            Bump(f"stick_{i}", np.array([xy[0], xy[1], 0.05]), np.array([0.025, 0.025, 0.08]))
            for i, xy in enumerate(self.stick_xys)
        ]

    def _build_stages(self) -> list[Stage]:
        stages: list[Stage] = []
        for idx, seg in enumerate(self.segments):
            goal = seg[-1].copy()
            stages.append(
                Stage(
                    name=f"route_seg_{idx}",
                    goal=goal,
                    sigma=np.array([0.015, 0.015, 0.015]),
                    workspace=Workspace(goal, radius=0.02, z_max=0.14),
                    bumps=self._make_bumps(),
                    prompt=self.ctx.instruction,
                    gripper=-1.0,
                    transit_z=0.15,
                    floor_z=0.04,
                )
            )
        final_goal = self.traj[-1].copy()
        stages.append(
            Stage(
                name="settle",
                goal=final_goal,
                sigma=np.array([0.012, 0.012, 0.012]),
                workspace=Workspace(final_goal, radius=0.025, z_max=0.14),
                bumps=self._make_bumps(),
                prompt=self.ctx.instruction,
                gripper=-1.0,
                transit_z=0.15,
                floor_z=0.04,
            )
        )
        return stages

    def path_distance(self, p: np.ndarray) -> Optional[float]:
        if self.seg_idx < len(self.segments):
            seg = self.segments[self.seg_idx]
            return float(np.min(np.linalg.norm(seg - p[None, :], axis=1)))
        return float(np.linalg.norm(p - self.traj[-1]))

    def _on_resolved(self, name: str, res: Resolution):
        if name == "path_tracking" and self.seg_idx < len(self.segments):
            seg = self.segments[self.seg_idx]
            if res.value is not None:
                p = np.asarray(res.value, dtype=float)
                dists = np.linalg.norm(seg - p[None, :], axis=1)
                self.cursor = min(int(np.argmin(dists)) + 1, len(seg))
            self._plan_rem = 0
            self.fc.fail(f"seg_{self.seg_idx}", approach="channel", why=res.how)
            self._changed = True

    # ---- runtime interface ----
    def stage(self) -> Stage:
        return self._stages[min(self.seg_idx, len(self._stages) - 1)]

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def forced_plan(self, o):
        if self.monitor.hold:
            pts = [o.p.copy() for _ in range(4)]
            self._plan_rem = len(pts)
            return {"name": "route_hold", "points": pts, "grippers": [-1.0] * len(pts)}

        if self.seg_idx < len(self.segments):
            seg = self.segments[self.seg_idx]
            if self.cursor < len(seg):
                end = min(len(seg), self.cursor + self.chunk_len)
                raw_pts = [p.copy() for p in seg[self.cursor : end]]
                self.cursor = end
                pts: list[np.ndarray] = []
                if float(np.linalg.norm(raw_pts[0] - o.p)) > 0.012:
                    pts.extend(_interp_bridge(o.p, raw_pts[0], max_step=0.007))
                    pts.extend(raw_pts[1:])
                else:
                    pts = raw_pts
                self._plan_rem = len(pts)
                return {
                    "name": f"route_arc_{self.seg_idx}",
                    "points": pts,
                    "grippers": [-1.0] * len(pts),
                }
            # Waiting briefly at end of segment for physical TCP to settle.
            goal = seg[-1].copy()
            pts = _interp_bridge(o.p, goal, max_step=0.006)
            while len(pts) < 4:
                pts.append(goal.copy())
            self._plan_rem = len(pts)
            return {
                "name": f"route_seg_settle_{self.seg_idx}",
                "points": pts,
                "grippers": [-1.0] * len(pts),
            }

        # Final settle at trajectory endpoint; if still not terminated after max_settle,
        # hand over to the policy as a graceful fallback.
        if self.settle_steps < self.max_settle:
            goal = self.traj[-1].copy()
            pts = _interp_bridge(o.p, goal, max_step=0.006)
            while len(pts) < 6:
                pts.append(goal.copy())
            self._plan_rem = len(pts)
            return {"name": "route_final_settle", "points": pts, "grippers": [-1.0] * len(pts)}
        return None

    def update(self, o) -> list[str]:
        ev: list[str] = []
        self._plan_rem = max(0, self._plan_rem - 1)
        self.monitor.update(o, o.step)

        if self.seg_idx < len(self.segments):
            seg = self.segments[self.seg_idx]
            if self.cursor >= len(seg):
                dist = float(np.linalg.norm(o.p - seg[-1]))
                if self._plan_rem == 0:
                    self.seg_wait += 1
                if (self._plan_rem == 0 and (dist <= 0.012 or self.seg_wait >= 8)) or (
                    dist <= 0.005 and self._plan_rem <= 2
                ):
                    ev.append(f"route_seg_{self.seg_idx} done (err={dist:.4f}m)")
                    self.seg_idx += 1
                    self.seg_wait = 0
                    self._plan_rem = 0
                    if self.seg_idx < len(self.segments):
                        self.cursor = 1 if len(self.segments[self.seg_idx]) > 1 else 0
                    self._changed = True
        else:
            self.settle_steps += 1
        return ev

    def ledger(self) -> dict:
        return {
            "stage": self.stage().name,
            "n_segments": len(self.segments),
            "seg_idx": self.seg_idx,
            "n_sticks": len(self.stick_xys),
            "traj_len": len(self.traj),
            "ev_reasons": self.ev_reasons,
            "retries": self.fc.summary(),
            "premises": self.monitor.ledger(),
        }


def build_plus(ctx):
    """Build RouteStickField from conditioning video trajectory and depth-detected sticks."""
    npz_path = Path(ctx.dump) / "demo.npz"
    if not npz_path.exists():
        raise RuntimeError(f"missing {npz_path}")
    npz = np.load(npz_path)

    traj, reasons = _extract_trajectory(ctx, npz)
    ok_cnt, r_cnt = ec.count_plausible(len(traj), lo=10, hi=2000, what="demo_traj")
    if not ok_cnt:
        reasons.extend(r_cnt)

    if len(traj) >= 2:
        start_err = float(np.linalg.norm(traj[0] - ctx.episode.obs.p))
        if start_err > 0.08:
            reasons.append(f"start mismatch {start_err:.3f} m")
        max_jump = float(np.max(np.linalg.norm(np.diff(traj, axis=0), axis=1)))
        if max_jump > 0.08:
            reasons.append(f"trajectory jump {max_jump:.3f} m")

    if len(traj) < 10:
        raise RuntimeError(f"unusable RouteStick trajectory: {reasons}")

    segments = _segment_trajectory(traj)
    stick_xys = _detect_sticks(ctx, npz)
    ctx.log(
        f"RouteStick build: traj={len(traj)} pts, segments={len(segments)} "
        f"({[len(s) for s in segments]}), sticks={len(stick_xys)}, "
        f"start={np.round(traj[0], 3).tolist()}, end={np.round(traj[-1], 3).tolist()}, "
        f"reasons={reasons}"
    )
    return RouteStickField(ctx, traj, segments, stick_xys, reasons)
