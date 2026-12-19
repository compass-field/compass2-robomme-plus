"""Compass2 Tier-1 (demo-only, 0 VLM calls) task field for RoboMME PatternLock.

PatternLock uses the rigid stick (tool) robot to retrace a sequence of grid dots shown in the
conditioning video. At reset, the stick starts over the first dot of the pattern at a constant
operating height (z ~ 0.070 m) with top-down orientation.

Compilation (`build_plus`):
  1. Reads the conditioning video from `ctx.dump / "demo.npz"` (`eef` primary, `joints` + Panda FK
     secondary, front RGB-D red-dot tracking tertiary).
  2. Extracts the ordered sequence of pattern vertices (corners via Ramer-Douglas-Peucker plus
     local speed minima for collinear intermediate dots, refined to the lowest-speed dwell frame).
  3. Detects visible grid dots on the reset frame via `plus_geo.detect` to place repulsive `Bump`s
     on all non-target dots.

Execution (`PatternLockField`):
  - One `Stage` per target waypoint (plus a terminal `"done"` hold stage), each with a tight
    `Workspace` W_k around the target dot and non-target dot `Bump`s.
  - `forced_plan(o)` generates smooth, bounded-step (5 mm/step) Cartesian segments projected onto
    the exact line `[prev_waypoint, target_waypoint]` with settle frames at each vertex, ensuring
    zero drift onto non-target dots and fast completion well within `max_steps=1300`.
  - `FailureCounter` handles any stage stagnation or terminal micro-recentering without VLM calls.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from field import Bump, Stage, Workspace
from tasks.plus_geo import BASE_DEFAULT, Frame, backproject, detect, panda_fk
from tasks.plus_retry import FailureCounter
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="PatternLock",
    build_plus="tasks.pl_plus:build_plus",
    robot="tool",
    skill=None,
    opts={"max_model_calls": 0},
)

STEP_M = 0.005        # Cartesian step per control action (m); matches expert median ~4.5 mm/step
CHUNK_STEPS = 12      # Points per forced_plan chunk before replanning from measured TCP
REACH_TIGHT = 0.007   # Immediate waypoint arrival tolerance in XY (m)
REACH_LOOSE = 0.011   # Two-step dwell arrival tolerance in XY (m)
REACH_Z = 0.015       # Vertical arrival tolerance (m)


# ---------------------------------------------------------------------------
# Waypoint extraction from conditioning video
# ---------------------------------------------------------------------------
def _rdp_indices(pts_xy: np.ndarray, eps: float = 0.008) -> list[int]:
    """Return sorted Ramer-Douglas-Peucker vertex indices for a 2D polyline."""
    n = len(pts_xy)
    if n <= 2:
        return list(range(n))

    def _rec(i: int, j: int) -> list[int]:
        if j <= i + 1:
            return []
        a, b = pts_xy[i], pts_xy[j]
        ab = b - a
        L2 = float(ab @ ab)
        rel = pts_xy[i + 1 : j] - a
        if L2 < 1e-12:
            d = np.linalg.norm(rel, axis=1)
        else:
            t = np.clip((rel @ ab) / L2, 0.0, 1.0)
            d = np.linalg.norm(rel - t[:, None] * ab, axis=1)
        k_rel = int(np.argmax(d))
        if float(d[k_rel]) > eps:
            k = i + 1 + k_rel
            return _rec(i, k) + [k] + _rec(k, j)
        return []

    return [0] + _rec(0, n - 1) + [n - 1]


def extract_waypoints(
    xyz: np.ndarray,
    rdp_eps: float = 0.008,
    pause_speed: float = 0.0015,
    min_sep: float = 0.05,
    z_ref: float | None = None,
) -> np.ndarray:
    """Extract ordered pattern waypoints (corners + dwell vertices) from demo TCP trajectory (N, 3)."""
    xyz = np.asarray(xyz, dtype=float)
    if xyz.ndim != 2 or len(xyz) == 0:
        return np.zeros((0, 3), dtype=float)
    if len(xyz) == 1:
        out = xyz.copy()
    else:
        n = len(xyz)
        sp = np.linalg.norm(np.diff(xyz[:, :2], axis=0), axis=1)
        v = np.minimum(np.r_[sp[0], sp], np.r_[sp, sp[-1]])

        # 1. Geometric corners (RDP in XY)
        cand = set(_rdp_indices(xyz[:, :2], eps=rdp_eps))
        # 2. Local speed minima (intermediate collinear dots where the arm decelerates)
        if n >= 5:
            for i in range(2, n - 2):
                if v[i] < pause_speed and v[i] <= v[i - 1] and v[i] <= v[i + 1]:
                    cand.add(i)

        # 3. Cluster nearby candidates and pick the lowest-speed dwell point per interior cluster
        ordered = sorted(cand)
        clusters: list[list[int]] = [[ordered[0]]]
        for k in ordered[1:]:
            if np.linalg.norm(xyz[k, :2] - xyz[clusters[-1][-1], :2]) < min_sep:
                clusters[-1].append(k)
            else:
                clusters.append([k])

        kept: list[int] = []
        for ci, cl in enumerate(clusters):
            if ci == 0:
                kept.append(0)
            elif ci == len(clusters) - 1:
                kept.append(n - 1)
            else:
                lo = max(1, min(cl) - 4)
                hi = min(n - 2, max(cl) + 4)
                kept.append(lo + int(np.argmin(v[lo : hi + 1])))
        out = xyz[kept].copy()

    if z_ref is not None and np.isfinite(z_ref):
        out[:, 2] = np.clip(out[:, 2], z_ref - 0.015, z_ref + 0.015)
    return out


def _trajectory_from_joints(
    joints: np.ndarray,
    reset_q: np.ndarray | None,
    reset_p: np.ndarray | None,
) -> np.ndarray | None:
    """Recover world TCP positions from 7-DOF joint angles via Panda FK calibrated to reset."""
    if joints is None or len(joints) < 2:
        return None
    q = np.asarray(joints, dtype=float)
    if q.ndim != 2 or q.shape[1] < 7:
        return None
    ok = np.all(np.isfinite(q[:, :7]), axis=1)
    if ok.sum() < 2:
        return None
    offset = np.array([0.0, 0.0, -0.0466], dtype=float)
    if reset_q is not None and reset_p is not None:
        rq = np.asarray(reset_q, dtype=float).ravel()[:7]
        rp = np.asarray(reset_p, dtype=float).ravel()[:3]
        if np.all(np.isfinite(rq)) and np.all(np.isfinite(rp)):
            fk0 = panda_fk(rq)[1][:3, 3] + BASE_DEFAULT
            offset = rp - fk0
    pts = [panda_fk(row[:7])[1][:3, 3] + BASE_DEFAULT + offset for row in q[ok]]
    return np.asarray(pts, dtype=float)


def _trajectory_from_rgb(
    rgb: np.ndarray,
    depth: np.ndarray,
    extrinsic: np.ndarray,
    K: np.ndarray | None,
    z_ref: float,
) -> np.ndarray | None:
    """Visual fallback: track red highlighted dot centroids in conditioning RGB-D frames."""
    if rgb is None or depth is None or extrinsic is None or len(rgb) < 2:
        return None
    pts = []
    for t in range(len(rgb)):
        im = np.asarray(rgb[t])
        red = (im[..., 0] > 150) & (im[..., 1] < 95) & (im[..., 2] < 95)
        if int(red.sum()) < 8:
            continue
        world = backproject(depth[t], extrinsic, K)
        w = world[red]
        w = w[np.all(np.isfinite(w), axis=1)]
        if len(w) < 4:
            continue
        med = np.median(w, axis=0)
        pts.append([float(med[0]), float(med[1]), float(z_ref)])
    if len(pts) < 2:
        return None
    return np.asarray(pts, dtype=float)


def compile_pattern_from_npz(
    npz_path: Path,
    video_len: int | None = None,
    reset_p: np.ndarray | None = None,
    reset_q: np.ndarray | None = None,
    extrinsic: np.ndarray | None = None,
    K: np.ndarray | None = None,
) -> tuple[np.ndarray, str]:
    """Compile conditioning-video trajectory into ordered waypoints (M, 3) and source label."""
    data = np.load(npz_path)
    n_total = len(data["rgb"]) if "rgb" in data else len(data["eef"])
    if video_len is not None and 0 < int(video_len) <= n_total:
        vid_n = int(video_len)
    else:
        vid_n = max(0, n_total - 1)
    if vid_n < 2:
        vid_n = n_total

    z_ref = float(reset_p[2]) if reset_p is not None and np.isfinite(reset_p[2]) else 0.0695
    traj = None
    source = "none"

    # 1. Primary: measured EEF trajectory from conditioning video
    if "eef" in data and len(data["eef"]) >= vid_n:
        eef = np.asarray(data["eef"][:vid_n, :3], dtype=float)
        ok = np.all(np.isfinite(eef), axis=1)
        if ok.sum() >= 2 and ok.mean() >= 0.8:
            traj = eef[ok]
            source = "demo_eef"

    # 2. Secondary: Panda FK from conditioning joints calibrated to reset
    if traj is None and "joints" in data and len(data["joints"]) >= vid_n:
        traj = _trajectory_from_joints(data["joints"][:vid_n], reset_q, reset_p)
        if traj is not None:
            source = "demo_joints_fk"

    # 3. Tertiary: visual red-dot centroid tracking from conditioning RGB-D
    if traj is None and "rgb" in data and "depth" in data and extrinsic is not None:
        traj = _trajectory_from_rgb(data["rgb"][:vid_n], data["depth"][:vid_n], extrinsic, K, z_ref)
        if traj is not None:
            source = "demo_rgb_red"

    if traj is None or len(traj) < 2:
        raise RuntimeError(f"PatternLock: failed to extract conditioning trajectory (vid_n={vid_n})")

    waypoints = extract_waypoints(traj, z_ref=z_ref)
    if len(waypoints) < 2:
        # Degenerate single-point fallback: use start and end of trajectory
        waypoints = np.vstack([traj[0], traj[-1]])
    return waypoints, source


def detect_grid_dots(reset_pkt: dict) -> list[np.ndarray]:
    """Detect visible grid dot XY centers on the reset frame using plus_geo (for non-target bumps)."""
    try:
        rgb = reset_pkt.get("rgb")
        depth = reset_pkt.get("depth")
        ext = reset_pkt.get("extrinsic")
        if depth is None or ext is None:
            return []
        fr = Frame(
            rgb=rgb,
            depth=depth,
            extrinsic=ext,
            K=reset_pkt.get("intrinsics"),
            q=reset_pkt.get("joints"),
            eef=reset_pkt.get("eef"),
            finger=float(reset_pkt.get("finger") or 0.0),
            cam="front",
            step=0,
        )
        sc = detect(fr)
        return [
            np.asarray(o.xy, dtype=float)
            for o in sc.objects
            if 0.006 <= o.top <= 0.035 and o.area < 0.005
        ]
    except Exception:  # noqa: BLE001
        return []


def _point_to_segment_dist(pt_xy: np.ndarray, a_xy: np.ndarray, b_xy: np.ndarray) -> float:
    """Euclidean distance from 2D point `pt_xy` to segment `[a_xy, b_xy]`."""
    ab = b_xy - a_xy
    L2 = float(ab @ ab)
    if L2 < 1e-12:
        return float(np.linalg.norm(pt_xy - a_xy))
    t = float(np.clip(((pt_xy - a_xy) @ ab) / L2, 0.0, 1.0))
    return float(np.linalg.norm(pt_xy - (a_xy + t * ab)))


# ---------------------------------------------------------------------------
# Task field
# ---------------------------------------------------------------------------
class PatternLockField:
    """Channel-potential stage machine for retracing the compiled PatternLock waypoint sequence."""

    def __init__(
        self,
        waypoints: np.ndarray,
        reset_p: np.ndarray,
        instruction: str,
        dots_xy: list[np.ndarray] | None = None,
        source: str = "demo_eef",
        log=None,
    ):
        self.waypoints = np.asarray(waypoints, dtype=float)
        self.reset_p = np.asarray(reset_p, dtype=float)[:3]
        self.instruction = instruction
        self.dots_xy = list(dots_xy or [])
        self.source = source
        self.log = log

        # Skip w_0 if the stick already starts on top of w_0 (the standard PatternLock reset)
        if len(self.waypoints) >= 2 and np.linalg.norm(self.reset_p[:2] - self.waypoints[0, :2]) <= 0.025:
            self.start_idx = 1
            self.prev_pt = self.waypoints[0].copy()
        else:
            self.start_idx = 0
            self.prev_pt = self.reset_p.copy()

        self.targets = self.waypoints[self.start_idx :].copy()
        if len(self.targets) == 0:
            self.targets = self.waypoints[-1:].copy()

        self.k = 0
        self._changed = True
        self.stage_steps = 0
        self._dwell = 0
        self.done_steps = 0
        self.retry = FailureCounter(reperceive_after=2, give_up_after=6, log=log)
        self._recenter_offsets = [
            np.array([0.004, 0.0, 0.0]),
            np.array([-0.004, 0.0, 0.0]),
            np.array([0.0, 0.004, 0.0]),
            np.array([0.0, -0.004, 0.0]),
        ]
        self._stages = self._make_stages()

    def _bumps_for_segment(self, a: np.ndarray, b: np.ndarray) -> list[Bump]:
        """Place repulsive bumps on all detected non-target dots clear of segment [a, b]."""
        bumps = []
        for idx, dxy in enumerate(self.dots_xy):
            if np.linalg.norm(dxy - b[:2]) < 0.035:
                continue
            if _point_to_segment_dist(dxy, a[:2], b[:2]) < 0.035:
                continue
            bumps.append(
                Bump(
                    name=f"dot_{idx}",
                    centre=np.array([dxy[0], dxy[1], 0.015], dtype=float),
                    half=np.array([0.024, 0.024, 0.090], dtype=float),
                    weight=1.0,
                )
            )
        return bumps

    def _make_stages(self) -> list[Stage]:
        stages: list[Stage] = []
        prev = self.prev_pt
        for i, tgt in enumerate(self.targets):
            z_t = float(tgt[2])
            stages.append(
                Stage(
                    name=f"trace_{i}",
                    goal=tgt.copy(),
                    sigma=np.array([0.015, 0.015, 0.015]),
                    workspace=Workspace(tgt.copy(), radius=0.018, z_max=z_t + 0.025, guard=0.15),
                    bumps=self._bumps_for_segment(prev, tgt),
                    prompt=self.instruction,
                    gripper=-1.0,
                    transit_z=z_t,
                    floor_z=max(0.04, z_t - 0.015),
                )
            )
            prev = tgt
        final = self.targets[-1]
        z_f = float(final[2])
        stages.append(
            Stage(
                name="done",
                goal=final.copy(),
                sigma=np.array([0.015, 0.015, 0.015]),
                workspace=Workspace(final.copy(), radius=0.018, z_max=z_f + 0.025, guard=0.15),
                bumps=self._bumps_for_segment(final, final),
                prompt=self.instruction,
                gripper=-1.0,
                transit_z=z_f,
                floor_z=max(0.04, z_f - 0.015),
            )
        )
        return stages

    # ---- runtime interface
    def stage(self) -> Stage:
        return self._stages[min(self.k, len(self._stages) - 1)]

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def gripper(self, o, cmd: float) -> float:
        return -1.0

    def forced_plan(self, o) -> dict | None:
        p = np.asarray(o.p, dtype=float)[:3]
        if self.k < len(self.targets):
            tgt = self.targets[self.k]
            prev = self.prev_pt
            seg = tgt - prev
            L = float(np.linalg.norm(seg[:2]))
            if L < 1e-6:
                pts = np.repeat(tgt[None, :], 4, axis=0)
            else:
                s0 = float(np.clip(((p[:2] - prev[:2]) @ seg[:2]) / (L * L), 0.0, 1.0))
                rem = (1.0 - s0) * L
                n_move = max(1, min(CHUNK_STEPS, int(np.ceil(rem / STEP_M))))
                pts_list = []
                reached_end = False
                for j in range(1, n_move + 1):
                    s_j = min(1.0, s0 + (j * STEP_M) / L)
                    p_seg = prev + s_j * seg
                    # Smooth lateral blend from current measured TCP onto the exact segment
                    if j <= 2 and np.linalg.norm(p[:2] - (prev[:2] + s0 * seg[:2])) > 0.002:
                        alpha = j / 3.0
                        pt = (1.0 - alpha) * p + alpha * p_seg
                        pt[2] = p_seg[2]
                    else:
                        pt = p_seg
                    pts_list.append(pt)
                    if s_j >= 1.0 - 1e-6:
                        reached_end = True
                        break
                if reached_end:
                    # Short settle dwell so the PD controller lands within < 2 mm of the dot center
                    pts_list.append(tgt.copy())
                    pts_list.append(tgt.copy())
                pts = np.asarray(pts_list, dtype=float)
            return {
                "name": f"trace segment {self.k}",
                "points": pts,
                "grippers": [-1.0] * len(pts),
            }

        # Terminal hold stage ("done"): stay steady on final dot, with gentle micro-recenter if needed
        final = self.targets[-1]
        if self.done_steps > 0 and self.done_steps % 40 == 0:
            off_idx = self.retry.next_approach("final_hold", list(range(len(self._recenter_offsets))))
            if off_idx is not None:
                self.retry.fail("final_hold", approach=off_idx, why="terminal hold micro-recenter")
                delta = self._recenter_offsets[off_idx]
                pts = np.array([final + delta, final + delta, final, final, final, final], dtype=float)
                return {"name": "final recenter", "points": pts, "grippers": [-1.0] * len(pts)}
        pts = np.repeat(final[None, :], 8, axis=0)
        return {"name": "hold final dot", "points": pts, "grippers": [-1.0] * len(pts)}

    def update(self, o) -> list[str]:
        ev: list[str] = []
        p = np.asarray(o.p, dtype=float)[:3]
        if self.k >= len(self.targets):
            self.done_steps += 1
            return ev

        self.stage_steps += 1
        tgt = self.targets[self.k]
        d_xy = float(np.linalg.norm(p[:2] - tgt[:2]))
        d_z = float(abs(p[2] - tgt[2]))

        if d_xy < REACH_LOOSE and d_z < REACH_Z:
            self._dwell += 1
        else:
            self._dwell = 0

        if (d_xy < REACH_TIGHT and d_z < REACH_Z) or self._dwell >= 2:
            ev.append(f"reached waypoint {self.k} (d_xy={d_xy * 1000:.1f}mm)")
            self.prev_pt = tgt.copy()
            self.k += 1
            self.stage_steps = 0
            self._dwell = 0
            self._changed = True
            return ev

        if self.stage_steps > 120:
            self.retry.fail(f"wp_{self.k}", approach=f"stagnant_{self.stage_steps}", why=f"d_xy={d_xy * 1000:.1f}mm")
            self.prev_pt = p.copy()
            self.stage_steps = 0
            self._dwell = 0
            self._changed = True
            ev.append(f"retry waypoint {self.k} from current tcp (d_xy={d_xy * 1000:.1f}mm)")
        return ev

    def ledger(self) -> dict:
        return {
            "source": self.source,
            "n_waypoints": int(len(self.waypoints)),
            "n_targets": int(len(self.targets)),
            "k": int(self.k),
            "stage": self.stage().name,
            "dots_detected": len(self.dots_xy),
            "waypoints": np.round(self.waypoints, 4).tolist(),
            "retry": self.retry.summary(),
            "model_calls": 0,
        }


def build_plus(ctx) -> PatternLockField:
    """Compile PatternLock conditioning video into a zero-VLM PatternLockField."""
    reset = ctx.reset or {}
    reset_p = reset.get("eef")
    if reset_p is None and getattr(ctx, "episode", None) is not None:
        reset_p = ctx.episode.obs.p
    reset_p = np.asarray(reset_p, dtype=float)[:3]
    reset_q = reset.get("joints")
    if reset_q is None and getattr(ctx, "episode", None) is not None:
        reset_q = ctx.episode.obs.q

    waypoints, source = compile_pattern_from_npz(
        Path(ctx.dump) / "demo.npz",
        video_len=getattr(ctx, "video_len", None),
        reset_p=reset_p,
        reset_q=reset_q,
        extrinsic=reset.get("extrinsic"),
        K=reset.get("intrinsics"),
    )
    dots_xy = detect_grid_dots(reset)
    if ctx.log:
        ctx.log(
            f"PatternLock compiled ({source}): {len(waypoints)} waypoints, "
            f"{len(dots_xy)} dots detected, start={np.round(waypoints[0], 3).tolist()}, "
            f"end={np.round(waypoints[-1], 3).tolist()}"
        )
    return PatternLockField(
        waypoints=waypoints,
        reset_p=reset_p,
        instruction=ctx.instruction,
        dots_xy=dots_xy,
        source=source,
        log=ctx.log,
    )
