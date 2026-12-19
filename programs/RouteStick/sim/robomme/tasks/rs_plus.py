"""RouteStick task field (Tier 1, Demo-Only, 0 runtime VLM calls) for Compass2 / RoboMME.

RouteStick uses the stick-tool Panda (`robot="tool"`). The conditioning video demonstrates the exact
3D path of the stick tip navigating around vertical pillars on the table between target discs at
constant height (z ~ 0.070 m) and top-down orientation.

Compilation (`build_plus`):
  1. Extracts the stick-tip trajectory from `ctx.dump / "demo.npz"` (`eef[:video_len, :3]`, falling
     back to `plus_geo.panda_fk(joints) + calibrated fk_offset` if any EEF samples are missing).
  2. Arc-length resamples the path to smooth, IK-safe spacing (<= 6 mm/step) while preserving exact
     endpoints and curvature.
  3. Detects the table pillars across sampled conditioning-video frames using `plus_geo.detect`
     (geometry-first depth segmentation) and builds non-target `Bump`s + clearance diagnostics.

Execution (`RouteStickField`):
  - Follows the compiled trajectory with closed-loop monotonic-window waypoint tracking via
    `forced_plan` (channel trajectory primitive, non-contact) at constant top-down orientation.
  - Handles looping/reversing routes cleanly via monotonic local lookahead (never global NN).
  - Includes `FailureCounter` stall/lag recovery and a final settle + tight-workspace `pi0.5`
    fallback stage (`policy_finish`) with pillar `Bump`s if the episode has not terminated yet.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from field import Bump, Stage, Workspace
from tasks import plus_geo
from tasks.plus_retry import FailureCounter
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="RouteStick",
    build_plus="tasks.rs_plus:build_plus",
    robot="tool",
    skill=None,
    opts={
        "max_model_calls": 0,
        "max_step": 0.006,       # max waypoint spacing along resampled path, m
        "min_step": 0.0005,      # deduplication threshold for consecutive points, m
        "chunk_len": 16,         # waypoints emitted per forced_plan call
        "settle_steps": 16,      # dwell steps at final waypoint before policy fallback
        "track_window": 20,      # monotonic forward search window (waypoints)
        "reach_tol": 0.012,      # waypoint reached tolerance, m
        "lag_tol": 0.025,        # loose progress tolerance when slightly lagging, m
        "bridge_tol": 0.008,     # insert smooth linear bridge if current TCP is farther than this, m
        "stall_steps": 32,       # steps without cursor progress before retry nudge
        "pillar_radius": 0.028,  # horizontal Bump semi-axis around each detected pillar, m
        "pillar_z_half": 0.060,  # vertical Bump semi-axis around each detected pillar, m
    },
)


def _calibrate_fk_offset(reset: dict | None, demo_joints: np.ndarray | None = None,
                         demo_eef: np.ndarray | None = None) -> np.ndarray:
    """Calibrate world-frame TCP offset relative to `plus_geo.panda_fk` from observed reset/demo state."""
    if reset is not None:
        q = reset.get("joints")
        eef = reset.get("eef")
        if q is not None and eef is not None:
            q = np.asarray(q, dtype=float).ravel()
            eef = np.asarray(eef, dtype=float).ravel()
            if len(q) >= 7 and len(eef) >= 3 and np.all(np.isfinite(q[:7])) and np.all(np.isfinite(eef[:3])):
                _, T = plus_geo.panda_fk(q[:7])
                return eef[:3] - (T[:3, 3] + plus_geo.BASE_DEFAULT)
    if demo_joints is not None and demo_eef is not None:
        for q, e in zip(demo_joints, demo_eef):
            if np.all(np.isfinite(q[:7])) and np.all(np.isfinite(e[:3])):
                _, T = plus_geo.panda_fk(q[:7])
                return e[:3] - (T[:3, 3] + plus_geo.BASE_DEFAULT)
    # Measured nominal stick-tip offset below Panda gripper TCP (0.0466 m)
    return np.array([0.0, 0.0, -0.0466], dtype=float)


def extract_video_trajectory(demo_npz_path: str | Path, video_len: int,
                             reset: dict | None = None) -> tuple[np.ndarray, str]:
    """Extract the 3D stick-tip trajectory (N, 3) from conditioning-video frames in `demo.npz`.

    Uses `eef[:video_len, :3]` directly when finite, seamlessly falling back per-frame to
    `plus_geo.panda_fk(joints) + calibrated fk_offset` when EEF is missing or NaN.
    """
    data = np.load(str(demo_npz_path))
    eef_all = np.asarray(data["eef"], dtype=float) if "eef" in data else None
    joints_all = np.asarray(data["joints"], dtype=float) if "joints" in data else None

    total = len(eef_all) if eef_all is not None else (len(joints_all) if joints_all is not None else 0)
    n_vid = int(video_len) if video_len and video_len > 0 else max(0, total - 1)
    n_vid = min(n_vid, total)
    if n_vid < 2:
        raise RuntimeError(f"insufficient conditioning video frames ({n_vid})")

    eef_vid = eef_all[:n_vid, :3] if eef_all is not None else np.full((n_vid, 3), np.nan)
    joints_vid = joints_all[:n_vid, :7] if joints_all is not None else None
    fk_off = _calibrate_fk_offset(reset, joints_vid, eef_vid)

    pts = []
    used_eef, used_fk = 0, 0
    for i in range(n_vid):
        if np.all(np.isfinite(eef_vid[i])):
            pts.append(eef_vid[i].copy())
            used_eef += 1
        elif joints_vid is not None and np.all(np.isfinite(joints_vid[i])):
            _, T = plus_geo.panda_fk(joints_vid[i])
            pts.append(T[:3, 3] + plus_geo.BASE_DEFAULT + fk_off)
            used_fk += 1
    if len(pts) < 2:
        raise RuntimeError(f"could not recover trajectory from demo.npz (valid={len(pts)}/{n_vid})")
    src = "eef" if used_fk == 0 else ("fk" if used_eef == 0 else f"mixed({used_eef}eef+{used_fk}fk)")
    return np.asarray(pts, dtype=float), src


def resample_polyline(points: np.ndarray, max_step: float = 0.006, min_step: float = 0.0005) -> np.ndarray:
    """Resample a 3D polyline so consecutive points are spaced in [min_step, max_step] while
    preserving exact start/end points and every intermediate vertex on the original curve."""
    pts = np.asarray(points, dtype=float)
    if len(pts) <= 1:
        return pts.copy()
    out = [pts[0].copy()]
    for p in pts[1:]:
        prev = out[-1]
        d = float(np.linalg.norm(p - prev))
        if d < min_step:
            continue
        if d > max_step:
            n_sub = int(np.ceil(d / max_step))
            for k in range(1, n_sub + 1):
                out.append(prev + (p - prev) * (k / n_sub))
        else:
            out.append(p.copy())
    # Always preserve the exact final target point
    if np.linalg.norm(out[-1] - pts[-1]) > 1e-6:
        prev = out[-1]
        d = float(np.linalg.norm(pts[-1] - prev))
        if d > max_step:
            n_sub = int(np.ceil(d / max_step))
            for k in range(1, n_sub + 1):
                out.append(prev + (pts[-1] - prev) * (k / n_sub))
        else:
            out.append(pts[-1].copy())
    return np.asarray(out, dtype=float)


def detect_pillars_from_demo(demo_npz_path: str | Path, video_len: int, extrinsic: np.ndarray,
                             K: np.ndarray | None = None, n_samples: int = 12) -> list[np.ndarray]:
    """Detect vertical table pillars across sampled conditioning-video frames via `plus_geo.detect`."""
    try:
        data = np.load(str(demo_npz_path))
        rgbs = data["rgb"]
        depths = data["depth"]
        joints = data["joints"] if "joints" in data else None
        eefs = data["eef"] if "eef" in data else None
    except Exception:          # noqa: BLE001
        return []

    total = len(rgbs)
    n_vid = min(int(video_len) if video_len and video_len > 0 else total, total)
    if n_vid == 0:
        return []
    idxs = np.unique(np.linspace(0, n_vid - 1, min(n_samples, n_vid)).round().astype(int))
    obs_pts = []
    for t in idxs:
        q = joints[t] if (joints is not None and np.all(np.isfinite(joints[t]))) else None
        eef = eefs[t] if (eefs is not None and np.all(np.isfinite(eefs[t, :3]))) else None
        fr = plus_geo.Frame(
            rgb=np.asarray(rgbs[t]),
            depth=np.asarray(depths[t]),
            extrinsic=np.asarray(extrinsic, dtype=float),
            K=K,
            q=q,
            eef=eef,
            finger=0.0,
            cam="front",
            step=int(t),
        )
        sc = plus_geo.detect(fr, drop=())
        for o in sc.objects:
            if 0.075 < o.top < 0.130 and o.area > 0.0010:
                obs_pts.append((np.asarray(o.xy, dtype=float), bool(o.edge)))

    clusters: list[list[tuple[np.ndarray, bool]]] = []
    for xy, edge in obs_pts:
        placed = False
        for c in clusters:
            mean_xy = np.mean([x[0] for x in c], axis=0)
            if np.linalg.norm(xy - mean_xy) < 0.04:
                c.append((xy, edge))
                placed = True
                break
        if not placed:
            clusters.append([(xy, edge)])

    min_obs = 2 if len(idxs) >= 4 else 1
    pillars = []
    for c in clusters:
        if len(c) < min_obs:
            continue
        clean = [x[0] for x in c if not x[1]]
        pts_use = clean if clean else [x[0] for x in c]
        pillars.append(np.mean(pts_use, axis=0))
    pillars.sort(key=lambda p: (float(p[1]), float(p[0])))
    return pillars


def _segment_indices(path: np.ndarray, seg_arc: float = 0.25) -> list[int]:
    """Partition `path` into logical stage end-indices (~1 arc per 0.25 m)."""
    if len(path) <= 2:
        return [len(path) - 1]
    ds = np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(ds)])
    total_len = float(cum[-1])
    n_segs = max(1, int(round(total_len / seg_arc)))
    ends = []
    for s in range(1, n_segs):
        target_d = total_d = (s / n_segs) * total_len
        idx = int(np.searchsorted(cum, target_d))
        idx = max(1, min(len(path) - 2, idx))
        if not ends or idx > ends[-1]:
            ends.append(idx)
    ends.append(len(path) - 1)
    return ends


class RouteStickField:
    """Closed-loop trajectory-following task field for RouteStick with pillar Bumps and policy fallback."""

    def __init__(self, ctx, path: np.ndarray, pillars: list[np.ndarray], traj_source: str = "eef"):
        self.ctx = ctx
        self.log = ctx.log
        self.opts = dict(SPEC.opts)
        self.opts.update(getattr(ctx, "opts", None) or {})

        self.path = np.asarray(path, dtype=float)
        self.pillars = [np.asarray(p, dtype=float)[:2] for p in pillars]
        self.traj_source = traj_source

        self.max_step = float(self.opts["max_step"])
        self.chunk_len = int(self.opts["chunk_len"])
        self.settle_steps = int(self.opts["settle_steps"])
        self.track_window = int(self.opts["track_window"])
        self.reach_tol = float(self.opts["reach_tol"])
        self.lag_tol = float(self.opts["lag_tol"])
        self.bridge_tol = float(self.opts["bridge_tol"])
        self.stall_steps = int(self.opts["stall_steps"])
        self.pillar_radius = float(self.opts["pillar_radius"])
        self.pillar_z_half = float(self.opts["pillar_z_half"])

        self.seg_ends = _segment_indices(self.path, seg_arc=0.25)
        self._stages = self._build_stages()
        self._cursor = 0
        self._seg_idx = 0
        self._route_done = False
        self._settle_count = 0
        self._policy_mode = False
        self._changed = True
        self._steps_since_progress = 0
        self._last_cursor = 0
        self._max_track_err = 0.0
        self.retries = FailureCounter(reperceive_after=2, give_up_after=6, log=self.log)

        if self.pillars:
            p_arr = np.asarray(self.pillars, dtype=float)
            d_all = np.linalg.norm(self.path[:, None, :2] - p_arr[None, :, :], axis=2)
            self.min_pillar_clearance = float(d_all.min())
        else:
            self.min_pillar_clearance = None

    def _make_bumps(self) -> list[Bump]:
        return [
            Bump(
                name=f"pillar_{i}",
                centre=np.array([float(px), float(py), 0.05], dtype=float),
                half=np.array([self.pillar_radius, self.pillar_radius, self.pillar_z_half], dtype=float),
                weight=1.0,
            )
            for i, (px, py) in enumerate(self.pillars)
        ]

    def _build_stages(self) -> list[Stage]:
        stages = []
        prompt = self.ctx.instruction
        for i, end_idx in enumerate(self.seg_ends):
            goal = self.path[end_idx].copy()
            stages.append(
                Stage(
                    name=f"route_{i}",
                    goal=goal,
                    sigma=np.array([0.02, 0.02, 0.02], dtype=float),
                    workspace=Workspace(goal, radius=0.04, z_max=0.14, guard=0.15),
                    bumps=self._make_bumps(),
                    prompt=prompt,
                    gripper=-1.0,
                    transit_z=0.16,
                    floor_z=0.03,
                )
            )
        final_goal = self.path[-1].copy()
        stages.append(
            Stage(
                name="settle",
                goal=final_goal,
                sigma=np.array([0.015, 0.015, 0.015], dtype=float),
                workspace=Workspace(final_goal, radius=0.04, z_max=0.14, guard=0.15),
                bumps=self._make_bumps(),
                prompt=prompt,
                gripper=-1.0,
                transit_z=0.16,
                floor_z=0.03,
            )
        )
        stages.append(
            Stage(
                name="policy_finish",
                goal=final_goal,
                sigma=np.array([0.02, 0.02, 0.02], dtype=float),
                workspace=Workspace(final_goal, radius=0.06, z_max=0.14, guard=0.15),
                bumps=self._make_bumps(),
                prompt=prompt,
                gripper=-1.0,
                transit_z=0.16,
                floor_z=0.03,
            )
        )
        return stages

    def stage(self) -> Stage:
        if self._policy_mode:
            return self._stages[-1]
        if self._route_done:
            return self._stages[-2]
        return self._stages[min(self._seg_idx, len(self.seg_ends) - 1)]

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def gripper(self, o, cmd: float) -> float:
        return -1.0

    def forced_plan(self, o) -> dict | None:
        if self._policy_mode:
            return None

        p = np.asarray(o.p, dtype=float)[:3]

        if self._route_done:
            rem = max(1, min(8, self.settle_steps - self._settle_count))
            pts = np.repeat(self.path[-1][None, :], rem, axis=0)
            return {
                "name": "route_settle",
                "points": pts,
                "grippers": [-1.0] * len(pts),
            }

        start_idx = min(self._cursor + 1, len(self.path) - 1)
        pts: list[np.ndarray] = []

        # Smooth bridge from current measured TCP to next waypoint if offset exceeds bridge_tol
        d0 = float(np.linalg.norm(self.path[start_idx] - p))
        if d0 > self.bridge_tol:
            n_br = max(1, int(np.ceil(d0 / self.max_step)))
            n_br = min(n_br, self.chunk_len)
            for k in range(1, n_br + 1):
                pts.append(p + (self.path[start_idx] - p) * (k / n_br))
            idx = start_idx + 1
        else:
            idx = start_idx

        while len(pts) < self.chunk_len and idx < len(self.path):
            pts.append(self.path[idx].copy())
            idx += 1

        if not pts:
            pts.append(self.path[-1].copy())

        return {
            "name": f"route_follow_seg{self._seg_idx}",
            "points": np.asarray(pts, dtype=float),
            "grippers": [-1.0] * len(pts),
        }

    def update(self, o) -> list[str]:
        ev: list[str] = []
        p = np.asarray(o.p, dtype=float)[:3]

        if self._policy_mode:
            return ev

        if self._route_done:
            self._settle_count += 1
            if self._settle_count >= self.settle_steps:
                self._policy_mode = True
                self._changed = True
                ev.append("settle complete -> policy_finish")
            return ev

        # Monotonic local lookahead search (safe on looping / reversing routes).
        # Advance to the closest waypoint in the forward window so corners are never cut.
        hi = min(len(self.path), self._cursor + self.track_window + 1)
        win = self.path[self._cursor:hi]
        dists = np.linalg.norm(win - p[None, :], axis=1)
        min_rel = int(np.argmin(dists))
        min_d = float(dists[min_rel])
        self._max_track_err = max(self._max_track_err, min_d)

        if min_rel > 0 and min_d <= self.lag_tol:
            new_cursor = self._cursor + min_rel
        else:
            new_cursor = self._cursor

        if new_cursor > self._cursor:
            self._cursor = new_cursor
            self._steps_since_progress = 0
            self.retries.success(f"wp_{self._cursor}")
        else:
            self._steps_since_progress += 1
            if self._steps_since_progress >= self.stall_steps:
                act = self.retries.fail(f"wp_{self._cursor}", approach=f"step_{o.step}",
                                        why=f"stall err={min_d*1000:.1f}mm")
                self._steps_since_progress = 0
                if self._cursor < len(self.path) - 1:
                    self._cursor += 1
                    ev.append(f"stall recovery ({act}): advance cursor to {self._cursor}/{len(self.path)-1}")
                else:
                    self._route_done = True
                    self._changed = True
                    ev.append("stall at final waypoint -> settle")

        # Advance logical segment index without interrupting smooth chunk execution
        while self._seg_idx < len(self.seg_ends) - 1 and self._cursor >= self.seg_ends[self._seg_idx]:
            self._seg_idx += 1
            ev.append(f"segment {self._seg_idx - 1} done -> route_{self._seg_idx} (cursor {self._cursor})")

        # Check completion of full compiled path
        end_dist = float(np.linalg.norm(p - self.path[-1]))
        if self._cursor >= len(self.path) - 1 and end_dist <= self.reach_tol:
            self._route_done = True
            self._settle_count = 0
            self._changed = True
            ev.append(f"route complete (end_err={end_dist*1000:.1f}mm) -> settle")

        return ev

    def ledger(self) -> dict:
        return {
            "stage": self.stage().name,
            "traj_source": self.traj_source,
            "n_waypoints": int(len(self.path)),
            "cursor": int(self._cursor),
            "n_segments": int(len(self.seg_ends)),
            "n_pillars": int(len(self.pillars)),
            "pillars_xy": [[round(float(p[0]), 4), round(float(p[1]), 4)] for p in self.pillars],
            "min_pillar_clearance_mm": None if self.min_pillar_clearance is None else round(self.min_pillar_clearance * 1000.0, 1),
            "max_track_err_mm": round(self._max_track_err * 1000.0, 1),
            "route_done": bool(self._route_done),
            "settle_count": int(self._settle_count),
            "policy_mode": bool(self._policy_mode),
            "retries": self.retries.summary(),
        }


def build_plus(ctx) -> RouteStickField:
    """Compile the conditioning video and table pillars into a `RouteStickField` (0 VLM calls)."""
    demo_npz = Path(ctx.dump) / "demo.npz"
    if not demo_npz.exists():
        raise RuntimeError(f"missing conditioning dump {demo_npz}")

    opts = dict(SPEC.opts)
    opts.update(getattr(ctx, "opts", None) or {})

    raw_path, traj_src = extract_video_trajectory(demo_npz, ctx.video_len, reset=ctx.reset)
    path = resample_polyline(raw_path, max_step=float(opts["max_step"]), min_step=float(opts["min_step"]))

    ext = np.asarray(ctx.reset["extrinsic"], dtype=float)
    K = ctx.reset.get("intrinsics")
    pillars = detect_pillars_from_demo(demo_npz, ctx.video_len, ext, K=K)

    field = RouteStickField(ctx, path, pillars, traj_source=traj_src)
    if ctx.log:
        clr = "n/a" if field.min_pillar_clearance is None else f"{field.min_pillar_clearance*1000:.1f}mm"
        ctx.log(
            f"RouteStick compiled: src={traj_src} raw={len(raw_path)} -> resampled={len(path)} wps "
            f"({len(field.seg_ends)} segs), pillars={len(pillars)}, min_clearance={clr}"
        )
    return field
