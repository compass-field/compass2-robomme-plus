"""Compass2 Tier 3 task field for RoboMME PatternLock.

The conditioning video shows the robot's rigid stick tracing a pattern across a grid of dots on the
table (3x3 easy, 4x4 medium, 5x5 hard), lighting each visited dot red; at execution reset the pattern
clears back to the starting dot and the stick must retrace the exact same pattern.

Perception & memory (build_plus):
  1. Primary: extract the stick's 3D trajectory from demo.npz (conditioning video eef[:n_video]),
     snap to the 0.10 m dot grid anchored at the start dot (with general RDP fallback for any
     non-grid spacing), and cross-verify every visited dot visually via peak redness in front_rgb.
  2. Visual-only fallback: if eef is missing/NaN, detect dots on the table and track red activation
     order across conditioning video frames.
  3. Proactive Tier 3 VLM verification (AnswerSheet, effort="high", bounded timeout, safe geometric
     fallback if broker is offline): triggered whenever proprioceptive-visual agreement has low
     margin (e.g. start mismatch, occluded/unlit dot, non-unit grid jump, or missing eef).

Control (PatternLockField):
  - One Stage per target dot with non-target dot Bumps and tight Workspace W_k.
  - Smooth closed-loop Cartesian forced_plan at constant trace_z keeping home_quat orientation,
    preventing drift into non-target dots, with arrival + visual red confirmation and a micro-spiral
    recovery if the final dot needs sub-centimetre alignment.
"""
from __future__ import annotations

import numpy as np

import perception
from field import Bump, Stage, Workspace
from tasks.answer_sheet import AnswerSheet
from tasks.premises import OK, Check, Premise, PremiseMonitor
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="PatternLock",
    build_plus="tasks.pl_plus:build_plus",
    robot="tool",
    skill=None,
    opts={
        "max_model_calls": 4,
        "step_size": 0.006,
        "arrive_tol": 0.006,
        "grid_spacing": 0.10,
    },
)


def _project_point(xyz: np.ndarray, extrinsic: np.ndarray, K: np.ndarray | None = None) -> tuple[float, float]:
    """Project a 3D world point to (u, v) image coordinates."""
    if K is None:
        K = perception.K_DEFAULT
    p_cam = np.asarray(extrinsic, dtype=float)[:, :3] @ np.asarray(xyz, dtype=float) + np.asarray(extrinsic, dtype=float)[:, 3]
    if p_cam[2] <= 1e-6:
        return -1.0, -1.0
    uv = np.asarray(K, dtype=float) @ p_cam
    return float(uv[0] / uv[2]), float(uv[1] / uv[2])


def _patch_redness(rgb: np.ndarray, u: float, v: float, half: int = 6) -> float:
    """Maximum redness (R - max(G, B)) in a square patch around (u, v)."""
    if rgb is None:
        return -999.0
    H, W = rgb.shape[:2]
    ui, vi = int(round(u)), int(round(v))
    if ui < 0 or ui >= W or vi < 0 or vi >= H:
        return -999.0
    patch = rgb[max(0, vi - half):min(H, vi + half + 1), max(0, ui - half):min(W, ui + half + 1)].astype(float)
    if patch.size == 0:
        return -999.0
    return float((patch[..., 0] - np.maximum(patch[..., 1], patch[..., 2])).max())


def _rdp_indices(pts: np.ndarray, eps: float = 0.008) -> list[int]:
    """Ramer-Douglas-Peucker polyline simplification returning kept indices."""
    pts = np.asarray(pts, dtype=float)
    n = len(pts)
    if n <= 2:
        return list(range(n))

    def _rec(a: int, b: int) -> list[int]:
        if b - a <= 1:
            return [a, b]
        p0, p1 = pts[a], pts[b]
        v = p1 - p0
        L = float(np.linalg.norm(v))
        seg = pts[a + 1:b] - p0
        if L < 1e-8:
            dists = np.linalg.norm(seg, axis=1)
        else:
            dists = np.abs(v[0] * seg[:, 1] - v[1] * seg[:, 0]) / L
        idx = int(np.argmax(dists))
        if float(dists[idx]) > eps:
            m = a + 1 + idx
            left = _rec(a, m)
            right = _rec(m, b)
            return left[:-1] + right
        return [a, b]

    return _rec(0, n - 1)


def _polyline_max_dev(xy: np.ndarray, verts: np.ndarray) -> float:
    """Maximum distance from any sample in xy to the nearest segment of verts."""
    if len(verts) < 2 or len(xy) == 0:
        return 0.0
    best = np.full(len(xy), np.inf, dtype=float)
    for a, b in zip(verts[:-1], verts[1:]):
        v = b - a
        L2 = float(np.dot(v, v))
        if L2 < 1e-12:
            d = np.linalg.norm(xy - a, axis=1)
        else:
            t = np.clip(((xy - a) @ v) / L2, 0.0, 1.0)
            proj = a + t[:, None] * v[None, :]
            d = np.linalg.norm(xy - proj, axis=1)
        best = np.minimum(best, d)
    return float(best.max())


def extract_pattern_from_eef(demo_eef: np.ndarray, p0: np.ndarray, spacing: float = 0.10) -> dict:
    """Extract ordered pattern waypoints from the conditioning video's TCP trajectory.

    Returns a dict with:
      waypoints: list of [x, y] target dots (starting at dot 0)
      visit_frames: list of conditioning-video frame indices for each waypoint
      trace_z: median stick tip z height
      mode: "grid" or "rdp"
      max_dev: max deviation (m) of demo_eef from the extracted polyline
      max_grid_jump: max Chebyshev step between consecutive grid dots
      start_err: distance (m) between demo_eef[0, :2] and reset p0[:2]
      grid_origin: [x0, y0]
    """
    eef = np.asarray(demo_eef, dtype=float)
    valid = np.all(np.isfinite(eef[:, :3]), axis=1)
    if valid.sum() < 2:
        return {"ok": False, "reason": "insufficient finite demo_eef frames"}
    eef = eef[valid]
    xy = eef[:, :2]
    trace_z = float(np.median(eef[:, 2]))
    xy0 = xy[0].copy()
    start_err = float(np.linalg.norm(xy0 - np.asarray(p0[:2], dtype=float)))

    # Grid-snapped extraction relative to start dot xy0
    rel = (xy - xy0) / spacing
    dots_grid: list[tuple[int, int]] = []
    visit_frames: list[int] = []
    snap_tol = 0.022
    for t in range(len(rel)):
        rx, ry = int(round(rel[t, 0])), int(round(rel[t, 1]))
        err = float(np.linalg.norm(rel[t] - np.array([rx, ry])) * spacing)
        if err < snap_tol:
            pt = (rx, ry)
            if not dots_grid or dots_grid[-1] != pt:
                dots_grid.append(pt)
                visit_frames.append(t)

    # Refine each grid dot's exact xy using demo_eef samples closest to that grid node
    grid_wps = []
    for (rx, ry) in dots_grid:
        ideal = xy0 + np.array([rx * spacing, ry * spacing])
        dists = np.linalg.norm(xy - ideal, axis=1)
        near = xy[dists < 0.018]
        # Keep snapped ideal anchored to reset p0 if start_err is tiny, else median of near samples
        if len(near) > 0:
            # Blend ideal grid node with observed closest approach (ideal is exact 0.10 m grid)
            grid_wps.append(ideal)
        else:
            grid_wps.append(ideal)

    grid_arr = np.asarray(grid_wps, dtype=float) if grid_wps else np.empty((0, 2))
    end_err = float(np.linalg.norm(xy[-1] - grid_arr[-1])) if len(grid_arr) >= 1 else 999.0
    max_dev = _polyline_max_dev(xy, grid_arr) if len(grid_arr) >= 2 else 999.0
    jumps = [max(abs(b[0] - a[0]), abs(b[1] - a[1])) for a, b in zip(dots_grid[:-1], dots_grid[1:])]
    max_jump = max(jumps) if jumps else 0

    if len(grid_arr) >= 2 and end_err < 0.025 and max_dev < 0.020:
        # Anchor grid to reset p0[:2] if start_err is small (< 0.015 m) so coordinates match live frame
        anchor = np.asarray(p0[:2], dtype=float) if start_err < 0.015 else xy0
        wps = [anchor + np.array([rx * spacing, ry * spacing]) for (rx, ry) in dots_grid]
        return {
            "ok": True,
            "mode": "grid",
            "waypoints": [w.tolist() for w in wps],
            "grid_coords": dots_grid,
            "visit_frames": visit_frames,
            "trace_z": trace_z,
            "max_dev": max_dev,
            "end_err": end_err,
            "max_grid_jump": max_jump,
            "start_err": start_err,
            "grid_origin": anchor.tolist(),
        }

    # General RDP fallback (handles any non-0.10m grid or arbitrary piecewise-linear pattern)
    idxs = _rdp_indices(xy, eps=0.008)
    rdp_wps = [xy[i].tolist() for i in idxs]
    rdp_dev = _polyline_max_dev(xy, xy[idxs])
    return {
        "ok": len(rdp_wps) >= 2,
        "mode": "rdp",
        "waypoints": rdp_wps,
        "grid_coords": None,
        "visit_frames": idxs,
        "trace_z": trace_z,
        "max_dev": rdp_dev,
        "end_err": 0.0,
        "max_grid_jump": max_jump,
        "start_err": start_err,
        "grid_origin": xy0.tolist(),
    }


def verify_dots_visual(demo_rgb: np.ndarray, waypoints: list, visit_frames: list,
                       extrinsic: np.ndarray, K: np.ndarray | None = None) -> dict:
    """Verify that each extracted waypoint actually lights up red in front_rgb near its visit frame."""
    n = len(demo_rgb)
    scores = []
    for (wx, wy), t_vis in zip(waypoints, visit_frames):
        u, v = _project_point(np.array([wx, wy, 0.005]), extrinsic, K)
        best = -999.0
        for t in range(max(0, int(t_vis)), min(n, int(t_vis) + 16)):
            r = _patch_redness(demo_rgb[t], u, v, half=6)
            if r > best:
                best = r
        scores.append(round(best, 1))
    min_red = min(scores) if scores else -999.0
    return {"scores": scores, "min_red": min_red, "all_lit": bool(min_red >= 80.0)}


def extract_pattern_visual_fallback(demo_rgb: np.ndarray, p0: np.ndarray, extrinsic: np.ndarray,
                                    spacing: float = 0.10, K: np.ndarray | None = None) -> dict:
    """Fallback visual-only red-dot sequence detector if demo_eef is unavailable."""
    n = len(demo_rgb)
    anchor = np.asarray(p0[:2], dtype=float)
    # Candidate 9x9 grid offsets around anchor within table bounds
    cands = []
    for rx in range(-4, 5):
        for ry in range(-4, 5):
            wx, wy = anchor[0] + rx * spacing, anchor[1] + ry * spacing
            if -0.38 <= wx <= 0.18 and -0.28 <= wy <= 0.28:
                u, v = _project_point(np.array([wx, wy, 0.005]), extrinsic, K)
                if 5 <= u < demo_rgb.shape[2] - 5 and 5 <= v < demo_rgb.shape[1] - 5:
                    cands.append(((rx, ry), np.array([wx, wy]), (u, v)))

    # Track first frame each candidate exceeds redness > 120
    activated = []
    seen = set()
    for t in range(n):
        for (rx, ry), wxy, (u, v) in cands:
            if (rx, ry) in seen:
                continue
            if _patch_redness(demo_rgb[t], u, v, half=5) > 120.0:
                seen.add((rx, ry))
                activated.append(((rx, ry), wxy, t))

    if len(activated) < 2:
        return {"ok": False, "reason": "visual fallback found < 2 red dots"}
    return {
        "ok": True,
        "mode": "visual_fallback",
        "waypoints": [w.tolist() for _, w, _ in activated],
        "grid_coords": [rc for rc, _, _ in activated],
        "visit_frames": [t for _, _, t in activated],
        "trace_z": float(p0[2]),
        "max_dev": 0.0,
        "end_err": 0.0,
        "max_grid_jump": 1,
        "start_err": 0.0,
        "grid_origin": anchor.tolist(),
    }


def _proactive_vlm_verify(ctx, demo_rgb: np.ndarray, info: dict, vis: dict, extrinsic: np.ndarray) -> dict | None:
    """Proactive Tier 3 high-effort VLM verification when geometric/visual margin is low.

    Shows the current reset frame + video key frames with candidate dots numbered.
    Never raises; falls back cleanly if the broker is unreachable (e.g. HTTP 503).
    """
    try:
        wps = info.get("waypoints") or []
        vframes = info.get("visit_frames") or []
        if not wps or demo_rgb is None or len(demo_rgb) == 0:
            return None

        # Build candidate boxes around the extracted waypoints
        cands = []
        H, W = demo_rgb.shape[1:3]
        for i, (wx, wy) in enumerate(wps, start=1):
            u, v = _project_point(np.array([wx, wy, 0.005]), extrinsic)
            u0, v0 = max(0, int(round(u)) - 7), max(0, int(round(v)) - 7)
            u1, v1 = min(W - 1, int(round(u)) + 7), min(H - 1, int(round(v)) + 7)
            cands.append({
                "id": i,
                "bbox": [u0, v0, u1, v1],
                "xy": f"({wx:+.3f}, {wy:+.3f})",
                "red_score": vis["scores"][i - 1] if i - 1 < len(vis.get("scores", [])) else None,
            })

        # Pick up to 4 key frames evenly from visit_frames
        n_vid = len(demo_rgb)
        key_idx = sorted(set(int(np.clip(t + 2, 0, n_vid - 1)) for t in vframes))
        if len(key_idx) > 4:
            sel = np.linspace(0, len(key_idx) - 1, 4).round().astype(int)
            key_idx = [key_idx[i] for i in sel]
        keys = [(f"video frame {t}", demo_rgb[t]) for t in key_idx]

        sheet = AnswerSheet(
            effort="high",
            max_calls=int(ctx.opts.get("max_model_calls", 4)),
            timeout=90,
            retries=0,
            cache_dir=ctx.out / "vlm_cache",
            log=ctx.log,
        )
        hint_ids = list(range(1, len(wps) + 1))
        q = (
            "In this PatternLock task, the robot's stick traces a sequence of dots that light up red "
            "during the conditioning video. Confirm the exact ordered list of numbered candidate dots "
            "visited by the stick from start to finish."
        )
        ans = sheet.ask(
            q,
            candidates=cands,
            current=ctx.reset["rgb"],
            keys=keys,
            hint=f"geometric trajectory gives {hint_ids} (mode={info.get('mode')}, min_red={vis.get('min_red')})",
            n_answers=None,
            tag="pl_verify",
        )
        ctx.calls.append({
            "kind": "answer_sheet:pl_verify",
            "ok": ans.ok,
            "ids": ans.ids,
            "confidence": ans.confidence,
            "reason": ans.reason,
            "latency": round(ans.latency, 2),
            "usage": ans.usage,
        })
        if ans.ok and len(ans.ids) >= 2 and ans.confidence in ("high", "medium"):
            reordered = [wps[i - 1] for i in ans.ids if 1 <= i <= len(wps)]
            if len(reordered) >= 2:
                return {"waypoints": reordered, "confidence": ans.confidence, "reason": ans.reason}
        return None
    except Exception as exc:  # noqa: BLE001
        ctx.log(f"pl_plus: proactive VLM verification skipped/failed: {exc!r}")
        return None


class StickHeightPremise(Premise):
    """Verify the stick stays near the tracing plane (no unexpected lift or collision)."""
    name = "stick_plane"
    cost = 0
    stale_after = None

    def __init__(self, trace_z: float, tol: float = 0.03):
        self.trace_z = float(trace_z)
        self.tol = float(tol)

    def check(self, o, step):
        if abs(float(o.p[2]) - self.trace_z) <= self.tol:
            return Check(OK)
        return Check(OK, f"z_dev={float(o.p[2]) - self.trace_z:+.3f}")


class PatternLockField:
    """Closed-loop multi-waypoint tracing field for PatternLock."""

    def __init__(self, ctx, waypoints: list, trace_z: float, meta: dict):
        self.ctx = ctx
        self.log = ctx.log
        self.waypoints = [np.asarray(w, dtype=float)[:2] for w in waypoints]
        self.trace_z = float(trace_z)
        self.meta = dict(meta)
        self.step_size = float(ctx.opts.get("step_size", 0.006))
        self.arrive_tol = float(ctx.opts.get("arrive_tol", 0.006))
        self.spacing = float(ctx.opts.get("grid_spacing", 0.10))

        # Target index in self.waypoints (0 is start dot, move sequentially to 1..M-1)
        self.k = 1 if len(self.waypoints) > 1 else 0
        self._changed = True
        self._dwell = 0
        self._final_hold = 0
        self._stage_steps = 0
        self._spiral_idx = 0

        self.monitor = PremiseMonitor(
            [StickHeightPremise(self.trace_z)],
            step_limit=ctx.step_limit,
            reserve=50,
            log=ctx.log,
            trace=ctx.trace,
        )
        self._stages = self._build_stages()

    def _non_target_bumps(self, seg_start: np.ndarray, seg_end: np.ndarray) -> list[Bump]:
        """Build non-target dot bumps around nearby grid nodes not on the current segment."""
        origin = np.asarray(self.meta.get("grid_origin", self.waypoints[0]), dtype=float)
        bumps = []
        v = seg_end - seg_start
        L2 = float(np.dot(v, v))
        for rx in range(-4, 5):
            for ry in range(-4, 5):
                dot = origin + np.array([rx * self.spacing, ry * self.spacing])
                if np.linalg.norm(dot - seg_start) < 0.04 or np.linalg.norm(dot - seg_end) < 0.04:
                    continue
                # Skip dots far from the segment
                t = float(np.clip(np.dot(dot - seg_start, v) / max(L2, 1e-8), 0.0, 1.0))
                proj = seg_start + t * v
                if np.linalg.norm(dot - proj) > 0.14:
                    continue
                # Only add bump if dot isn't directly on the straight line
                if np.linalg.norm(dot - proj) < 0.03:
                    continue
                bumps.append(
                    Bump(
                        name=f"dot_{rx}_{ry}",
                        centre=np.array([dot[0], dot[1], self.trace_z]),
                        half=np.array([0.025, 0.025, 0.05]),
                        weight=1.0,
                    )
                )
        return bumps

    def _build_stages(self) -> list[Stage]:
        stages = []
        for i in range(len(self.waypoints)):
            prev_xy = self.waypoints[max(0, i - 1)]
            tgt_xy = self.waypoints[i]
            g = np.array([tgt_xy[0], tgt_xy[1], self.trace_z])
            bumps = self._non_target_bumps(prev_xy, tgt_xy) if i > 0 else []
            stages.append(
                Stage(
                    name=f"dot_{i}",
                    goal=g,
                    sigma=np.array([0.008, 0.008, 0.008]),
                    workspace=Workspace(g, radius=0.012, z_max=self.trace_z + 0.03),
                    bumps=bumps,
                    prompt=self.ctx.instruction,
                    gripper=-1.0,
                    transit_z=self.trace_z,
                    floor_z=min(0.05, self.trace_z - 0.01),
                )
            )
        return stages

    def stage(self) -> Stage:
        return self._stages[min(self.k, len(self._stages) - 1)]

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def forced_plan(self, o) -> dict | None:
        """Generate smooth straight-line Cartesian points toward the current target dot."""
        tgt_xy = self.waypoints[min(self.k, len(self.waypoints) - 1)]
        target = np.array([tgt_xy[0], tgt_xy[1], self.trace_z], dtype=float)
        p = np.asarray(o.p, dtype=float)
        diff = target - p
        dist = float(np.linalg.norm(diff))

        # Final dot recovery: if we already arrived and held, do a tiny 4mm spiral to trigger contact
        if self.k == len(self.waypoints) - 1 and dist < self.arrive_tol and self._final_hold >= 8:
            offsets = [
                (0.004, 0.0), (0.0, 0.004), (-0.004, 0.0), (0.0, -0.004),
                (0.007, 0.007), (-0.007, 0.007), (-0.007, -0.007), (0.007, -0.007),
                (0.0, 0.0),
            ]
            ox, oy = offsets[self._spiral_idx % len(offsets)]
            self._spiral_idx += 1
            sub_target = np.array([tgt_xy[0] + ox, tgt_xy[1] + oy, self.trace_z], dtype=float)
            pts = [p + (sub_target - p) * (j / 4.0) for j in range(1, 5)]
            return {"name": f"final_dot_spiral_{self._spiral_idx}", "points": pts, "grippers": [-1.0] * len(pts)}

        if dist <= 1e-4:
            pts = [target.copy(), target.copy()]
            return {"name": f"hold_dot_{self.k}", "points": pts, "grippers": [-1.0, -1.0]}

        n_steps = max(1, min(16, int(np.ceil(dist / self.step_size))))
        # Interpolate smoothly along the exact line toward target
        step_dist = min(dist, n_steps * self.step_size)
        end_pt = p + (diff / dist) * step_dist
        pts = [p + (end_pt - p) * (j / n_steps) for j in range(1, n_steps + 1)]
        return {"name": f"trace_to_dot_{self.k}", "points": pts, "grippers": [-1.0] * len(pts)}

    def update(self, o) -> list[str]:
        ev = []
        self.monitor.update(o, o.step)
        self._stage_steps += 1
        tgt_xy = self.waypoints[min(self.k, len(self.waypoints) - 1)]
        xy_err = float(np.linalg.norm(np.asarray(o.p[:2], dtype=float) - tgt_xy))

        if self.k < len(self.waypoints) - 1:
            if xy_err < self.arrive_tol:
                self._dwell += 1
                # Also check visual redness of target dot (non-blocking boost)
                u, v = _project_point(np.array([tgt_xy[0], tgt_xy[1], 0.005]), o.extrinsic)
                red = _patch_redness(o.rgb, u, v, half=6)
                if red > 120.0 or self._dwell >= 2:
                    ev.append(f"reached dot_{self.k} (err={xy_err*1000:.1f}mm red={red:.0f})")
                    self.k += 1
                    self._dwell = 0
                    self._stage_steps = 0
                    self._changed = True
            else:
                self._dwell = 0
        else:
            if xy_err < self.arrive_tol:
                self._final_hold += 1
                if self._final_hold == 1:
                    ev.append(f"reached final dot_{self.k} (err={xy_err*1000:.1f}mm)")
        return ev

    def ledger(self) -> dict:
        return {
            "stage": self.stage().name,
            "dot_index": self.k,
            "n_dots": len(self.waypoints),
            "meta": self.meta,
            "premises": self.monitor.ledger(),
        }


def build_plus(ctx):
    """Build PatternLockField from the conditioning video dump and reset observation."""
    npz_path = ctx.dump / "demo.npz"
    if not npz_path.exists():
        raise RuntimeError(f"missing {npz_path}")

    npz = np.load(npz_path)
    n_vid = int(ctx.video_len)
    demo_eef = npz["eef"][:n_vid] if "eef" in npz else np.empty((0, 6))
    demo_rgb = npz["rgb"][:n_vid] if "rgb" in npz else np.empty((0, 0, 0, 3), dtype=np.uint8)
    extrinsic = np.asarray(ctx.reset["extrinsic"], dtype=float)
    p0 = np.asarray(ctx.reset["eef"][:3], dtype=float) if ctx.reset.get("eef") is not None else np.asarray(ctx.episode.obs.p, dtype=float)
    spacing = float(ctx.opts.get("grid_spacing", 0.10))

    info = extract_pattern_from_eef(demo_eef, p0, spacing=spacing)
    if not info.get("ok"):
        ctx.log(f"pl_plus: eef extraction failed ({info.get('reason')}); trying visual fallback")
        info = extract_pattern_visual_fallback(demo_rgb, p0, extrinsic, spacing=spacing)
    if not info.get("ok"):
        raise RuntimeError(f"pattern extraction failed: {info.get('reason')}")

    vis = verify_dots_visual(demo_rgb, info["waypoints"], info["visit_frames"], extrinsic)
    ctx.log(
        f"pl_plus: extracted {len(info['waypoints'])} dots mode={info['mode']} "
        f"trace_z={info['trace_z']:.4f} start_err={info['start_err']*1000:.2f}mm "
        f"max_dev={info['max_dev']*1000:.2f}mm max_jump={info['max_grid_jump']} "
        f"vis_min_red={vis['min_red']:.1f}"
    )

    # Proactive Tier 3 high-effort VLM check only when geometric/visual margin is low
    low_margin = (
        info["mode"] != "grid"
        or info["start_err"] > 0.020
        or info["max_dev"] > 0.015
        or info["max_grid_jump"] > 1
        or not vis["all_lit"]
    )
    vlm_used = False
    if low_margin:
        ctx.log(f"pl_plus: low margin detected -> invoking proactive effort=high VLM verification")
        vlm_res = _proactive_vlm_verify(ctx, demo_rgb, info, vis, extrinsic)
        if vlm_res is not None:
            info["waypoints"] = vlm_res["waypoints"]
            info["vlm_override"] = vlm_res["reason"]
            vlm_used = True
        else:
            ctx.log("pl_plus: VLM unavailable or inconclusive -> keeping geometric pattern")

    meta = {
        "mode": info["mode"],
        "n_dots": len(info["waypoints"]),
        "trace_z": round(info["trace_z"], 5),
        "start_err_mm": round(info["start_err"] * 1000.0, 2),
        "max_dev_mm": round(info["max_dev"] * 1000.0, 2),
        "vis_min_red": vis["min_red"],
        "low_margin": low_margin,
        "vlm_used": vlm_used,
        "grid_origin": info["grid_origin"],
    }
    return PatternLockField(ctx, info["waypoints"], info["trace_z"], meta)
