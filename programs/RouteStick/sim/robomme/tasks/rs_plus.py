"""RouteStick (rs) COMPASS2 task field (Tier 3 v4-high).

Watches the conditioning video to extract the stick-tip navigation route around the vertical sticks
on the table, detects table obstacles geometry-first with `plus_geo`, verifies low-margin or
ambiguous scenes proactively via `AnswerSheet` (effort="high", with fast safe fallback when the
LLM broker is unreachable), and executes the route closed-loop with obstacle bumps and
`PremiseMonitor` + `FailureCounter` recovery.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from field import Bump, Stage, Workspace
from tasks import answer_sheet as asr
from tasks import evidence_check as ec
from tasks import plus_geo as pg
from tasks import plus_retry as pr
from tasks.premises import BROKEN, OK, UNKNOWN, Check, Premise, PremiseMonitor, Resolution
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="RouteStick",
    build_plus="tasks.rs_plus:build_plus",
    robot="tool",
    skill="rs",
    opts={"max_model_calls": 4, "reserve_steps": 80},
)

DEFAULT_Z = 0.070
CHUNK_LEN = 20
MAX_STEP_M = 0.008
BRIDGE_STEP_M = 0.005
STICK_MIN_TOP = 0.040
STICK_MIN_AREA = 0.0002
SELF_MASK_RADIUS = 0.028


def _resample_segment(p0: np.ndarray, p1: np.ndarray, max_step: float) -> list[np.ndarray]:
    """Linearly interpolate from p0 (exclusive) to p1 (inclusive) with spacing <= max_step."""
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    dist = float(np.linalg.norm(p1 - p0))
    if dist < 1e-6:
        return [p1.copy()]
    n = max(int(np.ceil(dist / max(max_step, 1e-4))), 1)
    return [p0 + (p1 - p0) * (k / n) for k in range(1, n + 1)]


def _extract_route_from_demo(demo_path: Path, video_len: int, kin=None, reset_p=None) -> tuple[np.ndarray, dict]:
    """Extract the 3D stick-tip polyline from dump/ep0/demo.npz (public conditioning observations).

    Returns (route_pts [N, 3], info dict). Never raises.
    """
    info = {"source": "none", "raw_len": 0, "nan_repaired": 0, "dropped": 0}
    if not demo_path.exists():
        return np.zeros((0, 3), dtype=float), info
    try:
        data = np.load(demo_path)
    except Exception as exc:  # noqa: BLE001
        info["error"] = repr(exc)
        return np.zeros((0, 3), dtype=float), info

    eef = np.asarray(data["eef"], dtype=float) if "eef" in data else np.zeros((0, 6), dtype=float)
    joints = np.asarray(data["joints"], dtype=float) if "joints" in data else np.zeros((0, 7), dtype=float)
    n_total = len(eef)
    n_vid = int(video_len) if video_len and 0 < video_len <= n_total else max(0, n_total - 1)
    info["raw_len"] = n_vid
    if n_vid <= 0:
        return np.zeros((0, 3), dtype=float), info

    pts = eef[:n_vid, :3].copy()
    fk_used = 0
    for i in range(n_vid):
        if not np.all(np.isfinite(pts[i])):
            if kin is not None and i < len(joints) and np.all(np.isfinite(joints[i, :7])):
                try:
                    pts[i] = np.asarray(kin.fk(joints[i, :7]), dtype=float)[:3]
                    fk_used += 1
                except Exception:  # noqa: BLE001
                    pass
    info["nan_repaired"] = fk_used

    valid = np.all(np.isfinite(pts), axis=1)
    info["dropped"] = int((~valid).sum())
    pts = pts[valid]
    if len(pts) >= 2:
        info["source"] = "demo_eef" if fk_used == 0 else "demo_eef+fk"
        return pts, info

    # Fallback: all-FK from joints if eef was completely absent
    if kin is not None and len(joints) >= n_vid:
        fk_pts = []
        for i in range(n_vid):
            if np.all(np.isfinite(joints[i, :7])):
                try:
                    fk_pts.append(np.asarray(kin.fk(joints[i, :7]), dtype=float)[:3])
                except Exception:  # noqa: BLE001
                    pass
        if len(fk_pts) >= 2:
            info["source"] = "demo_joints_fk"
            return np.asarray(fk_pts, dtype=float), info

    if reset_p is not None and np.all(np.isfinite(reset_p)):
        info["source"] = "reset_only"
        return np.asarray(reset_p, dtype=float).reshape(1, 3), info
    return np.zeros((0, 3), dtype=float), info


def _segment_route(pts: np.ndarray, seg_size: int = 50) -> list[tuple[int, int]]:
    """Split route indices into arc segments (approx 50 frames each) for stage boundaries."""
    n = len(pts)
    if n <= 1:
        return [(0, max(0, n - 1))]
    segs = []
    i = 0
    while i < n - 1:
        j = min(n - 1, i + seg_size)
        if n - 1 - j < seg_size // 3:
            j = n - 1
        segs.append((i, j))
        i = j
    return segs


def _detect_tall_sticks(obs, exclude_xy: Optional[np.ndarray] = None) -> tuple[object, list]:
    """Detect tall table sticks from the front RGB-D observation using plus_geo."""
    fr = pg.frame_from_obs(obs, "front")
    scene = pg.detect(fr, drop=())
    sticks = []
    for ob in scene.objects:
        if ob.top < STICK_MIN_TOP or ob.area < STICK_MIN_AREA:
            continue
        xy = np.asarray(ob.xy, dtype=float)
        if exclude_xy is not None and float(np.linalg.norm(xy - exclude_xy[:2])) < SELF_MASK_RADIUS:
            continue
        sticks.append(ob)
    return scene, sticks


def _min_route_clearance(pts: np.ndarray, sticks: list) -> float:
    """Minimum horizontal clearance (m) from the route polyline to any detected tall stick."""
    if len(pts) == 0 or not sticks:
        return float("inf")
    mins = []
    for ob in sticks:
        xy = np.asarray(ob.xy, dtype=float)
        d = float(np.linalg.norm(pts[:, :2] - xy[None, :], axis=1).min())
        mins.append(d)
    return min(mins) if mins else float("inf")


class PathTrackingPremise(Premise):
    """Verify the tool tip stays close to the planned route polyline and operating height."""

    name = "path_tracking"
    cost = 0
    stale_after = 20

    def __init__(self, route_pts: np.ndarray, max_xy_err: float = 0.065, z_band: tuple[float, float] = (0.035, 0.135)):
        self.route_pts = np.asarray(route_pts, dtype=float)
        self.max_xy_err = float(max_xy_err)
        self.z_band = z_band
        self.target_idx = 0

    def check(self, o, step):
        if len(self.route_pts) == 0 or o.p is None or not np.all(np.isfinite(o.p)):
            return Check(UNKNOWN, "missing pose")
        lo = max(0, self.target_idx - 30)
        hi = min(len(self.route_pts), self.target_idx + 35)
        window = self.route_pts[lo:hi]
        if len(window) == 0:
            window = self.route_pts
        d_xy = float(np.linalg.norm(window[:, :2] - o.p[:2][None, :], axis=1).min())
        z = float(o.p[2])
        if d_xy > self.max_xy_err:
            return Check(BROKEN, f"off-route xy={d_xy:.3f}m > {self.max_xy_err:.3f}m")
        if z < self.z_band[0] or z > self.z_band[1]:
            return Check(BROKEN, f"off-height z={z:.3f}m outside {self.z_band}")
        return Check(OK)

    def resolve(self, window):
        if not window.frames:
            return None
        _, last_o = window.frames[-1]
        if last_o.p is None or not np.all(np.isfinite(last_o.p)):
            return None
        return Resolution(True, {"rebridge_from": last_o.p.tolist()}, "evidence:rebridge")

    def best_guess(self, window):
        return Resolution(True, {"rebridge_from": None}, "best_guess:rebridge")


class RouteStickField:
    """Closed-loop route-following potential field for RouteStick."""

    def __init__(
        self,
        ctx,
        route_pts: np.ndarray,
        sticks: list,
        sheet: asr.AnswerSheet,
        ladder: pr.FallbackLadder,
        meta: dict,
    ):
        self.ctx = ctx
        self.log = ctx.log
        self.route_pts = np.asarray(route_pts, dtype=float)
        self.sticks = list(sticks)
        self.sheet = sheet
        self.ladder = ladder
        self.meta = dict(meta)

        self.segs = _segment_route(self.route_pts, seg_size=50)
        self.k = 0
        self._changed = True
        self.wp_idx = 0
        self._pending_end: Optional[int] = None
        self._settle_done = False
        self._need_rebridge = False
        self._rebridge_lift = 0.0
        self.fc = pr.FailureCounter(reperceive_after=2, give_up_after=5, log=ctx.log)

        self.tracking_premise = PathTrackingPremise(self.route_pts)
        self.monitor = PremiseMonitor(
            [self.tracking_premise],
            step_limit=ctx.step_limit,
            reserve=int(ctx.opts.get("reserve_steps", 80)),
            rebuild=self._rebuild,
            on_resolved=self._resolved,
            log=ctx.log,
            trace=ctx.trace,
        )
        self._stages = self._make_stages()

    def _make_bumps(self) -> list[Bump]:
        bumps = []
        for idx, ob in enumerate(self.sticks):
            xy = np.asarray(ob.xy, dtype=float)
            c = np.array([xy[0], xy[1], 0.05], dtype=float)
            bumps.append(Bump(name=f"stick_{idx + 1}", centre=c, half=np.array([0.026, 0.026, 0.06]), weight=1.0))
        return bumps

    def _make_stages(self) -> list[Stage]:
        stages = []
        prompt = self.ctx.instruction or "Follow the same path around the sticks on the table."
        for idx, (_, end_i) in enumerate(self.segs, start=1):
            g = self.route_pts[end_i].copy()
            stages.append(
                Stage(
                    name=f"arc_{idx}",
                    goal=g,
                    sigma=np.array([0.02, 0.02, 0.02]),
                    workspace=Workspace(g, radius=0.04, z_max=0.14),
                    bumps=self._make_bumps(),
                    prompt=prompt,
                    gripper=-1.0,
                    transit_z=0.16,
                    floor_z=0.04,
                )
            )
        end_g = self.route_pts[-1].copy() if len(self.route_pts) else np.array([0.0, 0.0, DEFAULT_Z])
        stages.append(
            Stage(
                name="settle_end",
                goal=end_g,
                sigma=np.array([0.015, 0.015, 0.02]),
                workspace=Workspace(end_g, radius=0.05, z_max=0.14),
                bumps=self._make_bumps(),
                prompt=prompt,
                gripper=-1.0,
                transit_z=0.16,
                floor_z=0.04,
            )
        )
        return stages

    def _rebuild(self, window, info):
        """Proactive effort='high' VLM verification on unresolved tracking break; safe fallback if offline."""
        if not window.frames:
            return None
        _, last_o = window.frames[-1]
        scene, sticks = _detect_tall_sticks(last_o, exclude_xy=last_o.p)
        if sticks:
            self.sticks = sticks
            self._stages = self._make_stages()
        q = (
            "The robot stick drifted off its planned path around the table sticks. "
            "Which numbered tall sticks are currently obstacles on the table?"
        )
        ans = self.sheet.ask(
            q,
            candidates=scene.objects,
            current=last_o.rgb,
            keys=[],
            hint=f"{len(sticks)} tall sticks detected by depth",
            tag="rebuild_verify",
        )
        if ans.ok:
            return Resolution(True, {"vlm_ids": ans.ids, "rebridge_from": last_o.p.tolist()}, "model")
        return None

    def _resolved(self, name, r: Resolution):
        if name == "path_tracking":
            self._need_rebridge = True
            self._rebridge_lift = 0.010
            self._changed = True

    def _sync_stage(self):
        new_k = len(self._stages) - 1
        for idx, (_, end_i) in enumerate(self.segs):
            if self.wp_idx < end_i:
                new_k = idx
                break
        if new_k != self.k:
            self.k = new_k
            self._changed = True

    def _nudge_away_from_sticks(self, p: np.ndarray, min_clear: float = 0.042) -> np.ndarray:
        """If a recovery point is too close to a detected tall stick, nudge it radially outward."""
        out = p.copy()
        for ob in self.sticks:
            xy = np.asarray(ob.xy, dtype=float)
            dvec = out[:2] - xy
            d = float(np.linalg.norm(dvec))
            if 1e-5 < d < min_clear:
                out[:2] = xy + (dvec / d) * min_clear
        return out

    # ---- runtime interface
    def stage(self) -> Stage:
        return self._stages[min(self.k, len(self._stages) - 1)]

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def update(self, o) -> list[str]:
        ev = []
        self.tracking_premise.target_idx = self.wp_idx
        self.monitor.update(o, o.step)
        self._sync_stage()
        return ev

    def forced_plan(self, o) -> Optional[dict]:
        """Issue the next closed-loop chunk of route waypoints."""
        if len(self.route_pts) == 0:
            return None
        if self.monitor.hold:
            # Hold position cleanly while PremiseMonitor settles
            pts = [o.p.copy() for _ in range(4)]
            return {"name": "hold_premise", "points": pts, "grippers": [-1.0] * len(pts)}

        # Verify previous chunk completion before advancing wp_idx
        if self._pending_end is not None:
            target_p = self.route_pts[self._pending_end - 1]
            err = float(np.linalg.norm(o.p - target_p))
            if err <= 0.025:
                self.wp_idx = self._pending_end
                self._pending_end = None
                self._need_rebridge = False
                self._rebridge_lift = 0.0
                self._sync_stage()
            else:
                act = self.fc.fail(f"wp_{self.wp_idx}", approach=f"chunk_{self._pending_end}", why=f"err={err:.3f}m")
                if act == "give_up":
                    # Advance anyway to avoid infinite loop
                    self.wp_idx = self._pending_end
                    self._pending_end = None
                    self._sync_stage()
                elif act == "reperceive":
                    scene, sticks = _detect_tall_sticks(o, exclude_xy=o.p)
                    if sticks:
                        self.sticks = sticks
                    self.sheet.ask(
                        "The robot stick stalled while following the route. Which numbered objects are the tall obstacle sticks?",
                        candidates=scene.objects,
                        current=o.rgb,
                        keys=[],
                        hint=f"wp_idx={self.wp_idx}, err={err:.3f}m",
                        tag="stall_reperceive",
                    )
                    self._need_rebridge = True
                    self._rebridge_lift = 0.015
                    self._pending_end = None
                else:
                    self._need_rebridge = True
                    self._pending_end = None

        n = len(self.route_pts)
        if self.wp_idx >= n:
            if not self._settle_done:
                self._settle_done = True
                end_p = self.route_pts[-1].copy()
                pts = _resample_segment(o.p, end_p, BRIDGE_STEP_M)
                pts.extend([end_p.copy() for _ in range(8)])
                return {"name": "settle_goal", "points": pts, "grippers": [-1.0] * len(pts)}
            # Already settled at end: hand over to Stage("settle_end") policy workspace if still running
            return None

        # Build next chunk
        seg_end = min(n, self.wp_idx + CHUNK_LEN)
        pts: list[np.ndarray] = []

        first_target = self.route_pts[self.wp_idx].copy()
        gap = float(np.linalg.norm(o.p - first_target))
        if self._need_rebridge or gap > 0.012:
            mid = first_target.copy()
            if self._rebridge_lift > 0:
                mid = self._nudge_away_from_sticks(mid)
                mid[2] = min(0.12, mid[2] + self._rebridge_lift)
                pts.extend(_resample_segment(o.p, mid, BRIDGE_STEP_M))
                pts.extend(_resample_segment(mid, first_target, BRIDGE_STEP_M))
            else:
                pts.extend(_resample_segment(o.p, first_target, BRIDGE_STEP_M))

        prev = pts[-1] if pts else o.p.copy()
        for idx in range(self.wp_idx, seg_end):
            nxt = self.route_pts[idx].copy()
            if float(np.linalg.norm(nxt - prev)) > MAX_STEP_M * 1.25:
                pts.extend(_resample_segment(prev, nxt, MAX_STEP_M))
            else:
                pts.append(nxt)
            prev = nxt

        self._pending_end = seg_end
        return {"name": f"follow_route_{self.wp_idx}_{seg_end}", "points": pts, "grippers": [-1.0] * len(pts)}

    def ledger(self) -> dict:
        return {
            "stage": self.stage().name,
            "wp_idx": int(self.wp_idx),
            "route_len": int(len(self.route_pts)),
            "n_sticks": int(len(self.sticks)),
            "meta": self.meta,
            "vlm": self.sheet.stats(),
            "ladder": self.ladder.counts(),
            "retries": self.fc.summary(),
            "premises": self.monitor.ledger(),
        }


def build_plus(ctx) -> RouteStickField:
    """Build the RouteStick field from conditioning video observations and reset RGB-D."""
    demo_path = Path(ctx.dump) / "demo.npz"
    kin = getattr(ctx.episode, "kin", None)
    obs0 = ctx.episode.obs

    route_pts, route_info = _extract_route_from_demo(demo_path, ctx.video_len, kin=kin, reset_p=obs0.p)
    front_scene, sticks = _detect_tall_sticks(obs0, exclude_xy=obs0.p)
    min_clear = _min_route_clearance(route_pts, sticks)
    start_gap = float(np.linalg.norm(route_pts[0] - obs0.p)) if len(route_pts) else float("inf")

    ev = ec.Evidence(
        route_pts,
        ec.count_plausible(len(route_pts), lo=20, hi=2000, what="route_points"),
        ec.count_plausible(len(sticks), lo=2, hi=6, expected=4, tol=1, what="tall_sticks"),
        (start_gap <= 0.035, [] if start_gap <= 0.035 else [f"start_gap={start_gap:.3f}m"]),
        (min_clear >= 0.035, [] if min_clear >= 0.035 else [f"min_stick_clearance={min_clear:.3f}m"]),
    )

    sheet = asr.AnswerSheet(
        effort="high",
        max_calls=int(ctx.opts.get("max_model_calls", 4)),
        max_seconds=180,
        timeout=60,
        retries=0,
        cache_dir=Path(ctx.out) / "looks",
        log=ctx.log,
    )
    ladder = pr.FallbackLadder(log=ctx.log)

    def _ask_verify():
        keys = []
        if demo_path.exists():
            try:
                rgb = np.load(demo_path)["rgb"]
                nv = min(int(ctx.video_len) or len(rgb), len(rgb))
                if nv >= 3:
                    keys = [
                        ("video start", rgb[0]),
                        ("video middle", rgb[nv // 2]),
                        ("video end", rgb[nv - 1]),
                    ]
            except Exception:  # noqa: BLE001
                pass
        q = (
            "Which numbered objects on the table are the tall vertical obstacle sticks that the robot "
            "must navigate around? Return their candidate numbers."
        )
        ans = sheet.ask(
            q,
            candidates=front_scene.objects,
            current=obs0.rgb,
            keys=keys,
            hint=f"depth found {len(sticks)} tall sticks: {[s.id for s in sticks]}",
            tag="build_verify",
        )
        if not ans.ok:
            return ans
        by_id = {ob.id: ob for ob in front_scene.objects}
        verified = [by_id[i] for i in ans.ids if i in by_id]
        if verified:
            sticks[:] = verified
        return ans

    decision = ladder.decide(
        "route_and_sticks",
        needs_memory=True,
        evidence=ev,
        ask=_ask_verify if ev.uncertain else None,
        memory_guess=route_pts,
    )

    meta = {
        "route_source": route_info.get("source"),
        "raw_len": route_info.get("raw_len"),
        "nan_repaired": route_info.get("nan_repaired"),
        "start_gap_m": round(start_gap, 4) if np.isfinite(start_gap) else None,
        "min_clear_m": round(min_clear, 4) if np.isfinite(min_clear) else None,
        "decision_route": decision.route,
        "ev_reasons": ev.reasons,
    }
    ctx.log(
        f"rs_plus: route={len(route_pts)} pts ({route_info.get('source')}), "
        f"sticks={len(sticks)}, min_clear={min_clear:.3f}m, start_gap={start_gap:.4f}m, "
        f"decision={decision.route}"
    )

    if len(route_pts) < 2:
        raise RuntimeError(f"RouteStick: could not extract valid route ({route_info})")

    return RouteStickField(ctx, route_pts, sticks, sheet, ladder, meta)
