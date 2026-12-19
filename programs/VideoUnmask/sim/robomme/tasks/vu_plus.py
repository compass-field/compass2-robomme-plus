"""VideoUnmask Tier 3 (v4-high) task field for Compass2.

Task summary:
- Conditioning video shows 3 colored cubes (red, green, blue) on the table, then white
  containers cover the cubes (plus 0-3 empty decoy containers).
- Execution instruction asks to pick up the container hiding <color1> cube, and in hard
  episodes, finally pick up another container hiding <color2> cube.
- Architecture:
  1. Geometry-first dual-view (front + wrist) perception via `plus_geo`.
  2. Evidence self-checks via `evidence_check`.
  3. Proactive high-effort VLM verification (`effort="high"`) via `AnswerSheet` whenever
     perception margin is low, evidence checks fail, or repeated grasp failures occur
     (with safe fallback if broker is unavailable).
  4. Tight `Workspace` W_k around each target container for frozen `pi0.5` contact
     grasping, fresh non-target `Bump`s, wrist XY refinement, closed-loop grasp/lift
     verification, structured `FailureCounter` retries, and `PremiseMonitor`.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from field import Bump, Stage, Workspace
from tasks import answer_sheet as asr
from tasks import evidence_check as ec
from tasks import plus_geo as pg
from tasks import plus_retry as pr
from tasks.premises import BROKEN, OK, UNKNOWN, Check, Premise, PremiseMonitor, Resolution
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="VideoUnmask",
    build_plus="tasks.vu_plus:build_plus",
    skill=None,
    opts={"max_model_calls": 5, "reserve_steps": 140},
)

COLOR_ALIASES = {
    "gray": "grey",
    "violet": "purple",
    "magenta": "purple",
}
VALID_COLORS = ("red", "green", "blue", "yellow", "orange", "purple", "cyan", "pink", "white", "black", "grey")

# Reference RGB centroids for fallback chromatic matching under lighting shifts
COLOR_RGB_REF = {
    "red": np.array([210.0, 35.0, 35.0]),
    "green": np.array([35.0, 195.0, 45.0]),
    "blue": np.array([35.0, 55.0, 215.0]),
    "yellow": np.array([220.0, 210.0, 35.0]),
    "orange": np.array([225.0, 125.0, 30.0]),
    "purple": np.array([150.0, 45.0, 185.0]),
    "cyan": np.array([35.0, 195.0, 210.0]),
    "pink": np.array([225.0, 120.0, 175.0]),
}

APPROACH_Z = 0.145
GRASP_Z = 0.063
LIFT_Z = 0.215
PUTDOWN_Z = 0.070
RETREAT_Z = 0.205
TRANSIT_Z = 0.215
# Front-camera oblique parallax shifts detected container footprint centroid +1.0 cm in +x vs top handle center
HANDLE_X_OFFSET = -0.010

# Verified grasp finger width bounds (knob median 18.3 mm, body grasp ~31.5 mm; empty=0 mm, open=40 mm)
FINGER_GRASP_LO = 0.008
FINGER_GRASP_HI = 0.034
FINGER_EMPTY_HI = 0.006
FINGER_OPEN_LO = 0.035

RETRY_OFFSETS = [
    ("center", (0.0, 0.0)),
    ("offset_px", (0.008, 0.0)),
    ("offset_mx", (-0.008, 0.0)),
    ("offset_py", (0.0, 0.008)),
    ("offset_my", (0.0, -0.008)),
]


def _canon_color(name: str) -> str:
    n = str(name or "").strip().lower()
    return COLOR_ALIASES.get(n, n)


def parse_target_colors(instruction: str) -> list[str]:
    """Extract ordered target cube colors from the VideoUnmask instruction."""
    text = (instruction or "").lower()
    # Prefer explicit "<color> cube" mentions in order
    pat = r"\b(" + "|".join(list(VALID_COLORS) + list(COLOR_ALIASES.keys())) + r")\s+cube\b"
    cols = [_canon_color(m.group(1)) for m in re.finditer(pat, text)]
    if cols:
        return cols
    # Fallback: any valid color word in order after "pick"
    tail = text.split("pick", 1)[-1]
    pat_any = r"\b(" + "|".join(list(VALID_COLORS) + list(COLOR_ALIASES.keys())) + r")\b"
    return [_canon_color(m.group(1)) for m in re.finditer(pat_any, tail)]


def _frame_from_npz(demo: dict, idx: int, extrinsic: np.ndarray, K: np.ndarray | None) -> pg.Frame:
    q = demo["joints"][idx] if "joints" in demo else None
    eef = demo["eef"][idx, :3] if "eef" in demo else None
    grip = demo["gripper"][idx, 0] if "gripper" in demo else None
    if q is not None and not np.all(np.isfinite(q)):
        q = None
    if eef is not None and not np.all(np.isfinite(eef)):
        eef = None
    if grip is not None and not np.isfinite(grip):
        grip = None
    return pg.Frame(
        rgb=np.asarray(demo["rgb"][idx]),
        depth=np.asarray(demo["depth"][idx]),
        extrinsic=np.asarray(extrinsic, dtype=float),
        K=None if K is None else np.asarray(K, dtype=float),
        q=q,
        eef=eef,
        finger=None if grip is None else float(grip),
    )


def _frame_from_reset(reset: dict, view: str = "front") -> pg.Frame | None:
    if view == "front":
        if reset.get("rgb") is None or reset.get("depth") is None or reset.get("extrinsic") is None:
            return None
        return pg.Frame(
            rgb=np.asarray(reset["rgb"]),
            depth=np.asarray(reset["depth"]),
            extrinsic=np.asarray(reset["extrinsic"], dtype=float),
            K=None if reset.get("intrinsics") is None else np.asarray(reset["intrinsics"], dtype=float),
            q=reset.get("joints"),
            eef=None if reset.get("eef") is None else np.asarray(reset["eef"], dtype=float)[:3],
            finger=reset.get("finger"),
        )
    if reset.get("wrist") is None or reset.get("wrist_depth") is None or reset.get("wrist_extrinsic") is None:
        return None
    return pg.Frame(
        rgb=np.asarray(reset["wrist"]),
        depth=np.asarray(reset["wrist_depth"]),
        extrinsic=np.asarray(reset["wrist_extrinsic"], dtype=float),
        K=None if reset.get("wrist_intrinsics") is None else np.asarray(reset["wrist_intrinsics"], dtype=float),
        q=reset.get("joints"),
        eef=None if reset.get("eef") is None else np.asarray(reset["eef"], dtype=float)[:3],
        finger=reset.get("finger"),
    )


def _find_uncovered_frame(demo_rgb: np.ndarray, n_video: int) -> int:
    """Locate the last conditioning-video frame before containers cover the cubes."""
    n = min(int(n_video), len(demo_rgb))
    if n <= 1:
        return 0
    diffs = [
        float(np.abs(demo_rgb[t].astype(np.float32) - demo_rgb[t - 1].astype(np.float32)).mean())
        for t in range(1, n)
    ]
    t_change = int(np.argmax(diffs)) + 1
    if diffs[t_change - 1] < 0.4:
        return 0
    return max(0, t_change - 1)


def _cube_color_score(ob, target_color: str) -> tuple[bool, float]:
    """Return (exact_match, distance_score) between a detected cube and target_color."""
    cname = _canon_color(ob.colour.get("name", ""))
    if cname == target_color:
        return True, 0.0
    rgb = np.asarray(ob.colour.get("rgb", [128, 128, 128]), dtype=float)
    ref = COLOR_RGB_REF.get(target_color)
    if ref is None:
        return False, 999.0
    return False, float(np.linalg.norm(rgb - ref))


def _record_sheet_call(ctx, ans: asr.Answer, kind: str = "answer_sheet"):
    if ctx is None or ans is None or ans.cached:
        return
    if not ans.usage and ans.latency == 0.0 and ans.reason in ("no broker", "call budget used", "time budget used"):
        return
    ctx.calls.append({
        "kind": kind,
        "wall_s": round(float(ans.latency), 1),
        "answer": {
            "ok": bool(ans.ok),
            "ids": list(ans.ids),
            "confidence": ans.confidence,
            "reason": ans.reason,
        },
        "usage": dict(ans.usage or {}),
    })


def analyze_video_and_reset(demo: dict, reset: dict, n_video: int, target_colors: list[str]):
    """Run geometry-first analysis on conditioning video + reset frame.

    Returns a dict with:
      t_hide, cubes, scene_front, containers, assignments, evidence, needs_vlm, reasons
    """
    extrinsic = np.asarray(reset["extrinsic"], dtype=float)
    K = reset.get("intrinsics")
    demo_rgb = np.asarray(demo["rgb"])
    t_hide = _find_uncovered_frame(demo_rgb, n_video)

    # Detect cubes at t_hide (with fallback to earlier frame if t_hide has fewer chromatic cubes)
    cand_ts = [t_hide]
    if t_hide > 2:
        cand_ts.append(t_hide - 2)
    if 0 not in cand_ts:
        cand_ts.append(0)

    best_pre = None
    best_t = t_hide
    best_cubes = []
    for t in cand_ts:
        s = pg.detect(_frame_from_npz(demo, t, extrinsic, K))
        cubes = [o for o in s.objects if not o.colour.get("achromatic", False) and 0.015 <= o.top <= 0.062]
        if len(cubes) > len(best_cubes):
            best_pre, best_t, best_cubes = s, t, cubes
        if len(cubes) >= max(3, len(target_colors)):
            break
    if best_pre is None:
        best_pre = pg.detect(_frame_from_npz(demo, t_hide, extrinsic, K))
        best_cubes = [o for o in best_pre.objects if not o.colour.get("achromatic", False)]

    # Retry with white balance if any target color is missing
    found_names = {_canon_color(c.colour.get("name", "")) for c in best_cubes}
    if any(tc not in found_names for tc in target_colors):
        s_wb = pg.detect(_frame_from_npz(demo, best_t, extrinsic, K), white_balance=True)
        wb_cubes = [o for o in s_wb.objects if not o.colour.get("achromatic", False) and 0.015 <= o.top <= 0.062]
        wb_names = {_canon_color(c.colour.get("name", "")) for c in wb_cubes}
        if sum(tc in wb_names for tc in target_colors) > sum(tc in found_names for tc in target_colors):
            best_pre, best_cubes = s_wb, wb_cubes

    # Detect containers at reset (front + optional wrist dual-view refinement)
    fr_front = _frame_from_reset(reset, "front")
    scene_front = pg.detect(fr_front) if fr_front is not None else pg.detect(_frame_from_npz(demo, -1, extrinsic, K))
    containers = list(scene_front.objects)

    fr_wrist = _frame_from_reset(reset, "wrist")
    if fr_front is not None and fr_wrist is not None:
        scene_both = pg.detect_views([fr_front, fr_wrist])
        # Refine container XY from dual-view if matched closely (<= 3 cm)
        for c in containers:
            if scene_both.objects:
                near = min(scene_both.objects, key=lambda b: float(np.linalg.norm(np.asarray(b.xy) - np.asarray(c.xy))))
                if float(np.linalg.norm(np.asarray(near.xy) - np.asarray(c.xy))) <= 0.03:
                    c.xy = (float(near.xy[0]), float(near.xy[1]))

    # Match each target color -> cube -> nearest container
    assignments = []
    reasons = []
    needs_vlm = False
    used_cont_ids = set()

    for col in target_colors:
        # Rank cubes for this color
        scored_cubes = []
        for cb in best_cubes:
            exact, dist_rgb = _cube_color_score(cb, col)
            scored_cubes.append((0 if exact else 1, dist_rgb, cb))
        scored_cubes.sort(key=lambda x: (x[0], x[1]))

        if not scored_cubes or not containers:
            needs_vlm = True
            reasons.append(f"missing cube or container for {col}")
            fallback_c = next((c for c in containers if c.id not in used_cont_ids), containers[0] if containers else None)
            if fallback_c is not None:
                used_cont_ids.add(fallback_c.id)
                assignments.append({
                    "color": col,
                    "container_id": fallback_c.id,
                    "xy": np.asarray(fallback_c.xy, dtype=float),
                    "d1": 999.0,
                    "margin": 0.0,
                    "exact_color": False,
                })
            continue

        exact_flag = scored_cubes[0][0] == 0
        cube = scored_cubes[0][2]
        if not exact_flag:
            needs_vlm = True
            reasons.append(f"non-exact color match for {col} (got {cube.colour.get('name')})")

        # Rank containers by XY distance to cube
        c_dists = sorted(
            [(float(np.linalg.norm(np.asarray(ct.xy) - np.asarray(cube.xy))), ct) for ct in containers],
            key=lambda x: x[0],
        )
        d1, best_ct = c_dists[0]
        d2 = c_dists[1][0] if len(c_dists) > 1 else 999.0
        margin = d2 - d1

        if d1 > 0.015:
            needs_vlm = True
            reasons.append(f"{col} cube->container dist {d1*100:.2f}cm > 1.5cm")
        if margin < 0.06:
            needs_vlm = True
            reasons.append(f"{col} container margin {margin*100:.2f}cm < 6cm")
        if best_ct.id in used_cont_ids:
            needs_vlm = True
            reasons.append(f"{col} collided with already-assigned container {best_ct.id}")

        used_cont_ids.add(best_ct.id)
        assignments.append({
            "color": col,
            "container_id": best_ct.id,
            "xy": np.asarray(best_ct.xy, dtype=float),
            "cube_xy": np.asarray(cube.xy, dtype=float),
            "d1": d1,
            "margin": margin,
            "exact_color": exact_flag,
        })

    # Evidence self-checks
    checks = [
        ec.count_plausible(len(best_cubes), lo=max(1, len(target_colors)), hi=max(len(containers), 6), what="cubes"),
        ec.count_plausible(len(containers), lo=max(1, len(target_colors)), hi=8, what="containers"),
        ec.colours_found(best_cubes, target_colors),
    ]
    ev = ec.Evidence(assignments, *checks)
    if ev.uncertain:
        needs_vlm = True
        reasons.extend(ev.reasons)

    return {
        "t_hide": best_t,
        "cubes": best_cubes,
        "scene_front": scene_front,
        "containers": containers,
        "assignments": assignments,
        "evidence": ev,
        "needs_vlm": needs_vlm,
        "reasons": reasons,
    }


def _linear_points(start: np.ndarray, end: np.ndarray, step_m: float = 0.010, min_steps: int = 1) -> list[np.ndarray]:
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    dist = float(np.linalg.norm(end - start))
    n = max(min_steps, int(np.ceil(dist / max(step_m, 1e-4))))
    return [start + (end - start) * (k / n) for k in range(1, n + 1)]


class ContainerStillThere(Premise):
    """Checks that the current target container is still visible near its expected XY before grasp."""

    name = "container_still_there"
    cost = 0
    stale_after = None

    def __init__(self, get_target_xy, is_approach_phase, radius: float = 0.045):
        self._get_xy = get_target_xy
        self._is_approach = is_approach_phase
        self.radius = radius
        self._last_check_step = -999

    def check(self, o, step):
        # Only check while approaching at high Z so the arm does not occlude the container
        if not self._is_approach() or o.p[2] < 0.17:
            return Check(UNKNOWN, "arm low or non-approach phase")
        # Throttle geometric detection to every 12 steps to keep CPU overhead low
        if step - self._last_check_step < 12:
            return Check(OK, "throttled")
        self._last_check_step = step
        xy = self._get_xy()
        if xy is None:
            return Check(UNKNOWN, "no target")
        scene = pg.detect(pg.frame_from_obs(o, "front"))
        if not scene.objects:
            return Check(UNKNOWN, "no objects detected")
        dists = [float(np.linalg.norm(np.asarray(ob.xy) - xy)) for ob in scene.objects]
        if min(dists) <= self.radius:
            return Check(OK)
        return Check(BROKEN, f"no container within {self.radius*100:.1f}cm of target (min={min(dists)*100:.1f}cm)")

    def resolve(self, window):
        xy = self._get_xy()
        if xy is None or not window.frames:
            return None
        _, o = window.frames[-1]
        scene = pg.detect(pg.frame_from_obs(o, "front"))
        if not scene.objects:
            return None
        near = min(scene.objects, key=lambda ob: float(np.linalg.norm(np.asarray(ob.xy) - xy)))
        d = float(np.linalg.norm(np.asarray(near.xy) - xy))
        if d <= 0.07:
            return Resolution(True, np.asarray(near.xy, dtype=float).tolist(), f"evidence:re-centered({d*100:.1f}cm)")
        return None

    def best_guess(self, window):
        xy = self._get_xy()
        return Resolution(True, None if xy is None else xy.tolist(), "best_guess:keep")


class VideoUnmaskField:
    """Multi-target potential field for VideoUnmask (1 target in easy/medium, 2 in hard)."""

    def __init__(self, ctx, targets: list[dict], all_containers: list[np.ndarray],
                 hide_rgb: np.ndarray, sheet: asr.AnswerSheet, vlm_info: dict):
        self.ctx = ctx
        self.log = ctx.log
        self.targets = targets                      # list of {"color", "xy", "container_id"}
        self.all_containers = [np.asarray(xy, dtype=float) for xy in all_containers]
        self.hide_rgb = hide_rgb
        self.sheet = sheet
        self.vlm_info = vlm_info

        self.t_idx = 0
        self.phase = "approach"                     # approach | grasp | lift | putdown | hold_final
        self._changed = True
        self._stage_steps = 0
        self._grasp_ok_steps = 0
        self._empty_steps = 0
        self._lift_hold_steps = 0
        self._wrist_refined = False
        self._pending_forced = None
        self._retry_offset = np.zeros(2)
        self._retry_approach = RETRY_OFFSETS[0][0]
        self._target_fails = 0

        self.fc = pr.FailureCounter(reperceive_after=2, give_up_after=6, log=ctx.log)
        self.monitor = PremiseMonitor(
            [ContainerStillThere(self._cur_target_xy, lambda: self.phase == "approach")],
            step_limit=ctx.step_limit or 1300,
            reserve=int(ctx.opts.get("reserve_steps", 140)),
            rebuild=self._rebuild,
            on_resolved=self._resolved,
            log=ctx.log,
            trace=ctx.trace,
        )
        self._cur_stage = self._build_stage()

    def _cur_target(self) -> dict:
        return self.targets[min(self.t_idx, len(self.targets) - 1)]

    def _cur_target_xy(self) -> np.ndarray:
        return np.asarray(self._cur_target()["xy"], dtype=float) + self._retry_offset

    def _stage_prompt(self) -> str:
        col = self._cur_target()["color"]
        if len(self.targets) == 1:
            return self.ctx.instruction
        return f"watch the video carefully, then pick up the container hiding the {col} cube"

    def _non_target_bumps(self, tx: np.ndarray) -> list[Bump]:
        bumps = []
        for idx, oxy in enumerate(self.all_containers):
            if float(np.linalg.norm(oxy - tx)) < 0.06:
                continue
            bumps.append(Bump(
                name=f"other_container_{idx}",
                centre=np.array([oxy[0], oxy[1], 0.045]),
                half=np.array([0.046, 0.046, 0.055]),
                weight=1.0,
            ))
        return bumps

    def _build_stage(self) -> Stage:
        tx = self._cur_target_xy()
        bumps = self._non_target_bumps(tx)
        prompt = self._stage_prompt()
        tag = f"{self.phase}_{self.t_idx}"

        if self.phase == "approach":
            g = np.array([tx[0], tx[1], APPROACH_Z])
            return Stage(
                name=tag,
                goal=g,
                sigma=[0.018, 0.018, 0.020],
                workspace=Workspace(g, radius=0.032, z_max=APPROACH_Z + 0.030),
                bumps=bumps,
                prompt=prompt,
                gripper=1.0,
                transit_z=TRANSIT_Z,
            )
        if self.phase == "grasp":
            g = np.array([tx[0], tx[1], GRASP_Z])
            return Stage(
                name=tag,
                goal=g,
                sigma=[0.014, 0.014, 0.018],
                workspace=Workspace(g, radius=0.045, z_max=APPROACH_Z + 0.035, guard=0.15),
                bumps=bumps,
                prompt=prompt,
                gripper=1.0,
                transit_z=TRANSIT_Z,
            )
        if self.phase in ("lift", "hold_final"):
            g = np.array([tx[0], tx[1], LIFT_Z])
            return Stage(
                name=tag,
                goal=g,
                sigma=[0.018, 0.018, 0.018],
                workspace=Workspace(g, radius=0.025, z_max=LIFT_Z + 0.04),
                bumps=bumps,
                prompt=prompt,
                gripper=-1.0,
                transit_z=TRANSIT_Z,
            )
        # putdown
        g = np.array([tx[0], tx[1], PUTDOWN_Z])
        return Stage(
            name=tag,
            goal=g,
            sigma=[0.018, 0.018, 0.018],
            workspace=Workspace(g, radius=0.025, z_max=PUTDOWN_Z + 0.04),
            bumps=bumps,
            prompt=prompt,
            gripper=-1.0,
            transit_z=TRANSIT_Z,
        )

    def _set_phase(self, phase: str):
        self.phase = phase
        self._stage_steps = 0
        self._grasp_ok_steps = 0
        self._empty_steps = 0
        self._lift_hold_steps = 0
        self._cur_stage = self._build_stage()
        self._changed = True

    def _is_other_container(self, xy: np.ndarray, cur_tx: np.ndarray) -> bool:
        for oxy in self.all_containers:
            if float(np.linalg.norm(oxy - cur_tx)) < 0.06:
                continue
            if float(np.linalg.norm(oxy - xy)) < 0.055:
                return True
        return False

    def _is_container_like(self, ob) -> bool:
        return float(getattr(ob, "top", 0.0)) >= 0.048

    def _refine_xy_from_wrist(self, o, max_dist: float = 0.045) -> str | None:
        cur_tx = np.asarray(self._cur_target()["xy"], dtype=float)
        # Prefer wrist view overhead; fall back to front view if wrist finds nothing.
        # Filter to container-height objects (top >= 4.8 cm) so an exposed 3.3 cm cube is never selected.
        cands = []
        if o.wrist_depth is not None and o.wrist_extrinsic is not None:
            try:
                sw = pg.detect(pg.frame_from_obs(o, "wrist"))
                cands = [
                    ob for ob in sw.objects
                    if self._is_container_like(ob) and not self._is_other_container(np.asarray(ob.xy, dtype=float), cur_tx)
                ]
            except Exception:
                cands = []
        used_view = "wrist"
        if not cands:
            try:
                sf = pg.detect(pg.frame_from_obs(o, "front"))
                cands = [
                    ob for ob in sf.objects
                    if self._is_container_like(ob) and not self._is_other_container(np.asarray(ob.xy, dtype=float), cur_tx)
                ]
                used_view = "front"
            except Exception:
                cands = []
        if not cands:
            return None
        near = min(cands, key=lambda ob: float(np.linalg.norm(np.asarray(ob.xy) - cur_tx)))
        d = float(np.linalg.norm(np.asarray(near.xy) - cur_tx))
        if d <= max_dist:
            det_xy = np.asarray(near.xy, dtype=float)
            if used_view == "front":
                det_xy = det_xy + np.array([HANDLE_X_OFFSET, 0.0])
            new_xy = det_xy if d > 0.025 else (0.25 * cur_tx + 0.75 * det_xy)
            self._cur_target()["xy"] = new_xy
            return f"{used_view} refined target {self.t_idx} by {d*100:.1f}cm -> ({new_xy[0]:+.3f},{new_xy[1]:+.3f})"
        return None

    def _reperceive_and_verify(self, o) -> str | None:
        """Re-detect front scene and proactively ask high-effort VLM to verify target container."""
        try:
            scene = pg.detect(pg.frame_from_obs(o, "front"))
            if not scene.objects:
                return None
            tx = np.asarray(self._cur_target()["xy"], dtype=float)
            near = min(scene.objects, key=lambda ob: float(np.linalg.norm(np.asarray(ob.xy) - tx)))
            col = self._cur_target()["color"]
            q = f"Which numbered white container is hiding the {col} cube shown in the video key frame?"
            ans = self.sheet.ask(
                q,
                candidates=scene.objects,
                current=o.rgb,
                keys=[("before containers covered the cubes", self.hide_rgb)],
                hint=f"geometry-tracker says {near.id}",
                n_answers=1,
                blends=1,
                crops=1,
            )
            _record_sheet_call(self.ctx, ans, kind=f"verify_retry_{self.t_idx}")
            if ans.ok and ans.ids:
                by_id = {ob.id: ob for ob in scene.objects}
                chosen = by_id.get(ans.ids[0])
                if chosen is not None:
                    self._cur_target()["xy"] = np.asarray(chosen.xy, dtype=float)
                    self._cur_target()["container_id"] = chosen.id
                    self._retry_offset = np.zeros(2)
                    return f"vlm reperceive target {self.t_idx} -> id={chosen.id} ({chosen.xy[0]:+.3f},{chosen.xy[1]:+.3f})"
            # Fallback: snap to nearest non-other container-height object within 10 cm
            valid = [
                ob for ob in scene.objects
                if self._is_container_like(ob) and not self._is_other_container(np.asarray(ob.xy, dtype=float), tx)
            ]
            if valid:
                vnear = min(valid, key=lambda ob: float(np.linalg.norm(np.asarray(ob.xy) - tx)))
                if float(np.linalg.norm(np.asarray(vnear.xy) - tx)) <= 0.10:
                    self._cur_target()["xy"] = np.asarray(vnear.xy, dtype=float) + np.array([HANDLE_X_OFFSET, 0.0])
                    return f"geo reperceive target {self.t_idx} -> ({self._cur_target()['xy'][0]:+.3f},{self._cur_target()['xy'][1]:+.3f})"
        except Exception:
            return None
        return None

    # ---- PremiseMonitor hooks
    def _rebuild(self, window, info):
        if not window.frames:
            return None
        _, o = window.frames[-1]
        msg = self._reperceive_and_verify(o)
        if msg:
            return Resolution(True, self._cur_target()["xy"].tolist(), f"model:{msg}")
        return None

    def _resolved(self, name, r: Resolution):
        if name == "container_still_there" and r.value is not None:
            self._cur_target()["xy"] = np.asarray(r.value[:2], dtype=float)
            self._cur_stage = self._build_stage()
            self._changed = True

    # ---- Runtime interface
    def stage(self) -> Stage:
        return self._cur_stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def gripper(self, o, cmd: float) -> float:
        if self.phase in ("lift", "hold_final"):
            return -1.0
        if self.phase == "approach":
            return 1.0
        if self.phase == "grasp" and o.p[2] > 0.095 and self._pending_forced is None:
            # Prevent premature mid-air gripper closes well above the container handle
            return 1.0
        return cmd

    def forced_plan(self, o):
        if self._pending_forced is not None:
            fp, self._pending_forced = self._pending_forced, None
            return fp

        tx = self._cur_target_xy()

        # Smooth vertical lift once container is grasped
        if self.phase == "lift" and o.p[2] < LIFT_Z - 0.015:
            top = np.array([o.p[0], o.p[1], LIFT_Z])
            pts = _linear_points(o.p, top, step_m=0.010, min_steps=6)
            return {"name": "lift container", "points": pts, "grippers": [-1.0] * len(pts)}

        # Hold cleanly at LIFT_Z during lift hold or final hold
        if self.phase in ("lift", "hold_final") and o.p[2] >= LIFT_Z - 0.025:
            hold_pt = np.array([o.p[0], o.p[1], LIFT_Z])
            pts = [hold_pt] * 8
            return {"name": "hold container lifted", "points": pts, "grippers": [-1.0] * len(pts)}

        # Smooth vertical putdown, release, and retreat for non-final target
        if self.phase == "putdown":
            down_pt = np.array([tx[0], tx[1], PUTDOWN_Z])
            pts_down = _linear_points(o.p, down_pt, step_m=0.010, min_steps=6)
            pts_open = [np.array([tx[0], tx[1], PUTDOWN_Z + 0.002])] * 8
            up_pt = np.array([tx[0], tx[1], RETREAT_Z])
            pts_up = _linear_points(pts_open[-1], up_pt, step_m=0.012, min_steps=8)
            pts = pts_down + pts_open + pts_up
            grips = [-1.0] * len(pts_down) + [1.0] * len(pts_open) + [1.0] * len(pts_up)
            return {"name": "putdown and release container", "points": pts, "grippers": grips}

        return None

    def _trigger_grasp_retry(self, o, why: str) -> list[str]:
        ev = []
        self._target_fails += 1
        key = f"target_{self.t_idx}_{self._cur_target()['color']}"
        act = self.fc.fail(key, approach=self._retry_approach, why=why)
        ev.append(f"grasp fail ({why}) -> {act}")
        if act == "reperceive":
            msg = self._reperceive_and_verify(o)
            if msg:
                ev.append(msg)
        nxt = self.fc.next_approach(key, [name for name, _ in RETRY_OFFSETS])
        self._retry_approach = nxt
        off_map = dict(RETRY_OFFSETS)
        self._retry_offset = np.asarray(off_map.get(nxt, (0.0, 0.0)), dtype=float)
        self._wrist_refined = False
        # Queue open + lift back to approach height
        tx = self._cur_target_xy()
        up = np.array([tx[0], tx[1], APPROACH_Z + 0.015])
        pts_open = [np.array([o.p[0], o.p[1], o.p[2]])] * 4
        pts_up = _linear_points(o.p, up, step_m=0.012, min_steps=6)
        self._pending_forced = {
            "name": "retry open and lift",
            "points": pts_open + pts_up,
            "grippers": [1.0] * (len(pts_open) + len(pts_up)),
        }
        self._set_phase("approach")
        return ev

    def update(self, o) -> list[str]:
        ev = []
        self._stage_steps += 1
        self.monitor.update(o, o.step)

        tx = self._cur_target_xy()
        xy_err = float(np.linalg.norm(o.p[:2] - tx))
        z = float(o.p[2])
        f = float(o.finger)

        if self.phase == "approach":
            if xy_err < 0.025 and 0.130 <= z <= APPROACH_Z + 0.030 and f >= FINGER_OPEN_LO and not self.monitor.hold:
                if not self._wrist_refined:
                    max_d = 0.085 if self._target_fails >= 1 else 0.040
                    msg = self._refine_xy_from_wrist(o, max_dist=max_d)
                    self._wrist_refined = True
                    if msg:
                        ev.append(msg)
                self._set_phase("grasp")
                ev.append(f"approach_{self.t_idx} done -> grasp_{self.t_idx}")
                # Alternate field-assisted grasp on odd retries and policy grasp on even retries
                if self._target_fails >= 1 and (self._target_fails % 2 == 1):
                    tx2 = self._cur_target_xy()
                    down = np.array([tx2[0], tx2[1], GRASP_Z - 0.002])
                    pts_dn = _linear_points(o.p, down, step_m=0.008, min_steps=8)
                    pts_cl = [down] * 10
                    self._pending_forced = {
                        "name": "contact: field-assisted retry container grasp",
                        "points": pts_dn + pts_cl,
                        "grippers": [1.0] * len(pts_dn) + [-1.0] * len(pts_cl),
                    }
                    ev.append(f"grasp_{self.t_idx} retry #{self._target_fails} ({self._retry_approach}) -> field-assisted grasp")
            elif self._stage_steps > 110 and xy_err < 0.04 and z <= 0.19:
                self._set_phase("grasp")
                ev.append(f"approach_{self.t_idx} timeout -> grasp_{self.t_idx}")
            return ev

        if self.phase == "grasp":
            # Check for verified grasp on container handle (z >= 0.042 excludes 3.3cm cubes at z~0.013;
            # no upper z cap so fast policy lifts above 0.115m confirm cleanly)
            if o.cmd_gripper < 0 and FINGER_GRASP_LO <= f <= FINGER_GRASP_HI and z >= 0.042 and xy_err < 0.065:
                self._grasp_ok_steps += 1
            else:
                self._grasp_ok_steps = 0

            if self._grasp_ok_steps >= 4:
                self._set_phase("lift")
                ev.append(f"grasp_{self.t_idx} confirmed (f={f*1000:.1f}mm, z={z:.3f}) -> lift_{self.t_idx}")
                return ev

            # Check for empty close or accidental cube grasp (z < 0.040 while closed)
            if (f < FINGER_EMPTY_HI and o.cmd_gripper < 0) or (z < 0.040 and f < 0.028 and o.cmd_gripper < 0):
                self._empty_steps += 1
            else:
                self._empty_steps = 0

            if self._empty_steps >= 6:
                ev.extend(self._trigger_grasp_retry(o, f"empty close f={f*1000:.1f}mm"))
                return ev

            # If pi0.5 stalls inside workspace without grasping, use field-assisted contact grasp
            if self._stage_steps == 55 and self._pending_forced is None:
                down = np.array([tx[0], tx[1], GRASP_Z])
                pts_dn = _linear_points(o.p, down, step_m=0.008, min_steps=6)
                pts_cl = [down] * 10
                self._pending_forced = {
                    "name": "contact: field-assisted container grasp",
                    "points": pts_dn + pts_cl,
                    "grippers": [1.0] * len(pts_dn) + [-1.0] * len(pts_cl),
                }
                ev.append(f"grasp_{self.t_idx} stall -> field-assisted contact grasp")
                return ev

            if self._stage_steps >= 95:
                ev.extend(self._trigger_grasp_retry(o, "grasp stage timeout"))
                return ev
            return ev

        if self.phase == "lift":
            # Detect dropped container mid-lift
            if f < FINGER_EMPTY_HI and self._stage_steps >= 5:
                ev.extend(self._trigger_grasp_retry(o, f"dropped during lift f={f*1000:.1f}mm"))
                return ev

            if z >= 0.195 and FINGER_GRASP_LO <= f <= FINGER_GRASP_HI:
                self._lift_hold_steps += 1
            else:
                self._lift_hold_steps = 0

            if self._lift_hold_steps >= 18:
                if self.t_idx < len(self.targets) - 1:
                    self._set_phase("putdown")
                    ev.append(f"lift_{self.t_idx} held ({self._lift_hold_steps} steps) -> putdown_{self.t_idx}")
                else:
                    self._set_phase("hold_final")
                    ev.append(f"lift_{self.t_idx} held -> hold_final")
            return ev

        if self.phase == "putdown":
            if z >= 0.175 and f >= FINGER_OPEN_LO and self._stage_steps >= 20:
                self.t_idx += 1
                self._wrist_refined = False
                self._retry_offset = np.zeros(2)
                self._retry_approach = RETRY_OFFSETS[0][0]
                self._target_fails = 0
                self._set_phase("approach")
                ev.append(f"putdown done -> approach_{self.t_idx} ({self._cur_target()['color']})")
            return ev

        if self.phase == "hold_final":
            if f < FINGER_EMPTY_HI:
                ev.extend(self._trigger_grasp_retry(o, "dropped during hold_final"))
            elif self._stage_steps >= 50:
                ev.extend(self._trigger_grasp_retry(o, "hold_final not terminating (wrong object?)"))
            return ev

        return ev

    def ledger(self) -> dict:
        return {
            "stage": self.stage().name,
            "target_idx": self.t_idx,
            "n_targets": len(self.targets),
            "targets": [
                {"color": t["color"], "xy": np.round(t["xy"], 4).tolist(), "id": t.get("container_id")}
                for t in self.targets
            ],
            "vlm": self.vlm_info,
            "sheet_stats": self.sheet.stats(),
            "retries": self.fc.summary(),
            "premises": self.monitor.ledger(),
        }


def build_plus(ctx):
    """Build the VideoUnmask field from conditioning video + reset observation."""
    target_colors = parse_target_colors(ctx.instruction)
    if not target_colors:
        raise RuntimeError(f"VideoUnmask: could not parse target colors from {ctx.instruction!r}")

    demo = dict(np.load(ctx.dump / "demo.npz"))
    n_video = ctx.video_len if ctx.video_len else max(len(demo["rgb"]) - 1, 1)
    ana = analyze_video_and_reset(demo, ctx.reset, n_video, target_colors)

    sheet = asr.AnswerSheet(
        effort="high",
        max_calls=int(ctx.opts.get("max_model_calls", 5)),
        max_seconds=300,
        timeout=90,
        cache_dir=ctx.out / "looks",
        log=ctx.log,
    )

    hide_rgb = np.asarray(demo["rgb"][ana["t_hide"]])
    containers = ana["containers"]
    by_id = {c.id: c for c in containers}
    targets = []
    vlm_info = {"triggered": bool(ana["needs_vlm"]), "reasons": list(ana["reasons"]), "verified": []}

    ctx.log(
        f"vu_plus: colors={target_colors}, t_hide={ana['t_hide']}, "
        f"cubes={len(ana['cubes'])}, containers={len(containers)}, needs_vlm={ana['needs_vlm']}"
    )

    for asgn in ana["assignments"]:
        col = asgn["color"]
        chosen_id = asgn["container_id"]
        chosen_xy = np.asarray(asgn["xy"], dtype=float)

        # Proactive high-effort VLM disambiguation when perception margin is low or uncertain
        if ana["needs_vlm"] and containers:
            q = (
                f"In video key frame 1, colored cubes are visible on the table before white containers cover them. "
                f"Which numbered white container in current.png is hiding the {col} cube?"
            )
            ans = sheet.ask(
                q,
                candidates=containers,
                current=ctx.reset["rgb"],
                keys=[("before containers covered the cubes", hide_rgb)],
                hint=f"geometry matcher says {chosen_id}",
                n_answers=1,
                blends=1,
                crops=1,
            )
            _record_sheet_call(ctx, ans, kind=f"compile_vlm_{col}")
            if ans.ok and ans.ids and ans.ids[0] in by_id:
                chosen_id = ans.ids[0]
                chosen_xy = np.asarray(by_id[chosen_id].xy, dtype=float)
                vlm_info["verified"].append({"color": col, "id": chosen_id, "conf": ans.confidence})
            else:
                vlm_info["verified"].append({"color": col, "id": chosen_id, "fallback": ans.reason})

        targets.append({"color": col, "xy": chosen_xy + np.array([HANDLE_X_OFFSET, 0.0]), "container_id": chosen_id})

    if not targets:
        raise RuntimeError("VideoUnmask: no target containers resolved")

    all_cont_xy = [np.asarray(c.xy, dtype=float) for c in containers]
    return VideoUnmaskField(ctx, targets, all_cont_xy, hide_rgb, sheet, vlm_info)
