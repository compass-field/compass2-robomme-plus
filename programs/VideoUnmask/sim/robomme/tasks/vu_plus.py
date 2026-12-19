"""Compass2 Tier-1 (zero-VLM, demo-only) task field for RoboMME `VideoUnmask`.

Task summary (from the 25 official training demonstrations):
- Conditioning video: frames 0..~31 show 3 colored cubes (red, green, blue; top ~3.3 cm) on the wooden table.
  Around frame 32, 3 to 6 identical white lidded containers (top ~7.3 cm, with top handle) appear over the
  cubes (plus 0..3 empty distractor containers on medium/hard). Containers do not move during the video.
- Execution:
  - Easy / Medium: pick up the container hiding the <color> cube and lift it (z >= 0.20 m).
  - Hard: pick up the container hiding the <color1> cube, lift it (z >= 0.20 m, hold ~12 steps), put it back
    down (~0.070 m), release, then pick up the container hiding the <color2> cube and lift it (z >= 0.20 m).

Architecture (0 runtime VLM calls):
1. `compile_video_memory`: scans conditioning video frames with geometry-first `plus_geo.detect` to locate
   colored cubes (`red`, `green`, `blue`), matches each requested target cube to its covering white container
   in the reset frame, and records all non-target container coordinates for `Bump` obstacles.
2. `VideoUnmaskField`: per-target stage machine:
   - `approach`: channel-potential guidance (`Stage` + non-target `Bump`s) to `[tx, ty, 0.155]` with gripper open.
   - `grasp`: hands contact grasping (including wrist yaw alignment to the container handle) to frozen `pi0.5`
     inside a tight cylinder `Workspace` `W_k` (`radius=0.060 m`, `z_max=0.180 m`, `guard=0.15`) with the
     original RoboMME prompt phrasing.
   - `lift`: smooth closed-gripper (`-1.0`) lift to `z = 0.215 m` and hold; detects slips (`finger < 0.006 m`).
   - `putdown` (non-final target on hard episodes): descend to `z = 0.072 m`, open gripper, retreat to `0.210 m`.
   - `recover`: on empty close (`finger < 0.006 m`) or hover timeout, opens gripper, lifts clear, re-localizes
     the container (wrist RGB-D if available, else front RGB-D displacement), applies a fresh `FailureCounter`
     retry offset, and re-enters `approach`.
   - `done`: holds the final container lifted at `z = 0.220 m` with gripper closed until episode termination.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from field import Bump, Stage, Workspace
from tasks import plus_geo
from tasks.plus_retry import FailureCounter
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="VideoUnmask",
    build_plus="tasks.vu_plus:build_plus",
    robot="gripper",
    skill=None,
    opts={"max_model_calls": 0},
)

TARGET_COLORS = ("red", "green", "blue", "yellow", "orange", "purple", "cyan", "magenta")

# Kinematics / geometry constants measured from the 25 training demonstrations
APPROACH_Z = 0.155
GRASP_Z = 0.063
LIFT_Z = 0.215
DONE_Z = 0.220
PUTDOWN_Z = 0.072
RETREAT_Z = 0.210
TRANSIT_Z = 0.215

# Gripper finger thresholds (demo hold finger: 0.0182..0.0222 m; empty close: 0.0000 m; open: 0.0400 m)
HOLD_FINGER_MIN = 0.008
HOLD_FINGER_MAX = 0.032
EMPTY_FINGER_MAX = 0.006
OPEN_FINGER_MIN = 0.030

# Retry offsets in XY (metres) cycled via FailureCounter.next_approach
RETRY_OFFSETS = [
    (0.0, 0.0),
    (0.008, 0.0),
    (-0.008, 0.0),
    (0.0, 0.008),
    (0.0, -0.008),
]


def parse_instruction(instruction: str) -> list[str]:
    """Parse ordered target cube colors from a VideoUnmask task instruction."""
    text = (instruction or "").lower()
    cols = re.findall(r"\b(red|green|blue|yellow|orange|purple|cyan|magenta)\s+cube\b", text)
    if cols:
        return cols
    return re.findall(r"\b(red|green|blue|yellow|orange|purple)\b", text)


def _linear_points(p0: np.ndarray, p1: np.ndarray, step_m: float = 0.008) -> np.ndarray:
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    dist = float(np.linalg.norm(p1 - p0))
    n = max(int(np.ceil(dist / max(step_m, 1e-4))), 1)
    t = np.linspace(1.0 / n, 1.0, n)[:, None]
    return p0[None, :] + t * (p1 - p0)[None, :]


def _finite_or_none(arr, min_len: int):
    if arr is None:
        return None
    a = np.asarray(arr, dtype=float).ravel()
    if len(a) < min_len or not np.all(np.isfinite(a[:min_len])):
        return None
    return a[:min_len]


def _detect_cubes_in_frame(rgb, depth, extrinsic, K=None, q=None, eef=None, finger=0.04, step=0) -> dict[str, plus_geo.GeoObject]:
    """Detect colored cubes (top < 0.055 m, non-achromatic) in one RGB-D frame."""
    fr = plus_geo.Frame(
        rgb=np.asarray(rgb),
        depth=np.asarray(depth),
        extrinsic=np.asarray(extrinsic, dtype=float),
        K=None if K is None else np.asarray(K, dtype=float),
        q=_finite_or_none(q, 7),
        eef=_finite_or_none(eef, 6),
        finger=float(finger) if (finger is not None and np.isfinite(finger)) else 0.04,
        cam="front",
        step=int(step),
    )
    sc = plus_geo.detect(fr)
    cubes: dict[str, plus_geo.GeoObject] = {}
    for o in sc.objects:
        cname = o.colour.get("name", "")
        if cname in TARGET_COLORS and not o.colour.get("achromatic", True) and o.top < 0.058:
            # If duplicate color somehow appeared, keep the one with higher saturation / more cube-like height
            prev = cubes.get(cname)
            if prev is None or abs(o.top - 0.033) < abs(prev.top - 0.033):
                cubes[cname] = o
    return cubes


def _detect_containers_in_frame(rgb, depth, extrinsic, K=None, q=None, eef=None, finger=0.04, step=0) -> list[plus_geo.GeoObject]:
    """Detect white containers (top >= 0.045 m) in one RGB-D frame."""
    fr = plus_geo.Frame(
        rgb=np.asarray(rgb),
        depth=np.asarray(depth),
        extrinsic=np.asarray(extrinsic, dtype=float),
        K=None if K is None else np.asarray(K, dtype=float),
        q=_finite_or_none(q, 7),
        eef=_finite_or_none(eef, 6),
        finger=float(finger) if (finger is not None and np.isfinite(finger)) else 0.04,
        cam="front",
        step=int(step),
    )
    sc = plus_geo.detect(fr)
    conts = [o for o in sc.objects if o.top >= 0.045]
    return conts if conts else list(sc.objects)


def compile_video_memory(
    video_rgb: np.ndarray,
    video_depth: np.ndarray,
    reset_rgb: np.ndarray,
    reset_depth: np.ndarray,
    extrinsic: np.ndarray,
    instruction: str,
    K: np.ndarray | None = None,
    video_q: np.ndarray | None = None,
    video_eef: np.ndarray | None = None,
    video_finger: np.ndarray | None = None,
    reset_q: np.ndarray | None = None,
    reset_eef: np.ndarray | None = None,
    reset_finger: float = 0.04,
) -> dict:
    """Compile VideoUnmask conditioning video + reset frame into explicit episode memory.

    Returns a dict with:
        target_colors: list[str]
        targets: list[dict] with keys `color`, `xy` (initial grasp XY), `cube_xy`, `container_xy`, `match_dist`
        containers: list[list[float]] (all detected container XYs at reset)
        cubes: dict[str, list[float]] (all detected cube XYs in unmasked video frames)
        unmasked_frames: list[int]
    """
    target_colors = parse_instruction(instruction)
    if not target_colors:
        raise ValueError(f"VideoUnmask: could not parse target cube colors from {instruction!r}")

    n_vid = len(video_rgb) if video_rgb is not None else 0
    if n_vid == 0:
        raise RuntimeError("VideoUnmask: conditioning video is empty")

    # Sample candidate frames across the conditioning video (early frames first, then sparse sweep)
    cand_indices = []
    for idx in (0, 2, 5, 10, 15, 20, 25):
        if idx < n_vid and idx not in cand_indices:
            cand_indices.append(idx)
    if n_vid > 30:
        for idx in range(30, n_vid, max(1, n_vid // 12)):
            if idx not in cand_indices:
                cand_indices.append(idx)

    # Collect cube detections from the best unmasked frames (those containing all target colors, or max colors)
    best_frames: list[tuple[int, dict[str, plus_geo.GeoObject]]] = []
    for idx in cand_indices:
        q_i = None if video_q is None or idx >= len(video_q) else video_q[idx]
        e_i = None if video_eef is None or idx >= len(video_eef) else video_eef[idx]
        f_i = 0.04 if video_finger is None or idx >= len(video_finger) else float(np.asarray(video_finger[idx]).ravel()[0])
        cubes_i = _detect_cubes_in_frame(video_rgb[idx], video_depth[idx], extrinsic, K=K, q=q_i, eef=e_i, finger=f_i, step=idx)
        if cubes_i:
            best_frames.append((idx, cubes_i))
        # Early exit once we have 3 clean frames that all see every requested target color
        full_hits = [bf for bf in best_frames if all(c in bf[1] for c in target_colors)]
        if len(full_hits) >= 3:
            break

    # Aggregate median XY per color across frames that detected it
    color_samples: dict[str, list[np.ndarray]] = {}
    used_frames: list[int] = []
    full_hits = [bf for bf in best_frames if all(c in bf[1] for c in target_colors)]
    chosen = full_hits if full_hits else best_frames
    for idx, cubes_i in chosen:
        used_frames.append(idx)
        for cname, obj in cubes_i.items():
            color_samples.setdefault(cname, []).append(np.asarray(obj.xy, dtype=float))

    cubes_xy: dict[str, list[float]] = {
        cname: np.median(np.stack(pts, axis=0), axis=0).tolist()
        for cname, pts in color_samples.items()
    }

    # Detect containers in the reset frame
    containers = _detect_containers_in_frame(
        reset_rgb, reset_depth, extrinsic, K=K, q=reset_q, eef=reset_eef, finger=reset_finger, step=n_vid
    )
    if not containers:
        raise RuntimeError("VideoUnmask: no containers detected at reset")
    container_xys = [np.asarray(c.xy, dtype=float) for c in containers]

    # Match each target color's cube XY to the nearest container at reset
    targets = []
    for col in target_colors:
        if col not in cubes_xy:
            raise RuntimeError(f"VideoUnmask: target cube color {col!r} not detected in conditioning video (found {sorted(cubes_xy)})")
        cxy = np.asarray(cubes_xy[col], dtype=float)
        best_idx = int(np.argmin([float(np.linalg.norm(xy - cxy)) for xy in container_xys]))
        cont_xy = container_xys[best_idx]
        match_dist = float(np.linalg.norm(cont_xy - cxy))
        # Use cube XY as initial grasp XY (lower perspective bias than tall container footprint: ~0.56 cm vs ~1.0 cm)
        # while storing container_xy so runtime re-localization can track any container displacement.
        targets.append({
            "color": col,
            "xy": cxy.tolist(),
            "cube_xy": cxy.tolist(),
            "container_xy": cont_xy.tolist(),
            "container_idx": best_idx,
            "match_dist": round(match_dist, 4),
        })

    return {
        "target_colors": target_colors,
        "targets": targets,
        "containers": [xy.tolist() for xy in container_xys],
        "cubes": cubes_xy,
        "unmasked_frames": used_frames,
    }


class VideoUnmaskField:
    """Task field for VideoUnmask: channel-potential transit + pi0.5 contact grasping + deterministic lift/putdown."""

    def __init__(self, ctx, memory: dict):
        self.ctx = ctx
        self.log = getattr(ctx, "log", None)
        self.memory = memory
        self.targets: list[dict] = [
            {
                "color": t["color"],
                "xy": np.asarray(t["xy"], dtype=float).copy(),
                "container_xy": np.asarray(t["container_xy"], dtype=float).copy(),
                "container_idx": t.get("container_idx", -1),
            }
            for t in memory["targets"]
        ]
        self.all_containers: list[np.ndarray] = [np.asarray(xy, dtype=float).copy() for xy in memory["containers"]]

        self.target_idx = 0
        self.phase = "approach"     # approach | grasp | lift | putdown | recover | done
        self._changed = True
        self._stage_steps = 0
        self._hold_steps = 0
        self._empty_close_steps = 0
        self._slip_steps = 0
        self._lift_high_steps = 0
        self._putdown_opened = False
        self._recover_sent = False
        self._putdown_sent = False
        self._fallback_grasp_sent = False
        self._retry_offset = np.zeros(2, dtype=float)
        self._wrist_refined = False

        self.retry = FailureCounter(reperceive_after=1, give_up_after=6, log=self.log)
        self.events: list[str] = []
        self._stage = self._build_stage()

    def _cur(self) -> dict:
        return self.targets[min(self.target_idx, len(self.targets) - 1)]

    def _target_key(self) -> str:
        t = self._cur()
        return f"t{self.target_idx}_{t['color']}"

    def _stage_prompt(self) -> str:
        # Original RoboMME prompt phrasing for picking up the current target container
        col = self._cur()["color"]
        return f"watch the video carefully, then pick up the container hiding the {col} cube"

    def _non_target_bumps(self, tx_xy: np.ndarray) -> list[Bump]:
        bumps = []
        for i, cxy in enumerate(self.all_containers):
            if float(np.linalg.norm(cxy - tx_xy)) < 0.075:
                continue
            bumps.append(Bump(
                name=f"container_{i}",
                centre=np.array([cxy[0], cxy[1], 0.045]),
                half=np.array([0.055, 0.055, 0.068]),
                weight=1.0,
            ))
        return bumps

    def _build_stage(self) -> Stage:
        t = self._cur()
        xy = t["xy"] + self._retry_offset
        bumps = self._non_target_bumps(t["xy"])
        prompt = self._stage_prompt()
        idx = self.target_idx

        if self.phase == "approach":
            goal = np.array([xy[0], xy[1], APPROACH_Z])
            return Stage(
                name=f"approach_{idx}",
                goal=goal,
                sigma=np.array([0.015, 0.015, 0.020]),
                workspace=Workspace(goal, radius=0.018, z_max=APPROACH_Z + 0.025),
                bumps=bumps,
                prompt=prompt,
                gripper=1.0,
                transit_z=TRANSIT_Z,
                floor_z=0.040,
            )
        if self.phase == "grasp":
            goal = np.array([xy[0], xy[1], GRASP_Z])
            return Stage(
                name=f"grasp_{idx}",
                goal=goal,
                sigma=np.array([0.015, 0.015, 0.025]),
                workspace=Workspace(goal, radius=0.060, z_max=0.180, guard=0.15),
                bumps=bumps,
                prompt=prompt,
                gripper=1.0,
                transit_z=TRANSIT_Z,
                floor_z=0.035,
            )
        if self.phase == "lift":
            goal = np.array([xy[0], xy[1], LIFT_Z])
            return Stage(
                name=f"lift_{idx}",
                goal=goal,
                sigma=np.array([0.020, 0.020, 0.020]),
                workspace=Workspace(goal, radius=0.040, z_max=0.30),
                bumps=bumps,
                prompt=prompt,
                gripper=-1.0,
                transit_z=TRANSIT_Z,
                floor_z=0.040,
            )
        if self.phase == "putdown":
            goal = np.array([t["xy"][0], t["xy"][1], PUTDOWN_Z])
            return Stage(
                name=f"putdown_{idx}",
                goal=goal,
                sigma=np.array([0.020, 0.020, 0.020]),
                workspace=Workspace(goal, radius=0.040, z_max=0.30),
                bumps=bumps,
                prompt=prompt,
                gripper=1.0,
                transit_z=TRANSIT_Z,
                floor_z=0.040,
            )
        if self.phase == "recover":
            goal = np.array([xy[0], xy[1], 0.175])
            return Stage(
                name=f"recover_{idx}",
                goal=goal,
                sigma=np.array([0.020, 0.020, 0.020]),
                workspace=Workspace(goal, radius=0.040, z_max=0.25),
                bumps=bumps,
                prompt=prompt,
                gripper=1.0,
                transit_z=TRANSIT_Z,
                floor_z=0.040,
            )
        # done
        goal = np.array([xy[0], xy[1], DONE_Z])
        return Stage(
            name="done",
            goal=goal,
            sigma=np.array([0.025, 0.025, 0.025]),
            workspace=Workspace(goal, radius=0.050, z_max=0.30),
            bumps=[],
            prompt=prompt,
            gripper=-1.0,
            transit_z=TRANSIT_Z,
            floor_z=0.040,
        )

    def _enter(self, new_phase: str):
        self.phase = new_phase
        self._changed = True
        self._stage_steps = 0
        self._hold_steps = 0
        self._empty_close_steps = 0
        self._slip_steps = 0
        self._lift_high_steps = 0
        self._putdown_opened = False
        self._recover_sent = False
        self._putdown_sent = False
        self._fallback_grasp_sent = False
        self._stage = self._build_stage()

    def _relocalize_target(self, o, use_wrist: bool = True) -> str | None:
        """Re-localize the current target container from wrist RGB-D (if available) or front RGB-D."""
        t = self._cur()
        # 1) Try wrist RGB-D when hovering closely over the target
        if use_wrist and getattr(o, "wrist_depth", None) is not None and getattr(o, "wrist_extrinsic", None) is not None:
            sc_w = plus_geo.detect(plus_geo.frame_from_obs(o, "wrist"))
            cands = [obj for obj in sc_w.objects if obj.top >= 0.045]
            if cands:
                best = min(cands, key=lambda obj: float(np.linalg.norm(np.asarray(obj.xy) - t["xy"])))
                dist = float(np.linalg.norm(np.asarray(best.xy) - t["xy"]))
                if dist < 0.055:
                    t["xy"] = np.asarray(best.xy, dtype=float)
                    return f"wrist refined {t['color']} by {dist * 100:.1f}cm -> {np.round(t['xy'], 3).tolist()}"
        # 2) Front RGB-D displacement tracking (bias-cancelling delta relative to container_xy)
        if getattr(o, "depth", None) is not None and getattr(o, "extrinsic", None) is not None:
            sc_f = plus_geo.detect(plus_geo.frame_from_obs(o, "front"))
            cands = [obj for obj in sc_f.objects if obj.top >= 0.045]
            if cands:
                best = min(cands, key=lambda obj: float(np.linalg.norm(np.asarray(obj.xy) - t["container_xy"])))
                delta = np.asarray(best.xy, dtype=float) - t["container_xy"]
                dist = float(np.linalg.norm(delta))
                if 0.004 < dist < 0.075:
                    t["xy"] = t["xy"] + delta
                    t["container_xy"] = np.asarray(best.xy, dtype=float)
                    if 0 <= t["container_idx"] < len(self.all_containers):
                        self.all_containers[t["container_idx"]] = t["container_xy"].copy()
                    return f"front tracked {t['color']} shift {dist * 100:.1f}cm -> {np.round(t['xy'], 3).tolist()}"
        return None

    # ---- runtime interface
    def stage(self) -> Stage:
        return self._stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def gripper(self, o, cmd: float) -> float:
        if self.phase in ("lift", "done"):
            return -1.0
        if self.phase in ("approach", "recover"):
            return 1.0
        return cmd

    def forced_plan(self, o):
        p = np.asarray(o.p, dtype=float)
        t = self._cur()
        xy = t["xy"] + self._retry_offset

        if self.phase == "lift":
            goal = np.array([xy[0], xy[1], LIFT_Z])
            if p[2] < LIFT_Z - 0.015:
                pts = _linear_points(p, np.array([p[0], p[1], LIFT_Z]), step_m=0.008)
                hold = np.repeat(pts[-1:], 12, axis=0)
                all_pts = np.vstack([pts, hold])
                return {"name": f"lift container {self.target_idx}", "points": all_pts, "grippers": [-1.0] * len(all_pts)}
            hold = np.repeat(np.array([[p[0], p[1], max(p[2], LIFT_Z)]]), 8, axis=0)
            return {"name": f"hold lifted container {self.target_idx}", "points": hold, "grippers": [-1.0] * len(hold)}

        if self.phase == "done":
            target_z = max(p[2], DONE_Z)
            if p[2] < DONE_Z - 0.010:
                pts = _linear_points(p, np.array([p[0], p[1], DONE_Z]), step_m=0.008)
                hold = np.repeat(pts[-1:], 12, axis=0)
                all_pts = np.vstack([pts, hold])
            else:
                all_pts = np.repeat(np.array([[p[0], p[1], target_z]]), 16, axis=0)
            return {"name": "hold final container", "points": all_pts, "grippers": [-1.0] * len(all_pts)}

        if self.phase == "putdown" and not self._putdown_sent:
            self._putdown_sent = True
            px, py = float(t["xy"][0]), float(t["xy"][1])
            p_above = np.array([px, py, max(p[2], 0.190)])
            p_down = np.array([px, py, PUTDOWN_Z])
            p_up = np.array([px, py, RETREAT_Z])
            seg0 = _linear_points(p, p_above, step_m=0.010) if float(np.linalg.norm(p[:2] - p_above[:2])) > 0.015 else np.zeros((0, 3))
            seg1 = _linear_points(seg0[-1] if len(seg0) else p, p_down, step_m=0.008)
            seg2 = np.repeat(p_down[None, :], 10, axis=0)
            seg3 = _linear_points(p_down, p_up, step_m=0.010)
            pts = np.vstack([s for s in (seg0, seg1, seg2, seg3) if len(s)])
            grips = ([-1.0] * (len(seg0) + len(seg1))) + ([1.0] * (len(seg2) + len(seg3)))
            return {"name": f"putdown container {self.target_idx}", "points": pts, "grippers": grips}

        if self.phase == "recover" and not self._recover_sent:
            self._recover_sent = True
            p_up = np.array([p[0], p[1], max(p[2] + 0.04, 0.175)])
            seg0 = np.repeat(p[None, :], 4, axis=0)
            seg1 = _linear_points(p, p_up, step_m=0.010)
            pts = np.vstack([seg0, seg1])
            return {"name": f"recover lift {self.target_idx}", "points": pts, "grippers": [1.0] * len(pts)}

        # Last-resort deterministic contact grasp after >=3 pi0.5 failures on the same target
        if self.phase == "grasp" and self.retry.count(self._target_key()) >= 3 and not self._fallback_grasp_sent:
            self._fallback_grasp_sent = True
            p_over = np.array([xy[0], xy[1], max(p[2], 0.140)])
            p_grasp = np.array([xy[0], xy[1], GRASP_Z])
            seg0 = _linear_points(p, p_over, step_m=0.008)
            seg1 = _linear_points(p_over, p_grasp, step_m=0.006)
            seg2 = np.repeat(p_grasp[None, :], 14, axis=0)
            pts = np.vstack([seg0, seg1, seg2])
            grips = ([1.0] * (len(seg0) + len(seg1))) + ([-1.0] * len(seg2))
            return {"name": f"contact: fallback grasp {self.target_idx}", "points": pts, "grippers": grips}

        return None

    def before_query(self, o) -> list[str]:
        ev = []
        if self.phase == "grasp" and not self._wrist_refined and o.p[2] < 0.175:
            msg = self._relocalize_target(o, use_wrist=True)
            self._wrist_refined = True
            if msg:
                self._stage = self._build_stage()
                ev.append(msg)
        return ev

    def update(self, o) -> list[str]:
        ev: list[str] = []
        self._stage_steps += 1
        p = np.asarray(o.p, dtype=float)
        finger = float(o.finger)
        cmd = float(o.cmd_gripper)
        t = self._cur()
        xy = t["xy"] + self._retry_offset

        if self.phase == "approach":
            xy_err = float(np.linalg.norm(p[:2] - xy))
            if (xy_err < 0.022 and p[2] < APPROACH_Z + 0.025) or self._stage_steps >= 140:
                self._wrist_refined = False
                self._enter("grasp")
                ev.append(f"approach_{self.target_idx} done (xy_err={xy_err * 100:.1f}cm) -> grasp")
            return ev

        if self.phase == "grasp":
            holding = (cmd < 0) and (HOLD_FINGER_MIN <= finger <= HOLD_FINGER_MAX)
            empty_close = (cmd < 0) and (finger < EMPTY_FINGER_MAX)
            self._hold_steps = self._hold_steps + 1 if holding else 0
            self._empty_close_steps = self._empty_close_steps + 1 if empty_close else 0

            if self._hold_steps >= 4:
                self._enter("lift")
                ev.append(f"grasped {t['color']} container (finger={finger:.4f}, z={p[2]:.3f}) -> lift")
                return ev

            if self._empty_close_steps >= 8 or self._stage_steps >= 100:
                why = "empty_close" if self._empty_close_steps >= 8 else "grasp_timeout"
                cur_sig = tuple(round(float(x), 4) for x in self._retry_offset)
                self.retry.fail(self._target_key(), approach=cur_sig, why=why)
                nxt = self.retry.next_approach(self._target_key(), RETRY_OFFSETS)
                self._retry_offset = np.asarray(nxt if nxt is not None else (0.0, 0.0), dtype=float)
                self._enter("recover")
                ev.append(f"grasp_{self.target_idx} {why} -> recover (next_offset={self._retry_offset.tolist()})")
                return ev
            return ev

        if self.phase == "recover":
            if (p[2] >= 0.160 and finger >= OPEN_FINGER_MIN) or self._stage_steps >= 45:
                msg = self._relocalize_target(o, use_wrist=False)
                if msg:
                    ev.append(msg)
                self._enter("approach")
                ev.append(f"recover_{self.target_idx} done -> approach")
            return ev

        if self.phase == "lift":
            if finger < EMPTY_FINGER_MAX:
                self._slip_steps += 1
            else:
                self._slip_steps = 0
            if self._slip_steps >= 4:
                cur_sig = tuple(round(float(x), 4) for x in self._retry_offset)
                self.retry.fail(self._target_key(), approach=cur_sig, why="lift_slip")
                nxt = self.retry.next_approach(self._target_key(), RETRY_OFFSETS)
                self._retry_offset = np.asarray(nxt if nxt is not None else (0.0, 0.0), dtype=float)
                self._enter("recover")
                ev.append(f"lift_{self.target_idx} slipped (finger={finger:.4f}) -> recover")
                return ev

            if p[2] >= 0.195:
                self._lift_high_steps += 1
            if self._lift_high_steps >= 12 or (p[2] >= 0.195 and self._stage_steps >= 55):
                self.retry.success(self._target_key())
                self._retry_offset = np.zeros(2, dtype=float)
                if self.target_idx < len(self.targets) - 1:
                    self._enter("putdown")
                    ev.append(f"lift_{self.target_idx} held ({self._lift_high_steps} steps) -> putdown")
                else:
                    self._enter("done")
                    ev.append(f"lift_{self.target_idx} held ({self._lift_high_steps} steps) -> done")
            return ev

        if self.phase == "putdown":
            if p[2] <= PUTDOWN_Z + 0.025 and finger >= OPEN_FINGER_MIN:
                self._putdown_opened = True
            if (self._putdown_opened and p[2] >= 0.185 and finger >= OPEN_FINGER_MIN) or self._stage_steps >= 110:
                self.target_idx += 1
                self._retry_offset = np.zeros(2, dtype=float)
                self._enter("approach")
                ev.append(f"putdown done -> approach target {self.target_idx} ({self._cur()['color']})")
            return ev

        if self.phase == "done":
            if finger < EMPTY_FINGER_MAX:
                self._slip_steps += 1
                if self._slip_steps >= 5:
                    self.retry.fail(self._target_key(), why="done_slip")
                    self._enter("recover")
                    ev.append("final container slipped in done -> recover")
            else:
                self._slip_steps = 0
            return ev

        return ev

    def ledger(self) -> dict:
        return {
            "phase": self.phase,
            "stage": self._stage.name,
            "target_idx": self.target_idx,
            "n_targets": len(self.targets),
            "targets": [
                {"color": t["color"], "xy": np.round(t["xy"], 4).tolist()}
                for t in self.targets
            ],
            "unmasked_frames": self.memory.get("unmasked_frames", []),
            "retry": self.retry.summary(),
            "model_calls": 0,
        }


def build_plus(ctx) -> VideoUnmaskField:
    """Build VideoUnmaskField from ctx.dump/demo.npz and ctx.reset with zero VLM calls."""
    demo_path = Path(ctx.dump) / "demo.npz"
    if not demo_path.exists():
        raise FileNotFoundError(f"VideoUnmask: missing {demo_path}")
    demo = np.load(demo_path)
    n_vid = int(ctx.video_len) if getattr(ctx, "video_len", 0) else max(0, len(demo["rgb"]) - 1)
    if n_vid <= 0:
        raise RuntimeError("VideoUnmask: no conditioning video frames in demo.npz")

    video_rgb = demo["rgb"][:n_vid]
    video_depth = demo["depth"][:n_vid]
    video_q = demo["joints"][:n_vid] if "joints" in demo else None
    video_eef = demo["eef"][:n_vid] if "eef" in demo else None
    video_finger = demo["gripper"][:n_vid] if "gripper" in demo else None

    reset = ctx.reset
    extrinsic = np.asarray(reset["extrinsic"], dtype=float)
    K = reset.get("intrinsics")
    reset_rgb = reset["rgb"] if reset.get("rgb") is not None else demo["rgb"][-1]
    reset_depth = reset["depth"] if reset.get("depth") is not None else demo["depth"][-1]
    reset_q = reset.get("joints")
    reset_eef = reset.get("eef")
    reset_finger = reset.get("finger") if reset.get("finger") is not None else 0.04

    memory = compile_video_memory(
        video_rgb=video_rgb,
        video_depth=video_depth,
        reset_rgb=reset_rgb,
        reset_depth=reset_depth,
        extrinsic=extrinsic,
        instruction=ctx.instruction,
        K=K,
        video_q=video_q,
        video_eef=video_eef,
        video_finger=video_finger,
        reset_q=reset_q,
        reset_eef=reset_eef,
        reset_finger=reset_finger,
    )
    if getattr(ctx, "log", None):
        t_str = ", ".join(f"{t['color']}@{np.round(t['xy'], 3).tolist()} (d={t['match_dist']*100:.1f}cm)" for t in memory["targets"])
        ctx.log(f"VideoUnmask compiled (0 VLM calls): {t_str}; {len(memory['containers'])} containers; unmasked frames={memory['unmasked_frames']}")
    return VideoUnmaskField(ctx, memory)
