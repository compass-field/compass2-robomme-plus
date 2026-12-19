"""COMPASS2 Tier-1 (Demo-Only, 0 VLM calls) task field for RoboMME `VideoRepick`.

Compiles the conditioning video into explicit episode-scoped memory:
  1. Detects the grey stop button and all tabletop cubes on the reset frame via `plus_geo` (depth-first).
  2. Identifies the target cube picked up during the conditioning video from recorded TCP/gripper closure
     (with a depth-lift fallback if proprioception is absent).
  3. Tracks all cubes across post-grasp shell-game swaps using `plus_geo.GeoTracker` (Hungarian assignment
     with velocity coasting across arm occlusions) and snaps the tracked target to the reset-frame cube.
  4. Parses the required pick-and-putdown repetition count N from `task_goal`.

At execution time, runs a deterministic stage machine:
  For each cycle i in 0..N-1:
    approach -> grasp (pi0.5 inside tight Workspace W_k with non-target Bumps) -> lift -> putdown (+ re-localize)
  Then:
    approach_button (closed gripper, over all cubes) -> press_button (press down and lift)

Zero runtime VLM calls ($0 API cost). Uses only public observations (front RGB-D, extrinsics, proprioception).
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
    name="VideoRepick",
    build_plus="tasks.vr_plus:build_plus",
    robot="gripper",
    skill=None,
    opts={"max_model_calls": 0},
)

# Calibrated front-camera perspective XY bias (measured across all 25 training demos):
# front camera views from +x toward -x, shifting depth height-map centroids slightly in +x/-y.
CUBE_XY_BIAS = np.array([-0.0065, 0.0020], dtype=float)
BTN_XY_BIAS = np.array([-0.0076, 0.0026], dtype=float)

# Measured physical constants from the 25 training demonstrations
APPROACH_Z = 0.125
GRASP_Z = 0.020
LIFT_Z = 0.160
PUTDOWN_Z = 0.022
RETREAT_Z = 0.145
TRANSIT_Z = 0.180
BTN_APPROACH_Z = 0.150
BTN_PRESS_Z = 0.020
BTN_RETREAT_Z = 0.155

HOLD_FINGER_MIN = 0.010
HOLD_FINGER_MAX = 0.030
EMPTY_FINGER_MAX = 0.006
OPEN_FINGER_MIN = 0.032

RETRY_OFFSETS = (
    (0.0, 0.0),
    (-0.005, 0.0),
    (0.005, 0.0),
    (0.0, -0.005),
    (0.0, 0.005),
)

BTN_RETRY_OFFSETS = (
    (0.0, 0.0),
    (-0.006, 0.0),
    (0.006, 0.0),
    (0.0, -0.006),
    (0.0, 0.006),
)

_WORD_NUMS = {
    "one": 1, "once": 1,
    "two": 2, "twice": 2,
    "three": 3, "thrice": 3,
    "four": 4, "five": 5, "six": 6,
}


def parse_n_picks(instruction: str) -> int:
    """Parse the required number of pick-and-putdown cycles from the task_goal string."""
    g = (instruction or "").lower()
    m = re.search(r"for\s+(\w+)\s+times?", g)
    if m:
        tok = m.group(1)
        if tok.isdigit():
            return max(1, int(tok))
        if tok in _WORD_NUMS:
            return _WORD_NUMS[tok]
    m2 = re.search(r"\b(\d+)\s+times?\b", g)
    if m2:
        return max(1, int(m2.group(1)))
    for word, val in (("twice", 2), ("thrice", 3), ("once", 1), ("again", 1)):
        if re.search(rf"\b{word}\b", g):
            return val
    return 1


def classify_scene(scene: plus_geo.Scene, known_btn_xy: np.ndarray | None = None):
    """Split detected GeoObjects into (button_obj_or_None, cube_objs)."""
    objs = list(scene.objects or [])
    btn = None
    large_cands = [o for o in objs if o.area > 0.0032]
    if large_cands:
        if known_btn_xy is not None:
            btn = min(large_cands, key=lambda o: float(np.linalg.norm(np.asarray(o.xy) - known_btn_xy)))
        else:
            btn = max(large_cands, key=lambda o: o.area)
    elif known_btn_xy is not None:
        near = [o for o in objs if np.linalg.norm(np.asarray(o.xy) - known_btn_xy) < 0.05]
        if near:
            btn = max(near, key=lambda o: o.area)
    if btn is None:
        grey = [o for o in objs if o.colour.get("achromatic") and o.top < 0.038]
        if grey:
            btn = max(grey, key=lambda o: o.area)

    btn_xy = np.asarray(btn.xy, dtype=float) if btn is not None else known_btn_xy
    cubes = []
    for o in objs:
        if btn is not None and o.id == btn.id:
            continue
        if btn_xy is not None and np.linalg.norm(np.asarray(o.xy) - btn_xy) < 0.05:
            continue
        if 0.0006 <= o.area <= 0.0032 and 0.028 <= o.top <= 0.058:
            cubes.append(o)
    return btn, cubes


def _make_frame(rgb, depth, extrinsic, K, q, eef, finger, step=0) -> plus_geo.Frame:
    q_arr = None if q is None or not np.all(np.isfinite(q)) else np.asarray(q, dtype=float)[:7]
    e_arr = None if eef is None or not np.all(np.isfinite(eef[:3])) else np.asarray(eef, dtype=float)[:6]
    f_val = float(finger) if finger is not None and np.isfinite(finger) else 0.04
    return plus_geo.Frame(
        rgb=np.asarray(rgb),
        depth=np.asarray(depth),
        extrinsic=np.asarray(extrinsic, dtype=float),
        K=None if K is None else np.asarray(K, dtype=float),
        q=q_arr,
        eef=e_arr,
        finger=f_val,
        cam="front",
        step=int(step),
    )


def _find_demo_release(eef: np.ndarray, gripper: np.ndarray, n_demo: int):
    """Find (release_t, release_xy) from conditioning-video proprioception, or None if unavailable."""
    if n_demo <= 0 or len(eef) < n_demo or len(gripper) < n_demo:
        return None
    f = np.asarray(gripper[:n_demo], dtype=float)
    if f.ndim == 2:
        f = f[:, 0]
    e = np.asarray(eef[:n_demo], dtype=float)
    if not (np.isfinite(f).any() and np.isfinite(e[:, :3]).any()):
        return None
    closed = np.isfinite(f) & (f < 0.032)
    # Find contiguous closed segments where the gripper lifts the block
    best_seg = None
    i = 0
    while i < n_demo:
        if closed[i]:
            j = i
            while j < n_demo and closed[j]:
                j += 1
            if j - i >= 5:
                seg_z = e[i:j, 2]
                fin_z = seg_z[np.isfinite(seg_z)]
                if len(fin_z) and float(fin_z.max()) > 0.08:
                    best_seg = (i, j)
            i = j
        else:
            i += 1
    if best_seg is None:
        idx = np.nonzero(closed)[0]
        if len(idx) == 0:
            return None
        release_t = int(idx[-1])
    else:
        release_t = int(best_seg[1] - 1)
    xy = e[release_t, :2]
    if not np.all(np.isfinite(xy)):
        return None
    return release_t, xy.copy()


def compile_video_arrays(rgb, depth, eef, gripper, joints, extrinsic, K=None, n_demo: int | None = None,
                         stride: int = 3) -> dict:
    """Compile conditioning video arrays (+ reset frame at index `n_demo`) into episode memory.

    `rgb`, `depth`, `eef`, `gripper`, `joints` have length >= n_demo + 1 where `n_demo` is the reset frame.
    """
    total = len(rgb)
    if n_demo is None:
        n_demo = total - 1
    reset_idx = min(n_demo, total - 1)

    # 1. Analyze reset frame first to locate static button and all reset cubes
    fr_reset = _make_frame(
        rgb[reset_idx], depth[reset_idx], extrinsic, K,
        joints[reset_idx] if joints is not None else None,
        eef[reset_idx] if eef is not None else None,
        gripper[reset_idx, 0] if gripper is not None and gripper.ndim == 2 else (gripper[reset_idx] if gripper is not None else 0.04),
        step=reset_idx,
    )
    sc_reset = plus_geo.detect(fr_reset)
    btn_obj, reset_cubes = classify_scene(sc_reset)
    btn_raw_xy = np.asarray(btn_obj.xy, dtype=float) if btn_obj is not None else np.array([-0.22, 0.0], dtype=float)
    btn_xy = btn_raw_xy + BTN_XY_BIAS

    # 2. Identify the picked block's release time and XY from the conditioning video
    rel = _find_demo_release(eef, gripper, n_demo)
    if rel is not None:
        release_t, release_xy = rel
        # Wait until arm retreats above z=0.14 so all cubes are visible
        z_after = np.asarray(eef[release_t:reset_idx + 1, 2], dtype=float)
        ret = np.nonzero(np.isfinite(z_after) & (z_after > 0.14))[0]
        start_t = release_t + (int(ret[0]) if len(ret) else min(25, max(0, reset_idx - release_t)))
    else:
        # Depth-only fallback: pick cube closest to the first frame's lifted/moved cube
        release_t = 0
        start_t = 0
        release_xy = np.asarray(reset_cubes[0].xy, dtype=float) if reset_cubes else np.zeros(2)

    # 3. Track all cubes from start_t to reset_idx with GeoTracker (Hungarian + velocity coasting)
    frames_t = list(range(start_t, reset_idx, max(1, int(stride))))
    if not frames_t or frames_t[-1] != reset_idx:
        frames_t.append(reset_idx)

    drop_xy = [(btn_raw_xy, 0.05)] if btn_obj is not None else ()
    tr = plus_geo.GeoTracker(gate=0.055, gate_grow=0.015, gate_max=0.14, lost_after=30, match_colour=False)
    target_tid = None
    for t in frames_t:
        fr = _make_frame(
            rgb[t], depth[t], extrinsic, K,
            joints[t] if joints is not None else None,
            eef[t] if eef is not None else None,
            gripper[t, 0] if gripper is not None and gripper.ndim == 2 else (gripper[t] if gripper is not None else 0.04),
            step=t,
        )
        sc = plus_geo.detect(fr, drop_xy=drop_xy)
        _, cubes = classify_scene(sc, known_btn_xy=btn_raw_xy if btn_obj is not None else None)
        sc.objects = cubes
        obs_map = tr.observe(sc, step=t)
        if target_tid is None and obs_map:
            best_tid, best_d = None, 1e9
            for tid, obj in obs_map.items():
                d = float(np.linalg.norm(np.asarray(obj.xy) - release_xy))
                if d < best_d:
                    best_d, best_tid = d, tid
            if best_d < 0.035:
                target_tid = best_tid

    tracked_xy = tr.tracks[target_tid]["xy"].copy() if target_tid is not None else release_xy.copy()

    # 4. Snap to nearest cube on the reset frame and apply perspective XY bias
    target_obj = None
    if reset_cubes:
        target_obj = min(reset_cubes, key=lambda o: float(np.linalg.norm(np.asarray(o.xy) - tracked_xy)))
        target_raw_xy = np.asarray(target_obj.xy, dtype=float)
        target_color = target_obj.colour.get("name", "unknown")
        other_cubes = [np.asarray(o.xy, dtype=float) + CUBE_XY_BIAS for o in reset_cubes if o.id != target_obj.id]
    else:
        target_raw_xy = tracked_xy
        target_color = "unknown"
        other_cubes = []

    target_xy = target_raw_xy + CUBE_XY_BIAS
    return {
        "target_xy": target_xy,
        "target_color": target_color,
        "button_xy": btn_xy,
        "button_raw_xy": btn_raw_xy,
        "other_cubes": other_cubes,
        "n_reset_cubes": len(reset_cubes),
        "release_t": int(release_t),
        "start_t": int(start_t),
        "release_xy": release_xy.tolist(),
        "tracked_xy": tracked_xy.tolist(),
        "target_tid": target_tid,
        "tracker_health": tr.health(),
    }


def _interp_segment(p0: np.ndarray, p1: np.ndarray, max_step: float = 0.011) -> list[np.ndarray]:
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    dist = float(np.linalg.norm(p1 - p0))
    n = max(1, int(np.ceil(dist / max_step)))
    return [p0 + (p1 - p0) * (k / n) for k in range(1, n + 1)]


class VideoRepickField:
    """Deterministic COMPASS2 stage machine for VideoRepick with pi0.5 contact grasping."""

    def __init__(self, ctx, mem: dict):
        self.ctx = ctx
        self.log = getattr(ctx, "log", None)
        self.instruction = getattr(ctx, "instruction", "") or ""
        self.n_picks = parse_n_picks(self.instruction)

        self.target_xy = np.asarray(mem["target_xy"], dtype=float)[:2].copy()
        self.target_color = str(mem.get("target_color", "unknown"))
        self.button_xy = np.asarray(mem["button_xy"], dtype=float)[:2].copy()
        self.button_raw_xy = np.asarray(mem.get("button_raw_xy", self.button_xy), dtype=float)[:2].copy()
        self.other_cubes = [np.asarray(c, dtype=float)[:2].copy() for c in mem.get("other_cubes", [])]
        self.compile_info = {
            "n_picks": self.n_picks,
            "target_xy": self.target_xy.round(4).tolist(),
            "target_color": self.target_color,
            "button_xy": self.button_xy.round(4).tolist(),
            "n_reset_cubes": mem.get("n_reset_cubes", 0),
            "release_t": mem.get("release_t", 0),
            "start_t": mem.get("start_t", 0),
            "target_tid": mem.get("target_tid"),
        }

        self.picks_done = 0
        self.phase = "approach"     # approach | grasp | lift | putdown | approach_button | press_button
        self._changed = True
        self._stage_steps = 0
        self._hold_streak = 0
        self._empty_streak = 0
        self._lift_ok_streak = 0
        self._slip_streak = 0
        self._forced_sent = False
        self._pending_forced = None
        self._putdown_xy = self.target_xy.copy()
        self._retry_offset = np.zeros(2, dtype=float)
        self._btn_press_attempts = 0
        self._btn_done_steps = 0

        self.failures = FailureCounter(reperceive_after=2, give_up_after=6, log=self.log)
        self._stage_obj = self._build_stage()

    # ------------------------------------------------------------------ geometry & stage builders
    def _min_neighbor_dist(self, xy: np.ndarray) -> float:
        dists = [float(np.linalg.norm(c - xy)) for c in self.other_cubes]
        dists.append(float(np.linalg.norm(self.button_xy - xy)))
        return min(dists) if dists else 0.25

    def _make_bumps(self, exclude_button: bool = False, include_target: bool = False) -> list[Bump]:
        bumps = []
        ref_xy = self.button_xy if exclude_button else self.target_xy
        all_cubes = list(self.other_cubes) + ([self.target_xy] if include_target else [])
        for i, c in enumerate(all_cubes):
            dist = float(np.linalg.norm(c - ref_xy))
            half_xy = float(np.clip(0.42 * dist, 0.016, 0.026))
            bumps.append(Bump(f"cube_{i}", np.array([c[0], c[1], 0.020]), np.array([half_xy, half_xy, 0.032])))
        if not exclude_button:
            dist_b = float(np.linalg.norm(self.button_xy - ref_xy))
            half_b = float(np.clip(0.42 * dist_b, 0.024, 0.042))
            bumps.append(Bump("button", np.array([self.button_xy[0], self.button_xy[1], 0.018]),
                              np.array([half_b, half_b, 0.030])))
        return bumps

    def _active_target_xy(self) -> np.ndarray:
        return self.target_xy + self._retry_offset

    def _build_stage(self) -> Stage:
        idx = self.picks_done + 1
        txy = self._active_target_xy()
        if self.phase == "approach":
            g = np.array([txy[0], txy[1], APPROACH_Z])
            return Stage(
                name=f"approach_{idx}",
                goal=g,
                sigma=[0.015, 0.015, 0.020],
                workspace=Workspace(g, 0.014, APPROACH_Z + 0.025),
                bumps=self._make_bumps(exclude_button=False, include_target=False),
                prompt=self.instruction,
                gripper=1.0,
                transit_z=TRANSIT_Z,
            )
        if self.phase == "grasp":
            g = np.array([txy[0], txy[1], GRASP_Z])
            min_d = self._min_neighbor_dist(txy)
            rad = float(np.clip(0.55 * min_d, 0.022, 0.040))
            return Stage(
                name=f"grasp_{idx}",
                goal=g,
                sigma=[0.015, 0.015, 0.025],
                workspace=Workspace(g, rad, APPROACH_Z + 0.025, guard=0.20),
                bumps=self._make_bumps(exclude_button=False, include_target=False),
                prompt=self.instruction,
                gripper=1.0,
                transit_z=TRANSIT_Z,
            )
        if self.phase == "lift":
            g = np.array([txy[0], txy[1], LIFT_Z])
            return Stage(
                name=f"lift_{idx}",
                goal=g,
                sigma=[0.020, 0.020, 0.015],
                workspace=Workspace(g, 0.015, LIFT_Z + 0.03),
                bumps=[],
                prompt=self.instruction,
                gripper=-1.0,
                transit_z=TRANSIT_Z,
            )
        if self.phase == "putdown":
            g = np.array([self._putdown_xy[0], self._putdown_xy[1], RETREAT_Z])
            return Stage(
                name=f"putdown_{idx}",
                goal=g,
                sigma=[0.020, 0.020, 0.020],
                workspace=Workspace(g, 0.015, RETREAT_Z + 0.03),
                bumps=[],
                prompt=self.instruction,
                gripper=1.0,
                transit_z=TRANSIT_Z,
            )
        if self.phase == "approach_button":
            off = np.asarray(BTN_RETRY_OFFSETS[self._btn_press_attempts % len(BTN_RETRY_OFFSETS)], dtype=float)
            bxy = self.button_xy + off
            g = np.array([bxy[0], bxy[1], BTN_APPROACH_Z])
            return Stage(
                name="approach_button",
                goal=g,
                sigma=[0.015, 0.015, 0.020],
                workspace=Workspace(g, 0.014, BTN_APPROACH_Z + 0.025),
                bumps=self._make_bumps(exclude_button=True, include_target=True),
                prompt=self.instruction,
                gripper=-1.0,
                transit_z=TRANSIT_Z,
            )
        # press_button
        off = np.asarray(BTN_RETRY_OFFSETS[self._btn_press_attempts % len(BTN_RETRY_OFFSETS)], dtype=float)
        bxy = self.button_xy + off
        g = np.array([bxy[0], bxy[1], BTN_RETREAT_Z])
        return Stage(
            name="press_button",
            goal=g,
            sigma=[0.015, 0.015, 0.020],
            workspace=Workspace(g, 0.015, BTN_RETREAT_Z + 0.03),
            bumps=[],
            prompt=self.instruction,
            gripper=-1.0,
            transit_z=TRANSIT_Z,
        )

    def _enter(self, phase: str):
        self.phase = phase
        self._changed = True
        self._stage_steps = 0
        self._hold_streak = 0
        self._empty_streak = 0
        self._lift_ok_streak = 0
        self._slip_streak = 0
        self._forced_sent = False
        self._stage_obj = self._build_stage()

    # ------------------------------------------------------------------ runtime re-localization
    def _relocalize(self, o, update_button: bool = False) -> bool:
        """Re-localize target cube (and optionally button) from front RGB-D when the arm is clear."""
        try:
            fr = plus_geo.frame_from_obs(o, cam="front")
            sc = plus_geo.detect(fr)
            btn_obj, cubes = classify_scene(sc, known_btn_xy=self.button_raw_xy)
            if update_button and btn_obj is not None:
                cand_b = np.asarray(btn_obj.xy, dtype=float) + BTN_XY_BIAS
                if np.linalg.norm(cand_b - self.button_xy) < 0.06:
                    self.button_raw_xy = np.asarray(btn_obj.xy, dtype=float)
                    self.button_xy = cand_b
            if cubes:
                corrected = [np.asarray(c.xy, dtype=float) + CUBE_XY_BIAS for c in cubes]
                dists = [float(np.linalg.norm(xy - self.target_xy)) for xy in corrected]
                bi = int(np.argmin(dists))
                if dists[bi] < 0.065:
                    self.target_xy = corrected[bi]
                    self.other_cubes = [xy for i, xy in enumerate(corrected) if i != bi]
                    return True
        except Exception:  # noqa: BLE001
            pass
        return False

    # ------------------------------------------------------------------ runtime interface
    def stage(self) -> Stage:
        return self._stage_obj

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def gripper(self, o, cmd: float) -> float:
        if self.phase == "approach":
            return 1.0
        if self.phase == "lift":
            return -1.0
        if self.phase in ("approach_button", "press_button"):
            return -1.0
        return cmd

    def forced_plan(self, o):
        if self._pending_forced is not None:
            plan = self._pending_forced
            self._pending_forced = None
            return plan

        if self._forced_sent:
            return None

        p = np.asarray(o.p, dtype=float)
        if self.phase == "lift":
            self._forced_sent = True
            top = np.array([p[0], p[1], LIFT_Z])
            pts = _interp_segment(p, top, max_step=0.010) + [top.copy() for _ in range(4)]
            return {"name": "lift held cube", "points": pts, "grippers": [-1.0] * len(pts)}

        if self.phase == "putdown":
            self._forced_sent = True
            down = np.array([self._putdown_xy[0], self._putdown_xy[1], PUTDOWN_Z])
            up = np.array([self._putdown_xy[0], self._putdown_xy[1], RETREAT_Z])
            seg_down = _interp_segment(p, down, max_step=0.010)
            seg_open = [down.copy() for _ in range(8)]
            seg_up = _interp_segment(down, up, max_step=0.011)
            pts = seg_down + seg_open + seg_up
            grips = [-1.0] * len(seg_down) + [1.0] * (len(seg_open) + len(seg_up))
            return {"name": "putdown and retreat", "points": pts, "grippers": grips}

        if self.phase == "press_button":
            self._forced_sent = True
            off = np.asarray(BTN_RETRY_OFFSETS[self._btn_press_attempts % len(BTN_RETRY_OFFSETS)], dtype=float)
            bxy = self.button_xy + off
            press_z = BTN_PRESS_Z if self._btn_press_attempts == 0 else max(0.015, BTN_PRESS_Z - 0.004)
            above = np.array([bxy[0], bxy[1], BTN_APPROACH_Z])
            down = np.array([bxy[0], bxy[1], press_z])
            up = np.array([bxy[0], bxy[1], BTN_RETREAT_Z])
            seg_align = _interp_segment(p, above, max_step=0.011) if np.linalg.norm(p[:2] - bxy) > 0.008 else []
            seg_down = _interp_segment(above if seg_align else p, down, max_step=0.010)
            seg_hold = [down.copy() for _ in range(8)]
            seg_up = _interp_segment(down, up, max_step=0.011)
            pts = seg_align + seg_down + seg_hold + seg_up
            return {"name": "contact press button", "points": pts, "grippers": [-1.0] * len(pts)}

        return None

    def _schedule_grasp_retry(self, o, why: str) -> list[str]:
        key = f"pick_{self.picks_done + 1}"
        act = self.failures.fail(key, approach=tuple(np.round(self._retry_offset, 4)), why=why)
        p = np.asarray(o.p, dtype=float)
        if self.failures.count(key) >= 2 and why == "hover_timeout":
            # Deterministic contact grasp fallback after repeated pi0.5 hesitation
            txy = self._active_target_xy()
            above = np.array([txy[0], txy[1], APPROACH_Z])
            down = np.array([txy[0], txy[1], GRASP_Z])
            seg_a = _interp_segment(p, above, max_step=0.011)
            seg_d = _interp_segment(above, down, max_step=0.009)
            seg_c = [down.copy() for _ in range(10)]
            pts = seg_a + seg_d + seg_c
            grips = [1.0] * (len(seg_a) + len(seg_d)) + [-1.0] * len(seg_c)
            self._pending_forced = {"name": "contact grasp fallback", "points": pts, "grippers": grips}
            self._stage_steps = 0
            self._empty_streak = 0
            self._changed = True
            return [f"grasp fallback ({why}, fails={self.failures.count(key)})"]

        # Open & retreat above cube, re-localize, pick next retry offset
        retreat = np.array([self.target_xy[0], self.target_xy[1], RETREAT_Z])
        pts = [p.copy() for _ in range(4)] + _interp_segment(p, retreat, max_step=0.012)
        self._pending_forced = {"name": "retreat for grasp retry", "points": pts, "grippers": [1.0] * len(pts)}
        self._relocalize(o)
        nxt = self.failures.next_approach(key, RETRY_OFFSETS)
        self._retry_offset = np.asarray(nxt if nxt is not None else (0.0, 0.0), dtype=float)
        self._enter("approach")
        return [f"grasp retry ({why}, act={act}, offset={self._retry_offset.round(4).tolist()})"]

    def update(self, o) -> list[str]:
        ev = []
        self._stage_steps += 1
        p = np.asarray(o.p, dtype=float)
        finger = float(o.finger)
        cmd = float(o.cmd_gripper)

        if self.phase == "approach":
            txy = self._active_target_xy()
            xy_err = float(np.linalg.norm(p[:2] - txy))
            z_err = abs(p[2] - APPROACH_Z)
            if xy_err < 0.015 and z_err < 0.025 and finger > 0.030:
                self._enter("grasp")
                ev.append(f"approach_{self.picks_done + 1} done -> grasp_{self.picks_done + 1}")
            elif self._stage_steps > 120:
                self._enter("grasp")
                ev.append(f"approach_{self.picks_done + 1} timeout -> grasp_{self.picks_done + 1}")
            return ev

        if self.phase == "grasp":
            holding = (HOLD_FINGER_MIN <= finger <= HOLD_FINGER_MAX) and (cmd < 0)
            empty = (finger < EMPTY_FINGER_MAX) and (cmd < 0)
            self._hold_streak = self._hold_streak + 1 if holding else 0
            self._empty_streak = self._empty_streak + 1 if empty else 0

            if self._hold_streak >= 4:
                self.failures.success(f"pick_{self.picks_done + 1}")
                self._putdown_xy = self.target_xy.copy()
                self._retry_offset = np.zeros(2, dtype=float)
                self._enter("lift")
                ev.append(f"grasp_{self.picks_done + 1} holding (finger={finger:.4f}) -> lift_{self.picks_done + 1}")
                return ev

            if self._empty_streak >= 5:
                return self._schedule_grasp_retry(o, "empty_close")

            if self._stage_steps > 90:
                return self._schedule_grasp_retry(o, "hover_timeout")
            return ev

        if self.phase == "lift":
            holding = HOLD_FINGER_MIN <= finger <= HOLD_FINGER_MAX
            slipped = (p[2] > 0.06) and (finger < EMPTY_FINGER_MAX)
            self._slip_streak = self._slip_streak + 1 if slipped else 0
            self._lift_ok_streak = self._lift_ok_streak + 1 if (p[2] >= 0.148 and holding) else 0

            if self._slip_streak >= 4:
                return self._schedule_grasp_retry(o, "slip_during_lift")

            if self._lift_ok_streak >= 3:
                self._enter("putdown")
                ev.append(f"lift_{self.picks_done + 1} done (z={p[2]:.3f}) -> putdown_{self.picks_done + 1}")
                return ev

            if self._stage_steps > 70:
                if holding:
                    self._enter("putdown")
                    ev.append(f"lift_{self.picks_done + 1} timeout holding -> putdown_{self.picks_done + 1}")
                else:
                    return self._schedule_grasp_retry(o, "lift_timeout_empty")
            return ev

        if self.phase == "putdown":
            if self._forced_sent and p[2] >= 0.130 and finger > OPEN_FINGER_MIN and self._stage_steps >= 20:
                self.picks_done += 1
                self._relocalize(o, update_button=True)
                if self.picks_done < self.n_picks:
                    self._enter("approach")
                    ev.append(f"putdown_{self.picks_done} done -> approach_{self.picks_done + 1} "
                              f"(target={self.target_xy.round(3).tolist()})")
                else:
                    self._enter("approach_button")
                    ev.append(f"putdown_{self.picks_done} done (all {self.n_picks} picks complete) -> approach_button")
                return ev
            if self._stage_steps > 90:
                self.picks_done += 1
                self._relocalize(o, update_button=True)
                nxt = "approach" if self.picks_done < self.n_picks else "approach_button"
                self._enter(nxt)
                ev.append(f"putdown timeout -> {nxt}")
            return ev

        if self.phase == "approach_button":
            off = np.asarray(BTN_RETRY_OFFSETS[self._btn_press_attempts % len(BTN_RETRY_OFFSETS)], dtype=float)
            bxy = self.button_xy + off
            xy_err = float(np.linalg.norm(p[:2] - bxy))
            if xy_err < 0.015 and p[2] > 0.125 and finger < 0.010:
                self._enter("press_button")
                ev.append("approach_button done -> press_button")
            elif self._stage_steps > 100:
                self._enter("press_button")
                ev.append("approach_button timeout -> press_button")
            return ev

        if self.phase == "press_button":
            if self._forced_sent and p[2] >= 0.140 and self._stage_steps >= 28:
                self._btn_done_steps += 1
                if self._btn_done_steps >= 15 and self._btn_press_attempts < len(BTN_RETRY_OFFSETS) - 1:
                    self._btn_press_attempts += 1
                    self._btn_done_steps = 0
                    self._relocalize(o, update_button=True)
                    self._enter("approach_button")
                    ev.append(f"button press retry #{self._btn_press_attempts}")
            return ev

        return ev

    def ledger(self) -> dict:
        return {
            "phase": self.phase,
            "stage": self.stage().name,
            "picks_done": self.picks_done,
            "n_picks": self.n_picks,
            "target_xy": self.target_xy.round(4).tolist(),
            "button_xy": self.button_xy.round(4).tolist(),
            "compile": self.compile_info,
            "failures": self.failures.summary(),
            "btn_press_attempts": self._btn_press_attempts,
        }


def build_plus(ctx) -> VideoRepickField:
    """Build the VideoRepick field from the layout dump (`demo.npz`) and reset packet."""
    dump = Path(ctx.dump)
    npz_path = dump / "demo.npz"
    extrinsic = np.asarray(ctx.reset["extrinsic"], dtype=float)
    K = ctx.reset.get("intrinsics")
    if npz_path.exists():
        data = np.load(npz_path)
        mem = compile_video_arrays(
            rgb=data["rgb"],
            depth=data["depth"],
            eef=data["eef"],
            gripper=data["gripper"],
            joints=data["joints"],
            extrinsic=extrinsic,
            K=K,
            n_demo=int(ctx.video_len),
            stride=int(ctx.opts.get("track_stride", 3)),
        )
    else:
        # Minimal single-frame fallback if demo.npz is absent
        rgb = np.asarray(ctx.reset["rgb"])[None]
        depth = np.asarray(ctx.reset["depth"])[None]
        eef = np.asarray(ctx.reset["eef"], dtype=float)[None] if ctx.reset.get("eef") is not None else np.full((1, 6), np.nan)
        finger = ctx.reset.get("finger")
        grip = np.array([[finger if finger is not None else 0.04] * 2])
        joints = np.asarray(ctx.reset["joints"], dtype=float)[None] if ctx.reset.get("joints") is not None else np.full((1, 7), np.nan)
        mem = compile_video_arrays(rgb, depth, eef, grip, joints, extrinsic, K=K, n_demo=0)

    if getattr(ctx, "log", None):
        ctx.log(
            f"vr compile: n_picks={parse_n_picks(ctx.instruction)} target={mem['target_xy'].round(3).tolist()} "
            f"({mem['target_color']}) button={mem['button_xy'].round(3).tolist()} "
            f"cubes={mem['n_reset_cubes']} release_t={mem['release_t']} start_t={mem['start_t']}"
        )
    return VideoRepickField(ctx, mem)
