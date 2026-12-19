"""Tier 1 (Demo-Only, 0 VLM calls) Compass2 task field for RoboMME `PickXtimes`.

Task structure (verified across all 25 offline training demos):
  - No conditioning video (episodic counting task).
  - Instruction grammar:
      "pick up the <color> cube and place it on the target[, repeating this action <N> times], then press the button to stop"
  - Scene objects (detected purely from front RGB-D via `plus_geo.detect`):
      * Target cube (<color> in {red, green, blue, ...}): top ~0.040 m, area ~18 cm^2.
      * Distractor cubes (0 or 2): top ~0.040 m, area ~18 cm^2.
      * Target pad (purple round pad): top ~0.008 m, area ~49 cm^2.
      * Stop button (grey round button): top ~0.033 m, area ~49 cm^2.
  - Execution:
      * Repeat N times:
          1. Approach target cube at hover height (detouring over distractor bumps).
          2. Hand contact grasping to frozen `pi0.5` inside tight Workspace W_k with
             original RoboMME prompt phrasing.
          3. Confirm grasp from measured finger opening (held cube ~0.0183 m vs
             empty closed ~0.000 m), with FailureCounter retry offsets on empty close
             or hover timeout.
          4. Lift cube to z=0.160 m, carry to target pad (cycle 0), place and open,
             retreat to z=0.155 m, and re-localize cube on target for next cycle.
      * After N completed cycles:
          5. Transit to grey button at z=0.155 m, close gripper, press down to z=0.024 m,
             hold briefly, and lift back to z=0.155 m (with retry offsets if needed).
"""
from __future__ import annotations

import colorsys
import re
from dataclasses import dataclass

import numpy as np

from field import Bump, Stage, Workspace
from tasks import plus_geo as geo
from tasks.plus_retry import FailureCounter
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="PickXtimes",
    build_plus="tasks.px_plus:build_plus",
    robot="gripper",
    skill=None,
    opts={"max_model_calls": 0},
)

# ---------------------------------------------------------------------------
# Constants (calibrated from 25 offline training demos)
# ---------------------------------------------------------------------------
GEO_PARAMS = dict(large=0.0030, expected_area=0.0018)

HOVER_Z = 0.150
LIFT_Z = 0.160
GRASP_Z_TABLE = 0.020
GRASP_Z_TARGET = 0.022
PLACE_Z = 0.015
BTN_PRESS_Z = 0.024

HELD_FINGER_MIN = 0.010
HELD_FINGER_MAX = 0.028
EMPTY_FINGER_MAX = 0.007
OPEN_FINGER_MIN = 0.033

MAX_STEP_M = 0.012
RETRY_OFFSETS = (
    (0.0, 0.0),
    (-0.008, 0.0),
    (0.008, 0.0),
    (0.0, -0.008),
    (0.0, 0.008),
)
BTN_RETRY_OFFSETS = (
    (0.0, 0.0),
    (-0.010, 0.0),
    (0.010, 0.0),
    (0.0, -0.010),
    (0.0, 0.010),
)

_NUM_WORDS = {
    "one": 1,
    "once": 1,
    "two": 2,
    "twice": 2,
    "three": 3,
    "thrice": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}

_KNOWN_COLORS = ("red", "green", "blue", "yellow", "orange", "purple", "cyan", "magenta", "white", "black")


# ---------------------------------------------------------------------------
# Instruction parsing
# ---------------------------------------------------------------------------
def parse_instruction(instruction: str) -> tuple[str, int]:
    """Parse (target_color, repeat_count) from a PickXtimes instruction string."""
    text = (instruction or "").strip().lower()

    # Target color
    color = None
    m = re.search(r"\b(" + "|".join(_KNOWN_COLORS) + r")\s+(?:cube|block|object)\b", text)
    if m:
        color = m.group(1)
    else:
        for c in _KNOWN_COLORS:
            if re.search(rf"\b{c}\b", text):
                color = c
                break
    if color is None:
        color = "red"

    # Repeat count
    repeats = 1
    m_rep = re.search(r"repeating\s+this\s+action\s+(\w+)\s+times?", text)
    if not m_rep:
        m_rep = re.search(r"repeat(?:ing)?\s+(?:this\s+action\s+)?(\w+)\s+times?", text)
    if not m_rep:
        m_rep = re.search(r"\b(\w+)\s+times?\b", text)
    if m_rep:
        tok = m_rep.group(1)
        if tok.isdigit():
            repeats = max(1, int(tok))
        elif tok in _NUM_WORDS:
            repeats = _NUM_WORDS[tok]
    elif re.search(r"\btwice\b", text):
        repeats = 2
    elif re.search(r"\bthrice\b", text):
        repeats = 3

    return color, repeats


# ---------------------------------------------------------------------------
# Geometry-first + colour-attribute perception
# ---------------------------------------------------------------------------
@dataclass
class SceneState:
    cube_xy: np.ndarray | None
    target_xy: np.ndarray | None
    button_xy: np.ndarray | None
    distractors: list[np.ndarray]
    n_objects: int = 0
    warnings: list[str] = None


def frame_from_reset(reset: dict) -> geo.Frame:
    """Build a `plus_geo.Frame` from a parsed `ctx.reset` packet."""
    return geo.Frame(
        rgb=reset.get("rgb"),
        depth=reset.get("depth"),
        extrinsic=np.asarray(reset["extrinsic"], dtype=float),
        K=reset.get("intrinsics"),
        q=reset.get("joints"),
        eef=reset.get("eef"),
        finger=float(reset["finger"]) if reset.get("finger") is not None else 0.04,
        cam="front",
        step=0,
    )


def _color_matches(col_dict: dict, target_color: str) -> bool:
    name = (col_dict or {}).get("name", "")
    if name == target_color:
        return True
    h = float((col_dict or {}).get("h", 0.0))
    s = float((col_dict or {}).get("s", 0.0))
    if s < 0.25:
        return False
    if target_color == "red":
        return name in ("red", "magenta") and (h < 25.0 or h > 320.0)
    if target_color == "green":
        return name == "green" or (75.0 <= h <= 165.0)
    if target_color == "blue":
        return name in ("blue", "cyan") or (190.0 <= h <= 265.0)
    if target_color == "yellow":
        return name in ("yellow", "orange") and (35.0 <= h <= 75.0)
    return False


def _top_centroid_xy(frame: geo.Frame, scene: geo.Scene, obj: geo.GeoObject, frac: float = 0.80) -> np.ndarray:
    """Median world XY of the top surface pixels of `obj` (reduces oblique side-wall bias)."""
    fallback = np.asarray(obj.xy, dtype=float)
    if scene.labels is None or frame.depth is None or frame.extrinsic is None:
        return fallback
    pm = scene.labels == obj.id
    if int(pm.sum()) < 4:
        return fallback
    world = geo.backproject(frame.depth, frame.extrinsic, frame.K)
    pts = world[pm]
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if len(pts) < 4:
        return fallback
    a, b, c = scene.plane
    h = pts[:, 2] - (a * pts[:, 0] + b * pts[:, 1] + c)
    sel = h >= frac * obj.top
    if int(sel.sum()) < 4:
        sel = h >= 0.5 * obj.top
    if int(sel.sum()) < 4:
        return fallback
    return np.median(pts[sel, :2], axis=0).astype(float)


def _pixel_color_fallback_xy(
    frame: geo.Frame,
    scene: geo.Scene,
    target_color: str,
    near_xy: np.ndarray | None = None,
    near_radius: float = 0.14,
) -> np.ndarray | None:
    """Fallback cube localization from height-filtered RGB pixels if depth components merged."""
    if frame.rgb is None or frame.depth is None or frame.extrinsic is None:
        return None
    world = geo.backproject(frame.depth, frame.extrinsic, frame.K)
    fin = np.all(np.isfinite(world), axis=-1)
    a, b, c = scene.plane
    h = world[..., 2] - (a * world[..., 0] + b * world[..., 1] + c)
    rmask = scene.robot if scene.robot is not None else np.zeros(h.shape, dtype=bool)
    mask = fin & ~rmask & (h >= 0.018) & (h <= 0.068)
    mask &= (world[..., 0] > -0.42) & (world[..., 0] < 0.35) & (world[..., 1] > -0.40) & (world[..., 1] < 0.40)
    if near_xy is not None:
        d2 = (world[..., 0] - near_xy[0]) ** 2 + (world[..., 1] - near_xy[1]) ** 2
        mask &= d2 <= near_radius ** 2
    ys, xs = np.nonzero(mask)
    if len(ys) < 6:
        return None
    rgb = np.asarray(frame.rgb, dtype=float)[ys, xs] / 255.0
    mx = rgb.max(axis=1)
    mn = rgb.min(axis=1)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    matched = []
    for idx in range(len(ys)):
        if sat[idx] < 0.35 or mx[idx] < 0.25:
            continue
        hh, ss, vv = colorsys.rgb_to_hsv(rgb[idx, 0], rgb[idx, 1], rgb[idx, 2])
        deg = hh * 360.0
        ok = False
        if target_color == "red":
            ok = deg < 22.0 or deg > 335.0
        elif target_color == "green":
            ok = 80.0 <= deg <= 160.0
        elif target_color == "blue":
            ok = 200.0 <= deg <= 260.0
        elif target_color == "yellow":
            ok = 40.0 <= deg <= 72.0
        if ok:
            matched.append(world[ys[idx], xs[idx], :2])
    if len(matched) < 6:
        return None
    return np.median(np.asarray(matched, dtype=float), axis=0)


def perceive_scene(
    frame: geo.Frame,
    target_color: str,
    near_cube_xy: np.ndarray | None = None,
) -> SceneState:
    """Detect target cube, purple target pad, grey stop button, and distractor cubes."""
    sc = geo.detect(frame, **GEO_PARAMS)
    warns = list(sc.warnings)

    # 1. Button (grey/achromatic, large footprint, height ~0.033 m)
    btn_obj = None
    btn_sc = sc
    btns = [o for o in sc.objects if o.colour.get("achromatic") and o.area >= 0.0028 and 0.015 <= o.top <= 0.065]
    if btns:
        btn_obj = max(btns, key=lambda o: o.area)
    else:
        # Fallback without expected_area in case the button got split
        sc0 = geo.detect(frame)
        btns0 = [o for o in sc0.objects if o.colour.get("achromatic") and o.area >= 0.0028 and 0.015 <= o.top <= 0.065]
        if btns0:
            btn_obj = max(btns0, key=lambda o: o.area)
            btn_sc = sc0
    button_xy = _top_centroid_xy(frame, btn_sc, btn_obj, frac=0.80) if btn_obj is not None else None

    # 2. Target pad (purple/magenta, flat height ~0.008 m, large footprint)
    tgts = [o for o in sc.objects if o.colour.get("name") in ("purple", "magenta") and o.area >= 0.0025 and o.top <= 0.025]
    if not tgts:
        tgts = [
            o for o in sc.objects
            if o is not btn_obj and o.area >= 0.0030 and o.top <= 0.020
        ]
    tgt_obj = max(tgts, key=lambda o: o.area) if tgts else None
    target_xy = np.asarray(tgt_obj.xy, dtype=float) if tgt_obj is not None else None

    # 3. Cubes (height >= 0.022 m, footprint <= 0.0040 m^2, excluding button & target)
    cubes = [
        o for o in sc.objects
        if o is not btn_obj and o is not tgt_obj and o.top >= 0.022 and o.area <= 0.0040
    ]
    tcubes = [o for o in cubes if _color_matches(o.colour, target_color)]

    cube_xy = None
    if tcubes:
        if near_cube_xy is not None:
            best = min(tcubes, key=lambda o: float(np.linalg.norm(np.asarray(o.xy) - near_cube_xy)))
        else:
            best = min(tcubes, key=lambda o: abs(o.area - 0.00185))
        cube_xy = np.asarray(best.xy, dtype=float)
    else:
        cube_xy = _pixel_color_fallback_xy(frame, sc, target_color, near_xy=near_cube_xy)
        if cube_xy is not None:
            warns.append("target cube found via pixel-color fallback")

    distractors = []
    for o in cubes:
        oxy = np.asarray(o.xy, dtype=float)
        if cube_xy is not None and float(np.linalg.norm(oxy - cube_xy)) < 0.032:
            continue
        distractors.append(oxy)

    return SceneState(
        cube_xy=cube_xy,
        target_xy=target_xy,
        button_xy=button_xy,
        distractors=distractors,
        n_objects=len(sc.objects),
        warnings=warns,
    )


# ---------------------------------------------------------------------------
# Trajectory helper
# ---------------------------------------------------------------------------
def _linear_points(start: np.ndarray, goal: np.ndarray, max_step: float = MAX_STEP_M, min_steps: int = 2) -> list[np.ndarray]:
    start = np.asarray(start, dtype=float)
    goal = np.asarray(goal, dtype=float)
    dist = float(np.linalg.norm(goal - start))
    n = max(min_steps, int(np.ceil(dist / max_step)))
    return [start + (goal - start) * (k / n) for k in range(1, n + 1)]


# ---------------------------------------------------------------------------
# PickXtimes Task Field
# ---------------------------------------------------------------------------
class PickXtimesField:
    """Stage machine for PickXtimes: geometry-first transit + frozen pi0.5 contact grasping."""

    def __init__(
        self,
        ctx,
        target_color: str,
        repeats: int,
        cube_xy: np.ndarray,
        target_xy: np.ndarray,
        button_xy: np.ndarray,
        distractors: list[np.ndarray],
    ):
        self.ctx = ctx
        self.log = getattr(ctx, "log", None)
        self.target_color = target_color
        self.repeats = int(max(1, repeats))
        self.cube_xy = np.asarray(cube_xy, dtype=float).copy()
        self.target_xy = np.asarray(target_xy, dtype=float).copy()
        self.button_xy = np.asarray(button_xy, dtype=float).copy()
        self.distractors = [np.asarray(d, dtype=float).copy() for d in distractors]

        self.grasp_prompt = f"pick up the {self.target_color} cube and place it on the target"
        self.button_prompt = "press the button to stop"

        self.completed_cycles = 0
        self.state = "approach_cube"
        self._changed = True
        self._stage_steps = 0
        self._held_streak = 0
        self._empty_streak = 0
        self._drop_streak = 0
        self._btn_attempts = 0
        self._btn_pressed_once = False
        self._pending_forced = None

        self.retry = FailureCounter(reperceive_after=2, give_up_after=8, log=self.log)
        self._offset = np.zeros(2, dtype=float)
        self._events_log: list[str] = []
        self._stage_obj = self._build_stage()

    # ---- stage construction
    def _bumps(self, include_button: bool = True, include_distractors: bool = True) -> list[Bump]:
        bumps = []
        if include_distractors:
            for i, dxy in enumerate(self.distractors):
                # Ignore distractors too close to the active cube so bumps don't block the goal
                if float(np.linalg.norm(dxy - self.cube_xy)) < 0.055:
                    continue
                bumps.append(Bump(f"distractor_{i}", np.array([dxy[0], dxy[1], 0.02]), np.array([0.038, 0.038, 0.055])))
        if include_button:
            bumps.append(Bump("button", np.array([self.button_xy[0], self.button_xy[1], 0.02]), np.array([0.052, 0.052, 0.050])))
        return bumps

    def _active_cube_xy(self) -> np.ndarray:
        return self.cube_xy + self._offset

    def _active_button_xy(self) -> np.ndarray:
        off = BTN_RETRY_OFFSETS[self._btn_attempts % len(BTN_RETRY_OFFSETS)]
        return self.button_xy + np.asarray(off, dtype=float)

    def _build_stage(self) -> Stage:
        cxy = self._active_cube_xy()
        txy = self.target_xy
        bxy = self._active_button_xy()

        if self.state == "approach_cube":
            g = np.array([cxy[0], cxy[1], HOVER_Z])
            return Stage(
                f"approach_cube_{self.completed_cycles}",
                g,
                [0.025, 0.025, 0.03],
                Workspace(g, 0.03, HOVER_Z + 0.04),
                self._bumps(include_button=True),
                prompt=self.grasp_prompt,
                gripper=1.0,
                transit_z=0.18,
            )
        if self.state == "grasp_cube":
            gz = GRASP_Z_TABLE if self.completed_cycles == 0 else GRASP_Z_TARGET
            g = np.array([cxy[0], cxy[1], gz])
            return Stage(
                f"grasp_cube_{self.completed_cycles}",
                g,
                [0.02, 0.02, 0.02],
                Workspace(g, 0.055, HOVER_Z + 0.04, guard=0.35),
                self._bumps(include_button=True),
                prompt=self.grasp_prompt,
                gripper=1.0,
                transit_z=0.18,
            )
        if self.state == "lift_cube":
            g = np.array([cxy[0], cxy[1], LIFT_Z])
            return Stage(
                f"lift_cube_{self.completed_cycles}",
                g,
                [0.03, 0.03, 0.02],
                Workspace(g, 0.04, LIFT_Z + 0.04),
                [],
                prompt=self.grasp_prompt,
                gripper=-1.0,
                transit_z=LIFT_Z,
            )
        if self.state == "carry_to_target":
            g = np.array([txy[0], txy[1], LIFT_Z])
            return Stage(
                f"carry_to_target_{self.completed_cycles}",
                g,
                [0.025, 0.025, 0.025],
                Workspace(g, 0.035, LIFT_Z + 0.04),
                [],
                prompt=self.grasp_prompt,
                gripper=-1.0,
                transit_z=LIFT_Z,
            )
        if self.state == "place_cube":
            g = np.array([txy[0], txy[1], PLACE_Z])
            return Stage(
                f"place_cube_{self.completed_cycles}",
                g,
                [0.02, 0.02, 0.02],
                Workspace(g, 0.04, LIFT_Z + 0.04),
                [],
                prompt=self.grasp_prompt,
                gripper=1.0,
                transit_z=LIFT_Z,
            )
        if self.state == "retreat_after_place":
            g = np.array([txy[0], txy[1], HOVER_Z])
            return Stage(
                f"retreat_after_place_{self.completed_cycles}",
                g,
                [0.03, 0.03, 0.02],
                Workspace(g, 0.04, HOVER_Z + 0.04),
                [],
                prompt=self.grasp_prompt,
                gripper=1.0,
                transit_z=HOVER_Z,
            )
        if self.state == "approach_button":
            g = np.array([bxy[0], bxy[1], HOVER_Z])
            return Stage(
                "approach_button",
                g,
                [0.02, 0.02, 0.025],
                Workspace(g, 0.035, HOVER_Z + 0.04),
                self._bumps(include_button=False),
                prompt=self.button_prompt,
                gripper=1.0,
                transit_z=0.18,
            )
        # press_button or done
        g = np.array([bxy[0], bxy[1], BTN_PRESS_Z])
        return Stage(
            self.state,
            g,
            [0.02, 0.02, 0.02],
            Workspace(g, 0.055, HOVER_Z + 0.04),
            self._bumps(include_button=False),
            prompt=self.button_prompt,
            gripper=-1.0,
            transit_z=0.18,
        )

    def _set_state(self, new_state: str) -> None:
        self.state = new_state
        self._changed = True
        self._stage_steps = 0
        self._held_streak = 0
        self._empty_streak = 0
        self._drop_streak = 0
        self._stage_obj = self._build_stage()

    def _relocalize_cube(self, o, near_xy: np.ndarray | None = None) -> bool:
        """Re-localize the target cube from front RGB-D when the arm is clear above the table."""
        try:
            fr = geo.frame_from_obs(o, cam="front")
            st = perceive_scene(fr, self.target_color, near_cube_xy=near_xy)
            if st.cube_xy is not None:
                if near_xy is None or float(np.linalg.norm(st.cube_xy - near_xy)) < 0.12:
                    self.cube_xy = st.cube_xy.copy()
                    return True
        except Exception:  # noqa: BLE001
            pass
        return False

    def _trigger_grasp_retry(self, o, why: str) -> list[str]:
        key = f"cycle_{self.completed_cycles}"
        cur_off = (round(float(self._offset[0]), 4), round(float(self._offset[1]), 4))
        self.retry.fail(key, approach=cur_off, why=why)
        nxt = self.retry.next_approach(key, RETRY_OFFSETS)
        if nxt is None:
            nxt = RETRY_OFFSETS[self.retry.count(key) % len(RETRY_OFFSETS)]
        self._offset = np.asarray(nxt, dtype=float)
        # Queue a clean lift-and-open retreat before re-approaching
        lift_p = np.array([o.p[0], o.p[1], HOVER_Z])
        pts = _linear_points(o.p, lift_p, max_step=MAX_STEP_M, min_steps=6)
        self._pending_forced = {
            "name": "retry lift and open",
            "points": pts,
            "grippers": [1.0] * len(pts),
        }
        self._set_state("approach_cube")
        msg = f"grasp retry ({why}), next offset={tuple(self._offset.round(4))}"
        self._events_log.append(msg)
        return [msg]

    # ---- runtime interface
    def stage(self) -> Stage:
        return self._stage_obj

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def forced_plan(self, o):
        if self._pending_forced is not None:
            plan, self._pending_forced = self._pending_forced, None
            return plan

        p = np.asarray(o.p, dtype=float)

        if self.state == "approach_cube":
            cxy = self._active_cube_xy()
            goal = np.array([cxy[0], cxy[1], HOVER_Z])
            if float(np.linalg.norm(p - goal)) >= 0.020:
                pts = []
                cur = p.copy()
                if cur[2] < HOVER_Z - 0.02 and float(np.linalg.norm(cur[:2] - cxy)) > 0.03:
                    mid = np.array([cur[0], cur[1], HOVER_Z])
                    pts.extend(_linear_points(cur, mid))
                    cur = mid
                pts.extend(_linear_points(cur, goal))
                return {"name": "transit above cube", "points": pts, "grippers": [1.0] * len(pts)}
            return None

        if self.state == "lift_cube":
            goal = np.array([p[0], p[1], LIFT_Z])
            pts = _linear_points(p, goal, max_step=MAX_STEP_M, min_steps=4)
            return {"name": "lift cube", "points": pts, "grippers": [-1.0] * len(pts)}

        if self.state == "carry_to_target":
            goal = np.array([self.target_xy[0], self.target_xy[1], LIFT_Z])
            if float(np.linalg.norm(p[:2] - self.target_xy)) >= 0.015:
                pts = _linear_points(p, goal, max_step=MAX_STEP_M, min_steps=2)
                return {"name": "transit to target", "points": pts, "grippers": [-1.0] * len(pts)}
            return None

        if self.state == "place_cube":
            if p[2] > PLACE_Z + 0.012:
                goal = np.array([self.target_xy[0], self.target_xy[1], PLACE_Z])
                pts = _linear_points(p, goal, max_step=MAX_STEP_M, min_steps=4)
                return {"name": "descend to target", "points": pts, "grippers": [-1.0] * len(pts)}
            hold = [np.array([self.target_xy[0], self.target_xy[1], PLACE_Z])] * 8
            return {"name": "release on target", "points": hold, "grippers": [1.0] * len(hold)}

        if self.state == "retreat_after_place":
            goal = np.array([self.target_xy[0], self.target_xy[1], HOVER_Z])
            pts = _linear_points(p, goal, max_step=MAX_STEP_M, min_steps=4)
            return {"name": "retreat from target", "points": pts, "grippers": [1.0] * len(pts)}

        if self.state == "approach_button":
            bxy = self._active_button_xy()
            goal = np.array([bxy[0], bxy[1], HOVER_Z])
            if float(np.linalg.norm(p - goal)) >= 0.015:
                pts = []
                cur = p.copy()
                if cur[2] < HOVER_Z - 0.02:
                    mid = np.array([cur[0], cur[1], HOVER_Z])
                    pts.extend(_linear_points(cur, mid))
                    cur = mid
                pts.extend(_linear_points(cur, goal))
                return {"name": "transit to button", "points": pts, "grippers": [1.0] * len(pts)}
            return None

        if self.state == "press_button":
            bxy = self._active_button_xy()
            top_p = np.array([bxy[0], bxy[1], HOVER_Z])
            bot_p = np.array([bxy[0], bxy[1], BTN_PRESS_Z])
            pts, grips = [], []
            cur = p.copy()
            if float(np.linalg.norm(cur[:2] - bxy)) > 0.015 or cur[2] < HOVER_Z - 0.02:
                seg = _linear_points(cur, top_p)
                pts.extend(seg)
                grips.extend([-1.0] * len(seg))
                cur = top_p
            # Close gripper at hover height before descending
            pts.extend([cur.copy()] * 10)
            grips.extend([-1.0] * 10)
            # Descend straight onto button
            down = _linear_points(cur, bot_p, max_step=0.010, min_steps=10)
            pts.extend(down)
            grips.extend([-1.0] * len(down))
            # Hold depressed
            pts.extend([bot_p.copy()] * 8)
            grips.extend([-1.0] * 8)
            # Lift back up to trigger stop
            up = _linear_points(bot_p, top_p, max_step=0.010, min_steps=10)
            pts.extend(up)
            grips.extend([-1.0] * len(up))
            self._btn_pressed_once = True
            return {"name": "contact press button", "points": pts, "grippers": grips}

        return None

    def gripper(self, o, cmd: float) -> float:
        if self.state in ("lift_cube", "carry_to_target"):
            return -1.0
        if self.state in ("approach_cube", "retreat_after_place", "approach_button"):
            return 1.0
        return cmd

    def before_query(self, o) -> list[str]:
        """Advance transit stages immediately if already at goal before querying the policy."""
        p = np.asarray(o.p, dtype=float)
        if self.state == "approach_cube":
            cxy = self._active_cube_xy()
            if float(np.linalg.norm(p[:2] - cxy)) < 0.025 and p[2] <= HOVER_Z + 0.03 and o.finger >= OPEN_FINGER_MIN:
                self._set_state("grasp_cube")
                return [f"cycle {self.completed_cycles + 1}/{self.repeats}: enter grasp_cube (at goal)"]
        elif self.state == "carry_to_target":
            if float(np.linalg.norm(p[:2] - self.target_xy)) < 0.022 and p[2] >= LIFT_Z - 0.025:
                self._set_state("place_cube")
                return [f"cycle {self.completed_cycles + 1}/{self.repeats}: over target (at goal)"]
        elif self.state == "approach_button":
            bxy = self._active_button_xy()
            if float(np.linalg.norm(p[:2] - bxy)) < 0.020 and p[2] >= HOVER_Z - 0.020:
                self._set_state("press_button")
                return ["over button -> press_button (at goal)"]
        return []

    def update(self, o) -> list[str]:
        self._stage_steps += 1
        p = np.asarray(o.p, dtype=float)
        ev: list[str] = []

        if self.state == "approach_cube":
            cxy = self._active_cube_xy()
            if float(np.linalg.norm(p[:2] - cxy)) < 0.025 and p[2] <= HOVER_Z + 0.03 and o.finger >= OPEN_FINGER_MIN:
                # Quick re-localization if we just recovered from a retry
                if self._stage_steps >= 6 and self.retry.count(f"cycle_{self.completed_cycles}") > 0:
                    near = self.target_xy if self.completed_cycles > 0 else self.cube_xy
                    self._relocalize_cube(o, near_xy=near)
                self._set_state("grasp_cube")
                ev.append(f"cycle {self.completed_cycles + 1}/{self.repeats}: enter grasp_cube")
            return ev

        if self.state == "grasp_cube":
            if o.cmd_gripper < 0 and HELD_FINGER_MIN <= o.finger <= HELD_FINGER_MAX:
                self._held_streak += 1
                self._empty_streak = 0
            elif o.cmd_gripper < 0 and o.finger < EMPTY_FINGER_MAX:
                self._empty_streak += 1
                self._held_streak = 0
            else:
                self._held_streak = 0
                self._empty_streak = 0

            if self._held_streak >= 4:
                self.retry.success(f"cycle_{self.completed_cycles}")
                self._offset = np.zeros(2, dtype=float)
                self._set_state("lift_cube")
                ev.append(f"cycle {self.completed_cycles + 1}/{self.repeats}: grasp confirmed (finger={o.finger:.4f})")
                return ev

            if self._empty_streak >= 8:
                return self._trigger_grasp_retry(o, "empty_close")

            if self._stage_steps >= 95:
                return self._trigger_grasp_retry(o, "hover_timeout")
            return ev

        if self.state == "lift_cube":
            if o.finger < EMPTY_FINGER_MAX:
                self._drop_streak += 1
                if self._drop_streak >= 5:
                    return self._trigger_grasp_retry(o, "dropped_on_lift")
            else:
                self._drop_streak = 0
            if p[2] >= LIFT_Z - 0.012:
                if float(np.linalg.norm(p[:2] - self.target_xy)) < 0.022:
                    self._set_state("place_cube")
                    ev.append(f"cycle {self.completed_cycles + 1}/{self.repeats}: lifted over target -> place_cube")
                else:
                    self._set_state("carry_to_target")
                    ev.append(f"cycle {self.completed_cycles + 1}/{self.repeats}: lifted to z={p[2]:.3f}")
            return ev

        if self.state == "carry_to_target":
            if o.finger < EMPTY_FINGER_MAX:
                self._drop_streak += 1
                if self._drop_streak >= 5:
                    return self._trigger_grasp_retry(o, "dropped_in_transit")
            else:
                self._drop_streak = 0
            if float(np.linalg.norm(p[:2] - self.target_xy)) < 0.022 and p[2] >= LIFT_Z - 0.025:
                self._set_state("place_cube")
                ev.append(f"cycle {self.completed_cycles + 1}/{self.repeats}: over target")
            return ev

        if self.state == "place_cube":
            if o.finger >= OPEN_FINGER_MIN and p[2] <= PLACE_Z + 0.025:
                self.completed_cycles += 1
                self._set_state("retreat_after_place")
                ev.append(f"placed cube ({self.completed_cycles}/{self.repeats})")
            return ev

        if self.state == "retreat_after_place":
            if p[2] >= HOVER_Z - 0.010:
                if self.completed_cycles < self.repeats:
                    if not self._relocalize_cube(o, near_xy=self.target_xy):
                        self.cube_xy = self.target_xy.copy()
                    self._offset = np.zeros(2, dtype=float)
                    if float(np.linalg.norm(p[:2] - self.cube_xy)) < 0.025 and o.finger >= OPEN_FINGER_MIN:
                        self._set_state("grasp_cube")
                        ev.append(f"retreat done -> grasp_cube cycle {self.completed_cycles + 1}/{self.repeats}")
                    else:
                        self._set_state("approach_cube")
                        ev.append(f"retreat done -> approach_cube cycle {self.completed_cycles + 1}/{self.repeats}")
                else:
                    self._set_state("approach_button")
                    ev.append("all placements done -> approach_button")
            return ev

        if self.state == "approach_button":
            bxy = self._active_button_xy()
            if float(np.linalg.norm(p[:2] - bxy)) < 0.020 and p[2] >= HOVER_Z - 0.020:
                self._set_state("press_button")
                ev.append("over button -> press_button")
            return ev

        if self.state == "press_button":
            # If the episode didn't terminate after completing a full press+lift, try next button offset
            if self._btn_pressed_once and self._stage_steps >= 55 and p[2] >= HOVER_Z - 0.015:
                self._btn_attempts += 1
                self._btn_pressed_once = False
                self._set_state("approach_button")
                ev.append(f"button press retry #{self._btn_attempts}")
            return ev

        return ev

    def ledger(self) -> dict:
        return {
            "task": "PickXtimes",
            "target_color": self.target_color,
            "repeats": self.repeats,
            "completed_cycles": self.completed_cycles,
            "state": self.state,
            "cube_xy": self.cube_xy.round(4).tolist(),
            "target_xy": self.target_xy.round(4).tolist(),
            "button_xy": self.button_xy.round(4).tolist(),
            "n_distractors": len(self.distractors),
            "retry": self.retry.summary(),
            "events": self._events_log[-20:],
        }


# ---------------------------------------------------------------------------
# Entry point called by plus_run.py
# ---------------------------------------------------------------------------
def build_plus(ctx) -> PickXtimesField:
    """Compile PickXtimes field from the reset observation and task instruction (0 VLM calls)."""
    target_color, repeats = parse_instruction(ctx.instruction)
    fr = frame_from_reset(ctx.reset)
    scene = perceive_scene(fr, target_color)
    if ctx.log:
        ctx.log(
            f"px_plus: color={target_color} repeats={repeats} "
            f"cube={None if scene.cube_xy is None else scene.cube_xy.round(3).tolist()} "
            f"target={None if scene.target_xy is None else scene.target_xy.round(3).tolist()} "
            f"button={None if scene.button_xy is None else scene.button_xy.round(3).tolist()} "
            f"distractors={len(scene.distractors)} warnings={scene.warnings}"
        )
    if scene.cube_xy is None or scene.target_xy is None or scene.button_xy is None:
        raise RuntimeError(
            f"px_plus perception incomplete: cube={scene.cube_xy}, "
            f"target={scene.target_xy}, button={scene.button_xy}"
        )
    return PickXtimesField(
        ctx=ctx,
        target_color=target_color,
        repeats=repeats,
        cube_xy=scene.cube_xy,
        target_xy=scene.target_xy,
        button_xy=scene.button_xy,
        distractors=scene.distractors,
    )
