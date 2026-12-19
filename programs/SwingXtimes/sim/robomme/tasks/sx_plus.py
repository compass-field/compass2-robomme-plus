"""COMPASS2 Tier-1 (Demo-Only, 0 VLM calls) task field for RoboMME `SwingXtimes`.

Architecture:
  - Instruction compilation: parses target cube colour, cycle count (1..N), swing order (right/left),
    and putdown target from `ctx.instruction` with zero model calls.
  - Geometry-first perception (`plus_geo`): dual-pass RGB-D segmentation on the reset frame:
      * `detect(frame)` (no expected_area) cleanly segments the grey button (~3.3 cm tall, ~50 cm^2)
        and both flat grey target discs (~0.8 cm tall, ~50 cm^2, ordered by Y: right < left).
      * `detect(frame, expected_area=0.0019)` cleanly splits touching 4 cm chromatic cubes.
  - Explicit episode-scoped program memory: tracks the exact sequence of swing waypoints
    `[first_target, second_target] * n_cycles`, completed swing index, and retry state.
  - Contact grasping delegated to frozen `pi0.5` inside tight `Workspace` W_k with non-target
    distractor and button `Bump`s and original RoboMME prompt phrasing.
  - Robust recovery via `FailureCounter`: detects empty closes, hover timeouts, and mid-swing drops;
    retreats, re-localizes the target cube (front or wrist RGB-D), tries shifted approach offsets,
    and falls back to an adaptive contact grasp after repeated policy misses.
"""
from __future__ import annotations

import math
import re

import numpy as np

from field import Bump, Stage, Workspace
from tasks import plus_geo
from tasks.plus_retry import FailureCounter
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="SwingXtimes",
    build_plus="tasks.sx_plus:build_plus",
    robot="gripper",
    skill=None,
    opts={"max_model_calls": 0},
)

NUM_WORDS = {
    "one": 1,
    "once": 1,
    "two": 2,
    "twice": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}

CANONICAL_HUES = {
    "red": 0.0,
    "orange": 28.0,
    "yellow": 55.0,
    "green": 120.0,
    "cyan": 180.0,
    "blue": 240.0,
    "purple": 275.0,
    "magenta": 310.0,
}

# Measured from 25 offline training demos:
#   cube top=0.040m, grasp_z~0.019m, held finger=0.0183m
#   target discs top=0.008m, swing_z=0.100m, put_z~0.055-0.070m
#   button top=0.033m, press_z~0.024m (commanded z=0.012m with closed fingers)
APPROACH_Z = 0.145
LIFT_Z = 0.145
SWING_Z = 0.100
PUTDOWN_Z = 0.055
BUTTON_APPROACH_Z = 0.150
BUTTON_PRESS_Z = 0.012
BUTTON_X_BIAS = -0.005  # front-camera perspective offset on the 3.3 cm tall button

RETRY_OFFSETS = [
    (0.0, 0.0),
    (0.008, 0.0),
    (-0.008, 0.0),
    (0.0, 0.008),
    (0.0, -0.008),
]

BUTTON_RETRY_OFFSETS = [
    (0.0, 0.0),
    (-0.008, 0.0),
    (0.008, 0.0),
    (0.0, 0.008),
    (0.0, -0.008),
]


def parse_instruction(instruction: str) -> dict:
    """Parse SwingXtimes instruction into target_color, n_cycles, first_side, second_side, putdown_side."""
    gl = (instruction or "").strip().lower()
    m_col = re.search(r"pick up the (\w+) cube", gl)
    color = m_col.group(1) if m_col else None
    if color is None:
        for c in ("red", "green", "blue", "yellow", "orange", "purple", "cyan"):
            if re.search(rf"\b{c}\b", gl):
                color = c
                break
    if color is None:
        color = "red"

    m_rep = re.search(
        r"repeating\s+(?:this\s+)?(?:back\s+and\s+forth\s+)?(?:motion\s+)?(\w+|\d+)\s+times?",
        gl,
    )
    if not m_rep:
        m_rep = re.search(r"\b(one|once|two|twice|three|four|five|six|seven|eight|nine|ten|\d+)\s+times?\b", gl)
    if m_rep:
        tok = m_rep.group(1)
        n_cycles = int(tok) if tok.isdigit() else NUM_WORDS.get(tok, 1)
    else:
        n_cycles = 1
    n_cycles = max(1, min(n_cycles, 10))

    idx_r = gl.find("right-side target")
    if idx_r < 0:
        idx_r = gl.find("right")
    idx_l = gl.find("left-side target")
    if idx_l < 0:
        idx_l = gl.find("left")
    if idx_l >= 0 and (idx_r < 0 or idx_l < idx_r):
        first_side, second_side = "left", "right"
    else:
        first_side, second_side = "right", "left"

    if "put it down on the right" in gl:
        putdown_side = "right"
    elif "put it down on the left" in gl:
        putdown_side = "left"
    else:
        putdown_side = second_side

    return {
        "target_color": color,
        "n_cycles": n_cycles,
        "first_side": first_side,
        "second_side": second_side,
        "putdown_side": putdown_side,
    }


def _hue_dist(h1: float, h2: float) -> float:
    d = abs(float(h1) - float(h2)) % 360.0
    return min(d, 360.0 - d)


def _select_cube(cubes: list, target_color: str, near_xy=None):
    """Select the target cube by colour name (with hue fallback) and optional proximity."""
    if not cubes:
        return None
    exact = [c for c in cubes if c.colour.get("name") == target_color]
    pool = exact
    if not pool and target_color in CANONICAL_HUES:
        h_ref = CANONICAL_HUES[target_color]
        ranked = sorted(cubes, key=lambda c: _hue_dist(c.colour.get("h", 0.0), h_ref))
        if _hue_dist(ranked[0].colour.get("h", 0.0), h_ref) < 55.0:
            pool = [ranked[0]]
    if not pool:
        return None
    if near_xy is not None:
        ref = np.asarray(near_xy, dtype=float)[:2]
        return min(pool, key=lambda c: float(np.linalg.norm(np.asarray(c.xy) - ref)))
    return min(pool, key=lambda c: abs(c.area - 0.0019) + abs(c.top - 0.040))


def detect_scene_objects(frame: plus_geo.Frame, target_color: str) -> dict:
    """Detect target cube, distractor cubes, right/left targets, and button from an RGB-D frame."""
    sc_base = plus_geo.detect(frame)
    sc_cube = plus_geo.detect(frame, expected_area=0.0019)

    def _filter_cubes(sc):
        return [
            o
            for o in sc.objects
            if not o.colour.get("achromatic", False)
            and 0.022 <= o.top <= 0.060
            and 0.0006 <= o.area <= 0.0042
        ]

    cubes = _filter_cubes(sc_cube)
    target_cube = _select_cube(cubes, target_color)
    if target_cube is None:
        cubes_b = _filter_cubes(sc_base)
        target_cube = _select_cube(cubes_b, target_color)
        if target_cube is not None:
            cubes = cubes_b

    distractors = []
    if target_cube is not None:
        txy = np.asarray(target_cube.xy, dtype=float)
        for c in cubes:
            if float(np.linalg.norm(np.asarray(c.xy) - txy)) > 0.03:
                distractors.append(np.asarray(c.xy, dtype=float))

    # Button: achromatic, height ~0.033 m, area ~50 cm^2
    buttons = [
        o
        for o in sc_base.objects
        if o.colour.get("achromatic", False) and 0.020 <= o.top <= 0.052 and o.area >= 0.0018
    ]
    button = None
    if buttons:
        button = min(buttons, key=lambda o: abs(o.top - 0.033) * 10.0 + abs(o.area - 0.0050) * 100.0)

    # Targets: achromatic flat discs, height ~0.008 m, area >= 8 cm^2 (handles partial occlusion)
    targets = [
        o
        for o in sc_base.objects
        if o.colour.get("achromatic", False) and 0.004 <= o.top <= 0.019 and o.area >= 0.0008
    ]
    if len(targets) > 2:
        targets = sorted(targets, key=lambda o: -o.area)[:2]
    targets.sort(key=lambda o: o.xy[1])
    right_target = targets[0] if len(targets) >= 2 else None
    left_target = targets[1] if len(targets) >= 2 else None

    btn_xy = None
    if button is not None:
        bx = float(button.xy[0]) + (BUTTON_X_BIAS if frame.cam == "front" else 0.0)
        btn_xy = np.array([bx, float(button.xy[1])], dtype=float)

    return {
        "cube_xy": None if target_cube is None else np.asarray(target_cube.xy, dtype=float),
        "cube_obj": target_cube,
        "distractors": distractors,
        "right_xy": None if right_target is None else np.asarray(right_target.xy, dtype=float),
        "left_xy": None if left_target is None else np.asarray(left_target.xy, dtype=float),
        "button_xy": btn_xy,
        "n_cubes": len(cubes),
        "n_targets": len(targets),
        "n_buttons": len(buttons),
        "warnings": list(sc_base.warnings) + list(sc_cube.warnings),
    }


def _interp_segment(start: np.ndarray, end: np.ndarray, max_step: float = 0.010) -> list[np.ndarray]:
    """Linearly interpolate from start to end with step size at most max_step (excludes start, includes end)."""
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    dist = float(np.linalg.norm(end - start))
    n = max(1, int(math.ceil(dist / max(max_step, 1e-4))))
    return [start + (end - start) * (i / n) for i in range(1, n + 1)]


def _make_plan(name: str, start: np.ndarray, segments: list[tuple[np.ndarray, float, int, float]]) -> dict:
    """Build a forced_plan dict from a list of (target_xyz, gripper, dwell_steps, max_step)."""
    pts: list[np.ndarray] = []
    grips: list[float] = []
    cur = np.asarray(start, dtype=float).copy()
    for target, grip, dwell, step in segments:
        target = np.asarray(target, dtype=float)
        seg = _interp_segment(cur, target, max_step=step)
        pts.extend(seg)
        grips.extend([float(grip)] * len(seg))
        if dwell > 0:
            pts.extend([target.copy() for _ in range(dwell)])
            grips.extend([float(grip)] * dwell)
        cur = target.copy()
    return {"name": name, "points": np.array(pts, dtype=float), "grippers": grips}


class SwingXtimesField:
    """Stage machine and channel-potential task field for `SwingXtimes`."""

    def __init__(self, ctx, parsed: dict, scene_info: dict, front_K=None):
        self.ctx = ctx
        self.log = getattr(ctx, "log", None)
        self.instruction = ctx.instruction
        self.front_K = front_K

        self.target_color = parsed["target_color"]
        self.n_cycles = int(parsed["n_cycles"])
        self.first_side = parsed["first_side"]
        self.second_side = parsed["second_side"]
        self.putdown_side = parsed["putdown_side"]

        self.cube_xy = np.asarray(scene_info["cube_xy"], dtype=float).copy()
        self.distractors = [np.asarray(d, dtype=float).copy() for d in scene_info["distractors"]]
        self.right_xy = np.asarray(scene_info["right_xy"], dtype=float).copy()
        self.left_xy = np.asarray(scene_info["left_xy"], dtype=float).copy()
        self.button_xy = np.asarray(scene_info["button_xy"], dtype=float).copy()

        side_xy = {"right": self.right_xy, "left": self.left_xy}
        self.swing_plan: list[tuple[str, np.ndarray]] = []
        for _ in range(self.n_cycles):
            self.swing_plan.append((self.first_side, side_xy[self.first_side].copy()))
            self.swing_plan.append((self.second_side, side_xy[self.second_side].copy()))
        self.putdown_xy = side_xy[self.putdown_side].copy()

        self.retries = FailureCounter(reperceive_after=2, give_up_after=6, log=self.log)
        self.retry_offset = np.zeros(2, dtype=float)
        self.button_retry_idx = 0

        self.phase = "approach_cube"
        self.swing_idx = 0
        self.phase_steps = 0
        self.grasp_hold_count = 0
        self.empty_close_count = 0
        self.drop_count = 0
        self.dwell_count = 0
        self.button_dipped = False
        self.wrist_refined = False
        self._forced_sent_phase = None
        self._changed = True
        self._stage = self._build_stage()

    def _say(self, msg: str):
        if self.log:
            try:
                self.log(f"  [sx] {msg}")
            except Exception:  # noqa: BLE001
                pass

    def _non_target_bumps(self) -> list[Bump]:
        bumps = []
        for i, dxy in enumerate(self.distractors):
            bumps.append(Bump(f"distractor_{i}", np.array([dxy[0], dxy[1], 0.03]), np.array([0.045, 0.045, 0.06])))
        bumps.append(Bump("button", np.array([self.button_xy[0], self.button_xy[1], 0.025]), np.array([0.05, 0.05, 0.05])))
        return bumps

    def _set_phase(self, new_phase: str, ev: list[str], note: str = ""):
        self.phase = new_phase
        self.phase_steps = 0
        self.grasp_hold_count = 0
        self.empty_close_count = 0
        self.drop_count = 0
        self.dwell_count = 0
        self.button_dipped = False
        self._forced_sent_phase = None
        self._stage = self._build_stage()
        self._changed = True
        msg = f"phase -> {new_phase}" + (f" ({note})" if note else "")
        ev.append(msg)

    def _build_stage(self) -> Stage:
        cxy = self.cube_xy + self.retry_offset
        if self.phase == "approach_cube":
            g = np.array([cxy[0], cxy[1], APPROACH_Z])
            return Stage(
                "approach_cube",
                g,
                [0.02, 0.02, 0.03],
                Workspace(g, 0.025, APPROACH_Z + 0.03),
                self._non_target_bumps(),
                prompt=self.instruction,
                gripper=1.0,
                transit_z=0.20,
            )
        if self.phase == "grasp_cube":
            g = np.array([cxy[0], cxy[1], 0.022])
            return Stage(
                "grasp_cube",
                g,
                [0.02, 0.02, 0.03],
                Workspace(cxy, 0.065, 0.18, guard=0.5),
                self._non_target_bumps(),
                prompt=self.instruction,
                gripper=None,
                transit_z=0.20,
            )
        if self.phase == "retry_retreat":
            g = np.array([self.cube_xy[0], self.cube_xy[1], 0.160])
            return Stage(
                "retry_retreat",
                g,
                [0.03, 0.03, 0.03],
                Workspace(g, 0.03, 0.22),
                [],
                prompt=self.instruction,
                gripper=1.0,
                transit_z=0.20,
            )
        if self.phase == "lift_cube":
            g = np.array([self.cube_xy[0], self.cube_xy[1], LIFT_Z])
            return Stage(
                "lift_cube",
                g,
                [0.03, 0.03, 0.03],
                Workspace(g, 0.04, 0.22),
                [],
                prompt=self.instruction,
                gripper=-1.0,
                transit_z=0.20,
            )
        if self.phase.startswith("swing_"):
            side, txy = self.swing_plan[min(self.swing_idx, len(self.swing_plan) - 1)]
            g = np.array([txy[0], txy[1], SWING_Z])
            return Stage(
                f"swing_{self.swing_idx}_{side}",
                g,
                [0.02, 0.02, 0.02],
                Workspace(g, 0.025, 0.16),
                [],
                prompt=self.instruction,
                gripper=-1.0,
                transit_z=0.16,
            )
        if self.phase == "putdown":
            g = np.array([self.putdown_xy[0], self.putdown_xy[1], PUTDOWN_Z])
            return Stage(
                "putdown",
                g,
                [0.02, 0.02, 0.02],
                Workspace(g, 0.03, 0.18),
                [],
                prompt=self.instruction,
                gripper=1.0,
                transit_z=0.16,
            )
        if self.phase == "press_button":
            boff = np.array(BUTTON_RETRY_OFFSETS[self.button_retry_idx % len(BUTTON_RETRY_OFFSETS)], dtype=float)
            bxy = self.button_xy + boff
            g = np.array([bxy[0], bxy[1], BUTTON_PRESS_Z])
            return Stage(
                "press_button",
                g,
                [0.02, 0.02, 0.02],
                Workspace(g, 0.03, 0.18),
                [],
                prompt=self.instruction,
                gripper=-1.0,
                transit_z=0.18,
            )
        # done
        g = np.array([self.button_xy[0], self.button_xy[1], BUTTON_APPROACH_Z])
        return Stage(
            "done",
            g,
            [0.03, 0.03, 0.03],
            Workspace(g, 0.04, 0.22),
            [],
            prompt=self.instruction,
            gripper=-1.0,
            transit_z=0.18,
        )

    def _relocalize_cube(self, o, prefer_wrist: bool = False) -> bool:
        """Re-localize target cube from wrist or front RGB-D. Returns True if updated."""
        frames = []
        if prefer_wrist and getattr(o, "wrist_depth", None) is not None and getattr(o, "wrist_extrinsic", None) is not None:
            frames.append(plus_geo.frame_from_obs(o, "wrist"))
        if getattr(o, "depth", None) is not None and getattr(o, "extrinsic", None) is not None:
            fr_f = plus_geo.frame_from_obs(o, "front")
            fr_f.K = self.front_K
            frames.append(fr_f)
        for fr in frames:
            sc = plus_geo.detect(fr, expected_area=0.0019)
            cubes = [
                obj
                for obj in sc.objects
                if not obj.colour.get("achromatic", False)
                and 0.022 <= obj.top <= 0.060
                and 0.0006 <= obj.area <= 0.0042
            ]
            cand = _select_cube(cubes, self.target_color, near_xy=self.cube_xy)
            if cand is not None:
                new_xy = np.asarray(cand.xy, dtype=float)
                if float(np.linalg.norm(new_xy - self.cube_xy)) < 0.25:
                    self.cube_xy = new_xy
                    self.distractors = [
                        np.asarray(c.xy, dtype=float)
                        for c in cubes
                        if float(np.linalg.norm(np.asarray(c.xy) - new_xy)) > 0.03
                    ]
                    return True
        return False

    # ---- COMPASS runtime interface
    def stage(self) -> Stage:
        return self._stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def gripper(self, o, cmd: float) -> float:
        """Lock gripper closed during lift and swings so the cube is never dropped mid-air."""
        if self.phase in ("lift_cube", "press_button", "done") or self.phase.startswith("swing_"):
            return -1.0
        if self.phase in ("approach_cube", "retry_retreat"):
            return 1.0
        return cmd

    def forced_plan(self, o):
        """Return deterministic channel-potential plans for non-contact transit, swings, putdown, and button press."""
        p = np.asarray(o.p, dtype=float)
        key = (self.phase, self.swing_idx, self.button_retry_idx, self.retries.count("cube"))
        if self._forced_sent_phase == key:
            return None

        if self.phase == "retry_retreat":
            self._forced_sent_phase = key
            top = np.array([p[0], p[1], max(0.160, p[2] + 0.04)])
            return _make_plan("retry retreat", p, [(top, 1.0, 4, 0.012)])

        if self.phase == "grasp_cube" and self.retries.count("cube") >= 3:
            # Adaptive W_k fallback after 3 failed pi0.5 grasp attempts
            self._forced_sent_phase = key
            cxy = self.cube_xy + self.retry_offset
            above = np.array([cxy[0], cxy[1], 0.120])
            grasp = np.array([cxy[0], cxy[1], 0.020])
            lift = np.array([cxy[0], cxy[1], LIFT_Z])
            return _make_plan(
                "contact: grasp cube",
                p,
                [(above, 1.0, 2, 0.012), (grasp, 1.0, 2, 0.008), (grasp, -1.0, 12, 0.008), (lift, -1.0, 2, 0.010)],
            )

        if self.phase == "lift_cube":
            self._forced_sent_phase = key
            top = np.array([p[0], p[1], LIFT_Z])
            return _make_plan("lift cube", p, [(top, -1.0, 2, 0.010)])

        if self.phase.startswith("swing_"):
            self._forced_sent_phase = key
            side, txy = self.swing_plan[self.swing_idx]
            goal = np.array([txy[0], txy[1], SWING_Z])
            return _make_plan(f"swing {self.swing_idx} to {side}", p, [(goal, -1.0, 4, 0.010)])

        if self.phase == "putdown":
            self._forced_sent_phase = key
            above = np.array([self.putdown_xy[0], self.putdown_xy[1], max(0.100, p[2])])
            down = np.array([self.putdown_xy[0], self.putdown_xy[1], PUTDOWN_Z])
            up = np.array([self.putdown_xy[0], self.putdown_xy[1], BUTTON_APPROACH_Z])
            return _make_plan(
                "putdown on target",
                p,
                [(above, -1.0, 1, 0.010), (down, -1.0, 2, 0.008), (down, 1.0, 10, 0.008), (up, 1.0, 2, 0.010)],
            )

        if self.phase == "press_button":
            self._forced_sent_phase = key
            boff = np.array(BUTTON_RETRY_OFFSETS[self.button_retry_idx % len(BUTTON_RETRY_OFFSETS)], dtype=float)
            bxy = self.button_xy + boff
            above = np.array([bxy[0], bxy[1], BUTTON_APPROACH_Z])
            press = np.array([bxy[0], bxy[1], BUTTON_PRESS_Z])
            return _make_plan(
                "contact: press button",
                p,
                [(above, -1.0, 5, 0.012), (press, -1.0, 6, 0.008), (above, -1.0, 6, 0.012)],
            )

        return None

    def before_query(self, o) -> list[str]:
        """Optional wrist-camera refinement right before handing off to pi0.5 for contact grasping."""
        ev = []
        if self.phase == "approach_cube" and not self.wrist_refined:
            p = np.asarray(o.p, dtype=float)
            if float(np.linalg.norm(p[:2] - self.cube_xy)) < 0.05 and p[2] < 0.20:
                if self._relocalize_cube(o, prefer_wrist=True):
                    self.wrist_refined = True
                    self._stage = self._build_stage()
                    ev.append(f"wrist-refined cube_xy={np.round(self.cube_xy, 3).tolist()}")
        return ev

    def update(self, o) -> list[str]:
        ev: list[str] = []
        self.phase_steps += 1
        p = np.asarray(o.p, dtype=float)
        finger = float(o.finger)
        cmd_g = float(o.cmd_gripper)

        if self.phase == "approach_cube":
            cxy = self.cube_xy + self.retry_offset
            xy_err = float(np.linalg.norm(p[:2] - cxy))
            z_err = abs(p[2] - APPROACH_Z)
            if (xy_err < 0.022 and z_err < 0.030) or (self.phase_steps >= 45 and xy_err < 0.035):
                if not self.wrist_refined and p[2] < 0.20:
                    if self._relocalize_cube(o, prefer_wrist=True):
                        self.wrist_refined = True
                        ev.append(f"wrist-refined cube_xy={np.round(self.cube_xy, 3).tolist()}")
                self._set_phase("grasp_cube", ev, f"xy_err={xy_err:.3f}")
            return ev

        if self.phase == "grasp_cube":
            # Measure grasp success vs empty close
            if cmd_g < 0 and 0.010 <= finger <= 0.028:
                self.grasp_hold_count += 1
                self.empty_close_count = 0
            elif cmd_g < 0 and finger < 0.008:
                self.empty_close_count += 1
                self.grasp_hold_count = 0
            else:
                self.grasp_hold_count = 0
                self.empty_close_count = 0

            if self.grasp_hold_count >= 4:
                self.retries.success("cube")
                self._set_phase("lift_cube", ev, f"grasped f={finger:.4f}")
                return ev

            if self.empty_close_count >= 6:
                app = tuple(np.round(self.retry_offset, 4).tolist())
                self.retries.fail("cube", approach=app, why="empty_close")
                self._set_phase("retry_retreat", ev, f"empty_close f={finger:.4f}")
                return ev

            if self.phase_steps >= 110:
                app = tuple(np.round(self.retry_offset, 4).tolist())
                self.retries.fail("cube", approach=app, why="hover_timeout")
                self._set_phase("retry_retreat", ev, "hover_timeout")
                return ev
            return ev

        if self.phase == "retry_retreat":
            if (p[2] >= 0.135 and finger > 0.030) or self.phase_steps >= 35:
                if self._relocalize_cube(o, prefer_wrist=False):
                    ev.append(f"relocalized cube_xy={np.round(self.cube_xy, 3).tolist()}")
                nxt = self.retries.next_approach("cube", RETRY_OFFSETS)
                self.retry_offset = np.asarray(nxt if nxt is not None else (0.0, 0.0), dtype=float)
                self.wrist_refined = False
                self._set_phase("approach_cube", ev, f"retry offset={self.retry_offset.tolist()}")
            return ev

        if self.phase == "lift_cube":
            if finger < 0.008:
                self.drop_count += 1
            else:
                self.drop_count = 0
            if self.drop_count >= 6:
                self.retries.fail("cube", why="dropped_during_lift")
                self._set_phase("retry_retreat", ev, "dropped during lift")
                return ev
            if p[2] >= LIFT_Z - 0.025 or self.phase_steps >= 30:
                self.swing_idx = 0
                self._set_phase("swing_0", ev, f"lifted z={p[2]:.3f}")
            return ev

        if self.phase.startswith("swing_"):
            if finger < 0.008:
                self.drop_count += 1
            else:
                self.drop_count = 0
            if self.drop_count >= 6:
                self.swing_idx = 0
                self.retries.fail("cube", why="dropped_during_swing")
                self._set_phase("retry_retreat", ev, "dropped during swing")
                return ev

            side, txy = self.swing_plan[self.swing_idx]
            xy_err = float(np.linalg.norm(p[:2] - txy))
            z_err = abs(p[2] - SWING_Z)
            if xy_err < 0.028 and z_err < 0.025:
                self.dwell_count += 1
            else:
                self.dwell_count = 0

            if self.dwell_count >= 2 or (self.phase_steps >= 80 and xy_err < 0.035):
                self.swing_idx += 1
                if self.swing_idx < len(self.swing_plan):
                    self._set_phase(f"swing_{self.swing_idx}", ev, f"reached {side}")
                else:
                    self._set_phase("putdown", ev, f"all {self.n_cycles} swings complete")
            return ev

        if self.phase == "putdown":
            if (finger > 0.032 and p[2] >= 0.125) or self.phase_steps >= 65:
                self._set_phase("press_button", ev, f"released f={finger:.4f} z={p[2]:.3f}")
            return ev

        if self.phase == "press_button":
            if p[2] < 0.045:
                self.button_dipped = True
            if (self.button_dipped and p[2] >= 0.125) or self.phase_steps >= 140:
                self._set_phase("done", ev, f"button pressed (dipped={self.button_dipped})")
            return ev

        if self.phase == "done":
            if self.phase_steps >= 45 and self.button_retry_idx + 1 < len(BUTTON_RETRY_OFFSETS):
                self.button_retry_idx += 1
                self._set_phase("press_button", ev, f"button retry #{self.button_retry_idx}")
            return ev

        return ev

    def ledger(self) -> dict:
        return {
            "phase": self.phase,
            "target_color": self.target_color,
            "n_cycles": self.n_cycles,
            "swing_idx": self.swing_idx,
            "swing_total": len(self.swing_plan),
            "cube_xy": np.round(self.cube_xy, 4).tolist(),
            "right_xy": np.round(self.right_xy, 4).tolist(),
            "left_xy": np.round(self.left_xy, 4).tolist(),
            "button_xy": np.round(self.button_xy, 4).tolist(),
            "retries": self.retries.summary(),
            "button_retry_idx": self.button_retry_idx,
        }


def build_plus(ctx) -> SwingXtimesField:
    """Compile SwingXtimes task field strictly from instruction + reset RGB-D (0 VLM calls)."""
    parsed = parse_instruction(ctx.instruction)
    r = ctx.reset
    fr = plus_geo.Frame(
        rgb=r["rgb"],
        depth=r["depth"],
        extrinsic=r["extrinsic"],
        K=r.get("intrinsics"),
        q=r.get("joints"),
        eef=r.get("eef"),
        finger=float(r["finger"]) if r.get("finger") is not None else 0.04,
        cam="front",
        step=0,
    )
    info = detect_scene_objects(fr, parsed["target_color"])
    missing = [k for k in ("cube_xy", "right_xy", "left_xy", "button_xy") if info.get(k) is None]
    if missing:
        raise RuntimeError(
            f"SwingXtimes perception missing {missing} for color={parsed['target_color']!r} "
            f"(cubes={info['n_cubes']}, targets={info['n_targets']}, buttons={info['n_buttons']})"
        )
    if getattr(ctx, "log", None):
        ctx.log(
            f"SwingXtimes compiled: color={parsed['target_color']} cycles={parsed['n_cycles']} "
            f"cube={np.round(info['cube_xy'], 3).tolist()} right={np.round(info['right_xy'], 3).tolist()} "
            f"left={np.round(info['left_xy'], 3).tolist()} btn={np.round(info['button_xy'], 3).tolist()} "
            f"distractors={len(info['distractors'])}"
        )
    return SwingXtimesField(ctx, parsed, info, front_K=r.get("intrinsics"))
