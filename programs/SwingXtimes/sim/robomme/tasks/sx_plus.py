"""Compass2 Tier-2 (v3) task field for RoboMME SwingXtimes.

Geometry-first + color-first perception from front RGB-D, explicit episode-scoped swing counter,
frozen pi0.5 contact grasping inside tight Workspace W_k with non-target Bumps, channel-potential
transit/lift/swing/putdown/button-press stages, PremiseMonitor, FailureCounter retries, and frugal
AnswerSheet fallback (0 VLM calls on clean scenes).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from field import Bump, Stage, Workspace, correction_path
from tasks.answer_sheet import AnswerSheet
from tasks.evidence_check import all_ok, count_plausible
from tasks.plus_geo import Frame, backproject, detect, frame_from_obs, robot_mask
from tasks.plus_retry import FailureCounter
from tasks.premises import BROKEN, OK, UNKNOWN, Check, Premise, PremiseMonitor, Resolution
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="SwingXtimes",
    build_plus="tasks.sx_plus:build_plus",
    robot="gripper",
    skill=None,
    opts={"max_model_calls": 4},
)

WORD_TO_NUM = {
    "once": 1, "one": 1, "1": 1,
    "twice": 2, "two": 2, "2": 2,
    "three": 3, "3": 3,
    "four": 4, "4": 4,
    "five": 5, "5": 5,
    "six": 6, "6": 6,
    "seven": 7, "7": 7,
    "eight": 8, "8": 8,
    "nine": 9, "9": 9,
}


@dataclass
class SxInstruction:
    color: str
    first_side: str   # "right" or "left"
    second_side: str  # "left" or "right"
    n_cycles: int


def parse_sx_instruction(instruction: str) -> SxInstruction:
    text = (instruction or "").lower()
    m_col = re.search(r"\b(red|green|blue)\s+cube\b", text)
    color = m_col.group(1) if m_col else "red"

    i_right = text.find("right-side")
    i_left = text.find("left-side")
    if i_left != -1 and (i_right == -1 or i_left < i_right):
        first_side, second_side = "left", "right"
    else:
        first_side, second_side = "right", "left"

    n_cycles = 1
    m_rep = re.search(
        r"repeating[^,]*?\b(once|twice|one|two|three|four|five|six|seven|eight|nine|\d+)\s*time",
        text,
    )
    if not m_rep:
        m_rep = re.search(r"\b(once|twice|one|two|three|four|five|six|seven|eight|nine|\d+)\s+times?\b", text)
    if m_rep:
        tok = m_rep.group(1)
        n_cycles = WORD_TO_NUM.get(tok, int(tok) if tok.isdigit() else 1)

    return SxInstruction(color=color, first_side=first_side, second_side=second_side, n_cycles=max(1, n_cycles))


def color_mask_rgb(rgb: np.ndarray, color: str) -> np.ndarray:
    r = rgb[..., 0].astype(np.float32)
    g = rgb[..., 1].astype(np.float32)
    b = rgb[..., 2].astype(np.float32)
    if color == "red":
        return (r > 95) & (r - np.maximum(g, b) > 45)
    if color == "green":
        return (g > 95) & (g - np.maximum(r, b) > 45)
    if color == "blue":
        return (b > 95) & (b - np.maximum(r, g) > 45)
    return np.zeros(rgb.shape[:2], dtype=bool)


def _refined_top_xy(world: np.ndarray, h: np.ndarray, mask: np.ndarray, top_thresh: float) -> np.ndarray | None:
    if mask is None or not np.any(mask):
        return None
    pts = world[mask]
    hs = h[mask]
    fin = np.all(np.isfinite(pts), axis=-1)
    pts, hs = pts[fin], hs[fin]
    if len(pts) == 0:
        return None
    top_pts = pts[hs >= top_thresh]
    use = top_pts if len(top_pts) >= 8 else pts
    return np.median(use[:, :2], axis=0).astype(float)


def detect_cube_xy(fr: Frame, color: str, plane=(0.0, 0.0, 0.0)) -> tuple[np.ndarray | None, float]:
    """Locate a colored cube by direct 3D backprojection (immune to touching multi-color cubes)."""
    if fr.rgb is None or fr.depth is None or fr.extrinsic is None:
        return None, 0.0
    world = backproject(fr.depth, fr.extrinsic, fr.K)
    fin = np.all(np.isfinite(world), axis=-1)
    rmask = (
        robot_mask(world, fr.q[:7], fr.eef, fr.finger, 0.015)
        if fr.q is not None and len(np.asarray(fr.q).ravel()) >= 7
        else np.zeros(fr.depth.shape[:2], dtype=bool)
    )
    a, b, c = plane
    h = world[..., 2] - (a * world[..., 0] + b * world[..., 1] + c)
    cm = color_mask_rgb(fr.rgb, color) & fin & ~rmask & (h > 0.012) & (h < 0.068)
    if int(cm.sum()) < 8:
        return None, 0.0
    lab, n = ndimage.label(cm)
    sizes = ndimage.sum(cm, lab, range(1, n + 1))
    best = int(np.argmax(sizes)) + 1
    pm = lab == best
    xy = _refined_top_xy(world, h, pm, top_thresh=0.030)
    top = float(np.quantile(h[pm], 0.95)) if xy is not None else 0.0
    return xy, top


def detect_sx_scene(fr: Frame, target_color: str) -> dict:
    """Detect target cube, distractor cubes, button, and right/left targets from one front RGB-D frame."""
    sc = detect(fr)
    world = backproject(fr.depth, fr.extrinsic, fr.K)
    a, b, c = sc.plane
    h = world[..., 2] - (a * world[..., 0] + b * world[..., 1] + c)

    # Button: achromatic, height ~0.033 m, area >= 20 cm^2
    btn_objs = [o for o in sc.objects if o.colour.get("achromatic") and 0.022 <= o.top <= 0.039 and o.area >= 0.0020]
    btn_objs.sort(key=lambda o: abs(o.top - 0.033) - 2.0 * o.area)
    button_xy = None
    if btn_objs:
        bo = btn_objs[0]
        pm = (sc.labels == bo.id) if sc.labels is not None else None
        ref_xy = _refined_top_xy(world, h, pm, top_thresh=0.024)
        button_xy = ref_xy if ref_xy is not None else np.asarray(bo.xy, dtype=float)

    # Targets: achromatic, flat disc height ~0.008 m, area >= 10 cm^2
    tgt_objs = [o for o in sc.objects if o.colour.get("achromatic") and 0.003 <= o.top <= 0.019 and o.area >= 0.0010]
    tgt_objs.sort(key=lambda o: -o.area)
    target_xys = []
    for to in tgt_objs:
        pm = (sc.labels == to.id) if sc.labels is not None else None
        ref_xy = _refined_top_xy(world, h, pm, top_thresh=0.004)
        xy = ref_xy if ref_xy is not None else np.asarray(to.xy, dtype=float)
        if all(np.linalg.norm(xy - ex) > 0.10 for ex in target_xys):
            target_xys.append(xy)
        if len(target_xys) == 2:
            break

    right_xy, left_xy = None, None
    if len(target_xys) == 2:
        # Robot faces +x from base (-0.615, 0, 0): y < 0 is right-side, y > 0 is left-side
        target_xys.sort(key=lambda p: p[1])
        right_xy, left_xy = target_xys[0], target_xys[1]

    cube_xy, cube_top = detect_cube_xy(fr, target_color, sc.plane)
    distractors = {}
    for col in ("red", "green", "blue"):
        if col == target_color:
            continue
        dxy, _ = detect_cube_xy(fr, col, sc.plane)
        if dxy is not None:
            distractors[col] = dxy

    return {
        "scene": sc,
        "plane": sc.plane,
        "cube_xy": cube_xy,
        "cube_top": cube_top,
        "button_xy": button_xy,
        "right_xy": right_xy,
        "left_xy": left_xy,
        "distractors": distractors,
        "n_buttons": len(btn_objs),
        "n_targets": len(target_xys),
    }


def _make_linear_points(start: np.ndarray, goal: np.ndarray, max_step: float = 0.012, hold: int = 0) -> np.ndarray:
    start = np.asarray(start, dtype=float)
    goal = np.asarray(goal, dtype=float)
    dist = float(np.linalg.norm(goal - start))
    n = max(1, int(np.ceil(dist / max_step)))
    pts = [start + (goal - start) * (k / n) for k in range(1, n + 1)]
    for _ in range(hold):
        pts.append(goal.copy())
    return np.asarray(pts, dtype=float)


class CubeStillAtStart(Premise):
    """Before grasping, verify the target cube is still near its detected XY."""

    name = "cube_still_at_start"
    cost = 0
    stale_after = None

    def __init__(self, field_ref: "SwingXtimesField"):
        self.f = field_ref

    def check(self, o, step: int) -> Check:
        if self.f.phase not in ("approach_cube", "grasp_cube"):
            return Check(OK)
        if step % 4 != 0:
            return Check(OK)
        fr = frame_from_obs(o, "front")
        xy, _ = detect_cube_xy(fr, self.f.parsed.color, self.f.plane)
        if xy is None:
            return Check(UNKNOWN, "cube temporarily occluded")
        err = float(np.linalg.norm(xy - self.f.cube_xy))
        if err > 0.035:
            return Check(BROKEN, f"cube shifted {err * 1000:.1f}mm to {np.round(xy, 3).tolist()}", {"xy": xy.tolist()})
        return Check(OK)

    def resolve(self, window) -> Resolution | None:
        if not window.frames:
            return None
        _, obs = window.frames[-1]
        fr = frame_from_obs(obs, "front")
        xy, _ = detect_cube_xy(fr, self.f.parsed.color, self.f.plane)
        if xy is not None:
            return Resolution(True, xy.tolist(), "evidence:redetect_cube")
        return None

    def best_guess(self, window) -> Resolution:
        return Resolution(True, self.f.cube_xy.tolist(), "best_guess:keep")


class SwingXtimesField:
    """Task field for SwingXtimes."""

    def __init__(self, ctx, parsed: SxInstruction, det: dict, vlm_calls_used: int = 0):
        self.ctx = ctx
        self.log = ctx.log
        self.parsed = parsed
        self.plane = det["plane"]
        self.cube_xy = np.asarray(det["cube_xy"], dtype=float)
        self.button_xy = np.asarray(det["button_xy"], dtype=float)
        self.right_xy = np.asarray(det["right_xy"], dtype=float)
        self.left_xy = np.asarray(det["left_xy"], dtype=float)
        self.distractors = {k: np.asarray(v, dtype=float) for k, v in det["distractors"].items()}
        self.vlm_calls_used = vlm_calls_used

        first_xy = self.right_xy if parsed.first_side == "right" else self.left_xy
        second_xy = self.left_xy if parsed.second_side == "left" else self.right_xy
        self.swing_waypoints: list[tuple[str, np.ndarray]] = []
        for c in range(parsed.n_cycles):
            self.swing_waypoints.append((f"swing_{c + 1}_{parsed.first_side}", first_xy.copy()))
            self.swing_waypoints.append((f"swing_{c + 1}_{parsed.second_side}", second_xy.copy()))
        self.place_xy = second_xy.copy()

        self.phase = "approach_cube"
        self.swing_idx = 0
        self.phase_step = 0
        self.grasp_hold_steps = 0
        self.empty_close_steps = 0
        self.lost_cube_steps = 0
        self.button_press_attempts = 0
        self._changed = True
        self._stage = self._build_stage()

        self.retry = FailureCounter(reperceive_after=2, give_up_after=4, log=ctx.log)
        self.monitor = PremiseMonitor(
            [CubeStillAtStart(self)],
            step_limit=ctx.step_limit,
            reserve=180,
            quiet=4,
            quiet_max=20,
            on_resolved=self._on_resolved,
            log=ctx.log,
            trace=ctx.trace,
        )

    def _on_resolved(self, name: str, r: Resolution):
        if name == "cube_still_at_start" and r.value is not None:
            self.cube_xy = np.asarray(r.value, dtype=float)[:2]
            self._stage = self._build_stage()
            self._changed = True

    def _non_target_bumps(self, include_button: bool = True) -> list[Bump]:
        bumps = []
        for col, xy in self.distractors.items():
            bumps.append(Bump(f"cube_{col}", np.array([xy[0], xy[1], 0.025]), np.array([0.042, 0.042, 0.055])))
        if include_button:
            bumps.append(Bump("button", np.array([self.button_xy[0], self.button_xy[1], 0.025]), np.array([0.055, 0.055, 0.055])))
        return bumps

    def _set_phase(self, new_phase: str):
        self.phase = new_phase
        self.phase_step = 0
        self.grasp_hold_steps = 0
        self.empty_close_steps = 0
        self.lost_cube_steps = 0
        self._stage = self._build_stage()
        self._changed = True

    def _build_stage(self) -> Stage:
        if self.phase == "approach_cube":
            g = np.array([self.cube_xy[0], self.cube_xy[1], 0.140])
            return Stage(
                "approach_cube", g, [0.015, 0.015, 0.020],
                Workspace(g, 0.015, 0.25), self._non_target_bumps(),
                prompt=f"pick up the {self.parsed.color} cube", gripper=1.0, transit_z=0.18,
            )
        if self.phase == "grasp_cube":
            g = np.array([self.cube_xy[0], self.cube_xy[1], 0.022])
            return Stage(
                "grasp_cube", g, [0.015, 0.015, 0.020],
                Workspace(np.array([self.cube_xy[0], self.cube_xy[1], 0.04]), 0.042, 0.175, guard=0.15),
                self._non_target_bumps(),
                prompt=self.ctx.instruction, gripper=1.0, transit_z=0.18,
            )
        if self.phase == "reperceive_cube":
            g = np.array([-0.06, 0.0, 0.44])
            return Stage(
                "reperceive_cube", g, [0.02, 0.02, 0.02],
                Workspace(g, 0.02, 0.55), [],
                prompt=f"pick up the {self.parsed.color} cube", gripper=1.0,
            )
        if self.phase == "field_grasp":
            g = np.array([self.cube_xy[0], self.cube_xy[1], 0.020])
            return Stage(
                "field_grasp", g, [0.012, 0.012, 0.015],
                Workspace(g, 0.010, 0.18), [],
                prompt=f"pick up the {self.parsed.color} cube", gripper=1.0,
            )
        if self.phase == "lift_cube":
            g = np.array([self.cube_xy[0], self.cube_xy[1], 0.135])
            return Stage(
                "lift_cube", g, [0.015, 0.015, 0.020],
                Workspace(g, 0.015, 0.25), [],
                prompt=self.ctx.instruction, gripper=-1.0,
            )
        if self.phase == "swing":
            name, xy = self.swing_waypoints[min(self.swing_idx, len(self.swing_waypoints) - 1)]
            g = np.array([xy[0], xy[1], 0.100])
            return Stage(
                name, g, [0.015, 0.015, 0.015],
                Workspace(g, 0.015, 0.25), [],
                prompt=self.ctx.instruction, gripper=-1.0,
            )
        if self.phase == "putdown":
            g = np.array([self.place_xy[0], self.place_xy[1], 0.062])
            return Stage(
                "putdown", g, [0.015, 0.015, 0.015],
                Workspace(g, 0.015, 0.25), [],
                prompt=self.ctx.instruction, gripper=1.0,
            )
        if self.phase == "press_button":
            g = np.array([self.button_xy[0], self.button_xy[1], 0.150])
            return Stage(
                "press_button", g, [0.015, 0.015, 0.015],
                Workspace(g, 0.015, 0.25), [],
                prompt="press the button to stop", gripper=-1.0,
            )
        g = np.array([self.button_xy[0], self.button_xy[1], 0.150])
        return Stage(
            "done", g, [0.02, 0.02, 0.02],
            Workspace(g, 0.05, 0.25), [],
            prompt="press the button to stop", gripper=-1.0,
        )

    # ---- runtime interface
    def stage(self) -> Stage:
        return self._stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def gripper(self, o, cmd: float) -> float:
        if self.phase in ("lift_cube", "swing"):
            return -1.0
        if self.phase in ("approach_cube", "reperceive_cube"):
            return 1.0
        return cmd

    def forced_plan(self, o):
        p = np.asarray(o.p, dtype=float)
        if self.phase == "approach_cube":
            # Move cleanly to pre-grasp pose above the target cube
            g = np.array([self.cube_xy[0], self.cube_xy[1], 0.140])
            pts = []
            if p[2] < 0.130 and np.linalg.norm(p[:2] - g[:2]) > 0.04:
                p_up = np.array([p[0], p[1], 0.160])
                pts.append(_make_linear_points(p, p_up, max_step=0.014))
                p = p_up
            pts.append(_make_linear_points(p, g, max_step=0.014, hold=2))
            all_pts = np.vstack(pts)
            return {"name": "approach_cube", "points": all_pts, "grippers": [1.0] * len(all_pts)}

        if self.phase == "grasp_cube":
            # Frozen pi0.5 executes contact grasping inside tight W_k
            return None

        if self.phase == "reperceive_cube":
            # Lift arm clear of the workspace so front camera has an unoccluded view of the entire table
            p_clear = np.array([-0.06, 0.0, 0.44])
            pts = _make_linear_points(p, p_clear, max_step=0.020, hold=3)
            return {"name": "reperceive_cube", "points": pts, "grippers": [1.0] * len(pts)}

        if self.phase == "field_grasp":
            # Deterministic fallback contact grasp after repeated pi0.5 misses
            p_pre = np.array([self.cube_xy[0], self.cube_xy[1], 0.130])
            p_low = np.array([self.cube_xy[0], self.cube_xy[1], 0.019])
            pts = []
            if p[2] < 0.115 and np.linalg.norm(p[:2] - p_pre[:2]) > 0.03:
                p_up = np.array([p[0], p[1], 0.150])
                pts.append(_make_linear_points(p, p_up, max_step=0.015))
                p = p_up
            seg1 = _make_linear_points(p, p_pre, max_step=0.015)
            seg2 = _make_linear_points(p_pre, p_low, max_step=0.010, hold=2)
            seg3 = np.repeat(p_low[None], 14, axis=0)
            pts.extend([seg1, seg2, seg3])
            all_pts = np.vstack(pts)
            n_open = len(all_pts) - len(seg3)
            grips = [1.0] * n_open + [-1.0] * len(seg3)
            return {"name": "field_grasp_contact", "points": all_pts, "grippers": grips}

        if self.phase == "lift_cube":
            g = np.array([p[0], p[1], 0.135])
            pts = _make_linear_points(p, g, max_step=0.012, hold=3)
            return {"name": "lift_cube", "points": pts, "grippers": [-1.0] * len(pts)}

        if self.phase == "swing":
            name, xy = self.swing_waypoints[self.swing_idx]
            g = np.array([xy[0], xy[1], 0.100])
            pts = _make_linear_points(p, g, max_step=0.013, hold=4)
            return {"name": name, "points": pts, "grippers": [-1.0] * len(pts)}

        if self.phase == "putdown":
            p_low = np.array([self.place_xy[0], self.place_xy[1], 0.062])
            p_up = np.array([self.place_xy[0], self.place_xy[1], 0.150])
            seg1 = _make_linear_points(p, p_low, max_step=0.010, hold=2)
            seg2 = np.repeat(p_low[None], 10, axis=0)
            seg3 = _make_linear_points(p_low, p_up, max_step=0.012, hold=2)
            all_pts = np.vstack([seg1, seg2, seg3])
            grips = [-1.0] * len(seg1) + [1.0] * (len(seg2) + len(seg3))
            return {"name": "putdown_release", "points": all_pts, "grippers": grips}

        if self.phase == "press_button":
            z_press = 0.022 if self.button_press_attempts == 0 else 0.017
            p_top = np.array([self.button_xy[0], self.button_xy[1], 0.150])
            p_dn = np.array([self.button_xy[0], self.button_xy[1], z_press])
            seg1 = _make_linear_points(p, p_top, max_step=0.014, hold=2)
            seg2 = np.repeat(p_top[None], 12, axis=0)  # close fingers before pressing
            seg3 = _make_linear_points(p_top, p_dn, max_step=0.010, hold=6)
            seg4 = _make_linear_points(p_dn, p_top, max_step=0.012, hold=4)
            all_pts = np.vstack([seg1, seg2, seg3, seg4])
            grips = [1.0] * len(seg1) + [-1.0] * (len(seg2) + len(seg3) + len(seg4))
            return {"name": "press_button_contact", "points": all_pts, "grippers": grips}

        if self.phase == "done":
            p_top = np.array([self.button_xy[0], self.button_xy[1], 0.150])
            pts = np.repeat(p_top[None], 10, axis=0)
            return {"name": "done_hold", "points": pts, "grippers": [-1.0] * len(pts)}

        return None

    def _redetect_cube(self, o) -> bool:
        fr = frame_from_obs(o, "front")
        xy, _ = detect_cube_xy(fr, self.parsed.color, self.plane)
        if xy is not None:
            self.cube_xy = xy
            return True
        return False

    def update(self, o) -> list[str]:
        ev = []
        self.phase_step += 1
        self.monitor.update(o, o.step)
        p = np.asarray(o.p, dtype=float)

        if self.phase == "approach_cube":
            g = np.array([self.cube_xy[0], self.cube_xy[1], 0.140])
            if np.linalg.norm(p - g) < 0.022 and not self.monitor.hold:
                self._set_phase("grasp_cube")
                ev.append("approach_cube -> grasp_cube")
            return ev

        if self.phase == "grasp_cube":
            # Confirmed grasp: gripper commanded closed, finger width matches cube (~18mm), low height
            if o.cmd_gripper < 0 and 0.010 <= o.finger <= 0.032 and p[2] < 0.075:
                self.grasp_hold_steps += 1
                self.empty_close_steps = 0
                if self.grasp_hold_steps >= 4:
                    self.retry.success("grasp")
                    self._set_phase("lift_cube")
                    ev.append(f"grasp confirmed (finger={o.finger:.4f}) -> lift_cube")
                    return ev
            else:
                self.grasp_hold_steps = 0

            if o.cmd_gripper < 0 and o.finger < 0.007:
                self.empty_close_steps += 1
            else:
                self.empty_close_steps = 0

            if self.empty_close_steps >= 10 or self.phase_step >= 110:
                why = "empty_close" if self.empty_close_steps >= 10 else "grasp_timeout"
                act = self.retry.fail("grasp", approach=f"pi05_{self.retry.count('grasp')}", why=why)
                self._set_phase("reperceive_cube")
                ev.append(f"grasp_cube ({why}, {act}) -> reperceive_cube")
            return ev

        if self.phase == "reperceive_cube":
            if p[2] >= 0.40 or self.phase_step >= 35:
                found = self._redetect_cube(o)
                nxt = "field_grasp" if self.retry.count("grasp") >= 2 else "approach_cube"
                self._set_phase(nxt)
                ev.append(f"reperceive_cube (found={found}, xy={np.round(self.cube_xy, 3).tolist()}) -> {nxt}")
            return ev

        if self.phase == "field_grasp":
            if o.cmd_gripper < 0 and 0.010 <= o.finger <= 0.032 and p[2] < 0.055:
                self.grasp_hold_steps += 1
                self.empty_close_steps = 0
                if self.grasp_hold_steps >= 5:
                    self._set_phase("lift_cube")
                    ev.append(f"field_grasp confirmed (finger={o.finger:.4f}) -> lift_cube")
                    return ev
            else:
                self.grasp_hold_steps = 0
            if o.cmd_gripper < 0 and o.finger < 0.007:
                self.empty_close_steps += 1
            else:
                self.empty_close_steps = 0
            if self.empty_close_steps >= 6 or self.phase_step >= 65:
                self.retry.fail("grasp", approach=f"field_{self.retry.count('grasp')}", why="field_empty_close")
                self._set_phase("reperceive_cube")
                ev.append("field_grasp missed -> reperceive_cube")
            return ev

        if self.phase == "lift_cube":
            if p[2] >= 0.115:
                if o.finger < 0.008:
                    self.retry.fail("lift", why="slipped_on_lift")
                    self._set_phase("reperceive_cube")
                    ev.append(f"cube slipped on lift (finger={o.finger:.4f}) -> reperceive_cube")
                else:
                    self._set_phase("swing")
                    ev.append(f"lift_cube done -> {self.swing_waypoints[self.swing_idx][0]}")
            return ev

        if self.phase == "swing":
            if o.finger < 0.008:
                self.lost_cube_steps += 1
                if self.lost_cube_steps >= 6:
                    self.retry.fail("grasp", why="dropped_mid_swing")
                    self._set_phase("reperceive_cube")
                    ev.append(f"cube dropped mid-swing (idx={self.swing_idx}) -> reperceive_cube")
                    return ev
            else:
                self.lost_cube_steps = 0

            name, xy = self.swing_waypoints[self.swing_idx]
            g = np.array([xy[0], xy[1], 0.100])
            if np.linalg.norm(p - g) < 0.020 and self.phase_step >= 6:
                self.swing_idx += 1
                if self.swing_idx >= len(self.swing_waypoints):
                    self._set_phase("putdown")
                    ev.append(f"{name} reached -> putdown")
                else:
                    self._set_phase("swing")
                    ev.append(f"{name} reached -> {self.swing_waypoints[self.swing_idx][0]}")
            return ev

        if self.phase == "putdown":
            if p[2] >= 0.135 and o.finger > 0.032 and self.phase_step >= 18:
                self._set_phase("press_button")
                ev.append("putdown done -> press_button")
            return ev

        if self.phase == "press_button":
            p_top = np.array([self.button_xy[0], self.button_xy[1], 0.150])
            if self.phase_step >= 30 and np.linalg.norm(p - p_top) < 0.020 and o.finger < 0.010:
                self.button_press_attempts += 1
                self._set_phase("done")
                ev.append(f"press_button attempt {self.button_press_attempts} finished -> done")
            return ev

        if self.phase == "done":
            if self.phase_step >= 25 and self.button_press_attempts < 2:
                self._set_phase("press_button")
                ev.append("done timeout -> retry press_button deeper")
            return ev

        return ev

    def ledger(self) -> dict:
        return {
            "phase": self.phase,
            "swing_idx": self.swing_idx,
            "n_swings": len(self.swing_waypoints),
            "color": self.parsed.color,
            "vlm_calls": self.vlm_calls_used,
            "retry": self.retry.summary(),
            "premises": self.monitor.ledger(),
        }


def build_plus(ctx) -> SwingXtimesField:
    parsed = parse_sx_instruction(ctx.instruction)
    r = ctx.reset
    fr = Frame(
        rgb=r["rgb"],
        depth=r["depth"],
        extrinsic=r["extrinsic"],
        K=r.get("intrinsics"),
        q=r.get("joints"),
        eef=r.get("eef"),
        finger=r["finger"] if r.get("finger") is not None else 0.04,
        cam="front",
        step=0,
    )
    det = detect_sx_scene(fr, parsed.color)
    ok, reasons = all_ok(
        (det["cube_xy"] is not None, [] if det["cube_xy"] is not None else [f"{parsed.color} cube not detected"]),
        (det["button_xy"] is not None, [] if det["button_xy"] is not None else ["button not detected"]),
        count_plausible(det["n_targets"], expected=2, what="targets"),
    )
    vlm_calls = 0
    if not ok:
        ctx.log(f"sx_plus: evidence uncertain ({reasons}); invoking frugal AnswerSheet fallback")
        sheet = AnswerSheet(max_calls=2, log=ctx.log)
        objs = det["scene"].objects
        if det["cube_xy"] is None and objs:
            ans = sheet.ask(
                f"Which numbered object is the {parsed.color} cube?",
                candidates=objs, current=r["rgb"], n_answers=1,
            )
            vlm_calls += 1
            if ans.ok and ans.ids:
                o = det["scene"].by_id(ans.ids[0])
                if o is not None:
                    det["cube_xy"] = np.asarray(o.xy, dtype=float)
        if det["button_xy"] is None and objs:
            ans = sheet.ask(
                "Which numbered object is the round grey stop button?",
                candidates=objs, current=r["rgb"], n_answers=1,
            )
            vlm_calls += 1
            if ans.ok and ans.ids:
                o = det["scene"].by_id(ans.ids[0])
                if o is not None:
                    det["button_xy"] = np.asarray(o.xy, dtype=float)
        if (det["right_xy"] is None or det["left_xy"] is None) and objs:
            ans = sheet.ask(
                "Which two numbered flat grey discs are the right-side and left-side targets?",
                candidates=objs, current=r["rgb"], n_answers=2,
            )
            vlm_calls += 1
            if ans.ok and len(ans.ids) >= 2:
                pts = [np.asarray(det["scene"].by_id(i).xy, dtype=float) for i in ans.ids[:2] if det["scene"].by_id(i)]
                if len(pts) == 2:
                    pts.sort(key=lambda p: p[1])
                    det["right_xy"], det["left_xy"] = pts[0], pts[1]

    if det["cube_xy"] is None or det["button_xy"] is None or det["right_xy"] is None or det["left_xy"] is None:
        raise RuntimeError(f"SwingXtimes perception incomplete after fallback: {reasons}")

    ctx.log(
        f"sx_plus: color={parsed.color} cycles={parsed.n_cycles} ({parsed.first_side}->{parsed.second_side}) "
        f"cube={np.round(det['cube_xy'], 3).tolist()} right={np.round(det['right_xy'], 3).tolist()} "
        f"left={np.round(det['left_xy'], 3).tolist()} btn={np.round(det['button_xy'], 3).tolist()} vlm_calls={vlm_calls}"
    )
    return SwingXtimesField(ctx, parsed, det, vlm_calls_used=vlm_calls)
