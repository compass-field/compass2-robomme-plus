"""Compass2 Tier 2 (v3) task field for PickXtimes.

Geometry-first + color-first perception via plus_geo, explicit episode-scoped cycle counter
and target memory, frozen pi0.5 contact grasping inside tight Workspace W_k with non-target
Bumps and RoboMME stage prompts, channel-potential / primitive transit-lift-place-retreat-button
stages, PremiseMonitor, FailureCounter retries, and frugal AnswerSheet fallback (0 VLM calls
on clean scenes).
"""
from __future__ import annotations

import re
from typing import Optional

import numpy as np

from field import Bump, Stage, Workspace
from tasks import evidence_check as ec
from tasks import plus_geo as pg
from tasks.answer_sheet import AnswerSheet
from tasks.plus_retry import FailureCounter, FallbackLadder
from tasks.premises import BROKEN, OK, UNKNOWN, Check, Premise, PremiseMonitor, Resolution
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="PickXtimes",
    build_plus="tasks.px_plus:build_plus",
    skill=None,
    opts={"max_model_calls": 4, "reserve_steps": 120},
)

# Front-camera oblique perspective offsets calibrated from train H5 demos (metres).
CUBE_XY_OFFSET = np.array([-0.0059, 0.0017], dtype=float)
BUTTON_XY_OFFSET = np.array([-0.0077, 0.0014], dtype=float)

WORD_TO_NUM = {
    "one": 1, "once": 1,
    "two": 2, "twice": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}

COLOR_WORDS = ("red", "green", "blue", "yellow", "orange", "purple", "cyan", "pink", "white", "black", "grey", "gray")
COLOR_ALIASES = {
    "gray": "grey",
    "violet": "purple",
    "magenta": "purple",
    "maroon": "red",
    "crimson": "red",
    "lime": "green",
    "navy": "blue",
    "teal": "cyan",
}
COLOR_TARGET_HUE = {
    "red": 0.0,
    "orange": 30.0,
    "yellow": 60.0,
    "green": 120.0,
    "cyan": 180.0,
    "blue": 240.0,
    "purple": 285.0,
    "pink": 330.0,
}


def _norm_color(name: str) -> str:
    n = (name or "").strip().lower()
    return COLOR_ALIASES.get(n, n)


def parse_instruction(instruction: str) -> tuple[str, int]:
    """Parse (target_color, target_count) from a PickXtimes task_goal string."""
    text = (instruction or "").lower()
    color = "red"
    m = re.search(
        r"(?:pick up|grasp|grab|take|move)\s+(?:the\s+)?(" + "|".join(COLOR_WORDS) + r")\s+(?:cube|block|object)",
        text,
    )
    if m:
        color = _norm_color(m.group(1))
    else:
        for cw in COLOR_WORDS:
            if re.search(rf"\b{cw}\b", text):
                color = _norm_color(cw)
                break

    count = 1
    m_rep = re.search(r"repeating\s+this\s+action\s+(\w+)\s+times?", text)
    if not m_rep:
        m_rep = re.search(
            r"\b(\d+|one|once|two|twice|three|four|five|six|seven|eight|nine|ten)\s+times?\b",
            text,
        )
    if m_rep:
        tok = m_rep.group(1)
        if tok.isdigit():
            count = max(1, int(tok))
        elif tok in WORD_TO_NUM:
            count = WORD_TO_NUM[tok]
    elif re.search(r"\btwice\b", text):
        count = 2
    elif re.search(r"\bonce\b", text):
        count = 1
    return color, count


def _hue_dist(h1: float, h2: float) -> float:
    d = abs(h1 - h2) % 360.0
    return min(d, 360.0 - d)


def _match_color_cube(cubes: list, target_color: str, near_xy: Optional[np.ndarray] = None):
    """Find the best cube matching target_color from detected cube GeoObjects."""
    tc = _norm_color(target_color)
    exact = [c for c in cubes if _norm_color(c.colour.get("name", "")) == tc]
    if exact:
        if near_xy is not None and len(exact) > 1:
            exact.sort(key=lambda c: float(np.linalg.norm(c.xy + CUBE_XY_OFFSET - near_xy)))
        elif len(exact) > 1:
            exact.sort(key=lambda c: -float(c.colour.get("s", 0.0)))
        return exact[0], True

    # Fallback: closest HSV hue among chromatic cubes
    if tc in COLOR_TARGET_HUE:
        th = COLOR_TARGET_HUE[tc]
        chrom = [c for c in cubes if not c.colour.get("achromatic", False)]
        if chrom:
            chrom.sort(key=lambda c: _hue_dist(float(c.colour.get("h", 0.0)), th))
            if _hue_dist(float(chrom[0].colour.get("h", 0.0)), th) <= 45.0:
                return chrom[0], False
    return None, False


def perceive_scene(o, target_color: str, near_cube_xy: Optional[np.ndarray] = None) -> dict:
    """Detect target pad, button, target cube, and distractor cubes from front RGB-D."""
    fr = pg.frame_from_obs(o, "front")
    sc = pg.detect(fr)

    # 1. Target pad: flat purple disc/square (top ~ 0.008 m, area ~ 49 cm^2)
    tgt_cands = [ob for ob in sc.objects if ob.top <= 0.018 and ob.area >= 0.0025]
    tgt_cands.sort(
        key=lambda ob: (
            0 if _norm_color(ob.colour.get("name", "")) in ("purple", "pink") else 1,
            abs(ob.area - 0.0049),
        )
    )
    target_obj = tgt_cands[0] if tgt_cands else None

    # 2. Button: grey raised pad (top ~ 0.033 m, area ~ 49 cm^2)
    btn_cands = [
        ob for ob in sc.objects
        if 0.020 <= ob.top <= 0.0375 and ob.area >= 0.0025 and ob is not target_obj
    ]
    btn_cands.sort(
        key=lambda ob: (
            0 if ob.colour.get("achromatic", False) else 1,
            abs(ob.area - 0.0049),
        )
    )
    button_obj = btn_cands[0] if btn_cands else None

    # 3. Cubes: top >= 0.035 m, area ~ 18.5 cm^2
    raw_cubes = [
        ob for ob in sc.objects
        if ob.top >= 0.035 and ob.area >= 0.0008 and ob is not target_obj and ob is not button_obj
    ]

    # If any cube blob is merged (area > 28 cm^2, e.g. two touching cubes), split with expected_area
    if any(ob.area > 0.0028 for ob in raw_cubes):
        drop_xy = []
        if button_obj is not None:
            drop_xy.append((button_obj.xy, 0.048))
        if target_obj is not None:
            drop_xy.append((target_obj.xy, 0.048))
        sc_split = pg.detect(fr, expected_area=0.0019, drop_xy=drop_xy)
        split_cubes = [ob for ob in sc_split.objects if ob.top >= 0.035 and ob.area >= 0.0008]
        if split_cubes:
            raw_cubes = split_cubes

    target_cube, exact_color = _match_color_cube(raw_cubes, target_color, near_xy=near_cube_xy)
    distractors = [ob for ob in raw_cubes if ob is not target_cube]

    return {
        "scene": sc,
        "target_obj": target_obj,
        "button_obj": button_obj,
        "target_cube": target_cube,
        "exact_color": exact_color,
        "cubes": raw_cubes,
        "distractors": distractors,
        "target_xy": None if target_obj is None else (target_obj.xy.copy()),
        "button_xy": None if button_obj is None else (button_obj.xy + BUTTON_XY_OFFSET),
        "cube_xy": None if target_cube is None else (target_cube.xy + CUBE_XY_OFFSET),
    }


def _lin_points(start: np.ndarray, goal: np.ndarray, max_step: float = 0.012, max_len: int = 5) -> np.ndarray:
    """Generate up to max_len linear Cartesian steps from start toward goal."""
    start = np.asarray(start, dtype=float)
    goal = np.asarray(goal, dtype=float)
    d = float(np.linalg.norm(goal - start))
    if d < 1e-4:
        return np.repeat(goal[None], 1, axis=0)
    n_total = max(1, int(np.ceil(d / max_step)))
    n = min(n_total, max_len)
    ts = np.arange(1, n + 1, dtype=float) / n_total
    return start[None] + ts[:, None] * (goal - start)[None]


class CubeStillPresent(Premise):
    """Premise: when gripper is clear and open, the target cube is near its expected xy."""

    name = "cube_still_present"
    cost = 0
    stale_after = None

    def __init__(self, field_ref, radius: float = 0.06):
        self.field = field_ref
        self.radius = radius
        self._last_step = -100

    def check(self, o, step):
        # Only check during pre_grasp when gripper is high and open (unoccluded view)
        if self.field.phase != "pre_grasp" or o.p[2] < 0.13 or o.finger < 0.030:
            return Check(UNKNOWN, "gripper busy or low")
        if step - self._last_step < 15:
            return Check(UNKNOWN, "throttled")
        self._last_step = step
        det = perceive_scene(o, self.field.target_color, near_cube_xy=self.field.cube_xy)
        cxy = det["cube_xy"]
        if cxy is None:
            return Check(UNKNOWN, "target cube not visible")
        dist = float(np.linalg.norm(cxy - self.field.cube_xy))
        if dist <= self.radius:
            return Check(OK, f"cube seen {dist*1000:.1f}mm from expected")
        return Check(BROKEN, f"cube shifted {dist*1000:.1f}mm to {cxy.round(3).tolist()}")

    def resolve(self, window):
        if not window.frames:
            return None
        _, o = window.frames[-1]
        det = perceive_scene(o, self.field.target_color, near_cube_xy=self.field.cube_xy)
        if det["cube_xy"] is not None:
            return Resolution(True, det["cube_xy"].tolist(), "evidence:relocalized_cube")
        return None

    def best_guess(self, window):
        return Resolution(True, self.field.cube_xy.tolist(), "best_guess:keep_cube_xy")


class PickXtimesField:
    """Staged potential-field controller for PickXtimes."""

    def __init__(
        self,
        ctx,
        target_color: str,
        target_count: int,
        cube_xy: np.ndarray,
        target_xy: np.ndarray,
        button_xy: np.ndarray,
        distractor_xys: list[np.ndarray],
        sheet: AnswerSheet,
        ladder: FallbackLadder,
    ):
        self.ctx = ctx
        self.log = ctx.log
        self.target_color = target_color
        self.target_count = int(target_count)
        self.cube_xy = np.asarray(cube_xy, dtype=float).copy()
        self.target_xy = np.asarray(target_xy, dtype=float).copy()
        self.button_xy = np.asarray(button_xy, dtype=float).copy()
        self.distractor_xys = [np.asarray(xy, dtype=float).copy() for xy in distractor_xys]
        self.sheet = sheet
        self.ladder = ladder

        self.completed = 0
        self.phase = "pre_grasp"
        self.phase_steps = 0
        self._changed = True

        # Measured contact / slip / retry counters
        self.hold_steps = 0
        self.empty_steps = 0
        self.slip_steps = 0
        self.grasp_retries = 0
        self.button_retries = 0
        self._need_relocalize = False
        self.fc = FailureCounter(reperceive_after=2, give_up_after=5, log=ctx.log)

        self.monitor = PremiseMonitor(
            [CubeStillPresent(self)],
            step_limit=ctx.step_limit,
            reserve=int(ctx.opts.get("reserve_steps", 120)),
            rebuild=self._rebuild,
            on_resolved=self._resolved,
            log=ctx.log,
            trace=ctx.trace,
        )
        self._stage = self._build_stage()

    # ---- premise resolution
    def _rebuild(self, window, info):
        if not window.frames:
            return None
        _, o = window.frames[-1]
        fr = pg.frame_from_obs(o, "front")
        sc = pg.detect(fr)
        if not sc.objects:
            return None
        ans = self.sheet.ask(
            f"Which numbered object is the {self.target_color} cube?",
            candidates=sc.objects,
            current=o.rgb,
            n_answers=1,
        )
        if ans.ok and ans.ids:
            by_id = {ob.id: ob for ob in sc.objects}
            ob = by_id.get(ans.ids[0])
            if ob is not None:
                return Resolution(True, (ob.xy + CUBE_XY_OFFSET).tolist(), "model:answer_sheet")
        return None

    def _resolved(self, name, r: Resolution):
        if name == "cube_still_present" and r.value is not None:
            self.cube_xy = np.asarray(r.value, dtype=float)
            self._stage = self._build_stage()
            self._changed = True

    # ---- geometry helpers
    def _non_target_bumps(self, include_button: bool = True) -> list[Bump]:
        bumps = []
        for idx, dxy in enumerate(self.distractor_xys):
            if np.linalg.norm(dxy - self.cube_xy) > 0.045:
                bumps.append(Bump(f"distractor_{idx}", np.array([dxy[0], dxy[1], 0.02]), np.array([0.036, 0.036, 0.05])))
        if include_button and np.linalg.norm(self.button_xy - self.cube_xy) > 0.055:
            bumps.append(Bump("button", np.array([self.button_xy[0], self.button_xy[1], 0.02]), np.array([0.042, 0.042, 0.045])))
        return bumps

    def _set_phase(self, phase: str) -> list[str]:
        old = self.phase
        self.phase = phase
        self.phase_steps = 0
        self.hold_steps = 0
        self.empty_steps = 0
        self.slip_steps = 0
        self._stage = self._build_stage()
        self._changed = True
        return [f"cycle {self.completed}/{self.target_count}: {old} -> {phase}"]

    def _build_stage(self) -> Stage:
        pick_prompt = f"pick up the {self.target_color} cube"
        place_prompt = f"place the {self.target_color} cube on the target"
        btn_prompt = "press the button to stop"
        cx, cy = float(self.cube_xy[0]), float(self.cube_xy[1])
        tx, ty = float(self.target_xy[0]), float(self.target_xy[1])
        bx, by = float(self.button_xy[0]), float(self.button_xy[1])

        if self.phase == "pre_grasp":
            g = np.array([cx, cy, 0.145])
            return Stage("pre_grasp", g, [0.02, 0.02, 0.025], Workspace(g, 0.01, -1.0),
                         self._non_target_bumps(True), prompt=pick_prompt, gripper=1.0, transit_z=0.16)
        if self.phase == "grasp":
            g = np.array([cx, cy, 0.020])
            # Tight policy workspace W_k around the target cube for frozen pi0.5 contact grasping
            return Stage("grasp", g, [0.02, 0.02, 0.025], Workspace(g, 0.055, 0.175, guard=0.5),
                         self._non_target_bumps(True), prompt=pick_prompt, gripper=1.0, transit_z=0.16)
        if self.phase == "lift":
            g = np.array([cx, cy, 0.165])
            return Stage("lift", g, [0.02, 0.02, 0.02], Workspace(g, 0.01, -1.0),
                         [], prompt=place_prompt, gripper=-1.0, transit_z=0.165)
        if self.phase == "transit_target":
            g = np.array([tx, ty, 0.165])
            return Stage("transit_target", g, [0.02, 0.02, 0.02], Workspace(g, 0.01, -1.0),
                         self._non_target_bumps(True), prompt=place_prompt, gripper=-1.0, transit_z=0.165)
        if self.phase == "descend_place":
            g = np.array([tx, ty, 0.020])
            return Stage("descend_place", g, [0.02, 0.02, 0.02], Workspace(g, 0.01, -1.0),
                         [], prompt=place_prompt, gripper=-1.0, transit_z=0.165)
        if self.phase == "release":
            g = np.array([tx, ty, 0.020])
            return Stage("release", g, [0.02, 0.02, 0.02], Workspace(g, 0.01, -1.0),
                         [], prompt=place_prompt, gripper=1.0, transit_z=0.165)
        if self.phase == "retreat_up":
            g = np.array([tx, ty, 0.160])
            return Stage("retreat_up", g, [0.02, 0.02, 0.02], Workspace(g, 0.01, -1.0),
                         [], prompt=pick_prompt if self.completed + 1 < self.target_count else btn_prompt,
                         gripper=1.0, transit_z=0.165)
        if self.phase == "approach_button":
            g = np.array([bx, by, 0.155])
            return Stage("approach_button", g, [0.02, 0.02, 0.02], Workspace(g, 0.01, -1.0),
                         [], prompt=btn_prompt, gripper=1.0, transit_z=0.165)
        if self.phase == "close_for_button":
            g = np.array([bx, by, 0.150])
            return Stage("close_for_button", g, [0.02, 0.02, 0.02], Workspace(g, 0.01, -1.0),
                         [], prompt=btn_prompt, gripper=-1.0, transit_z=0.165)
        if self.phase == "press_button":
            g = np.array([bx, by, 0.020])
            return Stage("press_button", g, [0.02, 0.02, 0.02], Workspace(g, 0.01, -1.0),
                         [], prompt=btn_prompt, gripper=-1.0, transit_z=0.165)
        if self.phase == "retreat_button":
            g = np.array([bx, by, 0.155])
            return Stage("retreat_button", g, [0.02, 0.02, 0.02], Workspace(g, 0.01, -1.0),
                         [], prompt=btn_prompt, gripper=-1.0, transit_z=0.165)
        # done / button policy fallback
        g = np.array([bx, by, 0.080])
        return Stage("done", g, [0.03, 0.03, 0.04], Workspace(g, 0.08, 0.18), [], prompt=btn_prompt, gripper=-1.0)

    def _relocalize_cube(self, o, prefer_near: Optional[np.ndarray] = None):
        det = perceive_scene(o, self.target_color, near_cube_xy=prefer_near)
        if det["cube_xy"] is not None:
            self.cube_xy = det["cube_xy"].copy()
            return True
        return False

    # ---- runtime interface
    def stage(self) -> Stage:
        return self._stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def gripper(self, o, cmd: float) -> float:
        # Lock gripper closed during transport / button press, open during transit/release
        if self.phase in ("lift", "transit_target", "descend_place", "close_for_button", "press_button", "retreat_button"):
            return -1.0
        if self.phase in ("pre_grasp", "release", "retreat_up", "approach_button"):
            return 1.0
        return cmd

    def forced_plan(self, o):
        p = np.asarray(o.p, dtype=float)
        g = self._stage.goal

        if self.phase == "pre_grasp":
            # Transit safely at high z first if far horizontally and currently low
            if p[2] < 0.125 and np.linalg.norm(p[:2] - g[:2]) > 0.03:
                up = np.array([p[0], p[1], 0.155])
                pts = _lin_points(p, up, max_step=0.014, max_len=5)
            else:
                pts = _lin_points(p, g, max_step=0.014, max_len=5)
            return {"name": "pre_grasp transit", "points": pts, "grippers": [1.0] * len(pts)}

        if self.phase == "grasp":
            # Alternate approaches on retries: even retries -> frozen pi0.5 inside W_k;
            # odd retries -> top-down contact grasp at re-perceived cube_xy.
            if self.grasp_retries % 2 == 0:
                return None
            # Fallback top-down grasp primitive after pi0.5 retry
            g_low = np.array([g[0], g[1], 0.018])
            if np.linalg.norm(p[:2] - g[:2]) > 0.010 and p[2] > 0.05:
                align = np.array([g[0], g[1], max(p[2], 0.11)])
                pts = _lin_points(p, align, max_step=0.012, max_len=5)
                return {"name": "contact: top-grasp align", "points": pts, "grippers": [1.0] * len(pts)}
            if p[2] > 0.022:
                pts = _lin_points(p, g_low, max_step=0.010, max_len=5)
                return {"name": "contact: top-grasp descend", "points": pts, "grippers": [1.0] * len(pts)}
            pts = np.repeat(g_low[None], 6, axis=0)
            return {"name": "contact: top-grasp closes the gripper", "points": pts, "grippers": [-1.0] * len(pts)}

        if self.phase == "lift":
            goal = np.array([p[0], p[1], 0.165])
            pts = _lin_points(p, goal, max_step=0.014, max_len=5)
            return {"name": "lift cube", "points": pts, "grippers": [-1.0] * len(pts)}

        if self.phase == "transit_target":
            pts = _lin_points(p, g, max_step=0.014, max_len=5)
            return {"name": "transit to target", "points": pts, "grippers": [-1.0] * len(pts)}

        if self.phase == "descend_place":
            pts = _lin_points(p, g, max_step=0.011, max_len=5)
            return {"name": "descend to target", "points": pts, "grippers": [-1.0] * len(pts)}

        if self.phase == "release":
            pts = np.repeat(g[None], 5, axis=0)
            return {"name": "release cube", "points": pts, "grippers": [1.0] * len(pts)}

        if self.phase == "retreat_up":
            pts = _lin_points(p, g, max_step=0.014, max_len=5)
            return {"name": "retreat up", "points": pts, "grippers": [1.0] * len(pts)}

        if self.phase == "approach_button":
            pts = _lin_points(p, g, max_step=0.014, max_len=5)
            return {"name": "approach button", "points": pts, "grippers": [1.0] * len(pts)}

        if self.phase == "close_for_button":
            pts = np.repeat(g[None], 5, axis=0)
            return {"name": "close gripper for button", "points": pts, "grippers": [-1.0] * len(pts)}

        if self.phase == "press_button":
            if p[2] > 0.024:
                pts = _lin_points(p, g, max_step=0.011, max_len=5)
            else:
                pts = np.repeat(g[None], 4, axis=0)
            return {"name": "press button", "points": pts, "grippers": [-1.0] * len(pts)}

        if self.phase == "retreat_button":
            pts = _lin_points(p, g, max_step=0.014, max_len=5)
            return {"name": "retreat from button", "points": pts, "grippers": [-1.0] * len(pts)}

        return None

    def update(self, o) -> list[str]:
        self.phase_steps += 1
        self.monitor.update(o, o.step)
        p = np.asarray(o.p, dtype=float)
        g = self._stage.goal

        if self.phase == "pre_grasp":
            if self._need_relocalize and p[2] >= 0.135 and o.finger >= 0.030:
                self._need_relocalize = False
                old_xy = self.cube_xy.copy()
                if self._relocalize_cube(o, prefer_near=old_xy):
                    shift = float(np.linalg.norm(self.cube_xy - old_xy))
                    if shift > 0.008:
                        self._stage = self._build_stage()
                        self._changed = True
                        return [f"relocalized {self.target_color} cube shifted {shift*1000:.1f}mm -> {self.cube_xy.round(3).tolist()}"]
            if np.linalg.norm(p - g) < 0.022 and o.finger >= 0.030 and not self.monitor.hold:
                return self._set_phase("grasp")
            if self.phase_steps >= 45:
                return self._set_phase("grasp")
            return []

        if self.phase == "grasp":
            holding = (o.cmd_gripper < 0) and (0.008 <= o.finger <= 0.029)
            if holding and p[2] < 0.085:
                self.hold_steps += 1
            else:
                self.hold_steps = 0

            if self.hold_steps >= 4:
                self.grasp_retries = 0
                self._need_relocalize = False
                return self._set_phase("lift")

            empty_closed = (o.cmd_gripper < 0) and (o.finger < 0.006)
            if empty_closed:
                self.empty_steps += 1
            else:
                self.empty_steps = 0

            timeout = 45 if self.grasp_retries % 2 == 0 else 40
            if self.empty_steps >= 8 or self.phase_steps >= timeout:
                why = "empty_close" if self.empty_steps >= 8 else "grasp_timeout"
                self.fc.fail(f"cycle_{self.completed}", approach=f"grasp_r{self.grasp_retries}", why=why)
                self.grasp_retries += 1
                self._need_relocalize = True
                ev = [f"grasp retry {self.grasp_retries} ({why})"]
                ev.extend(self._set_phase("pre_grasp"))
                return ev
            return []

        if self.phase in ("lift", "transit_target"):
            if o.finger < 0.006:
                self.slip_steps += 1
            else:
                self.slip_steps = 0
            if self.slip_steps >= 5:
                self.fc.fail(f"cycle_{self.completed}", approach=self.phase, why="cube_slipped")
                self.grasp_retries += 1
                self._need_relocalize = True
                ev = [f"cube slipped during {self.phase} (finger={o.finger:.4f})"]
                ev.extend(self._set_phase("pre_grasp"))
                return ev

            if self.phase == "lift":
                if p[2] >= 0.155 or self.phase_steps >= 28:
                    return self._set_phase("transit_target")
                return []
            else:
                if np.linalg.norm(p[:2] - self.target_xy) < 0.015 and p[2] >= 0.145:
                    return self._set_phase("descend_place")
                if self.phase_steps >= 45:
                    return self._set_phase("descend_place")
                return []

        if self.phase == "descend_place":
            if p[2] <= 0.025 or self.phase_steps >= 26:
                return self._set_phase("release")
            return []

        if self.phase == "release":
            if o.finger >= 0.034 or self.phase_steps >= 10:
                return self._set_phase("retreat_up")
            return []

        if self.phase == "retreat_up":
            if p[2] >= 0.150 or self.phase_steps >= 25:
                self.completed += 1
                ev = [f"completed pick-place {self.completed}/{self.target_count}"]
                if self.completed < self.target_count:
                    # Re-localize target cube on the target pad now that gripper is high & clear
                    if not self._relocalize_cube(o, prefer_near=self.target_xy):
                        self.cube_xy = self.target_xy.copy()
                    self.grasp_retries = 0
                    ev.extend(self._set_phase("pre_grasp"))
                else:
                    ev.extend(self._set_phase("approach_button"))
                return ev
            return []

        if self.phase == "approach_button":
            if np.linalg.norm(p[:2] - self.button_xy) < 0.014 and p[2] >= 0.140:
                return self._set_phase("close_for_button")
            if self.phase_steps >= 45:
                return self._set_phase("close_for_button")
            return []

        if self.phase == "close_for_button":
            if o.finger < 0.005 or self.phase_steps >= 10:
                return self._set_phase("press_button")
            return []

        if self.phase == "press_button":
            if (p[2] <= 0.025 and self.phase_steps >= 16) or self.phase_steps >= 28:
                return self._set_phase("retreat_button")
            return []

        if self.phase == "retreat_button":
            if p[2] >= 0.148 or self.phase_steps >= 25:
                return self._set_phase("done")
            return []

        if self.phase == "done":
            # If episode did not terminate after pressing the button, retry with small offset
            if self.phase_steps >= 12 and self.button_retries < 4:
                offsets = [
                    np.array([-0.008, 0.0]),
                    np.array([0.008, 0.0]),
                    np.array([0.0, -0.008]),
                    np.array([0.0, 0.008]),
                ]
                self.button_xy = self.button_xy + offsets[self.button_retries]
                self.button_retries += 1
                ev = [f"button not triggered, retry {self.button_retries} at {self.button_xy.round(3).tolist()}"]
                ev.extend(self._set_phase("approach_button"))
                return ev
            return []

        return []

    def ledger(self) -> dict:
        return {
            "stage": self.stage().name,
            "completed": self.completed,
            "target_count": self.target_count,
            "target_color": self.target_color,
            "grasp_retries": self.grasp_retries,
            "button_retries": self.button_retries,
            "premises": self.monitor.ledger(),
            "failures": self.fc.summary(),
            "ladder": self.ladder.counts(),
            "answer_sheet": self.sheet.stats(),
        }


def build_plus(ctx) -> PickXtimesField:
    """Build PickXtimesField from the first execution observation (0 VLM calls on clean scenes)."""
    target_color, target_count = parse_instruction(ctx.instruction)
    o0 = ctx.episode.obs
    det = perceive_scene(o0, target_color)

    sheet = AnswerSheet(
        max_calls=min(2, ctx.max_calls),
        max_seconds=180,
        timeout=90,
        cache_dir=ctx.out / "looks",
        log=ctx.log,
    )
    ladder = FallbackLadder(log=ctx.log)

    sc = det["scene"]
    by_id = {ob.id: ob for ob in sc.objects}

    # Evidence check for target cube
    cube_ev = ec.Evidence(
        det["cube_xy"],
        ec.count_plausible(1 if det["cube_xy"] is not None else 0, expected=1, what="target_cube"),
        (det["exact_color"] or det["cube_xy"] is not None, [] if det["cube_xy"] is not None else [f"{target_color} cube not found"]),
    )

    def _ask_cube():
        ans = sheet.ask(
            f"Which numbered object is the {target_color} cube?",
            candidates=sc.objects,
            current=o0.rgb,
            n_answers=1,
        )
        if ans.ok and ans.ids and ans.ids[0] in by_id:
            return ans.__class__(True, [by_id[ans.ids[0]].xy + CUBE_XY_OFFSET], ans.confidence, ans.reason)
        return ans

    cube_dec = ladder.decide(
        "target_cube",
        needs_memory=False,
        evidence=cube_ev,
        ask=_ask_cube,
    )
    cube_xy = cube_dec.value
    if isinstance(cube_xy, list) and len(cube_xy) == 1:
        cube_xy = cube_xy[0]

    # Evidence check for button
    btn_ev = ec.Evidence(
        det["button_xy"],
        ec.count_plausible(1 if det["button_xy"] is not None else 0, expected=1, what="button"),
    )

    def _ask_btn():
        ans = sheet.ask(
            "Which numbered object is the grey stop button?",
            candidates=sc.objects,
            current=o0.rgb,
            n_answers=1,
        )
        if ans.ok and ans.ids and ans.ids[0] in by_id:
            return ans.__class__(True, [by_id[ans.ids[0]].xy + BUTTON_XY_OFFSET], ans.confidence, ans.reason)
        return ans

    btn_dec = ladder.decide("button", needs_memory=False, evidence=btn_ev, ask=_ask_btn)
    button_xy = btn_dec.value
    if isinstance(button_xy, list) and len(button_xy) == 1:
        button_xy = button_xy[0]

    target_xy = det["target_xy"]
    if cube_xy is None or target_xy is None or button_xy is None:
        raise RuntimeError(
            f"PickXtimes perception incomplete: cube={cube_xy} target={target_xy} button={button_xy}"
        )

    distractor_xys = [ob.xy + CUBE_XY_OFFSET for ob in det["distractors"]]
    ctx.log(
        f"PickXtimes build_plus: color={target_color} count={target_count} "
        f"cube={np.round(cube_xy, 3).tolist()} target={np.round(target_xy, 3).tolist()} "
        f"button={np.round(button_xy, 3).tolist()} distractors={len(distractor_xys)} "
        f"vlm_calls={sheet.stats()['calls']}"
    )
    return PickXtimesField(
        ctx=ctx,
        target_color=target_color,
        target_count=target_count,
        cube_xy=cube_xy,
        target_xy=target_xy,
        button_xy=button_xy,
        distractor_xys=distractor_xys,
        sheet=sheet,
        ladder=ladder,
    )
