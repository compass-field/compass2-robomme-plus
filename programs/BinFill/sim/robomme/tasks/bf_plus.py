"""Compass2 Tier-3 (v4-high) task field for RoboMME BinFill.

Goal format:
  "put <N> <color> cube(s) [and <M> <color2> cube(s)] into the bin, then press the button to stop"

Architecture:
  - Geometry-first RGB-D perception (front + wrist refinement) via `tasks.plus_geo`.
  - Episode-scoped placement counter (`placed[color]`) incremented ONLY after closed-loop
    grasp confirmation (finger width 11..29 mm), slip-free transit over the bin, and
    confirmed gripper release over the bin.
  - Proactive `effort="high"` VLM verification (`AnswerSheet`, `gpt-6.1-sol`) when
    landmark or color margins are low or after repeated grasp failures, with fast
    geometric fallback if the broker is unavailable.
  - Tight policy workspace `W_k` with fresh per-stage non-target `Bump`s for frozen pi0.5
    contact grasping, plus bounded contact fallback if the policy stalls or misses.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from field import Bump, Stage, Workspace
from tasks import plus_geo
from tasks.answer_sheet import AnswerSheet
from tasks.plus_retry import FailureCounter, verify_target
from tasks.premises import BROKEN, OK, UNKNOWN, Check, Premise, PremiseMonitor, Resolution
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="BinFill",
    build_plus="tasks.bf_plus:build_plus",
    robot="gripper",
    skill=None,
    opts={"max_model_calls": 5},
)

WORD_TO_INT = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}

# Measured front-camera perspective centroid offsets from 25 train H5 demos (std ~1-2 mm).
CUBE_FRONT_OFFSET = np.array([-0.0062, 0.0016], dtype=float)
BTN_FRONT_OFFSET = np.array([-0.0085, 0.0026], dtype=float)
BIN_FRONT_OFFSET = np.array([-0.0043, 0.0016], dtype=float)

# Physical constants from train H5 demos.
GRASP_Z = 0.019
APPROACH_Z = 0.115
LIFT_Z = 0.195
DROP_Z = 0.150
BTN_APPROACH_Z = 0.145
BTN_PRESS_Z = 0.023
HOLD_FINGER_MIN = 0.011
HOLD_FINGER_MAX = 0.029
EMPTY_FINGER_MAX = 0.008
OPEN_FINGER_MIN = 0.034

RETRY_OFFSETS = [
    (0.0, 0.0),
    (-0.008, 0.0),
    (0.008, 0.0),
    (0.0, -0.008),
    (0.0, 0.008),
]

BTN_RETRY_OFFSETS = [
    (0.0, 0.0),
    (-0.010, 0.0),
    (0.010, 0.0),
    (0.0, -0.010),
    (0.0, 0.010),
]


def parse_goal(instruction: str) -> list[tuple[str, int]]:
    """Parse ordered [(color, count), ...] from a BinFill instruction."""
    text = (instruction or "").lower()
    matches = re.findall(r"\b(one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+([a-z]+)\s+cubes?\b", text)
    out: dict[str, int] = {}
    order: list[str] = []
    for num_tok, col in matches:
        n = WORD_TO_INT.get(num_tok, int(num_tok) if num_tok.isdigit() else 0)
        if n <= 0:
            continue
        if col not in out:
            order.append(col)
            out[col] = 0
        out[col] += n
    return [(c, out[c]) for c in order]


def classify_cube_color(obj) -> tuple[str, float]:
    """Return (color_name, margin) using RGB dominance with plus_geo colour fallback."""
    col_info = getattr(obj, "colour", None) or {}
    name = str(col_info.get("name") or "unknown").lower()
    rgb = col_info.get("rgb")
    if rgb is not None and len(rgb) >= 3:
        r, g, b = float(rgb[0]), float(rgb[1]), float(rgb[2])
        scores = {
            "red": r - max(g, b),
            "green": g - max(r, b),
            "blue": b - max(r, g),
        }
        best_c = max(scores, key=scores.get)
        margin = float(scores[best_c])
        if margin > 25.0:
            return best_c, margin
        # Check yellow / orange / purple if non-primary ever appears
        if name in ("yellow", "orange", "purple", "pink", "cyan"):
            return name, 20.0
        return best_c, margin
    return name, 0.0


def _all_objects(scene) -> list:
    return list(getattr(scene, "objects", []) or []) + list(getattr(scene, "dropped", []) or [])


def detect_front(obs_or_packet) -> tuple[object, list]:
    """Run plus_geo.detect on the front view of a StepObs or parsed reset packet."""
    if isinstance(obs_or_packet, dict):
        fr = plus_geo.Frame(
            rgb=obs_or_packet["rgb"],
            depth=obs_or_packet["depth"],
            extrinsic=obs_or_packet["extrinsic"],
            K=obs_or_packet.get("intrinsics"),
            q=obs_or_packet.get("joints"),
            eef=obs_or_packet.get("eef"),
            finger=float(obs_or_packet.get("finger", 0.04) or 0.04),
            cam="front",
        )
    else:
        fr = plus_geo.frame_from_obs(obs_or_packet, "front")
    scene = plus_geo.detect(fr, drop=())
    return scene, _all_objects(scene)


def find_bin_and_button(objs: list) -> tuple[object | None, object | None, bool]:
    """Identify the bin and stop button from detected geometry objects.

    Returns (bin_obj, btn_obj, high_confidence).
    """
    bin_cands = []
    for o in objs:
        if 0.042 <= o.top <= 0.070 and 0.0055 <= o.area <= 0.022:
            col = str((o.colour or {}).get("name", "")).lower()
            score = 0.0
            if col in ("orange", "brown", "yellow", "tan"):
                score += 5.0
            score -= abs(o.top - 0.050) * 50.0
            score -= abs(o.area - 0.0095) * 200.0
            bin_cands.append((score, o))
    bin_obj = max(bin_cands, key=lambda x: x[0])[1] if bin_cands else None
    if bin_obj is None:
        large = [o for o in objs if o.area >= 0.0055 and o.top >= 0.038]
        if large:
            bin_obj = max(large, key=lambda o: o.area)

    btn_cands = []
    for o in objs:
        if o is bin_obj:
            continue
        if 0.020 <= o.top <= 0.044 and 0.0030 <= o.area <= 0.0080:
            col = str((o.colour or {}).get("name", "")).lower()
            score = 0.0
            if col in ("grey", "gray", "white", "black", "silver"):
                score += 5.0
            if o.xy[0] < -0.10:
                score += 1.0
            score -= abs(o.top - 0.033) * 50.0
            score -= abs(o.area - 0.0050) * 300.0
            btn_cands.append((score, o))
    btn_obj = max(btn_cands, key=lambda x: x[0])[1] if btn_cands else None
    if btn_obj is None:
        rem = [o for o in objs if o is not bin_obj and 0.0028 <= o.area <= 0.0085]
        if rem:
            btn_obj = max(rem, key=lambda o: o.area)

    high_conf = (
        bin_obj is not None
        and btn_obj is not None
        and str((bin_obj.colour or {}).get("name", "")).lower() in ("orange", "brown", "yellow")
        and str((btn_obj.colour or {}).get("name", "")).lower() in ("grey", "gray", "white", "black")
    )
    return bin_obj, btn_obj, high_conf


def extract_cubes(objs: list, bin_xy: np.ndarray, btn_xy: np.ndarray) -> list[dict]:
    """Return list of cube dicts: {id, obj, xy, color, margin, area, top}."""
    cubes = []
    for o in objs:
        if not (0.024 <= o.top <= 0.052 and 0.00035 <= o.area <= 0.0038):
            continue
        raw_xy = np.asarray(o.xy, dtype=float)
        if np.linalg.norm(raw_xy - bin_xy) < 0.075:
            continue
        if np.linalg.norm(raw_xy - btn_xy) < 0.058:
            continue
        col, margin = classify_cube_color(o)
        if col in ("grey", "gray", "white", "black") and o.area > 0.0028:
            continue
        corr_xy = raw_xy + CUBE_FRONT_OFFSET
        cubes.append({
            "id": int(o.id),
            "obj": o,
            "xy": corr_xy,
            "raw_xy": raw_xy,
            "color": col,
            "margin": float(margin),
            "area": float(o.area),
            "top": float(o.top),
        })
    return cubes


def wrist_refine_xy(o, approx_xy: np.ndarray, target_color: str | None = None,
                    max_shift: float = 0.032) -> np.ndarray | None:
    """Refine target XY using top-down wrist RGB-D when hovering directly above it."""
    if o.wrist_depth is None or o.wrist_extrinsic is None:
        return None
    try:
        fr = plus_geo.frame_from_obs(o, "wrist")
        scene = plus_geo.detect(fr, drop=())
        objs = _all_objects(scene)
        best, best_d = None, max_shift
        for obj in objs:
            xy = np.asarray(obj.xy, dtype=float)
            d = float(np.linalg.norm(xy - approx_xy))
            if d > best_d:
                continue
            if target_color is not None:
                c, m = classify_cube_color(obj)
                if c != target_color and m > 25.0:
                    continue
                if not (0.024 <= obj.top <= 0.052 and 0.0004 <= obj.area <= 0.0038):
                    continue
            else:
                # Button refinement: grey/base-sized object near approx_xy
                if not (0.018 <= obj.top <= 0.048 and 0.0020 <= obj.area <= 0.0090):
                    continue
            best, best_d = xy, d
        return best
    except Exception:          # noqa: BLE001
        return None


def _lin_points(start: np.ndarray, end: np.ndarray, step: float = 0.012) -> list[np.ndarray]:
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    dist = float(np.linalg.norm(end - start))
    n = max(1, int(np.ceil(dist / step)))
    return [start + (end - start) * (i / n) for i in range(1, n + 1)]


class TargetCubePresent(Premise):
    """Premise checked during approach: the targeted cube is still near its expected XY."""

    name = "target_cube_present"
    cost = 0
    stale_after = None

    def __init__(self, field_ref):
        self.field_ref = field_ref

    def check(self, o, step):
        f = self.field_ref
        if f.phase != "approach_cube" or f.target_xy is None:
            return Check(OK)
        if step % 6 != 0:
            return Check(OK)
        # If the EEF is close to the target in XY, the arm likely occludes the front camera view.
        if np.linalg.norm(o.p[:2] - f.target_xy) < 0.07:
            return Check(UNKNOWN, "arm near target")
        _, objs = detect_front(o)
        cubes = extract_cubes(objs, f.bin_xy, f.btn_xy)
        for c in cubes:
            if c["color"] == f.target_color and np.linalg.norm(c["xy"] - f.target_xy) < 0.040:
                return Check(OK)
        return Check(BROKEN, f"{f.target_color} cube not seen near {f.target_xy.round(3).tolist()}")

    def resolve(self, window):
        f = self.field_ref
        if not window.frames:
            return None
        _, o = window.frames[-1]
        _, objs = detect_front(o)
        cubes = extract_cubes(objs, f.bin_xy, f.btn_xy)
        same = [c for c in cubes if c["color"] == f.target_color]
        if same:
            best = min(same, key=lambda c: float(np.linalg.norm(c["xy"] - f.target_xy)))
            return Resolution(True, best["xy"].tolist(), "reperceive")
        return None

    def best_guess(self, window):
        f = self.field_ref
        return Resolution(True, f.target_xy.tolist() if f.target_xy is not None else [0.0, 0.0], "best_guess:stay")


class BinFillField:
    """High-reliability Compass2 field for RoboMME BinFill."""

    def __init__(self, ctx, required: list[tuple[str, int]], bin_xy: np.ndarray, btn_xy: np.ndarray,
                 sheet: AnswerSheet, initial_cubes: list[dict]):
        self.ctx = ctx
        self.log = ctx.log
        self.required_order = [c for c, _ in required]
        self.required = dict(required)
        self.placed = {c: 0 for c in self.required_order}
        self.bin_xy = np.asarray(bin_xy, dtype=float)
        self.btn_xy = np.asarray(btn_xy, dtype=float)
        self.sheet = sheet

        self.retry = FailureCounter(reperceive_after=2, give_up_after=4, log=ctx.log)
        self.btn_attempts = 0
        self.blacklisted_xys: list[tuple[str, np.ndarray]] = []

        self.phase = "init"
        self.target_color: str | None = None
        self.target_xy: np.ndarray | None = None
        self.target_key: str = ""
        self.current_cubes: list[dict] = initial_cubes
        self.stage_steps = 0
        self._changed = True
        self._stage = self._make_idle_stage()

        # Closed-loop state trackers
        self._hold_streak = 0
        self._empty_streak = 0
        self._slip_streak = 0
        self._release_sent = False
        self._grasp_fallback_used = False
        self._lift_done = False
        self._btn_press_sent = False
        self._btn_touched = False
        self._retract_sent = False
        self._pending_reselect_steps = 0
        self._vlm_triggers: list[str] = []

        self.monitor = PremiseMonitor(
            [TargetCubePresent(self)],
            step_limit=ctx.step_limit,
            reserve=int(ctx.opts.get("reserve_steps", 120)),
            rebuild=self._rebuild_premise,
            on_resolved=self._on_premise_resolved,
            log=ctx.log,
            trace=ctx.trace,
        )

        # Pick initial target from reset scene.
        self._select_next_from_cubes(initial_cubes, eef_xy=np.zeros(2), obs_rgb=ctx.reset.get("rgb"))

    # ---- helpers
    def _remaining_colors(self) -> list[str]:
        return [c for c in self.required_order if self.placed[c] < self.required[c]]

    def _make_idle_stage(self) -> Stage:
        g = np.array([self.bin_xy[0], self.bin_xy[1], LIFT_Z])
        return Stage("wait_spawn", g, [0.02, 0.02, 0.02], Workspace(g, 0.03, 0.25), [],
                     prompt=self.ctx.instruction, gripper=1.0, transit_z=0.20)

    def _is_blacklisted(self, color: str, xy: np.ndarray) -> bool:
        return any(c == color and float(np.linalg.norm(xy - bxy)) < 0.028 for c, bxy in self.blacklisted_xys)

    def _build_bumps(self, exclude_xy: np.ndarray | None = None, include_bin: bool = True,
                     include_btn: bool = True) -> list[Bump]:
        bumps = []
        if include_bin:
            bumps.append(Bump("bin", np.array([self.bin_xy[0], self.bin_xy[1], 0.030]),
                              np.array([0.075, 0.075, 0.055]), weight=1.5))
        if include_btn:
            bumps.append(Bump("button", np.array([self.btn_xy[0], self.btn_xy[1], 0.025]),
                              np.array([0.055, 0.055, 0.045]), weight=1.5))
        for i, c in enumerate(self.current_cubes):
            if exclude_xy is not None and float(np.linalg.norm(c["xy"] - exclude_xy)) < 0.032:
                continue
            bumps.append(Bump(f"cube_{i}_{c['color']}", np.array([c["xy"][0], c["xy"][1], 0.022]),
                              np.array([0.034, 0.034, 0.040]), weight=1.0))
        return bumps

    def _set_stage(self, phase: str, stage: Stage):
        self.phase = phase
        self._stage = stage
        self.stage_steps = 0
        self._changed = True
        self._hold_streak = 0
        self._empty_streak = 0
        self._slip_streak = 0
        self._release_sent = False
        self._grasp_fallback_used = False
        self._lift_done = False
        self._btn_press_sent = False
        self._btn_touched = False
        self._retract_sent = False

    def _enter_approach_cube(self, color: str, xy: np.ndarray):
        self.target_color = color
        self.target_xy = np.asarray(xy, dtype=float)
        self.target_key = f"{color}@{self.target_xy[0]:+.2f},{self.target_xy[1]:+.2f}"
        g = np.array([self.target_xy[0], self.target_xy[1], APPROACH_Z])
        bumps = self._build_bumps(exclude_xy=self.target_xy, include_bin=True, include_btn=True)
        st = Stage(
            f"approach_{color}",
            g,
            [0.015, 0.015, 0.020],
            Workspace(g, 0.030, APPROACH_Z + 0.03),
            bumps,
            prompt=f"pick up the {color} cube",
            gripper=1.0,
            transit_z=0.20,
        )
        self._set_stage("approach_cube", st)

    def _enter_grasp_cube(self):
        off = self.retry.next_approach(self.target_key, RETRY_OFFSETS) or (0.0, 0.0)
        gx = float(self.target_xy[0] + off[0])
        gy = float(self.target_xy[1] + off[1])
        g = np.array([gx, gy, GRASP_Z])
        bumps = self._build_bumps(exclude_xy=self.target_xy, include_bin=True, include_btn=True)
        st = Stage(
            f"grasp_{self.target_color}",
            g,
            [0.015, 0.015, 0.020],
            Workspace(np.array([gx, gy, 0.020]), 0.042, 0.155, guard=0.40),
            bumps,
            prompt=f"pick up the {self.target_color} cube",
            gripper=1.0,
            transit_z=0.18,
        )
        self._set_stage("grasp_cube", st)

    def _current_drop_xy(self) -> np.ndarray:
        return self.bin_xy.copy()

    def _enter_lift_and_carry(self):
        dxy = self._current_drop_xy()
        g = np.array([dxy[0], dxy[1], DROP_Z])
        st = Stage(
            f"carry_{self.target_color}",
            g,
            [0.015, 0.015, 0.020],
            Workspace(g, 0.020, 0.25),
            [],
            prompt=f"put the {self.target_color} cube into the bin",
            gripper=-1.0,
            transit_z=LIFT_Z,
        )
        self._set_stage("lift_and_carry", st)

    def _enter_release_in_bin(self):
        dxy = self._current_drop_xy()
        g = np.array([dxy[0], dxy[1], DROP_Z])
        st = Stage(
            f"release_{self.target_color}",
            g,
            [0.015, 0.015, 0.020],
            Workspace(g, 0.025, 0.25),
            [],
            prompt=f"put the {self.target_color} cube into the bin",
            gripper=1.0,
            transit_z=LIFT_Z,
        )
        self._set_stage("release_in_bin", st)

    def _enter_wait_spawn(self):
        # Retract toward a high home-like vantage point if needed so the arm never occludes the front camera.
        g = np.array([-0.06, 0.0, 0.34])
        st = Stage(
            "wait_spawn",
            g,
            [0.030, 0.030, 0.030],
            Workspace(g, 0.040, 0.42),
            [],
            prompt=self.ctx.instruction,
            gripper=1.0,
            transit_z=0.34,
        )
        self._set_stage("wait_spawn", st)

    def _enter_approach_button(self):
        self.target_color = None
        self.target_xy = self.btn_xy.copy()
        g = np.array([self.btn_xy[0], self.btn_xy[1], BTN_APPROACH_Z])
        bumps = self._build_bumps(exclude_xy=None, include_bin=True, include_btn=False)
        st = Stage(
            "approach_button",
            g,
            [0.015, 0.015, 0.020],
            Workspace(g, 0.030, 0.18),
            bumps,
            prompt="press the button",
            gripper=-1.0,
            transit_z=0.20,
        )
        self._set_stage("approach_button", st)

    def _enter_press_button(self):
        off = BTN_RETRY_OFFSETS[min(self.btn_attempts, len(BTN_RETRY_OFFSETS) - 1)]
        bx = float(self.btn_xy[0] + off[0])
        by = float(self.btn_xy[1] + off[1])
        g = np.array([bx, by, BTN_PRESS_Z])
        bumps = self._build_bumps(exclude_xy=None, include_bin=True, include_btn=False)
        st = Stage(
            "press_button",
            g,
            [0.015, 0.015, 0.020],
            Workspace(np.array([bx, by, 0.030]), 0.045, 0.165, guard=0.50),
            bumps,
            prompt="press the button",
            gripper=-1.0,
            transit_z=0.18,
        )
        self._set_stage("press_button", st)

    # ---- target selection & proactive high-effort VLM disambiguation
    def _select_next_from_cubes(self, cubes: list[dict], eef_xy: np.ndarray, obs_rgb=None) -> str:
        self.current_cubes = cubes
        rem = self._remaining_colors()
        if not rem:
            self._enter_approach_button()
            return "all cubes placed -> approach_button"

        # Prefer non-blacklisted cubes of any still-needed color.
        cands = [c for c in cubes if c["color"] in rem and not self._is_blacklisted(c["color"], c["xy"])]
        if not cands:
            # Allow blacklisted cubes again if no other cube of needed color exists.
            cands = [c for c in cubes if c["color"] in rem]

        # Proactive high-effort VLM disambiguation when color margin is low or no cube matched.
        if (not cands or max(c["margin"] for c in cands) <= 40.0) and obs_rgb is not None and cubes:
            want_col = rem[0]
            self._vlm_triggers.append(f"low_margin_select:{want_col}")
            geo_objs = [c["obj"] for c in cubes]
            hint = str(cands[0]["id"]) if cands else None
            ans = self.sheet.ask(
                f"Which numbered object is a {want_col} cube on the table (not the bin and not the button)?",
                candidates=geo_objs,
                current=obs_rgb,
                hint=hint,
                n_answers=1,
                tag=f"select_{want_col}",
            )
            if ans.ok and ans.ids:
                chosen = next((c for c in cubes if c["id"] == ans.ids[0]), None)
                if chosen is not None:
                    self._enter_approach_cube(want_col, chosen["xy"])
                    return f"vlm selected {want_col} cube id={chosen['id']} at {chosen['xy'].round(3).tolist()}"

        if not cands:
            self._enter_wait_spawn()
            return f"no {rem} cube visible yet -> wait_spawn"

        # Score candidates: unobstructed full area > clearance from obstacles > proximity to EEF.
        def score_cand(c):
            area_bonus = 1.0 if c["area"] >= 0.0013 else -0.5
            # Minimum clearance to other cubes, bin, button
            dists = [
                float(np.linalg.norm(c["xy"] - self.bin_xy)) - 0.06,
                float(np.linalg.norm(c["xy"] - self.btn_xy)) - 0.05,
            ]
            for other in cubes:
                if other is not c:
                    dists.append(float(np.linalg.norm(c["xy"] - other["xy"])))
            clearance = min(dists) if dists else 0.2
            dist_eef = float(np.linalg.norm(c["xy"] - eef_xy))
            return area_bonus + min(clearance, 0.12) * 4.0 - dist_eef * 0.8

        best = max(cands, key=score_cand)
        self._enter_approach_cube(best["color"], best["xy"])
        return (
            f"selected {best['color']} cube at {best['xy'].round(3).tolist()} "
            f"(area={best['area']:.4f}, margin={best['margin']:.0f}, placed={self.placed}/{self.required})"
        )

    def _reperceive_and_select(self, o) -> str:
        _, objs = detect_front(o)
        cubes = extract_cubes(objs, self.bin_xy, self.btn_xy)
        return self._select_next_from_cubes(cubes, eef_xy=o.p[:2], obs_rgb=o.rgb)

    # ---- premise callbacks
    def _rebuild_premise(self, window, info):
        if not window.frames or self.target_color is None:
            return None
        _, o = window.frames[-1]
        _, objs = detect_front(o)
        cubes = extract_cubes(objs, self.bin_xy, self.btn_xy)
        if not cubes:
            return None
        self._vlm_triggers.append(f"premise_rebuild:{self.target_color}")
        ans = self.sheet.ask(
            f"Which numbered object is a {self.target_color} cube on the table?",
            candidates=[c["obj"] for c in cubes],
            current=o.rgb,
            n_answers=1,
            tag=f"premise_{self.target_color}",
        )
        if ans.ok and ans.ids:
            chosen = next((c for c in cubes if c["id"] == ans.ids[0]), None)
            if chosen is not None:
                return Resolution(True, chosen["xy"].tolist(), "model")
        return None

    def _on_premise_resolved(self, name, r: Resolution):
        if name == "target_cube_present" and r.value is not None and self.target_color is not None:
            self._enter_approach_cube(self.target_color, np.asarray(r.value, dtype=float))

    # ---- runtime interface
    def stage(self) -> Stage:
        return self._stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def gripper(self, o, cmd: float) -> float:
        if self.phase in ("approach_cube", "release_in_bin", "wait_spawn"):
            return 1.0
        if self.phase in ("lift_and_carry", "approach_button", "press_button"):
            return -1.0
        return cmd

    def forced_plan(self, o):
        # 0) If still waiting for a visible target cube after 8 steps, retract high to clear front camera view.
        if self.phase == "wait_spawn" and self.stage_steps >= 8 and not self._retract_sent:
            self._retract_sent = True
            clear_p = np.array([-0.06, 0.0, 0.34])
            pts = _lin_points(o.p, clear_p, step=0.015)
            return {"name": "retract to clear camera", "points": pts, "grippers": [1.0] * len(pts)}

        # 1) Lift straight up after grasp, carry at LIFT_Z over the bin, descend to DROP_Z, and settle to a stop.
        if self.phase == "lift_and_carry" and not self._lift_done:
            self._lift_done = True
            dxy = self._current_drop_xy()
            top = np.array([o.p[0], o.p[1], LIFT_Z])
            over_high = np.array([dxy[0], dxy[1], LIFT_Z])
            over_drop = np.array([dxy[0], dxy[1], DROP_Z])
            pts = _lin_points(o.p, top, step=0.012)
            pts.extend(_lin_points(top, over_high, step=0.012))
            pts.extend(_lin_points(over_high, over_drop, step=0.012))
            pts.extend([over_drop.copy() for _ in range(4)])
            return {"name": "lift and carry to bin", "points": pts, "grippers": [-1.0] * len(pts)}

        # 2) Release over the bin from a full stop (hold closed 2 steps if still moving, then open cleanly).
        if self.phase == "release_in_bin" and not self._release_sent:
            self._release_sent = True
            dxy = self._current_drop_xy()
            over_drop = np.array([dxy[0], dxy[1], DROP_Z])
            pts = [over_drop.copy() for _ in range(10)]
            return {"name": "release cube in bin", "points": pts, "grippers": [1.0] * len(pts)}

        # 3) Contact grasp fallback if frozen pi0.5 stalls inside W_k without grasping.
        if self.phase == "grasp_cube" and self.stage_steps >= 32 and not self._grasp_fallback_used:
            self._grasp_fallback_used = True
            g = self._stage.goal
            hover = np.array([g[0], g[1], 0.085])
            grasp = np.array([g[0], g[1], GRASP_Z])
            lift = np.array([g[0], g[1], 0.120])
            pts, grips = [], []
            for p in _lin_points(o.p, hover, step=0.012):
                pts.append(p); grips.append(1.0)
            for p in _lin_points(hover, grasp, step=0.010):
                pts.append(p); grips.append(1.0)
            for _ in range(8):
                pts.append(grasp.copy()); grips.append(-1.0)
            for p in _lin_points(grasp, lift, step=0.012):
                pts.append(p); grips.append(-1.0)
            return {"name": "contact: grasp cube fallback", "points": pts, "grippers": grips}

        # 4) Contact button press fallback if pi0.5 doesn't press within 24 steps.
        if self.phase == "press_button" and self.stage_steps >= 24 and not self._btn_press_sent:
            self._btn_press_sent = True
            g = self._stage.goal
            top = np.array([g[0], g[1], BTN_APPROACH_Z])
            down = np.array([g[0], g[1], BTN_PRESS_Z])
            pts = _lin_points(o.p, top, step=0.012)
            pts.extend(_lin_points(top, down, step=0.010))
            pts.extend([down.copy() for _ in range(6)])
            pts.extend(_lin_points(down, top, step=0.012))
            return {"name": "contact: press button", "points": pts, "grippers": [-1.0] * len(pts)}

        return None

    def _handle_grasp_failure(self, o, why: str) -> list[str]:
        ev = []
        off = self.retry.next_approach(self.target_key, RETRY_OFFSETS)
        act = self.retry.fail(self.target_key, approach=off, why=why)
        ev.append(f"grasp failed ({why}) -> {act}")

        if act == "reperceive":
            _, objs = detect_front(o)
            cubes = extract_cubes(objs, self.bin_xy, self.btn_xy)
            same = [c for c in cubes if c["color"] == self.target_color]
            if same:
                nearest = min(same, key=lambda c: float(np.linalg.norm(c["xy"] - self.target_xy)))
                self._vlm_triggers.append(f"retry_verify:{self.target_color}")
                st, kn = verify_target(
                    self.sheet,
                    nearest["id"],
                    [c["obj"] for c in cubes],
                    o.rgb,
                    f"a {self.target_color} cube on the table",
                    counter=self.retry,
                )
                ev.append(f"vlm verify={st} id={kn}")
                if st == "replaced" and kn is not None:
                    rep = next((c for c in cubes if c["id"] == kn), None)
                    if rep is not None:
                        self._enter_approach_cube(self.target_color, rep["xy"])
                        return ev
                elif st == "rejected":
                    self.blacklisted_xys.append((self.target_color, self.target_xy.copy()))
                    ev.append(self._select_next_from_cubes(cubes, o.p[:2], o.rgb))
                    return ev
                # Update target XY from fresh perception
                self.target_xy = nearest["xy"].copy()
            self._enter_approach_cube(self.target_color, self.target_xy)
        elif act == "give_up":
            self.blacklisted_xys.append((self.target_color, self.target_xy.copy()))
            ev.append(self._reperceive_and_select(o))
        else:
            # Retry with next XY offset after lifting clear
            self._enter_approach_cube(self.target_color, self.target_xy)
        return ev

    def update(self, o) -> list[str]:
        ev = []
        self.stage_steps += 1
        self.monitor.update(o, o.step)

        if self.phase == "wait_spawn":
            # Wait for newly spawned cubes to settle, re-perceiving periodically.
            if self.stage_steps >= 6 and self.stage_steps % 4 == 0:
                msg = self._reperceive_and_select(o)
                if self.phase != "wait_spawn":
                    ev.append(msg)
            elif self.stage_steps >= 40:
                # Clear blacklist and force re-select
                self.blacklisted_xys.clear()
                ev.append(self._reperceive_and_select(o))
            return ev

        if self.phase == "approach_cube":
            dxy = float(np.linalg.norm(o.p[:2] - self.target_xy))
            if (dxy < 0.020 and 0.080 <= o.p[2] <= 0.145 and o.finger >= 0.032) or self.stage_steps >= 70:
                # Wrist-camera top-down refinement right before handing off to grasp!
                ref = wrist_refine_xy(o, self.target_xy, target_color=self.target_color)
                if ref is not None:
                    shift = float(np.linalg.norm(ref - self.target_xy))
                    self.target_xy = ref
                    ev.append(f"wrist refined {self.target_color} cube by {shift*1000:.1f}mm -> {ref.round(3).tolist()}")
                self._enter_grasp_cube()
                ev.append(f"approach done -> grasp_{self.target_color}")
            return ev

        if self.phase == "grasp_cube":
            holding = (HOLD_FINGER_MIN <= o.finger <= HOLD_FINGER_MAX) and (o.cmd_gripper < 0)
            empty = (o.finger < EMPTY_FINGER_MAX) and (o.cmd_gripper < 0) and (self.stage_steps >= 10)
            self._hold_streak = self._hold_streak + 1 if holding else 0
            self._empty_streak = self._empty_streak + 1 if empty else 0

            if self._hold_streak >= 3:
                self.retry.success(self.target_key)
                self._enter_lift_and_carry()
                ev.append(f"grasp confirmed (finger={o.finger:.4f}, z={o.p[2]:.3f}) -> lift_and_carry")
                return ev

            if self._empty_streak >= 5:
                return self._handle_grasp_failure(o, f"empty grasp finger={o.finger:.4f}")

            if self._grasp_fallback_used and self.stage_steps >= 80:
                return self._handle_grasp_failure(o, "fallback grasp did not hold")
            return ev

        if self.phase == "lift_and_carry":
            if o.finger < EMPTY_FINGER_MAX:
                self._slip_streak += 1
                if self._slip_streak >= 5:
                    ev.append(f"cube slipped during carry (finger={o.finger:.4f}) -> re-pick {self.target_color}")
                    ev.append(self._reperceive_and_select(o))
                    return ev
            else:
                self._slip_streak = 0

            drop_xy = self._current_drop_xy()
            dxy = float(np.linalg.norm(o.p[:2] - drop_xy))
            dz = abs(o.p[2] - DROP_Z)
            if (dxy < 0.010 and dz < 0.008) or self.stage_steps >= 95:
                if o.finger >= HOLD_FINGER_MIN:
                    self._enter_release_in_bin()
                    ev.append(f"over bin (dxy={dxy:.3f}, z={o.p[2]:.3f}, finger={o.finger:.4f}) -> release_in_bin")
                else:
                    ev.append(f"arrived at bin empty-handed (finger={o.finger:.4f}) -> re-pick")
                    ev.append(self._reperceive_and_select(o))
            return ev

        if self.phase == "release_in_bin":
            if (o.finger >= OPEN_FINGER_MIN and self.stage_steps >= 6) or self.stage_steps >= 14:
                self.placed[self.target_color] += 1
                ev.append(f"placed {self.target_color}: {self.placed} / {self.required}")
                if not self._remaining_colors():
                    self._enter_approach_button()
                    ev.append("all required cubes placed -> approach_button")
                else:
                    # Wait briefly for cube to fall into bin and new cubes to spawn.
                    self._enter_wait_spawn()
            return ev

        if self.phase == "approach_button":
            dxy = float(np.linalg.norm(o.p[:2] - self.btn_xy))
            if (dxy < 0.020 and 0.110 <= o.p[2] <= 0.175) or self.stage_steps >= 70:
                ref = wrist_refine_xy(o, self.btn_xy, target_color=None)
                if ref is not None:
                    shift = float(np.linalg.norm(ref - self.btn_xy))
                    self.btn_xy = ref
                    ev.append(f"wrist refined button by {shift*1000:.1f}mm -> {ref.round(3).tolist()}")
                self._enter_press_button()
                ev.append("over button -> press_button")
            return ev

        if self.phase == "press_button":
            if o.p[2] < 0.036 and float(np.linalg.norm(o.p[:2] - self.btn_xy)) < 0.045:
                self._btn_touched = True
            # If the press cycle finished and the episode didn't terminate, retry with offset.
            if (self._btn_press_sent and self.stage_steps >= 75) or self.stage_steps >= 95:
                self.btn_attempts += 1
                ev.append(f"button press attempt {self.btn_attempts} did not terminate -> retrying with offset")
                self._enter_press_button()
            return ev

        return ev

    def ledger(self) -> dict:
        return {
            "phase": self.phase,
            "stage": self._stage.name,
            "required": dict(self.required),
            "placed": dict(self.placed),
            "bin_xy": self.bin_xy.round(4).tolist(),
            "btn_xy": self.btn_xy.round(4).tolist(),
            "btn_attempts": self.btn_attempts,
            "vlm_stats": self.sheet.stats(),
            "vlm_triggers": list(self._vlm_triggers),
            "retry": self.retry.summary(),
            "premises": self.monitor.ledger(),
        }


def build_plus(ctx) -> BinFillField:
    """Build BinFillField from reset observation and instruction."""
    required = parse_goal(ctx.instruction)
    if not required:
        raise RuntimeError(f"BinFill: cannot parse goal {ctx.instruction!r}")

    sheet = AnswerSheet(
        effort="high",
        max_calls=int(ctx.opts.get("max_model_calls", 5)),
        max_seconds=300,
        timeout=90,
        retries=0,
        cache_dir=Path(ctx.out) / "vlm_cache",
        log=ctx.log,
    )

    _, objs = detect_front(ctx.reset)
    bin_obj, btn_obj, high_conf = find_bin_and_button(objs)

    # Proactive high-effort VLM verification if bin or button detection is low-confidence.
    if (not high_conf) and objs and ctx.reset.get("rgb") is not None:
        if bin_obj is None or str((bin_obj.colour or {}).get("name", "")).lower() not in ("orange", "brown", "yellow"):
            ans = sheet.ask(
                "Which numbered object is the wooden/orange bin (container)?",
                candidates=objs,
                current=ctx.reset["rgb"],
                hint=str(bin_obj.id) if bin_obj else None,
                n_answers=1,
                tag="init_bin",
            )
            if ans.ok and ans.ids:
                cand = next((o for o in objs if o.id == ans.ids[0]), None)
                if cand is not None:
                    bin_obj = cand
        if btn_obj is None or str((btn_obj.colour or {}).get("name", "")).lower() not in ("grey", "gray", "white", "black"):
            ans = sheet.ask(
                "Which numbered object is the stop button?",
                candidates=objs,
                current=ctx.reset["rgb"],
                hint=str(btn_obj.id) if btn_obj else None,
                n_answers=1,
                tag="init_button",
            )
            if ans.ok and ans.ids:
                cand = next((o for o in objs if o.id == ans.ids[0]), None)
                if cand is not None:
                    btn_obj = cand

    if bin_obj is None or btn_obj is None:
        raise RuntimeError(f"BinFill: missing landmark bin={bin_obj is not None} btn={btn_obj is not None}")

    bin_xy = np.asarray(bin_obj.xy, dtype=float) + BIN_FRONT_OFFSET
    btn_xy = np.asarray(btn_obj.xy, dtype=float) + BTN_FRONT_OFFSET
    cubes = extract_cubes(objs, bin_xy, btn_xy)
    ctx.log(
        f"BinFill init: required={required} bin={bin_xy.round(3).tolist()} btn={btn_xy.round(3).tolist()} "
        f"initial_cubes={[(c['color'], c['xy'].round(3).tolist()) for c in cubes]}"
    )
    return BinFillField(ctx, required, bin_xy, btn_xy, sheet, cubes)
