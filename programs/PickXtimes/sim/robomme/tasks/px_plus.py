"""Tier 3 (v4-high) COMPASS2 fine skill for RoboMME PickXtimes.

Task structure (verified across all 25 train H5 demos):
  - No conditioning video (in-execution counting / episodic memory task).
  - Instruction: "pick up the <color> cube and place it on the target[, repeating this action <N> times],
    then press the button to stop".
  - Scene: 1 grey button (top ~3.3 cm, area ~50 cm^2), 1 purple circular target pad (top ~0.8 cm, area ~48 cm^2),
    and 1+ cubes (top ~4.0 cm, area ~19 cm^2, red/green/blue).
  - Execution: repeat N times (pick <color> cube -> lift to ~15 cm -> place on purple target -> retract),
    then press the grey button with closed gripper (z ~2.4 cm) to stop.
"""
from __future__ import annotations

import re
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
    name="PickXtimes",
    build_plus="tasks.px_plus:build_plus",
    skill=None,
    opts={"max_model_calls": 4, "reserve_steps": 120},
)

# Calibrated Panda TCP offset relative to top-face centroid (measured across 25 H5 demos: med dx = -6 to -7 mm).
TCP_DX_CORR = -0.006

WORD_TO_INT = {
    "once": 1, "one": 1, "two": 2, "twice": 2, "three": 3, "thrice": 3,
    "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}

CUBE_COLORS = ("red", "green", "blue", "yellow", "orange", "cyan")


def parse_goal(instruction: str) -> tuple[str, int]:
    """Parse target cube color and repeat count N from the task instruction."""
    s = (instruction or "").lower()
    color = "red"
    m_col = re.search(r"the\s+([a-z]+)\s+cube", s)
    if m_col:
        color = m_col.group(1)
    else:
        for c in CUBE_COLORS:
            if re.search(rf"\b{c}\b", s):
                color = c
                break

    count = 1
    m_num = re.search(r"repeating\s+this\s+action\s+(\d+|" + "|".join(WORD_TO_INT) + r")\s+time", s)
    if not m_num:
        m_num = re.search(r"\b(\d+|" + "|".join(WORD_TO_INT) + r")\s+times\b", s)
    if m_num:
        tok = m_num.group(1)
        count = int(tok) if tok.isdigit() else WORD_TO_INT.get(tok, 1)
    return color, max(1, count)


def _color_mask(rgb: np.ndarray, color: str) -> np.ndarray:
    """Robust per-pixel color mask for RGB cube/target localization."""
    r = rgb[..., 0].astype(np.float32)
    g = rgb[..., 1].astype(np.float32)
    b = rgb[..., 2].astype(np.float32)
    if color == "red":
        return (r > 95) & (r - np.maximum(g, b) > 50)
    if color == "green":
        return (g > 85) & (g - np.maximum(r, b) > 40)
    if color == "blue":
        return (b > 95) & (b - np.maximum(r, g) > 50)
    if color == "purple":
        return (r > 95) & (b > 115) & (g < 145) & ((r + b) * 0.5 - g > 35)
    if color == "yellow":
        return (r > 130) & (g > 130) & (b < 90)
    if color == "orange":
        return (r > 140) & (g > 60) & (g < 160) & (b < 70)
    return np.zeros(rgb.shape[:2], dtype=bool)


def _backproject_mask(
    rgb: np.ndarray,
    depth: np.ndarray,
    extrinsic: np.ndarray,
    K: np.ndarray,
    mask: np.ndarray,
    z_lo: float = 0.018,
    z_hi: float = 0.062,
    exclude: list[tuple[np.ndarray, float]] = (),
    near_xy: Optional[np.ndarray] = None,
    near_r: float = 0.08,
) -> Optional[tuple[np.ndarray, float, int]]:
    """Backproject masked pixels to world 3D and return (top_face_xy, z95, n_points)."""
    if rgb is None or depth is None or extrinsic is None or K is None:
        return None
    ys, xs = np.nonzero(mask)
    if len(ys) < 8:
        return None
    d = depth[ys, xs].astype(np.float64) / 1000.0
    ok = (d > 0.05) & (d < 2.5)
    ys, xs, d = ys[ok], xs[ok], d[ok]
    if len(d) < 8:
        return None
    Pc = np.stack([(xs - K[0, 2]) * d / K[0, 0], (ys - K[1, 2]) * d / K[1, 1], d], axis=1)
    R, t = extrinsic[:3, :3], extrinsic[:3, 3]
    Pw = (Pc - t) @ R
    keep = (Pw[:, 2] >= z_lo) & (Pw[:, 2] <= z_hi)
    # Keep within workspace table bounds
    keep &= (Pw[:, 0] >= -0.45) & (Pw[:, 0] <= 0.35) & (Pw[:, 1] >= -0.45) & (Pw[:, 1] <= 0.45)
    for ex_xy, ex_r in exclude:
        keep &= np.linalg.norm(Pw[:, :2] - np.asarray(ex_xy, dtype=float), axis=1) > ex_r
    if near_xy is not None:
        keep &= np.linalg.norm(Pw[:, :2] - np.asarray(near_xy, dtype=float), axis=1) <= near_r
    Pw = Pw[keep]
    if len(Pw) < 8:
        return None
    z95 = float(np.percentile(Pw[:, 2], 95))
    top = Pw[Pw[:, 2] >= z95 - 0.008]
    if len(top) < 5:
        top = Pw
    return np.median(top[:, :2], axis=0).astype(float), z95, int(len(Pw))


def _front_K():
    import perception
    return np.asarray(perception.K_DEFAULT, dtype=float)


def locate_cube_from_obs(
    o,
    color: str,
    exclude_xy: list[tuple[np.ndarray, float]] = (),
    near_xy: Optional[np.ndarray] = None,
    near_r: float = 0.09,
    prefer_wrist: bool = False,
) -> Optional[np.ndarray]:
    """Locate the target cube XY using wrist (when overhead & available) and front RGB-D."""
    # 1. Wrist RGB-D when preferred and available (minimal perspective parallax overhead)
    if prefer_wrist and getattr(o, "wrist_depth", None) is not None and o.wrist_extrinsic is not None and o.wrist_K is not None:
        wmask = _color_mask(o.wrist, color)
        wres = _backproject_mask(
            o.wrist, o.wrist_depth, o.wrist_extrinsic, o.wrist_K, wmask,
            z_lo=0.016, z_hi=0.062, exclude=exclude_xy, near_xy=near_xy, near_r=near_r,
        )
        if wres is not None and wres[2] >= 15:
            return wres[0] + np.array([TCP_DX_CORR, 0.0])

    # 2. Front RGB-D
    fmask = _color_mask(o.rgb, color)
    fres = _backproject_mask(
        o.rgb, o.depth, o.extrinsic, _front_K(), fmask,
        z_lo=0.016, z_hi=0.062, exclude=exclude_xy, near_xy=near_xy, near_r=near_r,
    )
    if fres is not None and fres[2] >= 10:
        return fres[0] + np.array([TCP_DX_CORR, 0.0])
    return None


def _detect_initial_scene(ctx, color: str):
    """Geometry-first + RGB-D color/height scene parsing with proactive effort='high' VLM fallback."""
    o = ctx.episode.obs
    fr_front = pg.frame_from_obs(o, "front")
    scene = pg.detect(fr_front)

    # Identify button (achromatic, top ~3.3cm, area >= 28cm^2)
    btns = [ob for ob in scene.objects if ob.colour.get("achromatic") and 0.020 <= ob.top <= 0.048 and ob.area >= 0.0028]
    if not btns:
        btns = [ob for ob in scene.objects if 0.022 <= ob.top <= 0.046 and ob.area >= 0.0032 and ob.colour.get("name") in ("grey", "white", "black")]

    # Identify purple target pad (low height <= 1.6cm, area >= 28cm^2)
    tgts = [ob for ob in scene.objects if ob.top <= 0.016 and ob.area >= 0.0028]
    if not tgts:
        tgts = [ob for ob in scene.objects if ob.colour.get("name") == "purple" and ob.top <= 0.020]

    btn_ob = btns[0] if len(btns) == 1 else (max(btns, key=lambda x: x.area) if btns else None)
    tgt_ob = tgts[0] if len(tgts) == 1 else (max(tgts, key=lambda x: x.area) if tgts else None)

    btn_xy = (np.asarray(btn_ob.xy, dtype=float) + np.array([TCP_DX_CORR, 0.0])) if btn_ob is not None else None
    tgt_xy = np.asarray(tgt_ob.xy, dtype=float) if tgt_ob is not None else None

    # Fallback for target via direct purple RGB-D mask if plus_geo missed it
    if tgt_xy is None:
        pres = _backproject_mask(o.rgb, o.depth, o.extrinsic, _front_K(), _color_mask(o.rgb, "purple"), z_lo=0.002, z_hi=0.018)
        if pres is not None:
            tgt_xy = pres[0]

    # Collect cube objects; if any merged cube blob (area > 26cm^2) exists, re-split with expected_area=19cm^2
    exclude_ids = {ob.id for ob in (btn_ob, tgt_ob) if ob is not None}
    raw_cubes = [ob for ob in scene.objects if ob.id not in exclude_ids and 0.022 <= ob.top <= 0.065]
    if any(ob.area > 0.0026 for ob in raw_cubes):
        drop_xy = []
        if btn_ob is not None:
            drop_xy.append((btn_ob.xy, 0.055))
        if tgt_ob is not None:
            drop_xy.append((tgt_ob.xy, 0.055))
        sc_split = pg.detect(fr_front, drop_xy=drop_xy, expected_area=0.0019)
        raw_cubes = [ob for ob in sc_split.objects if 0.022 <= ob.top <= 0.065]

    matched_geo = [ob for ob in raw_cubes if ob.colour.get("name") == color]
    geo_cube_xy = (np.asarray(matched_geo[0].xy, dtype=float) + np.array([TCP_DX_CORR, 0.0])) if len(matched_geo) == 1 else None

    # Direct RGB-D color+height localization (immune to touching-cube merges)
    excl = [(btn_xy, 0.055)] if btn_xy is not None else []
    rgbd_cube_xy = locate_cube_from_obs(o, color, exclude_xy=excl, prefer_wrist=False)

    # Distractor cubes (all other cubes >= 4.5cm away from target cube)
    cube_xy = rgbd_cube_xy if rgbd_cube_xy is not None else geo_cube_xy

    # Evidence self-check
    reasons = []
    if len(btns) != 1:
        reasons.append(f"buttons={len(btns)}")
    if len(tgts) != 1:
        reasons.append(f"targets={len(tgts)}")
    if cube_xy is None:
        reasons.append("cube_missing")
    elif geo_cube_xy is not None and rgbd_cube_xy is not None:
        disagree = float(np.linalg.norm(geo_cube_xy - rgbd_cube_xy))
        if disagree > 0.025:
            reasons.append(f"cube_geo_rgbd_disagree={disagree:.3f}m")
    elif len(matched_geo) != 1:
        reasons.append(f"geo_matched={len(matched_geo)}")

    sheet = asr.AnswerSheet(
        effort="high",
        max_calls=int(ctx.opts.get("max_model_calls", 4)),
        max_seconds=180,
        timeout=90,
        retries=0,
        cache_dir=ctx.out / "looks",
        log=ctx.log,
    )

    # Proactive effort="high" VLM verification when evidence margin is low (fast fallback if broker offline)
    if reasons and scene.objects:
        ctx.log(f"px_plus: low initial evidence margin ({', '.join(reasons)}); querying effort=high VLM")
        id_map = {ob.id: ob for ob in scene.objects}
        if cube_xy is None or any("cube" in r or "geo_matched" in r for r in reasons):
            hint_id = matched_geo[0].id if matched_geo else None
            ans = sheet.ask(
                f"Which numbered object is the {color} cube?",
                candidates=scene.objects,
                current=o.rgb,
                hint=f"geometry suggests {hint_id}" if hint_id else None,
                n_answers=1,
                blends=False,
                crops=0,
                tag="init_cube",
            )
            if ans.ok and ans.ids[0] in id_map:
                ob = id_map[ans.ids[0]]
                cube_xy = np.asarray(ob.xy, dtype=float) + np.array([TCP_DX_CORR, 0.0])
                ctx.log(f"px_plus: VLM selected cube id={ob.id} xy={np.round(cube_xy, 3).tolist()}")
        if btn_xy is None:
            ans = sheet.ask(
                "Which numbered object is the grey stop button?",
                candidates=scene.objects,
                current=o.rgb,
                n_answers=1,
                blends=False,
                crops=0,
                tag="init_button",
            )
            if ans.ok and ans.ids[0] in id_map:
                ob = id_map[ans.ids[0]]
                btn_xy = np.asarray(ob.xy, dtype=float) + np.array([TCP_DX_CORR, 0.0])
        if tgt_xy is None:
            ans = sheet.ask(
                "Which numbered object is the purple circular target pad?",
                candidates=scene.objects,
                current=o.rgb,
                n_answers=1,
                blends=False,
                crops=0,
                tag="init_target",
            )
            if ans.ok and ans.ids[0] in id_map:
                tgt_xy = np.asarray(id_map[ans.ids[0]].xy, dtype=float)

    distractors = []
    if cube_xy is not None:
        for ob in raw_cubes:
            oxy = np.asarray(ob.xy, dtype=float) + np.array([TCP_DX_CORR, 0.0])
            if np.linalg.norm(oxy - cube_xy) > 0.042:
                distractors.append(oxy)

    return cube_xy, tgt_xy, btn_xy, distractors, sheet, reasons


class CubePresentPremise(Premise):
    """Premise: before grasping, the target cube is still detected near its expected XY."""

    name = "cube_present"
    cost = 0
    stale_after = None

    def __init__(self, field_ref: "PickXField"):
        self.f = field_ref

    def check(self, o, step):
        if self.f.phase != "approach_pick":
            return Check(OK)
        if step % 12 != 0:
            return Check(UNKNOWN, "cadence")
        xy = locate_cube_from_obs(o, self.f.color, exclude_xy=self.f._excl_btn(), prefer_wrist=False)
        if xy is None:
            return Check(UNKNOWN, "cube temporarily occluded")
        if np.linalg.norm(xy - self.f.cube_xy) <= 0.045:
            return Check(OK)
        return Check(BROKEN, f"cube shifted to {np.round(xy, 3).tolist()}")

    def resolve(self, window):
        if not window.frames:
            return None
        _, o = window.frames[-1]
        xy = locate_cube_from_obs(o, self.f.color, exclude_xy=self.f._excl_btn(), prefer_wrist=False)
        if xy is not None:
            return Resolution(True, xy.tolist(), "rgbd_reacquire")
        return None

    def best_guess(self, window):
        return Resolution(True, self.f.cube_xy.tolist(), "best_guess:keep")


def _linear_points(p0: np.ndarray, p1: np.ndarray, step_m: float = 0.008, min_steps: int = 4) -> list[np.ndarray]:
    dist = float(np.linalg.norm(p1 - p0))
    n = max(min_steps, int(np.ceil(dist / step_m)))
    return [p0 + (p1 - p0) * (i / n) for i in range(1, n + 1)]


class PickXField:
    """Closed-loop COMPASS2 potential-field state machine for PickXtimes."""

    APPROACH_Z = 0.148
    LIFT_Z = 0.152
    GRASP_Z = 0.019
    PLACE_Z = 0.018
    PRESS_Z = 0.020
    HOLD_F_LO = 0.010
    HOLD_F_HI = 0.031

    def __init__(self, ctx, color: str, target_count: int, cube_xy, tgt_xy, btn_xy, distractors, sheet, init_reasons):
        self.ctx = ctx
        self.log = ctx.log
        self.color = color
        self.target_count = target_count
        self.done_count = 0
        self.cube_xy = np.asarray(cube_xy, dtype=float)
        self.tgt_xy = np.asarray(tgt_xy, dtype=float)
        self.btn_xy = np.asarray(btn_xy, dtype=float)
        self.distractors = [np.asarray(d, dtype=float) for d in distractors]
        self.sheet = sheet
        self.init_reasons = list(init_reasons)

        self.phase = "approach_pick"
        self._changed = True
        self.phase_steps = 0
        self.empty_close_steps = 0
        self.hold_lost_steps = 0
        self.grasp_retries = 0
        self.place_retries = 0
        self.button_retries = 0
        self.wrist_refined = False
        self.use_forced_grasp = False
        self._pending_forced: Optional[dict] = None

        self.fc = pr.FailureCounter(reperceive_after=2, give_up_after=6, log=ctx.log)
        self.monitor = PremiseMonitor(
            [CubePresentPremise(self)],
            step_limit=ctx.step_limit,
            reserve=int(ctx.opts.get("reserve_steps", 120)),
            rebuild=None,
            on_resolved=self._on_premise_resolved,
            log=ctx.log,
            trace=ctx.trace,
        )
        self._stage = self._build_stage()

    def _excl_btn(self):
        return [(self.btn_xy, 0.055)]

    def _on_premise_resolved(self, name: str, r: Resolution):
        if name == "cube_present" and r.value is not None:
            self.cube_xy = np.asarray(r.value, dtype=float)
            self._stage = self._build_stage()
            self._changed = True

    def _bumps(self, exclude_target: bool = False, include_cube: bool = False) -> list[Bump]:
        bumps = []
        # Protect all distractor cubes
        for i, dxy in enumerate(self.distractors):
            if np.linalg.norm(dxy - self.cube_xy) > 0.048:
                bumps.append(Bump(f"distractor_{i}", np.array([dxy[0], dxy[1], 0.025]), np.array([0.028, 0.028, 0.042])))
        # Protect the button during pick/place so we never press it prematurely
        if self.phase not in ("approach_button", "press_button", "retract_button"):
            bumps.append(Bump("button", np.array([self.btn_xy[0], self.btn_xy[1], 0.022]), np.array([0.046, 0.046, 0.042])))
        # Protect the placed cube when moving to the button
        if include_cube:
            bumps.append(Bump("placed_cube", np.array([self.cube_xy[0], self.cube_xy[1], 0.025]), np.array([0.032, 0.032, 0.045])))
        return bumps

    def _grasp_xy(self) -> np.ndarray:
        """Apply structured retry offset on repeated grasp failures."""
        offsets = [
            (0.0, 0.0),
            (0.005, 0.0),
            (-0.005, 0.0),
            (0.0, 0.005),
            (0.0, -0.005),
        ]
        ox, oy = offsets[self.grasp_retries % len(offsets)]
        return self.cube_xy + np.array([ox, oy])

    def _button_xy(self) -> np.ndarray:
        offsets = [
            (0.0, 0.0),
            (0.007, 0.0),
            (-0.007, 0.0),
            (0.0, 0.007),
            (0.0, -0.007),
        ]
        ox, oy = offsets[self.button_retries % len(offsets)]
        return self.btn_xy + np.array([ox, oy])

    def _build_stage(self) -> Stage:
        gxy = self._grasp_xy()
        bxy = self._button_xy()
        pick_prompt = f"pick up the {self.color} cube"
        place_prompt = f"place the {self.color} cube on the target"
        btn_prompt = "press the button to stop"

        if self.phase == "approach_pick":
            g = np.array([gxy[0], gxy[1], self.APPROACH_Z])
            return Stage(
                f"approach_pick_{self.done_count + 1}",
                g,
                [0.015, 0.015, 0.020],
                Workspace(g, 0.022, self.APPROACH_Z + 0.03),
                self._bumps(),
                prompt=pick_prompt,
                gripper=1.0,
                transit_z=0.18,
            )
        if self.phase == "grasp":
            g = np.array([gxy[0], gxy[1], self.GRASP_Z])
            return Stage(
                f"grasp_{self.done_count + 1}",
                g,
                [0.014, 0.014, 0.022],
                Workspace(np.array([gxy[0], gxy[1], 0.025]), 0.042, self.APPROACH_Z + 0.025, guard=0.20),
                self._bumps(),
                prompt=pick_prompt,
                gripper=1.0,
                transit_z=0.18,
            )
        if self.phase == "lift":
            g = np.array([gxy[0], gxy[1], self.LIFT_Z])
            return Stage(
                f"lift_{self.done_count + 1}",
                g,
                [0.020, 0.020, 0.015],
                Workspace(g, 0.030, self.LIFT_Z + 0.03),
                self._bumps(),
                prompt=place_prompt,
                gripper=-1.0,
                transit_z=0.18,
            )
        if self.phase == "transit_place":
            g = np.array([self.tgt_xy[0], self.tgt_xy[1], self.LIFT_Z])
            return Stage(
                f"transit_place_{self.done_count + 1}",
                g,
                [0.015, 0.015, 0.018],
                Workspace(g, 0.025, self.LIFT_Z + 0.03),
                self._bumps(),
                prompt=place_prompt,
                gripper=-1.0,
                transit_z=0.18,
            )
        if self.phase == "place":
            g = np.array([self.tgt_xy[0], self.tgt_xy[1], self.PLACE_Z])
            return Stage(
                f"place_{self.done_count + 1}",
                g,
                [0.015, 0.015, 0.018],
                Workspace(np.array([self.tgt_xy[0], self.tgt_xy[1], 0.025]), 0.040, self.LIFT_Z + 0.025, guard=0.20),
                self._bumps(),
                prompt=place_prompt,
                gripper=-1.0,
                transit_z=0.18,
            )
        if self.phase == "retract_place":
            g = np.array([self.tgt_xy[0], self.tgt_xy[1], self.APPROACH_Z])
            return Stage(
                f"retract_place_{self.done_count + 1}",
                g,
                [0.020, 0.020, 0.018],
                Workspace(g, 0.030, self.APPROACH_Z + 0.03),
                self._bumps(),
                prompt=pick_prompt,
                gripper=1.0,
                transit_z=0.18,
            )
        if self.phase == "approach_button":
            g = np.array([bxy[0], bxy[1], self.APPROACH_Z])
            return Stage(
                "approach_button",
                g,
                [0.015, 0.015, 0.020],
                Workspace(g, 0.020, self.APPROACH_Z + 0.03),
                self._bumps(include_cube=True),
                prompt=btn_prompt,
                gripper=-1.0,
                transit_z=0.19,
            )
        if self.phase == "press_button":
            g = np.array([bxy[0], bxy[1], self.PRESS_Z])
            return Stage(
                "press_button",
                g,
                [0.012, 0.012, 0.012],
                Workspace(np.array([bxy[0], bxy[1], 0.025]), 0.030, self.APPROACH_Z + 0.02),
                self._bumps(include_cube=True),
                prompt=btn_prompt,
                gripper=-1.0,
                transit_z=0.19,
            )
        # retract_button
        g = np.array([bxy[0], bxy[1], self.APPROACH_Z])
        return Stage(
            "retract_button",
            g,
            [0.020, 0.020, 0.020],
            Workspace(g, 0.030, self.APPROACH_Z + 0.03),
            self._bumps(include_cube=True),
            prompt=btn_prompt,
            gripper=-1.0,
            transit_z=0.19,
        )

    def _enter(self, phase: str) -> str:
        self.phase = phase
        self.phase_steps = 0
        self.empty_close_steps = 0
        self.hold_lost_steps = 0
        if phase == "approach_pick":
            self.wrist_refined = False
        self._stage = self._build_stage()
        self._changed = True
        return f"-> {self._stage.name} (done={self.done_count}/{self.target_count})"

    def _holding_cube(self, o) -> bool:
        return self.HOLD_F_LO <= o.finger <= self.HOLD_F_HI

    def _refine_cube_xy(self, o, prefer_wrist: bool = True) -> Optional[str]:
        xy = locate_cube_from_obs(
            o, self.color, exclude_xy=self._excl_btn(),
            near_xy=self.cube_xy, near_r=0.085, prefer_wrist=prefer_wrist,
        )
        if xy is None:
            xy = locate_cube_from_obs(o, self.color, exclude_xy=self._excl_btn(), prefer_wrist=False)
        if xy is not None:
            shift = float(np.linalg.norm(xy - self.cube_xy))
            self.cube_xy = xy
            if shift > 0.004:
                self._stage = self._build_stage()
                self._changed = True
                return f"refined cube_xy={np.round(xy, 3).tolist()} (d={shift*1000:.1f}mm)"
        return None

    def _handle_grasp_failure(self, o, why: str) -> list[str]:
        ev = []
        self.grasp_retries += 1
        act = self.fc.fail(f"cube_{self.done_count + 1}", approach=f"retry_{self.grasp_retries}", why=why)
        ev.append(f"grasp_fail({why}, retries={self.grasp_retries}, act={act})")
        # Re-perceive from front RGB-D
        xy = locate_cube_from_obs(o, self.color, exclude_xy=self._excl_btn(), prefer_wrist=False)
        if xy is not None:
            self.cube_xy = xy
            ev.append(f"reperceived cube_xy={np.round(xy, 3).tolist()}")
        # After 2 failures, proactively query effort=high VLM (fast fallback if broker offline)
        if act == "reperceive":
            sc = pg.detect(pg.frame_from_obs(o, "front"))
            if sc.objects:
                ans = self.sheet.ask(
                    f"After a missed grasp, which numbered object is the {self.color} cube?",
                    candidates=sc.objects,
                    current=o.rgb,
                    n_answers=1,
                    blends=False,
                    crops=0,
                    tag=f"reperceive_{self.grasp_retries}",
                )
                if ans.ok:
                    id_map = {ob.id: ob for ob in sc.objects}
                    if ans.ids[0] in id_map:
                        self.cube_xy = np.asarray(id_map[ans.ids[0]].xy, dtype=float) + np.array([TCP_DX_CORR, 0.0])
                        ev.append(f"VLM reperceived cube_xy={np.round(self.cube_xy, 3).tolist()}")
        # Switch to geometric forced contact grasp after 1st policy failure for high reliability
        self.use_forced_grasp = True
        ev.append(self._enter("approach_pick"))
        return ev

    # ---- runtime interface ----
    def stage(self) -> Stage:
        return self._stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def gripper(self, o, cmd: float) -> float:
        """Enforce safe gripper state during transit/lift/button phases."""
        if self.phase in ("approach_pick", "retract_place"):
            return 1.0
        if self.phase in ("lift", "transit_place", "approach_button", "press_button", "retract_button"):
            return -1.0
        return cmd

    def forced_plan(self, o):
        """Deterministic field primitives for reliable lift, place, button press, and fallback grasp."""
        if self._pending_forced is not None:
            fp, self._pending_forced = self._pending_forced, None
            return fp

        # 1. Geometric fallback grasp when policy failed/stalled on grasp
        if self.phase == "grasp" and self.use_forced_grasp:
            gxy = self._grasp_xy()
            p_hover = np.array([gxy[0], gxy[1], max(o.p[2], 0.115)])
            p_grasp = np.array([gxy[0], gxy[1], self.GRASP_Z])
            p_lift = np.array([gxy[0], gxy[1], self.LIFT_Z])
            pts1 = _linear_points(o.p, p_hover, step_m=0.012, min_steps=3)
            pts2 = _linear_points(p_hover, p_grasp, step_m=0.008, min_steps=10)
            pts_hold = [p_grasp.copy() for _ in range(10)]
            pts3 = _linear_points(p_grasp, p_lift, step_m=0.010, min_steps=12)
            pts = pts1 + pts2 + pts_hold + pts3
            grips = [1.0] * (len(pts1) + len(pts2)) + [-1.0] * (len(pts_hold) + len(pts3))
            self.use_forced_grasp = False
            return {"name": "field contact: closes the gripper on target cube", "points": pts, "grippers": grips}

        # 2. Lift straight up after confirmed grasp so simulator registers the pick cleanly
        if self.phase == "lift" and self.phase_steps == 0:
            p_top = np.array([o.p[0], o.p[1], self.LIFT_Z])
            pts = _linear_points(o.p, p_top, step_m=0.010, min_steps=10)
            return {"name": "lift cube to transit height", "points": pts, "grippers": [-1.0] * len(pts)}

        # 3. Clean vertical descent + release on target pad
        if self.phase == "place" and self.phase_steps == 0:
            p_above = np.array([self.tgt_xy[0], self.tgt_xy[1], max(o.p[2], 0.120)])
            p_drop = np.array([self.tgt_xy[0], self.tgt_xy[1], self.PLACE_Z])
            pts1 = _linear_points(o.p, p_above, step_m=0.012, min_steps=3)
            pts2 = _linear_points(p_above, p_drop, step_m=0.009, min_steps=12)
            pts_open = [p_drop.copy() for _ in range(8)]
            pts_up = _linear_points(p_drop, np.array([self.tgt_xy[0], self.tgt_xy[1], self.APPROACH_Z]), step_m=0.012, min_steps=10)
            pts = pts1 + pts2 + pts_open + pts_up
            grips = [-1.0] * (len(pts1) + len(pts2)) + [1.0] * (len(pts_open) + len(pts_up))
            return {"name": "place cube on target and retract", "points": pts, "grippers": grips}

        # 4. Clean closed-gripper button press
        if self.phase == "press_button" and self.phase_steps == 0:
            bxy = self._button_xy()
            p_above = np.array([bxy[0], bxy[1], max(o.p[2], 0.130)])
            p_press = np.array([bxy[0], bxy[1], self.PRESS_Z])
            p_up = np.array([bxy[0], bxy[1], self.APPROACH_Z])
            pts1 = _linear_points(o.p, p_above, step_m=0.012, min_steps=3)
            pts2 = _linear_points(p_above, p_press, step_m=0.009, min_steps=12)
            pts_hold = [p_press.copy() for _ in range(10)]
            pts3 = _linear_points(p_press, p_up, step_m=0.012, min_steps=10)
            pts = pts1 + pts2 + pts_hold + pts3
            return {"name": "field contact: press stop button", "points": pts, "grippers": [-1.0] * len(pts)}

        return None

    def before_query(self, o) -> list[str]:
        ev = []
        if self.phase == "approach_pick" and not self.wrist_refined:
            dxy = float(np.linalg.norm(o.p[:2] - self.cube_xy))
            if dxy < 0.045 and 0.11 <= o.p[2] <= 0.19:
                msg = self._refine_cube_xy(o, prefer_wrist=True)
                self.wrist_refined = True
                if msg:
                    ev.append(msg)
        return ev

    def update(self, o) -> list[str]:
        ev = []
        self.phase_steps += 1
        self.monitor.update(o, o.step)

        if self.phase == "approach_pick":
            dxy = float(np.linalg.norm(o.p[:2] - self._grasp_xy()))
            if dxy < 0.022 and o.p[2] <= 0.175 and o.finger >= 0.032 and not self.monitor.hold:
                if not self.wrist_refined:
                    msg = self._refine_cube_xy(o, prefer_wrist=True)
                    self.wrist_refined = True
                    if msg:
                        ev.append(msg)
                ev.append(self._enter("grasp"))
            elif self.phase_steps >= 90:
                msg = self._refine_cube_xy(o, prefer_wrist=False)
                if msg:
                    ev.append(msg)
                ev.append(self._enter("grasp"))

        elif self.phase == "grasp":
            # Confirmed grasp: fingers closed around 4cm cube (0.010..0.031m)
            if o.cmd_gripper < 0 and self._holding_cube(o):
                if o.p[2] >= 0.132:
                    self.grasp_retries = 0
                    self.use_forced_grasp = False
                    ev.append(f"grasp+lift confirmed (f={o.finger:.4f}, z={o.p[2]:.3f})")
                    ev.append(self._enter("transit_place"))
                elif o.p[2] <= 0.065 and self.phase_steps >= 8:
                    self.grasp_retries = 0
                    ev.append(f"grasp confirmed (f={o.finger:.4f}, z={o.p[2]:.3f})")
                    ev.append(self._enter("lift"))
            # Empty close detection
            elif o.cmd_gripper < 0 and o.finger < 0.008:
                self.empty_close_steps += 1
                if self.empty_close_steps >= 6:
                    ev.extend(self._handle_grasp_failure(o, f"empty_close(f={o.finger:.4f}, z={o.p[2]:.3f})"))
            else:
                self.empty_close_steps = 0

            # Timeout in grasp without holding cube
            if self.phase == "grasp" and self.phase_steps >= 55:
                ev.extend(self._handle_grasp_failure(o, f"grasp_timeout(f={o.finger:.4f}, z={o.p[2]:.3f})"))

        elif self.phase == "lift":
            if not self._holding_cube(o):
                self.hold_lost_steps += 1
                if self.hold_lost_steps >= 5:
                    ev.extend(self._handle_grasp_failure(o, f"dropped_in_lift(f={o.finger:.4f})"))
            else:
                self.hold_lost_steps = 0
                if o.p[2] >= 0.138:
                    ev.append(f"lift complete (z={o.p[2]:.3f}, f={o.finger:.4f})")
                    ev.append(self._enter("transit_place"))
            if self.phase == "lift" and self.phase_steps >= 45:
                if self._holding_cube(o):
                    ev.append(self._enter("transit_place"))
                else:
                    ev.extend(self._handle_grasp_failure(o, "lift_timeout"))

        elif self.phase == "transit_place":
            if not self._holding_cube(o):
                self.hold_lost_steps += 1
                if self.hold_lost_steps >= 5:
                    ev.extend(self._handle_grasp_failure(o, f"dropped_in_transit(f={o.finger:.4f})"))
            else:
                self.hold_lost_steps = 0
                dxy = float(np.linalg.norm(o.p[:2] - self.tgt_xy))
                if dxy < 0.020 and o.p[2] >= 0.125:
                    ev.append(self._enter("place"))
                elif self.phase_steps >= 80:
                    ev.append(self._enter("place"))

        elif self.phase == "place":
            # Wait for forced place+retract to finish (open gripper + retracted above 0.125m)
            if o.finger >= 0.032 and o.p[2] >= 0.125 and self.phase_steps >= 20:
                # Verify cube is on the target pad
                xy = locate_cube_from_obs(o, self.color, exclude_xy=self._excl_btn(), prefer_wrist=False)
                if xy is not None:
                    self.cube_xy = xy
                    dist_tgt = float(np.linalg.norm(xy - self.tgt_xy))
                    ev.append(f"post_place cube_xy={np.round(xy, 3).tolist()} dist_tgt={dist_tgt:.3f}")
                    if dist_tgt <= 0.060:
                        self.done_count += 1
                        self.place_retries = 0
                        self.grasp_retries = 0
                        ev.append(f"cycle {self.done_count}/{self.target_count} CONFIRMED")
                        if self.done_count >= self.target_count:
                            ev.append(self._enter("approach_button"))
                        else:
                            ev.append(self._enter("approach_pick"))
                    else:
                        self.place_retries += 1
                        ev.append(f"place_off_target(dist={dist_tgt:.3f}); retrying cycle")
                        ev.append(self._enter("approach_pick"))
                else:
                    # Cube temporarily occluded by arm right above target; trust geometry of forced place
                    self.cube_xy = self.tgt_xy.copy()
                    self.done_count += 1
                    ev.append(f"cycle {self.done_count}/{self.target_count} confirmed (occluded fallback)")
                    if self.done_count >= self.target_count:
                        ev.append(self._enter("approach_button"))
                    else:
                        ev.append(self._enter("approach_pick"))
            elif self.phase_steps >= 65:
                ev.append(self._enter("retract_place"))

        elif self.phase == "retract_place":
            if o.p[2] >= 0.125 and o.finger >= 0.032:
                xy = locate_cube_from_obs(o, self.color, exclude_xy=self._excl_btn(), prefer_wrist=False)
                if xy is not None:
                    self.cube_xy = xy
                if xy is None or np.linalg.norm(xy - self.tgt_xy) <= 0.060:
                    self.done_count += 1
                    ev.append(f"cycle {self.done_count}/{self.target_count} confirmed after retract")
                if self.done_count >= self.target_count:
                    ev.append(self._enter("approach_button"))
                else:
                    ev.append(self._enter("approach_pick"))

        elif self.phase == "approach_button":
            dxy = float(np.linalg.norm(o.p[:2] - self._button_xy()))
            if dxy < 0.018 and o.p[2] <= 0.175 and o.finger <= 0.012:
                ev.append(self._enter("press_button"))
            elif self.phase_steps >= 80:
                ev.append(self._enter("press_button"))

        elif self.phase == "press_button":
            # If the episode didn't terminate after pressing and retracting, retry with small spiral offset
            if self.phase_steps >= 42 and o.p[2] >= 0.120:
                self.button_retries += 1
                ev.append(f"button_not_triggered; retry #{self.button_retries}")
                ev.append(self._enter("approach_button"))

        return ev

    def ledger(self) -> dict:
        return {
            "stage": self._stage.name,
            "color": self.color,
            "done_count": self.done_count,
            "target_count": self.target_count,
            "grasp_retries": self.grasp_retries,
            "place_retries": self.place_retries,
            "button_retries": self.button_retries,
            "init_reasons": self.init_reasons,
            "vlm": self.sheet.stats(),
            "failure_counter": self.fc.summary(),
            "premises": self.monitor.ledger(),
        }


def build_plus(ctx):
    color, target_count = parse_goal(ctx.instruction)
    cube_xy, tgt_xy, btn_xy, distractors, sheet, reasons = _detect_initial_scene(ctx, color)
    ctx.log(
        f"px_plus: color={color} count={target_count} "
        f"cube={None if cube_xy is None else np.round(cube_xy, 3).tolist()} "
        f"tgt={None if tgt_xy is None else np.round(tgt_xy, 3).tolist()} "
        f"btn={None if btn_xy is None else np.round(btn_xy, 3).tolist()} "
        f"distractors={len(distractors)} vlm={sheet.stats()}"
    )
    if cube_xy is None or tgt_xy is None or btn_xy is None:
        raise RuntimeError(f"px_plus: missing scene object (cube={cube_xy}, tgt={tgt_xy}, btn={btn_xy})")
    return PickXField(ctx, color, target_count, cube_xy, tgt_xy, btn_xy, distractors, sheet, reasons)
