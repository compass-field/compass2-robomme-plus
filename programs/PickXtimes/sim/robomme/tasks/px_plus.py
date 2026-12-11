"""Compass2 fine skill for RoboMME-Plus PickXtimes."""
from __future__ import annotations

import collections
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
    name="PickXtimes",
    build_plus="tasks.px_plus:build_plus",
    skill="px",
    injector="tools.px.inject:make",
    opts={"max_model_calls": 6, "reserve_steps": 180},
)

NUM_WORDS = {
    "once": 1, "one": 1, "twice": 2, "two": 2, "thrice": 3, "three": 3,
    "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20,
}
ORDINALS = [
    "first", "second", "third", "fourth", "fifth",
    "sixth", "seventh", "eighth", "ninth", "tenth",
]
KNOWN_COLOURS = ("red", "green", "blue", "yellow", "orange", "purple", "violet", "magenta", "pink", "cyan", "white", "grey", "gray", "black")


def parse_instruction(text: str) -> tuple[str | None, int | None, bool, list[str]]:
    """Extract (target_colour, repeat_count, ok, reasons) from a PickXtimes instruction."""
    s = (text or "").lower()
    why = []
    colour = None
    m_col = re.search(r"pick\s+up\s+the\s+([a-z]+)\s+(?:cube|block)", s)
    if m_col:
        colour = m_col.group(1)
    else:
        for c in KNOWN_COLOURS:
            if re.search(rf"\b{c}\b", s):
                colour = c
                break
    if not colour:
        why.append("target cube colour not found in instruction")

    repeats = None
    m_dig = re.search(r"\b(\d+)\s*times?\b", s)
    if m_dig:
        repeats = int(m_dig.group(1))
    else:
        for w, val in NUM_WORDS.items():
            if re.search(rf"\b{w}\s+times?\b", s) or (w in ("once", "twice", "thrice") and re.search(rf"\b{w}\b", s)):
                repeats = val
                break
        if repeats is None and "repeat" not in s and "time" not in s:
            repeats = 1
    if repeats is None or repeats < 1:
        why.append("repetition count not parsed from instruction")
    return colour, repeats, not why, why


def _is_target_cand(o: pg.GeoObject) -> bool:
    return o.top <= 0.022 and o.area >= 0.0018


def _is_button_cand(o: pg.GeoObject) -> bool:
    return 0.022 < o.top <= 0.0385 and o.area >= 0.0026


def _is_cube_cand(o: pg.GeoObject) -> bool:
    return 0.024 <= o.top <= 0.075 and 0.0006 <= o.area <= 0.0033 and not _is_button_cand(o)


def classify_scene(scene: pg.Scene, target_colour: str | None) -> dict:
    """Classify plus_geo detections into target_place, button, cubes, and matching target_cubes."""
    objs = list(scene.objects or [])
    targets = [o for o in objs if _is_target_cand(o)]
    buttons = [o for o in objs if _is_button_cand(o)]
    cubes = [o for o in objs if _is_cube_cand(o)]
    if not targets:
        # Relax area slightly in case of depth noise or partial occlusion
        targets = [o for o in objs if o.top <= 0.022 and o.area >= 0.0012 and o not in buttons and o not in cubes]
    matching = []
    if target_colour:
        matching = [c for c in cubes if ec.same_colour(target_colour, c.colour.get("name", ""))]
    return {
        "targets": targets,
        "buttons": buttons,
        "cubes": cubes,
        "matching": matching,
        "all": objs,
    }


def detect_and_classify(fr: pg.Frame, target_colour: str | None) -> tuple[pg.Scene, dict]:
    """Run plus_geo.detect with white balance, splitting merged cube blobs via h_min=0.015 if needed."""
    sc = pg.detect(fr, white_balance=True)
    cls = classify_scene(sc, target_colour)
    merged = [
        o for o in (sc.objects or [])
        if 0.024 <= o.top <= 0.075 and 0.0033 < o.area <= 0.0075 and not _is_button_cand(o)
    ]
    if (merged or (target_colour and not cls["matching"])) and not sc.warnings:
        sc_hi = pg.detect(fr, white_balance=True, h_min=0.015)
        hi_cubes = [o for o in (sc_hi.objects or []) if _is_cube_cand(o)]
        to_drop = set()
        to_add = []
        for m in merged:
            children = [
                c for c in hi_cubes
                if float(np.linalg.norm(np.asarray(c.xy) - np.asarray(m.xy))) <= 0.09
            ]
            if len(children) >= 2:
                to_drop.add(id(m))
                to_add.extend(children)
        if not to_add and target_colour and not cls["matching"]:
            for c in hi_cubes:
                if ec.same_colour(target_colour, c.colour.get("name", "")):
                    if all(float(np.linalg.norm(np.asarray(c.xy) - np.asarray(o.xy))) > 0.04 for o in cls["cubes"]):
                        to_add.append(c)
        if to_add:
            kept = [o for o in sc.objects if id(o) not in to_drop]
            new_objs = [
                pg.GeoObject(**{**o.__dict__, "id": idx})
                for idx, o in enumerate(kept + to_add, start=1)
            ]
            sc = pg.Scene(**{**sc.__dict__, "objects": new_objs})
            cls = classify_scene(sc, target_colour)
    return sc, cls


def _match_region_to_geo(region: dict, objs: list[pg.GeoObject], max_dist: float = 0.08) -> pg.GeoObject | None:
    if not region or not objs:
        return None
    rxy = np.asarray(region["centre"][:2], dtype=float)
    best = min(objs, key=lambda o: float(np.linalg.norm(np.asarray(o.xy) - rxy)))
    return best if np.linalg.norm(np.asarray(best.xy) - rxy) <= max_dist else None


class TargetTracker:
    """Online kinematic tracker for the placement target disc (handles stationary and moving orbits)."""

    def __init__(self, init_xy: np.ndarray):
        self.pos = np.asarray(init_xy, dtype=float).copy()
        self.vel = np.zeros(2, dtype=float)
        self.omega = 0.0
        self.hist = collections.deque([(0, self.pos.copy())], maxlen=32)
        self.last_seen_step = 0
        self.occluded_steps = 0
        self.is_moving = False
        self.anchor = self.pos.copy()
        self.min_xy = self.pos.copy()
        self.max_xy = self.pos.copy()
        self.orbit = collections.deque(maxlen=220)

    def update(self, step: int, scene: pg.Scene, tcp: np.ndarray, held_cube: bool, cube_xy: np.ndarray | None):
        all_low = [o for o in (scene.objects or []) if o.top <= 0.022 and o.area >= 0.0020]
        if held_cube and tcp[2] < 0.095:
            all_low = [o for o in all_low if (o.area >= 0.0032) or float(np.linalg.norm(np.asarray(o.xy) - tcp[:2])) > 0.045]
        cands = [o for o in all_low if not o.edge] or all_low

        # When cube sits on target, a partial crescent shifts centroid; do not fit velocity from it.
        if not held_cube and cube_xy is not None:
            near_cube = [o for o in cands if float(np.linalg.norm(np.asarray(o.xy) - cube_xy)) < 0.065]
            if near_cube and any(o.split == "level" or o.area < 0.0032 for o in near_cube):
                self.occluded_steps = 0
                self.last_seen_step = step
                if float(np.linalg.norm(cube_xy - self.pos)) < 0.055:
                    self.pos = np.asarray(cube_xy, dtype=float).copy()
                return True

        pred = self.predict(0, current_step=step)
        chosen = None
        if cands:
            if len(cands) == 1:
                chosen = cands[0]
                if not self.is_moving and float(np.linalg.norm(np.asarray(chosen.xy) - self.anchor)) > 0.12 and chosen.area < 0.0038:
                    chosen = None
            else:
                gate = (0.12 if not self.is_moving else 0.15) if self.occluded_steps <= 6 else 0.40
                close = [o for o in cands if float(np.linalg.norm(np.asarray(o.xy) - pred)) <= gate]
                chosen = max(close, key=lambda o: o.area) if close else (max(cands, key=lambda o: o.area) if self.is_moving else None)

        if chosen is None:
            self.occluded_steps += 1
            return False

        xy = np.asarray(chosen.xy, dtype=float)
        self.pos = xy.copy()
        self.last_seen_step = step
        self.occluded_steps = 0
        full_disc = (chosen.area >= 0.0038 and chosen.split == "" and not chosen.edge)
        near_tcp_occl = bool(held_cube and tcp[2] < 0.095 and float(np.linalg.norm(xy - tcp[:2])) < 0.055)
        if chosen.area >= 0.0032 and not near_tcp_occl:
            if full_disc:
                self.min_xy = np.minimum(self.min_xy, xy)
                self.max_xy = np.maximum(self.max_xy, xy)
                self.orbit.append(xy.copy())
            if self.hist and (step - self.hist[-1][0]) > 20:
                self.hist.clear()
                self.vel = np.zeros(2)
                self.omega = 0.0
            self.hist.append((step, xy.copy()))
            self._fit_kinematics(step, allow_moving=bool(full_disc))
        return True

    def _fit_kinematics(self, step: int, allow_moving: bool = True):
        recent = [(t, p) for t, p in self.hist if step - t <= 28]
        if len(recent) < 3 or (recent[-1][0] - recent[0][0]) < 4:
            return
        ts = np.array([t - recent[0][0] for t, _ in recent], dtype=float)
        ps = np.array([p for _, p in recent], dtype=float)
        # Require consistent multi-frame displacement of a full disc to declare target moving
        if allow_moving and len(recent) >= 5:
            last3 = np.array([p for _, p in recent[-3:]], dtype=float)
            if float(np.min(np.linalg.norm(last3 - self.anchor, axis=1))) > 0.032:
                self.is_moving = True

        # Weighted linear fit on the newest window (last 18 steps) for current velocity
        sub = [(t, p) for t, p in recent if recent[-1][0] - t <= 18]
        if len(sub) >= 3 and (sub[-1][0] - sub[0][0]) >= 3:
            t_s = np.array([t - sub[0][0] for t, _ in sub], dtype=float)
            p_s = np.array([p for _, p in sub], dtype=float)
            t_c = t_s - t_s.mean()
            denom = float(np.sum(t_c ** 2))
            if denom > 1e-6:
                v = (t_c[:, None] * (p_s - p_s.mean(axis=0))).sum(axis=0) / denom
                if float(np.linalg.norm(v)) < 0.011:  # cap <= 0.5 m/s
                    self.vel = v
                    if allow_moving and len(sub) >= 5 and float(np.linalg.norm(v)) >= 0.0016:
                        self.is_moving = True

        # Estimate turn rate omega if we have enough arc length
        if len(recent) >= 6 and (recent[-1][0] - recent[0][0]) >= 10 and float(np.linalg.norm(self.vel)) >= 0.0012:
            mid = len(recent) // 2
            v1 = self._seg_vel(recent[:mid + 1])
            v2 = self._seg_vel(recent[mid:])
            if v1 is not None and v2 is not None and np.linalg.norm(v1) >= 0.0010 and np.linalg.norm(v2) >= 0.0010:
                dt_mid = 0.5 * (recent[-1][0] + recent[mid][0]) - 0.5 * (recent[mid][0] + recent[0][0])
                if dt_mid >= 3.0:
                    ang1 = float(np.arctan2(v1[1], v1[0]))
                    ang2 = float(np.arctan2(v2[1], v2[0]))
                    d_ang = (ang2 - ang1 + np.pi) % (2 * np.pi) - np.pi
                    self.omega = float(np.clip(d_ang / dt_mid, -0.12, 0.12))

    @staticmethod
    def _seg_vel(pts):
        if len(pts) < 2 or pts[-1][0] == pts[0][0]:
            return None
        ts = np.array([t for t, _ in pts], dtype=float)
        ps = np.array([p for _, p in pts], dtype=float)
        tc = ts - ts.mean()
        denom = float(np.sum(tc ** 2))
        if denom < 1e-6:
            return None
        return (tc[:, None] * (ps - ps.mean(axis=0))).sum(axis=0) / denom

    def predict(self, dt_steps: int, current_step: int | None = None) -> np.ndarray:
        extra = max(0, int(current_step) - self.last_seen_step) if current_step is not None else 0
        dt = max(0, min(extra + int(dt_steps), 25))
        if not self.is_moving or dt == 0:
            return self.pos.copy()
        if abs(self.omega) > 0.003 and len(self.hist) >= 6:
            p = self.pos.copy()
            v = self.vel.copy()
            c, s = float(np.cos(self.omega)), float(np.sin(self.omega))
            R = np.array([[c, -s], [s, c]])
            for _ in range(dt):
                v = R @ v
                p = p + v
            d = p - self.pos
            dn = float(np.linalg.norm(d))
            out = self.pos + d * min(1.0, 0.145 / max(dn, 1e-9))
        else:
            d = self.vel * dt
            dn = float(np.linalg.norm(d))
            out = self.pos + d * min(1.0, 0.145 / max(dn, 1e-9))
        span = self.max_xy - self.min_xy
        if float(np.max(span)) >= 0.08:
            out = np.clip(out, self.min_xy - 0.020, self.max_xy + 0.020)
        return out

    def pick_wait_point(self, current_step: int, lead_steps: int = 22) -> np.ndarray | None:
        if len(self.orbit) < 25:
            return None
        tgt = self.predict(lead_steps, current_step=current_step)
        pts = np.asarray(self.orbit, dtype=float)
        idx = int(np.argmin(np.linalg.norm(pts - tgt, axis=1)))
        return pts[idx].copy()

    def snap_to_orbit(self, xy: np.ndarray, max_dist: float = 0.060) -> np.ndarray:
        """Project a short-horizon prediction onto the nearest observed orbit point to prevent tangent overshoot."""
        xy = np.asarray(xy, dtype=float)
        if len(self.orbit) < 30:
            return xy.copy()
        pts = np.asarray(self.orbit, dtype=float)
        dists = np.linalg.norm(pts - xy, axis=1)
        idx = int(np.argmin(dists))
        if float(dists[idx]) <= max_dist:
            return pts[idx].copy()
        return xy.copy()

    def chord_goal(self, dt_steps: int, current_step: int | None = None) -> np.ndarray:
        p = self.predict(dt_steps, current_step=current_step)
        span = self.max_xy - self.min_xy
        if float(np.min(span)) >= 0.07:
            center = 0.5 * (self.min_xy + self.max_xy)
            return 0.15 * center + 0.85 * p
        return p


class TargetCubePresent(Premise):
    name = "target_cube_present"
    cost = 0
    stale_after = None

    def __init__(self, field_ref: "PickXtimesField"):
        self.f = field_ref

    def check(self, o, step):
        if self.f.phase not in ("pick", "pregrasp"):
            return Check(OK)
        if o.p[2] <= 0.11 or float(np.linalg.norm(o.p[:2] - self.f.cube_xy)) < 0.07:
            return Check(UNKNOWN, "gripper low/near cube")
        sc = self.f.get_scene(o)
        cls = classify_scene(sc, self.f.target_colour)
        near = [c for c in cls["cubes"] if float(np.linalg.norm(np.asarray(c.xy) - self.f.cube_xy)) < 0.05]
        if near:
            self.f.cube_xy = np.asarray(near[0].xy, dtype=float).copy()
            return Check(OK)
        if len(cls["matching"]) == 1:
            self.f.cube_xy = np.asarray(cls["matching"][0].xy, dtype=float).copy()
            return Check(OK)
        return Check(BROKEN, f"target cube not seen near {np.round(self.f.cube_xy, 3).tolist()}")

    def resolve(self, window):
        for _, obs in reversed(window.frames):
            for cam in ("front", "wrist"):
                fr = pg.frame_from_obs(obs, cam)
                if fr.depth is None:
                    continue
                sc = pg.detect(fr, white_balance=True)
                cls = classify_scene(sc, self.f.target_colour)
                if len(cls["matching"]) == 1:
                    return Resolution(True, np.asarray(cls["matching"][0].xy, dtype=float).tolist(), "evidence:colour")
                near = [c for c in cls["cubes"] if float(np.linalg.norm(np.asarray(c.xy) - self.f.cube_xy)) < 0.07]
                if len(near) == 1:
                    return Resolution(True, np.asarray(near[0].xy, dtype=float).tolist(), "evidence:near")
        return None

    def best_guess(self, window):
        return Resolution(True, self.f.cube_xy.tolist(), "best_guess:last_cube_xy")


class TargetPlaceValid(Premise):
    name = "target_place_valid"
    cost = 0
    stale_after = None

    def __init__(self, field_ref: "PickXtimesField"):
        self.f = field_ref

    def check(self, o, step):
        if self.f.phase not in ("place", "place_lower"):
            return Check(OK)
        pred = self.f.target_tracker.predict(0, current_step=step)
        if o.p[2] < 0.14 or float(np.linalg.norm(o.p[:2] - pred)) < 0.085:
            return Check(UNKNOWN, "gripper occluding target")
        occ_lim = 40 if self.f.target_tracker.is_moving else 22
        if self.f.target_tracker.occluded_steps <= occ_lim:
            return Check(OK)
        return Check(BROKEN, f"target disc unseen for {self.f.target_tracker.occluded_steps} steps")

    def resolve(self, window):
        for _, obs in reversed(window.frames):
            for cam in ("front", "wrist"):
                fr = pg.frame_from_obs(obs, cam)
                if fr.depth is None:
                    continue
                sc = pg.detect(fr, white_balance=True)
                cls = classify_scene(sc, self.f.target_colour)
                if len(cls["targets"]) == 1:
                    return Resolution(True, np.asarray(cls["targets"][0].xy, dtype=float).tolist(), f"evidence:{cam}")
        return None

    def best_guess(self, window):
        return Resolution(True, self.f.target_tracker.predict(4, current_step=self.f._last_step).tolist(), "best_guess:predicted_target")


class ButtonValid(Premise):
    name = "button_valid"
    cost = 0
    stale_after = None

    def __init__(self, field_ref: "PickXtimesField"):
        self.f = field_ref

    def check(self, o, step):
        if self.f.phase != "button":
            return Check(OK)
        if o.p[2] < 0.10 or float(np.linalg.norm(o.p[:2] - self.f.button_xy)) < 0.07:
            return Check(UNKNOWN, "gripper near button")
        sc = self.f.get_scene(o)
        cls = classify_scene(sc, self.f.target_colour)
        near = [b for b in cls["buttons"] if float(np.linalg.norm(np.asarray(b.xy) - self.f.button_xy)) < 0.05]
        if near:
            self.f.button_xy = np.asarray(near[0].xy, dtype=float).copy()
            return Check(OK)
        if len(cls["buttons"]) == 1:
            self.f.button_xy = np.asarray(cls["buttons"][0].xy, dtype=float).copy()
            return Check(OK)
        return Check(BROKEN, f"button not seen near {np.round(self.f.button_xy, 3).tolist()}")

    def resolve(self, window):
        for _, obs in reversed(window.frames):
            for cam in ("front", "wrist"):
                fr = pg.frame_from_obs(obs, cam)
                if fr.depth is None:
                    continue
                sc = pg.detect(fr, white_balance=True)
                cls = classify_scene(sc, self.f.target_colour)
                if len(cls["buttons"]) == 1:
                    return Resolution(True, np.asarray(cls["buttons"][0].xy, dtype=float).tolist(), f"evidence:{cam}")
        return None

    def best_guess(self, window):
        return Resolution(True, self.f.button_xy.tolist(), "best_guess:last_button_xy")


class PickXtimesField:
    """Task field for RoboMME-Plus PickXtimes."""

    def __init__(self, ctx, target_colour: str, repeats: int, cube_xy, target_xy, button_xy, non_target_xys,
                 sheet: asr.AnswerSheet, ladder: pr.FallbackLadder):
        self.ctx = ctx
        self.log = ctx.log
        self.target_colour = target_colour
        self.repeats = int(repeats)
        self.cube_xy = np.asarray(cube_xy, dtype=float).copy()
        self.button_xy = np.asarray(button_xy, dtype=float).copy()
        self.non_target_xys = [np.asarray(xy, dtype=float).copy() for xy in non_target_xys]
        self.target_tracker = TargetTracker(np.asarray(target_xy, dtype=float))
        self.sheet = sheet
        self.ladder = ladder
        self.fc = pr.FailureCounter(reperceive_after=2, give_up_after=6, log=ctx.log)

        self.cycle_idx = 0
        self.phase = "pick"  # pick | pregrasp | place | place_lower | retreat | button
        self._changed = True
        self._last_scene_step = -1
        self._last_step = 0
        self._place_start_step = 0
        self._last_scene: pg.Scene | None = None
        self._pick_confirm = 0
        self._in_wk_steps = 0
        self._empty_close_steps = 0
        self._place_wk_steps = 0
        self._button_wk_steps = 0
        self._approach = "top-grasp"
        self._pending_forced = None
        self._last_goal_xy = self.target_tracker.pos.copy()
        self._release_xy = None
        self._retreat_steps = 0
        self._place_steps = 0
        self._pregrasp_hold = 0
        self._pregrasp_wk_steps = 0
        self._retreat_min_steps = 1
        self._pick_closed_steps = 0
        self._pick_peak_z = 0.0
        self._need_pregrasp_lift = False
        self._wait_xy = None
        self._wait_step = -999

        self.monitor = PremiseMonitor(
            [TargetCubePresent(self), TargetPlaceValid(self), ButtonValid(self)],
            step_limit=ctx.step_limit,
            reserve=int(ctx.opts.get("reserve_steps", 180)),
            rebuild=self._rebuild,
            on_resolved=self._resolved,
            log=ctx.log,
            trace=ctx.trace,
        )
        self._stage = self._build_stage()

    def get_scene(self, o) -> pg.Scene:
        if self._last_scene is not None and self._last_scene_step == o.step:
            return self._last_scene
        self._last_scene = pg.detect(pg.frame_from_obs(o, "front"), white_balance=True)
        self._last_scene_step = o.step
        return self._last_scene

    def _pick_prompt(self) -> str:
        if 0 <= self.cycle_idx < 5:
            return f"pick up the {self.target_colour} cube for the {ORDINALS[self.cycle_idx]} time"
        return f"pick up the {self.target_colour} cube"

    def _place_prompt(self) -> str:
        return f"place the {self.target_colour} cube onto the target"

    def _fresh_bumps(self, exclude: str = "", clear_xy: np.ndarray | None = None) -> list[Bump]:
        """Always allocate fresh Bump objects per stage (Stage.__post_init__ mutates kappa)."""
        bumps = []

        def _add(name: str, bxy: np.ndarray, r_xy: float, r_z: float):
            if clear_xy is not None:
                d = float(np.linalg.norm(np.asarray(bxy[:2]) - np.asarray(clear_xy[:2])))
                if d < 0.026:
                    return
                if d < r_xy + 0.026:
                    r_xy = max(0.016, (d - 0.018) / 1.15)
            bumps.append(Bump(name, np.array([bxy[0], bxy[1], 0.025]), np.array([r_xy, r_xy, r_z]), weight=1.2))

        for idx, xy in enumerate(self.non_target_xys):
            _add(f"non_target_{idx}", xy, 0.042, 0.055)
        if exclude != "button":
            _add("button", self.button_xy, 0.052, 0.055)
        if exclude == "button":
            _add("target_cube", self.cube_xy, 0.042, 0.055)
        return bumps

    def _build_stage(self) -> Stage:
        if self.phase == "pick":
            g = np.array([self.cube_xy[0], self.cube_xy[1], 0.11])
            return Stage(
                f"pick_{self.cycle_idx}", g, [0.025, 0.025, 0.035],
                Workspace(g, 0.060, 0.22, guard=0.08),
                self._fresh_bumps(exclude="target_cube", clear_xy=self.cube_xy),
                prompt=self._pick_prompt(), gripper=1.0,
            )
        if self.phase == "pregrasp":
            off = np.array([0.006, 0.0]) if self._approach == "offset-grasp" else np.zeros(2)
            pz = 0.115 if self._need_pregrasp_lift else 0.019
            g = np.array([self.cube_xy[0] + off[0], self.cube_xy[1] + off[1], pz])
            return Stage(
                f"pregrasp_{self.cycle_idx}", g, [0.010, 0.010, 0.010],
                Workspace(g, 0.018, 0.032, guard=0.08),
                self._fresh_bumps(exclude="target_cube", clear_xy=self.cube_xy),
                prompt=self._pick_prompt(), gripper=1.0, transit_z=0.14,
            )
        if self.phase == "place":
            if self.target_tracker.is_moving:
                pxy = self._wait_xy.copy() if self._wait_xy is not None else self.target_tracker.chord_goal(15, current_step=self._last_step)
                self._last_goal_xy = pxy.copy()
                g = np.array([pxy[0], pxy[1], 0.118])
                return Stage(
                    f"place_track_{self.cycle_idx}", g, [0.015, 0.015, 0.018],
                    Workspace(g, 0.014, 0.018),
                    self._fresh_bumps(exclude="target_place", clear_xy=pxy),
                    prompt=self._place_prompt(), gripper=-1.0,
                )
            txy = self.target_tracker.pos
            self._last_goal_xy = txy.copy()
            g = np.array([txy[0], txy[1], 0.11])
            return Stage(
                f"place_{self.cycle_idx}", g, [0.025, 0.025, 0.035],
                Workspace(g, 0.055, 0.22, guard=0.08),
                self._fresh_bumps(exclude="target_place", clear_xy=txy),
                prompt=self._place_prompt(), gripper=-1.0,
            )
        if self.phase == "place_lower":
            pxy = self.target_tracker.predict(3)
            self._last_goal_xy = pxy.copy()
            g = np.array([pxy[0], pxy[1], 0.044])
            return Stage(
                f"place_lower_{self.cycle_idx}", g, [0.015, 0.015, 0.015],
                Workspace(g, 0.018, 0.055),
                self._fresh_bumps(exclude="target_place", clear_xy=pxy),
                prompt=self._place_prompt(), gripper=-1.0,
            )
        if self.phase == "retreat":
            rxy = self._release_xy if self._release_xy is not None else self.target_tracker.pos
            g = np.array([rxy[0], rxy[1], 0.135])
            return Stage(
                f"retreat_{self.cycle_idx}", g, [0.020, 0.020, 0.015],
                Workspace(g, 0.012, 0.015),
                self._fresh_bumps(clear_xy=rxy),
                prompt=self._place_prompt(), gripper=1.0,
            )
        # button
        g = np.array([self.button_xy[0], self.button_xy[1], 0.11])
        return Stage(
            "button", g, [0.025, 0.025, 0.035],
            Workspace(g, 0.055, 0.22, guard=0.08),
            self._fresh_bumps(exclude="button", clear_xy=self.button_xy),
            prompt="press the button to stop", gripper=1.0,
        )

    def _set_phase(self, phase: str):
        self.phase = phase
        if phase == "place":
            self._place_start_step = self._last_step
            self._pending_forced = None
            self.target_tracker.occluded_steps = 0
            if self.target_tracker.is_moving or (self._last_step - self.target_tracker.last_seen_step > 15):
                self.target_tracker.hist.clear()
                self.target_tracker.vel = np.zeros(2)
                self.target_tracker.omega = 0.0
                self.target_tracker.last_seen_step = self._last_step
        self._stage = self._build_stage()
        self._changed = True
        self._pick_confirm = 0
        self._in_wk_steps = 0
        self._empty_close_steps = 0
        self._place_wk_steps = 0
        self._button_wk_steps = 0
        self._retreat_steps = 0
        self._place_steps = 0
        self._pregrasp_hold = 0
        self._pregrasp_wk_steps = 0
        self._retreat_min_steps = 1
        self._pick_closed_steps = 0
        self._pick_peak_z = 0.0
        if phase != 'pregrasp':
            self._need_pregrasp_lift = False
        self._wait_xy = None
        self._wait_step = -999

    def _reperceive_cube(self, o, verify: bool = False):
        sc = self.get_scene(o)
        cls = classify_scene(sc, self.target_colour)
        if not cls["matching"] and o.wrist_depth is not None and o.wrist_extrinsic is not None:
            wsc = pg.detect(pg.frame_from_obs(o, "wrist"), white_balance=True)
            wcls = classify_scene(wsc, self.target_colour)
            if len(wcls["matching"]) == 1:
                self.cube_xy = np.asarray(wcls["matching"][0].xy, dtype=float).copy()
                return
        if verify and cls["cubes"]:
            cand = cls["matching"][0] if cls["matching"] else min(
                cls["cubes"], key=lambda c: float(np.linalg.norm(np.asarray(c.xy) - self.cube_xy)))
            if float(np.linalg.norm(np.asarray(cand.xy) - self.cube_xy)) > 0.10 and not cls["matching"]:
                return
            st, k2 = pr.verify_target(
                self.sheet, cand.id, cls["cubes"], o.rgb,
                f"the {self.target_colour} cube",
                hint=f"candidate {cand.id} ({cand.colour['name']}) near {np.round(self.cube_xy, 3).tolist()}",
                counter=self.fc,
            )
            self._sync_sheet_calls()
            if st in ("confirmed", "replaced") and k2 is not None:
                chosen = next((c for c in cls["cubes"] if c.id == k2), None)
                if chosen is not None:
                    self.cube_xy = np.asarray(chosen.xy, dtype=float).copy()
                    self.non_target_xys = [np.asarray(c.xy, dtype=float).copy() for c in cls["cubes"] if c.id != chosen.id]
                    return
        if len(cls["matching"]) == 1:
            self.cube_xy = np.asarray(cls["matching"][0].xy, dtype=float).copy()
            self.non_target_xys = [np.asarray(c.xy, dtype=float).copy() for c in cls["cubes"] if c.id != cls["matching"][0].id]
        elif cls["cubes"]:
            best = min(cls["cubes"], key=lambda c: float(np.linalg.norm(np.asarray(c.xy) - self.cube_xy)))
            if np.linalg.norm(np.asarray(best.xy) - self.cube_xy) < 0.08:
                self.cube_xy = np.asarray(best.xy, dtype=float).copy()

    def _sync_sheet_calls(self):
        # Record AnswerSheet call count into ctx.calls if any new call occurred
        while len([c for c in self.ctx.calls if c.get("kind", "").startswith("answer_sheet")]) < self.sheet.calls:
            self.ctx.calls.append({"kind": "answer_sheet", "stats": self.sheet.stats()})

    # ---- premise resolution
    def _rebuild(self, window, info):
        text = f"Why: {info['reason']}; broken: {info['broken']}; readings: {info['why']}\n"
        ans, regions = self.ctx.rebuild(window.frames, text)
        if not ans or ans.get("confident") is False:
            return None
        rmap = {r["id"]: r for r in (regions or [])}
        out = {}
        if "target_cube_present" in info["broken"] and ans.get("target_cube_region") in rmap:
            out["target_cube_present"] = Resolution(True, rmap[ans["target_cube_region"]]["centre"][:2], "model")
        if "target_place_valid" in info["broken"] and ans.get("target_place_region") in rmap:
            out["target_place_valid"] = Resolution(True, rmap[ans["target_place_region"]]["centre"][:2], "model")
        if "button_valid" in info["broken"] and ans.get("button_region") in rmap:
            out["button_valid"] = Resolution(True, rmap[ans["button_region"]]["centre"][:2], "model")
        return out or None

    def _resolved(self, name: str, r: Resolution):
        if r.value is None:
            return
        xy = np.asarray(r.value[:2], dtype=float)
        if name == "target_cube_present":
            self.cube_xy = xy
        elif name == "target_place_valid":
            self.target_tracker.pos = xy.copy()
            self.target_tracker.last_seen_step = self._last_step
            self.target_tracker.occluded_steps = 0
            self.target_tracker.hist.clear()
            self.target_tracker.hist.append((self._last_step, xy.copy()))
        elif name == "button_valid":
            self.button_xy = xy
        self._stage = self._build_stage()
        self._changed = True

    # ---- runtime interface
    def stage(self) -> Stage:
        return self._stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def before_query(self, o):
        ev = []
        if self.phase in ("place", "place_lower") and self.target_tracker.is_moving and self._wait_xy is None:
            pxy = self.target_tracker.chord_goal(15, current_step=self._last_step)
            if float(np.linalg.norm(pxy - self._last_goal_xy)) > 0.015:
                self._stage = self._build_stage()
                ev.append(f"target track -> ({pxy[0]:+.3f},{pxy[1]:+.3f})")
        return ev

    def forced_plan(self, o):
        if self._pending_forced is not None:
            fp, self._pending_forced = self._pending_forced, None
            return fp
        return None

    def gripper(self, o, cmd: float) -> float:
        if self.phase == "pick":
            if o.finger < 0.033 and float(np.linalg.norm(o.p[:2] - self.cube_xy)) <= 0.045:
                return -1.0
        if self.phase == "pregrasp":
            if self._need_pregrasp_lift or o.p[2] > 0.045 or self.fc.count(f"cube_{self.cycle_idx}") >= 1:
                return 1.0
        if self.phase in ("place", "place_lower"):
            # Keep cube firmly grasped until squarely over target (<=4.0cm < 5.0cm eval radius)
            if not self.target_tracker.is_moving and self.phase == "place" and self._place_steps >= 6:
                d = float(np.linalg.norm(o.p[:2] - self.target_tracker.pos))
                if d <= 0.040 and o.p[2] <= 0.068:
                    return cmd
            return -1.0
        if self.phase == "retreat":
            if self._retreat_steps < 7 and o.finger < 0.032 and cmd < 0:
                return cmd
            return 1.0
        if self.phase == "button":
            if not self._stage.workspace.contains(o.p):
                return 1.0
        return cmd

    def _make_release_retreat_plan(self, target_xy: np.ndarray, start_p: np.ndarray | None = None, n_desc: int = 4) -> dict:
        tx, ty = float(target_xy[0]), float(target_xy[1])
        pts, grips = [], []
        if start_p is not None and n_desc > 0:
            p0 = np.asarray(start_p, dtype=float)
            p1 = np.array([tx, ty, 0.039])
            for a in np.linspace(1.0 / n_desc, 1.0, n_desc):
                pts.append((p0 + a * (p1 - p0)).tolist())
                grips.append(-1.0)
        else:
            pts.extend([[tx, ty, 0.044], [tx, ty, 0.040], [tx, ty, 0.039]])
            grips.extend([-1.0, -1.0, -1.0])
        pts.extend([[tx, ty, 0.039]] * 6)
        grips.extend([1.0] * 6)
        for z in np.linspace(0.048, 0.138, 11):
            pts.append([tx, ty, float(z)])
            grips.append(1.0)
        pts.extend([[tx, ty, 0.138], [tx, ty, 0.138]])
        grips.extend([1.0, 1.0])
        return {"name": "release_and_retreat", "points": np.array(pts), "grippers": grips}

    def _make_lift_plan(self, start_p: np.ndarray) -> dict:
        px, py, pz = float(start_p[0]), float(start_p[1]), max(0.025, float(start_p[2]))
        pts = [[px, py, float(z)] for z in np.linspace(pz, 0.120, 9)] + [[px, py, 0.120], [px, py, 0.120]]
        grips = [-1.0] * len(pts)
        return {"name": "lift_held", "points": np.array(pts), "grippers": grips}

    def _make_grasp_lift_plan(self, cube_xy: np.ndarray) -> dict:
        cx, cy = float(cube_xy[0]), float(cube_xy[1])
        pts = [
            [cx, cy, 0.024], [cx, cy, 0.019], [cx, cy, 0.019],
            [cx, cy, 0.019], [cx, cy, 0.019], [cx, cy, 0.019], [cx, cy, 0.019],
            [cx, cy, 0.036], [cx, cy, 0.054], [cx, cy, 0.072], [cx, cy, 0.090], [cx, cy, 0.105], [cx, cy, 0.108], [cx, cy, 0.108],
        ]
        grips = [1.0, 1.0] + [-1.0] * (len(pts) - 2)
        return {"name": "grasp_and_lift", "points": np.array(pts), "grippers": grips}

    def _make_button_press_plan(self) -> dict:
        bx, by = float(self.button_xy[0]), float(self.button_xy[1])
        pts = [
            [bx, by, 0.085], [bx, by, 0.072], [bx, by, 0.058], [bx, by, 0.046],
            [bx, by, 0.034], [bx, by, 0.032], [bx, by, 0.032], [bx, by, 0.032],
            [bx, by, 0.032], [bx, by, 0.032],
            [bx, by, 0.060], [bx, by, 0.090],
        ]
        grips = [-1.0] * len(pts)
        return {"name": "contact_press_button", "points": np.array(pts), "grippers": grips}

    def update(self, o):
        self._last_step = o.step
        ev = []
        held = self.phase in ("place", "place_lower")
        # Update scene perception every 2 steps (or every step when tracking moving target during place)
        if o.step % 2 == 0 or (held and self.target_tracker.is_moving):
            sc = self.get_scene(o)
            self.target_tracker.update(o.step, sc, o.p, held_cube=held, cube_xy=self.cube_xy)
            if self.phase in ("pick", "pregrasp") and o.p[2] > 0.13:
                cls = classify_scene(sc, self.target_colour)
                if len(cls["matching"]) == 1:
                    new_xy = np.asarray(cls["matching"][0].xy, dtype=float)
                    if float(np.linalg.norm(new_xy - self.cube_xy)) > 0.015:
                        self.cube_xy = new_xy.copy()
                        self.non_target_xys = [np.asarray(c.xy, dtype=float) for c in cls["cubes"] if c.id != cls["matching"][0].id]
                        self._stage = self._build_stage()

        self.monitor.update(o, o.step)
        if self.monitor.hold:
            return ev

        if self.phase == "pregrasp":
            if self._need_pregrasp_lift:
                if o.p[2] >= 0.095 and o.finger > 0.030:
                    self._reperceive_cube(o, verify=False)
                    self._need_pregrasp_lift = False
                    self._stage = self._build_stage()
                    self._changed = True
            else:
                d_cube = float(np.linalg.norm(o.p[:2] - self.cube_xy))
                if o.finger > 0.030 and d_cube <= 0.016 and o.p[2] <= 0.026:
                    self._pregrasp_hold += 1
                    retry_n = self.fc.count(f"cube_{self.cycle_idx}")
                    if retry_n == 0 and d_cube <= 0.014 and o.p[2] <= 0.025 and (o.cmd_gripper < 0 or o.finger < 0.032):
                        self._set_phase("pick")
                        ev.append("pregrasp closing -> pick")
                        return ev
                    hold_lim = 2 if retry_n >= 1 else (6 if self.cycle_idx >= 1 else 10)
                    if self._pregrasp_hold >= hold_lim:
                        self._pending_forced = self._make_grasp_lift_plan(self.cube_xy)
                        self._set_phase("pick")
                        ev.append("pregrasp grasp primitive -> pick")
                        return ev
                elif o.finger > 0.030 and self._stage.workspace.contains(o.p):
                    self._pregrasp_wk_steps += 1
                    if self._pregrasp_wk_steps >= 24:
                        self._pending_forced = self._make_grasp_lift_plan(self.cube_xy)
                        self._set_phase("pick")
                        ev.append("pregrasp stall -> grasp primitive")
                        return ev

        if self.phase == "pick":
            # Require tcp z > 0.078 so cube center cleanly clears RoboMME z > 0.050 threshold
            grasped = (o.p[2] > 0.078) and (0.009 < o.finger < 0.034)
            if grasped:
                self.fc.success(f"cube_{self.cycle_idx}")
                self._set_phase("place")
                ev.append(f"picked cube ({self.cycle_idx + 1}/{self.repeats})")
                return ev

            # Prevent policy from re-lowering an already-grasped cube after lifting past z=0.050
            if 0.009 < o.finger < 0.034:
                self._pick_peak_z = max(self._pick_peak_z, float(o.p[2]))
                if self._pick_peak_z >= 0.050 and float(o.p[2]) < self._pick_peak_z - 0.005:
                    self._pending_forced = self._make_lift_plan(o.p)
                    self._changed = True
                    self._pick_peak_z = 0.0
                    self._pick_closed_steps = 0
                    ev.append("pick lift dip -> lift held primitive")
                    return ev
            else:
                self._pick_peak_z = 0.0

            # Detect hover stall or empty grasp close inside W_k
            if self._stage.workspace.contains(o.p):
                if o.cmd_gripper < 0 and o.finger < 0.009:
                    self._empty_close_steps += 1
                else:
                    self._empty_close_steps = 0
                if 0.009 < o.finger < 0.034 and o.p[2] <= 0.078:
                    self._pick_closed_steps += 1
                    if self._pick_closed_steps >= 18:
                        self._pending_forced = self._make_lift_plan(o.p)
                        self._changed = True
                        self._pick_closed_steps = 0
                        self._pick_peak_z = 0.0
                        ev.append("pick closed stall -> lift held primitive")
                        return ev
                else:
                    self._pick_closed_steps = 0
                if o.finger > 0.032:
                    self._in_wk_steps += 1

                if self._empty_close_steps >= 5 or self._in_wk_steps >= 45:
                    why = "closed empty" if self._empty_close_steps >= 5 else "hover stall"
                    act = self.fc.fail(f"cube_{self.cycle_idx}", self._approach, why)
                    self._reperceive_cube(o, verify=(act == "reperceive"))
                    self._approach = self.fc.next_approach(
                        f"cube_{self.cycle_idx}", ["top-grasp", "offset-grasp", "slow-descent"]
                    )
                    self._need_pregrasp_lift = (why == "closed empty")
                    self._set_phase("pregrasp")
                    ev.append(f"pick retry ({why} -> {self._approach})")
                    return ev

        elif self.phase in ("place", "place_lower"):
            self._place_steps += 1
            # Check early drop while still carrying above table
            if o.p[2] > 0.075 and (o.finger < 0.009 or o.finger > 0.035):
                self._reperceive_cube(o, verify=False)
                self._set_phase("pick")
                ev.append("dropped early -> re-pick")
                return ev

            if self.target_tracker.is_moving:
                n_desc = 8 if o.p[2] > 0.132 else 6
                pred_int = self.target_tracker.predict(n_desc + 2, current_step=o.step)
                d_pred = float(np.linalg.norm(o.p[:2] - pred_int))
                tt = self.target_tracker
                kin_ok = (len(tt.hist) >= 8) and ((tt.hist[-1][0] - tt.hist[0][0]) >= 10) and (tt.hist[0][0] >= self._place_start_step) and (float(np.linalg.norm(tt.vel)) >= 0.0008)
                fresh_ok = kin_ok and (tt.last_seen_step >= self._place_start_step + 4) and (tt.occluded_steps <= 10)
                if self._place_steps >= 14 and fresh_ok and d_pred <= 0.040 and o.p[2] <= 0.175:
                    if self._wait_xy is not None:
                        pred_int = self.target_tracker.snap_to_orbit(pred_int, max_dist=0.045)
                    self._release_xy = pred_int.copy()
                    self.cube_xy = pred_int.copy()
                    self._pending_forced = self._make_release_retreat_plan(pred_int, start_p=o.p, n_desc=n_desc)
                    self._set_phase("retreat")
                    self._retreat_min_steps = n_desc + 16
                    ev.append(f"moving target release at ({pred_int[0]:+.3f},{pred_int[1]:+.3f})")
                    return ev
                # Latch a stationary wait point ON the observed orbit once enough samples exist
                if self._wait_xy is None or (o.step - self._wait_step) >= 160:
                    wp = self.target_tracker.pick_wait_point(o.step, lead_steps=22)
                    if wp is not None:
                        self._wait_xy = wp
                        self._wait_step = o.step
                        self._stage = self._build_stage()
                        self._changed = True
                        ev.append(f"wait on orbit ({wp[0]:+.3f},{wp[1]:+.3f})")
                        return ev
                if self._wait_xy is None:
                    lead_xy = self.target_tracker.chord_goal(15, current_step=o.step)
                    d_shift = float(np.linalg.norm(lead_xy - self._last_goal_xy))
                    if o.step % 2 == 0 and d_shift > 0.020:
                        self._stage = self._build_stage()
                        if d_shift > 0.080:
                            self._changed = True
                            ev.append("redirect to moving target")
                            return ev
            else:
                txy = self.target_tracker.pos
                d = float(np.linalg.norm(o.p[:2] - txy))
                if self._place_steps >= 6 and o.finger > 0.033 and d <= 0.042 and o.p[2] <= 0.072:
                    self._release_xy = txy.copy()
                    self.cube_xy = txy.copy()
                    self._set_phase("retreat")
                    ev.append("policy released on target -> retreat")
                    return ev
                if self.phase == "place_lower" and d <= 0.025 and o.p[2] <= 0.054:
                    self._release_xy = txy.copy()
                    self.cube_xy = txy.copy()
                    self._pending_forced = self._make_release_retreat_plan(txy)
                    self._set_phase("retreat")
                    self._retreat_min_steps = 16
                    ev.append("field release on target -> retreat")
                    return ev
                if self.phase == "place" and self._stage.workspace.contains(o.p):
                    self._place_wk_steps += 1
                    if self._place_wk_steps >= 40:
                        self._set_phase("place_lower")
                        ev.append("place hover stall -> field lower")
                        return ev

        elif self.phase == "retreat":
            self._retreat_steps += 1
            if (o.p[2] >= 0.112 and o.finger > 0.037 and self._retreat_steps >= self._retreat_min_steps) or self._retreat_steps >= 42:
                # Re-verify placement if front view clearly shows cube missed the target disc
                sc = self.get_scene(o)
                cls = classify_scene(sc, self.target_colour)
                if len(cls["targets"]) == 1 and len(cls["matching"]) == 1:
                    t_xy = np.asarray(cls["targets"][0].xy, dtype=float)
                    c_xy = np.asarray(cls["matching"][0].xy, dtype=float)
                    if float(np.linalg.norm(c_xy - t_xy)) > 0.052 and cls["targets"][0].area >= 0.0032:
                        self.cube_xy = c_xy.copy()
                        self._set_phase("pick")
                        ev.append("placement missed target -> retry cycle")
                        return ev
                self.cycle_idx += 1
                if len(cls["matching"]) == 1:
                    self.cube_xy = np.asarray(cls["matching"][0].xy, dtype=float).copy()
                if self.cycle_idx >= self.repeats:
                    self._set_phase("button")
                    ev.append(f"all {self.repeats} cycles done -> button")
                else:
                    self._set_phase("pick")
                    ev.append(f"retreat done -> cycle {self.cycle_idx + 1}/{self.repeats}")
                return ev

        elif self.phase == "button":
            if self._stage.workspace.contains(o.p):
                if o.p[2] > 0.052:
                    self._button_wk_steps += 1
                else:
                    self._button_wk_steps = 0
                if self._button_wk_steps >= 45:
                    self._pending_forced = self._make_button_press_plan()
                    self._changed = True
                    self._button_wk_steps = 0
                    ev.append("button hover stall -> contact press")
                    return ev

        return ev

    def ledger(self) -> dict:
        return {
            "phase": self.phase,
            "cycle": f"{self.cycle_idx}/{self.repeats}",
            "target_moving": self.target_tracker.is_moving,
            "stage": self._stage.name,
            "premises": self.monitor.ledger(),
            "retry": self.fc.summary(),
            "fallback": self.ladder.counts(),
            "answer_sheet": self.sheet.stats(),
        }


def build_plus(ctx):
    """Build PickXtimes field using geometry-first detection, evidence checks, and AnswerSheet/compile fallback."""
    colour, repeats, inst_ok, inst_why = parse_instruction(ctx.instruction)
    fr0 = pg.Frame(
        rgb=ctx.reset["rgb"],
        depth=ctx.reset["depth"],
        extrinsic=np.asarray(ctx.reset["extrinsic"], dtype=float),
        K=None,
        q=np.asarray(ctx.reset["joints"], dtype=float),
        eef=np.concatenate([np.asarray(ctx.reset["eef"], dtype=float)[:3], np.zeros(3)]),
        finger=float(ctx.reset["finger"] or 0.04),
        cam="front",
        step=0,
    )
    sc0, cls0 = detect_and_classify(fr0, colour)

    sheet = asr.AnswerSheet(
        max_calls=int(ctx.opts.get("max_model_calls", 6)),
        max_seconds=280,
        timeout=95,
        retries=0,
        cache_dir=ctx.out / "looks",
        log=ctx.log,
    )
    ladder = pr.FallbackLadder(log=ctx.log)

    # Check initial scene evidence
    cubes = cls0["cubes"]
    targets = cls0["targets"]
    buttons = cls0["buttons"]
    matching = cls0["matching"]

    ev_cube = ec.Evidence(
        matching[0] if len(matching) == 1 else None,
        (inst_ok, inst_why),
        ec.count_plausible(len(cubes), lo=1, hi=12, what="cubes"),
        ec.count_plausible(len(matching), expected=1, tol=0, what=f"{colour} cube"),
        ec.sizes_consistent([c.area for c in cubes], rel_tol=0.65, what="cube footprints"),
    )
    ev_target = ec.Evidence(
        targets[0] if len(targets) == 1 else None,
        ec.count_plausible(len(targets), expected=1, tol=0, what="target disc"),
    )
    ev_button = ec.Evidence(
        buttons[0] if len(buttons) == 1 else None,
        ec.count_plausible(len(buttons), expected=1, tol=0, what="button"),
    )

    compiled = None
    if ev_cube.uncertain or ev_target.uncertain or ev_button.uncertain:
        if ctx.skill is not None:
            compiled = ctx.compile(retries=0)

    rmap = {r["id"]: r for r in (ctx.regions or [])}

    # Resolve target cube via FallbackLadder
    def _ask_cube():
        if compiled and compiled.get("confident") and compiled.get("target_cube_region") in rmap:
            m = _match_region_to_geo(rmap[compiled["target_cube_region"]], sc0.objects)
            if m is not None:
                return asr.Answer(True, [m.id], "high", "from compile", 0.0)
        return sheet.ask(
            f"Which numbered object is the {colour or 'target'} cube requested by: {ctx.instruction}?",
            sc0.objects, fr0.rgb, n_answers=1,
            hint=f"matching colour candidates: {[c.id for c in matching]}",
        )

    def _heur_cube():
        if matching:
            return matching[0]
        if cubes:
            return cubes[0]
        return None

    d_cube = ladder.decide(
        "target_cube", needs_memory=False, evidence=ev_cube,
        ask=_ask_cube, heuristic=_heur_cube, heuristic_keeps_memory=True,
    )
    if isinstance(d_cube.value, list) and d_cube.value:
        target_cube = sc0.by_id(d_cube.value[0])
    else:
        target_cube = d_cube.value

    # Resolve target place via FallbackLadder
    def _ask_target():
        if compiled and compiled.get("confident") and compiled.get("target_place_region") in rmap:
            m = _match_region_to_geo(rmap[compiled["target_place_region"]], sc0.objects)
            if m is not None:
                return asr.Answer(True, [m.id], "high", "from compile", 0.0)
        return sheet.ask(
            "Which numbered object is the flat thin target disc onto which the cube must be placed?",
            sc0.objects, fr0.rgb, n_answers=1,
            hint=f"flat disc candidates: {[t.id for t in targets]}",
        )

    def _heur_target():
        if targets:
            return targets[0]
        cands = [o for o in sc0.objects if target_cube is None or o.id != target_cube.id]
        return min(cands, key=lambda o: o.top) if cands else None

    d_targ = ladder.decide(
        "target_place", needs_memory=False, evidence=ev_target,
        ask=_ask_target, heuristic=_heur_target, heuristic_keeps_memory=True,
    )
    if isinstance(d_targ.value, list) and d_targ.value:
        target_place = sc0.by_id(d_targ.value[0])
    else:
        target_place = d_targ.value

    # Resolve button via FallbackLadder
    def _ask_button():
        if compiled and compiled.get("confident") and compiled.get("button_region") in rmap:
            m = _match_region_to_geo(rmap[compiled["button_region"]], sc0.objects)
            if m is not None:
                return asr.Answer(True, [m.id], "high", "from compile", 0.0)
        return sheet.ask(
            "Which numbered object is the circular stop button?",
            sc0.objects, fr0.rgb, n_answers=1,
            hint=f"button candidates: {[b.id for b in buttons]}",
        )

    def _heur_button():
        if buttons:
            return buttons[0]
        used = {x.id for x in (target_cube, target_place) if x is not None}
        cands = [o for o in sc0.objects if o.id not in used]
        return max(cands, key=lambda o: o.area) if cands else None

    d_btn = ladder.decide(
        "button", needs_memory=False, evidence=ev_button,
        ask=_ask_button, heuristic=_heur_button, heuristic_keeps_memory=True,
    )
    if isinstance(d_btn.value, list) and d_btn.value:
        button_obj = sc0.by_id(d_btn.value[0])
    else:
        button_obj = d_btn.value

    if repeats is None and compiled and isinstance(compiled.get("repeats"), int) and compiled["repeats"] >= 1:
        repeats = compiled["repeats"]
    if colour is None:
        colour = target_cube.colour["name"] if target_cube is not None else "green"
    if repeats is None:
        repeats = 1

    if target_cube is None or target_place is None or button_obj is None:
        raise RuntimeError(f"missing scene objects: cube={target_cube}, target={target_place}, button={button_obj}")

    non_target_xys = [
        o.xy for o in cubes
        if o.id not in (target_cube.id, target_place.id, button_obj.id)
    ]
    ctx.log(
        f"px_plus build: colour={colour} repeats={repeats} cube={np.round(target_cube.xy,3).tolist()} "
        f"target={np.round(target_place.xy,3).tolist()} button={np.round(button_obj.xy,3).tolist()} "
        f"non_targets={len(non_target_xys)} fallback={ladder.counts()}"
    )
    return PickXtimesField(
        ctx, colour, repeats, target_cube.xy, target_place.xy, button_obj.xy, non_target_xys, sheet, ladder
    )
