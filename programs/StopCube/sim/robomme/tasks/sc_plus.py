"""Compass2 Tier-2 (v3) task field for RoboMME StopCube.

Geometry-first perception + online harmonic-motion cube tracking + precise
channel-potential button press. Zero VLM calls on clean scenes; frugal fallback
only if evidence checks fail.
"""
from __future__ import annotations

import re
from collections import deque

import numpy as np
from scipy import ndimage

import perception
from field import Stage, Workspace
from tasks.evidence_check import Evidence, count_plausible
from tasks.premises import BROKEN, OK, UNKNOWN, Check, Premise, PremiseMonitor, Resolution
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="StopCube",
    build_plus="tasks.sc_plus:build_plus",
    robot="gripper",
    skill=None,
    opts={
        "max_model_calls": 2,
        "hover_z": 0.058,
        "press_z": 0.018,
        "retreat_z": 0.180,
        "lead_steps": 4.5,
        "btn_offset_x": -0.004,
        "btn_offset_y": 0.002,
    },
)

_ORDINAL_MAP = {
    "first": 1, "1st": 1, "one": 1,
    "second": 2, "2nd": 2, "two": 2,
    "third": 3, "3rd": 3, "three": 3,
    "fourth": 4, "4th": 4, "four": 4,
    "fifth": 5, "5th": 5, "five": 5,
    "sixth": 6, "6th": 6, "six": 6,
    "seventh": 7, "7th": 7, "seven": 7,
    "eighth": 8, "8th": 8, "eight": 8,
    "ninth": 9, "9th": 9, "nine": 9,
    "tenth": 10, "10th": 10, "ten": 10,
}


def parse_target_count(instruction: str) -> int | None:
    """Extract target crossing count N from StopCube instruction."""
    low = (instruction or "").lower()
    m = re.search(r"for\s+the\s+([a-z0-9]+)\s+time", low)
    if m:
        tok = m.group(1)
        if tok in _ORDINAL_MAP:
            return _ORDINAL_MAP[tok]
        m2 = re.match(r"(\d+)", tok)
        if m2:
            return int(m2.group(1))
    for word, val in _ORDINAL_MAP.items():
        if re.search(rf"\b{re.escape(word)}\b", low):
            return val
    m3 = re.search(r"\b(\d+)(?:st|nd|rd|th)?\s+time", low)
    if m3:
        return int(m3.group(1))
    return None


def detect_initial_scene(rgb: np.ndarray, depth: np.ndarray, extrinsic: np.ndarray,
                         K: np.ndarray | None = None) -> dict:
    """Detect target disc, button candidates, and initial cube from reset RGB-D."""
    K_use = perception.K_DEFAULT if K is None else K
    regs = perception.detect_regions(rgb, depth, extrinsic, K_use)

    # Target disc: flat-ish purple/magenta ring, top_z ~ 0.017m, half_extent ~ 0.035m
    tgts = [r for r in regs if 0.008 < r.top_z < 0.025 and max(r.half_extent[:2]) > 0.025]
    if not tgts:
        tgts = [r for r in regs if r.colour in ("purple", "magenta") and r.top_z < 0.026]
    tgts.sort(key=lambda r: (
        r.colour in ("purple", "magenta"),
        0.012 < r.top_z < 0.022,
        r.n_pixels,
    ), reverse=True)

    # Raised candidates (button + cube): top_z ~ 0.032-0.034m
    raised = [r for r in regs if 0.024 < r.top_z < 0.050]
    btns = [r for r in raised if r.colour in ("grey", "white", "black")]
    if not btns:
        btns = list(raised)
    btns.sort(key=lambda r: (
        r.n_pixels > 170,
        abs(r.centre[1]) < 0.25,
        r.centre[0] < -0.10,
        float(np.mean(r.rgb)),
        r.top_z,
    ), reverse=True)

    tgt_xy = np.array(tgts[0].centre[:2], dtype=float) if tgts else None
    btn_xy = np.array(btns[0].centre[:2], dtype=float) if btns else None
    btn_candidates = [np.array(r.centre[:2], dtype=float) for r in btns]

    # Initial cube: raised region farthest from chosen button
    cube_xy = None
    if btn_xy is not None:
        others = [r for r in raised if np.linalg.norm(np.array(r.centre[:2]) - btn_xy) > 0.05]
        if others:
            others.sort(key=lambda r: r.n_pixels, reverse=True)
            cube_xy = np.array(others[0].centre[:2], dtype=float)

    return {
        "target_xy": tgt_xy,
        "button_xy": btn_xy,
        "button_candidates": btn_candidates,
        "cube_xy": cube_xy,
        "n_targets": len(tgts),
        "n_buttons": len(btns),
        "regions": regs,
    }


def detect_cube_xy(depth: np.ndarray, extrinsic: np.ndarray,
                   btn_xy: np.ndarray, tcp_xy: np.ndarray,
                   prev_xy: np.ndarray | None = None,
                   K: np.ndarray | None = None) -> np.ndarray | None:
    """Fast depth-first cube centroid detector, masking button and gripper."""
    K_use = perception.K_DEFAULT if K is None else K
    world = perception.backproject(depth, extrinsic, K_use)
    x = world[..., 0]
    y = world[..., 1]
    z = world[..., 2]

    d_btn = np.hypot(x - btn_xy[0], y - btn_xy[1])
    d_tcp = np.hypot(x - tcp_xy[0], y - tcp_xy[1])
    mask = (
        np.isfinite(z)
        & (z > 0.023)
        & (z < 0.052)
        & (x > -0.36)
        & (d_btn > 0.055)
        & (d_tcp > 0.065)
    )
    if int(mask.sum()) < 15:
        return None

    lbl, n_comp = ndimage.label(mask)
    if n_comp == 1:
        return np.array([float(np.median(x[mask])), float(np.median(y[mask]))], dtype=float)

    best_xy = None
    best_score = -1e9
    for cid in range(1, n_comp + 1):
        cm = lbl == cid
        cnt = int(cm.sum())
        if cnt < 15 or cnt > 500:
            continue
        cxy = np.array([float(np.median(x[cm])), float(np.median(y[cm]))], dtype=float)
        if prev_xy is not None:
            dist = float(np.linalg.norm(cxy - prev_xy))
            if dist > 0.12:
                continue
            score = -dist * 100.0 + min(cnt, 250) * 0.01
        else:
            score = float(cnt)
        if score > best_score:
            best_score = score
            best_xy = cxy
    return best_xy


def _linear_path(p0: np.ndarray, p1: np.ndarray, step_size: float = 0.020) -> list[np.ndarray]:
    """Interpolate Cartesian waypoints from p0 to p1 with bounded step size."""
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    dist = float(np.linalg.norm(p1 - p0))
    n = max(1, int(np.ceil(dist / step_size)))
    return [p0 + (i / n) * (p1 - p0) for i in range(1, n + 1)]


class ButtonStationaryPremise(Premise):
    """Verify during early steps that the chosen button candidate is stationary, not a grey cube."""

    name = "button_stationary"
    cost = 0
    stale_after = None

    def __init__(self, btn_xy: np.ndarray, candidates: list[np.ndarray]):
        self.btn_xy = np.asarray(btn_xy, dtype=float).copy()
        self.candidates = [np.asarray(c, dtype=float).copy() for c in candidates]
        self.verified = len(self.candidates) <= 1

    def check(self, o, step):
        if self.verified or step < 4:
            return Check(OK)
        world = perception.backproject(o.depth, o.extrinsic, perception.K_DEFAULT)
        x, y, z = world[..., 0], world[..., 1], world[..., 2]
        # Check if pixels around btn_xy still have raised height (0.024 < z < 0.052)
        near = np.isfinite(z) & (np.hypot(x - self.btn_xy[0], y - self.btn_xy[1]) < 0.032) & (z > 0.024) & (z < 0.052)
        # Skip if TCP is already occluding the button
        if np.linalg.norm(o.p[:2] - self.btn_xy) < 0.07 and o.p[2] < 0.25:
            return Check(UNKNOWN, "gripper above button")
        if int(near.sum()) >= 30:
            self.verified = True
            return Check(OK)
        return Check(BROKEN, f"button candidate at {self.btn_xy.round(3).tolist()} moved away")

    def resolve(self, window):
        if not window.frames:
            return None
        _, o = window.frames[-1]
        world = perception.backproject(o.depth, o.extrinsic, perception.K_DEFAULT)
        x, y, z = world[..., 0], world[..., 1], world[..., 2]
        for cand in self.candidates:
            if np.linalg.norm(cand - self.btn_xy) < 0.04:
                continue
            near = np.isfinite(z) & (np.hypot(x - cand[0], y - cand[1]) < 0.032) & (z > 0.024) & (z < 0.052)
            if int(near.sum()) >= 30:
                self.btn_xy = cand.copy()
                self.verified = True
                return Resolution(True, cand.tolist(), "stationary_candidate")
        return None

    def best_guess(self, window):
        self.verified = True
        return Resolution(True, self.btn_xy.tolist(), "best_guess:keep")


class StopCubeField:
    """Channel-potential field with online harmonic-motion cube tracking for StopCube."""

    def __init__(self, ctx, target_xy: np.ndarray, button_xy: np.ndarray,
                 target_n: int, button_candidates: list[np.ndarray],
                 init_cube_xy: np.ndarray | None = None):
        self.ctx = ctx
        self.log = ctx.log
        self.opts = ctx.opts

        self.target_xy = np.asarray(target_xy, dtype=float)
        self.raw_btn_xy = np.asarray(button_xy, dtype=float)
        self.btn_offset = np.array([
            float(self.opts.get("btn_offset_x", -0.004)),
            float(self.opts.get("btn_offset_y", 0.002)),
        ], dtype=float)
        self.press_xy = self.raw_btn_xy + self.btn_offset
        self.target_n = int(target_n)

        self.hover_z = float(self.opts.get("hover_z", 0.058))
        self.press_z = float(self.opts.get("press_z", 0.018))
        self.retreat_z = float(self.opts.get("retreat_z", 0.180))
        self.lead_steps = float(self.opts.get("lead_steps", 4.5))

        # Cube tracking state
        self.prev_cube_xy: np.ndarray | None = None if init_cube_xy is None else np.asarray(init_cube_xy, dtype=float)
        self.axis_u: np.ndarray | None = None
        if self.prev_cube_xy is not None:
            vec = self.target_xy - self.prev_cube_xy
            nrm = float(np.linalg.norm(vec))
            if nrm > 0.05:
                self.axis_u = vec / nrm

        self.s_hist: deque[tuple[int, float]] = deque(maxlen=12)
        self.xy_hist: deque[tuple[int, np.ndarray]] = deque(maxlen=12)
        self.side: int = -1          # -1 means s < 0 side, +1 means s > 0 side
        self.crossings_done: int = 0
        self.crossing_steps: list[int] = []
        self.last_cross_step: int = -100
        self.press_triggered_step: int | None = None
        self.press_attempts: int = 0
        self.stop_dist_mm: float | None = None

        # Stage machine: 0=approach, 1=hover, 2=press, 3=retreat
        self.phase = "approach"
        self._changed = True
        self._stages = self._make_stages()

        self._btn_premise = ButtonStationaryPremise(self.raw_btn_xy, button_candidates)
        self.monitor = PremiseMonitor(
            [self._btn_premise],
            step_limit=ctx.step_limit,
            reserve=60,
            rebuild=self._rebuild,
            on_resolved=self._resolved,
            log=ctx.log,
            trace=ctx.trace,
        )

        self.log(
            f"StopCubeField init: N={self.target_n} target={self.target_xy.round(3).tolist()} "
            f"btn={self.raw_btn_xy.round(3).tolist()} press_xy={self.press_xy.round(3).tolist()} "
            f"hover_z={self.hover_z} press_z={self.press_z} lead={self.lead_steps}"
        )

    def _make_stages(self):
        hover_g = np.array([self.press_xy[0], self.press_xy[1], self.hover_z])
        press_g = np.array([self.press_xy[0], self.press_xy[1], self.press_z])
        retreat_g = np.array([self.press_xy[0], self.press_xy[1], self.retreat_z])
        return {
            "approach": Stage("approach", hover_g, [0.015, 0.015, 0.02],
                              Workspace(hover_g, 0.04, self.hover_z + 0.04), [],
                              prompt=self.ctx.instruction, gripper=-1.0),
            "hover": Stage("hover", hover_g, [0.015, 0.015, 0.015],
                           Workspace(hover_g, 0.03, self.hover_z + 0.03), [],
                           prompt=self.ctx.instruction, gripper=-1.0),
            "press": Stage("press", press_g, [0.015, 0.015, 0.015],
                           Workspace(press_g, 0.03, self.hover_z + 0.02), [],
                           prompt=self.ctx.instruction, gripper=-1.0),
            "retreat": Stage("retreat", retreat_g, [0.02, 0.02, 0.03],
                             Workspace(retreat_g, 0.05, self.retreat_z + 0.05), [],
                             prompt=self.ctx.instruction, gripper=-1.0),
        }

    def _rebuild(self, window, info):
        return None

    def _resolved(self, name, r: Resolution):
        if name == "button_stationary" and r.value is not None:
            self.raw_btn_xy = np.asarray(r.value, dtype=float)
            self.press_xy = self.raw_btn_xy + self.btn_offset
            self._stages = self._make_stages()
            self.phase = "approach"
            self._changed = True
            self.log(f"StopCubeField switched button to {self.raw_btn_xy.round(3).tolist()}")

    # ---- runtime interface
    def stage(self):
        return self._stages[self.phase]

    def stage_changed(self):
        c, self._changed = self._changed, False
        return c

    def gripper(self, o, cmd):
        return -1.0

    def forced_plan(self, o):
        hover_p = np.array([self.press_xy[0], self.press_xy[1], self.hover_z])
        press_p = np.array([self.press_xy[0], self.press_xy[1], self.press_z])
        retreat_p = np.array([self.press_xy[0], self.press_xy[1], self.retreat_z])

        if self.phase == "approach":
            # Fast straight descent to hover_p: 2.5cm/step down to z=0.10, then 1.4cm/step to hover_z
            dist_xy = float(np.linalg.norm(o.p[:2] - hover_p[:2]))
            dist_z = abs(float(o.p[2]) - self.hover_z)
            if dist_xy < 0.012 and dist_z < 0.012:
                self.phase = "hover"
                self._changed = True
                return {"name": "hover hold", "points": [hover_p] * 4, "grippers": [-1.0] * 4}
            if o.p[2] > 0.12:
                mid = np.array([hover_p[0], hover_p[1], 0.10])
                pts = _linear_path(o.p, mid, step_size=0.025) + _linear_path(mid, hover_p, step_size=0.014)
            else:
                pts = _linear_path(o.p, hover_p, step_size=0.014)
            # Keep plan chunks bounded so update() stays responsive
            pts = pts[:8]
            return {"name": "approach button", "points": pts, "grippers": [-1.0] * len(pts)}

        if self.phase == "hover":
            # Short 4-step hold; cleared immediately by stage_changed() when press triggers
            return {"name": "hover above button", "points": [hover_p] * 4, "grippers": [-1.0] * 4}

        if self.phase == "press":
            # Crisp 4-step descent + 6-step hold at press_z to ensure button latches
            zs = np.linspace(min(float(o.p[2]), self.hover_z), self.press_z, 5)[1:]
            pts = [np.array([self.press_xy[0], self.press_xy[1], float(z)]) for z in zs]
            pts.extend([press_p] * 6)
            return {"name": "press button contact", "points": pts, "grippers": [-1.0] * len(pts)}

        if self.phase == "retreat":
            if float(o.p[2]) < self.retreat_z - 0.012:
                pts = _linear_path(o.p, retreat_p, step_size=0.018)
                return {"name": "retreat from button", "points": pts, "grippers": [-1.0] * len(pts)}
            return {"name": "retreat hold", "points": [retreat_p] * 8, "grippers": [-1.0] * 8}

        return None

    def _estimate_velocity_s(self) -> float | None:
        """Estimate signed velocity ds/dt (m/step) from recent s_hist using linear fit."""
        if len(self.s_hist) < 3:
            return None
        pts = list(self.s_hist)[-4:]
        ts = np.array([p[0] for p in pts], dtype=float)
        ss = np.array([p[1] for p in pts], dtype=float)
        if ts[-1] - ts[0] < 1.0:
            return None
        t_mean = ts.mean()
        s_mean = ss.mean()
        denom = float(np.sum((ts - t_mean) ** 2))
        if denom < 1e-9:
            return None
        return float(np.sum((ts - t_mean) * (ss - s_mean)) / denom)

    def _update_cube_tracking(self, o) -> list[str]:
        ev = []
        cxy = detect_cube_xy(o.depth, o.extrinsic, self.raw_btn_xy, o.p[:2], self.prev_cube_xy)
        if cxy is None:
            return ev

        self.prev_cube_xy = cxy
        self.xy_hist.append((o.step, cxy))

        # Initialize or refine axis_u when cube is far from target
        rel = cxy - self.target_xy
        dist_tgt = float(np.linalg.norm(rel))
        if self.axis_u is None and dist_tgt > 0.08:
            # Point axis_u from initial cube position toward target so initial s < 0
            self.axis_u = -rel / dist_tgt
            self.side = -1

        if self.axis_u is None:
            return ev

        s = float(np.dot(rel, self.axis_u))
        self.s_hist.append((o.step, s))

        # Crossing detection with hysteresis:
        # Must visit |s| > 0.08 on a side, then cross s = 0
        if self.side == -1 and s >= 0.0 and (o.step - self.last_cross_step) > 15:
            self.crossings_done += 1
            self.last_cross_step = o.step
            self.crossing_steps.append(o.step)
            ev.append(f"crossing #{self.crossings_done} at step {o.step} (s={s:+.3f}, d={dist_tgt*1000:.1f}mm)")
            self.side = 0
        elif self.side == 1 and s <= 0.0 and (o.step - self.last_cross_step) > 15:
            self.crossings_done += 1
            self.last_cross_step = o.step
            self.crossing_steps.append(o.step)
            ev.append(f"crossing #{self.crossings_done} at step {o.step} (s={s:+.3f}, d={dist_tgt*1000:.1f}mm)")
            self.side = 0

        # Arm side once cube moves clearly away from target
        if self.side == 0:
            if s > 0.08:
                self.side = 1
            elif s < -0.08:
                self.side = -1

        # Trigger press when approaching the N-th crossing
        if self.phase in ("approach", "hover") and self.crossings_done == self.target_n - 1:
            v_s = self._estimate_velocity_s()
            approaching = (v_s is not None) and (s * v_s < 0.0) and (abs(v_s) > 0.002)
            if approaching and abs(s) < 0.16:
                eta = -s / v_s
                # Only trigger if already near hover XY (or close enough to press)
                hover_ready = (
                    np.linalg.norm(o.p[:2] - self.press_xy) < 0.025
                    and float(o.p[2]) < self.hover_z + 0.035
                )
                if hover_ready and eta <= self.lead_steps:
                    self.phase = "press"
                    self._changed = True
                    self.press_triggered_step = o.step
                    self.press_attempts += 1
                    ev.append(
                        f"trigger press #{self.press_attempts} at step {o.step}: "
                        f"s={s:+.4f} v_s={v_s:+.4f} eta={eta:.2f}<=lead={self.lead_steps}"
                    )
        return ev

    def update(self, o):
        ev = []
        self.monitor.update(o, o.step)

        # Transition approach -> hover as soon as we reach hover pose
        if self.phase == "approach":
            hover_p = np.array([self.press_xy[0], self.press_xy[1], self.hover_z])
            if np.linalg.norm(o.p - hover_p) < 0.015:
                self.phase = "hover"
                self._changed = True
                ev.append(f"hover ready at step {o.step} (p={o.p.round(3).tolist()})")

        ev.extend(self._update_cube_tracking(o))

        # Transition press -> retreat once we have reached press_z and held briefly
        if self.phase == "press" and self.press_triggered_step is not None:
            dt_press = o.step - self.press_triggered_step
            if float(o.p[2]) <= self.press_z + 0.012 and dt_press >= 7:
                if self.prev_cube_xy is not None:
                    self.stop_dist_mm = round(float(np.linalg.norm(self.prev_cube_xy - self.target_xy) * 1000.0), 1)
                self.phase = "retreat"
                self._changed = True
                ev.append(f"press done at step {o.step} (z={o.p[2]:.3f}, d_cube={self.stop_dist_mm}mm)")
            elif dt_press >= 14:
                self.phase = "retreat"
                self._changed = True
                ev.append(f"press timeout -> retreat at step {o.step} (z={o.p[2]:.3f})")

        return ev

    def ledger(self):
        return {
            "stage": self.phase,
            "target_n": self.target_n,
            "crossings_done": self.crossings_done,
            "crossing_steps": self.crossing_steps,
            "press_triggered_step": self.press_triggered_step,
            "press_attempts": self.press_attempts,
            "stop_dist_mm": self.stop_dist_mm,
            "premises": self.monitor.ledger(),
        }


def build_plus(ctx):
    """Build StopCubeField from reset RGB-D and task instruction (0 VLM calls on clean scenes)."""
    o0 = ctx.episode.obs
    det = detect_initial_scene(o0.rgb, o0.depth, o0.extrinsic, perception.K_DEFAULT)
    target_n = parse_target_count(ctx.instruction)

    ev = Evidence(
        det,
        count_plausible(det["n_targets"], lo=1, hi=2, what="target_disc"),
        count_plausible(det["n_buttons"], lo=1, hi=3, what="button"),
        (target_n is not None, [] if target_n is not None else [f"unparsed count in {ctx.instruction!r}"]),
    )
    if ev.uncertain:
        ctx.log(f"StopCube evidence uncertain: {ev.reasons}")

    if det["target_xy"] is None or det["button_xy"] is None or target_n is None:
        raise RuntimeError(f"StopCube build_plus missing required detections: {ev.reasons}")

    return StopCubeField(
        ctx=ctx,
        target_xy=det["target_xy"],
        button_xy=det["button_xy"],
        target_n=target_n,
        button_candidates=det["button_candidates"],
        init_cube_xy=det["cube_xy"],
    )
