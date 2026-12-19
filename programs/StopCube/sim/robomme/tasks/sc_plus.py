"""StopCube task field for Compass2 (Tier 1, zero runtime VLM calls).

Task: "press the button to stop the cube just as it reaches the target for the <ordinal> time".
There is no conditioning video. At reset (t = 0) we compile the static scene from front RGB-D using
geometry-first perception (`plus_geo.detect`):
  - Target disk: lowest object on the table (top ~ 0.015 m, area ~ 42 cm^2).
  - Button: largest object among taller objects (top ~ 0.033 m, area ~ 46-53 cm^2), refined to its
    top-face cap centroid for sub-centimetre XY accuracy.
  - Moving cube: smaller tall object (top ~ 0.030 m, area ~ 17-21 cm^2).

During execution:
  1. `approach`: move the closed gripper straight to a low hover pose (`z_hover = 0.058 m`) above the
     button cap using `forced_plan`.
  2. `hover`: hold steady above the button while tracking the cube every step along the signed 1D
     axis from initial cube position through the target (`s = (cube_xy - tgt_xy) . u_axis`).
     Count zero-crossings of `s(t)`. On the approach to the N-th crossing (`crossings == N - 1` and
     `s * v_s < 0`), predict time-to-arrival `dt = -s / v_s` and trigger `press` with lead time
     matched to descent + PD lag.
  3. `press`: descend vertically onto the button cap (`z_cmd = 0.006 m`, matching expert preload) and
     hold briefly so the button triggers cleanly right at `s = 0`.
  4. `lift`: lift back to `z = 0.155 m`.
  5. `verify` / `done`: confirm the cube stopped moving. If it is still moving (missed button),
     `FailureCounter` selects a small XY retry offset and re-arms for the next crossing.
"""
from __future__ import annotations

import re

import numpy as np

from field import Bump, Stage, Workspace
from tasks import plus_geo
from tasks.plus_retry import FailureCounter
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="StopCube",
    build_plus="tasks.sc_plus:build_plus",
    robot="gripper",
    skill=None,
    opts={"max_model_calls": 0},
)

_ORDINALS = {
    "first": 1, "once": 1, "1st": 1,
    "second": 2, "twice": 2, "2nd": 2,
    "third": 3, "3rd": 3,
    "fourth": 4, "4th": 4,
    "fifth": 5, "5th": 5,
    "sixth": 6, "6th": 6,
    "seventh": 7, "7th": 7,
    "eighth": 8, "8th": 8,
    "ninth": 9, "9th": 9,
    "tenth": 10, "10th": 10,
}

# Kinematics / timing parameters derived from offline analysis of all 25 training demonstrations.
Z_HOVER = 0.058          # m; low hover ~2.5 cm above button cap top (0.033 m) for 3-4 step press
Z_PRESS = 0.006          # m; downward PD preload matching expert z_cmd (hard stop at ~0.024 m)
Z_LIFT = 0.155           # m; post-press lift height (expert ends at ~0.150 m)
APPROACH_STEP = 0.015    # m/step; matches expert transit speed (median 15.9 mm/step)
PRESS_STEP = 0.012       # m/step; crisp vertical press descent
LIFT_STEP = 0.010        # m/step; smooth vertical retreat
TRIGGER_Z = 0.026        # m; measured TCP z where button activates and cube stops
PD_LAG_STEPS = 1.5       # steps; measured PD tracking lag during vertical descent
PRESS_HOLD_STEPS = 5     # steps to hold at Z_PRESS before lifting
RETRY_OFFSETS = (
    (0.0, 0.0),
    (-0.006, 0.0),
    (0.006, 0.0),
    (0.0, -0.006),
    (0.0, 0.006),
)


def parse_target_count(instruction: str) -> int:
    """Extract the target crossing count N from a StopCube instruction string."""
    s = (instruction or "").lower()
    for word, val in _ORDINALS.items():
        if re.search(rf"\b{re.escape(word)}\b", s):
            return val
    m = re.search(r"\b(\d+)(?:st|nd|rd|th)?\s+time\b", s)
    if m:
        return max(1, int(m.group(1)))
    m2 = re.search(r"\b(\d+)\b", s)
    if m2:
        return max(1, int(m2.group(1)))
    return 2


def refine_button_cap_xy(depth, extrinsic, K, coarse_xy, plane=(0.0, 0.0, 0.0), radius: float = 0.055) -> np.ndarray:
    """Refine button XY to the centroid of its top cap face (top 2.5 mm of the button)."""
    coarse = np.asarray(coarse_xy, dtype=float)[:2]
    world = plus_geo.backproject(depth, extrinsic, K)
    fin = np.all(np.isfinite(world), axis=-1)
    near = fin & (np.linalg.norm(world[..., :2] - coarse, axis=-1) < radius)
    if near.sum() < 10:
        return coarse.copy()
    pts = world[near]
    a, b, c = plane
    h = pts[:, 2] - (a * pts[:, 0] + b * pts[:, 1] + c)
    h_top = float(np.quantile(h, 0.98))
    top_pts = pts[h > h_top - 0.0025]
    if len(top_pts) >= 5:
        return np.asarray(top_pts[:, :2].mean(axis=0), dtype=float)
    cap_pts = pts[h > h_top - 0.008]
    if len(cap_pts) >= 5:
        return np.asarray(cap_pts[:, :2].mean(axis=0), dtype=float)
    return coarse.copy()


def compile_scene(frame: plus_geo.Frame) -> dict:
    """Compile the StopCube scene at reset (t = 0) into button, target, cube, axis, and table plane."""
    sc = plus_geo.detect(frame)
    objs = list(sc.objects)
    if len(objs) < 3:
        # Include any non-tall dropped objects if detection was slightly conservative
        objs = objs + [o for o in sc.dropped if o.kind != "tall"]
    if len(objs) < 3:
        raise RuntimeError(f"StopCube compile expected >=3 objects, found {len(objs)}")

    # 1. Target disk: lowest object (top ~ 0.015 m, well below cube/button ~ 0.030-0.033 m).
    low_cands = [o for o in objs if o.top < 0.022]
    if low_cands:
        tgt = min(low_cands, key=lambda o: abs(o.area - 0.0042) + (0.0 if o.colour.get("name") == "purple" else 0.002))
    else:
        tgt = min(objs, key=lambda o: o.top)

    rest = [o for o in objs if o.id != tgt.id]
    # 2. Button: largest footprint among remaining tall objects (area ~ 46-53 cm^2 vs cube ~ 17-21 cm^2).
    btn = max(rest, key=lambda o: o.area)
    # 3. Cube: smallest remaining object (or second largest if >3 objects, closest to 19 cm^2).
    cube_cands = [o for o in rest if o.id != btn.id]
    cube = min(cube_cands, key=lambda o: abs(o.area - 0.0019))

    btn_xy = refine_button_cap_xy(frame.depth, frame.extrinsic, frame.K, btn.xy, plane=sc.plane)
    tgt_xy = np.asarray(tgt.xy, dtype=float)[:2]
    cube_xy = np.asarray(cube.xy, dtype=float)[:2]

    vec = tgt_xy - cube_xy
    dist0 = float(np.linalg.norm(vec))
    if dist0 < 0.02:
        u_axis = np.array([0.0, 1.0], dtype=float)
    else:
        u_axis = vec / dist0

    return {
        "button_xy": btn_xy,
        "button_coarse_xy": np.asarray(btn.xy, dtype=float)[:2],
        "button_top": float(btn.top),
        "target_xy": tgt_xy,
        "target_top": float(tgt.top),
        "cube_xy0": cube_xy,
        "cube_top": float(cube.top),
        "u_axis": u_axis,
        "s0": float((cube_xy - tgt_xy) @ u_axis),
        "plane": tuple(float(x) for x in sc.plane),
        "n_objects": len(sc.objects),
    }


def detect_cube_xy(depth, extrinsic, K, plane, btn_xy, tcp_p=None, prev_xy=None,
                   x_range=(-0.44, 0.40), y_range=(-0.45, 0.45)) -> np.ndarray | None:
    """Fast per-step cube XY localization from front depth (~1 ms/frame)."""
    if depth is None or extrinsic is None:
        return None
    world = plus_geo.backproject(depth, extrinsic, K)
    fin = np.all(np.isfinite(world), axis=-1)
    a, b, c = plane
    h = world[..., 2] - (a * world[..., 0] + b * world[..., 1] + c)
    m = (
        fin
        & (h > 0.021) & (h < 0.042)
        & (world[..., 0] > x_range[0]) & (world[..., 0] < x_range[1])
        & (world[..., 1] > y_range[0]) & (world[..., 1] < y_range[1])
    )
    m &= (np.linalg.norm(world[..., :2] - btn_xy, axis=-1) > 0.065)
    if tcp_p is not None and float(tcp_p[2]) < 0.22:
        m &= (np.linalg.norm(world[..., :2] - np.asarray(tcp_p[:2], dtype=float), axis=-1) > 0.065)

    pts = world[m]
    if len(pts) < 4:
        return None
    if prev_xy is not None:
        sub = pts[np.linalg.norm(pts[:, :2] - prev_xy, axis=1) < 0.08]
        if len(sub) >= 3:
            pts = sub
    return np.median(pts[:, :2], axis=0).astype(float)


class CubeMotionTracker:
    """Tracks the moving cube along its signed 1D axis through the target and counts crossings."""

    def __init__(self, tgt_xy, cube_xy0, u_axis, btn_xy, plane, K=None):
        self.tgt_xy = np.asarray(tgt_xy, dtype=float)[:2]
        self.u_axis = np.asarray(u_axis, dtype=float)[:2]
        self.btn_xy = np.asarray(btn_xy, dtype=float)[:2]
        self.plane = tuple(float(x) for x in plane)
        self.K = K

        self.cube_xy = np.asarray(cube_xy0, dtype=float)[:2]
        s0 = float((self.cube_xy - self.tgt_xy) @ self.u_axis)
        self.s = s0
        self.last_side = -1 if s0 <= 0.0 else 1
        self.crossings = 0
        self.crossing_steps: list[int] = []
        self.last_crossing_step = -100
        self.lost_steps = 0
        self.history: list[tuple[int, float]] = [(0, s0)]

    def update(self, step: int, depth, extrinsic, tcp_p=None) -> tuple[float, float | None, bool]:
        """Update tracker with a new front depth frame.

        Returns:
            (s, v_s, crossed): signed position along axis (m), smoothed velocity (m/step or None),
            and whether a new target zero-crossing was recorded on this step.
        """
        prev = self.cube_xy if self.lost_steps < 5 else None
        xy = detect_cube_xy(depth, extrinsic, self.K, self.plane, self.btn_xy, tcp_p=tcp_p, prev_xy=prev)
        if xy is None:
            self.lost_steps += 1
            return self.s, self.velocity(), False

        self.lost_steps = 0
        self.cube_xy = xy
        s = float((xy - self.tgt_xy) @ self.u_axis)
        self.s = s
        self.history.append((int(step), s))
        if len(self.history) > 16:
            self.history.pop(0)

        crossed = False
        # Zero-crossing with 4 mm deadband and 10-step refractory window
        if step - self.last_crossing_step >= 10:
            if self.last_side < 0 and s > 0.004:
                self.last_side = 1
                self.crossings += 1
                self.last_crossing_step = int(step)
                self.crossing_steps.append(int(step))
                crossed = True
            elif self.last_side > 0 and s < -0.004:
                self.last_side = -1
                self.crossings += 1
                self.last_crossing_step = int(step)
                self.crossing_steps.append(int(step))
                crossed = True

        return s, self.velocity(), crossed

    def velocity(self, window: int = 5) -> float | None:
        """Signed velocity ds/dt (m/step) estimated via linear fit over the last `window` samples."""
        if len(self.history) < 3:
            return None
        pts = self.history[-window:]
        ts = np.array([p[0] for p in pts], dtype=float)
        ss = np.array([p[1] for p in pts], dtype=float)
        dt = ts - ts.mean()
        denom = float(dt @ dt)
        if denom < 1e-9:
            return None
        return float((dt @ (ss - ss.mean())) / denom)

    def time_to_target(self) -> float | None:
        """Predicted steps until s(t) reaches 0 when approaching the target, else None."""
        v = self.velocity()
        if v is None or abs(v) < 0.0015:
            return None
        # Approaching target iff s and v have opposite signs
        if self.s * v >= 0.0:
            return None
        return float(-self.s / v)

    def is_stopped(self, window: int = 6, max_span: float = 0.004) -> bool:
        """True if the cube's signed position stayed within `max_span` over the last `window` samples."""
        if len(self.history) < window:
            return False
        ss = [p[1] for p in self.history[-window:]]
        return (max(ss) - min(ss)) < max_span


def _line_points(start: np.ndarray, goal: np.ndarray, step_size: float, max_steps: int | None = None) -> np.ndarray:
    """Linearly spaced waypoints from `start` toward `goal` at spacing `<= step_size`."""
    start = np.asarray(start, dtype=float)
    goal = np.asarray(goal, dtype=float)
    dist = float(np.linalg.norm(goal - start))
    if dist < 1e-4:
        return goal[None].copy()
    n = max(1, int(np.ceil(dist / step_size)))
    if max_steps is not None:
        n_exec = min(n, max_steps)
        fracs = np.arange(1, n_exec + 1, dtype=float) / n
    else:
        fracs = np.arange(1, n + 1, dtype=float) / n
    return start[None] + fracs[:, None] * (goal - start)[None]


class StopCubeField:
    """Task field for StopCube."""

    def __init__(self, ctx, compiled: dict, target_count: int):
        self.ctx = ctx
        self.log = getattr(ctx, "log", None)
        self.compiled = compiled
        self.target_count = int(target_count)
        self.base_btn_xy = np.asarray(compiled["button_xy"], dtype=float).copy()
        self.btn_xy = self.base_btn_xy.copy()
        self.tgt_xy = np.asarray(compiled["target_xy"], dtype=float).copy()
        self.plane = tuple(compiled["plane"])

        K = None
        if isinstance(getattr(ctx, "reset", None), dict):
            K = ctx.reset.get("intrinsics")
        self.tracker = CubeMotionTracker(
            tgt_xy=self.tgt_xy,
            cube_xy0=compiled["cube_xy0"],
            u_axis=compiled["u_axis"],
            btn_xy=self.base_btn_xy,
            plane=self.plane,
            K=K,
        )
        self.failures = FailureCounter(reperceive_after=2, give_up_after=len(RETRY_OFFSETS), log=self.log)
        self.retry_offset_idx = 0

        self.phase = "approach"     # approach -> hover -> press -> lift -> verify -> done
        self._changed = True
        self._press_start_step = -1
        self._press_plan_issued = False
        self._press_low_steps = 0
        self._lift_start_step = -1
        self._verify_start_step = -1
        self.trigger_step: int | None = None
        self.press_attempts = 0
        self.events: list[str] = []

        self._stage = self._build_stage()

    def _lead_steps(self, z_now: float) -> float:
        """Expected steps from triggering `press` at `z_now` until button activation at `TRIGGER_Z`."""
        return max(0.0, (float(z_now) - TRIGGER_Z) / PRESS_STEP) + PD_LAG_STEPS

    def _set_phase(self, new_phase: str, step: int) -> None:
        self.phase = new_phase
        self._changed = True
        if new_phase == "press":
            self._press_start_step = int(step)
            self._press_plan_issued = False
            self._press_low_steps = 0
            self.trigger_step = int(step)
            self.press_attempts += 1
        elif new_phase == "lift":
            self._lift_start_step = int(step)
        elif new_phase == "verify":
            self._verify_start_step = int(step)
        self._stage = self._build_stage()

    def _build_stage(self) -> Stage:
        bx, by = float(self.btn_xy[0]), float(self.btn_xy[1])
        tx, ty = float(self.tgt_xy[0]), float(self.tgt_xy[1])
        prompt = self.ctx.instruction or "press the button"
        tgt_bump = Bump("target_disk", np.array([tx, ty, 0.015]), np.array([0.045, 0.045, 0.030]))

        if self.phase == "approach":
            g = np.array([bx, by, Z_HOVER])
            return Stage("approach", g, [0.02, 0.02, 0.02], Workspace(g, 0.03, Z_HOVER + 0.04), [tgt_bump],
                         prompt=prompt, gripper=-1.0, transit_z=0.18)
        if self.phase == "hover":
            g = np.array([bx, by, Z_HOVER])
            return Stage("hover", g, [0.015, 0.015, 0.015], Workspace(g, 0.025, Z_HOVER + 0.03), [tgt_bump],
                         prompt=prompt, gripper=-1.0, transit_z=0.15)
        if self.phase == "press":
            g = np.array([bx, by, Z_PRESS])
            return Stage("press", g, [0.012, 0.012, 0.015], Workspace(np.array([bx, by, 0.03]), 0.04, 0.10), [],
                         prompt=prompt, gripper=-1.0, floor_z=0.004)
        if self.phase == "lift":
            g = np.array([bx, by, Z_LIFT])
            return Stage("lift", g, [0.02, 0.02, 0.02], Workspace(g, 0.04, 0.25), [],
                         prompt=prompt, gripper=-1.0)
        # verify / done
        g = np.array([bx, by, Z_LIFT])
        return Stage(self.phase, g, [0.02, 0.02, 0.02], Workspace(g, 0.04, 0.25), [],
                     prompt=prompt, gripper=-1.0)

    def _should_trigger_press(self, o) -> tuple[bool, str]:
        """Decide whether to trigger the vertical button press on this step."""
        if self.tracker.crossings < self.target_count - 1:
            return False, ""
        # Already on or past the target crossing count (e.g. if approach finished right as crossing happened)
        if self.tracker.crossings >= self.target_count and abs(self.tracker.s) < 0.03:
            return True, f"immediate press at crossing {self.tracker.crossings} (s={self.tracker.s*100:.1f}cm)"

        if self.tracker.crossings == self.target_count - 1:
            # Must not trigger while still leaving the previous crossing
            if o.step - self.tracker.last_crossing_step < 10:
                return False, ""
            dt = self.tracker.time_to_target()
            if dt is None:
                return False, ""
            lead = self._lead_steps(o.p[2])
            if abs(self.tracker.s) < 0.14 and (dt <= lead or abs(self.tracker.s) < 0.015):
                return True, f"predictive press (dt={dt:.2f} <= lead={lead:.2f}, s={self.tracker.s*100:.1f}cm)"
        return False, ""

    # ---- runtime interface
    def stage(self) -> Stage:
        return self._stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def forced_plan(self, o):
        bx, by = float(self.btn_xy[0]), float(self.btn_xy[1])
        p = np.asarray(o.p, dtype=float)

        if self.phase == "approach":
            goal = np.array([bx, by, Z_HOVER])
            pts = _line_points(p, goal, APPROACH_STEP, max_steps=16)
            return {"name": "approach button", "points": pts, "grippers": [-1.0] * len(pts)}

        if self.phase == "hover":
            goal = np.array([bx, by, Z_HOVER])
            pts = np.repeat(goal[None], 4, axis=0)
            return {"name": "hover over button", "points": pts, "grippers": [-1.0] * len(pts)}

        if self.phase == "press":
            if self._press_plan_issued:
                # Hold down if still in press phase
                pts = np.repeat(np.array([[bx, by, Z_PRESS]]), 2, axis=0)
                return {"name": "press button contact hold", "points": pts, "grippers": [-1.0] * len(pts)}
            self._press_plan_issued = True
            start_press = np.array([bx, by, float(p[2])])
            down = _line_points(start_press, np.array([bx, by, Z_PRESS]), PRESS_STEP)
            hold = np.repeat(np.array([[bx, by, Z_PRESS]]), PRESS_HOLD_STEPS, axis=0)
            pts = np.vstack([down, hold])
            return {"name": "press button contact", "points": pts, "grippers": [-1.0] * len(pts)}

        if self.phase == "lift":
            goal = np.array([bx, by, Z_LIFT])
            pts = _line_points(p, goal, LIFT_STEP, max_steps=16)
            return {"name": "lift off button", "points": pts, "grippers": [-1.0] * len(pts)}

        # verify / done: hold lifted pose cleanly
        goal = np.array([bx, by, Z_LIFT])
        pts = np.repeat(goal[None], 8, axis=0)
        return {"name": f"hold {self.phase}", "points": pts, "grippers": [-1.0] * len(pts)}

    def gripper(self, o, cmd: float) -> float:
        return -1.0

    def update(self, o) -> list[str]:
        ev: list[str] = []
        s, _v, crossed = self.tracker.update(o.step, o.depth, o.extrinsic, tcp_p=o.p)
        if crossed:
            msg = f"crossing {self.tracker.crossings}/{self.target_count} (s={s*100:+.1f}cm)"
            ev.append(msg)
            self.events.append(f"step {o.step}: {msg}")

        p = np.asarray(o.p, dtype=float)
        xy_err = float(np.linalg.norm(p[:2] - self.btn_xy))

        if self.phase == "approach":
            # Allow direct press if already aligned in XY and N-th arrival is imminent (e.g. N=1 fast cube)
            if xy_err < 0.018 and p[2] < 0.16:
                trig, why = self._should_trigger_press(o)
                if trig:
                    self._set_phase("press", o.step)
                    ev.append(f"approach->press: {why}")
                    return ev
            if xy_err < 0.012 and abs(p[2] - Z_HOVER) < 0.012 and o.finger < 0.010:
                self._set_phase("hover", o.step)
                ev.append(f"reached hover (xy_err={xy_err*100:.2f}cm, z={p[2]:.3f})")
                return ev

        elif self.phase == "hover":
            trig, why = self._should_trigger_press(o)
            if trig:
                self._set_phase("press", o.step)
                ev.append(f"hover->press: {why}")
                return ev

        elif self.phase == "press":
            if p[2] < 0.030:
                self._press_low_steps += 1
            elapsed = o.step - self._press_start_step
            if self._press_low_steps >= PRESS_HOLD_STEPS or elapsed >= 14:
                self._set_phase("lift", o.step)
                ev.append(f"press->lift (low_steps={self._press_low_steps}, z={p[2]:.3f})")
                return ev

        elif self.phase == "lift":
            elapsed = o.step - self._lift_start_step
            if p[2] >= Z_LIFT - 0.015 or elapsed >= 20:
                self._set_phase("verify", o.step)
                ev.append(f"lift->verify (z={p[2]:.3f})")
                return ev

        elif self.phase == "verify":
            elapsed = o.step - self._verify_start_step
            if self.tracker.is_stopped():
                self._set_phase("done", o.step)
                ev.append(f"cube stopped at s={self.tracker.s*100:+.1f}cm -> done")
                return ev
            if elapsed >= 12:
                # Cube is still moving: retry with next small XY offset on next crossing
                act = self.failures.fail("button", approach=self.retry_offset_idx, why="cube still moving")
                nxt = self.failures.next_approach("button", list(range(len(RETRY_OFFSETS))))
                if act != "give_up" and nxt is not None:
                    self.retry_offset_idx = int(nxt)
                    off = np.asarray(RETRY_OFFSETS[self.retry_offset_idx], dtype=float)
                    self.btn_xy = self.base_btn_xy + off
                    self.target_count = self.tracker.crossings + 1
                    self._set_phase("approach", o.step)
                    ev.append(f"retry button press with offset={off.tolist()} for crossing {self.target_count}")
                else:
                    self._set_phase("done", o.step)
                    ev.append("button retries exhausted -> done")
                return ev

        return ev

    def ledger(self) -> dict:
        return {
            "phase": self.phase,
            "target_count": self.target_count,
            "crossings": self.tracker.crossings,
            "crossing_steps": list(self.tracker.crossing_steps),
            "trigger_step": self.trigger_step,
            "press_attempts": self.press_attempts,
            "button_xy": np.round(self.btn_xy, 4).tolist(),
            "target_xy": np.round(self.tgt_xy, 4).tolist(),
            "final_s_cm": round(self.tracker.s * 100.0, 2),
            "retries": self.failures.summary(),
        }


def build_plus(ctx) -> StopCubeField:
    """Build the StopCube field from the reset observation (zero VLM calls)."""
    reset = ctx.reset
    fr0 = plus_geo.Frame(
        rgb=reset["rgb"],
        depth=reset["depth"],
        extrinsic=np.asarray(reset["extrinsic"], dtype=float),
        K=reset.get("intrinsics"),
        q=reset.get("joints"),
        eef=reset.get("eef"),
        finger=reset.get("finger") if reset.get("finger") is not None else 0.04,
        cam="front",
        step=0,
    )
    compiled = compile_scene(fr0)
    target_count = parse_target_count(ctx.instruction)
    if getattr(ctx, "log", None):
        ctx.log(
            f"StopCube compiled: N={target_count}, btn={np.round(compiled['button_xy'], 4).tolist()}, "
            f"tgt={np.round(compiled['target_xy'], 4).tolist()}, cube0={np.round(compiled['cube_xy0'], 4).tolist()}"
        )
    return StopCubeField(ctx, compiled, target_count)
