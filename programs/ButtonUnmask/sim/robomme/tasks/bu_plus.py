"""Compass2 Tier 2 (v3) task field for regular RoboMME task ButtonUnmask.

Task structure (from train H5 demos):
  - At step 0 (reset), the scene has 1 grey button and 3 colored cubes (red, green, blue).
  - At step 32, white containers spawn over the cubes (plus 0/2/4 empty distractor containers
    for easy/medium/hard).
  - Instruction:
      easy/medium: "first press the button, then pick up the container hiding the <c1> cube"
      hard:        "first press the button, then pick up the container hiding the <c1> cube,
                    finally pick up another container hiding the <c2> cube"
  - Method:
      1. Geometry-first + color-first perception at step 0 records the button and all 3 colored
         cube positions with 0 VLM calls.
      2. Channel-potential stage guides the closed gripper to press the button (after step 35
         so containers have spawned) and retreat.
      3. After button retreat, live geometry detects all white containers to build non-target
         Bumps and refine target container xy.
      4. For each target color in order:
           - channel transit to pre-grasp (z=0.125) over target container (avoiding non-target Bumps),
           - frozen pi0.5 executes contact grasping inside tight Workspace W_k (r=0.045, z_max=0.145),
             with FailureCounter escalating retries (re-scan + full prompt -> field contact fallback),
           - channel lift (forced_plan, preserving grasp orientation, gripper locked closed) to z=0.215m,
           - for multi-target (hard) episodes: hold at z=0.215m, putdown, release, retreat,
             then repeat for the second target container.
"""
from __future__ import annotations

import re
from typing import Optional

import numpy as np

from field import Bump, Stage, Workspace
from tasks import plus_geo
from tasks.plus_retry import FailureCounter
from tasks.premises import BROKEN, OK, UNKNOWN, Check, Premise, PremiseMonitor, Resolution
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="ButtonUnmask",
    build_plus="tasks.bu_plus:build_plus",
    robot="gripper",
    skill=None,
    opts={"max_model_calls": 2},
)

# Calibrated camera-perspective offsets from train H5 demos (front camera looks from +x to -x):
BTN_GEO_OFFSET = np.array([-0.009, 0.002])
CUBE_TO_CONT_OFFSET = np.array([-0.006, 0.002])

COLOR_RE = re.compile(r"\b(red|green|blue|yellow|orange|purple|cyan)\s+cube\b")


def parse_target_colors(instruction: str) -> list[str]:
    """Extract ordered target cube colors from the ButtonUnmask instruction."""
    if not instruction:
        return []
    return COLOR_RE.findall(instruction.lower())


def _color_mask(rgb: np.ndarray, color: str) -> np.ndarray:
    """Simple robust RGB mask for the primary RoboMME cube colors."""
    r = rgb[..., 0].astype(np.int32)
    g = rgb[..., 1].astype(np.int32)
    b = rgb[..., 2].astype(np.int32)
    if color == "red":
        return (r > 130) & (r - g > 55) & (r - b > 55)
    if color == "green":
        return (g > 110) & (g - r > 45) & (g - b > 45)
    if color == "blue":
        return (b > 120) & (b - r > 55) & (b - g > 45)
    if color == "yellow":
        return (r > 150) & (g > 140) & (b < 90) & (np.abs(r - g) < 50)
    if color == "orange":
        return (r > 170) & (g > 80) & (g < 165) & (b < 80)
    if color == "purple":
        return (r > 100) & (b > 110) & (g < 90)
    if color == "cyan":
        return (g > 130) & (b > 130) & (r < 90)
    return np.zeros(rgb.shape[:2], dtype=bool)


def _fallback_color_xy(rgb: np.ndarray, depth: np.ndarray, extrinsic: np.ndarray, K: Optional[np.ndarray],
                       color: str) -> Optional[np.ndarray]:
    """Direct RGB-mask + depth backprojection fallback for a single colored cube."""
    mask = _color_mask(rgb, color)
    if int(mask.sum()) < 8:
        return None
    pts = plus_geo.backproject(depth, extrinsic, K)
    sel = pts[mask]
    ok = np.isfinite(sel).all(axis=1) & (sel[:, 2] > 0.003) & (sel[:, 2] < 0.07)
    sel = sel[ok]
    if len(sel) < 5:
        return None
    return np.median(sel[:, :2], axis=0)


def detect_initial_scene(rgb: np.ndarray, depth: np.ndarray, extrinsic: np.ndarray,
                         K: Optional[np.ndarray], q: Optional[np.ndarray],
                         target_colors: list[str]) -> tuple[Optional[np.ndarray], dict[str, np.ndarray], list[dict]]:
    """Detect button xy and colored cube xy at step 0 using geometry-first + color backup."""
    fr = plus_geo.Frame(
        rgb=rgb,
        depth=np.asarray(depth, dtype=np.float64),
        extrinsic=np.asarray(extrinsic, dtype=float),
        K=None if K is None else np.asarray(K, dtype=float),
        q=None if q is None else np.asarray(q, dtype=float),
    )
    sc = plus_geo.detect(fr)
    cubes: dict[str, np.ndarray] = {}
    grey_cands: list[plus_geo.GeoObject] = []
    raw_objs = []
    for o in sc.objects:
        cname = (o.colour or {}).get("name", "unknown")
        xy = np.asarray(o.xy, dtype=float)
        raw_objs.append({"colour": cname, "xy": xy.round(4).tolist(), "top": round(float(o.top), 4)})
        if cname in ("red", "green", "blue", "yellow", "orange", "purple", "cyan"):
            if cname not in cubes:
                cubes[cname] = xy
        elif cname in ("grey", "white", "silver", "black"):
            grey_cands.append(o)

    for c in target_colors:
        if c not in cubes:
            xy = _fallback_color_xy(rgb, depth, extrinsic, K, c)
            if xy is not None:
                cubes[c] = xy

    btn_xy = None
    if grey_cands:
        grey_cands.sort(key=lambda o: (abs(o.top - 0.033) + 0.5 * abs(o.xy[1]) + 0.3 * max(0.0, o.xy[0] + 0.12)))
        btn_xy = np.asarray(grey_cands[0].xy, dtype=float)
    else:
        non_cube = [o for o in sc.objects if (o.colour or {}).get("name") not in ("red", "green", "blue")]
        if non_cube:
            non_cube.sort(key=lambda o: float(np.linalg.norm(np.asarray(o.xy) - np.array([-0.19, 0.0]))))
            btn_xy = np.asarray(non_cube[0].xy, dtype=float)

    return btn_xy, cubes, raw_objs


def detect_containers(o) -> list[np.ndarray]:
    """Detect white containers on the table from a live StepObs (top > 0.048m)."""
    try:
        fr = plus_geo.frame_from_obs(o)
        sc = plus_geo.detect(fr)
    except Exception:
        return []
    out = []
    for obj in sc.objects:
        if 0.048 <= obj.top <= 0.11 and obj.area >= 0.0015:
            out.append(np.asarray(obj.xy, dtype=float))
    return out


class ContainerAtTarget(Premise):
    """Lightweight premise: verify a container is still near the active target xy when unobstructed."""
    name = "container_at_target"
    cost = 0
    stale_after = None

    def __init__(self, get_state):
        self._get_state = get_state

    def check(self, o, step):
        active, target_xy = self._get_state()
        if not active or target_xy is None or step < 40:
            return Check(UNKNOWN, "not checking yet")
        if o.p[2] < 0.16 or np.linalg.norm(o.p[:2] - target_xy) < 0.07:
            return Check(UNKNOWN, "arm near target")
        conts = detect_containers(o)
        if not conts:
            return Check(UNKNOWN, "no containers visible")
        d = min(float(np.linalg.norm(c - target_xy)) for c in conts)
        if d <= 0.055:
            return Check(OK)
        return Check(BROKEN, f"nearest container {d:.3f}m from target")

    def resolve(self, window):
        if not window.frames:
            return None
        _, o = window.frames[-1]
        _, target_xy = self._get_state()
        if target_xy is None:
            return None
        conts = detect_containers(o)
        if not conts:
            return None
        best = min(conts, key=lambda c: float(np.linalg.norm(c - target_xy)))
        if float(np.linalg.norm(best - target_xy)) <= 0.08:
            return Resolution(True, (best + CUBE_TO_CONT_OFFSET).tolist(), "geo_resnap")
        return None

    def best_guess(self, window):
        _, target_xy = self._get_state()
        return Resolution(True, None if target_xy is None else target_xy.tolist(), "best_guess:stay")


def _line_points(p0: np.ndarray, p1: np.ndarray, step: float = 0.010, min_pts: int = 2) -> list[np.ndarray]:
    dist = float(np.linalg.norm(p1 - p0))
    n = max(min_pts, int(np.ceil(dist / step)))
    return [p0 + (p1 - p0) * (k / n) for k in range(1, n + 1)]


class ButtonUnmaskField:
    """Staged Compass2 field for ButtonUnmask."""

    def __init__(self, ctx, btn_xy: np.ndarray, target_colors: list[str], target_xys: list[np.ndarray],
                 all_cube_xys: list[np.ndarray]):
        self.ctx = ctx
        self.log = ctx.log
        self.ep = ctx.episode
        self.btn_xy = np.asarray(btn_xy, dtype=float) + BTN_GEO_OFFSET
        self.target_colors = list(target_colors)
        self.target_xys = [np.asarray(xy, dtype=float) + CUBE_TO_CONT_OFFSET for xy in target_xys]
        self.all_cube_xys = [np.asarray(xy, dtype=float) + CUBE_TO_CONT_OFFSET for xy in all_cube_xys]
        self.container_xys: list[np.ndarray] = []

        self.phase = "approach_button"
        self.t_idx = 0
        self._changed = True
        self._phase_start_step = 0
        self._pressed_ticks = 0
        self._grasp_ticks = 0
        self._prev_finger = 0.04
        self._empty_close_ticks = 0
        self._slip_ticks = 0
        self._hold_ticks = 0
        self._retry = FailureCounter(reperceive_after=2, give_up_after=6, log=ctx.log)
        self._need_rescan = False

        self.monitor = PremiseMonitor(
            [ContainerAtTarget(self._premise_state)],
            step_limit=ctx.step_limit or 1300,
            reserve=120,
            rebuild=None,
            on_resolved=self._on_resolved,
            log=ctx.log,
            trace=ctx.trace,
        )
        self._stage = self._build_stage()

    def _premise_state(self):
        if self.phase == "transit":
            return True, self.target_xys[self.t_idx]
        return False, None

    def _on_resolved(self, name, r: Resolution):
        if name == "container_at_target" and r.value is not None and self.t_idx < len(self.target_xys):
            new_xy = np.asarray(r.value, dtype=float)[:2]
            if np.linalg.norm(new_xy - self.target_xys[self.t_idx]) <= 0.08:
                self.target_xys[self.t_idx] = new_xy
                self._stage = self._build_stage()
                self._changed = True

    def _grasp_fails(self) -> int:
        return self._retry.count(f"grasp_{self.t_idx}") + self._retry.count(f"lift_{self.t_idx}")

    def _set_phase(self, phase: str, step: int, ev: list[str], msg: str = ""):
        self.phase = phase
        self._phase_start_step = step
        self._pressed_ticks = 0
        self._grasp_ticks = 0
        self._prev_finger = 0.04
        self._empty_close_ticks = 0
        self._slip_ticks = 0
        self._hold_ticks = 0
        self._changed = True
        # Preserve gripper yaw while holding a container; restore top-down home yaw otherwise
        if self.ep is not None:
            self.ep.restore_orientation = phase not in ("lift", "hold_top", "putdown", "release", "done")
        self._stage = self._build_stage()
        ev.append(msg or f"-> {phase}[{self.t_idx}]")

    def _non_target_bumps(self, target_xy: np.ndarray, include_button: bool = True) -> list[Bump]:
        bumps = []
        pts = list(self.container_xys) if self.container_xys else list(self.all_cube_xys)
        for i, xy in enumerate(pts):
            if np.linalg.norm(xy - target_xy) < 0.055:
                continue
            bumps.append(Bump(f"cont_{i}", np.array([xy[0], xy[1], 0.055]), np.array([0.052, 0.052, 0.075])))
        if include_button and np.linalg.norm(self.btn_xy - target_xy) >= 0.055:
            bumps.append(Bump("button", np.array([self.btn_xy[0], self.btn_xy[1], 0.030]), np.array([0.042, 0.042, 0.055])))
        return bumps

    def _build_stage(self) -> Stage:
        if self.phase == "approach_button":
            g = np.array([self.btn_xy[0], self.btn_xy[1], 0.145])
            return Stage("approach_button", g, [0.02, 0.02, 0.02], Workspace(g, 0.0, 0.0), [],
                         prompt="press the button", gripper=-1.0, transit_z=0.20)

        if self.phase == "press_button":
            g = np.array([self.btn_xy[0], self.btn_xy[1], 0.024])
            return Stage("press_button", g, [0.012, 0.012, 0.015], Workspace(g, 0.0, 0.0), [],
                         prompt="press the button", gripper=-1.0, transit_z=0.16, floor_z=0.015)

        if self.phase == "retreat_button":
            g = np.array([self.btn_xy[0], self.btn_xy[1], 0.175])
            return Stage("retreat_button", g, [0.02, 0.02, 0.02], Workspace(g, 0.0, 0.0), [],
                         prompt="press the button", gripper=1.0, transit_z=0.20)

        tx, ty = self.target_xys[min(self.t_idx, len(self.target_xys) - 1)]
        target_xy = np.array([tx, ty])
        bumps = self._non_target_bumps(target_xy)

        if self.phase == "retreat_retry":
            g = np.array([tx, ty, 0.185])
            return Stage(f"retreat_retry_{self.t_idx}", g, [0.02, 0.02, 0.02], Workspace(g, 0.0, 0.0), [],
                         prompt="pick up the container", gripper=1.0, transit_z=0.22)

        if self.phase == "transit":
            # Bring gripper directly to pre-grasp height z=0.125 above target container
            g = np.array([tx, ty, 0.125])
            return Stage(f"transit_{self.t_idx}", g, [0.016, 0.016, 0.018], Workspace(g, 0.0, 0.0), bumps,
                         prompt="pick up the container", gripper=1.0, transit_z=0.21)

        if self.phase == "grasp":
            g = np.array([tx, ty, 0.064])
            fails = self._grasp_fails()
            # Escalate prompt and workspace slightly on retry 1; stay tightly bounded so pi0.5 doesn't fly away
            prompt = self.ctx.instruction if fails == 1 else "pick up the container"
            rad = 0.050 if fails == 1 else 0.045
            zmax = 0.155 if fails == 1 else 0.145
            return Stage(f"grasp_{self.t_idx}", g, [0.014, 0.014, 0.022],
                         Workspace(g, rad, zmax, guard=0.6), bumps,
                         prompt=prompt, gripper=1.0, transit_z=0.20, floor_z=0.045)

        if self.phase == "grasp_fallback":
            g = np.array([tx, ty, 0.063])
            return Stage(f"grasp_fb_{self.t_idx}", g, [0.012, 0.012, 0.015], Workspace(g, 0.0, 0.0), bumps,
                         prompt="pick up the container", gripper=-1.0, transit_z=0.20)

        if self.phase == "lift":
            g = np.array([tx, ty, 0.215])
            return Stage(f"lift_{self.t_idx}", g, [0.02, 0.02, 0.018], Workspace(g, 0.0, 0.0), [],
                         prompt="pick up the container", gripper=-1.0, transit_z=0.23)

        if self.phase == "hold_top":
            g = np.array([tx, ty, 0.215])
            return Stage(f"hold_{self.t_idx}", g, [0.02, 0.02, 0.02], Workspace(g, 0.0, 0.0), [],
                         prompt="pick up the container", gripper=-1.0, transit_z=0.23)

        if self.phase == "putdown":
            g = np.array([tx, ty, 0.074])
            return Stage(f"putdown_{self.t_idx}", g, [0.02, 0.02, 0.018], Workspace(g, 0.0, 0.0), [],
                         prompt="put down the container", gripper=-1.0, transit_z=0.22)

        if self.phase == "release":
            g = np.array([tx, ty, 0.078])
            return Stage(f"release_{self.t_idx}", g, [0.02, 0.02, 0.02], Workspace(g, 0.0, 0.0), [],
                         prompt="put down the container", gripper=1.0, transit_z=0.22)

        if self.phase == "retreat_after_putdown":
            g = np.array([tx, ty, 0.195])
            return Stage(f"retreat_{self.t_idx}", g, [0.02, 0.02, 0.02], Workspace(g, 0.0, 0.0), [],
                         prompt="pick up the container", gripper=1.0, transit_z=0.22)

        g = np.array([tx, ty, 0.215])
        return Stage("done", g, [0.02, 0.02, 0.02], Workspace(g, 0.0, 0.0), [],
                     prompt="pick up the container", gripper=-1.0, transit_z=0.23)

    def _scan_containers(self, o, ev: list[str], snap_active_radius: float = 0.040):
        conts = detect_containers(o)
        if not conts:
            return
        self.container_xys = conts
        for i in range(self.t_idx, len(self.target_xys)):
            best = min(conts, key=lambda c: float(np.linalg.norm(c - self.target_xys[i])))
            d = float(np.linalg.norm(best - self.target_xys[i]))
            if d < snap_active_radius:
                self.target_xys[i] = 0.4 * self.target_xys[i] + 0.6 * (best + CUBE_TO_CONT_OFFSET)
        ev.append(f"scanned {len(conts)} containers")

    # ---- runtime interface ----
    def stage(self) -> Stage:
        return self._stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def gripper(self, o, cmd: float) -> float:
        """Enforce gripper lock during channel hold/lift/press/release stages."""
        if self.phase in ("press_button", "lift", "hold_top", "putdown", "done"):
            return -1.0
        if self.phase in ("transit", "retreat_retry", "release", "retreat_after_putdown"):
            return 1.0
        return cmd

    def forced_plan(self, o):
        if self.phase == "press_button":
            p_bot = np.array([self.btn_xy[0], self.btn_xy[1], 0.022])
            pts = _line_points(o.p, p_bot, step=0.008, min_pts=4) + [p_bot] * 4
            return {"name": "press button contact", "points": pts, "grippers": [-1.0] * len(pts)}

        if self.phase == "retreat_button":
            p_mid = np.array([self.btn_xy[0], self.btn_xy[1], 0.135])
            p_hi = np.array([self.btn_xy[0], self.btn_xy[1], 0.175])
            pts1 = _line_points(o.p, p_mid, step=0.012, min_pts=2)
            pts2 = _line_points(p_mid, p_hi, step=0.012, min_pts=3) + [p_hi] * 4
            grips = [-1.0] * len(pts1) + [1.0] * len(pts2)
            return {"name": "retreat from button", "points": pts1 + pts2, "grippers": grips}

        if self.phase == "retreat_retry":
            p_up = np.array([o.p[0], o.p[1], 0.185])
            pts = _line_points(o.p, p_up, step=0.012, min_pts=4)
            return {"name": "retreat for retry", "points": pts, "grippers": [1.0] * len(pts)}

        if self.phase == "grasp_fallback":
            # Safety-net field contact grasp when pi0.5 repeatedly refuses to close
            tx, ty = self.target_xys[self.t_idx]
            p_pre = np.array([tx, ty, 0.115])
            p_dn = np.array([tx, ty, 0.058])
            pts1 = _line_points(o.p, p_pre, step=0.012, min_pts=2)
            pts2 = _line_points(p_pre, p_dn, step=0.008, min_pts=5)
            pts3 = [p_dn] * 12
            grips = [1.0] * (len(pts1) + len(pts2)) + [-1.0] * len(pts3)
            return {"name": "grasp container contact", "points": pts1 + pts2 + pts3, "grippers": grips}

        if self.phase == "lift":
            # Straight vertical lift with gripper locked closed and orientation preserved
            p_top = np.array([o.p[0], o.p[1], 0.215])
            pts = _line_points(o.p, p_top, step=0.010, min_pts=4) + [p_top] * 2
            return {"name": "lift container", "points": pts, "grippers": [-1.0] * len(pts)}

        if self.phase == "hold_top":
            p_hold = np.array([o.p[0], o.p[1], 0.215])
            pts = [p_hold] * 8
            return {"name": "hold lifted container", "points": pts, "grippers": [-1.0] * len(pts)}

        if self.phase == "putdown":
            tx, ty = self.target_xys[self.t_idx]
            p_dn = np.array([tx, ty, 0.072])
            pts = _line_points(o.p, p_dn, step=0.010, min_pts=3)
            return {"name": "putdown container", "points": pts, "grippers": [-1.0] * len(pts)}

        if self.phase == "release":
            p_rel = np.array([o.p[0], o.p[1], max(o.p[2], 0.075)])
            pts = [p_rel] * 8
            return {"name": "open gripper to release", "points": pts, "grippers": [1.0] * len(pts)}

        if self.phase == "retreat_after_putdown":
            tx, ty = self.target_xys[self.t_idx]
            p_up = np.array([tx, ty, 0.195])
            pts = _line_points(o.p, p_up, step=0.012, min_pts=3)
            return {"name": "retreat after putdown", "points": pts, "grippers": [1.0] * len(pts)}

        if self.phase == "done":
            p_hold = np.array([o.p[0], o.p[1], 0.215])
            pts = [p_hold] * 8
            return {"name": "hold final container", "points": pts, "grippers": [-1.0] * len(pts)}

        return None

    def update(self, o) -> list[str]:
        ev: list[str] = []
        self.monitor.update(o, o.step)
        age = o.step - self._phase_start_step

        if self.phase == "approach_button":
            dist = float(np.linalg.norm(o.p - self._stage.goal))
            if o.step >= 36 and dist < 0.025 and o.finger < 0.012:
                self._set_phase("press_button", o.step, ev, f"button approach done @step {o.step} -> press_button")
            elif age > 90 and o.step >= 36:
                self._set_phase("press_button", o.step, ev, "button approach timeout -> press_button")

        elif self.phase == "press_button":
            dxy = float(np.linalg.norm(o.p[:2] - self.btn_xy))
            if o.p[2] < 0.033 and dxy < 0.030 and o.finger < 0.012:
                self._pressed_ticks += 1
            if self._pressed_ticks >= 3 or age > 45:
                self._set_phase("retreat_button", o.step, ev, f"button pressed (z={o.p[2]:.3f}) -> retreat_button")

        elif self.phase == "retreat_button":
            if (o.p[2] > 0.155 and o.finger > 0.030) or age > 40:
                self._scan_containers(o, ev)
                self._set_phase("transit", o.step, ev,
                                f"button retreat done -> transit[{self.t_idx}] ({self.target_colors[self.t_idx]})")

        elif self.phase == "retreat_retry":
            if (o.p[2] > 0.165 and o.finger > 0.030) or age > 30:
                self._scan_containers(o, ev, snap_active_radius=0.065)
                if self._grasp_fails() >= 2:
                    self._set_phase("grasp_fallback", o.step, ev,
                                    f"escalating to grasp_fallback[{self.t_idx}] (fails={self._grasp_fails()})")
                else:
                    self._set_phase("transit", o.step, ev, f"retreat_retry done -> transit[{self.t_idx}]")

        elif self.phase == "transit":
            tx, ty = self.target_xys[self.t_idx]
            dxy = float(np.linalg.norm(o.p[:2] - np.array([tx, ty])))
            if (dxy < 0.022 and o.p[2] < 0.145 and o.p[2] > 0.105 and o.finger > 0.030) or age > 80:
                self._set_phase("grasp", o.step, ev, f"transit[{self.t_idx}] done (dxy={dxy:.3f}, z={o.p[2]:.3f}) -> grasp[{self.t_idx}]")

        elif self.phase == "grasp":
            # Container top is rectangular: short axis f~0.0184m, long axis f~0.026..0.030m, z~0.055..0.075m.
            # Require z >= 0.042 (never the cube at z~0.015..0.026) and settled finger (stopped closing).
            settled = abs(o.finger - self._prev_finger) < 0.0015
            holding = (o.cmd_gripper < 0) and (0.012 <= o.finger <= 0.033) and (0.042 <= o.p[2] <= 0.13) and settled
            if holding:
                self._grasp_ticks += 1
            else:
                self._grasp_ticks = 0

            if (o.cmd_gripper < 0) and (o.finger < 0.006):
                self._empty_close_ticks += 1
            else:
                self._empty_close_ticks = 0

            if self._grasp_ticks >= 5 or (o.cmd_gripper < 0 and 0.012 <= o.finger <= 0.033 and o.p[2] > 0.105 and settled):
                self._retry.success(f"grasp_{self.t_idx}")
                self._set_phase("lift", o.step, ev,
                                f"grasped container[{self.t_idx}] (z={o.p[2]:.3f}, f={o.finger:.4f}) -> lift")
            elif self._empty_close_ticks >= 14 or age > 75:
                reason = "empty_close" if self._empty_close_ticks >= 14 else "grasp_timeout"
                act = self._retry.fail(f"grasp_{self.t_idx}", approach=f"policy_grasp_{self._grasp_fails()}", why=reason)
                ev.append(f"grasp[{self.t_idx}] retry ({reason}, act={act}, z={o.p[2]:.3f}, f={o.finger:.4f})")
                self._set_phase("retreat_retry", o.step, ev, f"retry -> retreat_retry[{self.t_idx}]")

        elif self.phase == "grasp_fallback":
            settled = abs(o.finger - self._prev_finger) < 0.0015
            holding = (o.cmd_gripper < 0) and (0.012 <= o.finger <= 0.033) and (0.042 <= o.p[2] <= 0.105) and settled
            if holding:
                self._grasp_ticks += 1
            else:
                self._grasp_ticks = 0

            if self._grasp_ticks >= 4:
                self._set_phase("lift", o.step, ev,
                                f"fallback grasped container[{self.t_idx}] (z={o.p[2]:.3f}, f={o.finger:.4f}) -> lift")
            elif age > 40:
                self._retry.fail(f"grasp_{self.t_idx}", approach="grasp_fallback", why="fallback_miss")
                self._set_phase("retreat_retry", o.step, ev, f"fallback miss -> retreat_retry[{self.t_idx}]")

        elif self.phase == "lift":
            if o.finger < 0.006 or o.finger > 0.036:
                self._slip_ticks += 1
            else:
                self._slip_ticks = 0

            if self._slip_ticks >= 6:
                act = self._retry.fail(f"lift_{self.t_idx}", approach="lift", why="slip")
                ev.append(f"lift[{self.t_idx}] slip retry (act={act}, f={o.finger:.4f})")
                self._set_phase("retreat_retry", o.step, ev, f"slip -> retreat_retry[{self.t_idx}]")
            elif o.p[2] > 0.195 and (0.010 <= o.finger <= 0.034):
                if self.t_idx + 1 < len(self.target_xys):
                    self._set_phase("hold_top", o.step, ev, f"lifted container[{self.t_idx}] (z={o.p[2]:.3f}) -> hold_top")
                else:
                    self._set_phase("done", o.step, ev, f"lifted final container[{self.t_idx}] (z={o.p[2]:.3f}) -> done")
            elif age > 55:
                if self.t_idx + 1 < len(self.target_xys):
                    self._set_phase("hold_top", o.step, ev, f"lift[{self.t_idx}] timeout -> hold_top")
                else:
                    self._set_phase("done", o.step, ev, f"lift[{self.t_idx}] timeout -> done")

        elif self.phase == "hold_top":
            self._hold_ticks += 1
            if self._hold_ticks >= 8:
                self._set_phase("putdown", o.step, ev, f"hold_top[{self.t_idx}] done -> putdown")

        elif self.phase == "putdown":
            if o.p[2] < 0.082 or age > 40:
                self._set_phase("release", o.step, ev, f"putdown[{self.t_idx}] done (z={o.p[2]:.3f}) -> release")

        elif self.phase == "release":
            if o.finger > 0.032 or age > 15:
                self._set_phase("retreat_after_putdown", o.step, ev, f"release[{self.t_idx}] done -> retreat")

        elif self.phase == "retreat_after_putdown":
            if o.p[2] > 0.175 or age > 35:
                self.t_idx += 1
                self._scan_containers(o, ev)
                self._set_phase("transit", o.step, ev, f"advancing to target {self.t_idx} ({self.target_colors[self.t_idx]})")

        self._prev_finger = float(o.finger)
        return ev

    def ledger(self) -> dict:
        return {
            "phase": self.phase,
            "t_idx": self.t_idx,
            "targets": self.target_colors,
            "btn_xy": self.btn_xy.round(4).tolist(),
            "target_xys": [xy.round(4).tolist() for xy in self.target_xys],
            "retries": self._retry.summary(),
            "premises": self.monitor.ledger(),
        }


def build_plus(ctx):
    """Build the ButtonUnmask field from step-0 RGB-D perception (0 VLM calls on clean scenes)."""
    targets = parse_target_colors(ctx.instruction)
    if not targets:
        raise RuntimeError(f"could not parse target cube colors from instruction: {ctx.instruction!r}")

    p0 = ctx.reset
    btn_xy, cubes, raw_objs = detect_initial_scene(
        p0["rgb"], p0["depth"], p0["extrinsic"], p0.get("intrinsics"), p0.get("joints"), targets
    )
    ctx.log(f"bu_plus step0: targets={targets} btn={None if btn_xy is None else btn_xy.round(4).tolist()} "
            f"cubes={ {k: v.round(4).tolist() for k, v in cubes.items()} }")

    missing = [c for c in targets if c not in cubes]
    if btn_xy is None or missing:
        raise RuntimeError(f"bu_plus incomplete initial detection: btn={btn_xy}, missing={missing}, raw={raw_objs}")

    target_xys = [cubes[c] for c in targets]
    all_cube_xys = list(cubes.values())
    return ButtonUnmaskField(ctx, btn_xy, targets, target_xys, all_cube_xys)
