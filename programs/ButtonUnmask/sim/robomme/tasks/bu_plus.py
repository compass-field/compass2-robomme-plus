"""COMPASS2 Tier-3 task field for RoboMME ButtonUnmask.

Mechanics (dissected from all 25 train H5 demos):
  - At t=0, the table shows 1 grey/white button (top ~3.3 cm, area ~48-60 cm^2) and 3 colored cubes
    (red, green, blue; top ~3.3-3.4 cm, area ~13-24 cm^2).
  - At t=32, opaque white containers (top ~7.3 cm, area ~31-37 cm^2) appear over all 3 cubes
    (within ~8 mm of cube XY) plus 0-3 empty decoy containers (easy: 3, medium: 4-5, hard: 4-6+).
  - Instruction format:
      1-target (easy/medium): "first press the button, then pick up the container hiding the <c1> cube"
      2-target (hard):        "first press the button, then pick up the container hiding the <c1> cube,
                               finally pick up another container hiding the <c2> cube"
  - Execution:
      1. Approach above the button with closed gripper; wait until containers appear (t>=34 or depth jump).
      2. Snap all target cube locations to the newly appeared containers (front RGB-D) and refine button XY
         from the wrist camera; press the button straight down to z=0.022m with closed gripper and retract.
      3. For each target container in order:
         a. Approach above the target container (z=0.17m) with open gripper and fresh non-target bumps on all
            other containers and the button; refine container XY with the wrist camera.
         b. Hand over to frozen pi0.5 inside a tight Workspace W_k (with non-target bump guard) for contact
            grasping. On repeated failure/stall, re-perceive + proactive effort="high" VLM verification
            (AnswerSheet with t=0 + current + 50/50 blend, safe geometric fallback if broker offline) and
            escalate to structured offset / forced contact grasp fallback.
         c. Confirm grasp (0.010 <= finger <= 0.028) and lift cleanly to z=0.21m.
         d. If another target remains (hard 2-target): put down the first container at z=0.070m, release
            (finger >= 0.035), lift to z=0.20m, and proceed to the second target.
         e. On the final target: hold lifted at z=0.21m until simulator confirms success.
"""
from __future__ import annotations

import math
import re
from typing import Optional

import numpy as np

from field import Bump, Stage, Workspace
from tasks.answer_sheet import AnswerSheet
from tasks.plus_geo import Frame, detect, frame_from_obs
from tasks.plus_retry import FailureCounter
from tasks.premises import BROKEN, OK, UNKNOWN, Check, Premise, PremiseMonitor, Resolution
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="ButtonUnmask",
    build_plus="tasks.bu_plus:build_plus",
    robot="gripper",
    skill=None,
    opts={"max_model_calls": 5, "reserve_steps": 160},
)

# Canonical hue angles (degrees) for cube colors
COLOR_HUES = {
    "red": 0.0,
    "orange": 28.0,
    "yellow": 55.0,
    "green": 120.0,
    "cyan": 180.0,
    "blue": 240.0,
    "purple": 275.0,
    "magenta": 310.0,
}

# Measured front-camera parallax offsets (expert action XY - front plus_geo XY, metres)
BTN_FRONT_OFFSET = np.array([-0.009, 0.002])
CUBE_FRONT_OFFSET = np.array([-0.006, 0.002])
CONT_FRONT_OFFSET = np.array([-0.010, 0.001])

# Geometry & physical confirmation thresholds
BUTTON_PRESS_Z = 0.022
BUTTON_CONFIRM_Z = 0.032
APPROACH_Z = 0.17
TRANSIT_Z = 0.215
GRASP_Z = 0.064
PUTDOWN_Z = 0.070
LIFT_Z = 0.210
HOLD_FINGER_MIN = 0.010
HOLD_FINGER_MAX = 0.028
EMPTY_FINGER_MAX = 0.007
OPEN_FINGER_MIN = 0.034


def parse_target_colors(instruction: str) -> list[str]:
    """Parse ordered target cube colors from ButtonUnmask instruction."""
    s = (instruction or "").lower()
    hits = re.findall(r"hiding\s+the\s+([a-z]+)\s+cube", s)
    if hits:
        return [c for c in hits if c in COLOR_HUES]
    # Fallback: any known color word in order
    pat = r"\b(" + "|".join(COLOR_HUES.keys()) + r")\b"
    return re.findall(pat, s)


def _hue_dist(h1: float, h2: float) -> float:
    d = abs(h1 - h2) % 360.0
    return min(d, 360.0 - d)


def _interp_path(p0: np.ndarray, waypoints: list[tuple[np.ndarray, float, int]], step_m: float = 0.010):
    """Build smooth Cartesian points and gripper commands through (target_xyz, grip, hold_steps)."""
    pts, grips = [], []
    cur = np.asarray(p0, dtype=float).copy()
    for wp, g, hold in waypoints:
        wp = np.asarray(wp, dtype=float)
        dist = float(np.linalg.norm(wp - cur))
        n = max(1, int(math.ceil(dist / max(step_m, 1e-4))))
        for k in range(1, n + 1):
            pts.append(cur + (wp - cur) * (k / n))
            grips.append(float(g))
        for _ in range(int(hold)):
            pts.append(wp.copy())
            grips.append(float(g))
        cur = wp.copy()
    return np.asarray(pts, dtype=float), grips


def _frame_from_reset(reset: dict) -> Frame:
    return Frame(
        rgb=reset["rgb"],
        depth=reset["depth"],
        extrinsic=reset["extrinsic"],
        K=reset.get("intrinsics"),
        q=reset.get("joints"),
        eef=reset.get("eef"),
        finger=float(reset["finger"]) if reset.get("finger") is not None else 0.04,
        cam="front",
        step=0,
    )


def _identify_initial_scene(ctx, sheet: AnswerSheet):
    """Identify button and all colored cubes at t=0, with proactive effort='high' VLM verification on low margin."""
    fr0 = _frame_from_reset(ctx.reset)
    sc0 = detect(fr0)
    objs = list(sc0.objects)
    vlm_meta = {"t0_vlm_used": False, "t0_vlm_ok": False, "t0_reasons": []}

    if len(objs) < 2:
        raise RuntimeError(f"too few objects at t=0: {len(objs)}")

    # 1. Button: largest achromatic object with top ~3.3cm, else largest object overall
    achrom = [o for o in objs if o.colour.get("achromatic") or o.colour.get("name") in ("grey", "white", "black")]
    if achrom:
        btn = max(achrom, key=lambda o: o.area)
    else:
        btn = max(objs, key=lambda o: o.area)
    btn_xy = np.asarray(btn.xy, dtype=float) + BTN_FRONT_OFFSET

    # 2. Cubes: all non-button objects
    cubes = [o for o in objs if o.id != btn.id]
    targets = parse_target_colors(ctx.instruction)
    if not targets:
        raise RuntimeError(f"could not parse target colors from instruction: {ctx.instruction!r}")

    # Direct color match + hue margin check
    color_to_obj = {}
    low_margin = False
    reasons = []
    if len(cubes) != 3:
        low_margin = True
        reasons.append(f"n_cubes={len(cubes)}!=3")

    used_ids = set()
    for col in targets:
        exact = [o for o in cubes if o.id not in used_ids and o.colour.get("name") == col]
        if len(exact) == 1 and exact[0].colour.get("s", 0.0) >= 0.30:
            color_to_obj[col] = exact[0]
            used_ids.add(exact[0].id)
            # Check hue margin against next closest cube
            h_ref = COLOR_HUES[col]
            others = [o for o in cubes if o.id != exact[0].id]
            if others:
                d_best = _hue_dist(exact[0].colour.get("h", h_ref), h_ref)
                d_next = min(_hue_dist(o.colour.get("h", 0.0), h_ref) for o in others)
                if d_next - d_best < 35.0:
                    low_margin = True
                    reasons.append(f"{col}: narrow hue margin ({d_next - d_best:.1f}deg)")
        else:
            low_margin = True
            reasons.append(f"{col}: exact_matches={len(exact)}")
            # Hue-based geometric/HSV fallback
            avail = [o for o in cubes if o.id not in used_ids] or cubes
            h_ref = COLOR_HUES[col]
            best = min(avail, key=lambda o: (_hue_dist(o.colour.get("h", 0.0), h_ref) + (60.0 if o.colour.get("achromatic") else 0.0)))
            color_to_obj[col] = best
            used_ids.add(best.id)

    # Proactive effort="high" VLM verification if any margin is low
    vlm_meta["t0_reasons"] = reasons
    if low_margin and cubes:
        vlm_meta["t0_vlm_used"] = True
        for col in targets:
            hint_id = color_to_obj[col].id if col in color_to_obj else None
            ans = sheet.ask(
                f"Which numbered object is the {col} cube on the table?",
                candidates=cubes,
                current=ctx.reset["rgb"],
                hint=f"HSV/geometry says candidate {hint_id}" if hint_id is not None else None,
                n_answers=1,
                tag=f"t0_{col}",
            )
            if ans.ok and ans.ids:
                by_id = {o.id: o for o in cubes}
                if ans.ids[0] in by_id:
                    color_to_obj[col] = by_id[ans.ids[0]]
                    vlm_meta["t0_vlm_ok"] = True
                    ctx.log(f"  bu_plus: t=0 VLM confirmed {col} cube -> id={ans.ids[0]} ({ans.confidence})")

    # Record all cubes (for bumps & matching) and target cube XYs
    all_cubes = {o.id: np.asarray(o.xy, dtype=float) + CUBE_FRONT_OFFSET for o in cubes}
    target_xys = [np.asarray(color_to_obj[c].xy, dtype=float) + CUBE_FRONT_OFFSET for c in targets]
    return btn_xy, targets, target_xys, all_cubes, vlm_meta


class TargetContainerPremise(Premise):
    """Checks that a container is still present near the active target XY when the arm is clear."""

    name = "target_container_present"
    cost = 0
    stale_after = None

    def __init__(self, field_ref: "ButtonUnmaskField"):
        self.f = field_ref

    def check(self, o, step):
        # Only check after masking, during container approach, when arm is high and not occluding
        if not self.f.masked or self.f.phase != "approach_container":
            return Check(UNKNOWN, "not in approach_container")
        if o.p[2] < 0.16 or step % 8 != 0:
            return Check(UNKNOWN, "arm low or throttled")
        txy = self.f.cur_target_xy()
        if np.linalg.norm(o.p[:2] - txy) < 0.08:
            return Check(UNKNOWN, "arm over target")
        sc = detect(frame_from_obs(o, "front"))
        conts = [c for c in sc.objects if c.top >= 0.052]
        if not conts:
            return Check(UNKNOWN, "no containers visible")
        d_min = min(float(np.linalg.norm(np.asarray(c.xy) + CONT_FRONT_OFFSET - txy)) for c in conts)
        if d_min <= 0.055:
            return Check(OK)
        return Check(BROKEN, f"no container within 5.5cm of target (nearest {d_min*100:.1f}cm)")

    def resolve(self, window):
        if not window.frames:
            return None
        _, o = window.frames[-1]
        sc = detect(frame_from_obs(o, "front"))
        conts = [c for c in sc.objects if c.top >= 0.052]
        if not conts:
            return None
        txy = self.f.cur_target_xy()
        best = min(conts, key=lambda c: float(np.linalg.norm(np.asarray(c.xy) + CONT_FRONT_OFFSET - txy)))
        new_xy = np.asarray(best.xy, dtype=float) + CONT_FRONT_OFFSET
        if float(np.linalg.norm(new_xy - txy)) <= 0.10:
            return Resolution(True, new_xy.tolist(), "front_resnap")
        return None

    def best_guess(self, window):
        return Resolution(True, self.f.cur_target_xy().tolist(), "best_guess:keep")


class ButtonUnmaskField:
    """High-reliability multi-stage task field for ButtonUnmask."""

    RETRY_OFFSETS = (
        (0.0, 0.0),
        (-0.006, 0.0),
        (0.006, 0.0),
        (0.0, -0.006),
        (0.0, 0.006),
    )

    def __init__(self, ctx, btn_xy, targets, target_xys, all_cubes, sheet: AnswerSheet, vlm_meta: dict):
        self.ctx = ctx
        self.log = ctx.log
        self.sheet = sheet
        self.vlm_meta = dict(vlm_meta)
        self.rgb0 = ctx.reset["rgb"].copy()

        self.btn_xy = np.asarray(btn_xy, dtype=float).copy()
        self.targets = list(targets)
        self.target_xys = [np.asarray(xy, dtype=float).copy() for xy in target_xys]
        self.orig_target_xys = [xy.copy() for xy in self.target_xys]
        self.all_containers: list[np.ndarray] = [xy.copy() for xy in all_cubes.values()]

        self.idx = 0
        self.phase = "approach_button"
        self.phase_start_step = 0
        self._changed = True

        # State flags & physical verification counters
        self.masked = False
        self.snapped_after_mask = False
        self.btn_refined = False
        self.min_press_z = 1.0
        self.press_attempts = 0
        self.press_issued = False

        self.cont_refined = False
        self.target_grasp_zs = [GRASP_Z for _ in self.targets]
        self.pending_reperceive = False
        self.hold_streak = 0
        self.lift_streak = 0
        self.empty_streak = 0
        self.force_grasp_next = False
        self.putdown_issued = False
        self.lift_issued = False
        self.retreat_issued = False

        self.retries = FailureCounter(reperceive_after=2, give_up_after=6, log=ctx.log)
        self.monitor = PremiseMonitor(
            [TargetContainerPremise(self)],
            step_limit=ctx.step_limit,
            reserve=int(ctx.opts.get("reserve_steps", 160)),
            rebuild=None,
            on_resolved=self._on_premise_resolved,
            log=ctx.log,
            trace=ctx.trace,
        )
        self._stage = self._build_stage()

    def cur_target_xy(self) -> np.ndarray:
        return self.target_xys[min(self.idx, len(self.target_xys) - 1)]

    def cur_color(self) -> str:
        return self.targets[min(self.idx, len(self.targets) - 1)]

    def _on_premise_resolved(self, name: str, r: Resolution):
        if name == "target_container_present" and r.value is not None:
            new_xy = np.asarray(r.value, dtype=float)[:2]
            self.target_xys[self.idx] = new_xy
            self._stage = self._build_stage()
            self._changed = True

    def _non_target_bumps(self, exclude_xy: np.ndarray, include_button: bool = True) -> list[Bump]:
        bumps = []
        if include_button and float(np.linalg.norm(self.btn_xy - exclude_xy)) > 0.055:
            bumps.append(Bump("button", np.array([self.btn_xy[0], self.btn_xy[1], 0.025]), np.array([0.045, 0.045, 0.045])))
        for j, cxy in enumerate(self.all_containers):
            if float(np.linalg.norm(cxy - exclude_xy)) > 0.055:
                bumps.append(Bump(f"cont_{j}", np.array([cxy[0], cxy[1], 0.040]), np.array([0.042, 0.042, 0.068])))
        return bumps

    def _set_phase(self, new_phase: str, step: int):
        self.phase = new_phase
        self.phase_start_step = step
        self.hold_streak = 0
        self.lift_streak = 0
        self.empty_streak = 0
        self.press_issued = False
        self.putdown_issued = False
        self.lift_issued = False
        self.retreat_issued = False
        if new_phase == "approach_container":
            self.cont_refined = False
        self._stage = self._build_stage()
        self._changed = True

    def _build_stage(self) -> Stage:
        if self.phase == "approach_button":
            g = np.array([self.btn_xy[0], self.btn_xy[1], 0.16])
            return Stage(
                "approach_button",
                g,
                [0.015, 0.015, 0.020],
                Workspace(g, 0.015, 0.165),
                self._non_target_bumps(self.btn_xy, include_button=False),
                prompt="press the button",
                gripper=-1.0,
                transit_z=TRANSIT_Z,
            )
        if self.phase == "press_button":
            g = np.array([self.btn_xy[0], self.btn_xy[1], BUTTON_PRESS_Z])
            return Stage(
                "press_button",
                g,
                [0.012, 0.012, 0.015],
                Workspace(g, 0.025, 0.18),
                self._non_target_bumps(self.btn_xy, include_button=False),
                prompt="press the button",
                gripper=-1.0,
                transit_z=TRANSIT_Z,
            )
        txy = self.cur_target_xy()
        if self.phase == "approach_container":
            g = np.array([txy[0], txy[1], APPROACH_Z])
            return Stage(
                f"approach_{self.idx}_{self.cur_color()}",
                g,
                [0.015, 0.015, 0.020],
                Workspace(g, 0.015, APPROACH_Z + 0.01),
                self._non_target_bumps(txy, include_button=True),
                prompt="pick up the container",
                gripper=1.0,
                transit_z=TRANSIT_Z,
            )
        if self.phase == "grasp_container":
            n_fail = self.retries.count(f"t{self.idx}")
            off = self.RETRY_OFFSETS[n_fail % len(self.RETRY_OFFSETS)]
            gz = float(self.target_grasp_zs[self.idx])
            g = np.array([txy[0] + off[0], txy[1] + off[1], gz])
            return Stage(
                f"grasp_{self.idx}_{self.cur_color()}",
                g,
                [0.016, 0.016, 0.025],
                Workspace(np.array([txy[0], txy[1], gz]), 0.032, 0.22, guard=0.5),
                self._non_target_bumps(txy, include_button=True),
                prompt="pick up the container",
                gripper=1.0,
                transit_z=TRANSIT_Z,
            )
        if self.phase == "lift_container":
            g = np.array([txy[0], txy[1], LIFT_Z])
            return Stage(
                f"lift_{self.idx}_{self.cur_color()}",
                g,
                [0.020, 0.020, 0.025],
                Workspace(g, 0.020, LIFT_Z + 0.03),
                [],
                prompt="pick up the container",
                gripper=-1.0,
                transit_z=LIFT_Z,
            )
        if self.phase == "putdown_container":
            g = np.array([txy[0], txy[1], PUTDOWN_Z])
            return Stage(
                f"putdown_{self.idx}_{self.cur_color()}",
                g,
                [0.020, 0.020, 0.020],
                Workspace(g, 0.020, LIFT_Z + 0.03),
                [],
                prompt="put down the container",
                gripper=-1.0,
                transit_z=LIFT_Z,
            )
        if self.phase == "retreat_retry":
            g = np.array([txy[0], txy[1], 0.19])
            return Stage(
                f"retreat_{self.idx}_{self.cur_color()}",
                g,
                [0.020, 0.020, 0.025],
                Workspace(g, 0.020, 0.22),
                [],
                prompt="pick up the container",
                gripper=1.0,
                transit_z=TRANSIT_Z,
            )
        # hold_done
        g = np.array([txy[0], txy[1], LIFT_Z])
        return Stage(
            "done",
            g,
            [0.025, 0.025, 0.025],
            Workspace(g, 0.030, 0.25),
            [],
            prompt=self.ctx.instruction,
            gripper=-1.0,
            transit_z=LIFT_Z,
        )

    # ---- perception helpers
    def _snap_containers_from_front(self, o, allow_displaced: bool = False) -> list[str]:
        ev = []
        sc = detect(frame_from_obs(o, "front"))
        conts = [c for c in sc.objects if c.top >= 0.052]
        if conts:
            self.all_containers = [np.asarray(c.xy, dtype=float) + CONT_FRONT_OFFSET for c in conts]
            for i, orig_xy in enumerate(self.orig_target_xys):
                best = min(conts, key=lambda c: float(np.linalg.norm(np.asarray(c.xy) + CONT_FRONT_OFFSET - orig_xy)))
                cand_xy = np.asarray(best.xy, dtype=float) + CONT_FRONT_OFFSET
                d = float(np.linalg.norm(cand_xy - orig_xy))
                if d <= 0.045:
                    self.target_xys[i] = cand_xy
                    self.target_grasp_zs[i] = GRASP_Z
                    ev.append(f"snap t{i}({self.targets[i]}) -> ({cand_xy[0]:+.3f},{cand_xy[1]:+.3f}) d={d*100:.1f}cm")

        if allow_displaced:
            # Also check for a displaced or tipped white/grey container (top >= 0.040m, area >= 15 cm^2)
            orig_xy = self.orig_target_xys[self.idx]
            cur_xy = self.target_xys[self.idx]
            upright_near = [
                c for c in conts if float(np.linalg.norm(np.asarray(c.xy) + CONT_FRONT_OFFSET - cur_xy)) <= 0.045
            ]
            if not upright_near:
                other_xys = [
                    xy for j, xy in enumerate(self.orig_target_xys) if j != self.idx
                ] + [
                    xy for xy in self.all_containers if float(np.linalg.norm(xy - orig_xy)) > 0.055
                ]
                cands = [
                    c for c in sc.objects
                    if c.top >= 0.040 and c.area >= 0.0015
                    and (c.colour.get("achromatic") or c.colour.get("name") in ("white", "grey"))
                    and float(np.linalg.norm(np.asarray(c.xy) - self.btn_xy)) > 0.05
                ]
                # Filter out containers that belong to other known upright positions
                displaced = []
                for c in cands:
                    cxy = np.asarray(c.xy, dtype=float) + CONT_FRONT_OFFSET
                    if float(np.linalg.norm(cxy - orig_xy)) <= 0.16:
                        if all(float(np.linalg.norm(cxy - oxy)) > 0.055 for oxy in other_xys):
                            displaced.append((c, cxy))
                if displaced:
                    best_c, best_xy = min(displaced, key=lambda pair: float(np.linalg.norm(pair[1] - orig_xy)))
                    gz = float(np.clip(best_c.top - 0.012, 0.030, GRASP_Z))
                    self.target_xys[self.idx] = best_xy
                    self.target_grasp_zs[self.idx] = gz
                    ev.append(
                        f"displaced/tipped cont t{self.idx} -> ({best_xy[0]:+.3f},{best_xy[1]:+.3f}) "
                        f"top={best_c.top*100:.1f}cm gz={gz:.3f}"
                    )
        return ev

    def _refine_button_from_wrist(self, o) -> Optional[str]:
        if o.wrist_depth is None or o.wrist_extrinsic is None:
            return None
        sc = detect(frame_from_obs(o, "wrist"))
        cands = [c for c in sc.objects if 0.018 <= c.top <= 0.052]
        if not cands:
            return None
        best = min(cands, key=lambda c: float(np.linalg.norm(np.asarray(c.xy) - self.btn_xy)))
        d = float(np.linalg.norm(np.asarray(best.xy) - self.btn_xy))
        if d <= 0.035:
            # Wrist looks nearly straight down; small -3mm X bias measured on H5 demos
            wxy = np.asarray(best.xy, dtype=float) + np.array([-0.003, 0.0])
            self.btn_xy = wxy
            self.btn_refined = True
            return f"wrist refined btn -> ({wxy[0]:+.3f},{wxy[1]:+.3f}) d={d*100:.1f}cm"
        return None

    def _refine_container_from_wrist(self, o) -> Optional[str]:
        if o.wrist_depth is None or o.wrist_extrinsic is None:
            return None
        sc = detect(frame_from_obs(o, "wrist"))
        cands = [c for c in sc.objects if 0.042 <= c.top <= 0.095]
        if not cands:
            return None
        txy = self.cur_target_xy()
        best = min(cands, key=lambda c: float(np.linalg.norm(np.asarray(c.xy) - txy)))
        d = float(np.linalg.norm(np.asarray(best.xy) - txy))
        if d <= 0.045:
            # Measured wrist top-face offset vs grasp center: ~-5mm in X
            wxy = np.asarray(best.xy, dtype=float) + np.array([-0.005, 0.0])
            self.target_xys[self.idx] = wxy
            self.cont_refined = True
            return f"wrist refined cont t{self.idx} -> ({wxy[0]:+.3f},{wxy[1]:+.3f}) d={d*100:.1f}cm"
        return None

    def _vlm_verify_target_container(self, o) -> Optional[str]:
        """Proactive effort='high' VLM verification using t=0 + current + 50/50 blend."""
        sc = detect(frame_from_obs(o, "front"))
        conts = [c for c in sc.objects if c.top >= 0.052]
        if not conts:
            return None
        txy = self.cur_target_xy()
        hint_obj = min(conts, key=lambda c: float(np.linalg.norm(np.asarray(c.xy) + CONT_FRONT_OFFSET - txy)))
        ans = self.sheet.ask(
            f"Which numbered white container is covering the {self.cur_color()} cube from the initial frame?",
            candidates=conts,
            current=o.rgb,
            keys=[("t=0 before containers covered the cubes", self.rgb0)],
            hint=f"geometric match says candidate {hint_obj.id}",
            n_answers=1,
            tag=f"reperceive_t{self.idx}_{self.cur_color()}",
        )
        if ans.ok and ans.ids:
            by_id = {c.id: c for c in conts}
            if ans.ids[0] in by_id:
                chosen = by_id[ans.ids[0]]
                new_xy = np.asarray(chosen.xy, dtype=float) + CONT_FRONT_OFFSET
                self.target_xys[self.idx] = new_xy
                return f"VLM verified t{self.idx}({self.cur_color()}) -> id={chosen.id} ({new_xy[0]:+.3f},{new_xy[1]:+.3f}) {ans.confidence}"
        return f"VLM fallback ({ans.reason})"

    # ---- runtime interface
    def stage(self) -> Stage:
        return self._stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def forced_plan(self, o):
        # 1. Button press contact primitive
        if self.phase == "press_button" and not self.press_issued:
            self.press_issued = True
            self.press_attempts += 1
            bx, by = float(self.btn_xy[0]), float(self.btn_xy[1])
            pts, grips = _interp_path(
                o.p,
                [
                    (np.array([bx, by, 0.12]), -1.0, 0),
                    (np.array([bx, by, BUTTON_PRESS_Z]), -1.0, 4),
                    (np.array([bx, by, 0.16]), 1.0, 3),
                ],
                step_m=0.010,
            )
            return {"name": "button press contact", "points": pts, "grippers": grips}

        # 2. Forced contact grasp fallback after repeated policy grasp failure
        if self.phase == "grasp_container" and self.force_grasp_next:
            self.force_grasp_next = False
            txy = self.cur_target_xy()
            n_fail = self.retries.count(f"t{self.idx}")
            off = self.RETRY_OFFSETS[n_fail % len(self.RETRY_OFFSETS)]
            gx, gy = float(txy[0] + off[0]), float(txy[1] + off[1])
            gz = float(self.target_grasp_zs[self.idx])
            pts, grips = _interp_path(
                o.p,
                [
                    (np.array([gx, gy, 0.15]), 1.0, 2),
                    (np.array([gx, gy, gz]), 1.0, 3),
                    (np.array([gx, gy, gz]), -1.0, 10),
                    (np.array([gx, gy, LIFT_Z]), -1.0, 4),
                ],
                step_m=0.009,
            )
            return {"name": "forced container grasp contact", "points": pts, "grippers": grips}

        # 3. Clean vertical lift once grasped
        if self.phase == "lift_container" and not self.lift_issued:
            self.lift_issued = True
            pts, grips = _interp_path(
                o.p,
                [(np.array([o.p[0], o.p[1], LIFT_Z]), -1.0, 5)],
                step_m=0.010,
            )
            return {"name": "lift container", "points": pts, "grippers": grips}

        # 4. Putdown first container (hard 2-target episodes)
        if self.phase == "putdown_container" and not self.putdown_issued:
            self.putdown_issued = True
            txy = self.cur_target_xy()
            pts, grips = _interp_path(
                o.p,
                [
                    (np.array([txy[0], txy[1], PUTDOWN_Z]), -1.0, 3),
                    (np.array([txy[0], txy[1], PUTDOWN_Z]), 1.0, 10),
                    (np.array([txy[0], txy[1], 0.20]), 1.0, 2),
                ],
                step_m=0.010,
            )
            return {"name": "putdown container", "points": pts, "grippers": grips}

        # 5. Retreat & open gripper on grasp retry
        if self.phase == "retreat_retry" and not self.retreat_issued:
            self.retreat_issued = True
            txy = self.cur_target_xy()
            pts, grips = _interp_path(
                o.p,
                [
                    (np.array([o.p[0], o.p[1], max(0.19, float(o.p[2]))]), 1.0, 4),
                    (np.array([txy[0], txy[1], APPROACH_Z]), 1.0, 2),
                ],
                step_m=0.011,
            )
            return {"name": "retreat for retry", "points": pts, "grippers": grips}

        # 6. Hold steady at done
        if self.phase == "hold_done":
            txy = self.cur_target_xy()
            pts, grips = _interp_path(o.p, [(np.array([txy[0], txy[1], LIFT_Z]), -1.0, 12)], step_m=0.008)
            return {"name": "hold lifted container", "points": pts, "grippers": grips}

        return None

    def update(self, o) -> list[str]:
        ev = []
        self.monitor.update(o, o.step)

        # Detect masking (containers appear at t=32)
        if not self.masked and o.step >= 33:
            sc = detect(frame_from_obs(o, "front"))
            if any(c.top >= 0.055 for c in sc.objects) or o.step >= 36:
                self.masked = True
                ev.append(f"masking detected at step {o.step}")
                ev.extend(self._snap_containers_from_front(o))
                self.snapped_after_mask = True

        # ---- Phase transitions
        if self.phase == "approach_button":
            xy_err = float(np.linalg.norm(o.p[:2] - self.btn_xy))
            if self.masked and xy_err < 0.022 and o.p[2] < 0.19 and o.finger < 0.015:
                msg = self._refine_button_from_wrist(o)
                if msg:
                    ev.append(msg)
                self._set_phase("press_button", o.step)
                ev.append("approach_button done -> press_button")
            elif o.step - self.phase_start_step > 90 and self.masked:
                msg = self._refine_button_from_wrist(o)
                if msg:
                    ev.append(msg)
                self._set_phase("press_button", o.step)
                ev.append("approach_button timeout -> press_button")

        elif self.phase == "press_button":
            if float(np.linalg.norm(o.p[:2] - self.btn_xy)) < 0.035 and o.finger < 0.015:
                self.min_press_z = min(self.min_press_z, float(o.p[2]))
            if self.min_press_z <= BUTTON_CONFIRM_Z and o.p[2] >= 0.13 and o.finger >= 0.030:
                if not self.snapped_after_mask:
                    ev.extend(self._snap_containers_from_front(o))
                    self.snapped_after_mask = True
                self._set_phase("approach_container", o.step)
                ev.append(f"button pressed (min_z={self.min_press_z:.3f}) -> approach_container[{self.idx}:{self.cur_color()}]")
            elif o.step - self.phase_start_step > 65:
                if self.press_attempts < 2:
                    self.press_issued = False
                    self.phase_start_step = o.step
                    ev.append(f"button press retry (min_z={self.min_press_z:.3f})")
                else:
                    self._set_phase("approach_container", o.step)
                    ev.append(f"button press fallback advance (min_z={self.min_press_z:.3f})")

        elif self.phase == "approach_container":
            txy = self.cur_target_xy()
            xy_err = float(np.linalg.norm(o.p[:2] - txy))
            if (xy_err < 0.020 and abs(o.p[2] - APPROACH_Z) < 0.030 and o.finger >= OPEN_FINGER_MIN) or (
                o.step - self.phase_start_step > 85
            ):
                msg = self._refine_container_from_wrist(o)
                if msg:
                    ev.append(msg)
                self._set_phase("grasp_container", o.step)
                ev.append(f"approach_container[{self.idx}] done -> grasp_container")

        elif self.phase == "grasp_container":
            holding = HOLD_FINGER_MIN <= o.finger <= HOLD_FINGER_MAX
            empty = o.finger < EMPTY_FINGER_MAX
            self.hold_streak = self.hold_streak + 1 if holding else 0
            self.empty_streak = self.empty_streak + 1 if empty else 0

            # Fast path: policy already lifted the container cleanly
            if holding and o.p[2] >= 0.180:
                self.lift_streak += 1
            else:
                self.lift_streak = 0

            if self.lift_streak >= 4:
                self.retries.success(f"t{self.idx}")
                if self.idx + 1 < len(self.targets):
                    self._set_phase("putdown_container", o.step)
                    ev.append(f"container[{self.idx}] lifted by policy -> putdown_container")
                else:
                    self._set_phase("hold_done", o.step)
                    ev.append(f"final container[{self.idx}] lifted by policy -> hold_done")
            elif self.hold_streak >= 8 and o.p[2] < 0.13 and o.cmd_gripper < 0:
                self._set_phase("lift_container", o.step)
                ev.append(f"container[{self.idx}] grasped (f={o.finger:.3f}, z={o.p[2]:.3f}) -> lift_container")
            else:
                txy = self.cur_target_xy()
                rim_drift = (
                    not holding
                    and o.p[2] < 0.098
                    and float(np.linalg.norm(o.p[:2] - txy)) > 0.025
                    and self.retries.count(f"t{self.idx}") == 0
                )
                timeout_steps = 38 if self.retries.count(f"t{self.idx}") == 0 else 45
                if self.empty_streak >= 10 or rim_drift or (o.step - self.phase_start_step > timeout_steps and not holding):
                    why = "empty_close" if self.empty_streak >= 10 else ("rim_drift" if rim_drift else "grasp_timeout")
                    act = self.retries.fail(f"t{self.idx}", approach=f"try_{self.retries.count(f't{self.idx}')}", why=why)
                    if act == "reperceive" or why == "empty_close":
                        self.pending_reperceive = True
                    # Escalate to forced contact grasp after 1 failed policy attempt
                    if self.retries.count(f"t{self.idx}") >= 1:
                        self.force_grasp_next = True
                    self._set_phase("retreat_retry", o.step)
                    ev.append(f"grasp failed ({why}, act={act}) -> retreat_retry")

        elif self.phase == "lift_container":
            holding = HOLD_FINGER_MIN <= o.finger <= HOLD_FINGER_MAX
            if holding and o.p[2] >= 0.185:
                self.lift_streak += 1
            else:
                self.lift_streak = 0

            if self.lift_streak >= 4:
                self.retries.success(f"t{self.idx}")
                if self.idx + 1 < len(self.targets):
                    self._set_phase("putdown_container", o.step)
                    ev.append(f"container[{self.idx}] lifted -> putdown_container")
                else:
                    self._set_phase("hold_done", o.step)
                    ev.append(f"final container[{self.idx}] lifted -> hold_done")
            elif (o.finger < EMPTY_FINGER_MAX or o.finger > 0.033) and o.step - self.phase_start_step > 12:
                act = self.retries.fail(f"t{self.idx}", approach="lift_drop", why="dropped_during_lift")
                self.force_grasp_next = True
                self._set_phase("retreat_retry", o.step)
                ev.append(f"dropped during lift (f={o.finger:.3f}, act={act}) -> retreat_retry")
            elif o.step - self.phase_start_step > 60:
                if holding:
                    self._set_phase("putdown_container" if self.idx + 1 < len(self.targets) else "hold_done", o.step)
                    ev.append("lift timeout with hold -> advancing")
                else:
                    self.retries.fail(f"t{self.idx}", approach="lift_timeout", why="lift_timeout")
                    self.force_grasp_next = True
                    self._set_phase("retreat_retry", o.step)
                    ev.append("lift timeout without hold -> retreat_retry")

        elif self.phase == "putdown_container":
            if o.p[2] >= 0.170 and o.finger >= OPEN_FINGER_MIN and o.step - self.phase_start_step > 25:
                self.idx += 1
                self.force_grasp_next = False
                self._set_phase("approach_container", o.step)
                ev.append(f"putdown complete -> approach_container[{self.idx}:{self.cur_color()}]")
            elif o.step - self.phase_start_step > 90:
                self.idx += 1
                self.force_grasp_next = False
                self._set_phase("approach_container", o.step)
                ev.append(f"putdown timeout -> approach_container[{self.idx}:{self.cur_color()}]")

        elif self.phase == "retreat_retry":
            txy = self.cur_target_xy()
            if (o.p[2] >= 0.155 and o.finger >= OPEN_FINGER_MIN and float(np.linalg.norm(o.p[:2] - txy)) < 0.030) or (
                o.step - self.phase_start_step > 45
            ):
                if self.pending_reperceive:
                    self.pending_reperceive = False
                    ev.extend(self._snap_containers_from_front(o, allow_displaced=True))
                    vmsg = self._vlm_verify_target_container(o)
                    if vmsg:
                        ev.append(vmsg)
                msg = self._refine_container_from_wrist(o)
                if msg:
                    ev.append(msg)
                self._set_phase("grasp_container", o.step)
                ev.append(f"retreat_retry done -> grasp_container (force={self.force_grasp_next})")

        elif self.phase == "hold_done":
            # Safety net: if we somehow lost the container while holding, re-grasp
            if (o.finger < EMPTY_FINGER_MAX or o.finger > 0.033) and o.step - self.phase_start_step > 15:
                self.retries.fail(f"t{self.idx}", approach="hold_drop", why="lost_at_hold_done")
                self.force_grasp_next = True
                self._set_phase("retreat_retry", o.step)
                ev.append("lost container in hold_done -> retreat_retry")

        return ev

    def ledger(self) -> dict:
        return {
            "phase": self.phase,
            "stage": self._stage.name,
            "targets": self.targets,
            "idx": self.idx,
            "btn_xy": np.round(self.btn_xy, 4).tolist(),
            "target_xys": [np.round(xy, 4).tolist() for xy in self.target_xys],
            "min_press_z": round(float(self.min_press_z), 4),
            "retries": self.retries.summary(),
            "vlm": self.sheet.stats(),
            "vlm_meta": self.vlm_meta,
            "premises": self.monitor.ledger(),
        }


def build_plus(ctx):
    sheet = AnswerSheet(
        effort="high",
        max_calls=int(ctx.opts.get("max_model_calls", 5)),
        max_seconds=300,
        timeout=90,
        retries=0,
        cache_dir=ctx.out / "vlm_cache",
        log=ctx.log,
    )
    btn_xy, targets, target_xys, all_cubes, vlm_meta = _identify_initial_scene(ctx, sheet)
    ctx.log(
        f"  bu_plus: targets={targets} btn=({btn_xy[0]:+.3f},{btn_xy[1]:+.3f}) "
        f"target_xys={[(round(float(x),3), round(float(y),3)) for x, y in target_xys]}"
    )
    return ButtonUnmaskField(ctx, btn_xy, targets, target_xys, all_cubes, sheet, vlm_meta)
