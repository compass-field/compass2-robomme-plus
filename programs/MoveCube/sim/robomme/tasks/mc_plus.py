"""Compass2 task field for RoboMME / RoboMME-Plus MoveCube.

Supports all original RoboMME methods (peg_push, gripper_push, grasp_putdown) and
all RoboMME-Plus methods (hook, poke, scoop, ball, cue), with:
  - Geometry-first perception (mc_video.py + plus_geo.py)
  - Evidence self-checks (evidence_check.py)
  - Compile / rebuild model calls (ctx.compile / ctx.rebuild) + AnswerSheet look-and-answer
  - Continuous runtime premise monitoring (TargetCubeStillThere, GoalSiteStillThere,
    ToolGraspHeld, TrialResetDetector)
  - Bounded hover -> channel pregrasp (contact stays with the policy!) + field-guided
    transport & actuation stages + FailureCounter retries that change approach.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from field import Bump, Stage, Workspace
from tasks import answer_sheet as asr
from tasks import evidence_check as ec
from tasks import mc_video as mv
from tasks import plus_geo as pg
from tasks.plus_retry import FailureCounter, FallbackLadder, verify_target
from tasks.premises import BROKEN, OK, UNKNOWN, Check, Premise, PremiseMonitor, Resolution
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="MoveCube",
    build_plus="tasks.mc_plus:build_plus",
    skill="mc",
    injector="tools.mc.inject:make",
    opts={"max_model_calls": 4, "reserve_steps": 140},
)

BASE_XY = np.array([-0.615, 0.0], dtype=float)


def _quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=float)


def _quat_yaw_pitch(yaw: float, pitch: float = 0.0) -> np.ndarray:
    """Target hand quaternion (w,x,y,z) for world Z yaw and forward pitch (rad)."""
    qz = np.array([math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)], dtype=float)
    q_home = np.array([0.0, 1.0, 0.0, 0.0], dtype=float)
    qy_local = np.array([math.cos(-0.5 * pitch), 0.0, math.sin(-0.5 * pitch), 0.0], dtype=float)
    q = _quat_mul(qz, _quat_mul(q_home, qy_local))
    return q / (np.linalg.norm(q) + 1e-12)


def _closest_yaw(target_yaw: float, current_yaw: float, allow_pi_flip: bool = True) -> float:
    """Wrap target_yaw (optionally modulo pi) closest to current_yaw."""
    cands = [target_yaw]
    if allow_pi_flip:
        cands.append(target_yaw + math.pi)
    best = target_yaw
    best_d = 1e9
    for c in cands:
        d = (c - current_yaw + math.pi) % (2 * math.pi) - math.pi
        if abs(d) < best_d:
            best_d = abs(d)
            best = current_yaw + d
    return best


def _reachable(xy) -> bool:
    r = float(np.linalg.norm(np.asarray(xy, dtype=float)[:2] - BASE_XY))
    return 0.26 <= r <= 0.73


def _rot2(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]], dtype=float)


def _ee_axes(yaw: float) -> tuple[np.ndarray, np.ndarray]:
    """Local (X_ee, Y_ee) unit 2D axes for R_z(yaw) @ R_x(pi): +X=[c,s], +Y=[s,-c]."""
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([c, s], dtype=float), np.array([s, -c], dtype=float)


def _unit2(v, fallback=(1.0, 0.0)) -> np.ndarray:
    v = np.asarray(v, dtype=float)[:2]
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else np.asarray(fallback, dtype=float)


def _make_video_sheet(rgb_arr: np.ndarray, indices: list, out_path: Path):
    """Save a compact contact sheet of key conditioning-video frames."""
    cols = min(3, max(1, len(indices)))
    rows = (len(indices) + cols - 1) // cols
    h, w = rgb_arr[0].shape[:2]
    canvas = Image.new("RGB", (cols * w, rows * h), "black")
    for i, item in enumerate(indices):
        idx, lab = item if isinstance(item, (tuple, list)) else (int(item), "")
        im = Image.fromarray(rgb_arr[int(idx)])
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, 140, 16], fill=(0, 0, 0))
        d.text((3, 2), f"t={idx} {lab}", fill=(255, 255, 0))
        r, c = divmod(i, cols)
        canvas.paste(im, (c * w, r * h))
    canvas.save(out_path)


def _format_geo_regions(sc_merged: pg.Scene, scene_info: dict, vid_res: dict) -> str:
    lines = [
        f"Mechanical video hint (may be wrong; verify visually): method={vid_res['method']} "
        f"(confidence={vid_res['confidence']}, reasons={'; '.join(vid_res['reasons'])})",
        "Objects in overlay_geo.png:",
    ]
    for o in sc_merged.objects:
        lines.append(
            f"  id={o.id}: xy=({o.xy[0]:+.3f},{o.xy[1]:+.3f}) top={o.top:.3f} "
            f"L={o.length:.3f} W={o.width:.3f} shape={o.shape} kind={o.kind} colour={o.colour.get('name')}"
        )
    return "\n".join(lines) + "\n"


def _seg_dist_2d(pt, a, b) -> float:
    pt = np.asarray(pt, dtype=float)[:2]
    a = np.asarray(a, dtype=float)[:2]
    b = np.asarray(b, dtype=float)[:2]
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-10:
        return float(np.linalg.norm(pt - a))
    t = float(np.clip(np.dot(pt - a, ab) / denom, 0.0, 1.0))
    return float(np.linalg.norm(pt - (a + t * ab)))


def _ramp_clearance(pt, ramp: dict | None) -> float:
    if not ramp:
        return 9.9
    lo = ramp.get("lo_xy", ramp["xy"])
    hi = ramp.get("hi_xy", ramp["xy"])
    return min(float(np.linalg.norm(np.asarray(pt, dtype=float)[:2] - np.asarray(ramp["xy"], dtype=float)[:2])),
               _seg_dist_2d(pt, lo, hi))


def _make_bumps(scene_info: dict, exclude_xy=(), margin: float = 0.025) -> list[Bump]:
    """Always build fresh Bump instances (never shared across stages)."""
    bumps = []
    ex = [np.asarray(p, dtype=float)[:2] for p in exclude_xy if p is not None]

    def _excluded(p):
        p2 = np.asarray(p, dtype=float)[:2]
        return any(np.linalg.norm(p2 - e) < 0.055 for e in ex)

    c = scene_info.get("cube")
    if c and not _excluded(c["xy"]):
        bumps.append(Bump("cube", [c["xy"][0], c["xy"][1], 0.02], [0.045, 0.045, 0.05]))
    b = scene_info.get("ball")
    if b and not _excluded(b["xy"]):
        bumps.append(Bump("ball", [b["xy"][0], b["xy"][1], 0.025], [0.045, 0.045, 0.055]))
    r = scene_info.get("ramp")
    if r and not _excluded(r["xy"]):
        bumps.append(Bump("ramp", [r["xy"][0], r["xy"][1], r["top"] * 0.5], [0.13, 0.13, r["top"] * 0.6 + 0.03]))
    cu = scene_info.get("cue")
    if cu and not _excluded(cu.get("grasp_xy", cu.get("xy"))):
        px = cu.get("pivot_xy", cu.get("xy"))
        bumps.append(Bump("cue", [px[0], px[1], 0.06], [0.09, 0.09, 0.08]))
    for idx, tl in enumerate(scene_info.get("tools") or []):
        if _excluded(tl["xy"]) or _excluded(tl["grasp_xy"]):
            continue
        bumps.append(Bump(f"tool{idx}", [tl["xy"][0], tl["xy"][1], 0.02],
                          [max(0.045, tl["width"] * 0.6 + margin), max(0.045, tl["width"] * 0.6 + margin), 0.045]))
    return bumps


# ----------------------------------------------------------------------------------------------- Premises
class TargetCubeStillThere(Premise):
    name = "target_cube_still_there"
    cost = 0
    stale_after = 45

    def __init__(self, field_ref: "MoveCubeField", radius: float = 0.065):
        self.field = field_ref
        self.radius = radius
        self._last = Check(OK)
        self._last_step = -99

    def check(self, o, step: int) -> Check:
        if not self.field.check_cube_premise_active(o):
            self._last = Check(OK)
            return self._last
        if np.linalg.norm(o.p[:2] - self.field.cube_xy) < 0.10:
            self._last = Check(OK)
            return self._last
        interval = 2 if self.field.monitor.win is not None else 6
        if step - self._last_step < interval:
            return self._last
        self._last_step = step
        fr_f = pg.frame_from_obs(o, "front")
        sc_f = pg.detect(fr_f, **mv.MC_GEO_KW)
        if sc_f.plane_inliers < 0.12:
            self._last = Check(UNKNOWN, "plane uncertain")
            return self._last
        near = [ob for ob in sc_f.objects if np.linalg.norm(np.array(ob.xy) - self.field.cube_xy) < self.radius and 0.022 <= ob.top <= 0.065]
        if near:
            self._last = Check(OK)
            return self._last
        uv = pg.project(np.array([self.field.cube_xy[0], self.field.cube_xy[1], 0.025]), fr_f.extrinsic, fr_f.K)
        u, v = int(round(uv[0])), int(round(uv[1]))
        if sc_f.robot is not None and 0 <= u < sc_f.robot.shape[1] and 0 <= v < sc_f.robot.shape[0] and sc_f.robot[v, u]:
            self._last = Check(UNKNOWN, "robot occluding cube")
            return self._last
        if self.field.expect_holding() and self.field.method in ("peg_push", "hook", "poke", "scoop"):
            for ob in sc_f.objects:
                if ob.top >= 0.015 and np.linalg.norm(np.array(ob.xy) - self.field.cube_xy) < max(0.065, ob.length * 0.55):
                    self._last = Check(UNKNOWN, "tool occluding cube")
                    return self._last
        self._last = Check(BROKEN, f"cube not seen near {self.field.cube_xy.round(3).tolist()}")
        return self._last

    def resolve(self, window):
        if not window.frames:
            return None
        _, o_last = window.frames[-1]
        fr_f = pg.frame_from_obs(o_last, "front")
        fr_w = pg.frame_from_obs(o_last, "wrist")
        sf, sm = mv.detect_mc(fr_f, fr_w)
        info = mv.classify_scene(fr_f, sf, sm)
        cube = info.get("cube")
        if cube is not None:
            return Resolution(True, {"cube_xy": cube["xy"]}, "evidence:re_detected_cube")
        return None

    def best_guess(self, window):
        return Resolution(True, {"cube_xy": self.field.cube_xy.tolist()}, "best_guess:keep_cube_xy")


class GoalSiteStillThere(Premise):
    name = "goal_site_still_there"
    cost = 0
    stale_after = 45

    def __init__(self, field_ref: "MoveCubeField", radius: float = 0.075):
        self.field = field_ref
        self.radius = radius
        self._last = Check(OK)
        self._last_step = -99
        self._broken_streak = 0

    def check(self, o, step: int) -> Check:
        if self.field.done:
            self._broken_streak = 0
            return Check(OK)
        if np.linalg.norm(o.p[:2] - self.field.target_xy) < 0.10:
            self._broken_streak = 0
            self._last = Check(OK)
            return self._last
        interval = 3 if self.field.monitor.win is not None else 10
        if step - self._last_step < interval:
            return self._last
        self._last_step = step
        fr_f = pg.frame_from_obs(o, "front")
        sc_f = pg.detect(fr_f, **mv.MC_GEO_KW)
        near = [ob for ob in sc_f.objects if np.linalg.norm(np.array(ob.xy) - self.field.target_xy) < self.radius and ob.top <= 0.025]
        if near:
            self._broken_streak = 0
            self._last = Check(OK)
            return self._last
        on_targ = [ob for ob in sc_f.objects if np.linalg.norm(np.array(ob.xy) - self.field.target_xy) < 0.065 and 0.020 <= ob.top <= 0.075]
        if on_targ:
            self._broken_streak = 0
            self._last = Check(OK)
            return self._last
        # Held tool (peg/hook/poke/scoop) can extend across the target disc without being in sc_f.robot
        if self.field.expect_holding() and self.field.method in ("peg_push", "hook", "poke", "scoop"):
            for ob in sc_f.objects:
                if ob.top >= 0.015 and np.linalg.norm(np.array(ob.xy) - self.field.target_xy) < max(0.065, ob.length * 0.60):
                    self._broken_streak = 0
                    self._last = Check(UNKNOWN, "tool occluding target")
                    return self._last
        uv = pg.project(np.array([self.field.target_xy[0], self.field.target_xy[1], 0.008]), fr_f.extrinsic, fr_f.K)
        u, v = int(round(uv[0])), int(round(uv[1]))
        if sc_f.robot is not None and 0 <= u < sc_f.robot.shape[1] and 0 <= v < sc_f.robot.shape[0] and sc_f.robot[v, u]:
            self._last = Check(UNKNOWN, "robot occluding target")
            return self._last
        self._broken_streak += 1
        need = 3 if (self.field.expect_holding() and self.field.method in ("peg_push", "hook", "poke", "scoop")) else 2
        if self._broken_streak < need:
            self._last = Check(UNKNOWN, f"target briefly unseen ({self._broken_streak}/{need})")
            return self._last
        self._last = Check(BROKEN, f"target not seen near {self.field.target_xy.round(3).tolist()}")
        return self._last

    def resolve(self, window):
        if not window.frames:
            return None
        _, o_last = window.frames[-1]
        fr_f = pg.frame_from_obs(o_last, "front")
        sf, sm = mv.detect_mc(fr_f)
        info = mv.classify_scene(fr_f, sf, sm)
        if info.get("target"):
            return Resolution(True, {"target_xy": info["target"]["xy"]}, "evidence:re_detected_target")
        return None

    def best_guess(self, window):
        return Resolution(True, {"target_xy": self.field.target_xy.tolist()}, "best_guess:keep_target_xy")


class ToolGraspHeld(Premise):
    name = "tool_grasp_held"
    cost = 0

    def __init__(self, field_ref: "MoveCubeField"):
        self.field = field_ref
        self.empty_run = 0
        self.open_run = 0

    def check(self, o, step: int) -> Check:
        if not self.field.expect_holding():
            self.empty_run = 0
            self.open_run = 0
            return Check(OK)
        if o.finger <= 0.004:
            self.empty_run += 1
        else:
            self.empty_run = 0
        if o.finger >= 0.036:
            self.open_run += 1
        else:
            self.open_run = 0
        if self.empty_run >= 6:
            return Check(BROKEN, f"gripper closed empty (finger={o.finger:.4f})")
        if self.open_run >= 4:
            return Check(BROKEN, f"held object dropped (finger={o.finger:.4f})")
        return Check(OK)

    def resolve(self, window):
        return Resolution(True, {"retry_grasp": True}, "evidence:retry_grasp")

    def best_guess(self, window):
        return Resolution(True, {"retry_grasp": True}, "best_guess:retry_grasp")


# ----------------------------------------------------------------------------------------------- Field
class MoveCubeField:
    """Multi-method potential field for MoveCube (original + Plus)."""

    def __init__(self, ctx, method: str, scene_info: dict, plan_cfg: dict, vid_res: dict,
                 sheet: asr.AnswerSheet, ladder: FallbackLadder):
        self.ctx = ctx
        self.log = ctx.log
        self.method = method
        self.scene_info = scene_info
        self.cfg = plan_cfg
        self.vid_res = vid_res
        self.sheet = sheet
        self.ladder = ladder
        self.fc = FailureCounter(reperceive_after=2, give_up_after=5, log=ctx.log)

        self.cube_xy = np.asarray(plan_cfg["cube_xy"], dtype=float)
        self.target_xy = np.asarray(plan_cfg["target_xy"], dtype=float)
        self.grasp_xy = np.asarray(plan_cfg.get("grasp_xy", self.cube_xy), dtype=float)
        self.grasp_z = float(plan_cfg.get("grasp_z", 0.020))
        self.grasp_yaw = plan_cfg.get("grasp_yaw")
        self.shaft_dir = _unit2(plan_cfg.get("shaft_dir", [1.0, 0.0]))
        self.L_tool = float(plan_cfg.get("L_tool", 0.25))
        self.hook_bend_vec = np.asarray(plan_cfg.get("hook_bend_vec", [0.0, 0.0]), dtype=float)
        self.pivot_xy = np.asarray(plan_cfg.get("pivot_xy", self.grasp_xy + 0.09 * self.shaft_dir), dtype=float)
        self.L_pivot = float(plan_cfg.get("L_pivot", 0.09))
        self.ramp = plan_cfg.get("ramp")

        self.tool_dir_in_ee = 1.0
        self.hook_bend_y_in_ee = 0.0
        self.grasp_approach = "top-grasp"

        self.stages: list[Stage] = []
        self.k = 0
        self._changed = True
        self.done = False
        self.stage_enter_step = 0
        self.min_pick_z = 1.0
        self.dwell_start: int | None = None
        self.trial = 1
        self._stroke_done = False
        self._trial_post_action = False
        self._saw_open_in_pick = False
        self._p_hist = []
        self._hook_cube_on_target = False
        self._pick_yaw: float | None = None
        self._desired_tip_xy: np.ndarray | None = None
        self.empty_close_steps = 0
        self.empty_close_steps = 0
        self._saw_open_in_pick = False

        self.monitor = PremiseMonitor(
            [TargetCubeStillThere(self), GoalSiteStillThere(self), ToolGraspHeld(self)],
            step_limit=ctx.step_limit,
            reserve=int(ctx.opts.get("reserve_steps", 140)),
            quiet=6,
            quiet_max=45,
            rebuild=self._rebuild,
            on_resolved=self._resolved,
            log=ctx.log,
            trace=ctx.trace,
        )
        self._build_stages()

    # ---- state queries for premises
    def check_cube_premise_active(self, o=None) -> bool:
        s = self.stage().name
        if self.method == "grasp_putdown":
            if o is not None and o.finger < 0.032:
                return False
            return s in ("approach", "pick", "pregrasp", "close_pick")
        if self.method == "gripper_push":
            return False
        return s in ("approach", "pick", "pregrasp", "close_pick", "lift", "align", "lower")

    def expect_holding(self) -> bool:
        s = self.stage().name
        if self.method == "gripper_push":
            return False
        if self.method == "peg_push" and s == "hook_cube":
            # Policy intentionally opens gripper at end of hook_cube; only guard immediate empty lift
            return (self.ctx.episode.steps - self.stage_enter_step) < 20
        return s in ("lift", "align", "pre_lower", "lower", "pull", "push", "slide", "carry", "dump", "place", "aim")

    # ---- stage builders
    def _grasp_quat(self, cur_yaw: float = 0.0) -> np.ndarray | None:
        if self.grasp_yaw is None:
            return None
        y = _closest_yaw(self.grasp_yaw, cur_yaw, allow_pi_flip=(self.method != "cue"))
        return _quat_yaw_pitch(y, 0.0)

    def _build_stages(self):
        self.k = 0
        self._changed = True
        self.stage_enter_step = 0
        self.min_pick_z = 1.0
        self.dwell_start = None
        self._saw_open_in_pick = False
        self.empty_close_steps = 0
        self._p_hist = []
        self._hook_cube_on_target = False
        self._pick_yaw = None
        self._desired_tip_xy = None
        self._stroke_done = False
        self._trial_post_action = False

        if self.method == "gripper_push":
            mid = 0.5 * (self.cube_xy + self.target_xy)
            rad = 0.5 * float(np.linalg.norm(self.target_xy - self.cube_xy)) + 0.16
            bumps = _make_bumps(self.scene_info, exclude_xy=[self.cube_xy, self.target_xy])
            self.stages = [
                Stage("push", [mid[0], mid[1], 0.04], [0.04, 0.04, 0.05],
                      Workspace([mid[0], mid[1], 0.0], rad, 0.26), bumps,
                      prompt=self.ctx.instruction, gripper=1.0),
            ]
            return

        if self.method == "grasp_putdown":
            g = self.cube_xy
            t = self.target_xy
            b0 = _make_bumps(self.scene_info, exclude_xy=[g, t])
            b1 = _make_bumps(self.scene_info, exclude_xy=[g, t])
            b2 = _make_bumps(self.scene_info, exclude_xy=[g, t])
            b3 = _make_bumps(self.scene_info, exclude_xy=[g, t])
            self.stages = [
                Stage("approach", [g[0], g[1], 0.14], [0.03, 0.03, 0.04],
                      Workspace([g[0], g[1], 0.0], 0.0, 0.0), b0,
                      prompt="pick up the red cube and place it on the target", gripper=1.0),
                Stage("pick", [g[0], g[1], 0.022], [0.035, 0.035, 0.05],
                      Workspace([g[0], g[1], 0.0], 0.045, 0.18, guard=0.3), b1,
                      prompt="pick up the red cube and place it on the target", gripper=1.0),
                Stage("pregrasp", [g[0], g[1], 0.028], [0.015, 0.015, 0.015],
                      Workspace([g[0], g[1], 0.0], 0.0, 0.0), b2,
                      prompt="pick up the red cube and place it on the target", gripper=1.0, floor_z=0.008),
                Stage("place", [t[0], t[1], 0.04], [0.05, 0.05, 0.06],
                      Workspace([t[0], t[1], 0.0], 0.12, 0.28), b3,
                      prompt=self.ctx.instruction, gripper=-1.0),
            ]
            return

        if self.method == "peg_push":
            g = self.grasp_xy
            mid = 0.5 * (self.cube_xy + self.target_xy)
            rad = 0.5 * float(np.linalg.norm(self.target_xy - self.cube_xy)) + 0.18
            gq = self._grasp_quat()
            b0 = _make_bumps(self.scene_info, exclude_xy=[g])
            b1 = _make_bumps(self.scene_info, exclude_xy=[g])
            b2 = _make_bumps(self.scene_info, exclude_xy=[g])
            b3 = _make_bumps(self.scene_info, exclude_xy=[self.cube_xy, self.target_xy, g])
            self.stages = [
                Stage("approach", [g[0], g[1], 0.14], [0.03, 0.03, 0.04],
                      Workspace([g[0], g[1], 0.0], 0.0, 0.0), b0,
                      prompt=self.ctx.instruction, gripper=1.0, target_quat=gq),
                Stage("pick", [g[0], g[1], 0.020], [0.04, 0.04, 0.05],
                      Workspace([g[0], g[1], 0.0], 0.085, 0.20, guard=0.3), b1,
                      prompt=self.ctx.instruction, gripper=1.0, target_quat=gq),
                Stage("pregrasp", [g[0], g[1], 0.022], [0.015, 0.015, 0.015],
                      Workspace([g[0], g[1], 0.0], 0.0, 0.0), b2,
                      prompt=self.ctx.instruction, gripper=1.0, floor_z=0.008, target_quat=gq),
                Stage("hook_cube", [mid[0], mid[1], 0.04], [0.04, 0.04, 0.05],
                      Workspace([mid[0], mid[1], 0.0], rad, 0.28), b3,
                      prompt=self.ctx.instruction, gripper=-1.0),
            ]
            return

        # Plus tool / ball / cue methods: approach -> pick -> (pregrasp -> close_pick) -> lift -> execute
        g = self.grasp_xy
        gz = self.grasp_z
        gq = self._grasp_quat()
        prompt_pick = "pick up the cube" if self.method == "ball" else "pick up the peg"
        b0 = _make_bumps(self.scene_info, exclude_xy=[g])
        b1 = _make_bumps(self.scene_info, exclude_xy=[g])
        b2 = _make_bumps(self.scene_info, exclude_xy=[g])
        b3 = _make_bumps(self.scene_info, exclude_xy=[g])
        b4 = _make_bumps(self.scene_info, exclude_xy=[g])
        is_cue = self.method == "cue"
        pick_r = 0.0 if is_cue else 0.055
        close_r = 0.0 if is_cue else 0.045
        fz_pick = max(0.008, gz - 0.012) if is_cue else 0.008
        self.stages = [
            Stage("approach", [g[0], g[1], gz + 0.13], [0.04, 0.04, 0.04],
                  Workspace([g[0], g[1], 0.0], 0.0, 0.0), b0,
                  prompt=prompt_pick, gripper=1.0, target_quat=gq),
            Stage("pick", [g[0], g[1], gz], [0.04, 0.04, 0.05] if not is_cue else [0.018, 0.018, 0.018],
                  Workspace([g[0], g[1], 0.0], pick_r, gz + 0.15, guard=0.3), b1,
                  prompt=prompt_pick, gripper=1.0, floor_z=fz_pick, target_quat=gq),
            Stage("pregrasp", [g[0], g[1], gz + 0.014], [0.015, 0.015, 0.015],
                  Workspace([g[0], g[1], 0.0], 0.0, 0.0), b2,
                  prompt=prompt_pick, gripper=1.0, floor_z=fz_pick, target_quat=gq),
            Stage("close_pick", [g[0], g[1], gz + 0.008], [0.03, 0.03, 0.03] if not is_cue else [0.015, 0.015, 0.015],
                  Workspace([g[0], g[1], 0.0], close_r, gz + 0.06), b3,
                  prompt=prompt_pick, gripper=1.0, floor_z=fz_pick, target_quat=gq),
            Stage("lift", [g[0], g[1], 0.24 if self.method != "cue" else max(0.118, gz)],
                  [0.02, 0.02, 0.02], Workspace([g[0], g[1], 0.0], 0.0, 0.0), b4,
                  prompt=self.ctx.instruction, gripper=-1.0),
        ]

    def _build_post_lift_stages(self, o):
        """Append Plus execution stages once tool/ball/cue is securely grasped."""
        cur_yaw = float(o.rpy[2]) if len(o.rpy) >= 3 else 0.0
        ref_yaw = self._pick_yaw if self._pick_yaw is not None else cur_yaw
        # Use R_z(ref_yaw) @ R_x(pi) axes to decompose initial table shaft_dir & hook_bend_vec cleanly
        x_pick, y_pick = _ee_axes(ref_yaw)
        self.tool_dir_in_ee = 1.0 if float(np.dot(self.shaft_dir, x_pick)) >= 0.0 else -1.0
        self.hook_bend_y_in_ee = float(np.dot(self.hook_bend_vec, y_pick))

        d_ct = _unit2(self.target_xy - self.cube_xy)
        dist_ct = float(np.linalg.norm(self.target_xy - self.cube_xy))
        tail = []

        if self.method == "hook":
            # Inner corner of L-hook is ~1.5cm closer to handle than outer bend tip
            L_hook = max(0.18, self.L_tool - 0.015)
            # Orient hook shaft pointing from target -> cube (-d_ct) so pulling moves along +d_ct
            want_axis = -d_ct
            yaw_goal = math.atan2(want_axis[1], want_axis[0])
            if self.tool_dir_in_ee < 0:
                yaw_goal += math.pi
            yaw_goal = _closest_yaw(yaw_goal, cur_yaw, allow_pi_flip=False)
            xg, yg = _ee_axes(yaw_goal)
            tip_offset_world = (self.tool_dir_in_ee * L_hook) * xg + self.hook_bend_y_in_ee * yg
            # Land L-bend ~4.5cm behind cube (-d_ct) so pulling along +d_ct hooks cube onto target
            tip_start = self.cube_xy - 0.045 * d_ct
            land_xy = tip_start - tip_offset_world
            end_xy = land_xy + (dist_ct + 0.022) * d_ct
            if not (_reachable(land_xy) and _reachable(end_xy)):
                # Fallback: flip shaft orientation
                want_axis = d_ct
                yaw_goal = math.atan2(want_axis[1], want_axis[0]) + (math.pi if self.tool_dir_in_ee < 0 else 0.0)
                yaw_goal = _closest_yaw(yaw_goal, cur_yaw, allow_pi_flip=False)
                xg, yg = _ee_axes(yaw_goal)
                tip_offset_world = (self.tool_dir_in_ee * L_hook) * xg + self.hook_bend_y_in_ee * yg
                tip_start = self.cube_xy - 0.045 * d_ct
                land_xy = tip_start - tip_offset_world
                end_xy = land_xy + (dist_ct + 0.022) * d_ct
            self._desired_tip_xy = tip_start.copy()
            q_hook = _quat_yaw_pitch(yaw_goal, 0.0)
            tail = [
                Stage("align", [land_xy[0], land_xy[1], 0.24], [0.02, 0.02, 0.02],
                      Workspace(land_xy, 0.0, 0.0), _make_bumps(self.scene_info, exclude_xy=[self.cube_xy]),
                      prompt=self.ctx.instruction, gripper=-1.0, target_quat=q_hook),
                Stage("pre_lower", [land_xy[0], land_xy[1], 0.14], [0.015, 0.015, 0.015],
                      Workspace(land_xy, 0.0, 0.0), [],
                      prompt=self.ctx.instruction, gripper=-1.0, target_quat=q_hook),
                Stage("lower", [land_xy[0], land_xy[1], 0.024], [0.015, 0.015, 0.015],
                      Workspace(land_xy, 0.0, 0.0), [],
                      prompt=self.ctx.instruction, gripper=-1.0, target_quat=q_hook, floor_z=0.010),
                Stage("pull", [end_xy[0], end_xy[1], 0.023], [0.015, 0.015, 0.015],
                      Workspace(end_xy, 0.0, 0.0), [],
                      prompt=self.ctx.instruction, gripper=-1.0, target_quat=q_hook, floor_z=0.010),
                Stage("done", [end_xy[0], end_xy[1], 0.140], [0.02, 0.02, 0.02],
                      Workspace(end_xy, 0.0, 0.0), [],
                      prompt=self.ctx.instruction, gripper=-1.0, target_quat=q_hook),
            ]

        elif self.method == "poke":
            # Find reachable push shaft angle near d_ct clearing ramp/cue/distractors along whole sweep
            r_info = self.scene_info.get("ramp")
            other_tools = [
                np.asarray(tl["xy"], dtype=float)
                for tl in (self.scene_info.get("tools") or [])
                if np.linalg.norm(np.array(tl["grasp_xy"]) - self.grasp_xy) >= 0.06
            ]
            if self.scene_info.get("cue"):
                other_tools.append(np.asarray(self.scene_info["cue"]["pivot_xy"], dtype=float))
            if self.scene_info.get("ball"):
                other_tools.append(np.asarray(self.scene_info["ball"]["xy"], dtype=float))
            best_dir = d_ct
            best_score = -1e9
            for ang_deg in (0, -15, 15, -25, 25, -35, 35, -50, 50, -65, 65, -80, 80):
                cand = _rot2(math.radians(ang_deg)) @ d_ct
                cand_land = (self.cube_xy - 0.045 * d_ct) - self.L_tool * cand
                cand_end = (self.target_xy - 0.018 * d_ct) - self.L_tool * cand
                if not (_reachable(cand_land) and _reachable(cand_end)):
                    continue
                hand_pts = [cand_land + a * (cand_end - cand_land) for a in np.linspace(0.0, 1.0, 6)]
                shaft_pts = [hp + s * self.L_tool * cand for hp in hand_pts for s in (0.0, 0.35, 0.65)]
                min_ramp_h = min((_ramp_clearance(hp, r_info) for hp in hand_pts), default=9.9)
                min_ramp_s = min((_ramp_clearance(sp, r_info) for sp in shaft_pts), default=9.9)
                min_tl = min((float(np.linalg.norm(sp - ot)) for sp in shaft_pts for ot in other_tools), default=9.9)
                margin = min(min_ramp_h - 0.21, min_ramp_s - 0.14, min_tl - 0.11)
                if margin >= 0.0:
                    best_dir = cand
                    break
                if margin > best_score:
                    best_score = margin
                    best_dir = cand
            yaw_goal = math.atan2(best_dir[1], best_dir[0]) + (math.pi if self.tool_dir_in_ee < 0 else 0.0)
            yaw_goal = _closest_yaw(yaw_goal, cur_yaw, allow_pi_flip=False)
            xg, _ = _ee_axes(yaw_goal)
            tip_off = (self.tool_dir_in_ee * self.L_tool) * xg
            land_xy = (self.cube_xy - 0.045 * d_ct) - tip_off
            end_xy = (self.target_xy - 0.018 * d_ct) - tip_off
            back_xy = end_xy - 0.025 * d_ct
            q_poke = _quat_yaw_pitch(yaw_goal, 0.0)
            tail = [
                Stage("align", [land_xy[0], land_xy[1], 0.24], [0.02, 0.02, 0.02],
                      Workspace(land_xy, 0.0, 0.0), _make_bumps(self.scene_info, exclude_xy=[self.cube_xy]),
                      prompt=self.ctx.instruction, gripper=-1.0, target_quat=q_poke),
                Stage("lower", [land_xy[0], land_xy[1], 0.023], [0.015, 0.015, 0.015],
                      Workspace(land_xy, 0.0, 0.0), [],
                      prompt=self.ctx.instruction, gripper=-1.0, target_quat=q_poke, floor_z=0.010),
                Stage("push", [end_xy[0], end_xy[1], 0.022], [0.015, 0.015, 0.015],
                      Workspace(end_xy, 0.0, 0.0), [],
                      prompt=self.ctx.instruction, gripper=-1.0, target_quat=q_poke, floor_z=0.010),
                Stage("done", [back_xy[0], back_xy[1], 0.095], [0.02, 0.02, 0.02],
                      Workspace(back_xy, 0.0, 0.0), [],
                      prompt=self.ctx.instruction, gripper=-1.0, target_quat=q_poke),
            ]

        elif self.method == "scoop":
            L_pan = max(0.085, min(0.115, self.L_tool - 0.015))
            r_info = self.scene_info.get("ramp")
            d_in = d_ct
            for ang_deg in (0, 25, -25, 50, -50, 90, -90, 140, -140, 180):
                cand = _rot2(math.radians(ang_deg)) @ d_ct
                cand_pre = self.cube_xy - (L_pan + 0.095) * cand
                cand_end = self.cube_xy - (L_pan - 0.025) * cand
                if _reachable(cand_pre) and _reachable(cand_end):
                    if r_info and min(_ramp_clearance(cand_pre, r_info), _ramp_clearance(cand_end, r_info)) < 0.20:
                        continue
                    d_in = cand
                    break
            yaw_scoop = math.atan2(d_in[1], d_in[0]) + (math.pi if self.tool_dir_in_ee < 0 else 0.0)
            yaw_scoop = _closest_yaw(yaw_scoop, cur_yaw, allow_pi_flip=False)
            xg, _ = _ee_axes(yaw_scoop)
            tray_dir = self.tool_dir_in_ee * xg  # equals d_in
            pre_xy = self.cube_xy - (L_pan + 0.090) * tray_dir
            scoop_end_xy = self.cube_xy - (L_pan - 0.025) * tray_dir
            carry_xy = self.target_xy - min(0.145, L_pan + 0.035) * tray_dir
            p_sgn = self.tool_dir_in_ee
            q_scoop = _quat_yaw_pitch(yaw_scoop, 0.13 * p_sgn)
            q_carry = _quat_yaw_pitch(yaw_scoop, 0.04 * p_sgn)
            q_dump = _quat_yaw_pitch(yaw_scoop, 0.34 * p_sgn)
            tail = [
                Stage("align", [pre_xy[0], pre_xy[1], 0.20], [0.02, 0.02, 0.02],
                      Workspace(pre_xy, 0.0, 0.0), _make_bumps(self.scene_info, exclude_xy=[self.cube_xy]),
                      prompt=self.ctx.instruction, gripper=-1.0, target_quat=q_scoop),
                Stage("lower", [pre_xy[0], pre_xy[1], 0.048], [0.015, 0.015, 0.015],
                      Workspace(pre_xy, 0.0, 0.0), [],
                      prompt=self.ctx.instruction, gripper=-1.0, target_quat=q_scoop, floor_z=0.012),
                Stage("slide", [scoop_end_xy[0], scoop_end_xy[1], 0.048], [0.015, 0.015, 0.015],
                      Workspace(scoop_end_xy, 0.0, 0.0), [],
                      prompt=self.ctx.instruction, gripper=-1.0, target_quat=q_scoop, floor_z=0.012),
                Stage("carry", [carry_xy[0], carry_xy[1], 0.20], [0.02, 0.02, 0.02],
                      Workspace(carry_xy, 0.0, 0.0), [],
                      prompt=self.ctx.instruction, gripper=-1.0, target_quat=q_carry),
                Stage("dump", [carry_xy[0], carry_xy[1], 0.115], [0.015, 0.015, 0.015],
                      Workspace(carry_xy, 0.0, 0.0), [],
                      prompt=self.ctx.instruction, gripper=-1.0, target_quat=q_dump),
                Stage("done", [carry_xy[0], carry_xy[1], 0.130], [0.02, 0.02, 0.02],
                      Workspace(carry_xy, 0.0, 0.0), [],
                      prompt=self.ctx.instruction, gripper=-1.0, target_quat=q_dump),
            ]

        elif self.method == "ball":
            ramp = self.ramp or self.scene_info.get("ramp")
            if ramp:
                hi = np.asarray(ramp["hi_xy"], dtype=float)
                lo = np.asarray(ramp["lo_xy"], dtype=float)
                # Drop along ramp centerline ~45-70% up from lo toward hi so z_ramp ~ 0.06m
                best_xy, best_z = 0.5 * (hi + lo), 0.06
                best_err = 1e9
                target_z = float(np.clip(0.060, 0.35 * ramp["top"], 0.78 * ramp["top"]))
                for alpha in np.linspace(0.20, 0.85, 14):
                    p = lo + alpha * (hi - lo)
                    zr = mv.ramp_height_at(ramp, p)
                    if abs(zr - target_z) < best_err:
                        best_err = abs(zr - target_z)
                        best_xy, best_z = p, zr
                drop_xy = best_xy
                drop_z = best_z + 0.018
                lift_z = max(0.24, ramp["top"] + 0.07)
            else:
                drop_xy = self.cube_xy - 0.20 * d_ct
                drop_z = 0.08
                lift_z = 0.24
            tail = [
                Stage("align", [drop_xy[0], drop_xy[1], lift_z], [0.02, 0.02, 0.02],
                      Workspace(drop_xy, 0.0, 0.0), [],
                      prompt=self.ctx.instruction, gripper=-1.0),
                Stage("lower", [drop_xy[0], drop_xy[1], drop_z], [0.012, 0.012, 0.012],
                      Workspace(drop_xy, 0.0, 0.0), [],
                      prompt=self.ctx.instruction, gripper=-1.0),
                Stage("release", [drop_xy[0], drop_xy[1], lift_z], [0.02, 0.02, 0.02],
                      Workspace(drop_xy, 0.0, 0.0), [],
                      prompt=self.ctx.instruction, gripper=1.0),
                Stage("done", [drop_xy[0], drop_xy[1], lift_z], [0.02, 0.02, 0.02],
                      Workspace(drop_xy, 0.0, 0.0), [],
                      prompt=self.ctx.instruction, gripper=1.0),
            ]

        elif self.method == "cue":
            aim_dir = _unit2(self.cube_xy - self.pivot_xy)
            yaw_aim = math.atan2(aim_dir[1], aim_dir[0]) + (math.pi if self.tool_dir_in_ee < 0 else 0.0)
            yaw_aim = _closest_yaw(yaw_aim, cur_yaw, allow_pi_flip=False)
            q_aim = _quat_yaw_pitch(yaw_aim, 0.0)
            pre_xy = self.pivot_xy - (self.L_pivot + 0.020) * aim_dir
            post_xy = self.pivot_xy - 0.005 * aim_dir
            z_cue = max(0.116, self.grasp_z + 0.002)
            tail = [
                Stage("aim", [pre_xy[0], pre_xy[1], z_cue], [0.012, 0.012, 0.012],
                      Workspace(pre_xy, 0.0, 0.0), [],
                      prompt=self.ctx.instruction, gripper=-1.0, target_quat=q_aim),
                Stage("stroke", [post_xy[0], post_xy[1], z_cue], [0.015, 0.015, 0.015],
                      Workspace(post_xy, 0.0, 0.0), [],
                      prompt=self.ctx.instruction, gripper=-1.0, target_quat=q_aim),
                Stage("done", [post_xy[0], post_xy[1], z_cue], [0.02, 0.02, 0.02],
                      Workspace(post_xy, 0.0, 0.0), [],
                      prompt=self.ctx.instruction, gripper=-1.0, target_quat=q_aim),
            ]

        self.stages.extend(tail)

    # ---- premise callbacks
    def _rebuild(self, window, info):
        if "tool_grasp_held" in info.get("broken", []):
            return None
        text = f"Why: {info['reason']}; broken: {info['broken']}; readings: {info['why']}\n"
        text += f"Method: {self.method}; previous cube={self.cube_xy.round(3).tolist()}, target={self.target_xy.round(3).tolist()}\n"
        ans, regions = self.ctx.rebuild(window.frames, text)
        if not ans or not ans.get("confident", False):
            return None
        rmap = {r["id"]: r for r in regions}
        out = {}
        cr = ans.get("cube_region")
        if cr in rmap:
            out["target_cube_still_there"] = Resolution(True, {"cube_xy": rmap[cr]["centre"][:2]}, "model")
        tr = ans.get("target_region")
        if tr in rmap:
            out["goal_site_still_there"] = Resolution(True, {"target_xy": rmap[tr]["centre"][:2]}, "model")
        return out or None

    def _resolved(self, name: str, r: Resolution):
        if name == "target_cube_still_there" and isinstance(r.value, dict) and "cube_xy" in r.value:
            nxy = np.asarray(r.value["cube_xy"], dtype=float)[:2]
            if np.linalg.norm(nxy - self.cube_xy) > 0.025:
                self.cube_xy = nxy
                if self.stage().name.startswith("finish_"):
                    self._append_finish_push(self.ctx.episode.obs)
                else:
                    self._build_stages()
        elif name == "goal_site_still_there" and isinstance(r.value, dict) and "target_xy" in r.value:
            nxy = np.asarray(r.value["target_xy"], dtype=float)[:2]
            if np.linalg.norm(nxy - self.target_xy) > 0.025:
                self.target_xy = nxy
                if self.stage().name.startswith("finish_"):
                    self._append_finish_push(self.ctx.episode.obs)
                elif self.expect_holding() and self.ctx.episode.obs is not None:
                    self.stages = self.stages[:self.k + 1]
                    self._build_post_lift_stages(self.ctx.episode.obs)
                    self._changed = True
                else:
                    self._build_stages()
        elif name == "tool_grasp_held":
            self._retry_grasp()

    def _retry_grasp(self):
        act = self.fc.fail(self.method, approach=self.grasp_approach, why="grasp missed or dropped")
        if act == "give_up":
            if self.stages[-1].name != "done":
                p_cur = self.ctx.episode.obs.p if self.ctx.episode.obs is not None else np.array([0.0, 0.0, 0.22])
                self.stages.append(Stage("done", [p_cur[0], p_cur[1], 0.22], [0.03, 0.03, 0.03],
                                         Workspace(p_cur[:2], 0.0, 0.0), [], prompt=self.ctx.instruction, gripper=1.0))
            self.k = len(self.stages) - 1
            self._changed = True
            return
        if act in ("retry", "reperceive") and self.ctx.episode.obs is not None:
            o = self.ctx.episode.obs
            fr_f = pg.frame_from_obs(o, "front")
            fr_w = pg.frame_from_obs(o, "wrist")
            sf, sm = mv.detect_mc(fr_f, fr_w)
            info = mv.classify_scene(fr_f, sf, sm)
            self.scene_info = info
            if self.method == "ball" and info.get("ball"):
                self.grasp_xy = np.asarray(info["ball"]["xy"], dtype=float)
            elif self.method == "cue" and info.get("cue"):
                self.grasp_xy = np.asarray(info["cue"]["grasp_xy"], dtype=float)
            elif self.method == "grasp_putdown" and info.get("cube"):
                self.grasp_xy = np.asarray(info["cube"]["xy"], dtype=float)
                self.cube_xy = self.grasp_xy.copy()
            elif info.get("tools"):
                want_kind = "hook" if self.method == "hook" else ("scoop" if self.method == "scoop" else "poke")
                cands = [t for t in info["tools"] if t.get("kind_geom") == want_kind]
                if not cands:
                    cands = [t for t in info["tools"] if min(np.linalg.norm(np.array(t["grasp_xy"]) - self.grasp_xy), np.linalg.norm(np.array(t["grasp_xy"]) - o.p[:2])) < 0.14]
                if cands:
                    best = min(cands, key=lambda t: min(np.linalg.norm(np.array(t["grasp_xy"]) - self.grasp_xy), np.linalg.norm(np.array(t["grasp_xy"]) - o.p[:2])))
                    if min(np.linalg.norm(np.array(best["grasp_xy"]) - self.grasp_xy), np.linalg.norm(np.array(best["grasp_xy"]) - o.p[:2])) < 0.22:
                        self.grasp_xy = np.asarray(best["grasp_xy"], dtype=float)
                        self.shaft_dir = _unit2(best["shaft_dir"])
                        self.grasp_yaw = best["yaw"]
            # Look-and-answer verify on reperceive when call budget allows
            if act == "reperceive" and len(self.ctx.calls) < self.ctx.max_calls and self.vid_res.get("key_frames"):
                kfs = self.vid_res["key_frames"]
                npz = np.load(self.ctx.dump / "demo.npz")
                keys = [(f"video t={item[0] if isinstance(item, (tuple, list)) else item}", npz["rgb"][int(item[0] if isinstance(item, (tuple, list)) else item)]) for item in kfs[:2]]
                cand = min(sf.objects, key=lambda ob: np.linalg.norm(np.array(ob.xy) - self.grasp_xy), default=None)
                if cand is not None:
                    st, new_id = verify_target(self.sheet, cand.id, sf.objects, o.rgb,
                                               f"the {self.method} tool/object to grasp", keys=keys,
                                               counter=self.fc)
                    if st == "replaced" and new_id is not None:
                        ob2 = sf.by_id(new_id)
                        if ob2 is not None:
                            if self.method == "cue":
                                xyz_c = mv._heightmap_cloud(sf, ob2.xy, 0.22, z_min=0.015)
                                cg = mv.extract_cue_geometry(xyz_c, cube_xy=self.cube_xy)
                                if cg:
                                    self.grasp_xy = np.asarray(cg["grasp_xy"], dtype=float)
                                    self.pivot_xy = np.asarray(cg["pivot_xy"], dtype=float)
                                    self.shaft_dir = _unit2(cg["shaft_dir"])
                                    self.grasp_yaw = cg["yaw"]
                            else:
                                self.grasp_xy = np.asarray(ob2.xy, dtype=float)
        nxt = self.fc.next_approach(self.method, ["top-grasp", "pregrasp-channel", "offset-plus", "offset-minus"])
        self.grasp_approach = nxt or "pregrasp-channel"
        if nxt == "offset-plus":
            perp = np.array([-self.shaft_dir[1], self.shaft_dir[0]])
            self.grasp_xy = self.grasp_xy + 0.012 * perp
        elif nxt == "offset-minus":
            perp = np.array([-self.shaft_dir[1], self.shaft_dir[0]])
            self.grasp_xy = self.grasp_xy - 0.012 * perp
        self.ctx.episode.restore_orientation = True
        self._build_stages()
        # Always go through stage 0 (approach) so gripper opens and lifts clear before descending

    # ---- runtime interface
    def gripper(self, o, cmd: float) -> float:
        s = self.stage().name
        if s in ("approach", "pregrasp", "release", "finish_up", "finish_open"):
            return 1.0
        if s in ("finish_aside", "finish_behind", "finish_lower", "finish_push"):
            return -1.0
        if s == "pick" and o.p[2] > self.grasp_z + 0.050:
            return 1.0
        if s == "hook_cube" and self.method == "peg_push":
            return 1.0 if self._hook_cube_on_target else -1.0
        if s == "push" and self.method == "gripper_push":
            return 1.0 if self._hook_cube_on_target else -1.0
        if s in ("lift", "align", "pre_lower", "lower", "pull", "push", "slide", "carry", "dump", "aim", "stroke") and self.method != "gripper_push":
            return -1.0
        return cmd

    def stage(self) -> Stage:
        return self.stages[min(self.k, len(self.stages) - 1)]

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def _append_finish_push(self, o):
        """Re-detect live cube and append a clean closed-gripper push channel onto target + open."""
        fr_f = pg.frame_from_obs(o, "front")
        fr_w = pg.frame_from_obs(o, "wrist")
        sf, sm = mv.detect_mc(fr_f, fr_w)
        info = mv.classify_scene(fr_f, sf, sm)
        if info.get("cube"):
            self.cube_xy = np.asarray(info["cube"]["xy"], dtype=float)
        if info.get("target"):
            self.target_xy = np.asarray(info["target"]["xy"], dtype=float)
        d_ct = _unit2(self.target_xy - self.cube_xy)
        behind = self.cube_xy - 0.070 * d_ct
        end = self.target_xy - 0.010 * d_ct
        # Rotate +pi/2 so closed fingers form a 5cm broadside paddle across d_ct
        yaw_p = _closest_yaw(math.atan2(d_ct[1], d_ct[0]) + math.pi * 0.5, float(o.rpy[2]) if len(o.rpy) >= 3 else 0.0)
        qp = _quat_yaw_pitch(yaw_p, 0.0)
        self.ctx.episode.restore_orientation = False
        drop_xy = np.array(o.p[:2], dtype=float)
        aside_stages = []
        if self.method == "peg_push" and o.finger < 0.030:
            # Carry peg aside with closed gripper before opening so it does not block the push lane
            perp = np.array([-d_ct[1], d_ct[0]], dtype=float)
            cand_a = drop_xy + 0.13 * perp
            cand_b = drop_xy - 0.13 * perp
            drop_xy = cand_a if _reachable(cand_a) else (cand_b if _reachable(cand_b) else drop_xy)
            aside_stages = [
                Stage("finish_aside", [drop_xy[0], drop_xy[1], 0.08], [0.02, 0.02, 0.02],
                      Workspace(drop_xy, 0.0, 0.0), [], prompt=self.ctx.instruction, gripper=-1.0),
            ]
        push_dist = float(np.linalg.norm(end - behind))
        n_seg = max(3, int(math.ceil(push_dist / 0.025)))
        push_stages = [
            Stage("finish_push", [pt[0], pt[1], 0.016], [0.004, 0.004, 0.002],
                  Workspace(pt, 0.0, 0.0), [], prompt=self.ctx.instruction, gripper=-1.0, target_quat=qp, floor_z=0.006)
            for pt in [behind + a * (end - behind) for a in np.linspace(0.0, 1.0, n_seg + 1)[1:]]
        ]
        retract_x = float(max(-0.28, min(end[0] - 0.12, -0.10)))
        self.stages.extend([
            *aside_stages,
            Stage("finish_up", [drop_xy[0], drop_xy[1], 0.14], [0.02, 0.02, 0.02],
                  Workspace(drop_xy, 0.0, 0.0), [], prompt=self.ctx.instruction, gripper=1.0),
            Stage("finish_behind", [behind[0], behind[1], 0.12], [0.018, 0.018, 0.018],
                  Workspace(behind, 0.0, 0.0), _make_bumps(info, exclude_xy=[self.target_xy]),
                  prompt=self.ctx.instruction, gripper=-1.0, target_quat=qp),
            Stage("finish_lower", [behind[0], behind[1], 0.016], [0.016, 0.016, 0.004],
                  Workspace(behind, 0.0, 0.0), [], prompt=self.ctx.instruction, gripper=-1.0, target_quat=qp, floor_z=0.006),
            *push_stages,
            Stage("finish_open", [end[0], end[1], 0.095], [0.015, 0.015, 0.015],
                  Workspace(end, 0.0, 0.0), [], prompt=self.ctx.instruction, gripper=1.0, target_quat=qp),
            Stage("done", [retract_x, end[1], 0.24], [0.02, 0.02, 0.02],
                  Workspace([retract_x, end[1], 0.24], 0.0, 0.0), [], prompt=self.ctx.instruction, gripper=1.0),
        ])

    def _advance(self, step: int, idx: int | None = None, msg: str = "") -> list[str]:
        self.k = (self.k + 1) if idx is None else idx
        self._changed = True
        self.stage_enter_step = step
        self.min_pick_z = 1.0
        self.dwell_start = None
        return [msg or f"-> stage {self.stage().name}"]

    def forced_plan(self, o):
        s = self.stage()
        if s.name == "stroke" and not self._stroke_done:
            self._stroke_done = True
            aim_dir = _unit2(self.cube_xy - self.pivot_xy)
            cur_yaw = float(o.rpy[2]) if len(o.rpy) >= 3 else 0.0
            yaw_aim = math.atan2(aim_dir[1], aim_dir[0]) + (math.pi if self.tool_dir_in_ee < 0 else 0.0)
            yaw_aim = _closest_yaw(yaw_aim, cur_yaw, allow_pi_flip=False)
            q_aim = _quat_yaw_pitch(yaw_aim, 0.0)
            start = o.p.copy()
            goal = np.array([s.goal[0], s.goal[1], start[2]], dtype=float)
            dist = float(np.linalg.norm(goal[:2] - start[:2]))
            n_pts = max(3, int(math.ceil(dist / 0.028)))
            pts = np.linspace(start, goal, n_pts + 1)[1:]
            return {
                "name": "contact cue stroke",
                "points": pts.tolist(),
                "grippers": [-1.0] * len(pts),
                "quats": [q_aim] * len(pts),
            }
        if s.name == "release":
            p = o.p.copy()
            pts = np.tile(p, (5, 1))
            return {
                "name": "release ball on ramp",
                "points": pts.tolist(),
                "grippers": [1.0] * len(pts),
            }
        if self.method in ("hook", "poke", "scoop", "ball", "cue") and s.name in (
            "lift", "align", "pre_lower", "lower", "carry", "dump", "aim", "pull", "push", "slide", "done"
        ):
            start = o.p.copy()
            goal = np.asarray(s.goal, dtype=float)
            dist = float(np.linalg.norm(goal - start))
            if dist < 0.010 and s.name not in ("align", "aim", "dump"):
                return None
            step_sz = 0.010 if s.name in ("pull", "push", "slide") else 0.012
            n_pts = max(6, int(math.ceil(dist / step_sz)))
            tq = None
            if s.name == "lift" and self.method != "ball":
                tq = self._grasp_quat(self._pick_yaw if self._pick_yaw is not None else (float(o.rpy[2]) if len(o.rpy) >= 3 else 0.0))
            elif getattr(s, "target_quat", None) is not None:
                tq = np.asarray(s.target_quat, dtype=float)
            if tq is not None and hasattr(self.ctx.episode, "kin"):
                q_cur = self.ctx.episode.kin.fk_pose(o.q)[1]
                theta = 2.0 * math.acos(min(1.0, abs(float(np.dot(q_cur, tq)))))
                n_rot = int(math.ceil(theta / math.radians(2.0))) + 4  # ROT_STEP = 2.0 deg/step
                n_pts = max(n_pts, n_rot)
            if s.name == "dump":
                n_pts = max(n_pts, 18)
            pts = np.linspace(start, goal, n_pts + 1)[1:]
            if dist < 0.008:
                pts = np.tile(goal, (n_pts, 1))
            is_contact = s.name in ("pull", "push", "slide")
            out = {
                "name": ("contact " if is_contact else "") + f"{self.method} {s.name}",
                "points": pts.tolist(),
                "grippers": [float(s.gripper)] * len(pts),
            }
            if tq is not None:
                out["quats"] = [tq] * len(pts)
            return out
        return None

    def update(self, o) -> list[str]:
        ev = []
        self.monitor.update(o, o.step)
        if self.monitor.hold:
            return ev

        s = self.stage()
        steps_in = o.step - self.stage_enter_step

        # Detect 2nd-trial auto-reset in ball/cue (scene jumps back to home pose)
        if self.method in ("ball", "cue") and self._trial_post_action and o.p[2] > 0.45 and o.finger > 0.035 and self.trial < 2:
            self.trial += 1
            fr_f = pg.frame_from_obs(o, "front")
            fr_w = pg.frame_from_obs(o, "wrist")
            sf, sm = mv.detect_mc(fr_f, fr_w)
            info = mv.classify_scene(fr_f, sf, sm)
            self.scene_info = info
            if info.get("cube"):
                self.cube_xy = np.asarray(info["cube"]["xy"], dtype=float)
            if info.get("target"):
                self.target_xy = np.asarray(info["target"]["xy"], dtype=float)
            if self.method == "ball" and info.get("ball"):
                self.grasp_xy = np.asarray(info["ball"]["xy"], dtype=float)
                self.ramp = info.get("ramp") or self.ramp
            elif self.method == "cue" and info.get("cue"):
                self.grasp_xy = np.asarray(info["cue"]["grasp_xy"], dtype=float)
                self.pivot_xy = np.asarray(info["cue"]["pivot_xy"], dtype=float)
                self.shaft_dir = _unit2(info["cue"]["shaft_dir"])
                self.grasp_yaw = info["cue"]["yaw"]
            self.ctx.episode.restore_orientation = True
            self._build_stages()
            ev.append(f"trial {self.trial} reset detected")
            return ev

        if s.name == "approach":
            if np.linalg.norm(o.p[:2] - s.goal[:2]) < 0.035 and o.p[2] < s.goal[2] + 0.03:
                ev.extend(self._advance(o.step, msg="approach done -> pick"))
            return ev

        if s.name in ("pick", "close_pick"):
            self.min_pick_z = min(self.min_pick_z, float(o.p[2]))
            if o.finger >= 0.033:
                self._saw_open_in_pick = True
            if o.finger < 0.032 and self._saw_open_in_pick and o.p[2] <= self.grasp_z + 0.060:
                if o.finger <= 0.004:
                    self.empty_close_steps += 1
                    if self.empty_close_steps >= 8:
                        self.empty_close_steps = 0
                        self._retry_grasp()
                        ev.append("closed empty -> retry")
                    return ev
                self.empty_close_steps = 0
                if self.method == "grasp_putdown":
                    if o.p[2] > 0.065:
                        place_idx = next(i for i, st in enumerate(self.stages) if st.name == "place")
                        ev.extend(self._advance(o.step, idx=place_idx, msg="cube lifted -> place"))
                elif self.method == "peg_push":
                    if o.p[2] > 0.065:
                        self.ctx.episode.restore_orientation = False
                        hc_idx = next(i for i, st in enumerate(self.stages) if st.name == "hook_cube")
                        ev.extend(self._advance(o.step, idx=hc_idx, msg="peg lifted -> hook_cube"))
                else:
                    # Plus tool/ball/cue grasped -> lift stage
                    self._pick_yaw = float(o.rpy[2]) if len(o.rpy) >= 3 else None
                    self.ctx.episode.restore_orientation = False
                    lift_idx = next(i for i, st in enumerate(self.stages) if st.name == "lift")
                    ev.extend(self._advance(o.step, idx=lift_idx, msg=f"grasped (g={o.finger:.3f}) -> lift"))
                return ev
            self.empty_close_steps = 0
            # Bounded hover -> pregrasp channel
            hover_lim = 36 if self.method in ("hook", "poke", "scoop", "ball", "cue") else (80 if self.method == "grasp_putdown" else 48)
            if s.name == "pick" and steps_in >= hover_lim and self.min_pick_z > self.grasp_z + 0.045:
                pg_idx = next((i for i, st in enumerate(self.stages) if st.name == "pregrasp"), None)
                if pg_idx is not None:
                    ev.extend(self._advance(o.step, idx=pg_idx, msg="hover bound -> pregrasp channel"))
            return ev

        if s.name == "pregrasp":
            if np.linalg.norm(o.p - s.goal) < 0.022 or steps_in >= 45:
                nxt_idx = next((i for i, st in enumerate(self.stages) if st.name == "close_pick"), None)
                if nxt_idx is None:
                    nxt_idx = next(i for i, st in enumerate(self.stages) if st.name == "pick")
                ev.extend(self._advance(o.step, idx=nxt_idx, msg="pregrasp reached -> policy close"))
            return ev

        if s.name == "lift":
            tol_z = 0.015 if self.method in ("hook", "poke", "scoop", "ball", "cue") else 0.030
            if abs(o.p[2] - s.goal[2]) < tol_z or steps_in >= 45:
                self._build_post_lift_stages(o)
                ev.extend(self._advance(o.step))
                ev[-1] = f"lift done -> {self.stage().name}"
            return ev

        if s.name in ("align", "lower", "slide", "carry", "aim"):
            rot_ok = True
            if s.name in ("align", "aim") and getattr(s, "target_quat", None) is not None and hasattr(self.ctx.episode, "kin"):
                q_cur = self.ctx.episode.kin.fk_pose(o.q)[1]
                theta = 2.0 * math.acos(min(1.0, abs(float(np.dot(q_cur, np.asarray(s.target_quat, dtype=float))))))
                rot_ok = theta < 0.025
            if (np.linalg.norm(o.p - s.goal) < 0.020 and rot_ok) or steps_in >= 115:
                if s.name == "aim" and steps_in < 15:
                    return ev
                ev.extend(self._advance(o.step))
            return ev

        if s.name == "pre_lower":
            if np.linalg.norm(o.p - s.goal) < 0.018 or steps_in >= 45:
                tip_live = None
                if self._desired_tip_xy is not None:
                    fr_f = pg.frame_from_obs(o, "front")
                    sf, _ = mv.detect_mc(fr_f)
                    tip_live = mv.find_held_peach_tip_rgbd(fr_f, sf, o.p[:2], float(o.p[2]))
                    if tip_live is not None:
                        err = self._desired_tip_xy - tip_live
                        if float(np.linalg.norm(err)) <= 0.14:
                            ok_shift = True
                            for st_nxt in self.stages[self.k + 1:]:
                                if st_nxt.name in ("lower", "pull", "done"):
                                    if not _reachable(st_nxt.goal[:2] + err):
                                        ok_shift = False
                                        break
                            if ok_shift:
                                for st_nxt in self.stages[self.k + 1:]:
                                    if st_nxt.name in ("lower", "pull", "done"):
                                        st_nxt.goal = st_nxt.goal.copy()
                                        st_nxt.goal[:2] = st_nxt.goal[:2] + err
                                        if st_nxt.workspace is not None and st_nxt.workspace.centre is not None:
                                            c = np.asarray(st_nxt.workspace.centre, dtype=float).copy()
                                            c[:2] = c[:2] + err
                                            st_nxt.workspace.centre = c
                                ev.append(f"pre_lower servo tip_live={tip_live.round(3).tolist()} shift={err.round(3).tolist()}")
                if tip_live is not None or steps_in >= 25 or self._desired_tip_xy is None:
                    ev.extend(self._advance(o.step))
            return ev

        if s.name == "push" and self.method == "gripper_push":
            if steps_in >= 20 and steps_in % 8 == 0 and not self._hook_cube_on_target:
                fr_f = pg.frame_from_obs(o, "front")
                sf, sm2 = mv.detect_mc(fr_f)
                info = mv.classify_scene(fr_f, sf, sm2)
                if info.get("cube") and np.linalg.norm(np.array(info["cube"]["xy"]) - self.target_xy) < 0.044:
                    self._hook_cube_on_target = True
                    ev.append("cube on target -> open gripper")
                    return ev
            self._p_hist.append(o.p.copy())
            stalled = len(self._p_hist) >= 30 and np.linalg.norm(self._p_hist[-1] - self._p_hist[-30]) < 0.012
            if (steps_in >= 130 and stalled) or steps_in >= 240:
                self._hook_cube_on_target = False
                self._append_finish_push(o)
                ev.extend(self._advance(o.step, msg="push stalled -> finish_push channel"))
            return ev

        if s.name == "hook_cube" and self.method == "peg_push":
            if steps_in >= 20 and steps_in % 10 == 0 and not self._hook_cube_on_target:
                fr_f = pg.frame_from_obs(o, "front")
                sf, sm2 = mv.detect_mc(fr_f)
                info = mv.classify_scene(fr_f, sf, sm2)
                if info.get("cube") and np.linalg.norm(np.array(info["cube"]["xy"]) - self.target_xy) < 0.044:
                    self._hook_cube_on_target = True
                    ev.append("cube on target -> release peg")
                    return ev
            self._p_hist.append(o.p.copy())
            stalled = len(self._p_hist) >= 35 and np.linalg.norm(self._p_hist[-1] - self._p_hist[-35]) < 0.012
            if (steps_in >= 135 and stalled) or steps_in >= 240:
                self._hook_cube_on_target = False
                self._append_finish_push(o)
                ev.extend(self._advance(o.step, msg="hook_cube stalled -> finish_push channel"))
            return ev

        if s.name == "finish_aside":
            if (o.p[2] > 0.060 and np.linalg.norm(o.p[:2] - s.goal[:2]) < 0.030) or steps_in >= 35:
                ev.extend(self._advance(o.step))
            return ev

        if s.name == "finish_up":
            if (o.p[2] > 0.115 and np.linalg.norm(o.p[:2] - s.goal[:2]) < 0.035) or steps_in >= 40:
                ev.extend(self._advance(o.step))
            return ev

        if s.name == "finish_behind":
            if (steps_in >= 14 and np.linalg.norm(o.p - s.goal) < 0.018) or steps_in >= 60:
                ev.extend(self._advance(o.step))
            return ev

        if s.name == "finish_lower":
            if (abs(o.p[2] - s.goal[2]) < 0.006 and np.linalg.norm(o.p[:2] - s.goal[:2]) < 0.015) or steps_in >= 55:
                ev.extend(self._advance(o.step))
            return ev

        if s.name == "finish_push":
            if np.linalg.norm(o.p - s.goal) < 0.011 or steps_in >= 28:
                ev.extend(self._advance(o.step))
            return ev

        if s.name == "finish_open":
            if (o.finger > 0.032 and o.p[2] > 0.075) or steps_in >= 35:
                ev.extend(self._advance(o.step))
            return ev

        if s.name in ("pull", "push"):
            if np.linalg.norm(o.p - s.goal) < 0.022 or steps_in >= 140:
                ev.extend(self._advance(o.step))
            return ev

        if s.name == "dump":
            if np.linalg.norm(o.p - s.goal) < 0.025:
                if self.dwell_start is None:
                    self.dwell_start = o.step
                elif o.step - self.dwell_start >= 25:
                    ev.extend(self._advance(o.step))
            elif steps_in >= 60:
                ev.extend(self._advance(o.step))
            return ev

        if s.name == "release":
            if o.finger > 0.033:
                self._trial_post_action = True
                ev.extend(self._advance(o.step, msg="ball released"))
            return ev

        if s.name == "stroke":
            if self._stroke_done and (np.linalg.norm(o.p[:2] - s.goal[:2]) < 0.015 or steps_in >= 14):
                self._trial_post_action = True
                ev.extend(self._advance(o.step, msg="cue stroke done"))
            return ev

        if s.name == "done":
            if self.method in ("peg_push", "gripper_push") and steps_in in (30, 50, 70) and self.fc.count("finish_nudge") < 2:
                if o.p[2] < 0.140 and steps_in < 70:
                    return ev
                fr_f = pg.frame_from_obs(o, "front")
                sf, sm = mv.detect_mc(fr_f)
                info = mv.classify_scene(fr_f, sf, sm)
                if info.get("cube"):
                    if np.linalg.norm(np.array(info["cube"]["xy"]) - self.target_xy) > 0.036:
                        self.fc.fail("finish_nudge", why="cube still short of target")
                        self._append_finish_push(o)
                        ev.extend(self._advance(o.step, msg="cube still short -> finish_push nudge"))
                        return ev
                    self.done = True
                    return ev
            if steps_in >= 70 or self.method not in ("peg_push", "gripper_push"):
                self.done = True
        return ev

    def ledger(self) -> dict:
        return {
            "method": self.method,
            "stage": self.stage().name,
            "trial": self.trial,
            "cube_xy": self.cube_xy.round(3).tolist(),
            "target_xy": self.target_xy.round(3).tolist(),
            "grasp_xy": self.grasp_xy.round(3).tolist(),
            "premises": self.monitor.ledger(),
            "retries": self.fc.summary(),
            "fallback": self.ladder.counts(),
            "answer_sheet": self.sheet.stats(),
        }


def build_plus(ctx):
    """Compile MoveCube method and targets from conditioning video + first execution observation."""
    npz = np.load(ctx.dump / "demo.npz")
    rgb = npz["rgb"]
    depth = npz["depth"]
    eef = npz["eef"]
    gripper = npz["gripper"]
    joints = npz["joints"]
    n_vid = int(ctx.video_len)
    ext0 = np.asarray(ctx.reset["extrinsic"], dtype=float)
    extrinsics = np.repeat(ext0[None], len(rgb), axis=0)

    vid_res = mv.analyze_video(rgb, depth, eef, gripper, extrinsics, n_vid, joints)
    ctx.log(f"video analysis: method={vid_res['method']} ({vid_res['confidence']}) {vid_res['reasons']}")

    # Reset frame perception
    fr_f = pg.Frame(
        rgb=ctx.reset["rgb"],
        depth=np.asarray(ctx.reset["depth"], dtype=float),
        extrinsic=ext0,
        K=None,
        q=np.asarray(ctx.reset["joints"], dtype=float),
        eef=np.asarray(ctx.reset["eef"], dtype=float),
        finger=float(ctx.reset["finger"]),
        cam="front",
        step=0,
    )
    fr_w = None
    if ctx.reset.get("wrist") is not None and ctx.reset.get("wrist_depth") is not None and ctx.reset.get("wrist_extrinsic") is not None:
        fr_w = pg.Frame(
            rgb=ctx.reset["wrist"],
            depth=np.asarray(ctx.reset["wrist_depth"], dtype=float),
            extrinsic=np.asarray(ctx.reset["wrist_extrinsic"], dtype=float),
            K=ctx.reset.get("wrist_intrinsics"),
            q=np.asarray(ctx.reset["joints"], dtype=float),
            eef=np.asarray(ctx.reset["eef"], dtype=float),
            finger=float(ctx.reset["finger"]),
            cam="wrist",
            step=0,
        )
    sc_front, sc_merged = mv.detect_mc(fr_f, fr_w)
    scene_info = mv.classify_scene(fr_f, sc_front, sc_merged)

    # Write geo overlay & video keys using sc_front (exact front-camera pixel alignment)
    pg.draw_candidates(ctx.reset["rgb"], sc_front.objects).save(ctx.dump / "overlay_geo.png")
    (ctx.dump / "geo_regions.txt").write_text(_format_geo_regions(sc_front, scene_info, vid_res))
    if n_vid > 0:
        _make_video_sheet(rgb, vid_res["key_frames"], ctx.dump / "video_keys.png")

    method = vid_res["method"]
    is_plus_multi = scene_info["n_objs"] > 4 or scene_info["ramp"] is not None or scene_info["cue"] is not None or len(scene_info["tools"]) > 1

    # Evidence self-checks
    checks = [
        ec.count_plausible(1 if scene_info["cube"] else 0, lo=1, what="cube"),
        ec.count_plausible(1 if scene_info["target"] else 0, lo=1, what="target"),
    ]
    if vid_res["confidence"] != "high":
        checks.append((False, [f"video confidence {vid_res['confidence']}"]))
    if is_plus_multi:
        checks.append((False, [f"multi-object Plus scene (n={scene_info['n_objs']})"]))
    if method in ("peg_push", "hook", "poke", "scoop") and not scene_info["tools"]:
        checks.append((False, ["no tool detected"]))
    if method == "ball" and (not scene_info["ball"] or not scene_info["ramp"]):
        checks.append((False, ["ball or ramp missing"]))
    if method == "cue" and not scene_info["cue"]:
        checks.append((False, ["cue missing"]))

    ev = ec.Evidence(method, *checks)
    ctx.log(f"evidence check: ok={ev.ok} reasons={ev.reasons}")

    compile_ans = None
    if ev.uncertain and ctx.skill is not None and len(ctx.calls) < ctx.max_calls:
        compile_ans = ctx.compile(retries=1)
        if compile_ans and compile_ans.get("method") in ("peg_push", "gripper_push", "grasp_putdown", "hook", "poke", "scoop", "ball", "cue"):
            # Do not override a high-confidence kinematic method (cue/ball/scoop) when compile disagrees on method
            allow_override = (vid_res["confidence"] != "high") or (compile_ans["method"] == method)
            if allow_override and (compile_ans.get("confident") or vid_res["confidence"] == "low"):
                method = compile_ans["method"]
                ctx.log(f"compile decided: method={method} (conf={compile_ans.get('confident')}), "
                        f"tool={compile_ans.get('tool_region')}, cube={compile_ans.get('cube_region')}, targ={compile_ans.get('target_region')}")
            elif not allow_override:
                ctx.log(f"compile kept high-conf {method} (model suggested {compile_ans.get('method')}); "
                        f"tool={compile_ans.get('tool_region')}, cube={compile_ans.get('cube_region')}, targ={compile_ans.get('target_region')}")

    # Bind cube, target, tool/ball/cue/ramp using compile_ans (when confident) or geometry
    by_id = {o.id: o for o in sc_front.objects}
    cube_obj = by_id.get(compile_ans["cube_region"]) if compile_ans and compile_ans.get("confident") else None
    targ_obj = by_id.get(compile_ans["target_region"]) if compile_ans and compile_ans.get("confident") else None
    tool_obj = by_id.get(compile_ans["tool_region"]) if compile_ans and compile_ans.get("confident") and compile_ans.get("tool_region", 0) > 0 else None
    aux_obj = by_id.get(compile_ans["aux_region"]) if compile_ans and compile_ans.get("confident") and compile_ans.get("aux_region", 0) > 0 else None

    if cube_obj is not None and targ_obj is not None and cube_obj is targ_obj:
        # Merged region: fall back to separate geometry/color detections when available
        cube_obj = None
        targ_obj = None
    cube_xy = cube_obj.xy if cube_obj is not None else (scene_info["cube"]["xy"] if scene_info["cube"] else [0.0, 0.0])
    target_xy = targ_obj.xy if targ_obj is not None else (scene_info["target"]["xy"] if scene_info["target"] else [-0.15, 0.0])

    plan_cfg: dict[str, Any] = {"cube_xy": cube_xy, "target_xy": target_xy}

    if method == "ball":
        ball_xy = tool_obj.xy if tool_obj is not None else (scene_info["ball"]["xy"] if scene_info["ball"] else [0.0, 0.1])
        ramp = scene_info.get("ramp")
        if ramp is None and aux_obj is not None:
            xyz = mv._heightmap_cloud(sc_front, aux_obj.xy, 0.18, z_min=0.015)
            ramp = mv.extract_ramp_geometry(xyz)
        plan_cfg.update(grasp_xy=ball_xy, grasp_z=0.022, ramp=ramp)

    elif method == "cue":
        cue_info = scene_info.get("cue")
        if cue_info is None and (tool_obj is not None or aux_obj is not None):
            ref = tool_obj or aux_obj
            xyz = mv._heightmap_cloud(sc_front, ref.xy, 0.22, z_min=0.015)
            cue_info = mv.extract_cue_geometry(xyz, cube_xy=cube_xy)
        if cue_info:
            plan_cfg.update(
                grasp_xy=cue_info["grasp_xy"],
                grasp_z=cue_info["grasp_z"],
                grasp_yaw=cue_info["yaw"],
                shaft_dir=cue_info["shaft_dir"],
                pivot_xy=cue_info["pivot_xy"],
                L_pivot=cue_info["L_pivot"],
            )
        else:
            plan_cfg.update(grasp_xy=cube_xy, grasp_z=0.115)

    elif method in ("hook", "poke", "scoop", "peg_push"):
        tl = None
        if tool_obj is not None:
            # Merge colinear fragments on front scene if the picked region was only the handle
            xyz_m, rgb_m = mv.merge_tool_chain(fr_f, sc_front, tool_obj.xy, exclude_xy=[cube_xy, target_xy])
            if len(xyz_m) >= 8:
                tg = mv.extract_tool_geometry(xyz_m, rgb_m)
                if tg:
                    tg["xy"] = list(tool_obj.xy)
                    tl = tg
        if tl is None and scene_info["tools"]:
            # Pick best geometric match for method
            want_kind = "hook" if method == "hook" else ("scoop" if method == "scoop" else "poke")
            tl = max(scene_info["tools"], key=lambda t: (1 if t["kind_geom"] == want_kind else 0, t["L_tool"]))
        if tl is not None:
            gz = 0.024 if method == "scoop" else 0.016
            plan_cfg.update(
                grasp_xy=(tl.get("xy", tl["grasp_xy"]) if method == "peg_push" else tl["grasp_xy"]),
                grasp_z=gz,
                grasp_yaw=tl["yaw"],
                shaft_dir=tl["shaft_dir"],
                L_tool=max(0.18, tl["L_tool"]) if method != "peg_push" else tl["L_tool"],
                hook_bend_vec=tl.get("hook_bend_vec", [0.0, 0.0]),
            )

    sheet = asr.AnswerSheet(
        max_calls=max(0, ctx.max_calls - len(ctx.calls)),
        max_seconds=240,
        timeout=100,
        retries=1,
        cache_dir=ctx.out / "looks",
        log=ctx.log,
    )
    ladder = FallbackLadder(log=ctx.log)
    return MoveCubeField(ctx, method, scene_info, plan_cfg, vid_res, sheet, ladder)
