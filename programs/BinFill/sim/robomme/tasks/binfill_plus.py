"""COMPASS2-High RoboMME-Plus task field for BinFill (static table + dynamic spawning + moving conveyor belt)."""
from __future__ import annotations

import json
import os
import time
import urllib.request
from pathlib import Path
from typing import Optional

import numpy as np

from field import Bump, Stage, Workspace, correction_path
from tasks import answer_sheet as asr
from tasks import binfill_perception as bp
from tasks import evidence_check as ec
from tasks import plus_geo as pg
from tasks import plus_retry as pr
from tasks.premises import BROKEN, OK, UNKNOWN, Check, Premise, PremiseMonitor, Resolution
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="BinFill",
    build_plus="tasks.binfill_plus:build_plus",
    skill="binfill",
    injector="tools.binfill.inject:make",
    opts={"max_model_calls": 6, "reserve_steps": 90},
)


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of two wxyz unit quaternions."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=float)


def _quat_rot_z(yaw: float, q_home: np.ndarray) -> np.ndarray:
    """Rotate top-down home quaternion around world Z by `yaw` radians."""
    qz = np.array([np.cos(0.5 * yaw), 0.0, 0.0, np.sin(0.5 * yaw)], dtype=float)
    q = _quat_mul(qz, np.asarray(q_home, dtype=float))
    n = float(np.linalg.norm(q))
    return q / n if n > 1e-9 else np.asarray(q_home, dtype=float).copy()


def _mod90_err_rad(a: float, b: float) -> float:
    return abs(((float(a) - float(b) + 0.25 * np.pi) % (0.5 * np.pi)) - 0.25 * np.pi)


def _vlm_enabled(ctx) -> bool:
    variant = os.environ.get("COMPASS_VARIANT", "").strip().lower()
    if variant in ("vlm_off", "no_vlm"):
        return False
    if ctx.opts.get("vlm_off"):
        return False
    return bool(os.environ.get("COMPASS_LLM_BROKER"))


def _broker_json_call(prompt: str, schema: dict, images_png: list[tuple[str, bytes]], log,
                      model: Optional[str] = None, effort: str = "high", timeout: int = 110,
                      req_id: str = "binfill") -> tuple[bool, dict, str]:
    """Direct high-effort JSON-schema call to COMPASS_LLM_BROKER with inline PNG images."""
    broker = os.environ.get("COMPASS_LLM_BROKER")
    if not broker:
        return False, {}, "no broker"
    model = model or os.environ.get("COMPILE_MODEL", "gpt-6.1-sol")
    import base64
    payload = {
        "id": f"{req_id}_{int(time.time() * 1000) % 1000000}",
        "prompt": prompt,
        "schema": schema,
        "model": model,
        "effort": effort,
        "timeout": timeout,
        "images_inline": [{"name": n, "b64": base64.b64encode(b).decode("ascii")} for n, b in images_png],
    }
    req = urllib.request.Request(
        broker.rstrip("/") + "/call",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout + 40) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        outp = raw.get("output")
        if outp is None:
            return False, {}, f"no output: {str(raw)[:160]}"
        ans = json.loads(outp) if isinstance(outp, str) else outp
        if not isinstance(ans, dict):
            return False, {}, f"non-dict answer: {str(raw)[:120]}"
        if log:
            log(f"vlm direct call ok ({time.time() - t0:.1f}s, effort={effort}): {ans}")
        return True, ans, ""
    except Exception as exc:  # noqa: BLE001
        if log:
            log(f"vlm direct call failed ({time.time() - t0:.1f}s): {exc!r}")
        return False, {}, repr(exc)


def _rgb_to_png_bytes(rgb: np.ndarray, scale: int = 2) -> bytes:
    import io
    from PIL import Image
    im = Image.fromarray(np.asarray(rgb, dtype=np.uint8)[..., :3])
    if scale != 1:
        im = im.resize((im.width * scale, im.height * scale))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


class FixtureLocatedPremise(Premise):
    """Premise that bin and button coordinates are known and separated."""
    name = "fixtures_located"
    cost = 0
    stale_after = None

    def __init__(self, field_ref):
        self.f = field_ref

    def check(self, o, step):
        if self.f.bin_xy is None or self.f.button_xy is None:
            return Check(BROKEN, "bin or button missing")
        if float(np.linalg.norm(self.f.bin_xy - self.f.button_xy)) < 0.075:
            return Check(BROKEN, "bin and button overlap")
        return Check(OK)

    def resolve(self, window):
        if not window:
            return None
        _, o = window[-1]
        fr = pg.frame_from_obs(o, "front")
        lay = bp.fit_scene_layout(fr)
        if lay.bin_info is not None and lay.button_info is not None:
            if float(np.linalg.norm(lay.bin_info.xy - lay.button_info.xy)) >= 0.075:
                return Resolution(True, {"bin": lay.bin_info.xy.tolist(), "button": lay.button_info.xy.tolist()}, "relocalized")
        return None

    def best_guess(self, window):
        return Resolution(True, {"bin": (self.f.bin_xy if self.f.bin_xy is not None else np.array([0.0, -0.15])).tolist(),
                                 "button": (self.f.button_xy if self.f.button_xy is not None else np.array([-0.22, 0.0])).tolist()},
                          "best_guess:keep")


class TargetTrackPremise(Premise):
    """Premise that the selected target cube is still tracked and reachable before exiting."""
    name = "target_reachable"
    cost = 0
    stale_after = None

    def __init__(self, field_ref):
        self.f = field_ref

    def check(self, o, step):
        if self.f.state not in ("APPROACH", "GRASP"):
            return Check(OK)
        tr = self.f.get_active_track()
        if tr is None:
            return Check(BROKEN, "target track lost")
        if tr.missed > 10:
            return Check(BROKEN, f"target missed {tr.missed} frames")
        if self.f.is_moving_scene and self.f.track_exit_steps(tr, step) < 10:
            return Check(BROKEN, "target exiting belt")
        return Check(OK)

    def resolve(self, window):
        return Resolution(True, "reselect", "mechanical_reselect")

    def best_guess(self, window):
        return Resolution(True, "reselect", "best_guess:reselect")


class BinFillField:
    """Task field for RoboMME-Plus BinFill (static table, dynamic spawns, moving conveyor belt)."""

    def __init__(self, ctx, target_counts: dict[str, int], preferred_order: list[str],
                 layout: bp.SceneLayout, sheet: asr.AnswerSheet, init_dets: list[bp.CubeDet]):
        self.ctx = ctx
        self.log = ctx.log
        self.instruction = ctx.instruction
        self.step_limit = int(ctx.step_limit or 1300)
        self.reserve = int(ctx.opts.get("reserve_steps", 90))
        self.vlm_on = _vlm_enabled(ctx)
        self.sheet = sheet
        self._orig_home_quat = (
            np.asarray(ctx.episode.home_quat, dtype=float).copy()
            if getattr(ctx.episode, "home_quat", None) is not None else None
        )
        self.target_yaw: float = 0.0
        self._grasp_min_z: float = 1.0

        self.target_counts = dict(target_counts)
        self.preferred_order = list(preferred_order)
        self.in_bin = {c: 0 for c in self.target_counts}

        self.layout = layout
        self.table_z = float(layout.table_z)
        self.belt = layout.belt
        self.bin_xy = layout.bin_info.xy.copy() if layout.bin_info is not None else None
        self.bin_top = float(layout.bin_info.top_z) if layout.bin_info is not None else 0.045
        self.button_xy = layout.button_info.xy.copy() if layout.button_info is not None else None
        self.button_top = float(layout.button_info.top_z) if layout.button_info is not None else 0.033
        self.bin_wrist_refined = False
        self.button_wrist_refined = False

        self.tracker = bp.CubeTracker(self.belt)
        self.tracker.update(0, init_dets)
        self.last_dets = init_dets

        self.fc = pr.FailureCounter(reperceive_after=2, give_up_after=8, log=self.log)
        self.ladder = pr.FallbackLadder(log=self.log)

        # State machine
        self.state = "WAIT"
        self.state_enter_step = 0
        self._changed = True
        self._stage_cache: Optional[Stage] = None
        self._last_replan_step = -100
        self._last_goal = np.array([0.0, 0.0, 0.25], dtype=float)

        # Active grasp/transport tracking
        self.target_tid: Optional[int] = None
        self.target_color: Optional[str] = None
        self.target_xy_frozen: Optional[np.ndarray] = None
        self.target_z_top: float = self.table_z + 0.040
        self.held_color: Optional[str] = None

        # Step counters for robust transitions
        self._grasp_hold_count = 0
        self._empty_close_count = 0
        self._slip_count = 0
        self._hover_steps = 0
        self._hover_rescues = 0
        self._upward_rejects = 0
        self._last_approach_name = "lead_8.5"
        self._prev_z = 0.50
        self._drop_hold_steps = 0
        self._btn_close_steps = 0
        self._btn_press_attempts = 0
        self._btn_low_steps = 0
        self._vlm_wait_checked = False
        self._vlm_color_overrides: dict[int, str] = {}  # track id -> VLM verified color
        self._held_wrist_votes: list[tuple[str, float, float]] = []
        self._pending_forced: Optional[dict] = None
        self._reject_drops = 0
        self._slips = 0
        self._empty_closes = 0
        self._vlm_triggers: list[str] = []

        # Premise monitor
        self.monitor = PremiseMonitor(
            [FixtureLocatedPremise(self), TargetTrackPremise(self)],
            step_limit=self.step_limit, reserve=self.reserve,
            rebuild=self._premise_rebuild, on_resolved=self._premise_resolved,
            log=self.log, trace=ctx.trace,
        )

    # ------------------------------------------------------------------ properties & helpers
    @property
    def is_moving_scene(self) -> bool:
        if self.belt.present:
            return True
        return self.belt.vel_ready and float(np.linalg.norm([self.belt.vx, self.belt.vy])) > 0.0005

    @property
    def remaining(self) -> dict[str, int]:
        return {c: max(0, self.target_counts[c] - self.in_bin.get(c, 0)) for c in self.target_counts}

    @property
    def all_filled(self) -> bool:
        return all(v <= 0 for v in self.remaining.values()) and sum(self.target_counts.values()) > 0

    def _effective_color(self, tr: bp.CubeTrack) -> str:
        if tr.tid in self._vlm_color_overrides:
            return self._vlm_color_overrides[tr.tid]
        return tr.best_color

    def _enter(self, new_state: str, step: int, reason: str = "") -> str:
        old = self.state
        self.state = new_state
        self.state_enter_step = step
        self._changed = True
        self._stage_cache = None
        self._last_replan_step = step
        if new_state == "GRASP":
            self._grasp_hold_count = 0
            self._empty_close_count = 0
            self._hover_steps = 0
            self._hover_rescues = 0
            self._upward_rejects = 0
            self._grasp_min_z = 1.0
        elif new_state in ("WAIT", "LIFT_VERIFY", "TRANSPORT_BIN", "DROP_BIN", "REJECT_MOVE", "REJECT_DROP",
                           "BUTTON_APPROACH", "BUTTON_CLOSE", "BUTTON_PRESS"):
            if self._orig_home_quat is not None:
                self.ctx.episode.home_quat = self._orig_home_quat.copy()
        if new_state == "LIFT_VERIFY":
            self._slip_count = 0
            self._held_wrist_votes = []
        elif new_state == "DROP_BIN":
            self._drop_hold_steps = 0
        elif new_state == "BUTTON_CLOSE":
            self._btn_close_steps = 0
        elif new_state == "BUTTON_PRESS":
            self._btn_low_steps = 0
        return f"state {old}->{new_state}" + (f" ({reason})" if reason else "")

    def _premise_rebuild(self, names, window, why):
        return None

    def _premise_resolved(self, name, res):
        if name == "fixtures_located" and isinstance(res.value, dict):
            self.bin_xy = np.asarray(res.value["bin"], dtype=float)
            self.button_xy = np.asarray(res.value["button"], dtype=float)

    def get_active_track(self) -> Optional[bp.CubeTrack]:
        if self.target_tid is not None and self.target_tid in self.tracker.tracks:
            return self.tracker.tracks[self.target_tid]
        # Try re-binding by proximity + color if track id flickered
        if self.target_xy_frozen is not None and self.target_color is not None:
            best, best_d = None, 0.055
            gvel = self.tracker.global_vel if self.belt.vel_ready else None
            for tr in self.tracker.tracks.values():
                if self._effective_color(tr) != self.target_color:
                    continue
                p = tr.predict(self.tracker.last_step, gvel)
                d = float(np.linalg.norm(p - self.target_xy_frozen))
                if d < best_d:
                    best_d, best = d, tr
            if best is not None:
                self.target_tid = best.tid
                return best
        return None

    def track_exit_steps(self, tr: bp.CubeTrack, step: int) -> float:
        """Estimated steps until track exits the reachable belt region (with 5cm exit margin)."""
        if not self.is_moving_scene:
            return 9999.0
        vx, vy = self.belt.vx, self.belt.vy
        speed = float(np.hypot(vx, vy))
        if speed < 0.0003:
            return 9999.0
        p = tr.predict(step, self.tracker.global_vel)
        t_lim = 9999.0
        margin = 0.055
        if vy > 0.0002:
            t_lim = min(t_lim, (self.belt.y_max - margin - p[1]) / vy)
        elif vy < -0.0002:
            t_lim = min(t_lim, (p[1] - (self.belt.y_min + margin)) / (-vy))
        if vx > 0.0002:
            t_lim = min(t_lim, (self.belt.x_max - margin - p[0]) / vx)
        elif vx < -0.0002:
            t_lim = min(t_lim, (p[0] - (self.belt.x_min + margin)) / (-vx))
        return float(t_lim)

    def _safe_xy_clamp(self, xy: np.ndarray) -> np.ndarray:
        x = float(np.clip(xy[0], -0.43, 0.28))
        y = float(np.clip(xy[1], -0.38, 0.38))
        if self.belt.present:
            x_lo = self.belt.x_min + (0.04 if self.belt.vx < -0.0002 else 0.010)
            x_hi = self.belt.x_max - (0.04 if self.belt.vx > 0.0002 else 0.008)
            y_lo = self.belt.y_min + (0.04 if self.belt.vy < -0.0002 else 0.010)
            y_hi = self.belt.y_max - (0.04 if self.belt.vy > 0.0002 else 0.010)
            x = float(np.clip(x, x_lo, max(x_lo, x_hi)))
            y = float(np.clip(y, y_lo, max(y_lo, y_hi)))
        return np.array([x, y], dtype=float)

    def _select_target(self, o) -> Optional[bp.CubeTrack]:
        rem = self.remaining
        needed_colors = [c for c, n in rem.items() if n > 0]
        if not needed_colors:
            return None
        gvel = self.tracker.global_vel if self.belt.vel_ready else None
        candidates: list[tuple[float, bp.CubeTrack]] = []

        for tr in self.tracker.tracks.values():
            if tr.missed > 3:
                continue
            col = self._effective_color(tr)
            if col not in needed_colors:
                continue
            if self.is_moving_scene and tr.age < 2:
                continue
            p = tr.predict(o.step, gvel)
            # Reachability check in Panda workspace
            if p[0] < -0.42 or p[0] > 0.26 or abs(p[1]) > 0.36:
                continue
            dist_3d = float(np.linalg.norm(o.p - np.array([p[0], p[1], tr.z_top + 0.05])))
            dist_eef = float(np.linalg.norm(o.p[:2] - p))
            if self.is_moving_scene:
                t_exit = self.track_exit_steps(tr, o.step)
                t_reach = dist_3d / 0.010 + 22.0
                if t_exit < t_reach + 14.0:
                    continue
                urgency = t_exit
                score = urgency + 0.3 * (dist_3d / 0.010)
            else:
                # Static table: respect preferred_order when available, else nearest with good clearance
                ord_idx = self.preferred_order.index(col) if col in self.preferred_order else 5
                # Penalty if very close to button or bin
                clr_pen = 0.0
                if self.button_xy is not None and float(np.linalg.norm(p - self.button_xy)) < 0.09:
                    clr_pen += 0.3
                if self.bin_xy is not None and float(np.linalg.norm(p - self.bin_xy)) < 0.09:
                    clr_pen += 0.3
                # Penalty for cubes with recent failures (rotate cleanly to easier cubes of same color!)
                fail_pen = 0.85 * self.fc.count(f"track_{tr.tid}")
                score = ord_idx * 10.0 + dist_eef + clr_pen + fail_pen
            candidates.append((score, tr))

        if not candidates:
            return None
        candidates.sort(key=lambda x: x[0])
        return candidates[0][1]

    def _fresh_bumps(self, exclude_tid: Optional[int] = None, include_bin: bool = True,
                     include_button: bool = True, include_cubes: bool = False,
                     goal_xy: Optional[np.ndarray] = None) -> list[Bump]:
        """Build a brand-new list of non-target Bump instances (never shared across stages, never blocking goal)."""
        bumps: list[Bump] = []

        def _add_clipped(name: str, xy: np.ndarray, zc: float, hxy: float, hz: float, weight: float):
            if goal_xy is not None:
                d = float(np.linalg.norm(xy - goal_xy[:2]))
                if d < 0.040:
                    return  # never put a bump directly on top of stage goal
                hxy = min(hxy, max(0.022, d - 0.022))
            bumps.append(Bump(name, np.array([xy[0], xy[1], zc]), np.array([hxy, hxy, hz]), weight=weight))

        if include_button and self.button_xy is not None:
            _add_clipped("button", self.button_xy, self.table_z + 0.025, 0.056, 0.052, 3.0)
        if include_bin and self.bin_xy is not None:
            _add_clipped("bin", self.bin_xy, self.table_z + 0.025, 0.062, 0.052, 2.0)
        if include_cubes:
            gvel = self.tracker.global_vel if self.belt.vel_ready else None
            for tr in self.tracker.tracks.values():
                if tr.tid == exclude_tid:
                    continue
                p = tr.predict(self.tracker.last_step, gvel)
                _add_clipped(f"cube_{tr.tid}", p, tr.z_top * 0.5, 0.025, tr.z_top + 0.008, 0.9)
        return bumps

    def _moving_lead_steps(self) -> float:
        key = f"color_{self.target_color}"
        off = self.fc.next_approach(key, ["lead_8.5", "lead_10.0", "lead_7.0"])
        self._last_approach_name = off
        if off == "lead_10.0":
            return 10.0
        if off == "lead_7.0":
            return 7.0
        return 8.5

    def on_decision(self, dec: dict):
        """Track consecutive upward bailouts in GRASP so we abort hopeless edge cubes fast."""
        if self.state != "GRASP":
            return
        if (not dec.get("accept")) and dec.get("reason") == "leaves workspace":
            end = dec.get("chunk_end")
            if end is not None and float(end[2]) > self.target_z_top + 0.095:
                self._upward_rejects += 1
        elif dec.get("accept"):
            self._upward_rejects = 0
    def _transit_z(self) -> float:
        return max(0.195, self.table_z + self.bin_top + 0.140)

    def _drop_z(self) -> float:
        return float(np.clip(self.table_z + self.bin_top + 0.120, 0.155, 0.188))

    def _wait_pose(self) -> np.ndarray:
        if self.belt.present:
            # Hover just behind belt center-upstream so front camera has 100% clear view of entire belt
            vx, vy = self.belt.vx, self.belt.vy
            y_mid = 0.5 * (self.belt.y_min + self.belt.y_max)
            if vy > 0.0003:
                y_w = y_mid - 0.10
            elif vy < -0.0003:
                y_w = y_mid + 0.10
            else:
                y_w = y_mid - 0.08
            x_w = float(np.clip(self.belt.x_min - 0.04, -0.26, -0.05))
            return np.array([x_w, float(np.clip(y_w, -0.25, 0.25)), max(0.24, self.belt.z_surface + 0.22)], dtype=float)
        return np.array([-0.08, 0.0, 0.28], dtype=float)

    def _reject_pose(self) -> np.ndarray:
        """Choose a safe discard XY far from both bin and button."""
        candidates = []
        if self.belt.present:
            # Exit end of belt so discarded cube rides off immediately
            vy = self.belt.vy
            y_out = self.belt.y_max - 0.04 if vy >= 0 else self.belt.y_min + 0.04
            candidates.append(np.array([0.5 * (self.belt.x_min + self.belt.x_max), y_out], dtype=float))
        candidates.extend([
            np.array([0.14, 0.26], dtype=float),
            np.array([0.14, -0.26], dtype=float),
            np.array([-0.05, 0.28], dtype=float),
            np.array([-0.05, -0.28], dtype=float),
        ])
        best_xy, best_d = candidates[0], -1.0
        for xy in candidates:
            d_bin = float(np.linalg.norm(xy - self.bin_xy)) if self.bin_xy is not None else 1.0
            d_btn = float(np.linalg.norm(xy - self.button_xy)) if self.button_xy is not None else 1.0
            d = min(d_bin, d_btn)
            if d > best_d:
                best_d, best_xy = d, xy
        return np.array([best_xy[0], best_xy[1], 0.16], dtype=float)

    # ------------------------------------------------------------------ VLM verification helpers
    def _vlm_verify_cubes_in_wait(self, o):
        """Proactively ask high-effort VLM to identify needed-color cubes when HSV found none."""
        if not self.vlm_on or self._vlm_wait_checked:
            return
        if len(self.last_dets) < 2:
            return
        self._vlm_wait_checked = True
        needed = [c for c, n in self.remaining.items() if n > 0]
        if not needed:
            return
        # Build candidate objects from current tracked cubes
        cands = []
        tid_by_cid = {}
        gvel = self.tracker.global_vel if self.belt.vel_ready else None
        for idx, tr in enumerate(self.tracker.tracks.values(), start=1):
            # Find matching det bbox
            p = tr.predict(o.step, gvel)
            best_det = min(self.last_dets, key=lambda d: float(np.linalg.norm(d.xy - p)), default=None)
            if best_det is None or float(np.linalg.norm(best_det.xy - p)) > 0.05:
                continue
            cands.append({
                "id": idx, "bbox": best_det.bbox, "colour": {"name": tr.best_color},
                "top": round(tr.z_top, 3), "area": round(best_det.area_cm2 * 1e-4, 4),
                "xy": [round(float(p[0]), 3), round(float(p[1]), 3)],
            })
            tid_by_cid[idx] = tr.tid
        if not cands:
            return
        col = needed[0]
        self._vlm_triggers.append(f"wait_color_verify:{col}@s{o.step}")
        q = (f"Look closely at all numbered cubes in the current frame (lighting may be dim or tinted). "
             f"Which numbered cube IDs are {col} cubes? Return all matching IDs, or [] if none are {col}.")
        ans = self.sheet.ask(q, candidates=cands, current=o.rgb, keys=[], hint="", blends=0, crops=0)
        if ans.ok and ans.ids:
            for cid in ans.ids:
                if cid in tid_by_cid:
                    self._vlm_color_overrides[tid_by_cid[cid]] = col
            if self.log:
                self.log(f"VLM wait color verify: {col} -> cids {ans.ids} ({ans.reason})")

    def _vlm_verify_held_cube(self, o) -> Optional[str]:
        """Ask high-effort VLM to identify the color of the cube currently held between the fingers in wrist view."""
        if not self.vlm_on:
            return None
        if self.sheet.calls >= self.sheet.max_calls:
            return None
        self._vlm_triggers.append(f"held_color_verify@s{o.step}")
        schema = {
            "type": "object",
            "properties": {
                "color": {"type": "string", "enum": ["red", "orange", "yellow", "green", "cyan", "blue", "purple", "white", "black", "grey", "none"]},
                "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                "reason": {"type": "string"},
            },
            "required": ["color", "confidence", "reason"],
            "additionalProperties": False,
        }
        prompt = (
            "You are inspecting a robot's top-down wrist camera right after grasping a cube. "
            "The grasped cube (if any) appears at the bottom-center directly between the two grey gripper fingers. "
            "Lighting may be dim or color-tinted; use the grey robot fingers as a neutral color reference. "
            "What is the true color of the cube held between the fingers? "
            "Choose from: red, orange, yellow, green, cyan, blue, purple, white, black, grey, or none if no cube is held."
        )
        ok, ans, _ = _broker_json_call(prompt, schema, [("wrist.png", _rgb_to_png_bytes(o.wrist, scale=2))], self.log, effort="high", timeout=100, req_id="bf_held")
        self.sheet.calls += 1
        if ok and ans.get("color") and ans["color"] != "none":
            return str(ans["color"])
        return None

    # ------------------------------------------------------------------ Stage construction
    def _build_stage(self) -> Stage:
        empty_w = Workspace(np.zeros(3), 0.0, 0.0)
        tz = self._transit_z()

        if self.state == "WAIT":
            g = self._wait_pose()
            self._last_goal = g.copy()
            return Stage("wait", g, [0.03, 0.03, 0.03], empty_w,
                         self._fresh_bumps(include_bin=True, include_button=True),
                         prompt=self.instruction, gripper=1.0, transit_z=tz, floor_z=0.08)

        if self.state == "APPROACH":
            tr = self.get_active_track()
            gvel = self.tracker.global_vel if self.belt.vel_ready else np.zeros(2)
            if tr is not None:
                p_now = tr.predict(self.tracker.last_step, gvel)
                self.target_xy_frozen = p_now.copy()
                self.target_z_top = float(tr.z_top)
            else:
                p_now = self.target_xy_frozen if self.target_xy_frozen is not None else np.zeros(2)
            # Approach offset from failure counter (vary slightly after retries)
            if self.is_moving_scene:
                lead_steps = self._moving_lead_steps()
                p_aim = self._safe_xy_clamp(p_now + gvel * lead_steps)
                z_aim = self.target_z_top + 0.026
            else:
                key = f"color_{self.target_color}"
                off_name = self.fc.next_approach(key, ["center", "shift_x", "shift_y"])
                self._last_approach_name = off_name
                dx = -0.006 if off_name == "shift_x" else 0.0
                dy = 0.006 if off_name == "shift_y" else 0.0
                p_aim = self._safe_xy_clamp(p_now + np.array([dx, dy]))
                z_aim = self.target_z_top + 0.042
            g = np.array([p_aim[0], p_aim[1], z_aim], dtype=float)
            self._last_goal = g.copy()
            return Stage(f"approach_{self.target_color}", g, [0.02, 0.02, 0.02], empty_w,
                         self._fresh_bumps(exclude_tid=self.target_tid, include_bin=True, include_button=True,
                                           include_cubes=not self.is_moving_scene, goal_xy=g[:2]),
                         prompt=f"pick up the {self.target_color} cube", gripper=1.0,
                         transit_z=tz, floor_z=self.target_z_top + 0.018)

        if self.state == "GRASP":
            tr = self.get_active_track()
            gvel = self.tracker.global_vel if self.belt.vel_ready else np.zeros(2)
            if tr is not None:
                p_now = tr.predict(self.tracker.last_step, gvel)
                self.target_xy_frozen = p_now.copy()
                self.target_z_top = float(tr.z_top)
            else:
                p_now = self.target_xy_frozen if self.target_xy_frozen is not None else np.zeros(2)
            if self.is_moving_scene:
                lead_steps = self._moving_lead_steps()
                p_aim = self._safe_xy_clamp(p_now + gvel * lead_steps)
                w_rad = 0.072
                z_wmax = self.target_z_top + 0.064
            else:
                p_aim = p_now.copy()
                w_rad = 0.068
                z_wmax = self.target_z_top + 0.085
            g = np.array([p_aim[0], p_aim[1], self.target_z_top + 0.024], dtype=float)
            self._last_goal = g.copy()
            ws = Workspace(g.copy(), radius=w_rad, z_max=z_wmax, guard=0.55)
            return Stage(f"grasp_{self.target_color}", g, [0.025, 0.025, 0.025], ws,
                         self._fresh_bumps(exclude_tid=self.target_tid, include_bin=True, include_button=True,
                                           include_cubes=False, goal_xy=g[:2]),
                         prompt=f"pick up the {self.target_color} cube", gripper=1.0,
                         transit_z=tz, floor_z=self.table_z + 0.012)

        if self.state == "LIFT_VERIFY":
            p_cur = self._last_goal
            z_lift = max(0.155, self.target_z_top + 0.10)
            g = np.array([p_cur[0], p_cur[1], z_lift], dtype=float)
            return Stage("lift_verify", g, [0.03, 0.03, 0.02], empty_w,
                         self._fresh_bumps(include_bin=False, include_button=True),
                         prompt="put it into the bin", gripper=-1.0, transit_z=tz, floor_z=0.02)

        if self.state == "TRANSPORT_BIN":
            bxy = self.bin_xy if self.bin_xy is not None else np.array([0.0, -0.15])
            g = np.array([bxy[0], bxy[1], self._drop_z()], dtype=float)
            self._last_goal = g.copy()
            return Stage("transport_bin", g, [0.015, 0.015, 0.02], empty_w,
                         self._fresh_bumps(include_bin=False, include_button=True),
                         prompt="put it into the bin", gripper=-1.0, transit_z=tz, floor_z=0.14)

        if self.state == "DROP_BIN":
            bxy = self.bin_xy if self.bin_xy is not None else np.array([0.0, -0.15])
            g = np.array([bxy[0], bxy[1], self._drop_z()], dtype=float)
            return Stage("drop_bin", g, [0.015, 0.015, 0.02], empty_w,
                         self._fresh_bumps(include_bin=False, include_button=True),
                         prompt="put it into the bin", gripper=1.0, transit_z=tz, floor_z=0.14)

        if self.state == "REJECT_MOVE":
            g = self._reject_pose()
            self._last_goal = g.copy()
            return Stage("reject_move", g, [0.03, 0.03, 0.03], empty_w,
                         self._fresh_bumps(include_bin=True, include_button=True),
                         prompt=self.instruction, gripper=-1.0, transit_z=tz, floor_z=0.12)

        if self.state == "REJECT_DROP":
            g = self._reject_pose()
            return Stage("reject_drop", g, [0.03, 0.03, 0.03], empty_w,
                         self._fresh_bumps(include_bin=True, include_button=True),
                         prompt=self.instruction, gripper=1.0, transit_z=tz, floor_z=0.12)

        if self.state == "BUTTON_APPROACH":
            bxy = self.button_xy if self.button_xy is not None else np.array([-0.22, 0.0])
            g = np.array([bxy[0], bxy[1], 0.135], dtype=float)
            self._last_goal = g.copy()
            return Stage("button_approach", g, [0.015, 0.015, 0.02], empty_w,
                         self._fresh_bumps(include_bin=True, include_button=False),
                         prompt="press the button", gripper=1.0, transit_z=max(0.18, tz), floor_z=0.10)

        if self.state == "BUTTON_CLOSE":
            bxy = self.button_xy if self.button_xy is not None else np.array([-0.22, 0.0])
            g = np.array([bxy[0], bxy[1], 0.115], dtype=float)
            return Stage("button_close", g, [0.015, 0.015, 0.02], empty_w, [],
                         prompt="press the button", gripper=-1.0, transit_z=0.16, floor_z=0.08)

        if self.state == "BUTTON_PRESS":
            bxy = self.button_xy if self.button_xy is not None else np.array([-0.22, 0.0])
            # Small bounded local offset on retry if button cap was narrowly missed
            offsets = [(0.0, 0.0), (-0.012, 0.0), (0.012, 0.0), (0.0, 0.012), (0.0, -0.012)]
            ox, oy = offsets[self._btn_press_attempts % len(offsets)]
            z_press = self.table_z + (0.018 if self._btn_press_attempts > 0 else 0.022)
            g = np.array([bxy[0] + ox, bxy[1] + oy, z_press], dtype=float)
            return Stage("button_press", g, [0.01, 0.01, 0.015], empty_w, [],
                         prompt="press the button", gripper=-1.0, transit_z=0.13,
                         floor_z=max(0.010, self.table_z + 0.014))

        # Fallback
        return Stage("wait", self._wait_pose(), [0.03, 0.03, 0.03], empty_w, [], prompt=self.instruction, gripper=1.0)

    # ------------------------------------------------------------------ runtime interface
    def stage(self) -> Stage:
        if self._stage_cache is None:
            self._stage_cache = self._build_stage()
        return self._stage_cache

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def forced_plan(self, o) -> Optional[dict]:
        if self._pending_forced is not None:
            fp, self._pending_forced = self._pending_forced, None
            return fp
        if self.state == "DROP_BIN":
            bxy = self.bin_xy if self.bin_xy is not None else o.p[:2]
            z = self._drop_z()
            pts = [np.array([bxy[0], bxy[1], z], dtype=float)] * 8
            return {"name": "open_over_bin", "points": pts, "grippers": [1.0] * 8}
        if self.state == "REJECT_DROP":
            g = self._reject_pose()
            pts = [g.copy()] * 10
            return {"name": "open_over_reject", "points": pts, "grippers": [1.0] * 10}
        if self.state == "BUTTON_CLOSE":
            bxy = self.button_xy if self.button_xy is not None else o.p[:2]
            pts = [np.array([bxy[0], bxy[1], 0.115], dtype=float)] * 8
            return {"name": "close_above_button", "points": pts, "grippers": [-1.0] * 8}
        # Channel-potential stages (non-grasp positioning, transport, and button press):
        # Execute field.py's exact gradient-descent / bump-detour correction_path cleanly
        # without letting pi0.5 stall outside W_k. Grasp closure in GRASP stays 100% with pi0.5!
        if self.state in ("WAIT", "APPROACH", "LIFT_VERIFY", "TRANSPORT_BIN", "REJECT_MOVE", "BUTTON_APPROACH", "BUTTON_PRESS"):
            if self.state == "APPROACH" and self.is_moving_scene:
                self._stage_cache = None  # always compute fresh moving intercept
                n_steps = 4
                max_step = 0.014
            elif self.state == "BUTTON_PRESS":
                n_steps = 6
                max_step = 0.010
            else:
                n_steps = 8
                max_step = 0.014
            st = self.stage()
            pts, _ = correction_path(st, o.p, n_steps, max_step=max_step, budget=0.22)
            grip = st.gripper if st.gripper is not None else o.cmd_gripper
            return {"name": f"channel_{self.state.lower()}", "points": pts.tolist(), "grippers": [float(grip)] * len(pts)}
        return None

    def gripper(self, o, cmd: float) -> float:
        if self.state in ("WAIT", "APPROACH", "DROP_BIN", "REJECT_DROP", "BUTTON_APPROACH"):
            return 1.0
        if self.state in ("LIFT_VERIFY", "TRANSPORT_BIN", "REJECT_MOVE", "BUTTON_CLOSE", "BUTTON_PRESS"):
            return -1.0
        # In GRASP: pi0.5 has full control of gripper closure!
        return cmd

    def _perceive_step(self, o):
        # Update cube detections every step on moving scenes (fast: ~15ms), or every 2 steps on static scenes
        if self.is_moving_scene or (o.step % 2 == 0) or self.state in ("WAIT", "APPROACH"):
            fr = pg.frame_from_obs(o, "front")
            dets = bp.detect_cubes(fr, self.layout)
            self.last_dets = dets
            self.tracker.update(o.step, dets)

    def update(self, o) -> list[str]:
        events: list[str] = []
        # Step 1 fixture refresh: catches any post-reset fixture shift before first transport/press
        if o.step == 1:
            fr1 = pg.frame_from_obs(o, "front")
            lay1 = bp.fit_scene_layout(fr1)
            if lay1.bin_info is not None and (self.bin_xy is None or float(np.linalg.norm(lay1.bin_info.xy - self.bin_xy)) > 0.04):
                self.bin_xy = lay1.bin_info.xy.copy()
                self.bin_top = float(lay1.bin_info.top_z)
                self.layout.bin_info = lay1.bin_info
                events.append(f"refreshed_bin={self.bin_xy.round(3).tolist()}")
            if lay1.button_info is not None and (self.button_xy is None or float(np.linalg.norm(lay1.button_info.xy - self.button_xy)) > 0.04):
                self.button_xy = lay1.button_info.xy.copy()
                self.button_top = float(lay1.button_info.top_z)
                self.layout.button_info = lay1.button_info
                events.append(f"refreshed_btn={self.button_xy.round(3).tolist()}")

        self._perceive_step(o)

        # Premise checks (never hold on button/transport; mainly monitors fixtures & target reachability)
        if o.step % 10 == 0:
            self.monitor.update(o, o.step)

        in_state = o.step - self.state_enter_step

        # ---------- WAIT ----------
        if self.state == "WAIT":
            if self.all_filled:
                events.append(self._enter("BUTTON_APPROACH", o.step, "all_filled"))
                return events
            # On conveyor belt, wait briefly (up to 15 steps) once first cubes appear so velocity estimate stabilizes
            if self.belt.present and not self.belt.vel_ready and o.step < 60:
                if len(self.tracker.tracks) > 0 and in_state < 15:
                    return events
            tr = self._select_target(o)
            if tr is not None:
                self.target_tid = tr.tid
                self.target_color = self._effective_color(tr)
                self.target_xy_frozen = tr.predict(o.step, self.tracker.global_vel if self.belt.vel_ready else None)
                self.target_z_top = float(tr.z_top)
                self.target_yaw = float(tr.best_yaw)
                if self._orig_home_quat is not None:
                    self.ctx.episode.home_quat = _quat_rot_z(self.target_yaw, self._orig_home_quat)
                events.append(self._enter("APPROACH", o.step, f"target={self.target_color}#tid{tr.tid} yaw={np.rad2deg(self.target_yaw):+.0f}d"))
                return events
            # Deadlock rescue: if stuck waiting while cubes ARE visible, ask high-effort VLM!
            wait_vlm_thr = 160 if self.belt.present else 75
            if in_state >= wait_vlm_thr and len(self.tracker.tracks) >= 2 and not self._vlm_wait_checked:
                self._vlm_verify_cubes_in_wait(o)
                tr2 = self._select_target(o)
                if tr2 is not None:
                    self.target_tid = tr2.tid
                    self.target_color = self._effective_color(tr2)
                    self.target_xy_frozen = tr2.predict(o.step, self.tracker.global_vel if self.belt.vel_ready else None)
                    self.target_z_top = float(tr2.z_top)
                    events.append(self._enter("APPROACH", o.step, f"vlm_rescued={self.target_color}#tid{tr2.tid}"))
            return events

        # ---------- APPROACH ----------
        if self.state == "APPROACH":
            tr = self.get_active_track()
            if tr is None or tr.missed > 10:
                events.append(self._enter("WAIT", o.step, "target_lost_in_approach"))
                return events
            gvel = self.tracker.global_vel if self.belt.vel_ready else np.zeros(2)
            p_now = tr.predict(o.step, gvel)
            self.target_xy_frozen = p_now.copy()
            self.target_z_top = float(tr.z_top)
            self.target_yaw = float(tr.best_yaw)
            if self._orig_home_quat is not None:
                self.ctx.episode.home_quat = _quat_rot_z(self.target_yaw, self._orig_home_quat)

            if self.is_moving_scene and self.track_exit_steps(tr, o.step) < 12.0:
                events.append(self._enter("WAIT", o.step, "target_exiting_belt"))
                return events

            lead = self._moving_lead_steps() if self.is_moving_scene else 0.0
            p_aim = self._safe_xy_clamp(p_now + gvel * lead)
            dx_e = abs(float(o.p[0] - p_aim[0]))
            dy_e = abs(float(o.p[1] - p_aim[1]))
            d_xy = float(np.linalg.norm(o.p[:2] - p_aim))
            z_lo = self.target_z_top + 0.018
            z_hi = self.target_z_top + (0.036 if self.is_moving_scene else 0.068)
            yaw_ok = (_mod90_err_rad(float(o.rpy[2]), self.target_yaw) < np.deg2rad(14.0)) or (in_state >= 28)

            aligned = (dx_e < 0.011 and dy_e < 0.013) if self.is_moving_scene else (d_xy < 0.018)
            if aligned and z_lo <= o.p[2] <= z_hi and yaw_ok:
                self._prev_z = float(o.p[2])
                events.append(self._enter("GRASP", o.step, f"aligned dx={dx_e:.3f} dy={dy_e:.3f} z={o.p[2]:.3f} yaw={np.rad2deg(self.target_yaw):+.0f}d"))
                return events

            if in_state > 105:
                if self.target_tid is not None:
                    self.fc.fail(f"track_{self.target_tid}", approach="approach", why="approach_timeout")
                events.append(self._enter("WAIT", o.step, "approach_timeout"))
            return events

        # ---------- GRASP (pi0.5 controls closure inside W_k!) ----------
        if self.state == "GRASP":
            # 1. Check measured grasp closure (cube held = finger in [0.012, 0.025] while cmd < 0)
            if o.cmd_gripper < 0 and 0.012 <= o.finger <= 0.025:
                self._grasp_hold_count += 1
                self._empty_close_count = 0
                if self._grasp_hold_count >= 3:
                    self._last_goal = o.p.copy()
                    events.append(self._enter("LIFT_VERIFY", o.step, f"grasped w={o.finger:.4f}"))
                    return events
            elif o.cmd_gripper < 0 and o.finger < 0.009:
                self._empty_close_count += 1
                self._grasp_hold_count = 0
                if self._empty_close_count >= 5:
                    self._empty_closes += 1
                    self.fc.fail(f"color_{self.target_color}", approach=self._last_approach_name, why="empty_close")
                    if self.target_tid is not None:
                        self.fc.fail(f"track_{self.target_tid}", approach=self._last_approach_name, why="empty_close")
                    # Open & lift slightly before re-approaching
                    p_up = np.array([o.p[0], o.p[1], max(o.p[2] + 0.08, self.target_z_top + 0.08)], dtype=float)
                    pts = [o.p + (p_up - o.p) * (i / 8.0) for i in range(1, 9)]
                    self._pending_forced = {"name": "recover_open_lift", "points": pts, "grippers": [1.0] * 8}
                    events.append(self._enter("WAIT", o.step, f"empty_close w={o.finger:.4f}"))
                    return events
            else:
                self._grasp_hold_count = 0
                self._empty_close_count = 0

            # 2. Track target & check hover / exit timeout (NEVER interrupt pi0.5 mid-chunk!)
            tr = self.get_active_track()
            gvel = self.tracker.global_vel if self.belt.vel_ready else np.zeros(2)
            if tr is not None:
                p_now = tr.predict(o.step, gvel)
                self.target_xy_frozen = p_now.copy()
                self.target_z_top = float(tr.z_top)
                if self.is_moving_scene and self.track_exit_steps(tr, o.step) < 8.0 and o.finger > 0.030:
                    events.append(self._enter("WAIT", o.step, "target_exited_during_grasp"))
                    return events
                # Refresh stage cache silently (WITHOUT setting _changed=True) so next chunk query gets fresh W_k!
                if self.is_moving_scene and o.finger > 0.032:
                    self._stage_cache = None

            # Hover & missed-descent detection: NEVER interrupt pi0.5 while it is actively descending!
            self._grasp_min_z = min(self._grasp_min_z, float(o.p[2]))
            dz = float(o.p[2]) - self._prev_z
            self._prev_z = float(o.p[2])
            if (self.is_moving_scene and self._grasp_min_z < self.target_z_top - 0.005
                    and o.p[2] > self.target_z_top + 0.022 and o.finger > 0.032):
                self.fc.fail(f"color_{self.target_color}", approach=self._last_approach_name, why="missed_descent")
                if self.target_tid is not None:
                    self.fc.fail(f"track_{self.target_tid}", approach=self._last_approach_name, why="missed_descent")
                events.append(self._enter("WAIT", o.step, "missed_descent_reapproach"))
                return events
            actively_descending = dz < -0.0020
            if o.finger > 0.032 and (not actively_descending) and (o.p[2] > self.target_z_top + 0.025):
                self._hover_steps += 1
            else:
                self._hover_steps = 0

            # Fast abort if pi0.5 repeatedly tries to bail upward on a moving belt cube
            if self.is_moving_scene and self._upward_rejects >= 2 and o.finger > 0.032:
                if self.target_tid is not None:
                    self.fc.fail(f"track_{self.target_tid}", approach=self._last_approach_name, why="upward_bailout")
                events.append(self._enter("WAIT", o.step, "upward_bailout_reselect"))
                return events

            hover_lim = 20 if self.is_moving_scene else 30
            if self._hover_steps >= hover_lim and self._hover_rescues < 2:
                self._hover_steps = 0
                self._hover_rescues += 1
                p_now = self.target_xy_frozen if self.target_xy_frozen is not None else o.p[:2]
                p_pre = self._safe_xy_clamp(p_now + gvel * (self._moving_lead_steps() if self.is_moving_scene else 0.0))
                if self.is_moving_scene:
                    z_pre = self.target_z_top + 0.026
                else:
                    # Alternate slightly higher clear wrist view vs close pre-grasp + tiny jitter
                    z_pre = self.target_z_top + (0.055 if self._hover_rescues == 1 else 0.028)
                    if self._hover_rescues == 2:
                        p_pre = p_pre + np.array([0.006, -0.006])
                pts = [o.p + (np.array([p_pre[0], p_pre[1], z_pre]) - o.p) * (i / 6.0) for i in range(1, 7)]
                # Strictly open-gripper pre-position (never closes!)
                self._pending_forced = {"name": "open_preposition_hover_rescue", "points": pts, "grippers": [1.0] * 6}
                self._stage_cache = None
                self._changed = True
                events.append(f"hover_rescue#{self._hover_rescues} open_prepos z={z_pre:.3f}")
                return events

            grasp_timeout = 55 if self.is_moving_scene else 85
            if in_state > grasp_timeout:
                self.fc.fail(f"color_{self.target_color}", approach=self._last_approach_name, why="grasp_timeout")
                if self.target_tid is not None:
                    self.fc.fail(f"track_{self.target_tid}", approach=self._last_approach_name, why="grasp_timeout")
                events.append(self._enter("WAIT", o.step, "grasp_timeout"))
            return events

        # ---------- LIFT_VERIFY (held-cube wrong-color safeguard!) ----------
        if self.state == "LIFT_VERIFY":
            # Monitor for slip/drop during lift
            if o.finger < 0.010 or o.finger > 0.028:
                self._slip_count += 1
                if self._slip_count >= 3:
                    self._slips += 1
                    events.append(self._enter("WAIT", o.step, f"slipped_during_lift w={o.finger:.4f}"))
                    return events
            else:
                self._slip_count = 0

            # Sample wrist held-cube color once clearly above belt/table
            if o.p[2] >= self.target_z_top + 0.055:
                cname, margin, sfrac, _ = bp.classify_held_cube_wrist(o.wrist, self.layout.wb_gain)
                self._held_wrist_votes.append((cname, margin, sfrac))

            z_lift_done = max(0.145, self.target_z_top + 0.090)
            if (o.p[2] >= z_lift_done and len(self._held_wrist_votes) >= 3) or in_state >= 18:
                # Decide held color from wrist votes
                rem = self.remaining
                valid_votes = [v for v in self._held_wrist_votes if v[0] != "unknown" and v[2] >= 0.12]
                if valid_votes:
                    # Majority vote
                    counts_v: dict[str, int] = {}
                    for c, _, _ in valid_votes:
                        counts_v[c] = counts_v.get(c, 0) + 1
                    held_c = max(counts_v.items(), key=lambda kv: kv[1])[0]
                    med_margin = float(np.median([v[1] for v in valid_votes if v[0] == held_c]))
                else:
                    held_c, med_margin = "unknown", 0.0

                # If color is uncertain or disagrees under tinted light, ask high-effort VLM on wrist frame!
                need_vlm = (
                    (held_c == "unknown" and (self.is_moving_scene or len(self.target_counts) > 1))
                    or (held_c != "unknown" and med_margin < 9.0)
                    or (held_c != self.target_color and self.layout.tint_strength > 0.18)
                )
                if need_vlm and self.vlm_on:
                    vlm_c = self._vlm_verify_held_cube(o)
                    if vlm_c is not None:
                        held_c = vlm_c
                        med_margin = 20.0

                # Fallback if wrist couldn't see color (e.g. off-center grasp): trust target_color
                if held_c == "unknown":
                    held_c = self.target_color or next((c for c, n in rem.items() if n > 0), "red")

                if rem.get(held_c, 0) > 0:
                    self.held_color = held_c
                    events.append(self._enter("TRANSPORT_BIN", o.step, f"verified_held={held_c} (margin={med_margin:.1f})"))
                else:
                    # WRONG COLOR CAUGHT! Discard safely instead of poisoning the bin!
                    self._reject_drops += 1
                    self.held_color = held_c
                    events.append(self._enter("REJECT_MOVE", o.step, f"WRONG_COLOR_CAUGHT={held_c} (wanted={self.target_color})"))
            return events

        # ---------- REJECT_MOVE & REJECT_DROP ----------
        if self.state == "REJECT_MOVE":
            if o.finger < 0.010 or o.finger > 0.028:
                self._slip_count += 1
                if self._slip_count >= 4:
                    events.append(self._enter("WAIT", o.step, "wrong_cube_dropped_enroute"))
                    return events
            g = self._reject_pose()
            if float(np.linalg.norm(o.p[:2] - g[:2])) < 0.035 or in_state > 65:
                events.append(self._enter("REJECT_DROP", o.step, "at_reject_zone"))
            return events

        if self.state == "REJECT_DROP":
            if o.finger >= 0.034 or in_state >= 12:
                self.held_color = None
                events.append(self._enter("WAIT", o.step, "rejected_wrong_cube"))
            return events

        # ---------- TRANSPORT_BIN ----------
        if self.state == "TRANSPORT_BIN":
            bxy = self.bin_xy if self.bin_xy is not None else np.array([0.0, -0.15])
            d_bin = float(np.linalg.norm(o.p[:2] - bxy))
            # Check mid-air slip before reaching bin
            if o.finger < 0.010 or o.finger > 0.028:
                self._slip_count += 1
                if self._slip_count >= 3 and d_bin > 0.045:
                    self._slips += 1
                    self.held_color = None
                    events.append(self._enter("WAIT", o.step, f"dropped_before_bin d={d_bin:.3f}"))
                    return events
            else:
                self._slip_count = 0

            if d_bin < 0.014 and abs(o.p[2] - self._drop_z()) < 0.030:
                events.append(self._enter("DROP_BIN", o.step, f"over_bin d={d_bin:.3f}"))
            elif in_state > 90:
                if d_bin < 0.035:
                    events.append(self._enter("DROP_BIN", o.step, f"over_bin_timeout d={d_bin:.3f}"))
                else:
                    events.append(self._enter("WAIT", o.step, "transport_timeout"))
            return events

        # ---------- DROP_BIN ----------
        if self.state == "DROP_BIN":
            self._drop_hold_steps += 1
            # Once gripper opened and cube fell, refine bin XY with wrist camera for future drops!
            if self._drop_hold_steps == 5 and (not self.bin_wrist_refined) and self.bin_xy is not None:
                if o.wrist_depth is not None and o.wrist_extrinsic is not None:
                    fr_w = pg.frame_from_obs(o, "wrist")
                    ref = bp.refine_fixture_wrist(fr_w, "bin", self.bin_xy, self.table_z)
                    if ref is not None:
                        shift = float(np.linalg.norm(ref - self.bin_xy))
                        self.bin_xy = ref
                        self.bin_wrist_refined = True
                        events.append(f"wrist_refined_bin shift={shift*1000:.1f}mm")

            if self._drop_hold_steps >= 7 and o.finger >= 0.034:
                c = self.held_color or self.target_color
                if c in self.in_bin:
                    self.in_bin[c] += 1
                self.held_color = None
                self._vlm_wait_checked = False
                prog = f"in_bin={self.in_bin}/{self.target_counts}"
                if self.all_filled:
                    events.append(self._enter("BUTTON_APPROACH", o.step, f"filled! {prog}"))
                else:
                    events.append(self._enter("WAIT", o.step, f"dropped {c} {prog}"))
            return events

        # ---------- BUTTON_APPROACH ----------
        if self.state == "BUTTON_APPROACH":
            bxy = self.button_xy if self.button_xy is not None else np.array([-0.22, 0.0])
            d_btn = float(np.linalg.norm(o.p[:2] - bxy))
            if d_btn < 0.035 and o.p[2] < 0.19 and (not self.button_wrist_refined):
                if o.wrist_depth is not None and o.wrist_extrinsic is not None:
                    fr_w = pg.frame_from_obs(o, "wrist")
                    ref = bp.refine_fixture_wrist(fr_w, "button", bxy, self.table_z)
                    if ref is not None:
                        shift = float(np.linalg.norm(ref - bxy))
                        self.button_xy = ref
                        self.button_wrist_refined = True
                        self._stage_cache = None
                        self._changed = True
                        events.append(f"wrist_refined_button shift={shift*1000:.1f}mm")
                        return events
            if d_btn < 0.018 and o.p[2] < 0.16:
                events.append(self._enter("BUTTON_CLOSE", o.step, f"aligned_button d={d_btn:.3f}"))
            elif in_state > 85:
                events.append(self._enter("BUTTON_CLOSE", o.step, f"button_approach_timeout d={d_btn:.3f}"))
            return events

        # ---------- BUTTON_CLOSE ----------
        if self.state == "BUTTON_CLOSE":
            self._btn_close_steps += 1
            if (o.finger < 0.008 and self._btn_close_steps >= 4) or self._btn_close_steps >= 10:
                events.append(self._enter("BUTTON_PRESS", o.step, f"closed_for_press w={o.finger:.4f}"))
            return events

        # ---------- BUTTON_PRESS ----------
        if self.state == "BUTTON_PRESS":
            # If wrist refinement hasn't succeeded yet, try again during lift/descent window
            if (not self.button_wrist_refined) and 0.095 <= o.p[2] <= 0.165 and self.button_xy is not None:
                if o.wrist_depth is not None and o.wrist_extrinsic is not None:
                    fr_w = pg.frame_from_obs(o, "wrist")
                    ref = bp.refine_fixture_wrist(fr_w, "button", self.button_xy, self.table_z)
                    if ref is not None:
                        shift = float(np.linalg.norm(ref - self.button_xy))
                        self.button_xy = ref
                        self.button_wrist_refined = True
                        self._stage_cache = None
                        self._changed = True
                        events.append(f"wrist_refined_button_retry shift={shift*1000:.1f}mm")
            if o.p[2] <= self.table_z + 0.036:
                self._btn_low_steps += 1
                # If descended all the way without simulator terminating, cap was slightly missed -> local search retry
                if self._btn_low_steps >= 10 and self._btn_press_attempts < 4:
                    self._btn_press_attempts += 1
                    p_up = np.array([o.p[0], o.p[1], 0.11], dtype=float)
                    pts = [o.p + (p_up - o.p) * (i / 6.0) for i in range(1, 7)]
                    self._pending_forced = {"name": "button_miss_lift", "points": pts, "grippers": [-1.0] * 6}
                    self._btn_low_steps = 0
                    self._stage_cache = None
                    self._changed = True
                    events.append(f"button_press_retry#{self._btn_press_attempts}")
            return events

        return events

    def ledger(self) -> dict:
        return {
            "target_counts": self.target_counts,
            "in_bin": self.in_bin,
            "belt": {
                "present": self.belt.present,
                "z_surface": round(self.belt.z_surface, 4),
                "vel_m_step": [round(self.belt.vx, 5), round(self.belt.vy, 5)],
                "vel_ready": self.belt.vel_ready,
            },
            "bin_xy": self.bin_xy.round(4).tolist() if self.bin_xy is not None else None,
            "button_xy": self.button_xy.round(4).tolist() if self.button_xy is not None else None,
            "bin_wrist_refined": self.bin_wrist_refined,
            "button_wrist_refined": self.button_wrist_refined,
            "wb_gain": self.layout.wb_gain.round(3).tolist(),
            "tint_strength": round(self.layout.tint_strength, 3),
            "final_state": self.state,
            "reject_drops": self._reject_drops,
            "slips": self._slips,
            "empty_closes": self._empty_closes,
            "vlm_triggers": self._vlm_triggers,
            "answer_sheet": self.sheet.stats(),
            "retries": self.fc.summary(),
            "fallbacks": self.ladder.counts(),
            "premises": self.monitor.ledger(),
        }


# ---------------------------------------------------------------------- build_plus
def _vlm_parse_instruction(instruction: str, front_rgb: np.ndarray, log) -> tuple[dict[str, int], list[str]]:
    schema = {
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "color": {"type": "string", "enum": ["red", "orange", "yellow", "green", "cyan", "blue", "purple", "white", "black", "grey"]},
                        "count": {"type": "integer"},
                    },
                    "required": ["color", "count"],
                    "additionalProperties": False,
                },
            },
            "reason": {"type": "string"},
        },
        "required": ["items", "reason"],
        "additionalProperties": False,
    }
    prompt = (
        f"Parse this robot BinFill instruction into exact color counts to put into the bin:\n"
        f"Instruction: {instruction!r}\n"
        f"Return JSON with items=[{{color, count}}, ...] in the order mentioned."
    )
    ok, ans, _ = _broker_json_call(prompt, schema, [("front.png", _rgb_to_png_bytes(front_rgb, scale=2))], log, effort="high", timeout=90, req_id="bf_parse")
    if not ok:
        return {}, []
    counts, order = {}, []
    for it in ans.get("items", []):
        c = bp.COLOR_ALIASES.get(str(it.get("color", "")).lower(), str(it.get("color", "")).lower())
        n = int(it.get("count", 0))
        if c and n > 0:
            counts[c] = counts.get(c, 0) + n
            if c not in order:
                order.append(c)
    return counts, order


def _vlm_verify_fixtures(sheet: asr.AnswerSheet, fr0: pg.Frame, layout: bp.SceneLayout, log) -> bp.SceneLayout:
    """Use high-effort VLM AnswerSheet to resolve missing or ambiguous bin/button at reset."""
    sc = pg.detect(fr0, white_balance=False)
    cands = [ob for ob in sc.objects if float(ob.area * 1e4) < 300.0]
    if not cands:
        return layout
    need_bin = layout.bin_info is None or "bin_ambiguous" in layout.warnings or "bin_button_too_close" in layout.warnings
    need_btn = layout.button_info is None or "button_ambiguous" in layout.warnings or "bin_button_too_close" in layout.warnings
    if need_bin:
        q = "Which numbered object is the hollow square BIN (box with a dark square hole to drop cubes into)? Return its single ID."
        ans = sheet.ask(q, candidates=cands, current=fr0.rgb, keys=[], hint="", n_answers=1, blends=0, crops=0)
        if ans.ok and ans.ids:
            ob = next((o for o in cands if o.id == ans.ids[0]), None)
            if ob is not None:
                layout.bin_info = bp.FixtureInfo("bin", np.asarray(ob.xy, dtype=float), float(ob.top),
                                                 float(ob.area * 1e4), 0.02, 10.0, 2.0, list(ob.bbox))
                if log:
                    log(f"VLM resolved bin -> id={ob.id} xy={ob.xy.round(3).tolist()}")
    if need_btn:
        q = "Which numbered object is the push BUTTON (small square base with a raised round cap to press to stop)? Return its single ID."
        ans = sheet.ask(q, candidates=cands, current=fr0.rgb, keys=[], hint="", n_answers=1, blends=0, crops=0)
        if ans.ok and ans.ids:
            ob = next((o for o in cands if o.id == ans.ids[0]), None)
            if ob is not None:
                layout.button_info = bp.FixtureInfo("button", np.asarray(ob.xy, dtype=float), float(ob.top),
                                                    float(ob.area * 1e4), -0.015, 140.0, 2.0, list(ob.bbox))
                if log:
                    log(f"VLM resolved button -> id={ob.id} xy={ob.xy.round(3).tolist()}")
    return layout


def build_plus(ctx):
    """Build the BinFill task field from the reset observation packet and task instruction."""
    variant = os.environ.get("COMPASS_VARIANT", "").strip().lower()
    if variant == "policy":
        ctx.log("COMPASS_VARIANT=policy -> returning None for bare pi0.5 baseline")
        return None

    vlm_on = _vlm_enabled(ctx)
    sheet = asr.AnswerSheet(
        broker=os.environ.get("COMPASS_LLM_BROKER") if vlm_on else "",
        model=os.environ.get("COMPILE_MODEL", "gpt-6.1-sol"),
        effort="high",
        max_calls=int(ctx.opts.get("max_model_calls", 6)),
        max_seconds=420,
        timeout=110,
        retries=0,
        cache_dir=ctx.out / "looks",
        log=ctx.log,
    )

    # 1. Parse instruction
    counts, order, ok_parse = bp.parse_binfill_instruction(ctx.instruction)
    if not ok_parse and vlm_on:
        ctx.log(f"Rule parser uncertain for instruction {ctx.instruction!r}; invoking high-effort VLM")
        counts, order = _vlm_parse_instruction(ctx.instruction, ctx.reset["obs"]["front_rgb"], ctx.log)
    if not counts:
        ctx.log("Could not parse target counts; degrading to bare policy")
        return None

    # 2. Fit reset scene layout from front RGB-D
    fr0 = pg.frame_from_obs(ctx.episode.obs, "front")
    layout = bp.fit_scene_layout(fr0)
    ev = ec.Evidence(
        layout,
        (layout.bin_info is not None, ["bin_not_found"] if layout.bin_info is None else []),
        (layout.button_info is not None, ["button_not_found"] if layout.button_info is None else []),
        (len(layout.warnings) == 0, list(layout.warnings)),
    )
    if ev.uncertain and vlm_on:
        ctx.log(f"Reset fixture self-check uncertain ({ev.reasons}); invoking high-effort VLM")
        layout = _vlm_verify_fixtures(sheet, fr0, layout, ctx.log)

    init_dets = bp.detect_cubes(fr0, layout)
    ctx.log(
        f"BinFill built: counts={counts} order={order} belt={layout.belt.present} "
        f"(z={layout.belt.z_surface:.4f}) bin={layout.bin_info.xy.round(3).tolist() if layout.bin_info else None} "
        f"btn={layout.button_info.xy.round(3).tolist() if layout.button_info else None} "
        f"wb={layout.wb_gain.round(2).tolist()} init_cubes={len(init_dets)} warn={layout.warnings}"
    )

    return BinFillField(ctx, counts, order, layout, sheet, init_dets)
