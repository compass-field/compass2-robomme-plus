"""COMPASS2-High task field for RoboMME / RoboMME-Plus ButtonUnmaskSwap.

Architecture:
1. Geometry-first multi-view perception & 20 Hz occlusion-aware tracker (tasks/bus_tracker.py):
   - t=0 front+wrist fusion (overhead wrist defeats front tall-pillar occlusion) detects table plane,
     both button cap centers (refined via top-6mm depth), and exposed cubes.
   - Handles both Plus unmasking (t=0..9 unmasked -> covered at t=10) and original RoboMME unmasking
     (bins lifted t=0..64 -> covered at t=64) seamlessly.
   - 20 Hz front+wrist container tracking with area-based splitting for flush pairs, tall-occluder
     shadow modeling, constant-velocity prediction, and global Hungarian assignment.
2. High-effort VLM binding & dense-window verification (tasks/bus_vlm.py):
   - Proactive effort="high" VLM initial binding at t=0 (wrist + front + zoomed crops, unbiased) on
     non-trivial scenes (cluttered >=5 cubes, tall occluder, ambiguous colors, or evidence warnings).
   - Proactive/reactive dense-window VLM disambiguation when an occlusion crossing/merge affects a
     target track or after 2 failed grasp attempts.
3. Field stages (field.py):
   - One-shot early-deadline button presses (channel-potential stages, closed gripper, wrist-refined
     cap center, never double-press after physical contact, completes ~85 steps << 180 deadline).
   - High-altitude wrist-overview observation pose (z=0.35 m) during shuffling so wrist sees behind
     the front tall occluder; transitions on scene settle or continuous-motion detection.
   - Dynamic-tracking approach -> pi0.5 contact-rich grasp inside tight guarded W_k (with anti-hover
     open-gripper pre-positioning and fresh per-stage non-target bumps) -> channel-potential lift ->
     channel-potential putdown & vertical retreat for non-final targets.
4. Premises (tasks/premises.py), evidence self-checks (tasks/evidence_check.py), and FailureCounter
   (tasks/plus_retry.py).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

import numpy as np

from field import Bump, Stage, Workspace, correction_path
from tasks import evidence_check as ec
from tasks import plus_geo as pg
from tasks.bus_tracker import (
    ButtonUnmaskTracker,
    canon_color,
    refine_button_cap_xy,
)
from tasks.bus_vlm import VLMBudget, vlm_bind_initial_cubes, vlm_disambiguate_container
from tasks.plus_retry import FailureCounter
from tasks.premises import BROKEN, OK, UNKNOWN, Check, Premise, PremiseMonitor, Resolution
from tasks.registry import TaskSpec

EMPTY_WS = Workspace(np.zeros(3), 0.0, -1.0)


def _fresh_container_bumps(
    tracker: ButtonUnmaskTracker,
    exclude_tid: Optional[int] = None,
    half_z: float = 0.055,
    half_xy: float = 0.038,
    weight: float = 1.2,
    target_xy: Optional[np.ndarray] = None,
) -> list[Bump]:
    """Create FRESH non-target Bump objects for every non-target container + tall occluder.

    Note: Bump support extends up to centre_z + kappa * half_z (kappa <= 2.5). With centre_z=0.035 and
    half_z=0.055, support vanishes by z = 0.1725 m, leaving transit_z = 0.22 m completely bump-free!
    """
    bumps = []
    tz = tracker.table_z
    for tid, tr in tracker.tracks.items():
        if tid == exclude_tid or tr.picked:
            continue
        bumps.append(
            Bump(
                name=f"cont_{tid}",
                centre=np.array([float(tr.xy[0]), float(tr.xy[1]), tz + 0.035], dtype=float),
                half=np.array([half_xy, half_xy, half_z], dtype=float),
                weight=weight,
            )
        )
    if tracker.tall_box is not None:
        tb = tracker.tall_box
        hy = max(0.038, 0.5 * (tb["y_max"] - tb["y_min"]) + 0.015)
        hx = 0.028
        kap = 1.6
        if target_xy is not None:
            dx_p = abs(float(target_xy[0]) - float(tb["x"]))
            dy_p = max(0.0, float(tb["y_min"]) - float(target_xy[1]), float(target_xy[1]) - float(tb["y_max"]))
            if float(np.hypot(dx_p, dy_p)) < 0.085:
                hx, kap = 0.022, 1.3
        bumps.append(
            Bump(
                name="tall_occluder",
                centre=np.array([float(tb["x"]), float(tb["y_med"]), tz + 0.15], dtype=float),
                half=np.array([hx, hy, 0.16], dtype=float),
                weight=1.2,
                kappa=kap,
            )
        )
    return bumps


def _obs_wrist_K(o, fallback_K):
    k = getattr(o, "wrist_K", None)
    return k if k is not None else fallback_K


class TargetTrackPremise(Premise):
    """Checks that the active target container track has not been lost or merged under occlusion."""

    name = "target_track"
    cost = 0
    stale_after = 24

    def __init__(self, field_ref: "ButtonUnmaskSwapField"):
        self.f = field_ref
        self.last_merge_idx = 0

    def check(self, obs, step: int) -> Check:
        f = self.f
        if f.phase not in ("approach", "grasp") or f.active_tid is None:
            return Check(OK)
        tr = f.tracker.tracks.get(f.active_tid)
        if tr is None:
            return Check(BROKEN, "target track missing")
        # Check if a new merge event directly involved our active target track
        if len(f.tracker.merges) > self.last_merge_idx:
            new_m = f.tracker.merges[self.last_merge_idx:]
            self.last_merge_idx = len(f.tracker.merges)
            for m in new_m:
                if f.active_tid in m.get("tids", []):
                    return Check(BROKEN, f"merge involving target tid={f.active_tid} ({m.get('colors')})", data=m)
        # While gripper is descending directly onto container (z < 0.165), robot masks it -> OK
        if float(obs.p[2]) < 0.165 and float(np.linalg.norm(obs.p[:2] - tr.xy)) < 0.085:
            return Check(OK)
        if tr.miss >= 18:
            return Check(UNKNOWN, f"target tid={f.active_tid} unseen for {tr.miss} steps ({tr.occluded_by})")
        return Check(OK)

    def resolve(self, window) -> Optional[Resolution]:
        f = self.f
        tr = f.tracker.tracks.get(f.active_tid) if f.active_tid is not None else None
        # If target is cleanly visible again and no competing track is within 7 cm, resolve mechanically
        if tr is not None and tr.miss == 0:
            near_other = [
                otr for tid, otr in f.tracker.tracks.items()
                if tid != tr.tid and not otr.picked and float(np.linalg.norm(otr.xy - tr.xy)) < 0.065
            ]
            if not near_other and not any("merge" in str(c.why) for _, cd in window.checks for c in cd.values()):
                return Resolution(decided=True, value=tr.tid, how="evidence:reacquired_clean")
        return None

    def best_guess(self, window) -> Optional[Resolution]:
        return Resolution(decided=True, value=self.f.active_tid, how="best_guess:tracker", uncertain=True)


class ButtonUnmaskSwapField:
    """Task field for ButtonUnmaskSwap (original RoboMME and RoboMME-Plus)."""

    def __init__(self, ctx, tracker: ButtonUnmaskTracker, vlm_budget: VLMBudget, enable_vlm: bool = True):
        self.ctx = ctx
        self.tracker = tracker
        self.vlm = vlm_budget
        self.enable_vlm = enable_vlm
        self.log = ctx.log
        self.step_limit = int(ctx.step_limit or 1300)
        self.opts = dict(ctx.opts or {})
        self.front_K = ctx.reset.get("intrinsics")
        self.wrist_K = ctx.reset.get("wrist_K") or self.front_K

        self.target_colors = list(tracker.target_colors) or ["red"]
        self.pick_idx = 0
        self.active_tid: Optional[int] = None
        self.held_tid: Optional[int] = None
        self.locked_grasp_xy: Optional[np.ndarray] = None

        # Button press state
        self.buttons = [np.asarray(b, dtype=float).copy() for b in tracker.buttons]
        if len(self.buttons) < 2:
            defaults = [np.array([-0.19, 0.08]), np.array([-0.18, -0.10])]
            for d in defaults:
                if len(self.buttons) >= 2:
                    break
                if all(np.linalg.norm(d - b) > 0.06 for b in self.buttons):
                    self.buttons.append(d)
        self.btn_idx = 0
        self.btn_refined = [False, False]
        self.btn_pressed = [False, False]
        self.btn_tops = list(tracker.button_tops)
        while len(self.btn_tops) < len(self.buttons):
            self.btn_tops.append(0.033)
        self.btn_contact_streak = 0
        self.btn_stall_streak = 0
        self.put_stall_streak = 0
        self.prev_z = 0.52
        self.prev_finger = 0.040

        # Phase state machine:
        # btn_hover -> btn_down -> btn_up -> observe -> approach -> grasp -> lift -> put_down -> put_open -> put_up -> done
        self.phase = "btn_hover"
        self.phase_step = 0
        self.continuous_motion = False
        self.settle_cap = min(310, max(210, int(self.step_limit * 0.24)))

        # Grasp hover & retry bookkeeping
        self.grasp_chunks = 0
        self.grasp_z_pre = 0.130
        self.grasp_xy_offset = np.zeros(2, dtype=float)
        self.grasp_z_delta = 0.0
        self.grasp_approach_name = "center"
        self.grasp_hold_streak = 0
        self.grasp_empty_streak = 0
        self.grasp_retry_count = 0
        self.field_grasp_active = False
        self.field_grasp_close = False
        self.grasp_contact_stall = 0
        self.lift_hold_streak = 0
        self.put_xy: Optional[np.ndarray] = None
        self.put_open_streak = 0
        self.approach_lock_streak = 0
        self.vlm_verified_picks: set[int] = set()
        self.pillar_vlm_calls = 0
        self.fc = FailureCounter(reperceive_after=2, give_up_after=5, log=self.log)

        self._changed = False
        self._stage = self._build_stage()

        # Premise monitor
        reserve = int(self.opts.get("reserve_steps", 180))
        self._pending_premise_events: list[str] = []
        self.monitor = PremiseMonitor(
            [TargetTrackPremise(self)],
            step_limit=self.step_limit,
            reserve=reserve,
            quiet=5,
            quiet_max=14,
            rebuild=self._rebuild_from_window,
            on_resolved=self._on_premise_resolved,
            log=self.log,
            trace=ctx.trace,
        )

    def _on_premise_resolved(self, name: str, r: Resolution):
        if r is not None and r.decided and isinstance(r.value, int) and r.value in self.tracker.tracks:
            if r.value != self.active_tid:
                self.active_tid = r.value
                self.locked_grasp_xy = None
                self._stage = self._build_stage()
                self._changed = True
                self._pending_premise_events.append(f"premise_resolved({name})->tid={r.value} ({r.how})")

    # ------------------------------------------------------------------ VLM rebuild / verification
    def _project_candidates_front(self, obs) -> list[tuple[int, list[int], np.ndarray]]:
        """Project active tracked containers onto the front camera image for VLM numbering."""
        cands = []
        K = self.front_K if self.front_K is not None else np.array([[128.0, 0, 128.0], [0, 128.0, 128.0], [0, 0, 1.0]])
        ext = obs.extrinsic
        pts = []
        tids = []
        for tid, tr in sorted(self.tracker.tracks.items()):
            if tr.picked:
                continue
            pts.append([float(tr.xy[0]), float(tr.xy[1]), self.tracker.table_z + 0.045])
            tids.append(tid)
        if not pts:
            return []
        uv = pg.project(np.array(pts, dtype=float), ext, K)
        H, W = obs.rgb.shape[:2]
        for tid, (u, v) in zip(tids, uv):
            if not (np.isfinite(u) and np.isfinite(v)):
                continue
            ui, vi = int(round(u)), int(round(v))
            if 0 <= ui < W and 0 <= vi < H:
                bb = [max(0, ui - 11), max(0, vi - 11), min(W - 1, ui + 11), min(H - 1, vi + 11)]
                cands.append((tid, bb, self.tracker.tracks[tid].xy.copy()))
        return cands

    def _entry_uv_for_track(self, tid: int, step_entry: int, ext) -> Optional[tuple[int, int]]:
        tr = self.tracker.tracks.get(tid)
        if tr is None or not tr.history:
            return None
        # Find recorded xy closest to step_entry
        best = min(tr.history, key=lambda h: abs(h[0] - step_entry))
        K = self.front_K if self.front_K is not None else np.array([[128.0, 0, 128.0], [0, 128.0, 128.0], [0, 0, 1.0]])
        uv = pg.project(np.array([[best[1][0], best[1][1], self.tracker.table_z + 0.045]]), ext, K)[0]
        if np.all(np.isfinite(uv)):
            return (int(round(uv[0])), int(round(uv[1])))
        return None

    def _run_vlm_disambiguate(self, obs, reason: str, target_tid: Optional[int] = None, target_col: Optional[str] = None) -> Optional[int]:
        tid_use = self.active_tid if target_tid is None else target_tid
        if not self.enable_vlm or tid_use is None:
            return None
        # Only use saved pillar_crossings window if RECENT (<=26 steps old) so frames stay 100% continuous (NO jump-cuts!)
        saved = self.tracker.pillar_crossings.pop(tid_use, None)
        if saved is not None:
            other_id = saved.get("other")
            if other_id is not None:
                self.tracker.pillar_crossings.pop(other_id, None)
        if saved is not None and (obs.step - int(saved.get("step", -999))) <= 26:
            # Build continuous window from rgb_ring spanning before crossing through current step
            t0_w = max(0, int(saved["step"]) - 16)
            win = [(s, im) for s, im in self.tracker.rgb_ring if s >= t0_w]
            if len(win) < 3 and len(saved.get("frames") or []) >= 3:
                win = list(saved["frames"])
            if saved.get("reason"):
                reason = f"{reason} ({saved['reason']})"
        else:
            win = self.tracker.rgb_ring[-28:]
        if len(win) < 3:
            return None
        # Hard guard: never pass a discontinuous window (>38 steps span or >20 step gap at tail)
        if obs.step - win[-1][0] > 20:
            win = self.tracker.rgb_ring[-28:]
        elif win[-1][0] < obs.step:
            win = list(win) + [(obs.step, obs.rgb.copy())]
        if len(win) < 3:
            return None
        entry_step = win[0][0]
        entry_uv = self._entry_uv_for_track(tid_use, entry_step, obs.extrinsic)
        cands = self._project_candidates_front(obs)
        if len(cands) < 2:
            return None
        col = target_col or self.target_colors[min(self.pick_idx, len(self.target_colors) - 1)]
        conf, best_tid, ranked, why = vlm_disambiguate_container(
            self.vlm, win, entry_uv, obs.rgb, cands, target_color=col, event_desc=reason, log=self.log
        )
        if conf and best_tid is not None and best_tid in self.tracker.tracks:
            if best_tid != tid_use:
                self.log(f"VLM disambig switched target {col}: tid {tid_use} -> {best_tid} ({why})")
                old_tr = self.tracker.tracks.get(tid_use)
                new_tr = self.tracker.tracks[best_tid]
                if old_tr is not None:
                    old_tr.color, new_tr.color = new_tr.color, old_tr.color
                if tid_use == self.active_tid:
                    self.active_tid = best_tid
                    self.locked_grasp_xy = None
            return best_tid
        return None

    def _check_live_pillar_crossings(self, obs, ev: list[str]):
        """Resolve pillar close-pass crossings immediately after exit on 100% continuous frames."""
        if not self.enable_vlm or self.pillar_vlm_calls >= 2:
            return
        if self.phase not in ("observe", "approach"):
            return
        rem_colors = set(self.target_colors[self.pick_idx:])
        for tid in list(self.tracker.pillar_crossings.keys()):
            rec = self.tracker.pillar_crossings.get(tid)
            if rec is None:
                continue
            age = obs.step - int(rec.get("step", -999))
            if age > 26:
                self.tracker.pillar_crossings.pop(tid, None)
                continue
            if age < 4:
                continue
            tr = self.tracker.tracks.get(tid)
            oth = self.tracker.tracks.get(rec.get("other"))
            if tr is None or tr.color not in rem_colors:
                continue
            if tr.miss == 0 and (oth is None or oth.miss == 0):
                self.pillar_vlm_calls += 1
                res = self._run_vlm_disambiguate(
                    obs,
                    reason=f"immediate post-pillar crossing verification for {tr.color}",
                    target_tid=tid,
                    target_col=tr.color,
                )
                ev.append(f"live_pillar_vlm({tr.color}, tid={tid}->res={res})")
                break

    def _rebuild_from_window(self, window, info) -> Optional[Resolution]:
        if not window.frames:
            return None
        _, last_o = window.frames[-1]
        why = "; ".join(f"{k}:{v}" for k, v in (info.get("reasons") or {}).items()) or "premise break"
        new_tid = self._run_vlm_disambiguate(last_o, reason=why)
        if new_tid is not None:
            return Resolution(decided=True, value=new_tid, how="model:vlm_disambig")
        return None

    # ------------------------------------------------------------------ Stage geometry construction
    def _current_target_xy(self) -> np.ndarray:
        if self.locked_grasp_xy is not None:
            return self.locked_grasp_xy.copy()
        if self.active_tid is not None and self.active_tid in self.tracker.tracks:
            return self.tracker.tracks[self.active_tid].xy.copy()
        return np.array([0.0, 0.0], dtype=float)

    def _target_prompt(self) -> str:
        col = self.target_colors[min(self.pick_idx, len(self.target_colors) - 1)]
        return f"first press both buttons on the table, then pick up the container hiding the {col} cube"

    def _build_stage(self) -> Stage:
        tz = self.tracker.table_z
        ph = self.phase
        if ph == "btn_hover":
            b = self.buttons[self.btn_idx]
            goal = np.array([b[0], b[1], tz + 0.145], dtype=float)
            return Stage(
                f"btn_hover_{self.btn_idx}",
                goal,
                [0.015, 0.015, 0.020],
                EMPTY_WS,
                _fresh_container_bumps(self.tracker, half_z=0.055),
                prompt=self.ctx.instruction,
                gripper=-1.0,
                transit_z=tz + 0.22,
                floor_z=tz + 0.02,
            )
        if ph == "btn_down":
            b = self.buttons[self.btn_idx]
            btop = self.btn_tops[self.btn_idx]
            # Adaptive push depth relative to measured button cap height (pushes cleanly past spring resistance)
            z_push = tz + max(0.016, btop - 0.016)
            goal = np.array([b[0], b[1], z_push], dtype=float)
            bumps = [] if self.phase_step >= 24 else _fresh_container_bumps(self.tracker, half_z=0.050, half_xy=0.032)
            return Stage(
                f"btn_down_{self.btn_idx}",
                goal,
                [0.008, 0.008, 0.015],
                EMPTY_WS,
                bumps,
                prompt=self.ctx.instruction,
                gripper=-1.0,
                transit_z=tz + 0.17,
                floor_z=tz + 0.012,
            )
        if ph == "btn_up":
            b = self.buttons[self.btn_idx]
            z_up = tz + (0.175 if self.btn_idx == 0 else 0.225)
            g_cmd = -1.0 if self.btn_idx == 0 else 1.0
            goal = np.array([b[0], b[1], z_up], dtype=float)
            return Stage(
                f"btn_up_{self.btn_idx}",
                goal,
                [0.015, 0.015, 0.015],
                EMPTY_WS,
                [],
                prompt=self.ctx.instruction,
                gripper=g_cmd,
                transit_z=z_up,
                floor_z=tz + 0.015,
            )
        if ph == "observe":
            # High overhead observation pose (z=0.39 m): wide wrist FOV looking straight down BEHIND tall front occluder!
            goal = np.array([-0.05, 0.0, tz + 0.39], dtype=float)
            return Stage(
                "observe_settle",
                goal,
                [0.02, 0.02, 0.02],
                EMPTY_WS,
                [],
                prompt=self.ctx.instruction,
                gripper=1.0,
                transit_z=tz + 0.39,
                floor_z=tz + 0.05,
            )
        if ph == "approach":
            txy = self._current_target_xy()
            # In continuous motion, apply velocity lead (~0.15s) and descend cleanly to z=0.125 once within 7.5 cm!
            # Note: z=0.125 is still 5.3 cm above all 7.2 cm containers (zero collision risk) and enters the catch zone!
            z_app = tz + 0.135
            if self.continuous_motion:
                tr = self.tracker.tracks.get(self.active_tid)
                if tr is not None and tr.miss == 0:
                    txy = txy + np.clip(tr.v, -0.25, 0.25) * 0.14
                    txy[0] = float(np.clip(txy[0], -0.36, 0.16))
                    txy[1] = float(np.clip(txy[1], -0.29, 0.29))
                if hasattr(self, "_last_p"):
                    d_xy = float(np.linalg.norm(self._last_p[:2] - txy))
                    z_app = (tz + 0.210) if d_xy > 0.075 else (tz + 0.124)
            goal = np.array([txy[0], txy[1], z_app], dtype=float)
            return Stage(
                f"approach_{self.pick_idx}",
                goal,
                [0.015, 0.015, 0.018],
                EMPTY_WS,
                _fresh_container_bumps(self.tracker, exclude_tid=self.active_tid, half_z=0.055, target_xy=txy),
                prompt=self._target_prompt(),
                gripper=1.0,
                transit_z=tz + 0.22,
                floor_z=tz + 0.05,
            )
        if ph == "grasp":
            ch = self.tracker.container_top
            txy = self._current_target_xy() + self.grasp_xy_offset
            if self.continuous_motion and self.locked_grasp_xy is None:
                tr = self.tracker.tracks.get(self.active_tid)
                if tr is not None and tr.miss == 0:
                    txy = tr.xy + np.clip(tr.v, -0.25, 0.25) * 0.10 + self.grasp_xy_offset
                    txy[0] = float(np.clip(txy[0], -0.36, 0.16))
                    txy[1] = float(np.clip(txy[1], -0.29, 0.29))
            z_goal = (tz + max(0.032, ch - 0.010 + self.grasp_z_delta)) if self.field_grasp_active else (tz + self.grasp_z_pre)
            goal = np.array([txy[0], txy[1], z_goal], dtype=float)
            ws = Workspace(
                centre=np.array([txy[0], txy[1], tz + 0.070], dtype=float),
                radius=0.048,
                z_max=tz + ch + 0.088,
                guard=0.35,
            )
            return Stage(
                f"grasp_{self.pick_idx}",
                goal,
                [0.012, 0.012, 0.015],
                ws,
                [] if self.field_grasp_active else _fresh_container_bumps(self.tracker, exclude_tid=self.active_tid, half_z=0.055, half_xy=0.035, weight=1.0),
                prompt=self._target_prompt(),
                gripper=-1.0 if self.field_grasp_close else 1.0,
                transit_z=tz + 0.19,
                floor_z=tz + (0.025 if self.grasp_z_delta < -0.005 else 0.045),
            )
        if ph == "lift":
            txy = self._current_target_xy()
            z_lift = tz + max(0.215, self.tracker.container_top + 0.145)
            goal = np.array([txy[0], txy[1], z_lift], dtype=float)
            return Stage(
                f"lift_{self.pick_idx}",
                goal,
                [0.015, 0.015, 0.015],
                EMPTY_WS,
                [],
                prompt=self._target_prompt(),
                gripper=-1.0,
                transit_z=z_lift + 0.01,
                floor_z=tz + 0.04,
            )
        if ph == "put_down":
            ch = self.tracker.container_top
            pxy = self.put_xy if self.put_xy is not None else self._current_target_xy()
            goal = np.array([pxy[0], pxy[1], tz + max(0.058, ch - 0.008)], dtype=float)
            return Stage(
                f"put_down_{self.pick_idx}",
                goal,
                [0.015, 0.015, 0.012],
                EMPTY_WS,
                [],
                prompt="put down the container",
                gripper=-1.0,
                transit_z=tz + 0.22,
                floor_z=tz + 0.055,
            )
        if ph == "put_open":
            pxy = self.put_xy if self.put_xy is not None else self._current_target_xy()
            goal = np.array([pxy[0], pxy[1], tz + 0.072], dtype=float)
            return Stage(
                f"put_open_{self.pick_idx}",
                goal,
                [0.015, 0.015, 0.015],
                EMPTY_WS,
                [],
                prompt="put down the container",
                gripper=1.0,
                transit_z=tz + 0.22,
                floor_z=tz + 0.058,
            )
        if ph == "put_up":
            pxy = self.put_xy if self.put_xy is not None else self._current_target_xy()
            goal = np.array([pxy[0], pxy[1], tz + 0.220], dtype=float)
            return Stage(
                f"put_up_{self.pick_idx}",
                goal,
                [0.015, 0.015, 0.015],
                EMPTY_WS,
                [],
                prompt="put down the container",
                gripper=1.0,
                transit_z=tz + 0.22,
                floor_z=tz + 0.058,
            )
        # done / hold
        p_hold = getattr(self, "_last_p", np.array([0.0, 0.0, tz + 0.22]))
        return Stage("done", p_hold, [0.02] * 3, EMPTY_WS, [], prompt=self.ctx.instruction, gripper=-1.0)

    def _set_phase(self, new_phase: str, ev: list[str], msg: str = ""):
        self.phase = new_phase
        self.phase_step = 0
        self._changed = True
        self._stage = self._build_stage()
        ev.append(f"phase->{new_phase}" + (f" ({msg})" if msg else ""))

    def _select_active_target(self, obs, ev: list[str]):
        col = self.target_colors[min(self.pick_idx, len(self.target_colors) - 1)]
        tr = self.tracker.find_track_for_color(col)
        if tr is None and self.tracker.tracks:
            # Memory-preserving fallback: pick nearest unpicked track if color somehow missing
            unp = [t for t in self.tracker.tracks.values() if not t.ever_picked]
            tr = unp[0] if unp else next(iter(self.tracker.tracks.values()))
            ev.append(f"warn: no exact track for {col}, fallback tid={tr.tid}")
        self.active_tid = tr.tid if tr is not None else None
        self.locked_grasp_xy = None
        self.grasp_chunks = 0
        self.grasp_z_pre = 0.130
        self.grasp_xy_offset = np.zeros(2, dtype=float)
        self.grasp_z_delta = 0.0
        self.grasp_approach_name = "center"
        self.grasp_hold_streak = 0
        self.grasp_empty_streak = 0
        self.grasp_retry_count = 0
        self.field_grasp_active = False
        self.field_grasp_close = False
        self.grasp_contact_stall = 0
        self.approach_lock_streak = 0
        if tr is not None:
            ev.append(f"target[{self.pick_idx}]={col} -> tid={tr.tid} xy={np.round(tr.xy, 3).tolist()}")

    def _pick_clear_putdown_xy(self, cur_xy: np.ndarray) -> np.ndarray:
        """Choose a putdown xy near cur_xy that doesn't collide with another container."""
        cands = [cur_xy]
        for r in (0.06, 0.10):
            for ang in np.linspace(0, 2 * np.pi, 8, endpoint=False):
                p = cur_xy + r * np.array([np.cos(ang), np.sin(ang)])
                if -0.34 <= p[0] <= 0.14 and -0.27 <= p[1] <= 0.27:
                    cands.append(p)
        def min_other_dist(p):
            ds = [
                float(np.linalg.norm(p - tr.xy))
                for tid, tr in self.tracker.tracks.items()
                if tid != self.held_tid and not tr.picked
            ]
            # Also stay away from buttons
            ds.extend(float(np.linalg.norm(p - b)) for b in self.buttons)
            return min(ds) if ds else 1.0
        if min_other_dist(cur_xy) >= 0.075:
            return cur_xy.copy()
        return max(cands, key=min_other_dist).copy()

    # ------------------------------------------------------------------ Runtime interface
    def stage(self) -> Stage:
        return self._stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def forced_plan(self, o):
        """Execute channel-potential stages (empty W_k) directly on field.py."""
        self._last_p = np.asarray(o.p, dtype=float).copy()
        if self.phase == "grasp":
            # Guided field grasp fallback: engages ONLY after pi0.5 stalls/flees (OOD pose) or on fast/OOD retry
            if self.field_grasp_active:
                self._stage = self._build_stage()
                n_st = 2 if self.continuous_motion else 3
                m_st = 0.014 if self.continuous_motion else 0.011
                pts, _ = correction_path(self._stage, o.p, n_st, max_step=m_st, budget=0.10)
                g_val = -1.0 if self.field_grasp_close else 1.0
                return {"name": f"field_grasp_{self.pick_idx}", "points": pts, "grippers": [g_val] * len(pts)}
            # Anti-hover open-gripper pre-positioning when pi0.5 hovers high without descending
            if self.grasp_chunks >= 2 and float(o.p[2]) > self.tracker.table_z + self.grasp_z_pre + 0.015:
                self._stage = self._build_stage()
                pts, _ = correction_path(self._stage, o.p, 6, max_step=0.012, budget=0.10)
                return {"name": f"pre_grasp_lower_{self.pick_idx}", "points": pts, "grippers": [1.0] * len(pts)}
            return None

        # Refresh stage geometry (live target xy in approach, bumps, etc.)
        self._stage = self._build_stage()
        ph = self.phase
        if ph in ("btn_hover", "btn_up", "observe", "put_up"):
            n_steps = 6
            max_step = 0.015 if ph != "observe" else 0.013
        elif ph == "btn_down":
            n_steps = 4
            max_step = 0.013
        elif ph == "approach":
            n_steps = 2 if self.continuous_motion else 4
            max_step = 0.016 if self.continuous_motion else 0.015
        elif ph in ("lift", "put_down"):
            n_steps = 5
            max_step = 0.012
        elif ph == "put_open":
            n_steps = 4
            max_step = 0.004
        else:
            n_steps = 4
            max_step = 0.005

        pts, _ = correction_path(self._stage, o.p, n_steps, max_step=max_step, budget=0.16)
        grip = float(self._stage.gripper if self._stage.gripper is not None else o.cmd_gripper)
        return {"name": f"channel_{ph}", "points": pts, "grippers": [grip] * len(pts)}

    def before_query(self, o):
        ev = []
        if self.phase == "grasp":
            self._stage = self._build_stage()
        return ev

    def on_decision(self, dec):
        if self.phase == "grasp":
            self.grasp_chunks += 1
            # If pi0.5 hovers for 2+ chunks without grasping, step open-gripper pre-grasp z down gently
            if self.grasp_chunks == 2:
                self.grasp_z_pre = 0.092
            elif self.grasp_chunks == 4:
                self.grasp_z_pre = 0.072

    def gripper(self, o, cmd: float) -> float:
        if self.phase in ("btn_hover", "btn_down", "lift", "put_down", "done"):
            return -1.0
        if self.phase == "btn_up":
            return -1.0 if self.btn_idx == 0 else (1.0 if float(o.p[2]) > self.tracker.table_z + 0.11 else -1.0)
        if self.phase in ("observe", "approach", "put_open", "put_up"):
            return 1.0
        if self.phase == "grasp":
            ch = self.tracker.container_top
            if self.field_grasp_active:
                return -1.0 if self.field_grasp_close else 1.0
            # Prevent premature closing above measured container rim (adaptive to container_top); inside range pi0.5 owns closure!
            if float(o.p[2]) > self.tracker.table_z + ch + 0.010:
                return 1.0
            return cmd
        return cmd

    def update(self, o) -> list[str]:
        ev = []
        self._last_p = np.asarray(o.p, dtype=float).copy()
        self.phase_step += 1
        tz = self.tracker.table_z

        # 1. Update 20 Hz multi-view occlusion-aware tracker every single step!
        self.tracker.update(
            step=o.step,
            front_rgb=o.rgb,
            front_depth=o.depth,
            front_ext=o.extrinsic,
            q=o.q,
            eef=o.p,
            finger=o.finger,
            wrist_rgb=o.wrist,
            wrist_depth=getattr(o, "wrist_depth", None),
            wrist_ext=getattr(o, "wrist_extrinsic", None),
            held_tid=self.held_tid,
        )

        # 2. Update premise monitor (checks target track health / merges) & immediate post-pillar VLM verification
        self.monitor.update(o, o.step)
        if self._pending_premise_events:
            ev.extend(self._pending_premise_events)
            self._pending_premise_events.clear()
        self._check_live_pillar_crossings(o, ev)

        # 3. Phase transitions
        p = o.p
        if self.phase == "btn_hover":
            b = self.buttons[self.btn_idx]
            d_xy = float(np.linalg.norm(p[:2] - b))
            # Refine button cap center from overhead wrist depth once directly above it!
            if not self.btn_refined[self.btn_idx] and d_xy < 0.035 and p[2] < tz + 0.21:
                wd = getattr(o, "wrist_depth", None)
                we = getattr(o, "wrist_extrinsic", None)
                if wd is not None and we is not None:
                    cxy, btop = refine_button_cap_xy(wd, we, _obs_wrist_K(o, self.wrist_K), b, tz, radius=0.055)
                    if float(np.linalg.norm(cxy - b)) < 0.030:
                        self.buttons[self.btn_idx] = cxy
                        if 0.018 <= btop <= 0.060:
                            self.btn_tops[self.btn_idx] = btop
                        b = cxy
                        ev.append(f"btn_{self.btn_idx}_wrist_refined={np.round(cxy, 4).tolist()} top={btop:.3f}")
                self.btn_refined[self.btn_idx] = True
            if (d_xy < 0.018 and p[2] <= tz + 0.165 and o.finger < 0.015) or self.phase_step >= 55:
                self.btn_contact_streak = 0
                self.btn_stall_streak = 0
                self._set_phase("btn_down", ev, f"btn={self.btn_idx} xy={np.round(b,3).tolist()}")

        elif self.phase == "btn_down":
            b = self.buttons[self.btn_idx]
            btop = self.btn_tops[self.btn_idx]
            d_xy = float(np.linalg.norm(p[:2] - b))
            dz = abs(float(p[2]) - self.prev_z)
            # One-shot physical press confirmation relative to measured button cap height
            if d_xy < 0.030 and p[2] <= tz + btop - 0.0055:
                self.btn_contact_streak += 1
            elif d_xy < 0.030 and p[2] <= tz + btop - 0.0025 and dz < 0.0006:
                self.btn_contact_streak += 1
            else:
                self.btn_contact_streak = 0

            # Never declare button pressed on timeout while still in mid-air (e.g. after a detour)
            if self.btn_contact_streak >= 3 or (self.phase_step >= 30 and p[2] <= tz + btop + 0.002) or self.phase_step >= 55:
                self.btn_pressed[self.btn_idx] = True
                self._set_phase("btn_up", ev, f"btn={self.btn_idx} pressed z={p[2]:.4f}")

        elif self.phase == "btn_up":
            z_need = tz + (0.155 if self.btn_idx == 0 else 0.195)
            if p[2] >= z_need or self.phase_step >= 25:
                if self.btn_idx == 0:
                    self.btn_idx = 1
                    self._set_phase("btn_hover", ev, "next_btn=1")
                else:
                    self._set_phase("observe", ev, "both buttons pressed")

        elif self.phase == "observe":
            # Wait at high overhead wrist-overview pose until containers settle OR settle_cap (continuous motion!)
            settled = self.tracker.covered and o.step >= 115 and self.tracker.is_scene_settled(min_still=14)
            # In original RoboMME (no movement until t=64, swaps end t=114..214), require ever_moved or t>=215
            if settled and (self.tracker.ever_moved or o.step >= 215):
                self.continuous_motion = False
                self._select_active_target(o, ev)
                self._set_phase("approach", ev, f"scene settled@{o.step}")
            elif self.tracker.covered and o.step >= self.settle_cap:
                self.continuous_motion = not self.tracker.is_scene_settled(min_still=6)
                self._select_active_target(o, ev)
                self._set_phase("approach", ev, f"cap@{o.step} continuous={self.continuous_motion}")
            elif not self.tracker.covered and o.step >= self.settle_cap + 60:
                self._select_active_target(o, ev)
                self._set_phase("approach", ev, f"uncovered_cap@{o.step}")

        elif self.phase == "approach":
            if self.active_tid is None:
                self._select_active_target(o, ev)
            # Proactive VLM check before committing to pick ONLY if a RECENT (<26 steps) merge/crossing affected this target
            if self.pick_idx not in self.vlm_verified_picks and self.active_tid is not None:
                pc = self.tracker.pillar_crossings.get(self.active_tid)
                recent_pc = (pc is not None and (o.step - int(pc.get("step", -999))) <= 26)
                recent_merge = any(
                    self.active_tid in m.get("tids", []) and (o.step - int(m.get("step", -999))) <= 26
                    for m in self.tracker.merges
                )
                if (recent_pc or recent_merge) and self.enable_vlm:
                    self.vlm_verified_picks.add(self.pick_idx)
                    self._run_vlm_disambiguate(o, reason=f"pre-pick verification after recent occlusion crossing for pick {self.pick_idx}")
                    self._stage = self._build_stage()
            txy = self._current_target_xy()
            d_xy = float(np.linalg.norm(p[:2] - txy))
            tr = self.tracker.tracks.get(self.active_tid)
            t_spd = float(np.linalg.norm(tr.v)) if tr is not None else 0.0
            xy_tol = 0.032 if self.continuous_motion else 0.025
            z_hi = (tz + 0.140) if self.continuous_motion else (tz + 0.155)
            if d_xy < xy_tol and tz + 0.110 <= p[2] <= z_hi and o.finger >= 0.032:
                self.approach_lock_streak += 1
            else:
                self.approach_lock_streak = 0

            ready_steps = 2 if not self.continuous_motion else 3
            if self.approach_lock_streak >= ready_steps or (self.phase_step >= (90 if not self.continuous_motion else 130) and o.finger >= 0.030):
                self.grasp_chunks = 0
                self.grasp_z_pre = 0.130
                self.grasp_hold_streak = 0
                self.grasp_empty_streak = 0
                self.grasp_contact_stall = 0
                self.field_grasp_close = False
                # Lock static target xy cleanly BEFORE descending into front-camera gripper occlusion!
                if not self.continuous_motion and tr is not None:
                    self.locked_grasp_xy = tr.xy.copy()
                # Engage guided field grasp immediately on retry for fast-moving, OOD rear-workspace, or low_z fallen containers
                self.field_grasp_active = bool(
                    self.grasp_retry_count >= 1 and (self.continuous_motion or float(txy[0]) < -0.14 or self.grasp_z_delta < -0.005)
                )
                self._set_phase("grasp", ev, f"aligned d={d_xy:.3f}m z={p[2]:.3f}m field_grasp={self.field_grasp_active}")

        elif self.phase == "grasp":
            ch = self.tracker.container_top
            tr = self.tracker.tracks.get(self.active_tid)
            # In continuous motion, re-approach if target drifts far before descent.
            # Lock grasp xy cleanly BEFORE descending below z=0.126 (where wrist camera turns off and
            # robot-masking shifts front-only centroid +1.6 cm in +x!) whenever the target has slowed/stopped!
            if tr is not None and self.locked_grasp_xy is None:
                d_live = float(np.linalg.norm(p[:2] - tr.xy))
                v_live = float(np.linalg.norm(tr.v))
                if (p[2] <= tz + 0.127 and d_live < 0.035 and v_live < 0.055) or (
                    (self.field_grasp_close or p[2] <= tz + ch + 0.004) and d_live < 0.040
                ):
                    self.locked_grasp_xy = tr.xy.copy()
                    ev.append(f"lock_grasp_xy={np.round(self.locked_grasp_xy, 3).tolist()}")
                elif self.continuous_motion and p[2] > tz + ch + 0.035 and d_live > 0.055:
                    self._set_phase("approach", ev, f"target drifted d={d_live:.3f}m -> re-approach")
                    self.prev_z = float(p[2])
                    self.prev_finger = float(o.finger)
                    return ev

            # Policy-first fallback: if pi0.5 stalls/flees above rim after 26 steps (e.g. OOD rear workspace), engage guided field grasp!
            # In continuous motion, only engage if target track is actively visible and aligned (never descend onto a stale track!)
            can_field_grasp = (not self.continuous_motion) or (
                tr is not None and tr.miss == 0 and float(np.linalg.norm(p[:2] - tr.xy)) < 0.042
            )
            if not self.field_grasp_active and self.phase_step >= 26 and p[2] > tz + ch + 0.015 and can_field_grasp:
                self.field_grasp_active = True
                self.field_grasp_close = False
                if tr is not None and self.locked_grasp_xy is None and float(np.linalg.norm(tr.v)) < 0.055:
                    self.locked_grasp_xy = tr.xy.copy()
                    ev.append(f"lock_grasp_xy={np.round(self.locked_grasp_xy, 3).tolist()}")
                self._changed = True
                self._stage = self._build_stage()
                ev.append(f"engage_field_grasp(pi05 stalled at z={p[2]:.3f})")

            if self.field_grasp_active and not self.field_grasp_close:
                txy_g = self._current_target_xy() + self.grasp_xy_offset
                if self.continuous_motion and self.locked_grasp_xy is None and tr is not None and tr.miss == 0:
                    txy_g = tr.xy + np.clip(tr.v, -0.25, 0.25) * 0.06 + self.grasp_xy_offset
                d_g = float(np.linalg.norm(p[:2] - txy_g))
                dz = abs(float(p[2]) - self.prev_z)
                z_close_thr = tz + max(0.038, ch - 0.001 + self.grasp_z_delta)
                if p[2] <= z_close_thr + 0.009 and dz < 0.0012:
                    self.grasp_contact_stall += 1
                else:
                    self.grasp_contact_stall = 0
                if (p[2] <= z_close_thr and d_g <= 0.028) or (self.grasp_contact_stall >= 3 and d_g <= 0.032):
                    self.field_grasp_close = True
                    if tr is not None and self.locked_grasp_xy is None:
                        self.locked_grasp_xy = txy_g.copy()
                    self._changed = True
                    self._stage = self._build_stage()
                    ev.append(f"field_grasp_close(z={p[2]:.3f} d={d_g:.3f})")

            # Detect successful grasp: fingers STOPPED against container walls (up to 0.0335 for 45-deg rotated containers)
            df = abs(float(o.finger) - self.prev_finger)
            if 0.012 <= o.finger <= 0.0335 and df < 0.0020 and p[2] <= tz + ch + 0.014:
                self.grasp_hold_streak += 1
            else:
                self.grasp_hold_streak = 0

            # Detect empty close (fingers pinched shut < 0.008 m after descending!)
            if self.phase_step >= 10 and o.finger < 0.008 and p[2] <= tz + ch + 0.022:
                self.grasp_empty_streak += 1
            else:
                self.grasp_empty_streak = 0

            if self.grasp_hold_streak >= 4:
                self.held_tid = self.active_tid
                self.lift_hold_streak = 0
                self._set_phase("lift", ev, f"grasp confirmed f={o.finger:.4f} z={p[2]:.3f}")
            elif self.grasp_empty_streak >= 4 or self.phase_step >= 105:
                why = "empty_close" if self.grasp_empty_streak >= 4 else "grasp_timeout"
                self.grasp_retry_count += 1
                act = self.fc.fail(str(self.active_tid), approach=self.grasp_approach_name, why=why)
                nxt = self.fc.next_approach(str(self.active_tid), ["center", "low_z", "back_x", "fwd_x", "left_y", "right_y"])
                off_map = {
                    "center": (np.array([0.0, 0.0]), 0.0),
                    "low_z": (np.array([0.0, 0.0]), -0.026),
                    "back_x": (np.array([-0.008, 0.0]), 0.0),
                    "fwd_x": (np.array([0.008, 0.0]), 0.0),
                    "left_y": (np.array([0.0, 0.008]), 0.0),
                    "right_y": (np.array([0.0, -0.008]), 0.0),
                }
                self.grasp_approach_name = nxt or "center"
                self.grasp_xy_offset, self.grasp_z_delta = off_map.get(self.grasp_approach_name, (np.zeros(2), 0.0))
                ev.append(f"grasp_retry({why}, act={act}, next={self.grasp_approach_name}, retry={self.grasp_retry_count})")
                self.locked_grasp_xy = None
                self.field_grasp_active = False
                self.field_grasp_close = False
                # Only call VLM reperceive on grasp failure if tracker actually had an unresolved merge/crossing/loss!
                had_ambiguity = (
                    self.active_tid in self.tracker.pillar_crossings
                    or any(self.active_tid in m.get("tids", []) for m in self.tracker.merges)
                    or (tr is not None and tr.miss >= 5)
                )
                if act == "reperceive" and self.enable_vlm and had_ambiguity:
                    self._run_vlm_disambiguate(o, reason=f"2 failed grasps ({why}) with prior track ambiguity")
                self._set_phase("approach", ev, f"retry after {why} ({nxt})")

        elif self.phase == "lift":
            # Watch for slip during lift
            if o.finger < 0.008 and p[2] > tz + 0.095:
                self.held_tid = None
                self.locked_grasp_xy = None
                self.fc.fail(str(self.active_tid), approach="lift", why="slipped_during_lift")
                self._set_phase("approach", ev, "slipped during lift -> retry")
            else:
                if p[2] >= tz + 0.185 and 0.010 <= o.finger <= 0.035:
                    self.lift_hold_streak += 1
                else:
                    self.lift_hold_streak = 0
                if self.lift_hold_streak >= 4 or self.phase_step >= 45:
                    if self.pick_idx + 1 >= len(self.target_colors):
                        self._set_phase("done", ev, f"final pick {self.pick_idx} lifted z={p[2]:.3f}")
                    else:
                        self.put_xy = self._pick_clear_putdown_xy(p[:2])
                        self._set_phase("put_down", ev, f"pick {self.pick_idx} lifted -> putdown {np.round(self.put_xy,3).tolist()}")

        elif self.phase == "put_down":
            dz = abs(float(p[2]) - self.prev_z)
            ch = self.tracker.container_top
            if p[2] <= tz + ch + 0.026 and dz < 0.0012 and self.phase_step >= 10:
                self.put_stall_streak += 1
            else:
                self.put_stall_streak = 0
            if p[2] <= tz + max(0.068, ch - 0.002) or self.put_stall_streak >= 4 or self.phase_step >= 35:
                self.put_open_streak = 0
                self.put_stall_streak = 0
                self._set_phase("put_open", ev, f"putdown reached z={p[2]:.3f}")

        elif self.phase == "put_open":
            if o.finger >= 0.033:
                self.put_open_streak += 1
            else:
                self.put_open_streak = 0
            if self.put_open_streak >= 3 or self.phase_step >= 16:
                # Release container back to tracker at current xy!
                if self.held_tid is not None and self.held_tid in self.tracker.tracks:
                    self.tracker.tracks[self.held_tid].xy = p[:2].copy()
                    self.tracker.tracks[self.held_tid].v = np.zeros(2, dtype=float)
                    self.tracker.tracks[self.held_tid].picked = False
                self.held_tid = None
                self._set_phase("put_up", ev, f"released f={o.finger:.4f}")

        elif self.phase == "put_up":
            if p[2] >= tz + 0.195 or self.phase_step >= 25:
                self.pick_idx += 1
                self._select_active_target(o, ev)
                self._set_phase("approach", ev, f"advance to pick {self.pick_idx}")

        self.prev_z = float(p[2])
        self.prev_finger = float(o.finger)
        return ev

    def ledger(self) -> dict:
        return {
            "phase": self.phase,
            "pick_idx": self.pick_idx,
            "target_colors": self.target_colors,
            "active_tid": self.active_tid,
            "btn_pressed": self.btn_pressed,
            "continuous_motion": self.continuous_motion,
            "tracker": {
                "covered": self.tracker.covered,
                "cover_step": self.tracker.cover_step,
                "n_tracks": len(self.tracker.tracks),
                "n_merges": len(self.tracker.merges),
                "max_speed": round(self.tracker.max_scene_speed, 3),
                "ever_had_tall": self.tracker.ever_had_tall,
            },
            "vlm": self.vlm.stats(),
            "retries": self.fc.summary(),
            "premises": self.monitor.ledger(),
        }


def build_plus(ctx):
    """Build the COMPASS2-High field for ButtonUnmaskSwap."""
    variant = os.environ.get("COMPASS_VARIANT", "plus").strip().lower()
    if variant == "policy":
        raise RuntimeError("policy floor arm requested via COMPASS_VARIANT=policy")
    enable_vlm = variant not in ("no_vlm", "novlm", "offline")

    p0 = ctx.reset
    front_K = p0.get("intrinsics")
    wrist_K = p0.get("wrist_K") or front_K
    tracker = ButtonUnmaskTracker(ctx.instruction, front_K=front_K, wrist_K=wrist_K, log=ctx.log)

    # Construct t=0 front and wrist plus_geo Frames from reset packet
    fr0 = pg.Frame(
        rgb=p0["rgb"],
        depth=p0["depth"],
        extrinsic=p0["extrinsic"],
        K=front_K,
        q=p0["joints"],
        eef=p0["eef"][:3] if p0.get("eef") is not None else None,
        finger=p0["finger"],
        cam="front",
        step=0,
    )
    wr0 = None
    if p0.get("wrist") is not None and p0.get("wrist_depth") is not None and p0.get("wrist_extrinsic") is not None:
        wr0 = pg.Frame(
            rgb=p0["wrist"],
            depth=p0["wrist_depth"],
            extrinsic=p0["wrist_extrinsic"],
            K=wrist_K,
            q=p0["joints"],
            eef=p0["eef"][:3] if p0.get("eef") is not None else None,
            finger=p0["finger"],
            cam="wrist",
            step=0,
        )

    tracker.init_from_frame0(fr0, wr0)

    # Setup VLM budget (effort="high", timeout=110s, max_calls=6)
    max_calls = int(ctx.opts.get("max_model_calls", 6))
    vlm_budget = VLMBudget(
        max_calls=max_calls,
        max_seconds=380.0,
        timeout=110,
        effort="high",
        cache_dir=Path(ctx.out) / "vlm_calls",
    )

    # Evidence self-checks on t=0 cubes & buttons
    if tracker.cubes:
        cube_dicts = [{"colour": {"name": c.color}, "area": c.area_cm2 * 1e-4, "xy": c.xy} for c in tracker.cubes]
        ev_cubes = ec.Evidence(
            cube_dicts,
            ec.count_plausible(len(tracker.cubes), lo=len(tracker.target_colors), hi=20, what="cubes"),
            ec.colours_found(cube_dicts, tracker.target_colors),
            ec.sizes_consistent([c.area_cm2 for c in tracker.cubes], rel_tol=0.8, what="cube_areas"),
        )
        # Proactive high-effort VLM binding whenever:
        # (a) scene is cluttered (>= 5 cubes, e.g. all Plus easy/medium/hard), OR
        # (b) tall occluder is present, OR
        # (c) any evidence self-check fails, OR
        # (d) any target color appears multiple times / is ambiguous (yellow/orange/purple/etc.)
        col_counts = {}
        for c in tracker.cubes:
            col_counts[canon_color(c.color)] = col_counts.get(canon_color(c.color), 0) + 1
        has_dup_or_ambig = any(
            col_counts.get(tc, 0) != 1 or tc in ("orange", "yellow", "purple", "magenta", "pink", "brown", "white", "grey")
            for tc in tracker.target_colors
        )
        need_vlm_t0 = enable_vlm and (
            len(tracker.cubes) >= 4
            or tracker.ever_had_tall
            or tracker.lighting_shifted
            or ev_cubes.uncertain
            or has_dup_or_ambig
        )
        ctx.log(
            f"t0 evidence: ok={ev_cubes.ok} reasons={ev_cubes.reasons} n_cubes={len(tracker.cubes)} "
            f"tall={tracker.ever_had_tall} light_shift={tracker.lighting_shifted} need_vlm_t0={need_vlm_t0}"
        )
        if need_vlm_t0:
            ok_v, v_cols, v_map, v_why = vlm_bind_initial_cubes(
                vlm_budget, ctx.instruction, tracker.cubes, p0["rgb"], p0.get("wrist"), log=ctx.log
            )
            if ok_v and v_map:
                if v_cols:
                    tracker.target_colors = v_cols
                tracker.apply_vlm_cube_binding(v_map)
                ctx.log(f"t0 VLM binding applied: order={tracker.target_colors} map={v_map} ({v_why})")
            else:
                ctx.log(f"t0 VLM binding not applied (ok={ok_v}: {v_why}); keeping geometry+color binding")

    return ButtonUnmaskSwapField(ctx, tracker, vlm_budget, enable_vlm=enable_vlm)


SPEC = TaskSpec(
    name="ButtonUnmaskSwap",
    build_plus="tasks.button_unmask_swap_plus:build_plus",
    robot="gripper",
    skill="button_unmask_swap",
    injector="tools.button_unmask_swap.inject:make_injector",
    opts={"max_model_calls": 6, "reserve_steps": 180},
)
