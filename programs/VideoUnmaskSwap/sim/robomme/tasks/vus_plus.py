"""COMPASS2-High task field for RoboMME-Plus VideoUnmaskSwap.

Architecture:
  - Unified multi-view (front + wrist) unmask/cover detection (handles Plus spawn-then-cover,
    original RoboMME lift-and-drop, tall front occluders, and staggered unmasks).
  - Proactive unbiased effort='high' VLM verification for initial cube color binding & instruction parsing
    on cluttered/occluded/tinted/non-RGB scenes, plus dense local event-window VLM verification on
    tracking ambiguity windows (degrades cleanly via FallbackLadder when broker is absent).
  - Occlusion-aware, count-conserving fused front+wrist height-grid container tracker continuing
    seamlessly from conditioning video through early live execution motion until settled.
  - Pure field.py channel-potential stages (wait_settle, approach, pregrasp_lower, lift, putdown, retreat)
    with policy-owned contact grasping inside tight guarded W_k, fresh per-stage non-target bumps
    (containers + tall occluders), closed-loop millimeter re-centering, slip/empty-grasp recovery
    (FailureCounter), and PremiseMonitor.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from field import Bump, Stage, Workspace
from tasks import evidence_check as ec
from tasks.answer_sheet import Answer
from tasks.plus_retry import FailureCounter, FallbackLadder
from tasks.premises import BROKEN, OK, UNKNOWN, Check, Premise, PremiseMonitor, Resolution
from tasks.registry import TaskSpec
from tasks import vus_perception as vp

SPEC = TaskSpec(
    name="VideoUnmaskSwap",
    build_plus="tasks.vus_plus:build_plus",
    skill="vus",
    injector="tools.vus.inject:make",
    opts={"max_model_calls": 6, "reserve_steps": 140, "vlm_enabled": True},
)



def _quat_mul(q1, q2):
    w1, x1, y1, z1 = [float(v) for v in q1]
    w2, x2, y2, z2 = [float(v) for v in q2]
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=float)


def _yaw_quat(yaw: float):
    import math
    return np.array([math.cos(yaw * 0.5), 0.0, 0.0, math.sin(yaw * 0.5)], dtype=float)

# ---------------------------------------------------------------------------------------------------------
# Premises
# ---------------------------------------------------------------------------------------------------------
class ContainersSettledPremise(Premise):
    """Checks that containers remain stationary while we are not in wait_settle."""
    name = "containers_settled"
    cost = 0
    stale_after = None

    def __init__(self, field_ref):
        self.f = field_ref
        self._moving_streak = 0

    def check(self, o, step):
        if self.f.phase == "wait_settle" or self.f.dynamic_mode:
            self._moving_streak = 0
            return Check(OK)
        # Only check while arm is high and clear of containers (not holding/moving a container!)
        if self.f.phase not in ("approach", "retreat") or float(o.p[2]) < 0.165:
            self._moving_streak = 0
            return Check(OK)
        if self.f.last_bg_moved_cnt >= 2:
            self._moving_streak += 1
        else:
            self._moving_streak = 0
        if self._moving_streak >= 4:
            return Check(BROKEN, f"background containers moved ({self.f.last_bg_moved_cnt} bins)")
        return Check(OK)

    def resolve(self, window):
        return Resolution(True, "reenter_wait_settle", "mechanical:track_resumed_motion")

    def best_guess(self, window):
        return Resolution(True, "reenter_wait_settle", "best_guess:retrack")


class TargetPresentPremise(Premise):
    """Checks that the current target container is still detected near its tracked xy during approach."""
    name = "target_present"
    cost = 0
    stale_after = None

    def __init__(self, field_ref):
        self.f = field_ref
        self._miss_streak = 0

    def check(self, o, step):
        if self.f.phase != "approach" or float(o.p[2]) < 0.145:
            self._miss_streak = 0
            return Check(OK)
        tid = self.f.current_tid()
        if tid is None or tid not in self.f.tracker.tracks:
            return Check(BROKEN, "no active target track")
        tr = self.f.tracker.tracks[tid]
        if tr.unseen >= 6:
            self._miss_streak += 1
            if self._miss_streak >= 3:
                return Check(BROKEN, f"target track {tid} unseen for {tr.unseen} steps")
            return Check(UNKNOWN, "briefly unseen")
        self._miss_streak = 0
        return Check(OK)

    def resolve(self, window):
        tid = self.f.current_tid()
        if tid is not None and tid in self.f.tracker.tracks:
            return Resolution(True, self.f.tracker.tracks[tid].xy.tolist(), "mechanical:tracker_xy")
        return None

    def best_guess(self, window):
        tid = self.f.current_tid()
        xy = self.f.tracker.tracks[tid].xy.tolist() if (tid is not None and tid in self.f.tracker.tracks) else [0.0, 0.0]
        return Resolution(True, xy, "best_guess:keep_tracked_xy")


# ---------------------------------------------------------------------------------------------------------
# VideoUnmaskSwap Field
# ---------------------------------------------------------------------------------------------------------
class VideoUnmaskSwapField:
    """Staged potential field + live fused front/wrist tracker for VideoUnmaskSwap."""

    APPROACH_OFFSETS = ((0.0, 0.0), (0.007, 0.0), (-0.007, 0.0), (0.0, 0.007), (0.0, -0.007))

    def __init__(self, ctx, tracker: vp.ContainerTracker, pick_groups: list[dict],
                 meta_summary: dict, ladder: FallbackLadder):
        self.ctx = ctx
        self.log = ctx.log
        self.tracker = tracker
        self.pick_groups = pick_groups       # [{"color": str, "pick_all": bool, "tids": [int]}]
        self.meta_summary = meta_summary
        self.ladder = ladder

        self.step_limit = int(ctx.step_limit or 1200)
        self.reserve = int(ctx.opts.get("reserve_steps", 140))
        self.fc = FailureCounter(reperceive_after=2, give_up_after=5, log=ctx.log)

        # Ordered flat pick plan: list of (tid, color) built/updated upon settle
        self.pick_plan: list[tuple[int, str]] = self._build_flat_plan(ref_xy=np.array([0.0, 0.0]))
        self.pick_idx = 0
        self.picked_tids: set[int] = set()

        # Motion & settling state
        self.p_hold = np.asarray(ctx.episode.obs.p, dtype=float).copy()
        self.phase = "wait_settle"
        self.phase_steps = 0
        self.still_streak = 0
        self.wait_total_steps = 0
        self.dynamic_mode = False
        self.last_max_move = 0.0
        self.last_med_move = 0.0
        self.last_moved_cnt = 0
        self.last_max_win_disp = 0.0
        self.last_moved_win_cnt = 0
        self.last_bg_moved_cnt = 0
        self.settle_step: int | None = None

        # Grasp / lift / putdown state
        self.grasp_confirm_streak = 0
        self._grasp_lift_streak = 0
        self._grasp_min_z = 1.0
        self._prev_finger = 0.04
        self.empty_close_streak = 0
        self.bare_cube_streak = 0
        self.slip_streak = 0
        self.lift_hold_streak = 0
        self.release_open_streak = 0
        self.hover_assisted = False
        self.offset_idx = 0
        self.target_xy = np.zeros(2, dtype=float)
        self._orig_home_quat = np.asarray(getattr(ctx.episode, "home_quat", np.array([0.0, 1.0, 0.0, 0.0])), dtype=float).copy()
        self.track_obb_xy: dict[int, np.ndarray] = {}
        self.track_obb_yaw: dict[int, float] = {}
        self._changed = False
        self._premise_rebuilt = False
        self._cur_stage: Stage | None = None

        # Keep base src_index offset for live execution steps
        self._src_base = int(self.tracker.last_src_t or 0) + 1
        self._live_steps = 0

        self.monitor = PremiseMonitor(
            [ContainersSettledPremise(self), TargetPresentPremise(self)],
            step_limit=self.step_limit,
            reserve=self.reserve,
            rebuild=self._rebuild,
            on_resolved=self._on_resolved,
            log=ctx.log,
            trace=ctx.trace,
        )
        self._cur_stage = self._build_stage()

    # ---- plan ordering
    def _build_flat_plan(self, ref_xy: np.ndarray) -> list[tuple[int, str]]:
        plan: list[tuple[int, str]] = []
        cur = np.asarray(ref_xy, dtype=float)
        used = set()
        for grp in self.pick_groups:
            col = grp["color"]
            cands = [t for t in grp["tids"] if t in self.tracker.tracks and t not in used]
            if not cands:
                continue
            if grp.get("pick_all", False) or len(cands) > 1:
                # Greedy nearest-neighbor order within an unordered multi-container group
                rem = list(cands)
                while rem:
                    nxt = min(rem, key=lambda k: float(np.linalg.norm(self.tracker.tracks[k].xy - cur)))
                    plan.append((nxt, col))
                    used.add(nxt)
                    cur = self.tracker.tracks[nxt].xy.copy()
                    rem.remove(nxt)
            else:
                nxt = cands[0]
                plan.append((nxt, col))
                used.add(nxt)
                cur = self.tracker.tracks[nxt].xy.copy()
        return plan

    def current_tid(self) -> int | None:
        if 0 <= self.pick_idx < len(self.pick_plan):
            return self.pick_plan[self.pick_idx][0]
        return None

    def current_color(self) -> str:
        if 0 <= self.pick_idx < len(self.pick_plan):
            return self.pick_plan[self.pick_idx][1]
        return "red"

    # ---- fresh per-stage bumps (NEVER shared across stages!)
    def _make_bumps(self, exclude_tid: int | None) -> list[Bump]:
        bumps: list[Bump] = []
        tz = float(self.tracker.table_z)
        ctop = float(self.tracker.cont_top)
        for k, tr in self.tracker.tracks.items():
            if k == exclude_tid:
                continue
            bumps.append(Bump(
                name=f"bin_{k}",
                centre=np.array([float(tr.xy[0]), float(tr.xy[1]), tz + ctop * 0.65], dtype=float),
                half=np.array([0.044, 0.044, ctop * 1.15], dtype=float),
                weight=1.0,
            ))
        for i, tb in enumerate(self.tracker.tall_boxes):
            tx, ty, rad, top, ln, wd = tb
            hx = max(ln * 0.5 + 0.038, rad)
            hy = max(wd * 0.5 + 0.038, rad)
            bumps.append(Bump(
                name=f"tall_{i}",
                centre=np.array([tx, ty, tz + top * 0.5], dtype=float),
                half=np.array([hx, hy, top * 0.55 + 0.03], dtype=float),
                weight=1.2,
            ))
        return bumps

    def _set_phase(self, new_phase: str, ev: list[str], msg: str | None = None):
        self.phase = new_phase
        self.phase_steps = 0
        self.grasp_confirm_streak = 0
        self._grasp_lift_streak = 0
        self._grasp_min_z = 1.0
        self.empty_close_streak = 0
        self.bare_cube_streak = 0
        self.slip_streak = 0
        self.lift_hold_streak = 0
        self.release_open_streak = 0
        if new_phase in ("approach", "wait_settle"):
            self.hover_assisted = False
        self._cur_stage = self._build_stage()
        self._changed = True
        if msg:
            ev.append(msg)

    def _fit_settled_obbs(self, o):
        """Fit exact top-face OBB center (TCP-calibrated) and yaw from overhead wrist depth at settle."""
        wd = getattr(o, "wrist_depth", None)
        we = getattr(o, "wrist_extrinsic", None)
        wK = getattr(o, "wrist_K", None)
        if wd is None or we is None:
            return
        ctop = float(self.tracker.cont_top)
        tz = float(self.tracker.table_z)
        for k, tr in self.tracker.tracks.items():
            c_xy, yaw = vp.fit_top_face_obb(wd, we, wK, tr.xy, cont_top=ctop, table_z=tz)
            if c_xy is not None:
                # Calibrate top-face wrist depth center to Panda TCP grasp center (-8mm x, -2mm y)
                self.track_obb_xy[k] = c_xy - np.array([0.008, 0.002], dtype=float)
                self.track_obb_yaw[k] = float(yaw)

    def _refit_target_obb(self, o, tid: int | None) -> bool:
        """Re-perceive a nudged/displaced target container from live overhead depth on retry."""
        if tid is None or tid not in self.tracker.tracks:
            return False
        ctop = float(self.tracker.cont_top)
        tz = float(self.tracker.table_z)
        wd = getattr(o, "wrist_depth", None)
        we = getattr(o, "wrist_extrinsic", None)
        wK = getattr(o, "wrist_K", None)
        fK = getattr(o, "intrinsics", None)
        tall_xyr = [(tb[0], tb[1], tb[2]) for tb in self.tracker.tall_boxes]
        hm = vp.build_height_grid(
            o.depth, o.extrinsic, wd, we, fK, wK,
            table_z=tz, h_lo=self.tracker.h_lo, h_hi=self.tracker.h_hi,
            tall_boxes=tall_xyr,
        )
        preds = [tr.xy for tr in self.tracker.tracks.values()]
        dets = vp.extract_dets_from_grid(hm, h_lo=self.tracker.h_lo, single_area=self.tracker.single_area, preds=preds)
        if not dets:
            return False
        ref_xy = self.tracker.tracks[tid].xy
        # Exclude detections clearly belonging to OTHER stationary tracks
        other_xys = [tr.xy for k, tr in self.tracker.tracks.items() if k != tid]
        best_xy = None
        best_d = 0.085
        for d in dets:
            dxy = np.array([d[0], d[1]], dtype=float)
            dist = float(np.linalg.norm(dxy - ref_xy))
            if dist < best_d:
                if other_xys and min(float(np.linalg.norm(dxy - ox)) for ox in other_xys) < 0.042 and dist > 0.032:
                    continue
                best_d = dist
                best_xy = dxy
        if best_xy is None:
            return False
        self.tracker.tracks[tid].xy = best_xy.copy()
        if wd is not None and we is not None:
            c_xy, yaw = vp.fit_top_face_obb(wd, we, wK, best_xy, cont_top=ctop, table_z=tz)
            if c_xy is not None:
                self.track_obb_xy[tid] = c_xy - np.array([0.008, 0.002], dtype=float)
                self.track_obb_yaw[tid] = float(yaw)
                self.target_xy = self.track_obb_xy[tid].copy()
                return True
        self.track_obb_xy.pop(tid, None)
        self.target_xy = best_xy.copy()
        return True

    def _apply_target_orientation(self, tid: int | None):
        if not hasattr(self.ctx.episode, "home_quat"):
            return
        if self.phase == "wait_settle" or tid is None or tid not in self.track_obb_yaw:
            self.ctx.episode.home_quat = self._orig_home_quat.copy()
        else:
            yaw = float(self.track_obb_yaw[tid])
            self.ctx.episode.home_quat = _quat_mul(_yaw_quat(yaw), self._orig_home_quat)

    def _transit_z_for(self, target_xy: np.ndarray, base_z: float) -> float:
        tz = float(self.tracker.table_z)
        z = float(base_z)
        cur_xy = getattr(self, "_last_eef_xy", None)
        for tb in self.tracker.tall_boxes:
            tx, ty, rad, top, ln, wd = tb
            if cur_xy is not None:
                a = np.asarray(cur_xy, dtype=float)
                b = np.asarray(target_xy, dtype=float)
                ab = b - a
                denom = float(np.dot(ab, ab))
                t = float(np.clip(np.dot(np.array([tx, ty]) - a, ab) / denom, 0.0, 1.0)) if denom > 1e-6 else 0.0
                closest = a + t * ab
                d = float(np.linalg.norm(closest - np.array([tx, ty])))
                clear_r = max(rad, 0.5 * max(ln, wd)) + 0.085
                if d < clear_r:
                    z = max(z, tz + float(top) + 0.055)
        return z

    def _build_stage(self) -> Stage:
        tz = float(self.tracker.table_z)
        ctop = float(self.tracker.cont_top)
        approach_z = tz + max(0.135, ctop + 0.064)
        grasp_z = tz + max(0.095, ctop + 0.028)
        lift_z = tz + max(0.208, ctop + 0.134)
        putdown_z = tz + max(0.068, ctop - 0.002)
        retreat_z = tz + max(0.202, ctop + 0.128)
        transit_z = tz + max(0.225, ctop + 0.150)

        tid = self.current_tid()
        col = self.current_color()
        if tid is not None:
            if tid in self.track_obb_xy:
                self.target_xy = self.track_obb_xy[tid].copy()
            elif tid in self.tracker.tracks:
                self.target_xy = self.tracker.tracks[tid].xy.copy()
        self._apply_target_orientation(tid)
        dx, dy = self.APPROACH_OFFSETS[self.offset_idx % len(self.APPROACH_OFFSETS)]
        tx, ty = float(self.target_xy[0] + dx), float(self.target_xy[1] + dy)
        transit_z = self._transit_z_for(np.array([tx, ty], dtype=float), transit_z)
        prompt = f"pick up the container that hides the {col} cube"

        if self.phase == "wait_settle":
            g = self.p_hold.copy()
            return Stage(
                name="wait_settle",
                goal=g,
                sigma=np.array([0.005, 0.005, 0.005]),
                workspace=Workspace(g, radius=0.0, z_max=-1.0),
                bumps=[],
                prompt=prompt,
                gripper=1.0,
                transit_z=max(float(g[2]), 0.25),
            )

        if self.phase == "approach":
            g = np.array([tx, ty, approach_z], dtype=float)
            return Stage(
                name=f"approach_{self.pick_idx}_{col}",
                goal=g,
                sigma=np.array([0.010, 0.010, 0.012]),
                workspace=Workspace(g, radius=0.0, z_max=-1.0),
                bumps=self._make_bumps(exclude_tid=tid),
                prompt=prompt,
                gripper=1.0,
                transit_z=transit_z,
            )

        if self.phase == "pregrasp_lower":
            # Bring open yaw-aligned gripper cleanly to the container rim (0.074m, or 0.068m on retry) where pi0.5 closes reliably!
            pg_z = tz + (max(0.064, ctop - 0.003) if self.offset_idx >= 1 else max(0.070, ctop + 0.002))
            g = np.array([tx, ty, pg_z], dtype=float)
            return Stage(
                name=f"pregrasp_{self.pick_idx}_{col}",
                goal=g,
                sigma=np.array([0.012, 0.012, 0.014]),
                workspace=Workspace(g, radius=0.0, z_max=-1.0),
                bumps=self._make_bumps(exclude_tid=tid),
                prompt=prompt,
                gripper=1.0,
                transit_z=transit_z,
            )

        if self.phase == "grasp":
            g = np.array([tx, ty, grasp_z], dtype=float)
            # Tight guarded policy workspace: radius strictly < half minimum neighbor spacing (~93mm)
            return Stage(
                name=f"grasp_{self.pick_idx}_{col}",
                goal=g,
                sigma=np.array([0.018, 0.018, 0.028]),
                workspace=Workspace(np.array([tx, ty, tz]), radius=0.040, z_max=tz + max(0.158, ctop + 0.086), guard=0.32),
                bumps=self._make_bumps(exclude_tid=tid),
                prompt=prompt,
                gripper=1.0,
                transit_z=transit_z,
            )

        if self.phase == "lift":
            g = np.array([float(self.target_xy[0]), float(self.target_xy[1]), lift_z], dtype=float)
            return Stage(
                name=f"lift_{self.pick_idx}_{col}",
                goal=g,
                sigma=np.array([0.014, 0.014, 0.015]),
                workspace=Workspace(g, radius=0.0, z_max=-1.0),
                bumps=self._make_bumps(exclude_tid=tid),
                prompt=prompt,
                gripper=-1.0,
                transit_z=lift_z,
            )

        if self.phase == "putdown_descend":
            g = np.array([float(self.target_xy[0]), float(self.target_xy[1]), putdown_z], dtype=float)
            return Stage(
                name=f"putdown_{self.pick_idx}_{col}",
                goal=g,
                sigma=np.array([0.008, 0.008, 0.010]),
                workspace=Workspace(g, radius=0.0, z_max=-1.0),
                bumps=self._make_bumps(exclude_tid=tid),
                prompt="put down the container",
                gripper=-1.0,
                transit_z=transit_z,
            )

        if self.phase == "putdown_release":
            g = np.array([float(self.target_xy[0]), float(self.target_xy[1]), putdown_z + 0.006], dtype=float)
            return Stage(
                name=f"release_{self.pick_idx}_{col}",
                goal=g,
                sigma=np.array([0.012, 0.012, 0.012]),
                workspace=Workspace(g, radius=0.0, z_max=-1.0),
                bumps=self._make_bumps(exclude_tid=tid),
                prompt="put down the container",
                gripper=1.0,
                transit_z=transit_z,
            )

        # retreat (or reposition)
        g = np.array([float(self.target_xy[0]), float(self.target_xy[1]), retreat_z], dtype=float)
        return Stage(
            name=f"{self.phase}_{self.pick_idx}_{col}",
            goal=g,
            sigma=np.array([0.015, 0.015, 0.020]),
            workspace=Workspace(g, radius=0.0, z_max=-1.0),
            bumps=self._make_bumps(exclude_tid=tid),
            prompt=prompt,
            gripper=1.0,
            transit_z=transit_z,
        )

    # ---- premise callbacks
    def _rebuild(self, window, info):
        # Mechanical resolution handles resumed motion & drift; fallback to keeping current track
        return None

    def _on_resolved(self, name, r: Resolution):
        if name == "containers_settled" and r.value == "reenter_wait_settle":
            self.phase = "wait_settle"
            self.phase_steps = 0
            self.still_streak = 0
            self._cur_stage = self._build_stage()
            self._changed = True
            self._premise_rebuilt = True
        elif name == "target_present" and isinstance(r.value, list) and len(r.value) == 2:
            self.target_xy = np.asarray(r.value, dtype=float)
            self._cur_stage = self._build_stage()
            self._changed = True
            self._premise_rebuilt = True

    # ---- runtime interface
    def stage(self) -> Stage:
        return self._cur_stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def gripper(self, o, cmd: float) -> float:
        """Enforce gripper state on non-grasp channel stages; NEVER override gripper during policy grasp!"""
        if self.phase == "grasp":
            return cmd
        if self.phase in ("lift", "putdown_descend"):
            return -1.0
        return 1.0

    def update(self, o) -> list[str]:
        ev: list[str] = []
        self._live_steps += 1
        self.phase_steps += 1
        tz = float(self.tracker.table_z)
        ctop = float(self.tracker.cont_top)
        self._last_eef_xy = np.asarray(o.p[:2], dtype=float).copy()

        # Update tracker during wait_settle (unobstructed overhead view!) or dynamic_mode;
        # after settle, use read-only unobstructed background-motion check so arm shadows never corrupt tracks!
        if self.phase == "wait_settle" or (self.dynamic_mode and self.phase in ("approach", "retreat") and float(o.p[2]) >= 0.145):
            info = self.tracker.step_frame(
                self._src_base + self._live_steps,
                o.depth, o.extrinsic,
                getattr(o, "wrist_depth", None), getattr(o, "wrist_extrinsic", None),
                eef_p=o.p, record_history=False,
            )
            self.last_max_move = float(info["max_move"])
            self.last_med_move = float(info["med_move"])
            self.last_moved_cnt = int(info.get("moved_cnt", 0))
            self.last_max_win_disp = float(info.get("max_win_disp", 0.0))
            self.last_moved_win_cnt = int(info.get("moved_win_cnt", 0))
            self.last_bg_moved_cnt = 0
        elif self.phase in ("approach", "retreat", "reposition") and (float(o.p[2]) - tz) >= 0.165:
            self.last_max_move = 0.0
            self.last_med_move = 0.0
            self.last_moved_cnt = 0
            self.last_max_win_disp = 0.0
            self.last_moved_win_cnt = 0
            self.last_bg_moved_cnt = vp.count_unobstructed_bg_moves(
                self.tracker, o.depth, o.extrinsic,
                getattr(o, "wrist_depth", None), getattr(o, "wrist_extrinsic", None),
                arm_xy=o.p,
            )
        else:
            self.last_max_move = 0.0
            self.last_med_move = 0.0
            self.last_moved_cnt = 0
            self.last_max_win_disp = 0.0
            self.last_moved_win_cnt = 0
            self.last_bg_moved_cnt = 0

        self.monitor.update(o, o.step)
        if self._premise_rebuilt:
            self._premise_rebuilt = False
            ev.append("premise resolved -> rebuilt stage")
            return ev

        if not self.pick_plan or self.pick_idx >= len(self.pick_plan):
            return ev

        tid = self.current_tid()
        col = self.current_color()
        xy_err = float(np.linalg.norm(o.p[:2] - self._cur_stage.goal[:2]))

        # ---- 1. WAIT_SETTLE
        if self.phase == "wait_settle":
            self.wait_total_steps += 1
            if self.last_max_move < 0.0018 and self.last_max_win_disp < 0.007:
                self.still_streak += 1
            else:
                self.still_streak = 0
            settle_cap = min(240, max(45, self.step_limit - self.reserve))
            settled_now = (self.phase_steps >= 10 and self.still_streak >= 6 and self.last_max_win_disp < 0.007)
            if settled_now or self.wait_total_steps >= settle_cap:
                if not settled_now:
                    self.dynamic_mode = True
                    ev.append(f"settle cap {settle_cap} reached; entering dynamic mode")
                else:
                    self.settle_step = int(o.step)
                # Re-order remaining picks using exact settled coordinates
                rem_groups = []
                for g in self.pick_groups:
                    rem_tids = [t for t in g["tids"] if t not in self.picked_tids]
                    if rem_tids:
                        rem_groups.append({"color": g["color"], "pick_all": g.get("pick_all", False), "tids": rem_tids})
                if rem_groups and self.pick_idx == 0:
                    self.pick_plan = self._build_flat_plan(ref_xy=o.p[:2])
                self._fit_settled_obbs(o)
                tid = self.current_tid()
                col = self.current_color()
                xy_s = self.track_obb_xy.get(tid, self.tracker.tracks[tid].xy if (tid is not None and tid in self.tracker.tracks) else np.zeros(2))
                self._set_phase(
                    "approach", ev,
                    f"settled at step {o.step} (still={self.still_streak}, wait={self.wait_total_steps}); "
                    f"target[{self.pick_idx}] tid={tid} {col} at ({xy_s[0]:+.3f},{xy_s[1]:+.3f})",
                )
            return ev

        # ---- 2. APPROACH
        if self.phase == "approach":
            # Closed-loop re-centering if OBB wasn't fitted at settle (or in dynamic mode)
            if tid in self.tracker.tracks and (tid not in self.track_obb_xy or self.dynamic_mode) and float(o.p[2]) >= 0.145:
                new_xy = self.tracker.tracks[tid].xy
                if float(np.linalg.norm(new_xy - self.target_xy)) > 0.006:
                    self.target_xy = new_xy.copy()
                    self._cur_stage = self._build_stage()
            approach_z = max(0.135, ctop + 0.064)
            moving_now = (self.last_moved_win_cnt >= 2 or self.last_max_win_disp > 0.012 or self.last_bg_moved_cnt >= 2)
            if not moving_now and ((xy_err < 0.014 and abs(float(o.p[2]) - approach_z) < 0.020) or (self.phase_steps >= 50 and xy_err < 0.022 and float(o.p[2]) < 0.18)):
                self._set_phase("grasp", ev, f"approach done -> grasp[{self.pick_idx}] {col} at ({self.target_xy[0]:+.3f},{self.target_xy[1]:+.3f})")
            return ev

        # ---- 3. PREGRASP_LOWER (open-gripper hover assist)
        if self.phase == "pregrasp_lower":
            pg_tol = tz + ((ctop + 0.002) if self.offset_idx >= 1 else (ctop + 0.008))
            if (xy_err < 0.015 and float(o.p[2]) <= pg_tol) or self.phase_steps >= 28:
                self._set_phase("grasp", ev, f"pregrasp_lower done (z={o.p[2]:.3f}) -> grasp[{self.pick_idx}]")
            return ev

        # ---- 4. GRASP (policy-owned contact closure!)
        if self.phase == "grasp":
            # Confirm solid container grasp across both narrow upper rim (~0.018m) and wider lower body (~0.028m)!
            df = abs(float(o.finger) - float(self._prev_finger))
            self._prev_finger = float(o.finger)
            z_rel = float(o.p[2]) - tz
            self._grasp_min_z = min(self._grasp_min_z, z_rel)
            z_min_bin = max(0.042, ctop - 0.032)
            if 0.008 < float(o.finger) < 0.033 and df < 0.0022 and float(o.cmd_gripper) < 0.0 and z_min_bin <= z_rel < ctop + 0.055:
                self.grasp_confirm_streak += 1
            else:
                self.grasp_confirm_streak = 0

            # Also confirm immediately if policy closed on container (not bare cube) and is already lifting it upward
            if 0.008 < float(o.finger) < 0.034 and float(o.cmd_gripper) < 0.0 and z_rel >= z_min_bin and (z_rel - self._grasp_min_z) >= 0.014:
                self._grasp_lift_streak += 1
            else:
                self._grasp_lift_streak = 0

            if self.grasp_confirm_streak >= 4 or self._grasp_lift_streak >= 2:
                self._set_phase("lift", ev, f"grasp confirmed (f={o.finger:.4f}, z={o.p[2]:.3f}) -> lift[{self.pick_idx}] {col}")
                return ev

            # Reject bare-cube closure at table level (z_rel < z_min_bin) so we never lift an exposed cube instead of the container!
            if 0.008 < float(o.finger) < 0.025 and float(o.cmd_gripper) < 0.0 and z_rel < z_min_bin:
                self.bare_cube_streak += 1
            else:
                self.bare_cube_streak = 0
            if self.bare_cube_streak >= 4:
                self.fc.fail(f"pick_{self.pick_idx}_{tid}", approach=f"off_{self.offset_idx}", why=f"bare-cube grasp z={z_rel:.3f}")
                self.offset_idx += 1
                self._set_phase("reposition", ev, f"bare-cube grasp (z={z_rel:.3f}, f={o.finger:.4f}) -> reposition off={self.offset_idx}")
                return ev

            # Detect empty closure (fingers closed on air)
            if float(o.finger) <= 0.008 and float(o.cmd_gripper) < 0.0:
                self.empty_close_streak += 1
            else:
                self.empty_close_streak = 0
            if self.empty_close_streak >= 4:
                self.fc.fail(f"pick_{self.pick_idx}_{tid}", approach=f"off_{self.offset_idx}", why=f"empty close f={o.finger:.4f}")
                self.offset_idx += 1
                self._set_phase("reposition", ev, f"empty grasp (f={o.finger:.4f}) -> reposition off={self.offset_idx}")
                return ev

            # Hover assist: policy hovering above container with open gripper -> pre-position open gripper closer
            if not self.hover_assisted and self.phase_steps >= 16 and z_rel > ctop + 0.020 and float(o.finger) > 0.034:
                self.hover_assisted = True
                self._set_phase("pregrasp_lower", ev, f"policy hovering at z={o.p[2]:.3f} -> open-gripper pregrasp_lower")
                return ev

            # Timeout inside grasp
            if self.phase_steps >= 52:
                self.fc.fail(f"pick_{self.pick_idx}_{tid}", approach=f"off_{self.offset_idx}", why="grasp stage timeout")
                self.offset_idx += 1
                self._set_phase("reposition", ev, f"grasp timeout -> reposition off={self.offset_idx}")
                return ev
            return ev

        # ---- 5. REPOSITION (retreat open after failed grasp, re-perceive target, then re-approach)
        if self.phase == "reposition":
            if ((float(o.p[2]) - tz) >= 0.175 and float(o.finger) >= 0.034) or self.phase_steps >= 22:
                refit = self._refit_target_obb(o, tid)
                msg = f"reposition complete (refit={refit}, xy=({self.target_xy[0]:+.3f},{self.target_xy[1]:+.3f})) -> retry approach[{self.pick_idx}]"
                self._set_phase("approach", ev, msg)
            return ev

        # ---- 6. LIFT
        if self.phase == "lift":
            if float(o.finger) <= 0.008:
                self.slip_streak += 1
            else:
                self.slip_streak = 0
            if self.slip_streak >= 3:
                self.fc.fail(f"pick_{self.pick_idx}_{tid}", approach=f"off_{self.offset_idx}", why=f"slip during lift f={o.finger:.4f}")
                self.offset_idx += 1
                self._set_phase("reposition", ev, f"container slipped during lift -> reposition")
                return ev

            z_rel = float(o.p[2]) - tz
            lift_hi = max(0.192, ctop + 0.118)
            lift_ok = max(0.182, ctop + 0.108)
            if z_rel >= lift_hi:
                self.lift_hold_streak += 2
            elif z_rel >= lift_ok:
                self.lift_hold_streak += 1
            else:
                self.lift_hold_streak = 0

            is_last = (self.pick_idx == len(self.pick_plan) - 1)
            if self.lift_hold_streak >= 4 and not is_last:
                self.picked_tids.add(tid)
                self._set_phase("putdown_descend", ev, f"lift[{self.pick_idx}] {col} reached z={o.p[2]:.3f} -> putdown")
            elif is_last and self.lift_hold_streak >= 22:
                # Episode hasn't terminated yet despite holding high; could be false grasp -> retry cleanly
                self.fc.fail(f"pick_{self.pick_idx}_{tid}", approach=f"off_{self.offset_idx}", why="final lift did not terminate")
                self.offset_idx += 1
                self._set_phase("reposition", ev, "final lift did not terminate -> retry")
            return ev

        # ---- 7. PUTDOWN_DESCEND
        if self.phase == "putdown_descend":
            z_rel = float(o.p[2]) - tz
            if z_rel <= ctop + 0.012 or (self.phase_steps >= 22 and z_rel <= ctop + 0.025):
                self._set_phase("putdown_release", ev, f"putdown reached z={o.p[2]:.3f} -> release")
            return ev

        # ---- 8. PUTDOWN_RELEASE
        if self.phase == "putdown_release":
            if float(o.finger) >= 0.036:
                self.release_open_streak += 1
            else:
                self.release_open_streak = 0
            if self.release_open_streak >= 3 or self.phase_steps >= 10:
                self._set_phase("retreat", ev, f"released (f={o.finger:.4f}) -> retreat")
            return ev

        # ---- 9. RETREAT
        if self.phase == "retreat":
            if (float(o.p[2]) - tz) >= max(0.185, ctop + 0.111) or self.phase_steps >= 22:
                self.pick_idx += 1
                self.offset_idx = 0
                if self.pick_idx < len(self.pick_plan):
                    nxt_tid, nxt_col = self.pick_plan[self.pick_idx]
                    nxt_xy = self.tracker.tracks[nxt_tid].xy
                    self._set_phase(
                        "approach", ev,
                        f"retreat done -> next target[{self.pick_idx}] tid={nxt_tid} {nxt_col} at ({nxt_xy[0]:+.3f},{nxt_xy[1]:+.3f})",
                    )
                else:
                    ev.append("all planned picks completed")
            return ev

        return ev

    def ledger(self) -> dict:
        target_tids = [t for t, _ in self.pick_plan]
        return {
            "phase": self.phase,
            "stage": self._cur_stage.name if self._cur_stage else None,
            "pick_idx": self.pick_idx,
            "pick_plan": [(int(t), c) for t, c in self.pick_plan],
            "settle_step": self.settle_step,
            "dynamic_mode": self.dynamic_mode,
            "tracker_health": self.tracker.health(target_tids),
            "retries": self.fc.summary(),
            "ladder": self.ladder.counts(),
            "premises": self.monitor.ledger(),
            "meta": self.meta_summary,
        }


# ---------------------------------------------------------------------------------------------------------
# Video loading & build_plus(ctx)
# ---------------------------------------------------------------------------------------------------------
def load_video_data(ctx) -> dict:
    """Load conditioning video + reset frame from dump/ep0/demo.npz (+ demo_wrist.npz if available)."""
    d = Path(ctx.dump)
    npz = np.load(d / "demo.npz")
    front_rgb = npz["rgb"]
    front_depth = npz["depth"]
    eef = npz["eef"]
    gripper = npz["gripper"]
    joints = npz["joints"]
    src_index = npz["src_index"] if "src_index" in npz else np.arange(len(front_rgb))
    n = len(front_rgb)

    ext0 = np.asarray(ctx.reset["extrinsic"], dtype=np.float32)
    front_ext = np.repeat(ext0[None, :, :], n, axis=0)
    front_K = ctx.reset.get("intrinsics")

    wrist_rgb = wrist_depth = wrist_ext = wrist_K = None
    wp = d / "demo_wrist.npz"
    if wp.exists():
        wnpz = np.load(wp)
        if "rgb" in wnpz and len(wnpz["rgb"]) == n:
            wrist_rgb = wnpz["rgb"]
        if "depth" in wnpz and len(wnpz["depth"]) == n:
            wrist_depth = wnpz["depth"]
        if "extrinsic" in wnpz and len(wnpz["extrinsic"]) == n:
            wrist_ext = wnpz["extrinsic"]
        if "intrinsics" in wnpz:
            wrist_K = wnpz["intrinsics"]
        if "front_extrinsic" in wnpz and len(wnpz["front_extrinsic"]) == n:
            front_ext = wnpz["front_extrinsic"]
        if "front_intrinsics" in wnpz:
            front_K = wnpz["front_intrinsics"]

    finger = gripper[:, 0] if gripper.ndim == 2 else gripper
    return {
        "front_rgb": front_rgb,
        "front_depth": front_depth,
        "front_ext": front_ext,
        "front_K": front_K,
        "wrist_rgb": wrist_rgb,
        "wrist_depth": wrist_depth,
        "wrist_ext": wrist_ext,
        "wrist_K": wrist_K,
        "eef": eef,
        "joints": joints,
        "finger": finger,
        "src_index": src_index,
    }


def build_plus(ctx) -> VideoUnmaskSwapField:
    """Compile VideoUnmaskSwap from conditioning video (front+wrist), evidence checks, and high-effort VLM."""
    log = ctx.log
    ladder = FallbackLadder(log=log)
    variant = os.environ.get("COMPASS_VARIANT", "plus").strip().lower()
    vlm_enabled = (
        bool(ctx.opts.get("vlm_enabled", True))
        and os.environ.get("COMPASS_VUS_VLM_OFF", "0") != "1"
        and variant not in ("vlm_off", "novlm", "tracker_only")
    )
    force_vlm_var = variant in ("vlm_force", "vlm_on_force")
    cache_dir = Path(ctx.out) / "looks"

    video_data = load_video_data(ctx)
    has_wrist = video_data["wrist_depth"] is not None
    log(f"vus build_plus: frames={len(video_data['front_rgb'])}, has_wrist={has_wrist}, vlm={vlm_enabled}")

    # 1. Deterministic instruction parsing + multi-view unmask/cover detection
    parsed_groups, parse_uncertain, parse_reasons = vp.parse_instruction(ctx.instruction)
    unmask_info = vp.find_unmask_and_cover(video_data, log=log)
    cubes: list[vp.CubeDetection] = unmask_info["cubes"]

    # Map deterministic parsed groups to cube IDs
    det_groups = []
    missing_colors = []
    for pg_spec in parsed_groups:
        cids = [c.cid for c in cubes if c.color == pg_spec.color]
        if not cids:
            missing_colors.append(pg_spec.color)
        det_groups.append({"color": pg_spec.color, "pick_all": pg_spec.pick_all, "cube_ids": cids})

    # 2. Evidence self-checks on initial unmask binding
    needed_cols = [g.color for g in parsed_groups]
    cube_objs_for_ec = [{"colour": {"name": c.color}} for c in cubes]
    ev_bind = ec.Evidence(
        det_groups,
        ec.count_plausible(len(cubes), lo=max(1, len(parsed_groups)), hi=18, what="unmasked cubes"),
        ec.colours_found(cube_objs_for_ec, needed_cols) if needed_cols else (False, ["no colors parsed"]),
        (not parse_uncertain, parse_reasons),
        (not unmask_info["lighting_unusual"], [] if not unmask_info["lighting_unusual"] else ["unusual lighting on unmask frame"]),
        (not unmask_info["color_disagree"], [] if not unmask_info["color_disagree"] else ["raw vs white-balanced cube color disagreement"]),
        (unmask_info["min_color_margin"] >= 0.35, [] if unmask_info["min_color_margin"] >= 0.35 else [f"low color margin {unmask_info['min_color_margin']:.2f}"]),
    )

    # 3. Proactive High-Effort VLM Verification on unmask binding (COMPASS2-High Section 4)
    has_non_rgb = any(c.color not in ("red", "green", "blue") for c in cubes)
    proactive_reasons = []
    if len(cubes) >= 5:
        proactive_reasons.append(f"cluttered_scene(n={len(cubes)})")
    if len(unmask_info["tall_boxes"]) > 0:
        proactive_reasons.append(f"tall_occluder(n={len(unmask_info['tall_boxes'])})")
    if has_non_rgb:
        proactive_reasons.append("non_rgb_colors")
    if ctx.opts.get("force_vlm_bind", False) or force_vlm_var:
        proactive_reasons.append("force_vlm_bind")

    need_vlm_bind = vlm_enabled and (ev_bind.uncertain or bool(proactive_reasons))
    vlm_bind_used = False
    chosen_groups = det_groups
    vlm_color_map: dict[int, str] = {}

    if need_vlm_bind:
        log(f"vus unmask VLM trigger: ev_uncertain={ev_bind.uncertain} ({ev_bind.reasons}), proactive={proactive_reasons}")
        # Use FallbackLadder (needs_memory=True) with proactive trigger
        vlm_out = vp.verify_unmask_binding_vlm(
            ctx.instruction, video_data, unmask_info,
            calls_list=ctx.calls, max_calls=ctx.max_calls, cache_dir=cache_dir, log=log,
        )
        if vlm_out is not None and vlm_out.get("confidence") in ("high", "medium"):
            vlm_bind_used = True
            for item in vlm_out.get("cube_colors", []):
                vlm_color_map[int(item["id"])] = vp.canon_color(item["color"])
            chosen_groups = [
                {"color": vp.canon_color(g["color"]), "pick_all": bool(g["pick_all"]), "cube_ids": [int(x) for x in g["cube_ids"]]}
                for g in vlm_out["pick_groups"]
            ]
            # Record in ladder as model decision
            ladder.decide(
                "unmask_binding", needs_memory=True,
                evidence=ec.Evidence(det_groups, (False, ev_bind.reasons + proactive_reasons)),
                ask=lambda: Answer(ok=True, ids=[chosen_groups], confidence="high", reason="vlm_high"),
                memory_guess=det_groups,
            )
            log(f"vus unmask VLM accepted: {chosen_groups}")
        else:
            log("vus unmask VLM unavailable/low-conf; falling back to deterministic multi-view HSV binding")
            ladder.decide("unmask_binding", needs_memory=True, evidence=ev_bind, ask=None, memory_guess=det_groups)
    else:
        ladder.decide("unmask_binding", needs_memory=True, evidence=ev_bind, ask=None, memory_guess=det_groups)

    # Fill any empty group via closest color fallback so we never crash or skip a pick
    cid_to_cube = {c.cid: c for c in cubes}
    for g in chosen_groups:
        if not g["cube_ids"] and cubes:
            g["cube_ids"] = [vp.pick_best_cube_for_color(cubes, g["color"]).cid]
        elif not g.get("pick_all", False) and len(g["cube_ids"]) > 1:
            sub = [cid_to_cube[x] for x in g["cube_ids"] if x in cid_to_cube]
            if sub:
                g["cube_ids"] = [vp.pick_best_cube_for_color(sub, g["color"]).cid]

    # 4. Initialize and run fused front+wrist multi-view tracker across conditioning video + reset frame
    tracker = vp.ContainerTracker(unmask_info, K_f=video_data.get("front_K"), K_w=video_data.get("wrist_K"))
    if vlm_color_map:
        tracker.update_colors_from_vlm(vlm_color_map)
    tracker.track_video(video_data, cover_i=unmask_info["cover_i"])

    # Map cube_ids -> track tids
    cid_to_tid = {tr.cid: tid for tid, tr in tracker.tracks.items() if tr.cid is not None}
    pick_groups_tids = []
    target_tids = []
    for g in chosen_groups:
        tids = [cid_to_tid[cid] for cid in g["cube_ids"] if cid in cid_to_tid]
        if tids:
            pick_groups_tids.append({"color": g["color"], "pick_all": g.get("pick_all", False), "tids": tids})
            target_tids.extend(tids)

    # 5. Tracker health self-check + reactive/proactive dense event-window VLM verification if ambiguous!
    th = tracker.health(target_tids)
    ev_track = ec.Evidence(target_tids, ec.tracker_health(th, max_merges=0, max_unseen=2, keys=target_tids))
    vlm_trace_fixes = 0
    if vlm_enabled and ev_track.uncertain and tracker.ambiguity_events:
        log(f"vus tracker uncertainty detected: {ev_track.reasons}; verifying ambiguous event windows via high-effort VLM")
        # Check up to 2 most severe ambiguity windows touching target tracks
        rel_events = [e for e in tracker.ambiguity_events if any(t in target_tids for t in e["tids"])]
        for ev_win in rel_events[:2]:
            focus_tids = [t for t in ev_win["tids"] if t in target_tids]
            if not focus_tids:
                continue
            ftid = focus_tids[0]
            # Only verify events where the focus target track actually lost visibility (max_unseen >= 3);
            # never let VLM override a continuous 0-unseen 3D track during a brief close pass!
            if tracker.tracks[ftid].max_unseen < 3:
                continue
            verified_tid = vp.verify_tracking_window_vlm(
                video_data, tracker, ev_win, ftid,
                calls_list=ctx.calls, max_calls=ctx.max_calls, cache_dir=cache_dir, log=log,
            )
            if verified_tid is not None and verified_tid != ftid and verified_tid in tracker.tracks:
                log(f"vus event VLM corrected track swap: {ftid} -> {verified_tid} in window {ev_win}")
                # Swap target assignment in pick_groups_tids
                for g in pick_groups_tids:
                    g["tids"] = [verified_tid if t == ftid else (ftid if t == verified_tid else t) for t in g["tids"]]
                vlm_trace_fixes += 1

    meta_summary = {
        "n_cubes": len(cubes),
        "n_tracks": len(tracker.tracks),
        "n_tall": len(unmask_info["tall_boxes"]),
        "has_wrist": has_wrist,
        "vlm_enabled": vlm_enabled,
        "vlm_bind_used": vlm_bind_used,
        "vlm_trace_fixes": vlm_trace_fixes,
        "ev_bind_ok": ev_bind.ok,
        "ev_bind_reasons": ev_bind.reasons,
        "ev_track_ok": ev_track.ok,
        "ev_track_reasons": ev_track.reasons,
        "cont_top": round(unmask_info["cont_top"], 4),
        "single_area": round(unmask_info["single_area"], 1),
    }
    log(f"vus compiled plan: {pick_groups_tids} | meta={meta_summary}")
    return VideoUnmaskSwapField(ctx, tracker, pick_groups_tids, meta_summary, ladder)
