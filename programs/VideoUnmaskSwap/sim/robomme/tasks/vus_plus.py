"""Compass2 fine skill for RoboMME-Plus VideoUnmaskSwap."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np

from field import Bump, Stage, Workspace, correction_path
from tasks import answer_sheet as asr
from tasks import evidence_check as ec
from tasks import plus_geo as pg
from tasks import plus_retry as pr
from tasks import vus_tracker as vt
from tasks.premises import BROKEN, OK, UNKNOWN, Check, Premise, PremiseMonitor, Resolution
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="VideoUnmaskSwap",
    build_plus="tasks.vus_plus:build_plus",
    skill="vus",
    injector="tools.vus.inject:make",
    opts={"max_model_calls": 6, "reserve_steps": 160},
)


def _step_to_frames(o) -> tuple[pg.Frame, pg.Frame | None]:
    fr_f = pg.frame_from_obs(o, "front")
    fr_w = pg.frame_from_obs(o, "wrist") if getattr(o, "wrist_depth", None) is not None else None
    return fr_f, fr_w


def _fresh_bumps(other_xys: list[np.ndarray], tall_obstacles: list[dict], exclude_xy: np.ndarray | None = None) -> list[Bump]:
    """Build a fresh Bump list per stage (never share Bump objects between stages!)."""
    bumps = []
    for idx, xy in enumerate(other_xys):
        xy = np.asarray(xy, dtype=float)[:2]
        if exclude_xy is not None and np.linalg.norm(xy - exclude_xy[:2]) < 0.03:
            continue
        bumps.append(
            Bump(
                name=f"bin_{idx}",
                centre=np.array([xy[0], xy[1], 0.035], dtype=float),
                half=np.array([0.036, 0.036, 0.040], dtype=float),
                weight=1.0,
            )
        )
    for idx, obs in enumerate(tall_obstacles):
        oxy = np.asarray(obs["xy"], dtype=float)[:2]
        top = float(obs.get("top", 0.30))
        hx = max(0.050, float(obs.get("length", 0.06)) * 0.5 + 0.035)
        hy = max(0.050, float(obs.get("width", 0.06)) * 0.5 + 0.035)
        bumps.append(
            Bump(
                name=f"tall_{idx}",
                centre=np.array([oxy[0], oxy[1], top * 0.5], dtype=float),
                half=np.array([hx, hy, top * 0.5 + 0.06], dtype=float),
                weight=2.0,
            )
        )
    return bumps


class SceneSettledPremise(Premise):
    """Holds execution while containers are still moving/swapping at the start of execution."""

    name = "scene_settled"
    cost = 0
    stale_after = None

    def __init__(self, field_ref, disp_thresh: float = 0.004, win_thresh: float = 0.005, min_init_steps: int = 4):
        self.f = field_ref
        self.disp_thresh = disp_thresh
        self.win_thresh = win_thresh
        self.min_init_steps = min_init_steps
        self.hist: list[dict[int, np.ndarray]] = []

    def check(self, o, step) -> Check:
        if self.f.settled:
            return Check(OK)
        snap = {tid: tr["xy"].copy() for tid, tr in self.f.tracker.tracks.items() if tr["miss"] == 0}
        self.hist.append(snap)
        if len(self.hist) > 6:
            self.hist.pop(0)
        if step < self.min_init_steps or len(self.hist) < 4:
            return Check(BROKEN, "verifying scene is static before descent")
        prev = self.hist[-2]
        old = self.hist[0]
        max_1 = max((float(np.linalg.norm(xy - prev[tid])) for tid, xy in snap.items() if tid in prev), default=0.0)
        max_w = max((float(np.linalg.norm(xy - old[tid])) for tid, xy in snap.items() if tid in old), default=0.0)
        if max_1 >= self.disp_thresh or max_w >= self.win_thresh:
            return Check(BROKEN, f"containers moving (1step={max_1:.4f}m win={max_w:.4f}m)")
        return Check(OK)

    def resolve(self, window) -> Resolution | None:
        return Resolution(True, "settled", "evidence:scene_settled")

    def best_guess(self, window) -> Resolution:
        return Resolution(True, "settled_timeout", "best_guess:proceed_at_deadline")


class TargetStillTherePremise(Premise):
    """Checks that the active target container is still at its expected xy when unoccluded."""

    name = "target_still_there"
    cost = 0
    stale_after = None

    def __init__(self, field_ref, radius: float = 0.060):
        self.f = field_ref
        self.radius = radius
        self.locked_xy: np.ndarray | None = None

    def check(self, o, step) -> Check:
        actively_holding = (self.f.substage in ("pick", "pregrasp", "pick_grasp") and 0.008 < o.finger < 0.032 and o.cmd_gripper < 0)
        if not self.f.settled or self.f.holding_container or self.f.in_putdown_or_retreat or actively_holding:
            self.locked_xy = None
            return Check(OK)
        txy = self.f.current_target_xy()
        if txy is None:
            return Check(OK)
        if self.locked_xy is None or np.linalg.norm(self.locked_xy - txy[:2]) > 0.06:
            self.locked_xy = np.asarray(txy[:2], dtype=float).copy()
        dets = self.f.last_dets
        w_dets = self.f.last_wrist_dets
        seen_front = any(np.linalg.norm(d["xy"] - self.locked_xy) < self.radius for d in dets)
        seen_wrist = w_dets is not None and any(np.linalg.norm(d["xy"] - self.locked_xy) < self.radius for d in w_dets)
        if seen_front or seen_wrist:
            return Check(OK)
        # Confirmed empty if all containers are seen elsewhere, or arm is high enough for wrist/front to see
        if len(dets) >= max(1, len(self.f.tracker.tracks)):
            return Check(BROKEN, f"target moved from ({self.locked_xy[0]:.3f}, {self.locked_xy[1]:.3f})")
        if self.f.substage in ("pregrasp", "pick_grasp") and np.linalg.norm(o.p[:2] - self.locked_xy) < 0.095:
            return Check(UNKNOWN, "arm descending over target")
        if o.p[2] >= 0.22 or np.linalg.norm(o.p[:2] - self.locked_xy) >= 0.095:
            return Check(BROKEN, f"target missing near ({self.locked_xy[0]:.3f}, {self.locked_xy[1]:.3f})")
        return Check(UNKNOWN, "arm very low over target")

    def resolve(self, window) -> Resolution | None:
        tid = self.f.current_target_tid()
        if tid is not None and tid in self.f.tracker.tracks:
            tr = self.f.tracker.tracks[tid]
            dist = float(np.linalg.norm(tr["xy"] - self.locked_xy)) if self.locked_xy is not None else 0.0
            if tr["miss"] <= 2 and dist < 0.045 and tid not in (m_id for _, ms in self.f.tracker.merges for m_id in ms):
                return Resolution(True, tr["xy"].tolist(), "evidence:tracker_relocated")
        return None

    def best_guess(self, window) -> Resolution:
        tid = self.f.current_target_tid()
        if tid is not None and tid in self.f.tracker.tracks:
            return Resolution(True, self.f.tracker.tracks[tid]["xy"].tolist(), "best_guess:tracker_xy")
        txy = self.f.current_target_xy()
        return Resolution(True, txy.tolist() if txy is not None else [0.0, 0.0], "best_guess:keep")


class VUSField:
    """Task field for VideoUnmaskSwap with settle holding, multi-pick queue, hover-descent & retries."""

    APPROACHES = ["top-grasp", "offset-y+", "offset-x-", "pregrasp-low", "offset-y-", "offset-x+"]

    def __init__(self, ctx, analysis: dict, key_frames: list, sheet: asr.AnswerSheet, ladder: pr.FallbackLadder):
        self.ctx = ctx
        self.log = ctx.log
        self.analysis = analysis
        self.tracker: vt.ContainerTracker = analysis["tracker"]
        self.fast: vt.FastContainerDetector = analysis["fast_detector"]
        self.tall_obstacles: list[dict] = analysis["tall_obstacles"]
        self.requests: list[dict] = analysis["requests"]
        self.key_frames = key_frames
        self.sheet = sheet
        self.ladder = ladder
        self.fc = pr.FailureCounter(reperceive_after=2, give_up_after=5, log=self.log)

        self.settled = False
        self.queue: list[dict] = []       # [{"tid": int, "colour": str, "xy": np.ndarray}]
        self.q_idx = 0
        self.picked_tids: set[int] = set()
        self.substage = "settle"          # settle | detour | pick | pregrasp | lift | retreat_retry | putdown | putdown_lower | retreat | done
        self.put_xy: np.ndarray | None = None
        self.stage_steps = 0
        self.pick_attempt_steps = 0
        self.hover_guard_count = 0
        self.final_picked_hold = False
        self.hover_steps = 0
        self.grasp_steps = 0
        self.grasped_low_steps = 0
        self.empty_close_steps = 0
        self.lifted_ok_steps = 0
        self.released_low_steps = 0
        self.putdown_cycles = 0
        self.putdown_lowered_ok = False
        self.cur_approach = "top-grasp"
        self.pending_reperceive = False
        self.detour_xy: np.ndarray | None = None
        self.last_dets: list[dict] = []
        self.last_wrist_dets: list[dict] | None = None
        self._changed = True
        self._stage_obj = self._build_stage(np.array([0.0, 0.0, 0.45]))

        reserve = int(ctx.opts.get("reserve_steps", 160))
        step_lim = ctx.step_limit or 1300
        self.settle_premise = SceneSettledPremise(self)
        self.target_premise = TargetStillTherePremise(self)
        self.monitor = PremiseMonitor(
            [self.settle_premise, self.target_premise],
            step_limit=step_lim,
            reserve=reserve,
            quiet=6,
            quiet_max=110,
            rebuild=self._rebuild_from_monitor,
            on_resolved=self._on_premise_resolved,
            log=self.log,
            trace=ctx.trace,
        )
        self.trigger_counts = {"compile_look": 0, "settle_look": 0, "reperceive_verify": 0, "rebuild": 0,
                               "hover_pregrasp": 0, "lift_assist": 0, "putdown_lower": 0, "retreat_assist": 0}

    @property
    def holding_container(self) -> bool:
        return self.substage in ("lift", "putdown", "putdown_lower", "putdown_release")

    @property
    def in_putdown_or_retreat(self) -> bool:
        return self.substage in ("putdown", "putdown_lower", "putdown_release", "retreat", "retreat_retry", "done")

    def current_item(self) -> dict | None:
        if 0 <= self.q_idx < len(self.queue):
            return self.queue[self.q_idx]
        return None

    def current_target_tid(self) -> int | None:
        it = self.current_item()
        return it["tid"] if it else None

    def current_target_xy(self) -> np.ndarray | None:
        it = self.current_item()
        if it is None:
            return None
        tid = it["tid"]
        if tid in self.tracker.tracks:
            return self.tracker.tracks[tid]["xy"]
        return it["xy"]

    def _other_container_xys(self, exclude_tid: int | None = None) -> list[np.ndarray]:
        return [tr["xy"].copy() for tid, tr in self.tracker.tracks.items() if tid != exclude_tid]

    def _check_tall_detour(self, start_p: np.ndarray, goal_xy: np.ndarray) -> np.ndarray | None:
        """If a tall obstacle lies close to the 2D path start_p -> goal_xy, return a safe side waypoint."""
        if not self.tall_obstacles:
            return None
        a = np.asarray(start_p[:2], dtype=float)
        b = np.asarray(goal_xy[:2], dtype=float)
        ab = b - a
        L2 = float(ab @ ab)
        if L2 < 1e-6:
            return None
        for obs in self.tall_obstacles:
            c = np.asarray(obs["xy"][:2], dtype=float)
            rad = max(0.06, float(obs.get("length", 0.06)) * 0.5 + 0.05)
            t = float(np.clip(((c - a) @ ab) / L2, 0.0, 1.0))
            closest = a + t * ab
            dist = float(np.linalg.norm(c - closest))
            if dist < rad:
                perp = np.array([-ab[1], ab[0]], dtype=float)
                perp /= (np.linalg.norm(perp) + 1e-9)
                cand1 = c + (rad + 0.05) * perp
                cand2 = c - (rad + 0.05) * perp
                # Pick side closer to robot workspace interior (x < 0.1)
                return cand1 if cand1[0] < cand2[0] else cand2
        return None

    def _approach_offset(self) -> np.ndarray:
        if self.cur_approach == "offset-x+":
            return np.array([0.008, 0.0])
        if self.cur_approach == "offset-x-":
            return np.array([-0.008, 0.0])
        if self.cur_approach == "offset-y+":
            return np.array([0.0, 0.008])
        if self.cur_approach == "offset-y-":
            return np.array([0.0, -0.008])
        return np.zeros(2)

    def _build_stage(self, cur_p: np.ndarray) -> Stage:
        if self.substage == "settle" or not self.settled:
            return Stage(
                name="settle",
                goal=np.array([0.0, 0.0, 0.45], dtype=float),
                sigma=np.array([0.05, 0.05, 0.05], dtype=float),
                workspace=Workspace(np.array([0.0, 0.0, 0.45]), radius=0.0, z_max=0.0),
                bumps=_fresh_bumps([], self.tall_obstacles),
                prompt="watch the video carefully",
                gripper=1.0,
                transit_z=0.45,
            )

        it = self.current_item()
        if it is None or self.substage == "done":
            hold_grip = -1.0 if self.final_picked_hold else 1.0
            hold_rad = 0.05 if self.final_picked_hold else 0.20
            return Stage(
                name="done",
                goal=np.array([cur_p[0], cur_p[1], 0.22], dtype=float),
                sigma=np.array([0.05, 0.05, 0.05], dtype=float),
                workspace=Workspace(np.array([cur_p[0], cur_p[1], 0.22]), radius=hold_rad, z_max=0.40),
                bumps=_fresh_bumps(self._other_container_xys(), self.tall_obstacles),
                prompt=self.ctx.instruction,
                gripper=hold_grip,
            )

        tid = it["tid"]
        txy = self.current_target_xy()
        col = it["colour"]
        other_xys = self._other_container_xys(exclude_tid=tid)
        pcol = col if col in ("red", "green", "blue") else "red"
        pick_prompt = f"watch the video carefully, then pick up the container hiding the {pcol} cube"

        if self.substage == "detour" and self.detour_xy is not None:
            g = np.array([self.detour_xy[0], self.detour_xy[1], 0.20], dtype=float)
            return Stage(
                name=f"detour_{self.q_idx}",
                goal=g,
                sigma=np.array([0.03, 0.03, 0.03], dtype=float),
                workspace=Workspace(g, radius=0.0, z_max=0.0),
                bumps=_fresh_bumps(other_xys, self.tall_obstacles),
                prompt=pick_prompt,
                gripper=1.0,
            )

        if self.substage == "pregrasp":
            off = self._approach_offset()
            pz = 0.055 if self.cur_approach == "pregrasp-low" else 0.060
            g = np.array([txy[0] + off[0], txy[1] + off[1], pz], dtype=float)
            return Stage(
                name=f"pregrasp_{self.q_idx}",
                goal=g,
                sigma=np.array([0.022, 0.022, 0.010], dtype=float),
                workspace=Workspace(g, radius=0.0, z_max=0.0),
                bumps=_fresh_bumps(other_xys, self.tall_obstacles),
                prompt=pick_prompt,
                gripper=1.0,
            )

        if self.substage == "pick_grasp":
            off = self._approach_offset()
            pz = 0.055 if self.cur_approach == "pregrasp-low" else 0.060
            g = np.array([txy[0] + off[0], txy[1] + off[1], pz], dtype=float)
            return Stage(
                name=f"pick_grasp_{self.q_idx}_{col}",
                goal=g,
                sigma=np.array([0.020, 0.020, 0.015], dtype=float),
                workspace=Workspace(g, radius=0.045, z_max=0.115, guard=0.25),
                bumps=_fresh_bumps(other_xys, self.tall_obstacles),
                prompt=pick_prompt,
                gripper=1.0,
            )

        if self.substage == "lift":
            g = np.array([txy[0], txy[1], 0.195], dtype=float)
            return Stage(
                name=f"lift_{self.q_idx}",
                goal=g,
                sigma=np.array([0.03, 0.03, 0.025], dtype=float),
                workspace=Workspace(g, radius=0.0, z_max=0.0),
                bumps=_fresh_bumps(other_xys, self.tall_obstacles),
                prompt=pick_prompt,
                gripper=-1.0,
            )

        if self.substage == "retreat_retry":
            g = np.array([cur_p[0], cur_p[1], 0.20], dtype=float)
            return Stage(
                name=f"retreat_retry_{self.q_idx}",
                goal=g,
                sigma=np.array([0.04, 0.04, 0.015], dtype=float),
                workspace=Workspace(g, radius=0.0, z_max=0.0),
                bumps=_fresh_bumps(other_xys, self.tall_obstacles),
                prompt=pick_prompt,
                gripper=1.0,
            )

        if self.substage == "putdown_lower":
            pxy = self.put_xy if self.put_xy is not None else txy
            g = np.array([pxy[0], pxy[1], 0.070], dtype=float)
            return Stage(
                name=f"putdown_lower_{self.q_idx}",
                goal=g,
                sigma=np.array([0.025, 0.025, 0.025], dtype=float),
                workspace=Workspace(g, radius=0.0, z_max=0.0),
                bumps=_fresh_bumps(other_xys, self.tall_obstacles),
                prompt="put down the container",
                gripper=-1.0,
            )

        if self.substage == "putdown_release":
            pxy = self.put_xy if self.put_xy is not None else txy
            g = np.array([pxy[0], pxy[1], 0.070], dtype=float)
            return Stage(
                name=f"putdown_release_{self.q_idx}",
                goal=g,
                sigma=np.array([0.025, 0.025, 0.025], dtype=float),
                workspace=Workspace(g, radius=0.0, z_max=0.0),
                bumps=_fresh_bumps(other_xys, self.tall_obstacles),
                prompt="put down the container",
                gripper=1.0,
            )

        if self.substage == "putdown":
            pxy = self.put_xy if self.put_xy is not None else txy
            g = np.array([pxy[0], pxy[1], 0.072], dtype=float)
            return Stage(
                name=f"putdown_{self.q_idx}",
                goal=g,
                sigma=np.array([0.025, 0.025, 0.030], dtype=float),
                workspace=Workspace(g, radius=0.045 if self.putdown_cycles >= 1 else 0.060, z_max=0.125 if self.putdown_cycles >= 1 else 0.25, guard=0.25),
                bumps=_fresh_bumps(other_xys, self.tall_obstacles),
                prompt="put down the container",
                gripper=-1.0,
            )

        if self.substage == "retreat":
            g = np.array([cur_p[0], cur_p[1], 0.20], dtype=float)
            return Stage(
                name=f"retreat_{self.q_idx}",
                goal=g,
                sigma=np.array([0.04, 0.04, 0.015], dtype=float),
                workspace=Workspace(g, radius=0.0, z_max=0.0),
                bumps=_fresh_bumps(self._other_container_xys(), self.tall_obstacles),
                prompt="put down the container",
                gripper=1.0,
            )

        # Default: pick stage (handover above target at z=0.145 so policy descends naturally!)
        off = self._approach_offset()
        g = np.array([txy[0] + off[0], txy[1] + off[1], 0.145], dtype=float)
        return Stage(
            name=f"pick_{self.q_idx}_{col}",
            goal=g,
            sigma=np.array([0.025, 0.025, 0.035], dtype=float),
            workspace=Workspace(g, radius=0.060, z_max=0.26, guard=0.25),
            bumps=_fresh_bumps(other_xys, self.tall_obstacles),
            prompt=pick_prompt,
            gripper=1.0,
        )

    def _set_substage(self, name: str, cur_p: np.ndarray):
        self.substage = name
        self.stage_steps = 0
        self.hover_steps = 0
        self.grasp_steps = 0
        self.empty_close_steps = 0
        self.lifted_ok_steps = 0
        self.released_low_steps = 0
        if name not in ('putdown', 'putdown_lower', 'putdown_release', 'retreat'):
            self.putdown_cycles = 0
            self.putdown_lowered_ok = False
        if name not in ('pick', 'pregrasp', 'pick_grasp', 'lift'):
            self.pick_attempt_steps = 0
            self.hover_guard_count = 0
            self.grasped_low_steps = 0
        self._stage_obj = self._build_stage(cur_p)
        self._changed = True

    def _build_queue_after_settle(self, o):
        """Construct the ordered pick queue once the scene has settled."""
        # Verify tracker health and resolve via AnswerSheet if uncertain
        needed_tids = []
        planned = []
        used_tids = set()
        for req in self.requests:
            col = req["colour"]
            mode = req["mode"]
            cands = []
            for tid, tr in self.tracker.tracks.items():
                if tid in used_tids or tr["cube"] is None:
                    continue
                ok, sc = vt.colour_matches(col, tr["cube"])
                if ok:
                    cands.append((sc, tid, tr["xy"].copy()))
            cands.sort(key=lambda x: (x[0], x[1]))
            if not cands:
                # Uncertain: ask AnswerSheet on current scene
                chosen = self._ask_model_for_colour(o, col, exclude_tids=used_tids)
                if chosen is not None:
                    used_tids.add(chosen)
                    needed_tids.append(chosen)
                    planned.append({"tid": chosen, "colour": col, "xy": self.tracker.tracks[chosen]["xy"].copy()})
                continue
            if mode == "all":
                # Keep all strong matches (score <= 0.15), or all matches if none <= 0.15
                strong = [c for c in cands if c[0] <= 0.15]
                sel = strong if strong else cands
                for _, tid, xy in sel:
                    used_tids.add(tid)
                    needed_tids.append(tid)
                    planned.append({"tid": tid, "colour": col, "xy": xy})
            else:
                # If multiple tracks matched with ambiguous top score, check tracker health / model
                best_sc = cands[0][0]
                near_ties = [c for c in cands if abs(c[0] - best_sc) <= 0.04]
                tid = cands[0][1]
                if len(near_ties) > 1 or tid in (m_id for _, ms in self.tracker.merges for m_id in ms):
                    chosen = self._ask_model_for_colour(o, col, hint_tid=tid, exclude_tids=used_tids)
                    if chosen is not None:
                        tid = chosen
                used_tids.add(tid)
                needed_tids.append(tid)
                planned.append({"tid": tid, "colour": col, "xy": self.tracker.tracks[tid]["xy"].copy()})

        # Final check: if tracker had any merge on needed_tids during settle swaps, double-check first pick
        h = self.tracker.health(target_ids=needed_tids or None)
        ok_th, _ = ec.tracker_health(h, max_merges=0, max_unseen=15, keys=needed_tids or None)
        if not ok_th and planned:
            tid0 = planned[0]["tid"]
            chosen = self._ask_model_for_colour(o, planned[0]["colour"], hint_tid=tid0)
            if chosen is not None and chosen != tid0:
                planned[0]["tid"] = chosen
                planned[0]["xy"] = self.tracker.tracks[chosen]["xy"].copy()

        self.queue = planned
        self.q_idx = 0
        if self.log:
            self.log(f"vus settled queue: {[(p['tid'], p['colour'], np.round(p['xy'], 3).tolist()) for p in self.queue]}")

    def _ask_model_for_colour(self, o, colour: str, hint_tid: int | None = None, exclude_tids: set[int] | None = None) -> int | None:
        """Look-and-answer call (mark_keys=False when objects moved) mapped back to a track id."""
        self.trigger_counts["settle_look"] += 1
        fr_f, _ = _step_to_frames(o)
        sc = pg.detect(fr_f, expected_area=self.fast.expected_area)
        objs = [ob for ob in sc.objects if ob.kind in ("object", "large")]
        if not objs:
            return hint_tid
        # Map hint_tid to current Scene candidate id
        hint_str = None
        if hint_tid is not None and hint_tid in self.tracker.tracks:
            hxy = self.tracker.tracks[hint_tid]["xy"]
            best_ob = min(objs, key=lambda ob: np.linalg.norm(np.asarray(ob.xy) - hxy))
            if np.linalg.norm(np.asarray(best_ob.xy) - hxy) < 0.06:
                hint_str = f"candidate {best_ob.id} (tracker prediction)"
        q = (f"Which numbered container currently hides the {colour} cube? "
             f"Look at the earlier frame showing the coloured cubes before they were covered, "
             f"and identify the corresponding container in the current frame.")
        ans = self.sheet.ask(
            q, candidates=objs, current=o.rgb, keys=self.key_frames,
            hint=hint_str, n_answers=1, mark_keys=False, blends=0, crops=1,
        )
        if ans.ok and ans.ids:
            cid = ans.ids[0]
            ob = sc.by_id(cid)
            if ob is not None and self.tracker.tracks:
                tid = min(self.tracker.tracks.keys(),
                          key=lambda t: np.linalg.norm(self.tracker.tracks[t]["xy"] - np.asarray(ob.xy)))
                if exclude_tids is None or tid not in exclude_tids:
                    return tid
        return hint_tid

    def _rebuild_from_monitor(self, window, info) -> dict:
        self.trigger_counts["rebuild"] += 1
        it = self.current_item()
        col = it["colour"] if it else "target"
        txt = f"Broken premises: {info['broken']}. Target colour: {col}. Current tracker guess: {self.current_target_xy()}."
        ans, regions = self.ctx.rebuild(window.frames, txt)
        if isinstance(ans, dict) and ans.get("confident") and isinstance(ans.get("target_region"), int):
            reg_map = {r["id"]: r for r in (regions or [])}
            reg = reg_map.get(ans["target_region"])
            if reg is not None:
                return {"target_still_there": Resolution(True, list(reg["centre"][:2]), "model")}
        return {}

    def _on_premise_resolved(self, name: str, res: Resolution):
        if name == "scene_settled":
            self.settled = True
            return
        if name == "target_still_there" and isinstance(res.value, (list, tuple)) and len(res.value) >= 2:
            new_xy = np.asarray(res.value[:2], dtype=float)
            it = self.current_item()
            if it is not None and self.tracker.tracks:
                if res.how == "model":
                    tid = min(self.tracker.tracks.keys(),
                              key=lambda t: np.linalg.norm(self.tracker.tracks[t]["xy"] - new_xy))
                    it["tid"] = tid
                else:
                    tid = it["tid"]
                it["xy"] = new_xy
                if tid in self.tracker.tracks:
                    self.tracker.tracks[tid]["xy"] = new_xy.copy()
                self._stage_obj = self._build_stage(new_xy)
                self._changed = True

    def _reperceive_and_verify(self, o):
        """Re-perceive target xy from front+wrist; only query model (mark_keys=False) if missing or merged."""
        self.trigger_counts["reperceive_verify"] += 1
        it = self.current_item()
        if it is None:
            return
        fr_f, fr_w = _step_to_frames(o)
        sc = vt.detect_merged(fr_f, fr_w, merge_dist=0.045, expected_area=self.fast.expected_area)
        objs = [ob for ob in sc.objects if ob.kind in ("object", "large")]
        if not objs:
            return
        txy = self.current_target_xy()
        best_ob = min(objs, key=lambda ob: np.linalg.norm(np.asarray(ob.xy) - txy))
        dist = float(np.linalg.norm(np.asarray(best_ob.xy) - txy))
        had_merge = any(it["tid"] in ms for _, ms in self.tracker.merges)
        arm_over_target = (np.linalg.norm(o.p[:2] - txy[:2]) < 0.095 and o.p[2] < 0.24)
        full_container = (float(getattr(best_ob, "area", 0.0)) >= 0.0020 and float(getattr(best_ob, "top", 0.0)) >= 0.058)
        if dist < 0.085:
            if full_container and (dist < 0.015 or (not arm_over_target and dist < 0.055)):
                new_xy = np.asarray(best_ob.xy, dtype=float)
                it["xy"] = new_xy
                if it["tid"] in self.tracker.tracks:
                    self.tracker.tracks[it["tid"]]["xy"] = new_xy.copy()
            if not had_merge:
                return
        elif not had_merge and len(objs) < len(self.tracker.tracks):
            # Target likely still under arm occlusion; do not ask model needlessly
            return
        chosen = self._ask_model_for_colour(o, it["colour"], hint_tid=it["tid"])
        if chosen is not None and chosen in self.tracker.tracks:
            it["tid"] = chosen
            it["xy"] = self.tracker.tracks[chosen]["xy"].copy()

    # ---- runtime interface
    def stage(self) -> Stage:
        return self._stage_obj

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def forced_plan(self, o) -> dict | None:
        """Channel-potential motion via field.correction_path for non-contact positioning/transport stages.

        Never closes the gripper to grasp: pregrasp and retreats always use gripper=+1.0 (open);
        lift and putdown_lower only run after a verified policy grasp.
        """
        if self.monitor.hold or not self.settled:
            return None
        if self.substage in ("pregrasp", "retreat_retry", "detour", "retreat", "putdown_release"):
            st = self.stage()
            n = 6 if self.substage == "putdown_release" else 8
            pts, _ = correction_path(st, o.p, n, max_step=0.012)
            return {"name": f"channel_{self.substage}", "points": pts, "grippers": [1.0] * len(pts)}
        if self.substage in ("lift", "putdown_lower"):
            st = self.stage()
            pts, _ = correction_path(st, o.p, 8, max_step=0.012)
            return {"name": f"channel_{self.substage}", "points": pts, "grippers": [-1.0] * len(pts)}
        return None

    def gripper(self, o, policy_g: float) -> float:
        """Task-level gripper guard: prevent mid-air drops in putdown and re-grasping in retreat/pregrasp."""
        if self.substage in ("settle", "detour", "pregrasp", "retreat_retry", "retreat", "putdown_release"):
            return 1.0
        if self.substage == "done":
            return -1.0 if self.final_picked_hold else 1.0
        if self.substage in ("lift", "putdown_lower"):
            return -1.0
        if self.substage == "putdown":
            if o.p[2] > 0.095:
                return -1.0
            return policy_g
        return policy_g

    def update(self, o) -> list[str]:
        ev = []
        self.stage_steps += 1
        fr_f, fr_w = _step_to_frames(o)
        # Update fast container detections and tracker every step
        dets = self.fast.detect(fr_f, fr_w, merge_dist=0.045)
        self.last_dets = dets
        self.last_wrist_dets = self.fast.detect_view(fr_w) if fr_w is not None else None
        mask_xy = o.p[:2] if (self.settled and o.p[2] < 0.30) else None
        self.tracker.step(dets, src_idx=o.step, mask_near_xy=mask_xy, expect_static=(self.settled and self.monitor.win is None))

        was_settled = self.settled
        status = self.monitor.update(o, o.step)

        if not was_settled and self.settled:
            self._build_queue_after_settle(o)
            if self.queue:
                txy = self.current_target_xy()
                det = self._check_tall_detour(o.p, txy)
                if det is not None:
                    self.detour_xy = det
                    self._set_substage("detour", o.p)
                else:
                    self._set_substage("pick", o.p)
                ev.append(f"settled -> start pick 0 ({self.queue[0]['colour']})")
            else:
                self._set_substage("done", o.p)
                ev.append("settled -> empty queue fallback")
            return ev

        if self.monitor.hold or not self.settled:
            return ev
        if self.substage == "done":
            if self.final_picked_hold and self.stage_steps >= 35:
                it_f = self.current_item()
                if it_f is not None:
                    self.final_picked_hold = False
                    self.fc.fail(it_f["tid"], approach=self.cur_approach, why="final hold did not complete")
                    self.cur_approach = self.fc.next_approach(it_f["tid"], self.APPROACHES) or "top-grasp"
                    self._set_substage("retreat_retry", o.p)
                    ev.append("final hold incomplete -> retry")
            return ev

        it = self.current_item()
        if it is None:
            self._set_substage("done", o.p)
            return ev
        txy = self.current_target_xy()

        if self.substage == "detour":
            if self.detour_xy is None or np.linalg.norm(o.p[:2] - self.detour_xy) < 0.04 or self.stage_steps > 50:
                self._set_substage("pick", o.p)
                ev.append("detour done -> pick")
            return ev

        if self.substage == "retreat_retry":
            if o.p[2] >= 0.155 or self.stage_steps >= 22:
                if self.pending_reperceive:
                    self.pending_reperceive = False
                    self._reperceive_and_verify(o)
                self._set_substage("pregrasp", o.p)
                ev.append(f"retry pregrasp {self.q_idx} ({self.cur_approach})")
            return ev

        if self.substage in ("pick", "pregrasp", "pick_grasp", "lift"):
            self.pick_attempt_steps += 1
            raw_holding = (0.008 < o.finger < 0.032 and o.cmd_gripper < 0)
            if raw_holding and 0.042 < o.p[2] < 0.115:
                self.grasped_low_steps += 1
            elif o.finger >= 0.033 or o.finger <= 0.006 or o.cmd_gripper > 0:
                self.grasped_low_steps = 0
            holding = raw_holding and (self.grasped_low_steps >= 3)
            empty_closed = (o.finger <= 0.006 and o.cmd_gripper < 0 and o.p[2] < 0.115)

            if empty_closed:
                self.empty_close_steps += 1
            else:
                self.empty_close_steps = 0

            # Success check: lifted container above evaluator threshold (0.15 m bin z -> tcp z > 0.165 m)
            is_final = (self.q_idx + 1 >= len(self.queue))
            lift_z = 0.178 if is_final else 0.168
            if holding and o.p[2] >= lift_z:
                self.lifted_ok_steps += 1
            else:
                self.lifted_ok_steps = 0

            if self.lifted_ok_steps >= (3 if is_final else 2) or (holding and o.p[2] >= 0.188):
                self.fc.success(it["tid"])
                self.picked_tids.add(it["tid"])
                self.put_xy = txy.copy()
                if not is_final:
                    self._set_substage("putdown", o.p)
                    ev.append(f"picked {self.q_idx} ({it['colour']}) -> putdown")
                else:
                    self.final_picked_hold = True
                    self._set_substage("done", o.p)
                    ev.append(f"picked final {self.q_idx} ({it['colour']})")
                return ev

            # Lift assist: once the policy has grasped the container, carry it up cleanly
            if self.substage != "lift":
                if holding:
                    self.grasp_steps += 1
                else:
                    self.grasp_steps = 0
                lift_after = 5 if self.substage == "pick_grasp" else 18
                if self.grasp_steps >= lift_after:
                    self.trigger_counts["lift_assist"] += 1
                    self._set_substage("lift", o.p)
                    ev.append("lift assist")
                    return ev
            else:
                if (not holding and self.stage_steps > 10) or self.stage_steps >= 40:
                    why_l = "dropped during lift" if not holding else "lift timeout"
                    self.fc.fail(it["tid"], approach=self.cur_approach, why=why_l)
                    self.cur_approach = self.fc.next_approach(it["tid"], self.APPROACHES) or "top-grasp"
                    self._set_substage("retreat_retry", o.p)
                    ev.append(f"{why_l} -> retry")
                    return ev

            # Pregrasp exit: hand over to policy in tight pick_grasp workspace so every grasp is the policy's
            if self.substage == "pregrasp":
                ex_z = 0.059 if self.cur_approach == "pregrasp-low" else 0.064
                off = self._approach_offset()
                if (o.p[2] <= ex_z and np.linalg.norm(o.p[:2] - (txy[:2] + off)) < 0.025) or self.stage_steps >= 25:
                    self._set_substage("pick_grasp", o.p)
                    ev.append("pregrasp done -> policy grasp")
                    return ev

            # Hover guard (policy hovers over unfamiliar object without descending)
            if self.substage == "pick" and self.hover_guard_count < 2:
                if np.linalg.norm(o.p[:2] - txy[:2]) < 0.065 and o.p[2] > 0.115 and o.finger > 0.028:
                    self.hover_steps += 1
                else:
                    self.hover_steps = 0
                if self.hover_steps >= 28:
                    self.trigger_counts["hover_pregrasp"] += 1
                    self.hover_guard_count += 1
                    self._set_substage("pregrasp", o.p)
                    ev.append("hover guard -> pregrasp")
                    return ev

            # Failure & retry on empty close, pick_grasp stall (policy did not grasp), or pick timeout
            grasp_stall = (self.substage == "pick_grasp" and self.stage_steps >= 36 and not holding)
            pick_stall = (self.substage == "pick" and self.pick_attempt_steps >= 140 and self.stage_steps >= 25)
            if self.empty_close_steps >= 6 or grasp_stall or pick_stall:
                why = ("gripper closed empty" if self.empty_close_steps >= 6
                       else ("grasp handover timeout" if grasp_stall else "pick timeout"))
                act = self.fc.fail(it["tid"], approach=self.cur_approach, why=why)
                if act == "reperceive":
                    self.pending_reperceive = True
                if act == "give_up":
                    # Never skip target order in VideoUnmaskSwap (picking out of order is an immediate fail);
                    # reperceive and cycle approaches cleanly.
                    self.pending_reperceive = True
                    self.fc.success(it["tid"])
                    self.cur_approach = "top-grasp"
                    self._set_substage("retreat_retry", o.p)
                    ev.append(f"cycle retry {it['tid']} after {why} -> reperceive")
                    return ev
                self.cur_approach = self.fc.next_approach(it["tid"], self.APPROACHES) or "pregrasp-low"
                self._set_substage("retreat_retry", o.p)
                ev.append(f"pick fail ({why}) -> retreat_retry ({self.cur_approach})")
                return ev

        elif self.substage in ("putdown", "putdown_lower", "putdown_release"):
            if o.p[2] <= 0.095:
                self.putdown_lowered_ok = True
            released = (o.finger >= 0.035 and self.stage_steps >= 5 and self.putdown_lowered_ok)
            if released and o.p[2] >= 0.145:
                self._advance_after_putdown(o, ev)
                return ev
            if released:
                self.released_low_steps += 1
                if self.released_low_steps >= 6 or (self.substage == "putdown_release" and self.released_low_steps >= 3):
                    self.trigger_counts["retreat_assist"] += 1
                    self._set_substage("retreat", o.p)
                    ev.append("released -> retreat")
                    return ev
            else:
                self.released_low_steps = 0
                if self.substage == "putdown" and self.stage_steps >= 45 and o.p[2] > 0.115:
                    self.trigger_counts["putdown_lower"] += 1
                    self.putdown_cycles += 1
                    self._set_substage("putdown_lower", o.p)
                    ev.append("putdown hover -> lower")
                    return ev
                if self.substage == "putdown" and self.putdown_cycles >= 1 and self.stage_steps >= 20:
                    self._set_substage("putdown_release", o.p)
                    ev.append("policy did not release -> putdown_release")
                    return ev
                if self.substage == "putdown_lower" and (o.p[2] <= 0.082 or self.stage_steps >= 35):
                    self._set_substage("putdown_release", o.p)
                    ev.append("putdown lowered -> putdown_release")
                    return ev
                if self.substage == "putdown_release" and self.stage_steps >= 18:
                    self._set_substage("retreat", o.p)
                    ev.append("putdown_release done -> retreat")
                    return ev

        elif self.substage == "retreat":
            if o.p[2] >= 0.155 or self.stage_steps >= 30:
                self._advance_after_putdown(o, ev)
                return ev

        return ev

    def _advance_after_putdown(self, o, ev: list[str]):
        self.q_idx += 1
        self.cur_approach = "top-grasp"
        self.pending_reperceive = False
        if self.q_idx < len(self.queue):
            txy = self.current_target_xy()
            det = self._check_tall_detour(o.p, txy)
            if det is not None:
                self.detour_xy = det
                self._set_substage("detour", o.p)
            else:
                self._set_substage("pick", o.p)
            ev.append(f"putdown done -> pick {self.q_idx} ({self.queue[self.q_idx]['colour']})")
        else:
            self._set_substage("done", o.p)
            ev.append("all targets complete")

    def ledger(self) -> dict:
        return {
            "stage": self.stage().name,
            "substage": self.substage,
            "q_idx": self.q_idx,
            "queue_len": len(self.queue),
            "premises": self.monitor.ledger(),
            "tracker_health": self.tracker.health(),
            "triggers": self.trigger_counts,
            "retries": self.fc.summary(),
            "fallback_ladder": self.ladder.counts(),
            "sheet": self.sheet.stats(),
        }


def _load_video_packets(ctx) -> list[dict]:
    """Fetch full front+wrist conditioning video from sim.frames, falling back to dump/demo.npz."""
    from plus_episode import FRONT_EXTRINSIC, fetch_video
    sim = getattr(getattr(ctx, "episode", None), "sim", None)
    if sim is not None and ctx.video_len > 0:
        try:
            vid, _ = fetch_video(sim, log=ctx.log)
            if vid:
                return vid
        except Exception as exc:
            ctx.log(f"vus fetch_video fallback to demo.npz: {exc!r}")
    npz_path = Path(ctx.dump) / "demo.npz"
    if not npz_path.exists():
        return []
    d = np.load(npz_path)
    n = max(0, len(d["rgb"]) - 1)
    ext = np.asarray(ctx.reset.get("extrinsic", FRONT_EXTRINSIC), dtype=float)
    intr = ctx.reset.get("intrinsics")
    out = []
    for i in range(n):
        out.append({
            "rgb": d["rgb"][i],
            "depth": d["depth"][i].astype(float),
            "extrinsic": ext,
            "intrinsics": intr,
            "joints": d["joints"][i],
            "eef": d["eef"][i],
            "finger": float(d["gripper"][i, 0]),
            "src_index": int(d["src_index"][i]) if "src_index" in d else i,
        })
    return out


def build_plus(ctx):
    """Compile VideoUnmaskSwap field from conditioning video + reset observation."""
    vid = _load_video_packets(ctx)
    analysis = vt.analyze_video(vid, ctx.reset, ctx.instruction, log=ctx.log)

    key_frames = []
    t_cube = analysis.get("t_cube_last")
    if t_cube is not None and 0 <= t_cube < len(vid):
        key_frames.append(("last frame with uncovered cubes", vid[t_cube]["rgb"]))
    t_cov = analysis.get("t_cover")
    if t_cov is not None and 0 <= t_cov < len(vid):
        key_frames.append(("first frame after containers covered cubes", vid[t_cov]["rgb"]))

    var = (os.environ.get("COMPASS_VUS_VARIANT") or os.environ.get("COMPASS_VPO_VARIANT") or "").lower()
    if var == "nomodel":
        ctx.max_calls = 0
    sheet = asr.AnswerSheet(
        max_calls=int(ctx.max_calls),
        max_seconds=300,
        timeout=100,
        cache_dir=Path(ctx.out) / "looks",
        log=ctx.log,
    )
    ladder = pr.FallbackLadder(log=ctx.log)

    if analysis["uncertain"] and (not analysis["requests"] or any("not found" in r or "instruction" in r for r in analysis["reasons"])):
        ctx.log(f"vus build_plus uncertain ({analysis['reasons']}): calling compile skill")
        ans = ctx.compile()
        if isinstance(ans, dict) and ans.get("confident") and ans.get("targets"):
            new_reqs = []
            for t in ans["targets"]:
                col = str(t.get("colour", "")).lower()
                mode = str(t.get("mode", "one"))
                if col:
                    new_reqs.append({"colour": col, "mode": mode, "clause": "compiled"})
            if new_reqs:
                analysis["requests"] = new_reqs

    field = VUSField(ctx, analysis, key_frames, sheet, ladder)
    if analysis["uncertain"]:
        field.trigger_counts["compile_look"] += 1
    return field
