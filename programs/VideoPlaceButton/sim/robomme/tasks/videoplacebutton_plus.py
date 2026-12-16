"""COMPASS2-High fine skill for RoboMME-Plus VideoPlaceButton.

Architecture:
  1. Multi-frame geometry-first layout detection (`vpb_perception.detect_layout_multiframe`) using
     front + wrist RGB-D (`plus_geo`, `h_min=0.004`), separating flat target rings, cubes, and button
     purely by 3D geometry (invariant to `ring_colors` and lighting).
  2. Stride-invariant conditioning-video event extraction (button press + multi-cube pick/place
     transports identified by 3 redundant cues: cube tracking, mid-transport absence, before/after RGB).
  3. Dual-solver post-placement target swap tracking:
       - Solver A: exact parametric two-lane swap matcher (`|P| in {2,4,6}`), auto-fitting lane offset.
       - Solver B: general constant-velocity Hungarian tracker (handles 3-cycles / non-symmetric motion).
  4. Proactive High-Effort VLM verification (`AnswerSheet`, `effort="high"`, `timeout=110`, unbiased
     prompts with event-spanning dense local frames) for cube/lighting ambiguity, multi-cube or
     multi-placement event selection, and any 4-slot / arm-occluded / low-margin swap window.
  5. Staged potential-field execution (`field.py`):
       - `approach_cube` (channel potential, high-altitude detour over non-target bumps)
       - `pick_cube` (frozen `pi0.5` executes contact grasp inside non-target-guarded `W_k`, with
         hover pre-position and wrist+front re-localization on empty close / slip)
       - `lift_cube` -> `transport_over_target` -> `descend_place` -> `release_cube` -> `retreat`
         (pure `field.py` channel potential stages with fresh per-stage bumps & measured transitions).
  6. Live `PremiseMonitor` (`TargetSlotStillThere`) watching the target ring during execution in case
     targets swap live after reset, holding at safe altitude and resolving/rebuilding on settlement.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from field import Bump, Stage, Workspace, correction_path
from tasks import plus_geo as pg
from tasks import vpb_perception as vp
from tasks.answer_sheet import AnswerSheet
from tasks.plus_retry import FailureCounter, FallbackLadder
from tasks.premises import BROKEN, OK, UNKNOWN, Check, Premise, PremiseMonitor, Resolution
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="VideoPlaceButton",
    build_plus="tasks.videoplacebutton_plus:build_plus",
    skill="videoplacebutton",
    injector="tools.videoplacebutton.inject:make",
    opts={
        "max_model_calls": 6,
        "max_model_seconds": 380,
        "vlm_timeout": 110,
        "vlm_effort": "high",
        "reserve_steps": 140,
    },
)


# --------------------------------------------------------------------------- live execution premise
class TargetSlotStillThere(Premise):
    """Watches whether the target ring is still sitting at the expected slot during execution.

    Returns UNKNOWN (never BROKEN) while occluded by the robot arm or once releasing/retreating.
    If targets swap live during execution, triggers a bounded hold window, then resolves the new
    slot via `track_target_through_swaps` (or High-Effort VLM rebuild if uncertain).
    """

    name = "target_slot_still_there"
    cost = 0
    stale_after = None

    def __init__(self, layout: dict, slot_idx: int, field_ref):
        self.layout = layout
        self.slot_idx = int(slot_idx)
        self.field_ref = field_ref
        self._vac_streak = 0

    def update_slot(self, slot_idx: int):
        self.slot_idx = int(slot_idx)
        self._vac_streak = 0

    def check(self, o, step: int) -> Check:
        # Keep watching during descend_place while still high enough to abort & hold (z > 0.060)!
        if self.field_ref.stage_name in ("release_cube", "retreat"):
            return Check(OK)
        if self.field_ref.stage_name == "descend_place" and float(o.p[2]) <= 0.060:
            return Check(OK)
        slots = self.layout["slots"]
        if self.slot_idx is None or self.slot_idx >= len(slots):
            return Check(UNKNOWN, "no target slot")
        slot_xy = slots[self.slot_idx]
        K = self.layout["K"]
        ext = o.extrinsic if o.extrinsic is not None else self.layout["extrinsic"]
        world = pg.backproject(o.depth, ext, K)
        rm = pg.robot_mask(world, o.q, eef=o.p, margin=0.022)
        u, v = vp.project_xy(slot_xy, K, ext, z=0.004)
        ui, vi = int(round(u)), int(round(v))
        H, W = o.rgb.shape[:2]
        v0, v1 = max(0, vi - 6), min(H, vi + 7)
        u0, u1 = max(0, ui - 6), min(W, ui + 7)
        rm_p = rm[v0:v1, u0:u1]
        if rm_p.mean() > 0.35:
            return Check(UNKNOWN, "target slot occluded by arm")
        pz = world[v0:v1, u0:u1, 2]
        vis = np.isfinite(pz) & (~rm_p)
        z90 = float(np.percentile(pz[vis] - self.layout["table_z"], 90)) if vis.sum() >= 4 else 0.0
        if z90 > 0.022:
            return Check(OK, "occupied")
        zm = float(np.mean(pz[vis] - self.layout["table_z"])) if vis.sum() >= 4 else 0.006
        if zm < 0.0024:
            self._vac_streak += 1
            if self._vac_streak >= 2:
                return Check(BROKEN, f"slot S{self.slot_idx} vacant (zm={zm:.4f}, z90={z90:.4f})")
            return Check(UNKNOWN, "transient vacancy")
        # While a swap window is already open, do not declare settled until EVERY unoccluded slot has landed!
        mon = getattr(self.field_ref, "monitor", None)
        if mon is not None and mon.hold:
            for j, s_xy in enumerate(slots):
                if j == self.slot_idx:
                    continue
                uj, vj = vp.project_xy(s_xy, K, ext, z=0.004)
                uji, vji = int(round(uj)), int(round(vj))
                vj0, vj1 = max(0, vji - 6), min(H, vji + 7)
                uj0, uj1 = max(0, uji - 6), min(W, uji + 7)
                rm_j = rm[vj0:vj1, uj0:uj1]
                if rm_j.mean() > 0.35:
                    continue
                pz_j = world[vj0:vj1, uj0:uj1, 2]
                vis_j = np.isfinite(pz_j) & (~rm_j)
                if vis_j.sum() >= 4:
                    zm_j = float(np.mean(pz_j[vis_j] - self.layout["table_z"]))
                    if zm_j < 0.0024:
                        return Check(BROKEN, f"swap still in flight (slot S{j} vacant zm={zm_j:.4f})")
        self._vac_streak = 0
        return Check(OK)

    def resolve(self, window) -> Resolution | None:
        if len(window.frames) < 4:
            return None
        try:
            rgbs = np.stack([o.rgb for _, o in window.frames])
            depths = np.stack([np.asarray(o.depth).squeeze() for _, o in window.frames])
            eefs = np.stack([np.concatenate([o.p, o.rpy]) for _, o in window.frames])
            grips = np.array([[o.finger, o.finger] for _, o in window.frames])
            joints = np.stack([o.q for _, o in window.frames])
            src_idx = np.array([int(s) for s, _ in window.frames])
            # Append last frame twice so track_target_through_swaps includes the settled end frame
            rgbs = np.concatenate([rgbs, rgbs[-1:]], axis=0)
            depths = np.concatenate([depths, depths[-1:]], axis=0)
            eefs = np.concatenate([eefs, eefs[-1:]], axis=0)
            grips = np.concatenate([grips, grips[-1:]], axis=0)
            joints = np.concatenate([joints, joints[-1:]], axis=0)
            src_idx = np.concatenate([src_idx, src_idx[-1:] + 1], axis=0)

            res = vp.track_target_through_swaps(
                rgbs, depths, eefs, grips, joints, src_idx, self.layout,
                start_idx=0, init_slot=self.slot_idx,
            )
            if res["ok"] and not res["uncertain_windows"] and res["final_slot"] != self.slot_idx:
                return Resolution(True, int(res["final_slot"]), "live_swap_tracker")
        except Exception:
            pass
        return None

    def best_guess(self, window) -> Resolution:
        return Resolution(True, int(self.slot_idx), "best_guess:stay", uncertain=True)


def _quat_left_mul_z(q_wxyz: np.ndarray, yaw_rad: float) -> np.ndarray:
    """Left-multiply unit quaternion q_wxyz by a pure world-Z rotation of yaw_rad."""
    cw, sw = float(np.cos(0.5 * yaw_rad)), float(np.sin(0.5 * yaw_rad))
    w, x, y, z = [float(v) for v in q_wxyz]
    out = np.array([
        cw * w - sw * z,
        cw * x - sw * y,
        cw * y + sw * x,
        cw * z + sw * w,
    ], dtype=float)
    return out / (np.linalg.norm(out) + 1e-12)


# --------------------------------------------------------------------------- field implementation
class VideoPlaceButtonField:
    """Staged potential-field controller for VideoPlaceButton (original + Plus)."""

    STAGES = (
        "approach_cube",
        "pick_cube",
        "lift_cube",
        "transport_over_target",
        "descend_place",
        "release_cube",
        "retreat",
    )

    def __init__(self, ctx, analysis: dict, sheet: AnswerSheet | None, enable_vlm: bool = True):
        self.ctx = ctx
        self.log = ctx.log
        self.analysis = analysis
        self.layout = analysis["layout"]
        self.sheet = sheet
        self.enable_vlm = enable_vlm
        self.parsed = analysis["parsed"]
        self.ladder = FallbackLadder(log=ctx.log)
        self.fail_counter = FailureCounter(reperceive_after=2, give_up_after=5, log=ctx.log)

        self.cube_idx = analysis["cube_idx"]
        self.final_slot = analysis["final_slot"]
        self.cube_xy = np.asarray(analysis["cube_xy"], dtype=float) if analysis["cube_xy"] is not None else np.array([0.0, 0.0])
        self.cube_yaw = float(analysis.get("cube_yaw", 0.0))
        self.target_xy = np.asarray(analysis["target_xy"], dtype=float) if analysis["target_xy"] is not None else np.array([0.0, 0.0])
        self._base_home_quat = ctx.episode.home_quat.copy() if hasattr(ctx.episode, "home_quat") else np.array([0.0, 1.0, 0.0, 0.0])
        self._apply_pick_orientation(self.cube_yaw)

        # Measured cube height from reset depth (fallback 0.04 m)
        if self.cube_idx is not None and self.cube_idx < len(self.layout["cubes_reset"]):
            self.cube_top = float(np.clip(self.layout["cubes_reset"][self.cube_idx]["top"], 0.030, 0.055))
            self.cube_color = self.parsed["color"] or self.layout["cubes_reset"][self.cube_idx]["colour_name"]
        else:
            self.cube_top = 0.040
            self.cube_color = self.parsed["color"] or "red"

        self.stage_idx = 0
        self._changed = True
        self._stage_steps = 0
        self._grasp_hold_steps = 0
        self._prev_finger = 0.04
        self._recent_low_steps = 999
        self._empty_close_steps = 0
        self._hover_steps = 0
        self._slip_steps = 0
        self._release_open_steps = 0
        self._descend_stall_steps = 0
        self._last_descend_z = 1.0
        self._lift_xy = self.cube_xy.copy()
        self._prepos_count = 0
        self._refined_cube = False

        # Live execution premise monitor (watches for unseen live target swaps!)
        self.slot_premise = TargetSlotStillThere(self.layout, self.final_slot or 0, self)
        self.monitor = PremiseMonitor(
            [self.slot_premise],
            step_limit=ctx.step_limit,
            reserve=int(ctx.opts.get("reserve_steps", 140)),
            quiet=6,
            quiet_max=80,
            keep_every=2,
            max_frames=32,
            rebuild=self._rebuild_target_slot,
            on_resolved=self._on_premise_resolved,
            log=ctx.log,
            trace=ctx.trace,
        )

        self._cur_stage = self._build_stage(self.stage_idx)

    @property
    def stage_name(self) -> str:
        return self.STAGES[self.stage_idx]

    def _say(self, msg: str):
        if self.log:
            self.log(f"  vpb_field: {msg}")

    # ---- fresh per-stage Bump builders (NEVER share Bump instances across stages!)
    def _make_pick_bumps(self) -> list[Bump]:
        bumps = []
        for i, c in enumerate(self.layout["cubes_reset"]):
            if i == self.cube_idx:
                continue
            d = float(np.linalg.norm(c["xy"] - self.cube_xy))
            if d > 0.045:
                r = min(0.040, max(0.018, d - 0.038))
                bumps.append(Bump(f"non_target_cube_{i}", np.array([c["xy"][0], c["xy"][1], 0.025]), np.array([r, r, 0.055])))
        for i, b_xy in enumerate(self.layout["buttons"]):
            d = float(np.linalg.norm(b_xy - self.cube_xy))
            if d > 0.055:
                r = min(0.046, max(0.022, d - 0.040))
                bumps.append(Bump(f"button_{i}", np.array([b_xy[0], b_xy[1], 0.025]), np.array([r, r, 0.055])))
        return bumps

    def _make_place_bumps(self) -> list[Bump]:
        bumps = []
        for i, s_xy in enumerate(self.layout["slots"]):
            if i == self.final_slot:
                continue
            d = float(np.linalg.norm(s_xy - self.target_xy))
            if d > 0.055:
                r = min(0.034, max(0.016, d - 0.042))
                bumps.append(Bump(f"wrong_target_{i}", np.array([s_xy[0], s_xy[1], 0.015]), np.array([r, r, 0.045])))
        for i, c in enumerate(self.layout["cubes_reset"]):
            if i == self.cube_idx:
                continue
            d = float(np.linalg.norm(c["xy"] - self.target_xy))
            if d > 0.055:
                r = min(0.038, max(0.018, d - 0.040))
                bumps.append(Bump(f"cube_{i}", np.array([c["xy"][0], c["xy"][1], 0.025]), np.array([r, r, 0.055])))
        for i, b_xy in enumerate(self.layout["buttons"]):
            d = float(np.linalg.norm(b_xy - self.target_xy))
            if d > 0.060:
                r = min(0.044, max(0.022, d - 0.042))
                bumps.append(Bump(f"button_{i}", np.array([b_xy[0], b_xy[1], 0.025]), np.array([r, r, 0.055])))
        return bumps

    def _build_stage(self, idx: int) -> Stage:
        name = self.STAGES[idx]
        cx, cy = float(self.cube_xy[0]), float(self.cube_xy[1])
        tx, ty = float(self.target_xy[0]), float(self.target_xy[1])
        if self._prepos_count % 3 == 1:
            prompt_pick = "pick up the cube"
        elif self._prepos_count % 3 == 2:
            prompt_pick = self.ctx.instruction
        else:
            prompt_pick = f"pick up the {self.cube_color} cube"
        prompt_place = "place the cube onto the target"

        if name == "approach_cube":
            g = np.array([cx, cy, 0.100])
            return Stage(
                name=name, goal=g, sigma=[0.04, 0.04, 0.05],
                workspace=Workspace(g, 0.0, 0.0),
                bumps=self._make_pick_bumps(),
                prompt=prompt_pick, gripper=1.0, transit_z=0.17, floor_z=0.08,
            )
        if name == "pick_cube":
            g = np.array([cx, cy, 0.088])
            return Stage(
                name=name, goal=g, sigma=[0.040, 0.040, 0.050],
                workspace=Workspace(np.array([cx, cy, 0.05]), radius=0.072, z_max=0.19, guard=0.25),
                bumps=self._make_pick_bumps(),
                prompt=prompt_pick, gripper=None, transit_z=0.16, floor_z=0.012,
            )
        if name == "lift_cube":
            lx, ly = float(self._lift_xy[0]), float(self._lift_xy[1])
            g = np.array([lx, ly, 0.170])
            return Stage(
                name=name, goal=g, sigma=[0.03, 0.03, 0.05],
                workspace=Workspace(g, 0.0, 0.0),
                bumps=[],
                prompt=prompt_place, gripper=-1.0, transit_z=0.17, floor_z=0.018,
            )
        if name == "transport_over_target":
            g = np.array([tx, ty, 0.170])
            return Stage(
                name=name, goal=g, sigma=[0.03, 0.03, 0.04],
                workspace=Workspace(g, 0.0, 0.0),
                bumps=self._make_place_bumps(),
                prompt=prompt_place, gripper=-1.0, transit_z=0.18, floor_z=0.13,
            )
        if name == "descend_place":
            g = np.array([tx, ty, 0.020])
            return Stage(
                name=name, goal=g, sigma=[0.015, 0.015, 0.04],
                workspace=Workspace(g, 0.0, 0.0),
                bumps=self._make_place_bumps(),
                prompt=prompt_place, gripper=-1.0, transit_z=0.16, floor_z=0.016,
            )
        if name == "release_cube":
            g = np.array([tx, ty, 0.022])
            return Stage(
                name=name, goal=g, sigma=[0.02, 0.02, 0.03],
                workspace=Workspace(g, 0.0, 0.0),
                bumps=[],
                prompt=prompt_place, gripper=1.0, transit_z=0.16, floor_z=0.016,
            )
        # retreat
        g = np.array([tx, ty, 0.13])
        return Stage(
            name="retreat", goal=g, sigma=[0.03, 0.03, 0.05],
            workspace=Workspace(g, 0.0, 0.0),
            bumps=[],
            prompt=prompt_place, gripper=1.0, transit_z=0.16, floor_z=0.02,
        )

    def _apply_pick_orientation(self, yaw_rad: float):
        if hasattr(self.ctx.episode, "home_quat"):
            self.ctx.episode.home_quat = _quat_left_mul_z(self._base_home_quat, yaw_rad)
            self.ctx.episode.restore_orientation = True

    def _enter(self, idx: int, reason: str = "") -> str:
        self.stage_idx = idx
        st_name = self.STAGES[idx]
        if st_name in ("approach_cube", "pick_cube"):
            self._apply_pick_orientation(self.cube_yaw)
        else:
            self.ctx.episode.restore_orientation = False
        self._changed = True
        self._stage_steps = 0
        self._grasp_hold_steps = 0
        self._prev_finger = 0.04
        self._recent_low_steps = 999
        self._empty_close_steps = 0
        self._hover_steps = 0
        self._slip_steps = 0
        self._release_open_steps = 0
        self._descend_stall_steps = 0
        self._last_descend_z = 1.0
        self._cur_stage = self._build_stage(idx)
        return f"stage -> {self.stage_name}" + (f" ({reason})" if reason else "")

    # ---- live re-perception of cube (front + wrist RGB-D, strict color + non-target guard!)
    def _relocalize_cube(self, o, max_jump: float = 0.065) -> bool:
        try:
            frames = [pg.frame_from_obs(o, "front")]
            if o.wrist_depth is not None and o.wrist_extrinsic is not None:
                frames.append(pg.frame_from_obs(o, "wrist"))
            sc = pg.detect_views(frames, h_min=0.014) if len(frames) > 1 else pg.detect(frames[0], h_min=0.014)
            _, cubes, _, _ = vp.classify_scene_objects(sc)
            if any(c.area > 0.0032 for c in cubes):
                sc_sp = pg.detect(frames[0], h_min=0.014, expected_area=0.0019, solidity=0.95)
                _, c_sp, _, _ = vp.classify_scene_objects(sc_sp)
                c_sp = [c for c in c_sp if all(float(np.linalg.norm(c.xy - b)) >= 0.055 for b in self.layout["buttons"])]
                if len(c_sp) > len(cubes):
                    cubes = c_sp
            if not cubes:
                return False
            non_target_xys = [c["xy"] for i, c in enumerate(self.layout["cubes_reset"]) if i != self.cube_idx]
            best_o, best_cost = None, 9e9
            for c in cubes:
                c_xy = np.asarray(c.xy, dtype=float)
                # Never jump onto a known non-target cube (allow close touching cubes up to 0.032 m separation)
                if any(float(np.linalg.norm(c_xy - nt)) < 0.032 for nt in non_target_xys):
                    continue
                d_xy = float(np.linalg.norm(c_xy - self.cube_xy))
                if d_xy > max_jump:
                    continue
                d_col = vp._color_distance(np.asarray(c.colour["rgb"], dtype=float), self.cube_color) if self.cube_color else 0.0
                if self.cube_color and not self.layout["lighting_anomalous"] and d_col > 0.30:
                    continue
                cost = d_xy * 2.0 + d_col * 0.5
                if cost < best_cost:
                    best_cost, best_o = cost, c
            if best_o is not None:
                self.cube_xy = np.asarray(best_o.xy, dtype=float)
                self.cube_top = float(np.clip(best_o.top, 0.030, 0.055))
                ext = o.extrinsic if o.extrinsic is not None else self.layout["extrinsic"]
                nbrs = non_target_xys + list(self.layout["buttons"])
                self.cube_yaw = vp.estimate_cube_yaw(o.depth, ext, self.layout["K"], self.cube_xy, self.layout["table_z"], neighbor_xys=nbrs)
                if self.stage_name in ("approach_cube", "pick_cube"):
                    self._apply_pick_orientation(self.cube_yaw)
                return True
        except Exception:
            pass
        return False

    # ---- live premise rebuild & resolution
    def _rebuild_target_slot(self, window, info) -> dict:
        if not self.enable_vlm or self.sheet is None or len(window.frames) < 2:
            return {}
        try:
            rgbs = np.stack([o.rgb for _, o in window.frames] + [window.frames[-1][1].rgb])
            src_idx = np.array([int(s) for s, _ in window.frames] + [int(window.frames[-1][0]) + 1])
            win_entry = {"win": 900 + self.monitor.n_rebuilds, "t_a": 0, "t_b": len(window.frames) - 1}
            vs = vp.vlm_verify_swap_window(self.sheet, rgbs, src_idx, self.layout, win_entry, self.final_slot)
            if vs is not None and vs["confidence"] in ("high", "medium"):
                return {self.slot_premise.name: Resolution(True, int(vs["end_slot"]), "vlm_live_rebuild")}
        except Exception:
            pass
        return {}

    def _on_premise_resolved(self, name: str, r: Resolution):
        if name == self.slot_premise.name and r.decided and isinstance(r.value, int):
            new_s = int(r.value)
            if 0 <= new_s < len(self.layout["slots"]) and new_s != self.final_slot:
                self._say(f"live target slot updated: S{self.final_slot} -> S{new_s} ({r.how})")
                self.final_slot = new_s
                self.target_xy = self.layout["slots"][new_s].copy()
                self.slot_premise.update_slot(new_s)
                if self.stage_name == "descend_place":
                    self._enter(3, f"target moved during descent -> re-transport to S{new_s}")
                else:
                    self._cur_stage = self._build_stage(self.stage_idx)

    # ---- runtime.run_episode interface
    def stage(self) -> Stage:
        return self._cur_stage

    def stage_changed(self) -> bool:
        c = self._changed
        self._changed = False
        return c

    def gripper(self, o, cmd: float) -> float:
        name = self.stage_name
        if name in ("approach_cube", "release_cube", "retreat"):
            return 1.0
        if name in ("lift_cube", "transport_over_target", "descend_place"):
            return -1.0
        return cmd

    def forced_plan(self, o) -> dict | None:
        """Drive channel-potential stages (and pick hover pre-positioning) strictly via `field.correction_path`."""
        name = self.stage_name

        # Hold safely at altitude while live PremiseMonitor observes a swap
        if self.monitor.hold and name in ("lift_cube", "transport_over_target", "descend_place"):
            hold_z = max(0.170, float(o.p[2]))
            p_hold = np.array([float(o.p[0]), float(o.p[1]), hold_z])
            pts = np.linspace(o.p, p_hold, 8)
            return {"name": "field channel: premise hold", "points": pts, "grippers": [-1.0] * len(pts)}

        if name == "approach_cube":
            path, _ = correction_path(self._cur_stage, o.p, steps=12, max_step=0.018, budget=0.24)
            return {"name": "field channel: approach_cube", "points": path, "grippers": [1.0] * len(path)}

        if name == "pick_cube":
            # Every grasp closure belongs to pi0.5! Field ONLY pre-positions the open gripper
            # if pi0.5 closed empty or hovered without descending.
            if self._empty_close_steps >= 6:
                self._empty_close_steps = 0
                self._relocalize_cube(o)
                act = self.fail_counter.fail("cube", approach=f"grasp_{self._prepos_count}", why="closed_empty")
                self._prepos_count += 1
                # Rotate 90 deg to the orthogonal flat face on odd retries, or reset to home yaw on 3rd try
                if self._prepos_count % 3 == 1:
                    alt = (self.cube_yaw + np.pi / 2.0) if self.cube_yaw < 0.0 else (self.cube_yaw - np.pi / 2.0)
                    self._apply_pick_orientation(alt)
                elif self._prepos_count % 3 == 2:
                    self._apply_pick_orientation(0.0)
                else:
                    self._apply_pick_orientation(self.cube_yaw)
                self._cur_stage = self._build_stage(self.stage_idx)
                p_up = np.array([self.cube_xy[0], self.cube_xy[1], 0.125])
                pts = np.linspace(o.p, p_up, 10)
                return {"name": f"field channel: reopen after empty close ({act})", "points": pts, "grippers": [1.0] * len(pts)}
            if self._hover_steps >= 36 and o.finger > 0.032:
                self._hover_steps = 0
                self._relocalize_cube(o)
                self._cur_stage = self._build_stage(self.stage_idx)
                self._prepos_count += 1
                z_pre = 0.070 if self._prepos_count >= 2 else 0.082
                pre_stage = Stage(
                    name="pre_grasp", goal=np.array([self.cube_xy[0] + (0.007 if self._prepos_count == 2 else (-0.007 if self._prepos_count >= 3 else 0.0)), self.cube_xy[1], z_pre]),
                    sigma=[0.03, 0.03, 0.04], workspace=Workspace(np.zeros(3), 0.0, 0.0),
                    bumps=self._make_pick_bumps(), gripper=1.0, transit_z=0.16, floor_z=0.045,
                )
                path, _ = correction_path(pre_stage, o.p, steps=12, max_step=0.014, budget=0.18)
                return {"name": "field channel: hover pre-position", "points": path, "grippers": [1.0] * len(path)}
            return None

        if name == "lift_cube":
            ms = 0.009 if o.finger > 0.023 else 0.013
            path, _ = correction_path(self._cur_stage, o.p, steps=10, max_step=ms, budget=0.16)
            return {"name": "field channel: lift_cube", "points": path, "grippers": [-1.0] * len(path)}

        if name == "transport_over_target":
            ms = 0.009 if o.finger > 0.023 else 0.012
            path, _ = correction_path(self._cur_stage, o.p, steps=12, max_step=ms, budget=0.18)
            return {"name": "field channel: transport_over_target", "points": path, "grippers": [-1.0] * len(path)}

        if name == "descend_place":
            path, _ = correction_path(self._cur_stage, o.p, steps=10, max_step=0.013, budget=0.15)
            return {"name": "field channel: descend_place", "points": path, "grippers": [-1.0] * len(path)}

        if name == "release_cube":
            # Hold steady over target while opening fingers
            p_hold = np.array([self.target_xy[0], self.target_xy[1], max(0.020, float(o.p[2]))])
            pts = np.linspace(o.p, p_hold, 8)
            return {"name": "field channel: release_cube", "points": pts, "grippers": [1.0] * len(pts)}

        if name == "retreat":
            path, _ = correction_path(self._cur_stage, o.p, steps=10, max_step=0.014, budget=0.16)
            return {"name": "field channel: retreat", "points": path, "grippers": [1.0] * len(path)}

        return None

    def update(self, o) -> list[str]:
        events = []
        self._stage_steps += 1
        self.monitor.update(o, o.step)
        name = self.stage_name
        p = np.asarray(o.p, dtype=float)
        finger = float(o.finger)

        holding_cube = (0.007 < finger < 0.031)
        empty_closed = (finger <= 0.0065)
        open_grip = (finger >= 0.035)

        if name == "approach_cube":
            d_xy = float(np.linalg.norm(p[:2] - self.cube_xy))
            if (d_xy < 0.025 and p[2] < 0.125) or self._stage_steps >= 55:
                if not self._refined_cube:
                    self._refined_cube = self._relocalize_cube(o)
                events.append(self._enter(1, f"arrived d_xy={d_xy:.3f} refined={self._refined_cube}"))

        elif name == "pick_cube":
            if p[2] < 0.044:
                self._recent_low_steps = 0
            else:
                self._recent_low_steps += 1
            df = abs(finger - self._prev_finger)
            self._prev_finger = finger
            stable_cube_grip = (0.011 <= finger <= 0.027) and (df < 0.0025)
            if stable_cube_grip and (p[2] < 0.045 or self._recent_low_steps <= 12):
                self._grasp_hold_steps += 1
                self._empty_close_steps = 0
                self._hover_steps = 0
                if self._grasp_hold_steps >= 4:
                    self._lift_xy = p[:2].copy()
                    events.append(self._enter(2, f"grasped finger={finger:.3f} z={p[2]:.3f}"))
            else:
                self._grasp_hold_steps = 0
                if empty_closed:
                    self._empty_close_steps += 1
                    self._hover_steps = 0
                else:
                    self._empty_close_steps = 0
                    self._hover_steps += 1

        elif name == "lift_cube":
            if not holding_cube:
                self._slip_steps += 1
                if self._slip_steps >= 4:
                    self._relocalize_cube(o, max_jump=0.16)
                    events.append(self._enter(0, f"cube slipped during lift (finger={finger:.3f})"))
                    return events
            else:
                self._slip_steps = 0
            if p[2] >= 0.140 or self._stage_steps >= 30:
                events.append(self._enter(3, f"lifted z={p[2]:.3f}"))

        elif name == "transport_over_target":
            if not holding_cube:
                self._slip_steps += 1
                if self._slip_steps >= 4:
                    self._relocalize_cube(o, max_jump=0.16)
                    events.append(self._enter(0, f"cube slipped during transport (finger={finger:.3f})"))
                    return events
            else:
                self._slip_steps = 0
            d_xy = float(np.linalg.norm(p[:2] - self.target_xy))
            if (not self.monitor.hold) and (d_xy < 0.015 or self._stage_steps >= 65):
                events.append(self._enter(4, f"over target d_xy={d_xy:.3f}"))

        elif name == "descend_place":
            if not holding_cube:
                self._slip_steps += 1
                if self._slip_steps >= 4:
                    d_xy = float(np.linalg.norm(p[:2] - self.target_xy))
                    if d_xy < 0.030 and p[2] < 0.055:
                        events.append(self._enter(5, "early release on target"))
                    else:
                        self._relocalize_cube(o)
                        events.append(self._enter(0, f"slipped mid-descent d_xy={d_xy:.3f}"))
                    return events
            else:
                self._slip_steps = 0
            if abs(p[2] - self._last_descend_z) < 0.0012:
                self._descend_stall_steps += 1
            else:
                self._descend_stall_steps = 0
            self._last_descend_z = float(p[2])
            d_xy = float(np.linalg.norm(p[:2] - self.target_xy))
            if (d_xy < 0.020 and p[2] <= 0.028) or (p[2] < 0.042 and self._descend_stall_steps >= 8) or self._stage_steps >= 45:
                events.append(self._enter(5, f"at drop z={p[2]:.3f} d_xy={d_xy:.3f}"))

        elif name == "release_cube":
            if open_grip:
                self._release_open_steps += 1
            if self._release_open_steps >= 4 or self._stage_steps >= 22:
                events.append(self._enter(6, f"released finger={finger:.3f}"))

        return events

    def ledger(self) -> dict:
        return {
            "premises": self.monitor.ledger(),
            "vlm_stats": self.sheet.stats() if self.sheet is not None else {},
            "vlm_calls": self.analysis.get("vlm_log", []),
            "fallback": self.ladder.counts(),
            "retries": self.fail_counter.summary(),
            "analysis": {
                "parsed": self.parsed,
                "n_slots": int(len(self.layout["slots"])),
                "n_cubes": int(len(self.layout["cubes_reset"])),
                "n_buttons": int(len(self.layout["buttons"])),
                "lighting_anomalous": bool(self.layout["lighting_anomalous"]),
                "stride": self.analysis["events"]["stride"],
                "n_presses": len(self.analysis["events"]["press_events"]),
                "n_transports": len(self.analysis["events"]["placements"]),
                "cubes_moved": self.analysis["events"]["cubes_moved"],
                "cube_idx": self.cube_idx,
                "init_slot": self.analysis["init_slot"],
                "final_slot": self.final_slot,
                "n_swap_windows": self.analysis["swaps"]["n_windows"],
                "uncertain_swaps": len(self.analysis["swaps"]["uncertain_windows"]),
                "cube_xy": self.cube_xy.round(4).tolist(),
                "cube_yaw_deg": round(float(np.rad2deg(self.cube_yaw)), 1),
                "target_xy": self.target_xy.round(4).tolist(),
            },
        }


# --------------------------------------------------------------------------- entry point
def build_plus(ctx):
    """Compile VideoPlaceButton task field from conditioning video (`demo.npz`) + reset packet."""
    demo_path = ctx.dump / "demo.npz"
    z = np.load(demo_path)
    rgb_seq = z["rgb"]
    depth_seq = z["depth"]
    eef_seq = z["eef"]
    gripper_seq = z["gripper"]
    joints_seq = z["joints"]
    src_index = z["src_index"] if "src_index" in z else np.arange(len(rgb_seq), dtype=int)

    extrinsic = np.asarray(ctx.reset["extrinsic"], dtype=float)
    K = np.asarray(ctx.reset["intrinsics"], dtype=float) if ctx.reset.get("intrinsics") is not None else pg.K_DEFAULT.copy()

    # Optional wrist frame at reset for multi-view geometry confirmation
    wrist_frame = None
    if ctx.reset.get("wrist") is not None and ctx.reset.get("wrist_depth") is not None and ctx.reset.get("wrist_extrinsic") is not None:
        try:
            wK = np.asarray(ctx.reset["wrist_intrinsics"], dtype=float) if ctx.reset.get("wrist_intrinsics") is not None else K
            wrist_frame = pg.Frame(
                rgb=ctx.reset["wrist"],
                depth=np.asarray(ctx.reset["wrist_depth"]).squeeze(),
                extrinsic=np.asarray(ctx.reset["wrist_extrinsic"], dtype=float),
                K=wK,
                q=np.asarray(ctx.reset["joints"], dtype=float) if ctx.reset.get("joints") is not None else None,
                eef=np.asarray(ctx.reset["eef"], dtype=float)[:3] if ctx.reset.get("eef") is not None else None,
                finger=float(ctx.reset["finger"]) if ctx.reset.get("finger") is not None else 0.04,
                cam="wrist",
            )
        except Exception:
            wrist_frame = None

    variant = os.environ.get("COMPASS_VARIANT", "plus").lower()
    enable_vlm = variant not in ("vlm_off", "no_vlm", "offline")

    sheet = AnswerSheet(
        broker=os.environ.get("COMPASS_LLM_BROKER"),
        model=os.environ.get("COMPILE_MODEL", "gpt-6.1-sol"),
        effort=str(ctx.opts.get("vlm_effort", "high")),
        max_calls=int(ctx.opts.get("max_model_calls", ctx.max_calls)),
        max_seconds=int(ctx.opts.get("max_model_seconds", 380)),
        timeout=int(ctx.opts.get("vlm_timeout", 110)),
        retries=0,
        cache_dir=ctx.out / "vlm_cache",
        log=ctx.log,
    )

    kin = getattr(ctx.episode, "kin", None)
    analysis = vp.analyze_conditioning_video(
        rgb_seq=rgb_seq,
        depth_seq=depth_seq,
        eef_seq=eef_seq,
        gripper_seq=gripper_seq,
        joints_seq=joints_seq,
        src_index=src_index,
        extrinsic=extrinsic,
        K=K,
        instruction=ctx.instruction,
        wrist_frame=wrist_frame,
        sheet=sheet,
        kin=kin,
        enable_vlm=enable_vlm,
        log=ctx.log,
    )

    # Mirror AnswerSheet calls into ctx.calls so record.json / summary.py report exact VLM stats
    for rec in sheet.records:
        ctx.calls.append({
            "kind": rec.get("tag", "answer_sheet"),
            "wall_s": rec.get("latency", 0.0),
            "answer": rec.get("out"),
            "usage": rec.get("usage", {}),
        })

    return VideoPlaceButtonField(ctx, analysis, sheet=sheet, enable_vlm=enable_vlm)
