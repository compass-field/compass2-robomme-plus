"""Compass2 fine skill for RoboMME-Plus VideoPlaceButton.

Architecture:
  - Compile (build_plus): geometry-first scene inventory (plus_geo), instruction parsing, video event &
    button-press extraction, slot-occupancy + active-subset target-swap tracker (vpb_video), evidence
    self-checks (evidence_check), and AnswerSheet look-and-answer calls wrapped in FallbackLadder
    (plus_retry) ONLY when evidence is uncertain (0 model calls when evidence is unambiguous).
  - Control (VpbField):
      pick -> [pre_grasp channel if policy hovers] -> [pick_reset if empty grasp] ->
      place -> [hold if PremiseMonitor detects target motion] ->
      [lower_release channel if policy hovers over target or step budget runs short] ->
      retreat (open gripper upward retreat to meet the Plus release+retreat rule).
  - Contact stays with the policy: the field never closes the gripper to grasp.
  - Non-target bumps are built fresh per stage (never shared between stages).
  - Premises (PremiseMonitor): TargetMotionPremise and CubeMovedPremise checked cheaply every step
    without model calls; breaks open a bounded hold window and resolve via slot/trajectory tracking
    before falling back to a single AnswerSheet/rebuild call or best guess.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import numpy as np

from field import Bump, Stage, Workspace, correction_path
from tasks import answer_sheet as asr
from tasks import evidence_check as ec
from tasks import plus_geo as pg
from tasks import plus_retry as pr
from tasks import vpb_video as vv
from tasks.premises import BROKEN, OK, UNKNOWN, Check, Premise, PremiseMonitor, Resolution
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="VideoPlaceButton",
    build_plus="tasks.vpb_plus:build_plus",
    skill="videoplacebutton",
    injector="tools.vpb.inject:make",
    opts={
        "max_model_calls": 4,
        "reserve_steps": 115,
        "pick_hover_steps": 32,
        "place_hover_steps": 48,
        "lift_z_margin": 0.068,
        "retreat_z": 0.175,
        "release_dwell_steps": 12,
    },
)

STD_POLICY_COLORS = ("red", "green", "blue")


def _fresh_bumps(specs: list) -> list:
    """Always instantiate fresh Bump objects per stage (Stage.__post_init__ mutates kappa in place)."""
    return [Bump(name=n, centre=np.asarray(c, dtype=float).copy(), half=np.asarray(h, dtype=float).copy(),
                 weight=float(w)) for n, c, h, w in specs]


def _dist_xy(a, b) -> float:
    return float(np.linalg.norm(np.asarray(a, dtype=float)[:2] - np.asarray(b, dtype=float)[:2]))


class TargetMotionPremise(Premise):
    """Checks that the chosen target disc has not vacated its slot or started moving during execution."""

    name = "target_motion"
    cost = 0
    stale_after = None   # occlusion by arm during pickup/place is normal, never a swap by itself

    def __init__(self, field_ref):
        self.f = field_ref
        self._ext_occ_steps = 0

    def check(self, obs, step: int) -> Check:
        if self.f.stage_name in ("retreat", "done", "open_dwell"):
            return Check(OK, "after release")
        if self.f.target_xy is None or not self.f.slots:
            return Check(UNKNOWN, "no target slots")
        if obs.depth is None or obs.extrinsic is None:
            return Check(UNKNOWN, "no depth")
        # Ensure ray cache matches current frame
        self.f._ensure_rays(obs)
        states, dets = vv.inspect_frame_slots_and_discs(
            obs.depth, self.f.cam_o, self.f.rays, self.f.slot_masks,
            self.f.btn_xy, obs.q, np.concatenate([obs.p, obs.rpy]), obs.finger, plane_z=self.f.plane_z,
        )
        t_slot = self.f.target_slot
        t_state = states[t_slot] if t_slot is not None and 0 <= t_slot < len(states) else "UNKNOWN"
        off_dets = [xy for xy, cnt in dets if min(_dist_xy(xy, s) for s in self.f.slots) > 0.045]
        # Ignore off-slot detections right under a low gripper (partial shadow/finger artifact)
        if obs.p[2] < self.f.plane_z + 0.09:
            off_dets = [xy for xy in off_dets if _dist_xy(xy, obs.p) > 0.055]
        empty_slots = [s for s, st in enumerate(states) if st == "EMPTY"]

        if t_state == "EMPTY":
            return Check(BROKEN, f"target slot {t_slot} became EMPTY (empty={empty_slots}, off={len(off_dets)})",
                         {"states": states, "dets": dets, "empty": empty_slots, "off": off_dets})
        if off_dets and len(empty_slots) >= 1:
            return Check(BROKEN, f"target discs moving (empty={empty_slots}, off={len(off_dets)})",
                         {"states": states, "dets": dets, "empty": empty_slots, "off": off_dets})
        if t_state == "OCCLUDED":
            # If a target_motion window is ALREADY open, keep it open while occluded so it cannot close mid-swap!
            if self.f.monitor.win is not None and "target_motion" in self.f.monitor.win.broken:
                return Check(BROKEN, f"target slot {t_slot} still occluded during open motion window",
                             {"states": states, "dets": dets, "empty": empty_slots, "off": off_dets})
            # Distinguish external (non-robot) occlusion over the target slot from normal arm occlusion
            ext_occ = False
            if t_slot is not None and 0 <= t_slot < len(self.f.slot_masks):
                d_m = np.asarray(obs.depth, dtype=np.float32).squeeze() * 0.001
                m_high = self.f.slot_masks[t_slot] & (d_m > 0.05) & (d_m < 3.0)
                if int(m_high.sum()) >= 10:
                    world_m = self.f.cam_o + d_m[m_high, None] * self.f.rays[m_high]
                    hi = world_m[:, 2] > self.f.plane_z + 0.075
                    if float(hi.mean()) > 0.35:
                        hi_pts = world_m[hi]
                        try:
                            caps, _ = pg.robot_capsules(np.asarray(obs.q, dtype=float)[:7],
                                                        eef=np.concatenate([obs.p, obs.rpy]),
                                                        finger=float(obs.finger), margin=0.025)
                            rm = pg._capsule_mask(hi_pts, caps)
                            ext_occ = float((~rm).mean()) > 0.50
                        except Exception:
                            ext_occ = False
            if ext_occ:
                self._ext_occ_steps += 1
                if self._ext_occ_steps >= 4:
                    return Check(BROKEN, f"target slot {t_slot} externally occluded ({self._ext_occ_steps} steps)",
                                 {"states": states, "dets": dets, "empty": empty_slots, "off": off_dets})
            else:
                self._ext_occ_steps = 0
            return Check(UNKNOWN, f"target slot {t_slot} occluded")
        self._ext_occ_steps = 0
        return Check(OK, f"target slot {t_slot} {t_state}")

    def resolve(self, window) -> Optional[Resolution]:
        if not window.frames or not self.f.slots:
            return None
        # Collect per-frame states & discs across the window
        win_data = []
        timestamps = []
        vacated = set()
        for idx, (s_step, o) in enumerate(window.frames):
            self.f._ensure_rays(o)
            states, dets = vv.inspect_frame_slots_and_discs(
                o.depth, self.f.cam_o, self.f.rays, self.f.slot_masks,
                self.f.btn_xy, o.q, np.concatenate([o.p, o.rpy]), o.finger, plane_z=self.f.plane_z,
            )
            win_data.append((idx, states, dets))
            timestamps.append(float(s_step))
            for s, st in enumerate(states):
                if st == "EMPTY":
                    vacated.add(s)
            off = [xy for xy, cnt in dets if min(_dist_xy(xy, sl) for sl in self.f.slots) > 0.045]
            for s, st in enumerate(states):
                if st == "OCCLUDED" and any(_dist_xy(xy, self.f.slots[s]) < 0.09 for xy in off):
                    vacated.add(s)

        t_slot = self.f.target_slot
        # Detect final frame targets with plus_geo to check if layout shifted to a new position!
        last_o = window.frames[-1][1]
        sc_last = pg.detect(pg.frame_from_obs(last_o, "front"))
        last_targets, _, _, _ = vv.classify_scene_objects(sc_last)
        last_slots = [np.asarray(ob.xy, dtype=float) for ob in last_targets]

        # Case 1: standard slot swap (slots match existing slots and target slot was in vacated)
        if t_slot is not None and len(vacated) >= 2:
            if t_slot not in vacated:
                # Our target did NOT participate in this swap! Verify it is still occupied at t_slot.
                end_states = win_data[-1][1]
                if t_slot < len(end_states) and end_states[t_slot] != "EMPTY":
                    return Resolution(True, {"slot": t_slot, "xy": self.f.slots[t_slot].copy(), "slots": self.f.slots},
                                      how="evidence:target_stationary")
            else:
                perm, unc, why = vv.solve_swap_window(win_data, vacated, self.f.slots, timestamps)
                new_slot = perm.get(t_slot, t_slot)
                if not unc and 0 <= new_slot < len(self.f.slots):
                    # Verify a target disc is present near slots[new_slot]
                    end_xy = self.f.slots[new_slot].copy()
                    if not last_slots or min(_dist_xy(end_xy, ls) for ls in last_slots) < 0.05:
                        return Resolution(True, {"slot": new_slot, "xy": end_xy, "slots": self.f.slots},
                                          how=f"evidence:swap_{t_slot}_to_{new_slot}")

        # Case 2: target shifted to a brand-new position (ONLY if last_slots actually differs from self.f.slots!)
        if self.f.target_xy is not None and last_slots:
            new_slot_found = any(min(_dist_xy(ls, os_) for os_ in self.f.slots) > 0.045 for ls in last_slots)
            if new_slot_found:
                fixed = [self.f.slots[s] for s in range(len(self.f.slots)) if s not in vacated]
                pred_xy, end_unseen = vv.track_continuous_single_target(win_data, self.f.target_xy, fixed, timestamps)
                dists = [_dist_xy(pred_xy, ls) for ls in last_slots]
                best_j = int(np.argmin(dists))
                if end_unseen <= 2 and dists[best_j] < 0.055:
                    return Resolution(True, {"slot": best_j, "xy": last_slots[best_j].copy(), "slots": last_slots},
                                      how="evidence:continuous_shift")
        return None

    def best_guess(self, window) -> Optional[Resolution]:
        if not window.frames or self.f.target_xy is None:
            return None
        last_o = window.frames[-1][1]
        sc_last = pg.detect(pg.frame_from_obs(last_o, "front"))
        last_targets, _, _, _ = vv.classify_scene_objects(sc_last)
        last_slots = [np.asarray(ob.xy, dtype=float) for ob in last_targets]
        win_data, timestamps = [], []
        for idx, (s_step, o) in enumerate(window.frames):
            self.f._ensure_rays(o)
            states, dets = vv.inspect_frame_slots_and_discs(
                o.depth, self.f.cam_o, self.f.rays, self.f.slot_masks,
                self.f.btn_xy, o.q, np.concatenate([o.p, o.rpy]), o.finger, plane_z=self.f.plane_z,
            )
            win_data.append((idx, states, dets))
            timestamps.append(float(s_step))
        vacated_bg = set()
        for _i, sts, _ds in win_data:
            for s_i, st in enumerate(sts):
                if st == "EMPTY":
                    vacated_bg.add(s_i)
        if len(vacated_bg) == 2 and self.f.target_slot in vacated_bg:
            partner = next(s_i for s_i in vacated_bg if s_i != self.f.target_slot)
            return Resolution(True, {"slot": partner, "xy": self.f.slots[partner].copy(), "slots": self.f.slots},
                              how=f"best_guess:pair_conservation_{self.f.target_slot}_to_{partner}", uncertain=True)
        pred_xy, _ = vv.track_continuous_single_target(win_data, self.f.target_xy, [], timestamps)
        if last_slots:
            j = int(np.argmin([_dist_xy(pred_xy, ls) for ls in last_slots]))
            return Resolution(True, {"slot": j, "xy": last_slots[j].copy(), "slots": last_slots},
                              how="best_guess:continuous", uncertain=True)
        return Resolution(True, {"slot": self.f.target_slot, "xy": pred_xy, "slots": self.f.slots},
                          how="best_guess:keep", uncertain=True)


class CubeMovedPremise(Premise):
    """Checks during pick stage (while gripper is open and high) that the target cube is still at cube_xy."""

    name = "cube_moved"
    cost = 1
    stale_after = None

    def __init__(self, field_ref):
        self.f = field_ref

    def check(self, obs, step: int) -> Check:
        if self.f.stage_name != "pick" or self.f.cube_xy is None:
            return Check(OK, "not picking")
        if obs.finger < 0.030 or obs.p[2] < self.f.plane_z + 0.11:
            return Check(UNKNOWN, "gripper near cube")
        if obs.depth is None or obs.extrinsic is None:
            return Check(UNKNOWN, "no depth")
        self.f._ensure_rays(obs)
        # Check height around cube_xy in a 2.5cm disc
        d = np.asarray(obs.depth, dtype=np.float32).squeeze() * 0.001
        valid = (d > 0.05) & (d < 3.0)
        world = self.f.cam_o + d[..., None] * self.f.rays
        px, py, pz = world[..., 0], world[..., 1], world[..., 2]
        near = valid & (((px - self.f.cube_xy[0]) ** 2 + (py - self.f.cube_xy[1]) ** 2) <= 0.028 ** 2)
        if int(near.sum()) < 8:
            return Check(UNKNOWN, "cube area not visible")
        z = pz[near]
        if float((z > self.f.plane_z + 0.022).mean()) > 0.20:
            return Check(OK, "cube present")
        if float((np.abs(z - self.f.plane_z) < 0.006).mean()) > 0.65:
            return Check(BROKEN, f"cube missing from {np.round(self.f.cube_xy, 3).tolist()}")
        return Check(UNKNOWN, "cube partially occluded")

    def resolve(self, window) -> Optional[Resolution]:
        if not window.frames:
            return None
        last_o = window.frames[-1][1]
        sc = pg.detect(pg.frame_from_obs(last_o, "front"))
        sc_wb = pg.detect(pg.frame_from_obs(last_o, "front"), white_balance=True)
        _, cubes, _, _ = vv.classify_scene_objects(sc)
        _, cubes_wb, _, _ = vv.classify_scene_objects(sc_wb)
        idx, _, (ok, _) = vv.match_cube_by_color(cubes, self.f.cube_color, cubes_wb)
        if idx is not None and ok:
            return Resolution(True, {
                "cube_xy": np.asarray(cubes[idx].xy, dtype=float),
                "cube_top": float(cubes[idx].top),
                "other_cubes": [np.asarray(c.xy, dtype=float) for i, c in enumerate(cubes) if i != idx],
            }, how="evidence:relocalized_cube")
        return None

    def best_guess(self, window) -> Optional[Resolution]:
        if not window.frames:
            return None
        last_o = window.frames[-1][1]
        sc = pg.detect(pg.frame_from_obs(last_o, "front"))
        _, cubes, _, _ = vv.classify_scene_objects(sc)
        if cubes:
            idx, _, _ = vv.match_cube_by_color(cubes, self.f.cube_color)
            idx = 0 if idx is None else idx
            return Resolution(True, {
                "cube_xy": np.asarray(cubes[idx].xy, dtype=float),
                "cube_top": float(cubes[idx].top),
                "other_cubes": [np.asarray(c.xy, dtype=float) for i, c in enumerate(cubes) if i != idx],
            }, how="best_guess:nearest_cube", uncertain=True)
        return None


class VpbField:
    """Compass2 stage machine + potential field + premise monitor for VideoPlaceButton."""

    def __init__(
        self,
        ctx,
        analysis: vv.VpbAnalysis,
        cube_xy: np.ndarray,
        cube_top: float,
        cube_color: Optional[str],
        other_cubes: list,
        target_slot: Optional[int],
        target_xy: np.ndarray,
        slots: list,
        sheet: asr.AnswerSheet,
        ladder: pr.FallbackLadder,
        use_premises: bool = True,
        allow_model: bool = True,
    ):
        self.ctx = ctx
        self.analysis = analysis
        self.plane_z = float(analysis.plane_z)
        self.cube_xy = np.asarray(cube_xy, dtype=float).copy()
        self.cube_top = float(cube_top)
        self.cube_color = cube_color
        self.other_cubes = [np.asarray(c, dtype=float).copy() for c in other_cubes]
        self.target_slot = target_slot
        self.target_xy = np.asarray(target_xy, dtype=float).copy()
        self.slots = [np.asarray(s, dtype=float).copy() for s in slots]
        self.btn_xy = None if analysis.btn_xy is None else np.asarray(analysis.btn_xy, dtype=float).copy()

        self.sheet = sheet
        self.ladder = ladder
        self.fc = pr.FailureCounter(reperceive_after=2, give_up_after=6, log=ctx.log)
        self.allow_model = allow_model
        self.use_premises = use_premises

        self.opts = ctx.opts or {}
        self.step_limit = ctx.step_limit or 500
        self.pick_hover_limit = int(self.opts.get("pick_hover_steps", 48))
        self.place_hover_limit = int(self.opts.get("place_hover_steps", 48))
        self.lift_z_margin = float(self.opts.get("lift_z_margin", 0.068))
        self.retreat_z = float(self.opts.get("retreat_z", 0.175))
        self.release_dwell_steps = int(self.opts.get("release_dwell_steps", 12))

        # Ray / slot-mask cache for fast per-step premise checks
        self.cam_o = None
        self.rays = None
        self.slot_masks = []
        self._ray_key = None

        # Stage machine state
        self.stage_name = "pick"
        self._changed = False
        self._step = 0
        self._stage_steps = 0
        self._hover_steps = 0
        self._lift_consec = 0
        self._prev_finger = 0.04
        self._descended_in_pick = False
        self._low_hold_steps = 0
        self._need_lift_held = False
        self._empty_grasp_steps = 0
        self._lost_cube_steps = 0
        self._dwell_steps = 0
        self._pregrasp_offset = np.zeros(2)
        self._need_pregrasp_channel = False
        self._need_pick_reset = False
        self._need_lower_release = False
        self._need_retreat_plan = False
        self._pregrasp_done_count = 0
        self._lower_release_count = 0
        self.triggers = {
            "pregrasp_channel": 0,
            "lift_held_channel": 0,
            "empty_grasp_reset": 0,
            "cube_reperceive": 0,
            "lost_cube_repick": 0,
            "lower_release_channel": 0,
            "retreat_channel": 0,
            "premise_hold_steps": 0,
        }

        # Prompts phrased like original RoboMME instructions so frozen pi0.5 responds cleanly
        self._col_word = cube_color if cube_color in STD_POLICY_COLORS else None
        self.pick_prompt = f"pick up the {self._col_word} cube" if self._col_word else "pick up the cube"
        self.place_prompt = f"place the {self._col_word} cube on the target" if self._col_word else "place the cube on the target"

        self._stages = {}
        self._rebuild_stages()

        # PremiseMonitor (Compass2 core)
        self.monitor = PremiseMonitor(
            premises=[TargetMotionPremise(self), CubeMovedPremise(self)],
            step_limit=self.step_limit,
            reserve=int(self.opts.get("reserve_steps", 115)),
            quiet=6,
            quiet_max=55,
            keep_every=1,
            max_frames=120,
            max_rebuilds=2 if allow_model else 0,
            rebuild=self._model_rebuild if allow_model else None,
            on_resolved=self._on_premise_resolved,
            log=ctx.log,
            trace=ctx.trace,
        )

    def _ensure_rays(self, obs):
        H, W = obs.depth.shape[:2]
        K = getattr(obs, "K", None)
        if K is None:
            K = self.ctx.reset.get("intrinsics")
        if K is None:
            K = np.array([[W / 2.0, 0.0, W / 2.0], [0.0, H / 2.0, H / 2.0], [0.0, 0.0, 1.0]], dtype=float)
        key = (H, W, tuple(np.round(np.asarray(obs.extrinsic).ravel(), 4).tolist()), len(self.slots))
        if key != self._ray_key:
            self.cam_o, self.rays = vv.precompute_rays(H, W, np.asarray(K, dtype=float), np.asarray(obs.extrinsic, dtype=float))
            self.slot_masks = vv.compute_slot_masks(self.slots, self.cam_o, self.rays, plane_z=self.plane_z, radius=0.030)
            self._ray_key = key

    def _rebuild_stages(self):
        """Build fresh Stage and Bump instances (never share Bump objects across stages!)."""
        cx, cy = float(self.cube_xy[0] + self._pregrasp_offset[0]), float(self.cube_xy[1] + self._pregrasp_offset[1])
        cz = max(self.plane_z + 0.018, self.cube_top - 0.020)
        tx, ty = float(self.target_xy[0]), float(self.target_xy[1])
        tz = self.plane_z + 0.024

        # Non-target bump specs for PICK: every non-target cube + button
        pick_bump_specs = []
        for i, oc in enumerate(self.other_cubes):
            if _dist_xy(oc, self.cube_xy) > 0.045:
                pick_bump_specs.append((f"other_cube_{i}", [oc[0], oc[1], self.plane_z + 0.02], [0.044, 0.044, 0.07], 1.4))
        if self.btn_xy is not None and _dist_xy(self.btn_xy, self.cube_xy) > 0.055:
            pick_bump_specs.append(("button", [self.btn_xy[0], self.btn_xy[1], self.plane_z + 0.02], [0.050, 0.050, 0.06], 1.0))

        # Non-target bump specs for PLACE: every non-target disc + non-target cubes + button
        place_bump_specs = []
        for i, sl in enumerate(self.slots):
            if _dist_xy(sl, self.target_xy) > 0.050:
                place_bump_specs.append((f"wrong_target_{i}", [sl[0], sl[1], self.plane_z + 0.01], [0.045, 0.045, 0.06], 1.4))
        for i, oc in enumerate(self.other_cubes):
            if _dist_xy(oc, self.target_xy) > 0.050:
                place_bump_specs.append((f"other_cube_{i}", [oc[0], oc[1], self.plane_z + 0.02], [0.044, 0.044, 0.07], 1.1))
        if self.btn_xy is not None and _dist_xy(self.btn_xy, self.target_xy) > 0.055:
            place_bump_specs.append(("button", [self.btn_xy[0], self.btn_xy[1], self.plane_z + 0.02], [0.050, 0.050, 0.06], 1.0))

        self._stages = {
            "pick": Stage(
                name="pick",
                goal=np.array([cx, cy, cz]),
                sigma=np.array([0.022, 0.022, 0.022]),
                workspace=Workspace(np.array([cx, cy, cz]), radius=0.055, z_max=self.plane_z + 0.15, guard=0.25),
                bumps=_fresh_bumps(pick_bump_specs),
                prompt=self.pick_prompt,
                gripper=1.0,
                transit_z=0.18,
                floor_z=self.plane_z + 0.014,
            ),
            "pre_grasp": Stage(
                name="pre_grasp",
                goal=np.array([cx, cy, max(self.plane_z + 0.032, self.cube_top - 0.004)]),
                sigma=np.array([0.014, 0.014, 0.025]),
                workspace=Workspace(np.array([cx, cy, cz]), radius=0.0, z_max=-1.0),
                bumps=_fresh_bumps(pick_bump_specs),
                prompt=self.pick_prompt,
                gripper=1.0,
                transit_z=0.18,
                floor_z=self.plane_z + 0.024,
            ),
            "place": Stage(
                name="place",
                goal=np.array([tx, ty, tz]),
                sigma=np.array([0.022, 0.022, 0.022]),
                workspace=Workspace(np.array([tx, ty, tz]), radius=0.052, z_max=self.plane_z + 0.15, guard=0.25),
                bumps=_fresh_bumps(place_bump_specs),
                prompt=self.place_prompt,
                gripper=-1.0,
                transit_z=0.19,
                floor_z=self.plane_z + 0.016,
            ),
            "lower_release": Stage(
                name="lower_release",
                goal=np.array([tx, ty, self.plane_z + 0.020]),
                sigma=np.array([0.014, 0.014, 0.024]),
                workspace=Workspace(np.array([tx, ty, tz]), radius=0.0, z_max=-1.0),
                bumps=_fresh_bumps(place_bump_specs),
                prompt=self.place_prompt,
                gripper=-1.0,
                transit_z=0.19,
                floor_z=self.plane_z + 0.016,
            ),
            "open_dwell": Stage(
                name="open_dwell",
                goal=np.array([tx, ty, self.plane_z + 0.020]),
                sigma=np.array([0.015, 0.015, 0.015]),
                workspace=Workspace(np.array([tx, ty, tz]), radius=0.0, z_max=-1.0),
                bumps=[],
                prompt=self.place_prompt,
                gripper=1.0,
                transit_z=0.19,
                floor_z=self.plane_z + 0.016,
            ),
            "retreat": Stage(
                name="retreat",
                goal=np.array([tx, ty, self.plane_z + self.retreat_z]),
                sigma=np.array([0.020, 0.020, 0.020]),
                workspace=Workspace(np.array([tx, ty, self.plane_z + self.retreat_z]), radius=0.0, z_max=-1.0),
                bumps=[],
                prompt="move up",
                gripper=1.0,
                transit_z=0.20,
                floor_z=self.plane_z + 0.016,
            ),
            "hold": Stage(
                name="hold",
                goal=np.array([tx, ty, self.plane_z + 0.18]),
                sigma=np.array([0.03, 0.03, 0.02]),
                workspace=Workspace(np.array([tx, ty, self.plane_z + 0.18]), radius=0.0, z_max=-1.0),
                bumps=[],
                prompt=self.place_prompt,
                gripper=-1.0,
                transit_z=0.20,
                floor_z=self.plane_z + 0.12,
            ),
        }

    def _set_stage(self, name: str):
        if name != self.stage_name:
            self.stage_name = name
            self._changed = True
            self._stage_steps = 0
            self._hover_steps = 0
            self._lift_consec = 0
            self._descended_in_pick = False
            self._low_hold_steps = 0
            self._empty_grasp_steps = 0
            self._lost_cube_steps = 0
            self._dwell_steps = 0

    def _model_rebuild(self, window, info):
        """Called by PremiseMonitor ONLY when evidence resolution could not decide a premise break."""
        if not window.frames:
            return {}
        out = {}
        broken = info.get("broken", [])
        last_step, last_o = window.frames[-1]
        sc_last = pg.detect(pg.frame_from_obs(last_o, "front"))
        last_targets, last_cubes, _, _ = vv.classify_scene_objects(sc_last)

        if "target_motion" in broken and last_targets:
            # Build key frames from the window (start, mid, end) with mark_keys=False since targets moved!
            n_wf = len(window.frames)
            idx_list = sorted(set(np.linspace(0, n_wf - 1, min(5, n_wf)).round().astype(int).tolist()))
            keys = [(f"motion step {window.frames[i][0]}", window.frames[i][1].rgb) for i in idx_list]
            # Hint: continuous tracker best guess
            hint = f"previously tracked target near {np.round(self.target_xy, 3).tolist()}; window reasons: {info.get('why')}"
            ans = self.sheet.ask(
                f"The targets moved during execution! Track the target that was at {np.round(self.target_xy, 3).tolist()} "
                f"before step {window.opened} across the window frames. Which numbered target disc is it now?",
                candidates=last_targets,
                current=last_o.rgb,
                keys=keys[:5],
                hint=hint,
                n_answers=1,
                blends=0,
                crops=1,
                mark_keys=False,
            )
            self._record_sheet_call("rebuild:target_motion", ans)
            if ans.ok and ans.ids:
                ob = next((o for o in last_targets if o.id == ans.ids[0]), None)
                if ob is not None:
                    new_slots = [np.asarray(t.xy, dtype=float) for t in last_targets]
                    new_idx = next((i for i, t in enumerate(last_targets) if t.id == ob.id), 0)
                    out["target_motion"] = Resolution(
                        True, {"slot": new_idx, "xy": np.asarray(ob.xy, dtype=float), "slots": new_slots},
                        how="model:answer_sheet", uncertain=(ans.confidence == "low"),
                    )

        if "cube_moved" in broken and last_cubes:
            ans = self.sheet.ask(
                f"The target {self.cube_color or ''} cube moved. Which numbered cube is the {self.cube_color or 'target'} cube now?",
                candidates=last_cubes,
                current=last_o.rgb,
                keys=[(f"before move step {window.opened}", window.frames[0][1].rgb)],
                hint=f"instruction: {self.ctx.instruction}",
                n_answers=1,
                blends=0,
                crops=1,
                mark_keys=False,
            )
            self._record_sheet_call("rebuild:cube_moved", ans)
            if ans.ok and ans.ids:
                ob = next((o for o in last_cubes if o.id == ans.ids[0]), None)
                if ob is not None:
                    out["cube_moved"] = Resolution(
                        True, {
                            "cube_xy": np.asarray(ob.xy, dtype=float),
                            "cube_top": float(ob.top),
                            "other_cubes": [np.asarray(c.xy, dtype=float) for c in last_cubes if c.id != ob.id],
                        },
                        how="model:answer_sheet", uncertain=(ans.confidence == "low"),
                    )
        return out

    def _record_sheet_call(self, kind: str, ans):
        if ans is not None and not getattr(ans, "cached", False):
            self.ctx.calls.append({
                "kind": kind,
                "wall_s": round(float(getattr(ans, "latency", 0.0)), 1),
                "answer": {"ok": ans.ok, "ids": ans.ids, "confidence": ans.confidence, "reason": ans.reason},
                "usage": getattr(ans, "usage", {}),
            })

    def _on_premise_resolved(self, name: str, res: Resolution):
        val = res.value
        if not isinstance(val, dict):
            return
        if name == "target_motion":
            if "slots" in val and val["slots"]:
                self.slots = [np.asarray(s, dtype=float).copy() for s in val["slots"]]
                self._ray_key = None
            if "xy" in val and val["xy"] is not None:
                self.target_xy = np.asarray(val["xy"], dtype=float).copy()
            if "slot" in val:
                self.target_slot = val["slot"]
            # Reset placement hover timers and rebuild bumps/stages for the new target!
            self._hover_steps = 0
            self._need_lower_release = False
            self._rebuild_stages()
            if self.ctx.log:
                self.ctx.log(f"  premise resolved ({name}, {res.how}): target -> slot {self.target_slot} {np.round(self.target_xy,3).tolist()}")
        elif name == "cube_moved":
            if "cube_xy" in val:
                self.cube_xy = np.asarray(val["cube_xy"], dtype=float).copy()
            if "cube_top" in val:
                self.cube_top = float(val["cube_top"])
            if "other_cubes" in val:
                self.other_cubes = [np.asarray(c, dtype=float).copy() for c in val["other_cubes"]]
            self._hover_steps = 0
            self._pregrasp_offset = np.zeros(2)
            self._rebuild_stages()
            if self.ctx.log:
                self.ctx.log(f"  premise resolved ({name}, {res.how}): cube -> {np.round(self.cube_xy,3).tolist()}")

    def _reperceive_cube(self, obs):
        """Re-perceive cube position from current observation (never silently substitute a wrong-color cube!)."""
        self.triggers["cube_reperceive"] += 1
        fr = pg.frame_from_obs(obs, "front")
        _, _, cubes, _, _ = vv.detect_and_classify_with_split(fr, white_balance=False)
        _, _, cubes_wb, _, _ = vv.detect_and_classify_with_split(fr, white_balance=True)
        if not cubes:
            return
        idx, scores, (ok, _) = vv.match_cube_by_color(cubes, self.cube_color, cubes_wb)
        if idx is None:
            return
        # If target cube is occluded under the gripper, match_cube_by_color will fail on the remaining wrong cubes!
        # Never overwrite cube_xy unless colour match is unambiguously OK OR model explicitly confirms/replaces it.
        confirmed = ok
        if not confirmed and self.allow_model and len(cubes) >= 1 and scores.get(idx, 0.0) >= 0.30:
            status, k2 = pr.verify_target(
                self.sheet, cubes[idx].id, cubes, obs.rgb,
                f"the {self.cube_color or 'target'} cube",
                keys=self.analysis.key_frames[:2], counter=self.fc,
            )
            if status == "confirmed":
                confirmed = True
            elif status == "replaced" and k2 is not None:
                found = next((i for i, c in enumerate(cubes) if c.id == k2), None)
                if found is not None:
                    idx = found
                    confirmed = True
        if not confirmed:
            if self.ctx.log:
                self.ctx.log(f"  reperceive_cube: target {self.cube_color} cube not clearly visible (best score={scores.get(idx, 0.0):.2f}); keeping known xy={np.round(self.cube_xy,3).tolist()}")
            return
        self.cube_xy = np.asarray(cubes[idx].xy, dtype=float).copy()
        self.cube_top = float(cubes[idx].top)
        self.other_cubes = [np.asarray(c.xy, dtype=float).copy() for i, c in enumerate(cubes) if i != idx]
        self._rebuild_stages()

    # ---- Runtime interface expected by runtime.run_episode ----
    def stage(self) -> Stage:
        if self.use_premises and self.monitor.hold and self.stage_name in ("place", "lower_release"):
            return self._stages["hold"]
        return self._stages[self.stage_name]

    def stage_changed(self) -> bool:
        c = self._changed
        self._changed = False
        return c

    def forced_plan(self, o) -> Optional[dict]:
        """Channel-potential motions built on field.py (never closes gripper to grasp!)."""
        # 1. Hold while PremiseMonitor window is open during place
        if self.use_premises and self.monitor.hold and self.stage_name in ("place", "lower_release"):
            self.triggers["premise_hold_steps"] += 4
            p_hold = np.array([o.p[0], o.p[1], max(self.plane_z + 0.17, o.p[2])])
            pts = np.linspace(o.p, p_hold, 5)[1:]
            return {"name": "channel hold during premise window", "points": pts, "grippers": [-1.0] * len(pts)}

        # 2. Failed empty grasp reset: open & lift back up to clear before next attempt
        if self._need_pick_reset:
            self._need_pick_reset = False
            p_up = np.array([o.p[0], o.p[1], max(self.plane_z + 0.14, o.p[2] + 0.06)])
            pts = np.linspace(o.p, p_up, 10)[1:]
            return {"name": "channel open-reset after empty grasp", "points": pts, "grippers": [1.0] * len(pts)}

        # 2b. Lift already-grasped cube if policy holds it low without lifting (contact/grasp was policy's!)
        if self._need_lift_held and self.stage_name == "pick":
            self._need_lift_held = False
            self.triggers["lift_held_channel"] += 1
            p_up = np.array([o.p[0], o.p[1], max(self.plane_z + 0.14, o.p[2] + 0.08)])
            pts = np.linspace(o.p, p_up, 12)[1:]
            return {"name": "channel lift held cube", "points": pts, "grippers": [-1.0] * len(pts)}

        # 3. Bounded hover pre-grasp descent (open gripper ONLY; policy does the grasping!)
        if self._need_pregrasp_channel and self.stage_name == "pick":
            self._need_pregrasp_channel = False
            self.triggers["pregrasp_channel"] += 1
            st = self._stages["pre_grasp"]
            pts, _ = correction_path(st, o.p, steps=16, max_step=0.012, budget=0.20)
            return {"name": "channel pre-grasp descent", "points": pts, "grippers": [1.0] * len(pts)}

        # 4. Bounded lower-and-release channel (transport after policy grasp, when policy hovers or budget short)
        if self.stage_name == "lower_release":
            st = self._stages["lower_release"]
            if _dist_xy(o.p, self.target_xy) < 0.018 and o.p[2] <= self.plane_z + 0.028:
                self._set_stage("open_dwell")
            else:
                pts, _ = correction_path(st, o.p, steps=12, max_step=0.012, budget=0.16)
                return {"name": "channel transport lower to target", "points": pts, "grippers": [-1.0] * len(pts)}

        # 5. Open gripper dwell directly over target (matches expert ~12-step open dwell!)
        if self.stage_name == "open_dwell":
            n = max(4, self.release_dwell_steps - self._dwell_steps)
            n = min(n, 8)
            p_hold = np.array([self.target_xy[0], self.target_xy[1], max(self.plane_z + 0.018, min(o.p[2], self.plane_z + 0.026))])
            pts = np.linspace(o.p, p_hold, n + 1)[1:]
            return {"name": "channel open dwell on target", "points": pts, "grippers": [1.0] * len(pts)}

        # 6. Retreat straight upward with open gripper (Plus rule: release and retreat upward!)
        if self.stage_name == "retreat":
            self.triggers["retreat_channel"] += 1
            st = self._stages["retreat"]
            pts, _ = correction_path(st, o.p, steps=12, max_step=0.012, budget=0.15)
            return {"name": "channel upward retreat", "points": pts, "grippers": [1.0] * len(pts)}

        return None

    def gripper(self, o, cmd: float) -> float:
        """Gripper guard: prevent accidental early drop during transit or over wrong targets."""
        if self.stage_name in ("retreat", "open_dwell"):
            return 1.0
        if self.stage_name == "lower_release":
            return -1.0
        if self.stage_name == "place":
            if self.use_premises and self.monitor.hold:
                return -1.0
            d_t = _dist_xy(o.p, self.target_xy)
            # Only allow opening once directly over the chosen target and lowered!
            if d_t > 0.040 or o.p[2] > self.plane_z + 0.070:
                return -1.0
        return cmd

    def update(self, o) -> list:
        """Per-step state transition and premise check (zero model calls while nothing changes)."""
        events = []
        self._step = o.step
        self._stage_steps += 1

        # Run PremiseMonitor on every control step
        if self.use_premises and self.stage_name not in ("retreat", "open_dwell", "done"):
            st_mon = self.monitor.update(o, o.step)
            if st_mon == "resolved":
                events.append("premise resolved")

        rem_steps = max(0, self.step_limit - o.step)

        dfinger = abs(float(o.finger) - float(self._prev_finger))
        self._prev_finger = float(o.finger)

        if self.stage_name == "pick":
            if o.p[2] < self.plane_z + 0.068:
                self._descended_in_pick = True
            # Check pick success: settled fingers holding cube (10..27mm, not mid-closing empty!),
            # after actually descending to grasp height, AND clearly lifted above threshold (z > plane + 6.8cm)
            holding = (0.010 <= o.finger <= 0.027) and (dfinger < 0.003) and self._descended_in_pick
            if holding and o.p[2] > self.plane_z + self.lift_z_margin:
                self._lift_consec += 1
            else:
                self._lift_consec = 0

            if self._lift_consec >= 4:
                self._set_stage("place")
                events.append(f"picked cube (z={o.p[2]:.3f}, finger={o.finger:.4f}) -> place")
                return events

            # Check failed empty grasp: gripper closed empty (< 5.5mm) for >= 10 steps
            if o.finger < 0.0055 and o.p[2] < self.plane_z + 0.09:
                self._empty_grasp_steps += 1
            else:
                self._empty_grasp_steps = 0

            if self._empty_grasp_steps >= 10:
                self._empty_grasp_steps = 0
                self.triggers["empty_grasp_reset"] += 1
                act = self.fc.fail("target_cube", approach=f"off={self._pregrasp_offset.round(3).tolist()}", why="gripper closed empty")
                if act == "reperceive":
                    self._reperceive_cube(o)
                    events.append("empty grasp -> re-perceived cube")
                nxt = self.fc.next_approach("target_cube", ["center", "off_px", "off_nx", "off_py", "off_ny"])
                off_map = {"center": [0.0, 0.0], "off_px": [0.008, 0.0], "off_nx": [-0.008, 0.0],
                           "off_py": [0.0, 0.008], "off_ny": [0.0, -0.008]}
                self._pregrasp_offset = np.array(off_map.get(nxt, [0.0, 0.0]), dtype=float)
                self._rebuild_stages()
                self._need_pick_reset = True
                self._hover_steps = 0
                events.append(f"empty grasp reset (next={nxt})")
                return events

            # Low-grasp lift assist: if policy already closed onto the cube and holds it low without lifting
            d_c = _dist_xy(o.p, self.cube_xy)
            if holding and o.cmd_gripper < 0 and d_c < 0.055 and o.p[2] <= self.plane_z + self.lift_z_margin:
                self._low_hold_steps += 1
            else:
                self._low_hold_steps = 0
            if self._low_hold_steps >= 6:
                self._low_hold_steps = 0
                self._need_lift_held = True
                events.append(f"low grasp stall (z={o.p[2]:.3f}, finger={o.finger:.4f}) -> lift held cube")
                return events

            # Bounded hover check: count steps in pick while open & not actively grasping
            actively_closing = (o.finger < 0.034) or (o.cmd_gripper < 0)
            if not holding and not actively_closing and d_c < 0.095:
                self._hover_steps += 1

            if self._hover_steps >= self.pick_hover_limit and not actively_closing and self._pregrasp_done_count < 3:
                self._hover_steps = 0
                self._pregrasp_done_count += 1
                if self._pregrasp_done_count >= 2:
                    self._reperceive_cube(o)
                    nxt = self.fc.next_approach("target_cube", ["center", "off_px", "off_nx", "off_py", "off_ny"])
                    off_map = {"center": [0.0, 0.0], "off_px": [0.006, 0.0], "off_nx": [-0.006, 0.0],
                               "off_py": [0.0, 0.006], "off_ny": [0.0, -0.006]}
                    self._pregrasp_offset = np.array(off_map.get(nxt, [0.0, 0.0]), dtype=float)
                    self._rebuild_stages()
                self._need_pregrasp_channel = True
                events.append(f"pick hover limit -> pre-grasp descent #{self._pregrasp_done_count}")

        elif self.stage_name == "place":
            d_t = _dist_xy(o.p, self.target_xy)
            # Check clean policy release directly over the target!
            if o.finger > 0.031 and d_t <= 0.050 and o.p[2] <= self.plane_z + 0.085:
                self._set_stage("retreat")
                events.append(f"released on target (d={d_t:.3f}m, z={o.p[2]:.3f}) -> retreat")
                return events

            # Check dropped/lost cube away from target!
            if (o.finger < 0.0045) or (o.finger > 0.032 and d_t > 0.055):
                self._lost_cube_steps += 1
            else:
                self._lost_cube_steps = 0
            if self._lost_cube_steps >= 6:
                self.triggers["lost_cube_repick"] += 1
                self._reperceive_cube(o)
                self._set_stage("pick")
                events.append(f"lost cube during transit (finger={o.finger:.4f}, d={d_t:.3f}) -> re-pick")
                return events

            # Bounded hover over target OR step-budget urgency -> channel transport lower & release!
            if not (self.use_premises and self.monitor.hold):
                if d_t < 0.085 and o.p[2] > self.plane_z + 0.040:
                    self._hover_steps += 1
                elif d_t < 0.045 and o.p[2] <= self.plane_z + 0.040:
                    self._hover_steps += 1
                if (self._hover_steps >= self.place_hover_limit or rem_steps <= 65 or self._stage_steps >= 140) and self._lower_release_count < 2:
                    self._lower_release_count += 1
                    self.triggers["lower_release_channel"] += 1
                    self._set_stage("lower_release")
                    events.append(f"place hover/budget ({self._hover_steps}/{rem_steps}) -> lower_release")
                    return events

        elif self.stage_name == "lower_release":
            d_t = _dist_xy(o.p, self.target_xy)
            if d_t < 0.022 and o.p[2] <= self.plane_z + 0.028:
                self._set_stage("open_dwell")
                events.append("lowered onto target -> open_dwell")
            elif self._stage_steps >= 90:
                self._set_stage("open_dwell")
                events.append("lower_release timeout -> open_dwell")

        elif self.stage_name == "open_dwell":
            self._dwell_steps += 1
            if o.finger > 0.036 and self._dwell_steps >= self.release_dwell_steps:
                self._set_stage("retreat")
                events.append(f"open_dwell done (finger={o.finger:.4f}) -> retreat")
            elif self._dwell_steps >= self.release_dwell_steps + 8:
                self._set_stage("retreat")
                events.append("open_dwell max -> retreat")

        elif self.stage_name == "retreat":
            if o.p[2] >= self.plane_z + self.retreat_z - 0.015:
                events.append(f"retreat complete (z={o.p[2]:.3f})")

        return events

    def ledger(self) -> dict:
        return {
            "stage": self.stage_name,
            "cube_color": self.cube_color,
            "cube_xy": np.round(self.cube_xy, 4).tolist(),
            "target_slot": self.target_slot,
            "target_xy": np.round(self.target_xy, 4).tolist(),
            "n_slots": len(self.slots),
            "n_swaps_video": len(self.analysis.swaps),
            "layout_shifted": self.analysis.layout_shifted,
            "cube_evidence_ok": self.analysis.evidence_cube.ok,
            "cube_evidence_reasons": self.analysis.evidence_cube.reasons,
            "target_evidence_ok": self.analysis.evidence_target.ok,
            "target_evidence_reasons": self.analysis.evidence_target.reasons,
            "ladder": self.ladder.counts(),
            "failures": self.fc.summary(),
            "triggers": dict(self.triggers),
            "sheet": self.sheet.stats(),
            "premises": self.monitor.ledger(),
        }


def build_plus(ctx) -> VpbField:
    """Compile the VideoPlaceButton task field from demo.npz + reset packet."""
    variant = (os.environ.get("COMPASS_VPB_VARIANT")
               or os.environ.get("COMPASS_VPO_VARIANT")
               or ctx.opts.get("variant", "plus")).strip().lower()
    allow_model = variant not in ("no_model", "nomodel", "offline")
    use_premises = variant not in ("c1", "no_premises")
    ctx.log(f"vpb build_plus: variant={variant} allow_model={allow_model} use_premises={use_premises} step_limit={ctx.step_limit}")

    npz = np.load(ctx.dump / "demo.npz")
    analysis = vv.analyze_vpb_video(npz, ctx.reset, ctx.instruction, log=ctx.log)

    # Save diagnostic summary in dump/ep0 for inspection / rebuilds
    try:
        (ctx.dump / "vpb_analysis.txt").write_text(analysis.summary_text() + "\n")
    except Exception:
        pass

    max_calls = int(ctx.opts.get("max_model_calls", 4)) if allow_model else 0
    sheet = asr.AnswerSheet(
        max_calls=max_calls,
        max_seconds=240,
        timeout=100,
        retries=1,
        cache_dir=ctx.out / "looks",
        log=ctx.log,
    )
    ladder = pr.FallbackLadder(log=ctx.log)

    # 1. Decide which cube to pick (geometry + color evidence -> AnswerSheet if uncertain -> best guess)
    def ask_cube():
        if not analysis.exec_cubes or not allow_model:
            return None
        ans = sheet.ask(
            f"Instruction: '{ctx.instruction}'. Which numbered cube on the table should the robot pick up?",
            candidates=analysis.exec_cubes,
            current=ctx.reset["rgb"],
            keys=analysis.key_frames[:2],
            hint=f"color-matcher guess: {analysis.exec_cubes[analysis.cube_idx].id if analysis.cube_idx is not None else 'none'} (reasons: {analysis.evidence_cube.reasons})",
            n_answers=1,
            blends=0,
            crops=1,
            mark_keys=False,
        )
        if not ans.cached:
            ctx.calls.append({
                "kind": "look:cube",
                "wall_s": round(float(ans.latency), 1),
                "answer": {"ok": ans.ok, "ids": ans.ids, "confidence": ans.confidence, "reason": ans.reason},
                "usage": ans.usage,
            })
        if ans.ok and ans.ids:
            idx = next((i for i, c in enumerate(analysis.exec_cubes) if c.id == ans.ids[0]), None)
            if idx is not None:
                return idx
        return None

    dec_cube = ladder.decide(
        "target_cube",
        needs_memory=False,
        evidence=analysis.evidence_cube,
        ask=ask_cube if allow_model else None,
        heuristic=lambda: (analysis.cube_idx if analysis.cube_idx is not None else (0 if analysis.exec_cubes else None)),
        heuristic_keeps_memory=True,
        memory_guess=analysis.cube_idx,
    )
    cube_i = dec_cube.value
    if cube_i is not None and 0 <= cube_i < len(analysis.exec_cubes):
        cube_ob = analysis.exec_cubes[cube_i]
        cube_xy = np.asarray(cube_ob.xy, dtype=float)
        cube_top = float(cube_ob.top)
        other_cubes = [np.asarray(c.xy, dtype=float) for i, c in enumerate(analysis.exec_cubes) if i != cube_i]
    else:
        # Degenerate fallback: use first detected object or table center
        cube_xy = np.array([0.0, 0.0], dtype=float)
        cube_top = 0.04
        other_cubes = []

    # 2. Decide which target disc to place on (video tracker evidence -> AnswerSheet if uncertain -> memory guess)
    def ask_target():
        if not analysis.exec_targets or not allow_model:
            return None
        hint_id = (analysis.exec_targets[analysis.target_slot].id
                   if analysis.target_slot is not None and 0 <= analysis.target_slot < len(analysis.exec_targets)
                   else "none")
        # Use mark_keys=False whenever targets swapped in the video!
        mark_k = (len(analysis.swaps) == 0)
        ans = sheet.ask(
            f"Instruction: '{ctx.instruction}'. Watch the key video frames (placements and button press) and identify "
            f"which numbered target disc in the current image the cube must be placed on.",
            candidates=analysis.exec_targets,
            current=ctx.reset["rgb"],
            keys=analysis.key_frames[:5],
            hint=f"video tracker derived target #{hint_id}; reasons for uncertainty: {analysis.evidence_target.reasons}",
            n_answers=1,
            blends=1 if mark_k else 0,
            crops=1,
            mark_keys=mark_k,
        )
        if not ans.cached:
            ctx.calls.append({
                "kind": "look:target",
                "wall_s": round(float(ans.latency), 1),
                "answer": {"ok": ans.ok, "ids": ans.ids, "confidence": ans.confidence, "reason": ans.reason},
                "usage": ans.usage,
            })
        if ans.ok and ans.ids:
            idx = next((i for i, t in enumerate(analysis.exec_targets) if t.id == ans.ids[0]), None)
            if idx is not None:
                return idx
        return None

    dec_target = ladder.decide(
        "target_disc",
        needs_memory=True,
        evidence=analysis.evidence_target,
        ask=ask_target if allow_model else None,
        memory_guess=analysis.target_slot if analysis.target_slot is not None else (0 if analysis.slots else None),
    )
    t_slot = dec_target.value
    if t_slot is not None and 0 <= t_slot < len(analysis.slots):
        target_xy = analysis.slots[t_slot].copy()
    elif analysis.target_xy is not None:
        target_xy = analysis.target_xy.copy()
    elif analysis.slots:
        t_slot = 0
        target_xy = analysis.slots[0].copy()
    else:
        t_slot = None
        target_xy = np.array([0.0, 0.0], dtype=float)

    ctx.log(f"vpb build_plus decided: cube={cube_i} ({dec_cube.route}, xy={np.round(cube_xy,3).tolist()}) | "
            f"target={t_slot} ({dec_target.route}, xy={np.round(target_xy,3).tolist()})")

    return VpbField(
        ctx=ctx,
        analysis=analysis,
        cube_xy=cube_xy,
        cube_top=cube_top,
        cube_color=analysis.parsed_goal.cube_color,
        other_cubes=other_cubes,
        target_slot=t_slot,
        target_xy=target_xy,
        slots=analysis.slots,
        sheet=sheet,
        ladder=ladder,
        use_premises=use_premises,
        allow_model=allow_model,
    )
