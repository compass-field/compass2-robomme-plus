"""VideoRepick (vr) Tier 3 task field for Compass2 (`vr_plus`).

Task summary (from quantitative dissection of all 25 train H5 demos):
  - Easy / Medium: 3 identical-color 4cm cubes + 1 grey stop button. In the conditioning video,
    the arm picks up one cube, lifts it, puts it back down, retracts to (0, 0, 0.20), and then
    0-3 pairwise shell-game swaps permute the cubes on the table.
  - Hard: 15 colored 4cm cubes (red/green/blue) + 1 grey stop button. In the video, the arm
    picks up one cube and puts it back down (no swaps).
  - Execution: pick up and put down that same cube N times (N in {1, 2, 3, ...} from instruction),
    then press the grey stop button with closed gripper and retract.

Architecture:
  - Geometry-first perception (`plus_geo`) for both front and wrist RGB-D views (no simulator GT).
  - Constant-velocity Hungarian multi-object demo tracker from t=0 with occlusion gate + 1-to-1
    bijection re-acquisition (25/25 on train H5).
  - Proactive `effort="high"` VLM verification (`AnswerSheet`, `gpt-6.1-sol`) whenever tracking
    margin is low / occlusion re-acquisition occurs / demo has an empty grasp, or after repeated
    grasp failures, with safe fast fallback to the geometric tracker if the broker is offline.
  - Potential-field stage machine with non-target bumps, tight policy workspace W_k for contact
    grasping, wrist-camera XY refinement before grasp & button press, closed-loop finger-width
    grasp/release verification, and structured FailureCounter retry offsets.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from field import Bump, Stage, Workspace
from tasks import plus_geo as geo
from tasks.answer_sheet import AnswerSheet, gripper_events
from tasks.plus_retry import FailureCounter
from tasks.premises import BROKEN, OK, UNKNOWN, Check, Premise, PremiseMonitor, Resolution
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="VideoRepick",
    build_plus="tasks.vr_plus:build_plus",
    skill=None,
    opts={"max_model_calls": 6, "reserve_steps": 160},
)

# Measured from 25 train H5 demos:
# - Blocks: 4cm cubes, top ~0.040m, area ~15.8-21.0 cm^2; front-cam centroid bias dx ~ +6mm
# - Button: grey plunger, top ~0.0326m, area ~47.0-56.3 cm^2; front-cam centroid bias dx ~ +7.6mm, dy ~ -2.6mm
# - Holding block finger width: ~0.0183m; empty closed: 0.000m; open: 0.040m
BLOCK_AREA_MIN = 0.0008
BLOCK_AREA_MAX = 0.0032
BLOCK_TOP_MIN = 0.033
BLOCK_TOP_MAX = 0.055

BTN_AREA_MIN = 0.0032
BTN_TOP_MIN = 0.022
BTN_TOP_MAX = 0.039

FRONT_BLOCK_BIAS = np.array([-0.006, 0.000])
FRONT_BTN_BIAS = np.array([-0.0076, 0.0026])

FINGER_HOLD_LO = 0.010
FINGER_HOLD_HI = 0.030
FINGER_OPEN = 0.034
FINGER_CLOSED_EMPTY = 0.008

PICK_Z = 0.019
LIFT_Z = 0.155
LIFT_CONFIRM_Z = 0.145
PUT_Z = 0.020
APPROACH_Z = 0.148
RETRACT_Z = 0.155
BTN_APPROACH_Z = 0.150
BTN_PRESS_Z = 0.019
TRANSIT_Z = 0.205


# ---------------------------------------------------------------------------------------------------------
# Instruction parsing & geometry helpers
# ---------------------------------------------------------------------------------------------------------
_WORD_NUMS = {
    "one": 1, "once": 1, "a": 1,
    "two": 2, "twice": 2,
    "three": 3, "thrice": 3,
    "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
}


def parse_repick_count(instruction: str) -> int:
    """Parse how many pick-up & put-down cycles are requested by `instruction`."""
    s = (instruction or "").lower()
    m = re.search(r"for\s+(\d+|one|two|three|four|five|six|seven|eight)\s+time", s)
    if m:
        tok = m.group(1)
        return int(tok) if tok.isdigit() else _WORD_NUMS.get(tok, 1)
    m = re.search(r"\b(once|twice|thrice)\b", s)
    if m:
        return _WORD_NUMS[m.group(1)]
    m = re.search(r"\b(\d+)\s+time", s)
    if m:
        return max(1, int(m.group(1)))
    return 1


def is_block(o: geo.GeoObject) -> bool:
    return (BLOCK_AREA_MIN <= o.area <= BLOCK_AREA_MAX) and (BLOCK_TOP_MIN <= o.top <= BLOCK_TOP_MAX)


def is_button(o: geo.GeoObject) -> bool:
    return (o.area >= BTN_AREA_MIN) and (BTN_TOP_MIN <= o.top <= BTN_TOP_MAX)


def detect_front_scene(rgb, depth, extrinsic, K, q, eef, finger, step=0):
    fr = geo.Frame(rgb=rgb, depth=depth, extrinsic=extrinsic, K=K, q=q, eef=eef,
                   finger=float(finger), cam="front", step=step)
    return geo.detect(fr)


def detect_wrist_scene(o):
    if getattr(o, "wrist_depth", None) is None or getattr(o, "wrist_extrinsic", None) is None:
        return None
    fr = geo.frame_from_obs(o, cam="wrist")
    return geo.detect(fr)


def find_button_xy(scene: geo.Scene, apply_front_bias: bool = True):
    """Find the stop button XY from a Scene."""
    btns = [o for o in scene.objects if is_button(o)]
    if not btns:
        # Fallback: largest grey/achromatic object near x < -0.10
        cand = [o for o in scene.objects if o.area > 0.0025 and o.xy[0] < -0.08]
        btns = cand
    if not btns:
        return None, None
    btn = max(btns, key=lambda o: o.area)
    xy = np.array(btn.xy, dtype=float)
    if apply_front_bias and btn.cam == "front":
        xy = xy + FRONT_BTN_BIAS
    return xy, btn


def _interp_pts(p0, p1, step_m=0.010):
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    dist = float(np.linalg.norm(p1 - p0))
    n = max(1, int(np.ceil(dist / max(step_m, 1e-4))))
    return [p0 + (p1 - p0) * (k / n) for k in range(1, n + 1)]


# ---------------------------------------------------------------------------------------------------------
# Demo tracking + proactive VLM verification
# ---------------------------------------------------------------------------------------------------------
def track_demo_target(demo_npz, reset: dict, K=None, log=print):
    """Track all blocks through the conditioning video and identify the picked target at exec start.

    Returns dict with:
      target_xy (corrected), raw_target_xy, target_color, btn_xy, other_blocks_xy,
      exec_blocks (list[GeoObject]), target_obj (GeoObject|None),
      health (dict), key_frames (list[(label, rgb)]).
    """
    rgbs = demo_npz["rgb"]
    depths = demo_npz["depth"]
    eefs = demo_npz["eef"]
    grippers = demo_npz["gripper"]
    joints = demo_npz["joints"]
    ext = np.asarray(reset["extrinsic"], dtype=float)
    n_all = len(rgbs)
    n_demo = max(1, n_all - 1)  # last entry in demo.npz is the reset (first exec) frame

    w = grippers[:n_demo, 0]
    ev = gripper_events(w, closed=0.036, min_len=3)

    best_cyc = None
    demo_empty_grasp = False
    for i, (tg, kind) in enumerate(ev):
        if kind != "grasp":
            continue
        tr = ev[i + 1][0] if i + 1 < len(ev) and ev[i + 1][1] == "release" else n_demo - 1
        seg_z = eefs[tg:tr + 1, 2]
        seg_w = w[tg:tr + 1]
        max_z = float(np.nanmax(seg_z)) if len(seg_z) else 0.0
        med_w = float(np.nanmedian(seg_w)) if len(seg_w) else 0.0
        if max_z > 0.08 and FINGER_HOLD_LO <= med_w <= FINGER_HOLD_HI:
            best_cyc = (tg, tr, eefs[tg, :2].copy(), eefs[tr, :2].copy(), max_z, med_w)

    if best_cyc is None:
        # Simulator-side demo empty-grasp edge case: fall back to highest-lift grasp or lowest TCP z
        demo_empty_grasp = True
        log("  vr_track: WARNING no valid block-width grasp found in demo (possible demo empty-grasp); using fallback")
        cand = []
        for i, (tg, kind) in enumerate(ev):
            if kind == "grasp":
                tr = ev[i + 1][0] if i + 1 < len(ev) and ev[i + 1][1] == "release" else n_demo - 1
                max_z = float(np.nanmax(eefs[tg:tr + 1, 2]))
                med_w = float(np.nanmedian(w[tg:tr + 1]))
                cand.append((max_z, tg, tr, eefs[tg, :2].copy(), eefs[tr, :2].copy(), med_w))
        if cand:
            cand.sort(reverse=True)
            max_z, tg, tr, pg, pr, med_w = cand[0]
            best_cyc = (tg, tr, pg, pr, max_z, med_w)
        else:
            # Lowest TCP z in demo
            t_low = int(np.nanargmin(eefs[:n_demo, 2]))
            best_cyc = (t_low, min(n_demo - 1, t_low + 20), eefs[t_low, :2].copy(), eefs[t_low, :2].copy(),
                        float(np.nanmax(eefs[:n_demo, 2])), float(w[t_low]))

    tg, tr, p_g, p_r, max_z, med_w = best_cyc

    # Find first frame after release where arm clears the block
    t_start = min(n_demo - 1, tr + 25)
    for t in range(tr, n_demo):
        if np.isfinite(eefs[t, 2]) and eefs[t, 2] > 0.14:
            t_start = t
            break

    def get_scene(t):
        return detect_front_scene(rgbs[t], depths[t], ext, K, joints[t], eefs[t], grippers[t, 0], step=t)

    # Detect at t=0 (arm at home, zero occlusion!) and at reset (n_all - 1)
    s0 = get_scene(0)
    s_exec = get_scene(n_all - 1)
    blks0 = [o for o in s0.objects if is_block(o)]
    blks_exec = [o for o in s_exec.objects if is_block(o)]
    btn_xy, btn_obj = find_button_xy(s_exec, apply_front_bias=True)
    if btn_xy is None:
        btn_xy, btn_obj = find_button_xy(s0, apply_front_bias=True)
    if btn_xy is None:
        btn_xy = np.array([-0.20, 0.00], dtype=float)

    if not blks0:
        blks0 = blks_exec
    if not blks0:
        return {
            "target_xy": p_r.copy(),
            "raw_target_xy": p_r.copy(),
            "target_color": "",
            "btn_xy": btn_xy,
            "other_blocks_xy": [],
            "exec_blocks": [],
            "target_obj": None,
            "health": {"demo_empty_grasp": demo_empty_grasp, "min_margin": 0.0, "reacq": 0, "missed": 99, "moved": 0.0},
            "key_frames": [("grasp", rgbs[tg]), ("release", rgbs[tr])],
        }

    # Initialize multi-object tracks at t=0
    tracks = {
        i: {"xy": np.array(o.xy, dtype=float), "vel": np.zeros(2), "missed": 0, "obj": o}
        for i, o in enumerate(blks0)
    }
    tgt_tid = min(tracks.keys(), key=lambda i: float(np.linalg.norm(tracks[i]["xy"] - p_g)))
    init_dist = float(np.linalg.norm(tracks[tgt_tid]["xy"] - p_g))
    tracks[tgt_tid]["xy"] = p_r.copy()

    # Check if scene is static (hard mode: >= 6 blocks and no motion between t_start and n_demo-1)
    sample_ts = list(range(t_start, n_demo, 2))
    if not sample_ts or sample_ts[-1] != n_demo - 1:
        sample_ts.append(n_demo - 1)
    sample_ts.append(n_all - 1)

    # Optimization for 15-block static scenes: sample every 4 frames unless any block moves > 6mm
    if len(blks0) >= 6:
        coarse = list(range(t_start, n_demo, 6))
        if not coarse or coarse[-1] != n_demo - 1:
            coarse.append(n_demo - 1)
        coarse.append(n_all - 1)
        sample_ts = coarse

    min_margin = 999.0
    max_step = 0.0
    swaps_moved = 0.0
    reacq = 0
    low_margin_t = None

    for t in sample_ts:
        sc = s_exec if t == n_all - 1 else get_scene(t)
        blks = [o for o in sc.objects if is_block(o)]
        if not blks:
            continue
        tids = list(tracks.keys())
        det_xy = np.array([o.xy for o in blks], dtype=float)
        pred_xy = np.array([
            tracks[i]["xy"] + (0.8 * tracks[i]["vel"] if tracks[i]["missed"] < 8 else 0.0)
            for i in tids
        ], dtype=float)
        C = np.linalg.norm(pred_xy[:, None, :] - det_xy[None, :, :], axis=2)
        ri, ci = linear_sum_assignment(C)
        matched_t, matched_d = set(), set()
        for r, c in zip(ri, ci):
            d = float(C[r, c])
            tid = tids[r]
            gate = 0.055 if tracks[tid]["missed"] == 0 else min(0.24, 0.055 + 0.02 * tracks[tid]["missed"])
            if d < gate:
                new_xy = det_xy[c]
                step_d = float(np.linalg.norm(new_xy - tracks[tid]["xy"]))
                if tid == tgt_tid:
                    swaps_moved += step_d
                    max_step = max(max_step, step_d)
                    if len(det_xy) > 1:
                        dists = np.sort(C[r])
                        margin = float(dists[1] - dists[0])
                        if margin < min_margin:
                            min_margin = margin
                            low_margin_t = t
                if tracks[tid]["missed"] > 0:
                    reacq += 1
                    tracks[tid]["vel"] = np.zeros(2)
                else:
                    tracks[tid]["vel"] = new_xy - tracks[tid]["xy"]
                tracks[tid]["xy"] = new_xy
                tracks[tid]["missed"] = 0
                tracks[tid]["obj"] = blks[c]
                matched_t.add(tid)
                matched_d.add(c)

        # 1-to-1 bijection fallback when exactly one track is occluded and one detection reappears
        unm_t = [tid for tid in tids if tid not in matched_t]
        unm_d = [c for c in range(len(det_xy)) if c not in matched_d]
        if len(unm_t) == 1 and len(unm_d) == 1:
            tid, c = unm_t[0], unm_d[0]
            tracks[tid]["xy"] = det_xy[c]
            tracks[tid]["vel"] = np.zeros(2)
            tracks[tid]["missed"] = 0
            tracks[tid]["obj"] = blks[c]
            matched_t.add(tid)
            reacq += 1

        for tid in tids:
            if tid not in matched_t:
                tracks[tid]["missed"] += 1
                tracks[tid]["vel"] *= 0.85

    raw_xy = tracks[tgt_tid]["xy"].copy()
    # Snap to nearest block in s_exec
    target_obj = None
    if blks_exec:
        target_obj = min(blks_exec, key=lambda o: float(np.linalg.norm(np.array(o.xy) - raw_xy)))
        if float(np.linalg.norm(np.array(target_obj.xy) - raw_xy)) < 0.04:
            raw_xy = np.array(target_obj.xy, dtype=float)
        else:
            target_obj = None

    target_xy = raw_xy + FRONT_BLOCK_BIAS
    other_blocks_xy = [
        np.array(o.xy, dtype=float) + FRONT_BLOCK_BIAS
        for o in blks_exec
        if target_obj is None or o.id != target_obj.id
    ]
    target_color = target_obj.colour.get("name", "") if target_obj is not None else ""

    # Key frames for VLM verification (grasp, release, mid-swap/low-margin)
    key_frames = [
        (f"demo grasp t={tg}", rgbs[tg]),
        (f"demo release t={tr}", rgbs[tr]),
    ]
    if low_margin_t is not None and low_margin_t not in (tg, tr, n_all - 1):
        key_frames.append((f"swap close-pass t={low_margin_t}", rgbs[low_margin_t]))
    elif n_demo - t_start > 40:
        t_mid = (t_start + n_demo) // 2
        key_frames.append((f"demo mid-shuffle t={t_mid}", rgbs[t_mid]))

    health = {
        "demo_empty_grasp": demo_empty_grasp,
        "init_dist": round(init_dist, 4),
        "min_margin": round(min_margin, 4),
        "max_step": round(max_step, 4),
        "moved": round(swaps_moved, 4),
        "reacq": reacq,
        "missed": int(tracks[tgt_tid]["missed"]),
        "n_blocks": len(blks_exec),
        "tg": int(tg),
        "tr": int(tr),
    }
    log(f"  vr_track: target=({target_xy[0]:+.3f},{target_xy[1]:+.3f}) color={target_color!r} "
        f"btn=({btn_xy[0]:+.3f},{btn_xy[1]:+.3f}) health={health}")
    return {
        "target_xy": target_xy,
        "raw_target_xy": raw_xy,
        "target_color": target_color,
        "btn_xy": btn_xy,
        "other_blocks_xy": other_blocks_xy,
        "exec_blocks": blks_exec,
        "target_obj": target_obj,
        "health": health,
        "key_frames": key_frames,
    }


def vlm_verify_target(sheet: AnswerSheet, info: dict, current_rgb, log=print):
    """Proactive high-effort VLM verification when tracking margin is low or uncertain.

    Returns (new_target_obj | None, ans). Safe no-op if broker is unreachable.
    """
    blks = info.get("exec_blocks") or []
    tgt_obj = info.get("target_obj")
    if not blks or tgt_obj is None:
        return None, None
    hint = f"geometry tracker selected candidate {tgt_obj.id} (xy={np.round(tgt_obj.xy, 3).tolist()}, colour={tgt_obj.colour.get('name')})"
    q = (
        "In the conditioning video, the robot picked up one block and put it back down"
        + (" (and the blocks may have then swapped positions on the table)." if info["health"].get("moved", 0) > 0.05 else ".")
        + " Which numbered block in the current frame is that SAME block that was picked up?"
    )
    ans = sheet.ask(
        q,
        candidates=blks,
        current=current_rgb,
        keys=info.get("key_frames", []),
        hint=hint,
        n_answers=1,
        tag="vr_verify",
    )
    if ans.ok and ans.ids:
        chosen_id = ans.ids[0]
        for o in blks:
            if o.id == chosen_id:
                if o.id != tgt_obj.id:
                    log(f"  vr_vlm: overriding tracker id {tgt_obj.id} -> {o.id} ({ans.confidence}: {ans.reason})")
                else:
                    log(f"  vr_vlm: confirmed tracker id {o.id} ({ans.confidence}: {ans.reason})")
                return o, ans
    return None, ans


# ---------------------------------------------------------------------------------------------------------
# Premise: target block still present near expected XY
# ---------------------------------------------------------------------------------------------------------
class TargetBlockPresent(Premise):
    name = "target_block_present"
    cost = 0
    stale_after = 40

    def __init__(self, get_state):
        self._get_state = get_state

    def check(self, o, step):
        st_name, target_xy = self._get_state()
        if st_name != "approach_pick":
            return Check(OK)
        # Don't check when gripper is low over target (occluding it)
        if o.p[2] < 0.11 and float(np.linalg.norm(o.p[:2] - target_xy)) < 0.06:
            return Check(UNKNOWN, "gripper over target")
        if step % 10 != 0:
            return Check(OK)
        sc = detect_front_scene(o.rgb, o.depth, o.extrinsic, None, o.q,
                                np.concatenate([o.p, o.rpy]), o.finger, step=step)
        blks = [b for b in sc.objects if is_block(b)]
        if not blks:
            return Check(UNKNOWN, "no blocks visible")
        dists = [float(np.linalg.norm(np.array(b.xy) + FRONT_BLOCK_BIAS - target_xy)) for b in blks]
        if min(dists) < 0.045:
            return Check(OK)
        return Check(BROKEN, f"nearest block {min(dists)*100:.1f}cm from target")

    def resolve(self, window):
        if not window.frames:
            return None
        step, o = window.frames[-1]
        _, target_xy = self._get_state()
        sc = detect_front_scene(o.rgb, o.depth, o.extrinsic, None, o.q,
                                np.concatenate([o.p, o.rpy]), o.finger, step=step)
        blks = [b for b in sc.objects if is_block(b)]
        if not blks:
            return None
        best = min(blks, key=lambda b: float(np.linalg.norm(np.array(b.xy) + FRONT_BLOCK_BIAS - target_xy)))
        new_xy = np.array(best.xy, dtype=float) + FRONT_BLOCK_BIAS
        if float(np.linalg.norm(new_xy - target_xy)) < 0.09:
            return Resolution(True, new_xy.tolist(), "relocalized_front")
        return None

    def best_guess(self, window):
        _, target_xy = self._get_state()
        return Resolution(True, target_xy.tolist(), "best_guess:keep")


# ---------------------------------------------------------------------------------------------------------
# Task Field
# ---------------------------------------------------------------------------------------------------------
_RETRY_OFFSETS = [
    np.array([0.0, 0.0]),
    np.array([0.005, 0.0]),
    np.array([-0.005, 0.0]),
    np.array([0.0, 0.005]),
    np.array([0.0, -0.005]),
]


class VideoRepickField:
    """Potential-field stage machine for VideoRepick (N pick-and-putdown cycles + stop button)."""

    def __init__(self, ctx, track_info: dict, n_repicks: int, sheet: AnswerSheet):
        self.ctx = ctx
        self.log = ctx.log
        self.sheet = sheet
        self.track_info = track_info
        self.n_repicks = max(1, int(n_repicks))

        self.target_xy = np.array(track_info["target_xy"], dtype=float)
        self.target_color = track_info.get("target_color", "")
        self.btn_xy = np.array(track_info["btn_xy"], dtype=float)
        self.other_blocks_xy = [np.array(xy, dtype=float) for xy in track_info.get("other_blocks_xy", [])]
        self.wrist_refined_target = False
        self.wrist_refined_btn = False

        # Stage state: approach_pick | grasp | lift | putdown | retract | approach_button | press_button | retreat_button
        self.cycle = 0
        self.phase = "approach_pick"
        self._changed = True
        self.phase_enter_step = 0
        self.open_hold = 0
        self.btn_press_attempts = 0
        self.grasp_offset = np.zeros(2)

        self.retry = FailureCounter(reperceive_after=2, give_up_after=6, log=ctx.log)
        self.monitor = PremiseMonitor(
            [TargetBlockPresent(lambda: (self.phase, self.target_xy))],
            step_limit=ctx.step_limit,
            reserve=int(ctx.opts.get("reserve_steps", 160)),
            rebuild=None,
            on_resolved=self._on_resolved,
            log=ctx.log,
            trace=ctx.trace,
        )
        self._stage = self._build_stage()

    def _on_resolved(self, name, r: Resolution):
        if name == "target_block_present" and r.value is not None:
            self.target_xy = np.asarray(r.value, dtype=float)[:2]
            self._set_phase(self.phase, self.phase_enter_step, rebuild_only=True)

    def _make_bumps(self, exclude_target: bool = True, exclude_button: bool = False):
        bumps = []
        for i, xy in enumerate(self.other_blocks_xy):
            if exclude_target and float(np.linalg.norm(xy - self.target_xy)) < 0.03:
                continue
            bumps.append(Bump(f"blk_{i}", np.array([xy[0], xy[1], 0.025]), np.array([0.030, 0.030, 0.048])))
        if not exclude_button:
            bumps.append(Bump("stop_btn", np.array([self.btn_xy[0], self.btn_xy[1], 0.020]), np.array([0.048, 0.048, 0.045])))
        return bumps

    def _pick_prompt(self):
        if self.target_color in ("red", "green", "blue"):
            return f"pick up the {self.target_color} block"
        return "pick up the block"

    def _build_stage(self) -> Stage:
        txy = self.target_xy + self.grasp_offset
        if self.phase == "approach_pick":
            g = np.array([txy[0], txy[1], APPROACH_Z])
            return Stage(
                f"approach_pick_{self.cycle}", g, [0.02, 0.02, 0.025],
                Workspace(g, 0.030, APPROACH_Z + 0.04),
                self._make_bumps(exclude_target=True, exclude_button=False),
                prompt=self._pick_prompt(), gripper=1.0, transit_z=TRANSIT_Z,
            )
        if self.phase == "grasp":
            g = np.array([txy[0], txy[1], PICK_Z])
            return Stage(
                f"grasp_{self.cycle}", g, [0.015, 0.015, 0.02],
                Workspace(g, 0.042, 0.165, guard=0.5),
                self._make_bumps(exclude_target=True, exclude_button=False),
                prompt=self._pick_prompt(), gripper=1.0, transit_z=TRANSIT_Z,
            )
        if self.phase == "lift":
            g = np.array([txy[0], txy[1], LIFT_Z])
            return Stage(
                f"lift_{self.cycle}", g, [0.02, 0.02, 0.02],
                Workspace(g, 0.035, 0.20),
                self._make_bumps(exclude_target=True, exclude_button=False),
                prompt="lift the block", gripper=-1.0, transit_z=TRANSIT_Z,
            )
        if self.phase == "putdown":
            g = np.array([txy[0], txy[1], PUT_Z])
            return Stage(
                f"putdown_{self.cycle}", g, [0.02, 0.02, 0.02],
                Workspace(g, 0.040, 0.17),
                self._make_bumps(exclude_target=True, exclude_button=False),
                prompt="put down the block", gripper=-1.0, transit_z=TRANSIT_Z,
            )
        if self.phase == "retract":
            g = np.array([txy[0], txy[1], RETRACT_Z])
            return Stage(
                f"retract_{self.cycle}", g, [0.025, 0.025, 0.02],
                Workspace(g, 0.040, 0.21),
                self._make_bumps(exclude_target=True, exclude_button=False),
                prompt="lift the gripper", gripper=1.0, transit_z=TRANSIT_Z,
            )
        if self.phase == "approach_button":
            g = np.array([self.btn_xy[0], self.btn_xy[1], BTN_APPROACH_Z])
            return Stage(
                "approach_button", g, [0.02, 0.02, 0.02],
                Workspace(g, 0.025, BTN_APPROACH_Z + 0.04),
                self._make_bumps(exclude_target=False, exclude_button=True),
                prompt="press the button to stop", gripper=-1.0, transit_z=TRANSIT_Z,
            )
        if self.phase == "press_button":
            g = np.array([self.btn_xy[0], self.btn_xy[1], BTN_PRESS_Z])
            return Stage(
                "press_button", g, [0.015, 0.015, 0.015],
                Workspace(g, 0.030, BTN_APPROACH_Z + 0.02),
                self._make_bumps(exclude_target=False, exclude_button=True),
                prompt="press the button to stop", gripper=-1.0, transit_z=TRANSIT_Z,
            )
        # retreat_button
        g = np.array([self.btn_xy[0], self.btn_xy[1], RETRACT_Z])
        return Stage(
            "retreat_button", g, [0.025, 0.025, 0.02],
            Workspace(g, 0.040, 0.21),
            self._make_bumps(exclude_target=False, exclude_button=True),
            prompt="press the button to stop", gripper=-1.0, transit_z=TRANSIT_Z,
        )

    def _set_phase(self, phase: str, step: int, rebuild_only: bool = False):
        self.phase = phase
        if not rebuild_only:
            self.phase_enter_step = step
            self.open_hold = 0
        self._stage = self._build_stage()
        self._changed = True

    def _refine_target_from_wrist(self, o):
        sc = detect_wrist_scene(o)
        if sc is None:
            return False
        blks = [b for b in sc.objects if is_block(b)]
        if not blks:
            return False
        best = min(blks, key=lambda b: float(np.linalg.norm(np.array(b.xy) - self.target_xy)))
        d = float(np.linalg.norm(np.array(best.xy) - self.target_xy))
        if d < 0.035:
            old = self.target_xy.copy()
            self.target_xy = np.array(best.xy, dtype=float)
            self.wrist_refined_target = True
            self.log(f"  vr_wrist: refined target ({old[0]:+.4f},{old[1]:+.4f}) -> "
                     f"({self.target_xy[0]:+.4f},{self.target_xy[1]:+.4f}) (d={d*1000:.1f}mm)")
            self._stage = self._build_stage()
            return True
        return False

    def _refine_button_from_wrist(self, o):
        sc = detect_wrist_scene(o)
        if sc is None:
            return False
        xy, _ = find_button_xy(sc, apply_front_bias=False)
        if xy is None:
            return False
        d = float(np.linalg.norm(xy - self.btn_xy))
        if d < 0.035:
            old = self.btn_xy.copy()
            self.btn_xy = xy
            self.wrist_refined_btn = True
            self.log(f"  vr_wrist: refined button ({old[0]:+.4f},{old[1]:+.4f}) -> "
                     f"({self.btn_xy[0]:+.4f},{self.btn_xy[1]:+.4f}) (d={d*1000:.1f}mm)")
            self._stage = self._build_stage()
            return True
        return False

    def _relocalize_target_front(self, o):
        sc = detect_front_scene(o.rgb, o.depth, o.extrinsic, None, o.q,
                                np.concatenate([o.p, o.rpy]), o.finger, step=o.step)
        blks = [b for b in sc.objects if is_block(b)]
        if not blks:
            return
        best = min(blks, key=lambda b: float(np.linalg.norm(np.array(b.xy) + FRONT_BLOCK_BIAS - self.target_xy)))
        new_xy = np.array(best.xy, dtype=float) + FRONT_BLOCK_BIAS
        if float(np.linalg.norm(new_xy - self.target_xy)) < 0.06:
            self.target_xy = new_xy
            self.other_blocks_xy = [
                np.array(b.xy, dtype=float) + FRONT_BLOCK_BIAS for b in blks if b.id != best.id
            ]
        # On 2nd failure, also run proactive VLM verification if available
        if self.retry.needs_verify(f"pick_{self.cycle}"):
            info = dict(self.track_info, exec_blocks=blks, target_obj=best)
            new_obj, _ = vlm_verify_target(self.sheet, info, o.rgb, log=self.log)
            if new_obj is not None:
                self.target_xy = np.array(new_obj.xy, dtype=float) + FRONT_BLOCK_BIAS
                self.target_color = new_obj.colour.get("name", self.target_color)

    # ---- runtime interface
    def stage(self) -> Stage:
        return self._stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def before_query(self, o):
        ev = []
        if self.phase == "approach_pick" and not self.wrist_refined_target:
            if 0.09 <= o.p[2] <= 0.19 and float(np.linalg.norm(o.p[:2] - self.target_xy)) < 0.04:
                if self._refine_target_from_wrist(o):
                    ev.append("wrist refined target")
        elif self.phase == "approach_button" and not self.wrist_refined_btn:
            if 0.09 <= o.p[2] <= 0.19 and float(np.linalg.norm(o.p[:2] - self.btn_xy)) < 0.04:
                if self._refine_button_from_wrist(o):
                    ev.append("wrist refined button")
        return ev

    def forced_plan(self, o):
        """Field-made motion primitives for deterministic transit, lift, putdown, retract, button press,
        and bounded-dwell contact grasp fallback."""
        txy = self.target_xy + self.grasp_offset
        dwell = o.step - self.phase_enter_step

        if self.phase == "approach_pick":
            # Move cleanly via transit_z above target with open gripper
            if self.monitor.hold:
                return None
            goal = np.array([txy[0], txy[1], APPROACH_Z])
            if float(np.linalg.norm(o.p - goal)) > 0.012:
                pts = []
                p = o.p.copy()
                if float(np.linalg.norm(p[:2] - txy)) > 0.03 and p[2] < TRANSIT_Z - 0.015:
                    p_up = np.array([p[0], p[1], TRANSIT_Z])
                    pts.extend(_interp_pts(p, p_up, 0.012))
                    p = p_up
                    p_over = np.array([txy[0], txy[1], TRANSIT_Z])
                    pts.extend(_interp_pts(p, p_over, 0.012))
                    p = p_over
                pts.extend(_interp_pts(p, goal, 0.011))
                pts = pts[:16]
                return {"name": "transit to target", "points": pts, "grippers": [1.0] * len(pts)}
            return None

        if self.phase == "grasp":
            # Let pi0.5 attempt contact grasp in W_k first for up to 24 steps; if still not grasped,
            # execute a clean vertical contact grasp primitive ("closes the gripper").
            if dwell < 24:
                return None
            p = o.p.copy()
            pts, gs = [], []
            p_above = np.array([txy[0], txy[1], max(0.08, p[2])])
            if float(np.linalg.norm(p[:2] - txy)) > 0.010:
                pts.extend(_interp_pts(p, p_above, 0.010))
                gs.extend([1.0] * len(pts))
                p = p_above
            p_pick = np.array([txy[0], txy[1], PICK_Z])
            seg = _interp_pts(p, p_pick, 0.008)
            pts.extend(seg)
            gs.extend([1.0] * len(seg))
            # Close gripper at PICK_Z for 8 steps
            for _ in range(8):
                pts.append(p_pick.copy())
                gs.append(-1.0)
            return {"name": "contact grasp (closes the gripper)", "points": pts, "grippers": gs}

        if self.phase == "lift":
            goal = np.array([o.p[0], o.p[1], LIFT_Z])
            pts = _interp_pts(o.p, goal, 0.010)[:16]
            return {"name": "lift block", "points": pts, "grippers": [-1.0] * len(pts)}

        if self.phase == "putdown":
            p_put = np.array([txy[0], txy[1], PUT_Z])
            if o.p[2] > PUT_Z + 0.008 and dwell < 26:
                pts = _interp_pts(o.p, p_put, 0.009)[:16]
                return {"name": "putdown descend", "points": pts, "grippers": [-1.0] * len(pts)}
            # Open gripper gently once at table (or settled on a high-grasped block)
            pts = [np.array([o.p[0], o.p[1], max(PUT_Z, o.p[2])])] * 6
            return {"name": "putdown release", "points": pts, "grippers": [1.0] * len(pts)}

        if self.phase == "retract":
            goal = np.array([o.p[0], o.p[1], RETRACT_Z])
            pts = _interp_pts(o.p, goal, 0.012)[:16]
            return {"name": "retract after putdown", "points": pts, "grippers": [1.0] * len(pts)}

        if self.phase == "approach_button":
            goal = np.array([self.btn_xy[0], self.btn_xy[1], BTN_APPROACH_Z])
            pts = []
            p = o.p.copy()
            if float(np.linalg.norm(p[:2] - self.btn_xy)) > 0.03 and p[2] < TRANSIT_Z - 0.015:
                p_up = np.array([p[0], p[1], TRANSIT_Z])
                pts.extend(_interp_pts(p, p_up, 0.012))
                p = p_up
                p_over = np.array([self.btn_xy[0], self.btn_xy[1], TRANSIT_Z])
                pts.extend(_interp_pts(p, p_over, 0.012))
                p = p_over
            pts.extend(_interp_pts(p, goal, 0.011))
            if not pts:
                pts = [goal] * 4
            pts = pts[:16]
            return {"name": "transit to button", "points": pts, "grippers": [-1.0] * len(pts)}

        if self.phase == "press_button":
            p_press = np.array([self.btn_xy[0], self.btn_xy[1], BTN_PRESS_Z])
            pts = _interp_pts(o.p, p_press, 0.009)
            for _ in range(5):
                pts.append(p_press.copy())
            return {"name": "contact press stop button", "points": pts, "grippers": [-1.0] * len(pts)}

        if self.phase == "retreat_button":
            goal = np.array([self.btn_xy[0], self.btn_xy[1], RETRACT_Z])
            if o.p[2] < RETRACT_Z - 0.008:
                pts = _interp_pts(o.p, goal, 0.012)[:16]
                return {"name": "retreat from button", "points": pts, "grippers": [-1.0] * len(pts)}
            return {"name": "hold after button", "points": [goal] * 6, "grippers": [-1.0] * 6}

        return None

    def gripper(self, o, cmd: float) -> float:
        if self.phase in ("approach_pick", "retract"):
            return 1.0
        if self.phase in ("lift", "approach_button", "press_button", "retreat_button"):
            return -1.0
        if self.phase == "putdown" and o.p[2] > PUT_Z + 0.010 and (o.step - self.phase_enter_step) < 26:
            return -1.0
        return cmd

    def update(self, o):
        ev = []
        self.monitor.update(o, o.step)
        txy = self.target_xy + self.grasp_offset
        dwell = o.step - self.phase_enter_step

        if self.phase == "approach_pick":
            if not self.wrist_refined_target and 0.09 <= o.p[2] <= 0.19 and float(np.linalg.norm(o.p[:2] - self.target_xy)) < 0.035:
                if self._refine_target_from_wrist(o):
                    ev.append("wrist refined target")
                    txy = self.target_xy + self.grasp_offset
            if float(np.linalg.norm(o.p[:2] - txy)) < 0.015 and o.p[2] < APPROACH_Z + 0.020 and not self.monitor.hold:
                self._set_phase("grasp", o.step)
                ev.append(f"approach_pick_{self.cycle} done -> grasp")

        elif self.phase == "grasp":
            # Detect successful grasp: gripper closed on block width (0.010..0.030) while low
            if o.p[2] < 0.055 and FINGER_HOLD_LO <= o.finger <= FINGER_HOLD_HI and o.cmd_gripper < 0:
                self._set_phase("lift", o.step)
                ev.append(f"grasped block (w={o.finger:.4f}, z={o.p[2]:.3f}) -> lift")
            # Detect empty grasp (closed all the way to < 0.008)
            elif o.p[2] < 0.055 and o.finger < FINGER_CLOSED_EMPTY and o.cmd_gripper < 0 and dwell > 8:
                act = self.retry.fail(f"pick_{self.cycle}", approach=tuple(np.round(self.grasp_offset, 3)), why="empty grasp")
                self._relocalize_target_front(o)
                idx = min(self.retry.count(f"pick_{self.cycle}"), len(_RETRY_OFFSETS) - 1)
                self.grasp_offset = _RETRY_OFFSETS[idx].copy()
                self.wrist_refined_target = False
                self._set_phase("approach_pick", o.step)
                ev.append(f"empty grasp ({act}) -> retry approach_pick offset={self.grasp_offset.tolist()}")
            elif dwell > 95:
                act = self.retry.fail(f"pick_{self.cycle}", approach=tuple(np.round(self.grasp_offset, 3)), why="grasp timeout")
                self._relocalize_target_front(o)
                idx = min(self.retry.count(f"pick_{self.cycle}"), len(_RETRY_OFFSETS) - 1)
                self.grasp_offset = _RETRY_OFFSETS[idx].copy()
                self.wrist_refined_target = False
                self._set_phase("approach_pick", o.step)
                ev.append(f"grasp timeout ({act}) -> retry approach_pick")

        elif self.phase == "lift":
            # Verify still holding block during lift
            if o.p[2] > 0.065 and (o.finger < FINGER_CLOSED_EMPTY or o.finger > 0.033):
                act = self.retry.fail(f"pick_{self.cycle}", approach="lift_drop", why=f"dropped w={o.finger:.4f}")
                self._relocalize_target_front(o)
                self.wrist_refined_target = False
                self._set_phase("approach_pick", o.step)
                ev.append(f"dropped during lift (w={o.finger:.4f}, {act}) -> retry")
            elif o.p[2] >= LIFT_CONFIRM_Z and FINGER_HOLD_LO <= o.finger <= FINGER_HOLD_HI:
                self.retry.success(f"pick_{self.cycle}")
                self.grasp_offset = np.zeros(2)
                self._set_phase("putdown", o.step)
                ev.append(f"lift_{self.cycle} confirmed (z={o.p[2]:.3f}, w={o.finger:.4f}) -> putdown")

        elif self.phase == "putdown":
            if o.p[2] <= 0.048 and o.finger >= FINGER_OPEN:
                self.open_hold += 1
                if self.open_hold >= 3:
                    self._set_phase("retract", o.step)
                    ev.append(f"putdown_{self.cycle} released -> retract")
            else:
                self.open_hold = 0

        elif self.phase == "retract":
            if o.p[2] >= RETRACT_Z - 0.010:
                self.cycle += 1
                self.wrist_refined_target = False
                if self.cycle < self.n_repicks:
                    self._relocalize_target_front(o)
                    self._set_phase("approach_pick", o.step)
                    ev.append(f"cycle {self.cycle}/{self.n_repicks} done -> next approach_pick")
                else:
                    self._set_phase("approach_button", o.step)
                    ev.append(f"all {self.n_repicks} repicks done -> approach_button")

        elif self.phase == "approach_button":
            if not self.wrist_refined_btn and 0.09 <= o.p[2] <= 0.19 and float(np.linalg.norm(o.p[:2] - self.btn_xy)) < 0.035:
                if self._refine_button_from_wrist(o):
                    ev.append("wrist refined button")
            if float(np.linalg.norm(o.p[:2] - self.btn_xy)) < 0.012 and o.p[2] <= BTN_APPROACH_Z + 0.020 and o.finger < FINGER_CLOSED_EMPTY:
                self._set_phase("press_button", o.step)
                ev.append("approach_button done -> press_button")

        elif self.phase == "press_button":
            if o.p[2] <= 0.027 and dwell >= 12:
                self.btn_press_attempts += 1
                self._set_phase("retreat_button", o.step)
                ev.append(f"button pressed (z={o.p[2]:.4f}, attempt={self.btn_press_attempts}) -> retreat_button")
            elif dwell >= 45:
                self.btn_press_attempts += 1
                self._set_phase("retreat_button", o.step)
                ev.append(f"button press timeout (z={o.p[2]:.4f}) -> retreat_button")

        elif self.phase == "retreat_button":
            if o.p[2] >= RETRACT_Z - 0.012 and dwell >= 35 and self.btn_press_attempts < 3:
                # Episode didn't terminate yet; re-refine button and press again with slight offset
                offsets = [np.array([0.0, 0.0]), np.array([-0.005, 0.0]), np.array([0.005, 0.0])]
                self.btn_xy = self.btn_xy + offsets[min(self.btn_press_attempts, len(offsets) - 1)]
                self._set_phase("approach_button", o.step)
                ev.append(f"button not triggered yet -> retry press #{self.btn_press_attempts + 1}")

        return ev

    def ledger(self):
        return {
            "stage": self.stage().name,
            "cycle": self.cycle,
            "n_repicks": self.n_repicks,
            "target_xy": [round(float(x), 4) for x in self.target_xy],
            "btn_xy": [round(float(x), 4) for x in self.btn_xy],
            "track_health": self.track_info.get("health"),
            "retry": self.retry.summary(),
            "vlm": self.sheet.stats(),
            "premises": self.monitor.ledger(),
        }


def build_plus(ctx):
    n_repicks = parse_repick_count(ctx.instruction)
    ctx.log(f"vr_build: instruction={ctx.instruction!r} -> n_repicks={n_repicks}")

    demo_npz = np.load(ctx.dump / "demo.npz")
    K = ctx.reset.get("intrinsics")
    info = track_demo_target(demo_npz, ctx.reset, K=K, log=ctx.log)

    # Proactive Tier 3 high-effort VLM verification when tracking margin is low or occlusion/empty-grasp occurred
    sheet = AnswerSheet(
        effort="high",
        max_calls=int(ctx.opts.get("max_model_calls", 6)),
        timeout=90,
        retries=0,
        cache_dir=ctx.out / "vlm_cache",
        log=ctx.log,
    )
    h = info["health"]
    needs_vlm = (
        h.get("demo_empty_grasp", False)
        or h.get("missed", 0) > 0
        or h.get("reacq", 0) > 0
        or (h.get("min_margin", 999.0) < 0.025)
    )
    if needs_vlm and info.get("exec_blocks") and info.get("target_obj") is not None:
        ctx.log(f"vr_build: low-margin/occlusion trigger ({h}) -> invoking proactive effort=high VLM")
        new_obj, ans = vlm_verify_target(sheet, info, ctx.reset["rgb"], log=ctx.log)
        if ans is not None:
            ctx.calls.append({"kind": "vlm_verify", "ok": ans.ok, "ids": ans.ids, "reason": ans.reason, "latency": ans.latency})
        if new_obj is not None:
            info["target_obj"] = new_obj
            info["raw_target_xy"] = np.array(new_obj.xy, dtype=float)
            info["target_xy"] = info["raw_target_xy"] + FRONT_BLOCK_BIAS
            info["target_color"] = new_obj.colour.get("name", "")
            info["other_blocks_xy"] = [
                np.array(o.xy, dtype=float) + FRONT_BLOCK_BIAS
                for o in info["exec_blocks"]
                if o.id != new_obj.id
            ]

    return VideoRepickField(ctx, info, n_repicks, sheet)
