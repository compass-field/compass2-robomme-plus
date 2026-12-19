"""Compass2 Tier-2 task field for RoboMME VideoRepick.

Structure of VideoRepick:
- Conditioning video: the robot picks up one target block, lifts it, and puts it back down.
  On easy/medium episodes (3 identical blocks), the blocks then slide/swap places on the table.
  On hard episodes (15 multi-colored blocks), the blocks remain stationary after release.
- Execution: repeatedly pick up and put down the same target block N times (N in {1, 2, 3, ...}
  parsed from the instruction), then press the grey button to stop.

Design (Tier 2: geometry-first + episode-scoped memory + frugal VLM):
1. `build_plus(ctx)` detects the button and blocks via `plus_geo`, finds the demo release pose
   from `demo.npz`, and tracks all blocks from post-release to reset with `GeoTracker`.
2. `evidence_check` verifies the tracked target and button; `AnswerSheet` is invoked only if
   evidence self-checks flag ambiguity (0 VLM calls on clean episodes).
3. Frozen `pi0.5` performs contact grasping inside a tight `Workspace` `W_k` with non-target
   `Bump`s; channel-potential stages handle transit, lift, putdown, and button press.
4. `PremiseMonitor` + `FailureCounter` handle empty grasps, slips, and re-localization.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

import perception
from field import Bump, Stage, Workspace
from tasks import plus_geo as pg
from tasks.answer_sheet import AnswerSheet, gripper_events
from tasks.evidence_check import Evidence, count_plausible, tracker_health
from tasks.plus_retry import FailureCounter
from tasks.premises import BROKEN, OK, UNKNOWN, Check, Premise, PremiseMonitor, Resolution
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="VideoRepick",
    build_plus="tasks.vr_plus:build_plus",
    skill=None,
    opts={"max_model_calls": 4},
)

# Small oblique front-camera parallax offsets calibrated on train H5 demos (std ~1 mm).
BLOCK_XY_OFFSET = np.array([-0.0061, 0.0019], dtype=float)
BUTTON_XY_OFFSET = np.array([-0.0075, 0.0024], dtype=float)

WORD_TO_INT = {
    "once": 1, "one": 1,
    "twice": 2, "two": 2,
    "three": 3, "thrice": 3,
    "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}
KNOWN_COLOURS = {"red", "blue", "green", "yellow", "orange", "purple", "cyan", "pink"}


def parse_repick_count(instruction: str) -> int:
    """Parse how many pick-and-putdown cycles the instruction asks for."""
    text = (instruction or "").lower()
    m = re.search(r"\b(\d+)\s+times?\b", text)
    if m:
        return max(1, int(m.group(1)))
    for word, val in WORD_TO_INT.items():
        if re.search(rf"\b{word}\s+times?\b", text) or (word in ("once", "twice", "thrice") and re.search(rf"\b{word}\b", text)):
            return val
    return 1


def _find_button(scene: pg.Scene):
    """Find the grey stop button (achromatic, area ~47-54 cm^2, top ~0.033 m) without splitting it."""
    cands = [o for o in scene.objects if o.area > 30e-4 and o.colour.get("achromatic", False)]
    if not cands:
        cands = [o for o in scene.objects if o.area > 35e-4 and 0.015 <= o.top <= 0.060]
    if not cands:
        return None
    return min(
        cands,
        key=lambda o: (
            0 if o.colour.get("achromatic", False) else 1,
            abs(o.area - 50e-4) + 0.05 * abs(o.top - 0.033),
        ),
    )


def _split_touching_blocks(objs: list[pg.GeoObject]) -> list[pg.GeoObject]:
    """Split any merged multi-block cluster (area > 29 cm^2) along its principal axis."""
    out = []
    next_id = 1
    for o in objs:
        if o.top < 0.020:
            continue
        if o.area > 29e-4 and o.length > 0.065:
            k = max(2, min(4, int(round(o.area / 19e-4))))
            u = np.array([np.cos(o.yaw), np.sin(o.yaw)], dtype=float)
            cen = np.asarray(o.xy, dtype=float)
            offs = np.linspace(-0.5 * (k - 1) / k, 0.5 * (k - 1) / k, k) * o.length
            for off in offs:
                p = cen + off * u
                sub = pg.GeoObject(
                    id=next_id,
                    xy=[float(p[0]), float(p[1])],
                    top=o.top,
                    area=o.area / k,
                    length=o.length / k,
                    width=o.width,
                    yaw=o.yaw,
                    shape="box",
                    kind="object",
                    n_cells=max(1, o.n_cells // k),
                    pixel=list(o.pixel),
                    bbox=list(o.bbox),
                    n_pixels=max(1, o.n_pixels // k),
                    colour=dict(o.colour),
                    cam=o.cam,
                    split="pca_area",
                    edge=o.edge,
                    extra=dict(o.extra),
                )
                out.append(sub)
                next_id += 1
        else:
            cp = pg.GeoObject(**{**o.__dict__, "id": next_id})
            out.append(cp)
            next_id += 1
    return out


def _detect_blocks(frame: pg.Frame, btn_xy=None) -> list[pg.GeoObject]:
    """Detect blocks (dropping the button first, and splitting any touching multi-block clusters)."""
    drop_xy = [(btn_xy, 0.055)] if btn_xy is not None else ()
    sc = pg.detect(frame, drop_xy=drop_xy)
    return _split_touching_blocks(sc.objects)


def _lin_path(start: np.ndarray, goal: np.ndarray, step_m: float = 0.012, min_steps: int = 2) -> np.ndarray:
    """Linear Cartesian interpolation from start to goal with bounded per-step distance."""
    start = np.asarray(start, dtype=float)
    goal = np.asarray(goal, dtype=float)
    dist = float(np.linalg.norm(goal - start))
    n = max(min_steps, int(np.ceil(dist / max(step_m, 1e-4))))
    ts = np.linspace(1.0 / n, 1.0, n)[:, None]
    return start[None] + ts * (goal - start)[None]


def _safe_transit_points(start: np.ndarray, goal: np.ndarray, transit_z: float = 0.21,
                         step_m: float = 0.012) -> np.ndarray:
    """Two- or three-segment collision-free transit over table objects."""
    start = np.asarray(start, dtype=float)
    goal = np.asarray(goal, dtype=float)
    xy_dist = float(np.linalg.norm(goal[:2] - start[:2]))
    segs = []
    cur = start.copy()
    zt = max(transit_z, start[2], goal[2])
    if xy_dist > 0.035 and cur[2] < zt - 0.015:
        p1 = np.array([cur[0], cur[1], zt])
        segs.append(_lin_path(cur, p1, step_m=step_m))
        cur = p1
    if xy_dist > 0.008:
        p2 = np.array([goal[0], goal[1], max(cur[2], goal[2])])
        segs.append(_lin_path(cur, p2, step_m=step_m))
        cur = p2
    if np.linalg.norm(goal - cur) > 0.003:
        segs.append(_lin_path(cur, goal, step_m=step_m))
    if not segs:
        return goal[None].copy()
    return np.vstack(segs)


def _track_demo_target(ctx):
    """Identify target block and button from demo.npz + reset frame."""
    demo_path = Path(ctx.dump) / "demo.npz"
    data = np.load(demo_path)
    rgbs = data["rgb"]
    depths = data["depth"]
    eefs = data["eef"]
    grippers = data["gripper"]
    joints = data["joints"]

    extrinsic = np.asarray(ctx.reset["extrinsic"], dtype=float)
    K = ctx.reset.get("intrinsics")
    K = np.asarray(K, dtype=float) if K is not None and np.asarray(K).shape == (3, 3) else perception.K_DEFAULT.copy()

    n_all = len(rgbs)
    n_vid = min(int(ctx.video_len), n_all - 1) if ctx.video_len else max(0, n_all - 1)
    reset_idx = n_all - 1

    def make_frame(idx: int) -> pg.Frame:
        return pg.Frame(
            rgb=rgbs[idx],
            depth=depths[idx],
            extrinsic=extrinsic,
            K=K,
            q=joints[idx].astype(float) if np.all(np.isfinite(joints[idx])) else None,
            eef=eefs[idx, :3].astype(float) if np.all(np.isfinite(eefs[idx, :3])) else None,
            finger=float(grippers[idx, 0]) if np.isfinite(grippers[idx, 0]) else None,
            cam="front",
            step=idx,
        )

    # 1. Detect button first (without expected_area), then detect blocks with button dropped and touching blocks split.
    fr_reset = make_frame(reset_idx)
    btn_obj = _find_button(pg.detect(fr_reset))
    btn_xy = np.asarray(btn_obj.xy, dtype=float) if btn_obj is not None else None
    blocks_reset = _detect_blocks(fr_reset, btn_xy=btn_xy)
    drop_xy = [(btn_xy, 0.055)] if btn_xy is not None else ()

    # 2. Find demo grasp/release times and XY from gripper events in the conditioning video.
    d_grasp_t = None
    d_rel_t = None
    d_rel_xy = None
    if n_vid > 0:
        f_vid = grippers[:n_vid, 0]
        if np.all(np.isfinite(f_vid)):
            ev = gripper_events(f_vid)
            rels = [t for t, kind in ev if kind == "release"]
            grasps = [t for t, kind in ev if kind == "grasp"]
            if grasps:
                d_grasp_t = grasps[-1]
            if rels:
                d_rel_t = rels[-1]
            elif grasps:
                d_rel_t = min(grasps[-1] + 50, n_vid - 1)
        if d_rel_t is None:
            zs = eefs[:n_vid, 2]
            if np.any(np.isfinite(zs)):
                d_rel_t = int(np.nanargmin(zs))
            else:
                d_rel_t = max(0, n_vid // 2)
        # If the demo gripper closed empty during lift (f < 0.008), grasp XY is closer to the block than release XY.
        if d_grasp_t is not None and d_rel_t > d_grasp_t and np.nanmin(grippers[d_grasp_t:d_rel_t, 0]) < 0.008:
            d_rel_xy = np.asarray(eefs[d_grasp_t, :2], dtype=float)
        else:
            d_rel_xy = np.asarray(eefs[d_rel_t, :2], dtype=float)

    # 3. Advance t_start until the gripper has lifted clear of the block (z >= 0.14 m).
    t_start = d_rel_t if d_rel_t is not None else 0
    while t_start < n_vid - 1 and np.isfinite(eefs[t_start, 2]) and eefs[t_start, 2] < 0.14:
        t_start += 1

    # 4. Track blocks from t_start through the rest of the video to reset_idx.
    ts = list(range(t_start, n_vid, 2))
    if not ts or ts[-1] != reset_idx:
        ts.append(reset_idx)

    tr = pg.GeoTracker(gate=0.04, gate_grow=0.008, gate_max=0.14)
    for t in ts:
        sc = pg.detect(make_frame(t), drop_xy=drop_xy)
        sc.objects = _split_touching_blocks(sc.objects)
        tr.observe(sc, step=t)

    # 5. Match the track whose start_xy is closest to d_rel_xy.
    best_tid, best_d0 = None, 999.0
    if d_rel_xy is not None and tr.tracks:
        for tid, trk in tr.tracks.items():
            d0 = float(np.linalg.norm(np.asarray(trk["start_xy"]) - d_rel_xy))
            # Prefer tracks that are still alive near the end if two are similarly close.
            score = d0 + (0.03 if trk["miss"] > 10 else 0.0)
            if score < best_d0:
                best_d0 = score
                best_tid = tid

    health = tr.health()
    pred_xy = np.asarray(tr.tracks[best_tid]["xy"], dtype=float) if best_tid is not None else d_rel_xy

    # 6. Snap to nearest block at reset.
    target_blk = None
    d_snap = 999.0
    if blocks_reset and pred_xy is not None:
        dists = [float(np.linalg.norm(np.asarray(o.xy) - pred_xy)) for o in blocks_reset]
        idx_min = int(np.argmin(dists))
        d_snap = dists[idx_min]
        target_blk = blocks_reset[idx_min]

    # 7. Evidence self-checks; frugal AnswerSheet fallback only when uncertain.
    checks = [
        count_plausible(len(blocks_reset), lo=1, hi=25, what="blocks"),
        count_plausible(1 if btn_obj is not None else 0, expected=1, what="button"),
        tracker_health(health, max_merges=0, max_unseen=20, keys=[best_tid] if best_tid is not None else None),
    ]
    if best_d0 > 0.035:
        checks.append((False, [f"demo release distance large ({best_d0:.3f} m)"]))
    if d_snap > 0.045:
        checks.append((False, [f"reset snap distance large ({d_snap:.3f} m)"]))
    ev = Evidence(target_blk.id if target_blk else None, *checks)

    vlm_used = False
    if ev.uncertain and blocks_reset and ctx.max_calls > 0:
        ctx.log(f"VideoRepick evidence uncertain ({ev.reasons}); invoking frugal AnswerSheet")
        sheet = AnswerSheet(max_calls=min(2, ctx.max_calls), cache_dir=ctx.out / "looks", log=ctx.log)
        keys = []
        if d_rel_t is not None and 0 <= d_rel_t < n_vid:
            keys.append(("demo release frame", rgbs[d_rel_t]))
        if n_vid > 0:
            keys.append(("last video frame", rgbs[n_vid - 1]))
        hint = f"tracker chose candidate {target_blk.id}" if target_blk else "tracker uncertain"
        ans = sheet.ask(
            "Which numbered block in the current frame is the same block that was picked up in the video?",
            candidates=blocks_reset,
            current=rgbs[reset_idx],
            keys=keys,
            hint=hint,
            n_answers=1,
            mark_keys=False,
            blends=0,
            crops=1,
        )
        ctx.calls.append({"kind": "answer_sheet", "ok": ans.ok, "reason": ans.reason, "stats": sheet.stats()})
        vlm_used = True
        if ans.ok and ans.ids:
            by_id = {o.id: o for o in blocks_reset}
            if ans.ids[0] in by_id:
                target_blk = by_id[ans.ids[0]]

    if target_blk is None:
        raise RuntimeError("VideoRepick: could not identify target block")
    if btn_xy is None:
        raise RuntimeError("VideoRepick: could not identify stop button")

    distractors = [np.asarray(o.xy, dtype=float) for o in blocks_reset if o.id != target_blk.id]
    info = {
        "n_blocks": len(blocks_reset),
        "d_rel_t": d_rel_t,
        "t_start": t_start,
        "best_d0": round(float(best_d0), 4),
        "d_snap": round(float(d_snap), 4),
        "health": health,
        "evidence_ok": ev.ok,
        "evidence_reasons": ev.reasons,
        "vlm_used": vlm_used,
        "target_colour": target_blk.colour.get("name", "unknown"),
    }
    return target_blk, btn_xy, distractors, info


class TargetBlockPresent(Premise):
    """Check that the target block is still detected near its expected XY when the arm is clear."""

    name = "target_block_present"
    cost = 0
    stale_after = None

    def __init__(self, field_ref):
        self.f = field_ref

    def check(self, o, step):
        # Only check while approaching with arm clear above the table.
        if self.f.phase != "approach" or o.p[2] < 0.14 or (step % 15 != 0):
            return Check(UNKNOWN, "arm not clear or non-check step")
        blks = _detect_blocks(pg.frame_from_obs(o, "front"), btn_xy=self.f.btn_raw_xy)
        if not blks:
            return Check(UNKNOWN, "no blocks visible")
        dists = [float(np.linalg.norm(np.asarray(ob.xy) - self.f.target_raw_xy)) for ob in blks]
        if min(dists) < 0.055:
            return Check(OK)
        return Check(BROKEN, f"nearest block {min(dists):.3f} m from expected target")

    def resolve(self, window):
        if not window.frames:
            return None
        _, o = window.frames[-1]
        blks = _detect_blocks(pg.frame_from_obs(o, "front"), btn_xy=self.f.btn_raw_xy)
        if not blks:
            return None
        nearest = min(blks, key=lambda ob: float(np.linalg.norm(np.asarray(ob.xy) - self.f.target_raw_xy)))
        if float(np.linalg.norm(np.asarray(nearest.xy) - self.f.target_raw_xy)) < 0.09:
            return Resolution(True, np.asarray(nearest.xy, dtype=float).tolist(), "relocalized")
        return None

    def best_guess(self, window):
        return Resolution(True, self.f.target_raw_xy.tolist(), "best_guess:keep")


class VideoRepickField:
    """Staged potential-field controller for VideoRepick."""

    def __init__(self, ctx, target_blk: pg.GeoObject, btn_raw_xy: np.ndarray, distractors: list[np.ndarray],
                 n_repicks: int, build_info: dict):
        self.ctx = ctx
        self.log = ctx.log
        self.n_repicks = int(n_repicks)
        self.completed = 0
        self.build_info = build_info

        self.target_raw_xy = np.asarray(target_blk.xy, dtype=float)
        self.target_xy = self.target_raw_xy + BLOCK_XY_OFFSET
        self.target_colour = target_blk.colour.get("name", "unknown")
        self.btn_raw_xy = np.asarray(btn_raw_xy, dtype=float)
        self.btn_xy = self.btn_raw_xy + BUTTON_XY_OFFSET
        self.distractors = [np.asarray(d, dtype=float) for d in distractors]

        self.phase = "approach"   # approach -> grasp -> lift -> putdown -> ... -> press_approach -> press_down -> press_up
        self._changed = True
        self._stage_enter_step = 0
        self._hold_steps = 0
        self._empty_steps = 0
        self._plan_issued_for_phase = False
        self._press_attempts = 0
        self._fallback_grasp_active = False

        self.fc = FailureCounter(reperceive_after=2, give_up_after=5, log=ctx.log)
        self.monitor = PremiseMonitor(
            [TargetBlockPresent(self)],
            step_limit=ctx.step_limit,
            reserve=120,
            on_resolved=self._on_resolved,
            log=ctx.log,
            trace=ctx.trace,
        )
        self._stage = self._make_stage()

    def _on_resolved(self, name, res: Resolution):
        if name == "target_block_present" and res.value is not None:
            self.target_raw_xy = np.asarray(res.value, dtype=float)
            self.target_xy = self.target_raw_xy + BLOCK_XY_OFFSET
            self._stage = self._make_stage()
            self._changed = True

    def _grasp_prompt(self) -> str:
        if self.target_colour in KNOWN_COLOURS:
            return f"pick up the {self.target_colour} block"
        return "pick up the block"

    def _distractor_bumps(self, include_button: bool = True) -> list[Bump]:
        bumps = []
        for idx, dxy in enumerate(self.distractors):
            if np.linalg.norm(dxy - self.target_raw_xy) < 0.035:
                continue
            bumps.append(Bump(f"block_{idx}", np.array([dxy[0], dxy[1], 0.025]), np.array([0.022, 0.022, 0.045])))
        if include_button:
            bumps.append(Bump("button", np.array([self.btn_raw_xy[0], self.btn_raw_xy[1], 0.025]),
                              np.array([0.045, 0.045, 0.045])))
        return bumps

    def _nearest_distractor_dist(self) -> float:
        ds = [float(np.linalg.norm(d - self.target_raw_xy)) for d in self.distractors
              if np.linalg.norm(d - self.target_raw_xy) >= 0.035]
        ds.append(float(np.linalg.norm(self.btn_raw_xy - self.target_raw_xy)))
        return min(ds) if ds else 0.20

    def _make_stage(self) -> Stage:
        tx, ty = float(self.target_xy[0]), float(self.target_xy[1])
        bx, by = float(self.btn_xy[0]), float(self.btn_xy[1])
        tag = f"{self.phase}_{self.completed}"

        if self.phase == "approach":
            g = np.array([tx, ty, 0.145])
            return Stage(tag, g, [0.02, 0.02, 0.025], Workspace(g, 0.015, 0.165),
                         self._distractor_bumps(True), prompt=self._grasp_prompt(), gripper=1.0, transit_z=0.21)

        if self.phase == "grasp":
            g = np.array([tx, ty, 0.022])
            d_nbr = self._nearest_distractor_dist()
            rad = float(np.clip(0.52 * d_nbr, 0.026, 0.042))
            return Stage(tag, g, [0.015, 0.015, 0.025], Workspace(g, rad, 0.175, guard=0.25),
                         self._distractor_bumps(True), prompt=self._grasp_prompt(), gripper=1.0, transit_z=0.20)

        if self.phase == "lift":
            g = np.array([tx, ty, 0.165])
            return Stage(tag, g, [0.02, 0.02, 0.02], Workspace(g, 0.015, 0.185),
                         [], prompt=self._grasp_prompt(), gripper=-1.0, transit_z=0.21)

        if self.phase == "putdown":
            g = np.array([tx, ty, 0.024])
            return Stage(tag, g, [0.02, 0.02, 0.02], Workspace(g, 0.015, 0.185),
                         [], prompt="put down the block", gripper=1.0, transit_z=0.21)

        if self.phase == "press_approach":
            g = np.array([bx, by, 0.150])
            return Stage("press_approach", g, [0.015, 0.015, 0.02], Workspace(g, 0.015, 0.175),
                         self._distractor_bumps(False), prompt="press the button to stop", gripper=-1.0, transit_z=0.21)

        if self.phase in ("press_down", "press_up"):
            z = 0.018 if self.phase == "press_down" else 0.155
            g = np.array([bx, by, z])
            return Stage(self.phase, g, [0.015, 0.015, 0.02], Workspace(g, 0.015, 0.180),
                         [], prompt="press the button to stop", gripper=-1.0, transit_z=0.21)

        # Fallback policy stage if button press didn't trigger termination after retries
        g = np.array([bx, by, 0.05])
        return Stage("press_policy", g, [0.03, 0.03, 0.04], Workspace(g, 0.08, 0.25),
                     [], prompt="press the button to stop", gripper=-1.0, transit_z=0.21)

    def _set_phase(self, new_phase: str, step: int):
        self.phase = new_phase
        self._stage_enter_step = step
        self._hold_steps = 0
        self._empty_steps = 0
        self._plan_issued_for_phase = False
        self._fallback_grasp_active = False
        self._stage = self._make_stage()
        self._changed = True

    def _relocalize_target(self, o, max_dist: float = 0.065):
        """Re-localize the target block from front depth while the arm is clear."""
        try:
            blks = _detect_blocks(pg.frame_from_obs(o, "front"), btn_xy=self.btn_raw_xy)
            if not blks:
                return False
            # Prefer matching colour if known, otherwise nearest block.
            same_col = [ob for ob in blks if ob.colour.get("name") == self.target_colour]
            pool = same_col if same_col else blks
            nearest = min(pool, key=lambda ob: float(np.linalg.norm(np.asarray(ob.xy) - self.target_raw_xy)))
            dist = float(np.linalg.norm(np.asarray(nearest.xy) - self.target_raw_xy))
            if dist < max_dist:
                self.target_raw_xy = np.asarray(nearest.xy, dtype=float)
                self.target_xy = self.target_raw_xy + BLOCK_XY_OFFSET
                return True
        except Exception:  # noqa: BLE001
            pass
        return False

    # ---- runtime interface
    def stage(self) -> Stage:
        return self._stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def gripper(self, o, cmd: float) -> float:
        if self.phase == "lift":
            return -1.0
        if self.phase in ("approach",):
            return 1.0
        if self.phase in ("press_approach", "press_down", "press_up"):
            return -1.0
        return cmd

    def forced_plan(self, o):
        """Channel-potential primitives for transit, lift, putdown, button press, and retry-fallback grasp."""
        tx, ty = float(self.target_xy[0]), float(self.target_xy[1])
        bx, by = float(self.btn_xy[0]), float(self.btn_xy[1])

        if self.phase == "approach":
            goal = np.array([tx, ty, 0.145])
            if np.linalg.norm(o.p - goal) > 0.015 or o.finger < 0.032:
                pts = _safe_transit_points(o.p, goal, transit_z=0.21, step_m=0.014)
                # Ensure at least 6 open steps if fingers were closed.
                if o.finger < 0.032 and len(pts) < 6:
                    pts = np.vstack([pts, np.repeat(goal[None], 6 - len(pts), axis=0)])
                return {"name": "transit to pre-grasp", "points": pts, "grippers": [1.0] * len(pts)}
            return None

        if self.phase == "grasp" and self._fallback_grasp_active and not self._plan_issued_for_phase:
            # Used only after >= 2 failed policy grasps: clean top-down grasp directly on target_xy.
            self._plan_issued_for_phase = True
            p_above = np.array([tx, ty, 0.11])
            p_down = np.array([tx, ty, 0.019])
            seg1 = _lin_path(o.p, p_above, step_m=0.012)
            seg2 = _lin_path(p_above, p_down, step_m=0.008)
            hold = np.repeat(p_down[None], 10, axis=0)
            pts = np.vstack([seg1, seg2, hold])
            grips = [1.0] * (len(seg1) + len(seg2)) + [-1.0] * len(hold)
            return {"name": "contact grasp fallback", "points": pts, "grippers": grips}

        if self.phase == "lift" and not self._plan_issued_for_phase:
            self._plan_issued_for_phase = True
            goal = np.array([o.p[0], o.p[1], 0.175])
            pts = _lin_path(o.p, goal, step_m=0.011, min_steps=10)
            hold = np.repeat(goal[None], 4, axis=0)
            pts = np.vstack([pts, hold])
            return {"name": "lift block", "points": pts, "grippers": [-1.0] * len(pts)}

        if self.phase == "putdown" and not self._plan_issued_for_phase:
            self._plan_issued_for_phase = True
            p_down = np.array([tx, ty, 0.023])
            p_up = np.array([tx, ty, 0.148])
            seg_down = _lin_path(o.p, p_down, step_m=0.010, min_steps=10)
            seg_open = np.repeat(p_down[None], 10, axis=0)
            seg_up = _lin_path(p_down, p_up, step_m=0.012, min_steps=10)
            pts = np.vstack([seg_down, seg_open, seg_up])
            grips = [-1.0] * len(seg_down) + [1.0] * (len(seg_open) + len(seg_up))
            return {"name": "putdown and retreat", "points": pts, "grippers": grips}

        if self.phase == "press_approach":
            goal = np.array([bx, by, 0.150])
            if np.linalg.norm(o.p - goal) > 0.015 or o.finger > 0.012:
                pts = _safe_transit_points(o.p, goal, transit_z=0.21, step_m=0.014)
                if o.finger > 0.012:
                    pts = np.vstack([pts, np.repeat(goal[None], 8, axis=0)])
                return {"name": "transit to button", "points": pts, "grippers": [-1.0] * len(pts)}
            return None

        if self.phase == "press_down" and not self._plan_issued_for_phase:
            self._plan_issued_for_phase = True
            p_press = np.array([bx, by, 0.012])
            p_up = np.array([bx, by, 0.155])
            seg_down = _lin_path(o.p, p_press, step_m=0.009, min_steps=14)
            seg_hold = np.repeat(p_press[None], 8, axis=0)
            seg_up = _lin_path(p_press, p_up, step_m=0.014, min_steps=8)
            pts = np.vstack([seg_down, seg_hold, seg_up])
            return {"name": "contact press button", "points": pts, "grippers": [-1.0] * len(pts)}

        return None

    def update(self, o) -> list[str]:
        ev = []
        self.monitor.update(o, o.step)
        dt = o.step - self._stage_enter_step

        if self.phase == "approach":
            goal = np.array([self.target_xy[0], self.target_xy[1], 0.145])
            if np.linalg.norm(o.p - goal) < 0.022 and o.finger >= 0.032 and not self.monitor.hold:
                fails = self.fc.count(f"cycle_{self.completed}")
                if fails > 0:
                    old_xy = self.target_xy.copy()
                    if self._relocalize_target(o, max_dist=0.10):
                        shift = float(np.linalg.norm(self.target_xy - old_xy))
                        if shift > 0.012:
                            self._stage = self._make_stage()
                            self._changed = True
                            ev.append(f"cycle {self.completed}: relocalized target (shift={shift:.3f}m)")
                            return ev
                self._set_phase("grasp", o.step)
                # After >= 2 failures, alternate fallback grasp and policy grasp with fresh re-localization.
                if fails >= 2 and (fails % 2 == 0):
                    self._fallback_grasp_active = True
                    ev.append(f"cycle {self.completed}: pre-grasp ready -> fallback grasp")
                else:
                    ev.append(f"cycle {self.completed}: pre-grasp ready -> policy grasp")

        elif self.phase == "grasp":
            holding = (o.cmd_gripper < 0) and (0.011 <= o.finger <= 0.029)
            empty = (o.cmd_gripper < 0) and (o.finger < 0.009)
            if holding:
                self._hold_steps += 1
                self._empty_steps = 0
            elif empty:
                self._empty_steps += 1
                self._hold_steps = 0
            else:
                self._hold_steps = 0
                self._empty_steps = 0

            if self._hold_steps >= 4 or (holding and o.p[2] >= 0.085):
                self._set_phase("lift", o.step)
                ev.append(f"cycle {self.completed}: grasp confirmed (f={o.finger:.4f}, z={o.p[2]:.3f}) -> lift")
            elif self._empty_steps >= 6 or dt >= 85:
                why = "empty grasp" if self._empty_steps >= 6 else "grasp timeout"
                act = self.fc.fail(f"cycle_{self.completed}", approach="fallback" if self._fallback_grasp_active else "policy", why=why)
                self._set_phase("approach", o.step)
                ev.append(f"cycle {self.completed}: {why} (act={act}) -> retry approach")

        elif self.phase == "lift":
            if o.p[2] >= 0.162 or dt >= 45:
                if 0.010 <= o.finger <= 0.030:
                    self._set_phase("putdown", o.step)
                    ev.append(f"cycle {self.completed}: lifted (z={o.p[2]:.3f}, f={o.finger:.4f}) -> putdown")
                else:
                    self.fc.fail(f"cycle_{self.completed}", approach="lift", why=f"slip during lift f={o.finger:.4f}")
                    self._set_phase("approach", o.step)
                    ev.append(f"cycle {self.completed}: slipped during lift -> retry approach")

        elif self.phase == "putdown":
            if dt >= 22 and o.p[2] >= 0.130 and o.finger >= 0.032:
                self._relocalize_target(o)
                self.completed += 1
                if self.completed < self.n_repicks:
                    self._set_phase("approach", o.step)
                    ev.append(f"cycle {self.completed}/{self.n_repicks} done -> next approach")
                else:
                    self._set_phase("press_approach", o.step)
                    ev.append(f"all {self.n_repicks} repicks done -> press_approach")

        elif self.phase == "press_approach":
            goal = np.array([self.btn_xy[0], self.btn_xy[1], 0.150])
            if np.linalg.norm(o.p - goal) < 0.022 and o.finger <= 0.012:
                self._set_phase("press_down", o.step)
                ev.append("over button -> press_down")

        elif self.phase == "press_down":
            if dt >= 24 and o.p[2] >= 0.135:
                self._press_attempts += 1
                if self._press_attempts < 2:
                    # Slight re-attempt if episode hasn't ended yet.
                    self._set_phase("press_approach", o.step)
                    ev.append(f"button press attempt {self._press_attempts} finished without stop -> retry")
                else:
                    self._set_phase("press_policy", o.step)
                    ev.append("handing button press to policy")

        return ev

    def ledger(self) -> dict:
        return {
            "phase": self.phase,
            "completed": self.completed,
            "n_repicks": self.n_repicks,
            "target_xy": np.round(self.target_xy, 4).tolist(),
            "btn_xy": np.round(self.btn_xy, 4).tolist(),
            "build_info": self.build_info,
            "failures": self.fc.summary(),
            "premises": self.monitor.ledger(),
        }


def build_plus(ctx) -> VideoRepickField:
    """Build the VideoRepick task field from demo.npz + reset observation."""
    n_repicks = parse_repick_count(ctx.instruction)
    target_blk, btn_raw_xy, distractors, info = _track_demo_target(ctx)
    ctx.log(
        f"VideoRepick build: n_repicks={n_repicks} target=({target_blk.xy[0]:.3f},{target_blk.xy[1]:.3f}) "
        f"col={target_blk.colour.get('name')} btn=({btn_raw_xy[0]:.3f},{btn_raw_xy[1]:.3f}) "
        f"n_blk={info['n_blocks']} d0={info['best_d0']} d_snap={info['d_snap']} vlm={info['vlm_used']}"
    )
    return VideoRepickField(ctx, target_blk, btn_raw_xy, distractors, n_repicks, info)
