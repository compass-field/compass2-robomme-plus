"""PickHighlight task field (Tier 2: geometry-first + color-first perception, frugal VLM).

Task: "first press the button, then pick up all cubes that have been highlighteted with white areas on the table".
Execution structure (verified from PickHighlight H5 demos):
  - No conditioning video (video_len == 0).
  - At t=0: one grey/white square button (area ~47-56 cm^2, top ~0.033 m, achromatic) and 3-6 colored cubes
    (area ~17-21 cm^2, top ~0.040 m, red/green/blue).
  - During execution (steps ~10..100), white circular disks appear on the table around the target cubes.
  - The robot must first press the button, then pick up (grasp & lift) every highlighted cube (putting non-last
    cubes back down before picking the next; lifting the last cube completes the episode).

Control architecture:
  - Button press: channel-potential approach over cube bumps + deterministic closed-gripper vertical press.
  - Highlight observation: continuous table-depth-masked white-disk detection on front RGB-D (angular-sector
    coverage + Voronoi nearest-cube pixel counts). Self-checked with evidence_check; AnswerSheet VLM fallback
    is invoked only on ambiguous/missing evidence (0 VLM calls on clean scenes).
  - Cube pickup: channel-potential pre-grasp detour -> frozen pi0.5 contact grasping inside tight Workspace W_k
    with non-target Bumps and stage prompt "pick up the <color> cube" -> forced vertical lift -> putdown/retreat.
  - PremiseMonitor + FailureCounter retries (re-localize via plus_geo on slip/empty close; deterministic top-grasp
    fallback after repeated policy grasp failures).
"""
from __future__ import annotations

import numpy as np

import perception
from field import Bump, Stage, Workspace, correction_path
from tasks import answer_sheet as asr
from tasks import evidence_check as evc
from tasks import plus_geo as pg
from tasks.plus_retry import FailureCounter
from tasks.premises import BROKEN, OK, UNKNOWN, Check, Premise, PremiseMonitor, Resolution
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="PickHighlight",
    build_plus="tasks.ph_plus:build_plus",
    skill=None,
    opts={"max_model_calls": 2},
)

# Systematic front-camera footprint centroid offset vs true physical center (calibrated on train H5 demos).
BTN_OFFSET = np.array([-0.010, 0.002], dtype=float)
CUBE_OFFSET = np.array([-0.006, 0.002], dtype=float)

BTN_PRESS_Z = 0.022
APPROACH_Z = 0.145
PREGRASP_Z = 0.125
LIFT_Z = 0.175
PUTDOWN_Z = 0.026
TRANSIT_Z = 0.21

# Grasp holding thresholds (4 cm cube -> finger ~0.018-0.021 m; closed empty -> ~0.000 m; open -> 0.040 m).
HOLD_MIN_FINGER = 0.010
HOLD_MAX_FINGER = 0.033
EMPTY_MAX_FINGER = 0.008


def _backproject_world(depth_mm: np.ndarray, K: np.ndarray, ext: np.ndarray) -> np.ndarray:
    """Back-project (H, W) depth in mm to (H, W, 3) world coordinates."""
    H, W = depth_mm.shape
    u, v = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    z_cam = depth_mm.astype(np.float32) * 0.001
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    x_cam = (u - cx) * z_cam / fx
    y_cam = (v - cy) * z_cam / fy
    p_cam = np.stack([x_cam, y_cam, z_cam], axis=-1)
    R = np.asarray(ext[:, :3], dtype=np.float32)
    t = np.asarray(ext[:, 3], dtype=np.float32)
    return (p_cam - t) @ R


def _interp_segment(p0: np.ndarray, p1: np.ndarray, step: float = 0.011) -> list[np.ndarray]:
    """Linearly interpolate waypoints from p0 to p1 with spacing <= step."""
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    dist = float(np.linalg.norm(p1 - p0))
    n = max(int(np.ceil(dist / step)), 1)
    return [p0 + (p1 - p0) * (i / n) for i in range(1, n + 1)]


def _detour_plan(stage: Stage, start: np.ndarray, goal: np.ndarray, gripper: float,
                 step: float = 0.012, max_chunks: int = 8) -> tuple[list[np.ndarray], list[float]]:
    """Compute a bump-avoiding waypoint path from start to goal using field.correction_path."""
    pts: list[np.ndarray] = []
    p = np.asarray(start, dtype=float).copy()
    goal = np.asarray(goal, dtype=float)
    st = Stage(stage.name, goal, stage.sigma, stage.workspace, list(stage.bumps),
               prompt=stage.prompt, gripper=gripper, transit_z=stage.transit_z, floor_z=stage.floor_z)
    for _ in range(max_chunks):
        if np.linalg.norm(p - goal) < 0.012:
            break
        seg, _ = correction_path(st, p, 16, max_step=step, budget=0.30)
        for q in seg:
            pts.append(q)
            if np.linalg.norm(q - goal) < 0.010:
                break
        p = pts[-1]
        if np.linalg.norm(p - goal) < 0.012:
            break
    if not pts:
        pts = [goal.copy()]
    return pts, [float(gripper)] * len(pts)


def _classify_scene(scene: pg.Scene):
    """Split a plus_geo Scene into (button_obj, cube_objs)."""
    objs = list(scene.objects)
    if not objs:
        return None, []
    # Primary: achromatic object with area > 30 cm^2 (button is ~47-56 cm^2, cubes are ~17-21 cm^2).
    achrom_big = [o for o in objs if o.colour.get("achromatic") and o.area > 0.0030]
    if achrom_big:
        btn = max(achrom_big, key=lambda o: o.area)
    else:
        # Fallback: largest achromatic object, or largest object overall.
        achrom = [o for o in objs if o.colour.get("achromatic")]
        btn = max(achrom, key=lambda o: o.area) if achrom else max(objs, key=lambda o: o.area)
    cubes = [o for o in objs if o is not btn and 0.0006 <= o.area <= 0.0040 and 0.020 <= o.top <= 0.070]
    if not cubes:
        cubes = [o for o in objs if o is not btn]
    return btn, cubes


def _match_unclaimed_cube(det_cubes, cubes: list[dict], cur_idx: int, max_dist: float = 0.045):
    """Find the closest detected cube to cubes[cur_idx] that does not belong to another known cube."""
    cur = cubes[cur_idx]
    txy = cur["xy"]
    tcol = cur["color"]
    other_xys = [c["xy"] for i, c in enumerate(cubes) if i != cur_idx]

    def _is_other(pxy):
        d_cur = float(np.linalg.norm(pxy - txy))
        for oxy in other_xys:
            d_oth = float(np.linalg.norm(pxy - oxy))
            if d_oth < 0.040 and d_oth < d_cur:
                return True
        return False

    cands = []
    for d in det_cubes:
        pxy = np.asarray(d.xy, dtype=float) + CUBE_OFFSET
        dist = float(np.linalg.norm(pxy - txy))
        if dist <= max_dist and not _is_other(pxy):
            cands.append((0 if d.colour.get("name") == tcol else 1, dist, d, pxy))
    if not cands:
        return None, None
    cands.sort(key=lambda x: (x[0], x[1]))
    return cands[0][2], cands[0][3]


def _target_occluded(sc: pg.Scene, txy: np.ndarray, K: np.ndarray, ext: np.ndarray) -> bool:
    """Return True if the robot mask in `sc` covers the projected target cube area."""
    if sc.robot is None or ext is None:
        return False
    p3 = np.array([[float(txy[0]), float(txy[1]), 0.02]], dtype=float)
    p_cam = (ext[:, :3] @ p3.T).T + ext[:, 3]
    if p_cam[0, 2] <= 0.05:
        return True
    uv = (K @ p_cam.T).T
    u = int(round(float(uv[0, 0] / uv[0, 2])))
    v = int(round(float(uv[0, 1] / uv[0, 2])))
    H, W = sc.robot.shape[:2]
    u0, u1 = max(0, u - 10), min(W, u + 11)
    v0, v1 = max(0, v - 10), min(H, v + 11)
    if u0 >= u1 or v0 >= v1:
        return True
    return float(sc.robot[v0:v1, u0:u1].mean()) > 0.08


class CubeStillThere(Premise):
    """Verify the active target cube is still present near its remembered xy when unobstructed."""

    name = "cube_still_there"
    cost = 0
    stale_after = None

    def __init__(self, field_ref):
        self.field_ref = field_ref

    def check(self, o, step):
        f = self.field_ref
        if f.phase not in ("pregrasp",) or f.cur_target is None or f.cur_idx is None:
            return Check(OK)
        # Skip check while arm is low over the table (likely occluding the cube).
        if o.p[2] < 0.14:
            return Check(UNKNOWN, "arm low, view may be occluded")
        if step - f._last_premise_check < 15:
            return Check(OK)
        f._last_premise_check = step
        try:
            sc = pg.detect(pg.frame_from_obs(o, "front"))
            txy = f.cur_target["xy"]
            if _target_occluded(sc, txy, f.K, o.extrinsic):
                return Check(UNKNOWN, "target cube occluded by robot arm")
            _, cubes = _classify_scene(sc)
            det, _ = _match_unclaimed_cube(cubes, f.cubes, f.cur_idx, max_dist=0.045)
            if det is not None:
                return Check(OK)
            best_d = min((float(np.linalg.norm(np.asarray(c.xy) + CUBE_OFFSET - txy)) for c in cubes), default=9.9)
            return Check(BROKEN, f"target cube not within 4.5cm of {txy.round(3).tolist()} (nearest {best_d:.3f})")
        except Exception:
            return Check(UNKNOWN, "geo detect error")

    def resolve(self, window):
        f = self.field_ref
        if not window.frames or f.cur_target is None or f.cur_idx is None:
            return None
        _, o = window.frames[-1]
        try:
            sc = pg.detect(pg.frame_from_obs(o, "front"))
            if _target_occluded(sc, f.cur_target["xy"], f.K, o.extrinsic):
                return Resolution(True, f.cur_target["xy"].tolist(), "occluded:keep_memory")
            _, cubes = _classify_scene(sc)
            det, new_xy = _match_unclaimed_cube(cubes, f.cubes, f.cur_idx, max_dist=0.055)
            if det is not None and new_xy is not None:
                return Resolution(True, new_xy.tolist(), "relocalized via plus_geo")
        except Exception:
            pass
        return None

    def best_guess(self, window):
        f = self.field_ref
        val = f.cur_target["xy"].tolist() if f.cur_target is not None else None
        return Resolution(True, val, "best_guess:keep_memory")


class PickHighlightField:
    """Task field for PickHighlight: press button -> pick all highlighted cubes."""

    def __init__(self, ctx, btn_xy: np.ndarray, cubes: list[dict], rgb0: np.ndarray,
                 scene0: pg.Scene, table_z: float):
        self.ctx = ctx
        self.log = ctx.log
        self.btn_xy = np.asarray(btn_xy, dtype=float)
        self.cubes = cubes                          # list of dicts: {id, xy, geo_xy, color, area, top}
        self.rgb0 = rgb0.astype(np.int16)
        self.scene0 = scene0
        self.table_z = float(table_z)
        self.K = np.asarray(perception.K_DEFAULT, dtype=float).copy()

        # Highlight observation state
        n = len(cubes)
        self.max_sectors = np.zeros(n, dtype=int)
        self.max_voronoi = np.zeros(n, dtype=int)
        self.hl_frames = 0
        self.best_hl_px = 0
        self.best_hl_rgb = None
        self.best_hl_step = -1
        self.hl_finalized = False
        self.hl_indices: list[int] = []             # indices into self.cubes to pick
        self.hl_route = "pending"

        # State machine
        # Phases: btn_approach -> btn_press -> wait_hl -> pregrasp -> grasp -> lift -> putdown -> hold_done
        self.phase = "btn_approach"
        self.target_queue: list[int] = []
        self.cur_idx: int | None = None
        self.cur_target: dict | None = None
        self.picked_ids: list[int] = []

        self._changed = True
        self._phase_step = 0
        self._plan_dispatched = False
        self._grasp_hold_streak = 0
        self._empty_close_streak = 0
        self._grasp_attempts: dict[int, int] = {}
        self._last_premise_check = -100
        self._hold_done_steps = 0

        self.fc = FailureCounter(reperceive_after=2, give_up_after=4, log=ctx.log)
        self.sheet = asr.AnswerSheet(
            max_calls=int(ctx.max_calls),
            max_seconds=180,
            timeout=90,
            cache_dir=ctx.out / "looks",
            log=ctx.log,
        )
        self.monitor = PremiseMonitor(
            [CubeStillThere(self)],
            step_limit=ctx.step_limit,
            reserve=int(ctx.opts.get("reserve_steps", 120)),
            rebuild=None,
            on_resolved=self._on_premise_resolved,
            log=ctx.log,
            trace=ctx.trace,
        )
        self._stage = self._build_stage()

    # ---- helpers
    def _non_target_bumps(self, exclude_btn: bool = False, exclude_cube_idx: int | None = None) -> list[Bump]:
        bumps = []
        if not exclude_btn:
            bumps.append(Bump("button", np.array([self.btn_xy[0], self.btn_xy[1], 0.03]),
                              np.array([0.055, 0.055, 0.055])))
        for i, c in enumerate(self.cubes):
            if i == exclude_cube_idx:
                continue
            xy = c["xy"]
            bumps.append(Bump(f"cube_{c['id']}", np.array([xy[0], xy[1], 0.025]),
                              np.array([0.036, 0.036, 0.055])))
        return bumps

    def _set_phase(self, phase: str):
        self.phase = phase
        self._phase_step = 0
        self._plan_dispatched = False
        self._grasp_hold_streak = 0
        self._empty_close_streak = 0
        self._changed = True
        self._stage = self._build_stage()

    def _build_stage(self) -> Stage:
        if self.phase == "btn_approach":
            g = np.array([self.btn_xy[0], self.btn_xy[1], APPROACH_Z])
            return Stage("btn_approach", g, [0.02, 0.02, 0.03], Workspace(g, 0.02, APPROACH_Z + 0.05),
                         self._non_target_bumps(exclude_btn=True), prompt="press the button",
                         gripper=-1.0, transit_z=TRANSIT_Z)
        if self.phase == "btn_press":
            g = np.array([self.btn_xy[0], self.btn_xy[1], BTN_PRESS_Z])
            return Stage("btn_press", g, [0.02, 0.02, 0.02], Workspace(g, 0.04, 0.20),
                         self._non_target_bumps(exclude_btn=True), prompt="press the button",
                         gripper=-1.0, transit_z=TRANSIT_Z)
        if self.phase == "wait_hl":
            g = np.array([self.btn_xy[0], self.btn_xy[1], 0.20])
            return Stage("wait_hl", g, [0.03, 0.03, 0.03], Workspace(g, 0.05, 0.28),
                         self._non_target_bumps(), prompt=self.ctx.instruction, gripper=1.0, transit_z=TRANSIT_Z)
        if self.cur_target is not None:
            c = self.cur_target
            xy = c["xy"]
            col = c["color"]
            prompt = f"pick up the {col} cube" if col in ("red", "green", "blue", "yellow", "orange", "cyan", "purple") else "pick up the cube"
            bumps = self._non_target_bumps(exclude_cube_idx=self.cur_idx)
            if self.phase == "pregrasp":
                att = self._grasp_attempts.get(self.cur_idx, 0)
                pz = PREGRASP_Z if att == 0 else 0.095
                g = np.array([xy[0], xy[1], pz])
                return Stage(f"pregrasp_{c['id']}", g, [0.015, 0.015, 0.02], Workspace(g, 0.015, pz + 0.04),
                             bumps, prompt=prompt, gripper=1.0, transit_z=TRANSIT_Z)
            if self.phase == "grasp":
                g = np.array([xy[0], xy[1], 0.022])
                return Stage(f"grasp_{c['id']}", g, [0.02, 0.02, 0.03],
                             Workspace(np.array([xy[0], xy[1], 0.05]), 0.048, 0.165, guard=0.45),
                             bumps, prompt=prompt, gripper=1.0, transit_z=TRANSIT_Z)
            if self.phase == "lift":
                g = np.array([xy[0], xy[1], LIFT_Z])
                return Stage(f"lift_{c['id']}", g, [0.02, 0.02, 0.02], Workspace(g, 0.05, LIFT_Z + 0.05),
                             bumps, prompt=prompt, gripper=-1.0, transit_z=TRANSIT_Z)
            if self.phase == "putdown":
                g = np.array([xy[0], xy[1], PUTDOWN_Z])
                return Stage(f"putdown_{c['id']}", g, [0.02, 0.02, 0.02], Workspace(g, 0.05, 0.22),
                             bumps, prompt=prompt, gripper=-1.0, transit_z=TRANSIT_Z)
        g = np.array([self.btn_xy[0], self.btn_xy[1], LIFT_Z])
        return Stage("hold_done", g, [0.03, 0.03, 0.03], Workspace(g, 0.10, 0.30), [],
                     prompt=self.ctx.instruction, gripper=-1.0, transit_z=TRANSIT_Z)

    def _on_premise_resolved(self, name, r: Resolution):
        if name == "cube_still_there" and r.value is not None and self.cur_target is not None:
            self.cur_target["xy"] = np.asarray(r.value, dtype=float)
            self._stage = self._build_stage()
            self._changed = True

    def _observe_highlights(self, o):
        """Observe white circular highlight disks on the table around cubes (depth-masked to table plane)."""
        if o.step < 6 or o.step > 220 or not self.cubes:
            return
        # Sample every 2 steps during highlight window (steps 6..120), every 4 steps afterwards.
        if (o.step <= 120 and o.step % 2 != 0) or (o.step > 120 and o.step % 4 != 0):
            return
        if o.depth is None or o.rgb is None or o.extrinsic is None:
            return
        rgb = o.rgb
        diff_mean = rgb.astype(np.int16).mean(axis=-1) - self.rgb0.mean(axis=-1)
        # Fast pre-filter in RGB before back-projecting
        cand = (rgb.min(axis=-1) > 175) & ((rgb.max(axis=-1) - rgb.min(axis=-1)) < 38) & (diff_mean > 30)
        if int(cand.sum()) < 35:
            return
        pw = _backproject_world(o.depth, self.K, o.extrinsic)
        on_table = np.abs(pw[..., 2] - self.table_z) < 0.016
        white_table = cand & on_table
        n_px = int(white_table.sum())
        if n_px < 40:
            return
        self.hl_frames += 1
        if n_px > self.best_hl_px:
            self.best_hl_px = n_px
            self.best_hl_rgb = rgb.copy()
            self.best_hl_step = int(o.step)

        wxy = pw[white_table, :2]
        cxy = np.array([c["geo_xy"] for c in self.cubes], dtype=float)
        # Voronoi nearest-cube white pixel counts (within 6.0 cm)
        d = np.linalg.norm(wxy[:, None, :] - cxy[None, :, :], axis=-1)
        nearest = np.argmin(d, axis=1)
        min_d = d[np.arange(len(wxy)), nearest]
        n_sec = 16
        for j in range(len(self.cubes)):
            vpx = int(((nearest == j) & (min_d < 0.060)).sum())
            if vpx > self.max_voronoi[j]:
                self.max_voronoi[j] = vpx
            rel = wxy - cxy[j][None, :]
            rad = np.linalg.norm(rel, axis=-1)
            in_ring = (rad >= 0.020) & (rad <= 0.052)
            if in_ring.any():
                ang = np.arctan2(rel[in_ring, 1], rel[in_ring, 0])
                sec = np.floor((ang + np.pi) / (2.0 * np.pi) * n_sec).astype(int) % n_sec
                sc = int(len(np.unique(sec)))
                if sc > self.max_sectors[j]:
                    self.max_sectors[j] = sc

    def _finalize_highlights(self, o) -> list[str]:
        """Decide which cubes were highlighted; self-check and fall back to AnswerSheet only if ambiguous."""
        ev = []
        self.hl_finalized = True
        n = len(self.cubes)
        selected = [j for j in range(n)
                    if self.max_sectors[j] >= 9 or (self.max_sectors[j] >= 7 and self.max_voronoi[j] >= 65)]
        borderline = [j for j in range(n)
                      if (6 <= self.max_sectors[j] <= 9 and 35 <= self.max_voronoi[j] <= 95)]

        ok_frames = (self.hl_frames >= 2, [] if self.hl_frames >= 2 else [f"only {self.hl_frames} highlight frames"])
        ok_count = evc.count_plausible(len(selected), lo=1, hi=n, what="highlighted cubes")
        ok_margin = (len(borderline) == 0, [] if not borderline else [f"borderline cubes {borderline}"])
        check = evc.Evidence(selected, ok_frames, ok_count, ok_margin)

        if check.ok:
            self.hl_indices = selected
            self.hl_route = "evidence"
        else:
            ev.append(f"highlight evidence uncertain ({check.reasons}); consulting AnswerSheet")
            ans_idx = self._ask_vlm_highlights(o)
            if ans_idx:
                self.hl_indices = ans_idx
                self.hl_route = "model"
            elif selected:
                self.hl_indices = selected
                self.hl_route = "heuristic"
            else:
                # Mechanical fallback: pick top-scoring cube(s) by angular sectors
                best_j = int(np.argmax(self.max_sectors)) if n > 0 else 0
                self.hl_indices = [best_j] if n > 0 else []
                self.hl_route = "memory_guess"

        # Order highlighted cubes by nearest-neighbor starting from current TCP xy
        rem = list(self.hl_indices)
        ordered = []
        cur_p = o.p[:2].copy()
        while rem:
            nxt = min(rem, key=lambda j: float(np.linalg.norm(self.cubes[j]["xy"] - cur_p)))
            ordered.append(nxt)
            rem.remove(nxt)
            cur_p = self.cubes[nxt]["xy"]
        self.target_queue = ordered
        summary = [(self.cubes[j]["id"], self.cubes[j]["color"], int(self.max_sectors[j]), int(self.max_voronoi[j]))
                   for j in range(n)]
        ev.append(f"highlights finalized ({self.hl_route}): targets={[self.cubes[j]['id'] for j in ordered]} all={summary}")
        return ev

    def _ask_vlm_highlights(self, o) -> list[int]:
        """Frugal AnswerSheet fallback: only called when geometry/table-mask highlight check is uncertain."""
        if self.best_hl_rgb is None or not self.scene0.objects:
            return []
        cube_objs = [ob for ob in self.scene0.objects if any(c["id"] == ob.id for c in self.cubes)]
        if not cube_objs:
            return []
        hint = ", ".join(str(self.cubes[j]["id"]) for j in range(len(self.cubes)) if self.max_sectors[j] >= 7)
        q = ("Which numbered cube(s) have a bright white circular highlight disk on the table directly underneath them "
             "in the key frame? Return ALL highlighted cube ids.")
        keys = [(f"highlight frame step {self.best_hl_step}", self.best_hl_rgb)]
        ans = self.sheet.ask(q, candidates=cube_objs, current=o.rgb, keys=keys, hint=hint or "none",
                             blends=1, crops=1, mark_keys=True)
        if not ans.ok or not ans.ids:
            return []
        id_to_idx = {c["id"]: j for j, c in enumerate(self.cubes)}
        return [id_to_idx[i] for i in ans.ids if i in id_to_idx]

    def _relocalize_cube(self, o, idx: int) -> bool:
        """Re-localize cube `idx` from the current front RGB-D frame (if visible and unclaimed)."""
        c = self.cubes[idx]
        try:
            sc = pg.detect(pg.frame_from_obs(o, "front"))
            if _target_occluded(sc, c["xy"], self.K, o.extrinsic):
                return False
            _, det_cubes = _classify_scene(sc)
            det, new_xy = _match_unclaimed_cube(det_cubes, self.cubes, idx, max_dist=0.050)
            if det is not None and new_xy is not None:
                c["xy"] = new_xy
                c["geo_xy"] = np.asarray(det.xy, dtype=float)
                return True
        except Exception:
            pass
        return False

    def _start_next_cube(self, o) -> list[str]:
        if not self.target_queue:
            self.cur_idx = None
            self.cur_target = None
            self._set_phase("hold_done")
            return ["all highlighted cubes picked -> hold_done"]
        self.cur_idx = self.target_queue.pop(0)
        self.cur_target = self.cubes[self.cur_idx]
        self._relocalize_cube(o, self.cur_idx)
        self._set_phase("pregrasp")
        return [f"next target cube id={self.cur_target['id']} ({self.cur_target['color']}) xy={self.cur_target['xy'].round(3).tolist()}"]

    # ---- runtime interface
    def stage(self) -> Stage:
        return self._stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def forced_plan(self, o):
        if self._plan_dispatched:
            return None
        if self.phase == "btn_approach":
            self._plan_dispatched = True
            goal = np.array([self.btn_xy[0], self.btn_xy[1], APPROACH_Z])
            pts, grips = _detour_plan(self._stage, o.p, goal, gripper=-1.0, step=0.013)
            return {"name": "channel: approach button", "points": pts, "grippers": grips}

        if self.phase == "btn_press":
            self._plan_dispatched = True
            bx, by = float(self.btn_xy[0]), float(self.btn_xy[1])
            p_top = np.array([bx, by, APPROACH_Z])
            p_dn = np.array([bx, by, BTN_PRESS_Z])
            p_up = np.array([bx, by, 0.165])
            pts = []
            grips = []
            # Align over button if needed, then press straight down closed
            if np.linalg.norm(o.p[:2] - self.btn_xy) > 0.012:
                seg = _interp_segment(o.p, p_top, step=0.012)
                pts.extend(seg); grips.extend([-1.0] * len(seg))
                cur = p_top
            else:
                cur = o.p.copy()
            seg_dn = _interp_segment(cur, p_dn, step=0.010)
            pts.extend(seg_dn); grips.extend([-1.0] * len(seg_dn))
            # Hold pressed
            pts.extend([p_dn.copy()] * 6); grips.extend([-1.0] * 6)
            # Retract straight up closed, then open
            seg_up = _interp_segment(p_dn, p_up, step=0.013)
            pts.extend(seg_up); grips.extend([-1.0] * len(seg_up))
            pts.extend([p_up.copy()] * 4); grips.extend([1.0] * 4)
            return {"name": "contact: press button", "points": pts, "grippers": grips}

        if self.phase == "wait_hl":
            self._plan_dispatched = True
            p_hold = np.array([o.p[0], o.p[1], max(float(o.p[2]), 0.18)])
            return {"name": "channel: observe highlights", "points": [p_hold] * 10, "grippers": [1.0] * 10}

        if self.phase == "pregrasp" and self.cur_target is not None:
            self._plan_dispatched = True
            att = self._grasp_attempts.get(self.cur_idx, 0)
            pz = PREGRASP_Z if att == 0 else 0.095
            goal = np.array([self.cur_target["xy"][0], self.cur_target["xy"][1], pz])
            pts, grips = _detour_plan(self._stage, o.p, goal, gripper=1.0, step=0.013)
            # If attempt >= 2, perform deterministic top-grasp directly from pregrasp
            if att >= 2:
                cx, cy = float(self.cur_target["xy"][0]), float(self.cur_target["xy"][1])
                p_grasp = np.array([cx, cy, 0.018])
                seg_dn = _interp_segment(pts[-1], p_grasp, step=0.009)
                pts.extend(seg_dn); grips.extend([1.0] * len(seg_dn))
                pts.extend([p_grasp.copy()] * 10); grips.extend([-1.0] * 10)
                return {"name": "contact: fallback top grasp", "points": pts, "grippers": grips}
            return {"name": "channel: pregrasp cube", "points": pts, "grippers": grips}

        if self.phase == "lift":
            self._plan_dispatched = True
            p_up = np.array([float(o.p[0]), float(o.p[1]), LIFT_Z])
            seg = _interp_segment(o.p, p_up, step=0.011)
            pts = seg + [p_up.copy()] * 6
            grips = [-1.0] * len(pts)
            return {"name": "channel: lift cube", "points": pts, "grippers": grips}

        if self.phase == "putdown" and self.cur_target is not None:
            self._plan_dispatched = True
            cx, cy = float(self.cur_target["xy"][0]), float(self.cur_target["xy"][1])
            p_dn = np.array([cx, cy, PUTDOWN_Z])
            p_up = np.array([cx, cy, 0.18])
            seg_dn = _interp_segment(o.p, p_dn, step=0.012)
            seg_up = _interp_segment(p_dn, p_up, step=0.014)
            pts = seg_dn + [p_dn.copy()] * 6 + seg_up
            grips = [-1.0] * len(seg_dn) + [1.0] * (6 + len(seg_up))
            return {"name": "channel: putdown cube", "points": pts, "grippers": grips}

        if self.phase == "hold_done":
            self._plan_dispatched = True
            p_hold = np.array([float(o.p[0]), float(o.p[1]), max(float(o.p[2]), LIFT_Z)])
            return {"name": "channel: hold final cube", "points": [p_hold] * 10, "grippers": [-1.0] * 10}

        return None

    def update(self, o) -> list[str]:
        ev = []
        self._phase_step += 1
        self._observe_highlights(o)
        self.monitor.update(o, o.step)

        if self.phase == "btn_approach":
            if np.linalg.norm(o.p - self._stage.goal) < 0.025 or self._phase_step >= 80:
                self._set_phase("btn_press")
                ev.append("btn_approach done -> btn_press")

        elif self.phase == "btn_press":
            # Wait until press-and-retract completes (open gripper and lifted above 0.14 after pressing)
            if self._phase_step >= 20 and o.p[2] > 0.14 and o.cmd_gripper > 0:
                if self.hl_frames >= 2 or o.step >= 110:
                    ev.extend(self._finalize_highlights(o))
                    ev.extend(self._start_next_cube(o))
                else:
                    self._set_phase("wait_hl")
                    ev.append("btn_press done -> wait_hl")

        elif self.phase == "wait_hl":
            if self.hl_frames >= 2 or o.step >= 115 or self._phase_step >= 40:
                ev.extend(self._finalize_highlights(o))
                ev.extend(self._start_next_cube(o))

        elif self.phase == "pregrasp":
            att = self._grasp_attempts.get(self.cur_idx, 0)
            if att >= 2:
                # Fallback top-grasp ran inside pregrasp plan; transition to lift once closed
                if self._phase_step >= 12 and o.cmd_gripper < 0 and o.p[2] < 0.045:
                    self._set_phase("lift")
                    ev.append(f"fallback grasp closed (f={o.finger:.4f}) -> lift")
                elif self._phase_step >= 90:
                    self._set_phase("lift")
                    ev.append("fallback grasp timeout -> lift")
            else:
                if np.linalg.norm(o.p - self._stage.goal) < 0.025 or self._phase_step >= 70:
                    self._set_phase("grasp")
                    ev.append(f"pregrasp done -> grasp (pi0.5, attempt {att})")

        elif self.phase == "grasp":
            holding = (o.cmd_gripper < 0) and (HOLD_MIN_FINGER < o.finger < HOLD_MAX_FINGER)
            if holding and o.p[2] < 0.12:
                self._grasp_hold_streak += 1
            else:
                self._grasp_hold_streak = 0

            empty_close = (o.cmd_gripper < 0) and (o.finger < EMPTY_MAX_FINGER)
            if empty_close:
                self._empty_close_streak += 1
            else:
                self._empty_close_streak = 0

            if self._grasp_hold_streak >= 2 or (holding and o.p[2] >= 0.09):
                self._set_phase("lift")
                ev.append(f"grasp confirmed (f={o.finger:.4f}, z={o.p[2]:.3f}) -> lift")
            elif self._empty_close_streak >= 8 or self._phase_step >= 65:
                why = "closed empty" if self._empty_close_streak >= 8 else "grasp timeout"
                act = self.fc.fail(f"cube_{self.cur_target['id']}", approach=f"att_{self._grasp_attempts.get(self.cur_idx, 0)}", why=why)
                self._grasp_attempts[self.cur_idx] = self._grasp_attempts.get(self.cur_idx, 0) + 1
                self._relocalize_cube(o, self.cur_idx)
                if act == "give_up":
                    ev.append(f"cube {self.cur_target['id']} give_up ({why}) -> skipping")
                    ev.extend(self._start_next_cube(o))
                else:
                    self._set_phase("pregrasp")
                    ev.append(f"grasp retry ({why}, att={self._grasp_attempts[self.cur_idx]}) -> pregrasp")

        elif self.phase == "lift":
            if self._phase_step >= 12 and o.p[2] >= 0.145:
                still_holding = HOLD_MIN_FINGER < o.finger < HOLD_MAX_FINGER
                if not still_holding:
                    act = self.fc.fail(f"cube_{self.cur_target['id']}", approach="lift", why=f"slipped f={o.finger:.4f}")
                    self._grasp_attempts[self.cur_idx] = self._grasp_attempts.get(self.cur_idx, 0) + 1
                    self._relocalize_cube(o, self.cur_idx)
                    if act == "give_up":
                        ev.append(f"cube {self.cur_target['id']} slipped & give_up -> next")
                        ev.extend(self._start_next_cube(o))
                    else:
                        self._set_phase("pregrasp")
                        ev.append(f"cube {self.cur_target['id']} slipped (f={o.finger:.4f}) -> retry pregrasp")
                else:
                    self.picked_ids.append(self.cur_target["id"])
                    if self.target_queue:
                        self._set_phase("putdown")
                        ev.append(f"cube {self.cur_target['id']} lifted (f={o.finger:.4f}) -> putdown")
                    else:
                        self._set_phase("hold_done")
                        ev.append(f"last cube {self.cur_target['id']} lifted (f={o.finger:.4f}) -> hold_done")

        elif self.phase == "putdown":
            if self._phase_step >= 20 and o.p[2] >= 0.15 and o.cmd_gripper > 0:
                ev.append(f"putdown cube {self.cur_target['id']} done")
                ev.extend(self._start_next_cube(o))

        elif self.phase == "hold_done":
            self._hold_done_steps += 1
            if self._hold_done_steps % 10 == 0:
                self._plan_dispatched = False

        return ev

    def ledger(self) -> dict:
        return {
            "stage": self._stage.name,
            "phase": self.phase,
            "button_xy": self.btn_xy.round(4).tolist(),
            "n_cubes": len(self.cubes),
            "hl_frames": self.hl_frames,
            "hl_route": self.hl_route,
            "highlighted_ids": [self.cubes[j]["id"] for j in self.hl_indices],
            "picked_ids": list(self.picked_ids),
            "vlm_stats": self.sheet.stats(),
            "retries": self.fc.summary(),
            "premises": self.monitor.ledger(),
        }


def build_plus(ctx):
    """Build PickHighlightField from t=0 front RGB-D using geometry-first perception (0 VLM calls)."""
    obs0 = ctx.episode.obs
    fr0 = pg.frame_from_obs(obs0, "front")
    scene0 = pg.detect(fr0)
    btn, cube_objs = _classify_scene(scene0)
    if btn is None or not cube_objs:
        raise RuntimeError(f"PickHighlight build_plus failed: btn={btn is not None}, n_cubes={len(cube_objs)}")

    btn_xy = np.asarray(btn.xy, dtype=float) + BTN_OFFSET
    cubes = []
    for ob in cube_objs:
        gxy = np.asarray(ob.xy, dtype=float)
        cubes.append({
            "id": int(ob.id),
            "geo_xy": gxy,
            "xy": gxy + CUBE_OFFSET,
            "color": str(ob.colour.get("name", "unknown")),
            "area": float(ob.area),
            "top": float(ob.top),
        })
    table_z = float(scene0.plane[2]) if scene0.plane is not None else 0.0
    ctx.log(f"PickHighlight build_plus: btn={btn_xy.round(3).tolist()} n_cubes={len(cubes)} "
            f"cubes={[(c['id'], c['color'], c['xy'].round(3).tolist()) for c in cubes]}")
    return PickHighlightField(ctx, btn_xy, cubes, obs0.rgb.copy(), scene0, table_z)
