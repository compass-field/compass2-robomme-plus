"""Compass2 Tier-2 task field for RoboMME MoveCube (geometry-first + frugal VLM).

MoveCube conditioning video shows one of three manners to move the red cube onto the purple target:
  - "pick":  grasp the red cube, lift it, place it on the target, and release/retreat.
  - "push":  close the gripper empty and push the red cube directly along the table onto the target.
  - "stick": grasp the wooden stick near its -x end, align it perpendicular to the push vector, and
             sweep the red cube onto the target with the stick.

Perception is geometry-first + color-first on front RGB-D. Conditioning-video manner classification
uses the recorded gripper opening and closed-gripper z height from demo.npz (0 VLM calls when
unambiguous), with AnswerSheet fallback only when evidence self-checks fail.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

import perception
from field import Bump, Stage, Workspace
from tasks.answer_sheet import AnswerSheet
from tasks.evidence_check import all_ok, count_plausible
from tasks.plus_retry import FailureCounter
from tasks.premises import BROKEN, OK, UNKNOWN, Check, Premise, PremiseMonitor
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="MoveCube",
    build_plus="tasks.mc_plus:build_plus",
    robot="gripper",
    skill=None,
    opts={"max_model_calls": 4},
)

# Geometry & motion constants (metres / radians)
CUBE_Z_LO, CUBE_Z_HI = 0.025, 0.058
STICK_Z_LO, STICK_Z_HI = 0.011, 0.031
TARGET_Z_LO, TARGET_Z_HI = 0.002, 0.016

STICK_GRASP_OFFSET = -0.065       # grasp 6.5 cm from stick centre toward -axis end
STICK_PUSH_OFFSET = 0.110         # contact point along +axis from TCP during push
ROT_STEP_RAD = math.radians(2.0)  # matches runtime.ROT_STEP


# ---------------------------------------------------------------------------
# Quaternion & angle helpers
# ---------------------------------------------------------------------------
def _q_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=float)


def yaw_quat(base_quat: np.ndarray, yaw: float) -> np.ndarray:
    """Rotate top-down base_quat around world Z by `yaw` radians."""
    qz = np.array([math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)], dtype=float)
    q = _q_mul(qz, np.asarray(base_quat, dtype=float))
    n = np.linalg.norm(q)
    return q / n if n > 1e-12 else np.asarray(base_quat, dtype=float)


def wrap_pi(a: float) -> float:
    return float((a + math.pi) % (2.0 * math.pi) - math.pi)


def fold_half_pi(a: float) -> float:
    """Fold angle into [-pi/2, pi/2] (180-degree symmetric tool)."""
    a = wrap_pi(a)
    if a > 0.5 * math.pi:
        a -= math.pi
    elif a < -0.5 * math.pi:
        a += math.pi
    return float(a)


def _interp_segment(p0: np.ndarray, p1: np.ndarray, step_m: float, min_steps: int = 1) -> list[np.ndarray]:
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    dist = float(np.linalg.norm(p1 - p0))
    n = max(int(math.ceil(dist / max(step_m, 1e-4))), int(min_steps))
    ts = np.linspace(1.0 / n, 1.0, n)
    return [p0 + t * (p1 - p0) for t in ts]


def _choose_stick_push_yaw(cube_xy: np.ndarray, target_xy: np.ndarray, u: np.ndarray) -> float:
    """Pick stick yaw perpendicular to push vector `u` so TCP stays well inside reachable workspace."""
    ang_u = math.atan2(float(u[1]), float(u[0]))
    cands = [wrap_pi(ang_u + 0.5 * math.pi), wrap_pi(ang_u - 0.5 * math.pi)]

    def score(yaw: float) -> float:
        s_dir = np.array([math.cos(yaw), math.sin(yaw)], dtype=float)
        c_start = cube_xy - 0.075 * u
        c_end = target_xy - 0.028 * u
        t0 = c_start - STICK_PUSH_OFFSET * s_dir
        t1 = c_end - STICK_PUSH_OFFSET * s_dir
        # Prefer yaw close to 0 (less wrist rotation) and TCP well inside [-0.28, 0.24] x [-0.28, 0.28]
        pen = 0.0
        for t in (t0, t1):
            if t[0] < -0.28:
                pen += 20.0 * (-0.28 - t[0])
            if t[0] > 0.24:
                pen += 20.0 * (t[0] - 0.24)
            if abs(t[1]) > 0.28:
                pen += 20.0 * (abs(t[1]) - 0.28)
        return pen + abs(yaw)

    return min(cands, key=score)


# ---------------------------------------------------------------------------
# Perception (geometry-first + color-first on front RGB-D)
# ---------------------------------------------------------------------------
def detect_cube(rgb: np.ndarray, depth: np.ndarray, extrinsic: np.ndarray) -> Optional[dict]:
    """Detect the red cube's top-surface centre in world coordinates."""
    if rgb is None or depth is None:
        return None
    xyz = perception.backproject(depth, extrinsic)
    r = rgb[..., 0].astype(np.float32)
    g = rgb[..., 1].astype(np.float32)
    b = rgb[..., 2].astype(np.float32)
    ws = (
        (depth > 0)
        & (xyz[..., 0] > -0.35) & (xyz[..., 0] < 0.35)
        & (np.abs(xyz[..., 1]) < 0.35)
        & (xyz[..., 2] > CUBE_Z_LO) & (xyz[..., 2] < CUBE_Z_HI)
    )
    red = ws & (r > 95.0) & ((r - g) > 70.0) & ((r - b) > 70.0)
    pts = xyz[red]
    if len(pts) < 12:
        return None
    z_top = float(np.percentile(pts[:, 2], 92))
    top_pts = pts[pts[:, 2] >= z_top - 0.007]
    if len(top_pts) < 6:
        top_pts = pts
    xy = np.median(top_pts[:, :2], axis=0)
    return {"xy": xy.astype(float), "top_z": z_top, "n": int(len(pts))}


def detect_target(rgb: np.ndarray, depth: np.ndarray, extrinsic: np.ndarray) -> Optional[dict]:
    """Detect the purple/white bullseye target on the table."""
    if rgb is None or depth is None:
        return None
    xyz = perception.backproject(depth, extrinsic)
    r = rgb[..., 0].astype(np.float32)
    g = rgb[..., 1].astype(np.float32)
    b = rgb[..., 2].astype(np.float32)
    ws = (
        (depth > 0)
        & (xyz[..., 0] > -0.35) & (xyz[..., 0] < 0.35)
        & (np.abs(xyz[..., 1]) < 0.35)
        & (xyz[..., 2] > TARGET_Z_LO) & (xyz[..., 2] < TARGET_Z_HI)
    )
    purp = ws & (b > 130.0) & (r > 110.0) & ((b - g) > 30.0)
    pts = xyz[purp]
    if len(pts) >= 20:
        xy = np.median(pts[:, :2], axis=0)
        return {"xy": xy.astype(float), "top_z": float(np.median(pts[:, 2])), "n": int(len(pts))}
    # Fallback to perception.detect_regions
    for reg in perception.detect_regions(rgb, depth, extrinsic):
        if reg.colour == "purple" or reg.top_z < 0.015:
            return {"xy": np.asarray(reg.centre[:2], dtype=float), "top_z": float(reg.top_z), "n": int(reg.n_pixels)}
    return None


def detect_stick(
    rgb: np.ndarray,
    depth: np.ndarray,
    extrinsic: np.ndarray,
    cube_xy: Optional[np.ndarray] = None,
) -> Optional[dict]:
    """Detect the wooden stick's centre, principal axis, angle, length, and grasp point."""
    if rgb is None or depth is None:
        return None
    xyz = perception.backproject(depth, extrinsic)
    r = rgb[..., 0].astype(np.float32)
    g = rgb[..., 1].astype(np.float32)
    b = rgb[..., 2].astype(np.float32)
    ws = (
        (depth > 0)
        & (xyz[..., 0] > -0.35) & (xyz[..., 0] < 0.35)
        & (np.abs(xyz[..., 1]) < 0.35)
        & (xyz[..., 2] > STICK_Z_LO) & (xyz[..., 2] < STICK_Z_HI)
    )
    stick_mask = ws & ((r - g) > 25.0) & ((r - g) < 120.0) & (g > 35.0) & (b < 115.0)
    pts = xyz[stick_mask]
    if cube_xy is not None and len(pts) > 0:
        d_cube = np.linalg.norm(pts[:, :2] - np.asarray(cube_xy, dtype=float), axis=1)
        pts = pts[d_cube > 0.032]
    if len(pts) < 20:
        return None
    xy = pts[:, :2]
    c = xy.mean(axis=0)
    cov = np.cov((xy - c).T)
    vals, vecs = np.linalg.eigh(cov)
    axis = vecs[:, 1]
    if axis[0] < 0.0:
        axis = -axis
    proj = (xy - c) @ axis
    lo, hi = float(np.percentile(proj, 2)), float(np.percentile(proj, 98))
    length = hi - lo
    c_mid = c + 0.5 * (lo + hi) * axis
    angle = float(math.atan2(axis[1], axis[0]))
    grasp_xy = c_mid + STICK_GRASP_OFFSET * axis
    return {
        "xy": c_mid.astype(float),
        "axis": axis.astype(float),
        "angle": angle,
        "length": float(length),
        "grasp_xy": grasp_xy.astype(float),
        "top_z": float(np.percentile(pts[:, 2], 90)),
        "n": int(len(pts)),
    }


def detect_scene(rgb: np.ndarray, depth: np.ndarray, extrinsic: np.ndarray) -> dict:
    cube = detect_cube(rgb, depth, extrinsic)
    target = detect_target(rgb, depth, extrinsic)
    stick = detect_stick(rgb, depth, extrinsic, cube_xy=None if cube is None else cube["xy"])
    return {"cube": cube, "target": target, "stick": stick}


# ---------------------------------------------------------------------------
# Conditioning-video manner classifier (0 VLM calls when clean; AnswerSheet fallback)
# ---------------------------------------------------------------------------
def classify_manner_from_demo(demo_npz_path, video_len: int) -> tuple[Optional[str], bool, list[str], dict]:
    """Classify the demonstrated manner ('pick' | 'push' | 'stick') from demo.npz kinematics."""
    reasons = []
    stats = {}
    try:
        data = np.load(demo_npz_path)
        n = int(video_len) if video_len and video_len > 0 else max(len(data["gripper"]) - 1, 0)
        if n < 5:
            return None, False, [f"video too short: {n} frames"], stats
        fin = np.asarray(data["gripper"][:n, 0], dtype=float)
        eef = np.asarray(data["eef"][:n, :3], dtype=float)
        valid_f = np.isfinite(fin)
        valid_e = np.all(np.isfinite(eef), axis=1)
        if valid_f.sum() < 5 or valid_e.sum() < 5:
            return None, False, ["missing gripper or eef in demo.npz"], stats

        closed = valid_f & (fin < 0.028)
        if closed.sum() < 3:
            return None, False, [f"too few closed-gripper frames ({int(closed.sum())})"], stats

        f_closed = fin[closed]
        f_p15 = float(np.percentile(f_closed, 15))
        f_min = float(np.min(f_closed))
        z_closed_max = float(np.max(eef[closed & valid_e, 2])) if (closed & valid_e).any() else 0.0
        stats = {"f_min": round(f_min, 4), "f_p15": round(f_p15, 4), "z_closed_max": round(z_closed_max, 4),
                 "n_closed": int(closed.sum())}

        if f_p15 < 0.0045:
            mode = "push"
            if z_closed_max > 0.08:
                reasons.append(f"push finger ({f_p15:.4f}) but high z_closed_max ({z_closed_max:.3f})")
        elif f_p15 < 0.014:
            mode = "stick"
            if z_closed_max < 0.08:
                reasons.append(f"stick finger ({f_p15:.4f}) but low z_closed_max ({z_closed_max:.3f})")
        elif f_p15 < 0.026:
            mode = "pick"
            if z_closed_max < 0.08:
                reasons.append(f"pick finger ({f_p15:.4f}) but low z_closed_max ({z_closed_max:.3f})")
        else:
            return None, False, [f"ambiguous f_p15={f_p15:.4f}"], stats

        return mode, (len(reasons) == 0), reasons, stats
    except Exception as exc:  # noqa: BLE001
        return None, False, [f"demo.npz parse error: {exc!r}"], stats


def classify_manner(ctx) -> tuple[str, dict]:
    """Classify manner with 0 VLM calls when demo kinematics pass self-check; AnswerSheet otherwise."""
    mode, ok, reasons, stats = classify_manner_from_demo(ctx.dump / "demo.npz", ctx.video_len)
    if ok and mode is not None:
        ctx.log(f"mc_plus: manner={mode} from demo.npz (0 VLM calls, {stats})")
        return mode, {"source": "demo_kinematics", "stats": stats, "reasons": []}

    ctx.log(f"mc_plus: demo kinematics uncertain ({reasons}, {stats}); trying AnswerSheet fallback")
    try:
        from PIL import Image
        sheet = AnswerSheet(ctx.out, ctx.calls, log=ctx.log, max_calls=ctx.max_calls)
        demo_sheet_path = ctx.dump / "demo_sheet.png"
        img = np.asarray(Image.open(demo_sheet_path)) if demo_sheet_path.exists() else ctx.reset["rgb"]
        cands = [
            {"id": 1, "name": "pick", "note": "robot grasps the red cube, lifts it, and places it on the purple target"},
            {"id": 2, "name": "push", "note": "robot closes gripper empty and pushes the red cube along the table"},
            {"id": 3, "name": "stick", "note": "robot picks up the wooden stick and uses the stick to push the red cube"},
        ]
        ans = sheet.ask(
            "In this demonstration video, how does the robot move the red cube to the purple target? "
            "Answer 1 for pick-and-place, 2 for direct gripper push, or 3 for using the wooden stick.",
            cands,
            img,
            n_answers=1,
            tag="manner",
        )
        if ans.ok and ans.ids:
            m = {1: "pick", 2: "push", 3: "stick"}.get(ans.ids[0])
            if m:
                ctx.log(f"mc_plus: manner={m} from AnswerSheet")
                return m, {"source": "answer_sheet", "stats": stats, "reasons": reasons}
    except Exception as exc:  # noqa: BLE001
        reasons.append(f"AnswerSheet failed: {exc!r}")

    fallback = mode or "pick"
    ctx.log(f"mc_plus: falling back to manner={fallback}")
    return fallback, {"source": "fallback", "stats": stats, "reasons": reasons}


# ---------------------------------------------------------------------------
# Premise: cube visible when arm is clear
# ---------------------------------------------------------------------------
class CubeTrackedPremise(Premise):
    name = "cube_tracked"
    cost = 0
    stale_after = 60

    def __init__(self, field_ref):
        self.field_ref = field_ref

    def check(self, o, step: int) -> Check:
        # While carrying the cube or low over the table, arm occludes the cube -> UNKNOWN, not BROKEN.
        if o.p[2] < 0.12 or self.field_ref.holding_cube:
            return Check(UNKNOWN, "arm low or holding cube")
        c = detect_cube(o.rgb, o.depth, o.extrinsic)
        if c is None:
            return Check(UNKNOWN, "cube temporarily occluded")
        self.field_ref.last_seen_cube = c["xy"]
        return Check(OK)


# ---------------------------------------------------------------------------
# Main Task Field
# ---------------------------------------------------------------------------
class MoveCubeField:
    def __init__(self, ctx, manner: str, scene: dict, manner_info: dict):
        self.ctx = ctx
        self.log = ctx.log
        self.manner = manner
        self.manner_info = manner_info
        self.base_home_quat = ctx.episode.home_quat.copy()
        self.cur_yaw = 0.0

        self.cube_xy = scene["cube"]["xy"].copy()
        self.target_xy = scene["target"]["xy"].copy()
        self.stick = scene["stick"]
        self.last_seen_cube = self.cube_xy.copy()

        self.holding_cube = False
        self.holding_stick = False
        self.retries = FailureCounter(reperceive_after=2, give_up_after=6, log=ctx.log)
        self.monitor = PremiseMonitor(
            [CubeTrackedPremise(self)],
            step_limit=ctx.step_limit,
            reserve=120,
            quiet=10,
            quiet_max=50,
            max_rebuilds=0,
            log=ctx.log,
            trace=ctx.trace,
        )

        # Stage machine state
        self._changed = True
        self._pending_plan = None
        self._plan_dispatched = False
        self._plan_end_step = -1
        self.stage_enter_step = 0
        self.grasp_confirm_steps = 0
        self.empty_close_steps = 0
        self.push_attempts = 0
        self.pick_attempts = 0
        self.stick_grasp_attempts = 0
        self.stick_push_attempts = 0
        self.used_field_grasp = False

        if manner == "pick":
            self.phase = "pick_approach"
        elif manner == "push":
            self.phase = "push_approach"
        else:
            self.phase = "stick_grasp"

        self._cur_stage = self._build_stage()
        self.log(
            f"mc_plus init: manner={manner} cube={self.cube_xy.round(3).tolist()} "
            f"target={self.target_xy.round(3).tolist()} "
            f"stick={None if self.stick is None else self.stick['xy'].round(3).tolist()}"
        )

    # ---- orientation helper
    def _set_yaw(self, yaw: float) -> int:
        """Update episode.home_quat to world yaw and return steps needed for slew."""
        dyaw = abs(wrap_pi(yaw - self.cur_yaw))
        self.cur_yaw = float(yaw)
        self.ctx.episode.home_quat = yaw_quat(self.base_home_quat, self.cur_yaw)
        return int(math.ceil(dyaw / ROT_STEP_RAD)) + 4

    def _stick_bump(self) -> list[Bump]:
        if self.stick is None or self.holding_stick:
            return []
        c = np.array([self.stick["xy"][0], self.stick["xy"][1], 0.015], dtype=float)
        return [Bump("stick", c, np.array([0.055, 0.055, 0.045], dtype=float), weight=1.0)]

    def _build_stage(self) -> Stage:
        if self.manner == "pick":
            if self.phase == "pick_approach":
                g = np.array([self.cube_xy[0], self.cube_xy[1], 0.135], dtype=float)
                return Stage(
                    "pick_approach",
                    g,
                    [0.018, 0.018, 0.025],
                    Workspace(g, 0.030, 0.165),
                    self._stick_bump(),
                    prompt="pick up the red cube",
                    gripper=1.0,
                    transit_z=0.18,
                )
            if self.phase == "pick_grasp":
                g = np.array([self.cube_xy[0], self.cube_xy[1], 0.020], dtype=float)
                return Stage(
                    "pick_grasp",
                    g,
                    [0.015, 0.015, 0.020],
                    Workspace(np.array([self.cube_xy[0], self.cube_xy[1], 0.05]), 0.060, 0.165, guard=0.25),
                    self._stick_bump(),
                    prompt="pick up the red cube",
                    gripper=1.0,
                    transit_z=0.18,
                )
            g = np.array([self.target_xy[0], self.target_xy[1], 0.15], dtype=float)
            return Stage(
                self.phase,
                g,
                [0.02, 0.02, 0.03],
                Workspace(g, 0.03, 0.25),
                [],
                prompt="place the red cube on the target",
                gripper=-1.0 if self.holding_cube else 1.0,
                transit_z=0.18,
            )

        # push / stick stages are driven by channel-potential forced_plan primitives
        g = np.array([self.target_xy[0], self.target_xy[1], 0.15], dtype=float)
        return Stage(
            self.phase,
            g,
            [0.02, 0.02, 0.03],
            Workspace(g, 0.03, 0.30),
            [],
            prompt=self.ctx.instruction,
            gripper=-1.0 if (self.manner == "push" or self.holding_stick) else 1.0,
            transit_z=0.20,
        )

    def _enter(self, phase: str, step: int) -> None:
        self.phase = phase
        self.stage_enter_step = step
        self._plan_dispatched = False
        self._plan_end_step = -1
        self.grasp_confirm_steps = 0
        self.empty_close_steps = 0
        self._cur_stage = self._build_stage()
        self._changed = True

    def _dispatch(self, o, name: str, pts: list, grips: list) -> dict:
        self._plan_dispatched = True
        self._plan_end_step = o.step + len(pts)
        return {"name": name, "points": pts, "grippers": grips}

    def _refresh_cube(self, o) -> bool:
        c = detect_cube(o.rgb, o.depth, o.extrinsic)
        if c is not None:
            self.cube_xy = c["xy"].copy()
            self.last_seen_cube = self.cube_xy.copy()
            return True
        return False

    # ---- runtime interface
    def stage(self) -> Stage:
        return self._cur_stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def forced_plan(self, o):
        # Hold quietly if done (so policy cannot disturb a placed cube during settle steps)
        if self.phase.endswith("_done"):
            return {"name": "hold done", "points": [o.p.copy()] * 10, "grippers": [1.0] * 10}

        # ---------------- PICK ----------------
        if self.manner == "pick":
            if self.phase == "pick_field_grasp" and not self._plan_dispatched:
                self._set_yaw(0.0)
                p0 = o.p.copy()
                above = np.array([self.cube_xy[0], self.cube_xy[1], max(0.12, p0[2])], dtype=float)
                grasp = np.array([self.cube_xy[0], self.cube_xy[1], 0.018], dtype=float)
                pts, grips = [], []
                for p in _interp_segment(p0, above, 0.008, min_steps=6):
                    pts.append(p); grips.append(1.0)
                for p in _interp_segment(above, grasp, 0.006, min_steps=12):
                    pts.append(p); grips.append(1.0)
                for _ in range(14):
                    pts.append(grasp.copy()); grips.append(-1.0)
                return self._dispatch(o, "contact: grasp red cube", pts, grips)

            if self.phase == "pick_carry" and not self._plan_dispatched:
                self._set_yaw(0.0)
                p0 = o.p.copy()
                lift = np.array([p0[0], p0[1], 0.155], dtype=float)
                over = np.array([self.target_xy[0], self.target_xy[1], 0.155], dtype=float)
                place = np.array([self.target_xy[0], self.target_xy[1], 0.018], dtype=float)
                pts, grips = [], []
                for p in _interp_segment(p0, lift, 0.008, min_steps=10):
                    pts.append(p); grips.append(-1.0)
                for p in _interp_segment(lift, over, 0.008, min_steps=10):
                    pts.append(p); grips.append(-1.0)
                for p in _interp_segment(over, place, 0.006, min_steps=14):
                    pts.append(p); grips.append(-1.0)
                return self._dispatch(o, "carry cube to target", pts, grips)

            if self.phase == "pick_release" and not self._plan_dispatched:
                p0 = o.p.copy()
                retreat = np.array([p0[0], p0[1], 0.160], dtype=float)
                pts, grips = [], []
                for _ in range(12):
                    pts.append(p0.copy()); grips.append(1.0)
                for p in _interp_segment(p0, retreat, 0.008, min_steps=12):
                    pts.append(p); grips.append(1.0)
                return self._dispatch(o, "release cube and retreat", pts, grips)

            return None

        # ---------------- PUSH ----------------
        if self.manner == "push":
            if self.phase == "push_approach" and not self._plan_dispatched:
                self._refresh_cube(o)
                vec = self.target_xy - self.cube_xy
                dist = float(np.linalg.norm(vec))
                if dist < 0.016:
                    return self._dispatch(o, "push hold open", [o.p.copy()] * 8, [1.0] * 8)
                u = vec / dist
                yaw = fold_half_pi(math.atan2(float(u[1]), float(u[0])))
                n_rot = self._set_yaw(yaw)

                behind_dist = 0.062 if self.push_attempts == 0 else 0.055
                p_beh_hi = np.array([self.cube_xy[0] - behind_dist * u[0],
                                     self.cube_xy[1] - behind_dist * u[1], 0.140], dtype=float)
                p_beh_lo = np.array([p_beh_hi[0], p_beh_hi[1], 0.020], dtype=float)
                p_end = np.array([self.target_xy[0] - 0.018 * u[0],
                                  self.target_xy[1] - 0.018 * u[1], 0.020], dtype=float)

                p0 = o.p.copy()
                p_lift = np.array([p0[0], p0[1], max(0.140, p0[2])], dtype=float)
                pts, grips = [], []
                if p0[2] < 0.12:
                    for p in _interp_segment(p0, p_lift, 0.010, min_steps=8):
                        pts.append(p); grips.append(-1.0)
                    p_cur = p_lift
                else:
                    p_cur = p0
                for p in _interp_segment(p_cur, p_beh_hi, 0.008, min_steps=max(12, n_rot)):
                    pts.append(p); grips.append(-1.0)
                for _ in range(6):
                    pts.append(p_beh_hi.copy()); grips.append(-1.0)
                for p in _interp_segment(p_beh_hi, p_beh_lo, 0.007, min_steps=14):
                    pts.append(p); grips.append(-1.0)
                for p in _interp_segment(p_beh_lo, p_end, 0.004, min_steps=14):
                    pts.append(p); grips.append(-1.0)
                for _ in range(10):
                    pts.append(p_end.copy()); grips.append(1.0)
                return self._dispatch(o, "contact: push cube to target", pts, grips)

            if self.phase == "push_retreat" and not self._plan_dispatched:
                p0 = o.p.copy()
                p_hi = np.array([p0[0], p0[1], 0.160], dtype=float)
                pts, grips = [], []
                for p in _interp_segment(p0, p_hi, 0.010, min_steps=12):
                    pts.append(p); grips.append(1.0)
                return self._dispatch(o, "push retreat to verify", pts, grips)

            return None

        # ---------------- STICK ----------------
        if self.manner == "stick":
            if self.phase == "stick_grasp" and not self._plan_dispatched:
                if self.stick is None:
                    self.stick = detect_stick(o.rgb, o.depth, o.extrinsic, cube_xy=self.cube_xy)
                if self.stick is None:
                    return None
                n_rot = self._set_yaw(self.stick["angle"])
                gxy = self.stick["grasp_xy"]
                p0 = o.p.copy()
                p_lift = np.array([p0[0], p0[1], max(0.180, p0[2])], dtype=float)
                p_above = np.array([gxy[0], gxy[1], 0.150], dtype=float)
                p_grasp = np.array([gxy[0], gxy[1], 0.012], dtype=float)
                p_up = np.array([gxy[0], gxy[1], 0.200], dtype=float)
                pts, grips = [], []
                if p0[2] < 0.14:
                    for p in _interp_segment(p0, p_lift, 0.010, min_steps=8):
                        pts.append(p); grips.append(1.0)
                    p_cur = p_lift
                else:
                    p_cur = p0
                for p in _interp_segment(p_cur, p_above, 0.008, min_steps=max(14, n_rot)):
                    pts.append(p); grips.append(1.0)
                for p in _interp_segment(p_above, p_grasp, 0.006, min_steps=18):
                    pts.append(p); grips.append(1.0)
                for _ in range(16):
                    pts.append(p_grasp.copy()); grips.append(-1.0)
                for p in _interp_segment(p_grasp, p_up, 0.008, min_steps=18):
                    pts.append(p); grips.append(-1.0)
                return self._dispatch(o, "contact: grasp stick", pts, grips)

            if self.phase == "stick_push" and not self._plan_dispatched:
                self._refresh_cube(o)
                vec = self.target_xy - self.cube_xy
                dist = float(np.linalg.norm(vec))
                if dist < 0.018:
                    return self._dispatch(o, "stick already on target", [o.p.copy()] * 6, [-1.0] * 6)
                u = vec / dist
                yaw_p = _choose_stick_push_yaw(self.cube_xy, self.target_xy, u)
                n_rot = self._set_yaw(yaw_p)
                s_dir = np.array([math.cos(yaw_p), math.sin(yaw_p)], dtype=float)

                c_start = self.cube_xy - 0.075 * u
                c_end = self.target_xy - 0.028 * u
                tcp_start = c_start - STICK_PUSH_OFFSET * s_dir
                tcp_end = c_end - STICK_PUSH_OFFSET * s_dir

                p0 = o.p.copy()
                p_hi0 = np.array([p0[0], p0[1], max(0.200, p0[2])], dtype=float)
                p_hi1 = np.array([tcp_start[0], tcp_start[1], 0.200], dtype=float)
                p_lo1 = np.array([tcp_start[0], tcp_start[1], 0.020], dtype=float)
                p_lo2 = np.array([tcp_end[0], tcp_end[1], 0.020], dtype=float)

                pts, grips = [], []
                if p0[2] < 0.16:
                    for p in _interp_segment(p0, p_hi0, 0.010, min_steps=12):
                        pts.append(p); grips.append(-1.0)
                    p_cur = p_hi0
                else:
                    p_cur = p0
                for p in _interp_segment(p_cur, p_hi1, 0.008, min_steps=max(14, n_rot)):
                    pts.append(p); grips.append(-1.0)
                for p in _interp_segment(p_hi1, p_lo1, 0.007, min_steps=20):
                    pts.append(p); grips.append(-1.0)
                for p in _interp_segment(p_lo1, p_lo2, 0.004, min_steps=16):
                    pts.append(p); grips.append(-1.0)
                for _ in range(6):
                    pts.append(p_lo2.copy()); grips.append(-1.0)
                return self._dispatch(o, "contact: stick push cube", pts, grips)

            if self.phase == "stick_release" and not self._plan_dispatched:
                p0 = o.p.copy()
                p_hi = np.array([p0[0], p0[1], 0.180], dtype=float)
                pts, grips = [], []
                for _ in range(12):
                    pts.append(p0.copy()); grips.append(1.0)
                for p in _interp_segment(p0, p_hi, 0.010, min_steps=12):
                    pts.append(p); grips.append(1.0)
                return self._dispatch(o, "stick release and retreat", pts, grips)

            return None

        return None

    def update(self, o) -> list[str]:
        ev = []
        self.monitor.update(o, o.step)

        # ---------------- PICK transitions ----------------
        if self.manner == "pick":
            if self.phase == "pick_approach":
                d = float(np.linalg.norm(o.p - self._cur_stage.goal))
                if d < 0.025 or (o.step - self.stage_enter_step > 60 and np.linalg.norm(o.p[:2] - self.cube_xy) < 0.035):
                    self._refresh_cube(o)
                    self._enter("pick_grasp", o.step)
                    ev.append("pick_approach -> pick_grasp")

            elif self.phase == "pick_grasp":
                in_band = 0.011 <= o.finger <= 0.026
                if o.cmd_gripper < 0 and in_band and o.p[2] < 0.085:
                    self.grasp_confirm_steps += 1
                elif in_band and o.p[2] >= 0.085:
                    self.grasp_confirm_steps += 2
                else:
                    self.grasp_confirm_steps = 0

                if o.cmd_gripper < 0 and o.finger < 0.005:
                    self.empty_close_steps += 1
                else:
                    self.empty_close_steps = 0

                if self.grasp_confirm_steps >= 4:
                    self.holding_cube = True
                    self._enter("pick_carry", o.step)
                    ev.append(f"cube grasped by policy (finger={o.finger:.4f}) -> pick_carry")
                elif self.empty_close_steps >= 14 or (o.step - self.stage_enter_step) >= 95:
                    self.retries.fail("cube_grasp", "policy", why=f"empty={self.empty_close_steps} dt={o.step - self.stage_enter_step}")
                    self._refresh_cube(o)
                    self.used_field_grasp = True
                    self._enter("pick_field_grasp", o.step)
                    ev.append("policy grasp stalled -> pick_field_grasp")

            elif self.phase == "pick_field_grasp":
                if self._plan_dispatched and o.step >= self._plan_end_step:
                    if 0.011 <= o.finger <= 0.026:
                        self.holding_cube = True
                        self._enter("pick_carry", o.step)
                        ev.append(f"cube grasped by field (finger={o.finger:.4f}) -> pick_carry")
                    else:
                        self.pick_attempts += 1
                        self.retries.fail("cube_grasp", "field", why=f"finger={o.finger:.4f}")
                        self._refresh_cube(o)
                        self._enter("pick_approach", o.step)
                        ev.append(f"field grasp missed (finger={o.finger:.4f}) -> pick_approach")

            elif self.phase == "pick_carry":
                if o.finger < 0.005 and o.p[2] > 0.05:
                    self.holding_cube = False
                    self.pick_attempts += 1
                    self.retries.fail("cube_carry", "carry", why="dropped cube")
                    self._refresh_cube(o)
                    self._enter("pick_approach", o.step)
                    ev.append("cube dropped during carry -> pick_approach")
                elif self._plan_dispatched and o.step >= self._plan_end_step:
                    self.holding_cube = False
                    self._enter("pick_release", o.step)
                    ev.append("reached target -> pick_release")

            elif self.phase == "pick_release":
                if self._plan_dispatched and o.step >= self._plan_end_step:
                    self._refresh_cube(o)
                    err = float(np.linalg.norm(self.cube_xy - self.target_xy))
                    if err > 0.030 and self.pick_attempts < 3:
                        self.pick_attempts += 1
                        self._enter("pick_approach", o.step)
                        ev.append(f"cube err={err:.3f} -> retry pick_approach")
                    else:
                        self._enter("pick_done", o.step)
                        ev.append(f"pick complete (err={err:.3f})")

        # ---------------- PUSH transitions ----------------
        elif self.manner == "push":
            if self.phase == "push_approach":
                if self._plan_dispatched and o.step >= self._plan_end_step:
                    self.push_attempts += 1
                    self._enter("push_retreat", o.step)
                    ev.append(f"push attempt {self.push_attempts} done -> push_retreat")

            elif self.phase == "push_retreat":
                if self._plan_dispatched and o.step >= self._plan_end_step:
                    self._refresh_cube(o)
                    err = float(np.linalg.norm(self.cube_xy - self.target_xy))
                    if err > 0.018 and self.push_attempts < 5:
                        self._enter("push_approach", o.step)
                        ev.append(f"push err={err:.3f} -> retry push_approach ({self.push_attempts})")
                    else:
                        self._enter("push_done", o.step)
                        ev.append(f"push done (err={err:.3f})")

        # ---------------- STICK transitions ----------------
        elif self.manner == "stick":
            if self.phase == "stick_grasp":
                if self._plan_dispatched and o.step >= self._plan_end_step:
                    if 0.0045 <= o.finger <= 0.015:
                        self.holding_stick = True
                        self._enter("stick_push", o.step)
                        ev.append(f"stick grasped (finger={o.finger:.4f}) -> stick_push")
                    else:
                        self.stick_grasp_attempts += 1
                        self.retries.fail("stick_grasp", "field", why=f"finger={o.finger:.4f}")
                        self.stick = detect_stick(o.rgb, o.depth, o.extrinsic, cube_xy=self.cube_xy)
                        if self.stick_grasp_attempts < 4:
                            self._enter("stick_grasp", o.step)
                            ev.append(f"stick grasp missed (finger={o.finger:.4f}) -> retry stick_grasp")
                        else:
                            self._enter("stick_done", o.step)
                            ev.append("stick grasp exhausted")

            elif self.phase == "stick_push":
                if o.finger < 0.0035 and o.p[2] > 0.12:
                    self.holding_stick = False
                    self.stick = detect_stick(o.rgb, o.depth, o.extrinsic, cube_xy=self.cube_xy)
                    if self.stick_grasp_attempts < 3:
                        self.stick_grasp_attempts += 1
                        self._enter("stick_grasp", o.step)
                        ev.append("stick dropped -> stick_grasp")
                elif self._plan_dispatched and o.step >= self._plan_end_step:
                    self.stick_push_attempts += 1
                    self._refresh_cube(o)
                    err = float(np.linalg.norm(self.cube_xy - self.target_xy))
                    if err > 0.022 and self.stick_push_attempts < 4:
                        self._enter("stick_push", o.step)
                        ev.append(f"stick push err={err:.3f} -> retry stick_push ({self.stick_push_attempts})")
                    else:
                        self._enter("stick_release", o.step)
                        ev.append(f"stick push err={err:.3f} -> stick_release")

            elif self.phase == "stick_release":
                if self._plan_dispatched and o.step >= self._plan_end_step:
                    self.holding_stick = False
                    self._enter("stick_done", o.step)
                    ev.append("stick_release done")

        return ev

    def ledger(self) -> dict:
        return {
            "manner": self.manner,
            "manner_info": self.manner_info,
            "phase": self.phase,
            "cube_xy": self.cube_xy.round(4).tolist(),
            "target_xy": self.target_xy.round(4).tolist(),
            "used_field_grasp": self.used_field_grasp,
            "pick_attempts": self.pick_attempts,
            "push_attempts": self.push_attempts,
            "stick_grasp_attempts": self.stick_grasp_attempts,
            "stick_push_attempts": self.stick_push_attempts,
            "retries": self.retries.summary(),
            "premises": self.monitor.ledger(),
        }


# ---------------------------------------------------------------------------
# Entry point called by plus_run.py
# ---------------------------------------------------------------------------
def build_plus(ctx) -> MoveCubeField:
    rgb = ctx.reset["rgb"]
    depth = np.asarray(ctx.reset["depth"], dtype=float)
    extrinsic = np.asarray(ctx.reset["extrinsic"], dtype=float)

    scene = detect_scene(rgb, depth, extrinsic)
    n_found = sum(1 for k in ("cube", "target", "stick") if scene[k] is not None)
    ok, why = all_ok(count_plausible(n_found, lo=2, hi=3, what="movecube objects"))
    if not ok or scene["cube"] is None or scene["target"] is None:
        raise RuntimeError(f"mc_plus: failed to detect cube/target ({why}; scene={scene})")

    manner, manner_info = classify_manner(ctx)
    if manner == "stick" and scene["stick"] is None:
        raise RuntimeError("mc_plus: stick manner detected but stick not found in scene")

    return MoveCubeField(ctx, manner, scene, manner_info)
