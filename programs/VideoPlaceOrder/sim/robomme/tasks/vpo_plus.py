"""COMPASS2 Tier 2 task field for RoboMME VideoPlaceOrder (geometry + color + target-swap tracking, 0 VLM on clean scenes)."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from field import Bump, Stage, Workspace
from perception import K_DEFAULT, backproject
from tasks.plus_retry import FailureCounter
from tasks.premises import BROKEN, OK, UNKNOWN, Check, Premise, PremiseMonitor, Resolution
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="VideoPlaceOrder",
    build_plus="tasks.vpo_plus:build_plus",
    robot="gripper",
    skill=None,
    opts={"max_model_calls": 4, "reserve_steps": 160},
)

ORDINAL_MAP = {
    "first": 0, "1st": 0,
    "second": 1, "2nd": 1,
    "third": 2, "3rd": 2,
    "fourth": 3, "4th": 3,
    "fifth": 4, "5th": 4,
    "last": -1,
}

COLORS = ("red", "green", "blue", "yellow", "orange")


def parse_instruction(instruction: str) -> tuple[str, int]:
    """Parse target cube color and 0-based target ordinal from the VideoPlaceOrder instruction."""
    low = (instruction or "").lower()
    color = "blue"
    for c in COLORS:
        if re.search(rf"\b{c}\b", low):
            color = c
            break
    ordinal = 0
    for word, idx in ORDINAL_MAP.items():
        if re.search(rf"\b{word}\b", low):
            ordinal = idx
            break
    return color, ordinal


def purple_mask(rgb: np.ndarray) -> np.ndarray:
    """Mask of purple bullseye target pixels."""
    r = rgb[:, :, 0].astype(np.int16)
    g = rgb[:, :, 1].astype(np.int16)
    b = rgb[:, :, 2].astype(np.int16)
    return (r > 125) & (b > 165) & (g < 120) & (b > r - 25)


def cube_color_mask(rgb: np.ndarray, color: str) -> np.ndarray:
    """Pixel mask for a colored cube."""
    r = rgb[:, :, 0].astype(np.int16)
    g = rgb[:, :, 1].astype(np.int16)
    b = rgb[:, :, 2].astype(np.int16)
    if color == "red":
        return (r > 130) & (r - g > 65) & (r - b > 65) & (g < 85) & (b < 85)
    if color == "green":
        return (g > 120) & (g - r > 55) & (g - b > 55) & (r < 90) & (b < 90)
    if color == "blue":
        return (b > 130) & (b - r > 65) & (b - g > 65) & (r < 85) & (g < 85)
    if color == "yellow":
        return (r > 150) & (g > 140) & (b < 80) & (np.abs(r - g) < 55)
    if color == "orange":
        return (r > 170) & (g > 75) & (g < 155) & (b < 65)
    return np.zeros(rgb.shape[:2], dtype=bool)


def detect_targets_xy(
    rgb: np.ndarray,
    depth: np.ndarray,
    extrinsic: np.ndarray,
    K: np.ndarray = K_DEFAULT,
    min_px: int = 35,
) -> list[np.ndarray]:
    """Detect all flat purple bullseye targets on the table, returning world XY centers."""
    pm = purple_mask(rgb)
    if int(pm.sum()) < min_px:
        return []
    # Fill concentric white rings inside each bullseye without expanding outward.
    filled = ndimage.binary_fill_holes(pm)
    lbl, n = ndimage.label(filled)
    xyz = backproject(depth, extrinsic, K)
    out = []
    for i in range(1, n + 1):
        m = lbl == i
        if int(m.sum()) < min_px:
            continue
        pts = xyz[m & pm]
        pts = pts[np.isfinite(pts[:, 0]) & (pts[:, 2] < 0.030) & (pts[:, 0] > -0.35)]
        if len(pts) < 10:
            continue
        out.append(np.median(pts[:, :2], axis=0))
    return out


def detect_cube_xyz(
    rgb: np.ndarray,
    depth: np.ndarray,
    extrinsic: np.ndarray,
    color: str,
    K: np.ndarray = K_DEFAULT,
    min_px: int = 18,
    near_xy: Optional[np.ndarray] = None,
    near_radius: float = 0.08,
) -> Optional[np.ndarray]:
    """Detect a colored cube on the table, returning world XYZ center (or None)."""
    cm = cube_color_mask(rgb, color)
    if int(cm.sum()) < min_px:
        return None
    xyz = backproject(depth, extrinsic, K)
    valid = cm & np.isfinite(xyz[:, :, 0]) & (xyz[:, :, 2] > 0.006) & (xyz[:, :, 2] < 0.075) & (xyz[:, :, 0] > -0.35)
    if int(valid.sum()) < min_px:
        return None
    lbl, n = ndimage.label(valid)
    cands = []
    for i in range(1, n + 1):
        m = lbl == i
        cnt = int(m.sum())
        if cnt < min_px:
            continue
        pts = xyz[m]
        xy = np.median(pts[:, :2], axis=0)
        z = float(np.percentile(pts[:, 2], 70))
        cands.append((cnt, np.array([xy[0], xy[1], z], dtype=float)))
    if not cands:
        return None
    if near_xy is not None:
        near = [c for c in cands if np.linalg.norm(c[1][:2] - near_xy[:2]) <= near_radius]
        if near:
            near.sort(key=lambda c: np.linalg.norm(c[1][:2] - near_xy[:2]))
            return near[0][1]
    cands.sort(key=lambda c: -c[0])
    return cands[0][1]


def track_targets_over_frames(
    rgbs: np.ndarray,
    depths: np.ndarray,
    extrinsic: np.ndarray,
    K: np.ndarray,
    init_xys: list[np.ndarray],
    eef_xy: Optional[np.ndarray] = None,
) -> list[np.ndarray]:
    """Track N purple targets across frames with constant-velocity prediction + 3D point assignment."""
    tracks = [xy.copy() for xy in init_xys]
    vels = [np.zeros(2, dtype=float) for _ in init_xys]
    n = len(tracks)
    if n == 0:
        return tracks
    for idx in range(len(rgbs)):
        pm = purple_mask(rgbs[idx])
        if int(pm.sum()) < 20:
            continue
        xyz = backproject(depths[idx], extrinsic, K)
        pts = xyz[pm]
        pts = pts[np.isfinite(pts[:, 0]) & (pts[:, 2] < 0.030) & (pts[:, 0] > -0.35)]
        if len(pts) < 15:
            continue
        pxy = pts[:, :2]
        preds = np.array([tracks[i] + vels[i] for i in range(n)])
        d2 = np.linalg.norm(pxy[:, None, :] - preds[None, :, :], axis=2)
        best_t = np.argmin(d2, axis=1)
        best_d = d2[np.arange(len(pxy)), best_t]
        for i in range(n):
            mine = pxy[(best_t == i) & (best_d < 0.055)]
            if len(mine) >= 15:
                new_xy = np.median(mine, axis=0)
                step_v = new_xy - tracks[i]
                if np.linalg.norm(step_v) < 0.045:
                    vels[i] = 0.4 * vels[i] + 0.6 * step_v
                    tracks[i] = new_xy
                else:
                    vels[i] *= 0.5
            else:
                # Coast briefly if occluded during a crossing
                tracks[i] = tracks[i] + 0.5 * vels[i]
                vels[i] *= 0.5
    return tracks


def extract_demo_events(eef: np.ndarray, gripper: np.ndarray):
    """Extract (close_idx, open_idx, start_xyz, end_xyz, min_finger_sum) pairs from demo."""
    fsum = np.asarray(gripper, dtype=float).sum(axis=1)
    closed = fsum < 0.065
    ev = []
    c_idx = None
    for i in range(1, len(closed)):
        if closed[i] and not closed[i - 1]:
            c_idx = i
        elif not closed[i] and closed[i - 1] and c_idx is not None:
            min_f = float(fsum[c_idx:i].min())
            ev.append((c_idx, i, eef[c_idx, :3].copy(), eef[i, :3].copy(), min_f))
            c_idx = None
    return ev


def analyze_demo(demo_path: Path, reset: dict, instruction: str, log=print) -> dict:
    """Analyze the conditioning video and reset frame to recover target_xy, cube_xy, and obstacles."""
    color, ordinal = parse_instruction(instruction)
    d = np.load(demo_path)
    rgbs = d["rgb"]
    depths = d["depth"]
    eef = d["eef"]
    gripper = d["gripper"]
    n_demo = len(rgbs) - 1
    ext = np.asarray(reset["extrinsic"], dtype=float)
    K = np.asarray(reset["intrinsics"], dtype=float) if reset.get("intrinsics") is not None else K_DEFAULT

    # 1. Detect initial purple targets at frame 0 (and final targets at reset frame n_demo)
    t0 = detect_targets_xy(rgbs[0], depths[0], ext, K)
    tn = detect_targets_xy(reset["rgb"], reset["depth"], ext, K)
    if len(t0) < len(tn):
        # Fallback: try a few early frames if frame 0 was slightly occluded
        for fi in (1, 5, 10, 20):
            if fi < n_demo:
                cand = detect_targets_xy(rgbs[fi], depths[fi], ext, K)
                if len(cand) >= len(tn):
                    t0 = cand
                    break

    # 2. Extract grasp-place pairs and separate cube moves from button presses
    all_ev = extract_demo_events(eef[:n_demo], gripper[:n_demo])
    cube_moves = [e for e in all_ev if e[4] >= 0.010 and e[2][2] < 0.08]
    btn_moves = [e for e in all_ev if e[4] < 0.010 or e[2][2] >= 0.08]
    btn_xy = btn_moves[0][2][:2].copy() if btn_moves else None

    # Cube target placements are all cube moves whose release is near a purple target (normally cube_moves[:-1])
    if len(cube_moves) >= 2:
        # Check if last move is return-to-rest (far from targets)
        last_xy = cube_moves[-1][3][:2]
        last_d = min((float(np.linalg.norm(last_xy - t)) for t in t0), default=1.0)
        if last_d > 0.045:
            place_moves = cube_moves[:-1]
            rest_xy = last_xy
        else:
            place_moves = cube_moves
            rest_xy = last_xy
    else:
        place_moves = cube_moves
        rest_xy = cube_moves[-1][3][:2] if cube_moves else np.array([-0.10, 0.00])

    # 3. Detect exact target-swap windows (purple pixels appearing outside initial target footprints)
    pm0 = ndimage.binary_dilation(purple_mask(rgbs[0]), iterations=3)
    moved_frames = []
    for fi in range(n_demo):
        pm_i = purple_mask(rgbs[fi])
        if int((pm_i & (~pm0)).sum()) > 35:
            moved_frames.append(fi)

    tracks = [t.copy() for t in t0]
    if moved_frames:
        # Group into contiguous swap windows (gap > 15 frames starts a new window)
        windows = []
        w_start = moved_frames[0]
        w_prev = moved_frames[0]
        for fi in moved_frames[1:]:
            if fi - w_prev > 15:
                windows.append((max(0, w_start - 3), min(n_demo, w_prev + 5)))
                w_start = fi
            w_prev = fi
        windows.append((max(0, w_start - 3), min(n_demo, w_prev + 5)))
        for a, b in windows:
            tracks = track_targets_over_frames(rgbs[a:b], depths[a:b], ext, K, tracks)

    # Snap final tracked positions to clean reset-frame detections tn
    if len(tn) == len(tracks) and len(tracks) > 0:
        cost = np.linalg.norm(np.array(tracks)[:, None, :] - np.array(tn)[None, :, :], axis=2)
        ri, ci = linear_sum_assignment(cost)
        snapped = [tn[c] if cost[r, c] < 0.045 else tracks[r] for r, c in zip(ri, ci)]
    else:
        snapped = tracks

    # 4. Map asked ordinal placement -> initial target index -> final target XY
    n_pl = len(place_moves)
    if n_pl > 0:
        pl_idx = (n_pl - 1) if ordinal == -1 else int(np.clip(ordinal, 0, n_pl - 1))
        asked_xy0 = place_moves[pl_idx][3][:2]
        if len(t0) > 0:
            ti = int(np.argmin([float(np.linalg.norm(t - asked_xy0)) for t in t0]))
            match_dist = float(np.linalg.norm(t0[ti] - asked_xy0))
            target_xy = snapped[ti].copy()
            moved = float(np.linalg.norm(target_xy - t0[ti]))
        else:
            ti, match_dist, target_xy, moved = -1, 1.0, asked_xy0.copy(), 0.0
    else:
        pl_idx, ti, match_dist, moved = -1, -1, 1.0, 0.0
        target_xy = tn[0].copy() if tn else np.array([0.0, 0.0])

    # 5. Locate the target cube and distractor cubes on the reset frame
    cube_xyz = detect_cube_xyz(reset["rgb"], reset["depth"], ext, color, K, near_xy=rest_xy, near_radius=0.07)
    if cube_xyz is None:
        cube_xyz = detect_cube_xyz(reset["rgb"], reset["depth"], ext, color, K)
    cube_xy = cube_xyz[:2].copy() if cube_xyz is not None else rest_xy.copy()

    distractors = []
    for c in COLORS:
        if c == color:
            continue
        d_xyz = detect_cube_xyz(reset["rgb"], reset["depth"], ext, c, K)
        if d_xyz is not None and np.linalg.norm(d_xyz[:2] - cube_xy) > 0.035:
            distractors.append((c, d_xyz[:2]))

    log(
        f"vpo analyze: color={color} ord={ordinal} n_t0={len(t0)} n_tn={len(tn)} n_pl={n_pl} "
        f"ti={ti} match_d={match_dist:.3f} swap_moved={moved:.3f} "
        f"cube=({cube_xy[0]:+.3f},{cube_xy[1]:+.3f}) target=({target_xy[0]:+.3f},{target_xy[1]:+.3f}) "
        f"distractors={[c for c, _ in distractors]}"
    )

    return {
        "color": color,
        "ordinal": ordinal,
        "cube_xy": cube_xy,
        "target_xy": target_xy,
        "rest_xy": rest_xy,
        "distractors": distractors,
        "btn_xy": btn_xy,
        "n_t0": len(t0),
        "n_tn": len(tn),
        "n_pl": n_pl,
        "match_dist": match_dist,
        "swap_moved": moved,
        "K": K,
        "ext": ext,
    }


def _interp_points(p0: np.ndarray, p1: np.ndarray, step_m: float = 0.010, min_n: int = 4) -> list[np.ndarray]:
    dist = float(np.linalg.norm(p1 - p0))
    n = max(min_n, int(np.ceil(dist / step_m)))
    return [p0 + (p1 - p0) * (i / n) for i in range(1, n + 1)]


class CubeStillThere(Premise):
    """Premise: before grasping, the target cube is still near cube_xy."""
    name = "cube_still_there"
    cost = 0
    stale_after = None

    def __init__(self, field: "VPOField"):
        self.field = field

    def check(self, o, step: int) -> Check:
        if self.field.stage_name != "approach":
            return Check(OK)
        # Skip check if TCP is right over the cube (occluding it)
        if np.linalg.norm(o.p[:2] - self.field.cube_xy) < 0.07 and o.p[2] < 0.14:
            return Check(UNKNOWN, "arm near cube")
        det = detect_cube_xyz(o.rgb, o.depth, o.extrinsic, self.field.color, self.field.K)
        if det is None:
            return Check(UNKNOWN, "cube not visible")
        if np.linalg.norm(det[:2] - self.field.cube_xy) > 0.035:
            return Check(BROKEN, f"cube moved to ({det[0]:+.3f},{det[1]:+.3f})", data={"xy": det[:2].tolist()})
        return Check(OK)

    def resolve(self, window) -> Optional[Resolution]:
        if not window.frames:
            return None
        _, last_o = window.frames[-1]
        det = detect_cube_xyz(last_o.rgb, last_o.depth, last_o.extrinsic, self.field.color, self.field.K)
        if det is not None:
            return Resolution(True, det[:2], "evidence:live_cube_detect")
        return None


class VPOField:
    """Six-stage field for VideoPlaceOrder: approach -> grasp (pi0.5) -> lift -> transit -> putdown -> retreat."""

    def __init__(self, ctx, info: dict):
        self.ctx = ctx
        self.log = ctx.log
        self.color: str = info["color"]
        self.cube_xy: np.ndarray = np.asarray(info["cube_xy"], dtype=float)
        self.target_xy: np.ndarray = np.asarray(info["target_xy"], dtype=float)
        self.distractors: list = info["distractors"]
        self.btn_xy: Optional[np.ndarray] = info["btn_xy"]
        self.K: np.ndarray = info["K"]
        self.info = info

        self.stage_name = "approach"
        self._changed = True
        self._stage_enter_step = 0
        self._grasp_hold_steps = 0
        self._air_close_steps = 0
        self._approach_sent = False
        self._putdown_sent = False
        self._retreat_sent = False
        self._approach_sent = False
        self._lift_sent = False
        self._transit_sent = False
        self._retry_count = 0

        self.retries = FailureCounter(reperceive_after=2, give_up_after=6, log=ctx.log)
        self.monitor = PremiseMonitor(
            [CubeStillThere(self)],
            step_limit=ctx.step_limit,
            reserve=int(ctx.opts.get("reserve_steps", 160)),
            on_resolved=self._on_resolved,
            log=ctx.log,
            trace=ctx.trace,
        )
        self._stage = self._build_stage()

    def _make_bumps(self, exclude_target: bool = True) -> list[Bump]:
        bumps = []
        for cname, xy in self.distractors:
            if np.linalg.norm(xy - self.cube_xy) > 0.045 and np.linalg.norm(xy - self.target_xy) > 0.045:
                bumps.append(Bump(f"cube_{cname}", np.array([xy[0], xy[1], 0.025]), np.array([0.045, 0.045, 0.055]), weight=1.5))
        if self.btn_xy is not None:
            if np.linalg.norm(self.btn_xy - self.cube_xy) > 0.05 and np.linalg.norm(self.btn_xy - self.target_xy) > 0.05:
                bumps.append(Bump("button", np.array([self.btn_xy[0], self.btn_xy[1], 0.025]), np.array([0.055, 0.055, 0.055]), weight=1.2))
        return bumps

    def _build_stage(self) -> Stage:
        bumps = self._make_bumps()
        if self.stage_name == "approach":
            g = np.array([self.cube_xy[0], self.cube_xy[1], 0.125])
            return Stage(
                "approach", g, np.array([0.015, 0.015, 0.020]),
                Workspace(g, 0.012, 0.135), bumps,
                prompt=f"pick up the {self.color} cube",
                gripper=1.0, transit_z=0.19,
            )
        if self.stage_name == "grasp":
            g = np.array([self.cube_xy[0], self.cube_xy[1], 0.020])
            # Tight workspace around the target cube where pi0.5 executes contact grasping
            return Stage(
                "grasp", g, np.array([0.015, 0.015, 0.025]),
                Workspace(g, 0.060, 0.160, guard=0.5), bumps,
                prompt=f"pick up the {self.color} cube",
                gripper=None, transit_z=0.18,
            )
        if self.stage_name == "lift":
            g = np.array([self.cube_xy[0], self.cube_xy[1], 0.165])
            return Stage(
                "lift", g, np.array([0.020, 0.020, 0.020]),
                Workspace(g, 0.010, 0.175), bumps,
                prompt=self.ctx.instruction,
                gripper=-1.0, transit_z=0.18,
            )
        if self.stage_name == "transit":
            g = np.array([self.target_xy[0], self.target_xy[1], 0.165])
            return Stage(
                "transit", g, np.array([0.015, 0.015, 0.020]),
                Workspace(g, 0.010, 0.175), bumps,
                prompt=self.ctx.instruction,
                gripper=-1.0, transit_z=0.18,
            )
        if self.stage_name == "putdown":
            g = np.array([self.target_xy[0], self.target_xy[1], 0.022])
            return Stage(
                "putdown", g, np.array([0.015, 0.015, 0.020]),
                Workspace(g, 0.010, 0.050), bumps,
                prompt=self.ctx.instruction,
                gripper=-1.0, transit_z=0.18,
            )
        # retreat
        g = np.array([self.target_xy[0], self.target_xy[1], 0.185])
        return Stage(
            "retreat", g, np.array([0.025, 0.025, 0.025]),
            Workspace(g, 0.015, 0.220), [],
            prompt=self.ctx.instruction,
            gripper=1.0, transit_z=0.20,
        )

    def _enter(self, name: str, step: int):
        self.stage_name = name
        self._stage_enter_step = step
        self._grasp_hold_steps = 0
        self._air_close_steps = 0
        self._approach_sent = False
        self._lift_sent = False
        self._transit_sent = False
        self._approach_sent = False
        self._putdown_sent = False
        self._retreat_sent = False
        self._stage = self._build_stage()
        self._changed = True

    def _on_resolved(self, name: str, r: Resolution):
        if name == "cube_still_there" and r.decided and r.value is not None:
            self.cube_xy = np.asarray(r.value, dtype=float)[:2]
            self._stage = self._build_stage()
            self._changed = True

    def _relocalize_cube(self, o) -> bool:
        det = detect_cube_xyz(o.rgb, o.depth, o.extrinsic, self.color, self.K)
        if det is not None:
            self.cube_xy = det[:2].copy()
            return True
        return False

    # ---- runtime interface
    def stage(self) -> Stage:
        return self._stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def forced_plan(self, o) -> Optional[dict]:
        if self.stage_name == "approach" and not self._approach_sent:
            self._approach_sent = True
            p_dst = np.array([self.cube_xy[0], self.cube_xy[1], 0.125])
            pts = []
            if o.p[2] < 0.14 and np.linalg.norm(o.p[:2] - self.cube_xy) > 0.05:
                p_up = np.array([o.p[0], o.p[1], 0.18])
                pts.extend(_interp_points(o.p, p_up, step_m=0.012, min_n=6))
                p_over = np.array([self.cube_xy[0], self.cube_xy[1], 0.18])
                pts.extend(_interp_points(p_up, p_over, step_m=0.012, min_n=8))
                pts.extend(_interp_points(p_over, p_dst, step_m=0.010, min_n=6))
            else:
                pts.extend(_interp_points(o.p, p_dst, step_m=0.012, min_n=12))
            return {"name": "approach_cube", "points": pts, "grippers": [1.0] * len(pts)}

        if self.stage_name == "lift" and not self._lift_sent:
            self._lift_sent = True
            p1 = np.array([o.p[0], o.p[1], 0.165])
            pts = _interp_points(o.p, p1, step_m=0.008, min_n=10)
            return {"name": "lift_up", "points": pts, "grippers": [-1.0] * len(pts)}

        if self.stage_name == "transit" and not self._transit_sent:
            self._transit_sent = True
            p_hi = np.array([o.p[0], o.p[1], max(0.165, float(o.p[2]))])
            p_dst = np.array([self.target_xy[0], self.target_xy[1], 0.165])
            pts = []
            if p_hi[2] - o.p[2] > 0.015:
                pts.extend(_interp_points(o.p, p_hi, step_m=0.009, min_n=4))
            pts.extend(_interp_points(pts[-1] if pts else o.p, p_dst, step_m=0.009, min_n=10))
            return {"name": "transit_to_target", "points": pts, "grippers": [-1.0] * len(pts)}

        if self.stage_name == "putdown" and not self._putdown_sent:
            self._putdown_sent = True
            p_top = np.array([self.target_xy[0], self.target_xy[1], max(0.12, float(o.p[2]))])
            p_bot = np.array([self.target_xy[0], self.target_xy[1], 0.022])
            pts, grips = [], []
            if np.linalg.norm(o.p[:2] - self.target_xy) > 0.012:
                seg0 = _interp_points(o.p, p_top, step_m=0.008, min_n=4)
                pts.extend(seg0)
                grips.extend([-1.0] * len(seg0))
            seg1 = _interp_points(pts[-1] if pts else o.p, p_bot, step_m=0.007, min_n=18)
            pts.extend(seg1)
            grips.extend([-1.0] * len(seg1))
            # Settle briefly then open gripper cleanly
            pts.extend([p_bot.copy()] * 4)
            grips.extend([-1.0] * 4)
            pts.extend([p_bot.copy()] * 14)
            grips.extend([1.0] * 14)
            return {"name": "lower_and_release", "points": pts, "grippers": grips}

        if self.stage_name == "retreat" and not self._retreat_sent:
            self._retreat_sent = True
            p_up = np.array([o.p[0], o.p[1], 0.185])
            pts = _interp_points(o.p, p_up, step_m=0.010, min_n=12)
            pts.extend([p_up.copy()] * 10)
            return {"name": "retreat_up", "points": pts, "grippers": [1.0] * len(pts)}

        return None

    def gripper(self, o, cmd: float) -> float:
        if self.stage_name in ("approach", "retreat"):
            return 1.0
        if self.stage_name in ("lift", "transit"):
            return -1.0
        return cmd

    def update(self, o) -> list[str]:
        ev = []
        self.monitor.update(o, o.step)
        age = o.step - self._stage_enter_step

        if self.stage_name == "approach":
            xy_err = float(np.linalg.norm(o.p[:2] - self.cube_xy))
            z_err = abs(float(o.p[2]) - 0.125)
            if (xy_err < 0.022 and z_err < 0.032 and not self.monitor.hold) or age > 60:
                self._enter("grasp", o.step)
                ev.append(f"approach->grasp (xy_err={xy_err:.3f})")

        elif self.stage_name == "grasp":
            holding = (0.008 < o.finger < 0.031) and (o.cmd_gripper < 0.0)
            air_closed = (o.finger <= 0.006) and (o.cmd_gripper < 0.0)
            if holding:
                self._grasp_hold_steps += 1
                self._air_close_steps = 0
            elif air_closed:
                self._air_close_steps += 1
                self._grasp_hold_steps = 0
            else:
                self._grasp_hold_steps = 0
                self._air_close_steps = 0

            if self._grasp_hold_steps >= 5:
                self._enter("lift", o.step)
                ev.append(f"grasp->lift (finger={o.finger:.4f})")
            elif self._air_close_steps >= 14 or age > 110:
                self._retry_count += 1
                self.retries.fail("cube", approach=f"grasp_{self._retry_count}", why=f"air={self._air_close_steps} age={age}")
                self._relocalize_cube(o)
                self._enter("approach", o.step)
                ev.append(f"grasp retry #{self._retry_count} -> approach")

        elif self.stage_name == "lift":
            if o.p[2] > 0.135:
                if o.finger < 0.006:
                    self._retry_count += 1
                    self.retries.fail("cube", approach=f"lift_{self._retry_count}", why="dropped_on_lift")
                    self._relocalize_cube(o)
                    self._enter("approach", o.step)
                    ev.append("lift dropped -> approach")
                else:
                    self._enter("transit", o.step)
                    ev.append(f"lift->transit (z={o.p[2]:.3f}, finger={o.finger:.4f})")
            elif age > 40:
                self._enter("transit", o.step)
                ev.append("lift timeout->transit")

        elif self.stage_name == "transit":
            if o.finger < 0.006 and age > 6:
                self._retry_count += 1
                self.retries.fail("cube", approach=f"transit_{self._retry_count}", why="dropped_in_transit")
                self._relocalize_cube(o)
                self._enter("approach", o.step)
                ev.append("transit dropped -> approach")
            elif float(np.linalg.norm(o.p[:2] - self.target_xy)) < 0.018 or age > 80:
                self._enter("putdown", o.step)
                ev.append(f"transit->putdown (xy_err={np.linalg.norm(o.p[:2] - self.target_xy):.3f})")

        elif self.stage_name == "putdown":
            if self._putdown_sent and o.finger > 0.032 and age >= 22:
                self._enter("retreat", o.step)
                ev.append(f"putdown->retreat (finger={o.finger:.4f})")
            elif age > 65:
                self._enter("retreat", o.step)
                ev.append("putdown timeout->retreat")

        elif self.stage_name == "retreat":
            if age > 45 and self._retry_count < 4:
                # If episode still hasn't terminated after retreat, check if cube missed the target
                det = detect_cube_xyz(o.rgb, o.depth, o.extrinsic, self.color, self.K)
                if det is not None and np.linalg.norm(det[:2] - self.target_xy) > 0.038:
                    self._retry_count += 1
                    self.retries.fail("place", approach=f"place_{self._retry_count}", why="cube_off_target")
                    self.cube_xy = det[:2].copy()
                    self._enter("approach", o.step)
                    ev.append(f"retreat: cube off target ({np.linalg.norm(det[:2] - self.target_xy):.3f}m) -> retry")

        return ev

    def ledger(self) -> dict:
        return {
            "stage": self.stage_name,
            "color": self.color,
            "cube_xy": self.cube_xy.round(4).tolist(),
            "target_xy": self.target_xy.round(4).tolist(),
            "swap_moved": round(float(self.info["swap_moved"]), 4),
            "retries": self.retries.summary(),
            "premises": self.monitor.ledger(),
        }


def build_plus(ctx):
    """Build the VideoPlaceOrder task field from the conditioning video and reset frame (0 VLM calls on clean scenes)."""
    demo_path = ctx.dump / "demo.npz"
    info = analyze_demo(demo_path, ctx.reset, ctx.instruction, log=ctx.log)
    return VPOField(ctx, info)
