"""Compass2 Tier 2 task field for RoboMME `ButtonUnmaskSwap`.

Geometry-first + color-first perception and explicit episode-scoped container tracking:
  1. At reset (t=0): detect the 2 table buttons and 3 colored cubes (red/green/blue) from front RGB-D
     using `plus_geo.detect`, verified by `evidence_check` (0 VLM calls on clean scenes; frugal
     `AnswerSheet` fallback only if initial evidence fails self-checks).
  2. Press both buttons (right then left) via smooth channel-potential primitives while keeping the
     arm in the button zone (x < -0.10) so the front camera has an unobstructed view of all containers.
  3. Continuously track all white containers from the moment they appear (~t=32) through every swap
     at every control step using fast 3D depth clustering + robot masking + Hungarian matching (<1ms/step).
  4. Wait at a high hover pose until both buttons are pressed, containers are initialized, and no
     container has moved for 22 consecutive steps (adapting automatically to 1, 2, 3, or 4+ swaps).
  5. For each requested target cube color in order:
       - Transit over the tracked container (`approach_k`),
       - Hand off contact grasping to frozen `pi0.5` inside a tight `Workspace` W_k with non-target
         `Bump`s around every other container (`grasp_k`),
       - Lift cleanly (`lift_k`) and verify the revealed cube color under the lifted container,
       - If another target remains, put the container back down (`putdown_k`) and proceed to the next.
"""
from __future__ import annotations

import re
from typing import Optional

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from field import Bump, Stage, Workspace
import perception
from tasks import evidence_check as ec
from tasks.answer_sheet import AnswerSheet
from tasks.plus_geo import backproject, detect, frame_from_obs, robot_mask
from tasks.plus_retry import FailureCounter
from tasks.premises import BROKEN, OK, UNKNOWN, Check, Premise, PremiseMonitor, Resolution
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="ButtonUnmaskSwap",
    build_plus="tasks.bus_plus:build_plus",
    robot="gripper",
    skill=None,
    opts={"max_model_calls": 4, "reserve_steps": 180},
)

KNOWN_COLORS = ("red", "green", "blue", "yellow", "orange", "purple", "cyan")


# --------------------------------------------------------------------------- instruction & perception
def parse_target_colors(instruction: str) -> list[str]:
    """Extract ordered target cube colors from the task instruction."""
    s = (instruction or "").lower()
    # Standard RoboMME phrasing: "container hiding the <color> cube"
    cols = re.findall(r"hiding\s+(?:the\s+)?(red|green|blue|yellow|orange|purple|cyan)\s+cube", s)
    if cols:
        return cols
    # Fallback: any "<color> cube"
    return re.findall(r"\b(red|green|blue|yellow|orange|purple|cyan)\s+cube\b", s)


def _interp_line(p0: np.ndarray, p1: np.ndarray, step: float = 0.012) -> list[np.ndarray]:
    p0, p1 = np.asarray(p0, dtype=float), np.asarray(p1, dtype=float)
    d = float(np.linalg.norm(p1 - p0))
    n = max(int(np.ceil(d / step)), 1)
    return [p0 + (p1 - p0) * (i / n) for i in range(1, n + 1)]


def _rot_z_quat(base_quat: np.ndarray, yaw_deg: float) -> np.ndarray:
    """Rotate a unit quaternion (w, x, y, z) around the vertical world/base Z axis by `yaw_deg`."""
    th = np.deg2rad(yaw_deg) * 0.5
    w1, x1, y1, z1 = float(np.cos(th)), 0.0, 0.0, float(np.sin(th))
    w2, x2, y2, z2 = [float(v) for v in base_quat]
    q = np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=float)
    n = float(np.linalg.norm(q))
    return q / n if n > 1e-9 else np.asarray(base_quat, dtype=float).copy()


def _rgb_cube_mask(rgb: np.ndarray, color: str) -> np.ndarray:
    im = np.asarray(rgb, dtype=np.int16)
    r, g, b = im[:, :, 0], im[:, :, 1], im[:, :, 2]
    if color == "red":
        return (r > 135) & (g < 70) & (b < 70) & ((r - np.maximum(g, b)) > 65)
    if color == "green":
        return (g > 110) & (r < 70) & (b < 70) & ((g - np.maximum(r, b)) > 45)
    if color == "blue":
        return (b > 130) & (r < 70) & (g < 75) & ((b - np.maximum(r, g)) > 60)
    return np.zeros(r.shape, dtype=bool)


def detect_initial_scene(o) -> tuple[list[np.ndarray], dict[str, np.ndarray], list[str]]:
    """Detect the 2 table buttons and 3 colored cubes at reset (t=0)."""
    warnings = []
    fr = frame_from_obs(o, cam="front")
    fr.K = perception.K_DEFAULT
    sc = detect(fr)
    buttons: list[np.ndarray] = []
    cubes: dict[str, np.ndarray] = {}

    for obj in sc.objects:
        cname = (obj.colour or {}).get("name", "unknown")
        xy = np.asarray(obj.xy, dtype=float)
        if obj.top < 0.055 and obj.area >= 0.0025:
            buttons.append(xy)
        elif obj.top < 0.055 and obj.area < 0.0028 and cname in ("red", "green", "blue"):
            if cname not in cubes:
                cubes[cname] = xy

    # Fallback: if any button missed by area, look in button zone x < -0.10
    if len(buttons) < 2:
        cand = [np.asarray(obj.xy, dtype=float) for obj in sc.objects
                if obj.top < 0.055 and obj.xy[0] < -0.10 and (obj.colour or {}).get("name") in ("grey", "white")]
        if len(cand) >= 2:
            buttons = cand[:2]
            warnings.append("buttons_from_zone_fallback")

    # Fallback: if any RGB cube missed by plus_geo, localize directly from front RGB + depth
    if len(cubes) < 3 and o.rgb is not None and o.depth is not None:
        pts = backproject(o.depth, o.extrinsic, perception.K_DEFAULT)
        z = pts[:, :, 2]
        for cname in ("red", "green", "blue"):
            if cname in cubes:
                continue
            m = _rgb_cube_mask(o.rgb, cname) & np.isfinite(z) & (z > 0.006) & (z < 0.055)
            if int(m.sum()) >= 15:
                cubes[cname] = np.nanmedian(pts[m][:, :2], axis=0)
                warnings.append(f"cube_{cname}_rgb_fallback")

    # Sort buttons right-to-left (y descending), matching demo convention
    buttons.sort(key=lambda xy: -float(xy[1]))
    return buttons, cubes, warnings


def fast_containers(o, z_min: float = 0.044, z_max: float = 0.095) -> list[np.ndarray]:
    """Fast (<1ms) 3D container XY detector from front depth, masking out the Panda arm."""
    if o.depth is None or o.extrinsic is None:
        return []
    pts = backproject(o.depth, o.extrinsic, perception.K_DEFAULT)
    rmask = robot_mask(pts, o.q, eef=o.p, finger=float(getattr(o, "finger", 0.04)), margin=0.020)
    x, y, z = pts[:, :, 0], pts[:, :, 1], pts[:, :, 2]
    m = (
        np.isfinite(z)
        & (~rmask)
        & (z > z_min)
        & (z < z_max)
        & (x > -0.15)
        & (x < 0.35)
        & (np.abs(y) < 0.42)
    )
    lbl, n = ndimage.label(m)
    out: list[np.ndarray] = []
    for i in range(1, n + 1):
        ys, xs = np.where(lbl == i)
        if len(ys) < 12:
            continue
        p = pts[ys, xs, :2]
        # If two containers briefly touch in image space, split along principal axis
        span = np.ptp(p, axis=0)
        if max(span[0], span[1]) > 0.105 and len(ys) >= 40:
            axis = int(np.argmax(span))
            med = float(np.median(p[:, axis]))
            p1 = p[p[:, axis] <= med]
            p2 = p[p[:, axis] > med]
            if len(p1) >= 12 and len(p2) >= 12:
                out.append(p1.mean(axis=0))
                out.append(p2.mean(axis=0))
                continue
        out.append(p.mean(axis=0))
    return out


def estimate_top_face(o, approx_xy: np.ndarray, radius: float = 0.055) -> tuple[Optional[np.ndarray], Optional[float]]:
    """Estimate exact (xy, yaw_deg) of a container's horizontal 3.7x3.7cm top face (z > 0.068m).

    Using only top-face pixels eliminates the ~9mm front-camera depth X-bias and recovers the
    square container's orientation (mod 90 deg) in [-45, 45) deg.
    """
    if o.depth is None or o.extrinsic is None:
        return None, None
    pts = backproject(o.depth, o.extrinsic, perception.K_DEFAULT)
    rmask = robot_mask(pts, o.q, eef=o.p, finger=float(getattr(o, "finger", 0.04)), margin=0.020)
    z = pts[:, :, 2]
    d = np.linalg.norm(pts[:, :, :2] - np.asarray(approx_xy, dtype=float)[None, None, :], axis=-1)
    m = np.isfinite(z) & (~rmask) & (d < radius) & (z > 0.067) & (z < 0.088)
    if int(m.sum()) < 25:
        return None, None
    xy = pts[m, :2]
    centre = xy.mean(axis=0)
    rel = xy - centre
    best_deg, best_s = 0.0, 1e9
    for deg in np.linspace(-45.0, 45.0, 46, endpoint=False):
        r = np.deg2rad(deg)
        ca, sa = float(np.cos(r)), float(np.sin(r))
        rx = rel[:, 0] * ca + rel[:, 1] * sa
        ry = -rel[:, 0] * sa + rel[:, 1] * ca
        s = (np.percentile(rx, 95) - np.percentile(rx, 5)) + (np.percentile(ry, 95) - np.percentile(ry, 5))
        if s < best_s:
            best_s, best_deg = float(s), float(deg)
    return centre, best_deg


def detect_revealed_cube(o, target_xy: np.ndarray, radius: float = 0.055) -> Optional[str]:
    """Check if a colored cube is visible on the table near `target_xy` after lifting a container."""
    if o.rgb is None or o.depth is None or o.extrinsic is None:
        return None
    pts = backproject(o.depth, o.extrinsic, perception.K_DEFAULT)
    xy = pts[:, :, :2]
    z = pts[:, :, 2]
    dist = np.linalg.norm(xy - np.asarray(target_xy, dtype=float)[None, None, :], axis=-1)
    near = np.isfinite(z) & (z > 0.005) & (z < 0.055) & (dist < radius)
    best_c, best_n = None, 20
    for cname in ("red", "green", "blue"):
        cnt = int((_rgb_cube_mask(o.rgb, cname) & near).sum())
        if cnt > best_n:
            best_c, best_n = cname, cnt
    return best_c


# --------------------------------------------------------------------------- container tracker
class ContainerTracker:
    """Tracks white containers from appearance through all swaps using 3D Hungarian matching."""

    def __init__(self, initial_cubes: dict[str, np.ndarray], log=None):
        self.initial_cubes = {k: np.asarray(v, dtype=float) for k, v in initial_cubes.items()}
        self.log = log
        self.initialized = False
        self._appear_streak = 0
        self.tracks: dict[int, dict] = {}
        self.last_move_step = 0
        self.swaps_seen = 0
        self._moving = False
        self.max_step_disp = 0.0
        self.unmatched_steps = 0
        self.init_step: Optional[int] = None
        self.xy_bias = np.zeros(2, dtype=float)

    def update(self, o, allow_track: bool = True) -> list[str]:
        ev = []
        if not allow_track:
            return ev
        dets = fast_containers(o)

        if not self.initialized:
            if len(dets) >= max(3, len(self.initial_cubes)):
                self._appear_streak += 1
                if self._appear_streak >= 2:
                    self._init_tracks(dets, o.step)
                    ev.append(f"containers_init n={len(self.tracks)} step={o.step}")
            else:
                self._appear_streak = 0
            return ev

        if len(dets) == 0:
            self.unmatched_steps += 1
            return ev

        tids = list(self.tracks.keys())
        cost = np.array(
            [[float(np.linalg.norm(self.tracks[tid]["xy"] - d)) for d in dets] for tid in tids],
            dtype=float,
        )
        ri, ci = linear_sum_assignment(cost)
        step_move = 0.0
        for r, c in zip(ri, ci):
            d = float(cost[r, c])
            if d < 0.065:
                tr = self.tracks[tids[r]]
                tr["prev_xy"] = tr["xy"].copy()
                tr["xy"] = dets[c].copy()
                tr["last_seen"] = o.step
                step_move = max(step_move, d)
            else:
                self.unmatched_steps += 1

        self.max_step_disp = max(self.max_step_disp, step_move)
        if step_move > 0.0025:
            self.last_move_step = o.step
            if not self._moving and step_move > 0.004:
                self.swaps_seen += 1
                self._moving = True
                ev.append(f"swap_start #{self.swaps_seen} step={o.step}")
        elif step_move < 0.0012:
            self._moving = False
        return ev

    def _init_tracks(self, dets: list[np.ndarray], step: int):
        # Assign initial cube colors to closest containers via Hungarian matching
        cnames = list(self.initial_cubes.keys())
        assigned: dict[int, Optional[str]] = {i: None for i in range(len(dets))}
        diffs = []
        if cnames and dets:
            cost = np.array(
                [[float(np.linalg.norm(self.initial_cubes[c] - d)) for d in dets] for c in cnames],
                dtype=float,
            )
            ri, ci = linear_sum_assignment(cost)
            for r, c in zip(ri, ci):
                if cost[r, c] < 0.060:
                    assigned[c] = cnames[r]
                    diffs.append(dets[c] - self.initial_cubes[cnames[r]])
        if diffs:
            # Front camera sees only the front face of each container (~+9mm X bias); remove median offset
            self.xy_bias = np.clip(np.median(np.asarray(diffs), axis=0), -0.020, 0.020)
        self.tracks = {}
        for i, xy in enumerate(dets):
            self.tracks[i] = {
                "xy": xy.copy(),
                "prev_xy": xy.copy(),
                "color": assigned[i],
                "last_seen": step,
            }
        self.initialized = True
        self.init_step = step
        self.last_move_step = step
        if self.log:
            desc = ", ".join(
                f"{tid}:{tr['color'] or 'empty'}@({tr['xy'][0]:+.3f},{tr['xy'][1]:+.3f})"
                for tid, tr in self.tracks.items()
            )
            self.log(f"bus: containers initialized at step {step} (xy_bias={np.round(self.xy_bias, 4).tolist()}): {desc}")

    def xy_for_color(self, color: str) -> Optional[np.ndarray]:
        for tr in self.tracks.values():
            if tr["color"] == color:
                return tr["xy"].copy() - self.xy_bias
        return self.initial_cubes.get(color)

    def other_xys(self, exclude_color: str) -> list[np.ndarray]:
        out = []
        for tr in self.tracks.values():
            if tr["color"] != exclude_color:
                out.append(tr["xy"].copy() - self.xy_bias)
        return out

    def recenter_color(self, o, color: str) -> Optional[np.ndarray]:
        """Re-snap the tracked container for `color` ONLY when the robot arm is far enough away not to occlude it."""
        cur = self.xy_for_color(color)
        if cur is None:
            return None
        # Never recenter while the arm is over the container (robot_mask would bias the centroid!)
        if float(np.linalg.norm(np.asarray(o.p[:2], dtype=float) - cur)) < 0.12:
            return cur
        dets = fast_containers(o)
        if not dets:
            return cur
        best = min(dets, key=lambda d: float(np.linalg.norm(d - cur)))
        if float(np.linalg.norm(best - cur)) < 0.045:
            for tr in self.tracks.values():
                if tr["color"] == color:
                    tr["xy"] = best.copy()
            return best.copy()
        return cur

    def reassign_color_at(self, xy: np.ndarray, revealed_color: Optional[str]):
        """If lifting a container revealed an unexpected color (or empty), update our color map."""
        if not self.tracks:
            return
        tid = min(self.tracks.keys(), key=lambda k: float(np.linalg.norm(self.tracks[k]["xy"] - xy)))
        old_color = self.tracks[tid]["color"]
        if old_color == revealed_color:
            return
        # Swap labels if another track held `revealed_color`
        if revealed_color is not None:
            for k, tr in self.tracks.items():
                if k != tid and tr["color"] == revealed_color:
                    tr["color"] = old_color
                    break
        self.tracks[tid]["color"] = revealed_color

    def is_moving(self, step: int, quiet_steps: int = 20) -> bool:
        if not self.initialized:
            return True
        return (step - self.last_move_step) < quiet_steps

    def summary(self) -> dict:
        return {
            "initialized": self.initialized,
            "init_step": self.init_step,
            "n_tracks": len(self.tracks),
            "swaps_seen": self.swaps_seen,
            "last_move_step": self.last_move_step,
            "max_step_disp": round(self.max_step_disp, 4),
            "unmatched_steps": self.unmatched_steps,
            "tracks": {
                str(k): {"color": v["color"], "xy": [round(float(v["xy"][0]), 3), round(float(v["xy"][1]), 3)]}
                for k, v in self.tracks.items()
            },
        }


# --------------------------------------------------------------------------- premise
class ContainersSettledPremise(Premise):
    """Holds irreversible container grasps if containers are still moving."""

    name = "containers_settled"
    cost = 0
    stale_after = None

    def __init__(self, tracker: ContainerTracker):
        self.tracker = tracker
        self.active = False

    def check(self, o, step: int) -> Check:
        if not self.active:
            return Check(OK)
        if not self.tracker.initialized:
            return Check(UNKNOWN, "containers not initialized yet")
        if self.tracker.is_moving(step, quiet_steps=12):
            return Check(BROKEN, f"containers moved at step {self.tracker.last_move_step}")
        return Check(OK)

    def resolve(self, window) -> Optional[Resolution]:
        if not self.tracker.is_moving(window.last_broken + 12, quiet_steps=12):
            return Resolution(True, "settled", "evidence:tracker_settled")
        return None

    def best_guess(self, window) -> Optional[Resolution]:
        return Resolution(True, "best_guess", "best_guess:use_latest_track", uncertain=True)


# --------------------------------------------------------------------------- main field
class BusField:
    """Stage machine + task field for ButtonUnmaskSwap."""

    def __init__(self, ctx, buttons: list[np.ndarray], cubes: dict[str, np.ndarray], targets: list[str],
                 init_warnings: list[str]):
        self.ctx = ctx
        self.log = ctx.log
        self.buttons = [np.asarray(b, dtype=float) for b in buttons]
        self.targets = list(targets)
        self.init_warnings = list(init_warnings)
        self.tracker = ContainerTracker(cubes, log=ctx.log)
        self.failures = FailureCounter(reperceive_after=2, give_up_after=4, log=ctx.log)

        self.settled_premise = ContainersSettledPremise(self.tracker)
        self.monitor = PremiseMonitor(
            [self.settled_premise],
            step_limit=ctx.step_limit,
            reserve=int(ctx.opts.get("reserve_steps", 180)),
            quiet=10,
            quiet_max=40,
            rebuild=None,
            on_resolved=self._on_resolved,
            log=ctx.log,
            trace=ctx.trace,
        )

        # State machine:
        #   press_btn_0 -> press_btn_1 -> wait_swaps
        #   -> [approach -> grasp -> lift -> (putdown if more targets else done)] per target
        self.phase = "press_btn_0"
        self.target_idx = 0
        self._orig_home_quat = np.asarray(ctx.episode.home_quat, dtype=float).copy()
        self._target_yaw_deg = 0.0
        self._changed = True
        self._stage_step = 0
        self._btn_pressed = [False, False]
        self._btn_min_z = [9.9, 9.9]
        self._grasp_hold_steps = 0
        self._prev_finger = 0.04
        self._empty_close_steps = 0
        self._lift_done_steps = 0
        self._putdown_done = False
        self._last_forced_step = -999
        self._verified_colors: dict[int, Optional[str]] = {}
        self._stage_obj = self._build_stage()

    def _on_resolved(self, name: str, r: Resolution):
        if name == "containers_settled":
            self._rebuild_stage()

    def _cur_target_color(self) -> str:
        return self.targets[min(self.target_idx, len(self.targets) - 1)]

    def _cur_target_xy(self) -> np.ndarray:
        c = self._cur_target_color()
        xy = self.tracker.xy_for_color(c)
        if xy is None:
            return np.array([0.0, 0.0], dtype=float)
        return xy

    def _refine_target_pose(self, o):
        """Refine current target's top-face center and square yaw from an unoccluded frame."""
        c = self._cur_target_color()
        approx = self._cur_target_xy()
        centre, yaw = estimate_top_face(o, approx)
        if centre is not None and float(np.linalg.norm(centre - approx)) < 0.040:
            for tr in self.tracker.tracks.values():
                if tr["color"] == c:
                    tr["xy"] = centre + self.tracker.xy_bias
                    break
        self._target_yaw_deg = float(yaw) if yaw is not None else 0.0

    def _rebuild_stage(self):
        self._stage_obj = self._build_stage()
        self._changed = True

    def _make_non_target_bumps(self, target_xy: np.ndarray, exclude_color: str) -> list[Bump]:
        bumps = []
        for i, oxy in enumerate(self.tracker.other_xys(exclude_color)):
            if float(np.linalg.norm(oxy - target_xy)) > 0.055:
                bumps.append(
                    Bump(
                        f"other_container_{i}",
                        np.array([oxy[0], oxy[1], 0.045]),
                        np.array([0.040, 0.040, 0.085]),
                        weight=2.0,
                    )
                )
        for i, bxy in enumerate(self.buttons):
            bumps.append(
                Bump(
                    f"button_{i}",
                    np.array([bxy[0], bxy[1], 0.025]),
                    np.array([0.040, 0.040, 0.055]),
                    weight=1.0,
                )
            )
        return bumps

    def _build_stage(self) -> Stage:
        if self.phase == "press_btn_0":
            b = self.buttons[0]
            g = np.array([b[0], b[1], 0.14])
            return Stage(
                "press_btn_0", g, [0.02, 0.02, 0.03],
                Workspace(g, 0.025, 0.18), [],
                prompt="press the button", gripper=-1.0, transit_z=0.22,
            )
        if self.phase == "press_btn_1":
            b = self.buttons[1]
            g = np.array([b[0], b[1], 0.14])
            return Stage(
                "press_btn_1", g, [0.02, 0.02, 0.03],
                Workspace(g, 0.025, 0.18), [],
                prompt="press the button", gripper=-1.0, transit_z=0.22,
            )
        if self.phase == "wait_swaps":
            # Hover behind the container zone so front camera sees all containers clearly
            bx = float(np.mean([b[0] for b in self.buttons]))
            g = np.array([bx, 0.0, 0.22])
            return Stage(
                "wait_swaps", g, [0.03, 0.03, 0.03],
                Workspace(g, 0.03, 0.26), [],
                prompt=self.ctx.instruction, gripper=1.0, transit_z=0.24,
            )

        color = self._cur_target_color()
        xy = self._cur_target_xy()
        bumps = self._make_non_target_bumps(xy, color)

        if self.phase == "approach":
            g = np.array([xy[0], xy[1], 0.145])
            return Stage(
                f"approach_{self.target_idx}_{color}", g, [0.02, 0.02, 0.025],
                Workspace(g, 0.025, 0.18), bumps,
                prompt=f"pick up the container hiding the {color} cube",
                gripper=1.0, transit_z=0.22,
            )
        if self.phase == "grasp":
            g = np.array([xy[0], xy[1], 0.064])
            return Stage(
                f"grasp_{self.target_idx}_{color}", g, [0.015, 0.015, 0.025],
                Workspace(g, 0.060, 0.22, guard=0.5), bumps,
                prompt=f"pick up the container hiding the {color} cube",
                gripper=1.0, transit_z=0.22,
            )
        if self.phase == "lift":
            g = np.array([xy[0], xy[1], 0.21])
            return Stage(
                f"lift_{self.target_idx}_{color}", g, [0.02, 0.02, 0.02],
                Workspace(g, 0.04, 0.25), [],
                prompt=f"pick up the container hiding the {color} cube",
                gripper=-1.0, transit_z=0.22,
            )
        if self.phase == "putdown":
            g = np.array([xy[0], xy[1], 0.18])
            return Stage(
                f"putdown_{self.target_idx}_{color}", g, [0.02, 0.02, 0.02],
                Workspace(g, 0.04, 0.25), [],
                prompt=self.ctx.instruction,
                gripper=1.0, transit_z=0.22,
            )
        # done
        g = np.array([xy[0], xy[1], 0.21])
        return Stage(
            "done", g, [0.03, 0.03, 0.03],
            Workspace(g, 0.05, 0.26), [],
            prompt=self.ctx.instruction, gripper=-1.0, transit_z=0.22,
        )

    def _enter(self, phase: str, ev: list[str], note: str = ""):
        self.phase = phase
        self._stage_step = 0
        self._grasp_hold_steps = 0
        self._empty_close_steps = 0
        self._lift_done_steps = 0
        self._putdown_done = False
        # Preserve the policy's grasped wrist yaw during lift/putdown/done so we never twist the handle out of the fingers
        self.ctx.episode.restore_orientation = phase not in ("lift", "putdown", "done")
        if phase in ("press_btn_0", "press_btn_1", "wait_swaps"):
            self.ctx.episode.home_quat = self._orig_home_quat.copy()
        elif phase == "approach":
            self.ctx.episode.home_quat = _rot_z_quat(self._orig_home_quat, self._target_yaw_deg)
        self.settled_premise.active = phase in ("approach", "grasp")
        self._rebuild_stage()
        msg = f"phase -> {phase} (tgt={self.target_idx}:{self._cur_target_color()})"
        if note:
            msg += f" [{note}]"
        ev.append(msg)

    # ---- runtime interface
    def stage(self) -> Stage:
        return self._stage_obj

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def forced_plan(self, o) -> Optional[dict]:
        p = np.asarray(o.p, dtype=float)

        if self.phase in ("press_btn_0", "press_btn_1"):
            idx = 0 if self.phase == "press_btn_0" else 1
            b = self.buttons[idx]
            above = np.array([b[0], b[1], 0.13])
            down = np.array([b[0], b[1], 0.018])
            lift_z = 0.15 if idx == 0 else 0.20
            up = np.array([b[0], b[1], lift_z])
            pts: list[np.ndarray] = []
            grps: list[float] = []
            if not self._btn_pressed[idx]:
                # Transit safely to above button (stay high while moving horizontally)
                if float(np.linalg.norm(p[:2] - b[:2])) > 0.025:
                    if p[2] < 0.14:
                        seg = _interp_line(p, np.array([p[0], p[1], 0.16]), 0.015)
                        pts.extend(seg); grps.extend([-1.0] * len(seg))
                        p_cur = seg[-1]
                    else:
                        p_cur = p
                    seg = _interp_line(p_cur, np.array([b[0], b[1], max(p_cur[2], 0.16)]), 0.018)
                    pts.extend(seg); grps.extend([-1.0] * len(seg))
                    seg = _interp_line(seg[-1], above, 0.015)
                    pts.extend(seg); grps.extend([-1.0] * len(seg))
                    return {"name": f"transit_btn_{idx}", "points": pts, "grippers": grps}
                # Press down, hold 4 steps, lift back up
                seg1 = _interp_line(p, down, 0.012)
                pts.extend(seg1); grps.extend([-1.0] * len(seg1))
                pts.extend([down.copy()] * 4); grps.extend([-1.0] * 4)
                seg2 = _interp_line(down, up, 0.015)
                pts.extend(seg2); grps.extend([-1.0] * len(seg2))
                if idx == 1:
                    # Open gripper at top after 2nd button
                    pts.extend([up.copy()] * 3); grps.extend([1.0] * 3)
                return {"name": f"contact: press_btn_{idx}", "points": pts, "grippers": grps}
            return None

        if self.phase == "wait_swaps":
            bx = float(np.mean([b[0] for b in self.buttons]))
            hover = np.array([bx, 0.0, 0.22])
            if float(np.linalg.norm(p - hover)) > 0.03:
                pts = _interp_line(p, hover, 0.016)
                return {"name": "wait_hover_move", "points": pts, "grippers": [1.0] * len(pts)}
            return {"name": "wait_swaps_hold", "points": [hover.copy()] * 6, "grippers": [1.0] * 6}

        if self.phase == "approach":
            if self.monitor.hold:
                return {"name": "hold_for_premise", "points": [p.copy()] * 4, "grippers": [1.0] * 4}
            xy = self._cur_target_xy()
            above = np.array([xy[0], xy[1], 0.145])
            pts = []
            p_cur = p
            # If gripper is not yet open, open in place first
            if o.finger < 0.032:
                pts.extend([p_cur.copy()] * 4)
            if float(np.linalg.norm(p[:2] - xy)) > 0.035 and p[2] < 0.19:
                seg = _interp_line(p_cur, np.array([p_cur[0], p_cur[1], 0.21]), 0.015)
                pts.extend(seg); p_cur = seg[-1]
            if float(np.linalg.norm(p_cur[:2] - xy)) > 0.018:
                seg = _interp_line(p_cur, np.array([xy[0], xy[1], max(p_cur[2], 0.20)]), 0.016)
                pts.extend(seg); p_cur = seg[-1]
            seg = _interp_line(p_cur, above, 0.012)
            pts.extend(seg)
            return {"name": f"approach_{self.target_idx}", "points": pts, "grippers": [1.0] * len(pts)}

        if self.phase == "grasp":
            # Policy (`pi0.5`) owns contact grasping inside W_k!
            # Never open/drop if the policy is already holding the container in mid-air.
            if (self._empty_close_steps >= 6 or self._stage_step >= 90) and not (
                o.cmd_gripper < 0 and o.finger >= 0.011 and p[2] > 0.12
            ):
                color = self._cur_target_color()
                why = "empty_close" if self._empty_close_steps >= 6 else "grasp_timeout"
                self.failures.fail(f"grasp_{color}", approach=f"try_{self._stage_step}", why=why)
                xy = self._cur_target_xy()
                k_try = self.failures.count(f"grasp_{color}")
                self._empty_close_steps = 0
                self._stage_step = 0
                if k_try <= 2:
                    yaw = self._target_yaw_deg + (15.0 if k_try == 1 else -15.0)
                    self.ctx.episode.home_quat = _rot_z_quat(self._orig_home_quat, yaw)
                    self.ctx.episode.restore_orientation = True
                    up = np.array([xy[0], xy[1], 0.145])
                    pts = [p.copy()] * 3 + _interp_line(p, up, 0.014) + [up.copy()] * 4
                    return {"name": f"grasp_retry_reset_{color}_yaw{int(yaw)}", "points": pts, "grippers": [1.0] * len(pts)}
                # Deterministic contact grasp fallback around measured top-face yaw
                deltas = [0.0, 20.0, -20.0, 45.0, -45.0, 90.0]
                yaw = self._target_yaw_deg + deltas[(k_try - 3) % len(deltas)]
                self.ctx.episode.home_quat = _rot_z_quat(self._orig_home_quat, yaw)
                self.ctx.episode.restore_orientation = True
                pre = np.array([xy[0], xy[1], 0.135])
                down = np.array([xy[0], xy[1], 0.064])
                pts = [p.copy()] * 2
                grps = [1.0] * 2
                seg_up = _interp_line(p, pre, 0.014)
                pts.extend(seg_up); grps.extend([1.0] * len(seg_up))
                pts.extend([pre.copy()] * 10); grps.extend([1.0] * 10)
                seg_dn = _interp_line(pre, down, 0.010)
                pts.extend(seg_dn); grps.extend([1.0] * len(seg_dn))
                pts.extend([down.copy()] * 9); grps.extend([-1.0] * 9)
                return {"name": f"contact: fallback_grasp_{color}_yaw{int(yaw)}", "points": pts, "grippers": grps}
            return None

        if self.phase == "lift":
            top = np.array([p[0], p[1], 0.21])
            if p[2] < 0.195:
                # Hold briefly at grasp pose so fingers finish clamping tightly before rising
                pts = ([p.copy()] * 3 if p[2] < 0.10 else []) + _interp_line(p, top, 0.009)
                pts.extend([top.copy()] * 6)
                return {"name": f"lift_{self.target_idx}", "points": pts, "grippers": [-1.0] * len(pts)}
            return {"name": f"lift_hold_{self.target_idx}", "points": [top.copy()] * 4, "grippers": [-1.0] * 4}

        if self.phase == "putdown":
            xy = self._cur_target_xy()
            down = np.array([xy[0], xy[1], 0.068])
            up = np.array([xy[0], xy[1], 0.21])
            pts = []
            grps = []
            seg1 = _interp_line(p, down, 0.012)
            pts.extend(seg1); grps.extend([-1.0] * len(seg1))
            pts.extend([down.copy()] * 5); grps.extend([1.0] * 5)
            seg2 = _interp_line(down, up, 0.015)
            pts.extend(seg2); grps.extend([1.0] * len(seg2))
            self._putdown_done = True
            return {"name": f"putdown_{self.target_idx}", "points": pts, "grippers": grps}

        if self.phase == "done":
            top = np.array([p[0], p[1], max(p[2], 0.21)])
            return {"name": "done_hold", "points": [top.copy()] * 6, "grippers": [-1.0] * 6}

        return None

    def update(self, o) -> list[str]:
        ev: list[str] = []
        self._stage_step += 1
        p = np.asarray(o.p, dtype=float)

        # Track containers continuously while arm is in the button/wait phases
        allow_track = self.phase in ("press_btn_0", "press_btn_1", "wait_swaps")
        ev.extend(self.tracker.update(o, allow_track=allow_track))
        self.monitor.update(o, o.step)

        if self.phase in ("press_btn_0", "press_btn_1"):
            idx = 0 if self.phase == "press_btn_0" else 1
            b = self.buttons[idx]
            if float(np.linalg.norm(p[:2] - b[:2])) < 0.035:
                self._btn_min_z[idx] = min(self._btn_min_z[idx], float(p[2]))
            if self._btn_min_z[idx] < 0.032 and p[2] > 0.11:
                self._btn_pressed[idx] = True
                next_phase = "press_btn_1" if idx == 0 else "wait_swaps"
                self._enter(next_phase, ev, note=f"btn{idx}_min_z={self._btn_min_z[idx]:.3f}")
            return ev

        if self.phase == "wait_swaps":
            quiet_ok = self.tracker.initialized and (o.step - self.tracker.last_move_step >= 22)
            time_ok = o.step >= 85
            if (quiet_ok and time_ok and not self.monitor.hold) or o.step >= 360:
                self._refine_target_pose(o)
                if self.log:
                    self.log(f"bus: swaps settled at step {o.step} (yaw={self._target_yaw_deg:+.1f}deg): {self.tracker.summary()}")
                self._enter("approach", ev, note=f"swaps={self.tracker.swaps_seen}")
            return ev

        if self.phase == "approach":
            xy = self._cur_target_xy()
            if (
                not self.monitor.hold
                and self._stage_step >= 3
                and o.finger > 0.032
                and float(np.linalg.norm(p[:2] - xy)) < 0.022
                and 0.120 <= p[2] <= 0.170
            ):
                self._enter("grasp", ev)
            return ev

        if self.phase == "grasp":
            # Measure settled gripper contact on the container (top rim ~0.018m or wider body ~0.028m)
            df = abs(float(o.finger) - self._prev_finger)
            self._prev_finger = float(o.finger)
            settled_grip = (
                (o.cmd_gripper < 0)
                and (0.012 <= o.finger <= 0.032)
                and (df < 0.0020)
                and (p[2] >= 0.045)
            )
            empty_close = (o.cmd_gripper < 0) and (o.finger < 0.008)
            if settled_grip:
                self._grasp_hold_steps += 1
                self._empty_close_steps = 0
            else:
                self._grasp_hold_steps = 0
                if empty_close:
                    self._empty_close_steps += 1
                else:
                    self._empty_close_steps = 0

            if (self._grasp_hold_steps >= 4 and p[2] < 0.115) or (self._grasp_hold_steps >= 4 and p[2] >= 0.135):
                self.failures.success(f"grasp_{self._cur_target_color()}")
                self._enter("lift", ev, note=f"finger={o.finger:.3f} z={p[2]:.3f}")
            return ev

        if self.phase == "lift":
            # Check if container slipped out of gripper
            if o.finger < 0.007 and p[2] > 0.11:
                color = self._cur_target_color()
                self.failures.fail(f"lift_{color}", why="slipped")
                self.tracker.recenter_color(o, color)
                self._enter("approach", ev, note="slipped_during_lift")
                return ev

            if p[2] >= 0.185:
                self._lift_done_steps += 1
                if self._lift_done_steps >= 4:
                    xy = self._cur_target_xy()
                    rev = detect_revealed_cube(o, xy)
                    want = self._cur_target_color()
                    # Guard against empty lift: if no cube is visible AND container is still sitting on table, retry!
                    if rev is None:
                        still_there = any(float(np.linalg.norm(d - xy)) < 0.055 for d in fast_containers(o))
                        if still_there:
                            self.failures.fail(f"lift_{want}", why="container_still_on_table")
                            self.tracker.recenter_color(o, want)
                            self._enter("approach", ev, note="empty_lift_retry")
                            return ev
                    self._verified_colors[self.target_idx] = rev
                    if rev is not None and rev != want:
                        # Self-recovery: revealed cube did not match expected color!
                        ev.append(f"mismatch: expected {want}, revealed {rev} at {xy.round(3).tolist()}")
                        self.tracker.reassign_color_at(xy, rev)
                        # Put back down and retry same target_idx (now pointing to updated container)
                        self._enter("putdown", ev, note=f"wrong_color_{rev}")
                        return ev
                    if self.target_idx + 1 < len(self.targets):
                        self._enter("putdown", ev, note=f"verified={rev}")
                    else:
                        self._enter("done", ev, note=f"final_verified={rev}")
            return ev

        if self.phase == "putdown":
            if self._putdown_done and p[2] > 0.185 and o.finger > 0.030:
                want = self._cur_target_color()
                rev = self._verified_colors.get(self.target_idx)
                if rev is None or rev == want:
                    self.target_idx += 1
                if self.target_idx < len(self.targets):
                    self._refine_target_pose(o)
                    self._enter("approach", ev)
                else:
                    self._enter("done", ev)
            return ev

        return ev

    def ledger(self) -> dict:
        return {
            "phase": self.phase,
            "target_idx": self.target_idx,
            "targets": list(self.targets),
            "buttons": [np.round(b, 3).tolist() for b in self.buttons],
            "btn_pressed": list(self._btn_pressed),
            "verified_colors": dict(self._verified_colors),
            "init_warnings": list(self.init_warnings),
            "tracker": self.tracker.summary(),
            "failures": self.failures.summary(),
            "premises": self.monitor.ledger(),
        }


# --------------------------------------------------------------------------- entry point
def _fallback_parse_targets_vlm(ctx) -> list[str]:
    """Frugal VLM fallback only when regex fails to parse target cube colors."""
    sheet = AnswerSheet(ctx.out, ctx.calls, log=ctx.log, max_calls=ctx.max_calls)
    cands = [{"id": i + 1, "xy": [0.0, 0.0], "colour": c} for i, c in enumerate(("red", "green", "blue"))]
    q = f"Instruction: {ctx.instruction}\nWhich cube color(s) should be picked up in order? Reply with their id(s)."
    ans = sheet.ask(q, cands, ctx.episode.obs.rgb, n_answers=2)
    cmap = {1: "red", 2: "green", 3: "blue"}
    return [cmap[i] for i in (ans.ids or []) if i in cmap]


def build_plus(ctx):
    o0 = ctx.episode.obs
    targets = parse_target_colors(ctx.instruction)
    if not targets:
        ctx.log("bus: regex failed to parse target colors; calling frugal AnswerSheet fallback")
        targets = _fallback_parse_targets_vlm(ctx)
    if not targets:
        raise RuntimeError(f"could not parse target colors from instruction: {ctx.instruction!r}")

    buttons, cubes, warnings = detect_initial_scene(o0)
    ok_init, why_init = ec.all_ok(
        ec.count_plausible(len(buttons), expected=2, what="buttons"),
        ec.colours_found([{"colour": c} for c in cubes.keys()], needed=targets),
    )
    if not ok_init:
        ctx.log(f"bus: initial evidence check warning: {why_init}")
        warnings.extend(why_init)
    if len(buttons) < 2:
        # Geometric fallback to typical button positions if one button was occluded
        if len(buttons) == 1:
            b0 = buttons[0]
            buttons.append(np.array([b0[0], -b0[1]]))
        else:
            buttons = [np.array([-0.20, 0.10]), np.array([-0.20, -0.10])]
        buttons.sort(key=lambda xy: -float(xy[1]))
        warnings.append("buttons_geometric_default")

    ctx.log(
        f"bus: init targets={targets} buttons={[np.round(b, 3).tolist() for b in buttons]} "
        f"cubes={ {k: np.round(v, 3).tolist() for k, v in cubes.items()} } warnings={warnings}"
    )
    return BusField(ctx, buttons, cubes, targets, warnings)
