"""Compass2 Tier-1 (demo-only, 0 runtime VLM calls) task field for RoboMME VideoUnmaskSwap.

VideoUnmaskSwap shows colored cubes on the table at the start of the conditioning video, covers them
(and optionally an empty distractor spot) with identical white containers, and performs 1-3 shell-game
swaps. Execution requires picking up 1 or 2 specified containers in order (for 2-target episodes,
lifting the first container, placing it back down, and then lifting the second).

Pipeline (zero runtime VLM calls):
  1. Conditioning video compilation (`compile_video`):
     - Detects the initial colored cubes and fits the table plane using `plus_geo.detect`.
     - Locates the cover frame where white containers (`h > 0.064 m`) appear over the cubes and
       matches each cube color to its initial container via Hungarian assignment.
     - Tracks all containers (including empty distractors) through every swap frame up to the
       reset frame using top-face height-map centroids (`0.064 < h < 0.11 m`) and constant-velocity
       Hungarian assignment.
  2. Stage machine (`VideoUnmaskSwapField`):
     - `approach`: field-guided free-space transit above the target container, with live RGB-D
       re-localization before entering the grasp workspace.
     - `grasp`: hands contact grasping to frozen `pi0.5` inside a tight workspace `W_k` centered on
       the target container with non-target `Bump`s protecting all other containers. Detects empty
       closes and hover timeouts via `FailureCounter` with XY retry offsets and a deterministic
       contact-grasp fallback after 2 policy failures.
     - `lift`: field-guided vertical lift to `z = 0.215 m` while holding `gripper = -1.0`, with
       slip/drop recovery.
     - `putdown` & `retreat` (2-target episodes only): lowers the first container back to
       `z = 0.072 m`, opens the gripper, retreats to `z = 0.22 m`, and advances to the second target.
     - `done`: holds the final target container aloft at `z = 0.215 m`.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from field import Bump, Stage, Workspace
from tasks.plus_geo import Frame, K_DEFAULT, backproject, detect, robot_mask
from tasks.plus_retry import FailureCounter
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="VideoUnmaskSwap",
    build_plus="tasks.vus_plus:build_plus",
    skill=None,
    opts={"max_model_calls": 0},
)

KNOWN_COLORS = ("red", "green", "blue", "yellow", "orange", "purple", "cyan", "magenta")
CONTAINER_Z_TOP = 0.064        # m above table; isolates the flat top face of the white container
CONTAINER_Z_FALLBACK = 0.052   # m above table; fallback if container height is slightly lower
CONTAINER_Z_MAX = 0.11         # m above table; excludes robot arm when parked/hovering
GRASP_Z = 0.063                # m; expert median grasp Z (0.0624 m across 25 demos)
APPROACH_Z = 0.160             # m; pre-grasp hover height
TRANSIT_Z = 0.220              # m; safe transit height above containers
LIFT_Z = 0.215                 # m; lifted target height (expert maxZ 0.197-0.208 m)
PUTDOWN_Z = 0.072              # m; expert putdown height before release (0.068-0.072 m)
FINGER_HOLD_MIN = 0.011        # m; expert holding finger width is 0.0183 m
FINGER_HOLD_MAX = 0.030        # m
FINGER_EMPTY_MAX = 0.009       # m; empty close is ~0.000 m
FINGER_OPEN_MIN = 0.034        # m; fully open is 0.040 m

RETRY_OFFSETS = (
    (0.0, 0.0),
    (-0.006, 0.0),
    (0.006, 0.0),
    (0.0, -0.006),
    (0.0, 0.006),
    (-0.005, -0.005),
)


def parse_goal(instruction: str) -> list[str]:
    """Extract ordered target cube colors from a VideoUnmaskSwap instruction."""
    text = (instruction or "").lower()
    pat = r"\b(" + "|".join(KNOWN_COLORS) + r")\s+(?:cube|block|object)\b"
    colors = re.findall(pat, text)
    if not colors:
        colors = re.findall(r"hiding the (\w+)", text)
    return colors


def detect_container_tops(
    depth_mm: np.ndarray,
    extrinsic: np.ndarray,
    K: np.ndarray | None = None,
    plane: tuple[float, float, float] = (0.0, 0.0, 0.0),
    z_thresh: float = CONTAINER_Z_TOP,
    z_max: float = CONTAINER_Z_MAX,
    x_range: tuple[float, float] = (-0.44, 0.40),
    y_range: tuple[float, float] = (-0.45, 0.45),
    cell: float = 0.004,
    min_cells: int = 12,
    q: np.ndarray | None = None,
    eef: np.ndarray | None = None,
    finger: float = 0.04,
) -> list[np.ndarray]:
    """Return 2D world centroids of container top faces from a single front depth frame."""
    world = backproject(depth_mm, extrinsic, K)
    h = world[..., 2] - (plane[0] * world[..., 0] + plane[1] * world[..., 1] + plane[2])
    mask = (
        np.isfinite(h)
        & (h > z_thresh)
        & (h < z_max)
        & (world[..., 0] > x_range[0])
        & (world[..., 0] < x_range[1])
        & (world[..., 1] > y_range[0])
        & (world[..., 1] < y_range[1])
    )
    if q is not None and len(np.asarray(q).ravel()) >= 7:
        mask &= ~robot_mask(world, np.asarray(q).ravel()[:7], eef=eef, finger=finger, margin=0.015)
    pts = world[mask]
    if len(pts) < min_cells:
        return []
    nx = int(round((x_range[1] - x_range[0]) / cell))
    ny = int(round((y_range[1] - y_range[0]) / cell))
    grid = np.zeros((nx, ny), dtype=bool)
    ix = np.clip(((pts[:, 0] - x_range[0]) / cell).astype(int), 0, nx - 1)
    iy = np.clip(((pts[:, 1] - y_range[0]) / cell).astype(int), 0, ny - 1)
    grid[ix, iy] = True
    grid = ndimage.binary_closing(grid, iterations=1)
    lab, n = ndimage.label(grid, structure=np.ones((3, 3)))
    out = []
    for i in range(1, n + 1):
        cells = np.argwhere(lab == i)
        if len(cells) < min_cells:
            continue
        xy = (cells + 0.5) * cell + np.array([x_range[0], y_range[0]])
        out.append(xy.mean(axis=0))
    return out


def compile_video(
    demo_rgb: np.ndarray,
    demo_depth: np.ndarray,
    extrinsic: np.ndarray,
    K: np.ndarray | None = None,
    joints: np.ndarray | None = None,
    eef: np.ndarray | None = None,
    gripper: np.ndarray | None = None,
) -> dict:
    """Compile conditioning video + reset frame into tracked container positions per cube color."""
    n_frames = len(demo_depth)
    if n_frames == 0:
        raise RuntimeError("empty conditioning video")
    K_mat = K_DEFAULT if K is None else np.asarray(K, dtype=float)
    E = np.asarray(extrinsic, dtype=float)

    def _q_at(t):
        if joints is None or t >= len(joints):
            return None
        q = np.asarray(joints[t], dtype=float)
        return q if np.all(np.isfinite(q)) else None

    def _eef_at(t):
        if eef is None or t >= len(eef):
            return None
        e = np.asarray(eef[t], dtype=float)
        return e if np.all(np.isfinite(e[:3])) else None

    def _fin_at(t):
        if gripper is None or t >= len(gripper):
            return 0.04
        v = float(np.asarray(gripper[t]).ravel()[0])
        return v if np.isfinite(v) else 0.04

    # 1. Detect initial colored cubes & table plane
    cubes: dict[str, np.ndarray] = {}
    plane = (0.0, 0.0, 0.0)
    plane_set = False
    scan_end = min(n_frames, 25)
    for t in range(0, scan_end, 2):
        fr = Frame(
            rgb=np.asarray(demo_rgb[t]),
            depth=np.asarray(demo_depth[t]),
            extrinsic=E,
            K=K_mat,
            q=_q_at(t),
            eef=_eef_at(t),
            finger=_fin_at(t),
            cam="front",
            step=t,
        )
        sc = detect(fr)
        if not plane_set and sc.plane_inliers > 0.15:
            plane = sc.plane
            plane_set = True
        found = {
            o.colour["name"]: np.asarray(o.xy, dtype=float)
            for o in sc.objects
            if o.kind == "object" and o.top < 0.055 and not o.colour.get("achromatic", False)
        }
        if len(found) >= len(cubes):
            cubes.update(found)
        if len(cubes) >= 3:
            break

    if not cubes:
        raise RuntimeError("no colored cubes detected in initial conditioning frames")

    # 2. Find cover frame where white containers appear over the cubes
    z_thresh = CONTAINER_Z_TOP
    t_cov = None
    init_conts: list[np.ndarray] = []
    for zt in (CONTAINER_Z_TOP, CONTAINER_Z_FALLBACK):
        for t in range(n_frames):
            conts = detect_container_tops(demo_depth[t], E, K_mat, plane, z_thresh=zt)
            if len(conts) >= len(cubes):
                t_cov = t
                init_conts = conts
                z_thresh = zt
                break
        if t_cov is not None:
            break

    if t_cov is None:
        raise RuntimeError("containers never appeared in conditioning video")

    # 3. Assign initial cubes to covering containers via Hungarian matching
    cnames = list(cubes.keys())
    cost0 = np.array([[float(np.linalg.norm(cubes[c] - xy)) for xy in init_conts] for c in cnames])
    ri, ci = linear_sum_assignment(cost0)
    tracks = [{"xy": xy.copy(), "vel": np.zeros(2), "miss": 0, "color": None} for xy in init_conts]
    for r, c in zip(ri, ci):
        if cost0[r, c] < 0.05:
            tracks[c]["color"] = cnames[r]

    # 4. Track all containers through swaps up to the final (reset) frame
    max_step_disp = 0.0
    max_miss = 0
    for t in range(t_cov + 1, n_frames):
        conts = detect_container_tops(demo_depth[t], E, K_mat, plane, z_thresh=z_thresh)
        if not conts:
            for tr in tracks:
                tr["miss"] += 1
                tr["vel"] *= 0.5
                max_miss = max(max_miss, tr["miss"])
            continue
        pred = np.array([tr["xy"] + tr["vel"] for tr in tracks])
        D = np.array(conts)
        cost = np.linalg.norm(pred[:, None] - D[None], axis=2)
        ri, ci = linear_sum_assignment(cost)
        used = set()
        for a, b in zip(ri, ci):
            gate = min(0.05 + 0.008 * tracks[a]["miss"], 0.12)
            if cost[a, b] < gate:
                disp = float(np.linalg.norm(D[b] - tracks[a]["xy"]))
                max_step_disp = max(max_step_disp, disp)
                dt = max(1, tracks[a]["miss"] + 1)
                tracks[a]["vel"] = 0.5 * tracks[a]["vel"] + 0.5 * (D[b] - tracks[a]["xy"]) / dt
                tracks[a]["xy"] = D[b].copy()
                tracks[a]["miss"] = 0
                used.add(a)
        for a, tr in enumerate(tracks):
            if a not in used:
                if tr["miss"] < 5:
                    tr["xy"] = tr["xy"] + tr["vel"]
                tr["vel"] *= 0.5
                tr["miss"] += 1
                max_miss = max(max_miss, tr["miss"])

    color_to_xy = {tr["color"]: tr["xy"].copy() for tr in tracks if tr["color"] is not None}
    all_containers = [tr["xy"].copy() for tr in tracks]
    return {
        "plane": plane,
        "z_thresh": z_thresh,
        "t_cov": t_cov,
        "n_frames": n_frames,
        "n_cubes": len(cubes),
        "n_containers": len(tracks),
        "color_to_xy": color_to_xy,
        "all_containers": all_containers,
        "max_step_disp": round(max_step_disp, 4),
        "max_miss": max_miss,
    }


def _line_plan(start: np.ndarray, waypoints: list[np.ndarray], gripper: float, step: float = 0.008,
               hold: int = 0, max_pts: int = 24) -> tuple[list[np.ndarray], list[float]]:
    """Interpolate a Cartesian polyline with bounded step size."""
    pts: list[np.ndarray] = []
    cur = np.asarray(start, dtype=float).copy()
    for wp in waypoints:
        wp = np.asarray(wp, dtype=float)
        d = float(np.linalg.norm(wp - cur))
        if d > 1e-4:
            n = max(1, int(np.ceil(d / step)))
            for k in range(1, n + 1):
                pts.append(cur + (wp - cur) * (k / n))
                if len(pts) >= max_pts:
                    return pts, [gripper] * len(pts)
            cur = wp.copy()
    for _ in range(hold):
        if len(pts) >= max_pts:
            break
        pts.append(cur.copy())
    if not pts:
        pts.append(cur.copy())
    return pts, [gripper] * len(pts)


class VideoUnmaskSwapField:
    """Compiled task field for VideoUnmaskSwap (1 or 2 sequential container pickups)."""

    def __init__(self, ctx, compiled: dict, targets: list[str], K: np.ndarray | None = None):
        self.ctx = ctx
        self.log = getattr(ctx, "log", None)
        self.compiled = compiled
        self.plane = tuple(compiled["plane"])
        self.z_thresh = float(compiled.get("z_thresh", CONTAINER_Z_TOP))
        self.K = K_DEFAULT if K is None else np.asarray(K, dtype=float)
        self.targets = list(targets)
        self.all_containers = [np.asarray(xy, dtype=float).copy() for xy in compiled["all_containers"]]
        self.target_xys = [np.asarray(compiled["color_to_xy"][c], dtype=float).copy() for c in self.targets]

        self.idx = 0
        self.phase = "approach"
        self._changed = True
        self._retry_after_retreat = False
        self._retry_idx = 0
        self._fallback_grasp_sent = False

        self.hold_steps = 0
        self.empty_steps = 0
        self.grasp_steps = 0
        self.lift_hold_steps = 0
        self.drop_steps = 0
        self.open_steps = 0
        self.stage_steps = 0

        self.counter = FailureCounter(reperceive_after=2, give_up_after=6, log=self.log)
        self._stage = self._make_stage()

    @property
    def cur_color(self) -> str:
        return self.targets[min(self.idx, len(self.targets) - 1)]

    @property
    def cur_xy(self) -> np.ndarray:
        return self.target_xys[min(self.idx, len(self.target_xys) - 1)]

    def _retry_offset(self) -> np.ndarray:
        off = RETRY_OFFSETS[self._retry_idx % len(RETRY_OFFSETS)]
        return np.asarray(off, dtype=float)

    def _grasp_xy(self) -> np.ndarray:
        return self.cur_xy + self._retry_offset()

    def _non_target_bumps(self) -> list[Bump]:
        bumps = []
        txy = self.cur_xy
        for j, cxy in enumerate(self.all_containers):
            if float(np.linalg.norm(cxy - txy)) > 0.05:
                bumps.append(
                    Bump(
                        name=f"container_{j}",
                        centre=np.array([cxy[0], cxy[1], 0.04]),
                        half=np.array([0.045, 0.045, 0.055]),
                        weight=1.0,
                    )
                )
        return bumps

    def _grasp_prompt(self) -> str:
        return f"watch the video carefully, then pick up the container hiding the {self.cur_color} cube"

    def _make_stage(self) -> Stage:
        xy = self.cur_xy
        gxy = self._grasp_xy()
        name = f"{self.phase}_{self.idx}" if self.phase != "done" else "done"
        prompt = self._grasp_prompt()
        if self.phase == "approach":
            g = np.array([xy[0], xy[1], APPROACH_Z])
            return Stage(name, g, [0.02, 0.02, 0.025], Workspace(g, 0.03, 0.20),
                         self._non_target_bumps(), prompt=prompt, gripper=1.0, transit_z=TRANSIT_Z)
        if self.phase == "grasp":
            g = np.array([gxy[0], gxy[1], GRASP_Z])
            return Stage(name, g, [0.015, 0.015, 0.02], Workspace(g, 0.055, 0.21, guard=0.15),
                         self._non_target_bumps(), prompt=prompt, gripper=1.0, transit_z=TRANSIT_Z)
        if self.phase == "lift":
            g = np.array([xy[0], xy[1], LIFT_Z])
            return Stage(name, g, [0.02, 0.02, 0.02], Workspace(g, 0.05, 0.26),
                         [], prompt=prompt, gripper=-1.0, transit_z=TRANSIT_Z)
        if self.phase == "putdown":
            g = np.array([xy[0], xy[1], PUTDOWN_Z])
            return Stage(name, g, [0.02, 0.02, 0.02], Workspace(g, 0.05, 0.25),
                         [], prompt=prompt, gripper=-1.0, transit_z=TRANSIT_Z)
        if self.phase == "retreat":
            g = np.array([xy[0], xy[1], TRANSIT_Z])
            return Stage(name, g, [0.02, 0.02, 0.02], Workspace(g, 0.05, 0.26),
                         [], prompt=prompt, gripper=1.0, transit_z=TRANSIT_Z)
        # done
        g = np.array([xy[0], xy[1], LIFT_Z])
        return Stage("done", g, [0.02, 0.02, 0.02], Workspace(g, 0.05, 0.26),
                     [], prompt=prompt, gripper=-1.0, transit_z=TRANSIT_Z)

    def _set_phase(self, phase: str):
        self.phase = phase
        self.hold_steps = 0
        self.empty_steps = 0
        self.grasp_steps = 0
        self.lift_hold_steps = 0
        self.drop_steps = 0
        self.open_steps = 0
        self.stage_steps = 0
        self._fallback_grasp_sent = False
        self._stage = self._make_stage()
        self._changed = True

    def _relocalize(self, o) -> bool:
        """Refine current target container XY from live front RGB-D when arm is elevated."""
        if getattr(o, "depth", None) is None or getattr(o, "extrinsic", None) is None:
            return False
        eef = np.concatenate([np.asarray(o.p, dtype=float), np.asarray(getattr(o, "rpy", np.zeros(3)), dtype=float)])
        conts = detect_container_tops(
            o.depth,
            o.extrinsic,
            self.K,
            self.plane,
            z_thresh=self.z_thresh,
            q=getattr(o, "q", None),
            eef=eef,
            finger=float(getattr(o, "finger", 0.04)),
        )
        if not conts:
            return False
        cur = self.cur_xy
        dists = [float(np.linalg.norm(c - cur)) for c in conts]
        best = int(np.argmin(dists))
        if dists[best] < 0.05:
            old = cur.copy()
            new = conts[best].copy()
            self.target_xys[self.idx] = new
            # Update matching entry in all_containers
            for j, cxy in enumerate(self.all_containers):
                if float(np.linalg.norm(cxy - old)) < 0.03:
                    self.all_containers[j] = new.copy()
                    break
            return True
        return False

    # ---- runtime interface ----
    def stage(self) -> Stage:
        return self._stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def gripper(self, o, cmd: float) -> float:
        if self.phase in ("approach", "retreat"):
            return 1.0
        if self.phase in ("lift", "done"):
            return -1.0
        if self.phase == "putdown":
            return -1.0 if float(o.p[2]) > PUTDOWN_Z + 0.008 else 1.0
        return cmd

    def forced_plan(self, o):
        p = np.asarray(o.p, dtype=float)
        xy = self.cur_xy
        if self.phase == "approach":
            wps = []
            hdist = float(np.linalg.norm(p[:2] - xy))
            if hdist > 0.04 and p[2] < TRANSIT_Z - 0.02:
                wps.append(np.array([p[0], p[1], TRANSIT_Z]))
            if hdist > 0.025:
                wps.append(np.array([xy[0], xy[1], max(p[2], TRANSIT_Z)]))
            wps.append(np.array([xy[0], xy[1], APPROACH_Z]))
            pts, grips = _line_plan(p, wps, gripper=1.0, step=0.010, hold=2, max_pts=24)
            return {"name": f"approach_{self.idx}", "points": pts, "grippers": grips}

        if self.phase == "grasp":
            # Policy performs contact grasping inside W_k; only use deterministic fallback after >=2 failures
            if self.counter.count(self.cur_color) >= 2 and not self._fallback_grasp_sent:
                self._fallback_grasp_sent = True
                gxy = self._grasp_xy()
                pts1, g1 = _line_plan(p, [np.array([gxy[0], gxy[1], 0.12]), np.array([gxy[0], gxy[1], GRASP_Z])],
                                      gripper=1.0, step=0.008, hold=2, max_pts=20)
                end_p = pts1[-1]
                pts2 = [end_p.copy() for _ in range(12)]
                g2 = [-1.0] * 12
                return {"name": f"contact: grasp fallback {self.idx}", "points": pts1 + pts2, "grippers": g1 + g2}
            return None

        if self.phase == "lift":
            pts, grips = _line_plan(p, [np.array([p[0], p[1], LIFT_Z])], gripper=-1.0, step=0.008, hold=6, max_pts=24)
            return {"name": f"lift_{self.idx}", "points": pts, "grippers": grips}

        if self.phase == "putdown":
            if p[2] > PUTDOWN_Z + 0.008:
                pts, grips = _line_plan(p, [np.array([xy[0], xy[1], PUTDOWN_Z])], gripper=-1.0, step=0.008, max_pts=20)
                return {"name": f"putdown_{self.idx}", "points": pts, "grippers": grips}
            pts = [p.copy() for _ in range(8)]
            return {"name": f"release_{self.idx}", "points": pts, "grippers": [1.0] * 8}

        if self.phase == "retreat":
            pts, grips = _line_plan(p, [np.array([p[0], p[1], TRANSIT_Z])], gripper=1.0, step=0.010, hold=2, max_pts=20)
            return {"name": f"retreat_{self.idx}", "points": pts, "grippers": grips}

        # done: hold container aloft
        pts, grips = _line_plan(p, [np.array([xy[0], xy[1], LIFT_Z])], gripper=-1.0, step=0.006, hold=12, max_pts=16)
        return {"name": "hold_done", "points": pts, "grippers": grips}

    def update(self, o) -> list[str]:
        ev: list[str] = []
        p = np.asarray(o.p, dtype=float)
        fin = float(o.finger)
        cmd = float(o.cmd_gripper)
        self.stage_steps += 1

        if self.phase == "approach":
            if float(np.linalg.norm(p[:2] - self.cur_xy)) < 0.025 and p[2] <= APPROACH_Z + 0.018 and fin >= FINGER_OPEN_MIN:
                if self._relocalize(o):
                    ev.append(f"relocalized {self.cur_color} -> {np.round(self.cur_xy, 3).tolist()}")
                self._set_phase("grasp")
                ev.append(f"approach_{self.idx} done -> grasp_{self.idx} ({self.cur_color})")
            return ev

        if self.phase == "grasp":
            self.grasp_steps += 1
            if cmd < 0 and FINGER_HOLD_MIN <= fin <= FINGER_HOLD_MAX:
                self.hold_steps += 1
                self.empty_steps = 0
            elif cmd < 0 and fin < FINGER_EMPTY_MAX:
                self.empty_steps += 1
                self.hold_steps = 0
            else:
                self.hold_steps = 0
                self.empty_steps = 0

            if self.hold_steps >= 6:
                self._set_phase("lift")
                ev.append(f"grasp_{self.idx} confirmed (fin={fin:.4f}) -> lift_{self.idx}")
                return ev

            if self.empty_steps >= 8 or self.grasp_steps >= 95:
                why = "empty_close" if self.empty_steps >= 8 else "hover_timeout"
                self.counter.fail(self.cur_color, approach=f"off_{self._retry_idx}", why=why)
                self._retry_after_retreat = True
                self._set_phase("retreat")
                ev.append(f"grasp_{self.idx} retry ({why}) -> retreat")
            return ev

        if self.phase == "lift":
            if fin < FINGER_EMPTY_MAX:
                self.drop_steps += 1
                self.lift_hold_steps = 0
            else:
                self.drop_steps = 0
                if p[2] >= 0.195 and FINGER_HOLD_MIN <= fin <= FINGER_HOLD_MAX:
                    self.lift_hold_steps += 1

            if self.drop_steps >= 6:
                self.counter.fail(self.cur_color, approach=f"lift_{self._retry_idx}", why="dropped_during_lift")
                self._retry_after_retreat = True
                self._set_phase("retreat")
                ev.append(f"lift_{self.idx} dropped -> retreat and retry")
                return ev

            if self.lift_hold_steps >= 8:
                self.counter.success(self.cur_color)
                if self.idx >= len(self.targets) - 1:
                    self._set_phase("done")
                    ev.append(f"lift_{self.idx} complete -> done")
                else:
                    self._set_phase("putdown")
                    ev.append(f"lift_{self.idx} complete -> putdown_{self.idx}")
            return ev

        if self.phase == "putdown":
            if p[2] <= PUTDOWN_Z + 0.012 and fin >= FINGER_OPEN_MIN:
                self.open_steps += 1
            else:
                self.open_steps = 0
            if self.open_steps >= 4:
                self._retry_after_retreat = False
                self._set_phase("retreat")
                ev.append(f"putdown_{self.idx} released -> retreat")
            return ev

        if self.phase == "retreat":
            if p[2] >= 0.195 and fin >= FINGER_OPEN_MIN:
                if self._retry_after_retreat:
                    self._retry_after_retreat = False
                    self._retry_idx += 1
                    if self._relocalize(o):
                        ev.append(f"relocalized {self.cur_color} -> {np.round(self.cur_xy, 3).tolist()}")
                    self._set_phase("approach")
                    ev.append(f"retreat done -> retry approach_{self.idx} (off={self._retry_idx})")
                else:
                    self.idx += 1
                    self._retry_idx = 0
                    if self._relocalize(o):
                        ev.append(f"relocalized {self.cur_color} -> {np.round(self.cur_xy, 3).tolist()}")
                    self._set_phase("approach")
                    ev.append(f"retreat done -> next target {self.idx} ({self.cur_color})")
            return ev

        return ev

    def ledger(self) -> dict:
        return {
            "task": "VideoUnmaskSwap",
            "phase": self.phase,
            "idx": self.idx,
            "targets": list(self.targets),
            "target_xys": [np.round(xy, 4).tolist() for xy in self.target_xys],
            "compiled": {
                "t_cov": self.compiled["t_cov"],
                "n_cubes": self.compiled["n_cubes"],
                "n_containers": self.compiled["n_containers"],
                "max_step_disp": self.compiled["max_step_disp"],
                "max_miss": self.compiled["max_miss"],
            },
            "retries": self.counter.summary(),
        }


def build_plus(ctx):
    """Build VideoUnmaskSwapField from the conditioning video dump and reset packet (0 VLM calls)."""
    targets = parse_goal(ctx.instruction)
    if not targets:
        raise RuntimeError(f"could not parse target cube colors from instruction: {ctx.instruction!r}")

    npz_path = Path(ctx.dump) / "demo.npz"
    if not npz_path.exists():
        raise RuntimeError(f"conditioning video dump missing: {npz_path}")

    data = np.load(npz_path)
    demo_rgb = data["rgb"]
    demo_depth = data["depth"]
    joints = data["joints"] if "joints" in data else None
    eef = data["eef"] if "eef" in data else None
    gripper = data["gripper"] if "gripper" in data else None

    extrinsic = np.asarray(ctx.reset["extrinsic"], dtype=float)
    K = ctx.reset.get("intrinsics")
    compiled = compile_video(demo_rgb, demo_depth, extrinsic, K=K, joints=joints, eef=eef, gripper=gripper)

    missing = [c for c in targets if c not in compiled["color_to_xy"]]
    if missing:
        raise RuntimeError(f"tracked colors {sorted(compiled['color_to_xy'])} missing requested {missing}")

    if ctx.log:
        ctx.log(
            f"VideoUnmaskSwap compiled: targets={targets} t_cov={compiled['t_cov']} "
            f"containers={compiled['n_containers']} pos={ {c: np.round(compiled['color_to_xy'][c], 3).tolist() for c in targets} }"
        )
    return VideoUnmaskSwapField(ctx, compiled, targets, K=K)
