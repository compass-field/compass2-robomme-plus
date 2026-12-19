"""COMPASS2 Tier-1 (Demo-Only, 0 runtime VLM calls) task field for RoboMME `ButtonUnmaskSwap`.

Task mechanics (dissected offline from all 25 training demos):
  1. At reset (t=0..31), 2 grey buttons (x ~ -0.20, top ~ 0.033 m, area ~ 50 cm^2) and 3 coloured
     cubes (red, green, blue; top ~ 0.033 m, area ~ 13 cm^2) are visible on the table.
  2. At t=32, 3 (easy) or 4 (medium/hard, including 1 empty decoy) opaque grey containers
     (top ~ 0.073 m, area ~ 33 cm^2) appear over the cubes.
  3. Containers perform 1..3 timed pairwise swaps (~t=72..107, 122..157, 172..207).
  4. The robot must press both buttons on the table, then pick up the container hiding target
     colour 1 (and if a second target colour is specified, put container 1 back down and pick up
     the container hiding target colour 2).

Architecture:
  - Zero runtime VLM calls: geometry-first + colour-attribute detection at reset (plus_geo.detect),
    plus a fast (~0.5 ms/step) depth-band container tracker running on every step in update(o).
  - Channel-potential forced primitives for deterministic button pressing, swap-wait hover,
    transit/approach, lift, and putdown.
  - Frozen pi0.5 contact grasping inside tight Workspace W_k (with non-target Bumps on all other
    containers and exact original RoboMME prompt phrasing) so pi0.5 aligns gripper yaw to the
    container handle, backed by FailureCounter retry offsets and slip recovery.
"""
from __future__ import annotations

import re
from typing import Optional

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from field import Bump, Stage, Workspace
from tasks import plus_geo as geo
from tasks.plus_retry import FailureCounter
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="ButtonUnmaskSwap",
    build_plus="tasks.bus_plus:build_plus",
    robot="gripper",
    skill=None,
    opts={"max_model_calls": 0},
)

# Measured oblique front-camera parallax offset (camera looks from +x toward -x):
# raw top-face centroid sits ~6 mm toward +x relative to the physical press/grasp centre.
X_PARALLAX_COMP = -0.006

# Measured kinematic constants from all 25 training demos
BTN_HOVER_Z = 0.155
BTN_PRESS_Z = 0.020
WAIT_HOVER_POS = np.array([-0.18, 0.0, 0.22], dtype=float)
TRANSIT_Z = 0.205
APPROACH_Z = 0.165
GRASP_Z = 0.064
LIFT_Z = 0.215
PUTDOWN_Z = 0.070

# Container handle width: held finger ~ 0.0183 m; empty close < 0.005 m; open ~ 0.040 m
HELD_FINGER_MIN = 0.008
HELD_FINGER_MAX = 0.032
EMPTY_FINGER_MAX = 0.006

RETRY_OFFSETS = (
    (0.0, 0.0),
    (-0.006, 0.0),
    (0.006, 0.0),
    (0.0, -0.006),
    (0.0, 0.006),
)


def parse_bus_goal(instruction: str) -> list[str]:
    """Parse ordered target cube colour names from the ButtonUnmaskSwap instruction."""
    if not instruction:
        return []
    cols = [c.lower() for c in re.findall(r"hiding the (\w+) cube", instruction.lower())]
    if cols:
        return cols
    # Fallback: look for primary colours mentioned after "pick up"
    tail = instruction.lower().split("pick up", 1)[-1]
    return re.findall(r"\b(red|green|blue|yellow|orange|purple|cyan)\b", tail)


def _canonical_cube_colour(col_dict: dict) -> str:
    """Map plus_geo colour_stats dict to canonical cube colour ('red', 'green', 'blue', ...)."""
    name = str(col_dict.get("name", "unknown")).lower()
    if name in ("red", "green", "blue"):
        return name
    h = float(col_dict.get("h", 0.0))
    if h < 45.0 or h >= 315.0:
        return "red"
    if 70.0 <= h < 175.0:
        return "green"
    if 185.0 <= h < 285.0:
        return "blue"
    return name


def _refine_button_xy(world: np.ndarray, rough_xy: np.ndarray, plane: tuple[float, float, float]) -> np.ndarray:
    """Refine button press XY from its top-cap pixels (height in [0.026, 0.045] m)."""
    a, b, c = plane
    fin = np.all(np.isfinite(world), axis=-1)
    h = world[..., 2] - (a * world[..., 0] + b * world[..., 1] + c)
    m = (fin
         & (np.hypot(world[..., 0] - rough_xy[0], world[..., 1] - rough_xy[1]) < 0.05)
         & (h > 0.026) & (h < 0.045))
    if m.sum() >= 5:
        xy = world[m][:, :2].mean(0)
    else:
        xy = np.asarray(rough_xy, dtype=float).copy()
    return np.array([xy[0] + X_PARALLAX_COMP, xy[1]], dtype=float)


def detect_initial_scene(rgb: np.ndarray, depth: np.ndarray, extrinsic: np.ndarray,
                         K: Optional[np.ndarray], q: Optional[np.ndarray],
                         eef: Optional[np.ndarray], finger: float = 0.04) -> dict:
    """Detect buttons, coloured cubes, and table plane on the reset frame (step 0)."""
    fr = geo.Frame(rgb=rgb, depth=depth, extrinsic=extrinsic, K=K, q=q, eef=eef,
                   finger=finger, cam="front", step=0)
    sc = geo.detect(fr)
    world = geo.backproject(depth, extrinsic, K)
    plane = sc.plane

    # Buttons: achromatic, large footprint (> 25 cm^2) or x < -0.10
    raw_btns = [o for o in sc.objects if o.colour.get("achromatic") and (o.area > 0.0025 or o.xy[0] < -0.10)]
    if len(raw_btns) < 2:
        # Fallback: take the two smallest-x objects
        raw_btns = sorted(sc.objects, key=lambda o: o.xy[0])[:2]
    buttons = [_refine_button_xy(world, np.array(o.xy, dtype=float), plane) for o in raw_btns]
    # Deterministic order: +y (right) button first, then -y (left) button (matches demos)
    buttons.sort(key=lambda xy: -xy[1])

    # Coloured cubes: chromatic objects away from buttons
    cubes: dict[str, np.ndarray] = {}
    for o in sc.objects:
        if o in raw_btns:
            continue
        if not o.colour.get("achromatic"):
            cname = _canonical_cube_colour(o.colour)
            cubes[cname] = np.array(o.xy, dtype=float)

    return {"buttons": buttons, "cubes": cubes, "plane": plane, "scene": sc}


def fast_detect_containers(depth: np.ndarray, extrinsic: np.ndarray, K: Optional[np.ndarray],
                           q: Optional[np.ndarray], eef: Optional[np.ndarray], finger: float,
                           btn_xys: list[np.ndarray], plane: tuple[float, float, float] = (0.0, 0.0, 0.0),
                           h_min: float = 0.042, h_max: float = 0.105, top_z: float = 0.062) -> list[dict]:
    """Fast (~0.5 ms) depth-band container detector on the front camera.

    Containers sit at top ~0.073 m whereas buttons and cubes are ~0.033 m. Filtering world
    height to [0.042, 0.105] m isolates containers cleanly and limits robot-capsule masking
    to only a few hundred pixels.
    """
    if depth is None or extrinsic is None:
        return []
    world = geo.backproject(depth, extrinsic, K)
    x_min, x_max, y_min, y_max = -0.12, 0.35, -0.35, 0.35
    a, b, c = plane
    fin = np.all(np.isfinite(world), axis=-1)
    h = world[..., 2] - (a * world[..., 0] + b * world[..., 1] + c)
    inside = (fin
              & (world[..., 0] > x_min) & (world[..., 0] < x_max)
              & (world[..., 1] > y_min) & (world[..., 1] < y_max)
              & (h > h_min) & (h < h_max))
    vi = np.nonzero(inside)
    if len(vi[0]) < 15:
        return []
    pts = world[vi[0], vi[1]]
    hs = h[vi[0], vi[1]]
    keep = np.ones(len(pts), dtype=bool)
    if q is not None and len(np.asarray(q).ravel()) >= 7:
        caps, _ = geo.robot_capsules(np.asarray(q).ravel()[:7], eef, finger, margin=0.015)
        keep &= ~geo._capsule_mask(pts, caps)
    for bxy in btn_xys:
        d2 = (pts[:, 0] - bxy[0]) ** 2 + (pts[:, 1] - bxy[1]) ** 2
        keep &= (d2 > 0.055 ** 2)
    pts = pts[keep]
    hs = hs[keep]
    if len(pts) < 15:
        return []

    cell = 0.004
    nx = int(round((x_max - x_min) / cell))
    ny = int(round((y_max - y_min) / cell))
    ix = np.clip(((pts[:, 0] - x_min) / cell).astype(int), 0, nx - 1)
    iy = np.clip(((pts[:, 1] - y_min) / cell).astype(int), 0, ny - 1)
    occ = np.zeros((nx, ny), dtype=bool)
    hmap = np.zeros((nx, ny), dtype=float)
    occ[ix, iy] = True
    np.maximum.at(hmap, (ix, iy), hs)
    occ = ndimage.binary_closing(occ, iterations=1)
    lab, n = ndimage.label(occ, structure=np.ones((3, 3)))

    out = []
    for i in range(1, n + 1):
        m = lab == i
        area = int(m.sum()) * cell * cell
        if area < 0.0006:
            continue
        if area > 0.0048:
            er = ndimage.binary_erosion(m, iterations=2)
            el, en = ndimage.label(er, structure=np.ones((3, 3)))
            if en >= 2:
                for j in range(1, en + 1):
                    sm = el == j
                    if sm.sum() * cell * cell >= 0.0003:
                        out.append(_component_summary(sm, hmap, x_min, y_min, cell, top_z))
                continue
        out.append(_component_summary(m, hmap, x_min, y_min, cell, top_z))
    return out


def _component_summary(m: np.ndarray, hmap: np.ndarray, x_min: float, y_min: float,
                       cell: float, top_z: float) -> dict:
    cells = np.argwhere(m)
    xy = (cells + 0.5) * cell + np.array([x_min, y_min])
    cen = xy.mean(0)
    hi = m & (hmap >= top_z)
    if hi.sum() >= 3:
        hc = (np.argwhere(hi) + 0.5) * cell + np.array([x_min, y_min])
        top_xy = hc.mean(0)
    else:
        top_xy = cen
    grasp_xy = np.array([top_xy[0] + X_PARALLAX_COMP, top_xy[1]], dtype=float)
    return {
        "xy": cen,
        "top_xy": top_xy,
        "grasp_xy": grasp_xy,
        "top": float(np.quantile(hmap[m], 0.95)),
        "area": float(m.sum() * cell * cell),
    }


class BusTracker:
    """Episode-scoped online container tracker for ButtonUnmaskSwap."""

    def __init__(self, buttons: list[np.ndarray], initial_cubes: dict[str, np.ndarray],
                 plane: tuple[float, float, float], K: Optional[np.ndarray] = None):
        self.buttons = [np.asarray(b, dtype=float) for b in buttons]
        self.initial_cubes = {k: np.asarray(v, dtype=float) for k, v in initial_cubes.items()}
        self.plane = plane
        self.K = K
        self.tracks: dict[int, dict] = {}
        self.bound = False
        self.bound_step: Optional[int] = None
        self.stationary_steps = 0
        self.last_swap_step = -1
        self.swap_steps = 0
        self.held_colour: Optional[str] = None
        self.last_step = -1

    def update(self, step: int, depth: np.ndarray, extrinsic: np.ndarray,
               q: Optional[np.ndarray], eef: Optional[np.ndarray], finger: float) -> None:
        self.last_step = step
        dets = fast_detect_containers(depth, extrinsic, self.K, q, eef, finger,
                                      self.buttons, self.plane)
        if not self.bound:
            if len(dets) >= max(len(self.initial_cubes), 1):
                self._bind_initial(dets, step)
            return

        if not dets:
            self.stationary_steps = 0
            for tr in self.tracks.values():
                tr["missed"] += 1
                tr["vel"] *= 0.5
            return

        # Exclude the currently held container track from detection matching so its lift/occlusion
        # does not corrupt neighbouring tracks.
        active_tids = [tid for tid, tr in self.tracks.items()
                       if self.held_colour is None or tr["color"] != self.held_colour]
        if not active_tids:
            return

        pred = np.array([self.tracks[tid]["top_xy"] + self.tracks[tid]["vel"] for tid in active_tids])
        det_xys = np.array([d["top_xy"] for d in dets])
        cost = np.linalg.norm(pred[:, None, :] - det_xys[None, :, :], axis=2)
        ri, ci = linear_sum_assignment(cost)

        matched = set()
        moving_count = 0
        max_step_move = 0.0
        tcp_xy = np.asarray(eef[:2], dtype=float) if eef is not None else np.array([9.0, 9.0])
        tcp_z = float(eef[2]) if eef is not None and len(eef) >= 3 else 1.0

        for r, c in zip(ri, ci):
            if cost[r, c] < 0.065:
                tid = active_tids[r]
                tr = self.tracks[tid]
                new_top = dets[c]["top_xy"]
                # If the robot TCP is low and directly over this container, skip velocity/position
                # jitter caused by partial arm occlusion.
                if tcp_z < 0.14 and np.linalg.norm(tcp_xy - new_top) < 0.06:
                    tr["missed"] = 0
                    matched.add(tid)
                    continue
                v = new_top - tr["top_xy"]
                mv = float(np.linalg.norm(v))
                max_step_move = max(max_step_move, mv)
                if mv > 0.004:
                    moving_count += 1
                tr["vel"] = 0.7 * v + 0.3 * tr["vel"]
                tr["top_xy"] = new_top.copy()
                tr["grasp_xy"] = dets[c]["grasp_xy"].copy()
                tr["missed"] = 0
                matched.add(tid)

        for tid in active_tids:
            if tid not in matched:
                self.tracks[tid]["missed"] += 1
                self.tracks[tid]["vel"] *= 0.5

        if moving_count >= 2:
            self.last_swap_step = step
            self.swap_steps += 1
            self.stationary_steps = 0
        elif max_step_move < 0.003 and len(matched) == len(active_tids):
            self.stationary_steps += 1
        elif max_step_move >= 0.004:
            self.stationary_steps = 0

    def _bind_initial(self, dets: list[dict], step: int) -> None:
        cube_cols = list(self.initial_cubes.keys())
        col_for_det: dict[int, str] = {}
        if cube_cols:
            cube_xys = np.array([self.initial_cubes[c] for c in cube_cols])
            det_xys = np.array([d["top_xy"] for d in dets])
            cost = np.linalg.norm(cube_xys[:, None, :] - det_xys[None, :, :], axis=2)
            ri, ci = linear_sum_assignment(cost)
            for r, c in zip(ri, ci):
                if cost[r, c] < 0.05:
                    col_for_det[c] = cube_cols[r]
        for i, d in enumerate(dets):
            self.tracks[i] = {
                "top_xy": d["top_xy"].copy(),
                "grasp_xy": d["grasp_xy"].copy(),
                "vel": np.zeros(2, dtype=float),
                "color": col_for_det.get(i),
                "missed": 0,
            }
        self.bound = True
        self.bound_step = step

    def target_xy(self, colour: str) -> Optional[np.ndarray]:
        for tr in self.tracks.values():
            if tr["color"] == colour:
                return tr["grasp_xy"].copy()
        if colour in self.initial_cubes:
            c = self.initial_cubes[colour]
            return np.array([c[0] + X_PARALLAX_COMP, c[1]], dtype=float)
        return None

    def other_container_xys(self, exclude_colour: str) -> list[np.ndarray]:
        return [tr["grasp_xy"].copy() for tr in self.tracks.values() if tr["color"] != exclude_colour]

    def summary(self) -> dict:
        return {
            "bound": self.bound,
            "bound_step": self.bound_step,
            "n_tracks": len(self.tracks),
            "swap_steps": self.swap_steps,
            "last_swap_step": self.last_swap_step,
            "stationary_steps": self.stationary_steps,
            "colours": {
                (tr["color"] or f"decoy_{tid}"): [round(float(tr["grasp_xy"][0]), 4),
                                                  round(float(tr["grasp_xy"][1]), 4)]
                for tid, tr in self.tracks.items()
            },
        }


def _interp_segment(start: np.ndarray, goal: np.ndarray, step_size: float = 0.012,
                    max_pts: int = 16) -> np.ndarray:
    """Linearly interpolate from start to goal with step <= step_size, capped at max_pts."""
    start = np.asarray(start, dtype=float)
    goal = np.asarray(goal, dtype=float)
    dist = float(np.linalg.norm(goal - start))
    if dist < 1e-4:
        return goal[None].copy()
    n_total = max(1, int(np.ceil(dist / step_size)))
    n = min(n_total, max_pts)
    ts = np.arange(1, n + 1, dtype=float) / n_total
    return start[None] + ts[:, None] * (goal - start)[None]


class ButtonUnmaskSwapField:
    """Staged COMPASS2 task field for ButtonUnmaskSwap."""

    def __init__(self, ctx, targets: list[str], tracker: BusTracker):
        self.ctx = ctx
        self.log = ctx.log
        self.instruction = ctx.instruction
        self.targets = list(targets)
        self.tracker = tracker
        self.retry = FailureCounter(reperceive_after=2, give_up_after=4, log=ctx.log)

        # Stage state
        self.phase = "press_btn"
        self.btn_idx = 0
        self.btn_sub = "hover"      # hover -> down -> hold -> up
        self.btn_hold = 0

        self.tgt_idx = 0
        self.lift_hold = 0
        self.put_sub = "down"       # down -> open -> up
        self.put_hold = 0

        # Grasp monitoring counters
        self.grasp_steps = 0
        self.held_streak = 0
        self.empty_streak = 0
        self.grasp_xy = np.zeros(2, dtype=float)
        self.direct_grasp_sub: Optional[str] = None

        self._changed = True
        self._stage = self._make_stage()

    def _current_target_colour(self) -> str:
        return self.targets[min(self.tgt_idx, len(self.targets) - 1)]

    def _current_target_xy(self) -> np.ndarray:
        col = self._current_target_colour()
        xy = self.tracker.target_xy(col)
        if xy is None:
            xy = np.array([0.0, 0.0], dtype=float)
        off = self.retry.next_approach(f"grasp_{self.tgt_idx}", RETRY_OFFSETS)
        if off is None:
            off = (0.0, 0.0)
        return np.array([xy[0] + off[0], xy[1] + off[1]], dtype=float)

    def _make_stage(self) -> Stage:
        if self.phase == "press_btn":
            bxy = self.tracker.buttons[min(self.btn_idx, len(self.tracker.buttons) - 1)]
            g = np.array([bxy[0], bxy[1], BTN_HOVER_Z], dtype=float)
            return Stage(f"press_btn_{self.btn_idx}", g, [0.02, 0.02, 0.03],
                         Workspace(g, 0.02, 0.01), [], prompt=self.instruction, gripper=-1.0)

        if self.phase == "wait_swaps":
            return Stage("wait_swaps", WAIT_HOVER_POS.copy(), [0.02, 0.02, 0.03],
                         Workspace(WAIT_HOVER_POS, 0.02, 0.01), [], prompt=self.instruction, gripper=1.0)

        txy = self._current_target_xy()
        if self.phase == "approach":
            g = np.array([txy[0], txy[1], APPROACH_Z], dtype=float)
            return Stage(f"approach_{self.tgt_idx}", g, [0.02, 0.02, 0.03],
                         Workspace(g, 0.02, 0.01), [], prompt=self.instruction, gripper=1.0, transit_z=TRANSIT_Z)

        if self.phase == "grasp":
            g = np.array([txy[0], txy[1], GRASP_Z], dtype=float)
            bumps = [
                Bump(f"other_{i}", np.array([oxy[0], oxy[1], 0.04]), np.array([0.040, 0.040, 0.085]))
                for i, oxy in enumerate(self.tracker.other_container_xys(self._current_target_colour()))
            ]
            # Tight workspace W_k around target container; pi0.5 has full control for yaw-aligned handle grasp
            return Stage(f"grasp_{self.tgt_idx}", g, [0.02, 0.02, 0.04],
                         Workspace(g, 0.055, 0.22, guard=0.5), bumps,
                         prompt=self.instruction, gripper=1.0, transit_z=TRANSIT_Z)

        if self.phase == "lift":
            g = np.array([self.grasp_xy[0], self.grasp_xy[1], LIFT_Z], dtype=float)
            return Stage(f"lift_{self.tgt_idx}", g, [0.02, 0.02, 0.03],
                         Workspace(g, 0.02, 0.01), [], prompt=self.instruction, gripper=-1.0)

        if self.phase == "putdown":
            g = np.array([self.grasp_xy[0], self.grasp_xy[1], PUTDOWN_Z], dtype=float)
            return Stage(f"putdown_{self.tgt_idx}", g, [0.02, 0.02, 0.03],
                         Workspace(g, 0.02, 0.01), [], prompt=self.instruction, gripper=-1.0)

        # done
        g = np.array([self.grasp_xy[0], self.grasp_xy[1], LIFT_Z], dtype=float)
        return Stage("done", g, [0.02, 0.02, 0.03],
                     Workspace(g, 0.02, 0.01), [], prompt=self.instruction, gripper=-1.0)

    def _transition(self, phase: str) -> None:
        self.phase = phase
        self._changed = True
        self._stage = self._make_stage()

    # ---- runtime interface
    def stage(self) -> Stage:
        return self._stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def forced_plan(self, o) -> Optional[dict]:
        p = np.asarray(o.p, dtype=float)

        if self.phase == "press_btn":
            bxy = self.tracker.buttons[min(self.btn_idx, len(self.tracker.buttons) - 1)]
            hover = np.array([bxy[0], bxy[1], BTN_HOVER_Z])
            down = np.array([bxy[0], bxy[1], BTN_PRESS_Z])
            if self.btn_sub == "hover":
                if np.linalg.norm(p[:2] - bxy) > 0.015 and p[2] < BTN_HOVER_Z - 0.015:
                    pts = _interp_segment(p, np.array([p[0], p[1], BTN_HOVER_Z]), 0.012, 12)
                else:
                    pts = _interp_segment(p, hover, 0.012, 12)
                return {"name": f"btn_{self.btn_idx}_hover", "points": pts, "grippers": [-1.0] * len(pts)}
            if self.btn_sub == "down":
                pts = _interp_segment(p, down, 0.010, 12)
                return {"name": f"btn_{self.btn_idx}_press", "points": pts, "grippers": [-1.0] * len(pts)}
            if self.btn_sub == "hold":
                pts = np.tile(down, (5, 1))
                return {"name": f"btn_{self.btn_idx}_hold", "points": pts, "grippers": [-1.0] * len(pts)}
            if self.btn_sub == "up":
                pts = _interp_segment(p, hover, 0.012, 12)
                grip = 1.0 if self.btn_idx >= len(self.tracker.buttons) - 1 else -1.0
                return {"name": f"btn_{self.btn_idx}_retract", "points": pts, "grippers": [grip] * len(pts)}

        if self.phase == "wait_swaps":
            if np.linalg.norm(p - WAIT_HOVER_POS) > 0.015:
                pts = _interp_segment(p, WAIT_HOVER_POS, 0.012, 12)
            else:
                pts = np.tile(WAIT_HOVER_POS, (6, 1))
            return {"name": "wait_swaps", "points": pts, "grippers": [1.0] * len(pts)}

        if self.phase == "approach":
            txy = self._current_target_xy()
            goal = np.array([txy[0], txy[1], APPROACH_Z])
            if np.linalg.norm(p[:2] - txy) > 0.025 and p[2] < TRANSIT_Z - 0.02:
                pts = _interp_segment(p, np.array([p[0], p[1], TRANSIT_Z]), 0.012, 12)
            elif np.linalg.norm(p[:2] - txy) > 0.025:
                pts = _interp_segment(p, np.array([txy[0], txy[1], max(p[2], TRANSIT_Z)]), 0.012, 12)
            else:
                pts = _interp_segment(p, goal, 0.010, 10)
            return {"name": f"approach_{self.tgt_idx}", "points": pts, "grippers": [1.0] * len(pts)}

        if self.phase == "grasp" and self.direct_grasp_sub is not None:
            # Fallback direct handle grasp only after repeated pi0.5 grasp failures
            txy = self._current_target_xy()
            if self.direct_grasp_sub == "descend":
                pts = _interp_segment(p, np.array([txy[0], txy[1], GRASP_Z]), 0.008, 12)
                return {"name": f"fallback_contact_descend_{self.tgt_idx}", "points": pts,
                        "grippers": [1.0] * len(pts)}
            if self.direct_grasp_sub == "close":
                pts = np.tile(np.array([txy[0], txy[1], GRASP_Z]), (8, 1))
                return {"name": f"fallback_contact_close_{self.tgt_idx}", "points": pts,
                        "grippers": [-1.0] * len(pts)}

        if self.phase == "lift":
            goal = np.array([self.grasp_xy[0], self.grasp_xy[1], LIFT_Z])
            if p[2] < LIFT_Z - 0.012:
                pts = _interp_segment(p, goal, 0.010, 10)
            else:
                pts = np.tile(goal, (6, 1))
            return {"name": f"lift_{self.tgt_idx}", "points": pts, "grippers": [-1.0] * len(pts)}

        if self.phase == "putdown":
            down = np.array([self.grasp_xy[0], self.grasp_xy[1], PUTDOWN_Z])
            up = np.array([self.grasp_xy[0], self.grasp_xy[1], APPROACH_Z])
            if self.put_sub == "down":
                pts = _interp_segment(p, down, 0.010, 12)
                return {"name": f"putdown_{self.tgt_idx}_down", "points": pts, "grippers": [-1.0] * len(pts)}
            if self.put_sub == "open":
                pts = np.tile(down, (8, 1))
                return {"name": f"putdown_{self.tgt_idx}_open", "points": pts, "grippers": [1.0] * len(pts)}
            if self.put_sub == "up":
                pts = _interp_segment(p, up, 0.012, 12)
                return {"name": f"putdown_{self.tgt_idx}_up", "points": pts, "grippers": [1.0] * len(pts)}

        if self.phase == "done":
            goal = np.array([self.grasp_xy[0], self.grasp_xy[1], LIFT_Z])
            pts = np.tile(goal, (8, 1))
            return {"name": "hold_done", "points": pts, "grippers": [-1.0] * len(pts)}

        return None

    def update(self, o) -> list[str]:
        ev: list[str] = []
        p = np.asarray(o.p, dtype=float)
        # Update online container tracker on every step
        self.tracker.update(o.step, o.depth, o.extrinsic, o.q, o.p, o.finger)

        if self.phase == "press_btn":
            bxy = self.tracker.buttons[min(self.btn_idx, len(self.tracker.buttons) - 1)]
            if self.btn_sub == "hover":
                if np.linalg.norm(p[:2] - bxy) < 0.015 and abs(p[2] - BTN_HOVER_Z) < 0.018:
                    self.btn_sub = "down"
                    self._changed = True
            elif self.btn_sub == "down":
                if p[2] <= BTN_PRESS_Z + 0.008:
                    self.btn_sub = "hold"
                    self.btn_hold = 0
                    self._changed = True
            elif self.btn_sub == "hold":
                self.btn_hold += 1
                if self.btn_hold >= 4:
                    self.btn_sub = "up"
                    self._changed = True
            elif self.btn_sub == "up":
                if p[2] >= BTN_HOVER_Z - 0.018:
                    ev.append(f"button {self.btn_idx} pressed")
                    self.btn_idx += 1
                    self.btn_sub = "hover"
                    if self.btn_idx >= len(self.tracker.buttons):
                        self._transition("wait_swaps")
                        ev.append("both buttons pressed -> wait_swaps")
                    else:
                        self._transition("press_btn")
            return ev

        if self.phase == "wait_swaps":
            # Wait until containers are bound, past the 3-swap window (t >= 220), and stationary
            ready_bound = self.tracker.bound or o.step >= 100
            ready_time = o.step >= 220
            ready_still = self.tracker.stationary_steps >= 20 or o.step >= 300
            if ready_bound and ready_time and ready_still:
                if not self.targets:
                    self._transition("done")
                    ev.append("no target colours parsed -> done")
                else:
                    self._transition("approach")
                    ev.append(f"swaps settled at step {o.step} -> approach {self._current_target_colour()}")
            return ev

        if self.phase == "approach":
            txy = self._current_target_xy()
            if np.linalg.norm(p[:2] - txy) < 0.018 and abs(p[2] - APPROACH_Z) < 0.020:
                self.grasp_steps = 0
                self.held_streak = 0
                self.empty_streak = 0
                self._transition("grasp")
                ev.append(f"approached {self._current_target_colour()} at {np.round(txy, 3).tolist()}")
            return ev

        if self.phase == "grasp":
            self.grasp_steps += 1
            txy = self._current_target_xy()

            if self.direct_grasp_sub == "descend" and p[2] <= GRASP_Z + 0.008:
                self.direct_grasp_sub = "close"
                self._changed = True

            # Check for confirmed handle grasp
            near_tgt = np.linalg.norm(p[:2] - txy) < 0.065
            if o.cmd_gripper < 0 and HELD_FINGER_MIN <= o.finger <= HELD_FINGER_MAX and p[2] < 0.11 and near_tgt:
                self.held_streak += 1
                self.empty_streak = 0
            else:
                self.held_streak = 0
                if o.cmd_gripper < 0 and o.finger < EMPTY_FINGER_MAX:
                    self.empty_streak += 1
                else:
                    self.empty_streak = 0

            if self.held_streak >= 4:
                self.grasp_xy = p[:2].copy()
                self.tracker.held_colour = self._current_target_colour()
                self.lift_hold = 0
                self.direct_grasp_sub = None
                self.retry.success(f"grasp_{self.tgt_idx}")
                self._transition("lift")
                ev.append(f"grasped {self._current_target_colour()} (finger={o.finger:.4f})")
                return ev

            # Failure checks: empty close or hover timeout
            failed_why = None
            if self.empty_streak >= 10:
                failed_why = "empty_close"
            elif self.grasp_steps >= 90:
                failed_why = "hover_timeout"

            if failed_why is not None:
                key = f"grasp_{self.tgt_idx}"
                cur_off = self.retry.next_approach(key, RETRY_OFFSETS)
                act = self.retry.fail(key, approach=cur_off, why=failed_why)
                self.grasp_steps = 0
                self.held_streak = 0
                self.empty_streak = 0
                if act == "give_up":
                    # Switch to deterministic direct handle grasp fallback
                    self.direct_grasp_sub = "descend"
                    self._changed = True
                    ev.append(f"grasp_{self.tgt_idx} {failed_why} -> direct fallback")
                else:
                    self.direct_grasp_sub = None
                    self._transition("approach")
                    ev.append(f"grasp_{self.tgt_idx} {failed_why} -> retry approach ({act})")
            return ev

        if self.phase == "lift":
            # Slip check
            if o.finger < EMPTY_FINGER_MAX:
                self.tracker.held_colour = None
                key = f"grasp_{self.tgt_idx}"
                self.retry.fail(key, approach=self.retry.next_approach(key, RETRY_OFFSETS), why="slipped_on_lift")
                self._transition("approach")
                ev.append(f"lift_{self.tgt_idx} slipped -> retry approach")
                return ev
            if p[2] >= LIFT_Z - 0.015:
                self.lift_hold += 1
                if self.lift_hold >= 14:
                    if self.tgt_idx + 1 < len(self.targets):
                        self.put_sub = "down"
                        self.put_hold = 0
                        self._transition("putdown")
                        ev.append(f"lifted {self._current_target_colour()} -> putdown")
                    else:
                        self._transition("done")
                        ev.append(f"lifted final {self._current_target_colour()} -> done")
            return ev

        if self.phase == "putdown":
            if self.put_sub == "down":
                if p[2] <= PUTDOWN_Z + 0.010:
                    self.put_sub = "open"
                    self.put_hold = 0
                    self._changed = True
            elif self.put_sub == "open":
                self.put_hold += 1
                if self.put_hold >= 6 and o.finger >= 0.030:
                    self.tracker.held_colour = None
                    self.put_sub = "up"
                    self._changed = True
            elif self.put_sub == "up":
                if p[2] >= APPROACH_Z - 0.018:
                    ev.append(f"putdown_{self.tgt_idx} complete")
                    self.tgt_idx += 1
                    self._transition("approach")
                    ev.append(f"advancing to target {self.tgt_idx}: {self._current_target_colour()}")
            return ev

        return ev

    def ledger(self) -> dict:
        return {
            "phase": self.phase,
            "btn_idx": self.btn_idx,
            "tgt_idx": self.tgt_idx,
            "targets": list(self.targets),
            "tracker": self.tracker.summary(),
            "retry": self.retry.summary(),
        }


def build_plus(ctx) -> ButtonUnmaskSwapField:
    """Compile the ButtonUnmaskSwap field from the reset observation (0 VLM calls)."""
    targets = parse_bus_goal(ctx.instruction)
    r0 = ctx.reset
    K = r0.get("intrinsics")
    init = detect_initial_scene(
        rgb=r0["rgb"],
        depth=r0["depth"],
        extrinsic=np.asarray(r0["extrinsic"], dtype=float),
        K=K,
        q=r0.get("joints"),
        eef=r0.get("eef"),
        finger=float(r0["finger"]) if r0.get("finger") is not None else 0.04,
    )
    tracker = BusTracker(init["buttons"], init["cubes"], init["plane"], K=K)
    if ctx.log:
        ctx.log(f"bus compile: targets={targets} buttons={[np.round(b, 3).tolist() for b in init['buttons']]} "
                f"cubes={ {k: np.round(v, 3).tolist() for k, v in init['cubes'].items()} }")
    return ButtonUnmaskSwapField(ctx, targets, tracker)
