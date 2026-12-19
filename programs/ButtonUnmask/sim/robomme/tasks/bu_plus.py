"""Compass2 Tier 1 (demo-only, zero VLM calls) task field for RoboMME `ButtonUnmask`.

Task mechanics (dissected offline from all 25 training demos):
  1. At reset (t=0, video_len=0), 4 objects are visible on the table: 1 grey button
     (area ~45-56 cm^2, top ~0.033 m) and 3 saturated cubes (red, green, blue; area
     ~11-15 cm^2, top ~0.034 m).
  2. At t=32, identical grey containers (top ~0.073 m, rotated top handles) appear over
     the 3 cubes (plus 0-3 empty distractor containers in medium/hard episodes).
  3. The instruction asks to first press the button, then pick up the container hiding
     one target cube (easy/medium), and finally put it back down and pick up another
     container hiding a second target cube (hard).

Design:
  - Explicit episode-scoped program memory built at reset from `plus_geo.detect` (0 VLM
    calls, $0 API cost).
  - Button press via channel-potential / Cartesian press after t>=35 (falls back to pi0.5
    in Workspace W_k if `COMPASS_FIELD_CONTACT=0`).
  - Collision-free transit, vertical lift, and putdown via channel-potential stages and
    non-target Bumps (including empty distractor containers discovered after t>=36).
  - Contact grasping of each rotated container handle is handed to frozen `pi0.5` inside
    a tight Workspace W_k (r=5.5 cm) with the original RoboMME instruction phrasing,
    guarded by `FailureCounter` retry offsets for empty closes and hover timeouts.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from field import Bump, Stage, Workspace
from tasks import plus_geo as geo
from tasks.plus_retry import FailureCounter
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="ButtonUnmask",
    build_plus="tasks.bu_plus:build_plus",
    skill=None,
    opts={"max_model_calls": 0},
)

# Canonical cube hues (degrees) for fallback hue assignment under shifted lighting.
_CANONICAL_HUES = {"red": 0.0, "green": 120.0, "blue": 240.0}

# Small XY retry offsets (metres) when pi0.5 misses a container handle.
RETRY_OFFSETS = [
    (0.0, 0.0),
    (-0.008, 0.0),
    (0.008, 0.0),
    (0.0, 0.008),
    (0.0, -0.008),
    (-0.006, 0.006),
    (0.006, -0.006),
]


# --------------------------------------------------------------------------------------
# Instruction parsing & t=0 geometry-first perception
# --------------------------------------------------------------------------------------
def parse_instruction(instruction: str) -> list[str]:
    """Extract ordered target cube colours from the ButtonUnmask instruction."""
    text = (instruction or "").lower()
    cols = re.findall(r"\b(red|green|blue|yellow|orange|purple|cyan|magenta)\s+cube\b", text)
    if not cols:
        cols = re.findall(r"\b(red|green|blue)\b", text)
    return cols


def _hue_dist(h1: float, h2: float) -> float:
    d = abs(float(h1) - float(h2)) % 360.0
    return min(d, 360.0 - d)


def _top_face_xy(frame: geo.Frame, scene: geo.Scene, obj: geo.GeoObject, frac: float = 0.90) -> np.ndarray:
    """World XY centroid of an object's top-face pixels (reduces oblique camera bias)."""
    if scene.labels is not None and frame.depth is not None and frame.extrinsic is not None:
        world = geo.backproject(frame.depth, frame.extrinsic, frame.K)
        plane = scene.plane
        h = world[..., 2] - (plane[0] * world[..., 0] + plane[1] * world[..., 1] + plane[2])
        mask = (scene.labels == obj.id) & np.all(np.isfinite(world), axis=-1) & (h >= frac * obj.top)
        if int(mask.sum()) >= 4:
            return np.asarray(world[mask, :2].mean(axis=0), dtype=float)
    return np.asarray(obj.xy, dtype=float)


def detect_initial_scene(frame: geo.Frame) -> dict:
    """Detect the button and the 3 coloured cubes from the t=0 front RGB-D frame.

    Returns a dict with:
        button_xy: (2,) float array or None
        button_top: float
        cubes: dict[color_name -> (2,) float array]
        scene: geo.Scene
    """
    scene = geo.detect(frame)
    objs = list(scene.objects)
    if not objs:
        return {"button_xy": None, "button_top": 0.033, "cubes": {}, "scene": scene}

    # 1. Identify the button: achromatic or largest footprint (button ~50 cm^2 vs cube ~13 cm^2).
    btn_cands = [o for o in objs if o.area > 0.0025 or o.colour.get("achromatic", False)]
    btn = max(btn_cands, key=lambda o: o.area) if btn_cands else max(objs, key=lambda o: o.area)
    button_xy = _top_face_xy(frame, scene, btn, frac=0.90)
    button_top = float(btn.top)

    # 2. Identify the coloured cubes from the remaining objects.
    rem = [o for o in objs if o.id != btn.id]
    cubes: dict[str, np.ndarray] = {}
    used_ids: set[int] = set()
    for o in rem:
        cname = o.colour.get("name", "")
        if cname in _CANONICAL_HUES and cname not in cubes:
            cubes[cname] = np.asarray(o.xy, dtype=float)
            used_ids.add(o.id)

    # Fallback: optimal 1-to-1 hue assignment if any primary colour wasn't matched by name.
    missing = [c for c in ("red", "green", "blue") if c not in cubes]
    leftover = [o for o in rem if o.id not in used_ids]
    if missing and leftover:
        cost = np.zeros((len(missing), len(leftover)), dtype=float)
        for i, cname in enumerate(missing):
            for j, o in enumerate(leftover):
                cost[i, j] = _hue_dist(o.colour.get("h", 0.0), _CANONICAL_HUES[cname])
        ri, ci = linear_sum_assignment(cost)
        for i, j in zip(ri, ci):
            if cost[i, j] < 65.0:
                cubes[missing[i]] = np.asarray(leftover[j].xy, dtype=float)

    return {
        "button_xy": button_xy,
        "button_top": button_top,
        "cubes": cubes,
        "scene": scene,
    }


def _frame_from_reset(ctx) -> geo.Frame:
    """Build a plus_geo.Frame from PlusContext.reset (falling back to dump files if needed)."""
    r = ctx.reset or {}
    rgb = r.get("rgb")
    depth = r.get("depth")
    ext = r.get("extrinsic")
    K = r.get("intrinsics")
    q = r.get("joints")
    eef = r.get("eef")
    finger = r.get("finger")
    if depth is None and ctx.dump is not None and (Path(ctx.dump) / "depth.npy").exists():
        depth = np.load(Path(ctx.dump) / "depth.npy")
    if rgb is None and ctx.dump is not None and (Path(ctx.dump) / "front.png").exists():
        from PIL import Image
        rgb = np.asarray(Image.open(Path(ctx.dump) / "front.png"))
    return geo.Frame(
        rgb=None if rgb is None else np.asarray(rgb),
        depth=None if depth is None else np.asarray(depth),
        extrinsic=None if ext is None else np.asarray(ext, dtype=float),
        K=None if K is None else np.asarray(K, dtype=float),
        q=None if q is None else np.asarray(q, dtype=float),
        eef=None if eef is None else np.asarray(eef, dtype=float),
        finger=0.04 if finger is None else float(finger),
        cam="front",
        step=0,
    )


def _frame_from_demo0(ctx) -> geo.Frame | None:
    """Fallback: read frame 0 from dump/demo.npz if reset had cubes already covered."""
    if ctx.dump is None:
        return None
    npz_path = Path(ctx.dump) / "demo.npz"
    if not npz_path.exists():
        return None
    data = np.load(npz_path)
    if len(data["rgb"]) == 0:
        return None
    r = ctx.reset or {}
    ext = r.get("extrinsic")
    K = r.get("intrinsics")
    g0 = data["gripper"][0] if "gripper" in data else [0.04]
    f0 = float(np.asarray(g0).ravel()[0])
    if not math.isfinite(f0):
        f0 = 0.04
    q0 = data["joints"][0] if "joints" in data else None
    if q0 is not None and not np.all(np.isfinite(q0)):
        q0 = None
    eef0 = data["eef"][0] if "eef" in data else None
    if eef0 is not None and not np.all(np.isfinite(eef0)):
        eef0 = None
    return geo.Frame(
        rgb=np.asarray(data["rgb"][0]),
        depth=np.asarray(data["depth"][0]),
        extrinsic=None if ext is None else np.asarray(ext, dtype=float),
        K=None if K is None else np.asarray(K, dtype=float),
        q=q0,
        eef=eef0,
        finger=f0,
        cam="front",
        step=0,
    )


# --------------------------------------------------------------------------------------
# Cartesian path builder for channel-potential transit / press / lift / putdown
# --------------------------------------------------------------------------------------
def _lerp_segment(p0: np.ndarray, p1: np.ndarray, step: float = 0.010) -> list[np.ndarray]:
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    dist = float(np.linalg.norm(p1 - p0))
    n = max(int(math.ceil(dist / max(step, 1e-4))), 1)
    return [p0 + (p1 - p0) * (k / n) for k in range(1, n + 1)]


def _build_plan(name: str, start: np.ndarray, segments: list[tuple[np.ndarray, float, float, int]]) -> dict:
    """Build a forced_plan dict from [(target_xyz, gripper, step_m, dwell_steps), ...]."""
    pts: list[np.ndarray] = []
    grips: list[float] = []
    cur = np.asarray(start, dtype=float).copy()
    for tgt, grip, step_m, dwell in segments:
        tgt = np.asarray(tgt, dtype=float)
        if float(np.linalg.norm(tgt - cur)) > 1e-4:
            seg = _lerp_segment(cur, tgt, step=step_m)
            pts.extend(seg)
            grips.extend([float(grip)] * len(seg))
            cur = seg[-1].copy()
        for _ in range(int(dwell)):
            pts.append(cur.copy())
            grips.append(float(grip))
    return {"name": name, "points": np.asarray(pts, dtype=float), "grippers": grips}


# --------------------------------------------------------------------------------------
# Task Field
# --------------------------------------------------------------------------------------
class ButtonUnmaskField:
    """Stage machine and potential field for RoboMME ButtonUnmask."""

    def __init__(self, ctx, button_xy: np.ndarray, button_top: float, cubes: dict[str, np.ndarray],
                 targets: list[str]):
        self.ctx = ctx
        self.log = getattr(ctx, "log", None)
        self.instruction = getattr(ctx, "instruction", "") or ""
        self.button_xy = np.asarray(button_xy, dtype=float).reshape(2)
        self.button_top = float(button_top)
        self.cubes = {k: np.asarray(v, dtype=float).reshape(2) for k, v in cubes.items()}
        self.targets = list(targets)

        # Known container positions (starts with the 3 cube locations; augmented after t>=36
        # when empty distractor containers appear).
        self.containers: list[np.ndarray] = [v.copy() for v in self.cubes.values()]
        self._containers_scanned = False
        self._wrist_refined: set[int] = set()

        # State machine
        self.phase = "approach_button"
        self.target_idx = 0
        self._changed = True
        self._phase_steps = 0
        self._plan_issued = False

        # Button press tracking
        self._btn_low_steps = 0
        self._btn_pressed = False

        # Grasp / lift / retry tracking
        self.fc = FailureCounter(reperceive_after=2, give_up_after=6, log=self.log)
        self._approach_idx = 0
        self._retry_offset = np.zeros(2, dtype=float)
        self._held_steps = 0
        self._empty_close_steps = 0
        self._slip_steps = 0
        self._high_steps = 0

        self._stage = self._make_stage()

    # ---- helpers
    def _say(self, msg: str):
        if self.log:
            try:
                self.log(f"  [bu] {msg}")
            except Exception:  # noqa: BLE001
                pass

    def _current_color(self) -> str:
        idx = min(self.target_idx, len(self.targets) - 1)
        return self.targets[idx]

    def _base_target_xy(self) -> np.ndarray:
        return self.cubes[self._current_color()]

    def _current_target_xy(self) -> np.ndarray:
        return self._base_target_xy() + self._retry_offset

    def _set_phase(self, new_phase: str):
        self.phase = new_phase
        self._changed = True
        self._phase_steps = 0
        self._plan_issued = False
        self._held_steps = 0
        self._empty_close_steps = 0
        self._slip_steps = 0
        self._high_steps = 0
        self._stage = self._make_stage()

    def _non_target_bumps(self, target_xy: np.ndarray, include_button: bool = True) -> list[Bump]:
        """Build non-target repulsive ellipsoids around every other container and the button."""
        bumps: list[Bump] = []
        if include_button and float(np.linalg.norm(self.button_xy - target_xy)) > 0.06:
            bumps.append(
                Bump("button", np.array([self.button_xy[0], self.button_xy[1], 0.025]),
                     np.array([0.045, 0.045, 0.06]), weight=1.0)
            )
        for i, cxy in enumerate(self.containers):
            if float(np.linalg.norm(cxy - target_xy)) > 0.06:
                bumps.append(
                    Bump(f"container_{i}", np.array([cxy[0], cxy[1], 0.045]),
                         np.array([0.045, 0.045, 0.10]), weight=1.0)
                )
        return bumps

    def _make_stage(self) -> Stage:
        bx, by = float(self.button_xy[0]), float(self.button_xy[1])
        if self.phase == "approach_button":
            g = np.array([bx, by, 0.15])
            return Stage(
                name="approach_button",
                goal=g,
                sigma=np.array([0.02, 0.02, 0.03]),
                workspace=Workspace(g, radius=0.04, z_max=0.22),
                bumps=self._non_target_bumps(self.button_xy, include_button=False),
                prompt=self.instruction,
                gripper=1.0,
                transit_z=0.22,
            )
        if self.phase == "press_button":
            g = np.array([bx, by, 0.024])
            return Stage(
                name="press_button",
                goal=g,
                sigma=np.array([0.015, 0.015, 0.02]),
                workspace=Workspace(g, radius=0.045, z_max=0.19),
                bumps=self._non_target_bumps(self.button_xy, include_button=False),
                prompt=self.instruction,
                gripper=-1.0,
                transit_z=0.20,
            )

        tx, ty = float(self._current_target_xy()[0]), float(self._current_target_xy()[1])
        idx = self.target_idx
        bumps = self._non_target_bumps(np.array([tx, ty]), include_button=True)

        if self.phase == "approach_container":
            g = np.array([tx, ty, 0.19])
            return Stage(
                name=f"approach_{idx}",
                goal=g,
                sigma=np.array([0.02, 0.02, 0.03]),
                workspace=Workspace(g, radius=0.04, z_max=0.23),
                bumps=bumps,
                prompt=self.instruction,
                gripper=1.0,
                transit_z=0.22,
            )
        if self.phase == "grasp_container":
            g = np.array([tx, ty, 0.064])
            return Stage(
                name=f"grasp_{idx}",
                goal=g,
                sigma=np.array([0.02, 0.02, 0.03]),
                workspace=Workspace(g, radius=0.055, z_max=0.23, guard=0.25),
                bumps=bumps,
                prompt=self.instruction,
                gripper=1.0,
                transit_z=0.21,
            )
        if self.phase == "lift_container":
            g = np.array([tx, ty, 0.21])
            return Stage(
                name=f"lift_{idx}",
                goal=g,
                sigma=np.array([0.02, 0.02, 0.02]),
                workspace=Workspace(g, radius=0.05, z_max=0.26),
                bumps=bumps,
                prompt=self.instruction,
                gripper=-1.0,
                transit_z=0.22,
            )
        if self.phase == "putdown_container":
            bx0, by0 = float(self._base_target_xy()[0]), float(self._base_target_xy()[1])
            g = np.array([bx0, by0, 0.072])
            return Stage(
                name=f"putdown_{idx}",
                goal=g,
                sigma=np.array([0.02, 0.02, 0.02]),
                workspace=Workspace(g, radius=0.05, z_max=0.24),
                bumps=bumps,
                prompt=self.instruction,
                gripper=1.0,
                transit_z=0.21,
            )
        # "done"
        g = np.array([tx, ty, 0.21])
        return Stage(
            name="done",
            goal=g,
            sigma=np.array([0.02, 0.02, 0.02]),
            workspace=Workspace(g, radius=0.05, z_max=0.26),
            bumps=bumps,
            prompt=self.instruction,
            gripper=-1.0,
            transit_z=0.22,
        )

    def _scan_containers(self, o):
        """After containers appear (step >= 36), discover all containers for non-target bumps."""
        if self._containers_scanned or o.step < 36 or o.p[2] < 0.13:
            return
        if o.depth is None or o.extrinsic is None:
            return
        sc = geo.detect(geo.frame_from_obs(o, "front"))
        found = []
        for obj in sc.objects:
            xy = np.asarray(obj.xy, dtype=float)
            if float(np.linalg.norm(xy - self.button_xy)) < 0.045:
                continue
            if obj.top >= 0.055:  # containers are ~0.073 m tall
                found.append(xy)
        if len(found) >= 3:
            for xy in found:
                if all(float(np.linalg.norm(xy - c)) > 0.045 for c in self.containers):
                    self.containers.append(xy)
            self._containers_scanned = True
            self._say(f"scanned {len(found)} containers (total obstacles: {len(self.containers)})")

    def _maybe_refine_with_wrist(self, o) -> list[str]:
        """Optional wrist-camera top-down refinement when hovering above target container."""
        if self.target_idx in self._wrist_refined:
            return []
        if getattr(o, "wrist_depth", None) is None or getattr(o, "wrist_extrinsic", None) is None:
            return []
        if o.p[2] < 0.15 or o.p[2] > 0.23:
            return []
        base_xy = self._base_target_xy()
        if float(np.linalg.norm(o.p[:2] - base_xy)) > 0.03:
            return []
        sc_w = geo.detect(geo.frame_from_obs(o, "wrist"))
        if not sc_w.objects:
            return []
        nearest = min(sc_w.objects, key=lambda obj: float(np.linalg.norm(np.asarray(obj.xy) - base_xy)))
        dist = float(np.linalg.norm(np.asarray(nearest.xy) - base_xy))
        if dist <= 0.020:
            self.cubes[self._current_color()] = np.asarray(nearest.xy, dtype=float)
            self._wrist_refined.add(self.target_idx)
            self._stage = self._make_stage()
            return [f"wrist refined target {self.target_idx} ({self._current_color()}) by {dist * 100:.2f}cm"]
        self._wrist_refined.add(self.target_idx)
        return []

    # ---- runtime interface
    def stage(self) -> Stage:
        return self._stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def before_query(self, o) -> list[str]:
        if self.phase == "grasp_container":
            return self._maybe_refine_with_wrist(o)
        return []

    def gripper(self, o, cmd: float) -> float:
        if self.phase in ("lift_container", "done"):
            return -1.0
        return cmd

    def on_decision(self, dec):
        return None

    def forced_plan(self, o):
        if self._plan_issued:
            return None
        p = np.asarray(o.p, dtype=float)
        bx, by = float(self.button_xy[0]), float(self.button_xy[1])

        if self.phase == "approach_button":
            self._plan_issued = True
            return _build_plan(
                "transit to button",
                p,
                [(np.array([bx, by, 0.15]), 1.0, 0.011, 2)],
            )

        if self.phase == "press_button" and not self._btn_pressed:
            self._plan_issued = True
            return _build_plan(
                "button press contact",
                p,
                [
                    (np.array([bx, by, 0.15]), -1.0, 0.010, 10),
                    (np.array([bx, by, 0.023]), -1.0, 0.009, 12),
                    (np.array([bx, by, 0.16]), -1.0, 0.009, 2),
                    (np.array([bx, by, 0.16]), 1.0, 0.010, 10),
                ],
            )

        if self.phase == "approach_container":
            self._plan_issued = True
            tx, ty = float(self._current_target_xy()[0]), float(self._current_target_xy()[1])
            z_tr = max(float(p[2]), 0.20)
            segs = []
            # Ensure gripper is open before lifting/transiting
            if o.finger < 0.032:
                segs.append((p.copy(), 1.0, 0.010, 6))
            segs.append((np.array([p[0], p[1], z_tr]), 1.0, 0.010, 0))
            segs.append((np.array([tx, ty, z_tr]), 1.0, 0.011, 0))
            segs.append((np.array([tx, ty, 0.19]), 1.0, 0.008, 3))
            return _build_plan(f"transit to container {self.target_idx}", p, segs)

        if self.phase == "lift_container":
            self._plan_issued = True
            return _build_plan(
                f"lift container {self.target_idx}",
                p,
                [(np.array([p[0], p[1], 0.21]), -1.0, 0.008, 14)],
            )

        if self.phase == "putdown_container":
            self._plan_issued = True
            bx0, by0 = float(self._base_target_xy()[0]), float(self._base_target_xy()[1])
            return _build_plan(
                f"putdown container {self.target_idx}",
                p,
                [
                    (np.array([bx0, by0, 0.072]), -1.0, 0.008, 4),
                    (np.array([bx0, by0, 0.072]), 1.0, 0.010, 10),
                    (np.array([bx0, by0, 0.20]), 1.0, 0.009, 2),
                ],
            )

        if self.phase == "done":
            self._plan_issued = True
            return _build_plan(
                "hold lifted container",
                p,
                [(np.array([p[0], p[1], max(float(p[2]), 0.21)]), -1.0, 0.006, 16)],
            )

        return None

    def update(self, o) -> list[str]:
        ev: list[str] = []
        self._phase_steps += 1
        p = np.asarray(o.p, dtype=float)

        # Discover empty distractor containers once they appear at t=32.
        self._scan_containers(o)

        if self.phase == "approach_button":
            dist_xy = float(np.linalg.norm(p[:2] - self.button_xy))
            if dist_xy < 0.025 and 0.11 <= p[2] <= 0.19 and o.step >= 35:
                self._set_phase("press_button")
                ev.append(f"approach_button done -> press_button (step {o.step})")
            elif self._phase_steps >= 80:
                self._set_phase("press_button")
                ev.append(f"approach_button timeout -> press_button (step {o.step})")
            return ev

        if self.phase == "press_button":
            dist_xy = float(np.linalg.norm(p[:2] - self.button_xy))
            if p[2] <= 0.034 and dist_xy <= 0.035:
                self._btn_low_steps += 1
                if self._btn_low_steps >= 6 and not self._btn_pressed:
                    self._btn_pressed = True
                    ev.append(f"button pressed (z={p[2]:.3f}, low_steps={self._btn_low_steps})")
            if self._btn_pressed and p[2] >= 0.12 and o.finger >= 0.030:
                self._set_phase("approach_container")
                ev.append(f"press_button done -> approach_0 ({self._current_color()})")
            elif self._phase_steps >= 140 and not self._btn_pressed:
                self._plan_issued = False
                self._phase_steps = 0
                ev.append("press_button retry")
            return ev

        if self.phase == "approach_container":
            txy = self._current_target_xy()
            dist_xy = float(np.linalg.norm(p[:2] - txy))
            if dist_xy < 0.025 and 0.15 <= p[2] <= 0.23 and o.finger >= 0.030:
                self._set_phase("grasp_container")
                ev.append(f"approach_{self.target_idx} done -> grasp_{self.target_idx} ({self._current_color()})")
            elif self._phase_steps >= 90:
                self._set_phase("grasp_container")
                ev.append(f"approach_{self.target_idx} timeout -> grasp_{self.target_idx}")
            return ev

        if self.phase == "grasp_container":
            holding_low = (o.cmd_gripper < 0) and (0.009 <= o.finger <= 0.032) and (p[2] <= 0.13)
            holding_mid = (o.cmd_gripper < 0) and (0.009 <= o.finger <= 0.032) and (p[2] > 0.13) and (self._held_steps > 0)
            if holding_low or holding_mid:
                self._held_steps += 1
                self._empty_close_steps = 0
            else:
                self._held_steps = 0

            if self._held_steps >= 4:
                self.fc.success(f"target_{self.target_idx}")
                self._set_phase("lift_container")
                ev.append(f"grasp_{self.target_idx} confirmed (f={o.finger:.4f}, z={p[2]:.3f}) -> lift_{self.target_idx}")
                return ev

            # Failure detection: empty close or hover timeout
            if o.cmd_gripper < 0 and o.finger < 0.007:
                self._empty_close_steps += 1
            else:
                self._empty_close_steps = 0

            retry_why = None
            if self._empty_close_steps >= 6:
                retry_why = f"empty close (f={o.finger:.4f})"
            elif self._phase_steps >= 140:
                retry_why = f"hover timeout ({self._phase_steps} steps)"

            if retry_why is not None:
                tgt_key = f"target_{self.target_idx}"
                self.fc.fail(tgt_key, approach=self._approach_idx, why=retry_why)
                nxt = self.fc.next_approach(tgt_key, list(range(len(RETRY_OFFSETS))))
                if nxt is None:
                    nxt = (self._approach_idx + 1) % len(RETRY_OFFSETS)
                self._approach_idx = int(nxt)
                self._retry_offset = np.asarray(RETRY_OFFSETS[self._approach_idx], dtype=float)
                self._set_phase("approach_container")
                ev.append(
                    f"grasp_{self.target_idx} retry ({retry_why}) -> offset "
                    f"({self._retry_offset[0]*100:+.1f},{self._retry_offset[1]*100:+.1f})cm"
                )
            return ev

        if self.phase == "lift_container":
            if o.finger < 0.007 or o.finger > 0.035:
                self._slip_steps += 1
            else:
                self._slip_steps = 0
            if self._slip_steps >= 4:
                tgt_key = f"target_{self.target_idx}"
                self.fc.fail(tgt_key, approach=self._approach_idx, why=f"slip during lift (f={o.finger:.4f})")
                nxt = self.fc.next_approach(tgt_key, list(range(len(RETRY_OFFSETS))))
                if nxt is None:
                    nxt = (self._approach_idx + 1) % len(RETRY_OFFSETS)
                self._approach_idx = int(nxt)
                self._retry_offset = np.asarray(RETRY_OFFSETS[self._approach_idx], dtype=float)
                self._set_phase("approach_container")
                ev.append(f"lift_{self.target_idx} slip -> retry approach_{self.target_idx}")
                return ev

            if p[2] >= 0.180 and 0.009 <= o.finger <= 0.032:
                self._high_steps += 1
            need_high = 2 if self.target_idx >= len(self.targets) - 1 else 8
            if self._high_steps >= need_high:
                if self.target_idx >= len(self.targets) - 1:
                    self._set_phase("done")
                    ev.append(f"lift_{self.target_idx} complete (final target) -> done")
                else:
                    self._set_phase("putdown_container")
                    ev.append(f"lift_{self.target_idx} complete -> putdown_{self.target_idx}")
            return ev

        if self.phase == "putdown_container":
            if o.finger >= 0.032 and p[2] >= 0.16:
                done_idx = self.target_idx
                self.target_idx += 1
                self._approach_idx = 0
                self._retry_offset = np.zeros(2, dtype=float)
                self._set_phase("approach_container")
                ev.append(f"putdown_{done_idx} done -> approach_{self.target_idx} ({self._current_color()})")
            elif self._phase_steps >= 100:
                done_idx = self.target_idx
                self.target_idx += 1
                self._approach_idx = 0
                self._retry_offset = np.zeros(2, dtype=float)
                self._set_phase("approach_container")
                ev.append(f"putdown_{done_idx} timeout -> approach_{self.target_idx}")
            return ev

        if self.phase == "done":
            if self._phase_steps % 20 == 0:
                self._plan_issued = False
            return ev

        return ev

    def ledger(self) -> dict:
        return {
            "phase": self.phase,
            "stage": self._stage.name,
            "target_idx": self.target_idx,
            "targets": list(self.targets),
            "button_xy": [round(float(x), 4) for x in self.button_xy],
            "cubes": {k: [round(float(x), 4) for x in v] for k, v in self.cubes.items()},
            "n_containers": len(self.containers),
            "button_pressed": self._btn_pressed,
            "retries": self.fc.summary(),
        }


def build_plus(ctx) -> ButtonUnmaskField:
    """Compile the ButtonUnmask field from the reset observation (0 VLM calls)."""
    targets = parse_instruction(ctx.instruction)
    if not targets:
        raise RuntimeError(f"could not parse target cube colour(s) from instruction: {ctx.instruction!r}")

    fr0 = _frame_from_reset(ctx)
    det = detect_initial_scene(fr0)
    if det["button_xy"] is None or any(c not in det["cubes"] for c in targets):
        fr_demo = _frame_from_demo0(ctx)
        if fr_demo is not None:
            det_d = detect_initial_scene(fr_demo)
            if det["button_xy"] is None:
                det["button_xy"] = det_d["button_xy"]
                det["button_top"] = det_d["button_top"]
            for c, xy in det_d["cubes"].items():
                det["cubes"].setdefault(c, xy)

    if det["button_xy"] is None:
        raise RuntimeError("button not detected in reset frame")
    missing = [c for c in targets if c not in det["cubes"]]
    if missing:
        raise RuntimeError(f"target cube(s) {missing} not detected in reset frame (found: {sorted(det['cubes'])})")

    if getattr(ctx, "log", None):
        ctx.log(
            f"[bu] compiled memory: button=({det['button_xy'][0]:+.3f},{det['button_xy'][1]:+.3f}) "
            f"targets={targets} cubes={ {k: [round(float(x),3) for x in v] for k, v in det['cubes'].items()} }"
        )
    return ButtonUnmaskField(
        ctx=ctx,
        button_xy=det["button_xy"],
        button_top=det["button_top"],
        cubes=det["cubes"],
        targets=targets,
    )
