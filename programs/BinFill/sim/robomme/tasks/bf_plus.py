"""COMPASS2 Tier-1 (demo-only, zero runtime VLM calls) task field for RoboMME `BinFill`.

Task semantics (verified across all 25 offline training demonstrations):
  - Instruction: "put <N1> <color1> cube(s) [and <N2> <color2> cube(s)] into the bin, then press the button to stop".
  - Scene: one beige/orange bin (area ~88-102 cm^2, top ~0.050 m), one grey stop button (area ~45-55 cm^2,
    top ~0.033 m), and red/green/blue 4 cm cubes (area ~16-22 cm^2, top ~0.040 m). In sequential-spawn episodes,
    additional cubes spawn onto the table during execution.
  - Program memory: explicit episode-scoped color counts (`required` vs `placed`), updated only on verified
    drop-into-bin transitions so cubes dropped into the opaque bin are counted accurately without any VLM calls.
  - Control: channel-potential forced plans for transit/approach/lift/carry/release/retreat/button-press;
    frozen pi0.5 policy handles contact grasping inside a tight workspace W_k with non-target bumps and
    wrist-camera refinement + FailureCounter retry offsets.
"""
from __future__ import annotations

import re
from typing import Optional

import numpy as np

from field import Bump, Stage, Workspace
from tasks.plus_geo import Frame, backproject, detect, frame_from_obs
from tasks.plus_retry import FailureCounter
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="BinFill",
    build_plus="tasks.bf_plus:build_plus",
    robot="gripper",
    skill=None,
    opts={"max_model_calls": 0},
)

# ----------------------------------------------------------------------------------------------- instruction parsing
_NUM_WORDS = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}
_COLORS = ("red", "green", "blue", "yellow", "orange", "purple", "cyan", "black", "white", "grey", "gray")
_ITEM_RE = re.compile(
    r"\b(" + "|".join(list(_NUM_WORDS) + [r"\d+"]) + r")\s+(" + "|".join(_COLORS) + r")\s+cubes?\b",
    re.IGNORECASE,
)


def parse_goal(instruction: str) -> dict[str, int]:
    """Parse target {color: count} from a BinFill instruction, preserving instruction order."""
    req: dict[str, int] = {}
    for num_tok, col_tok in _ITEM_RE.findall(instruction or ""):
        n_str = num_tok.lower()
        n = int(n_str) if n_str.isdigit() else _NUM_WORDS[n_str]
        c = "grey" if col_tok.lower() == "gray" else col_tok.lower()
        req[c] = req.get(c, 0) + n
    return req


# ----------------------------------------------------------------------------------------------- geometry perception
def _top_xy(frame: Frame, scene, obj, frac: float = 0.85) -> np.ndarray:
    """XY centroid of pixels on `obj` above `frac * obj.top` (isolates button plunger from its base)."""
    try:
        if scene.labels is None or frame.depth is None or frame.extrinsic is None:
            return np.asarray(obj.xy, dtype=float)
        world = backproject(frame.depth, frame.extrinsic, frame.K)
        a, b, c = scene.plane
        h = world[..., 2] - (a * world[..., 0] + b * world[..., 1] + c)
        pm = (scene.labels == obj.id) & np.all(np.isfinite(world), axis=-1)
        sel = pm & (h > frac * obj.top)
        if int(sel.sum()) < 5:
            sel = pm
        if int(sel.sum()) < 1:
            return np.asarray(obj.xy, dtype=float)
        return np.asarray(world[sel, :2].mean(0), dtype=float)
    except Exception:  # noqa: BLE001
        return np.asarray(obj.xy, dtype=float)


def _parallax_shift(obj, cam: str, gain: float = 0.14) -> np.ndarray:
    """Oblique front-camera parallax correction: visible +x vertical face shifts footprint centroid in +x."""
    if cam != "front":
        return np.zeros(2, dtype=float)
    return np.array([-gain * float(obj.top), 0.0], dtype=float)


def locate_fixtures(frame: Frame, scene=None) -> tuple[np.ndarray, np.ndarray, object]:
    """Locate static (bin_xy, btn_xy) from a front RGB-D frame. Returns (bin_xy, btn_xy, scene)."""
    sc = detect(frame) if scene is None else scene
    objs = list(sc.objects) + [o for o in sc.dropped if o.kind == "large"]
    if not objs:
        raise RuntimeError("no objects detected in reset frame")

    # Bin: largest object with area > 65 cm^2 (typically 88-102 cm^2, top 0.050 m, beige/orange)
    bin_cands = [o for o in objs if o.area > 0.0065 and 0.030 <= o.top <= 0.090]
    if not bin_cands:
        bin_cands = [max(objs, key=lambda o: o.area)]
    bin_obj = max(bin_cands, key=lambda o: (o.colour.get("name") == "orange", o.area))
    bin_xy = np.asarray(bin_obj.xy, dtype=float) + _parallax_shift(bin_obj, frame.cam, gain=0.08)

    # Button: achromatic grey/white/black, area 30-68 cm^2 (typically 45-55 cm^2), top ~0.033 m, not the bin
    btn_cands = [
        o for o in objs
        if o is not bin_obj
        and np.linalg.norm(np.asarray(o.xy) - bin_xy) > 0.08
        and 0.0030 < o.area <= 0.0068
        and o.colour.get("name") in ("grey", "white", "black")
        and 0.018 <= o.top <= 0.055
    ]
    if not btn_cands:
        btn_cands = [
            o for o in objs
            if o is not bin_obj
            and np.linalg.norm(np.asarray(o.xy) - bin_xy) > 0.08
            and o.colour.get("name") in ("grey", "white", "black")
            and o.area > 0.0022
        ]
    if not btn_cands:
        raise RuntimeError("button not detected in reset frame")
    btn_obj = max(btn_cands, key=lambda o: o.area)
    btn_xy = _top_xy(frame, sc, btn_obj, frac=0.85) + _parallax_shift(btn_obj, frame.cam, gain=0.12)
    return bin_xy, btn_xy, sc


def detect_cubes(frame: Frame, bin_xy: np.ndarray, btn_xy: np.ndarray, scene=None) -> list[dict]:
    """Detect table cubes from a front or wrist RGB-D frame, excluding bin interior and button."""
    sc = detect(frame) if scene is None else scene
    cubes = []
    for o in sc.objects:
        if o.kind != "object":
            continue
        if not (0.0006 <= o.area <= 0.0038 and 0.022 <= o.top <= 0.060):
            continue
        xy_raw = np.asarray(o.xy, dtype=float)
        if np.linalg.norm(xy_raw - bin_xy) <= 0.095:
            continue
        if np.linalg.norm(xy_raw - btn_xy) <= 0.065:
            continue
        xy = xy_raw + _parallax_shift(o, frame.cam, gain=0.14)
        cubes.append({
            "xy": xy,
            "xy_raw": xy_raw,
            "color": o.colour.get("name", "unknown"),
            "top": float(o.top),
            "area": float(o.area),
            "edge": bool(o.edge),
            "obj": o,
        })
    return cubes


def select_next_cube(
    cubes: list[dict],
    needed_colors: list[str],
    blacklist_xys: list[np.ndarray],
    bin_xy: np.ndarray,
    btn_xy: np.ndarray,
) -> Optional[dict]:
    """Select the cleanest, most isolated cube whose color is still needed."""
    cands = [c for c in cubes if c["color"] in needed_colors]
    if not cands:
        return None

    def score(c):
        xy = c["xy"]
        d_other = min(
            (float(np.linalg.norm(xy - o["xy"])) for o in cubes if o is not c),
            default=0.20,
        )
        d_bin = float(np.linalg.norm(xy - bin_xy)) - 0.06
        d_btn = float(np.linalg.norm(xy - btn_xy)) - 0.04
        clearance = min(d_other, d_bin, d_btn, 0.15)
        bl_pen = -0.20 if any(np.linalg.norm(xy - b) < 0.035 for b in blacklist_xys) else 0.0
        edge_pen = -0.02 if c["edge"] else 0.0
        # Slight preference for earlier color in instruction order when clearances are similar
        order_bonus = -0.005 * needed_colors.index(c["color"])
        return clearance + bl_pen + edge_pen + order_bonus

    return max(cands, key=score)


# ----------------------------------------------------------------------------------------------- motion helpers
def _interp_segment(p0: np.ndarray, p1: np.ndarray, step_m: float = 0.012, floor_z: float = 0.012) -> list[np.ndarray]:
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    dist = float(np.linalg.norm(p1 - p0))
    n = max(1, int(np.ceil(dist / max(step_m, 1e-4))))
    pts = []
    for i in range(1, n + 1):
        p = p0 + (p1 - p0) * (i / n)
        p[2] = max(p[2], floor_z)
        pts.append(p)
    return pts


def _make_polyline(start: np.ndarray, waypoints: list[tuple[np.ndarray, float, float]], floor_z: float = 0.012):
    """Build (points, grippers) from [(target_xyz, gripper, step_m), ...]."""
    pts, grips = [], []
    cur = np.asarray(start, dtype=float).copy()
    for target, g, step_m in waypoints:
        seg = _interp_segment(cur, np.asarray(target, dtype=float), step_m=step_m, floor_z=floor_z)
        pts.extend(seg)
        grips.extend([float(g)] * len(seg))
        cur = seg[-1]
    return np.asarray(pts, dtype=float), grips


# ----------------------------------------------------------------------------------------------- task field
APPROACH_Z = 0.135
TRANSIT_Z = 0.205
DROP_Z = 0.200
GRASP_Z = 0.020
PRESS_Z = 0.022
PRESS_HOVER_Z = 0.155
OBS_POSE = np.array([-0.06, 0.0, 0.25], dtype=float)

RETRY_OFFSETS = [
    np.array([0.0, 0.0]),
    np.array([-0.006, 0.0]),
    np.array([0.006, 0.0]),
    np.array([0.0, -0.006]),
    np.array([0.0, 0.006]),
]

PRESS_OFFSETS = [
    np.array([0.0, 0.0]),
    np.array([-0.008, 0.0]),
    np.array([0.008, 0.0]),
    np.array([0.0, -0.008]),
    np.array([0.0, 0.008]),
]


class BinFillField:
    """Episode-scoped stage machine and task field for RoboMME `BinFill`."""

    def __init__(self, ctx, required: dict[str, int], bin_xy: np.ndarray, btn_xy: np.ndarray, init_cubes: list[dict]):
        self.ctx = ctx
        self.log = ctx.log
        self.instruction = ctx.instruction
        self.required = dict(required)
        self.color_order = list(required.keys())
        self.placed = {c: 0 for c in self.color_order}
        self.bin_xy = np.asarray(bin_xy, dtype=float)
        self.btn_xy = np.asarray(btn_xy, dtype=float)
        self.cubes = list(init_cubes)

        self.failures = FailureCounter(reperceive_after=2, give_up_after=4, log=ctx.log)
        self.blacklist_xys: list[np.ndarray] = []

        self.state = "approach"
        self.substate = ""
        self.target_color: Optional[str] = None
        self.target_xy: Optional[np.ndarray] = None
        self.target_key: str = ""
        self.attempt_idx: int = 0
        self.wrist_refined: bool = False
        self.last_fail_act: str = "retry"

        self.stage_steps: int = 0
        self.hold_cnt: int = 0
        self.empty_cnt: int = 0
        self.slip_cnt: int = 0
        self.open_cnt: int = 0
        self.wait_steps: int = 0
        self.press_attempt: int = 0
        self.press_low_seen: bool = False
        self.press_post_steps: int = 0
        self._press_dispatched: bool = False
        self._lift_dispatched: bool = False
        self._release_dispatched: bool = False

        self._changed = True
        self._cur_stage: Optional[Stage] = None

        self._choose_next_or_wait(self.cubes)
        self._rebuild_stage()

    # ---- memory helpers
    def needed_colors(self) -> list[str]:
        return [c for c in self.color_order if self.placed[c] < self.required[c]]

    def total_remaining(self) -> int:
        return sum(max(0, self.required[c] - self.placed[c]) for c in self.color_order)

    def _set_state(self, new_state: str, substate: str = ""):
        self.state = new_state
        self.substate = substate
        self.stage_steps = 0
        self.hold_cnt = 0
        self.empty_cnt = 0
        self.slip_cnt = 0
        self.open_cnt = 0
        self.wrist_refined = False
        self._lift_dispatched = False
        self._release_dispatched = False
        self._press_dispatched = False
        self.press_low_seen = False
        self.press_post_steps = 0
        self._changed = True
        self._rebuild_stage()

    def _choose_next_or_wait(self, cubes: list[dict]) -> str:
        self.cubes = list(cubes)
        need = self.needed_colors()
        if not need:
            self._set_state("press_button")
            return "all cubes placed -> press_button"
        cand = select_next_cube(self.cubes, need, self.blacklist_xys, self.bin_xy, self.btn_xy)
        if cand is None:
            self.target_color = need[0]
            self.target_xy = None
            self.wait_steps = 0
            self._set_state("wait_spawn")
            return f"no {need} cube visible -> wait_spawn"
        self.target_color = cand["color"]
        self.target_xy = cand["xy"].copy()
        self.target_key = f"{self.target_color}@{self.target_xy[0]:.2f},{self.target_xy[1]:.2f}"
        self.attempt_idx = 0
        self._set_state("approach")
        return f"target {self.target_color} at {np.round(self.target_xy, 3).tolist()}"

    def _active_target_xy(self) -> np.ndarray:
        base = self.bin_xy if self.target_xy is None else self.target_xy
        off = RETRY_OFFSETS[self.attempt_idx % len(RETRY_OFFSETS)]
        return base + off

    def _build_bumps(self, exclude_xy: Optional[np.ndarray] = None) -> list[Bump]:
        bumps = []
        if exclude_xy is None or np.linalg.norm(self.bin_xy - exclude_xy) > 0.08:
            bumps.append(Bump("bin", np.array([self.bin_xy[0], self.bin_xy[1], 0.025]),
                              np.array([0.068, 0.068, 0.038]), weight=1.0))
        if exclude_xy is None or np.linalg.norm(self.btn_xy - exclude_xy) > 0.06:
            bumps.append(Bump("button", np.array([self.btn_xy[0], self.btn_xy[1], 0.017]),
                              np.array([0.048, 0.048, 0.025]), weight=1.0))
        for i, c in enumerate(self.cubes):
            if exclude_xy is not None and np.linalg.norm(c["xy"] - exclude_xy) < 0.025:
                continue
            if exclude_xy is not None and np.linalg.norm(c["xy"] - exclude_xy) > 0.25:
                continue
            bumps.append(Bump(f"cube_{i}", np.array([c["xy"][0], c["xy"][1], 0.020]),
                              np.array([0.025, 0.025, 0.030]), weight=1.0))
        return bumps

    def _rebuild_stage(self):
        if self.state == "approach":
            xy = self._active_target_xy()
            g = np.array([xy[0], xy[1], APPROACH_Z])
            self._cur_stage = Stage(
                name=f"approach_{self.target_color}",
                goal=g,
                sigma=[0.02, 0.02, 0.025],
                workspace=Workspace(g, 0.03, APPROACH_Z + 0.04),
                bumps=self._build_bumps(exclude_xy=xy),
                prompt=f"put one {self.target_color} cube into the bin, then press the button to stop",
                gripper=1.0,
                transit_z=TRANSIT_Z,
                floor_z=0.012,
            )
        elif self.state == "grasp":
            xy = self._active_target_xy()
            g = np.array([xy[0], xy[1], GRASP_Z])
            self._cur_stage = Stage(
                name=f"grasp_{self.target_color}",
                goal=g,
                sigma=[0.015, 0.015, 0.020],
                workspace=Workspace(g, 0.058, 0.175, guard=0.55),
                bumps=self._build_bumps(exclude_xy=xy),
                prompt=f"put one {self.target_color} cube into the bin, then press the button to stop",
                gripper=1.0,
                transit_z=TRANSIT_Z,
                floor_z=0.012,
            )
        elif self.state == "recover":
            xy = self._active_target_xy()
            g = np.array([xy[0], xy[1], 0.19])
            self._cur_stage = Stage(
                name="recover",
                goal=g,
                sigma=[0.025, 0.025, 0.025],
                workspace=Workspace(g, 0.04, 0.25),
                bumps=[],
                prompt=self.instruction,
                gripper=1.0,
                transit_z=TRANSIT_Z,
                floor_z=0.012,
            )
        elif self.state == "lift_drop":
            g = np.array([self.bin_xy[0], self.bin_xy[1], DROP_Z])
            grip = -1.0 if self.substate != "release" else 1.0
            self._cur_stage = Stage(
                name=f"drop_{self.target_color}",
                goal=g,
                sigma=[0.025, 0.025, 0.025],
                workspace=Workspace(g, 0.05, 0.26),
                bumps=[],
                prompt=f"put one {self.target_color} cube into the bin, then press the button to stop",
                gripper=grip,
                transit_z=TRANSIT_Z,
                floor_z=0.012,
            )
        elif self.state == "wait_spawn":
            self._cur_stage = Stage(
                name="wait_spawn",
                goal=OBS_POSE.copy(),
                sigma=[0.03, 0.03, 0.03],
                workspace=Workspace(OBS_POSE.copy(), 0.04, 0.30),
                bumps=[],
                prompt=self.instruction,
                gripper=1.0,
                transit_z=0.25,
                floor_z=0.012,
            )
        else:  # press_button
            bxy = self.btn_xy + PRESS_OFFSETS[self.press_attempt % len(PRESS_OFFSETS)]
            g = np.array([bxy[0], bxy[1], PRESS_Z])
            self._cur_stage = Stage(
                name="press_button",
                goal=g,
                sigma=[0.015, 0.015, 0.020],
                workspace=Workspace(g, 0.055, 0.175),
                bumps=[],
                prompt=self.instruction,
                gripper=-1.0,
                transit_z=0.18,
                floor_z=0.012,
            )

    # ---- runtime interface
    def stage(self) -> Stage:
        return self._cur_stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def gripper(self, o, cmd: float) -> float:
        if self.state == "lift_drop":
            return 1.0 if self.substate == "release" else -1.0
        if self.state in ("approach", "recover", "wait_spawn"):
            return 1.0
        return cmd

    def before_query(self, o) -> list[str]:
        """Optional wrist-camera XY refinement right before pi0.5 grasps the target cube."""
        if self.state != "grasp" or self.wrist_refined or self.target_xy is None:
            return []
        self.wrist_refined = True
        if getattr(o, "wrist_depth", None) is None or getattr(o, "wrist_extrinsic", None) is None:
            return []
        try:
            wf = frame_from_obs(o, cam="wrist")
            wcubes = detect_cubes(wf, self.bin_xy, self.btn_xy)
            same = [c for c in wcubes if c["color"] == self.target_color]
            if not same:
                return []
            best = min(same, key=lambda c: float(np.linalg.norm(c["xy"] - self.target_xy)))
            dist = float(np.linalg.norm(best["xy"] - self.target_xy))
            if dist < 0.025 and not best["edge"]:
                shift = np.clip(best["xy"] - self.target_xy, -0.012, 0.012)
                self.target_xy = self.target_xy + 0.5 * shift
                self._rebuild_stage()
                return [f"wrist refined {self.target_color} xy -> {np.round(self.target_xy, 4).tolist()}"]
        except Exception:  # noqa: BLE001
            pass
        return []

    def forced_plan(self, o):
        p = np.asarray(o.p, dtype=float)
        if self.state == "approach":
            xy = self._active_target_xy()
            goal = np.array([xy[0], xy[1], APPROACH_Z])
            if np.linalg.norm(p[:2] - xy) < 0.015 and abs(p[2] - APPROACH_Z) < 0.020:
                return None
            wps = []
            z_safe = max(float(p[2]), TRANSIT_Z)
            if p[2] < 0.165 and np.linalg.norm(p[:2] - xy) > 0.04:
                wps.append((np.array([p[0], p[1], z_safe]), 1.0, 0.012))
            if np.linalg.norm(p[:2] - xy) > 0.015:
                wps.append((np.array([xy[0], xy[1], z_safe]), 1.0, 0.012))
            wps.append((goal, 1.0, 0.010))
            pts, grips = _make_polyline(p, wps)
            return {"name": f"approach {self.target_color} cube", "points": pts, "grippers": grips}

        if self.state == "recover":
            top = np.array([p[0], p[1], max(float(p[2]), 0.19)])
            pts, grips = _make_polyline(p, [(top, 1.0, 0.012)])
            # Hold open for 4 steps at top
            pts = np.vstack([pts, np.repeat(top[None], 4, axis=0)])
            grips.extend([1.0] * 4)
            return {"name": "recover lift and open", "points": pts, "grippers": grips}

        if self.state == "lift_drop":
            if self.substate != "release" and not self._lift_dispatched:
                self._lift_dispatched = True
                z_lift = max(float(p[2]), TRANSIT_Z)
                wps = [
                    (np.array([p[0], p[1], z_lift]), -1.0, 0.010),
                    (np.array([self.bin_xy[0], self.bin_xy[1], z_lift]), -1.0, 0.012),
                    (np.array([self.bin_xy[0], self.bin_xy[1], DROP_Z]), -1.0, 0.010),
                ]
                pts, grips = _make_polyline(p, wps)
                return {"name": f"lift and carry {self.target_color} to bin", "points": pts, "grippers": grips}
            if self.substate == "release" and not self._release_dispatched:
                self._release_dispatched = True
                hold = np.array([self.bin_xy[0], self.bin_xy[1], DROP_Z])
                pts = np.repeat(hold[None], 12, axis=0)
                return {"name": f"release {self.target_color} into bin", "points": pts, "grippers": [1.0] * 12}
            return None

        if self.state == "wait_spawn":
            if np.linalg.norm(p - OBS_POSE) > 0.03:
                pts, grips = _make_polyline(p, [(OBS_POSE, 1.0, 0.012)])
                return {"name": "move to observe spawn", "points": pts, "grippers": grips}
            pts = np.repeat(OBS_POSE[None], 8, axis=0)
            return {"name": "wait for cube spawn", "points": pts, "grippers": [1.0] * 8}

        if self.state == "press_button" and not self._press_dispatched:
            self._press_dispatched = True
            bxy = self.btn_xy + PRESS_OFFSETS[self.press_attempt % len(PRESS_OFFSETS)]
            z_tr = max(float(p[2]), 0.165)
            wps = []
            if p[2] < 0.14:
                wps.append((np.array([p[0], p[1], z_tr]), -1.0, 0.012))
            wps.append((np.array([bxy[0], bxy[1], z_tr]), -1.0, 0.012))
            wps.append((np.array([bxy[0], bxy[1], PRESS_HOVER_Z]), -1.0, 0.010))
            pts1, grips1 = _make_polyline(p, wps)
            # Pause 6 steps at hover to ensure gripper is fully closed before pressing
            hover = np.array([bxy[0], bxy[1], PRESS_HOVER_Z])
            pts_pause = np.repeat(hover[None], 6, axis=0)
            grips_pause = [-1.0] * 6
            # Vertical press down to PRESS_Z, hold 5 steps, then retreat to PRESS_HOVER_Z
            pts2, grips2 = _make_polyline(hover, [(np.array([bxy[0], bxy[1], PRESS_Z]), -1.0, 0.008)])
            low = np.array([bxy[0], bxy[1], PRESS_Z])
            pts_hold = np.repeat(low[None], 5, axis=0)
            grips_hold = [-1.0] * 5
            pts3, grips3 = _make_polyline(low, [(hover, -1.0, 0.010)])
            pts = np.vstack([pts1, pts_pause, pts2, pts_hold, pts3])
            grips = grips1 + grips_pause + grips2 + grips_hold + grips3
            return {"name": "press button contact", "points": pts, "grippers": grips}

        return None

    def update(self, o) -> list[str]:
        self.stage_steps += 1
        ev = []
        p = np.asarray(o.p, dtype=float)
        finger = float(o.finger)
        cmd = float(o.cmd_gripper)

        if self.state == "approach":
            xy = self._active_target_xy()
            if np.linalg.norm(p[:2] - xy) < 0.020 and p[2] < APPROACH_Z + 0.025 and finger > 0.028:
                self._set_state("grasp")
                ev.append(f"approach done -> grasp {self.target_color}")
            return ev

        if self.state == "grasp":
            if cmd < 0 and 0.010 <= finger <= 0.032:
                self.hold_cnt += 1
                self.empty_cnt = 0
            elif cmd < 0 and finger < 0.008:
                self.empty_cnt += 1
                self.hold_cnt = 0
            else:
                self.hold_cnt = 0
                self.empty_cnt = 0

            if self.hold_cnt >= 4:
                self.failures.success(self.target_key)
                self._set_state("lift_drop", substate="transit")
                ev.append(f"grasped {self.target_color} (finger={finger:.4f}) -> lift_drop")
                return ev

            if self.empty_cnt >= 6 or self.stage_steps >= 95:
                why = "empty_close" if self.empty_cnt >= 6 else "hover_timeout"
                self.last_fail_act = self.failures.fail(self.target_key, approach=self.attempt_idx, why=why)
                self._set_state("recover")
                ev.append(f"grasp failed ({why}, act={self.last_fail_act}) -> recover")
            return ev

        if self.state == "recover":
            if p[2] > 0.165 and finger > 0.028:
                cubes = detect_cubes(frame_from_obs(o, "front"), self.bin_xy, self.btn_xy)
                self.cubes = cubes
                if self.last_fail_act == "give_up" and self.target_xy is not None:
                    self.blacklist_xys.append(self.target_xy.copy())
                    ev.append(self._choose_next_or_wait(cubes))
                elif self.last_fail_act == "reperceive":
                    ev.append(self._choose_next_or_wait(cubes))
                else:
                    # Retry same target with next XY offset, refreshing XY from live perception if still visible
                    same = [c for c in cubes if c["color"] == self.target_color]
                    if same and self.target_xy is not None:
                        near = min(same, key=lambda c: float(np.linalg.norm(c["xy"] - self.target_xy)))
                        if np.linalg.norm(near["xy"] - self.target_xy) < 0.045:
                            self.target_xy = near["xy"].copy()
                            self.attempt_idx += 1
                            self._set_state("approach")
                            ev.append(f"retry {self.target_color} offset #{self.attempt_idx}")
                            return ev
                    ev.append(self._choose_next_or_wait(cubes))
            return ev

        if self.state == "lift_drop":
            if self.substate != "release":
                if finger < 0.008:
                    self.slip_cnt += 1
                else:
                    self.slip_cnt = 0
                if self.slip_cnt >= 6:
                    self.last_fail_act = self.failures.fail(self.target_key, approach="slip", why="slipped_in_transit")
                    self._set_state("recover")
                    ev.append(f"{self.target_color} slipped during carry -> recover")
                    return ev
                if np.linalg.norm(p[:2] - self.bin_xy) < 0.035 and p[2] > 0.165:
                    self.substate = "release"
                    self.open_cnt = 0
                    self._release_dispatched = False
                    self._rebuild_stage()
                    ev.append(f"over bin -> release {self.target_color}")
                    return ev
            else:
                if finger > 0.032:
                    self.open_cnt += 1
                if self.open_cnt >= 4 or self.stage_steps >= 110:
                    self.placed[self.target_color] += 1
                    self.blacklist_xys.clear()
                    ev.append(f"placed {self.target_color} ({self.placed[self.target_color]}/{self.required[self.target_color]})")
                    cubes = detect_cubes(frame_from_obs(o, "front"), self.bin_xy, self.btn_xy)
                    ev.append(self._choose_next_or_wait(cubes))
            return ev

        if self.state == "wait_spawn":
            self.wait_steps += 1
            if self.wait_steps % 5 == 0:
                cubes = detect_cubes(frame_from_obs(o, "front"), self.bin_xy, self.btn_xy)
                need = self.needed_colors()
                if any(c["color"] in need for c in cubes):
                    ev.append(self._choose_next_or_wait(cubes))
                    return ev
            if self.wait_steps >= 180:
                self._set_state("press_button")
                ev.append("wait_spawn timeout -> press_button")
            return ev

        if self.state == "press_button":
            if p[2] < 0.045:
                self.press_low_seen = True
            if self.press_low_seen and p[2] > 0.135:
                self.press_post_steps += 1
                if self.press_post_steps >= 15:
                    self.press_attempt += 1
                    self._press_dispatched = False
                    self.press_low_seen = False
                    self.press_post_steps = 0
                    self._rebuild_stage()
                    ev.append(f"button press retry #{self.press_attempt}")
            return ev

        return ev

    def ledger(self) -> dict:
        return {
            "stage": self.stage().name,
            "state": self.state,
            "required": dict(self.required),
            "placed": dict(self.placed),
            "bin_xy": np.round(self.bin_xy, 4).tolist(),
            "btn_xy": np.round(self.btn_xy, 4).tolist(),
            "failures": self.failures.summary(),
        }


# ----------------------------------------------------------------------------------------------- builder
def build_plus(ctx) -> BinFillField:
    """Compile BinFill from the reset RGB-D observation and task instruction (0 VLM calls)."""
    required = parse_goal(ctx.instruction)
    if not required:
        raise RuntimeError(f"could not parse BinFill goal: {ctx.instruction!r}")

    reset = ctx.reset
    fr0 = Frame(
        rgb=reset["rgb"],
        depth=reset["depth"],
        extrinsic=np.asarray(reset["extrinsic"], dtype=float),
        K=reset.get("intrinsics"),
        q=reset.get("joints"),
        eef=reset.get("eef"),
        finger=float(reset["finger"]) if reset.get("finger") is not None else 0.04,
        cam="front",
        step=0,
    )
    bin_xy, btn_xy, sc0 = locate_fixtures(fr0)
    cubes = detect_cubes(fr0, bin_xy, btn_xy, scene=sc0)
    ctx.log(
        f"BinFill compiled: required={required} bin={np.round(bin_xy, 3).tolist()} "
        f"btn={np.round(btn_xy, 3).tolist()} init_cubes={len(cubes)}"
    )
    return BinFillField(ctx, required, bin_xy, btn_xy, cubes)
