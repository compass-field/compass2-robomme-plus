"""COMPASS2 Tier-1 (zero-VLM) task field for regular RoboMME task `PickHighlight`.

Task semantics:
  Instruction: "first press the button, then pick up all cubes that have been highlighteted with white areas on the table"
  - At reset (t=0): 1 grey button (~48-55 cm^2, top ~3.3 cm) and 3/4/6 colored cubes (~18-20 cm^2, top ~4.0 cm)
    sit on the table. No highlight discs are visible yet (video_len = 0).
  - Online during execution (observed steps 10..100 across all demos, detected dynamically without hardcoding step
    numbers): bright white discs (~RGB 231, height ~12 mm) appear on the table directly under the target cubes
    and then disappear.
  - Required sequence:
      1. Press the grey button (closed gripper descending to z=0.008 m -> measured TCP ~0.024 m, then lift & open).
      2. Pick up every highlighted cube (handing contact grasping to frozen pi0.5 inside tight Workspace W_k with
         non-target Bumps on all distractors and the button; lift to z>=0.16 m; put down non-last cubes cleanly
         before moving to the next highlighted cube; hold the final cube lifted until termination).

Zero runtime VLM calls ($0 API cost). Uses strictly public RGB-D, camera calibration, proprioception, and
gripper state.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from field import Bump, Stage, Workspace
from tasks import plus_geo
from tasks.plus_retry import FailureCounter
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="PickHighlight",
    build_plus="tasks.ph_plus:build_plus",
    robot="gripper",
    skill=None,
    opts={"max_model_calls": 0},
)

# Geometry and control constants calibrated from the 25 official training demos
BUTTON_AREA_MIN = 0.0030       # m^2 (30 cm^2; buttons are 46-56 cm^2, cubes are 17-21 cm^2)
CUBE_TOP_NOMINAL = 0.040       # m
BUTTON_PRESS_CMD_Z = 0.008     # m (commanded Z to depress spring-loaded button to measured ~0.024 m)
BUTTON_SAFE_Z = 0.155          # m
APPROACH_Z = 0.140             # m (above cube for pi0.5 handover)
PICK_GOAL_Z = 0.095            # m
LIFT_Z = 0.165                 # m (expert lifts to 0.145-0.154 m)
PUTDOWN_Z = 0.020              # m
TRANSIT_Z = 0.190              # m

FINGER_HELD_LO = 0.012         # m (held cube finger opening is 0.0183 +/- 0.0001 m)
FINGER_HELD_HI = 0.028         # m
FINGER_EMPTY_MAX = 0.007       # m (empty closed gripper < 0.002 m)
FINGER_OPEN_MIN = 0.033        # m

HIGHLIGHT_PX_MIN = 55          # min white disc pixels assigned to cube (demos: pos >= 112, neg <= 34)
HIGHLIGHT_QUADS_MIN = 3        # min occupied quadrants around cube (demos: pos = 4, neg <= 2)
HIGHLIGHT_PX_FALLBACK = 42     # fallback threshold if no cube reaches strict threshold

RETRY_OFFSETS = [
    (0.000, 0.000),
    (0.007, 0.000),
    (-0.007, 0.000),
    (0.000, 0.007),
    (0.000, -0.007),
]


@dataclass
class SceneObject:
    """Detected table object (button or cube) with top-face refined world XY."""
    idx: int
    role: str                  # "button" or "cube"
    xy: np.ndarray             # (2,) world XY (metres)
    top: float                 # height above table (metres)
    area: float                # footprint area (m^2)
    colour: str                # colour name ("red", "green", "blue", "grey", ...)


def _refine_top_xy(world: np.ndarray, geo_obj: plus_geo.GeoObject) -> np.ndarray:
    """Refine an object's world XY using its top-face pixels (removes front-camera side-face bias)."""
    z = world[..., 2]
    r = np.hypot(world[..., 0] - geo_obj.xy[0], world[..., 1] - geo_obj.xy[1])
    m = np.isfinite(z) & (r < 0.045) & (z > geo_obj.top - 0.006) & (z < geo_obj.top + 0.010)
    if int(m.sum()) >= 6:
        pts = world[m][:, :2]
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        return np.array([0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1])], dtype=float)
    return np.asarray(geo_obj.xy, dtype=float)


def detect_scene_objects(
    rgb: np.ndarray,
    depth: np.ndarray,
    extrinsic: np.ndarray,
    K: Optional[np.ndarray] = None,
    q: Optional[np.ndarray] = None,
    eef: Optional[np.ndarray] = None,
    finger: float = 0.04,
) -> tuple[Optional[SceneObject], list[SceneObject], np.ndarray, np.ndarray]:
    """Detect the button and all cubes from a front RGB-D frame.

    Returns:
        (button, cubes, world0, table_mask0)
    """
    fr = plus_geo.Frame(
        rgb=rgb, depth=depth, extrinsic=extrinsic, K=K, q=q, eef=eef, finger=finger, cam="front", step=0
    )
    sc = plus_geo.detect(fr)
    world = plus_geo.backproject(depth, extrinsic, K)
    a, b, c = sc.plane
    h = world[..., 2] - (a * world[..., 0] + b * world[..., 1] + c)
    tbl_mask = (
        np.all(np.isfinite(world), axis=-1)
        & (h < 0.010)
        & (world[..., 0] > -0.40) & (world[..., 0] < 0.40)
        & (world[..., 1] > -0.45) & (world[..., 1] < 0.45)
    )

    # Separate button from cubes by footprint area (> 30 cm^2) with fallback to grey/largest
    objs = list(sc.objects)
    btn_geo = None
    btn_cands = [o for o in objs if o.area >= BUTTON_AREA_MIN]
    if btn_cands:
        btn_geo = max(btn_cands, key=lambda o: o.area)
    elif objs:
        achrom = [o for o in objs if o.colour.get("achromatic") or o.colour.get("name") in ("grey", "white")]
        btn_geo = max(achrom, key=lambda o: o.area) if achrom else max(objs, key=lambda o: o.area)

    button = None
    if btn_geo is not None:
        button = SceneObject(
            idx=0,
            role="button",
            xy=_refine_top_xy(world, btn_geo),
            top=float(btn_geo.top),
            area=float(btn_geo.area),
            colour=str(btn_geo.colour.get("name", "grey")),
        )

    cubes: list[SceneObject] = []
    for o in objs:
        if o is btn_geo:
            continue
        if o.area < 0.0005:  # skip tiny noise fragments
            continue
        cubes.append(
            SceneObject(
                idx=len(cubes),
                role="cube",
                xy=_refine_top_xy(world, o),
                top=float(o.top),
                area=float(o.area),
                colour=str(o.colour.get("name", "cube")),
            )
        )
    return button, cubes, world, tbl_mask


class HighlightTracker:
    """Online detector that watches front RGB-D for white highlight discs under cubes."""

    def __init__(
        self,
        rgb0: np.ndarray,
        table_mask0: np.ndarray,
        cubes: list[SceneObject],
        button_xy: Optional[np.ndarray],
        K: Optional[np.ndarray] = None,
    ):
        self.rgb0 = np.asarray(rgb0, dtype=np.int16)
        self.table_mask0 = np.asarray(table_mask0, dtype=bool)
        self.cubes = cubes
        self.cube_xys = np.array([c.xy for c in cubes], dtype=float) if cubes else np.zeros((0, 2), dtype=float)
        self.button_xy = None if button_xy is None else np.asarray(button_xy, dtype=float)[:2]
        self.K = K

        n = len(cubes)
        self.peak_px = np.zeros(n, dtype=int)
        self.peak_quads = np.zeros(n, dtype=int)
        self.frames_with_highlight = 0
        self.first_highlight_step: Optional[int] = None
        self.last_highlight_step: Optional[int] = None
        self._last_checked_step = -1

    def observe(
        self,
        step: int,
        rgb: np.ndarray,
        depth: np.ndarray,
        extrinsic: np.ndarray,
        q: Optional[np.ndarray] = None,
        eef: Optional[np.ndarray] = None,
        finger: float = 0.04,
        stride: int = 2,
    ) -> bool:
        """Process one front RGB-D frame. Returns True if white highlight pixels were detected in this frame."""
        if len(self.cubes) == 0 or rgb is None or depth is None or extrinsic is None:
            return False
        if self._last_checked_step >= 0 and (step - self._last_checked_step) < stride:
            return False
        self._last_checked_step = step

        rt = np.asarray(rgb, dtype=np.int16)
        if rt.shape != self.rgb0.shape:
            return False

        # Fast pre-filter before backprojecting depth: bright white pixels that changed from t=0 on table
        is_w = (rt.min(axis=-1) > 210) & ((rt.max(axis=-1) - rt.min(axis=-1)) < 22)
        changed = np.abs(rt - self.rgb0).max(axis=-1) > 40
        cand = self.table_mask0 & is_w & changed
        if int(cand.sum()) < 20:
            return False

        wt = plus_geo.backproject(depth, extrinsic, self.K)
        low = np.isfinite(wt[..., 2]) & (wt[..., 2] > 0.004) & (wt[..., 2] < 0.025)
        wpx = cand & low
        if int(wpx.sum()) < 20:
            return False

        if q is not None and len(np.asarray(q).ravel()) >= 7:
            rm = plus_geo.robot_mask(wt, np.asarray(q).ravel()[:7], eef, finger)
            wpx = wpx & ~rm
        if int(wpx.sum()) < 20:
            return False

        pts = wt[wpx][:, :2]
        dists = np.linalg.norm(pts[:, None, :] - self.cube_xys[None, :, :], axis=-1)
        nearest = np.argmin(dists, axis=1)
        min_d = dists[np.arange(len(pts)), nearest]
        valid = min_d < 0.055
        if self.button_xy is not None:
            d_btn = np.linalg.norm(pts - self.button_xy[None, :], axis=-1)
            valid = valid & (d_btn > 0.048)

        any_cube = False
        for i in range(len(self.cubes)):
            sel = valid & (nearest == i)
            cnt = int(sel.sum())
            if cnt > self.peak_px[i]:
                self.peak_px[i] = cnt
            if cnt >= 12:
                dxy = pts[sel] - self.cube_xys[i]
                q0 = int(((dxy[:, 0] >= 0) & (dxy[:, 1] >= 0)).sum()) >= 3
                q1 = int(((dxy[:, 0] < 0) & (dxy[:, 1] >= 0)).sum()) >= 3
                q2 = int(((dxy[:, 0] < 0) & (dxy[:, 1] < 0)).sum()) >= 3
                q3 = int(((dxy[:, 0] >= 0) & (dxy[:, 1] < 0)).sum()) >= 3
                nq = int(q0) + int(q1) + int(q2) + int(q3)
                if nq > self.peak_quads[i]:
                    self.peak_quads[i] = nq
            if cnt >= HIGHLIGHT_PX_FALLBACK:
                any_cube = True

        if any_cube:
            self.frames_with_highlight += 1
            if self.first_highlight_step is None:
                self.first_highlight_step = step
            self.last_highlight_step = step
        return any_cube

    def highlighted_indices(self) -> list[int]:
        """Return indices of cubes confirmed as highlighted."""
        strict = [
            i for i in range(len(self.cubes))
            if self.peak_px[i] >= HIGHLIGHT_PX_MIN and self.peak_quads[i] >= HIGHLIGHT_QUADS_MIN
        ]
        if strict:
            return strict
        fallback = [i for i in range(len(self.cubes)) if self.peak_px[i] >= HIGHLIGHT_PX_FALLBACK]
        if fallback:
            return fallback
        # Extreme fallback: highest vote cube if any signal was seen
        if len(self.peak_px) and int(self.peak_px.max()) > 10:
            return [int(np.argmax(self.peak_px))]
        return []

    def summary(self) -> dict:
        return {
            "frames_with_highlight": self.frames_with_highlight,
            "first_step": self.first_highlight_step,
            "last_step": self.last_highlight_step,
            "peak_px": self.peak_px.tolist(),
            "peak_quads": self.peak_quads.tolist(),
            "highlighted": self.highlighted_indices(),
        }


def _interp_segment(p0: np.ndarray, p1: np.ndarray, max_step: float = 0.010, min_steps: int = 1) -> np.ndarray:
    """Linearly interpolate from p0 to p1 with per-step distance <= max_step."""
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    dist = float(np.linalg.norm(p1 - p0))
    n = max(min_steps, int(np.ceil(dist / max(max_step, 1e-4))))
    alphas = np.linspace(1.0 / n, 1.0, n)
    return p0[None, :] + alphas[:, None] * (p1 - p0)[None, :]


def _hold_points(p: np.ndarray, n: int) -> np.ndarray:
    return np.tile(np.asarray(p, dtype=float)[None, :], (n, 1))


class PickHighlightField:
    """Task field for PickHighlight: press button -> observe highlights -> pick all highlighted cubes."""

    def __init__(
        self,
        ctx,
        button: SceneObject,
        cubes: list[SceneObject],
        tracker: HighlightTracker,
        K: Optional[np.ndarray] = None,
    ):
        self.ctx = ctx
        self.log = ctx.log
        self.instruction = ctx.instruction
        self.button = button
        self.cubes = cubes
        self.tracker = tracker
        self.K = K

        self.phase = "button_press"      # button_press -> wait_highlight -> pick -> lift -> putdown -> done
        self._btn_sub = "move_above"     # move_above -> close -> descend -> hold -> lift -> open -> done
        self._changed = True

        self.target_indices: list[int] = []
        self.target_pos = 0              # index into self.target_indices
        self.picked_indices: list[int] = []

        self.retry = FailureCounter(reperceive_after=2, give_up_after=6, log=ctx.log)
        self._stage_enter_step = 0
        self._sub_enter_step = 0
        self._grasp_hold_steps = 0
        self._empty_close_steps = 0
        self._lift_hold_steps = 0
        self._putdown_sub = "lower"      # lower -> open -> retract
        self._pending_reopen = False
        self._pending_precision_grasp = False
        self._active_offset = np.zeros(2, dtype=float)
        self._stage_obj: Optional[Stage] = None
        self._rebuild_stage()

    def _current_target(self) -> Optional[SceneObject]:
        if 0 <= self.target_pos < len(self.target_indices):
            return self.cubes[self.target_indices[self.target_pos]]
        return None

    def _target_xy(self) -> np.ndarray:
        tgt = self._current_target()
        if tgt is None:
            return self.button.xy.copy()
        return tgt.xy + self._active_offset

    def _build_bumps(self, exclude_cube_idx: Optional[int] = None, exclude_button: bool = False) -> list[Bump]:
        bumps = []
        if not exclude_button and self.button is not None:
            bumps.append(
                Bump(
                    name="button",
                    centre=np.array([self.button.xy[0], self.button.xy[1], 0.018]),
                    half=np.array([0.048, 0.048, 0.045]),
                )
            )
        for c in self.cubes:
            if c.idx == exclude_cube_idx:
                continue
            bumps.append(
                Bump(
                    name=f"cube_{c.idx}_{c.colour}",
                    centre=np.array([c.xy[0], c.xy[1], 0.020]),
                    half=np.array([0.040, 0.040, 0.052]),
                )
            )
        return bumps

    def _cube_prompt(self, cube: SceneObject) -> str:
        col = cube.colour if cube.colour in ("red", "green", "blue", "yellow", "orange", "purple") else ""
        return f"pick up the {col} cube" if col else "pick up the cube"

    def _rebuild_stage(self):
        if self.phase in ("button_press", "wait_highlight"):
            g = np.array([self.button.xy[0], self.button.xy[1], BUTTON_SAFE_Z])
            self._stage_obj = Stage(
                name=self.phase,
                goal=g,
                sigma=[0.04, 0.04, 0.05],
                workspace=Workspace(g, 0.05, 0.22),
                bumps=self._build_bumps(exclude_button=True),
                prompt="press the button",
                gripper=1.0,
                transit_z=TRANSIT_Z,
            )
        elif self.phase == "pick":
            tgt = self._current_target()
            xy = self._target_xy()
            g = np.array([xy[0], xy[1], PICK_GOAL_Z])
            self._stage_obj = Stage(
                name=f"pick_{self.target_pos}_{tgt.colour if tgt else 'cube'}",
                goal=g,
                sigma=[0.04, 0.04, 0.05],
                workspace=Workspace(g, 0.055, 0.20, guard=0.35),
                bumps=self._build_bumps(exclude_cube_idx=tgt.idx if tgt else None),
                prompt=self._cube_prompt(tgt) if tgt else self.instruction,
                gripper=1.0,
                transit_z=TRANSIT_Z,
            )
        elif self.phase == "lift":
            tgt = self._current_target()
            xy = self._target_xy()
            g = np.array([xy[0], xy[1], LIFT_Z])
            self._stage_obj = Stage(
                name=f"lift_{self.target_pos}",
                goal=g,
                sigma=[0.04, 0.04, 0.04],
                workspace=Workspace(g, 0.06, 0.25),
                bumps=[],
                prompt=self._cube_prompt(tgt) if tgt else self.instruction,
                gripper=-1.0,
                transit_z=TRANSIT_Z,
            )
        elif self.phase == "putdown":
            tgt = self._current_target()
            xy = self._target_xy()
            g = np.array([xy[0], xy[1], PUTDOWN_Z])
            self._stage_obj = Stage(
                name=f"putdown_{self.target_pos}",
                goal=g,
                sigma=[0.04, 0.04, 0.04],
                workspace=Workspace(g, 0.06, 0.25),
                bumps=[],
                prompt=self.instruction,
                gripper=1.0,
                transit_z=TRANSIT_Z,
            )
        else:
            xy = self._target_xy()
            g = np.array([xy[0], xy[1], LIFT_Z + 0.01])
            self._stage_obj = Stage(
                name="done",
                goal=g,
                sigma=[0.05, 0.05, 0.05],
                workspace=Workspace(g, 0.08, 0.30),
                bumps=[],
                prompt=self.instruction,
                gripper=-1.0,
                transit_z=TRANSIT_Z,
            )

    def _set_phase(self, new_phase: str, step: int):
        self.phase = new_phase
        self._stage_enter_step = step
        self._grasp_hold_steps = 0
        self._empty_close_steps = 0
        self._lift_hold_steps = 0
        self._changed = True
        self._rebuild_stage()

    def _commit_targets(self, p_now: np.ndarray) -> list[str]:
        hi = self.tracker.highlighted_indices()
        if not hi:
            # Fallback if somehow no highlight was ever seen: try all cubes sorted by distance
            hi = [c.idx for c in self.cubes]
        # Order highlighted cubes by nearest-neighbor starting from current XY (short, clean transits)
        remaining = list(hi)
        ordered = []
        cur = np.asarray(p_now[:2], dtype=float)
        while remaining:
            nxt = min(remaining, key=lambda idx: float(np.linalg.norm(self.cubes[idx].xy - cur)))
            ordered.append(nxt)
            cur = self.cubes[nxt].xy
            remaining.remove(nxt)
        self.target_indices = ordered
        self.target_pos = 0
        self._active_offset = np.zeros(2, dtype=float)
        return [
            f"committed {len(ordered)} highlighted targets: "
            + ", ".join(f"{i}:{self.cubes[i].colour}({self.cubes[i].xy[0]:+.3f},{self.cubes[i].xy[1]:+.3f})" for i in ordered)
        ]

    def _relocalize_target(self, o) -> Optional[str]:
        """Re-localize current target cube from live front RGB-D (handles nudged cubes)."""
        tgt = self._current_target()
        if tgt is None or o.rgb is None or o.depth is None or o.extrinsic is None:
            return None
        try:
            eef = np.concatenate([np.asarray(o.p, dtype=float), np.asarray(o.rpy, dtype=float)])
            _, cubes_now, _, _ = detect_scene_objects(o.rgb, o.depth, o.extrinsic, self.K, o.q, eef, o.finger)
            if not cubes_now:
                return None
            # Match nearest cube of same colour within 5 cm (or any cube within 3.5 cm)
            same = [c for c in cubes_now if c.colour == tgt.colour]
            cands = same if same else cubes_now
            best = min(cands, key=lambda c: float(np.linalg.norm(c.xy - tgt.xy)))
            shift = float(np.linalg.norm(best.xy - tgt.xy))
            if shift < 0.050:
                tgt.xy = best.xy.copy()
                self._rebuild_stage()
                return f"relocalized cube_{tgt.idx} shift={shift * 100:.1f}cm -> ({tgt.xy[0]:+.3f},{tgt.xy[1]:+.3f})"
        except Exception:  # noqa: BLE001
            pass
        return None

    # ------------------------------------------------------------------ runtime interface
    def stage(self) -> Stage:
        return self._stage_obj

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def forced_plan(self, o) -> Optional[dict]:
        p = np.asarray(o.p, dtype=float)

        # ---- Phase 1: Button press (smooth chunked channel motion; update() runs every step!)
        if self.phase == "button_press":
            bx, by = float(self.button.xy[0]), float(self.button.xy[1])
            above = np.array([bx, by, BUTTON_SAFE_Z])
            pressed = np.array([bx, by, BUTTON_PRESS_CMD_Z])
            if self._btn_sub == "move_above":
                if np.linalg.norm(p - above) < 0.015:
                    self._btn_sub = "close"
                else:
                    pts = _interp_segment(p, above, max_step=0.010)[:16]
                    return {"name": "approach button", "points": pts, "grippers": [1.0] * len(pts)}
            if self._btn_sub == "close":
                self._btn_sub = "descend"
                pts = _hold_points(above, 10)
                return {"name": "close before button press", "points": pts, "grippers": [-1.0] * len(pts)}
            if self._btn_sub == "descend":
                pts = _interp_segment(p, pressed, max_step=0.008)
                self._btn_sub = "hold"
                return {"name": "press button down", "points": pts, "grippers": [-1.0] * len(pts)}
            if self._btn_sub == "hold":
                self._btn_sub = "lift"
                pts = _hold_points(pressed, 8)
                return {"name": "hold button pressed", "points": pts, "grippers": [-1.0] * len(pts)}
            if self._btn_sub == "lift":
                pts = _interp_segment(p, above, max_step=0.009)
                self._btn_sub = "open"
                return {"name": "lift off button", "points": pts, "grippers": [-1.0] * len(pts)}
            if self._btn_sub == "open":
                self._btn_sub = "opening"
                self._sub_enter_step = o.step
                pts = _hold_points(above, 10)
                return {"name": "open after button press", "points": pts, "grippers": [1.0] * len(pts)}
            return None

        # ---- Wait briefly if button press ended before any highlight frame arrived
        if self.phase == "wait_highlight":
            pts = _hold_points(np.array([self.button.xy[0], self.button.xy[1], BUTTON_SAFE_Z + 0.02]), 8)
            return {"name": "wait for highlights", "points": pts, "grippers": [1.0] * len(pts)}

        # ---- Pick phase helpers: reopen-and-lift on retry, or precision contact grasp after 2 pi0.5 misses
        if self.phase == "pick":
            xy = self._target_xy()
            if self._pending_reopen:
                self._pending_reopen = False
                top_pt = np.array([xy[0], xy[1], APPROACH_Z])
                pts = np.vstack([_hold_points(p, 6), _interp_segment(p, top_pt, max_step=0.012)])
                return {"name": "reopen and lift for retry", "points": pts, "grippers": [1.0] * len(pts)}
            if self._pending_precision_grasp:
                self._pending_precision_grasp = False
                above = np.array([xy[0], xy[1], APPROACH_Z])
                grasp_pt = np.array([xy[0], xy[1], 0.018])
                seg1 = _interp_segment(p, above, max_step=0.012) if np.linalg.norm(p - above) > 0.015 else np.zeros((0, 3))
                seg2 = _interp_segment(above, grasp_pt, max_step=0.008)
                seg3 = _hold_points(grasp_pt, 10)
                pts = np.vstack([s for s in (seg1, seg2, seg3) if len(s)])
                grips = [1.0] * (len(seg1) + len(seg2)) + [-1.0] * len(seg3)
                return {"name": "precision contact grasp", "points": pts, "grippers": grips}
            return None

        # ---- Lift phase: lift straight up holding the cube
        if self.phase == "lift":
            xy = self._target_xy()
            goal = np.array([xy[0], xy[1], LIFT_Z])
            if p[2] < LIFT_Z - 0.015:
                pts = _interp_segment(p, goal, max_step=0.009)
                return {"name": "lift grasped cube", "points": pts, "grippers": [-1.0] * len(pts)}
            pts = _hold_points(goal, 6)
            return {"name": "hold lifted cube", "points": pts, "grippers": [-1.0] * len(pts)}

        # ---- Putdown phase (for non-last cubes): lower -> open -> retract
        if self.phase == "putdown":
            xy = self._target_xy()
            down = np.array([xy[0], xy[1], PUTDOWN_Z])
            up = np.array([xy[0], xy[1], LIFT_Z])
            if self._putdown_sub == "lower":
                self._putdown_sub = "open"
                pts = _interp_segment(p, down, max_step=0.010)
                return {"name": "lower cube to table", "points": pts, "grippers": [-1.0] * len(pts)}
            if self._putdown_sub == "open":
                self._putdown_sub = "retract"
                pts = _hold_points(down, 10)
                return {"name": "release cube", "points": pts, "grippers": [1.0] * len(pts)}
            if self._putdown_sub == "retract":
                self._putdown_sub = "retracting"
                self._sub_enter_step = o.step
                pts = _interp_segment(p, up, max_step=0.012)
                return {"name": "retract after release", "points": pts, "grippers": [1.0] * len(pts)}
            return None

        # ---- Done: hold final cube high
        if self.phase == "done":
            xy = self._target_xy()
            pts = _hold_points(np.array([xy[0], xy[1], LIFT_Z + 0.01]), 12)
            return {"name": "hold final cube", "points": pts, "grippers": [-1.0] * len(pts)}

        return None

    def before_query(self, o) -> list[str]:
        """Before each pi0.5 query in `pick`, keep the target XY fresh if hovering above it."""
        if self.phase != "pick":
            return []
        tgt = self._current_target()
        if tgt is None:
            return []
        xy_d = float(np.linalg.norm(o.p[:2] - tgt.xy))
        if xy_d < 0.06 and 0.07 < float(o.p[2]) < 0.19 and o.finger > FINGER_OPEN_MIN:
            msg = self._relocalize_target(o)
            if msg:
                return [msg]
        return []

    def gripper(self, o, cmd: float) -> float:
        if self.phase in ("lift", "done"):
            return -1.0
        return cmd

    def update(self, o) -> list[str]:
        ev: list[str] = []

        # Always observe highlights during button press / early steps (zero cost when no white disc)
        if self.phase in ("button_press", "wait_highlight") or o.step <= 120:
            eef = np.concatenate([np.asarray(o.p, dtype=float), np.asarray(o.rpy, dtype=float)])
            self.tracker.observe(o.step, o.rgb, o.depth, o.extrinsic, o.q, eef, o.finger, stride=2)

        # ---- Phase 1 completion: button press done (measured open + safe height, or safety timeout)
        if self.phase == "button_press" and self._btn_sub == "opening":
            opened = (o.finger >= FINGER_OPEN_MIN and float(o.p[2]) >= BUTTON_SAFE_Z - 0.025)
            timed = (o.step - self._sub_enter_step) >= 12
            if opened or timed:
                self._btn_sub = "done"
                if self.tracker.frames_with_highlight > 0 or o.step >= 35:
                    ev.append(f"button pressed (highlights seen in {self.tracker.frames_with_highlight} frames)")
                    ev.extend(self._commit_targets(o.p))
                    self._set_phase("pick", o.step)
                else:
                    ev.append("button pressed early; waiting briefly for highlights")
                    self._set_phase("wait_highlight", o.step)
            return ev

        if self.phase == "wait_highlight":
            if self.tracker.frames_with_highlight > 0 or (o.step - self._stage_enter_step) >= 25:
                ev.extend(self._commit_targets(o.p))
                self._set_phase("pick", o.step)
            return ev

        # ---- Phase 2: Pick monitoring (grasp confirmation, empty close, hover timeout)
        if self.phase == "pick":
            tgt = self._current_target()
            if tgt is None:
                self._set_phase("done", o.step)
                return ["all targets handled"]

            is_closing = o.cmd_gripper < 0
            held = is_closing and (FINGER_HELD_LO <= o.finger <= FINGER_HELD_HI) and float(o.p[2]) < 0.060
            empty_close = is_closing and (o.finger < FINGER_EMPTY_MAX)

            if held:
                self._grasp_hold_steps += 1
                self._empty_close_steps = 0
                if self._grasp_hold_steps >= 3:
                    ev.append(f"grasp confirmed on cube_{tgt.idx} ({tgt.colour}, finger={o.finger:.4f})")
                    self._set_phase("lift", o.step)
                    return ev
            else:
                self._grasp_hold_steps = 0

            if empty_close:
                self._empty_close_steps += 1
            else:
                self._empty_close_steps = 0

            timed_out = (o.step - self._stage_enter_step) >= 110
            if self._empty_close_steps >= 8 or timed_out:
                why = "empty close" if self._empty_close_steps >= 8 else "pick hover timeout"
                act = self.retry.fail(f"cube_{tgt.idx}", approach=tuple(np.round(self._active_offset, 3)), why=why)
                self._empty_close_steps = 0
                self._stage_enter_step = o.step
                if act == "give_up":
                    ev.append(f"giving up on cube_{tgt.idx} after {self.retry.count(f'cube_{tgt.idx}')} fails; advancing")
                    self.target_pos += 1
                    self._active_offset = np.zeros(2, dtype=float)
                    if self.target_pos >= len(self.target_indices):
                        self._set_phase("done", o.step)
                    else:
                        self._set_phase("pick", o.step)
                    return ev
                # Re-localize cube & pick next retry offset
                reloc = self._relocalize_target(o)
                if reloc:
                    ev.append(reloc)
                nxt_off = self.retry.next_approach(f"cube_{tgt.idx}", RETRY_OFFSETS)
                self._active_offset = np.asarray(nxt_off if nxt_off is not None else (0.0, 0.0), dtype=float)
                self._pending_reopen = True
                # After 2 failed pi0.5 attempts on this cube, engage precision contact grasp
                if self.retry.count(f"cube_{tgt.idx}") >= 2:
                    self._pending_precision_grasp = True
                self._changed = True
                self._rebuild_stage()
                ev.append(f"retry cube_{tgt.idx} ({why}) offset={self._active_offset.tolist()} precision={self._pending_precision_grasp}")
                return ev
            return ev

        # ---- Phase 3: Lift monitoring (slip detection + completion)
        if self.phase == "lift":
            tgt = self._current_target()
            if o.finger < FINGER_EMPTY_MAX:
                # Slipped during lift!
                act = self.retry.fail(f"cube_{tgt.idx if tgt else 0}", approach="lift_slip", why="cube slipped during lift")
                reloc = self._relocalize_target(o)
                if reloc:
                    ev.append(reloc)
                self._pending_reopen = True
                if self.retry.count(f"cube_{tgt.idx if tgt else 0}") >= 2:
                    self._pending_precision_grasp = True
                self._set_phase("pick", o.step)
                ev.append(f"slip detected during lift -> retry pick ({act})")
                return ev

            if float(o.p[2]) >= LIFT_Z - 0.018:
                self._lift_hold_steps += 1
                if self._lift_hold_steps >= 5:
                    if tgt is not None:
                        self.retry.success(f"cube_{tgt.idx}")
                        if tgt.idx not in self.picked_indices:
                            self.picked_indices.append(tgt.idx)
                    is_last = self.target_pos >= len(self.target_indices) - 1
                    if is_last:
                        ev.append(f"final cube_{tgt.idx if tgt else -1} lifted to z={o.p[2]:.3f}")
                        self._set_phase("done", o.step)
                    else:
                        ev.append(f"cube_{tgt.idx if tgt else -1} lifted to z={o.p[2]:.3f}; putting down before next")
                        self._putdown_sub = "lower"
                        self._set_phase("putdown", o.step)
                    return ev
            return ev

        # ---- Phase 4: Putdown completion -> advance to next highlighted cube
        if self.phase == "putdown" and self._putdown_sub == "retracting":
            retracted = (float(o.p[2]) >= LIFT_Z - 0.025 and o.finger >= FINGER_OPEN_MIN)
            timed = (o.step - self._sub_enter_step) >= 22
            if retracted or timed:
                self._putdown_sub = "done"
                self.target_pos += 1
                self._active_offset = np.zeros(2, dtype=float)
                self._pending_reopen = False
                self._pending_precision_grasp = False
                if self.target_pos >= len(self.target_indices):
                    ev.append("all highlighted cubes picked")
                    self._set_phase("done", o.step)
                else:
                    nxt = self._current_target()
                    ev.append(f"advancing to target {self.target_pos + 1}/{len(self.target_indices)}: cube_{nxt.idx} ({nxt.colour})")
                    self._set_phase("pick", o.step)
            return ev

        return ev

    def ledger(self) -> dict:
        return {
            "phase": self.phase,
            "stage": self.stage().name,
            "button_xy": np.round(self.button.xy, 4).tolist(),
            "n_cubes": len(self.cubes),
            "targets": list(self.target_indices),
            "picked": list(self.picked_indices),
            "highlight": self.tracker.summary(),
            "retry": self.retry.summary(),
        }


def build_plus(ctx) -> PickHighlightField:
    """Compile PickHighlight from the reset observation (zero VLM calls)."""
    p0 = ctx.reset
    rgb0 = p0.get("rgb")
    depth0 = p0.get("depth")
    ext0 = p0.get("extrinsic")
    K0 = p0.get("intrinsics")
    q0 = p0.get("joints")
    eef0 = p0.get("eef")
    finger0 = p0.get("finger") if p0.get("finger") is not None else 0.04

    if rgb0 is None or depth0 is None or ext0 is None:
        raise RuntimeError("PickHighlight build_plus requires front rgb, depth, and extrinsic")

    button, cubes, _world0, tbl_mask0 = detect_scene_objects(rgb0, depth0, ext0, K0, q0, eef0, float(finger0))
    if button is None:
        raise RuntimeError("PickHighlight: could not detect button at reset")
    if not cubes:
        raise RuntimeError("PickHighlight: could not detect any cubes at reset")

    tracker = HighlightTracker(rgb0=rgb0, table_mask0=tbl_mask0, cubes=cubes, button_xy=button.xy, K=K0)
    if ctx.log:
        ctx.log(
            f"PickHighlight build_plus: button=({button.xy[0]:+.3f},{button.xy[1]:+.3f}) "
            f"cubes={len(cubes)} [" + ", ".join(f"{c.idx}:{c.colour}({c.xy[0]:+.3f},{c.xy[1]:+.3f})" for c in cubes) + "]"
        )
    return PickHighlightField(ctx, button, cubes, tracker, K=K0)
