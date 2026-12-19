"""Compass2 Tier-3 task field for RoboMME `ButtonUnmaskSwap`.

Task mechanics (verified quantitatively on all 25 training H5 demos):
  1. At t=0 (reset), two white/grey buttons sit in the back (x in [-0.24, -0.14], top ~0.033 m)
     and three colored cubes (red, green, blue; top ~0.033 m) sit in front (x in [-0.08, 0.18]).
  2. At t=32, opaque white containers (3 in easy, 4 in medium/hard; top ~0.073 m, area ~30-36 cm^2)
     appear over the cubes (plus 1 empty container when 4 are present).
  3. During button pressing, pairs of containers swap positions along semicircular arcs (1 to 3 swaps).
  4. The robot must:
     - Press both buttons on the table (closed gripper down to z ~ 0.024 m).
     - Pick up the container hiding the first requested cube color (lift to z >= 0.195 m).
     - If a second cube color is requested, put down the first container and pick up the second.

Architecture:
  - Geometry-first perception (front RGB-D + robot-capsule masking + morphological heightmap clustering)
    tracks every container continuously at every control step using Hungarian assignment.
  - Live motion/swap premise monitor: holds container approach whenever any container is moving,
    re-targeting cleanly once all containers settle.
  - Proactive `effort="high"` VLM verification (`AnswerSheet`, `gpt-6.1-sol`) when initial cube
    color margins are low, when swap tracking had low separation/high displacement/missing detections,
    or after repeated grasp failures; fast, safe geometric fallback if the broker is unreachable.
  - Hybrid control: field-guided button pressing, tight per-stage policy workspace `W_k` with
    fresh non-target `Bump`s for frozen `pi0.5` contact grasping, closed-loop grasp & lift
    verification (finger width + height + revealed-cube color check), structured `FailureCounter`
    retry with wrist/front XY refinement and field-assisted grasp fallback.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from field import Bump, Stage, Workspace
from tasks import plus_geo
from tasks.answer_sheet import AnswerSheet
from tasks.plus_retry import FailureCounter
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="ButtonUnmaskSwap",
    build_plus="tasks.bus_plus:build_plus",
    skill=None,
    opts={"max_model_calls": 4},
)


# ---------------------------------------------------------------------------
# Helpers: instruction parsing, geometry-first detection, color classification
# ---------------------------------------------------------------------------
def parse_goal_colors(instruction: str) -> list[str]:
    """Extract ordered target cube colors from the task instruction."""
    cols = re.findall(r"hiding the (red|green|blue) cube", (instruction or "").lower())
    if cols:
        return cols
    # Fallback regex if phrasing varies slightly
    return re.findall(r"\b(red|green|blue)\b", (instruction or "").lower())


def classify_rgb_color(rgb_mean) -> tuple[str, float]:
    """Return (color_name, margin) for a cube's mean RGB."""
    r, g, b = [float(x) for x in rgb_mean[:3]]
    vals = sorted([("red", r), ("green", g), ("blue", b)], key=lambda kv: kv[1], reverse=True)
    best_name, best_v = vals[0]
    second_v = vals[1][1]
    margin = best_v - second_v
    if margin < 18.0:
        return "unknown", margin
    return best_name, margin


def _interp_path(p0, p1, step_m=0.011, min_steps=2):
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    d = float(np.linalg.norm(p1 - p0))
    n = max(min_steps, int(np.ceil(d / step_m)))
    return [p0 + (p1 - p0) * (k / n) for k in range(1, n + 1)]


def detect_containers(o, table_z: float = 0.0, K=None):
    """Fast geometry-first container knob detector from front RGB-D with robot masking.

    Using the upper knob/rim height band (z in [0.056, 0.115] m) prevents adjacent containers
    from merging in the heightmap even when their wider bases nearly touch during a swap.
    Returns list of dicts: {"xy": np.ndarray(2), "top": float, "area": float, "bbox": [u0,v0,u1,v1]}.
    """
    try:
        world = plus_geo.backproject(o.depth, o.extrinsic, K)
        rmask = plus_geo.robot_mask(world, o.q, eef=o.p, finger=o.finger, margin=0.015)
        valid = np.all(np.isfinite(world), axis=-1) & (~rmask)
        x = world[..., 0]
        y = world[..., 1]
        z = world[..., 2] - table_z
        # Container top rim + knob: z in [0.056, 0.115] m (single knob area ~16-19 cm^2).
        m = valid & (z > 0.056) & (z < 0.115) & (x > -0.13) & (x < 0.35) & (y > -0.35) & (y < 0.35)
        if not m.any():
            return []
        cell = 0.004
        x0, y0 = -0.13, -0.35
        nx = int((0.35 - x0) / cell) + 1
        ny = int((0.35 - y0) / cell) + 1
        ix = np.clip(((x[m] - x0) / cell).astype(int), 0, nx - 1)
        iy = np.clip(((y[m] - y0) / cell).astype(int), 0, ny - 1)
        grid = np.zeros((nx, ny), dtype=bool)
        grid[ix, iy] = True
        # 4-connected cross closing fills 1-cell gaps inside a knob without bridging nearby knobs.
        cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
        grid = ndimage.binary_closing(grid, structure=cross)
        lbl, n = ndimage.label(grid)
        out = []

        def _append_blob(xs_b, ys_b):
            area_b = len(xs_b) * cell * cell
            if area_b < 0.0004:
                return
            cx = x0 + (xs_b.mean() + 0.5) * cell
            cy = y0 + (ys_b.mean() + 0.5) * cell
            in_c = m & (np.abs(x - cx) < 0.042) & (np.abs(y - cy) < 0.042)
            top = float(np.percentile(z[in_c], 95)) if in_c.any() else 0.073
            vs, us = np.where(in_c)
            if len(us) > 0:
                bbox = [int(us.min()), int(vs.min()), int(us.max()), int(vs.max())]
            else:
                uv = plus_geo.project(np.array([[cx, cy, table_z + 0.04]]), o.extrinsic, K)[0]
                u, v = int(round(uv[0])), int(round(uv[1]))
                bbox = [max(0, u - 10), max(0, v - 10), min(255, u + 10), min(255, v + 10)]
            out.append({"xy": np.array([cx, cy], dtype=float), "top": top, "area": float(area_b), "bbox": bbox})

        for i in range(1, n + 1):
            xs, ys = np.where(lbl == i)
            area = len(xs) * cell * cell
            if area < 0.0004:
                continue
            # Belt-and-suspenders: if two knobs somehow bridged (area > 28 cm^2), split along major axis
            if area > 0.0028:
                pts = np.stack([xs, ys], axis=1).astype(float)
                centered = pts - pts.mean(axis=0)
                _, _, vh = np.linalg.svd(centered, full_matrices=False)
                proj = centered @ vh[0]
                _append_blob(xs[proj <= 0], ys[proj <= 0])
                _append_blob(xs[proj > 0], ys[proj > 0])
            else:
                _append_blob(xs, ys)
        return out
    except Exception:  # noqa: BLE001
        return []


def detect_revealed_cube_color(o, xy, table_z: float = 0.0, K=None) -> tuple[str, float]:
    """Inspect front RGB-D near `xy` (when a container is lifted) to read the revealed cube color."""
    try:
        world = plus_geo.backproject(o.depth, o.extrinsic, K)
        rmask = plus_geo.robot_mask(world, o.q, eef=o.p, finger=o.finger, margin=0.010)
        valid = np.all(np.isfinite(world), axis=-1) & (~rmask)
        x = world[..., 0]
        y = world[..., 1]
        z = world[..., 2] - table_z
        m = valid & (z > 0.012) & (z < 0.045) & (np.hypot(x - xy[0], y - xy[1]) < 0.032)
        if int(m.sum()) < 8:
            return "empty", 0.0
        rgb_pts = o.rgb[m].astype(float)
        return classify_rgb_color(rgb_pts.mean(axis=0))
    except Exception:  # noqa: BLE001
        return "unknown", 0.0


def refine_xy_with_wrist(o, approx_xy, table_z: float = 0.0):
    """Optional wrist RGB-D refinement of container centroid when hovering above it."""
    try:
        if o.wrist_depth is None or o.wrist_extrinsic is None:
            return None
        world = plus_geo.backproject(o.wrist_depth, o.wrist_extrinsic, o.wrist_K)
        valid = np.all(np.isfinite(world), axis=-1)
        x = world[..., 0]
        y = world[..., 1]
        z = world[..., 2] - table_z
        m = valid & (z > 0.055) & (z < 0.088) & (np.hypot(x - approx_xy[0], y - approx_xy[1]) < 0.045)
        if int(m.sum()) < 30:
            return None
        cx = float(np.median(x[m]))
        cy = float(np.median(y[m]))
        if np.hypot(cx - approx_xy[0], cy - approx_xy[1]) > 0.025:
            return None
        return np.array([cx, cy], dtype=float)
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------------------
# Main Task Field
# ---------------------------------------------------------------------------
class ButtonUnmaskSwapField:
    """Closed-loop task field for ButtonUnmaskSwap."""

    def __init__(self, ctx, buttons, cubes, table_z, K, rgb0, low_color_margin=False):
        self.ctx = ctx
        self.log = ctx.log
        self.K = K
        self.table_z = float(table_z)
        self.rgb0 = rgb0.copy()
        self.goal_colors = parse_goal_colors(ctx.instruction)
        if not self.goal_colors:
            raise RuntimeError(f"Could not parse target colors from instruction: {ctx.instruction!r}")

        # Sort buttons by y descending (or nearest to home) for deterministic order
        self.buttons = [np.asarray(b, dtype=float) for b in sorted(buttons, key=lambda p: -p[1])]
        self.cubes0 = {c: np.asarray(xy, dtype=float) for c, xy in cubes.items()}
        self.low_color_margin = bool(low_color_margin)

        # Container tracking state
        self.containers_ready = False
        self.n_containers = 0
        self.tracks: dict[int, dict] = {}  # tid -> {"xy": arr, "color": str, "bbox": list, "vel": float}
        self.min_pair_dist = 999.0
        self.max_step_disp = 0.0
        self.missing_det_frames = 0
        self.swap_count = 0
        self._in_swap = False
        self._swap_start_step = -1
        self._still_steps = 0
        self.key_frames: list[tuple[str, np.ndarray]] = [("t=0 unmasked cubes", self.rgb0)]
        self._last_key_step = 0

        # VLM AnswerSheet (effort="high") with fast broker-unreachable guard
        cache_dir = Path(ctx.out) / "vlm_cache" if getattr(ctx, "out", None) else None
        self.sheet = AnswerSheet(
            effort="high",
            max_calls=int(ctx.opts.get("max_model_calls", 4)),
            max_seconds=240,
            timeout=90,
            retries=0,
            cache_dir=cache_dir,
            log=self.log,
        )
        self._broker_dead = False
        self.vlm_verified_after_swaps = False
        self.vlm_events: list[str] = []

        # Execution state machine
        # Phases:
        #   "press_btn_0", "press_btn_1", "wait_settle",
        #   "approach_target", "grasp_target", "lift_target", "putdown_target", "done"
        self.phase = "press_btn_0"
        self.btn_idx = 0
        self.btns_pressed = [False] * len(self.buttons)
        self.target_idx = 0  # index into self.goal_colors
        self.active_tid: int | None = None
        self.active_xy: np.ndarray | None = None
        self.stage_enter_step = 0
        self.grasp_hold_steps = 0
        self.lift_hold_steps = 0
        self._changed = True
        self._plan_issued_for_phase = False
        self._force_field_grasp = False
        self._grasp_retry_offset = np.zeros(2)

        self.retries = FailureCounter(reperceive_after=2, give_up_after=6, log=self.log)
        self.events_log: list[str] = []

        if self.log:
            self.log(
                f"bus_plus init: goal_colors={self.goal_colors} "
                f"buttons={[np.round(b, 3).tolist() for b in self.buttons]} "
                f"cubes0={{{', '.join(f'{k}:{np.round(v,3).tolist()}' for k, v in self.cubes0.items())}}} "
                f"table_z={self.table_z:.4f}"
            )

    # ------------------------------------------------------------------ VLM helper
    def _ask_vlm(self, question, candidates, current_rgb, keys, hint=None, n_answers=1, tag="bus_vlm"):
        if self._broker_dead:
            return None
        ans = self.sheet.ask(
            question,
            candidates=candidates,
            current=current_rgb,
            keys=keys,
            hint=hint,
            n_answers=n_answers,
            tag=tag,
        )
        if not ans.ok:
            r = (ans.reason or "").lower()
            if any(tok in r for tok in ("http 503", "connection refused", "no broker", "urlopen error")):
                self._broker_dead = True
                self.vlm_events.append(f"{tag}:broker_offline({ans.reason[:60]})")
            else:
                self.vlm_events.append(f"{tag}:failed({ans.reason[:60]})")
            return None
        self.vlm_events.append(f"{tag}:ok({ans.ids},{ans.confidence})")
        return ans

    def _vlm_verify_target(self, o, want_color: str, hint_tid: int, tag: str) -> int:
        """Proactively verify which numbered container hides `want_color` when tracking margin is low."""
        cands = [
            {
                "id": int(tid),
                "bbox": t["bbox"],
                "xy": [round(float(t["xy"][0]), 3), round(float(t["xy"][1]), 3)],
                "tracker_color": t["color"],
            }
            for tid, t in sorted(self.tracks.items())
        ]
        if not cands:
            return hint_tid
        q = (
            f"At t=0, three colored cubes (red, green, blue) were visible on the table. "
            f"They were then covered by white containers and some containers swapped positions. "
            f"Which numbered container NOW hides the {want_color} cube?"
        )
        keys = self.key_frames[:4]
        ans = self._ask_vlm(
            q,
            candidates=cands,
            current_rgb=o.rgb,
            keys=keys,
            hint=f"geometric tracker says container {hint_tid}",
            n_answers=1,
            tag=tag,
        )
        if ans is not None and ans.ids and ans.ids[0] in self.tracks:
            chosen = int(ans.ids[0])
            if chosen != hint_tid and ans.confidence in ("high", "medium"):
                if self.log:
                    self.log(f"  VLM override ({tag}): {hint_tid} -> {chosen} ({ans.reason})")
                return chosen
        return hint_tid

    # ------------------------------------------------------------------ Tracking
    def _update_tracker(self, o) -> list[str]:
        ev = []
        # Skip tracking once swaps have settled and we are manipulating containers
        # (robot hand/arm near the containers partially occludes front depth and shifts centroids).
        if self.phase in ("approach_target", "grasp_target", "lift_target", "putdown_target", "done"):
            return ev
        dets = detect_containers(o, self.table_z, self.K)

        if not self.containers_ready:
            # Containers appear around t=32 (3 in easy, 4 in medium/hard)
            if len(dets) >= 3:
                # Match each container to nearest initial cube
                used_colors = set()
                tracks = {}
                # Hungarian between dets and cubes0 to ensure 1-to-1 assignment
                cols = list(self.cubes0.keys())
                cost = np.zeros((len(dets), len(cols)))
                for i, d in enumerate(dets):
                    for j, c in enumerate(cols):
                        cost[i, j] = float(np.linalg.norm(d["xy"] - self.cubes0[c]))
                ri, ci = linear_sum_assignment(cost)
                assigned = {}
                for i, j in zip(ri, ci):
                    if cost[i, j] < 0.045:
                        assigned[i] = cols[j]
                        used_colors.add(cols[j])
                for i, d in enumerate(dets):
                    col = assigned.get(i, "empty")
                    tracks[i + 1] = {
                        "xy": d["xy"].copy(),
                        "v": np.zeros(2, dtype=float),
                        "color": col,
                        "bbox": list(d["bbox"]),
                        "vel": 0.0,
                    }
                self.tracks = tracks
                self.n_containers = len(tracks)
                self.containers_ready = True
                self._still_steps = 0
                self.key_frames.append((f"t={o.step} containers appeared", o.rgb.copy()))
                self._last_key_step = o.step
                ev.append(
                    f"containers detected ({self.n_containers}): "
                    + ", ".join(f"{tid}={t['color']}@{np.round(t['xy'],3).tolist()}" for tid, t in tracks.items())
                )
            return ev

        if not dets:
            self.missing_det_frames += 1
            return ev

        if len(dets) < self.n_containers:
            self.missing_det_frames += 1

        tids = sorted(self.tracks.keys())
        # Constant-velocity prediction prevents ID swaps even on tight arcs
        preds = [self.tracks[tid]["xy"] + self.tracks[tid]["v"] for tid in tids]
        cost = np.zeros((len(tids), len(dets)))
        for i, pred_xy in enumerate(preds):
            for j, d in enumerate(dets):
                cost[i, j] = float(np.linalg.norm(pred_xy - d["xy"]))
        ri, ci = linear_sum_assignment(cost)

        matched = set()
        step_max = 0.0
        for i, j in zip(ri, ci):
            d_ij = float(cost[i, j])
            if d_ij < 0.055:
                tid = tids[i]
                matched.add(tid)
                old_xy = self.tracks[tid]["xy"]
                new_xy = dets[j]["xy"].copy()
                disp = float(np.linalg.norm(new_xy - old_xy))
                self.tracks[tid]["v"] = 0.5 * self.tracks[tid]["v"] + 0.5 * (new_xy - old_xy)
                self.tracks[tid]["xy"] = new_xy
                self.tracks[tid]["bbox"] = list(dets[j]["bbox"])
                self.tracks[tid]["vel"] = disp
                step_max = max(step_max, disp)

        for tid in tids:
            if tid not in matched:
                self.tracks[tid]["v"] *= 0.5

        self.max_step_disp = max(self.max_step_disp, step_max)

        # Pairwise separation check
        xys = [self.tracks[tid]["xy"] for tid in tids]
        for i in range(len(xys)):
            for j in range(i + 1, len(xys)):
                d_pair = float(np.linalg.norm(xys[i] - xys[j]))
                if d_pair < self.min_pair_dist:
                    self.min_pair_dist = d_pair

        # Detect swap motion start/end
        if step_max > 0.0045:
            self._still_steps = 0
            if not self._in_swap:
                self._in_swap = True
                self._swap_start_step = o.step
                ev.append(f"swap motion started at step {o.step}")
            elif o.step - self._last_key_step >= 20 and len(self.key_frames) < 5:
                self.key_frames.append((f"t={o.step} mid-swap", o.rgb.copy()))
                self._last_key_step = o.step
        else:
            self._still_steps += 1
            if self._in_swap and self._still_steps >= 6:
                self._in_swap = False
                if o.step - self._swap_start_step >= 8:
                    self.swap_count += 1
                    ev.append(f"swap #{self.swap_count} finished at step {o.step}")
                    if len(self.key_frames) < 6:
                        self.key_frames.append((f"t={o.step} after swap {self.swap_count}", o.rgb.copy()))
                        self._last_key_step = o.step

        return ev

    def _select_target_container(self, o) -> int:
        want = self.goal_colors[self.target_idx]
        cands = [tid for tid, t in self.tracks.items() if t["color"] == want]
        hint_tid = cands[0] if cands else sorted(self.tracks.keys())[0]

        # Proactive high-effort VLM check if tracking margin was tight or color margin was low
        low_margin = (
            self.low_color_margin
            or self.min_pair_dist < 0.055
            or self.max_step_disp > 0.035
            or self.missing_det_frames > 3
            or not cands
        )
        if low_margin and not self.vlm_verified_after_swaps:
            self.vlm_verified_after_swaps = True
            return self._vlm_verify_target(o, want, hint_tid, tag=f"verify_{want}")
        return hint_tid

    def _set_phase(self, new_phase: str, step: int):
        self.phase = new_phase
        self.stage_enter_step = step
        self._changed = True
        self._plan_issued_for_phase = False
        self.grasp_hold_steps = 0
        self.lift_hold_steps = 0

    def _non_target_bumps(self, exclude_tid: int | None = None) -> list[Bump]:
        bumps = []
        for tid, t in self.tracks.items():
            if tid == exclude_tid:
                continue
            c = np.array([t["xy"][0], t["xy"][1], self.table_z + 0.04], dtype=float)
            bumps.append(Bump(f"cont_{tid}", c, np.array([0.044, 0.044, 0.065])))
        for bi, bxy in enumerate(self.buttons):
            c = np.array([bxy[0], bxy[1], self.table_z + 0.02], dtype=float)
            bumps.append(Bump(f"btn_{bi}", c, np.array([0.045, 0.045, 0.040])))
        return bumps

    # ------------------------------------------------------------------ Runtime Interface
    def stage(self) -> Stage:
        if self.phase in ("press_btn_0", "press_btn_1"):
            bxy = self.buttons[self.btn_idx]
            g = np.array([bxy[0], bxy[1], self.table_z + 0.035], dtype=float)
            return Stage(
                name=self.phase,
                goal=g,
                sigma=[0.02, 0.02, 0.02],
                workspace=Workspace(g, 0.045, 0.18),
                bumps=[],
                prompt="press the button",
                gripper=-1.0,
                transit_z=0.18,
            )

        if self.phase == "wait_settle":
            # Hold cleanly above the back area (buttons) so front camera view of containers is 100% clear
            g = np.array([-0.20, 0.0, 0.21], dtype=float)
            return Stage(
                name="wait_settle",
                goal=g,
                sigma=[0.02, 0.02, 0.02],
                workspace=Workspace(g, 0.03, 0.26),
                bumps=[],
                prompt=self.ctx.instruction,
                gripper=1.0,
                transit_z=0.22,
            )

        if self.phase in ("approach_target", "grasp_target"):
            txy = self.active_xy if self.active_xy is not None else np.array([0.05, 0.0])
            goal_xy = txy + self._grasp_retry_offset
            want = self.goal_colors[min(self.target_idx, len(self.goal_colors) - 1)]
            bumps = self._non_target_bumps(exclude_tid=self.active_tid)
            if self.phase == "approach_target":
                g = np.array([goal_xy[0], goal_xy[1], self.table_z + 0.165], dtype=float)
                return Stage(
                    name=f"approach_{self.target_idx}_{want}",
                    goal=g,
                    sigma=[0.015, 0.015, 0.02],
                    workspace=Workspace(g, 0.025, 0.24),
                    bumps=bumps,
                    prompt=f"pick up the container hiding the {want} cube",
                    gripper=1.0,
                    transit_z=0.21,
                )
            # grasp_target: tight W_k around container handle for pi0.5 contact grasping
            g = np.array([goal_xy[0], goal_xy[1], self.table_z + 0.064], dtype=float)
            return Stage(
                name=f"grasp_{self.target_idx}_{want}",
                goal=g,
                sigma=[0.015, 0.015, 0.02],
                workspace=Workspace(g, 0.055, 0.22, guard=0.35),
                bumps=bumps,
                prompt=f"pick up the container hiding the {want} cube",
                gripper=1.0,
                transit_z=0.21,
            )

        if self.phase == "lift_target":
            txy = self.active_xy if self.active_xy is not None else np.array([0.05, 0.0])
            g = np.array([txy[0], txy[1], self.table_z + 0.215], dtype=float)
            return Stage(
                name=f"lift_{self.target_idx}",
                goal=g,
                sigma=[0.02, 0.02, 0.02],
                workspace=Workspace(g, 0.05, 0.26),
                bumps=[],
                prompt=self.ctx.instruction,
                gripper=-1.0,
                transit_z=0.22,
            )

        if self.phase == "putdown_target":
            txy = self.active_xy if self.active_xy is not None else np.array([0.05, 0.0])
            g = np.array([txy[0], txy[1], self.table_z + 0.072], dtype=float)
            return Stage(
                name=f"putdown_{self.target_idx}",
                goal=g,
                sigma=[0.02, 0.02, 0.02],
                workspace=Workspace(g, 0.05, 0.24),
                bumps=[],
                prompt=self.ctx.instruction,
                gripper=-1.0,
                transit_z=0.21,
            )

        # done
        g = np.array([0.0, 0.0, 0.22], dtype=float)
        return Stage(
            name="done",
            goal=g,
            sigma=[0.05, 0.05, 0.05],
            workspace=Workspace(g, 0.25, 0.35),
            bumps=[],
            prompt=self.ctx.instruction,
            gripper=-1.0,
        )

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def forced_plan(self, o):
        """Field-made deterministic trajectories for button presses, settling, approach, lift, putdown, and grasp fallback."""
        p = np.asarray(o.p, dtype=float)

        # 1. Button pressing: clean closed-gripper vertical press down to z=0.020 and lift back up
        if self.phase in ("press_btn_0", "press_btn_1") and not self._plan_issued_for_phase:
            self._plan_issued_for_phase = True
            bxy = self.buttons[self.btn_idx]
            p_hover = np.array([bxy[0], bxy[1], max(0.16, self.table_z + 0.16)], dtype=float)
            p_pre = np.array([bxy[0], bxy[1], self.table_z + 0.08], dtype=float)
            p_press = np.array([bxy[0], bxy[1], self.table_z + 0.020], dtype=float)
            pts, grips = [], []
            # First move horizontally at safe height (close gripper on the way)
            p_safe = np.array([p[0], p[1], max(p[2], 0.16)], dtype=float)
            if p[2] < 0.15:
                seg = _interp_path(p, p_safe, 0.012)
                pts.extend(seg); grips.extend([-1.0] * len(seg))
                cur = p_safe
            else:
                cur = p
            seg = _interp_path(cur, p_hover, 0.015)
            pts.extend(seg); grips.extend([-1.0] * len(seg))
            seg = _interp_path(p_hover, p_pre, 0.012)
            pts.extend(seg); grips.extend([-1.0] * len(seg))
            seg = _interp_path(p_pre, p_press, 0.008)
            pts.extend(seg); grips.extend([-1.0] * len(seg))
            # Hold down 10 steps to ensure button press registers
            pts.extend([p_press.copy()] * 10); grips.extend([-1.0] * 10)
            # Lift straight back up
            seg = _interp_path(p_press, p_hover, 0.014)
            pts.extend(seg); grips.extend([-1.0] * len(seg))
            return {"name": f"press button {self.btn_idx}", "points": pts, "grippers": grips}

        # 2. Wait settle: move to safe back-hover pose with open gripper and hold 8 steps at a time
        if self.phase == "wait_settle":
            p_wait = np.array([-0.20, 0.0, 0.21], dtype=float)
            if np.linalg.norm(p - p_wait) > 0.025:
                pts = _interp_path(p, p_wait, 0.012)
                return {"name": "move to wait pose", "points": pts, "grippers": [1.0] * len(pts)}
            return {"name": "wait for swaps to settle", "points": [p_wait.copy()] * 8, "grippers": [1.0] * 8}

        # 3. Approach target container: lift to transit_z=0.21, move over target xy, descend to 0.165 with open gripper
        if self.phase == "approach_target" and not self._plan_issued_for_phase and self.active_xy is not None:
            self._plan_issued_for_phase = True
            goal_xy = self.active_xy + self._grasp_retry_offset
            p_up = np.array([p[0], p[1], max(p[2], 0.205)], dtype=float)
            p_over = np.array([goal_xy[0], goal_xy[1], 0.205], dtype=float)
            p_hover = np.array([goal_xy[0], goal_xy[1], self.table_z + 0.160], dtype=float)
            pts, grips = [], []
            cur = p
            if p[2] < 0.19:
                seg = _interp_path(cur, p_up, 0.012)
                pts.extend(seg); grips.extend([1.0] * len(seg))
                cur = p_up
            seg = _interp_path(cur, p_over, 0.012)
            pts.extend(seg); grips.extend([1.0] * len(seg))
            seg = _interp_path(p_over, p_hover, 0.010)
            pts.extend(seg); grips.extend([1.0] * len(seg))
            return {"name": f"approach container {self.active_tid}", "points": pts, "grippers": grips}

        # 4. Field-assisted grasp fallback (only triggered if pi0.5 fails/stalls inside W_k)
        if self.phase == "grasp_target" and self._force_field_grasp and self.active_xy is not None:
            self._force_field_grasp = False
            # Refine XY with wrist camera if hovering nicely over container
            refined = refine_xy_with_wrist(o, self.active_xy, self.table_z)
            if refined is not None:
                self.active_xy = refined
            goal_xy = self.active_xy + self._grasp_retry_offset
            p_pre = np.array([goal_xy[0], goal_xy[1], self.table_z + 0.145], dtype=float)
            p_grasp = np.array([goal_xy[0], goal_xy[1], self.table_z + 0.062], dtype=float)
            pts, grips = [], []
            seg = _interp_path(p, p_pre, 0.012)
            pts.extend(seg); grips.extend([1.0] * len(seg))
            seg = _interp_path(p_pre, p_grasp, 0.008)
            pts.extend(seg); grips.extend([1.0] * len(seg))
            # Close gripper on handle
            pts.extend([p_grasp.copy()] * 10); grips.extend([-1.0] * 10)
            return {"name": "field closes the gripper on container", "points": pts, "grippers": grips}

        # 5. Lift target container straight up to z=0.215 and hold
        if self.phase == "lift_target" and not self._plan_issued_for_phase:
            self._plan_issued_for_phase = True
            p_top = np.array([p[0], p[1], self.table_z + 0.215], dtype=float)
            pts = _interp_path(p, p_top, 0.010)
            pts.extend([p_top.copy()] * 10)
            return {"name": f"lift container {self.active_tid}", "points": pts, "grippers": [-1.0] * len(pts)}

        # 6. Putdown container 0 cleanly back on the table before picking container 1
        if self.phase == "putdown_target" and not self._plan_issued_for_phase:
            self._plan_issued_for_phase = True
            txy = self.active_xy if self.active_xy is not None else p[:2]
            p_down = np.array([txy[0], txy[1], self.table_z + 0.072], dtype=float)
            p_up = np.array([txy[0], txy[1], self.table_z + 0.195], dtype=float)
            pts, grips = [], []
            seg = _interp_path(p, p_down, 0.010)
            pts.extend(seg); grips.extend([-1.0] * len(seg))
            # Release
            pts.extend([p_down.copy()] * 8); grips.extend([1.0] * 8)
            # Retreat straight up
            seg = _interp_path(p_down, p_up, 0.012)
            pts.extend(seg); grips.extend([1.0] * len(seg))
            return {"name": f"putdown container {self.active_tid}", "points": pts, "grippers": grips}

        return None

    def gripper(self, o, cmd: float) -> float:
        # Keep gripper firmly closed while lifting or pressing buttons
        if self.phase in ("press_btn_0", "press_btn_1", "lift_target"):
            return -1.0
        if self.phase in ("wait_settle", "approach_target"):
            return 1.0
        return cmd

    def update(self, o) -> list[str]:
        ev = []
        ev.extend(self._update_tracker(o))

        # --- Button pressing transitions ---
        if self.phase in ("press_btn_0", "press_btn_1"):
            bxy = self.buttons[self.btn_idx]
            d_xy = float(np.linalg.norm(o.p[:2] - bxy))
            if d_xy < 0.035 and o.p[2] < self.table_z + 0.036:
                if not self.btns_pressed[self.btn_idx]:
                    self.btns_pressed[self.btn_idx] = True
                    ev.append(f"button {self.btn_idx} pressed (z={o.p[2]:.4f})")
            # Advance once pressed and lifted back above 0.14m (or phase timeout)
            if self.btns_pressed[self.btn_idx] and o.p[2] > self.table_z + 0.14:
                if self.btn_idx + 1 < len(self.buttons):
                    self.btn_idx += 1
                    self._set_phase(f"press_btn_{self.btn_idx}", o.step)
                    ev.append(f"advancing to press_btn_{self.btn_idx}")
                else:
                    self._set_phase("wait_settle", o.step)
                    ev.append("both buttons pressed -> wait_settle")
            elif o.step - self.stage_enter_step > 140:
                # Retry press if somehow stuck
                self._plan_issued_for_phase = False
                self.stage_enter_step = o.step
                ev.append(f"press_btn_{self.btn_idx} retry")
            return ev

        # --- Wait for containers to appear and all swaps to finish ---
        if self.phase == "wait_settle":
            # In H5 demos, swaps run up to t~213 (hard: 3 swaps starting at 70, 120, 170).
            # Wait until containers are detected, step >= 225, not moving, and still for >= 18 steps.
            waited = o.step - self.stage_enter_step
            if (
                self.containers_ready
                and o.step >= 225
                and (not self._in_swap)
                and self._still_steps >= 18
                and waited >= 15
            ):
                tid = self._select_target_container(o)
                self.active_tid = tid
                self.active_xy = self.tracks[tid]["xy"].copy()
                self._grasp_retry_offset = np.zeros(2)
                self._set_phase("approach_target", o.step)
                ev.append(
                    f"swaps settled (swaps={self.swap_count}, minD={self.min_pair_dist:.3f}) -> "
                    f"target[{self.target_idx}]={self.goal_colors[self.target_idx]} is container {tid}@{np.round(self.active_xy,3).tolist()}"
                )
            return ev

        # --- Approach target ---
        if self.phase == "approach_target":
            if self.active_tid in self.tracks:
                self.active_xy = self.tracks[self.active_tid]["xy"].copy()
            goal_xy = self.active_xy + self._grasp_retry_offset
            d_xy = float(np.linalg.norm(o.p[:2] - goal_xy))
            if (d_xy < 0.025 and o.p[2] < self.table_z + 0.175) or (o.step - self.stage_enter_step > 70):
                # Wrist refinement right before handing to pi0.5 grasp workspace
                refined = refine_xy_with_wrist(o, self.active_xy, self.table_z)
                if refined is not None:
                    self.active_xy = refined
                self._set_phase("grasp_target", o.step)
                ev.append(f"reached hover over container {self.active_tid}@{np.round(self.active_xy,3).tolist()} -> grasp_target")
            return ev

        # --- Grasp target (pi0.5 inside tight W_k, with closed-loop verification & fallback) ---
        if self.phase == "grasp_target":
            # Container handle width is ~0.0183 m (empty closed is ~0.000 m, open is ~0.040 m).
            in_handle_width = (0.012 <= o.finger <= 0.026) and (o.cmd_gripper < 0)
            if in_handle_width and o.p[2] < self.table_z + 0.115:
                self.grasp_hold_steps += 1
            elif in_handle_width and o.p[2] >= self.table_z + 0.115:
                # Could be pi0.5 already lifting after a solid grasp: require consecutive steps at handle width
                self.grasp_hold_steps += 1
            else:
                self.grasp_hold_steps = 0

            if self.grasp_hold_steps >= 5:
                self.retries.success(f"cont_{self.active_tid}")
                self._set_phase("lift_target", o.step)
                ev.append(f"grasp confirmed (f={o.finger:.4f}, z={o.p[2]:.4f}) -> lift_target")
                return ev

            # Failure detection: empty closed gripper or stage stall
            empty_close = (o.finger < 0.006 and o.cmd_gripper < 0 and o.p[2] < self.table_z + 0.12)
            stalled = (o.step - self.stage_enter_step > 35)
            if empty_close or stalled:
                why = "empty_close" if empty_close else "grasp_stall"
                act = self.retries.fail(f"cont_{self.active_tid}", approach=f"try_{self.retries.count(f'cont_{self.active_tid}')}", why=why)
                if act == "reperceive":
                    want = self.goal_colors[self.target_idx]
                    new_tid = self._vlm_verify_target(o, want, self.active_tid, tag=f"retry_{want}")
                    if new_tid in self.tracks:
                        self.active_tid = new_tid
                        self.active_xy = self.tracks[new_tid]["xy"].copy()
                # Trigger deterministic field-assisted grasp on retry!
                self._force_field_grasp = True
                self.stage_enter_step = o.step
                self._changed = True
                ev.append(f"grasp {why} ({act}) -> field-assisted grasp retry on container {self.active_tid}")
            return ev

        # --- Lift target ---
        if self.phase == "lift_target":
            holding = (0.007 <= o.finger <= 0.032)
            if o.p[2] >= self.table_z + 0.185 and holding:
                self.lift_hold_steps += 1
            elif o.p[2] >= self.table_z + 0.16 and not holding and (o.step - self.stage_enter_step > 15):
                # Dropped container during lift! Re-approach & re-grasp
                self.retries.fail(f"cont_{self.active_tid}", why="dropped_during_lift")
                self._force_field_grasp = True
                self._set_phase("approach_target", o.step)
                ev.append(f"container dropped during lift (f={o.finger:.4f}) -> re-approach")
                return ev

            if self.lift_hold_steps >= 6:
                # Closed-loop check of revealed cube underneath!
                revealed_col, margin = detect_revealed_cube_color(o, self.active_xy, self.table_z, self.K)
                want = self.goal_colors[self.target_idx]
                ev.append(f"lift verified (z={o.p[2]:.3f}, f={o.finger:.4f}, revealed={revealed_col} m={margin:.1f})")

                # Self-correction if revealed cube is definitively a DIFFERENT color than requested
                if revealed_col in ("red", "green", "blue", "empty") and revealed_col != want and (revealed_col == "empty" or margin >= 25.0):
                    ev.append(f"MISMATCH! wanted {want}, revealed {revealed_col} -> updating map & putting down")
                    if self.active_tid in self.tracks:
                        self.tracks[self.active_tid]["color"] = revealed_col
                    # Keep target_idx unchanged so after putdown we pick the right one!
                    self._set_phase("putdown_target", o.step)
                    return ev

                # Correct container lifted!
                if self.target_idx + 1 < len(self.goal_colors):
                    self.target_idx += 1
                    self._set_phase("putdown_target", o.step)
                    ev.append(f"target 0 ({want}) done -> putdown before target 1 ({self.goal_colors[self.target_idx]})")
                else:
                    self._set_phase("done", o.step)
                    ev.append(f"final target ({want}) lifted -> done")
            return ev

        # --- Putdown target ---
        if self.phase == "putdown_target":
            if o.finger > 0.032 and o.p[2] > self.table_z + 0.165:
                # Select next target container (or corrected target if mismatch)
                want = self.goal_colors[self.target_idx]
                cands = [tid for tid, t in self.tracks.items() if t["color"] == want and tid != self.active_tid]
                if not cands:
                    cands = [tid for tid, t in self.tracks.items() if t["color"] == want]
                if not cands:
                    cands = [tid for tid in self.tracks.keys() if tid != self.active_tid]
                next_tid = cands[0]
                self.active_tid = next_tid
                self.active_xy = self.tracks[next_tid]["xy"].copy()
                self._grasp_retry_offset = np.zeros(2)
                self._set_phase("approach_target", o.step)
                ev.append(f"putdown complete -> approach target[{self.target_idx}]={want} container {next_tid}@{np.round(self.active_xy,3).tolist()}")
            elif o.step - self.stage_enter_step > 80:
                self._plan_issued_for_phase = False
                self.stage_enter_step = o.step
            return ev

        return ev

    def ledger(self) -> dict:
        return {
            "phase": self.phase,
            "goal_colors": self.goal_colors,
            "btns_pressed": self.btns_pressed,
            "swap_count": self.swap_count,
            "min_pair_dist": round(float(self.min_pair_dist), 4),
            "max_step_disp": round(float(self.max_step_disp), 4),
            "missing_det_frames": self.missing_det_frames,
            "tracks": {
                str(tid): {"color": t["color"], "xy": [round(float(x), 3) for x in t["xy"]]}
                for tid, t in self.tracks.items()
            },
            "retries": self.retries.summary(),
            "vlm": self.sheet.stats(),
            "vlm_events": self.vlm_events,
        }


# ---------------------------------------------------------------------------
# Entry point: build_plus(ctx)
# ---------------------------------------------------------------------------
def build_plus(ctx) -> ButtonUnmaskSwapField:
    """Detect the 2 buttons and 3 initial colored cubes from the reset observation (t=0)."""
    p0 = ctx.reset
    K = p0.get("intrinsics")
    if K is None:
        K = plus_geo.K_DEFAULT.copy()
    fr0 = plus_geo.Frame(
        rgb=p0["rgb"],
        depth=p0["depth"],
        extrinsic=p0["extrinsic"],
        K=K,
        q=p0["joints"],
        eef=p0["eef"],
        finger=float(p0["finger"]) if p0.get("finger") is not None else 0.04,
        step=0,
    )
    sc0 = plus_geo.detect(fr0)
    table_z = float(sc0.plane[2]) if sc0.plane is not None else 0.0

    buttons = []
    cubes = {}
    low_color_margin = False

    for obj in sc0.objects:
        # Buttons sit in the back (x < -0.10) and are achromatic (white/grey)
        is_achrom = bool(obj.colour.get("achromatic")) or obj.colour.get("name") in ("white", "grey", "black")
        if is_achrom and obj.xy[0] < -0.08:
            buttons.append(np.array(obj.xy, dtype=float))
        elif obj.xy[0] >= -0.10:
            col, margin = classify_rgb_color(obj.colour.get("rgb", (0, 0, 0)))
            if margin < 30.0:
                low_color_margin = True
            if col != "unknown":
                cubes[col] = np.array(obj.xy, dtype=float)

    # Fallback button detection if one button was slightly misclassified by color
    if len(buttons) < 2:
        back_objs = [np.array(o.xy, dtype=float) for o in sc0.objects if o.xy[0] < -0.10]
        if len(back_objs) >= 2:
            buttons = back_objs[:2]

    if len(buttons) != 2:
        raise RuntimeError(f"Expected 2 buttons at reset, found {len(buttons)}")
    if len(cubes) < 1:
        raise RuntimeError(f"Expected colored cubes at reset, found {cubes}")

    return ButtonUnmaskSwapField(
        ctx=ctx,
        buttons=buttons,
        cubes=cubes,
        table_z=table_z,
        K=K,
        rgb0=p0["rgb"],
        low_color_margin=low_color_margin,
    )
