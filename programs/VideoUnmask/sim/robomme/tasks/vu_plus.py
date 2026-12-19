"""Compass2 Tier-2 task field for RoboMME `VideoUnmask`.

Task structure (from train H5 demos):
  - Conditioning video (~66 frames): first half shows 3 colored cubes (red, green, blue) on the
    wooden table (top ~3.4 cm); around frame 32, 3-6 white containers (top ~7.3 cm, knob on top)
    cover the cubes plus 0-3 empty distractors.
  - Instruction:
      Easy / Medium (1 target): "watch the video carefully, then pick up the container hiding the <c1> cube"
      Hard (2 targets):         "watch the video carefully, then pick up the container hiding the <c1> cube,
                                 finally pick up another container hiding the <c2> cube"
  - Execution:
      For each requested target color in order:
        1. `approach`: channel-potential transit above the target container (detouring over non-target bumps).
        2. `pick`:     frozen pi0.5 executes contact grasping inside tight Workspace W_k with non-target bumps
                       and RoboMME stage prompt. Measured finger opening (0.011..0.031 m at z < 0.105 m) confirms
                       grasp. Missed grasps or stalls trigger FailureCounter retries, with a clean contact-grasp
                       fallback if pi0.5 repeatedly misses.
        3. `lift`:     channel-potential vertical lift to z=0.225 m with gripper held closed (-1.0) and slip check.
                       On the final target, holding at z>=0.205 m completes the episode.
        4. `putdown` & `retreat` (non-final targets only): lower container back to table, release (+1.0),
                       retreat vertically to z=0.205 m, then advance to the next target.

Perception & Tier-2 frugal VLM:
  - Geometry-first + color-first (`plus_geo.detect`) on unmasked video frames and reset frame.
  - Self-checked with `evidence_check.py`; 0 VLM calls when unambiguous.
  - Frugal `AnswerSheet` fallback via `FallbackLadder` only if evidence checks fail.
  - `PremiseMonitor` checks target container presence when the arm is clear; resolves geometrically without VLM.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from field import Bump, Stage, Workspace
from tasks import evidence_check as ec
from tasks import plus_geo as geo
from tasks.answer_sheet import AnswerSheet
from tasks.plus_retry import FailureCounter, FallbackLadder
from tasks.premises import BROKEN, OK, UNKNOWN, Check, Premise, PremiseMonitor, Resolution
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="VideoUnmask",
    build_plus="tasks.vu_plus:build_plus",
    robot="gripper",
    skill=None,
    opts={"max_model_calls": 4, "reserve_steps": 160},
)

KNOWN_COLOURS = ("red", "green", "blue", "yellow", "orange", "purple", "cyan", "pink")

# Geometry & kinematics constants (measured from train H5 demos)
APPROACH_Z = 0.165
GRASP_Z = 0.062
LIFT_Z = 0.225
LIFT_DONE_Z = 0.205
PUTDOWN_Z = 0.072
RETREAT_Z = 0.205
TRANSIT_Z = 0.215

# Distinct contact-grasp offsets (name, dx, dy, gz) for FailureCounter.next_approach.
# Front camera views from +x -> -x, so container centroid is ~5mm in +x of the knob center.
CONTACT_OFFSETS = [
    ("center",  -0.005,  0.000, 0.062),
    ("back",    -0.014,  0.000, 0.062),
    ("left",    -0.005, -0.012, 0.062),
    ("right",   -0.005,  0.012, 0.062),
    ("front",    0.006,  0.000, 0.062),
    ("low",     -0.005,  0.000, 0.056),
    ("diag_bl", -0.014, -0.012, 0.062),
    ("diag_br", -0.014,  0.012, 0.062),
]

# Finger opening thresholds (metres, one finger; 0.04 = open, ~0.018-0.025 = holding knob, <0.008 = empty)
FINGER_HOLD_LO = 0.016
FINGER_HOLD_HI = 0.031
FINGER_EMPTY = 0.008
FINGER_OPEN = 0.032


# ---------------------------------------------------------------------------------------------------------
# Instruction parsing & video evidence
# ---------------------------------------------------------------------------------------------------------
def parse_target_colours(instruction: str) -> list[str]:
    """Extract ordered target cube colours from the VideoUnmask instruction."""
    text = (instruction or "").lower()
    found = re.findall(r"hiding\s+(?:the\s+|a\s+)?([a-z]+)\s+cube", text)
    out = [c for c in found if c in KNOWN_COLOURS]
    if out:
        return out
    # Fallback: scan for known colour words in order of appearance
    hits = []
    for c in KNOWN_COLOURS:
        for m in re.finditer(rf"\b{c}\b", text):
            hits.append((m.start(), c))
    hits.sort(key=lambda x: x[0])
    return [c for _, c in hits]


def _linear_points(p0: np.ndarray, p1: np.ndarray, step: float = 0.009) -> list[np.ndarray]:
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    dist = float(np.linalg.norm(p1 - p0))
    n = max(int(np.ceil(dist / step)), 1)
    return [p0 + (p1 - p0) * (k / n) for k in range(1, n + 1)]


def _colour_score(obj: geo.GeoObject, colour: str) -> float:
    """Score how well a detected cube matches `colour` using both colour_name and RGB dominance."""
    c_name = ec.colour_of(obj)
    if ec.same_colour(c_name, colour):
        return 1.0
    rgb = np.asarray((obj.colour or {}).get("rgb", [0, 0, 0]), dtype=float)
    if rgb.size != 3:
        return 0.0
    r, g, b = rgb
    tot = r + g + b + 1e-6
    if colour == "red" and r > g + 35 and r > b + 35:
        return 0.8 * (r / tot)
    if colour == "green" and g > r + 35 and g > b + 35:
        return 0.8 * (g / tot)
    if colour == "blue" and b > r + 35 and b > g + 35:
        return 0.8 * (b / tot)
    return 0.0


def _make_demo_frame(demo, idx: int, extrinsic: np.ndarray, K: np.ndarray | None) -> geo.Frame:
    eef = demo["eef"][idx] if "eef" in demo else None
    if eef is not None and np.any(np.isnan(eef)):
        eef = None
    joints = demo["joints"][idx] if "joints" in demo else None
    if joints is not None and np.any(np.isnan(joints)):
        joints = None
    grip = demo["gripper"][idx] if "gripper" in demo else None
    finger = float(grip[0]) if grip is not None and not np.isnan(grip[0]) else 0.04
    return geo.Frame(
        rgb=demo["rgb"][idx],
        depth=demo["depth"][idx].astype(np.float64),
        extrinsic=np.asarray(extrinsic, dtype=float),
        K=K,
        q=joints,
        eef=eef,
        finger=finger,
        step=idx,
    )


def analyze_video_and_reset(demo_npz, reset: dict, instruction: str, n_video: int, log=print):
    """Detect cubes in unmasked video frames, containers in reset frame, and match target colours.

    Returns a dict with:
      target_colours: list[str]
      containers:     list[geo.GeoObject] (all detected containers at reset)
      cubes:          list[geo.GeoObject] (detected cubes in cleanest unmasked frame)
      unmasked_rgb:   np.ndarray (best unmasked RGB frame for optional AnswerSheet fallback)
      target_indices: list[int | None] (index into `containers` per target colour)
      evidence_ok:    bool
      evidence_why:   list[str]
      match_dists:    list[float]
    """
    target_colours = parse_target_colours(instruction)
    rgb_all = demo_npz["rgb"]
    n_vid = min(int(n_video), len(rgb_all) - 1) if n_video > 0 else max(len(rgb_all) - 1, 1)
    extrinsic = np.asarray(reset["extrinsic"], dtype=float)
    K = reset.get("intrinsics")

    # 1. Locate the masking transition frame where containers appear over the cubes
    if n_vid >= 4:
        diffs = np.mean(np.abs(np.diff(rgb_all[:n_vid].astype(np.float32), axis=0)), axis=(1, 2, 3))
        max_idx = int(np.argmax(diffs))
        t_mask = max_idx + 1 if float(diffs[max_idx]) > 0.5 else max(2, n_vid // 2)
    else:
        t_mask = max(1, n_vid // 2)

    # Sample up to 4 unmasked frames strictly before t_mask
    hi_unmasked = max(0, t_mask - 2)
    if hi_unmasked >= 3:
        sample_ts = sorted(set(np.linspace(0, hi_unmasked, 4).round().astype(int).tolist()))
    else:
        sample_ts = list(range(0, hi_unmasked + 1))

    unmasked_scenes = [geo.detect(_make_demo_frame(demo_npz, t, extrinsic, K)) for t in sample_ts]
    unmasked_counts = [len(s.objects) for s in unmasked_scenes]
    # Prefer the last sampled unmasked frame that has the modal/max object count
    best_u_idx = max(range(len(unmasked_scenes)), key=lambda i: (len(unmasked_scenes[i].objects), i))
    best_unmasked = unmasked_scenes[best_u_idx]
    unmasked_rgb = rgb_all[sample_ts[best_u_idx]]
    cubes = list(best_unmasked.objects)

    # 2. Detect containers in the reset frame
    reset_frame = geo.Frame(
        rgb=reset["rgb"],
        depth=np.asarray(reset["depth"], dtype=np.float64),
        extrinsic=extrinsic,
        K=K,
        q=reset.get("joints"),
        eef=reset.get("eef"),
        finger=float(reset["finger"]) if reset.get("finger") is not None else 0.04,
        step=0,
    )
    reset_scene = geo.detect(reset_frame)
    containers = list(reset_scene.objects)

    # 3. Match each target colour -> cube -> nearest container
    target_indices: list[int | None] = []
    match_dists: list[float] = []
    extra_reasons: list[str] = []

    if not target_colours:
        extra_reasons.append(f"could not parse target colours from instruction: {instruction!r}")

    for col in target_colours:
        # Find best matching cube
        scored_cubes = [(_colour_score(c, col), i, c) for i, c in enumerate(cubes)]
        scored_cubes.sort(key=lambda x: x[0], reverse=True)
        if not scored_cubes or scored_cubes[0][0] <= 0.0:
            target_indices.append(None)
            match_dists.append(9.9)
            extra_reasons.append(f"no {col} cube found in unmasked frame")
            continue
        cube = scored_cubes[0][2]
        if not containers:
            target_indices.append(None)
            match_dists.append(9.9)
            extra_reasons.append("no containers detected at reset")
            continue
        dists = [float(np.linalg.norm(np.asarray(ct.xy) - np.asarray(cube.xy))) for ct in containers]
        order = np.argsort(dists)
        best_c = int(order[0])
        d1 = dists[best_c]
        d2 = dists[int(order[1])] if len(order) > 1 else 9.9
        target_indices.append(best_c)
        match_dists.append(d1)
        if d1 > 0.045:
            extra_reasons.append(f"{col} cube->container match distance too large ({d1:.3f} m)")
        if len(order) > 1 and (d2 - d1) < 0.035:
            extra_reasons.append(f"{col} cube->container ambiguous (d1={d1:.3f}, d2={d2:.3f})")

    # Unique container per distinct requested colour
    valid_idxs = [i for i in target_indices if i is not None]
    if len(set(valid_idxs)) < len(target_colours):
        extra_reasons.append(f"duplicate or missing container assignment: {target_indices}")

    # Combine with shared evidence_check
    checks = [
        ec.count_plausible(len(containers), lo=max(1, len(target_colours)), hi=10, what="containers"),
        ec.colours_found(cubes, target_colours),
        ec.stable_counts(unmasked_counts, max_spread=0, min_frames=min(3, len(unmasked_counts)), what="unmasked cubes"),
        (len(extra_reasons) == 0, extra_reasons),
    ]
    ok, why = ec.all_ok(*checks)
    log(f"vu_plus: t_mask={t_mask} cubes={[(ec.colour_of(c), np.round(c.xy, 3).tolist()) for c in cubes]} "
        f"containers={len(containers)} targets={list(zip(target_colours, target_indices))} "
        f"match_d={[round(d, 4) for d in match_dists]} evidence_ok={ok} why={why}")

    return {
        "target_colours": target_colours,
        "containers": containers,
        "cubes": cubes,
        "unmasked_rgb": unmasked_rgb,
        "target_indices": target_indices,
        "evidence_ok": ok,
        "evidence_why": why,
        "match_dists": match_dists,
    }


# ---------------------------------------------------------------------------------------------------------
# Premise: target container still present at expected xy when arm is clear
# ---------------------------------------------------------------------------------------------------------
class ContainerStillThere(Premise):
    """Checks that the active target container is still near its expected xy when clearly visible."""

    name = "container_still_there"
    cost = 0
    stale_after = None

    def __init__(self, field_ref):
        self.f = field_ref

    def check(self, o, step: int) -> Check:
        # Only check during approach when the arm is high and well away from the target
        if self.f.phase != "approach" or self.f.idx >= len(self.f.targets):
            return Check(UNKNOWN, "not in approach")
        txy = self.f.targets[self.f.idx]["xy"]
        if o.p[2] < 0.16 or float(np.linalg.norm(o.p[:2] - txy)) < 0.12:
            return Check(UNKNOWN, "arm near target")
        if step % 8 != 0:
            return Check(UNKNOWN, "throttled")
        scene = geo.detect(geo.frame_from_obs(o))
        if not scene.objects:
            return Check(UNKNOWN, "no objects detected")
        dists = [float(np.linalg.norm(np.asarray(obj.xy) - txy)) for obj in scene.objects]
        if min(dists) <= 0.045:
            return Check(OK)
        return Check(BROKEN, f"no container within 4.5cm of {np.round(txy, 3).tolist()} (nearest {min(dists):.3f}m)")

    def resolve(self, window) -> Resolution | None:
        if not window.frames or self.f.idx >= len(self.f.targets):
            return None
        _, obs = window.frames[-1]
        scene = geo.detect(geo.frame_from_obs(obs))
        if not scene.objects:
            return None
        txy = self.f.targets[self.f.idx]["xy"]
        best = min(scene.objects, key=lambda obj: float(np.linalg.norm(np.asarray(obj.xy) - txy)))
        d = float(np.linalg.norm(np.asarray(best.xy) - txy))
        if d <= 0.09:
            return Resolution(True, np.asarray(best.xy, dtype=float).tolist(), "evidence:nearest_container")
        return None

    def best_guess(self, window) -> Resolution:
        txy = self.f.targets[self.f.idx]["xy"] if self.f.idx < len(self.f.targets) else np.zeros(2)
        return Resolution(True, np.asarray(txy, dtype=float).tolist(), "best_guess:keep_xy")


# ---------------------------------------------------------------------------------------------------------
# Task Field
# ---------------------------------------------------------------------------------------------------------
class VideoUnmaskField:
    """Multi-target field for VideoUnmask (1 target on easy/medium, 2 targets on hard)."""

    def __init__(self, ctx, containers: list[geo.GeoObject], target_specs: list[dict], ladder: FallbackLadder):
        self.ctx = ctx
        self.log = ctx.log
        self.ladder = ladder
        self.containers = [
            {"xy": np.asarray(c.xy, dtype=float), "top": float(c.top)} for c in containers
        ]
        self.targets = [
            {
                "colour": s["colour"],
                "container_idx": int(s["container_idx"]),
                "xy": np.asarray(s["xy"], dtype=float).copy(),
                "top": float(s.get("top", 0.073)),
            }
            for s in target_specs
        ]
        self.idx = 0
        self.phase = "approach"  # approach | pick | lift | putdown | retreat | done
        self._changed = True
        self._stage_enter_step = 0
        self._grasp_hold = 0
        self._empty_hold = 0
        self._too_low_hold = 0
        self._lift_hold = 0
        self._slip_hold = 0
        self._release_hold = 0
        self._forced_sent_key = None
        self._need_contact_grasp = False
        self._contact_done = False
        self._contact_offset = CONTACT_OFFSETS[0]
        self._reperceive_pending = False

        self.retries = FailureCounter(reperceive_after=2, give_up_after=10, log=ctx.log)
        self.monitor = PremiseMonitor(
            [ContainerStillThere(self)],
            step_limit=ctx.step_limit,
            reserve=int(ctx.opts.get("reserve_steps", 160)),
            quiet=6,
            quiet_max=30,
            max_rebuilds=0,  # geometric resolution only
            on_resolved=self._on_resolved,
            log=ctx.log,
            trace=ctx.trace,
        )
        self._stage = self._build_stage()

    # ---- helpers
    def _cur(self) -> dict:
        return self.targets[min(self.idx, len(self.targets) - 1)]

    def _is_last(self) -> bool:
        return self.idx >= len(self.targets) - 1

    def _pick_prompt(self) -> str:
        # Original RoboMME subgoal prompt that pi0.5 was trained on for picking up a container
        return "pick up the container"

    def _other_bumps(self) -> list[Bump]:
        cur_ci = self._cur()["container_idx"]
        cur_xy = self._cur()["xy"]
        bumps = []
        for j, c in enumerate(self.containers):
            if j == cur_ci:
                continue
            if float(np.linalg.norm(c["xy"] - cur_xy)) < 0.06:
                continue
            bumps.append(
                Bump(
                    name=f"cont_{j}",
                    centre=np.array([c["xy"][0], c["xy"][1], 0.045]),
                    half=np.array([0.052, 0.052, 0.095]),
                    weight=1.5,
                )
            )
        return bumps

    def _set_phase(self, phase: str, step: int, reason: str = "") -> list[str]:
        self.phase = phase
        self._changed = True
        self._stage_enter_step = step
        self._grasp_hold = 0
        self._empty_hold = 0
        self._too_low_hold = 0
        self._lift_hold = 0
        self._slip_hold = 0
        self._release_hold = 0
        self._forced_sent_key = None
        if phase != "pick":
            self._need_contact_grasp = False
            self._contact_done = False
            self._reperceive_pending = False
        self._stage = self._build_stage()
        cur = self._cur()
        msg = f"t{self.idx}({cur['colour']}) -> {phase}" + (f" ({reason})" if reason else "")
        return [msg]

    def _build_stage(self) -> Stage:
        cur = self._cur()
        tx, ty = float(cur["xy"][0]), float(cur["xy"][1])
        bumps = self._other_bumps()
        if self.phase == "approach":
            g = np.array([tx, ty, APPROACH_Z])
            return Stage(
                name=f"approach_{self.idx}_{cur['colour']}",
                goal=g,
                sigma=np.array([0.025, 0.025, 0.025]),
                workspace=Workspace(g, radius=0.018, z_max=APPROACH_Z + 0.02),
                bumps=bumps,
                prompt=self._pick_prompt(),
                gripper=1.0,
                transit_z=TRANSIT_Z,
            )
        if self.phase == "pick":
            g = np.array([tx, ty, GRASP_Z])
            return Stage(
                name=f"pick_{self.idx}_{cur['colour']}",
                goal=g,
                sigma=np.array([0.020, 0.020, 0.025]),
                workspace=Workspace(g, radius=0.032, z_max=0.200, guard=0.15),
                bumps=bumps,
                prompt=self._pick_prompt(),
                gripper=1.0,
                transit_z=TRANSIT_Z,
                floor_z=0.048,
            )
        if self.phase == "lift":
            g = np.array([tx, ty, LIFT_Z])
            return Stage(
                name=f"lift_{self.idx}_{cur['colour']}",
                goal=g,
                sigma=np.array([0.025, 0.025, 0.025]),
                workspace=Workspace(g, radius=0.02, z_max=LIFT_Z + 0.05),
                bumps=bumps,
                prompt=self._pick_prompt(),
                gripper=-1.0,
                transit_z=LIFT_Z,
            )
        if self.phase == "putdown":
            g = np.array([tx, ty, PUTDOWN_Z])
            return Stage(
                name=f"putdown_{self.idx}_{cur['colour']}",
                goal=g,
                sigma=np.array([0.025, 0.025, 0.025]),
                workspace=Workspace(g, radius=0.02, z_max=LIFT_Z + 0.05),
                bumps=bumps,
                prompt="put down the container",
                gripper=-1.0,
                transit_z=LIFT_Z,
            )
        if self.phase == "retreat":
            g = np.array([tx, ty, RETREAT_Z])
            return Stage(
                name=f"retreat_{self.idx}_{cur['colour']}",
                goal=g,
                sigma=np.array([0.025, 0.025, 0.025]),
                workspace=Workspace(g, radius=0.02, z_max=RETREAT_Z + 0.05),
                bumps=bumps,
                prompt=self._pick_prompt(),
                gripper=1.0,
                transit_z=RETREAT_Z,
            )
        # done / hold
        g = np.array([tx, ty, LIFT_Z])
        return Stage(
            name="done",
            goal=g,
            sigma=np.array([0.03, 0.03, 0.03]),
            workspace=Workspace(g, radius=0.03, z_max=LIFT_Z + 0.05),
            bumps=[],
            prompt=self._pick_prompt(),
            gripper=-1.0,
            transit_z=LIFT_Z,
        )

    def _relocalize_current(self, o, max_dist: float = 0.12):
        """Re-localize active target container from current RGB-D, filtering to containers and excluding others."""
        try:
            scene = geo.detect(geo.frame_from_obs(o))
            if not scene.objects:
                return False
            cur = self._cur()
            cur_ci = cur["container_idx"]
            other_xys = [c["xy"] for j, c in enumerate(self.containers) if j != cur_ci]
            cands = []
            for obj in scene.objects:
                # Filter to containers (tall ~7.3 cm, white/grey), never lock onto an exposed 3.4 cm colored cube
                if float(obj.top) < 0.052:
                    continue
                cname = ec.colour_of(obj)
                if cname in ("red", "green", "blue", "yellow", "orange", "purple", "cyan", "pink"):
                    continue
                oxy = np.asarray(obj.xy, dtype=float)
                if any(float(np.linalg.norm(oxy - o2)) < 0.055 for o2 in other_xys):
                    continue
                d = float(np.linalg.norm(oxy - cur["xy"]))
                if d <= max_dist:
                    cands.append((d, obj))
            if not cands:
                return False
            cands.sort(key=lambda x: x[0])
            best = cands[0][1]
            old_xy = cur["xy"].copy()
            cur["xy"] = np.asarray(best.xy, dtype=float).copy()
            cur["top"] = float(best.top)
            self.containers[cur_ci]["xy"] = cur["xy"].copy()
            if float(np.linalg.norm(cur["xy"] - old_xy)) > 0.005:
                self.log(f"  vu_plus: relocalized t{self.idx}({cur['colour']}) "
                         f"{np.round(old_xy, 3).tolist()} -> {np.round(cur['xy'], 3).tolist()}")
            return True
        except Exception:  # noqa: BLE001
            return False

    def _on_resolved(self, name: str, r: Resolution):
        if name == "container_still_there" and r.value is not None and self.idx < len(self.targets):
            new_xy = np.asarray(r.value, dtype=float)[:2]
            cur = self._cur()
            cur["xy"] = new_xy
            self.containers[cur["container_idx"]]["xy"] = new_xy.copy()
            self._stage = self._build_stage()
            self._changed = True

    # ---- runtime interface
    def stage(self) -> Stage:
        return self._stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def gripper(self, o, cmd: float) -> float:
        if self.phase == "approach":
            return 1.0
        if self.phase in ("lift", "done"):
            return -1.0
        if self.phase == "retreat":
            return 1.0
        return cmd

    def forced_plan(self, o):
        cur = self._cur()
        tx, ty = float(cur["xy"][0]), float(cur["xy"][1])

        if self.phase == "approach":
            # Deterministic safe channel transit: lift to TRANSIT_Z if low, move horizontally, descend to APPROACH_Z
            key = ("approach", self.idx, self._stage_enter_step)
            if self._forced_sent_key == key:
                return None
            self._forced_sent_key = key
            pts = []
            p = o.p.copy()
            zt = max(TRANSIT_Z, float(p[2]))
            if p[2] < TRANSIT_Z - 0.015 and float(np.linalg.norm(p[:2] - [tx, ty])) > 0.04:
                p_up = np.array([p[0], p[1], zt])
                pts.extend(_linear_points(p, p_up, step=0.010))
                p = p_up
            p_over = np.array([tx, ty, max(float(p[2]), APPROACH_Z)])
            if float(np.linalg.norm(p_over - p)) > 0.005:
                pts.extend(_linear_points(p, p_over, step=0.011))
                p = p_over
            p_app = np.array([tx, ty, APPROACH_Z])
            if float(np.linalg.norm(p_app - p)) > 0.005:
                pts.extend(_linear_points(p, p_app, step=0.010))
            if not pts:
                pts = [p_app]
            return {"name": f"transit to container {self.idx}", "points": pts, "grippers": [1.0] * len(pts)}

        if self.phase == "pick" and self._reperceive_pending:
            # Lift open gripper clear of the container so the front camera sees it unobstructed
            key = ("reperceive", self.idx, self._stage_enter_step)
            if self._forced_sent_key == key:
                return None
            self._forced_sent_key = key
            p = o.p.copy()
            p_clear = np.array([max(-0.18, min(0.18, float(p[0]) - 0.06)), float(p[1]), 0.27])
            pts = _linear_points(p, p_clear, step=0.012)
            pts.extend([p_clear] * 3)
            return {"name": f"clear view for relocalize {self.idx}", "points": pts, "grippers": [1.0] * len(pts)}

        if self.phase == "pick" and self._need_contact_grasp and not self._contact_done:
            # Fallback contact grasp with distinct offset chosen by FailureCounter.next_approach
            self._contact_done = True
            off_name, dx, dy, gz = self._contact_offset
            gx, gy = tx + dx, ty + dy
            p = o.p.copy()
            p_over = np.array([gx, gy, max(float(p[2]), 0.145)])
            p_grasp = np.array([gx, gy, gz])
            pts, gs = [], []
            if float(np.linalg.norm(p[:2] - [gx, gy])) > 0.010 or p[2] < 0.12:
                if p[2] < 0.12:
                    p_up = np.array([p[0], p[1], 0.15])
                    seg0 = _linear_points(p, p_up, step=0.011)
                    pts.extend(seg0)
                    gs.extend([1.0] * len(seg0))
                    p = p_up
                seg = _linear_points(p, p_over, step=0.010)
                pts.extend(seg)
                gs.extend([1.0] * len(seg))
                p = p_over
            seg = _linear_points(p, p_grasp, step=0.007)
            pts.extend(seg)
            gs.extend([1.0] * len(seg))
            # Close gripper at knob height for 16 steps
            pts.extend([p_grasp] * 16)
            gs.extend([-1.0] * 16)
            return {"name": f"contact grasp container {self.idx} ({off_name})", "points": pts, "grippers": gs}

        if self.phase == "lift":
            key = ("lift", self.idx, self._stage_enter_step)
            if self._forced_sent_key == key:
                # Keep holding closed at LIFT_Z
                p_hold = np.array([o.p[0], o.p[1], LIFT_Z])
                return {"name": f"hold lifted container {self.idx}", "points": [p_hold] * 10, "grippers": [-1.0] * 10}
            self._forced_sent_key = key
            p_top = np.array([o.p[0], o.p[1], LIFT_Z])
            pts = _linear_points(o.p, p_top, step=0.008)
            pts.extend([p_top] * 12)
            return {"name": f"lift container {self.idx}", "points": pts, "grippers": [-1.0] * len(pts)}

        if self.phase == "putdown":
            key = ("putdown", self.idx, self._stage_enter_step)
            if self._forced_sent_key == key:
                p_rel = np.array([tx, ty, PUTDOWN_Z])
                return {"name": f"open over container {self.idx}", "points": [p_rel] * 8, "grippers": [1.0] * 8}
            self._forced_sent_key = key
            p_dn = np.array([tx, ty, PUTDOWN_Z])
            seg = _linear_points(o.p, p_dn, step=0.008)
            pts = list(seg) + [p_dn] * 12
            gs = [-1.0] * len(seg) + [1.0] * 12
            return {"name": f"putdown container {self.idx}", "points": pts, "grippers": gs}

        if self.phase == "retreat":
            key = ("retreat", self.idx, self._stage_enter_step)
            if self._forced_sent_key == key:
                return None
            self._forced_sent_key = key
            p_up = np.array([o.p[0], o.p[1], RETREAT_Z])
            pts = _linear_points(o.p, p_up, step=0.010)
            return {"name": f"retreat above container {self.idx}", "points": pts, "grippers": [1.0] * len(pts)}

        if self.phase == "done":
            p_hold = np.array([o.p[0], o.p[1], LIFT_Z])
            return {"name": "hold done", "points": [p_hold] * 16, "grippers": [-1.0] * 16}

        return None

    def update(self, o) -> list[str]:
        ev = []
        self.monitor.update(o, o.step)
        cur = self._cur()
        txy = cur["xy"]
        d_xy = float(np.linalg.norm(o.p[:2] - txy))
        stage_steps = o.step - self._stage_enter_step

        if self.phase == "approach":
            if d_xy < 0.025 and abs(o.p[2] - APPROACH_Z) < 0.022 and not self.monitor.hold:
                ev.extend(self._set_phase("pick", o.step, f"d_xy={d_xy:.3f} z={o.p[2]:.3f}"))
                return ev
            if stage_steps > 120:
                # Re-issue approach if somehow stuck
                self._forced_sent_key = None
                self._stage_enter_step = o.step
            return ev

        if self.phase == "pick":
            if self._reperceive_pending:
                if o.p[2] >= 0.250 or stage_steps > 35:
                    self._relocalize_current(o, max_dist=0.085)
                    self._reperceive_pending = False
                    self._forced_sent_key = None
                    self._stage_enter_step = o.step
                    self._stage = self._build_stage()
                    self._changed = True
                return ev

            # 1. Check for confirmed grasp on container knob (knob is at z ~ 0.055-0.095, f ~ 0.018-0.025)
            if (o.cmd_gripper < 0 and FINGER_HOLD_LO <= o.finger <= FINGER_HOLD_HI
                    and 0.045 <= o.p[2] <= 0.105 and d_xy < 0.060):
                self._grasp_hold += 1
            else:
                self._grasp_hold = 0

            if self._grasp_hold >= 5:
                self.retries.success(f"target_{self.idx}")
                ev.extend(self._set_phase("lift", o.step, f"grasped f={o.finger:.4f} z={o.p[2]:.3f}"))
                return ev

            # 2. Check for empty close or pi0.5 diving below knob height with open fingers
            if o.cmd_gripper < 0 and o.finger < FINGER_EMPTY:
                self._empty_hold += 1
            else:
                self._empty_hold = 0

            if not self._need_contact_grasp and o.p[2] < 0.052 and o.finger > 0.028:
                self._too_low_hold += 1
            else:
                self._too_low_hold = 0

            failed_why = None
            if self._empty_hold >= 6:
                failed_why = f"closed_empty(z={o.p[2]:.3f},f={o.finger:.4f})"
            elif self._too_low_hold >= 2:
                failed_why = f"dove_too_low(z={o.p[2]:.3f},f={o.finger:.4f})"
            elif self._contact_done and stage_steps > 55 and self._grasp_hold == 0:
                failed_why = f"contact_grasp_no_hold(z={o.p[2]:.3f},f={o.finger:.4f})"
            elif not self._need_contact_grasp and stage_steps > 95:
                failed_why = f"pick_timeout(z={o.p[2]:.3f},f={o.finger:.4f})"

            if failed_why is not None:
                was_low = o.p[2] < 0.11
                cur_app = f"contact:{self._contact_offset[0]}" if self._need_contact_grasp else "pi05"
                act = self.retries.fail(f"target_{self.idx}", approach=cur_app, why=failed_why)
                cnt = self.retries.count(f"target_{self.idx}")
                # Switch to contact_fallback with distinct offset immediately after pi0.5 fails once
                opt_names = [f"contact:{x[0]}" for x in CONTACT_OFFSETS]
                nxt = self.retries.next_approach(f"target_{self.idx}", opt_names)
                if nxt is not None:
                    off_key = nxt.split(":", 1)[1]
                    self._contact_offset = next(x for x in CONTACT_OFFSETS if x[0] == off_key)
                else:
                    self._contact_offset = CONTACT_OFFSETS[(cnt - 1) % len(CONTACT_OFFSETS)]
                ev.extend(self._set_phase("pick", o.step, f"retry#{cnt} contact({self._contact_offset[0]}): {failed_why}"))
                self._need_contact_grasp = True
                self._contact_done = False
                # Re-perceive with clear camera view if the arm got low enough to nudge the container, or on reperceive
                self._reperceive_pending = (was_low or act == "reperceive")
                return ev
            return ev

        if self.phase == "lift":
            # Check for slip during lift
            if o.finger < FINGER_EMPTY:
                self._slip_hold += 1
            else:
                self._slip_hold = 0

            if self._slip_hold >= 6:
                self.retries.fail(f"target_{self.idx}", approach="lift", why=f"slipped(z={o.p[2]:.3f},f={o.finger:.4f})")
                if o.p[2] > 0.15:
                    self._relocalize_current(o)
                ev.extend(self._set_phase("approach", o.step, "slipped during lift"))
                if self.retries.count(f"target_{self.idx}") >= 2:
                    self._need_contact_grasp = True
                return ev

            if o.p[2] >= LIFT_DONE_Z and o.finger >= FINGER_HOLD_LO:
                self._lift_hold += 1
            else:
                self._lift_hold = 0

            if self._lift_hold >= 10:
                if self._is_last():
                    ev.extend(self._set_phase("done", o.step, f"lifted final z={o.p[2]:.3f} f={o.finger:.4f}"))
                else:
                    ev.extend(self._set_phase("putdown", o.step, f"lifted first z={o.p[2]:.3f} f={o.finger:.4f}"))
                return ev
            return ev

        if self.phase == "putdown":
            if o.p[2] < 0.090 and o.finger >= FINGER_OPEN:
                self._release_hold += 1
            else:
                self._release_hold = 0
            if self._release_hold >= 4 or stage_steps > 70:
                ev.extend(self._set_phase("retreat", o.step, f"released z={o.p[2]:.3f} f={o.finger:.4f}"))
                return ev
            return ev

        if self.phase == "retreat":
            if o.p[2] >= RETREAT_Z - 0.018 or stage_steps > 40:
                self.idx += 1
                self._relocalize_current(o)
                ev.extend(self._set_phase("approach", o.step, f"advance to target {self.idx}"))
                return ev
            return ev

        if self.phase == "done":
            # On a valid final container lift the simulator terminates within a few steps;
            # if still running after 40 steps, we likely lifted the wrong item -> release, relocalize, and retry.
            if stage_steps > 40:
                self.retries.fail(f"target_{self.idx}", approach="done_no_term", why="done_timeout")
                ev.extend(self._set_phase("pick", o.step, "done did not terminate -> relocalize and retry"))
                self._need_contact_grasp = True
                self._contact_done = False
                self._reperceive_pending = True
                return ev
            return ev

        return ev

    def ledger(self) -> dict:
        return {
            "phase": self.phase,
            "target_idx": self.idx,
            "n_targets": len(self.targets),
            "targets": [
                {"colour": t["colour"], "xy": np.round(t["xy"], 4).tolist()} for t in self.targets
            ],
            "retries": self.retries.summary(),
            "fallback": self.ladder.counts(),
            "premises": self.monitor.ledger(),
        }


# ---------------------------------------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------------------------------------
def build_plus(ctx):
    """Build the VideoUnmask field from the conditioning video + reset observation (0 VLM calls when clean)."""
    demo_path = Path(ctx.dump) / "demo.npz"
    demo = np.load(demo_path)
    info = analyze_video_and_reset(demo, ctx.reset, ctx.instruction, ctx.video_len, log=ctx.log)

    containers = info["containers"]
    target_colours = info["target_colours"]
    if not containers or not target_colours:
        raise RuntimeError(f"VideoUnmask build failed: containers={len(containers)} colours={target_colours}")

    ladder = FallbackLadder(log=ctx.log)
    sheet = None
    target_specs = []

    for i, col in enumerate(target_colours):
        ci_ev = info["target_indices"][i] if i < len(info["target_indices"]) else None
        ev_obj = ec.Evidence(ci_ev, (info["evidence_ok"] and ci_ev is not None, info["evidence_why"]))

        def _ask_vlm(colour=col, hint_idx=ci_ev):
            nonlocal sheet
            if sheet is None:
                sheet = AnswerSheet(max_calls=ctx.max_calls, log=ctx.log, calls=ctx.calls)
            q = f"Which numbered container in the current frame hides the {colour} cube shown in the earlier video frame?"
            hint = f"geometric match suggests container {hint_idx + 1}" if hint_idx is not None else None
            return sheet.ask(
                q,
                candidates=containers,
                current=ctx.reset["rgb"],
                keys=[("before containers covered the cubes", info["unmasked_rgb"])],
                hint=hint,
                n_answers=1,
            )

        dec = ladder.decide(
            name=f"target_{i}_{col}",
            needs_memory=True,
            evidence=ev_obj,
            ask=_ask_vlm,
            memory_guess=ci_ev if ci_ev is not None else 0,
        )

        if dec.route == "model" and isinstance(dec.value, list) and dec.value:
            # AnswerSheet returns 1-based candidate numbers
            ci = int(dec.value[0]) - 1
            ci = max(0, min(ci, len(containers) - 1))
        elif dec.value is not None:
            ci = int(dec.value)
        else:
            ci = 0

        ct = containers[ci]
        target_specs.append({"colour": col, "container_idx": ci, "xy": ct.xy, "top": ct.top})

    return VideoUnmaskField(ctx, containers, target_specs, ladder)
