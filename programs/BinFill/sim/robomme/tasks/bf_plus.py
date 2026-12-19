"""Tier 2 (v3) COMPASS2 task field for RoboMME BinFill.

Geometry-first + colour-first perception (plus_geo), explicit episode-scoped quota memory,
frozen pi0.5 contact grasping inside tight Workspace W_k with non-target Bumps, channel-potential
transit / lift / drop / button-press stages, PremiseMonitor, FailureCounter retries, and frugal
AnswerSheet fallback (0 VLM calls on clean scenes).
"""
from __future__ import annotations

import re
from collections import OrderedDict

import numpy as np
from scipy import ndimage

from field import Bump, Stage, Workspace
from tasks import evidence_check as ec
from tasks import plus_geo
from tasks.answer_sheet import AnswerSheet
from tasks.plus_retry import FailureCounter
from tasks.premises import BROKEN, OK, UNKNOWN, Check, Premise, PremiseMonitor, Resolution
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="BinFill",
    build_plus="tasks.bf_plus:build_plus",
    robot="gripper",
    skill=None,
    opts={"max_model_calls": 2, "reserve_steps": 120},
)

# Systematic front-camera perspective centroid offsets measured on train demos (world m)
BIN_BIAS = np.array([-0.004, 0.001])
BTN_BIAS = np.array([-0.008, 0.002])
CUBE_BIAS = np.array([-0.006, 0.001])

NUM_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "a": 1, "an": 1,
}
CUBE_COLORS = ("red", "green", "blue")


def parse_quota(instruction: str) -> OrderedDict[str, int]:
    """Parse required cube counts per colour from the BinFill instruction."""
    text = (instruction or "").lower()
    quota: OrderedDict[str, int] = OrderedDict()
    pat = re.compile(r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten|a|an)\s+(red|green|blue)\s+cubes?\b")
    for m in pat.finditer(text):
        tok, col = m.group(1), m.group(2)
        n = int(tok) if tok.isdigit() else NUM_WORDS[tok]
        quota[col] = quota.get(col, 0) + n
    return quota


def _linear_pts(start: np.ndarray, end: np.ndarray, step_size: float = 0.015) -> list[np.ndarray]:
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    dist = float(np.linalg.norm(end - start))
    n = max(1, int(np.ceil(dist / max(step_size, 1e-4))))
    return [start + (end - start) * (i / n) for i in range(1, n + 1)]


def _classify_fixtures(scene: plus_geo.Scene):
    """Identify the static bin and stop button geometrically from a clear scene."""
    bins = [
        o for o in scene.objects
        if o.area >= 0.0065 and o.top >= 0.044
    ]
    btns = [
        o for o in scene.objects
        if 0.0030 <= o.area <= 0.0072 and 0.025 <= o.top <= 0.039
    ]
    # Prefer achromatic (grey) for button if multiple
    achrom_btns = [o for o in btns if o.colour.get("achromatic")]
    if achrom_btns:
        btns = achrom_btns
    return bins, btns


def _detect_cubes(obs, bin_xy: np.ndarray, btn_xy: np.ndarray):
    """Detect graspable cubes on the table (excluding bin and button regions)."""
    fr = plus_geo.frame_from_obs(obs, "front")
    scene = plus_geo.detect(fr)
    cubes = []
    for o in scene.objects:
        if not (0.0008 <= o.area <= 0.0036 and 0.030 <= o.top <= 0.049):
            continue
        col = o.colour.get("name", "unknown")
        if col not in CUBE_COLORS:
            continue
        xy = np.asarray(o.xy, dtype=float)
        if np.linalg.norm(xy - bin_xy) < 0.075:
            continue
        if np.linalg.norm(xy - btn_xy) < 0.065:
            continue
        cubes.append({
            "id": o.id,
            "xy": xy + CUBE_BIAS,
            "raw_xy": xy,
            "top": o.top,
            "area": o.area,
            "color": col,
            "edge": o.edge,
            "obj": o,
        })
    return cubes, scene


def _detect_cubes_by_color_depth(obs, bin_xy: np.ndarray, btn_xy: np.ndarray, needed_colors: set[str]):
    """Fallback RGB-D cube detector for cubes touching/merged with another cube in height-map."""
    if obs.rgb is None or obs.depth is None or obs.extrinsic is None:
        return []
    rgb = np.asarray(obs.rgb, dtype=np.int16)
    world = plus_geo.backproject(obs.depth, obs.extrinsic)
    fin = np.all(np.isfinite(world), axis=-1)
    eef = np.concatenate([np.asarray(obs.p, dtype=float), np.asarray(getattr(obs, "rpy", np.zeros(3)), dtype=float)])
    rmask = plus_geo.robot_mask(world, np.asarray(obs.q, dtype=float)[:7], eef, getattr(obs, "finger", 0.04), 0.015)
    valid = (
        fin & ~rmask
        & (world[..., 0] > -0.44) & (world[..., 0] < 0.40)
        & (world[..., 1] > -0.45) & (world[..., 1] < 0.45)
        & (world[..., 2] > 0.024) & (world[..., 2] < 0.049)
    )
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    cmasks = {
        "red": (r > 110) & ((r - g) > 50) & ((r - b) > 50),
        "green": (g > 110) & ((g - r) > 50) & ((g - b) > 50),
        "blue": (b > 110) & ((b - r) > 50) & ((b - g) > 50),
    }
    cubes = []
    cid = 1000
    for col in needed_colors:
        if col not in cmasks:
            continue
        m = valid & cmasks[col]
        lab, n = ndimage.label(m)
        for k in range(1, n + 1):
            comp = lab == k
            if int(comp.sum()) < 25:
                continue
            pts = world[comp]
            top_pts = pts[pts[:, 2] > 0.032]
            if len(top_pts) >= 10:
                pts = top_pts
            xy = np.median(pts[:, :2], axis=0)
            if np.linalg.norm(xy - bin_xy) < 0.075 or np.linalg.norm(xy - btn_xy) < 0.065:
                continue
            cid += 1
            cubes.append({
                "id": cid,
                "xy": xy + CUBE_BIAS,
                "raw_xy": xy,
                "top": float(np.quantile(pts[:, 2], 0.95)),
                "area": 0.0018,
                "color": col,
                "edge": False,
                "obj": None,
            })
    return cubes


class TargetCubePremise(Premise):
    """Checks that the currently targeted cube is still present before grasping."""
    name = "target_cube_present"
    cost = 0
    stale_after = None

    def __init__(self, field: "BinFillField"):
        self.field = field
        self._last_step = -10

    def check(self, o, step: int) -> Check:
        f = self.field
        if f.phase not in ("approach_cube", "grasp_cube") or f.target_xy is None:
            return Check(OK)
        # Only check every 8 steps and when the gripper is not occluding the target
        if step - self._last_step < 8:
            return Check(OK)
        if np.linalg.norm(o.p[:2] - f.target_xy) < 0.09 or o.p[2] < 0.09:
            return Check(UNKNOWN, "arm near target")
        self._last_step = step
        cubes, _ = _detect_cubes(o, f.bin_xy, f.btn_xy)
        near = [c for c in cubes if c["color"] == f.target_color and np.linalg.norm(c["xy"] - f.target_xy) < 0.045]
        if near:
            return Check(OK)
        return Check(BROKEN, f"{f.target_color} cube not seen near {np.round(f.target_xy, 3).tolist()}")

    def resolve(self, window):
        if not window.frames:
            return None
        _, obs = window.frames[-1]
        f = self.field
        cubes, _ = _detect_cubes(obs, f.bin_xy, f.btn_xy)
        cand = f._pick_best_cube(cubes)
        if cand is not None:
            return Resolution(True, {"xy": cand["xy"].tolist(), "color": cand["color"]}, "evidence:redetect")
        return Resolution(True, None, "evidence:rescan")

    def best_guess(self, window):
        return Resolution(True, None, "best_guess:rescan")


class BinFillField:
    """COMPASS2 Tier 2 (v3) field for BinFill."""

    def __init__(self, ctx, quota: OrderedDict[str, int], bin_xy: np.ndarray, btn_xy: np.ndarray,
                 vlm_triggers: list[str] | None = None):
        self.ctx = ctx
        self.log = ctx.log
        self.quota = OrderedDict(quota)
        self.done_counts = OrderedDict((c, 0) for c in self.quota)
        self.bin_xy = np.asarray(bin_xy, dtype=float)
        self.btn_xy = np.asarray(btn_xy, dtype=float)
        self.vlm_triggers = list(vlm_triggers or [])

        self.phase = "select_cube"
        self._changed = True
        self.phase_step = 0
        self.target_xy: np.ndarray | None = None
        self.target_color: str | None = None
        self.target_key: str = ""
        self.other_cubes: list[np.ndarray] = []
        self.use_direct_grasp = False

        # Counters for transitions
        self._grasp_hold_n = 0
        self._empty_close_n = 0
        self._slip_n = 0
        self._open_n = 0
        self._wait_scan_n = 0
        self._btn_attempt = 0
        self._btn_pressed_once = False
        self._direct_grasp_done = False

        self.counter = FailureCounter(reperceive_after=2, give_up_after=6, log=ctx.log)
        self.monitor = PremiseMonitor(
            [TargetCubePremise(self)],
            step_limit=ctx.step_limit,
            reserve=int(ctx.opts.get("reserve_steps", 120)),
            quiet=4,
            quiet_max=20,
            max_rebuilds=0,  # pure geometry resolution for cube presence
            on_resolved=self._on_premise_resolved,
            log=ctx.log,
            trace=ctx.trace,
        )
        self._stage = self._make_stage()

    # ---- quota helpers
    def _remaining_colors(self) -> list[str]:
        return [c for c, q in self.quota.items() if self.done_counts.get(c, 0) < q]

    def _all_done(self) -> bool:
        return len(self._remaining_colors()) == 0

    def _set_phase(self, phase: str):
        self.phase = phase
        self.phase_step = 0
        self._grasp_hold_n = 0
        self._empty_close_n = 0
        self._slip_n = 0
        self._open_n = 0
        self._direct_grasp_done = False
        self._changed = True
        self._stage = self._make_stage()

    def _pick_best_cube(self, cubes: list[dict]):
        needed = set(self._remaining_colors())
        cands = [c for c in cubes if c["color"] in needed]
        if not cands:
            return None

        def score(c):
            xy = c["xy"]
            key = f"{c['color']}_{round(xy[0], 2)}_{round(xy[1], 2)}"
            fails = self.counter.count(key)
            # Minimum clearance to any other cube, bin, or button
            dists = [
                float(np.linalg.norm(xy - self.bin_xy)) - 0.05,
                float(np.linalg.norm(xy - self.btn_xy)) - 0.04,
            ]
            for other in cubes:
                if other["id"] != c["id"]:
                    dists.append(float(np.linalg.norm(xy - other["xy"])))
            min_clear = min(dists) if dists else 0.5
            # Prefer fewer failures, not on edge, larger clearance
            return (fails, 1 if c["edge"] else 0, -min_clear)

        cands.sort(key=score)
        return cands[0]

    def _select_from_obs(self, obs) -> list[str]:
        ev = []
        if self._all_done():
            self._set_phase("press_button")
            ev.append(f"all quotas met ({dict(self.done_counts)}) -> press_button")
            return ev
        cubes, sc = _detect_cubes(obs, self.bin_xy, self.btn_xy)
        best = self._pick_best_cube(cubes)
        if best is None:
            # Fallback: colour-conditioned RGB-D detection for touching/merged cubes
            fb_cubes = _detect_cubes_by_color_depth(obs, self.bin_xy, self.btn_xy, set(self._remaining_colors()))
            if fb_cubes:
                cubes = cubes + fb_cubes
                best = self._pick_best_cube(cubes)
        if best is None:
            self._wait_scan_n += 1
            if self._wait_scan_n == 4:
                self.log(f"  select_cube: no {self._remaining_colors()} cube found; scene={sc.summary()['objects']}")
            return ev
        self._wait_scan_n = 0
        self.target_xy = best["xy"].copy()
        self.target_color = best["color"]
        self.target_key = f"{best['color']}_{round(best['xy'][0], 2)}_{round(best['xy'][1], 2)}"
        self.other_cubes = [c["xy"].copy() for c in cubes if c["id"] != best["id"]]
        # Choose approach: pi0.5 policy first, direct top-down fallback if policy failed twice on this target
        approach = self.counter.next_approach(self.target_key, ["policy_grasp", "policy_grasp_2", "direct_grasp"])
        self.use_direct_grasp = (approach == "direct_grasp" or approach is None)
        self._set_phase("approach_cube")
        ev.append(
            f"selected {self.target_color} cube at {np.round(self.target_xy, 3).tolist()} "
            f"(done {dict(self.done_counts)}/{dict(self.quota)}, approach={approach})"
        )
        return ev

    def _on_premise_resolved(self, name: str, r: Resolution):
        if name == "target_cube_present":
            if r.value and isinstance(r.value, dict) and "xy" in r.value:
                self.target_xy = np.asarray(r.value["xy"], dtype=float)
                self.target_color = r.value["color"]
                self._set_phase("approach_cube")
            else:
                self._set_phase("select_cube")

    # ---- stage construction
    def _make_bumps(self, include_cubes: bool = True) -> list[Bump]:
        bumps = [
            Bump("bin", np.array([self.bin_xy[0], self.bin_xy[1], 0.03]), np.array([0.068, 0.068, 0.060]), weight=1.0),
            Bump("button", np.array([self.btn_xy[0], self.btn_xy[1], 0.02]), np.array([0.048, 0.048, 0.045]), weight=1.0),
        ]
        if include_cubes:
            for i, cxy in enumerate(self.other_cubes):
                bumps.append(
                    Bump(f"cube_{i}", np.array([cxy[0], cxy[1], 0.02]), np.array([0.024, 0.024, 0.048]), weight=0.9)
                )
        return bumps

    def _make_stage(self) -> Stage:
        if self.phase == "approach_cube" and self.target_xy is not None:
            g = np.array([self.target_xy[0], self.target_xy[1], 0.105])
            return Stage(
                "approach_cube", g, [0.02, 0.02, 0.025],
                Workspace(g, 0.025, 0.14), self._make_bumps(True),
                prompt=f"pick up the {self.target_color} cube", gripper=1.0, transit_z=0.18,
            )
        if self.phase == "grasp_cube" and self.target_xy is not None:
            g = np.array([self.target_xy[0], self.target_xy[1], 0.020])
            return Stage(
                "grasp_cube", g, [0.02, 0.02, 0.025],
                Workspace(g, 0.055, 0.14, guard=0.55), self._make_bumps(True),
                prompt=f"pick up the {self.target_color} cube", gripper=1.0, transit_z=0.18,
            )
        if self.phase == "carry_to_bin":
            g = np.array([self.bin_xy[0], self.bin_xy[1], 0.20])
            return Stage(
                "carry_to_bin", g, [0.02, 0.02, 0.025],
                Workspace(g, 0.03, 0.25), [],
                prompt=f"put the {self.target_color} cube into the bin", gripper=-1.0, transit_z=0.22,
            )
        if self.phase == "drop_in_bin":
            g = np.array([self.bin_xy[0], self.bin_xy[1], 0.19])
            return Stage(
                "drop_in_bin", g, [0.02, 0.02, 0.025],
                Workspace(g, 0.03, 0.25), [],
                prompt=f"put the {self.target_color} cube into the bin", gripper=1.0, transit_z=0.22,
            )
        if self.phase == "press_button":
            g = np.array([self.btn_xy[0], self.btn_xy[1], 0.030])
            return Stage(
                "press_button", g, [0.02, 0.02, 0.025],
                Workspace(g, 0.07, 0.18), [],
                prompt="press the button to stop", gripper=-1.0, transit_z=0.18,
            )
        # select_cube / recover_open
        g = np.array([-0.15, 0.0, 0.22])
        return Stage(
            self.phase, g, [0.03, 0.03, 0.03],
            Workspace(g, 0.05, 0.30), [],
            prompt=self.ctx.instruction, gripper=1.0, transit_z=0.22,
        )

    # ---- runtime interface
    def stage(self) -> Stage:
        return self._stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def gripper(self, o, cmd: float) -> float:
        if self.phase == "carry_to_bin":
            return -1.0
        if self.phase in ("approach_cube", "drop_in_bin", "recover_open"):
            return 1.0
        if self.phase == "press_button" and self._btn_attempt < 5:
            return -1.0
        return cmd

    def forced_plan(self, o):
        p = np.asarray(o.p, dtype=float)

        if self.phase == "select_cube":
            # Move to clear observation height if currently low so we don't occlude cubes
            if p[2] < 0.18:
                goal = np.array([p[0], p[1], 0.22])
                pts = _linear_pts(p, goal, 0.018)
                return {"name": "lift to scan", "points": pts, "grippers": [1.0] * len(pts)}
            if self._wait_scan_n >= 2:
                # Cycle through high clear scan poses so the arm never parks over a hidden cube
                scan_poses = [
                    np.array([-0.08, 0.00, 0.42]),
                    np.array([-0.15, 0.24, 0.36]),
                    np.array([-0.15, -0.24, 0.36]),
                ]
                idx = ((self._wait_scan_n - 2) // 18) % len(scan_poses)
                goal = scan_poses[idx]
                if np.linalg.norm(p - goal) > 0.03:
                    pts = _linear_pts(p, goal, 0.022)
                    return {"name": f"move to clear scan pose #{idx}", "points": pts, "grippers": [1.0] * len(pts)}
                # Hold briefly while waiting for dynamic cube spawn
                return {"name": "wait for cube spawn", "points": [p.copy()] * 6, "grippers": [1.0] * 6}
            return {"name": "scan hold", "points": [p.copy()] * 2, "grippers": [1.0] * 2}

        if self.phase == "recover_open":
            pts = []
            cur = p.copy()
            if o.finger < 0.032:
                pts.extend([cur.copy()] * 6)
            lift = np.array([cur[0], cur[1], max(cur[2], 0.16)])
            if np.linalg.norm(lift - cur) > 0.01:
                pts.extend(_linear_pts(cur, lift, 0.016))
            if not pts:
                pts = [cur.copy()] * 2
            return {"name": "open and lift recover", "points": pts, "grippers": [1.0] * len(pts)}

        if self.phase == "approach_cube" and self.target_xy is not None:
            pts = []
            cur = p.copy()
            xy_err = float(np.linalg.norm(cur[:2] - self.target_xy))
            if xy_err > 0.035 and cur[2] < 0.16:
                up = np.array([cur[0], cur[1], 0.18])
                pts.extend(_linear_pts(cur, up, 0.016))
                cur = up
            if xy_err > 0.012:
                over = np.array([self.target_xy[0], self.target_xy[1], max(cur[2], 0.16)])
                pts.extend(_linear_pts(cur, over, 0.016))
                cur = over
            pre = np.array([self.target_xy[0], self.target_xy[1], 0.105])
            if np.linalg.norm(pre - cur) > 0.008:
                pts.extend(_linear_pts(cur, pre, 0.014))
            if pts:
                return {"name": "approach pre-grasp", "points": pts, "grippers": [1.0] * len(pts)}
            return None

        if self.phase == "grasp_cube" and self.target_xy is not None and self.use_direct_grasp:
            # Direct top-down contact grasp fallback after policy failed twice on this target
            if not self._direct_grasp_done:
                self._direct_grasp_done = True
                pts, grips = [], []
                cur = p.copy()
                above = np.array([self.target_xy[0], self.target_xy[1], 0.085])
                if np.linalg.norm(above - cur) > 0.01:
                    seg = _linear_pts(cur, above, 0.014)
                    pts.extend(seg)
                    grips.extend([1.0] * len(seg))
                    cur = above
                down = np.array([self.target_xy[0], self.target_xy[1], 0.019])
                seg = _linear_pts(cur, down, 0.010)
                pts.extend(seg)
                grips.extend([1.0] * len(seg))
                # Close gripper
                pts.extend([down.copy()] * 8)
                grips.extend([-1.0] * 8)
                return {"name": "contact: direct top-down grasp", "points": pts, "grippers": grips}
            return None

        if self.phase == "carry_to_bin":
            pts = []
            cur = p.copy()
            if cur[2] < 0.185:
                up = np.array([cur[0], cur[1], 0.20])
                pts.extend(_linear_pts(cur, up, 0.015))
                cur = up
            over_bin = np.array([self.bin_xy[0], self.bin_xy[1], 0.20])
            if np.linalg.norm(over_bin - cur) > 0.012:
                pts.extend(_linear_pts(cur, over_bin, 0.016))
            if not pts:
                pts = [over_bin] * 2
            return {"name": "carry to bin", "points": pts, "grippers": [-1.0] * len(pts)}

        if self.phase == "drop_in_bin":
            hold = np.array([self.bin_xy[0], self.bin_xy[1], 0.19])
            pts = _linear_pts(p, hold, 0.015) if np.linalg.norm(hold - p) > 0.015 else []
            pts.extend([hold.copy()] * 8)
            return {"name": "drop in bin", "points": pts, "grippers": [1.0] * len(pts)}

        if self.phase == "press_button":
            offsets = [
                np.array([0.0, 0.0]),
                np.array([-0.008, 0.0]),
                np.array([0.008, 0.0]),
                np.array([0.0, -0.008]),
                np.array([0.0, 0.008]),
            ]
            if self._btn_attempt >= len(offsets):
                # Hand over to pi0.5 policy if all direct press attempts didn't trigger termination
                return None
            bxy = self.btn_xy + offsets[self._btn_attempt]
            self._btn_attempt += 1
            pts, grips = [], []
            cur = p.copy()
            if cur[2] < 0.15:
                up = np.array([cur[0], cur[1], 0.16])
                seg = _linear_pts(cur, up, 0.016)
                pts.extend(seg)
                grips.extend([-1.0] * len(seg))
                cur = up
            over = np.array([bxy[0], bxy[1], 0.15])
            if np.linalg.norm(over - cur) > 0.010:
                seg = _linear_pts(cur, over, 0.016)
                pts.extend(seg)
                grips.extend([-1.0] * len(seg))
                cur = over
            # Ensure gripper fully closed before pressing
            pts.extend([over.copy()] * 5)
            grips.extend([-1.0] * 5)
            # Press down straight onto button
            down = np.array([bxy[0], bxy[1], 0.022])
            seg = _linear_pts(over, down, 0.010)
            pts.extend(seg)
            grips.extend([-1.0] * len(seg))
            pts.extend([down.copy()] * 6)
            grips.extend([-1.0] * 6)
            # Retract straight up
            seg = _linear_pts(down, over, 0.012)
            pts.extend(seg)
            grips.extend([-1.0] * len(seg))
            return {"name": f"contact: press button #{self._btn_attempt}", "points": pts, "grippers": grips}

        return None

    def update(self, o) -> list[str]:
        ev = []
        self.phase_step += 1
        self.monitor.update(o, o.step)

        if self.phase == "select_cube":
            if o.p[2] >= 0.17:
                ev.extend(self._select_from_obs(o))
            return ev

        if self.phase == "recover_open":
            if o.finger > 0.032 and o.p[2] >= 0.15:
                self._set_phase("select_cube")
                ev.append("recover_open done -> select_cube")
            elif self.phase_step > 30:
                self._set_phase("select_cube")
                ev.append("recover_open timeout -> select_cube")
            return ev

        if self.phase == "approach_cube" and self.target_xy is not None:
            xy_err = float(np.linalg.norm(o.p[:2] - self.target_xy))
            if xy_err < 0.018 and o.p[2] < 0.125 and not self.monitor.hold:
                self._set_phase("grasp_cube")
                ev.append(f"approach done (xy_err={xy_err:.3f}) -> grasp_cube")
            elif self.phase_step > 60:
                self._set_phase("grasp_cube")
                ev.append("approach timeout -> grasp_cube")
            return ev

        if self.phase == "grasp_cube":
            # Check for successful grasp (cube held between fingers: ~0.0183 m)
            if o.cmd_gripper < 0 and 0.010 <= o.finger <= 0.030:
                self._grasp_hold_n += 1
                self._empty_close_n = 0
                if self._grasp_hold_n >= 3:
                    self._set_phase("carry_to_bin")
                    ev.append(f"grasped {self.target_color} cube (finger={o.finger:.4f}) -> carry_to_bin")
                    return ev
            elif o.cmd_gripper < 0 and o.finger < 0.008:
                self._empty_close_n += 1
                self._grasp_hold_n = 0
                if self._empty_close_n >= 5:
                    app = "direct_grasp" if self.use_direct_grasp else (
                        "policy_grasp" if self.counter.count(self.target_key) == 0 else "policy_grasp_2"
                    )
                    self.counter.fail(self.target_key, approach=app, why=f"empty close finger={o.finger:.4f}")
                    self._set_phase("recover_open")
                    ev.append(f"missed grasp (finger={o.finger:.4f}) -> recover_open")
                    return ev
            else:
                self._grasp_hold_n = 0
                self._empty_close_n = 0

            if self.phase_step > 85:
                app = "direct_grasp" if self.use_direct_grasp else (
                    "policy_grasp" if self.counter.count(self.target_key) == 0 else "policy_grasp_2"
                )
                self.counter.fail(self.target_key, approach=app, why="grasp timeout")
                self._set_phase("recover_open")
                ev.append("grasp_cube timeout -> recover_open")
            return ev

        if self.phase == "carry_to_bin":
            # Slip check once lifted
            if o.p[2] > 0.09 and o.finger < 0.008:
                self._slip_n += 1
                if self._slip_n >= 3:
                    self.counter.fail(self.target_key, approach="carry", why=f"slipped finger={o.finger:.4f}")
                    self._set_phase("recover_open")
                    ev.append(f"cube slipped during carry (finger={o.finger:.4f}) -> recover_open")
                    return ev
            else:
                self._slip_n = 0

            xy_err = float(np.linalg.norm(o.p[:2] - self.bin_xy))
            if xy_err < 0.018 and o.p[2] > 0.175 and 0.010 <= o.finger <= 0.032:
                self._set_phase("drop_in_bin")
                ev.append(f"over bin (xy_err={xy_err:.3f}, finger={o.finger:.4f}) -> drop_in_bin")
            elif self.phase_step > 70:
                if o.finger >= 0.010:
                    self._set_phase("drop_in_bin")
                    ev.append("carry timeout (holding) -> drop_in_bin")
                else:
                    self._set_phase("recover_open")
                    ev.append("carry timeout (empty) -> recover_open")
            return ev

        if self.phase == "drop_in_bin":
            if o.finger > 0.035:
                self._open_n += 1
                if self._open_n >= 4:
                    if self.target_color in self.done_counts:
                        self.done_counts[self.target_color] += 1
                    self.counter.success(self.target_key)
                    ev.append(
                        f"deposited {self.target_color} cube "
                        f"({dict(self.done_counts)}/{dict(self.quota)})"
                    )
                    if self._all_done():
                        self._set_phase("press_button")
                        ev.append("all quotas met -> press_button")
                    else:
                        self._set_phase("select_cube")
                        ev.append("next cube -> select_cube")
            elif self.phase_step > 30:
                if self.target_color in self.done_counts:
                    self.done_counts[self.target_color] += 1
                self._set_phase("press_button" if self._all_done() else "select_cube")
                ev.append("drop_in_bin timeout -> advancing")
            return ev

        return ev

    def ledger(self) -> dict:
        return {
            "phase": self.phase,
            "quota": dict(self.quota),
            "done_counts": dict(self.done_counts),
            "bin_xy": np.round(self.bin_xy, 4).tolist(),
            "btn_xy": np.round(self.btn_xy, 4).tolist(),
            "vlm_triggers": self.vlm_triggers,
            "retry": self.counter.summary(),
            "premises": self.monitor.ledger(),
        }


def build_plus(ctx):
    """Build the BinFillField from reset observation and instruction (0 VLM calls on clean scenes)."""
    quota = parse_quota(ctx.instruction)
    if not quota:
        raise RuntimeError(f"could not parse cube quota from instruction: {ctx.instruction!r}")

    obs0 = ctx.episode.obs
    fr0 = plus_geo.frame_from_obs(obs0, "front")
    scene0 = plus_geo.detect(fr0)
    bins, btns = _classify_fixtures(scene0)

    ok_ev, reasons = ec.all_ok(
        ec.count_plausible(len(bins), lo=1, hi=1, what="bin"),
        ec.count_plausible(len(btns), lo=1, hi=1, what="button"),
    )

    vlm_triggers = []
    bin_obj = bins[0] if len(bins) == 1 else None
    btn_obj = btns[0] if len(btns) == 1 else None

    if not ok_ev:
        ctx.log(f"BinFill t=0 fixture check uncertain ({reasons}); using frugal fallback")
        sheet = AnswerSheet(max_calls=ctx.max_calls, log=ctx.log)
        if bin_obj is None:
            if len(bins) > 1:
                bin_obj = max(bins, key=lambda o: o.area)
            elif scene0.objects:
                vlm_triggers.append("t0_bin_missing")
                ans = sheet.ask(
                    "Which numbered object is the open rectangular bin/box for putting cubes into?",
                    candidates=scene0.objects, current=obs0.rgb, n_answers=1,
                )
                if ans.ok and ans.ids:
                    bin_obj = scene0.by_id(ans.ids[0])
                if bin_obj is None:
                    bin_obj = max(scene0.objects, key=lambda o: o.area)
        if btn_obj is None:
            if len(btns) > 1:
                btn_obj = min(btns, key=lambda o: abs(o.top - 0.033) + abs(o.area - 0.0050) * 10)
            elif scene0.objects:
                vlm_triggers.append("t0_btn_missing")
                ans = sheet.ask(
                    "Which numbered object is the stop button on the table?",
                    candidates=scene0.objects, current=obs0.rgb, n_answers=1,
                )
                if ans.ok and ans.ids:
                    btn_obj = scene0.by_id(ans.ids[0])
                if btn_obj is None:
                    rem = [o for o in scene0.objects if bin_obj is None or o.id != bin_obj.id]
                    if rem:
                        btn_obj = max(rem, key=lambda o: o.area)

    if bin_obj is None or btn_obj is None:
        raise RuntimeError(f"failed to localize bin ({bin_obj}) or button ({btn_obj})")

    bin_xy = np.asarray(bin_obj.xy, dtype=float) + BIN_BIAS
    btn_xy = np.asarray(btn_obj.xy, dtype=float) + BTN_BIAS
    ctx.log(
        f"BinFill init: quota={dict(quota)} bin={np.round(bin_xy, 3).tolist()} "
        f"btn={np.round(btn_xy, 3).tolist()} vlm_triggers={vlm_triggers}"
    )
    return BinFillField(ctx, quota=quota, bin_xy=bin_xy, btn_xy=btn_xy, vlm_triggers=vlm_triggers)
