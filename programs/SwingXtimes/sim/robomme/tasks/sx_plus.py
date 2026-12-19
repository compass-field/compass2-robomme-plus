"""Tier 3 COMPASS2 task field for RoboMME SwingXtimes (`sx_plus`).

Geometry-first dual-view RGB-D perception + explicit swing-count state machine +
proactive high-effort VLM disambiguation (AnswerSheet, safe fast fallback when broker
is unreachable) + closed-loop grasp/drop/release/button-press verification.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from scipy import ndimage

from field import Bump, Stage, Workspace
from tasks import plus_geo as geo
from tasks.answer_sheet import AnswerSheet
from tasks.plus_retry import FailureCounter
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="SwingXtimes",
    build_plus="tasks.sx_plus:build_plus",
    robot="gripper",
    skill=None,
    opts={"max_model_calls": 4},
)

COLOR_DEFS = (
    ("red", lambda h: (h < 20.0) | (h >= 340.0)),
    ("orange", lambda h: (h >= 20.0) & (h < 45.0)),
    ("yellow", lambda h: (h >= 45.0) & (h < 75.0)),
    ("green", lambda h: (h >= 75.0) & (h < 165.0)),
    ("cyan", lambda h: (h >= 165.0) & (h < 200.0)),
    ("blue", lambda h: (h >= 200.0) & (h < 265.0)),
    ("purple", lambda h: (h >= 265.0) & (h < 340.0)),
)

COUNT_WORDS = {
    "one": 1, "once": 1, "1": 1,
    "two": 2, "twice": 2, "2": 2,
    "three": 3, "3": 3,
    "four": 4, "4": 4,
    "five": 5, "5": 5,
    "six": 6, "6": 6,
}

# Front-camera perspective bias on 4cm cube top-face centroid (measured on 25 train H5 demos: mean dx = -0.76cm).
FRONT_CUBE_X_BIAS = -0.006


# ---------------------------------------------------------------------------
# Instruction parsing
# ---------------------------------------------------------------------------
def parse_sx_instruction(instruction: str) -> dict:
    """Parse target cube color, swing count, and side order from task_goal."""
    text = (instruction or "").lower()
    m_col = re.search(r"\b(red|green|blue|yellow|orange|purple|cyan)\s+cube\b", text)
    if not m_col:
        m_col = re.search(r"\b(red|green|blue|yellow|orange|purple|cyan)\b", text)
    color = m_col.group(1) if m_col else "red"

    count = 1
    m_rep = re.search(r"\b(one|two|three|four|five|six|\d+)\s+times?\b", text)
    if m_rep:
        tok = m_rep.group(1)
        count = COUNT_WORDS.get(tok, int(tok) if tok.isdigit() else 1)
    elif "twice" in text:
        count = 2

    i_right = text.find("right-side")
    i_left = text.find("left-side")
    if i_left >= 0 and (i_right < 0 or i_left < i_right):
        first_side, second_side = "left", "right"
    else:
        first_side, second_side = "right", "left"

    m_put = re.search(r"put\s+it\s+down\s+on\s+the\s+(left|right)-side", text)
    putdown_side = m_put.group(1) if m_put else second_side

    return {
        "color": color,
        "count": max(1, int(count)),
        "first_side": first_side,
        "second_side": second_side,
        "putdown_side": putdown_side,
    }


# ---------------------------------------------------------------------------
# Geometry-first layered RGB-D perception
# ---------------------------------------------------------------------------
def _rgb_hsv_sat_hue(rgb: np.ndarray):
    r = rgb[..., 0].astype(np.float64)
    g = rgb[..., 1].astype(np.float64)
    b = rgb[..., 2].astype(np.float64)
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    d = np.maximum(mx - mn, 1e-6)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    h_deg = np.where(
        mx == r, ((g - b) / d) % 6.0,
        np.where(mx == g, (b - r) / d + 2.0, (r - g) / d + 4.0)
    ) * 60.0
    return mx, sat, h_deg


def detect_sx_scene(rgb, depth, extrinsic, K=None, q=None, eef=None, finger=0.04) -> dict:
    """Detect cubes (split by hue), button, and left/right flat targets from front RGB-D."""
    out = {"cubes": [], "buttons": [], "targets": {}, "target_list": [], "plane": (0.0, 0.0, 0.0), "warnings": []}
    if rgb is None or depth is None or extrinsic is None:
        out["warnings"].append("missing rgb/depth/extrinsic")
        return out
    try:
        world = geo.backproject(depth, extrinsic, K)
        fin = np.all(np.isfinite(world), axis=-1)
        x0, x1 = -0.44, 0.40
        y0, y1 = -0.45, 0.45
        inside = fin & (world[..., 0] > x0) & (world[..., 0] < x1) & (world[..., 1] > y0) & (world[..., 1] < y1)
        rmask = np.zeros(world.shape[:2], dtype=bool)
        if q is not None and len(np.asarray(q).ravel()) >= 7:
            rmask = geo.robot_mask(world, np.asarray(q).ravel()[:7], eef, finger, 0.015)
        valid = inside & ~rmask
        plane, _inl, warn = geo.fit_table(world, valid & (world[..., 2] < 0.08))
        if warn:
            out["warnings"].append(warn)
        out["plane"] = plane
        h = world[..., 2] - (plane[0] * world[..., 0] + plane[1] * world[..., 1] + plane[2])

        mx, sat, h_deg = _rgb_hsv_sat_hue(rgb)

        # 1) Cubes: 4cm saturated cubes, split by hue class so touching cubes never merge
        cube_px = valid & (h > 0.022) & (h < 0.065) & (sat > 0.35) & (mx > 40.0)
        cubes = []
        cid = 1
        for cname, hfn in COLOR_DEFS:
            m = cube_px & hfn(h_deg)
            if int(m.sum()) < 10:
                continue
            lab, n = ndimage.label(m)
            for i in range(1, n + 1):
                mi = lab == i
                n_px = int(mi.sum())
                if n_px < 10:
                    continue
                pts = world[mi]
                top_pts = pts[h[mi] > 0.031]
                use = top_pts if len(top_pts) >= 5 else pts
                xy = np.median(use[:, :2], axis=0).astype(float)
                xy[0] += FRONT_CUBE_X_BIAS
                vs, us = np.nonzero(mi)
                bbox = [int(us.min()), int(vs.min()), int(us.max()), int(vs.max())]
                cubes.append({
                    "id": cid,
                    "color": cname,
                    "xy": xy,
                    "top": float(np.quantile(h[mi], 0.95)),
                    "n_px": n_px,
                    "bbox": bbox,
                })
                cid += 1
        out["cubes"] = cubes

        # Heightmap grid (4mm) for achromatic button & flat targets
        c = 0.004
        nx, ny = int(round((x1 - x0) / c)), int(round((y1 - y0) / c))

        def cells_from_mask(mask):
            grid = np.zeros((nx, ny), dtype=bool)
            vi = np.nonzero(mask)
            if len(vi[0]):
                ix = np.clip(((world[vi][:, 0] - x0) / c).astype(int), 0, nx - 1)
                iy = np.clip(((world[vi][:, 1] - y0) / c).astype(int), 0, ny - 1)
                grid[ix, iy] = True
                grid = ndimage.binary_closing(grid, iterations=1)
            return grid

        # 2) Button: achromatic ~3.3cm cylinder
        btn_px = valid & (h > 0.016) & (h < 0.042) & (sat < 0.25)
        bgrid = cells_from_mask(btn_px)
        blab, bn = ndimage.label(bgrid, structure=np.ones((3, 3)))
        buttons = []
        for i in range(1, bn + 1):
            mi = blab == i
            area = float(mi.sum() * c * c)
            if area < 0.0009:
                continue
            coords = (np.argwhere(mi) + 0.5) * c + np.array([x0, y0])
            bxy = coords.mean(0)
            uv = geo.project(np.array([bxy[0], bxy[1], 0.03]), extrinsic, K)
            buttons.append({
                "id": 100 + len(buttons),
                "xy": bxy,
                "area": area,
                "bbox": [int(uv[0]) - 8, int(uv[1]) - 8, int(uv[0]) + 8, int(uv[1]) + 8],
            })
        buttons.sort(key=lambda b: -b["area"])
        out["buttons"] = buttons

        # 3) Flat targets: achromatic ~0.8cm discs, excluding button footprint
        t_px = valid & (h > 0.003) & (h < 0.014) & (sat < 0.30)
        tgrid = cells_from_mask(t_px)
        if buttons:
            bxy = buttons[0]["xy"]
            gx = (np.arange(nx) + 0.5) * c + x0
            gy = (np.arange(ny) + 0.5) * c + y0
            GX, GY = np.meshgrid(gx, gy, indexing="ij")
            tgrid &= ((GX - bxy[0]) ** 2 + (GY - bxy[1]) ** 2) > 0.055 ** 2
        tlab, tn = ndimage.label(tgrid, structure=np.ones((3, 3)))
        targets = []
        for i in range(1, tn + 1):
            mi = tlab == i
            area = float(mi.sum() * c * c)
            if area < 0.0007:
                continue
            coords = (np.argwhere(mi) + 0.5) * c + np.array([x0, y0])
            txy = coords.mean(0)
            targets.append({"xy": txy, "area": area})
        targets.sort(key=lambda t: -t["area"])
        targets = targets[:2]
        targets.sort(key=lambda t: float(t["xy"][1]))
        out["target_list"] = targets
        if len(targets) == 2:
            out["targets"] = {"right": targets[0], "left": targets[1]}
        elif len(targets) == 1:
            side = "right" if targets[0]["xy"][1] < 0 else "left"
            out["targets"] = {side: targets[0]}
    except Exception as exc:  # noqa: BLE001
        out["warnings"].append(f"detect_sx_scene error: {exc!r}")
    return out


def refine_cube_wrist(o, color: str, approx_xy: np.ndarray, max_shift: float = 0.045):
    """Overhead wrist RGB-D refinement of target cube XY (zero perspective bias)."""
    if o.wrist is None or o.wrist_depth is None or o.wrist_extrinsic is None:
        return None
    try:
        world = geo.backproject(o.wrist_depth, o.wrist_extrinsic, o.wrist_K)
        fin = np.all(np.isfinite(world), axis=-1)
        near = fin & (np.linalg.norm(world[..., :2] - approx_xy[None, None, :], axis=-1) < max_shift)
        near &= (world[..., 2] > 0.022) & (world[..., 2] < 0.060)
        mx, sat, h_deg = _rgb_hsv_sat_hue(o.wrist)
        hfn = dict(COLOR_DEFS).get(color)
        if hfn is None:
            return None
        m = near & (sat > 0.35) & (mx > 40.0) & hfn(h_deg)
        if int(m.sum()) < 25:
            return None
        pts = world[m]
        top_pts = pts[pts[:, 2] > 0.032]
        use = top_pts if len(top_pts) >= 12 else pts
        xy = np.median(use[:, :2], axis=0).astype(float)
        if np.linalg.norm(xy - approx_xy) > max_shift:
            return None
        return xy
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------------------
# Smooth Cartesian trajectory helper
# ---------------------------------------------------------------------------
def _lin_points(start: np.ndarray, waypoints: list, step_m: float = 0.012, dwell: int = 0) -> list:
    """Linearly interpolate a list of 3D waypoints with max step size `step_m`."""
    p = np.asarray(start, dtype=float).copy()
    pts = []
    for wp in waypoints:
        wp = np.asarray(wp, dtype=float)
        d = float(np.linalg.norm(wp - p))
        n = max(1, int(np.ceil(d / step_m)))
        for k in range(1, n + 1):
            pts.append(p + (wp - p) * (k / n))
        p = wp
    for _ in range(dwell):
        pts.append(p.copy())
    return pts


# ---------------------------------------------------------------------------
# Task Field
# ---------------------------------------------------------------------------
class SwingXtimesField:
    """Closed-loop multi-stage task field for SwingXtimes."""

    def __init__(self, ctx, spec_parsed: dict, scene: dict, target_cube: dict, sheet: AnswerSheet):
        self.ctx = ctx
        self.log = ctx.log
        self.spec_parsed = spec_parsed
        self.color = spec_parsed["color"]
        self.count = spec_parsed["count"]
        self.first_side = spec_parsed["first_side"]
        self.second_side = spec_parsed["second_side"]
        self.putdown_side = spec_parsed["putdown_side"]
        self.sheet = sheet

        self.cube_xy = np.asarray(target_cube["xy"], dtype=float).copy()
        self.distractors = [
            np.asarray(c["xy"], dtype=float).copy()
            for c in scene["cubes"]
            if c["id"] != target_cube["id"]
        ]
        self.btn_xy = (
            np.asarray(scene["buttons"][0]["xy"], dtype=float).copy()
            if scene["buttons"]
            else np.array([-0.18, 0.0])
        )
        self.targets = {
            k: np.asarray(v["xy"], dtype=float).copy()
            for k, v in scene["targets"].items()
        }
        self.target_areas = {
            k: float(v["area"])
            for k, v in scene["targets"].items()
        }
        if "right" not in self.targets:
            self.targets["right"] = np.array([-0.10, -0.20])
            self.target_areas["right"] = 0.0
        if "left" not in self.targets:
            self.targets["left"] = np.array([-0.10, 0.20])
            self.target_areas["left"] = 0.0

        self.phase = "approach_cube"
        self.swings_done = 0
        self._changed = True
        self._phase_steps = 0
        self._held_streak = 0
        self._miss_streak = 0
        self._drop_streak = 0
        self._arrive_streak = 0
        self._open_streak = 0
        self._wrist_refined = False
        self._forced_active = False
        self._use_direct_grasp = False
        self._btn_attempts = 0
        self.retry = FailureCounter(reperceive_after=2, give_up_after=6, log=ctx.log)
        self.retry_offsets = (
            (0.0, 0.0),
            (0.004, 0.0),
            (-0.004, 0.0),
            (0.0, 0.004),
            (0.0, -0.004),
        )
        self._stage = self._build_stage()

    # ---- stage construction
    def _bumps_for_grasp(self) -> list:
        bumps = []
        for idx, dxy in enumerate(self.distractors):
            if np.linalg.norm(dxy - self.cube_xy) > 0.055:
                bumps.append(Bump(f"distractor_{idx}", np.array([dxy[0], dxy[1], 0.025]), np.array([0.032, 0.032, 0.045])))
        if np.linalg.norm(self.btn_xy - self.cube_xy) > 0.065:
            bumps.append(Bump("button", np.array([self.btn_xy[0], self.btn_xy[1], 0.020]), np.array([0.045, 0.045, 0.040])))
        return bumps

    def _build_stage(self) -> Stage:
        if self.phase == "approach_cube":
            g = np.array([self.cube_xy[0], self.cube_xy[1], 0.140])
            return Stage("approach_cube", g, [0.02, 0.02, 0.02], Workspace(g, 0.03, 0.20),
                         self._bumps_for_grasp(), prompt=f"pick up the {self.color} cube", gripper=1.0, transit_z=0.18)
        if self.phase == "grasp_cube":
            g = np.array([self.cube_xy[0], self.cube_xy[1], 0.022])
            return Stage("grasp_cube", g, [0.015, 0.015, 0.02], Workspace(g, 0.055, 0.175, guard=0.15),
                         self._bumps_for_grasp(), prompt=f"pick up the {self.color} cube", gripper=1.0, transit_z=0.16)
        if self.phase == "lift_cube":
            g = np.array([self.cube_xy[0], self.cube_xy[1], 0.135])
            return Stage("lift_cube", g, [0.02, 0.02, 0.02], Workspace(g, 0.04, 0.22),
                         [], prompt=self.ctx.instruction, gripper=-1.0, transit_z=0.15)
        if self.phase in ("swing_first", "swing_second"):
            side = self.first_side if self.phase == "swing_first" else self.second_side
            txy = self.targets[side]
            g = np.array([txy[0], txy[1], 0.100])
            return Stage(f"{self.phase}_{self.swings_done + 1}", g, [0.015, 0.015, 0.02], Workspace(g, 0.03, 0.16),
                         [], prompt=self.ctx.instruction, gripper=-1.0, transit_z=0.12)
        if self.phase == "putdown":
            txy = self.targets[self.putdown_side]
            g = np.array([txy[0], txy[1], 0.055])
            return Stage("putdown", g, [0.015, 0.015, 0.02], Workspace(g, 0.03, 0.16),
                         [], prompt=self.ctx.instruction, gripper=1.0, transit_z=0.14)
        # press_button / done
        g = np.array([self.btn_xy[0], self.btn_xy[1], 0.022])
        return Stage(self.phase, g, [0.015, 0.015, 0.02], Workspace(g, 0.03, 0.18),
                     [], prompt="press the button to stop", gripper=-1.0, transit_z=0.16)

    def _enter(self, phase: str):
        self.phase = phase
        self._phase_steps = 0
        self._held_streak = 0
        self._miss_streak = 0
        self._drop_streak = 0
        self._arrive_streak = 0
        self._open_streak = 0
        self._forced_active = False
        self._stage = self._build_stage()
        self._changed = True

    # ---- perception refresh & proactive VLM verification
    def _reperceive_cube(self, o, verify_vlm: bool = False) -> bool:
        sc = detect_sx_scene(o.rgb, o.depth, o.extrinsic, None, o.q, np.concatenate([o.p, o.rpy]), o.finger)
        matched = [c for c in sc["cubes"] if c["color"] == self.color]
        if verify_vlm and sc["cubes"]:
            q = f"Which numbered object is the {self.color} cube to pick up?"
            hint = f"id {matched[0]['id']}" if len(matched) == 1 else None
            ans = self.sheet.ask(q, sc["cubes"], o.rgb, hint=hint, n_answers=1, tag="verify_cube")
            if ans.ok and ans.ids:
                by_id = {c["id"]: c for c in sc["cubes"]}
                if ans.ids[0] in by_id:
                    matched = [by_id[ans.ids[0]]]
        if matched:
            best = min(matched, key=lambda c: float(np.linalg.norm(c["xy"] - self.cube_xy)))
            self.cube_xy = np.asarray(best["xy"], dtype=float).copy()
            self.distractors = [np.asarray(c["xy"], dtype=float).copy() for c in sc["cubes"] if c["id"] != best["id"]]
            self._wrist_refined = False
            return True
        return False

    def _refresh_targets_after_lift(self, o):
        """If a target was partially occluded by the cube at reset (e.g. ep31), refresh it once cube is lifted."""
        if min(self.target_areas.values()) >= 0.0038:
            return
        sc = detect_sx_scene(o.rgb, o.depth, o.extrinsic, None, o.q, np.concatenate([o.p, o.rpy]), o.finger)
        for side, info in sc["targets"].items():
            if info["area"] > self.target_areas.get(side, 0.0) + 0.0005:
                self.targets[side] = np.asarray(info["xy"], dtype=float).copy()
                self.target_areas[side] = float(info["area"])
                self.log(f"  sx: refreshed {side} target after lift -> {np.round(self.targets[side], 3).tolist()} (area={info['area']*1e4:.1f}cm2)")

    # ---- runtime interface
    def stage(self) -> Stage:
        return self._stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def gripper(self, o, cmd: float) -> float:
        if self.phase in ("lift_cube", "swing_first", "swing_second"):
            return -1.0
        if self.phase == "approach_cube":
            return 1.0
        return cmd

    def forced_plan(self, o):
        """Return deterministic Cartesian plans for transit/swing/putdown/button and grasp recovery."""
        p = np.asarray(o.p, dtype=float)

        if self.phase == "approach_cube":
            goal = np.array([self.cube_xy[0], self.cube_xy[1], 0.140])
            wps = []
            if p[2] < 0.135 and np.linalg.norm(p[:2] - goal[:2]) > 0.04:
                wps.append(np.array([p[0], p[1], 0.155]))
                wps.append(np.array([goal[0], goal[1], 0.155]))
            wps.append(goal)
            pts = _lin_points(p, wps, step_m=0.015, dwell=2)
            return {"name": "approach cube", "points": pts, "grippers": [1.0] * len(pts)}

        if self.phase == "grasp_cube" and self._use_direct_grasp:
            self._use_direct_grasp = False
            off = self.retry_offsets[self.retry.count("cube") % len(self.retry_offsets)]
            gx, gy = self.cube_xy[0] + off[0], self.cube_xy[1] + off[1]
            pts1 = _lin_points(p, [np.array([gx, gy, max(0.11, p[2])]), np.array([gx, gy, 0.020])], step_m=0.012, dwell=2)
            grips1 = [1.0] * len(pts1)
            pts2 = [np.array([gx, gy, 0.020])] * 10
            grips2 = [-1.0] * len(pts2)
            pts3 = _lin_points(np.array([gx, gy, 0.020]), [np.array([gx, gy, 0.135])], step_m=0.012, dwell=2)
            grips3 = [-1.0] * len(pts3)
            return {
                "name": "contact grasp cube closes the gripper",
                "points": pts1 + pts2 + pts3,
                "grippers": grips1 + grips2 + grips3,
            }

        if self.phase == "lift_cube":
            goal = np.array([p[0], p[1], 0.135])
            pts = _lin_points(p, [goal], step_m=0.012, dwell=2)
            return {"name": "lift cube", "points": pts, "grippers": [-1.0] * len(pts)}

        if self.phase in ("swing_first", "swing_second"):
            side = self.first_side if self.phase == "swing_first" else self.second_side
            txy = self.targets[side]
            goal = np.array([txy[0], txy[1], 0.100])
            wps = []
            if p[2] < 0.095:
                wps.append(np.array([p[0], p[1], 0.105]))
            wps.append(goal)
            pts = _lin_points(p, wps, step_m=0.014, dwell=4)
            return {"name": f"swing to {side} target", "points": pts, "grippers": [-1.0] * len(pts)}

        if self.phase == "putdown":
            txy = self.targets[self.putdown_side]
            p_low = np.array([txy[0], txy[1], 0.055])
            p_hi = np.array([txy[0], txy[1], 0.150])
            pts1 = _lin_points(p, [p_low], step_m=0.012, dwell=2)
            grips1 = [-1.0] * len(pts1)
            pts2 = [p_low.copy()] * 10
            grips2 = [1.0] * len(pts2)
            pts3 = _lin_points(p_low, [p_hi], step_m=0.014, dwell=2)
            grips3 = [1.0] * len(pts3)
            return {
                "name": "putdown cube on target",
                "points": pts1 + pts2 + pts3,
                "grippers": grips1 + grips2 + grips3,
            }

        if self.phase == "press_button":
            self._btn_attempts += 1
            off_tbl = ((0.0, 0.0), (0.008, 0.0), (-0.008, 0.0), (0.0, 0.008), (0.0, -0.008))
            ox, oy = off_tbl[(self._btn_attempts - 1) % len(off_tbl)]
            bx, by = self.btn_xy[0] + ox, self.btn_xy[1] + oy
            z_press = 0.022 if self._btn_attempts == 1 else 0.016
            p_hi = np.array([bx, by, 0.150])
            p_lo = np.array([bx, by, z_press])
            pts1 = _lin_points(p, [np.array([p[0], p[1], max(0.150, p[2])]), p_hi], step_m=0.015, dwell=1)
            grips1 = [1.0] * len(pts1)
            pts2 = [p_hi.copy()] * 10
            grips2 = [-1.0] * len(pts2)
            pts3 = _lin_points(p_hi, [p_lo], step_m=0.012, dwell=6)
            grips3 = [-1.0] * len(pts3)
            pts4 = _lin_points(p_lo, [p_hi], step_m=0.015, dwell=4)
            grips4 = [-1.0] * len(pts4)
            return {
                "name": "contact press button",
                "points": pts1 + pts2 + pts3 + pts4,
                "grippers": grips1 + grips2 + grips3 + grips4,
            }

        return None

    def update(self, o) -> list:
        ev = []
        self._phase_steps += 1
        p = np.asarray(o.p, dtype=float)
        fin = float(o.finger)

        if self.phase == "approach_cube":
            if np.linalg.norm(p[:2] - self.cube_xy) < 0.025 and p[2] < 0.175:
                if not self._wrist_refined:
                    wxy = refine_cube_wrist(o, self.color, self.cube_xy)
                    if wxy is not None:
                        shift = float(np.linalg.norm(wxy - self.cube_xy))
                        self.cube_xy = wxy
                        ev.append(f"wrist refined cube -> {np.round(wxy, 3).tolist()} (shift {shift*100:.1f}cm)")
                    self._wrist_refined = True
                self._enter("grasp_cube")
                ev.append("approach_cube -> grasp_cube")
            return ev

        if self.phase == "grasp_cube":
            if o.cmd_gripper < 0 and 0.011 <= fin <= 0.026:
                self._held_streak += 1
                self._miss_streak = 0
            else:
                self._held_streak = 0
                if o.cmd_gripper < 0 and fin < 0.008:
                    self._miss_streak += 1
                else:
                    self._miss_streak = 0

            if self._held_streak >= 3:
                self.retry.success("cube")
                self._enter("lift_cube")
                ev.append(f"grasp verified (fin={fin:.4f}) -> lift_cube")
                return ev

            if self._miss_streak >= 8 or self._phase_steps >= 45:
                why = "closed on air" if self._miss_streak >= 8 else "grasp timeout"
                act = self.retry.fail("cube", approach=f"try_{self.retry.count('cube')}", why=why)
                self._reperceive_cube(o, verify_vlm=(act == "reperceive"))
                self._use_direct_grasp = True
                self._phase_steps = 0
                self._miss_streak = 0
                self._stage = self._build_stage()
                self._changed = True
                ev.append(f"grasp recovery ({why}, act={act}) -> direct contact grasp")
            return ev

        if self.phase == "lift_cube":
            if fin < 0.009 or fin > 0.028:
                self._drop_streak += 1
            else:
                self._drop_streak = 0
            if self._drop_streak >= 4:
                self._reperceive_cube(o, verify_vlm=False)
                self._use_direct_grasp = True
                self._enter("approach_cube")
                ev.append("dropped during lift -> approach_cube")
                return ev
            if p[2] >= 0.115:
                self._refresh_targets_after_lift(o)
                self._enter("swing_first")
                ev.append(f"lifted (z={p[2]:.3f}) -> swing_first (1/{self.count})")
            return ev

        if self.phase in ("swing_first", "swing_second"):
            if fin < 0.009 or fin > 0.028:
                self._drop_streak += 1
            else:
                self._drop_streak = 0
            if self._drop_streak >= 4:
                self._reperceive_cube(o, verify_vlm=False)
                self._use_direct_grasp = True
                self._enter("approach_cube")
                ev.append("dropped during swing -> approach_cube")
                return ev

            side = self.first_side if self.phase == "swing_first" else self.second_side
            txy = self.targets[side]
            if np.linalg.norm(p[:2] - txy) < 0.018 and 0.085 <= p[2] <= 0.125:
                self._arrive_streak += 1
            else:
                self._arrive_streak = 0

            if self._arrive_streak >= 3:
                if self.phase == "swing_first":
                    self._enter("swing_second")
                    ev.append(f"reached {side} ({self.swings_done + 1}/{self.count}) -> swing_second")
                else:
                    self.swings_done += 1
                    if self.swings_done < self.count:
                        self._enter("swing_first")
                        ev.append(f"completed swing {self.swings_done}/{self.count} -> swing_first")
                    else:
                        self._enter("putdown")
                        ev.append(f"completed all {self.count} swings -> putdown")
            return ev

        if self.phase == "putdown":
            if fin >= 0.032:
                self._open_streak += 1
            if self._open_streak >= 3 and p[2] >= 0.125:
                # Re-localize button in case anything shifted slightly
                sc = detect_sx_scene(o.rgb, o.depth, o.extrinsic, None, o.q, np.concatenate([o.p, o.rpy]), o.finger)
                if sc["buttons"]:
                    self.btn_xy = np.asarray(sc["buttons"][0]["xy"], dtype=float).copy()
                self._enter("press_button")
                ev.append("putdown verified -> press_button")
            return ev

        if self.phase == "press_button":
            # If the button press plan finished and episode didn't terminate, forced_plan will retry automatically
            if self._phase_steps > 90:
                self._phase_steps = 0
                sc = detect_sx_scene(o.rgb, o.depth, o.extrinsic, None, o.q, np.concatenate([o.p, o.rpy]), o.finger)
                if sc["buttons"]:
                    self.btn_xy = np.asarray(sc["buttons"][0]["xy"], dtype=float).copy()
                ev.append(f"button retry {self._btn_attempts + 1} at {np.round(self.btn_xy, 3).tolist()}")
            return ev

        return ev

    def ledger(self) -> dict:
        return {
            "phase": self.phase,
            "color": self.color,
            "count": self.count,
            "swings_done": self.swings_done,
            "cube_xy": np.round(self.cube_xy, 4).tolist(),
            "btn_xy": np.round(self.btn_xy, 4).tolist(),
            "targets": {k: np.round(v, 4).tolist() for k, v in self.targets.items()},
            "retry": self.retry.summary(),
            "vlm": self.sheet.stats(),
        }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def build_plus(ctx):
    parsed = parse_sx_instruction(ctx.instruction)
    p0 = ctx.reset
    scene = detect_sx_scene(
        p0.get("rgb"), p0.get("depth"), p0.get("extrinsic"), p0.get("intrinsics"),
        p0.get("joints"), p0.get("eef"), p0.get("finger") if p0.get("finger") is not None else 0.04,
    )
    sheet = AnswerSheet(
        effort="high",
        max_calls=int(ctx.opts.get("max_model_calls", 4)),
        timeout=90,
        retries=0,
        cache_dir=Path(ctx.out) / "vlm_cache",
        log=ctx.log,
    )

    color = parsed["color"]
    matched = [c for c in scene["cubes"] if c["color"] == color]

    # Check perception margin for proactive effort="high" VLM verification
    low_margin = False
    margin_reasons = []
    if len(matched) != 1:
        low_margin = True
        margin_reasons.append(f"matched_{color}_cubes={len(matched)}")
    else:
        mc = matched[0]
        if mc["n_px"] < 25:
            low_margin = True
            margin_reasons.append(f"low_px={mc['n_px']}")
        for other in scene["cubes"]:
            if other["id"] != mc["id"] and np.linalg.norm(other["xy"] - mc["xy"]) < 0.050:
                low_margin = True
                margin_reasons.append("close_cube_pair")
                break
    if len(scene["targets"]) < 2:
        low_margin = True
        margin_reasons.append(f"targets={len(scene['targets'])}")
    if not scene["buttons"]:
        low_margin = True
        margin_reasons.append("no_button")

    target_cube = None
    if low_margin and scene["cubes"] and p0.get("rgb") is not None:
        ctx.log(f"  sx: low perception margin ({', '.join(margin_reasons)}); proactive effort=high VLM verify")
        hint = f"id {matched[0]['id']}" if len(matched) == 1 else None
        q = f"Which numbered object is the {color} cube to pick up?"
        ans = sheet.ask(q, scene["cubes"], p0["rgb"], hint=hint, n_answers=1, tag="init_cube")
        if ans.ok and ans.ids:
            by_id = {c["id"]: c for c in scene["cubes"]}
            if ans.ids[0] in by_id:
                target_cube = by_id[ans.ids[0]]

    if target_cube is None:
        if matched:
            target_cube = max(matched, key=lambda c: c["n_px"])
        elif scene["cubes"]:
            target_cube = scene["cubes"][0]
        else:
            # Fallback to plus_geo generic object detection
            fr = geo.Frame(
                rgb=p0.get("rgb"), depth=p0.get("depth"), extrinsic=p0.get("extrinsic"),
                K=p0.get("intrinsics"), q=p0.get("joints"), eef=p0.get("eef"),
                finger=p0.get("finger") if p0.get("finger") is not None else 0.04,
            )
            gsc = geo.detect(fr)
            cands = [o for o in gsc.objects if o.top >= 0.035 and o.area < 0.0040]
            if not cands:
                raise RuntimeError("SwingXtimes: no cube detected in initial frame")
            chosen = next((o for o in cands if o.colour.get("name") == color), cands[0])
            target_cube = {"id": chosen.id, "color": color, "xy": np.asarray(chosen.xy, dtype=float), "bbox": chosen.bbox}

    tlog = {k: np.round(v["xy"], 3).tolist() for k, v in scene["targets"].items()}
    ctx.log(
        f"  sx: parsed={parsed} cube={np.round(target_cube['xy'], 3).tolist()} "
        f"btn={np.round(scene['buttons'][0]['xy'], 3).tolist() if scene['buttons'] else None} "
        f"targets={tlog} vlm_calls={sheet.calls}"
    )
    return SwingXtimesField(ctx, parsed, scene, target_cube, sheet)
