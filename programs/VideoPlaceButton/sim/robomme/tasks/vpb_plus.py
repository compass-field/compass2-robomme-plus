"""COMPASS2 Tier 2 task field for VideoPlaceButton (geometry-first + explicit episode memory, frugal VLM).

Task structure:
- Conditioning video shows the robot picking a colored cube, placing it on a purple bullseye target,
  pressing a grey button (with closed empty fingers), then picking the cube and placing it on another
  purple target, and finally returning the cube to the table and retreating home.
- In harder episodes, after the robot returns home, two purple targets smoothly swap positions on
  the table while the robot waits.
- Instruction asks to place the {red|green|blue} cube on the target right {before|after} the button
  was pressed.

Method:
1. Offline video parsing (0 VLM calls when unambiguous):
   - Parse low-z visits from conditioning-video TCP & finger opening to identify the button press
     (empty closed fingers) and the placement right before / right after the press.
   - Detect all purple bullseye target slots at reset (and track slot vacancies in the post-return
     tail of the video to resolve any target swaps with exact transposition logic, falling back to
     constant-velocity tracking only if >2 slots vacate simultaneously).
   - Detect the target cube and non-target obstacles (other cubes + button) via geometry-first
     RGB-D (`plus_geo.detect` with `h_min=0.015, expected_area=0.0019`).
   - Run `evidence_check` self-checks; only invoke frugal `AnswerSheet` (effort="medium") if
     evidence checks detect ambiguity.
2. Staged task field execution (`VPBField`):
   - `pre_grasp`: channel-potential transit over obstacles to above the target cube.
   - `grasp`: frozen `pi0.5` executes contact grasping inside a tight `Workspace` W_k with
     non-target `Bump`s and RoboMME stage prompt `"pick up the <color> cube"`. Empty closes or
     stalls trigger `FailureCounter` retry + live re-localization, with a vertical contact fallback
     if `pi0.5` stalls repeatedly.
   - `lift` -> `transit` -> `putdown` -> `retreat`: channel-potential motions with continuous
     grasp-retention checks (drops automatically re-localize and re-grasp).
   - `PremiseMonitor` monitors cube position before grasp and re-localizes without VLM calls if
     the cube shifts.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from field import Bump, Stage, Workspace
from tasks import evidence_check as ec
from tasks import plus_geo
from tasks.answer_sheet import AnswerSheet
from tasks.plus_retry import FailureCounter
from tasks.premises import BROKEN, OK, UNKNOWN, Check, Premise, PremiseMonitor, Resolution
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="VideoPlaceButton",
    build_plus="tasks.vpb_plus:build_plus",
    robot="gripper",
    skill=None,
    opts={"max_model_calls": 2, "reserve_steps": 220},
)

CUBE_AREA = 0.0019          # m^2 (~4.3 x 4.3 cm footprint)
CUBE_H_MIN = 0.015          # m (excludes flat ~8 mm purple targets)
PRE_GRASP_Z = 0.13          # m
TRANSIT_Z = 0.165           # m
PUTDOWN_Z = 0.022           # m
RETREAT_Z = 0.175           # m
FINGER_HOLD_LO = 0.008      # m (empty closed is ~0.000)
FINGER_HOLD_HI = 0.032      # m (4 cm cube held is ~0.018-0.022; open is 0.040)
FINGER_OPEN = 0.034         # m


# ---------------------------------------------------------------------------------------------------------
# Geometry & video evidence helpers
# ---------------------------------------------------------------------------------------------------------
def parse_instruction(instruction: str) -> tuple[Optional[str], Optional[str]]:
    """Extract (cube_color, temporal_relation) from task instruction."""
    text = (instruction or "").lower()
    m_col = re.search(r"\b(red|green|blue|yellow|orange|purple|cyan)\s+cube\b", text)
    color = m_col.group(1) if m_col else None
    if "before" in text:
        rel = "before"
    elif "after" in text:
        rel = "after"
    else:
        rel = None
    return color, rel


def purple_mask(rgb: np.ndarray) -> np.ndarray:
    """Boolean mask of purple bullseye target pixels."""
    r = rgb[..., 0].astype(np.float32)
    g = rgb[..., 1].astype(np.float32)
    b = rgb[..., 2].astype(np.float32)
    return (b > 145) & (r > 115) & (g < 0.74 * b) & ((b - g) > 45) & ((r - g) > 25)


def detect_purple_slots(rgb: np.ndarray, depth: np.ndarray, extrinsic: np.ndarray, K=None) -> list[dict]:
    """Detect flat purple bullseye targets on the table, returning sorted slot dicts."""
    pm = purple_mask(rgb)
    mask = ndimage.binary_fill_holes(ndimage.binary_closing(pm, iterations=2))
    lab, n = ndimage.label(mask)
    world = plus_geo.backproject(depth, extrinsic, K)
    slots = []
    for i in range(1, n + 1):
        m = lab == i
        area_px = int(m.sum())
        if area_px < 20:
            continue
        pts = world[m]
        ok = np.all(np.isfinite(pts), axis=1) & (pts[:, 2] < 0.025) & (pts[:, 2] > -0.02)
        if int(ok.sum()) < 10:
            continue
        xy = np.median(pts[ok, :2], axis=0)
        vs, us = np.nonzero(m)
        slots.append({
            "xy": xy.astype(float),
            "uv": np.array([float(us.mean()), float(vs.mean())]),
            "bbox": [int(us.min()), int(vs.min()), int(us.max()), int(vs.max())],
            "area_px": area_px,
        })
    slots.sort(key=lambda s: (round(s["uv"][1] / 12.0), s["uv"][0]))
    for idx, s in enumerate(slots, start=1):
        s["id"] = idx
    return slots


def parse_demo_visits(eef: np.ndarray, fingers: np.ndarray) -> list[dict]:
    """Parse low-z visits in the conditioning video into pick / place / press events."""
    z = eef[:, 2]
    low = np.where(np.isfinite(z) & (z < 0.075))[0]
    if len(low) == 0:
        return []
    splits = np.where(np.diff(low) > 10)[0] + 1
    visits = []
    n = len(z)
    for grp in np.split(low, splits):
        if len(grp) < 3:
            continue
        t_min = int(grp[int(np.argmin(z[grp]))])
        f_start = float(np.nanmedian(fingers[max(0, int(grp[0]) - 3):int(grp[0]) + 2]))
        f_end = float(np.nanmedian(fingers[max(0, int(grp[-1]) - 2):min(n, int(grp[-1]) + 4)]))
        f_max = float(np.nanmax(fingers[grp]))
        f_min = float(np.nanmin(fingers[grp]))
        if f_max < 0.012:
            kind = "press"
        elif f_start > 0.030 and f_end < 0.030:
            kind = "pick"
        elif f_start < 0.030 and f_end > 0.030:
            kind = "place"
        else:
            kind = "other"
        visits.append({
            "t0": int(grp[0]),
            "t1": int(grp[-1]),
            "t_min": t_min,
            "xy": np.asarray(eef[t_min, :2], dtype=float),
            "z": float(z[t_min]),
            "kind": kind,
            "f_start": f_start,
            "f_end": f_end,
            "f_min": f_min,
            "f_max": f_max,
        })
    return visits


def _track_vacating_subset(rgb_seq, depth_seq, extrinsic, K, slot_xys, vac_indices):
    """Constant-velocity tracker restricted to vacating slots during one motion window."""
    m = len(vac_indices)
    init = [slot_xys[i].copy() for i in vac_indices]
    pos = [p.copy() for p in init]
    vel = [np.zeros(2, dtype=float) for _ in range(m)]
    static_xys = [slot_xys[i] for i in range(len(slot_xys)) if i not in vac_indices]
    for t in range(len(rgb_seq)):
        det = [s["xy"] for s in detect_purple_slots(rgb_seq[t], depth_seq[t], extrinsic, K)]
        # Exclude detections sitting on stationary slots
        moving_det = [d for d in det if all(np.linalg.norm(d - sx) > 0.025 for sx in static_xys)]
        preds = [pos[i] + vel[i] for i in range(m)]
        if moving_det:
            C = np.linalg.norm(np.array(preds)[:, None] - np.array(moving_det)[None], axis=2)
            ri, ci = linear_sum_assignment(C)
            matched = set()
            for r, c in zip(ri, ci):
                if C[r, c] < 0.05:
                    new_v = moving_det[c] - pos[r]
                    vel[r] = 0.6 * new_v + 0.4 * vel[r]
                    pos[r] = moving_det[c]
                    matched.add(r)
            for i in range(m):
                if i not in matched:
                    pos[i] = pos[i] + vel[i]
                    vel[i] *= 0.9
    # Match each final position to vacating slot indices
    C_end = np.linalg.norm(np.array(pos)[:, None] - np.array(init)[None], axis=2)
    ri, ci = linear_sum_assignment(C_end)
    mapping = {}
    ok = True
    for r, c in zip(ri, ci):
        mapping[vac_indices[r]] = vac_indices[c]
        if C_end[r, c] > 0.035:
            ok = False
    return mapping, ok


def resolve_target_swaps(rgb_vid, depth_vid, eef_vid, reset_rgb, extrinsic, K, slots, last_visit_t1):
    """Resolve any target swaps in the tail of the video after the robot finishes moving.

    Returns (slot_perm, swap_events, swap_ok) where slot_perm[old_idx] = new_idx.
    """
    n_slots = len(slots)
    perm = list(range(n_slots))
    if n_slots < 2 or len(rgb_vid) == 0:
        return perm, [], True
    # Start after the robot has returned above z=0.165 (past the last low-z visit)
    t_home = min(last_visit_t1 + 25, len(rgb_vid) - 1)
    for t in range(min(last_visit_t1 + 5, len(rgb_vid) - 1), len(rgb_vid)):
        if np.isfinite(eef_vid[t, 2]) and eef_vid[t, 2] > 0.165:
            t_home = min(t + 5, len(rgb_vid) - 1)
            break
    if t_home >= len(rgb_vid) - 5:
        return perm, [], True

    H, W = reset_rgb.shape[:2]
    uvs = [plus_geo.project(np.array([s["xy"][0], s["xy"][1], 0.002]), extrinsic, K) for s in slots]
    pm_ref = purple_mask(reset_rgb)
    base_counts = []
    for u, v in uvs:
        ui, vi = int(round(u)), int(round(v))
        patch = pm_ref[max(0, vi - 8):min(H, vi + 9), max(0, ui - 8):min(W, ui + 9)]
        base_counts.append(int(patch.sum()))

    n_tail = len(rgb_vid) - t_home
    vacant = np.zeros((n_tail, n_slots), dtype=bool)
    for dt in range(n_tail):
        pm = purple_mask(rgb_vid[t_home + dt])
        for i, (u, v) in enumerate(uvs):
            ui, vi = int(round(u)), int(round(v))
            patch = pm[max(0, vi - 8):min(H, vi + 9), max(0, ui - 8):min(W, ui + 9)]
            thr = max(5, int(0.25 * base_counts[i]))
            if int(patch.sum()) < thr:
                vacant[dt, i] = True

    any_vac = vacant.any(axis=1)
    idx_active = np.where(any_vac)[0]
    if len(idx_active) == 0:
        return perm, [], True

    # Group into contiguous motion windows (merging gaps <= 4 frames)
    splits = np.where(np.diff(idx_active) > 5)[0] + 1
    events = []
    all_ok = True
    slot_xys = [s["xy"] for s in slots]
    for grp in np.split(idx_active, splits):
        if len(grp) < 6:
            continue
        ta, tb = int(grp[0]), int(grp[-1])
        counts = vacant[ta:tb + 1].sum(axis=0)
        min_vac = min(10, max(5, (tb - ta + 1) // 3))
        vac_slots = [i for i in range(n_slots) if int(counts[i]) >= min_vac]
        if len(vac_slots) == 2:
            a, b = vac_slots
            # Compose transposition on current permutation
            for k in range(n_slots):
                if perm[k] == a:
                    perm[k] = b
                elif perm[k] == b:
                    perm[k] = a
            events.append({"t0": t_home + ta, "t1": t_home + tb, "swapped": [a, b], "method": "vacancy_pair"})
        elif len(vac_slots) > 2:
            t_s = max(0, t_home + ta - 2)
            t_e = min(len(rgb_vid), t_home + tb + 3)
            mapping, ok = _track_vacating_subset(
                rgb_vid[t_s:t_e], depth_vid[t_s:t_e], extrinsic, K, slot_xys, vac_slots
            )
            if not ok:
                all_ok = False
            for k in range(n_slots):
                if perm[k] in mapping:
                    perm[k] = mapping[perm[k]]
            events.append({"t0": t_home + ta, "t1": t_home + tb, "swapped": vac_slots,
                           "mapping": mapping, "method": "cv_subset", "ok": ok})
        elif len(vac_slots) == 1:
            # Single slot briefly occluded or noisy
            events.append({"t0": t_home + ta, "t1": t_home + tb, "swapped": vac_slots, "method": "ignored_single"})
    return perm, events, all_ok


def detect_cubes_and_obstacles(frame: plus_geo.Frame, want_color: Optional[str],
                               hint_xy: Optional[np.ndarray] = None):
    """Detect target cube and non-target obstacles (other cubes + button) via geometry-first RGB-D."""
    sc = plus_geo.detect(frame, h_min=CUBE_H_MIN, expected_area=CUBE_AREA)
    cubes = [o for o in sc.objects if o.top > 0.024 and o.area < 0.0038]
    others = [o for o in sc.objects if o not in cubes]  # e.g., button (area ~0.0055-0.0062)
    target = None
    if want_color:
        matches = [o for o in cubes if ec.same_colour(o.colour.get("name", ""), want_color)]
        if len(matches) == 1:
            target = matches[0]
        elif len(matches) > 1 and hint_xy is not None:
            target = min(matches, key=lambda o: float(np.linalg.norm(np.asarray(o.xy) - hint_xy)))
    if target is None and hint_xy is not None and cubes:
        nearest = min(cubes, key=lambda o: float(np.linalg.norm(np.asarray(o.xy) - hint_xy)))
        if float(np.linalg.norm(np.asarray(nearest.xy) - hint_xy)) < 0.045:
            target = nearest
    obstacles = [o for o in sc.objects if o is not target]
    return target, obstacles, sc


# ---------------------------------------------------------------------------------------------------------
# Premises
# ---------------------------------------------------------------------------------------------------------
class CubeStillThere(Premise):
    """Before grasping, verify the target cube has not shifted significantly."""

    name = "cube_still_there"
    cost = 0
    stale_after = None

    def __init__(self, field_ref):
        self.f = field_ref
        self._last_check_step = -10

    def check(self, obs, step: int) -> Check:
        if self.f.stage_name != "pre_grasp":
            return Check(OK)
        if step - self._last_check_step < 6:
            return Check(OK)
        self._last_check_step = step
        fr = plus_geo.frame_from_obs(obs, "front")
        target, _, _ = detect_cubes_and_obstacles(fr, self.f.color, hint_xy=self.f.cube_xy)
        if target is None:
            return Check(UNKNOWN, "cube occluded or not detected")
        d = float(np.linalg.norm(np.asarray(target.xy) - self.f.cube_xy))
        if d > 0.032:
            return Check(BROKEN, f"cube shifted by {d * 100:.1f} cm", {"xy": list(target.xy)})
        return Check(OK)

    def resolve(self, window) -> Optional[Resolution]:
        if not window.frames:
            return None
        _, obs = window.frames[-1]
        fr = plus_geo.frame_from_obs(obs, "front")
        target, _, _ = detect_cubes_and_obstacles(fr, self.f.color, hint_xy=self.f.cube_xy)
        if target is not None:
            return Resolution(True, list(target.xy), "evidence:redetect_cube")
        return None

    def best_guess(self, window) -> Optional[Resolution]:
        return Resolution(True, self.f.cube_xy.tolist(), "best_guess:keep_cube")


# ---------------------------------------------------------------------------------------------------------
# Task Field
# ---------------------------------------------------------------------------------------------------------
def _interp_line(p0: np.ndarray, p1: np.ndarray, step: float = 0.010) -> list[np.ndarray]:
    p0, p1 = np.asarray(p0, dtype=float), np.asarray(p1, dtype=float)
    d = float(np.linalg.norm(p1 - p0))
    n = max(1, int(np.ceil(d / step)))
    return [p0 + (p1 - p0) * (k / n) for k in range(1, n + 1)]


class VPBField:
    """Staged COMPASS2 task field for VideoPlaceButton."""

    STAGES = ("pre_grasp", "grasp", "lift", "transit", "putdown", "retreat")

    def __init__(self, ctx, color: str, relation: str, cube_xy, target_xy, obstacles: list,
                 evidence_meta: dict, sheet: Optional[AnswerSheet] = None):
        self.ctx = ctx
        self.log = ctx.log
        self.color = color or "red"
        self.relation = relation or "after"
        self.cube_xy = np.asarray(cube_xy, dtype=float)[:2]
        self.target_xy = np.asarray(target_xy, dtype=float)[:2]
        self.obstacles = list(obstacles)
        self.evidence_meta = dict(evidence_meta)
        self.sheet = sheet

        self.k = 0
        self._changed = True
        self._stage_step = 0
        self._hold_ok_steps = 0
        self._empty_close_steps = 0
        self._drop_steps = 0
        self._open_steps = 0
        self._grasp_mode = "policy"  # "policy" -> "contact_fallback" after stall/retries
        self._putdown_done = False

        self.retry = FailureCounter(reperceive_after=2, give_up_after=6, log=ctx.log)
        self.monitor = PremiseMonitor(
            [CubeStillThere(self)],
            step_limit=ctx.step_limit,
            reserve=int(ctx.opts.get("reserve_steps", 220)),
            quiet=6,
            quiet_max=30,
            max_rebuilds=0,
            on_resolved=self._on_resolved,
            log=ctx.log,
            trace=ctx.trace,
        )
        self._stages = self._build_stages()

    @property
    def stage_name(self) -> str:
        return self.STAGES[min(self.k, len(self.STAGES) - 1)]

    def _make_bumps(self, exclude_xy: Optional[np.ndarray] = None) -> list[Bump]:
        bumps = []
        for idx, ob in enumerate(self.obstacles):
            xy = np.asarray(ob["xy"], dtype=float)[:2]
            if exclude_xy is not None and float(np.linalg.norm(xy - exclude_xy[:2])) < 0.025:
                continue
            is_button = ob.get("area", 0.0) > 0.0038
            rad = 0.052 if is_button else 0.032
            top = float(ob.get("top", 0.04))
            centre = np.array([xy[0], xy[1], 0.5 * top])
            half = np.array([rad, rad, max(0.035, top + 0.015)])
            bumps.append(Bump(f"obs_{idx}", centre, half, weight=1.0))
        return bumps

    def _build_stages(self) -> list[Stage]:
        cx, cy = float(self.cube_xy[0]), float(self.cube_xy[1])
        tx, ty = float(self.target_xy[0]), float(self.target_xy[1])
        grasp_prompt = f"pick up the {self.color} cube"
        place_prompt = f"place the {self.color} cube on the target"
        bumps_grasp = self._make_bumps(exclude_xy=self.cube_xy)
        bumps_all = self._make_bumps()

        g_pre = np.array([cx, cy, PRE_GRASP_Z])
        g_grasp = np.array([cx, cy, 0.020])
        g_lift = np.array([cx, cy, TRANSIT_Z])
        g_trans = np.array([tx, ty, TRANSIT_Z])
        g_put = np.array([tx, ty, PUTDOWN_Z])
        g_ret = np.array([tx, ty, RETREAT_Z])

        return [
            # 0: pre_grasp (channel-potential transit to above cube)
            Stage("pre_grasp", g_pre, [0.015, 0.015, 0.02],
                  Workspace(g_pre, 0.015, PRE_GRASP_Z + 0.02), bumps_grasp,
                  prompt=grasp_prompt, gripper=1.0, transit_z=TRANSIT_Z),
            # 1: grasp (frozen pi0.5 executes contact grasping in tight W_k with non-target bumps)
            Stage("grasp", g_grasp, [0.02, 0.02, 0.02],
                  Workspace(g_grasp, 0.055, 0.16, guard=0.55), bumps_grasp,
                  prompt=grasp_prompt, gripper=1.0, transit_z=TRANSIT_Z),
            # 2: lift (channel-potential vertical lift with closed gripper)
            Stage("lift", g_lift, [0.02, 0.02, 0.02],
                  Workspace(g_lift, 0.01, 0.01), bumps_all,
                  prompt=place_prompt, gripper=-1.0, transit_z=TRANSIT_Z),
            # 3: transit (channel-potential horizontal transit over obstacles)
            Stage("transit", g_trans, [0.015, 0.015, 0.02],
                  Workspace(g_trans, 0.01, 0.01), bumps_all,
                  prompt=place_prompt, gripper=-1.0, transit_z=TRANSIT_Z),
            # 4: putdown (channel-potential descent & release)
            Stage("putdown", g_put, [0.015, 0.015, 0.02],
                  Workspace(g_put, 0.01, 0.01), bumps_all,
                  prompt=place_prompt, gripper=-1.0, transit_z=TRANSIT_Z),
            # 5: retreat (channel-potential vertical retreat)
            Stage("retreat", g_ret, [0.02, 0.02, 0.02],
                  Workspace(g_ret, 0.01, 0.01), bumps_all,
                  prompt=place_prompt, gripper=1.0, transit_z=RETREAT_Z),
        ]

    def _on_resolved(self, name: str, r: Resolution):
        if name == "cube_still_there" and r.value is not None:
            self.cube_xy = np.asarray(r.value, dtype=float)[:2]
            self._stages = self._build_stages()
            self._changed = True
            self.log(f"  vpb: cube re-localized to {np.round(self.cube_xy, 3).tolist()} ({r.how})")

    def _redetect_cube(self, obs) -> bool:
        fr = plus_geo.frame_from_obs(obs, "front")
        target, obstacles, _ = detect_cubes_and_obstacles(fr, self.color, hint_xy=self.cube_xy)
        if target is not None:
            self.cube_xy = np.asarray(target.xy, dtype=float)[:2]
            self.obstacles = [{"xy": list(o.xy), "top": float(o.top), "area": float(o.area)} for o in obstacles]
            self._stages = self._build_stages()
            return True
        return False

    def _set_stage(self, new_k: int):
        self.k = new_k
        self._changed = True
        self._stage_step = 0
        self._hold_ok_steps = 0
        self._empty_close_steps = 0
        self._drop_steps = 0
        self._open_steps = 0
        if self.stage_name == "putdown":
            self._putdown_done = False

    # ---- runtime interface
    def stage(self) -> Stage:
        return self._stages[min(self.k, len(self._stages) - 1)]

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def gripper(self, o, cmd: float) -> float:
        st = self.stage_name
        if st in ("pre_grasp", "retreat"):
            return 1.0
        if st in ("lift", "transit"):
            return -1.0
        return cmd

    def forced_plan(self, o):
        st = self.stage_name
        p = np.asarray(o.p, dtype=float)

        if st == "pre_grasp":
            goal = np.array([self.cube_xy[0], self.cube_xy[1], PRE_GRASP_Z])
            pts = []
            if p[2] < TRANSIT_Z - 0.02 and float(np.linalg.norm(p[:2] - goal[:2])) > 0.04:
                p_up = np.array([p[0], p[1], TRANSIT_Z])
                pts.extend(_interp_line(p, p_up, 0.012))
                p_over = np.array([goal[0], goal[1], TRANSIT_Z])
                pts.extend(_interp_line(p_up, p_over, 0.012))
                pts.extend(_interp_line(p_over, goal, 0.010))
            else:
                pts.extend(_interp_line(p, goal, 0.011))
            pts = pts[:16]
            return {"name": "pre_grasp transit", "points": pts, "grippers": [1.0] * len(pts)}

        if st == "grasp" and self._grasp_mode == "contact_fallback":
            # Deterministic vertical descend + close when pi0.5 stalls or misses repeatedly
            cx, cy = float(self.cube_xy[0]), float(self.cube_xy[1])
            p_over = np.array([cx, cy, max(p[2], 0.11)])
            p_down = np.array([cx, cy, 0.019])
            pts = []
            grippers = []
            if float(np.linalg.norm(p[:2] - self.cube_xy)) > 0.012 or p[2] < 0.09:
                seg = _interp_line(p, p_over, 0.010)
                pts.extend(seg)
                grippers.extend([1.0] * len(seg))
                p_cur = p_over
            else:
                p_cur = p
            seg_d = _interp_line(p_cur, p_down, 0.008)
            pts.extend(seg_d)
            grippers.extend([1.0] * len(seg_d))
            # Hold at bottom and close gripper
            for _ in range(14):
                pts.append(p_down.copy())
                grippers.append(-1.0)
            self._grasp_mode = "policy"  # return to normal check after this attempt
            return {"name": "contact: top-down cube grasp", "points": pts, "grippers": grippers}

        if st == "lift":
            goal = np.array([p[0], p[1], TRANSIT_Z])
            pts = _interp_line(p, goal, 0.010)[:16]
            return {"name": "lift cube", "points": pts, "grippers": [-1.0] * len(pts)}

        if st == "transit":
            goal = np.array([self.target_xy[0], self.target_xy[1], TRANSIT_Z])
            pts = _interp_line(p, goal, 0.012)[:16]
            return {"name": "transit to target", "points": pts, "grippers": [-1.0] * len(pts)}

        if st == "putdown":
            tx, ty = float(self.target_xy[0]), float(self.target_xy[1])
            p_down = np.array([tx, ty, PUTDOWN_Z])
            pts, grippers = [], []
            if float(np.linalg.norm(p - p_down)) > 0.012 and not self._putdown_done:
                seg = _interp_line(p, p_down, 0.009)
                pts.extend(seg)
                grippers.extend([-1.0] * len(seg))
            for _ in range(4):
                pts.append(p_down.copy())
                grippers.append(-1.0)
            for _ in range(12):
                pts.append(p_down.copy())
                grippers.append(1.0)
            self._putdown_done = True
            return {"name": "putdown and release cube", "points": pts, "grippers": grippers}

        if st == "retreat":
            tx, ty = float(self.target_xy[0]), float(self.target_xy[1])
            goal = np.array([tx, ty, RETREAT_Z])
            if float(np.linalg.norm(p - goal)) > 0.015:
                pts = _interp_line(p, goal, 0.010)[:16]
            else:
                pts = [goal.copy()] * 10
            return {"name": "retreat above target", "points": pts, "grippers": [1.0] * len(pts)}

        return None

    def update(self, o) -> list[str]:
        ev = []
        self._stage_step += 1
        self.monitor.update(o, o.step)
        st = self.stage_name
        p = np.asarray(o.p, dtype=float)
        f = float(o.finger)

        if st == "pre_grasp":
            xy_d = float(np.linalg.norm(p[:2] - self.cube_xy))
            if xy_d < 0.018 and abs(p[2] - PRE_GRASP_Z) < 0.025 and not self.monitor.hold:
                self._set_stage(1)
                ev.append(f"pre_grasp done -> grasp ({self.color} cube)")

        elif st == "grasp":
            holding = (FINGER_HOLD_LO < f < FINGER_HOLD_HI)
            if holding:
                self._hold_ok_steps += 1
                self._empty_close_steps = 0
            else:
                self._hold_ok_steps = 0
                if f <= FINGER_HOLD_LO:
                    self._empty_close_steps += 1
                else:
                    self._empty_close_steps = 0

            if self._hold_ok_steps >= 4:
                self.retry.success("cube")
                self._set_stage(2)
                ev.append(f"grasp confirmed (finger={f:.4f}) -> lift")
            elif self._empty_close_steps >= 6:
                act = self.retry.fail("cube", approach=self._grasp_mode, why=f"empty close f={f:.4f}")
                self._redetect_cube(o)
                if self.retry.count("cube") >= 2:
                    self._grasp_mode = "contact_fallback"
                self._set_stage(0)
                ev.append(f"missed grasp (empty close) -> retry pre_grasp ({act})")
            elif self._stage_step >= 90:
                act = self.retry.fail("cube", approach=self._grasp_mode, why="grasp stall timeout")
                self._redetect_cube(o)
                self._grasp_mode = "contact_fallback"
                self._set_stage(0)
                ev.append(f"grasp timeout -> contact_fallback via pre_grasp ({act})")

        elif st == "lift":
            if p[2] > 0.06 and not (FINGER_HOLD_LO < f < FINGER_HOLD_HI):
                self._drop_steps += 1
            else:
                self._drop_steps = 0
            if self._drop_steps >= 4:
                self.retry.fail("cube", approach="lift", why=f"dropped during lift f={f:.4f}")
                self._redetect_cube(o)
                self._grasp_mode = "contact_fallback"
                self._set_stage(0)
                ev.append(f"cube dropped during lift -> re-grasp")
            elif p[2] >= TRANSIT_Z - 0.015:
                self._set_stage(3)
                ev.append(f"lift done (z={p[2]:.3f}) -> transit")

        elif st == "transit":
            if not (FINGER_HOLD_LO < f < FINGER_HOLD_HI):
                self._drop_steps += 1
            else:
                self._drop_steps = 0
            if self._drop_steps >= 4:
                self.retry.fail("cube", approach="transit", why=f"dropped during transit f={f:.4f}")
                self._redetect_cube(o)
                self._grasp_mode = "contact_fallback"
                self._set_stage(0)
                ev.append(f"cube dropped during transit -> re-grasp")
            elif float(np.linalg.norm(p[:2] - self.target_xy)) < 0.014:
                self._set_stage(4)
                ev.append(f"transit done -> putdown")

        elif st == "putdown":
            if self._putdown_done and f >= FINGER_OPEN:
                self._open_steps += 1
            else:
                self._open_steps = 0
            if self._open_steps >= 3:
                self._set_stage(5)
                ev.append(f"putdown released (f={f:.4f}) -> retreat")

        return ev

    def ledger(self) -> dict:
        return {
            "stage": self.stage_name,
            "color": self.color,
            "relation": self.relation,
            "cube_xy": np.round(self.cube_xy, 4).tolist(),
            "target_xy": np.round(self.target_xy, 4).tolist(),
            "evidence": self.evidence_meta,
            "retry": self.retry.summary(),
            "vlm": self.sheet.stats() if self.sheet is not None else {"calls": 0},
            "premises": self.monitor.ledger(),
        }


# ---------------------------------------------------------------------------------------------------------
# Entry point: build_plus(ctx)
# ---------------------------------------------------------------------------------------------------------
def build_plus(ctx) -> VPBField:
    """Build the VideoPlaceButton task field from conditioning video and reset observation."""
    color, relation = parse_instruction(ctx.instruction)
    demo = np.load(ctx.dump / "demo.npz")
    n_vid = int(ctx.video_len)
    rgb_vid = demo["rgb"][:n_vid]
    depth_vid = demo["depth"][:n_vid]
    eef_vid = demo["eef"][:n_vid]
    fingers_vid = demo["gripper"][:n_vid, 0]

    reset_rgb = ctx.reset["rgb"]
    reset_depth = ctx.reset["depth"]
    extrinsic = np.asarray(ctx.reset["extrinsic"], dtype=float)
    K = ctx.reset.get("intrinsics")

    # 1. Parse conditioning video visits
    visits = parse_demo_visits(eef_vid, fingers_vid)
    press_indices = [i for i, v in enumerate(visits) if v["kind"] == "press"]
    places = [(i, v) for i, v in enumerate(visits) if v["kind"] == "place"]

    orig_visit = None
    if len(press_indices) == 1:
        pi = press_indices[0]
        if relation == "before":
            bef = [v for i, v in places if i < pi]
            if bef:
                orig_visit = bef[-1]
        elif relation == "after":
            aft = [v for i, v in places if i > pi]
            if aft:
                orig_visit = aft[0]

    # 2. Detect purple target slots at reset
    slots = detect_purple_slots(reset_rgb, reset_depth, extrinsic, K)
    idx0 = None
    orig_dist = 999.0
    if orig_visit is not None and slots:
        dists = [float(np.linalg.norm(orig_visit["xy"] - s["xy"])) for s in slots]
        idx0 = int(np.argmin(dists))
        orig_dist = dists[idx0]

    # 3. Resolve any post-return target swaps
    last_t1 = visits[-1]["t1"] if visits else max(0, n_vid - 180)
    slot_perm, swap_events, swap_ok = resolve_target_swaps(
        rgb_vid, depth_vid, eef_vid, reset_rgb, extrinsic, K, slots, last_t1
    )
    idx_final = slot_perm[idx0] if (idx0 is not None and idx0 < len(slot_perm)) else None
    target_xy = slots[idx_final]["xy"] if idx_final is not None else None

    # 4. Detect target cube & obstacles at reset
    last_place_xy = places[-1][1]["xy"] if places else None
    reset_frame = plus_geo.Frame(
        rgb=reset_rgb, depth=reset_depth, extrinsic=extrinsic, K=K,
        q=ctx.reset.get("joints"), eef=ctx.reset.get("eef"),
        finger=ctx.reset.get("finger") if ctx.reset.get("finger") is not None else 0.04,
        cam="front", step=0,
    )
    target_cube, obstacles_geo, _ = detect_cubes_and_obstacles(reset_frame, color, hint_xy=last_place_xy)

    # 5. Evidence self-checks -> frugal AnswerSheet VLM fallback ONLY when uncertain
    ev_ok, ev_reasons = ec.all_ok(
        ec.count_plausible(len(press_indices), expected=1, what="button presses"),
        (orig_visit is not None, [] if orig_visit is not None else ["no placement found relative to button press"]),
        ec.count_plausible(len(slots), lo=2, hi=8, what="purple target slots"),
        (orig_dist < 0.045, [] if orig_dist < 0.045 else [f"placement-to-slot distance {orig_dist:.3f}m too large"]),
        (swap_ok, [] if swap_ok else ["target swap tracking uncertain"]),
        (target_cube is not None, [] if target_cube is not None else [f"target {color} cube not detected"]),
    )

    sheet = AnswerSheet(max_calls=int(ctx.opts.get("max_model_calls", 2)), effort="medium",
                        cache_dir=ctx.out / "answer_cache", log=ctx.log)
    vlm_used = False
    if not ev_ok:
        ctx.log(f"vpb: evidence check uncertain ({'; '.join(ev_reasons)}); invoking frugal AnswerSheet")
        if (target_xy is None or not swap_ok or orig_dist >= 0.045) and slots:
            cands = [{"id": s["id"], "bbox": s["bbox"], "xy": np.round(s["xy"], 3).tolist()} for s in slots]
            keys = []
            if orig_visit is not None:
                keys.append((f"placement right {relation} button press", rgb_vid[orig_visit["t_min"]]))
            if press_indices:
                keys.append(("button press", rgb_vid[visits[press_indices[0]]["t_min"]]))
            q = (f"Which numbered purple target is the target where the cube was placed right {relation} "
                 f"the button was pressed (accounting for any target swaps at the end of the video)?")
            hint = f"geometry suggests candidate {slots[idx_final]['id']}" if idx_final is not None else None
            ans = sheet.ask(q, cands, reset_rgb, keys=keys, hint=hint, n_answers=1, tag="vpb_target")
            vlm_used = True
            if ans.ok and ans.ids:
                by_id = {s["id"]: s for s in slots}
                if ans.ids[0] in by_id:
                    target_xy = by_id[ans.ids[0]]["xy"]

    if target_xy is None:
        if orig_visit is not None:
            target_xy = orig_visit["xy"]
        elif slots:
            target_xy = slots[0]["xy"]
        else:
            raise RuntimeError("vpb: could not determine target placement position")

    if target_cube is not None:
        cube_xy = np.asarray(target_cube.xy, dtype=float)[:2]
    elif last_place_xy is not None:
        cube_xy = np.asarray(last_place_xy, dtype=float)[:2]
    else:
        raise RuntimeError(f"vpb: could not localize {color} cube")

    obstacles = [{"xy": list(o.xy), "top": float(o.top), "area": float(o.area)} for o in obstacles_geo]
    meta = {
        "ev_ok": ev_ok,
        "ev_reasons": ev_reasons,
        "vlm_used": vlm_used,
        "n_visits": len(visits),
        "n_slots": len(slots),
        "idx0": idx0,
        "idx_final": idx_final,
        "orig_dist_m": round(orig_dist, 4),
        "swap_events": swap_events,
    }
    ctx.log(
        f"vpb: built field color={color} rel={relation} cube={np.round(cube_xy, 3).tolist()} "
        f"target={np.round(target_xy, 3).tolist()} slots={len(slots)} swaps={len(swap_events)} "
        f"ev_ok={ev_ok} vlm_calls={sheet.calls}"
    )
    return VPBField(ctx, color=color, relation=relation, cube_xy=cube_xy, target_xy=target_xy,
                    obstacles=obstacles, evidence_meta=meta, sheet=sheet)
