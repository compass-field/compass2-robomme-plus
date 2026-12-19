"""Tier 3 (v4-high) Compass2 task field for RoboMME VideoPlaceButton.

Task structure:
- Conditioning video: the robot picks up a colored cube, places it on purple bullseye target(s),
  presses a grey/white button (closed gripper), and places the cube on another target before
  returning the cube to the table. In hard episodes, two purple target pads smoothly slide and
  swap positions after the robot returns home.
- Execution: pick up the specified colored cube (red/green/blue) and place it on the target pad
  visited right before or right after the button was pressed (following any pad swaps).

Architecture:
1. Geometry + color-separated RGB-D perception (cubes separated by channel so touching cubes
   never merge; concentric purple bullseye pads merged via morphological closing + hole fill;
   button detected via geometry + achromaticity).
2. Dual-method pad-swap tracking: slot-vacancy interval detector (excluding robot-occluded
   patches) cross-checked with a Hungarian frame-to-frame tracker.
3. Proactive effort="high" VLM verification (AnswerSheet) when video evidence has ambiguity,
   non-pairwise swaps, missing events, or repeated execution failures, with fast safe geometric
   fallback when the broker is unreachable.
4. Closed-loop 5-stage field (approach_cube -> grasp_cube -> lift_and_transit -> place_cube ->
   retreat) with wrist-camera XY refinement, non-target bumps, finger-width grasp/drop monitoring,
   and structured FailureCounter recovery.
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
    name="VideoPlaceButton",
    build_plus="tasks.vpb_plus:build_plus",
    robot="gripper",
    skill=None,
    opts={"max_model_calls": 4},
)


# --------------------------------------------------------------------------- goal parsing
def parse_goal(instruction: str) -> tuple[str, str]:
    """Return (cube_color, relation) where relation in {'before', 'after'}."""
    low = (instruction or "").lower()
    m = re.search(r"\b(red|green|blue)\s+cube\b", low)
    if m:
        color = m.group(1)
    else:
        color = next((c for c in ("red", "green", "blue") if c in low), "red")
    if "before" in low:
        rel = "before"
    elif "after" in low:
        rel = "after"
    else:
        rel = "after"
    return color, rel


# --------------------------------------------------------------------------- perception
def _table_z(world: np.ndarray, valid: np.ndarray) -> float:
    pts = world[valid & (world[..., 2] > -0.05) & (world[..., 2] < 0.05), 2]
    if len(pts) < 100:
        return 0.0
    hist, edges = np.histogram(pts, bins=np.arange(-0.05, 0.0501, 0.002))
    k = int(np.argmax(hist))
    return float(0.5 * (edges[k] + edges[k + 1]))


def detect_pads(rgb, depth, ext, K=None, q=None, eef=None, finger=0.04) -> list[dict]:
    """Detect purple-and-white bullseye target pads. Returns sorted list of pad dicts."""
    K = plus_geo.K_DEFAULT if K is None else np.asarray(K, dtype=float)
    world = plus_geo.backproject(depth, ext, K)
    fin = np.all(np.isfinite(world), axis=-1)
    inside = (
        fin
        & (world[..., 0] > -0.44)
        & (world[..., 0] < 0.40)
        & (world[..., 1] > -0.45)
        & (world[..., 1] < 0.45)
    )
    if q is not None and len(np.asarray(q).ravel()) >= 7:
        rmask = plus_geo.robot_mask(world, np.asarray(q).ravel()[:7], eef, finger, 0.015)
        valid = inside & ~rmask
    else:
        valid = inside
    z0 = _table_z(world, valid)
    h = world[..., 2] - z0

    r = rgb[..., 0].astype(np.int16)
    g = rgb[..., 1].astype(np.int16)
    b = rgb[..., 2].astype(np.int16)
    purple = (r > 105) & (b > 135) & ((b - g) > 35) & ((r - g) > 18)
    white_ring = (r > 175) & (g > 175) & (b > 175)
    # Bullseye pads are flat 8mm discs with purple + white concentric rings; using both rings at pad
    # height keeps partially occluded pads intact without binary_closing (which could bridge adjacent pads).
    mask = (purple | white_ring) & valid & (h > 0.0025) & (h < 0.020)
    mask = ndimage.binary_fill_holes(mask)
    lab, n = ndimage.label(mask)
    pads = []

    def _add_pad(sub_mask):
        if int((sub_mask & purple).sum()) < 25:
            return
        pts = world[sub_mask & fin, :2]
        if len(pts) < 35:
            return
        xy = np.median(pts, axis=0)
        vs, us = np.nonzero(sub_mask)
        pads.append({
            "xy": np.array([float(xy[0]), float(xy[1])], dtype=float),
            "pixel": [float(us.mean()), float(vs.mean())],
            "bbox": [int(us.min()), int(vs.min()), int(us.max()), int(vs.max())],
            "n_px": int(sub_mask.sum()),
        })

    for i in range(1, n + 1):
        m = lab == i
        if int(m.sum()) < 60 or int((m & purple).sum()) < 25:
            continue
        pts = world[m & fin, :2]
        if len(pts) < 35:
            continue
        # Guard against two literally touching pads (single pad diameter is ~0.082 m)
        cen = pts.mean(0)
        cov = np.cov((pts - cen).T) + np.eye(2) * 1e-9
        _, evec = np.linalg.eigh(cov)
        proj = (pts - cen) @ evec[:, 1]
        span = float(proj.max() - proj.min())
        if span > 0.115:
            k = max(2, min(4, int(round(span / 0.082))))
            qs = np.linspace(proj.min(), proj.max(), k + 1)
            ys_all, xs_all = np.nonzero(m & fin)
            for j in range(k):
                lo, hi = qs[j], qs[j + 1] + (1e-6 if j == k - 1 else 0.0)
                sel = (proj >= lo) & (proj < hi)
                if int(sel.sum()) >= 35:
                    sm = np.zeros_like(m)
                    sm[ys_all[sel], xs_all[sel]] = True
                    _add_pad(sm)
        else:
            _add_pad(m)

    # Fallback: geometry-only via plus_geo if fewer than 2 pads found
    if len(pads) < 2:
        fr = plus_geo.Frame(rgb=rgb, depth=depth, extrinsic=ext, K=K, q=q, eef=eef, finger=finger)
        sc = plus_geo.detect(fr, white_balance=True)
        pads = []
        for o in sc.objects:
            if (o.colour.get("name") == "purple") or (0.004 <= o.top <= 0.018 and 0.0025 <= o.area <= 0.0085):
                pads.append({
                    "xy": np.array(o.xy, dtype=float),
                    "pixel": list(o.pixel),
                    "bbox": list(o.bbox),
                    "n_px": int(o.n_pixels),
                })

    pads.sort(key=lambda d: (round(float(d["xy"][0]), 2), round(float(d["xy"][1]), 2)))
    for idx, d in enumerate(pads, start=1):
        d["id"] = idx
    return pads


def detect_cubes(rgb, depth, ext, K=None, q=None, eef=None, finger=0.04) -> dict[str, np.ndarray]:
    """Detect red/green/blue cubes separately by color + height so touching cubes never merge."""
    K = plus_geo.K_DEFAULT if K is None else np.asarray(K, dtype=float)
    world = plus_geo.backproject(depth, ext, K)
    fin = np.all(np.isfinite(world), axis=-1)
    inside = (
        fin
        & (world[..., 0] > -0.44)
        & (world[..., 0] < 0.40)
        & (world[..., 1] > -0.45)
        & (world[..., 1] < 0.45)
    )
    if q is not None and len(np.asarray(q).ravel()) >= 7:
        rmask = plus_geo.robot_mask(world, np.asarray(q).ravel()[:7], eef, finger, 0.015)
        valid = inside & ~rmask
    else:
        valid = inside
    z0 = _table_z(world, valid)
    h = world[..., 2] - z0

    r = rgb[..., 0].astype(np.int16)
    g = rgb[..., 1].astype(np.int16)
    b = rgb[..., 2].astype(np.int16)
    masks = {
        "red": (r > 110) & ((r - g) > 55) & ((r - b) > 55),
        "green": (g > 110) & ((g - r) > 55) & ((g - b) > 55),
        "blue": (b > 110) & ((b - r) > 55) & ((b - g) > 55),
    }
    out: dict[str, np.ndarray] = {}
    for name, cm in masks.items():
        m = cm & valid & (h > 0.014) & (h < 0.075)
        lab, n = ndimage.label(m)
        best_sz, best_xy = 0, None
        for i in range(1, n + 1):
            ci = lab == i
            sz = int(ci.sum())
            if sz > best_sz and sz >= 12:
                pts = world[ci]
                top = float(np.quantile(pts[:, 2] - z0, 0.95))
                if top > 0.025:
                    top_m = ci & (h > top - 0.008)
                    use = world[top_m, :2] if int(top_m.sum()) >= 6 else pts[:, :2]
                    best_sz = sz
                    best_xy = np.median(use, axis=0)
        if best_xy is not None:
            out[name] = np.array([float(best_xy[0]), float(best_xy[1])], dtype=float)
    return out


def detect_cube_wrist(o, color: str, prior_xy: np.ndarray, radius: float = 0.065) -> np.ndarray | None:
    """Refine target cube XY using wrist RGB-D when hovering directly above it."""
    if o.wrist is None or o.wrist_depth is None or o.wrist_extrinsic is None:
        return None
    try:
        K = o.wrist_K if o.wrist_K is not None else plus_geo.K_DEFAULT
        world = plus_geo.backproject(o.wrist_depth, o.wrist_extrinsic, K)
        fin = np.all(np.isfinite(world), axis=-1)
        r = o.wrist[..., 0].astype(np.int16)
        g = o.wrist[..., 1].astype(np.int16)
        b = o.wrist[..., 2].astype(np.int16)
        if color == "red":
            cm = (r > 110) & ((r - g) > 55) & ((r - b) > 55)
        elif color == "green":
            cm = (g > 110) & ((g - r) > 55) & ((g - b) > 55)
        else:
            cm = (b > 110) & ((b - r) > 55) & ((b - g) > 55)
        dx = world[..., 0] - prior_xy[0]
        dy = world[..., 1] - prior_xy[1]
        near = (dx * dx + dy * dy) < (radius * radius)
        m = cm & fin & near & (world[..., 2] > 0.020) & (world[..., 2] < 0.065)
        if int(m.sum()) < 25:
            return None
        pts = world[m]
        top = float(np.quantile(pts[:, 2], 0.92))
        top_m = m & (world[..., 2] > top - 0.008)
        use = world[top_m, :2] if int(top_m.sum()) >= 15 else pts[:, :2]
        xy = np.median(use, axis=0)
        if np.linalg.norm(xy - prior_xy) > radius:
            return None
        return np.array([float(xy[0]), float(xy[1])], dtype=float)
    except Exception:  # noqa: BLE001
        return None


def detect_button(rgb, depth, ext, K=None, q=None, eef=None, finger=0.04) -> np.ndarray | None:
    """Detect grey/white button (top ~0.033m, achromatic, footprint ~50-65 cm^2)."""
    K = plus_geo.K_DEFAULT if K is None else np.asarray(K, dtype=float)
    fr = plus_geo.Frame(rgb=rgb, depth=depth, extrinsic=ext, K=K, q=q, eef=eef, finger=finger)
    sc = plus_geo.detect(fr)
    btns = [
        o for o in sc.objects
        if o.colour.get("achromatic") and 0.022 <= o.top <= 0.052 and o.area >= 0.0032
    ]
    if btns:
        btns.sort(key=lambda o: abs(o.area - 0.0058))
        return np.array(btns[0].xy, dtype=float)
    return None


# --------------------------------------------------------------------------- video analysis
def _extract_demo_events(eef: np.ndarray, fingers: np.ndarray, pads0: list[dict], btn_xy: np.ndarray | None):
    """Extract target pad placements and button press from conditioning video kinematics."""
    n = len(eef)
    z = eef[:, 2]
    in_dip = False
    t0 = 0
    visits: list[tuple[int, int]] = []  # (pad_0based_idx, tmin)
    btn_presses: list[int] = []
    last_rel_t = 0

    for t in range(n):
        if z[t] < 0.095 and not in_dip:
            in_dip = True
            t0 = t
        elif (z[t] >= 0.095 or t == n - 1) and in_dip:
            in_dip = False
            t1 = t
            tmin = t0 + int(np.argmin(z[t0:t1 + 1]))
            fb = float(np.median(fingers[max(0, t0 - 5):t0 + 1]))
            fa = float(np.median(fingers[t1:min(n, t1 + 6)]))
            xy = eef[tmin, :2]
            d_btn = float(np.linalg.norm(xy - btn_xy)) if btn_xy is not None else 9.9
            d_pads = [(float(np.linalg.norm(xy - p["xy"])), i) for i, p in enumerate(pads0)]
            min_d, min_i = min(d_pads) if d_pads else (9.9, -1)

            if (fb < 0.012 and fa < 0.012) or d_btn < 0.045:
                btn_presses.append(tmin)
            elif fb < 0.030 and fa > 0.030:
                last_rel_t = t1
                if min_d < 0.055:
                    visits.append((min_i, tmin))

    btn_t = btn_presses[0] if btn_presses else None
    return visits, btn_t, btn_presses, last_rel_t


def _detect_swaps_by_vacancy(
    rgbs: np.ndarray,
    depths: np.ndarray,
    ext0: np.ndarray,
    qs: np.ndarray,
    eefs: np.ndarray,
    fingers: np.ndarray,
    K: np.ndarray,
    pads0: list[dict],
    t_start: int,
):
    """Detect pad swaps by simultaneous slot vacancy after the robot finishes placing the cube."""
    n_demo = len(rgbs)
    n_pads = len(pads0)
    perm = list(range(n_pads))  # perm[orig_idx] = final_slot_idx
    events = []
    ambiguous = False
    if t_start >= n_demo or n_pads < 2:
        return perm, events, ambiguous

    uvs = [plus_geo.project(np.array([p["xy"][0], p["xy"][1], 0.008]), ext0, K) for p in pads0]
    T = n_demo - t_start
    vacant = np.zeros((T, n_pads), dtype=bool)
    H, W = rgbs.shape[1:3]

    for ti in range(T):
        t = t_start + ti
        if not np.isfinite(eefs[t, 2]) or eefs[t, 2] < 0.135:
            continue
        rgb = rgbs[t]
        r = rgb[..., 0].astype(np.int16)
        g = rgb[..., 1].astype(np.int16)
        b = rgb[..., 2].astype(np.int16)
        purple = (r > 105) & (b > 135) & ((b - g) > 35) & ((r - g) > 18)

        # Quick check if robot TCP is horizontally close to any pad; only compute robot_mask if needed
        rmask = None
        for j, (u, v) in enumerate(uvs):
            ui, vi = int(round(u)), int(round(v))
            y0, y1 = max(0, vi - 6), min(H, vi + 7)
            x0, x1 = max(0, ui - 6), min(W, ui + 7)
            patch = purple[y0:y1, x0:x1]
            if int(patch.sum()) < 15:
                # Verify it is not occluded by the robot arm
                if rmask is None and np.all(np.isfinite(qs[t])):
                    world = plus_geo.backproject(depths[t], ext0, K)
                    rmask = plus_geo.robot_mask(world, qs[t, :7], eefs[t], float(fingers[t]), 0.020)
                if rmask is not None:
                    occ_frac = float(rmask[y0:y1, x0:x1].mean())
                    if occ_frac > 0.30:
                        continue
                vacant[ti, j] = True

    in_ev = False
    s = 0
    for ti in range(T):
        cnt = int(vacant[ti].sum())
        if cnt >= 2 and not in_ev:
            in_ev = True
            s = ti
        elif (cnt < 2 or ti == T - 1) and in_ev:
            in_ev = False
            e = ti + (1 if (ti == T - 1 and cnt >= 2) else 0)
            if e - s >= 5:
                who = [j for j in range(n_pads) if float(vacant[s:e, j].mean()) > 0.45]
                events.append((t_start + s, t_start + e, who))
                if len(who) == 2:
                    a, b = who
                    for orig_i in range(n_pads):
                        if perm[orig_i] == a:
                            perm[orig_i] = b
                        elif perm[orig_i] == b:
                            perm[orig_i] = a
                else:
                    ambiguous = True
    return perm, events, ambiguous


def _vlm_verify_target(
    sheet: AnswerSheet,
    pads_end: list[dict],
    current_rgb: np.ndarray,
    rgbs: np.ndarray,
    instruction: str,
    visits: list[tuple[int, int]],
    btn_t: int | None,
    swap_events: list,
    hint_id: int | None,
    tag: str = "init_verify",
):
    """Proactive effort='high' VLM verification of target pad id (1-based). Safe fallback."""
    keys = []
    if visits:
        for idx, (_, tv) in enumerate(visits[:2]):
            if 0 <= tv < len(rgbs):
                keys.append((f"cube placed on target #{idx + 1} (frame {tv})", rgbs[tv]))
    if btn_t is not None and 0 <= btn_t < len(rgbs):
        keys.append((f"button pressed (frame {btn_t})", rgbs[btn_t]))
    if swap_events:
        ts, te, _ = swap_events[-1]
        tm = (ts + te) // 2
        if 0 <= tm < len(rgbs):
            keys.append((f"mid-swap of purple targets (frame {tm})", rgbs[tm]))
    keys.sort(key=lambda x: int(re.search(r"frame (\d+)", x[0]).group(1)))

    cands = [
        {"id": p["id"], "bbox": p["bbox"], "xy": [round(float(p["xy"][0]), 3), round(float(p["xy"][1]), 3)]}
        for p in pads_end
    ]
    q = (
        f"Task instruction: {instruction!r}. "
        f"Which numbered purple target pad in the current frame is the final target where the cube should be placed? "
        f"Remember that two purple target pads may have swapped positions at the end of the video."
    )
    hint = f"geometry+swap tracker predicts candidate {hint_id}" if hint_id is not None else None
    ans = sheet.ask(q, cands, current_rgb, keys=keys[:4], hint=hint, n_answers=1, tag=tag)
    if ans.ok and ans.ids:
        return ans.ids[0], ans
    return None, ans


# --------------------------------------------------------------------------- Field
def _interp_line(a: np.ndarray, b: np.ndarray, step: float = 0.012) -> list[np.ndarray]:
    dist = float(np.linalg.norm(b - a))
    n = max(int(np.ceil(dist / step)), 1)
    return [a + (b - a) * (i / n) for i in range(1, n + 1)]


class VPBField:
    """Closed-loop 5-stage task field for VideoPlaceButton."""

    STAGES = ("approach_cube", "grasp_cube", "lift_and_transit", "place_cube", "retreat")
    RETRY_OFFSETS = [(0.0, 0.0), (0.005, 0.0), (-0.005, 0.0), (0.0, 0.005), (0.0, -0.005)]

    def __init__(
        self,
        ctx,
        color: str,
        relation: str,
        cube_xy: np.ndarray,
        target_xy: np.ndarray,
        pads_end: list[dict],
        other_cubes: dict[str, np.ndarray],
        btn_xy: np.ndarray | None,
        sheet: AnswerSheet,
        diag: dict,
    ):
        self.ctx = ctx
        self.log = ctx.log
        self.color = color
        self.relation = relation
        self.cube_xy = np.asarray(cube_xy, dtype=float).copy()
        self._base_cube_xy = self.cube_xy.copy()
        self.target_xy = np.asarray(target_xy, dtype=float).copy()
        self.pads_end = pads_end
        self.other_cubes = {k: np.asarray(v, dtype=float).copy() for k, v in other_cubes.items()}
        self.btn_xy = None if btn_xy is None else np.asarray(btn_xy, dtype=float).copy()
        self.sheet = sheet
        self.diag = diag

        self.k = 0
        self._changed = True
        self._stage_steps = 0
        self._grasp_hold = 0
        self._empty_hold = 0
        self._drop_hold = 0
        self._wrist_refined = False
        self._pending_forced = None
        self._forced_until_step = -1
        self._grasp_attempts = 0
        self._place_attempts = 0
        self.counter = FailureCounter(reperceive_after=2, give_up_after=5, log=ctx.log)
        self._stages = self._build_stages()

    def _non_target_bumps(self, include_target_cube: bool = False) -> list[Bump]:
        bumps = []
        for cname, cxy in self.other_cubes.items():
            bumps.append(Bump(f"cube_{cname}", np.array([cxy[0], cxy[1], 0.025]), np.array([0.042, 0.042, 0.055])))
        if include_target_cube:
            bumps.append(
                Bump(f"cube_{self.color}", np.array([self.cube_xy[0], self.cube_xy[1], 0.025]), np.array([0.042, 0.042, 0.055]))
            )
        if self.btn_xy is not None:
            bumps.append(Bump("button", np.array([self.btn_xy[0], self.btn_xy[1], 0.025]), np.array([0.055, 0.055, 0.060])))
        return bumps

    def _build_stages(self) -> list[Stage]:
        cx, cy = float(self.cube_xy[0]), float(self.cube_xy[1])
        tx, ty = float(self.target_xy[0]), float(self.target_xy[1])
        pick_prompt = f"pick up the {self.color} cube"
        place_prompt = f"place the {self.color} cube on the target"

        s0 = Stage(
            "approach_cube",
            np.array([cx, cy, 0.145]),
            np.array([0.02, 0.02, 0.03]),
            Workspace(np.array([cx, cy, 0.145]), radius=0.035, z_max=0.195, guard=0.15),
            self._non_target_bumps(),
            prompt=pick_prompt,
            gripper=1.0,
            transit_z=0.20,
        )
        s1 = Stage(
            "grasp_cube",
            np.array([cx, cy, 0.020]),
            np.array([0.015, 0.015, 0.025]),
            Workspace(np.array([cx, cy, 0.020]), radius=0.055, z_max=0.175, guard=0.25),
            self._non_target_bumps(),
            prompt=pick_prompt,
            gripper=None,
            transit_z=0.20,
        )
        s2 = Stage(
            "lift_and_transit",
            np.array([tx, ty, 0.155]),
            np.array([0.02, 0.02, 0.03]),
            Workspace(np.array([tx, ty, 0.155]), radius=0.040, z_max=0.215, guard=0.15),
            self._non_target_bumps(),
            prompt=place_prompt,
            gripper=-1.0,
            transit_z=0.21,
        )
        s3 = Stage(
            "place_cube",
            np.array([tx, ty, 0.024]),
            np.array([0.018, 0.018, 0.025]),
            Workspace(np.array([tx, ty, 0.024]), radius=0.055, z_max=0.185, guard=0.25),
            self._non_target_bumps(),
            prompt=place_prompt,
            gripper=None,
            transit_z=0.21,
        )
        s4 = Stage(
            "retreat",
            np.array([tx, ty, 0.185]),
            np.array([0.03, 0.03, 0.03]),
            Workspace(np.array([tx, ty, 0.185]), radius=0.06, z_max=0.24, guard=0.0),
            [],
            prompt=place_prompt,
            gripper=1.0,
            transit_z=0.21,
        )
        return [s0, s1, s2, s3, s4]

    def _goto(self, idx: int):
        self.k = idx
        self._changed = True
        self._stage_steps = 0
        self._grasp_hold = 0
        self._empty_hold = 0
        self._drop_hold = 0

    def _reperceive_cubes(self, o):
        cubes = detect_cubes(o.rgb, o.depth, o.extrinsic, q=o.q, eef=np.concatenate([o.p, o.rpy]), finger=o.finger)
        if self.color in cubes:
            self._base_cube_xy = cubes[self.color].copy()
            self.cube_xy = self._base_cube_xy.copy()
        self.other_cubes = {k: v for k, v in cubes.items() if k != self.color}
        self._stages = self._build_stages()

    def _make_forced_grasp(self, o) -> dict:
        cx, cy = float(self.cube_xy[0]), float(self.cube_xy[1])
        pts, grips = [], []
        p_cur = o.p.copy()
        p_hover = np.array([cx, cy, 0.125])
        p_grasp = np.array([cx, cy, 0.017])
        p_lift = np.array([cx, cy, 0.155])
        for seg, g in [
            (_interp_line(p_cur, p_hover, 0.012), 1.0),
            (_interp_line(p_hover, p_grasp, 0.010), 1.0),
            ([p_grasp] * 12, -1.0),
            (_interp_line(p_grasp, p_lift, 0.012), -1.0),
        ]:
            pts.extend(seg)
            grips.extend([g] * len(seg))
        self._forced_until_step = int(o.step) + len(pts) + 2
        return {"name": "contact grasp cube", "points": np.array(pts), "grippers": grips}

    def _make_forced_place(self, o) -> dict:
        tx, ty = float(self.target_xy[0]), float(self.target_xy[1])
        pts, grips = [], []
        p_cur = o.p.copy()
        p_hover = np.array([tx, ty, max(0.13, float(p_cur[2]))])
        p_place = np.array([tx, ty, 0.022])
        p_retreat = np.array([tx, ty, 0.175])
        for seg, g in [
            (_interp_line(p_cur, p_hover, 0.012), -1.0),
            (_interp_line(p_hover, p_place, 0.010), -1.0),
            ([p_place] * 8, 1.0),
            (_interp_line(p_place, p_retreat, 0.012), 1.0),
        ]:
            pts.extend(seg)
            grips.extend([g] * len(seg))
        self._forced_until_step = int(o.step) + len(pts) + 2
        return {"name": "contact place cube", "points": np.array(pts), "grippers": grips}

    # ---- runtime interface
    def stage(self) -> Stage:
        return self._stages[min(self.k, len(self._stages) - 1)]

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def forced_plan(self, o):
        if self._pending_forced is not None:
            plan, self._pending_forced = self._pending_forced, None
            return plan
        return None

    def gripper(self, o, cmd: float) -> float:
        name = self.stage().name
        if name == "approach_cube":
            return 1.0
        if name == "lift_and_transit":
            return -1.0
        if name == "place_cube":
            xy_err = float(np.linalg.norm(o.p[:2] - self.target_xy[:2]))
            if o.p[2] > 0.055 or xy_err > 0.038:
                return -1.0
            return cmd
        if name == "retreat":
            return 1.0
        return cmd

    def update(self, o) -> list[str]:
        ev = []
        self._stage_steps += 1
        name = self.stage().name
        holding = 0.010 <= o.finger <= 0.029

        if name == "approach_cube":
            xy_err = float(np.linalg.norm(o.p[:2] - self.cube_xy[:2]))
            if xy_err < 0.022 and o.p[2] < 0.170:
                if not self._wrist_refined:
                    ref = detect_cube_wrist(o, self.color, self.cube_xy)
                    if ref is not None:
                        delta = float(np.linalg.norm(ref - self.cube_xy))
                        self._base_cube_xy = ref.copy()
                        self.cube_xy = ref.copy()
                        self._stages = self._build_stages()
                        ev.append(f"wrist refine cube_xy -> {np.round(ref, 4).tolist()} (d={delta*1000:.1f}mm)")
                    self._wrist_refined = True
                self._goto(1)
                ev.append(f"approach_cube done (err={xy_err:.3f}m) -> grasp_cube")

        elif name == "grasp_cube":
            in_forced = o.step < self._forced_until_step
            if holding and (o.p[2] < 0.070 or o.p[2] > 0.080):
                self._grasp_hold += 1
            else:
                self._grasp_hold = 0

            if not in_forced and o.finger < 0.008 and o.p[2] < 0.080:
                self._empty_hold += 1
            else:
                self._empty_hold = 0

            if self._grasp_hold >= 4:
                self.counter.success("cube")
                self._goto(2)
                ev.append(f"grasp confirmed (finger={o.finger:.3f}, z={o.p[2]:.3f}) -> lift_and_transit")
            elif not in_forced and (self._empty_hold >= 10 or self._stage_steps >= 90):
                why = "empty_close" if self._empty_hold >= 10 else "grasp_timeout"
                self._grasp_attempts += 1
                self.counter.fail("cube", approach=f"try_{self._grasp_attempts}", why=why)
                self._reperceive_cubes(o)
                off = self.RETRY_OFFSETS[self._grasp_attempts % len(self.RETRY_OFFSETS)]
                self.cube_xy = self._base_cube_xy + np.array(off)
                self._stages = self._build_stages()
                self._stage_steps = 0
                self._empty_hold = 0
                if self._grasp_attempts % 2 == 1:
                    self._pending_forced = self._make_forced_grasp(o)
                    ev.append(f"grasp recovery ({why}, attempt={self._grasp_attempts}) -> forced contact grasp")
                else:
                    self._wrist_refined = False
                    self._goto(0)
                    ev.append(f"grasp recovery ({why}, attempt={self._grasp_attempts}) -> approach_cube")

        elif name == "lift_and_transit":
            if not holding and self._stage_steps > 8:
                self._drop_hold += 1
            else:
                self._drop_hold = 0

            if self._drop_hold >= 6:
                self._reperceive_cubes(o)
                self._wrist_refined = False
                self._goto(0)
                ev.append(f"cube dropped in transit (finger={o.finger:.3f}) -> approach_cube")
                return ev

            xy_err = float(np.linalg.norm(o.p[:2] - self.target_xy[:2]))
            if xy_err < 0.022 and o.p[2] > 0.115:
                self._goto(3)
                ev.append(f"transit done (err={xy_err:.3f}m, z={o.p[2]:.3f}) -> place_cube")

        elif name == "place_cube":
            xy_err = float(np.linalg.norm(o.p[:2] - self.target_xy[:2]))
            if o.finger > 0.032 and xy_err < 0.045 and o.p[2] < 0.065:
                self._goto(4)
                ev.append(f"place released (err={xy_err:.3f}m, z={o.p[2]:.3f}) -> retreat")
            elif o.step >= self._forced_until_step and self._stage_steps >= 70:
                self._place_attempts += 1
                self._stage_steps = 0
                self._pending_forced = self._make_forced_place(o)
                ev.append(f"place timeout (attempt={self._place_attempts}) -> forced contact place")

        elif name == "retreat":
            if o.p[2] > 0.145 and self._stage_steps >= 15 and self._stage_steps % 40 == 15:
                # Closed-loop post-placement check: is the target cube actually on the target pad?
                cubes = detect_cubes(
                    o.rgb, o.depth, o.extrinsic, q=o.q, eef=np.concatenate([o.p, o.rpy]), finger=o.finger
                )
                cxy = cubes.get(self.color)
                if cxy is not None:
                    d_pad = float(np.linalg.norm(cxy - self.target_xy[:2]))
                    if d_pad > 0.055 and self._place_attempts < 3:
                        self.cube_xy = cxy
                        self.other_cubes = {k: v for k, v in cubes.items() if k != self.color}
                        self._stages = self._build_stages()
                        self._wrist_refined = False
                        self._place_attempts += 1
                        self._goto(0)
                        ev.append(f"post-place check: {self.color} cube at d={d_pad:.3f}m from target -> re-pick")

        return ev

    def ledger(self) -> dict:
        return {
            "stage": self.stage().name,
            "color": self.color,
            "relation": self.relation,
            "cube_xy": self.cube_xy.round(4).tolist(),
            "target_xy": self.target_xy.round(4).tolist(),
            "grasp_attempts": self._grasp_attempts,
            "place_attempts": self._place_attempts,
            "vlm": self.sheet.stats(),
            "retry": self.counter.summary(),
            "diag": self.diag,
        }


# --------------------------------------------------------------------------- build_plus
def build_plus(ctx) -> VPBField:
    """Analyze conditioning video & reset frame, verify target with high-effort VLM if needed, build VPBField."""
    color, relation = parse_goal(ctx.instruction)
    ext0 = np.asarray(ctx.reset["extrinsic"], dtype=float)
    K = plus_geo.K_DEFAULT if ctx.reset.get("intrinsics") is None else np.asarray(ctx.reset["intrinsics"], dtype=float)

    demo_path = Path(ctx.dump) / "demo.npz"
    npz = np.load(demo_path)
    rgbs = npz["rgb"]
    depths = npz["depth"]
    eefs = npz["eef"]
    fingers = npz["gripper"][:, 0]
    qs = npz["joints"]
    n_demo = int(ctx.video_len) if ctx.video_len and ctx.video_len < len(rgbs) else len(rgbs) - 1

    # 1. Detect initial pads, button, and final pads
    pads0 = detect_pads(rgbs[0], depths[0], ext0, K, qs[0], eefs[0], float(fingers[0]))
    btn_xy = detect_button(rgbs[0], depths[0], ext0, K, qs[0], eefs[0], float(fingers[0]))
    pads_end = detect_pads(
        ctx.reset["rgb"], ctx.reset["depth"], ext0, K,
        ctx.reset.get("joints"), ctx.reset.get("eef"), float(ctx.reset.get("finger") or 0.04)
    )
    if len(pads_end) < len(pads0):
        pads_end = pads0
    elif len(pads0) < len(pads_end):
        pads0 = pads_end

    # 2. Extract conditioning video events (pad placements & button press)
    visits, btn_t, btn_presses, last_rel_t = _extract_demo_events(eefs[:n_demo], fingers[:n_demo], pads0, btn_xy)

    # 3. Track pad swaps after the robot's last release
    perm, swap_events, swap_ambig = _detect_swaps_by_vacancy(
        rgbs[:n_demo], depths[:n_demo], ext0, qs[:n_demo], eefs[:n_demo], fingers[:n_demo],
        K, pads0, max(0, last_rel_t + 8)
    )

    # 4. Determine geometric target pad
    orig_idx = None
    low_margin = swap_ambig or (btn_t is None) or (len(visits) < 2) or (len(pads0) < 2)
    if btn_t is not None and visits:
        if relation == "before":
            cands = [v[0] for v in visits if v[1] < btn_t]
            orig_idx = cands[-1] if cands else None
        else:
            cands = [v[0] for v in visits if v[1] > btn_t]
            orig_idx = cands[0] if cands else None
    if orig_idx is None:
        low_margin = True
        if visits:
            orig_idx = visits[0][0] if relation == "before" else visits[-1][0]
        else:
            orig_idx = 0

    final_slot = perm[orig_idx] if orig_idx < len(perm) else orig_idx
    target_xy = pads0[final_slot]["xy"].copy() if final_slot < len(pads0) else pads_end[0]["xy"].copy()

    # Snap target_xy to closest pad in pads_end (exact current geometry)
    end_dists = [(float(np.linalg.norm(p["xy"] - target_xy)), p) for p in pads_end]
    end_dists.sort(key=lambda x: x[0])
    chosen_end = end_dists[0][1]
    target_xy = chosen_end["xy"].copy()

    # 5. Proactive effort="high" VLM verification when evidence has low margin or ambiguity
    sheet = AnswerSheet(
        effort="high",
        max_calls=int(ctx.opts.get("max_model_calls", 4)),
        max_seconds=240,
        timeout=90,
        retries=0,
        cache_dir=Path(ctx.out) / "vlm_cache",
        log=ctx.log,
    )
    vlm_used = False
    vlm_reason = ""
    if low_margin:
        vlm_id, ans = _vlm_verify_target(
            sheet, pads_end, ctx.reset["rgb"], rgbs[:n_demo],
            ctx.instruction, visits, btn_t, swap_events, chosen_end["id"], tag="low_margin_verify"
        )
        vlm_used = True
        vlm_reason = ans.reason
        if vlm_id is not None:
            hit = next((p for p in pads_end if p["id"] == vlm_id), None)
            if hit is not None:
                target_xy = hit["xy"].copy()
                chosen_end = hit

    # 6. Detect target cube and non-target cubes at reset
    cubes = detect_cubes(
        ctx.reset["rgb"], ctx.reset["depth"], ext0, K,
        ctx.reset.get("joints"), ctx.reset.get("eef"), float(ctx.reset.get("finger") or 0.04)
    )
    if color not in cubes:
        # Fallback: try last demo frame
        cubes_prev = detect_cubes(rgbs[n_demo - 1], depths[n_demo - 1], ext0, K, qs[n_demo - 1], eefs[n_demo - 1], float(fingers[n_demo - 1]))
        cubes.update({k: v for k, v in cubes_prev.items() if k not in cubes})
    if color not in cubes:
        raise RuntimeError(f"target {color} cube not detected at reset (found {list(cubes.keys())})")
    cube_xy = cubes[color]
    other_cubes = {k: v for k, v in cubes.items() if k != color}

    diag = {
        "n_pads0": len(pads0),
        "n_pads_end": len(pads_end),
        "visits": visits,
        "btn_t": btn_t,
        "swap_events": swap_events,
        "perm": perm,
        "orig_idx": orig_idx,
        "final_slot": final_slot,
        "low_margin": low_margin,
        "vlm_used": vlm_used,
        "vlm_reason": vlm_reason,
        "cubes_found": sorted(cubes.keys()),
    }
    ctx.log(
        f"vpb_plus: color={color} rel={relation} visits={visits} btn_t={btn_t} swaps={swap_events} "
        f"cube_xy={np.round(cube_xy, 3).tolist()} target_xy={np.round(target_xy, 3).tolist()} "
        f"low_margin={low_margin} vlm_used={vlm_used}"
    )
    return VPBField(ctx, color, relation, cube_xy, target_xy, pads_end, other_cubes, btn_xy, sheet, diag)
