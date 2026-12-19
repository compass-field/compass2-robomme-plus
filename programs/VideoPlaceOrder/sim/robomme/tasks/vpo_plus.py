"""Tier 3 (v4-high) COMPASS2 fine skill for RoboMME task VideoPlaceOrder.

Task: Watch the conditioning video in which a colored cube is placed on a sequence
of purple circular targets (with a button press interleaved) and returned to a rest
pose; then pick up the named colored cube and place it on the k-th target it was
previously placed on.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from field import Bump, Stage, Workspace
from tasks import plus_geo as pg
from tasks.answer_sheet import AnswerSheet, gripper_events
from tasks.evidence_check import Evidence, count_plausible
from tasks.plus_retry import FailureCounter
from tasks.premises import BROKEN, OK, UNKNOWN, Check, Premise, PremiseMonitor, Resolution
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="VideoPlaceOrder",
    build_plus="tasks.vpo_plus:build_plus",
    skill=None,
    opts={"max_model_calls": 4},
)

ORDINAL_MAP = {
    "first": 1, "1st": 1,
    "second": 2, "2nd": 2,
    "third": 3, "3rd": 3,
    "fourth": 4, "4th": 4,
    "fifth": 5, "5th": 5,
}


def parse_instruction(instruction: str) -> tuple[str, int]:
    """Extract (cube_color, 1-based ordinal k) from the task instruction."""
    s = (instruction or "").lower()
    m_col = re.search(r"\b(red|green|blue|yellow|orange|purple|cyan)\s+cube\b", s)
    color = m_col.group(1) if m_col else "blue"
    k = 1
    for word, idx in ORDINAL_MAP.items():
        if re.search(rf"\b{word}\b", s):
            k = idx
            break
    if "last" in s and not any(re.search(rf"\b{w}\b", s) for w in ORDINAL_MAP):
        k = -1
    return color, k


def _backproject_masked(rgb: np.ndarray, depth: np.ndarray, extrinsic: np.ndarray,
                        K: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Back-project masked pixels into world 3D points (N, 3) in metres."""
    vs, us = np.where(mask)
    if len(us) == 0:
        return np.zeros((0, 3), dtype=float)
    d = np.asarray(depth, dtype=float)
    if d.ndim == 3:
        d = d[..., 0]
    z_cam = d[vs, us] / 1000.0
    valid = (z_cam > 0.05) & (z_cam < 2.5)
    if not np.any(valid):
        return np.zeros((0, 3), dtype=float)
    us, vs, z_cam = us[valid], vs[valid], z_cam[valid]
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    x_cam = (us - cx) * z_cam / fx
    y_cam = (vs - cy) * z_cam / fy
    pts_cam = np.stack([x_cam, y_cam, z_cam], axis=1)
    R = extrinsic[:3, :3]
    t = extrinsic[:3, 3]
    # extrinsic is world-to-camera: p_cam = R @ p_world + t -> p_world = R.T @ (p_cam - t)
    pts_w = (pts_cam - t[None, :]) @ R
    return pts_w


def _color_mask(rgb: np.ndarray, color: str) -> np.ndarray:
    """Pixel mask for saturated red/green/blue/purple objects."""
    r = rgb[..., 0].astype(float)
    g = rgb[..., 1].astype(float)
    b = rgb[..., 2].astype(float)
    if color == "red":
        return (r > 130) & (r - g > 60) & (r - b > 60)
    if color == "green":
        return (g > 120) & (g - r > 50) & (g - b > 50)
    if color == "blue":
        return (b > 110) & (b - r > 50) & (b - g > 50)
    if color == "purple":
        return (r > 140) & (b > 150) & (g < 145) & (b - g > 30) & (r - g > 20)
    return np.zeros(rgb.shape[:2], dtype=bool)


def locate_cube_rgbd(rgb: np.ndarray, depth: np.ndarray, extrinsic: np.ndarray,
                     K: np.ndarray, color: str, z_range=(0.015, 0.065),
                     near_xy=None, max_dist=None) -> tuple[np.ndarray | None, int]:
    """Direct RGB-D 3D localization of a colored cube, robust to touching distractors."""
    if rgb is None or depth is None or extrinsic is None or K is None:
        return None, 0
    mask = _color_mask(rgb, color)
    pts = _backproject_masked(rgb, depth, extrinsic, K, mask)
    if len(pts) == 0:
        return None, 0
    keep = (
        (pts[:, 0] > -0.35) & (pts[:, 0] < 0.35)
        & (pts[:, 1] > -0.35) & (pts[:, 1] < 0.35)
        & (pts[:, 2] >= z_range[0]) & (pts[:, 2] <= z_range[1])
    )
    pts = pts[keep]
    if near_xy is not None and max_dist is not None and len(pts) > 0:
        d = np.linalg.norm(pts[:, :2] - np.asarray(near_xy)[:2], axis=1)
        pts = pts[d <= max_dist]
    if len(pts) < 8:
        return None, int(len(pts))
    # Use top-half points to avoid side-face perspective bias
    z_top = np.percentile(pts[:, 2], 70)
    top_pts = pts[pts[:, 2] >= z_top - 0.008]
    if len(top_pts) < 5:
        top_pts = pts
    xyz = np.median(top_pts, axis=0)
    return xyz, int(len(pts))


def detect_scene_elements(frame: pg.Frame, target_color: str) -> dict:
    """Detect purple targets, grey button, target cube, and distractor cubes."""
    scene = pg.detect(frame)
    targets = []
    buttons = []
    cubes = []
    for ob in scene.objects:
        cname = ob.colour.get("name", "")
        if cname == "purple" or (0.004 <= ob.top <= 0.018 and 0.0030 <= ob.area <= 0.0075):
            targets.append(ob)
        elif cname in ("grey", "white", "black") and 0.020 <= ob.top <= 0.045 and 0.0038 <= ob.area <= 0.0090:
            buttons.append(ob)
        elif ob.top >= 0.028:
            cubes.append(ob)

    # Also detect exact 3D position of each colored cube via RGB-D color mask
    # (separates touching cubes like episode_15 and episode_42 cleanly!)
    cube_by_color = {}
    for c in ("red", "green", "blue"):
        xyz, npts = locate_cube_rgbd(frame.rgb, frame.depth, frame.extrinsic, frame.K, c)
        if xyz is not None and npts >= 15:
            cube_by_color[c] = (xyz, npts)

    target_cube_xy = None
    if target_color in cube_by_color:
        target_cube_xy = cube_by_color[target_color][0][:2].copy()
    else:
        for ob in cubes:
            if ob.colour.get("name") == target_color:
                target_cube_xy = np.asarray(ob.xy, dtype=float)
                break

    distractors = []
    for c, (xyz, _) in cube_by_color.items():
        if c != target_color:
            distractors.append((c, xyz[:2].copy()))

    btn_xy = np.asarray(buttons[0].xy, dtype=float) if buttons else None
    return {
        "scene": scene,
        "targets": targets,
        "button": buttons[0] if buttons else None,
        "btn_xy": btn_xy,
        "target_cube_xy": target_cube_xy,
        "cube_by_color": cube_by_color,
        "distractors": distractors,
    }


def _purple_world_xy(rgb: np.ndarray, depth: np.ndarray, extrinsic: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Return world XY coordinates (N, 2) of table-level purple target pixels."""
    mask = _color_mask(rgb, "purple")
    pts = _backproject_masked(rgb, depth, extrinsic, K, mask)
    if len(pts) == 0:
        return np.zeros((0, 2), dtype=float)
    keep = (
        (pts[:, 2] < 0.028)
        & (pts[:, 0] > -0.35) & (pts[:, 0] < 0.35)
        & (pts[:, 1] > -0.35) & (pts[:, 1] < 0.35)
    )
    return pts[keep, :2]


def _slot_occluded_by_arm(depth: np.ndarray, extrinsic: np.ndarray, K: np.ndarray, slot_xy: np.ndarray) -> bool:
    """Return True if the front camera sees something > 5 cm above table at `slot_xy` (e.g., robot arm)."""
    p_w = np.array([slot_xy[0], slot_xy[1], 0.008], dtype=float)
    p_c = extrinsic[:3, :3] @ p_w + extrinsic[:3, 3]
    if p_c[2] <= 0.1:
        return False
    u = int(round(K[0, 0] * p_c[0] / p_c[2] + K[0, 2]))
    v = int(round(K[1, 1] * p_c[1] / p_c[2] + K[1, 2]))
    d = np.asarray(depth, dtype=float)
    if d.ndim == 3:
        d = d[..., 0]
    H, W = d.shape[:2]
    if not (2 <= u < W - 2 and 2 <= v < H - 2):
        return False
    patch = d[v - 2:v + 3, u - 2:u + 3] / 1000.0
    valid = patch[(patch > 0.1) & (patch < 2.5)]
    if len(valid) == 0:
        return False
    # If measured depth is > 6 cm closer to camera than the table slot, arm/cube is occluding it
    return bool(np.median(valid) < p_c[2] - 0.06)


def detect_target_swap(slots: list[np.ndarray], rgb: np.ndarray, depth: np.ndarray,
                       extrinsic: np.ndarray, K: np.ndarray, t_start: int, t_end: int) -> tuple[dict[int, int], list[int], list[int]]:
    """Detect post-placement target slot swaps between `t_start` and `t_end` (inclusive).

    Returns:
        perm: mapping {original_slot_idx -> final_slot_idx}
        vacated: list of slot indices that vacated their position during the swap window
        swap_frames: representative frame indices showing the mid-swap motion (for VLM verification if needed)
    """
    n = len(slots)
    perm = {i: i for i in range(n)}
    if n < 2 or t_end <= t_start:
        return perm, [], []

    slots_arr = np.asarray(slots, dtype=float)
    t0 = max(int(t_start), int(t_end) - 105)
    t1 = int(t_end)
    n_f = t1 - t0 + 1
    counts = np.zeros((n_f, n), dtype=int)
    occluded = np.zeros((n_f, n), dtype=bool)
    pts_cache = {}

    for idx_f, t in enumerate(range(t0, t1 + 1)):
        pts = _purple_world_xy(rgb[t], depth[t], extrinsic, K)
        pts_cache[t] = pts
        for i in range(n):
            occluded[idx_f, i] = _slot_occluded_by_arm(depth[t], extrinsic, K, slots_arr[i])
        if len(pts) == 0:
            continue
        dists = np.linalg.norm(pts[:, None, :] - slots_arr[None, :, :], axis=2)
        for i in range(n):
            counts[idx_f, i] = int((dists[:, i] < 0.026).sum())

    base = np.maximum(np.median(counts[-min(5, n_f):], axis=0), 1.0)
    vacated = []
    mid_frames = []
    for i in range(n):
        # Truly vacant = low purple pixels AND NOT occluded by the robot arm
        low = (counts[:, i] < 0.15 * base[i]) & (~occluded[:, i])
        best_run, cur, best_end = 0, 0, -1
        for k_f, v in enumerate(low):
            if v:
                cur += 1
                if cur > best_run:
                    best_run = cur
                    best_end = k_f
            else:
                cur = 0
        if best_run >= 8:
            vacated.append(i)
            mid_frames.append(t0 + best_end - best_run // 2)

    if len(vacated) == 2:
        a, b = vacated
        perm[a] = b
        perm[b] = a
    elif len(vacated) >= 3:
        # Multi-target permutation: track ONLY moving subset with stationary slots masked out
        stat = [i for i in range(n) if i not in vacated]
        tracks = slots_arr[vacated].copy()
        vels = np.zeros_like(tracks)
        for t in range(t0, t1 + 1):
            pts = pts_cache[t]
            if len(pts) == 0:
                continue
            if stat:
                d_stat = np.linalg.norm(pts[:, None, :] - slots_arr[stat][None, :, :], axis=2)
                pts = pts[np.min(d_stat, axis=1) > 0.042]
            if len(pts) < 15:
                continue
            preds = tracks + vels
            dists = np.linalg.norm(pts[:, None, :] - preds[None, :, :], axis=2)
            best_i = np.argmin(dists, axis=1)
            best_d = dists[np.arange(len(pts)), best_i]
            for idx_m in range(len(vacated)):
                sel = (best_i == idx_m) & (best_d < 0.045)
                if sel.sum() >= 20:
                    nc = np.median(pts[sel], axis=0)
                    step = nc - tracks[idx_m]
                    if np.linalg.norm(step) < 0.040:
                        vels[idx_m] = 0.65 * step + 0.35 * vels[idx_m]
                        tracks[idx_m] = nc
        C = np.linalg.norm(tracks[:, None, :] - slots_arr[vacated][None, :, :], axis=2)
        ri, cj = linear_sum_assignment(C)
        for r, c in zip(ri, cj):
            perm[vacated[r]] = vacated[c]

    return perm, vacated, sorted(set(mid_frames))


def analyze_video_placements(demo_path: Path, n_vid: int, targets: list,
                             btn_xy: np.ndarray | None, extrinsic: np.ndarray,
                             K: np.ndarray, log=None) -> dict:
    """Parse conditioning video gripper/TCP trajectory + post-rest target swaps."""
    d = np.load(demo_path)
    eef = np.asarray(d["eef"][:n_vid, :3], dtype=float)
    fing = np.asarray(d["gripper"][:n_vid, 0], dtype=float)
    rgb = d["rgb"]
    depth = d["depth"]

    ev = gripper_events(fing, closed=0.032, min_len=3)
    target_xys = [np.asarray(t.xy, dtype=float) for t in targets]

    placements = []      # list of dicts: {t_grasp, t_rel, t_low, target_idx, final_target_idx, target_id, xy, dist}
    button_times = []
    rest_xy = None
    t_rest = 0

    i = 0
    while i < len(ev):
        t_g, ty = ev[i]
        if ty == "grasp":
            t_r = ev[i + 1][0] if (i + 1 < len(ev) and ev[i + 1][1] == "release") else None
            is_btn = False
            if btn_xy is not None and np.linalg.norm(eef[t_g, :2] - btn_xy) < 0.065 and eef[t_g, 2] > 0.07:
                is_btn = True
            elif t_r is not None:
                seg_f = fing[t_g:t_r + 1]
                seg_z = eef[t_g:t_r + 1, 2]
                if len(seg_f) > 0 and float(np.min(seg_f)) < 0.005 and float(np.min(seg_z)) < 0.05:
                    t_minz = t_g + int(np.argmin(seg_z))
                    if btn_xy is None or np.linalg.norm(eef[t_minz, :2] - btn_xy) < 0.07:
                        is_btn = True
            if is_btn:
                button_times.append(int(t_g))
                i += 2 if t_r is not None else 1
                continue
            if t_r is not None:
                w0, w1 = max(t_g, t_r - 10), min(n_vid, t_r + 2)
                t_low = w0 + int(np.argmin(eef[w0:w1, 2]))
                rxy = eef[t_low, :2]
                if target_xys:
                    dists = [float(np.linalg.norm(rxy - tx)) for tx in target_xys]
                    best = int(np.argmin(dists))
                    if dists[best] < 0.058:
                        placements.append({
                            "t_grasp": int(t_g),
                            "t_rel": int(t_r),
                            "t_low": int(t_low),
                            "orig_target_idx": best,
                            "target_idx": best,
                            "target_id": int(targets[best].id),
                            "xy": target_xys[best].copy(),
                            "rel_xy": rxy.copy(),
                            "dist": dists[best],
                        })
                    else:
                        rest_xy = rxy.copy()
                        t_rest = int(t_r)
                i += 2
                continue
        i += 1

    # Detect target swap after rest (hard difficulty swaps two purple targets at end of video!)
    t_end = min(len(rgb) - 1, n_vid)
    perm, vacated, swap_frames = detect_target_swap(target_xys, rgb, depth, extrinsic, K, t_rest, t_end)
    for p in placements:
        fi = perm.get(p["orig_target_idx"], p["orig_target_idx"])
        p["target_idx"] = fi
        p["target_id"] = int(targets[fi].id)
        p["xy"] = target_xys[fi].copy()

    if log:
        swaps = {a: b for a, b in perm.items() if a != b}
        seq_str = ", ".join(
            f"#{j+1}:slot{p['orig_target_idx']}->slot{p['target_idx']}(T{p['target_id']})@t={p['t_rel']}(d={p['dist']*100:.1f}cm)"
            for j, p in enumerate(placements)
        )
        log(f"vpo video: {len(ev)} grip events, btn@{button_times}, t_rest={t_rest}, vac={vacated}, swaps={swaps}, "
            f"placements=[{seq_str}], rest={None if rest_xy is None else np.round(rest_xy, 3).tolist()}")

    return {
        "placements": placements,
        "button_times": button_times,
        "rest_xy": rest_xy,
        "t_rest": t_rest,
        "perm": perm,
        "vacated": vacated,
        "swap_frames": swap_frames,
        "rgb": rgb[:n_vid],
    }


class CubeStillThere(Premise):
    """Premise: before grasping, the target colored cube is still near its expected XY."""
    name = "cube_still_there"
    cost = 0
    stale_after = None

    def __init__(self, field_ref):
        self.f = field_ref

    def check(self, o, step):
        if self.f.k > 1:
            return Check(OK)
        # Do not trigger while gripper is very close to cube (occlusion)
        if np.linalg.norm(o.p[:2] - self.f.cube_xy) < 0.06 and o.p[2] < 0.10:
            return Check(UNKNOWN, "gripper near cube")
        xyz, npts = locate_cube_rgbd(
            o.rgb, o.depth, o.extrinsic, pg.K_DEFAULT, self.f.target_color,
            near_xy=self.f.cube_xy, max_dist=0.06,
        )
        if xyz is not None and npts >= 10:
            return Check(OK)
        # Check globally if cube moved
        xyz_g, npts_g = locate_cube_rgbd(o.rgb, o.depth, o.extrinsic, pg.K_DEFAULT, self.f.target_color)
        if xyz_g is not None and npts_g >= 15 and np.linalg.norm(xyz_g[:2] - self.f.cube_xy) > 0.04:
            return Check(BROKEN, f"cube shifted to {np.round(xyz_g[:2], 3).tolist()}")
        return Check(UNKNOWN, "cube occluded")

    def resolve(self, window):
        if not window.frames:
            return None
        _, o = window.frames[-1]
        xyz, npts = locate_cube_rgbd(o.rgb, o.depth, o.extrinsic, pg.K_DEFAULT, self.f.target_color)
        if xyz is not None and npts >= 15:
            return Resolution(True, xyz[:2].tolist(), "rgbd_reacquire")
        return None

    def best_guess(self, window):
        return Resolution(True, self.f.cube_xy.tolist(), "best_guess:stay")


class VideoPlaceOrderField:
    """Multi-stage potential field for VideoPlaceOrder with closed-loop pick/place verification."""

    def __init__(self, ctx, target_color: str, k_ord: int, cube_xy: np.ndarray,
                 target_xy: np.ndarray, btn_xy: np.ndarray | None,
                 distractors: list, sheet: AnswerSheet, video_info: dict, targets: list):
        self.ctx = ctx
        self.log = ctx.log
        self.target_color = target_color
        self.k_ord = k_ord
        self.cube_xy = np.asarray(cube_xy, dtype=float)
        self.target_xy = np.asarray(target_xy, dtype=float)
        self.btn_xy = None if btn_xy is None else np.asarray(btn_xy, dtype=float)
        self.distractors = [(c, np.asarray(xy, dtype=float)) for c, xy in distractors]
        self.sheet = sheet
        self.video_info = video_info
        self.targets = targets

        # Stages: 0=approach_cube, 1=pick_cube, 2=lift_cube, 3=move_to_target, 4=place_cube, 5=retreat
        self.k = 0
        self._changed = True
        self.stage_steps = 0
        self.grasp_hold_steps = 0
        self.place_open_steps = 0
        self.fc = FailureCounter(reperceive_after=2, give_up_after=5, log=ctx.log)
        self.retry_offsets = [
            np.array([0.0, 0.0]),
            np.array([0.006, 0.0]),
            np.array([-0.006, 0.0]),
            np.array([0.0, 0.006]),
            np.array([0.0, -0.006]),
        ]
        self.retry_idx = 0
        self.forced_grasp_triggered = False
        self.forced_place_triggered = False
        self.vlm_verified = False

        self.monitor = PremiseMonitor(
            [CubeStillThere(self)],
            step_limit=ctx.step_limit,
            reserve=120,
            rebuild=None,
            on_resolved=self._on_resolved,
            log=ctx.log,
            trace=ctx.trace,
        )
        self._stages = self._make_stages()

    def _on_resolved(self, name, r: Resolution):
        if name == "cube_still_there" and r.value is not None:
            self.cube_xy = np.asarray(r.value, dtype=float)[:2]
            self._stages = self._make_stages()
            self._changed = True

    def _non_target_bumps(self, exclude_xy: np.ndarray | None = None) -> list:
        bumps = []
        if self.btn_xy is not None:
            if exclude_xy is None or np.linalg.norm(self.btn_xy - exclude_xy) > 0.07:
                bumps.append(Bump("button", np.array([self.btn_xy[0], self.btn_xy[1], 0.03]),
                                  np.array([0.048, 0.048, 0.055]), weight=1.0))
        for cname, dxy in self.distractors:
            if exclude_xy is None or np.linalg.norm(dxy - exclude_xy) > 0.06:
                bumps.append(Bump(f"cube_{cname}", np.array([dxy[0], dxy[1], 0.025]),
                                  np.array([0.036, 0.036, 0.050]), weight=1.0))
        return bumps

    def _make_stages(self) -> list[Stage]:
        off = self.retry_offsets[min(self.retry_idx, len(self.retry_offsets) - 1)]
        cxy = self.cube_xy + off
        txy = self.target_xy
        col = self.target_color
        pick_prompt = f"pick up the {col} cube"
        place_prompt = f"place the {col} cube on the target"

        bumps_pick = self._non_target_bumps(exclude_xy=cxy)
        bumps_place = self._non_target_bumps(exclude_xy=txy)

        return [
            Stage(
                "approach_cube",
                np.array([cxy[0], cxy[1], 0.135]),
                np.array([0.018, 0.018, 0.025]),
                Workspace(np.array([cxy[0], cxy[1], 0.135]), 0.030, 0.18),
                bumps_pick,
                prompt=pick_prompt,
                gripper=1.0,
                transit_z=0.175,
            ),
            Stage(
                "pick_cube",
                np.array([cxy[0], cxy[1], 0.024]),
                np.array([0.012, 0.012, 0.018]),
                Workspace(np.array([cxy[0], cxy[1], 0.024]), 0.042, 0.165, guard=0.5),
                bumps_pick,
                prompt=pick_prompt,
                gripper=1.0,
                transit_z=0.175,
            ),
            Stage(
                "lift_cube",
                np.array([cxy[0], cxy[1], 0.155]),
                np.array([0.020, 0.020, 0.022]),
                Workspace(np.array([cxy[0], cxy[1], 0.155]), 0.030, 0.22),
                [],
                prompt=place_prompt,
                gripper=-1.0,
                transit_z=0.175,
            ),
            Stage(
                "move_to_target",
                np.array([txy[0], txy[1], 0.145]),
                np.array([0.018, 0.018, 0.025]),
                Workspace(np.array([txy[0], txy[1], 0.145]), 0.030, 0.20),
                bumps_place,
                prompt=place_prompt,
                gripper=-1.0,
                transit_z=0.180,
            ),
            Stage(
                "place_cube",
                np.array([txy[0], txy[1], 0.026]),
                np.array([0.012, 0.012, 0.018]),
                Workspace(np.array([txy[0], txy[1], 0.026]), 0.040, 0.170, guard=0.5),
                bumps_place,
                prompt=place_prompt,
                gripper=-1.0,
                transit_z=0.180,
            ),
            Stage(
                "retreat",
                np.array([txy[0], txy[1], 0.165]),
                np.array([0.025, 0.025, 0.030]),
                Workspace(np.array([txy[0], txy[1], 0.165]), 0.050, 0.25),
                [],
                prompt=place_prompt,
                gripper=1.0,
                transit_z=0.180,
            ),
        ]

    def _refine_cube_xy(self, o) -> list[str]:
        """Refine target cube XY from front (and wrist if available) RGB-D."""
        ev = []
        # Try wrist camera first when directly over cube
        if o.wrist is not None and o.wrist_depth is not None and o.wrist_extrinsic is not None and o.wrist_K is not None:
            xyz, npts = locate_cube_rgbd(
                o.wrist, o.wrist_depth, o.wrist_extrinsic, o.wrist_K,
                self.target_color, near_xy=self.cube_xy, max_dist=0.05,
            )
            if xyz is not None and npts >= 25:
                shift = float(np.linalg.norm(xyz[:2] - self.cube_xy))
                if shift > 0.003:
                    self.cube_xy = xyz[:2].copy()
                    self._stages = self._make_stages()
                    ev.append(f"wrist_refine_cube({self.cube_xy[0]:+.3f},{self.cube_xy[1]:+.3f})")
                return ev
        # Fallback to front RGB-D
        xyz, npts = locate_cube_rgbd(
            o.rgb, o.depth, o.extrinsic, pg.K_DEFAULT,
            self.target_color, near_xy=self.cube_xy, max_dist=0.05,
        )
        if xyz is not None and npts >= 15:
            shift = float(np.linalg.norm(xyz[:2] - self.cube_xy))
            if shift > 0.004:
                self.cube_xy = xyz[:2].copy()
                self._stages = self._make_stages()
                ev.append(f"front_refine_cube({self.cube_xy[0]:+.3f},{self.cube_xy[1]:+.3f})")
        return ev

    # ---- runtime interface
    def stage(self) -> Stage:
        return self._stages[min(self.k, len(self._stages) - 1)]

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def before_query(self, o) -> list[str]:
        if self.k in (0, 1) and o.p[2] > 0.085 and np.linalg.norm(o.p[:2] - self.cube_xy) < 0.06:
            return self._refine_cube_xy(o)
        return []

    def gripper(self, o, cmd: float) -> float:
        # Keep gripper firmly closed during lift & transit so cube is never dropped
        if self.k in (2, 3):
            return -1.0
        # Keep gripper open during approach and retreat
        if self.k in (0, 5):
            return 1.0
        return cmd

    def forced_plan(self, o):
        # Forced contact grasp if pi0.5 stalls in pick_cube
        if self.k == 1 and self.stage_steps >= 55 and not self.forced_grasp_triggered:
            self.forced_grasp_triggered = True
            off = self.retry_offsets[min(self.retry_idx, len(self.retry_offsets) - 1)]
            cxy = self.cube_xy + off
            pts, grips = [], []
            p0 = o.p.copy()
            # Move above cube if not aligned
            p_top = np.array([cxy[0], cxy[1], max(o.p[2], 0.11)])
            for t in np.linspace(0.0, 1.0, 10)[1:]:
                pts.append(p0 + t * (p_top - p0))
                grips.append(1.0)
            # Descend to grasp height z=0.020
            p_grasp = np.array([cxy[0], cxy[1], 0.020])
            for t in np.linspace(0.0, 1.0, 14)[1:]:
                pts.append(p_top + t * (p_grasp - p_top))
                grips.append(1.0)
            # Close gripper and hold
            for _ in range(10):
                pts.append(p_grasp.copy())
                grips.append(-1.0)
            return {"name": "contact grasp cube", "points": pts, "grippers": grips}

        # Forced descent & release in place_cube for crisp, accurate placement
        if self.k == 4 and self.stage_steps >= 25 and not self.forced_place_triggered:
            self.forced_place_triggered = True
            txy = self.target_xy
            pts, grips = [], []
            p0 = o.p.copy()
            p_above = np.array([txy[0], txy[1], max(o.p[2], 0.10)])
            for t in np.linspace(0.0, 1.0, 8)[1:]:
                pts.append(p0 + t * (p_above - p0))
                grips.append(-1.0)
            p_down = np.array([txy[0], txy[1], 0.020])
            for t in np.linspace(0.0, 1.0, 14)[1:]:
                pts.append(p_above + t * (p_down - p_above))
                grips.append(-1.0)
            # Open gripper
            for _ in range(10):
                pts.append(p_down.copy())
                grips.append(1.0)
            # Lift straight up
            p_up = np.array([txy[0], txy[1], 0.155])
            for t in np.linspace(0.0, 1.0, 14)[1:]:
                pts.append(p_down + t * (p_up - p_down))
                grips.append(1.0)
            return {"name": "contact place cube", "points": pts, "grippers": grips}
        return None

    def _advance(self, new_k: int, msg: str, ev: list[str]):
        self.k = new_k
        self._changed = True
        self.stage_steps = 0
        self.grasp_hold_steps = 0
        self.place_open_steps = 0
        self.forced_grasp_triggered = False
        self.forced_place_triggered = False
        ev.append(msg)

    def update(self, o) -> list[str]:
        ev = []
        self.stage_steps += 1
        self.monitor.update(o, o.step)

        if self.k == 0:  # approach_cube
            g = self.stage().goal
            xy_err = float(np.linalg.norm(o.p[:2] - g[:2]))
            if xy_err < 0.025 and o.p[2] < 0.165 and not self.monitor.hold:
                self._advance(1, f"approach_cube done (xy_err={xy_err:.3f})", ev)

        elif self.k == 1:  # pick_cube
            # Check if gripper has closed on the cube (finger width for 4cm cube is ~0.017-0.023m)
            if o.cmd_gripper < 0 and 0.008 < o.finger < 0.031 and o.p[2] < 0.065:
                self.grasp_hold_steps += 1
                if self.grasp_hold_steps >= 4:
                    self._advance(2, f"grasped cube (finger={o.finger:.4f}, z={o.p[2]:.3f})", ev)
            elif o.cmd_gripper < 0 and o.finger <= 0.007 and o.p[2] < 0.060 and self.stage_steps > 20:
                # Closed empty!
                act = self.fc.fail("cube", approach=f"retry_{self.retry_idx}", why=f"closed empty (f={o.finger:.4f})")
                self.retry_idx = (self.retry_idx + 1) % len(self.retry_offsets)
                if act == "reperceive":
                    xyz, npts = locate_cube_rgbd(o.rgb, o.depth, o.extrinsic, pg.K_DEFAULT, self.target_color)
                    if xyz is not None and npts >= 12:
                        self.cube_xy = xyz[:2].copy()
                self._stages = self._make_stages()
                self._advance(0, f"grasp empty -> retry {self.retry_idx}", ev)
            else:
                self.grasp_hold_steps = 0

        elif self.k == 2:  # lift_cube
            if o.p[2] >= 0.125:
                if o.finger > 0.008:
                    self._advance(3, f"lift_cube confirmed (z={o.p[2]:.3f}, f={o.finger:.4f})", ev)
                else:
                    # Dropped or empty during lift -> re-locate cube and retry
                    self.fc.fail("cube", approach=f"lift_{self.retry_idx}", why=f"empty after lift (f={o.finger:.4f})")
                    self.retry_idx = (self.retry_idx + 1) % len(self.retry_offsets)
                    xyz, npts = locate_cube_rgbd(o.rgb, o.depth, o.extrinsic, pg.K_DEFAULT, self.target_color)
                    if xyz is not None and npts >= 12:
                        self.cube_xy = xyz[:2].copy()
                    self._stages = self._make_stages()
                    self._advance(0, f"lift empty -> re-approach cube {np.round(self.cube_xy, 3).tolist()}", ev)

        elif self.k == 3:  # move_to_target
            g = self.stage().goal
            xy_err = float(np.linalg.norm(o.p[:2] - g[:2]))
            if o.finger <= 0.007 and self.stage_steps > 5:
                # Dropped mid-transit
                xyz, npts = locate_cube_rgbd(o.rgb, o.depth, o.extrinsic, pg.K_DEFAULT, self.target_color)
                if xyz is not None and npts >= 12:
                    self.cube_xy = xyz[:2].copy()
                self._stages = self._make_stages()
                self._advance(0, "cube dropped in transit -> re-approach", ev)
            elif xy_err < 0.025 and o.p[2] < 0.175:
                self._advance(4, f"move_to_target done (xy_err={xy_err:.3f})", ev)

        elif self.k == 4:  # place_cube
            xy_err = float(np.linalg.norm(o.p[:2] - self.target_xy))
            if o.finger > 0.033 and o.p[2] < 0.085 and xy_err < 0.040:
                self.place_open_steps += 1
                if self.place_open_steps >= 4:
                    self._advance(5, f"placed cube (xy_err={xy_err:.3f}, z={o.p[2]:.3f})", ev)
            elif self.forced_place_triggered and o.finger > 0.033 and o.p[2] > 0.12:
                self._advance(5, f"forced place done (z={o.p[2]:.3f})", ev)
            else:
                self.place_open_steps = 0

        elif self.k == 5:  # retreat
            pass

        return ev

    def ledger(self) -> dict:
        return {
            "stage": self.stage().name,
            "target_color": self.target_color,
            "k_ord": self.k_ord,
            "cube_xy": np.round(self.cube_xy, 4).tolist(),
            "target_xy": np.round(self.target_xy, 4).tolist(),
            "n_placements": len(self.video_info.get("placements", [])),
            "vacated": self.video_info.get("vacated", []),
            "swaps": {int(a): int(b) for a, b in self.video_info.get("perm", {}).items() if a != b},
            "vlm_stats": self.sheet.stats(),
            "retries": self.fc.summary(),
            "premises": self.monitor.ledger(),
        }


def build_plus(ctx):
    """Build the VideoPlaceOrder task field from the conditioning video and reset packet."""
    target_color, k_ord = parse_instruction(ctx.instruction)
    ctx.log(f"vpo build_plus: color={target_color}, k_ord={k_ord}, instruction={ctx.instruction!r}")

    p0 = ctx.reset
    K = p0["intrinsics"] if p0.get("intrinsics") is not None else pg.K_DEFAULT
    frame0 = pg.Frame(
        rgb=p0["rgb"],
        depth=p0["depth"],
        extrinsic=np.asarray(p0["extrinsic"], dtype=float),
        K=np.asarray(K, dtype=float),
        q=None if p0.get("joints") is None else np.asarray(p0["joints"], dtype=float),
        eef=None if p0.get("eef") is None else np.asarray(p0["eef"], dtype=float)[:3],
        finger=float(p0["finger"]) if p0.get("finger") is not None else 0.04,
    )
    det = detect_scene_elements(frame0, target_color)
    targets = det["targets"]
    btn_xy = det["btn_xy"]
    cube_xy = det["target_cube_xy"]

    ctx.log(f"vpo scene: {len(targets)} targets, btn={None if btn_xy is None else np.round(btn_xy, 3).tolist()}, "
            f"cube({target_color})={None if cube_xy is None else np.round(cube_xy, 3).tolist()}, "
            f"distractors={[(c, np.round(xy, 3).tolist()) for c, xy in det['distractors']]}")

    vid_info = analyze_video_placements(
        ctx.dump / "demo.npz", ctx.video_len, targets, btn_xy,
        np.asarray(p0["extrinsic"], dtype=float), np.asarray(K, dtype=float), log=ctx.log,
    )
    placements = vid_info["placements"]
    vacated = vid_info.get("vacated", [])

    # Fallback cube_xy from video rest_xy if RGB-D missed it
    if cube_xy is None:
        if vid_info["rest_xy"] is not None:
            cube_xy = vid_info["rest_xy"].copy()
            ctx.log(f"vpo: cube_xy fallback to video rest_xy {np.round(cube_xy, 3).tolist()}")
        else:
            cube_xy = np.array([-0.10, 0.00])
            ctx.log("vpo: cube_xy fallback to default (-0.10, 0.00)")

    # Select target from placements
    chosen_idx = None
    low_margin = False
    if placements:
        if k_ord == -1:
            chosen = placements[-1]
            chosen_idx = chosen["target_idx"]
        elif 1 <= k_ord <= len(placements):
            chosen = placements[k_ord - 1]
            chosen_idx = chosen["target_idx"]
            if chosen["dist"] > 0.035:
                low_margin = True
        else:
            low_margin = True
            chosen_idx = placements[-1]["target_idx"]
    else:
        low_margin = True
        if targets:
            chosen_idx = 0

    if len(vacated) not in (0, 2):
        low_margin = True

    ev_check = Evidence(
        chosen_idx,
        count_plausible(len(targets), lo=2, hi=6, expected=4, what="purple targets"),
        count_plausible(len(placements), lo=max(1, k_ord), hi=6, what="video placements"),
    )

    # Proactive effort="high" VLM verification when evidence is uncertain or low margin
    sheet = AnswerSheet(
        effort="high",
        max_calls=int(ctx.opts.get("max_model_calls", 4)),
        max_seconds=240,
        timeout=90,
        retries=0,
        cache_dir=ctx.out / "looks",
        log=ctx.log,
    )
    if (ev_check.uncertain or low_margin) and targets:
        ctx.log(f"vpo: low-margin/uncertain evidence (reasons={ev_check.reasons}), calling proactive high-effort VLM")
        vid_rgb = vid_info["rgb"]
        keys = [(f"placement #{j+1} release (t={p['t_rel']})", vid_rgb[p["t_low"]])
                for j, p in enumerate(placements[:4])]
        if not keys and len(vid_rgb) > 0:
            idxs = np.linspace(0, len(vid_rgb) - 1, min(4, len(vid_rgb))).round().astype(int)
            keys = [(f"video t={int(t)}", vid_rgb[int(t)]) for t in idxs]
        hint_id = targets[chosen_idx].id if chosen_idx is not None else None
        q = (f"In the video, the {target_color} cube was placed on several purple targets in sequence. "
             f"Which numbered purple target corresponds to placement #{k_ord} (the target requested by: "
             f"'{ctx.instruction}')?")
        ans = sheet.ask(q, candidates=targets, current=p0["rgb"], keys=keys,
                        hint=f"geometric trajectory tracker says candidate {hint_id}",
                        n_answers=1, blends=1, crops=1, tag="vpo_verify")
        if ans.ok and ans.ids:
            vid_id = ans.ids[0]
            for ti, tob in enumerate(targets):
                if int(tob.id) == int(vid_id):
                    chosen_idx = ti
                    ctx.log(f"vpo: VLM confirmed/selected target candidate {vid_id} (idx={ti})")
                    break
        else:
            ctx.log(f"vpo: VLM unavailable/failed ({ans.reason}); using geometric fallback idx={chosen_idx}")

    if chosen_idx is None or not targets:
        raise RuntimeError("no purple target detected")

    target_xy = np.asarray(targets[chosen_idx].xy, dtype=float)
    ctx.log(f"vpo chosen target: T{targets[chosen_idx].id} xy=({target_xy[0]:+.3f}, {target_xy[1]:+.3f})")

    return VideoPlaceOrderField(
        ctx=ctx,
        target_color=target_color,
        k_ord=k_ord,
        cube_xy=cube_xy,
        target_xy=target_xy,
        btn_xy=btn_xy,
        distractors=det["distractors"],
        sheet=sheet,
        video_info=vid_info,
        targets=targets,
    )
