"""Compass2 Tier-1 (Demo-Only, 0 runtime VLM calls) task field for RoboMME `VideoPlaceOrder`.

Compiles the conditioning video (`demo.npz`) and reset observation (`ctx.reset`) into explicit
episode-scoped program memory:
  1. Parses `task_goal` for the target cube color (`red` / `green` / `blue`) and ordinal target
     index (`first` / `second` / `third` / `fourth` / `fifth` / `last`).
  2. Detects the 4 purple target pads at the start of the conditioning video, extracts every
     cube-holding placement onto a purple pad in chronological order (ignoring empty-gripper
     button presses), and tracks any end-of-video purple-pad swap using stationary-pad exclusion
     plus constant-velocity Hungarian matching.
  3. Localizes the target cube at reset (top-face midpoint in world XY from color + depth) and
     constructs non-target `Bump`s for distractor cubes and the grey button.
  4. Executes a staged channel-potential field (`approach_cube` -> `grasp_cube` -> `lift_cube`
     -> `transit_to_target` -> `place_on_target` -> `done`), handing contact grasping inside a
     tight workspace `W_k` to frozen `pi0.5` with `FailureCounter` retry offsets and recovery.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from field import Bump, Stage, Workspace
from tasks import plus_geo
from tasks.plus_retry import FailureCounter
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="VideoPlaceOrder",
    build_plus="tasks.vpo_plus:build_plus",
    robot="gripper",
    skill=None,
    opts={"max_model_calls": 0},
)

ORDINAL_MAP = {
    "first": 1, "1st": 1,
    "second": 2, "2nd": 2,
    "third": 3, "3rd": 3,
    "fourth": 4, "4th": 4,
    "fifth": 5, "5th": 5,
    "last": -1,
}

RETRY_OFFSETS = [
    (0.000, 0.000),
    (-0.008, 0.000),
    (0.008, 0.000),
    (0.000, -0.008),
    (0.000, 0.008),
]


# ----------------------------------------------------------------------------------------------- instruction parsing
def parse_instruction(instruction: str) -> tuple[str, int]:
    """Parse `VideoPlaceOrder` instruction into `(cube_color, ordinal_1indexed)`.

    `ordinal_1indexed` is >= 1 for first..fifth, or -1 for 'last'.
    """
    text = (instruction or "").strip().lower()
    m_col = re.search(r"place\s+the\s+(\w+)\s+cube", text)
    if m_col:
        color = m_col.group(1)
    else:
        color = None
        for c in ("red", "green", "blue", "yellow", "orange", "cyan", "purple"):
            if re.search(rf"\b{c}\b", text):
                color = c
                break
        if color is None:
            raise ValueError(f"cannot parse cube color from instruction: {instruction!r}")

    m_ord = re.search(r"on\s+the\s+(\w+)\s+target", text)
    ord_tok = m_ord.group(1) if m_ord else None
    if ord_tok not in ORDINAL_MAP:
        ord_tok = next((k for k in ORDINAL_MAP if re.search(rf"\b{k}\b", text)), None)
    if ord_tok not in ORDINAL_MAP:
        raise ValueError(f"cannot parse target ordinal from instruction: {instruction!r}")
    return color, ORDINAL_MAP[ord_tok]


# ----------------------------------------------------------------------------------------------- perception helpers
def purple_mask(rgb: np.ndarray) -> np.ndarray:
    """Boolean mask of purple bullseye target pixels."""
    r = rgb[..., 0].astype(np.int16)
    g = rgb[..., 1].astype(np.int16)
    b = rgb[..., 2].astype(np.int16)
    return (r > 130) & (b > 160) & ((b - g) > 45) & ((r - g) > 20)


def detect_purple_blobs(rgb: np.ndarray, depth: np.ndarray, extrinsic: np.ndarray, K=None, exclude_xy=()):
    """Detect purple target pads as `[(xy_2d, n_pixels), ...]` in world XY."""
    m = purple_mask(rgb)
    world = plus_geo.backproject(depth, extrinsic, K)
    if exclude_xy:
        for exy in exclude_xy:
            d2 = (world[..., 0] - exy[0]) ** 2 + (world[..., 1] - exy[1]) ** 2
            m = m & ~(d2 < 0.044 ** 2)
    m_closed = ndimage.binary_dilation(m, iterations=1)
    lab, n = ndimage.label(m_closed)
    blobs = []
    for i in range(1, n + 1):
        cm = (lab == i) & m
        if int(cm.sum()) < 20:
            continue
        pts = world[cm]
        ok = np.all(np.isfinite(pts), axis=1) & (pts[:, 2] < 0.035)
        if int(ok.sum()) < 12:
            continue
        xy = np.median(pts[ok, :2], axis=0)
        blobs.append((xy, int(ok.sum())))
    return blobs


def _color_cube_mask(rgb: np.ndarray, color: str) -> np.ndarray:
    r = rgb[..., 0].astype(np.int16)
    g = rgb[..., 1].astype(np.int16)
    b = rgb[..., 2].astype(np.int16)
    if color == "red":
        return (r > 120) & ((r - g) > 60) & ((r - b) > 60)
    if color == "green":
        return (g > 100) & ((g - r) > 50) & ((g - b) > 50)
    if color == "blue":
        return (b > 110) & ((b - r) > 55) & ((b - g) > 55)
    if color == "yellow":
        return (r > 140) & (g > 140) & ((r - b) > 60) & ((g - b) > 60)
    if color == "orange":
        return (r > 160) & (g > 60) & (g < 170) & ((r - b) > 80)
    if color == "cyan":
        return (g > 120) & (b > 120) & ((g - r) > 50) & ((b - r) > 50)
    raise ValueError(f"unsupported cube color: {color!r}")


def detect_cube_xy(rgb: np.ndarray, depth: np.ndarray, extrinsic: np.ndarray, K=None,
                   color: str = "blue", q=None, eef=None, finger: float = 0.04) -> np.ndarray | None:
    """Detect a colored 4cm cube's world XY using its top-face midpoint (unbiased against view angle)."""
    if rgb is None or depth is None or extrinsic is None:
        return None
    world = plus_geo.backproject(depth, extrinsic, K)
    fin = np.all(np.isfinite(world), axis=-1)
    rmask = np.zeros(depth.shape[:2], dtype=bool)
    if q is not None and len(np.asarray(q).ravel()) >= 7:
        rmask = plus_geo.robot_mask(world, np.asarray(q).ravel()[:7], eef, finger)
    cm = _color_cube_mask(rgb, color)
    m = cm & fin & ~rmask & (world[..., 2] > 0.012) & (world[..., 2] < 0.068)
    lab, n = ndimage.label(m)
    best, best_n = None, 0
    for i in range(1, n + 1):
        c = lab == i
        cnt = int(c.sum())
        if cnt > best_n:
            best_n, best = cnt, c
    if best is None or best_n < 10:
        return None
    pts = world[best]
    top = pts[pts[:, 2] > 0.037]
    if len(top) >= 5:
        return np.array([
            0.5 * (np.percentile(top[:, 0], 5) + np.percentile(top[:, 0], 95)),
            0.5 * (np.percentile(top[:, 1], 5) + np.percentile(top[:, 1], 95)),
        ], dtype=float)
    return np.median(pts[:, :2], axis=0).astype(float)


def detect_obstacles(rgb: np.ndarray, depth: np.ndarray, extrinsic: np.ndarray, K=None,
                     target_color: str = "blue", q=None, eef=None, finger: float = 0.04) -> list[dict]:
    """Detect non-target cubes and the grey button for Bump construction."""
    obs_list = []
    for c in ("red", "green", "blue"):
        if c == target_color:
            continue
        xy = detect_cube_xy(rgb, depth, extrinsic, K, color=c, q=q, eef=eef, finger=finger)
        if xy is not None:
            obs_list.append({"name": f"cube_{c}", "xy": xy, "half": np.array([0.045, 0.045, 0.055])})
    # Grey button via plus_geo
    fr = plus_geo.Frame(rgb=rgb, depth=depth, extrinsic=extrinsic, K=K, q=q, eef=eef, finger=finger)
    sc = plus_geo.detect(fr, expected_area=0.0019)
    for o in sc.objects:
        if o.colour.get("name") == "grey" and o.top > 0.020:
            obs_list.append({"name": "grey_button", "xy": np.asarray(o.xy, dtype=float),
                             "half": np.array([0.055, 0.055, 0.050])})
    return obs_list


# ----------------------------------------------------------------------------------------------- video compilation
def _tcp_series(eef: np.ndarray, joints: np.ndarray) -> np.ndarray:
    """Return (N, 3) TCP positions, filling any NaN rows from Panda FK."""
    out = np.asarray(eef[:, :3], dtype=float).copy()
    bad = ~np.all(np.isfinite(out), axis=1)
    if bad.any() and joints is not None:
        for i in np.nonzero(bad)[0]:
            if np.all(np.isfinite(joints[i, :7])):
                _, T = plus_geo.panda_fk(joints[i, :7])
                out[i] = T[:3, 3] + plus_geo.BASE_DEFAULT
    return out


def compile_video_memory(rgb_seq: np.ndarray, depth_seq: np.ndarray, eef_seq: np.ndarray,
                         gripper_seq: np.ndarray, joints_seq: np.ndarray, extrinsic: np.ndarray,
                         K=None, instruction: str = "", n_video: int | None = None) -> dict:
    """Compile conditioning video + reset frame into target cube & target pad world XY.

    Args:
        rgb_seq: (N, H, W, 3) uint8, where [:n_video] is the conditioning video and [-1] is reset.
        depth_seq: (N, H, W) depth in millimetres.
        eef_seq: (N, 6) or (N, 3) TCP pose.
        gripper_seq: (N, 2) or (N,) finger opening in metres.
        joints_seq: (N, 7) joint angles.
        extrinsic: (3, 4) front camera extrinsic (or (N, 3, 4) per-frame).
        K: (3, 3) front camera intrinsics (or None for K_DEFAULT).
        instruction: Task goal string.
        n_video: Number of conditioning video frames (defaults to len(rgb_seq) - 1).

    Returns:
        Dict with `color`, `ordinal`, `cube_xy`, `target_xy`, `pads_init`, `pads_reset`,
        `placements`, `moving_pads`, `obstacles`, `last_drop_xy`.
    """
    color, k_req = parse_instruction(instruction)
    N = len(rgb_seq)
    n_vid = (N - 1) if n_video is None else int(min(n_video, N - 1))
    r_idx = min(n_vid, N - 1)

    def ext_at(t: int) -> np.ndarray:
        e = np.asarray(extrinsic, dtype=float)
        return e[t] if e.ndim == 3 else e

    tcp = _tcp_series(eef_seq, joints_seq)
    fg = np.asarray(gripper_seq, dtype=float)
    finger = fg[:, 0] if fg.ndim == 2 else fg

    # 1. Detect initial purple target pads at t=0
    b0 = detect_purple_blobs(rgb_seq[0], depth_seq[0], ext_at(0), K)
    if len(b0) < 2:
        raise RuntimeError(f"only {len(b0)} purple target pads detected at t=0")
    pads0 = [b[0].copy() for b in b0]
    tracks = [p.copy() for p in pads0]
    n_pads = len(pads0)

    # 2. Extract cube-holding placements in chronological order from conditioning video
    cl = finger[:n_vid] < 0.025
    placements = []  # [(t_open, pad_idx)]
    last_drop_xy = None
    last_cl_end = 0
    i = 0
    while i < n_vid:
        if cl[i]:
            j = i
            while j < n_vid and cl[j]:
                j += 1
            last_cl_end = j
            if (j - i) >= 8:
                med_f = float(np.median(finger[i:j]))
                # Holding a 4cm cube gives finger ~0.018m; empty-gripper button press gives ~0.000m
                if med_f > 0.008:
                    pe = tcp[min(j, n_vid - 1), :2]
                    dists = [float(np.linalg.norm(pe - p)) for p in pads0]
                    if min(dists) < 0.055:
                        placements.append((j, int(np.argmin(dists))))
                    else:
                        last_drop_xy = pe.copy()
            i = j
        else:
            i += 1

    if not placements:
        raise RuntimeError("no cube placements onto purple pads detected in conditioning video")

    # 3. Detect and track any purple-pad swap after the last robot action
    t_track_start = min(n_vid - 1, last_cl_end + 15)
    world0 = plus_geo.backproject(depth_seq[0], ext_at(0), K)
    pad_masks0 = []
    for p in pads0:
        d2 = (world0[..., 0] - p[0]) ** 2 + (world0[..., 1] - p[1]) ** 2
        pad_masks0.append((d2 < 0.032 ** 2) & (world0[..., 2] < 0.035))
    pm_start = purple_mask(rgb_seq[t_track_start])
    base_counts = [int((pm_start & pm).sum()) for pm in pad_masks0]
    min_frac = [1.0] * n_pads
    for t in range(t_track_start, n_vid, 2):
        pm_t = purple_mask(rgb_seq[t])
        for a in range(n_pads):
            if base_counts[a] > 0:
                frac = float((pm_t & pad_masks0[a]).sum()) / base_counts[a]
                if frac < min_frac[a]:
                    min_frac[a] = frac

    moving = [a for a in range(n_pads) if min_frac[a] < 0.35]
    stationary = [a for a in range(n_pads) if a not in moving]

    if moving:
        excl = [pads0[a] for a in stationary]
        m_tracks = [pads0[a].copy() for a in moving]
        m_vels = [np.zeros(2, dtype=float) for _ in moving]
        for t in range(t_track_start, n_vid, 1):
            blobs = detect_purple_blobs(rgb_seq[t], depth_seq[t], ext_at(t), K, exclude_xy=excl)
            if not blobs:
                continue
            preds = [m_tracks[idx] + m_vels[idx] for idx in range(len(moving))]
            dets = [b[0] for b in blobs]
            cost = np.array([[float(np.linalg.norm(preds[a] - dets[b])) for b in range(len(dets))]
                             for a in range(len(moving))])
            ri, ci = linear_sum_assignment(cost)
            matched = set()
            for a, b in zip(ri, ci):
                if cost[a, b] < 0.065:
                    nv = dets[b] - m_tracks[a]
                    m_vels[a] = 0.5 * m_vels[a] + 0.5 * nv
                    m_tracks[a] = dets[b].copy()
                    matched.add(a)
            for a in range(len(moving)):
                if a not in matched:
                    m_tracks[a] = m_tracks[a] + m_vels[a]
                    m_vels[a] *= 0.85
        for idx, a in enumerate(moving):
            tracks[a] = m_tracks[idx]

    # Snap final track positions to the reset frame's detected purple pads
    det_reset = [b[0] for b in detect_purple_blobs(rgb_seq[r_idx], depth_seq[r_idx], ext_at(r_idx), K)]
    if len(det_reset) >= n_pads:
        cost = np.array([[float(np.linalg.norm(tracks[a] - det_reset[b])) for b in range(len(det_reset))]
                         for a in range(n_pads)])
        ri, ci = linear_sum_assignment(cost)
        for a, b in zip(ri, ci):
            tracks[a] = det_reset[b].copy()

    # Resolve requested ordinal target
    if k_req == -1:
        chosen_pad = placements[-1][1]
    else:
        idx_req = min(max(k_req - 1, 0), len(placements) - 1)
        chosen_pad = placements[idx_req][1]
    target_xy = tracks[chosen_pad].copy()

    # 4. Localize target cube and non-target obstacles at reset
    q_r = joints_seq[r_idx] if joints_seq is not None and np.all(np.isfinite(joints_seq[r_idx])) else None
    eef_r = eef_seq[r_idx] if eef_seq is not None and np.all(np.isfinite(eef_seq[r_idx, :3])) else None
    fg_r = float(finger[r_idx]) if np.isfinite(finger[r_idx]) else 0.04
    cube_xy = detect_cube_xy(rgb_seq[r_idx], depth_seq[r_idx], ext_at(r_idx), K,
                             color=color, q=q_r, eef=eef_r, finger=fg_r)
    if cube_xy is None:
        if last_drop_xy is not None:
            cube_xy = last_drop_xy.copy()
        else:
            raise RuntimeError(f"target {color} cube not found at reset frame")

    obstacles = detect_obstacles(rgb_seq[r_idx], depth_seq[r_idx], ext_at(r_idx), K,
                                 target_color=color, q=q_r, eef=eef_r, finger=fg_r)

    return {
        "color": color,
        "ordinal": k_req,
        "cube_xy": cube_xy,
        "target_xy": target_xy,
        "pads_init": [p.tolist() for p in pads0],
        "pads_reset": [p.tolist() for p in tracks],
        "placements": [(int(t), int(pid)) for t, pid in placements],
        "chosen_pad": int(chosen_pad),
        "moving_pads": [int(a) for a in moving],
        "min_frac": [round(float(x), 3) for x in min_frac],
        "last_drop_xy": None if last_drop_xy is None else last_drop_xy.tolist(),
        "obstacles": obstacles,
    }


# ----------------------------------------------------------------------------------------------- motion primitives
def _interp_segment(p0: np.ndarray, p1: np.ndarray, step_m: float = 0.0085, grip: float = 1.0):
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    dist = float(np.linalg.norm(p1 - p0))
    n = max(int(np.ceil(dist / max(step_m, 1e-4))), 1)
    pts = [p0 + (p1 - p0) * (k / n) for k in range(1, n + 1)]
    return pts, [float(grip)] * len(pts)


def _concat_segments(segments):
    pts, grips = [], []
    for sp, sg in segments:
        pts.extend(sp)
        grips.extend(sg)
    return np.asarray(pts, dtype=float), grips


# ----------------------------------------------------------------------------------------------- Task Field
class VpoField:
    """Staged COMPASS2 task field for `VideoPlaceOrder` with 0 runtime VLM calls."""

    STAGES = ("approach_cube", "grasp_cube", "lift_cube", "transit_to_target", "place_on_target", "done")

    def __init__(self, ctx, mem: dict):
        self.ctx = ctx
        self.log = getattr(ctx, "log", None)
        self.instruction = ctx.instruction
        self.mem = mem
        self.color = mem["color"]
        self.cube_xy = np.asarray(mem["cube_xy"], dtype=float).copy()
        self.target_xy = np.asarray(mem["target_xy"], dtype=float).copy()
        self.obstacles = list(mem.get("obstacles") or [])
        self.K = None
        if getattr(ctx, "reset", None) and ctx.reset.get("intrinsics") is not None:
            self.K = np.asarray(ctx.reset["intrinsics"], dtype=float)

        self.k = 0
        self._changed = True
        self.stage_steps = 0
        self.hold_ticks = 0
        self.empty_ticks = 0
        self.slip_ticks = 0
        self.released = False
        self.place_retries = 0

        self.retries = FailureCounter(reperceive_after=2, give_up_after=6, log=self.log)
        self._grasp_offset = np.zeros(2, dtype=float)
        self._grasp_approach = str(RETRY_OFFSETS[0])
        self._pending_forced = None
        self._place_plan_sent = False
        self._stages = self._build_stages()

    def _say(self, msg: str):
        if self.log:
            try:
                self.log(f"  vpo: {msg}")
            except Exception:          # noqa: BLE001
                pass

    def _make_bumps(self, exclude_xy: np.ndarray) -> list[Bump]:
        bumps = []
        for obs in self.obstacles:
            oxy = np.asarray(obs["xy"], dtype=float)
            if float(np.linalg.norm(oxy - exclude_xy[:2])) < 0.055:
                continue
            bumps.append(Bump(
                name=obs["name"],
                centre=np.array([oxy[0], oxy[1], 0.025], dtype=float),
                half=np.asarray(obs["half"], dtype=float),
                weight=1.0,
            ))
        return bumps

    def _build_stages(self) -> list[Stage]:
        g_cube = self.cube_xy + self._grasp_offset
        bumps_cube = self._make_bumps(g_cube)
        bumps_target = self._make_bumps(self.target_xy)
        p_approach = np.array([g_cube[0], g_cube[1], 0.140], dtype=float)
        p_grasp = np.array([g_cube[0], g_cube[1], 0.020], dtype=float)
        p_lift = np.array([g_cube[0], g_cube[1], 0.160], dtype=float)
        p_transit = np.array([self.target_xy[0], self.target_xy[1], 0.160], dtype=float)
        p_place = np.array([self.target_xy[0], self.target_xy[1], 0.020], dtype=float)
        p_done = np.array([self.target_xy[0], self.target_xy[1], 0.160], dtype=float)
        return [
            Stage("approach_cube", p_approach, [0.020, 0.020, 0.030],
                  Workspace(p_approach, 0.030, 0.180), bumps_cube,
                  prompt=self.instruction, gripper=1.0, transit_z=0.180),
            Stage("grasp_cube", p_grasp, [0.015, 0.015, 0.025],
                  Workspace(p_grasp, 0.055, 0.175, guard=0.15), bumps_cube,
                  prompt=self.instruction, gripper=1.0, transit_z=0.160),
            Stage("lift_cube", p_lift, [0.025, 0.025, 0.025],
                  Workspace(p_lift, 0.040, 0.220), [],
                  prompt=self.instruction, gripper=-1.0, transit_z=0.180),
            Stage("transit_to_target", p_transit, [0.020, 0.020, 0.030],
                  Workspace(p_transit, 0.035, 0.220), bumps_target,
                  prompt=self.instruction, gripper=-1.0, transit_z=0.180),
            Stage("place_on_target", p_place, [0.015, 0.015, 0.025],
                  Workspace(p_place, 0.045, 0.180), bumps_target,
                  prompt=self.instruction, gripper=-1.0, transit_z=0.160),
            Stage("done", p_done, [0.030, 0.030, 0.030],
                  Workspace(p_done, 0.040, 0.220), [],
                  prompt=self.instruction, gripper=1.0, transit_z=0.180),
        ]

    def _set_stage(self, k: int, reason: str, ev: list[str]):
        self.k = k
        self._changed = True
        self.stage_steps = 0
        self.hold_ticks = 0
        self.empty_ticks = 0
        self.slip_ticks = 0
        if k == 4:
            self.released = False
            self._place_plan_sent = False
        self._stages = self._build_stages()
        ev.append(f"stage -> {self.STAGES[k]} ({reason})")

    def _redetect_cube(self, o, max_jump: float = 0.08) -> bool:
        """Re-localize target cube from front RGB-D when the gripper is clear of it."""
        if getattr(o, "rgb", None) is None or getattr(o, "depth", None) is None:
            return False
        eef = np.concatenate([np.asarray(o.p, dtype=float), np.asarray(getattr(o, "rpy", np.zeros(3)), dtype=float)])
        det = detect_cube_xy(o.rgb, o.depth, o.extrinsic, self.K, color=self.color,
                             q=o.q, eef=eef, finger=float(getattr(o, "finger", 0.04)))
        if det is None:
            return False
        if float(np.linalg.norm(det - self.cube_xy)) <= max_jump:
            self.cube_xy = det.copy()
            self._stages = self._build_stages()
            return True
        return False

    # ---- runtime interface
    def stage(self) -> Stage:
        return self._stages[min(self.k, len(self._stages) - 1)]

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def gripper(self, o, cmd: float) -> float:
        name = self.STAGES[self.k]
        if name in ("lift_cube", "transit_to_target"):
            return -1.0
        if name == "done":
            return 1.0
        return cmd

    def forced_plan(self, o):
        if self._pending_forced is not None:
            plan, self._pending_forced = self._pending_forced, None
            return plan
        name = self.STAGES[self.k]
        p = np.asarray(o.p, dtype=float)
        if name == "lift_cube":
            p_hi = np.array([p[0], p[1], max(0.160, p[2] + 0.02)], dtype=float)
            pts, grips = _interp_segment(p, p_hi, step_m=0.0085, grip=-1.0)
            return {"name": "lift_cube_channel", "points": pts, "grippers": grips}
        if name == "transit_to_target":
            z_tr = max(0.160, float(p[2]))
            p_tr = np.array([self.target_xy[0], self.target_xy[1], z_tr], dtype=float)
            pts, grips = _interp_segment(p, p_tr, step_m=0.009, grip=-1.0)
            return {"name": "transit_to_target_channel", "points": pts, "grippers": grips}
        if name == "place_on_target" and not self._place_plan_sent:
            self._place_plan_sent = True
            z_hi = max(0.155, float(p[2]))
            p_top = np.array([self.target_xy[0], self.target_xy[1], z_hi], dtype=float)
            p_low = np.array([self.target_xy[0], self.target_xy[1], 0.020], dtype=float)
            segs = [
                _interp_segment(p, p_top, step_m=0.009, grip=-1.0),
                _interp_segment(p_top, p_low, step_m=0.008, grip=-1.0),
                ([p_low.copy()] * 4, [-1.0] * 4),
                ([p_low.copy()] * 12, [1.0] * 12),
                _interp_segment(p_low, p_top, step_m=0.009, grip=1.0),
            ]
            pts, grips = _concat_segments(segs)
            return {"name": "place_and_release", "points": pts, "grippers": grips}
        if name == "done":
            p_hold = np.array([self.target_xy[0], self.target_xy[1], 0.160], dtype=float)
            pts, grips = _interp_segment(p, p_hold, step_m=0.009, grip=1.0)
            if len(pts) < 16:
                pad = 16 - len(pts)
                pts = list(pts) + [p_hold.copy()] * pad
                grips = list(grips) + [1.0] * pad
            return {"name": "done_hold", "points": np.asarray(pts, dtype=float), "grippers": grips}
        return None

    def before_query(self, o):
        ev = []
        if self.STAGES[self.k] == "approach_cube" and float(o.p[2]) > 0.10:
            if self._redetect_cube(o, max_jump=0.05):
                ev.append(f"refined cube_xy={np.round(self.cube_xy, 3).tolist()}")
        return ev

    def update(self, o):
        ev = []
        self.stage_steps += 1
        name = self.STAGES[self.k]
        p = np.asarray(o.p, dtype=float)
        finger = float(getattr(o, "finger", 0.04))
        cmd_g = float(getattr(o, "cmd_gripper", 1.0))

        if name == "approach_cube":
            g_xy = self.cube_xy + self._grasp_offset
            if float(np.linalg.norm(p[:2] - g_xy)) < 0.022 and p[2] < 0.165:
                self._redetect_cube(o, max_jump=0.05)
                self._set_stage(1, "aligned above target cube", ev)
            elif self.stage_steps > 120:
                self._set_stage(1, "approach timeout -> hand to policy workspace", ev)

        elif name == "grasp_cube":
            if cmd_g < 0 and 0.007 <= finger <= 0.030:
                self.hold_ticks += 1
                self.empty_ticks = 0
            elif cmd_g < 0 and finger < 0.006:
                self.empty_ticks += 1
                self.hold_ticks = 0
            else:
                self.hold_ticks = 0
                self.empty_ticks = 0

            if self.hold_ticks >= 4:
                self.retries.success("grasp")
                self._set_stage(2, f"grasped cube (finger={finger:.4f})", ev)
            elif self.empty_ticks >= 6:
                act = self.retries.fail("grasp", approach=self._grasp_approach, why="empty_close")
                nxt = self.retries.next_approach("grasp", RETRY_OFFSETS)
                if nxt is not None:
                    self._grasp_offset = np.asarray(nxt, dtype=float)
                    self._grasp_approach = str(nxt)
                self._redetect_cube(o, max_jump=0.08)
                g_xy = self.cube_xy + self._grasp_offset
                p_up = np.array([g_xy[0], g_xy[1], 0.140], dtype=float)
                segs = [
                    ([p.copy()] * 6, [1.0] * 6),
                    _interp_segment(p, p_up, step_m=0.010, grip=1.0),
                ]
                pts, grips = _concat_segments(segs)
                self._pending_forced = {"name": "retry_open_and_lift", "points": pts, "grippers": grips}
                self.empty_ticks = 0
                self.stage_steps = 0
                self._changed = True
                self._stages = self._build_stages()
                ev.append(f"empty close -> {act} offset={self._grasp_offset.round(3).tolist()}")
            elif self.stage_steps >= 90:
                act = self.retries.fail("grasp", approach=self._grasp_approach, why="hover_timeout")
                self._redetect_cube(o, max_jump=0.08)
                g_xy = self.cube_xy + self._grasp_offset
                if self.retries.count("grasp") >= 2:
                    # Fallback contact grasp primitive (respects COMPASS_FIELD_CONTACT)
                    p_hi = np.array([g_xy[0], g_xy[1], max(0.125, float(p[2]))], dtype=float)
                    p_lo = np.array([g_xy[0], g_xy[1], 0.019], dtype=float)
                    segs = [
                        _interp_segment(p, p_hi, step_m=0.010, grip=1.0),
                        _interp_segment(p_hi, p_lo, step_m=0.008, grip=1.0),
                        ([p_lo.copy()] * 14, [-1.0] * 14),
                    ]
                    pts, grips = _concat_segments(segs)
                    self._pending_forced = {"name": "field contact grasp", "points": pts, "grippers": grips}
                    ev.append(f"hover timeout -> {act} (field contact grasp)")
                else:
                    nxt = self.retries.next_approach("grasp", RETRY_OFFSETS)
                    if nxt is not None:
                        self._grasp_offset = np.asarray(nxt, dtype=float)
                        self._grasp_approach = str(nxt)
                    p_up = np.array([self.cube_xy[0] + self._grasp_offset[0],
                                     self.cube_xy[1] + self._grasp_offset[1], 0.140], dtype=float)
                    pts, grips = _interp_segment(p, p_up, step_m=0.010, grip=1.0)
                    self._pending_forced = {"name": "retry_recenter", "points": pts, "grippers": grips}
                    ev.append(f"hover timeout -> {act} offset={self._grasp_offset.round(3).tolist()}")
                self.stage_steps = 0
                self._changed = True
                self._stages = self._build_stages()

        elif name == "lift_cube":
            if finger < 0.006:
                self.slip_ticks += 1
            else:
                self.slip_ticks = 0
            if self.slip_ticks >= 4:
                self.retries.fail("lift", why="slip")
                self._redetect_cube(o, max_jump=0.25)
                self._set_stage(0, "cube slipped during lift", ev)
            elif p[2] >= 0.142:
                self._set_stage(3, f"lifted to z={p[2]:.3f}", ev)

        elif name == "transit_to_target":
            if finger < 0.006:
                self.slip_ticks += 1
            else:
                self.slip_ticks = 0
            if self.slip_ticks >= 4:
                self.retries.fail("transit", why="slip")
                self._redetect_cube(o, max_jump=0.35)
                self._set_stage(0, "cube slipped during transit", ev)
            elif float(np.linalg.norm(p[:2] - self.target_xy)) < 0.015:
                self._set_stage(4, "aligned over target pad", ev)

        elif name == "place_on_target":
            if cmd_g > 0 and finger > 0.032 and p[2] < 0.060:
                self.released = True
            if self.released and p[2] >= 0.135:
                self._set_stage(5, "placed cube and retreated", ev)
            elif self.stage_steps > 110:
                self._set_stage(5, "place timeout -> done", ev)

        elif name == "done":
            if self.stage_steps == 25 and self.place_retries < 2:
                eef = np.concatenate([p, np.asarray(getattr(o, "rpy", np.zeros(3)), dtype=float)])
                det = detect_cube_xy(getattr(o, "rgb", None), getattr(o, "depth", None),
                                     getattr(o, "extrinsic", None), self.K, color=self.color,
                                     q=o.q, eef=eef, finger=finger)
                if det is not None and float(np.linalg.norm(det - self.target_xy)) > 0.055:
                    self.place_retries += 1
                    self.cube_xy = det.copy()
                    self._grasp_offset = np.zeros(2, dtype=float)
                    self._set_stage(0, f"cube not on target (dist={np.linalg.norm(det - self.target_xy):.3f}m) -> retry", ev)

        return ev

    def ledger(self) -> dict:
        return {
            "stage": self.stage().name,
            "color": self.color,
            "ordinal": self.mem["ordinal"],
            "cube_xy": np.round(self.cube_xy, 4).tolist(),
            "target_xy": np.round(self.target_xy, 4).tolist(),
            "chosen_pad": self.mem["chosen_pad"],
            "moving_pads": self.mem["moving_pads"],
            "placements": self.mem["placements"],
            "retries": self.retries.summary(),
            "place_retries": self.place_retries,
            "model_calls": 0,
        }


# ----------------------------------------------------------------------------------------------- build_plus
def build_plus(ctx) -> VpoField:
    """Build `VpoField` from `ctx.dump / 'demo.npz'` and `ctx.reset` with 0 VLM calls."""
    npz_path = Path(ctx.dump) / "demo.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"missing conditioning video dump: {npz_path}")
    data = np.load(npz_path)
    rgb = data["rgb"]
    depth = data["depth"]
    eef = data["eef"]
    gripper = data["gripper"]
    joints = data["joints"]

    ext = np.asarray(ctx.reset["extrinsic"], dtype=float)
    K = ctx.reset.get("intrinsics")
    K = None if K is None else np.asarray(K, dtype=float)

    mem = compile_video_memory(
        rgb_seq=rgb,
        depth_seq=depth,
        eef_seq=eef,
        gripper_seq=gripper,
        joints_seq=joints,
        extrinsic=ext,
        K=K,
        instruction=ctx.instruction,
        n_video=ctx.video_len,
    )
    if getattr(ctx, "log", None):
        ctx.log(f"vpo compiled (0 VLM calls): color={mem['color']} ord={mem['ordinal']} "
                f"cube={np.round(mem['cube_xy'], 3).tolist()} target={np.round(mem['target_xy'], 3).tolist()} "
                f"placements={mem['placements']} moving_pads={mem['moving_pads']}")
    return VpoField(ctx, mem)
