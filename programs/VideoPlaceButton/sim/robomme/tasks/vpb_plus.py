"""Compass2 Tier-1 (zero-VLM, geometry-first) task field for RoboMME `VideoPlaceButton`.

Task summary:
  The conditioning video demonstrates picking up a coloured cube (red/green/blue), placing it on a
  purple circular target, pressing the grey button, moving the cube to another purple target, and
  returning the cube to its starting spot. In hard episodes, two purple targets smoothly swap
  positions on the table after the robot retracts at the end of the conditioning video.
  The instruction asks to place the named coloured cube on the target visited right before or
  right after the button was pressed.

Zero runtime VLM calls:
  1. Reset scene perception (`plus_geo.detect(..., expected_area=0.0019)`) locates all purple
     targets, the grey button, and all cubes (splitting touching cubes cleanly).
  2. Conditioning video compilation extracts pick/place/button dips from TCP + gripper telemetry,
     identifies the queried target slot relative to the button press, and tracks post-demo target
     swaps via slot-vacancy detection (exact 2-way swap + velocity-predicted Hungarian fallback for
     >= 3 moving targets).
  3. Execution stage machine uses channel-potential + non-target bumps for transit/approach, hands
     contact grasping to frozen `pi0.5` inside a tight distractor-aware `Workspace W_k` with the
     original RoboMME prompt phrasing, recovers from misses via `FailureCounter` + live RGB-D
     re-localization, and executes smooth lift/transit/lower/release/retreat to the remembered
     target.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from field import Bump, Stage, Workspace
from tasks import plus_geo
from tasks.plus_retry import FailureCounter
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="VideoPlaceButton",
    build_plus="tasks.vpb_plus:build_plus",
    robot="gripper",
    skill=None,
    opts={"max_model_calls": 0},
)

# Geometry constants measured across the 25 training demonstrations
CUBE_EXPECTED_AREA = 0.0019   # m^2 (~19 cm^2 for a 4 cm cube)
APPROACH_Z = 0.110            # m; hover height over target cube before handing to pi0.5
TRANSIT_Z = 0.160             # m; safe transit height while carrying cube
PLACE_Z = 0.022               # m; gentle putdown height on 8 mm target pad
RETREAT_Z = 0.165             # m; post-release retreat height
GRASP_Z_FALLBACK = 0.019      # m; contact-grasp fallback height if pi0.5 fails 4x

FINGER_HOLD_MIN = 0.011       # m; lower bound for holding a 4 cm cube (measured ~0.018 m)
FINGER_HOLD_MAX = 0.028       # m; upper bound for holding a 4 cm cube
FINGER_EMPTY_MAX = 0.009      # m; closed empty gripper (< 0.009 m)
FINGER_OPEN_MIN = 0.034       # m; open gripper (~0.040 m)

RETRY_OFFSETS = [
    (0.000, 0.000),
    (-0.007, 0.000),
    (0.007, 0.000),
    (0.000, -0.007),
    (0.000, 0.007),
]


# ----------------------------------------------------------------------------------------------- parsing & perception
def parse_instruction(instruction: str) -> tuple[str, str]:
    """Parse (cube_color, relation) from a VideoPlaceButton instruction string.

    Returns:
        (cube_color in {'red', 'green', 'blue'}, relation in {'before', 'after'}).
    """
    text = (instruction or "").lower()
    m_col = re.search(r"\b(red|green|blue)\s+cube\b", text)
    if m_col:
        color = m_col.group(1)
    else:
        color = next((c for c in ("red", "green", "blue") if c in text), "red")

    m_rel = re.search(r"\b(before|after)\s+the\s+button\b", text)
    if m_rel:
        rel = m_rel.group(1)
    elif "before" in text:
        rel = "before"
    else:
        rel = "after"
    return color, rel


def _color_mask(rgb: np.ndarray, color: str) -> np.ndarray:
    r = rgb[..., 0].astype(np.int16)
    g = rgb[..., 1].astype(np.int16)
    b = rgb[..., 2].astype(np.int16)
    if color == "red":
        return (r > g + 45) & (r > b + 45) & (r > 90)
    if color == "green":
        return (g > r + 45) & (g > b + 45) & (g > 90)
    if color == "blue":
        return (b > r + 45) & (b > g + 45) & (b > 90)
    return np.zeros(rgb.shape[:2], dtype=bool)


def _purple_world_pts(rgb: np.ndarray, depth: np.ndarray, extrinsic: np.ndarray, K=None) -> np.ndarray:
    """World XY coordinates (N, 2) of purple target pixels at table-pad height (3-14 mm)."""
    world = plus_geo.backproject(depth, extrinsic, K)
    z = world[..., 2]
    ok = (
        np.all(np.isfinite(world), axis=-1)
        & (z > 0.003) & (z < 0.014)
        & (world[..., 0] > -0.35) & (world[..., 0] < 0.35)
        & (world[..., 1] > -0.35) & (world[..., 1] < 0.35)
    )
    r = rgb[..., 0].astype(np.int16)
    g = rgb[..., 1].astype(np.int16)
    b = rgb[..., 2].astype(np.int16)
    purp = ok & (b > g + 25) & (r > g + 15)
    return world[purp, :2]


def _detect_purple_targets_direct(rgb: np.ndarray, depth: np.ndarray, extrinsic: np.ndarray, K=None) -> list[np.ndarray]:
    """Direct purple-pixel clustering at pad height (used for swap tracking & fallback)."""
    world = plus_geo.backproject(depth, extrinsic, K)
    z = world[..., 2]
    ok = (
        np.all(np.isfinite(world), axis=-1)
        & (z > 0.003) & (z < 0.014)
        & (world[..., 0] > -0.35) & (world[..., 0] < 0.35)
        & (world[..., 1] > -0.35) & (world[..., 1] < 0.35)
    )
    r = rgb[..., 0].astype(np.int16)
    g = rgb[..., 1].astype(np.int16)
    b = rgb[..., 2].astype(np.int16)
    purp = ok & (b > g + 25) & (r > g + 15)
    purp_d = ndimage.binary_dilation(purp, iterations=1)
    lab, n = ndimage.label(purp_d)
    pts = []
    for i in range(1, n + 1):
        m = (lab == i) & purp
        if m.sum() >= 15:
            pts.append(np.median(world[m, :2], axis=0))
    return pts


def _fallback_cube_xy(rgb: np.ndarray, depth: np.ndarray, extrinsic: np.ndarray, K, color: str,
                      plane=(0.0, 0.0, 0.0)) -> np.ndarray | None:
    """Color-gated top-face fallback if a cube was merged with a neighbour in plus_geo."""
    world = plus_geo.backproject(depth, extrinsic, K)
    fin = np.all(np.isfinite(world), axis=-1)
    h = world[..., 2] - (plane[0] * world[..., 0] + plane[1] * world[..., 1] + plane[2])
    m = (
        fin
        & (h > 0.030) & (h < 0.055)
        & (world[..., 0] > -0.35) & (world[..., 0] < 0.35)
        & (world[..., 1] > -0.35) & (world[..., 1] < 0.35)
        & _color_mask(rgb, color)
    )
    if int(m.sum()) < 8:
        return None
    lab, n = ndimage.label(m)
    best_i = max(range(1, n + 1), key=lambda i: int((lab == i).sum()))
    sel = lab == best_i
    if int(sel.sum()) < 8:
        return None
    return np.median(world[sel, :2], axis=0)


def parse_scene(rgb: np.ndarray, depth: np.ndarray, extrinsic: np.ndarray, K=None,
                q=None, eef=None, finger: float = 0.04) -> dict:
    """Segment a front RGB-D frame into cubes, purple targets, and grey button."""
    fr = plus_geo.Frame(
        rgb=np.asarray(rgb),
        depth=np.asarray(depth),
        extrinsic=np.asarray(extrinsic, dtype=float),
        K=None if K is None else np.asarray(K, dtype=float),
        q=None if q is None else np.asarray(q, dtype=float)[:7],
        eef=None if eef is None else np.asarray(eef, dtype=float),
        finger=float(finger if finger is not None else 0.04),
        cam="front",
    )
    sc = plus_geo.detect(fr, expected_area=CUBE_EXPECTED_AREA)
    cubes = []
    targets = []
    buttons = []
    for o in sc.objects:
        if 0.032 < o.top < 0.058 and 0.0008 < o.area < 0.0035:
            cubes.append(o)
        elif o.top < 0.015 and o.area > 0.0028:
            targets.append(o)
        elif 0.020 < o.top < 0.045 and o.area >= 0.0035:
            buttons.append(o)

    if len(targets) < 2 and rgb is not None:
        direct = _detect_purple_targets_direct(rgb, depth, extrinsic, K)
        if len(direct) > len(targets):
            targets = [
                plus_geo.GeoObject(
                    id=i + 1, xy=[float(p[0]), float(p[1])], top=0.008, area=0.005,
                    length=0.08, width=0.08, yaw=0.0, shape="round", kind="object",
                    n_cells=300, pixel=[0.0, 0.0], bbox=[0, 0, 0, 0], n_pixels=100,
                    colour={"name": "purple", "rgb": [187, 90, 224], "h": 285.0, "s": 0.6, "v": 0.88, "achromatic": False},
                )
                for i, p in enumerate(direct)
            ]

    return {"scene": sc, "cubes": cubes, "targets": targets, "buttons": buttons}


def locate_cube_xy(rgb: np.ndarray, depth: np.ndarray, extrinsic: np.ndarray, K,
                   color: str, q=None, eef=None, finger: float = 0.04) -> tuple[np.ndarray | None, list[np.ndarray]]:
    """Locate the named-colour cube and all non-target cubes from a front RGB-D frame."""
    parsed = parse_scene(rgb, depth, extrinsic, K=K, q=q, eef=eef, finger=finger)
    target_xy = None
    others = []
    for c in parsed["cubes"]:
        if c.colour.get("name") == color and target_xy is None:
            target_xy = np.array(c.xy, dtype=float)
        else:
            others.append(np.array(c.xy, dtype=float))
    if target_xy is None and rgb is not None:
        fb = _fallback_cube_xy(rgb, depth, extrinsic, K, color, parsed["scene"].plane)
        if fb is not None:
            target_xy = fb
    return target_xy, others


# ----------------------------------------------------------------------------------------------- video memory compiler
@dataclass
class EpisodeMemory:
    cube_color: str
    relation: str
    cube_xy: np.ndarray
    target_xy: np.ndarray
    button_xy: np.ndarray | None
    non_target_xys: list = field(default_factory=list)
    targets_all: list = field(default_factory=list)
    selected_slot_before_swap: int = -1
    movers: list = field(default_factory=list)
    vacant_counts: list = field(default_factory=list)
    events: list = field(default_factory=list)


def _extract_tcp_and_finger(eef: np.ndarray, joints: np.ndarray, gripper: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (tcp_xyz (n, 3), finger (n,)) for the conditioning video, falling back to FK if eef is NaN."""
    tcp = np.asarray(eef[:n, :3], dtype=float).copy()
    bad = ~np.all(np.isfinite(tcp), axis=1)
    if bad.any() and joints is not None and len(joints) >= n:
        for i in np.nonzero(bad)[0]:
            q = np.asarray(joints[i], dtype=float)
            if np.all(np.isfinite(q[:7])):
                _, T = plus_geo.panda_fk(q[:7])
                tcp[i] = T[:3, 3] + plus_geo.BASE_DEFAULT
    g = np.asarray(gripper[:n], dtype=float)
    f0 = g[:, 0].copy() if g.ndim == 2 else g.ravel()[:n].copy()
    if np.isfinite(f0).any() and np.nanmax(f0) > 0.05:
        f0 = 0.04 * f0
    return tcp, f0


def _track_multi_movers(rgb_seq, depth_seq, extrinsic, K, slots: list[np.ndarray], movers: list[int],
                        t_start: int, t_end: int) -> dict[int, np.ndarray]:
    """Frame-by-frame velocity-predicted Hungarian tracker restricted to >=3 moving targets."""
    stationary = [slots[i] for i in range(len(slots)) if i not in movers]
    tracks = [slots[i].copy() for i in movers]
    vels = [np.zeros(2) for _ in movers]
    n_m = len(movers)

    for t in range(t_start, t_end + 1):
        pts = _detect_purple_targets_direct(rgb_seq[t], depth_seq[t], extrinsic, K)
        # Filter out detections sitting on stationary slots
        mpts = [p for p in pts if all(np.linalg.norm(p - s) > 0.042 for s in stationary)]
        preds = [tracks[i] + vels[i] for i in range(n_m)]
        if len(mpts) < n_m:
            for i in range(n_m):
                if np.linalg.norm(vels[i]) > 0.0015:
                    tracks[i] = preds[i]
            continue
        cost = np.linalg.norm(np.array(preds)[:, None, :] - np.array(mpts)[None, :, :], axis=2)
        ri, ci = linear_sum_assignment(cost)
        for r, c in zip(ri, ci):
            if cost[r, c] < 0.055:
                new_p = mpts[c]
                vels[r] = 0.4 * vels[r] + 0.6 * (new_p - tracks[r])
                tracks[r] = new_p

    mover_slots = [slots[i] for i in movers]
    cost_end = np.linalg.norm(np.array(tracks)[:, None, :] - np.array(mover_slots)[None, :, :], axis=2)
    ri, ci = linear_sum_assignment(cost_end)
    return {movers[r]: mover_slots[c] for r, c in zip(ri, ci)}


def compile_episode_memory(rgb_seq: np.ndarray, depth_seq: np.ndarray, eef_seq: np.ndarray,
                           gripper_seq: np.ndarray, joints_seq: np.ndarray, n_demo: int,
                           extrinsic: np.ndarray, K, instruction: str) -> EpisodeMemory:
    """Compile conditioning video + reset frame into explicit episode memory (0 VLM calls)."""
    cube_color, relation = parse_instruction(instruction)
    ext = np.asarray(extrinsic, dtype=float)
    K_mat = plus_geo.K_DEFAULT if K is None else np.asarray(K, dtype=float)

    # 1. Parse clean reset frame (index n_demo, or last available frame)
    reset_idx = min(n_demo, len(rgb_seq) - 1)
    q_reset = joints_seq[reset_idx] if joints_seq is not None and len(joints_seq) > reset_idx else None
    eef_reset = eef_seq[reset_idx] if eef_seq is not None and len(eef_seq) > reset_idx else None
    g_reset = gripper_seq[reset_idx] if gripper_seq is not None and len(gripper_seq) > reset_idx else 0.04
    f_reset = float(np.asarray(g_reset).ravel()[0])
    if f_reset > 0.05:
        f_reset *= 0.04

    parsed = parse_scene(rgb_seq[reset_idx], depth_seq[reset_idx], ext, K=K_mat,
                         q=q_reset, eef=eef_reset, finger=f_reset)
    targets = [np.array(o.xy, dtype=float) for o in parsed["targets"]]
    if not targets:
        raise RuntimeError("no purple targets detected on reset frame")

    btn_xy = np.array(parsed["buttons"][0].xy, dtype=float) if parsed["buttons"] else None

    cube_xy = None
    non_target_xys = []
    for c in parsed["cubes"]:
        if c.colour.get("name") == cube_color and cube_xy is None:
            cube_xy = np.array(c.xy, dtype=float)
        else:
            non_target_xys.append(np.array(c.xy, dtype=float))
    if cube_xy is None:
        cube_xy = _fallback_cube_xy(rgb_seq[reset_idx], depth_seq[reset_idx], ext, K_mat,
                                    cube_color, parsed["scene"].plane)
    if cube_xy is None:
        raise RuntimeError(f"target {cube_color} cube not detected on reset frame")

    # 2. Extract conditioning-video dip events (PICK / PLACE / BUTTON)
    if n_demo <= 5:
        raise RuntimeError(f"conditioning video too short ({n_demo} frames)")
    dtcp, df = _extract_tcp_and_finger(eef_seq, joints_seq, gripper_seq, n_demo)
    low = dtcp[:, 2] < 0.085
    events = []
    in_low = False
    s0 = 0
    last_dip_end = 0
    for i, v in enumerate(low):
        if v and not in_low:
            in_low, s0 = True, i
        elif not v and in_low:
            in_low = False
            if i - s0 < 3:
                continue
            seg_z = dtcp[s0:i, 2]
            if float(seg_z.min()) >= 0.065:
                continue
            last_dip_end = i
            bi = s0 + int(np.argmin(seg_z))
            bp = dtcp[bi, :3]
            fs = float(df[max(0, s0 - 3)])
            fe = float(df[min(n_demo - 1, i + 3)])
            fmin = float(df[s0:i].min())
            d_btn = float(np.linalg.norm(bp[:2] - btn_xy)) if btn_xy is not None else 9.9
            t_dists = sorted((float(np.linalg.norm(bp[:2] - t)), idx) for idx, t in enumerate(targets))
            near_t_dist, near_t_idx = t_dists[0]
            if d_btn < 0.060 and (fmin < 0.012 or d_btn < near_t_dist):
                etype, tid = "BUTTON", -1
            elif fs < 0.028 and fe > 0.032:
                etype = "PLACE"
                tid = near_t_idx if near_t_dist < 0.055 else -1
            elif fs > 0.032 and fe < 0.028:
                etype = "PICK"
                tid = near_t_idx if near_t_dist < 0.055 else -1
            elif fmin < 0.008 and d_btn < 0.080:
                etype, tid = "BUTTON", -1
            else:
                etype = "OTHER"
                tid = near_t_idx if near_t_dist < 0.055 else -1
            events.append({"t": bi, "type": etype, "target": tid, "xy": bp[:2].round(4).tolist()})
    if in_low and n_demo - s0 >= 3 and float(dtcp[s0:n_demo, 2].min()) < 0.065:
        last_dip_end = n_demo

    # 3. Select queried target slot relative to button press
    btn_idxs = [idx for idx, e in enumerate(events) if e["type"] == "BUTTON"]
    if not btn_idxs:
        raise RuntimeError(f"no button press found in conditioning video (events={events})")
    bi_ev = btn_idxs[0]

    sel_idx = -1
    if relation == "before":
        cands = [e for e in events[:bi_ev] if e["type"] == "PLACE" and e["target"] >= 0]
        if not cands:
            cands = [e for e in events[:bi_ev] if e["target"] >= 0]
        if cands:
            sel_idx = cands[-1]["target"]
    else:
        cands = [e for e in events[bi_ev + 1:] if e["type"] == "PLACE" and e["target"] >= 0]
        if not cands:
            cands = [e for e in events[bi_ev + 1:] if e["target"] >= 0]
        if cands:
            sel_idx = cands[0]["target"]

    if sel_idx < 0:
        raise RuntimeError(f"no target visit found {relation} button press (events={events})")

    # 4. Track post-demo target swaps (hard difficulty) via slot-vacancy detection
    t_scan_start = last_dip_end
    while t_scan_start < n_demo and dtcp[t_scan_start, 2] < 0.16:
        t_scan_start += 1
    vacant_counts = [0] * len(targets)
    if t_scan_start < n_demo - 4:
        for t in range(t_scan_start, n_demo, 2):
            ppts = _purple_world_pts(rgb_seq[t], depth_seq[t], ext, K_mat)
            for idx, txy in enumerate(targets):
                if len(ppts) == 0:
                    vacant_counts[idx] += 1
                else:
                    n_near = int((np.linalg.norm(ppts - txy, axis=1) < 0.035).sum())
                    if n_near < 15:
                        vacant_counts[idx] += 1

    final_pos = {i: targets[i].copy() for i in range(len(targets))}
    movers = [i for i, c in enumerate(vacant_counts) if c >= 5]
    if len(movers) == 2:
        a, b = movers
        final_pos[a], final_pos[b] = final_pos[b], final_pos[a]
    elif len(movers) >= 3:
        tracked = _track_multi_movers(rgb_seq, depth_seq, ext, K_mat, targets, movers,
                                      t_scan_start, min(n_demo, len(rgb_seq) - 1))
        final_pos.update(tracked)

    target_xy = final_pos[sel_idx]
    return EpisodeMemory(
        cube_color=cube_color,
        relation=relation,
        cube_xy=cube_xy,
        target_xy=target_xy,
        button_xy=btn_xy,
        non_target_xys=non_target_xys,
        targets_all=targets,
        selected_slot_before_swap=sel_idx,
        movers=movers,
        vacant_counts=vacant_counts,
        events=events,
    )


# ----------------------------------------------------------------------------------------------- helpers
def _interp_points(p0: np.ndarray, p1: np.ndarray, step: float = 0.010, min_n: int = 2) -> np.ndarray:
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    dist = float(np.linalg.norm(p1 - p0))
    n = max(min_n, int(np.ceil(dist / max(step, 1e-4))))
    ts = np.linspace(0.0, 1.0, n + 1)[1:]
    return p0[None] + ts[:, None] * (p1 - p0)[None]


# ----------------------------------------------------------------------------------------------- task field
class VideoPlaceButtonField:
    """Stage-machine task field for VideoPlaceButton."""

    def __init__(self, ctx, mem: EpisodeMemory):
        self.ctx = ctx
        self.log = ctx.log
        self.mem = mem
        self.instruction = ctx.instruction

        self.cube_xy = mem.cube_xy.copy()
        self.target_xy = mem.target_xy.copy()
        self.button_xy = None if mem.button_xy is None else mem.button_xy.copy()
        self.non_target_xys = [p.copy() for p in mem.non_target_xys]

        self.retry = FailureCounter(reperceive_after=2, give_up_after=4, log=ctx.log)
        self._offset = np.zeros(2, dtype=float)
        self._state = "approach"
        self._changed = True
        self._stage_steps = 0
        self._grasp_hold_steps = 0
        self._empty_close_steps = 0
        self._drop_steps = 0
        self._place_attempts = 0
        self._contact_done = False
        self._forced_sent_in_state = False

        self._stage_obj = self._build_stage()

    # ---- stage construction
    def _non_target_bumps(self) -> list[Bump]:
        bumps = []
        for idx, p in enumerate(self.non_target_xys):
            bumps.append(Bump(f"cube_{idx}", np.array([p[0], p[1], 0.022]), np.array([0.026, 0.026, 0.042]), weight=1.0))
        if self.button_xy is not None:
            bumps.append(Bump("button", np.array([self.button_xy[0], self.button_xy[1], 0.020]),
                              np.array([0.042, 0.042, 0.040]), weight=1.0))
        return bumps

    def _grasp_workspace_radius(self) -> float:
        dists = [float(np.linalg.norm(self.cube_xy - p)) for p in self.non_target_xys]
        if self.button_xy is not None:
            dists.append(float(np.linalg.norm(self.cube_xy - self.button_xy)) - 0.015)
        if not dists:
            return 0.070
        return float(np.clip(min(dists) - 0.022, 0.032, 0.070))

    def _build_stage(self) -> Stage:
        cx, cy = float(self.cube_xy[0] + self._offset[0]), float(self.cube_xy[1] + self._offset[1])
        tx, ty = float(self.target_xy[0]), float(self.target_xy[1])
        if self._state == "approach":
            g = np.array([cx, cy, APPROACH_Z])
            return Stage("approach", g, [0.015, 0.015, 0.020], Workspace(g, 0.015, APPROACH_Z + 0.02),
                         self._non_target_bumps(), prompt=self.instruction, gripper=1.0, transit_z=0.18)
        if self._state == "grasp":
            g = np.array([cx, cy, 0.020])
            rad = self._grasp_workspace_radius()
            return Stage("grasp", g, [0.020, 0.020, 0.030], Workspace(np.array([cx, cy, 0.0]), rad, 0.16, guard=0.50),
                         self._non_target_bumps(), prompt=self.instruction, gripper=None, transit_z=0.18)
        if self._state == "contact_grasp":
            g = np.array([cx, cy, GRASP_Z_FALLBACK])
            return Stage("contact_grasp", g, [0.015, 0.015, 0.020], Workspace(g, 0.015, 0.16),
                         self._non_target_bumps(), prompt=self.instruction, gripper=-1.0, transit_z=0.18)
        if self._state == "retract_retry":
            g = np.array([cx, cy, TRANSIT_Z])
            return Stage("retract_retry", g, [0.020, 0.020, 0.020], Workspace(g, 0.020, 0.25),
                         [], prompt=self.instruction, gripper=1.0, transit_z=0.18)
        if self._state == "lift":
            g = np.array([cx, cy, TRANSIT_Z])
            return Stage("lift", g, [0.020, 0.020, 0.015], Workspace(g, 0.015, 0.25),
                         [], prompt=self.instruction, gripper=-1.0, transit_z=TRANSIT_Z)
        if self._state == "transit":
            g = np.array([tx, ty, TRANSIT_Z])
            return Stage("transit", g, [0.015, 0.015, 0.015], Workspace(g, 0.015, 0.25),
                         [], prompt=self.instruction, gripper=-1.0, transit_z=TRANSIT_Z)
        if self._state == "lower":
            g = np.array([tx, ty, PLACE_Z])
            return Stage("lower", g, [0.015, 0.015, 0.015], Workspace(g, 0.015, 0.20),
                         [], prompt=self.instruction, gripper=-1.0, transit_z=TRANSIT_Z)
        if self._state == "release":
            g = np.array([tx, ty, PLACE_Z])
            return Stage("release", g, [0.015, 0.015, 0.015], Workspace(g, 0.015, 0.20),
                         [], prompt=self.instruction, gripper=1.0, transit_z=TRANSIT_Z)
        if self._state == "retreat":
            g = np.array([tx, ty, RETREAT_Z])
            return Stage("retreat", g, [0.020, 0.020, 0.020], Workspace(g, 0.020, 0.25),
                         [], prompt=self.instruction, gripper=1.0, transit_z=RETREAT_Z)
        # done
        g = np.array([tx, ty, RETREAT_Z])
        return Stage("done", g, [0.030, 0.030, 0.030], Workspace(g, 0.030, 0.30),
                     [], prompt=self.instruction, gripper=1.0, transit_z=RETREAT_Z)

    def _enter(self, new_state: str) -> None:
        self._state = new_state
        self._changed = True
        self._stage_steps = 0
        self._grasp_hold_steps = 0
        self._empty_close_steps = 0
        self._drop_steps = 0
        self._forced_sent_in_state = False
        self._stage_obj = self._build_stage()

    def _relocalize_cube(self, o) -> bool:
        """Re-localize the target cube from the live front RGB-D frame when the arm is raised."""
        if o.rgb is None or o.depth is None or o.extrinsic is None:
            return False
        K = self.ctx.reset.get("intrinsics") if isinstance(self.ctx.reset, dict) else None
        eef = np.concatenate([np.asarray(o.p, dtype=float), np.asarray(o.rpy, dtype=float)])
        new_xy, others = locate_cube_xy(o.rgb, o.depth, o.extrinsic, K, self.mem.cube_color,
                                        q=o.q, eef=eef, finger=o.finger)
        if new_xy is not None:
            self.cube_xy = new_xy
            if others:
                self.non_target_xys = others
            return True
        return False

    # ---- runtime interface
    def stage(self) -> Stage:
        return self._stage_obj

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def gripper(self, o, cmd: float) -> float:
        if self._state in ("lift", "transit", "lower"):
            return -1.0
        if self._state in ("approach", "retract_retry", "release", "retreat", "done"):
            return 1.0
        return cmd

    def forced_plan(self, o):
        if self._forced_sent_in_state:
            return None
        p = np.asarray(o.p, dtype=float)
        cx, cy = float(self.cube_xy[0] + self._offset[0]), float(self.cube_xy[1] + self._offset[1])
        tx, ty = float(self.target_xy[0]), float(self.target_xy[1])

        if self._state == "retract_retry":
            self._forced_sent_in_state = True
            goal = np.array([p[0], p[1], max(TRANSIT_Z, p[2] + 0.04)])
            pts = _interp_points(p, goal, step=0.010, min_n=8)
            return {"name": "retract for retry", "points": pts, "grippers": [1.0] * len(pts)}

        if self._state == "contact_grasp":
            self._forced_sent_in_state = True
            p_above = np.array([cx, cy, APPROACH_Z])
            p_grasp = np.array([cx, cy, GRASP_Z_FALLBACK])
            seg1 = _interp_points(p, p_above, step=0.010, min_n=4)
            seg2 = _interp_points(p_above, p_grasp, step=0.008, min_n=8)
            seg3 = np.repeat(p_grasp[None], 14, axis=0)
            pts = np.vstack([seg1, seg2, seg3])
            grips = [1.0] * (len(seg1) + len(seg2)) + [-1.0] * len(seg3)
            return {"name": "contact: grasp cube", "points": pts, "grippers": grips}

        if self._state == "lift":
            self._forced_sent_in_state = True
            goal = np.array([p[0], p[1], TRANSIT_Z])
            pts = _interp_points(p, goal, step=0.010, min_n=8)
            return {"name": "lift cube", "points": pts, "grippers": [-1.0] * len(pts)}

        if self._state == "transit":
            self._forced_sent_in_state = True
            goal = np.array([tx, ty, TRANSIT_Z])
            pts = _interp_points(p, goal, step=0.010, min_n=6)
            return {"name": "transit to target", "points": pts, "grippers": [-1.0] * len(pts)}

        if self._state == "lower":
            self._forced_sent_in_state = True
            goal = np.array([tx, ty, PLACE_Z])
            pts = _interp_points(p, goal, step=0.008, min_n=10)
            return {"name": "lower cube onto target", "points": pts, "grippers": [-1.0] * len(pts)}

        if self._state == "release":
            self._forced_sent_in_state = True
            hold = np.array([tx, ty, min(p[2], PLACE_Z + 0.005)])
            pts = np.repeat(hold[None], 12, axis=0)
            return {"name": "release cube on target", "points": pts, "grippers": [1.0] * len(pts)}

        if self._state == "retreat":
            self._forced_sent_in_state = True
            goal = np.array([tx, ty, RETREAT_Z])
            pts = _interp_points(p, goal, step=0.010, min_n=10)
            return {"name": "retreat after placement", "points": pts, "grippers": [1.0] * len(pts)}

        if self._state == "done":
            # Gently hold retreat pose without querying policy unnecessarily
            if self._stage_steps % 16 == 0:
                hold = np.array([tx, ty, RETREAT_Z])
                pts = _interp_points(p, hold, step=0.010, min_n=8)
                return {"name": "hold retreat pose", "points": pts, "grippers": [1.0] * len(pts)}
        return None

    def update(self, o) -> list[str]:
        ev = []
        self._stage_steps += 1
        p = np.asarray(o.p, dtype=float)
        finger = float(o.finger)
        cmd_g = float(o.cmd_gripper)

        if self._state == "approach":
            goal = self._stage_obj.goal
            xy_err = float(np.linalg.norm(p[:2] - goal[:2]))
            z_err = abs(float(p[2] - goal[2]))
            if (xy_err < 0.016 and z_err < 0.025) or (self._stage_steps >= 50 and xy_err < 0.030 and p[2] < 0.15):
                self._enter("grasp")
                ev.append(f"approach done (xy_err={xy_err:.3f}m) -> grasp")
            return ev

        if self._state == "grasp":
            holding = (cmd_g < 0) and (FINGER_HOLD_MIN <= finger <= FINGER_HOLD_MAX)
            empty = (cmd_g < 0) and (finger < FINGER_EMPTY_MAX)
            self._grasp_hold_steps = self._grasp_hold_steps + 1 if holding else 0
            self._empty_close_steps = self._empty_close_steps + 1 if empty else 0

            if self._grasp_hold_steps >= 4:
                self.retry.success("cube")
                self._enter("lift")
                ev.append(f"grasp confirmed (finger={finger:.4f}m, z={p[2]:.3f}m) -> lift")
                return ev

            if self._empty_close_steps >= 6 or self._stage_steps >= 120:
                why = "empty close" if self._empty_close_steps >= 6 else "grasp timeout"
                act = self.retry.fail("cube", tuple(self._offset.round(4)), why)
                if act == "give_up":
                    self._enter("contact_grasp")
                    ev.append(f"grasp {why} -> give_up -> contact_grasp fallback")
                else:
                    nxt = self.retry.next_approach("cube", RETRY_OFFSETS)
                    self._offset = np.array(nxt if nxt is not None else (0.0, 0.0), dtype=float)
                    self._enter("retract_retry")
                    ev.append(f"grasp {why} -> retract_retry (offset={self._offset.round(3).tolist()})")
            return ev

        if self._state == "contact_grasp":
            holding = (cmd_g < 0) and (FINGER_HOLD_MIN <= finger <= FINGER_HOLD_MAX)
            self._grasp_hold_steps = self._grasp_hold_steps + 1 if holding else 0
            if self._grasp_hold_steps >= 4 and self._stage_steps >= 20:
                self._enter("lift")
                ev.append(f"contact_grasp confirmed (finger={finger:.4f}m) -> lift")
            elif self._stage_steps >= 55:
                self._offset = np.zeros(2, dtype=float)
                self._enter("retract_retry")
                ev.append("contact_grasp did not hold -> retract_retry")
            return ev

        if self._state == "retract_retry":
            if p[2] >= 0.145 or self._stage_steps >= 25:
                reloc = self._relocalize_cube(o)
                self._enter("approach")
                ev.append(f"retract_retry done (reloc={reloc}, cube={self.cube_xy.round(3).tolist()}) -> approach")
            return ev

        if self._state in ("lift", "transit", "lower"):
            if finger < FINGER_EMPTY_MAX:
                self._drop_steps += 1
            else:
                self._drop_steps = 0
            if self._drop_steps >= 6:
                self.retry.fail("cube", "drop", f"dropped in {self._state}")
                self._offset = np.zeros(2, dtype=float)
                self._enter("retract_retry")
                ev.append(f"cube dropped during {self._state} -> retract_retry")
                return ev

            if self._state == "lift":
                if p[2] >= TRANSIT_Z - 0.015 or self._stage_steps >= 25:
                    self._enter("transit")
                    ev.append(f"lift done (z={p[2]:.3f}m) -> transit")
            elif self._state == "transit":
                xy_err = float(np.linalg.norm(p[:2] - self.target_xy))
                if xy_err < 0.015 or self._stage_steps >= 60:
                    self._enter("lower")
                    ev.append(f"transit done (xy_err={xy_err:.3f}m) -> lower")
            elif self._state == "lower":
                if p[2] <= PLACE_Z + 0.010 or self._stage_steps >= 35:
                    self._enter("release")
                    ev.append(f"lower done (z={p[2]:.3f}m) -> release")
            return ev

        if self._state == "release":
            if finger >= FINGER_OPEN_MIN and self._stage_steps >= 6:
                self._enter("retreat")
                ev.append(f"release done (finger={finger:.4f}m) -> retreat")
            elif self._stage_steps >= 20:
                self._enter("retreat")
                ev.append("release timeout -> retreat")
            return ev

        if self._state == "retreat":
            if p[2] >= RETREAT_Z - 0.015 or self._stage_steps >= 25:
                self._place_attempts += 1
                self._enter("done")
                ev.append(f"retreat done (z={p[2]:.3f}m, attempt={self._place_attempts}) -> done")
            return ev

        if self._state == "done":
            # If the episode has not terminated after settling, verify cube is on target; retry once if not
            if self._stage_steps == 35 and self._place_attempts < 2:
                if self._relocalize_cube(o):
                    d_to_tgt = float(np.linalg.norm(self.cube_xy - self.target_xy))
                    if d_to_tgt > 0.045:
                        self._offset = np.zeros(2, dtype=float)
                        self._enter("approach")
                        ev.append(f"post-retreat check: cube {d_to_tgt:.3f}m from target -> re-approach")
            return ev

        return ev

    def ledger(self) -> dict:
        return {
            "stage": self._state,
            "cube_color": self.mem.cube_color,
            "relation": self.mem.relation,
            "cube_xy": self.cube_xy.round(4).tolist(),
            "target_xy": self.target_xy.round(4).tolist(),
            "button_xy": None if self.button_xy is None else self.button_xy.round(4).tolist(),
            "movers": list(self.mem.movers),
            "vacant_counts": list(self.mem.vacant_counts),
            "events": list(self.mem.events),
            "place_attempts": self._place_attempts,
            "retry": self.retry.summary(),
        }


# ----------------------------------------------------------------------------------------------- entry point
def build_plus(ctx) -> VideoPlaceButtonField:
    """Build the VideoPlaceButton task field from ctx.dump/demo.npz and ctx.reset (0 VLM calls)."""
    demo_path = Path(ctx.dump) / "demo.npz"
    if not demo_path.exists():
        raise RuntimeError(f"missing conditioning video dump: {demo_path}")
    with np.load(demo_path) as d:
        rgb_seq = d["rgb"]
        depth_seq = d["depth"]
        eef_seq = d["eef"]
        gripper_seq = d["gripper"]
        joints_seq = d["joints"]

    n_demo = int(ctx.video_len) if getattr(ctx, "video_len", 0) else max(0, len(rgb_seq) - 1)
    extrinsic = np.asarray(ctx.reset["extrinsic"], dtype=float)
    K = ctx.reset.get("intrinsics")
    mem = compile_episode_memory(
        rgb_seq=rgb_seq,
        depth_seq=depth_seq,
        eef_seq=eef_seq,
        gripper_seq=gripper_seq,
        joints_seq=joints_seq,
        n_demo=n_demo,
        extrinsic=extrinsic,
        K=K,
        instruction=ctx.instruction,
    )
    if ctx.log:
        ctx.log(
            f"vpb compiled: color={mem.cube_color} rel={mem.relation} "
            f"cube={mem.cube_xy.round(4).tolist()} target={mem.target_xy.round(4).tolist()} "
            f"movers={mem.movers} vacant={mem.vacant_counts}"
        )
    return VideoPlaceButtonField(ctx, mem)
