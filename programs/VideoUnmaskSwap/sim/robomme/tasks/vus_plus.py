"""Compass2 Tier-3 (v4-high) task field for VideoUnmaskSwap.

Pipeline:
  1. Parse ordered target cube color(s) from the instruction (1 or 2 sequential targets).
  2. Detect unmasked colored cubes on the initial video frame(s) via 3D geometry + color.
  3. Find the first covered frame (when white containers appear) and match each cube to its container.
  4. Track all containers frame-by-frame in 3D world XY with adaptive stride and velocity-predicted
     Hungarian assignment up to the first execution frame (`reset`).
  5. Proactively verify with `effort="high"` VLM (`AnswerSheet`, `gpt-6.1-sol`) whenever tracking
     margin is tight, frames were missed, or the episode has multiple swaps, with fast safe fallback
     to the geometric tracker if the broker is unreachable.
  6. Execute each target sequentially with non-target collision bumps, tight policy workspace W_k,
     closed-loop grasp/lift verification, structured FailureCounter retries + deterministic top-down
     contact fallback, and clean vertical putdown between sequential targets.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from field import Bump, Stage, Workspace
from tasks import plus_geo as geo
from tasks.answer_sheet import AnswerSheet
from tasks.premises import BROKEN, OK, UNKNOWN, Check, Premise, PremiseMonitor, Resolution
from tasks.plus_retry import FailureCounter
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="VideoUnmaskSwap",
    build_plus="tasks.vus_plus:build_plus",
    robot="gripper",
    skill=None,
    opts={"max_model_calls": 4, "reserve_steps": 160},
)

KNOWN_COLORS = ("red", "green", "blue", "yellow", "orange", "purple", "cyan")

# Empirical front-camera perspective bias measured across all 25 train H5 demos:
# front camera at +X sees the +X face of the 7.4cm tall container, shifting centroid +1.05cm in X.
HANDLE_XY_BIAS = np.array([-0.010, 0.001], dtype=float)

# Geometry constants from train H5 dissection (25 episodes)
CONTAINER_MIN_TOP = 0.052      # containers are 7.3-7.4 cm tall; cubes are ~2.5-3.0 cm
GRASP_Z = 0.062                # H5 median grasp Z = 6.24 cm (range 6.0-6.4 cm)
APPROACH_Z = 0.185             # safe hover height above 7.4 cm containers
LIFT_Z = 0.210                 # H5 lift Z = 19.7-20.8 cm; lift slightly higher for margin
PUTDOWN_Z = 0.072              # H5 putdown release Z = 6.8-7.1 cm
TRANSIT_Z = 0.225              # clearance over non-target containers
FINGER_HOLD_MIN = 0.008        # H5 container handle width = 18.3 mm; <6mm means closed on air
FINGER_HOLD_MAX = 0.033        # >35mm means open


def parse_goal_colors(instruction: str) -> list[str]:
    """Extract ordered target cube colors from the VideoUnmaskSwap instruction."""
    low = (instruction or "").lower()
    cols = re.findall(r"hiding\s+(?:the\s+)?([a-z]+)\s+cube", low)
    cols = [c for c in cols if c in KNOWN_COLORS]
    if cols:
        return cols
    # Fallback: scan for any known color words in order of appearance
    found = []
    for m in re.finditer(r"\b(" + "|".join(KNOWN_COLORS) + r")\b", low):
        c = m.group(1)
        if not found or found[-1] != c:
            found.append(c)
    return found or ["red"]


def _detect_cubes_fallback(fr: geo.Frame) -> dict[str, np.ndarray]:
    """Direct RGB+depth color-cluster detector for cubes on the table (fallback for geo.detect)."""
    P = geo.backproject(fr.depth, fr.extrinsic, fr.K)
    valid = np.isfinite(P).all(-1) & (P[..., 2] > 0.008) & (P[..., 2] < 0.055)
    # Restrict to table workspace
    valid &= (P[..., 0] > -0.35) & (P[..., 0] < 0.35) & (P[..., 1] > -0.35) & (P[..., 1] < 0.35)
    rgb = fr.rgb.astype(float)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    masks = {
        "red": valid & (r > 130) & (r - np.maximum(g, b) > 55),
        "green": valid & (g > 105) & (g - np.maximum(r, b) > 35),
        "blue": valid & (b > 110) & (b - np.maximum(r, g) > 40),
        "yellow": valid & (r > 140) & (g > 130) & (b < 80),
    }
    out = {}
    for cname, m in masks.items():
        if int(m.sum()) >= 12:
            pts = P[m]
            out[cname] = np.median(pts[:, :2], axis=0).astype(float)
    return out


def _detect_cubes(fr: geo.Frame) -> dict[str, np.ndarray]:
    """Detect colored cubes on an unmasked frame using geometry first + RGB fallback."""
    sc = geo.detect(fr, min_height=0.010, min_area_cm2=1.5)
    cubes: dict[str, np.ndarray] = {}
    for o in sc.objects:
        if o.top < 0.052:
            cname = str(o.colour.get("name", "unknown")).lower()
            if cname in KNOWN_COLORS and cname not in cubes:
                cubes[cname] = np.asarray(o.xy, dtype=float)
    # Fill any missing standard colors via direct RGB+depth fallback
    fb = _detect_cubes_fallback(fr)
    for cname, xy in fb.items():
        if cname not in cubes:
            cubes[cname] = xy
    return cubes


def _detect_containers(fr: geo.Frame) -> list[geo.GeoObject]:
    """Detect tall white containers on a frame."""
    sc = geo.detect(fr)
    return [o for o in sc.objects if o.top >= CONTAINER_MIN_TOP]


def _make_demo_frame(demo_rgb, demo_depth, demo_q, demo_eef, demo_grip, extrinsic, K, t: int) -> geo.Frame:
    q = demo_q[t] if demo_q is not None and not np.isnan(demo_q[t]).any() else None
    eef = demo_eef[t] if demo_eef is not None and not np.isnan(demo_eef[t]).any() else None
    fing = float(demo_grip[t, 0]) if demo_grip is not None and not np.isnan(demo_grip[t, 0]) else 0.04
    return geo.Frame(
        rgb=demo_rgb[t],
        depth=demo_depth[t],
        extrinsic=extrinsic,
        K=K,
        q=q,
        eef=eef,
        finger=fing,
        cam="front",
        step=t,
    )


def _track_video(ctx) -> dict:
    """Analyze the conditioning video in ctx.dump/demo.npz and track all containers to reset."""
    npz = np.load(ctx.dump / "demo.npz")
    rgbs = npz["rgb"]
    depths = npz["depth"]
    qs = npz["joints"] if "joints" in npz else None
    eefs = npz["eef"] if "eef" in npz else None
    grips = npz["gripper"] if "gripper" in npz else None
    T = len(rgbs)
    extr = np.asarray(ctx.reset["extrinsic"], dtype=float)
    K = ctx.reset.get("intrinsics")
    if K is not None:
        K = np.asarray(K, dtype=float)

    def fr_at(t):
        return _make_demo_frame(rgbs, depths, qs, eefs, grips, extr, K, t)

    # 1. Detect cubes on unmasked frame(s)
    cubes: dict[str, np.ndarray] = {}
    t_unmask = 0
    for t in (0, min(5, T - 1), min(10, T - 1)):
        c_t = _detect_cubes(fr_at(t))
        if len(c_t) > len(cubes):
            cubes = c_t
            t_unmask = t
        if len(cubes) >= 3:
            break

    # 2. Find first covered frame (when >= 3 tall containers appear)
    t_cover = None
    init_containers: list[geo.GeoObject] = []
    for t in range(1, T, 2):
        conts = _detect_containers(fr_at(t))
        if len(conts) >= 3:
            # Check t-1 so we catch the exact first covered frame
            if t > 1:
                prev_conts = _detect_containers(fr_at(t - 1))
                if len(prev_conts) >= len(conts):
                    t_cover = t - 1
                    init_containers = prev_conts
                    break
            t_cover = t
            init_containers = conts
            break
    if t_cover is None:
        # Fallback: use final frame containers
        t_cover = T - 1
        init_containers = _detect_containers(fr_at(T - 1))
    # Update t_unmask to just before t_cover if cubes were still visible there
    if t_cover >= 4:
        t_pre = max(0, t_cover - 4)
        c_pre = _detect_cubes(fr_at(t_pre))
        if len(c_pre) >= len(cubes):
            cubes = c_pre
            t_unmask = t_pre

    n_cont = len(init_containers)
    tracks = {i: np.asarray(init_containers[i].xy, dtype=float) for i in range(n_cont)}
    vels = {i: np.zeros(2, dtype=float) for i in range(n_cont)}

    # Match cubes to initial containers via Hungarian assignment
    color_to_track: dict[str, int] = {}
    if cubes and n_cont > 0:
        cnames = sorted(cubes.keys())
        cost = np.zeros((len(cnames), n_cont))
        for r, cn in enumerate(cnames):
            for c in range(n_cont):
                cost[r, c] = float(np.linalg.norm(cubes[cn] - tracks[c]))
        ri, ci = linear_sum_assignment(cost)
        for r, c in zip(ri, ci):
            if cost[r, c] < 0.055:
                color_to_track[cnames[r]] = int(c)

    # 3. Adaptive-stride 3D tracking from t_cover to T-1
    min_pair_dist = 1e9
    max_step_disp = 0.0
    n_missed = 0
    close_frames: list[tuple[int, float]] = []
    t = t_cover + 1
    prev_t = t_cover
    stride = 2
    while t < T:
        dets = _detect_containers(fr_at(t))
        if len(dets) < n_cont:
            n_missed += 1
        if dets and n_cont > 0:
            tids = sorted(tracks.keys())
            dt = max(1, t - prev_t)
            # Velocity-predicted position for smooth crossing disambiguation
            preds = {tid: tracks[tid] + 0.5 * vels[tid] * dt for tid in tids}
            cost = np.zeros((len(tids), len(dets)))
            for r, tid in enumerate(tids):
                for c, d in enumerate(dets):
                    cost[r, c] = float(np.linalg.norm(preds[tid] - np.asarray(d.xy, dtype=float)))
            ri, ci = linear_sum_assignment(cost)
            matched_tids = set()
            for r, c in zip(ri, ci):
                tid = tids[r]
                dxy = np.asarray(dets[c].xy, dtype=float)
                raw_disp = float(np.linalg.norm(tracks[tid] - dxy))
                if raw_disp < 0.085:
                    new_vel = (dxy - tracks[tid]) / dt
                    vels[tid] = 0.6 * new_vel + 0.4 * vels[tid]
                    tracks[tid] = dxy
                    max_step_disp = max(max_step_disp, raw_disp)
                    matched_tids.add(tid)
            for tid in tids:
                if tid not in matched_tids:
                    # Coast briefly with damped velocity
                    tracks[tid] = tracks[tid] + 0.5 * vels[tid] * dt
                    vels[tid] *= 0.5

        # Compute current minimum pairwise distance
        cur_min_d = 1e9
        tids = sorted(tracks.keys())
        for i in range(len(tids)):
            for j in range(i + 1, len(tids)):
                pd = float(np.linalg.norm(tracks[tids[i]] - tracks[tids[j]]))
                cur_min_d = min(cur_min_d, pd)
        if cur_min_d < min_pair_dist:
            min_pair_dist = cur_min_d
        if cur_min_d < 0.095:
            close_frames.append((t, cur_min_d))

        prev_t = t
        # Drop to stride=1 whenever containers are close or a detection was missed
        stride = 1 if (cur_min_d < 0.115 or len(dets) < n_cont) else 2
        if t == T - 1:
            break
        t = min(T - 1, t + stride)

    # 4. Final frame container detection & matching
    final_dets = _detect_containers(fr_at(T - 1))
    # Sort final detections left-to-right (by y, then x) for stable numbering 1..N
    final_dets.sort(key=lambda o: (round(float(o.xy[1]), 2), round(float(o.xy[0]), 2)))
    for idx, o in enumerate(final_dets, start=1):
        o.id = idx

    track_to_final_id: dict[int, int] = {}
    if final_dets and n_cont > 0:
        tids = sorted(tracks.keys())
        cost = np.zeros((len(tids), len(final_dets)))
        for r, tid in enumerate(tids):
            for c, d in enumerate(final_dets):
                cost[r, c] = float(np.linalg.norm(tracks[tid] - np.asarray(d.xy, dtype=float)))
        ri, ci = linear_sum_assignment(cost)
        for r, c in zip(ri, ci):
            if cost[r, c] < 0.06:
                track_to_final_id[tids[r]] = final_dets[c].id

    color_to_final_id: dict[str, int] = {}
    for cname, tid in color_to_track.items():
        if tid in track_to_final_id:
            color_to_final_id[cname] = track_to_final_id[tid]

    # Pick representative key frames for VLM verification
    key_frames = [("unmasked cubes before covering", rgbs[t_unmask])]
    if t_cover < T - 1:
        key_frames.append((f"first covered frame (t={t_cover})", rgbs[t_cover]))
    if close_frames:
        best_close_t = min(close_frames, key=lambda x: x[1])[0]
        key_frames.append((f"closest swap pass (t={best_close_t})", rgbs[best_close_t]))

    return {
        "T": T,
        "t_unmask": t_unmask,
        "t_cover": t_cover,
        "cubes": {k: v.tolist() for k, v in cubes.items()},
        "n_cont": n_cont,
        "min_pair_dist": round(float(min_pair_dist), 4) if min_pair_dist < 1e8 else None,
        "max_step_disp": round(float(max_step_disp), 4),
        "n_missed": n_missed,
        "final_dets": final_dets,
        "color_to_final_id": color_to_final_id,
        "key_frames": key_frames,
        "current_rgb": rgbs[T - 1],
    }


def _maybe_verify_with_vlm(ctx, track_info: dict, goal_colors: list[str], sheet: AnswerSheet) -> tuple[dict[str, int], dict]:
    """Proactively verify target container IDs with effort='high' VLM when margin is tight or multi-swap."""
    mapping = dict(track_info["color_to_final_id"])
    final_dets = track_info["final_dets"]
    min_pd = track_info["min_pair_dist"]
    n_missed = track_info["n_missed"]
    T = track_info["T"]

    missing_colors = [c for c in goal_colors if c not in mapping]
    low_margin = (min_pd is not None and min_pd < 0.095) or n_missed > 0 or bool(missing_colors)
    # Tier 3 proactive check on hard/multi-swap episodes or low margin
    should_ask = low_margin or (T >= 165)

    vlm_meta = {"triggered": should_ask, "low_margin": low_margin, "used_vlm": False, "details": []}
    if not should_ask or not final_dets:
        return mapping, vlm_meta

    for color in goal_colors:
        geo_id = mapping.get(color)
        hint = (f"3D container tracker says container {geo_id} (min_pair_dist={min_pd}m, missed={n_missed})"
                if geo_id is not None else "3D tracker could not match this color")
        q = (f"Which numbered white container currently hides the {color} cube after all swaps in the video? "
             f"Trace the {color} cube from the unmasked frame through every container swap to NOW.")
        ans = sheet.ask(
            q,
            candidates=final_dets,
            current=track_info["current_rgb"],
            keys=track_info["key_frames"],
            hint=hint,
            n_answers=1,
            tag=f"verify_{color}",
        )
        vlm_meta["details"].append({
            "color": color,
            "geo_id": geo_id,
            "vlm_ok": ans.ok,
            "vlm_ids": ans.ids,
            "confidence": ans.confidence,
            "reason": ans.reason,
        })
        if ans.ok and ans.ids:
            vlm_id = int(ans.ids[0])
            # Trust VLM if geometric tracker missed or had low margin and VLM is confident
            if geo_id is None or (low_margin and ans.confidence == "high" and vlm_id != geo_id):
                ctx.log(f"  vus VLM override for {color}: {geo_id} -> {vlm_id} ({ans.confidence}: {ans.reason})")
                mapping[color] = vlm_id
                vlm_meta["used_vlm"] = True
        else:
            # Fast safe fallback: if broker is offline (e.g. HTTP 503), stop asking for remaining colors
            if "HTTP 503" in ans.reason or "Connection" in ans.reason or "no broker" in ans.reason:
                vlm_meta["broker_offline"] = True
                ctx.log(f"  vus VLM unavailable ({ans.reason}); using geometric tracker fallback")
                break
    return mapping, vlm_meta


def _interp_pts(p0: np.ndarray, p1: np.ndarray, step: float = 0.010, min_steps: int = 2) -> list[np.ndarray]:
    d = float(np.linalg.norm(p1 - p0))
    n = max(min_steps, int(np.ceil(d / step)))
    return [p0 + (p1 - p0) * (k / n) for k in range(1, n + 1)]


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=float)


def _rot_z_quat(base_quat: np.ndarray, yaw_rad: float) -> np.ndarray:
    """Rotate a base-frame quaternion around the vertical Z-axis by `yaw_rad`."""
    qz = np.array([np.cos(0.5 * yaw_rad), 0.0, 0.0, np.sin(0.5 * yaw_rad)], dtype=float)
    q = _quat_mul(qz, base_quat)
    return q / (np.linalg.norm(q) + 1e-12)


class TargetContainerPresent(Premise):
    """Premise: the current target container is still detected near its expected XY when not occluded by the arm."""
    name = "target_container_present"
    cost = 0
    stale_after = None

    def __init__(self, get_target_xy, get_phase, radius=0.055):
        self._get_xy = get_target_xy
        self._get_phase = get_phase
        self.radius = radius

    def check(self, o, step):
        # Only check periodically while approaching (container still on table, arm high)
        if self._get_phase() != "approach" or step % 12 != 0 or o.p[2] < 0.16:
            return Check(UNKNOWN, "not approaching or skipped cadence")
        txy = self._get_xy()
        if txy is None:
            return Check(UNKNOWN, "no active target")
        fr = geo.frame_from_obs(o, cam="front")
        dets = _detect_containers(fr)
        if not dets:
            return Check(UNKNOWN, "no containers detected")
        dists = [float(np.linalg.norm(np.asarray(d.xy, dtype=float) + HANDLE_XY_BIAS - txy)) for d in dets]
        if min(dists) <= self.radius:
            return Check(OK)
        return Check(BROKEN, f"nearest container is {min(dists)*100:.1f}cm from target")

    def resolve(self, window):
        return None

    def best_guess(self, window):
        txy = self._get_xy()
        return Resolution(True, txy.tolist() if txy is not None else None, "best_guess:keep")


class VusField:
    """Multi-target field for VideoUnmaskSwap."""

    RETRY_OFFSETS = (
        np.array([0.000, 0.000]),
        np.array([-0.008, 0.000]),
        np.array([0.008, 0.000]),
        np.array([0.000, -0.008]),
        np.array([0.000, 0.008]),
    )

    def __init__(self, ctx, targets: list[dict], all_containers: dict[int, np.ndarray],
                 track_info: dict, sheet: AnswerSheet, vlm_meta: dict):
        self.ctx = ctx
        self.log = ctx.log
        self.targets = targets                  # [{"color": str, "id": int, "xy": np.ndarray}, ...]
        self.all_containers = {k: np.asarray(v, dtype=float).copy() for k, v in all_containers.items()}
        self.track_info = track_info
        self.sheet = sheet
        self.vlm_meta = vlm_meta

        self.t_idx = 0
        self.phase = "approach"                 # approach | grasp | lift_hold | putdown | done
        self._changed = True
        self._phase_step = 0
        self._hold_steps = 0
        self._air_close_steps = 0
        self._lifted_hold_steps = 0
        self._pending_forced = None
        self._grasp_origin_xy = None
        self._did_wrist_refine = False
        self._base_home_quat = (
            np.asarray(ctx.episode.home_quat, dtype=float).copy()
            if getattr(ctx.episode, "home_quat", None) is not None else None
        )
        self._vlm_offline = bool(vlm_meta.get("broker_offline", False))
        self._retry = FailureCounter(reperceive_after=2, give_up_after=6, log=ctx.log)

        self.monitor = PremiseMonitor(
            [TargetContainerPresent(self._current_xy, lambda: self.phase)],
            step_limit=ctx.step_limit,
            reserve=int(ctx.opts.get("reserve_steps", 160)),
            rebuild=None,
            on_resolved=None,
            log=ctx.log,
            trace=ctx.trace,
        )
        self._stage = self._build_stage()

    def _current_target(self) -> dict | None:
        if 0 <= self.t_idx < len(self.targets):
            return self.targets[self.t_idx]
        return None

    def _current_xy(self) -> np.ndarray | None:
        tgt = self._current_target()
        return tgt["xy"] if tgt is not None else None

    def _non_target_bumps(self, active_id: int) -> list[Bump]:
        bumps = []
        for cid, cxy in self.all_containers.items():
            if cid == active_id:
                continue
            bumps.append(Bump(
                name=f"container_{cid}",
                centre=np.array([cxy[0], cxy[1], 0.042], dtype=float),
                half=np.array([0.042, 0.042, 0.075], dtype=float),
                weight=1.0,
            ))
        return bumps

    def _build_stage(self) -> Stage:
        tgt = self._current_target()
        if tgt is None or self.phase == "done":
            xy = self.targets[-1]["xy"]
            g = np.array([xy[0], xy[1], LIFT_Z], dtype=float)
            return Stage(
                name="done",
                goal=g,
                sigma=[0.025, 0.025, 0.025],
                workspace=Workspace(g, 0.03, 0.28),
                bumps=[],
                prompt=self.ctx.instruction,
                gripper=-1.0,
                transit_z=TRANSIT_Z,
            )

        color = tgt["color"]
        cid = tgt["id"]
        xy = tgt["xy"]
        prompt = f"pick up the container hiding the {color} cube"
        bumps = self._non_target_bumps(cid)

        if self.phase == "approach":
            g = np.array([xy[0], xy[1], APPROACH_Z], dtype=float)
            return Stage(
                name=f"approach_{self.t_idx}_{color}",
                goal=g,
                sigma=[0.018, 0.018, 0.022],
                workspace=Workspace(g, 0.025, 0.25),
                bumps=bumps,
                prompt=prompt,
                gripper=1.0,
                transit_z=TRANSIT_Z,
            )

        if self.phase == "grasp":
            g = np.array([xy[0], xy[1], GRASP_Z], dtype=float)
            return Stage(
                name=f"grasp_{self.t_idx}_{color}",
                goal=g,
                sigma=[0.012, 0.012, 0.015],
                workspace=Workspace(np.array([xy[0], xy[1], 0.07]), radius=0.060, z_max=0.22, guard=0.25),
                bumps=bumps,
                prompt=prompt,
                gripper=1.0,
                transit_z=TRANSIT_Z,
            )

        if self.phase == "lift_hold":
            g = np.array([xy[0], xy[1], LIFT_Z], dtype=float)
            return Stage(
                name=f"lift_hold_{self.t_idx}_{color}",
                goal=g,
                sigma=[0.020, 0.020, 0.015],
                workspace=Workspace(g, 0.04, 0.28),
                bumps=[],
                prompt=prompt,
                gripper=-1.0,
                transit_z=TRANSIT_Z,
            )

        # putdown
        oxy = self._grasp_origin_xy if self._grasp_origin_xy is not None else xy
        g = np.array([oxy[0], oxy[1], APPROACH_Z], dtype=float)
        return Stage(
            name=f"putdown_{self.t_idx}_{color}",
            goal=g,
            sigma=[0.020, 0.020, 0.020],
            workspace=Workspace(g, 0.04, 0.26),
            bumps=[],
            prompt=prompt,
            gripper=1.0,
            transit_z=TRANSIT_Z,
        )

    def _set_phase(self, phase: str, ev: list[str], msg: str):
        self.phase = phase
        self._phase_step = 0
        self._hold_steps = 0
        self._air_close_steps = 0
        self._lifted_hold_steps = 0
        self._did_wrist_refine = False
        self._stage = self._build_stage()
        self._changed = True
        ev.append(msg)

    def _refresh_container_positions(self, o) -> bool:
        """Re-detect all containers on the live front frame (only when arm is high and not occluding)."""
        if o.p[2] < 0.165:
            return False
        try:
            fr = geo.frame_from_obs(o, cam="front")
            dets = _detect_containers(fr)
            if not dets:
                return False
            updated = False
            for cid, old_xy in list(self.all_containers.items()):
                best = min(dets, key=lambda d: float(np.linalg.norm(np.asarray(d.xy, dtype=float) + HANDLE_XY_BIAS - old_xy)))
                new_xy = np.asarray(best.xy, dtype=float) + HANDLE_XY_BIAS
                if float(np.linalg.norm(new_xy - old_xy)) < 0.030:
                    self.all_containers[cid] = new_xy
                    updated = True
            tgt = self._current_target()
            if tgt is not None and tgt["id"] in self.all_containers:
                cand = self.all_containers[tgt["id"]]
                if float(np.linalg.norm(cand - tgt["init_xy"])) < 0.028:
                    tgt["anchor_xy"] = cand.copy()
                    tgt["xy"] = tgt["anchor_xy"].copy()
            return updated
        except Exception:          # noqa: BLE001
            return False

    def _refine_xy_from_wrist(self, o) -> bool:
        """Use wrist depth+extrinsic (with robot masking) to refine handle XY, bounded to anchor_xy."""
        if o.wrist_depth is None or o.wrist_extrinsic is None:
            return False
        tgt = self._current_target()
        if tgt is None:
            return False
        try:
            K = o.wrist_K
            P = geo.backproject(o.wrist_depth, o.wrist_extrinsic, K)
            valid = np.isfinite(P).all(-1)
            # Exclude robot gripper/fingers from wrist depth!
            rmask = geo.robot_mask(P, o.q, o.p, o.finger, margin=0.025)
            valid &= ~rmask
            anchor = tgt["anchor_xy"]
            near = valid & (np.linalg.norm(P[..., :2] - anchor, axis=-1) < 0.042) & (P[..., 2] > 0.055) & (P[..., 2] < 0.088)
            if int(near.sum()) < 40:
                return False
            pts = P[near]
            z_thr = float(np.percentile(pts[:, 2], 70))
            handle_pts = pts[pts[:, 2] >= z_thr]
            if len(handle_pts) < 15:
                return False
            hxy = np.median(handle_pts[:, :2], axis=0).astype(float)
            shift = float(np.linalg.norm(hxy - anchor))
            if 0.002 < shift < 0.014:
                tgt["xy"] = hxy
                self._stage = self._build_stage()
                self.log(f"  vus wrist refine: shifted target {tgt['color']} by {shift*100:.1f}cm -> ({hxy[0]:+.3f},{hxy[1]:+.3f})")
                return True
        except Exception:          # noqa: BLE001
            pass
        return False

    def _set_home_yaw(self, yaw_rad: float):
        if self._base_home_quat is not None and hasattr(self.ctx.episode, "home_quat"):
            self.ctx.episode.home_quat = _rot_z_quat(self._base_home_quat, yaw_rad)

    def _queue_contact_grasp(self, o, xy: np.ndarray, offset: np.ndarray, yaw_rad: float = 0.0):
        """Deterministic top-down contact grasp + vertical lift forced primitive with target wrist yaw."""
        self._set_home_yaw(yaw_rad)
        tx, ty = float(xy[0] + offset[0]), float(xy[1] + offset[1])
        p0 = o.p.copy()
        pts, grips = [], []
        # 1. Align above handle at z=0.145 with open gripper (enough steps for 2 deg/step yaw slerp)
        need_yaw_steps = int(np.ceil(abs(np.rad2deg(yaw_rad)) / 2.0)) + 2
        p_above = np.array([tx, ty, max(0.145, min(p0[2], 0.19))], dtype=float)
        seg1 = _interp_pts(p0, p_above, step=0.012, min_steps=max(4, need_yaw_steps - 8))
        pts.extend(seg1)
        grips.extend([1.0] * len(seg1))
        # 2. Descend smoothly to GRASP_Z with open gripper (completes any remaining yaw rotation)
        p_grasp = np.array([tx, ty, GRASP_Z], dtype=float)
        seg2 = _interp_pts(p_above, p_grasp, step=0.008, min_steps=10)
        pts.extend(seg2)
        grips.extend([1.0] * len(seg2))
        # 3. Close gripper on handle (hold 10 steps for solid contact)
        for _ in range(10):
            pts.append(p_grasp.copy())
            grips.append(-1.0)
        # 4. Lift straight up to LIFT_Z with closed gripper
        p_lift = np.array([tx, ty, LIFT_Z], dtype=float)
        seg3 = _interp_pts(p_grasp, p_lift, step=0.010, min_steps=12)
        pts.extend(seg3)
        grips.extend([-1.0] * len(seg3))
        self._pending_forced = {
            "name": f"vus contact grasp yaw={np.rad2deg(yaw_rad):+.0f}deg",
            "points": pts,
            "grippers": grips,
        }

    def _queue_vertical_lift(self, o):
        """Lift an already-grasped container straight up to LIFT_Z."""
        p0 = o.p.copy()
        p_lift = np.array([p0[0], p0[1], LIFT_Z], dtype=float)
        seg = _interp_pts(p0, p_lift, step=0.010, min_steps=6)
        self._pending_forced = {"name": "vus lift grasped container", "points": seg, "grippers": [-1.0] * len(seg)}

    def _queue_putdown_and_retreat(self, o, xy: np.ndarray):
        """Lower container straight down, release cleanly, and lift away."""
        p0 = o.p.copy()
        pts, grips = [], []
        # 1. Lower to PUTDOWN_Z while holding closed
        p_down = np.array([xy[0], xy[1], PUTDOWN_Z], dtype=float)
        seg1 = _interp_pts(p0, p_down, step=0.010, min_steps=8)
        pts.extend(seg1)
        grips.extend([-1.0] * len(seg1))
        # 2. Open gripper for 8 steps
        for _ in range(8):
            pts.append(p_down.copy())
            grips.append(1.0)
        # 3. Retreat straight up to TRANSIT_Z
        p_up = np.array([xy[0], xy[1], TRANSIT_Z], dtype=float)
        seg2 = _interp_pts(p_down, p_up, step=0.012, min_steps=8)
        pts.extend(seg2)
        grips.extend([1.0] * len(seg2))
        self._pending_forced = {"name": "vus putdown and retreat", "points": pts, "grippers": grips}

    def _queue_retreat_open(self, o, xy: np.ndarray):
        """Open gripper and retreat up to APPROACH_Z before retrying."""
        p0 = o.p.copy()
        pts, grips = [], []
        for _ in range(4):
            pts.append(p0.copy())
            grips.append(1.0)
        p_up = np.array([xy[0], xy[1], APPROACH_Z], dtype=float)
        seg = _interp_pts(p0, p_up, step=0.012, min_steps=6)
        pts.extend(seg)
        grips.extend([1.0] * len(seg))
        self._pending_forced = {"name": "vus retreat for retry", "points": pts, "grippers": grips}

    # ---- runtime interface
    def stage(self) -> Stage:
        return self._stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def forced_plan(self, o):
        if self._pending_forced is not None:
            plan = self._pending_forced
            self._pending_forced = None
            return plan
        return None

    def gripper(self, o, cmd: float) -> float:
        if self.phase == "lift_hold" or self.phase == "done":
            return -1.0
        if self.phase == "approach":
            return 1.0
        return cmd

    def update(self, o) -> list[str]:
        ev: list[str] = []
        self._phase_step += 1
        self.monitor.update(o, o.step)

        tgt = self._current_target()
        if tgt is None or self.phase == "done":
            return ev

        xy = tgt["xy"]
        d_xy = float(np.linalg.norm(o.p[:2] - xy))
        holding = FINGER_HOLD_MIN < o.finger < FINGER_HOLD_MAX

        if self.phase == "approach":
            if (
                self._pending_forced is None
                and self._phase_step >= 4
                and d_xy < 0.028
                and 0.145 <= o.p[2] <= 0.220
                and o.finger >= 0.032
            ):
                n_fail = self._retry.count(tgt["color"])
                if n_fail == 0 and not self._did_wrist_refine:
                    self._did_wrist_refine = True
                    self._refine_xy_from_wrist(o)
                    self._set_home_yaw(0.0)
                elif n_fail >= 1:
                    # Retry schedule:
                    #   1: +45 deg forced grasp (directly solves 45-deg diamond containers!)
                    #   2: 0 deg forced grasp (axis-aligned fallback)
                    #   3: pi0.5 policy retry
                    #   4+: cycle (+45, +22.5, -22.5, 0) deg with small XY offsets
                    if n_fail == 1:
                        self._queue_contact_grasp(o, tgt["anchor_xy"], self.RETRY_OFFSETS[0], yaw_rad=np.deg2rad(45.0))
                    elif n_fail == 2:
                        self._queue_contact_grasp(o, tgt["anchor_xy"], self.RETRY_OFFSETS[0], yaw_rad=0.0)
                    elif n_fail == 3:
                        self._set_home_yaw(0.0)
                    else:
                        yaws = (45.0, 22.5, -22.5, 0.0)
                        yaw = np.deg2rad(yaws[(n_fail - 4) % len(yaws)])
                        off = self.RETRY_OFFSETS[(n_fail - 3) % len(self.RETRY_OFFSETS)]
                        self._queue_contact_grasp(o, tgt["anchor_xy"], off, yaw_rad=yaw)
                self._set_phase("grasp", ev, f"approach_{self.t_idx} done (d_xy={d_xy*100:.1f}cm, fails={n_fail})")
            return ev

        if self.phase == "grasp":
            # Track holding vs closed-on-air
            if holding:
                self._hold_steps += 1
                self._air_close_steps = 0
            elif o.cmd_gripper < 0 and o.finger <= FINGER_HOLD_MIN:
                self._air_close_steps += 1
                self._hold_steps = 0
            else:
                self._hold_steps = 0
                self._air_close_steps = 0

            # 1. Grasp + lift confirmed!
            if holding and o.p[2] >= 0.175:
                self._grasp_origin_xy = o.p[:2].copy()
                self._retry.success(tgt["color"])
                if o.p[2] < 0.200:
                    self._queue_vertical_lift(o)
                self._set_phase("lift_hold", ev, f"grasp_{self.t_idx} lifted (z={o.p[2]*100:.1f}cm f={o.finger*1000:.1f}mm)")
                return ev

            # 2. Holding on table / mid-air but not yet lifted -> assist with vertical lift
            if self._hold_steps >= 10 and o.p[2] < 0.165 and self._pending_forced is None:
                self._grasp_origin_xy = o.p[:2].copy()
                self._queue_vertical_lift(o)
                self._set_phase("lift_hold", ev, f"grasp_{self.t_idx} holding -> forced lift")
                return ev

            # 3. Missed grasp (closed on air) or stalled -> retry (never abort while actively holding!)
            if (not holding) and (self._air_close_steps >= 8 or self._phase_step >= 130):
                why = "closed on air" if self._air_close_steps >= 8 else f"stalled {self._phase_step} steps"
                act = self._retry.fail(tgt["color"], approach=f"try_{self._retry.count(tgt['color'])}", why=why)
                self._refresh_container_positions(o)
                if act == "reperceive" and not self._vlm_offline and self.sheet.calls < self.sheet.max_calls:
                    fr = geo.frame_from_obs(o, cam="front")
                    dets = _detect_containers(fr)
                    for i, d in enumerate(dets, start=1):
                        d.id = i
                    if dets:
                        q = f"Which numbered white container hides the {tgt['color']} cube? Grasp failed; verify target."
                        ans = self.sheet.ask(
                            q, candidates=dets, current=o.rgb, keys=self.track_info["key_frames"],
                            hint=f"current target at ({tgt['anchor_xy'][0]:+.3f},{tgt['anchor_xy'][1]:+.3f})",
                            n_answers=1, tag=f"retry_{tgt['color']}",
                        )
                        if not ans.ok and ("HTTP 503" in ans.reason or "Connection" in ans.reason):
                            self._vlm_offline = True
                        elif ans.ok and ans.ids and ans.confidence == "high":
                            chosen = next((d for d in dets if d.id == int(ans.ids[0])), None)
                            if chosen is not None:
                                tgt["anchor_xy"] = np.asarray(chosen.xy, dtype=float) + HANDLE_XY_BIAS
                                tgt["xy"] = tgt["anchor_xy"].copy()
                                ev.append(f"VLM retry updated target {tgt['color']} -> ({tgt['xy'][0]:+.3f},{tgt['xy'][1]:+.3f})")
                self._set_home_yaw(0.0)
                self._queue_retreat_open(o, tgt["anchor_xy"])
                self._set_phase("approach", ev, f"grasp_{self.t_idx} retry ({why})")
            return ev

        if self.phase == "lift_hold":
            # Check for slip/drop while lifting
            if o.finger <= FINGER_HOLD_MIN and self._phase_step >= 6:
                self._retry.fail(tgt["color"], approach="lift_slip", why="container slipped during lift")
                self._refresh_container_positions(o)
                self._queue_retreat_open(o, tgt["xy"])
                self._set_phase("approach", ev, f"lift_hold_{self.t_idx} slipped -> retry")
                return ev

            if o.p[2] >= 0.195 and holding:
                self._lifted_hold_steps += 1
                if self.t_idx + 1 < len(self.targets) and self._lifted_hold_steps >= 6:
                    # Subgoal 1 satisfied; put container 1 cleanly back down before moving to target 2
                    oxy = self._grasp_origin_xy if self._grasp_origin_xy is not None else tgt["xy"]
                    self._queue_putdown_and_retreat(o, oxy)
                    self._set_phase("putdown", ev, f"subgoal_{self.t_idx} done -> putdown")
            elif self._phase_step >= 25 and o.p[2] < 0.195 and holding and self._pending_forced is None:
                self._queue_vertical_lift(o)
                ev.append(f"lift_hold_{self.t_idx} re-lift")
            return ev

        if self.phase == "putdown":
            if o.p[2] >= 0.190 and o.finger >= 0.034 and self._phase_step >= 12:
                self._set_home_yaw(0.0)
                self.t_idx += 1
                self._refresh_container_positions(o)
                if self.t_idx < len(self.targets):
                    self._set_phase("approach", ev, f"putdown done -> next target {self.targets[self.t_idx]['color']}")
                else:
                    self._set_phase("done", ev, "all targets done")
            elif self._phase_step >= 65:
                # Safety escape if putdown somehow stalled
                self.t_idx += 1
                self._refresh_container_positions(o)
                self._set_phase("approach" if self.t_idx < len(self.targets) else "done", ev, "putdown timeout -> advance")
            return ev

        return ev

    def ledger(self) -> dict:
        return {
            "stage": self.stage().name,
            "t_idx": self.t_idx,
            "targets": [{"color": t["color"], "id": t["id"], "xy": [round(float(x), 4) for x in t["xy"]]}
                        for t in self.targets],
            "tracking": {
                "T": self.track_info["T"],
                "t_unmask": self.track_info["t_unmask"],
                "t_cover": self.track_info["t_cover"],
                "n_cont": self.track_info["n_cont"],
                "min_pair_dist": self.track_info["min_pair_dist"],
                "max_step_disp": self.track_info["max_step_disp"],
                "n_missed": self.track_info["n_missed"],
            },
            "vlm": self.vlm_meta,
            "vlm_stats": self.sheet.stats(),
            "retry": self._retry.summary(),
            "premises": self.monitor.ledger(),
        }


def build_plus(ctx) -> VusField:
    """Build the VideoUnmaskSwap field from the conditioning video and reset observation."""
    goal_colors = parse_goal_colors(ctx.instruction)
    ctx.log(f"vus build_plus: goal_colors={goal_colors} instruction={ctx.instruction!r}")

    track_info = _track_video(ctx)
    ctx.log(
        f"vus track: T={track_info['T']} t_unmask={track_info['t_unmask']} t_cover={track_info['t_cover']} "
        f"n_cont={track_info['n_cont']} min_pair={track_info['min_pair_dist']} "
        f"max_disp={track_info['max_step_disp']} missed={track_info['n_missed']} "
        f"map={track_info['color_to_final_id']}"
    )

    sheet = AnswerSheet(
        model=os.environ.get("COMPILE_MODEL", "gpt-6.1-sol"),
        effort="high",
        max_calls=int(ctx.opts.get("max_model_calls", 4)),
        timeout=90,
        retries=0,
        cache_dir=ctx.out / "vlm_cache",
        log=ctx.log,
    )
    color_to_id, vlm_meta = _maybe_verify_with_vlm(ctx, track_info, goal_colors, sheet)

    final_dets = track_info["final_dets"]
    if not final_dets:
        raise RuntimeError("vus: no containers detected on reset frame")

    by_id = {d.id: d for d in final_dets}
    all_containers = {d.id: np.asarray(d.xy, dtype=float) + HANDLE_XY_BIAS for d in final_dets}

    targets = []
    used_ids = set()
    for color in goal_colors:
        cid = color_to_id.get(color)
        if cid not in by_id:
            # Deterministic fallback: pick first unused container
            cid = next((d.id for d in final_dets if d.id not in used_ids), final_dets[0].id)
            ctx.log(f"vus WARN: color {color} unmatched; falling back to container {cid}")
        used_ids.add(cid)
        targets.append({
            "color": color,
            "id": cid,
            "xy": all_containers[cid].copy(),
            "anchor_xy": all_containers[cid].copy(),
            "init_xy": all_containers[cid].copy(),
        })

    return VusField(ctx, targets, all_containers, track_info, sheet, vlm_meta)
