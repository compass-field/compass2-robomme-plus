"""Compass2 fine skill for RoboMME-Plus StopCube.

Architecture (strictly geometry-first, zero simulator ground truth at runtime):
1. Instruction parser + VLM fallback: extracts target visit count N (arbitrary ordinals/cardinals)
   and optional object colour qualifiers.
2. Initial compilation (build_plus): detects table plane, button, flat target disc, and cube(s)
   via plus_geo (depth-first). Runs evidence_check self-checks; invokes AnswerSheet / compile VLM
   only when uncertain (missing/flat target, multiple buttons/targets, ambiguous colours, unparseable N).
3. Per-step fast high-slice tracker (~3.5 ms/step): slices world height strictly above the target disc
   (h > target_top + 5mm) with robot masking, completely preventing cube-target component merging
   and near-miss centroid jumps. Tracks multiple high objects dynamically to isolate the moving cube
   even with static distractors, and escalates to AnswerSheet if multiple live cubes move ambiguously.
4. Continuous-segment visit counter + curved-trajectory arrival predictor: counts true passes from t=0
   using continuous segment-to-target distance with hysteresis and teleport-chord guard (immune to
   ellipse near-misses and fast speeds); predicts arrival time-to-target using both weighted quadratic
   and circular-arc fits (handling straight lines, circles, ellipses, figure-8s, and variable speed).
5. Channel-potential field stages (field.py with empty policy workspace): fast approach above button,
   overhead wrist-camera cap refinement, close ready hover (z_ready = btn_top + 0.028m, gripper closed)
   so pressing takes ~4.0 steps, channel-potential press ("contact"), and clean retreat.
6. PremiseMonitor (premises.py): monitors target presence, button presence/stationarity, and cube
   tracking health; resolves unambiguous shifts from geometry with 0 model calls and falls back to
   VLM rebuild / memory-preserving heuristic when uncertain (preserving visit counts across re-acquisition).
"""
from __future__ import annotations

import os
import re
from typing import Optional

import numpy as np
from scipy import ndimage

from field import Bump, Stage, Workspace, correction_path
from tasks import answer_sheet as asr
from tasks import evidence_check as ec
from tasks import plus_geo as pg
from tasks import plus_retry as pr
from tasks.premises import BROKEN, OK, UNKNOWN, Check, Premise, PremiseMonitor, Resolution
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="StopCube",
    build_plus="tasks.stopcube_plus:build_plus",
    skill="stopcube",
    injector="tools.sc.inject:make",
    opts={"max_model_calls": 4, "reserve_steps": 60},
)

X_RANGE = (-0.48, 0.45)
Y_RANGE = (-0.48, 0.48)

_ORDINAL_WORDS = {
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
    "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10,
    "eleventh": 11, "twelfth": 12, "thirteenth": 13, "fourteenth": 14, "fifteenth": 15,
    "sixteenth": 16, "seventeenth": 17, "eighteenth": 18, "nineteenth": 19, "twentieth": 20,
    "twenty-first": 21, "twenty-second": 22, "twenty-third": 23, "twenty-fourth": 24, "twenty-fifth": 25,
    "twenty first": 21, "twenty second": 22, "twenty third": 23, "twenty fourth": 24, "twenty fifth": 25,
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
}
_COLOUR_WORDS = ("red", "green", "blue", "yellow", "orange", "purple", "violet", "magenta",
                 "pink", "cyan", "white", "black", "grey", "gray", "brown")


def parse_stop_instruction(text: str) -> dict:
    """Extract target visit count N and optional colour qualifiers from the instruction."""
    low = (text or "").lower()
    target_n = None
    m = re.search(r"\b(\d+)\s*(?:st|nd|rd|th)\b", low)
    if m:
        target_n = int(m.group(1))
    if target_n is None:
        for w in sorted(_ORDINAL_WORDS.keys(), key=len, reverse=True):
            if re.search(rf"\b{re.escape(w)}\b", low):
                if w in ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth",
                         "tenth", "eleventh", "twelfth", "thirteenth", "fourteenth", "fifteenth",
                         "sixteenth", "seventeenth", "eighteenth", "nineteenth", "twentieth") or "-" in w or " " in w:
                    target_n = _ORDINAL_WORDS[w]
                    break
                if re.search(rf"\b{re.escape(w)}\s+(?:time|times|visit|visits|pass|passes)\b", low):
                    target_n = _ORDINAL_WORDS[w]
                    break
    if target_n is None:
        m = re.search(r"\b(\d+)\s*(?:time|times|visit|visits|pass|passes)\b", low)
        if m:
            target_n = int(m.group(1))
    if target_n is not None and not (1 <= target_n <= 50):
        target_n = None

    colours = {}
    for role in ("cube", "block", "object", "target", "disc", "ring", "button"):
        for c in _COLOUR_WORDS:
            if re.search(rf"\b{c}\s+(?:\w+\s+)?{role}\b", low):
                key = "cube" if role in ("cube", "block", "object") else ("target" if role in ("target", "disc", "ring") else "button")
                colours[key] = c
                break
    return {"target_n": target_n, "colours": colours}


def _active_variant(ctx) -> str:
    return (os.environ.get("COMPASS_SC_VARIANT")
            or os.environ.get("COMPASS_VPO_VARIANT")
            or str(ctx.opts.get("variant", "plus"))).strip().lower()


def _detect_scene(o, cam="front", h_min=0.006, white_balance=True):
    fr = pg.frame_from_obs(o, cam)
    return pg.detect(fr, h_min=h_min, x_range=X_RANGE, y_range=Y_RANGE, white_balance=white_balance)


def fast_high_blobs(o, plane: np.ndarray, h_thresh: float, z_max: float = 0.095,
                    mask_robot: bool = True, cam: str = "front") -> list[dict]:
    """Fast (~3.5 ms) 3D blob detection strictly above h_thresh (below z_max) with top-face centroids.

    Slicing above target_top + 5mm prevents cube/target merging on near-misses and crossings.
    """
    depth = o.wrist_depth if cam == "wrist" else o.depth
    ext = o.wrist_extrinsic if cam == "wrist" else o.extrinsic
    K = o.wrist_K if cam == "wrist" else None
    if depth is None or ext is None:
        return []
    d2 = np.asarray(depth).squeeze()
    if d2.ndim != 2 or d2.size == 0:
        return []
    world = pg.backproject(d2, ext, K)
    fin = np.all(np.isfinite(world), axis=-1)
    h = world[..., 2] - (plane[0] * world[..., 0] + plane[1] * world[..., 1] + plane[2])

    # Denoise depth automatically if table plane shows sensor noise (>1.5mm MAD)
    tab = fin & (np.abs(h) < 0.012) & (world[..., 0] > X_RANGE[0]) & (world[..., 0] < X_RANGE[1])
    if int(tab.sum()) > 100:
        r = h[tab]
        sig = 1.4826 * float(np.median(np.abs(r - np.median(r))))
        if sig > 0.0015:
            dm = ndimage.median_filter(np.where(d2 > 0, d2, 0).astype(np.float64), size=3)
            world = pg.backproject(dm, ext, K)
            fin = np.all(np.isfinite(world), axis=-1)
            h = world[..., 2] - (plane[0] * world[..., 0] + plane[1] * world[..., 1] + plane[2])

    m = (fin
         & (world[..., 0] > X_RANGE[0]) & (world[..., 0] < X_RANGE[1])
         & (world[..., 1] > Y_RANGE[0]) & (world[..., 1] < Y_RANGE[1])
         & (h > h_thresh) & (h < z_max))

    if mask_robot and cam == "front" and o.q is not None and len(np.asarray(o.q).ravel()) >= 7:
        eef = np.concatenate([np.asarray(o.p, dtype=float), np.asarray(getattr(o, "rpy", np.zeros(3)), dtype=float)])
        if np.any(m):
            rmask = pg.robot_mask(world, np.asarray(o.q).ravel()[:7], eef, float(o.finger), 0.016)
            m = m & ~rmask

    if not np.any(m):
        return []

    lbl, n = ndimage.label(m, structure=np.ones((3, 3)))
    blobs = []
    for i in range(1, n + 1):
        mi = lbl == i
        cnt = int(mi.sum())
        if cnt < 7:
            continue
        pts = world[mi]
        hi = h[mi]
        top = float(np.percentile(hi, 95))
        mt = hi >= top - 0.004
        xy_top = pts[mt, :2].mean(axis=0)
        xy_all = pts[:, :2].mean(axis=0)
        span = pts[:, :2].max(axis=0) - pts[:, :2].min(axis=0)
        area_est = float(span[0] * span[1]) * 1e4
        blobs.append({
            "xy": xy_all.astype(float),
            "top_xy": xy_top.astype(float),
            "top": top,
            "px": cnt,
            "area_est": area_est,
        })
    return blobs


def _refine_top_xy(o, plane: np.ndarray, approx_xy: np.ndarray, h_thresh: float = 0.022,
                   search_r: float = 0.055, cam: str = "front") -> Optional[tuple[np.ndarray, float]]:
    """Return (top_xy, top_z) of the high blob nearest approx_xy, or None."""
    blobs = fast_high_blobs(o, plane, h_thresh=h_thresh, z_max=0.10, mask_robot=(cam == "front"), cam=cam)
    cands = [b for b in blobs if np.linalg.norm(b["top_xy"] - approx_xy) <= search_r]
    if not cands:
        return None
    best = min(cands, key=lambda b: np.linalg.norm(b["top_xy"] - approx_xy))
    return best["top_xy"].copy(), float(best["top"])


def seg_point_dist(a: np.ndarray, b: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Shortest distance from segment a->b to point p, plus parameter u in [0, 1]."""
    ab = b - a
    l2 = float(np.dot(ab, ab))
    if l2 < 1e-12:
        return float(np.linalg.norm(p - a)), 0.0
    u = float(np.clip(np.dot(p - a, ab) / l2, 0.0, 1.0))
    return float(np.linalg.norm(p - (a + u * ab))), u


def fit_circle_2d(pts: np.ndarray) -> Optional[tuple[np.ndarray, float, float]]:
    """Algebraic circle fit to 2D points (N>=3); returns (center, radius, rms_err) or None."""
    if len(pts) < 3:
        return None
    x, y = pts[:, 0], pts[:, 1]
    A = np.column_stack([2 * x, 2 * y, np.ones_like(x)])
    b = x * x + y * y
    try:
        sol, _, rank, _ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return None
    if rank < 3:
        return None
    cx, cy, c = float(sol[0]), float(sol[1]), float(sol[2])
    r2 = c + cx * cx + cy * cy
    if r2 <= 1e-6:
        return None
    r = float(np.sqrt(r2))
    if not (0.025 <= r <= 0.45):
        return None
    center = np.array([cx, cy], dtype=float)
    dists = np.linalg.norm(pts - center[None], axis=1)
    rms = float(np.sqrt(np.mean((dists - r) ** 2)))
    return center, r, rms


def predict_arrival(hist: list[np.ndarray], target_xy: np.ndarray,
                    max_tau: float = 9.0) -> tuple[Optional[float], float, str]:
    """Predict steps-to-target tau_star and miss distance d_miss using quadratic + circular-arc kinematics.

    Returns (tau_star, d_miss, model_name). Returns (None, 999.0, 'receding') when moving away.
    """
    k = min(len(hist), 5)
    if k < 3:
        return None, 999.0, "short_hist"
    pts = np.asarray(hist[-k:], dtype=float)
    p_now = pts[-1]
    v_now = pts[-1] - pts[-2]
    speed = float(np.linalg.norm(v_now))
    to_tgt = target_xy - p_now
    d_now = float(np.linalg.norm(to_tgt))
    if speed < 1e-4:
        return None, d_now, "static"
    v_close = float(np.dot(v_now, to_tgt) / max(d_now, 1e-6))

    if v_close <= 0.0012 and d_now > 0.020:
        return None, 999.0, "receding"

    taus = np.linspace(0.1, max_tau, int(max_tau * 10))

    # 1. Weighted quadratic polynomial fit (fall back to linear if sharp V-corner reversal occurred)
    ts = np.arange(-(k - 1), 1, dtype=float)
    step_vecs = np.diff(pts, axis=0)
    step_speeds = np.linalg.norm(step_vecs, axis=1)
    v_max = float(np.max(step_speeds)) if len(step_speeds) else speed
    sharp_turn = False
    if len(step_vecs) >= 2:
        # Detect sharp reversal (>90 deg turn) inside the fitting window so quadratic never warp-extrapolates
        dots = np.sum(step_vecs[:-1] * step_vecs[1:], axis=1)
        if np.any(dots < 0.0):
            sharp_turn = True
    deg = 1 if (k < 4 or sharp_turn) else 2
    w = np.linspace(0.5, 1.0, k)
    cx = np.polyfit(ts, pts[:, 0], deg, w=w)
    cy = np.polyfit(ts, pts[:, 1], deg, w=w)
    q_rms = float(np.sqrt(np.mean((np.polyval(cx, ts) - pts[:, 0]) ** 2 + (np.polyval(cy, ts) - pts[:, 1]) ** 2)))
    qx = np.polyval(cx, taus)
    qy = np.polyval(cy, taus)
    q_ds = np.hypot(qx - target_xy[0], qy - target_xy[1])
    qi = int(np.argmin(q_ds))
    best_tau, best_d, best_model = float(taus[qi]), float(q_ds[qi]), ("lin_turn" if sharp_turn else "quad")
    # Physical speed sanity bound: reject warp-speed extrapolations exceeding 1.65x recent max speed
    pred_disp = float(np.hypot(qx[qi] - p_now[0], qy[qi] - p_now[1]))
    if pred_disp > max(0.045, v_max * best_tau * 1.65):
        # Fall back to constant-velocity linear ray
        tau_l = float(np.clip(np.dot(to_tgt, v_now) / max(speed * speed, 1e-9), 0.1, max_tau))
        p_l = p_now + tau_l * v_now
        best_tau, best_d, best_model = tau_l, float(np.linalg.norm(p_l - target_xy)), "lin_clamped"

    # 2. Constant-curvature circular-arc fit (excels on tight circles like Plus ep1!)
    if k >= 4:
        cfit = fit_circle_2d(pts)
        if cfit is not None:
            center, r, c_rms = cfit
            ang = np.unwrap(np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0]))
            d_ang = np.diff(ang)
            if len(d_ang) >= 2 and np.all(np.sign(d_ang) == np.sign(d_ang[-1])) and abs(float(np.mean(d_ang))) > 0.04:
                omega = float(np.average(d_ang, weights=np.linspace(0.5, 1.0, len(d_ang))))
                pred_past = center[None] + r * np.column_stack([
                    np.cos(ang[-1] + omega * ts), np.sin(ang[-1] + omega * ts)
                ])
                arc_rms = float(np.sqrt(np.mean(np.sum((pred_past - pts) ** 2, axis=1))))
                if c_rms < 0.0020 and arc_rms < 0.0040:
                    if abs(omega) * (k - 1) > 0.25 and (arc_rms <= q_rms * 1.2 or best_d > 0.022):
                        ax = center[0] + r * np.cos(ang[-1] + omega * taus)
                        ay = center[1] + r * np.sin(ang[-1] + omega * taus)
                        a_ds = np.hypot(ax - target_xy[0], ay - target_xy[1])
                        ai = int(np.argmin(a_ds))
                        if float(a_ds[ai]) < 0.016 and (float(a_ds[ai]) < best_d or arc_rms < q_rms):
                            best_tau, best_d, best_model = float(taus[ai]), float(a_ds[ai]), "arc"

    # 3. Close-range linear tangent check when very close
    if d_now <= 0.065 and v_close > 0.003:
        tau_lin = float(np.clip(np.dot(to_tgt, v_now) / max(speed * speed, 1e-9), 0.0, max_tau))
        p_lin = p_now + tau_lin * v_now
        d_lin = float(np.linalg.norm(p_lin - target_xy))
        if d_lin < best_d and tau_lin <= 3.5:
            best_tau, best_d, best_model = tau_lin, d_lin, "lin"

    return best_tau, best_d, best_model


class StopCubeTracker:
    """Multi-track high-slice cube tracker + continuous-segment visit counter."""

    def __init__(self, plane: np.ndarray, btn_xy: np.ndarray, target_xy: np.ndarray,
                 target_top: float, target_r: float, init_cube_xy: Optional[np.ndarray],
                 cube_top: float = 0.030, log=None):
        self.plane = np.asarray(plane, dtype=float)
        self.btn_xy = np.asarray(btn_xy, dtype=float)
        self.target_xy = np.asarray(target_xy, dtype=float)
        self.target_top = float(target_top)
        self.target_r = float(target_r)
        self.cube_top = float(cube_top)
        self.log = log

        self.h_slice = float(np.clip(self.target_top + 0.005, 0.013, max(0.016, self.cube_top - 0.007)))
        self.enter_r = float(np.clip(self.target_r * 0.88, 0.022, 0.032))
        self.exit_r = max(self.enter_r + 0.018, 0.048)

        self.tracks: dict[int, dict] = {}
        self._next_tid = 1
        self.active_tid: Optional[int] = None
        if init_cube_xy is not None:
            self.active_tid = self._add_track(np.asarray(init_cube_xy, dtype=float), 0, cube_top)

        self.visits = 0
        self.in_visit = False
        self.min_d_in_visit = 999.0
        self.visit_ts: list[int] = []
        self.unseen_steps = 0
        self.total_occluded = 0
        self.multi_moving_flagged = False
        self.multi_moving_resolved = False
        self.last_xy: Optional[np.ndarray] = None if init_cube_xy is None else np.asarray(init_cube_xy, dtype=float).copy()
        self.obs_hist: list[np.ndarray] = [] if init_cube_xy is None else [np.asarray(init_cube_xy, dtype=float).copy()]
        self.all_hist: list[np.ndarray] = [] if init_cube_xy is None else [np.asarray(init_cube_xy, dtype=float).copy()]
        self.step_count = 0

    def _add_track(self, xy: np.ndarray, step: int, top: float) -> int:
        tid = self._next_tid
        self._next_tid += 1
        self.tracks[tid] = {
            "xy": xy.copy(),
            "start_xy": xy.copy(),
            "start_t": int(step),
            "hist": [xy.copy()],
            "obs_hist": [xy.copy()],
            "path_len": 0.0,
            "last_t": int(step),
            "unseen": 0,
            "top": float(top),
        }
        return tid

    def update_target(self, target_xy: np.ndarray, target_top: Optional[float] = None,
                      target_r: Optional[float] = None):
        self.target_xy = np.asarray(target_xy, dtype=float)
        if target_top is not None:
            self.target_top = float(target_top)
            self.h_slice = float(np.clip(self.target_top + 0.005, 0.013, max(0.016, self.cube_top - 0.007)))
        if target_r is not None:
            self.target_r = float(target_r)
            self.enter_r = float(np.clip(self.target_r * 0.88, 0.022, 0.032))
            self.exit_r = max(self.enter_r + 0.018, 0.048)

    def update_button(self, btn_xy: np.ndarray):
        self.btn_xy = np.asarray(btn_xy, dtype=float)

    def select_cube_near(self, xy: np.ndarray, step: int):
        """Force active_tid to the live track closest to xy (used after VLM disambiguation or re-acquisition).

        Preserves visits count when re-acquiring a post-occlusion track (start_t > 5); only recounts
        when switching to a different cube observed from the start of the episode.
        """
        xy = np.asarray(xy, dtype=float)
        live = [tid for tid, tr in self.tracks.items() if tr["unseen"] <= 4]
        pool = live if live else list(self.tracks.keys())
        if not pool:
            self.active_tid = self._add_track(xy, step, self.cube_top)
        else:
            best = min(pool, key=lambda tid: np.linalg.norm(self.tracks[tid]["xy"] - xy))
            if np.linalg.norm(self.tracks[best]["xy"] - xy) > 0.08:
                self.active_tid = self._add_track(xy, step, self.cube_top)
            else:
                self.active_tid = best
        tr = self.tracks[self.active_tid]
        self.last_xy = tr["xy"].copy()
        self.obs_hist = list(tr["obs_hist"])
        self.all_hist = list(tr["hist"])
        self.unseen_steps = 0
        # Only recount if this track covers the beginning of the episode (switching between 2 cubes from t=0)
        if tr["start_t"] <= 5 and len(tr["hist"]) >= max(10, self.step_count // 2):
            self._recount_visits_from_hist(tr["hist"])
        self.multi_moving_resolved = True

    def _recount_visits_from_hist(self, hist: list[np.ndarray]):
        self.visits = 0
        self.in_visit = False
        self.min_d_in_visit = 999.0
        self.visit_ts = []
        for idx, xy in enumerate(hist):
            prev = hist[idx - 1] if idx > 0 else xy
            self._advance_visit_state(prev, xy, idx)

    def _advance_visit_state(self, prev_xy: np.ndarray, cur_xy: np.ndarray, step: int) -> Optional[str]:
        d_now = float(np.linalg.norm(cur_xy - self.target_xy))
        jump = float(np.linalg.norm(cur_xy - prev_xy))
        # Guard against teleport / re-acquisition chords falsely intersecting the target
        if jump <= 0.10:
            d_seg, _ = seg_point_dist(prev_xy, cur_xy, self.target_xy)
        else:
            d_seg = d_now
        ev = None
        if not self.in_visit:
            if d_seg <= self.enter_r and (not self.visit_ts or step - self.visit_ts[-1] >= 4):
                self.in_visit = True
                self.visits += 1
                self.min_d_in_visit = d_seg
                self.visit_ts.append(step)
                ev = f"visit #{self.visits} (d_seg={d_seg:.3f}m d={d_now:.3f}m)"
        else:
            self.min_d_in_visit = min(self.min_d_in_visit, d_now)
            if d_now >= self.exit_r or (d_now >= self.enter_r * 1.4 and (d_now - self.min_d_in_visit) >= 0.020
                                        and step - self.visit_ts[-1] >= 4):
                self.in_visit = False
        return ev

    def step(self, o, step: int) -> dict:
        """Update tracker on StepObs `o`. Returns status dict with events, position, visits."""
        self.step_count = step
        blobs = fast_high_blobs(o, self.plane, h_thresh=self.h_slice, z_max=max(0.095, self.cube_top + 0.04))
        cands = [b for b in blobs if np.linalg.norm(b["top_xy"] - self.btn_xy) > 0.055 and b["area_est"] < 120.0]

        used_c = set()
        matched_t = set()
        pairs = []
        for tid, tr in self.tracks.items():
            if tr["unseen"] > 15:
                continue  # retire stale tracks
            if len(tr["obs_hist"]) >= 2 and tr["unseen"] <= 5:
                v = tr["obs_hist"][-1] - tr["obs_hist"][-2]
                pred = tr["xy"] + v
            else:
                pred = tr["xy"]
            gate = 0.058 + 0.020 * min(tr["unseen"], 7)
            for ci, b in enumerate(cands):
                d = float(np.linalg.norm(b["top_xy"] - pred))
                if d <= gate:
                    pairs.append((d, tid, ci))
        pairs.sort(key=lambda x: x[0])
        for d, tid, ci in pairs:
            if tid in matched_t or ci in used_c:
                continue
            matched_t.add(tid)
            used_c.add(ci)
            tr = self.tracks[tid]
            new_xy = cands[ci]["top_xy"].copy()
            tr["path_len"] += float(np.linalg.norm(new_xy - tr["xy"]))
            tr["xy"] = new_xy
            tr["hist"].append(new_xy)
            tr["obs_hist"].append(new_xy)
            tr["last_t"] = step
            tr["unseen"] = 0
            tr["top"] = float(cands[ci]["top"])

        # Spawn new tracks for unmatched candidates
        for ci, b in enumerate(cands):
            if ci not in used_c:
                self._add_track(b["top_xy"], step, b["top"])

        # Propagate unseen tracks briefly with velocity decay
        for tid, tr in self.tracks.items():
            if tid not in matched_t:
                tr["unseen"] += 1
                if len(tr["obs_hist"]) >= 2 and tr["unseen"] <= 8:
                    v = tr["obs_hist"][-1] - tr["obs_hist"][-2]
                    pred = tr["xy"] + v * (0.92 ** tr["unseen"])
                    tr["xy"] = pred
                    tr["hist"].append(pred.copy())

        # Only consider CURRENTLY LIVE tracks (unseen <= 4) as active moving cubes!
        live_moving = [tid for tid, tr in self.tracks.items()
                       if tr["unseen"] <= 4 and tr["path_len"] > 0.025
                       and np.linalg.norm(tr["xy"] - tr["start_xy"]) > 0.015]
        if len(live_moving) >= 2 and not self.multi_moving_resolved:
            self.multi_moving_flagged = True
        if self.active_tid is None and live_moving:
            self.active_tid = max(live_moving, key=lambda t: self.tracks[t]["path_len"])
            if self.tracks[self.active_tid]["start_t"] <= 5:
                self._recount_visits_from_hist(self.tracks[self.active_tid]["hist"])
        elif (self.active_tid is not None and self.active_tid in self.tracks
              and self.tracks[self.active_tid]["unseen"] > 6 and len(live_moving) == 1
              and live_moving[0] != self.active_tid):
            # Seamless post-occlusion handoff to the single live moving cube WITHOUT resetting visits!
            self.active_tid = live_moving[0]
            if self.log:
                self.log(f"tracker: re-acquired moving cube on track #{self.active_tid} (preserving visits={self.visits})")
        elif (self.active_tid is not None and not self.multi_moving_resolved and len(live_moving) == 1
              and live_moving[0] != self.active_tid and self.tracks[self.active_tid]["path_len"] < 0.015):
            # Initial guess was static distractor, exactly one other cube moved -> switch and recount from start!
            self.active_tid = live_moving[0]
            if self.tracks[self.active_tid]["start_t"] <= 5:
                self._recount_visits_from_hist(self.tracks[self.active_tid]["hist"])
            if self.log:
                self.log(f"tracker: switched active cube to moving track #{self.active_tid}")

        events = []
        if self.active_tid is not None and self.active_tid in self.tracks:
            tr = self.tracks[self.active_tid]
            self.unseen_steps = tr["unseen"]
            if tr["unseen"] > 0:
                self.total_occluded += 1
            prev_xy = self.last_xy if self.last_xy is not None else tr["xy"]
            cur_xy = tr["xy"]
            self.last_xy = cur_xy.copy()
            self.obs_hist = tr["obs_hist"]
            self.all_hist = tr["hist"]
            ev = self._advance_visit_state(prev_xy, cur_xy, step)
            if ev:
                events.append(ev)
        else:
            self.unseen_steps += 1

        return {
            "events": events,
            "xy": self.last_xy,
            "visits": self.visits,
            "in_visit": self.in_visit,
            "unseen": self.unseen_steps,
            "moving_count": len(live_moving),
        }

    def health(self) -> dict:
        return {
            "started": self.active_tid is not None,
            "merges": 1 if (self.multi_moving_flagged and not self.multi_moving_resolved) else 0,
            "max_unseen": self.unseen_steps,
            "unseen": {self.active_tid: self.unseen_steps} if self.active_tid is not None else {},
            "lost": [self.active_tid] if self.unseen_steps > 10 else [],
        }


# --------------------------------------------------------------------------- #
# Premises (tasks/premises.py)
# --------------------------------------------------------------------------- #

class TargetPresentPremise(Premise):
    """Verify the flat target disc has not moved or disappeared when the cube is away from it."""
    name = "target_present"
    cost = 1
    stale_after = None

    def __init__(self, field_ref):
        self.f = field_ref

    def check(self, o, step):
        if self.f.stage().name in ("press", "retreat"):
            return Check(OK)
        if step % 4 != 0:
            return Check(OK)
        if self.f.tracker.last_xy is not None and np.linalg.norm(self.f.tracker.last_xy - self.f.target_xy) < 0.085:
            return Check(UNKNOWN, "cube near target")
        sc = _detect_scene(o, "front", h_min=0.005)
        lows = [ob for ob in sc.objects if 0.004 <= ob.top <= 0.022 and 4.0 <= ob.area * 1e4 <= 140.0]
        if not lows:
            return Check(UNKNOWN, "no flat target seen")
        nearest = min(lows, key=lambda ob: np.linalg.norm(np.asarray(ob.xy) - self.f.target_xy))
        dist = float(np.linalg.norm(np.asarray(nearest.xy) - self.f.target_xy))
        if dist <= 0.026:
            return Check(OK)
        return Check(BROKEN, f"target shifted by {dist:.3f}m")

    def resolve(self, window):
        if not window.frames:
            return None
        _, o_last = window.frames[-1]
        sc = _detect_scene(o_last, "front", h_min=0.005)
        lows = [ob for ob in sc.objects if 0.004 <= ob.top <= 0.022 and 4.0 <= ob.area * 1e4 <= 140.0]
        if len(lows) == 1:
            ob = lows[0]
            return Resolution(True, {"xy": list(ob.xy), "top": float(ob.top),
                                     "r": float(np.sqrt(ob.area / np.pi))}, "evidence:single_target")
        return None

    def best_guess(self, window):
        return Resolution(True, {"xy": self.f.target_xy.tolist(), "top": self.f.target_top,
                                 "r": self.f.target_r}, "best_guess:keep_target")


class ButtonPresentPremise(Premise):
    """Verify the push-button stays at btn_xy (and did not shift or start moving)."""
    name = "button_present"
    cost = 1
    stale_after = None

    def __init__(self, field_ref):
        self.f = field_ref

    def check(self, o, step):
        if self.f.stage().name in ("press", "retreat"):
            return Check(OK)
        if step % 5 != 0:
            return Check(OK)
        if self.f.stage().name == "hover_wait":
            if o.wrist_depth is None or o.wrist_extrinsic is None:
                return Check(OK)
            res = _refine_top_xy(o, self.f.plane, self.f.btn_xy, h_thresh=0.020, search_r=0.075, cam="wrist")
            if res is None:
                return Check(UNKNOWN, "button not visible in wrist")
            dist = float(np.linalg.norm(res[0] - self.f.btn_xy))
            return Check(OK) if dist <= 0.026 else Check(BROKEN, f"button shifted {dist:.3f}m in wrist")
        res = _refine_top_xy(o, self.f.plane, self.f.btn_xy, h_thresh=0.020, search_r=0.075, cam="front")
        if res is None:
            return Check(UNKNOWN, "button occluded in front")
        dist = float(np.linalg.norm(res[0] - self.f.btn_xy))
        return Check(OK) if dist <= 0.028 else Check(BROKEN, f"button shifted {dist:.3f}m in front")

    def resolve(self, window):
        if not window.frames:
            return None
        _, o_last = window.frames[-1]
        sc = _detect_scene(o_last, "front", h_min=0.006)
        btns = [ob for ob in sc.objects if ob.top > 0.022 and ob.area * 1e4 >= 28.0]
        if len(btns) == 1:
            xy = np.asarray(btns[0].xy, dtype=float)
            ref = _refine_top_xy(o_last, self.f.plane, xy, h_thresh=0.020, search_r=0.06, cam="front")
            if ref is not None:
                xy, top = ref
            else:
                top = float(btns[0].top)
            return Resolution(True, {"xy": xy.tolist(), "top": top}, "evidence:single_button")
        return None

    def best_guess(self, window):
        return Resolution(True, {"xy": self.f.btn_xy.tolist(), "top": self.f.btn_top}, "best_guess:keep_button")


class CubeTrackedPremise(Premise):
    """Verify the moving cube is tracked (not lost > 8 steps or ambiguously multi-cube)."""
    name = "cube_tracked"
    cost = 0
    stale_after = None

    def __init__(self, field_ref):
        self.f = field_ref

    def check(self, o, step):
        if self.f.stage().name in ("press", "retreat"):
            return Check(OK)
        if self.f.tracker.multi_moving_flagged and not self.f.tracker.multi_moving_resolved:
            return Check(BROKEN, "multiple moving cubes detected")
        if self.f.tracker.unseen_steps > 8:
            return Check(BROKEN, f"cube unseen for {self.f.tracker.unseen_steps} steps")
        if self.f.tracker.unseen_steps > 0:
            return Check(UNKNOWN, f"cube temporarily occluded ({self.f.tracker.unseen_steps})")
        return Check(OK)

    def resolve(self, window):
        if self.f.tracker.multi_moving_flagged and not self.f.tracker.multi_moving_resolved:
            return None
        if not window.frames:
            return None
        _, o_last = window.frames[-1]
        blobs = fast_high_blobs(o_last, self.f.plane, h_thresh=self.f.tracker.h_slice)
        cands = [b for b in blobs if np.linalg.norm(b["top_xy"] - self.f.btn_xy) > 0.055]
        if len(cands) == 1:
            return Resolution(True, {"xy": cands[0]["top_xy"].tolist()}, "evidence:single_reacquired")
        return None

    def best_guess(self, window):
        xy = self.f.tracker.last_xy if self.f.tracker.last_xy is not None else self.f.target_xy
        return Resolution(True, {"xy": xy.tolist()}, "best_guess:last_cube")


# --------------------------------------------------------------------------- #
# Main Task Field
# --------------------------------------------------------------------------- #

class StopCubeField:
    """Four-stage channel-potential field for StopCube with continuous tracking and arrival prediction."""

    def __init__(self, ctx, target_n: int, btn_xy: np.ndarray, btn_top: float,
                 target_xy: np.ndarray, target_top: float, target_r: float,
                 init_cube_xy: Optional[np.ndarray], cube_top: float,
                 plane: np.ndarray, sheet: asr.AnswerSheet, ladder: pr.FallbackLadder,
                 init_rgb: np.ndarray, triggers: list[str], allow_model: bool = True):
        self.ctx = ctx
        self.log = ctx.log
        self.target_n = int(target_n)
        self.btn_xy = np.asarray(btn_xy, dtype=float)
        self.btn_top = float(btn_top)
        self.target_xy = np.asarray(target_xy, dtype=float)
        self.target_top = float(target_top)
        self.target_r = float(target_r)
        self.plane = np.asarray(plane, dtype=float)
        self.sheet = sheet
        self.ladder = ladder
        self.init_rgb = init_rgb.copy()
        self.triggers = list(triggers)
        self.allow_model = bool(allow_model)

        # Calibrated on original RoboMME + fast-circle stress: z_ready = btn_top + 0.028m -> 4.0 steps to trigger
        self.ready_clearance = float(ctx.opts.get("ready_clearance", 0.028))
        self.press_depth = float(ctx.opts.get("press_depth", 0.015))
        self.press_lead_base = float(ctx.opts.get("press_lead", 3.2))
        self.approach_step = float(ctx.opts.get("approach_step", 0.022))
        self.press_step = float(ctx.opts.get("press_step", 0.014))

        self.tracker = StopCubeTracker(plane, self.btn_xy, self.target_xy, self.target_top,
                                       self.target_r, init_cube_xy, cube_top=cube_top, log=ctx.log)

        self.k = 0  # 0: approach_above, 1: approach_ready, 2: hover_wait, 3: press, 4: retreat
        self._changed = True
        self._wrist_refined = False
        self._press_steps = 0
        self._press_trigger_info: Optional[dict] = None
        self._step = 0

        self.monitor = PremiseMonitor(
            [CubeTrackedPremise(self), TargetPresentPremise(self), ButtonPresentPremise(self)],
            step_limit=ctx.step_limit,
            reserve=int(ctx.opts.get("reserve_steps", 60)),
            quiet=3,
            quiet_max=6,
            max_rebuilds=2,
            rebuild=self._rebuild,
            on_resolved=self._resolved,
            log=ctx.log,
            trace=ctx.trace,
        )
        self._stages = self._make_stages()

    @property
    def z_above(self) -> float:
        return max(0.125, self.btn_top + 0.095)

    @property
    def z_ready(self) -> float:
        return max(0.052, self.btn_top + self.ready_clearance)

    @property
    def z_press(self) -> float:
        return max(0.010, self.btn_top - self.press_depth)

    def _make_stages(self) -> list[Stage]:
        # Never share Bump objects between stages (Stage.__post_init__ mutates kappa in place).
        g_above = np.array([self.btn_xy[0], self.btn_xy[1], self.z_above])
        g_ready = np.array([self.btn_xy[0], self.btn_xy[1], self.z_ready])
        g_press = np.array([self.btn_xy[0], self.btn_xy[1], self.z_press])
        g_retreat = np.array([self.btn_xy[0], self.btn_xy[1], self.z_above + 0.02])

        def _target_bumps():
            if np.linalg.norm(self.target_xy - self.btn_xy) > 0.14:
                return [Bump("target_zone", np.array([self.target_xy[0], self.target_xy[1], 0.02]),
                             np.array([0.055, 0.055, 0.045]))]
            return []

        return [
            Stage("approach_above", g_above, [0.015, 0.015, 0.020], Workspace(g_above, 0.0, 0.0),
                  _target_bumps(), prompt="move to the top of the button to prepare",
                  gripper=-1.0, transit_z=0.22, floor_z=0.05),
            Stage("approach_ready", g_ready, [0.012, 0.012, 0.012], Workspace(g_ready, 0.0, 0.0),
                  [], prompt="move to the top of the button to prepare",
                  gripper=-1.0, transit_z=self.z_above, floor_z=0.045),
            Stage("hover_wait", g_ready, [0.010, 0.010, 0.010], Workspace(g_ready, 0.0, 0.0),
                  [], prompt="remain static",
                  gripper=-1.0, transit_z=self.z_above, floor_z=0.045),
            Stage("press", g_press, [0.010, 0.010, 0.008], Workspace(g_press, 0.0, 0.0),
                  [], prompt="press the button to stop the cube on the target",
                  gripper=-1.0, transit_z=self.z_ready, floor_z=0.010),
            Stage("retreat", g_retreat, [0.015, 0.015, 0.020], Workspace(g_retreat, 0.0, 0.0),
                  [], prompt="press the button to stop the cube on the target",
                  gripper=-1.0, transit_z=self.z_above + 0.04, floor_z=0.020),
        ]

    def _record_sheet_call(self, kind: str, ans):
        if ans is not None and not getattr(ans, "cached", False):
            self.ctx.calls.append({"kind": kind, "ok": bool(getattr(ans, "ok", False)),
                                   "ids": getattr(ans, "ids", []), "confidence": getattr(ans, "confidence", ""),
                                   "reason": getattr(ans, "reason", "")})

    # ---- premise resolution ----
    def _rebuild(self, window, info):
        if not self.allow_model or not window.frames:
            return None
        self.triggers.append(f"premise_rebuild:{','.join(info.get('broken', []))}")
        _, o_last = window.frames[-1]
        sc = _detect_scene(o_last, "front", h_min=0.005)
        if not sc.objects:
            return None
        broken = set(info.get("broken", []))
        out = {}
        if "cube_tracked" in broken:
            q = (f"Instruction: {self.ctx.instruction!r}. Multiple or lost cubes were observed. "
                 f"Which numbered object in the current frame is the moving cube that must be stopped on the target?")
            keys = [("initial frame (t=0)", self.init_rgb)]
            ans = self.sheet.ask(q, sc.objects, o_last.rgb, keys=keys, mark_keys=False,
                                 n_answers=1, blends=0, crops=1)
            self._record_sheet_call("rebuild:cube", ans)
            if ans.ok:
                ob = next((x for x in sc.objects if x.id == ans.ids[0]), None)
                if ob is not None:
                    out["cube_tracked"] = Resolution(True, {"xy": list(ob.xy)}, "model:answer_sheet")
        if "target_present" in broken:
            q = f"Instruction: {self.ctx.instruction!r}. Which numbered object is the flat circular target on the table?"
            ans = self.sheet.ask(q, sc.objects, o_last.rgb, keys=[], n_answers=1, blends=0, crops=0)
            self._record_sheet_call("rebuild:target", ans)
            if ans.ok:
                ob = next((x for x in sc.objects if x.id == ans.ids[0]), None)
                if ob is not None:
                    out["target_present"] = Resolution(True, {"xy": list(ob.xy), "top": float(ob.top),
                                                              "r": float(np.sqrt(ob.area / np.pi))}, "model:answer_sheet")
        if "button_present" in broken:
            q = f"Instruction: {self.ctx.instruction!r}. Which numbered object is the push-button to press?"
            ans = self.sheet.ask(q, sc.objects, o_last.rgb, keys=[], n_answers=1, blends=0, crops=0)
            self._record_sheet_call("rebuild:button", ans)
            if ans.ok:
                ob = next((x for x in sc.objects if x.id == ans.ids[0]), None)
                if ob is not None:
                    out["button_present"] = Resolution(True, {"xy": list(ob.xy), "top": float(ob.top)},
                                                       "model:answer_sheet")
        return out or None

    def _resolved(self, name: str, r: Resolution):
        if r.value is None:
            return
        if name == "target_present":
            self.target_xy = np.asarray(r.value["xy"], dtype=float)
            self.target_top = float(r.value.get("top", self.target_top))
            self.target_r = float(r.value.get("r", self.target_r))
            self.tracker.update_target(self.target_xy, self.target_top, self.target_r)
            self._stages = self._make_stages()
            self._changed = True
        elif name == "button_present":
            self.btn_xy = np.asarray(r.value["xy"], dtype=float)
            self.btn_top = float(r.value.get("top", self.btn_top))
            self.tracker.update_button(self.btn_xy)
            self._wrist_refined = False
            self._stages = self._make_stages()
            if self.k == 2:
                self.k = 1
            self._changed = True
        elif name == "cube_tracked":
            self.tracker.select_cube_near(np.asarray(r.value["xy"], dtype=float), self._step)

    # ---- runtime interface ----
    def stage(self) -> Stage:
        return self._stages[min(self.k, len(self._stages) - 1)]

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def forced_plan(self, o):
        """Channel-potential descent on field.py (empty policy workspace; press named with 'contact')."""
        st = self.stage()
        if st.name == "approach_above":
            pts, _ = correction_path(st, o.p, steps=4, max_step=self.approach_step, budget=0.12)
            return {"name": "channel-potential approach above button", "points": pts, "grippers": [-1.0] * len(pts)}
        if st.name == "approach_ready":
            pts, _ = correction_path(st, o.p, steps=2, max_step=0.018, budget=0.05)
            return {"name": "channel-potential descend to ready hover", "points": pts, "grippers": [-1.0] * len(pts)}
        if st.name == "hover_wait":
            pts, _ = correction_path(st, o.p, steps=1, max_step=0.008, budget=0.02)
            return {"name": "channel-potential hover wait", "points": pts, "grippers": [-1.0]}
        if st.name == "press":
            pts, _ = correction_path(st, o.p, steps=6, max_step=self.press_step, budget=0.10)
            return {"name": "channel-potential button press contact", "points": pts, "grippers": [-1.0] * len(pts)}
        if st.name == "retreat":
            pts, _ = correction_path(st, o.p, steps=6, max_step=0.018, budget=0.12)
            return {"name": "channel-potential retreat after press", "points": pts, "grippers": [-1.0] * len(pts)}
        return None

    def _should_trigger_press(self, o) -> Optional[dict]:
        """Check whether the cube is approaching target visit N and within dynamic press lead time."""
        tr = self.tracker
        if tr.visits != self.target_n - 1 or tr.in_visit:
            return None
        if tr.last_xy is None or len(tr.all_hist) < 3:
            return None
        d_btn_xy = float(np.linalg.norm(o.p[:2] - self.btn_xy))
        if d_btn_xy > 0.026 or o.p[2] > self.z_ready + 0.055:
            return None

        extra_z = max(0.0, float(o.p[2]) - self.z_ready)
        lead_steps = self.press_lead_base + extra_z / max(self.press_step, 0.008)

        d_now = float(np.linalg.norm(tr.last_xy - self.target_xy))
        if d_now <= min(0.018, self.target_r * 0.65):
            v_now = tr.all_hist[-1] - tr.all_hist[-2]
            v_close = float(np.dot(v_now, (self.target_xy - tr.last_xy) / max(d_now, 1e-6)))
            if v_close > -0.005:
                return {"mode": "emergency_in_zone", "tau": 0.0, "d_miss": d_now,
                        "d_now": d_now, "lead": round(lead_steps, 2)}

        hist = tr.obs_hist if tr.unseen_steps == 0 else tr.all_hist
        tau, d_miss, model_name = predict_arrival(hist, self.target_xy, max_tau=max(8.0, lead_steps + 3.0))
        miss_thresh = min(0.020, max(0.015, self.target_r * 0.65))
        if tau is not None and d_miss <= miss_thresh and tau <= lead_steps + 0.30:
            return {"mode": model_name, "tau": round(tau, 2), "d_miss": round(d_miss, 4),
                    "d_now": round(d_now, 4), "lead": round(lead_steps, 2)}
        return None

    def update(self, o) -> list[str]:
        self._step = o.step
        ev = []

        tinfo = self.tracker.step(o, o.step)
        ev.extend(tinfo["events"])
        self.monitor.update(o, o.step)

        if self.k == 0:  # approach_above
            d_xy = float(np.linalg.norm(o.p[:2] - self.btn_xy))
            if d_xy <= 0.025 and o.p[2] <= self.z_above + 0.030:
                if not self._wrist_refined and o.wrist_depth is not None and o.wrist_extrinsic is not None:
                    ref = _refine_top_xy(o, self.plane, self.btn_xy, h_thresh=0.020, search_r=0.045, cam="wrist")
                    if ref is not None:
                        w_xy, w_top = ref
                        if np.linalg.norm(w_xy - self.btn_xy) <= 0.025:
                            self.btn_xy = w_xy
                            if 0.018 <= w_top <= 0.060:
                                self.btn_top = w_top
                            self.tracker.update_button(self.btn_xy)
                            self._stages = self._make_stages()
                            ev.append(f"wrist refine btn={np.round(self.btn_xy,4).tolist()} top={self.btn_top:.3f}")
                    self._wrist_refined = True
                self.k = 1
                self._changed = True
                ev.append("approach_above done")

        elif self.k == 1:  # approach_ready
            d_xy = float(np.linalg.norm(o.p[:2] - self.btn_xy))
            trig = self._should_trigger_press(o)
            if trig is not None and not self.monitor.hold:
                self.k = 3
                self._press_steps = 0
                self._press_trigger_info = dict(trig, step=o.step, visits=self.tracker.visits)
                self._changed = True
                ev.append(f"early trigger press ({trig})")
            elif d_xy <= 0.020 and abs(o.p[2] - self.z_ready) <= 0.012:
                self.k = 2
                self._changed = True
                ev.append(f"ready hover z={o.p[2]:.3f}")

        elif self.k == 2:  # hover_wait
            if not self.monitor.hold:
                trig = self._should_trigger_press(o)
                if trig is not None:
                    self.k = 3
                    self._press_steps = 0
                    self._press_trigger_info = dict(trig, step=o.step, visits=self.tracker.visits)
                    self._changed = True
                    ev.append(f"TRIGGER press for visit #{self.target_n}: {trig}")
                elif self.tracker.visits >= self.target_n:
                    d_now = float(np.linalg.norm(self.tracker.last_xy - self.target_xy)) if self.tracker.last_xy is not None else 999.0
                    if d_now <= max(0.055, self.target_r * 1.5):
                        self.k = 3
                        self._press_steps = 0
                        self._press_trigger_info = {"mode": "late_catch", "step": o.step, "d_now": round(d_now, 4),
                                                    "visits": self.tracker.visits}
                        self._changed = True
                        ev.append(f"late catch press d={d_now:.3f}")

        elif self.k == 3:  # press
            self._press_steps += 1
            if o.p[2] <= self.btn_top - 0.002 or self._press_steps >= 8:
                self.k = 4
                self._changed = True
                ev.append(f"press bottom z={o.p[2]:.3f} after {self._press_steps} steps")

        return ev

    def ledger(self) -> dict:
        return {
            "stage": self.stage().name,
            "target_n": self.target_n,
            "visits": self.tracker.visits,
            "visit_ts": self.tracker.visit_ts,
            "btn_xy": np.round(self.btn_xy, 4).tolist(),
            "btn_top": round(self.btn_top, 4),
            "target_xy": np.round(self.target_xy, 4).tolist(),
            "target_r": round(self.target_r, 4),
            "press_trigger": self._press_trigger_info,
            "occluded_steps": self.tracker.total_occluded,
            "triggers": self.triggers,
            "ladder": self.ladder.counts(),
            "answer_sheet": self.sheet.stats(),
            "premises": self.monitor.ledger(),
        }


# --------------------------------------------------------------------------- #
# Entry point: build_plus(ctx)
# --------------------------------------------------------------------------- #


def _find_low_slice_targets(o, plane: np.ndarray, btn_xy: np.ndarray) -> list[pg.GeoObject]:
    """Isolate flat target disc (5mm <= h <= 20mm) even when touching the button base or cube at t=0."""
    world = pg.backproject(np.asarray(o.depth).squeeze(), o.extrinsic, None)
    rgb = np.asarray(o.rgb)
    fin = np.all(np.isfinite(world), axis=-1)
    h = world[..., 2] - (plane[0] * world[..., 0] + plane[1] * world[..., 1] + plane[2])
    # Mask out the button square base around its cap centre and any tall pixels (>21mm, cube/cap)
    not_btn = (np.abs(world[..., 0] - btn_xy[0]) > 0.043) | (np.abs(world[..., 1] - btn_xy[1]) > 0.043)
    tall = fin & (h > 0.021)
    tall_dil = ndimage.binary_dilation(tall, iterations=2)
    m = (fin & (world[..., 0] > X_RANGE[0]) & (world[..., 0] < X_RANGE[1])
         & (world[..., 1] > Y_RANGE[0]) & (world[..., 1] < Y_RANGE[1])
         & (h >= 0.005) & (h <= 0.0205) & not_btn & ~tall_dil)
    if o.q is not None and len(np.asarray(o.q).ravel()) >= 7:
        eef = np.concatenate([np.asarray(o.p, dtype=float), np.asarray(getattr(o, "rpy", np.zeros(3)), dtype=float)])
        m = m & ~pg.robot_mask(world, np.asarray(o.q).ravel()[:7], eef, float(o.finger), 0.015)
    m = ndimage.binary_opening(m, iterations=1)
    lbl, n = ndimage.label(m, structure=np.ones((3, 3)))
    out = []
    oid = 80
    for i in range(1, n + 1):
        mi = lbl == i
        cnt = int(mi.sum())
        if cnt < 25:
            continue
        pts = world[mi]
        hi = h[mi]
        xy = pts[:, :2].mean(axis=0)
        span = pts[:, :2].max(axis=0) - pts[:, :2].min(axis=0)
        area = float(span[0] * span[1]) * 0.785
        if not (5.0 <= area * 1e4 <= 140.0):
            continue
        ys, xs = np.where(mi)
        oid += 1
        out.append(pg.GeoObject(
            id=oid, xy=xy.tolist(), top=float(np.percentile(hi, 90)), area=area,
            length=float(max(span)), width=float(min(span)), yaw=0.0,
            shape="round", kind="object",
            n_cells=cnt, pixel=[float(xs.mean()), float(ys.mean())],
            bbox=[int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
            n_pixels=cnt,
            colour={"name": "unknown", "rgb": np.median(rgb[mi], axis=0).astype(int).tolist()},
            edge=False,
        ))
    return out


def _find_rgb_target_candidates(o, plane: np.ndarray, exclude_xys: list[np.ndarray]) -> list[pg.GeoObject]:
    """Fallback visual disc candidates when a target is completely flat (top < 3.5mm) and missed by depth."""
    rgb = np.asarray(o.rgb)
    world = pg.backproject(np.asarray(o.depth).squeeze(), o.extrinsic, None)
    fin = np.all(np.isfinite(world), axis=-1)
    h = world[..., 2] - (plane[0] * world[..., 0] + plane[1] * world[..., 1] + plane[2])
    tab = (fin & (np.abs(h) < 0.010)
           & (world[..., 0] > -0.35) & (world[..., 0] < 0.30)
           & (world[..., 1] > -0.35) & (world[..., 1] < 0.35))
    if int(tab.sum()) < 200:
        return []
    tab_rgb = rgb[tab].astype(float)
    med = np.median(tab_rgb, axis=0)
    mad = np.maximum(np.median(np.abs(tab_rgb - med), axis=0), 8.0)
    diff = np.sqrt(np.sum(((rgb.astype(float) - med) / (mad * 2.5)) ** 2, axis=-1))
    m = tab & (diff > 2.2)
    m = ndimage.binary_opening(m, iterations=1)
    lbl, n = ndimage.label(m, structure=np.ones((3, 3)))
    out = []
    oid = 100
    for i in range(1, n + 1):
        mi = lbl == i
        cnt = int(mi.sum())
        if cnt < 25:
            continue
        pts = world[mi]
        xy = pts[:, :2].mean(axis=0)
        if any(np.linalg.norm(xy - ex) < 0.05 for ex in exclude_xys):
            continue
        ys, xs = np.where(mi)
        span = pts[:, :2].max(axis=0) - pts[:, :2].min(axis=0)
        area = float(span[0] * span[1]) * 0.785
        if not (4.0 <= area * 1e4 <= 150.0):
            continue
        oid += 1
        out.append(pg.GeoObject(
            id=oid, xy=xy.tolist(), top=0.005, area=area,
            length=float(max(span)), width=float(min(span)), yaw=0.0,
            shape="round", kind="object",
            n_cells=cnt, pixel=[float(xs.mean()), float(ys.mean())],
            bbox=[int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
            n_pixels=cnt,
            colour={"name": "unknown", "rgb": np.median(rgb[mi], axis=0).astype(int).tolist()},
            edge=False,
        ))
    return out


def _pick_from_decision(d, cands: list[pg.GeoObject]):
    """Resolve FallbackLadder decision (model returns [id], evidence/heuristic returns GeoObject)."""
    if d.value is None:
        return None
    if d.route == "model" and isinstance(d.value, (list, tuple)) and d.value:
        cid = d.value[0]
        return next((x for x in cands if x.id == cid), None)
    return d.value


def build_plus(ctx):
    """Compile initial scene geometry, self-check evidence, call model only when uncertain, return StopCubeField."""
    variant = _active_variant(ctx)
    allow_model = variant not in ("no_model", "nomodel", "no_vlm")
    o0 = ctx.episode.obs
    log = ctx.log
    triggers = []

    sheet = asr.AnswerSheet(
        max_calls=int(ctx.max_calls),
        max_seconds=360,
        timeout=100,
        retries=0,
        cache_dir=ctx.out / "looks",
        log=log,
    )
    ladder = pr.FallbackLadder(log=log)

    def _ask_sheet(kind: str, q: str, cands: list[pg.GeoObject], hint: str = ""):
        if not allow_model or not cands:
            return None
        ans = sheet.ask(q, cands, o0.rgb, keys=[], hint=hint, n_answers=1, blends=0, crops=0)
        if not ans.cached:
            ctx.calls.append({"kind": kind, "ok": bool(ans.ok), "ids": ans.ids,
                              "confidence": ans.confidence, "reason": ans.reason})
        return ans

    # 1. Parse instruction
    parsed = parse_stop_instruction(ctx.instruction)
    target_n = parsed["target_n"]
    req_colours = parsed["colours"]

    # 2. Geometry-first detection on front view
    sc0 = _detect_scene(o0, "front", h_min=0.006, white_balance=True)
    plane = sc0.plane

    low_objs = [ob for ob in sc0.objects if 0.005 <= ob.top <= 0.022 and 4.0 <= ob.area * 1e4 <= 140.0]
    if not low_objs:
        sc_low = _detect_scene(o0, "front", h_min=0.0035, white_balance=True)
        low_objs = [ob for ob in sc_low.objects if 0.0035 <= ob.top <= 0.022 and 4.0 <= ob.area * 1e4 <= 140.0]
        if low_objs:
            sc0 = sc_low
            plane = sc0.plane

    hi_objs = [ob for ob in sc0.objects if ob.top > 0.022 and ob.area * 1e4 >= 4.0]
    btn_cands = [ob for ob in hi_objs if ob.area * 1e4 >= 28.0]
    if not btn_cands:
        btn_cands = list(hi_objs)

    flat_cands = []
    if not low_objs:
        flat_cands = _find_rgb_target_candidates(o0, plane, [np.asarray(b.xy) for b in hi_objs])
        triggers.append("flat_target_depth_miss")

    # 3. Evidence self-checks
    ev_n = ec.Evidence(target_n, (target_n is not None, [] if target_n is not None else ["target_n unparsed"]))
    ev_btn = ec.Evidence(
        btn_cands[0] if len(btn_cands) == 1 else None,
        ec.count_plausible(len(btn_cands), expected=1, tol=0, what="buttons"),
        ec.colours_found(btn_cands, [req_colours["button"]]) if "button" in req_colours else (True, []),
    )
    ev_tgt = ec.Evidence(
        low_objs[0] if len(low_objs) == 1 else None,
        ec.count_plausible(len(low_objs), expected=1, tol=0, what="targets"),
        ec.colours_found(low_objs, [req_colours["target"]]) if "target" in req_colours else (True, []),
    )

    # 3a. Resolve target_n via compile model call if regex failed
    if ev_n.uncertain:
        triggers.append("unparsed_target_n")
        if allow_model and ctx.skill is not None:
            ans = ctx.compile(retries=0)
            if ans and isinstance(ans.get("target_visit_n"), int) and 1 <= ans["target_visit_n"] <= 50:
                target_n = int(ans["target_visit_n"])
                log(f"build_plus: model parsed target_n={target_n}")
        if target_n is None:
            target_n = 3

    # 3b. Resolve button via FallbackLadder (evidence -> model -> heuristic)
    btn_heur = max(hi_objs, key=lambda ob: ob.area) if hi_objs else None
    if ev_btn.uncertain:
        triggers.append(f"uncertain_button:{';'.join(ev_btn.reasons)}")

    d_btn = ladder.decide(
        "button", needs_memory=False, evidence=ev_btn,
        ask=(lambda: _ask_sheet("compile:button",
                                f"Instruction: {ctx.instruction!r}. Which numbered object is the push-button to press?",
                                sc0.objects, hint=str(btn_heur.id) if btn_heur is not None else ""))
        if allow_model else None,
        heuristic=(lambda: btn_heur) if btn_heur is not None else None,
    )
    btn_obj = _pick_from_decision(d_btn, sc0.objects)
    if btn_obj is None:
        raise RuntimeError(f"StopCube: no button detected ({d_btn.reasons})")

    btn_xy = np.asarray(btn_obj.xy, dtype=float)
    btn_top = float(btn_obj.top)
    ref_btn = _refine_top_xy(o0, plane, btn_xy, h_thresh=max(0.018, btn_top - 0.012), search_r=0.055, cam="front")
    if ref_btn is not None:
        btn_xy, btn_top = ref_btn

    # If target merged with button base or cube at t=0 (e.g. touching button), separate it via low height slice!
    if not low_objs:
        sliced_low = _find_low_slice_targets(o0, plane, btn_xy)
        if sliced_low:
            low_objs = sliced_low
            flat_cands = []
            triggers = [t for t in triggers if t != "flat_target_depth_miss"]
            ev_tgt = ec.Evidence(
                low_objs[0] if len(low_objs) == 1 else None,
                ec.count_plausible(len(low_objs), expected=1, tol=0, what="targets"),
                ec.colours_found(low_objs, [req_colours["target"]]) if "target" in req_colours else (True, []),
            )

    # 3c. Resolve target via FallbackLadder (evidence -> model -> heuristic)
    tgt_pool = low_objs if low_objs else flat_cands
    tgt_cands_all = list(sc0.objects) + [
        c for c in flat_cands
        if all(np.linalg.norm(np.asarray(c.xy) - np.asarray(x.xy)) > 0.04 for x in sc0.objects)
    ]
    # Heuristic picks largest-area low candidate (or flat RGB candidate if depth missed)
    tgt_heur = max(tgt_pool, key=lambda ob: ob.area) if tgt_pool else None
    if ev_tgt.uncertain:
        triggers.append(f"uncertain_target:{';'.join(ev_tgt.reasons)}")

    d_tgt = ladder.decide(
        "target", needs_memory=False, evidence=ev_tgt,
        ask=(lambda: _ask_sheet(
            "compile:target",
            f"Instruction: {ctx.instruction!r}. Which numbered object is the flat circular bullseye target on the table?",
            tgt_cands_all, hint=str(tgt_heur.id) if tgt_heur is not None else ""))
        if allow_model else None,
        heuristic=(lambda: tgt_heur) if tgt_heur is not None else None,
    )
    tgt_obj = _pick_from_decision(d_tgt, tgt_cands_all)
    if tgt_obj is None:
        raise RuntimeError(f"StopCube: no target detected ({d_tgt.reasons})")
    target_xy = np.asarray(tgt_obj.xy, dtype=float)
    target_top = float(tgt_obj.top)
    target_r = float(np.clip(np.sqrt(tgt_obj.area / np.pi), 0.020, 0.060))

    # 3d. Initial cube candidate (dynamically verified by motion on steps 1..6!)
    cube_cands = [ob for ob in hi_objs if np.linalg.norm(np.asarray(ob.xy) - btn_xy) > 0.055]
    init_cube_xy = None
    cube_top = 0.030
    if len(cube_cands) == 1:
        c0 = cube_cands[0]
        ref_c = _refine_top_xy(o0, plane, np.asarray(c0.xy), h_thresh=max(0.014, target_top + 0.005), search_r=0.055, cam="front")
        if ref_c is not None:
            init_cube_xy, cube_top = ref_c
        else:
            init_cube_xy, cube_top = np.asarray(c0.xy, dtype=float), float(c0.top)
    elif len(cube_cands) > 1:
        if "cube" in req_colours:
            triggers.append(f"multi_cube_with_colour:{req_colours['cube']}")
            ev_cube = ec.Evidence(None, ec.count_plausible(len(cube_cands), expected=1, tol=0, what="cubes"))
            d_cube = ladder.decide(
                "cube", needs_memory=False, evidence=ev_cube,
                ask=(lambda: _ask_sheet("compile:cube",
                                        f"Instruction: {ctx.instruction!r}. Which numbered object is the cube to stop on the target?",
                                        sc0.objects))
                if allow_model else None,
                heuristic=lambda: cube_cands[0],
            )
            c_obj = _pick_from_decision(d_cube, sc0.objects)
            if c_obj is not None:
                init_cube_xy = np.asarray(c_obj.xy, dtype=float)
                cube_top = float(c_obj.top)
        else:
            init_cube_xy = None
            cube_top = float(np.median([c.top for c in cube_cands]))

    log(f"build_plus StopCube: N={target_n} btn={np.round(btn_xy,4).tolist()} (top={btn_top:.3f}) "
        f"target={np.round(target_xy,4).tolist()} (top={target_top:.3f}, r={target_r:.3f}) "
        f"init_cube={None if init_cube_xy is None else np.round(init_cube_xy,4).tolist()} "
        f"triggers={triggers} ladder={ladder.counts()} variant={variant}")

    return StopCubeField(
        ctx=ctx, target_n=target_n, btn_xy=btn_xy, btn_top=btn_top,
        target_xy=target_xy, target_top=target_top, target_r=target_r,
        init_cube_xy=init_cube_xy, cube_top=cube_top, plane=plane,
        sheet=sheet, ladder=ladder, init_rgb=o0.rgb, triggers=triggers,
        allow_model=allow_model,
    )
