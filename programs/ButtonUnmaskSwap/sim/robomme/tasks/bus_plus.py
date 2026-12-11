"""Compass2 fine skill for RoboMME-Plus ButtonUnmaskSwap (`bus`).

Task structure (original RoboMME and RoboMME-Plus):
1. At t=0, two grey push-buttons (~30-65 cm^2, top ~0.033 m) and 3-9 cubes (~12-16 cm^2, top ~0.034 m) are
   visible on the table. Plus may also have a tall static occluder wall (top > 0.12 m) blocking part of the
   front camera's view; the high wrist view at t=0 sees over it.
2. Containers (top ~0.072 m, ~25-45 cm^2) drop over the cubes (t=10 in Plus demos, t=32 in original RoboMME)
   and swap/move continuously or in discrete waves.
3. The robot must press both buttons once (before pickup and before control step 180; last allowed step 179),
   then pick up the containers hiding the requested colored cubes in the order given by the instruction,
   putting down each container between consecutive picks.

No simulator state or privileged metadata is read at run time: only RGB-D, camera extrinsics, robot state,
and the instruction.
"""
from __future__ import annotations

import re
from typing import Optional

import numpy as np
from scipy.optimize import linear_sum_assignment

from field import Bump, Stage, Workspace, correction_path
from tasks import answer_sheet as asr
from tasks import evidence_check as ec
from tasks import plus_geo as pg
from tasks import plus_retry as pr
from tasks.premises import BROKEN, OK, UNKNOWN, Check, Premise, PremiseMonitor, Resolution
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="ButtonUnmaskSwap",
    build_plus="tasks.bus_plus:build_plus",
    skill="bus",
    injector="tools.bus.inject:make",
    opts={"max_model_calls": 6, "reserve_steps": 160},
)

COLOR_WORDS = (
    "red", "green", "blue", "yellow", "purple", "violet",
    "magenta", "orange", "cyan", "white", "black", "grey", "gray",
)

TABLE_X_BOUNDS = (-0.36, 0.20)
TABLE_Y_BOUNDS = (-0.30, 0.30)

GRASP_OFFSETS = {
    "center": (0.0, 0.0),
    "px_05": (0.005, 0.0),
    "nx_05": (-0.005, 0.0),
    "py_05": (0.0, 0.005),
    "ny_05": (0.0, -0.005),
    "px_09": (0.009, 0.0),
    "nx_09": (-0.009, 0.0),
    "py_09": (0.0, 0.009),
    "ny_09": (0.0, -0.009),
}


def parse_target_colors(instruction: str) -> list[str]:
    """Extract ordered target cube colors from the task instruction."""
    text = (instruction or "").lower()
    matches = re.findall(r"(?:hiding|hide)\s+(?:the\s+)?([a-z]+)\s+cube", text)
    colors = [m for m in matches if m in COLOR_WORDS]
    if colors:
        return colors
    tail = text.split("then", 1)[-1]
    tokens = re.findall(r"[a-z]+", tail)
    return [tok for tok in tokens if tok in COLOR_WORDS]


def _dist2d(a, b) -> float:
    return float(np.linalg.norm(np.asarray(a, dtype=float)[:2] - np.asarray(b, dtype=float)[:2]))


def _frames_from_obs(o):
    ff = pg.frame_from_obs(o, "front")
    fw = None
    if getattr(o, "wrist_depth", None) is not None and getattr(o, "wrist_extrinsic", None) is not None:
        fw = pg.frame_from_obs(o, "wrist")
    return ff, fw


def _detect_initial_scene(o, white_balance: bool = False):
    """Run geometry-first detection at t=0 using both front and wrist views."""
    ff, fw = _frames_from_obs(o)
    sf = pg.detect(ff, white_balance=white_balance)
    occluders = [ob for ob in sf.dropped if ob.kind == "tall"]
    both = pg.detect_views([ff, fw], white_balance=white_balance) if fw is not None else sf
    return sf, both, occluders


def _classify_t0(scene: pg.Scene):
    """Separate buttons, cubes, and any pre-existing containers at t=0."""
    low = [ob for ob in scene.objects if ob.top <= 0.056]
    high = [ob for ob in scene.objects if ob.top > 0.056]

    btns = [ob for ob in low if ob.area >= 0.0022]
    if len(btns) != 2:
        cand = sorted([ob for ob in low if ob.xy[0] < -0.08], key=lambda x: -x.area)
        btns = cand[:2] if len(cand) >= 2 else sorted(low, key=lambda x: -x.area)[:2]
    btns = sorted(btns, key=lambda b: (-float(b.xy[1]), float(b.xy[0])))

    btn_xys = [np.asarray(b.xy, dtype=float) for b in btns]
    cubes = [
        ob for ob in low
        if ob not in btns and all(_dist2d(ob.xy, bxy) > 0.045 for bxy in btn_xys)
    ]
    return btns, cubes, high


def _extract_containers(scene: pg.Scene, buttons_xy: list[np.ndarray],
                        min_top: float = 0.052, min_area: float = 0.0008) -> list[pg.GeoObject]:
    """Filter container detections (top >= min_top), dropping buttons and partial slivers near full bins."""
    raw = []
    for ob in scene.objects:
        if ob.top < min_top or ob.area < min_area:
            continue
        if any(_dist2d(ob.xy, bxy) < 0.042 and ob.top < 0.056 for bxy in buttons_xy):
            continue
        raw.append(ob)
    if not raw:
        return []

    raw.sort(key=lambda ob: -ob.area)
    areas = [ob.area for ob in raw if ob.area >= 0.0018]
    ref_area = float(np.median(areas)) if areas else raw[0].area
    kept: list[pg.GeoObject] = []
    for ob in raw:
        is_sliver = ob.area < 0.55 * ref_area
        if is_sliver and any(_dist2d(ob.xy, k.xy) < 0.058 for k in kept):
            continue
        kept.append(ob)
    return kept


class ContainerTracker:
    """Tracks cubes before covering and containers after covering with velocity prediction and occlusion handling."""

    def __init__(self, cubes: list[dict], buttons_xy: list[np.ndarray], occluders: list[pg.GeoObject],
                 target_colors: list[str]):
        self.buttons_xy = [np.asarray(b, dtype=float) for b in buttons_xy]
        self.occluders = list(occluders)
        self.target_colors = list(target_colors)

        self.covered = False
        self.t_cover: Optional[int] = None
        self.last_step = 0
        self.tracks: dict[int, dict] = {}
        self.next_id = 1
        self.holding_tid: Optional[int] = None
        self.completed_tids: set[int] = set()

        self.cubes: list[dict] = [
            {"id": idx + 1, "color": str(c["color"]).lower(), "xy": np.asarray(c["xy"], dtype=float).copy()}
            for idx, c in enumerate(cubes)
        ]

        self.max_free_speed = 0.0
        self.recent_speeds: list[float] = []
        self.merges: list[tuple[int, int, int]] = []
        self.close_events: list[tuple[int, int, int]] = []
        self.last_scene: Optional[pg.Scene] = None
        self.bin_top_ref: float = 0.058
        self.is_plus_bins: bool = False

    def _is_occluded_by_wall(self, xy: np.ndarray) -> bool:
        if not self.occluders:
            return False
        cam_xy = np.array([0.30, 0.0])
        for occ in self.occluders:
            oxy = np.asarray(occ.xy, dtype=float)
            if xy[0] >= oxy[0]:
                continue
            v_occ = oxy - cam_xy
            v_pt = xy - cam_xy
            d_occ = np.linalg.norm(v_occ)
            d_pt = np.linalg.norm(v_pt)
            if d_occ < 1e-4 or d_pt <= d_occ:
                continue
            proj = np.dot(v_pt, v_occ) / (d_occ * d_occ)
            perp = np.linalg.norm(v_pt - proj * v_occ)
            occ_rad = 0.5 * max(occ.length, occ.width, 0.05) + 0.025
            if perp < occ_rad:
                return True
        return False

    def _start_covered(self, step: int, containers: list[pg.GeoObject]):
        self.covered = True
        self.t_cover = step
        if containers:
            tops = [float(c.top) for c in containers]
            self.is_plus_bins = float(np.median(tops)) >= 0.066
            self.bin_top_ref = float(np.clip(np.percentile(tops, 75), 0.056, 0.080))
        bin_xys = [np.asarray(b.xy, dtype=float) for b in containers]
        n_c, n_b = len(self.cubes), len(bin_xys)
        matched_bins = set()
        assigned_cubes = set()

        if n_c > 0 and n_b > 0:
            cost = np.zeros((n_c, n_b), dtype=float)
            for i, c in enumerate(self.cubes):
                for j, bxy in enumerate(bin_xys):
                    cost[i, j] = float(np.linalg.norm(c["xy"] - bxy))
            ri, ci = linear_sum_assignment(cost)
            for i, j in zip(ri, ci):
                if cost[i, j] <= 0.09:
                    matched_bins.add(j)
                    assigned_cubes.add(i)
                    tid = self.next_id
                    self.next_id += 1
                    self.tracks[tid] = {
                        "id": tid,
                        "color": self.cubes[i]["color"],
                        "xy": bin_xys[j].copy(),
                        "vel": np.zeros(2, dtype=float),
                        "miss": 0,
                        "last_seen_xy": bin_xys[j].copy(),
                        "top": float(containers[j].top),
                        "area": containers[j].area,
                        "ambiguous": False,
                        "history": [(step, bin_xys[j].copy())],
                    }

        for i, c in enumerate(self.cubes):
            if i not in assigned_cubes:
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = {
                    "id": tid,
                    "color": c["color"],
                    "xy": c["xy"].copy(),
                    "vel": np.zeros(2, dtype=float),
                    "miss": 1,
                    "last_seen_xy": c["xy"].copy(),
                    "top": 0.060,
                    "area": 0.0035,
                    "ambiguous": False,
                    "history": [(step, c["xy"].copy())],
                }

        for j, b in enumerate(containers):
            if j not in matched_bins:
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = {
                    "id": tid,
                    "color": "empty",
                    "xy": bin_xys[j].copy(),
                    "vel": np.zeros(2, dtype=float),
                    "miss": 0,
                    "last_seen_xy": bin_xys[j].copy(),
                    "top": float(b.top),
                    "area": b.area,
                    "ambiguous": False,
                    "history": [(step, bin_xys[j].copy())],
                }

    def refine_target_from_wrist(self, o, tid: int) -> bool:
        """Use top-down wrist RGB-D at z >= 0.14 to remove front-camera oblique bias (~5 mm)."""
        if tid not in self.tracks:
            return False
        if getattr(o, "wrist_depth", None) is None or getattr(o, "wrist_extrinsic", None) is None:
            return False
        fw = pg.frame_from_obs(o, "wrist")
        sw = pg.detect(fw)
        cands = _extract_containers(sw, self.buttons_xy)
        if not cands:
            return False
        cands = [c for c in cands if 0.0014 <= c.area <= 0.0065 and c.top <= 0.11]
        if not cands:
            return False
        cur = self.tracks[tid]["xy"]
        near = min(cands, key=lambda c: _dist2d(c.xy, cur))
        d_cur = _dist2d(near.xy, cur)
        other_dists = [
            _dist2d(near.xy, tr["xy"])
            for oid, tr in self.tracks.items()
            if oid != tid and oid != self.holding_tid
        ]
        closer_than_others = not other_dists or d_cur < min(other_dists)
        front_ok = True
        if not self.occluders and self.last_scene is not None:
            fc = _extract_containers(self.last_scene, self.buttons_xy)
            if fc:
                front_ok = any(_dist2d(near.xy, c.xy) <= 0.055 for c in fc)
        if (d_cur <= 0.045 or (d_cur <= 0.055 and closer_than_others)) and front_ok:
            self.tracks[tid]["xy"] = np.asarray(near.xy, dtype=float).copy()
            self.tracks[tid]["last_seen_xy"] = np.asarray(near.xy, dtype=float).copy()
            self.tracks[tid]["miss"] = 0
            return True
        return False

    def update(self, o, step: int, white_balance: bool = False):
        dt_steps = max(1, step - self.last_step)
        dt = dt_steps / 20.0
        self.last_step = step

        ff = pg.frame_from_obs(o, "front")
        use_wrist = (
            getattr(o, "wrist_depth", None) is not None
            and getattr(o, "wrist_extrinsic", None) is not None
            and o.p[2] >= 0.155
            and (o.p[2] > 0.20 or bool(self.occluders))
        )
        if use_wrist:
            fw = pg.frame_from_obs(o, "wrist")
            scene = pg.detect_views([ff, fw], white_balance=white_balance)
        else:
            scene = pg.detect(ff, white_balance=white_balance)
        self.last_scene = scene

        containers = _extract_containers(scene, self.buttons_xy)

        if not self.covered:
            if len(containers) >= max(2, len(self.cubes) - 1) and len(containers) >= 2:
                self._start_covered(step, containers)
                return
            low_objs = [
                ob for ob in scene.objects
                if ob.top <= 0.056 and all(_dist2d(ob.xy, bxy) > 0.045 for bxy in self.buttons_xy)
            ]
            if low_objs and self.cubes:
                cost = np.zeros((len(self.cubes), len(low_objs)), dtype=float)
                for i, c in enumerate(self.cubes):
                    for j, ob in enumerate(low_objs):
                        cost[i, j] = float(np.linalg.norm(c["xy"] - np.asarray(ob.xy)))
                ri, ci = linear_sum_assignment(cost)
                for i, j in zip(ri, ci):
                    if cost[i, j] <= 0.05:
                        self.cubes[i]["xy"] = np.asarray(low_objs[j].xy, dtype=float).copy()
            return

        tcp_xy = np.asarray(o.p[:2], dtype=float)
        if self.holding_tid is not None and self.holding_tid in self.tracks:
            self.tracks[self.holding_tid]["xy"] = tcp_xy.copy()
            self.tracks[self.holding_tid]["vel"] = np.zeros(2, dtype=float)
            self.tracks[self.holding_tid]["miss"] = 0
            containers = [
                c for c in containers
                if not (o.p[2] > 0.095 and _dist2d(c.xy, tcp_xy) < 0.075 and c.top > 0.085)
            ]

        active_tids = [tid for tid in sorted(self.tracks) if tid != self.holding_tid]
        if not active_tids:
            return

        preds = {}
        for tid in active_tids:
            tr = self.tracks[tid]
            damp = 0.72 ** min(tr["miss"], 8)
            p = tr["xy"] + tr["vel"] * dt * damp
            last_xy = tr.get("last_seen_xy", tr["xy"])
            if tr["miss"] >= 4:
                delta = p - last_xy
                dn = float(np.linalg.norm(delta))
                if dn > 0.10:
                    p = last_xy + delta * (0.10 / dn)
            p[0] = float(np.clip(p[0], TABLE_X_BOUNDS[0], TABLE_X_BOUNDS[1]))
            p[1] = float(np.clip(p[1], TABLE_Y_BOUNDS[0], TABLE_Y_BOUNDS[1]))
            preds[tid] = p

        matched_tids = set()
        matched_dets = set()
        step_speeds = []
        if containers:
            det_xys = [np.asarray(c.xy, dtype=float) for c in containers]
            def _accept_match(tid: int, j: int):
                tr = self.tracks[tid]
                new_xy = det_xys[j]
                raw_vel = (new_xy - tr["xy"]) / max(dt, 1e-3)
                sp = float(np.linalg.norm(raw_vel))
                if (not cont_now and sp < 1.2) or (cont_now and tr["miss"] <= 4 and sp < 0.85):
                    tr["vel"] = 0.65 * raw_vel + 0.35 * tr["vel"]
                    if not (o.p[2] < 0.17 and _dist2d(new_xy, tcp_xy) < 0.085):
                        step_speeds.append(sp)
                elif cont_now and tr["miss"] > 4:
                    tr["vel"] = tr["vel"] * 0.5
                tr["xy"] = new_xy.copy()
                tr["last_seen_xy"] = new_xy.copy()
                tr["top"] = float(containers[j].top)
                tr["miss"] = 0
                tr["area"] = containers[j].area
                tr["history"].append((step, new_xy.copy()))
                if len(tr["history"]) > 40:
                    tr["history"] = tr["history"][-40:]
                matched_tids.add(tid)
                matched_dets.add(j)

            cont_now = len(self.recent_speeds) >= 8 and float(np.median(self.recent_speeds[-8:])) > 0.045
            # Pass 1: golden-middle gate (0.075..0.123 m) keeps active/swap tracks accurate without teleporting
            cost = np.zeros((len(active_tids), len(det_xys)), dtype=float)
            for i, tid in enumerate(active_tids):
                for j, dxy in enumerate(det_xys):
                    c = float(np.linalg.norm(preds[tid] - dxy))
                    if tid not in self.completed_tids and self.tracks[tid]["miss"] >= 2:
                        for ctid in self.completed_tids:
                            ctr = self.tracks.get(ctid)
                            if ctr is not None and ctr["miss"] >= 1 and float(np.linalg.norm(ctr["xy"] - dxy)) < 0.055:
                                c += 0.08
                                break
                    cost[i, j] = c
            ri, ci = linear_sum_assignment(cost)
            for i, j in zip(ri, ci):
                tid = active_tids[i]
                tr = self.tracks[tid]
                gate = (0.065 + 0.005 * min(tr["miss"], 10)) if cont_now else (0.075 + 0.006 * min(tr["miss"], 8))
                if cost[i, j] <= gate:
                    _accept_match(tid, j)

            # Pass 2: long-occlusion recovery (miss >= 14) on still-unmatched tracks vs unmatched detections
            rem_tids = [tid for tid in active_tids if tid not in matched_tids and self.tracks[tid]["miss"] >= 14]
            rem_dets = [j for j in range(len(det_xys)) if j not in matched_dets]
            if rem_tids and rem_dets:
                cost2 = np.zeros((len(rem_tids), len(rem_dets)), dtype=float)
                for ii, tid in enumerate(rem_tids):
                    lxy = self.tracks[tid].get("last_seen_xy", preds[tid])
                    for jj, j in enumerate(rem_dets):
                        dxy = det_xys[j]
                        c2 = min(float(np.linalg.norm(preds[tid] - dxy)), float(np.linalg.norm(lxy - dxy)))
                        if tid not in self.completed_tids:
                            for ctid in self.completed_tids:
                                ctr = self.tracks.get(ctid)
                                if ctr is not None and ctr["miss"] >= 1 and float(np.linalg.norm(ctr["xy"] - dxy)) < 0.065:
                                    c2 += 0.25
                                    break
                        cost2[ii, jj] = c2
                ri2, ci2 = linear_sum_assignment(cost2)
                for ii, jj in zip(ri2, ci2):
                    if cost2[ii, jj] <= 0.18:
                        _accept_match(rem_tids[ii], rem_dets[jj])

        for tid in active_tids:
            if tid not in matched_tids:
                tr = self.tracks[tid]
                if o.p[2] < 0.22 and _dist2d(tr["xy"], tcp_xy) < 0.085 and np.linalg.norm(tr["vel"]) < 0.03:
                    tr["vel"] = np.zeros(2, dtype=float)
                    tr["miss"] = min(tr["miss"] + 1, 2)
                else:
                    tr["vel"] = tr["vel"] * (0.72 ** min(dt_steps, 4))
                    tr["xy"] = preds[tid].copy()
                    tr["miss"] += dt_steps

        cont_steady = len(self.recent_speeds) >= 8 and float(np.median(self.recent_speeds[-8:])) > 0.045
        close_r = 0.060 if cont_steady else 0.068
        for idx_a in range(len(active_tids)):
            ta = self.tracks[active_tids[idx_a]]
            for idx_b in range(idx_a + 1, len(active_tids)):
                tb = self.tracks[active_tids[idx_b]]
                d = _dist2d(ta["xy"], tb["xy"])
                if d < close_r:
                    self.close_events.append((step, ta["id"], tb["id"]))
                    sp_thr = 0.065 if cont_steady else 0.04
                    moving_near = max(float(np.linalg.norm(ta["vel"])), float(np.linalg.norm(tb["vel"]))) > sp_thr
                    if (ta["miss"] >= 4 and tb["miss"] >= 4) or (not cont_steady and (ta["miss"] >= 1 or tb["miss"] >= 1) and moving_near):
                        ta["ambiguous"] = True
                        tb["ambiguous"] = True
                        self.merges.append((step, ta["id"], tb["id"]))

        self.max_free_speed = max(step_speeds) if step_speeds else 0.0
        self.recent_speeds.append(self.max_free_speed)
        if len(self.recent_speeds) > 25:
            self.recent_speeds = self.recent_speeds[-25:]

    def assign_color(self, best_tid: int, color: str, xy: np.ndarray):
        if best_tid not in self.tracks:
            return
        if best_tid in self.completed_tids:
            avail = [t for t in self.tracks if t not in self.completed_tids]
            if avail:
                best_tid = min(avail, key=lambda t: _dist2d(self.tracks[t]["xy"], xy))
        old_color = self.tracks[best_tid]["color"]
        for tid, tr in self.tracks.items():
            if tid != best_tid and ec.same_colour(tr["color"], color):
                tr["color"] = old_color if not ec.same_colour(old_color, color) else "unknown"
                tr["ambiguous"] = False
        self.tracks[best_tid]["color"] = color
        self.tracks[best_tid]["xy"] = np.asarray(xy, dtype=float).copy()
        self.tracks[best_tid]["last_seen_xy"] = np.asarray(xy, dtype=float).copy()
        self.tracks[best_tid]["ambiguous"] = False
        self.tracks[best_tid]["miss"] = 0

    def find_by_color(self, color: str) -> list[dict]:
        if not self.covered:
            cands = [c for c in self.cubes if ec.same_colour(c["color"], color)]
            return [{"id": c["id"], "xy": c["xy"], "color": c["color"], "miss": 0, "ambiguous": False} for c in cands]
        cands = [tr for tr in self.tracks.values() if ec.same_colour(tr["color"], color)]
        cands.sort(key=lambda tr: (tr["ambiguous"], tr["miss"]))
        return cands

    def summary(self) -> dict:
        return {
            "started": True,
            "covered": self.covered,
            "t_cover": self.t_cover,
            "n_merges": len(self.merges),
            "tracks": {
                str(tid): {"color": tr["color"], "xy": np.round(tr["xy"], 3).tolist(), "miss": tr["miss"],
                           "ambiguous": tr["ambiguous"]}
                for tid, tr in self.tracks.items()
            },
        }


class TargetContainerKnown(Premise):
    """Premise: the current target container track is healthy and unambiguous."""
    name = "target_container_known"
    cost = 0
    stale_after = 20

    def __init__(self, field: "ButtonUnmaskSwapField"):
        self.field = field

    def check(self, o, step):
        if not self.field.in_pick_phase():
            return Check(OK)
        cands = self.field.tracker.find_by_color(self.field.current_color())
        if not cands:
            return Check(BROKEN, f"no track for color {self.field.current_color()}")
        tr = cands[0]
        if tr.get("ambiguous"):
            return Check(BROKEN, f"track {tr['id']} ambiguous after crossing/occlusion")
        if _dist2d(tr["xy"], o.p[:2]) < 0.090 and o.p[2] < 0.22 and not self.field.continuous_motion:
            return Check(OK)
        if tr["miss"] > 8:
            if self.field.tracker._is_occluded_by_wall(tr["xy"]):
                return Check(UNKNOWN, f"target track {tr['id']} behind occluder (miss={tr['miss']})")
            return Check(BROKEN, f"target track {tr['id']} unseen for {tr['miss']} steps")
        return Check(OK)

    def resolve(self, window):
        cands = self.field.tracker.find_by_color(self.field.current_color())
        if cands and not cands[0].get("ambiguous") and cands[0]["miss"] <= 4:
            return Resolution(True, cands[0]["xy"].tolist(), "evidence:reacquired")
        return None

    def best_guess(self, window):
        cands = self.field.tracker.find_by_color(self.field.current_color())
        if cands:
            return Resolution(True, cands[0]["xy"].tolist(), "best_guess:last_track", uncertain=True)
        return Resolution(False, None, "no_track")


class ButtonUnmaskSwapField:
    """Task field for ButtonUnmaskSwap (original RoboMME and RoboMME-Plus)."""

    _FORCED_PHASES = {
        "btn1_app", "btn1_press", "btn1_ret",
        "btn2_app", "btn2_press", "btn2_ret",
        "wait_settle", "reperceive_lift", "approach_pick", "pre_grasp",
        "putdown_force", "retreat", "done",
    }

    def __init__(self, ctx, buttons_xy: list[np.ndarray], tracker: ContainerTracker,
                 occluders: list[pg.GeoObject], target_colors: list[str],
                 sheet: asr.AnswerSheet, ladder: pr.FallbackLadder, fc: pr.FailureCounter,
                 t0_rgb: Optional[np.ndarray] = None, initial_uncertain: bool = False):
        self.ctx = ctx
        self.log = ctx.log
        self.buttons_xy = [np.asarray(b, dtype=float) for b in buttons_xy]
        self.tracker = tracker
        self.occluders = list(occluders)
        self.target_colors = list(target_colors)
        self.sheet = sheet
        self.ladder = ladder
        self.fc = fc
        self.t0_rgb = t0_rgb
        self.t_pre_cover_rgb: Optional[np.ndarray] = None
        self._last_obs = None
        self.key_frames: list[tuple[str, np.ndarray]] = []
        self.initial_uncertain = initial_uncertain

        self.target_idx = 0
        self.phase = "btn1_app"
        self.phase_step = 0
        self.press_dwell = 0
        self.settle_quiet = 0
        self.settle_total = 0
        self.continuous_motion = False
        self.putdown_xy: Optional[np.ndarray] = None
        self.putdown_release_dwell = 0
        self.hover_steps = 0
        self.lift_dwell = 0
        self.saw_open_in_pick = False
        self.last_pick_z = 0.5
        self.current_approach = "center"
        self.done_hold_p: Optional[np.ndarray] = None
        self._last_goal_xy: Optional[np.ndarray] = None

        self._changed = True
        self._stage = self._build_stage()
        self.reserve = int(ctx.opts.get("reserve_steps", 160))
        self.monitor = PremiseMonitor(
            [TargetContainerKnown(self)],
            step_limit=ctx.step_limit,
            reserve=self.reserve,
            quiet=4,
            quiet_max=16,
            rebuild=self._rebuild,
            on_resolved=self._on_resolved,
            log=self.log,
        )

    def current_color(self) -> str:
        if self.target_idx < len(self.target_colors):
            return self.target_colors[self.target_idx]
        return self.target_colors[-1] if self.target_colors else "blue"

    def in_pick_phase(self) -> bool:
        return self.phase in ("approach_pick", "pre_grasp", "pick")

    def _current_target(self) -> tuple[Optional[int], np.ndarray]:
        cands = self.tracker.find_by_color(self.current_color())
        if cands:
            off = np.asarray(GRASP_OFFSETS.get(self.current_approach, (0.0, 0.0)), dtype=float)
            return cands[0]["id"], np.asarray(cands[0]["xy"], dtype=float) + off
        return None, np.array([0.0, 0.0], dtype=float)

    def _target_top(self, tid: Optional[int]) -> float:
        is_plus = getattr(self.tracker, "is_plus_bins", False)
        ref = getattr(self.tracker, "bin_top_ref", 0.058)
        if tid is not None and tid in self.tracker.tracks:
            t = float(self.tracker.tracks[tid].get("top", ref))
            if is_plus:
                return float(np.clip(max(t, ref - 0.004), 0.066, 0.080))
            return float(np.clip(t, 0.050, 0.080))
        return float(np.clip(ref, 0.050, 0.080))

    def _has_sustained_late_motion(self) -> bool:
        # True only when a free container truly translates (filters occluder-edge sliver jitter).
        if self.continuous_motion:
            return False
        if self.occluders and self.phase_step < 4:
            return False
        if len(self.tracker.recent_speeds) < 2 or min(self.tracker.recent_speeds[-2:]) <= 0.055:
            return False
        min_disp = 0.042 if self.occluders else 0.026
        for tr in self.tracker.tracks.values():
            if tr["id"] == self.tracker.holding_tid or tr["miss"] > 0:
                continue
            hist = tr.get("history", [])
            if len(hist) >= 3 and _dist2d(tr["xy"], hist[-3][1]) >= min_disp:
                return True
        return False

    def _policy_pick_prompt(self, color: str) -> str:
        # pi05_baseline was trained on original RoboMME task_goal wording (single-target avoids pulling back to prev).
        return f"first press both buttons on the table, then pick up the container hiding the {color} cube"

    def _fresh_bumps(self, goal: np.ndarray, exclude_tid: Optional[int] = None,
                     exclude_btn_idx: Optional[int] = None, include_bins: bool = True) -> list[Bump]:
        """Always create fresh Bump instances per stage (Stage.__post_init__ mutates kappa in place)."""
        bumps: list[Bump] = []
        g2 = np.asarray(goal, dtype=float)[:2]

        for idx, occ in enumerate(self.occluders):
            oxy = np.asarray(occ.xy, dtype=float)
            if np.linalg.norm(oxy - g2) < 0.055:
                continue
            hx = max(0.035, 0.5 * occ.length + 0.025)
            hy = max(0.035, 0.5 * occ.width + 0.025)
            bumps.append(Bump(f"occ_{idx}", np.array([oxy[0], oxy[1], 0.5 * occ.top]),
                              np.array([hx, hy, 0.5 * occ.top + 0.04])))

        for bi, bxy in enumerate(self.buttons_xy):
            if exclude_btn_idx is not None and bi == exclude_btn_idx:
                continue
            if np.linalg.norm(bxy - g2) < 0.055:
                continue
            bumps.append(Bump(f"btn_{bi}", np.array([bxy[0], bxy[1], 0.02]),
                              np.array([0.042, 0.042, 0.055])))

        if include_bins:
            if self.tracker.covered:
                for tid, tr in self.tracker.tracks.items():
                    if tid == exclude_tid or tid == self.tracker.holding_tid:
                        continue
                    txy = np.asarray(tr["xy"], dtype=float)
                    if np.linalg.norm(txy - g2) < 0.055:
                        continue
                    bumps.append(Bump(f"bin_{tid}", np.array([txy[0], txy[1], 0.036]),
                                      np.array([0.038, 0.038, 0.045])))
            else:
                for idx, cu in enumerate(self.tracker.cubes):
                    txy = np.asarray(cu["xy"], dtype=float)
                    if np.linalg.norm(txy - g2) < 0.055:
                        continue
                    bumps.append(Bump(f"cube_{idx}", np.array([txy[0], txy[1], 0.025]),
                                      np.array([0.038, 0.038, 0.040])))
        return bumps

    def _build_stage(self) -> Stage:
        empty_ws = lambda g: Workspace(g, 0.0, -1.0)
        b0 = self.buttons_xy[0]
        b1 = self.buttons_xy[1] if len(self.buttons_xy) > 1 else self.buttons_xy[0]

        if self.phase == "btn1_app":
            g = np.array([b0[0], b0[1], 0.140])
            return Stage("btn1_app", g, [0.025, 0.025, 0.025], empty_ws(g),
                         self._fresh_bumps(g, exclude_btn_idx=0),
                         prompt="press the first button", gripper=-1.0, transit_z=0.20)
        if self.phase == "btn1_press":
            g = np.array([b0[0], b0[1], 0.016])
            return Stage("btn1_press", g, [0.02, 0.02, 0.02], empty_ws(g),
                         self._fresh_bumps(g, exclude_btn_idx=0),
                         prompt="press the first button", gripper=-1.0, transit_z=0.16)
        if self.phase == "btn1_ret":
            g = np.array([b0[0], b0[1], 0.150])
            return Stage("btn1_ret", g, [0.025, 0.025, 0.025], empty_ws(g),
                         self._fresh_bumps(g, exclude_btn_idx=0),
                         prompt="press the first button", gripper=-1.0, transit_z=0.18)

        if self.phase == "btn2_app":
            g = np.array([b1[0], b1[1], 0.140])
            return Stage("btn2_app", g, [0.025, 0.025, 0.025], empty_ws(g),
                         self._fresh_bumps(g, exclude_btn_idx=1),
                         prompt="press the second button", gripper=-1.0, transit_z=0.20)
        if self.phase == "btn2_press":
            g = np.array([b1[0], b1[1], 0.016])
            return Stage("btn2_press", g, [0.02, 0.02, 0.02], empty_ws(g),
                         self._fresh_bumps(g, exclude_btn_idx=1),
                         prompt="press the second button", gripper=-1.0, transit_z=0.16)
        if self.phase == "btn2_ret":
            g = np.array([b1[0], b1[1], 0.155])
            return Stage("btn2_ret", g, [0.025, 0.025, 0.025], empty_ws(g),
                         self._fresh_bumps(g, exclude_btn_idx=1),
                         prompt="press the second button", gripper=1.0, transit_z=0.18)

        if self.phase == "wait_settle":
            g = np.array([-0.14, 0.0, 0.21])
            return Stage("wait_settle", g, [0.04, 0.04, 0.04], empty_ws(g),
                         self._fresh_bumps(g),
                         prompt="remain static", gripper=1.0, transit_z=0.22)

        tid, txy = self._current_target()
        self._last_goal_xy = txy.copy()
        color = self.current_color()

        if self.phase == "reperceive_lift":
            g = np.array([txy[0], txy[1], 0.180])
            return Stage(f"reperceive_lift_{self.target_idx}", g, [0.025, 0.025, 0.025], empty_ws(g),
                         self._fresh_bumps(g, exclude_tid=tid),
                         prompt=f"pick up the container that hides the {color} cube",
                         gripper=1.0, transit_z=0.20)

        if self.phase == "approach_pick":
            if self.continuous_motion and tid is not None and tid in self.tracker.tracks:
                lead = self.tracker.tracks[tid]["vel"] * 0.15
                ln = float(np.linalg.norm(lead))
                if ln > 0.035:
                    lead = lead * (0.035 / ln)
                txy = txy + lead
            # Arrive at z=0.175 (policy's training reach_pose height + unobstructed top-down wrist view)
            g = np.array([txy[0], txy[1], 0.175])
            return Stage(f"approach_pick_{self.target_idx}", g, [0.025, 0.025, 0.025], empty_ws(g),
                         self._fresh_bumps(g, exclude_tid=tid),
                         prompt=f"pick up the container that hides the {color} cube",
                         gripper=1.0, transit_z=0.21)

        top_z = self._target_top(tid)
        pick_prompt = self._policy_pick_prompt(color)
        if self.continuous_motion and tid is not None and tid in self.tracker.tracks:
            vel = self.tracker.tracks[tid]["vel"]
            if float(np.linalg.norm(vel)) > 0.04:
                lead = vel * 0.16
                ln = float(np.linalg.norm(lead))
                if ln > 0.030:
                    lead = lead * (0.030 / ln)
                txy = txy + lead

        if self.phase == "pre_grasp":
            pre_z = float(min(0.094, top_z + 0.018))
            g = np.array([txy[0], txy[1], pre_z])
            return Stage(f"pre_grasp_{self.target_idx}", g, [0.02, 0.02, 0.02], empty_ws(g),
                         self._fresh_bumps(g, exclude_tid=tid),
                         prompt=pick_prompt,
                         gripper=1.0, transit_z=0.20)

        if self.phase == "pick":
            if getattr(self.tracker, "is_plus_bins", False):
                pick_z = float(max(0.064, top_z - 0.004))
                ws_rad = 0.080 if self.continuous_motion else 0.062
            else:
                pick_z = float(max(0.046, top_z - 0.008))
                ws_rad = 0.072 if self.continuous_motion else 0.060
            g = np.array([txy[0], txy[1], pick_z])
            return Stage(f"pick_{self.target_idx}", g, [0.025, 0.025, 0.035],
                         Workspace(np.array([txy[0], txy[1], 0.08]), ws_rad, 0.23, guard=0.25),
                         self._fresh_bumps(g, exclude_tid=tid),
                         prompt=pick_prompt,
                         gripper=None, transit_z=0.20)

        if self.phase == "putdown":
            pxy = self.putdown_xy if self.putdown_xy is not None else txy
            g = np.array([pxy[0], pxy[1], 0.072])
            nxt_col = self.target_colors[self.target_idx + 1] if self.target_idx + 1 < len(self.target_colors) else color
            pd_prompt = (f"first press both buttons on the table, then pick up the container hiding the {color} cube, "
                         f"finally pick up another container hiding the {nxt_col} cube")
            return Stage(f"putdown_{self.target_idx}", g, [0.03, 0.03, 0.03],
                         Workspace(g, 0.075, 0.22),
                         self._fresh_bumps(g, exclude_tid=self.tracker.holding_tid),
                         prompt=pd_prompt,
                         gripper=None, transit_z=0.20)

        if self.phase == "putdown_force":
            pxy = self.putdown_xy if self.putdown_xy is not None else txy
            g = np.array([pxy[0], pxy[1], 0.068])
            return Stage(f"putdown_force_{self.target_idx}", g, [0.02, 0.02, 0.02], empty_ws(g),
                         self._fresh_bumps(g, exclude_tid=self.tracker.holding_tid),
                         prompt="put down the container",
                         gripper=-1.0 if self.putdown_release_dwell == 0 else 1.0, transit_z=0.18)

        if self.phase == "retreat":
            pxy = self.putdown_xy if self.putdown_xy is not None else np.array([0.0, 0.0])
            g = np.array([pxy[0], pxy[1], 0.175])
            return Stage(f"retreat_{self.target_idx}", g, [0.03, 0.03, 0.03], empty_ws(g),
                         self._fresh_bumps(g),
                         prompt="put down the container",
                         gripper=1.0, transit_z=0.20)

        hp = self.done_hold_p if self.done_hold_p is not None else np.array([0.0, 0.0, 0.21])
        g = np.array([hp[0], hp[1], max(0.20, float(hp[2]))])
        return Stage("done", g, [0.04, 0.04, 0.04], empty_ws(g), [],
                     prompt=self.ctx.instruction, gripper=-1.0)

    def forced_plan(self, o):
        """Channel-potential field motion for forced press / approach / pre-grasp / settle / retreat / hold stages."""
        if self.phase not in self._FORCED_PHASES:
            return None
        st = self._stage
        if self.phase == "done":
            pts = np.tile(st.goal, (4, 1))
            return {"name": "done_hold", "points": pts, "grippers": [-1.0] * 4}
        if self.phase == "wait_settle" and np.linalg.norm(o.p - st.goal) < 0.02:
            pts = np.tile(st.goal, (4, 1))
            return {"name": "wait_settle_hold", "points": pts, "grippers": [1.0] * 4}

        steps = 4 if self.phase in ("btn1_press", "btn2_press", "putdown_force") else 8
        pts, _ = correction_path(st, o.p, steps, max_step=0.012, budget=0.012 * steps)
        grip = float(st.gripper if st.gripper is not None else 1.0)
        name = f"contact: {st.name}" if self.phase in ("btn1_press", "btn2_press", "putdown_force") else st.name
        return {"name": name, "points": pts, "grippers": [grip] * len(pts)}

    def before_query(self, o) -> list[str]:
        """Before every policy query in continuous-motion pick, refresh stage goal without breaking mid-chunk."""
        if self.phase == "pick" and self.continuous_motion:
            self.tracker.update(o, int(o.step))
            _, txy = self._current_target()
            if self._last_goal_xy is not None and np.linalg.norm(txy - self._last_goal_xy) > 0.008:
                self._stage = self._build_stage()
                return [f"refresh moving target -> {np.round(txy, 3).tolist()}"]
        return []

    def _set_phase(self, new_phase: str, ev: list[str], reason: str = "", reset_approach: bool = False):
        self.phase = new_phase
        self.phase_step = 0
        self.press_dwell = 0
        self.hover_steps = 0
        self.lift_dwell = 0
        self.saw_open_in_pick = False
        self.last_pick_z = 0.5
        self.putdown_release_dwell = 0
        if reset_approach:
            self.current_approach = "center"
        self._stage = self._build_stage()
        self._changed = True
        ev.append(f"phase->{new_phase}" + (f" ({reason})" if reason else ""))

    def _ask_target_sheet(self, o, hint_tid: Optional[int] = None) -> Optional[np.ndarray]:
        """Look-and-answer call (Mechanism 3) only when track identities are ambiguous or lost."""
        sc = pg.detect(pg.frame_from_obs(o, "front"))
        cands = _extract_containers(sc, self.buttons_xy)
        if not cands:
            return None
        keys = []
        if self.t0_rgb is not None:
            keys.append(("initial uncovered cubes (t=0)", self.t0_rgb))
        if self.t_pre_cover_rgb is not None:
            keys.append(("before covering", self.t_pre_cover_rgb))
        for lbl, img in self.key_frames[-2:]:
            keys.append((lbl, img))
        hint_id = None
        if hint_tid is not None and hint_tid in self.tracker.tracks:
            hxy = self.tracker.tracks[hint_tid]["xy"]
            near = min(cands, key=lambda c: _dist2d(c.xy, hxy))
            if _dist2d(near.xy, hxy) < 0.07:
                hint_id = near.id
        color = self.current_color()
        q = f"Which numbered container now hides the {color} cube?"
        ans = self.sheet.ask(q, cands, o.rgb, keys=keys, hint=str(hint_id) if hint_id else None,
                              n_answers=1, mark_keys=False, blends=0, crops=1)
        if ans.ok and ans.ids:
            chosen = next((c for c in cands if c.id == ans.ids[0]), None)
            if chosen is not None:
                return np.asarray(chosen.xy, dtype=float)
        return None

    def _rebuild(self, window, info):
        # Called by PremiseMonitor on an unresolved premise break.
        if not self.in_pick_phase():
            return None
        color = self.current_color()
        cands = self.tracker.find_by_color(color)
        hint_tid = cands[0]["id"] if cands else None
        hint_xy = cands[0]["xy"].tolist() if cands else None
        if self.ctx.skill is not None:
            text = (f"Looking for container hiding the {color} cube. "
                    f"Break reasons: {info.get('why')}. Hint xy={hint_xy}. "
                    f"Tracks={self.tracker.summary().get('tracks')}")
            ans, regions = self.ctx.rebuild(window.frames, text, subdir="rebuild")
            if ans and ans.get("confident") and ans.get("target_region") is not None:
                reg_map = {r["id"]: r for r in regions}
                rid = ans["target_region"]
                if rid in reg_map:
                    ctr = reg_map[rid]["centre"]
                    if 0.045 <= float(ctr[2]) <= 0.14:
                        xy = np.asarray(ctr[:2], dtype=float)
                        if self.tracker.tracks:
                            avail = [t for t in self.tracker.tracks if t not in self.tracker.completed_tids] or list(self.tracker.tracks)
                            best_tid = min(avail, key=lambda t: _dist2d(self.tracker.tracks[t]["xy"], xy))
                            if _dist2d(self.tracker.tracks[best_tid]["xy"], xy) <= 0.10:
                                self.tracker.assign_color(best_tid, color, xy)
                        return {"target_container_known": Resolution(True, xy.tolist(), "model:rebuild")}
        if self._last_obs is not None:
            xy = self._ask_target_sheet(self._last_obs, hint_tid=hint_tid)
            if xy is not None and self.tracker.tracks:
                best_tid = min(self.tracker.tracks, key=lambda t: _dist2d(self.tracker.tracks[t]["xy"], xy))
                if _dist2d(self.tracker.tracks[best_tid]["xy"], xy) <= 0.08:
                    self.tracker.assign_color(best_tid, color, xy)
                    return {"target_container_known": Resolution(True, xy.tolist(), "model:answer_sheet")}
        return None

    def _on_resolved(self, name: str, res: Resolution):
        if name == "target_container_known" and res.decided and self.in_pick_phase():
            # Clear ambiguity/miss after resolution (including best_guess) so PremiseMonitor never loops every step.
            cands = self.tracker.find_by_color(self.current_color())
            if cands:
                cands[0]["ambiguous"] = False
                cands[0]["miss"] = min(cands[0].get("miss", 0), 2)
            self._stage = self._build_stage()
            self._changed = True

    def stage(self):
        return self._stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def update(self, o) -> list[str]:
        ev: list[str] = []
        step = int(o.step)
        self._last_obs = o
        self.phase_step += 1

        if not self.tracker.covered and step <= 35:
            self.t_pre_cover_rgb = o.rgb.copy()
        elif self.tracker.covered and o.rgb is not None and step % 25 == 0:
            self.key_frames.append((f"step {step}", o.rgb.copy()))
            if len(self.key_frames) > 4:
                self.key_frames = self.key_frames[-4:]

        need_track = (
            step <= 35 and (step in (1, 2, 9, 10, 11, 31, 32, 33) or step % 2 == 0)
        ) or (self.phase != "done" and step % 2 == 0)
        if need_track:
            self.tracker.update(o, step)

        self.monitor.update(o, step)
        if self.monitor.hold and self.in_pick_phase():
            return ev

        if (self.phase == "approach_pick" or (self.phase == "pre_grasp" and self.continuous_motion)) and self.phase_step % 2 == 0:
            _, txy = self._current_target()
            if self._last_goal_xy is not None and np.linalg.norm(txy - self._last_goal_xy) > 0.012:
                self._stage = self._build_stage()
                self._changed = True
        elif self.phase == "pick" and self.continuous_motion:
            _, txy = self._current_target()
            if self._last_goal_xy is not None and np.linalg.norm(txy - self._last_goal_xy) > 0.060:
                self._stage = self._build_stage()
                self._changed = True

        p = np.asarray(o.p, dtype=float)
        b0 = self.buttons_xy[0]
        b1 = self.buttons_xy[1] if len(self.buttons_xy) > 1 else self.buttons_xy[0]

        # ---- Button 1
        if self.phase == "btn1_app":
            if _dist2d(p, b0) < 0.025 and p[2] < 0.165:
                self._set_phase("btn1_press", ev)
        elif self.phase == "btn1_press":
            if _dist2d(p, b0) < 0.025 and p[2] <= 0.027:
                self.press_dwell += 1
            if self.press_dwell >= 3 or self.phase_step >= 24:
                self._set_phase("btn1_ret", ev, f"z={p[2]:.3f}")
        elif self.phase == "btn1_ret":
            if p[2] >= 0.125 or self.phase_step >= 20:
                self._set_phase("btn2_app", ev)

        # ---- Button 2 (hard deadline before step 180)
        elif self.phase == "btn2_app":
            if _dist2d(p, b1) < 0.025 and p[2] < 0.165:
                self._set_phase("btn2_press", ev)
        elif self.phase == "btn2_press":
            if _dist2d(p, b1) < 0.025 and p[2] <= 0.027:
                self.press_dwell += 1
            if self.press_dwell >= 3 or self.phase_step >= 24 or step >= 174:
                self._set_phase("btn2_ret", ev, f"z={p[2]:.3f}")
        elif self.phase == "btn2_ret":
            if p[2] >= 0.125 or self.phase_step >= 20:
                self.settle_quiet = 0
                self.settle_total = 0
                self._set_phase("wait_settle", ev)

        # ---- Settle wait
        elif self.phase == "wait_settle":
            self.settle_total += 1
            sp = self.tracker.max_free_speed
            all_seen = all(tr["miss"] <= 2 for tr in self.tracker.tracks.values())
            if self.tracker.covered and sp < 0.016 and all_seen:
                self.settle_quiet += 1
            else:
                self.settle_quiet = 0

            rem_ok = True
            if self.ctx.step_limit is not None:
                rem_ok = (self.ctx.step_limit - step) > self.reserve + 100

            if self.tracker.covered and self.settle_quiet >= 20:
                self._set_phase("approach_pick", ev, "containers settled", reset_approach=True)
            elif self.settle_total >= 55 and self.tracker.covered:
                recent_med = float(np.median(self.tracker.recent_speeds[-10:])) if self.tracker.recent_speeds else 0.0
                net_moved = any(
                    tr["miss"] == 0 and len(tr.get("history", [])) >= 6
                    and _dist2d(tr["xy"], tr["history"][-6][1]) >= 0.040
                    for tr in self.tracker.tracks.values()
                )
                if recent_med > 0.052 and net_moved and self.settle_total >= 65:
                    self.continuous_motion = True
                    self._set_phase("approach_pick", ev, f"continuous motion ({recent_med:.3f} m/s)", reset_approach=True)
                elif self.settle_total >= 140 or not rem_ok:
                    self._set_phase("approach_pick", ev, "settle cap", reset_approach=True)

        # ---- Re-perceive lift (after 2 failed grasps on same target)
        elif self.phase == "reperceive_lift":
            if p[2] >= 0.165 or self.phase_step >= 20:
                self.tracker.update(o, step)
                cands = self.tracker.find_by_color(self.current_color())
                tid = cands[0]["id"] if cands else None
                if tid is not None and not self.continuous_motion:
                    if self.tracker.refine_target_from_wrist(o, tid):
                        ev.append(f"wrist_refined tid={tid}")
                # Only call look-and-answer if track is genuinely ambiguous/lost (never when n_merges==0 and track is healthy)
                tr = cands[0] if cands else None
                if tr is None or tr.get("ambiguous") or len(cands) > 1 or tr.get("miss", 0) > 12:
                    ans_xy = self._ask_target_sheet(o, hint_tid=tid)
                    if ans_xy is not None and self.tracker.tracks:
                        best_tid = min(self.tracker.tracks, key=lambda t: _dist2d(self.tracker.tracks[t]["xy"], ans_xy))
                        if _dist2d(self.tracker.tracks[best_tid]["xy"], ans_xy) <= 0.08:
                            self.tracker.assign_color(best_tid, self.current_color(), ans_xy)
                            ev.append(f"sheet_reacquired tid={best_tid}")
                self._set_phase("approach_pick", ev, f"reperceived ({self.current_approach})")

        # ---- Pick sequence
        elif self.phase == "approach_pick":
            tid, txy = self._current_target()
            if (_dist2d(p, txy) < 0.022 and p[2] < 0.195 and o.finger > 0.034) or self.phase_step >= 55:
                if tid is not None and not self.continuous_motion:
                    if self.tracker.refine_target_from_wrist(o, tid):
                        ev.append(f"wrist_refined tid={tid}")
                cands = self.tracker.find_by_color(self.current_color())
                tr = cands[0] if cands else None
                if tr is None or tr.get("ambiguous") or len(cands) > 1 or tr.get("miss", 0) > 8:
                    sc_now = pg.detect(pg.frame_from_obs(o, "front"))
                    cands_now = _extract_containers(sc_now, self.buttons_xy)
                    keys_now = [k for k in [("initial (t=0)", self.t0_rgb), ("before cover", self.t_pre_cover_rgb)] if k[1] is not None]
                    keys_now.extend(self.key_frames[-2:])
                    d = self.ladder.decide(
                        f"target_{self.current_color()}",
                        needs_memory=True,
                        evidence=ec.Evidence(tid, (False, ["ambiguous or missing target"])),
                        ask=lambda: self.sheet.ask(
                            f"Which numbered container now hides the {self.current_color()} cube?",
                            cands_now,
                            o.rgb,
                            keys=keys_now,
                            n_answers=1, mark_keys=False, blends=0, crops=1,
                        ),
                        memory_guess=tid,
                    )
                    if d.route == "model" and d.value:
                        rid = d.value[0] if isinstance(d.value, list) else d.value
                        chosen = next((c for c in cands_now if c.id == rid), None)
                        if chosen is not None and self.tracker.tracks:
                            xy_c = np.asarray(chosen.xy, dtype=float)
                            best_tid = min(self.tracker.tracks, key=lambda t: _dist2d(self.tracker.tracks[t]["xy"], xy_c))
                            if _dist2d(self.tracker.tracks[best_tid]["xy"], xy_c) <= 0.08:
                                self.tracker.assign_color(best_tid, self.current_color(), xy_c)
                                tid = best_tid
                    ev.append(f"pre_pick_ladder={d.route}")
                self._set_phase("pre_grasp", ev, f"target={self.current_color()} tid={tid}")

        elif self.phase == "pre_grasp":
            tid, txy = self._current_target()
            if self._has_sustained_late_motion():
                self.settle_quiet = 0
                self.settle_total = 0
                self._set_phase("wait_settle", ev, "late swap during pre_grasp")
                return ev
            pre_z = min(0.094, self._target_top(tid) + 0.018)
            pg_cap = 18 if self.continuous_motion else 28
            if (self.phase_step >= 6 and _dist2d(p, txy) < 0.018 and p[2] <= pre_z + 0.008 and o.finger > 0.034) or self.phase_step >= pg_cap:
                self._set_phase("pick", ev, f"pre-grasp done ({self.current_approach})")

        elif self.phase == "pick":
            tid, txy = self._current_target()
            if self.lift_dwell == 0 and o.finger > 0.032 and self._has_sustained_late_motion():
                self.settle_quiet = 0
                self.settle_total = 0
                self._set_phase("wait_settle", ev, "late swap during pick")
                return ev
            top_z = self._target_top(tid)
            if o.finger > 0.032:
                self.saw_open_in_pick = True

            if (p[2] > top_z + 0.024 or self.phase_step >= 24) and o.finger > 0.030:
                self.hover_steps += 1
            elif (p[2] <= top_z + 0.012 and self.phase_step < 24) or o.finger <= 0.030:
                self.hover_steps = max(0, self.hover_steps - 1)

            if self.saw_open_in_pick and o.finger <= 0.004 and p[2] > 0.080 and self.phase_step > 10:
                act = self.fc.fail(f"pick_{self.target_idx}", approach=self.current_approach, why="closed empty")
                nxt = self.fc.next_approach(f"pick_{self.target_idx}", list(GRASP_OFFSETS))
                self.current_approach = nxt if nxt is not None else "center"
                ev.append(f"empty_grasp ({act}->next={self.current_approach})")
                if act == "reperceive":
                    self._set_phase("reperceive_lift", ev, "reperceive after empty grasp")
                else:
                    self._set_phase("pre_grasp", ev, "reopen after empty grasp")
                return ev

            if self.hover_steps >= 36 and self.phase_step >= 36:
                act = self.fc.fail(f"pick_{self.target_idx}", approach=self.current_approach, why="policy hovered")
                nxt = self.fc.next_approach(f"pick_{self.target_idx}", list(GRASP_OFFSETS))
                self.current_approach = nxt if nxt is not None else "center"
                ev.append(f"hover_timeout ({act}->next={self.current_approach})")
                if act == "reperceive":
                    self._set_phase("reperceive_lift", ev, "reperceive after hover")
                else:
                    self._set_phase("pre_grasp", ev, "anti-hover descent")
                return ev

            if p[2] > 0.165 and o.cmd_gripper < 0 and 0.005 < o.finger < 0.034:
                self.lift_dwell += 1
            else:
                self.lift_dwell = 0

            if self.lift_dwell >= 4:
                self.fc.success(f"pick_{self.target_idx}")
                if tid is not None:
                    self.tracker.completed_tids.add(tid)
                if self.target_idx + 1 >= len(self.target_colors):
                    self.done_hold_p = p.copy()
                    self._set_phase("done", ev, f"final pick lifted z={p[2]:.3f} finger={o.finger:.4f}")
                else:
                    self.tracker.holding_tid = tid
                    self.putdown_xy = np.array([p[0], p[1]], dtype=float)
                    self._set_phase("putdown", ev, f"lifted z={p[2]:.3f} finger={o.finger:.4f}")

        elif self.phase == "putdown":
            top_hold = self._target_top(self.tracker.holding_tid)
            if o.finger > 0.034 and 0.045 < p[2] <= top_hold + 0.038:
                if self.tracker.holding_tid is not None and self.tracker.holding_tid in self.tracker.tracks:
                    self.tracker.tracks[self.tracker.holding_tid]["xy"] = np.array([p[0], p[1]], dtype=float)
                    self.tracker.tracks[self.tracker.holding_tid]["vel"] = np.zeros(2, dtype=float)
                self.tracker.holding_tid = None
                self.putdown_xy = np.array([p[0], p[1]], dtype=float)
                self._set_phase("retreat", ev, f"released finger={o.finger:.4f}")
            elif self.phase_step >= 28:
                self._set_phase("putdown_force", ev, "putdown fallback")

        elif self.phase == "putdown_force":
            top_hold = self._target_top(self.tracker.holding_tid)
            if p[2] <= max(0.076, top_hold + 0.014):
                self.putdown_release_dwell += 1
                self._stage = self._build_stage()
                self._changed = True
            if (self.putdown_release_dwell >= 5 and o.finger > 0.028) or self.phase_step >= 45:
                if self.tracker.holding_tid is not None and self.tracker.holding_tid in self.tracker.tracks:
                    self.tracker.tracks[self.tracker.holding_tid]["xy"] = np.array([p[0], p[1]], dtype=float)
                    self.tracker.tracks[self.tracker.holding_tid]["vel"] = np.zeros(2, dtype=float)
                self.tracker.holding_tid = None
                self.putdown_xy = np.array([p[0], p[1]], dtype=float)
                self._set_phase("retreat", ev, "forced putdown released")

        elif self.phase == "retreat":
            if p[2] >= 0.155 or self.phase_step >= 25:
                self.tracker.update(o, step)
                self.target_idx += 1
                if self.target_idx >= len(self.target_colors):
                    self.done_hold_p = p.copy()
                    self._set_phase("done", ev, "all targets done")
                else:
                    self._set_phase("approach_pick", ev, f"next target {self.target_idx}", reset_approach=True)

        return ev

    def ledger(self) -> dict:
        return {
            "phase": self.phase,
            "target_idx": self.target_idx,
            "target_colors": self.target_colors,
            "continuous_motion": self.continuous_motion,
            "initial_uncertain": self.initial_uncertain,
            "tracker": self.tracker.summary(),
            "premises": self.monitor.ledger(),
            "retry": self.fc.summary(),
            "ladder": self.ladder.counts(),
            "answer_sheet": self.sheet.stats(),
        }


def build_plus(ctx):
    """Build the ButtonUnmaskSwap task field at episode reset (no simulator ground truth)."""
    target_colors = parse_target_colors(ctx.instruction)
    if not target_colors:
        raise RuntimeError(f"could not parse target colors from instruction: {ctx.instruction!r}")

    o0 = ctx.episode.obs
    sf, both, occluders = _detect_initial_scene(o0, white_balance=False)
    btns, cubes, high = _classify_t0(both)

    cube_dicts = [{"color": c.colour["name"], "xy": np.asarray(c.xy, dtype=float)} for c in cubes]
    dup_targets = [c for c in target_colors if sum(1 for cu in cube_dicts if ec.same_colour(cu["color"], c)) != 1]

    ev_btns = ec.count_plausible(len(btns), expected=2, what="buttons")
    ev_cols = ec.colours_found(cubes, needed=target_colors)
    ev_cubes = ec.count_plausible(len(cubes), lo=len(target_colors), what="cubes")
    ev_dup = (not dup_targets, [f"target color count != 1 for {dup_targets}"] if dup_targets else [])
    ev_init = ec.Evidence(None, ev_btns, ev_cols, ev_cubes, ev_dup,
                          (len(high) == 0, ["objects already covered at t=0"] if high else []))

    if ev_init.uncertain:
        sf_wb, both_wb, occ_wb = _detect_initial_scene(o0, white_balance=True)
        btns_wb, cubes_wb, high_wb = _classify_t0(both_wb)
        cube_dicts_wb = [{"color": c.colour["name"], "xy": np.asarray(c.xy, dtype=float)} for c in cubes_wb]
        dup_wb = [c for c in target_colors if sum(1 for cu in cube_dicts_wb if ec.same_colour(cu["color"], c)) != 1]
        ev_wb = ec.Evidence(
            None,
            ec.count_plausible(len(btns_wb), expected=2, what="buttons"),
            ec.colours_found(cubes_wb, needed=target_colors),
            ec.count_plausible(len(cubes_wb), lo=len(target_colors), what="cubes"),
            (not dup_wb, [f"dup {dup_wb}"] if dup_wb else []),
        )
        if ev_wb.ok:
            sf, both, occluders = sf_wb, both_wb, occ_wb
            btns, cubes, high = btns_wb, cubes_wb, high_wb
            cube_dicts = cube_dicts_wb
            ev_init = ev_wb

    sheet = asr.AnswerSheet(
        max_calls=int(ctx.opts.get("max_model_calls", 6)),
        max_seconds=300,
        timeout=100,
        cache_dir=ctx.out / "looks",
        log=ctx.log,
    )
    ladder = pr.FallbackLadder(log=ctx.log)
    fc = pr.FailureCounter(reperceive_after=2, give_up_after=5, log=ctx.log)

    initial_uncertain = False
    if ev_init.uncertain:
        initial_uncertain = True
        ctx.log(f"t=0 evidence uncertain: {ev_init.reasons}")
        if ctx.skill is not None:
            if o0.wrist is not None:
                from PIL import Image
                Image.fromarray(o0.wrist).save(ctx.dump / "wrist.png")
            ans = ctx.compile()
            if ans and ans.get("confident"):
                reg_map = {r["id"]: r for r in ctx.regions}
                b_ids = ans.get("button_regions") or []
                t_ids = ans.get("target_regions") or []
                if len(b_ids) == 2 and all(i in reg_map for i in b_ids):
                    btns_xy = [np.asarray(reg_map[i]["centre"][:2], dtype=float) for i in b_ids]
                    btns_xy.sort(key=lambda xy: (-float(xy[1]), float(xy[0])))
                else:
                    btns_xy = [np.asarray(b.xy, dtype=float) for b in btns]
                if len(t_ids) == len(target_colors) and all(i in reg_map for i in t_ids):
                    for col, tid in zip(target_colors, t_ids):
                        cxy = np.asarray(reg_map[tid]["centre"][:2], dtype=float)
                        replaced = False
                        for cd in cube_dicts:
                            if _dist2d(cd["xy"], cxy) < 0.04:
                                cd["color"] = col
                                replaced = True
                                break
                        if not replaced:
                            cube_dicts.append({"color": col, "xy": cxy})
            else:
                btns_xy = [np.asarray(b.xy, dtype=float) for b in btns]
        else:
            btns_xy = [np.asarray(b.xy, dtype=float) for b in btns]
    else:
        btns_xy = [np.asarray(b.xy, dtype=float) for b in btns]

    if len(btns_xy) < 2:
        raise RuntimeError(f"found only {len(btns_xy)} buttons at t=0")

    tracker = ContainerTracker(cube_dicts, btns_xy, occluders, target_colors)
    ctx.log(
        f"bus build_plus: buttons={[np.round(b,3).tolist() for b in btns_xy]} "
        f"targets={target_colors} cubes={len(cube_dicts)} occluders={len(occluders)} uncertain={initial_uncertain}"
    )
    return ButtonUnmaskSwapField(
        ctx, btns_xy, tracker, occluders, target_colors, sheet, ladder, fc,
        t0_rgb=o0.rgb.copy() if o0.rgb is not None else None,
        initial_uncertain=initial_uncertain,
    )
