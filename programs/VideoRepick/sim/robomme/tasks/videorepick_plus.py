"""Compass2 fine skill for RoboMME-Plus VideoRepick."""
from __future__ import annotations

import os
import re
from dataclasses import asdict

import numpy as np
from scipy.optimize import linear_sum_assignment

from field import Bump, Stage, Workspace
from tasks import answer_sheet as asr
from tasks import evidence_check as ec
from tasks import plus_geo as pg
from tasks import plus_retry as pr
from tasks.premises import BROKEN, OK, UNKNOWN, Check, Premise, PremiseMonitor, Resolution
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="VideoRepick",
    build_plus="tasks.videorepick_plus:build_plus",
    skill="vr",
    injector="tools.vr.inject:make",
    opts={"max_model_calls": 4, "reserve_steps": 140},
)

# Minimum settled one-finger opening (m) for a held object: empty gripper closes to 0.000..0.0012 m
# (empty-close detector < 0.003 m), while thin crescent/star limbs settle at 0.0053..0.0099 m in demos & Plus.
GRASP_FINGER_MIN = 0.005


def _hue_dist(a: float, b: float) -> float:
    d = abs(float(a) - float(b)) % 360.0
    return min(d, 360.0 - d)


def _select_target_colour(mov: list[pg.GeoObject], target_obj: pg.GeoObject) -> tuple[str | None, float | None]:
    """Return (colour_name, hue_deg) only when movable objects have widely separated hues (>= 65 deg).

    Monochrome objects under moving/tinted light patches can straddle arbitrary colour-name bin boundaries
    (e.g., purple/magenta/blue within ~18-35 deg), so colour-name diversity alone is unreliable.
    """
    if target_obj is None or target_obj.colour.get("achromatic"):
        return None, None
    th = target_obj.colour.get("h")
    if th is None:
        return None, None
    th = float(th)
    hs = [float(o.colour["h"]) for o in mov if (not o.colour.get("achromatic")) and o.colour.get("h") is not None]
    if len(hs) < 2:
        return None, None
    max_spread = max(_hue_dist(hs[i], hs[j]) for i in range(len(hs)) for j in range(i + 1, len(hs)))
    max_from_t = max(_hue_dist(th, h) for h in hs)
    if max_spread >= 65.0 and max_from_t >= 55.0:
        return target_obj.colour.get("name"), th
    return None, None

WORD_NUMS = {
    "once": 1, "one": 1, "again": 1,
    "twice": 2, "two": 2,
    "thrice": 3, "three": 3,
    "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}


def parse_repeats(instruction: str) -> int:
    """Parse repeat count from a VideoRepick instruction."""
    s = (instruction or "").lower()
    m = re.search(r"\b(\d+)\s+times?\b", s)
    if m:
        return max(1, int(m.group(1)))
    for w, n in (("twice", 2), ("thrice", 3), ("two times", 2), ("three times", 3),
                 ("four times", 4), ("five times", 5), ("six times", 6), ("seven times", 7),
                 ("eight times", 8), ("nine times", 9), ("ten times", 10)):
        if w in s:
            return n
    for w, n in WORD_NUMS.items():
        if re.search(rf"\b{w}\b", s) and w in ("again", "twice", "thrice", "once"):
            return n
    return 1


def _frame_from_dict(fd: dict, cam: str = "front", step: int = 0) -> pg.Frame | None:
    if not fd:
        return None
    if cam == "wrist":
        d, e = fd.get("wrist_depth"), fd.get("wrist_extrinsic")
        if d is None or e is None:
            return None
        return pg.Frame(
            rgb=fd.get("wrist"), depth=d, extrinsic=e, K=fd.get("wrist_intrinsics"),
            q=fd.get("joints"), eef=fd.get("eef"), finger=fd.get("finger", 0.04) or 0.04,
            cam="wrist", step=step,
        )
    d, e = fd.get("depth"), fd.get("extrinsic")
    if d is None or e is None:
        return None
    return pg.Frame(
        rgb=fd.get("rgb"), depth=d, extrinsic=e, K=fd.get("intrinsics"),
        q=fd.get("joints"), eef=fd.get("eef"), finger=fd.get("finger", 0.04) or 0.04,
        cam="front", step=step,
    )


def _detect_dual_obs(o, **kw) -> pg.Scene:
    ff = pg.frame_from_obs(o, "front")
    fw = pg.frame_from_obs(o, "wrist")
    if fw.depth is not None and fw.extrinsic is not None:
        return pg.detect_views([ff, fw], merge_dist=0.025, prefer="wrist", white_balance=True, **kw)
    return pg.detect(ff, white_balance=True, **kw)


def _detect_dual_dict(fd: dict, step: int = 0, force_wrist: bool = True, **kw) -> pg.Scene:
    ff = _frame_from_dict(fd, "front", step)
    fw = _frame_from_dict(fd, "wrist", step) if force_wrist else None
    if fw is not None and ff is not None:
        return pg.detect_views([ff, fw], merge_dist=0.025, prefer="wrist", white_balance=True, **kw)
    if ff is not None:
        return pg.detect(ff, white_balance=True, **kw)
    if fw is not None:
        return pg.detect(fw, white_balance=True, **kw)
    return pg._empty("no frame", step=step)


def merge_splits(objs: list[pg.GeoObject], expected_area: float | None, dist_thresh: float = 0.032) -> list[pg.GeoObject]:
    """Rejoin split halves of a single concave object (e.g., crescents) before tracking."""
    if not expected_area or len(objs) < 2:
        return list(objs)
    used = set()
    out = []
    for i, a in enumerate(objs):
        if i in used:
            continue
        if a.area < 0.72 * expected_area:
            best_j, best_d = None, dist_thresh
            for j, b in enumerate(objs):
                if j <= i or j in used or b.area >= 0.85 * expected_area:
                    continue
                d = float(np.hypot(a.xy[0] - b.xy[0], a.xy[1] - b.xy[1]))
                if d < best_d and (a.area + b.area) < 1.45 * expected_area:
                    best_d, best_j = d, j
            if best_j is not None:
                b = objs[best_j]
                used.add(best_j)
                w1, w2 = max(a.area, 1e-9), max(b.area, 1e-9)
                xy = [(a.xy[0] * w1 + b.xy[0] * w2) / (w1 + w2), (a.xy[1] * w1 + b.xy[1] * w2) / (w1 + w2)]
                out.append(pg.GeoObject(**{**asdict(a), "xy": xy, "area": w1 + w2, "top": max(a.top, b.top)}))
                continue
        out.append(a)
    return out


class FixedSetTracker:
    """Fixed-cardinality multi-object tracker with explicit ambiguity sets for look-alike objects."""

    def __init__(self, expected_area: float | None, gate_base: float = 0.032,
                 gate_per_step: float = 0.005, gate_max: float = 0.11):
        self.expected_area = expected_area
        self.gate_base = gate_base
        self.gate_per_step = gate_per_step
        self.gate_max = gate_max
        self.tracks: dict[int, dict] = {}
        self.last_t: int | None = None
        self.merge_events: list = []

    def init(self, objs: list[pg.GeoObject], t: int):
        self.tracks = {}
        objs = merge_splits(objs, self.expected_area)
        for i, o in enumerate(objs, start=1):
            self.tracks[i] = {
                "id": i, "xy": np.array(o.xy, dtype=float), "init_xy": np.array(o.xy, dtype=float), "vel": np.zeros(2),
                "miss": 0, "last_t": int(t), "ambig": {i}, "area": float(o.area),
                "history": [(int(t), list(map(float, o.xy)))],
            }
        self.last_t = int(t)

    def step(self, objs: list[pg.GeoObject], t: int) -> dict[int, pg.GeoObject]:
        dt = max(1, int(t) - self.last_t) if self.last_t is not None else 1
        self.last_t = int(t)
        objs = merge_splits(objs, self.expected_area)
        tids = sorted(self.tracks.keys())
        if not tids:
            return {}
        preds = {}
        for tid in tids:
            tr = self.tracks[tid]
            coast_dt = min(dt, 5) if tr["miss"] < 8 else 0
            preds[tid] = tr["xy"] + tr["vel"] * coast_dt

        if not objs:
            for tid in tids:
                tr = self.tracks[tid]
                tr["xy"] = preds[tid]
                tr["vel"] *= 0.8
                tr["miss"] += dt
            return {}

        P = np.array([preds[tid] for tid in tids])
        D = np.array([o.xy for o in objs])
        C = np.linalg.norm(P[:, None] - D[None], axis=2)
        r, c = linear_sum_assignment(C)

        assigned_t, out = {}, {}
        for a, b in zip(r, c):
            tid = tids[a]
            tr = self.tracks[tid]
            gate = min(self.gate_base + self.gate_per_step * (tr["miss"] + dt), self.gate_max)
            if C[a, b] <= gate:
                assigned_t[tid] = b
                out[tid] = objs[b]

        # Record merges / ambiguities when a blob looks double-sized or two tracks converge
        for tid, b in assigned_t.items():
            o = objs[b]
            if self.expected_area and o.area > 1.55 * self.expected_area:
                for tid2 in tids:
                    if tid2 not in assigned_t:
                        d2 = float(np.linalg.norm(preds[tid2] - np.array(o.xy)))
                        if d2 < 0.055:
                            merged = self.tracks[tid]["ambig"] | self.tracks[tid2]["ambig"]
                            self.tracks[tid]["ambig"] = set(merged)
                            self.tracks[tid2]["ambig"] = set(merged)
                            self.merge_events.append((int(t), sorted(merged)))

        # Check ambiguous swaps if a track jumps across another track after missing
        for tid in tids:
            if tid in assigned_t:
                b = assigned_t[tid]
                tr = self.tracks[tid]
                new_xy = np.array(objs[b].xy, dtype=float)
                n_lost = sum(1 for k2 in tids if self.tracks[k2]["miss"] >= 5)
                if tr["miss"] >= 10 and n_lost >= 2 and (tr["miss"] >= 20 or float(np.linalg.norm(new_xy - tr["xy"])) > 0.035):
                    tr["ambig"] = set(tids)
                    self.merge_events.append((int(t), sorted(tids)))
                if tr["miss"] > 0:
                    # Did any missed track also sit near new_xy?
                    for tid2 in tids:
                        if tid2 != tid and tid2 not in assigned_t:
                            if float(np.linalg.norm(preds[tid2] - new_xy)) < 0.055:
                                merged = tr["ambig"] | self.tracks[tid2]["ambig"]
                                tr["ambig"] = set(merged)
                                self.tracks[tid2]["ambig"] = set(merged)
                                self.merge_events.append((int(t), sorted(merged)))
                steps_gap = max(1, int(t) - tr["last_t"])
                inst_vel = (new_xy - tr["xy"]) / steps_gap
                spd = float(np.linalg.norm(inst_vel))
                if spd > 0.012:
                    inst_vel = inst_vel * (0.012 / spd)
                tr["vel"] = 0.5 * tr["vel"] + 0.5 * inst_vel if tr["miss"] == 0 else inst_vel
                tr["xy"] = new_xy
                tr["miss"] = 0
                tr["last_t"] = int(t)
                tr["area"] = float(objs[b].area)
                tr["history"].append((int(t), list(map(float, new_xy))))
                if len(tr["history"]) > 300:
                    tr["history"] = tr["history"][-300:]
            else:
                tr = self.tracks[tid]
                tr["xy"] = preds[tid]
                tr["vel"] *= 0.8
                tr["miss"] += dt

        return out


def _identify_static_roles(sc0: pg.Scene, sc_reset: pg.Scene):
    """Find static button xy, movable expected area, and tall obstacle footprints."""
    tall_obs = []
    for o in list(sc0.dropped) + list(sc_reset.dropped):
        if o.kind == "tall":
            if not any(np.hypot(o.xy[0] - t["xy"][0], o.xy[1] - t["xy"][1]) < 0.06 for t in tall_obs):
                tall_obs.append({
                    "xy": [float(o.xy[0]), float(o.xy[1])],
                    "half_x": max(0.045, float(o.length) * 0.5 + 0.025),
                    "half_y": max(0.045, float(o.width) * 0.5 + 0.025),
                    "top": float(o.top),
                })

    all_objs = [o for o in sc_reset.objects if o.kind in ("object", "large")]
    small_areas = [o.area for o in all_objs if o.area < 0.0028]
    med_area = float(np.median(small_areas)) if small_areas else None

    # Button: persistent between t=0 and reset (if both available) and large footprint (>= 28 cm^2 or >= 1.8x movable)
    btn_cands = []
    for o in all_objs:
        is_large = o.area >= 0.0028 or (med_area is not None and len(small_areas) >= 3 and o.area >= 1.8 * med_area)
        if not is_large:
            continue
        persistent = (not sc0.objects) or any(
            np.hypot(o.xy[0] - o0.xy[0], o.xy[1] - o0.xy[1]) < 0.030 and o0.area >= 0.0022
            for o0 in sc0.objects
        )
        score = o.area + (0.01 if persistent else 0.0) + (0.002 if o.colour.get("achromatic") else 0.0)
        btn_cands.append((score, o))

    button_xy = None
    if btn_cands:
        btn_cands.sort(key=lambda x: x[0], reverse=True)
        button_xy = [float(btn_cands[0][1].xy[0]), float(btn_cands[0][1].xy[1])]

    return button_xy, med_area, tall_obs


def _movables(sc: pg.Scene, button_xy: list[float] | None, exp_area: float | None) -> list[pg.GeoObject]:
    objs = []
    for o in sc.objects:
        if o.kind != "object":
            continue
        if button_xy is not None and np.hypot(o.xy[0] - button_xy[0], o.xy[1] - button_xy[1]) < 0.055:
            continue
        if exp_area and exp_area < 0.0024 and o.area > 0.0028:
            continue
        objs.append(o)
    return merge_splits(objs, exp_area)


class TargetStillThere(Premise):
    """Target object remains near its expected xy when unoccluded by the gripper."""
    name = "target_still_there"
    cost = 0
    stale_after = None

    def __init__(self, field: "VideoRepickField"):
        self.field = field
        self._last_ok_step = -999

    def check(self, o, step):
        if self.field.in_hold_phase():
            return Check(OK)
        txy = self.field.target_xy
        if np.linalg.norm(o.p[:2] - txy) < 0.080:
            return Check(UNKNOWN, "gripper near target")
        if step - self._last_ok_step < 2 and self._last_ok_step >= 0:
            return Check(OK)

        def _hue_matches(ob, tc, th):
            if ob.colour.get("achromatic"):
                return True
            if th is not None and ob.colour.get("h") is not None:
                return _hue_dist(ob.colour["h"], th) <= 45.0
            return ob.colour.get("name") == tc

        def _hue_close(ob, tc, th):
            if ob.colour.get("achromatic"):
                return False
            if th is not None and ob.colour.get("h") is not None:
                return _hue_dist(ob.colour["h"], th) <= 25.0
            return ob.colour.get("name") == tc

        def _match_here(mov):
            near = [ob for ob in mov if np.hypot(ob.xy[0] - txy[0], ob.xy[1] - txy[1]) < 0.050]
            if not near:
                return "miss"
            tc = getattr(self.field, "target_colour", None)
            th = getattr(self.field, "target_hue", None)
            if tc and all(not _hue_matches(ob, tc, th) for ob in near):
                if any(_hue_close(ob, tc, th) for ob in mov):
                    return "colour_swap"
            return "ok"

        drop_kw = dict(drop_xy=[(self.field.button_xy, 0.055)], expected_area=self.field.exp_area, white_balance=True)
        scf = pg.detect(pg.frame_from_obs(o, "front"), **drop_kw)
        movf = _movables(scf, self.field.button_xy, self.field.exp_area)
        mf = _match_here(movf)
        if mf == "ok":
            self._last_ok_step = step
            return Check(OK)
        if mf == "colour_swap":
            return Check(BROKEN, f"colour at target {np.round(txy, 3).tolist()} no longer matches {self.field.target_colour}")

        # Check wrist view if front missed (e.g. behind tall wall)
        fw = pg.frame_from_obs(o, "wrist")
        if fw.depth is not None and fw.extrinsic is not None:
            scw = pg.detect(fw, **drop_kw)
            movw = _movables(scw, self.field.button_xy, self.field.exp_area)
            mw = _match_here(movw)
            if mw == "ok":
                self._last_ok_step = step
                return Check(OK)
            if mw == "colour_swap":
                return Check(BROKEN, f"colour at target {np.round(txy, 3).tolist()} no longer matches {self.field.target_colour}")

        if scf.robot is not None:
            uv = pg.project(np.array([txy[0], txy[1], 0.02]), o.extrinsic)
            u, v = int(round(float(uv[0]))), int(round(float(uv[1])))
            H, W = scf.robot.shape
            u0, u1 = max(0, u - 8), min(W, u + 9)
            v0, v1 = max(0, v - 8), min(H, v + 9)
            if u0 < u1 and v0 < v1 and scf.robot[v0:v1, u0:u1].any():
                return Check(UNKNOWN, "robot occludes target")

        if self._occluded_behind_tall(o, txy) and not self._wrist_covers(o, txy):
            return Check(UNKNOWN, "target occluded behind tall obstacle")

        return Check(BROKEN, f"no object within 5.0cm of target {np.round(txy, 3).tolist()}")

    def _occluded_behind_tall(self, o, txy) -> bool:
        if not self.field.tall_obs or o.extrinsic is None:
            return False
        E = np.asarray(o.extrinsic, dtype=float)
        C = -E[:, :3].T @ E[:, 3]
        P = np.array([float(txy[0]), float(txy[1]), 0.02], dtype=float)
        d = P - C
        for t in self.field.tall_obs:
            lo = np.array([t["xy"][0] - t["half_x"], t["xy"][1] - t["half_y"], 0.0])
            hi = np.array([t["xy"][0] + t["half_x"], t["xy"][1] + t["half_y"], float(t["top"])])
            with np.errstate(divide="ignore", invalid="ignore"):
                t1 = np.where(np.abs(d) > 1e-9, (lo - C) / d, np.where((C >= lo) & (C <= hi), -1e9, 1e9))
                t2 = np.where(np.abs(d) > 1e-9, (hi - C) / d, np.where((C >= lo) & (C <= hi), 1e9, -1e9))
            tmin = float(np.max(np.minimum(t1, t2)))
            tmax = float(np.min(np.maximum(t1, t2)))
            if tmin <= tmax and 0.0 < tmax and tmin < 1.0:
                return True
        return False

    @staticmethod
    def _wrist_covers(o, txy) -> bool:
        if o.wrist_depth is None or o.wrist_extrinsic is None or o.p[2] > 0.22:
            return False
        K = o.wrist_K if o.wrist_K is not None else pg.K_DEFAULT
        uv = pg.project(np.array([float(txy[0]), float(txy[1]), 0.02]), o.wrist_extrinsic, K)
        H, W = np.asarray(o.wrist_depth).shape[:2]
        return 14.0 <= float(uv[0]) <= W - 14.0 and 14.0 <= float(uv[1]) <= H - 14.0

    def resolve(self, window):
        if not window.frames or self.field.exp_area is None:
            return None
        # Track from known pre-break positions over window frames
        tr = FixedSetTracker(self.field.exp_area, gate_per_step=0.016, gate_max=0.18)
        init_objs = [pg.GeoObject(
            id=i + 1, xy=list(xy), top=0.04, area=self.field.exp_area,
            length=0.04, width=0.04, yaw=0.0, shape="box", kind="object",
            n_cells=10, pixel=[0.0, 0.0], bbox=[0, 0, 1, 1], n_pixels=10,
            colour={"name": "unknown", "achromatic": False},
        ) for i, xy in enumerate([self.field.target_xy] + self.field.non_targets)]
        tr.init(init_objs, window.opened - 1)
        last_mov = []
        for s, obs in window.frames:
            sc = _detect_dual_obs(obs, drop_xy=[(self.field.button_xy, 0.055)], expected_area=self.field.exp_area)
            last_mov = _movables(sc, self.field.button_xy, self.field.exp_area)
            tr.step(last_mov, s)
        ttrack = tr.tracks.get(1)
        last_obs = window.frames[-1][1] if window.frames else None
        occ_end = (last_obs is not None and ttrack is not None and
                   np.linalg.norm(last_obs.p[:2] - ttrack["xy"]) < 0.080 and len(ttrack["history"]) >= 2)
        if ttrack and (ttrack["miss"] <= 2 or occ_end) and len(ttrack["ambig"]) == 1:
            new_xy = ttrack["xy"].tolist()
            tc = getattr(self.field, "target_colour", None)
            th = getattr(self.field, "target_hue", None)
            if tc and last_mov:
                near = min(last_mov, key=lambda ob: np.hypot(ob.xy[0] - new_xy[0], ob.xy[1] - new_xy[1]))
                if np.hypot(near.xy[0] - new_xy[0], near.xy[1] - new_xy[1]) < 0.045 and not near.colour.get("achromatic"):
                    mismatch = (_hue_dist(near.colour["h"], th) > 45.0) if (th is not None and near.colour.get("h") is not None) else (near.colour.get("name") != tc)
                    if mismatch:
                        return None
            others = [tr.tracks[k]["xy"].tolist() for k in tr.tracks if k != 1]
            return Resolution(True, {"target_xy": new_xy, "non_targets": others}, "evidence:window_track")
        return None

    def best_guess(self, window):
        if window.frames:
            _, obs = window.frames[-1]
            sc = _detect_dual_obs(obs, drop_xy=[(self.field.button_xy, 0.055)], expected_area=self.field.exp_area)
            mov = _movables(sc, self.field.button_xy, self.field.exp_area)
            tc = getattr(self.field, "target_colour", None)
            th = getattr(self.field, "target_hue", None)
            if tc:
                cands = [
                    ob for ob in mov if (not ob.colour.get("achromatic")) and (
                        (_hue_dist(ob.colour["h"], th) <= 35.0) if (th is not None and ob.colour.get("h") is not None)
                        else (ob.colour.get("name") == tc)
                    )
                ]
            else:
                cands = mov
            if not cands:
                cands = mov
            # Prefer a moved object if check saw an empty spot / wrong colour at target_xy
            if cands:
                unmatched = [ob for ob in cands if np.hypot(ob.xy[0] - self.field.target_xy[0], ob.xy[1] - self.field.target_xy[1]) > 0.045]
                # Exclude static non_targets if we can identify the newly appearing/moved candidate
                non_t = list(self.field.non_targets)
                novel = [ob for ob in unmatched if all(np.hypot(ob.xy[0] - nt[0], ob.xy[1] - nt[1]) > 0.040 for nt in non_t)]
                pick_pool = novel or (cands if tc else [])
                if pick_pool:
                    best = min(pick_pool, key=lambda ob: np.hypot(ob.xy[0] - self.field.target_xy[0],
                                                                  ob.xy[1] - self.field.target_xy[1]))
                    others = [ob.xy for ob in mov if ob is not best]
                    tag = "best_guess:novel_or_colour" if (novel or tc) else "best_guess:nearest_to_last"
                    return Resolution(True, {"target_xy": list(best.xy), "non_targets": others}, tag, uncertain=True)
            if np.linalg.norm(obs.p[:2] - self.field.target_xy) < 0.075 and obs.p[2] < 0.16:
                return Resolution(True, {"target_xy": self.field.target_xy.tolist(), "non_targets": self.field.non_targets},
                                  "best_guess:stay_gripper_occluded", uncertain=True)
        return Resolution(True, {"target_xy": self.field.target_xy.tolist(), "non_targets": self.field.non_targets},
                          "best_guess:stay", uncertain=True)


class VideoRepickField:
    """Multi-repeat VideoRepick potential field with hover guard, re-perception, and premise monitoring."""

    def __init__(self, ctx, target_xy, non_targets, button_xy, tall_obs, exp_area,
                 num_repeats, sheet: asr.AnswerSheet, key_frames: list, uncertain: bool = False,
                 target_colour: str | None = None, target_hue: float | None = None):
        self.target_colour = target_colour
        self.target_hue = target_hue
        self.ctx = ctx
        self.log = ctx.log
        self.target_xy = np.asarray(target_xy[:2], dtype=float)
        self.non_targets = [list(map(float, xy[:2])) for xy in non_targets]
        self.button_xy = np.asarray(button_xy[:2], dtype=float)
        self.tall_obs = list(tall_obs)
        self.exp_area = exp_area
        self.num_repeats = max(1, int(num_repeats))
        self.sheet = sheet
        self.key_frames = list(key_frames)
        self.uncertain = uncertain

        self.repeat_idx = 0
        self.phase = "pick"          # pick | pregrasp | put_down | put_down_lower | retreat | press_button | press_button_contact
        self.phase_steps = 0
        self.hover_steps = 0
        self.lift_streak = 0
        self.release_streak = 0
        self.close_streak = 0
        self._prev_finger = None
        self.empty_close_seen = False
        self.pending_reacquire = False
        self._reacquire_retreat_sent = False
        self._reacquire_model = False
        self.last_release_xy = None
        self._release_sent = False
        self._close_sent = False
        self._retreat_sent = False
        self._lift_sent = False
        self._press_idx = 0
        self.pick_latched = False
        self.latched_steps = 0
        self.descended = False
        self.grasp_finger = 0.020

        self.fc = pr.FailureCounter(reperceive_after=4, give_up_after=8, log=self.log)
        self._changed = True
        self._stage = self._build_stage()

        reserve = int(ctx.opts.get("reserve_steps", 140))
        self.monitor = PremiseMonitor(
            [TargetStillThere(self)],
            step_limit=ctx.step_limit,
            reserve=reserve,
            quiet=6,
            quiet_max=20,
            max_rebuilds=max(1, ctx.max_calls - sheet.calls),
            rebuild=self._rebuild,
            on_resolved=self._on_resolved,
            log=self.log,
            trace=ctx.trace,
        )

    def in_hold_phase(self) -> bool:
        return self.phase in ("put_down", "put_down_lower", "retreat", "press_button", "press_button_contact")

    def _fresh_bumps(self, include_target: bool = False) -> list[Bump]:
        """Build a fresh Bump list per stage (never share Bump objects across stages)."""
        bumps = []
        tx, ty = self.target_xy
        for i, xy in enumerate(self.non_targets):
            d_t = float(np.hypot(xy[0] - tx, xy[1] - ty))
            if not include_target and d_t < 0.025:
                continue
            hxy = 0.036 if include_target else min(0.034, max(0.022, 0.55 * d_t))
            bumps.append(Bump(f"obj_{i}", np.array([xy[0], xy[1], 0.02]), np.array([hxy, hxy, 0.075])))
        if include_target:
            bumps.append(Bump("target_obj", np.array([tx, ty, 0.02]), np.array([0.036, 0.036, 0.075])))
        else:
            bumps.append(Bump("button", np.array([self.button_xy[0], self.button_xy[1], 0.02]),
                              np.array([0.058, 0.058, 0.075])))
        for j, t in enumerate(self.tall_obs):
            bumps.append(Bump(f"tall_{j}", np.array([t["xy"][0], t["xy"][1], t["top"] * 0.5]),
                              np.array([t["half_x"], t["half_y"], t["top"] * 0.5 + 0.04])))
        return bumps

    def _safe_drop_xy(self) -> np.ndarray:
        """Return a drop position near target_xy that stays clear of non-targets and button."""
        return self.target_xy.copy()

    def _transit_z(self, gx: float, gy: float) -> float:
        tz = 0.15
        anchors = [(-0.06, 0.0), (float(self.target_xy[0]), float(self.target_xy[1])), (float(self.button_xy[0]), float(self.button_xy[1]))]
        for t in self.tall_obs:
            tx, ty = float(t["xy"][0]), float(t["xy"][1])
            hx, hy = float(t["half_x"]) + 0.08, float(t["half_y"]) + 0.08
            hit = False
            for ax, ay in anchors:
                for u in np.linspace(0.0, 1.0, 11):
                    px, py = ax + u * (gx - ax), ay + u * (gy - ay)
                    if abs(px - tx) <= hx and abs(py - ty) <= hy:
                        hit = True
                        break
                if hit:
                    break
            if hit:
                tz = max(tz, float(t["top"]) + 0.05)
        return tz

    def _build_stage(self) -> Stage:
        tx, ty = float(self.target_xy[0]), float(self.target_xy[1])
        bx, by = float(self.button_xy[0]), float(self.button_xy[1])
        tz_t = self._transit_z(tx, ty)
        tz_b = self._transit_z(bx, by)

        if self.phase == "pick":
            return Stage(
                f"pick_{self.repeat_idx + 1}",
                goal=np.array([tx, ty, 0.105]),
                sigma=np.array([0.025, 0.025, 0.025]),
                workspace=Workspace(np.array([tx, ty, 0.04]), radius=0.075, z_max=0.17, guard=0.08),
                bumps=self._fresh_bumps(include_target=False),
                prompt="pick up the cube",
                gripper=1.0,
                transit_z=tz_t,
            )
        if self.phase == "pregrasp":
            return Stage(
                f"pregrasp_{self.repeat_idx + 1}",
                goal=np.array([tx, ty, 0.022]),
                sigma=np.array([0.010, 0.010, 0.010]),
                workspace=Workspace(np.array([tx, ty, 0.022]), radius=0.0, z_max=0.0),
                bumps=self._fresh_bumps(include_target=False),
                prompt="pick up the cube",
                gripper=1.0,
                transit_z=tz_t,
                floor_z=0.012,
            )
        if self.phase == "grasp_close":
            return Stage(
                f"grasp_close_{self.repeat_idx + 1}",
                goal=np.array([tx, ty, 0.024]),
                sigma=np.array([0.012, 0.012, 0.012]),
                workspace=Workspace(np.array([tx, ty, 0.032]), radius=0.055, z_max=0.085, guard=0.08),
                bumps=self._fresh_bumps(include_target=False),
                prompt="pick up the cube",
                gripper=None,
                transit_z=tz_t,
                floor_z=0.012,
            )
        if self.phase == "put_down":
            dxy = self._safe_drop_xy()
            return Stage(
                f"put_down_{self.repeat_idx + 1}",
                goal=np.array([dxy[0], dxy[1], 0.045]),
                sigma=np.array([0.025, 0.025, 0.025]),
                workspace=Workspace(np.array([dxy[0], dxy[1], 0.05]), radius=0.085, z_max=0.22, guard=0.08),
                bumps=self._fresh_bumps(include_target=False),
                prompt="put it down",
                gripper=-1.0,
                transit_z=self._transit_z(dxy[0], dxy[1]),
            )
        if self.phase == "put_down_lower":
            dxy = self._safe_drop_xy()
            return Stage(
                f"put_down_lower_{self.repeat_idx + 1}",
                goal=np.array([dxy[0], dxy[1], 0.022]),
                sigma=np.array([0.015, 0.015, 0.012]),
                workspace=Workspace(np.array([dxy[0], dxy[1], 0.025]), radius=0.022, z_max=0.045, guard=0.08),
                bumps=self._fresh_bumps(include_target=False),
                prompt="put it down",
                gripper=-1.0,
                transit_z=self._transit_z(dxy[0], dxy[1]),
            )
        if self.phase == "retreat":
            dxy = self._safe_drop_xy()
            return Stage(
                f"retreat_{self.repeat_idx + 1}",
                goal=np.array([dxy[0], dxy[1], 0.14]),
                sigma=np.array([0.025, 0.025, 0.020]),
                workspace=Workspace(np.array([dxy[0], dxy[1], 0.14]), radius=0.0, z_max=0.0),
                bumps=self._fresh_bumps(include_target=False),
                prompt="put it down",
                gripper=1.0,
                transit_z=self._transit_z(dxy[0], dxy[1]),
            )
        if self.phase == "press_button":
            return Stage(
                "press_button",
                goal=np.array([bx, by, 0.055]),
                sigma=np.array([0.025, 0.025, 0.025]),
                workspace=Workspace(np.array([bx, by, 0.04]), radius=0.035, z_max=0.17, guard=0.08),
                bumps=self._fresh_bumps(include_target=True),
                prompt="press the button to finish",
                gripper=-1.0,
                transit_z=tz_b,
            )
        return Stage(
            "press_button_contact",
            goal=np.array([bx, by, 0.020]),
            sigma=np.array([0.012, 0.012, 0.010]),
            workspace=Workspace(np.array([bx, by, 0.020]), radius=0.0, z_max=0.0),
            bumps=self._fresh_bumps(include_target=True),
            prompt="press the button to finish",
            gripper=-1.0,
            transit_z=tz_b,
            floor_z=0.010,
        )

    def _set_phase(self, phase: str):
        self.phase = phase
        self.phase_steps = 0
        self.hover_steps = 0
        self.lift_streak = 0
        self.release_streak = 0
        self.close_streak = 0
        self._prev_finger = None
        self.empty_close_seen = False
        self._release_sent = False
        self._close_sent = False
        self._retreat_sent = False
        self._lift_sent = False
        self.pick_latched = False
        self.latched_steps = 0
        if phase not in ("pick", "pregrasp", "grasp_close"):
            self.descended = False
        if phase in ("pick", "pregrasp", "grasp_close"):
            self.grasp_finger = 0.020
        if phase != "pick":
            self.pending_reacquire = False
            self._reacquire_retreat_sent = False
            self._reacquire_model = False
        self._stage = self._build_stage()
        self._changed = True

    def _reperceive_target(self, o, use_model: bool = False):
        sc = _detect_dual_obs(o, drop_xy=[(self.button_xy, 0.055)], expected_area=self.exp_area)
        mov = _movables(sc, self.button_xy, self.exp_area)
        if not mov:
            return
        ref = self.last_release_xy if self.last_release_xy is not None else self.target_xy
        if use_model and self.sheet.calls < self.sheet.max_calls:
            ff = pg.frame_from_obs(o, "front")
            scf = pg.detect(ff, drop_xy=[(self.button_xy, 0.055)], expected_area=self.exp_area, white_balance=True)
            movf = _movables(scf, self.button_xy, self.exp_area)
            cand_objs, cur_img = (movf, o.rgb) if movf and any(
                np.hypot(ob.xy[0] - ref[0], ob.xy[1] - ref[1]) < 0.06 for ob in movf
            ) else (_movables(pg.detect(pg.frame_from_obs(o, "wrist"), drop_xy=[(self.button_xy, 0.055)],
                                        expected_area=self.exp_area, white_balance=True),
                              self.button_xy, self.exp_area), o.wrist)
            if cand_objs and cur_img is not None:
                best = min(cand_objs, key=lambda ob: np.hypot(ob.xy[0] - ref[0], ob.xy[1] - ref[1]))
                st, kn = pr.verify_target(
                    self.sheet, best.id, cand_objs, cur_img,
                    "the target object that was picked up in the video",
                    keys=self.key_frames, hint=f"closest to {np.round(ref, 3).tolist()} is {best.id}",
                    counter=self.fc,
                )
                if st in ("confirmed", "replaced") and kn is not None:
                    chosen = next((ob for ob in cand_objs if ob.id == kn), best)
                    self.target_xy = np.array(chosen.xy[:2], dtype=float)
                    self.non_targets = [list(ob.xy[:2]) for ob in mov if np.hypot(ob.xy[0] - chosen.xy[0], ob.xy[1] - chosen.xy[1]) > 0.025]
                    self._stage = self._build_stage()
                    self._changed = True
                    return

        best = min(mov, key=lambda ob: np.hypot(ob.xy[0] - ref[0], ob.xy[1] - ref[1]))
        if np.hypot(best.xy[0] - ref[0], best.xy[1] - ref[1]) < 0.08:
            self.target_xy = np.array(best.xy[:2], dtype=float)
            self.non_targets = [list(ob.xy[:2]) for ob in mov if ob is not best]
            self._stage = self._build_stage()
            self._changed = True

    def _rebuild(self, window, info):
        hint_lines = [f"broken: {info.get('broken')}", f"last target_xy: {np.round(self.target_xy, 3).tolist()}"]
        ans, regions = self.ctx.rebuild(window.frames, "\n".join(hint_lines))
        if not ans or not ans.get("confident"):
            return None
        tid = ans.get("target_region")
        reg = next((r for r in regions if r.get("id") == tid), None)
        if reg is None:
            return None
        new_xy = list(reg["centre"][:2])
        others = [r["centre"][:2] for r in regions if r.get("id") != tid and
                  np.hypot(r["centre"][0] - self.button_xy[0], r["centre"][1] - self.button_xy[1]) > 0.055 and
                  r.get("top_z", 0.04) < 0.12]
        return Resolution(True, {"target_xy": new_xy, "non_targets": others}, "model")

    def _on_resolved(self, name: str, r: Resolution):
        if isinstance(r.value, dict) and "target_xy" in r.value:
            self.target_xy = np.asarray(r.value["target_xy"][:2], dtype=float)
            if "non_targets" in r.value:
                self.non_targets = [list(map(float, xy[:2])) for xy in r.value["non_targets"]]
            self.last_release_xy = None
            self._set_phase("pick")
            self.log(f"  resolved {name} ({r.how}): target_xy -> {np.round(self.target_xy, 3).tolist()}")

    # ---- runtime interface
    def gripper(self, o, g: float) -> float:
        if self.phase in ("pregrasp", "retreat") or (self.phase == "pick" and self.pending_reacquire):
            return 1.0
        if self.phase == "pick" and self.descended and not self.empty_close_seen and GRASP_FINGER_MIN <= o.finger <= 0.028 and (self.pick_latched or o.p[2] > 0.040):
            return -1.0
        if self.phase in ("put_down", "put_down_lower") and GRASP_FINGER_MIN <= o.finger <= 0.028 and o.p[2] > 0.065:
            return -1.0
        return g

    def forced_plan(self, o):
        if self.phase == "pick" and self.pick_latched and not self._lift_sent and self.latched_steps >= 12:
            self._lift_sent = True
            z0 = float(o.p[2])
            pts = [[float(o.p[0]), float(o.p[1]), min(0.095, z0 + 0.008 * k)] for k in range(1, 10)]
            return {"name": "lift_latched", "points": pts, "grippers": [-1.0] * len(pts)}
        if self.phase == "grasp_close" and not self._close_sent:
            if self.phase_steps >= 18 and np.linalg.norm(o.p[:2] - self.target_xy) < 0.045 and o.p[2] < 0.060:
                self._close_sent = True
                tx, ty = float(self.target_xy[0]), float(self.target_xy[1])
                z_hold = min(float(o.p[2]), 0.022)
                pts, grips = [], []
                cur = np.array([float(o.p[0]), float(o.p[1]), float(o.p[2])])
                target_pt = np.array([tx, ty, z_hold])
                dist = float(np.linalg.norm(cur - target_pt))
                if dist > 0.008:
                    n_mv = max(2, min(6, int(np.ceil(dist / 0.012))))
                    for a in np.linspace(0.0, 1.0, n_mv)[1:]:
                        pt = cur + a * (target_pt - cur)
                        pts.append([float(pt[0]), float(pt[1]), float(pt[2])])
                        grips.append(1.0)
                for _ in range(10):
                    pts.append([tx, ty, z_hold])
                    grips.append(-1.0)
                return {"name": "close_grasp", "points": pts, "grippers": grips}
        if self.phase == "press_button_contact":
            offsets = [(0.0, 0.0), (0.016, 0.0), (-0.016, 0.0), (0.0, 0.016), (0.0, -0.016)]
            if self._press_idx < len(offsets) and self.phase_steps >= 25 * (self._press_idx + 1):
                dx, dy = offsets[self._press_idx]
                self._press_idx += 1
                bx, by = float(self.button_xy[0] + dx), float(self.button_xy[1] + dy)
                pts = []
                cur = np.array([float(o.p[0]), float(o.p[1]), float(o.p[2])])
                if np.hypot(cur[0] - bx, cur[1] - by) > 0.012 or cur[2] < 0.045:
                    z_hi = max(float(cur[2]), 0.055 if np.hypot(cur[0] - bx, cur[1] - by) <= 0.030 else 0.095)
                    if cur[2] < z_hi - 0.008:
                        n_up = max(2, int(np.ceil((z_hi - cur[2]) / 0.014)))
                        for z in np.linspace(cur[2], z_hi, n_up)[1:]:
                            pts.append([float(cur[0]), float(cur[1]), float(z)])
                    dxy = np.hypot(bx - cur[0], by - cur[1])
                    n_xy = max(2, int(np.ceil(dxy / 0.014)))
                    for a in np.linspace(0.0, 1.0, n_xy)[1:]:
                        pts.append([float(cur[0] + a * (bx - cur[0])), float(cur[1] + a * (by - cur[1])), z_hi])
                    z_top = z_hi
                else:
                    z_top = float(cur[2])
                n_dn = max(4, int(np.ceil(max(0.01, z_top - 0.008) / 0.012)))
                for z in np.linspace(z_top, 0.008, n_dn)[1:]:
                    pts.append([bx, by, float(z)])
                pts.extend([[bx, by, 0.006], [bx, by, 0.006]])
                return {"name": "press_button_down", "points": pts, "grippers": [-1.0] * len(pts)}
        if self.phase == "put_down_lower" and not self._release_sent:
            dxy = self._safe_drop_xy()
            if (np.linalg.norm(o.p[:2] - dxy) < 0.030 and o.p[2] < 0.042) or self.phase_steps >= 25:
                self._release_sent = True
                pts = [[float(o.p[0]), float(o.p[1]), 0.025]] * 4 + [
                    [float(o.p[0]), float(o.p[1]), 0.025 + 0.01 * k] for k in range(1, 10)
                ]
                grips = [1.0] * len(pts)
                return {"name": "release_and_retreat", "points": pts, "grippers": grips}
        if self.phase == "pick" and self.pending_reacquire and not self._reacquire_retreat_sent and o.p[2] < 0.115:
            self._reacquire_retreat_sent = True
            z0 = float(o.p[2])
            pts = [[float(o.p[0]), float(o.p[1]), min(0.135, z0 + 0.015 * k)] for k in range(1, 9)]
            return {"name": "reacquire_retreat", "points": pts, "grippers": [1.0] * len(pts)}
        if self.phase == "retreat" and not self._retreat_sent and o.p[2] < 0.110:
            self._retreat_sent = True
            z0 = float(o.p[2])
            pts = [[float(o.p[0]), float(o.p[1]), min(0.145, z0 + 0.012 * k)] for k in range(1, 11)]
            return {"name": "retreat_up", "points": pts, "grippers": [1.0] * len(pts)}
        return None

    def stage(self) -> Stage:
        return self._stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def update(self, o) -> list[str]:
        ev = []
        self.phase_steps += 1
        self.monitor.update(o, o.step)

        if self.phase == "pick" and self.pending_reacquire and o.p[2] > 0.115:
            use_m = bool(self._reacquire_model)
            self.pending_reacquire = False
            self._reacquire_retreat_sent = False
            self._reacquire_model = False
            self._reperceive_target(o, use_model=use_m)
            ev.append(f"reacquired target at {np.round(self.target_xy, 3).tolist()}")

        if self.phase in ("pick", "pregrasp", "grasp_close"):
            if o.p[2] < 0.062 and np.linalg.norm(o.p[:2] - self.target_xy) < 0.065:
                self.descended = True

        if self.phase == "pick":
            # Latch grasp closed once lifted slightly above table so pi0.5 cannot dip and release mid-pick
            if self.descended and not self.empty_close_seen and GRASP_FINGER_MIN <= o.finger <= 0.028 and (self.pick_latched or o.p[2] > 0.042):
                self.pick_latched = True
                self.latched_steps += 1
            elif self.empty_close_seen or not (GRASP_FINGER_MIN <= o.finger <= 0.028):
                self.pick_latched = False
                self.latched_steps = 0
            # Require prior descent to object and stable non-empty finger settle while lifted
            if self.descended and not self.empty_close_seen and GRASP_FINGER_MIN <= o.finger <= 0.028 and o.p[2] > 0.054:
                self.lift_streak += 1
            else:
                self.lift_streak = 0
            if self.lift_streak >= 3 and not self.monitor.hold:
                self.grasp_finger = float(o.finger)
                self.fc.success(f"pick_{self.repeat_idx}")
                self._set_phase("put_down")
                ev.append(f"picked repeat {self.repeat_idx + 1} (f={self.grasp_finger:.4f})")
                return ev

            # Detect empty gripper close or prolonged hover above target
            if o.finger < 0.003 and o.p[2] < 0.065:
                self.empty_close_seen = True
            if self.empty_close_seen and o.finger > 0.032:
                act = self.fc.fail(f"pick_{self.repeat_idx}", approach="policy", why="empty grasp close")
                self.empty_close_seen = False
                if act == "reperceive":
                    self._reperceive_target(o, use_model=True)
                    ev.append("reperceive after empty grasp")
                self._set_phase("pregrasp")
                ev.append("pregrasp after empty grasp")
                return ev

            if np.linalg.norm(o.p[:2] - self.target_xy) < 0.07 and o.p[2] > 0.060:
                self.hover_steps += 1
            else:
                self.hover_steps = 0
            if self.hover_steps >= 65 or (self.phase_steps >= 115 and not self.pick_latched and not self.monitor.hold):
                act = self.fc.fail(f"pick_{self.repeat_idx}", approach="hover", why="hover timeout")
                if act == "reperceive":
                    self._reperceive_target(o, use_model=True)
                    ev.append("reperceive after hover")
                self._set_phase("pregrasp")
                ev.append("pregrasp channel after hover")
                return ev

        elif self.phase == "pregrasp":
            if (o.finger > 0.030 and np.linalg.norm(o.p[:2] - self.target_xy) < 0.016 and o.p[2] < 0.032) or (
                o.finger > 0.030 and self.phase_steps >= 45
            ) or self.phase_steps >= 55:
                self._set_phase("grasp_close")
                ev.append("at pregrasp -> hand closing to policy")
                return ev

        elif self.phase == "grasp_close":
            if o.finger < 0.003 and self.phase_steps >= 10:
                act = self.fc.fail(f"pick_{self.repeat_idx}", approach="grasp_close", why="empty grasp close")
                self._set_phase("pick")
                self.pending_reacquire = True
                self._reacquire_retreat_sent = False
                self._reacquire_model = (act == "reperceive")
                ev.append("empty grasp_close -> retreat & reacquire")
                return ev
            f_settled = self._prev_finger is not None and abs(o.finger - self._prev_finger) < 0.0020
            self._prev_finger = float(o.finger)
            if f_settled and ((GRASP_FINGER_MIN <= o.finger < 0.027) or (GRASP_FINGER_MIN <= o.finger < 0.030 and self.phase_steps >= 15)):
                self.close_streak += 1
            else:
                self.close_streak = 0
            if self.close_streak >= 3:
                self._set_phase("pick")
                self.descended = True
                self.pick_latched = True
                ev.append(f"policy closed gripper (f={o.finger:.4f}) -> allow lift")
                return ev
            if self.phase_steps >= 45:
                act = self.fc.fail(f"pick_{self.repeat_idx}", approach="grasp_close", why="no close at pregrasp")
                self._set_phase("pick")
                self.pending_reacquire = True
                self._reacquire_retreat_sent = False
                self._reacquire_model = (act == "reperceive")
                ev.append("grasp_close timeout -> retreat & reacquire")
                return ev

        elif self.phase in ("put_down", "put_down_lower"):
            release_thresh = max(0.033, self.grasp_finger + 0.008)
            if o.finger >= release_thresh:
                self.release_streak += 1
            else:
                self.release_streak = 0
            if self.release_streak >= 3:
                self.last_release_xy = o.p[:2].copy()
                self.target_xy = o.p[:2].copy()
                if o.p[2] > 0.068:
                    self._finish_repeat(ev)
                else:
                    self._set_phase("retreat")
                    ev.append("retreat after release")
                return ev
            if self.phase == "put_down" and self.phase_steps >= 55:
                self._set_phase("put_down_lower")
                ev.append("lower held object to table")
                return ev

        elif self.phase == "retreat":
            if o.p[2] > 0.120 or self.phase_steps >= 25:
                self._finish_repeat(ev)
                if self.phase == "pick" and o.p[2] > 0.115:
                    self.pending_reacquire = False
                    self._reperceive_target(o, use_model=False)
                    ev.append(f"reacquired target at {np.round(self.target_xy, 3).tolist()}")
                return ev

        elif self.phase == "press_button":
            if self.phase_steps >= 75:
                self._set_phase("press_button_contact")
                ev.append("button press contact channel")
                return ev

        return ev

    def _finish_repeat(self, ev: list[str]):
        self.repeat_idx += 1
        if self.repeat_idx < self.num_repeats:
            self.pending_reacquire = True
            self._set_phase("pick")
            ev.append(f"put down {self.repeat_idx}/{self.num_repeats} -> next pick")
        else:
            self._set_phase("press_button")
            ev.append("all repeats done -> press button")

    def ledger(self) -> dict:
        return {
            "stage": self._stage.name,
            "repeat": self.repeat_idx,
            "num_repeats": self.num_repeats,
            "target_xy": np.round(self.target_xy, 4).tolist(),
            "button_xy": np.round(self.button_xy, 4).tolist(),
            "uncertain": self.uncertain,
            "premises": self.monitor.ledger(),
            "retry": self.fc.summary(),
            "sheet": self.sheet.stats(),
        }


def build_plus(ctx):
    """Compile VideoRepick from conditioning video + reset observation, calling the model only when unsure."""
    os.environ.setdefault("COMPILE_TIMEOUT", "100")
    num_repeats = parse_repeats(ctx.instruction)
    video = list(ctx.video or [])
    p0 = ctx.reset
    sc_reset = _detect_dual_dict(p0, step=ctx.video_len, force_wrist=True)
    sc0 = _detect_dual_dict(video[0], step=0, force_wrist=True) if video else sc_reset

    button_xy, exp_area, tall_obs = _identify_static_roles(sc0, sc_reset)
    sheet = asr.AnswerSheet(
        max_calls=int(ctx.max_calls),
        max_seconds=240.0,
        timeout=100,
        retries=0,
        cache_dir=ctx.out / "looks",
        log=ctx.log,
    )

    if button_xy is None:
        # Ask model for button if geometry could not separate it
        ff = _frame_from_dict(p0, "front", ctx.video_len)
        scf = pg.detect(ff, white_balance=True)
        ans = sheet.ask("Which numbered object is the round button on the table?", scf.objects, p0["rgb"],
                        n_answers=1, tag="button")
        if ans.ok:
            bobj = scf.by_id(ans.ids[0])
            if bobj is not None:
                button_xy = list(bobj.xy[:2])
        if button_xy is None:
            button_xy = [-0.20, 0.0]

    drop_kw = dict(drop_xy=[(button_xy, 0.055)], expected_area=exp_area)
    sc0_m = _detect_dual_dict(video[0], step=0, force_wrist=True, **drop_kw) if video else sc_reset
    sc_reset_m = _detect_dual_dict(p0, step=ctx.video_len, force_wrist=True, **drop_kw)
    mov0 = _movables(sc0_m, button_xy, exp_area)
    mov_reset = _movables(sc_reset_m, button_xy, exp_area)
    if exp_area is None and mov_reset:
        exp_area = float(np.median([o.area for o in mov_reset]))
    n_expected = max(len(mov0), len(mov_reset))

    # Locate video pick/release events
    widths = [float(v.get("finger") if v.get("finger") is not None else 0.04) for v in video]
    gev = asr.gripper_events(widths)
    grasp_idx = next((t for t, kind in gev if kind == "grasp"), None)
    rel_idx = next((t for t, kind in gev if kind == "release" and (grasp_idx is None or t > grasp_idx)), None)
    vid_rel_xy = None
    t_init = 0
    if rel_idx is not None and video[rel_idx].get("eef") is not None:
        vid_rel_xy = np.asarray(video[rel_idx]["eef"][:2], dtype=float)
        t_clear = next(
            (i for i in range(rel_idx, len(video))
             if widths[i] >= 0.033 and video[i].get("eef") is not None and
             (np.linalg.norm(video[i]["eef"][:2] - vid_rel_xy) > 0.075 or video[i]["eef"][2] > 0.175)),
            min(len(video) - 1, rel_idx + 20),
        )
        t_init = t_clear
        for probe in range(t_clear, min(len(video), t_clear + 20)):
            scp = _detect_dual_dict(video[probe], step=probe, force_wrist=True, **drop_kw)
            mp = _movables(scp, button_xy, exp_area)
            if mp and min(np.hypot(o.xy[0] - vid_rel_xy[0], o.xy[1] - vid_rel_xy[1]) for o in mp) < 0.055:
                t_init = probe
                break

    # Adaptive stride-2 tracking from t_init -> end of video -> reset
    tracker = FixedSetTracker(expected_area=exp_area)
    target_tid = None
    has_tall = len(tall_obs) > 0
    if video and vid_rel_xy is not None:
        sc_init = _detect_dual_dict(video[t_init], step=t_init, force_wrist=True, **drop_kw)
        mov_init = _movables(sc_init, button_xy, exp_area)
        if mov_init:
            n_expected = max(n_expected, len(mov_init))
            tracker.init(mov_init, int(video[t_init].get("src_index", t_init)))
            target_tid = min(tracker.tracks, key=lambda k: np.linalg.norm(tracker.tracks[k]["xy"] - vid_rel_xy))

        idx = t_init + 2
        prev_idx = t_init
        while idx < len(video):
            t_src = int(video[idx].get("src_index", idx))
            sc_k = _detect_dual_dict(video[idx], step=t_src, force_wrist=False, **drop_kw)
            mov_k = _movables(sc_k, button_xy, exp_area)
            if len(mov_k) < n_expected:
                sc_k = _detect_dual_dict(video[idx], step=t_src, force_wrist=True, **drop_kw)
                mov_k = _movables(sc_k, button_xy, exp_area)
            # Check intermediate frame only on close passes (crossings) to keep runtime fast
            need_mid = False
            if (idx - prev_idx > 1) and len(mov_k) >= 2:
                pts = np.array([o.xy for o in mov_k])
                dmat = np.linalg.norm(pts[:, None] - pts[None], axis=2) + np.eye(len(pts))
                if float(dmat.min()) < 0.048:
                    need_mid = True
            if need_mid:
                mid = idx - 1
                m_src = int(video[mid].get("src_index", mid))
                scm = _detect_dual_dict(video[mid], step=m_src, force_wrist=False, **drop_kw)
                if len(_movables(scm, button_xy, exp_area)) < n_expected:
                    scm = _detect_dual_dict(video[mid], step=m_src, force_wrist=True, **drop_kw)
                tracker.step(_movables(scm, button_xy, exp_area), m_src)
            tracker.step(mov_k, t_src)
            prev_idx = idx
            idx += 2
        if prev_idx != len(video) - 1:
            last = len(video) - 1
            l_src = int(video[last].get("src_index", last))
            scl = _detect_dual_dict(video[last], step=l_src, force_wrist=True, **drop_kw)
            tracker.step(_movables(scl, button_xy, exp_area), l_src)

    reset_src = (int(video[-1].get("src_index", len(video) - 1)) + 1) if video else 0
    if tracker.tracks:
        tracker.step(mov_reset, reset_src)

    # Evidence self-checks
    ttrack = tracker.tracks.get(target_tid) if target_tid is not None else None
    init_err_ok = (ttrack is not None and vid_rel_xy is not None and
                   float(np.linalg.norm(np.array(ttrack["init_xy"]) - vid_rel_xy)) < 0.055)
    ev = ec.Evidence(
        target_tid,
        (ttrack is not None, [] if ttrack is not None else ["target track not initialized"]),
        (init_err_ok, [] if init_err_ok else ["no object near video release position"]),
        (ttrack is not None and len(ttrack["ambig"]) == 1,
         [] if (ttrack is not None and len(ttrack["ambig"]) == 1) else [f"ambiguous identity set {ttrack['ambig'] if ttrack else None}"]),
        (ttrack is not None and ttrack["miss"] <= 2,
         [] if (ttrack is not None and ttrack["miss"] <= 2) else [f"target unseen at reset (miss={ttrack['miss'] if ttrack else None})"]),
        ec.count_plausible(len(mov_reset), lo=1, expected=n_expected, tol=1, what="movable objects"),
    )

    key_frames = []
    if video:
        key_frames.append((f"after target released (frame {t_init})", video[t_init]["rgb"]))
        key_frames.append(("last conditioning video frame", video[-1]["rgb"]))

    guess_xy = list(ttrack["xy"]) if ttrack is not None else (list(mov_reset[0].xy) if mov_reset else [0.0, 0.0])

    def _ask_model():
        ff = _frame_from_dict(p0, "front", ctx.video_len)
        scf = pg.detect(ff, **drop_kw, white_balance=True)
        movf = _movables(scf, button_xy, exp_area)
        # If target guess is occluded in front view, ask on wrist view
        use_wrist = (not movf) or (min(np.hypot(o.xy[0] - guess_xy[0], o.xy[1] - guess_xy[1]) for o in movf) > 0.055
                                    and p0.get("wrist") is not None and p0.get("wrist_depth") is not None)
        if use_wrist:
            fw = _frame_from_dict(p0, "wrist", ctx.video_len)
            scw = pg.detect(fw, **drop_kw, white_balance=True)
            cands = _movables(scw, button_xy, exp_area)
            cur_rgb = p0["wrist"]
        else:
            cands = movf
            cur_rgb = p0["rgb"]
        if not cands:
            return asr.Answer(False, reason="no candidates")
        best_c = min(cands, key=lambda o: np.hypot(o.xy[0] - guess_xy[0], o.xy[1] - guess_xy[1]))
        return sheet.ask(
            "Which numbered object is the same object that was picked up and put down at the start of the video?",
            cands, cur_rgb, keys=key_frames, mark_keys=False,
            hint=f"tracker best guess is candidate {best_c.id} near ({guess_xy[0]:.3f}, {guess_xy[1]:.3f}); {', '.join(ev.reasons)}",
            n_answers=1, blends=1, crops=1, tag="compile_target",
        )

    ladder = pr.FallbackLadder(log=ctx.log)
    dec = ladder.decide(
        "compile_target", needs_memory=True, evidence=ev,
        ask=_ask_model, memory_guess=guess_xy,
    )

    if dec.route == "model" and isinstance(dec.value, list) and dec.value:
        # Resolve candidate id back to xy from the same view
        ff = _frame_from_dict(p0, "front", ctx.video_len)
        movf = _movables(pg.detect(ff, **drop_kw, white_balance=True), button_xy, exp_area)
        use_wrist = (not movf) or (min(np.hypot(o.xy[0] - guess_xy[0], o.xy[1] - guess_xy[1]) for o in movf) > 0.055
                                    and p0.get("wrist") is not None and p0.get("wrist_depth") is not None)
        cands = _movables(pg.detect(_frame_from_dict(p0, "wrist", ctx.video_len), **drop_kw, white_balance=True), button_xy, exp_area) if use_wrist else movf
        chosen = next((o for o in cands if o.id == dec.value[0]), None)
        target_xy = list(chosen.xy) if chosen is not None else guess_xy
    else:
        target_xy = guess_xy

    # Match target_xy to closest detection in mov_reset for clean coordinates and non-targets
    target_colour, target_hue = None, None
    if mov_reset:
        best_r = min(mov_reset, key=lambda o: np.hypot(o.xy[0] - target_xy[0], o.xy[1] - target_xy[1]))
        if np.hypot(best_r.xy[0] - target_xy[0], best_r.xy[1] - target_xy[1]) < 0.045:
            target_xy = list(best_r.xy)
            non_targets = [list(o.xy) for o in mov_reset if o is not best_r]
            target_colour, target_hue = _select_target_colour(mov_reset, best_r)
        else:
            non_targets = [list(o.xy) for o in mov_reset]
    else:
        non_targets = []

    ctx.log(f"videorepick_plus: repeats={num_repeats} button={np.round(button_xy,3).tolist()} "
            f"target={np.round(target_xy,3).tolist()} n_mov={len(mov_reset)} tall={len(tall_obs)} "
            f"route={dec.route} uncertain={dec.uncertain} col={target_colour}")

    return VideoRepickField(
        ctx, target_xy=target_xy, non_targets=non_targets, button_xy=button_xy,
        tall_obs=tall_obs, exp_area=exp_area, num_repeats=num_repeats,
        sheet=sheet, key_frames=key_frames, uncertain=dec.uncertain,
        target_colour=target_colour, target_hue=target_hue,
    )
