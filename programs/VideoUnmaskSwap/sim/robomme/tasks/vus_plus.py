"""COMPASS2 Tier-2 task field for RoboMME VideoUnmaskSwap (vus).

Geometry-first + color-first video tracking with episode-scoped memory:
  1. Detect the initial colored cubes in frame 0 of the conditioning video (`demo.npz`).
  2. Detect when the opaque white containers cover the cubes, bind each container to its
     cube color (or "empty" for extra distractor containers), and track every container's
     top-cap 3D centroid frame-by-frame across all swaps with constant-velocity assignment.
  3. Run evidence self-checks (`evidence_check.py`): 0 VLM calls when evidence is clean;
     frugal `AnswerSheet` fallback only if a check fails.
  4. Execute each requested target container in order:
     - `approach`: channel potential brings the open gripper above the target container,
       detouring over non-target container `Bump`s.
     - `grasp`: tight policy `Workspace` W_k lets frozen `pi0.5` perform contact grasping
       with the task's native prompt; `FailureCounter` handles empty grasps/slips and
       triggers a bounded contact fallback only on stall/repeated failure.
     - `lift`: channel potential lifts straight up to z=0.215 m with gripper locked closed.
     - `putdown` (for non-final targets): lowers container back to its spot, opens, retreats,
       and advances to the next target.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

import perception
from field import Bump, Stage, Workspace
from tasks import evidence_check as ec
from tasks import plus_geo as geo
from tasks.answer_sheet import AnswerSheet
from tasks.plus_retry import FailureCounter
from tasks.premises import BROKEN, OK, UNKNOWN, Check, Premise, PremiseMonitor, Resolution
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="VideoUnmaskSwap",
    build_plus="tasks.vus_plus:build_plus",
    skill=None,
    opts={"max_model_calls": 2},
)

# Calibrated from the 25 training H5 demos: front-camera top-cap centroid to expert grasp TCP.
TOP_XY_OFFSET = np.array([-0.007, 0.001], dtype=float)
GRASP_Z = 0.064
APPROACH_Z = 0.165
LIFT_Z = 0.215
PUTDOWN_Z = 0.072
TRANSIT_Z = 0.210

FINGER_HOLD_LO = 0.010
FINGER_HOLD_HI = 0.028
FINGER_EMPTY = 0.008

COLOR_WORDS = ("red", "green", "blue", "yellow", "orange", "purple", "cyan", "pink")


def parse_target_colors(instruction: str) -> list[str]:
    """Extract ordered target cube colors from the VideoUnmaskSwap instruction."""
    low = (instruction or "").lower()
    cols = re.findall(r"hiding the (\w+) cube", low)
    if cols:
        return cols
    # Fallback: scan for known color words in order
    pat = r"\b(" + "|".join(COLOR_WORDS) + r")\b"
    return re.findall(pat, low)


def detect_container_tops(
    depth_mm: np.ndarray,
    extrinsic: np.ndarray,
    K: np.ndarray | None = None,
    z_lo: float = 0.055,
    z_hi: float = 0.115,
    min_px: int = 35,
) -> list[dict]:
    """Fast depth-only detector for white container top caps in world xy."""
    K = perception.K_DEFAULT if K is None else np.asarray(K, dtype=float)
    w = geo.backproject(depth_mm, extrinsic, K)
    x, y, z = w[..., 0], w[..., 1], w[..., 2]
    mask = (
        np.isfinite(z)
        & (z > z_lo)
        & (z < z_hi)
        & (x > -0.36)
        & (x < 0.36)
        & (y > -0.36)
        & (y < 0.36)
    )
    lab, n = ndimage.label(mask)
    out = []
    for i in range(1, n + 1):
        m = lab == i
        n_px = int(m.sum())
        if n_px < min_px:
            continue
        zm = z[m]
        z_max = float(np.max(zm))
        top_m = m.copy()
        top_m[m] = zm > (z_max - 0.008)
        cx = float(np.median(x[top_m])) + TOP_XY_OFFSET[0]
        cy = float(np.median(y[top_m])) + TOP_XY_OFFSET[1]
        out.append({"xy": np.array([cx, cy], dtype=float), "top": z_max, "n_px": n_px})
    return out


def track_video_containers(
    demo_npz_path: Path,
    extrinsic: np.ndarray,
    K: np.ndarray,
    target_colors: list[str],
    log=None,
) -> dict:
    """Track containers from initial cube reveal through all swaps to the reset frame."""
    data = np.load(demo_npz_path)
    rgbs = data["rgb"]
    depths = data["depth"]
    joints = data["joints"]
    eefs = data["eef"]
    grippers = data["gripper"]
    n_frames = len(rgbs)

    # 1. Detect initial colored cubes at t=0 (and verify on t=1 if needed).
    cubes: dict[str, np.ndarray] = {}
    cube_objs = []
    for t0 in (0, min(2, n_frames - 1)):
        fr0 = geo.Frame(
            rgb=rgbs[t0],
            depth=depths[t0],
            extrinsic=extrinsic,
            K=K,
            q=joints[t0] if np.all(np.isfinite(joints[t0])) else None,
            eef=eefs[t0] if np.all(np.isfinite(eefs[t0])) else None,
            finger=float(grippers[t0, 0]) if np.isfinite(grippers[t0, 0]) else 0.04,
        )
        sc0 = geo.detect(fr0)
        cand = [o for o in sc0.objects if o.top < 0.055 and not o.colour.get("achromatic", False)]
        if len(cand) >= len(target_colors):
            cube_objs = cand
            for o in cand:
                cname = str(o.colour.get("name", "")).lower()
                if cname and cname not in cubes:
                    cubes[cname] = np.array(o.xy, dtype=float)
            break

    # 2. Find container appearance frame and track frame-by-frame to n_frames - 1.
    tracks = None
    t_cover = None
    max_jump = 0.0
    merge_frames = 0
    min_blobs = 99

    for t in range(1, n_frames):
        blobs = detect_container_tops(depths[t], extrinsic, K, z_lo=0.055)
        if tracks is None:
            if len(blobs) >= max(3, len(cubes)):
                t_cover = t
                c_names = list(cubes.keys())
                c_xys = np.array([cubes[c] for c in c_names], dtype=float) if c_names else np.zeros((0, 2))
                k_xys = np.array([b["xy"] for b in blobs], dtype=float)
                labels = [f"empty_{i}" for i in range(len(blobs))]
                if len(c_names) > 0:
                    cost = np.linalg.norm(k_xys[:, None, :] - c_xys[None, :, :], axis=-1)
                    ri, ci = linear_sum_assignment(cost)
                    for r, c in zip(ri, ci):
                        if cost[r, c] < 0.045:
                            labels[r] = c_names[c]
                tracks = [
                    {"label": labels[i], "xy": blobs[i]["xy"].copy(), "vel": np.zeros(2, dtype=float)}
                    for i in range(len(blobs))
                ]
            continue

        # If blobs merged, retry with higher z_lo to isolate narrower top caps
        if len(blobs) < len(tracks):
            blobs_hi = detect_container_tops(depths[t], extrinsic, K, z_lo=0.062, min_px=20)
            if len(blobs_hi) >= len(tracks):
                blobs = blobs_hi

        min_blobs = min(min_blobs, len(blobs))
        if len(blobs) >= len(tracks):
            k_xys = np.array([b["xy"] for b in blobs], dtype=float)
            pred = np.array([tr["xy"] + tr["vel"] for tr in tracks], dtype=float)
            cost = np.linalg.norm(pred[:, None, :] - k_xys[None, :, :], axis=-1)
            ri, ci = linear_sum_assignment(cost)
            for r, c in zip(ri, ci):
                step_d = float(np.linalg.norm(k_xys[c] - tracks[r]["xy"]))
                max_jump = max(max_jump, step_d)
                tracks[r]["vel"] = k_xys[c] - tracks[r]["xy"]
                tracks[r]["xy"] = k_xys[c].copy()
        else:
            merge_frames += 1
            if len(blobs) > 0:
                k_xys = np.array([b["xy"] for b in blobs], dtype=float)
                pred = np.array([tr["xy"] + tr["vel"] for tr in tracks], dtype=float)
                cost = np.linalg.norm(pred[:, None, :] - k_xys[None, :, :], axis=-1)
                ri, ci = linear_sum_assignment(cost)
                matched = set()
                for r, c in zip(ri, ci):
                    if cost[r, c] < 0.055:
                        tracks[r]["vel"] = k_xys[c] - tracks[r]["xy"]
                        tracks[r]["xy"] = k_xys[c].copy()
                        matched.add(r)
                for r in range(len(tracks)):
                    if r not in matched:
                        tracks[r]["xy"] = tracks[r]["xy"] + tracks[r]["vel"]
            else:
                for tr in tracks:
                    tr["xy"] = tr["xy"] + tr["vel"]

    tracks = tracks or []
    color_to_xy = {tr["label"]: tr["xy"].copy() for tr in tracks if not tr["label"].startswith("empty")}
    all_xys = [tr["xy"].copy() for tr in tracks]

    # 3. Evidence self-checks
    missing = [c for c in target_colors if c not in color_to_xy]
    checks = ec.all_ok(
        ec.colours_found(cube_objs, target_colors),
        ec.count_plausible(len(tracks), lo=max(2, len(target_colors)), hi=6, what="containers"),
        (len(missing) == 0, [f"untracked target colors: {missing}"] if missing else []),
        (max_jump < 0.045, [f"large tracking jump {max_jump:.3f}m"] if max_jump >= 0.045 else []),
        (merge_frames <= 3, [f"too many merged frames: {merge_frames}"] if merge_frames > 3 else []),
    )
    ok, reasons = checks
    if log:
        log(
            f"vus track: n_frames={n_frames} t_cover={t_cover} n_tracks={len(tracks)} "
            f"min_blobs={min_blobs} max_jump={max_jump:.4f} merge={merge_frames} "
            f"ok={ok} reasons={reasons} map={ {k: np.round(v, 3).tolist() for k, v in color_to_xy.items()} }"
        )
    return {
        "ok": ok,
        "reasons": reasons,
        "color_to_xy": color_to_xy,
        "all_xys": all_xys,
        "t_cover": t_cover,
        "max_jump": max_jump,
        "merge_frames": merge_frames,
        "rgbs": rgbs,
    }


def _vlm_fallback_targets(ctx, track_info: dict, target_colors: list[str], K: np.ndarray) -> dict[str, np.ndarray]:
    """Frugal AnswerSheet fallback only when geometry/tracking evidence fails self-checks."""
    res = dict(track_info["color_to_xy"])
    E = np.asarray(ctx.reset["extrinsic"], dtype=float)
    fr_now = geo.Frame(
        rgb=ctx.reset["rgb"],
        depth=ctx.reset["depth"],
        extrinsic=E,
        K=K,
        q=ctx.reset.get("joints"),
        eef=ctx.reset.get("eef"),
        finger=float(ctx.reset.get("finger") or 0.04),
    )
    sc_now = geo.detect(fr_now)
    cands = [o for o in sc_now.objects if o.top > 0.05]
    if not cands:
        return res
    sheet = AnswerSheet(max_calls=int(ctx.opts.get("max_model_calls", 2)), log=ctx.log)
    rgbs = track_info["rgbs"]
    t_cov = track_info.get("t_cover") or min(32, len(rgbs) - 1)
    key_frames = [
        ("initial cubes visible (frame 0)", rgbs[0]),
        (f"containers cover cubes (frame {t_cov})", rgbs[min(t_cov, len(rgbs) - 1)]),
    ]
    for col in target_colors:
        if col in res and track_info["ok"]:
            continue
        hint = None
        if col in res:
            dists = [float(np.linalg.norm(np.asarray(o.xy) - res[col])) for o in cands]
            hint = f"tracker suggests candidate {int(np.argmin(dists)) + 1}"
        ans = sheet.ask(
            f"Which numbered container is hiding the {col} cube at the end of the video?",
            candidates=cands,
            current=ctx.reset["rgb"],
            keys=key_frames,
            hint=hint,
            n_answers=1,
        )
        if ans.ok and ans.ids:
            idx = ans.ids[0] - 1
            if 0 <= idx < len(cands):
                res[col] = np.asarray(cands[idx].xy, dtype=float) + TOP_XY_OFFSET
                ctx.calls.append({"kind": "answer_sheet", "color": col, "id": ans.ids[0], "conf": ans.confidence})
    return res


class ContainerStillThere(Premise):
    """Verify the current target container is still near its expected xy when unoccluded."""

    name = "container_still_there"
    cost = 0
    stale_after = None

    def __init__(self, get_state):
        self._get_state = get_state

    def check(self, o, step):
        stage_name, target_xy = self._get_state()
        if stage_name != "approach" or o.p[2] < 0.14 or target_xy is None:
            return Check(UNKNOWN, "arm low or non-approach")
        blobs = detect_container_tops(o.depth, o.extrinsic)
        if not blobs:
            return Check(UNKNOWN, "no containers visible")
        dists = [float(np.linalg.norm(b["xy"] - target_xy)) for b in blobs]
        best = min(dists)
        if best <= 0.030:
            return Check(OK)
        if best <= 0.070:
            return Check(BROKEN, f"container shifted by {best:.3f}m", {"nearest": blobs[int(np.argmin(dists))]["xy"]})
        return Check(UNKNOWN, f"nearest container far ({best:.3f}m)")

    def resolve(self, window):
        if not window.frames:
            return None
        _, o = window.frames[-1]
        _, target_xy = self._get_state()
        if target_xy is None:
            return None
        blobs = detect_container_tops(o.depth, o.extrinsic)
        if not blobs:
            return None
        best_b = min(blobs, key=lambda b: float(np.linalg.norm(b["xy"] - target_xy)))
        if float(np.linalg.norm(best_b["xy"] - target_xy)) <= 0.075:
            return Resolution(True, best_b["xy"].copy(), "evidence:relocalize_depth")
        return None


def _lin_points(p0: np.ndarray, p1: np.ndarray, step_m: float = 0.010) -> list[np.ndarray]:
    dist = float(np.linalg.norm(p1 - p0))
    n = max(1, int(np.ceil(dist / step_m)))
    return [p0 + (p1 - p0) * (k / n) for k in range(1, n + 1)]


class VusField:
    """Multi-target task field for VideoUnmaskSwap."""

    def __init__(self, ctx, targets: list[tuple[str, np.ndarray]], all_xys: list[np.ndarray], track_info: dict):
        self.ctx = ctx
        self.log = ctx.log
        self.targets = [(c, np.asarray(xy, dtype=float).copy()) for c, xy in targets]
        self.all_xys = [np.asarray(xy, dtype=float).copy() for xy in all_xys]
        self.track_info = track_info

        self.t_idx = 0
        self.phase = "approach"  # approach | grasp | lift | putdown | hold_done
        self._changed = True
        self._pending_plan = None

        self._grasp_steps = 0
        self._hold_ok_streak = 0
        self._empty_streak = 0
        self._slip_streak = 0
        self._lift_ok_streak = 0
        self._retries = FailureCounter(reperceive_after=2, give_up_after=5, log=ctx.log)

        self.monitor = PremiseMonitor(
            [ContainerStillThere(lambda: (self.phase, self._cur_xy()))],
            step_limit=ctx.step_limit,
            reserve=120,
            quiet=5,
            quiet_max=20,
            max_rebuilds=0,
            on_resolved=self._on_resolved,
            log=ctx.log,
            trace=ctx.trace,
        )
        self._stage = self._build_stage()

    def _cur_color(self) -> str:
        return self.targets[min(self.t_idx, len(self.targets) - 1)][0]

    def _cur_xy(self) -> np.ndarray:
        return self.targets[min(self.t_idx, len(self.targets) - 1)][1]

    def _other_bumps(self) -> list[Bump]:
        cur = self._cur_xy()
        bumps = []
        for i, xy in enumerate(self.all_xys):
            if float(np.linalg.norm(xy - cur)) < 0.045:
                continue
            bumps.append(
                Bump(
                    name=f"other_{i}",
                    centre=np.array([xy[0], xy[1], 0.042], dtype=float),
                    half=np.array([0.052, 0.052, 0.085], dtype=float),
                    weight=1.0,
                )
            )
        return bumps

    def _relocalize_cur(self, o):
        """Snap current target xy to nearest live container top within 6 cm."""
        blobs = detect_container_tops(o.depth, o.extrinsic)
        if not blobs:
            return
        cur = self._cur_xy()
        best = min(blobs, key=lambda b: float(np.linalg.norm(b["xy"] - cur)))
        if float(np.linalg.norm(best["xy"] - cur)) <= 0.060:
            old_xy = cur.copy()
            new_xy = best["xy"].copy()
            self.targets[self.t_idx] = (self._cur_color(), new_xy)
            # Also update matching entry in all_xys
            for i, axy in enumerate(self.all_xys):
                if float(np.linalg.norm(axy - old_xy)) < 0.045:
                    self.all_xys[i] = new_xy.copy()
                    break

    def _build_stage(self) -> Stage:
        tx, ty = self._cur_xy()
        col = self._cur_color()
        prompt = f"watch the video carefully, then pick up the container hiding the {col} cube"
        bumps = self._other_bumps()
        tag = f"{self.phase}_{self.t_idx}_{col}"

        if self.phase == "approach":
            g = np.array([tx, ty, APPROACH_Z], dtype=float)
            return Stage(
                name=tag,
                goal=g,
                sigma=np.array([0.015, 0.015, 0.025]),
                workspace=Workspace(g, radius=0.012, z_max=APPROACH_Z + 0.02),
                bumps=bumps,
                prompt=prompt,
                gripper=1.0,
                transit_z=TRANSIT_Z,
            )
        if self.phase == "grasp":
            g = np.array([tx, ty, GRASP_Z], dtype=float)
            return Stage(
                name=tag,
                goal=g,
                sigma=np.array([0.015, 0.015, 0.025]),
                workspace=Workspace(g, radius=0.048, z_max=APPROACH_Z + 0.03, guard=0.35),
                bumps=bumps,
                prompt=prompt,
                gripper=1.0,
                transit_z=TRANSIT_Z,
            )
        if self.phase == "lift":
            g = np.array([tx, ty, LIFT_Z], dtype=float)
            return Stage(
                name=tag,
                goal=g,
                sigma=np.array([0.015, 0.015, 0.020]),
                workspace=Workspace(g, radius=0.010, z_max=LIFT_Z + 0.04),
                bumps=[],
                prompt=prompt,
                gripper=-1.0,
                transit_z=LIFT_Z,
            )
        if self.phase == "putdown":
            g = np.array([tx, ty, PUTDOWN_Z], dtype=float)
            return Stage(
                name=tag,
                goal=g,
                sigma=np.array([0.015, 0.015, 0.020]),
                workspace=Workspace(g, radius=0.010, z_max=PUTDOWN_Z + 0.02),
                bumps=[],
                prompt=prompt,
                gripper=-1.0,
                transit_z=LIFT_Z,
            )
        # hold_done
        g = np.array([tx, ty, LIFT_Z], dtype=float)
        return Stage(
            name=tag,
            goal=g,
            sigma=np.array([0.015, 0.015, 0.020]),
            workspace=Workspace(g, radius=0.010, z_max=LIFT_Z + 0.04),
            bumps=[],
            prompt=prompt,
            gripper=-1.0,
            transit_z=LIFT_Z,
        )

    def _set_phase(self, phase: str):
        self.phase = phase
        self._grasp_steps = 0
        self._hold_ok_streak = 0
        self._empty_streak = 0
        self._slip_streak = 0
        self._lift_ok_streak = 0
        self._stage = self._build_stage()
        self._changed = True

    def _on_resolved(self, name: str, r: Resolution):
        if name == "container_still_there" and r.decided and r.value is not None:
            new_xy = np.asarray(r.value, dtype=float)
            old_xy = self._cur_xy().copy()
            self.targets[self.t_idx] = (self._cur_color(), new_xy)
            for i, axy in enumerate(self.all_xys):
                if float(np.linalg.norm(axy - old_xy)) < 0.05:
                    self.all_xys[i] = new_xy.copy()
                    break
            self._stage = self._build_stage()
            self._changed = True

    # ---- runtime interface
    def stage(self) -> Stage:
        return self._stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def forced_plan(self, o):
        if self._pending_plan is not None:
            p, self._pending_plan = self._pending_plan, None
            return p
        return None

    def gripper(self, o, cmd: float) -> float:
        if self.phase in ("lift", "putdown", "hold_done"):
            return -1.0
        if self.phase == "approach":
            return 1.0
        return cmd

    def update(self, o) -> list[str]:
        ev = []
        self.monitor.update(o, o.step)
        tx, ty = self._cur_xy()
        dxy = float(np.linalg.norm(o.p[:2] - np.array([tx, ty])))
        holding = (o.cmd_gripper < 0) and (FINGER_HOLD_LO <= o.finger <= FINGER_HOLD_HI)

        if self.phase == "approach":
            if dxy < 0.022 and abs(o.p[2] - APPROACH_Z) < 0.032 and not self.monitor.hold:
                self._relocalize_cur(o)
                self._set_phase("grasp")
                ev.append(f"approach_{self.t_idx} done -> grasp")

        elif self.phase == "grasp":
            self._grasp_steps += 1
            if holding:
                self._hold_ok_streak += 1
                self._empty_streak = 0
            else:
                self._hold_ok_streak = 0
                if o.cmd_gripper < 0 and o.finger < FINGER_EMPTY:
                    self._empty_streak += 1
                else:
                    self._empty_streak = 0

            if self._hold_ok_streak >= 4:
                self._retries.success(f"t{self.t_idx}")
                self._set_phase("lift")
                ev.append(f"grasp_{self.t_idx} confirmed (f={o.finger:.3f}, z={o.p[2]:.3f}) -> lift")
            elif self._empty_streak >= 6:
                self._retries.fail(f"t{self.t_idx}", approach="policy_grasp", why="empty_close")
                # Open and lift back to approach height, then re-localize
                up = np.array([o.p[0], o.p[1], APPROACH_Z], dtype=float)
                pts = [o.p.copy()] * 4 + _lin_points(o.p, up, 0.012)
                self._pending_plan = {"name": "open and retreat after empty grasp", "points": pts, "grippers": [1.0] * len(pts)}
                self._set_phase("approach")
                ev.append(f"grasp_{self.t_idx} empty close -> retry approach")
            elif self._grasp_steps >= 45 and self._pending_plan is None:
                # Policy stalled without grasping: bounded contact fallback
                self._retries.fail(f"t{self.t_idx}", approach="policy_stall", why="timeout")
                g_top = np.array([tx, ty, APPROACH_Z], dtype=float)
                g_low = np.array([tx, ty, GRASP_Z], dtype=float)
                p1 = _lin_points(o.p, g_top, 0.012) if dxy > 0.018 else []
                start_down = g_top if p1 else o.p.copy()
                p2 = _lin_points(start_down, g_low, 0.008)
                p3 = [g_low.copy()] * 12
                pts = p1 + p2 + p3
                grips = [1.0] * (len(p1) + len(p2)) + [-1.0] * len(p3)
                self._pending_plan = {"name": "contact: grasp container", "points": pts, "grippers": grips}
                self._grasp_steps = 0
                ev.append(f"grasp_{self.t_idx} stalled -> contact fallback")

        elif self.phase == "lift":
            if holding:
                self._slip_streak = 0
                if o.p[2] >= 0.198:
                    self._lift_ok_streak += 1
            else:
                self._lift_ok_streak = 0
                if o.finger < FINGER_EMPTY or o.finger > 0.032:
                    self._slip_streak += 1

            if self._slip_streak >= 6:
                self._retries.fail(f"t{self.t_idx}", approach="lift_slip", why=f"f={o.finger:.3f}")
                up = np.array([tx, ty, APPROACH_Z], dtype=float)
                pts = [o.p.copy()] * 4 + _lin_points(o.p, up, 0.012)
                self._pending_plan = {"name": "open and retreat after slip", "points": pts, "grippers": [1.0] * len(pts)}
                self._set_phase("approach")
                ev.append(f"lift_{self.t_idx} slipped (f={o.finger:.3f}) -> retry approach")
            elif self._lift_ok_streak >= 14:
                if self.t_idx < len(self.targets) - 1:
                    self._set_phase("putdown")
                    ev.append(f"lift_{self.t_idx} complete (z={o.p[2]:.3f}) -> putdown")
                else:
                    self._set_phase("hold_done")
                    ev.append(f"lift_{self.t_idx} final complete (z={o.p[2]:.3f}) -> hold_done")

        elif self.phase == "putdown":
            if o.p[2] <= PUTDOWN_Z + 0.008:
                # Open gripper, pause briefly, lift straight up to safe transit height, then advance
                p_rel = np.array([tx, ty, PUTDOWN_Z], dtype=float)
                p_up = np.array([tx, ty, APPROACH_Z + 0.02], dtype=float)
                pts = [p_rel.copy()] * 8 + _lin_points(p_rel, p_up, 0.012)
                self._pending_plan = {"name": "release and retreat", "points": pts, "grippers": [1.0] * len(pts)}
                self.t_idx += 1
                self._set_phase("approach")
                ev.append(f"putdown_{self.t_idx - 1} done -> approach target {self.t_idx} ({self._cur_color()})")

        return ev

    def ledger(self) -> dict:
        return {
            "stage": self.stage().name,
            "t_idx": self.t_idx,
            "targets": [(c, np.round(xy, 4).tolist()) for c, xy in self.targets],
            "track_ok": self.track_info.get("ok"),
            "track_reasons": self.track_info.get("reasons"),
            "retries": self._retries.summary(),
            "premises": self.monitor.ledger(),
        }


def build_plus(ctx):
    """Build the VideoUnmaskSwap task field from conditioning video + reset observation."""
    target_colors = parse_target_colors(ctx.instruction)
    if not target_colors:
        raise RuntimeError(f"could not parse target colors from instruction: {ctx.instruction!r}")

    E = np.asarray(ctx.reset["extrinsic"], dtype=float)
    K = perception.K_DEFAULT
    track_info = track_video_containers(ctx.dump / "demo.npz", E, K, target_colors, log=ctx.log)

    color_to_xy = dict(track_info["color_to_xy"])
    if not track_info["ok"]:
        ctx.log(f"vus evidence check failed ({track_info['reasons']}); invoking frugal AnswerSheet fallback")
        color_to_xy = _vlm_fallback_targets(ctx, track_info, target_colors, K)

    targets = []
    for col in target_colors:
        if col not in color_to_xy:
            raise RuntimeError(f"missing target color {col!r} after tracking and fallback")
        targets.append((col, color_to_xy[col]))

    return VusField(ctx, targets, track_info["all_xys"], track_info)
