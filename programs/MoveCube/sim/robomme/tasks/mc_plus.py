"""MoveCube (mc) high-reliability Tier 3 (v4-high) task field for RoboMME.

MoveCube shows a conditioning video demonstrating one of three manners of moving the red cube
onto the purple target pad:
  1. `pick`:  grasp the 4 cm red cube directly (finger ~18 mm), lift (~15 cm), and place on target.
  2. `push`:  close the gripper fully (finger ~0 mm) and push the cube along the table to target.
  3. `stick`: grasp the 20 cm red stick at its -x handle end (finger ~9 mm), lift (~20 cm),
              align the stick perpendicular to the cube->target vector, and push the cube to target.

Design:
  - Geometry-first dual-view RGB-D perception (plus_geo + direct height-band fallback) for cube,
    stick, and target pad; never reads simulator ground truth.
  - Multi-signal conditioning-video manner classification (finger width, max z while closed,
    grasp proximity to cube vs stick, stick displacement) with proactive effort="high" VLM
    verification (AnswerSheet) whenever signals disagree or have low margin, or after repeated
    execution failures, with fast safe geometric fallback if the broker is unreachable.
  - Closed-loop execution with explicit yaw control via calibrated home_quat, non-target bumps,
    workspace-guarded pi0.5 grasping for `pick` with deterministic fallback, and closed-loop
    visual verification + corrective retries for all three manners.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from field import Bump, Stage, Workspace
from tasks import plus_geo
from tasks.answer_sheet import AnswerSheet, gripper_events
from tasks.plus_retry import FailureCounter
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="MoveCube",
    build_plus="tasks.mc_plus:build_plus",
    robot="gripper",
    skill=None,
    opts={"max_model_calls": 4, "vlm_effort": "high", "vlm_timeout": 90},
)

# --------------------------------------------------------------------------- quaternion & angle helpers
def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], dtype=float)


def yaw_quat(base_home_quat: np.ndarray, yaw_rad: float) -> np.ndarray:
    """Rotate top-down base_home_quat around world Z by yaw_rad."""
    qz = np.array([math.cos(0.5 * yaw_rad), 0.0, 0.0, math.sin(0.5 * yaw_rad)], dtype=float)
    q = _quat_mul(qz, np.asarray(base_home_quat, dtype=float))
    n = np.linalg.norm(q)
    return q / n if n > 1e-9 else np.asarray(base_home_quat, dtype=float)


def quat_angle_err(q0: np.ndarray, q1: np.ndarray) -> float:
    """Geodesic angle (radians) between two unit quaternions."""
    d = min(1.0, abs(float(np.dot(np.asarray(q0, dtype=float), np.asarray(q1, dtype=float)))))
    return 2.0 * math.acos(d)


def fold_half_pi(angle: float) -> float:
    """Fold an angle (radians) modulo pi into [-pi/2, +pi/2]."""
    a = (angle + math.pi) % (2.0 * math.pi) - math.pi
    if a > 0.5 * math.pi:
        a -= math.pi
    elif a < -0.5 * math.pi:
        a += math.pi
    return a


def _interp_points(start: np.ndarray, end: np.ndarray, max_step: float = 0.010, min_steps: int = 1,
                   max_steps: int = 16) -> np.ndarray:
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    dist = float(np.linalg.norm(end - start))
    n = int(np.clip(math.ceil(dist / max(max_step, 1e-4)), min_steps, max_steps))
    if dist <= 1e-5:
        return np.repeat(end[None], n, axis=0)
    # Move at most n * max_step toward end
    frac = min(1.0, (n * max_step) / dist)
    target = start + frac * (end - start)
    ts = np.linspace(1.0 / n, 1.0, n)[:, None]
    return start[None] + ts * (target - start)[None]


# --------------------------------------------------------------------------- perception
@dataclass
class SceneItems:
    cube: Optional[plus_geo.GeoObject] = None
    stick: Optional[plus_geo.GeoObject] = None
    target: Optional[plus_geo.GeoObject] = None
    cube_xy: Optional[np.ndarray] = None
    cube_yaw: float = 0.0
    stick_xy: Optional[np.ndarray] = None
    stick_yaw: float = 0.0
    target_xy: Optional[np.ndarray] = None
    scene: Optional[plus_geo.Scene] = None
    source: str = "plus_geo"


def _is_red(col: dict) -> bool:
    name = (col or {}).get("name", "")
    if name in ("red", "orange", "magenta"):
        return True
    rgb = (col or {}).get("rgb") or [0, 0, 0]
    return (rgb[0] > rgb[1] + 25) and (rgb[0] > rgb[2] + 25)


def _is_purple(col: dict) -> bool:
    name = (col or {}).get("name", "")
    if name in ("purple", "magenta", "blue"):
        return True
    rgb = (col or {}).get("rgb") or [0, 0, 0]
    return (rgb[2] > rgb[1] + 15) and (rgb[0] > rgb[1] + 10)


def _direct_height_fallback(fr: plus_geo.Frame, items: SceneItems) -> SceneItems:
    """Fallback detector using direct depth height bands + RGB if plus_geo missed an item."""
    if fr.depth is None or fr.extrinsic is None:
        return items
    world = plus_geo.backproject(fr.depth, fr.extrinsic, fr.K)
    fin = np.all(np.isfinite(world), axis=-1)
    inside = fin & (world[..., 0] > -0.42) & (world[..., 0] < 0.38) & (world[..., 1] > -0.42) & (world[..., 1] < 0.42)
    rmask = np.zeros(world.shape[:2], dtype=bool)
    if fr.q is not None and len(np.asarray(fr.q).ravel()) >= 7:
        rmask = plus_geo.robot_mask(world, np.asarray(fr.q).ravel()[:7], fr.eef, fr.finger, 0.015)
    valid = inside & ~rmask
    plane = items.scene.plane if (items.scene is not None and items.scene.plane_inliers > 0.15) else (0.0, 0.0, 0.0)
    h = world[..., 2] - (plane[0] * world[..., 0] + plane[1] * world[..., 1] + plane[2])
    rgb = np.asarray(fr.rgb, dtype=float) if fr.rgb is not None else None

    if items.cube_xy is None:
        # Cube top face is at h in [0.029, 0.055]
        cm = valid & (h > 0.029) & (h < 0.055)
        if rgb is not None:
            red_px = (rgb[..., 0] > rgb[..., 1] + 20) & (rgb[..., 0] > rgb[..., 2] + 20)
            if (cm & red_px).sum() >= 6:
                cm = cm & red_px
        if cm.sum() >= 6:
            pts = world[cm][:, :2]
            items.cube_xy = np.median(pts, axis=0)
            items.source += "+cube_hband"

    if items.stick_xy is None:
        # Stick is at h in [0.013, 0.026] and red
        sm = valid & (h > 0.013) & (h < 0.026)
        if rgb is not None:
            red_px = (rgb[..., 0] > rgb[..., 1] + 20) & (rgb[..., 0] > rgb[..., 2] + 20)
            if (sm & red_px).sum() >= 15:
                sm = sm & red_px
        if items.cube_xy is not None:
            d_cube = np.linalg.norm(world[..., :2] - items.cube_xy[None, None], axis=-1)
            sm = sm & (d_cube > 0.035)
        if sm.sum() >= 15:
            pts = world[sm][:, :2]
            cen = np.mean(pts, axis=0)
            cov = np.cov((pts - cen).T) + np.eye(2) * 1e-9
            _, evec = np.linalg.eigh(cov)
            major = evec[:, 1]
            items.stick_xy = cen
            items.stick_yaw = fold_half_pi(math.atan2(major[1], major[0]))
            items.source += "+stick_hband"

    if items.target_xy is None and rgb is not None:
        # Target pad is purple on the table (h in [-0.002, 0.014])
        tm = valid & (h > -0.002) & (h < 0.014) & (rgb[..., 2] > rgb[..., 1] + 15) & (rgb[..., 0] > rgb[..., 1] + 10)
        if tm.sum() >= 15:
            pts = world[tm][:, :2]
            items.target_xy = np.median(pts, axis=0)
            items.source += "+target_rgb"

    return items


def detect_items(fr: plus_geo.Frame, prefer_cube_near: Optional[np.ndarray] = None) -> SceneItems:
    """Detect cube, stick, and purple target pad from one Frame."""
    sc = plus_geo.detect(fr, h_min=0.005, level_gap=0.016)
    items = SceneItems(scene=sc)
    objs = list(sc.objects)

    # 1. Cube: top ~0.040 m (range 0.029..0.065), compact footprint (< 35 cm^2)
    cube_cands = [o for o in objs if 0.029 <= o.top <= 0.065 and o.area < 0.0040]
    if not cube_cands:
        cube_cands = [o for o in objs if 0.028 <= o.top <= 0.080]
    if cube_cands:
        red_cubes = [o for o in cube_cands if _is_red(o.colour)]
        pool = red_cubes or cube_cands
        if prefer_cube_near is not None and len(pool) > 1:
            cube = min(pool, key=lambda o: float(np.linalg.norm(np.asarray(o.xy) - prefer_cube_near)))
        else:
            cube = min(pool, key=lambda o: abs(o.top - 0.040) + 0.5 * abs(o.area - 0.0018) * 100.0)
        items.cube = cube
        items.cube_xy = np.asarray(cube.xy, dtype=float)
        items.cube_yaw = fold_half_pi(cube.yaw)

    # 2. Stick: top ~0.020 m (range 0.013..0.029), elongated (length > 0.10 or area > 0.0025)
    rem = [o for o in objs if o is not items.cube]
    stick_cands = [o for o in rem if 0.012 <= o.top <= 0.030 and (o.length > 0.10 or o.area > 0.0025)]
    if stick_cands:
        red_sticks = [o for o in stick_cands if _is_red(o.colour)]
        pool = red_sticks or stick_cands
        stick = max(pool, key=lambda o: o.length)
        items.stick = stick
        items.stick_xy = np.asarray(stick.xy, dtype=float)
        items.stick_yaw = fold_half_pi(stick.yaw)

    # 3. Target pad: top ~0.008 m (range 0.003..0.016), purple, area ~50 cm^2
    rem2 = [o for o in rem if o is not items.stick]
    tgt_cands = [o for o in rem2 if o.top <= 0.018 and o.area >= 0.0015]
    if tgt_cands:
        purple_tgts = [o for o in tgt_cands if _is_purple(o.colour)]
        pool = purple_tgts or tgt_cands
        tgt = max(pool, key=lambda o: o.area)
        items.target = tgt
        items.target_xy = np.asarray(tgt.xy, dtype=float)

    if items.cube_xy is None or items.stick_xy is None or items.target_xy is None:
        items = _direct_height_fallback(fr, items)
    return items


def detect_items_from_obs(o, prefer_cube_near: Optional[np.ndarray] = None) -> SceneItems:
    return detect_items(plus_geo.frame_from_obs(o, "front"), prefer_cube_near=prefer_cube_near)


def refine_stick_wrist(o, fallback_xy: np.ndarray, fallback_yaw: float) -> tuple[np.ndarray, float, bool]:
    """Refine stick center & yaw from wrist RGB-D when hovering above the stick."""
    if getattr(o, "wrist_depth", None) is None or getattr(o, "wrist_extrinsic", None) is None:
        return fallback_xy, fallback_yaw, False
    try:
        fr = plus_geo.frame_from_obs(o, "wrist")
        sc = plus_geo.detect(fr, h_min=0.006, level_gap=0.016)
        cands = [obj for obj in sc.objects if 0.012 <= obj.top <= 0.030 and obj.length > 0.08]
        if not cands:
            return fallback_xy, fallback_yaw, False
        best = min(cands, key=lambda obj: float(np.linalg.norm(np.asarray(obj.xy) - fallback_xy)))
        xy = np.asarray(best.xy, dtype=float)
        if np.linalg.norm(xy - fallback_xy) > 0.06:
            return fallback_xy, fallback_yaw, False
        yaw = fold_half_pi(best.yaw)
        return xy, yaw, True
    except Exception:          # noqa: BLE001
        return fallback_xy, fallback_yaw, False


# --------------------------------------------------------------------------- conditioning video manner classifier
def classify_manner(ctx, sheet: AnswerSheet) -> tuple[str, dict]:
    """Classify the demonstrated manner (`pick`, `push`, `stick`) from demo.npz + proactive VLM if low margin."""
    npz_path = ctx.dump / "demo.npz"
    info = {"signals": {}, "vlm_used": False, "vlm_reason": ""}
    if not npz_path.exists():
        return "pick", {"error": "no demo.npz"}

    data = np.load(npz_path)
    rgb = data["rgb"]
    depth = data["depth"]
    eef = data["eef"]
    gripper = data["gripper"]
    joints = data["joints"]
    n_vid = int(ctx.video_len) if ctx.video_len and ctx.video_len < len(rgb) else max(1, len(rgb) - 1)

    fingers = gripper[:n_vid, 0] if gripper.ndim == 2 else gripper[:n_vid]
    fin_f = np.isfinite(fingers)
    fin_z = np.isfinite(eef[:n_vid, 2])
    votes = {}

    # Signal 1: minimum finger width during conditioning video
    min_f = float(np.nanmin(fingers)) if fin_f.any() else float("nan")
    info["signals"]["min_finger"] = round(min_f, 4) if math.isfinite(min_f) else None
    margin_f = 0.0
    if math.isfinite(min_f):
        if min_f < 0.0045:
            votes["finger"] = "push"
            margin_f = 0.0045 - min_f
        elif min_f < 0.0135:
            votes["finger"] = "stick"
            margin_f = min(min_f - 0.0045, 0.0135 - min_f)
        else:
            votes["finger"] = "pick"
            margin_f = min_f - 0.0135
    info["signals"]["finger_margin"] = round(margin_f, 4)

    # Signal 2: max TCP height while gripper is closed (< 0.032)
    closed_idx = np.where(fin_f & (fingers < 0.032))[0]
    max_z_closed = float(np.nanmax(eef[closed_idx, 2])) if (len(closed_idx) > 0 and fin_z[closed_idx].any()) else float("nan")
    info["signals"]["max_z_closed"] = round(max_z_closed, 4) if math.isfinite(max_z_closed) else None
    if math.isfinite(max_z_closed):
        if max_z_closed < 0.060:
            votes["z_closed"] = "push"
        elif max_z_closed < 0.175:
            votes["z_closed"] = "pick"
        else:
            votes["z_closed"] = "stick"

    # Signal 3 & 4: detect objects at demo[0] and demo[n_vid-1]
    ext = np.asarray(ctx.reset["extrinsic"], dtype=float)
    K = ctx.reset.get("intrinsics")
    fr0 = plus_geo.Frame(
        rgb=rgb[0], depth=depth[0], extrinsic=ext, K=K,
        q=joints[0] if np.all(np.isfinite(joints[0])) else None,
        eef=eef[0] if np.all(np.isfinite(eef[0])) else None,
        finger=float(fingers[0]) if fin_f[0] else 0.04, cam="front", step=0,
    )
    d0 = detect_items(fr0)
    fr_end = plus_geo.Frame(
        rgb=rgb[n_vid - 1], depth=depth[n_vid - 1], extrinsic=ext, K=K,
        q=joints[n_vid - 1] if np.all(np.isfinite(joints[n_vid - 1])) else None,
        eef=eef[n_vid - 1] if np.all(np.isfinite(eef[n_vid - 1])) else None,
        finger=float(fingers[n_vid - 1]) if fin_f[n_vid - 1] else 0.04, cam="front", step=n_vid - 1,
    )
    d_end = detect_items(fr_end)

    if len(closed_idx) > 0 and np.all(np.isfinite(eef[closed_idx[0], :2])):
        fc_xy = eef[closed_idx[0], :2]
        dc = float(np.linalg.norm(fc_xy - d0.cube_xy)) if d0.cube_xy is not None else 9.0
        ds = float(np.linalg.norm(fc_xy - d0.stick_xy)) if d0.stick_xy is not None else 9.0
        info["signals"]["d_cube_at_close"] = round(dc, 4)
        info["signals"]["d_stick_at_close"] = round(ds, 4)
        if math.isfinite(max_z_closed) and max_z_closed < 0.060:
            votes["grasp_loc"] = "push"
        elif dc < 0.030 and dc < ds:
            votes["grasp_loc"] = "pick"
        elif ds < 0.095 and ds < dc:
            votes["grasp_loc"] = "stick"

    if d0.stick_xy is not None:
        if d_end.stick_xy is None:
            # Stick was moved/occluded or shifted off its initial spot
            stick_disp = 0.10
        else:
            stick_disp = float(np.linalg.norm(d_end.stick_xy - d0.stick_xy))
        info["signals"]["stick_disp"] = round(stick_disp, 4)
        if stick_disp > 0.035:
            votes["stick_disp"] = "stick"

    info["votes"] = votes
    # Tally votes (primary kinematic signals: finger, z_closed, grasp_loc; stick_disp is secondary)
    primary_votes = {k: v for k, v in votes.items() if k in ("finger", "z_closed", "grasp_loc")}
    counts = {"pick": 0, "push": 0, "stick": 0}
    for k, v in votes.items():
        w = 2 if k in ("finger", "z_closed", "grasp_loc") else 1
        counts[v] = counts.get(v, 0) + w
    best_manner = max(counts, key=lambda k: (counts[k], 1 if votes.get("finger") == k else 0))
    uniq_primary = set(primary_votes.values())
    low_margin = (len(uniq_primary) != 1) or (len(primary_votes) < 2) or (margin_f < 0.0020)
    info["initial_guess"] = best_manner
    info["low_margin"] = low_margin

    # Proactive effort="high" VLM verification if signals disagree or have low margin
    if low_margin:
        cands = [
            {"id": 1, "bbox": [4, 4, 24, 24], "manner": "pick (grasp cube, lift into air, place on purple target)"},
            {"id": 2, "bbox": [28, 4, 48, 24], "manner": "push (close gripper directly and push cube along table)"},
            {"id": 3, "bbox": [52, 4, 72, 24], "manner": "stick (grasp red stick/rod and use it to push cube)"},
        ]
        ev = gripper_events(fingers) if fin_f.any() else []
        t_mid = closed_idx[len(closed_idx) // 2] if len(closed_idx) > 0 else n_vid // 2
        t_grasp = ev[0][0] if ev else max(0, n_vid // 3)
        keys = [
            ("demo start", rgb[0]),
            (f"demo grasp/contact t={t_grasp}", rgb[min(t_grasp, n_vid - 1)]),
            (f"demo mid-action t={t_mid}", rgb[min(t_mid, n_vid - 1)]),
            ("demo end", rgb[n_vid - 1]),
        ]
        hint_map = {"pick": 1, "push": 2, "stick": 3}
        q = ("Watch the conditioning video key frames. How did the robot move the red cube to the purple target? "
             "Answer [1] for pick-and-place cube directly, [2] for push cube directly with closed gripper, "
             "or [3] for grasp the red stick and push the cube with the stick.")
        ans = sheet.ask(q, cands, rgb[n_vid - 1], keys=keys, hint=f"{hint_map[best_manner]} ({best_manner})",
                        n_answers=1, mark_keys=False, blends=False, crops=0, tag="manner_verify")
        info["vlm_used"] = True
        info["vlm_reason"] = ans.reason
        if ans.ok and ans.ids:
            id_map = {1: "pick", 2: "push", 3: "stick"}
            best_manner = id_map.get(ans.ids[0], best_manner)
            info["vlm_override"] = best_manner

    return best_manner, info


# --------------------------------------------------------------------------- task field
class MoveCubeField:
    """Closed-loop task field for MoveCube supporting pick, push, and stick manners."""

    def __init__(self, ctx, manner: str, manner_info: dict, items: SceneItems, sheet: AnswerSheet):
        self.ctx = ctx
        self.log = ctx.log
        self.manner = manner
        self.manner_info = manner_info
        self.sheet = sheet
        self.ep = ctx.episode
        self.base_home_quat = self.ep.home_quat.copy()

        self.cube_xy = items.cube_xy.copy() if items.cube_xy is not None else np.array([0.0, 0.0])
        self.cube_yaw = items.cube_yaw
        self.stick_xy = items.stick_xy.copy() if items.stick_xy is not None else np.array([-0.05, 0.20])
        self.stick_yaw = items.stick_yaw
        self.target_xy = items.target_xy.copy() if items.target_xy is not None else np.array([0.0, 0.0])

        self.counter = FailureCounter(reperceive_after=2, give_up_after=6, log=ctx.log)
        self.events = []
        self._changed = True
        self.sub = "init"
        self.sub_steps = 0
        self.hold_steps = 0
        self.retry_idx = 0
        self.desired_yaw = 0.0
        self.push_start = np.zeros(2)
        self.push_end = np.zeros(2)
        self.grasp_xy = np.zeros(2)
        self.wrist_refined = False
        self.pick_use_primitive = False

        self._init_manner()

    def _set_yaw(self, yaw_rad: float):
        self.desired_yaw = float(yaw_rad)
        self.ep.home_quat = yaw_quat(self.base_home_quat, self.desired_yaw)
        self.ep.restore_orientation = True

    def _yaw_err(self, o) -> float:
        q_now = self.ep.kin.fk_pose(o.q)[1]
        return quat_angle_err(q_now, self.ep.home_quat)

    def _goto(self, sub: str, msg: str = ""):
        self.sub = sub
        self.sub_steps = 0
        self.hold_steps = 0
        self._changed = True
        if msg:
            self.events.append(msg)

    def _init_manner(self):
        if self.manner == "pick":
            self._set_yaw(0.0)
            self._goto("pick_approach", f"start pick cube={np.round(self.cube_xy, 3)} target={np.round(self.target_xy, 3)}")
        elif self.manner == "push":
            self._plan_direct_push()
            self._goto("push_align", f"start push cube={np.round(self.cube_xy, 3)} target={np.round(self.target_xy, 3)}")
        else:
            self._plan_stick_grasp()
            self._goto("stick_transit", f"start stick stick={np.round(self.stick_xy, 3)} yaw={math.degrees(self.stick_yaw):.1f}")

    # ---- planning helpers
    def _plan_direct_push(self):
        d = self.target_xy - self.cube_xy
        dist = float(np.linalg.norm(d))
        u = d / max(dist, 1e-6)
        ct_ang = math.atan2(u[1], u[0])
        pyaw = fold_half_pi(ct_ang)
        self._set_yaw(pyaw)
        behind = 0.068 if self.retry_idx == 0 else 0.060
        stop_short = 0.018 if dist > 0.05 else 0.014
        self.push_start = self.cube_xy - behind * u
        self.push_end = self.target_xy - stop_short * u

    def _plan_stick_grasp(self):
        axis = np.array([math.cos(self.stick_yaw), math.sin(self.stick_yaw)])
        if axis[0] < 0:
            axis = -axis
        # Small retry offset along the stick if a previous grasp failed
        along_off = [0.057, 0.048, 0.064, 0.040, 0.057][min(self.retry_idx, 4)]
        self.grasp_xy = self.stick_xy - along_off * axis
        self._set_yaw(self.stick_yaw)
        self.wrist_refined = False

    def _plan_stick_push(self):
        d = self.target_xy - self.cube_xy
        dist = float(np.linalg.norm(d))
        u = d / max(dist, 1e-6)
        ct_ang = math.atan2(u[1], u[0])
        # Choose eyaw perpendicular to u in [-pi/2, +pi/2]
        cand1 = fold_half_pi(ct_ang - 0.5 * math.pi)
        # Check whether +sdir keeps TCP in comfortable workspace
        sdir1 = np.array([math.cos(cand1), math.sin(cand1)])
        along_stick = 0.105
        behind_cube = 0.095 if dist > 0.06 else 0.075
        behind_tgt = 0.028 if dist > 0.05 else 0.022
        p0 = self.cube_xy - along_stick * sdir1 - behind_cube * u
        p1 = self.target_xy - along_stick * sdir1 - behind_tgt * u
        # Verify reachability (Panda base is at (-0.615, 0, 0), safe reach radius ~0.78 m, x in [-0.38, 0.32])
        def _ok(pt):
            return (-0.36 <= pt[0] <= 0.30) and (-0.38 <= pt[1] <= 0.38) and (math.hypot(pt[0] + 0.615, pt[1]) < 0.80)
        if not (_ok(p0) and _ok(p1)):
            # Try slightly shorter along_stick (0.085) or shifted behind_cube
            for a_try in (0.085, 0.120, 0.075):
                q0 = self.cube_xy - a_try * sdir1 - behind_cube * u
                q1 = self.target_xy - a_try * sdir1 - behind_tgt * u
                if _ok(q0) and _ok(q1):
                    p0, p1 = q0, q1
                    break
        self._set_yaw(cand1)
        self.push_start = p0
        self.push_end = p1

    def _reperceive(self, o, verify_target_name: Optional[str] = None):
        items = detect_items_from_obs(o, prefer_cube_near=self.cube_xy)
        if items.cube_xy is not None:
            self.cube_xy = items.cube_xy.copy()
            self.cube_yaw = items.cube_yaw
        if items.stick_xy is not None:
            self.stick_xy = items.stick_xy.copy()
            self.stick_yaw = items.stick_yaw
        # Proactive effort="high" VLM verification on repeated failures
        if verify_target_name and items.scene and items.scene.objects and self.counter.needs_verify(verify_target_name):
            cands = items.scene.objects
            hint_obj = items.cube if verify_target_name == "cube" else items.stick
            hint_id = hint_obj.id if hint_obj is not None else None
            what = "the 4 cm tall red cube to move" if verify_target_name == "cube" else "the long 20 cm red stick/rod"
            ans = self.sheet.ask(f"Which numbered candidate is {what}?", cands, o.rgb,
                                 hint=f"geometry says {hint_id}" if hint_id else None, n_answers=1,
                                 blends=False, crops=0, tag=f"reperceive_{verify_target_name}")
            if ans.ok and ans.ids:
                chosen = items.scene.by_id(ans.ids[0])
                if chosen is not None:
                    if verify_target_name == "cube":
                        self.cube_xy = np.asarray(chosen.xy, dtype=float)
                        self.cube_yaw = fold_half_pi(chosen.yaw)
                    else:
                        self.stick_xy = np.asarray(chosen.xy, dtype=float)
                        self.stick_yaw = fold_half_pi(chosen.yaw)
        return items

    # ---- Stage geometry (for pi0.5 + runtime reporting)
    def stage(self) -> Stage:
        bumps = []
        if self.manner in ("pick", "push") and self.stick_xy is not None:
            bumps.append(Bump("stick", np.array([self.stick_xy[0], self.stick_xy[1], 0.015]),
                              np.array([0.11, 0.04, 0.04])))
        if self.manner == "pick":
            if self.sub == "pick_approach":
                g = np.array([self.cube_xy[0], self.cube_xy[1], 0.14])
                return Stage("pick_approach", g, [0.02, 0.02, 0.03],
                             Workspace(g, 0.045, 0.16), bumps,
                             prompt="pick up the red cube", gripper=1.0, transit_z=0.18)
            g = np.array([self.target_xy[0], self.target_xy[1], 0.15])
            return Stage(self.sub, g, [0.02, 0.02, 0.03], Workspace(g, 0.04, 0.18), bumps,
                         prompt="place the red cube on the purple target", gripper=-1.0, transit_z=0.18)
        if self.manner == "push":
            g = np.array([self.target_xy[0], self.target_xy[1], 0.02])
            return Stage(self.sub, g, [0.02, 0.02, 0.02], Workspace(g, 0.03, 0.08), bumps,
                         prompt="push the red cube to the purple target", gripper=-1.0, transit_z=0.16)
        g = np.array([self.stick_xy[0], self.stick_xy[1], 0.18])
        return Stage(self.sub, g, [0.02, 0.02, 0.03], Workspace(g, 0.03, 0.22), [],
                     prompt="use the red stick to push the red cube to the purple target", gripper=-1.0, transit_z=0.20)

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    # ---- Forced primitives (closed-loop motion plans)
    def forced_plan(self, o):
        p = np.asarray(o.p, dtype=float)
        # ---------- PICK ----------
        if self.manner == "pick":
            if self.sub == "pick_approach":
                if not self.pick_use_primitive:
                    return None  # Let pi0.5 + Stage/Workspace handle contact grasping first!
                # Deterministic fallback grasp if pi0.5 timed out
                above = np.array([self.cube_xy[0], self.cube_xy[1], 0.12])
                if np.linalg.norm(p[:2] - above[:2]) > 0.012 or p[2] < 0.09:
                    pts = _interp_points(p, above, max_step=0.012, max_steps=16)
                    return {"name": "pick_align_fallback", "points": pts, "grippers": [1.0] * len(pts)}
                self._goto("pick_descend", "pick fallback aligned, descending")
                return self.forced_plan(o)
            if self.sub == "pick_descend":
                goal = np.array([self.cube_xy[0], self.cube_xy[1], 0.018])
                pts = _interp_points(p, goal, max_step=0.009, max_steps=12)
                return {"name": "pick_descend_contact", "points": pts, "grippers": [1.0] * len(pts)}
            if self.sub == "pick_close":
                pts = np.repeat(np.array([[self.cube_xy[0], self.cube_xy[1], 0.018]]), 10, axis=0)
                return {"name": "pick_closes the gripper", "points": pts, "grippers": [-1.0] * len(pts)}
            if self.sub == "pick_lift":
                goal = np.array([p[0], p[1], 0.15])
                pts = _interp_points(p, goal, max_step=0.010, max_steps=14)
                return {"name": "pick_lift", "points": pts, "grippers": [-1.0] * len(pts)}
            if self.sub == "pick_transit":
                goal = np.array([self.target_xy[0], self.target_xy[1], 0.15])
                pts = _interp_points(p, goal, max_step=0.012, max_steps=16)
                return {"name": "pick_transit", "points": pts, "grippers": [-1.0] * len(pts)}
            if self.sub == "pick_lower":
                goal = np.array([self.target_xy[0], self.target_xy[1], 0.022])
                pts = _interp_points(p, goal, max_step=0.010, max_steps=14)
                return {"name": "pick_lower", "points": pts, "grippers": [-1.0] * len(pts)}
            if self.sub == "pick_release":
                pts = np.repeat(np.array([[self.target_xy[0], self.target_xy[1], 0.022]]), 8, axis=0)
                return {"name": "pick_release", "points": pts, "grippers": [1.0] * len(pts)}
            if self.sub == "pick_retreat":
                goal = np.array([self.target_xy[0], self.target_xy[1], 0.15])
                pts = _interp_points(p, goal, max_step=0.012, max_steps=14)
                return {"name": "pick_retreat", "points": pts, "grippers": [1.0] * len(pts)}
            if self.sub == "done":
                pts = np.repeat(p[None], 8, axis=0)
                return {"name": "hold_done", "points": pts, "grippers": [1.0] * len(pts)}

        # ---------- PUSH (direct closed gripper) ----------
        if self.manner == "push":
            if self.sub == "push_lift":
                goal = np.array([p[0], p[1], 0.14])
                pts = _interp_points(p, goal, max_step=0.012, max_steps=14)
                return {"name": "push_lift", "points": pts, "grippers": [-1.0] * len(pts)}
            if self.sub == "push_align":
                goal = np.array([self.push_start[0], self.push_start[1], 0.12])
                # Close gripper while transiting above push_start
                pts = _interp_points(p, goal, max_step=0.014, min_steps=4, max_steps=16)
                return {"name": "push_align", "points": pts, "grippers": [-1.0] * len(pts)}
            if self.sub == "push_descend":
                goal = np.array([self.push_start[0], self.push_start[1], 0.020])
                pts = _interp_points(p, goal, max_step=0.010, max_steps=12)
                return {"name": "push_descend_contact", "points": pts, "grippers": [-1.0] * len(pts)}
            if self.sub == "push_sweep":
                goal = np.array([self.push_end[0], self.push_end[1], 0.020])
                pts = _interp_points(p, goal, max_step=0.008, max_steps=16)
                return {"name": "push_sweep_contact", "points": pts, "grippers": [-1.0] * len(pts)}
            if self.sub == "push_open":
                pts = np.repeat(p[None], 8, axis=0)
                return {"name": "push_open", "points": pts, "grippers": [1.0] * len(pts)}
            if self.sub == "done":
                pts = np.repeat(p[None], 8, axis=0)
                return {"name": "hold_done", "points": pts, "grippers": [1.0] * len(pts)}

        # ---------- STICK ----------
        if self.manner == "stick":
            if self.sub == "stick_transit":
                goal = np.array([self.grasp_xy[0], self.grasp_xy[1], 0.18])
                pts = _interp_points(p, goal, max_step=0.014, min_steps=4, max_steps=16)
                return {"name": "stick_transit", "points": pts, "grippers": [1.0] * len(pts)}
            if self.sub == "stick_descend":
                goal = np.array([self.grasp_xy[0], self.grasp_xy[1], 0.010])
                pts = _interp_points(p, goal, max_step=0.010, max_steps=14)
                return {"name": "stick_descend_contact", "points": pts, "grippers": [1.0] * len(pts)}
            if self.sub == "stick_close":
                pts = np.repeat(np.array([[self.grasp_xy[0], self.grasp_xy[1], 0.010]]), 12, axis=0)
                return {"name": "stick_closes the gripper", "points": pts, "grippers": [-1.0] * len(pts)}
            if self.sub == "stick_lift":
                goal = np.array([p[0], p[1], 0.20])
                pts = _interp_points(p, goal, max_step=0.012, max_steps=16)
                return {"name": "stick_lift", "points": pts, "grippers": [-1.0] * len(pts)}
            if self.sub == "stick_align":
                goal = np.array([self.push_start[0], self.push_start[1], 0.20])
                pts = _interp_points(p, goal, max_step=0.014, min_steps=6, max_steps=16)
                return {"name": "stick_align", "points": pts, "grippers": [-1.0] * len(pts)}
            if self.sub == "stick_lower":
                goal = np.array([self.push_start[0], self.push_start[1], 0.020])
                pts = _interp_points(p, goal, max_step=0.010, max_steps=16)
                return {"name": "stick_lower_contact", "points": pts, "grippers": [-1.0] * len(pts)}
            if self.sub == "stick_sweep":
                goal = np.array([self.push_end[0], self.push_end[1], 0.020])
                pts = _interp_points(p, goal, max_step=0.008, max_steps=16)
                return {"name": "stick_sweep_contact", "points": pts, "grippers": [-1.0] * len(pts)}
            if self.sub == "stick_open":
                pts = np.repeat(p[None], 8, axis=0)
                return {"name": "stick_open", "points": pts, "grippers": [1.0] * len(pts)}
            if self.sub == "stick_reposition_lift":
                goal = np.array([p[0], p[1], 0.18])
                pts = _interp_points(p, goal, max_step=0.012, max_steps=14)
                return {"name": "stick_reposition_lift", "points": pts, "grippers": [-1.0] * len(pts)}
            if self.sub == "done":
                pts = np.repeat(p[None], 8, axis=0)
                return {"name": "hold_done", "points": pts, "grippers": [1.0] * len(pts)}

        return None

    # ---- Step update / state transitions
    def update(self, o) -> list[str]:
        self.sub_steps += 1
        ev = []
        p = np.asarray(o.p, dtype=float)
        f = float(o.finger)

        # ---------- PICK ----------
        if self.manner == "pick":
            if self.sub == "pick_approach":
                if not self.pick_use_primitive:
                    # Check if pi0.5 grasped and lifted the cube
                    if p[2] > 0.075 and 0.010 < f < 0.032:
                        self._goto("pick_transit", f"pi0.5 grasped cube (f={f:.3f}, z={p[2]:.3f})")
                    elif self.sub_steps >= 90:
                        self.pick_use_primitive = True
                        self._reperceive(o, "cube")
                        self._set_yaw(self.cube_yaw)
                        self._goto("pick_approach", "pi0.5 grasp timeout -> primitive fallback")
            elif self.sub == "pick_descend":
                if p[2] <= 0.023 or self.sub_steps >= 24:
                    self._goto("pick_close", "descended to cube")
            elif self.sub == "pick_close":
                if self.sub_steps >= 10:
                    self._goto("pick_lift", f"closed on cube f={f:.3f}")
            elif self.sub == "pick_lift":
                if p[2] >= 0.135 or self.sub_steps >= 25:
                    if 0.010 < f < 0.032:
                        self.counter.success("cube")
                        self._goto("pick_transit", f"lifted cube f={f:.3f}")
                    else:
                        self.counter.fail("cube", f"pick_{self.retry_idx}", f"missed grasp f={f:.3f}")
                        self.retry_idx += 1
                        self._reperceive(o, "cube")
                        self._set_yaw(self.cube_yaw)
                        self.pick_use_primitive = True
                        self._goto("pick_approach", f"retrying pick #{self.retry_idx}")
            elif self.sub == "pick_transit":
                # Check dropped cube mid-transit
                if f < 0.008 or f > 0.034:
                    self.counter.fail("cube", f"drop_{self.retry_idx}", f"dropped in transit f={f:.3f}")
                    self.retry_idx += 1
                    self._reperceive(o, "cube")
                    self.pick_use_primitive = True
                    self._goto("pick_approach", "cube dropped in transit, re-picking")
                elif np.linalg.norm(p[:2] - self.target_xy) < 0.012 or self.sub_steps >= 55:
                    self._goto("pick_lower", "above target, lowering")
            elif self.sub == "pick_lower":
                if p[2] <= 0.027 or self.sub_steps >= 25:
                    self._goto("pick_release", "lowered to target, releasing")
            elif self.sub == "pick_release":
                if f >= 0.035 or self.sub_steps >= 10:
                    self._goto("pick_retreat", "released cube")
            elif self.sub == "pick_retreat":
                if p[2] >= 0.140 or self.sub_steps >= 22:
                    items = self._reperceive(o)
                    d_err = float(np.linalg.norm(self.cube_xy - self.target_xy)) if items.cube_xy is not None else 0.0
                    if d_err > 0.028 and self.retry_idx < 4:
                        self.retry_idx += 1
                        self.pick_use_primitive = True
                        self._set_yaw(self.cube_yaw)
                        self._goto("pick_approach", f"cube off target ({d_err:.3f}m), retrying")
                    else:
                        self._goto("done", f"pick done (err={d_err:.3f}m)")

        # ---------- PUSH ----------
        elif self.manner == "push":
            if self.sub == "push_lift":
                if p[2] >= 0.125 or self.sub_steps >= 22:
                    self._reperceive(o, "cube")
                    d_err = float(np.linalg.norm(self.cube_xy - self.target_xy))
                    if d_err <= 0.018:
                        self._goto("push_open", f"cube on target ({d_err:.3f}m)")
                    else:
                        self._plan_direct_push()
                        self._goto("push_align", f"corrective push #{self.retry_idx} err={d_err:.3f}m")
            elif self.sub == "push_align":
                xy_err = float(np.linalg.norm(p[:2] - self.push_start))
                y_err = self._yaw_err(o)
                if (xy_err < 0.012 and y_err < math.radians(5.0) and f < 0.008) or self.sub_steps >= 75:
                    self._goto("push_descend", f"push aligned (xy={xy_err:.3f}, yaw={math.degrees(y_err):.1f}deg)")
            elif self.sub == "push_descend":
                if p[2] <= 0.024 or self.sub_steps >= 24:
                    self._goto("push_sweep", "push descended, sweeping")
            elif self.sub == "push_sweep":
                xy_err = float(np.linalg.norm(p[:2] - self.push_end))
                if xy_err < 0.010 or self.sub_steps >= 60:
                    self._goto("push_open", f"push sweep done (xy_err={xy_err:.3f})")
            elif self.sub == "push_open":
                if self.sub_steps >= 10:
                    items = self._reperceive(o)
                    d_err = float(np.linalg.norm(self.cube_xy - self.target_xy)) if items.cube_xy is not None else 0.0
                    if d_err > 0.020 and self.retry_idx < 4:
                        self.counter.fail("cube", f"push_{self.retry_idx}", f"cube err={d_err:.3f}m")
                        self.retry_idx += 1
                        self._goto("push_lift", f"push incomplete (err={d_err:.3f}m), lifting for retry")
                    else:
                        self._goto("done", f"push done (err={d_err:.3f}m)")

        # ---------- STICK ----------
        elif self.manner == "stick":
            if self.sub == "stick_transit":
                xy_err = float(np.linalg.norm(p[:2] - self.grasp_xy))
                y_err = self._yaw_err(o)
                # Wrist refinement once close overhead
                if not self.wrist_refined and xy_err < 0.025 and p[2] < 0.22:
                    w_xy, w_yaw, ok = refine_stick_wrist(o, self.stick_xy, self.stick_yaw)
                    self.wrist_refined = True
                    if ok:
                        self.stick_xy, self.stick_yaw = w_xy, w_yaw
                        self._plan_stick_grasp()
                        self.wrist_refined = True
                        ev.append(f"wrist refined stick={np.round(w_xy, 3)} yaw={math.degrees(w_yaw):.1f}")
                if (xy_err < 0.010 and y_err < math.radians(4.5)) or self.sub_steps >= 70:
                    self._goto("stick_descend", f"stick aligned (xy={xy_err:.3f}, yaw={math.degrees(y_err):.1f}deg)")
            elif self.sub == "stick_descend":
                if p[2] <= 0.015 or self.sub_steps >= 28:
                    self._goto("stick_close", "descended to stick")
            elif self.sub == "stick_close":
                if self.sub_steps >= 12:
                    self._goto("stick_lift", f"closed on stick f={f:.3f}")
            elif self.sub == "stick_lift":
                if p[2] >= 0.185 or self.sub_steps >= 28:
                    if 0.004 < f < 0.018:
                        self.counter.success("stick")
                        self._reperceive(o)
                        self._plan_stick_push()
                        self._goto("stick_align", f"lifted stick f={f:.3f}, aligning push")
                    else:
                        self.counter.fail("stick", f"grasp_{self.retry_idx}", f"missed stick f={f:.3f}")
                        self.retry_idx += 1
                        self._reperceive(o, "stick")
                        self._plan_stick_grasp()
                        self._goto("stick_transit", f"stick grasp retry #{self.retry_idx}")
            elif self.sub == "stick_align":
                if f < 0.003 or f > 0.022:
                    self.counter.fail("stick", f"drop_{self.retry_idx}", f"dropped stick f={f:.3f}")
                    self.retry_idx += 1
                    self._reperceive(o, "stick")
                    self._plan_stick_grasp()
                    self._goto("stick_transit", "dropped stick in transit, re-grasping")
                else:
                    xy_err = float(np.linalg.norm(p[:2] - self.push_start))
                    y_err = self._yaw_err(o)
                    if (xy_err < 0.012 and y_err < math.radians(4.5)) or self.sub_steps >= 85:
                        self._goto("stick_lower", f"stick push aligned (xy={xy_err:.3f}, yaw={math.degrees(y_err):.1f}deg)")
            elif self.sub == "stick_lower":
                if p[2] <= 0.024 or self.sub_steps >= 28:
                    self._goto("stick_sweep", "stick lowered, sweeping")
            elif self.sub == "stick_sweep":
                xy_err = float(np.linalg.norm(p[:2] - self.push_end))
                if xy_err < 0.010 or self.sub_steps >= 65:
                    # Check cube position BEFORE releasing the stick!
                    items = self._reperceive(o)
                    d_err = float(np.linalg.norm(self.cube_xy - self.target_xy)) if items.cube_xy is not None else 0.0
                    if d_err > 0.022 and self.retry_idx < 4 and (0.004 < f < 0.020):
                        self.counter.fail("cube", f"stick_push_{self.retry_idx}", f"cube err={d_err:.3f}m")
                        self.retry_idx += 1
                        self._goto("stick_reposition_lift", f"cube err={d_err:.3f}m, lifting stick for corrective push")
                    else:
                        self._goto("stick_open", f"stick sweep done (err={d_err:.3f}m), opening")
            elif self.sub == "stick_reposition_lift":
                if p[2] >= 0.165 or self.sub_steps >= 24:
                    if 0.004 < f < 0.020:
                        self._reperceive(o, "cube")
                        self._plan_stick_push()
                        self._goto("stick_align", f"re-aligned stick push #{self.retry_idx}")
                    else:
                        self._reperceive(o, "stick")
                        self._plan_stick_grasp()
                        self._goto("stick_transit", "lost stick on lift, re-grasping")
            elif self.sub == "stick_open":
                if self.sub_steps >= 10:
                    items = self._reperceive(o)
                    d_err = float(np.linalg.norm(self.cube_xy - self.target_xy)) if items.cube_xy is not None else 0.0
                    if d_err > 0.024 and self.retry_idx < 4:
                        self.retry_idx += 1
                        self._plan_stick_grasp()
                        self._goto("stick_transit", f"cube still off target ({d_err:.3f}m), re-grasping stick")
                    else:
                        self._goto("done", f"stick done (err={d_err:.3f}m)")

        if self.events:
            ev.extend(self.events)
            self.events.clear()
        return ev

    def ledger(self) -> dict:
        return {
            "manner": self.manner,
            "manner_info": self.manner_info,
            "stage": self.sub,
            "retries": self.retry_idx,
            "failure_counter": self.counter.summary(),
            "vlm_stats": self.sheet.stats(),
            "cube_xy": np.round(self.cube_xy, 4).tolist(),
            "stick_xy": np.round(self.stick_xy, 4).tolist(),
            "target_xy": np.round(self.target_xy, 4).tolist(),
        }


def build_plus(ctx) -> MoveCubeField:
    sheet = AnswerSheet(
        effort=str(ctx.opts.get("vlm_effort", "high")),
        max_calls=int(ctx.opts.get("max_model_calls", 4)),
        timeout=int(ctx.opts.get("vlm_timeout", 90)),
        cache_dir=ctx.out / "vlm_cache",
        log=ctx.log,
    )
    manner, manner_info = classify_manner(ctx, sheet)
    ctx.log(f"MoveCube manner={manner} info={manner_info}")

    fr = plus_geo.frame_from_obs(ctx.episode.obs, "front")
    items = detect_items(fr)
    ctx.log(f"MoveCube reset items: cube={items.cube_xy} stick={items.stick_xy} (yaw={math.degrees(items.stick_yaw):.1f}) "
            f"target={items.target_xy} src={items.source}")

    # Proactive effort="high" VLM disambiguation if any critical item is missing at reset
    if (items.cube_xy is None or (manner == "stick" and items.stick_xy is None)) and items.scene and items.scene.objects:
        if items.cube_xy is None:
            ans = sheet.ask("Which numbered candidate is the 4 cm tall red cube?", items.scene.objects,
                            ctx.episode.obs.rgb, n_answers=1, blends=False, crops=0, tag="reset_cube")
            if ans.ok and ans.ids:
                obj = items.scene.by_id(ans.ids[0])
                if obj is not None:
                    items.cube_xy = np.asarray(obj.xy, dtype=float)
                    items.cube_yaw = fold_half_pi(obj.yaw)
        if manner == "stick" and items.stick_xy is None:
            ans = sheet.ask("Which numbered candidate is the long 20 cm red stick/rod?", items.scene.objects,
                            ctx.episode.obs.rgb, n_answers=1, blends=False, crops=0, tag="reset_stick")
            if ans.ok and ans.ids:
                obj = items.scene.by_id(ans.ids[0])
                if obj is not None:
                    items.stick_xy = np.asarray(obj.xy, dtype=float)
                    items.stick_yaw = fold_half_pi(obj.yaw)

    return MoveCubeField(ctx, manner, manner_info, items, sheet)
