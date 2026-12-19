"""MoveCube task field for COMPASS2 (Tier 1, demo-only, zero runtime VLM calls).

MoveCube conditioning video shows one of three manners to move the red cube onto the purple target:
  - ``pick``:  pick up the red cube directly and place it on the purple target (demo finger ~ 0.018 m);
  - ``push``:  close the gripper empty and push the red cube directly to the target (demo finger ~ 0.000 m);
  - ``stick``: grasp the red stick at its robot-side end, lift, align perpendicular to the push vector
               behind the cube, and sweep the cube onto the purple target (demo finger ~ 0.009 m).

Runtime inputs are strictly public observations (front/wrist RGB-D, camera extrinsics/intrinsics,
proprioception, gripper state) and ``task_goal``. Zero simulator ground truth and zero runtime VLM calls.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from field import Bump, Stage, Workspace
from tasks import plus_geo
from tasks.plus_retry import FailureCounter
from tasks.registry import TaskSpec

SPEC = TaskSpec(
    name="MoveCube",
    build_plus="tasks.mc_plus:build_plus",
    robot="gripper",
    skill=None,
    opts={"max_model_calls": 0},
)

# Geometry constants measured from the 25 MoveCube training demonstrations
CUBE_Z_GRASP = 0.018
CUBE_Z_PLACE = 0.020
CUBE_Z_LIFT = 0.150
PUSH_Z = 0.020
PUSH_PRE_DIST = 0.070       # m behind cube center before pushing
PUSH_END_OFFSET = 0.0185    # m before target center when pushing directly with closed gripper
STICK_Z_GRASP = 0.010
STICK_Z_LIFT = 0.200
STICK_Z_PUSH = 0.020
STICK_GRASP_OFFSET = 0.057  # m from stick center toward robot-side (-x) end
STICK_ARM_DEFAULT = 0.105   # m from gripper grasp point to cube contact point along stick
STICK_PRE_DIST = 0.075      # m behind cube center for stick contact start
STICK_END_OFFSET = 0.0285   # m before target center for stick contact end
ROT_STEP_RAD = math.radians(2.0)  # matches runtime.ROT_STEP


# ----------------------------------------------------------------------------------------------- math helpers
def wrap_angle(a: float) -> float:
    """Wrap angle to (-pi, pi]."""
    return float((a + math.pi) % (2.0 * math.pi) - math.pi)


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of two wxyz unit quaternions."""
    w1, x1, y1, z1 = [float(v) for v in q1]
    w2, x2, y2, z2 = [float(v) for v in q2]
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=float)


def yaw_quat(yaw: float, base_home_quat: np.ndarray) -> np.ndarray:
    """Rotate top-down base_home_quat around world/base Z by `yaw` radians."""
    qz = np.array([math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)], dtype=float)
    q = quat_mul(qz, base_home_quat)
    n = float(np.linalg.norm(q))
    return q / n if n > 1e-9 else base_home_quat.copy()


def fold_half_pi(ang: float) -> float:
    """Fold an axis angle into [-pi/2, pi/2]."""
    a = wrap_angle(ang)
    if a > math.pi / 2.0:
        a -= math.pi
    elif a < -math.pi / 2.0:
        a += math.pi
    return float(a)


def linear_plan(name: str, p_start: np.ndarray, waypoints: list, grippers: list,
                step_size: float = 0.010, min_steps_first: int = 1, hold_end: int = 0,
                hold_end_gripper: float | None = None) -> dict:
    """Build a smooth Cartesian forced_plan through `waypoints` with per-segment gripper commands."""
    pts, grips = [], []
    cur = np.asarray(p_start, dtype=float).copy()
    for idx, (wp, g) in enumerate(zip(waypoints, grippers)):
        wp = np.asarray(wp, dtype=float)
        dist = float(np.linalg.norm(wp - cur))
        n = max(int(math.ceil(dist / max(step_size, 1e-4))), 1)
        if idx == 0:
            n = max(n, int(min_steps_first))
        for k in range(1, n + 1):
            t = k / n
            pts.append((1.0 - t) * cur + t * wp)
            grips.append(float(g))
        cur = wp
    if hold_end > 0:
        hg = float(grippers[-1] if hold_end_gripper is None else hold_end_gripper)
        for _ in range(int(hold_end)):
            pts.append(cur.copy())
            grips.append(hg)
    return {"name": name, "points": np.asarray(pts, dtype=float), "grippers": grips}


# ----------------------------------------------------------------------------------------------- perception
def cube_top_xy(scene: plus_geo.Scene, x_range=(-0.44, 0.40), y_range=(-0.45, 0.45), cell=0.004):
    """Locate the red cube's top face uniquely via heightmap cells in (30 mm, 55 mm)."""
    hm = scene.heightmap
    if hm is None:
        return None
    mask = (hm > 0.030) & (hm < 0.055)
    if int(mask.sum()) < 4:
        return None
    cells = np.argwhere(mask)
    xy = (cells + 0.5) * cell + np.array([x_range[0], y_range[0]])
    return xy.mean(0).astype(float)


def classify_scene_objects(scene: plus_geo.Scene) -> dict:
    """Identify cube, stick, and purple target from a plus_geo Scene.

    Returns dict with keys ``cube``, ``stick``, ``target`` (GeoObject or None) and ``cube_xy`` (np.ndarray or None).
    """
    objs = list(scene.objects)
    if not objs:
        return {"cube": None, "stick": None, "target": None, "cube_xy": cube_top_xy(scene)}

    # 1. Target: purple round flat disc (top ~ 0.008 m)
    purples = [o for o in objs if o.colour.get("name") == "purple"]
    if purples:
        target = min(purples, key=lambda o: o.top)
    else:
        low_round = [o for o in objs if o.top < 0.015]
        target = min(low_round, key=lambda o: o.top) if low_round else min(objs, key=lambda o: o.top)

    rem = [o for o in objs if o.id != target.id]

    # 2. Cube: tallest compact object (top ~ 0.040 m)
    cube = None
    if rem:
        tall_cands = [o for o in rem if o.top > 0.028]
        cube = max(tall_cands, key=lambda o: o.top) if tall_cands else max(rem, key=lambda o: o.top)

    # 3. Stick: elongated bar (top ~ 0.020 m, length ~ 0.20 m)
    rem2 = [o for o in rem if cube is None or o.id != cube.id]
    stick = None
    if rem2:
        stick = max(rem2, key=lambda o: (1 if o.shape == "elongated" else 0, o.length))

    c_xy = cube_top_xy(scene)
    if c_xy is None and cube is not None:
        c_xy = np.asarray(cube.xy, dtype=float)
    return {"cube": cube, "stick": stick, "target": target, "cube_xy": c_xy}


def compute_stick_grasp(stick: plus_geo.GeoObject, offset: float = STICK_GRASP_OFFSET) -> tuple[np.ndarray, float, np.ndarray]:
    """Compute the robot-side (-x) stick grasp XY, grasp yaw, and forward unit vector along stick."""
    d = np.array([math.cos(stick.yaw), math.sin(stick.yaw)], dtype=float)
    if d[0] > 0.0:
        d = -d  # point toward robot base (-x)
    grasp_xy = np.asarray(stick.xy, dtype=float) + offset * d
    s_fwd = -d  # points from grasp end toward protruding (+x) end
    yaw_g = math.atan2(s_fwd[1], s_fwd[0])
    return grasp_xy, float(yaw_g), s_fwd


def compute_stick_push_geometry(cube_xy: np.ndarray, target_xy: np.ndarray,
                                arm_len: float = STICK_ARM_DEFAULT) -> dict:
    """Compute stick direction, target yaw, and gripper TCP start/end XY for pushing cube -> target."""
    d = np.asarray(target_xy, dtype=float) - np.asarray(cube_xy, dtype=float)
    dist = float(np.linalg.norm(d))
    u = d / max(dist, 1e-6)
    push_ang = math.atan2(u[1], u[0])
    a1 = wrap_angle(push_ang + math.pi / 2.0)
    a2 = wrap_angle(push_ang - math.pi / 2.0)
    # Choose perpendicular direction pointing away from robot (+x half-plane)
    stick_ang = a1 if math.cos(a1) >= math.cos(a2) else a2
    stick_dir = np.array([math.cos(stick_ang), math.sin(stick_ang)], dtype=float)
    c_start = np.asarray(cube_xy, dtype=float) - STICK_PRE_DIST * u
    c_end = np.asarray(target_xy, dtype=float) - STICK_END_OFFSET * u
    tcp_start = c_start - arm_len * stick_dir
    tcp_end = c_end - arm_len * stick_dir
    return {
        "u": u,
        "dist": dist,
        "push_ang": float(push_ang),
        "stick_ang": float(stick_ang),
        "stick_dir": stick_dir,
        "tcp_start": tcp_start,
        "tcp_end": tcp_end,
    }


def compute_push_geometry(cube_xy: np.ndarray, target_xy: np.ndarray) -> dict:
    """Compute direct-push direction, yaw, and gripper TCP start/end XY."""
    d = np.asarray(target_xy, dtype=float) - np.asarray(cube_xy, dtype=float)
    dist = float(np.linalg.norm(d))
    u = d / max(dist, 1e-6)
    push_ang = math.atan2(u[1], u[0])
    push_yaw = fold_half_pi(push_ang)
    p_pre = np.asarray(cube_xy, dtype=float) - PUSH_PRE_DIST * u
    p_end = np.asarray(target_xy, dtype=float) - PUSH_END_OFFSET * u
    return {
        "u": u,
        "dist": dist,
        "push_ang": float(push_ang),
        "push_yaw": float(push_yaw),
        "p_pre": p_pre,
        "p_end": p_end,
    }


# ----------------------------------------------------------------------------------------------- demo compiler
def classify_demo_manner(demo_gripper: np.ndarray | None, demo_eef: np.ndarray | None,
                         demo_frame0_scene: plus_geo.Scene | None = None) -> tuple[str, dict]:
    """Classify the demonstrated manner ('pick', 'push', or 'stick') from the conditioning video.

    Primary cue: minimum finger opening during the conditioning video (0.000=push, 0.009=stick, 0.018=pick).
    Secondary cue: trajectory proximity to the stick and post-contact lift height.
    """
    info = {}
    primary = None
    if demo_gripper is not None and len(demo_gripper) > 0:
        g = np.asarray(demo_gripper, dtype=float)
        if g.ndim >= 2:
            g = g[:, 0]
        fin = g[np.isfinite(g)]
        if len(fin) > 0:
            fmin = float(fin.min())
            info["demo_f_min"] = round(fmin, 5)
            if fmin < 0.0045:
                primary = "push"
            elif fmin < 0.0135:
                primary = "stick"
            else:
                primary = "pick"

    secondary = None
    if demo_eef is not None and len(demo_eef) > 0:
        eef = np.asarray(demo_eef, dtype=float)
        ok = np.all(np.isfinite(eef[:, :3]), axis=1)
        if ok.any():
            p = eef[ok, :3]
            low = p[:, 2] < 0.040
            if low.any():
                first_low = int(np.where(low)[0][0])
                z_after = float(p[first_low:, 2].max())
                info["demo_z_after_low"] = round(z_after, 4)
                d_stick = None
                if demo_frame0_scene is not None:
                    objs0 = classify_scene_objects(demo_frame0_scene)
                    if objs0["stick"] is not None:
                        s_xy = np.asarray(objs0["stick"].xy, dtype=float)
                        d_stick = float(np.linalg.norm(p[low, :2] - s_xy, axis=1).min())
                        info["demo_d_stick"] = round(d_stick, 4)
                if d_stick is not None and d_stick < 0.095 and z_after > 0.12:
                    secondary = "stick"
                elif z_after > 0.08:
                    secondary = "pick"
                else:
                    secondary = "push"

    info["primary"] = primary
    info["secondary"] = secondary
    manner = primary or secondary or "pick"
    info["manner"] = manner
    return manner, info


def compile_from_dump(dump_dir: Path, reset_packet: dict, video_len: int) -> dict:
    """Compile episode-scoped memory (manner + reset object poses) from dump/ep0/demo.npz and reset packet."""
    demo_path = Path(dump_dir) / "demo.npz"
    ext = np.asarray(reset_packet["extrinsic"], dtype=float)
    K = reset_packet.get("intrinsics")
    K = None if K is None else np.asarray(K, dtype=float)

    demo_gripper, demo_eef, sc0 = None, None, None
    if demo_path.exists():
        data = np.load(demo_path)
        n = min(int(video_len), len(data["rgb"])) if video_len > 0 else max(len(data["rgb"]) - 1, 0)
        if n > 0:
            demo_gripper = data["gripper"][:n]
            demo_eef = data["eef"][:n]
            q0 = data["joints"][0] if "joints" in data and np.all(np.isfinite(data["joints"][0])) else None
            eef0 = data["eef"][0] if "eef" in data and np.all(np.isfinite(data["eef"][0])) else None
            f0 = float(data["gripper"][0, 0]) if np.isfinite(data["gripper"][0, 0]) else 0.04
            fr0 = plus_geo.Frame(rgb=data["rgb"][0], depth=data["depth"][0], extrinsic=ext, K=K,
                                 q=q0, eef=eef0, finger=f0, cam="front", step=0)
            sc0 = plus_geo.detect(fr0)

    manner, manner_info = classify_demo_manner(demo_gripper, demo_eef, sc0)

    # Detect objects at execution reset
    fr_reset = plus_geo.Frame(
        rgb=reset_packet["rgb"],
        depth=reset_packet["depth"],
        extrinsic=ext,
        K=K,
        q=reset_packet.get("joints"),
        eef=reset_packet.get("eef"),
        finger=reset_packet.get("finger") if reset_packet.get("finger") is not None else 0.04,
        cam="front",
        step=0,
    )
    sc_reset = plus_geo.detect(fr_reset)
    objs = classify_scene_objects(sc_reset)
    if objs["cube_xy"] is None or objs["target"] is None:
        raise RuntimeError(f"MoveCube reset perception incomplete: objects={sc_reset.summary()['objects']}")

    res = {
        "manner": manner,
        "manner_info": manner_info,
        "cube_xy": np.asarray(objs["cube_xy"], dtype=float),
        "target_xy": np.asarray(objs["target"].xy, dtype=float),
        "stick_xy": None if objs["stick"] is None else np.asarray(objs["stick"].xy, dtype=float),
        "stick_yaw": None if objs["stick"] is None else float(objs["stick"].yaw),
        "stick_obj": objs["stick"],
        "n_objects_reset": len(sc_reset.objects),
    }
    if objs["stick"] is not None:
        g_xy, g_yaw, s_fwd = compute_stick_grasp(objs["stick"])
        res["stick_grasp_xy"] = g_xy
        res["stick_grasp_yaw"] = g_yaw
        res["stick_fwd"] = s_fwd
    return res


# ----------------------------------------------------------------------------------------------- task field
class MoveCubeField:
    """Three-mode task field for RoboMME MoveCube (pick, push, stick)."""

    def __init__(self, ctx, memory: dict):
        self.ctx = ctx
        self.log = ctx.log
        self.ep = ctx.episode
        self.instruction = ctx.instruction or "watch the video carefully, then move the cube to the target in the same manner as before"
        self.manner = memory["manner"]
        self.manner_info = memory["manner_info"]
        self.cube_xy = np.asarray(memory["cube_xy"], dtype=float).copy()
        self.target_xy = np.asarray(memory["target_xy"], dtype=float).copy()
        self.stick_xy = None if memory.get("stick_xy") is None else np.asarray(memory["stick_xy"], dtype=float).copy()
        self.stick_yaw = memory.get("stick_yaw")
        self.stick_grasp_xy = None if memory.get("stick_grasp_xy") is None else np.asarray(memory["stick_grasp_xy"], dtype=float).copy()
        self.stick_grasp_yaw = memory.get("stick_grasp_yaw", 0.0)
        self.stick_fwd = None if memory.get("stick_fwd") is None else np.asarray(memory["stick_fwd"], dtype=float).copy()

        self._base_home_quat = None
        if self.ep is not None and hasattr(self.ep, "home_quat") and self.ep.home_quat is not None:
            self._base_home_quat = np.asarray(self.ep.home_quat, dtype=float).copy()
        self._target_yaw = 0.0

        self.retries = FailureCounter(reperceive_after=2, give_up_after=5, log=self.log)
        self._changed = True
        self._stage_steps = 0
        self._grasp_ok_steps = 0
        self._empty_close_steps = 0
        self._plan_issued = False
        self._force_contact_grasp = False
        self._grasp_offset = np.zeros(2, dtype=float)
        self._push_attempts = 0
        self._stick_arm_len = STICK_ARM_DEFAULT
        self._actual_grasp_yaw = float(self.stick_grasp_yaw or 0.0)
        self._events_log = []

        if self.manner == "pick":
            self._state = "pick_approach"
        elif self.manner == "push":
            self._state = "push_approach"
        elif self.manner == "stick":
            if self.stick_grasp_xy is None:
                raise RuntimeError("MoveCube stick mode selected but stick not detected at reset")
            self._state = "stick_approach"
        else:
            raise RuntimeError(f"Unknown MoveCube manner: {self.manner!r}")

        self._stage = self._build_stage()

    # ---- helpers
    def _set_yaw(self, yaw: float):
        self._target_yaw = float(wrap_angle(yaw))
        if self.ep is not None and self._base_home_quat is not None:
            self.ep.home_quat = yaw_quat(self._target_yaw, self._base_home_quat)
            self.ep.restore_orientation = True

    def _goto(self, new_state: str, reason: str) -> list[str]:
        msg = f"{self._state} -> {new_state} ({reason})"
        self._state = new_state
        self._changed = True
        self._stage_steps = 0
        self._grasp_ok_steps = 0
        self._empty_close_steps = 0
        self._plan_issued = False
        self._stage = self._build_stage()
        self._events_log.append(msg)
        return [msg]

    def _stick_bump(self) -> list[Bump]:
        if self.stick_xy is None:
            return []
        return [Bump("stick", np.array([self.stick_xy[0], self.stick_xy[1], 0.02]),
                     np.array([0.07, 0.07, 0.04]), weight=1.0)]

    def _cube_bump(self) -> list[Bump]:
        return [Bump("cube", np.array([self.cube_xy[0], self.cube_xy[1], 0.025]),
                     np.array([0.045, 0.045, 0.045]), weight=1.0)]

    def _relocalize(self, o, update_stick: bool = False) -> dict:
        """Re-detect cube (and optionally stick) from live front RGB-D."""
        try:
            sc = plus_geo.detect(plus_geo.frame_from_obs(o, "front"))
            objs = classify_scene_objects(sc)
            if objs["cube_xy"] is not None:
                self.cube_xy = np.asarray(objs["cube_xy"], dtype=float)
            if update_stick and objs["stick"] is not None:
                self.stick_xy = np.asarray(objs["stick"].xy, dtype=float)
                self.stick_yaw = float(objs["stick"].yaw)
                g_xy, g_yaw, s_fwd = compute_stick_grasp(objs["stick"])
                self.stick_grasp_xy = g_xy
                self.stick_grasp_yaw = g_yaw
                self.stick_fwd = s_fwd
            return objs
        except Exception:  # noqa: BLE001
            return {}

    def _build_stage(self) -> Stage:
        st = self._state
        if st == "pick_approach":
            g = np.array([self.cube_xy[0] + self._grasp_offset[0], self.cube_xy[1] + self._grasp_offset[1], 0.14])
            return Stage(st, g, [0.02, 0.02, 0.03], Workspace(g, 0.035, 0.20),
                         self._stick_bump(), prompt=self.instruction, gripper=1.0, transit_z=0.18)
        if st == "pick_grasp":
            g = np.array([self.cube_xy[0] + self._grasp_offset[0], self.cube_xy[1] + self._grasp_offset[1], 0.04])
            return Stage(st, g, [0.02, 0.02, 0.04], Workspace(g, 0.060, 0.18, guard=0.25),
                         self._stick_bump(), prompt=self.instruction, gripper=1.0, transit_z=0.18)
        if st == "pick_lift":
            g = np.array([self.cube_xy[0], self.cube_xy[1], CUBE_Z_LIFT])
            return Stage(st, g, [0.03, 0.03, 0.03], Workspace(g, 0.04, 0.22),
                         [], prompt=self.instruction, gripper=-1.0, transit_z=0.18)
        if st == "pick_transit":
            g = np.array([self.target_xy[0], self.target_xy[1], CUBE_Z_LIFT])
            return Stage(st, g, [0.02, 0.02, 0.03], Workspace(g, 0.04, 0.22),
                         self._stick_bump(), prompt=self.instruction, gripper=-1.0, transit_z=0.18)
        if st == "pick_place":
            g = np.array([self.target_xy[0], self.target_xy[1], CUBE_Z_PLACE])
            return Stage(st, g, [0.02, 0.02, 0.03], Workspace(g, 0.04, 0.18),
                         [], prompt=self.instruction, gripper=1.0, transit_z=0.18)

        if st == "push_approach":
            pg = compute_push_geometry(self.cube_xy, self.target_xy)
            g = np.array([pg["p_pre"][0], pg["p_pre"][1], PUSH_Z])
            return Stage(st, g, [0.02, 0.02, 0.03], Workspace(g, 0.03, 0.18),
                         self._stick_bump() + self._cube_bump(), prompt=self.instruction, gripper=-1.0, transit_z=0.16)
        if st == "push_stroke":
            pg = compute_push_geometry(self.cube_xy, self.target_xy)
            g = np.array([pg["p_end"][0], pg["p_end"][1], PUSH_Z])
            return Stage(st, g, [0.02, 0.02, 0.02], Workspace(g, 0.03, 0.06),
                         [], prompt=self.instruction, gripper=-1.0, transit_z=0.16)
        if st == "push_check":
            g = np.array([self.target_xy[0], self.target_xy[1], 0.15])
            return Stage(st, g, [0.03, 0.03, 0.03], Workspace(g, 0.05, 0.22),
                         [], prompt=self.instruction, gripper=1.0, transit_z=0.18)

        if st == "stick_approach":
            g = np.array([self.stick_grasp_xy[0] + self._grasp_offset[0],
                          self.stick_grasp_xy[1] + self._grasp_offset[1], 0.14])
            return Stage(st, g, [0.02, 0.02, 0.03], Workspace(g, 0.035, 0.20),
                         self._cube_bump(), prompt=self.instruction, gripper=1.0, transit_z=0.20)
        if st == "stick_grasp":
            g = np.array([self.stick_grasp_xy[0] + self._grasp_offset[0],
                          self.stick_grasp_xy[1] + self._grasp_offset[1], 0.03])
            return Stage(st, g, [0.02, 0.02, 0.04], Workspace(g, 0.060, 0.18, guard=0.25),
                         self._cube_bump(), prompt=self.instruction, gripper=1.0, transit_z=0.20)
        if st == "stick_lift":
            g = np.array([self.stick_grasp_xy[0], self.stick_grasp_xy[1], STICK_Z_LIFT])
            return Stage(st, g, [0.03, 0.03, 0.03], Workspace(g, 0.04, 0.25),
                         [], prompt=self.instruction, gripper=-1.0, transit_z=0.20)
        if st == "stick_position":
            sg = compute_stick_push_geometry(self.cube_xy, self.target_xy, self._stick_arm_len)
            g = np.array([sg["tcp_start"][0], sg["tcp_start"][1], STICK_Z_PUSH])
            return Stage(st, g, [0.02, 0.02, 0.03], Workspace(g, 0.03, 0.24),
                         [], prompt=self.instruction, gripper=-1.0, transit_z=0.20)
        if st == "stick_push":
            sg = compute_stick_push_geometry(self.cube_xy, self.target_xy, self._stick_arm_len)
            g = np.array([sg["tcp_end"][0], sg["tcp_end"][1], STICK_Z_PUSH])
            return Stage(st, g, [0.02, 0.02, 0.02], Workspace(g, 0.03, 0.06),
                         [], prompt=self.instruction, gripper=-1.0, transit_z=0.20)
        if st == "stick_check":
            g = np.array([self.target_xy[0], self.target_xy[1], 0.18])
            return Stage(st, g, [0.04, 0.04, 0.03], Workspace(g, 0.06, 0.25),
                         [], prompt=self.instruction, gripper=1.0, transit_z=0.20)

        # done
        g = np.array([self.target_xy[0], self.target_xy[1], 0.16])
        return Stage("done", g, [0.05, 0.05, 0.05], Workspace(g, 0.10, 0.25),
                     [], prompt=self.instruction, gripper=1.0, transit_z=0.18)

    # ---- runtime interface
    def stage(self) -> Stage:
        return self._stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def gripper(self, o, cmd: float) -> float:
        if self._state in ("pick_lift", "pick_transit", "stick_lift", "stick_position"):
            return -1.0
        return cmd

    def forced_plan(self, o):
        st = self._state
        p = np.asarray(o.p, dtype=float)
        cur_yaw = float(o.rpy[2]) if hasattr(o, "rpy") and len(o.rpy) >= 3 else 0.0

        # ---- PICK MODE
        if st == "pick_approach" and not self._plan_issued:
            self._plan_issued = True
            self._set_yaw(0.0)
            goal = np.array([self.cube_xy[0] + self._grasp_offset[0],
                             self.cube_xy[1] + self._grasp_offset[1], 0.14])
            wps = [np.array([p[0], p[1], max(p[2], 0.15)]), np.array([goal[0], goal[1], max(p[2], 0.15)]), goal]
            if p[2] >= 0.13:
                wps = [goal]
            return linear_plan("move above cube", p, wps, [1.0] * len(wps), step_size=0.012)

        if st == "pick_grasp" and self._force_contact_grasp and not self._plan_issued:
            self._plan_issued = True
            self._set_yaw(0.0)
            gx = self.cube_xy[0] + self._grasp_offset[0]
            gy = self.cube_xy[1] + self._grasp_offset[1]
            wps = [np.array([gx, gy, 0.10]), np.array([gx, gy, CUBE_Z_GRASP])]
            return linear_plan("contact: descend and closes the gripper on cube", p, wps, [1.0, 1.0],
                               step_size=0.008, hold_end=14, hold_end_gripper=-1.0)

        if st == "pick_lift" and not self._plan_issued:
            self._plan_issued = True
            wp = np.array([p[0], p[1], CUBE_Z_LIFT])
            return linear_plan("lift cube", p, [wp], [-1.0], step_size=0.010, hold_end=4)

        if st == "pick_transit" and not self._plan_issued:
            self._plan_issued = True
            wp = np.array([self.target_xy[0], self.target_xy[1], CUBE_Z_LIFT])
            return linear_plan("transit cube to target", p, [wp], [-1.0], step_size=0.012)

        if st == "pick_place" and not self._plan_issued:
            self._plan_issued = True
            p_dn = np.array([self.target_xy[0], self.target_xy[1], CUBE_Z_PLACE])
            p_up = np.array([self.target_xy[0], self.target_xy[1], CUBE_Z_LIFT])
            seg1 = linear_plan("lower", p, [p_dn], [-1.0], step_size=0.008, hold_end=12, hold_end_gripper=1.0)
            seg2 = linear_plan("retreat", p_dn, [p_up], [1.0], step_size=0.012)
            return {
                "name": "place cube on target and retreat",
                "points": np.vstack([seg1["points"], seg2["points"]]),
                "grippers": seg1["grippers"] + seg2["grippers"],
            }

        # ---- PUSH MODE
        if st == "push_approach" and not self._plan_issued:
            self._plan_issued = True
            pg = compute_push_geometry(self.cube_xy, self.target_xy)
            self._set_yaw(pg["push_yaw"])
            dyaw = abs(wrap_angle(pg["push_yaw"] - cur_yaw))
            rot_steps = int(math.ceil(dyaw / ROT_STEP_RAD)) + 4
            p_hi = np.array([pg["p_pre"][0], pg["p_pre"][1], 0.14])
            p_lo = np.array([pg["p_pre"][0], pg["p_pre"][1], PUSH_Z])
            seg1 = linear_plan("approach behind cube", p, [p_hi], [1.0], step_size=0.012, min_steps_first=rot_steps)
            seg2 = linear_plan("descend and close", p_hi, [p_lo], [-1.0], step_size=0.010, hold_end=10, hold_end_gripper=-1.0)
            return {
                "name": "approach behind cube and close gripper",
                "points": np.vstack([seg1["points"], seg2["points"]]),
                "grippers": seg1["grippers"] + seg2["grippers"],
            }

        if st == "push_stroke" and not self._plan_issued:
            self._plan_issued = True
            pg = compute_push_geometry(self.cube_xy, self.target_xy)
            self._set_yaw(pg["push_yaw"])
            p_end = np.array([pg["p_end"][0], pg["p_end"][1], PUSH_Z])
            # Open gripper at the end of the push stroke (triggers immediate RoboMME success check)
            return linear_plan("contact: push cube to target", p, [p_end], [-1.0],
                               step_size=0.006, hold_end=10, hold_end_gripper=1.0)

        if st == "push_check" and not self._plan_issued:
            self._plan_issued = True
            p_up = np.array([p[0], p[1], 0.15])
            return linear_plan("lift to inspect cube", p, [p_up], [1.0], step_size=0.012, hold_end=3)

        # ---- STICK MODE
        if st == "stick_approach" and not self._plan_issued:
            self._plan_issued = True
            self._set_yaw(self.stick_grasp_yaw)
            dyaw = abs(wrap_angle(self.stick_grasp_yaw - cur_yaw))
            rot_steps = int(math.ceil(dyaw / ROT_STEP_RAD)) + 4
            goal = np.array([self.stick_grasp_xy[0] + self._grasp_offset[0],
                             self.stick_grasp_xy[1] + self._grasp_offset[1], 0.14])
            return linear_plan("move above stick handle", p, [goal], [1.0],
                               step_size=0.012, min_steps_first=rot_steps)

        if st == "stick_grasp" and self._force_contact_grasp and not self._plan_issued:
            self._plan_issued = True
            self._set_yaw(self.stick_grasp_yaw)
            gx = self.stick_grasp_xy[0] + self._grasp_offset[0]
            gy = self.stick_grasp_xy[1] + self._grasp_offset[1]
            wps = [np.array([gx, gy, 0.10]), np.array([gx, gy, STICK_Z_GRASP])]
            return linear_plan("contact: descend and closes the gripper on stick", p, wps, [1.0, 1.0],
                               step_size=0.008, hold_end=14, hold_end_gripper=-1.0)

        if st == "stick_lift" and not self._plan_issued:
            self._plan_issued = True
            self._set_yaw(self._actual_grasp_yaw)
            wp = np.array([p[0], p[1], STICK_Z_LIFT])
            return linear_plan("lift stick", p, [wp], [-1.0], step_size=0.010, hold_end=4)

        if st == "stick_position" and not self._plan_issued:
            self._plan_issued = True
            sg = compute_stick_push_geometry(self.cube_xy, self.target_xy, self._stick_arm_len)
            yaw_p = wrap_angle(self._actual_grasp_yaw + wrap_angle(sg["stick_ang"] - self.stick_grasp_yaw))
            self._set_yaw(yaw_p)
            dyaw = abs(wrap_angle(yaw_p - cur_yaw))
            rot_steps = int(math.ceil(dyaw / ROT_STEP_RAD)) + 6
            p_hi = np.array([sg["tcp_start"][0], sg["tcp_start"][1], STICK_Z_LIFT])
            p_lo = np.array([sg["tcp_start"][0], sg["tcp_start"][1], STICK_Z_PUSH])
            seg1 = linear_plan("rotate and move stick above push start", p, [p_hi], [-1.0],
                               step_size=0.012, min_steps_first=rot_steps)
            seg2 = linear_plan("lower stick behind cube", p_hi, [p_lo], [-1.0], step_size=0.008, hold_end=3)
            return {
                "name": "position stick behind cube",
                "points": np.vstack([seg1["points"], seg2["points"]]),
                "grippers": seg1["grippers"] + seg2["grippers"],
            }

        if st == "stick_push" and not self._plan_issued:
            self._plan_issued = True
            sg = compute_stick_push_geometry(self.cube_xy, self.target_xy, self._stick_arm_len)
            yaw_p = wrap_angle(self._actual_grasp_yaw + wrap_angle(sg["stick_ang"] - self.stick_grasp_yaw))
            self._set_yaw(yaw_p)
            p_end = np.array([sg["tcp_end"][0], sg["tcp_end"][1], STICK_Z_PUSH])
            # Open gripper at end of stick push (matches all 10/10 MoveCube stick demos)
            return linear_plan("contact: push cube with stick", p, [p_end], [-1.0],
                               step_size=0.006, hold_end=10, hold_end_gripper=1.0)

        if st == "stick_check" and not self._plan_issued:
            self._plan_issued = True
            # Re-grasp the stick right here before lifting to inspect cube position
            p_up = np.array([p[0], p[1], 0.18])
            seg1 = linear_plan("re-close on stick", p, [p], [-1.0], hold_end=10, hold_end_gripper=-1.0)
            seg2 = linear_plan("lift stick to inspect cube", p, [p_up], [-1.0], step_size=0.012, hold_end=3)
            return {
                "name": "re-grasp stick and lift to inspect",
                "points": np.vstack([seg1["points"], seg2["points"]]),
                "grippers": seg1["grippers"] + seg2["grippers"],
            }

        if st == "done":
            return linear_plan("hold done", p, [p], [1.0], hold_end=15, hold_end_gripper=1.0)

        return None

    def update(self, o) -> list[str]:
        self._stage_steps += 1
        st = self._state
        p = np.asarray(o.p, dtype=float)

        # ---- PICK TRANSITIONS
        if st == "pick_approach":
            goal = self._stage.goal
            if np.linalg.norm(p - goal) < 0.025 or self._stage_steps >= 80:
                self._relocalize(o)
                return self._goto("pick_grasp", "arrived above cube")
            return []

        if st == "pick_grasp":
            # Check cube grasp: finger ~ 0.018 m (cube width 4 cm)
            if o.cmd_gripper < 0.0 and 0.010 <= o.finger <= 0.029 and p[2] < 0.065:
                self._grasp_ok_steps += 1
            else:
                self._grasp_ok_steps = 0

            if self._grasp_ok_steps >= 4:
                self.retries.success("cube")
                self._force_contact_grasp = False
                return self._goto("pick_lift", f"grasped cube (finger={o.finger:.3f})")

            # Empty close detection
            if o.cmd_gripper < 0.0 and o.finger < 0.006:
                self._empty_close_steps += 1
            else:
                self._empty_close_steps = 0

            if self._empty_close_steps >= 6 or self._stage_steps >= 95:
                why = "empty_close" if self._empty_close_steps >= 6 else "timeout"
                act = self.retries.fail("cube", approach="contact" if self._force_contact_grasp else "policy", why=why)
                self._relocalize(o)
                if act == "retry":
                    self._grasp_offset = np.array([0.005, 0.0]) if self.retries.count("cube") == 1 else np.zeros(2)
                    self._force_contact_grasp = False
                else:
                    self._grasp_offset = np.zeros(2)
                    self._force_contact_grasp = True
                return self._goto("pick_approach", f"grasp retry ({why} -> {act})")
            return []

        if st == "pick_lift":
            if p[2] >= CUBE_Z_LIFT - 0.020 or self._stage_steps >= 40:
                if o.finger < 0.006:
                    self.retries.fail("cube", approach="lift", why="dropped_on_lift")
                    self._relocalize(o)
                    self._force_contact_grasp = True
                    return self._goto("pick_approach", "cube dropped on lift")
                return self._goto("pick_transit", f"lifted cube (z={p[2]:.3f}, f={o.finger:.3f})")
            return []

        if st == "pick_transit":
            if np.linalg.norm(p[:2] - self.target_xy) < 0.020 or self._stage_steps >= 60:
                if o.finger < 0.006:
                    self.retries.fail("cube", approach="transit", why="dropped_in_transit")
                    self._relocalize(o)
                    self._force_contact_grasp = True
                    return self._goto("pick_approach", "cube dropped in transit")
                return self._goto("pick_place", "over target")
            return []

        if st == "pick_place":
            if p[2] >= CUBE_Z_LIFT - 0.025 and o.finger > 0.030 and self._stage_steps >= 25:
                self._relocalize(o)
                dist_ct = float(np.linalg.norm(self.cube_xy - self.target_xy))
                if dist_ct < 0.045 or self.retries.count("cube") >= 3:
                    return self._goto("done", f"placed cube (dist={dist_ct*1000:.1f}mm)")
                self.retries.fail("cube", approach="place", why=f"off_target_{dist_ct*1000:.0f}mm")
                self._force_contact_grasp = True
                return self._goto("pick_approach", f"cube off target ({dist_ct*1000:.1f}mm), retry")
            if self._stage_steps >= 90:
                return self._goto("done", "place timeout")
            return []

        # ---- PUSH TRANSITIONS
        if st == "push_approach":
            pg = compute_push_geometry(self.cube_xy, self.target_xy)
            if (np.linalg.norm(p[:2] - pg["p_pre"]) < 0.022 and p[2] < 0.032 and o.finger < 0.008) or self._stage_steps >= 110:
                return self._goto("push_stroke", f"ready behind cube (z={p[2]:.3f}, f={o.finger:.3f})")
            return []

        if st == "push_stroke":
            pg = compute_push_geometry(self.cube_xy, self.target_xy)
            if (np.linalg.norm(p[:2] - pg["p_end"]) < 0.018 and o.finger > 0.030) or self._stage_steps >= 95:
                self._push_attempts += 1
                return self._goto("push_check", f"push pass {self._push_attempts} done")
            return []

        if st == "push_check":
            if p[2] >= 0.130 or self._stage_steps >= 30:
                self._relocalize(o)
                dist_ct = float(np.linalg.norm(self.cube_xy - self.target_xy))
                if dist_ct < 0.025 or self._push_attempts >= 4:
                    return self._goto("done", f"cube at target (dist={dist_ct*1000:.1f}mm)")
                return self._goto("push_approach", f"corrective push (dist={dist_ct*1000:.1f}mm)")
            return []

        # ---- STICK TRANSITIONS
        if st == "stick_approach":
            goal = self._stage.goal
            if np.linalg.norm(p - goal) < 0.025 or self._stage_steps >= 90:
                self._relocalize(o, update_stick=True)
                return self._goto("stick_grasp", "arrived above stick handle")
            return []

        if st == "stick_grasp":
            # Stick half-width is ~0.009 m
            if o.cmd_gripper < 0.0 and 0.005 <= o.finger <= 0.016 and p[2] < 0.045:
                self._grasp_ok_steps += 1
            else:
                self._grasp_ok_steps = 0

            if self._grasp_ok_steps >= 4:
                self.retries.success("stick")
                self._force_contact_grasp = False
                self._actual_grasp_yaw = float(o.rpy[2]) if hasattr(o, "rpy") and len(o.rpy) >= 3 else float(self.stick_grasp_yaw)
                if self.stick_xy is not None and self.stick_fwd is not None:
                    d_center = float((self.stick_xy - p[:2]) @ self.stick_fwd)
                    self._stick_arm_len = float(np.clip(d_center + 0.048, 0.075, 0.125))
                return self._goto("stick_lift", f"grasped stick (f={o.finger:.3f}, arm={self._stick_arm_len:.3f})")

            if o.cmd_gripper < 0.0 and o.finger < 0.004:
                self._empty_close_steps += 1
            else:
                self._empty_close_steps = 0

            if self._empty_close_steps >= 6 or self._stage_steps >= 95:
                why = "empty_close" if self._empty_close_steps >= 6 else "timeout"
                act = self.retries.fail("stick", approach="contact" if self._force_contact_grasp else "policy", why=why)
                self._relocalize(o, update_stick=True)
                self._grasp_offset = np.zeros(2)
                self._force_contact_grasp = (act != "retry")
                return self._goto("stick_approach", f"stick grasp retry ({why} -> {act})")
            return []

        if st == "stick_lift":
            if p[2] >= STICK_Z_LIFT - 0.025 or self._stage_steps >= 45:
                if o.finger < 0.004:
                    self.retries.fail("stick", approach="lift", why="dropped_stick")
                    self._relocalize(o, update_stick=True)
                    self._force_contact_grasp = True
                    return self._goto("stick_approach", "stick dropped on lift")
                return self._goto("stick_position", f"lifted stick (z={p[2]:.3f}, f={o.finger:.3f})")
            return []

        if st == "stick_position":
            sg = compute_stick_push_geometry(self.cube_xy, self.target_xy, self._stick_arm_len)
            if (np.linalg.norm(p[:2] - sg["tcp_start"]) < 0.022 and p[2] < 0.032) or self._stage_steps >= 140:
                if o.finger < 0.004:
                    self.retries.fail("stick", approach="position", why="dropped_stick")
                    self._relocalize(o, update_stick=True)
                    self._force_contact_grasp = True
                    return self._goto("stick_approach", "stick dropped while positioning")
                return self._goto("stick_push", "stick positioned behind cube")
            return []

        if st == "stick_push":
            sg = compute_stick_push_geometry(self.cube_xy, self.target_xy, self._stick_arm_len)
            if (np.linalg.norm(p[:2] - sg["tcp_end"]) < 0.018 and o.finger > 0.030) or self._stage_steps >= 95:
                self._push_attempts += 1
                return self._goto("stick_check", f"stick push pass {self._push_attempts} done")
            return []

        if st == "stick_check":
            if p[2] >= 0.160 or self._stage_steps >= 45:
                self._relocalize(o, update_stick=(o.finger < 0.004))
                dist_ct = float(np.linalg.norm(self.cube_xy - self.target_xy))
                if dist_ct < 0.028 or self._push_attempts >= 4:
                    return self._goto("done", f"cube at target via stick (dist={dist_ct*1000:.1f}mm)")
                if o.finger < 0.004:
                    self._force_contact_grasp = True
                    return self._goto("stick_approach", f"lost stick during check (dist={dist_ct*1000:.1f}mm)")
                return self._goto("stick_position", f"corrective stick push (dist={dist_ct*1000:.1f}mm)")
            return []

        return []

    def ledger(self) -> dict:
        return {
            "manner": self.manner,
            "manner_info": self.manner_info,
            "stage": self._state,
            "cube_xy": self.cube_xy.round(4).tolist(),
            "target_xy": self.target_xy.round(4).tolist(),
            "stick_xy": None if self.stick_xy is None else self.stick_xy.round(4).tolist(),
            "push_attempts": self._push_attempts,
            "retries": self.retries.summary(),
            "events": self._events_log[-30:],
        }


def build_plus(ctx) -> MoveCubeField:
    """Compile conditioning video + reset observation into MoveCubeField (0 VLM calls)."""
    memory = compile_from_dump(ctx.dump, ctx.reset, ctx.video_len)
    if ctx.log:
        ctx.log(f"MoveCube compiled: manner={memory['manner']} info={memory['manner_info']} "
                f"cube={memory['cube_xy'].round(3).tolist()} target={memory['target_xy'].round(3).tolist()} "
                f"stick={None if memory['stick_xy'] is None else memory['stick_xy'].round(3).tolist()}")
    return MoveCubeField(ctx, memory)
