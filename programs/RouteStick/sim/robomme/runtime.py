"""Execution loop that runs a frozen visuomotor policy under a compiled task field in RoboMME.

The loop makes zero VLM queries. At every policy query, the proposed joint-space action chunk is mapped
to end-effector positions through forward kinematics and checked against the current stage of the task
field with the chunk test; an accepted chunk is executed, a rejected one is replaced by a bounded
correction. At every step, the measured feedback (end-effector pose, finger opening, images) is passed to
the task module, which keeps the stage ledger and evaluates the transition predicates.
"""
from __future__ import annotations

import collections
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# The RoboMME policy repository provides the benchmark wrappers and the websocket policy client.
if os.environ.get("ROBOMME_POLICY_REPO"):
    sys.path.insert(0, os.path.join(os.environ["ROBOMME_POLICY_REPO"], "examples", "robomme"))
from robomme.robomme_env import *  # noqa: F401,F403,E402
from robomme.env_record_wrapper import BenchmarkEnvBuilder  # noqa: E402
from mani_skill.examples.motionplanning.panda.motionplanner import PandaArmMotionPlanningSolver  # noqa: E402

from field import chunk_decision, correction_path  # noqa: E402

EXEC_HORIZON = 16      # actions executed per policy chunk (benchmark default for this checkpoint)
OBS_FLAGS = dict(include_front_depth=True, include_front_camera_extrinsic=True, include_front_camera_intrinsic=True)


def arr(x):
    """Convert a tensor or array-like to a NumPy array."""
    if hasattr(x, "cpu"):
        x = x.cpu().numpy()
    return np.asarray(x)


@dataclass
class StepObs:
    """Measured feedback of one control step."""

    step: int
    p: np.ndarray            # measured end-effector position, world frame, metres (benchmark eef_state)
    rpy: np.ndarray          # measured end-effector orientation (roll, pitch, yaw), radians
    q: np.ndarray            # 7 arm joint angles, radians
    finger: float            # one finger's opening, metres (0.04 = fully open)
    cmd_gripper: float       # last commanded gripper (+1 open, -1 closed)
    rgb: np.ndarray          # front camera image
    wrist: np.ndarray        # wrist camera image
    depth: np.ndarray        # front camera depth, millimetres
    extrinsic: np.ndarray    # front camera world-to-camera extrinsic (3x4)
    wrist_depth: np.ndarray = None       # wrist camera depth, millimetres (Plus adapter only; None elsewhere)
    wrist_extrinsic: np.ndarray = None   # wrist camera world-to-camera extrinsic (3x4, OpenCV axes)
    wrist_K: np.ndarray = None           # wrist camera intrinsics (3x3)

    @property
    def state8(self):
        """Policy state input: the 7 joint angles followed by the finger opening."""
        return np.concatenate([self.q, [self.finger]]).astype(np.float32)


class Kinematics:
    """Forward and inverse kinematics of the Panda from the robot model (mplib).

    The robot base pose is treated as robot calibration. Positions are in the world frame (metres);
    orientations are unit quaternions (w, x, y, z) in the robot base frame.
    """

    def __init__(self, env):
        u = env.unwrapped
        solver = PandaArmMotionPlanningSolver(env, debug=False, vis=False, base_pose=u.agent.robot.pose,
                                              visualize_target_grasp_pose=False, print_env_info=False)
        self.pl = solver.planner
        self.model = self.pl.pinocchio_model
        self.link = self.pl.move_group_link_id
        base = arr(u.agent.robot.pose.raw_pose).reshape(-1)
        self.base_p, self.base_q = base[:3], base[3:]
        self.offset = np.zeros(3)

    @staticmethod
    def _rot(q):
        w, x, y, z = q
        return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])

    def fk_pose(self, q7):
        """Return the end-effector position (world frame) and orientation (base frame) for 7 joint angles."""
        full = np.concatenate([np.asarray(q7, dtype=np.float64)[:7], [0.04, 0.04]])
        self.model.compute_forward_kinematics(full)
        pose = np.asarray(self.model.get_link_pose(self.link))
        return self._rot(self.base_q) @ pose[:3] + self.base_p, pose[3:]

    def fk(self, q7):
        """Return the end-effector position in the world frame, including the calibrated tool offset."""
        return self.fk_pose(q7)[0] + self.offset

    def calibrate(self, q7, measured_p):
        """Align FK with the benchmark's measured end-effector position through a constant tool offset.

        Returns:
            The offset (world frame, metres) added to every subsequent FK position.
        """
        self.offset = np.zeros(3)
        self.offset = np.asarray(measured_p) - self.fk(q7)
        return self.offset

    def ik(self, p_world, quat_base, seed_q7):
        """Solve IK for a world-frame position and a base-frame orientation.

        Returns:
            The 7 joint angles closest to `seed_q7` (max-norm), or None if IK has no solution.
        """
        target = np.asarray(p_world) - self.offset
        goal = np.concatenate([self._rot(self.base_q).T @ (target - self.base_p), quat_base])
        seed = np.concatenate([np.asarray(seed_q7, dtype=np.float64)[:7], [0.04, 0.04]])
        status, sols = self.pl.IK(goal, seed)
        if status != "Success" or len(sols) == 0:
            return None
        return np.asarray(min(sols, key=lambda s: np.max(np.abs(np.asarray(s[:7]) - seed[:7])))[:7])


class Episode:
    """One benchmark episode: the environment, the latest measured observation and the calibrated kinematics."""

    def __init__(self, builder, episode: int, client, video: bool = True):
        self.env = builder.make_env_for_episode(episode, **OBS_FLAGS)
        self.client, self.video = client, video
        self.frames, self.status, self.steps = [], "ongoing", 0
        self.cmd_gripper = 1.0
        obs, info = self.env.reset()
        goal = info["task_goal"]
        self.instruction = goal[0] if isinstance(goal, list) else goal
        self.reset_obs = obs
        self.obs = self._pack(obs)
        self.kin = Kinematics(self.env)
        self.fk_offset = self.kin.calibrate(self.obs.q, self.obs.p)
        self.home_quat = self.kin.fk_pose(self.obs.q)[1].copy()
        self.restore_orientation = True

    def _pack(self, obs) -> StepObs:
        eef = arr(obs["eef_state_list"][-1]).astype(float)
        rgb = arr(obs["front_rgb_list"][-1])
        if self.video:
            self.frames.append(rgb)
        return StepObs(step=self.steps, p=eef[:3], rpy=eef[3:], q=arr(obs["joint_state_list"][-1]).astype(float),
                       finger=float(arr(obs["gripper_state_list"][-1])[0]), cmd_gripper=self.cmd_gripper,
                       rgb=rgb, wrist=arr(obs["wrist_rgb_list"][-1]), depth=arr(obs["front_depth_list"][-1]),
                       extrinsic=arr(obs["front_camera_extrinsic_list"][-1]).astype(float))

    def step(self, action):
        """Execute one joint-space action (7 joint angles and the gripper command).

        Returns:
            The new observation and whether the episode has ended.
        """
        action = np.asarray(action, dtype=np.float64)
        self.cmd_gripper = float(np.sign(action[7]) or 1.0)
        obs, _, terminated, truncated, info = self.env.step(action)
        self.steps += 1
        self.status = info.get("status", "unknown")
        self.obs = self._pack(obs)
        return self.obs, bool(terminated or truncated)

    def close(self):
        """Close the environment."""
        self.env.close()


ROT_STEP = np.deg2rad(2.0)   # maximum orientation change per corrective action, radians


def slerp_limited(q0, q1, max_angle):
    """Rotate unit quaternion q0 toward q1 by at most max_angle (radians)."""
    q0, q1 = np.asarray(q0, dtype=float), np.asarray(q1, dtype=float)
    dot = float(np.dot(q0, q1))
    if dot < 0:
        q1, dot = -q1, -dot
    theta = 2 * np.arccos(min(dot, 1.0))        # rotation angle between the two orientations
    if theta < 1e-6 or theta <= max_angle:
        return q1
    t = max_angle / theta
    half = theta / 2
    out = (np.sin((1 - t) * half) * q0 + np.sin(t * half) * q1) / np.sin(half)
    return out / np.linalg.norm(out)


def quat_angle(q0, q1) -> float:
    """Rotation angle (radians, in [0, pi]) between two unit quaternions."""
    q0, q1 = np.asarray(q0, dtype=float), np.asarray(q1, dtype=float)
    dot = abs(float(np.dot(q0, q1))) / max(float(np.linalg.norm(q0) * np.linalg.norm(q1)), 1e-12)
    return float(2.0 * np.arccos(min(dot, 1.0)))


def cartesian_to_joint(ep: Episode, o: StepObs, points, grippers, counts,
                       target_quat=None, rot_step=None) -> np.ndarray:
    """Convert end-effector positions into joint-space actions through IK.

    This implements the orientation term of the field: corrections turn the gripper back toward the
    stage orientation (the top-down home orientation the policy starts from) by at most ROT_STEP per
    action. When IK has no solution, the previous joint solution is repeated and counted as `ik_fail`.

    Args:
        ep: The running episode (kinematics and home orientation).
        o: The current observation.
        points: End-effector positions, world frame, metres.
        grippers: Gripper command per point (+1 open, -1 closed).
        counts: Counter updated in place.

    Returns:
        Array of shape (len(points), 8): 7 joint angles and the gripper command per action.
    """
    q_now = ep.kin.fk_pose(o.q)[1]
    tgt = ep.home_quat if target_quat is None else np.asarray(target_quat, dtype=float)
    rstep = ROT_STEP if rot_step is None else float(rot_step)
    restore = ep.restore_orientation or (target_quat is not None)
    seed, out = o.q, []
    for k, (p, g) in enumerate(zip(points, grippers), start=1):
        quat = slerp_limited(q_now, tgt, k * rstep) if restore else q_now
        sol = ep.kin.ik(p, quat, seed)
        if sol is None:
            counts["ik_fail"] += 1
            sol = seed
        seed = sol
        out.append(np.concatenate([sol, [g]]))
    return np.array(out)


# COMPASS (adaptive W_k) by default; COMPASS_FIELD_CONTACT=0 selects COMPASS (fixed W_k).
FIELD_CONTACT = os.environ.get("COMPASS_FIELD_CONTACT", "1") != "0"
# Substrings of forced-primitive names in which the field makes contact itself (closing the gripper, a pressing or
# pushing contact). A task field names such primitives so that one of these substrings appears, or appends its own.
CONTACT_PRIMITIVES = ["closes the gripper", "contact"]
WAYPOINT_NO_HANDOVER = ("retreat", "done")   # stage names after the final release (no hand-over pose)


def stage_geometry(stage) -> dict:
    """Summarise the field geometry of a stage (goal, tolerance, W_k, bumps) for the run record."""
    r = lambda v: [round(float(x), 4) for x in v]
    return {"name": stage.name, "goal": r(stage.goal), "sigma": r(stage.sigma), "prompt": stage.prompt,
            "workspace": {"centre": r(stage.workspace.centre), "radius": round(float(stage.workspace.radius), 4),
                          "z_max": round(float(stage.workspace.z_max), 4)},
            "bumps": [{"name": b.name, "centre": r(b.centre), "half": r(b.half), "kappa": round(float(b.kappa), 3)}
                      for b in stage.bumps]}


def run_episode(ep: Episode, task, mode: str = "field", max_steps: int = 1300, log=None) -> dict:
    """Run one episode in one arm of the comparison and return its record.

    The modes correspond to the paper's arms:

    - ``policy``: the frozen policy with the task instruction; no task field and no stage prompts.
    - ``language``: COMPASS-language. The compiled stage prompts are passed to the policy and every chunk
      is executed unchanged; the stage ledger and transition predicates still run to advance the prompt.
    - ``waypoint``: COMPASS-waypoint. At each stage the field moves the gripper once to the stage goal
      (to within 2.5 cm) and hands over; the policy then acts alone until the stage ends.
    - ``field``: COMPASS. Every chunk is checked with the chunk test and replaced by a bounded correction
      when rejected.

    Args:
        ep: The episode to run.
        task: The task field module (None in the ``policy`` mode).
        mode: One of ``policy``, ``language``, ``waypoint``, ``field``.
        max_steps: Control step limit.
        log: Optional callable that receives one line per stage event.

    Returns:
        The run record. Per policy query it keeps the proposed chunk (end-effector positions), the
        decision and the stage geometry; per step, the measured end-effector position, finger opening,
        gripper command and the source of the executed action (0 policy, 1 field correction,
        2 field primitive).
    """
    client = ep.client
    for attempt in range(3):
        try:
            resp = client.reset()
            break
        except Exception as exc:     # noqa: BLE001 - a dropped policy connection before the first step
            if attempt == 2 or getattr(ep, "reconnect", None) is None:
                raise
            if log:
                log(f"policy reset failed ({exc!r}); reconnecting")
            time.sleep(5)
            client = ep.client = ep.reconnect()
    while not resp.get("reset_finished", False):
        time.sleep(0.1)
    plan = collections.deque()
    plan_src = 0
    decisions, events, geoms, geom_keys = [], [], [], {}
    trace = {"p": [ep.obs.p.round(4).tolist()], "finger": [round(ep.obs.finger, 4)], "cmd": [1.0], "src": [0]}
    counts = collections.Counter()
    stop = False
    t0 = time.time()
    staged = mode in ("field", "language", "waypoint")     # arms that run the compiled stage machine
    wp_done = None                                          # waypoint arm: stage already handed over
    ep.mode = mode                                          # task-module wrappers of Episode.step act in 'field' only

    def geom_id(stage):
        """Return the index of the stage geometry in the record, adding it if new."""
        g = stage_geometry(stage)
        key = json.dumps(g, sort_keys=True)
        if key not in geom_keys:
            geom_keys[key] = len(geoms)
            geoms.append(g)
        return geom_keys[key]

    while ep.steps < max_steps and not stop:
        o = ep.obs
        # Field primitives belong to the full field only: COMPASS-waypoint passes the stage goal once and
        # then leaves every step to the policy.
        forced = task.forced_plan(o) if mode == "field" and not plan and hasattr(task, "forced_plan") else None
        if forced and not FIELD_CONTACT and any(k in forced["name"] for k in CONTACT_PRIMITIVES):
            counts["contact_refused"] += 1       # fixed W_k: contact stays with the policy
            forced = None
        if forced:
            # A field primitive, e.g. the gripper term opening over the placement goal after a stage timeout.
            counts["field_primitive"] += 1
            decisions.append({"step": ep.steps, "stage": task.stage().name, "accept": False, "inside_workspace": True,
                              "reason": "field primitive: " + forced["name"], "start": o.p.round(4).tolist(),
                              "geom": geom_id(task.stage()),
                              "corr": np.round(np.asarray(forced["points"], dtype=float), 3).tolist()})
            plan.extend(cartesian_to_joint(ep, o, forced["points"], forced["grippers"], counts))
            plan_src = 2
        if not plan and staged and hasattr(task, "before_query"):
            new = task.before_query(o)
            if new:
                events.extend({"step": ep.steps, "event": e} for e in new)
                if log:
                    log(f"  step {ep.steps}: {', '.join(new)}")
        if not plan and mode == "waypoint":
            stage = task.stage()
            # One hand-over per stage. Tasks re-localise their target before every query, which moves the
            # goal by millimetres; that is the same stage, not a new one. Stages entered after the final
            # release (WAYPOINT_NO_HANDOVER) have a retreat as their goal rather than a hand-over pose, so
            # they get no waypoint move.
            if stage.name not in WAYPOINT_NO_HANDOVER and \
                    (wp_done is None or wp_done[0] != stage.name or np.linalg.norm(stage.goal - wp_done[1]) > 0.04):
                wp_done = (stage.name, stage.goal.copy())
                pts, p = [], o.p.copy()
                for _ in range(12):                          # planner move to the stage goal, over the bumps
                    if np.linalg.norm(p - stage.goal) < 0.025:
                        break
                    seg, _info = correction_path(stage, p, EXEC_HORIZON, budget=1.0)
                    pts.extend(seg)
                    p = seg[-1]
                if pts:
                    counts["waypoint_moves"] += 1
                    decisions.append({"step": ep.steps, "stage": stage.name, "accept": False, "inside_workspace": False,
                                      "reason": "field primitive: waypoint to the stage goal", "start": o.p.round(4).tolist(),
                                      "geom": geom_id(stage), "corr": np.round(np.asarray(pts), 3).tolist()})
                    grip = stage.gripper if stage.gripper is not None else o.cmd_gripper
                    plan.extend(cartesian_to_joint(ep, o, pts, [grip] * len(pts), counts))
                    plan_src = 2
        if not plan:
            stage = task.stage() if staged else None
            prompt = stage.prompt if stage is not None and stage.prompt else ep.instruction
            chunk = np.asarray(client.infer({"observation/image": o.rgb, "observation/wrist_image": o.wrist,
                                             "observation/state": o.state8, "prompt": prompt})["actions"])[:EXEC_HORIZON]
            counts["queries"] += 1
            plan_src = 0
            pos = np.array([ep.kin.fk(a[:7]) for a in chunk])
            if mode == "field":
                dec = chunk_decision(stage, o.p, pos)
                if dec["accept"] and stage.quat is not None and stage.quat_tol > 0:
                    q_end = ep.kin.fk_pose(chunk[-1][:7])[1]
                    q_err = quat_angle(q_end, stage.quat)
                    if q_err > stage.quat_tol:
                        dec.update(accept=False, reason="orientation error", quat_err=round(q_err, 4))
                dec.update(step=ep.steps, stage=stage.name, chunk_end=pos[-1].round(4).tolist(),
                           start=o.p.round(4).tolist(), geom=geom_id(stage), chunk=np.round(pos, 3).tolist())
                if dec["accept"]:
                    counts["accepted_in_workspace" if dec["inside_workspace"] else "accepted_outside"] += 1
                else:
                    counts["rejected"] += 1
                    step_sz = 0.012 if stage.max_step is None else float(stage.max_step)
                    path, cinfo = correction_path(stage, o.p, EXEC_HORIZON, max_step=step_sz)
                    dec["correction"] = cinfo
                    dec["corr"] = np.round(path, 3).tolist()
                    grip = stage.gripper if stage.gripper is not None else o.cmd_gripper
                    chunk = cartesian_to_joint(ep, o, path, [grip] * len(path), counts,
                                               target_quat=stage.quat, rot_step=stage.rot_step)
                    plan_src = 1
                decisions.append(dec)
                if hasattr(task, "on_decision"):
                    task.on_decision(dec)
            elif staged:      # language and waypoint arms: execute unchanged, record the chunk test's verdict
                dec = chunk_decision(stage, o.p, pos)
                would = "" if dec["accept"] else f" (the field would reject: {dec['reason']})"
                decisions.append({"step": ep.steps, "stage": stage.name, "accept": True, "inside_workspace": dec["inside_workspace"],
                                  "reason": "executed unchanged" + would, "start": o.p.round(4).tolist(),
                                  "chunk_end": pos[-1].round(4).tolist(), "geom": geom_id(stage), "chunk": np.round(pos, 3).tolist()})
                counts["would_reject"] += 0 if dec["accept"] else 1
            else:
                decisions.append({"step": ep.steps, "start": o.p.round(4).tolist(), "chunk": np.round(pos, 3).tolist()})
            plan.extend(chunk)
        action = plan.popleft()
        if mode == "field" and hasattr(task, "gripper"):
            # Gripper term of the field: the task may override the gripper channel of any action.
            g = task.gripper(o, float(action[7]))
            if g != float(action[7]):
                counts["gripper_override"] += 1
                action = np.concatenate([np.asarray(action[:7], dtype=float), [g]])
        o, stop = ep.step(action)
        trace["p"].append(o.p.round(4).tolist())
        trace["finger"].append(round(o.finger, 4))
        trace["cmd"].append(o.cmd_gripper)
        trace["src"].append(plan_src)
        if staged:
            new = task.update(o)
            if new:
                events.extend({"step": ep.steps, "event": e} for e in new)
                if log:
                    log(f"  step {ep.steps}: {', '.join(new)}")
                if task.stage_changed():
                    plan.clear()
    return {"status": ep.status, "steps": ep.steps, "counts": dict(counts), "events": events,
            "decisions": decisions, "geoms": geoms, "trace": trace, "wall_s": round(time.time() - t0, 1),
            "extrinsic": np.round(ep.obs.extrinsic, 6).tolist(), "field_contact": FIELD_CONTACT,
            "ledger": task.ledger() if staged else None}


def episode_difficulty(builder, task: str, episode: int):
    """Return the difficulty label of a test episode, or None if it is unavailable.

    The label comes from the benchmark's episode metadata file (the published episode list), not from the
    simulator, and is used for reporting only.
    """
    try:
        rec = builder.metadata_index.get((task, int(episode))) or {}
        return rec.get("difficulty")
    except Exception:
        return None


def save_video(frames, path: Path, fps: int = 20):
    """Write RGB frames to a video file."""
    import imageio
    imageio.mimsave(str(path), frames, fps=fps)


def make_builder(task_name: str, max_steps: int = 1300):
    """Create the benchmark environment builder for the test split with joint-angle actions."""
    return BenchmarkEnvBuilder(env_id=task_name, dataset="test", action_space="joint_angle", gui_render=False,
                               max_steps=max_steps)
