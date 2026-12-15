"""Tool-tip robot support for `runtime.py`, for tasks whose robot carries a rigid tool instead of a gripper.

`runtime.Kinematics` models the gripper Panda (9 joints) and `runtime.Episode.step` reads a gripper
channel; the tool robot has 7 joints and no gripper (the Plus interface table names its native command:
7 joint values). This module subclasses both:

- ToolKinematics: FK/IK from the benchmark's tool planner model (link panda_hand_tcp is the tool tip).
  calibrate() measures the offset between FK and eef_state per episode from observations only; it is
  logged as fk_offset in every run record.
- ToolEpisode: accepts 7- or 8-D actions (the environment receives the first 7) and reports a finger
  opening of 0 (the tool robot reports gripper_state [0, 0], which is also what the policy receives in the
  benchmark's own evaluation).

The planner class imported below is the benchmark library's name for this robot model.

`runtime.run_episode` and `runtime.cartesian_to_joint` are reused unchanged.
"""
from __future__ import annotations

import numpy as np

import runtime
from runtime import Episode, Kinematics, arr
from mani_skill.examples.motionplanning.panda.motionplanner_stick import PandaStickMotionPlanningSolver


class ToolKinematics(Kinematics):
    """Forward and inverse kinematics of the tool tip, with the same interface as `Kinematics`."""

    def __init__(self, env):  # noqa: D401 - same interface as Kinematics
        u = env.unwrapped
        solver = PandaStickMotionPlanningSolver(env, debug=False, vis=False, base_pose=u.agent.robot.pose,
                                                visualize_target_grasp_pose=False, print_env_info=False)
        self.pl = solver.planner
        self.model = self.pl.pinocchio_model
        self.link = self.pl.move_group_link_id
        base = arr(u.agent.robot.pose.raw_pose).reshape(-1)
        self.base_p, self.base_q = base[:3], base[3:]
        self.offset = np.zeros(3)

    def fk_pose(self, q7):
        """Return the tool-tip position (world frame) and orientation (base frame) for 7 joint angles."""
        self.model.compute_forward_kinematics(np.asarray(q7, dtype=np.float64)[:7])
        pose = np.asarray(self.model.get_link_pose(self.link))
        return self._rot(self.base_q) @ pose[:3] + self.base_p, pose[3:]

    def ik(self, p_world, quat_base, seed_q7):
        """Solve IK for the tool tip; return the 7 joint angles closest to the seed, or None."""
        target = np.asarray(p_world) - self.offset
        goal = np.concatenate([self._rot(self.base_q).T @ (target - self.base_p), quat_base])
        seed = np.asarray(seed_q7, dtype=np.float64)[:7]
        status, sols = self.pl.IK(goal, seed)
        if status != "Success" or len(sols) == 0:
            return None
        return np.asarray(min(sols, key=lambda s: np.max(np.abs(np.asarray(s[:7]) - seed)))[:7])


class ToolEpisode(Episode):
    """Episode of the tool robot: 7-D joint actions and no gripper channel."""

    def __init__(self, builder, episode: int, client, video: bool = True):
        self.env = builder.make_env_for_episode(episode, **runtime.OBS_FLAGS)
        self.client, self.video = client, video
        self.frames, self.status, self.steps = [], "ongoing", 0
        self.cmd_gripper = 0.0
        obs, info = self.env.reset()
        goal = info["task_goal"]
        self.instruction = goal[0] if isinstance(goal, list) else goal
        self.reset_obs = obs
        self.n_reset_frames = len(obs["front_rgb_list"])
        self.obs = self._pack(obs)
        self.kin = ToolKinematics(self.env)
        self.fk_offset = self.kin.calibrate(self.obs.q, self.obs.p)
        self.home_quat = self.kin.fk_pose(self.obs.q)[1].copy()
        self.restore_orientation = True

    def step(self, action):
        """Execute one action; only the first 7 entries (joint angles) are passed to the environment."""
        action = np.asarray(action, dtype=np.float64).reshape(-1)
        obs, _, terminated, truncated, info = self.env.step(action[:7])
        self.steps += 1
        self.status = info.get("status", "unknown")
        self.obs = self._pack(obs)
        return self.obs, bool(terminated or truncated)
