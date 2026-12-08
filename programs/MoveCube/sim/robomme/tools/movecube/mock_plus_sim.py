#!/usr/bin/env python3
"""Offline test harness: a PlusSim-like MoveCube scene built in ManiSkill (NOT the Plus simulator; free, uncounted).

The mock serves
  - frames(): the conditioning video of a released Plus demonstration (H5, as recorded), so the compile step runs on
    the real video;
  - reset()/step(): a ManiSkill scene of our own making with the execution layout of that demonstration (cube,
    target disk, ramp, ball, hand tools, pivoted cue of similar colours and sizes; positions from the demonstration's
    released metadata, harness side only), a Panda with the RoboMME cameras and pd_joint_pos control.
Physics, shapes and the success check are ours (cube centre within SUCCESS_R of the target centre and at rest), so
the mock tests the pipeline (perception, policy grasps, channel stages, IK, trials, records), not the Plus physics.
Ball and cue get a second trial: once the cube has moved and come to rest (or 200 steps after the ball is let go /
the cue moved) without success, the scene and robot are reset once.

Usage: mock_plus_sim.py <demo episode 0-4> <out dir> [--no-video] [--opts JSON]
"""
from __future__ import annotations

import json
import os
import math
import sys
from pathlib import Path

import h5py
import numpy as np
import sapien
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

import gymnasium as gym  # noqa: E402
from mani_skill.envs.sapien_env import BaseEnv  # noqa: E402
from mani_skill.sensors.camera import CameraConfig  # noqa: E402
from mani_skill.utils import sapien_utils  # noqa: E402
from mani_skill.utils.registration import register_env  # noqa: E402
from mani_skill.utils.scene_builder.table import TableSceneBuilder  # noqa: E402

H5 = os.environ.get("ROBOMME_PLUS_MC_H5", "./demos/h5/record_dataset_MoveCube.h5")
META = os.environ.get("ROBOMME_PLUS_MC_META", "./demos/metadata/train/record_dataset_MoveCube_metadata.json")
SUCCESS_R = 0.035
LIMITS = {0: 1276, 1: 2083, 2: 1387, 3: 883, 4: 733}
FAR = [5.0, 5.0, 0.5]

RED = [212, 4, 4]
PURPLE = [165, 70, 215]
YELLOW = [235, 195, 25]
RAMP = [106, 158, 185]
TEAL = [25, 95, 100]
GREY = [167, 175, 185]
SALMON = [235, 95, 70]
SLATE = [65, 82, 98]
TAN = [195, 150, 85]
TIP = [40, 150, 185]
PIVOT = [65, 100, 118]


def mat(rgb):
    return sapien.render.RenderMaterial(base_color=[c / 255 for c in rgb] + [1.0], roughness=0.9, specular=0.0)


def yawq(a):
    return [math.cos(a / 2), 0, 0, math.sin(a / 2)]


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]


LAYOUT = {}


@register_env("MCPlusMock-v0", max_episode_steps=100000)
class MCPlusMock(BaseEnv):
    SUPPORTED_ROBOTS = ["panda_wristcam"]

    def __init__(self, *args, robot_uids="panda_wristcam", **kwargs):
        self.L = LAYOUT["layout"]
        super().__init__(*args, robot_uids=robot_uids, **kwargs)

    @property
    def _default_sensor_configs(self):
        pose = sapien_utils.look_at(eye=[0.3, 0, 0.4], target=[0, 0, -0.2])
        return [CameraConfig("base_camera", pose, 256, 256, np.pi / 2, 0.01, 100)]

    @property
    def _default_human_render_camera_configs(self):
        pose = sapien_utils.look_at(eye=[0.3, 0, 0.4], target=[0, 0, -0.2])
        return CameraConfig("render_camera", pose, 256, 256, np.pi / 2, 0.01, 100)

    def _load_agent(self, options):
        super()._load_agent(options, sapien.Pose(p=[-0.615, 0, 0]))

    def _load_scene(self, options):
        L = self.L
        self.table_scene = TableSceneBuilder(self, robot_init_qpos_noise=0)
        self.table_scene.build()
        b = self.scene.create_actor_builder()
        b.add_box_collision(half_size=[0.02] * 3)
        b.add_box_visual(half_size=[0.02] * 3, material=mat(RED))
        self.cube = b.build(name="cube")
        b = self.scene.create_actor_builder()
        for r, c, h in ((0.025, PURPLE, 0.001), (0.019, [245, 245, 245], 0.0015), (0.012, PURPLE, 0.002), (0.006, [245, 245, 245], 0.0025)):
            b.add_cylinder_visual(radius=r, half_length=h, material=mat(c), pose=sapien.Pose(q=[0.7071068, 0, 0.7071068, 0]))
        self.target = b.build_kinematic(name="target")
        # ball
        b = self.scene.create_actor_builder()
        r = L["ball_radius"]
        dens = L["ball_mass"] / (4 / 3 * math.pi * r ** 3)
        b.add_sphere_collision(radius=r, density=dens)
        b.add_sphere_visual(radius=r, material=mat(YELLOW))
        self.ball = b.build(name="ball")
        # ramp slab
        b = self.scene.create_actor_builder()
        self.ramp_half = [L["ramp_length_m"] / 2, L["ramp_width_m"] / 2, 0.006]
        b.add_box_collision(half_size=self.ramp_half)
        b.add_box_visual(half_size=self.ramp_half, material=mat(RAMP))
        self.ramp = b.build_kinematic(name="ramp")
        # hand tools (local x from the handle toward the head)
        self.tools = {}
        for name in ("hook", "poke", "scoop"):
            tp = L["tool_params"][name] if name in L["tool_params"] else {"tool_length_m": 0.3, "handle_half_size_m": [0.028, 0.012, 0.012]}
            hh = tp["handle_half_size_m"]
            ln = tp["tool_length_m"]
            b = self.scene.create_actor_builder()
            b.add_box_collision(half_size=hh, density=600)
            b.add_box_visual(half_size=hh, material=mat(TEAL))
            sl = (ln - hh[0]) / 2
            sp = sapien.Pose(p=[hh[0] + sl, 0, -hh[2] + 0.005], q=[1, 0, 0, 0])
            b.add_box_collision(pose=sp, half_size=[sl, 0.004, 0.004], density=300)
            b.add_box_visual(pose=sp, half_size=[sl, 0.004, 0.004], material=mat(GREY))
            end = hh[0] + ln
            if name == "poke":
                rr = tp.get("ball_radius_m", 0.013)
                b.add_sphere_collision(pose=sapien.Pose(p=[end + rr * 0.6, 0, -hh[2] + rr]), radius=rr, density=300)
                b.add_sphere_visual(pose=sapien.Pose(p=[end + rr * 0.6, 0, -hh[2] + rr]), radius=rr, material=mat(SALMON))
            elif name == "hook":
                s = tp.get("hook_head_scale", 1.0)
                bar = [0.006, 0.035 * s, 0.006]
                bp = sapien.Pose(p=[end, bar[1] - 0.004, -hh[2] + 0.006])
                b.add_box_collision(pose=bp, half_size=bar, density=300)
                b.add_box_visual(pose=bp, half_size=bar, material=mat(SALMON))
                rp = sapien.Pose(p=[end - 0.012, 2 * bar[1] - 0.01, -hh[2] + 0.006])
                b.add_box_collision(pose=rp, half_size=[0.012, 0.006, 0.006], density=300)
                b.add_box_visual(pose=rp, half_size=[0.012, 0.006, 0.006], material=mat(SALMON))
            else:
                pl, pw = tp.get("pan_length_m", 0.07), tp.get("pan_width_m", 0.06)
                pp = sapien.Pose(p=[end + pl / 2, 0, -hh[2] + 0.002])
                b.add_box_collision(pose=pp, half_size=[pl / 2, pw / 2, 0.002], density=300)
                b.add_box_visual(pose=pp, half_size=[pl / 2, pw / 2, 0.002], material=mat(SALMON))
                for dy in (-pw / 2, pw / 2):
                    rp = sapien.Pose(p=[end + pl / 2, dy, -hh[2] + 0.009])
                    b.add_box_collision(pose=rp, half_size=[pl / 2, 0.002, 0.008], density=300)
                    b.add_box_visual(pose=rp, half_size=[pl / 2, 0.002, 0.008], material=mat(GREY))
                rp = sapien.Pose(p=[end + 0.002, 0, -hh[2] + 0.009])
                b.add_box_collision(pose=rp, half_size=[0.002, pw / 2, 0.008], density=300)
                b.add_box_visual(pose=rp, half_size=[0.002, pw / 2, 0.008], material=mat(GREY))
            self.tools[name] = b.build(name=name)
        # cue: fixed pivot block, revolute about z, prismatic along the stick
        ab = self.scene.create_articulation_builder()
        root = ab.create_link_builder()
        root.set_name("cue_base")
        root.add_box_visual(pose=sapien.Pose(p=[0, 0, 0.0225]), half_size=[0.02, 0.02, 0.0225], material=mat(PIVOT))
        rot = ab.create_link_builder(root)
        rot.set_name("cue_rot")
        rot.add_sphere_visual(radius=0.001, material=mat(PIVOT))
        rot.set_joint_name("cue_yaw")
        rot.set_joint_properties(type="revolute", limits=[[-10, 10]], pose_in_parent=sapien.Pose(q=[0.7071068, 0, -0.7071068, 0]),
                                 pose_in_child=sapien.Pose(q=[0.7071068, 0, -0.7071068, 0]), friction=0.02, damping=0.1)
        stick = ab.create_link_builder(rot)
        stick.set_name("cue_stick")
        front, go = L["cue_front_m"], L["cue_grip_offset_m"] + 0.006
        rear = go + 0.03
        sp = sapien.Pose(p=[(front - rear) / 2, 0, 0.027])
        stick.add_box_collision(pose=sp, half_size=[(front + rear) / 2, 0.006, 0.006], density=500)
        stick.add_box_visual(pose=sp, half_size=[(front + rear) / 2, 0.006, 0.006], material=mat(TAN))
        stick.add_sphere_visual(pose=sapien.Pose(p=[front, 0, 0.027]), radius=0.008, material=mat(TIP))
        stick.add_box_collision(pose=sapien.Pose(p=[-go, 0, 0.08]), half_size=[0.03, 0.0125, 0.05], density=300)
        stick.add_box_visual(pose=sapien.Pose(p=[-go, 0, 0.08]), half_size=[0.03, 0.0125, 0.05], material=mat(SLATE))
        stick.set_joint_name("cue_slide")
        stick.set_joint_properties(type="prismatic", limits=[[-0.10, 0.14]], pose_in_parent=sapien.Pose(), pose_in_child=sapien.Pose(),
                                   friction=0.05, damping=0.5)
        ab.initial_pose = sapien.Pose(p=FAR)
        self.cue = ab.build(name="cue", fix_root_link=True)

    def _initialize_episode(self, env_idx, options):
        with torch.device(self.device):
            self.table_scene.initialize(env_idx)
            qpos = np.array([0.0, 0, 0, -np.pi / 2, 0, np.pi / 2, np.pi / 4, 0.04, 0.04], dtype=np.float32)
            self.agent.reset(qpos)
            self.place()

    def place(self):
        L, avail = self.L, LAYOUT["avail"]
        c = L["cube_xyz"]
        self.cube.set_pose(sapien.Pose(p=[c[0], c[1], 0.02]))
        t = L["target_xyz"]
        self.target.set_pose(sapien.Pose(p=[t[0], t[1], 0.0]))
        self.ball.set_pose(sapien.Pose(p=L["ball_rest_xyz"] if "ball" in avail else FAR))
        g = math.radians(L["ramp_grade_deg"])
        h = math.radians(L["ramp_heading_deg"])
        up = math.radians(L["ramp_heading_deg"]) + math.pi
        toe = np.array(L["ramp_toe_xyz"][:2])
        hl = L["ramp_length_m"] / 2
        cxy = toe + hl * math.cos(g) * np.array([math.cos(up), math.sin(up)])
        cz = hl * math.sin(g) - 0.006 * math.cos(g)
        q = qmul(yawq(up), [math.cos(-g / 2), 0, math.sin(-g / 2), 0])
        self.ramp.set_pose(sapien.Pose(p=[cxy[0], cxy[1], cz], q=q) if "ball" in avail else sapien.Pose(p=[7.0, 7.0, 0.1]))
        for name, a in self.tools.items():
            if name in avail:
                p, yaw = L["tool_poses"][name]
                a.set_pose(sapien.Pose(p=[p[0], p[1], 0.012], q=yawq(math.radians(yaw))))
            else:
                a.set_pose(sapien.Pose(p=[6.0 + len(name), 6.0, 0.1]))
        if "cue" in avail:
            pv = L["cue_pivot_xyz"]
            self.cue.set_root_pose(sapien.Pose(p=[pv[0], pv[1], 0.0]))
            self.cue.set_qpos(torch.tensor([[math.radians(L["cue_park_deg"]), 0.0]]))
            self.cue.set_qvel(torch.zeros(1, 2))
        else:
            self.cue.set_root_pose(sapien.Pose(p=FAR))

    def evaluate(self):
        return {}

    def compute_dense_reward(self, obs, action, info):
        return torch.zeros(1)

    def compute_normalized_dense_reward(self, obs, action, info):
        return torch.zeros(1)


def _np(x):
    if hasattr(x, "cpu"):
        x = x.cpu().numpy()
    return np.asarray(x)


class MockPlusSim:
    def __init__(self, episode: int):
        self.e = episode
        meta = json.load(open(META))["records"][episode]
        sp = meta["scene_parameters"]
        LAYOUT["layout"] = sp["layouts"]["execution"]
        LAYOUT["avail"] = sp["available_methods"]["execution"]
        self.method = sp["method"]
        self.limit = LIMITS[episode]
        self.env = gym.make("MCPlusMock-v0", obs_mode="rgb+depth", control_mode="pd_joint_pos", render_mode=None,
                            sim_backend="cpu", sensor_configs=dict(width=256, height=256))
        self.u = self.env.unwrapped
        f = h5py.File(H5, "r")
        ep = f[f"episode_{episode}"]
        n = len(ep.keys()) - 1
        self.video_ts = [t for t in range(n) if bool(ep[f"timestep_{t}/info/is_video_demo"][()])]
        self.h5ep = ep
        g = ep["setup/task_goal"][()][0]
        self.goal = g.decode() if isinstance(g, bytes) else str(g)
        self.trial, self.k, self.last = 1, 0, None
        self.log = []

    def status(self):
        return {"backend": "mock MoveCube-Plus scene (ManiSkill, offline test)", "episode": self.e}

    def _packet(self, obs, extra=None):
        sd, spm = obs["sensor_data"], obs["sensor_param"]
        tcp = self.u.agent.tcp.pose
        p = _np(tcp.p).reshape(-1)
        q = _np(tcp.q).reshape(-1)
        from transforms3d.euler import quat2euler
        rpy = np.array(quat2euler(q, "sxyz"))
        qpos = _np(self.u.agent.robot.get_qpos()).reshape(-1)
        pk = {"obs": {"front_rgb": _np(sd["base_camera"]["rgb"])[0].astype(np.uint8),
                      "front_depth": _np(sd["base_camera"]["depth"])[0].astype(np.int16),
                      "wrist_rgb": _np(sd["hand_camera"]["rgb"])[0].astype(np.uint8),
                      "joint_state": qpos[:7].astype(np.float32), "eef_state": np.r_[p, rpy],
                      "gripper_state": qpos[7:9].astype(np.float32),
                      "front_camera_extrinsic": _np(spm["base_camera"]["extrinsic_cv"])[0]},
              "task_goal": self.goal, "max_control_steps": self.limit, "trial": self.trial}
        pk.update(extra or {})
        return pk

    def reset(self, policy_revision=None, seed=None, episode=None):
        obs, _ = self.env.reset(seed=0)
        for _ in range(5):
            obs, *_ = self.env.step(self._hold())
        self.k = 0
        self.cube0 = _np(self.u.cube.pose.p).reshape(-1).copy()
        self.moved, self.still, self.since = False, 0, None
        self.last = self._packet(obs, {"terminated": False, "truncated": False, "status": "ongoing"})
        return self.last

    def _hold(self):
        q = _np(self.u.agent.robot.get_qpos()).reshape(-1)
        return np.r_[q[:7], 1.0]

    def observe(self):
        return self.last

    def frames(self, start, count):
        idx = range(start, min(len(self.video_ts), start + min(count, 64)))
        out = []
        for k in idx:
            o = self.h5ep[f"timestep_{self.video_ts[k]}/obs"]
            out.append({"obs": {"front_rgb": o["front_rgb"][()], "front_depth": o["front_depth"][()].squeeze(),
                                "wrist_rgb": o["wrist_rgb"][()], "joint_state": o["joint_state"][()],
                                "eef_state": o["eef_state"][()], "gripper_state": o["gripper_state"][()],
                                "front_camera_extrinsic": o["front_camera_extrinsic"][()]}, "frame_index": k})
        return {"frames": out}

    def step(self, action):
        a = np.asarray(action, dtype=np.float32).copy()
        obs, _, _, _, _ = self.env.step(a)
        self.k += 1
        c = _np(self.u.cube.pose.p).reshape(-1)
        v = float(np.linalg.norm(_np(self.u.cube.linear_velocity).reshape(-1)))
        tgt = np.asarray(self.u.L["target_xyz"][:2])
        on = float(np.linalg.norm(c[:2] - tgt)) < SUCCESS_R and c[2] < 0.03
        if self.k % 20 == 0:                       # mock-only debugging record (never seen by the controller)
            self.log.append({"gt_step": self.k, "cube": c.round(4).tolist(), "target": np.round(tgt, 4).tolist()})
        if np.linalg.norm(c[:2] - self.cube0[:2]) > 0.01:
            self.moved = True
        self.still = self.still + 1 if v < 0.003 else 0
        status, term = "ongoing", False
        if on and self.still >= 15:
            status, term = "success", True
        elif self.moved and self.still >= 25 and not on and self.method in ("ball", "cue"):
            if self.trial == 1:
                self.log.append({"trial": 1, "step": self.k, "cube_end": c.round(4).tolist()})
                self.trial = 2
                obs, _ = self.env.reset(seed=0)
                for _ in range(5):
                    obs, *_ = self.env.step(self._hold())
                self.moved, self.still = False, 0
                self.k = 0
            else:
                status, term = "fail", True
        if self.k >= self.limit:
            status, term = ("success" if on else "timeout"), True
        self.last = self._packet(obs, {"terminated": term, "truncated": False, "status": status, "success": status == "success"})
        return self.last

    def close(self):
        self.env.close()


if __name__ == "__main__":
    args = sys.argv[1:]
    video = "--no-video" not in args
    args = [a for a in args if a != "--no-video"]
    opts = {}
    if "--opts" in args:
        i = args.index("--opts")
        opts = json.loads(args[i + 1])
        del args[i:i + 2]
    e, out = int(args[0]), Path(args[1])
    sim = MockPlusSim(e)
    from plus_run_mc import run_plus_episode
    rec = run_plus_episode(sim, out, reset_kwargs={"policy_revision": "mock", "episode": e}, video=video, opts=opts)
    (out / "mock_log.json").write_text(json.dumps(sim.log))
    print("RESULT", e, rec.get("status"), rec.get("steps"), rec.get("error"), json.dumps(sim.log))
