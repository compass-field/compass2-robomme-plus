#!/usr/bin/env python3
"""A PlusSim-like object that replays a released RoboMME-Plus demonstration (H5), for offline checks only.

reset/observe return the first execution frame, frames() serves the conditioning video, step() ignores the action
and returns the demonstration's next execution frame (open loop; the episode ends after the last one). The packets
carry the same observation keys as the Plus packets (front/wrist RGB-D, extrinsics, intrinsics, joints, TCP,
gripper), so plus_episode.parse_packet and the evidence tools see what they see in a Plus start. No simulator, no
start; the demonstration's subgoal annotations are returned separately by `oracle()` for scoring only.

Usage (library): DemoSim(h5_path, episode).
"""
from __future__ import annotations

import h5py
import numpy as np

OBS = ("front_rgb", "front_depth", "wrist_rgb", "wrist_depth", "joint_state", "eef_state", "gripper_state",
       "front_camera_extrinsic", "wrist_camera_extrinsic")


def _s(v):
    v = v[()] if hasattr(v, "shape") else v
    return v.decode() if isinstance(v, bytes) else str(v)


class DemoSim:
    def __init__(self, h5_path, episode: int, step_limit: int | None = None):
        self.f = h5py.File(h5_path, "r")
        self.g = self.f[f"episode_{episode}"]
        n = len([k for k in self.g if k.startswith("timestep_")])
        self.T = [self.g[f"timestep_{t}"] for t in range(n)]
        self.nv = sum(bool(x["info/is_video_demo"][()]) for x in self.T)
        self.goal = _s(self.g["setup/task_goal"][0])
        self.K = {"front_camera_intrinsic": self.g["setup/front_camera_intrinsic"][()],
                  "wrist_camera_intrinsic": self.g["setup/wrist_camera_intrinsic"][()]}
        self.difficulty = _s(self.g["setup/difficulty"])
        self.step_limit = step_limit or 10 ** 6
        self.k = self.nv

    def status(self):
        return {"backend": "demo replay", "frames": len(self.T), "video": self.nv}

    def _packet(self, t, extra=None):
        x = self.T[t]
        o = {k: x[f"obs/{k}"][()] for k in OBS}
        o.update(self.K)
        p = {"obs": o, "task_goal": self.goal, "max_control_steps": self.step_limit}
        p.update(extra or {})
        return p

    def reset(self, **kw):
        self.k = self.nv
        return self._packet(self.k, {"terminated": False, "truncated": False, "status": "ongoing"})

    def observe(self):
        return self._packet(self.k, {"terminated": False, "truncated": False, "status": "ongoing"})

    def frames(self, start, count):
        idx = range(start, min(self.nv, start + min(count, 64)))
        return {"frames": [dict(self._packet(k), frame_index=k) for k in idx]}

    def step(self, action):
        self.k = min(self.k + 1, len(self.T) - 1)
        end = self.k >= len(self.T) - 1
        return self._packet(self.k, {"terminated": end, "truncated": False, "status": "success" if end else "ongoing"})

    def exec_packets(self):
        for t in range(self.nv, len(self.T)):
            yield t - self.nv, self._packet(t)

    def oracle(self):
        """Execution-step annotations: [(step, simple subgoal, grounded subgoal, tcp xyz, finger)] at changes."""
        out, last = [], None
        for t in range(self.nv, len(self.T)):
            x = self.T[t]
            s = (_s(x["info/simple_subgoal"]), _s(x["info/grounded_subgoal"]))
            if s[0] != (last or ("",))[0]:
                out.append((t - self.nv, s[0], s[1], x["obs/eef_state"][()][:3].astype(float).round(3).tolist(),
                            float(x["obs/gripper_state"][()][0])))
            last = s
        return out

    def close(self):
        pass
