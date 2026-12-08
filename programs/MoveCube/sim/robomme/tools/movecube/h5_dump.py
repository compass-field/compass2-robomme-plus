#!/usr/bin/env python3
"""Offline test input: write the Plus layout dump of a released MoveCube-Plus demonstration (no simulator).

The conditioning-video frames of the H5 episode play the role of sim.frames(), the first execution frame the role
of the reset reply, so the compile step (evidence tool + model call) can be checked on all five demonstrations.
Usage: h5_dump.py <h5 file> <episode> <out dump dir>
"""
import json
import sys
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from plus_episode import write_layout_dump  # noqa: E402


def frame(ep, t):
    o = ep[f"timestep_{t}/obs"]
    return {"rgb": o["front_rgb"][()], "wrist": o["wrist_rgb"][()], "depth": o["front_depth"][()].squeeze().astype(float),
            "extrinsic": o["front_camera_extrinsic"][()].astype(float), "eef": o["eef_state"][()].astype(float),
            "finger": float(o["gripper_state"][()][0]), "joints": o["joint_state"][()].astype(float)}


def main():
    f = h5py.File(sys.argv[1], "r")
    e = int(sys.argv[2])
    out = Path(sys.argv[3])
    ep = f[f"episode_{e}"]
    n = len(ep.keys()) - 1
    vid = [t for t in range(n) if bool(ep[f"timestep_{t}/info/is_video_demo"][()])]
    exe = [t for t in range(n) if not bool(ep[f"timestep_{t}/info/is_video_demo"][()])]
    video = []
    for k, t in enumerate(vid):
        fr = frame(ep, t)
        fr["src_index"] = k
        video.append(fr)
    reset = frame(ep, exe[0])
    goal = ep["setup/task_goal"][()][0]
    goal = goal.decode() if isinstance(goal, bytes) else str(goal)
    write_layout_dump(out, video, reset, goal, task="MoveCube", extra={"source": f"h5 episode {e}"})
    print(out, len(video), "video frames")


if __name__ == "__main__":
    main()
