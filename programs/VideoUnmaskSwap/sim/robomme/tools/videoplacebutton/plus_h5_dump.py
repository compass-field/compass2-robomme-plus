#!/usr/bin/env python3
"""Write layout dumps from released RoboMME-Plus demonstrations (H5; VideoPlaceButton, VideoPlaceOrder), for offline checks.

Each released episode becomes a layout dump like the ones the runner writes at a Plus reset (plus_episode.py):
the conditioning-video frames followed by the first execution frame (the frame control starts from), the
front RGB-D of that frame and its region table. The expert's execution is NOT put into the dump; its release
point is written separately to `oracle.json` and is used only to score the compile step offline.

Usage: plus_h5_dump.py <record_dataset_<Task>.h5> <out dir>   (writes <out>/ep<k>/; the task name comes from the file name)
"""
import json
import sys
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from plus_episode import write_layout_dump  # noqa: E402


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    f = h5py.File(src, "r")
    task = src.stem.replace("record_dataset_", "")
    for e in sorted(f, key=lambda k: int(k.split("_")[1])):
        g = f[e]
        n = len([k for k in g if k.startswith("timestep_")])
        T = [g[f"timestep_{t}"] for t in range(n)]
        nv = sum(bool(x["info/is_video_demo"][()]) for x in T)
        frames = []
        for x in T[:nv + 1]:          # video frames + the first execution frame
            frames.append({"rgb": x["obs/front_rgb"][()], "depth": x["obs/front_depth"][()].squeeze(),
                           "wrist": x["obs/wrist_rgb"][()],
                           "eef": x["obs/eef_state"][()].astype(float), "gripper": x["obs/gripper_state"][()].astype(float),
                           "joints": x["obs/joint_state"][()].astype(float),
                           "extrinsic": x["obs/front_camera_extrinsic"][()].astype(float)})
        goal = g["setup/task_goal"][0].decode()
        d = out / f"ep{e.split('_')[1]}"
        meta = write_layout_dump(d, frames[:-1], frames[-1], goal, extra={"source": f"{src.name}:{e}",
                                                                           "difficulty": g["setup/difficulty"][()].decode()},
                                 task=task)
        # Oracle release (validation only, never shown to the compile step): TCP xy when the expert opened the gripper.
        rel, closed = None, False
        for x in T[nv + 1:]:
            w = float(x["obs/gripper_state"][()][0])
            closed = closed or w < 0.03
            if closed and w > 0.03:
                rel = x["obs/eef_state"][()][:3].astype(float).round(4).tolist()
                closed = False
        (d / "oracle.json").write_text(json.dumps({"release_tcp": rel}))
        print(e, meta["n_reset_frames"], goal, "oracle release", rel, flush=True)


if __name__ == "__main__":
    main()
