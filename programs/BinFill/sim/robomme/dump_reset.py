#!/usr/bin/env python3
"""Write the layout dump of RoboMME episodes: everything an episode provides at reset, before the first action.

The layout dump is the input of the compile step. Per episode, it writes into <out>/<task>/ep<id>/:
  meta.json       instruction paraphrases, difficulty, state, camera parameters, frame counts
  front.png       last front RGB at reset (the frame control starts from)
  wrist.png       last wrist RGB at reset
  depth.npy       last front depth (as provided by the benchmark)
  demo_XXX.png    evenly sampled front frames of the pre-episode demonstration, if any
  demo_sheet.png  contact sheet of those frames, each labelled with its index
  demo.npz        every demonstration frame with the robot's readings (eef, gripper, joints), if any
  regions.json, regions.txt, overlay.png   the region table of the reset frame (see perception.py)
Only observation fields are written; evaluator info and simulator state are not.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

# The RoboMME policy repository provides the benchmark wrappers and the websocket policy client.
if os.environ.get("ROBOMME_POLICY_REPO"):
    sys.path.insert(0, os.path.join(os.environ["ROBOMME_POLICY_REPO"], "examples", "robomme"))
from robomme.robomme_env import *  # noqa: F401,F403
from robomme.env_record_wrapper import BenchmarkEnvBuilder

from perception import describe as describe_regions, detect_regions, overlay


def arr(x):
    """Convert a tensor or array-like to a NumPy array."""
    if hasattr(x, "cpu"):
        x = x.cpu().numpy()
    return np.asarray(x)


def describe(obs):
    """Summarise the observation dict: length, shape and dtype of every field."""
    out = {}
    for k, v in obs.items():
        if isinstance(v, (list, tuple)):
            first = arr(v[0]) if len(v) else None
            out[k] = {"len": len(v), "shape": None if first is None else list(first.shape),
                      "dtype": None if first is None else str(first.dtype)}
        else:
            a = arr(v)
            out[k] = {"shape": list(a.shape), "dtype": str(a.dtype)}
    return out


def sheet(frames, idx, cols=6, scale=1):
    """Tile frames into one contact sheet, each labelled with its frame index."""
    h, w = frames[0].shape[:2]
    rows = (len(frames) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * w * scale, rows * h * scale), "black")
    for n, (f, i) in enumerate(zip(frames, idx)):
        im = Image.fromarray(f).resize((w * scale, h * scale), Image.NEAREST)
        ImageDraw.Draw(im).text((4, 2), str(i), fill=(255, 255, 0))
        canvas.paste(im, ((n % cols) * w * scale, (n // cols) * h * scale))
    return canvas


def main():
    """Parse the arguments and write the layout dump of every listed episode."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--episodes", required=True, help="e.g. 0-4 or 0,3,7")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--demo-frames", type=int, default=24)
    ap.add_argument("--action-space", default="joint_angle")
    args = ap.parse_args()
    eps = []
    for part in args.episodes.split(","):
        a, _, b = part.partition("-")
        eps.extend(range(int(a), int(b or a) + 1))
    builder = BenchmarkEnvBuilder(env_id=args.task, dataset="test", action_space=args.action_space,
                                  gui_render=False, max_steps=1300)
    for ep in eps:
        env = builder.make_env_for_episode(ep, include_front_depth=True, include_front_camera_extrinsic=True,
                                           include_front_camera_intrinsic=True)
        obs, info = env.reset()
        d = args.out / args.task / f"ep{ep}"
        d.mkdir(parents=True, exist_ok=True)
        front = [arr(f) for f in obs["front_rgb_list"]]
        goal = info["task_goal"]
        meta = {"task": args.task, "episode": ep, "difficulty": (builder.metadata_index.get((args.task, ep)) or {}).get("difficulty") if hasattr(builder, "metadata_index") else None,
                "task_goal": goal if isinstance(goal, list) else [goal], "obs": describe(obs),
                "n_reset_frames": len(front)}
        for k, v in obs.items():
            last = arr(v[-1]) if isinstance(v, (list, tuple)) and len(v) else None
            if last is not None and last.size <= 32:
                meta[k + "_last"] = last.tolist()
        Image.fromarray(front[-1]).save(d / "front.png")
        Image.fromarray(arr(obs["wrist_rgb_list"][-1])).save(d / "wrist.png")
        for k in obs:
            if "depth" in k and "front" in k:
                np.save(d / "depth.npy", arr(obs[k][-1]))
        if len(front) > 1:
            # The robot's own readings during the demonstration are observations too (the finger opening
            # distinguishes a grasp from a push), so they are kept next to the frames.
            np.savez_compressed(d / "demo.npz", rgb=np.stack(front),
                                depth=np.stack([arr(x).squeeze() for x in obs["front_depth_list"]]),
                                eef=np.stack([arr(x) for x in obs["eef_state_list"]]),
                                gripper=np.stack([arr(x) for x in obs["gripper_state_list"]]),
                                joints=np.stack([arr(x) for x in obs["joint_state_list"]]))
            idx = np.unique(np.linspace(0, len(front) - 1, args.demo_frames).round().astype(int))
            for i in idx:
                Image.fromarray(front[i]).save(d / f"demo_{i:04d}.png")
            sheet([front[i] for i in idx], idx).save(d / "demo_sheet.png")
            meta["demo_indices"] = idx.tolist()
        regions = detect_regions(front[-1], np.load(d / "depth.npy"), arr(obs["front_camera_extrinsic_list"][-1]))
        (d / "regions.json").write_text(json.dumps([r.to_json() for r in regions], indent=1))
        (d / "regions.txt").write_text(describe_regions(regions) + "\n")
        overlay(front[-1], regions).save(d / "overlay.png")
        (d / "meta.json").write_text(json.dumps(meta, indent=1))
        print(f"{args.task} ep{ep} {meta['difficulty']} frames={len(front)} goal={meta['task_goal'][0]!r}", flush=True)
        env.close()
    print("DUMP_DONE")


if __name__ == "__main__":
    main()
