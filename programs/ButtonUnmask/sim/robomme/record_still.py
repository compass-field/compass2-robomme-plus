#!/usr/bin/env python3
"""Hold the robot still and record the first steps of episodes, as material for in-episode image predicates.

Usage:
  record_still.py --task PickHighlight --episodes 0,2 --steps 120 --out <dir>

Writes <out>/<task>_ep<id>_still.png (eight sampled frames) and .npz (RGB and depth of every step), and
prints the region table detected at reset. Inspect the frames before writing an image rule.
"""
import argparse
import os

import numpy as np
from PIL import Image

from perception import describe, detect_regions
from runtime import Episode, make_builder

ap = argparse.ArgumentParser()
ap.add_argument("--task", required=True)
ap.add_argument("--episodes", required=True)
ap.add_argument("--steps", type=int, default=120)
ap.add_argument("--out", required=True)
args = ap.parse_args()
builder = make_builder(args.task)
for ep_id in [int(x) for x in args.episodes.split(",")]:
    if os.environ.get("COMPASS_ROBOT") == "stick":
        from stick_runtime import StickEpisode as EpisodeCls
    else:
        EpisodeCls = Episode
    ep = EpisodeCls(builder, ep_id, client=None, video=True)
    print(f"== ep{ep_id}: {ep.instruction}\n{describe(detect_regions(ep.obs.rgb, ep.obs.depth, ep.obs.extrinsic))}", flush=True)
    hold = np.concatenate([ep.obs.q, [1.0]])
    depths = [ep.obs.depth.squeeze()]
    for _ in range(args.steps):
        o, stop = ep.step(hold)
        depths.append(o.depth.squeeze())
        if stop:
            break
    idx = np.unique(np.linspace(0, len(ep.frames) - 1, 8).round().astype(int))
    frames = [np.array(Image.fromarray(ep.frames[i]).resize((384, 384), Image.NEAREST)) for i in idx]
    while len(frames) < 8:
        frames.append(frames[-1])
    Image.fromarray(np.concatenate([np.concatenate(frames[:4], 1), np.concatenate(frames[4:], 1)], 0)).save(
        f"{args.out}/{args.task}_ep{ep_id}_still.png")
    np.savez_compressed(f"{args.out}/{args.task}_ep{ep_id}_still.npz", rgb=np.stack(ep.frames), depth=np.stack(depths))
    print(f"   frames sampled at steps {idx.tolist()}", flush=True)
    ep.close()
