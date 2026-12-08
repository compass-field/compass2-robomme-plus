#!/usr/bin/env python3
"""Cut frames from a run video into one contact sheet.

Usage:
  frames.py <run dir>/ep3_field.mp4 --steps 300,360,372,380 [--crop u0,v0,u1,v1] [--out sheet.jpg]

Without --steps, eight evenly spaced frames are used. The video has one frame per simulation step. The
crop box is in image pixels; the sheet is written as a JPEG.
"""
import argparse

import imageio
import numpy as np
from PIL import Image, ImageDraw

ap = argparse.ArgumentParser()
ap.add_argument("video")
ap.add_argument("--steps")
ap.add_argument("--crop")
ap.add_argument("--out")
ap.add_argument("--cols", type=int, default=4)
args = ap.parse_args()
reader = imageio.get_reader(args.video)
n = reader.count_frames()
steps = [min(int(x), n - 1) for x in args.steps.split(",")] if args.steps else np.linspace(0, n - 1, 8).round().astype(int).tolist()
tiles = []
for i in steps:
    im = Image.fromarray(reader.get_data(i))
    if args.crop:
        im = im.crop(tuple(int(x) for x in args.crop.split(",")))
    im = im.resize((320, 320), Image.NEAREST)
    ImageDraw.Draw(im).text((4, 2), f"step {i}", fill=(255, 255, 0))
    tiles.append(np.array(im))
while len(tiles) % args.cols:
    tiles.append(np.zeros_like(tiles[0]))
rows = [np.concatenate(tiles[k:k + args.cols], 1) for k in range(0, len(tiles), args.cols)]
out = args.out or args.video.replace(".mp4", "_frames.jpg")
Image.fromarray(np.concatenate(rows, 0)).save(out, quality=85)
print(out, "frames", n, "steps", steps)
