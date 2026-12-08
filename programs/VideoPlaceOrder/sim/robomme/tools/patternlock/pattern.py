#!/usr/bin/env python3
"""Fit the PatternLock node grid to the reset regions and read the demonstrated pattern from the demonstration.

Evidence tools of the compile step. The task field reuses the grid fit and the red-pixel count at run time.

Only observations are read (front RGB, front depth, camera extrinsic, the reset region table).

Grid (PatternLock.py:187-234): n x n flat grey/white disks (radius 0.02 m, centre z 0.01), n in {3, 4, 5},
spacing 0.1 m, node index = row * n + col with row along world +x (image top -> bottom) and col along
world +y (image left -> right). The spacing and the n x n structure are layout constants from the source;
the grid offset is fitted to the detected disks (the arm may hide one or two disks at reset).

Pattern from the demonstration, two independent trackers over the demo frames:
  tip   : geometric: the lowest raised point (0.03 < z < 0.12 m) over the grid area is the
          stick tip; a node is visited when the tip is within TIP_XY of it. Sequence = order of first visit.
  red   : the benchmark's own highlight (rendered cue that mirrors the evaluator's touch test): a node is
          visited when it shows >= RED_MIN red pixels at disk height. Sequence = order of first onset.
Usage: pattern.py <layout dump dir> [...]
Writes pattern.json, pattern.txt (tracker text for the compile step) and grid_overlay.png (enlarged crop with
node numbers) into each episode directory, plus demo_sheet.jpg, a JPEG copy of the demonstration contact
sheet demo_sheet.png when present.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from perception import backproject, project  # noqa: E402

SPACING = 0.10          # m, node spacing (PatternLock.py:189)
DISK_R = 0.02           # m, disk radius (PatternLock.py:222)
TOUCH_Z = 0.07          # m, demo planner height (subgoal_planner_func.py:1496), below the evaluator's 0.10
TIP_XY = 0.015          # m, tip-to-node xy distance for a visit in the tip track
RED_MIN = 10            # red disk-height pixels for a lit node (calibrated on demonstration frames)


def disk_regions(regions):
    """Return the xy centres (m) of the disk-height regions (grey, white or red disks; arm and trail excluded).

    Accepts region dicts or detected region objects.
    """
    out = []
    for r in regions:
        c = r["centre"] if isinstance(r, dict) else r.centre
        hz = (r["half_extent"] if isinstance(r, dict) else r.half_extent)[2]
        if c[2] < 0.03 and hz < 0.02:
            out.append(np.array(c[:2], dtype=float))
    # Merge duplicates: a lit disk can split into red and white parts.
    merged = []
    for c in out:
        for m in merged:
            if np.linalg.norm(m[0] / m[1] - c) < 0.03:
                m[0] += c
                m[1] += 1
                break
        else:
            merged.append([c.copy(), 1])
    return np.array([m[0] / m[1] for m in merged])


def fit_grid(regions):
    """Fit the n x n node grid to the disks of a region table.

    Chooses the smallest n in {3, 4, 5} whose grid explains every detected disk within 2 cm.

    Returns:
        (n, nodes, info): the grid size, the node positions (n*n, 3) in metres in the base frame (z = 0.01),
        and fit statistics.

    Raises:
        RuntimeError: If no grid size explains the detected disks.
    """
    disks = disk_regions(regions)
    best = None
    for n in (3, 4, 5):
        rc = (n - 1) / 2
        ij = np.array([(i, j) for i in range(n) for j in range(n)], dtype=float)
        # Initial offset: the layout is centred near (-0.1, 0); refined by least squares on the matched disks.
        base = (ij - rc) * SPACING
        off = np.array([-0.1, 0.0])
        for _ in range(3):
            nodes = base + off
            d = np.linalg.norm(disks[:, None, :] - nodes[None], axis=-1)
            k = d.argmin(1)
            ok = d[np.arange(len(disks)), k] < 0.03
            if ok.sum() == 0:
                break
            off = np.mean(disks[ok] - base[k[ok]], axis=0)
        nodes = base + off
        d = np.linalg.norm(disks[:, None, :] - nodes[None], axis=-1)
        resid = d.min(1)
        if np.all(resid < 0.02):
            best = (n, nodes, {"n_disks": int(len(disks)), "matched_nodes": int(len(set(d.argmin(1).tolist()))),
                               "offset": np.round(off, 4).tolist(), "max_resid": round(float(resid.max()), 4)})
            break
    if best is None:
        raise RuntimeError(f"no grid explains the {len(disks)} detected disks")
    n, nodes, info = best
    return n, np.concatenate([nodes, np.full((len(nodes), 1), 0.01)], axis=1), info


def adjacent(n, a, b):
    """Return True if nodes a and b are 8-connected neighbours on the n x n grid."""
    ra, ca, rb, cb = a // n, a % n, b // n, b % n
    return a != b and max(abs(ra - rb), abs(ca - cb)) == 1


def check_sequence(n, seq):
    """Return the rules a node sequence violates (adjacent.py: DFS path with 8-connectivity); empty if valid."""
    errs = []
    if len(seq) < 2:
        errs.append("fewer than 2 nodes")
    if len(set(seq)) != len(seq):
        errs.append("repeated node")
    if any(not 0 <= s < n * n for s in seq):
        errs.append("node id out of range")
    elif any(not adjacent(n, a, b) for a, b in zip(seq[:-1], seq[1:])):
        errs.append("consecutive nodes not adjacent")
    return errs


def _red_mask(rgb):
    """Return a boolean mask of the saturated red pixels (the benchmark's node highlight)."""
    hsv = np.array(Image.fromarray(np.ascontiguousarray(rgb)).convert("HSV")).astype(float)
    h, s, v = hsv[..., 0] * 360 / 255, hsv[..., 1] / 255, hsv[..., 2] / 255
    return ((h < 15) | (h > 345)) & (s > 0.5) & (v > 0.25)


def red_counts(rgb, world, nodes):
    """Count the red pixels at disk height (z < 0.03 m) within DISK_R + 6 mm of each node.

    Args:
        rgb: Front RGB image.
        world: Back-projected world coordinates per pixel (H, W, 3), metres.
        nodes: Node positions (N, 3) in metres.
    """
    near_z = np.nan_to_num(world[..., 2], nan=9.0) < 0.03
    xy = np.nan_to_num(world[..., :2], nan=9.0)
    red = _red_mask(rgb) & near_z
    return [int(np.sum(red & (np.linalg.norm(xy - c[:2], axis=-1) < DISK_R + 0.006))) for c in nodes]


def tip_point(world, nodes):
    """Return the stick tip, the mean of the lowest raised points above the grid area (m), or None."""
    z = np.nan_to_num(world[..., 2], nan=-1.0)
    xy = np.nan_to_num(world[..., :2], nan=9.0)
    lo, hi = nodes[:, :2].min(0) - 0.06, nodes[:, :2].max(0) + 0.06
    m = (z > 0.03) & (z < 0.12) & np.all((xy > lo) & (xy < hi), axis=-1)
    if m.sum() < 3:
        return None
    zz = z[m]
    pts = world[m]
    low = pts[zz <= zz.min() + 0.006]       # the bottom few millimetres of the stick
    return low.mean(0)


def decode(rgb_frames, depth_frames, extrinsic, nodes):
    """Run both trackers over the demonstration frames.

    Returns:
        Dict with tracker A (`tip_seq`, `tip_frames`: nodes in order of first visit of the stick tip),
        tracker B (`red_seq`, `red_frames`: nodes in order of first highlight) and the per-frame tip
        positions (`tips`).
    """
    tip_seq, tip_frames, red_seq, red_frames, tips = [], [], [], [], []
    for f, (rgb, dep) in enumerate(zip(rgb_frames, depth_frames)):
        world = backproject(dep, extrinsic)
        tp = tip_point(world, nodes)
        tips.append(None if tp is None else np.round(tp, 4).tolist())
        if tp is not None and tp[2] < 0.1:
            d = np.linalg.norm(nodes[:, :2] - tp[:2], axis=1)
            k = int(d.argmin())
            if d[k] < TIP_XY and (not tip_seq or tip_seq[-1] != k) and k not in tip_seq:
                tip_seq.append(k)
                tip_frames.append(f)
        rc = red_counts(rgb, world, nodes)
        for k, c in enumerate(rc):
            if c >= RED_MIN and k not in red_seq:
                red_seq.append(k)
                red_frames.append(f)
    return {"tip_seq": tip_seq, "tip_frames": tip_frames, "red_seq": red_seq, "red_frames": red_frames,
            "tips": tips}


def grid_overlay(rgb, nodes, n, extrinsic, scale=4):
    """Return an enlarged crop of the grid area with the node numbers drawn next to each node."""
    uv = project(nodes, extrinsic)
    u0, v0 = np.maximum(uv.min(0) - 30, 0).astype(int)
    u1, v1 = np.minimum(uv.max(0) + 30, 255).astype(int)
    im = Image.fromarray(rgb).crop((u0, v0, u1, v1))
    im = im.resize((im.width * scale, im.height * scale), Image.NEAREST)
    dr = ImageDraw.Draw(im)
    for k, (u, v) in enumerate(uv):
        x, y = (u - u0) * scale, (v - v0) * scale
        dr.text((x + 8, y - 22), str(k), fill=(255, 255, 0))
    return im


def main():
    """Fit the grid and run both trackers on every layout dump given on the command line."""
    for d in map(Path, sys.argv[1:]):
        meta = json.loads((d / "meta.json").read_text())
        ext = np.array(meta["front_camera_extrinsic_list_last"], dtype=float).reshape(3, 4)
        regions = json.loads((d / "regions.json").read_text())
        n, nodes, ginfo = fit_grid(regions)
        demo = np.load(d / "demo.npz")
        res = decode(demo["rgb"], demo["depth"], ext, nodes)
        start = np.array(meta["eef_state_list_last"][:3])
        ds = np.linalg.norm(nodes[:, :2] - start[:2], axis=1)
        res.update(n=n, grid=ginfo, nodes=np.round(nodes, 4).tolist(), n_frames=int(len(demo["rgb"])),
                   start_node=int(ds.argmin()), start_dist=round(float(ds.min()), 4),
                   tip_errors=check_sequence(n, res["tip_seq"]), red_errors=check_sequence(n, res["red_seq"]))
        (d / "pattern.json").write_text(json.dumps(res))
        lines = [f"grid: {n} x {n} nodes, ids 0..{n * n - 1}, numbered row by row from the top-left of the "
                 f"image (see grid_overlay.png)",
                 f"robot stick tip at reset: above node {res['start_node']} ({res['start_dist'] * 100:.1f} cm)",
                 f"demonstration: {res['n_frames']} frames",
                 f"tracker A (stick-tip geometry): nodes in order of first visit {res['tip_seq']} at demo frames "
                 f"{res['tip_frames']}" + (f"; check: {', '.join(res['tip_errors'])}" if res['tip_errors'] else ""),
                 f"tracker B (red node highlight): nodes in order of first lighting {res['red_seq']} at demo frames "
                 f"{res['red_frames']}" + (f"; check: {', '.join(res['red_errors'])}" if res['red_errors'] else "")]
        (d / "pattern.txt").write_text("\n".join(lines) + "\n")
        rgb0 = np.array(Image.open(d / "front.png").convert("RGB"))
        grid_overlay(rgb0, nodes, n, ext).save(d / "grid_overlay.png")
        if (d / "demo_sheet.png").exists():   # the compile step receives the contact sheet as JPEG
            Image.open(d / "demo_sheet.png").convert("RGB").save(d / "demo_sheet.jpg", quality=88)
        print(f"{d.name}: n={n} grid={ginfo} start={res['start_node']} tip={res['tip_seq']}{res['tip_frames']} "
              f"red={res['red_seq']}{res['red_frames']} errs {res['tip_errors']} {res['red_errors']}", flush=True)


if __name__ == "__main__":
    main()
