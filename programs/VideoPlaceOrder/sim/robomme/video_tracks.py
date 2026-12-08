"""Demonstration tracker, an evidence tool of the compile step (front RGB-D frames only, no simulator state).

It follows the containers through the demonstration delivered at reset, for tasks whose instruction refers
to what the demonstration showed: which container hides which cube, and where each container ends up after
the swaps. Per layout dump directory, it writes:
  tracks.json      one entry per container track: what it covered, start/end position, final region id
  tracks.txt       the same as a table, given to the compile model as text
  track_sheet.png  sampled frames with every track's number drawn on it, for the compile model to verify

Usage:
  $PY video_tracks.py <ep dir> [<ep dir> ...]     (reads demo.npz, meta.json, regions.json)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment

from perception import detect_regions, project

TALL = 0.06   # top height (metres) that separates containers (about 7.5 cm tall) from cubes (4.2 cm)


def per_frame(rgbs, depths, extrinsic):
    """Return the raised regions detected in every demonstration frame."""
    out = []
    for rgb, depth in zip(rgbs, depths):
        regs = [r for r in detect_regions(rgb, depth, extrinsic) if r.kind == "raised"]
        out.append(regs)
    return out


def build_tracks(frames):
    """Track the containers (regions whose top is above TALL) with a constant-velocity model.

    Tracks are created from the first frame that shows the largest number of containers. A frame in
    which containers overlap (fewer detections than tracks) is skipped; the next complete frame is
    assigned globally against positions predicted with each track's last velocity.
    """
    dets_all = [[np.array(r.centre[:2]) for r in regs if r.top_z > TALL] for regs in frames]
    n = max((len(d) for d in dets_all), default=0)
    tracks = []
    for t, dets in enumerate(dets_all):
        if len(dets) != n or n == 0:
            continue
        if not tracks:
            tracks = [{"pos": [(t, d)], "vel": np.zeros(2)} for d in dets]
            continue
        pred = [tr["pos"][-1][1] + tr["vel"] * (t - tr["pos"][-1][0]) for tr in tracks]
        cost = np.array([[np.linalg.norm(p - d) for d in dets] for p in pred])
        rows, cols = linear_sum_assignment(cost)
        for i, j in zip(rows, cols):
            last_t, last = tracks[i]["pos"][-1]
            tracks[i]["vel"] = (dets[j] - last) / max(t - last_t, 1)
            tracks[i]["pos"].append((t, dets[j]))
    return tracks


def analyse(rgbs, depths, extrinsic, final_regions):
    """Analyse one demonstration.

    Returns:
        A summary dict (cubes seen before the containers come down; per track, the cube within 3.5 cm of
        its start and the final region within 3 cm of its end) and the raw tracks.
    """
    frames = per_frame(rgbs, depths, extrinsic)
    # Cubes are visible while the containers are lifted away at the start of the demonstration.
    cubes = {}
    for t, regs in enumerate(frames):
        if any(r.top_z > TALL for r in regs):
            break
        for r in regs:
            if 0.03 < r.top_z < 0.055 and r.colour not in ("grey", "white", "black"):
                cubes.setdefault((r.colour, round(r.centre[0], 2), round(r.centre[1], 2)), r)
    first_container_frame = next((t for t, regs in enumerate(frames) if any(r.top_z > TALL for r in regs)), None)
    tracks = build_tracks(frames)
    result = []
    for n, tr in enumerate(tracks, start=1):
        start, end = tr["pos"][0][1], tr["pos"][-1][1]
        under = [(float(np.linalg.norm(np.array(c.centre[:2]) - start)), c.colour) for c in cubes.values()]
        under = [u for u in under if u[0] < 0.035]
        final = min(final_regions, key=lambda r: np.linalg.norm(np.array(r["centre"][:2]) - end))
        final_d = float(np.linalg.norm(np.array(final["centre"][:2]) - end))
        moved = float(sum(np.linalg.norm(b[1] - a[1]) for a, b in zip(tr["pos"][:-1], tr["pos"][1:])))
        result.append({"track": n, "covers": min(under)[1] if under else "nothing seen",
                       "start_xy": start.round(3).tolist(), "end_xy": end.round(3).tolist(),
                       "path_length_m": round(moved, 3), "frames_tracked": len(tr["pos"]),
                       "last_frame": int(tr["pos"][-1][0]),
                       "final_region_id": final["id"] if final_d < 0.03 else None})
    meta = {"n_frames": len(frames), "first_container_frame": first_container_frame,
            "cubes_seen": [{"colour": c.colour, "xy": [round(v, 3) for v in c.centre[:2]]} for c in cubes.values()],
            "tracks": result}
    return meta, tracks


def track_sheet(rgbs, tracks, extrinsic, n=24, cols=6, scale=2):
    """Draw a contact sheet of n evenly sampled frames, each track's number above its last known position."""
    idx = np.unique(np.linspace(0, len(rgbs) - 1, n).round().astype(int))
    h, w = rgbs[0].shape[:2]
    rows = (len(idx) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * w * scale, rows * h * scale), "black")
    for k, t in enumerate(idx):
        im = Image.fromarray(rgbs[t]).resize((w * scale, h * scale), Image.NEAREST)
        draw = ImageDraw.Draw(im)
        draw.text((4, 2), f"frame {t}", fill=(255, 255, 0))
        for n_, tr in enumerate(tracks, start=1):
            past = [p for p in tr["pos"] if p[0] <= t]
            if not past:
                continue
            xy = past[-1][1]
            u, v = project(np.array([xy[0], xy[1], 0.08]), extrinsic) * scale
            draw.text((u - 4, v - 16), str(n_), fill=(255, 0, 255))
        canvas.paste(im, ((k % cols) * w * scale, (k // cols) * h * scale))
    return canvas


def describe(meta) -> str:
    """Format the tracks as a text table (the format of `tracks.txt`, which the cross-check reads)."""
    lines = [f"demonstration frames: {meta['n_frames']}; containers first present at frame {meta['first_container_frame']}",
             "cubes seen before the containers came down: " +
             ", ".join(f"{c['colour']} at ({c['xy'][0]:+.3f},{c['xy'][1]:+.3f})" for c in meta["cubes_seen"]),
             "track covers        start_xy          end_xy            path_m  final_region_id"]
    for t in meta["tracks"]:
        lines.append(f"{t['track']:<5} {t['covers']:<13} ({t['start_xy'][0]:+.3f},{t['start_xy'][1]:+.3f})  "
                     f"({t['end_xy'][0]:+.3f},{t['end_xy'][1]:+.3f})  {t['path_length_m']:<6}  {t['final_region_id']}")
    return "\n".join(lines)


def run(ep_dir: Path):
    """Track one layout dump directory and write tracks.json, tracks.txt and track_sheet.png into it."""
    data = np.load(ep_dir / "demo.npz")
    meta_ep = json.loads((ep_dir / "meta.json").read_text())
    ext = np.array(meta_ep["front_camera_extrinsic_list_last"])
    regions = json.loads((ep_dir / "regions.json").read_text())
    meta, tracks = analyse(data["rgb"], data["depth"], ext, regions)
    (ep_dir / "tracks.json").write_text(json.dumps(meta, indent=1))
    (ep_dir / "tracks.txt").write_text(describe(meta) + "\n")
    track_sheet(data["rgb"], tracks, ext).save(ep_dir / "track_sheet.png")
    return meta


if __name__ == "__main__":
    import sys
    for d in sys.argv[1:]:
        print("==", d)
        print(describe(run(Path(d))))
