#!/usr/bin/env python3
"""Locate each coloured cube in the VideoUnmask demonstration and name the container that now covers it.

Evidence tool of the compile step. In the pre-episode demonstration the containers are away for the first half
(frames 0-31) and the coloured cubes stand on the table; then the containers come down on their old places. This
tool reads only the demonstration frames (front RGB-D + calibration) and the final reset frame's region table:
  - detects red / green / blue raised regions of cube height in every demonstration frame,
  - takes the median world xy of each colour over the frames where it was seen,
  - names the final container region (raised, top above 6 cm) whose centre is nearest to it.
Writes cube_map.txt (table for the model), cube_map.json (for the cross-check) and the tracker sheet
cube_sheet.png (left: a demonstration frame with the cubes labelled; right: the final frame with region ids
and the cube positions as rings). The tool can be wrong; the model decides.

Run by tools/videounmask/prepare_extra.py; by hand, from the package root:
  $PY tools/videounmask/cube_map.py $O/resets/VideoUnmask/ep0 [<ep dir> ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from perception import detect_regions, project  # noqa: E402

COLOURS = ("red", "green", "blue")
CUBE_TOP = (0.02, 0.055)       # m; cube top face at ~0.033 (4 cm cube scaled by 1/1.2)
CONTAINER_TOP = 0.06           # m; containers are ~7.5 cm tall
# Ring colours of the tracker sheet.
RGB = {"red": (255, 60, 60), "green": (60, 255, 60), "blue": (80, 140, 255)}


def analyse(d: Path):
    """Detect the cubes in every demonstration frame of layout dump `d` and match them to final containers.

    Returns:
        (rows, final, ext, rgbs, frames, n_cont): one row per colour (median cube xy in metres, base frame,
        with the nearest and second-nearest final container and their distances), the final container
        regions, the front extrinsic, the demonstration RGB frames, the frame indices in which each colour
        was seen, and the number of containers detected per frame.
    """
    z = np.load(d / "demo.npz")
    rgbs, depths = z["rgb"], z["depth"]
    meta = json.loads((d / "meta.json").read_text())
    ext = np.asarray(meta.get("front_camera_extrinsic_list_last"), dtype=float).reshape(3, 4)
    seen = {c: [] for c in COLOURS}
    frames = {c: [] for c in COLOURS}
    n_cont = []
    for i, (rgb, dep) in enumerate(zip(rgbs, depths)):
        regs = [r for r in detect_regions(rgb, dep, ext) if r.kind == "raised"]
        n_cont.append(sum(r.top_z > CONTAINER_TOP for r in regs))
        for r in regs:
            if r.colour in COLOURS and CUBE_TOP[0] < r.top_z < CUBE_TOP[1]:
                seen[r.colour].append(r.centre[:2])
                frames[r.colour].append(i)
    final = [r for r in json.loads((d / "regions.json").read_text())
             if r["kind"] == "raised" and r["top_z"] > CONTAINER_TOP]
    rows = []
    for c in COLOURS:
        if not seen[c]:
            rows.append({"colour": c, "seen_frames": 0})
            continue
        xy = np.median(np.array(seen[c]), axis=0)
        spread = float(np.max(np.linalg.norm(np.array(seen[c]) - xy, axis=1)))
        dists = sorted((float(np.linalg.norm(np.array(r["centre"][:2]) - xy)), r["id"]) for r in final)
        row = {"colour": c, "seen_frames": len(seen[c]), "first": min(frames[c]), "last": max(frames[c]),
               "xy": [round(float(v), 3) for v in xy], "spread": round(spread, 3)}
        if dists:
            row.update(region=dists[0][1], dist=round(dists[0][0], 3),
                       second=dists[1][1] if len(dists) > 1 else None,
                       second_dist=round(dists[1][0], 3) if len(dists) > 1 else None)
        rows.append(row)
    return rows, final, ext, rgbs, frames, n_cont


def write(d: Path):
    """Write cube_map.txt, cube_map.json and cube_sheet.png into layout dump `d`; return the per-colour rows."""
    rows, final, ext, rgbs, frames, n_cont = analyse(d)
    lines = [f"containers detected in the final frame: {len(final)} (region ids {[r['id'] for r in final]})",
             f"containers detected per demonstration frame: {n_cont}",
             "colour  frames_seen  first-last  cube_xy_m        nearest_final_container  distance_m  next_nearest (distance)"]
    for r in rows:
        if not r["seen_frames"]:
            lines.append(f"{r['colour']:<7} 0            -           not seen in the demonstration")
            continue
        lines.append(f"{r['colour']:<7} {r['seen_frames']:<12} {r['first']}-{r['last']:<8} "
                     f"({r['xy'][0]:+.3f},{r['xy'][1]:+.3f})  region {r.get('region')!s:<17} "
                     f"{r.get('dist')!s:<11} region {r.get('second')} ({r.get('second_dist')})")
    (d / "cube_map.txt").write_text("\n".join(lines) + "\n")
    (d / "cube_map.json").write_text(json.dumps(rows, indent=1))
    # Tracker sheet: the demonstration frame with the most cubes visible | final frame with ids and cube rings.
    counts = np.zeros(len(rgbs), int)
    for c in COLOURS:
        for i in frames[c]:
            counts[i] += 1
    k = int(np.argmax(counts)) if counts.max() > 0 else 0
    s = 4
    left = Image.fromarray(rgbs[k]).resize((256 * s, 256 * s), Image.NEAREST)
    right = Image.open(d / "front.png").convert("RGB").resize((256 * s, 256 * s), Image.NEAREST)
    dl, dr = ImageDraw.Draw(left), ImageDraw.Draw(right)
    dl.text((8, 8), f"demonstration frame {k} (containers away)", fill=(255, 255, 0))
    dr.text((8, 8), "final frame: container ids; rings = where the cubes stood", fill=(255, 255, 0))
    for r in final:
        u0, v0, u1, v1 = [c * s for c in r["bbox"]]
        dr.rectangle([u0 - 3, v0 - 3, u1 + s + 3, v1 + s + 3], outline=(255, 255, 0), width=2)
        dr.text((u1 + s + 6, v0 - 6), str(r["id"]), fill=(255, 255, 0))
    for r in rows:
        if not r["seen_frames"]:
            continue
        for img, dr_, z in ((left, dl, 0.033), (right, dr, 0.075)):   # ring at cube top / container top height
            u, v = project(np.array([r["xy"][0], r["xy"][1], z]), ext) * s
            dr_.ellipse([u - 22, v - 22, u + 22, v + 22], outline=RGB[r["colour"]], width=4)
            dr_.text((u + 24, v + 10), r["colour"], fill=RGB[r["colour"]])
    sheet = Image.new("RGB", (512 * s, 256 * s))
    sheet.paste(left, (0, 0))
    sheet.paste(right, (256 * s, 0))
    sheet.save(d / "cube_sheet.png")
    return rows


if __name__ == "__main__":
    for a in sys.argv[1:]:
        d = Path(a)
        if not (d / "demo.npz").exists():
            print(f"{d}: no demonstration")
            continue
        rows = write(d)
        print(f"{d.name}: " + "; ".join(f"{r['colour']}->{r.get('region')}({r.get('dist')})" for r in rows), flush=True)
