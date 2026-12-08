#!/usr/bin/env python3
"""Attach disk positions from the demonstration tracker to a compiled VideoPlaceButton decision.

Used by model_compile.py as the last compile step; pure Python, no numpy.

The reset region table can split a disk into purple and white pieces when a cube touches it in the image, so
the task field takes disk centres from the tracker (full disks seen during the demonstration, permuted by the
swap it read) and uses the region ids only to identify the disk. The model's disk is always the one used: the
tracker supplies positions, never the choice.

Usage: attach_xy.py $O/resets/VideoPlaceButton <a> <b>     (rewrites compiled.json in place)
"""
import json
import math
import sys
from pathlib import Path


def attach_xy(c, regs, tr):
    """Add `place_xy` and `other_disk_xy` (world xy in metres, base frame) to a compiled decision.

    Args:
        c: Compiled decision; must contain `place_target`, a region id. Updated in place.
        regs: Reset region table (list of region dicts with `id` and `centre`).
        tr: Tracker result (vpb_tracks.json); each track's `final_xy` is a disk position after the swap.

    Returns:
        The updated decision. `place_xy` is the tracker disk nearest the place_target region if it lies within
        4 cm of the region centre, else the region centre itself; `other_disk_xy` lists every other tracker disk.

    Raises:
        ValueError: If place_target is not an id of the region table.
    """
    disks = [t["final_xy"] for t in tr["tracks"]]
    reg = next((r for r in regs if r["id"] == c.get("place_target")), None)
    if reg is None:
        raise ValueError(f"place_target {c.get('place_target')} is not in the region table")
    place = list(reg["centre"][:2])
    if disks:
        near = min(disks, key=lambda d: math.dist(d, reg["centre"][:2]))
        if math.dist(near, reg["centre"][:2]) < 0.04:
            place = near
    c["place_xy"] = place
    c["other_disk_xy"] = [d for d in disks if math.dist(d, place) > 0.04]
    return c


if __name__ == "__main__":
    root, a, b = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    for ep in range(a, b + 1):
        d = root / f"ep{ep}"
        if not (d / "compiled.json").exists():
            continue
        c = json.loads((d / "compiled.json").read_text())
        attach_xy(c, json.loads((d / "regions.json").read_text()), json.loads((d / "vpb_tracks.json").read_text()))
        (d / "compiled.json").write_text(json.dumps(c, indent=1))
        print(f"ep{ep}: place_xy {c['place_xy']} others {c['other_disk_xy']}")
