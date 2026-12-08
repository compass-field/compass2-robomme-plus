#!/usr/bin/env python3
"""Track the placement order of the named cube on the target disks through a VideoPlaceOrder video.

Evidence tool of the compile step (RoboMME and RoboMME-Plus). It reads only the front RGB-D frames of the
conditioning video, the robot's own TCP and finger readings recorded with them (when present), the camera
extrinsic and the reset region table. No simulator state.

The disk part is the VideoPlaceButton tracker (tools/videoplacebutton/place_tracks.py, `analyse`): disks are flat
raised regions of any non-neutral colour; the places they stand on between moves; per motion window the pairs of
places whose disks exchanged (a half turn about the pair midpoint, one or two pairs at once, many windows per
video in the Plus demonstrations); disk identities (track k = the disk on place Pk at the first tracked frame)
followed through the exchanges to their final positions; the rests of the named cube (still at cube height) and
the disk identity under each rest.

VideoPlaceOrder part:
  placements : the rests of the named cube on a disk, in time order; consecutive rests on the same disk identity
               are one placement (the arm can hide the cube in the middle of a rest); a release of the named cube
               on a disk where no rest was seen (the arm hid the cube) is a placement too;
  releases   : a second reading from the robot's own finger opening (holding a cube, then open) and TCP: each
               release within ON_DISK of a place is a placement on the disk standing there at that frame; it is a
               release of the named cube unless that cube is seen resting elsewhere before the next release
               (other cubes are moved too). Cross-check of the rest reading and fills rests the camera missed
               (absent when the video carries no robot readings);
  ordinal    : the tool's reading of the instruction ("the <ordinal> target it was previously placed on");
  choice     : placement k -> its disk identity -> that disk's final position -> the final region id.

Writes into each episode directory:
  vpo_tracks.json       machine-readable result (cross-check and disk positions)
  vpo_tracks.txt        the table given to the compile model
  vpo_track_sheet.jpg   key frames with the disk identities (magenta) and the cube rests (yellow)

Usage: $PY tools/videoplaceorder/order_tracks.py <ep dir> [<ep dir> ...]
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "videoplacebutton"))
import place_tracks as pt  # noqa: E402

ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8,
            "ninth": 9, "tenth": 10}
HOLD_MIN, HOLD_MAX, OPEN_MIN = 0.010, 0.033, 0.036   # finger opening (m): holding a 4 cm cube / open
HOLD_FRAMES = 8          # a shorter closed spell is the finger passing through (button press, approach)
ON_DISK = pt.ON_DISK     # m; a rest or release this close to a place is on the disk standing there
RELEASE_REST = 40        # frames; a rest of the named cube starting this soon after a release is the released cube


def read_ordinal(instr: str):
    """Return k of "the <ordinal> target" in the instruction, or None."""
    m = re.search(r"\bthe (" + "|".join(ORDINALS) + r") target", instr.lower())
    return ORDINALS[m.group(1)] if m else None


def releases(finger, eef):
    """Frames where the finger opening goes from holding a cube (>= HOLD_FRAMES frames) to open.

    Returns:
        list of (frame, xy of the TCP in the last holding frame).
    """
    if finger is None or eef is None or not np.isfinite(finger).any() or not np.isfinite(eef).any():
        return None
    out, run = [], 0
    for i, g in enumerate(finger):
        if HOLD_MIN < g < HOLD_MAX:
            run += 1
            continue
        if g > OPEN_MIN and run >= HOLD_FRAMES and np.isfinite(eef[i - 1, 0]):
            out.append((i, eef[i - 1, :2].astype(float).copy()))
        if g > OPEN_MIN or g <= HOLD_MIN:
            run = 0
    return out


def identity_at(tracks, places, t, xy):
    """Disk identity (1-based) standing on the place nearest xy at frame t, and the distance to that place."""
    k = int(np.argmin(np.linalg.norm(places - xy, axis=1)))
    dist = float(np.linalg.norm(places[k] - xy))
    pos = [pt.at(tr, t) for tr in tracks]
    ident = int(np.argmin([np.linalg.norm(p - places[k]) for p in pos])) + 1
    return ident, dist


def analyse(ep_dir: Path):
    """Run the disk tracker and read the placement order and the instruction's choice.

    Returns:
        (res, tracks, rgbs, ext) as place_tracks.analyse, with the VideoPlaceOrder fields added to res.
    """
    res, tracks, rgbs, ext = pt.analyse(ep_dir)
    for k in ("reading", "chosen_rest", "chosen_track", "chosen_final_region", "chosen_final_xy", "consistent"):
        res.pop(k, None)
    places = np.array(res["places"])
    k = read_ordinal(res["instruction"])
    rests = []                     # rests on a disk; consecutive rests on the same disk identity merged
    for r in res["cube_rests"]:
        if r["disk_track"] is None:
            continue
        if rests and rests[-1]["disk_track"] == r["disk_track"]:
            rests[-1]["frames"][1] = r["frames"][1]
            rests[-1]["rests"].append(r["rest"])
            continue
        rests.append({"frames": list(r["frames"]), "disk_track": r["disk_track"], "rests": [r["rest"]], "xy": r["xy"]})
    data = np.load(ep_dir / "demo.npz")
    finger = data["gripper"][:, 0].astype(float) if "gripper" in data.files else None
    eef = data["eef"].astype(float) if "eef" in data.files else None
    rel = releases(finger, eef)
    rel_out = None
    if rel is not None:
        rel_out = []
        for n, (f, xy) in enumerate(rel):
            ident, dist = identity_at(tracks, places, f, xy)
            nxt = rel[n + 1][0] if n + 1 < len(rel) else len(rgbs)
            # The finger readings do not tell which cube was held (other cubes are moved too). A release is the named
            # cube's unless that cube is seen resting elsewhere between this release and the next one; a rest at the
            # release point starting right after it confirms it (the cube can be hidden there by the arm).
            at_point = [r for r in res["cube_rests"] if -5 <= r["frames"][0] - f <= RELEASE_REST
                        and np.linalg.norm(np.array(r["xy"]) - xy) < 0.03]
            elsewhere = [r for r in res["cube_rests"] if r["frames"][0] < nxt and r["frames"][1] > f
                         and np.linalg.norm(np.array(r["xy"]) - xy) >= 0.03]
            rel_out.append({"frame": int(f), "xy": np.round(xy, 3).tolist(), "distance_m": round(dist, 3),
                            "disk_track": ident if dist < ON_DISK else None, "named_cube": bool(at_point or not elsewhere),
                            "rest_seen": bool(at_point)})
    # Placements: the rests on a disk, plus releases of the named cube on a disk without a rest seen there (the
    # cube hidden by the arm), in time order.
    placements = [dict(p, source="rest" if rel_out is None else
                       ("rest+release" if any(r["named_cube"] and r["disk_track"] == p["disk_track"]
                                              and -5 <= p["frames"][0] - r["frame"] <= RELEASE_REST for r in rel_out)
                        else "rest only")) for p in rests]
    for r in rel_out or []:
        if r["named_cube"] and r["disk_track"] is not None and not r["rest_seen"]:
            placements.append({"frames": [r["frame"], r["frame"]], "disk_track": r["disk_track"], "rests": [],
                               "xy": r["xy"], "source": "release only (cube not seen resting)"})
    placements.sort(key=lambda p: p["frames"][0])
    merged = []
    for p in placements:
        if merged and merged[-1]["disk_track"] == p["disk_track"]:
            merged[-1]["frames"][1] = max(merged[-1]["frames"][1], p["frames"][1])
            continue
        merged.append(p)
    placements = merged
    rel_order = None if rel_out is None else [r["disk_track"] for r in rel_out
                                              if r["disk_track"] is not None and r["named_cube"]]
    order = [p["disk_track"] for p in placements]
    chosen = order[k - 1] if k is not None and 0 < k <= len(order) else None
    ct = next((t for t in res["tracks"] if t["track"] == chosen), None)
    ends = [t["final_region_id"] for t in res["tracks"]]
    agree = None if rel_order is None else rel_order == [p["disk_track"] for p in rests]
    res.update({"ordinal": k, "placements": placements, "placement_order_tracks": order,
                "placement_order_regions": [next(t["final_region_id"] for t in res["tracks"] if t["track"] == i)
                                            for i in order],
                "releases": rel_out, "release_order_tracks": rel_order, "rest_order_tracks": [p["disk_track"] for p in rests],
                "readings_agree": agree,
                "chosen_track": chosen, "chosen_final_xy": ct["final_xy"] if ct else None,
                "chosen_final_region": ct["final_region_id"] if ct else None,
                "consistent": bool(None not in ends and len(set(ends)) == len(ends) and chosen is not None
                                   and agree is not False)})
    return res, tracks, rgbs, ext


def describe(res) -> str:
    """Return the vpo_tracks.txt table given to the compile model."""
    L = [f"video frames: {res['n_frames']}; disks: {res['n_disks']}; motion windows (disks changing places): "
         f"{len(res['motion_windows'])}; tool self-check consistent: {res['consistent']}"]
    L.append(f"rests of the {res['colour']} cube (still at cube height), in order (disk_track None = on the bare table):")
    L.append("rest frames        xy                disk_track  distance_m")
    for r in res["cube_rests"]:
        L.append(f"{r['rest']:<4} {r['frames'][0]:>4}-{r['frames'][1]:<6}  ({r['xy'][0]:+.3f},{r['xy'][1]:+.3f})   "
                 f"{str(r['disk_track']):<10}  {r['disk_distance_m']}")
    L.append("placements on disks (rests on a disk, and releases of the named cube on a disk where no rest was seen; "
             "consecutive ones on the same disk merged), in order: " + (", ".join(
        f"#{n} frames {p['frames'][0]}-{p['frames'][1]} track {p['disk_track']} ({p.get('source', 'rest')})"
        for n, p in enumerate(res["placements"], 1)) or "none"))
    if res["releases"] is None:
        L.append("releases of the held cube (robot finger readings): not measurable (no robot readings)")
    else:
        L.append("releases of the held cube (robot finger readings; second reading): " + (", ".join(
            f"frame {r['frame']} at ({r['xy'][0]:+.3f},{r['xy'][1]:+.3f}) -> track {r['disk_track']}"
            + ("" if r["rest_seen"] else (" (named cube not seen resting there)" if r["named_cube"] else
                                           " (the named cube rests elsewhere: another cube)"))
            for r in res["releases"])
            or "none") + f"; releases and rests give the same order: {res['readings_agree']}")
    L.append("places (where the disks stand between moves): " + " ".join(
        f"P{k + 1}({p[0]:+.3f},{p[1]:+.3f})" for k, p in enumerate(res["places"])))
    L.append("motion windows (frames; pairs of places whose disks exchanged; detections in transit no pair explains):")
    for w in res["motion_windows"]:
        extra = ("  other motion (not an exchange): " + ", ".join(
            f"P{o['places'][0] + 1}-P{o['places'][1] + 1} turned {o['sweep_deg'] + o.get('carried', 0)} deg"
            for o in w["other"])) if w["other"] else ""
        L.append(f"  {w['frames'][0]:>4}-{w['frames'][1]:<5} exchanged {['P%d<->P%d' % (a, b) for a, b in w['pairs']]} "
                 f"unexplained {w['unexplained']}{extra}")
    L.append("disk tracks (track k = the disk standing on place Pk at the start): track start_xy  final_xy  times_moved  "
             "final_region_id")
    for t in res["tracks"]:
        L.append(f"  {t['track']:<5} ({t['start_xy'][0]:+.3f},{t['start_xy'][1]:+.3f})  ({t['final_xy'][0]:+.3f},{t['final_xy'][1]:+.3f})  "
                 f"{t['times_moved']:<11}  {t['final_region_id']}")
    L.append(f"tool reading: placement order (tracks) {res['placement_order_tracks']} = final regions "
             f"{res['placement_order_regions']}; instruction ordinal {res['ordinal']} -> track {res['chosen_track']} -> "
             f"final position {res['chosen_final_xy']} -> final region {res['chosen_final_region']}")
    return "\n".join(L)


def run(ep_dir: Path):
    """Run the tracker on one layout dump, write its three files and return the result dict."""
    ep_dir = Path(ep_dir)
    res, tracks, rgbs, ext = analyse(ep_dir)
    (ep_dir / "vpo_tracks.json").write_text(json.dumps(res, indent=1))
    (ep_dir / "vpo_tracks.txt").write_text(describe(res) + "\n")
    pt.sheet(res, tracks, rgbs, ext).save(ep_dir / "vpo_track_sheet.jpg", quality=85)
    return res


if __name__ == "__main__":
    for d in sys.argv[1:]:
        print("==", d, flush=True)
        try:
            print(describe(run(Path(d))), flush=True)
        except Exception as exc:                  # one bad episode must not stop the batch
            import traceback
            traceback.print_exc()
            print(f"TRACKER ERROR {d}: {exc!r}", flush=True)
    print("TRACKS_DONE", flush=True)
