#!/usr/bin/env python3
"""Identify which reset cube region is the cube picked in the VideoRepick demonstration.

Cube tracker, an evidence tool of the compile step; it reads only the front RGB-D frames of the demonstration,
the camera extrinsic and the reset region table.

The demonstration picks one cube, puts it down, and (easy / medium) then exchanges cube places by sliding
pairs of cubes; the cubes of one episode may all share one colour. This tool answers: which cube region of
the reset frame is the cube that was picked in the demonstration.

  1. per frame, cube detections at table height (saturated red / green / blue pixel components with top
     0.03-0.06 m) and lifted ones (top above 0.065 m: a cube in the gripper);
  2. the picked colour is the colour of the lifted components;
  3. the cubes of that colour are tracked frame to frame from the first frame showing all of them (global
     assignment against the last position, gate 2.5 cm); a track without a detection (arm in front, cube
     lifted) keeps its last position;
  4. the picked track is the one nearest to the first lifted region, at the last complete frame before it;
  5. its end position is matched to the reset region table.
Writes vr_tracks.json, vr_tracks.txt and the tracker sheet vr_track_sheet.jpg (sampled frames with the track
ids; "T" marks the picked track) into the layout dump. Run by tools/videorepick/prepare_extra.py; by hand,
from the package root:

  $PY tools/videorepick/repick_tracks.py $O/resets/VideoRepick/ep0 [<ep dir> ...]
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from perception import backproject, project  # noqa: E402

CUBE_COLOURS = ("red", "green", "blue")
TABLE_TOP = (0.03, 0.06)      # m; top of a cube standing on the table (0.041-0.042 in the region tables)
LIFTED_TOP = 0.065            # m; top of a coloured region clearly above a standing cube
GATE = 0.025                  # m; largest plausible move of a cube between two frames in which it is seen


def colour_blobs(rgb, depth, ext):
    """Segment the saturated cube-coloured pixel components of one frame.

    detect_regions merges a cube with the grey fingers next to or around it and then names the blob grey, so
    the cubes are segmented by colour here. A component's position is the mean world xy of its upper pixels
    (within 8 mm of its 95th-percentile height).

    Returns:
        (table, lifted): Blobs standing on the table (top within TABLE_TOP) and lifted Blobs (top at or above
        LIFTED_TOP).
    """
    world = backproject(depth, ext)
    z = world[..., 2]
    hsv = np.array(Image.fromarray(rgb).convert("HSV")).astype(np.float64)
    hue, sat, val = hsv[..., 0] * 360 / 255, hsv[..., 1] / 255, hsv[..., 2] / 255
    h = np.where(hue > 300, hue - 360, hue)
    base = np.isfinite(z) & (z > 0.012) & (sat > 0.5) & (val > 0.25)
    table, lifted = [], []
    for name, lo, hi in (("red", -20, 20), ("green", 90, 150), ("blue", 210, 260)):
        m = base & (h >= lo) & (h <= hi)
        labels, n = ndimage.label(m, structure=np.ones((3, 3)))
        for i in range(1, n + 1):
            mi = labels == i
            if mi.sum() < 8:
                continue
            zi = z[mi]
            top = float(np.quantile(zi, 0.95))
            upper = mi & (z > top - 0.008)
            blob = Blob(name, world[upper][:, :2].mean(0), top, int(mi.sum()))
            if top >= LIFTED_TOP:
                lifted.append(blob)
            elif TABLE_TOP[0] < top < TABLE_TOP[1]:
                table.append(blob)
    return table, lifted


@dataclass
class Blob:
    """One cube-coloured pixel component: colour name, world xy (m), top height (m) and pixel count."""

    colour: str
    xy: np.ndarray
    top_z: float
    n_pixels: int

    @property
    def centre(self):
        """World position [x, y, top_z] in metres."""
        return [float(self.xy[0]), float(self.xy[1]), self.top_z]


def detections(rgb, depth, ext):
    """Return the (standing, lifted) cube detections of one frame."""
    return colour_blobs(rgb, depth, ext)


def track(dets, n):
    """Track n cubes of one colour through the demonstration.

    Tracks start at the first frame with n detections; then every frame's detections are assigned globally to
    the tracks, a pair only if closer than GATE. A track without a detection (cube hidden by the arm, or
    lifted) keeps its last position.

    Args:
        dets: Per frame, the list of detected xy positions (m) of the colour.
        n: Number of cubes of that colour.

    Returns:
        (tracks, unobserved, max_jump): per track the list of (frame, xy); the number of track-frames without
        an assigned detection; the largest assigned per-frame move in metres.
    """
    tracks, unobserved, max_jump = None, 0, 0.0
    for t, d in enumerate(dets):
        if tracks is None:
            if len(d) == n:
                tracks = [[(t, p)] for p in d]
            continue
        if not d:
            unobserved += n
            continue
        last = np.array([tr[-1][1] for tr in tracks])
        cost = np.linalg.norm(last[:, None] - np.array(d)[None], axis=-1)
        rows, cols = linear_sum_assignment(cost)
        seen = 0
        for i, j in zip(rows, cols):
            if cost[i, j] < GATE:
                tracks[i].append((t, np.array(d[j])))
                max_jump = max(max_jump, float(cost[i, j]))
                seen += 1
        unobserved += n - seen
    return tracks or [], unobserved, max_jump


def analyse(rgbs, depths, ext, regions):
    """Find the picked cube and the reset region it ended on.

    Returns:
        (result, tracks): the result dict written to vr_tracks.json (`ok`, `picked_track`,
        `picked_final_region`, per-track summaries, diagnostics) and the raw tracks for the tracker sheet.
    """
    table, lifted = zip(*(detections(r, d, ext) for r, d in zip(rgbs, depths)))
    lifted_frames = [t for t, l in enumerate(lifted) if l]
    out = {"n_frames": len(rgbs), "lifted_frames": [lifted_frames[0], lifted_frames[-1]] if lifted_frames else None}
    if not lifted_frames:
        out.update(ok=False, reason="no lifted cube seen in the demonstration")
        return out, []
    colour = Counter(r.colour for t in lifted_frames for r in lifted[t]).most_common(1)[0][0]
    t_lift = next(t for t in lifted_frames if any(r.colour == colour for r in lifted[t]))
    lift_xy = np.array(max((r for r in lifted[t_lift] if r.colour == colour), key=lambda r: r.n_pixels).centre[:2])
    dets = [[np.array(r.centre[:2]) for r in frame if r.colour == colour] for frame in table]
    n = Counter(len(d) for d in dets[:max(t_lift, 1)]).most_common(1)[0][0]
    tracks, skipped, max_jump = track(dets, n)
    if not tracks:
        out.update(ok=False, reason=f"no complete frame with {n} {colour} cubes")
        return out, []
    before = []
    for k, tr in enumerate(tracks):
        pts = [p for t, p in tr if t < t_lift]
        if pts:
            before.append((float(np.linalg.norm(pts[-1] - lift_xy)), k))
    before.sort()
    target = before[0][1] if before else None
    margin = before[1][0] - before[0][0] if len(before) > 1 else None
    finals = []
    for k, tr in enumerate(tracks):
        end = tr[-1][1]
        cands = [r for r in regions if r["kind"] == "raised" and r["colour"] == colour
                 and TABLE_TOP[0] < r["top_z"] < TABLE_TOP[1]]
        best = min(cands, key=lambda r: np.linalg.norm(np.array(r["centre"][:2]) - end)) if cands else None
        dist = float(np.linalg.norm(np.array(best["centre"][:2]) - end)) if best else None
        moved = float(sum(np.linalg.norm(b[1] - a[1]) for a, b in zip(tr[:-1], tr[1:])))
        finals.append({"track": k + 1, "start_xy": tr[0][1].round(3).tolist(), "end_xy": end.round(3).tolist(),
                       "path_length_m": round(moved, 3), "frames": len(tr), "last_frame": int(tr[-1][0]),
                       "final_region_id": best["id"] if best is not None and dist < 0.03 else None,
                       "final_region_dist": None if dist is None else round(dist, 3)})
    ids = [f["final_region_id"] for f in finals]
    ok = target is not None and ids[target] is not None and len(set(ids)) == len(ids)
    out.update(ok=bool(ok), colour=colour, n_same_colour=n, first_lift_frame=t_lift, lift_xy=lift_xy.round(3).tolist(),
               picked_track=None if target is None else target + 1,
               picked_final_region=None if target is None else ids[target],
               lift_distance=round(before[0][0], 3) if before else None,
               lift_margin=None if margin is None else round(margin, 3),
               frames_skipped=skipped, max_jump=round(max_jump, 3), tracks=finals,
               reason="" if ok else "picked track not matched to one reset region")
    return out, tracks


def sheet(rgbs, tracks, ext, meta, n=24, cols=6, scale=2):
    """Render the tracker sheet: about n evenly sampled frames plus the first lift frame, with track labels."""
    idx = list(np.unique(np.linspace(0, len(rgbs) - 1, n).round().astype(int)))
    if meta.get("first_lift_frame") is not None:
        idx = sorted(set(idx) | {meta["first_lift_frame"]})
    h, w = rgbs[0].shape[:2]
    rows = (len(idx) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * w * scale, rows * h * scale), "black")
    for k, t in enumerate(idx):
        im = Image.fromarray(rgbs[t]).resize((w * scale, h * scale), Image.NEAREST)
        draw = ImageDraw.Draw(im)
        draw.text((4, 2), f"frame {t}" + (" LIFT" if t == meta.get("first_lift_frame") else ""), fill=(255, 255, 0))
        for j, tr in enumerate(tracks, start=1):
            past = [p for p in tr if p[0] <= t]
            if not past:
                continue
            u, v = project(np.array([past[-1][1][0], past[-1][1][1], 0.06]), ext) * scale
            label = f"T{j}" if j == meta.get("picked_track") else str(j)
            draw.text((u - 4, v - 18), label, fill=(255, 0, 255))
        canvas.paste(im, ((k % cols) * w * scale, (k // cols) * h * scale))
    return canvas


def describe(m) -> str:
    """Return the vr_tracks.txt table given to the compile model."""
    if not m.get("colour"):
        return f"tracker failed: {m.get('reason')}"
    lines = [f"demonstration frames: {m['n_frames']}; picked colour {m['colour']}; {m['n_same_colour']} cubes of that "
             f"colour; first lift at frame {m['first_lift_frame']} at xy ({m['lift_xy'][0]:+.3f},{m['lift_xy'][1]:+.3f})",
             f"picked track T{m['picked_track']} (nearest track {m['lift_distance']} m from the lift, next "
             f"{m['lift_margin']} m further); track-frames without a detection {m['frames_skipped']}; largest per-frame move {m['max_jump']} m",
             f"tool's answer: reset region {m['picked_final_region']}" + ("" if m["ok"] else f" (NOT CONSISTENT: {m['reason']})"),
             "track start_xy          end_xy            path_m  final_region_id"]
    for t in m["tracks"]:
        lines.append(f"{('T' if t['track'] == m['picked_track'] else '') + str(t['track']):<5} "
                     f"({t['start_xy'][0]:+.3f},{t['start_xy'][1]:+.3f})  ({t['end_xy'][0]:+.3f},{t['end_xy'][1]:+.3f})  "
                     f"{t['path_length_m']:<6}  {t['final_region_id']}")
    return "\n".join(lines)


def run(ep_dir: Path):
    """Run the tracker on one layout dump, write its three files and return the result dict."""
    data = np.load(ep_dir / "demo.npz")
    ext = np.array(json.loads((ep_dir / "meta.json").read_text())["front_camera_extrinsic_list_last"])
    regions = json.loads((ep_dir / "regions.json").read_text())
    meta, tracks = analyse(data["rgb"], data["depth"], ext, regions)
    (ep_dir / "vr_tracks.json").write_text(json.dumps(meta, indent=1))
    (ep_dir / "vr_tracks.txt").write_text(describe(meta) + "\n")
    sheet(data["rgb"], tracks, ext, meta).save(ep_dir / "vr_track_sheet.jpg", quality=85)
    return meta


if __name__ == "__main__":
    for d in sys.argv[1:]:
        print("==", d, flush=True)
        print(describe(run(Path(d))), flush=True)
