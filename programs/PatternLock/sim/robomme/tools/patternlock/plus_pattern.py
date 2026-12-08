#!/usr/bin/env python3
"""Read the drawn pattern from a PatternLock conditioning video (evidence of the compile step; never raises).

The video shows the robot drawing a pattern with a vertical stick over a grid of disks: it moves to the first node,
then from node to node; the node the stick reaches turns red for a while (the benchmark's own highlight). The
pattern is a sequence of grid cells (row, col), rows from the top of the front image (world -x .. +x), columns from
the left (world -y .. +y), 1-based as in the benchmark's subgoal texts ("move from grid (1, 1) to grid (5, 4)").
Plus patterns: 3 / 6 / 10 segments (easy / medium / hard demos), with long jumps that pass over other nodes without
stopping (those do not light up).

Two independent trackers over the video frames (each frame: front RGB-D, extrinsic, robot state, frame index; the
frames may be a uniform subsample of the video):
  A  stops: the stick tip (TCP; the video stick is straight, rpy (pi, 0, 0) in every demo frame) at drawing height
     (z < STOP_ZMAX) dwelling within STOP_R spacings of a node: speed below STOP_V per video frame. The expert stops
     at every pattern node (0-1 mm/frame) and passes over the others at 4-9 mm/frame (demos, work/ana/traj.py).
  B  highlight onsets: a node shows >= RED_MIN red disk-height pixels after being dark for OFF_MIN frames
     (debounces an arm occluding a lit node). In the demos only pattern nodes light (work/ana/red1.py).
Both run on the video grid (`plus_grid.fit_frames` on the first frames). `read_pattern` returns both readings, the
frames they came from (for the contact sheet) and the checks; any failure is reported in `errors`.
"""
from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plus_grid import backproject_c, fit_union, red_counts, RED_MIN  # noqa: E402

STOP_ZMAX = 0.10       # m: drawing height (demo strokes at TCP z 0.066-0.070)
STOP_R = 0.30          # spacings: a stop belongs to the nearest node within this distance
STOP_V = 0.0015        # m per video frame: a stop (pattern nodes 0-1 mm/frame, pass-overs >= 4 mm/frame)
OFF_MIN = 20           # video frames a node must be dark before a new onset counts
HOLD_MIN = 45          # video frames from a node's onset before it can light again (light time: Plus demos ~47-50
                       # frames, original RoboMME 40 steps)
STOP_MIN = 2           # frames (indices) a stop must last


def cell(k, nc):
    return [int(k // nc) + 1, int(k % nc) + 1]


def _speeds(P, idx, half=2):
    """Per-frame tip speed (m per video frame index): displacement between the frames `half` before and after,
    divided by their index difference (robust to frame drops and to millimetre noise)."""
    n = len(P)
    if n < 2:
        return np.zeros(n)
    out = np.empty(n)
    for i in range(n):
        a, b = max(0, i - half), min(n - 1, i + half)
        out[i] = np.linalg.norm(P[b] - P[a]) / max(float(idx[b] - idx[a]), 1.0)
    return out


def tracker_stops(frames, nodes, spacing):
    """Tracker A: nodes where the tip stops at drawing height, in order (consecutive repeats merged)."""
    tips, idx = [], []
    for f in frames:
        e = f.get("eef")
        if e is None or not np.all(np.isfinite(np.asarray(e, dtype=float)[:3])):
            continue
        tips.append(np.asarray(e, dtype=float)[:3])
        idx.append(int(f.get("src_index", len(idx))))
    if len(tips) < 3:
        return {"seq": [], "frames": [], "error": "no robot state in the video frames"}
    P, idx = np.array(tips), np.array(idx)
    # window of the speed: +-2 frames on a full-rate video, +-1 frame on a subsampled one (short stops survive)
    v = _speeds(P, idx, half=2 if np.median(np.diff(idx)) <= 1 else 1)
    d = np.linalg.norm(P[:, None, :2] - nodes[None, :, :2], axis=-1)
    k = d.argmin(1)
    near = (d[np.arange(len(P)), k] < STOP_R * spacing) & (P[:, 2] < STOP_ZMAX)
    stop = near & (v < STOP_V)
    seq, at, runs = [], [], []
    i = 0
    while i < len(P):
        if not stop[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(P) and stop[j + 1] and k[j + 1] == k[i]:
            j += 1
        if idx[j] - idx[i] + 1 >= STOP_MIN or j > i:
            runs.append((int(k[i]), int(idx[i]), int(idx[j]), float(d[i:j + 1, k[i]].min())))
        i = j + 1
    for node, a, b, dm in runs:
        if seq and seq[-1] == node:
            continue
        seq.append(node)
        at.append(a)
    return {"seq": seq, "frames": at, "runs": runs}


def tracker_red(frames, nodes):
    """Tracker B: nodes in order of highlight onset."""
    last_lit, last_on = {}, {}
    onsets = []
    counts_log = []
    for f in frames:
        if f.get("rgb") is None or f.get("depth") is None:
            continue
        i = int(f.get("src_index", 0))
        try:
            w = backproject_c(f["depth"], f["extrinsic"])
            c = red_counts(f["rgb"], w, nodes)
        except Exception:
            continue
        for n in np.nonzero(c >= RED_MIN)[0]:
            n = int(n)
            prev = last_lit.get(n)
            # a new lighting: dark for OFF_MIN frames and at least HOLD_MIN frames after the node's last onset (an
            # arm passing in front of a lit node makes it reappear within its light time)
            if prev is None or (i - prev > OFF_MIN and i - last_on.get(n, -10 ** 6) >= HOLD_MIN):
                onsets.append((i, n, int(c[n])))
                last_on[n] = i
            last_lit[n] = i
        if c.max() >= RED_MIN:
            counts_log.append((i, int(c.argmax()), int(c.max())))
    onsets.sort()
    seq, at = [], []
    for i, n, _ in onsets:
        if seq and seq[-1] == n:
            continue
        seq.append(n)
        at.append(i)
    return {"seq": seq, "frames": at, "onsets": onsets}


def checks(seq, n_nodes):
    errs = []
    if len(seq) < 2:
        errs.append("fewer than 2 nodes")
    if any(not 0 <= s < n_nodes for s in seq):
        errs.append("node out of range")
    if any(a == b for a, b in zip(seq[:-1], seq[1:])):
        errs.append("a node repeated consecutively")
    return errs


def read_pattern(frames, log=print):
    """Run the grid fit and both trackers on parsed video frames. Never raises.

    Returns:
        dict(grid (video lattice summary), nodes, nr, nc, A, B, agree, errors).
    """
    out = {"errors": [], "A": {"seq": [], "frames": []}, "B": {"seq": [], "frames": []}, "agree": False}
    try:
        if not frames:
            out["errors"].append("no video frames")
            return out
        # grid: the union of the disks seen in frames spread over the video (the arm hides different disks in
        # different frames)
        ks = sorted(set(np.linspace(0, len(frames) - 1, min(24, len(frames))).round().astype(int).tolist()))
        L, _ = fit_union([frames[k] for k in ks if frames[k].get("depth") is not None])
        k0 = 0
        if L is None:
            out["errors"].append("no grid found in the video frames")
            return out
        nodes = L["nodes"]
        out.update(nodes=nodes, nr=L["nr"], nc=L["nc"], grid_frame=k0,
                   grid={k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v)
                         for k, v in L.items() if k not in ("nodes", "centre")} | {"centre": np.round(L["centre"], 4).tolist()})
        try:
            out["A"] = tracker_stops(frames, nodes, L["spacing"])
        except Exception as exc:
            out["errors"].append(f"tracker A: {exc!r}")
            out["A"] = {"seq": [], "frames": [], "error": traceback.format_exc()[-600:]}
        try:
            out["B"] = tracker_red(frames, nodes)
        except Exception as exc:
            out["errors"].append(f"tracker B: {exc!r}")
            out["B"] = {"seq": [], "frames": [], "error": traceback.format_exc()[-600:]}
        nn = len(nodes)
        out["A"]["checks"] = checks(out["A"]["seq"], nn)
        out["B"]["checks"] = checks(out["B"]["seq"], nn)
        out["agree"] = bool(out["A"]["seq"] and out["A"]["seq"] == out["B"]["seq"] and not out["A"]["checks"])
    except Exception as exc:
        out["errors"].append(f"read_pattern: {exc!r}")
        out["traceback"] = traceback.format_exc()[-1500:]
    return out


# ---------------------------------------------------------------------------------------------------------------
# images for the compile step
def _project(points, extrinsic, K=None):
    K = np.array([[128.0, 0, 128.0], [0, 128.0, 128.0], [0, 0, 1.0]]) if K is None else K
    E = np.asarray(extrinsic, dtype=float)
    cam = np.asarray(points) @ E[:, :3].T + E[:, 3]
    return np.stack([K[0, 0] * cam[..., 0] / cam[..., 2] + K[0, 2], K[1, 1] * cam[..., 1] / cam[..., 2] + K[1, 2]], -1)


def grid_overlay(rgb, nodes, nc, extrinsic, scale=4, z=0.017):
    """Enlarged crop of the grid with each node labelled 'r,c' (1-based)."""
    P = np.c_[nodes, np.full(len(nodes), z)]
    uv = _project(P, extrinsic)
    u0, v0 = np.maximum(uv.min(0) - 22, 0).astype(int)
    u1, v1 = np.minimum(uv.max(0) + 22, 255).astype(int)
    im = Image.fromarray(np.ascontiguousarray(rgb)).crop((u0, v0, u1, v1))
    im = im.resize((im.width * scale, im.height * scale), Image.NEAREST)
    dr = ImageDraw.Draw(im)
    for k, (u, v) in enumerate(uv):
        r, c = cell(k, nc)
        x, y = (u - u0) * scale, (v - v0) * scale
        dr.text((x - 10, y + 12), f"{r},{c}", fill=(255, 255, 0))
    return im


def contact_sheet(frames, picks, nodes, nc, cols=6, tile=192):
    """Contact sheet of video frames `picks` [(list index, label)], each cropped around the grid and labelled."""
    if not picks:
        return None
    ext = frames[0]["extrinsic"]
    P = np.c_[nodes, np.full(len(nodes), 0.017)]
    uv = _project(P, ext)
    u0, v0 = np.maximum(uv.min(0) - 40, 0).astype(int)
    u1, v1 = np.minimum(uv.max(0) + 30, 255).astype(int)
    v0 = max(v0 - 40, 0)            # room for the stick above the grid
    rows = (len(picks) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile, rows * tile), "black")
    for n, (i, label) in enumerate(picks):
        im = Image.fromarray(np.ascontiguousarray(frames[i]["rgb"])).crop((u0, v0, u1, v1)).resize((tile, tile))
        ImageDraw.Draw(im).text((3, 2), str(label), fill=(255, 255, 0))
        sheet.paste(im, ((n % cols) * tile, (n // cols) * tile))
    return sheet


def evidence_files(d: Path, frames, res, max_tiles=48):
    """Write grid_overlay.png, video_sheet.jpg and pattern.txt into the dump directory `d`. Never raises."""
    d = Path(d)
    lines = []
    try:
        if "nodes" not in res:
            lines.append("No grid was found in the video; the trackers did not run.")
            (d / "pattern.txt").write_text("\n".join(lines) + "\n")
            return
        nodes, nr, nc = res["nodes"], res["nr"], res["nc"]
        grid_overlay(frames[res.get("grid_frame") or 0]["rgb"], nodes, nc, frames[0]["extrinsic"]).save(d / "grid_overlay.png")
        idx = [int(f.get("src_index", i)) for i, f in enumerate(frames)]
        pos = {v: i for i, v in enumerate(idx)}
        picks = []
        for name, key in (("A stop", "A"), ("B lit", "B")):
            for node, fi in zip(res[key]["seq"], res[key]["frames"]):
                if fi in pos:
                    picks.append((pos[fi], fi, f"{name} {cell(node, nc)} f{fi}"))
                if key == "A":            # a few frames later: the node's light, if it lit
                    later = [i for i, v in enumerate(idx) if fi + 6 <= v <= fi + 14]
                    if later:
                        picks.append((later[0], idx[later[0]], f"after stop {cell(node, nc)} f{idx[later[0]]}"))
        # evenly spaced frames fill the rest
        n_even = max(0, min(max_tiles - len(picks), 18))
        for i in np.linspace(0, len(frames) - 1, n_even).round().astype(int) if n_even else []:
            picks.append((int(i), idx[int(i)], f"f{idx[int(i)]}"))
        picks = sorted({(p[0], p[2]) for p in picks}, key=lambda x: x[0])[:max_tiles]
        sh = contact_sheet(frames, picks, nodes, nc)
        if sh is not None:
            sh.save(d / "video_sheet.jpg", quality=88)
        fmt = lambda s: " -> ".join(f"({a},{b})" for a, b in (cell(k, nc) for k in s)) or "(none)"
        lines += [f"Video grid: {nr} x {nc} nodes, labelled 'row,col' in grid_overlay.png (rows from the top of the "
                  f"image, columns from the left), spacing {res['grid'].get('spacing')} m.",
                  f"Video: {len(frames)} frames (frame indices {idx[0]}..{idx[-1]}).",
                  f"Tracker A (the stick tip stops at a node, from the robot state): {fmt(res['A']['seq'])} at frames "
                  f"{res['A']['frames']}" + (f"; checks: {res['A']['checks']}" if res['A'].get('checks') else ""),
                  f"Tracker B (a node turns red, from the front camera): {fmt(res['B']['seq'])} at frames "
                  f"{res['B']['frames']}" + (f"; checks: {res['B']['checks']}" if res['B'].get('checks') else ""),
                  "The trackers agree." if res.get("agree") else "The trackers DISAGREE or one is empty."]
        if res.get("errors"):
            lines.append(f"Tracker errors: {res['errors']}")
    except Exception as exc:
        lines.append(f"(evidence files incomplete: {exc!r})")
    (d / "pattern.txt").write_text("\n".join(lines) + "\n")


def summary(res):
    """JSON-safe summary of a read_pattern result."""
    out = {k: v for k, v in res.items() if k != "nodes"}
    if "nodes" in res:
        out["nodes"] = np.round(res["nodes"], 4).tolist()
    return json.loads(json.dumps(out, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)))
