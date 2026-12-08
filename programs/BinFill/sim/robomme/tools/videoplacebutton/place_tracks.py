#!/usr/bin/env python3
"""Track the target disks, the named cube and the button presses through a VideoPlaceButton video.

Disk and cube tracker, an evidence tool of the compile step; it reads only the front RGB-D frames of the
conditioning video, the robot's own TCP readings recorded with them (when present), the camera extrinsic and
the reset region table. It serves the original RoboMME and RoboMME-Plus:

  - disks: flat raised regions (top below 2 cm) of any non-neutral colour, fragments within 3 cm merged, sizes
    normalised by the squared camera distance. The ring colour is not assumed (Plus varies it).
  - disk tracks over every frame, by global assignment against constant-velocity predictions. Disks move in
    *motion windows*: one exchange by sliding at the end of the video in original hard episodes; in the Plus
    demonstrations a pair (sometimes two pairs at once) exchanges places by a half turn at almost every step of
    the video. Each window is summarised by the tracks that changed place; a window whose moved tracks do not
    end on each other's places (a lost track) is flagged.
  - rests of the named cube (still at cube height for at least 6 frames) and the disk track under each;
  - button presses: the TCP within 3 cm (xy) of the button region and below 5 cm (measured on the Plus
    demonstrations: presses reach 0.026 m);
  - the tool's own reading of the instruction ("right before/after", "first/last placed before/after"):
    the referenced rest on a disk, its track and the final position of that track.

Writes into each episode directory:
  vpb_tracks.json   machine-readable result (used by the cross-check and for the disk positions)
  vpb_tracks.txt    the table given to the compile model
  vpb_track_sheet.jpg  tracker sheet: key frames with disk track ids (magenta) and cube rests (yellow)

Usage: $PY tools/videoplacebutton/place_tracks.py <ep dir> [<ep dir> ...]
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from perception import ROBOT_X_MAX, detect_regions, project  # noqa: E402

DISK_TOP_MAX = 0.02      # m; disks are flat regions whose top is below 2 cm (measured top 0.009)
DISK_MIN_PX_NORM = 25.0  # disk pixels x (camera distance in m)^2: a full disk shows 51-78 (original and Plus)
FRAG_PX_NORM = 4.0       # smallest fragment kept before merging
REST_Z = (0.03, 0.06)    # m; cube top while resting on the table (0.042) or on a disk (0.047)
REST_STILL = 0.005       # m; a rest frame is within this of the previous rest frame
REST_MIN_FRAMES = 6      # minimum length of a rest segment, in frames
ON_DISK = 0.035          # m; rests on a disk lie within 0.012 of the disk track, all other rests at least 0.058 away
MOVING = 0.003           # m per frame; a track faster than this is moving
PRESS_XY, PRESS_Z = 0.03, 0.05   # m; TCP near the button and low: a press
NEUTRAL = ("white", "grey", "black")


def merge_fragments(regs, ext):
    """Merge disk pieces within 3 cm of each other into one disk; sizes normalised by the squared camera distance."""
    def norm_px(r):
        zc = float(ext[2, :3] @ np.array([r.centre[0], r.centre[1], 0.009]) + ext[2, 3])
        return r.n_pixels * zc * zc
    pieces = [(np.array(r.centre[:2]), norm_px(r)) for r in regs]
    out = []
    for xy, px in sorted(pieces, key=lambda p: -p[1]):
        if px < FRAG_PX_NORM:
            continue
        for o in out:
            if np.linalg.norm(o["xy"] - xy) < 0.03:
                o["xy"] = (o["xy"] * o["px"] + xy * px) / (o["px"] + px)
                o["px"] += px
                break
        else:
            out.append({"xy": xy.copy(), "px": px})
    return out


def is_disk(r):
    """A flat raised region of a non-neutral colour (a target disk, whatever its ring colour)."""
    return r.kind == "raised" and r.top_z < DISK_TOP_MAX and r.colour not in NEUTRAL


class _Cube:
    """A cached cube detection (centre, top_z, n_pixels)."""

    def __init__(self, x):
        self.centre, self.top_z, self.n_pixels = x[0], x[1], x[2]


def detections(rgbs, depths, ext, colour):
    """Per frame: the merged full-size disks and the largest region of the named cube colour (or None)."""
    disks, cubes = [], []
    for rgb, depth in zip(rgbs, depths):
        regs = detect_regions(rgb, depth, ext)
        disks.append([d for d in merge_fragments([r for r in regs if is_disk(r)], ext) if d["px"] >= DISK_MIN_PX_NORM])
        cs = [r for r in regs if r.colour == colour and r.top_z > 0.02 and r.n_pixels >= 6]
        cubes.append(max(cs, key=lambda r: r.n_pixels) if cs else None)
    return disks, cubes


def count_disks(disks):
    """Number of disks: the largest count seen in at least 15 frames (the arm hides disks for long stretches)."""
    counts = Counter(len(d) for d in disks)
    need = min(15, max(counts.values()))
    return max(c for c, k in counts.items() if k >= need)


def track_disks(disks, n, times):
    """Follow the n disks through every frame.

    Tracks start from the first frame showing all n disks. At each frame, detections are assigned to the tracks'
    constant-velocity predictions (Hungarian); a detection about twice a disk's size (two disks overlapping in
    the image) may serve two tracks; a track without a detection coasts. A track's velocity decays to zero when it
    stands still or is not seen for 12 frames.

    Returns:
        (tracks, t0): per track `pos` (list of (frame, xy)) and `ref` (its size); the first tracked frame.
    """
    t0 = next(t for t, d in enumerate(disks) if len(d) == n)
    tracks = [{"pos": [(t0, d["xy"].copy())], "p": d["xy"].copy(), "v": np.zeros(2), "seen": times[t0], "ref": d["px"]}
              for d in disks[t0]]
    for tr in tracks:     # reference size: the largest detection at its first place in the first 30 frames
        sizes = [d["px"] for t in range(t0, min(t0 + 30, len(disks))) for d in disks[t] if np.linalg.norm(d["xy"] - tr["p"]) < 0.01]
        tr["ref"] = max(sizes + [tr["ref"]])
    mean_ref = float(np.mean([tr["ref"] for tr in tracks]))
    for t in range(t0 + 1, len(disks)):
        dets = disks[t]
        now = times[t]
        if dets:
            cand = []
            for d in dets:
                cand.append(d)
                if d["px"] > 1.6 * mean_ref:
                    cand.append(d)
            pred = [tr["p"] + tr["v"] * (now - tr["seen"]) for tr in tracks]
            cost = np.array([[np.linalg.norm(p - d["xy"]) for d in cand] for p in pred])
            for i, j in zip(*linear_sum_assignment(cost)):
                tr = tracks[i]
                dt = max(now - tr["seen"], 1)
                gate = 0.02 + 1.5 * float(np.linalg.norm(tr["v"])) * dt + 0.006 * dt
                if cost[i, j] > gate:
                    continue
                step = cand[j]["xy"] - tr["p"]
                if np.linalg.norm(step) > 0.004 * dt:
                    tr["v"] = 0.5 * step / dt + 0.5 * tr["v"]
                else:
                    tr["v"] = 0.3 * tr["v"]
                tr["p"] = cand[j]["xy"].copy()
                tr["seen"] = now
                tr["pos"].append((t, tr["p"].copy()))
        for tr in tracks:
            if now - tr["seen"] > 12:
                tr["v"] = np.zeros(2)
    return tracks, t0


OFF_PLACE = 0.02         # m; a detection farther than this from every place is a disk in transit
MIRROR = 0.03            # m; tolerance of the point-symmetry test of a pair (both disks turn about their midpoint)
WIN_GAP = 3              # frames; active frames closer than this belong to one exchange window


def make_occluded(depths, ext):
    """Return occluded(t, xy): True if something stands above the table at world xy in frame t (arm, cube)."""
    from perception import K_DEFAULT
    R, tv = ext[:, :3], ext[:, 3]
    cache = {}

    def occluded(t, xy):
        if xy[0] < ROBOT_X_MAX + 0.03:       # the region table drops everything behind this line (robot base)
            return True
        u, v = project(np.array([xy[0], xy[1], 0.009]), ext)
        u, v = int(round(u)), int(round(v))
        if (t, u, v) in cache:
            return cache[(t, u, v)]
        dep = np.asarray(depths[t]).squeeze()
        h, w = dep.shape[:2]
        if not (2 <= u < w - 2 and 2 <= v < h - 2):
            cache[(t, u, v)] = True
            return True
        vs, us = np.mgrid[v - 2:v + 3, u - 2:u + 3]
        d = dep[v - 2:v + 3, u - 2:u + 3].astype(float) / 1000.0
        cam = np.stack([(us - K_DEFAULT[0, 2]) / K_DEFAULT[0, 0] * d, (vs - K_DEFAULT[1, 2]) / K_DEFAULT[1, 1] * d, d], -1)
        z = ((cam - tv) @ R)[..., 2]
        z = z[d > 0]
        res = bool(len(z) and np.median(z) > 0.03)
        cache[(t, u, v)] = res
        return res
    return occluded


ELLIPSE_B = 0.155        # m; half-width of a pair's path across the pair axis (fitted on the Plus demonstrations)


def smooth_sweep(cands, jump=np.radians(45), hold=np.radians(45), keep=8):
    """Total signed angle swept along the smoothest path through per-frame candidate angles (modulo pi).

    Each frame contributes one of its candidates (a step of at most `jump`) or a hold at the previous angle
    (cost `hold`); the path of least total cost wins. Returns radians.
    """
    def wrap(x):
        return (x + np.pi / 2) % np.pi - np.pi / 2
    states = [(0.0, a, 0.0) for a in cands[0]]               # (cost, angle, sweep)
    for frame in cands[1:]:
        nxt = []
        for cost, ang, sw in states:
            nxt.append((cost + hold, ang, sw))
            for b in frame:
                dlt = wrap(b - ang)
                if abs(dlt) <= jump:
                    nxt.append((cost + abs(dlt), b, sw + dlt))
        nxt.sort(key=lambda s_: s_[0])
        seen, states = set(), []
        for s_ in nxt:                       # one state per angle (degree), so that holds cannot crowd out moves
            key = int(round(np.degrees(s_[1])))
            if key not in seen:
                seen.add(key)
                states.append(s_)
            if len(states) >= keep:
                break
    return min(states, key=lambda s_: s_[0])[2] if states else 0.0


def exchange_windows(disks, places, t0, occluded=None):
    """Read the place exchanges of the video from the disks in transit, without following identities frame by frame.

    Model (measured on the three Plus demonstrations, where frame-by-frame following loses identities when the
    arm hides a moving disk or two pairs move at once): the disks stand on a fixed set of places; in a motion
    window one or more pairs exchange places, the two disks of a pair turning about the pair's midpoint
    (point-symmetric at every frame; an ellipse whose axis along the pair is half the pair distance). A detection
    in transit is explained by pair (A, B) if it lies in the band between A and B along their axis and its mirror
    image about the midpoint is also seen (or the mirror point is not visible because nothing is detected there).
    Pairs are chosen greedily by the number of window frames they explain; the angular sweep about the midpoint
    tells an exchange (half turn) from a return (full turn).

    Returns:
        list of windows: frames, pairs [(A, B)] of place indices with support and sweep (degrees), unexplained
        detections, exchange (bool per pair).
    """
    T = len(disks)
    P = np.asarray(places)
    n = len(P)
    off = [[d["xy"] for d in disks[t] if np.min(np.linalg.norm(P - d["xy"], axis=1)) > OFF_PLACE] if t >= t0 else []
           for t in range(T)]
    active = [t for t in range(T) if off[t]]
    wins = []
    for t in active:
        if wins and t - wins[-1][1] <= WIN_GAP:
            wins[-1][1] = t
        else:
            wins.append([t, t])
    out = []
    for a, b in wins:
        frames = [t for t in range(a, b + 1) if off[t]]
        pts = [(t, x) for t in frames for x in off[t]]
        used = set()
        pairs = []
        left = list(range(len(pts)))
        while True:
            best = None
            for i in range(n):
                for j in range(i + 1, n):
                    if i in used or j in used:
                        continue
                    M = (P[i] + P[j]) / 2
                    d = np.linalg.norm(P[j] - P[i]) / 2
                    u = (P[j] - P[i]) / (2 * d)
                    strong, weak = [], []
                    for k in left:
                        t, x = pts[k]
                        along = float((x - M) @ u)
                        if abs(along) > d + 0.02:
                            continue
                        mirror = 2 * M - x
                        others = [y for y in off[t] if np.linalg.norm(y - x) > 1e-6]
                        if any(np.linalg.norm(y - mirror) < MIRROR for y in others):
                            strong.append(k)          # both disks of the pair seen, point-symmetric
                            continue
                        # Mirror not seen: a detection on the pair's path while the mirror point is hidden (or
                        # nothing else is in transit) is weaker evidence.
                        perp = float((x - M) @ np.array([-u[1], u[0]]))
                        on_path = abs(np.hypot(along / d, perp / ELLIPSE_B) - 1.0) < 0.3
                        if on_path and (not others or (occluded is not None and occluded(t, mirror))):
                            weak.append(k)
                    key = (len({pts[k][0] for k in strong}), len({pts[k][0] for k in strong + weak}))
                    if best is None or key > best[0]:
                        best = (key, (i, j), strong + weak)
            if best is None:
                break
            (n_strong, n_all), _, _ = best
            if n_strong < 3 and n_all < max(6, 0.4 * len(frames)):
                break
            best = (n_all, best[1], best[2])
            fr, (i, j), expl = best
            M = (P[i] + P[j]) / 2
            u = (P[j] - P[i]) / np.linalg.norm(P[j] - P[i])
            w = np.array([-u[1], u[0]])
            d = np.linalg.norm(P[j] - P[i]) / 2
            # Angle of the pair about its midpoint, modulo a half turn (the two disks are symmetric), unwrapped
            # over the frames along the smoothest path through the explained detections (a detection of another
            # move costs a hold instead of a jump).
            by_t = {}
            for k in expl:
                t, x = pts[k]
                by_t.setdefault(t, []).append(np.arctan2(float((x - M) @ w) / ELLIPSE_B, float((x - M) @ u) / d) % np.pi)
            sweep = smooth_sweep([by_t[t] for t in sorted(by_t)])
            pairs.append({"places": [i, j], "frames_explained": fr, "strong_frames": n_strong,
                          "sweep_deg": round(float(np.degrees(sweep)))})
            used.update((i, j))
            left = [k for k in left if k not in set(expl)]
        out.append({"frames": [a, b], "n_frames_in_transit": len(frames), "pairs": pairs, "unexplained": len(left)})
    # A move can be cut into two windows when the arm hides the moving disks for a few frames. Every exchange in
    # the Plus demonstrations took 29-31 frames, two exchanges of the same pair back to back at least 62: windows
    # that move the same pair within a span of 45 frames are one move, their sweeps add up.
    # A pair with mirrored support in at least 5 frames is an exchange (no full turn was ever seen) unless its
    # sweep is a full turn; a pair with weaker support only if its sweep is a half turn.
    for k, w in enumerate(out):
        for pr in w["pairs"]:
            pr.setdefault("carried", 0)
            pr.setdefault("carried_strong", 0)
            total = pr["sweep_deg"] + pr["carried"]
            strong = pr["strong_frames"] + pr["carried_strong"]
            nxt = out[k + 1] if k + 1 < len(out) and out[k + 1]["frames"][1] - w["frames"][0] <= 45 else None
            same = next((q for q in nxt["pairs"] if q["places"] == pr["places"]), None) if nxt else None
            if same is not None:
                same["carried"], same["carried_strong"] = total, strong
                pr["exchange"], pr["continued"] = False, True
            elif strong >= 5:
                pr["exchange"] = abs(total) < 270
            else:
                pr["exchange"] = bool(90 < abs(total) < 270)
    return out


def at(track, t):
    """Track position at frame t (last known position at or before t, else the first one)."""
    past = [p for p in track["pos"] if p[0] <= t]
    return (past[-1] if past else track["pos"][0])[1]


def motion_windows(tracks, T):
    """Frames in which some track moves, grouped into windows (gaps up to 8 frames merged)."""
    moving = set()
    for tr in tracks:
        pos = tr["pos"]
        for (ta, pa), (tb, pb) in zip(pos, pos[1:]):
            if np.linalg.norm(pb - pa) > MOVING * (tb - ta) and np.linalg.norm(pb - pa) > 0.006:
                moving.update(range(ta, tb + 1))
    wins = []
    for t in sorted(moving):
        if wins and t - wins[-1][1] <= 8:
            wins[-1][1] = t
        else:
            wins.append([t, t])
    return [(max(a - 2, 0), min(b + 2, T - 1)) for a, b in wins]


def window_summary(tracks, wins):
    """Per window: the tracks that changed place, where from and to, and whether they closed a permutation."""
    out = []
    for a, b in wins:
        before = [at(tr, a) for tr in tracks]
        after = [at(tr, b) for tr in tracks]
        moved = [i for i in range(len(tracks)) if np.linalg.norm(after[i] - before[i]) > 0.02]
        # Closed: every moved track ends within 2 cm of a place another moved track left.
        closed = all(min((np.linalg.norm(after[i] - before[j]) for j in moved if j != i), default=9) < 0.02 for i in moved)
        out.append({"frames": [int(a), int(b)], "moved_tracks": [i + 1 for i in moved],
                    "moves": {str(i + 1): [np.round(before[i], 3).tolist(), np.round(after[i], 3).tolist()] for i in moved},
                    "closed": bool(closed)})
    return out


def cube_rests(cubes):
    """Segments in which the named cube rests at cube height and stays still."""
    segs, cur = [], None
    for t, c in enumerate(cubes):
        ok = c is not None and REST_Z[0] < c.top_z < REST_Z[1]
        xy = np.array(c.centre[:2]) if ok else None
        if ok and cur is not None and np.linalg.norm(xy - cur["xys"][-1]) < REST_STILL and t - cur["t1"] <= 3:
            cur["t1"] = t
            cur["xys"].append(xy)
            continue
        if cur is not None and len(cur["xys"]) >= REST_MIN_FRAMES:
            segs.append(cur)
        cur = {"t0": t, "t1": t, "xys": [xy]} if ok else None
    if cur is not None and len(cur["xys"]) >= REST_MIN_FRAMES:
        segs.append(cur)
    merged = []      # consecutive segments at the same place (the arm hid the cube for a while)
    for s in segs:
        s["xy"] = np.median(np.array(s["xys"]), axis=0)
        if merged and np.linalg.norm(merged[-1]["xy"] - s["xy"]) < 0.02:
            merged[-1]["t1"] = s["t1"]
            merged[-1]["xys"] += s["xys"]
            merged[-1]["xy"] = np.median(np.array(merged[-1]["xys"]), axis=0)
        else:
            merged.append(s)
    return merged


def button_presses(eef, button_xy):
    """Frames where the TCP is within PRESS_XY of the button and below PRESS_Z, grouped into presses."""
    if eef is None or button_xy is None or not np.isfinite(eef).any():
        return None
    near = [t for t, e in enumerate(eef) if np.isfinite(e[0]) and np.linalg.norm(e[:2] - button_xy) < PRESS_XY and e[2] < PRESS_Z]
    out = []
    for t in near:
        if out and t - out[-1][1] <= 3:
            out[-1][1] = t
        else:
            out.append([t, t])
    return out


def read_instruction(instr):
    """The tool's reading of the instruction: (which, side), which in {first, last}, side in {before, after}.

    "right before" = the last placement before the press, "right after" = the first placement after it.
    """
    s = instr.lower()
    side = "before" if re.search(r"\bbefore the button", s) else ("after" if re.search(r"\bafter the button", s) else None)
    if side is None:
        return None, None
    if re.search(r"\blast\b", s):
        which = "last"
    elif re.search(r"\bfirst\b", s):
        which = "first"
    else:                  # "right before" / "right after"
        which = "last" if side == "before" else "first"
    return which, side


def nearest_region(final_disks, xy, tol=0.03):
    """Return the id of the final disk region within `tol` of `xy` (the nearest one), or None."""
    if not final_disks:
        return None
    fr = min(final_disks, key=lambda r: np.linalg.norm(np.array(r["centre"][:2]) - xy))
    return fr["id"] if np.linalg.norm(np.array(fr["centre"][:2]) - xy) < tol else None


def load_dump(ep_dir: Path):
    """Read a layout dump: metadata, frames, depth, TCP readings (or None), extrinsic and frame times."""
    meta = json.loads((ep_dir / "meta.json").read_text())
    data = np.load(ep_dir / "demo.npz")
    ext = np.array(meta["front_camera_extrinsic_list_last"])
    eef = data["eef"] if "eef" in data.files else None
    times = data["src_index"] if "src_index" in data.files else np.arange(len(data["rgb"]))
    return meta, data["rgb"], data["depth"], eef, ext, np.asarray(times, dtype=float)


def analyse(ep_dir: Path):
    """Track disks, cube rests and presses in one layout dump and read the disk the instruction refers to.

    Returns:
        (res, tracks, rgbs, ext): the result written to vpb_tracks.json, the raw disk tracks, the frames, the extrinsic.
    """
    meta, rgbs, depths, eef, ext, times = load_dump(ep_dir)
    instr = meta["task_goal"][0]
    m = re.search(r"the (\w+) cube", instr)
    colour = m.group(1) if m else None
    cache = ep_dir / "vpb_dets.json"      # per-frame detections, reused when the tracker is rerun on a dump
    if cache.exists() and json.loads(cache.read_text()).get("n") == len(rgbs) and json.loads(cache.read_text()).get("colour") == colour:
        c = json.loads(cache.read_text())
        disks = [[{"xy": np.array(d[0]), "px": d[1]} for d in f] for f in c["disks"]]
        cubes = [None if x is None else _Cube(x) for x in c["cubes"]]
    else:
        disks, cubes = detections(rgbs, depths, ext, colour)
        cache.write_text(json.dumps({"n": len(rgbs), "colour": colour,
                                     "disks": [[[d["xy"].tolist(), d["px"]] for d in f] for f in disks],
                                     "cubes": [None if r is None else [list(r.centre), r.top_z, r.n_pixels] for r in cubes]}))
    T = len(rgbs)
    final = json.loads((ep_dir / "regions.json").read_text())
    final_disks = [r for r in final if r["kind"] == "raised" and r["top_z"] < DISK_TOP_MAX and r["colour"] not in NEUTRAL]
    buttons = [r for r in final if r["colour"] in ("white", "grey") and 0.025 < r["top_z"] < 0.045]
    button_xy = np.array(buttons[0]["centre"][:2]) if buttons else None
    n = count_disks(disks)
    t0 = next(t for t, d in enumerate(disks) if len(d) == n)
    places = np.array([d["xy"] for d in disks[t0]])
    # Primary reading: place exchanges per motion window. Identity k = the disk that stood on place k at frame t0.
    xw = exchange_windows(disks, places, t0, make_occluded(depths, ext))
    who = list(range(n))                     # who[place] = identity standing there
    history = [(t0, list(who))]
    for w in xw:
        for pr in w["pairs"]:
            if pr["exchange"]:
                i, j = pr["places"]
                who[i], who[j] = who[j], who[i]
        history.append((w["frames"][1], list(who)))

    def who_at(t):
        return [h for h in history if h[0] <= t][-1][1] if t >= t0 else history[0][1]

    tracks = []                              # per identity: positions at every change (for the sheet and `at`)
    for ident in range(n):
        tracks.append({"pos": [(ft, places[wh.index(ident)].copy()) for ft, wh in history]})
    # Cross-check reading: frame-by-frame following.
    followed, _ = track_disks(disks, n, times)
    rests = cube_rests(cubes)
    presses = button_presses(eef, button_xy)
    out_tracks = []
    for k, tr in enumerate(tracks, start=1):
        final_xy = tr["pos"][-1][1]
        # The follower's track that started on the same place
        fo = min(followed, key=lambda f: np.linalg.norm(f["pos"][0][1] - tr["pos"][0][1]))
        fo_end = fo["pos"][-1][1]
        out_tracks.append({"track": k, "start_xy": np.round(tr["pos"][0][1], 3).tolist(), "final_xy": np.round(final_xy, 3).tolist(),
                           "times_moved": sum(1 for (fa, wa), (fb, wb) in zip(history, history[1:]) if wa.index(k - 1) != wb.index(k - 1)),
                           "final_region_id": nearest_region(final_disks, final_xy),
                           "followed_final_xy": np.round(fo_end, 3).tolist(),
                           "followed_agrees": bool(np.linalg.norm(fo_end - final_xy) < 0.02)})
    out_rests = []
    for i, s in enumerate(rests):
        k = int(np.argmin(np.linalg.norm(places - s["xy"], axis=1)))
        dist = float(np.linalg.norm(places[k] - s["xy"]))
        ident = who_at(s["t0"] + 2)[k] if dist < ON_DISK else None
        # A pair exchange that involves the place under the resting cube (the cube's disk moved during the rest)
        moved_during = [w["frames"] for w in xw if w["frames"][0] < s["t1"] and w["frames"][1] > s["t0"]
                        and any(k in pr["places"] and pr["exchange"] for pr in w["pairs"])] if dist < ON_DISK else []
        out_rests.append({"rest": i, "frames": [int(s["t0"]), int(s["t1"])], "xy": np.round(s["xy"], 3).tolist(),
                          "disk_track": ident + 1 if ident is not None else None, "disk_distance_m": round(dist, 3),
                          "disk_moved_during_rest": moved_during})
    on_disk = [r for r in out_rests if r["disk_track"] is not None]
    which, side = read_instruction(instr)
    press_t = presses[0][0] if presses else None
    chosen_rest = None
    if which and on_disk:
        if press_t is not None:
            pool = [r for r in on_disk if (r["frames"][1] < press_t if side == "before" else r["frames"][0] > press_t)]
        else:   # no press measured: the original order (first rest on a disk = before, second = after)
            pool = on_disk[:1] if side == "before" else on_disk[1:2]
        if pool:
            chosen_rest = pool[-1] if which == "last" else pool[0]
    chosen = chosen_rest["disk_track"] if chosen_rest else None
    ct = next((t for t in out_tracks if t["track"] == chosen), None)
    ends = [t["final_region_id"] for t in out_tracks]
    wsum = [{"frames": w["frames"], "pairs": [[p["places"][0] + 1, p["places"][1] + 1] for p in w["pairs"] if p["exchange"]],
             "other": [p for p in w["pairs"] if not p["exchange"] and not p.get("continued")], "unexplained": w["unexplained"],
             "n_frames_in_transit": w["n_frames_in_transit"]} for w in xw]
    clean = all(w["unexplained"] <= max(3, 0.1 * w["n_frames_in_transit"]) and not w["other"] for w in wsum)
    consistent = bool(None not in ends and len(set(ends)) == len(ends) and chosen is not None)
    res = {"instruction": instr, "colour": colour, "reading": {"which": which, "side": side}, "n_frames": T,
           "frame_times": [float(times[0]), float(times[-1])], "n_disks": n, "first_tracked_frame": int(t0),
           "places": np.round(places, 3).tolist(),
           "button_presses": presses, "motion_windows": wsum, "windows_clean": clean, "consistent": consistent,
           "tracks": out_tracks, "cube_rests": out_rests, "chosen_rest": chosen_rest["rest"] if chosen_rest else None,
           "chosen_track": chosen, "chosen_final_region": ct["final_region_id"] if ct else None,
           "chosen_final_xy": ct["final_xy"] if ct else None, "final_disk_regions": [r["id"] for r in final_disks]}
    return res, tracks, rgbs, ext


def describe(res) -> str:
    """Return the vpb_tracks.txt table given to the compile model."""
    L = [f"video frames: {res['n_frames']}; disks: {res['n_disks']}; motion windows (disks changing places): "
         f"{len(res['motion_windows'])}; tool self-check consistent: {res['consistent']}"]
    pr = res["button_presses"]
    L.append("button presses (frames where the robot's fingertip is down on the button): "
             + ("not measurable (no robot readings)" if pr is None else (", ".join(f"{a}-{b}" for a, b in pr) or "none seen")))
    L.append(f"rests of the {res['colour']} cube (still at cube height), in order (disk_track None = on the bare table):")
    L.append("rest frames        xy                disk_track  distance_m")
    for r in res["cube_rests"]:
        L.append(f"{r['rest']:<4} {r['frames'][0]:>4}-{r['frames'][1]:<6}  ({r['xy'][0]:+.3f},{r['xy'][1]:+.3f})   "
                 f"{str(r['disk_track']):<10}  {r['disk_distance_m']}")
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
             "final_region_id  (a second, frame-by-frame reading agrees; it often loses disks that cross)")
    for t in res["tracks"]:
        L.append(f"  {t['track']:<5} ({t['start_xy'][0]:+.3f},{t['start_xy'][1]:+.3f})  ({t['final_xy'][0]:+.3f},{t['final_xy'][1]:+.3f})  "
                 f"{t['times_moved']:<11}  {str(t['final_region_id']):<15}  {t['followed_agrees']}")
    rd = res["reading"]
    L.append(f"tool reading: instruction asks for the {rd['which']} placement on a disk {rd['side']} the press -> rest "
             f"{res['chosen_rest']} -> track {res['chosen_track']} -> final position {res['chosen_final_xy']} -> final region "
             f"{res['chosen_final_region']}")
    return "\n".join(L)


def sheet(res, tracks, rgbs, ext, scale=2, cols=4, max_frames=16):
    """Render the tracker sheet: first frame, one frame per cube rest, the presses, the last frame."""
    T = len(rgbs)
    idx = [0] + [(r["frames"][0] + r["frames"][1]) // 2 for r in res["cube_rests"]]
    idx += [a for a, _ in (res["button_presses"] or [])]
    idx.append(T - 1)
    idx = sorted(set(int(i) for i in idx))
    if len(idx) > max_frames:
        keep = np.linspace(0, len(idx) - 1, max_frames).round().astype(int)
        idx = [idx[k] for k in sorted(set(keep))]
    try:
        font = ImageFont.load_default(size=22)
    except TypeError:
        font = ImageFont.load_default()

    def label(dr, u, v, text, colour):
        box = dr.textbbox((u, v), text, font=font)
        dr.rectangle([box[0] - 2, box[1] - 1, box[2] + 2, box[3] + 1], fill=(0, 0, 0))
        dr.text((u, v), text, fill=colour, font=font)

    h, w = rgbs[0].shape[:2]
    rows = (len(idx) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * w * scale, rows * h * scale), "black")
    for k, t in enumerate(idx):
        im = Image.fromarray(rgbs[t]).resize((w * scale, h * scale), Image.NEAREST)
        dr = ImageDraw.Draw(im)
        label(dr, 4, 2, f"frame {t}", (255, 255, 0))
        for n_, tr in enumerate(tracks, start=1):
            xy = at(tr, t)
            u, v = project(np.array([xy[0], xy[1], 0.01]), ext) * scale
            label(dr, u + 16, v - 10, f"D{n_}", (255, 0, 255))
        for r in res["cube_rests"]:
            if r["frames"][0] <= t <= r["frames"][1]:
                u, v = project(np.array([r["xy"][0], r["xy"][1], 0.045]), ext) * scale
                label(dr, u - 30, v - 40, f"rest {r['rest']}", (255, 255, 0))
        for a, b in (res["button_presses"] or []):
            if a <= t <= b:
                label(dr, 4, 30, "PRESS", (255, 80, 80))
        canvas.paste(im, ((k % cols) * w * scale, (k // cols) * h * scale))
    return canvas


def run(ep_dir: Path):
    """Run the tracker on one layout dump, write its three files and return the result dict."""
    res, tracks, rgbs, ext = analyse(ep_dir)
    (ep_dir / "vpb_tracks.json").write_text(json.dumps(res, indent=1))
    (ep_dir / "vpb_tracks.txt").write_text(describe(res) + "\n")
    sheet(res, tracks, rgbs, ext).save(ep_dir / "vpb_track_sheet.jpg", quality=85)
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
