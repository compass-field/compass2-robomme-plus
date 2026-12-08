"""Evidence tool of the RoboMME-Plus VideoUnmask compile step: which cube each container hides, from the
conditioning video (front + wrist RGB-D of every frame; no simulator state, no model call).

What the released Plus demonstrations show (work/ana/, no simulator start):
  - the robot holds still at TCP (0, 0, 0.2) for the whole video (144 frames easy, 232 medium/hard); the wrist camera
    sees the near half of the table, the front camera the rest (two tall pillars hide wedges of it on medium/hard);
  - the cubes do NOT all appear at once: they come in waves (a few cubes appear, a container drops onto each of them
    ~30 frames later, then the next wave appears elsewhere: drops at frames ~45, ~96, ~136, ~184, ~224); 6 (easy) or
    9-11 (medium, hard) containers in the end; distractor colours (orange, yellow, purple, black, white) besides the
    target colours;
  - containers never move after landing (track displacement 0 in all three videos);
  - hard: bright ring patterns of light sweep over the table and the objects (they change the apparent colour of a
    cube in single frames, not over the whole time it is visible).

Method: in every frame, coloured components in the cube height band of both cameras, minus the walls of containers
that have landed (band pixels within 4 cm of a container top seen in the same frame) and pillar footprints, are
clustered over time by position (cubes do not move); a cluster seen in at least MIN_FRAMES frames is a cube, its
colour is the pixel vote over all frames (each frame's vote capped so that one bright frame cannot dominate). At the
end of the video the container tops (several frames fused) are matched one-to-one to the cubes (minimum distance,
within BIND); a container without a cube is empty.

Functions:
  inventory(frames, occluders)        cubes (id, colour, xy, first/last frame, votes), numbered by (x, y)
  containers(frames, idx, occluders)  container tops of the last frames, fused
  bind(cubes, tops)                   {cube id: container index}
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from perception import backproject
from tasks.plus_containers import top_faces
from plus_video import cam_data, cube_components, _same

WALL = 0.04          # m; cube-band components this close to a container top seen in the same frame are its walls
CLUSTER = 0.03       # m; components closer than this over time are one cube (cubes stand >= 8 cm apart)
SAME_COLOUR = 0.05   # m; same colour within this distance: one cube seen partly
MIN_FRAMES = 3       # frames a cube must be seen in
BIND = 0.045         # m; a cube is under the container whose top centre is within this distance
FRAME_CAP = 400      # pixels; one frame's colour vote is capped at this many pixels
ACHROMATIC = {"white", "grey", "gray", "black"}
WHITE_REF = 225.0    # median RGB of the container tops in the demonstrations' plain light (measured: 214-236)
GAIN_MIN, GAIN_MAX = 0.6, 3.5
PILLAR_IN = 0.02     # m; components this far inside a pillar disc's radius (its margin is 3 cm) are its faces, any colour


def frame_tops(f, occluders=()):
    out = []
    for cam in ("front", "wrist"):
        c = cam_data(f, cam)
        if c is None:
            continue
        out += [dict(d, cam=cam) for d in top_faces(c[1], c[2], c[3], exclude=list(occluders) if cam == "front" else ())]
    return out


def light_gain(frames, occluders=(), n_last=6):
    """Per-channel light correction from the white container tops of the last video frames (geometry: pixels in the
    container-top height band, front and wrist): gains that bring their median RGB to WHITE_REF, clipped to
    [GAIN_MIN, GAIN_MAX]. None if too few top pixels are seen. Coloured, dim or bright light changes the measured
    colour of every object; the containers are white in every scene, so they show the light."""
    from tasks.plus_containers import BAND
    px = []
    for f in frames[max(0, len(frames) - n_last):]:
        for cam in ("front", "wrist"):
            c = cam_data(f, cam)
            if c is None:
                continue
            rgb, dep, E, K = c
            w = backproject(dep, E, K)
            z = w[..., 2]
            m = np.isfinite(z) & (z > BAND[0]) & (z < BAND[1]) & (w[..., 0] > -0.4) & (w[..., 0] < 0.16) & (np.abs(w[..., 1]) < 0.3)
            for o, r in occluders:
                m &= np.linalg.norm(w[..., :2] - np.asarray(o)[:2], axis=-1) > r
            if m.sum():
                px.append(np.asarray(rgb)[m].reshape(-1, 3))
    if not px:
        return None
    px = np.concatenate(px).astype(float)
    if len(px) < 200:
        return None
    med = np.median(px, 0)
    if med.min() < 8:
        return None
    return np.clip(WHITE_REF / med, GAIN_MIN, GAIN_MAX).round(3).tolist()


def inventory(frames, occluders=(), idx=None, gain="auto"):
    """Cubes seen in the video (see the module docstring), numbered from 1 by (x, y).

    Returns dicts: id, colour, rgb, xy, cams, npx, colours (capped pixel votes), first/last (frames seen), cover (first
    frame with a container top within BIND, None if never covered in the video), n_frames, ext.
    """
    idx = range(len(frames)) if idx is None else idx
    if gain == "auto":
        try:
            gain = light_gain(frames, occluders)
        except Exception:
            gain = None
    comps, tops_t = [], {}
    for t in idx:
        tops = [np.asarray(d["xy"], float) for d in frame_tops(frames[t], occluders)]
        tops_t[t] = tops
        for cam in ("front", "wrist"):
            c = cam_data(frames[t], cam)
            if c is None:
                continue
            for x in cube_components(*c, gain=gain):
                xy = np.asarray(x["xy"], float)
                if any(np.linalg.norm(xy - p) < WALL for p in tops):
                    continue
                if any(np.linalg.norm(xy - np.asarray(o)[:2]) < r - PILLAR_IN for o, r in occluders):
                    continue        # inside a pillar's footprint: its faces (geometry, whatever their colour)
                # pillar sides (grey, shaded) near a pillar footprint are not cubes; a coloured component there is
                # a cube next to the pillar (stress test with wider pillars: the only blue cube was dropped)
                if x["colour"] in ACHROMATIC and any(np.linalg.norm(xy - np.asarray(o)) < r for o, r in occluders):
                    continue
                comps.append(dict(x, cam=cam, t=t))
    clusters = []
    for x in sorted(comps, key=lambda q: -q["npx"]):
        for cl in clusters:
            d = np.linalg.norm(cl["xy"] - x["xy"])
            if d < CLUSTER or (d < SAME_COLOUR and _same(cl["m"][0]["colour"], x["colour"])):
                cl["m"].append(x)
                w = np.array([m["npx"] for m in cl["m"]], float)
                cl["xy"] = (np.array([m["xy"] for m in cl["m"]]) * w[:, None]).sum(0) / w.sum()
                break
        else:
            clusters.append({"xy": np.asarray(x["xy"], float), "m": [x]})
    cubes = []
    for cl in clusters:
        t0 = min(m["t"] for m in cl["m"])
        # covered: the first frame after the cluster appeared with a container top on it; evidence after that is the
        # container's walls, not the cube
        cover = next((t for t in sorted(tops_t) if t > t0 and any(np.linalg.norm(cl["xy"] - p) < BIND for p in tops_t[t])), None)
        mm = [m for m in cl["m"] if cover is None or m["t"] < cover]
        ts = sorted({m["t"] for m in mm})
        if len(ts) < MIN_FRAMES:
            continue
        per = {}
        for m in mm:
            per.setdefault((m["t"], m["cam"]), {}).setdefault(m["colour"], 0)
            per[(m["t"], m["cam"])][m["colour"]] += m["npx"]
        votes = {}
        for v in per.values():
            tot = sum(v.values())
            s = min(1.0, FRAME_CAP / max(tot, 1))
            for k, n in v.items():
                votes[k] = votes.get(k, 0) + n * s
        achrom = {"white", "grey", "black"}
        if set(votes) <= {"white", "grey"} and "white" in votes:
            col = "white"
        else:
            col = max(votes, key=votes.get)
        # a cluster that is never covered and still seen at the end of the video is not a hidden cube (every cube is
        # covered in this task): the wall of a container whose top face no camera sees (image edge), a pillar face or
        # another static structure; any colour (tinted light colours pillar faces too)
        if cover is None and ts[-1] >= len(frames) - 3:
            continue
        sel = [m for m in mm if _same(m["colour"], col)] or mm
        w = np.array([m["npx"] for m in sel], float)
        xy = (np.array([m["xy"] for m in sel]) * w[:, None]).sum(0) / w.sum()
        best = max(sel, key=lambda m: m["npx"])
        cubes.append({"colour": col, "rgb": best["rgb"], "xy": np.round(xy, 4).tolist(),
                      "cams": sorted({m["cam"] for m in mm}), "npx": int(sum(m["npx"] for m in mm)),
                      "colours": {k: int(v) for k, v in sorted(votes.items(), key=lambda kv: -kv[1])},
                      "first": ts[0], "last": ts[-1], "cover": cover, "n_frames": len(ts), "ext": best["ext"],
                      "best_t": best["t"], "best_cam": best["cam"], "gain": gain})
    cubes.sort(key=lambda c: (c["xy"][0], c["xy"][1]))
    for i, c in enumerate(cubes):
        c["id"] = i + 1
    return cubes


def containers(frames, idx, occluders=()):
    """Container tops seen in the frames `idx` (static containers), clustered; [(xy, n frames seen)]."""
    pts = []
    for t in idx:
        f = frames[t]
        for d in frame_tops(f, occluders):
            pts.append((np.asarray(d["xy"], float), t, d["cam"]))
    cl = []
    for xy, t, cam in sorted(pts, key=lambda p: p[2] != "wrist"):
        for c in cl:
            if np.linalg.norm(c["xy"] - xy) < 0.025:
                c["pts"].append(xy)
                c["ts"].add(t)
                break
        else:
            cl.append({"xy": xy, "pts": [xy], "ts": {t}})
    out = []
    for c in cl:
        if len(c["ts"]) >= max(1, len(idx) // 3):
            out.append({"xy": np.median(np.array(c["pts"]), 0), "n": len(c["ts"])})
    return out


def bind(cubes, tops):
    """One-to-one cube -> container top (minimum total distance, each pair within BIND). Returns {cube id: top index}."""
    if not cubes or not tops:
        return {}
    C = np.array([[np.linalg.norm(np.asarray(c["xy"]) - np.asarray(t["xy"])) for t in tops] for c in cubes])
    r, k = linear_sum_assignment(C)
    return {cubes[i]["id"]: int(j) for i, j in zip(r, k) if C[i, j] < BIND}


def seen_at(f, xy, z=0.021, tol=0.012):
    """Cameras of frame f that see the table point (xy, z) directly (depth at its pixel agrees within tol)."""
    from perception import project
    out = []
    for cam in ("front", "wrist"):
        c = cam_data(f, cam)
        if c is None:
            continue
        rgb, dep, E, K = c
        p = np.array([xy[0], xy[1], z])
        u, v = project(p, E, K)
        if not (2 <= u < dep.shape[1] - 2 and 2 <= v < dep.shape[0] - 2):
            continue
        cz = (E[:, :3] @ p + E[:, 3])[2] * 1000.0
        d = dep[int(round(v)), int(round(u))]
        if d > 0 and abs(d - cz) < tol * 1000.0 + 25.0:
            out.append(cam)
    return out


def drop_times(frames, tops, occluders=()):
    """First frame in which each final container top (static) is seen within 2.5 cm, in either camera."""
    out = [None] * len(tops)
    for t in range(len(frames)):
        if all(x is not None for x in out):
            break
        ft = frame_tops(frames[t], occluders)
        for j, tp in enumerate(tops):
            if out[j] is None and any(np.linalg.norm(np.asarray(d["xy"]) - np.asarray(tp["xy"])) < 0.025 for d in ft):
                out[j] = t
    return out


def classify(frames, cubes, tops, occluders=()):
    """Per final container: 'cube' (bound cube id), 'empty' (its spot was seen bare before the drop), or 'unseen'.

    Returns a list of dicts: {xy, drop, cube (id or None), state, seen_frames (front, wrist counts before the drop)}.
    """
    b = bind(cubes, tops)
    inv = {j: k for k, j in b.items()}
    drops = drop_times(frames, tops, occluders)
    out = []
    for j, tp in enumerate(tops):
        t1 = drops[j] if drops[j] is not None else len(frames)
        win = range(max(0, t1 - 30), max(0, t1 - 1))
        nf = nw = 0
        for t in win:
            cams = seen_at(frames[t], tp["xy"])
            nf += "front" in cams
            nw += "wrist" in cams
        k = inv.get(j)
        state = "cube" if k is not None else ("empty" if (nf + nw) >= 5 else "unseen")
        out.append({"xy": np.round(np.asarray(tp["xy"], float), 4).tolist(), "drop": drops[j], "cube": k, "state": state,
                    "seen": [nf, nw]})
    return out


def final_containers(frames, last, occluders=()):
    """Container tops at the start of control: the first control frame (`last`, parsed; from the start pose the wrist
    camera sees the whole table), plus tops of the last video frames that it does not show."""
    tops = containers([last], [0], occluders)
    n = len(frames)
    for t in containers(frames, list(range(max(0, n - 6), n)), occluders):
        if all(np.linalg.norm(np.asarray(t["xy"]) - np.asarray(u["xy"])) > 0.025 for u in tops):
            tops.append(t)
    return tops


def static_tracker(classes, occluders=(), log=None, step=0):
    """A StaticContainerTracker (tasks/plus_containers.py) on the static containers: key = the bound cube id, else
    "empty<k>" (spot seen bare) or "unseen<k>" (spot never seen before the drop)."""
    from tasks.plus_containers import StaticContainerTracker as ContainerTracker
    keys, ne, nu = {}, 0, 0
    for c in classes:
        if c["cube"] is not None:
            k = c["cube"]
        elif c["state"] == "empty":
            ne += 1
            k = f"empty{ne}"
        else:
            nu += 1
            k = f"unseen{nu}"
        keys[k] = np.asarray(c["xy"], float)
    tr = ContainerTracker(keys, occluders=occluders, log=log)
    tr.started, tr.start_step = True, step - 1
    for t in tr.tracks:
        t.seen, t.last_seen = 1, step - 1
        t.hist = [(step - 1, t.pos.copy())]
    return tr


def inventory_sheet(frames, cubes, half=28, scale=3, cols=4):
    """One tile per cube: the camera image of the frame where it was seen best, cropped around it and enlarged, with
    its inventory number and a magenta ring."""
    from PIL import Image, ImageDraw
    from perception import project
    tiles = []
    S = 2 * half * scale
    for q in cubes:
        f = frames[q["best_t"]]
        c = cam_data(f, q["best_cam"])
        im = Image.new("RGB", (S, S + 14))
        if c is not None:
            rgb, _, E, K = c
            u, v = project(np.array([q["xy"][0], q["xy"][1], 0.021]), E, K)
            u0 = int(np.clip(round(u) - half, 0, rgb.shape[1] - 2 * half))
            v0 = int(np.clip(round(v) - half, 0, rgb.shape[0] - 2 * half))
            crop = Image.fromarray(rgb[v0:v0 + 2 * half, u0:u0 + 2 * half]).resize((S, S), Image.NEAREST)
            dr = ImageDraw.Draw(crop)
            cu, cv = (u - u0) * scale, (v - v0) * scale
            r = 14 if q["best_cam"] == "front" else 30
            dr.ellipse([cu - r, cv - r, cu + r, cv + r], outline=(255, 0, 255), width=2)
            im.paste(crop, (0, 14))
        dr = ImageDraw.Draw(im)
        dr.text((3, 1), f"object {q['id']}  ({q['best_cam']}, frame {q['best_t']})", fill=(255, 255, 0))
        tiles.append(im)
    if not tiles:
        return Image.new("RGB", (S, S))
    rows = (len(tiles) + cols - 1) // cols
    out = Image.new("RGB", (min(cols, len(tiles)) * (S + 4), rows * (S + 18)), (40, 40, 40))
    for i, t in enumerate(tiles):
        out.paste(t, ((i % cols) * (S + 4), (i // cols) * (S + 18)))
    return out


def describe_inventory(cubes, classes=None) -> str:
    lines = ["id colour   xy (m)            seen by       video frames  median RGB       pixel colours (votes)"]
    for c in cubes:
        v = c.get("colours") or {}
        tot = sum(v.values()) or 1
        doubt = "  [colour doubtful]" if v and max(v.values()) / tot < 0.6 else ""
        rgb = c.get("rgb") or [0, 0, 0]
        lines.append(f"{c['id']:2d} {c['colour']:8s} ({c['xy'][0]:+.3f}, {c['xy'][1]:+.3f})  {'+'.join(c['cams']):12s}  "
                     f"{c['first']:3d}-{c['last']:3d}       ({int(rgb[0]):3d},{int(rgb[1]):3d},{int(rgb[2]):3d})  "
                     + ", ".join(f"{k} {v}" for k, v in v.items()) + doubt)
    g = next((c.get("gain") for c in cubes if c.get("gain")), None)
    if g:
        lines.append(f"\nColour names and median RGB are corrected for the light (per-channel gains {g}, measured on the "
                     f"white container tops); the image tiles are uncorrected.")
    if classes is not None:
        n = len(classes)
        nc = sum(1 for c in classes if c["cube"] is not None)
        ne = sum(1 for c in classes if c["state"] == "empty")
        nu = n - nc - ne
        lines.append(f"\nContainers at the start of control: {n}; over an inventory object: {nc}; whose place was seen "
                     f"empty before it came down: {ne}; whose place no camera saw before it came down: {nu}.")
    return "\n".join(lines)
