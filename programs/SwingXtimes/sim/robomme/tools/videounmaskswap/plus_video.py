"""Evidence tool of the RoboMME-Plus VideoUnmaskSwap compile step: cube inventory and container tracks from the
conditioning video (front + wrist RGB-D of every frame; no simulator state, no model call).

What the released Plus demonstrations show (work/ana/, no simulator start):
  - the robot holds still at TCP (0, 0, 0.2) for the whole video; the wrist camera then sees the table top-down
    over x -0.22..0.31, y -0.24..0.29, the front camera sees the rest except a pillar's shadow (medium, hard) and
    the table under the hanging gripper;
  - frames ~5-36: 7-10 cubes (4.2 cm, top at z 0.033-0.035) of 5-8 colours, colours may repeat (easy: three green);
    one identical container (5 cm box, top face at z ~0.073) drops onto every cube at frame ~37 (some containers
    land on nothing: empty);
  - from then on every container wanders at once (median 3.4 mm/step, p99 ~13 mm) and keeps >= 8 cm from the others,
    through the end of the video (756 frames) and ~90-100 steps into the execution, then stops;
  - with front + wrist depth 6-11 top faces are seen per frame (a container may be hidden for a few frames).
Because the containers keep 8 cm apart and move ~3.5 mm/step, frame-to-frame association is unambiguous while a
container is seen; identity can only be lost while a container is unseen. The tracker (tasks/plus_containers.py,
shared with ButtonUnmaskSwap) records such cases as merged identity sets.

Functions:
  cube_components(rgb, depth, E, K)   coloured components in the cube height band of one RGB-D frame
  inventory(frames, idx)              cubes seen before the drop (front + wrist, several frames), numbered 1..n
  drop_frame(frames)                  first frame with container top faces
  track_video(frames, cubes, start)   ContainerTracker run over the video (continues live in the field)
  inventory_sheet(...)                numbered overlays of the cubes for the compile model
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from types import SimpleNamespace

from perception import K_DEFAULT, backproject, colour_name, project
from tasks.plus_containers import BAND, ContainerTracker, top_faces

CUBE_BAND = (0.012, 0.055)     # m; cube tops at 0.033-0.035 (demonstrations); containers' tops are above 0.062
CLUSTER = 0.03                 # m; components closer than this are one object (cubes stand >= 8 cm apart: one
                               # container each, and containers keep >= 8 cm apart in every demonstration frame)
SAME_COLOUR = 0.05             # m; components of the same colour closer than this are one object
X_RANGE = (-0.42, 0.32)
Y_MAX = 0.36


def _K(f, cam):
    K = f.get("intrinsics" if cam == "front" else "wrist_intrinsics")
    return K_DEFAULT if K is None or np.asarray(K).shape != (3, 3) else np.asarray(K, dtype=float)


def cam_data(f, cam):
    """(rgb, depth mm, extrinsic, K) of one camera of a parsed frame, or None if missing."""
    rgb = f.get("rgb" if cam == "front" else "wrist")
    dep = f.get("depth" if cam == "front" else "wrist_depth")
    ext = f.get("extrinsic" if cam == "front" else "wrist_extrinsic")
    if rgb is None or dep is None or ext is None:
        return None
    return rgb, np.asarray(dep, dtype=float).squeeze(), np.asarray(ext, dtype=float), _K(f, cam)


def cube_components(rgb, depth, E, K):
    """Coloured components of the pixels in the cube height band (one RGB-D frame).

    Returns:
        dicts: xy (world centre), colour (name), rgb (median), npx, area (m^2 in 5 mm cells), ext (xy extent).
    """
    w = backproject(depth, E, K)
    z = w[..., 2]
    ok = np.isfinite(z) & (z > CUBE_BAND[0]) & (z < CUBE_BAND[1]) & (w[..., 0] > X_RANGE[0]) & \
        (w[..., 0] < X_RANGE[1]) & (np.abs(w[..., 1]) < Y_MAX)
    hsv = np.array(Image.fromarray(rgb).convert("HSV")).astype(float)
    hue, sat, val = hsv[..., 0] * 360 / 255, hsv[..., 1] / 255, hsv[..., 2] / 255
    cls = np.where(sat < 0.22, np.where(val > 0.75, 7, np.where(val > 0.3, 8, 9)), 1 + ((hue + 30) % 360 // 60)).astype(int)
    out = []
    for c in np.unique(cls[ok]):
        lab, n = ndimage.label(ok & (cls == c), structure=np.ones((3, 3)))
        for i in range(1, n + 1):
            m = lab == i
            if m.sum() < 6:
                continue
            pts = w[m]
            ext = pts[:, :2].max(0) - pts[:, :2].min(0)
            if ext.min() < 0.006:              # a thin sliver: the edge of a tall object (pillar side)
                continue
            cells = np.unique(np.floor(pts[:, :2] / 0.005).astype(int), axis=0)
            rgbm = np.median(rgb[m], 0)
            out.append({"xy": pts[:, :2].mean(0), "colour": colour_name(rgbm), "rgb": rgbm.astype(int).tolist(),
                        "npx": int(m.sum()), "area": len(cells) * 2.5e-5, "ext": ext.round(3).tolist(),
                        "top": float(np.percentile(pts[:, 2], 90))})
    return out


def _same(a, b):
    g = {"white", "grey"}
    return a == b or (a in g and b in g)


def inventory(frames, idx):
    """Cubes seen before the containers come down, from the front and wrist cameras of the frames `idx`.

    Components of all frames and both cameras within CLUSTER of each other are one cube; its colour is the name
    with the most pixels (white faces with grey shading count as one cube). Returns cubes numbered from 1:
    {id, colour, rgb, xy, cams, frames, npx, colours (pixel votes)}.
    """
    comps = []
    for t in idx:
        for cam in ("front", "wrist"):
            c = cam_data(frames[t], cam)
            if c is None:
                continue
            for x in cube_components(*c):
                comps.append(dict(x, cam=cam, t=t))
    clusters = []
    for x in sorted(comps, key=lambda q: -q["npx"]):
        for cl in clusters:
            d = np.linalg.norm(cl["xy"] - x["xy"])
            # same colour within SAME_COLOUR: one cube partly seen by one camera (a partial view shifts the centroid)
            if d < CLUSTER or (d < SAME_COLOUR and _same(cl["m"][0]["colour"], x["colour"])):
                cl["m"].append(x)
                w = np.array([m["npx"] for m in cl["m"]], float)
                cl["xy"] = (np.array([m["xy"] for m in cl["m"]]) * w[:, None]).sum(0) / w.sum()
                break
        else:
            clusters.append({"xy": np.asarray(x["xy"], float), "m": [x]})
    cubes = []
    for cl in clusters:
        votes = {}
        for m in cl["m"]:
            votes[m["colour"]] = votes.get(m["colour"], 0) + m["npx"]
        if set(votes) <= {"white", "grey"} and "white" in votes:
            col = "white"
        else:
            col = max(votes, key=votes.get)
        best = max(cl["m"], key=lambda m: m["npx"])
        cubes.append({"colour": col, "rgb": best["rgb"], "xy": np.round(cl["xy"], 4).tolist(),
                      "cams": sorted({m["cam"] for m in cl["m"]}), "npx": int(sum(m["npx"] for m in cl["m"])),
                      "colours": votes, "ext": best["ext"]})
    cubes.sort(key=lambda c: (c["xy"][0], c["xy"][1]))
    for i, c in enumerate(cubes):
        c["id"] = i + 1
    return cubes


def tops(f):
    """Container top faces of one parsed frame (front and wrist, unmerged), for drop detection and sheets."""
    out = []
    for cam in ("front", "wrist"):
        c = cam_data(f, cam)
        if c is not None:
            out += top_faces(c[1], c[2], c[3])
    return out


def drop_frame(frames, first=1):
    """Index of the first frame that shows container top faces (None if there is none)."""
    for t in range(first, len(frames)):
        if tops(frames[t]):
            return t
    return None


def step_obs(f, step):
    """The tracker's observation view of a parsed frame."""
    return SimpleNamespace(step=step, depth=None if f.get("depth") is None else np.asarray(f["depth"], float).squeeze(),
                           extrinsic=f.get("extrinsic"),
                           wrist_depth=None if f.get("wrist_depth") is None else np.asarray(f["wrist_depth"], float).squeeze(),
                           wrist_extrinsic=f.get("wrist_extrinsic"), wrist_K=f.get("wrist_intrinsics"))


def track_video(frames, cubes, start=0, log=None, keep_every=0):
    """Run the container tracker over the video frames from `start`.

    The tracker keys are the cube ids (int); containers that came down on no cube get keys "empty<k>". Steps of
    the video are numbered from -len(frames) so that the execution continues at step 0 with the same tracker.

    Returns:
        (tracker, snaps): snaps holds (frame index, tracker snapshot) every `keep_every` frames (0: none).
    """
    tr = ContainerTracker({c["id"]: np.array(c["xy"][:2], float) for c in cubes}, log=log)
    n = len(frames)
    snaps = []
    for t in range(start, n):
        f = frames[t]
        tcp = None if f.get("eef") is None else np.asarray(f["eef"], float)[:3]
        tr.observe(step_obs(f, t - n), tcp=tcp)
        if keep_every and (t % keep_every == 0 or t == n - 1):
            snaps.append((t, tr.snapshot()))
    return tr, snaps


def _label(dr, u, v, text, col):
    dr.rectangle([u - 1, v - 1, u + 6 * len(text) + 1, v + 9], fill=(0, 0, 0))
    dr.text((u, v - 1), text, fill=col)


def inventory_sheet(frames, t, cubes, scale=3):
    """Front and wrist images of frame t, enlarged, with every inventory cube's id drawn next to it."""
    ims = []
    for cam in ("front", "wrist"):
        c = cam_data(frames[t], cam)
        if c is None:
            continue
        rgb, _, E, K = c
        im = Image.fromarray(rgb).resize((rgb.shape[1] * scale, rgb.shape[0] * scale), Image.NEAREST)
        dr = ImageDraw.Draw(im)
        for q in cubes:
            u, v = project(np.array([q["xy"][0], q["xy"][1], 0.035]), E, K) * scale
            if 0 <= u < im.width and 0 <= v < im.height:
                dr.ellipse([u - 4, v - 4, u + 4, v + 4], outline=(255, 0, 255), width=2)
                _label(dr, u + 7, v - 14, str(q["id"]), (255, 255, 0))
        dr.text((4, 4), f"{cam} camera, video frame {t}", fill=(255, 255, 0))
        ims.append(im)
    W = sum(i.width for i in ims)
    out = Image.new("RGB", (W, max(i.height for i in ims)))
    x = 0
    for i in ims:
        out.paste(i, (x, 0))
        x += i.width
    return out


def describe_inventory(cubes) -> str:
    lines = ["id colour   xy (m)            seen by       pixel colours"]
    for c in cubes:
        lines.append(f"{c['id']:2d} {c['colour']:8s} ({c['xy'][0]:+.3f}, {c['xy'][1]:+.3f})  {'+'.join(c['cams']):12s}  "
                     + ", ".join(f"{k} {v}" for k, v in sorted(c["colours"].items(), key=lambda kv: -kv[1])))
    return "\n".join(lines)
