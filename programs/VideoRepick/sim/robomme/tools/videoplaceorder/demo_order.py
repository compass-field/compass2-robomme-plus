#!/usr/bin/env python3
"""Recover the order in which the VideoPlaceOrder demonstration placed the cube on the purple target disks.

Demonstration tracker, an evidence tool of the compile step: it also reports which final disk region each target
is after a possible swap. Evidence only; the compile model decides. Inputs are observations of the reset:
demo.npz (front RGB frames and the robot's own finger opening and end-effector readings per frame), meta.json
(camera extrinsic), regions.json (regions of the last frame). No simulator state.

Method
  releases : the finger opening goes from holding a 4 cm cube (0.010-0.033 m for >= 8 frames) to open
             (> 0.036 m); the gripper xy in the last holding frame is where the cube was put down.
  matching : a release within 5 cm of a disk position is a placement on that disk. Disks only move in a swap,
             and a swap exchanges two positions, so the set of disk positions is the same before and after:
             the final disk regions serve for matching.
  swap     : after the last release, in frames where the arm stands still above 0.12 m (it holds still during
             the swap), a disk position that shows no purple for several frames and purple for several others
             was vacated: the two vacated positions exchanged their disks. A position hidden by the still arm is
             empty in every such frame and is not counted.

Usage: demo_order.py <layout dump dir> [...]

Writes per episode: order.txt (table for the compile prompt), order.json and the tracker sheet order_sheet.png.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Label font of the tracker sheet; the bitmap default font is used when no scalable font is available.
try:
    FONT = ImageFont.truetype("DejaVuSans-Bold.ttf", 22)
except Exception:
    try:
        FONT = ImageFont.load_default(size=22)
    except Exception:
        FONT = ImageFont.load_default()

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from perception import project  # noqa: E402

HOLD_MIN, HOLD_MAX, OPEN_MIN = 0.010, 0.033, 0.036   # finger opening (m): holding a 4 cm cube / open
HOLD_FRAMES = 8          # a shorter hold is the finger passing through on its way to closed (button press)
MATCH = 0.05             # m; a release within 5 cm (xy) of a disk counts as a placement on it (evaluator radius)
STILL_Z = 0.12           # m; minimum end-effector height of a swap frame (the arm holds still at about 0.2 m)
ABSENT = 0.05            # purple fraction in the 9x9 window below which a disk position is empty
ABSENT_FRAMES = 5        # empty frames needed to call a position vacated
CROP = (40, 50, 216, 180)   # u0, v0, u1, v1 (pixels) of the table area in the 256x256 front image
SCALE = 3                # enlargement of the crops on the tracker sheet


def purple_mask(rgb):
    """Return a boolean mask of the purple disk pixels of an RGB image."""
    f = rgb.astype(int)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    return (r > 100) & (b > 120) & (g < 0.8 * np.minimum(r, b))


def releases(g, eef):
    """Find the cube releases of the demonstration.

    Args:
        g: Finger opening per frame in metres.
        eef: End-effector position per frame (m, base frame).

    Returns:
        A list of (frame, xy, z), one per opening of the gripper after holding a cube for at least
        HOLD_FRAMES frames; xy and z are the end-effector position in the last holding frame.
    """
    ev, run = [], 0
    for i in range(len(g)):
        if HOLD_MIN < g[i] < HOLD_MAX:
            run += 1
            continue
        if g[i] > OPEN_MIN and run >= HOLD_FRAMES:
            ev.append((i, eef[i - 1, :2].copy(), float(eef[i - 1, 2])))
        if g[i] > OPEN_MIN or g[i] <= HOLD_MIN:
            run = 0
    return ev


def presence(rgb, centres, E, frames):
    """Return the purple fraction in a 9x9 pixel window at each disk position, shape (n disks, n frames)."""
    px = [tuple(int(round(x)) for x in project(np.array([c[0], c[1], 0.009]), E)) for c in centres]
    pres = np.zeros((len(centres), len(frames)))
    for n, i in enumerate(frames):
        m = purple_mask(rgb[i])
        for k, (u, v) in enumerate(px):
            pres[k, n] = m[max(v - 4, 0):v + 5, max(u - 4, 0):u + 5].mean()
    return pres


def crop_img(rgb):
    """Crop the table area of a front image and enlarge it by SCALE for the tracker sheet."""
    u0, v0, u1, v1 = CROP
    return Image.fromarray(rgb[v0:v1, u0:u1]).resize(((u1 - u0) * SCALE, (v1 - v0) * SCALE), Image.NEAREST)


def to_px(xy, E, z=0.009):
    """Project a world point (xy at height z, metres) to pixel coordinates of the enlarged crop."""
    u, v = project(np.array([xy[0], xy[1], z]), E)
    return (u - CROP[0]) * SCALE, (v - CROP[1]) * SCALE


def process(d: Path):
    """Track the placements of layout dump `d`, write its three files and return a one-line summary."""
    z = np.load(d / "demo.npz")
    meta = json.loads((d / "meta.json").read_text())
    regions = json.loads((d / "regions.json").read_text())
    E = np.array(meta["front_camera_extrinsic_list_last"], dtype=float)
    rgb = z["rgb"]
    g, eef = z["gripper"][:, 0].astype(float), z["eef"].astype(float)
    disks = [r for r in regions if r["colour"] in ("purple", "magenta") and r["half_extent"][2] < 0.012
             and max(r["half_extent"][:2]) > 0.028]
    centres = [np.array(r["centre"][:2]) for r in disks]
    rel = releases(g, eef)

    # Swap: disk positions vacated after the last release, read in frames where the arm holds still.
    after = rel[-1][0] if rel else 0
    frames = [i for i in range(max(after, 1), len(rgb))
              if eef[i, 2] > STILL_Z and np.linalg.norm(eef[i, :3] - eef[i - 1, :3]) < 0.001]
    pres = presence(rgb, centres, E, frames) if frames and disks else np.zeros((len(disks), 0))
    empty = (pres < ABSENT).sum(axis=1) if pres.size else np.zeros(len(disks), dtype=int)
    vacated = [k for k in range(len(disks)) if empty[k] >= ABSENT_FRAMES and pres.shape[1] - empty[k] >= ABSENT_FRAMES]
    swap = {}
    window = []
    if len(vacated) == 2:
        a, b = vacated
        swap = {disks[a]["id"]: disks[b]["id"], disks[b]["id"]: disks[a]["id"]}
        cols = np.where((pres[a] < ABSENT) | (pres[b] < ABSENT))[0]
        window = [frames[c] for c in cols]

    lines = [f"frames {len(rgb)}; purple disk regions in the final frame {[r['id'] for r in disks]}; "
             f"releases of a held cube {len(rel)}"]
    lines.append("swap after the placements: " + (
        f"regions {disks[vacated[0]]['id']} and {disks[vacated[1]]['id']} exchanged their disks "
        f"(both positions empty in frames {window[0]}-{window[-1]})" if swap else
        f"none detected" + (f" (positions found empty: {[disks[k]['id'] for k in vacated]}: unclear)" if vacated else "")))
    lines.append("release frame  gripper_xy        z      put on disk at region   that disk is now region")
    placements = []
    for n, (f, xy, ez) in enumerate(rel, start=1):
        dist = [float(np.linalg.norm(c - xy)) for c in centres]
        k = int(np.argmin(dist)) if dist else -1
        if k < 0 or dist[k] > MATCH:
            lines.append(f"{n:<7} {f:<6} ({xy[0]:+.3f},{xy[1]:+.3f})  {ez:.3f}  none (nearest disk "
                         f"{min(dist) if dist else 0:.3f} m away): not on a target")
            continue
        at = disks[k]["id"]
        now = swap.get(at, at)
        placements.append((f, at, now))
        lines.append(f"{n:<7} {f:<6} ({xy[0]:+.3f},{xy[1]:+.3f})  {ez:.3f}  {at:<22}  {now}")
    lines.append("placement order on targets (tracker): " + ", ".join(
        f"{k}: region {now}" for k, (_, _, now) in enumerate(placements, start=1)))
    (d / "order.txt").write_text("\n".join(lines) + "\n")
    (d / "order.json").write_text(json.dumps({"order_regions": [now for _, _, now in placements],
                                              "n_releases": len(rel), "swap": swap}))

    # Tracker sheet: the scene just after every release (numbered), swap frames if any, the final frame with ids.
    panels = []
    for n, (f, xy, _) in enumerate(rel, start=1):
        im = crop_img(rgb[min(f + 2, len(rgb) - 1)])
        dr = ImageDraw.Draw(im)
        u, v = to_px(xy, E, 0.05)
        dr.ellipse([u - 10, v - 10, u + 10, v + 10], outline=(255, 255, 0), width=2)
        dr.text((6, 4), f"release {n} (frame {f})", fill=(255, 255, 0), font=FONT)
        panels.append(im)
    if window:
        for f in (window[0], window[len(window) // 2], window[-1]):
            im = crop_img(rgb[f])
            ImageDraw.Draw(im).text((6, 4), f"swap, frame {f}", fill=(255, 0, 255), font=FONT)
            panels.append(im)
    im = crop_img(rgb[-1])
    dr = ImageDraw.Draw(im)
    for r in disks:
        u, v = to_px(r["centre"], E)
        dr.rectangle([u + 26, v - 14, u + 56, v + 14], fill=(0, 0, 0))
        dr.text((u + 30, v - 12), str(r["id"]), fill=(0, 255, 255), font=FONT)
    for k, (_, _, now) in enumerate(placements, start=1):
        r = next(x for x in disks if x["id"] == now)
        u, v = to_px(r["centre"], E)
        dr.rectangle([u - 56, v - 14, u - 22, v + 14], fill=(0, 0, 0))
        dr.text((u - 54, v - 12), f"#{k}", fill=(255, 255, 0), font=FONT)
    dr.text((6, 4), "final frame: disk region ids (cyan), tracker order #k (yellow)", fill=(255, 255, 0), font=FONT)
    panels.append(im)
    w, h = panels[0].size
    cols = 3
    rows = (len(panels) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * w, rows * h), "black")
    for n, p in enumerate(panels):
        sheet.paste(p, ((n % cols) * w, (n // cols) * h))
    sheet.save(d / "order_sheet.png")
    return lines[1] + " | " + lines[-1]


if __name__ == "__main__":
    for a in sys.argv[1:]:
        try:
            print(Path(a).name, process(Path(a)), flush=True)
        except Exception as exc:     # a failing episode must not stop the preparation of the others
            print(Path(a).name, "tracker failed:", repr(exc), flush=True)
