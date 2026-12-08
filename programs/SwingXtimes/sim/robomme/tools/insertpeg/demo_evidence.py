#!/usr/bin/env python3
"""Read the InsertPeg grasp point and insertion side from the robot's own readings during the demonstration.

Evidence tool of the compile step. Inputs are the demonstration record (demo.npz: end-effector position and
finger opening per frame, front RGB) and the reset region table; no simulator state is read.

Usage: demo_evidence.py <layout dump dir> [...]

Writes per episode: demo_evidence.txt (for the model), demo_evidence.json (for the cross-check),
demo_keyframes.png (demonstration frames at the grasp and at the insertion, gripper position marked).

Rules (evidence only; the compile model decides):
  grasp   = first demo frame where the finger opening drops below CLOSING after having been open;
            the end-effector position there is the grasp point; the nearest small raised region is the
            grasped end; the nearest small region of another colour within PEG_PAIR of it is the other end of that peg.
  insert  = among later frames with the gripper still closed and the end-effector below INSERT_Z_MAX, the one where the end-effector is nearest
            (xy) to the box (largest raised region); side = sign of (eef y - box y): + is the robot's left.
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from perception import backproject, project  # noqa: E402

CLOSING = 0.036      # finger opening (m) below which the gripper is closing / closed (open = 0.040)
INSERT_Z_MAX = 0.08  # end-effector height (m) below which a closed-gripper frame can be the insertion
IN_TABLE = 0.03      # m; a grasp point farther than this from every small region: the grasped end is not in the table
PEG_PAIR = 0.08      # m; the two end regions of one peg are 5 cm apart (10 cm peg, two 5 cm halves)


def mark(img, uv, scale, colour):
    """Return `img` enlarged by `scale` with a cross at pixel `uv` (pixel coordinates of the unscaled image)."""
    im = img.resize((img.width * scale, img.height * scale), Image.NEAREST)
    d = ImageDraw.Draw(im)
    u, v = uv[0] * scale, uv[1] * scale
    d.line([u - 12, v, u + 12, v], fill=colour, width=3)
    d.line([u, v - 12, u, v + 12], fill=colour, width=3)
    return im


def one(d: Path):
    """Compute the demonstration evidence of layout dump `d`, write its three files and return the evidence dict."""
    z = np.load(d / "demo.npz")
    eef, grip, rgb = z["eef"][:, :3].astype(float), z["gripper"][:, 0].astype(float), z["rgb"]
    regions = json.loads((d / "regions.json").read_text())
    meta = json.loads((d / "meta.json").read_text())
    ext = np.array(meta["front_camera_extrinsic_list_last"], dtype=float)
    raised = [r for r in regions if r["kind"] == "raised"]
    box = max(raised, key=lambda r: r["half_extent"][0] * r["half_extent"][1])
    small = [r for r in raised if r is not box and max(r["half_extent"][:2]) < 0.04]
    ev = {"episode": d.name}
    was_open, gi = False, None
    for i, g in enumerate(grip):
        if g > 0.039:
            was_open = True
        elif was_open and g < CLOSING:
            gi = i
            break
    if gi is None:
        ev["error"] = "no gripper closure in the demonstration"
    else:
        gp = eef[gi]
        dist = sorted(((float(np.linalg.norm(np.array(r["centre"][:2]) - gp[:2])), r["id"]) for r in small))
        grasp_id = dist[0][1]
        gr = next(r for r in small if r["id"] == grasp_id)
        pair = sorted((float(np.linalg.norm(np.array(r["centre"][:2]) - np.array(gr["centre"][:2]))), r["id"])
                      for r in small if r["id"] != grasp_id and r["colour"] != gr["colour"])
        other_id = pair[0][1] if pair and pair[0][0] < PEG_PAIR else None
        # Insertion: among the closed-gripper frames after the grasp, the nearest approach to the box.
        later = [i for i in range(gi + 5, len(grip)) if grip[i] < CLOSING]
        low = [i for i in later if eef[i, 2] < INSERT_Z_MAX]     # the insertion happens at hole height (~0.04 m)
        later = low or later
        bxy = np.array(box["centre"][:2])
        ii = min(later, key=lambda i: np.linalg.norm(eef[i, :2] - bxy)) if later else None
        if dist[0][0] > IN_TABLE:
            # The grasped peg is not in the region table (merged into the box region or hidden). Find its other
            # half in the reset depth: pixels at peg height 3-7 cm from the grasp point; their mean direction.
            world = backproject(np.load(d / "depth.npy"), ext)
            zz = world[..., 2]
            r = np.linalg.norm(world[..., :2] - gp[:2], axis=-1)
            m = np.isfinite(zz) & (zz > 0.012) & (zz < 0.03) & (r > 0.03) & (r < 0.07)
            near = np.isfinite(zz) & (zz > 0.012) & (zz < 0.03) & (r < 0.02)
            if m.sum() >= 3:
                v = world[m][:, :2].mean(0) - gp[:2]
                other_xy = gp[:2] + 0.05 * v / (np.linalg.norm(v) + 1e-9)
                ev.update(grasp_not_in_table=True, grasp_xy=np.round(gp[:2], 3).tolist(),
                          other_end_xy=np.round(other_xy, 3).tolist(), peg_pixels_at_grasp=int(near.sum()),
                          peg_pixels_other=int(m.sum()))
        ev.update(grasp_frame=gi, grasp_point=np.round(gp, 3).tolist(),
                  grasp_nearest=[[round(a, 3), b] for a, b in dist[:3]], grasp_region=grasp_id,
                  grasp_colour=gr["colour"], other_end_region=other_id,
                  other_end_colour=next((r["colour"] for r in small if r["id"] == other_id), None),
                  box_region=box["id"], n_frames=len(grip))
        if ii is not None:
            dy = float(eef[ii, 1] - bxy[1])
            ev.update(insert_frame=ii, insert_point=np.round(eef[ii], 3).tolist(),
                      insert_dist_to_box_xy=round(float(np.linalg.norm(eef[ii, :2] - bxy)), 3),
                      insert_dy=round(dy, 3), side="left" if dy > 0 else "right")
        frames = [mark(Image.fromarray(rgb[gi]), project(gp, ext), 3, (255, 0, 0))]
        if ii is not None:
            frames.append(mark(Image.fromarray(rgb[ii]), project(eef[ii], ext), 3, (255, 0, 0)))
        sheet = Image.new("RGB", (sum(f.width for f in frames), frames[0].height), "black")
        x = 0
        for k, f in enumerate(frames):
            ImageDraw.Draw(f).text((6, 4), ["grasp", "insertion"][k] + f" frame {[gi, ii][k]}", fill=(255, 255, 0))
            sheet.paste(f, (x, 0))
            x += f.width
        sheet.save(d / "demo_keyframes.png")
    (d / "demo_evidence.json").write_text(json.dumps(ev, indent=1))
    lines = ["Demonstration evidence from the robot's own readings (end-effector position and finger opening",
             "recorded during the demonstration) matched against the region table. A tool computed this; it can be wrong."]
    if "error" in ev:
        lines.append(ev["error"])
    else:
        lines += [f"- the gripper closed at demonstration frame {ev['grasp_frame']} of {ev['n_frames']} with the end-effector at "
                  f"{tuple(ev['grasp_point'])}; nearest regions (xy distance m, id): {ev['grasp_nearest']}",
                  f"- so the grasped end is region {ev['grasp_region']} ({ev['grasp_colour']}); the other end of that peg "
                  f"is region {ev['other_end_region']} ({ev['other_end_colour']})"]
        if ev.get("grasp_not_in_table"):
            lines.append(f"- WARNING: the recorded grasp point is {ev['grasp_nearest'][0][0]} m from the nearest region: the grasped "
                         f"peg end is probably not in the region table (merged into the box region or hidden). Peg-height "
                         f"pixels in the reset depth: {ev['peg_pixels_at_grasp']} at the grasp point; the other half lies "
                         f"towards {tuple(ev['other_end_xy'])} (estimated other-end centre, {ev['peg_pixels_other']} pixels)")
        if "side" in ev:
            lines.append(f"- holding the peg, the end-effector came nearest to the box (region {ev['box_region']}) at frame "
                         f"{ev['insert_frame']}, at {tuple(ev['insert_point'])}, {ev['insert_dist_to_box_xy']} m from the box centre "
                         f"(xy), with world y {ev['insert_dy']:+.3f} m relative to the box: the "
                         f"{'robot-left (+y, image right)' if ev['side'] == 'left' else 'robot-right (-y, image left)'} side")
    (d / "demo_evidence.txt").write_text("\n".join(lines) + "\n")
    return ev


if __name__ == "__main__":
    for a in sys.argv[1:]:
        p = Path(a)
        if (p / "demo.npz").exists():
            ev = one(p)
            print(p.name, {k: ev.get(k) for k in ("grasp_region", "other_end_region", "side", "insert_dist_to_box_xy", "error")})
