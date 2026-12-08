#!/usr/bin/env python3
"""InsertPeg Plus evidence from the conditioning video: the expert's grasp and insertion line, read from the robot's
own readings (TCP pose and finger opening of every video frame), plus a depth premise check of the layout.

No simulator state and no model call. The video shows the expert grasping one end of one peg, lifting it, turning
it, and inserting the other end into the box from one side; the scene is then reset to the layout of the video's
first frame (Plus demos: the execution's first frame equals the video's first frame).

`analyse(video, reset)` returns a dict:
  grasp      {"frame", "p" (TCP xyz at the closure), "yaw" (deg), "finger" (opening while held), "how"}
  line       {"F" (TCP at the end of the insertion), "S" (start of the slide, on the line through F), "u" (unit
              insertion direction, xy), "yaw_F" (deg), "z_hi" (carry height before the descent), "lift_z", "how"}
  side       "left" (the hand is on +y of the box: the slide runs toward -y) or "right"
  e_ins      unit xy direction from the grasp point toward the insert end in the reset layout
  sigma_e    +1/-1: side of the hand x axis on which the insert end lies at the expert's grasp
  premise    {"ok", "peg_px_video", "peg_px_reset", "changed_frac", "note"}
  peg_hues   {"grasp": hue of the grasped end, "insert": hue of the other end} (front RGB of the first frame)
  errors     list of strings (an empty list when every reading succeeded)
Every reading degrades instead of raising: a missing grasp gives grasp None (the runner falls back), a missing line
gives line None (the field then uses the measured box), a failed premise check gives premise ok None.

Usage: plus_ip_video.py <layout dump dir> [...]   (offline: reads demo.npz written by plus_episode.write_layout_dump)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

OPEN = 0.038          # finger opening above which the gripper is open (m; 0.040 fully open)
CLOSING = 0.036       # below this after being open: closing
HOLD = (0.002, 0.035)  # finger opening while a peg is held
GRASP_Z_MAX = 0.06    # a grasp closes with the TCP below this height
BAND = 0.006          # slide: TCP within this height of the final insertion height
PEG_Z = (0.006, 0.032)  # peg-height band of the depth premise check (peg top ~0.02 m)


def _yaw(f):
    e = f.get("eef")
    return None if e is None or len(e) < 6 else float(np.degrees(e[5]))


def _wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def find_grasp(eef, finger, relaxed=False):
    """First closure from open at a low TCP that is followed by a hold. Returns (frame, how) or (None, why)."""
    n = len(finger)
    was_open = False
    zmax = 0.10 if relaxed else GRASP_Z_MAX
    need = 3 if relaxed else 10
    for i in range(n):
        g = finger[i]
        if not np.isfinite(g):
            continue
        if g > OPEN:
            was_open = True
        elif was_open and g < CLOSING and np.isfinite(eef[i, 2]) and eef[i, 2] < zmax:
            seg = finger[i:i + need + 8]
            held = np.sum((seg > HOLD[0]) & (seg < HOLD[1]))
            if held >= need:
                return i, "relaxed closure" if relaxed else "closure"
            was_open = False
    return None, "no closure followed by a hold"


def find_line(eef, finger, gi):
    """The expert's insertion: the last held frame F, the slide start S on the line through F, the direction u."""
    n = len(finger)
    held = [i for i in range(gi + 5, n) if np.isfinite(finger[i]) and HOLD[0] < finger[i] < HOLD[1]]
    if len(held) < 20:
        return None, "the peg is not held after the grasp"
    # the insertion ends at the last frame of the held run that starts after the grasp
    end = held[0]
    for i in held[1:]:
        if i != end + 1:
            break
        end = i
    F = eef[end, :3].copy()
    zF = F[2]
    # slide: walk back from the end while the TCP stays within BAND of the final height
    j = end
    while j - 1 > gi and abs(eef[j - 1, 2] - zF) < BAND:
        j -= 1
    S0 = eef[j, :3]
    d = F[:2] - S0[:2]
    L = float(np.linalg.norm(d))
    how = "slide"
    if L < 0.02:
        # no clear slide: direction from the hand axis at the end, pointing along the last motion
        yaw = np.radians(float(eef[end, 5]))
        hx = np.array([np.cos(yaw), np.sin(yaw)])
        back = eef[max(gi, end - 40), :2]
        mv = F[:2] - back
        u = hx if float(mv @ hx) >= 0 else -hx
        L = max(L, 0.08)
        how = "hand axis (no slide seen)"
    else:
        u = d / L
    S = np.array([F[0] - u[0] * L, F[1] - u[1] * L, zF])
    pre = eef[max(gi, j - 60):j + 1, 2]
    z_hi = float(np.max(pre)) if len(pre) else zF + 0.11
    post = eef[gi:j + 1, 2]
    lift_z = float(np.max(post)) if len(post) else 0.2
    return {"F": F.tolist(), "S": S.tolist(), "u": u.tolist(), "L": L, "yaw_F": float(np.degrees(eef[end, 5])),
            "z_hi": z_hi, "lift_z": lift_z, "end_frame": int(end), "slide_frame": int(j), "how": how}, None


def side_from_box(eef, finger, gi, box):
    """Side and insert-end direction from where the held peg goes relative to the measured box: the held frame
    (after the grasp) whose TCP is nearest the box centre, low (z < 0.12) and within 0.25 m along the hole axis.
    The hand is on the entrance side; the insert end points from the hand toward the box.

    Returns {"side", "sigma", "frame", "along", "across"} or None."""
    c = np.asarray(box["centre"], float)[:2]
    a = np.asarray(box["axis"], float)[:2]
    a = a / (np.linalg.norm(a) + 1e-9)
    n = np.array([-a[1], a[0]])
    best = None
    for i in range(gi + 5, len(finger)):
        if not (np.isfinite(finger[i]) and HOLD[0] < finger[i] < HOLD[1] and np.isfinite(eef[i, 2])):
            continue
        if eef[i, 2] > 0.12:
            continue
        r = eef[i, :2] - c
        al, ac = float(r @ a), float(r @ n)
        if abs(al) > 0.25 or abs(ac) > 0.06:
            continue
        if best is None or abs(al) < abs(best[1]):
            best = (i, al, ac)
    if best is None:
        return None
    i, al, ac = best
    if abs(al) < 0.03:
        return None
    yaw = float(eef[i, 5])                       # radians (eef_state rpy)
    hx = np.array([np.cos(yaw), np.sin(yaw)])
    sigma = 1.0 if float(hx @ (c - eef[i, :2])) >= 0 else -1.0
    # 'left' = the hand on the +y side of the box (the axis is oriented with a +y component)
    side = "left" if al * (1.0 if a[1] >= 0 else -1.0) > 0 else "right"
    return {"side": side, "sigma": sigma, "frame": int(i), "along": round(al, 4), "across": round(ac, 4),
            "yaw": round(float(eef[i, 5]) * 180 / np.pi, 1)}


def peg_pixels(depth_mm, E, K, xy, r=0.015):
    """Count of depth pixels at peg height within r (m, xy) of `xy`."""
    from perception import backproject
    w = backproject(np.asarray(depth_mm, dtype=np.float32).reshape(depth_mm.shape[:2]), np.asarray(E, float), K)
    z = w[..., 2]
    m = np.isfinite(z) & (z > PEG_Z[0]) & (z < PEG_Z[1]) & (np.linalg.norm(w[..., :2] - np.asarray(xy)[:2], axis=-1) < r)
    return int(m.sum()), w


def premise(first, reset, G, e_ins):
    """Layout premise: the grasped peg lies where the video grasped it in the reset frame (depth only; the wrist
    camera at the start pose looks down on the table, the front camera is used if the wrist depth is missing)."""
    from perception import K_DEFAULT
    out = {"ok": None, "note": ""}
    for cam, dk, ek, kk in (("wrist", "wrist_depth", "wrist_extrinsic", "wrist_intrinsics"),
                            ("front", "depth", "extrinsic", "intrinsics")):
        if first.get(dk) is None or reset.get(dk) is None or first.get(ek) is None or reset.get(ek) is None:
            continue
        K = reset.get(kk)
        K = K_DEFAULT if K is None else np.asarray(K, dtype=float)
        pts = [np.asarray(G[:2]) + e_ins * s for s in (0.0, 0.025, 0.05)]
        a = [peg_pixels(first[dk], first[ek], K, p, 0.012)[0] for p in pts]
        b = [peg_pixels(reset[dk], reset[ek], K, p, 0.012)[0] for p in pts]
        d0 = np.asarray(first[dk], dtype=float).squeeze()
        d1 = np.asarray(reset[dk], dtype=float).squeeze()
        valid = (d0 > 0) & (d1 > 0)
        changed = float(np.mean(np.abs(d0 - d1)[valid] > 6.0)) if valid.any() else None
        ok = all(x >= 3 for x in b) and all(y >= 0.5 * x for x, y in zip(a, b))
        out.update(ok=bool(ok), camera=cam, peg_px_video=a, peg_px_reset=b, changed_frac=changed,
                   note="" if ok else "the grasped peg is not where the video grasped it")
        return out
    out["note"] = "no depth to check"
    return out


def end_hues(frame, G, e_ins):
    """Hue (deg) and saturation of the two peg ends at the grasp point and 5 cm toward the insert end (front RGB)."""
    from perception import K_DEFAULT, project
    rgb, E = frame.get("rgb"), frame.get("extrinsic")
    if rgb is None or E is None:
        return None
    out = {}
    for name, s in (("grasp", 0.0), ("insert", 0.05)):
        p = np.array([G[0] + e_ins[0] * s, G[1] + e_ins[1] * s, 0.02])
        u, v = project(p, np.asarray(E, float), K_DEFAULT)
        u, v = int(round(u)), int(round(v))
        patch = rgb[max(0, v - 1):v + 2, max(0, u - 1):u + 2].reshape(-1, 3).astype(float) / 255.0
        if patch.size == 0:
            continue
        c = patch.mean(0)
        mx, mn = c.max(), c.min()
        if mx - mn < 1e-6:
            h = 0.0
        elif mx == c[0]:
            h = (60 * (c[1] - c[2]) / (mx - mn)) % 360
        elif mx == c[1]:
            h = 60 * (c[2] - c[0]) / (mx - mn) + 120
        else:
            h = 60 * (c[0] - c[1]) / (mx - mn) + 240
        out[name] = {"hue": round(float(h), 1), "sat": round(float((mx - mn) / (mx + 1e-9)), 3),
                     "rgb": [int(x * 255) for x in c]}
    return out


def analyse(video, reset, box=None):
    """Evidence of one episode from the parsed conditioning video (list of frame dicts) and the reset frame.
    With the measured box (plus_hole.box_top), the side and the insert end come from where the held peg goes
    relative to the box (side_from_box); the slide line is the fallback (and the cross-check)."""
    ev = {"errors": [], "n_frames": len(video)}
    try:
        eef = np.array([np.asarray(f["eef"], float)[:6] if f.get("eef") is not None else np.full(6, np.nan) for f in video])
        finger = np.array([float(f["finger"]) if f.get("finger") is not None else np.nan for f in video])
    except Exception as exc:
        ev["errors"].append(f"proprioception unreadable: {exc!r}")
        ev["grasp"] = None
        return ev
    if len(video) < 20 or not np.isfinite(finger).any() or not np.isfinite(eef[:, 2]).any():
        ev["errors"].append("no proprioception in the video")
        ev["grasp"] = None
        return ev
    gi, how = find_grasp(eef, finger)
    if gi is None:
        gi, how = find_grasp(eef, finger, relaxed=True)
    if gi is None:
        ev["errors"].append(how)
        ev["grasp"] = None
        return ev
    k = slice(gi, min(gi + 6, len(video)))
    G = np.nanmedian(eef[k, :3], axis=0)
    yaw_g = float(np.degrees(np.nanmedian(eef[k, 5]))) if np.isfinite(eef[k, 5]).any() else 0.0
    hold = finger[gi:gi + 60]
    hold = hold[(hold > HOLD[0]) & (hold < HOLD[1])]
    ev["grasp"] = {"frame": int(gi), "p": G.tolist(), "yaw": yaw_g,
                   "finger": float(np.median(hold)) if len(hold) else None, "how": how}
    line, why = find_line(eef, finger, gi)
    if line is None:
        ev["errors"].append(f"insertion line: {why}")
        ev["line"] = None
        ev["side"] = None
        hx = np.array([np.cos(np.radians(yaw_g)), np.sin(np.radians(yaw_g))])
        ev["e_ins"], ev["sigma_e"] = hx.tolist(), 1.0
    else:
        ev["line"] = line
        u = np.asarray(line["u"])
        ev["side"] = "left" if u[1] < 0 else "right"
        # the insert end leads along u at the insertion; in the hand frame it lies on the side sigma_e of hand x
        yF = np.radians(line["yaw_F"])
        hxF = np.array([np.cos(yF), np.sin(yF)])
        sigma = 1.0 if float(u @ hxF) >= 0 else -1.0
        hx = np.array([np.cos(np.radians(yaw_g)), np.sin(np.radians(yaw_g))])
        ev["sigma_e"] = sigma
        ev["e_ins"] = (sigma * hx).tolist()
        ev["axis_err_deg"] = round(float(np.degrees(np.arccos(np.clip(abs(u @ hxF), -1, 1)))), 2)
    if box is not None:
        try:
            sb = side_from_box(eef, finger, gi, box)
        except Exception as exc:
            sb = None
            ev["errors"].append(f"side from the box: {exc!r}")
        ev["side_box"] = sb
        if sb is not None:
            ev["side_line"], ev["sigma_line"] = ev.get("side"), ev.get("sigma_e")
            if (sb["side"], sb["sigma"]) != (ev.get("side"), ev.get("sigma_e")):
                ev["errors"].append(f"slide line ({ev.get('side')}, {ev.get('sigma_e')}) disagrees with the box "
                                    f"({sb['side']}, {sb['sigma']}): the box is used")
            hx = np.array([np.cos(np.radians(yaw_g)), np.sin(np.radians(yaw_g))])
            ev["side"], ev["sigma_e"] = sb["side"], sb["sigma"]
            ev["e_ins"] = (sb["sigma"] * hx).tolist()
    try:
        ev["premise"] = premise(video[0], reset, G, np.asarray(ev["e_ins"]))
    except Exception as exc:
        ev["premise"] = {"ok": None, "note": f"premise check failed: {exc!r}"}
        ev["errors"].append(ev["premise"]["note"])
    try:
        ev["peg_hues"] = end_hues(video[0], G, np.asarray(ev["e_ins"]))
    except Exception as exc:
        ev["peg_hues"] = None
        ev["errors"].append(f"hues: {exc!r}")
    return ev


def keyframes(video, ev, path):
    """Contact image of the grasp frame and the end of the insertion (front | wrist), TCP marked."""
    from PIL import Image, ImageDraw
    from perception import K_DEFAULT, project
    idx = []
    if ev.get("grasp"):
        idx.append(("grasp", ev["grasp"]["frame"]))
    if ev.get("line"):
        idx.append(("slide start", ev["line"]["slide_frame"]))
        idx.append(("insertion end", ev["line"]["end_frame"]))
    tiles = []
    for name, i in idx:
        f = video[i]
        im = Image.fromarray(np.concatenate([f["rgb"], f["wrist"]], 1) if f.get("wrist") is not None else f["rgb"])
        dr = ImageDraw.Draw(im)
        if f.get("eef") is not None and f.get("extrinsic") is not None:
            u, v = project(np.asarray(f["eef"][:3], float), np.asarray(f["extrinsic"], float), K_DEFAULT)
            dr.line([u - 6, v, u + 6, v], fill=(255, 0, 0), width=2)
            dr.line([u, v - 6, u, v + 6], fill=(255, 0, 0), width=2)
        dr.text((4, 4), f"{name} frame {i}", fill=(255, 255, 0))
        tiles.append(im)
    if not tiles:
        return
    W = max(t.width for t in tiles)
    sheet = Image.new("RGB", (W, sum(t.height for t in tiles)))
    y = 0
    for t in tiles:
        sheet.paste(t, (0, y))
        y += t.height
    sheet.save(path)


if __name__ == "__main__":
    for a in sys.argv[1:]:
        d = Path(a)
        z = np.load(d / "demo.npz")
        meta = json.loads((d / "meta.json").read_text())
        E = np.array(meta["front_camera_extrinsic_list_last"], dtype=float)
        frames = [{"eef": z["eef"][i], "finger": z["gripper"][i, 0], "rgb": z["rgb"][i], "depth": z["depth"][i],
                   "extrinsic": E} for i in range(len(z["eef"]))]
        ev = analyse(frames[:-1], frames[-1])
        print(d.name, json.dumps(ev, default=str))
