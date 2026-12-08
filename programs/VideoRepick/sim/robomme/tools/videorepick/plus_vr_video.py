"""Evidence tool of the RoboMME-Plus VideoRepick compile step: which object the conditioning video picks, followed
through the wander that comes after it (front + wrist RGB-D of every frame; no simulator state, no model call).

What the released Plus demonstrations show (work/ana/, no simulator start):
  - 6-10 identical objects (open cylinder arcs, one colour); the robot starts at TCP (-0.06, 0, 0.52), picks one
    object (gripper closes at frames 75-86), lifts it ~13 cm, puts it back down (release at frames 131-145), moves to
    TCP (0, 0, 0.2) and holds still while every object wanders (frames ~220 to ~815 in easy, to the end of the video
    and ~60 control steps on in medium and hard);
  - the button (white, top <= 0.034 m) stands near (-0.2, 0); the hard demonstration adds a tall grey pillar.

Functions:
  step_obs(f, step)                 the tracker's observation view of a parsed frame
  scene_exclusions(frame)           button (and pillar) discs the object detector ignores
  track_video(frames, exclude)      ObjectTracker over the whole video with the video's pick: returns the tracker,
                                    the picked key and the pick record (continues live in the field)
  pick_sheet(...)                   front | wrist of the grasp frame and of the last frame with the picked object marked
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from perception import K_DEFAULT, backproject, project
from tasks.plus_objects import ObjectTracker

GRASP_Z = 0.07          # TCP below this with the fingers stopped on an object: the video's grasp
HOLD = (0.003, 0.034)   # finger opening of a hold (demos: 0.005-0.017)
OPEN = 0.036            # finger opening above which the object is released
STILL = 0.0004          # m per frame: fingers that change less have stopped


def _K(f, cam):
    K = f.get("intrinsics" if cam == "front" else "wrist_intrinsics")
    return K_DEFAULT if K is None or np.asarray(K).shape != (3, 3) else np.asarray(K, dtype=float)


def step_obs(f, step):
    """The tracker's observation view of a parsed frame."""
    return SimpleNamespace(step=step, rgb=f.get("rgb"), wrist=f.get("wrist"),
                           depth=None if f.get("depth") is None else np.asarray(f["depth"], float).squeeze(),
                           extrinsic=f.get("extrinsic"),
                           wrist_depth=None if f.get("wrist_depth") is None else np.asarray(f["wrist_depth"], float).squeeze(),
                           wrist_extrinsic=f.get("wrist_extrinsic"), wrist_K=f.get("wrist_intrinsics"),
                           q=f.get("joints"), p=None if f.get("eef") is None else np.asarray(f["eef"], float)[:3],
                           rpy=None if f.get("eef") is None else np.asarray(f["eef"], float)[3:6],
                           finger=_finger(f) if (f.get("finger") is not None or f.get("gripper") is not None) else 0.04)


def _finger(f):
    if f.get("finger") is not None:
        return float(f["finger"])
    g = f.get("gripper")
    return float(np.asarray(g).reshape(-1)[0]) if g is not None else 0.04


def grey_structures(f):
    """Button and pillars (see _structures): the low-saturation pass first; if it finds no button (coloured light makes
    the grey button saturated), a geometry-only pass (depth: a raised square 5-10 cm wide below the objects' tops)."""
    buttons, pillars = _structures(f, sat_max=0.2)
    if not buttons:
        b2, p2 = _structures(f, sat_max=None)
        buttons = [b for b in b2 if b[3] >= 0.05]
        pillars = pillars or p2
    return [b[:3] for b in buttons], pillars


def _structures(f, sat_max=0.2):
    """Low-saturation raised structures of one frame (front + wrist): the button (top 0.012-0.036 m, about 7 cm wide)
    and tall objects standing on the table (pillar, top above 0.15 m). Returns (buttons, pillars) as lists of
    (xy, radius, top)."""
    from tasks.plus_objects import X_RANGE, Y_MAX
    buttons, pillars = [], []
    for cam in ("wrist", "front"):
        rgb = f.get("rgb" if cam == "front" else "wrist")
        dep = f.get("depth" if cam == "front" else "wrist_depth")
        E = f.get("extrinsic" if cam == "front" else "wrist_extrinsic")
        if rgb is None or dep is None or E is None:
            continue
        w = backproject(np.asarray(dep, float).squeeze(), np.asarray(E, float), _K(f, cam))
        z = w[..., 2]
        sat = np.asarray(Image.fromarray(np.asarray(rgb, np.uint8)).convert("HSV"))[..., 1] / 255.0
        ok = np.isfinite(z) & (z > 0.006) & (w[..., 0] > X_RANGE[0]) & (w[..., 0] < X_RANGE[1]) & \
            (np.abs(w[..., 1]) < Y_MAX)
        if sat_max is not None:
            ok &= sat < sat_max
        lab, n = ndimage.label(ok, structure=np.ones((3, 3)))
        for i in range(1, n + 1):
            p = w[lab == i]
            if len(p) < 30:
                continue
            top = float(np.percentile(p[:, 2], 97))
            ext = p[:, :2].max(0) - p[:, :2].min(0)
            if 0.012 < top < 0.036 and 0.04 < ext.max() < 0.10:
                cap = p[p[:, 2] > 0.024]          # the cap the press pushes (the base around it is lower)
                xy = cap[:, :2].mean(0) if len(cap) >= 8 else p[:, :2].mean(0)
                if all(np.linalg.norm(xy - b[0]) > 0.05 for b in buttons):
                    buttons.append((xy, 0.05, top, float(min(ext))))
            elif top > 0.15 and p[:, 2].min() < 0.03 and (p[:, 2] < 0.10).mean() > 0.05:
                # a tall object standing on the table (the hard pillar: 0.30 m, ~3 x 4.5 cm; front pixels of its
                # side smear along the view rays, so the centre is the median of its pixels near the table)
                low = p[p[:, 2] < 0.10][:, :2]
                xy = np.median(low, axis=0)
                if np.percentile(np.linalg.norm(low - xy, axis=1), 80) > 0.05:
                    continue                      # smeared (silhouette pixels mixed with the background)
                if cam == "front" and any(q[3] == "wrist" for q in pillars):
                    continue                      # the wrist camera's top-down view locates it better
                if all(np.linalg.norm(xy - q[0]) > 0.06 for q in pillars):
                    pillars.append((xy, 0.045, top, cam))
    return buttons, pillars


def scene_exclusions(frame):
    """Detector exclusions: the button's pixels below its cap height, a pillar's pixels below 0.065 m."""
    buttons, pillars = grey_structures(frame)
    exc = [(b[0], 0.055, 0.037) for b in buttons] + [(p[0], p[1], 1.0) for p in pillars]
    return exc, buttons, pillars


PICK_D1 = 0.045         # m; self-check of the video's grasp: the picked object within this of the TCP (its
                        # depth centroid is biased up to ~4 cm by the gripper mask at the grasp) ...
PICK_GAP = 0.020        # ... and the second nearest at least this much farther (demos: 0.006-0.026 vs 0.097-0.104)


def track_video(frames, exclude=(), log=None, keep_every=0, grasp_z=GRASP_Z, hold=HOLD, still=STILL, choose=None):
    """Run the object tracker over the video and follow the object the video picks.

    The picked object is the track nearest the TCP when the fingers stop closed on an object below GRASP_Z; it follows
    the TCP until the fingers open again. Steps of the video are numbered from -len(frames) so that the execution
    continues at step 0 with the same tracker.

    choose: Optional callable(frame index, tcp, tracker, ranked [(distance, key)]) -> key or None, called when the
        grasp fails its self-check (the picked object not clearly the nearest): the look-and-answer model call.

    Returns:
        (tracker, picked key or None, pick record dict, snaps)
    """
    tr = ObjectTracker(exclude=exclude, log=log)
    n = len(frames)
    if n:
        # calibration on the first frames (before the pick): object size, height, colour gate
        tr.calibrate_multi([step_obs(frames[t], t - n) for t in range(0, min(n, 31), 3)])
    picked, held = None, False
    rec = {}
    prev = None
    snaps = []
    for t, f in enumerate(frames):
        tcp = None if f.get("eef") is None else np.asarray(f["eef"], float)[:3]
        fing = _finger(f)
        tr.observe(step_obs(f, t - n), tcp=tcp, held_key=picked if held else None)
        if tr.started and tcp is not None:
            if not held and picked is None and tcp[2] < grasp_z and hold[0] < fing < hold[1] and prev is not None \
                    and abs(fing - prev) < still and tr.tracks:
                key, d = tr.nearest(tcp[:2])
                ranked = sorted((float(np.linalg.norm(q.pos - tcp[:2])), q.key) for q in tr.tracks if not q.held)
                gap = ranked[1][0] - ranked[0][0] if len(ranked) > 1 else 1.0
                check = "ok" if d <= PICK_D1 and gap >= PICK_GAP else f"uncertain (nearest {d:.3f} m, gap {gap:.3f} m)"
                if check != "ok" and choose is not None:
                    try:
                        alt = choose(t, tcp, tr, ranked)
                    except Exception as exc:          # noqa: BLE001 - an unanswered question keeps the nearest
                        alt = None
                        if log:
                            log(f"pick look failed: {exc!r}")
                    if alt is not None and alt in tr.by_key:
                        key, d = alt, float(np.linalg.norm(tr.by_key[alt].pos - tcp[:2]))
                        check += f"; model: {alt}"
                picked, held = key, True
                tr.set_held(key, True, tcp[:2])
                rec = {"grasp_frame": t, "key": key, "dist": round(d, 4), "tcp": np.round(tcp, 3).tolist(),
                       "finger": round(fing, 4), "check": check,
                       "second": sorted(round(float(np.linalg.norm(q.pos - tcp[:2])), 3) for q in tr.tracks if q.key != key)[:1]}
                if log:
                    log(f"video frame {t}: grasp on object {key} ({d:.3f} m from the TCP {np.round(tcp, 3).tolist()}); "
                        f"self-check {check}")
            elif held and fing > OPEN:
                tr.set_held(picked, False, tcp[:2], step=t - n)
                held = False
                rec["release_frame"] = t
                rec["release_xy"] = np.round(tcp[:2], 3).tolist()
                if log:
                    log(f"video frame {t}: object {picked} released at {np.round(tcp, 3).tolist()}")
        prev = fing
        if held and t == n - 1 and tcp is not None:
            # no release seen (the fingers never opened wide): the object is where the TCP put it last
            tr.set_held(picked, False, tcp[:2], step=t - n)
            held = False
            rec["release_frame"], rec["release_xy"] = None, np.round(tcp[:2], 3).tolist()
            if log:
                log(f"video: no release of object {picked} seen; assumed at the last TCP {np.round(tcp, 3).tolist()}")
        if keep_every and (t % keep_every == 0 or t == n - 1):
            snaps.append((t, tr.snapshot()))
    return tr, picked, rec, snaps


def _draw(rgb, E, K, pts, scale=3):
    im = Image.fromarray(rgb).resize((rgb.shape[1] * scale, rgb.shape[0] * scale), Image.NEAREST)
    dr = ImageDraw.Draw(im)
    for xy, lab, col in pts:
        u, v = project(np.array([xy[0], xy[1], 0.041]), np.asarray(E, float), K) * scale
        if 0 <= u < im.width and 0 <= v < im.height:
            dr.ellipse([u - 7, v - 7, u + 7, v + 7], outline=col, width=2)
            dr.rectangle([u + 8, v - 14, u + 8 + 7 * len(lab), v - 2], fill=(0, 0, 0))
            dr.text((u + 9, v - 14), lab, fill=col)
    return im


def pick_sheet(frames, rec, tracker, picked, last, snaps=()):
    """Front | wrist images of the video's grasp frame (picked object marked) and of the first control frame (every
    tracked object numbered, the picked one in red)."""
    rows = []
    g = rec.get("grasp_frame")
    if g is not None:
        f = frames[g]
        pos = dict((k, v) for k, v in [])
        snap = None
        for t, s in snaps:
            if t <= g:
                snap = s
        ims = []
        for cam in ("front", "wrist"):
            rgb = f.get("rgb" if cam == "front" else "wrist")
            E = f.get("extrinsic" if cam == "front" else "wrist_extrinsic")
            if rgb is None or E is None:
                continue
            pts = [(rec["tcp"][:2], f"picked {picked}", (255, 40, 40))]
            ims.append(_draw(rgb, E, _K(f, cam), pts))
        rows.append(ims)
    ims = []
    for cam in ("front", "wrist"):
        rgb = last.get("rgb" if cam == "front" else "wrist")
        E = last.get("extrinsic" if cam == "front" else "wrist_extrinsic")
        if rgb is None or E is None:
            continue
        pts = [(t.pos, ("?".join(sorted(map(str, t.ident)))), (255, 40, 40) if t.key == picked else (255, 255, 0))
               for t in tracker.tracks]
        ims.append(_draw(rgb, E, _K(last, cam), pts))
    rows.append(ims)
    W = max(sum(i.width for i in r) for r in rows)
    H = sum(max(i.height for i in r) for r in rows)
    out = Image.new("RGB", (W, H))
    y = 0
    for r in rows:
        x = 0
        for i in r:
            out.paste(i, (x, y))
            x += i.width
        y += max(i.height for i in r)
    return out
