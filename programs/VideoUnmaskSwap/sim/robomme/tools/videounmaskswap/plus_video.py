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
from tasks.plus_containers import BAND, ContainerTracker, fused_detections, top_faces


class VusTracker(ContainerTracker):
    """ContainerTracker with re-acquisition limits for still scenes: once no container has moved for STILL_AFTER
    steps, an unseen container that the gripper did not come near is re-acquired only within STILL_REACQ of its
    track (Plus containers stop ~65 steps into control; the arm hides them but moves only what it touches), and a
    re-acquisition jump does not count as container motion. Recently lost tracks are re-acquired in one optimal
    assignment (a frame gap moves every container at once)."""

    global_recent = True

    def observe(self, o, tcp=None, held_key=None):
        self._step = o.step
        for t in self.tracks:
            if t.seen == 0:
                t.gate_max = UNCOVERED_REACQ        # still on its uncovered cube: its container comes down there
            elif hasattr(t, "gate_max"):
                del t.gate_max
        if tcp is not None and tcp[2] < 0.16:
            for t in self.tracks:
                if np.linalg.norm(t.pos - np.asarray(tcp[:2], float)) < PUSH_NEAR:
                    t.touched = o.step
        if self.started and o.step < 0 and not self._still():
            self._gap(o, tcp, held_key)     # frame gaps belong to the video stream; control observes every step
        prev = {id(t): (t.pos.copy(), t.miss) for t in self.tracks} if self.started else None
        dets = super().observe(o, tcp=tcp, held_key=held_key)
        if self.started and o.step < 0:
            self._blackout(o.step)
            if prev is not None:
                self._jump(o.step, prev)
        return dets

    def _jump(self, step, prev):
        """A hidden frame gap: many containers seen on the previous frame jump several times their usual per-frame
        distance at once, or vanish while the others are still seen (frames missing from the stream, a frozen
        stream that resumed). Association across such a jump is a guess (with ~10 containers 8 cm apart, a track
        finds another container within its gate): containers whose previous positions lie within the largest jump of
        a container seen now share their identities (as after a blind stretch)."""
        free = [t for t in self.tracks if not t.held and id(t) in prev]
        before = [t for t in free if prev[id(t)][1] == 0]
        if len(before) < 3:
            return
        hist = self.__dict__.setdefault("_steps_d", [])
        typ = float(np.median(hist)) if len(hist) >= 20 else 0.005
        lim = max(JUMP_K * typ, JUMP_MIN)
        d = {id(t): float(np.linalg.norm(t.pos - prev[id(t)][0])) for t in before if t.miss == 0 and t.last_seen == step}
        jumped = [v for v in d.values() if v > lim]
        vanished = [t for t in before if t.miss > 0]
        if not jumped and len(vanished) < max(3, JUMP_SHARE * len(before)):
            # typical per-frame move of the MOVING containers (the static ones would hide a gap in a swap)
            hist.extend(v for v in d.values() if MOVING < v <= lim)
            del hist[:-300]
            return
        R = float(np.clip(JUMP_R * max(jumped + [3 * lim]), 0.05, 0.25))
        n = 0
        for t in free:
            if t.miss != 0 or t.last_seen != step:
                continue
            g = [u for u in free if np.linalg.norm(prev[id(u)][0] - t.pos) < R]
            if t not in g:
                g.append(t)
            if len(g) > 1:
                self._merge(step, g, f"hidden frame gap: {len(jumped)} jumped, {len(vanished)} vanished")
                n += 1
        self._event(f"step {step}: hidden frame gap: {len(jumped)} of {len(before)} containers jumped > {lim:.3f} m, "
                    f"{len(vanished)} vanished; {n} uncertain groups within {R:.3f} m")

    def _blackout(self, step):
        """A blind stretch of the video (most tracks unseen together while the containers move: a camera drop-out,
        a big occluder): when the containers are seen again, every container that could have moved into another's
        place is uncertain. Tracks whose positions before the blind stretch lie within the distance the containers
        can travel in it (measured speed x length) of a re-acquired container share their identities (a model
        rebuild resolves a merged target before its pick)."""
        free = [t for t in self.tracks if not t.held]
        if not free:
            return
        seen = sum(1 for t in free if t.miss == 0)
        dark = seen < BLACK_SHARE * len(free)
        if dark:
            if getattr(self, "_dark", 0) == 0:
                spd = [float(np.linalg.norm(t.vel)) for t in free if t.miss <= 1]
                self._dark_from = {id(t): t.pos.copy() for t in free}
                self._dark_spd = float(np.median(spd)) if spd else 0.0035
            self._dark = getattr(self, "_dark", 0) + 1
            return
        n = getattr(self, "_dark", 0)
        self._dark = 0
        if n < BLACK_MIN or not getattr(self, "_dark_from", None):
            return
        R = float(np.clip(max(self._dark_spd, 0.002) * n, 0.03, 0.25))
        groups = []
        for t in free:
            if t.miss != 0:
                continue
            g = [u for u in free if id(u) in self._dark_from and np.linalg.norm(self._dark_from[id(u)] - t.pos) < R]
            if t not in g:
                g.append(t)
            if len(g) > 1:
                groups.append(g)
        for g in groups:
            self._merge(step, g, f"blind for {n} frames: containers may travel {R:.2f} m")
        self._event(f"step {step}: blind stretch of {n} frames ended ({len(groups)} uncertain groups, radius {R:.3f} m)")

    def _gap(self, o, tcp, held_key):
        """A frame gap (dropped or frozen frames) while the containers move: most seen tracks have no detection
        within their gate although the detections are there. Every seen track is then moved onto its detection
        from one optimal assignment (within GAP_GATE) before the regular update."""
        from scipy.optimize import linear_sum_assignment
        seen = [t for t in self.tracks if not t.held and t.miss == 0]
        if len(seen) < 3:
            return
        dets = fused_detections(o, self.occluders, tcp=tcp, held=held_key is not None)
        if len(dets) < 0.7 * len(seen):
            return
        D = np.array([d["xy"] for d in dets])
        P = np.array([t.pred() for t in seen])
        C = np.linalg.norm(P[:, None] - D[None], axis=2)
        near = sum(1 for i, t in enumerate(seen) if C[i].min() < t.gate())
        if near >= 0.5 * len(seen):
            return
        # the gap length is unknown: the one whose constant-velocity predictions explain the detections best
        best = None
        for g in GAP_STEPS:
            Pg = np.array([t.pos + t.vel * g for t in seen])
            Cg = np.linalg.norm(Pg[:, None] - D[None], axis=2)
            big = np.where(Cg < GAP_GATE, Cg, 1e3)
            r, c = linear_sum_assignment(big)
            ok = [(i, j) for i, j in zip(r, c) if big[i, j] < 1e3]
            cost = (sum(Cg[i, j] for i, j in ok) + GAP_GATE * (len(seen) - len(ok))) / len(seen)
            if best is None or cost < best[0]:
                best = (cost, g, ok, Cg)
        cost, g, ok, Cg = best
        n = 0
        amb = []
        for i, j in ok:
            # another track whose prediction is about as close to this detection: the identities are not certain
            rivals = [seen[k] for k in range(len(seen)) if k != i and Cg[k, j] < Cg[i, j] + GAP_AMBIG]
            if rivals:
                amb.append([seen[i]] + rivals)
            seen[i].pos = D[j].copy()
            seen[i].hist = []
            n += 1
        for grp in amb:
            self._merge(o.step, grp, f"frame gap of ~{g} steps")
        self._event(f"step {o.step}: frame gap: {near} of {len(seen)} seen tracks near a detection; {n} re-associated "
                    f"(gap ~{g} steps, mean error {cost:.3f} m)")

    def _start_need(self):
        # all but one is too strict with more objects (a phantom cube, a container hidden at the drop)
        n = len(self.tracks)
        return max(2 if n > 2 else 1, min(n - 1, int(np.ceil(START_SHARE * n))))

    def _still(self):
        return self.started and (self.last_motion is None or getattr(self, "_step", 0) - self.last_motion >= STILL_AFTER)

    def _free_to_move(self, t):
        touched = getattr(t, "touched", None)
        return not self._still() or (touched is not None and touched >= (t.last_seen or 0) - 5)

    # a cube whose container has not come down yet (a track never seen since the start) has not moved: its
    # container can only appear on it (a later drop wave), never somewhere else on the table
    def _recent_limit(self, t, xy):
        if t.seen == 0:
            return UNCOVERED_REACQ
        return super()._recent_limit(t, xy) if self._free_to_move(t) else STILL_REACQ

    def _reacq_limit(self, t, xy):
        if t.seen == 0:
            return UNCOVERED_REACQ
        return super()._reacq_limit(t, xy) if self._free_to_move(t) else STILL_REACQ

    def _lost_ok(self, t):
        return t.seen > 0 and self._free_to_move(t)

    def _update(self, t, xy, step, reacq=False, det=None):
        jump = reacq and t.miss > 0
        super()._update(t, xy, step, reacq=reacq, det=det)
        if jump:
            t.hist = t.hist[-1:]

CUBE_BAND = (0.012, 0.055)     # m; cube tops at 0.033-0.035 (demonstrations); containers' tops are above 0.062
CLUSTER = 0.03                 # m; components closer than this are one object (cubes stand >= 8 cm apart: one
                               # container each, and containers keep >= 8 cm apart in every demonstration frame)
WALL_NEAR = 0.035              # m; cube-band components this close to a container top face are the container's walls
SAME_COLOUR = 0.05             # m; components of the same colour closer than this are one object
X_RANGE = (-0.42, 0.32)
Y_MAX = 0.36
STILL_AFTER = 20               # steps without container motion: the containers stand still
STILL_REACQ = 0.05             # m; in a still scene an unseen container away from the gripper is re-acquired only this
                               # close to where it was (the arm hides containers; it moves only what it touches)
GAP_GATE = 0.08               # m; frame gap: seen tracks re-associated to detections this close (optimal assignment)
GAP_STEPS = (1, 3, 6, 10, 15, 20, 25, 30, 40, 50, 60)   # gap lengths tried (constant-velocity prediction)
GAP_AMBIG = 0.02               # m; a rival prediction this much farther from a detection still makes it ambiguous
PUSH_NEAR = 0.12               # m; a container this close to the low TCP may have been pushed: the usual limits apply
BODY_BAND = (0.09, 0.14)       # m; a pillar standing on the table shows its side at these heights
LATE_BASE = 3                  # container top faces already in the first frames: the drop happened before the video
DROP_RISE = 2                  # drop: this many more top faces than at the start of the video ...
DROP_HOLD = 2                  # ... on this many consecutive frames
ACHROMATIC = ("white", "grey", "gray", "black")
COVER_CHECK = 12               # frames after the drop in which a hidden cube must have disappeared
UNCOVERED_REACQ = 0.04        # m; a never-seen track (cube still uncovered at the tracker start) takes a container only here
GEO_CUBE_TOP = (0.015, 0.062)  # m above the table plane: a cube (4.2 cm: 0.042); containers stand at ~0.073
GEO_MIN_SUPPORT = 0.3          # share of the inventory frames an object must be seen in
MOVING = 0.002                 # m per frame: a container that moves
JUMP_K = 5                    # a median per-frame move this many times the usual one is a hidden frame gap
JUMP_MIN = 0.015               # m; ... and at least this much
JUMP_R = 1.2                   # uncertainty radius after a jump, in jump lengths
JUMP_SHARE = 0.3               # share of the containers seen before that jump or vanish at once: a hidden gap
BLACK_SHARE = 0.3             # fewer seen tracks than this share: the video is blind at this frame
BLACK_MIN = 8                  # blind frames after which the identities are uncertain
GEO_COVER = 0.04               # m; a container top this close to a cube right after the drop covers it
GEO_COVER_N = 8                # frames after the drop for the geometric cover test (containers move <= ~3 cm)
FORCE_AFTER = 6                # frames after the first container top faces without a regular tracker start: forced start
START_SHARE = 0.7              # regular tracker start: this share of the cubes under a container (all but one at most)
FORCE_MIN = 0.5                # forced start: at least this share of the cubes (and 2) must have a container
FORCE_GATE = 0.06              # m; forced start: a cube takes a container detection this close (cubes stand >= 8 cm apart)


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


def standing(frames, occ, zmin=0.12, share=0.5):
    """The tall objects of `occ` ((xy, radius) from the first control frame) that stand there through the video
    (a body in at least `share` of 6 frames spread over it; the rest may be occluded): a container that was raised, or the arm low over the
    table when control began, is not a pillar."""
    n = len(frames)
    idx = sorted({min(n - 1, max(0, int(q * (n - 1)))) for q in (0.02, 0.2, 0.4, 0.6, 0.8, 0.98)})
    keep = []
    for c, r in occ:
        tall = seen = 0
        for t in idx:
            d = cam_data(frames[t], "front")
            if d is None:
                continue
            w = backproject(d[1], d[2], d[3])
            z = w[..., 2]
            m = np.isfinite(z) & (np.linalg.norm(w[..., :2] - np.asarray(c)[:2], axis=-1) < r)
            seen += 1
            # a standing body: pixels at mid height (above the container tops, below `zmin`) and above `zmin`;
            # an arm or a raised container hovering over the disc has no body down to the table
            body = int(np.sum(m & (z > BODY_BAND[0]) & (z < BODY_BAND[1])))
            tall += int(body >= 15 and m.sum() >= 6 and np.percentile(z[m], 95) > zmin)
        if seen and tall >= share * seen:
            keep.append((c, r))
    return keep


def _same(a, b):
    g = {"white", "grey"}
    return a == b or (a in g and b in g)


def inventory(frames, idx, exclude=()):
    """Cubes seen before the containers come down, from the front and wrist cameras of the frames `idx`.

    Components of all frames and both cameras within CLUSTER of each other are one cube; its colour is the name
    with the most pixels (white faces with grey shading count as one cube). Returns cubes numbered from 1:
    {id, colour, rgb, xy, cams, frames, npx, colours (pixel votes)}.
    """
    comps = []
    for t in idx:
        lids = [d["xy"] for d in tops(frames[t])]      # container top faces: components next to them are its walls
        for cam in ("front", "wrist"):
            c = cam_data(frames[t], cam)
            if c is None:
                continue
            for x in cube_components(*c):
                if any(np.linalg.norm(np.asarray(x["xy"]) - q) < WALL_NEAR for q in lids):
                    continue
                if any(np.linalg.norm(np.asarray(x["xy"]) - np.asarray(c)) < r for c, r in exclude):
                    continue                # the side of a tall object (pillar) in noisy depth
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
                      "colours": votes, "ext": best["ext"], "area": round(float(np.median([m["area"] for m in cl["m"]])), 6),
                      "nframes": len({m["t"] for m in cl["m"]})})
    cubes.sort(key=lambda c: (c["xy"][0], c["xy"][1]))
    for i, c in enumerate(cubes):
        c["id"] = i + 1
    return cubes


def geo_frames(f):
    """plus_geo Frames (front, wrist) of a parsed video frame, with the robot state for the robot mask."""
    from tasks import plus_geo as pg
    q = f.get("joints")
    eef = f.get("eef")
    fin = f.get("finger")
    out = []
    for cam, rk, dk, ek, kk in (("front", "rgb", "depth", "extrinsic", "intrinsics"),
                                ("wrist", "wrist", "wrist_depth", "wrist_extrinsic", "wrist_intrinsics")):
        if f.get(rk) is None or f.get(dk) is None or f.get(ek) is None:
            continue
        K = f.get(kk)
        out.append(pg.Frame(rgb=np.asarray(f[rk]), depth=np.asarray(f[dk], float).squeeze(),
                            extrinsic=np.asarray(f[ek], float), K=None if K is None else np.asarray(K, float),
                            q=None if q is None else np.asarray(q, float)[:7],
                            eef=None if eef is None else np.asarray(eef, float)[:6],
                            finger=0.04 if fin is None else float(fin), cam=cam))
    return out


def geo_inventory(frames, idx, exclude=()):
    """Cubes seen before the containers come down, found by GEOMETRY (shared tasks/plus_geo: height above the
    fitted table plane, footprint; the robot masked from its own state; pillars dropped as tall), front and wrist
    merged per frame, clustered over the frames `idx`. Colour is only an attribute (plus_geo's colour of the top
    face, majority over frames). Same output as `inventory`: cubes numbered from 1 by (x, y)."""
    from tasks import plus_geo as pg
    comps = []
    for t in idx:
        fr = geo_frames(frames[t])
        if not fr:
            continue
        sc = pg.detect_views(fr)
        for o in sc.objects:
            if o.kind != "object" or not (GEO_CUBE_TOP[0] <= o.top <= GEO_CUBE_TOP[1]):
                continue                    # containers in the air, pillars, flat clutter
            xy = np.asarray(o.xy[:2], float)
            if any(np.linalg.norm(xy - np.asarray(c)) < r for c, r in exclude):
                continue
            col = o.colour or {}
            comps.append({"xy": xy, "colour": str(col.get("name", "grey")), "rgb": list(col.get("rgb", [128, 128, 128])),
                          "npx": int(o.n_pixels), "area": float(o.area), "ext": [round(o.length, 3), round(o.width, 3)],
                          "cam": "+".join((o.extra or {}).get("views", [o.cam])), "t": t, "top": float(o.top)})
    clusters = []
    for x in sorted(comps, key=lambda q: -q["npx"]):
        for cl in clusters:
            if np.linalg.norm(cl["xy"] - x["xy"]) < CLUSTER:
                cl["m"].append(x)
                cl["xy"] = np.mean([m["xy"] for m in cl["m"]], axis=0)
                break
        else:
            clusters.append({"xy": x["xy"].copy(), "m": [x]})
    nfr = max(1, len({x["t"] for x in comps}))
    cubes = []
    for cl in clusters:
        frs = {m["t"] for m in cl["m"]}
        if len(frs) < GEO_MIN_SUPPORT * nfr and nfr >= 3:
            continue                        # seen in too few of the frames: noise, a passing shadow
        votes = {}
        for m in cl["m"]:
            votes[m["colour"]] = votes.get(m["colour"], 0) + m["npx"]
        col = max(votes, key=votes.get)
        best = max(cl["m"], key=lambda m: m["npx"])
        cubes.append({"colour": col, "rgb": [int(v) for v in np.median([m["rgb"] for m in cl["m"]], axis=0)],
                      "xy": np.round(cl["xy"], 4).tolist(), "cams": sorted({c for m in cl["m"] for c in m["cam"].split("+")}),
                      "npx": int(sum(m["npx"] for m in cl["m"])), "colours": votes, "ext": best["ext"],
                      "area": round(float(np.median([m["area"] for m in cl["m"]])), 6), "nframes": len(frs),
                      "top": round(float(np.median([m["top"] for m in cl["m"]])), 4), "source": "geo"})
    cubes.sort(key=lambda c: (c["xy"][0], c["xy"][1]))
    for i, c in enumerate(cubes):
        c["id"] = i + 1
    return cubes


def merge_inventory(geo, hsv, r=0.025):
    """Geometry decides which objects exist and where (geo_inventory); the task's tuned colour classes (inventory)
    name the colour when a colour blob lies within r of a geometry object (plus_geo's generic hue names are
    rougher: orange reads as yellow). Geometry-only objects keep plus_geo's colour. Returns (cubes, colour-only
    blobs with no geometry object)."""
    out, used = [], set()
    for g in geo:
        d = [(float(np.linalg.norm(np.asarray(h["xy"]) - np.asarray(g["xy"]))), j) for j, h in enumerate(hsv)
             if j not in used]
        d.sort()
        if d and d[0][0] < r:
            h = hsv[d[0][1]]
            used.add(d[0][1])
            c = dict(h, xy=g["xy"], source="geo+colour", geo_colour=g["colour"], top=g.get("top"),
                     nframes=max(int(h.get("nframes", 0)), int(g.get("nframes", 0))))
        else:
            c = dict(g)
        out.append(c)
    out.sort(key=lambda c: (c["xy"][0], c["xy"][1]))
    for i, c in enumerate(out):
        c["id"] = i + 1
    return out, [h for j, h in enumerate(hsv) if j not in used]


def tops(f):
    """Container top faces of one parsed frame (front and wrist, unmerged), for drop detection and sheets."""
    out = []
    for cam in ("front", "wrist"):
        c = cam_data(f, cam)
        if c is not None:
            out += top_faces(c[1], c[2], c[3])
    return out


def _n_tops(f, exclude=()):
    return sum(1 for d in tops(f) if all(np.linalg.norm(d["xy"] - np.asarray(c)) > r for c, r in exclude))


def drop_frame(frames, first=1, exclude=()):
    """Index of the first frame of the container drop: DROP_RISE more top faces than the static ones at the start of
    the video (a pillar side in noisy depth, other clutter), on DROP_HOLD consecutive frames; else the first rise by
    one face held for 3 frames; None if the count never rises (the video starts after the drop)."""
    n = len(frames)
    if n <= first:
        return None
    counts = {}

    def c(t):
        if t not in counts:
            counts[t] = _n_tops(frames[t], exclude)
        return counts[t]
    base = int(np.median([c(t) for t in range(first, min(n, first + 3))]))
    if base >= LATE_BASE:
        return None                     # the containers already stand at the start: the video begins after the drop
    for rise, hold in ((DROP_RISE, DROP_HOLD), (1, 3)):
        run = 0
        for t in range(first, n):
            run = run + 1 if c(t) >= base + rise else 0
            if run >= hold:
                return t - hold + 1
    return None


def covered(frames, cubes, t0, n=COVER_CHECK):
    """Marks every inventory cube that is still visible (same colour within 2.5 cm) in most of the frames t0+3..t0+3+n:
    a cube that stays visible after the drop is not under a container (clutter, a cube left uncovered)."""
    idx = [t for t in range(t0 + 3, min(len(frames), t0 + 3 + n))]
    if not idx:
        return cubes
    seen = {c["id"]: 0 for c in cubes}
    for t in idx:
        comps = []
        for cam in ("front", "wrist"):
            cd = cam_data(frames[t], cam)
            if cd is not None:
                comps += cube_components(*cd)
        for c in cubes:
            if any(np.linalg.norm(np.asarray(x["xy"]) - np.asarray(c["xy"][:2])) < 0.025 and _same(x["colour"], c["colour"])
                   for x in comps):
                seen[c["id"]] += 1
    # geometry first: a container top face over the cube right after the drop covers it, whatever the colours look
    # like (a dark blue light made white container walls "blue": a covered blue cube was dropped as uncovered)
    gidx = [t for t in range(t0 + 1, min(len(frames), t0 + 1 + GEO_COVER_N))]
    under = {c["id"]: 0 for c in cubes}
    for t in gidx:
        lids = [d["xy"] for d in tops(frames[t])]
        for c in cubes:
            if any(np.linalg.norm(np.asarray(q) - np.asarray(c["xy"][:2])) < GEO_COVER for q in lids):
                under[c["id"]] += 1
    for c in cubes:
        geo = bool(gidx) and under[c["id"]] >= 0.4 * len(gidx)
        # white, grey and black cannot be told from the containers' own walls and shadows in the cube band
        c["covered"] = geo or c["colour"] in ACHROMATIC or seen[c["id"]] < 0.6 * len(idx)
        c["cover_votes"] = {"top_over": under[c["id"]], "of": len(gidx), "colour_seen": seen[c["id"]], "of_colour": len(idx)}
    return cubes


def step_obs(f, step):
    """The tracker's observation view of a parsed frame."""
    return SimpleNamespace(step=step, depth=None if f.get("depth") is None else np.asarray(f["depth"], float).squeeze(),
                           extrinsic=f.get("extrinsic"),
                           wrist_depth=None if f.get("wrist_depth") is None else np.asarray(f["wrist_depth"], float).squeeze(),
                           wrist_extrinsic=f.get("wrist_extrinsic"), wrist_K=f.get("wrist_intrinsics"))


def force_start(tr, step, dets, gate=FORCE_GATE) -> bool:
    """Heuristic tracker start when the regular one (all but one cube under a container on two frames) never came:
    every cube takes the container detection within `gate` (Hungarian), the others start as empty containers;
    cubes without a container start unseen (re-acquisition can still find them)."""
    from scipy.optimize import linear_sum_assignment
    from tasks.plus_containers import Track
    if not dets or not tr.tracks:
        return False
    D = np.array([d["xy"] for d in dets])
    P = np.array([t.pos for t in tr.tracks])
    C = np.linalg.norm(P[:, None] - D[None], axis=2)
    r, c = linear_sum_assignment(C)
    ok = [(i, j) for i, j in zip(r, c) if C[i, j] < gate]
    if len(ok) < max(2, FORCE_MIN * len(tr.tracks)):
        return False                # the inventory does not match the containers: no identities to trust
    tr.started, tr.start_step = True, step
    for i, j in ok:
        tr._update(tr.tracks[i], D[j], step)
    matched = {i for i, _ in ok}
    for k, t in enumerate(tr.tracks):
        if k not in matched:
            t.miss = 1
    used = {j for _, j in ok}
    n_empty = 0
    for j in range(len(D)):
        if j in used or any(np.linalg.norm(D[j] - D[u]) < 0.03 for u in used):
            continue
        n_empty += 1
        t = Track(f"empty{n_empty}", D[j])
        t.seen, t.last_seen = 1, step
        t.hist.append((step, t.pos.copy()))
        tr.tracks.append(t)
        tr.by_key[t.key] = t
        used.add(j)
    tr._event(f"step {step}: forced start with {len(ok)} of {len(matched) + sum(1 for k in range(len(P)) if k not in matched)} "
              f"cubes under a container within {gate} m and {n_empty} empty container(s)")
    tr.forced_start = True
    return True


def _same_frame(a, b):
    for k in ("depth", "wrist_depth"):
        x, y = a.get(k), b.get(k)
        if x is None or y is None or not np.array_equal(x, y):
            return False
    return True


def track_video(frames, cubes, start=0, log=None, keep_every=0):
    """Run the container tracker over the video frames from `start`.

    The tracker keys are the cube ids (int); containers that came down on no cube get keys "empty<k>". Steps of
    the video are numbered from -len(frames) so that the execution continues at step 0 with the same tracker.

    Returns:
        (tracker, snaps): snaps holds (frame index, tracker snapshot) every `keep_every` frames (0: none).
    """
    tr = VusTracker({c["id"]: np.array(c["xy"][:2], float) for c in cubes}, log=log)
    tr.forced_start = False
    n = len(frames)
    snaps = []
    first = None
    prev = None
    for t in range(start, n):
        f = frames[t]
        tcp = None if f.get("eef") is None else np.asarray(f["eef"], float)[:3]
        if prev is not None and _same_frame(prev, f):
            continue                        # a repeated frame (a frozen stream) carries no new positions
        prev = f
        dets = tr.observe(step_obs(f, t - n), tcp=tcp)
        if not tr.started:
            if dets and first is None:
                first = t
            if first is not None and FORCE_AFTER <= t - first <= FORCE_AFTER + 14:
                force_start(tr, t - n, dets)    # only right after the drop, while the containers are on the cubes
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
