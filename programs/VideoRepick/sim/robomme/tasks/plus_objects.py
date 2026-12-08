"""Tracking identical small objects that move on the table, from the front and wrist RGB-D cameras (RoboMME-Plus,
shared module).

Written for RoboMME-Plus VideoRepick (tasks/videorepick_plus.py, tools/videorepick/plus_vr_video.py): 6-10 objects of
one colour, one of which the conditioning video picks and puts down, then every object wanders. The containers of the
permanence tasks have their own tracker (tasks/plus_containers.py); this one is for objects about one cube in size
that may stand close together.

What the released Plus demonstrations show (work/ana/, no simulator start; front and wrist depth of every frame):
  - VideoRepick objects are open cylinder arcs ("C" shapes), 3.6 cm across, top rim at z 0.040-0.041 m; one colour per
    episode (green, violet); 6 (easy), 10 (medium) and 7 (hard) of them;
  - the video picks one, puts it back down (frames ~75-145), the robot moves to TCP (0, 0, 0.2), then from frame ~220
    EVERY object wanders at once (median 3.6 mm/frame, p90 4.4) until frame ~815 (easy) or ~60 control steps into the
    execution (medium, hard); during the execution an object just put down may slide away fast (easy: ~15 cm at up to
    20 mm/step right after the release);
  - objects come as close as ~3 cm (centre to centre); two touching objects form one blob.

Detection (no model call): saturated pixels (the table is excluded by height, the robot, button and pillar are grey)
at z 0.012-0.065 m, grouped into blobs; a blob must reach TOP_MIN (the button cap, white but saturated under coloured
light, stays below); its position is the mean of the pixels within UPPER of its top (the rim: removes most of the
front camera's perspective bias, front-wrist offsets 3-5 mm); a blob whose upper area holds several objects is split
by k-means. Wrist detections replace front detections within MERGE_DIST; wrist blobs cut by the image border are left
to the front camera.

Tracking: one track per object; constant-velocity prediction, global assignment (Hungarian) with a gate that grows
while a track is unseen, coasting, re-acquisition of unseen tracks by unexplained detections. Identity uncertainty is
explicit as in plus_containers: when a detection could belong to more than one unseen track their identity sets are
merged (each track keeps its most likely identity, its key). A held object follows the TCP.
"""
from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from perception import K_DEFAULT, backproject

Z_BAND = (0.012, 0.065)     # m; pixel heights of standing objects (tops 0.040-0.041; RoboMME cubes 0.042)
TOP_MAX = 0.054             # m; a higher blob top is the gripper's fingers (pink under coloured light) or a lifted object
TOP_MIN = 0.028             # m; a blob's top (95th percentile) must reach this (an object knocked onto its side shows
                            # 0.035, easy demo after the first put-down; the button is excluded by its own disc)
UPPER = 0.012               # m; centroid from the pixels this close to the blob top
SAT_MIN = 0.25              # saturation of object pixels (table excluded by height; robot, button, pillar grey)
CELL = 0.005
A1 = 0.00095               # m^2; default upper area of one object in 5 mm cells (arc demos: wrist 8.5-11.3e-4, front
                            # 7.3-10.0e-4 median per episode); the tracker measures it per camera on its first frame
                            # (object shapes differ between episodes: arcs, stars; RoboMME cubes)
HUE_TOL = 40.0              # degrees; object pixels lie within this of the objects' hue (measured on the first frame;
                            # the medium demonstration's pink light patches turn the grey robot and button pink)
MIN_AREA = 0.00025
X_RANGE = (-0.40, 0.32)
Y_MAX = 0.36
MERGE_DIST = 0.025          # m; front and wrist detections closer than this are one object
BORDER = 2                  # px; wrist blobs touching the image border are partial (left to the front camera)
GATE = 0.022                # m; base association gate (objects move <= ~5 mm/step while they wander, stand >= 3 cm apart)
GATE_GROW = 0.004           # m per unseen step
GATE_MAX = 0.07
REACQ = 0.10                # m; an unexplained detection may re-acquire an unseen track this far from its prediction
LOOSE = 30                  # steps after a release during which the released object may slide fast (easy demo: ~15 cm
                            # at up to 31 mm/step right after the put-down)
LOOSE_GATE = 0.08
RATIO = 10.0                # an unseen track whose likelihood of a detection is within this factor of the best
                            # track's is a rival: their identities are merged
SIGMA0 = 0.006              # m; position spread of a just-seen object
WANDER = 0.0036             # m/step; spread growth of an unseen object while the scene moves (demo median speed)
FAR = 0.045                 # m; a detection farther than this from every track is a new sighting of an unseen one
MOVE_EPS = 0.004            # m over MOVE_WIN matched steps: a track moving less is still
MOVE_WIN = 10
SPLIT_LONG = 1.45           # a blob longer than this many object widths (and elongated) holds two objects
TOUCH_R = 0.045             # m; an object this near the TCP (fingers open 8 cm) may be pushed ...
TOUCH_Z = 0.08              # ... while the TCP is this low (object tops 0.04 m)
GEO_EVERY = 20             # steps between geometry re-checks of the blob detector
UNDER_Z = 0.12              # m; a TCP below this hides the objects under the gripper ...
UNDER_R = 0.06              # ... within this (xy) of it: their tracks are re-found only within UNDER_REACH
UNDER_REACH = 0.03
WANDER_EPS = 0.012            # m over MOVE_WIN steps: an object moving by itself (Plus wander: ~0.036)


def _hue_dist(h, ref):
    d = np.abs(h - ref) % 360.0
    return np.minimum(d, 360.0 - d)


def object_blobs(rgb, depth_mm, E, K=None, exclude=(), cam="front", a1=A1, hue=None, geo=None):
    """Object detections of one RGB-D frame.

    Args:
        rgb, depth_mm: Image and depth (millimetres).
        E: World-to-camera extrinsic (3x4).
        K: Intrinsics (default: the RoboMME 256x256 pinhole).
        exclude: (xy, radius, zmax) discs whose pixels below zmax are ignored (button, pillar footprint).
        cam: "front" or "wrist" (wrist blobs cut by the image border are dropped).
        a1: Upper area of one object (m^2); a blob holding several is split by k-means; None: no split.
        hue: Objects' hue (degrees); pixels farther than HUE_TOL from it are ignored; None: any hue.
        geo: (z_hi, top_min, top_max) of the pixel band and blob tops (default: Z_BAND[1], TOP_MIN, TOP_MAX; the
            tracker measures them on its first frame).

    Returns:
        dicts: xy (world), area (m^2 of the upper part per object), n (objects in the blob), top (m), cam, hue.
    """
    if rgb is None or depth_mm is None or E is None:
        return []
    w = backproject(depth_mm, np.asarray(E, dtype=float), K_DEFAULT if K is None else np.asarray(K, dtype=float))
    z = w[..., 2]
    hsv = np.asarray(Image.fromarray(np.asarray(rgb, dtype=np.uint8)).convert("HSV")).astype(float)
    sat, hdeg = hsv[..., 1] / 255.0, hsv[..., 0] * 360.0 / 255.0
    g = geo or (Z_BAND[1], TOP_MIN, TOP_MAX)
    z_hi, top_min, top_max = g[:3]
    sat_min = g[3] if len(g) > 3 else SAT_MIN
    ok = np.isfinite(z) & (z > Z_BAND[0]) & (z < z_hi) & (w[..., 0] > X_RANGE[0]) & (w[..., 0] < X_RANGE[1]) & \
        (np.abs(w[..., 1]) < Y_MAX) & (sat > sat_min)
    if hue is not None:
        ok &= _hue_dist(hdeg, hue) < HUE_TOL
    for xy, r, zmax in exclude:
        ok &= ~((np.linalg.norm(w[..., :2] - np.asarray(xy)[None, None], axis=-1) < r) & (z < zmax))
    lab, n = ndimage.label(ok, structure=np.ones((3, 3)))
    out = []
    H, W = ok.shape
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None:
            continue
        m = lab[sl] == i
        if m.sum() < 5:
            continue
        if cam == "wrist" and (sl[0].start < BORDER or sl[1].start < BORDER or sl[0].stop > H - BORDER
                               or sl[1].stop > W - BORDER):
            continue
        p = w[sl][m]
        hb = hdeg[sl][m]
        top = float(np.percentile(p[:, 2], 95))
        if top < top_min or top > top_max:
            continue
        q = p[p[:, 2] > top - UPPER][:, :2]
        cells = np.unique(np.floor(q / CELL).astype(int), axis=0)
        area = len(cells) * CELL ** 2
        if area < MIN_AREA:
            continue
        ang = np.deg2rad(hb)
        hmean = float(np.rad2deg(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) % 360.0)
        k = 1 if a1 is None else max(1, int(area / a1 + 0.3))
        if k == 1 and a1 is not None and len(q) >= 8:
            # two touching objects, one partly hiding the other: too little area for two, but elongated
            qc = q - q.mean(0)
            ev, vec = np.linalg.eigh(np.cov(qc.T))
            major = np.ptp(np.percentile(qc @ vec[:, 1], [3, 97]))
            minor = np.ptp(np.percentile(qc @ vec[:, 0], [3, 97]))
            if major > SPLIT_LONG * np.sqrt(a1) and major > 1.5 * max(minor, 1e-3):
                k = 2
        if k == 1 or len(q) < 4 * k:
            out.append({"xy": q.mean(0), "area": area, "n": 1, "top": top, "cam": cam, "hue": hmean})
            continue
        c = [q[0]]
        for _ in range(k - 1):
            d = np.min(np.linalg.norm(q[:, None] - np.array(c)[None], axis=2), axis=1)
            c.append(q[int(np.argmax(d))])
        c = np.array(c)
        for _ in range(15):
            a = np.argmin(np.linalg.norm(q[:, None] - c[None], axis=2), axis=1)
            c = np.array([q[a == j].mean(0) if (a == j).any() else c[j] for j in range(k)])
        for j in range(k):
            out.append({"xy": c[j], "area": area / k, "n": k, "top": top, "cam": cam, "hue": hmean})
    return out


def fused_objects(o, exclude=(), a1=None, hue=None, geo=None):
    """Front and wrist object detections of one observation, merged (wrist preferred).

    a1: {cam: one object's upper area} (None: no split); hue: objects' hue (None: any)."""
    a1 = a1 or {}
    wrist = []
    if getattr(o, "wrist_depth", None) is not None and getattr(o, "wrist_extrinsic", None) is not None:
        wrist = object_blobs(getattr(o, "wrist", None), o.wrist_depth, o.wrist_extrinsic, getattr(o, "wrist_K", None),
                             exclude=exclude, cam="wrist", a1=a1.get("wrist"), hue=hue, geo=geo)
    front = object_blobs(getattr(o, "rgb", None), o.depth, o.extrinsic, getattr(o, "K", None), exclude=exclude,
                         cam="front", a1=a1.get("front"), hue=hue, geo=geo)
    out = list(wrist)
    for d in front:
        if all(np.linalg.norm(d["xy"] - w["xy"]) > MERGE_DIST for w in wrist):
            out.append(d)
    return out


def geo_objects(o, exclude=(), expected_area=None, views=("wrist", "front")):
    """Geometry-first detections of one observation through the shared module tasks/plus_geo.py (depth: height above
    the fitted table plane, footprint; the robot masked from its own joint state; pillars dropped as tall), in this
    tracker's detection format. Colour is only an attribute (hue, saturation). `exclude` discs (button, pillar) are
    dropped. Wrist cut-offs (objects touching the wrist image border) are left to the front view."""
    from tasks import plus_geo as pg
    frames = []
    for cam in views:
        if cam == "wrist" and (getattr(o, "wrist_depth", None) is None or getattr(o, "wrist_extrinsic", None) is None
                               or getattr(o, "wrist", None) is None):
            continue
        if cam == "front" and (getattr(o, "depth", None) is None or getattr(o, "rgb", None) is None):
            continue
        try:
            frames.append(pg.frame_from_obs(_GeoObs(o), cam))
        except Exception:                  # noqa: BLE001 - a view that cannot be read is skipped
            continue
    if not frames:
        return []
    kw = {"drop_xy": [(np.asarray(xy, float)[:2], float(r)) for xy, r, _ in exclude]}
    if expected_area:
        kw["expected_area"] = float(expected_area)
    scene = pg.detect_views(frames, merge_dist=MERGE_DIST, prefer="wrist", **kw)
    worlds = {}
    out = []
    for ob in scene.objects:
        if ob.kind not in ("object", "large"):
            continue
        bb = ob.bbox or (10, 10, 10, 10)
        at_border = min(bb[0], bb[1]) <= BORDER or max(bb[2], bb[3]) >= 255 - BORDER
        if ob.cam == "wrist" and at_border and len(ob.extra.get("views", [])) < 2:
            continue                       # cut by the wrist image border: partial, position biased
        col = ob.colour or {}
        xy = _top_centre(o, ob, worlds)
        out.append({"xy": xy, "area": float(ob.area), "n": 1, "top": float(ob.top),
                    "cam": ob.cam, "hue": float(col.get("h", 0.0)), "sat": float(col.get("s", 0.0)),
                    "achromatic": bool(col.get("achromatic", True)), "colour": col.get("name"), "shape": ob.shape,
                    "kind": ob.kind})
    return out


def _top_centre(o, ob, worlds):
    """Position of a geometry-first object from the pixels of its upper part (within UPPER of its top) in the bounding
    box of its own view: the footprint centre of a front-camera height map is pulled away from the camera by the
    object's visible side (~1-4 cm); the top face is not."""
    xy0 = np.asarray(ob.xy, float)[:2]
    try:
        cam = ob.cam
        if cam not in worlds:
            if cam == "wrist":
                d, E, K = getattr(o, "wrist_depth", None), getattr(o, "wrist_extrinsic", None), getattr(o, "wrist_K", None)
            else:
                d, E, K = getattr(o, "depth", None), getattr(o, "extrinsic", None), getattr(o, "K", None)
            worlds[cam] = None if d is None or E is None else backproject(
                d, np.asarray(E, float), K_DEFAULT if K is None else np.asarray(K, float))
        w = worlds[cam]
        if w is None or not ob.bbox:
            return xy0
        u0, v0, u1, v1 = [int(round(x)) for x in ob.bbox]
        p = w[max(0, v0):v1 + 1, max(0, u0):u1 + 1].reshape(-1, 3)
        p = p[np.isfinite(p[:, 2]) & (np.linalg.norm(p[:, :2] - xy0, axis=1) < 0.035) & (p[:, 2] > 0.006)
              & (p[:, 2] < float(ob.top) + 0.008)]          # not the fingers or the arm above it
        if len(p) < 8:
            return xy0
        top = float(np.percentile(p[:, 2], 95))
        q = p[p[:, 2] > top - UPPER][:, :2]
        return q.mean(0) if len(q) >= 5 and np.linalg.norm(q.mean(0) - xy0) < 0.04 else xy0
    except Exception:                      # noqa: BLE001 - keep the footprint centre
        return xy0


class _GeoObs:
    """The attributes plus_geo.frame_from_obs reads, with defaults for observations that lack robot state."""

    def __init__(self, o):
        self._o = o
        p = getattr(o, "p", None)
        self.p = np.zeros(3) if p is None else np.asarray(p, float)
        r = getattr(o, "rpy", None)
        self.rpy = np.zeros(3) if r is None else np.asarray(r, float)
        self.q = getattr(o, "q", None)
        f = getattr(o, "finger", None)
        self.finger = 0.04 if f is None else float(f)
        self.step = getattr(o, "step", 0)
        for k in ("rgb", "depth", "extrinsic", "wrist", "wrist_depth", "wrist_extrinsic", "wrist_K"):
            setattr(self, k, getattr(o, k, None))


class Track:
    """One object: position, velocity, unseen count, identity set (keys it may be)."""

    def __init__(self, key, xy):
        self.key = key
        self.pos = np.asarray(xy, dtype=float).copy()
        self.vel = np.zeros(2)
        self.miss = 0
        self.ident = {key}
        self.held = False
        self.seen = 1
        self.last_seen = None
        self.hist = []
        self.loose_until = None
        self.hue = None             # this object's hue (mixed-colour scenes only)
        self.touch = None           # last step the gripper was low and close (the robot may have pushed it)

    def pred(self):
        return self.pos + (self.vel if self.miss < 12 else 0.0)

    def gate(self, step=None):
        g = min(GATE + GATE_GROW * self.miss + float(np.linalg.norm(self.vel)), GATE_MAX)
        if self.loose_until is not None and step is not None and step <= self.loose_until:
            g = max(g, LOOSE_GATE)
        return g


class ObjectTracker:
    """Tracks every object of the scene (see the module docstring).

    Args:
        exclude: (xy, radius, zmax) discs ignored by the detector (button, pillar).
        log: Optional callable for event lines.
    """

    def __init__(self, exclude=(), log=None, geometry_first="auto"):
        self.exclude = list(exclude)
        self.tracks, self.by_key = [], {}
        self.started = False
        self.start_step = None
        self.last_motion = None
        self.last_wander = None     # last step an object moved away from the gripper (the scene itself moves)
        self.motion_steps = 0
        self.events, self.merges = [], []
        self.log = log
        self.n_dets = []
        self.a1 = None              # {cam: upper area of one object}, measured on the first frame
        self.hue = None             # objects' hue (degrees), measured on the first frame
        self.modes = None           # the colours' hues in a mixed-colour scene
        self.geo = None             # (z_hi, top_min, top_max) measured on the first frame
        self.obj_top = 0.041        # objects' top height (m), measured on the first frame
        self.sat_min = SAT_MIN      # object pixels' saturation threshold (lower for pale objects)
        self.use_hue = True         # hue gating (off for pale objects: their hue is unreliable)
        self.hue_word = None        # objects' mean hue over the calibration frames (the prompt's colour word)
        self.speeds = []            # recent per-step displacements of continuously seen objects (m)
        # detector: True = geometry-first (tasks/plus_geo.py: depth, robot masked; colour only an attribute); False =
        # the saturated-blob detector (top-face centroids, accurate next to the gripper); "auto" = the blob detector
        # only where geometry confirms it finds every object, re-checked by geometry while the episode runs
        self.auto = geometry_first == "auto"
        self.geometry_first = bool(geometry_first) and not self.auto
        self._geo_checks = []
        self.colour_name = None     # objects' colour name (geometry-first mode)

    # ------------------------------------------------------------------ queries
    def pos(self, key):
        return self.by_key[key].pos.copy()

    def vel(self, key):
        return self.by_key[key].vel.copy()

    def unseen(self, key) -> int:
        return self.by_key[key].miss

    def candidates(self, key):
        return [t for t in self.tracks if key in t.ident]

    def ambiguous(self, key) -> bool:
        return len(self.candidates(key)) > 1

    def others(self, key):
        return [t.pos.copy() for t in self.tracks if t.key != key and not t.held]

    def moving(self, step, quiet=20) -> bool:
        return self.started and self.last_motion is not None and step - self.last_motion < quiet

    def set_held(self, key, held: bool, xy=None, step=None):
        """Hold (the track follows the TCP) or release an object; a released object may slide fast for LOOSE steps
        and counts as unseen until a detection confirms it."""
        t = self.by_key[key]
        t.held = held
        if xy is not None:
            t.pos = np.asarray(xy, dtype=float)[:2].copy()
            t.vel = np.zeros(2)
            t.miss = 0 if held else 1
            t.hist = []
        if not held and step is not None:
            t.loose_until = step + LOOSE

    def nearest(self, xy, free_only=True):
        c = [t for t in self.tracks if not (free_only and t.held)]
        if not c:
            return None, np.inf
        d = [float(np.linalg.norm(t.pos - np.asarray(xy)[:2])) for t in c]
        j = int(np.argmin(d))
        return c[j].key, d[j]

    # ------------------------------------------------------------------ update
    def _event(self, msg):
        self.events.append(msg)
        if self.log:
            self.log(f"  tracker: {msg}")

    def start(self, step, dets):
        """One track per detection, keys 1..n numbered by (x, y)."""
        dets = sorted(dets, key=lambda d: (round(float(d["xy"][0]), 3), round(float(d["xy"][1]), 3)))
        self.tracks = [Track(i + 1, np.asarray(d["xy"], float)) for i, d in enumerate(dets)]
        for t, d in zip(self.tracks, dets):
            t.hue = d.get("hue")
            t.last_seen = step
            t.hist.append((step, t.pos.copy()))
        self.by_key = {t.key: t for t in self.tracks}
        self.started, self.start_step = True, step
        self._event(f"step {step}: started with {len(self.tracks)} objects")

    def calibrate(self, o):
        """Measure one object's size and height and the objects' colours on one frame."""
        if self.auto:
            return self._calibrate_auto([o])
        if self.geometry_first:
            return self._calibrate_geo(o)
        return self._calibrate_colour(o)

    def _calibrate_auto(self, obs):
        """Choose the detector: geometry counts the objects on the calibration frames; the blob detector is kept only
        if it finds at least as many (saturated objects, ordinary light), else geometry-first (grey / white / black
        objects, coloured light)."""
        obs = list(obs)
        n_geo = [len(geo_objects(o, self.exclude)) for o in obs[:4]]
        g = float(np.median(n_geo)) if n_geo else 0.0
        self.auto = False
        self.geometry_first = False
        ok = False
        rest = list(obs)
        while rest and not ok:
            ok = self._calibrate_colour(rest.pop(0))
        n_col = []
        if ok:
            for o in obs[:4]:
                try:
                    n_col.append(len(self.detect(o)))
                except Exception:          # noqa: BLE001
                    n_col.append(0)
        c = float(np.median(n_col)) if n_col else 0.0
        if ok and c >= g and c > 0 and self.sat_min >= SAT_MIN:
            self._event(f"detector: saturated blobs ({c:.0f} objects; geometry {g:.0f}), re-checked by geometry")
            self.watch_geo = True
            return True
        self._event(f"detector: geometry-first (blobs {c:.0f} objects, geometry {g:.0f})")
        self.geometry_first, self.watch_geo = True, False
        self.a1 = None
        for o in obs:
            if self._calibrate_geo(o):
                return True
        return False

    def _calibrate_geo(self, o):
        """Geometry-first calibration: object top, footprint per camera, colours (mixed-colour scenes keep per-object
        hue as an identity cue; one-colour or unsaturated scenes track by position only)."""
        raw = geo_objects(o, self.exclude)
        raw = [d for d in raw if d["kind"] == "object"] or raw
        if not raw:
            return False
        self.sat_min, self.use_hue, self.hue = 0.0, False, None
        self.obj_top = float(np.median([d["top"] for d in raw]))
        self.geo = (max(Z_BAND[1], self.obj_top + 0.025), min(TOP_MIN, self.obj_top - 0.012),
                    max(TOP_MAX, self.obj_top + 0.014), 0.0)
        ar = {c: [d["area"] for d in raw if d["cam"] == c] for c in ("wrist", "front")}
        a = {c: float(np.median(v)) for c, v in ar.items() if v}
        self.a1 = {c: a.get(c, a.get("front" if c == "wrist" else "wrist", A1)) for c in ("wrist", "front")}
        self.modes = None
        chrom = [d for d in raw if not d["achromatic"] and d["sat"] >= SAT_MIN]
        if len(chrom) >= max(2, 0.7 * len(raw)):
            ang = np.deg2rad([d["hue"] for d in chrom])
            z = np.exp(1j * ang).mean()
            if abs(z) < 0.85:
                # several colours: hue stays an identity cue per object (the original task's mixed cubes)
                h = np.zeros(36)
                for d in chrom:
                    h[int(d["hue"] // 10) % 36] += 1
                hs = 2 * h + np.roll(h, 1) + np.roll(h, -1)
                modes = []
                for i in sorted([i for i in range(36) if hs[i] >= hs[i - 1] and hs[i] > hs[(i + 1) % 36]
                                 and hs[i] >= 0.15 * hs.max()], key=lambda i: -hs[i]):
                    near = [d["hue"] for d in chrom if _hue_dist(d["hue"], i * 10 + 5.0) < 25]
                    c = float(np.rad2deg(np.angle(np.exp(1j * np.deg2rad(near)).sum())) % 360.0) if near else i * 10 + 5.0
                    if all(_hue_dist(c, m) > HUE_TOL for m in modes):
                        modes.append(c)
                if len(modes) >= 2:
                    self.modes, self.use_hue = modes, True
            self.hue_word = float(np.rad2deg(np.angle(z)) % 360.0) if abs(z) > 0.6 else None
        names = [d.get("colour") for d in raw if d.get("colour")]
        self.colour_name = max(set(names), key=names.count) if names else None
        self._event(f"geometry-first: object top {self.obj_top:.3f} m; footprint "
                    f"{', '.join(f'{c} {v * 1e4:.1f} cm^2' for c, v in self.a1.items())}; {len(raw)} objects; colour "
                    f"{self.colour_name}" + (f"; mixed colours {[round(m) for m in self.modes]}" if self.modes else ""))
        return True

    def _calibrate_colour(self, o):
        """Measure one object's upper area per camera and the objects' hue on one frame (unsplit blobs, any hue)."""
        # first frame (the robot is high): any object height up to 0.12 m; band and top limits follow the objects
        # saturation ladder: coloured objects first; pale objects (lower saturation); any colour (depth only)
        best = None
        for sat in (SAT_MIN, 0.12, 0.0):
            raw = fused_objects(o, self.exclude, geo=(0.13, 0.018, 0.12, sat))
            if len(raw) >= 2:
                best = (sat, raw)
                break
            if raw and (best is None or len(raw) > len(best[1])):
                best = (sat, raw)
        if best is None:
            return False
        self.sat_min, raw = best
        self.use_hue = self.sat_min >= 0.2
        self.obj_top = float(np.median([d["top"] for d in raw]))
        self.geo = (max(Z_BAND[1], self.obj_top + 0.025), min(TOP_MIN, self.obj_top - 0.012),
                    max(TOP_MAX, self.obj_top + 0.014), self.sat_min)
        ar = {c: [d["area"] for d in raw if d["cam"] == c] for c in ("wrist", "front")}
        a = {c: float(np.median(v)) for c, v in ar.items() if v}
        lo = min(a.values())
        # areas are in table units: a camera whose median is much larger sees touching objects as one blob
        a = {c: (lo if v > 1.5 * lo else v) for c, v in a.items()}
        self.a1 = {c: a.get(c, a.get("front" if c == "wrist" else "wrist", A1)) for c in ("wrist", "front")}
        ang = np.deg2rad([d["hue"] for d in raw])
        wgt = np.array([d["area"] for d in raw])
        z = (np.exp(1j * ang) * wgt).sum() / wgt.sum()
        # hue gating only for one-colour scenes (Plus); several colours (original hard) track every object
        self.hue = float(np.rad2deg(np.angle(z)) % 360.0) if abs(z) > 0.85 and self.use_hue else None
        self.modes = None
        if self.hue is None and self.use_hue:
            # several colours: detect each colour on its own (touching objects of two colours stay apart)
            one = [d for d in raw if d["area"] <= 1.4 * self.a1[d["cam"]]] or raw
            h = np.zeros(36)
            for d in one:
                h[int(d["hue"] // 10) % 36] += d["area"]
            hs = 2 * h + np.roll(h, 1) + np.roll(h, -1)
            peaks = [i for i in range(36) if hs[i] >= hs[i - 1] and hs[i] > hs[(i + 1) % 36] and hs[i] >= 0.15 * hs.max()]
            modes = []
            for i in sorted(peaks, key=lambda i: -hs[i]):
                c = i * 10 + 5.0
                near = [d for d in one if _hue_dist(d["hue"], c) < 25]
                if near:
                    a = np.deg2rad([d["hue"] for d in near])
                    c = float(np.rad2deg(np.angle(np.exp(1j * a).sum())) % 360.0)
                if all(_hue_dist(c, m) > HUE_TOL for m in modes):
                    modes.append(c)
            self.modes = modes or None
        self._event(f"object top {self.obj_top:.3f} m; object size {', '.join(f'{c} {v * 1e4:.1f} cm^2' for c, v in self.a1.items())}; hue "
                    f"{'mixed' if self.hue is None else f'{self.hue:.0f} deg'} (saturation >= {self.sat_min:.2f}, resultant {abs(z):.2f}, {len(raw)} blobs)"
                    + (f"; colours {[round(m) for m in self.modes]}" if self.modes else ""))
        return True

    def calibrate_multi(self, obs):
        """Calibrate on the first observation that shows objects, then check the colour gate on the others: if it
        loses objects that the ungated detector finds (coloured light shifting the objects' hue), hue gating is off."""
        if self.auto:
            if not self._calibrate_auto(obs):
                return False
            if self.geometry_first:
                return True
            rest = list(obs[1:])
        else:
            rest = list(obs)
            while rest and not self.calibrate(rest.pop(0)):
                pass
        if self.a1 is None:
            return False
        if self.geometry_first:
            return True
        n0 = len(fused_objects(obs[0], self.exclude, self.a1, None, self.geo)) if obs else 0
        n_g, n_a, hues, wts = [], [], [], []
        for o in rest:
            try:
                g = len(self.detect(o))
                a = fused_objects(o, self.exclude, self.a1, None, self.geo)
            except Exception:
                continue
            if len(a) > max(2 * n0, n0 + 4):
                continue                       # clutter (bad depth or pose on this frame), not the objects
            n_g.append(g)
            n_a.append(len(a))
            hues += [d["hue"] for d in a]
            wts += [d["area"] for d in a]
        if hues:
            z = (np.exp(1j * np.deg2rad(hues)) * np.asarray(wts)).sum() / np.sum(wts)
            self.hue_word = float(np.rad2deg(np.angle(z)) % 360.0) if abs(z) > 0.6 else None
        if self.use_hue and len(n_a) >= 3 and np.median(n_g) < 0.85 * np.median(n_a):
            self._event(f"colour gate off: it keeps {np.median(n_g):.0f} of {np.median(n_a):.0f} detections per frame "
                        f"over {len(n_a)} frames (the objects' colour changes, e.g. coloured light)")
            self.use_hue, self.hue, self.modes = False, None, None
        return True

    def detect(self, o):
        """Object detections of one observation (per colour in a mixed-colour scene)."""
        if self.geometry_first:
            return geo_objects(o, self.exclude)
        if self.modes:
            return [d for m in self.modes for d in fused_objects(o, self.exclude, self.a1, m, self.geo)]
        return fused_objects(o, self.exclude, self.a1, self.hue, self.geo)

    def observe(self, o, tcp=None, held_key=None):
        """Update with one observation; returns the detections used."""
        if self.a1 is None and not self.calibrate(o):
            self.n_dets.append(0)
            return []
        dets = self.detect(o)
        if getattr(self, "watch_geo", False) and self.started and o.step % GEO_EVERY == 0 \
                and (tcp is None or tcp[2] > 0.15):
            # geometry re-check of the blob detector (light or colour changing during the episode)
            try:
                n_geo = len(geo_objects(o, self.exclude))
            except Exception:              # noqa: BLE001
                n_geo = 0
            self._geo_checks = (self._geo_checks + [n_geo - len(dets)])[-3:]
            if len(self._geo_checks) == 3 and min(self._geo_checks) >= 2:
                self._event(f"step {o.step}: the blob detector misses objects geometry sees ({self._geo_checks}): "
                            f"geometry-first from now on")
                self.geometry_first, self.watch_geo, self.use_hue, self.hue, self.modes = True, False, False, None, None
                dets = self.detect(o)
        cap = max(30, 3 * len(self.tracks) + 10)
        if len(dets) > cap:
            # clutter (bad depth or pose): keep the largest blobs, the association cost stays bounded
            dets = sorted(dets, key=lambda d: -d["area"])[:cap]
        if held_key is not None and tcp is not None:
            self.by_key[held_key].pos = np.asarray(tcp[:2], dtype=float).copy()
            dets = [d for d in dets if np.linalg.norm(d["xy"] - np.asarray(tcp[:2])) > 0.03]
        self.n_dets.append(len(dets))
        if not self.started:
            if dets:
                self.start(o.step, dets)
            return dets
        free = [t for t in self.tracks if not t.held]
        # tracks under the low gripper are hidden by the robot (its mask or the arm), not moved: they keep a small reach
        under = set()
        if tcp is not None and tcp[2] < UNDER_Z:
            under = {t.key for t in free if np.linalg.norm(t.pos - np.asarray(tcp[:2])) < UNDER_R
                     and not (t.loose_until is not None and o.step <= t.loose_until)}   # a just-released one may slide
        D = np.array([d["xy"] for d in dets]) if dets else np.zeros((0, 2))
        P = np.array([t.pred() for t in free]) if free else np.zeros((0, 2))
        matched_t, matched_d = set(), set()
        if len(D) and len(P):
            C = np.linalg.norm(P[:, None] - D[None], axis=2)
            # cost: negative log-likelihood (a long-unseen track's spread is wide), gated pairs only
            G = np.array([[min(t.gate(o.step) if self._mobile(t, o.step) else min(t.gate(o.step), self._reach(t, o.step)),
                               UNDER_REACH if t.key in under else 1.0)] for t in free])
            Cp = -np.log(np.array([[self._lik(t, C[i, j], o.step) for j in range(len(dets))]
                                   for i, t in enumerate(free)]) + 1e-300)
            Cp = np.where(C < G, Cp, 1e6)
            if self.hue is None and self.use_hue:
                # several colours: an object only takes detections of its own colour
                Hm = np.array([[t.hue is not None and d.get("hue") is not None and _hue_dist(d["hue"], t.hue) > HUE_TOL
                                for d in dets] for t in free])
                C = np.where(Hm, 1e6, C)
                Cp = np.where(Hm, 1e6, Cp)
            r, c = linear_sum_assignment(Cp)
            for i, j in zip(r, c):
                if C[i, j] < G[i, 0]:
                    if free[i].miss >= 3:
                        # another unseen track that could as well be this detection: identities merged
                        li = self._lik(free[i], C[i, j], o.step)
                        rivals = [free[k] for k in range(len(free)) if k != i and free[k].miss >= 3
                                  and C[k, j] < G[k, 0] and self._lik(free[k], C[k, j], o.step) > li / RATIO]
                        if rivals:
                            self._merge(o.step, [free[i]] + rivals, "two unseen tracks near one detection")
                    self._update(free[i], D[j], o.step)
                    matched_t.add(i)
                    matched_d.add(j)
        # unexplained detections: re-acquire an unseen track. The objects neither appear nor vanish: a detection far
        # from every track is an unseen object; with one unseen track it is that one (any distance), with several the
        # nearest takes it and the identities of those about as near are merged.
        for j in sorted(range(len(D)), key=lambda j: -dets[j]["area"]):
            if j in matched_d:
                continue
            if any(np.linalg.norm(D[j] - free[i].pos) < 0.025 for i in matched_t):
                continue                       # a second detection of a seen object (split blob, front/wrist offset)
            cand = sorted((float(np.linalg.norm(free[i].pred() - D[j])), i) for i in range(len(free))
                          if i not in matched_t and free[i].miss > 0
                          and not (self.hue is None and self.use_hue and free[i].hue is not None and dets[j].get("hue") is not None
                                   and _hue_dist(dets[j]["hue"], free[i].hue) > HUE_TOL))
            if not cand:
                continue
            far = all(np.linalg.norm(D[j] - t.pos) > FAR for t in self.tracks if not t.held)
            # a still scene: an object the robot did not touch stays where it was last seen
            cand = [(dd, k) for dd, k in cand if dd <= self._reach(free[k], o.step)
                    or (far and self._mobile(free[k], o.step) and dd <= self._reach(free[k], o.step, far=True))]
            cand = [(dd, k) for dd, k in cand if free[k].key not in under or dd <= UNDER_REACH]
            if not cand:
                continue
            lik = {k: self._lik(free[k], dd, o.step) for dd, k in cand}
            i = max(lik, key=lik.get)
            close = [k for k in lik if lik[k] > lik[i] / RATIO]
            if len(close) > 1:
                self._merge(o.step, [free[k] for k in close], "re-acquisition with several unseen tracks near")
            self._update(free[i], D[j], o.step, reacq=True)
            matched_t.add(i)
            matched_d.add(j)
        for i, t in enumerate(free):
            if i not in matched_t:
                t.pos = np.clip(t.pred(), [X_RANGE[0], -Y_MAX], [X_RANGE[1], Y_MAX])
                t.vel *= 0.8
                t.miss += 1
        if tcp is not None and tcp[2] < TOUCH_Z:
            for t in free:
                if np.linalg.norm(t.pos - np.asarray(tcp[:2])) < TOUCH_R:
                    t.touch = o.step
        moved, wander = False, 0
        for t in free:
            if len(t.hist) >= 2 and t.hist[-1][0] == o.step:
                old = [xy for s, xy in t.hist if s >= o.step - MOVE_WIN]
                d = np.linalg.norm(t.hist[-1][1] - old[0])
                if d > MOVE_EPS:
                    moved = True
                if d > WANDER_EPS and (t.touch is None or o.step - t.touch > 10) \
                        and not (t.loose_until and o.step <= t.loose_until):
                    wander += 1
        if moved:
            self.last_motion = o.step
            self.motion_steps += 1
        # the scene wanders when several objects nobody touched move (one track jumping is a detection error)
        if wander >= (2 if len(self.tracks) > 1 else 1):
            self.last_wander = o.step
        return dets

    def _lik(self, t, d, step):
        """Likelihood (2-D Gaussian density) that unseen track t is a detection at distance d of its prediction: the
        spread grows with the unseen steps while the scene moves (a released object may have slid)."""
        def n(sig):
            return float(np.exp(-0.5 * (d / sig) ** 2) / sig ** 2)
        if self._wandering(step):
            return n(SIGMA0 + self.v_typ() * min(t.miss, 120))
        s0 = SIGMA0 + 0.0002 * min(t.miss, 120)
        if self._mobile(t, step):
            # touched or just released: most likely still where it was, possibly pushed or slid away
            return 0.7 * n(s0) + 0.3 * n(max(SIGMA0 + WANDER * min(t.miss, 120), 0.04))
        return n(s0)

    def _wandering(self, step, quiet=30):
        return self.last_wander is not None and step - self.last_wander < quiet

    def _mobile(self, t, step):
        """Whether unseen object t may have moved far: the scene wanders, the gripper was close, or it was just released."""
        return (self._wandering(step) or (t.touch is not None and step - t.touch < 40)
                or (t.loose_until is not None and step <= t.loose_until))

    def _pushed(self, t, step):
        """Touched by the gripper or just released: it may have been pushed or slid far and fast."""
        return (t.touch is not None and step - t.touch < 40) or (t.loose_until is not None and step <= t.loose_until)

    def v_typ(self):
        """Typical own speed of the moving objects (m per step), measured; the demonstrations' 3.6 mm until measured."""
        mv = [v for v in self.speeds if v > 0.001]
        return float(np.clip(np.median(mv), 0.001, 0.02)) if len(mv) >= 20 else WANDER

    def v_hi(self):
        """Fast end of the objects' measured own speeds (m per step; the scene's wander speed, whatever it is)."""
        return max(0.002, float(np.percentile(self.speeds, 95))) if len(self.speeds) >= 20 else WANDER * 1.5

    def _reach(self, t, step, far=False):
        """How far from its prediction an unseen object may be found: pushed / released objects anywhere near
        (REACQ), wandering objects as far as the measured speed carries them, still objects only their spread."""
        if self._pushed(t, step):
            return np.inf if far else REACQ + 0.002 * min(t.miss, 40)
        if self._wandering(step):
            return 0.03 + 1.5 * self.v_hi() * (min(t.miss, 200) + 1)
        return max(0.03, 3 * self._sigma(t, step))

    def _sigma(self, t, step):
        if self._wandering(step):
            sig = SIGMA0 + self.v_typ() * min(t.miss, 120)
        elif self._mobile(t, step):
            sig = max(SIGMA0 + WANDER * min(t.miss, 120), 0.04)
        else:
            sig = SIGMA0 + 0.0002 * min(t.miss, 120)
        if t.loose_until is not None and step <= t.loose_until:
            sig = max(sig, 0.04)
        return sig

    def _update(self, t, xy, step, reacq=False):
        if reacq and t.miss > 0 and (t.miss > 1 or np.linalg.norm(xy - t.pred()) > 0.03):
            self._event(f"step {step}: object {t.key} re-acquired after {t.miss} unseen steps, "
                        f"{np.linalg.norm(xy - t.pred()):.3f} m from its prediction")
            t.vel = np.zeros(2)
        if reacq and t.miss > 0:
            t.vel = np.zeros(2)
        else:
            v = (xy - t.pos) / max(1, t.miss + 1)
            t.vel = 0.5 * t.vel + 0.5 * v
            if t.miss == 0 and t.last_seen == step - 1 and not self._pushed(t, step):
                self.speeds.append(float(np.linalg.norm(xy - t.pos)))
                if len(self.speeds) > 400:
                    self.speeds.pop(0)
        t.pos = np.asarray(xy, dtype=float).copy()
        t.miss = 0
        t.seen += 1
        t.last_seen = step
        t.hist.append((step, t.pos.copy()))
        if len(t.hist) > MOVE_WIN + 1:
            t.hist.pop(0)

    def _merge(self, step, tracks, why):
        u = set().union(*[t.ident for t in tracks])
        if all(t.ident == u for t in tracks):
            return
        for t in tracks:
            t.ident = set(u)
        self.merges.append((step, sorted(map(str, u))))
        self._event(f"step {step}: identities merged {sorted(map(str, u))} ({why})")

    # ------------------------------------------------------------------ record
    def summary(self) -> dict:
        return {"started": self.started, "start_step": self.start_step, "last_motion": self.last_motion,
                "motion_steps": self.motion_steps, "merges": self.merges[-20:], "n_merges": len(self.merges),
                "tracks": {str(t.key): {"xy": np.round(t.pos, 3).tolist(), "miss": t.miss, "seen": t.seen,
                                        "ident": sorted(map(str, t.ident))} for t in self.tracks}}

    def snapshot(self) -> dict:
        return {str(t.key): [round(float(t.pos[0]), 3), round(float(t.pos[1]), 3), t.miss] for t in self.tracks}


def top_yaw(o, xy, hue=None, r=0.03, sat_min=SAT_MIN, z_hi=Z_BAND[1]):
    """Edge direction of the object at xy, from the wrist camera's view of its upper part: the angle (degrees, modulo
    90) of the smallest enclosing rectangle of its upper pixels, or None if the wrist camera does not see it."""
    if getattr(o, "wrist_depth", None) is None or getattr(o, "wrist_extrinsic", None) is None:
        return None
    K = getattr(o, "wrist_K", None)
    w = backproject(o.wrist_depth, np.asarray(o.wrist_extrinsic, dtype=float), K_DEFAULT if K is None else np.asarray(K, float))
    z = w[..., 2]
    hsv = np.asarray(Image.fromarray(np.asarray(o.wrist, dtype=np.uint8)).convert("HSV")).astype(float)
    ok = np.isfinite(z) & (z > Z_BAND[0]) & (z < z_hi) & (hsv[..., 1] / 255.0 > sat_min) \
        & (np.linalg.norm(w[..., :2] - np.asarray(xy)[None, None], axis=-1) < r)
    if hue is not None:
        ok &= _hue_dist(hsv[..., 0] * 360.0 / 255.0, hue) < HUE_TOL
    if ok.sum() < 30:
        return None
    top = np.percentile(z[ok], 95)
    p = w[ok & (z > top - UPPER)][:, :2]
    if len(p) < 20:
        return None
    p = p - p.mean(0)
    best, ang = None, None
    for a in np.arange(0.0, 90.0, 3.0):
        c, s = np.cos(np.deg2rad(a)), np.sin(np.deg2rad(a))
        q = p @ np.array([[c, -s], [s, c]])
        area = np.ptp(np.percentile(q[:, 0], [3, 97])) * np.ptp(np.percentile(q[:, 1], [3, 97]))
        if best is None or area < best:
            best, ang = area, a
    return float(ang)
