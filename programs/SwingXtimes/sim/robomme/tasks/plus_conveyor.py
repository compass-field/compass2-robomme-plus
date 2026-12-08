"""Coloured cubes on a moving board (conveyor), from the front and wrist RGB-D cameras (RoboMME-Plus, shared module).

Written for RoboMME-Plus BinFill (tasks/binfill_plus.py); the module knows nothing about bins or counts.

What the released Plus demonstrations show (work/ana/, no simulator start):
  - easy: cubes stand still on the table (the original BinFill: some appear during the episode); dim light;
  - medium / hard: a large grey slatted board (top z ~0.017, ~0.30 x 0.66 m) in front of the robot is empty at step 0;
    cubes arrive at its -y end and the whole board carries every cube at one constant velocity (+y, 2.4 mm/step medium,
    3.2 mm/step hard; spread < 0.1 mm/step) until they leave at the +y end ~190-250 steps later; ~15 cubes on the board
    at a time, most of them of distractor colours (orange, yellow, cyan, magenta), the requested colours arrive every
    ~100-150 steps;
  - cube tops at z 0.042 (table) and 0.056-0.057 (board); 4 cm cubes, random yaw.

Detection (no model call): pixels of a saturated colour class (hue bins below) at z 0.015-0.08 m, connected components
per class (touching cubes of different colours separate); a component's top (95th percentile of z) must lie in
TOP_BAND (a lifted cube or the gripper is higher, the bin hole and the table lower); its position is the mean of the
pixels within UPPER of the top; a component whose upper area holds several cubes is split by k-means. Wrist detections
replace front detections of the same class within MERGE_DIST; wrist components cut by the image border are left to the
front camera.

Tracking: one track per cube and class; the common board velocity is estimated from the matched tracks (median of the
per-track displacements, smoothed); prediction p + v * dt; global assignment (Hungarian) per class with a gate that grows
while a track is unseen; unseen tracks coast with the board; a track predicted beyond the board's downstream edge, or
unseen for long, is dropped. A held cube follows the TCP and is not matched.
"""
from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from perception import K_DEFAULT, backproject

# colour classes: (name, hue ranges in degrees). Measured on the demonstrations' cube tops (front and wrist, light_dim
# included): red ~0/355, orange ~42, yellow ~55-59, green ~113-121, cyan ~179, blue ~239, magenta ~299-310.
CLASSES = (("red", ((0, 18), (335, 361))), ("orange", ((18, 49),)), ("yellow", ((49, 75),)), ("green", ((75, 155),)),
           ("cyan", ((155, 205),)), ("blue", ((205, 270),)), ("magenta", ((270, 335),)))
NAMES = tuple(c for c, _ in CLASSES)
Z_BAND = (0.015, 0.085)
TOP_BAND = (0.030, 0.072)   # m; cube tops 0.042 (table), 0.057 (board); a held / lifted cube is higher
UPPER = 0.012
SAT_MIN = 0.40
VAL_MIN = 0.12              # the easy level's dim light
CELL = 0.005
A1 = 0.0014                 # m^2; upper area of one cube top in 5 mm cells (4 x 4 cm ~ 0.0016; partial views smaller)
MIN_AREA = 0.0003
X_RANGE = (-0.45, 0.35)
Y_MAX = 0.45
MERGE_DIST = 0.03
BORDER = 2
CUT_NEAR = 0.05             # m; border-cut wrist blobs are used this close to the TCP (xy)
GATE = 0.025
GATE_GROW = 0.003
GATE_MAX = 0.08
DROP_UNSEEN = 150           # steps; an unseen track is dropped (it may be hidden under the arm for a while)
V_ALPHA = 0.2               # smoothing of the board velocity
V_MIN_TRACKS = 1


def colour_class(h):
    for name, ranges in CLASSES:
        for a, b in ranges:
            if a <= h < b:
                return name
    return "red"


def _class_map(hdeg):
    out = np.full(hdeg.shape, -1, dtype=int)
    for i, (_, ranges) in enumerate(CLASSES):
        for a, b in ranges:
            out[(hdeg >= a) & (hdeg < b)] = i
    return out


def cube_blobs(rgb, depth_mm, E, K=None, exclude=(), cam="front", a1=A1, keep_cut=False):
    """Cube detections of one RGB-D frame.

    Args:
        rgb, depth_mm: Image and depth (millimetres).
        E: World-to-camera extrinsic (3x4).
        K: Intrinsics (default: the RoboMME 256x256 pinhole).
        exclude: (xy, radius) discs whose pixels are ignored (bin, button).
        cam: "front" or "wrist" (wrist blobs cut by the image border are dropped unless keep_cut).
        keep_cut: Keep border-cut wrist blobs, marked "cut" (their centre is biased by up to ~1 cm).
        a1: Upper area of one cube (m^2); a blob holding several is split by k-means.

    Returns:
        dicts: xy (world), top (m), colour (class name), hue (deg), area (m^2 per cube), n (cubes in the blob), cam.
    """
    if rgb is None or depth_mm is None or E is None:
        return []
    w = backproject(depth_mm, np.asarray(E, dtype=float), K_DEFAULT if K is None else np.asarray(K, dtype=float))
    z = w[..., 2]
    hsv = np.asarray(Image.fromarray(np.asarray(rgb, dtype=np.uint8)).convert("HSV")).astype(float)
    sat, val, hdeg = hsv[..., 1] / 255.0, hsv[..., 2] / 255.0, hsv[..., 0] * 360.0 / 255.0
    with np.errstate(invalid="ignore"):
        ok = np.isfinite(z) & (z > Z_BAND[0]) & (z < Z_BAND[1]) & (w[..., 0] > X_RANGE[0]) & (w[..., 0] < X_RANGE[1]) & \
            (np.abs(w[..., 1]) < Y_MAX) & (sat > SAT_MIN) & (val > VAL_MIN)
    for xy, r in exclude:
        ok &= ~(np.linalg.norm(np.nan_to_num(w[..., :2], nan=9.0) - np.asarray(xy)[None, None, :2], axis=-1) < r)
    cls = _class_map(hdeg)
    out = []
    H, W = ok.shape
    for ci, (name, _) in enumerate(CLASSES):
        m_all = ok & (cls == ci)
        if m_all.sum() < 5:
            continue
        lab, n = ndimage.label(m_all, structure=np.ones((3, 3)))
        for i, sl in enumerate(ndimage.find_objects(lab), start=1):
            if sl is None:
                continue
            m = lab[sl] == i
            if m.sum() < 5:
                continue
            cut = cam == "wrist" and (sl[0].start < BORDER or sl[1].start < BORDER or sl[0].stop > H - BORDER
                                      or sl[1].stop > W - BORDER)
            if cut and not keep_cut:
                continue
            p = w[sl][m]
            top = float(np.percentile(p[:, 2], 95))
            if top < TOP_BAND[0] or top > TOP_BAND[1]:
                continue
            q = p[p[:, 2] > top - UPPER][:, :2]
            cells = np.unique(np.floor(q / CELL).astype(int), axis=0)
            area = len(cells) * CELL ** 2
            if area < MIN_AREA:
                continue
            hb = np.deg2rad(hdeg[sl][m])
            hmean = float(np.rad2deg(np.arctan2(np.sin(hb).mean(), np.cos(hb).mean())) % 360.0)
            k = 1 if a1 is None else max(1, int(area / a1 + 0.35))
            if k == 1 or len(q) < 4 * k:
                out.append({"xy": q.mean(0), "top": top, "colour": name, "hue": hmean, "area": area, "n": 1, "cam": cam,
                            "cut": cut})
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
                out.append({"xy": c[j], "top": top, "colour": name, "hue": hmean, "area": area / k, "n": k, "cam": cam,
                            "cut": cut})
    return out


def fused_cubes(o, exclude=()):
    """Front and wrist cube detections of one observation, merged (wrist preferred). A wrist blob cut by the image
    border is kept only within CUT_NEAR of the TCP in xy: a cube under a low gripper fills the wrist image (offline
    check on original RoboMME with a moving cube: centre error <= 1 cm down to the grasp height, while the arm can hide
    it from the front camera)."""
    wrist = []
    if getattr(o, "wrist_depth", None) is not None and getattr(o, "wrist_extrinsic", None) is not None:
        wrist = cube_blobs(getattr(o, "wrist", None), o.wrist_depth, o.wrist_extrinsic, getattr(o, "wrist_K", None),
                           exclude=exclude, cam="wrist", keep_cut=True)
        tcp = np.asarray(getattr(o, "p", np.full(3, 9.0)), dtype=float)
        wrist = [d for d in wrist if not d["cut"] or np.linalg.norm(d["xy"] - tcp[:2]) < CUT_NEAR]
    front = cube_blobs(getattr(o, "rgb", None), o.depth, o.extrinsic, None, exclude=exclude, cam="front")
    out = list(wrist)
    for d in front:
        if all(w["colour"] != d["colour"] or np.linalg.norm(d["xy"] - w["xy"]) > MERGE_DIST for w in wrist):
            out.append(d)
    return out


class Track:
    def __init__(self, key, colour, xy, top, step):
        self.key = key
        self.colour = colour
        self.pos = np.asarray(xy, dtype=float).copy()
        self.top = float(top)
        self.first = step
        self.last_seen = step
        self.seen = 1
        self.held = False
        self.gone = False
        self.last_xy = self.pos.copy()


class ConveyorTracker:
    """Tracks coloured cubes that ride a common moving board (or stand still), see the module docstring.

    Args:
        exclude: (xy, radius) discs ignored by the detector (bin, button).
        board: Optional ((x0, x1), (y0, y1)) extent of the board; a track predicted beyond its downstream edge is gone.
        log: Optional callable for event lines.
    """

    def __init__(self, exclude=(), board=None, log=None):
        self.exclude = list(exclude)
        self.board = board
        self.log = log or (lambda m: None)
        self.tracks = []
        self.by_key = {}
        self.v = np.zeros(2)
        self.v_n = 0                 # updates of the velocity estimate
        self.step = None
        self._next = 0
        self.events = []
        self.n_dets = []

    # ------------------------------------------------------------------ queries
    def live(self, colour=None):
        return [t for t in self.tracks if not t.gone and (colour is None or t.colour == colour)]

    def pos(self, key, step=None):
        """Predicted position of a track now (or at `step`)."""
        t = self.by_key[key]
        if t.held:
            return t.pos.copy()
        s = self.step if step is None else step
        return t.pos + self.v * (s - self.step if self.step is not None else 0)

    def unseen(self, key):
        t = self.by_key[key]
        return 0 if self.step is None else self.step - t.last_seen

    def speed(self):
        return float(np.linalg.norm(self.v))

    def moving(self):
        return self.speed() > 0.0008

    def time_left(self, key, margin=0.0):
        """Steps until the cube reaches the board's downstream edge (inf when the board is still or unknown)."""
        if self.board is None or not self.moving():
            return np.inf
        p = self.pos(key)
        (x0, x1), (y0, y1) = self.board
        out = np.inf
        for i, (lo, hi) in enumerate(((x0, x1), (y0, y1))):
            vi = self.v[i]
            if abs(vi) < 1e-5:
                continue
            edge = hi - margin if vi > 0 else lo + margin
            out = min(out, (edge - p[i]) / vi)
        return out

    def snapshot(self):
        return {str(t.key): [round(float(t.pos[0]), 3), round(float(t.pos[1]), 3), t.colour, int(self.unseen(t.key))]
                for t in self.live()}

    def summary(self):
        return {"tracks": len(self.tracks), "live": len(self.live()), "v": np.round(self.v, 5).tolist(),
                "dets_median": float(np.median(self.n_dets)) if self.n_dets else 0}

    def set_held(self, key, held, xy=None):
        t = self.by_key[key]
        t.held = held
        if xy is not None:
            t.pos = np.asarray(xy, dtype=float)[:2].copy()
        if not held:
            t.last_seen = self.step if self.step is not None else t.last_seen

    def remove(self, key, why=""):
        t = self.by_key.get(key)
        if t is not None and not t.gone:
            t.gone = True
            self.events.append(f"track {key} ({t.colour}) removed{': ' + why if why else ''}")

    # ------------------------------------------------------------------ update
    def observe(self, o, tcp=None, held_key=None):
        """Update with one observation (call once per control step)."""
        step = int(o.step)
        dt = 0 if self.step is None else step - self.step
        # advance every free track with the board
        for t in self.tracks:
            if t.gone:
                continue
            if t.held:
                if tcp is not None:
                    t.pos = np.asarray(tcp, dtype=float)[:2].copy()
                continue
            t.pos = t.pos + self.v * dt
        self.step = step
        dets = fused_cubes(o, exclude=self.exclude)
        if tcp is not None and held_key is not None:
            dets = [d for d in dets if np.linalg.norm(d["xy"] - np.asarray(tcp)[:2]) > 0.03 or d["top"] < 0.03]
        self.n_dets.append(len(dets))
        disp = []
        used = set()
        for colour in NAMES:
            T = [t for t in self.tracks if not t.gone and not t.held and t.colour == colour]
            D = [i for i, d in enumerate(dets) if d["colour"] == colour]
            if not T or not D:
                continue
            C = np.full((len(T), len(D)), 1e3)
            for a, t in enumerate(T):
                g = min(GATE + GATE_GROW * (step - t.last_seen), GATE_MAX)
                for b, i in enumerate(D):
                    d = float(np.linalg.norm(dets[i]["xy"] - t.pos))
                    if d < g:
                        C[a, b] = d
            ra, rb = linear_sum_assignment(C)
            for a, b in zip(ra, rb):
                if C[a, b] >= 1e3:
                    continue
                t, i = T[a], D[b]
                d = dets[i]
                if t.last_seen == step - dt and dt > 0 and t.seen >= 2:
                    disp.append((d["xy"] - t.last_xy) / max(dt, 1))
                t.pos = np.asarray(d["xy"], dtype=float).copy()
                t.last_xy = t.pos.copy()
                t.top = d["top"]
                t.last_seen = step
                t.seen += 1
                used.add(i)
        # board velocity from the tracks matched in consecutive steps
        if len(disp) >= V_MIN_TRACKS:
            vm = np.median(np.array(disp), axis=0)
            self.v = vm if self.v_n == 0 else (1 - V_ALPHA) * self.v + V_ALPHA * vm
            self.v_n += 1
        # new tracks
        for i, d in enumerate(dets):
            if i in used:
                continue
            if any(t.colour == d["colour"] and not t.gone and np.linalg.norm(t.pos - d["xy"]) < 0.035 for t in self.tracks
                   if not t.held):
                continue
            t = Track(self._next, d["colour"], d["xy"], d["top"], step)
            self._next += 1
            self.tracks.append(t)
            self.by_key[t.key] = t
        # drop tracks that left the board or were unseen too long
        for t in self.tracks:
            if t.gone or t.held:
                continue
            if step - t.last_seen > DROP_UNSEEN:
                self.remove(t.key, f"unseen {step - t.last_seen} steps")
            elif self.board is not None and self.moving() and np.isfinite(self.time_left(t.key)) and \
                    self.time_left(t.key) < -3:
                self.remove(t.key, "left the board")
        return dets
