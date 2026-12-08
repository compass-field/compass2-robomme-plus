"""Tracking look-alike moving cubes and remembering a brief highlight under some of them, from the front and wrist
RGB-D cameras (RoboMME-Plus, shared module).

Written for RoboMME-Plus PickHighlight; usable by any task in which many similar cubes stand on the table, some of
them are marked only for a moment (a white disk under each), and the cubes are rearranged afterwards, so that the
marked ones must be followed by position.

What the released PickHighlight Plus demonstrations show (work/ana/demo_*.py, front + wrist RGB-D, no simulator
start):
  - 10 / 14 / 18 cubes (4 cm, top face at z 0.040-0.041 m; its pixels in the 0.030-0.050 m band cover 0.0013-0.0020
    m^2 in 5 mm cells, both cameras), in similar colours; the button cap stands at 0.034 m;
  - white disks (radius ~5 cm, top at z ~0.012 m) appear under 5 / 6 / 6 cubes at execution step 10 and are gone
    at step 55 / 49 / 34 (easy / medium / hard), all at once; the front camera sees them unoccluded (768-1417
    disk pixels), the wrist camera at the start pose too;
  - from just after the highlight, the cubes move in bursts: every ~140 / 100 / 80 steps, for ~34 steps, 1-8 cubes
    slide 3-20 cm (up to ~5 mm/step); a cube within ~8 cm (xy) of a low gripper never moved, only cubes far from it.

Detection (no model call): cube top faces through tasks.plus_containers.top_faces with the cube band; the button
disc is excluded; each detection carries the chromaticity of its top face, and a track never takes a detection of a
clearly different hue (HUE_GATE), so that cubes that moved while hidden by the arm are re-acquired by colour where
the colours allow it. Tracking: tasks.plus_containers.ContainerTracker (constant-velocity prediction, Hungarian
assignment with a growing gate, re-acquisition, explicit identity merges), started on the cubes seen at the reset.
Highlight: for every tracked cube, sample points on three rings (2.6-3.8 cm) around its centre at the disk height
are projected into each camera; a point counts when the camera sees the table there (not hidden by a cube or the
arm) and was not already white at the first frame of a camera that has not moved since (it is then unknown);
it is white when the pixel is white and flat. A cube
is highlighted on a frame when its visible ring is mostly white in EVERY direction (a neighbour of a highlighted
cube sees white only on the side facing it; a cube between two highlighted ones sees none across the line).
"""
from __future__ import annotations

import json
import os

import numpy as np
from scipy import ndimage

from perception import K_DEFAULT, backproject, project
from tasks.plus_containers import ContainerTracker, fused_detections

BAND = (0.030, 0.050)       # m; cube top-face pixel heights (top 0.040-0.041 m)
TOP_AREA = 0.0017           # m^2; one cube top in 5 mm cells (demonstrations 0.0013-0.0020)
MIN_AREA = 0.0005
CUBE_TOP = 0.040
BUTTON_EXCLUDE = 0.045      # m; detections this close to the button centre are the button (cap top 0.034 m)

DISK_Z = (0.003, 0.024)     # m; heights of disk pixels (top ~0.012 m)
WHITE_SAT, WHITE_VAL = 0.16, 0.78
RINGS = (0.026, 0.032, 0.038)
SECTORS = 8
PER_SECTOR = 3
SEE_TOL = 0.015             # m; a sample point is visible when the camera ray to it ends on a flat surface (table or
                            # disk, below DISK_Z[1]) within this distance (xy) of it, not on a cube or the arm
SECTOR_WHITE = 0.5          # white share of a visible sector
SECTORS_SEEN = 5            # visible sectors needed for a verdict
ALL_WHITE = 0.7             # white share of all visible points

COL_WIN = 2                 # px; half window of the top-face colour sample (front; wrist 3x)
COL_MIN_PX = 4
COL_Z = (0.036, 0.046)      # m; heights of top-face pixels only (side faces, shaded differently, start below 0.040)
HUE_GATE = 12.0             # degrees of hue beyond which a detection is not the track's cube (the hue, unlike the
                            # chromaticity, keeps under shading and the blur of an oblique or low wrist view). Plus
                            # demos: a cube's own samples within 2.7 deg (both cameras), look-alike shades of one
                            # family within 6 deg, distinct shades 22-45 deg apart
HUE_MIN_SAT = 0.03          # chromaticity distance from grey below which the hue is not used
HUE_WEIGHT = 0.0005         # m per degree of hue difference within the gate (a tie-break)


def cube_faces_kw(button_xy=None):
    """Keyword arguments of plus_containers.fused_detections for 4 cm cubes (the button disc excluded)."""
    ex = [] if button_xy is None else [(np.asarray(button_xy, dtype=float)[:2], BUTTON_EXCLUDE)]
    return {"band": BAND, "top_area": TOP_AREA, "min_area": MIN_AREA, "wrist_exclude": list(ex), "_front_exclude": ex}


def _chroma(rgb_pixels):
    """Chromaticity (r, g, b) / (r + g + b) of the median of some pixels, or None if they are too few or too dark."""
    if len(rgb_pixels) < COL_MIN_PX:
        return None
    m = np.median(rgb_pixels.reshape(-1, 3).astype(float), axis=0)
    if m.sum() < 60:
        return None
    return m / m.sum()


_E1 = np.array([1.0, -1.0, 0.0]) / np.sqrt(2.0)
_E2 = np.array([1.0, 1.0, -2.0]) / np.sqrt(6.0)


def hue_sat(c):
    """(hue in degrees, saturation) of a chromaticity: its direction and distance from grey (1/3, 1/3, 1/3) in the
    chromaticity plane. Shading and mixing with grey or white change the saturation, not the hue."""
    v = np.asarray(c, dtype=float) - 1.0 / 3.0
    return float(np.degrees(np.arctan2(v @ _E2, v @ _E1))), float(np.linalg.norm(v))


def hue_diff(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


def add_colours(o, dets):
    """Add 'col' (top-face chromaticity, or None) to every detection, sampled in the camera it came from: the
    pixels within COL_WIN of the projected top-face centre whose back-projected height is in the cube band."""
    cams = {}
    for d in dets:
        cam = d.get("cam", "front")
        if cam not in cams:
            if cam == "wrist":
                rgb, dep, ext, K = (getattr(o, "wrist", None), getattr(o, "wrist_depth", None),
                                    getattr(o, "wrist_extrinsic", None), getattr(o, "wrist_K", None))
            else:
                rgb, dep, ext, K = getattr(o, "rgb", None), getattr(o, "depth", None), getattr(o, "extrinsic", None), None
            K = K_DEFAULT if K is None else np.asarray(K, dtype=float)
            if rgb is None or dep is None or ext is None:
                cams[cam] = None
            else:
                ext = np.asarray(ext, dtype=float)
                cams[cam] = (rgb, backproject(dep, ext, K), ext, K)
        c = cams[cam]
        d["col"] = None
        if c is None:
            continue
        rgb, world, ext, K = c
        u, v = np.round(project(np.array([d["xy"][0], d["xy"][1], CUBE_TOP]), ext, K)).astype(int)
        h, w = rgb.shape[:2]
        r = COL_WIN if cam == "front" else 3 * COL_WIN
        u0, u1, v0, v1 = max(0, u - r), min(w, u + r + 1), max(0, v - r), min(h, v + r + 1)
        if u0 >= u1 or v0 >= v1:
            continue
        z = world[v0:v1, u0:u1, 2]
        xy = world[v0:v1, u0:u1, :2]
        m = (z > COL_Z[0]) & (z < COL_Z[1]) & (np.linalg.norm(xy - np.asarray(d["xy"])[None, None], axis=-1) < 0.015)
        d["col"] = _chroma(rgb[v0:v1, u0:u1][m])
    return dets


def cube_detections(o, button_xy=None, tcp=None, held=False, colours=False):
    """Front + wrist cube top faces of one observation (wrist preferred within 2.5 cm), button excluded; with
    `colours`, each carries its top-face chromaticity ('col')."""
    kw = cube_faces_kw(button_xy)
    occ = kw.pop("_front_exclude")
    dets = fused_detections(o, occ, tcp=tcp, held=held, **kw)
    return add_colours(o, dets) if colours else dets


class CubeTracker(ContainerTracker):
    """ContainerTracker for 4 cm cubes (see the module docstring). Keys are ints 1..n (row order at the start)."""

    def __init__(self, cubes: dict, button_xy=None, log=None, colours=True):
        super().__init__(cubes, occluders=(), log=log)
        self.button_xy = None if button_xy is None else np.asarray(button_xy, dtype=float)[:2]
        self.colours = colours
        self.col = {}            # (key, camera) -> running top-face chromaticity
        self.col_n = {}

    def detect(self, o, tcp=None, held=False):
        dets = cube_detections(o, self.button_xy, tcp=tcp, held=held, colours=self.colours)
        rec_dir = os.environ.get("PH_RECORD_OBS")
        if rec_dir:                                 # observations for offline tracker tests (no ground truth here)
            np.savez_compressed(os.path.join(rec_dir, f"obs_{o.step:05d}.npz"), rgb=o.rgb, depth=o.depth,
                                extrinsic=np.asarray(o.extrinsic), wrist=o.wrist, wrist_depth=o.wrist_depth,
                                wrist_extrinsic=np.asarray(o.wrist_extrinsic), p=np.asarray(o.p),
                                tcp=np.asarray(tcp if tcp is not None else o.p), held=held,
                                held_keys=np.array([str(t.key) for t in self.tracks if t.held]))
        dbg = os.environ.get("PH_DEBUG_DETS")
        if dbg:
            a, b = (int(x) for x in os.environ.get("PH_DEBUG_RANGE", "0-100000").split("-"))
            if a <= o.step <= b:
                with open(dbg, "a") as f:
                    f.write(json.dumps({"step": o.step, "tcp": np.round(tcp, 3).tolist() if tcp is not None else None,
                                        "dets": [{"xy": np.round(d["xy"], 3).tolist(), "cam": d.get("cam"),
                                                  "area": round(float(d["area"]), 5), "n": d.get("n")} for d in dets],
                                        "tracks": {str(t.key): np.round(t.pos, 3).tolist() + [t.miss] for t in self.tracks}})
                            + "\n")
        return dets

    # dense look-alike cubes: a detection unexplained by the assignment goes first to a track that was matched until
    # now or a few steps ago, and only within a short distance
    RECENT_MISS = (0, 5)
    RECENT_R = 0.06

    # appearance: a detection whose colour is clearly not the track's cannot be that cube (look-alike colours
    # stay compatible, and a track or detection without a colour is never excluded). One model per camera: the two
    # cameras render the same top face slightly differently (original RoboMME: up to 0.05 in chromaticity)
    def col_dist(self, t, det):
        """Hue difference (degrees) between det and the track's model of the same camera, or None when either is
        unknown or too grey for a hue."""
        k = (t.key, det.get("cam"))
        c, dc = self.col.get(k), det.get("col")
        if c is None or dc is None or self.col_n.get(k, 0) < 3:
            return None
        (h1, s1), (h2, s2) = hue_sat(c), hue_sat(dc)
        if min(s1, s2) < HUE_MIN_SAT:
            return None
        return hue_diff(h1, h2)

    def lookalike(self, k1, k2) -> bool:
        """Whether two tracked cubes may have the same shade (hue within HUE_GATE in a camera that has a model of
        both; unknown counts as alike)."""
        for cam in ("front", "wrist"):
            a, b = self.col.get((k1, cam)), self.col.get((k2, cam))
            if a is None or b is None or self.col_n.get((k1, cam), 0) < 3 or self.col_n.get((k2, cam), 0) < 3:
                continue
            (h1, s1), (h2, s2) = hue_sat(a), hue_sat(b)
            if min(s1, s2) < HUE_MIN_SAT:
                continue
            return hue_diff(h1, h2) <= HUE_GATE
        return True

    def _pen(self, t, det):
        d = self.col_dist(t, det)
        if d is None:
            return 0.0
        return 1.0 if d > HUE_GATE else HUE_WEIGHT * d

    def _merge_ok(self, t, other, det):
        d = self.col_dist(other, det)
        return d is None or d <= HUE_GATE

    def _seen_det(self, t, det):
        dc = det.get("col")
        if dc is None:
            return
        k = (t.key, det.get("cam"))
        c = self.col.get(k)
        n = self.col_n.get(k, 0)
        if c is None:
            self.col[k], self.col_n[k] = np.asarray(dc, dtype=float), 1
        elif n < 3 or (lambda d: d is None or d <= HUE_GATE)(self.col_dist(t, det)):
            a = 1.0 / min(n + 1, 20)
            self.col[k], self.col_n[k] = (1 - a) * c + a * np.asarray(dc), n + 1

    def nearest(self, xy, skip_held=True):
        """(key, distance) of the tracked cube nearest to xy."""
        best = None
        for t in self.tracks:
            if skip_held and t.held:
                continue
            d = float(np.linalg.norm(t.pos - np.asarray(xy)[:2]))
            if best is None or d < best[1]:
                best = (t.key, d)
        return best

    @classmethod
    def from_observation(cls, o, button_xy=None, log=None, colours=True):
        """Start on the cubes of one observation (normally the reset frame)."""
        dets = cube_detections(o, button_xy, colours=colours)
        dets.sort(key=lambda d: (round(float(d["xy"][0]), 2), float(d["xy"][1])))
        tr = cls({k + 1: d["xy"] for k, d in enumerate(dets)}, button_xy=button_xy, log=log, colours=colours)
        tr.start_now(o.step, dets, radius=0.02)
        return tr


class _Cam:
    def __init__(self, ext, white):
        self.ext = np.asarray(ext, dtype=float)
        self.white = white


class HighlightMemory:
    """Per-cube highlight votes over the frames in which disks are shown (see the module docstring).

    Args:
        exclude: (xy, radius) discs never holding a disk (the button).
        log: Optional callable for event lines.
    """

    def __init__(self, exclude=(), log=None):
        self.exclude = [(np.asarray(xy, dtype=float)[:2], float(r)) for xy, r in exclude]
        self.log = log
        self.base = {}                # cam -> _Cam of its first frame
        self.subtract = {}            # cam -> whether the first frame's white pixels are subtracted
        self.hits = {}                # key -> {cam: frames with a full ring}
        self.looks = {}               # key -> {cam: frames with a verdict}
        self.frac = {}                # key -> last white share per cam
        self.hit_steps = {}           # key -> steps on which either camera saw a full white ring
        self.judged_steps = {}        # key -> steps on which either camera could judge the ring
        self.active = []              # steps with at least one highlighted cube
        self.first = self.last = None
        self.events = []
        self.store = {}               # step -> cam -> (rgb, ext, K) of a few highlight frames (binding images)

    def _event(self, msg):
        self.events.append(msg)
        if self.log:
            self.log(f"  highlight: {msg}")

    @staticmethod
    def _white(rgb, world):
        rgb = np.asarray(rgb, dtype=float)
        mx, mn = rgb.max(-1), rgb.min(-1)
        sat = (mx - mn) / np.maximum(mx, 1.0)
        z = world[..., 2]
        return np.isfinite(z) & (z > DISK_Z[0]) & (z < DISK_Z[1]) & (sat < WHITE_SAT) & (mx > WHITE_VAL * 255)

    def _ring_points(self):
        if not hasattr(self, "_rp"):
            ang = (np.arange(SECTORS * PER_SECTOR) + 0.5) * 2 * np.pi / (SECTORS * PER_SECTOR)
            pts, sec = [], []
            for r in RINGS:
                pts.append(np.stack([r * np.cos(ang), r * np.sin(ang)], 1))
                sec.append(np.arange(SECTORS * PER_SECTOR) // PER_SECTOR)
            self._rp = (np.concatenate(pts), np.concatenate(sec))
        return self._rp

    def ring(self, xy, world, white, ext, K, unknown=None):
        """(white share, visible sectors, min sector share) of the ring around a cube at xy in one camera. Pixels in
        `unknown` (white at the first frame of a camera that has not moved, excluded discs) count as not visible."""
        off, sec = self._ring_points()
        P = np.concatenate([np.asarray(xy)[None, :2] + off, np.full((len(off), 1), 0.012)], 1)
        uv = np.round(project(P, ext, K)).astype(int)
        H, W = white.shape
        ok = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        vis = np.zeros(len(P), bool)
        wh = np.zeros(len(P), bool)
        idx = np.nonzero(ok)[0]
        if len(idx):
            wp = world[uv[idx, 1], uv[idx, 0]]
            near = np.isfinite(wp[:, 2]) & (wp[:, 2] < DISK_Z[1]) & \
                (np.linalg.norm(wp[:, :2] - P[idx, :2], axis=1) < SEE_TOL)
            if unknown is not None:
                near &= ~unknown[uv[idx, 1], uv[idx, 0]]
            vis[idx] = near
            wh[idx] = near & white[uv[idx, 1], uv[idx, 0]]
        n_vis = int(vis.sum())
        if n_vis == 0:
            return 0.0, 0, 0.0
        shares = []
        for s in range(SECTORS):
            m = vis & (sec == s)
            if m.sum() >= 2:
                shares.append(float(wh[m].sum()) / float(m.sum()))
        return float(wh.sum()) / n_vis, len(shares), (min(shares) if shares else 0.0)

    def observe(self, o, cubes: dict, keep=False):
        """Update with one observation. cubes: {key: xy} of the tracked cubes now. Returns the keys highlighted on
        this frame (by either camera)."""
        now = set()
        for cam, rgb, depth, ext, K in (("front", o.rgb, o.depth, o.extrinsic, None),
                                        ("wrist", getattr(o, "wrist", None), getattr(o, "wrist_depth", None),
                                         getattr(o, "wrist_extrinsic", None), getattr(o, "wrist_K", None))):
            if rgb is None or depth is None or ext is None:
                continue
            ext = np.asarray(ext, dtype=float)
            K = K_DEFAULT if K is None else np.asarray(K, dtype=float)
            world = backproject(depth, ext, K)
            white = self._white(rgb, world)
            unknown = np.zeros_like(white)
            for c, r in self.exclude:
                unknown |= np.linalg.norm(world[..., :2] - c[None, None], axis=-1) <= r
            if cam not in self.base:
                self.base[cam] = _Cam(ext, ndimage.binary_dilation(white, iterations=1))
                # white flat pixels at the first frame are subtracted later, unless they already look like disks
                # under some (not all) cubes, i.e. a highlight shown from the first frame
                full = [k for k, xy in cubes.items()
                        if (lambda r: r[1] >= SECTORS_SEEN and r[2] >= SECTOR_WHITE and r[0] >= ALL_WHITE)(
                            self.ring(xy, world, white, ext, K, unknown))]
                self.subtract[cam] = not (0 < len(full) < 0.8 * max(len(cubes), 1))
                self._event(f"step {o.step} {cam}: {int(white.sum())} white flat pixels at the first frame, cubes "
                            f"with a full white ring {full}: {'subtracted' if self.subtract[cam] else 'kept'} later")
            b = self.base[cam]
            if self.subtract.get(cam) and np.abs(b.ext - ext).max() < 1e-3:
                unknown = unknown | b.white
            for k, xy in cubes.items():
                share, n_sec, smin = self.ring(xy, world, white, ext, K, unknown)
                h = self.hits.setdefault(k, {})
                lk = self.looks.setdefault(k, {})
                if n_sec < SECTORS_SEEN:
                    continue
                lk[cam] = lk.get(cam, 0) + 1
                self.judged_steps.setdefault(k, set()).add(o.step)
                self.frac.setdefault(k, {})[cam] = round(share, 2)
                if share >= ALL_WHITE and smin >= SECTOR_WHITE:
                    h[cam] = h.get(cam, 0) + 1
                    self.hit_steps.setdefault(k, set()).add(o.step)
                    now.add(k)
            if now and (keep or len(self.store) < 6) and o.step % 3 == 0:
                self.store.setdefault(o.step, {})[cam] = (np.asarray(rgb).copy(), ext, K)
        if now:
            self.active.append(o.step)
            if self.first is None:
                self.first = o.step
                self._event(f"step {o.step}: highlight seen under cubes {sorted(now)}")
            self.last = o.step
        return sorted(now)

    def ended(self, step, quiet=4, min_frames=3) -> bool:
        """The highlight was shown for at least `min_frames` frames and has been gone for `quiet` steps."""
        return self.first is not None and len(self.active) >= min_frames and step - self.last >= quiet

    def votes(self, key) -> tuple:
        """(steps highlighted, steps judged) of a cube within the highlight window, either camera."""
        if self.first is None:
            return 0, len(self.judged_steps.get(key, ()))
        hit = len(self.hit_steps.get(key, ()))
        seen = len([s for s in self.judged_steps.get(key, ()) if self.first <= s <= self.last])
        return hit, max(seen, hit)

    def bind(self, keys, ratio=0.5, issue_band=(0.2, 0.5)):
        """Targets = cubes highlighted on at least `ratio` of the highlight frames (counted over the window from the
        first to the last highlighted frame). Returns (targets, issues, table)."""
        targets, issues, table = [], [], []
        for k in keys:
            hit, seen = self.votes(k)
            r = hit / seen if seen else 0.0
            table.append({"key": k, "hit": hit, "seen": seen, "ratio": round(r, 2),
                          "cams": {c: (self.hits.get(k, {}).get(c, 0), n) for c, n in self.looks.get(k, {}).items()}})
            if r >= ratio and hit >= 2:
                targets.append(k)
            elif issue_band[0] <= r < issue_band[1] or (seen == 0 and self.first is not None):
                issues.append(f"cube {k} highlighted on {hit} of {seen} steps of the highlight")
        if not targets:
            issues.append("no cube highlighted")
        return targets, issues, table
