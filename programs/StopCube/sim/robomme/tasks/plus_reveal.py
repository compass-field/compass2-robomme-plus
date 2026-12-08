"""Memory of small coloured cubes that are visible only for a while before identical containers cover them
(RoboMME-Plus reveal phase; shared module).

Written for RoboMME-Plus ButtonUnmask; usable by any task in which the scene shows objects only in a time window
(cubes that appear in waves and are covered later) and the robot must remember what stood where.

What the released ButtonUnmask Plus demonstrations show (work/ana/demo_cubes.py, front + wrist RGB-D, no simulator
start): the table is empty at the reset frame (only the button); the cubes appear in waves (steps 12, 56 and, in
the medium demonstration, 100) and every wave is covered 32 steps later by white containers dropped onto the cubes
(steps 44, 88, 132). The containers do not move afterwards. Cube top at 0.033-0.035 m (the button cap too, so the
button's place is excluded), container top at 0.073 m. Each camera misses some cubes: the pillar hides a wedge
of the table from the front camera, and the wrist camera sees only the button while the robot presses it.

Detection (no model call): `perception.detect_regions` on front and wrist RGB-D; a cube candidate is a raised
region with its top at 0.018-0.05 m and a footprint under 6 cm, away from excluded discs (button, pillar, the
gripper while it is low). Candidates are clustered in world xy (2.5 cm); each cluster keeps its colour votes
(pixel-weighted, per camera), its first/last step seen and how many frames saw it. Candidates within NEAR_TOP of a container top face
seen by the same camera in the same frame are container sides and dropped. A cluster is a cube when it was
seen on at least MIN_FRAMES frames and in at least HIT_RATIO of the frames between its first and last sighting by
a camera that could see it, and its top heights are those of a cube (median in TOP_OK, spread under TOP_STD);
transient detections of falling containers and arm edges fail these.
"""
from __future__ import annotations

import numpy as np

from perception import K_DEFAULT, detect_regions
from tasks.plus_containers import top_faces

CUBE_TOP = (0.018, 0.05)   # m; cube top heights (demonstrations: 0.033-0.035)
CUBE_HALF_MAX = 0.03       # m; largest half footprint of a cube region
JOIN = 0.025               # m; detections closer than this are the same cube
NEAR_TOP = 0.038           # m; a candidate this close to a container top face (same camera, same frame) is a
                           # container side, not a cube (a cube beside a container is >= 0.042 m from its centre)
MIN_FRAMES = 4
TOP_OK = (0.031, 0.038)    # m; median top of a confirmed cube (demonstrations: 0.0339-0.0349; spurious clusters
                           # of falling containers and container sides: 0.019-0.049 or scattered)
TOP_STD = 0.005            # m; largest spread of a confirmed cube's top heights (cubes <= 0.0041, spurious >= 0.0048
                           # with a median inside TOP_OK only when the spread is >= 0.0084)
HIT_RATIO = 0.6
NEUTRAL = ("white", "grey", "black")


class Cluster:
    def __init__(self, cid, xy, step):
        self.id = cid
        self.xy = np.asarray(xy, dtype=float).copy()
        self.n = 0
        self.votes = {}               # colour -> pixel weight
        self.cams = {}                # cam -> [first, last, frames]
        self.first = step
        self.last = step
        self.wave = None
        self.covered_at = None
        self.best = {}                # cam -> (pixels, step) of the largest sighting
        self.tops = []                # top heights of the sightings

    def add(self, cam, xy, colour, pixels, step, top=None):
        if top is not None:
            self.tops.append(float(top))
        w = self.n / (self.n + 1.0)
        self.xy = w * self.xy + (1 - w) * np.asarray(xy, dtype=float)
        self.n += 1
        self.votes[colour] = self.votes.get(colour, 0.0) + float(pixels)
        c = self.cams.setdefault(cam, [step, step, 0])
        c[1] = step
        c[2] += 1
        self.last = max(self.last, step)
        if pixels > self.best.get(cam, (0, None))[0]:
            self.best[cam] = (pixels, step)

    @property
    def colour(self):
        if not self.votes:
            return "unknown"
        # a saturated colour wins over neutral votes of mixed edge pixels when it has a clear share
        tot = sum(self.votes.values())
        sat = {k: v for k, v in self.votes.items() if k not in NEUTRAL}
        if sat:
            k = max(sat, key=sat.get)
            if sat[k] >= 0.35 * tot:
                return k
        return max(self.votes, key=self.votes.get)

    @property
    def top(self):
        return float(np.median(self.tops)) if self.tops else float("nan")

    @property
    def confidence(self):
        tot = sum(self.votes.values())
        return self.votes.get(self.colour, 0.0) / tot if tot else 0.0

    def to_json(self):
        return {"id": self.id, "xy": np.round(self.xy, 3).tolist(), "colour": self.colour, "top": round(self.top, 4),
                "confidence": round(self.confidence, 2), "votes": {k: round(v) for k, v in self.votes.items()},
                "frames": self.n, "first": self.first, "last": self.last, "wave": self.wave,
                "cams": self.cams, "covered_at": self.covered_at}


class CubeMemory:
    """Accumulates cube sightings over the reveal phase (see the module docstring).

    Args:
        exclude: (xy, radius) discs never holding a cube (the button, a pillar footprint).
        log: Optional callable for event lines.
    """

    def __init__(self, exclude=(), log=None):
        self.exclude = [(np.asarray(xy, dtype=float)[:2], float(r)) for xy, r in exclude]
        self.clusters: list[Cluster] = []
        self.log = log
        self.events = []
        self.frames = {}              # cam -> number of frames processed
        self.seen_steps = {}          # cam -> list of steps processed (for hit ratios)
        self.last_sighting = None     # last step any cube candidate was seen
        self.visible_now = []         # cluster ids seen on the current step
        self.keep_frames = True       # keep the frames with cube sightings (for the model binding images)
        self.store = {}               # step -> cam -> (rgb, extrinsic, K)
        self._wave_open = None
        self.waves = []               # [first step, last step] of each wave of sightings

    def _excluded(self, xy, tcp=None):
        for c, r in self.exclude:
            if np.linalg.norm(xy - c) < r:
                return True
        if tcp is not None and tcp[2] < 0.16 and np.linalg.norm(xy - tcp[:2]) < 0.05:
            return True
        return False

    def candidates(self, rgb, depth, extrinsic, K=None, tcp=None):
        if rgb is None or depth is None or extrinsic is None:
            return []
        regs = detect_regions(rgb, depth, np.asarray(extrinsic, dtype=float), K=K_DEFAULT if K is None else np.asarray(K, dtype=float))
        out = []
        for r in regs:
            if r.kind != "raised" or not CUBE_TOP[0] < r.top_z < CUBE_TOP[1] or max(r.half_extent[:2]) > CUBE_HALF_MAX:
                continue
            xy = np.array(r.centre[:2])
            if self._excluded(xy, tcp):
                continue
            out.append((xy, r.colour, r.n_pixels, r))
        if out:
            tops = [d["xy"] for d in top_faces(depth, extrinsic, K)]
            out = [c for c in out if all(np.linalg.norm(c[0] - t) > NEAR_TOP for t in tops)]
        return out

    def observe(self, o, tcp=None):
        """Update with one StepObs (front and, when present, wrist RGB-D). Returns the cluster ids seen."""
        seen = set()
        for cam, rgb, depth, ext, K in (("front", o.rgb, o.depth, o.extrinsic, None),
                                        ("wrist", getattr(o, "wrist", None), getattr(o, "wrist_depth", None),
                                         getattr(o, "wrist_extrinsic", None), getattr(o, "wrist_K", None))):
            if rgb is None or depth is None or ext is None:
                continue
            self.frames[cam] = self.frames.get(cam, 0) + 1
            self.seen_steps.setdefault(cam, []).append(o.step)
            cands = self.candidates(rgb, depth, ext, K, tcp)
            for xy, colour, pix, r in cands:
                best = None
                for c in self.clusters:
                    d = float(np.linalg.norm(c.xy - xy))
                    if d < JOIN and (best is None or d < best[0]):
                        best = (d, c)
                if best is None:
                    c = Cluster(len(self.clusters) + 1, xy, o.step)
                    self.clusters.append(c)
                else:
                    c = best[1]
                if cam in c.cams and c.cams[cam][1] == o.step:
                    continue              # one sighting per camera and step
                c.add(cam, xy, colour, pix, o.step, r.top_z)
                seen.add(c.id)
            if cands and self.keep_frames:
                self.store.setdefault(o.step, {})[cam] = (rgb.copy(), np.asarray(ext, dtype=float),
                                                          K_DEFAULT if K is None else np.asarray(K, dtype=float))
        self.visible_now = sorted(seen)
        if seen:
            self.last_sighting = o.step
            if self._wave_open is None:
                self._wave_open = [o.step, o.step]
                self.waves.append(self._wave_open)
                self._event(f"step {o.step}: cubes in view (sighting wave {len(self.waves)})")
            self._wave_open[1] = o.step
            for cid in seen:
                c = self.clusters[cid - 1]
                if c.wave is None:
                    c.wave = len(self.waves)
        elif self._wave_open is not None and o.step - self._wave_open[1] >= 6:
            self._event(f"step {o.step}: no cube in view since step {self._wave_open[1]}")
            self._wave_open = None
        return self.visible_now

    def _event(self, msg):
        self.events.append(msg)
        if self.log:
            self.log(f"  memory: {msg}")

    def _hit_ratio(self, c):
        best = 0.0
        for cam, (a, b, k) in c.cams.items():
            steps = [s for s in self.seen_steps.get(cam, []) if a <= s <= b]
            if steps:
                best = max(best, k / len(steps))
        return best

    def last_cube_sighting(self):
        """Last step a confirmed cube was seen (None if none yet)."""
        cs = self.cubes()
        return max(c.last for c in cs) if cs else None

    def cubes(self):
        """Confirmed cubes (see the module docstring), as Cluster objects."""
        return [c for c in self.clusters if c.n >= MIN_FRAMES and self._hit_ratio(c) >= HIT_RATIO
                and TOP_OK[0] <= c.top <= TOP_OK[1] and float(np.std(c.tops)) < TOP_STD]

    def keyframes(self, max_images=4, scale=3):
        """Images for a model binding: a few frames that together show every remembered cube at its largest
        sighting, upscaled `scale` times, with each cube's id drawn at its place. Returns [(caption, PIL image)]."""
        from PIL import Image, ImageDraw, ImageFont
        try:
            font = ImageFont.load_default(size=26)
        except TypeError:                     # Pillow < 10.1
            font = ImageFont.load_default()
        from perception import project
        cubes = self.cubes()
        left = {c.id for c in cubes}
        out = []
        while left and len(out) < max_images:
            best = None
            for step, cams in self.store.items():
                for cam, (rgb, ext, K) in cams.items():
                    ids = {c.id for c in cubes if c.id in left and cam in c.cams and c.cams[cam][0] <= step <= c.cams[cam][1]}
                    if ids and (best is None or len(ids) > len(best[0])):
                        best = (ids, step, cam)
            if best is None:
                break
            ids, step, cam = best
            rgb, ext, K = self.store[step][cam]
            im = Image.fromarray(rgb).resize((rgb.shape[1] * scale, rgb.shape[0] * scale), Image.BILINEAR)
            dr = ImageDraw.Draw(im)
            for c in cubes:
                if not (cam in c.cams and c.cams[cam][0] <= step <= c.cams[cam][1]):
                    continue
                uv = project(np.array([c.xy[0], c.xy[1], 0.035]), ext, K)
                if not (0 <= uv[0] < rgb.shape[1] and 0 <= uv[1] < rgb.shape[0]):
                    continue
                u, v = uv[0] * scale, uv[1] * scale
                dr.rectangle([u - 14, v - 14, u + 14, v + 14], outline=(255, 255, 0), width=2)
                dr.text((u + 16, v - 30), str(c.id), fill=(255, 255, 0), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
            out.append((f"{cam} camera at step {step}", im))
            left -= ids
        return out

    def table(self) -> str:
        lines = ["id colour  conf  x_m     y_m     frames first last wave cameras"]
        for c in self.cubes():
            cams = " ".join(f"{k}:{v[0]}-{v[1]}({v[2]})" for k, v in c.cams.items())
            lines.append(f"{c.id:<2} {c.colour:<7} {c.confidence:.2f}  {c.xy[0]:+.3f}  {c.xy[1]:+.3f}  {c.n:<6} "
                         f"{c.first:<5} {c.last:<4} {c.wave}    {cams}")
        return "\n".join(lines)

    def summary(self) -> dict:
        return {"cubes": [c.to_json() for c in self.cubes()], "waves": self.waves, "last_sighting": self.last_sighting,
                "rejected": [c.to_json() for c in self.clusters if c not in self.cubes()][:30]}
