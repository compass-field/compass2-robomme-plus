"""Tracking identical moving containers from the front and wrist RGB-D cameras (RoboMME-Plus, shared module).

Used by the ButtonUnmaskSwap Plus field (tasks/buttonunmaskswap_plus.py); written for any task in which identical
box-shaped containers cover objects and move during control (the Plus "permanence" tasks).

What the released Plus demonstrations show (work/ana/, no simulator start; front and wrist depth of every frame):
  - the containers are 5 cm boxes; their top face is seen at z 0.062-0.084 m (top 0.073 m) and covers about
    0.0016-0.0020 m^2 in 5 mm cells (both cameras);
  - they drop onto the cubes within the first ~5 control steps and then ALL of them wander at the same time
    (median 3 mm/step, up to 5 mm/step; 6-9 mm/step with the 2x speed variation), not pairwise swaps;
    easy/medium stop after ~250 steps, the hard demonstration never stops (also while the robot picks);
  - 8, 9 and 11 containers (one per cube); a tall pillar (medium/hard) hides a wedge of the table from the front
    camera; the wrist camera at the start pose sees the whole table top-down, including behind the pillar.

Detection (no model call): band pixels of each camera are labelled; each blob's area in 5 mm world cells gives the
number of tops it contains (blobs of touching tops are split by k-means in world xy). Wrist detections replace
front detections within 2.5 cm (the wrist sees the top face without perspective overlap).

Tracking: one track per container, started on the cubes seen at the reset frame (a container drops onto each
cube); constant-velocity prediction, global assignment (Hungarian) with a gate that grows while a track is
unseen; an unseen track coasts. A detection that no track explains is given to an unseen track nearby
(re-acquisition). Identity uncertainty is explicit: when a detection could belong to more than one unseen track,
those tracks' identity sets are merged (each track keeps its most likely identity, its key). A target whose track
has a merged identity set, or that has been unseen for long, is a premise break for the field.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from perception import K_DEFAULT, backproject

BAND = (0.062, 0.084)      # m; container top-face heights (top at 0.073 m in the demonstrations and RoboMME)
CELL = 0.005               # m; cell size of the world-area measure
TOP_AREA = 0.0019          # m^2; one top face in 5 mm cells (demonstrations: 0.0016-0.0020, both cameras)
MIN_AREA = 0.0006          # m^2; smaller blobs are noise (finger tips, arm edges)
X_RANGE = (-0.42, 0.30)    # m; table area searched (robot base and the far edge excluded)
Y_MAX = 0.36
GATE = 0.03                # m; base association gate
GATE_GROW = 0.004          # m per unseen step
GATE_MAX = 0.09
REACQ = 0.14               # m; an unexplained detection may re-acquire an unseen track this far from its prediction
MERGE_DIST = 0.025         # m; front and wrist detections closer than this are one container
MOVE_EPS = 0.004           # m over MOVE_WIN steps: a track moving less is still
MOVE_WIN = 10
LOST = 30                   # steps unseen after which a track may take any far detection
STATIC_GATE = 0.045         # m; static mode: association gate (a container pushed by the gripper moves a few cm)
STATIC_REACQ = 0.08         # m; static mode: a detection no track explains re-acquires the nearest track unseen for
                            # >= STATIC_MISS steps within this distance (a container pushed farther than the gate)
STATIC_MISS = 8


def top_faces(depth_mm, extrinsic, K=None, exclude=(), min_area=MIN_AREA, band=BAND, top_area=TOP_AREA):
    """Container top faces in one RGB-D frame (other box sizes through `band` and `top_area`).

    Args:
        depth_mm: Depth image, millimetres.
        extrinsic: World-to-camera extrinsic (3x4, OpenCV axes).
        K: Intrinsics (default: the RoboMME 256x256 pinhole).
        exclude: (xy, radius) discs whose pixels are ignored (a pillar footprint, the gripper).
        min_area: Smallest blob kept, m^2.
        band: (low, high) heights of the top-face pixels, m (default: the containers).
        top_area: Area of one top face in 5 mm cells, m^2 (blobs of several touching tops are split by it).

    Returns:
        A list of dicts: xy (world centre of the top face), area (m^2 per top), n (tops in the blob).
    """
    if depth_mm is None or extrinsic is None:
        return []
    w = backproject(depth_mm, np.asarray(extrinsic, dtype=float), K_DEFAULT if K is None else np.asarray(K, dtype=float))
    z = w[..., 2]
    ok = np.isfinite(z) & (z > band[0]) & (z < band[1]) & (w[..., 0] > X_RANGE[0]) & (w[..., 0] < X_RANGE[1]) & \
        (np.abs(w[..., 1]) < Y_MAX)
    for xy, r in exclude:
        ok &= np.linalg.norm(w[..., :2] - np.asarray(xy)[None, None], axis=-1) > r
    lab, n = ndimage.label(ok, structure=np.ones((3, 3)))
    out = []
    for i in range(1, n + 1):
        pts = w[lab == i][:, :2]
        if len(pts) < 4:
            continue
        cells = np.unique(np.floor(pts / CELL).astype(int), axis=0)
        area = len(cells) * CELL ** 2
        if area < min_area:
            continue
        k = max(1, int(area / top_area + 0.35))
        if k == 1 or len(pts) < 3 * k:
            out.append({"xy": pts.mean(0), "area": area, "n": 1})
            continue
        # farthest-point initialisation, then k-means in world xy
        c = [pts[0]]
        for _ in range(k - 1):
            d = np.min(np.linalg.norm(pts[:, None] - np.array(c)[None], axis=2), axis=1)
            c.append(pts[int(np.argmax(d))])
        c = np.array(c)
        for _ in range(15):
            a = np.argmin(np.linalg.norm(pts[:, None] - c[None], axis=2), axis=1)
            c = np.array([pts[a == j].mean(0) if (a == j).any() else c[j] for j in range(k)])
        for j in range(k):
            out.append({"xy": c[j], "area": area / k, "n": k})
    return out


def fused_detections(o, occluders=(), tcp=None, held=False, **faces_kw):
    """Front and wrist top faces of one observation, merged (wrist preferred).

    Args:
        o: StepObs (front depth/extrinsic; wrist depth/extrinsic/K when the adapter provides them).
        occluders: (xy, radius) footprints of tall objects (pillar) whose front pixels are ignored.
        tcp: Measured TCP position; while it is low, front pixels around it (the gripper and arm) are ignored, and
            when `held` is true detections under it belong to the held container and are dropped.
        faces_kw: Passed to top_faces for both cameras (band, top_area, min_area of other box sizes).
    """
    wex = faces_kw.pop("wrist_exclude", ())
    ex = list(occluders)
    if tcp is not None and tcp[2] < 0.16:
        ex.append((tcp[:2], 0.045))
    front = top_faces(o.depth, o.extrinsic, exclude=ex, **faces_kw)
    wrist = []
    if getattr(o, "wrist_depth", None) is not None and getattr(o, "wrist_extrinsic", None) is not None:
        wrist = [d for d in top_faces(o.wrist_depth, o.wrist_extrinsic, getattr(o, "wrist_K", None),
                                      exclude=wex, **faces_kw)
                 if d["area"] > 0.0010]
    out = [dict(d, cam="wrist") for d in wrist]
    for d in front:
        if all(np.linalg.norm(d["xy"] - w["xy"]) > MERGE_DIST for w in wrist):
            out.append(dict(d, cam="front"))
    if held and tcp is not None:
        out = [d for d in out if np.linalg.norm(d["xy"] - tcp[:2]) > 0.04]
    return out


class Track:
    """One container: position, velocity, unseen count and the identity set (keys of the cubes it may cover)."""

    def __init__(self, key, xy):
        self.key = key
        self.pos = np.asarray(xy, dtype=float).copy()
        self.vel = np.zeros(2)
        self.miss = 0
        self.ident = {key}
        self.held = False
        self.seen = 0
        self.last_seen = None
        self.hist = []          # (step, xy) of the last MOVE_WIN + 1 matched steps

    def pred(self):
        return self.pos + (self.vel if self.miss < 15 else 0.0)

    def gate(self):
        return min(GATE + GATE_GROW * self.miss + float(np.linalg.norm(self.vel)), GATE_MAX)


class ContainerTracker:
    """Tracks every container from the drop onto the cubes to the end of the episode (see the module docstring).

    Args:
        cubes: {key: xy} of every cube seen at the reset frame (one container drops onto each).
        occluders: (xy, radius) footprints of tall objects that hide part of the table from the front camera.
        log: Optional callable for event lines.
    """

    def __init__(self, cubes: dict, occluders=(), log=None, static: bool = False):
        self.static = static      # containers that do not move by themselves (ButtonUnmask Plus): no velocity,
                                  # no re-acquisition beyond STATIC_REACQ, no assignment of far detections
        self.tracks = [Track(k, xy) for k, xy in cubes.items()]
        self.by_key = {t.key: t for t in self.tracks}
        self.occluders = list(occluders)
        self.started = False
        self.start_step = None
        self._pending = 0
        self.last_motion = None
        self.motion_steps = 0
        self.events = []
        self.merges = []          # (step, keys) identity merges
        self.log = log
        self.n_dets = []

    # ---------------------------------------------------------------- queries
    def pos(self, key):
        return self.by_key[key].pos.copy()

    def vel(self, key):
        return self.by_key[key].vel.copy()

    def candidates(self, key):
        """Tracks that may hold the cube `key` (identity set contains it)."""
        return [t for t in self.tracks if key in t.ident]

    def ambiguous(self, key) -> bool:
        return len(self.candidates(key)) > 1

    def unseen(self, key) -> int:
        return self.by_key[key].miss

    def others(self, key):
        """Positions of every other container (for the field's bumps)."""
        return [t.pos.copy() for t in self.tracks if t.key != key and not t.held]

    def moving(self, step, quiet=20) -> bool:
        """Whether any container moved in the last `quiet` steps (False before the tracker started)."""
        return self.started and self.last_motion is not None and step - self.last_motion < quiet

    def set_held(self, key, held: bool, xy=None):
        t = self.by_key[key]
        t.held = held
        if xy is not None:
            t.pos = np.asarray(xy, dtype=float)[:2].copy()
            t.vel = np.zeros(2)
            t.miss = 0
            t.hist = []

    # ---------------------------------------------------------------- update
    def detect(self, o, tcp=None, held=False):
        """Detections of one observation (subclasses track other box sizes)."""
        return fused_detections(o, self.occluders, tcp=tcp, held=held)

    def _event(self, msg):
        self.events.append(msg)
        if self.log:
            self.log(f"  tracker: {msg}")

    def observe(self, o, tcp=None, held_key=None):
        """Update with one observation. Returns the detections used (for the trace)."""
        held = held_key is not None
        dets = self.detect(o, tcp=tcp, held=held)
        self.n_dets.append(len(dets))
        free = [t for t in self.tracks if not t.held]
        if held:
            self.by_key[held_key].pos = np.asarray(tcp[:2], dtype=float).copy()
        if not self.started:
            self._try_start(o.step, dets)
            return dets
        D = np.array([d["xy"] for d in dets]) if dets else np.zeros((0, 2))
        P = np.array([t.pred() for t in free]) if free else np.zeros((0, 2))
        matched_t, matched_d = set(), set()
        if len(D) and len(P):
            C = np.linalg.norm(P[:, None] - D[None], axis=2)
            # unseen tracks are slightly penalised so that a seen track keeps its own detection
            # appearance penalty of subclasses (0 here; 1.0 = incompatible, never within a gate)
            pen = np.array([[self._pen(t, d) for d in dets] for t in free])
            Cp = C + pen + np.array([[0.002 * min(t.miss, 10)] for t in free])
            r, c = linear_sum_assignment(Cp)
            for i, j in zip(r, c):
                if C[i, j] + pen[i, j] < (STATIC_GATE if self.static else free[i].gate()):
                    # an unseen track taking a detection that another unseen track could also explain
                    if free[i].miss >= 3:
                        rivals = [free[k] for k in range(len(free)) if k != i and free[k].miss >= 3
                                  and C[k, j] + pen[k, j] < free[k].gate()]
                        if rivals:
                            self._merge(o.step, [free[i]] + rivals, "two unseen tracks near one detection")
                    self._update(free[i], D[j], o.step, det=dets[j])
                    matched_t.add(i)
                    matched_d.add(j)
        if self.static:
            for j in range(len(D)):
                if j in matched_d or dets[j]["area"] < 0.0010:
                    continue
                cand = [(float(np.linalg.norm(free[i].pos - D[j])), i) for i in range(len(free))
                        if i not in matched_t and free[i].miss >= STATIC_MISS
                        and np.linalg.norm(free[i].pos - D[j]) < STATIC_REACQ]
                if cand:
                    i = min(cand)[1]
                    self._update(free[i], D[j], o.step, reacq=True)
                    matched_t.add(i)
                    matched_d.add(j)
        # unexplained detections: re-acquire an unseen track (moving containers only)
        for j in ([] if self.static else range(len(D))):
            if j in matched_d:
                continue
            # a track lost only a few steps ago keeps the first claim on a detection near it
            recent = [(float(np.linalg.norm(free[i].pred() - D[j])), i) for i in range(len(free))
                      if i not in matched_t and self.RECENT_MISS[0] <= free[i].miss <= self.RECENT_MISS[1]
                      and self._pen(free[i], dets[j]) < 1.0
                      and np.linalg.norm(free[i].pred() - D[j]) < self.RECENT_R]
            if recent:
                i = min(recent)[1]
                self._update(free[i], D[j], o.step, reacq=True, det=dets[j])
                matched_t.add(i)
                matched_d.add(j)
                continue
            cand = [(float(np.linalg.norm(free[i].pred() - D[j])) + self._pen(free[i], dets[j]), i)
                    for i in range(len(free))
                    if i not in matched_t and free[i].miss > 5 and self._pen(free[i], dets[j]) < 1.0
                    and np.linalg.norm(free[i].pred() - D[j]) < REACQ + 0.002 * min(free[i].miss, 40)]
            if not cand:
                continue
            cand.sort()
            i = cand[0][1]
            if len(cand) > 1:
                close = [(c_, k) for c_, k in cand if self._merge_ok(free[i], free[k], dets[j])]
                if len(close) > 1:
                    self._merge(o.step, [free[k] for _, k in close], "re-acquisition with several unseen tracks near")
            self._update(free[i], D[j], o.step, reacq=True, det=dets[j])
            matched_t.add(i)
            matched_d.add(j)
        # tracks lost for long: a detection far from every track can only be one of them (no distance limit);
        # several lost tracks share their identities
        lost = [i for i in range(len(free)) if i not in matched_t and free[i].miss > LOST]
        left = [j for j in range(len(D)) if j not in matched_d and dets[j]["area"] >= 0.0010
                and all(np.linalg.norm(D[j] - t.pos) > 0.06 for t in self.tracks)]
        if lost and left and o.step - (self.start_step or 0) > 40 and not self.static:
            C2 = np.array([[np.linalg.norm(free[i].pred() - D[j]) + 10 * self._pen(free[i], dets[j]) for j in left]
                           for i in lost])
            r, c = linear_sum_assignment(C2)
            for a, b in zip(r, c):
                if self._pen(free[lost[a]], dets[left[b]]) >= 1.0:
                    continue
                grp = [free[i] for i in lost if self._merge_ok(free[lost[a]], free[i], dets[left[b]])]
                if len(grp) > 1:
                    self._merge(o.step, grp, "detection far from every track with several lost tracks")
                self._update(free[lost[a]], D[left[b]], o.step, reacq=True, det=dets[left[b]])
                matched_t.add(lost[a])
                matched_d.add(left[b])
        if o.step - (self.start_step or 0) <= 40:
            for j in range(len(D)):
                if j in matched_d or dets[j]["area"] < 0.0013 or any(np.linalg.norm(D[j] - t.pos) < 0.06 for t in self.tracks):
                    continue
                k = f"empty{sum(1 for t in self.tracks if str(t.key).startswith('empty')) + 1}"
                t = Track(k, D[j])
                t.seen, t.last_seen = 1, o.step
                t.hist.append((o.step, t.pos.copy()))
                self.tracks.append(t)
                self.by_key[k] = t
                matched_d.add(j)
                self._event(f"step {o.step}: new empty container {k} at {np.round(D[j], 3).tolist()}")
        for i, t in enumerate(free):
            if i not in matched_t:
                if self.static:
                    t.miss += 1
                    continue
                t.pos = np.clip(t.pred(), [X_RANGE[0], -Y_MAX], [X_RANGE[1] - 0.05, Y_MAX])
                t.vel *= 0.85
                t.miss += 1
        # motion: any track that moved more than MOVE_EPS over the last MOVE_WIN matched steps
        moved = False
        for t in free:
            if len(t.hist) >= 2 and t.hist[-1][0] == o.step:
                old = [xy for s, xy in t.hist if s >= o.step - MOVE_WIN]
                if np.linalg.norm(t.hist[-1][1] - old[0]) > MOVE_EPS:
                    moved = True
        if moved:
            self.last_motion = o.step
            self.motion_steps += 1
        return dets

    # an unexplained detection goes first to a track unseen for RECENT_MISS steps within RECENT_R of it
    RECENT_MISS = (1, 5)
    RECENT_R = GATE_MAX + 0.04

    def _pen(self, t, det) -> float:
        """Appearance penalty of matching track t to detection det, in metres (1.0: incompatible). Containers look
        alike: 0. Subclasses with distinguishable objects override it."""
        return 0.0

    def _merge_ok(self, t, other, det) -> bool:
        """Whether `other` could also explain det (identity merge on an ambiguous re-acquisition)."""
        return self._pen(other, det) < 1.0

    def _seen_det(self, t, det):
        """Hook: track t was matched to det (subclasses update an appearance model)."""

    def _update(self, t, xy, step, reacq=False, det=None):
        if reacq and t.miss > 0:
            self._event(f"step {step}: {t.key} re-acquired after {t.miss} unseen steps, "
                        f"{np.linalg.norm(xy - t.pred()):.3f} m from its prediction")
            t.vel = np.zeros(2)
        elif not self.static:
            v = (xy - t.pos) / max(1, t.miss + 1)
            t.vel = 0.5 * t.vel + 0.5 * v
        t.pos = np.asarray(xy, dtype=float).copy()
        if det is not None:
            self._seen_det(t, det)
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

    def _try_start(self, step, dets):
        """Start when the containers have come down onto the cubes: at least n - 1 cubes (all but one) have a
        detection within 3 cm, on two consecutive frames."""
        if not dets:
            self._pending = 0
            return
        D = np.array([d["xy"] for d in dets])
        P = np.array([t.pos for t in self.tracks])
        C = np.linalg.norm(P[:, None] - D[None], axis=2)
        r, c = linear_sum_assignment(C)
        ok = [(i, j) for i, j in zip(r, c) if C[i, j] < 0.03]
        if len(ok) >= max(1, len(self.tracks) - 1):
            self._pending += 1
        else:
            self._pending = 0
        if self._pending >= 2:
            self.started, self.start_step = True, step
            for i, j in ok:
                self._update(self.tracks[i], D[j], step)
            for k, t in enumerate(self.tracks):
                if k not in [i for i, _ in ok]:
                    t.miss = 1
            # containers that came down where no cube stood are tracked too (empty containers), so that their
            # detections are never taken for a cube's container
            used = {j for _, j in ok}
            n_empty = 0
            for j in range(len(D)):
                if j in used or any(np.linalg.norm(D[j] - D[u]) < 0.03 for u in used):
                    continue
                n_empty += 1
                t = Track(f"empty{n_empty}", D[j])
                t.seen, t.last_seen = 1, step
                t.hist.append((step, t.pos.copy()))
                self.tracks.append(t)
                self.by_key[t.key] = t
                used.add(j)
            self._event(f"step {step}: started with {len(ok)} of {len(self.tracks) - n_empty} containers on their "
                        f"cubes and {n_empty} empty container(s) ({len(dets)} detections)")

    def start_now(self, step, dets, radius=0.04):
        """Start at once (containers already down and still): each cube takes the nearest detection within
        `radius`; every other detection becomes an empty container. Returns the keys left without a detection."""
        D = np.array([d["xy"] for d in dets]) if dets else np.zeros((0, 2))
        used, missing = set(), []
        if len(D) and self.tracks:
            P = np.array([t.pos for t in self.tracks])
            C = np.linalg.norm(P[:, None] - D[None], axis=2)
            r, c = linear_sum_assignment(C)
            ok = {i: j for i, j in zip(r, c) if C[i, j] < radius}
        else:
            ok = {}
        for i, t in enumerate(self.tracks):
            if i in ok:
                self._update(t, D[ok[i]], step, det=dets[ok[i]])
                used.add(ok[i])
            else:
                t.miss = 1
                missing.append(t.key)
        n_empty = 0
        for j in range(len(D)):
            if j in used or any(np.linalg.norm(D[j] - D[u]) < 0.03 for u in used):
                continue
            n_empty += 1
            t = Track(f"empty{n_empty}", D[j])
            t.seen, t.last_seen = 1, step
            t.hist.append((step, t.pos.copy()))
            self.tracks.append(t)
            self.by_key[t.key] = t
            used.add(j)
        self.started, self.start_step = True, step
        self._event(f"step {step}: started at once with {len(ok)} containers on remembered cubes, {len(missing)} "
                    f"cube(s) without a detection {missing} and {n_empty} other container(s)")
        return missing

    # ---------------------------------------------------------------- record
    def summary(self) -> dict:
        return {"started": self.started, "start_step": self.start_step, "last_motion": self.last_motion,
                "motion_steps": self.motion_steps, "merges": self.merges[-20:], "n_merges": len(self.merges),
                "tracks": {str(t.key): {"xy": np.round(t.pos, 3).tolist(), "miss": t.miss, "seen": t.seen,
                                        "ident": sorted(map(str, t.ident))} for t in self.tracks}}

    def snapshot(self) -> dict:
        """Compact per-step state for the premise trace."""
        return {str(t.key): [round(float(t.pos[0]), 3), round(float(t.pos[1]), 3), t.miss] for t in self.tracks}
