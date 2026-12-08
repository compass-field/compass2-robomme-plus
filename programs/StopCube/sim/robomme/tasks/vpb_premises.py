"""Premise of the compiled VideoPlaceButton decision during execution: the disks stay where the compile step saw them.

The compiled decision names the target disk by its position at the reset frame (place_xy) and the positions of
the other disks (other_disk_xy). Its premise is that these places do not change while the robot works. The check
is cheap and rule-based: on every control step the front RGB-D frame is searched for full-size disks (the same
detector as the demonstration tracker, tools/videoplacebutton/place_tracks.py). A disk seen farther than
OFF_PLACE from every known place is a disk off its place: the premise is broken and a motion window opens. The
field holds the cube (no release) while the window is open, and the monitor keeps the window's frames.

Settling. A disk off its place either moves or stands on a new spot. Each off-place detection is matched to an
anchor (the position where an off-place disk was first seen, within STILL); a detection without an anchor is
motion. The window closes when there has been no motion for QUIET steps and every disk is accounted for in those
steps (on a place or on a standing new spot), or after QUIET_MAX steps without motion.

Readings at the close, cheapest first (no model call). v3: the target disk's own evidence comes first; the
occupancy of its place at the close is not evidence that it stayed (another disk can take the place, as in every
exchange of the Plus demonstrations).
  1. exchange reading of the tracker (exchange_windows) on the kept frames: if the target's place is in an
     exchange, the target follows the exchanges, unless its new place was emptied more often than the read
     exchanges explain while another place was emptied and refilled without an exchange: back-to-back exchanges
     sharing a place are common in Plus (18 of 57 consecutive motion windows of the demonstrations), and a missed
     second exchange would leave the target on the wrong place. (A refill elsewhere alone does not escalate: two
     exchanges at once under the arm often leave the second pair unread, work/v3/inj2/swap2_over.)
  2. otherwise the target's own frames: seen standing on its place (a static disk is detected at the same xy in
     every frame) through the whole motion and never bare table there -> it stayed;
  3. target hidden during the motion (arm, cube), never seen leaving: it stayed only if all motion is explained
     by exchanges of other places (no new spot, no vacated place, no place emptied and refilled without an
     exchange, no other motion) and its place is occupied at the close; a relocation elsewhere while the target is
     hidden could be the target leaving while another disk slides onto its place, so it is ambiguous;
  4. target place seen bare (the target left) and not in an exchange: it follows a single relocation (its place
     still empty at the close, exactly one new standing spot, nothing else changed);
  5. anything else (the target left and its place was refilled, a place emptied and refilled without an
     exchange, a well-supported non-exchange motion, several relocations, a lost disk) is ambiguous: model
     rebuild, one call on the kept frames (`rebuild` callable; see plus_run.py).

Bounded hold. The step limit is known at the episode start; the hold must leave the place stage its measured
step need (RESERVE). A window still open at its deadline is closed: the readings above run on the frames so far
and, if none decides, it is escalated to a model rebuild on the kept frames; the monitor then stops holding for
the rest of the episode (no budget left to wait for another motion). A model answer marked not confident is not
used (mechanical best guess instead). At most MAX_REBUILDS model rebuilds per episode.

Zero cost when nothing moves: no model call, and the per-step detection runs only on the front frame.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "videoplacebutton"))

from perception import detect_regions  # noqa: E402

OFF = 0.02         # m; a detection farther than this from every place is off its place (as in the tracker)
QUIET = 8          # steps without motion (and every disk accounted for) that close a motion window
QUIET_MAX = 40     # steps without motion that close it even if some disk stays unaccounted for
PRE = 4            # steps kept before the first off-place detection (the window's start)
TAKEN = 0.02       # m; a place is occupied when a full-size disk is detected within this distance
# Measured on the three released demonstrations (work/v2/jitter.py): a static disk is detected at the same xy
# in every frame (max deviation 0.0000 m over 3061 detections of the executions); disks in transit in the
# conditioning videos moved 0.009 m (10th percentile) / 0.014 m (median) per frame, less than 0.005 m in 0.5 %
# of the frames. An off-place detection within STILL of an anchor is standing, otherwise moving.
STILL = 0.005
SEEN = 3           # a new spot counts as standing when detected in at least this many of the last QUIET frames
MISS = 2           # frames of the motion span in which a target seen standing may go undetected (detector drop-outs)
# Surface height at a place centre (median of a 5x5 depth patch; work/v2/surf.py on the demonstration executions):
# 0.0085-0.0090 m on every detected disk (1027), 0.0013 m median on bare table. A place whose disk is not
# detected (partly covered by the arm) still shows the disk top; a place showing the table is vacated.
DISK_SURF = (0.006, 0.012)
TABLE_SURF = 0.0045
# Steps the place stage needs: from the grasp to the end of the episode took at most 126 steps in 53 successful
# rollouts (50 original RoboMME episodes through the Plus pipeline and 3 Plus training starts; median 45,
# work/v2/place_steps.py). A hold may last until RESERVE steps before the step limit.
RESERVE = 130
MAX_REBUILDS = 3   # model rebuilds per episode; later unreadable windows keep the mechanical best guess


def disk_detections(rgb, depth, ext):
    """Full-size disks in one front frame: list of {"xy", "px"} (as in the demonstration tracker)."""
    import place_tracks as pt
    regs = detect_regions(rgb, depth, ext)
    return [d for d in pt.merge_fragments([r for r in regs if pt.is_disk(r)], ext) if d["px"] >= pt.DISK_MIN_PX_NORM]


class DiskPlaceMonitor:
    """Checks the premise "disks stay on their compiled places" and resolves breaks.

    Args:
        target_xy: compiled position of the target disk.
        other_xy: compiled positions of the other disks.
        rebuild: optional callable(frames, places, target_index, info) -> new target xy or None (model rebuild).
        log: optional callable for log lines.
        step_limit: the episode's control step limit (bounds every hold); None: holds are bounded by QUIET_MAX
            and a fixed 3 * QUIET_MAX after the window opens.
    """

    def __init__(self, target_xy, other_xy, rebuild=None, log=None, step_limit=None, trace=None):
        self.places = np.array([target_xy] + list(other_xy), dtype=float)[:, :2]
        self.n = len(self.places)                 # number of disks
        self.target = 0                           # index of the place the target disk stands on
        self.rebuild, self.log = rebuild, log
        self.trace = trace                        # optional callable(dict): per-step detections and readings
        self.step_limit = step_limit
        self.pre, self.win = [], None             # recent frames; frames of the open window
        self.quiet, self.anchors, self.deadline, self.last_motion = 0, [], None, None
        self.final = False                        # after a deadline escalation: no more holds
        self.changed = False
        self.breaks, self.resolutions, self.model_rebuilds = 0, [], 0

    @property
    def open(self) -> bool:
        return self.win is not None

    @property
    def target_xy(self):
        return self.places[self.target].copy()

    def _deadline(self, step):
        if self.step_limit is None:
            return step + 3 * QUIET_MAX
        d = int(self.step_limit) - RESERVE
        if d <= step + QUIET:                     # a late break: one short look, then escalate
            d = min(step + QUIET, int(self.step_limit) - 1)
        return d

    def observe(self, o) -> list:
        """Check one frame. Returns event strings; `changed` tells whether the target or the layout changed."""
        self.changed = False
        if self.final:
            return []
        dets = disk_detections(o.rgb, o.depth, o.extrinsic)
        off = [d for d in dets if np.min(np.linalg.norm(self.places - d["xy"], axis=1)) > OFF]
        if self.trace is not None:
            self.trace({"step": int(o.step), "dets": [[round(float(d["xy"][0]), 4), round(float(d["xy"][1]), 4),
                                                       round(float(d["px"]), 1)] for d in dets],
                        "off": len(off), "open": self.win is not None, "quiet": int(self.quiet),
                        "target": self.target_xy.round(4).tolist()})
        frame = {"step": o.step, "dets": dets, "depth": np.asarray(o.depth, dtype=np.float32).squeeze().copy(),
                 "rgb": o.rgb, "ext": o.extrinsic, "p": o.p.copy(), "finger": o.finger}
        if self.win is None:
            if not off:
                self.pre = (self.pre + [frame])[-PRE:]
                return []
            self.breaks += 1
            self.win, self.pre = self.pre + [frame], []
            self.quiet, self.last_motion = 0, o.step
            self.anchors = [{"xy": d["xy"].copy(), "hits": [o.step]} for d in off]
            self.deadline = self._deadline(o.step)
            return [f"premise broken: a disk off its place at ({off[0]['xy'][0]:+.3f},{off[0]['xy'][1]:+.3f}); "
                    f"holding the release until the disks settle (at the latest until step {self.deadline})"]
        self.win.append(frame)
        moved = False
        for d in off:
            a = min(self.anchors, key=lambda a: np.linalg.norm(a["xy"] - d["xy"]), default=None)
            if a is not None and np.linalg.norm(a["xy"] - d["xy"]) < STILL:
                a["hits"].append(o.step)
            else:
                self.anchors.append({"xy": d["xy"].copy(), "hits": [o.step]})
                moved = True
        self.anchors = [a for a in self.anchors if o.step - a["hits"][-1] <= QUIET_MAX]
        if moved:
            self.quiet, self.last_motion = 0, o.step
        else:
            self.quiet += 1
        if self.quiet >= QUIET and self._accounted(o.step):
            return self._resolve("settled")
        if self.quiet >= QUIET_MAX:
            return self._resolve("settled (some disk unaccounted for)")
        if o.step >= self.deadline:
            return self._resolve("deadline")
        return []

    def _standing(self, step):
        return [a for a in self.anchors if sum(1 for h in a["hits"] if h > step - QUIET) >= SEEN]

    @staticmethod
    def _surface(f, xy):
        """Height above the table at world xy in frame f (median of a 5x5 depth patch), or None if not visible."""
        from perception import K_DEFAULT, project
        ext = np.asarray(f["ext"], dtype=float)
        R, tv = ext[:, :3], ext[:, 3]
        u, v = project(np.array([xy[0], xy[1], 0.009]), ext)
        u, v = int(round(u)), int(round(v))
        dep = f["depth"]
        h, w = dep.shape[:2]
        if not (2 <= u < w - 2 and 2 <= v < h - 2):
            return None
        vs, us = np.mgrid[v - 2:v + 3, u - 2:u + 3]
        d = dep[v - 2:v + 3, u - 2:u + 3].astype(float) / 1000.0
        cam = np.stack([(us - K_DEFAULT[0, 2]) / K_DEFAULT[0, 0] * d, (vs - K_DEFAULT[1, 2]) / K_DEFAULT[1, 1] * d, d], -1)
        z = ((cam - tv) @ R)[..., 2][d > 0]
        return float(np.median(z)) if len(z) else None

    def _place_states(self, recent):
        """Per place over the given frames: occupied (disk detected), present (disk top seen, disk not detected:
        partly covered), vacated (bare table seen) or hidden (covered in every frame)."""
        states = []
        for p in self.places:
            if any(np.linalg.norm(d["xy"] - p) < TAKEN for f in recent for d in f["dets"]):
                states.append("occupied")
                continue
            zs = [z for z in (self._surface(f, p) for f in recent) if z is not None]
            if any(DISK_SURF[0] <= z <= DISK_SURF[1] for z in zs):
                states.append("present")
            elif any(z < TABLE_SURF for z in zs):
                states.append("vacated")
            else:
                states.append("hidden")
        return states

    def _accounted(self, step) -> bool:
        """Every disk is seen in the last QUIET steps: on a place (detected or its top seen) or on a standing spot."""
        states = self._place_states(self.win[-QUIET:])
        return sum(s in ("occupied", "present") for s in states) + len(self._standing(step)) >= self.n

    def _layout(self, win):
        """Occupied, hidden and vacated places and standing new spots, from the last QUIET frames of the window."""
        import place_tracks as pt
        states = self._place_states(win[-QUIET:])
        occ = pt.make_occluded([f["depth"] for f in win], np.asarray(win[-1]["ext"], dtype=float))
        occupied = [s in ("occupied", "present") for s in states]
        hidden = [s == "hidden" for s in states]
        vacated = [s == "vacated" for s in states]
        spots = [a["xy"].copy() for a in self._standing(win[-1]["step"])]
        return occupied, hidden, vacated, spots, occ

    def _bare(self, f, xy) -> bool:
        """Bare table at world xy in frame f: no disk detected there and the depth shows the table surface."""
        if any(np.linalg.norm(d["xy"] - xy) < TAKEN for d in f["dets"]):
            return False
        z = self._surface(f, xy)
        return z is not None and z < TABLE_SURF

    def _bare_runs(self, win, xy) -> int:
        """Separate times the place at xy was seen as bare table (runs split only by a disk detected there)."""
        runs, state = 0, None
        for f in win:
            if self._bare(f, xy):
                if state != "bare":
                    runs += 1
                state = "bare"
            elif any(np.linalg.norm(d["xy"] - xy) < TAKEN for d in f["dets"]):
                state = "occupied"
        return runs

    def _resolve(self, why) -> list:
        import place_tracks as pt
        win, self.win = self.win, None
        step = win[-1]["step"]
        occupied, hidden, vacated, spots, occ = self._layout(win)
        # The target's own evidence over the motion span (window start to the last motion frame): frames in which
        # it is detected standing on its place, and places seen as bare table in some frame (a disk left them).
        span = [f for f in win if f["step"] <= self.last_motion] or win
        t0 = self.target
        n_static = sum(any(np.linalg.norm(d["xy"] - self.places[t0]) < STILL for d in f["dets"]) for f in span)
        bare_seen = [any(self._bare(f, p) for f in win) for p in self.places]
        wins = pt.exchange_windows([f["dets"] for f in win], self.places, 0, occ)
        pairs = [pr["places"] for w in wins for pr in w["pairs"] if pr.get("exchange")]
        # A motion of a pair that is not an exchange counts only with mirrored support in at least 5 frames (the
        # exchange threshold of the tracker); weaker readings are detection noise (e.g. a disk partly hidden by
        # the arm, whose visible part is off its place).
        other = [pr["places"] for w in wins for pr in w["pairs"] if not pr.get("exchange") and not pr.get("continued")
                 and pr["strong_frames"] + pr.get("carried_strong", 0) >= 5]
        unexplained = sum(w["unexplained"] for w in wins)
        before_xy, before = self.target_xy, self.target
        t = self.target
        for i, j in pairs:
            t = j if t == i else (i if t == j else t)
        n_hidden_with_disk = self.n - sum(occupied) - len(spots)
        all_hidden_kept = n_hidden_with_disk == sum(hidden)
        in_other = any(t0 in pr for pr in other)
        in_exchange = any(t0 in pr for pr in pairs)
        exchanged = {i for pr in pairs for i in pr}
        seen_standing = n_static >= len(span) - MISS and not bare_seen[t0]
        # Places emptied during the window and refilled by the close without an exchange that explains it.
        refilled = [i for i in range(len(self.places)) if bare_seen[i] and i not in exchanged and not vacated[i]]
        # New layout: every place not visibly vacated, plus the standing new spots.
        keep = [i for i in range(len(self.places)) if not vacated[i]]
        rec = {"steps": [win[0]["step"], step], "why": why, "exchanges": pairs, "other": len(other),
               "unexplained": unexplained, "occupied": int(sum(occupied)), "hidden": int(sum(hidden)),
               "vacated": int(sum(vacated)), "new_spots": [s.round(3).tolist() for s in spots],
               "target_before": before_xy.round(3).tolist(),
               "target_seen_standing": [int(n_static), len(span)], "target_place_seen_bare": bool(bare_seen[t0]),
               "places_seen_bare": [i for i in range(len(self.places)) if bare_seen[i]], "refilled": refilled,
               "places": self.places.round(3).tolist(), "target_index": int(t0)}
        # The same readings close a window at its deadline (on the frames so far); only an undecided window goes
        # to the model.
        new_xy, by = None, None
        target_kept = occupied[t0] or (hidden[t0] and all_hidden_kept)
        if in_other:
            pass                                    # a well-supported non-exchange motion of the target: model
        elif in_exchange and not (refilled and self._bare_runs(win, self.places[t]) > sum(t in pr for pr in pairs)):
            new_xy, by = self.places[t], "exchange reading"
        elif in_exchange:
            pass                                    # an exchange of the target and an unexplained refill: model
        elif seen_standing:
            new_xy, by = self.places[t0], "target seen standing on its place"
        elif not bare_seen[t0] and target_kept and not refilled and not other and not spots and not any(vacated):
            new_xy, by = self.places[t0], "layout reading (target hidden, all motion explained by other exchanges)"
        elif bare_seen[t0] and not other and vacated[t0] and len(spots) == 1 and sum(vacated) == 1 \
                and all_hidden_kept and not refilled:
            new_xy, by = spots[0], "layout reading (single relocation of the target disk)"
        ev = []
        if new_xy is None:
            # Model rebuild on the kept frames (or, without one or without a confident answer, the mechanical best
            # guess: the target place if bare table was never seen there in the window, else a single new spot).
            guess = spots[0] if (bare_seen[t0] and len(spots) == 1) else self.places[t]
            if self.rebuild is not None and self.model_rebuilds < MAX_REBUILDS:
                self.model_rebuilds += 1
                last = next((k for k, f in enumerate(win) if f["step"] >= self.last_motion), len(win) - 1)
                frames = win[:min(len(win), last + QUIET + 1)]
                if frames[-1] is not win[-1]:
                    frames = frames + [win[-1]]          # the reply refers to the current frame's region table
                info = {"why": why, "occupied": [self.places[i].tolist() for i in range(len(self.places)) if occupied[i]],
                        "hidden": [self.places[i].tolist() for i in range(len(self.places)) if hidden[i]],
                        "vacated": [self.places[i].tolist() for i in range(len(self.places)) if vacated[i]],
                        "new_spots": [s.tolist() for s in spots], "exchanges": pairs,
                        "target_seen_standing": [int(n_static), len(span)],
                        "target_place_seen_bare": bool(bare_seen[t0]),
                        "refilled": [self.places[i].tolist() for i in refilled]}
                ans = self.rebuild(frames, self.places.copy(), before, info)
                new_xy, by = (np.asarray(ans, dtype=float)[:2], "model rebuild") if ans is not None else \
                    (guess, "model rebuild failed or not confident: mechanical best guess")
            else:
                new_xy, by = guess, "mechanical best guess (no rebuild available)"
        # Install the new layout; the target is the layout entry nearest to new_xy (within 3 cm) or new_xy itself.
        layout = [self.places[i] for i in keep] + list(spots)
        k = int(np.argmin([np.linalg.norm(p - new_xy) for p in layout])) if layout else -1
        if k < 0 or np.linalg.norm(layout[k] - new_xy) > 0.03:
            layout.append(np.asarray(new_xy, dtype=float))
            k = len(layout) - 1
        layout_changed = len(layout) != len(self.places) or any(
            np.min(np.linalg.norm(self.places - p, axis=1)) > 1e-6 for p in layout)
        self.places, self.target = np.array(layout, dtype=float), k
        rec.update(by=by, target_after=self.target_xy.round(3).tolist())
        self.resolutions.append(rec)
        if self.trace is not None:
            self.trace({"step": int(step), "resolution": rec})
        moved = float(np.linalg.norm(self.target_xy - before_xy))
        self.changed = moved > 1e-6 or layout_changed
        ev.append(f"disks {why} after {len(win)} frames: {by}; exchanges {[(i + 1, j + 1) for i, j in pairs]}, "
                  f"{len(other)} other pairs, {sum(vacated)} places vacated, {len(spots)} new spots; target disk "
                  f"{'moved to ' + str(self.target_xy.round(3).tolist()) if moved > 1e-6 else 'stayed'}")
        if why == "deadline":
            self.final = True
            ev.append("hold deadline reached: the field stops holding for the rest of the episode")
        self.anchors = []
        return ev

    def ledger(self) -> dict:
        return {"breaks": self.breaks, "resolutions": self.resolutions, "model_rebuilds": self.model_rebuilds}
