"""Task field for RoboMME-Plus VideoUnmaskSwap (COMPASS2): uncover the containers hiding the named cubes, in order,
after a long video in which many identical containers wander.

What Plus changes against the original task (released demonstrations, work/ana/; no Plus task code read):
  - 7-10 cubes of 5-8 colours (colours repeat; distractor colours) under identical containers, three ordered steps
    ("... the container hiding the X cube, followed by the one hiding the Y cube, and finally the one hiding the Z
    cube"); a step may be "all containers hiding X cubes" (count not stated: 3 green in the easy demonstration);
  - conditioning video of ~756 frames: cubes until frame ~36, containers drop at ~37 and ALL wander (3.4 mm/step,
    >= 8 cm apart) to the end of the video AND ~65 steps into the execution, then stop;
  - a tall pillar (medium, hard) hides a wedge of the table from the front camera; the execution starts at TCP
    (-0.06, 0, 0.52), from where the wrist camera sees every container top-down.

Compiled before control (tools/videounmaskswap/vus_compile.py: one model call maps the instruction to inventory
numbers; the container tracker tools/videounmaskswap/plus_video.py has followed every container through the video
and is handed to this field, so the identities continue without a gap):
  target_keys: tracker keys (inventory numbers) in pick order; colours: their colour words for the stage prompts.

Stages: the stage set of the ButtonUnmaskSwap Plus field (tasks/buttonunmaskswap_plus.py) without the presses:
  watch    hold at the start pose (wrist camera sees the whole table) until the containers have been still for
           QUIET steps (or WAIT_MAX); the tracker follows them every step
  pick_i   target potential above target i's TRACKED container, bumps on the others, the policy grasps and lifts;
           follow mode while the target moves; retry ladder; grasp check against the tracks
  putdown_i field primitive: put the lifted container down on a free spot
  look     premise break (target unseen too long, identity merged with another track): back to the watch pose
Premise checks every step, no model calls. A target whose identity set is merged with other tracks when its pick
stage starts goes to `resolve` (the runner's model rebuild on a contact sheet of the frames around the merge) once;
without an answer the most likely track is used (as in ButtonUnmaskSwap).
"""
from __future__ import annotations

import numpy as np

from tasks.buttonunmaskswap_plus import ButtonUnmaskSwapPlusField
from tasks.safe_field import policy_stage

WIDE_HOLD = 0.0365      # finger opening up to which a closed gripper that has stopped holds a container across its
                        # diagonal (5 cm box: 0.0354; original ep15: fingers stopped at 0.0357 with the container lifted; the
                        # ButtonUnmaskSwap bound 0.034 missed it and the field never left the pick stage)
STOPPED = 0.0003        # m per step: fingers that change less than this have stopped closing
CLOSE_Z_MAX = 0.080     # TCP height above which the gripper term keeps the gripper open in a pick stage (grasps
                        # close at 0.052-0.072; original ep0: closures at 0.093 and 0.084 pushed the target away)
SPOT_ON = 0.035         # m; a track this close to the spot where the field put a completed container down is on it
SPOT_LEFT = 0.06        # m; a completed container's track this far from its spot has left it (identity swap, Plus
                        # easy start s2: a slipped grasp next to a completed container swapped the two tracks and the
                        # policy lifted the completed one)
LOST_LOOKS = 2          # looks that end with the target still unseen before the lost-target ladder runs
LOST_NEAR = 0.25        # m; seen tracks this close to the lost target's last position are rebuild candidates
LOST_TAKE = 0.12        # m; heuristic: the nearest unclaimed seen track this close takes the lost identity
MAX_REBUILDS = 3        # model rebuilds per episode (identity merges and lost targets together)
KEEP_EVERY = 3          # steps between kept frames (for a rebuild contact sheet)
KEEP_N = 100            # kept frames (the last 300 steps)


def pillars(front_regions):
    """Tall objects standing on the table in the front region table (the Plus pillar), as (xy, radius); the raised
    arm (high above the table) is not one."""
    occ = []
    for r in front_regions or []:
        if r["kind"] != "raised" or r["top_z"] <= 0.15 or r["centre"][0] <= -0.38:
            continue
        bottom = r["centre"][2] - 2 * r["half_extent"][2] if r["centre"][2] > r["top_z"] - 1e-3 else r["centre"][2] - r["half_extent"][2]
        if bottom > 0.05:
            continue
        occ.append((np.array(r["centre"][:2], dtype=float), max(r["half_extent"][:2]) + 0.03, float(r["top_z"])))
    return occ


def assign(tracker, key, track):
    """Make `track` the container of cube `key` (an identity resolved by the model): keys are swapped if needed."""
    old = tracker.by_key[key]
    if old is not track:
        old.key, track.key = track.key, key
        tracker.by_key[old.key] = old
        tracker.by_key[key] = track
    track.ident = {key}
    for t in tracker.tracks:
        if t is not track:
            t.ident.discard(key)
            if not t.ident:
                t.ident = {t.key}


class VideoUnmaskSwapPlusField(ButtonUnmaskSwapPlusField):
    """Task field of RoboMME-Plus VideoUnmaskSwap (see the module docstring).

    Args:
        tracker: The ContainerTracker that followed the containers through the video (keys: inventory numbers).
        target_keys: Tracker keys to uncover, in order.
        colours: Colour word of each target (stage prompts).
        instruction: The task instruction.
        home: TCP position at the start of control (the watch pose).
        front_regions: Front region table of the reset frame (pillar).
        step_limit, log, trace: As in ButtonUnmaskSwapPlusField.
        resolve: Optional callable(field, key, candidate keys) -> chosen track key or None (model rebuild).
        Other keyword options are passed to ButtonUnmaskSwapPlusField (wait_max, quiet, replan, look, ...).
    """

    def __init__(self, tracker, target_keys, colours, instruction, home, front_regions=None, step_limit=None,
                 log=None, trace=None, resolve=None, **kw):
        super().__init__({"buttons": [], "targets": [], "cubes": []}, [], instruction, front_regions=None,
                         step_limit=step_limit, log=log, trace=trace, **kw)
        self.events_pending = []
        self.check = []
        occ = pillars(front_regions)
        self.occluders = [(c, r) for c, r, _ in occ]
        self.occ_tops = [h for _, _, h in occ]
        self.tracker = tracker
        self.tracker.log = self.log
        self.tracker.occluders = list(self.occluders)
        self.target_ids = list(target_keys)
        self.colours = list(colours)
        self.watch_pose = np.asarray(home, dtype=float).copy()
        self.resolve = resolve
        self.resolved = {}
        self.kept = []                  # (step, frame dict, tracker snapshot) every KEEP_EVERY steps
        self.name = "watch"
        self.watch_since = None
        self.failed_looks = {}          # target key -> looks that ended with it unseen
        self.recovered = {}             # target key -> how its lost identity was recovered
        self.policy_mode = None         # reason the rest of the episode is the policy's (lost-target ladder exhausted)
        self.n_rebuilds = 0
        self._last_p = self.watch_pose.copy()
        self._stage = self._build()

    def ledger(self) -> dict:
        led = super().ledger()
        led.update(policy_mode=self.policy_mode, failed_looks={str(k): v for k, v in self.failed_looks.items()},
                   recovered={str(k): v for k, v in self.recovered.items()}, rebuilds=self.n_rebuilds)
        return led

    # ---- policy hand-over (last rung of every ladder)
    def stage(self):
        if self.policy_mode is not None:
            if self._stage is None or self._stage.name != "policy":
                self._stage = policy_stage(self._last_p, self.instruction)
            return self._stage
        return super().stage()

    def forced_plan(self, o):
        if self.policy_mode is not None:
            return None
        return super().forced_plan(o)

    def _to_policy(self, why, ev):
        self.policy_mode = why
        self._stage = policy_stage(self._last_p, self.instruction)
        self._changed = True
        self.premise["breaks"].append({"step": None, "target": str(self.key), "kind": "policy hand-over", "why": why})
        ev.append(f"{why}: the policy continues alone with the task instruction")

    def _rebuild(self, k, cands):
        """Model rebuild (runner's resolve), at most MAX_REBUILDS per episode; None if unavailable or not confident."""
        if self.resolve is None or self.n_rebuilds >= MAX_REBUILDS or len(cands) < 2:
            return None
        self.n_rebuilds += 1
        try:
            return self.resolve(self, k, cands)
        except Exception as exc:          # the rebuild must never stop the episode
            self.events_pending.append(f"rebuild failed: {exc!r}")
            return None

    def _recover_lost(self, o, ev):
        """Ladder for a target that stays unseen after LOST_LOOKS looks: model rebuild over the seen tracks near its
        last position, then the nearest such track, then the policy."""
        k = self.key
        last = self.tracker.pos(k)
        done = set(self.target_ids[:self.i])
        cands = sorted((float(np.linalg.norm(t.pos - last)), t.key) for t in self.tracker.tracks
                       if t.key != k and not t.held and t.miss == 0 and t.key not in done
                       and np.linalg.norm(t.pos - last) < LOST_NEAR)
        keys = [k] + [c for _, c in cands[:3]]
        rec = {"step": o.step, "target": str(k), "kind": "target lost", "candidates": [str(c) for c in keys]}
        choice = self._rebuild(k, keys)
        if choice is not None and choice != k and choice in self.tracker.by_key:
            assign(self.tracker, k, self.tracker.by_key[choice])
            rec["how"] = f"rebuild: {choice}"
            ev.append(f"lost target {k}: model rebuild chose the track of {choice}")
        elif choice == k:
            rec["how"] = "rebuild: kept"
            ev.append(f"lost target {k}: model rebuild kept its own (unseen) track")
        elif cands and cands[0][0] < LOST_TAKE:
            c = cands[0][1]
            assign(self.tracker, k, self.tracker.by_key[c])
            rec["how"] = f"nearest: {c}"
            ev.append(f"lost target {k}: the nearest unclaimed seen track ({c}, {cands[0][0]:.3f} m) takes it")
        else:
            rec["how"] = "policy"
            self.premise["breaks"].append(rec)
            self.recovered[k] = rec["how"]
            self._to_policy(f"target {k} lost (no rebuild answer, no track within {LOST_TAKE} m)", ev)
            return
        self.premise["breaks"].append(rec)
        self.recovered[k] = rec["how"]
        self.failed_looks[k] = 0

    def _holding(self, o) -> bool:
        prev, self._pf = getattr(self, "_pf", None), float(o.finger)
        if super()._holding(o):
            return True
        return (o.cmd_gripper < 0 and o.finger < WIDE_HOLD and prev is not None and abs(o.finger - prev) < STOPPED
                and o.finger > 0.006)

    def gripper(self, o, cmd):
        """The ButtonUnmaskSwap gripper term, and: no closing high above the containers in a pick stage."""
        cmd = super().gripper(o, cmd)
        if (self.name == "pick" and cmd < 0 and self.hold == 0 and self._field_grasp is None
                and o.p[2] > CLOSE_Z_MAX and o.cmd_gripper > 0):
            return 1.0
        return cmd

    def update(self, o) -> list:
        self._last_p = np.asarray(o.p, dtype=float).copy()
        if self.policy_mode is not None:
            self.tracker.observe(o, tcp=o.p, held_key=None)
            return []
        ev = super().update(o)
        if self.name == "pick" and self.i > 0:
            self._spot_check(o, ev)
        if self.name == "pick" and any(e.startswith("look ended") for e in ev) and self.tracker.unseen(self.key) > 0:
            k = self.key
            self.failed_looks[k] = self.failed_looks.get(k, 0) + 1
            if self.failed_looks[k] >= LOST_LOOKS:
                if k in self.recovered:
                    self._to_policy(f"target {k} lost again after {self.recovered[k]}", ev)
                else:
                    self._recover_lost(o, ev)
        if o.step % KEEP_EVERY == 0 and getattr(o, "rgb", None) is not None:
            self.kept.append((o.step, {"rgb": o.rgb, "wrist": getattr(o, "wrist", None), "extrinsic": o.extrinsic,
                                       "wrist_extrinsic": getattr(o, "wrist_extrinsic", None),
                                       "wrist_intrinsics": getattr(o, "wrist_K", None)}, self.tracker.snapshot()))
            if len(self.kept) > KEEP_N:
                self.kept.pop(0)
        return ev

    def _spot_check(self, o, ev):
        """Completed containers stay where the field put them down: a track sitting on such a spot while the
        completed container's track is elsewhere has the completed identity (keys swapped, no model call)."""
        for j in range(min(self.i, len(self.picks))):
            spot = self.picks[j].get("putdown_xy")
            c = self.target_ids[j]
            tc = self.tracker.by_key.get(c)
            if spot is None or tc is None or tc.held:
                continue
            spot = np.asarray(spot, dtype=float)
            if np.linalg.norm(tc.pos - spot) < SPOT_LEFT:
                continue
            on = [t for t in self.tracker.tracks if t is not tc and not t.held and t.miss == 0
                  and np.linalg.norm(t.pos - spot) < SPOT_ON]
            if len(on) != 1:
                continue
            other = on[0].key
            assign(self.tracker, c, on[0])
            ev.append(f"premise: track {other} sits on the put-down spot of completed container {c}, whose track left "
                      f"it: identities swapped ({other} is now at {np.round(tc.pos, 3).tolist()})")
            self.premise["breaks"].append({"step": o.step, "target": str(self.key), "kind": "completed spot swap",
                                           "completed": str(c), "other": str(other)})
            self._changed = True

    def _premise_check(self, o, ev, entering=False):
        k = self.key
        if self.resolve is not None and self.tracker.ambiguous(k) and k not in self.resolved:
            cands = [t.key for t in self.tracker.candidates(k)]
            ev.append(f"premise: target {k} identity merged with {cands}: model rebuild")
            choice = self._rebuild(k, cands)
            self.resolved[k] = choice
            self.premise["breaks"].append({"step": o.step, "target": str(k), "kind": "identity merged (rebuild)",
                                           "candidates": [str(c) for c in cands], "answer": None if choice is None else str(choice)})
            if choice is not None and choice in self.tracker.by_key:
                assign(self.tracker, k, self.tracker.by_key[choice])
                ev.append(f"rebuild: target {k} is the container tracked as {choice}")
        return super()._premise_check(o, ev, entering=entering)
