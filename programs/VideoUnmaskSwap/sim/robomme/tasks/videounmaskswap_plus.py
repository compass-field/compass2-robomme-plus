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
from tasks.safe_field import policy_stage_at as policy_stage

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
MAX_ASKS = 3            # look-and-answer calls per episode (lost targets, verifications after failed grasps)
FAIL_VERIFY = 3         # failed attempts on one target (empty closures, wrong grasps, slips) before it is re-perceived
                        # and verified and the grasp approach changes
NOPROG = 260            # steps in a pick stage without a grasp attempt that count as a failed round (clean
                        # original episodes: the first close can come ~190 steps after the pick starts)
VERIFY_ROUNDS = 3       # verifications per target
VERIFY_STEPS = 120      # steps per remaining target below which a verification skips its look (a pick takes ~100)
LOWER = 0.004           # m; approach 1 grasps this much lower than the default grasp height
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
                 log=None, trace=None, resolve=None, ask=None, **kw):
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
        self.ask = ask                  # callable(field, key, reason, o) -> xy or None (look-and-answer model call)
        self.n_asks = 0
        self.fails = {}                 # target key -> failed attempts
        self.rounds = {}                # target key -> verifications done
        self.approach = {}              # target key -> grasp approach index (0 default, 1 field grasp lower, 2 re-handoff)
        self._verify = None             # target key whose verification runs when the current look ends
        self.asked = []                 # look-and-answer records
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
                   recovered={str(k): v for k, v in self.recovered.items()}, rebuilds=self.n_rebuilds,
                   asks=self.asked, fails={str(k): v for k, v in self.fails.items()},
                   approach={str(k): v for k, v in self.approach.items()})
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

    def _ask(self, k, reason, o, ev, kind="lost") -> bool:
        """Look-and-answer check (runner's ask) for target k. The runner returns the container to use: the model's
        when it is confident enough to override the tracker (kind "lost": medium, "verify": high), else the
        tracker's own. The target's identity moves to that container (the nearest track within 4 cm, else the
        target track is moved there)."""
        if self.ask is None or self.n_asks >= MAX_ASKS:
            return False
        self.n_asks += 1
        info = {}
        try:
            xy, info = self.ask(self, k, reason, o, kind)
        except Exception as exc:          # the call must never stop the episode
            self.events_pending.append(f"look-and-answer failed: {exc!r}")
            xy = None
        rec = {"step": o.step, "target": str(k), "reason": reason, "kind": kind, "info": info,
               "answer": None if xy is None else np.round(xy, 3).tolist()}
        self.asked.append(rec)
        self.premise["breaks"].append(dict(rec, kind="look-and-answer"))
        if xy is None:
            ev.append(f"look-and-answer for target {k} ({reason}): no answer")
            return False
        xy = np.asarray(xy, dtype=float)
        free = [t for t in self.tracker.tracks if not t.held]
        near = min(free, key=lambda t: float(np.linalg.norm(t.pos - xy))) if free else None
        tk = self.tracker.by_key[k]
        if near is not None and np.linalg.norm(near.pos - xy) < 0.04:
            if near is not tk:
                assign(self.tracker, k, near)
            near.pos, near.miss, near.vel = xy.copy(), 0, np.zeros(2)
            near.last_seen = o.step
            rec["track"] = str(near.key)
        else:
            tk.pos, tk.miss, tk.vel = xy.copy(), 0, np.zeros(2)
            tk.last_seen = o.step
            tk.ident = {k}
            rec["track"] = "moved"
        self.resolved[k] = "ask"
        ev.append(f"look-and-answer: target {k} is the container at {np.round(xy, 3).tolist()} ({reason})")
        self._changed = True
        return True

    def _recover_lost(self, o, ev):
        """Ladder for a target that stays unseen after LOST_LOOKS looks: model rebuild over the seen tracks near its
        last position, then a look-and-answer call on the current frame, then the nearest such track, then the
        policy."""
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
        elif self._ask(k, f"target unseen after {LOST_LOOKS} looks from the watch pose", o, ev):
            rec["how"] = "look-and-answer"
        elif cands and cands[0][0] < LOST_TAKE:
            c = cands[0][1]
            assign(self.tracker, k, self.tracker.by_key[c])
            rec["how"] = f"nearest: {c}"
            ev.append(f"lost target {k}: the nearest unclaimed seen track ({c}, {cands[0][0]:.3f} m) takes it")
        elif cands:
            # remembered guess (never the policy alone: it cannot know which container hides the cube): the
            # nearest unclaimed seen track to where the target was last, marked uncertain
            c = cands[0][1]
            assign(self.tracker, k, self.tracker.by_key[c])
            rec["how"] = f"remembered guess: {c}"
            ev.append(f"lost target {k}: remembered guess, the nearest unclaimed seen track ({c}, {cands[0][0]:.3f} m)")
        else:
            rec["how"] = "kept (look again)"
            ev.append(f"lost target {k}: no seen candidate; its own track is kept and the field looks again")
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
        self._step_now = o.step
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
                    # remembered information is needed: the model looks before the policy is left alone
                    if self._ask(k, f"target lost again after {self.recovered[k]}", o, ev):
                        self.recovered[k] = "look-and-answer"
                    else:
                        # remembered guess again (wider): the nearest unclaimed seen track at any distance
                        done = set(self.target_ids[:self.i])
                        last = self.tracker.pos(k)
                        cs = sorted((float(np.linalg.norm(t.pos - last)), t.key) for t in self.tracker.tracks
                                    if t.key != k and not t.held and t.miss == 0 and t.key not in done)
                        if cs:
                            assign(self.tracker, k, self.tracker.by_key[cs[0][1]])
                            ev.append(f"target {k} lost again: remembered guess {cs[0][1]} ({cs[0][0]:.3f} m)")
                            self.recovered[k] = f"remembered guess: {cs[0][1]}"
                    self.failed_looks[k] = 0
                else:
                    self._recover_lost(o, ev)
        if self.policy_mode is None:
            self._attempts(o, ev)
        if o.step % KEEP_EVERY == 0 and getattr(o, "rgb", None) is not None:
            self.kept.append((o.step, {"rgb": o.rgb, "wrist": getattr(o, "wrist", None), "extrinsic": o.extrinsic,
                                       "wrist_extrinsic": getattr(o, "wrist_extrinsic", None),
                                       "wrist_intrinsics": getattr(o, "wrist_K", None)}, self.tracker.snapshot()))
            if len(self.kept) > KEEP_N:
                self.kept.pop(0)
        return ev

    def _attempts(self, o, ev):
        """Failed attempts on the current target; after FAIL_VERIFY of them the target is re-perceived from the
        watch pose and verified (a look-and-answer call when its identity is in doubt), and the next attempts use
        another grasp approach (never the identical failing attempt again)."""
        if self._verify is not None and any(e.startswith("look ended") for e in ev):
            k, self._verify = self._verify, None
            t = self.tracker.by_key.get(k)
            doubt = (t is None or t.miss > 0 or self.tracker.ambiguous(k) or k in self.recovered
                     or self.resolved.get(k) is not None or getattr(self.tracker, "forced_start", False))
            how = "re-perceived (" + ("seen" if t is not None and t.miss == 0 else "unseen") + ")"
            # is it really the target's container? The tracker leads (the shared validation: still frames cannot
            # follow swaps; the model was wrong with confidence on a certain track). The model is asked only when the
            # identity is in doubt (unseen, ambiguous, recovered, model-resolved, forced start), and overrides only
            # with high confidence; a certain track keeps its identity and only the grasp approach changes.
            why = (f"{self.fails.get(k, 0)} failed grasp attempts or stalls on the container the tool tracks as this "
                   "target (its identity is in doubt); is it the right container?")
            if not doubt:
                how += ", identity certain (no call)"
            elif self._ask(k, why, o, ev, kind="verify"):
                how += ", look-and-answer"
            self.approach[k] = self.rounds.get(k, 0) % 3
            ev.append(f"verify target {k}: {how}; grasp approach {self.approach[k]} from now on")
            self.premise["breaks"].append({"step": o.step, "target": str(k), "kind": "verify after failed attempts",
                                           "how": how, "approach": self.approach[k]})
            if self.name in ("look", "pick"):
                self._go("pick")          # the base field left the look already; enter the pick with the new approach
            return
        if self.name not in ("pick", "look") or self.i >= len(self.target_ids):
            return
        k = self.key
        bad = sum(1 for e in ev if e.startswith("empty closure") or e.startswith("premise: the grasped container")
                  or (e.startswith("container ") and "no longer held" in e) or e.startswith("premise: TCP stalled"))
        if o.cmd_gripper < 0 or self.hold > 0:
            self._try_step = o.step
        if self.name == "pick" and o.step - getattr(self, "_try_step", o.step) > NOPROG:
            # no grasp attempt for NOPROG steps in the pick stage (the policy hovers or wanders): a failed round
            bad = max(bad, FAIL_VERIFY * (self.rounds.get(k, 0) + 1) - self.fails.get(k, 0))
            ev.append(f"premise: no grasp attempt on target {k} for {NOPROG} steps")
            self._try_step = o.step
        if not bad:
            return
        self.fails[k] = self.fails.get(k, 0) + bad
        r = self.rounds.get(k, 0)
        if self.fails[k] >= FAIL_VERIFY * (r + 1) and r < VERIFY_ROUNDS:
            self.rounds[k] = r + 1
            left = None if self.step_limit is None else self.step_limit - o.step
            if left is not None and left < VERIFY_STEPS * (len(self.target_ids) - self.i):
                # steps are short: no look, only the next approach (the cheapest path that can still finish)
                self.approach[k] = self.rounds[k] % 3
                ev.append(f"premise: {self.fails[k]} failed attempts on target {k}, {left} steps left: approach "
                          f"{self.approach[k]} without a look")
                self._go("pick")
                return
            self._verify = k
            self.premise["looks"] += 1
            ev.append(f"premise: {self.fails[k]} failed attempts on target {k}: look and verify")
            self._go("look")

    def _go(self, name, o=None):
        super()._go(name, o)
        if name == "pick":
            self._try_step = getattr(self, "_step_now", 0)
        if name == "pick" and self.approach.get(self.key, 0) == 1:
            # approach 1: the field grasps at once (following the target), a little lower than before
            from tasks.buttonunmaskswap_plus import FIELD_CONTACT
            if FIELD_CONTACT:
                self.level = 2
                self._field_grasp = {"phase": "descend"}
        elif name == "pick" and self.approach.get(self.key, 0) == 2:
            self.level = 1                # approach 2: the field brings the TCP to the grasp pose, the policy closes
            self._field_grasp = {"phase": "descend"}

    def grasp_height(self, k):
        g = super().grasp_height(k)
        return g - LOWER if self.approach.get(k, 0) == 1 else g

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
