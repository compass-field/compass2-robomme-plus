"""Task field for RoboMME-Plus ButtonUnmaskSwap (COMPASS2): press both buttons early, follow every container, then
lift the containers hiding the named cubes in order, putting each one down before the next.

What Plus changes against the original task (released demonstrations, work/ana/; no Plus task code read):
  - 8-11 coloured cubes (colours may repeat) under identical containers; three ordered pickups ("First press both
    buttons once, then pick up the container hiding the X cube, followed by the one hiding the Y cube, and finally
    the one hiding the Z cube."); both presses must register before control step 180 (public rules);
  - every container wanders at once from step ~10 (median 3.3 mm/step; 2x in the medium variation) until ~250
    (easy/medium) or for the whole episode (hard: also while the robot picks);
  - a tall pillar (medium/hard) hides a wedge of the table from the front camera.

Compiled once before control (skills/sim/robomme/buttonunmaskswap/plus, one model call; ids of the wrist region
table of the reset frame, whose top-down view also covers what the pillar hides):
  {"buttons": [id, id], "targets": [ids in instruction order], "cubes": [every cube id], "notes": "..."}

Stages (field state z = (k, m)); the policy acts only in the pick stages:
  watch0   hold at the start pose while the containers come down (the tracker starts on the cubes)
  press    field primitive: fast move to each button, push the closed gripper down, come back up; each press is
           verified on the measured TCP (below PRESS_Z within PRESS_XY of the button) and repeated if missed. Both
           presses are done well before the deadline (they start ~10 steps after the containers came down).
  watch    hold at the watch pose (wrist camera sees the whole table top-down) until the containers have been
           still for QUIET steps, or until WAIT_MAX (they may never stop: the hard pattern)
  pick_i   target potential 5 cm above target i's TRACKED container (moved with it every step; the remaining plan
           is dropped when it moved by REPLAN), bumps on every other container, W_k a 6 cm cylinder in which the
           policy grasps and lifts; gripper term keeps the gripper open while low and away from the target;
           retry ladder (re-handoff at the grasp pose, then the field closes and lifts, both following the
           moving container). A grasp whose container is not the target (nearest track at the grasp) is released
           before any lift (premise check).
  putdown_i field primitive: carry the lifted container to the nearest free spot, lower it, open, rise
  look     premise break (the next target unseen for LOOK_UNSEEN steps or its identity set merged): rise to the
           watch pose until the target is seen again (at most LOOK_MAX steps); no model call
Premises checked every step without model calls: the target's track is seen (or coasting for less than
LOOK_UNSEEN steps); its identity is not merged with another track; the grasped container is the target.
"""
from __future__ import annotations

import re

import numpy as np

from field import Bump, Stage, Workspace
from tasks.common import FIELD_CONTACT
from tasks.plus_containers import ContainerTracker

CONT_TOP = 0.073            # container top height (demonstrations and original RoboMME)
CONT_HALF = 0.025           # container half width
APPROACH = 0.05             # hand-over height above the container top
MARGIN = 0.02
GRASP_Z = 0.064             # TCP height at which a container is grasped (original rollouts; demonstrations 0.061-0.064)
LIFT = 0.12                 # TCP rise above the grasp height counted as a lift
HOLD_MIN, HOLD_MAX = 0.006, 0.034
OPEN_MIN = 0.036
NEAR = 0.05
HOVER_MAX = 100
CARRY_MAX = 80
PRESS_Z = 0.0305            # TCP height counted as a press (demonstrations: the press registers between 0.031 and 0.026;
                            # Plus easy start 1: the button stopped the TCP at 0.028 and the push counted)
PRESS_NEAR = 0.034          # a push that got below this is never repeated: Plus fails on a second press of a button
PRESS_DOWN = 0.022          # TCP height the press primitive pushes to
PRESS_XY = 0.03
PRESS_DEADLINE = 180        # public rules: both presses must register before this control step
PRESS_COST = 45             # control steps one press takes from the watch pose (measured: ~35)
SHADOW_AHEAD = 25           # a press starts only if no container is (predicted) in the front camera's pillar shadow
                            # within this many steps: during a press the wrist camera sees only the button
FAST = 0.02                 # m per step of free-space field moves
SLOW = 0.008                # m per step near a button
WATCH = np.array([-0.05, 0.0, 0.35])   # wrist camera sees the whole table from here
QUIET = 20                  # steps without container motion = still
WAIT_MAX = 300              # stop waiting for stillness at this step
REPLAN = 0.015              # m of target motion that drops the remaining plan in a pick stage
LOOK_UNSEEN = 25            # steps a target may be unseen before a look
LOOK_MAX = 40
GUARD_UNSEEN = 20           # a later target unseen this long while the arm works low: look from the watch pose
GUARD_MAX = 2               # guard looks per pick (only while the TCP is high and not following:
                            # Plus hard start 5: looks during the follow let the target run away)
STALL_STEPS = 40            # no TCP motion this long in a pick without a grasp: look (start 5 stalled on IK failures)
FOLLOW_Z = 0.13             # TCP height of the follow mode, over the target's top
FOLLOW_ON = 0.0012          # m/step: a target faster than this is followed by the field
FOLLOW_OFF = 0.0005         # m/step: slower than this for STILL_N steps with the TCP within FOLLOW_XY: policy's turn
FOLLOW_XY = 0.01
STILL_N = 4
FREE_CLEAR = 0.085          # m from any container for a put-down spot
VU_PICK = "watch the video carefully, then pick up the container hiding the {c} cube"


def line(a, b, step=0.012):
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = max(int(np.ceil(np.linalg.norm(b - a) / step)), 1)
    return [a + (b - a) * k / n for k in range(1, n + 1)]


class ButtonUnmaskSwapPlusField:
    """Task field of RoboMME-Plus ButtonUnmaskSwap (see the module docstring)."""

    def __init__(self, compiled: dict, regions: list, instruction: str, front_regions=None, step_limit=None,
                 log=None, trace=None, press_start: int = 12, wait_max: int = WAIT_MAX, quiet: int = QUIET,
                 replan: float = REPLAN, look: bool = True, check_grasp: bool = True, putdown_by: str = "field"):
        self.instruction = instruction
        self.watch_pose = WATCH.copy()    # subclasses may watch from elsewhere
        self.log = log or (lambda m: None)
        self.trace = trace
        self.step_limit = step_limit
        reg = {r["id"]: r for r in regions}
        self.target_ids = [i for i in compiled["targets"] if i in reg]
        cube_ids = [i for i in compiled.get("cubes", []) if i in reg]
        for i in self.target_ids:
            if i not in cube_ids:
                cube_ids.append(i)
        cubes = {i: np.array(reg[i]["centre"][:2], dtype=float) for i in cube_ids}
        words = re.findall(r"hiding the (\w+) cube", instruction)
        self.colours = words if len(words) == len(self.target_ids) else [reg[i]["colour"] for i in self.target_ids]
        self.check = []
        if [reg[i]["colour"] for i in self.target_ids] != words:
            self.check.append(f"cross-check: instruction names {words}, compiled targets {self.target_ids} are "
                              f"{[reg[i]['colour'] for i in self.target_ids]}; the compiled decision is used")
        self.buttons = [np.array(reg[i]["centre"], dtype=float) for i in compiled["buttons"] if i in reg]
        occ = []
        for r in front_regions or []:
            if r["kind"] == "raised" and r["top_z"] > 0.15 and r["centre"][0] > -0.38:
                occ.append((np.array(r["centre"][:2], dtype=float), max(r["half_extent"][:2]) + 0.03))
        self.occluders = occ
        self.occ_tops = [float(r["top_z"]) for r in front_regions or []
                         if r["kind"] == "raised" and r["top_z"] > 0.15 and r["centre"][0] > -0.38]
        self.cam = None                 # front camera centre (world), from the first observation
        self.press_waits = 0
        self.tracker = ContainerTracker(cubes, occluders=occ, log=self.log)
        self.press_start, self.wait_max, self.quiet, self.replan = press_start, wait_max, quiet, replan
        self.use_look, self.check_grasp, self.putdown_by = look, check_grasp, putdown_by
        # state
        self.name = "watch0"
        self.i = 0
        self.pressed, self.press_log, self.press_tries = [], [], 0
        self.press_min = {}             # lowest TCP height seen over each button
        self._press_queue = None
        self.picks = []                 # per target: grasps, lift step, putdown spot
        self.revealed = []              # xy of cubes whose container was lifted
        self.premise = {"looks": 0, "look_steps": 0, "breaks": [], "wrong_grasps": 0}
        self.hold = self.hover = self.carry = 0
        self.level = self.exits = 0
        self.was_inside = False
        self.closed_seen = False
        self.empty_closures = 0
        self.grasp_z = None
        self.max_rise = 0.0
        self.held_key = None
        self._field_grasp = None        # state of a following field grasp (ladder)
        self._changed = False
        self._goal_xy = None
        self.watch_since = None
        self.look_since = None
        self.guard_looks = {}           # pick index -> guard looks spent
        self._tcp_hist = []
        self._pd_state = None
        self.following = False
        self.follow_steps = 0
        self._still_n = 0
        self.events_pending = list(self.check)
        self._stage = self._build()

    # ------------------------------------------------------------------ helpers
    @property
    def key(self):
        return self.target_ids[min(self.i, len(self.target_ids) - 1)]

    def _bumps(self, skip_key=None):
        out = []
        for t in self.tracker.tracks:
            if t.key == skip_key or t.held:
                continue
            c = np.array([t.pos[0], t.pos[1], CONT_TOP / 2])
            out.append(Bump(f"container{t.key}", c, np.array([CONT_HALF + MARGIN, CONT_HALF + MARGIN, CONT_TOP / 2 + 0.07])))
        return out

    def _build(self) -> Stage:
        if self.name == "pick":
            t = self.tracker.pos(self.key)
            goal = np.array([t[0], t[1], CONT_TOP + APPROACH])
            self._goal_xy = goal[:2].copy()
            return Stage(f"pick{self.i}", goal, [0.06] * 3, Workspace(goal, 0.06, 0.45, guard=0.5),
                         self._bumps(skip_key=self.key), prompt=VU_PICK.format(c=self.colours[self.i]), gripper=1.0,
                         transit_z=0.26)
        # field-only stages: the geometry is recorded, the policy is not queried
        goal = self.watch_pose.copy()
        return Stage(self.name, goal, [0.06] * 3, Workspace(goal, 0.06, 0.45), [], prompt=self.instruction, gripper=1.0)

    def _go(self, name, o=None):
        self.name, self._changed = name, True
        self.hold = self.hover = self.carry = 0
        self.level = self.exits = 0
        self.was_inside = self.closed_seen = False
        self._field_grasp = None
        self.following = False
        self._still_n = 0
        self._tcp_hist = []
        if name == "pick":
            self.max_rise = 0.0
        if name == "watch":
            self.watch_since = None
        if name == "look":
            self.look_since = None
        self._stage = self._build()

    def stage(self) -> Stage:
        return self._stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def ledger(self) -> dict:
        return {"stage": self._stage.name, "target_index": self.i, "targets": len(self.target_ids),
                "target_ids": self.target_ids, "colours": self.colours,
                "presses": self.press_log, "picks": self.picks, "premise": self.premise,
                "follow_steps": self.follow_steps, "press_waits": self.press_waits,
                "empty_closures": self.empty_closures, "ladder_level": self.level,
                "tracker": self.tracker.summary()}

    def _trace(self, o, extra=None):
        if self.trace is None:
            return
        d = {"step": o.step, "stage": self.name, "i": self.i, "tcp": np.round(o.p, 3).tolist(),
             "finger": round(float(o.finger), 4)}
        if self.tracker.started:
            k = self.key
            d.update(target=str(k), tpos=np.round(self.tracker.pos(k), 3).tolist(), tmiss=self.tracker.unseen(k),
                     tcands=[str(t.key) for t in self.tracker.candidates(k)])
            if o.step % 5 == 0:
                d["tracks"] = self.tracker.snapshot()
        d.update(extra or {})
        self.trace(d)

    # ------------------------------------------------------------------ predicates
    def on_decision(self, dec):
        if self.name != "pick" or self.hold > 0:
            return
        left = dec["reason"] == "leaves workspace" or (
            dec["reason"] == "potential increases" and self.was_inside and not dec["inside_workspace"])
        if not dec["accept"] and left:
            self.exits += 1
        self.was_inside = bool(dec["inside_workspace"]) or (self.was_inside and not dec["accept"])

    def before_query(self, o) -> list:
        return []

    def _holding(self, o) -> bool:
        """Gripper commanded closed with the fingers stopped on an object (subclasses may widen this)."""
        return o.cmd_gripper < 0 and HOLD_MIN < o.finger < HOLD_MAX

    def gripper(self, o, cmd):
        if self.name == "pick" and cmd < 0 and self.hold == 0 and self._field_grasp is None:
            if np.linalg.norm(o.p[:2] - self.tracker.pos(self.key)) > NEAR and o.p[2] < 0.11:
                return 1.0
        return cmd

    def update(self, o) -> list:
        ev, self.events_pending = self.events_pending, []
        n0 = len(self.tracker.events)
        holding = self._holding(o)
        if self.cam is None and getattr(o, "extrinsic", None) is not None:
            E = np.asarray(o.extrinsic, dtype=float)[:3]
            self.cam = -E[:3, :3].T @ E[:3, 3]
        self.tracker.observe(o, tcp=o.p, held_key=self.held_key)
        ev += self.tracker.events[n0:]
        if self.name == "watch0":
            if (self.tracker.started and o.step >= max(self.press_start, (self.tracker.start_step or 0) + 4)) or o.step >= 40:
                ev.append(f"press stage at step {o.step} (tracker started {self.tracker.started})")
                self._go("press")
        elif self.name == "press":
            for bi, b in enumerate(self.buttons):
                if np.linalg.norm(o.p[:2] - b[:2]) < PRESS_XY:
                    self.press_min[bi] = min(self.press_min.get(bi, 1.0), float(o.p[2]))
                if bi not in self.pressed and np.linalg.norm(o.p[:2] - b[:2]) < PRESS_XY and o.p[2] < PRESS_Z:
                    self.pressed.append(bi)
                    self.press_log.append({"button": bi, "step": o.step, "z": round(float(o.p[2]), 4), "by": "field"})
                    ev.append(f"button {bi} pressed at step {o.step} (z {o.p[2]:.3f})")
        elif self.name == "watch":
            if self.watch_since is None:
                self.watch_since = o.step
            still = self.tracker.started and not self.tracker.moving(o.step, self.quiet) and o.step - self.watch_since >= 10
            if still or o.step >= self.wait_max:
                ev.append(f"containers {'still' if still else 'still moving'} at step {o.step}: pick stage "
                          f"(last motion {self.tracker.last_motion})")
                self._premise_check(o, ev, entering=True)
        elif self.name == "look":
            if self.look_since is None:
                self.look_since = o.step
            self.premise["look_steps"] += 1
            k = self.key
            keys = self.target_ids[self.i:]
            seen = all(self.tracker.unseen(q) == 0 for q in keys)
            if (seen and o.step - self.look_since >= 6) or o.step - self.look_since >= LOOK_MAX:
                ev.append(f"look ended at step {o.step}: targets {keys} "
                          f"{'seen' if seen else 'not all seen: ' + str([q for q in keys if self.tracker.unseen(q)])}; "
                          f"target {k} at {np.round(self.tracker.pos(k), 3).tolist()}")
                self._go("pick")
        elif self.name == "pick":
            ev += self._update_pick(o, holding)
        elif self.name == "putdown":
            pass                                  # driven by forced_plan; ends in _finish_putdown
        self._trace(o)
        return ev

    def _premise_check(self, o, ev, entering=False):
        """Premise of the next pick: the target's track is seen recently and its identity is not merged."""
        k = self.key
        unseen = self.tracker.unseen(k)
        amb = self.tracker.ambiguous(k)
        if amb:
            br = {"step": o.step, "target": str(k), "kind": "identity merged",
                  "candidates": [str(t.key) for t in self.tracker.candidates(k)]}
            if not any(b.get("kind") == "identity merged" and b["target"] == str(k) for b in self.premise["breaks"]):
                self.premise["breaks"].append(br)
                ev.append(f"premise: target {k} identity merged with {br['candidates']}; the most likely track is used")
        later = [q for q in self.target_ids[self.i + 1:] if self.tracker.unseen(q) >= GUARD_UNSEEN]
        if self.use_look and (unseen >= LOOK_UNSEEN or later):
            self.premise["breaks"].append({"step": o.step, "target": str(k), "kind": "unseen", "steps": unseen,
                                           "later_unseen": [str(q) for q in later]})
            self.premise["looks"] += 1
            ev.append(f"premise: target {k} unseen for {unseen} steps, later targets unseen {later}: look")
            self._go("look")
        else:
            self._go("pick")

    def _update_pick(self, o, holding) -> list:
        ev = []
        k = self.key
        self.hold = self.hold + 1 if holding else 0
        tpos = self.tracker.pos(k)
        if self.hold == 0 and o.cmd_gripper > 0:
            # the target moves: follow it (drop the remaining plan when it moved by `replan`)
            if self._goal_xy is not None and np.linalg.norm(tpos - self._goal_xy) > self.replan:
                self._stage = self._build()
                if self._field_grasp is None:
                    self._changed = True
            # follow mode: while the target moves, the field keeps the TCP over it (the hard demonstration's
            # containers stopped once the TCP hovered within 1 cm above them, 3 of 3 grasps); the policy gets the
            # step once the target is still under the TCP
            if self._field_grasp is None and self.tracker.unseen(k) < 5:
                spd = float(np.linalg.norm(self.tracker.vel(k)))
                dxy = float(np.linalg.norm(o.p[:2] - tpos))
                # under a hovering gripper the top face is partly hidden: its centroid jitters by ~1.5 mm/step
                if not self.following and spd > (FOLLOW_ON if dxy > 0.015 else 0.0025):
                    self.following, self._still_n = True, 0
                    self._changed = True
                    ev.append(f"target {k} moves ({spd * 1000:.1f} mm/step): the field follows it at step {o.step}")
                elif self.following:
                    self.follow_steps += 1
                    self._still_n = self._still_n + 1 if (spd < FOLLOW_OFF and dxy < FOLLOW_XY) else 0
                    if self._still_n >= STILL_N:
                        self.following = False
                        self._changed = True
                        ev.append(f"target {k} still under the TCP at step {o.step} (xy {dxy:.3f}): policy's turn")
            later = [q for q in self.target_ids[self.i + 1:] if self.tracker.unseen(q) >= GUARD_UNSEEN]
            if (self.use_look and later and self._field_grasp is None and o.p[2] > 0.155 and not self.following
                    and self.guard_looks.get(self.i, 0) < GUARD_MAX):
                self.guard_looks[self.i] = self.guard_looks.get(self.i, 0) + 1
                self.premise["breaks"].append({"step": o.step, "target": str(k), "kind": "later target unseen",
                                               "later_unseen": [str(q) for q in later]})
                self.premise["looks"] += 1
                ev.append(f"premise: later targets {later} unseen for >= {GUARD_UNSEEN} steps during pick {self.i}: look")
                self._go("look")
                return ev
            # stall: the TCP has not moved for STALL_STEPS steps (IK failures, blocked policy): look
            self._tcp_hist.append(o.p.copy())
            if len(self._tcp_hist) > STALL_STEPS:
                self._tcp_hist.pop(0)
            stalled = (len(self._tcp_hist) == STALL_STEPS and self._field_grasp is None
                       and np.linalg.norm(self._tcp_hist[-1] - self._tcp_hist[0]) < 0.005
                       and max(np.linalg.norm(q - self._tcp_hist[0]) for q in self._tcp_hist) < 0.008)
            if self.use_look and (self.tracker.unseen(k) >= 2 * LOOK_UNSEEN or stalled):
                if stalled:
                    self.premise["breaks"].append({"step": o.step, "target": str(k), "kind": "stalled"})
                    self.premise["looks"] += 1
                    ev.append(f"premise: TCP stalled for {STALL_STEPS} steps at {np.round(o.p, 3).tolist()}: look")
                    self._go("look")
                    return ev
                self.premise["breaks"].append({"step": o.step, "target": str(k), "kind": "unseen in pick",
                                               "steps": self.tracker.unseen(k)})
                self.premise["looks"] += 1
                ev.append(f"premise: target {k} unseen for {self.tracker.unseen(k)} steps in the pick stage: look")
                self._go("look")
                return ev
        inside = bool(self._stage.workspace.contains(o.p))
        if o.cmd_gripper > 0:
            self.closed_seen = False
        elif o.finger <= HOLD_MIN and not self.closed_seen:
            self.closed_seen = True
            self.empty_closures += 1
            self.exits += 2
            ev.append(f"empty closure at z {o.p[2]:.3f}")
        self.hover = self.hover + 1 if (inside and o.cmd_gripper > 0) else 0
        if self.hold == 5:
            self.grasp_z = float(o.p[2])
            d = {t.key: float(np.linalg.norm(t.pos - o.p[:2])) for t in self.tracker.tracks if not t.held}
            near = min(d, key=d.get)
            who = ("policy", "policy at the grasp pose", "field")[self.level] if self._field_grasp is None else "field"
            rec = {"target": str(k), "step": o.step, "z": round(float(o.p[2]), 3), "by": who,
                   "xy_err": round(d[k], 3), "nearest": str(near), "nearest_d": round(d[near], 3)}
            if len(self.picks) <= self.i:
                self.picks.append({"target": str(k), "grasps": []})
            self.picks[self.i]["grasps"].append(rec)
            ev.append(f"holding at z {o.p[2]:.3f}: target {k} at {d[k]:.3f} m, nearest track {near} at {d[near]:.3f} m, by {who}")
            if self.check_grasp and o.p[2] < self.MIN_GRASP_Z:
                self.premise["wrong_grasps"] += 1
                self.premise["breaks"].append({"step": o.step, "target": str(k), "kind": "grasped below a container",
                                               "z": round(float(o.p[2]), 3)})
                ev.append(f"premise: holding at z {o.p[2]:.3f}, below any container (an uncovered cube): release")
                self._wrong = True
                self._changed = True
            elif self.check_grasp and near != k and d[k] > 0.035 and d[near] < 0.03:
                self.premise["wrong_grasps"] += 1
                self.premise["breaks"].append({"step": o.step, "target": str(k), "kind": "grasped another container",
                                               "nearest": str(near)})
                ev.append(f"premise: the grasped container is {near}, not the target {k}: release before lifting")
                self._wrong = True
                self._changed = True          # drop the policy's remaining chunk (it would lift)
            else:
                self._wrong = False
                self.held_key = k
                self.tracker.set_held(k, True, o.p[:2])
                self.revealed.append(tpos.copy())
        if self.hold >= 5 and not getattr(self, "_wrong", False):
            rise = float(o.p[2] - self.grasp_z)
            self.max_rise = max(self.max_rise, rise)
            self.carry += 1
            if rise > LIFT and "lift_step" not in self.picks[self.i]:
                self.picks[self.i]["lift_step"] = o.step
                ev.append(f"container {k} lifted (rise {rise:.3f}, z {o.p[2]:.3f}) at step {o.step}")
                if self.i < len(self.target_ids) - 1:
                    self._go("putdown")
                else:
                    self.name = "done"
                    self._changed = True
                return ev
        if self.hold == 0 and self.held_key is not None:
            # the container slipped out before the lift: it is a free track again at the TCP
            self.tracker.set_held(self.held_key, False, o.p[:2])
            ev.append(f"container {self.held_key} no longer held (finger {o.finger:.3f}) before the lift")
            self.held_key = None
        return ev

    # ------------------------------------------------------------------ primitives
    def in_shadow(self, xy) -> bool:
        """Is a container top at xy hidden from the front camera by a tall occluder (the pillar)?"""
        if self.cam is None or not self.occluders:
            return False
        q = np.array([xy[0], xy[1], CONT_TOP])
        for t in np.linspace(0.0, 1.0, 40)[1:-1]:
            pt = self.cam + t * (q - self.cam)
            for (c, r), top in zip(self.occluders, self.occ_tops):
                if pt[2] < top and np.linalg.norm(pt[:2] - c) < r - 0.01:
                    return True
        return False

    def press_clear(self, o):
        """Keys of containers that are, or are predicted to be, in the front camera's shadow during a press."""
        bad = []
        for t in self.tracker.tracks:
            if t.held:
                continue
            v = self.tracker.vel(t.key)
            if any(self.in_shadow(t.pos + v * k) for k in range(0, SHADOW_AHEAD + 1, 5)):
                bad.append(t.key)
        return bad

    def _hold(self, o, n=6, g=None):
        g = o.cmd_gripper if g is None else g
        return {"name": "hold still while the containers move", "points": [o.p.copy()] * n, "grippers": [g] * n}

    def _press_plan(self, o, b):
        above = np.array([b[0], b[1], 0.10])
        low = np.array([b[0], b[1], PRESS_DOWN])
        start = o.p.copy()
        pts = []
        if start[2] < 0.09:
            pts += line(start, [start[0], start[1], 0.10], FAST)
            start = pts[-1]
        pts += line(start, above, FAST) + line(above, low, SLOW) + [low] * 3 + line(low, [b[0], b[1], 0.09], 0.012)
        return {"name": "push the button", "points": pts, "grippers": [-1.0] * len(pts)}

    def _free_spot(self, o):
        cands = []
        for x in np.arange(-0.28, 0.13, 0.02):
            for y in np.arange(-0.24, 0.245, 0.02):
                p = np.array([x, y])
                if any(np.linalg.norm(p - b[:2]) < 0.11 for b in self.buttons):
                    continue
                if any(np.linalg.norm(p - c) < 0.075 for c in self.revealed):
                    continue
                if any(np.linalg.norm(p - oc[0]) < oc[1] + 0.05 for oc in self.occluders):
                    continue
                bad = False
                for t in self.tracker.tracks:
                    if t.held:
                        continue
                    fut = t.pos + t.vel * 25
                    if min(np.linalg.norm(p - t.pos), np.linalg.norm(p - fut)) < FREE_CLEAR:
                        bad = True
                        break
                if not bad:
                    cands.append(p)
        if not cands:
            return o.p[:2].copy()
        cands = np.array(cands)
        return cands[int(np.argmin(np.linalg.norm(cands - o.p[:2], axis=1)))]

    def _putdown_plan(self, o):
        spot = self._free_spot(o)
        z = max(float(o.p[2]), (self.grasp_z or GRASP_Z) + LIFT)
        carry = np.array([spot[0], spot[1], z])
        low = np.array([spot[0], spot[1], (self.grasp_z or GRASP_Z) + 0.008])
        up = np.array([spot[0], spot[1], 0.22])
        mv = line(o.p, carry, 0.012)
        dn = line(carry, low, 0.01)
        rel = [low] * 6
        rise = line(low, up, 0.015)
        self._spot = spot
        self.picks[self.i]["putdown_xy"] = np.round(spot, 3).tolist()
        return {"name": "put the container down on a free spot", "points": mv + dn + rel + rise,
                "grippers": [-1.0] * (len(mv) + len(dn)) + [1.0] * (len(rel) + len(rise))}

    def _finish_putdown(self, o):
        k = self.key
        self.tracker.set_held(k, False, self._spot)
        self.held_key = None
        self.picks[self.i]["putdown_step"] = o.step
        self.i += 1
        ev = [f"container {k} put down at {np.round(self._spot, 3).tolist()} at step {o.step}; next target {self.key}"]
        self.grasp_z = None
        self._premise_check(o, ev)
        return ev

    MIN_GRASP_Z = -1.0          # TCP height below which a hold is not a container (subclasses; off here)

    def grasp_height(self, k):
        """TCP height of the ladder's grasp on container k (subclasses lower it for a container on its side)."""
        return GRASP_Z

    def _follow_grasp(self, o, level):
        """Ladder primitive that follows a moving target: short descents re-aimed at the tracked container."""
        k = self.key
        st = self._field_grasp
        tp = self.tracker.pos(k) + self.tracker.vel(k) * 4
        GRASP_Z = self.grasp_height(k)
        if st["phase"] == "descend":
            above = np.array([tp[0], tp[1], CONT_TOP + APPROACH])
            grasp = np.array([tp[0], tp[1], GRASP_Z])
            if o.p[2] > above[2] + 0.01 and np.linalg.norm(o.p[:2] - tp) > 0.02:
                pts = line(o.p, above, 0.015)[:4]
            else:
                pts = line(o.p, grasp, 0.012)[:4]
                if np.linalg.norm(o.p - grasp) < 0.012:
                    st["phase"] = "close" if level == 2 else "handback"
            return {"name": "re-handoff at the grasp pose" if level == 1 else "field closes the gripper and lifts",
                    "points": pts, "grippers": [1.0] * len(pts)}
        if st["phase"] == "handback":
            self._field_grasp = None
            pts = [np.array([tp[0], tp[1], GRASP_Z])] * 4
            return {"name": "re-handoff at the grasp pose", "points": pts, "grippers": [1.0] * 4}
        if st["phase"] == "close":
            st["n"] = st.get("n", 0) + 1
            pts = [np.array([tp[0], tp[1], GRASP_Z])] * 4
            if st["n"] >= 3:
                st["phase"] = "lift"
            return {"name": "field closes the gripper and lifts", "points": pts, "grippers": [-1.0] * 4}
        top = o.p + [0, 0, LIFT + 0.03]
        pts = line(o.p, top, 0.012)
        self._field_grasp = None
        return {"name": "field closes the gripper and lifts", "points": pts, "grippers": [-1.0] * len(pts)}

    def forced_plan(self, o):
        """Field primitives of the current stage (None in a pick stage hands the step to the policy)."""
        if self.name == "watch0":
            return self._hold(o, 4)
        if self.name == "press":
            for bi in range(len(self.buttons)):
                if bi not in self.pressed and self.press_min.get(bi, 1.0) < PRESS_NEAR:
                    self.pressed.append(bi)
                    self.press_log.append({"button": bi, "step": o.step, "z": round(self.press_min[bi], 4),
                                           "by": "field (assumed: pushed to below PRESS_NEAR, not repeated)"})
                    self.log(f"  step {o.step}: button {bi} pushed to {self.press_min[bi]:.4f}: counted, not repeated")
            todo = [bi for bi in range(len(self.buttons)) if bi not in self.pressed]
            if not todo:
                self._go("watch")
                return {"name": "move to the watch pose", "points": line(o.p, self.watch_pose, FAST), "grippers": [1.0] * len(line(o.p, self.watch_pose, FAST))}
            self.press_tries += 1
            if self.press_tries > 2 * len(self.buttons) + 2:
                self.log(f"  presses not registered after {self.press_tries - 1} pushes: giving up")
                self._go("watch")
                return self._hold(o, 4, 1.0)
            # wait at the watch pose (the wrist camera sees the whole table) while a container is in, or heading
            # into, the front camera's pillar shadow; press anyway once the deadline needs it
            latest = PRESS_DEADLINE - PRESS_COST * len(todo) - 5
            bad = self.press_clear(o)
            if bad and o.step < latest:
                self.press_tries -= 1
                self.press_waits += 1
                if self.press_waits == 1 or self.press_waits % 20 == 0:
                    self.log(f"  step {o.step}: press waits, containers {bad} in the front camera's shadow (latest start {latest})")
                if np.linalg.norm(o.p - self.watch_pose) > 0.01:
                    pts = line(o.p, self.watch_pose, FAST)
                    return {"name": "wait at the watch pose", "points": pts[:6], "grippers": [-1.0] * len(pts[:6])}
                return self._hold(o, 2, -1.0)
            # nearer remaining button first
            bi = min(todo, key=lambda j: np.linalg.norm(o.p[:2] - self.buttons[j][:2]))
            return self._press_plan(o, self.buttons[bi])
        if self.name in ("watch", "look"):
            if np.linalg.norm(o.p - self.watch_pose) > 0.01:
                pts = line(o.p, self.watch_pose, FAST)
                return {"name": "move to the watch pose", "points": pts, "grippers": [1.0] * len(pts)}
            return self._hold(o, 4, 1.0)
        if self.name == "putdown":
            if self._pd_state is None:
                self._pd_state = "running"
                return self._putdown_plan(o)
            self._pd_state = None
            self.events_pending += self._finish_putdown(o)
            return self.forced_plan(o)
        if self.name == "done":
            return self._hold(o, 8, -1.0)
        # pick stage
        if getattr(self, "_wrong", False) and self.hold > 0:
            self._wrong = False
            up = o.p + [0, 0, 0.06]
            pts = [o.p.copy()] * 4 + line(o.p, up, 0.012)
            self.exits += 2
            return {"name": "release a container that is not the target", "points": pts, "grippers": [1.0] * len(pts)}
        if self._field_grasp is not None:
            return self._follow_grasp(o, self.level)
        if self.following and self.hold == 0:
            tp = self.tracker.pos(self.key) + self.tracker.vel(self.key) * 3
            aim = np.array([tp[0], tp[1], FOLLOW_Z])
            start = o.p.copy()
            pts = []
            if start[2] < FOLLOW_Z - 0.01 and np.linalg.norm(start[:2] - tp) > 0.03:
                pts += line(start, [start[0], start[1], FOLLOW_Z], 0.015)
                start = pts[-1]
            pts += line(start, aim, FAST)
            pts = (pts + [aim] * 3)[:3]
            return {"name": "follow the moving target container", "points": pts, "grippers": [1.0] * len(pts)}
        if self.hold >= 5:
            if self.carry >= CARRY_MAX and self.max_rise < LIFT:
                self.carry = 0
                top = o.p + [0, 0, LIFT + 0.02 - max(o.p[2] - self.grasp_z, 0)]
                pts = line(o.p, top)
                return {"name": "lift the held container", "points": pts, "grippers": [-1.0] * len(pts)}
            return None
        if self.hold > 0:
            return None
        if self.exits < (2 if self.level == 0 else 1) and self.hover < HOVER_MAX:
            return None
        self.exits, self.hover = 0, 0
        self.level = min(self.level + 1, 2 if FIELD_CONTACT else 1)
        self._field_grasp = {"phase": "descend"}
        return self._follow_grasp(o, self.level)
