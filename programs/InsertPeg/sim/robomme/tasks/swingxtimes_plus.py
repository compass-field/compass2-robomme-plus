"""Task field for RoboMME-Plus SwingXtimes: carry the named cube between the two targets, starting on the side the
instruction names, exactly the number of times it names, while the targets dodge; then put the cube down and press
the button.

Plus patterns (3 released demonstrations; work/ana/, no simulator start):
  - wording "pick up the <c> cube, move it to the <s1>-side target and then to the <s2>-side target, repeating this
    <s1>-to-<s2> swing motion <n> times, then put down the cube and press the button to stop"; n = 4-6, s1 right or
    left (original: always right first, 1-3 swings, "back and forth motion");
  - the robot starts high (TCP z 0.52; the wrist camera sees the whole table);
  - the targets dodge the approaching cube (medium / hard): ~6 cm in 4 steps, 0-4 times per visit, at least ~16 steps
    apart; a visit counts once the target has settled and the cube is over it (README: "visits count after target
    dodges settle"); a counted visit is drawn as red/white rings on a 1.5-2 mm higher disk for ~20-40 steps;
  - the expert carries the cube at TCP z 0.072-0.075 (easy 0.10), follows the dodging target and stays over it
    until the visit counts (13-22 steps after the last dodge), then leaves for the other target at once; after the
    last visit it rises to 0.17, carries the cube back to where it was picked, puts it down, and presses the button
    with closed fingers (the episode ends at the press);
  - medium: dark scene with moving coloured light spots (colours unreliable; depth is not affected).

Stages (field state z = (stage, ledger)):
  pick      policy: grasp the named cube (Compass1 hand-over 5 cm above it, Compass1 recovery ladder); the field
            approaches, re-localises the cube by depth before each query, limits the finger opening near the button.
  lift      field: raise the held cube to LIFT_Z (5-step hold verified first; the cube's offset in the hand measured).
  visit<i>  field (empty policy workspace, a channel stage on field.correction_path): carry the cube to CARRY_Z over
            the tracked target of visit i (sides alternate from the start side), around bumps on the other target,
            the other cubes and the button; follow the target when it dodges; stay over it. The visit is recorded when
            the field's record (cube over the settled target) is confirmed by vision: the target's highlight (red
            share or the 1.5-2 mm higher disk) after it was seen clear in this stage. Fallback without a highlight:
            the cube stayed within GEO_XY of a target that did not move for GEO_STILL steps.
  putdown   field: rise to TRANSIT_Z (cube above the landing height), carry the cube to a free spot (the pick spot if
            free), lower it to the table, open, rise.
  press     field: press the button with closed fingers; retried up to 3 times if the episode does not end.
  done      hold.
Premises checked every step without model calls: the target disk seen (else a look from above); the cube held
(fingers closing on nothing or opening during a carry -> pick again at the drop point, with the highlight of the
targets watched for a landing caused by the fall); the count (2n visits) before the put-down and the press.
"""
from __future__ import annotations

import traceback

import numpy as np

from field import Bump, Stage, Workspace, correction_path
from tasks.common import APPROACH, CUBE, FIELD_CONTACT, HOLD_MAX, HOLD_MIN, OPEN_MIN, PickRecovery, box_bump
from tasks.plus_disks import DiskTracker, highlight_reading

CARRY_Z = 0.075             # TCP height over a target (Plus expert medium / hard 0.072-0.075; cube centre ~0.077)
LIFT_Z = 0.11               # TCP height after the grasp, before the first carry
TRANSIT_Z = 0.17            # TCP height of the put-down carry (cube centre above the 0.12 m landing height)
LOOK_Z = 0.26               # TCP height of a look at a lost target
MOVE_STEP = 0.028           # m per commanded step of field carries (the arm follows ~60%: ~0.017 m/step, as the expert)
PLAN_N = 4                  # steps per field plan (re-planned with the tracked target)
ARM_AWAY = 0.10             # m (xy) from the target just visited beyond which its bump is armed
OTHER_DISK_HALF = (0.07, 0.07, 0.14)   # bump on the target not visited now (the cube stays > 4 cm from its centre)
LOW_HZ = 0.033              # half-height of the cube and button bumps while carrying
OFFSET_MAX = 0.02           # m; largest cube offset in the hand used for aiming
HL_NEAR = 0.05              # m; a highlight is the visit's only while the cube is this close to the target (xy)
HL_RED = 0.30               # red share of the ring pixels that is a highlight (demos 0.39-0.65; disco light <= 0.02)
HL_DZ = 0.0010              # m; disk-height rise that is a highlight (demos 1.5-2.0 mm) ...
HL_FRONT_Z = 0.0096         # ... to at least this front-view median (lit 10.0-10.5 mm, unlit 8.6-9.0 mm; pool runs)
HL_N = 30                   # ring pixels needed for a height reading
HL_CONFIRM = 2              # consecutive highlighted frames
GEO_XY = 0.012              # geometric fallback: cube within this of the target centre ...
GEO_STILL = 30              # ... the target still this many steps, the cube there as long (only after a side look)
RELOOK_N = 25               # steps over a still target without a highlight before a side look (the held cube and
                            # the gripper hide the disk's centre; a partial view can misplace it by 2-3 cm)
RELOOK_SHIFT = 0.08         # m; side-look offset of the gripper from the target, toward the table middle
RELOOK_Z = 0.12
RELOOK_AREA = 0.0038        # m^2 of disk seen that ends a side look
RELOOK_MAX = 14             # steps a side look lasts at most once there
PUT_CAP = 220               # steps after which an unfinished put-down goes on to the press
OPEN_STALL = 8              # steps without finger progress after which the release counts as done
LOST = 15                   # steps unseen after which the target is looked for from above
DROP_WATCH = 25             # steps a dropped cube's landing is watched for
PUT_CLEAR = (0.10, 0.07, 0.10)   # put-down spot clearance from the targets, other cubes, the button
BTN_NEAR, BTN_LOW, BTN_OPEN_G = 0.10, 0.08, 0.5   # partial opening near the button (PickHighlight Plus)
PRESS_DOWN = 0.020
PRESS_SLOW = 0.008
HOLD_N = 5
LIFT_STEP = 0.010


def _line(a, b, step):
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = max(int(np.ceil(np.linalg.norm(b - a) / step)), 1)
    return [a + (b - a) * k / n for k in range(1, n + 1)]


class SwingXtimesPlusField:
    """Field of SwingXtimes Plus. All perception is rules on the front and wrist RGB-D frames (no model call).

    Args:
        bind: {"colour", "n", "start", "cube_xy", "button_xy", "disks": {"right": xy, "left": xy}, "others": [xy]}
        instruction: the task instruction.
        step_limit: the episode's step limit (for the record).
        log, trace: callables for the run log and the premise trace.
    """

    def __init__(self, bind: dict, instruction: str, step_limit=None, log=None, trace=None, carry_z=CARRY_Z,
                 pick_prompt=None, geo_still=GEO_STILL):
        self.log = log or (lambda m: None)
        self.trace = trace or (lambda d: None)
        self.instruction = instruction
        self.step_limit = step_limit
        self.colour = bind.get("colour") or "red"
        self.N = max(1, int(bind.get("n") or 1))
        self.start = bind.get("start") if bind.get("start") in ("right", "left") else "right"
        other = "left" if self.start == "right" else "right"
        self.order = [self.start if i % 2 == 0 else other for i in range(2 * self.N)]
        self.cube = np.array([*np.asarray(bind["cube_xy"], dtype=float)[:2], CUBE])
        self.pick_xy = self.cube[:2].copy()
        b = bind.get("button_xy")
        self.button = None if b is None else np.array([*np.asarray(b, dtype=float)[:2], 0.035])
        self.others = [np.array([*np.asarray(x, dtype=float)[:2], CUBE]) for x in bind.get("others", [])]
        disks = dict(bind.get("disks") or {})
        for side, y in (("right", -0.2), ("left", 0.2)):
            if side not in disks:
                disks[side] = np.array([-0.1, y])
        ex = [] if self.button is None else [(self.button[:2], 0.05)]
        self.tracker = DiskTracker({k: np.asarray(v, dtype=float) for k, v in disks.items()}, exclude=ex)
        self.carry_z = carry_z
        self.geo_still = geo_still
        many = (f"pick up the {self.colour} cube, move it to the top of the right-side target, then move it to the top "
                f"of the left-side target, repeating this back-and-forth motion five times, finally press the button to stop")
        self.pick_prompt = pick_prompt or many
        self.recovery = PickRecovery()
        self.visits, self.grasps, self.drops, self.looks, self.primitives = [], [], [], [], []
        self.premise = {"breaks": [], "errors": 0, "button_open_caps": 0, "unconfirmed": 0}
        self.offset = np.zeros(2)
        self.grasp_z = None
        self.name, self.i = "pick", 0
        self._changed = False
        self.hold = 0
        self.empty = 0
        self.stage_steps = 0
        self.pending_drop = None
        self.last_held_xy = None
        self.empty_close = 0
        self.grasp_finger = 0.02
        self.pick_miss = 0
        self.phase = None
        self.press_tries = 0
        self.spot = None
        self._errors_logged = 0
        self._reset_visit()
        self._stage = self._build()

    # ------------------------------------------------------------------ helpers
    def _err(self, where):
        self.premise["errors"] += 1
        if self._errors_logged < 5:
            self._errors_logged += 1
            self.log(f"  field error in {where}: {traceback.format_exc()[-600:]}")

    def _reset_visit(self):
        self.armed = False
        self.hl_base = {}
        self.hl_clear = False
        self.hl_run = 0
        self.geo_n = 0
        self.vis_steps = 0
        self.nohl = 0
        self.relooks = 0
        self.relook = None

    def side(self):
        return self.order[self.i] if self.i < len(self.order) else self.order[-1]

    def _go(self, name, i=None):
        self.name = name
        if i is not None:
            self.i = i
        self._changed = True
        self.stage_steps = 0
        self.phase = None
        if name.startswith("visit"):
            self._reset_visit()
        self._open_best, self._open_stall = 0.0, 0
        if name == "pick":
            self.recovery.reset()
            self.hold = 0
        self._stage = self._build()

    def _cube_bumps(self, low):
        out = []
        for k, c in enumerate(self.others):
            bb = box_bump(f"cube{k}", c)
            if low:
                bb.half = np.array([bb.half[0], bb.half[1], LOW_HZ])
            out.append(bb)
        if self.button is not None:
            bb = box_bump("button", [self.button[0], self.button[1], 0.045], half_xy=0.025)
            if low:
                bb.half = np.array([bb.half[0], bb.half[1], LOW_HZ + 0.01])
            out.append(bb)
        return out

    def _disk_bump(self, side):
        t = self.tracker.pos(side)
        return Bump(f"{side}_target", np.array([t[0], t[1], 0.0]), np.array(OTHER_DISK_HALF))

    def _aim(self):
        t = self.tracker.pos(self.side())
        return np.array([t[0] - self.offset[0], t[1] - self.offset[1], self.carry_z])

    def _build(self) -> Stage:
        if self.name == "pick":
            goal = self.cube + [0, 0, APPROACH]
            bumps = self._cube_bumps(False)
            return Stage("pick", goal, [0.06] * 3, Workspace(goal, 0.06, 0.30), bumps, prompt=self.pick_prompt, gripper=1.0)
        if self.name.startswith("visit"):
            goal = self._aim()
            other = "left" if self.side() == "right" else "right"
            # the bump on the target just visited is armed only once the gripper has left it (armed at once, the
            # carry would start inside it and detour high)
            bumps = self._cube_bumps(True) + ([self._disk_bump(other)] if self.armed else [])
            return Stage(f"visit{self.i + 1}_{self.side()}", goal, [0.06] * 3, Workspace(goal, 0.0, 0.0), bumps,
                         prompt=self.pick_prompt, gripper=-1.0)
        goal = np.array([*(self.spot if self.spot is not None else self.pick_xy), TRANSIT_Z])
        if self.name == "press" and self.button is not None:
            goal = np.array([self.button[0], self.button[1], 0.10])
        return Stage(self.name, goal, [0.06] * 3, Workspace(goal, 0.0, 0.0), [], prompt=self.pick_prompt,
                     gripper=-1.0)

    def _move(self, o, goal, n=PLAN_N, step=MOVE_STEP, bumps=(), grip=-1.0, name="field carry"):
        """Field motion toward `goal`: n positions of the bounded descent on a stage whose target is `goal` and
        whose bumps are `bumps` (field.correction_path; a channel stage with an empty policy workspace)."""
        goal = np.asarray(goal, dtype=float)
        if np.linalg.norm(o.p - goal) < 0.002:
            pts = [goal.copy() for _ in range(n)]
        else:
            st = Stage(name, goal, [0.06] * 3, Workspace(goal, 0.0, 0.0), list(bumps), gripper=grip)
            path, _ = correction_path(st, o.p, n, max_step=step, budget=n * step)
            pts = [p for p in path]
        return {"name": name, "points": pts, "grippers": [grip] * len(pts)}

    def _is_other(self, xy, ref=None):
        """True if xy is one of the other cubes (and not nearer the reference position)."""
        for c in self.others:
            d = np.linalg.norm(np.asarray(xy)[:2] - c[:2])
            if d < 0.03 and (ref is None or d < np.linalg.norm(np.asarray(xy)[:2] - np.asarray(ref)[:2])):
                return True
        return False

    def _colour_match(self, o, dets):
        """The detections among `dets` whose colour reads as the named colour (dets without colour are looked up)."""
        try:
            from tasks.plus_cubes import cube_detections, hue_sat
            from plus_check import colour_of
            cols = cube_detections(o, button_xy=None if self.button is None else self.button[:2], colours=True)
            out = []
            for d in dets:
                c = [x for x in cols if x.get("col") is not None and np.linalg.norm(x["xy"] - d["xy"]) < 0.01]
                if c and colour_of(*hue_sat(c[0]["col"])) == self.colour:
                    out.append(d)
            return out
        except Exception:
            self._err("colour_match")
            return []

    def _find_dropped(self, o, centre=None):
        """Where the cube lies after it was lost: among the cube detections that are not one of the other cubes
        (named colour preferred when its colour reads), the one nearest `centre` (default: where the cube was last
        held); None if no cube is seen."""
        c = np.asarray(centre if centre is not None else (self.last_held_xy if self.last_held_xy is not None
                                                          else o.p[:2]), dtype=float)
        try:
            from tasks.plus_cubes import cube_detections
            dets = cube_detections(o, button_xy=None if self.button is None else self.button[:2])
            cand = [d for d in dets if not self._is_other(d["xy"])
                    and (self.button is None or np.linalg.norm(d["xy"] - self.button[:2]) > 0.03)]
            match = self._colour_match(o, cand) if cand else []
            cand = match or cand
            if cand:
                return np.asarray(min(cand, key=lambda d: np.linalg.norm(d["xy"] - c))["xy"], dtype=float)
        except Exception:
            self._err("find_dropped")
        return None

    def _relook_goal(self, side):
        t = self.tracker.pos(side)
        dy = RELOOK_SHIFT if t[1] < 0 else -RELOOK_SHIFT
        return np.array([t[0], t[1] + dy, RELOOK_Z])

    def _relook_step(self, o, side):
        r = self.relook
        g = self._relook_goal(side)
        if r["there"] is None and np.linalg.norm(o.p - g) < 0.015:
            r["there"] = o.step
        area = self.tracker.tracks[side].area
        if r["there"] is not None and ((self.tracker.unseen(side) == 0 and area >= RELOOK_AREA)
                                       or o.step - r["there"] >= RELOOK_MAX):
            self.log(f"  step {o.step}: side look done: {side} target at {np.round(self.tracker.pos(side), 3).tolist()} "
                     f"(area {area * 1e4:.0f} cm2)")
            self.relook = None
        elif o.step - r["k0"] > 80:
            self.relook = None

    def _free_spot(self, xy):
        rings = [self.tracker.pos(s) for s in ("right", "left")]
        def ok(p):
            return (all(np.linalg.norm(p - r) >= PUT_CLEAR[0] for r in rings)
                    and all(np.linalg.norm(p - c[:2]) >= PUT_CLEAR[1] for c in self.others)
                    and (self.button is None or np.linalg.norm(p - self.button[:2]) >= PUT_CLEAR[2]))
        xy = np.asarray(xy, dtype=float)
        if ok(xy) and -0.32 < xy[0] < 0.12 and abs(xy[1]) < 0.30:
            return xy
        best = None
        for x in np.arange(-0.30, 0.10, 0.01):
            for y in np.arange(-0.28, 0.285, 0.01):
                p = np.array([x, y])
                if ok(p):
                    d = float(np.linalg.norm(p - xy))
                    if best is None or d < best[0]:
                        best = (d, p)
        return xy if best is None else best[1]

    # ------------------------------------------------------------------ runtime interface
    def stage(self) -> Stage:
        return self._stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def ledger(self) -> dict:
        return {"stage": self._stage.name, "N": self.N, "start": self.start, "colour": self.colour,
                "visits": self.visits, "grasps": self.grasps, "drops": self.drops, "looks": self.looks,
                "premise": self.premise, "offset": np.round(self.offset, 4).tolist(),
                "disks": self.tracker.snapshot(), "primitives": self.primitives[-40:]}

    def gripper(self, o, cmd):
        """Gripper term: closed while the field carries the cube or presses; near the button a low gripper opens
        only partly (a fully open finger can press the cap)."""
        try:
            if self.name.startswith("visit") or self.name in ("lift", "press") or \
                    (self.name == "putdown" and self.phase in (None, "rise", "carry", "down")):
                return -1.0
            if self.button is not None and cmd > BTN_OPEN_G and o.p[2] < BTN_LOW and \
                    np.linalg.norm(o.p[:2] - self.button[:2]) < BTN_NEAR:
                self.premise["button_open_caps"] += 1
                return BTN_OPEN_G
        except Exception:
            self._err("gripper")
        return cmd

    def before_query(self, o) -> list:
        ev = []
        try:
            if self.name == "pick" and o.p[2] > self.cube[2] + 0.04:
                from tasks.plus_cubes import cube_detections
                dets = cube_detections(o, button_xy=None if self.button is None else self.button[:2], tcp=o.p)
                near = [d for d in dets if np.linalg.norm(d["xy"] - self.cube[:2]) < 0.06
                        and (self.button is None or np.linalg.norm(d["xy"] - self.button[:2]) > 0.03)
                        and not self._is_other(d["xy"], self.cube[:2])]
                if near and self.drops:
                    # after a drop the cube may lie beside another cube: keep the named colour when it is seen
                    match = self._colour_match(o, near)
                    near = match or near
                self.pick_miss = 0 if near else self.pick_miss + 1
                if not near and self.pick_miss >= 3:
                    # premise "the cube is where the pick aims" broken: look for it on the whole table
                    xy = self._find_dropped(o, centre=self.cube[:2])
                    self.pick_miss = 0
                    if xy is not None and np.linalg.norm(xy - self.cube[:2]) > 0.02:
                        self.premise["breaks"].append({"step": o.step, "kind": "cube not where the pick aims"})
                        ev.append(f"cube not seen near the pick goal for 3 queries: found at {np.round(xy, 3).tolist()}")
                        self.cube[:2] = xy
                        self._stage = self._build()
                        self.recovery.reset()
                        return ev
                if near:
                    best = min(near, key=lambda d: np.linalg.norm(d["xy"] - self.cube[:2]))
                    mv = float(np.linalg.norm(best["xy"] - self.cube[:2]))
                    if mv > 0.006:
                        self.cube[:2] = best["xy"]
                        self._stage = self._build()
                        if mv > 0.02:
                            ev.append(f"target cube re-localised by {mv:.3f} m")
        except Exception:
            self._err("before_query")
        return ev

    def on_decision(self, dec):
        try:
            if self.name == "pick":
                self.recovery.note(dec)
        except Exception:
            self._err("on_decision")

    # ------------------------------------------------------------------ transitions
    def update(self, o) -> list:
        ev = []
        try:
            ev = self._update(o)
        except Exception:
            self._err("update")
        return ev

    def _held(self, o):
        return o.cmd_gripper < 0 and HOLD_MIN < o.finger < HOLD_MAX

    def _highlight(self, o, side, near):
        """Update the highlight state of the visit's target; True once confirmed."""
        xy = self.tracker.pos(side)
        r = highlight_reading(o, xy)
        lit = False
        for cam, v in r.items():
            if v["n"] < 8 or v["z"] is None:
                continue
            red = v["red"] or 0.0
            if red >= HL_RED:
                lit = True
            if cam != "front" or v["n"] < HL_N:
                # disk height is a highlight cue in the front view only: the wrist median of a lit disk ranges
                # 8.0-10.0 mm, of an unlit one 7.1-8.2 mm (pool runs), too close to separate
                if red < 0.1 and v["n"] >= HL_N and cam == "wrist" and (r.get("front") or {}).get("n", 0) < HL_N:
                    self.hl_clear = True
                continue
            base = self.hl_base.get(cam)
            if red < 0.1 and v["z"] < HL_FRONT_Z - 0.0003:
                self.hl_base[cam] = v["z"] if base is None else min(base, v["z"])
                self.hl_clear = True
            base = self.hl_base.get(cam)
            if base is not None and v["z"] >= HL_FRONT_Z and v["z"] - base >= HL_DZ:
                lit = True
        self.hl_run = self.hl_run + 1 if (lit and self.hl_clear and near) else 0
        if self.vis_steps % 5 == 0 or lit:
            self.trace({"step": o.step, "stage": self._stage.name, "hl": r, "base": self.hl_base,
                        "clear": self.hl_clear, "near": near, "run": self.hl_run})
        return self.hl_run >= HL_CONFIRM, r

    def _update(self, o):
        ev = []
        self.stage_steps += 1
        tcp_low = o.p.copy()
        self.tracker.observe(o, tcp=tcp_low)
        held = self._held(o)
        self.hold = self.hold + 1 if held else 0
        if held and self.name != "pick" and o.finger <= self.grasp_finger + 0.002:
            self.last_held_xy = o.p[:2] + self.offset     # fingers at their grasp width: the cube is in the hand
        if o.step % 10 == 0:
            self.trace({"step": o.step, "stage": self._stage.name, "tcp": np.round(o.p, 4).tolist(),
                        "finger": round(float(o.finger), 4), "disks": self.tracker.snapshot()})
        # a dropped cube may have landed on a target: watch both highlights for a while
        if self.pending_drop is not None:
            side, k0 = self.pending_drop
            r = highlight_reading(o, self.tracker.pos(side))
            if any((v.get("red") or 0) >= HL_RED for v in r.values()):
                # logged only: a cube lying on a disk reads as red when it is red, and a fall is not a carried visit
                self.premise["breaks"].append({"step": o.step, "kind": f"red on the {side} target after a drop (not counted)"})
                self.pending_drop = None
            elif o.step - k0 > DROP_WATCH:
                self.pending_drop = None
        if self.name == "pick":
            # the policy closing on nothing near the cube counts as a failed attempt of the recovery ladder (the
            # ladder otherwise counts only departures from the workspace)
            if o.cmd_gripper < 0 and o.finger <= HOLD_MIN:
                self.empty_close += 1
                if self.empty_close == 5:
                    self.recovery.rejects += 1
                    self.premise["empty_closes"] = self.premise.get("empty_closes", 0) + 1
            else:
                self.empty_close = 0
            if self.hold >= HOLD_N:
                d_t = float(np.linalg.norm(o.p[:2] - self.cube[:2]))
                wrong = [c for c in self.others if np.linalg.norm(o.p[:2] - c[:2]) < 0.025] if d_t > 0.035 else []
                if wrong:
                    self.premise["breaks"].append({"step": o.step, "kind": "holding a cube that is not the target"})
                    ev.append("holding a cube that is not the target: release")
                    self.phase = "release_wrong"
                    return ev
                off = self.cube[:2] - o.p[:2]
                n = float(np.linalg.norm(off))
                self.offset = off if n <= OFFSET_MAX else off * OFFSET_MAX / n
                self.grasp_z = float(o.p[2])
                self.grasp_finger = float(o.finger)
                self.grasps.append({"step": o.step, "who": self.recovery.who, "offset": np.round(self.offset, 4).tolist(),
                                    "z": round(self.grasp_z, 4)})
                ev.append(f"grasped (finger {o.finger:.3f}, z {o.p[2]:.3f}, offset {np.round(self.offset, 3).tolist()}) "
                          f"by {self.recovery.who}")
                self._go("lift")
            return ev
        carrying = self.name.startswith("visit") or self.name == "lift" or \
            (self.name == "putdown" and self.phase in (None, "rise", "carry", "down"))
        if carrying:
            lost = o.finger > OPEN_MIN or (o.cmd_gripper < 0 and o.finger <= HOLD_MIN)
            self.empty = self.empty + 1 if lost else 0
            if self.empty >= 5:
                self.empty = 0
                self.drops.append({"step": o.step, "stage": self._stage.name, "xy": np.round(o.p[:2], 3).tolist()})
                ev.append(f"cube lost during {self._stage.name} (finger {o.finger:.3f}): pick again")
                self.premise["breaks"].append({"step": o.step, "kind": "cube lost while carrying"})
                if self.name.startswith("visit"):
                    self.pending_drop = (self.side(), o.step)
                xy = self._find_dropped(o)
                ref = self.last_held_xy if self.last_held_xy is not None else o.p[:2]
                self.log(f"  step {o.step}: dropped cube looked for near {np.round(ref, 3).tolist()} (last held): "
                         f"{None if xy is None else np.round(xy, 3).tolist()}")
                if xy is None:
                    xy = np.asarray(ref, dtype=float)
                self.cube = np.array([xy[0], xy[1], CUBE])
                self.after_drop = self.name
                self._go("pick")
                return ev
        if self.name == "lift":
            if o.p[2] >= LIFT_Z - 0.01:
                self._go("visit", self.i)
                ev.append(f"lifted: visit {self.i + 1}/{len(self.order)} on the {self.side()} target")
            return ev
        if self.name.startswith("visit"):
            if self.i >= len(self.order):
                self._go("putdown")
                return ev
            side = self.side()
            self.vis_steps += 1
            if not self.armed:
                other = "left" if side == "right" else "right"
                if np.linalg.norm(o.p[:2] - self.tracker.pos(other)) > ARM_AWAY:
                    self.armed = True
                    self._stage = self._build()
            t = self.tracker.pos(side)
            cube_xy = o.p[:2] + self.offset
            dxy = float(np.linalg.norm(cube_xy - t))
            # a visit is the carried cube's: the fingers must hold it at their grasp width (a falling or released
            # cube near the disk, or a red cube lying on it, is not a visit)
            near = dxy < HL_NEAR and o.p[2] < 0.12 and self._held(o) and o.finger <= self.grasp_finger + 0.004
            conf, r = self._highlight(o, side, near) if dxy < 0.12 else (False, None)
            still = self.tracker.still_steps(side)
            hover = dxy < GEO_XY and still >= 3 and o.p[2] < 0.10 and self.relook is None
            self.geo_n = self.geo_n + 1 if hover else 0
            self.nohl = self.nohl + 1 if (hover and not conf) else 0
            if self.relook is not None:
                self._relook_step(o, side)
            elif self.nohl >= RELOOK_N and still >= RELOOK_N and self.relooks < 3:
                self.relooks += 1
                self.relook = {"k0": o.step, "there": None}
                self.nohl = self.geo_n = 0
                self.premise["breaks"].append({"step": o.step, "kind": f"no highlight over the {side} target"})
                ev.append(f"no highlight after {RELOOK_N} steps over the {side} target: side look {self.relooks}")
            via = None
            if conf:
                via = "highlight"
            elif self.relooks >= 1 and self.relook is None and self.geo_n >= self.geo_still and still >= self.geo_still:
                via = "geometry after a side look (no highlight seen)"
                self.premise["unconfirmed"] += 1
            if via:
                self.visits.append({"i": self.i + 1, "side": side, "step": o.step, "via": via, "dxy": round(dxy, 4),
                                    "steps": self.vis_steps, "target": np.round(t, 3).tolist(),
                                    "reading": r})
                ev.append(f"visit {self.i + 1}/{len(self.order)} on the {side} target counted via {via} "
                          f"(cube {dxy:.3f} m from its centre, {self.vis_steps} steps)")
                if self.i + 1 >= len(self.order):
                    self.i += 1
                    self._go("putdown")
                    ev.append(f"all {len(self.order)} visits counted: put the cube down")
                else:
                    self._go("visit", self.i + 1)
                return ev
            if np.linalg.norm(self._stage.goal[:2] - self._aim()[:2]) > 0.003:
                self._stage = self._build()
            return ev
        if self.name == "putdown":
            if self.phase == "opening":
                best = getattr(self, "_open_best", 0.0)
                if o.finger > best + 0.001:
                    self._open_best, self._open_stall = float(o.finger), 0
                else:
                    self._open_stall = getattr(self, "_open_stall", 0) + 1
                if self._open_stall >= OPEN_STALL:
                    ev.append(f"fingers stopped at {o.finger:.4f} while releasing: rise and press")
                    self.premise["breaks"].append({"step": o.step, "kind": "release stalled"})
                    self.phase = "up"
            if self.stage_steps > PUT_CAP and self.phase != "up":
                ev.append(f"put-down unfinished after {PUT_CAP} steps (phase {self.phase}): rise and press")
                self.premise["breaks"].append({"step": o.step, "kind": "put-down timeout"})
                self.phase = "up"
        return ev

    # ------------------------------------------------------------------ field motions
    def forced_plan(self, o):
        try:
            return self._forced(o)
        except Exception:
            self._err("forced_plan")
            return None

    def _forced(self, o):
        if self.name == "pick":
            if self.phase == "release_wrong":
                self.phase = None
                up = o.p + [0, 0, 0.06]
                pts = [o.p.copy()] * 4 + _line(o.p, up, 0.012)
                return {"name": "release a cube that is not the target", "points": pts, "grippers": [1.0] * len(pts)}
            plan = self.recovery.plan(o, self.cube)
            if plan:
                self.primitives.append({"step": o.step, "name": plan["name"]})
            return plan
        if self.name == "lift":
            top = np.array([o.p[0], o.p[1], LIFT_Z])
            pts = _line(o.p, top, LIFT_STEP)[:4]
            return {"name": "lift the held cube", "points": pts, "grippers": [-1.0] * len(pts)}
        if self.name.startswith("visit"):
            side = self.side()
            if self.tracker.unseen(side) > LOST and o.p[2] < LOOK_Z - 0.02:
                t = self.tracker.pos(side)
                if not self.looks or self.looks[-1]["step"] < o.step - 60:
                    self.looks.append({"step": o.step, "side": side})
                    self.premise["breaks"].append({"step": o.step, "kind": f"{side} target unseen"})
                    self.log(f"  step {o.step}: {side} target unseen {self.tracker.unseen(side)} steps: look from above")
                return self._move(o, [t[0] - 0.08, t[1], LOOK_Z], bumps=self._stage.bumps, name="look for the target")
            if self.relook is not None:
                return self._move(o, self._relook_goal(side), bumps=self._stage.bumps, name="side look at the target")
            return self._move(o, self._aim(), bumps=self._stage.bumps, name=f"carry over the {side} target")
        if self.name == "putdown":
            return self._putdown(o)
        if self.name == "press":
            return self._press(o)
        return {"name": "hold", "points": [o.p.copy()] * 4, "grippers": [o.cmd_gripper] * 4}

    def _putdown(self, o):
        if self.phase is None:
            self.phase = "rise"
            self.spot = self._free_spot(self.pick_xy)
            self.log(f"  step {o.step}: put-down spot {np.round(self.spot, 3).tolist()}")
            self._stage = self._build()
        if self.phase == "rise":
            if o.p[2] >= TRANSIT_Z - 0.01:
                self.phase = "carry"
            else:
                return self._move(o, [o.p[0], o.p[1], TRANSIT_Z], name="rise above the landing height")
        if self.phase == "carry":
            goal = np.array([self.spot[0] - self.offset[0], self.spot[1] - self.offset[1], TRANSIT_Z])
            if np.linalg.norm(o.p - goal) < 0.008:
                self.phase = "down"
            else:
                return self._move(o, goal, name="carry to the put-down spot")
        gz = (self.grasp_z if self.grasp_z is not None else 0.02) + 0.008
        low = np.array([o.p[0], o.p[1], gz])
        if self.phase == "down":
            if o.p[2] <= gz + 0.006:
                self.phase = "open"
            else:
                return self._move(o, low, step=0.012, name="lower the cube")
        if self.phase == "open":
            self.phase = "opening"
            return {"name": "release the cube", "points": [low] * 6, "grippers": [1.0] * 6}
        if self.phase == "opening":
            if o.finger > OPEN_MIN:
                self.phase = "up"
            else:
                return {"name": "release the cube", "points": [low] * 2, "grippers": [1.0] * 2}
        if self.phase == "up":
            if o.p[2] >= 0.13:
                self.visits_done_step = o.step
                self._go("press")
                return self._press(o)
            return self._move(o, [o.p[0], o.p[1], 0.14], step=0.015, grip=1.0, name="rise after the release")
        return None

    def _press(self, o):
        if self.button is None:
            self._go("done")
            return {"name": "hold", "points": [o.p.copy()] * 4, "grippers": [-1.0] * 4}
        b = self.button
        above = np.array([b[0], b[1], 0.10])
        if self.phase is None:
            self.phase = "above"
        if self.phase == "above":
            if np.linalg.norm(o.p - above) < 0.006:
                self.phase = "down"
                self.press_tries += 1
            else:
                bumps = [Bump(f"{s}_target", np.array([*self.tracker.pos(s), 0.0]), np.array([0.05, 0.05, 0.08]))
                         for s in ("right", "left")]
                return self._move(o, above, step=0.016, bumps=bumps, name="move above the button")
        if self.phase == "down":
            low = np.array([b[0], b[1], PRESS_DOWN])
            zmin = getattr(self, "_press_zmin", 9.0)
            if o.p[2] < zmin - 0.001:
                self._press_zmin, self._press_stall = float(o.p[2]), 0
            else:
                self._press_stall = getattr(self, "_press_stall", 0) + 1
            if o.p[2] <= PRESS_DOWN + 0.004 or self._press_stall > 6:
                self.phase = "hold"
                self.hold_n = 0
                self._press_zmin, self._press_stall = 9.0, 0
            else:
                return self._move(o, low, n=2, step=PRESS_SLOW, name="push the button")
        if self.phase == "hold":
            self.hold_n += 1
            if self.hold_n > 4:
                if self.press_tries >= 3:
                    self._go("done")
                else:
                    self.phase = "above"
            return {"name": "push the button", "points": [np.array([b[0], b[1], PRESS_DOWN])] * 2, "grippers": [-1.0] * 2}
        return {"name": "hold", "points": [o.p.copy()] * 2, "grippers": [-1.0] * 2}
