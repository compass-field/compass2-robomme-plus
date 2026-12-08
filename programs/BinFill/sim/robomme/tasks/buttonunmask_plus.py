"""Task field for RoboMME-Plus ButtonUnmask (COMPASS2): press the button before the deadline while remembering the
cubes that appear in waves, then lift the containers hiding the named cubes in order, putting each one down
before the next.

What Plus changes against the original task (released demonstrations, work/ana/; no Plus task code read):
  - the reset frame shows an empty table (only the button); coloured cubes appear in waves (steps 12, 56 and, in
    the medium demonstration, 100) and every wave is covered 32 steps later by identical white containers dropped
    onto the cubes; afterwards all containers look alike and do not move;
  - 7-13 containers; extra cube colours (orange, purple, yellow, white, black) beside the named ones;
  - three ordered targets ("..., then pick up the container hiding the X cube, followed by the one hiding the Y
    cube, and finally the one hiding the Z cube."), or a group "all containers hiding green cubes" whose count is
    not given (medium demonstration: three green cubes, one per wave, five pickups in all);
  - the button press must register before control step 90 (public rules);
  - a tall pillar (medium/hard) hides a wedge of the table from the front camera; while the robot presses, the
    wrist camera sees only the button.

Compiled once before control (skills/sim/robomme/buttonunmask/plus, one model call on the reset frame; ids of the
wrist region table): {"button": id, "targets": [{"colour": c, "all": bool} in instruction order], "notes": str}.
The cubes are not visible yet; the compile step leaves them to the memory (tasks/plus_reveal.py) and the binding
at the end of the reveal phase (mechanical; a second model call, tools/buttonunmask/plus_bind.py, only when the
memory does not give exactly one cube for a named cube or none for a group).

Stages (field state z = (k, m)); the policy acts only in the pick stages:
  watch0   hold at the start pose (the wrist camera sees the table top-down) until the first cubes have been seen
           for PRESS_AFTER steps, or until PRESS_LATEST
  press    field primitive (ButtonUnmaskSwap Plus): fast move to the button, push the closed gripper down, come
           back up; a push that got below PRESS_NEAR is never repeated
  reveal   hold at the watch pose (wrist camera sees the whole table) until no remembered cube has been seen for
           REVEAL_QUIET steps (all waves covered), or until REVEAL_MAX; then bind the targets
  pick_i / putdown_i / look / done   as in tasks/buttonunmaskswap_plus.py, with the container tracker in static
           mode (containers do not move by themselves; a push by the gripper is followed within 4.5 cm)
Premises checked every step without model calls: the press registered; every target is a remembered cube; the
target's track is seen (or coasting for less than LOOK_UNSEEN steps); the grasped container is the target.
"""
from __future__ import annotations

import dataclasses
import re

import numpy as np

import tasks.buttonunmaskswap_plus as bus
from tasks.buttonunmaskswap_plus import WATCH, ButtonUnmaskSwapPlusField, line
from tasks.plus_containers import ContainerTracker, fused_detections
from tasks.plus_reveal import CubeMemory

PRESS_DEADLINE = 90         # public rules: the press must register before this control step
PRESS_AFTER = 3             # steps the first cubes are seen from the start pose before the press starts
PRESS_LATEST = 40           # latest press start (a press from the start pose registers ~30-35 steps later)
REVEAL_QUIET = 30           # steps without a remembered cube in view that end the reveal phase (the demonstrations:
                            # 12 steps between a covering and the next wave)
REVEAL_MIN_WATCH = 10       # steps at the watch pose before the reveal phase may end
REVEAL_MAX = 300            # the reveal phase ends here in any case
BASE = np.array([-0.615, 0.0])   # robot base (world xy): group members are lifted nearest first
LIFT_TO = 0.145             # m above the grasp height to which the field lifts a held container (counted at 0.12)
IN_HAND_MM = 92             # wrist depth (lower centre patch median, mm) below which a lifted container is in the hand
                            # (carried: 59 mm in the Plus demos, 74-77 mm in original RoboMME; empty at a rise of
                            # IN_HAND_RISE over the container: >= 109 mm)
CARRY_Z0 = 0.13             # m; TCP height above which a container seen in hand counts as carried
CARRY_TOP = 0.21            # m; an unregistered carried container is raised to here (centre surely > 0.15) and counted
IN_HAND_RISE = 0.05         # m; the in-hand view is used only once the TCP is this far above the grasp height
BUTTON_EXCLUDE = 0.035      # m; cube candidates this close to the button centre are the button cap
FG_MAX = 30                 # calls of the ladder's descent primitive (<= 4 steps each) before it is dropped
CUBE_PROMPT = "watch the video carefully, then pick up the container hiding the {c} cube"


SYNONYMS = {"gray": "grey", "violet": "purple", "pink": "magenta"}   # instruction words -> perception colour names


def parse_targets(instruction: str) -> list:
    """Target spec from the instruction text: [{"colour": c, "all": bool}] in order (mechanical cross-check)."""
    out = []
    for m in re.finditer(r"hiding (?:the|a|an) (\w+) cube\b|hiding (\w+) cubes\b", instruction, flags=re.I):
        if m.group(1):
            out.append({"colour": m.group(1).lower(), "all": False})
        else:
            out.append({"colour": m.group(2).lower(), "all": True})
    return out


def bind_targets(spec: list, cubes: list, used=()):
    """Mechanical binding of the target spec to remembered cubes.

    Returns (groups, issues): groups = [[cube ids in pick order] per spec entry]; issues = list of strings
    (a named cube with zero or several candidates, a group with none).
    """
    groups, issues, taken = [], [], set(used)
    for s in spec:
        col = SYNONYMS.get(s["colour"], s["colour"])
        cands = [c for c in cubes if c.colour == col and c.id not in taken]
        if s["all"]:
            cands.sort(key=lambda c: float(np.linalg.norm(c.xy - BASE)))
            if not cands:
                issues.append(f"no remembered {s['colour']} cube for 'all {s['colour']}'")
            groups.append([c.id for c in cands])
        else:
            if len(cands) != 1:
                issues.append(f"{len(cands)} remembered {s['colour']} cubes for 'the {s['colour']} cube'")
            best = sorted(cands, key=lambda c: (-c.confidence * c.n))
            groups.append([best[0].id] if best else [])
        taken.update(groups[-1])
    return groups, issues


class ButtonUnmaskPlusField(ButtonUnmaskSwapPlusField):
    """Task field of RoboMME-Plus ButtonUnmask (see the module docstring).

    Args:
        compiled: Reset compile decision {"button": wrist id, "targets": [{"colour", "all"}], "notes"}.
        regions: Wrist region table of the reset frame.
        instruction: The task instruction.
        front_regions: Front region table of the reset frame (pillar).
        rebind: Optional callable (memory, spec, groups, issues, step) -> groups or None: the model's binding when the
            mechanical one has issues (a second model call); None keeps the mechanical binding.
    """

    def __init__(self, compiled: dict, regions: list, instruction: str, front_regions=None, step_limit=None,
                 log=None, trace=None, rebind=None, press_after: int = PRESS_AFTER, press_latest: int = PRESS_LATEST,
                 reveal_quiet: int = REVEAL_QUIET, reveal_max: int = REVEAL_MAX, **kw):
        reg = {r["id"]: r for r in regions}
        button = compiled.get("button")
        dummy = {"targets": [], "cubes": [], "buttons": [button] if button in reg else []}
        super().__init__(dummy, regions, instruction, front_regions=front_regions, step_limit=step_limit, log=log,
                         trace=trace, **kw)
        self.check, self.events_pending = [], []
        self.spec = [dict(colour=str(t["colour"]).lower(), all=bool(t.get("all", False))) for t in compiled.get("targets", [])]
        words = parse_targets(instruction)
        if words and words != self.spec:
            self.events_pending.append(f"cross-check: the instruction parses to {words}, the compile gave {self.spec}; "
                                       "the compiled spec is used")
        if not self.spec:
            self.spec = words
        if not self.buttons:
            raise RuntimeError(f"no button region in the compile decision {compiled}")
        b = self.buttons[0]
        # the button cap stands at cube height (cap half width 0.022 m); a cube may stand beside the button base
        self.memory = CubeMemory(exclude=[(b[:2], BUTTON_EXCLUDE)] + [(c, r) for c, r in self.occluders], log=self.log)
        self.rebind = rebind
        self.press_after, self.press_latest = press_after, press_latest
        self.reveal_quiet, self.reveal_max = reveal_quiet, reveal_max
        self.binding = {"spec": self.spec, "groups": None, "issues": None, "by": None, "step": None, "rebinds": 0}
        self.tracker = ContainerTracker({}, occluders=self.occluders, log=self.log, static=True)
        self._seen_run = 0
        self.reveal_since = None
        self.done_since = None
        self.bound_ids = set()
        self.use_look = False
        self._stall = []
        self._empties = 0
        self._pre_grasp = None
        self._hand_kept = False
        self._carry_up = False

    # ------------------------------------------------------------------ helpers
    def ledger(self) -> dict:
        d = super().ledger()
        d["binding"] = self.binding
        d["memory"] = self.memory.summary()
        return d

    def _trace(self, o, extra=None):
        if self.trace is None:
            return
        if not self.target_ids:
            d = {"step": o.step, "stage": self.name, "tcp": np.round(o.p, 3).tolist(), "finger": round(float(o.finger), 4),
                 "cubes_in_view": self.memory.visible_now}
            d.update(extra or {})
            self.trace(d)
            return
        super()._trace(o, extra)

    # ------------------------------------------------------------------ update
    def update(self, o) -> list:
        if self.name == "pick" and (self._carry_up or (self.held_key is None and o.cmd_gripper <= 0
                                                        and o.p[2] >= CARRY_Z0)):
            ev = self._carried(o)
            if ev is not None:
                return ev
        if self.name not in ("watch0", "press", "reveal"):
            k_before, held_before = (self.key if self.target_ids else None), self.held_key
            pos_before = self.tracker.pos(k_before).copy() if k_before is not None and k_before in self.tracker.by_key else None
            n_empty = self.empty_closures
            pre = []
            if self.name == "pick" and self.held_key is not None and self.grasp_z is not None \
                    and o.finger <= bus.HOLD_MIN and o.cmd_gripper <= 0 and o.p[2] - self.grasp_z >= IN_HAND_RISE:
                d = self.hand_depth(o)
                if d is not None and d < IN_HAND_MM:
                    # pool plain ep 27: the fingers closed below HOLD_MIN while the container, gripped by an edge,
                    # was still carried (centre z 0.178, counted as lifted by the evaluator); the field then let the
                    # policy open and re-grasped the dropped container, which fails the episode. The wrist camera
                    # sees a carried container a few cm below it; then the hold continues.
                    if not self._hand_kept:
                        pre.append(f"finger {o.finger:.4f} below the hold range but the wrist sees the container in "
                                   f"hand ({d:.0f} mm): hold kept")
                    self._hand_kept = True
                    o = dataclasses.replace(o, finger=bus.HOLD_MIN + 0.001)
            ev = pre + super().update(o)
            if self.hold == 0:
                self._hand_kept = False
            if any("lifted (rise" in e for e in ev):
                hd = self.hand_depth(o)
                ev.append(f"wrist depth at the lift {hd if hd is None else round(hd)} mm")
            if self.name == "pick" and self.hold == 5 and self.held_key is not None and not getattr(self, "_wrong", False):
                self._changed = True          # drop the policy's remaining chunk: the field lifts the held container
                self._pre_grasp = pos_before
            if held_before is not None and self.held_key is None and self.name == "pick" and \
                    getattr(self, "_pre_grasp", None) is not None:
                # a slip before the lift: the container stays near where it stood, not under the TCP (the
                # ButtonUnmaskSwap field puts the track at the TCP; pool waves ep 11: a closure 3.9 cm off the
                # container put the track on an empty spot and the field closed there for 700 steps)
                self.tracker.set_held(held_before, False, self._pre_grasp)
                self._pre_grasp = None
            if self.empty_closures > n_empty:
                self._empties += 1
                if self._empties >= 3:
                    self._empties = 0
                    self.premise["breaks"].append({"step": o.step, "target": str(self.key), "kind": "repeated empty closures"})
                    self.premise["looks"] += 1
                    ev.append("premise: three empty closures on the target: look from the watch pose")
                    self._go("look")
            # static containers: a target out of view is still where it was remembered, so the unseen-target looks
            # of the ButtonUnmaskSwap field are off (use_look False); only a stalled TCP still triggers a look
            if self.name == "pick" and self.hold == 0 and self._field_grasp is None and not self.following:
                self._stall.append(o.p.copy())
                if len(self._stall) > bus.STALL_STEPS:
                    self._stall.pop(0)
                if len(self._stall) == bus.STALL_STEPS and \
                        max(np.linalg.norm(q - self._stall[0]) for q in self._stall) < 0.008:
                    self.premise["breaks"].append({"step": o.step, "target": str(self.key), "kind": "stalled"})
                    self.premise["looks"] += 1
                    ev.append(f"premise: TCP stalled for {bus.STALL_STEPS} steps at {np.round(o.p, 3).tolist()}: look")
                    self._stall = []
                    self._go("look")
            else:
                self._stall = []
            return ev
        ev, self.events_pending = self.events_pending, []
        if self.cam is None and getattr(o, "extrinsic", None) is not None:
            E = np.asarray(o.extrinsic, dtype=float)[:3]
            self.cam = -E[:3, :3].T @ E[:3, 3]
        n0 = len(self.memory.events)
        seen = self.memory.observe(o, tcp=o.p)
        ev += self.memory.events[n0:]
        self._seen_run = self._seen_run + 1 if seen else 0
        if self.name == "watch0":
            if self._seen_run >= self.press_after or o.step >= self.press_latest:
                ev.append(f"press stage at step {o.step} ({self._seen_run} steps with cubes in view)")
                self._go("press")
        elif self.name == "press":
            for bi, b in enumerate(self.buttons):
                if np.linalg.norm(o.p[:2] - b[:2]) < bus.PRESS_XY:
                    self.press_min[bi] = min(self.press_min.get(bi, 1.0), float(o.p[2]))
                if bi not in self.pressed and np.linalg.norm(o.p[:2] - b[:2]) < bus.PRESS_XY and o.p[2] < bus.PRESS_Z:
                    self.pressed.append(bi)
                    self.press_log.append({"button": bi, "step": o.step, "z": round(float(o.p[2]), 4), "by": "field"})
                    ev.append(f"button {bi} pressed at step {o.step} (z {o.p[2]:.3f})")
        elif self.name == "reveal":
            at_watch = np.linalg.norm(o.p - WATCH) < 0.02
            if self.reveal_since is None and at_watch:
                self.reveal_since = o.step
            last = self.memory.last_cube_sighting()
            quiet = last is not None and o.step - last >= self.reveal_quiet
            if (self.reveal_since is not None and o.step - self.reveal_since >= REVEAL_MIN_WATCH and quiet) \
                    or o.step >= self.reveal_max:
                ev.append(f"reveal phase ends at step {o.step}: last cube seen at step {last}; "
                          f"{len(self.memory.cubes())} cubes remembered")
                self._bind(o, ev)
        self._trace(o)
        return ev

    def _bind(self, o, ev):
        cubes = self.memory.cubes()
        spec = self.spec
        groups, issues = bind_targets(spec, cubes)
        by = "mechanical"
        if issues and self.rebind is not None:
            ev.append(f"binding issues {issues}: model binding")
            try:
                g2 = self.rebind(self.memory, spec, groups, issues, o.step)
            except Exception as exc:
                g2 = None
                ev.append(f"model binding failed: {exc!r}")
            if g2 is not None:
                groups, by = g2, "model"
        self.binding.update(groups=groups, issues=issues, by=by, step=o.step,
                            table=self.memory.table().splitlines())
        flat, cols = [], []
        for s, g in zip(spec, groups):
            for cid in g:
                flat.append(cid)
                cols.append(s["colour"])
        ev.append(f"binding ({by}) at step {o.step}: {[(s['colour'] + (' (all)' if s['all'] else ''), g) for s, g in zip(spec, groups)]}")
        for line_ in self.memory.table().splitlines():
            self.log("    " + line_)
        self.target_ids, self.colours = flat, cols
        self.bound_ids = {c.id for c in cubes}
        self.tracker = ContainerTracker({c.id: c.xy for c in cubes}, occluders=self.occluders, log=self.log, static=True)
        dets = fused_detections(o, self.occluders, tcp=o.p)
        missing = self.tracker.start_now(o.step, dets)
        self.binding["missing"] = [str(k) for k in missing]
        if not self.target_ids:
            ev.append("no target bound: nothing to lift")
            self.name = "done"
            self._changed = True
            return
        self._premise_check(o, ev, entering=True)

    # ------------------------------------------------------------------ primitives
    def _carried(self, o):
        """A container carried without a registered hold (pool waves ep 3: the policy grasped a tipped container by
        a thin part, the fingers read below the hold range, carried it to a centre height of 0.155 m (counted as
        lifted), dropped it (counted as put down), and the field's re-grasp failed the episode). The wrist camera
        sees it in hand: the field raises it to CARRY_TOP and counts the lift. Returns events, or None (no carry)."""
        d = self.hand_depth(o)
        inhand = d is not None and d < IN_HAND_MM
        if not self._carry_up:
            if not inhand:
                return None
            self._carry_up = True
            self._changed = True
            return [f"a container is carried at z {o.p[2]:.3f} without a registered hold (wrist {d:.0f} mm, finger "
                    f"{o.finger:.4f}): the field raises it to {CARRY_TOP} m"]
        if not inhand:
            self._carry_up = False
            return [f"the carried container is no longer in hand at z {o.p[2]:.3f} (wrist {d} mm)"]
        if o.p[2] < CARRY_TOP - 0.01:
            return []
        self._carry_up = False
        k = self.key
        if len(self.picks) <= self.i:
            self.picks.append({"target": str(k), "grasps": []})
        self.picks[self.i]["lift_step"] = o.step
        self.picks[self.i]["lift_by"] = "carried without a registered hold (wrist view)"
        self.held_key = k
        self.tracker.set_held(k, True, o.p[:2])
        self.grasp_z = bus.GRASP_Z
        ev = [f"container {k} lifted (carried at z {o.p[2]:.3f}, wrist {d:.0f} mm) at step {o.step}"]
        if self.i < len(self.target_ids) - 1:
            self._go("putdown")
        else:
            self.name = "done"
            self._changed = True
        return ev

    @staticmethod
    def hand_depth(o):
        """Median wrist depth (mm) of the lower centre patch, where a carried container appears (None: no depth)."""
        d = getattr(o, "wrist_depth", None)
        if d is None:
            return None
        d = np.asarray(d, dtype=float).squeeze()
        H, W = d.shape[:2]
        return float(np.median(d[H * 3 // 4 - 16:H * 3 // 4 + 16, W // 2 - 24:W // 2 + 24]))

    def forced_plan(self, o):
        if self.name == "watch0":
            return self._hold(o, 1, 1.0)
        if self.name == "press":
            for bi in range(len(self.buttons)):
                if bi not in self.pressed and self.press_min.get(bi, 1.0) < bus.PRESS_NEAR:
                    self.pressed.append(bi)
                    self.press_log.append({"button": bi, "step": o.step, "z": round(self.press_min[bi], 4),
                                           "by": "field (assumed: pushed to below PRESS_NEAR, not repeated)"})
                    self.log(f"  step {o.step}: button {bi} pushed to {self.press_min[bi]:.4f}: counted, not repeated")
            todo = [bi for bi in range(len(self.buttons)) if bi not in self.pressed]
            if not todo:
                self._go("reveal")
                pts = line(o.p, WATCH, bus.FAST)
                return {"name": "move to the watch pose", "points": pts, "grippers": [1.0] * len(pts)}
            self.press_tries += 1
            if self.press_tries > 3:
                self.log(f"  presses not registered after {self.press_tries - 1} pushes: giving up")
                self._go("reveal")
                return self._hold(o, 4, 1.0)
            return self._press_plan(o, self.buttons[todo[0]])
        if self.name == "reveal":
            if np.linalg.norm(o.p - WATCH) > 0.01:
                pts = line(o.p, WATCH, bus.FAST)
                return {"name": "move to the watch pose", "points": pts[:8], "grippers": [1.0] * len(pts[:8])}
            return self._hold(o, 2, 1.0)
        if self.name == "pick" and self._carry_up:
            top = np.array([o.p[0], o.p[1], CARRY_TOP])
            pts = line(o.p, top, 0.012)[:6] or [top]
            return {"name": "raise the carried container", "points": pts, "grippers": [-1.0] * len(pts)}
        if self.name == "done":
            # the last lift: hold; if the episode has not ended, raise the container further (bounded)
            if self.done_since is None:
                self.done_since = o.step
            if o.step - self.done_since > 12 and o.p[2] < 0.30:
                top = np.array([o.p[0], o.p[1], min(o.p[2] + 0.05, 0.30)])
                pts = line(o.p, top, 0.012)
                return {"name": "raise the held container further", "points": pts, "grippers": [-1.0] * len(pts)}
            return self._hold(o, 8, -1.0)
        if self.name == "pick" and self.hold >= 5 and self.held_key is not None and not getattr(self, "_wrong", False) \
                and self.grasp_z is not None and o.p[2] < self.grasp_z + LIFT_TO - 0.005:
            # the grasp is the policy's; the field lifts the held container at once (moving a carried object).
            # Original held-out ep 23 on the pool: the policy lifted slowly and opened at a rise of 0.114 m, just
            # after the evaluator had counted the lift (container centre > 0.15 m) and before the field did (0.12 m);
            # the field then grasped the same container again, which fails the episode.
            top = np.array([o.p[0], o.p[1], self.grasp_z + LIFT_TO])
            pts = line(o.p, top, 0.012)
            return {"name": "lift the held container", "points": pts, "grippers": [-1.0] * len(pts)}
        return super().forced_plan(o)

    def _follow_grasp(self, o, level):
        """Ladder primitive for a still container: rise, centre over the tracked container top, then descend
        vertically (Plus medium start 1: a diagonal descent landed a finger on the container top and dragged the
        container along for the rest of the episode). Bounded: after FG_MAX calls without reaching the grasp pose
        the ladder primitive is dropped and the target is looked at again from the watch pose."""
        k = self.key
        st = self._field_grasp
        st["calls"] = st.get("calls", 0) + 1
        tp = self.tracker.pos(k)
        above = np.array([tp[0], tp[1], bus.CONT_TOP + bus.APPROACH])
        grasp = np.array([tp[0], tp[1], bus.GRASP_Z])
        name = "re-handoff at the grasp pose" if level == 1 else "field closes the gripper and lifts"
        if st["phase"] == "descend":
            if st["calls"] > FG_MAX:
                self._field_grasp = None
                self.premise["breaks"].append({"step": o.step, "target": str(k), "kind": "ladder primitive timed out"})
                self.premise["looks"] += 1
                self.events_pending.append(f"premise: grasp pose not reached in {FG_MAX} field moves: look")
                self._go("look")
                pts = line(o.p, [o.p[0], o.p[1], max(o.p[2], above[2])], 0.015)
                return {"name": "rise before a look", "points": pts, "grippers": [1.0] * len(pts)}
            dxy = float(np.linalg.norm(o.p[:2] - tp))
            if dxy > (0.015 if st.get("down") else 0.006):
                st["down"] = False
                if o.p[2] < above[2] - 0.01:
                    pts = line(o.p, [o.p[0], o.p[1], above[2]], 0.015)[:4]       # straight up first
                else:
                    pts = line(o.p, above, 0.015)[:4]
            else:
                st["down"] = True
                pts = line(o.p, grasp, 0.012)[:4]
                if np.linalg.norm(o.p - grasp) < 0.012:
                    st["phase"] = "close" if level == 2 else "handback"
            return {"name": name, "points": pts, "grippers": [1.0] * len(pts)}
        return super()._follow_grasp(o, level)

    def _build(self):
        st = super()._build()
        if self.name == "pick" and self.colours:
            st.prompt = CUBE_PROMPT.format(c=self.colours[min(self.i, len(self.colours) - 1)])
        return st
