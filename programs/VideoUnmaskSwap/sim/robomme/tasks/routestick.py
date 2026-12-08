"""Task field for RoboMME RouteStick: move the stick tool from target to target around the sticks between them.

The route and the side on which each stick is passed are those shown in the demonstration. The robot holds
a stick and has no gripper (ROBOT = "stick": run.py uses stick_runtime.StickEpisode). The field keeps the
tip on the demonstrated arc; the final approach and the reach are left to the policy inside W_k.

Compiled decision (one model call per episode before control; trackers are evidence only):
  {"route": [target ids 0..4], "sides": ["far" | "near", one per move], "notes": str,
   + merged by tools/routestick/merge_rs.py: "slots" (9 x 3 fitted row), "tracker_tip", "tracker_sides",
     "tracker_red", "start", "checks", "second_call"}
Target ids: T0..T4 = row slots 0,2,4,6,8 (slot index grows toward world +y = image right = robot's left).
Side words: "far" = the arc passes the stick on the robot's side (world -x, image top), "near" = camera side.
The field uses the model's route and sides as they are; disagreements with the trackers are only logged.

Evaluator (RouteStick.py:376-438, 560-612, 645-676; utils/subgoal_evaluate_func.py:548-572):
  reach    : tip (tcp) within 0.03 m (xy) of the next target and tip z < 0.15
  side     : at the reach, the mean of l x (tip_xy - A) over the tip trace since the previous reach must have
             the demonstrated sign (l = B - A); otherwise fail at once
  failure  : during move A -> B, the tip within 0.01 m (xy) and z < 0.10 of any target other than A and B
  success  : every move done in order; episode starts with the tip on route[0]
Rendered cue: a target is drawn red for 40 steps while the tip is within 0.03 m and z < 0.10 (step(),
RouteStick.py:645-663), which is the evaluator's reach test at the demo height. Used only with highlight=True.

Field per move m (A = route[m], B = route[m+1], side vector v = unit normal of A->B on the demonstrated side):
  goal      : hand-off HANDOFF short of B on the approach line of the demonstrated arc (the planner's quadratic
              Bezier, control point 0.20 m off the chord; its end tangent), at z 0.07 (demo height)
  workspace : cylinder radius WS_R around B, z <= 0.13 (the policy makes the last centimetres and the reach)
  bumps     : the stick between A and B (footprint + 2 cm, up to 0.12 m); the middle of the other side's
              arc (centre 0.09 m off the chord, half 0.05 m); every target other than A and B (0.01 m touch
              zone + 1.5 cm)
  correction: (wrapper around runtime.correction_path, only for stages carrying `arc`): follow the
              demonstrated arc from the closest arc point toward the hand-off, at most CORR_BUDGET metres per
              correction, then the policy is asked again. From the wrong side the correction first returns
              to A's end of the arc. Never closer than 0.04 m to B.
  prompt    : the task instruction (the policy's training prompt; there is no per-move wording)
  leaves    : reach of B: measured tip within REACH_XY of the fitted centre of B and z < 0.15
              (or, highlight=True, B shows the red highlight while the tip is within 0.04 m)
  recovery  : after `ladder` (2) departures from the workspace, or `stage_timeout` (150) steps in the move:
              COMPASS (adaptive W_k) (COMPASS_FIELD_CONTACT != 0 and field_contact): empty workspace, the field
              moves the tip along the arc onto B ("push the button" in its name, so the runtime also refuses
              it under COMPASS (fixed W_k));
              COMPASS (fixed W_k): the field re-hands off at the goal along the arc and holds.
"""
from __future__ import annotations

import os

import numpy as np

import runtime
from field import Bump, Stage, Workspace
from perception import backproject
from tasks.common import line

DEMO_Z = 0.07             # tip height of the demonstration, metres
REACH_XY = 0.027          # ledger reach radius (evaluator 0.03)
REACH_Z = 0.15            # ledger reach height limit (evaluator z < 0.15)
HANDOFF = 0.045           # hand-off distance from B (outside the evaluator's 0.03)
WS_R = 0.05               # radius of the policy workspace around B, metres
CORR_BUDGET = 0.06        # metres of arc per correction
NO_REACH_R = 0.04         # corrections never come closer than this to B (xy)
STICK_HALF = np.array([0.015 + 0.02, 0.03 + 0.02, 0.07])   # along row, across row, height (incl. margin)
TARGET_BUMP_HALF = np.array([0.025, 0.025, 0.065])   # semi-axes of a target bump, metres
HIGHLIGHT_R = 0.04        # look for the target's highlight while the tip is this close (xy)
RED_MIN = 10              # red pixels on the target that count as its highlight
ENV_CONTACT = os.environ.get("COMPASS_FIELD_CONTACT", "1") != "0"   # 0: COMPASS (fixed W_k)


def bezier(A, B, v, n=60, offset=0.20):
    """Sample the demonstration planner's path (subgoal_planner_func.py:1366-1378).

    The path is a quadratic Bezier curve from A to B whose control point lies `offset` (0.2 m) off the chord
    along the side vector v.

    Returns:
        Array of shape (n, 2) of xy points.
    """
    C = (A + B) / 2 + offset * v
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * A + 2 * (1 - t) * t * C + t ** 2 * B


# ---- task-specific correction (runtime.run_episode has no correction hook; wrapped as in PatternLock) ------
# Importing this module replaces runtime.correction_path for the process; stages without `arc` are unchanged.
_orig_correction_path = runtime.correction_path


def _arc_correction(stage, start, steps, *a, **kw):
    """Correct along the demonstrated arc for stages that carry `arc`; otherwise use the default correction.

    The correction follows the arc from its point closest to `start` toward the hand-off, at most
    CORR_BUDGET metres per correction; from the wrong side of the stick it first returns to A's end.
    """
    arc = getattr(stage, "arc", None)
    if arc is None:
        return _orig_correction_path(stage, start, steps, *a, **kw)
    p = np.asarray(start, dtype=float)
    A, B, v = stage.arc_A, stage.arc_B, stage.arc_v
    lat = float((p[:2] - (A + B) / 2) @ v)
    along = float((p[:2] - A) @ (B - A) / np.linalg.norm(B - A) ** 2)
    d = np.linalg.norm(arc[:, :2] - p[:2], axis=1)
    i = int(d.argmin())
    mode = "arc"
    if lat < -0.01 and 0.0 < along < 1.0:
        # Wrong side of the stick: go back to A's end of the arc first (around the stick's end, not through it).
        i, mode = 0, "back to A"
    pts, travelled, q = [], 0.0, p.copy()
    targets = [arc[i]] if d[i] > 0.01 else []
    targets += list(arc[i + 1:])
    for tgt in targets:
        while np.linalg.norm(tgt - q) > 1e-4 and travelled < CORR_BUDGET and len(pts) < steps:
            step = min(0.012, float(np.linalg.norm(tgt - q)), CORR_BUDGET - travelled)
            q = q + (tgt - q) / np.linalg.norm(tgt - q) * step
            travelled += step
            pts.append(q.copy())
        if travelled >= CORR_BUDGET - 1e-6 or len(pts) >= steps:
            break
    if not pts:
        pts = [p.copy()]
    return np.array(pts), {"mode": mode, "travelled": round(travelled, 4), "V_start": float(stage.V(p)),
                           "V_end": float(stage.V(pts[-1]))}


runtime.correction_path = _arc_correction


def side_vector(A, B, word):
    """Return the unit side vector of the move A -> B for a side word.

    'far' points toward the robot (world -x, image top); 'near' toward the camera (world +x).
    """
    l = (B - A) / np.linalg.norm(B - A)
    n = np.array([-l[1], l[0]])           # left of travel
    toward_robot = n if n[0] < 0 else -n
    return toward_robot if word == "far" else -toward_robot


class RouteStickField:
    """Task field of RouteStick.

    Args:
        compiled: The compiled decision (see the module docstring).
        regions: The region table of the reset frame (unused; the fitted slots come from the compile step).
        instruction: The task instruction.
        handoff: Hand-off distance from B along the arc, metres.
        ladder: Departures from W_k that trigger the recovery primitive.
        stage_timeout: Steps in one move that trigger the recovery primitive.
        field_contact: Allow the field to move the tip onto B (COMPASS (adaptive W_k)).
        highlight: Also accept the benchmark's red highlight on B as a reach.
        corr_budget: Arc length per correction, metres (sets the module constant CORR_BUDGET).
        prompt: Stage prompt; defaults to the instruction.
    """

    ROBOT = "stick"     # run.py drives this task with the stick robot (stick_runtime.StickEpisode)

    def __init__(self, compiled: dict, regions: list, instruction: str, handoff: float = HANDOFF,
                 ladder: int = 2, stage_timeout: int = 150, field_contact: bool = True, highlight: bool = False,
                 corr_budget: float = CORR_BUDGET, prompt: str | None = None):
        global CORR_BUDGET
        CORR_BUDGET = corr_budget
        self.instruction, self.prompt = instruction, prompt or instruction
        self.handoff, self.ladder_max, self.stage_timeout = handoff, ladder, stage_timeout
        self.field_contact = field_contact and ENV_CONTACT
        self.highlight, self.cue_reaches = highlight, 0
        slots = np.array(compiled["slots"], dtype=float)
        self.slots, self.targets = slots, slots[0::2]
        self.route = [int(r) for r in compiled["route"]]
        self.sides = list(compiled["sides"])
        self.checks = list(compiled.get("checks", []))
        self.k = 1
        self.reaches = [{"target": self.route[0], "step": 0, "who": "reset (benchmark)"}]
        self.primitives, self.wrong = [], []
        self.path_by, self.last_p, self.last_step = {}, None, 0
        self.exec_source = "policy"
        self._changed = False
        self._new_stage(0)

    def _new_stage(self, step):
        """Build the field of move k (A = route[k-1], B = route[k]) and reset the stage counters."""
        self.stage_start, self.departures, self.rejects = step, 0, 0
        k = min(self.k, len(self.route) - 1)
        a, b = self.route[k - 1], self.route[k]
        A, B = self.targets[a, :2], self.targets[b, :2]
        v = side_vector(A, B, self.sides[k - 1])
        arc2 = bezier(A, B, v)
        C = (A + B) / 2 + 0.20 * v
        e = (C - B) / np.linalg.norm(C - B)
        H = B + self.handoff * e
        # Arc up to the hand-off point.
        keep = np.linalg.norm(arc2 - B, axis=1) >= self.handoff
        arc = np.concatenate([arc2[keep], H[None]])
        arc3 = np.concatenate([arc, np.full((len(arc), 1), DEMO_Z)], axis=1)
        goal = np.array([H[0], H[1], DEMO_Z])
        lu = (B - A) / np.linalg.norm(B - A)
        stick = self.slots[(2 * a + 2 * b) // 2, :2]
        # Stick bump: the ellipsoid axes follow the world axes, so the larger half is used on both xy axes
        # (the row is rotated by at most 30 deg).
        bumps = [Bump("stick", np.array([stick[0], stick[1], 0.05]),
                      np.array([STICK_HALF[1], STICK_HALF[1], STICK_HALF[2]]))]
        # Wrong side of the stick: a bump on the middle of the other arc (its apex is 0.10 m off the chord).
        # The chunk test rejects a wrong-side start through the potential; this bump also covers a policy that
        # is already on that side.
        mid = (A + B) / 2 - 0.09 * v
        bumps.append(Bump("wrong side", np.array([mid[0], mid[1], 0.05]), np.array([0.05, 0.05, 0.07])))
        bumps += [Bump(f"T{j}", np.array([c[0], c[1], 0.05]), TARGET_BUMP_HALF.copy())
                  for j, c in enumerate(self.targets) if j not in (a, b)]
        ws = Workspace(np.array([B[0], B[1], DEMO_Z]), WS_R, 0.13, guard=0.5)
        st = Stage(f"move{k}:T{a}->T{b} {self.sides[k - 1]}", goal, np.array([0.06, 0.06, 0.06]), ws, bumps,
                   prompt=self.prompt, gripper=0.0, transit_z=0.20, floor_z=0.04)
        st.arc, st.arc_A, st.arc_B, st.arc_v = arc3, A, B, v
        self._stage = st
        self.A, self.B, self.lu, self.v = A, B, lu, v

    def stage(self) -> Stage:
        """Return the field of the current stage."""
        return self._stage

    def stage_changed(self) -> bool:
        """Return whether the stage changed since the last call, and clear the flag."""
        ch, self._changed = self._changed, False
        return ch

    def on_decision(self, dec):
        """Record the source of the next actions and count rejections and departures from W_k."""
        self.exec_source = "policy" if dec["accept"] else "field correction"
        if not dec["accept"]:
            self.rejects += 1
            if dec["inside_workspace"]:
                self.departures += 1

    def _red(self, o, j):
        """Count the red highlight pixels on target j in the front RGB-D frame."""
        from tools.routestick.route import red_counts
        return red_counts(o.rgb, backproject(o.depth, o.extrinsic), self.targets[j:j + 1])[0]

    def update(self, o) -> list[str]:
        """Evaluate the transition predicate (a reach of B) and update the stage ledger.

        Returns:
            Event strings for the run log.
        """
        ev = []
        p = np.asarray(o.p, dtype=float)
        if self.last_p is not None:
            self.path_by[self.exec_source] = self.path_by.get(self.exec_source, 0.0) + float(np.linalg.norm(p - self.last_p))
        self.last_p, self.last_step = p, o.step
        if self.k >= len(self.route):
            return ev
        dxy = np.linalg.norm(self.targets[:, :2] - p[:2], axis=1)
        b = self.route[self.k]
        signal = None
        if dxy[b] < REACH_XY and p[2] < REACH_Z:
            signal = "geometry"
        elif self.highlight and dxy[b] < HIGHLIGHT_R:
            reds = self._red(o, b)
            if reds >= RED_MIN:
                signal = f"highlight ({reds} red px)"
                self.cue_reaches += 1
        if signal:
            self.reaches.append({"target": b, "step": o.step, "who": self.exec_source, "assisted": self.rejects > 0,
                                 "dxy": round(float(dxy[b]), 4), "z": round(float(p[2]), 4), "signal": signal,
                                 "rejects": self.rejects})
            ev.append(f"reach T{b} ({self.k}/{len(self.route) - 1}) by {self.exec_source} [{signal}] dxy {dxy[b]:.4f} "
                      f"z {p[2]:.3f} after {o.step - self.stage_start} steps, {self.rejects} rejections")
            self.k += 1
            if self.k < len(self.route):
                self._changed = True
                self._new_stage(o.step)
            return ev
        a = self.route[self.k - 1]
        for j in range(5):
            if j not in (a, b) and dxy[j] < 0.012 and p[2] < 0.10 and (not self.wrong or self.wrong[-1]["target"] != j):
                self.wrong.append({"target": j, "step": o.step, "dxy": round(float(dxy[j]), 4)})
                ev.append(f"WRONG target T{j} dxy {dxy[j]:.4f} z {p[2]:.3f}")
        return ev

    def forced_plan(self, o):
        """Return the recovery primitive after `ladder` departures or a stage timeout, or None."""
        if self.k >= len(self.route):
            return None
        late = o.step - self.stage_start >= self.stage_timeout
        if self.departures < self.ladder_max and not late:
            return None
        why = "stage timeout" if late else f"{self.departures} departures"
        self.departures, self.stage_start = 0, o.step
        p = np.asarray(o.p, dtype=float)
        B3 = np.array([self.B[0], self.B[1], DEMO_Z])
        near_b = np.linalg.norm(p[:2] - self.B) < WS_R + 0.01
        if self.field_contact:
            name = f"field moves onto the target (push the button equivalent; {why})"
            if near_b:
                pts = line(p, B3, 0.01) + [B3] * 4
            else:
                arc = self._arc_from(p)
                pts = line(p, arc[0], 0.01) + arc + line(arc[-1], B3, 0.01) + [B3] * 4
        else:
            name = f"field re-hands off on the arc short of the target ({why})"
            goal = self._stage.goal.copy()
            if near_b:
                pts = line(p, goal, 0.01) + [goal] * 8
            else:
                arc = self._arc_from(p)
                pts = line(p, arc[0], 0.01) + arc + [goal] * 8
        self.exec_source = "field primitive"
        self.primitives.append({"step": o.step, "target": int(self.route[self.k]), "name": name})
        return {"name": name, "points": pts, "grippers": [0.0] * len(pts)}

    def _arc_from(self, p):
        """Return the remaining demonstrated arc from the point closest to p (from A's end on the wrong side)."""
        i = int(np.linalg.norm(self._stage.arc[:, :2] - p[:2], axis=1).argmin())
        lat = float((p[:2] - (self.A + self.B) / 2) @ self.v)
        along = float((p[:2] - self.A) @ (self.B - self.A) / np.linalg.norm(self.B - self.A) ** 2)
        if lat < -0.01 and 0.0 < along < 1.0:
            i = 0
        return list(self._stage.arc[i:])

    def ledger(self) -> dict:
        """Return the stage ledger for the run record."""
        who = [r["who"] for r in self.reaches[1:]]
        end = None
        if self.last_p is not None and self.k < len(self.route):
            end = {"target": int(self.route[self.k]), "exec_source": self.exec_source, "step": self.last_step,
                   "dxy": round(float(np.linalg.norm(self.last_p[:2] - self.B)), 4), "z": round(float(self.last_p[2]), 4)}
        return {"end": end, "route": self.route, "sides": self.sides, "stage": self._stage.name, "k": self.k,
                "reaches": self.reaches, "reach_by": {w: who.count(w) for w in sorted(set(who))}, "wrong": self.wrong,
                "primitives": self.primitives, "checks": self.checks, "field_contact": self.field_contact,
                "cue_reaches": self.cue_reaches, "path_m": {k: round(v, 3) for k, v in self.path_by.items()},
                "grasps": who}
