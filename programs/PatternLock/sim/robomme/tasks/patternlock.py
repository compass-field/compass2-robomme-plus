"""Task field for RoboMME PatternLock: retrace with the stick the node pattern shown in the demonstration.

The robot holds a stick and has no gripper (ROBOT = "stick": run.py uses stick_runtime.StickEpisode). The
field brings the tip near each next node; the touch itself is left to the policy inside W_k.

Compiled decision (compile step before control, merged with the demonstration trackers):
  {"sequence": [node ids], "decided_by": "model", "notes": str,
   "tracker_tip": [...], "tracker_red": [...], "start_node": int, "n": int, "crosscheck": {...}}
Node ids: row * n + col, row along world +x (image top -> bottom), col along world +y (image left -> right);
this is also the source's index (PatternLock.py:204-234). The model's sequence is always the one executed
(tools/patternlock/model_compile.py: one call, a second call on any disagreement with the trackers or the
mechanical checks, the second answer used). The trackers and the checks (adjacent nodes, no repeat, starts
where the stick is at reset) are only logged here in `checks`. A decision not made by the model is refused.

Evaluator (PatternLock.py:297-351, 371-434; utils/subgoal_evaluate_func.py:548-572):
  touch    : stick tip (tcp) within 0.01 m (xy) of a node centre and tcp z < 0.10
  stages   : after the demo the robot is put on node seq[0]; then one stage per next node seq[1..]
  failure  : in the stage of seq[k], touching any node other than seq[k] and seq[k-1] fails at once
  success  : all stages done and the last len(seq) distinct touches equal seq
Transition predicate (no model, no simulator state): touch = measured tip (eef_state, proprioception) within
TOUCH_XY of the fitted node centre and below TOUCH_ZMAX (stricter than the evaluator, so the ledger can lag
but not run ahead), or (highlight=True) the target node shows the benchmark's red highlight while the tip is
within HIGHLIGHT_R. Calibrated on outcomes: the highlight came on with the tip measured 0.0072-0.0111 m from
the fitted centre, so the fitted centres are off by up to about 2 mm and the highlight closes that gap.

Field per stage k (target T = seq[k], previous P = seq[k-1]):
  goal      : `handoff` (0.03 m) short of T on the line P -> T, at z = 0.07 (the demo height): the policy
              makes the last centimetres and the touch
  workspace : cylinder radius 0.045 m around T, z <= 0.095, guard 0.5
  bumps     : every node except T and P: ellipsoid half (0.025, 0.025, 0.065) centred at z 0.05
              (covers the evaluator's 1 cm / z < 0.10 touch zone with 1.5 cm margin)
  prompt    : the task instruction (the policy's training prompt; no stage wording exists for this task)
  recovery  : after `ladder` (2) departures from the workspace, or `stage_timeout` (64) steps:
              field_contact=True  -> COMPASS (adaptive W_k): empty workspace, the field moves the tip onto T
              field_contact=False -> COMPASS (fixed W_k): the field re-hands off at the goal, travelling above
                                     z 0.12, and holds
  field_contact=False also lifts every correction point within 0.02 m (xy) of any node but P to z 0.11
  (wrapper around runtime.correction_path below), so corrections never bring the tip into a touch zone.
  hover=True (not among the delivered options): hand off directly above T at z 0.12.
Stage ledger m: touches (node, step, who, measured xy distance and z), wrong touches seen, primitives, checks.
"""
from __future__ import annotations

import numpy as np

import runtime
from field import Bump, Stage, Workspace
from tools.patternlock.pattern import RED_MIN, TOUCH_Z, check_sequence, fit_grid, red_counts
from perception import backproject
from tasks.common import FIELD_CONTACT, line

TOUCH_XY = 0.007          # ledger touch radius (evaluator 0.010; fitted node centres are within ~2 mm)
TOUCH_ZMAX = 0.095        # ledger touch height (evaluator z < 0.10)
BUMP_HALF = np.array([0.025, 0.025, 0.065])   # semi-axes of a node bump, metres
BUMP_Z = 0.05             # height of the node bump centres, metres
HIGHLIGHT_R = 0.035       # look for the target's highlight while the tip is this close (xy)
HOVER_Z = 0.12            # field_contact=False: handoff height above the next node (evaluator touch needs z < 0.10)
NO_CONTACT_FLOOR = 0.11   # field_contact=False: corrections and primitives never go below this height


# ---- touch-free field corrections (field_contact=False) ----------------------------------------------
# runtime.run_episode computes corrections with field.correction_path and has no hook to post-process them.
# Importing this module (only PatternLock runs do) wraps runtime.correction_path in that process: for a stage
# carrying `no_touch_xy`, every correction point within NO_TOUCH_R (xy) of those nodes is lifted to
# NO_CONTACT_FLOOR, so a correction never brings the tip into a node's touch zone.
NO_TOUCH_R = 0.02         # metres
_orig_correction_path = runtime.correction_path


def _correction_path_no_touch(stage, start, steps, *a, **kw):
    """Compute `runtime.correction_path` and lift the points near the stage's `no_touch_xy` nodes."""
    path, info = _orig_correction_path(stage, start, steps, *a, **kw)
    zones = getattr(stage, "no_touch_xy", None)
    if zones is not None and len(path):
        d = np.linalg.norm(path[:, None, :2] - zones[None, :, :2], axis=-1).min(1)
        low = (d < NO_TOUCH_R) & (path[:, 2] < NO_CONTACT_FLOOR)
        if low.any():
            path = path.copy()
            path[low, 2] = NO_CONTACT_FLOOR
            info["lifted_points"] = int(low.sum())
    return path, info


runtime.correction_path = _correction_path_no_touch


class PatternLockField:
    """Task field of PatternLock.

    Args:
        compiled: The compiled decision (see the module docstring).
        regions: The region table of the reset frame (used to fit the node grid).
        instruction: The task instruction.
        handoff: Distance of the stage goal short of the target node, metres.
        ws_radius: Radius of the policy workspace around the target node, metres.
        ladder: Departures from W_k that trigger the recovery primitive.
        stage_timeout: Steps in one stage that trigger the recovery primitive.
        prompt: Stage prompt; defaults to the instruction.
        field_contact: Allow the field to move the tip onto a node (COMPASS (adaptive W_k)).
        hover: With field_contact=False, hand off directly above the target node at HOVER_Z.
        highlight: Also accept the benchmark's red highlight on the target node as a touch.
    """

    ROBOT = "stick"     # run.py drives this task with the stick robot (stick_runtime.StickEpisode)

    def __init__(self, compiled: dict, regions: list, instruction: str, handoff: float = 0.03,
                 ws_radius: float = 0.045, ladder: int = 2, stage_timeout: int = 64, prompt: str | None = None,
                 field_contact: bool = True, hover: bool = False, highlight: bool = False):
        self.instruction, self.prompt = instruction, prompt or instruction
        # field_contact=False (COMPASS (fixed W_k)): the field never moves the tip onto a node itself; its
        # recovery re-hands off at the stage goal and its corrections are lifted clear of the touch zones
        # (with hover=True it hands off directly above the next node at HOVER_Z).
        self.field_contact, self.hover = field_contact and FIELD_CONTACT, hover
        # Second touch signal = the benchmark's red highlight on the target node (a rendered cue that mirrors
        # the evaluator's touch test; the target is never touched earlier in an episode, so red on it means
        # the evaluator counted it). Checked only while the tip is within HIGHLIGHT_R of the target.
        self.highlight, self.cue_touches = highlight, 0
        self.path_by = {}
        self.last_p = None
        self.handoff, self.ws_radius, self.ladder_max, self.stage_timeout = handoff, ws_radius, ladder, stage_timeout
        self.n, self.nodes, self.grid_info = fit_grid(regions)
        self.checks = []
        self.seq = self._choose(compiled)
        self.k = 1
        self.touches = [{"node": self.seq[0], "step": 0, "who": "reset (benchmark)"}]
        self.wrong, self.primitives = [], []
        self._changed = False
        self._new_stage(0)

    # ---- compiled decision and rules ---------------------------------------------------------------
    def _choose(self, c):
        """Return the compiled sequence and log the mechanical checks and the trackers against it.

        Raises:
            RuntimeError: If the compiled decision was not made by the model.
        """
        if c.get("decided_by") != "model" or not c.get("sequence"):
            raise RuntimeError("no model decision for this episode (compiled.json not decided by the model)")
        n, start = self.n, c.get("start_node")
        tip, red, model = c.get("tracker_tip") or [], c.get("tracker_red") or [], [int(s) for s in c["sequence"]]
        errs = check_sequence(n, model)
        if start is not None and model[0] != start:
            errs.append(f"does not start at the reset node {start}")
        if errs:
            self.checks.append(f"model sequence fails mechanical checks: {errs}")
        if model != tip:
            self.checks.append(f"model sequence {model} != tracker A {tip}")
        if model != red:
            self.checks.append(f"model sequence {model} != tracker B {red}")
        self.checks.append("sequence from model")
        return model

    # ---- stage ---------------------------------------------------------------------------------------
    def _new_stage(self, step):
        """Build the field of stage k (target seq[k], previous seq[k-1]) and reset the stage counters."""
        self.stage_start, self.departures, self.rejects = step, 0, 0
        self.exec_source = "policy"
        k = min(self.k, len(self.seq) - 1)
        T, P = self.nodes[self.seq[k]], self.nodes[self.seq[k - 1]]
        d = T[:2] - P[:2]
        d = d / (np.linalg.norm(d) + 1e-9)
        # Hand-off `handoff` short of T at the demo height. With field_contact=False corrections are filtered
        # (see _correction_path_no_touch) so they never enter any node's touch zone except P's, where the tip
        # already is. hover=True hands off directly above T at HOVER_Z instead.
        if self.hover and not self.field_contact:
            goal = np.array([T[0], T[1], HOVER_Z])
            z_max, floor = HOVER_Z + 0.01, NO_CONTACT_FLOOR
        else:
            goal = np.array([T[0] - self.handoff * d[0], T[1] - self.handoff * d[1], TOUCH_Z])
            z_max, floor = 0.095, 0.04
        bumps = [Bump(f"node{j}", np.array([c[0], c[1], BUMP_Z]), BUMP_HALF.copy())
                 for j, c in enumerate(self.nodes) if j not in (self.seq[k], self.seq[k - 1])]
        ws = Workspace(np.array([T[0], T[1], TOUCH_Z]), self.ws_radius, z_max, guard=0.5)
        self._stage = Stage(f"move{k}:{self.seq[k - 1]}->{self.seq[k]}", goal, np.array([0.06, 0.06, 0.06]), ws,
                            bumps, prompt=self.prompt, gripper=0.0, transit_z=0.20, floor_z=floor)
        if not self.field_contact:
            self._stage.no_touch_xy = np.array([c for j, c in enumerate(self.nodes) if j != self.seq[k - 1]])

    def stage(self) -> Stage:
        """Return the field of the current stage."""
        return self._stage

    def stage_changed(self) -> bool:
        """Return whether the stage changed since the last call, and clear the flag."""
        ch, self._changed = self._changed, False
        return ch

    # ---- feedback ------------------------------------------------------------------------------------
    def on_decision(self, dec):
        """Record the source of the next actions and count rejections and departures from W_k."""
        self.exec_source = "policy" if dec["accept"] else "field correction"
        if not dec["accept"]:
            self.rejects += 1
            if dec["inside_workspace"]:
                self.departures += 1

    def update(self, o) -> list[str]:
        """Evaluate the transition predicate (a touch of the target node) and update the stage ledger.

        Returns:
            Event strings for the run log.
        """
        ev = []
        p = np.asarray(o.p, dtype=float)
        if self.last_p is not None:     # tip path length by who drove the executed action
            self.path_by[self.exec_source] = self.path_by.get(self.exec_source, 0.0) + float(np.linalg.norm(p - self.last_p))
        self.last_p, self.last_step = p, o.step
        dxy = np.linalg.norm(self.nodes[:, :2] - p[:2], axis=1)
        j = int(dxy.argmin())
        cue = None
        if self.highlight and self.k < len(self.seq) and dxy[self.seq[self.k]] < HIGHLIGHT_R:
            tgt = self.seq[self.k]
            reds = red_counts(o.rgb, backproject(o.depth, o.extrinsic), self.nodes[tgt:tgt + 1])[0]
            if reds >= RED_MIN and not (p[2] < TOUCH_ZMAX and dxy[tgt] < TOUCH_XY):
                cue = reds
                j = tgt
        if cue is not None or (p[2] < TOUCH_ZMAX and dxy[j] < TOUCH_XY):
            if self.k < len(self.seq) and j == self.seq[self.k]:
                who = self.exec_source
                self.touches.append({"node": j, "step": o.step, "who": who, "assisted": self.rejects > 0,
                                     "dxy": round(float(dxy[j]), 4), "z": round(float(p[2]), 4),
                                     "signal": "geometry" if cue is None else f"highlight ({cue} red px)"})
                if cue is not None:
                    self.cue_touches += 1
                ev.append(f"touch node {j} ({self.k}/{len(self.seq) - 1}) by {who} [{'geometry' if cue is None else 'highlight'}] dxy {dxy[j]:.4f} z {p[2]:.3f} "
                          f"after {o.step - self.stage_start} steps, {self.rejects} rejections")
                self.k += 1
                self._changed = True
                self._new_stage(o.step)
            elif j not in (self.seq[self.k - 1], self.seq[min(self.k, len(self.seq) - 1)]) and \
                    (not self.wrong or self.wrong[-1]["node"] != j):
                self.wrong.append({"node": j, "step": o.step, "dxy": round(float(dxy[j]), 4)})
                ev.append(f"WRONG touch node {j} dxy {dxy[j]:.4f} z {p[2]:.3f}")
        return ev

    def forced_plan(self, o):
        """Return the recovery primitive after `ladder` departures or a stage timeout, or None."""
        if self.k >= len(self.seq):
            return None
        late = o.step - self.stage_start >= self.stage_timeout
        if self.departures < self.ladder_max and not late:
            return None
        T = self.nodes[self.seq[self.k]]
        why = "stage timeout" if late else f"{self.departures} departures"
        if self.field_contact:
            target = np.array([T[0], T[1], TOUCH_Z])
            name = f"field moves onto the node ({why})"
        elif self.hover:
            target = np.array([T[0], T[1], NO_CONTACT_FLOOR])
            name = f"field re-hands off just above the node ({why})"
        else:
            target = self._stage.goal.copy()
            name = f"field re-hands off short of the node ({why})"
        self.departures, self.stage_start = 0, o.step
        self.exec_source = "field primitive"
        # Travel above the touch height (z 0.12 > 0.10) so the path cannot touch another node, then descend.
        p = np.asarray(o.p, dtype=float)
        up = np.array([p[0], p[1], max(p[2], 0.12)])
        over = np.array([T[0], T[1], max(p[2], 0.12)])
        near = np.linalg.norm(p[:2] - T[:2]) < self.ws_radius
        if self.field_contact:
            pts = line(p, target, step=0.01) if near else line(p, up, 0.01) + line(up, over, 0.01) + line(over, target, 0.01)
            pts += [target] * 4
        else:   # rise first, travel at >= 0.12, descend at the hand-off point; hold so the policy starts from rest
            over = np.array([target[0], target[1], max(p[2], 0.12)])
            pts = line(p, up, 0.01) + line(up, over, 0.01) + line(over, target, 0.01) + [target] * 8
        self.primitives.append({"step": o.step, "node": int(self.seq[self.k]), "name": name})
        return {"name": name, "points": pts, "grippers": [0.0] * len(pts)}

    def ledger(self) -> dict:
        """Return the stage ledger for the run record."""
        who = [t["who"] for t in self.touches[1:]]
        end = None
        if getattr(self, "last_p", None) is not None and self.k < len(self.seq):
            # The ledger's touch radius is stricter than the evaluator's: on a success the last touch can be
            # counted by the evaluator only. Record who was executing and how close the tip was.
            T = self.nodes[self.seq[self.k]]
            end = {"target": int(self.seq[self.k]), "exec_source": self.exec_source, "step": self.last_step,
                   "dxy": round(float(np.linalg.norm(self.last_p[:2] - T[:2])), 4), "z": round(float(self.last_p[2]), 4)}
        return {"end": end, "sequence": self.seq, "stage": self._stage.name, "k": self.k, "touches": self.touches,
                "touch_by": {w: who.count(w) for w in sorted(set(who))}, "wrong": self.wrong,
                "primitives": self.primitives, "checks": self.checks, "field_contact": self.field_contact,
                "cue_touches": self.cue_touches,
                "path_m": {k: round(v, 3) for k, v in self.path_by.items()}, "grid": self.grid_info, "n": self.n,
                "grasps": who}
