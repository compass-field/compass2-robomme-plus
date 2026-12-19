"""TEMPLATE: how a RoboMME-Plus task plugs into the Compass2 base. Not registered; copy it, do not import it.

Copy to `tasks/<task>_plus.py`, rename the classes, replace every "TODO" with your task's logic, and add
`"tasks.<task>_plus"` to `tasks/registry.py:_REGISTERED`. Then

    plus_run.py --task <Task> ...                       runs it on the Plus training sim (one counted start)
    tools/fake_plus/fake_plus_sim.py <ep> <out> 1300 --task <Task> [--inject '{...}']   runs it on ORIGINAL RoboMME
    regress.sh --repo <dev dir>/code --rev <commit> --task <Task> ...          runs it on the GPU pool pool

The pieces, in the order a decision flows through them:

  build_plus(ctx)       after the reset: read the conditioning video (ctx.dump/demo.npz: rgb, depth, eef, gripper,
                        joints per frame; ctx.reset: the first execution packet), run your evidence tools, run the
                        evidence self-checks (tasks/evidence_check.py), call the model only where the evidence is
                        uncertain or the instruction needs a reading of the video (ctx.compile() /
                        tasks/answer_sheet.py), and return the field.
  the field             stages (field.Stage: goal, tolerance, policy workspace W_k, non-target bumps, stage prompt),
                        transitions from measured feedback, forced primitives (field-made motions as channel stages),
                        and a PremiseMonitor (tasks/premises.py) that holds irreversible actions while a premise is
                        broken and resolves breaks without the model where it can.
  fallbacks             every failure degrades: evidence -> look-and-answer call -> heuristic that keeps memory ->
                        (only for steps that need no memory) the policy with the instruction
                        (tasks/plus_retry.FallbackLadder; tasks/safe_field.SafeField wraps the whole field).

Runtime interface of a field (runtime.run_episode): stage() -> Stage; stage_changed() -> bool; update(o) -> list of
event strings (called after every step with the new StepObs `o`); optional forced_plan(o) -> {"name", "points",
"grippers"} | None (a field-made motion; name it with "contact" if the field makes contact itself);
before_query(o) -> events; gripper(o, cmd) -> cmd; on_decision(dec); ledger() -> dict (goes to the run record:
put the premise ledger, fallback counts and model-call triggers there).
"""
from __future__ import annotations

import numpy as np

from field import Stage, Workspace
from tasks.premises import BROKEN, OK, UNKNOWN, Check, Premise, PremiseMonitor, Resolution
from tasks.registry import TaskSpec

# SPEC = TaskSpec(name="<Task>", build_plus="tasks.<task>_plus:build_plus", skill="<task>",
#                 injector="tools.<task>.inject:make", opts={"max_model_calls": 6})
SPEC_EXAMPLE = TaskSpec(name="TEMPLATE", build_plus="tasks.template:build_plus", skill=None)


class TargetStillThere(Premise):
    """Example premise: the chosen target is still seen near where the decision put it.

    TODO: implement `seen_near(o, xy)` with your own detector (tasks/plus_geo.py: geometry first, colour only as an
    attribute). Return UNKNOWN when the place cannot be seen (arm or another object in the way), not BROKEN.
    """
    name = "target_still_there"
    cost = 0
    stale_after = None

    def __init__(self, xy, radius=0.02):
        self.xy, self.radius = np.asarray(xy, dtype=float), radius

    def check(self, o, step):
        seen = self.seen_near(o, self.xy)
        if seen is None:
            return Check(UNKNOWN, "place not visible")
        return Check(OK) if seen else Check(BROKEN, "target not seen at its place")

    def seen_near(self, o, xy):        # TODO
        return None

    def resolve(self, window):         # TODO: the target's own evidence over the kept frames, no model call
        return None

    def best_guess(self, window):      # TODO: the mechanical best guess (marked uncertain by the monitor)
        return Resolution(True, self.xy.tolist(), "best_guess:stay")


class TemplateField:
    """Minimal two-stage field: bring the tool over the target, then hand the stage to the policy."""

    def __init__(self, ctx, target_xy, approach_z=0.15):
        self.ctx, self.log = ctx, ctx.log
        self.target = np.asarray(target_xy, dtype=float)
        self.approach_z = approach_z
        self.k, self._changed = 0, True
        self.events = []
        self.monitor = PremiseMonitor([TargetStillThere(self.target)], step_limit=ctx.step_limit,
                                      reserve=int(ctx.opts.get("reserve_steps", 150)),   # TODO: measure it
                                      rebuild=self._rebuild, on_resolved=self._resolved, log=ctx.log, trace=ctx.trace)
        self._stages = self._make_stages()

    def _make_stages(self):
        g = np.array([*self.target[:2], self.approach_z])
        return [Stage("approach", g, [0.02, 0.02, 0.03], Workspace(g, 0.04, self.approach_z + 0.05), [],
                      prompt=self.ctx.instruction),                 # TODO: a stage prompt the policy knows
                Stage("act", g, [0.03, 0.03, 0.05], Workspace(g, 0.10, 0.30), [], prompt=self.ctx.instruction)]

    # ---- premise resolution
    def _rebuild(self, window, info):
        text = f"Why: {info['reason']}; broken: {info['broken']}; readings: {info['why']}\n"    # TODO: your reading
        ans, regions = self.ctx.rebuild(window.frames, text)
        if not ans or ans.get("confident") is False:
            return None
        return Resolution(True, ans, "model")     # TODO: map the answer (may name NEW state) to a fact

    def _resolved(self, name, r: Resolution):
        if name == "target_still_there" and r.value is not None:
            # TODO: apply the new fact, rebuild stages, reset timers; the runtime drops the remaining plan
            self._stages = self._make_stages()
            self._changed = True

    # ---- runtime interface
    def stage(self):
        return self._stages[min(self.k, len(self._stages) - 1)]

    def stage_changed(self):
        c, self._changed = self._changed, False
        return c

    def update(self, o):
        ev = []
        self.monitor.update(o, o.step)
        if self.k == 0 and np.linalg.norm(o.p - self.stage().goal) < 0.02 and not self.monitor.hold:
            self.k, self._changed = 1, True
            ev.append("approach done")
        return ev

    def ledger(self):
        return {"stage": self.stage().name, "premises": self.monitor.ledger()}


def build_plus(ctx):
    """Example build: one compile call; its answer names a region id; the field targets that region.

    TODO: replace with your evidence tools first; call the model only where the evidence is uncertain.
    """
    ans = ctx.compile() if ctx.skill is not None else None
    regions = {r["id"]: r for r in ctx.regions}
    if not ans or ans.get("target_region") not in regions:
        raise RuntimeError("no usable compile answer")     # -> SafeField: the policy with the instruction
    return TemplateField(ctx, regions[ans["target_region"]]["centre"][:2])
