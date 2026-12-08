"""Exception guard for a task field (RoboMME-Plus, COMPASS2; shared module, used by plus_run_vu.py).

`SafeField(task, instruction, log)` forwards every call runtime.run_episode makes (stage, forced_plan, before_query,
gripper, update, stage_changed, on_decision, ledger). The first exception in any of them is logged with its traceback
and the field is retired for the rest of the episode: from then on the stage is `policy_stage(instruction)` (the
policy acts on the task instruction, every chunk accepted, no field primitives, no gripper override), so the episode
keeps acting until its step limit instead of ending with an error. `PolicyOnly(instruction)` is the same stage from
the start (no compiled field at all).
"""
from __future__ import annotations

import traceback

import numpy as np

from field import Stage, Workspace


def policy_stage(prompt: str) -> Stage:
    """A stage that hands every step to the policy: an unbounded workspace, no bumps, the given prompt."""
    return Stage("policy (fallback)", goal=np.array([0.0, 0.0, 0.2]), sigma=np.array([1.0, 1.0, 1.0]),
                 workspace=Workspace(centre=np.zeros(3), radius=100.0, z_max=100.0), bumps=[], prompt=prompt,
                 gripper=None)


class PolicyOnly:
    """The degenerate field: the policy with the task prompt for the whole episode."""

    def __init__(self, instruction: str, reason: str = ""):
        self._stage = policy_stage(instruction)
        self.reason = reason

    def stage(self):
        return self._stage

    def forced_plan(self, o):
        return None

    def before_query(self, o):
        return []

    def gripper(self, o, cmd):
        return cmd

    def update(self, o):
        return []

    def stage_changed(self):
        return False

    def ledger(self):
        return {"policy_only": True, "reason": self.reason}


class SafeField:
    """Forward to `task`; on its first exception switch to PolicyOnly(instruction) for the rest of the episode."""

    def __init__(self, task, instruction: str, log=None):
        self.task = task
        self.fallback = None
        self.instruction = instruction
        self.log = log or (lambda m: None)
        self.errors = []
        self._changed = False

    def __getattr__(self, name):          # attributes the runner reads (occluders, tracker, ...)
        return getattr(self.__dict__["task"], name)

    def _call(self, name, default, *args):
        if self.fallback is None:
            try:
                return getattr(self.task, name)(*args)
            except Exception as exc:
                tb = traceback.format_exc()
                self.errors.append({"method": name, "error": repr(exc), "traceback": tb})
                self.log(f"field exception in {name}: {exc!r}; the policy acts on the task instruction from now on\n{tb}")
                self.fallback = PolicyOnly(self.instruction, reason=f"field exception in {name}: {exc!r}")
                self._changed = True
        return getattr(self.fallback, name)(*args) if hasattr(self.fallback, name) else default

    def stage(self):
        return self._call("stage", None)

    def forced_plan(self, o):
        return self._call("forced_plan", None, o)

    def before_query(self, o):
        return self._call("before_query", [], o)

    def gripper(self, o, cmd):
        return self._call("gripper", cmd, o, cmd)

    def update(self, o):
        return self._call("update", [], o)

    def stage_changed(self):
        if self._changed:
            self._changed = False
            return True
        return self._call("stage_changed", False)

    def on_decision(self, dec):
        if self.fallback is None and hasattr(self.task, "on_decision"):
            self._call("on_decision", None, dec)

    def ledger(self):
        try:
            led = self.task.ledger()
        except Exception as exc:
            led = {"ledger_error": repr(exc)}
        if isinstance(led, dict) and self.errors:
            led = dict(led, field_errors=[{k: e[k] for k in ("method", "error")} for e in self.errors])
        return led
