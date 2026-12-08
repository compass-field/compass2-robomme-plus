"""Exception guard for a task field (RoboMME-Plus, COMPASS2; shared module, used by plus_run_vu.py).

`SafeField(task, instruction, log)` forwards every call runtime.run_episode makes (stage, forced_plan, before_query,
gripper, update, stage_changed, on_decision, ledger). The first exception in any of them is logged with its traceback
and the field is retired for the rest of the episode: from then on the stage is `policy_stage(instruction)` (the
policy acts on the task instruction, every chunk accepted, no field primitives, no gripper override), so the episode
keeps acting until its step limit instead of ending with an error. `PolicyOnly(instruction)` is the same stage from
the start (no compiled field at all).

Two guards share this module:
  - `SafeField(task, instruction, log)` + `PolicyOnly` + `policy_stage(prompt)` (VideoUnmask, plus_run_vu.py);
  - `GuardField(field, instruction, log, why=None)` + `policy_stage_at(p, prompt)` (VideoUnmaskSwap,
    plus_run_vus.py): the same forwarding and fallback; `GuardField(None, instruction, log, why=...)` is the policy
    fallback from the first step, and the fallback stage keeps the current TCP as its goal.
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


# ---- VideoUnmaskSwap guard (vus-plus-v2)
def policy_stage_at(p, prompt: str, name: str = "policy") -> Stage:
    """A stage that hands every step to the policy: the workspace contains the whole reachable space."""
    p = np.asarray(p if p is not None else [0.0, 0.0, 0.3], dtype=float)
    return Stage(name, p, [1.0] * 3, Workspace(p, 10.0, 10.0), [], prompt=prompt, gripper=1.0)


class GuardField:
    def __init__(self, field, instruction: str, log=None, why: str | None = None):
        self.inner = field
        self.instruction = instruction
        self.log = log
        self.failed = why if field is None else None
        self.errors = []
        self._p = None
        self._changed = False
        self._stage = None

    def __getattr__(self, name):          # attributes the runner or a rebuild reads (kept, tracker, ...)
        inner = self.__dict__.get("inner")
        if inner is None:
            raise AttributeError(name)
        return getattr(inner, name)

    def _fail(self, where, exc):
        tb = traceback.format_exc()
        self.errors.append({"where": where, "error": repr(exc), "traceback": tb[-2000:]})
        if self.failed is None:
            self.failed = f"{where}: {exc!r}"
            self._changed = True
            if self.log:
                self.log(f"field error in {where}: {exc!r}; the policy continues alone with the task instruction\n{tb}")

    def _call(self, where, fn, *a, default=None):
        if self.failed is not None:
            return default
        try:
            return fn(*a)
        except Exception as exc:          # noqa: BLE001 - any field error degrades to the policy
            self._fail(where, exc)
            return default

    def _policy(self):
        if self._stage is None:
            self._stage = policy_stage_at(self._p, self.instruction)
        return self._stage

    # ---- the runtime's interface
    def stage(self):
        if self.failed is None and self.inner is not None:
            s = self._call("stage", self.inner.stage)
            if s is not None:
                return s
        return self._policy()

    def stage_changed(self) -> bool:
        if self.failed is not None:
            c, self._changed = self._changed, False
            return c
        if self.inner is None:
            return self._take_changed()
        return bool(self._call("stage_changed", self.inner.stage_changed, default=False)) or self._take_changed()

    def _take_changed(self):
        c, self._changed = self._changed, False
        return c

    def update(self, o):
        self._p = np.asarray(o.p, dtype=float).copy()
        if self.inner is None:
            return []
        return self._call("update", self.inner.update, o, default=[]) or []

    def forced_plan(self, o):
        self._p = np.asarray(o.p, dtype=float).copy()
        if self.inner is None or not hasattr(self.inner, "forced_plan"):
            return None
        return self._call("forced_plan", self.inner.forced_plan, o)

    def before_query(self, o):
        self._p = np.asarray(o.p, dtype=float).copy()
        if self.inner is None or not hasattr(self.inner, "before_query"):
            return []
        return self._call("before_query", self.inner.before_query, o, default=[]) or []

    def gripper(self, o, cmd):
        if self.inner is None or not hasattr(self.inner, "gripper"):
            return cmd
        g = self._call("gripper", self.inner.gripper, o, cmd, default=cmd)
        return cmd if self.failed is not None else g

    def on_decision(self, dec):
        if self.inner is not None and hasattr(self.inner, "on_decision"):
            self._call("on_decision", self.inner.on_decision, dec)

    def ledger(self) -> dict:
        led = {}
        if self.inner is not None:
            try:
                led = dict(self.inner.ledger())
            except Exception as exc:      # noqa: BLE001
                led = {"ledger_error": repr(exc)}
        led["policy_fallback"] = self.failed
        led["field_errors"] = self.errors
        return led
