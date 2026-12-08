"""Never raise out of an episode: a guard around a Plus task field, and the policy fallback stage.

`SafeField(field, instruction, log)` forwards every call the runtime makes (stage, stage_changed, update,
forced_plan, before_query, gripper, on_decision, ledger). The first exception in any of them is logged and the
episode continues with the policy alone: the stage becomes `policy_stage` (the task instruction as the prompt and a
workspace that contains every chunk, so nothing is rejected), there are no field primitives and the gripper command
is the policy's. `SafeField(None, instruction, log, why=...)` is that policy fallback from the first step (the
runner uses it when no field could be built); `PolicyOnly(instruction, reason)` is the same (VideoUnmask Plus runner).
"""
from __future__ import annotations

import traceback

import numpy as np

from field import Stage, Workspace


def policy_stage(p, prompt: str, name: str = "policy") -> Stage:
    """A stage that hands every step to the policy: the workspace contains the whole reachable space."""
    p = np.asarray(p if p is not None else [0.0, 0.0, 0.3], dtype=float)
    return Stage(name, p, [1.0] * 3, Workspace(p, 10.0, 10.0), [], prompt=prompt, gripper=1.0)


class SafeField:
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
            self._stage = policy_stage(self._p, self.instruction)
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


def PolicyOnly(instruction: str, reason: str = "", log=None) -> SafeField:
    """The degenerate field from the first step: the policy with the task prompt for the whole episode."""
    return SafeField(None, instruction, log, why=reason or "policy only")
