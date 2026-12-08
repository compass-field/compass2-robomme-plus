"""Graceful degradation for the Plus task fields: the episode keeps acting until its step limit whatever fails.

PolicyTask hands the whole episode (or the rest of it) to the frozen policy with one prompt: one stage whose workspace
is the whole table, no bumps, no gripper term, no field primitives. SafeTask wraps a task field: an exception in any of
its methods is logged once and the rest of the episode runs under the fallback task (the policy with the task prompt).
"""
from __future__ import annotations

import traceback

import numpy as np

from field import Stage, Workspace


class PolicyTask:
    """The policy alone with `prompt` (the field's last resort)."""

    def __init__(self, prompt: str, home, why: str = ""):
        self.prompt, self.why = prompt, why
        home = np.asarray(home, dtype=float)
        self._stage = Stage("policy", home.copy(), [1.0] * 3, Workspace(home.copy(), 3.0, 3.0), [], prompt=prompt,
                            gripper=None)
        self._changed = True

    def stage(self):
        return self._stage

    def stage_changed(self) -> bool:
        c, self._changed = self._changed, False
        return c

    def update(self, o) -> list:
        return []

    def forced_plan(self, o):
        return None

    def before_query(self, o) -> list:
        return []

    def gripper(self, o, cmd):
        return cmd

    def on_decision(self, dec):
        pass

    def ledger(self) -> dict:
        return {"fallback": "policy", "why": self.why, "prompt": self.prompt}


class SafeTask:
    """Wrap a task field; on any exception switch to `fallback()` (a PolicyTask) for the rest of the episode."""

    def __init__(self, inner, fallback, log=None, fallbacks=None):
        self.inner, self._fallback, self.log = inner, fallback, log
        self.fallbacks = fallbacks if fallbacks is not None else []
        self.failed = None
        self._switched = False

    def _fail(self, where, exc):
        tb = traceback.format_exc()
        self.failed = {"where": where, "error": repr(exc), "traceback": tb[-2000:]}
        self.fallbacks.append(f"field exception in {where}: policy with the task prompt")
        if self.log:
            self.log(f"field exception in {where}: {exc!r}; the policy continues with the task prompt\n{tb}")
        led = None
        try:
            led = self.inner.ledger()
        except Exception:
            pass
        self.inner = self._fallback()
        self.inner.why = f"{where}: {exc!r}"
        self.inner_ledger = led
        self._switched = True

    def _call(self, name, default, *args):
        try:
            return getattr(self.inner, name)(*args)
        except Exception as exc:
            if isinstance(self.inner, PolicyTask):
                return default
            self._fail(name, exc)
            try:
                return getattr(self.inner, name)(*args)
            except Exception:
                return default

    def stage(self):
        return self._call("stage", None)

    def stage_changed(self) -> bool:
        c = self._call("stage_changed", False)
        if self._switched:
            self._switched = False
            return True
        return c

    def update(self, o) -> list:
        ev = self._call("update", [], o)
        return ev if isinstance(ev, list) else []

    def forced_plan(self, o):
        return self._call("forced_plan", None, o)

    def before_query(self, o) -> list:
        return self._call("before_query", [], o)

    def gripper(self, o, cmd):
        return self._call("gripper", cmd, o, cmd)

    def on_decision(self, dec):
        return self._call("on_decision", None, dec)

    def ledger(self) -> dict:
        led = self._call("ledger", {}) or {}
        if self.failed:
            led = dict(led, field_failure=self.failed, field_ledger=getattr(self, "inner_ledger", None))
        return led
