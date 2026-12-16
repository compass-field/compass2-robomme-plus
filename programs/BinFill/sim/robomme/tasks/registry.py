"""Task registry: the one place where a task plugs into the Compass2 framework. EMPTY in the base.

The framework (runtime, plus_episode, plus_run, the fake PlusSim harness, run.py, the pool regression hook) is
task-agnostic; it looks a task up here by its official RoboMME task name. A task registers itself by adding ONE
line to `_REGISTERED` below that imports its spec module (see tasks/template.py for a complete, documented
example), e.g.

    _REGISTERED = [
    "tasks.binfill_plus","tasks.mytask_plus"]          # module defines SPEC = TaskSpec(...)

Nothing else in the framework is edited for a task. Keep task code in its own files:
  sim/robomme/tasks/<task>_plus.py          the field + SPEC (and its premises, evidence and trackers)
  sim/robomme/tools/<task>/                 offline tools (demo analysis, injection factory, suites)
  skills/sim/robomme/<task>/                compile/rebuild prompts and schemas, opts.json, SKILL.md
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass, field as dc_field
from typing import Callable, Optional


@dataclass
class TaskSpec:
    """How the framework runs one task.

    name        official RoboMME task name (the simulator env id), e.g. the {TASK} of the dev brief
    build_plus  "module:function"; function(ctx: PlusContext) -> task field (the runtime interface: stage,
                stage_changed, update, forced_plan?, before_query?, gripper?, on_decision?, ledger). Called by
                plus_run.run_plus_episode after the reset, the video fetch and the layout dump. May raise: the
                runner then falls back to the policy with the task instruction (tasks/safe_field.py).
    orig_field  "module:Class" of an original-RoboMME field for run.py's arms (Class(compiled, regions,
                instruction, **opts)); optional.
    robot       "gripper" (8-D joint action, gripper in [-1, 1]) or "tool" (7 joints, gripper channel fixed;
                see tool_runtime.py and the Plus interface table)
    skill       skill directory name under skills/sim/robomme/ (compile/rebuild prompts, schemas, opts.json)
    injector    "module:function" for tools/fake_plus (function(env, spec, log) -> injector); optional
    opts        default keyword options for build_plus / the field (overridden by skills/.../opts.json, then by
                --opts on the command line)
    """
    name: str
    build_plus: str
    orig_field: Optional[str] = None
    robot: str = "gripper"
    skill: Optional[str] = None
    injector: Optional[str] = None
    opts: dict = dc_field(default_factory=dict)


TASKS: dict[str, TaskSpec] = {}

# Spec modules to import at registry load time (each defines SPEC). Empty in the base.
_REGISTERED: list[str] = ["tasks.binfill_plus"]


def register(spec: TaskSpec) -> TaskSpec:
    if spec.robot not in ("gripper", "tool"):
        raise ValueError(f"{spec.name}: robot must be 'gripper' or 'tool', not {spec.robot!r}")
    TASKS[spec.name] = spec
    return spec


def get(name: str) -> TaskSpec:
    if name not in TASKS:
        raise KeyError(f"task {name!r} is not registered: add its spec module to tasks/registry.py:_REGISTERED "
                       f"(registered: {sorted(TASKS) or 'none'}; template: tasks/template.py)")
    return TASKS[name]


def resolve(ref: str) -> Callable:
    """Import "module:attr"."""
    mod, attr = ref.split(":")
    return getattr(importlib.import_module(mod), attr)


for _m in _REGISTERED:
    register(importlib.import_module(_m).SPEC)
