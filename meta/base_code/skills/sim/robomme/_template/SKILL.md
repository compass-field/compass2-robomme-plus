# <Task> fine skill (TEMPLATE)

Copy this directory to `skills/sim/robomme/<task>/` (lower-case task name) and fill it in while you develop.
At freeze it documents, for a reader who has only this file and the code:

- Entry point: `plus_run.py --task <Task> ...` and the registry entry (`tasks/<task>_plus.py:SPEC`).
- What the instruction asks, in the official words; the Plus changes you observed in the demos (as patterns, not
  as constants fitted to three scenes).
- Stages, premises (what each checks, how a break is resolved), evidence self-checks, model-call triggers and
  their budget, fallbacks, step budget per stage.
- Files: compile_prompt.md + compiled.schema.json + compile.json (compile call), rebuild/ (rebuild call),
  opts.json (default options).
