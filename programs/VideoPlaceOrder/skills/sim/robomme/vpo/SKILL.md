# VideoPlaceOrder fine skill

- Entry point: `plus_run.py --task VideoPlaceOrder ...`, registered via `tasks/vpo_plus.py:SPEC`.
- Task: watch the conditioning video, identify the requested cube and the ordinal target pad it was placed on (ignoring distractor cube sequences, button presses, and table returns), track all targets continuously through swaps during the video and live execution, pick up the requested cube, place it on the resolved target pad, release cleanly, and retreat straight upward.
- Mechanisms:
  - Geometry-first detection (`tasks/plus_geo.py`, `h_min=0.003`) separates flat targets, cubes, and button without colour dependency; white-balanced + raw chromaticity scores bind the requested cube colour.
  - Occlusion-aware slot-anchored tracker (`SlotTargetTracker`) tracks N identical targets across up to 512 sampled video frames and every live execution step, using depth-ray occlusion checks and velocity-gated anchoring.
  - Evidence self-checks (`tasks/evidence_check.py`) + uncertainty-triggered `AnswerSheet` calls (`max_model_calls=4`, `timeout=95s`, 1 attempt) + `FallbackLadder` (`needs_memory=True` for target selection).
  - Runtime premises (`tasks/premises.py`): `TargetStillThere` (resolved mechanically by the live tracker when unambiguous, else 1 model call) and `CubeStillThere`.
  - Potential-field stages (`field.py`): fresh non-shared bumps per stage, policy-controlled grasp inside `W_k` with hover-bound pre-grasp descent and approach-switching retry, verified lift, guarded carry, policy-preferred placement with timeout fallback, 10-step open dwell, and straight-up retreat to `z=0.16m`.
