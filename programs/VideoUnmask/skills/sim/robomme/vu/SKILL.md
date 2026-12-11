# VideoUnmask (vu) fine skill

- Entry point: `plus_run.py --task VideoUnmask` (`tasks/vu_plus.py:SPEC`).
- Official goal: Watch the conditioning video showing cubes hidden under containers, then pick up (and put down between picks) the requested target containers in the specified order without lifting wrong containers.
- Plus patterns: sequential reveal-then-cover, multi-cube & multi-target instructions (`all containers hiding X cubes`), distractor cube colors + empty containers, tall static occluders blocking the front camera (requiring front+wrist fusion), rotated containers, and perceptual lighting variations (`light_ring_pattern`).
- Design: geometry-first multi-view cube-to-container binding (`plus_geo` on front+wrist RGB-D) -> `evidence_check` self-checks -> `ctx.compile()` / `AnswerSheet.ask()` fallback only when uncertain -> per-target stages (`approach` -> `grasp` -> `lift` with closed-grip hold -> `putdown` -> `lower` -> forced `release` -> `retreat`) with fresh non-target `Bump`s (`half_z = max(0.065, btop)`, `transit_z = 0.25`), `PremiseMonitor`, and wrist-friendly `pregrasp` / post-`reopen` reperception (`FailureCounter` offsets).
