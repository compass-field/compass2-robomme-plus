# ButtonUnmaskSwap (`bus`) fine skill

- Entry point: `plus_run.py --task ButtonUnmaskSwap` (`tasks/bus_plus.py:SPEC`).
- Instruction: press both buttons once (before pickup and before control step 180), then pick up the containers hiding the requested colored cubes in order (with putdown between consecutive picks).
- Plus patterns: 7-11 cubes (target colors + distractors) uncovered at t=0..9, covered by uniform white containers at t=10; 2x swap speed; continuous container motion on hard; tall static occluder wall blocking front view (wrist view sees over it).
- Stages: channel-potential button press 1 & 2 -> bounded settle wait (skipped if continuous motion) -> per-target approach + policy pick (with pre-grasp anti-hover descent) -> putdown & retreat between picks.
- Premises & uncertainty: `TargetContainerKnown` checks tracker health / occlusion; resolves via multi-frame evidence or `AnswerSheet` look-and-answer / rebuild.
