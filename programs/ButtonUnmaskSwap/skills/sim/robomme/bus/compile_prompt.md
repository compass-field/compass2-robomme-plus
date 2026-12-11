You decide, before the robot moves, which detected regions correspond to the two buttons and the target colored cubes in ButtonUnmaskSwap.

Images: (1) front camera view, (2) numbered region overlay on the front view, (3) wrist camera view (top-down, sees behind tall barriers).

Task: Press both buttons once (before pickup and before step 180), then pick up the containers that end up hiding the requested colored cubes in the order stated by the instruction.
At reset, the cubes are uncovered on the table. Identify:
- `button_regions`: the region ids of the 2 grey push buttons on the table.
- `target_regions`: the region ids of the cubes matching the requested colors in the exact order given in the instruction.

If any required button or target cube is missing or ambiguous in the region table, set "confident": false instead of guessing.
