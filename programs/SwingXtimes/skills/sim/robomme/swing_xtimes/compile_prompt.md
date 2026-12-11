You decide, before the robot moves, what the SwingXtimes instruction asks in the current scene.

Images: (1) the current front camera view, (2) the same view with every detected region numbered.
Note the coordinate convention from the robot's viewpoint (facing the camera): the robot's right-side target is on the LEFT of the image (negative y), and the robot's left-side target is on the RIGHT of the image (positive y).

Determine:
- target_color: colour name of the cube to pick up
- first_side and second_side: "right" or "left", matching the order requested in the instruction
- num_repeats: how many full first->second swing cycles the instruction requests
- target_region: numbered region id of the cube to pick up
- button_region: numbered region id of the stop button (square base with round cap)

Trust the images first; the region table is a hint. If uncertain, set "confident": false.
