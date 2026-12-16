You are verifying the compiled scene layout, tool geometry, and demonstrated path for the RouteStick task before the robot moves.

Images provided:
1. `front.png` and `overlay.png`: the current execution front camera view and generic region overlay.
2. `layout_compare.png`: 2x2 comparison grid:
   - Top-left: conditioning video start (front view) with detected targets T0..T4 (cyan circles) and boards B0..B3 (yellow squares).
   - Top-right: execution start (front view) with detected targets T0..T4 and boards B0..B3.
   - Bottom-left: conditioning video mid-frame (front view showing the full-length stick drawing around the boards).
   - Bottom-right: execution start (wrist camera top-down view) showing the execution stick extending upward from the bottom edge toward the center of the image, plus the top-down target/board layout.
3. `route_evidence.png`: start frame, exact apex frame of each extracted hop (`hop0 apex`, `hop1 apex`, ...), and final frame of the conditioning video showing every demonstrated arc.

The text in `route_summary.txt` is the geometry-derived summary (treat it as a hint that may be wrong; verify independently from the images).

Independently verify:
1. **Layout & Correspondence (`layout_ok`, `order_reversed`)**: In `layout_compare.png` (top-left vs top-right and bottom-right), check whether T0..T4 accurately sit on the 5 gray-white round target disks and B0..B3 accurately sit on the 4 vertical obstacle boards in BOTH video and execution. Verify whether the end-to-end ordering T0 -> T4 matches between video and execution (accounting for translation, scaling, and moderate rotation; you can also match the board colors B0..B3!). Set `order_reversed: true` ONLY if T0..T4 in execution are numbered in the opposite end-to-end order relative to the video.
2. **Tool Geometry (`stick_class`)**: Inspect the gray stick visible at the bottom of the execution wrist view (bottom-right panel of `layout_compare.png`):
   - A `"normal"` full-length stick extends roughly halfway up the wrist image (reaching close to the middle of the frame).
   - A `"shorter"` stick is noticeably stubby and only protrudes slightly near the very bottom edge of the wrist image (far below the center).
   - A `"longer"` stick extends well past the center of the wrist image.
   - An `"offset"` stick is visibly bent or shifted sideways off-center.
3. **Route (`route_ok`)**: Compare the video keyframes in `route_evidence.png` against the extracted route in `route_summary.txt`. Does the sequence of target visits and board-circling sides agree with the visual evidence?

Set `confident: true` if the visual evidence clearly settles layout alignment, stick length, and route; set `confident: false` only if a key detail is genuinely unreadable or occluded.
