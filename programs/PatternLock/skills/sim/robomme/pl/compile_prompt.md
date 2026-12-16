You are verifying the exact grid-node pattern demonstrated in the conditioning video of the PatternLock task.

Task goal: Watch the video carefully, then use the drawing stick attached to the robot to reproduce the same pattern on the target grid.

Images provided in order:
1. `front.png`: the current execution front camera image (may have a scaled, shifted, or rotated grid compared to the video).
2. `overlay.png`: detected regions on the current frame.
3. `pl_grid_labeled.png`: the conditioning video starting frame with every detected grid node labeled `(r, c)` (1-indexed: row `r` increases from top/far to bottom/near, col `c` increases from left to right).
4. `pl_events_sheet.png`: chronological event frames from the conditioning video around every candidate stop, direction change, or highlight (each tile shows the frame index and elapsed time, with zoomed view).

Important rules to determine the true pattern sequence:
- Inspect the images INDEPENDENTLY first before reading the heuristic hints in `pl_evidence.txt`.
- A TRUE pattern vertex is a grid node where the drawing stick pauses/turns and/or where the circular target highlights bright red (or where the stick starts/finishes drawing).
- When the stick moves in a straight line across multiple grid cells (for example from (5,4) straight to (1,4)), it may pass swiftly over intermediate grid nodes without stopping and without highlighting them red. Do NOT include swiftly passed-through intermediate nodes unless the stick actually stops/turns there or highlights them red!
- Read the exact ordered list of `(row, col)` vertices from start to finish in `pl_grid_labeled.png` coordinates.
- Only after forming your own visual reading, cross-check against the signal summary in `pl_evidence.txt`. If a heuristic missed a real vertex or included a pass-through node, output the TRUE visual sequence.
- Set `"confident": true` when the visual evidence clearly settles the sequence; otherwise set `"confident": false`.
