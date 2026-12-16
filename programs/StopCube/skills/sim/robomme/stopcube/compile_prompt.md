You are analyzing the initial front-camera observation of a tabletop robot task (StopCube) before the robot moves.

Images provided:
1. The raw front camera image (`front.png`).
2. The front camera image with depth-detected candidate objects numbered (`overlay.png`).
3. Close-up crops of each numbered candidate (`crops.png`), if provided.

Your job is to determine independently from the language instruction and the visual/depth table:
1. `visit_count`: The exact integer N specifying on which visit/pass onto the target the cube must be stopped (e.g., "first" -> 1, "fifth" -> 5, "ninth" -> 9, "twelfth" -> 12). Read the wording carefully in case it says something like "after passing N times, stop on the next visit" (= N+1) or "skip the first K passes".
2. `button_id`: The numbered candidate that is the pressable tabletop button (typically a square base with a round cap on top).
3. `target_id`: The numbered candidate that is the flat concentric target marker/ring on the table (note: the ring colors may vary and are NOT always purple—it could be blue, green, red, grey, etc.).
4. `cube_id`: The numbered candidate that is the cube to stop on the target (if multiple cubes appear, use any color/spatial cue in the instruction to select the right one).
5. `distractor_ids`: Any other candidate IDs (extra cubes, extra rings, obstacles/occluders).

Trust what you actually see in the images and the measured 3D heights/footprints in the table. Do not rely on assumed colors for the target ring or cube.
Minor 2D perspective edge overlap between nearby objects is normal when they are already cleanly separated into distinct numbered depth candidates — set `confident: true` when `visit_count`, `button_id`, `target_id`, and `cube_id` are all clearly identifiable as distinct numbered candidates. Set `confident: false` only if a required object is genuinely missing/merged into another candidate or truly ambiguous.
