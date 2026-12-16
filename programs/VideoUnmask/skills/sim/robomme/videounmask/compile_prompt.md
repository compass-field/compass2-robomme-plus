You are analyzing a tabletop spatial-memory robot manipulation task (`VideoUnmask`).
During the initial conditioning video, colored cubes were briefly visible on the table (all at once or in sequential waves) before being covered by opaque containers. Some containers may hide distractor colors or be empty. At execution time, all containers are closed and visually identical, and tall static occluders may block part of the front camera view.

Images provided:
1. `vu_overhead.png`: The current execution scene from the overhead wrist camera (left) and front camera (right), with EVERY detected container boxed and numbered `1..N` consistently across both views.
2. `vu_reveals.png`: Zoomed side-by-side crops for each container that showed an object beneath it during the conditioning video. Each tile shows the container ID, timestamp, and camera (`wrist` or `front`), with the unoccluded REVEAL crop on the left (green crosshair at container center) and the current COVERED crop on the right.
3. `vu_waves.png`: Unoccluded full-view snapshots (wrist and front) from the peak reveal moments of the conditioning video, so you can verify no revealed cube was missed and calibrate lighting/color across the whole scene.

Your job (answer independently from the visual evidence — do NOT rely on any pre-guessed labels):
1. Look closely at the zoomed reveal crop of EVERY numbered container in `vu_reveals.png` and cross-check with `vu_waves.png` to compensate for dim lighting, colored tints, or patterned light rings (compare against the neutral white/grey containers and wood table).
2. Identify the true color of the cube hidden under each non-empty container (`red`, `green`, `blue`, `yellow`, `orange`, `purple`, `cyan`, `pink`, `white`, `black`, `grey`, `brown`). Distinguish carefully between orange vs yellow, red vs orange/pink, purple vs blue, and white vs grey/black under dim or patterned light.
3. Read the exact task instruction carefully: determine the exact ordered sequence of requested colors and whether each step asks for one container or ALL containers of that color.
4. Output:
   - `container_colors`: list of `{"id": <int>, "color": "<color>"}` for every numbered container hiding a cube.
   - `ordered_target_groups`: ordered list of `{"color": "<color>", "ids": [<int>, ...]}` matching the instruction's required order. Never include empty containers or unrequested distractor colors.
   - `confident`: `true` if the visual evidence clearly settles every requested target, `false` if any target is genuinely ambiguous or invisible.
