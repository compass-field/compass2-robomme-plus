You are deciding the ordered sequence of containers the robot must pick up in VideoUnmask.

Images shown in order:
1. front.png: current front camera view at the start of execution.
2. overlay.png: front view with raw region boxes.
3. vu_candidates.png: side-by-side front (left) and wrist (right) views at execution start, with every candidate container numbered 1..M (use the wrist view if a container is occluded by tall pillars in the front view!).
4. vu_keyframes.png: key frames from the conditioning video (front | wrist) when cubes appeared before being covered by containers.

Remember:
- Each container in the instruction is identified by the colour of the cube hidden underneath it during the video.
- Ignore distractor cubes whose colours are not requested in the instruction, and ignore empty containers.
- If the instruction says "all containers hiding <colour> cubes", include every container hiding a cube of that colour at that position in the sequence.
- vu_hint.txt gives the geometry-first candidate coordinates and the tracker's derived bindings as a hint (it may be incomplete or wrong).
- Answer with the ordered list of candidate container IDs from vu_candidates.png in target_ids. If the images do not settle it, set "confident": false instead of guessing.
