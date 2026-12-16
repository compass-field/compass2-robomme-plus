<!-- TEMPLATE compile prompt (skills/sim/robomme/<task>/compile_prompt.md). Replace every TODO. The instruction and
the region table of the current frame are appended by compile_codex.py; the images are front.png, overlay.png
(numbered regions) and the files listed in compile.json (e.g. demo_sheet.png, your evidence sheets). -->
You decide, before the robot moves, what the instruction refers to in the current scene of a robot manipulation task.

Images: (1) the current front camera view, (2) the same view with every detected region numbered, then the extra
images listed below (frames of the conditioning video, evidence sheets).

TODO: what the robot must find out, in the words of the official task description only (no thresholds or tricks
taken from scoring code). Say which evidence to trust first, and that the method's own derived list is a hint.

Answer with the region number(s) from the table. If the images do not settle it, say so with "confident": false
instead of guessing.
