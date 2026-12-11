You are inspecting a RouteStick conditioning video where a drawing stick traces a route between circular tabletop targets around vertical obstacle boards.

Images:
1. Execution start front view.
2. Execution start front view with detected regions numbered.
3. route_keys.png: chronological key frames from the conditioning video with every circular target labelled with its cyan index 0..N-1 (left to right in the image).

For each move from one target to an adjacent target around the obstacle board between them, look at the stick tip and the white/red drawn trail in route_keys.png and answer ONLY:
- `to_target`: the cyan index of the next target reached.
- `side`: `"front"` if the trail/stick loops on the FRONT/BOTTOM side of the obstacle board (closer to the bottom edge of the image / closer to the camera), OR `"back"` if the trail/stick loops on the BACK/TOP side of the obstacle board (behind the board, closer to the top edge of the image / robot base).

Do NOT convert to clockwise/counterclockwise yourself — report only `"front"` or `"back"` as directly seen in the image.
route_hint.txt gives the method's mechanical reading as a hint; trust the raw frames in route_keys.png first. If the frames do not settle it, set `"confident": false`.
