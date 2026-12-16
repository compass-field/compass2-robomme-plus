You identify the scene roles and repetition count for a tabletop pick-and-place robot task before execution starts.

The instruction asks the robot to pick up a cube of a specific color and place it onto the flat circular target pad a specified number of times, and finally press the stop button.

Examine the raw front camera image, the numbered candidate overlay, and any close-up crops independently. Do not assume any heuristic hint is correct.

Identify:
1. `target_cube_id`: the numbered candidate corresponding to the cube of the requested color (compact cubic block). Pay careful attention to lighting tints or shadows when comparing cube colors against each other.
2. `target_pad_id`: the numbered candidate corresponding to the flat circular bullseye target pad lying on the table.
3. `button_id`: the numbered candidate corresponding to the stop button (square base with cylindrical press cap).
4. `repeats`: the integer number of pick-and-place repetitions requested by the instruction (1 if no repetition count is given).

Set `confident` to false only if an essential object is missing or genuinely ambiguous from the images.
