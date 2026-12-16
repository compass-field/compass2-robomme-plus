<!-- TEMPLATE rebuild prompt (skills/sim/robomme/<task>/rebuild/compile_prompt.md). Used only when a premise broke
and the method's own evidence could not resolve it. rebuild.txt carries the mechanical reading. -->
A premise of the robot's current decision broke while it worked: the scene changed. Images: (1) the current front
view, (2) the same view with regions numbered, (3) a contact sheet of the frames since the change (frame labels are
step numbers).

TODO: what to decide again. The answer may name a region that is NEW (not one of the earlier candidates).
The mechanical reading in rebuild.txt is a hint; trust the frames. If the frames do not settle it, answer
"confident": false.
