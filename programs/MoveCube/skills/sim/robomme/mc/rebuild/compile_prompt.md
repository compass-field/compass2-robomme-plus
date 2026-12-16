A runtime premise broke during MoveCube execution (e.g., grasp failure, lost cube, or tool mismatch).
Inspect the current annotated frame and recent window frames alongside `rebuild.txt`.
Determine whether the current tool candidate is correct (`confirm`), another numbered candidate should be used (`switch_candidate` with `candidate_id`), the cube moved (`recenter_cube`), or the grasp should be retried (`retry_grasp`).
Return strict JSON matching the schema.
