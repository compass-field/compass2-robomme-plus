# InsertPeg (`ip`) — Tier 3 (`v4-high`) Fine Skill

Task: `"watch the video carefully, then grasp the same end of the same peg you've picked before and insert it into the same side of the box"`.

- Implementation: `sim/robomme/tasks/ip_plus.py` (`SPEC` registered in `sim/robomme/tasks/registry.py`).
- Uses conditioning-video kinematic & geometric extraction, `plus_geo` geometry-first scene verification, proactive `effort="high"` `AnswerSheet` VLM disambiguation on low-margin scenes (with fast geometric fallback), physical finger-width grasp verification, safe high-altitude yaw alignment, and structured compliance insertion retries with tight-workspace `pi0.5` fallback.
