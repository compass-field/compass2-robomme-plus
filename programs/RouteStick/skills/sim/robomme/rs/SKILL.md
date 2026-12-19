# RouteStick (`rs`) Skill

Extracts the demonstrated stick-tip route from the conditioning video (`demo.npz`), detects the vertical table sticks geometry-first with `plus_geo`, proactively verifies low-margin or ambiguous scenes with `effort="high"` VLM calls (`AnswerSheet`, with safe fallback when offline), and follows the route closed-loop with obstacle bumps and `PremiseMonitor` + `FailureCounter` recovery.
