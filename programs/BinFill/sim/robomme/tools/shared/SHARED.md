# RoboMME-Plus shared meta-skill modules (`plus-shared-v1`)

Repository: `<SIM_BENCH_ROOT>/dev/shared-plus/code` (branch `shared`, based on `vus-plus-v2`), tag `plus-shared-v1`.
New files only; no existing task code changed.

| File (under `sim/robomme/`) | Mechanism |
| --- | --- |
| `tasks/plus_geo.py` | 1. Geometry-first objects (depth, table plane, robot masked from its own state) |
| `tasks/evidence_check.py` | 2. Evidence self-checks, `(ok, reasons)` |
| `tasks/answer_sheet.py` | 3. Look-and-answer model calls (key frames, numbered candidates, blends, crops) |
| `tasks/plus_retry.py` | 4. Failure counter (re-perceive and verify after 2 failures) and the fallback ladder |
| `tests/test_shared_plus.py` | Odd and empty inputs never raise; synthetic grey-on-grey counts |
| `tools/shared/geo_eval.py`, `geo_stress.py`, `sheet_trial.py` | The offline validation below |

All modules import with `sys.path` containing `sim/robomme` (as the task runners already do):
`from tasks import plus_geo, evidence_check, answer_sheet, plus_retry`. Only numpy, scipy and PIL are needed.
No module reads simulator state. No public function raises: failures come back as an empty result plus a reason.

## API

## 1. `plus_geo`: geometry-first objects

```python
from tasks import plus_geo as pg
fr = pg.frame_from_obs(o, "front")            # or "wrist"; from H5: pg.frame_from_h5(group, cam, step)
scene = pg.detect(fr)                          # Scene
for ob in scene.objects:                       # GeoObject, numbered in image order (row, then column)
    ob.id, ob.xy, ob.top, ob.area, ob.length, ob.width, ob.yaw, ob.shape, ob.kind, ob.colour, ob.bbox, ob.edge
both = pg.detect_views([pg.frame_from_obs(o, "front"), pg.frame_from_obs(o, "wrist")])   # merged, wrist preferred
scenes, tracker = pg.detect_video(frames)      # per-frame scenes + GeoTracker (health(), persistent())
img = pg.draw_candidates(o.rgb, scene.objects) # numbered overlay (PIL)
```

How it works:
- **Table plane**: fitted per view from the lowest strong peak of the point heights, then least squares on
  inliers (3 mm). Implausible fits fall back to z = 0 with a warning.
- **Height map**: 4 mm world cells, max height per cell. Unseen cells between seen ones (pixel/cell aliasing, which
  otherwise cuts the wrist view into stripes) take the mean of their neighbours; occlusion shadows stay unseen.
- **Robot mask from its own state**: Panda forward kinematics from `q`. The base offset is calibrated from the
  measured TCP (`eef`); on the demos FK matches `eef_state` exactly with base (-0.615, 0, 0). Capsules cover the
  links, the hand with the wrist camera mount, and the fingers at the measured opening. The bulky forearm and wrist
  capsules only claim points 5 cm or more above the TCP, so objects next to a low gripper are not masked.
- **Components and splitting**: cells more than `h_min` (6 mm) above the plane, 8-connected. A component of
  touching objects is split, in this order:
  1. by height levels: a flat low part next to a tall one (a cube beside a container). It is not split when the
     low part is the floor inside a rim (a bin) or a pedestal under a cap (a button).
  2. by erosion cores (narrow necks). Every piece must be at least half of one object's area, because stars have
     necks of their own.
  3. by colour classes, only when the blob is larger than 1.4 objects, so two-tone pegs stay whole.
  4. by separate top faces, only when the saddle between them is below 70% of the top.
  5. by area with k-means, only if the caller passes `expected_area`.

  Hollow components (holes in the footprint) are never split. Pieces smaller than 30% of one object rejoin their
  neighbour. "One object's area" is the median of the frame's ordinary components, so sizes are measured at run
  time.
- **Kinds**:
  - `tall`: top above 0.12 m (pillars). Dropped by default.
  - `fragment`: smaller than 15% of one object. Dropped by default.
  - `large`: footprint above 120 cm^2. Kept.
  - `object`: everything else.

  Change what is dropped with `drop=(...)`, or drop caller-known structures such as buttons or bins with
  `drop_xy=[(xy, r)]`. Dropped objects are kept in `scene.dropped`.
- **Colour** is an attribute only. It is the median RGB of the most saturated half of the top-face pixels, with
  HSV statistics and a name: white, grey and black when unsaturated, otherwise one of 8 hue sectors. With
  `white_balance=True`, colours are corrected by the robot's own white links, which helps under coloured light.
- **Video and tracking**: `GeoTracker` uses Hungarian assignment on xy, with a gate that grows while a track is
  unseen, constant velocity and a small colour-mismatch cost. It counts merges (two tracks competing for one
  detection), births after the start, unseen steps and lost tracks. Use `on_birth` / `on_lost` hooks for events,
  and `persistent(min_frac, max_disp)` for static structures over a video (buttons, pillars, bins).

Parameters (keyword arguments of `detect`; defaults in `plus_geo.DEFAULTS`):

| Parameter | Default | Meaning |
| --- | --- | --- |
| `cell` | 0.004 m | Height-map cell size |
| `h_min` | 0.006 m | Height above the table for a cell to count |
| `x_range`, `y_range` | (-0.44, 0.40), (-0.45, 0.45) m | World area searched |
| `min_area` | 0.8 cm^2 | Smallest component kept |
| `tall` | 0.12 m | Tops above this are pillars |
| `large` | 120 cm^2 | Footprints above this are `large` |
| `fragment` | 0.15 | Fraction of one object below which a piece is a fragment |
| `drop` | ("tall", "fragment") | Kinds moved to `scene.dropped` |
| `drop_xy` | () | Caller-known discs to drop |
| `robot_margin` | 0.015 m | Extra radius on the robot capsules |
| `split` | True | Split touching objects |
| `expected_area` | None | Area of one object, if the caller knows it |
| `level_gap` | 0.02 m | Height gap between tops that are different objects |
| `solidity` | 0.85 | Convexity limit for the area split |
| `white_balance` | False | Correct colours by the robot's white links |

The runtime is about 0.12 s per view on the dev-host CPU.

## 2. `evidence_check`: self-checks

Every check returns `(ok, reasons)`. Combine checks with `all_ok(...)`, or wrap a value as
`Evidence(value, *checks)`, which gives `.ok`, `.uncertain` and `.reasons`.

| Check | Purpose |
| --- | --- |
| `count_plausible(n, lo, hi, expected, tol, what)` | Counts within a range or near an expected value. Example: cubes <= containers. |
| `colours_found(objs, needed, counts)` | Every colour the instruction needs is present, with aliases (grey/gray, purple/violet/magenta, ...). |
| `sizes_consistent(values, rel_tol, ref)` | Alike objects have alike sizes; a merged or split detection stands out. |
| `stable_counts(counts, max_spread, min_frames)` | Counts agree over neighbouring frames. |
| `stable_positions({key: [xy...]}, max_jump)` | No position jumps between frames. |
| `tracker_health(h, max_merges, max_unseen, keys)` | Tracker started, no identity merges, targets not unseen for long. Reads `GeoTracker.health()` and `ContainerTracker.summary()`. |
| `unambiguous(scores, margin)` | The best hypothesis beats the second by a margin. |
| `scene_ok(scene, expected, lo, hi, needed_colours)` | The standard check of one `plus_geo` Scene. |

```python
from tasks.evidence_check import Evidence, count_plausible, colours_found, tracker_health, stable_counts
ev = Evidence(target_key,
              count_plausible(len(cubes), lo=1, hi=n_containers, what="cubes"),
              colours_found(cubes, ["red", "green"]),
              stable_counts(last_counts, max_spread=0),
              tracker_health(tracker.summary(), keys=[target_key]))
if ev.uncertain: ...   # -> answer_sheet call (do not build on it); ev.reasons go to the log
```

## 3. `answer_sheet`: look-and-answer calls

```python
from tasks.answer_sheet import AnswerSheet, gripper_events, last_before_drop, crossings, pick_key_frames
sheet = AnswerSheet(max_calls=4, max_seconds=300, timeout=120, cache_dir=run_dir / "looks", log=log)  # one per episode
keys = [("last frame before the cubes were covered", video[t_cover]), ("last video frame", video[-1])]
ans = sheet.ask("Which numbered container hides the red cube?", candidates=scene.objects, current=o.rgb,
                keys=keys, hint=f"tracker: {k_tracker}", n_answers=1, blends=1, crops=1)
if ans.ok: k = ans.ids[0]          # else ans.reason: "call budget used", "no broker", "ids [9] are not candidates", ...
yes, ans = sheet.verify(k, scene.objects, o.rgb, "the container that hides the red cube", keys=keys)
sheet.stats()                       # calls, seconds, input/output tokens, failed
```

**Images.** Each call sends these images:
1. `current.png`: the current frame at 3x, with numbered candidate boxes on dark tags.
2. `key<j>.png`: each video key frame. With `mark_keys=True` (the default), the candidates' *current* boxes are
   drawn on it in cyan.
3. `blend<j>.png`: a 50/50 blend of key frame j with the current frame (the cameras are fixed). Use `blends=True`
   for every key, or n for the first n keys.
4. `crops.png`: per candidate, close-ups of now and of the first `crops` keys.

**Prompt.** It holds the image list, the candidates as measured by depth (colour, top, footprint, xy), the question,
and the method's derived answer as a hint that "may be wrong".

**Answer.** It is validated JSON: `{"ids", "confidence", "reason"}`, checked against the broker-enforced schema.
The ids must be candidates, are deduplicated, and must number exactly `n_answers` when that is given.

**Transport.** Calls go to `COMPASS_LLM_BROKER`, `/call` with `images_inline`, using model `COMPILE_MODEL` (default
gpt-6.1-sol) at effort medium.

**Budget.** `max_calls` and `max_seconds` apply per sheet. A call is not started when less than the timeout (or
30 s) remains. Transport errors are retried `retries` times.

**Cache.** Answers are cached by the SHA-1 of the prompt and images, in memory and in `cache_dir`. An identical
question with unchanged evidence is free (`cached=True`). `cache_dir` also keeps the prompt, images and answer of
every call for review.

**Key-frame helpers** (no model):
- `gripper_events(widths)` returns `[(t, "grasp"|"release")]`, using hysteresis on the finger width.
- `last_before_drop(series)` gives the last frame before a count drops, i.e. the last frame before something is
  covered.
- `crossings({key: [(t, xy)]}, dist)` gives the frames where two tracks come close: swaps.
- `pick_key_frames(n, events, max_frames)` spreads up to `max_frames` events over the video and removes
  duplicates.

## 4. `plus_retry`: retries change approach, fallbacks keep memory

```python
from tasks.plus_retry import FailureCounter, FallbackLadder, verify_target
fc = FailureCounter(reperceive_after=2, give_up_after=5, log=log)
act = fc.fail(target_key, approach="top-grasp", why="gripper closed empty")   # "retry" | "reperceive" | "give_up"
if act == "reperceive":
    scene = pg.detect(pg.frame_from_obs(o))                                    # re-perceive
    status, k2 = verify_target(sheet, k, scene.objects, o.rgb, "the container that hides the red cube",
                               keys=keys, counter=fc)                          # confirmed | replaced | rejected | unknown
nxt = fc.next_approach(target_key, ["top-grasp", "offset-grasp", "slow-descent"])   # never repeats a failed one

ladder = FallbackLadder(log=log)
d = ladder.decide("which container hides red", needs_memory=True,
                  evidence=Evidence(k_tracker, tracker_health(h, keys=[k_tracker])),
                  ask=lambda: sheet.ask(q, scene.objects, o.rgb, keys, hint=str(k_tracker), n_answers=1),
                  memory_guess=k_tracker)
# d.route: evidence | model | heuristic | memory_guess | policy;  d.value;  d.uncertain;  d.reasons
```

The ladder has four rungs, tried in order:
1. Evidence that passed its checks.
2. A look-and-answer call.
3. The caller's heuristic. Memory steps may use it only if it carries the memory (`heuristic_keeps_memory=True`).
4. The policy alone. This rung is refused for `needs_memory=True`: such a step keeps the best remembered guess,
   marked uncertain, instead.

`ladder.counts()` and `fc.summary()` give the per-episode trigger counts for the report.

## Using it from a task runner (sketch)

```python
# compile time (video available): key frames + tracker
scenes, tr = pg.detect_video([pg.frame_from_h5(...) or frame_from_obs(...) for each video frame])
t_cover = (asr.last_before_drop([sum(not o.colour["achromatic"] for o in s.objects) for s in scenes]) or [None])[-1]
# per decision: geometry -> checks -> model only when unsure
scene = pg.detect_views([pg.frame_from_obs(o, "front"), pg.frame_from_obs(o, "wrist")])
ev = Evidence(k_tracker, scene_ok(scene, lo=1, hi=n_expected), tracker_health(tr.health()))
d = ladder.decide("target", needs_memory=True, evidence=ev,
                  ask=lambda: sheet.ask(question, pg.detect(pg.frame_from_obs(o)).objects, o.rgb,
                                        keys=[("before covering", video_rgb[t_cover])], hint=str(k_tracker), n_answers=1),
                  memory_guess=k_tracker)
```
Note: the candidate numbers the model sees are the ids of the Scene that was rendered. A merged multi-view Scene
(`detect_views`) has no single image, so render and ask with a per-view Scene (normally front, which is fixed and
aligned with the video).

## Validation (offline; Plus demos and docs only; no simulator state; GPU not used)

All numbers come from `<LOCAL_VALIDATION_DIR>/` (`geo4`, `vis2`, `stress3`, `stress3wb`,
`sheet_real`, `sheet_real_vr2`).

### plus_geo on all 16 task demos (`tools/shared/geo_eval.py`)

- **Coverage**: 494 views (front and wrist) from 50 episodes, sampled at the first and last video frame, the first,
  middle and last execution frame, plus one more.
- **Exceptions**: 0.
- **Runtime**: median 0.14 s per view, p90 0.23 s (CPU, 4 threads).
- **Visual check**: I read the object counts myself on the first execution frame of 8 tasks: VideoUnmaskSwap,
  VideoUnmask, VideoRepick, BinFill, InsertPeg, ButtonUnmask, PickHighlight and VideoPlaceOrder. That is 3 episodes
  x 2 cameras = 48 views.
  - In 47 of 48 views the detected count equals the number of objects I can see.
  - The one miss is BinFill hard, wrist view: one extra small detection by the gripper finger.
  - Front views count only what is visible. A pillar hides 1-4 objects in VideoUnmask medium/hard, VideoUnmaskSwap
    hard and VideoRepick hard; the wrist view at the start pose sees them.
  - Front and wrist counts agree on 26 of 30 front/wrist pairs (10 tasks). All 4 disagreements are pillar
    occlusion.
- **What was checked in these views**:
  - containers: 5, 14 and 16 in VideoUnmask; 7, 10 and 10 in VideoUnmaskSwap;
  - green or purple stars plus the button in VideoRepick: 6+1, 10+1 and 7+1;
  - two-tone pegs plus the box in InsertPeg: 4+1, including the spot-light episode;
  - cubes plus the button in PickHighlight: 9+1, 13+1 and 17+1, including the light-oak table;
  - in BinFill, bin + button + 3 cubes under dim light, and board + bin + button;
  - discs + cubes + button in VideoPlaceOrder: 8, 10 and 12, including the static colour light.
- **Robot**: the robot is masked from its own joint state in every view, by FK plus capsules. Pillars are dropped as
  `tall`, and 0 tall objects were kept in any stress case.
- **Fixes this check drove**:
  - Wrist-view aliasing cut objects into stripes; unseen cells are now filled between seen neighbours.
  - Stars were split at their necks; a piece must now be at least half of one object.
  - Buttons (cap on pedestal) and bins (rim around floor) were split; they now stay whole.
  - Two-tone pegs were split by colour; they now stay whole.
  - The bulky forearm and wrist were not fully masked; their capsules are larger.

### Appearance stress (`tools/shared/geo_stress.py`)

The suite uses 300 views: 16 tasks, 3 episodes, the first / middle / last execution frame, and both cameras. The
table gives the share of views whose count equals the expected count.

| Transform | Count equal | Mean abs. error |
| --- | --- | --- |
| Desaturate all | 0.99 | 0.01 |
| Objects grey on a grey table | 0.99 | 0.01 |
| Objects white | 0.99 | 0.01 |
| Dim x0.35 | 0.993 | 0.007 |
| Bright x1.7 | 0.997 | 0.003 |
| Contrast x0.4 | 0.997 | 0.003 |
| Warm tint | 0.973 (0.997 with `white_balance=True`) | 0.027 |
| Blue tint | 0.993 (1.0 with white balance) | 0.007 |
| Two spot lights | 1.0 | 0.0 |
| Depth noise, sigma 2 mm | 0.833 | 0.26 |
| +3 composited boxes (885 added) | 0.77 | 0.27 (9% of added boxes) |
| +6 composited boxes (1707 added) | 0.71 | 0.43 (7.5% of added boxes) |

- **Depth noise** is the only transform that changes depth. Simulated depth is exact. The table's own noise is
  measured, and noisy depth is median filtered with a 4-sigma height threshold; this adaptive handling raised the
  score from 0.757.
- **Composited boxes** are 2.5-5 cm, coloured, grey, white or black, and ray-cast into depth and RGB. The misses are
  boxes that touch other objects, the robot mask or the image border.
- **Colour names** (an attribute only) kept their value under dim / bright / low contrast / spot light in
  0.39 / 0.53 / 0.68 / 0.61 of the matched objects. With `white_balance=True` the values are 0.64 / 0.54 / 0.72 /
  0.56. The names move mostly at the white / grey / black and dark-colour boundaries. Compare colours with
  `evidence_check.same_colour`, and do not let a colour name alone decide a target.
- **Exceptions**: 0 in all stress runs (3600 transformed detections per run).
- **Suspects**: about 0.1 per view (29 in 300) of objects above 8 cm that touch the robot mask. These are mostly
  real objects next to or held by the gripper; the count was the same before and after every transform.

### answer_sheet real calls (`tools/shared/sheet_trial.py`)

- **Calls**: 17 broker calls in total (gpt-6.1-sol, effort medium); the 3 VideoRepick retries are in `sheet_real_vr2`.
- **Labels**: each answer is scored against the expert's own pick in the demo execution: the candidate nearest the
  expert's TCP when its gripper closes. For containers that keep moving, candidates are tracked from the first
  execution frame to the grasp.
- **Inputs**: there is no derived hint in these calls, so they measure the model alone.

| Question | Keys | Result |
| --- | --- | --- |
| VideoUnmask: which numbered container hides the <colour> cube? | 3 key frames: the frame before each covering, found from the plus_geo coloured count with `last_before_drop` | **4/4** correct, all high confidence, median latency 13 s |
| VideoUnmaskSwap: same question after the containers move | before covering, 2 frames while moving, last video frame | **0/4** scored correct (3 more unscored); confidences low / medium / medium / low |
| VideoRepick: which numbered object was picked in the video? (1st try) | before grasp, at grasp | **0/3** |
| VideoRepick: same, with the put-down frame (2nd try) | + the frame after it was put down again | **0/3** (high / low / high confidence) |

Totals for the first 14 calls: 208k input tokens and 7k output tokens, about 15k input tokens per call (mostly
images). Median latency is 30 s (13-106 s). 0 transport failures, 0 invalid answers.

Takeaways:
- With key frames before each covering, the call is reliable for "what was under which".
- With 4 stills it cannot follow containers that swap. Use the method's tracker (for example
  `plus_containers.ContainerTracker`) as the primary evidence and the call as a check. Pass the tracker's answer as
  `hint`, and treat a low-confidence answer as uncertain (the VideoUnmaskSwap answers were mostly low or medium).
- VideoRepick needs more than this: the objects are rearranged between the video and the execution (compare the
  frames in `sheet_real_vr2/calls/`), so position does not carry over, and the alike objects cannot be told apart
  from a few stills. Track the picked object through the video and give the call that track: its last video frame
  plus the tracker's answer as the hint. Set `mark_keys=False` when objects moved, because current boxes drawn on
  video frames mislead. Two answers came back wrong with high confidence: confidence alone is not evidence.

### Unit tests (`tests/test_shared_plus.py`)

All 5 tests pass:
- empty and malformed frames: no depth, wrong shapes, NaN joints, zero extrinsic;
- synthetic ray-cast scenes with 3 coloured cubes, and 3 grey cubes on a grey table: exactly 3 detected;
- every check with odd inputs;
- answer_sheet with no broker, an unreachable broker, the budget, cache validation and malformed candidates;
- the key-frame helpers;
- the retry counter and the ladder routes, including "policy alone" refused for memory steps.

## Known limits

- **Splitting**: a footprint of objects pressed flush together, with no neck, no colour difference and no dip
  between their tops, stays one object. Pass `expected_area` to split it by area. A large compact static part seen
  obliquely near the robot base can still come out as one object of a few pieces. Drop known structures with
  `drop_xy`, or use the wrist view at the start pose.
- **Front camera**: it does not see behind pillars. Use `detect_views` with the wrist frame, or carry tracks.
  Objects under a low gripper can be partly masked by the finger capsules.
- **Colour names**: they are rough under strong light changes (see above). `white_balance=True` corrects global
  tints and dim light from the robot's own white links (`WHITE_REF` front 165, wrist 203, measured on the demos).
  It is wrong when a local light patch falls on the robot only.
- **GeoTracker**: a light nearest-neighbour tracker for videos and labels. For containers that swap, keep using
  `plus_containers.ContainerTracker` (identity sets, re-acquisition).
- **answer_sheet**: the VideoUnmaskSwap and VideoRepick results show the model cannot track swaps from a few stills, so give it the
  method's own tracker answer as a hint. Images make a call about 15k input tokens, and latency is 13-106 s; budget
  `max_calls` per episode against the step limit.
- **Not done**: scoring against original-RoboMME simulator ground truth (allowed offline by the later rule
  clarification). Every count above is my visual reading.
