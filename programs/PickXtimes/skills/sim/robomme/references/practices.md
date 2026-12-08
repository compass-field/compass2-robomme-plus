# Field Design Practices

Practices for writing the task field of a RoboMME task. Each one states what to do and the reason, in the
order in which the questions usually arise.

## Hand-Over and Policy Workspace

- **Hand over where the policy's own demonstrations pass just before contact.** For grasps this is directly
  above the object, 5 cm over its top; for touching or pressing along a path it is a few centimetres before
  the contact point on the approach line, at the demonstration height. The stage goal is that pose and
  $W_k$ is centred on it (radius 6 cm).
- **Give every look-alike object a non-target bump.** Near an object the policy acts on what is in front of
  it, so instance selection is the field's part: a bump with a 2 cm margin on the footprint and 7 cm
  half-height on every object the stage must not touch. Use low bumps (about 3 cm half-height) on objects
  the gripper carries something over at 0.10-0.12 m.
- **Guard the workspace when a non-target stands close.** `Workspace(..., guard=0.5)` also tests
  in-workspace chunks against bumps; use it when a non-target is within about 12 cm of the target.
- **Centre the bump of a just-released object on the measured gripper position**, or arm it once the gripper
  has left, so that the departing chunk is admissible.

## Stage Prompts

- **One prompt per stage, naming only the current step, in the policy's training vocabulary.** A memoryless
  policy cannot tell from the full instruction which part is already done. Take the wording from the task's
  own instruction or from a sibling task whose instruction describes just that step (the pick stage of a
  "press, then pick" task uses the plain pick wording, with the compiled colour).

## Ledger and Transition Predicates

- **Keep the ledger in step with the evaluator.** Where the benchmark renders a cue when an event is counted,
  use it as the predicate; otherwise calibrate the predicate from outcomes.
- **Require the gripper state the motion implies.** A press predicate combines the calibrated height with
  closed fingers; a grasp predicate combines finger opening with lift.
- **Record a contact when it is commanded, not when its effect is measured.** The evaluator ends the episode
  on the step of the last release or press, so a predicate that waits for the measured finger opening never
  sees the final one; the ledger notes who issued the command.
- **Every stage has a timeout and a recovery that changes something**: a re-hand-over at the grasp pose, a
  stage change, or a field primitive. A stage goal alone does not move the arm, because a chunk that keeps
  the potential unchanged is admissible.
- **Place carrying goals on the safe side of the evaluator's thresholds**, so that a correction neither
  completes an event by itself nor crosses an exit band that would count the event twice.
- **Re-localise a released object from the image** at the start of the next pick stage rather than assuming
  it lies where it was released.
- **Follow the object the policy heads for where several orders are valid**, instead of fixing one order.

## Perception

- **Detect instances during control when the reset regions are incomplete.** Touching objects of one colour
  merge into one region, and some tasks reveal objects mid-episode: mask the colour class, keep pixels whose
  back-projected height is the known top-face height, cluster, and drop clusters under the gripper.
- **Track through occlusion by the arm.** An online tracker keeps each track's last position while the arm
  covers it, matches detections to tracks by nearest predicted position, and never creates or drops a track
  after reset.
- **Read the model's `notes`.** The compile model reports merged or missing regions; treat a note as
  information about the perception tooling.
- **Verify at run time that the reset scene equals the compiled one** before using a compiled decision
  (`run.py` does this for the reset regions).
- **Use the demonstration proprioception.** `demo.npz` stores the robot's own readings per demonstration
  frame; the finger opening distinguishes a grasp from a push where the frames alone do not.

## Compile Step

- **Show the model numbered evidence and ask for ids.** The instruction, the raw frame, the numbered overlay
  and the region table go in; a JSON object constrained by a schema comes out.
- **Cross-check, do not override.** A mechanical check (colour word, count, tracker result, height class)
  flags a decision; the model answers a second time with the disagreement shown. A check should only dispute
  what the chosen plan actually uses.

## Iteration

- **Read records before changing anything.** For an episode that runs to the step limit, find the stage it
  stayed in and print its chunk decisions; a repeating accept/reject pattern names the cause. Cut frames
  from the video at those steps (`frames.py`).
- **Judge a change by stage durations and decision reasons, not by one or two episodes.** The policy samples,
  so a single episode can flip between runs.
- **Report which side makes each contact.** Run both workspace settings on the development set and count,
  from the ledger, the contacts made by the policy and by the field.
