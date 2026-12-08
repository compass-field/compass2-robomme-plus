#!/usr/bin/env python3
"""Compile the VideoPlaceButton task field once per layout, before control: the model makes every decision.

The demonstration tracker and the region table only cross-check the decision and supply disk positions.

Usage: model_compile.py $O/resets/VideoPlaceButton <episodes, e.g. 0-49 or 3,7>
Environment: COMPILE_MODEL, COMPILE_JOBS, COMPILE_TIMEOUT, COMPILE_RETRIES, COMPILE_BACKOFF;
COMPASS_LLM_BROKER=http://127.0.0.1:<port> sends the model calls to the harness LLM broker (see compile_codex.py)

Per episode:
 1. first model call (compile_codex.compile_one; inputs: instruction, front.png, overlay.png, region table and
    the extra inputs of skills/sim/robomme/videoplacebutton/compile.json: demo_sheet.png, vpb_track_sheet.jpg,
    vpb_tracks.txt) -> compiled_model1.json
 2. cross-check: target cube has the instruction's colour; place_target and other_targets are the detected
    disks (flat regions of any non-neutral colour), each once; non_target_cubes are the other cubes; button is a button region; place_target equals the
    tracker's choice (when the tracker has one); the model's own tracker_agrees flag. Every difference is logged.
 3. if there is any difference: write disagreement.txt and make ONE second call that shows it to the model
    (compiled_model2.json). The second answer is used, whatever the checks say.
 4. compiled.json = the model's final answer + disk positions (attach_xy: the tracker's disk centre nearest
    the model's place_target region, else that region's centre; positions only, never which disk) and
    "decided_by": "model", which tasks/videoplacebutton.py requires.
An episode whose model call(s) failed gets no compiled.json and is not run.
"""
import argparse
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))   # package root
sys.path.insert(0, str(HERE))
import compile_codex  # noqa: E402
from attach_xy import attach_xy  # noqa: E402
from place_tracks import DISK_TOP_MAX, NEUTRAL  # noqa: E402

SKILLS = Path(os.environ.get("COMPASS_SIM_SKILLS", HERE.parents[3] / "skills" / "sim" / "robomme"))   # skill documents

# Fields of the decision that are cross-checked and shown back to the model.
KEYS = ("target_cube", "place_target", "other_targets", "non_target_cubes", "button")


def differences(c, regs, meta, tr):
    """Cross-check a decision against the instruction, the region table and the tracker.

    Args:
        c: The model's decision.
        regs: Reset region table.
        meta: Layout dump metadata (meta.json; the instruction is task_goal[0]).
        tr: Tracker result (vpb_tracks.json).

    Returns:
        (diffs, info): the differences that trigger a second call, and notes that do not (for example a
        tracker without an answer).
    """
    colour = re.search(r"place the (\w+) cube", meta["task_goal"][0]).group(1)
    # Disks: flat raised regions of a non-neutral colour (the ring colour varies between layouts).
    disks = {r["id"] for r in regs if r.get("kind", "raised") == "raised" and r["top_z"] < DISK_TOP_MAX
             and r["colour"] not in NEUTRAL}
    cubes = {r["id"]: r["colour"] for r in regs if r["colour"] in ("red", "green", "blue") and 0.03 < r["top_z"] < 0.06}
    buttons = {r["id"] for r in regs if r["colour"] in ("white", "grey") and 0.025 < r["top_z"] < 0.04}
    byid = {r["id"]: r for r in regs}
    diffs, info = [], []
    if byid.get(c["target_cube"], {}).get("colour") != colour:
        diffs.append(f"target_cube {c['target_cube']} is not a {colour} region in the table")
    if c["place_target"] not in disks:
        diffs.append(f"place_target {c['place_target']} is not a disk region (disks: {sorted(disks)})")
    bound = list(c["other_targets"]) + [c["place_target"]]
    if sorted(bound) != sorted(disks):
        diffs.append(f"disks bound {sorted(bound)} differ from the disk regions detected {sorted(disks)}")
    others = sorted(i for i, col in cubes.items() if col != colour)
    if sorted(c["non_target_cubes"]) != others:
        diffs.append(f"non_target_cubes {sorted(c['non_target_cubes'])} differ from the other cube regions {others}")
    if c["button"] not in buttons:
        diffs.append(f"button {c['button']} is not a button region (white/grey, about 3 cm high: {sorted(buttons)})")
    if tr.get("chosen_final_region") is None:
        info.append("tracker has no answer (no cross-check of place_target)")
    elif c["place_target"] != tr["chosen_final_region"]:
        diffs.append(f"the tracking tool chose disk region {tr['chosen_final_region']}, you chose {c['place_target']}")
    if not c.get("tracker_agrees", True):
        diffs.append("you set tracker_agrees to false")
    return diffs, info


def call(args, ep, extra_text, tag):
    """Make one model call through compile_codex and keep its files under a tag ("1" or "2").

    Returns:
        (answer, usage): the parsed answer, or None if the call produced no compiled.json, and the usage record.
    """
    a = argparse.Namespace(**vars(args))
    a.extra_text = extra_text
    _, _, out, usage = compile_codex.compile_one(a, ep)
    d = args.resets / f"ep{ep}"
    for src, dst in (("compile_input.txt", f"compile_input{tag}.txt"), ("compile_usage.json", f"compile_usage{tag}.json"),
                     ("compile_events.jsonl", f"compile_events{tag}.jsonl")):
        if (d / src).exists():
            (d / src).replace(d / dst)
    if (d / "compiled.json").exists():
        (d / "compiled.json").replace(d / f"compiled_model{tag}.json")
        return out, usage
    return None, usage


def one(args, ep):
    """Compile one episode (first call, cross-check, optional second call, disk positions); return (ep, line)."""
    d = args.resets / f"ep{ep}"
    (d / "compiled.json").unlink(missing_ok=True)
    (d / "disagreement.txt").unlink(missing_ok=True)
    regs = json.loads((d / "regions.json").read_text())
    meta = json.loads((d / "meta.json").read_text())
    tr = json.loads((d / "vpb_tracks.json").read_text())
    first, u1 = call(args, ep, list(args.extra_text), "1")
    if first is None:
        return ep, f"NO MODEL DECISION (first call failed: {u1.get('returncode')}, {u1.get('attempts')} attempts)"
    diffs, info = differences(first, regs, meta, tr)
    rec = {"first": {k: first[k] for k in KEYS}, "first_notes": first.get("notes", ""), "disagreements": diffs,
           "info": info, "second_call": bool(diffs), "usage": [u1]}
    final = first
    if diffs:
        (d / "disagreement.txt").write_text(
            f"Your first answer was {json.dumps({k: first[k] for k in KEYS})}. A mechanical cross-check differs "
            "from it:\n- " + "\n- ".join(diffs) +
            "\nLook at the images again and give your final answer. The checks and the tool can be wrong (a disk can"
            " be split in the region table, the tool can miss a rest); keep your first answer if the images support it.\n")
        second, u2 = call(args, ep, list(args.extra_text) + ["disagreement.txt"], "2")
        rec["usage"].append(u2)
        if second is None:
            return ep, f"NO MODEL DECISION (second call failed after disagreement {diffs})"
        final = second
        rec.update(second={k: second[k] for k in KEYS}, second_notes=second.get("notes", ""),
                   remaining=differences(second, regs, meta, tr)[0])
    c = dict(final, decided_by="model", model=args.model, crosscheck=rec)
    attach_xy(c, regs, tr)
    (d / "compiled.json").write_text(json.dumps(c, indent=1))
    return ep, (f"place {first['place_target']}" + (f" -> second {final['place_target']}" if diffs else "")
                + f" | tracker {tr.get('chosen_final_region')}" + (f" | DISAGREE {diffs}" if diffs else "")
                + (f" | {info}" if info else "") + f" | notes: {final.get('notes', '')[:140]}")


def main():
    """Compile the episodes given on the command line in parallel and print one line per episode."""
    ap = argparse.ArgumentParser()
    ap.add_argument("resets", type=Path)
    ap.add_argument("episodes")
    cli = ap.parse_args()
    skill = (SKILLS / "videoplacebutton").resolve()
    extra = json.loads((skill / "compile.json").read_text())
    args = argparse.Namespace(
        skill=skill, resets=cli.resets.resolve(),
        model=os.environ.get("COMPILE_MODEL", "gpt-6.1-sol"), effort="medium",
        extra_images=extra["extra_images"], extra_text=extra["extra_text"],
        timeout=int(os.environ.get("COMPILE_TIMEOUT", 150)), retries=int(os.environ.get("COMPILE_RETRIES", 3)),
        backoff=float(os.environ.get("COMPILE_BACKOFF", 30)))
    with ThreadPoolExecutor(int(os.environ.get("COMPILE_JOBS", 2))) as pool:
        for ep, line in pool.map(lambda e: one(args, e), compile_codex.parse_eps(cli.episodes)):
            print(f"ep{ep}: {line}", flush=True)


if __name__ == "__main__":
    main()
