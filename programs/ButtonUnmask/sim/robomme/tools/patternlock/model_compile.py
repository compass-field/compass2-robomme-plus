#!/usr/bin/env python3
"""Compile the PatternLock task field once per layout, before control: the model decides the node sequence.

The demonstration trackers only cross-check the decision. Called by compile_pl.sh.

Usage: model_compile.py <dump dir>/PatternLock <episodes, e.g. 0-49 or 3,7>
Environment: COMPILE_MODEL, COMPILE_JOBS, COMPILE_TIMEOUT, COMPILE_RETRIES, COMPILE_BACKOFF

Per episode:
 1. first model call (compile_codex.compile_one; inputs: instruction, front.png, overlay, region table,
    grid_overlay.png, demo_sheet.jpg, pattern.txt) -> compiled_model1.json
 2. cross-check the model's sequence against tracker A (tip), tracker B (red highlight) and the mechanical
    rules (adjacent nodes, no repeat, starts on the reset node). Every difference is logged.
 3. if there is any difference: write disagreement.txt and make ONE second call that shows it to the model
    (compiled_model2.json). The second answer is used, whatever the trackers say.
 4. compiled.json = the model's final sequence + the tracker readings as evidence (decided_by "model").
An episode whose model call(s) failed gets no compiled.json and is not run. No rule ever supplies a sequence.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))   # package root
import compile_codex  # noqa: E402

SKILLS = Path(os.environ.get("COMPASS_SIM_SKILLS", HERE.parents[3] / "skills" / "sim" / "robomme"))   # skill documents


def adjacent(n, a, b):
    """Return True if nodes a and b are 8-connected neighbours on the n x n grid."""
    ra, ca, rb, cb = a // n, a % n, b // n, b % n
    return a != b and max(abs(ra - rb), abs(ca - cb)) == 1


def differences(seq, pat):
    """Return the differences between a node sequence and the trackers and grid rules (empty if none).

    Args:
        seq: Node sequence of the model's decision.
        pat: Tracker result of tools/patternlock/pattern.py (pattern.json).
    """
    n, start = pat["n"], pat["start_node"]
    diffs = []
    if not seq:
        return ["the sequence is empty"]
    if seq != pat["tip_seq"]:
        diffs.append(f"tracker A (stick tip) read {pat['tip_seq']}")
    if seq != pat["red_seq"]:
        diffs.append(f"tracker B (red highlight) read {pat['red_seq']}")
    if len(seq) < 2:
        diffs.append("the sequence has fewer than 2 nodes")
    if len(set(seq)) != len(seq):
        diffs.append("a node repeats")
    if any(not 0 <= s < n * n for s in seq):
        diffs.append(f"a node id is outside 0..{n * n - 1}")
    else:
        bad = [(a, b) for a, b in zip(seq[:-1], seq[1:]) if not adjacent(n, a, b)]
        if bad:
            diffs.append(f"consecutive nodes not neighbours on the {n}x{n} grid: {bad}")
    if start is not None and seq[0] != start:
        diffs.append(f"the stick is on node {start} at reset, the sequence starts at {seq[0]}")
    return diffs


def call(args, ep, extra_text, tag):
    """Make one model call through compile_codex and keep its files under a tag.

    Args:
        args: Compile options (compile_codex namespace).
        ep: Episode index.
        extra_text: Extra text files of the layout dump given to the model.
        tag: Suffix of the kept files ("1" for the first call, "2" for the second).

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
    """Compile one episode (first call, cross-check, optional second call) and return (ep, summary line)."""
    d = args.resets / f"ep{ep}"
    (d / "compiled.json").unlink(missing_ok=True)
    (d / "disagreement.txt").unlink(missing_ok=True)
    pat = json.loads((d / "pattern.json").read_text())
    first, u1 = call(args, ep, ["pattern.txt"], "1")
    if first is None:
        return ep, f"NO MODEL DECISION (first call failed: {u1.get('returncode')}, {u1.get('attempts')} attempts)"
    seq1 = [int(s) for s in first.get("sequence", [])]
    diffs = differences(seq1, pat)
    rec = {"first_sequence": seq1, "first_notes": first.get("notes", ""), "disagreements": diffs,
           "second_call": bool(diffs), "usage": [u1]}
    final, notes = seq1, first.get("notes", "")
    if diffs:
        (d / "disagreement.txt").write_text(
            f"Your first answer was {seq1}. A mechanical cross-check differs from it:\n- " + "\n- ".join(diffs) +
            "\nLook at the demonstration frames again (where the stick tip is, the order in which nodes turn red) "
            "and give your final answer. The trackers can be wrong; keep your first answer if the frames support it.\n")
        second, u2 = call(args, ep, ["pattern.txt", "disagreement.txt"], "2")
        rec["usage"].append(u2)
        if second is None:
            return ep, f"NO MODEL DECISION (second call failed after disagreement {diffs})"
        final, notes = [int(s) for s in second.get("sequence", [])], second.get("notes", "")
        rec.update(second_sequence=final, second_notes=notes, remaining=differences(final, pat))
    c = {"sequence": final, "decided_by": "model", "model": args.model, "notes": notes,
         "tracker_tip": pat["tip_seq"], "tracker_red": pat["red_seq"], "start_node": pat["start_node"], "n": pat["n"],
         "crosscheck": rec}
    (d / "compiled.json").write_text(json.dumps(c, indent=1))
    return ep, (f"model {seq1}" + (f" -> second {final}" if diffs else "") + f" | tip {pat['tip_seq']} red {pat['red_seq']}"
                + (f" | DISAGREE {diffs}" if diffs else "") + f" | notes: {notes[:140]}")


def main():
    """Compile the episodes given on the command line in parallel and print one line per episode."""
    ap = argparse.ArgumentParser()
    ap.add_argument("resets", type=Path)
    ap.add_argument("episodes")
    cli = ap.parse_args()
    args = argparse.Namespace(
        skill=(SKILLS / "patternlock").resolve(), resets=cli.resets.resolve(),
        model=os.environ.get("COMPILE_MODEL", "gpt-6.1-sol"), effort="medium",
        extra_images=["grid_overlay.png", "demo_sheet.jpg"], extra_text=["pattern.txt"],
        timeout=int(os.environ.get("COMPILE_TIMEOUT", 150)), retries=int(os.environ.get("COMPILE_RETRIES", 3)),
        backoff=float(os.environ.get("COMPILE_BACKOFF", 30)))
    with ThreadPoolExecutor(int(os.environ.get("COMPILE_JOBS", 2))) as pool:
        for ep, line in pool.map(lambda e: one(args, e), compile_codex.parse_eps(cli.episodes)):
            print(f"ep{ep}: {line}", flush=True)


if __name__ == "__main__":
    main()
