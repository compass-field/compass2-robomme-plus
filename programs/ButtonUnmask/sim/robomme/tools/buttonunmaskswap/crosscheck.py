#!/usr/bin/env python3
"""Cross-check the ButtonUnmaskSwap compile decisions against the instruction and the region table.

Usage (from compile_task.sh): crosscheck.py <layout dump dir of the task> <first>-<last>

Pure Python, no numpy. Checks per episode: the colour estimates of the target regions match the instruction's
colour words, in order; the buttons are two grey regions at button height; the non-target cubes are the
remaining cube regions. For every episode it disputes it writes ep<i>/disagreement.txt, which is shown to the
model in one second call whose answer is used as given; for an undisputed episode it deletes a stale file. It
never edits compiled.json. Episodes that already had their second call (compiled_first.json exists) are left as
they are.
"""
import json
import re
import sys
from pathlib import Path


def disagreements(d):
    """Return the disagreements found for the compiled decision of episode directory `d`."""
    comp = json.loads((d / "compiled.json").read_text())
    regions = {r["id"]: r for r in json.loads((d / "regions.json").read_text())}
    instr = json.loads((d / "meta.json").read_text())["task_goal"][0]
    words = re.findall(r"hiding the (\w+) cube", instr)
    issues = []
    tcol = [regions[i]["colour"] if i in regions else f"unknown id {i}" for i in comp["targets"]]
    if tcol != words:
        issues.append(f"instruction names {words} in order; the decision's target regions {comp['targets']} are {tcol}")
    btn = comp["buttons"]
    # A button is a grey region whose centre lies within 6 mm of 3.4 cm height.
    if len(btn) != 2 or any(i not in regions or regions[i]["colour"] != "grey" or abs(regions[i]["centre"][2] - 0.034) > 0.006 for i in btn):
        issues.append(f"buttons {btn} are not two grey regions at button height")
    cubes = {i for i, r in regions.items() if r["colour"] not in ("grey", "white", "black") and 0.025 < r["centre"][2] < 0.05}
    rest = cubes - set(comp["targets"])
    if set(comp["non_target_cubes"]) != rest:
        issues.append(f"non_target_cubes {comp['non_target_cubes']} differ from the other cube regions {sorted(rest)}")
    return issues


def main(root, span):
    """Cross-check every episode of `span` and print the number of disputed decisions."""
    a, _, b = span.partition("-")
    n = 0
    for ep in range(int(a), int(b or a) + 1):
        d = Path(root) / f"ep{ep}"
        if not (d / "compiled.json").exists() or not (d / "compile_usage.json").exists():
            print(f"ep{ep}: no compiled decision")
            continue
        if (d / "compiled_first.json").exists():
            continue
        comp = json.loads((d / "compiled.json").read_text())
        dis = disagreements(d)
        f = d / "disagreement.txt"
        if dis:
            f.write_text("A mechanical cross-check disagrees with your first answer: " + "; ".join(dis) + ".\n"
                         f"Your first answer was: {json.dumps(comp)}\nThe check can be wrong. Look at the "
                         "instruction and the images again and give your final answer; it is used as given.\n")
            print(f"ep{ep}: " + " | ".join(dis))
            n += 1
        else:
            f.unlink(missing_ok=True)
        if comp.get("notes"):
            print(f"ep{ep}: notes: {comp['notes']}")
    print(f"CROSSCHECK disagreements: {n}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
