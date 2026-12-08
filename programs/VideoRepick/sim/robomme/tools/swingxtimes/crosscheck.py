#!/usr/bin/env python3
"""Cross-check the SwingXtimes compile decisions against the instruction and the region table.

Usage (from compile_task.sh): crosscheck.py <layout dump dir of the task> <first>-<last>

Pure Python, no numpy. Checks: repeat against a regular-expression reading of the instruction's N; the colour
estimate of the bound cube region against the instruction's colour word (and that a cube region is bound at
all); right/left against world y (the robot's right is the smaller y). For every episode it disputes it writes
ep<i>/disagreement.txt, which is shown to the model in one second call whose answer is used as given; for an
undisputed episode it deletes a stale file. It never edits compiled.json. Episodes that already had their second
call (compiled_first.json exists) are left as they are.
"""
import json
import re
import sys
from pathlib import Path

WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}


def rule(text):
    """Return (colour word, repeat count) read from the instruction.

    Same rule as tasks/swingxtimes.py parse_instruction.
    """
    c = re.search(r"pick up the (\w+) cube", text)
    n = re.search(r"repeating this [\w-]+ motion (\w+) times", text)
    return (c.group(1) if c else None), (1 if n is None else WORDS.get(n.group(1), int(n.group(1)) if n.group(1).isdigit() else 1))


def disagreements(d):
    """Return the disagreements found for the compiled decision of episode directory `d`."""
    goal = json.loads((d / "meta.json").read_text())["task_goal"][0]
    comp = json.loads((d / "compiled.json").read_text())
    regs = {r["id"]: r for r in json.loads((d / "regions.json").read_text())}
    colour, n = rule(goal)
    out = []
    if int(comp["repeat"]) != n:
        out.append(f"your repeat {comp['repeat']} differs from a regular-expression reading of the instruction, "
                   f"which gives {n}")
    tc = comp.get("target_cube", -1)
    if tc not in regs:
        out.append(f"target_cube is {tc}: without a region the field has no colour from you for the named cube")
    elif regs[tc]["colour"] != colour:
        out.append(f"your target_cube {tc} has colour estimate {regs[tc]['colour']} but the instruction names "
                   f"a {colour} cube")
    r, l = comp["right_target"], comp["left_target"]
    if r in regs and l in regs and regs[r]["centre"][1] > regs[l]["centre"][1]:
        out.append(f"your right_target {r} has world y {regs[r]['centre'][1]:.3f}, larger than your left_target "
                   f"{l} at y {regs[l]['centre'][1]:.3f} (the robot's right is the smaller y)")
    return out


def main(root, span):
    """Cross-check every episode of `span` and print the number of disputed decisions."""
    a, _, b = span.partition("-")
    n = 0
    for ep in range(int(a), int(b or a) + 1):
        d = Path(root) / f"ep{ep}"
        if not (d / "compiled.json").exists():
            print(f"ep{ep}: no compiled decision")
            continue
        if (d / "compiled_first.json").exists():
            continue
        dis = disagreements(d)
        f = d / "disagreement.txt"
        if dis:
            first = (d / "compiled.json").read_text()
            f.write_text("A mechanical cross-check disagrees with your first answer: " + "; ".join(dis) + ".\n"
                         f"Your first answer was: {first.strip()}\nThe check can be wrong. Look at the instruction "
                         "and the images again and give your final answer; it is used as given.\n")
            print(f"ep{ep}: " + "; ".join(dis))
            n += 1
        else:
            f.unlink(missing_ok=True)
    print(f"CROSSCHECK disagreements: {n}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
