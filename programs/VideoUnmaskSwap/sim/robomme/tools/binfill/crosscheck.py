#!/usr/bin/env python3
"""Cross-check the BinFill compile decisions against a rule reading of the instruction (pure Python, no numpy).

Usage (from compile_task.sh): crosscheck.py <layout dump dir of the task> <first>-<last>

The compiled per-colour counts are compared with a regular-expression reading of the instruction. For every
episode it disputes it writes ep<i>/disagreement.txt, which is shown to the model in one second call whose
answer is used as given; for an undisputed episode it deletes a stale file. It never edits compiled.json.
Episodes that already had their second call (compiled_first.json exists) are left as they are.
"""
import json
import re
import sys
from pathlib import Path

WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}


def rule_counts(text):
    """Return the number of cubes per colour named in the instruction (same rule as tasks/binfill.py parse_counts)."""
    out = {c: 0 for c in ("red", "green", "blue")}
    for w, c in re.findall(r"\b(\w+) (red|green|blue) cubes?\b", text):
        out[c] = WORDS.get(w, int(w) if w.isdigit() else 0)
    return out


def disagreements(d):
    """Return the disagreements between the compiled counts of episode directory `d` and the rule reading."""
    goal = json.loads((d / "meta.json").read_text())["task_goal"][0]
    comp = json.loads((d / "compiled.json").read_text())
    rule = rule_counts(goal)
    model = {c: int(comp["counts"].get(c, 0)) for c in rule}
    return [] if model == rule else [f"your counts {model} differ from a regular-expression reading of the "
                                     f"instruction, which gives {rule}"]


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
