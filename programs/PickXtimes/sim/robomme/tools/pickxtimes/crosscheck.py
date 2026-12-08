"""Cross-check the PickXtimes compile decisions against the instruction and the region table (pure Python).

Usage (from compile_task.sh): crosscheck.py <layout dump dir of the task> <first>-<last>

Checks the decision against the instruction (colour word, repetition count) and the region table (ids exist,
object heights fit, three distinct regions). For every disputed layout it writes ep<i>/disagreement.txt, which
is shown to the model in one second call whose answer is used; for an undisputed layout it deletes a stale
file. It never edits compiled.json.
"""
import json
import re
import sys
from pathlib import Path

# Number words of the instruction's repetition count.
WORDS = {"one": 1, "once": 1, "two": 2, "twice": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
         "eight": 8, "nine": 9, "ten": 10}


def episodes(root, span):
    """Yield the episodes of `span` whose first decision has not had its second call yet.

    Args:
        root: Layout dump directory of the task (contains ep<i>/).
        span: Episode range "<first>-<last>" or a single index.

    Yields:
        Tuples (index, episode directory, compiled decision, region table keyed by id, instruction).
    """
    a, _, b = span.partition("-")
    for i in range(int(a), int(b or a) + 1):
        d = Path(root) / f"ep{i}"
        if (d / "compiled.json").exists() and not (d / "compiled_first.json").exists():
            yield i, d, json.loads((d / "compiled.json").read_text()), \
                {r["id"]: r for r in json.loads((d / "regions.json").read_text())}, \
                json.loads((d / "meta.json").read_text())["task_goal"][0]


def report(d, i, issues, c):
    """Write ep<i>/disagreement.txt for a disputed decision, or delete a stale one; return True if disputed."""
    f = d / "disagreement.txt"
    if issues:
        f.write_text("A mechanical check disagrees with a first decision for this episode (it can be wrong too; "
                     "decide again from the images):\n" + "".join(f"- {x}\n" for x in issues)
                     + f"First decision: {json.dumps(c)}\n")
        print(f"ep{i}: " + "; ".join(issues))
    else:
        f.unlink(missing_ok=True)
    return bool(issues)


def check(c, reg, goal):
    """Return the issues found in decision `c` (an empty list if it agrees with instruction and table)."""
    issues = []
    for key in ("target_cube", "place_target", "button"):
        if c.get(key) not in reg:
            issues.append(f"{key} {c.get(key)} is not an id of the region table")
    if issues:
        return issues
    m = re.search(r"pick up the (\w+) cube", goal)
    if m and reg[c["target_cube"]]["colour"] != m.group(1):
        issues.append(f"instruction names a {m.group(1)} cube, region {c['target_cube']} is {reg[c['target_cube']]['colour']}")
    m = re.search(r"(\w+) times|(once|twice)", goal)
    n = WORDS.get((m.group(1) or m.group(2)) if m else "", 1)
    if c.get("repeat") != n:
        issues.append(f"instruction says {n} repetition(s), decision says {c.get('repeat')}")
    if reg[c["target_cube"]]["top_z"] < 0.03 or reg[c["place_target"]]["top_z"] > 0.02:
        issues.append(f"heights do not fit: cube region top {reg[c['target_cube']]['top_z']:.3f} (cubes are 0.042), "
                      f"place target top {reg[c['place_target']]['top_z']:.3f} (the disk is 0.009)")
    if len({c["target_cube"], c["place_target"], c["button"]}) < 3:
        issues.append("cube, place target and button are not three different regions")
    return issues


if __name__ == "__main__":
    n = sum(report(d, i, check(c, reg, goal), c) for i, d, c, reg, goal in episodes(sys.argv[1], sys.argv[2]))
    print(f"CROSSCHECK disagreements: {n}")
