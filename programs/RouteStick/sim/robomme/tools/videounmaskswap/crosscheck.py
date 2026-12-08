"""Cross-check the VideoUnmaskSwap compile decisions against the instruction, the tracker and the region table.

Usage (from compile_task.sh): crosscheck.py <layout dump dir of the task> <first>-<last>

Pure Python, no model call. Checks the decision against the instruction (number of containers to lift), the
demonstration tracker (`tracks.txt`: final region of the container over each named colour) and the region
table. For every disputed layout it writes ep<i>/disagreement.txt, which is shown to the model in one second
call whose answer is used; for an undisputed layout it deletes a stale file. It never edits compiled.json.
"""
import json
import re
import sys
from pathlib import Path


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


def check(c, reg, goal, d):
    """Return the issues found in decision `c` of episode directory `d` (empty if it agrees)."""
    issues = []
    bad = [x for x in c.get("targets", []) + c.get("non_targets", []) if x not in reg]
    if bad:
        return [f"ids {bad} are not in the region table"]
    wanted = re.findall(r"hiding the (\w+) cube", goal)
    if len(c.get("targets", [])) != len(wanted):
        issues.append(f"instruction names {len(wanted)} container(s) to pick, decision lists {len(c.get('targets', []))}")
    # Tracker reading: the final region of the container that came down over each named colour.
    tracks = {}
    f = d / "tracks.txt"
    if f.exists():
        for line in f.read_text().splitlines():
            m = re.match(r"\s*\d+\s+(\w+)\s+\(.*\)\s+[\d.]+\s+(\d+)\s*$", line)
            if m:
                tracks[m.group(1)] = int(m.group(2))
    by_tracker = [tracks.get(w) for w in wanted]
    if all(x is not None for x in by_tracker) and by_tracker != c.get("targets"):
        issues.append(f"the tracker ends the containers over {wanted} at regions {by_tracker}, decision says {c.get('targets')}")
    if set(c.get("targets", [])) & set(c.get("non_targets", [])):
        issues.append("a region is listed both as target and as non-target")
    return issues


if __name__ == "__main__":
    n = sum(report(d, i, check(c, reg, goal, d), c) for i, d, c, reg, goal in episodes(sys.argv[1], sys.argv[2]))
    print(f"CROSSCHECK disagreements: {n}")
