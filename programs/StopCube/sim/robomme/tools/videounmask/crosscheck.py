"""Cross-check the VideoUnmask compile decisions against the instruction, the region table and the cube map.

Usage (from compile_task.sh): crosscheck.py <layout dump dir of the task> <first>-<last>

Pure Python, no numpy. Checks, per episode: ids exist; the number of targets equals the number of cubes the
instruction names; targets and non-targets are disjoint; every container region (raised, top above 6 cm) is
either a target or a non-target; the targets equal the containers the cube-position tool (cube_map.json) found
nearest to the named cubes. For every disputed episode it writes ep<i>/disagreement.txt (the model is then asked
once more and its second answer is used); it deletes a stale file and never edits compiled.json.
"""
import json
import re
import sys
from pathlib import Path

CONTAINER_TOP = 0.06    # m; containers are about 7.5 cm tall, cubes about 3.3 cm
TOOL_MAX_DIST = 0.03     # the tool's nearest container must stand within 3 cm of where the cube stood


def episodes(root, span):
    """Yield (index, episode directory) for every episode whose first decision has not had its second call."""
    a, _, b = span.partition("-")
    for i in range(int(a), int(b or a) + 1):
        d = Path(root) / f"ep{i}"
        if (d / "compiled.json").exists() and not (d / "compiled_first.json").exists():
            yield i, d


def check(d):
    """Return (compiled decision, issues) for episode directory `d`; issues is empty if the decision agrees."""
    c = json.loads((d / "compiled.json").read_text())
    reg = {r["id"]: r for r in json.loads((d / "regions.json").read_text())}
    goal = json.loads((d / "meta.json").read_text())["task_goal"][0]
    issues = []
    tg, nt = c.get("targets", []), c.get("non_targets", [])
    bad = [x for x in tg + nt if x not in reg]
    if bad:
        return c, [f"ids {bad} are not in the region table"]
    wanted = re.findall(r"hiding the (\w+) cube", goal)
    if len(tg) != len(wanted):
        issues.append(f"the instruction names {len(wanted)} cube(s) {wanted}, the decision lists {len(tg)} target(s)")
    if len(set(tg)) != len(tg):
        issues.append("a target region is listed twice")
    if set(tg) & set(nt):
        issues.append("a region is listed both as target and as non-target")
    containers = {i for i, r in reg.items() if r["kind"] == "raised" and r["top_z"] > CONTAINER_TOP}
    missing = sorted(containers - set(tg) - set(nt))
    if missing:
        issues.append(f"container regions {missing} (raised, top above 6 cm) are neither target nor non-target")
    f = d / "cube_map.json"
    if f.exists():
        tool = {r["colour"]: r for r in json.loads(f.read_text())}
        by_tool = []
        for w in wanted:
            r = tool.get(w, {})
            by_tool.append(r.get("region") if r.get("seen_frames") and (r.get("dist") or 1) <= TOOL_MAX_DIST else None)
        if all(x is not None for x in by_tool) and by_tool != tg:
            issues.append(f"the cube-position tool puts the {wanted} cube(s) under regions {by_tool}, "
                          f"the decision says {tg}")
    return c, issues


def report(d, i, c, issues):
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


if __name__ == "__main__":
    n = 0
    for i, d in episodes(sys.argv[1], sys.argv[2]):
        c, issues = check(d)
        n += report(d, i, c, issues)
    print(f"CROSSCHECK disagreements: {n}")
