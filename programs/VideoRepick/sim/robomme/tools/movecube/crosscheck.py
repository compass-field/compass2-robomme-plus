"""Cross-check the MoveCube compile decisions against the proprioception evidence and the region heights.

Usage (from compile_task.sh): crosscheck.py <layout dump dir of the task> <first>-<last>

Pure Python. It compares the model's manner with the proprioception tool's reading (demo_proprio.txt) and checks
that the bound regions have the heights of their objects (cube top about 0.04 m, peg top about 0.02 m, disk top
about 0.009 m) and are three different regions. For every episode it disputes it writes ep<i>/disagreement.txt,
shown to the model in one second call whose answer is used; it deletes a stale file and never edits
compiled.json. Episodes that already had their second call are left as they are. The check can be wrong too.
"""
import json
import re
import sys
from pathlib import Path

# Accepted top-face height (m) of the region bound to each role.
HEIGHT = {"cube": (0.030, 0.055), "peg": (0.012, 0.030), "target": (0.004, 0.016)}


def check(c, regions, d):
    """Return the issues found in decision `c` of episode directory `d` (an empty list if it agrees)."""
    issues = []
    m = re.search(r"rule reading of the manner: (\w+)", (d / "demo_proprio.txt").read_text()) \
        if (d / "demo_proprio.txt").exists() else None
    tool = m.group(1) if m else "missing"
    if tool != c["manner"]:
        issues.append(f"the proprioception tool reads the manner as {tool}, the decision says {c['manner']}")
    for key, (lo, hi) in HEIGHT.items():
        r = regions.get(c[key])
        if r is None:
            issues.append(f"{key} id {c[key]} is not in the region table")
        elif not lo <= r["top_z"] <= hi:
            issues.append(f"{key} region {c[key]} has top z {r['top_z']:.3f}, expected {lo}-{hi}")
    if len({c["cube"], c["peg"], c["target"]}) < 3:
        issues.append("cube, peg and target are not three different regions")
    return issues


def main():
    """Cross-check the episodes given on the command line and print a one-line summary."""
    root = Path(sys.argv[1])
    a, _, b = sys.argv[2].partition("-")
    missing, disputed, ok = [], [], 0
    for ep in range(int(a), int(b or a) + 1):
        d = root / f"ep{ep}"
        if not (d / "compiled.json").exists():
            missing.append(ep)
            continue
        if (d / "compiled_first.json").exists():      # the second call was made: its answer is final
            continue
        c = json.loads((d / "compiled.json").read_text())
        regions = {r["id"]: r for r in json.loads((d / "regions.json").read_text())}
        issues = check(c, regions, d)
        f = d / "disagreement.txt"
        if issues:
            disputed.append(ep)
            f.write_text("A mechanical check disagrees with a first decision for this episode (it can be wrong too; "
                         "decide again from the images):\n" + "".join(f"- {x}\n" for x in issues)
                         + f"First decision: {json.dumps(c)}\n")
            print(f"ep{ep}: " + "; ".join(issues))
        else:
            ok += 1
            f.unlink(missing_ok=True)
    print(f"agree {ok}, disputed {len(disputed)} {disputed}, not compiled {len(missing)} {missing}")


if __name__ == "__main__":
    main()
