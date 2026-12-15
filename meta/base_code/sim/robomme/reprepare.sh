#!/bin/bash
# reprepare.sh <Task> [<Task> ...]
# Rebuild every layout dump after a change to perception.py and list the episodes whose region table changed
# (their compiled decisions refer to the previous region ids and must be recompiled), and those whose table is
# the same but a region centre moved by more than 3 mm.
source "$(dirname "${BASH_SOURCE[0]}")/paths.sh"
for T in "$@"; do
  for d in $O/resets/$T/ep*/; do [ -f $d/regions.json ] && cp $d/regions.json $d/regions.prev.json; done
  bash $D/prepare.sh $T 0-49 | tail -1
  python3 - "$O/resets/$T" "$T" <<'PY'
import json, sys, glob, os
root, task = sys.argv[1], sys.argv[2]
changed, moved = [], []
for d in sorted(glob.glob(root + "/ep*"), key=lambda p: int(p.rsplit("ep", 1)[1])):
    if not os.path.exists(d + "/regions.prev.json"):
        continue
    a = json.load(open(d + "/regions.prev.json")); b = json.load(open(d + "/regions.json"))
    ep = int(d.rsplit("ep", 1)[1])
    if [(r["kind"], r["colour"]) for r in a] != [(r["kind"], r["colour"]) for r in b]:
        changed.append(ep)
    elif max(max(abs(x - y) for x, y in zip(r["centre"], q["centre"])) for r, q in zip(a, b)) > 0.003:
        moved.append(ep)
json.dump({"changed": changed, "moved": moved}, open(root + "/reprepare.json", "w"))
print(f"REPREPARE {task}: table changed {changed}; same table but a centre moved > 3 mm {moved}")
PY
done
echo REPREPARE_DONE
