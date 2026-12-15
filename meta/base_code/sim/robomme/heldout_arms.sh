#!/bin/bash
# heldout_arms.sh <Task> <tag> [workers]
# Run the held-out comparison of one delivered fine skill: every standard arm on episodes 12-49, once each,
# with [workers] parallel jobs (default 3), and print the success count per arm.
source "$(dirname "${BASH_SOURCE[0]}")/paths.sh"
T=$1; t=$(echo $T | tr 'A-Z' 'a-z'); TAG=$2; P=${3:-3}
mkdir -p $O/logs
arms="policy language waypoint strict contact"; [ -f $SKILLS/$t/opts_empty.json ] && arms="$arms empty"
for a in $arms; do for r in 12-24 25-37 38-49; do echo "$a $r"; done; done > $O/logs/${t}_${TAG}.jobs
export D O T t TAG
xargs -P $P -L 1 bash -c 'bash $D/arm.sh $T $1 $0 ${t}_test_${TAG}_$0 > $O/logs/${t}_${TAG}_$0_$1.log 2>&1' < $O/logs/${t}_${TAG}.jobs
for a in $arms; do
  python3 - $O/${t}_test_${TAG}_$a/runs.jsonl $a <<'PY'
import json, sys
seen = {}
for line in open(sys.argv[1]):
    r = json.loads(line)
    if r.get("status") and (r["status"] != "error" or r["episode"] not in seen):
        seen[r["episode"]] = r
ok = sum(r["status"] == "success" for r in seen.values()); err = sum(r["status"] == "error" for r in seen.values())
print(f"HELDOUT {sys.argv[2]}: {ok}/{len(seen)} success, {err} errors")
PY
done
echo HELDOUT_DONE
