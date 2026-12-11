#!/bin/bash
# run_suite.sh <Task> <suite file> <out dir> [max steps]
# Run an injection / stress suite on ORIGINAL RoboMME on this machine, one episode at a time (<DEV_HOST> has one GPU
# shared with other agents: run at most one simulator yourself). Suite lines: `name episode variant spec-json|none`
# (the pool format; `variant` is passed as COMPASS_VARIANT). Appends `<name> RESULT ...` lines to <out>/results.txt
# and skips names already there. For 50-episode regressions use the CloudML pool (regress.sh) instead.
set -u
T=$1; SUITE=$2; OUT=$3; MAXS=${4:-1300}
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY=${ROBOMME_PYTHON:-<EVAL_PYTHON>}
export ROBOMME_POLICY_REPO=${ROBOMME_POLICY_REPO:-<ROBOMME_POLICY_REPO>}
export COMPASS_LLM_BROKER=${COMPASS_LLM_BROKER:-http://127.0.0.1:8770} COMPILE_MODEL=${COMPILE_MODEL:-gpt-6.1-sol}
mkdir -p $OUT; touch $OUT/results.txt
while read -r name ep var spec; do
  [ -z "$name" ] && continue; case "$name" in \#*) continue;; esac
  grep -q "^$name RESULT" $OUT/results.txt && continue
  inj=(); [ "$spec" = none ] || inj=(--inject "$spec")
  ( cd $D && COMPASS_VARIANT=$var $PY fake_plus_sim.py $ep $OUT/$name $MAXS --task $T "${inj[@]}" ) > $OUT/$name.stdout 2>&1
  r=$(grep -E "^RESULT" $OUT/$name.stdout | tail -1); [ -n "$r" ] || r="RESULT $ep crash"
  echo "$name $r" >> $OUT/results.txt; echo "$name $r"
done < $SUITE
