#!/bin/bash
# compile_task.sh <Task> <first>-<last>
# The per-layout compile step, run once before control: one model decision per episode from the layout dump
# written by prepare.sh, a mechanical cross-check, and one second model call for every disputed episode
# (its answer is used).
#   $SKILLS/<task>/compile.json  optional {"extra_images": [...], "extra_text": [...]}: files of the layout
#                                dump shown to the model in addition to the two reset images and the region table
#   tools/<task>/crosscheck.py   optional; called as `crosscheck.py <dump dir of the task> <first>-<last>`.
#                                For every episode it disputes it writes ep<i>/disagreement.txt (and deletes a
#                                stale one); it never edits compiled.json.
# Episodes that already have a decision are skipped; RECOMPILE=1 redoes them. An episode whose call fails has
# no compiled.json afterwards and is not run.
source "$(dirname "${BASH_SOURCE[0]}")/paths.sh"
T=$1; EPS=$2; t=$(echo $T | tr 'A-Z' 'a-z'); a=${EPS%-*}; b=${EPS#*-}; SK=$SKILLS/$t; XC=$D/tools/$t/crosscheck.py; L=${COMPASS_SIM_DUMPS:-$O/resets}
conf() { python3 -c "
import json, os
p = '$SK/compile.json'
print(' '.join((json.load(open(p)) if os.path.exists(p) else {}).get('$1', [])))"; }
IMGS=$(conf extra_images); TXT=$(conf extra_text)
export COMPILE_MODEL=${COMPILE_MODEL:-gpt-6.1-sol} COMPILE_JOBS=${COMPILE_JOBS:-3} COMPILE_TIMEOUT=${COMPILE_TIMEOUT:-150} COMPILE_RETRIES=${COMPILE_RETRIES:-4}
todo=""; for i in $(seq $a $b); do { [ -n "$RECOMPILE" ] || [ ! -s $L/$T/ep$i/compiled.json ]; } && todo="$todo,$i"; done; todo=${todo#,}
if [ -n "$RECOMPILE" ]; then for i in $(seq $a $b); do rm -f $L/$T/ep$i/compiled_first.json $L/$T/ep$i/compile_usage_first.json $L/$T/ep$i/disagreement.txt; done; fi
cd $D
[ -n "$todo" ] && python3 compile_codex.py --skill $SK --resets $L/$T --episodes $todo ${IMGS:+--extra-images $IMGS} ${TXT:+--extra-text $TXT} >> $L/$T/compile_$EPS.log 2>&1
again=""
if [ -f $XC ]; then
  python3 $XC $L/$T $EPS > $L/$T/crosscheck_$EPS.log 2>&1 || echo "cross-check script failed (see $L/$T/crosscheck_$EPS.log)"
  for i in $(seq $a $b); do
    d=$L/$T/ep$i
    if [ -s $d/disagreement.txt ] && [ -s $d/compiled.json ] && [ ! -f $d/compiled_first.json ]; then
      mv $d/compiled.json $d/compiled_first.json; cp $d/compile_usage.json $d/compile_usage_first.json; again="$again,$i"
    fi
  done
  again=${again#,}
  [ -n "$again" ] && python3 compile_codex.py --skill $SK --resets $L/$T --episodes $again ${IMGS:+--extra-images $IMGS} --extra-text $TXT disagreement.txt >> $L/$T/compile_$EPS.log 2>&1
fi
n=0; m=0; kept=0; nd=0
for i in $(seq $a $b); do
  d=$L/$T/ep$i; m=$((m + 1))
  [ -f $d/compiled_first.json ] && nd=$((nd + 1))
  [ -s $d/compiled.json ] || continue
  n=$((n + 1))
  [ -f $d/compiled_first.json ] && python3 -c "
import json, sys
sys.exit(0 if json.load(open('$d/compiled.json')) == json.load(open('$d/compiled_first.json')) else 1)" && kept=$((kept + 1))
done
grep -h '"notes": "[^"]' $(for i in $(seq $a $b); do echo $L/$T/ep$i/compiled.json; done) 2>/dev/null | cut -c1-200
echo "COMPILED $n/$m with $COMPILE_MODEL; disputed by the cross-check $nd (second answer equal to the first: $kept)"
