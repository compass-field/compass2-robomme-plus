#!/bin/bash
# arm_run.sh <c1|c2> <episodes>: the COMPASS (adaptive W_k) arm of VideoPlaceButton, as arm.sh "contact" runs it
# (mode field, COMPASS_FIELD_CONTACT=1, task options from opts.json), without videos.
#   c1 = original Compass1 package (compass_step5, f7e9d85) with its reported compiled decisions
#   c2 = cleaned package (compass2) with the decisions compiled from the cleaned prompt and tracker
A=$1; E=$2
export ROBOMME_POLICY_REPO=${SIM_BENCH_ROOT:-./sim-bench}/src/robomme/robomme_policy_learning COMPASS_FIELD_CONTACT=1
source ${SIM_BENCH_ROOT:-./sim-bench}/src/robomme/env.sh
ROOT=${SIM_BENCH_ROOT:-./sim-bench}/runs/robomme/compass2
if [ $A = c1 ]; then PKG=${SIM_BENCH_ROOT:-./sim-bench}/src/robomme/compass_step5; RES=$ROOT/resets_c1; else PKG=${SIM_BENCH_ROOT:-./sim-bench}/src/robomme/compass2; RES=$ROOT/resets; fi
OPTS=$(tr -d '\n' < $PKG/skills/sim/robomme/videoplacebutton/opts.json)
cd $PKG/sim/robomme
${SIM_BENCH_ROOT:-./sim-bench}/envs/robomme-eval/bin/python run.py --task VideoPlaceButton --episodes $E --mode field --compiled $RES \
  --out $ROOT/vpb_$A --task-opts "$OPTS" --robot auto --no-video 2>&1 | grep --line-buffered -v -i 'warn\|pynvml'
