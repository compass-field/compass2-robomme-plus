#!/bin/bash
# run_set.sh <task> <episodes> <mode> <out name> [task opts JSON]
# Run a set of episodes in one mode (see run.py); layout dumps and compiled decisions are read from $O/resets.
# COMPASS_ROBOT=tool selects the tool robot (7 joints, no gripper) for a task that has no task module yet (bare-policy runs).
source "$(dirname "${BASH_SOURCE[0]}")/paths.sh"
OPTS=${5:-}; [ -z "$OPTS" ] && OPTS='{}'
cd $D
$PY run.py --task $1 --episodes $2 --mode $3 --compiled $O/resets --out $O/$4 --task-opts "$OPTS" --robot ${COMPASS_ROBOT:-auto} 2>&1 | grep --line-buffered -v -i 'warn\|pynvml'
