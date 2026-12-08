#!/bin/bash
# arm.sh <Task> <episodes> <arm> <out name>
# Run one arm of the standard comparison with the task options delivered in $SKILLS/<task>/opts.json.
#   policy    the frozen policy with the task instruction
#   language  COMPASS-language: stage prompts only, no field
#   waypoint  COMPASS-waypoint: the field's stage goal as a waypoint, then the policy, no chunk test
#   strict    COMPASS (fixed W_k): the policy makes every contact
#   contact   COMPASS (adaptive W_k): a recovery stage may shrink W_k, down to an empty workspace
#   empty     COMPASS (empty W_k) for the stages named in $SKILLS/<task>/opts_empty.json
source "$(dirname "${BASH_SOURCE[0]}")/paths.sh"
T=$1; t=$(echo $T | tr 'A-Z' 'a-z'); opts=$SKILLS/$t/opts.json
case "$3" in
  policy)   mode=policy;   contact=0 ;;
  language) mode=language; contact=0 ;;
  waypoint) mode=waypoint; contact=0 ;;
  strict)   mode=field;    contact=0 ;;
  contact)  mode=field;    contact=1 ;;
  empty)    mode=field;    contact=1; opts=$SKILLS/$t/opts_empty.json
            [ -f $opts ] || { echo "no $SKILLS/$t/opts_empty.json: this task has no empty-workspace setting"; exit 1; } ;;
  *) echo "unknown arm $3"; exit 1 ;;
esac
OPTS='{}'; [ -f $opts ] && OPTS=$(tr -d '\n' < $opts)
COMPASS_FIELD_CONTACT=$contact bash $D/run_set.sh $T $2 $mode $4 "$OPTS"
