#!/bin/bash
# Usage: compile_pl.sh <first>-<last>
#
# PatternLock compile step, run once before control on the layout dumps written by prepare.sh (including the
# tracker output of tools/patternlock/pattern.py). model_compile.py makes one model decision per episode,
# cross-checks it against both trackers and the grid rules, makes one second call on any difference (whose
# answer is used) and writes compiled.json: the model's node sequence together with the tracker readings.
# Every episode of the range is compiled again; an episode whose call fails has no compiled.json and is not run.
source "$(dirname "${BASH_SOURCE[0]}")/../../paths.sh"
L=${COMPASS_SIM_DUMPS:-$O/resets}; EPS=$1
export COMPILE_MODEL=${COMPILE_MODEL:-gpt-6.1-sol} COMPILE_JOBS=${COMPILE_JOBS:-3} COMPILE_TIMEOUT=${COMPILE_TIMEOUT:-150} COMPILE_RETRIES=${COMPILE_RETRIES:-4}
cd $D
python3 tools/patternlock/model_compile.py $L/PatternLock $EPS 2>&1 | tee -a $L/PatternLock/compile_$EPS.log
echo COMPILE_DONE
