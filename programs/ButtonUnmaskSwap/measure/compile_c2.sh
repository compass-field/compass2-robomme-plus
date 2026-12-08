#!/bin/bash
# Re-run the cleaned tracker and the model compile (cleaned prompt) on the compass2 layout dumps, ep 0-49.
export PATH=${HOME}/.nvm/versions/node/v24.16.0/bin:$PATH
source ${SIM_BENCH_ROOT:-./sim-bench}/src/robomme/env.sh
cd ${SIM_BENCH_ROOT:-./sim-bench}/src/robomme/compass2/sim/robomme
DST=${SIM_BENCH_ROOT:-./sim-bench}/runs/robomme/compass2/resets/VideoPlaceButton
${SIM_BENCH_ROOT:-./sim-bench}/envs/robomme-eval/bin/python tools/videoplacebutton/place_tracks.py $(for e in $(seq 0 49); do echo $DST/ep$e; done) > $DST/tracks_0-49.log 2>&1
echo TRACKS_RC=$?
COMPILE_MODEL=gpt-6.1-sol COMPILE_JOBS=2 python3 tools/videoplacebutton/model_compile.py $DST 0-49
echo COMPILE_DONE
