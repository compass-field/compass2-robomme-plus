#!/bin/bash
# probe.sh <out jsonl> <ref> <episodes> <offsets>   (measurement runs, original RoboMME)
export ROBOMME_POLICY_REPO=${SIM_BENCH_ROOT:-./sim-bench}/src/robomme/robomme_policy_learning
source ${SIM_BENCH_ROOT:-./sim-bench}/src/robomme/env.sh
cd ${SIM_BENCH_ROOT:-./sim-bench}/src/robomme/compass2/sim/robomme
${SIM_BENCH_ROOT:-./sim-bench}/envs/robomme-eval/bin/python ../../measure/probe_release.py ${SIM_BENCH_ROOT:-./sim-bench}/runs/robomme/compass_field/resets "$@" 2>&1 | grep --line-buffered -v -i 'warn\|pynvml'
