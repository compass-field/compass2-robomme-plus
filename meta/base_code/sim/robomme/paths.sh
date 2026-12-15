# Paths shared by every shell script of this package. Override them through the environment.
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"        # this package
O="${COMPASS_SIM_RUNS:-$D/runs}"                          # run directories, layout dumps (resets/), logs
SKILLS="${COMPASS_SIM_SKILLS:-$(cd "$D/../../skills/sim/robomme" && pwd)}"   # skill documents and declarative assets
PY="${ROBOMME_PYTHON:-python3}"                           # interpreter of the RoboMME environment
if [ -n "${ROBOMME_ENV_SH:-}" ]; then source "$ROBOMME_ENV_SH"; fi   # optional environment setup script
