#!/bin/bash
# prepare.sh <task> <episodes>
# Write the layout dumps for the compile step: reset frames, region tables, overlays and demonstration frames.
# If the fine skill has tools/<task>/prepare_extra.py, it runs afterwards with the episode directories as
# arguments (demonstration trackers and other evidence tools for the compile step).
source "$(dirname "${BASH_SOURCE[0]}")/paths.sh"
t=$(echo $1 | tr 'A-Z' 'a-z')
cd $D
$PY dump_reset.py --task $1 --episodes $2 --out $O/resets 2>&1 | grep --line-buffered -E 'ep[0-9]|DONE|Error|Trace'
dirs=$($PY -c "
import sys
sys.path.insert(0, '.')
from run import parse_eps
print(' '.join('$O/resets/$1/ep%d' % e for e in parse_eps('$2')))" 2>/dev/null | tail -1)
if [ -f tools/$t/prepare_extra.py ]; then $PY tools/$t/prepare_extra.py $dirs 2>&1 | tail -5; fi
echo PREPARE_DONE
