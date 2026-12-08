#!/bin/bash
# Usage: compile_rs.sh <first>-<last>
#
# RouteStick compile step, run once before control on the layout dumps written by prepare.sh (including the
# tracker output of tools/routestick/route.py). compile_codex.py makes one model decision per episode;
# merge_rs.py adds the fitted target row the task field needs and cross-checks the decision against both
# trackers and the route rules. Every disputed episode gets one second call with crosscheck.txt and is merged
# again; the second answer is used, or the first one if the second call fails. Episodes that already have a
# decision are skipped.
source "$(dirname "${BASH_SOURCE[0]}")/../../paths.sh"
T=RouteStick; EPS=$1; L=${COMPASS_SIM_DUMPS:-$O/resets}
a=${EPS%-*}; b=${EPS#*-}
cd $D
todo=$(for i in $(seq $a $b); do [ -s $L/$T/ep$i/compiled.json ] || echo -n "$i,"; done); todo=${todo%,}
[ -n "$todo" ] && python3 compile_codex.py --skill $SKILLS/routestick --resets $L/$T --episodes $todo --jobs ${JOBS:-2} --timeout 420 --retries 4 \
   --extra-images route_sheet.jpg demo_sheet.jpg --extra-text route.txt >> $L/$T/compile_$EPS.log 2>&1
out=$(python3 tools/routestick/merge_rs.py $L/$T $EPS); echo "$out"
dis=$(echo "$out" | tail -1 | sed 's/DISAGREE //')
if [ -n "$dis" ]; then
  python3 compile_codex.py --skill $SKILLS/routestick --resets $L/$T --episodes $dis --jobs ${JOBS:-2} --timeout 420 --retries 4 \
     --extra-images route_sheet.jpg demo_sheet.jpg --extra-text route.txt crosscheck.txt >> $L/$T/compile_$EPS.log 2>&1
  for i in ${dis//,/ }; do [ -s $L/$T/ep$i/compiled.json ] || cp $L/$T/ep$i/compiled_first.json $L/$T/ep$i/compiled.json; done
  echo "--- after the second call"; python3 tools/routestick/merge_rs.py $L/$T $dis --final
fi
echo COMPILE_DONE
