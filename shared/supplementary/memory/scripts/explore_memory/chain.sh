#!/bin/bash
# Usage: CPU=2 PLAN=plans/v1.frozen.json OUT=runs/v1/exp1 EXP=exp1 [MEMORY=memory/x.json] chain.sh "m6:0 m8:1"
set -u
: "${ATSOLVER_STUDENT_ROOT:?}"
HERE=$ATSOLVER_STUDENT_ROOT/experiments/explore_memory
for item in $1; do
  case_=${item%%:*}; rep=${item##*:}
  echo "START $case_ r$rep $(date -Is)"
  MEM=(); [ -n "${MEMORY:-}" ] && MEM=(--memory experiments/explore_memory/$MEMORY)
  KEY_FILE=${KEY_FILE:-} $HERE/run_em.sh search --plan experiments/explore_memory/$PLAN --case $case_ --rep $rep --exp $EXP \
    "${MEM[@]}" --output experiments/explore_memory/$OUT --allow-live-api --spend-cap 145 --prior-spend 62.61
  echo "DONE $case_ r$rep $(date -Is)"
done
echo "CHAIN END $(date -Is)"
