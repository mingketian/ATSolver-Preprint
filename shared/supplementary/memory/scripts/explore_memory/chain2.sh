#!/bin/bash
# Usage: CPU=2 PLAN=plans/v1.frozen.json OUT=runs/v1 chain2.sh "exp:case:rep:bank ..."   (bank = memory file name or "off")
set -u
: "${ATSOLVER_STUDENT_ROOT:?}"
HERE=$ATSOLVER_STUDENT_ROOT/experiments/explore_memory
for item in $1; do
  IFS=: read -r exp case_ rep bank <<< "$item"
  echo "START $exp $case_ r$rep bank=$bank $(date -Is)"
  MEM=(); [ "$bank" != "off" ] && MEM=(--memory experiments/explore_memory/memory/$bank)
  KEY_FILE=${KEY_FILE:-} $HERE/run_em.sh search --plan experiments/explore_memory/$PLAN --case $case_ --rep $rep --exp $exp \
    "${MEM[@]}" --output experiments/explore_memory/$OUT/$exp --allow-live-api --spend-cap 145 --prior-spend 62.61
  echo "DONE $exp $case_ r$rep $(date -Is)"
done
echo "CHAIN END $(date -Is)"
