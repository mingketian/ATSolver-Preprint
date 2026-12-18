#!/usr/bin/env bash
# Explicit per-study orchestration for the retained Task1-7 studies.
set -euo pipefail
delivery_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
export ATSOLVER_LIMA_INSTANCE=${ATSOLVER_REBUTTAL_INSTANCE:-atsolver-rebuttal-task1-to9}
export ATSOLVER_LIMA_RESULTS_ROOT=${ATSOLVER_REBUTTAL_RESULTS_ROOT:-$HOME/atsolver-rebuttal-task1-to9-results}
[[ "$ATSOLVER_LIMA_INSTANCE" != atsolver-formal ]] || exit 2
command_name=${1:-help}
shift || true
case "$command_name" in
  bootstrap)
    export ATSOLVER_REBUTTAL_INSTANCE=$ATSOLVER_LIMA_INSTANCE
    export ATSOLVER_REBUTTAL_RESULTS_ROOT=$ATSOLVER_LIMA_RESULTS_ROOT
    exec bash "$delivery_dir/rebuttal_task1_to5.sh" bootstrap "$@" ;;
  prepare|check|freeze|smoke|approve-smoke|formal|replay|summarize|cost|historical-cost|data|audit)
    exec bash "$delivery_dir/lima_formal.sh" run -- bash lima/guest_rebuttal_task1_to9.sh "$command_name" "$@" ;;
  status|start|stop|shell)
    exec bash "$delivery_dir/lima_formal.sh" "$command_name" "$@" ;;
  help|--help|-h)
    printf '%s\n' 'Read docs/REBUTTAL_TASK1_TO9_CN.md for plans, limits and commands.' \
      'bootstrap; data; prepare CAMPAIGN PROVIDER_JSON; check CAMPAIGN; freeze CAMPAIGN' \
      'smoke CAMPAIGN --allow-live-api [--studies task01 m_presets ...]' \
      'approve-smoke CAMPAIGN --reviewed; formal CAMPAIGN --allow-live-api' \
      'Default: task01, m_presets (Task2A+3A: four arms), s_parameters, generalization, retrieval.' \
      'cost CAMPAIGN; historical-cost CAMPAIGN; audit CAMPAIGN (no API).' ;;
  *) printf 'Unknown command: %s\n' "$command_name" >&2; exit 2 ;;
esac
