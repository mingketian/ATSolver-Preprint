#!/usr/bin/env bash
# Dedicated Mac entry point. No automatic-study or historical main jobs.
set -euo pipefail

delivery_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
export ATSOLVER_LIMA_INSTANCE=${ATSOLVER_REBUTTAL_INSTANCE:-atsolver-rebuttal-task1-to5}
export ATSOLVER_LIMA_RESULTS_ROOT=${ATSOLVER_REBUTTAL_RESULTS_ROOT:-$HOME/atsolver-rebuttal-task1-to5-results}
[[ "$ATSOLVER_LIMA_INSTANCE" != atsolver-formal ]] || { echo 'Use a dedicated rebuttal instance, not the old study VM' >&2; exit 2; }
wrapper="$delivery_dir/lima_formal.sh"
command_name=${1:-help}
shift || true

case "$command_name" in
  bootstrap)
    [[ $# -eq 0 ]] || { echo 'bootstrap takes no arguments' >&2; exit 2; }
    if [[ -n "${LIMACTL:-}" ]]; then lima_cmd=$LIMACTL
    elif command -v limactl >/dev/null 2>&1; then lima_cmd=$(command -v limactl)
    else lima_cmd="$HOME/.local/bin/limactl"; fi
    if [[ ! -x "$lima_cmd" ]]; then bash "$wrapper" install-lima; fi
    status=$("$lima_cmd" list --format '{{.Status}}' "$ATSOLVER_LIMA_INSTANCE" 2>/dev/null || true)
    if [[ -z "$status" ]]; then bash "$wrapper" create
    elif [[ "$status" != Running ]]; then bash "$wrapper" start; fi
    # The mounted script is available even before /opt/atsolver is synced.
    exec bash "$wrapper" run -- bash /mnt/atsolver-src/lima/guest_rebuttal_task1_to5.sh bootstrap
    ;;
  prepare|check|freeze|smoke|approve-smoke|formal|replay|summarize|cost|historical-cost)
    exec bash "$wrapper" run -- bash lima/guest_rebuttal_task1_to5.sh "$command_name" "$@"
    ;;
  status|start|stop|shell)
    exec bash "$wrapper" "$command_name" "$@"
    ;;
  help|--help|-h)
    cat <<'USAGE'
Mac Terminal, from run_ATSolver:
  bash lima/rebuttal_task1_to5.sh bootstrap
  bash lima/rebuttal_task1_to5.sh prepare CAMPAIGN PROVIDER_JSON_RELATIVE_TO_CHECKOUT
  bash lima/rebuttal_task1_to5.sh check CAMPAIGN
  bash lima/rebuttal_task1_to5.sh freeze CAMPAIGN
  bash lima/rebuttal_task1_to5.sh smoke CAMPAIGN --allow-live-api
  bash lima/rebuttal_task1_to5.sh approve-smoke CAMPAIGN --reviewed
  bash lima/rebuttal_task1_to5.sh formal CAMPAIGN --allow-live-api
  bash lima/rebuttal_task1_to5.sh replay CAMPAIGN smoke|formal
  bash lima/rebuttal_task1_to5.sh summarize CAMPAIGN smoke|formal
  bash lima/rebuttal_task1_to5.sh cost CAMPAIGN
  bash lima/rebuttal_task1_to5.sh historical-cost CAMPAIGN

bootstrap downloads/builds/checks only; no model calls. smoke/formal prompt
for credentials inside the guest. Review smoke traces before approve-smoke.
Search, replay and summaries resume through their original audited runners.
Results: ~/atsolver-rebuttal-task1-to5-results/rebuttal_task1_to5/CAMPAIGN
USAGE
    ;;
  *) echo "Unknown command: $command_name" >&2; exit 2 ;;
esac
