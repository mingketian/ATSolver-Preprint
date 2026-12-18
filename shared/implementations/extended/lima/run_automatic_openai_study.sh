#!/usr/bin/env bash
# One host-side command for a Mac collaborator: install/start/bootstrap Lima,
# then prepare and execute the complete 28-job study inside the formal guest.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HOST_RESULTS_ROOT=${1:-${ATSOLVER_LIMA_RESULTS_ROOT:-$HOME/atsolver-lima/results}}
APPROVED_BY=${2:-${APPROVED_BY:-study-owner}}
INSTANCE=${ATSOLVER_LIMA_INSTANCE:-atsolver-formal}
LIMACTL_BIN=${LIMACTL:-}
export ATSOLVER_LIMA_RESULTS_ROOT="$HOST_RESULTS_ROOT"

if [[ -z "$LIMACTL_BIN" ]]; then
  if command -v limactl >/dev/null 2>&1; then
    LIMACTL_BIN=$(command -v limactl)
  else
    LIMACTL_BIN="$HOME/.local/bin/limactl"
  fi
fi

if [[ ! -x "$LIMACTL_BIN" ]]; then
  bash "$ROOT/lima/lima_formal.sh" install-lima
fi

status=$("$LIMACTL_BIN" list --format '{{.Status}}' "$INSTANCE" 2>/dev/null || true)
case "$status" in
  Running) ;;
  "") bash "$ROOT/lima/lima_formal.sh" create ;;
  *) bash "$ROOT/lima/lima_formal.sh" start ;;
esac

# Bootstrap is intentionally idempotent.  It syncs the current checkout,
# builds Linux-native receipts, downloads/verifies the 35 inputs, and leaves
# the provider-free targeted tests to the automatic study script.
bash "$ROOT/lima/lima_formal.sh" bootstrap --skip-tests

mkdir -p "$HOST_RESULTS_ROOT"
HOST_RESULTS_ROOT="$(cd "$HOST_RESULTS_ROOT" && pwd -P)"
case "$HOST_RESULTS_ROOT" in
  "${ATSOLVER_LIMA_RESULTS_ROOT:-$HOME/atsolver-lima/results}")
    GUEST_RUN_ROOT=/results/openai-formal-study
    ;;
  *)
    # The Lima instance mounts the results root chosen when it was created.
    # Refuse a misleading host path instead of writing results somewhere else.
    configured=${ATSOLVER_LIMA_RESULTS_ROOT:-$HOME/atsolver-lima/results}
    configured="$(cd "$configured" 2>/dev/null && pwd -P || printf '%s' "$configured")"
    if [[ "$HOST_RESULTS_ROOT" != "$configured" ]]; then
      printf '%s\n' "The running Lima instance mounts $configured, not $HOST_RESULTS_ROOT." >&2
      printf '%s\n' "Set ATSOLVER_LIMA_RESULTS_ROOT before creating the instance, or use the configured path." >&2
      exit 2
    fi
    GUEST_RUN_ROOT=/results/openai-formal-study
    ;;
esac

printf '\nThe provider-free preparation now runs inside Lima.\n'
printf 'When prompted inside the guest, enter the provider API key; input is hidden and process-only.\n\n'
bash "$ROOT/lima/lima_formal.sh" formal -- \
  bash scripts/run_automatic_openai_study.sh "$GUEST_RUN_ROOT" "$APPROVED_BY"

printf '\nHost-visible results: %s/openai-formal-study\n' "$HOST_RESULTS_ROOT"
