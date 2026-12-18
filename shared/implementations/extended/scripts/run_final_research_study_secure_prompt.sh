#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$ROOT/.venv/bin/python}"

if [[ ! -x "$PYTHON_BIN" ]]; then
  printf '%s\n' "Python executable is unavailable: $PYTHON_BIN" >&2
  exit 2
fi
if [[ "$#" -lt 1 ]]; then
  printf '%s\n' "usage: $0 [--spec <study-spec>] <status|preflight|run-job|run-stage|run-ready|run-all|report-primary|report-core|report-study> ..." >&2
  exit 2
fi
requires_native_scope=0
if [[ " $* " == *" run-job "* || " $* " == *" run-stage "* || \
      " $* " == *" run-ready "* || " $* " == *" run-all "* ]]; then
  requires_native_scope=1
fi
if [[ "$requires_native_scope" -eq 0 ]]; then
  exec env PYTHONPATH="$ROOT/src" "$PYTHON_BIN" \
    -m agentic_solver.cli.run_final_research_study "$@"
fi

# Establish kernel-enforced resource accounting before asking for a secret or
# making any provider call. Slurm/external wrappers can supply their own scope.
if [[ -z "${ATSOLVER_NATIVE_CGROUP_PARENT:-}" || \
      -z "${ATSOLVER_NATIVE_RESOURCE_LAUNCHER:-}" ]]; then
  exec bash "$ROOT/scripts/with_native_cgroup.sh" "$0" "$@"
fi

# Any supported provider key already in the environment is enough. Only prompt
# when none is present, for the provider named by ATSOLVER_LIVE_PROVIDER (the
# formal-study default is OpenAI). The key is exported into this process and its
# children and never written to disk.
if [[ -z "${ANTHROPIC_API_KEY:-}${OPENAI_API_KEY:-}${GEMINI_API_KEY:-}${GOOGLE_API_KEY:-}${MINIMAX_API_KEY:-}${MINIMAX_IO_API_KEY:-}" ]]; then
  case "${ATSOLVER_LIVE_PROVIDER:-openai}" in
    anthropic) key_var=ANTHROPIC_API_KEY ;;
    openai)    key_var=OPENAI_API_KEY ;;
    gemini)    key_var=GEMINI_API_KEY ;;
    minimax)   key_var=MINIMAX_IO_API_KEY ;;
    *)
      printf '%s\n' "Unsupported ATSOLVER_LIVE_PROVIDER: ${ATSOLVER_LIVE_PROVIDER}" >&2
      exit 2
      ;;
  esac
  printf '%s' "${key_var} (hidden, process-only): " >&2
  IFS= read -r -s ATSOLVER_KEY_VALUE
  printf '\n' >&2
  if [[ -z "$ATSOLVER_KEY_VALUE" ]]; then
    printf '%s\n' "No key supplied; no provider call was made." >&2
    exit 2
  fi
  export "${key_var}=${ATSOLVER_KEY_VALUE}"
  unset ATSOLVER_KEY_VALUE
fi

exec env \
  ATSOLVER_NATIVE_RESOURCE_MODE=formal \
  PYTHONPATH="$ROOT/src" \
  "$PYTHON_BIN" -m agentic_solver.cli.run_final_research_study "$@"
