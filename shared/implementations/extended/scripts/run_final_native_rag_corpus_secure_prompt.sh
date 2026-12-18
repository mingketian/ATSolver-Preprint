#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ "$#" -ne 3 ]]; then
  printf '%s\n' "usage: $0 <frozen-corpus-plan> <population-manifest> <output-root>" >&2
  exit 2
fi

PLAN="$1"
POPULATION="$2"
OUTPUT_ROOT="$3"
CAMPAIGNS="$OUTPUT_ROOT/campaigns"
PYTHON_BIN="${PYTHON_BIN:-$ROOT/.venv/bin/python}"

if [[ ! -x "$PYTHON_BIN" ]]; then
  printf '%s\n' "Python executable is unavailable: $PYTHON_BIN" >&2
  exit 2
fi
if [[ -e "$CAMPAIGNS" && "${FORMAL_CORPUS_SAFE_RESUME:-0}" != "1" ]]; then
  printf '%s\n' "Campaign directory exists; enable safe resume only after hash verification." >&2
  exit 2
fi

umask 077
mkdir -p "$OUTPUT_ROOT"
env PYTHONPATH="$ROOT/src" "$PYTHON_BIN" \
  -m agentic_solver.cli.preflight_formal_campaign \
  --repo-root "$ROOT" \
  --plan "$PLAN" \
  --population "$POPULATION" \
  --mode corpus \
  --allow-missing-live-key \
  --output "$OUTPUT_ROOT/PREFLIGHT.no_key.json"

if [[ -z "${MINIMAX_API_KEY:-}${MINIMAX_IO_API_KEY:-}" ]]; then
  read -r -s -p "MiniMax API key (input hidden): " MINIMAX_API_KEY
  printf '\n'
  export MINIMAX_API_KEY
fi
if [[ -z "${MINIMAX_API_KEY:-}${MINIMAX_IO_API_KEY:-}" ]]; then
  printf '%s\n' "MiniMax key was not provided; no provider call was made." >&2
  exit 2
fi
trap 'unset MINIMAX_API_KEY MINIMAX_IO_API_KEY' EXIT

env PYTHONPATH="$ROOT/src" "$PYTHON_BIN" \
  -m agentic_solver.cli.preflight_formal_campaign \
  --repo-root "$ROOT" \
  --plan "$PLAN" \
  --population "$POPULATION" \
  --mode corpus \
  --output "$OUTPUT_ROOT/PREFLIGHT.execution.json"

ARGS=(--plan "$PLAN" --output-dir "$CAMPAIGNS" --allow-live-api)
if [[ "${FORMAL_CORPUS_SAFE_RESUME:-0}" == "1" ]]; then
  ARGS+=(--resume)
fi
exec env \
  ATSOLVER_NATIVE_RESOURCE_MODE=formal \
  PYTHONPATH="$ROOT/src" \
  "$PYTHON_BIN" -m agentic_solver.cli.run_formal_campaign "${ARGS[@]}"
