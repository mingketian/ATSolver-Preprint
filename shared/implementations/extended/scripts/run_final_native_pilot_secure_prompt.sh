#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ -n "${PYTHON_BIN:-}" ]]; then
  :
elif [[ -x "$ROOT/.venv/bin/python" ]]; then
  PYTHON_BIN="$ROOT/.venv/bin/python"
else
  PYTHON_BIN="$(command -v python3 || true)"
fi
if [[ -z "$PYTHON_BIN" || ! -x "$PYTHON_BIN" ]]; then
  printf '%s\n' "Python executable is unavailable: ${PYTHON_BIN:-unset}" >&2
  exit 2
fi

if [[ "$#" -ne 3 ]]; then
  printf '%s\n' "usage: $0 <pilot-plan> <population-manifest> <new-output-dir>" >&2
  exit 2
fi

PLAN="$1"
POPULATION="$2"
OUTPUT_DIR="$3"
PREFLIGHT_NO_KEY="${OUTPUT_DIR}.PREFLIGHT.no_key.json"
PREFLIGHT_EXECUTION="${OUTPUT_DIR}.PREFLIGHT.execution.json"
trap 'unset MINIMAX_API_KEY MINIMAX_IO_API_KEY' EXIT

if [[ -e "$OUTPUT_DIR" ]]; then
  printf '%s\n' "pilot output already exists; use a new directory" >&2
  exit 2
fi

env PYTHONPATH="$ROOT/src" "$PYTHON_BIN" \
  -m agentic_solver.cli.preflight_formal_campaign \
  --repo-root "$ROOT" \
  --plan "$PLAN" \
  --population "$POPULATION" \
  --mode pilot \
  --allow-missing-live-key \
  --output "$PREFLIGHT_NO_KEY"

if [[ -z "${MINIMAX_API_KEY:-}${MINIMAX_IO_API_KEY:-}" ]]; then
  read -r -s -p "MiniMax API key (input hidden): " MINIMAX_API_KEY
  printf '\n'
  export MINIMAX_API_KEY
fi

if [[ -z "${MINIMAX_API_KEY:-}${MINIMAX_IO_API_KEY:-}" ]]; then
  printf '%s\n' "MiniMax key was not provided; no provider call was made." >&2
  exit 2
fi

env PYTHONPATH="$ROOT/src" "$PYTHON_BIN" \
  -m agentic_solver.cli.preflight_formal_campaign \
  --repo-root "$ROOT" \
  --plan "$PLAN" \
  --population "$POPULATION" \
  --mode pilot \
  --output "$PREFLIGHT_EXECUTION"

env PYTHONPATH="$ROOT/src" \
  "$PYTHON_BIN" -m agentic_solver.cli.run_formal_campaign \
  --plan "$PLAN" \
  --output-dir "$OUTPUT_DIR" \
  --allow-development-draft \
  --allow-live-api

unset MINIMAX_API_KEY MINIMAX_IO_API_KEY

env PYTHONPATH="$ROOT/src" "$PYTHON_BIN" \
  -m agentic_solver.cli.aggregate_formal_campaign \
  --input-dir "$OUTPUT_DIR" \
  --output-dir "$OUTPUT_DIR/aggregate" \
  --population-manifest "$POPULATION" \
  --campaign-plan "$PLAN" \
  --allow-development-artifacts

env PYTHONPATH="$ROOT/src" "$PYTHON_BIN" \
  -m agentic_solver.cli.postflight_final_native_campaign \
  --repo-root "$ROOT" \
  --plan "$PLAN" \
  --campaigns "$OUTPUT_DIR" \
  --aggregate "$OUTPUT_DIR/aggregate" \
  --output "$OUTPUT_DIR/POSTFLIGHT_AUDIT.json"
