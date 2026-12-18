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

PLAN=""
POPULATION=""
OUTPUT_DIR=""
while [[ "$#" -gt 0 ]]; do
  case "$1" in
    --plan)
      PLAN="${2:?--plan requires a value}"
      shift 2
      ;;
    --population)
      POPULATION="${2:?--population requires a value}"
      shift 2
      ;;
    --output-dir)
      OUTPUT_DIR="${2:?--output-dir requires a value}"
      shift 2
      ;;
    *)
      printf '%s\n' "unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [[ -z "$PLAN" || -z "$POPULATION" || -z "$OUTPUT_DIR" ]]; then
  printf '%s\n' \
    "usage: $0 --plan <frozen-plan> --population <frozen-population> --output-dir <new-root>/campaigns" >&2
  exit 2
fi
if [[ "$(basename "$OUTPUT_DIR")" != "campaigns" ]]; then
  printf '%s\n' "--output-dir must end in /campaigns" >&2
  exit 2
fi
if [[ -e "$OUTPUT_DIR" ]]; then
  printf '%s\n' "formal campaign output already exists; use a new directory" >&2
  exit 2
fi

RESULT_ROOT="$(dirname "$OUTPUT_DIR")"
PREFLIGHT_NO_KEY="$RESULT_ROOT/PREFLIGHT.no_key.json"
PREFLIGHT="$RESULT_ROOT/PREFLIGHT.execution.json"
AGGREGATE="$RESULT_ROOT/aggregate"
POSTFLIGHT="$RESULT_ROOT/POSTFLIGHT_AUDIT.json"
mkdir -p "$RESULT_ROOT"

env PYTHONPATH="$ROOT/src" "$PYTHON_BIN" \
  -m agentic_solver.cli.preflight_formal_campaign \
  --repo-root "$ROOT" \
  --plan "$PLAN" \
  --population "$POPULATION" \
  --mode formal \
  --allow-missing-live-key \
  --output "$PREFLIGHT_NO_KEY"

REQUIRES_LIVE="$({ PYTHONPATH="$ROOT/src" "$PYTHON_BIN" - "$PLAN" <<'PY'
import argparse
import sys
from pathlib import Path

from agentic_solver.formal_protocol.arm_selection import plan_requires_live_provider
from agentic_solver.formal_protocol.campaign_plan import load_campaign_plan

plan_path = Path(sys.argv[1])
print("1" if plan_requires_live_provider(load_campaign_plan(plan_path, require_frozen=True)) else "0")
PY
} )"

if [[ "$REQUIRES_LIVE" == "1" && -z "${MINIMAX_API_KEY:-}${MINIMAX_IO_API_KEY:-}" ]]; then
  read -r -s -p "MiniMax API key (input hidden): " MINIMAX_API_KEY
  printf '\n'
  export MINIMAX_API_KEY
fi
trap 'unset MINIMAX_API_KEY MINIMAX_IO_API_KEY' EXIT

if [[ "$REQUIRES_LIVE" == "1" && -z "${MINIMAX_API_KEY:-}${MINIMAX_IO_API_KEY:-}" ]]; then
  printf '%s\n' "MiniMax key was not provided; no provider call was made." >&2
  exit 2
fi

env PYTHONPATH="$ROOT/src" "$PYTHON_BIN" \
  -m agentic_solver.cli.preflight_formal_campaign \
  --repo-root "$ROOT" \
  --plan "$PLAN" \
  --population "$POPULATION" \
  --mode formal \
  --output "$PREFLIGHT"

RUN_ARGS=(--plan "$PLAN" --output-dir "$OUTPUT_DIR")
if [[ "$REQUIRES_LIVE" == "1" ]]; then
  RUN_ARGS+=(--allow-live-api)
fi
env PYTHONPATH="$ROOT/src" "$PYTHON_BIN" \
  "$ROOT/scripts/run_final_core_system.py" "${RUN_ARGS[@]}"

unset MINIMAX_API_KEY MINIMAX_IO_API_KEY

env PYTHONPATH="$ROOT/src" "$PYTHON_BIN" \
  -m agentic_solver.cli.aggregate_formal_campaign \
  --input-dir "$OUTPUT_DIR" \
  --output-dir "$AGGREGATE" \
  --population-manifest "$POPULATION" \
  --campaign-plan "$PLAN"

env PYTHONPATH="$ROOT/src" "$PYTHON_BIN" \
  -m agentic_solver.cli.postflight_final_native_campaign \
  --repo-root "$ROOT" \
  --plan "$PLAN" \
  --campaigns "$OUTPUT_DIR" \
  --aggregate "$AGGREGATE" \
  --output "$POSTFLIGHT"
