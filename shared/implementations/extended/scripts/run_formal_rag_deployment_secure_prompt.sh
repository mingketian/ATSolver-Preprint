#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1

PYTHON_BIN="${PYTHON_BIN:-$ROOT/.venv/bin/python}"
PLAN="${1:?frozen RQ4 plan is required}"
POPULATION="${2:?frozen population manifest is required}"
WORKLOAD_ID="${3:?workload id is required}"
OUTPUT_ROOT="${4:?new output root is required}"

if [[ ! -x "$PYTHON_BIN" ]]; then
  printf '%s\n' "Python executable is unavailable: $PYTHON_BIN" >&2
  exit 2
fi

umask 077
if [[ -e "$OUTPUT_ROOT" && -n "$(find "$OUTPUT_ROOT" -mindepth 1 -maxdepth 1 -print -quit 2>/dev/null)" ]]; then
  printf '%s\n' "Deployment output directory must be empty." >&2
  exit 2
fi
mkdir -p "$OUTPUT_ROOT"

CORPUS_PATH="$($PYTHON_BIN -c 'import json,sys; from pathlib import Path; p=Path(sys.argv[1]); d=json.load(open(p)); c=Path(d["retrieval_corpus_path"]); print(c if c.is_absolute() else (p.parent/c).resolve())' "$PLAN")"
"$PYTHON_BIN" -m agentic_solver.cli.preflight_formal_campaign \
  --repo-root "$ROOT" \
  --plan "$PLAN" \
  --population "$POPULATION" \
  --mode formal \
  --allow-missing-live-key \
  --output "$OUTPUT_ROOT/PREFLIGHT.no_key.json"

"$PYTHON_BIN" -m agentic_solver.cli.audit_formal_rag \
  --corpus "$CORPUS_PATH" \
  --population "$POPULATION" \
  --plan "$PLAN" \
  --output "$OUTPUT_ROOT/RAG_ARTIFACT_AUDIT.pre_key.json"

printf '%s' "MiniMax API key (hidden, process-only): " >&2
IFS= read -r -s MINIMAX_API_KEY_VALUE
printf '\n' >&2
if [[ -z "$MINIMAX_API_KEY_VALUE" ]]; then
  printf '%s\n' "No key supplied; no provider call was made." >&2
  exit 2
fi
export MINIMAX_API_KEY="$MINIMAX_API_KEY_VALUE"
unset MINIMAX_API_KEY_VALUE
trap 'unset MINIMAX_API_KEY MINIMAX_IO_API_KEY' EXIT

"$PYTHON_BIN" -m agentic_solver.cli.preflight_formal_campaign \
  --repo-root "$ROOT" \
  --plan "$PLAN" \
  --population "$POPULATION" \
  --mode formal \
  --output "$OUTPUT_ROOT/PREFLIGHT.execution.json"

env ATSOLVER_NATIVE_RESOURCE_MODE=formal "$PYTHON_BIN" \
  -m agentic_solver.cli.run_formal_rag_deployment \
  --plan "$PLAN" \
  --population "$POPULATION" \
  --workload-id "$WORKLOAD_ID" \
  --output-dir "$OUTPUT_ROOT/deployment" \
  --allow-live-api
