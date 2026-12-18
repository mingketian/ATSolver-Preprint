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
OUTPUT_ROOT="${3:?output root is required}"
CAMPAIGNS="$OUTPUT_ROOT/campaigns"

if [[ ! -x "$PYTHON_BIN" ]]; then
  printf '%s\n' "Python executable is unavailable: $PYTHON_BIN" >&2
  exit 2
fi

umask 077
mkdir -p "$OUTPUT_ROOT"

"$PYTHON_BIN" -m agentic_solver.cli.preflight_formal_campaign \
  --repo-root "$ROOT" \
  --plan "$PLAN" \
  --population "$POPULATION" \
  --mode formal \
  --allow-missing-live-key \
  --output "$OUTPUT_ROOT/PREFLIGHT.no_key.json"

"$PYTHON_BIN" -m agentic_solver.cli.audit_formal_rag \
  --corpus "$($PYTHON_BIN -c 'import json,os,sys; from pathlib import Path; p=Path(sys.argv[1]); d=json.load(open(p)); c=Path(d["retrieval_corpus_path"]); print(c if c.is_absolute() else (p.parent/c).resolve())' "$PLAN")" \
  --population "$POPULATION" \
  --plan "$PLAN" \
  --output "$OUTPUT_ROOT/RAG_ARTIFACT_AUDIT.json"

if [[ -e "$CAMPAIGNS" && "${FORMAL_RAG_SAFE_RESUME:-0}" != "1" ]]; then
  printf '%s\n' "Campaign directory exists; set FORMAL_RAG_SAFE_RESUME=1 only after hash verification." >&2
  exit 2
fi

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

ARGS=(--plan "$PLAN" --output-dir "$CAMPAIGNS" --allow-live-api)
if [[ "${FORMAL_RAG_SAFE_RESUME:-0}" == "1" ]]; then
  ARGS+=(--resume)
fi
exec env \
  ATSOLVER_NATIVE_RESOURCE_MODE=formal \
  PYTHONPATH="$ROOT/src" \
  "$PYTHON_BIN" -m agentic_solver.cli.run_formal_campaign "${ARGS[@]}"
