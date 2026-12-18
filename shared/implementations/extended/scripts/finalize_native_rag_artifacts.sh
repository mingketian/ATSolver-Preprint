#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$ROOT/.venv/bin/python}"

if [[ "$#" -ne 4 ]]; then
  printf '%s\n' \
    "usage: $0 <corpus-campaign-root> <population-manifest> <rq4-query-base> <output-root>" >&2
  exit 2
fi

CAMPAIGN_ROOT="$1"
POPULATION="$2"
QUERY_BASE="$3"
OUTPUT_ROOT="$4"
CORPUS="$OUTPUT_ROOT/frozen_experience_corpus.json"
MANIFEST="$OUTPUT_ROOT/frozen_experience_corpus.manifest.json"
PROMOTION_LOG="$OUTPUT_ROOT/frozen_experience_corpus.promotion_log.json"
RQ4_PLAN="$OUTPUT_ROOT/rq4_off_vs_compatible.candidate.json"

if [[ ! -x "$PYTHON_BIN" ]]; then
  printf '%s\n' "Python executable is unavailable: $PYTHON_BIN" >&2
  exit 2
fi
if [[ -e "$CORPUS" || -e "$RQ4_PLAN" ]]; then
  printf '%s\n' "RAG output already exists; use a new output root to preserve immutability." >&2
  exit 2
fi

umask 077
mkdir -p "$OUTPUT_ROOT"
export PYTHONPATH="$ROOT/src"

"$PYTHON_BIN" -m agentic_solver.cli.build_formal_frozen_corpus \
  --campaign-root "$CAMPAIGN_ROOT" \
  --population-manifest "$POPULATION" \
  --corpus-id final-native-verifier-backed-corpus \
  --corpus-output "$CORPUS" \
  --manifest-output "$MANIFEST" \
  --promotion-log-output "$PROMOTION_LOG"

"$PYTHON_BIN" -m agentic_solver.cli.audit_formal_rag \
  --corpus "$CORPUS" \
  --population "$POPULATION" \
  --output "$OUTPUT_ROOT/CORPUS_AUDIT.json"

"$PYTHON_BIN" -m agentic_solver.cli.build_formal_rag_plan \
  --base-plan "$QUERY_BASE" \
  --population "$POPULATION" \
  --corpus "$CORPUS" \
  --output "$RQ4_PLAN" \
  --retrieval-limit 4

"$PYTHON_BIN" -m agentic_solver.cli.audit_formal_rag \
  --corpus "$CORPUS" \
  --population "$POPULATION" \
  --plan "$RQ4_PLAN" \
  --output "$OUTPUT_ROOT/RQ4_CANDIDATE_AUDIT.json"

printf '%s\n' "RAG artifacts audited. The RQ4 plan is still draft and must be reviewed and sealed."
