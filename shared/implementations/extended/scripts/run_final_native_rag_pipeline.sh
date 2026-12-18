#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

usage() {
  cat >&2 <<'EOF'
usage:
  run_final_native_rag_pipeline.sh corpus <frozen-corpus-plan> <population> <output-root>
  run_final_native_rag_pipeline.sh finalize <corpus-campaign-root> <population> <rq4-query-base> <output-root>
  run_final_native_rag_pipeline.sh rq4 <frozen-rq4-plan> <population> <output-root>

The stages are intentionally separate. The corpus must be built from real
verifier-accepted runs, audited, reviewed, and sealed before formal RQ4 runs.
EOF
  exit 2
}

[[ "$#" -ge 1 ]] || usage
STAGE="$1"
shift

case "$STAGE" in
  corpus)
    [[ "$#" -eq 3 ]] || usage
    exec "$ROOT/scripts/run_final_native_rag_corpus_secure_prompt.sh" "$@"
    ;;
  finalize)
    [[ "$#" -eq 4 ]] || usage
    exec "$ROOT/scripts/finalize_native_rag_artifacts.sh" "$@"
    ;;
  rq4)
    [[ "$#" -eq 3 ]] || usage
    exec "$ROOT/scripts/run_formal_rag_rq4_secure_prompt.sh" "$@"
    ;;
  *)
    usage
    ;;
esac
