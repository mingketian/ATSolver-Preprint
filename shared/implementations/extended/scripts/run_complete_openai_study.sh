#!/usr/bin/env bash
# Run the complete OpenAI formal study without manual checkpoint hand-offs.
#
# Dependent D7 assets remain audited and independently frozen; this wrapper
# performs the prescribed transition as soon as their source job is complete.
# It never changes an arm, population, budget, or frozen artifact in place.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$ROOT/.venv/bin/python}"
RUN_ROOT="${1:?usage: $0 <run-root> [approved-by]}"
APPROVED_BY="${2:-formal-study-owner}"

if [[ ! -x "$PYTHON_BIN" ]]; then
  printf '%s\n' "Python executable is unavailable: $PYTHON_BIN" >&2
  exit 2
fi

SPEC="$RUN_ROOT/frozen-v0/STUDY_SPEC.frozen.json"
RESULT_ROOT="$RUN_ROOT/results"
REPORT_ROOT="$RUN_ROOT/reports"
mkdir -p "$RESULT_ROOT" "$REPORT_ROOT"

run_all() {
  set +e
  bash "$ROOT/scripts/run_final_research_study_secure_prompt.sh" \
    --spec "$SPEC" run-all --output-root "$RESULT_ROOT" \
    --report-dir "$REPORT_ROOT" --resume
  STATUS=$?
  set -e
  return "$STATUS"
}

freeze_successor() {
  local candidate_spec="$1"
  local review_dir="$2"
  local frozen_dir="$3"
  local job_id="$4"
  local basis="$5"
  "$PYTHON_BIN" "$ROOT/tools/freeze_final_research_study.py" prepare \
    --repo-root "$ROOT" --study-spec "$candidate_spec" \
    --host-results-root "$RUN_ROOT" --runtime-results-root "$RUN_ROOT" \
    --output-dir "$review_dir" --include-job "$job_id" \
    --assumed-input-tokens-per-provider-call 8192
  "$PYTHON_BIN" "$ROOT/tools/freeze_final_research_study.py" freeze \
    --review-dir "$review_dir" --output-dir "$frozen_dir" \
    --runtime-output-dir "$frozen_dir" --approved-by "$APPROVED_BY" \
    --approval-basis "$basis"
  SPEC="$frozen_dir/STUDY_SPEC.frozen.json"
}

while true; do
  if run_all; then
    break
  fi
  if [[ "$STATUS" -ne 3 || ! -f "$RESULT_ROOT/STUDY_CHECKPOINT.json" ]]; then
    printf '%s\n' "formal study stopped with status $STATUS; preserving all artifacts" >&2
    exit "$STATUS"
  fi
  NEXT="$($PYTHON_BIN -c 'import json,sys; print(json.load(open(sys.argv[1]))["next_job"])' "$RESULT_ROOT/STUDY_CHECKPOINT.json")"
  case "$NEXT" in
    mechanism_rq2_fixed_parent)
      ASSET_ROOT="$RUN_ROOT/rq2-assets"
      "$PYTHON_BIN" "$ROOT/scripts/prepare_final_rq2_feedback_assets.py" \
        --repo-root "$ROOT" --study-spec "$SPEC" \
        --study-result-root "$RESULT_ROOT" --output-root "$ASSET_ROOT"
      freeze_successor "$ASSET_ROOT/STUDY_SPEC.candidate.json" \
        "$RUN_ROOT/review-rq2" "$RUN_ROOT/frozen-rq2" \
        mechanism_rq2_fixed_parent \
        "audited evaluation-disjoint RQ2 placebo bank and exact OpenAI plan binding"
      ;;
    mechanism_rq3_m_amortization)
      ASSET_ROOT="$RUN_ROOT/rq3-assets"
      mkdir -p "$ASSET_ROOT"
      "$PYTHON_BIN" "$ROOT/scripts/prepare_final_rq3_m_control_assets.py" \
        --repo-root "$ROOT" \
        --source-plan "$(dirname "$SPEC")/jobs/rq3_m_control_calibration/campaign_plan.frozen.json" \
        --source-campaign-root "$RESULT_ROOT/rq3_m_control_calibration/campaigns" \
        --source-population "$(dirname "$SPEC")/jobs/rq3_m_control_calibration/population_manifest.json" \
        --primary-template "$ROOT/study/four_contributions_v3/plans/mechanism_rq3_m_amortization.candidate.json" \
        --output-bundle "$ASSET_ROOT/rq3_m_control_bundle.json" \
        --output-plan "$ASSET_ROOT/rq3_m_amortization.candidate.json" \
        --study-spec "$SPEC" --output-spec "$ASSET_ROOT/STUDY_SPEC.candidate.json" \
        --output-label rq3m-openai
      freeze_successor "$ASSET_ROOT/STUDY_SPEC.candidate.json" \
        "$RUN_ROOT/review-rq3" "$RUN_ROOT/frozen-rq3" \
        mechanism_rq3_m_amortization \
        "audited development-only RQ3-M controls and exact OpenAI plan binding"
      ;;
    c4_retrieval_channels)
      ASSET_ROOT="$RUN_ROOT/c4-assets"
      "$PYTHON_BIN" "$ROOT/scripts/prepare_c4_experience_assets.py" \
        --repo-root "$ROOT" --study-spec "$SPEC" \
        --study-result-root "$RESULT_ROOT" --output-root "$ASSET_ROOT"
      freeze_successor "$ASSET_ROOT/STUDY_SPEC.candidate.json" \
        "$RUN_ROOT/review-c4" "$RUN_ROOT/frozen-c4" \
        c4_retrieval_channels \
        "audited family-disjoint C4 experience corpus and exact OpenAI plan binding"
      ;;
    *)
      printf '%s\n' "unexpected unresolved checkpoint: $NEXT" >&2
      exit 3
      ;;
  esac
done

printf '%s\n' "complete OpenAI study and reports are available under: $RUN_ROOT"
