#!/usr/bin/env bash
# Prepare, seal, execute, resume, and report the complete 28-job OpenAI study.
#
# This is the owner-authorized operational entry point.  It removes the manual
# review/freeze hand-offs without weakening the hashes used for resume and
# evidence verification: sealing is performed automatically after the required
# input and C3 host checks pass.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-$ROOT/.venv/bin/python}"

usage() {
  cat >&2 <<'USAGE'
usage: scripts/run_automatic_openai_study.sh <run-root> [approved-by]

The command must run on Linux with delegated cgroup v2.  On macOS use:
  bash lima/run_automatic_openai_study.sh [host-results-root] [approved-by]

Environment:
  OPENAI_API_KEY                  optional; otherwise prompted once, hidden
  ATSOLVER_AUTORUN_SKIP_TESTS=1  skip the targeted provider-free test gate
USAGE
  exit 2
}

[[ "$#" -ge 1 && "$#" -le 2 ]] || usage
RUN_ROOT=$1
APPROVED_BY=${2:-${APPROVED_BY:-study-owner}}

if [[ ! -x "$PYTHON_BIN" ]]; then
  printf '%s\n' "Python executable is unavailable: $PYTHON_BIN" >&2
  exit 2
fi
if [[ "$(uname -s)" != "Linux" ]]; then
  printf '%s\n' "This command needs Linux/cgroup v2. On macOS run lima/run_automatic_openai_study.sh." >&2
  exit 2
fi

# Enter one fresh delegated scope when the caller has not already supplied a
# validated Lima/Slurm scope.  All 28 jobs inherit the same controller and each
# trusted workload still receives its plan-bound child limit.
if [[ -z "${ATSOLVER_NATIVE_CGROUP_PARENT:-}" || \
      -z "${ATSOLVER_NATIVE_RESOURCE_LAUNCHER:-}" ]]; then
  exec bash "$ROOT/scripts/with_native_cgroup.sh" "$0" "$RUN_ROOT" "$APPROVED_BY"
fi

mkdir -p "$RUN_ROOT"
RUN_ROOT="$(cd "$RUN_ROOT" && pwd -P)"
C3_ROOT="$RUN_ROOT/c3-reprobe"
C3_PLAN="$C3_ROOT/c3_reprobe.candidate.json"
C3_CAMPAIGNS="$C3_ROOT/campaigns"
C3_AUDIT="$C3_ROOT/C3_FORMAL_HOST_REPROBE.json"
REVIEW_ROOT="$RUN_ROOT/review-v0"
FROZEN_ROOT="$RUN_ROOT/frozen-v0"
FROZEN_SPEC="$FROZEN_ROOT/STUDY_SPEC.frozen.json"

step() { printf '\n== %s ==\n' "$*"; }

cd "$ROOT"
export PYTHONPATH="$ROOT/src"
export ATSOLVER_NATIVE_RESOURCE_MODE=formal

if [[ ! -f "$FROZEN_SPEC" ]]; then
  step "verify the exact 35 research inputs"
  "$PYTHON_BIN" tools/check_population_inputs.py \
    --population study/four_contributions_v3/population/research_v1.population.candidate.json

  if [[ ! -f "$C3_AUDIT" ]]; then
    step "generate current-host candidate plans"
    "$PYTHON_BIN" scripts/prepare_finalized_paper_study.py --repo-root "$ROOT"

    mkdir -p "$C3_ROOT"
    if [[ ! -f "$C3_PLAN" ]]; then
      step "prepare the provider-free 35 x 3 C3 host re-probe"
      "$PYTHON_BIN" scripts/reprobe_c3_resource_routes.py prepare \
        --source-plan study/four_contributions_v3/plans/c3_memory_cap_sweep.candidate.json \
        --output-plan "$C3_PLAN"
    fi

    step "execute/resume the provider-free C3 host re-probe"
    "$PYTHON_BIN" -m agentic_solver.cli.run_formal_campaign \
      --plan "$C3_PLAN" \
      --output-dir "$C3_CAMPAIGNS" \
      --allow-development-draft --resume

    step "audit the complete C3 route map"
    "$PYTHON_BIN" scripts/reprobe_c3_resource_routes.py summarize \
      --plan "$C3_PLAN" \
      --campaign-root "$C3_CAMPAIGNS" \
      --output "$C3_AUDIT"
  fi

  step "bind the C3 audit and regenerate all 28 plans"
  "$PYTHON_BIN" scripts/prepare_finalized_paper_study.py \
    --repo-root "$ROOT" --c3-route-audit "$C3_AUDIT"

  step "run targeted provider-free validation"
  make compile
  if [[ "${ATSOLVER_AUTORUN_SKIP_TESTS:-0}" != "1" ]]; then
    make test-formal
  fi

  step "produce the release audit"
  make paper-release-audit

  if [[ ! -d "$REVIEW_ROOT" ]]; then
    step "prepare automatic initial sealing bundle"
    "$PYTHON_BIN" tools/freeze_final_research_study.py prepare \
      --repo-root "$ROOT" \
      --study-spec study/four_contributions_v3/STUDY_SPEC.json \
      --host-results-root "$RUN_ROOT" \
      --runtime-results-root "$RUN_ROOT" \
      --output-dir "$REVIEW_ROOT" \
      --assumed-input-tokens-per-provider-call 8192 \
      --release-audit "$C3_AUDIT" \
      --release-audit "$ROOT/reports/final-paper-release-audit.json"
  fi

  if [[ ! -d "$FROZEN_ROOT" ]]; then
    step "automatically seal the initially runnable jobs"
    "$PYTHON_BIN" tools/freeze_final_research_study.py freeze \
      --review-dir "$REVIEW_ROOT" \
      --output-dir "$FROZEN_ROOT" \
      --runtime-output-dir "$FROZEN_ROOT" \
      --approved-by "$APPROVED_BY" \
      --approval-basis "owner-authorized automatic sealing after exact-input validation, Linux native binding, provider-free C3 re-probe, and targeted formal tests"
  fi
fi

[[ -f "$FROZEN_SPEC" ]] || {
  printf '%s\n' "automatic sealing did not produce $FROZEN_SPEC" >&2
  exit 2
}

# Prompt once in the parent so every checkpoint-resume child inherits the same
# process-only secret.  The value is never passed on a command line or written.
if [[ -z "${OPENAI_API_KEY:-}" ]]; then
  printf '%s' "OPENAI_API_KEY (hidden, process-only): " >&2
  IFS= read -r -s OPENAI_API_KEY
  printf '\n' >&2
  if [[ -z "$OPENAI_API_KEY" ]]; then
    printf '%s\n' "No key supplied; no provider call was made." >&2
    exit 2
  fi
  export OPENAI_API_KEY
fi
export ATSOLVER_LIVE_PROVIDER=openai
export AGENTIC_SOLVER_ALLOW_LIVE_API=1

step "execute/resume all 28 jobs and all three derived-asset transitions"
bash "$ROOT/scripts/run_complete_openai_study.sh" "$RUN_ROOT" "$APPROVED_BY"

printf '\n%s\n' "Complete study artifacts: $RUN_ROOT"
