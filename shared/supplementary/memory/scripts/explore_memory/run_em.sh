#!/bin/bash
# Explore-memory launcher (2026-11-14). Usage: CPU=2 run_em.sh <driver subcommand> [args...]
# cgroup v2 via the student's wrapper, single-thread BLAS/OpenMP, one pinned CPU. Provider keys are removed for every
# subcommand except "search"; for "search" the key is read from KEY_FILE (ours: the user's .env) if set.
set -u
: "${ATSOLVER_STUDENT_ROOT:?set ATSOLVER_STUDENT_ROOT to the run_ATSolver directory of the working copy}"
cd "$ATSOLVER_STUDENT_ROOT"
export ATSOLVER_SCOPE_PROPERTIES='MemoryMax=48G MemorySwapMax=0'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
CPU=${CPU:-2}
unset ANTHROPIC_API_KEY OPENAI_API_KEY GEMINI_API_KEY
if [ "$1" = "search" ] && [ -n "${KEY_FILE:-}" ]; then
  export ANTHROPIC_API_KEY="$(sed -n 's/^ANTHROPIC_API_KEY=//p' "$KEY_FILE" | head -1 | tr -d "\"' ")"
fi
taskset -c $CPU bash scripts/with_native_cgroup.sh .venv/bin/python experiments/explore_memory/explore_memory.py "$@"
rc=$?
echo "EXIT $1 rc=$rc $(date -Is)"
exit $rc
