#!/usr/bin/env bash
# Guest-side bootstrap for the Lima formal instance.
#
# Idempotent: sync the read-only host mount into the guest build tree, then
# build and verify there.  This does what docker/Dockerfile.formal used to do
# at image build time, plus the input preparation of the study runbook
# (study/four_contributions_v3/docs/07, section 3).  The host wrapper starts
# it with cwd /mnt/atsolver-src.
set -euo pipefail

source_root=/mnt/atsolver-src
code_root=/opt/atsolver
skip_tests=0
skip_native=0
sync_matrix_cache=0
sync_only=0
source_commit=""
source_state=""

usage() {
  cat >&2 <<'USAGE'
usage: bash lima/guest_bootstrap.sh [--skip-tests] [--skip-native] [--sync-matrix-cache] [--sync-only]

  --skip-tests         do not run the release test suite at the end
  --skip-native        keep the existing native builds (HYPRE, SuperLU, launcher, MFEM)
  --sync-matrix-cache  also copy data/matrices/{advisor,suitesparse} from the host mount
  --sync-only          only rsync the checkout and record the source commit
USAGE
  exit 2
}

for arg in "$@"; do
  case "$arg" in
    --skip-tests) skip_tests=1 ;;
    --skip-native) skip_native=1 ;;
    --sync-matrix-cache) sync_matrix_cache=1 ;;
    --sync-only) sync_only=1 ;;
    --source-commit=*) source_commit=${arg#--source-commit=} ;;
    --source-state=*) source_state=${arg#--source-state=} ;;
    *) usage ;;
  esac
done

fail() {
  printf '%s\n' "$*" >&2
  exit 2
}
step() {
  printf '\n== %s ==\n' "$*"
}

[[ "$(uname -s)" == "Linux" ]] || fail "the bootstrap runs inside the Lima guest"
[[ "$(stat -fc '%T' /sys/fs/cgroup 2>/dev/null || true)" == "cgroup2fs" ]] \
  || fail "cgroup v2 is not mounted at /sys/fs/cgroup"
mountpoint -q "$source_root" || fail "$source_root is not mounted; create the instance with lima/lima_formal.sh create"
mountpoint -q /results || fail "/results is not mounted; create the instance with lima/lima_formal.sh create"
if [[ ! -f "$source_root/pyproject.toml" || ! -d "$source_root/src/agentic_solver" ]]; then
  fail "$source_root does not contain the run_ATSolver checkout"
fi
if [[ ! -d "$code_root" || ! -w "$code_root" ]]; then
  fail "$code_root is missing or not writable; provisioning did not finish (see /var/log/cloud-init-output.log)"
fi
command -v rsync >/dev/null 2>&1 || fail "rsync is missing; provisioning did not finish"

mem_total_bytes=$(( $(awk '/^MemTotal:/ {print $2}' /proc/meminfo) * 1024 ))
if (( mem_total_bytes <= 8589934592 )); then
  printf 'warning: guest MemTotal %s bytes does not exceed the 8 GiB action contract; only smoke plans can run formally\n' \
    "$mem_total_bytes" >&2
fi

step "sync $source_root -> $code_root"
rsync -a --delete --filter="merge $source_root/lima/rsync-filter.txt" "$source_root/" "$code_root/"
if (( sync_matrix_cache )); then
  for cache in data/matrices/advisor data/matrices/suitesparse; do
    if [[ -d "$source_root/$cache" ]]; then
      mkdir -p "$code_root/$cache"
      rsync -a "$source_root/$cache/" "$code_root/$cache/"
      printf 'copied host cache %s\n' "$cache"
    fi
  done
fi
if [[ -z "$source_commit" ]]; then
  source_commit=$(GIT_OPTIONAL_LOCKS=0 git -C "$source_root" rev-parse HEAD 2>/dev/null || printf 'unknown')
  source_state=clean
  if [[ "$source_commit" != unknown ]] \
    && [[ -n "$(GIT_OPTIONAL_LOCKS=0 git -C "$source_root" status --porcelain 2>/dev/null)" ]]; then
    source_state=dirty
  fi
fi
source_state=${source_state:-unknown}
printf '%s %s\n' "$source_commit" "$source_state" > "$code_root/LIMA_SOURCE_COMMIT"
printf 'source commit %s (%s)\n' "$source_commit" "$source_state"
if (( sync_only )); then
  cat <<NOTE

Synced only.  Native receipts, prepared inputs and generated plans may now be
stale: run 'lima/lima_formal.sh bootstrap' (without --sync-only) and then
'lima/lima_formal.sh run -- make prepare-study' before any formal run.
NOTE
  exit 0
fi

cd "$code_root"
# Not nproc: the guest pins OMP_NUM_THREADS=1 for the solvers, and GNU nproc
# honours that variable, which would serialise the native builds.
jobs=$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)

step "python environment"
if [[ ! -x .venv/bin/python ]]; then
  python3 -m venv .venv
fi
.venv/bin/python -m pip install --quiet --upgrade pip
make install

if (( skip_native )); then
  step "native builds kept (--skip-native)"
else
  step "native platform: resource launcher, HYPRE 3.1.0, serial SuperLU 7.0.0"
  AUTOPCG_BUILD_JOBS="$jobs" make native-build
  step "MFEM assembler"
  ATSOLVER_NATIVE_BUILD_JOBS="$jobs" bash scripts/build_mfem_assembly.sh
fi

step "matrix inputs"
# The default registry feeds the runtime; the frozen submission candidate
# registry feeds tests/test_formal_protocol.py.  Both skip valid cached files.
PYTHONPATH=src .venv/bin/python -m agentic_solver.cli.download_matrix_registry --all --allow-network
PYTHONPATH=src .venv/bin/python -m agentic_solver.cli.download_matrix_registry \
  --registry data/metadata/matrix_registry.submission_frozen_candidate.json --all --allow-network
export ATSOLVER_SUITESPARSE_ROOT="$code_root/data/matrices/advisor"
.venv/bin/python scripts/fetch_suitesparse.py \
  --manifest study/four_contributions_v3/population/suitesparse-manifest.csv
export ATSOLVER_SUITESPARSE_ROOT="$code_root/data/matrices/advisor/research-v1"
.venv/bin/python scripts/prepare_advisor_mfem_inputs.py
.venv/bin/python tools/check_population_inputs.py \
  --population study/four_contributions_v3/population/research_v1.population.candidate.json

step "compile"
make compile
test_status=0
test_summary="skipped (--skip-tests)"
if (( skip_tests )); then
  step "release test suite skipped (--skip-tests)"
else
  step "release test suite"
  # The isolated runner stops at the first failing file.  Report the result
  # after the summary instead of dying here, so the environment state is
  # still printed.
  if make test; then
    test_summary="passed"
  else
    test_status=$?
    test_summary="FAILED (exit $test_status), see above"
  fi
fi

launcher="$code_root/.native-deps/install/autopcg/bin/autopcg-native-resource-launcher"
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
cat <<SUMMARY

== bootstrap complete ==
source commit     : $source_commit ($source_state)
guest MemTotal    : $mem_total_bytes bytes (the full study needs more than 8589934592)
resource launcher : $launcher
user manager      : $(systemctl --user is-system-running 2>/dev/null || echo unavailable)
release tests     : $test_summary

Re-sync rule: 'lima/lima_formal.sh sync' overwrites tracked files that were
regenerated in the guest (prepared population inputs, generated plans).  After
any sync, run bootstrap again and then 'lima/lima_formal.sh run -- make prepare-study'.

Next: lima/lima_formal.sh formal --smoke -- bash lima/guest_formal_smoke.sh /results/formal-smoke
SUMMARY
if (( test_status != 0 )); then
  cat <<NOTE >&2

The release test suite did not pass.  On a fresh clone the historical-lineage
files tests/test_paper320_compatibility.py, tests/test_unified_benchmark_plan.py
and tests/test_unified_benchmark_dataset_audit.py need SuiteSparse bytes that no
checked-in registry can download; they fail identically on a clean Linux
checkout of main and do not affect the active study.  If a host has the full
data/matrices/suitesparse cache, re-run bootstrap with --sync-matrix-cache.
Any other failure must be investigated before a formal run.
NOTE
fi
exit "$test_status"
