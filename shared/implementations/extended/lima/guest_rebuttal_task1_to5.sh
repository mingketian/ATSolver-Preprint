#!/usr/bin/env bash
# Invoked exclusively by the dedicated host wrapper; never runs an old study.
set -euo pipefail
code_root=/opt/atsolver
source_root=/mnt/atsolver-src
[[ "$(uname -s)" == Linux ]] || { echo 'Run this inside the Lima guest' >&2; exit 2; }
mountpoint -q /results || { echo '/results is not mounted; refusing guest-only results' >&2; exit 2; }
mountpoint -q "$source_root" || { echo 'Source checkout is not mounted' >&2; exit 2; }
command_name=${1:-}
shift || true

if [[ "$command_name" == bootstrap ]]; then
  [[ $# -eq 0 ]] || exit 2
  [[ -w "$code_root" ]] || { echo 'Guest provisioning is incomplete' >&2; exit 2; }
  # Only the managed code tree is replaced. Excluded caches/outputs are protected
  # by rsync's filter; /results is outside this tree and is never a delete target.
  rsync -a --delete --filter="merge $source_root/lima/rsync-filter.txt" "$source_root/" "$code_root/"
  cd "$code_root"
  for artifact in data/rebuttal_evidence/mfem-4.8.tar.gz data/rebuttal_evidence/mfem-4.8.tar.gz.sha256; do
    [[ -f "$artifact" ]] || { printf 'Required frozen MFEM input package is missing: %s\n' "$artifact" >&2; exit 2; }
  done
  mkdir -p /results/bootstrap
  # Keep the installer outside the study venv: uv may recreate .venv when
  # selecting Python 3.12, and it does not seed pip into that environment.
  installer=.native-deps/rebuttal-bootstrap
  if [[ ! -x "$installer/bin/python" ]]; then python3 -m venv "$installer"; fi
  "$installer/bin/python" -m pip install 'uv==0.8.22'
  # Use the checked-in lock, including the real SMAC extra.
  "$installer/bin/uv" sync --frozen --extra dev --extra smac --python 3.12
  jobs=$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 2)
  AUTOPCG_BUILD_JOBS="$jobs" make native-build
  report_name=$(date -u +%Y%m%dT%H%M%SZ)-$$
  # Exact MFEM input bytes are shipped and independently hash-checked. Loading
  # these matrices needs no assembler executable or local MFEM rebuild.
  .venv/bin/python scripts/prepare_rebuttal_data.py --fetch \
    --report "/results/bootstrap/data_${report_name}.json"
  make compile
  AGENTIC_SOLVER_ALLOW_LIVE_API=0 .venv/bin/python -m pytest -q tests/test_rebuttal*.py \
    --junitxml="/results/bootstrap/tests_${report_name}.xml"
  printf '\nBootstrap passed. No API call or formal experiment was run.\n'
  exit 0
fi

cd "$code_root"
[[ -x .venv/bin/python ]] || { echo 'Run bootstrap first' >&2; exit 2; }
exec .venv/bin/python scripts/rebuttal_delivery.py "$command_name" "$@"
