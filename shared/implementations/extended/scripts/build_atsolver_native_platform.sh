#!/usr/bin/env bash
set -euo pipefail

# Canonical ATSolver study build: pinned single-thread HYPRE plus serial
# SuperLU. The teacher package is retained verbatim, while this wrapper makes
# the study's explicit prohibition on SuperLU_MT impossible to override.

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "${repo_root}"

if [[ "${AUTOPCG_ENABLE_SUPERLU_MT:-0}" != "0" ]]; then
  echo "AUTOPCG_ENABLE_SUPERLU_MT is forbidden by the ATSolver study protocol" >&2
  exit 2
fi

if [[ "$(uname -s)" == "Linux" ]]; then
  scripts/build_native_resource_launcher.sh
else
  echo "resource launcher skipped: formal cgroup-v2 evidence requires Linux"
fi

scripts/build_hypre_native_backend.sh
scripts/build_superlu_serial_session_backend.sh

echo "ATSolver native platform built without MPI, OpenMP, system BLAS, or SuperLU_MT."
