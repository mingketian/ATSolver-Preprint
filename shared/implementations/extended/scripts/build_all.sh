#!/usr/bin/env bash
set -euo pipefail

# Build the solver drivers this package runs single-threaded, in dependency
# order. Each build script verifies its pinned upstream commit, builds from a
# clean snapshot, and writes a build receipt next to the executable.
#
# Two components are deliberately not built by default:
#
#   * the native resource launcher is Linux-only (it needs cgroup v2) and is
#     required only by `--resource-mode formal`;
#   * SuperLU_MT is the one driver that needs OpenMP, and the single-thread
#     study excludes it.  Set AUTOPCG_ENABLE_SUPERLU_MT=1 to build it anyway,
#     which needs an OpenMP-capable compiler (Apple clang is not one).

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "${repo_root}"

if [[ "$(uname -s)" == "Linux" ]]; then
  echo "== resource launcher (Linux, formal resource mode) =="
  scripts/build_native_resource_launcher.sh
else
  echo "== resource launcher: skipped, Linux-only =="
  echo "   '--resource-mode formal' is unavailable; use '--resource-mode development'."
fi

echo "== HYPRE session driver =="
scripts/build_hypre_native_backend.sh

echo "== serial SuperLU session driver =="
scripts/build_superlu_serial_session_backend.sh

if [[ "${AUTOPCG_ENABLE_SUPERLU_MT:-0}" == "1" ]]; then
  echo "== SuperLU_MT session driver (opt-in, needs OpenMP) =="
  scripts/build_superlu_mt_session_backend.sh
else
  echo "== SuperLU_MT session driver: skipped =="
  echo "   The single-thread configuration excludes it. Set AUTOPCG_ENABLE_SUPERLU_MT=1 to build it."
fi

echo
echo "Executables:"
find "${repo_root}/.native-deps/install/autopcg/bin" \
     "${repo_root}/.hypre-native-deps/install/autopcg/bin" \
     -maxdepth 1 -type f -perm -u+x 2>/dev/null | sort
