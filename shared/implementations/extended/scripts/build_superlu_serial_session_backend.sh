#!/usr/bin/env bash
set -euo pipefail

# macOS ships shasum instead of GNU coreutils' sha256sum.
autopcg_sha256() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$@"
  else
    shasum -a 256 "$@"
  fi
}

# Build a content-bound persistent worker against official serial SuperLU 7.0.0.
# The pinned checkout is never configured in place because upstream CMake writes
# a generated header into its source tree.  Every invocation builds the
# dependency from a fresh git-archive snapshot and installs static libraries.

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
deps_root=${AUTOPCG_SUPERLU_SERIAL_DEPS_ROOT:-"${repo_root}/.native-deps"}
jobs=${AUTOPCG_BUILD_JOBS:-4}
superlu_commit=9c2665629b1fcc003726c87118dd1ccb895d94f8
superlu_source="${deps_root}/src/superlu-v7.0.0"
superlu_install="${deps_root}/install/superlu-v7.0.0"
wrapper_source="${repo_root}/native/superlu_serial_session/main.c"
wrapper_cmake="${repo_root}/native/superlu_serial_session/CMakeLists.txt"
install_prefix="${deps_root}/install/autopcg"
executable="${install_prefix}/bin/autopcg-superlu-serial-session"
receipt="${executable}.receipt.json"

resolve_command() {
  local override=$1 name=$2 fallback=$3
  if [[ -n "${override}" ]]; then
    [[ -x "${override}" ]] || { echo "configured ${name} is not executable: ${override}" >&2; exit 2; }
    printf '%s\n' "${override}"
  elif command -v "${name}" >/dev/null; then
    command -v "${name}"
  elif [[ -x "${fallback}" ]]; then
    printf '%s\n' "${fallback}"
  else
    echo "missing required command: ${name}" >&2
    exit 2
  fi
}

case "${jobs}" in ''|*[!0-9]*) echo "AUTOPCG_BUILD_JOBS must be a positive integer" >&2; exit 2 ;; esac
[[ "${jobs}" -ge 1 ]] || { echo "AUTOPCG_BUILD_JOBS must be positive" >&2; exit 2; }

cmake_bin=$(resolve_command "${AUTOPCG_CMAKE:-}" cmake "${repo_root}/.autohpc/tools/cmake/cmake/data/bin/cmake")
cc_bin=$(resolve_command "${AUTOPCG_CC:-}" cc /usr/bin/cc)
python_bin=$(resolve_command "${AUTOPCG_PYTHON:-}" python3 "${repo_root}/.venv/bin/python")

[[ -d "${superlu_source}/.git" ]] || { echo "pinned serial SuperLU checkout is unavailable" >&2; exit 2; }
[[ $(git -C "${superlu_source}" rev-parse HEAD) == "${superlu_commit}" ]] || { echo "serial SuperLU commit mismatch" >&2; exit 2; }
[[ -z $(git -C "${superlu_source}" status --porcelain=v1) ]] || { echo "refusing modified serial SuperLU checkout" >&2; exit 2; }

mkdir -p "${deps_root}/build" "${deps_root}/install"
temporary_root=$(mktemp -d "${deps_root}/build/.superlu-serial-v7.XXXXXX")
recipe_manifest=$(mktemp "${deps_root}/build/.superlu-serial-session-recipe.XXXXXX")
cleanup() {
  rm -f -- "${recipe_manifest}"
  rm -rf -- "${temporary_root}"
}
trap cleanup EXIT

snapshot_source="${temporary_root}/source"
dependency_build="${temporary_root}/build"
mkdir -p "${snapshot_source}"
git -C "${superlu_source}" archive --format=tar "${superlu_commit}" | tar -xf - -C "${snapshot_source}"

"${cmake_bin}" -S "${snapshot_source}" -B "${dependency_build}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER="${cc_bin}" \
  -DCMAKE_C_FLAGS_RELEASE="-O3 -DNDEBUG -ffile-prefix-map=${temporary_root}=/autopcg/superlu-v7.0.0" \
  -DCMAKE_INSTALL_PREFIX="${superlu_install}" \
  -DBUILD_SHARED_LIBS=OFF \
  -Denable_internal_blaslib=ON \
  -DTPL_ENABLE_INTERNAL_BLASLIB=ON \
  -Denable_single=OFF \
  -Denable_double=ON \
  -Denable_complex=OFF \
  -Denable_complex16=OFF \
  -Denable_examples=OFF \
  -Denable_tests=OFF \
  -Denable_fortran=OFF \
  -DXSDK_INDEX_SIZE=32
"${cmake_bin}" --build "${dependency_build}" --parallel "${jobs}"
"${cmake_bin}" --install "${dependency_build}"

superlu_archive="${superlu_install}/lib/libsuperlu.a"
cblas_archive="${superlu_install}/lib/libblas.a"
public_header="${superlu_install}/include/slu_ddefs.h"
for dependency in "${superlu_archive}" "${cblas_archive}" "${public_header}"; do
  [[ -f "${dependency}" ]] || { echo "missing installed serial SuperLU artifact: ${dependency}" >&2; exit 2; }
done

source_sha=$(autopcg_sha256 "${wrapper_source}" | awk '{print $1}')
cmake_sha=$(autopcg_sha256 "${wrapper_cmake}" | awk '{print $1}')
script_sha=$(autopcg_sha256 "${BASH_SOURCE[0]}" | awk '{print $1}')
compiler_resolved=$(readlink -f "${cc_bin}")
cmake_resolved=$(readlink -f "${cmake_bin}")
compiler_version_sha=$("${compiler_resolved}" --version | autopcg_sha256 | awk '{print $1}')
cmake_version_sha=$("${cmake_resolved}" --version | autopcg_sha256 | awk '{print $1}')
compiler_binary_sha=$(autopcg_sha256 "${compiler_resolved}" | awk '{print $1}')
cmake_binary_sha=$(autopcg_sha256 "${cmake_resolved}" | awk '{print $1}')
superlu_library_sha=$(autopcg_sha256 "${superlu_archive}" | awk '{print $1}')
cblas_library_sha=$(autopcg_sha256 "${cblas_archive}" | awk '{print $1}')
public_header_sha=$(autopcg_sha256 "${public_header}" | awk '{print $1}')

printf '%s\n' \
  "source_sha256=${source_sha}" \
  "cmake_sha256=${cmake_sha}" \
  "script_sha256=${script_sha}" \
  "superlu_serial_commit=${superlu_commit}" \
  "compiler_version_sha256=${compiler_version_sha}" \
  "cmake_version_sha256=${cmake_version_sha}" \
  "compiler_binary_sha256=${compiler_binary_sha}" \
  "cmake_binary_sha256=${cmake_binary_sha}" \
  "superlu_library_sha256=${superlu_library_sha}" \
  "cblas_library_sha256=${cblas_library_sha}" \
  "public_header_sha256=${public_header_sha}" \
  "build_type=Release" \
  "index_width_bits=32" \
  "threading_backend=none" \
  "blas_backend=bundled-c-no-vendor-blas" >"${recipe_manifest}"
recipe_sha=$(autopcg_sha256 "${recipe_manifest}" | awk '{print $1}')

wrapper_build="${deps_root}/build/autopcg-superlu-serial-session-${recipe_sha}"
"${cmake_bin}" -S "${repo_root}/native/superlu_serial_session" -B "${wrapper_build}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER="${cc_bin}" \
  -DSUPERLU_SERIAL_ROOT="${superlu_install}" \
  -DAUTOPCG_SESSION_SOURCE_SHA256="${source_sha}" \
  -DAUTOPCG_SESSION_RECIPE_SHA256="${recipe_sha}" \
  -DCMAKE_INSTALL_PREFIX="${install_prefix}"
"${cmake_bin}" --build "${wrapper_build}" --parallel "${jobs}"
"${cmake_bin}" --install "${wrapper_build}"

"${python_bin}" "${repo_root}/scripts/write_superlu_serial_session_build_receipt.py" \
  --executable "${executable}" \
  --source "${wrapper_source}" \
  --source "${wrapper_cmake}" \
  --source "${repo_root}/src/agentic_linear_solver/superlu_serial_session_backend.py" \
  --source "${repo_root}/src/agentic_linear_solver/exec_descriptor.py" \
  --source "${repo_root}/scripts/build_superlu_serial_session_backend.sh" \
  --source "${repo_root}/scripts/write_superlu_serial_session_build_receipt.py" \
  --build-script "${repo_root}/scripts/build_superlu_serial_session_backend.sh" \
  --cmake "${cmake_bin}" \
  --compiler "${cc_bin}" \
  --superlu-source "${superlu_source}" \
  --superlu-archive "${superlu_archive}" \
  --cblas-archive "${cblas_archive}" \
  --superlu-header "${public_header}" \
  --build-recipe-sha256 "${recipe_sha}" \
  --output "${receipt}"

echo "built ${executable}"
echo "receipt ${receipt}"
autopcg_sha256 "${executable}" "${receipt}"
