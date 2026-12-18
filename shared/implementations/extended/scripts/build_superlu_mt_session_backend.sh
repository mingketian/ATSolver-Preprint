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

# Build only the opt-in persistent SuperLU_MT session helper.  The pinned
# SuperLU_MT installation is reused when present; otherwise the existing v1
# build recipe is invoked to create that dependency first.

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
deps_root=${AUTOPCG_SUPERLU_MT_DEPS_ROOT:-"${repo_root}/.native-deps"}
jobs=${AUTOPCG_BUILD_JOBS:-4}
superlu_commit=c6dfbd441ae7f9b82927e8903a39d79788a3131a
superlu_source="${deps_root}/src/superlu-mt-v4.0.0"
superlu_install="${deps_root}/install/superlu-mt-v4.0.0"
wrapper_source="${repo_root}/native/superlu_mt_session/main.c"
wrapper_cmake="${repo_root}/native/superlu_mt_session/CMakeLists.txt"
install_prefix="${deps_root}/install/autopcg"
executable="${install_prefix}/bin/autopcg-superlu-mt-session"
receipt="${executable}.receipt.json"

resolve_command() {
  local override=$1
  local name=$2
  local fallback=$3
  if [[ -n "${override}" ]]; then
    [[ -x "${override}" ]] || {
      echo "configured ${name} is not executable: ${override}" >&2
      exit 2
    }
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

case "${jobs}" in
  ''|*[!0-9]*) echo "AUTOPCG_BUILD_JOBS must be a positive integer" >&2; exit 2 ;;
esac
[[ "${jobs}" -ge 1 ]] || {
  echo "AUTOPCG_BUILD_JOBS must be a positive integer" >&2
  exit 2
}

cmake_bin=$(resolve_command "${AUTOPCG_CMAKE:-}" cmake \
  "${repo_root}/.autohpc/tools/cmake/cmake/data/bin/cmake")
cc_bin=$(resolve_command "${AUTOPCG_CC:-}" cc /usr/bin/cc)
python_bin=$(resolve_command "${AUTOPCG_PYTHON:-}" python3 \
  "${repo_root}/.venv/bin/python")

# Revalidate and rebuild the dependency from the clean pinned checkout on each
# formal session build.  Existing CMake objects may accelerate unchanged work,
# but the installed archives are regenerated/relinked by the pinned recipe
# before their bytes are bound into the receipt.
AUTOPCG_SUPERLU_MT_DEPS_ROOT="${deps_root}" \
  AUTOPCG_BUILD_JOBS="${jobs}" \
  AUTOPCG_CMAKE="${cmake_bin}" \
  AUTOPCG_CC="${cc_bin}" \
  "${repo_root}/scripts/build_superlu_mt_backend.sh"

[[ -d "${superlu_source}/.git" ]] || {
  echo "pinned SuperLU_MT source checkout is unavailable" >&2
  exit 2
}
[[ $(git -C "${superlu_source}" rev-parse HEAD) == "${superlu_commit}" ]] || {
  echo "SuperLU_MT source commit verification failed" >&2
  exit 2
}
[[ -z $(git -C "${superlu_source}" status --porcelain=v1) ]] || {
  echo "refusing to use a modified SuperLU_MT source checkout" >&2
  exit 2
}

source_sha=$(autopcg_sha256 "${wrapper_source}" | awk '{print $1}')
cmake_sha=$(autopcg_sha256 "${wrapper_cmake}" | awk '{print $1}')
script_sha=$(autopcg_sha256 "${BASH_SOURCE[0]}" | awk '{print $1}')
compiler_resolved=$(readlink -f "${cc_bin}")
cmake_resolved=$(readlink -f "${cmake_bin}")
# Query the same resolved executable paths that the receipt writer records.
# GCC includes argv[0] in its version banner, so querying the /usr/bin/cc
# symlink here but the resolved gcc binary during verification would create a
# false recipe mismatch even though both names execute the same bytes.
compiler_sha=$("${compiler_resolved}" --version | autopcg_sha256 | awk '{print $1}')
cmake_version_sha=$("${cmake_resolved}" --version | autopcg_sha256 | awk '{print $1}')
compiler_binary_sha=$(autopcg_sha256 "${compiler_resolved}" | awk '{print $1}')
cmake_binary_sha=$(autopcg_sha256 "${cmake_resolved}" | awk '{print $1}')
superlu_library_sha=$(autopcg_sha256 \
  "${superlu_install}/lib/libsuperlu_mt_OPENMP.a" | awk '{print $1}')
cblas_library_sha=$(autopcg_sha256 \
  "${superlu_install}/lib/libautopcg_superlu_mt_cblas.a" | awk '{print $1}')
public_header_sha=$(autopcg_sha256 \
  "${superlu_install}/include/superlu_mt/slu_mt_ddefs.h" | awk '{print $1}')
recipe_manifest=$(mktemp "${deps_root}/build/.superlu-session-recipe.XXXXXX")
cleanup() {
  rm -f -- "${recipe_manifest}"
}
trap cleanup EXIT
printf '%s\n' \
  "source_sha256=${source_sha}" \
  "cmake_sha256=${cmake_sha}" \
  "script_sha256=${script_sha}" \
  "superlu_mt_commit=${superlu_commit}" \
  "compiler_version_sha256=${compiler_sha}" \
  "cmake_version_sha256=${cmake_version_sha}" \
  "compiler_binary_sha256=${compiler_binary_sha}" \
  "cmake_binary_sha256=${cmake_binary_sha}" \
  "superlu_library_sha256=${superlu_library_sha}" \
  "cblas_library_sha256=${cblas_library_sha}" \
  "public_header_sha256=${public_header_sha}" \
  "build_type=Release" \
  "index_width_bits=32" \
  "threading_backend=openmp" \
  "blas_backend=bundled-c-no-vendor-blas" >"${recipe_manifest}"
recipe_sha=$(autopcg_sha256 "${recipe_manifest}" | awk '{print $1}')

# A recipe change gets a different build tree.  This prevents object files or
# cached compiler options from a previous wrapper revision from being reused
# under a new provenance receipt.
wrapper_build="${deps_root}/build/autopcg-superlu-mt-session-${recipe_sha}"
"${cmake_bin}" -S "${repo_root}/native/superlu_mt_session" \
  -B "${wrapper_build}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER="${cc_bin}" \
  -DSUPERLU_MT_ROOT="${superlu_install}" \
  -DAUTOPCG_SESSION_SOURCE_SHA256="${source_sha}" \
  -DAUTOPCG_SESSION_RECIPE_SHA256="${recipe_sha}" \
  -DCMAKE_INSTALL_PREFIX="${install_prefix}"
"${cmake_bin}" --build "${wrapper_build}" --parallel "${jobs}"
"${cmake_bin}" --install "${wrapper_build}"

executable_sha=$(autopcg_sha256 "${executable}" | awk '{print $1}')
"${python_bin}" "${repo_root}/scripts/write_superlu_mt_session_build_receipt.py" \
  --executable "${executable}" \
  --source "${repo_root}/native/superlu_mt_session/main.c" \
  --source "${repo_root}/native/superlu_mt_session/CMakeLists.txt" \
  --source "${repo_root}/src/agentic_linear_solver/superlu_mt_session_backend.py" \
  --source "${repo_root}/src/agentic_linear_solver/exec_descriptor.py" \
  --source "${repo_root}/scripts/build_superlu_mt_backend.sh" \
  --source "${repo_root}/scripts/write_superlu_mt_session_build_receipt.py" \
  --build-script "${repo_root}/scripts/build_superlu_mt_session_backend.sh" \
  --cmake "${cmake_bin}" \
  --compiler "${cc_bin}" \
  --superlu-source "${superlu_source}" \
  --superlu-archive "${superlu_install}/lib/libsuperlu_mt_OPENMP.a" \
  --cblas-archive "${superlu_install}/lib/libautopcg_superlu_mt_cblas.a" \
  --superlu-header "${superlu_install}/include/superlu_mt/slu_mt_ddefs.h" \
  --build-recipe-sha256 "${recipe_sha}" \
  --output "${receipt}"

echo "built ${executable}"
echo "receipt ${receipt}"
echo "executable_sha256 ${executable_sha}"
autopcg_sha256 "${receipt}"
