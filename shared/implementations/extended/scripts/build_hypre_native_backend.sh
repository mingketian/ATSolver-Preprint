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

# Builds the direct backend in an isolated dependency tree.  It does not modify
# the existing HypreDrive build or executable.
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
deps_root=${AUTOPCG_HYPRE_NATIVE_DEPS_ROOT:-"${repo_root}/.hypre-native-deps"}
jobs=${AUTOPCG_BUILD_JOBS:-4}
hypre_tag=v3.1.0
hypre_commit=9dc9e18aed6a945a95f966e57daacfb1c269f6ec

resolve_command() {
  local override=$1
  local name=$2
  local fallback=$3
  if [[ -n "${override}" ]]; then
    [[ -x "${override}" ]] || { echo "configured ${name} is not executable" >&2; exit 2; }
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

cmake_bin=$(resolve_command "${AUTOPCG_CMAKE:-}" cmake \
  "${repo_root}/.autohpc/tools/cmake/cmake/data/bin/cmake")
cc_bin=$(resolve_command "${AUTOPCG_CC:-}" cc "")
cxx_bin=$(resolve_command "${AUTOPCG_CXX:-}" c++ "")
python_bin=$(resolve_command "${AUTOPCG_PYTHON:-}" python3 \
  "${repo_root}/.venv/bin/python")

mkdir -p "${deps_root}/src" "${deps_root}/build" "${deps_root}/install"
if [[ ! -d "${deps_root}/src/hypre/.git" ]]; then
  git clone --filter=blob:none --no-checkout \
    https://github.com/hypre-space/hypre.git "${deps_root}/src/hypre"
fi
git -C "${deps_root}/src/hypre" fetch --depth 1 origin "refs/tags/${hypre_tag}"
git -C "${deps_root}/src/hypre" checkout --detach "${hypre_commit}"
[[ $(git -C "${deps_root}/src/hypre" rev-parse HEAD) == "${hypre_commit}" ]] || {
  echo "HYPRE commit verification failed" >&2
  exit 2
}
[[ -z $(git -C "${deps_root}/src/hypre" status --porcelain=v1) ]] || {
  echo "refusing to build a modified HYPRE source tree" >&2
  exit 2
}

"${cmake_bin}" -S "${deps_root}/src/hypre/src" -B "${deps_root}/build/hypre" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER="${cc_bin}" \
  -DBUILD_SHARED_LIBS=OFF \
  -DHYPRE_ENABLE_MPI=OFF \
  -DHYPRE_ENABLE_OPENMP=OFF \
  -DHYPRE_ENABLE_HYPRE_BLAS=ON \
  -DHYPRE_ENABLE_HYPRE_LAPACK=ON \
  -DHYPRE_ENABLE_BIGINT=OFF \
  -DHYPRE_ENABLE_MIXEDINT=OFF \
  -DHYPRE_ENABLE_SINGLE=OFF \
  -DHYPRE_ENABLE_LONG_DOUBLE=OFF \
  -DHYPRE_ENABLE_MIXED_PRECISION=OFF \
  -DHYPRE_ENABLE_COMPLEX=OFF \
  -DHYPRE_ENABLE_HOST_MEMORY=ON \
  -DHYPRE_ENABLE_CUDA=OFF \
  -DHYPRE_ENABLE_HIP=OFF \
  -DHYPRE_ENABLE_SYCL=OFF \
  -DHYPRE_BUILD_TESTS=OFF \
  -DHYPRE_BUILD_EXAMPLES=OFF \
  -DCMAKE_INSTALL_PREFIX="${deps_root}/install/hypre"
"${cmake_bin}" --build "${deps_root}/build/hypre" --parallel "${jobs}"
"${cmake_bin}" --install "${deps_root}/build/hypre"

"${cmake_bin}" -S "${repo_root}/native/hypre_native_solver" \
  -B "${deps_root}/build/autopcg-hypre-native-solver" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER="${cc_bin}" \
  -DCMAKE_CXX_COMPILER="${cxx_bin}" \
  -DCMAKE_PREFIX_PATH="${deps_root}/install/hypre" \
  -DHYPRE_DIR="${deps_root}/install/hypre/lib/cmake/HYPRE" \
  -DAUTOPCG_HYPRE_COMMIT="${hypre_commit}" \
  -DCMAKE_INSTALL_PREFIX="${deps_root}/install/autopcg"
hypre_cmake_dir=$(sed -n 's/^HYPRE_DIR:[^=]*=//p' \
  "${deps_root}/build/autopcg-hypre-native-solver/CMakeCache.txt")
[[ "${hypre_cmake_dir}" == "${deps_root}/install/hypre/lib/cmake/HYPRE" ]] || {
  echo "wrapper CMake resolved an unexpected HYPRE_DIR: ${hypre_cmake_dir}" >&2
  exit 2
}
"${cmake_bin}" --build "${deps_root}/build/autopcg-hypre-native-solver" --parallel "${jobs}"
"${cmake_bin}" --install "${deps_root}/build/autopcg-hypre-native-solver"

executable="${deps_root}/install/autopcg/bin/autopcg-hypre-native-solver"
OMP_NUM_THREADS=1 OMP_DYNAMIC=FALSE OMP_THREAD_LIMIT=1 \
  "${executable}" --identity-json
autopcg_sha256 "${executable}"

hypre_archive="${deps_root}/install/hypre/lib/libHYPRE.a"
if [[ ! -f "${hypre_archive}" ]]; then
  hypre_archive="${deps_root}/install/hypre/lib64/libHYPRE.a"
fi
receipt="${executable}.receipt.json"
"${python_bin}" "${repo_root}/scripts/write_hypre_native_build_receipt.py" \
  --executable "${executable}" \
  --source "${repo_root}/native/hypre_native_solver/main.cpp" \
  --source "${repo_root}/native/hypre_native_solver/sha256.hpp" \
  --source "${repo_root}/native/hypre_native_solver/CMakeLists.txt" \
  --source "${repo_root}/src/agentic_linear_solver/hypre_native_backend.py" \
  --source "${repo_root}/src/agentic_linear_solver/hypre_native_session_backend.py" \
  --source "${repo_root}/src/agentic_linear_solver/exec_descriptor.py" \
  --source "${repo_root}/scripts/write_hypre_native_build_receipt.py" \
  --build-script "${repo_root}/scripts/build_hypre_native_backend.sh" \
  --cmake "${cmake_bin}" \
  --compiler "${cxx_bin}" \
  --hypre-archive "${hypre_archive}" \
  --hypre-header "${deps_root}/install/hypre/include/HYPRE_parcsr_ls.h" \
  --output "${receipt}"
autopcg_sha256 "${receipt}"
