#!/usr/bin/env bash
set -euo pipefail

# Opt-in native build. The dependency source is pinned and verified before any
# compilation. All products stay below the ignored code/.native-deps tree by
# default; no system package or global installation is modified.

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
deps_root=${AUTOPCG_SUPERLU_MT_DEPS_ROOT:-"${repo_root}/.native-deps"}
jobs=${AUTOPCG_BUILD_JOBS:-4}
superlu_mt_tag=v4.0.0
superlu_mt_commit=c6dfbd441ae7f9b82927e8903a39d79788a3131a

resolve_command() {
  local override=$1
  local command_name=$2
  local repo_fallback=$3
  if [[ -n "${override}" ]]; then
    [[ -x "${override}" ]] || {
      echo "configured ${command_name} is not executable: ${override}" >&2
      exit 2
    }
    printf '%s\n' "${override}"
  elif command -v "${command_name}" >/dev/null; then
    command -v "${command_name}"
  elif [[ -x "${repo_fallback}" ]]; then
    printf '%s\n' "${repo_fallback}"
  else
    echo "missing required command: ${command_name}" >&2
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

command -v git >/dev/null || {
  echo "missing required command: git" >&2
  exit 2
}

cmake_bin=$(resolve_command "${AUTOPCG_CMAKE:-}" cmake \
  "${repo_root}/.autohpc/tools/cmake/cmake/data/bin/cmake")
cc_bin=$(resolve_command "${AUTOPCG_CC:-}" cc /usr/bin/cc)
ar_bin=$(resolve_command "${AUTOPCG_AR:-}" ar /usr/bin/ar)
ranlib_bin=$(resolve_command "${AUTOPCG_RANLIB:-}" ranlib /usr/bin/ranlib)

mkdir -p "${deps_root}/src" "${deps_root}/build" "${deps_root}/install"

source_dir="${deps_root}/src/superlu-mt-${superlu_mt_tag}"
fresh_clone=0
if [[ -e "${source_dir}" && ! -d "${source_dir}/.git" ]]; then
  echo "refusing to replace a non-Git dependency path: ${source_dir}" >&2
  exit 2
fi
if [[ ! -d "${source_dir}/.git" ]]; then
  git clone --filter=blob:none --no-checkout \
    https://github.com/xiaoyeli/superlu_mt.git "${source_dir}"
  fresh_clone=1
fi
if [[ "${fresh_clone}" == 0 ]]; then
  [[ -z $(git -C "${source_dir}" status --porcelain=v1) ]] || {
    echo "refusing to use a modified dependency tree: ${source_dir}" >&2
    exit 2
  }
fi
git -C "${source_dir}" fetch --depth 1 origin "refs/tags/${superlu_mt_tag}"
[[ $(git -C "${source_dir}" rev-parse FETCH_HEAD) == "${superlu_mt_commit}" ]] || {
  echo "SuperLU_MT tag does not resolve to the pinned commit" >&2
  exit 2
}
git -C "${source_dir}" checkout --detach "${superlu_mt_commit}"
[[ $(git -C "${source_dir}" rev-parse HEAD) == "${superlu_mt_commit}" ]] || {
  echo "SuperLU_MT commit verification failed" >&2
  exit 2
}
[[ -z $(git -C "${source_dir}" status --porcelain=v1) ]] || {
  echo "refusing to build a modified SuperLU_MT tree" >&2
  exit 2
}

# v4.0.0's CMake project references CBLAS/ but the release tag does not ship
# CBLAS/CMakeLists.txt. Build the exact double-precision Level-1/2 C sources
# from that pinned tree in an isolated staging directory. SuperLU_MT itself is
# compiled with USE_VENDOR_BLAS undefined, so its bundled sparse/dense kernels
# remain in use and no host BLAS implementation enters the comparison.
cblas_stage=$(mktemp -d "${deps_root}/build/.superlu-mt-cblas.XXXXXX")
cleanup() {
  rm -rf -- "${cblas_stage}"
}
trap cleanup EXIT
cblas_sources=(
  idamax dasum daxpy dcopy ddot dnrm2 drot dscal
  dgemv dsymv dtrsv dger dsyr2
)
cblas_objects=()
for source_name in "${cblas_sources[@]}"; do
  object_path="${cblas_stage}/${source_name}.o"
  "${cc_bin}" -O3 -DNDEBUG -std=c99 -fPIC -DAdd_ \
    -I"${source_dir}/SRC" -I"${source_dir}/CBLAS" \
    -c "${source_dir}/CBLAS/${source_name}.c" -o "${object_path}"
  cblas_objects+=("${object_path}")
done
cblas_archive="${cblas_stage}/libautopcg_superlu_mt_cblas.a"
"${ar_bin}" rcs "${cblas_archive}" "${cblas_objects[@]}"
"${ranlib_bin}" "${cblas_archive}"

superlu_mt_build="${deps_root}/build/superlu-mt-${superlu_mt_tag}"
superlu_mt_install="${deps_root}/install/superlu-mt-${superlu_mt_tag}"
"${cmake_bin}" -S "${source_dir}" -B "${superlu_mt_build}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER="${cc_bin}" \
  -DCMAKE_C_FLAGS="-UUSE_VENDOR_BLAS -DPRNTlevel=0 -DDEBUGlevel=0" \
  -DCMAKE_EXPORT_NO_PACKAGE_REGISTRY=ON \
  -DPLAT=_OPENMP \
  -DBUILD_SHARED_LIBS=OFF \
  -Denable_internal_blaslib=OFF \
  -DTPL_ENABLE_INTERNAL_BLASLIB=OFF \
  -DTPL_BLAS_LIBRARIES="${cblas_archive}" \
  -Denable_single=OFF \
  -Denable_double=ON \
  -Denable_complex=OFF \
  -Denable_complex16=OFF \
  -Denable_matlabmex=OFF \
  -Denable_doc=OFF \
  -Denable_examples=OFF \
  -Denable_fortran=OFF \
  -Denable_tests=OFF \
  -DCMAKE_INSTALL_PREFIX="${superlu_mt_install}"
"${cmake_bin}" --build "${superlu_mt_build}" \
  --target superlu_mt_OPENMP --parallel "${jobs}"
"${cmake_bin}" --install "${superlu_mt_build}"
"${cmake_bin}" -E make_directory "${superlu_mt_install}/lib"
"${cmake_bin}" -E copy_if_different \
  "${cblas_archive}" \
  "${superlu_mt_install}/lib/libautopcg_superlu_mt_cblas.a"
"${cmake_bin}" -E make_directory \
  "${superlu_mt_install}/share/licenses/superlu_mt"
"${cmake_bin}" -E copy_if_different \
  "${source_dir}/License.txt" \
  "${superlu_mt_install}/share/licenses/superlu_mt/License.txt"

wrapper_build="${deps_root}/build/autopcg-superlu-mt-solver"
"${cmake_bin}" -S "${repo_root}/native/superlu_mt_solver" \
  -B "${wrapper_build}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER="${cc_bin}" \
  -DSUPERLU_MT_ROOT="${superlu_mt_install}" \
  -DCMAKE_INSTALL_PREFIX="${deps_root}/install/autopcg"
"${cmake_bin}" --build "${wrapper_build}" --parallel "${jobs}"
"${cmake_bin}" --install "${wrapper_build}"

echo "built ${deps_root}/install/autopcg/bin/autopcg-superlu-mt-solver"
