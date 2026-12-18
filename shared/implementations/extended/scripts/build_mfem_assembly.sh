#!/usr/bin/env bash
set -euo pipefail

# Build only the serial MFEM assembler. No numerical experiment is started.
code_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
deps_root="${code_root}/.native-deps/mfem-4.8"
mfem_source=${ATSOLVER_MFEM_SOURCE:-"${deps_root}/src/mfem"}
cmake_bin=${ATSOLVER_CMAKE:-"${code_root}/.venv/bin/cmake"}
jobs=${ATSOLVER_NATIVE_BUILD_JOBS:-4}
if [[ ! -x "${cmake_bin}" ]]; then cmake_bin=$(command -v cmake || true); fi
if [[ -z "${cmake_bin}" || ! -x "${cmake_bin}" ]]; then
  echo "CMake is unavailable; install the project dev dependencies first" >&2
  exit 2
fi
if [[ ! -f "${mfem_source}/CMakeLists.txt" ]]; then
  if [[ -n "${ATSOLVER_MFEM_SOURCE:-}" ]]; then
    echo "ATSOLVER_MFEM_SOURCE must contain MFEM 4.8 sources" >&2
    exit 2
  fi
  mkdir -p "${deps_root}/src"
  git clone --depth 1 --branch v4.8 https://github.com/mfem/mfem.git "${mfem_source}"
fi
"${cmake_bin}" -S "${code_root}/native/mfem_assembly" -B "${deps_root}/build" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD=17 \
  -DATSOLVER_MFEM_SOURCE="${mfem_source}" \
  -DCMAKE_INSTALL_PREFIX="${deps_root}/install/autopcg"
"${cmake_bin}" --build "${deps_root}/build" --target atsolver-mfem-assemble --parallel "${jobs}"
"${cmake_bin}" --install "${deps_root}/build"
"${deps_root}/install/autopcg/bin/atsolver-mfem-assemble" --version
