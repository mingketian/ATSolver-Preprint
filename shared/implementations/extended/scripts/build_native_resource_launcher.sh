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

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
code_root="$(cd -- "${script_dir}/.." && pwd -P)"
source_dir="${code_root}/native/resource_launcher"

if [[ -n "${AUTOPCG_CMAKE:-}" ]]; then
  cmake_bin="${AUTOPCG_CMAKE}"
elif [[ -x "${code_root}/.autohpc/tools/cmake/cmake/data/bin/cmake" ]]; then
  cmake_bin="${code_root}/.autohpc/tools/cmake/cmake/data/bin/cmake"
elif command -v cmake >/dev/null; then
  cmake_bin="$(command -v cmake)"
else
  echo "missing required command: cmake" >&2
  echo "install CMake >= 3.20, or point AUTOPCG_CMAKE at one" >&2
  exit 2
fi

recipe="$({ autopcg_sha256 \
  "${source_dir}/main.c" \
  "${source_dir}/CMakeLists.txt" \
  "${BASH_SOURCE[0]}"; } | autopcg_sha256 | cut -d' ' -f1)"
build_dir="${AUTOPCG_RESOURCE_LAUNCHER_BUILD_DIR:-${code_root}/.native-deps/build/resource-launcher-${recipe}}"
install_dir="${AUTOPCG_RESOURCE_LAUNCHER_INSTALL_DIR:-${code_root}/.native-deps/install/resource-launcher-${recipe}}"

"${cmake_bin}" \
  -S "${source_dir}" \
  -B "${build_dir}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="${install_dir}"
"${cmake_bin}" --build "${build_dir}" --parallel "${AUTOPCG_BUILD_JOBS:-4}"
"${cmake_bin}" --install "${build_dir}"

launcher="${install_dir}/bin/autopcg-native-resource-launcher"
test -x "${launcher}"
"${launcher}" --identity-json
autopcg_sha256 "${launcher}"
# Expose the content-addressed build through one stable repository-local path.
# The formal scope wrapper uses this link; the worker still hashes the resolved
# executable for every receipt, so changing the binary cannot bypass binding.
stable_dir="${code_root}/.native-deps/install/autopcg/bin"
mkdir -p "${stable_dir}"
ln -sfn "${launcher}" "${stable_dir}/autopcg-native-resource-launcher"
printf '%s\n' "${launcher}"
