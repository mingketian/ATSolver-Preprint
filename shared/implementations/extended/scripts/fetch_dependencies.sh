#!/usr/bin/env bash
set -euo pipefail

# Clone the three pinned numerical libraries into the layout the build scripts
# expect.  The build scripts refuse to run against any other commit, so this is
# the only supported way to populate them.
#
# HYPRE is also cloned by build_hypre_native_backend.sh on demand; it is listed
# here so one command leaves every dependency ready and the pins are visible in
# one place.

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
native_deps=${AUTOPCG_NATIVE_DEPS_ROOT:-"${repo_root}/.native-deps"}
hypre_deps=${AUTOPCG_HYPRE_NATIVE_DEPS_ROOT:-"${repo_root}/.hypre-native-deps"}

HYPRE_URL=https://github.com/hypre-space/hypre.git
HYPRE_COMMIT=9dc9e18aed6a945a95f966e57daacfb1c269f6ec          # v3.1.0

SUPERLU_MT_URL=https://github.com/xiaoyeli/superlu_mt.git
SUPERLU_MT_COMMIT=c6dfbd441ae7f9b82927e8903a39d79788a3131a      # v4.0.0

SUPERLU_URL=https://github.com/xiaoyeli/superlu.git
SUPERLU_COMMIT=9c2665629b1fcc003726c87118dd1ccb895d94f8         # v7.0.0

fetch() {
  local url=$1 commit=$2 target=$3
  if [[ -d "${target}/.git" ]]; then
    local head
    head=$(git -C "${target}" rev-parse HEAD)
    if [[ "${head}" == "${commit}" ]]; then
      echo "ok       ${target} already at ${commit:0:12}"
      return
    fi
    echo "updating ${target} from ${head:0:12} to ${commit:0:12}"
  else
    echo "cloning  ${url} -> ${target}"
    mkdir -p "$(dirname "${target}")"
    git clone --quiet "${url}" "${target}"
  fi
  git -C "${target}" fetch --quiet origin "${commit}" 2>/dev/null || git -C "${target}" fetch --quiet origin
  git -C "${target}" checkout --quiet --detach "${commit}"
  # The build scripts refuse a dirty checkout because they snapshot the tree.
  git -C "${target}" clean -qxfd
  echo "ok       ${target} at ${commit:0:12}"
}

fetch "${HYPRE_URL}"      "${HYPRE_COMMIT}"      "${hypre_deps}/src/hypre"
fetch "${SUPERLU_MT_URL}" "${SUPERLU_MT_COMMIT}" "${native_deps}/src/superlu-mt-v4.0.0"
fetch "${SUPERLU_URL}"    "${SUPERLU_COMMIT}"    "${native_deps}/src/superlu-v7.0.0"

echo
echo "All pinned sources are ready.  Next: scripts/build_all.sh"
