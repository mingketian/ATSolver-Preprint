#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "${repo_root}"

superlu_url=https://github.com/xiaoyeli/superlu.git
superlu_commit=9c2665629b1fcc003726c87118dd1ccb895d94f8
superlu_source="${AUTOPCG_SUPERLU_SERIAL_DEPS_ROOT:-${repo_root}/.native-deps}/src/superlu-v7.0.0"
if [[ ! -d "${superlu_source}/.git" ]]; then
  mkdir -p "$(dirname "${superlu_source}")"
  git clone --quiet "${superlu_url}" "${superlu_source}"
fi
git -C "${superlu_source}" fetch --quiet origin "${superlu_commit}" 2>/dev/null || git -C "${superlu_source}" fetch --quiet origin
git -C "${superlu_source}" checkout --quiet --detach "${superlu_commit}"

if [[ "$(uname -s)" == "Linux" ]]; then
  scripts/native/build_launcher.sh
fi
scripts/native/build_hypre.sh
scripts/native/build_superlu.sh
if [[ "${1:-}" == "--with-mfem" ]]; then
  scripts/native/build_mfem.sh
fi
