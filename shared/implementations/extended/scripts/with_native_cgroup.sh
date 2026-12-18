#!/usr/bin/env bash
# Run one research command in a fresh delegated cgroup-v2 scope. This is the
# formal RAM-accounting entry point inherited from the advisor runner.
set -euo pipefail

atsolver_code_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
launcher_default="$atsolver_code_root/.native-deps/install/autopcg/bin/autopcg-native-resource-launcher"

if [[ "$#" -eq 0 ]]; then
  printf '%s\n' "usage: bash scripts/with_native_cgroup.sh COMMAND [ARGS...]" >&2
  exit 2
fi

# A scheduler wrapper may already have supplied and validated an external
# Slurm scope. Do not nest that root-managed scope inside a user systemd unit.
if [[ -n "${ATSOLVER_NATIVE_CGROUP_PARENT:-}" && \
      -n "${ATSOLVER_NATIVE_RESOURCE_LAUNCHER:-}" ]]; then
  export ATSOLVER_NATIVE_RESOURCE_MODE=formal
  exec "$@"
fi

if [[ "$(uname -s)" != "Linux" ]]; then
  printf '%s\n' "formal ATSolver execution requires Linux with cgroup v2" >&2
  exit 2
fi
if ! command -v systemd-run >/dev/null 2>&1; then
  printf '%s\n' "systemd-run is required to create a delegated user scope" >&2
  exit 2
fi
if [[ ! -x "$launcher_default" ]]; then
  printf '%s\n' "resource launcher is unavailable; run 'make native-build' first" >&2
  exit 2
fi

if [[ "${1:-}" != "--inside-scope" ]]; then
  export ATSOLVER_LAUNCH_SCOPE="atsolver-research-${BASHPID}"
  exec systemd-run --user --scope --quiet --collect \
    --unit="$ATSOLVER_LAUNCH_SCOPE" --property=Delegate=yes \
    bash "$atsolver_code_root/scripts/with_native_cgroup.sh" --inside-scope "$@"
fi

shift
atsolver_relative_cgroup="$(awk -F: '$1 == "0" && $2 == "" {print $3}' /proc/self/cgroup)"
atsolver_scope="/sys/fs/cgroup${atsolver_relative_cgroup}"
if [[ -z "${ATSOLVER_LAUNCH_SCOPE:-}" || \
      "${atsolver_scope##*/}" != "${ATSOLVER_LAUNCH_SCOPE}.scope" ]]; then
  printf '%s\n' "not in the freshly delegated ATSolver scope" >&2
  exit 2
fi
if [[ ! -w "$atsolver_scope/cgroup.subtree_control" ]]; then
  printf '%s\n' "delegated scope does not permit cgroup controller setup" >&2
  exit 2
fi

# The worker groups require an empty parent. Move only this controller shell to
# a leaf before enabling memory and pids for its future child scopes.
mkdir "$atsolver_scope/controller"
printf '%s\n' "$$" > "$atsolver_scope/controller/cgroup.procs"
printf '%s\n' "+memory +pids" > "$atsolver_scope/cgroup.subtree_control"

export ATSOLVER_NATIVE_CGROUP_SCOPE_MODE=delegated
export ATSOLVER_NATIVE_CGROUP_PARENT="$atsolver_scope"
export ATSOLVER_NATIVE_RESOURCE_LAUNCHER="$launcher_default"
export ATSOLVER_NATIVE_RESOURCE_MODE=formal
exec "$@"
