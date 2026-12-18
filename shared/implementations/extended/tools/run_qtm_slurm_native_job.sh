#!/usr/bin/env bash
set -euo pipefail

if [[ "$#" -lt 2 ]]; then
  printf 'usage: %s <expected-memory-bytes> <command> [args...]\n' "$0" >&2
  exit 2
fi

expected_memory="$1"
shift
case "$expected_memory" in
  ''|*[!0-9]*)
    printf 'expected memory must be a positive integer number of bytes\n' >&2
    exit 2
    ;;
esac
if [[ "$expected_memory" -le 0 ]]; then
  printf 'expected memory must be positive\n' >&2
  exit 2
fi

project="${ATSOLVER_QTM_PROJECT:?ATSOLVER_QTM_PROJECT is required}"
if [[ "$project" != /* || ! -d "$project" ]]; then
  printf 'ATSOLVER_QTM_PROJECT must be an existing absolute directory\n' >&2
  exit 2
fi

launcher="${ATSOLVER_NATIVE_RESOURCE_LAUNCHER:-$project/.native-deps/install/resource-launcher-e91d8b5ace8c019b392beb821795caf01097e04f0baeb42f5cd86da9d54372d5/bin/autopcg-native-resource-launcher}"
if [[ "$launcher" != /* || ! -x "$launcher" ]]; then
  printf 'hash-bound native resource launcher is unavailable: %s\n' "$launcher" >&2
  exit 2
fi

cgroup_relative="$(awk -F: '$1 == "0" && $2 == "" {print $3}' /proc/self/cgroup)"
cgroup_candidate="/sys/fs/cgroup${cgroup_relative}"
cgroup_scope=""
while [[ "$cgroup_candidate" != "/sys/fs/cgroup" ]]; do
  if [[ -r "$cgroup_candidate/memory.max" ]]; then
    memory_max="$(<"$cgroup_candidate/memory.max")"
    if [[ "$memory_max" != "max" ]]; then
      cgroup_scope="$cgroup_candidate"
      break
    fi
  fi
  cgroup_candidate="${cgroup_candidate%/*}"
done
if [[ -z "$cgroup_scope" ]]; then
  printf 'no finite Slurm cgroup-v2 memory scope was found\n' >&2
  exit 3
fi
if [[ "$(<"$cgroup_scope/memory.max")" != "$expected_memory" ]]; then
  printf 'Slurm memory.max does not exactly match the workload contract\n' >&2
  exit 4
fi

export ATSOLVER_NATIVE_RESOURCE_MODE=formal
export ATSOLVER_NATIVE_CGROUP_SCOPE_MODE=slurm_external
export ATSOLVER_NATIVE_CGROUP_PARENT="$cgroup_scope"
export ATSOLVER_NATIVE_RESOURCE_LAUNCHER="$launcher"
export PYTHONPATH="$project/src"

cd "$project"
printf 'slurm_job_id=%s host=%s memory_max=%s started_utc=%s\n' \
  "${SLURM_JOB_ID:-not-slurm}" "$(hostname)" \
  "$(<"$cgroup_scope/memory.max")" "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
"$@"
printf 'finished_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
