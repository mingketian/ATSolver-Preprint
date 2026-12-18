#!/usr/bin/env bash
# Run one formal research command in a Slurm allocation while placing each
# trusted workload worker in its own nested Slurm step.  The outer allocation
# holds the Python campaign controller; the nested step alone receives the
# workload's frozen memory.max contract.
set -euo pipefail

atsolver_code_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
launcher_default="$atsolver_code_root/.native-deps/install/autopcg/bin/autopcg-native-resource-launcher"

if [[ "$#" -eq 0 ]]; then
  printf '%s\n' "usage: bash scripts/with_native_slurm_step.sh COMMAND [ARGS...]" >&2
  exit 2
fi
if [[ "$(uname -s)" != "Linux" || -z "${SLURM_JOB_ID:-}" ]]; then
  printf '%s\n' "Slurm-step formal execution requires a Linux Slurm allocation" >&2
  exit 2
fi
if ! command -v srun >/dev/null 2>&1; then
  printf '%s\n' "srun is required for Slurm-step formal execution" >&2
  exit 2
fi

atsolver_launcher="${ATSOLVER_NATIVE_RESOURCE_LAUNCHER:-$launcher_default}"
if [[ ! -x "$atsolver_launcher" ]]; then
  printf '%s\n' "resource launcher is unavailable; run 'make native-build' first" >&2
  exit 2
fi

: "${ATSOLVER_SLURM_STEP_RECEIPT_ROOT:?ATSOLVER_SLURM_STEP_RECEIPT_ROOT is required}"
if [[ "$ATSOLVER_SLURM_STEP_RECEIPT_ROOT" != /* ]]; then
  printf '%s\n' "Slurm-step receipt root must be absolute" >&2
  exit 2
fi
mkdir -p "$ATSOLVER_SLURM_STEP_RECEIPT_ROOT"
chmod 700 "$ATSOLVER_SLURM_STEP_RECEIPT_ROOT"

atsolver_relative_cgroup="$(awk -F: '$1 == "0" && $2 == "" {print $3}' /proc/self/cgroup)"
atsolver_candidate="/sys/fs/cgroup${atsolver_relative_cgroup}"
atsolver_outer_scope=""
while [[ "$atsolver_candidate" != "/sys/fs/cgroup" ]]; do
  if [[ -r "$atsolver_candidate/memory.max" ]]; then
    atsolver_memory_max="$(<"$atsolver_candidate/memory.max")"
    if [[ "$atsolver_memory_max" != "max" ]]; then
      atsolver_outer_scope="$atsolver_candidate"
      break
    fi
  fi
  atsolver_candidate="${atsolver_candidate%/*}"
done
if [[ -z "$atsolver_outer_scope" || "$atsolver_outer_scope" != *"job_${SLURM_JOB_ID}"* ]]; then
  printf '%s\n' "cannot locate the current finite Slurm cgroup-v2 allocation" >&2
  exit 2
fi

export ATSOLVER_NATIVE_RESOURCE_MODE=formal
export ATSOLVER_NATIVE_CGROUP_SCOPE_MODE=slurm_step_external
export ATSOLVER_NATIVE_CGROUP_PARENT="$atsolver_outer_scope"
export ATSOLVER_NATIVE_RESOURCE_LAUNCHER="$atsolver_launcher"
export ATSOLVER_SLURM_STEP_SRUN="$(command -v srun)"
exec "$@"
