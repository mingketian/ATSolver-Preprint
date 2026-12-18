#!/usr/bin/env bash
#SBATCH --partition=dsci-gpu
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00
#SBATCH --output=atsolver_full_%A_%a.out
#SBATCH --error=atsolver_full_%A_%a.err
#SBATCH --no-requeue

set -euo pipefail
umask 077
export PATH=/usr/local/bin:/usr/bin:/bin

project="${ATSOLVER_PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
python_bin="${ATSOLVER_PYTHON_BIN:-$project/.venv/bin/python}"
launcher="${ATSOLVER_NATIVE_RESOURCE_LAUNCHER:?ATSOLVER_NATIVE_RESOURCE_LAUNCHER is required}"
manifest="${ATSOLVER_SHARD_MANIFEST:?ATSOLVER_SHARD_MANIFEST is required}"
result_root="${ATSOLVER_SHARD_RESULT_ROOT:?ATSOLVER_SHARD_RESULT_ROOT is required}"

if [[ "$manifest" != /* || "$result_root" != /* ]]; then
  printf 'manifest and result root must be absolute paths\n' >&2
  exit 2
fi
if [[ ! -d "$project" || ! -x "$python_bin" || ! -f "$manifest" || ! -x "$launcher" ]]; then
  printf 'project, Python, manifest, or hash-bound resource launcher is unavailable\n' >&2
  exit 2
fi

cd "$project"
export PYTHONPATH="$project/src"
expected_memory="$("$python_bin" -c \
  'import json,sys; print(int(json.load(open(sys.argv[1]))["memory_limit_bytes"]))' \
  "$manifest")"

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
  printf 'no finite Slurm memory.max ancestor\n' >&2
  exit 3
fi
if [[ "$(<"$cgroup_scope/memory.max")" != "$expected_memory" ]]; then
  printf 'Slurm memory.max does not equal the shard manifest contract\n' >&2
  exit 4
fi

export ATSOLVER_NATIVE_RESOURCE_MODE=formal
export ATSOLVER_NATIVE_CGROUP_SCOPE_MODE=slurm_external
export ATSOLVER_NATIVE_CGROUP_PARENT="$cgroup_scope"
export ATSOLVER_NATIVE_RESOURCE_LAUNCHER="$launcher"

printf 'slurm_job_id=%s array_job_id=%s task_id=%s host=%s started_utc=%s\n' \
  "$SLURM_JOB_ID" "${SLURM_ARRAY_JOB_ID:-}" "${SLURM_ARRAY_TASK_ID:-}" \
  "$(hostname)" "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
printf 'manifest=%s resource_scope=%s memory_max=%s\n' \
  "$manifest" "$cgroup_scope" "$(<"$cgroup_scope/memory.max")"

"$python_bin" scripts/run_slurm_development_shard.py \
  --manifest "$manifest" \
  --output-root "$result_root"

printf 'finished_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
