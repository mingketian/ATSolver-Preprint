#!/usr/bin/env bash
set -euo pipefail
umask 077

if [[ "$#" -ne 3 ]]; then
  printf 'usage: %s <run-root> <project-root> <initial-afterok-job-ids>\n' "$0" >&2
  exit 2
fi

run="$1"
project="$2"
initial_dependency="$3"
if [[ "$run" != /* || "$project" != /* ]]; then
  printf 'run and project roots must be absolute\n' >&2
  exit 2
fi
if [[ -z "${MINIMAX_API_KEY:-}${MINIMAX_IO_API_KEY:-}" ]]; then
  printf 'MiniMax key is not present in the submitter environment\n' >&2
  exit 2
fi
case "$initial_dependency" in
  *[!0-9:]*)
    printf 'initial dependency must be colon-separated Slurm job ids\n' >&2
    exit 2
    ;;
esac

governance="$run/governance_tools"
wrapper="$governance/run_qtm_slurm_native_job.sh"
runner="$governance/run_slurm_formal_shard.py"
launcher="$project/.native-deps/install/resource-launcher-e91d3d2e9e9e94ee722f4e83774c00ef5bcfa2e24683323c7459a03e3d037615/bin/autopcg-native-resource-launcher"
python="$project/.venv/bin/python"
result_root="$run/formal_results/raw"
log_root="$run/logs/formal"
record="$run/formal_results/FORMAL_PIPELINE_JOB_IDS.tsv"
if [[ -e "$record" ]]; then
  printf 'refusing to replace existing pipeline record: %s\n' "$record" >&2
  exit 2
fi
for path in "$wrapper" "$runner" "$launcher" "$python"; do
  if [[ ! -x "$path" && "$path" != "$runner" ]]; then
    printf 'required executable is unavailable: %s\n' "$path" >&2
    exit 2
  fi
  if [[ "$path" == "$runner" && ! -f "$path" ]]; then
    printf 'formal runner is unavailable: %s\n' "$path" >&2
    exit 2
  fi
done
mkdir -p "$result_root" "$log_root"

submit_tier() {
  local system="$1"
  local label="$2"
  local mib="$3"
  local bytes="$4"
  local indices="$5"
  local dependency="$6"
  local manifest="$run/formal_shards/manifest_memory_${mib}MiB.json"
  if [[ ! -f "$manifest" ]]; then
    printf 'tier manifest is unavailable: %s\n' "$manifest" >&2
    return 2
  fi
  sbatch --parsable \
    --partition=dsci-gpu \
    --cpus-per-task=4 \
    --mem="${mib}M" \
    --time=12:00:00 \
    --no-requeue \
    --dependency="afterok:${dependency}" \
    --job-name="ats_${label}_${mib}" \
    --output="$log_root/${label}_${mib}_%A_%a.out" \
    --error="$log_root/${label}_${mib}_%A_%a.err" \
    --array="${indices}%2" \
    --export=ALL,ATSOLVER_QTM_PROJECT="$project",ATSOLVER_NATIVE_RESOURCE_LAUNCHER="$launcher" \
    --wrap="$wrapper $bytes $python $runner --manifest $manifest --output-root $result_root"
}

submit_system() {
  local system="$1"
  local label="$2"
  local range512="$3"
  local range1024="$4"
  local range4096="$5"
  local range8192="$6"
  local dependency="$7"
  local ids=()
  ids+=("$(submit_tier "$system" "$label" 512 536870912 "$range512" "$dependency")")
  ids+=("$(submit_tier "$system" "$label" 1024 1073741824 "$range1024" "$dependency")")
  ids+=("$(submit_tier "$system" "$label" 4096 4294967296 "$range4096" "$dependency")")
  ids+=("$(submit_tier "$system" "$label" 8192 8589934592 "$range8192" "$dependency")")
  printf '%s\n' "${ids[@]}"
}

tmp_record="${record}.tmp.$$"
trap 'rm -f "$tmp_record"' EXIT
printf 'submission_script_sha256\t%s\n' "$(sha256sum "$0" | awk '{print $1}')" > "$tmp_record"
printf 'initial_afterok\t%s\n' "$initial_dependency" >> "$tmp_record"

mapfile -t expert_one < <(
  submit_system expert_guided_one_shot expert1 9-11 108-143 69-91 6-7 "$initial_dependency"
)
expert_one_dependency="$(IFS=:; printf '%s' "${expert_one[*]}")"
printf 'expert_guided_one_shot\t%s\n' "$expert_one_dependency" >> "$tmp_record"

mapfile -t direct_best < <(
  submit_system direct_best_of_n directbon 6-8 72-107 46-68 4-5 "$expert_one_dependency"
)
direct_best_dependency="$(IFS=:; printf '%s' "${direct_best[*]}")"
printf 'direct_best_of_n\t%s\n' "$direct_best_dependency" >> "$tmp_record"

mapfile -t expert_best < <(
  submit_system expert_guided_best_of_n expertbon 12-14 144-179 92-114 8-9 "$direct_best_dependency"
)
expert_best_dependency="$(IFS=:; printf '%s' "${expert_best[*]}")"
printf 'expert_guided_best_of_n\t%s\n' "$expert_best_dependency" >> "$tmp_record"

mapfile -t atsolver < <(
  submit_system atsolver atsolver 15-17 180-215 115-137 10-11 "$expert_best_dependency"
)
atsolver_dependency="$(IFS=:; printf '%s' "${atsolver[*]}")"
printf 'atsolver\t%s\n' "$atsolver_dependency" >> "$tmp_record"

mapfile -t seeded < <(
  submit_system best_of_n_seeded_atsolver seeded 18-20 216-251 138-160 12-13 "$atsolver_dependency"
)
seeded_dependency="$(IFS=:; printf '%s' "${seeded[*]}")"
printf 'best_of_n_seeded_atsolver\t%s\n' "$seeded_dependency" >> "$tmp_record"

printf 'terminal_afterok\t%s\n' "$seeded_dependency" >> "$tmp_record"
mv "$tmp_record" "$record"
trap - EXIT
printf 'pipeline_record=%s\n' "$record"
cat "$record"
