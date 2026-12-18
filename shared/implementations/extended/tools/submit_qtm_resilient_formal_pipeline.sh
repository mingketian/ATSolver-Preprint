#!/usr/bin/env bash
set -euo pipefail
umask 077

if [[ "$#" -ne 4 ]]; then
  printf 'usage: %s <run-root> <project-root> <completed-system> <completed-job-ids>\n' "$0" >&2
  exit 2
fi

run="$1"
project="$2"
completed_system="$3"
completed_job_ids="$4"
if [[ "$run" != /* || "$project" != /* ]]; then
  printf 'run and project roots must be absolute\n' >&2
  exit 2
fi
if [[ "$completed_system" != expert_guided_one_shot ]]; then
  printf 'this recovery pipeline must start after expert_guided_one_shot\n' >&2
  exit 2
fi
case "$completed_job_ids" in
  *[!0-9:]*) printf 'job ids must be colon-separated integers\n' >&2; exit 2 ;;
esac
if [[ -z "${MINIMAX_API_KEY:-}${MINIMAX_IO_API_KEY:-}" ]]; then
  printf 'MiniMax key is not present in the submitter environment\n' >&2
  exit 2
fi

governance="$run/governance_tools"
wrapper="$governance/run_qtm_slurm_native_job.sh"
runner="$governance/run_slurm_formal_shard.py"
audit="$governance/audit_slurm_formal_system.py"
launcher="$project/.native-deps/install/resource-launcher-e91d3d2e9e9e94ee722f4e83774c00ef5bcfa2e24683323c7459a03e3d037615/bin/autopcg-native-resource-launcher"
python="$project/.venv/bin/python"
manifest="$run/formal_shards/SHARD_MANIFEST.json"
result_root="$run/formal_results/raw"
log_root="$run/logs/formal_resilient"
gate_root="$run/formal_results/system_terminal_gates"
record="$run/formal_results/FORMAL_RESILIENT_PIPELINE_JOB_IDS.tsv"
if [[ -e "$record" ]]; then
  printf 'refusing to replace existing pipeline record: %s\n' "$record" >&2
  exit 2
fi
for path in "$wrapper" "$runner" "$audit" "$launcher" "$python" "$manifest"; do
  if [[ ! -e "$path" ]]; then
    printf 'required input is unavailable: %s\n' "$path" >&2
    exit 2
  fi
done
mkdir -p "$result_root" "$log_root" "$gate_root"

submit_gate() {
  local system="$1"
  local ids="$2"
  sbatch --parsable \
    --partition=dsci-gpu --cpus-per-task=1 --mem=1G --time=01:00:00 --no-requeue \
    --dependency="afterany:${ids}" \
    --job-name="ats_gate_${system}" \
    --output="$log_root/gate_${system}_%j.out" \
    --error="$log_root/gate_${system}_%j.err" \
    --wrap="$python $audit --master-manifest $manifest --result-root $result_root --system $system --upstream-job-ids $ids --output $gate_root/${system}.json"
}

submit_tier() {
  local label="$1"
  local mib="$2"
  local bytes="$3"
  local indices="$4"
  local gate_id="$5"
  local tier_manifest="$run/formal_shards/manifest_memory_${mib}MiB.json"
  sbatch --parsable \
    --partition=dsci-gpu --cpus-per-task=4 --mem="${mib}M" --time=12:00:00 --no-requeue \
    --dependency="afterok:${gate_id}" \
    --job-name="ats_${label}_${mib}" \
    --output="$log_root/${label}_${mib}_%A_%a.out" \
    --error="$log_root/${label}_${mib}_%A_%a.err" \
    --array="${indices}%2" \
    --export=ALL,ATSOLVER_QTM_PROJECT="$project",ATSOLVER_NATIVE_RESOURCE_LAUNCHER="$launcher" \
    --wrap="$wrapper $bytes $python $runner --manifest $tier_manifest --output-root $result_root"
}

submit_system() {
  local label="$1"
  local range512="$2"
  local range1024="$3"
  local range4096="$4"
  local range8192="$5"
  local gate_id="$6"
  local ids=()
  ids+=("$(submit_tier "$label" 512 536870912 "$range512" "$gate_id")")
  ids+=("$(submit_tier "$label" 1024 1073741824 "$range1024" "$gate_id")")
  ids+=("$(submit_tier "$label" 4096 4294967296 "$range4096" "$gate_id")")
  ids+=("$(submit_tier "$label" 8192 8589934592 "$range8192" "$gate_id")")
  (IFS=:; printf '%s' "${ids[*]}")
}

tmp_record="${record}.tmp.$$"
trap 'rm -f "$tmp_record"' EXIT
printf 'submission_script_sha256\t%s\n' "$(sha256sum "$0" | awk '{print $1}')" > "$tmp_record"
printf 'audit_script_sha256\t%s\n' "$(sha256sum "$audit" | awk '{print $1}')" >> "$tmp_record"

expert_gate="$(submit_gate "$completed_system" "$completed_job_ids")"
printf 'expert_guided_one_shot_gate\t%s\n' "$expert_gate" >> "$tmp_record"

direct_best="$(submit_system directbon 6-8 72-107 46-68 4-5 "$expert_gate")"
printf 'direct_best_of_n\t%s\n' "$direct_best" >> "$tmp_record"
direct_best_gate="$(submit_gate direct_best_of_n "$direct_best")"
printf 'direct_best_of_n_gate\t%s\n' "$direct_best_gate" >> "$tmp_record"

expert_best="$(submit_system expertbon 12-14 144-179 92-114 8-9 "$direct_best_gate")"
printf 'expert_guided_best_of_n\t%s\n' "$expert_best" >> "$tmp_record"
expert_best_gate="$(submit_gate expert_guided_best_of_n "$expert_best")"
printf 'expert_guided_best_of_n_gate\t%s\n' "$expert_best_gate" >> "$tmp_record"

atsolver="$(submit_system atsolver 15-17 180-215 115-137 10-11 "$expert_best_gate")"
printf 'atsolver\t%s\n' "$atsolver" >> "$tmp_record"
atsolver_gate="$(submit_gate atsolver "$atsolver")"
printf 'atsolver_gate\t%s\n' "$atsolver_gate" >> "$tmp_record"

seeded="$(submit_system seeded 18-20 216-251 138-160 12-13 "$atsolver_gate")"
printf 'best_of_n_seeded_atsolver\t%s\n' "$seeded" >> "$tmp_record"
seeded_gate="$(submit_gate best_of_n_seeded_atsolver "$seeded")"
printf 'best_of_n_seeded_atsolver_gate\t%s\n' "$seeded_gate" >> "$tmp_record"
printf 'terminal_afterok\t%s\n' "$seeded_gate" >> "$tmp_record"

mv "$tmp_record" "$record"
trap - EXIT
cat "$record"
