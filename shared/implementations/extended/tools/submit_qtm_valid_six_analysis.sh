#!/usr/bin/env bash
set -euo pipefail
umask 077

if [[ "$#" -ne 2 ]]; then
  printf 'usage: %s <run-root> <project-root>\n' "$0" >&2
  exit 2
fi

run="$1"
project="$2"
governance="$run/governance_tools"
python="$project/.venv/bin/python"
wrapper="$governance/run_qtm_slurm_native_job.sh"
launcher="$project/.native-deps/install/resource-launcher-e91d3d2e9e9e94ee722f4e83774c00ef5bcfa2e24683323c7459a03e3d037615/bin/autopcg-native-resource-launcher"
manifest="$run/formal_shards/SHARD_MANIFEST.json"
raw="$run/formal_results/raw"
result="$run/formal_results_valid_six"
merged="$result/merged"
trees="$result/retiming_trees"
retiming="$result/retiming_cells"
post="$result/postprocessed"
comparison="$result/final_core_comparison"
plans="$run/frozen_seven_core_systems"
population="$plans/population_manifest.json"
logs="$run/logs/valid_six_analysis"
record="$result/VALID_SIX_ANALYSIS_JOB_IDS.tsv"
system_args="--system fixed_default --system direct_one_shot --system direct_best_of_n --system expert_guided_one_shot --system expert_guided_best_of_n --system atsolver"

if [[ -e "$record" || -e "$merged" || -e "$trees" || -e "$retiming" || -e "$post" || -e "$comparison" ]]; then
  printf 'refusing to replace existing valid-six analysis output under: %s\n' "$result" >&2
  exit 2
fi
for path in "$python" "$wrapper" "$launcher" "$manifest" "$population" \
  "$governance/finalize_and_prepare_slurm_retiming.py" \
  "$governance/run_slurm_retiming_tier.py" \
  "$governance/run_slurm_postprocess_system.py" \
  "$governance/run_slurm_final_comparison.py"; do
  if [[ ! -e "$path" ]]; then
    printf 'required analysis input is unavailable: %s\n' "$path" >&2
    exit 2
  fi
done
mkdir -p "$result" "$logs"

finalize_id="$(sbatch --parsable \
  --partition=dsci-gpu --cpus-per-task=4 --mem=8G --time=04:00:00 --no-requeue \
  --job-name=ats6_finalize --output="$logs/finalize_%j.out" --error="$logs/finalize_%j.err" \
  --export=ALL,PYTHONPATH="$project/src:$governance" \
  --wrap="$python $governance/finalize_and_prepare_slurm_retiming.py --shard-manifest $manifest --raw-root $raw --merged-root $merged --retiming-tree-root $trees $system_args")"

submit_retiming() {
  local mib="$1"
  local bytes="$2"
  sbatch --parsable \
    --partition=dsci-gpu --cpus-per-task=4 --mem="${mib}M" --time=12:00:00 --no-requeue \
    --dependency="afterok:${finalize_id}" --array="0-5%2" \
    --job-name="ats6_retime_${mib}" \
    --output="$logs/retime_${mib}_%A_%a.out" --error="$logs/retime_${mib}_%A_%a.err" \
    --export=ALL,ATSOLVER_QTM_PROJECT="$project",ATSOLVER_NATIVE_RESOURCE_LAUNCHER="$launcher",PYTHONPATH="$project/src:$governance" \
    --wrap="$wrapper $bytes $python $governance/run_slurm_retiming_tier.py --tree-index $trees/RETIMING_TREE_INDEX.json --memory-bytes $bytes --output-root $retiming --implementation-snapshot $project/configs/formal_protocol/final_native_study/implementation_snapshot.candidate.json"
}

retime_512="$(submit_retiming 512 536870912)"
retime_1024="$(submit_retiming 1024 1073741824)"
retime_4096="$(submit_retiming 4096 4294967296)"
retime_8192="$(submit_retiming 8192 8589934592)"
retime_dependency="${retime_512}:${retime_1024}:${retime_4096}:${retime_8192}"

post_id="$(sbatch --parsable \
  --partition=dsci-gpu --cpus-per-task=4 --mem=8G --time=12:00:00 --no-requeue \
  --dependency="afterok:${retime_dependency}" --array="0-5%2" \
  --job-name=ats6_postprocess \
  --output="$logs/postprocess_%A_%a.out" --error="$logs/postprocess_%A_%a.err" \
  --export=ALL,PYTHONPATH="$project/src:$governance" \
  --wrap="$python $governance/run_slurm_postprocess_system.py --repo-root $project --merged-root $merged --retiming-root $retiming --frozen-plan-dir $plans --population $population --output-root $post $system_args")"

comparison_id="$(sbatch --parsable \
  --partition=dsci-gpu --cpus-per-task=4 --mem=8G --time=04:00:00 --no-requeue \
  --dependency="afterok:${post_id}" \
  --job-name=ats6_compare --output="$logs/compare_%j.out" --error="$logs/compare_%j.err" \
  --export=ALL,PYTHONPATH="$project/src:$governance" \
  --wrap="$python $governance/run_slurm_final_comparison.py --project-root $project --postprocess-root $post --output-dir $comparison $system_args")"

{
  printf 'submission_script_sha256\t%s\n' "$(sha256sum "$0" | awk '{print $1}')"
  printf 'analysis_scope\tvalid_six_excluding_seeded_protocol_mismatch\n'
  printf 'finalize_prepare\t%s\n' "$finalize_id"
  printf 'retime_512\t%s\n' "$retime_512"
  printf 'retime_1024\t%s\n' "$retime_1024"
  printf 'retime_4096\t%s\n' "$retime_4096"
  printf 'retime_8192\t%s\n' "$retime_8192"
  printf 'postprocess\t%s\n' "$post_id"
  printf 'comparison\t%s\n' "$comparison_id"
} > "$record"
cat "$record"
