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
result="$run/formal_results_valid_six"
merged="$result/merged"
retiming="$result/retiming_cells"
post="$result/postprocessed"
comparison="$result/final_core_comparison"
plans="$run/frozen_seven_core_systems"
population="$plans/population_manifest.json"
logs="$run/logs/valid_six_analysis"
record="$result/VALID_SIX_POSTPROCESS_RETRY_JOB_IDS.tsv"
system_args="--system fixed_default --system direct_one_shot --system direct_best_of_n --system expert_guided_one_shot --system expert_guided_best_of_n --system atsolver"

if [[ -e "$record" || -e "$post" || -e "$comparison" ]]; then
  printf 'refusing to replace an existing retry artifact\n' >&2
  exit 2
fi
for path in "$python" "$merged" "$retiming" "$population" \
  "$governance/run_slurm_postprocess_system.py" \
  "$governance/merge_slurm_retiming_tiers.py" \
  "$governance/run_slurm_final_comparison.py"; do
  if [[ ! -e "$path" ]]; then
    printf 'required retry input is unavailable: %s\n' "$path" >&2
    exit 2
  fi
done
mkdir -p "$logs"

post_id="$(sbatch --parsable \
  --partition=dsci-gpu --cpus-per-task=4 --mem=8G --time=12:00:00 --no-requeue \
  --array="0-5%6" --job-name=ats6_post_retry \
  --output="$logs/postprocess_retry_%A_%a.out" \
  --error="$logs/postprocess_retry_%A_%a.err" \
  --export=ALL,PYTHONPATH="$project/src:$governance" \
  --wrap="$python $governance/run_slurm_postprocess_system.py --repo-root $project --merged-root $merged --retiming-root $retiming --frozen-plan-dir $plans --population $population --output-root $post $system_args")"

comparison_id="$(sbatch --parsable \
  --partition=dsci-gpu --cpus-per-task=4 --mem=8G --time=04:00:00 --no-requeue \
  --dependency="afterok:${post_id}" --job-name=ats6_compare_retry \
  --output="$logs/compare_retry_%j.out" --error="$logs/compare_retry_%j.err" \
  --export=ALL,PYTHONPATH="$project/src:$governance" \
  --wrap="$python $governance/run_slurm_final_comparison.py --project-root $project --postprocess-root $post --output-dir $comparison $system_args")"

{
  printf 'analysis_scope\tvalid_six_excluding_seeded_protocol_mismatch\n'
  printf 'coverage_filter\tonline_satisfied_selected_incumbent_v1\n'
  printf 'postprocess_retry\t%s\n' "$post_id"
  printf 'comparison_retry\t%s\n' "$comparison_id"
} > "$record"
cat "$record"
