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
patch_src="$run/analysis_patch/src"
python="$project/.venv/bin/python"
result="$run/formal_results_valid_six"
merged="$result/merged"
retiming="$result/retiming_cells"
post="$result/postprocessed"
comparison="$result/final_core_comparison"
plans="$run/frozen_seven_core_systems"
population="$plans/population_manifest.json"
logs="$run/logs/valid_six_analysis"
record="$result/VALID_SIX_ANALYSIS_PATCH_TAIL_JOB_IDS.tsv"
system_args="--system fixed_default --system direct_one_shot --system direct_best_of_n --system expert_guided_one_shot --system expert_guided_best_of_n --system atsolver"

if [[ -e "$record" || -e "$post/atsolver" || -e "$comparison" ]]; then
  printf 'refusing to replace an existing analysis-patch tail artifact\n' >&2
  exit 2
fi
for path in "$python" "$patch_src/agentic_solver/formal_protocol/aggregate.py" \
  "$governance/run_slurm_postprocess_system_analysis_patch.py" \
  "$governance/run_slurm_final_comparison.py"; do
  if [[ ! -e "$path" ]]; then
    printf 'required analysis-patch input is unavailable: %s\n' "$path" >&2
    exit 2
  fi
done

atsolver_id="$(sbatch --parsable \
  --partition=dsci-gpu --cpus-per-task=4 --mem=8G --time=01:00:00 --no-requeue \
  --job-name=ats6_ats_patch \
  --output="$logs/atsolver_analysis_patch_%j.out" \
  --error="$logs/atsolver_analysis_patch_%j.err" \
  --export=ALL,PYTHONPATH="$patch_src:$governance" \
  --wrap="$python $governance/run_slurm_postprocess_system_analysis_patch.py --repo-root $project --merged-root $merged --retiming-root $retiming --frozen-plan-dir $plans --population $population --output-root $post --system atsolver")"

comparison_id="$(sbatch --parsable \
  --partition=dsci-gpu --cpus-per-task=4 --mem=8G --time=04:00:00 --no-requeue \
  --dependency="afterok:${atsolver_id}" --job-name=ats6_compare_patch \
  --output="$logs/compare_patch_%j.out" --error="$logs/compare_patch_%j.err" \
  --export=ALL,PYTHONPATH="$project/src:$governance" \
  --wrap="$python $governance/run_slurm_final_comparison.py --project-root $project --postprocess-root $post --output-dir $comparison $system_args")"

{
  printf 'analysis_scope\tvalid_six_descriptive_interim\n'
  printf 'analysis_patch\tpaired_comparison_budget_accounting_only\n'
  printf 'atsolver_postprocess\t%s\n' "$atsolver_id"
  printf 'comparison\t%s\n' "$comparison_id"
} > "$record"
cat "$record"
