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
post="$result/postprocessed"
comparison="$result/final_core_comparison"
plans="$run/frozen_seven_core_systems"
logs="$run/logs/valid_six_analysis"
record="$result/VALID_SIX_DESCRIPTIVE_TAIL_JOB_IDS.tsv"
campaigns="$result/merged/systems/atsolver/campaigns"
aggregate="$post/atsolver/aggregate"
postflight="$post/atsolver/POSTFLIGHT_AUDIT.json"
plan="$plans/atsolver.frozen.json"
system_args="--system fixed_default --system direct_one_shot --system direct_best_of_n --system expert_guided_one_shot --system expert_guided_best_of_n --system atsolver"

if [[ -e "$record" || -e "$postflight" || -e "$comparison" ]]; then
  printf 'refusing to replace an existing descriptive-tail artifact\n' >&2
  exit 2
fi

postflight_id="$(sbatch --parsable \
  --partition=dsci-gpu --cpus-per-task=2 --mem=4G --time=00:30:00 --no-requeue \
  --job-name=ats6_ats_audit \
  --output="$logs/atsolver_main_postflight_%j.out" \
  --error="$logs/atsolver_main_postflight_%j.err" \
  --export=ALL,PYTHONPATH="$project/src" \
  --wrap="$python $project/src/agentic_solver/cli/postflight_final_native_campaign.py --repo-root $project --plan $plan --campaigns $campaigns --aggregate $aggregate --output $postflight")"

comparison_id="$(sbatch --parsable \
  --partition=dsci-gpu --cpus-per-task=4 --mem=8G --time=04:00:00 --no-requeue \
  --dependency="afterany:${postflight_id}" --job-name=ats6_compare_desc \
  --output="$logs/compare_descriptive_%j.out" \
  --error="$logs/compare_descriptive_%j.err" \
  --export=ALL,PYTHONPATH="$project/src:$governance" \
  --wrap="$python $governance/run_slurm_final_comparison.py --project-root $project --postprocess-root $post --output-dir $comparison $system_args")"

{
  printf 'analysis_scope\tvalid_six_descriptive_interim\n'
  printf 'atsolver_main_postflight\t%s\n' "$postflight_id"
  printf 'comparison_afterany_postflight\t%s\n' "$comparison_id"
} > "$record"
cat "$record"
