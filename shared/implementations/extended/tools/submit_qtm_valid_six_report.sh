#!/usr/bin/env bash
set -euo pipefail
umask 077

if [[ "$#" -ne 3 ]]; then
  printf 'usage: %s <run-root> <project-root> <comparison-job-id>\n' "$0" >&2
  exit 2
fi

run="$1"
project="$2"
dependency="$3"
governance="$run/governance_tools"
python="$project/.venv/bin/python"
result="$run/formal_results_valid_six"
report="$result/report"
output="$report/output/pdf/atsolver_valid_six_results.pdf"
figures="$report/output/figures"
logs="$run/logs/valid_six_analysis"
record="$result/VALID_SIX_REPORT_JOB_ID.tsv"

if [[ -e "$record" || -e "$output" ]]; then
  printf 'refusing to replace existing valid-six report output\n' >&2
  exit 2
fi
mkdir -p "$logs" "$report/output/pdf" "$figures"
job_id="$(sbatch --parsable \
  --partition=dsci-gpu --cpus-per-task=4 --mem=8G --time=04:00:00 --no-requeue \
  --dependency="afterok:${dependency}" \
  --job-name=ats6_report --output="$logs/report_%j.out" --error="$logs/report_%j.err" \
  --export=ALL,PYTHONPATH="$project/src:$governance" \
  --wrap="$python $governance/build_valid_six_results_pdf.py --project-root $project --run-root $run --output $output --temp-dir $figures --commit f64ba6902dfdc07f9876c64a56c6c1beeb518a4e --run-label final_main_20260824_valid_six")"
{
  printf 'analysis_scope\tvalid_six_excluding_seeded_protocol_mismatch\n'
  printf 'comparison_afterok\t%s\n' "$dependency"
  printf 'report\t%s\n' "$job_id"
  printf 'output\t%s\n' "$output"
} > "$record"
cat "$record"
