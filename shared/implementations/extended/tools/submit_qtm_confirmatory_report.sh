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
case "$dependency" in
  *[!0-9]*) printf 'comparison job id must be an integer\n' >&2; exit 2 ;;
esac

python="$project/.venv/bin/python"
tool="$run/governance_tools/build_confirmatory_final_results_pdf.py"
logs="$run/logs/postprocess"
output="$run/formal_results/report/output/pdf/atsolver_frozen_seven_system_results.pdf"
temp="$run/formal_results/report/tmp"
record="$run/formal_results/REPORT_RESILIENT_JOB_ID.tsv"
if [[ -e "$record" ]]; then
  printf 'refusing to replace existing report record: %s\n' "$record" >&2
  exit 2
fi
for path in "$python" "$tool"; do
  if [[ ! -e "$path" ]]; then
    printf 'required report input is unavailable: %s\n' "$path" >&2
    exit 2
  fi
done
mkdir -p "$logs" "$(dirname "$output")" "$temp"

job_id="$(sbatch --parsable \
  --partition=dsci-gpu --cpus-per-task=4 --mem=8G --time=02:00:00 --no-requeue \
  --dependency="afterok:${dependency}" \
  --job-name=ats_pdf \
  --output="$logs/pdf_%j.out" --error="$logs/pdf_%j.err" \
  --wrap="$python $tool --project-root $project --run-root $run --output $output --temp-dir $temp --commit f64ba6902dfdc07f9876c64a56c6c1beeb518a4e --run-label final_main_20260824")"

{
  printf 'report_job\t%s\n' "$job_id"
  printf 'dependency_afterok\t%s\n' "$dependency"
  printf 'report_tool_sha256\t%s\n' "$(sha256sum "$tool" | awk '{print $1}')"
  printf 'output\t%s\n' "$output"
} > "$record"
cat "$record"
