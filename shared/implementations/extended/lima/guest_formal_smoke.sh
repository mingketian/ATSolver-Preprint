#!/usr/bin/env bash
# Provider-free acceptance test of the Lima formal environment.
#
# 1. Rebind the four-workload numeric smoke plan (the same generated problems
#    `make smoke` uses) to the implementation snapshot and native build
#    receipts of this guest.  The checked-in candidate is bound to an older
#    snapshot and the campaign runner refuses any mismatch by design.
# 2. Run it inside the delegated cgroup scope without any provider call.
# 3. Require kernel cgroup-v2 peak evidence in every receipt, never sampled RSS.
#
# Start it through the host wrapper so the scope exists first:
#   lima/lima_formal.sh formal --smoke -- bash lima/guest_formal_smoke.sh /results/formal-smoke
set -euo pipefail

output_dir=${1:-}
if [[ -z "$output_dir" ]]; then
  printf '%s\n' "usage: bash lima/guest_formal_smoke.sh /results/<new-directory>" >&2
  exit 2
fi
case "$output_dir" in
  /results/*) ;;
  *)
    printf '%s\n' "output must be a new directory below /results" >&2
    exit 2
    ;;
esac
if [[ -e "$output_dir" && -n "$(ls -A "$output_dir")" ]]; then
  printf 'refusing to overwrite existing output: %s\n' "$output_dir" >&2
  exit 2
fi
if [[ "${ATSOLVER_NATIVE_RESOURCE_MODE:-}" != "formal" || -z "${ATSOLVER_NATIVE_CGROUP_PARENT:-}" ]]; then
  printf '%s\n' "not inside a formal cgroup scope; start through 'lima/lima_formal.sh formal --smoke -- ...'" >&2
  exit 2
fi

code_root=/opt/atsolver
cd "$code_root"
export PYTHONPATH=src
python=.venv/bin/python
final_native=configs/formal_protocol/final_native_study
mkdir -p "$output_dir/plan"

printf '== bind the smoke plan to this guest ==\n'
implementation_sha256=$("$python" -c 'from pathlib import Path; from agentic_solver.cli.snapshot_formal_implementation import build_implementation_snapshot; print(build_implementation_snapshot(repo_root=Path("/opt/atsolver"), label="lima-formal-smoke")["snapshot_sha256"])')
printf 'implementation snapshot: %s\n' "$implementation_sha256"
plan="$output_dir/plan/four_workload_numeric_smoke.lima.candidate.json"
"$python" scripts/build_final_native_pilot_plan.py \
  --source-plan "$final_native/four_workload_numeric_smoke.source.candidate.json" \
  --output "$plan" \
  --protocol-sha256 "$implementation_sha256" \
  --source-population configs/formal_protocol/population_manifest.suitesparse_v3_candidate.json \
  --evaluation-population "$final_native/unified_benchmark_450_140_30.population.candidate.json"

printf '\n== run the smoke campaign inside the delegated scope ==\n'
"$python" -m agentic_solver.cli.run_formal_campaign \
  --plan "$plan" \
  --output-dir "$output_dir/campaign" \
  --allow-development-draft

printf '\n== check the resource evidence ==\n'
# Receipts are compact JSON, so allow any whitespace after the colon.
violations=0
if ! grep -rqE '"formal": *true' "$output_dir/campaign"; then
  printf '%s\n' 'FAIL: no resource evidence with "formal": true was recorded' >&2
  violations=1
fi
if grep -rqE '"formal": *false' "$output_dir/campaign"; then
  printf '%s\n' 'FAIL: some resource evidence was recorded with "formal": false' >&2
  violations=1
fi
if ! grep -rq 'cgroup_v2_memory_peak_charge' "$output_dir/campaign"; then
  printf '%s\n' 'FAIL: no cgroup_v2_memory_peak_charge evidence was recorded' >&2
  violations=1
fi
if grep -rq 'linux_process_group_rss_polling' "$output_dir/campaign"; then
  printf '%s\n' 'FAIL: sampled RSS evidence (linux_process_group_rss_polling) was recorded' >&2
  violations=1
fi
if (( violations )); then
  exit 1
fi
printf 'formal smoke passed: cgroup-v2 resource evidence recorded under %s\n' "$output_dir/campaign"
