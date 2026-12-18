#!/usr/bin/env bash
# Run every study job from its candidate plan, one at a time, recording each.
#
# This is the development-draft path the four-workload pilot uses, applied to
# the whole study. It produces real campaign results, integrity checks,
# aggregates and figures. It does not produce sealed preregistered evidence:
# the plans are candidates, not frozen, so results carry no freeze stamp.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

CANDIDATE_ROOT="${1:?usage: $0 <candidate-root> <output-root> <population>}"
OUTPUT_ROOT="${2:?usage: $0 <candidate-root> <output-root> <population>}"
POPULATION="${3:?usage: $0 <candidate-root> <output-root> <population>}"
LOG="$OUTPUT_ROOT/RUN_LOG.jsonl"

mkdir -p "$OUTPUT_ROOT"

if [[ -z "${MINIMAX_API_KEY:-}${MINIMAX_IO_API_KEY:-}" ]]; then
  printf '%s\n' "no MiniMax key in the environment; nothing would run" >&2
  exit 2
fi

run_one() {
  local job="$1" plan="$2"
  local out="$OUTPUT_ROOT/$job"

  if [[ -f "$out/aggregate/formal_evaluation_summary.json" ]]; then
    printf '=== %s: already complete, skipping ===\n' "$job"
    return 0
  fi
  if [[ ! -f "$plan" ]]; then
    printf '=== %s: plan missing (%s) ===\n' "$job" "$plan"
    printf '{"job":"%s","status":"plan_missing"}\n' "$job" >> "$LOG"
    return 0
  fi

  printf '=== %s ===\n' "$job"
  local started
  started=$(date +%s)

  env PYTHONPATH="$ROOT/src" "$PYTHON_BIN" \
    -m agentic_solver.cli.run_formal_campaign \
    --plan "$plan" --output-dir "$out" \
    --allow-development-draft --allow-live-api --resume >/dev/null 2>&1
  local rc=$?

  if [[ $rc -ne 0 ]]; then
    printf '  campaign exited %d\n' "$rc"
    printf '{"job":"%s","status":"campaign_failed","exit":%d}\n' "$job" "$rc" >> "$LOG"
    return 0
  fi

  env PYTHONPATH="$ROOT/src" "$PYTHON_BIN" \
    -m agentic_solver.cli.aggregate_formal_campaign \
    --input-dir "$out" --output-dir "$out/aggregate" \
    --population-manifest "$POPULATION" \
    --allow-development-artifacts >/dev/null 2>&1

  local elapsed=$(( $(date +%s) - started ))
  env PYTHONPATH="$ROOT/src" "$PYTHON_BIN" - "$job" "$out" "$elapsed" <<'PY' >> "$LOG"
import json, sys
job, out, elapsed = sys.argv[1], sys.argv[2], int(sys.argv[3])
try:
    s = json.load(open(f"{out}/aggregate/formal_evaluation_summary.json"))
    arms = s.get("arm_summary", {})
    print(json.dumps({
        "job": job,
        "status": "complete",
        "elapsed_sec": elapsed,
        "workloads": s.get("workload_count"),
        "runs": s.get("run_count"),
        "outcomes": s.get("terminal_outcome_counts"),
        "cost_usd": round(sum(a.get("total_provider_cost_usd_known_component", 0) or 0 for a in arms.values()), 4),
        "tokens": sum(a.get("total_tokens", 0) or 0 for a in arms.values()),
        "infrastructure_failures": s.get("infrastructure_failure_count"),
    }, sort_keys=True))
except Exception as exc:
    print(json.dumps({"job": job, "status": "aggregate_failed", "error": str(exc)[:200]}))
PY
  tail -1 "$LOG"
}

while IFS=$'\t' read -r job plan; do
  [[ -z "$job" ]] && continue
  run_one "$job" "$plan"
done < "$OUTPUT_ROOT/JOBS.tsv"

printf '\n=== all jobs attempted ===\n'
"$PYTHON_BIN" - "$LOG" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
done = [r for r in rows if r.get("status") == "complete"]
print(f"complete: {len(done)} / {len(rows)} attempted")
print(f"total cost: ${sum(r.get('cost_usd',0) for r in done):.2f}")
print(f"total tokens: {sum(r.get('tokens',0) for r in done):,}")
for r in rows:
    if r.get("status") != "complete":
        print(f"  {r['job']}: {r['status']}")
PY
