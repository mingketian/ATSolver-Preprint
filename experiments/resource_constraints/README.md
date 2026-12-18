# Resource contracts: memory, tolerance and fill

## Purpose

Inspect and rerun the retained native resource-contract studies, with kernel-enforced memory limits. The memory, tolerance and fill sweeps are separate designs. Historical E2 table reconstruction belongs to the historical archive entry; this current-runtime execution path does not recreate an absent historical runtime snapshot.

## Implementation and specification

Paths relative to `shared/implementations/extended`:

- `scripts/build_contribution_plans.py`
- `scripts/reprobe_c3_resource_routes.py`
- `src/agentic_solver/cli/run_formal_campaign.py`
- `src/agentic_solver/cli/seal_formal_campaign_plan.py`
- `src/agentic_solver/cli/retime_formal_campaign.py`
- `src/agentic_solver/cli/aggregate_formal_campaign.py`
- `src/agentic_solver/formal_protocol/native_execution.py`
- `src/agentic_solver/formal_protocol/native_protocol.py`
- `src/agentic_solver/cli/snapshot_formal_implementation.py`
- `src/agentic_solver/cli/freeze_formal_protocol.py`
- `src/agentic_solver/formal_protocol/plan_sealing.py`

Design/population files:

- `study/four_contributions_v3/plans/c3_memory_cap_sweep.candidate.json`
- `study/four_contributions_v3/plans/c3_tolerance_sweep.candidate.json`
- `study/four_contributions_v3/plans/c3_fill_sweep.candidate.json`
- `study/four_contributions_v3/designs/c3_resource_sweep.candidate.json`
- `study/four_contributions_v3/population/research_v1.base.candidate.json`

## Preparation and reproduction boundary

Memory-cap routes require an execution-host re-probe before promotion. The retained helper has `prepare --source-plan ... --output-plan ...` and `summarize --plan ... --campaign-root ... --output ...`; its probe campaign is numerical work, not a packaging check. Use the resulting real route audit as `--c3-route-audit` when generating candidates. Do not reuse a route audit from a different hardware environment.

The retained `.candidate.json` files are design inputs, not frozen executable plans. A fresh formal run needs exact matrix bytes, native build receipts, a current implementation snapshot, a reviewed provider configuration, and the approved protocol directory. That directory contains `population_manifest.json`, `contract_grid.json`, `action_registry.json`, `verifier_protocol.json`, `arm_assignments.json`, `lifecycle_protocol.json`, `analysis_plan.json`, `cost_upper_bound.json` and `approval_record.json`. The original freeze/seal utilities validate these bindings; do not disable validation or relabel a candidate as frozen.

This entry supplies current source and design specifications; the historical record archive is separate. The original `freeze_formal_protocol` CLI is retained for promotion from real calibration/replay/binding-audit evidence. Current-run approval artifacts still need to be prepared on the execution host; saved historical records do not replace that preparation.

## Commands

Run from the repository root. Every `/absolute/path/...` and `ACTUAL_SNAPSHOT_SHA256` below is an external input placeholder to replace. Use a separate extended Python environment. No experiment has been executed by packaging these entry points.

```bash
python experiments/resource_constraints/run.py snapshot --python /absolute/path/to/venv/bin/python -- --output /absolute/path/to/work/implementation.json
python experiments/resource_constraints/run.py prepare --python /absolute/path/to/venv/bin/python -- --base-plan /absolute/path/to/reviewed-base-plan.json --implementation-sha256 ACTUAL_SNAPSHOT_SHA256 --output-dir /absolute/path/to/work/candidates --c3-route-audit /absolute/path/to/verified-route-audit.json
python experiments/resource_constraints/run.py seal --python /absolute/path/to/venv/bin/python -- --plan /absolute/path/to/work/candidate.json --protocol-dir /absolute/path/to/approved-protocol --output /absolute/path/to/work/frozen.json
python experiments/resource_constraints/run.py run --python /absolute/path/to/venv/bin/python -- --plan /absolute/path/to/work/frozen.json --output-dir /absolute/path/to/work/campaigns --allow-live-api
python experiments/resource_constraints/run.py replay --python /absolute/path/to/venv/bin/python -- --input-dir /absolute/path/to/work/campaigns --output-dir /absolute/path/to/work/replays --implementation-snapshot /absolute/path/to/work/implementation.json --repeats ACTUAL_DECLARED_REPLAY_COUNT --worker-timeout-sec ACTUAL_DECLARED_TIMEOUT
python experiments/resource_constraints/run.py analyze --python /absolute/path/to/venv/bin/python -- --input-dir /absolute/path/to/work/campaigns --output-dir /absolute/path/to/work/analysis --population-manifest /absolute/path/to/approved-protocol/population_manifest.json --campaign-plan /absolute/path/to/work/frozen.json
```

Use the candidate file actually emitted for this study when replacing `candidate.json`. Contribution preparation emits several candidates; select the matching image, memory, tolerance or fill plan without changing its design. Replay counts/timeouts are intentionally not invented: supply the values declared for the study being reconstructed. Generic retiming is a numerical operation, not offline statistics.

`run` and `replay` require Linux/cgroup-v2 plus native builds. `run` needs a real API key only for live-provider arms; the explicit live authorization is still required. `analyze` is offline and accepts external completed records. Outputs must be external/untracked. `--dry-run` previews dispatch and `--runner-help` shows the original CLI.

Historical statistical reconstruction uses the included archive through `experiments/historical_e123/`. Current-runtime runs retain the checked-in design but do not prove byte-identical historical regeneration.
