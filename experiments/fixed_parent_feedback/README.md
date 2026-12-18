# Fixed-parent one-step feedback attribution

## Purpose

Compare no-outcome, scalar, structured and matched-placebo feedback from the same weak failed numerical parent. The follow-up is one recovery action, not six-proposal search. Preserve parent construction, development/evaluation separation and placebo evidence binding.

## Implementation and specification

Paths relative to `shared/implementations/extended`:

- `src/agentic_solver/cli/run_formal_campaign.py`
- `src/agentic_solver/cli/build_formal_f2_placebo_bank.py`
- `src/agentic_solver/cli/attach_formal_f2_placebos.py`
- `src/agentic_solver/cli/seal_formal_campaign_plan.py`
- `src/agentic_solver/cli/retime_formal_campaign.py`
- `src/agentic_solver/cli/aggregate_formal_campaign.py`
- `src/agentic_solver/formal_protocol/experiments.py`
- `src/agentic_solver/formal_protocol/feedback.py`
- `src/agentic_solver/formal_protocol/placebo_bank.py`
- `scripts/prepare_final_rq2_feedback_assets.py`
- `scripts/build_advisor_rq_plans.py`
- `src/agentic_solver/cli/snapshot_formal_implementation.py`
- `src/agentic_solver/cli/freeze_formal_protocol.py`
- `src/agentic_solver/formal_protocol/plan_sealing.py`

Design/population files:

- `study/four_contributions_v3/plans/mechanism_rq2_fixed_parent.candidate.json`
- `study/four_contributions_v3/plans/rq2_feedback_bank_source.candidate.json`
- `study/four_contributions_v3/population/development_v1.population.candidate.json`
- `study/four_contributions_v3/population/research_v1.population.candidate.json`

## Preparation and reproduction boundary

The placebo bank is generated from a complete, evaluation-disjoint development campaign. This study-specific calibrated bank is not part of the supplied historical archives. Either supply its original records, or explicitly run a new development study before creating a new bank. Never derive placebo feedback from evaluation targets. The shipped candidate requires bank attachment and protocol sealing before formal execution.

The retained `.candidate.json` files are design inputs, not frozen executable plans. A fresh formal run needs exact matrix bytes, native build receipts, a current implementation snapshot, a reviewed provider configuration, and the approved protocol directory. That directory contains `population_manifest.json`, `contract_grid.json`, `action_registry.json`, `verifier_protocol.json`, `arm_assignments.json`, `lifecycle_protocol.json`, `analysis_plan.json`, `cost_upper_bound.json` and `approval_record.json`. The original freeze/seal utilities validate these bindings; do not disable validation or relabel a candidate as frozen.

This entry supplies current source and design specifications, not the study-specific calibrated placebo bank or approval artifacts. The original `freeze_formal_protocol` CLI is retained for promotion from real calibration/replay/binding-audit evidence. Its required inputs must be supplied; the separate historical E1/E2/E3/E5 record archives do not replace them.

## Commands

Run from the repository root. Every `/absolute/path/...` and `ACTUAL_SNAPSHOT_SHA256` below is an external input placeholder to replace. Use a separate extended Python environment. No experiment has been executed by packaging these entry points.

```bash
python experiments/fixed_parent_feedback/run.py snapshot --python /absolute/path/to/venv/bin/python -- --output /absolute/path/to/work/implementation.json
python experiments/fixed_parent_feedback/run.py prepare-bank --python /absolute/path/to/venv/bin/python -- --campaign-root /absolute/path/to/development/campaigns --population-manifest /absolute/path/to/frozen-development-population.json --output /absolute/path/to/work/placebo-bank.json
python experiments/fixed_parent_feedback/run.py prepare --python /absolute/path/to/venv/bin/python -- --plan /absolute/path/to/child-template.json --placebo-bank /absolute/path/to/work/placebo-bank.json --population-manifest /absolute/path/to/frozen-evaluation-population.json --output /absolute/path/to/work/candidate.json
python experiments/fixed_parent_feedback/run.py seal --python /absolute/path/to/venv/bin/python -- --plan /absolute/path/to/work/candidate.json --protocol-dir /absolute/path/to/approved-protocol --output /absolute/path/to/work/frozen.json --f2-placebo-bank /absolute/path/to/work/placebo-bank.json
python experiments/fixed_parent_feedback/run.py run --python /absolute/path/to/venv/bin/python -- --plan /absolute/path/to/work/frozen.json --output-dir /absolute/path/to/work/campaigns --allow-live-api
python experiments/fixed_parent_feedback/run.py replay --python /absolute/path/to/venv/bin/python -- --input-dir /absolute/path/to/work/campaigns --output-dir /absolute/path/to/work/replays --implementation-snapshot /absolute/path/to/work/implementation.json --repeats ACTUAL_DECLARED_REPLAY_COUNT --worker-timeout-sec ACTUAL_DECLARED_TIMEOUT
python experiments/fixed_parent_feedback/run.py analyze --python /absolute/path/to/venv/bin/python -- --input-dir /absolute/path/to/work/campaigns --output-dir /absolute/path/to/work/analysis --population-manifest /absolute/path/to/approved-protocol/population_manifest.json --campaign-plan /absolute/path/to/work/frozen.json
```

`prepare-bank` uses the development population; `prepare` needs evaluation-target provenance to exclude matching matrix families when attaching placebo records. Use the resulting child-study candidate for `seal`. Replay counts/timeouts must match the declared study. Generic retiming is a numerical operation, not offline statistics.

`run` and `replay` require Linux/cgroup-v2 plus native builds. `run` needs a real API key only for live-provider arms; the explicit live authorization is still required. `analyze` is offline and accepts external completed records. Outputs must be external/untracked. `--dry-run` previews dispatch and `--runner-help` shows the original CLI.

Historical statistical reconstruction uses the corresponding historical archive entry with its external records. Current-runtime runs retain the checked-in design but do not prove byte-identical historical regeneration.
