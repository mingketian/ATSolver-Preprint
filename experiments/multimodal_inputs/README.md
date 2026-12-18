# Matrix-image input interventions

## Purpose

Inspect and run the retained image-channel intervention: common numerical cards and rendering statistics, with image content varied by the candidate design. The renderer, matrix data and acceptance rules stay in shared implementation. This current runtime is not a substitute for historical E3 archived statistics.

## Implementation and specification

Paths relative to `shared/implementations/extended`:

- `scripts/build_contribution_plans.py`
- `src/agentic_solver/cli/run_formal_campaign.py`
- `src/agentic_solver/cli/seal_formal_campaign_plan.py`
- `src/agentic_solver/cli/retime_formal_campaign.py`
- `src/agentic_solver/cli/aggregate_formal_campaign.py`
- `src/agentic_solver/evidence/render.py`
- `src/agentic_solver/formal_protocol/contribution_context.py`
- `src/agentic_solver/cli/snapshot_formal_implementation.py`
- `src/agentic_solver/cli/freeze_formal_protocol.py`
- `src/agentic_solver/formal_protocol/plan_sealing.py`

Design/population files:

- `study/four_contributions_v3/plans/c2_multimodal_channels.candidate.json`
- `study/four_contributions_v3/designs/c2_multimodal_design.candidate.json`
- `study/four_contributions_v3/population/research_v1.base.candidate.json`
- `configs/knowledge/student-v1.json`

## Preparation and reproduction boundary

Render images locally from the hash-checked numerical inputs; no images or output caches are distributed. Use the arms and panel settings already declared in the image candidate. Images are generated inputs, not interchangeable screenshots. Historical two-view/four-view results can be reconstructed from the included E3/E1 record archive; see `experiments/historical_e123/`.

The retained `.candidate.json` files are design inputs, not frozen executable plans. A fresh formal run needs exact matrix bytes, native build receipts, a current implementation snapshot, a reviewed provider configuration, and the approved protocol directory. That directory contains `population_manifest.json`, `contract_grid.json`, `action_registry.json`, `verifier_protocol.json`, `arm_assignments.json`, `lifecycle_protocol.json`, `analysis_plan.json`, `cost_upper_bound.json` and `approval_record.json`. The original freeze/seal utilities validate these bindings; do not disable validation or relabel a candidate as frozen.

This entry supplies current source and design specifications; the historical record archive is separate. The original `freeze_formal_protocol` CLI is retained for promotion from real calibration/replay/binding-audit evidence. Current-run approval artifacts still need to be prepared on the execution host; saved historical records do not replace that preparation.

## Commands

Run from the repository root. Every `/absolute/path/...` and `ACTUAL_SNAPSHOT_SHA256` below is an external input placeholder to replace. Use a separate extended Python environment. No experiment has been executed by packaging these entry points.

```bash
python experiments/multimodal_inputs/run.py snapshot --python /absolute/path/to/venv/bin/python -- --output /absolute/path/to/work/implementation.json
python experiments/multimodal_inputs/run.py prepare --python /absolute/path/to/venv/bin/python -- --base-plan /absolute/path/to/reviewed-base-plan.json --implementation-sha256 ACTUAL_SNAPSHOT_SHA256 --output-dir /absolute/path/to/work/candidates
python experiments/multimodal_inputs/run.py seal --python /absolute/path/to/venv/bin/python -- --plan /absolute/path/to/work/candidate.json --protocol-dir /absolute/path/to/approved-protocol --output /absolute/path/to/work/frozen.json
python experiments/multimodal_inputs/run.py run --python /absolute/path/to/venv/bin/python -- --plan /absolute/path/to/work/frozen.json --output-dir /absolute/path/to/work/campaigns --allow-live-api
python experiments/multimodal_inputs/run.py replay --python /absolute/path/to/venv/bin/python -- --input-dir /absolute/path/to/work/campaigns --output-dir /absolute/path/to/work/replays --implementation-snapshot /absolute/path/to/work/implementation.json --repeats ACTUAL_DECLARED_REPLAY_COUNT --worker-timeout-sec ACTUAL_DECLARED_TIMEOUT
python experiments/multimodal_inputs/run.py analyze --python /absolute/path/to/venv/bin/python -- --input-dir /absolute/path/to/work/campaigns --output-dir /absolute/path/to/work/analysis --population-manifest /absolute/path/to/approved-protocol/population_manifest.json --campaign-plan /absolute/path/to/work/frozen.json
```

Use the candidate file actually emitted for this study when replacing `candidate.json`. Contribution preparation emits several candidates; select the matching image, memory, tolerance or fill plan without changing its design. Replay counts/timeouts are intentionally not invented: supply the values declared for the study being reconstructed. Generic retiming is a numerical operation, not offline statistics.

`run` and `replay` require Linux/cgroup-v2 plus native builds. `run` needs a real API key only for live-provider arms; the explicit live authorization is still required. `analyze` is offline and accepts external completed records. Outputs must be external/untracked. `--dry-run` previews dispatch and `--runner-help` shows the original CLI.

Historical statistical reconstruction uses the included archive through `experiments/historical_e123/`. Current-runtime runs retain the checked-in design but do not prove byte-identical historical regeneration.
