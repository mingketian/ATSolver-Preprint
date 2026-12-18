# Tasks 4/5: cost, break-even, RMW and acquisition accounting

## Purpose

Compute cost trade-offs from recorded searches and deployments; do not run a model or a numerical solver. The substantive outputs are per-workload costs, reusable-configuration break-even thresholds, full-budget acceptance coverage, RMW decomposition, and separate experience/model-based acquisition charges. Use all required success/failure records rather than selecting favorable outcomes.

## Implementation

Paths are relative to `shared/implementations/extended`:

- `src/agentic_solver/cli/analyze_rebuttal_costs.py`
- `src/agentic_solver/formal_protocol/rebuttal_cost_analysis.py`
- `src/agentic_solver/formal_protocol/rebuttal_experience_costs.py`
- `src/agentic_solver/cli/analyze_rebuttal_development.py`
- `src/agentic_solver/formal_protocol/rebuttal_development_costs.py`
- `scripts/analyze_rebuttal_evidence.py`

## Required external inputs

Historical E1/E2/E3/E5 records and E5 donor/held-out probes are included under `reproduction/`; unpack them as described in its README. Other analyses require their complete original run directory, including manifest, search and replay records. RMW imports require `private_run_metrics.csv` files with the original arm identifiers and cutoff rules. Acquisition accounting requires actual donor/development measurements, not estimates substituted for missing records.

The `--search-scope` flag defaults to `unverified`. A verified scope additionally needs `--scope-evidence`, a real source file establishing timing boundaries. Do not relabel an incomplete ledger as a complete cost total. Generated reports are written to new external paths.

## Analyze recorded searches

Run from the repository root, replacing every absolute placeholder with the actual local path.

```bash
python experiments/cost_accounting/run.py task01 --python /absolute/path/to/venv/bin/python -- --run-dir /absolute/path/to/task01/formal --arm-a atsolver_full --arm-b tried_list --normalized-output /absolute/path/to/work/task01-normalized.json --output /absolute/path/to/work/task01-cost.json
python experiments/cost_accounting/run.py matched --python /absolute/path/to/venv/bin/python -- --run-dir /absolute/path/to/matched/formal --rhs-count 32 --arm-a restricted_atsolver --arm-b smac --output /absolute/path/to/work/m32-cost.json
python experiments/cost_accounting/run.py matched --python /absolute/path/to/venv/bin/python -- --run-dir /absolute/path/to/parameters/formal --rhs-count 1 --arm-a atsolver_parameters --arm-b smac_parameters --output /absolute/path/to/work/s-cost.json
python experiments/cost_accounting/run.py generalization --python /absolute/path/to/venv/bin/python -- --run-dir /absolute/path/to/task7a/formal --arm-a atsolver_parameters --arm-b smac_parameters --output /absolute/path/to/work/task7a-cost.json
python experiments/cost_accounting/run.py generalization --python /absolute/path/to/venv/bin/python -- --run-dir /absolute/path/to/task7b/formal --arm-a knowledge_experience --arm-b knowledge --output /absolute/path/to/work/task7b-cost.json
```

For original E1/E5 use the exact arm and condition strings in the supplied archive; these placeholders deliberately do not invent those strings:

```bash
python experiments/cost_accounting/run.py historical --python /absolute/path/to/venv/bin/python -- --runs /absolute/path/to/runs.jsonl --replays /absolute/path/to/replays.jsonl --settings /absolute/path/to/settings.json --experiment E1 --arm-a ACTUAL_ATSOLVER_ARM --arm-b ACTUAL_BASELINE_ARM --condition-a ACTUAL_ATSOLVER_CONDITION --condition-b ACTUAL_BASELINE_CONDITION --normalized-output /absolute/path/to/work/e1-normalized.json --output /absolute/path/to/work/e1-cost.json
python experiments/cost_accounting/run.py rmw --python /absolute/path/to/venv/bin/python -- --input /absolute/path/to/private_run_metrics.csv --arm-a ACTUAL_ATSOLVER_ARM --arm-b ACTUAL_BASELINE_ARM --output /absolute/path/to/work/rmw.json
python experiments/cost_accounting/run.py e5-acquisition --python /absolute/path/to/venv/bin/python -- --probes /absolute/path/to/donor-probes.csv --replays /absolute/path/to/donor-replays.csv --output /absolute/path/to/work/e5-acquisition.json
python experiments/cost_accounting/run.py analyze --python /absolute/path/to/venv/bin/python -- --input /absolute/path/to/work/e1-normalized.json --output /absolute/path/to/work/e1-recomputed.json
```

`--input` for RMW can be repeated. Keep original arm names and failure cutoffs. A persistent-setup RHS projection is a different scenario: pass `--persistent-rhs-assumption` only with an explicit justified assumption, not as an automatic reinterpretation of repeated full deployments.

## Acquisition and retrieval

`development-export`, `development-audit`, `development-ledger-template` and `development-reuse` preserve the original fitting/provenance audit. The frozen bundle is supplied at `shared/implementations/extended/configs/rebuttal/rq3_m_control_bundle.json`; completed development campaigns and, for reuse, a completed cost ledger are additional inputs. Use `--runner-help` for the unchanged original flags.

`retrieval-timing` is optional local timing, not pure statistical reconstruction: it reloads the exact original corpus against stored Task7B query cards, performs no numerical solve or API request, and must not be confused with donor-discovery costs. The original E5 corpus is supplied and hash-checked by the implementation. `bank-ledger` generates a template whose missing entries must be filled from real acquisition records. A template is not an experimental result.

## Reproduction scope

Statistical reconstruction: supported with the external complete records. Numerical replay/new search: performed through the corresponding experiment entry, not this accounting entry. Do not run another search merely because an accounting field is absent. `--dry-run` and `--runner-help` inspect dispatch/help without doing the analysis.
