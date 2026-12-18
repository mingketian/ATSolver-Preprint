# Task 3B: bounded joint parameter tuning

## Purpose

Compare ATSolver and standard SMAC in the shared bounded iterative parameter domain. Preserve six proposals, 120 seconds per action, a 900-second numerical workload budget, one search repetition, and independent replay. This is not the five-preset multiple-RHS study.

## Implementation map

All paths below are relative to `shared/implementations/extended`:

- `src/agentic_solver/cli/run_rebuttal_matched.py`
- `src/agentic_solver/formal_protocol/rebuttal_smac.py`
- `src/agentic_solver/formal_protocol/rebuttal_portfolio.py`

Configuration and population specifications:

- `study/four_contributions_v3/plans/mechanism_rq1_matched_feedback.candidate.json`
- `study/four_contributions_v3/population/research_v1.population.candidate.json`
- `study/four_contributions_v3/population/suitesparse-manifest.csv`
- `configs/knowledge/student-v1.json`
- `configs/rebuttal/provider.openai.example.json`
- `configs/rebuttal/provider.gemini.example.json`

## Required inputs

Prepare the same exact 35 matrices and external provider configuration. This study does not use the model-based development bundle. Parameter names, conditional legality and allowed values are defined by parameter_domain_spec() in rebuttal_smac.py.

## Environment and safety

Use the extended implementation's isolated Python environment and pinned dependencies; native formal execution requires Linux, cgroup v2, and built HYPRE/native workers. See `shared/implementations/extended/README.md`. The two Python implementations must not be installed together in one environment. No experiment runs as part of repository reorganization. `run` calls a model only with the original explicit authorization flag; `replay` runs numerical solvers but does not call the model. Preserve existing outputs and use a new absolute output path when the original CLI refuses overwriting. Data, generated plans, results, checkpoints and API secrets remain local and untracked.

Run the commands from the repository root. Replace `/absolute/path/to/venv/bin/python`, `/absolute/path/to/work` and `/absolute/path/to/provider.json` with actual local paths. `--dry-run` previews the dispatch; `--runner-help` prints the original command's help without launching an experiment. Each wrapper changes only the working directory and dispatches to the original entry point. It does not change budgets, selection rules, arm definitions or acceptance tests.

## Prepare, run, replay and analyze

The following is an execution recipe, not a record that these commands were run during packaging. Create the external work directory first. Do not append a second `--study` or `--arms` to `prepare`; the registered defaults already preserve this study.

```bash
python experiments/bounded_tuning/run.py prepare-inputs --python /absolute/path/to/venv/bin/python -- --fetch --mfem-archive /absolute/path/to/exact-mfem.tar.gz --report /absolute/path/to/work/bounded_tuning/input-check.json
python experiments/bounded_tuning/run.py prepare --python /absolute/path/to/venv/bin/python -- --provider-config /absolute/path/to/provider.json --output /absolute/path/to/work/bounded_tuning/draft.json
python experiments/bounded_tuning/run.py check --python /absolute/path/to/venv/bin/python -- --plan /absolute/path/to/work/bounded_tuning/draft.json
python experiments/bounded_tuning/run.py check-native --python /absolute/path/to/venv/bin/python -- --plan /absolute/path/to/work/bounded_tuning/draft.json
python experiments/bounded_tuning/run.py freeze --python /absolute/path/to/venv/bin/python -- --plan /absolute/path/to/work/bounded_tuning/draft.json --output /absolute/path/to/work/bounded_tuning/frozen.json
python experiments/bounded_tuning/run.py run --python /absolute/path/to/venv/bin/python -- --plan /absolute/path/to/work/bounded_tuning/frozen.json --output /absolute/path/to/work/bounded_tuning/formal --kind formal --allow-live-api
python experiments/bounded_tuning/run.py replay --python /absolute/path/to/venv/bin/python -- --plan /absolute/path/to/work/bounded_tuning/frozen.json --output /absolute/path/to/work/bounded_tuning/formal --kind formal
python experiments/bounded_tuning/run.py analyze --python /absolute/path/to/venv/bin/python -- --output /absolute/path/to/work/bounded_tuning/formal
```

The summary is regenerated from the complete existing `formal` directory. Statistical reconstruction requires that directory, including manifest, search records and replay records; none of those results are bundled here. A fresh run requires the original numerical inputs and local API access. Numerical replay reuses selected configurations, not the API search, but still requires the matrices, native runtime and bound plan.
