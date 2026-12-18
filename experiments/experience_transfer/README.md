# Task 7B: new-source experience transfer

## Purpose

Compare knowledge-only with knowledge plus retrieved experience on the ten fixed new-source matrices. Preserve the archived E5 retrieval rule, six proposals, 300 seconds per action, 2400-second workload budget and fixed-recipe target reference.

This wrapper retains the `original10` profile in `configs/rebuttal/task7_targets.json`. The separate Task 7A `new_source` wrapper now defaults to a six-matrix subset; that change does not alter this study's population or its ten-matrix summaries.

## Implementation map

All paths below are relative to `shared/implementations/extended`:

- `src/agentic_solver/cli/run_rebuttal_generalization.py`
- `src/agentic_solver/formal_protocol/rebuttal_generalization.py`
- `src/agentic_solver/formal_protocol/rebuttal_generalization_retrieval.py`
- `scripts/prepare_rebuttal_generalization_data.py`

Configuration and population specifications:

- `study/four_contributions_v3/plans/mechanism_rq1_matched_feedback.candidate.json`
- `study/four_contributions_v3/population/research_v1.population.candidate.json`
- `study/four_contributions_v3/population/suitesparse-manifest.csv`
- `configs/knowledge/student-v1.json`
- `configs/rebuttal/provider.openai.example.json`
- `configs/rebuttal/provider.gemini.example.json`
- `study/four_contributions_v3/population/development_v1.population.candidate.json`
- `configs/rebuttal/task7_targets.json`
- `configs/rebuttal/task7_e5/donor_catalog.csv`
- `configs/rebuttal/task7_e5/ranking_spec.json`
- `configs/rebuttal/task7_e5/fixed_recipes.json`

## Required inputs

The original frozen E5 v3 corpus is supplied at `configs/rebuttal/task7_e5/corpus.json` under the extended implementation root. The unchanged loader verifies SHA-256 `3d450ca79c1fc915625fec00b46ab17119dceebdc9520af6f5165e16c9491218`, 32 donors and all six outcome rows per donor. An arbitrary new corpus does not reproduce this protocol. The catalog/ranking/reference specifications are retained.

## Environment and safety

Use the extended implementation's isolated Python environment and pinned dependencies; native formal execution requires Linux, cgroup v2, and built HYPRE/native workers. See `shared/implementations/extended/README.md`. The two Python implementations must not be installed together in one environment. No experiment runs as part of repository reorganization. `run` calls a model only with the original explicit authorization flag; `replay` runs numerical solvers but does not call the model. Preserve existing outputs and use a new absolute output path when the original CLI refuses overwriting. Data, generated plans, results, checkpoints and API secrets remain local and untracked.

Run the commands from the repository root. Replace `/absolute/path/to/venv/bin/python`, `/absolute/path/to/work` and `/absolute/path/to/provider.json` with actual local paths. `--dry-run` previews the dispatch; `--runner-help` prints the original command's help without launching an experiment. Each wrapper changes only the working directory and dispatches to the original entry point. It does not change budgets, selection rules, arm definitions or acceptance tests.

## Prepare, run, replay and analyze

The following is an execution recipe, not a record that these commands were run during packaging. Create the external work directory first. Do not append a second `--study` or `--arms` to `prepare`; the registered defaults already preserve this study.

```bash
python experiments/experience_transfer/run.py prepare-inputs --python /absolute/path/to/venv/bin/python -- --output /absolute/path/to/work/experience_transfer/input-check.json
python experiments/experience_transfer/run.py prepare --python /absolute/path/to/venv/bin/python -- --provider-config /absolute/path/to/provider.json --output /absolute/path/to/work/experience_transfer/draft.json
python experiments/experience_transfer/run.py check --python /absolute/path/to/venv/bin/python -- --plan /absolute/path/to/work/experience_transfer/draft.json
python experiments/experience_transfer/run.py check-native --python /absolute/path/to/venv/bin/python -- --plan /absolute/path/to/work/experience_transfer/draft.json
python experiments/experience_transfer/run.py freeze --python /absolute/path/to/venv/bin/python -- --plan /absolute/path/to/work/experience_transfer/draft.json --output /absolute/path/to/work/experience_transfer/frozen.json
python experiments/experience_transfer/run.py run --python /absolute/path/to/venv/bin/python -- --plan /absolute/path/to/work/experience_transfer/frozen.json --output /absolute/path/to/work/experience_transfer/formal --kind formal --allow-live-api
python experiments/experience_transfer/run.py replay --python /absolute/path/to/venv/bin/python -- --plan /absolute/path/to/work/experience_transfer/frozen.json --output /absolute/path/to/work/experience_transfer/formal --kind formal
python experiments/experience_transfer/run.py reference --python /absolute/path/to/venv/bin/python -- --plan /absolute/path/to/work/experience_transfer/frozen.json --output /absolute/path/to/work/experience_transfer/formal --kind formal
python experiments/experience_transfer/run.py analyze --python /absolute/path/to/venv/bin/python -- --output /absolute/path/to/work/experience_transfer/formal
```

The summary is regenerated from the complete existing `formal` directory. Statistical reconstruction requires that directory, including manifest, search records and replay records; none of those results are bundled here. A fresh run requires the original numerical inputs and local API access. Numerical replay reuses selected configurations, not the API search, but still requires the matrices, native runtime and bound plan.
