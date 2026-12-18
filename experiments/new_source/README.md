# Task 7A: selected six-matrix new-source panel

## Purpose

Compare ATSolver, list-only parameter search and SMAC on six matrices: Hohn `fd12` and `sinc15`, vanHeukelum `cage9` and `cage10`, and VDOL `dynamicSoaringProblem_8` and `freeFlyingRobot_16`. The `subset6` profile retains the domain, six-proposal budget and Task 3B resource limits.

This subset was selected after the original ten-matrix study. The unchanged `original10` manifest remains available for that population; published ten-matrix summaries are not six-matrix results. Prepare a new plan and output directory for `subset6`, and compute any reported subset statistics separately. No experiment or statistical recomputation was performed by this configuration update.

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
- `configs/rebuttal/task7_targets_subset6.json`
- `configs/rebuttal/task7_e5/donor_catalog.csv`
- `configs/rebuttal/task7_e5/ranking_spec.json`
- `configs/rebuttal/task7_e5/fixed_recipes.json`

## Required inputs

The six public matrix files in the selected profile are downloaded from the declared SuiteSparse mirrors and checked against their unchanged hashes. The donor catalog is needed for source-isolation checks. Although the 7A arms do not retrieve experience, the shared validator also loads the archived E5 corpus for both 7A and 7B. The exact corpus is supplied at `configs/rebuttal/task7_e5/corpus.json` under the extended implementation root (SHA-256 `3d450ca79c1fc915625fec00b46ab17119dceebdc9520af6f5165e16c9491218`). All donor outcomes and source-isolation checks remain intact. Provider configuration and native solver builds are local prerequisites.

## Environment and safety

Use the extended implementation's isolated Python environment and pinned dependencies; native formal execution requires Linux, cgroup v2, and built HYPRE/native workers. See `shared/implementations/extended/README.md`. The two Python implementations must not be installed together in one environment. No experiment runs as part of repository reorganization. `run` calls a model only with the original explicit authorization flag; `replay` runs numerical solvers but does not call the model. Preserve existing outputs and use a new absolute output path when the original CLI refuses overwriting. Data, generated plans, results, checkpoints and API secrets remain local and untracked.

Run the commands from the repository root. Replace `/absolute/path/to/venv/bin/python`, `/absolute/path/to/work` and `/absolute/path/to/provider.json` with actual local paths. `--dry-run` previews the dispatch; `--runner-help` prints the original command's help without launching an experiment. Each wrapper changes only the working directory and dispatches to the original entry point. It does not change budgets, selection rules, arm definitions or acceptance tests.

## Prepare, run, replay and analyze

The following is an execution recipe, not a record that these commands were run during packaging. Create a new external work directory first. The wrapper supplies `--target-panel subset6` for `prepare`, `prepare-inputs` and `verify-inputs`; subsequent phases read the panel from the plan. Do not append a second `--study` or `--arms` to `prepare`.

```bash
python experiments/new_source/run.py prepare-inputs --python /absolute/path/to/venv/bin/python -- --output /absolute/path/to/work/new_source/input-check.json
python experiments/new_source/run.py prepare --python /absolute/path/to/venv/bin/python -- --provider-config /absolute/path/to/provider.json --output /absolute/path/to/work/new_source/draft.json
python experiments/new_source/run.py check --python /absolute/path/to/venv/bin/python -- --plan /absolute/path/to/work/new_source/draft.json
python experiments/new_source/run.py check-native --python /absolute/path/to/venv/bin/python -- --plan /absolute/path/to/work/new_source/draft.json
python experiments/new_source/run.py freeze --python /absolute/path/to/venv/bin/python -- --plan /absolute/path/to/work/new_source/draft.json --output /absolute/path/to/work/new_source/frozen.json
python experiments/new_source/run.py run --python /absolute/path/to/venv/bin/python -- --plan /absolute/path/to/work/new_source/frozen.json --output /absolute/path/to/work/new_source/formal --kind formal --allow-live-api
python experiments/new_source/run.py replay --python /absolute/path/to/venv/bin/python -- --plan /absolute/path/to/work/new_source/frozen.json --output /absolute/path/to/work/new_source/formal --kind formal
python experiments/new_source/run.py analyze --python /absolute/path/to/venv/bin/python -- --output /absolute/path/to/work/new_source/formal
```

To deliberately select the original ten-matrix profile, append `--target-panel original10` after `--` for `prepare`, `prepare-inputs` and `verify-inputs`. The final supplied option overrides the wrapper default, for example:

```bash
python experiments/new_source/run.py prepare --python /absolute/path/to/venv/bin/python -- --target-panel original10 --provider-config /absolute/path/to/provider.json --output /absolute/path/to/work/new_source_original10/draft.json
```

The direct shared CLI defaults to `original10`, as does the separate `experience_transfer` wrapper. Plan hashes bind the selected panel; retain separate output directories for the two profiles.

The summary is regenerated from the complete existing `formal` directory. Statistical reconstruction requires that directory, including manifest, search records and replay records; none of those results are bundled here. A fresh run requires the original numerical inputs and local API access. Numerical replay reuses selected configurations, not the API search, but still requires the matrices, native runtime and bound plan.
