# Tasks 2A + 3A: matched five-preset selection

## Purpose

Compare restricted ATSolver, the fitted model-based selector, standard SMAC and random over identical complete presets at K=2,8,32. Each search retains the three-proposal/execution budget; the launcher fixes all four original arms rather than silently using only the default pair.

## Implementation map

All paths below are relative to `shared/implementations/extended`:

- `src/agentic_solver/cli/run_rebuttal_matched.py`
- `src/agentic_solver/formal_protocol/rebuttal_portfolio.py`
- `src/agentic_solver/formal_protocol/rebuttal_smac.py`
- `src/agentic_solver/formal_protocol/rq3_m_controls.py`
- `scripts/prepare_final_rq3_m_control_assets.py`

Configuration and population specifications:

- `study/four_contributions_v3/plans/mechanism_rq1_matched_feedback.candidate.json`
- `study/four_contributions_v3/population/research_v1.population.candidate.json`
- `study/four_contributions_v3/population/suitesparse-manifest.csv`
- `configs/knowledge/student-v1.json`
- `configs/rebuttal/provider.openai.example.json`
- `configs/rebuttal/provider.gemini.example.json`
- `study/four_contributions_v3/plans/mechanism_rq3_m_amortization.candidate.json`
- `study/four_contributions_v3/plans/rq3_m_control_calibration.candidate.json`

## Required inputs

In addition to the exact 35 matrices and provider configuration, this comparison requires its frozen development control bundle, now supplied at `shared/implementations/extended/configs/rebuttal/rq3_m_control_bundle.json`. Use this file's absolute path for `--control-bundle` below. The exact MFEM archive is supplied through `reproduction/README.md`. Existing artifact/provenance checks remain unchanged.

## Environment and safety

Use the extended implementation's isolated Python environment and pinned dependencies; native formal execution requires Linux, cgroup v2, and built HYPRE/native workers. See `shared/implementations/extended/README.md`. The two Python implementations must not be installed together in one environment. No experiment runs as part of repository reorganization. `run` calls a model only with the original explicit authorization flag; `replay` runs numerical solvers but does not call the model. Preserve existing outputs and use a new absolute output path when the original CLI refuses overwriting. Data, generated plans, results, checkpoints and API secrets remain local and untracked.

Run the commands from the repository root. Replace `/absolute/path/to/venv/bin/python`, `/absolute/path/to/work` and `/absolute/path/to/provider.json` with actual local paths. `--dry-run` previews the dispatch; `--runner-help` prints the original command's help without launching an experiment. Each wrapper changes only the working directory and dispatches to the original entry point. It does not change budgets, selection rules, arm definitions or acceptance tests.

## Prepare, run, replay and analyze

The following is an execution recipe, not a record that these commands were run during packaging. Create the external work directory first. Do not append a second `--study` or `--arms` to `prepare`; the registered defaults already preserve this study.

```bash
python experiments/matched_presets/run.py prepare-inputs --python /absolute/path/to/venv/bin/python -- --fetch --mfem-archive /absolute/path/to/exact-mfem.tar.gz --report /absolute/path/to/work/matched_presets/input-check.json
python experiments/matched_presets/run.py prepare --python /absolute/path/to/venv/bin/python -- --provider-config /absolute/path/to/provider.json --control-bundle /absolute/path/to/control_bundle.json --output /absolute/path/to/work/matched_presets/draft.json
python experiments/matched_presets/run.py check --python /absolute/path/to/venv/bin/python -- --plan /absolute/path/to/work/matched_presets/draft.json
python experiments/matched_presets/run.py check-native --python /absolute/path/to/venv/bin/python -- --plan /absolute/path/to/work/matched_presets/draft.json
python experiments/matched_presets/run.py freeze --python /absolute/path/to/venv/bin/python -- --plan /absolute/path/to/work/matched_presets/draft.json --output /absolute/path/to/work/matched_presets/frozen.json
python experiments/matched_presets/run.py run --python /absolute/path/to/venv/bin/python -- --plan /absolute/path/to/work/matched_presets/frozen.json --output /absolute/path/to/work/matched_presets/formal --kind formal --allow-live-api
python experiments/matched_presets/run.py replay --python /absolute/path/to/venv/bin/python -- --plan /absolute/path/to/work/matched_presets/frozen.json --output /absolute/path/to/work/matched_presets/formal --kind formal
python experiments/matched_presets/run.py analyze --python /absolute/path/to/venv/bin/python -- --output /absolute/path/to/work/matched_presets/formal
```

The summary is regenerated from the complete existing `formal` directory. Statistical reconstruction requires that directory, including manifest, search records and replay records; none of those results are bundled here. A fresh run requires the original numerical inputs and local API access. Numerical replay reuses selected configurations, not the API search, but still requires the matrices, native runtime and bound plan.

## Development-control preparation

The retained fitter is `scripts/prepare_final_rq3_m_control_assets.py`. It consumes a frozen development `--source-plan`, complete `--source-campaign-root`, frozen `--source-population`, and the matching `--primary-template`, and writes `--output-bundle` plus `--output-plan`. All source observations must come from the disjoint development population and use the same implementation binding. Fitting a new bundle is a separate calibration study, not required to use the supplied frozen bundle. `agentic_solver.cli.analyze_rebuttal_development` audits its provenance and preparation costs.
