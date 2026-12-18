# Task 1: six-proposal history and feedback ablation

## Purpose

Compare independent proposals, an attempted-configuration list, scalar outcomes, structured outcomes and the complete policy. The source preserves six proposals, 35 matrices, one model-search repetition per arm, and one warmup plus five measured replays.

## Implementation map

All paths below are relative to `shared/implementations/extended`:

- `src/agentic_solver/cli/run_rebuttal_six_slot.py`
- `src/agentic_solver/formal_protocol/rebuttal_feedback.py`
- `src/agentic_solver/formal_protocol/rebuttal_analysis.py`

Configuration and population specifications:

- `study/four_contributions_v3/plans/mechanism_rq1_matched_feedback.candidate.json`
- `study/four_contributions_v3/population/research_v1.population.candidate.json`
- `study/four_contributions_v3/population/suitesparse-manifest.csv`
- `configs/knowledge/student-v1.json`
- `configs/rebuttal/provider.openai.example.json`
- `configs/rebuttal/provider.gemini.example.json`

## Required inputs

Use the exact 29 SuiteSparse + six MFEM inputs. The input preparer verifies the original hashes. Prepare the included MFEM archive as described in `reproduction/README.md`, then pass its external absolute path to `--mfem-archive`. Set model, endpoint, prices and retry policy in an external provider JSON; API keys remain environment variables.

## Environment and safety

Use the extended implementation's isolated Python environment and pinned dependencies; native formal execution requires Linux, cgroup v2, and built HYPRE/native workers. See `shared/implementations/extended/README.md`. The two Python implementations must not be installed together in one environment. No experiment runs as part of repository reorganization. `run` calls a model only with the original explicit authorization flag; `replay` runs numerical solvers but does not call the model. Preserve existing outputs and use a new absolute output path when the original CLI refuses overwriting. Data, generated plans, results, checkpoints and API secrets remain local and untracked.

Run the commands from the repository root. Replace `/absolute/path/to/venv/bin/python`, `/absolute/path/to/work` and `/absolute/path/to/provider.json` with actual local paths. `--dry-run` previews the dispatch; `--runner-help` prints the original command's help without launching an experiment. Each wrapper changes only the working directory and dispatches to the original entry point. It does not change budgets, selection rules, arm definitions or acceptance tests.

## Prepare, run, replay and analyze

The following is an execution recipe, not a record that these commands were run during packaging. Create the external work directory first. Do not append a second `--study` or `--arms` to `prepare`; the registered defaults already preserve this study.

```bash
python experiments/history_ablation/run.py prepare-inputs --python /absolute/path/to/venv/bin/python -- --fetch --mfem-archive /absolute/path/to/exact-mfem.tar.gz --report /absolute/path/to/work/history_ablation/input-check.json
python experiments/history_ablation/run.py prepare --python /absolute/path/to/venv/bin/python -- --provider-config /absolute/path/to/provider.json --output /absolute/path/to/work/history_ablation/draft.json
python experiments/history_ablation/run.py check --python /absolute/path/to/venv/bin/python -- --plan /absolute/path/to/work/history_ablation/draft.json
python experiments/history_ablation/run.py check-native --python /absolute/path/to/venv/bin/python -- --plan /absolute/path/to/work/history_ablation/draft.json
python experiments/history_ablation/run.py freeze --python /absolute/path/to/venv/bin/python -- --plan /absolute/path/to/work/history_ablation/draft.json --output /absolute/path/to/work/history_ablation/frozen.json
python experiments/history_ablation/run.py run --python /absolute/path/to/venv/bin/python -- --plan /absolute/path/to/work/history_ablation/frozen.json --output /absolute/path/to/work/history_ablation/formal --kind formal --allow-live-api
python experiments/history_ablation/run.py replay --python /absolute/path/to/venv/bin/python -- --plan /absolute/path/to/work/history_ablation/frozen.json --output /absolute/path/to/work/history_ablation/formal --kind formal
python experiments/history_ablation/run.py analyze --python /absolute/path/to/venv/bin/python -- --output /absolute/path/to/work/history_ablation/formal
```

The summary is regenerated from the complete existing `formal` directory. Statistical reconstruction requires that directory, including manifest, search records and replay records; none of those results are bundled here. A fresh run requires the original numerical inputs and local API access. Numerical replay reuses selected configurations, not the API search, but still requires the matrices, native runtime and bound plan.
