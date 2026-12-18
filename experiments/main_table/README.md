# Three-proposal main-table comparison

## Study and implementation

This entry preserves the core implementation's main-table design: 35 matrices, three model-search repetitions, and six policies. The fixed-default and one-shot policies use one proposal; independent Best-of-3 and ATSolver use three proposals. It is not the historical six-proposal E1 experiment or the new six-proposal feedback ablation.

All implementation paths below are relative to `shared/implementations/core`:

- `scripts/run_main_table.py`: study definition and summary.
- `src/atsolver/experiment.py`: search, selection records, resumption and replay.
- `src/atsolver/policies.py`: policy and budget definitions.
- `configs/experiments/main_table.json`: arms, three repetitions and replay settings.
- `configs/populations/research35.json`: population and input hashes.

The six arm names are `fixed_gmres_amg`, `direct_one_shot`, `expert_one_shot`, `direct_best_of_3`, `expert_best_of_3`, and `atsolver`.

## Prepare

Install the core implementation in its own environment as described in `shared/implementations/core/README.md` and `shared/implementations/core/docs/IMPLEMENTATION_GUIDE.md`. Native execution requires Linux, delegated cgroup v2, HYPRE and SuperLU. Build steps are not experiment results and are not performed by the wrapper.

The exact six MFEM inputs are supplied in verified archive parts. Follow `reproduction/README.md` to reconstruct the archive outside the source tree and link it at `shared/implementations/core/data/mfem_inputs.tar.gz` before `prepare-inputs`. The original fetch script always reads that archive. It accepts `--cache /absolute/path/to/suitesparse-cache` for local `<group>/<name>.mat` files, or downloads the 29 SuiteSparse inputs. Input hashes must match the population.

Set the provider model and reasoning settings in a local experiment/provider configuration. A copied experiment JSON may be passed with `--config /absolute/path/to/main_table.json`; keep all referenced files available, using absolute paths for external resources. API keys are environment variables only. No live calls occur without the explicit flag below.

## Run, replay and analyze

Run these commands from the repository root, replacing the Python and work paths with actual absolute paths. `--dry-run` previews a command; `--runner-help` prints original CLI help. The wrapper only dispatches the original script from the core implementation directory.

```bash
python experiments/main_table/run.py prepare-inputs --python /absolute/path/to/core-venv/bin/python -- --cache /absolute/path/to/suitesparse-cache
python experiments/main_table/run.py run --python /absolute/path/to/core-venv/bin/python -- --output /absolute/path/to/work/main_table --arms fixed_gmres_amg
python experiments/main_table/run.py run --python /absolute/path/to/core-venv/bin/python -- --output /absolute/path/to/work/main_table --allow-live-api
python experiments/main_table/run.py replay --python /absolute/path/to/core-venv/bin/python -- --output /absolute/path/to/work/main_table
python experiments/main_table/run.py analyze --python /absolute/path/to/core-venv/bin/python -- --output /absolute/path/to/work/main_table
```

Omit `--cache` when downloading the SuiteSparse inputs. Search and replay accept `--arms ARM...` and `--limit N` for explicitly selected tasks. Use the same `--config` on every phase if not using the default. An output directory is bound to its configuration and provider; changed settings require a new directory. Existing search/replay records are preserved, not overwritten. Inspect recorded infrastructure errors before resuming; existence of a search file causes that task to be skipped.

## What is reconstructed

`analyze` writes `summary.json` from `tasks/*/search.json`: acceptance, restricted mean numerical work to first acceptance with a 180-second horizon, median search time and paired deployment reductions against the two Best-of-3 policies. Deployment values are `online_selected_deployment_time_sec` from the search records, aggregated over paired repetitions and then matrices. This summary does not consume independent replay records.

`replay` separately writes one warmup and five measured re-executions for accepted selected configurations. It requires saved searches, exact numerical inputs and the native runtime, but no API calls. Statistical reconstruction requires the original records and matching configuration; source code alone does not regenerate historical results. Data, outputs, provider logs, caches and secrets remain local and untracked.
