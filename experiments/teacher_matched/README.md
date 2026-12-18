# Core five-preset multi-RHS comparison

## Study and implementation

This preserves `scripts/run_baselines.py` from the core implementation: 35 matrices, `K = 2, 8, 32` right-hand sides, one search repetition and three proposal/execution slots. The arms `restricted_atsolver`, `model_based`, `smac` and `random` choose among the same legal complete presets. The ATSolver arm alone calls a language model. This is the core runner's implementation; its records must not be mixed with another runner's records merely because the designs share a name.

Paths relative to `shared/implementations/core`:

- `scripts/run_baselines.py`: workloads, policies, allowed actions and summary.
- `src/atsolver/protocol/presets.py`: complete presets and proposal policies.
- `src/atsolver/protocol/m_controls.py`: frozen development-prior schema and model-based control.
- `src/atsolver/protocol/smac_search.py`: finite-preset SMAC adapter.
- `src/atsolver/experiment.py`: search and numerical replay.
- `configs/experiments/baselines_m.json`: experiment settings.
- `configs/populations/research35.json`, `configs/knowledge/knowledge.json`, `configs/providers/openai.json`: static inputs and provider settings.

## Required preparation and artifacts

Use a separate core Python environment with the `smac` dependency and the native Linux/cgroup runtime. Follow `shared/implementations/core/docs/IMPLEMENTATION_GUIDE.md` for installation. The required frozen development bundle and MFEM inputs are supplied; no API secrets are included.

Prepare the exact 35-matrix population after reconstructing the included MFEM archive and creating the local link at `shared/implementations/core/data/mfem_inputs.tar.gz`, as described in `reproduction/README.md`. `prepare-inputs` downloads or copies SuiteSparse files and unpacks that archive; it does not fit a model or produce a control bundle.

The required frozen `configs/m_control_bundle.json` is supplied under the core implementation with unchanged bytes. The original runner reads it for **all three non-SMAC arms**, including random and restricted ATSolver. This core runner has no fit-bundle command; no fitting is needed to use the supplied original artifact. SMAC itself does not read the bundle.

To place artifacts externally, copy the experiment JSON, set `control_bundle` to the artifact's absolute path, and use `--config /absolute/path/to/baselines_m.json` consistently. Configure the provider before binding an output directory. Keys remain environment variables; the ATSolver search additionally requires `--allow-live-api`.

## Run, replay and analyze

From the repository root, replace all example paths with actual absolute paths. These commands describe execution after the prerequisites above have been satisfied; packaging did not run them. `--dry-run` previews dispatch and `--runner-help` exposes the original CLI help.

```bash
python experiments/teacher_matched/run.py prepare-inputs --python /absolute/path/to/core-venv/bin/python -- --cache /absolute/path/to/suitesparse-cache
python experiments/teacher_matched/run.py run --python /absolute/path/to/core-venv/bin/python -- --config /absolute/path/to/baselines_m.json --output /absolute/path/to/work/teacher_matched --arms model_based smac random
python experiments/teacher_matched/run.py run --python /absolute/path/to/core-venv/bin/python -- --config /absolute/path/to/baselines_m.json --output /absolute/path/to/work/teacher_matched --arms restricted_atsolver --allow-live-api
python experiments/teacher_matched/run.py replay --python /absolute/path/to/core-venv/bin/python -- --config /absolute/path/to/baselines_m.json --output /absolute/path/to/work/teacher_matched
python experiments/teacher_matched/run.py analyze --python /absolute/path/to/core-venv/bin/python -- --config /absolute/path/to/baselines_m.json --output /absolute/path/to/work/teacher_matched
```

Omit `--cache` to download SuiteSparse files. `run` and `replay` accept `--arms ARM...` and `--limit N`; `analyze` summarizes the available records rather than applying those task filters. Preserve the original configuration/provider binding and use a new output directory for changed settings. Existing records are skipped rather than overwritten; inspect saved infrastructure errors before resuming.

## Statistical scope

The default replay comprises one warmup and five measured repeats. A stable selected configuration must pass every required replay. `analyze` combines saved search and replay records into `summary.json`, reporting accepted counts, replay-stable counts, the number of jointly stable workloads and same-preset pairs, and geometric-mean deployment ratios for each baseline and each `K`. Pairing and timing aggregation are implemented in `PresetBaselines.summarize`; they are not inferred from aggregate acceptance counts.

This source supports new searches and numerical replays with the documented inputs and environment. It supports statistics from existing records without rerunning searches. Saved runs for this companion study are not supplied; the separate historical E1/E2/E3/E5 archives are listed in `reproduction/README.md`. A fresh stochastic search is not guaranteed to reproduce historical numeric values.
