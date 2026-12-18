# Related-operator experience acquisition and transfer

## Study and implementation

This core study uses two generated indefinite 3D convection-diffusion-reaction operators, m6 and m8, with 250,047 unknowns, six proposals per search and three searches per condition. It measures related-operator adaptation, not broad unseen-family generalization or the historical E5 study.

Paths relative to `shared/implementations/core`:

- `scripts/run_memory.py`: source acquisition, experience conditions, timing pass and summary.
- `scripts/make_ind_problems.py`: deterministic input generation and hash checking.
- `src/atsolver/memory.py`: experience-card construction and tunable-parameter prompts.
- `src/atsolver/experiment.py`: search execution and records.
- `configs/experiments/memory_ind.json`: operator/RHS hashes, group definitions and references.
- `configs/knowledge/knowledge.json`, `configs/providers/anthropic.json`: knowledge and provider settings.

| Group | Target and information |
|---|---|
| `exp1` | m6 and m8 source searches without experience |
| `exp2a_off` | New RHS of m6 and m8, without experience |
| `exp2a_mem` | The same new RHS targets, with the matching source bank |
| `exp2b` | m8 source bank transferred to m6 |
| `exp2c` | m6 source bank transferred to m8 |

The case identifiers are `m6`, `m8`, `m6r1` and `m8r1`.

## Prepare inputs and an unchanged local configuration

Use the core Python environment and native Linux/cgroup runtime. First build the MFEM assembler with `bash scripts/build_native.sh --with-mfem` from `shared/implementations/core`, following `docs/IMPLEMENTATION_GUIDE.md` there. `prepare-inputs` runs the generator and checks its fixed hashes. It accepts `--assembler /absolute/path/to/assembler` and `--output /absolute/path/to/input-directory`; when using a custom output, update the corresponding matrix/RHS paths in the local configuration without changing their expected hashes.

The historical `configs/memory/bank_m6.json` and `bank_m8.json` are not part of the supplied E1/E2/E3/E5 archives. New banks can be constructed from new source searches. They are new artifacts, not byte-identical replacements for the omitted banks.

Before the first search, copy `configs/experiments/memory_ind.json` to an external local configuration. Set the provider and both intended bank paths to their final absolute locations. Update bank references in **both** `groups` and the keys of `retrieval_only`. Those bank files need not exist for `exp1` or `exp2a_off`; they must exist before memory-on searches and the timing pass. Keep this configuration unchanged for all phases using the same output directory, because the runner binds the configuration/provider on first use.

## Run sequence

From the repository root, substitute actual absolute paths. `--dry-run` previews dispatch; `--runner-help` prints original phase help. No experiment was executed during packaging.

```bash
python experiments/related_operators/run.py prepare-inputs --python /absolute/path/to/core-venv/bin/python
python experiments/related_operators/run.py run --python /absolute/path/to/core-venv/bin/python -- --config /absolute/path/to/memory_ind.json --output /absolute/path/to/work/related_operators --groups exp1 exp2a_off --allow-live-api
```

Inspect the completed source searches before constructing banks. `--searches` names directories under the specified output's `tasks/`, not arbitrary input paths. For example, after obtaining the required eligible source runs:

```bash
python experiments/related_operators/run.py build-memory --python /absolute/path/to/core-venv/bin/python -- --config /absolute/path/to/memory_ind.json --output /absolute/path/to/work/related_operators --searches exp1-m6-r0 exp1-m6-r1 exp1-m6-r2 --bank /absolute/path/to/work/bank_m6.json
python experiments/related_operators/run.py build-memory --python /absolute/path/to/core-venv/bin/python -- --config /absolute/path/to/memory_ind.json --output /absolute/path/to/work/related_operators --searches SOURCE_TASK_M8_1 SOURCE_TASK_M8_2 --bank /absolute/path/to/work/bank_m8.json
```

Replace the capitalized task names with actual completed source-task names, such as `exp1-m8-r0`. The example does not prescribe a successful outcome or a fixed membership for a newly built bank. Record the source-selection rule and selected task names. The unchanged-incumbent replay requires every included card to have a verified incumbent; source attempts not retained in the bank still belong in acquisition-cost accounting. An infrastructure-failed search without a numerical result is not a usable source record.

After both banks exist at the paths declared before the source search:

```bash
python experiments/related_operators/run.py run --python /absolute/path/to/core-venv/bin/python -- --config /absolute/path/to/memory_ind.json --output /absolute/path/to/work/related_operators --groups exp2a_mem exp2b exp2c --allow-live-api
python experiments/related_operators/run.py replay --python /absolute/path/to/core-venv/bin/python -- --config /absolute/path/to/memory_ind.json --output /absolute/path/to/work/related_operators
python experiments/related_operators/run.py analyze --python /absolute/path/to/core-venv/bin/python -- --config /absolute/path/to/memory_ind.json --output /absolute/path/to/work/related_operators
python experiments/related_operators/run.py prompt --python /absolute/path/to/core-venv/bin/python -- --config /absolute/path/to/memory_ind.json --case m8 --memory /absolute/path/to/work/bank_m6.json
```

`run` accepts `--groups GROUP...` and `--limit N`; other phases do not use those filters. Every phase except `prompt` requires `--output`. The original CLI checks the exact matrix/RHS files for **every** phase, including `build-memory`, `analyze` and `prompt`; these phases do not call numerical solvers or APIs, but they are not independent of the numerical input files.

## Replay and summary

The timing pass includes reference configurations, selected configurations and unchanged retrieved incumbents in one shuffled pass. Its default is one warmup plus three measured repeats; after two consistent numerical failures, remaining repeats for that item are skipped by the original runner. `summary.json` reports reference timings, per-search outcomes, target attainment by condition, selected-configuration deployment medians and retrieval-only timings. These are reconstructed from complete local search/replay records and banks, none of which are shipped.

Existing search and timing records are preserved. A new configuration/provider requires a new output directory; an existing infrastructure-error search is not silently retried. Keep matrices, generated banks, provider logs, outputs and all secrets local and untracked. Charge each real source execution once when analyzing acquisition costs, including attempts excluded from the final bank.
