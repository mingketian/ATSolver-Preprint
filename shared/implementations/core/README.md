# Main ATSolver implementation

This implementation lives at `shared/implementations/core`. Paths and direct
commands below are relative to this directory. Repository-level experiment
entries are `experiments/main_table`, `experiments/teacher_matched` and
`experiments/related_operators`. The full implementation guide, including
provider setup and adding an experiment, is `docs/IMPLEMENTATION_GUIDE.md`.

## Core implementation

- `src/atsolver/protocol/`: typed proposals, public projection, action gates,
  feedback/diagnosis, lifecycle operations, and proposal/execution ledger.
- `src/atsolver/numerics/`: native HYPRE/SuperLU execution, resource enforcement,
  original-system residual verification, and workload/RHS acceptance.
- `src/atsolver/profiling/`: matrix features and structural/magnitude images.
- `src/atsolver/memory.py`: experience cards, retrieval, and parameter adaptation.
- `src/atsolver/experiment.py`: search records, replay, resumable experiments.

## Prepare the environment

Use Linux with cgroup v2, a delegated systemd user scope, Python 3.11+, CMake,
and a C/C++ compiler. From this directory:

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev,smac]'
bash scripts/build_native.sh --with-mfem
```

The build scripts fetch pinned HYPRE/SuperLU sources and MFEM 4.8. Build outputs
are not included. Provider configurations in `configs/providers/` read API keys
from the environment; a live search also requires `--allow-live-api`.

## Prepare the supplied fixed inputs

`configs/populations/research35.json` specifies the 35 inputs and their checksums.
`scripts/fetch_data.py` downloads the SuiteSparse inputs and expects a local
`data/mfem_inputs.tar.gz` for the six exact historical MFEM inputs. That archive
is supplied in verified parts under the repository's `reproduction/mfem_inputs/`.
Follow `reproduction/README.md` at the repository root to reconstruct it outside
the source tree and create the local archive link before fetching. MFEM assembly source is in `native/`; newly
assembled floating-point files may not match historical byte hashes.

`scripts/make_ind_problems.py` generates the related m6/m8 operators after the
native MFEM build. Neither these matrices nor frozen memory banks are included.

## Experiments

| Entry point | Search | Replay | Statistics | Additional inputs |
|---|---|---|---|---|
| `scripts/run_main_table.py` | `search` | `replay` | `summarize` | Research matrices; provider for LLM arms. This is the three-proposal main-table design. |
| `scripts/run_baselines.py` | `search` | `replay` | `summarize` | Research matrices and supplied `configs/m_control_bundle.json`; same five complete presets. |
| `scripts/run_memory.py` | `search` | `replay` | `summarize` | Generated m6/m8 inputs; source searches and memory banks for memory-on groups. |

For every numerical execution, use `scripts/with_cgroup.sh`:

```bash
bash scripts/with_cgroup.sh .venv/bin/python scripts/run_main_table.py search \
  --output outputs/main_table --arms fixed_gmres_amg
.venv/bin/python scripts/run_main_table.py summarize --output outputs/main_table
```

The example performs numerical work; it is not an installation check. Add
`--allow-live-api` only for an explicitly selected LLM search.

For memory acquisition, first copy `configs/experiments/memory_ind.json` to a
local configuration and set both intended bank paths to their final absolute
locations in `groups` and `retrieval_only`. Configure the provider at this point
too. The bank files need not exist for the `exp1` source group. Use this unchanged
configuration for source searches, bank construction and target searches:

```bash
bash scripts/with_cgroup.sh .venv/bin/python scripts/run_memory.py search \
  --config /absolute/path/to/memory_ind.json \
  --output /absolute/path/to/work/memory --groups exp1 --allow-live-api
.venv/bin/python scripts/run_memory.py build-memory \
  --config /absolute/path/to/memory_ind.json --output /absolute/path/to/work/memory \
  --searches exp1-m6-r0 exp1-m6-r1 exp1-m6-r2 \
  --bank /absolute/path/to/work/bank_m6.json
```

Replace the example paths and select eligible completed source-task names; the
unchanged-incumbent timing baseline requires verified incumbents in its cards.
Build the analogous m8 bank at the path already declared in the same configuration
before running memory-on groups. Do not change configuration after the output
directory has been bound; changed settings require a new directory. A newly
generated bank is a new artifact, not the omitted historical frozen bank. Keep
all source acquisition costs in the ledger, including attempts not retained in
the bank. Every memory phase checks the exact matrix/RHS files, including
`build-memory`, `summarize` and `prompt`.

Use `--help` on each entry point for phase-specific flags. Replay consumes saved
selected configurations; summaries consume saved records. Neither can recreate
the historical record set from source code alone.
