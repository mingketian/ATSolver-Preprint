# ATSolver implementation guide

This guide preserves the core implementation's design, installation, experiment and extension instructions. All paths and direct commands below are relative to `shared/implementations/core`. For repository-level dispatch, use the corresponding `experiments/` entry. No commands in this guide were run during packaging.

The release supplies the original `configs/m_control_bundle.json` and the exact MFEM archive through the repository-level `reproduction/` guide, together with the historical records listed there. The supplementary `configs/memory/bank_m6.json` and `configs/memory/bank_m8.json` are not included. Their runtime roles are documented below; they must not be mistaken for missing implementation modules.

ATSolver tunes sparse linear solvers with a language model and numerical feedback. The model proposes one typed
solver configuration per call (Krylov method, preconditioner, parameters, setup lifecycle). Trusted code checks
the proposal against the workload contract, runs it in an isolated worker on pinned HYPRE 3.1.0 or serial
SuperLU 7.0.0, verifies the true residual of the original system, and returns bounded diagnostic feedback for the
next proposal. The model never runs code and never sees matrix identities.

## Layout

```
configs/
  experiments/           one JSON file per experiment
  populations/           the 35-matrix research population
  providers/             openai.json, anthropic.json, gemini.json
  knowledge/             the frozen knowledge base
  memory/                expected local bank paths; frozen experience artifacts are not bundled
  m_control_bundle.json  supplied original fitted development prior
data/                    local input location; link the supplied MFEM archive here
native/                  C/C++ sources: HYPRE driver, SuperLU session, resource launcher, MFEM assemblers
scripts/
  build_native.sh        fetch pinned HYPRE/SuperLU (and MFEM) and build the native tools
  fetch_data.py          download SuiteSparse matrices, unpack MFEM inputs, verify SHA-256
  make_ind_problems.py   generate the two indefinite 3D CDR problems of the memory study
  with_cgroup.sh         run a command in a delegated cgroup-v2 scope (required for every run)
  run_main_table.py      matched-proposal comparison (Table 1)
  run_baselines.py       five-preset multi-RHS comparison with model-based search, SMAC and random
  run_memory.py          experience-memory study
src/atsolver/
  experiment.py          generic experiment runner (search, replay, records)
  policies.py            fixed default, one-shot, independent best-of-N and ATSolver policies
  memory.py              experience cards, memory banks, tunable-parameter prompt
  protocol/              proposer, projector, policy gate, runtime, feedback, schemas
  numerics/              trusted native execution, verification and resource guard
  providers/             OpenAI, Anthropic and Gemini clients
  benchmark/             matrix inputs: SuiteSparse and MFEM loaders, seeded right-hand sides
  profiling/             public matrix features and the four rendered matrix images
tests/
```

## Requirements

- Linux with cgroup v2 and a systemd user session (`systemd-run --user`), for kernel-enforced memory accounting.
- Python 3.11 or newer, CMake 3.20 or newer, a C/C++17 compiler, git, and network access for pinned sources and data.

## Installation

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[smac,dev]'
bash scripts/build_native.sh --with-mfem
# Prepare and link the supplied data/mfem_inputs.tar.gz before this step.
.venv/bin/python scripts/fetch_data.py
.venv/bin/python scripts/make_ind_problems.py
# Full tests also require the original frozen banks for their artifact checks.
.venv/bin/python -m pytest -q -k 'not test_memory_design_and_banks'
```

`build_native.sh` builds HYPRE and SuperLU single-threaded, without MPI, OpenMP or vendor BLAS. `--with-mfem`
also builds the MFEM 4.8 assemblers, which are needed only by `make_ind_problems.py`; that script prints a SHA-256
check for every generated file. The SuiteSparse download is about 100 MB and the two generated problems take
about 500 MB.

The fetch script accepts `--population` and `--cache`, but always opens `data/mfem_inputs.tar.gz` after processing SuiteSparse inputs. It has no source-only shortcut for the six exact MFEM inputs. `make_ind_problems.py` instead generates the separate related-operator m6/m8 inputs and accepts `--assembler` and `--output`; its file hashes must pass before the memory study can run. The omitted frozen banks are needed specifically by `test_memory_design_and_banks`, whose hashes cannot be satisfied by an arbitrary newly generated bank.

## Language-model providers

Only the official OpenAI, Anthropic and Gemini APIs are supported. Requests go directly to `api.openai.com`,
`api.anthropic.com` and `generativelanguage.googleapis.com`; the endpoint is fixed in code and cannot be
redirected. Keys are read from the environment only:

| provider | configuration | key |
|---|---|---|
| OpenAI | `configs/providers/openai.json` | `OPENAI_API_KEY` |
| Anthropic | `configs/providers/anthropic.json` | `ANTHROPIC_API_KEY` |
| Gemini | `configs/providers/gemini.json` | `GEMINI_API_KEY` |

A model call needs both the key and `--allow-live-api`. To change the model, edit `model_id` and the reasoning
setting in the provider file, or point the experiment's `provider` field to another file. Every request and
response is written to `provider_audit.jsonl` next to the search record.

## Running experiments

Every command that executes a solver runs inside `scripts/with_cgroup.sh`; outside it, memory use cannot be
certified and every execution is rejected. Each runner has three commands: `search` (one search per task,
resumable), `replay` (one warm-up plus measured re-executions of every selected configuration, no model calls)
and `summarize`. For the main-table and five-preset runners, `--arms` and `--limit` select search or replay tasks. The memory runner instead uses `--groups` and `--limit` for search, and also provides `build-memory` and `prompt` commands.

```bash
RUN="bash scripts/with_cgroup.sh .venv/bin/python"
```

**Matched-proposal comparison (Table 1).** 35 matrices, 3 repetitions and six policies: fixed GMRES+AMG, direct
and expert-guided one-shot, direct and expert-guided best-of-3, and ATSolver, with a three-proposal budget.

```bash
$RUN scripts/run_main_table.py search --output outputs/main_table --arms fixed_gmres_amg
$RUN scripts/run_main_table.py search --output outputs/main_table --allow-live-api
.venv/bin/python scripts/run_main_table.py summarize --output outputs/main_table
```

The summary reports acceptance, restricted mean numerical work to first acceptance (180 s horizon), median
search time, and the paired deployment reduction of ATSolver against both best-of-3 policies. Its summary reads the online selected-configuration deployment times in search records, not the separate replay records. The `replay` command is available and writes one warmup plus five measured re-executions, but does not change that summary's timing definition. This is the three-proposal main-table design, not the historical six-proposal E1 runtime.

**Five-preset multi-RHS comparison.** The same 35 matrices with K = 2, 8 and 32 right-hand sides. ATSolver
restricted to five complete presets is compared with model-based search (frozen development prior), SMAC 2.4
and random search, each with three proposals. Only the ATSolver arm calls a model.

The original `configs/m_control_bundle.json` is supplied; alternatively, point the experiment's `control_bundle` field to an external copy's absolute path. The artifact contains the fitted development prior. The current runner reads it for model-based, random and restricted ATSolver arms; SMAC does not read it. This core implementation has no command to fit a replacement bundle. A replacement generated by a separate development procedure must satisfy the schema and portfolio/provenance checks before it is used.

```bash
$RUN scripts/run_baselines.py search --output outputs/baselines --arms model_based smac random
$RUN scripts/run_baselines.py search --output outputs/baselines --arms restricted_atsolver --allow-live-api
$RUN scripts/run_baselines.py replay --output outputs/baselines
.venv/bin/python scripts/run_baselines.py summarize --output outputs/baselines
```

The summary gives, per K, the accepted and replay-stable counts of every arm and the geometric-mean deployment
ratio of ATSolver against each baseline on jointly stable workloads.

**Experience memory.** Two indefinite 3D convection-diffusion-reaction problems (m = 6 and m = 8, n = 250047),
six proposals per search, three searches per cell. `exp1` runs without memory. `exp2a_mem` and `exp2a_off`
solve a new right-hand side of the same matrix with and without the matching bank. `exp2b` and `exp2c` transfer
the bank of one problem to the other. The configuration names frozen-bank paths in `configs/memory/`, but the banks are not bundled. `build-memory` constructs new banks from finished source searches. New searches produce new artifacts; this is not a claim to recreate omitted historical bank bytes.

```bash
$RUN scripts/run_memory.py search --output outputs/memory --groups exp1 --allow-live-api
$RUN scripts/run_memory.py build-memory --output outputs/memory \
    --searches exp1-m6-r0 exp1-m6-r1 exp1-m6-r2 --bank configs/memory/bank_m6.json
# Build the m8 bank from the declared eligible completed source tasks too.
# Replace SOURCE_TASK_M8_1 and SOURCE_TASK_M8_2 with actual task directory names.
$RUN scripts/run_memory.py build-memory --output outputs/memory \
    --searches SOURCE_TASK_M8_1 SOURCE_TASK_M8_2 --bank configs/memory/bank_m8.json
$RUN scripts/run_memory.py search --output outputs/memory --allow-live-api
$RUN scripts/run_memory.py replay --output outputs/memory
.venv/bin/python scripts/run_memory.py summarize --output outputs/memory
.venv/bin/python scripts/run_memory.py prompt --case m8 --memory configs/memory/bank_m6.json
```

`replay` times the reference configurations, every selected configuration and the retrieval-only baseline (each
bank incumbent run unchanged on its target) in one shuffled pass. `prompt` prints the first prompt of a search
without calling a model.

The examples assume source runs selected for the banks have verified incumbents, as required by the unchanged-incumbent timing baseline. Record the source-selection rule and charge every source execution, including discarded attempts, once. To keep banks outside the source tree, set the intended absolute bank paths in both `groups` and `retrieval_only` in a copied configuration before the first search; then pass that same `--config` to every phase. Changing configuration after binding an output directory is not supported. All memory subcommands check the exact matrix/RHS files, including `build-memory`, `summarize` and `prompt`, even though those commands make no model or numerical-solver calls.

## Output

```
outputs/<experiment>/
  experiment.json              configuration and provider bound to this directory
  tasks/<task>/search.json     full search ledger: proposals, executions, feedback, costs
  tasks/<task>/replay-<i>.json
  tasks/<task>/provider_audit.jsonl
  summary.json
```

An output directory is bound to one configuration; a changed configuration needs a new directory.

## Adding an experiment

An experiment is one JSON file in `configs/experiments/` and one script in `scripts/`. The script subclasses
`atsolver.experiment.Experiment` and defines the workloads, the proposer of each arm and, optionally, extra
runtime options and a summary. Search, replay, resumption, process isolation and records come from the base
class.

```python
from atsolver.experiment import Experiment, build_workload, read_json
from atsolver.policies import policy_options, policy_proposer


class MyStudy(Experiment):
    def workloads(self):
        population = read_json(self.path(self.config["population"]))
        return [build_workload(entry, self.config["contract"], "my-study") for entry in population]

    def proposer(self, task, inputs, directory):
        return policy_proposer("atsolver", prompt="expert_guided", client=self.client(inputs, directory))

    def search_options(self, task, inputs):
        return policy_options("atsolver", self.config["contract"]["proposal_budget"])


MyStudy("configs/experiments/my_study.json").run_searches("outputs/my_study", allow_live_api=True)
```

The configuration needs `population`, `provider`, `arms`, `epsilon_b`, `order_seed` and `worker_timeout_sec`,
plus whatever the script reads (here `contract`, for example `{"proposal_budget": 4, "trusted_execution_budget":
4}`). `knowledge` and `renderer` add the knowledge cards and the four matrix images to the model input.
`scripts/run_main_table.py` is a complete example of about 100 lines.

## Data

The 29 SuiteSparse matrices are downloaded from the SuiteSparse Matrix Collection; cite the collection and
respect the matrix-specific terms. The six research-population MFEM systems require the exact archive at `data/mfem_inputs.tar.gz`. Prepare the supplied archive parts and local link as described in the repository-level `reproduction/README.md`. Floating-point assembly can differ across compilers; `native/mfem_assembly/main.cpp` is the assembler that produced them, but new assembly is not a substitute for matching the declared input hashes.

The historical search and replay records listed in `reproduction/README.md` are supplied; this does not include the supplementary m6/m8 banks or raw provider reply logs. Source supports the documented new-run and replay procedures when their inputs are supplied. Historical statistical reconstruction uses the corresponding saved records, and the availability of these entry points does not establish an exact historical runtime snapshot for every paper experiment.
