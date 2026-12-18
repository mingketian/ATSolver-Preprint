# Implementation and experiment code guide

This guide locates the executable implementations behind proposal handling,
numerical feedback, budget accounting and the retained experiments. The repository
publishes code, configurations, build instructions and tests, together with the
minimal reproduction materials listed in `reproduction/README.md`. Historical
records and required frozen policy inputs are supplied; neural checkpoints,
caches, credentials and unrelated execution output are not.

## Files named in the reproducibility appendix

The five primary interface filenames in the paper retain their original names
under `shared/implementations/extended/src/agentic_solver/formal_protocol/`:

| Filename in the paper | Implementation available here |
|---|---|
| `formal_protocol/projector.py` | `projector.py`: public-input construction and projection |
| `feedback.py` | `feedback.py`: scalar feedback projection |
| `proposer.py` | `proposer.py`: model instructions, tools and proposal parsing |
| `unified_runtime.py` | `unified_runtime.py`: execution, budgets and state management |
| `rq3_m_controls.py` | `rq3_m_controls.py`: multiple-RHS control implementation |

Other named source/configuration documents are mapped as follows:

| Name in the paper | Repository path |
|---|---|
| `reproduce.py` | `shared/analysis/historical/e123/reproduce.py` |
| `DATA_DICTIONARY.md` | `shared/analysis/historical/e5/DATA_DICTIONARY.md` (current schema, timing definitions and reconstruction scope) |
| `rag/ranking_spec.json` | `shared/implementations/extended/configs/rebuttal/task7_e5/ranking_spec.json` (unchanged ranking specification) |

The appendix's historical E1/E2/E3/E5 runs, trajectories, replay measurements,
settings and reference inputs are included in the corresponding archives under
`reproduction/`. The three named four-matrix M files are supplied in
`reproduction/historical_m/records.tar.gz`: `protocol/job/campaign_plan.frozen.json`,
`protocol/job/arm_assignments.json` and `artifacts/aggregate/public_run_metrics.csv`.
The frozen five-preset control bundle and E5 corpus are supplied
at their original runtime paths. The reproduction guide lists precise contents
and preparation commands. Source filenames identify the supplied implementation;
they do not establish a historical execution version. See Section 3 for the mapping.

## 1. Inspect the decision and execution loop

In this table, paths are relative to
`shared/implementations/core/src/atsolver/`. These files contain implementations,
not interface declarations alone.

| Question | Source files | What to inspect |
|---|---|---|
| How is a proposal constructed and parsed? | `protocol/proposer.py`, `protocol/schemas.py`, `policies.py` | Typed action tools, `ChatFormalProposer`, `parse_formal_proposal`, policy-specific input and budget choices |
| What information can the model see? | `protocol/projector.py`, `protocol/messages.py`, `protocol/proposer.py` | Public workload projection, prompt construction and history projection |
| Where are illegal actions rejected? | `protocol/policy_gate.py`, `protocol/native_actions.py`, `protocol/lifecycle_policy.py` | Action materialization, conditional options, admissibility and valid setup/reuse operations |
| How are outcomes returned as feedback? | `protocol/feedback.py`, `protocol/diagnosis.py`, `protocol/unified_runtime.py` | Scalar projection, structured diagnosis and history updates from verified outcomes |
| How are proposals, executions and failures charged? | `protocol/ledger.py`, `protocol/unified_runtime.py`, `policies.py` | `FormalRunLedger`, proposal/execution charges, termination and policy budgets |
| Who executes and verifies every required RHS? | `numerics/trusted_workload_worker.py`, `numerics/workload_session.py`, `protocol/native_execution.py` | Numerical worker sessions, original-system verification and complete-workload acceptance |
| Who enforces resource and state limits? | `numerics/native_resource_guard.py`, `protocol/native_execution.py`, `protocol/lifecycle_policy.py` | Process/cgroup limits, backend bindings and numerical-state operations |
| How is the selected configuration replayed? | `experiment.py` | `replay_action` and `Experiment.run_replays`; replay is separate from search |

Native solver and resource-launcher sources are in
`shared/implementations/core/native/`; their build scripts are in
`shared/implementations/core/scripts/`. The extended runners retain their own
compatible runtime under `shared/implementations/extended/src/agentic_solver/`
and numerical layer under `shared/implementations/extended/src/agentic_linear_solver/`.
Each study below identifies which implementation it uses.

## 2. Find the experiment and its exact runner

Every named folder is under `experiments/`. Read its `README.md`, then inspect
`study.json` for the original runner, source/configuration files and execution
phases. The folder's `run.py` delegates to that runner without replacing its
search, budget or acceptance logic.

| Experiment folder | Original runner or principal module | Procedure |
|---|---|---|
| `main_table/` | Core `scripts/run_main_table.py` | Three-proposal study: prepare inputs, search, replay, summarize |
| `history_ablation/` | Extended `src/agentic_solver/cli/run_rebuttal_six_slot.py` and `formal_protocol/rebuttal_feedback.py` | Six-proposal independent/list/scalar/structured/full-policy study: prepare, check, freeze, run, replay, analyze |
| `matched_presets/` | Extended `src/agentic_solver/cli/run_rebuttal_matched.py` and `formal_protocol/rebuttal_portfolio.py` | Identical five-preset comparison: all four methods, K=2/8/32 |
| `teacher_matched/` | Core `scripts/run_baselines.py` | Companion multi-RHS five-preset implementation |
| `bounded_tuning/` | Extended `src/agentic_solver/cli/run_rebuttal_matched.py` | Shared bounded-parameter ATSolver/SMAC comparison |
| `resource_constraints/` | Extended `src/agentic_solver/cli/run_formal_campaign.py` | Resource intervention plans, native binding, execution and retiming |
| `multimodal_inputs/` | Same formal campaign runner; `src/agentic_solver/evidence/render.py` | Matrix-image intervention plans and replay analysis |
| `fixed_parent_feedback/` | Same formal campaign runner and `formal_protocol/experiments.py` | Fixed failed-parent and matched-feedback/placebo study, separate from the six-proposal study |
| `new_source/`, `experience_transfer/` | Extended `src/agentic_solver/cli/run_rebuttal_generalization.py` | New-source evaluation and knowledge/experience comparison |
| `related_operators/` | Core `scripts/run_memory.py`, `scripts/make_ind_problems.py` | Related m6/m8 inputs, source search, bank construction, target search and replay |
| `cost_accounting/` | Extended `src/agentic_solver/cli/analyze_rebuttal_costs.py` | Search/deployment accounting, reuse thresholds, RMW and acquisition analysis |

Here **Core** means `shared/implementations/core/`; **Extended** means
`shared/implementations/extended/`. Extended paths beginning `formal_protocol/`
are relative to its `src/agentic_solver/` package.

The six-proposal study retains all five information conditions. The five-preset
study retains ATSolver, model-based search, SMAC and random. Fixed-parent controls
are also retained. These comparison implementations are part of the experiment,
regardless of which method or condition performs best. Task 8/9 are not released.

Two supplementary source maps are provided in `interleaved_timing/` and
`operator_memory_audit/`. Their READMEs identify historical-layout and provider
dependencies rather than presenting those earlier drivers as interchangeable with
the current ones.

## 3. Match historical study labels without confusing runtime versions

| Label | Code supplied here | Scope |
|---|---|---|
| E1/E2/E3 | `shared/analysis/historical/e123/reproduce.py`; entry `experiments/historical_e123/run.py` | Historical record checks and condition coverage; E1 paired/cost analysis and E3 image comparisons. It is not an E2-specific reconstruction of every metric. |
| E5 | `shared/analysis/historical/e5/recompute.py`; entry `experiments/historical_e5/run.py` | Historical acceptance, targets, trajectories, replay, retrieval and cost checks from the included E5 record archive |
| Four-matrix M supplement | `reproduction/historical_m/` | Archived protocol and aggregate metrics, with offline acceptance/paired-deployment reconstruction; separate from the new 35-matrix five-preset studies |
| New six-proposal study | `experiments/history_ablation/` | Current executable ablation and replay protocol, not a recovered historical E1 runtime snapshot |
| Current resource/image studies | `experiments/resource_constraints/`, `experiments/multimodal_inputs/` | Executable intervention designs after input, protocol and native bindings are prepared; not evidence of a recovered E2/E3 historical runtime |
| New related-operator experience study | `experiments/related_operators/` | Executable m6/m8 study; not the original E5 execution snapshot |

The required historical records can now be unpacked with
`python3 tools/prepare_reproduction.py --bundle all --output-dir /absolute/path/to/atsolver-reproduction`.
This verifies and prepares records without executing an experiment. The archive
includes every retained condition and failure, not only favorable rows. No original
E1/E5 execution snapshot is reconstructed by the analyzers; numerical replay and
new search remain distinct operations. The supplied implementation guide remains
in `shared/implementations/core/docs/IMPLEMENTATION_GUIDE.md`.

## 4. Prepare and run from source

1. Install the appropriate isolated environment using `docs/ENVIRONMENTS.md`.
2. Follow the experiment README for numerical inputs, native builds, provider
   settings and any development-control or experience-bank preparation.
3. Inspect the original runner's help and preview the command before execution:

```bash
python3 run_experiment.py list
python3 experiments/history_ablation/run.py --help
python3 experiments/history_ablation/run.py prepare --runner-help \
  --python /absolute/path/to/extended-environment/bin/python
python3 experiments/history_ablation/run.py run --dry-run -- \
  --plan /absolute/path/to/frozen.json --output /absolute/path/to/formal
```

4. Execute the README's preparation, validation, freeze, run, replay and analysis
   commands as applicable. Model searches require credentials and explicit live
   authorization. Numerical replay requires inputs and recorded selected actions,
   but does not make new model calls. Analysis consumes locally generated or
   separately supplied records.

All output paths should be outside the published source tree. The exact research35
MFEM archive, five-preset development bundle and E5 corpus are supplied. Other
study-specific calibration/bank prerequisites are identified in each experiment
README. No required input should be replaced by fabricated observations or by
bypassing the original hash/protocol checks.

`MANIFEST.sha256` identifies every distributed file. `docs/VALIDATION.md` states
which offline checks were performed without running a numerical experiment or
calling a model.
