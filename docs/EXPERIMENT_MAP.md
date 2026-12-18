# Experiment-to-source and reproduction map

Every experiment README is the starting point for its commands. Its `study.json`
lists exact code/config files and original command targets; `run.py` only delegates.
`reproduction/README.md` lists the newly included historical records and fixed
inputs. This release did not regenerate experiments; its offline analyzers consume
the recorded evidence without numerical or model calls.

## What can be executed

| Study | Experiment entry | Shared implementation | Input and execution requirements |
|---|---|---|---|
| Three-proposal main table | `main_table` | `core/scripts/run_main_table.py` | 35 exact matrices/RHSs, provider, native runtime; summarize uses online selected-configuration times |
| Six-proposal history ablation (Task 1) | `history_ablation` | `extended/src/agentic_solver/cli/run_rebuttal_six_slot.py` | Checked inputs, current frozen plan, provider and HYPRE; summarize consumes search/replay records |
| Five presets (Tasks 2A + 3A) | `matched_presets` | `extended/src/agentic_solver/cli/run_rebuttal_matched.py` | Same complete presets, exact inputs, fitted development-control bundle, provider, native runtime |
| Companion multi-RHS implementation | `teacher_matched` | `core/scripts/run_baselines.py` | Exact inputs and included fitted `m_control_bundle.json`; non-SMAC arms also load this bundle |
| Bounded parameter space (Task 3B) | `bounded_tuning` | Same extended matched runner, `s-parameters` study | Exact input/plan/host bindings and provider; SMAC dependency |
| Resource contracts | `resource_constraints` | Extended formal runner and contribution plans | Approved/calibrated protocol, actual native/resource bindings and inputs |
| Matrix images | `multimodal_inputs` | Extended formal runner and image renderer | Checked matrices, image intervention plan and approved protocol |
| Fixed failed state | `fixed_parent_feedback` | Extended feedback-asset builder and formal runner | Fixed-parent and matched-placebo evidence, development/target separation, approved protocol |
| Additional matrix sources (7A) | `new_source` | `extended/src/agentic_solver/cli/run_rebuttal_generalization.py` | Selected six-input profile by default; original ten-input profile retained; shared validation uses the included exact E5 corpus |
| Experience transfer (7B) | `experience_transfer` | Same extended generalization runner | Original ten inputs plus exact E5 corpus, ranking/recipe bindings and reference replays |
| Related m6/m8 operators | `related_operators` | `core/scripts/run_memory.py` | Generated/hash-checked operators, source searches and banks; even summarize checks input hashes |
| Interleaved timing supplement | `interleaved_timing` | `shared/supplementary/memory/scripts/addendum_2a3a/` | Existing formal/quarantine records and original working layout; numerical reruns are separate from analysis |
| Earlier operator-memory supplement | `operator_memory_audit` | `shared/supplementary/memory/scripts/explore_memory/` | Historical inputs, reference configurations and matched driver/provider patches for new searches |
| Cost/RMW/acquisition (4/5) | `cost_accounting` | Extended accounting CLI/modules | Complete search/replay/acquisition logs and explicit cost boundaries; no search required for analysis |
| Source/input audit (6) | `implementation_audit` | Extended source-snapshot and reproducibility scripts | Source plus the declared external bindings being checked |
| Historical E1/E2/E3 | `historical_e123` | `shared/analysis/historical/e123/reproduce.py` | Included original runs/replays/settings/trajectories and E2 choices; offline reconstruction only |
| Historical E5 | `historical_e5` | `shared/analysis/historical/e5/recompute.py` | Included original run, trajectory, replay, reference, corpus and RHS records; offline reconstruction only |

`core/` and `extended/` above are relative to `shared/implementations/`.
Task 8/9 are not included. Core and extended are retained as distinct namespaces
because their runtime schemas and historical bindings are not interchangeable.
Common code is centralized inside each implementation; no algorithm is copied
into an experiment entry or merged by name alone.

The Task 7 profiles use `configs/rebuttal/task7_targets.json` (`original10`) and
`configs/rebuttal/task7_targets_subset6.json` (`subset6`) under the extended
implementation. The latter retains Hohn `fd12`/`sinc15` and all four VDOL and
vanHeukelum targets. It was selected after the original ten-matrix study and
requires its own plan and output directory. Ten-matrix results and historical
records remain associated with `original10`; a six-matrix summary must be
computed for that subset. Task 7B's default population is unchanged.

## Review of the implementation

| Reviewer concern | Main source location |
|---|---|
| Proposal parsing, conditional parameters and legality | `core/src/atsolver/protocol/`; `extended/src/agentic_solver/formal_protocol/` |
| History, scalar and structured feedback | Core `protocol/feedback.py`, `protocol/diagnosis.py`, `policies.py`; extended `formal_protocol/rebuttal_feedback.py` |
| Proposal/execution budget and failure accounting | Core `protocol/ledger.py`, `experiment.py`; extended formal ledger/runtime and rebuttal CLIs |
| Resource enforcement and original-system verification | Core `src/atsolver/numerics/`; extended `src/agentic_linear_solver/` and `formal_protocol/native_execution.py` |
| Native numerical operations | Both implementations' `native/` and build scripts |
| Independent selected-configuration replay | Core `experiment.py`; extended CLI replay/retiming phases and numerical workers |
| Costs, reuse thresholds and acquisition | `extended/src/agentic_solver/formal_protocol/rebuttal_cost_analysis.py`, `rebuttal_experience_costs.py`, `rebuttal_development_costs.py` |

Core paths after `src/atsolver/` are relative to that package. Study READMEs give
the precise file lists and the corresponding configuration paths.

## Preservation and exclusions

All supplied core source files, native code, experiment configurations, build
scripts and tests are retained byte-for-byte. The README is reorganized, and its
complete implementation instructions are preserved in `core/docs/IMPLEMENTATION_GUIDE.md`.
The required `configs/m_control_bundle.json` and exact `data/mfem_inputs.tar.gz`
are supplied (the latter via verified parts under `reproduction/mfem_inputs/`).
The frozen E5 corpus and the equivalent extended development bundle are also
included. Supplementary `configs/memory/bank_m6.json` and `bank_m8.json` remain
external; `related_operators` documents building new banks from source searches.

The extended source is limited to the retained studies and shared prerequisites.
Internal relative layouts and all original protocol checks remain intact. Source
selection changes the release fingerprint: newly prepared runs must freeze against
this release, while historical analysis uses the hashes recorded in the original
records. No historical hash or measured result is rewritten by this organization.

For each study distinguish: (1) reconstructing a statistic from saved records,
(2) executing a selected numerical configuration again, and (3) making new search
decisions. The historical analyzers support (1), not (2) or (3); current runners
support their documented phases with the required external inputs. Reorganization
does not imply that the original E1/E5 execution snapshot has been recovered.
