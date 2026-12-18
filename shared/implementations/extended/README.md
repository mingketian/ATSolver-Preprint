# Extended experiment and analysis implementation

This source tree supplies the retained paper/rebuttal experiment runners and their
shared dependencies. It complements `../core` but uses a separate environment.
Begin with the repository-level `experiments/` guide for the study you intend to
inspect. Unused exploratory entry points and Task 8/9 are not part of this release.
Required fixed artifacts are included; historical records are packaged separately
under the repository's `reproduction/` guide.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev,smac]'
.venv/bin/python -m agentic_solver.cli.run_rebuttal_six_slot --help
.venv/bin/python -m agentic_solver.cli.run_rebuttal_matched --help
.venv/bin/python -m agentic_solver.cli.run_rebuttal_generalization --help
```

Formal numerical execution requires Linux and cgroup-v2 enforcement. Native
source/build helpers are in `native/` and `scripts/build_atsolver_native_platform.sh`.
Mac users can inspect `lima/atsolver-formal.yaml`, `lima/lima_formal.sh`, and the
guest bootstrap helpers; they create a separate Linux environment rather than
making host-macOS memory measurements equivalent to cgroup enforcement.

## Prepare inputs and a new frozen campaign

`scripts/prepare_rebuttal_data.py` binds the 35-input population to exact hashes.
With native MFEM available, the data-acquisition entry point is:

```bash
.venv/bin/python scripts/prepare_rebuttal_data.py --help
.venv/bin/python scripts/prepare_rebuttal_data.py --fetch --assemble-mfem \
  --report outputs/input_preparation.json
```

This downloads/assembles inputs but does not call a model. It does not accept
substitute bytes when a historical checksum differs. The exact MFEM archive is
included in verified parts: prepare it using the root `reproduction/README.md`,
then use `--mfem-archive /absolute/path/to/mfem_inputs.tar.gz` instead of assembly.
New-source inputs use
`scripts/prepare_rebuttal_generalization_data.py`.

The main rebuttal runners expose `prepare`, `check`, `freeze`, `run`, `replay`,
and `summarize`. Copy the provider example to a local configuration and replace
its placeholder model ID and pricing with the intended provider's values before
freezing a campaign. Keep credentials in environment variables, not that file.
For example, prepare a six-proposal draft without model calls:

```bash
.venv/bin/python -m agentic_solver.cli.run_rebuttal_six_slot prepare \
  --provider-config configs/rebuttal/provider.local.json \
  --output outputs/task01/draft.json
.venv/bin/python -m agentic_solver.cli.run_rebuttal_six_slot check \
  --plan outputs/task01/draft.json
```

`check --plan` validates the design/source bindings. Before `freeze`, additionally
run `check --plan outputs/task01/draft.json --inputs --native` under
`scripts/with_native_cgroup.sh` to validate inputs and numerical execution.
Use a fresh campaign directory when input, runtime, provider, or source bindings
change. Do not reuse a historical frozen plan after source anonymization or apply
a source patch midway through a frozen campaign. `run` requires explicit live-API
authorization for model arms; no such calls are made by installation or `--help`.

## Study entry points

| Study | Python module or script |
|---|---|
| Task 1: six-proposal information controls | `agentic_solver.cli.run_rebuttal_six_slot` |
| Task 2A + 3A: five-preset ATSolver / model-based / SMAC / random | `agentic_solver.cli.run_rebuttal_matched` |
| Task 3B: shared bounded-parameter search | `agentic_solver.cli.run_rebuttal_matched` |
| Task 4/5: search, replay, API, RMW, experience accounting | `agentic_solver.cli.analyze_rebuttal_costs`; `scripts/analyze_rebuttal_evidence.py` |
| Task 6: source/input audit | `scripts/check_rebuttal_reproducibility.py` |
| Task 7A/7B: new-source and experience studies | `agentic_solver.cli.run_rebuttal_generalization` |
| Resource, image, fixed-parent, related-workload protocols | `study/four_contributions_v3/plans/`; `agentic_solver.cli.run_final_research_study` |

## Supplied artifacts and remaining prerequisites

- The original fitted development-control bundle is supplied at
  `configs/rebuttal/rq3_m_control_bundle.json`; its fitting source is also retained.
- The exact E5 corpus, donor catalog, ranking specification and recipes are
  supplied under `configs/rebuttal/task7_e5/`, with original hash checks intact.
- Historical table records are included under `reproduction/`; see
  `shared/analysis/historical/README.md` from the repository root. This source tree
  is not a recovered exact historical E1/E5 runtime snapshot.

Tests referencing omitted matrices, frozen banks, prior fitted controls, result
exports, or native binaries need those inputs. Do not interpret their absence as
permission to fill in synthetic experiment results. Keep all generated files
outside the anonymous source snapshot.

The following tests use mock/synthetic fixtures and require no API, network, or
native solver execution:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B -m pytest -q -p no:cacheprovider \
  tests/test_schemas.py tests/test_rebuttal_feedback.py \
  tests/test_rebuttal_portfolio.py tests/test_rebuttal_cost_analysis.py
```
