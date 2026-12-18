# ATSolver

**Agentic Tuning of Sparse Linear Solvers with Numerical Feedback**

Mingke Tian, Yiyun Chen, Ruipeng Li, Tianshi Xu, and Yuanzhe Xi

[Paper](https://openreview.net/forum?id=xG43DNdNfo) · [Quick start](#quick-start) · [Data](#data) · [Experiments](#experiments) · [Results](#results) · [Citation](#citation)

ATSolver uses a pretrained language model to choose a sparse linear solver, a preconditioner, and their numerical parameters under a fixed trial budget. Numerical software checks each proposal, executes valid configurations, and verifies residuals on the original systems. The controller uses the resulting evidence to revise its next proposal. The paper studies individual systems, batches of right-hand sides sharing one matrix, and sequences of related systems.

## Quick start

Clone the repository and inspect the available experiments and archived datasets. Run the commands below from the repository root with Python 3.11 or later.

```bash
git clone https://github.com/mingketian/ATSolver-Preprint.git
cd ATSolver-Preprint
python3 run_experiment.py list
python3 tools/prepare_reproduction.py --list
```

To reproduce the six-proposal comparison and the matrix-image ablation from the recorded searches and replays, run the following commands. They use the Python standard library and run entirely offline.

```bash
ARTIFACTS="$PWD/../atsolver-reproduction"
python3 tools/prepare_reproduction.py --bundle historical_e123 --output-dir "$ARTIFACTS"
python3 experiments/historical_e123/run.py analyze -- \
  --bundle "$ARTIFACTS/historical_e123" --output-dir "$ARTIFACTS/e123-results"
```

The preparation step verifies the archive and its extracted files against SHA-256 hashes. The analyzer writes `summary.json`, `coverage.csv`, and `paired_ratios.csv` to `e123-results/`. For retrieved experience, use the dedicated analyzer below. It prints the acceptance counts, target-attainment rates, paired timing statistics, and retrieval checks.

```bash
python3 tools/prepare_reproduction.py --bundle historical_e5 --output-dir "$ARTIFACTS"
python3 -m venv "$ARTIFACTS/analysis-venv"
"$ARTIFACTS/analysis-venv/bin/python" -m pip install numpy pandas
python3 experiments/historical_e5/run.py analyze \
  --python "$ARTIFACTS/analysis-venv/bin/python" -- --bundle "$ARTIFACTS/historical_e5"
```

## Data

The primary benchmark contains 29 SuiteSparse matrices and six systems assembled with MFEM. The retrieved-experience study evaluates 14 held-out parameter points across the Helmholtz and SUPG families. Its frozen experience corpus contains records from separate donor points.

| Included bundle | Contents |
| --- | --- |
| `historical_e123` | Search trajectories, numerical replays, resource-constraint decisions, and experiment settings for the iterative, resource, and matrix-image studies |
| `historical_e5` | Searches, replays, retrieval records, right-hand sides, and target references for the held-out PDE study |
| `e5_fixed_probe` | Fixed-configuration probe and retiming records used to construct target references and account for donor acquisition |
| `historical_m` | Frozen plan, arm assignments, and aggregate records for the supplementary four-matrix, multiple-RHS study |
| `mfem_inputs` | Six research matrices with their right-hand sides and metadata |

The repository also contains the [fixed five-preset control](shared/implementations/core/configs/m_control_bundle.json) and the [frozen experience corpus](shared/implementations/extended/configs/rebuttal/task7_e5/corpus.json). For fresh numerical runs, obtain the SuiteSparse matrices through the study-specific preparation step or supply a compatible local cache. The reproduction guide lists the additional files required by each procedure. [Reproduction guide](reproduction/README.md) · [Four-matrix study](reproduction/historical_m/README.md)

## Experiments

| Research question | Experiments and code |
| --- | --- |
| **Configuration quality.** How often does a search find a verified configuration, and how well does it perform? | [Three-proposal comparison](experiments/main_table/) · [Six-proposal records](experiments/historical_e123/) · [Matched parameter space against SMAC](experiments/bounded_tuning/) · [Additional matrix sources](experiments/new_source/) |
| **Information sources.** How do trial history, retrieved experience, and matrix views affect search? | [History ablation](experiments/history_ablation/) · [Fixed-parent feedback](experiments/fixed_parent_feedback/) · [Held-out PDE experience](experiments/historical_e5/) · [New-source retrieval](experiments/experience_transfer/) · [Matrix views](experiments/multimodal_inputs/) |
| **Workload and reuse.** How do multiple right-hand sides change configuration choices, and when does deployment recover the search cost? | [Matched five-preset selection](experiments/matched_presets/) · [Interleaved replay timing](experiments/interleaved_timing/) · [Search and deployment cost accounting](experiments/cost_accounting/) |

The [experiment index](docs/EXPERIMENT_MAP.md) maps each study to its source, inputs, and supported phases. For the additional-matrix study, `original10` identifies the full evaluation set. The `new_source` wrapper defaults to `subset6`, a six-matrix presentation subset selected after that evaluation.

### Running a new search

Use the study's guide to prepare numerical inputs, build the required backend, and freeze the plan. Formal numerical execution uses Linux with cgroup v2 and HYPRE or SuperLU as specified by the study. Install the core and extended implementations in separate environments. Model-driven search additionally requires a configured provider and explicit live-API opt-in. [Environment setup](docs/ENVIRONMENTS.md) · [Implementation guide](docs/REVIEWER_CODE_GUIDE.md)

To inspect the command for a six-proposal history search before executing it, use the launcher's dry-run mode. Forwarded paths resolve from the implementation directory, so use absolute paths for inputs and outputs.

```bash
python3 run_experiment.py history_ablation run --dry-run -- \
  --plan /absolute/path/to/frozen.json --output /absolute/path/to/search-output
```

Reconstruction uses saved decisions and measurements. A fresh search generates new decisions under the selected implementation. The historical six-proposal and retrieved-experience studies supply their recorded evidence for reconstruction. For the matched-SMAC and five-preset studies, the analysis phase requires completed search and replay outputs from the corresponding campaign. [Matched-SMAC procedure](experiments/bounded_tuning/README.md) · [Five-preset procedure](experiments/matched_presets/README.md)

## Results

| Comparison | Outcome | Measurement |
| --- | --- | --- |
| Closed-loop search vs. independent Best-of-6 | **75/105 vs. 64/105** accepted searches | 35 matrices, three searches per matrix and method, six proposals per search |
| Selected configurations from those searches | **30.1% lower solve time**, **4.5% lower deployment time** | Independent replay on the 20 matrices accepted by both methods in all three repetitions. Across all 35 matrices, median full search time was **75.23 s vs. 53.37 s**. |
| Knowledge plus retrieved experience vs. knowledge alone | **38/42 vs. 19/42** selected configurations met the performance target in independent replay | Three searches per held-out PDE parameter point. Both conditions accepted 42/42 searches. The target required a verified solve within 1.05 times the best stable fixed recipe's solve time. |
| Five identical presets, 32 right-hand sides per batch | **33.8% lower batch deployment time vs. SMAC** (95% paired-matrix bootstrap interval 10.3–53.1%) | Three proposals per search. ATSolver accepted 24/35 matrices and SMAC accepted 20/35. The timing comparison uses the 20 joint successes. Against model-based search on 24 joint successes, the reduction was 5.1%. |

Solve time covers numerical solution. Deployment adds preprocessing, setup, and any required state transfer. Full search includes proposal generation and the cost of attempted trials through verification. The [reported matched-space comparisons](https://openreview.net/forum?id=xG43DNdNfo&noteId=Y1ed1p0Ycl) give the additional baseline results. The [cost analysis](experiments/cost_accounting/) evaluates search plus repeated verified deployments. Against SMAC in the 32-RHS comparison, eight of the 20 joint successes had lower projected total time after 100 additional batches.

## Citation

```bibtex
@misc{tian2026atsolver,
  title  = {{ATSolver}: Agentic Tuning of Sparse Linear Solvers with Numerical Feedback},
  author = {Tian, Mingke and Chen, Yiyun and Li, Ruipeng and Xu, Tianshi and Xi, Yuanzhe},
  year   = {2026},
  url    = {https://openreview.net/forum?id=xG43DNdNfo}
}
```
