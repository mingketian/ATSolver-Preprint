# E5 file formats and offline reconstruction

This guide describes the original records supplied in
`reproduction/historical_e5/records.tar.gz` and their offline reconstruction.
Paths below are relative to that bundle after checksum-verified extraction with
`tools/prepare_reproduction.py`; see `reproduction/README.md`. The original record
bytes, including the dictionary inside the archive, are unchanged. This guide
clarifies the published subset and the paper's deployment-time definition.

## Files included in the published bundle

| Bundle-relative path | Role |
|---|---|
| `settings/parameter_points.csv` | Parameter points, donor/held-out membership, PDE/grid parameters, spectral coordinates, tolerance, dimensions and RHS paths |
| `settings/heldout_points.csv` | Held-out parameter points |
| `settings/tasks.jsonl` | Recorded model settings, resource contracts, input/image settings and backend versions; not an executable campaign plan |
| `settings/task_index.csv` | Task IDs, conditions, repetition labels and completion states |
| `data/runs.csv` | Per-task acceptance, selected configuration, replay medians, search work and provider accounting |
| `data/search_trajectories.csv` | Ordered proposals, configurations, outcomes, resources, incumbent and offline target indicators |
| `data/search_progress.csv` | First target-reaching proposal and numerical work per search |
| `data/proposals.jsonl` | Typed actions, lifecycle choices and complete solver/preconditioner parameters |
| `data/replays_including_warmup.csv` | Selected-configuration replay measurements, with an explicit warmup flag |
| `data/replay_measurements.csv` | Measured replays after removing warmups |
| `data/replay_variability.csv` | Within-configuration replay variability |
| `rag/E5_probe_corpus.json` | Frozen experience cards and their recorded probe outcomes |
| `rag/donor_card_catalog.csv` | Offline card-to-donor mapping; not model-visible matrix identity |
| `rag/initial_public_contexts.jsonl` | Actual initial public input, generic knowledge and displayed cards |
| `rag/retrieval_audits.jsonl` | Selected card IDs, scores and displayed execution rows |
| `rag/generic_knowledge.json` | Generic knowledge shared by both conditions |
| `rag/ranking_spec.json` | Retrieval weights and similarity definitions |
| `rhs/` | Recorded right-hand-side arrays |
| `results/E5_oracle_times.csv` | Stable finite-probe reference timings used only for offline evaluation |
| `results/E5_final_target_status.csv` | Per-task independently replayed target status |

Target-attainment curves, final-target summaries, point effects and aggregate
effects are derived from these records. The analyzer prints them as `HIT`,
`FINAL`, `POINTS` and `EFFECT`; separate convenience files such as
`results/E5_point_effect.csv`, `E5_target_attainment_curve.csv`,
`E5_final_target_summary.csv`, `E5_retrieval_effect.csv` and `summary.json` are not
included or required. Do not interpret their names in the original archived
dictionary as additional files promised by this release.

## Units and condition labels

- CSV booleans use `True`/`False`. Empty cells mean missing or not applicable, not zero.
- Times are seconds. Raw memory fields use bytes; experience-card `peak_rss_mb`
  uses decimal megabytes.
- The archived `deployment_time_sec` and `median_deployment_time_sec` include
  verification. They are preserved and reported as **verified deployment**.
  The paper's ordinary deployment excludes verification: for each measured
  replay, sum preprocessing, setup and solve, then take the median of those five
  sums. The analyzer reports the derived value separately as
  `median_paper_deployment_time_sec`, alongside
  `median_verified_deployment_time_sec`. Do not sum the medians of separate
  phases or subtract a median verification time from a median total.
- `G_knowledge` denotes generic knowledge without retrieved experience;
  `G_knowledge_compatible_probe` denotes retrieval. These are condition names,
  not measured results.
- `proposal_index` is generally zero-based; the ordinal proposal count used for
  target attainment starts at one. Follow each field's definition in the analyzer.
- The reference is the finite fixed-probe set, not an unrestricted solver oracle.

## Reconstruction rules

1. Join runs, progress and final target status by `task_id`. Pair conditions using
   `(matrix_id, repetition)`, not unrelated rows or absolute-time averages.
2. Within a trajectory, an execution can reach the performance target only if it
   is accepted and has a finite, positive solve time no greater than
   `1.05 * oracle_solve_time_sec`. For each proposal count, test whether an earlier
   or current execution has reached the target. Retain non-hits in the denominator.
3. Exclude replay warmups. Require the five measured replays for the selected
   configuration to satisfy the recorded acceptance/accuracy contract and valid
   timing checks. Compare their median solve time with the same reference target.
4. Form retrieval/no-retrieval replay-median ratios within each repetition, take
   the median ratio for each parameter point, then aggregate across points by
   geometric mean. Do not pool absolute solve times across different systems.
5. Verify acceptance separately from performance-target attainment; they are
   distinct endpoints.
6. Match retrieval audit IDs and displayed rows to the actual initial contexts;
   check that the no-retrieval condition has no experience cards.
7. Sum recorded API fees before rounding display amounts. Compute percentage
   changes from those unrounded totals, then round the percentage for reporting.
   `API_COST_CHANGE` prints both the unrounded change and its one-decimal display.

The executable analyzer is `shared/analysis/historical/e5/recompute.py`.
From the repository root, with NumPy and pandas installed:

```bash
python3 experiments/historical_e5/run.py analyze -- \
  --bundle /absolute/path/to/e5-record-bundle
```

Offline reconstruction does not call a model or solve a system; it reads the
unpacked published records. Fresh numerical execution additionally needs matched inputs,
legal actions, residual contracts, numerical libraries and resource settings. A
different ranker, card filtering rule, online-memory update or model defines a new
condition. The current related-operator and new-source experience runners are
documented in their own experiment folders; this dictionary is not an original
E5 execution snapshot.
