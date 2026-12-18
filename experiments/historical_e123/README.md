# Historical E1/E2/E3 statistics

This is a statistical reconstruction entry point, not a replacement numerical
runtime. The source is `shared/analysis/historical/e123/reproduce.py`.

## Prepare

Unpack the included original record archive to an external working directory:

```bash
python3 tools/prepare_reproduction.py --bundle historical_e123 \
  --output-dir /absolute/path/to/atsolver-reproduction
```

The verified bundle includes all seven original `data/` files: runs, replays,
trajectories, settings, E2 choices and two input manifests. Python's standard
library is sufficient; no model or numerical execution is involved.

## Analyze

From the repository root:

```bash
python3 experiments/historical_e123/run.py analyze -- \
  --bundle /absolute/path/to/atsolver-reproduction/historical_e123 \
  --output-dir /absolute/path/to/reconstructed-statistics
```

The original analyzer checks accepted replay records and reconstructs condition
coverage, E1 paired/cost statistics and E3 image comparisons. It does not include
an E2-specific paired-comparison branch for every E2 metric. It writes
reconstruction outputs to `--output-dir`.
`--dry-run` before `--` previews the command; `analyze --runner-help` prints usage.

## Replay and new search

This historical analyzer cannot replay a solver or issue a new proposal. A new
Task 1 search is available in `experiments/history_ablation/`, and the supplied
three-proposal implementation is in `experiments/main_table/`; neither should be
described as recovery of the historical six-proposal E1 runtime snapshot.
