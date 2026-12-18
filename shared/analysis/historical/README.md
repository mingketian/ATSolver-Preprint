# Historical statistical reconstruction

These are offline analysis programs, not original numerical execution snapshots.
The matching historical records are included under `reproduction/` at the
repository root; its README explains verified extraction outside the source tree.

## E1 / E2 / E3

`e123/reproduce.py` uses Python's standard library. Unpack the included
`historical_e123` bundle containing `data/runs.jsonl` and `data/replays.jsonl`:

```bash
python3 experiments/historical_e123/run.py analyze -- \
  --bundle /path/to/external-e123-bundle --output-dir /path/to/reconstructed
```

It checks accepted replay records and reconstructs coverage and paired statistics.
It does not execute solvers or call an API. An original runtime snapshot for new
historical E1/E2/E3 searches is not supplied by this analysis script.

## E5

`e5/recompute.py` requires NumPy and pandas and the unpacked `historical_e5` bundle:

```bash
python3 experiments/historical_e5/run.py analyze -- --bundle /path/to/external-e5-bundle
```

Run these commands from the repository root. The bundle must contain its `data/`, `results/`, `rag/`, `settings/`, and `rhs/`
inputs. The analyzer checks search/replay accounting, targets, and retrieval
contexts. Its original fixed sibling path was replaced by `--bundle`; raw provider
settings are no longer printed. No new numerical experiment or model request is
performed. This is supplementary analysis code, not the historical E5 runner.
