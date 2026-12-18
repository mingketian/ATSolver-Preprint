# Historical E5 experience analysis

Source: `shared/analysis/historical/e5/recompute.py`. This analyzes existing E5
records; it neither constructs a new experience corpus nor runs a solver or model.

## Prepare

Use an analysis environment with NumPy and pandas. Prepare the included complete
study records and the two reference tables directly required by the analyzer:

```bash
python3 tools/prepare_reproduction.py --bundle historical_e5 \
  --output-dir /absolute/path/to/atsolver-reproduction
python3 tools/prepare_reproduction.py --bundle e5_fixed_probe \
  --output-dir /absolute/path/to/atsolver-reproduction
```

The E5 bundle supplies `data/`, `rag/`, `settings/`, `rhs/` and the two `results/`
dependencies; CSV/JSON schemas and row-count checks are explicit in the script.
The additional complete fixed-probe records document donor work and target
references. Its identical RHSs are available in `historical_e5/rhs/`.

## Analyze

From the repository root:

```bash
python3 experiments/historical_e5/run.py analyze \
  --python /absolute/path/to/analysis/bin/python -- \
  --bundle /absolute/path/to/atsolver-reproduction/historical_e5
```

Statistics and consistency checks are printed to stdout: acceptance, performance
targets, trajectory progress, paired timing ratios, API accounting, retrieval
selection, corpus membership and RHS checks. Save stdout outside this repository
if needed. `analyze --runner-help` shows original usage without reading the bundle.

Paper deployment sums preprocessing, setup and solve for each replay before
taking the five-replay median; the archived `deployment_time_sec` also includes
verification. The analyzer labels these separately, giving 3.8% paper-deployment
savings and 3.7% verified-deployment savings after rounding. API percentage changes
use unrounded dollar totals before rounding: $8.628264 to $11.343196 is 31.5%.
The displayed dollar totals remain $8.63 and $11.34. No recorded value is changed.

## Replay and new search

No original E5 execution snapshot is supplied by this analyzer. For the separately
defined new-source experience experiment, use `experiments/experience_transfer/`;
for related-operator source search, bank construction and replay, use
`experiments/related_operators/`. Their protocols are documented separately.
