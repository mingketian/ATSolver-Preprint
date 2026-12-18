# Historical four-matrix multiple-RHS study

This bundle supplies the three files named for the separate four-matrix M study
in the paper's reproducibility appendix. It is not the newer 35-matrix
matched-preset comparison.

The frozen design crosses MFEM Poisson3D (20 cells per axis), `bcsstk17`, `epb2`
and `Dubcova1` with 2, 8 and 32 right-hand sides and three repetitions:
36 campaigns, each with seven policies, giving 252 arm-run records. The model
is `gemini-3.8-flash`; the plan records the original budgets, tolerance,
resource limits and input identities.

| Included file | Purpose |
|---|---|
| `protocol/job/campaign_plan.frozen.json` | Frozen workload, input, model, budget and acceptance definitions |
| `protocol/job/arm_assignments.json` | Policy assignments and declared proposal/execution budgets |
| `artifacts/aggregate/public_run_metrics.csv` | All 252 public arm-run records, including unsuccessful runs, selected configurations and measured costs |

From the repository root, extract and verify the bundle without running any
experiments:

```bash
python3 tools/prepare_reproduction.py --bundle historical_m \
  --output-dir /absolute/path/to/atsolver-reproduction
```

The files appear under `historical_m/` in the output directory. The CSV can be
inspected offline without solver libraries or model credentials. Each policy
has 36 rows. Use `satisfied` for acceptance and `selected_setup_class` for the
selected setup family. For paired comparisons, match `anonymous_workload` and
`provider_repetition_label`, keeping `rhs_count` fixed; the separate `repetition`
column is an inner-run field and is not the three-repetition identifier. The
deployment comparison uses `selected_policy_deployment_total_sec` on joint
successes and the geometric mean of the paired time ratios. Deployment here
excludes search and verification.

To reconstruct those summaries from the saved CSV using only Python's standard
library (prints to the terminal; no experiments or output files):

```bash
python3 - /absolute/path/to/atsolver-reproduction/historical_m/artifacts/aggregate/public_run_metrics.csv <<'PY'
import csv
import math
import sys

with open(sys.argv[1], newline='') as handle:
    rows = list(csv.DictReader(handle))
assert len(rows) == 252
for arm in sorted({r['arm_id'] for r in rows}):
    selected = [r for r in rows if r['arm_id'] == arm]
    accepted = sum(r['satisfied'] == 'True' for r in selected)
    print(f'{arm}: {accepted}/{len(selected)} accepted')

def accepted_pairs(arm, rhs):
    selected = [r for r in rows if r['arm_id'] == arm
                and r['rhs_count'] == rhs and r['satisfied'] == 'True']
    keyed = {(r['anonymous_workload'], r['provider_repetition_label']): r
             for r in selected}
    assert len(keyed) == len(selected)
    return keyed

for rhs in ('2', '8', '32'):
    a = accepted_pairs('atsolver', rhs)
    for baseline in ('frozen_expert_break_even', 'model_based_search'):
        b = accepted_pairs(baseline, rhs)
        joint = a.keys() & b.keys()
        ratios = [float(a[key]['selected_policy_deployment_total_sec']) /
                  float(b[key]['selected_policy_deployment_total_sec'])
                  for key in joint]
        ratio = math.exp(sum(math.log(r) for r in ratios) / len(ratios))
        print(f'K={rhs}, vs {baseline}: {len(joint)} pairs, ratio={ratio:.3f}')
PY
```

The bundle supports inspection of the recorded protocol and reconstruction of
the published acceptance, configuration-count and deployment-ratio summaries.
It does not include raw provider replies, checkpoints, caches, matrix payloads
or a complete executable snapshot of the historical runtime. Current numerical
runners are documented separately and are not claimed to repeat these exact
historical searches.

The campaign plan and CSV retain their original bytes. In the publication copy
of `arm_assignments.json`, only `governance.release_audits[0].path` was replaced
with `[ANONYMIZED_LOCAL_PATH]` to remove a private machine path. No policy,
contract, assignment or numerical measurement was changed. Archive ownership
and timestamps are anonymous. `reproduction/manifest.json` verifies the
published file bytes; embedded protocol hashes remain historical provenance
identifiers rather than checksums of this publication copy.
