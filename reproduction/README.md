# Reviewer reproduction materials

This folder adds the inputs and historical records needed to inspect the paper's
experiments. It is not an execution-output dump. All conditions, failed attempts
and retained trajectories in the included studies are preserved. No model
checkpoint, cache, credential or raw model reply is included.

## Prepare without running experiments

From the repository root, using Python's standard library:

```bash
python3 tools/prepare_reproduction.py --list
python3 tools/prepare_reproduction.py --bundle all \
  --output-dir /absolute/path/to/atsolver-reproduction
```

Replace the output path with an absolute directory **outside this repository**.
The command verifies every archive/part and extracted file against
`manifest.json`, rejects unsafe archive entries, and never calls a solver, model,
network service or training routine. It refuses to overwrite differing existing
content; rerunning against identical files is safe. To prepare only one study,
replace `all` with a bundle name below. Archive ownership and timestamps have
been anonymized. E123, E5, probe and MFEM member bytes are unchanged. In the M
publication copy, one local audit-path metadata value is redacted; measurements,
arm assignments and contracts are unchanged, as detailed in
`historical_m/README.md`. MFEM is split into pieces of at most 4 MiB to meet hosting limits.

| Bundle | Contents | Purpose |
|---|---|---|
| `historical_e123` | All seven original `data/` files: runs, replays, search trajectories, per-task settings, E2 choices and input manifests | Offline E1/E2/E3 record inspection; E1/E3 statistical reconstruction |
| `historical_e5` | Complete run, proposal, trajectory, replay, retrieval, RHS and settings records; two analyzer-required reference tables and schema notes | Offline E5 acceptance, target, timing, retrieval and cost checks |
| `e5_fixed_probe` | All donor and held-out probe/retiming records, settings and schema notes | Inspect E5 target references and donor-acquisition work; identical RHS files are in `historical_e5/rhs/` |
| `historical_m` | The frozen campaign plan, arm assignments and aggregate metrics named in Appendix F | Inspect the separate four-matrix M protocol and reconstruct its acceptance and paired deployment ratios |
| `mfem_inputs` | Six exact matrix/RHS/metadata triples | Supply the research35 numerical inputs; also writes the verified `mfem_inputs.tar.gz` into the output directory |

The frozen five-preset development bundle is included at
`shared/implementations/core/configs/m_control_bundle.json` and, identically,
`shared/implementations/extended/configs/rebuttal/rq3_m_control_bundle.json`.
The archived E5 corpus is at
`shared/implementations/extended/configs/rebuttal/task7_e5/corpus.json`.
These are required numerical-policy inputs, not neural-network checkpoints.

## Rebuild historical statistics

After preparing the bundles, the following commands perform offline analysis:

```bash
python3 experiments/historical_e123/run.py analyze -- \
  --bundle /absolute/path/to/atsolver-reproduction/historical_e123 \
  --output-dir /absolute/path/to/reconstructed-e123

python3 experiments/historical_e5/run.py analyze \
  --python /absolute/path/to/analysis-environment/bin/python -- \
  --bundle /absolute/path/to/atsolver-reproduction/historical_e5
```

E123 uses only the standard library; E5 requires NumPy and pandas. No API key or
numerical backend is needed for these commands. E123 reconstructs condition
coverage, E1 paired/search-cost summaries and E3 comparisons; the supplied
`data/E2_choices.jsonl` and settings expose E2 contract decisions, but the original
analyzer does not implement every E2-specific statistic. E5 reconstruction also
checks the unchanged corpus and actual RHSs. The complete fixed-probe records
allow acquisition and target-reference inspection without repeating those probes.

For the separate four-matrix M study, `historical_m/README.md` identifies the
pairing fields and provides an offline reconstruction command. This is not the
new 35-matrix five-preset comparison. The supplied aggregate records do not
constitute a full historical execution snapshot.

## Use the current numerical runners

Extended preparation commands accept
`--mfem-archive /absolute/path/to/atsolver-reproduction/mfem_inputs.tar.gz`.
For the core preparation script, whose original archive location is fixed, create
this local untracked link after unpacking:

```bash
mkdir -p shared/implementations/core/data
ln -s /absolute/path/to/atsolver-reproduction/mfem_inputs.tar.gz \
  shared/implementations/core/data/mfem_inputs.tar.gz
```

Do not replace an existing archive/link blindly. Follow the experiment README
for SuiteSparse downloads or a local cache, native builds, plans and provider
configuration. All original hash checks remain enabled.

| Operation | Supplied support | Still needed locally |
|---|---|---|
| Historical E1/E2/E3/E5 statistics | Original records and the analysis entry points above | Standard-library/analysis Python environment |
| Numerical replay under a current study | Replay implementation and exact research35 MFEM inputs; study-specific input preparation | Selected configurations/compatible plan, remaining matrices, native libraries and supported Linux resource environment |
| New searches under current studies | Main, ablation, matched-preset, bounded-tuning and transfer runners; required frozen control/corpus inputs | Prepared matrices/plans/native environment; provider credentials and explicit live opt-in for model arms |
| Exact historical E1/E5 execution snapshot | Historical settings, proposals and outcomes are available for inspection | The original complete runtime snapshot was not archived; current runners are not claimed to recover it |

Historical records permit reconstructing the saved evidence; fresh stochastic
search is a separate operation and is not expected to reproduce each old decision.
Supplementary m6/m8 banks, fixed-parent calibration assets and other current
study-specific prerequisites retain the scopes in their experiment READMEs.
