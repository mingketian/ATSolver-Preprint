# Release checks

This reorganization was checked without running a numerical experiment, making a
model/API call, fitting a control model, or training a baseline.

| Check | Result |
|---|---|
| Supplied core implementation preservation | 121 original non-README files byte-identical; original guide content retained |
| Experiment manifests | 15 manifests, 103 phases; all declared code/config/command targets exist |
| Navigation checks | 5 standard-library unit tests passed; all 103 phase dry-runs passed |
| Original runner help | 15 study entry points checked using the appropriate dependency environment |
| Core offline tests | 15 passed; one historical-bank artifact test excluded |
| Extended offline tests | 199 passed; one historical fitted-bundle/population artifact test excluded |
| Static source checks | Python/JSON/TOML parsed, shell syntax checked, internal imports and console entry points checked |
| Publication hygiene | Source plus explicitly listed reproduction materials; no author identifiers, credentials, neural checkpoints, caches or compiled executables |

The extended offline set comprises `test_schemas.py`, `test_rebuttal_feedback.py`,
`test_rebuttal_portfolio.py`, `test_rebuttal_cost_analysis.py`,
`test_rebuttal_task1_information_audit.py`, `test_rebuttal_cli_analysis_review.py`,
`test_rebuttal_delivery_all.py` and `test_rebuttal_audit_refresh.py`.
`test_default_profile_counts_and_protocols_use_real_bound_populations` was excluded
in that earlier test pass when fitted/corpus artifacts were external. The required
frozen bundle and E5 corpus have since been supplied; those earlier test counts
are not a claim of a new full-suite run. No missing artifact was replaced by a
fabricated observation. The E5 help check uses a
separate analysis environment with pandas, as documented.

These checks establish source integrity, navigation and offline behavior, not
fresh numerical reproducibility on every host. Study-specific input, native,
provider, plan and source-binding checks remain required on the execution host.
`MANIFEST.sha256` is the file-by-file integrity record for this source release.

## Reproduction-material update

The added delivery was checked offline without changing experimental records:

- All four bundles unpack successfully after archive/part and member SHA-256
  verification: 7 E123, 28 E5, 12 fixed-probe and 18 MFEM files.
- All 18 MFEM member hashes match the checked-in research35 input specification.
- Original record bytes are retained; the three repacked historical archives
  use anonymous ownership, fixed timestamps and no extended archive metadata.
- The published E123 command completes its record/replay assertions (668 task
  records and six comparison summaries). The published E5 command completes
  all existing assertions over 84 runs, 504 proposal/trajectory rows and 420
  measured replays, including corpus and RHS checks.
- The five standard-library launcher tests pass after the documentation update.
- Every distributed file is below 8 MiB; MFEM pieces are at most 4 MiB.

These checks reconstruct saved statistics and verify delivery interfaces; they
do not rerun a solver, search, training procedure or API call, and do not restore
a missing historical runtime snapshot.

## Definition and Appendix F alignment update

- All five bundles pass archive/member checks: the existing 65 files plus the
  three Appendix F files for the separate four-matrix M supplement.
- E123/E5/fixed-probe archives, MFEM parts, the frozen control bundle and the E5
  corpus retain their previous hashes. M plan and aggregate CSV bytes match
  their original records; only one local audit-path value in the published M
  arm-assignment copy is anonymized, as disclosed in its README.
- E5 paper deployment is reconstructed from each replay's preprocessing, setup
  and solve sum, then the five-replay median. Its paired reduction is 3.8%.
  The unchanged verified-deployment field includes verification and gives 3.7%.
  The four-phase record check has maximum floating-point error below 1e-12.
- API change is calculated from unrounded totals ($8.628264 and $11.343196),
  yielding 31.5% after one-decimal rounding.
- All eight root offline tests pass with NumPy and pandas: five existing
  launcher tests and three new E5 aggregation/accounting regression tests.
- The M README's offline command reproduces its published acceptance counts
  and paired deployment ratios using the recorded provider repetition labels.
- The two unrelated visual/provider report-building scripts are removed; no
  retained experiment entry point depends on them.

This update changes analysis definitions and documentation, not solver logic,
recorded measurements, study outcomes or original historical records. No model,
solver, training or search was run.

## Six-matrix configuration update

- `new_source` defaults to the separately named `subset6` panel: Hohn `fd12`
  and `sinc15`, plus the original two VDOL and two vanHeukelum matrices.
  The original ten-target manifest and Task 7B default are unchanged.
- Named-panel validation checks membership, original input hashes and plan
  bindings; changing a panel label on an existing plan is rejected.
- 63 Task 7 offline tests passed, with the real-input preflight excluded;
  six launcher tests passed. No solver/model call, download or experiment ran.
- The E5 donor-catalog checksum was aligned with the existing released CSV,
  which omits the two redundant execution-count columns. All 32 rows and
  retained fields match the original catalog. The corpus and its numerical
  records are unchanged; archive and corpus integrity checks remain enabled.

This update supplies a selected-subset configuration, not new six-matrix
results. Existing ten-matrix statistics retain their original population.
