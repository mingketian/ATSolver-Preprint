# Supplementary related-operator memory audit

## Scope and provenance

This entry documents every teacher-supplied memory script under `shared/supplementary/memory/scripts/`. The historical exploratory m6/m8 study uses four selected related-operator settings and a Sonnet stand-in, not the paper's main model. The organized teacher runner described in `experiments/related_operators/README.md` is a separate maintained execution path; it must not be described as the byte-identical historical driver.

The release keeps the source, not matrices, recorded searches, generated experience cards, checkpoints, provider credentials or results. Existing delivered records can be analyzed without new experiments. This README does not launch any work.

## Historical layout and dependencies

`explore_memory.py`, `make_inputs.py`, `retr_items.py` and `m1_instrumented.py` compute the implementation root as `Path(__file__).resolve().parents[2]`. For their original execution behavior they must be located at:

```text
WORK_COPY/
  src/
  scripts/with_native_cgroup.sh
  .venv/
  experiments/explore_memory/
    explore_memory.py
    make_inputs.py
    retr_items.py
    m1_instrumented.py
    inputs/{m6,m8}/A.mtx
    inputs/inputs_manifest.json
    reference_configurations.json
    plans/
    memory/
    runs/
```

Restore this in an independent local copy only:

```bash
mkdir -p /absolute/path/to/work/operator-runtime
cp -R /absolute/path/to/release/shared/implementations/extended/. /absolute/path/to/work/operator-runtime/
mkdir -p /absolute/path/to/work/operator-runtime/experiments/explore_memory
cp -R /absolute/path/to/release/shared/supplementary/memory/scripts/explore_memory/. /absolute/path/to/work/operator-runtime/experiments/explore_memory/
export ATSOLVER_STUDENT_ROOT=/absolute/path/to/work/operator-runtime
```

Use a separate extended environment and matching native HYPRE/cgroup-v2 setup. The driver header binds its historical run to the then-current runtime plus local Anthropic patches. The shipped extended `run_rebuttal_six_slot.client_for` supports OpenAI/Gemini, not that historical Sonnet path; having an Anthropic provider module elsewhere is not enough. Exact fresh Sonnet reproduction additionally requires the matching patched runtime and original provider configuration. Do not silently replace the model or patch the runtime and call it the same experiment. Offline export/analysis of existing records does not require fresh API access.

Source movement/anonymization changes hashes; new plans must be prepared/frozen for an intentional new run. Historical hash checks must not be disabled.

## Inputs and preparation scripts

| Source | Required input / output |
| --- | --- |
| `explore_memory/make_inputs.py SOURCE_RUNTIME_ROOT` | Reads `outputs/hard-pool/workloads/hp-ind-L1-r0` and `outputs/ind-casestudy/workloads/hpx-ind-m8-f5010` beneath the supplied source root. Each requires `operator.npz`, `deploy.npy`, `meta.json`. Existing local `inputs/m6/A.mtx` and `inputs/m8/A.mtx` are checked against those operators; this script does not generate the matrices from scratch. It writes/checks RHS files and `inputs_manifest.json`. |
| `explore_memory/explore_memory.py prepare` | Requires `--provider-config`, `--references` with `reference_configurations`, `--version`, `--output`. Optional `--horizon`, `--per-action-timeout`, `--deadline`, `--tunables`, `--derived-feedback` must match the actual intended design, not be inferred from favorable outcomes. |
| `explore_memory.py freeze` | `--plan DRAFT --output FROZEN`; binds inputs, native host and source. |
| `explore_memory.py audit` | `--plan FROZEN --output DIR [--memory BANK]`; offline prompt/schema/parser audit. |
| `explore_memory.py ref-items` / `m1-items` | `--plan FROZEN --output ITEMS`; prepares declared reference or restart-diagnostic actions, without executing them. |

The reference configuration file, original provider JSON and exact operator inputs are external prerequisites. No hidden default file in the anonymous release replaces them.

## Searches, experience and numerical replay

The original driver provides:

```text
search --plan FROZEN --case m6|m8|m6r1|m8r1 --rep REP --exp EXPERIMENT
       [--memory BANK] --output RUN_ROOT --spend-root ALL_RUNS
       --allow-live-api --spend-cap ACTUAL_CAP --prior-spend ACTUAL_PRIOR
build-memory --plan FROZEN --searches SOURCE_RUN_DIR [SOURCE_RUN_DIR ...] --output BANK
replay --plan FROZEN --items ITEMS --worker 0|1 --workers 2 --measured 3 --output REPLAY_DIR
```

`search` executes numerical trials and paid model calls. `build-memory` converts actual source-search records, including success and failure executions, into cards; it is not donor discovery. `replay` performs isolated numerical execution with no new model decision. Use both worker indices in the interleaved replay protocol, with the same item list/output and intended fixed CPU/load conditions.

`run_em.sh` is the historical Linux/cgroup launcher. It expects `ATSOLVER_STUDENT_ROOT`, local `.venv/bin/python`, and an optional `CPU` (default 2); it clears provider keys and reads the Anthropic key from external `KEY_FILE` only for `search`. It must not be used on the current OpenAI/Gemini path as though it supplied those keys. `chain.sh` and `chain2.sh` sequence historical experiment/case/repetition lists using `PLAN`, `OUT`, `EXP`/`MEMORY` or encoded bank names. They embed the historical spending numbers; inspect them, but do not launch them blindly for a new campaign or reuse their recorded budget as a new authorization.

Additional replay preparation and diagnostics:

| Script | Exact interface and purpose |
| --- | --- |
| `sel_items.py OUT.json RUNDIR [RUNDIR ...]` | Extract each actual selected configuration; skip searches without one. |
| `retr_items.py OUT.json BANK.json:TARGET [BANK.json:TARGET ...]` | Replay a bank incumbent as-is on the target, without LLM adaptation. Needs the historical runtime layout. |
| `final_items.py OUT.json REF_ITEMS.json SEL_ITEMS.json RETR_ITEMS.json` | Combine unique keys, fixed-seed shuffle, alternate between two workers. |
| `m1_instrumented.py --matrix A --rhs B --krylov K --max-iter N --output JSON` | Numerical restart diagnostic using the native executable and local `reference_configurations.json`; not offline analysis. |
| `peek.py RUN_DIR` | Read provider audit files to inspect responses. Do not publish raw prompts/responses without checking their contents. |
| `wall_breakdown.py RUN_ROOT` | Print model/numerical/search components from `RUN_ROOT/*/*/search.json`; no API or solves. |

## Offline analysis of complete delivered records

These commands only read actual recorded searches/replays. Use fresh external output paths.

```bash
python /absolute/path/to/release/shared/supplementary/memory/scripts/explore_memory/analyze_em.py --runs /absolute/path/to/delivered/explore-memory/runs/v1 --refs /absolute/path/to/delivered/explore-memory/reference_replays --replays /absolute/path/to/delivered/explore-memory/final_replays --out-md /absolute/path/to/work/searches.md --out-json /absolute/path/to/work/searches.json
python /absolute/path/to/release/shared/supplementary/memory/scripts/explore_memory/final_tables.py /absolute/path/to/work/searches.json /absolute/path/to/delivered/explore-memory/final_replays /absolute/path/to/work/final_tables.md /absolute/path/to/work/final_tables.json
python /absolute/path/to/release/shared/supplementary/memory/scripts/explore_memory/wall_breakdown.py /absolute/path/to/delivered/explore-memory/runs/v1
```

`analyze_em.py` accepts multiple `--runs` directories and expects actual reference/selected replay records. `final_tables.py` uses its four fixed cell definitions, reference names, task IDs and experiment names; it is an analysis of this documented study, not a general-purpose new benchmark. It uses one warmup plus three measured replays for the final pass.

The verification helper checks bank provenance, prompts, no carried solver state, and the recorded restart instrumentation:

```bash
STUDENT_SRC=/absolute/path/to/release/shared/implementations/extended/src python /absolute/path/to/release/shared/supplementary/memory/scripts/verification/verify_1abc.py /absolute/path/to/delivered/explore-memory /absolute/path/to/work/verification.json
```

It requires the complete original `memory/`, `runs/`, `plans/v1.frozen.json`, `m1/`, provider audits and referenced provenance files; it does not recreate missing evidence.

## CSV exports and optional report source

`export/export_csv.py STUDY_DIR` reads:

```text
STUDY_DIR/explore-memory/results/final_tables.json
STUDY_DIR/a-items/addendum/addendum_2a3a.json
STUDY_DIR/a-items/addendum/addendum_d.json
```

It writes new `csv/` directories beneath those result roots and refuses existing CSV destinations. Execute against an external analysis copy, not the tracked source tree.

`summary_zh/make_summary_zh.py STUDY_DIR OUT.tex` is a report generator, not a solver. It additionally reads wall breakdown, verification, instrumentation, RHS checks, original plans/provider files, `PROGRESS.md` and `PLAN.md`; its header lists the exact filenames. It also needs `summary_zh_template.tex` beside the script. That prose/report template is not in this release, so this source is retained for inspection rather than claimed to render a complete report without the external template.

## Interpreting costs

Use complete source-search records, including discarded source discoveries, and charge each physical execution once. Separate existing-bank target-search savings from incremental acquisition and construction/loading costs. Do not treat a source run reused as a no-memory control as two separate executions. The numerical and API ledgers answer different questions and stay separate. Fresh teacher-runner experiments, historical supplementary audits and the main-model experiments must remain identifiable.
