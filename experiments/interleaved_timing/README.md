# Supplementary interleaved timing: matched presets

## What this entry covers

The teacher-supplied sources are preserved at `shared/supplementary/memory/scripts/addendum_2a3a/`. They audit one completed four-arm matched-preset campaign, build its distinct selected workload/preset items, and replay those items interleaved. Identical selections share the same measurements. They do not rerun LLM selection and do not automatically establish that two historical campaigns used the same searches or model.

This is a source-and-instructions entry, not a new launcher manifest: the original scripts retain historical layout assumptions. No result files are included and no replay was run when packaging.

## Script map

| Source | Input and role | Execution |
| --- | --- | --- |
| `addendum_2a3a.py M_PRESETS_DIR OUT_DIR` | Reads `formal/manifest.json`, all 420 task searches/replays, `formal/summary.json`, and `formal_quarantine/`. Reconstructs acceptance, paired deployment, selection identity and failed-preset audit. | Offline; writes new audit files. |
| `addendum_replay.py items OUT.json` | Reads the selected configurations under `$ATSOLVER_STUDENT_ROOT/experiments/a_items/m_presets/formal`; groups identical workload/preset selections and assigns two workers. | Offline item preparation. |
| `addendum_replay.py run ITEMS.json --worker 0 --workers 2 --output DIR` | Replays the selected items, one warmup plus five measured passes, using the unchanged numerical runtime. Repeat with worker 1 in a second process. The current implementation's assignment is fixed to two workers. | Numerical; no LLM/API calls. |
| `addendum_replay.py load ITEMS.json --worker 0 --until STOP_FILE --output DIR` | Background numerical load helper; uses a stop-file condition. | Numerical load only, not an extra study arm; do not invoke for offline analysis. |
| `addendum_d.py ADDENDUM_JSON REPLAY_DIR OUT.md OUT.json` | Recomputes paired deployment from the interleaved measurements and shared selections; includes paired-matrix bootstrap. | Offline. |
| `addendum_tables.py` | Reads `addendum/addendum_2a3a.json` relative to the current working directory and emits the detailed paired/unsolved tables in `addendum/`. | Offline; no command-line arguments. |

## Offline reconstruction from delivered records

Use complete external records, not screenshots or summary-only files. Run with new output paths because some original table helpers overwrite their output filenames. Substitute absolute paths for the placeholders.

```bash
python /absolute/path/to/release/shared/supplementary/memory/scripts/addendum_2a3a/addendum_2a3a.py /absolute/path/to/delivered/m_presets /absolute/path/to/work/addendum
python /absolute/path/to/release/shared/supplementary/memory/scripts/addendum_2a3a/addendum_d.py /absolute/path/to/work/addendum/addendum_2a3a.json /absolute/path/to/delivered/addendum_replay /absolute/path/to/work/addendum/interleaved.md /absolute/path/to/work/addendum/addendum_d.json
cd /absolute/path/to/work
python /absolute/path/to/release/shared/supplementary/memory/scripts/addendum_2a3a/addendum_tables.py
```

The audit requires its full original tree, including the quarantine records that explain replaced infrastructure failures; do not invent empty records to satisfy the script. Interleaved results are read from six `replay-*.json` files per item. If these are already available, analysis is sufficient: do not rerun replay.

## Optional numerical replay layout

Only if a new numerical replay is explicitly intended, reconstruct the historical layout in a separate work copy, not inside the release:

```bash
mkdir -p /absolute/path/to/work/interleaved-runtime
cp -R /absolute/path/to/release/shared/implementations/extended/. /absolute/path/to/work/interleaved-runtime/
mkdir -p /absolute/path/to/work/interleaved-runtime/experiments/a_items
cp -R /absolute/path/to/delivered/m_presets /absolute/path/to/work/interleaved-runtime/experiments/a_items/m_presets
export ATSOLVER_STUDENT_ROOT=/absolute/path/to/work/interleaved-runtime
```

Build/install this copy's original extended dependencies and native workers on Linux/cgroup-v2. Restore the exact input matrix files required by its manifest. Keep the supplementary scripts at any absolute path: `addendum_replay.py` uses `ATSOLVER_STUDENT_ROOT`, not its own parent directory.

```bash
/absolute/path/to/extended-venv/bin/python /absolute/path/to/release/shared/supplementary/memory/scripts/addendum_2a3a/addendum_replay.py items /absolute/path/to/work/items.json
cd /absolute/path/to/work/interleaved-runtime
bash scripts/with_native_cgroup.sh /absolute/path/to/extended-venv/bin/python /absolute/path/to/release/shared/supplementary/memory/scripts/addendum_2a3a/addendum_replay.py run /absolute/path/to/work/items.json --worker 0 --workers 2 --output /absolute/path/to/work/new_interleaved_replays
```

Run worker 1 concurrently with the same item file and output root, each on its assigned CPU as in the intended timing protocol. These commands are illustrative dispatch instructions; do not claim the old measurements are recreated merely by moving source. Native version, hardware/load, input bytes and source bindings matter. `addendum_d.py` itself needs no historical source layout: it only consumes its explicit JSON/replay paths.

The shared CSV exporter is `shared/supplementary/memory/scripts/export/export_csv.py STUDY_DIR`. It expects both the operator-memory and matched-preset analysis trees described in `experiments/operator_memory_audit/README.md`; it writes CSV and performs no solve or API call.
