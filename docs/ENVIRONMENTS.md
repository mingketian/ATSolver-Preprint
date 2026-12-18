# Environments and offline checks

The root launcher uses the standard library and never installs dependencies.
Install each implementation in its own environment from the repository root:

```bash
python3 -m venv shared/implementations/core/.venv
shared/implementations/core/.venv/bin/pip install -e 'shared/implementations/core[dev,smac]'

python3 -m venv shared/implementations/extended/.venv
shared/implementations/extended/.venv/bin/pip install -e 'shared/implementations/extended[dev,smac]'
```

Use Python 3.11+ and each implementation's existing dependency declarations.
The extended implementation also retains its original `uv.lock`. Do not merge
the two environments or silently upgrade a pinned numerical dependency for a
matched experiment. For historical E5 statistics, install NumPy and pandas in an
analysis environment; E1/E2/E3 reconstruction uses the standard library.

Supply an interpreter explicitly, or let the launcher use the implementation's
`.venv/bin/python` if it exists:

```bash
python3 experiments/history_ablation/run.py prepare --runner-help \
  --python /absolute/path/to/extended/.venv/bin/python
```

Formal solver execution needs a Linux cgroup-v2 environment and native builds.
The launchers retain the implementation's cgroup wrapper for numerical phases;
they do not bypass memory limits. See `shared/implementations/core/README.md` and
`shared/implementations/extended/README.md` for build instructions. Native build
receipts bind to the local source paths: rebuild at the new location rather than
copying old binaries or receipts. Installation, builds and downloads are distinct
from running the numerical study.

For Mac/Lima, the retained extended helpers mount the **extended implementation
root**, not the repository root. Invoke the numerical CLI in the Linux guest at
its configured source path. Keep host and guest input/output paths distinct.

## Safe offline checks

These checks do not invoke a native solver, train a model, or call an API:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover -s tests -v

cd shared/implementations/extended
PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B -m pytest \
  -q -p no:cacheprovider tests/test_schemas.py \
  tests/test_rebuttal_feedback.py tests/test_rebuttal_portfolio.py \
  tests/test_rebuttal_cost_analysis.py
```

Run this separate core check from `shared/implementations/core`:

```bash
PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B -m pytest \
  -q -p no:cacheprovider -k 'not test_memory_design_and_banks'
```

The excluded core test checks the deliberately unbundled historical experience
banks. Other tests may require recorded artifacts, exact inputs or native builds;
do not treat a full test-suite invocation as an offline smoke test.

The shared launcher puts only the selected implementation on `PYTHONPATH` to avoid
accidentally importing another editable checkout. It passes original CLI arguments
unchanged, runs in that implementation's directory, and leaves all original plan,
source-hash, budget, prompt, verifier and acceptance checks in place.
