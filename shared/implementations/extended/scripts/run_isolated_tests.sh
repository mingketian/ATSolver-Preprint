#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
export PYTHONPATH="$repo_root/src"
python_bin="${PYTHON_BIN:-${PYTHON:-python3}}"
if ! command -v "$python_bin" >/dev/null 2>&1; then
  printf 'Python interpreter is unavailable: %s\n' "$python_bin" >&2
  exit 127
fi
expected_import="$repo_root/src/agentic_solver/__init__.py"
observed_import="$($python_bin -c 'import pathlib,agentic_solver; print(pathlib.Path(agentic_solver.__file__).resolve())')"
if [[ "$observed_import" != "$expected_import" ]]; then
  printf 'Wrong agentic_solver import: expected=%s observed=%s\n' \
    "$expected_import" "$observed_import" >&2
  exit 2
fi

# Some Conda/macOS combinations ship an incompatible native readline module
# that aborts during pytest startup.  Probe it outside the test process and
# use the non-interactive launcher fallback only when that import is unsafe.
if ! { "$python_bin" -c 'import readline'; } >/dev/null 2>&1; then
  export ATSOLVER_PYTEST_STUB_READLINE=1
fi

test_files=0
passed_tests=0
for test_file in tests/test_*.py; do
  test_files=$((test_files + 1))
  if ! output=$($python_bin scripts/pytest_launcher.py -q "$test_file" 2>&1); then
    printf '%s\n' "$output" >&2
    printf 'FAILED: %s\n' "$test_file" >&2
    exit 1
  fi
  count=$(printf '%s\n' "$output" | sed -nE 's/^([0-9]+) passed.*$/\1/p' | tail -1)
  if [[ -z "$count" ]]; then
    printf '%s\n' "$output" >&2
    printf 'Unable to parse pytest pass count for %s\n' "$test_file" >&2
    exit 1
  fi
  passed_tests=$((passed_tests + count))
  printf 'PASS %s (%s tests)\n' "$test_file" "$count"
done

printf 'Isolated verification complete: %s tests across %s files passed.\n' \
  "$passed_tests" "$test_files"
