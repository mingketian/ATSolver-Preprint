"""Launch pytest safely for the repository's isolated-test wrapper."""

from __future__ import annotations

import multiprocessing
import os
import sys
import types
from pathlib import Path


def main() -> int:
    multiprocessing.freeze_support()
    repo_root = str(Path(__file__).resolve().parents[1])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    if os.environ.get("ATSOLVER_PYTEST_STUB_READLINE") == "1":
        # Pytest only imports readline for interactive helpers.  The isolated
        # suite is non-interactive, so a minimal module is sufficient when the
        # host's native extension cannot be imported safely.
        sys.modules["readline"] = types.ModuleType("readline")

    import pytest

    return int(pytest.main(sys.argv[1:]))


if __name__ == "__main__":
    raise SystemExit(main())
