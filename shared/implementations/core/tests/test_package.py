import importlib
import pkgutil
from pathlib import Path

import atsolver

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {
    ".git",
    ".venv",
    ".native-deps",
    ".hypre-native-deps",
    "__pycache__",
    "outputs",
    ".ruff_cache",
    ".pytest_cache",
}


def test_every_module_imports():
    names = [m.name for m in pkgutil.walk_packages(atsolver.__path__, "atsolver.")]
    for name in names:
        importlib.import_module(name)
    assert len(names) > 50


def test_repository_text_is_ascii():
    offenders = []
    for path in ROOT.rglob("*"):
        if (
            not path.is_file()
            or SKIP_DIRS.intersection(path.parts)
            or "matrices" in path.parts
            or path.parts[-2:-1] == ("ind",)
        ):
            continue
        if path.suffix in {".gz", ".mtx", ".mat", ".txt"} and "data" in path.parts:
            continue
        if any(part.endswith(".egg-info") for part in path.parts):
            continue
        try:
            path.read_bytes().decode("ascii")
        except UnicodeDecodeError:
            offenders.append(str(path.relative_to(ROOT)))
    assert offenders == []
