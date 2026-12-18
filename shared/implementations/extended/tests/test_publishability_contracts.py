from __future__ import annotations

import ast
from pathlib import Path


def test_production_code_has_no_optimization_sensitive_assertions() -> None:
    root = Path(__file__).resolve().parents[1]
    violations: list[str] = []
    for source_root in (root / "src", root / "scripts", root / "tools"):
        for path in source_root.rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            violations.extend(
                f"{path.relative_to(root)}:{node.lineno}"
                for node in ast.walk(tree)
                if isinstance(node, ast.Assert)
            )

    assert violations == []
