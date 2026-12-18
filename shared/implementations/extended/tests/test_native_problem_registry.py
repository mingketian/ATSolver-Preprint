from __future__ import annotations

import pytest

from agentic_linear_solver.problems import load_problem


@pytest.mark.parametrize("name", ["v3::removed", "sequence-step::removed"])
def test_removed_problem_names_fail_with_registry_error(name: str) -> None:
    with pytest.raises(ValueError, match="Unknown problem"):
        load_problem(name)
