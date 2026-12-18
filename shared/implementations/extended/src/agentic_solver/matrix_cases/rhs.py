"""Deterministic right-hand-side utilities for single- and multi-RHS studies."""

from __future__ import annotations

import numpy as np

from agentic_solver.matrix_cases.case import MatrixCase


def rhs_for_seed(case: MatrixCase, seed: int) -> np.ndarray:
    """Return a reproducible RHS vector for a case and integer seed."""
    if seed == 0:
        return case.rhs_vector()
    rng = np.random.default_rng(seed)
    rhs = rng.normal(size=case.dimension())
    norm = float(np.linalg.norm(rhs))
    if norm <= 1e-14:
        return np.ones(case.dimension(), dtype=float)
    return rhs / norm * np.sqrt(case.dimension())


def rhs_batch_for_seeds(case: MatrixCase, rhs_seeds: list[int]) -> list[np.ndarray]:
    """Materialize a fixed RHS batch from a list of seeds."""
    return [rhs_for_seed(case, int(seed)) for seed in rhs_seeds]


def case_with_rhs_seed(case: MatrixCase, seed: int, suffix: str | None = None) -> MatrixCase:
    """Create a case sharing A and metadata but using one deterministic RHS seed."""
    label = suffix or f"rhs{seed}"
    return MatrixCase(
        case_id=f"{case.case_id}::{label}",
        A=case.A,
        b=rhs_for_seed(case, int(seed)),
        metadata=case.metadata,
    )
