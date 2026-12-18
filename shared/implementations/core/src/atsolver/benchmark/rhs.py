from __future__ import annotations

import numpy as np

from atsolver.benchmark.case import MatrixCase


def rhs_for_seed(case: MatrixCase, seed: int) -> np.ndarray:
    if seed == 0:
        return case.rhs_vector()
    rng = np.random.default_rng(seed)
    rhs = rng.normal(size=case.dimension())
    norm = float(np.linalg.norm(rhs))
    if norm <= 1e-14:
        return np.ones(case.dimension(), dtype=float)
    return rhs / norm * np.sqrt(case.dimension())


def case_with_rhs_seed(case: MatrixCase, seed: int, suffix: str | None = None) -> MatrixCase:
    label = suffix or f"rhs{seed}"
    return MatrixCase(
        case_id=f"{case.case_id}::{label}",
        A=case.A,
        b=rhs_for_seed(case, int(seed)),
        metadata=case.metadata,
    )
