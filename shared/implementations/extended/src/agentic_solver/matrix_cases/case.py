from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from agentic_solver.schemas import ProblemMetadata


@dataclass
class MatrixCase:
    case_id: str
    A: Any
    b: Any
    metadata: ProblemMetadata = field(default_factory=ProblemMetadata)

    def __post_init__(self) -> None:
        self.validate_shape()

    def rhs_vector(self) -> np.ndarray:
        return np.asarray(self.b, dtype=float).reshape(-1)

    def dimension(self) -> int:
        return int(self.A.shape[0])

    def validate_shape(self) -> None:
        if not self.case_id:
            raise ValueError("case_id must not be empty")
        if not hasattr(self.A, "shape"):
            raise ValueError("A must have a shape")
        if len(self.A.shape) != 2:
            raise ValueError("A must be two-dimensional")
        n_rows, n_cols = self.A.shape
        if n_rows != n_cols:
            raise ValueError(f"A must be square, got shape {self.A.shape}")
        b = np.asarray(self.b).reshape(-1)
        if b.shape[0] != n_rows:
            raise ValueError(f"b length {b.shape[0]} does not match A dimension {n_rows}")
        if not np.all(np.isfinite(b.astype(float))):
            raise ValueError("b must contain only finite values")
