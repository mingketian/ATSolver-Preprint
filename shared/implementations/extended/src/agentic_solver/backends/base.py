"""Backend interfaces that keep agents independent from concrete solver libraries."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from agentic_solver.matrix_cases.case import MatrixCase
from agentic_solver.schemas import ExecutionTrace, MatrixProfile, WorkflowSpec


@dataclass
class SolverRunResult:
    """Structured result returned by every solver backend execution."""

    x: Any | None
    trace: ExecutionTrace
    raw_info: dict[str, Any] = field(default_factory=dict)


class SolverBackend(Protocol):
    """Protocol required by the Overleaf backend-abstraction design."""

    backend_id: str
    aliases: tuple[str, ...]

    def analyze_matrix(self, case: MatrixCase) -> MatrixProfile:
        """Return matrix features and confidence scores."""

        ...

    def build_preconditioner(self, case: MatrixCase, workflow: WorkflowSpec) -> Any:
        """Construct a preconditioner from a workflow configuration."""

        ...

    def solve(self, case: MatrixCase, workflow: WorkflowSpec) -> SolverRunResult:
        """Run one solver/preconditioner workflow and return structured logs."""

        ...

    def solve_multi_rhs(self, case: MatrixCase, workflow: WorkflowSpec, rhs_vectors: list[Any]) -> list[SolverRunResult]:
        """Run one workflow for several right-hand sides while reusing setup when possible."""

        ...


class BackendRegistry:
    """Resolve workflow backend ids to concrete backend implementations."""

    def __init__(self) -> None:
        """Create an initially empty backend registry."""
        self._backends: dict[str, SolverBackend] = {}

    def register(self, backend: SolverBackend) -> None:
        """Register a backend under its canonical id and aliases."""
        keys = {backend.backend_id, *backend.aliases}
        for key in keys:
            self._backends[key] = backend

    def get(self, backend_id: str) -> SolverBackend:
        """Return the backend implementation for a workflow backend id."""
        try:
            return self._backends[backend_id]
        except KeyError as exc:
            available = sorted(self._backends)
            raise KeyError(f"Unknown solver backend `{backend_id}`. Available backends: {available}") from exc

    def available_backend_ids(self) -> list[str]:
        """List canonical and alias ids accepted by this registry."""
        return sorted(self._backends)
