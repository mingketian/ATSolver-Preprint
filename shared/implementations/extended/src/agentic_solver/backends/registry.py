"""Default backend registry for the SciPy/PyAMG AutoPreconditioner runtime."""

from __future__ import annotations

from agentic_solver.backends.base import BackendRegistry
from agentic_solver.backends.scipy_backend import ScipyPyAMGBackend


def build_default_backend_registry() -> BackendRegistry:
    """Build the backend registry used by default runtime and CLI commands."""
    registry = BackendRegistry()
    registry.register(ScipyPyAMGBackend())
    return registry


DEFAULT_BACKEND_REGISTRY = build_default_backend_registry()
