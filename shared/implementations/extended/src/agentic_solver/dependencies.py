from __future__ import annotations

from importlib.util import find_spec

SCIPY_REQUIRED_MESSAGE = (
    "SciPy is required for Stage 1 solver execution. "
    "Install project dependencies before running real solver workflows."
)
NETWORKX_REQUIRED_MESSAGE = (
    "NetworkX is required for Stage 11 graph-Laplacian benchmark generation. "
    "Install project dependencies before running generated graph benchmark cases."
)
PYAMG_REQUIRED_MESSAGE = (
    "PyAMG is required for Stage 12 AMG preconditioner workflows. "
    "Install project dependencies before running PyAMG workflow benchmarks."
)
MATPLOTLIB_REQUIRED_MESSAGE = (
    "Matplotlib is required for Stage 13 convergence plots. "
    "Install project dependencies before generating report figures."
)


class MissingDependencyError(RuntimeError):
    pass


def module_available(module_name: str) -> bool:
    return find_spec(module_name) is not None


def scipy_available() -> bool:
    return module_available("scipy")


def networkx_available() -> bool:
    return module_available("networkx")


def pyamg_available() -> bool:
    return module_available("pyamg")


def matplotlib_available() -> bool:
    return module_available("matplotlib")


def dependency_report() -> dict[str, bool]:
    return {
        "matplotlib": matplotlib_available(),
        "networkx": networkx_available(),
        "numpy": module_available("numpy"),
        "pyamg": pyamg_available(),
        "pydantic": module_available("pydantic"),
        "scipy": scipy_available(),
    }


def require_scipy() -> None:
    if not scipy_available():
        raise MissingDependencyError(SCIPY_REQUIRED_MESSAGE)


def require_networkx() -> None:
    if not networkx_available():
        raise MissingDependencyError(NETWORKX_REQUIRED_MESSAGE)


def require_pyamg() -> None:
    if not pyamg_available():
        raise MissingDependencyError(PYAMG_REQUIRED_MESSAGE)


def require_matplotlib() -> None:
    if not matplotlib_available():
        raise MissingDependencyError(MATPLOTLIB_REQUIRED_MESSAGE)
