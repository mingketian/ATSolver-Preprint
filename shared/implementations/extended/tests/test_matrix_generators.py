from __future__ import annotations

from agentic_solver.dependencies import scipy_available


def test_poisson_generator_if_scipy_available() -> None:
    if not scipy_available():
        return
    from agentic_solver.matrix_cases.generators import generate_poisson_2d

    case = generate_poisson_2d("poisson_test", n=4)
    assert case.A.shape == (16, 16)
    assert case.b.shape == (16,)
    assert case.metadata.is_spd is True
