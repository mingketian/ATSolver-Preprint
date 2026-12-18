"""Three-dimensional workloads exist to make setup amortization measurable.

RQ3-M asks whether the controller trades a costlier reusable setup against a
cheaper marginal solve as the right-hand-side count grows. Measured on the
existing two-dimensional population that question has no answer to find: sparse
direct factorisation stays cheap at every grid size, so it wins at K = 2 and
still wins at K = 32, and the selected-setup-class curve is flat by
construction. Fill-in grows far faster in three dimensions, which is what opens
the crossover these generators are here to provide.

These tests pin the structural properties the amortization design depends on,
not the timings, which are machine-specific.
"""

from __future__ import annotations

import numpy as np
import pytest

from agentic_solver.benchmark.cases import BenchmarkCaseSpec, materialize_case
from agentic_solver.matrix_cases.generators import (
    generate_anisotropic_poisson_3d,
    generate_implicit_heat_3d,
    generate_poisson_3d,
)

GENERATORS_3D = ("poisson_3d", "anisotropic_poisson_3d", "implicit_heat_3d")


def test_grid_size_cubes_into_the_system_dimension() -> None:
    """An n^3 grid, not an n^2 one: the dimension is what drives fill-in."""

    for generator in GENERATORS_3D:
        case = materialize_case(
            BenchmarkCaseSpec(case_id=f"{generator}_n8", generator=generator, params={"n": 8})
        )
        assert case.A.shape == (512, 512), generator


def test_seven_point_stencil_has_the_expected_interior_row() -> None:
    """A 3-D Laplacian couples each interior node to six neighbours."""

    case = generate_poisson_3d("p", 6)
    A = case.A.tocsr()
    interior = 6 * 6 + 6 + 1 + 6 * 6  # a node with all six neighbours present
    row = A.getrow(interior).toarray().ravel()

    assert row[interior] == pytest.approx(6.0)
    assert int((row != 0).sum()) == 7


def test_three_dimensional_matrices_are_symmetric_positive_definite() -> None:
    for generator in GENERATORS_3D:
        case = materialize_case(
            BenchmarkCaseSpec(case_id=f"{generator}_n6", generator=generator, params={"n": 6})
        )
        A = case.A.toarray()

        assert np.allclose(A, A.T), generator
        assert np.all(np.linalg.eigvalsh(A) > 0.0), generator
        assert case.metadata.is_spd is True
        assert case.metadata.is_symmetric is True


def test_anisotropy_weights_only_the_first_axis() -> None:
    """Strong directional coupling is the property that discriminates preconditioners."""

    isotropic = generate_poisson_3d("iso", 6).A.tocsr()
    skewed = generate_anisotropic_poisson_3d("aniso", 6, anisotropy=50.0).A.tocsr()

    assert skewed.nnz == isotropic.nnz
    # The diagonal absorbs the reweighted axis, so it must grow, and the matrix
    # must stay far from the isotropic one it was derived from.
    assert skewed.diagonal().max() > isotropic.diagonal().max() * 10
    assert not np.allclose(skewed.toarray(), isotropic.toarray())


def test_heat_step_is_the_identity_plus_a_scaled_laplacian() -> None:
    laplacian = generate_poisson_3d("p", 6).A.toarray()
    heat = generate_implicit_heat_3d("h", 6, dt=0.25, diffusivity=2.0).A.toarray()

    assert np.allclose(heat, np.eye(216) + 0.25 * 2.0 * laplacian)


def test_direct_factorisation_fills_in_far_more_in_three_dimensions() -> None:
    """The property the amortization design rests on, stated as a test.

    At a matched system dimension the 3-D operator must produce a substantially
    denser factor than the 2-D one. Without that gap, a reusable multigrid setup
    can never repay its construction cost and the RQ3-M crossover does not
    exist.
    """

    scipy_sparse = pytest.importorskip("scipy.sparse")
    linalg = pytest.importorskip("scipy.sparse.linalg")
    from agentic_solver.matrix_cases.generators import generate_poisson_2d

    # 32^2 = 1024 and 10^3 = 1000: the same order of unknowns, different geometry.
    two_d = generate_poisson_2d("p2", 32).A
    three_d = generate_poisson_3d("p3", 10).A

    fill_2d = _factor_nnz(linalg, scipy_sparse, two_d)
    fill_3d = _factor_nnz(linalg, scipy_sparse, three_d)

    assert fill_3d > 2 * fill_2d, (fill_2d, fill_3d)


def _factor_nnz(linalg, scipy_sparse, A) -> int:
    lu = linalg.splu(scipy_sparse.csc_matrix(A))
    return int(lu.L.nnz + lu.U.nnz)


def test_generators_reject_a_degenerate_grid() -> None:
    for factory in (
        generate_poisson_3d,
        generate_anisotropic_poisson_3d,
        generate_implicit_heat_3d,
    ):
        with pytest.raises(ValueError):
            factory("bad", 1)


def test_heat_and_anisotropy_parameters_are_validated() -> None:
    with pytest.raises(ValueError):
        generate_implicit_heat_3d("bad", 4, dt=0.0)
    with pytest.raises(ValueError):
        generate_implicit_heat_3d("bad", 4, diffusivity=-1.0)
    with pytest.raises(ValueError):
        generate_anisotropic_poisson_3d("bad", 4, anisotropy=0.0)
