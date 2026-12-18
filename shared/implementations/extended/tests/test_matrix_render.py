"""The renderer for contribution C2, and the invariant the contrast rests on.

C2 asks whether pixels add anything beyond the numeric card. That question only
has an answer if the numeric information is identical across the four channels
and the pixels are the only thing that varies. Everything here exists to protect
that property, or to protect a claim the renderer must not make.

Channel C sends no pixels, D the two structure views, E the two signed-magnitude
views, G all four. All four send the same card and the same render statistics.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from agentic_solver.evidence import RENDERER_VERSION, render_views


def _matrix(n: int = 200, seed: int = 0) -> sp.csr_matrix:
    A = sp.random(n, n, density=0.02, random_state=seed, format="csr")
    A = (A + sp.eye(n, format="csr")).tocsr()
    A.data[::3] *= -1.0
    return A


# --------------------------------------------------------------------------
# The invariant the C2 estimand depends on
# --------------------------------------------------------------------------


def test_render_statistics_do_not_depend_on_which_panels_are_sent() -> None:
    """Channels differ in pixels only, so the statistics must be one object.

    The renderer produces all four panels and the statistics together. A channel
    arm selects which panels to attach; it never re-renders. This test pins that
    the statistics are a pure function of the matrix, so selecting panels cannot
    perturb the numeric half of the prompt.
    """

    A = _matrix()

    first = render_views(A, bins=64, resolution=256)
    second = render_views(A, bins=64, resolution=256)

    assert first.stats == second.stats
    assert first.structure_png == second.structure_png
    assert first.positive_png == second.positive_png


def test_every_panel_is_produced_for_every_matrix() -> None:
    """Otherwise channel G would silently degrade to D or E on some inputs."""

    views = render_views(_matrix(), bins=64, resolution=256)

    for panel in (
        views.structure_png,
        views.structure_rcm_png,
        views.positive_png,
        views.negative_png,
    ):
        assert panel.startswith(b"\x89PNG"), "panel is not a PNG"
        assert len(panel) > 0


def test_the_renderer_version_is_recorded_with_the_output() -> None:
    """A changed renderer must invalidate comparisons made against the old one."""

    views = render_views(_matrix(), bins=32, resolution=128)

    assert views.stats["renderer_version"] == RENDERER_VERSION == "atsolver-render-v2"


# --------------------------------------------------------------------------
# What the images must not be taken to mean
# --------------------------------------------------------------------------


def test_structure_and_rcm_share_one_scale() -> None:
    """A shared normalisation is what makes the two structure panels comparable."""

    views = render_views(_matrix(), bins=64, resolution=256)

    assert "shared" in str(views.stats["structure_scale"]).lower()
    assert views.stats["structure_max_bin_count"] > 0


def test_rcm_uses_the_boolean_union_so_opposite_signs_cannot_erase_edges() -> None:
    """A + A.T would cancel a_ij = -a_ji and delete a real graph edge.

    The permutation must come from the sparsity pattern, not the numbers, so a
    skew-symmetric matrix must still reorder as a connected graph.
    """

    n = 64
    upper = sp.random(n, n, density=0.05, random_state=3, format="csr")
    skew = (upper - upper.T).tocsr()
    skew.setdiag(1.0)
    skew = skew.tocsr()
    skew.eliminate_zeros()

    views = render_views(skew, bins=32, resolution=128)

    # a numeric union would have cancelled the off-diagonals into an identity,
    # whose RCM bandwidth is 0; the Boolean union keeps them
    assert views.stats["bandwidth_rcm"] > 0


def test_magnitude_panels_are_clipped_to_a_declared_decade_window() -> None:
    """So a single huge coefficient cannot black out everything else."""

    views = render_views(_matrix(), bins=64, resolution=256)

    assert float(views.stats["clip_decades"]) == 12.0
    assert views.stats["global_max_abs"] > 0.0


# --------------------------------------------------------------------------
# Refusals
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "matrix",
    [
        sp.csr_matrix((0, 0)),
        sp.random(10, 12, density=0.3, random_state=1, format="csr"),
    ],
    ids=["empty", "rectangular"],
)
def test_a_matrix_that_cannot_be_viewed_is_refused(matrix: sp.csr_matrix) -> None:
    with pytest.raises(ValueError, match="nonempty square matrix"):
        render_views(matrix.tocsr())


def test_non_finite_coefficients_are_refused() -> None:
    A = _matrix(32)
    A.data[0] = np.inf

    with pytest.raises(ValueError, match="finite real coefficients"):
        render_views(A)
