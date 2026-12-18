from __future__ import annotations

import numpy as np

from agentic_solver.dependencies import require_networkx, require_scipy
from agentic_solver.matrix_cases.case import MatrixCase
from agentic_solver.schemas import ProblemMetadata


def _advisor_laplacian_2d(n: int):
    """Exact five-point operator used by the advisor development population."""

    import scipy.sparse as sp

    main = 4.0 * np.ones(n * n)
    side = -1.0 * np.ones(n * n - 1)
    side[np.arange(1, n * n) % n == 0] = 0.0
    updown = -1.0 * np.ones(n * n - n)
    return sp.diags(
        [main, side, side, updown, updown],
        [0, -1, 1, -n, n],
        format="csr",
    )


def _advisor_case(case_id: str, matrix, metadata: ProblemMetadata) -> MatrixCase:
    matrix = matrix.tocsr().astype(np.float64)
    matrix.sum_duplicates()
    matrix.sort_indices()
    return MatrixCase(
        case_id=case_id,
        A=matrix,
        b=np.ones(matrix.shape[0], dtype=float),
        metadata=metadata,
    )


def generate_advisor_scaled_spd(
    case_id: str, *, n: int, decades: float
) -> MatrixCase:
    """Exact seeded ``scaledspd`` generator from the clean advisor runner."""

    if n < 2 or decades <= 0:
        raise ValueError("advisor scaledspd requires n >= 2 and decades > 0")
    require_scipy()
    import scipy.sparse as sp

    matrix = _advisor_laplacian_2d(n)
    rng = np.random.default_rng(20260831)
    exponents = rng.uniform(-decades / 2.0, decades / 2.0, size=matrix.shape[0])
    diagonal = sp.diags(np.power(10.0, exponents))
    return _advisor_case(
        case_id,
        diagonal @ matrix @ diagonal,
        ProblemMetadata(
            family="development/scaledspd",
            is_spd=True,
            is_symmetric=True,
            is_indefinite=False,
            source="advisor_development_generator",
            notes="exact clean-runner scaledspd generator; RNG seed 20260831",
        ),
    )


def generate_advisor_advdiff2d(
    case_id: str, *, n: int, peclet: float
) -> MatrixCase:
    """Exact centered advection perturbation from the advisor runner."""

    if n < 2:
        raise ValueError("advisor advdiff2d requires n >= 2")
    require_scipy()
    matrix = _advisor_laplacian_2d(n).tolil()
    h = 1.0 / (n + 1)
    coefficient = peclet * h / 2.0
    for index in range(n * n):
        if (index + 1) % n != 0:
            matrix[index, index + 1] += -coefficient
        if index % n != 0:
            matrix[index, index - 1] += coefficient
    return _advisor_case(
        case_id,
        matrix,
        ProblemMetadata(
            family="development/advdiff2d",
            is_spd=False,
            is_symmetric=False,
            source="advisor_development_generator",
            notes="exact clean-runner advdiff2d generator",
        ),
    )


def generate_advisor_shifted_laplacian(
    case_id: str, *, n: int, shift: float
) -> MatrixCase:
    """Exact indefinite Laplacian-minus-shift advisor development case."""

    if n < 2 or shift <= 0:
        raise ValueError("advisor shiftedlap2d requires n >= 2 and shift > 0")
    require_scipy()
    import scipy.sparse as sp

    matrix = _advisor_laplacian_2d(n)
    return _advisor_case(
        case_id,
        matrix - shift * sp.identity(matrix.shape[0], format="csr"),
        ProblemMetadata(
            family="development/shiftedlap2d",
            is_spd=False,
            is_symmetric=True,
            is_indefinite=True,
            source="advisor_development_generator",
            notes="exact clean-runner shiftedlap2d generator",
        ),
    )


def generate_advisor_saddle_point(case_id: str, *, n: int) -> MatrixCase:
    """Exact seeded saddle-point construction from the advisor runner."""

    if n < 2:
        raise ValueError("advisor saddlepoint2d requires n >= 2")
    require_scipy()
    import scipy.sparse as sp

    velocity = _advisor_laplacian_2d(n)
    pressure_size = velocity.shape[0] // 4
    rng = np.random.default_rng(20260908)
    width = velocity.shape[0] - pressure_size
    rest = sp.random(
        pressure_size,
        width,
        density=2.0 / width,
        format="csr",
        random_state=rng,
    )
    rest.data[:] = rng.standard_normal(rest.nnz)
    coupling = sp.hstack(
        [sp.identity(pressure_size, format="csr"), rest], format="csr"
    )
    zero = sp.csr_matrix((pressure_size, pressure_size))
    matrix = sp.bmat(
        [[velocity, coupling.T], [coupling, zero]], format="csr"
    )
    return _advisor_case(
        case_id,
        matrix,
        ProblemMetadata(
            family="development/saddlepoint2d",
            is_spd=False,
            is_symmetric=True,
            is_indefinite=True,
            has_block_structure=True,
            source="advisor_development_generator",
            notes="exact clean-runner saddlepoint2d generator; RNG seed 20260908",
        ),
    )


def generate_poisson_2d(case_id: str, n: int) -> MatrixCase:
    if n < 2:
        raise ValueError("n must be at least 2 for poisson_2d")
    require_scipy()
    import scipy.sparse as sp

    one_dim = sp.diags(
        diagonals=[-np.ones(n - 1), 2.0 * np.ones(n), -np.ones(n - 1)],
        offsets=[-1, 0, 1],
        shape=(n, n),
        format="csr",
    )
    identity = sp.eye(n, format="csr")
    A = sp.kron(identity, one_dim, format="csr") + sp.kron(one_dim, identity, format="csr")
    b = np.ones(n * n, dtype=float)
    return MatrixCase(
        case_id=case_id,
        A=A.tocsr(),
        b=b,
        metadata=ProblemMetadata(
            family="poisson_2d",
            is_spd=True,
            is_symmetric=True,
            is_indefinite=False,
            source="generated",
        ),
    )


def _laplacian_1d(n: int):
    """Return the 1-D three-point Laplacian used to build tensor-product stencils."""

    import scipy.sparse as sp

    return sp.diags(
        diagonals=[-np.ones(n - 1), 2.0 * np.ones(n), -np.ones(n - 1)],
        offsets=[-1, 0, 1],
        shape=(n, n),
        format="csr",
    )


def _laplacian_3d(n: int, *, weights: tuple[float, float, float] = (1.0, 1.0, 1.0)):
    """Return the seven-point Laplacian on an n^3 grid with per-axis weights.

    Three dimensions are not a cosmetic variation on the 2-D stencil. Sparse
    direct factorisation fills in far more aggressively in 3-D, so setup cost
    grows steeply while a multigrid hierarchy stays close to linear. That gap is
    what creates a genuine setup-versus-solve tradeoff: in 2-D a direct solve is
    cheap enough that no amount of right-hand sides makes an expensive reusable
    preconditioner worthwhile, and the amortisation question has no answer to
    find.
    """

    import scipy.sparse as sp

    one_dim = _laplacian_1d(n)
    identity = sp.eye(n, format="csr")
    wx, wy, wz = weights
    return (
        wx * sp.kron(sp.kron(identity, identity, format="csr"), one_dim, format="csr")
        + wy * sp.kron(sp.kron(identity, one_dim, format="csr"), identity, format="csr")
        + wz * sp.kron(sp.kron(one_dim, identity, format="csr"), identity, format="csr")
    ).tocsr()


def generate_poisson_3d(case_id: str, n: int) -> MatrixCase:
    """Generate the seven-point Poisson system on an n^3 grid."""

    if n < 2:
        raise ValueError("n must be at least 2 for poisson_3d")
    require_scipy()

    A = _laplacian_3d(n)
    b = np.ones(n**3, dtype=float)
    return MatrixCase(
        case_id=case_id,
        A=A,
        b=b,
        metadata=ProblemMetadata(
            family="poisson_3d",
            is_spd=True,
            is_symmetric=True,
            is_indefinite=False,
            source="generated",
        ),
    )


def generate_anisotropic_poisson_3d(
    case_id: str, n: int, anisotropy: float = 100.0
) -> MatrixCase:
    """Generate an axis-anisotropic Poisson system on an n^3 grid.

    Strong anisotropy is what separates preconditioners that respect the
    direction of strong coupling from those that do not, so a portfolio whose
    members all behave alike on isotropic problems becomes discriminative here.
    """

    if n < 2:
        raise ValueError("n must be at least 2 for anisotropic_poisson_3d")
    if anisotropy <= 0.0:
        raise ValueError("anisotropy must be positive for anisotropic_poisson_3d")
    require_scipy()

    A = _laplacian_3d(n, weights=(float(anisotropy), 1.0, 1.0))
    b = np.ones(n**3, dtype=float)
    return MatrixCase(
        case_id=case_id,
        A=A,
        b=b,
        metadata=ProblemMetadata(
            family="anisotropic_poisson_3d",
            is_spd=True,
            is_symmetric=True,
            is_indefinite=False,
            source="generated",
        ),
    )


def generate_implicit_heat_3d(
    case_id: str, n: int, dt: float = 0.1, diffusivity: float = 1.0
) -> MatrixCase:
    """Generate the SPD system from one implicit heat-equation step in 3-D."""

    if n < 2:
        raise ValueError("n must be at least 2 for implicit_heat_3d")
    if dt <= 0.0:
        raise ValueError("dt must be positive for implicit_heat_3d")
    if diffusivity <= 0.0:
        raise ValueError("diffusivity must be positive for implicit_heat_3d")
    require_scipy()
    import scipy.sparse as sp

    laplacian = _laplacian_3d(n)
    A = (sp.eye(n**3, format="csr") + float(dt) * float(diffusivity) * laplacian).tocsr()
    b = np.ones(n**3, dtype=float)
    return MatrixCase(
        case_id=case_id,
        A=A,
        b=b,
        metadata=ProblemMetadata(
            family="implicit_heat_3d",
            is_spd=True,
            is_symmetric=True,
            is_indefinite=False,
            source="generated",
        ),
    )


def generate_implicit_heat_2d(case_id: str, n: int, dt: float = 0.1, diffusivity: float = 1.0) -> MatrixCase:
    """Generate the SPD linear system from one implicit heat-equation time step."""
    if n < 2:
        raise ValueError("n must be at least 2 for implicit_heat_2d")
    if dt <= 0.0:
        raise ValueError("dt must be positive for implicit_heat_2d")
    if diffusivity <= 0.0:
        raise ValueError("diffusivity must be positive for implicit_heat_2d")
    require_scipy()
    import scipy.sparse as sp

    one_dim = sp.diags(
        diagonals=[-np.ones(n - 1), 2.0 * np.ones(n), -np.ones(n - 1)],
        offsets=[-1, 0, 1],
        shape=(n, n),
        format="csr",
    )
    identity_1d = sp.eye(n, format="csr")
    laplacian = sp.kron(identity_1d, one_dim, format="csr") + sp.kron(one_dim, identity_1d, format="csr")
    identity = sp.eye(n * n, format="csr")
    A = identity + float(dt) * float(diffusivity) * laplacian
    b = np.ones(n * n, dtype=float)
    return MatrixCase(
        case_id=case_id,
        A=A.tocsr(),
        b=b,
        metadata=ProblemMetadata(
            family="implicit_heat_2d",
            pde_type="time_dependent_heat_equation",
            discretization="implicit_euler_finite_difference_5_point",
            matrix_origin="pde_time_stepping_implicit_heat",
            is_spd=True,
            is_symmetric=True,
            is_indefinite=False,
            source="generated_pde_implicit_heat",
            notes=f"Implicit heat step A = I + dt*kappa*L with dt={dt}, diffusivity={diffusivity}.",
        ),
    )


def generate_diagonal_dominant(case_id: str, n: int, density: float = 0.05, seed: int = 0) -> MatrixCase:
    if n < 2:
        raise ValueError("n must be at least 2")
    if density <= 0.0 or density > 1.0:
        raise ValueError("density must be in (0, 1]")
    require_scipy()
    import scipy.sparse as sp

    rng = np.random.default_rng(seed)
    dense = rng.normal(size=(n, n))
    mask = rng.random(size=(n, n)) < density
    dense = dense * mask
    np.fill_diagonal(dense, 0.0)
    row_abs_sum = np.sum(np.abs(dense), axis=1)
    diag = row_abs_sum + 1.0
    np.fill_diagonal(dense, diag)
    b = np.ones(n, dtype=float)
    return MatrixCase(
        case_id=case_id,
        A=sp.csr_matrix(dense),
        b=b,
        metadata=ProblemMetadata(
            family="diagonal_dominant_random",
            is_spd=None,
            is_symmetric=False,
            source="generated",
        ),
    )


def generate_bad_case(case_id: str) -> MatrixCase:
    require_scipy()
    import scipy.sparse as sp

    A = sp.diags([1.0, 1e-14, 0.0], offsets=0, shape=(3, 3), format="csr")
    b = np.ones(3, dtype=float)
    return MatrixCase(
        case_id=case_id,
        A=A,
        b=b,
        metadata=ProblemMetadata(
            family="singular_bad_case",
            is_spd=False,
            is_symmetric=True,
            is_indefinite=None,
            source="generated",
        ),
    )


def generate_inconsistent_zero_row(case_id: str, n: int) -> MatrixCase:
    """Generate a symmetric singular system with the impossible equation 0 = 1."""
    if n < 3:
        raise ValueError("n must be at least 3 for inconsistent_zero_row")
    require_scipy()
    import scipy.sparse as sp

    active_n = n - 1
    active = sp.diags(
        [-np.ones(active_n - 1), 2.0 * np.ones(active_n), -np.ones(active_n - 1)],
        offsets=[-1, 0, 1],
        shape=(active_n, active_n),
        format="csr",
    )
    A = sp.block_diag((active, sp.csr_matrix((1, 1))), format="csr")
    b = np.ones(n, dtype=float)
    return MatrixCase(
        case_id=case_id,
        A=A,
        b=b,
        metadata=ProblemMetadata(
            family="inconsistent_zero_row",
            domain="numerical_linear_algebra",
            matrix_origin="formal_mathematical_screening",
            trust_level="high",
            is_spd=False,
            is_symmetric=True,
            has_nullspace=True,
            allow_direct=False,
            prefer_iterative=True,
            source="generated_screening",
            notes="The final equation is exactly 0 = 1, so Ax=b is inconsistent.",
        ),
    )


def generate_compatible_singular_laplacian(
    case_id: str,
    n: int,
    components: int = 1,
    *,
    zero_rhs: bool = False,
) -> MatrixCase:
    """Generate a singular graph Laplacian with a provably compatible RHS."""
    if n < 4:
        raise ValueError("n must be at least 4 for compatible_singular_laplacian")
    if components < 1 or components > n // 2:
        raise ValueError("components must be in [1, n//2]")
    require_scipy()
    import scipy.sparse as sp

    sizes = [n // components] * components
    for index in range(n % components):
        sizes[index] += 1
    blocks = []
    for size in sizes:
        off = -np.ones(size - 1)
        diagonal = 2.0 * np.ones(size)
        diagonal[0] = diagonal[-1] = 1.0
        blocks.append(
            sp.diags(
                [off, diagonal, off],
                offsets=[-1, 0, 1],
                shape=(size, size),
                format="csr",
            )
        )
    A = sp.block_diag(blocks, format="csr")
    if zero_rhs:
        b = np.zeros(n, dtype=float)
    else:
        x_reference = np.linspace(-1.0, 1.0, n, dtype=float)
        b = np.asarray(A @ x_reference, dtype=float)
    return MatrixCase(
        case_id=case_id,
        A=A,
        b=b,
        metadata=ProblemMetadata(
            family=(
                "compatible_singular_zero_rhs_laplacian"
                if zero_rhs
                else "compatible_singular_laplacian"
            ),
            domain="graph_scientific_computing",
            pde_type="network_diffusion",
            matrix_origin="formal_mathematical_screening",
            trust_level="high",
            is_spd=False,
            is_symmetric=True,
            is_graph_laplacian=True,
            has_nullspace=True,
            allow_direct=False,
            prefer_iterative=True,
            source="generated_screening",
            notes=(
                "Singular compatible system with b=0."
                if zero_rhs
                else "Singular compatible system constructed as b=A*x_reference."
            ),
        ),
    )


def generate_convection_diffusion_2d(case_id: str, n: int, convection_strength: float = 3.0) -> MatrixCase:
    if n < 2:
        raise ValueError("n must be at least 2 for convection_diffusion_2d")
    require_scipy()
    import scipy.sparse as sp

    diffusion_1d = sp.diags(
        diagonals=[-np.ones(n - 1), 2.0 * np.ones(n), -np.ones(n - 1)],
        offsets=[-1, 0, 1],
        shape=(n, n),
        format="csr",
    )
    # Upwind-like first derivative term; intentionally nonsymmetric.
    convection_1d = sp.diags(
        diagonals=[np.ones(n), -np.ones(n - 1)],
        offsets=[0, -1],
        shape=(n, n),
        format="csr",
    )
    identity = sp.eye(n, format="csr")
    A = (
        sp.kron(identity, diffusion_1d, format="csr")
        + sp.kron(diffusion_1d, identity, format="csr")
        + convection_strength * sp.kron(identity, convection_1d, format="csr")
    )
    b = np.ones(n * n, dtype=float)
    return MatrixCase(
        case_id=case_id,
        A=A.tocsr(),
        b=b,
        metadata=ProblemMetadata(
            family="convection_diffusion_2d",
            is_spd=False,
            is_symmetric=False,
            is_indefinite=None,
            source="generated",
        ),
    )


def generate_zero_diagonal_nonsingular(case_id: str, n: int) -> MatrixCase:
    if n < 2:
        raise ValueError("n must be at least 2 for zero_diagonal_nonsingular")
    require_scipy()
    import scipy.sparse as sp

    dense = np.zeros((n, n), dtype=float)
    for i in range(n):
        dense[i, (i + 1) % n] = 1.0
        dense[i, (i - 1) % n] = -0.25
    dense[:, -1] += 0.05
    b = np.ones(n, dtype=float)
    return MatrixCase(
        case_id=case_id,
        A=sp.csr_matrix(dense),
        b=b,
        metadata=ProblemMetadata(
            family="zero_diagonal_nonsingular",
            is_spd=False,
            is_symmetric=False,
            is_indefinite=None,
            source="generated",
        ),
    )


def generate_ill_conditioned_spd(case_id: str, n: int, condition_scale: float = 1e6) -> MatrixCase:
    if n < 3:
        raise ValueError("n must be at least 3 for ill_conditioned_spd")
    if condition_scale <= 1.0:
        raise ValueError("condition_scale must be greater than 1")
    require_scipy()
    import scipy.sparse as sp

    diagonal = np.geomspace(1.0, condition_scale, n)
    off_diagonal = -0.01 * np.sqrt(diagonal[:-1] * diagonal[1:])
    A = sp.diags(
        diagonals=[off_diagonal, diagonal, off_diagonal],
        offsets=[-1, 0, 1],
        shape=(n, n),
        format="csr",
    )
    b = np.ones(n, dtype=float)
    return MatrixCase(
        case_id=case_id,
        A=A,
        b=b,
        metadata=ProblemMetadata(
            family="ill_conditioned_spd",
            is_spd=True,
            is_symmetric=True,
            is_indefinite=False,
            source="generated",
        ),
    )


def generate_shifted_graph_laplacian(
    case_id: str,
    n: int,
    shift: float = 1e-2,
    components: int = 1,
) -> MatrixCase:
    if n < 2:
        raise ValueError("n must be at least 2 for shifted_graph_laplacian")
    if shift <= 0.0:
        raise ValueError("shift must be positive")
    if components < 1 or components > n:
        raise ValueError("components must be in [1, n]")
    require_scipy()
    require_networkx()
    import networkx as nx
    import scipy.sparse as sp

    component_sizes = _balanced_component_sizes(n, components)
    graphs = [nx.path_graph(size) for size in component_sizes]
    graph = graphs[0] if len(graphs) == 1 else nx.disjoint_union_all(graphs)
    laplacian = nx.laplacian_matrix(graph).astype(float).tocsr()
    A = laplacian + shift * sp.eye(n, format="csr")
    b = np.ones(n, dtype=float)
    return MatrixCase(
        case_id=case_id,
        A=A.tocsr(),
        b=b,
        metadata=ProblemMetadata(
            family="shifted_graph_laplacian",
            is_spd=True,
            is_symmetric=True,
            is_indefinite=False,
            has_nullspace=False,
            notes=f"path-graph Laplacian with diagonal shift {shift}; unshifted graph has nullspace",
            source="generated_networkx",
        ),
    )


def generate_symmetric_indefinite(case_id: str, n: int) -> MatrixCase:
    if n < 4:
        raise ValueError("n must be at least 4 for symmetric_indefinite")
    require_scipy()
    import scipy.sparse as sp

    positive = np.linspace(1.0, 3.0, n // 2)
    negative = -np.linspace(0.5, 2.0, n - n // 2)
    diagonal = np.concatenate([positive, negative])
    off_diagonal = 0.05 * np.ones(n - 1)
    A = sp.diags(
        diagonals=[off_diagonal, diagonal, off_diagonal],
        offsets=[-1, 0, 1],
        shape=(n, n),
        format="csr",
    )
    b = np.ones(n, dtype=float)
    return MatrixCase(
        case_id=case_id,
        A=A,
        b=b,
        metadata=ProblemMetadata(
            family="symmetric_indefinite",
            is_spd=False,
            is_symmetric=True,
            is_indefinite=True,
            source="generated",
        ),
    )


def generate_block_saddle_point(
    case_id: str,
    n_velocity: int,
    n_pressure: int,
    seed: int = 0,
) -> MatrixCase:
    if n_velocity < 2:
        raise ValueError("n_velocity must be at least 2")
    if n_pressure < 1 or n_pressure >= n_velocity:
        raise ValueError("n_pressure must be in [1, n_velocity)")
    require_scipy()
    import scipy.sparse as sp

    rng = np.random.default_rng(seed)
    velocity_block = sp.eye(n_velocity, format="csr")
    coupling = sp.csr_matrix(rng.normal(scale=0.25, size=(n_pressure, n_velocity)))
    pressure_block = sp.csr_matrix((n_pressure, n_pressure))
    A = sp.bmat(
        [
            [velocity_block, coupling.T],
            [coupling, pressure_block],
        ],
        format="csr",
    )
    b = np.ones(n_velocity + n_pressure, dtype=float)
    return MatrixCase(
        case_id=case_id,
        A=A,
        b=b,
        metadata=ProblemMetadata(
            family="block_saddle_point",
            is_spd=False,
            is_symmetric=True,
            is_indefinite=True,
            has_block_structure=True,
            source="generated",
        ),
    )


def generate_badly_scaled_spd(case_id: str, n: int, condition_scale: float = 1e8) -> MatrixCase:
    if n < 3:
        raise ValueError("n must be at least 3 for badly_scaled_spd")
    if condition_scale <= 1.0:
        raise ValueError("condition_scale must be greater than 1")
    require_scipy()
    import scipy.sparse as sp

    diagonal = np.geomspace(1.0, condition_scale, n)
    off_diagonal = -0.001 * np.sqrt(diagonal[:-1] * diagonal[1:])
    A = sp.diags(
        diagonals=[off_diagonal, diagonal, off_diagonal],
        offsets=[-1, 0, 1],
        shape=(n, n),
        format="csr",
    )
    b = np.ones(n, dtype=float)
    return MatrixCase(
        case_id=case_id,
        A=A,
        b=b,
        metadata=ProblemMetadata(
            family="badly_scaled_spd",
            is_spd=True,
            is_symmetric=True,
            is_indefinite=False,
            notes=f"SPD tridiagonal matrix with diagonal scales spanning {condition_scale}",
            source="generated",
        ),
    )


def _balanced_component_sizes(n: int, components: int) -> list[int]:
    base = n // components
    remainder = n % components
    return [base + (1 if index < remainder else 0) for index in range(components)]
