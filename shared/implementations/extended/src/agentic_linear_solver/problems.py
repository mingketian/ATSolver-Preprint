from __future__ import annotations

import math
import hashlib
from dataclasses import dataclass, field, replace
from typing import Callable

import numpy as np
import scipy.sparse as sp

from .suitesparse import (
    load_cached_suitesparse_matrix,
    suitesparse_entries,
    suitesparse_entry,
)


@dataclass(frozen=True)
class ProblemSpec:
    name: str
    family: str
    n: int
    tolerance: float
    description: str
    tags: tuple[str, ...]
    target_rtol: float = 1e-6
    target_atol: float = 1e-12
    suites: tuple[str, ...] = ("smoke",)
    matrix_free: bool = False
    allow_direct: bool = True
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass
class LinearProblem:
    spec: ProblemSpec
    A: sp.csr_matrix
    b: np.ndarray
    x_true: np.ndarray | None
    # Private solver-space basis carried through trusted preprocessing.  This
    # is deliberately not stored in ``ProblemSpec.metadata`` because problem
    # cards and public artifacts serialize that metadata.
    nullspace_basis: np.ndarray | None = None


def _rhs_from_truth(A: sp.spmatrix, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x_true = rng.normal(size=A.shape[0])
    b = A @ x_true
    return np.asarray(b, dtype=float), x_true.astype(float)


def _poisson2d_matrix(k: int, *, ax: float = 1.0, ay: float = 1.0) -> sp.csr_matrix:
    Tx = sp.diags(
        [-ax * np.ones(k - 1), 2.0 * ax * np.ones(k), -ax * np.ones(k - 1)],
        [-1, 0, 1],
        format="csr",
    )
    Ty = sp.diags(
        [-ay * np.ones(k - 1), 2.0 * ay * np.ones(k), -ay * np.ones(k - 1)],
        [-1, 0, 1],
        format="csr",
    )
    identity = sp.eye(k, format="csr")
    return (
        sp.kron(identity, Tx, format="csr")
        + sp.kron(Ty, identity, format="csr")
    ).tocsr()


def _poisson3d_matrix(k: int) -> sp.csr_matrix:
    T = sp.diags(
        [-np.ones(k - 1), 2.0 * np.ones(k), -np.ones(k - 1)], [-1, 0, 1], format="csr"
    )
    identity = sp.eye(k, format="csr")
    return (
        sp.kron(sp.kron(identity, identity, format="csr"), T, format="csr")
        + sp.kron(sp.kron(identity, T, format="csr"), identity, format="csr")
        + sp.kron(sp.kron(T, identity, format="csr"), identity, format="csr")
    ).tocsr()


def _neumann_poisson1d_matrix(k: int, *, coeff: float = 1.0) -> sp.csr_matrix:
    """1D Laplacian with pure Neumann boundary conditions: zero row sums, nullspace = constants."""
    if k < 3:
        raise ValueError("Neumann 1D operator requires k >= 3 to keep zero row sums.")
    main = 2.0 * coeff * np.ones(k)
    main[0] = coeff
    main[-1] = coeff
    off = -coeff * np.ones(k - 1)
    return sp.diags([off, main, off], [-1, 0, 1], format="csr")


def _neumann_poisson2d_matrix(k: int) -> sp.csr_matrix:
    T = _neumann_poisson1d_matrix(k)
    identity = sp.eye(k, format="csr")
    return (
        sp.kron(identity, T, format="csr")
        + sp.kron(T, identity, format="csr")
    ).tocsr()


def _periodic_convection_diffusion1d_matrix(
    k: int, *, diffusion: float, convection: float
) -> sp.csr_matrix:
    """Periodic 1D convection-diffusion: zero row and column sums (singular, index-1)."""
    if k < 3:
        raise ValueError(
            "Periodic 1D operator requires k >= 3: wraparound entries collide with the tridiagonal band below that."
        )
    diff = sp.diags(
        [
            -diffusion * np.ones(k - 1),
            2.0 * diffusion * np.ones(k),
            -diffusion * np.ones(k - 1),
        ],
        [-1, 0, 1],
        format="lil",
    )
    diff[0, k - 1] = -diffusion
    diff[k - 1, 0] = -diffusion
    conv = sp.diags(
        [
            -0.5 * convection * np.ones(k - 1),
            np.zeros(k),
            0.5 * convection * np.ones(k - 1),
        ],
        [-1, 0, 1],
        format="lil",
    )
    conv[0, k - 1] = -0.5 * convection
    conv[k - 1, 0] = 0.5 * convection
    return (diff + conv).tocsr()


def _periodic_convection2d_matrix(
    k: int, *, diffusion: float = 1.0, convection: float = 0.6
) -> sp.csr_matrix:
    Ax = _periodic_convection_diffusion1d_matrix(
        k, diffusion=diffusion, convection=convection
    )
    Ay = _periodic_convection_diffusion1d_matrix(k, diffusion=diffusion, convection=0.0)
    identity = sp.eye(k, format="csr")
    return (
        sp.kron(identity, Ax, format="csr")
        + sp.kron(Ay, identity, format="csr")
    ).tocsr()


def _convection_diffusion2d_matrix(
    k: int, *, diffusion: float = 1.0, convection: float = 0.25
) -> sp.csr_matrix:
    base = diffusion * _poisson2d_matrix(k)
    n = k * k
    east = sp.diags([-np.ones(n - 1), np.ones(n)], [-1, 0], shape=(n, n), format="csr")
    north = sp.diags([-np.ones(n - k), np.ones(n)], [-k, 0], shape=(n, n), format="csr")
    return (
        base + convection * (east + 0.5 * north) + 0.05 * sp.eye(n, format="csr")
    ).tocsr()


def _rotating_convection2d_matrix(k: int, *, diffusion: float) -> sp.csr_matrix:
    """-diffusion*Laplacian + b.grad with rotating wind b=(y-0.5, 0.5-x), central differences.

    At high cell Peclet number this operator is deliberately hostile to
    incomplete factorizations with coarse drop tolerances: the recirculating
    wind produces strongly nonsymmetric couplings without diagonal dominance,
    so ILU quality depends sharply on ilu_drop_tol / ilu_fill_factor.
    """
    h = 1.0 / (k + 1)
    n = k * k
    d = diffusion / (h * h)
    xs = (np.arange(k) + 1) * h
    ys = (np.arange(k) + 1) * h
    cx = np.repeat(ys - 0.5, k) / (2 * h)  # east/west coefficient, varies with row j
    cy = np.tile(0.5 - xs, k) / (2 * h)  # north/south coefficient, varies with column i
    main = np.full(n, 4 * d)
    west = (-d - cx)[1:]
    east = (-d + cx)[:-1]
    south = (-d - cy)[k:]
    north = (-d + cy)[:-k]
    # Zero out couplings that would wrap across the grid boundary.
    idx = np.arange(1, n)
    west = np.where(idx % k == 0, 0.0, west)
    east = np.where(idx % k == 0, 0.0, east)
    A = sp.diags(
        [south, west, main, east, north], [-k, -1, 0, 1, k], shape=(n, n), format="csr"
    )
    return A.tocsr()


_CONVECTION_SKEW_DESCRIPTION = (
    "Rotating-wind convection-diffusion (central differences, high cell Peclet). "
    "The assembled operator is strongly nonsymmetric and lacks diagonal "
    "dominance, making it a challenging sparse Krylov test case."
)


def convection_skew_128() -> LinearProblem:
    A = _rotating_convection2d_matrix(128, diffusion=1e-4)
    b, x_true = _rhs_from_truth(A, seed=51)
    return LinearProblem(
        ProblemSpec(
            name="convection-skew-128",
            family="rotating_convection_diffusion",
            n=A.shape[0],
            tolerance=1e-8,
            description=_CONVECTION_SKEW_DESCRIPTION,
            tags=(
                "sparse",
                "nonsymmetric",
                "convection-dominated",
                "challenge",
            ),
            suites=("challenge", "publication"),
            allow_direct=False,
            metadata={
                "grid": [128, 128],
                "diffusion": 1e-4,
                "operator": "assembled",
            },
        ),
        A,
        b,
        x_true,
    )


def convection_skew_512() -> LinearProblem:
    A = _rotating_convection2d_matrix(512, diffusion=1e-4)
    b, x_true = _rhs_from_truth(A, seed=53)
    return LinearProblem(
        ProblemSpec(
            name="convection-skew-512",
            family="rotating_convection_diffusion",
            n=A.shape[0],
            tolerance=1e-8,
            description=_CONVECTION_SKEW_DESCRIPTION,
            tags=(
                "sparse",
                "nonsymmetric",
                "convection-dominated",
                "medium",
                "performance",
            ),
            suites=("medium",),
            allow_direct=False,
            metadata={
                "grid": [512, 512],
                "diffusion": 1e-4,
                "operator": "assembled",
            },
        ),
        A,
        b,
        x_true,
    )


def matrix_fingerprint_public(A: sp.spmatrix, *, matrix_free: bool = False) -> str:
    csr = A.tocsr()
    digest = hashlib.sha256()
    digest.update(str(tuple(csr.shape)).encode("utf-8"))
    digest.update(str(int(csr.nnz)).encode("utf-8"))
    digest.update(csr.indptr.tobytes())
    digest.update(csr.indices.tobytes())
    digest.update(csr.data.tobytes())
    digest.update(b"matrix_free=" + (b"1" if matrix_free else b"0"))
    return digest.hexdigest()[:24]


def poisson1d_40() -> LinearProblem:
    n = 40
    A = sp.diags(
        [-np.ones(n - 1), 2.0 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1], format="csr"
    )
    b, x_true = _rhs_from_truth(A, seed=1)
    return LinearProblem(
        ProblemSpec(
            name="poisson1d-40",
            family="spd_poisson",
            n=n,
            tolerance=1e-8,
            description="1D Poisson tridiagonal SPD system. CG-style methods should be valid.",
            tags=("sparse", "spd", "well-conditioned", "teaching"),
        ),
        A,
        b,
        x_true,
    )


def poisson2d_8() -> LinearProblem:
    k = 8
    A = _poisson2d_matrix(k)
    b, x_true = _rhs_from_truth(A, seed=2)
    return LinearProblem(
        ProblemSpec(
            name="poisson2d-8",
            family="spd_poisson",
            n=A.shape[0],
            tolerance=1e-8,
            description="2D five-point Poisson SPD system on an 8x8 grid. AMG can help but direct solve is cheap.",
            tags=("sparse", "spd", "amg-friendly", "teaching"),
        ),
        A,
        b,
        x_true,
    )


def poisson2d_32() -> LinearProblem:
    k = 32
    A = _poisson2d_matrix(k)
    b, x_true = _rhs_from_truth(A, seed=12)
    return LinearProblem(
        ProblemSpec(
            name="poisson2d-32",
            family="spd_poisson",
            n=A.shape[0],
            tolerance=1e-8,
            description="2D Poisson SPD system on a 32x32 grid. Still laptop-safe, but less direct-solve dominated than smoke cases.",
            tags=("sparse", "spd", "amg-friendly", "challenge"),
            suites=("challenge",),
            metadata={"grid": [32, 32], "operator": "assembled"},
        ),
        A,
        b,
        x_true,
    )


def poisson2d_64() -> LinearProblem:
    k = 64
    A = _poisson2d_matrix(k)
    b, x_true = _rhs_from_truth(A, seed=13)
    return LinearProblem(
        ProblemSpec(
            name="poisson2d-64",
            family="spd_poisson",
            n=A.shape[0],
            tolerance=1e-8,
            description="Optional 64x64 2D Poisson case. Not part of default tests.",
            tags=("sparse", "spd", "amg-friendly", "optional"),
            suites=("optional",),
            metadata={"grid": [64, 64], "operator": "assembled"},
        ),
        A,
        b,
        x_true,
    )


def nonsym1d_40() -> LinearProblem:
    n = 40
    diffusion = sp.diags(
        [-np.ones(n - 1), 2.0 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1], format="csr"
    )
    convection = sp.diags(
        [-np.ones(n - 1), np.ones(n)], [-1, 0], shape=(n, n), format="csr"
    )
    A = diffusion + 0.35 * convection + 0.05 * sp.eye(n, format="csr")
    b, x_true = _rhs_from_truth(A, seed=3)
    return LinearProblem(
        ProblemSpec(
            name="nonsym1d-40",
            family="nonsymmetric_convection_diffusion",
            n=n,
            tolerance=1e-8,
            description="Small nonsymmetric convection-diffusion-like system. CG is not mathematically appropriate.",
            tags=("sparse", "nonsymmetric", "gmres-friendly", "teaching"),
        ),
        A.tocsr(),
        b,
        x_true,
    )


def diag_ill_50() -> LinearProblem:
    n = 50
    diagonal = np.geomspace(1.0, 1e6, n)
    A = sp.diags(diagonal, 0, format="csr")
    b, x_true = _rhs_from_truth(A, seed=4)
    return LinearProblem(
        ProblemSpec(
            name="diag-ill-50",
            family="ill_conditioned_diagonal",
            n=n,
            tolerance=1e-8,
            description="Diagonal SPD system with large condition range. Jacobi preconditioning should be natural.",
            tags=("sparse", "spd", "ill-conditioned", "preconditioning", "teaching"),
        ),
        A,
        b,
        x_true,
    )


def anisotropic_poisson2d() -> LinearProblem:
    k = 28
    A = _poisson2d_matrix(k, ax=1.0, ay=1e-3)
    b, x_true = _rhs_from_truth(A, seed=14)
    return LinearProblem(
        ProblemSpec(
            name="anisotropic-poisson2d",
            family="anisotropic_spd_poisson",
            n=A.shape[0],
            tolerance=1e-8,
            description="Assembled anisotropic SPD Poisson-like system. Preconditioning should matter more than in smoke cases.",
            tags=("sparse", "spd", "anisotropic", "preconditioning", "challenge"),
            suites=("challenge",),
            metadata={
                "grid": [28, 28],
                "anisotropy_ratio": 1e-3,
                "operator": "assembled",
            },
        ),
        A,
        b,
        x_true,
    )


def matrix_free_poisson() -> LinearProblem:
    k = 32
    A = _poisson2d_matrix(k)
    b, x_true = _rhs_from_truth(A, seed=15)
    return LinearProblem(
        ProblemSpec(
            name="matrix-free-poisson",
            family="matrix_free_spd_poisson",
            n=A.shape[0],
            tolerance=1e-8,
            description="2D Poisson SPD problem exposed as matrix-free to the solver policy. Direct factorization, ILU, and AMG are not allowed.",
            tags=("matrix-free", "sparse", "spd", "krylov-only", "challenge"),
            suites=("challenge",),
            matrix_free=True,
            allow_direct=False,
            metadata={
                "grid": [32, 32],
                "operator": "linear_operator",
                "assembled_reference_hidden": True,
                "exposes_diagonal": True,
            },
        ),
        A,
        b,
        x_true,
    )


def scaled_spd() -> LinearProblem:
    base = _poisson2d_matrix(18)
    n = base.shape[0]
    scale = np.geomspace(1e-3, 1e3, n)
    D = sp.diags(scale, 0, format="csr")
    A = (D @ base @ D).tocsr()
    b, x_true = _rhs_from_truth(A, seed=16)
    return LinearProblem(
        ProblemSpec(
            name="scaled-spd",
            family="badly_scaled_spd",
            n=n,
            tolerance=1e-8,
            description="Badly scaled SPD system. Scaling and Jacobi-style ideas are expected to help iterative methods.",
            tags=("sparse", "spd", "ill-scaled", "preconditioning", "challenge"),
            suites=("challenge",),
            metadata={"grid": [18, 18], "scale_range": [1e-3, 1e3]},
        ),
        A,
        b,
        x_true,
    )


def nonsym_trap() -> LinearProblem:
    k = 20
    diffusion = _poisson2d_matrix(k)
    n = diffusion.shape[0]
    convection = sp.diags(
        [-np.ones(n - 1), np.ones(n)], [-1, 0], shape=(n, n), format="csr"
    )
    A = (diffusion + 0.18 * convection + 0.02 * sp.eye(n, format="csr")).tocsr()
    b, x_true = _rhs_from_truth(A, seed=17)
    return LinearProblem(
        ProblemSpec(
            name="nonsym-trap",
            family="nonsymmetric_trap",
            n=n,
            tolerance=1e-8,
            description="Mostly diffusion-like but nonsymmetric. Policies that blindly use CG should be rejected by diagnostics.",
            tags=("sparse", "nonsymmetric", "wrong-spd-hint-trap", "challenge"),
            suites=("challenge",),
            metadata={"grid": [20, 20], "convection_strength": 0.18},
        ),
        A,
        b,
        x_true,
    )


def zero_diagonal_jacobi_trap() -> LinearProblem:
    n = 48
    rows = np.arange(n)
    cols = rows ^ 1
    data = np.ones(n)
    A = sp.csr_matrix((data, (rows, cols)), shape=(n, n))
    A = (A + 0.05 * sp.diags(np.ones(n - 1), 1, shape=(n, n), format="csr")).tocsr()
    b, x_true = _rhs_from_truth(A, seed=18)
    return LinearProblem(
        ProblemSpec(
            name="zero-diagonal-jacobi-trap",
            family="zero_diagonal_nonsymmetric",
            n=n,
            tolerance=1e-8,
            description="Nonsymmetric sparse system with zero diagonal entries. Jacobi preconditioning should fail cleanly.",
            tags=(
                "sparse",
                "nonsymmetric",
                "zero-diagonal",
                "jacobi-trap",
                "challenge",
            ),
            suites=("challenge",),
            metadata={"zero_diagonal": True},
        ),
        A,
        b,
        x_true,
    )


def anisotropic_poisson2d_512() -> LinearProblem:
    k = 512
    A = _poisson2d_matrix(k, ax=1.0, ay=1e-6)
    b, x_true = _rhs_from_truth(A, seed=19)
    return LinearProblem(
        ProblemSpec(
            name="anisotropic-poisson2d-512",
            family="anisotropic_spd_poisson",
            n=A.shape[0],
            tolerance=1e-8,
            description="Medium 2D anisotropic SPD Poisson system. Intended for opt-in timing benchmarks around one second.",
            tags=("sparse", "spd", "anisotropic", "medium", "performance"),
            suites=("medium",),
            allow_direct=False,
            metadata={
                "grid": [512, 512],
                "anisotropy_ratio": 1e-6,
                "operator": "assembled",
                "expected_selected_solver_sec": [0.5, 1.5],
            },
        ),
        A,
        b,
        x_true,
    )


def anisotropic_poisson2d_768() -> LinearProblem:
    k = 768
    A = _poisson2d_matrix(k, ax=1.0, ay=1e-6)
    b, x_true = _rhs_from_truth(A, seed=20)
    return LinearProblem(
        ProblemSpec(
            name="anisotropic-poisson2d-768",
            family="anisotropic_spd_poisson",
            n=A.shape[0],
            tolerance=1e-8,
            description="Benchmark 2D anisotropic SPD Poisson system. Intended for opt-in multi-second solver timing.",
            tags=("sparse", "spd", "anisotropic", "benchmark", "performance"),
            suites=("benchmark", "optional"),
            allow_direct=False,
            metadata={
                "grid": [768, 768],
                "anisotropy_ratio": 1e-6,
                "operator": "assembled",
                "expected_selected_solver_sec": [1.5, 4.0],
            },
        ),
        A,
        b,
        x_true,
    )


def poisson3d_28() -> LinearProblem:
    k = 28
    A = _poisson3d_matrix(k)
    b, x_true = _rhs_from_truth(A, seed=21)
    return LinearProblem(
        ProblemSpec(
            name="poisson3d-28",
            family="spd_poisson_3d",
            n=A.shape[0],
            tolerance=1e-8,
            description="Optional 3D Poisson setup-heavy control. Direct factorization exposes setup and memory tradeoffs.",
            tags=("sparse", "spd", "setup-heavy", "optional"),
            suites=("optional",),
            metadata={
                "grid": [28, 28, 28],
                "operator": "assembled",
                "purpose": "setup_memory_tradeoff_control",
            },
        ),
        A,
        b,
        x_true,
    )


def amg_favorable_spd() -> LinearProblem:
    k = 40
    A = _poisson2d_matrix(k)
    b, x_true = _rhs_from_truth(A, seed=22)
    return LinearProblem(
        ProblemSpec(
            name="amg-favorable-spd",
            family="spd_poisson",
            n=A.shape[0],
            tolerance=1e-8,
            description="Natural 2D Poisson SPD regime where AMG and CG-style policies should be credible controls.",
            tags=("sparse", "spd", "amg-friendly", "publication-core"),
            suites=("challenge", "publication"),
            allow_direct=False,
            metadata={
                "grid": [40, 40],
                "operator": "assembled",
                "expected_compatible_solvers": ["cg", "minres", "gmres"],
            },
        ),
        A,
        b,
        x_true,
    )


def ilu_fill_blowup_2d() -> LinearProblem:
    k = 36
    base = _poisson2d_matrix(k)
    weak_long_range = sp.diags(
        [0.03 * np.ones(base.shape[0] - k), 0.03 * np.ones(base.shape[0] - k)],
        [-k, k],
        shape=base.shape,
        format="csr",
    )
    A = (base + weak_long_range).tocsr()
    b, x_true = _rhs_from_truth(A, seed=23)
    return LinearProblem(
        ProblemSpec(
            name="ilu-fill-blowup-2d",
            family="setup_memory_sensitive_spd",
            n=A.shape[0],
            tolerance=1e-8,
            description="SPD stencil variant intended to expose ILU setup/fill accounting under memory-sensitive reporting.",
            tags=("sparse", "spd", "ilu-fill", "memory-sensitive", "publication-core"),
            suites=("challenge", "publication"),
            allow_direct=False,
            metadata={
                "grid": [36, 36],
                "operator": "assembled",
                "known_failure_modes": ["estimated_over_budget"],
            },
        ),
        A,
        b,
        x_true,
    )


def ilu_pivot_fail() -> LinearProblem:
    n = 80
    diag = np.ones(n)
    diag[::10] = 1e-14
    A = sp.diags(
        [diag, -0.8 * np.ones(n - 1), 0.3 * np.ones(n - 2)], [0, 1, -2], format="csr"
    )
    A = (A + 0.02 * sp.eye(n, format="csr")).tocsr()
    b, x_true = _rhs_from_truth(A, seed=24)
    return LinearProblem(
        ProblemSpec(
            name="ilu-pivot-fail",
            family="nonsymmetric_pivot_stress",
            n=n,
            tolerance=1e-8,
            description="Nonsymmetric sparse system with small pivots; factorization-based preconditioners may fail or inflate setup cost.",
            tags=(
                "sparse",
                "nonsymmetric",
                "pivot-stress",
                "ilu-risky",
                "publication-core",
            ),
            suites=("challenge", "publication"),
            metadata={
                "operator": "assembled",
                "known_failure_modes": [
                    "preconditioner_failed",
                    "direct_factorization_failed",
                ],
            },
        ),
        A,
        b,
        x_true,
    )


def bicgstab_unstable_nonsym() -> LinearProblem:
    k = 24
    A = _convection_diffusion2d_matrix(k, diffusion=0.35, convection=0.9)
    b, x_true = _rhs_from_truth(A, seed=25)
    return LinearProblem(
        ProblemSpec(
            name="bicgstab-unstable-nonsym",
            family="nonsymmetric_convection_diffusion",
            n=A.shape[0],
            tolerance=1e-8,
            description="Convection-dominated nonsymmetric system where Krylov stability and restart choices matter.",
            tags=(
                "sparse",
                "nonsymmetric",
                "convection-diffusion",
                "bicgstab-risky",
                "publication-core",
            ),
            suites=("challenge", "publication"),
            allow_direct=False,
            metadata={
                "grid": [24, 24],
                "convection_strength": 0.9,
                "operator": "assembled",
            },
        ),
        A,
        b,
        x_true,
    )


def gmres_restart_sensitive() -> LinearProblem:
    n = 160
    diagonal = 1.0 + np.linspace(0.0, 0.3, n)
    A = sp.diags(
        [diagonal, -0.98 * np.ones(n - 1), 0.18 * np.ones(n - 4)],
        [0, 1, -4],
        format="csr",
    )
    b, x_true = _rhs_from_truth(A, seed=26)
    return LinearProblem(
        ProblemSpec(
            name="gmres-restart-sensitive",
            family="nonsymmetric_restart_sensitive",
            n=n,
            tolerance=1e-8,
            description="Nonsymmetric banded system designed so GMRES restart and fallback policy choices are visible.",
            tags=(
                "sparse",
                "nonsymmetric",
                "gmres",
                "restart-sensitive",
                "publication-core",
            ),
            suites=("challenge", "publication"),
            metadata={
                "operator": "assembled",
                "known_tradeoffs": ["restart_length", "maxiter_budget"],
            },
        ),
        A.tocsr(),
        b,
        x_true,
    )


def matrix_free_poisson_large() -> LinearProblem:
    k = 48
    A = _poisson2d_matrix(k)
    b, x_true = _rhs_from_truth(A, seed=27)
    return LinearProblem(
        ProblemSpec(
            name="matrix-free-poisson-large",
            family="matrix_free_spd_poisson",
            n=A.shape[0],
            tolerance=1e-8,
            description="Larger matrix-free SPD Poisson regime; direct, ILU, and AMG are intentionally unavailable to policies.",
            tags=("matrix-free", "sparse", "spd", "krylov-only", "publication-core"),
            suites=("challenge", "publication"),
            matrix_free=True,
            allow_direct=False,
            metadata={
                "grid": [48, 48],
                "operator": "linear_operator",
                "exposes_diagonal": True,
            },
        ),
        A,
        b,
        x_true,
    )


def scaled_ill_conditioned_spd() -> LinearProblem:
    base = _poisson2d_matrix(22)
    n = base.shape[0]
    scale = np.geomspace(1e-5, 1e5, n)
    D = sp.diags(scale, 0, format="csr")
    A = (D @ base @ D).tocsr()
    b, x_true = _rhs_from_truth(A, seed=28)
    return LinearProblem(
        ProblemSpec(
            name="scaled-ill-conditioned-spd",
            family="badly_scaled_spd",
            n=n,
            tolerance=1e-8,
            description="Ill-scaled SPD system where scaling, Jacobi, and robust fallback behavior are central.",
            tags=("sparse", "spd", "ill-scaled", "ill-conditioned", "publication-core"),
            suites=("challenge", "publication"),
            metadata={
                "grid": [22, 22],
                "scale_range": [1e-5, 1e5],
                "operator": "assembled",
            },
        ),
        A,
        b,
        x_true,
    )


def convection_diffusion_2d() -> LinearProblem:
    k = 28
    A = _convection_diffusion2d_matrix(k, diffusion=0.8, convection=0.45)
    b, x_true = _rhs_from_truth(A, seed=29)
    return LinearProblem(
        ProblemSpec(
            name="convection-diffusion-2d",
            family="nonsymmetric_convection_diffusion",
            n=A.shape[0],
            tolerance=1e-8,
            description="PDE-derived nonsymmetric convection-diffusion matrix for solver/preconditioner workflow selection.",
            tags=("sparse", "nonsymmetric", "convection-diffusion", "publication-core"),
            suites=("challenge", "publication"),
            allow_direct=False,
            metadata={
                "grid": [28, 28],
                "convection_strength": 0.45,
                "operator": "assembled",
            },
        ),
        A,
        b,
        x_true,
    )


_NEUMANN_FORWARD_ERROR_CAVEAT = (
    "A private solution witness is only one particular solution; the solution is unique only up "
    "to the constant nullspace, so private forward error to that witness is not meaningful. "
    "Residual and backward error are the gating metrics and remain well-defined."
)


def _neumann_poisson2d_problem(
    k: int,
    *,
    name: str,
    suites: tuple[str, ...],
    extra_tags: tuple[str, ...],
    seed: int,
    expected_selected_solver_sec: list[float] | None = None,
) -> LinearProblem:
    A = _neumann_poisson2d_matrix(k)
    b, x_true = _rhs_from_truth(A, seed=seed)
    metadata: dict[str, object] = {
        "grid": [k, k],
        "operator": "assembled",
        "nullspace": "constants",
        "expected_compatible_solvers": ["cg", "minres", "gmres"],
        "forward_error_caveat": _NEUMANN_FORWARD_ERROR_CAVEAT,
    }
    if expected_selected_solver_sec is not None:
        metadata["expected_selected_solver_sec"] = expected_selected_solver_sec
    return LinearProblem(
        ProblemSpec(
            name=name,
            family="neumann_semidefinite_poisson",
            n=A.shape[0],
            tolerance=1e-8,
            description=(
                "2D Poisson with pure Neumann boundary conditions: symmetric positive SEMIdefinite "
                "with nullspace = constants. The right-hand side is constructed as an exact "
                "operator image, so CG/MINRES on the consistent system and GMRES are applicable. "
                "Direct factorization and ILU-family preconditioners are not supported."
            ),
            tags=(
                "sparse",
                "symmetric",
                "semidefinite",
                "consistent",
                "singular",
                "krylov-only",
            )
            + extra_tags,
            suites=suites,
            allow_direct=False,
            metadata=metadata,
        ),
        A,
        b,
        x_true,
    )


def neumann_poisson2d_12() -> LinearProblem:
    return _neumann_poisson2d_problem(
        12,
        name="neumann-poisson2d-12",
        suites=("smoke",),
        extra_tags=("smoke",),
        seed=31,
    )


def neumann_poisson2d_32() -> LinearProblem:
    return _neumann_poisson2d_problem(
        32,
        name="neumann-poisson2d-32",
        suites=("challenge",),
        extra_tags=("challenge",),
        seed=33,
    )


def neumann_poisson2d_512() -> LinearProblem:
    return _neumann_poisson2d_problem(
        512,
        name="neumann-poisson2d-512",
        suites=("medium",),
        extra_tags=("medium", "performance"),
        seed=35,
        expected_selected_solver_sec=[0.5, 2.0],
    )


def _periodic_convection2d_singular_problem(
    k: int,
    *,
    name: str,
    suites: tuple[str, ...],
    extra_tags: tuple[str, ...],
    seed: int,
) -> LinearProblem:
    A = _periodic_convection2d_matrix(k)
    b, x_true = _rhs_from_truth(A, seed=seed)
    return LinearProblem(
        ProblemSpec(
            name=name,
            family="periodic_singular_convection_diffusion",
            n=A.shape[0],
            tolerance=1e-8,
            description=(
                "Periodic 2D convection-diffusion with zero row sums: nonsymmetric and singular "
                "(index-1, nullspace = constants) with a consistent right-hand side. GMRES-family "
                "methods apply; direct factorization and ILU-family preconditioners are not supported."
            ),
            tags=(
                "sparse",
                "nonsymmetric",
                "singular",
                "consistent",
                "periodic",
                "krylov-only",
            )
            + extra_tags,
            suites=suites,
            allow_direct=False,
            metadata={
                "grid": [k, k],
                "operator": "assembled",
                "nullspace": "constants",
                "expected_compatible_solvers": ["gmres", "lgmres"],
                "forward_error_caveat": _NEUMANN_FORWARD_ERROR_CAVEAT,
            },
        ),
        A,
        b,
        x_true,
    )


def periodic_convection2d_singular_10() -> LinearProblem:
    return _periodic_convection2d_singular_problem(
        10,
        name="periodic-convection2d-singular-10",
        suites=("smoke",),
        extra_tags=("smoke",),
        seed=41,
    )


def periodic_convection2d_singular_64() -> LinearProblem:
    return _periodic_convection2d_singular_problem(
        64,
        name="periodic-convection2d-singular-64",
        suites=("challenge",),
        extra_tags=("challenge",),
        seed=43,
    )


def _anisotropic_calibration_problem(k: int) -> LinearProblem:
    name = f"anisotropic-poisson2d-{k}"
    A = _poisson2d_matrix(k, ax=1.0, ay=1e-6)
    b, x_true = _rhs_from_truth(A, seed=1000 + k)
    return LinearProblem(
        ProblemSpec(
            name=name,
            family="anisotropic_spd_poisson",
            n=A.shape[0],
            tolerance=1e-8,
            description=(
                "Calibration candidate for a strongly anisotropic 2D Poisson "
                "operator; deterministic controls select the paper timing size."
            ),
            tags=("sparse", "spd", "anisotropic", "calibration", "performance"),
            suites=("calibration", "paper-candidate"),
            allow_direct=False,
            metadata={
                "grid": [k, k],
                "anisotropy_ratio": 1e-6,
                "operator": "assembled",
                "calibration_family": "anisotropic-poisson-spd",
            },
        ),
        A,
        b,
        x_true,
    )


def _convection_skew_calibration_problem(k: int) -> LinearProblem:
    name = f"convection-skew-{k}"
    A = _rotating_convection2d_matrix(k, diffusion=1e-4)
    b, x_true = _rhs_from_truth(A, seed=2000 + k)
    return LinearProblem(
        ProblemSpec(
            name=name,
            family="rotating_convection_diffusion",
            n=A.shape[0],
            tolerance=1e-8,
            description=_CONVECTION_SKEW_DESCRIPTION,
            tags=(
                "sparse",
                "nonsymmetric",
                "convection-dominated",
                "calibration",
                "performance",
            ),
            suites=("calibration", "paper-candidate"),
            allow_direct=False,
            metadata={
                "grid": [k, k],
                "diffusion": 1e-4,
                "operator": "assembled",
                "calibration_family": "rotating-convection-diffusion",
            },
        ),
        A,
        b,
        x_true,
    )


def _poisson3d_calibration_problem(k: int) -> LinearProblem:
    name = f"poisson3d-{k}"
    A = _poisson3d_matrix(k)
    b, x_true = _rhs_from_truth(A, seed=3000 + k)
    return LinearProblem(
        ProblemSpec(
            name=name,
            family="spd_poisson_3d",
            n=A.shape[0],
            tolerance=1e-8,
            description=(
                "Calibration candidate for a 3D Poisson/implicit-heat linear "
                "system with setup and memory tradeoffs."
            ),
            tags=("sparse", "spd", "3d", "calibration", "performance"),
            suites=("calibration", "paper-candidate"),
            allow_direct=False,
            metadata={
                "grid": [k, k, k],
                "operator": "assembled",
                "calibration_family": "poisson3d-implicit-heat",
            },
        ),
        A,
        b,
        x_true,
    )


def _matrix_free_calibration_problem(k: int) -> LinearProblem:
    name = f"matrix-free-poisson-{k}"
    A = _poisson2d_matrix(k)
    b, x_true = _rhs_from_truth(A, seed=4000 + k)
    return LinearProblem(
        ProblemSpec(
            name=name,
            family="matrix_free_spd_poisson",
            n=A.shape[0],
            tolerance=1e-8,
            description=(
                "Calibration candidate for a 2D Poisson operator exposed to "
                "policies as matrix-free; direct, ILU, and AMG are unavailable."
            ),
            tags=(
                "matrix-free",
                "sparse",
                "spd",
                "krylov-only",
                "calibration",
                "performance",
            ),
            suites=("calibration", "paper-candidate"),
            matrix_free=True,
            allow_direct=False,
            metadata={
                "grid": [k, k],
                "operator": "linear_operator",
                "assembled_reference_hidden": True,
                "exposes_diagonal": True,
                "calibration_family": "matrix-free-poisson",
            },
        ),
        A,
        b,
        x_true,
    )


def _calibration_factories() -> dict[str, Callable[[], LinearProblem]]:
    factories: dict[str, Callable[[], LinearProblem]] = {}
    for k in (1024, 1280, 1536, 1792, 2048):
        factories[f"anisotropic-poisson2d-{k}"] = (
            lambda size=k: _anisotropic_calibration_problem(size)
        )
    for k in (640, 768, 1024):
        factories[f"convection-skew-{k}"] = (
            lambda size=k: _convection_skew_calibration_problem(size)
        )
    for k in (768, 1024, 1280, 1536, 1792, 2048):
        factories[f"neumann-poisson2d-{k}"] = (
            lambda size=k: _neumann_poisson2d_problem(
                size,
                name=f"neumann-poisson2d-{size}",
                suites=("calibration", "paper-candidate"),
                extra_tags=("calibration", "performance"),
                seed=5000 + size,
            )
        )
    for k in (48, 64, 80, 96, 112, 128, 144, 160):
        factories[f"poisson3d-{k}"] = (
            lambda size=k: _poisson3d_calibration_problem(size)
        )
    for k in (768, 1024, 1280):
        factories[f"matrix-free-poisson-{k}"] = (
            lambda size=k: _matrix_free_calibration_problem(size)
        )
    return factories


def _suitesparse_problem(problem_name: str) -> LinearProblem:
    entry = suitesparse_entry(problem_name)
    loaded = load_cached_suitesparse_matrix(entry)
    A = loaded.A
    metadata = dict(loaded.metadata)
    metadata.update(
        {
            "suite_sparse_group": entry.group,
            "suite_sparse_name": entry.name,
            "suite_sparse_kind": entry.kind,
            "paper_split": entry.paper_split,
            "operator": "assembled",
        }
    )
    if loaded.native_rhs is not None:
        b = np.asarray(loaded.native_rhs[:, 0], dtype=float).ravel()
        x_true = None
        metadata["rhs_source"] = "native_first_column"
        metadata["operator_image_witness_available"] = False
    else:
        b, x_true = _rhs_from_truth(A, seed=entry.matrix_id)
        metadata["rhs_source"] = "deterministic_operator_image"
        metadata["rhs_generation_seed"] = entry.matrix_id
        metadata["operator_image_witness_available"] = True
    tags: list[str] = ["sparse", "suitesparse", "paper-candidate"]
    if entry.symmetric:
        tags.append("symmetric")
    else:
        tags.append("nonsymmetric")
    if entry.positive_definite:
        tags.append("spd")
    if entry.numerical_rank is not None and entry.numerical_rank < entry.rows:
        tags.extend(["singular", "diagnostic"])
        metadata["numerical_rank"] = entry.numerical_rank
        metadata["nullity"] = entry.rows - entry.numerical_rank
    return LinearProblem(
        ProblemSpec(
            name=entry.problem_name,
            family=f"suitesparse_{entry.kind.lower().replace(' ', '_').replace('/', '_')}",
            n=A.shape[0],
            tolerance=1e-8,
            description=(
                f"SuiteSparse Matrix Collection {entry.group}/{entry.name}: "
                f"{entry.kind}. Original matrix values are unchanged after "
                "Matrix Market loading and CSR canonicalization."
            ),
            tags=tuple(tags),
            suites=("suitesparse", "paper-candidate"),
            allow_direct="singular" not in tags,
            metadata=metadata,
        ),
        A,
        b,
        x_true,
    )


def _suitesparse_factories() -> dict[str, Callable[[], LinearProblem]]:
    return {
        entry.problem_name: (
            lambda name=entry.problem_name: _suitesparse_problem(name)
        )
        for entry in suitesparse_entries()
    }


_PROBLEMS: dict[str, Callable[[], LinearProblem]] = {
    "poisson1d-40": poisson1d_40,
    "poisson2d-8": poisson2d_8,
    "poisson2d-32": poisson2d_32,
    "poisson2d-64": poisson2d_64,
    "nonsym1d-40": nonsym1d_40,
    "diag-ill-50": diag_ill_50,
    "anisotropic-poisson2d": anisotropic_poisson2d,
    "matrix-free-poisson": matrix_free_poisson,
    "scaled-spd": scaled_spd,
    "nonsym-trap": nonsym_trap,
    "zero-diagonal-jacobi-trap": zero_diagonal_jacobi_trap,
    "anisotropic-poisson2d-512": anisotropic_poisson2d_512,
    "anisotropic-poisson2d-768": anisotropic_poisson2d_768,
    "poisson3d-28": poisson3d_28,
    "amg-favorable-spd": amg_favorable_spd,
    "ilu-fill-blowup-2d": ilu_fill_blowup_2d,
    "ilu-pivot-fail": ilu_pivot_fail,
    "bicgstab-unstable-nonsym": bicgstab_unstable_nonsym,
    "gmres-restart-sensitive": gmres_restart_sensitive,
    "matrix-free-poisson-large": matrix_free_poisson_large,
    "scaled-ill-conditioned-spd": scaled_ill_conditioned_spd,
    "convection-diffusion-2d": convection_diffusion_2d,
    "convection-skew-128": convection_skew_128,
    "convection-skew-512": convection_skew_512,
    "neumann-poisson2d-12": neumann_poisson2d_12,
    "neumann-poisson2d-32": neumann_poisson2d_32,
    "neumann-poisson2d-512": neumann_poisson2d_512,
    "periodic-convection2d-singular-10": periodic_convection2d_singular_10,
    "periodic-convection2d-singular-64": periodic_convection2d_singular_64,
}
_PROBLEMS.update(_calibration_factories())
_PROBLEMS.update(_suitesparse_factories())

_PROBLEM_SUITES: dict[str, tuple[str, ...]] = {
    "poisson1d-40": ("smoke",),
    "poisson2d-8": ("smoke",),
    "poisson2d-32": ("challenge",),
    "poisson2d-64": ("optional",),
    "nonsym1d-40": ("smoke",),
    "diag-ill-50": ("smoke",),
    "anisotropic-poisson2d": ("challenge",),
    "matrix-free-poisson": ("challenge",),
    "scaled-spd": ("challenge",),
    "nonsym-trap": ("challenge",),
    "zero-diagonal-jacobi-trap": ("challenge",),
    "anisotropic-poisson2d-512": ("medium",),
    "anisotropic-poisson2d-768": ("benchmark", "optional"),
    "poisson3d-28": ("optional",),
    "amg-favorable-spd": ("challenge", "publication"),
    "ilu-fill-blowup-2d": ("challenge", "publication"),
    "ilu-pivot-fail": ("challenge", "publication"),
    "bicgstab-unstable-nonsym": ("challenge", "publication"),
    "gmres-restart-sensitive": ("challenge", "publication"),
    "matrix-free-poisson-large": ("challenge", "publication"),
    "scaled-ill-conditioned-spd": ("challenge", "publication"),
    "convection-diffusion-2d": ("challenge", "publication"),
    "convection-skew-128": ("challenge", "publication"),
    "convection-skew-512": ("medium",),
    "neumann-poisson2d-12": ("smoke",),
    "neumann-poisson2d-32": ("challenge",),
    "neumann-poisson2d-512": ("medium",),
    "periodic-convection2d-singular-10": ("smoke",),
    "periodic-convection2d-singular-64": ("challenge",),
}
for _calibration_name in _calibration_factories():
    _PROBLEM_SUITES[_calibration_name] = ("calibration", "paper-candidate")
for _existing_calibration_name in (
    "anisotropic-poisson2d-768",
    "convection-skew-512",
    "neumann-poisson2d-512",
):
    _PROBLEM_SUITES[_existing_calibration_name] = tuple(
        dict.fromkeys(
            _PROBLEM_SUITES[_existing_calibration_name]
            + ("calibration", "paper-candidate")
        )
    )
for _suitesparse_name in _suitesparse_factories():
    _PROBLEM_SUITES[_suitesparse_name] = ("suitesparse", "paper-candidate")


def list_problem_names(suite: str | None = None) -> list[str]:
    if suite is None:
        return sorted(_PROBLEMS)
    return sorted(name for name, suites in _PROBLEM_SUITES.items() if suite in suites)


def list_suites() -> list[str]:
    suites: set[str] = set()
    for problem_suites in _PROBLEM_SUITES.values():
        suites.update(problem_suites)
    return sorted(suites)


def with_rhs_seed(problem: LinearProblem, rhs_seed: int) -> LinearProblem:
    b, x_true = _rhs_from_truth(problem.A, seed=rhs_seed)
    metadata = dict(problem.spec.metadata)
    metadata["rhs_seed"] = int(rhs_seed)
    metadata["rhs_kind"] = "independent"
    metadata["rhs_source"] = "deterministic_operator_image"
    # This is public, non-oracle evidence about how the benchmark RHS was
    # constructed.  It lets a post-run integrity audit establish compatibility
    # for singular operators without relying on the problem name or on private
    # private solution-witness values.  The actual vector remains private.
    metadata["rhs_construction"] = "b_is_operator_image"
    metadata["rhs_operator_compatible_by_construction"] = True
    metadata["rhs_generation_seed"] = int(rhs_seed)
    metadata["operator_image_witness_available"] = True
    spec = replace(problem.spec, metadata=metadata)
    return LinearProblem(spec, problem.A, b, x_true)


def with_rhs_sequence(
    problem: LinearProblem,
    rhs_seeds: list[int],
    *,
    rhs_kind: str = "independent",
    correlation_scale: float = 1e-2,
) -> list[LinearProblem]:
    if not rhs_seeds:
        raise ValueError("rhs_seeds must be nonempty.")
    if rhs_kind == "independent":
        return [with_rhs_seed(problem, seed) for seed in rhs_seeds]
    if rhs_kind != "correlated":
        raise ValueError("rhs_kind must be 'independent' or 'correlated'.")
    if not math.isfinite(correlation_scale) or correlation_scale < 0.0:
        raise ValueError("correlation_scale must be finite and nonnegative.")
    base_rng = np.random.default_rng(int(rhs_seeds[0]))
    base_x = base_rng.normal(size=problem.A.shape[0])
    variants: list[LinearProblem] = []
    for index, seed in enumerate(rhs_seeds):
        if index == 0:
            x_true = base_x.copy()
        else:
            delta = np.random.default_rng(int(seed)).normal(size=problem.A.shape[0])
            x_true = base_x + float(correlation_scale) * delta
        b = np.asarray(problem.A @ x_true, dtype=float).ravel()
        metadata = dict(problem.spec.metadata)
        metadata.update(
            {
                "rhs_seed": int(seed),
                "rhs_kind": "correlated",
                "rhs_correlation_scale": float(correlation_scale),
                "rhs_base_seed": int(rhs_seeds[0]),
                "rhs_source": "deterministic_operator_image",
                "operator_image_witness_available": True,
            }
        )
        variants.append(
            LinearProblem(
                replace(problem.spec, metadata=metadata),
                problem.A,
                b,
                np.asarray(x_true, dtype=float),
            )
        )
    return variants


def with_target_tolerance(
    problem: LinearProblem,
    *,
    target_rtol: float | None = None,
    target_atol: float | None = None,
) -> LinearProblem:
    if target_rtol is None and target_atol is None:
        return problem
    if target_rtol is not None:
        target_rtol = float(target_rtol)
        if not math.isfinite(target_rtol) or target_rtol <= 0.0:
            raise ValueError("target_rtol must be finite and positive.")
    if target_atol is not None:
        target_atol = float(target_atol)
        if not math.isfinite(target_atol) or target_atol < 0.0:
            raise ValueError("target_atol must be finite and nonnegative.")
    spec = replace(
        problem.spec,
        target_rtol=problem.spec.target_rtol if target_rtol is None else target_rtol,
        target_atol=problem.spec.target_atol if target_atol is None else target_atol,
    )
    return LinearProblem(spec, problem.A, problem.b, problem.x_true)


def load_problem(
    name: str,
    rhs_seed: int | None = None,
    *,
    target_rtol: float | None = None,
    target_atol: float | None = None,
) -> LinearProblem:
    try:
        problem = _PROBLEMS[name]()
    except KeyError as exc:
        known = ", ".join(list_problem_names())
        raise ValueError(
            f"Unknown problem {name!r}. Known problems: {known}"
        ) from exc
    if rhs_seed is not None:
        problem = with_rhs_seed(problem, rhs_seed)
    return with_target_tolerance(
        problem, target_rtol=target_rtol, target_atol=target_atol
    )


def _public_problem_card_value(value: object) -> object:
    """Project problem metadata without exposing the private witness identifier."""

    if isinstance(value, str):
        return value.replace("x_true", "private_solution_witness")
    if isinstance(value, dict):
        return {
            str(key).replace("x_true", "private_solution_witness"):
            _public_problem_card_value(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_public_problem_card_value(item) for item in value]
    return value


def problem_card(problem: LinearProblem) -> dict[str, object]:
    spec = problem.spec
    return {
        "name": spec.name,
        "family": spec.family,
        "n": spec.n,
        "reference_tolerance_hint": spec.tolerance,
        "target_rtol": spec.target_rtol,
        "target_atol": spec.target_atol,
        "description": _public_problem_card_value(spec.description),
        "tags": list(spec.tags),
        "suites": list(spec.suites),
        "matrix_free": spec.matrix_free,
        "allow_direct": spec.allow_direct,
        "metadata": _public_problem_card_value(spec.metadata),
        "matrix_fingerprint_public": matrix_fingerprint_public(
            problem.A, matrix_free=spec.matrix_free
        ),
        "rhs_seed": spec.metadata.get("rhs_seed"),
    }
