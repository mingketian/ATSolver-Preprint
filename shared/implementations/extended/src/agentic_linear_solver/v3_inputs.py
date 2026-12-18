from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import scipy.sparse as sp


GENERATOR_CONTRACT = "atsolver-v3-generated-inputs-v1"


class V3InputError(ValueError):
    pass


@dataclass(frozen=True)
class GeneratedV3Input:
    assembled_reference: sp.csr_matrix
    matrix_free: bool
    generator: str
    parameters: dict[str, Any]
    contract_version: str = GENERATOR_CONTRACT


def _require_parameters(
    generator: str, parameters: Mapping[str, Any], expected: set[str]
) -> dict[str, Any]:
    if set(parameters) != expected:
        raise V3InputError(
            f"{generator} parameters must be exactly {sorted(expected)!r}"
        )
    return dict(parameters)


def _poisson2d(k: int, *, ax: float = 1.0, ay: float = 1.0) -> sp.csr_matrix:
    if k < 3 or not np.isfinite(ax) or not np.isfinite(ay) or ax <= 0 or ay <= 0:
        raise V3InputError("invalid anisotropic Poisson parameters")
    tx = sp.diags(
        [-ax * np.ones(k - 1), 2.0 * ax * np.ones(k), -ax * np.ones(k - 1)],
        [-1, 0, 1],
        format="csr",
    )
    ty = sp.diags(
        [-ay * np.ones(k - 1), 2.0 * ay * np.ones(k), -ay * np.ones(k - 1)],
        [-1, 0, 1],
        format="csr",
    )
    identity = sp.eye(k, format="csr")
    return (
        sp.kron(identity, tx, format="csr")
        + sp.kron(ty, identity, format="csr")
    ).tocsr()


def _neumann2d(k: int) -> sp.csr_matrix:
    if k < 3:
        raise V3InputError("Neumann grid must have k >= 3")
    main = 2.0 * np.ones(k)
    main[[0, -1]] = 1.0
    off = -np.ones(k - 1)
    line = sp.diags([off, main, off], [-1, 0, 1], format="csr")
    identity = sp.eye(k, format="csr")
    return (
        sp.kron(identity, line, format="csr")
        + sp.kron(line, identity, format="csr")
    ).tocsr()


def _symmetric_diagonal_scale(matrix: sp.csr_matrix, diagonal: np.ndarray) -> sp.csr_matrix:
    output = matrix.copy().tocsr()
    rows = np.repeat(np.arange(output.shape[0]), np.diff(output.indptr))
    output.data *= diagonal[rows] * diagonal[output.indices]
    output.sum_duplicates()
    output.eliminate_zeros()
    output.sort_indices()
    return output


def _high_contrast(k: int, contrast: float, coarse_blocks: tuple[int, int]) -> sp.csr_matrix:
    if contrast <= 1 or not np.isfinite(contrast):
        raise V3InputError("contrast must be finite and greater than one")
    bx, by = coarse_blocks
    if bx < 1 or by < 1 or bx > k or by > k:
        raise V3InputError("invalid coarse block shape")
    i = np.tile(np.arange(k), k)
    j = np.repeat(np.arange(k), k)
    block_x = np.minimum((i * bx) // k, bx - 1)
    block_y = np.minimum((j * by) // k, by - 1)
    high = (block_x + block_y) % 2 == 1
    diagonal = np.where(high, np.sqrt(contrast), 1.0).astype(float)
    return _symmetric_diagonal_scale(_poisson2d(k), diagonal)


def _dld(k: int, scale_decades: float) -> sp.csr_matrix:
    if scale_decades <= 0 or not np.isfinite(scale_decades):
        raise V3InputError("scale_decades must be finite and positive")
    n = k * k
    diagonal = np.power(10.0, np.linspace(-scale_decades / 2, scale_decades / 2, n))
    return _symmetric_diagonal_scale(_poisson2d(k), diagonal)


def _rotating_convection(k: int, max_cell_peclet: float) -> sp.csr_matrix:
    if k < 3 or max_cell_peclet <= 0 or not np.isfinite(max_cell_peclet):
        raise V3InputError("invalid rotating-convection parameters")
    h = 1.0 / (k + 1)
    diffusion = h / (4.0 * max_cell_peclet)
    n = k * k
    d = diffusion / (h * h)
    xs = (np.arange(k) + 1) * h
    ys = (np.arange(k) + 1) * h
    cx = np.repeat(ys - 0.5, k) / (2 * h)
    cy = np.tile(0.5 - xs, k) / (2 * h)
    main = np.full(n, 4 * d)
    west = (-d - cx)[1:]
    east = (-d + cx)[:-1]
    south = (-d - cy)[k:]
    north = (-d + cy)[:-k]
    adjacent = np.arange(1, n)
    west = np.where(adjacent % k == 0, 0.0, west)
    east = np.where(adjacent % k == 0, 0.0, east)
    return sp.diags(
        [south, west, main, east, north],
        [-k, -1, 0, 1, k],
        shape=(n, n),
        format="csr",
    )


def build_generated_v3_input(
    generator: str, parameters: Mapping[str, Any]
) -> GeneratedV3Input:
    matrix_free = generator.startswith("matrix_free_")
    base = generator.removeprefix("matrix_free_") if matrix_free else generator
    if base == "rotating_convection_v3":
        base = "rotating_convection_diffusion_v3"
    if base == "anisotropic_spd_v3":
        values = _require_parameters(generator, parameters, {"k", "alpha"})
        matrix = _poisson2d(int(values["k"]), ax=1.0, ay=float(values["alpha"]))
    elif base == "high_contrast_spd_v3":
        values = _require_parameters(
            generator, parameters, {"k", "contrast", "coarse_blocks"}
        )
        blocks = values["coarse_blocks"]
        if not isinstance(blocks, list) or len(blocks) != 2:
            raise V3InputError("coarse_blocks must be a two-element JSON array")
        matrix = _high_contrast(
            int(values["k"]),
            float(values["contrast"]),
            (int(blocks[0]), int(blocks[1])),
        )
    elif base == "dld_scaled_spd_v3":
        values = _require_parameters(generator, parameters, {"k", "scale_decades"})
        matrix = _dld(int(values["k"]), float(values["scale_decades"]))
    elif base == "shifted_neumann_spd_v3":
        values = _require_parameters(generator, parameters, {"k", "mu"})
        mu = float(values["mu"])
        if mu <= 0 or not np.isfinite(mu):
            raise V3InputError("shifted Neumann mu must be finite and positive")
        k = int(values["k"])
        matrix = (_neumann2d(k) + mu * sp.eye(k * k, format="csr")).tocsr()
    elif base == "rotating_convection_diffusion_v3":
        values = _require_parameters(
            generator, parameters, {"k", "max_cell_peclet"}
        )
        matrix = _rotating_convection(
            int(values["k"]), float(values["max_cell_peclet"])
        )
    else:
        raise V3InputError(f"unknown v3 generator {generator!r}")
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    matrix.sort_indices()
    return GeneratedV3Input(matrix, matrix_free, generator, dict(parameters))


def operator_image_rhs(
    matrix: sp.spmatrix, *, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x_true = rng.standard_normal(matrix.shape[1]).astype(float)
    b = np.asarray(matrix @ x_true, dtype=float).reshape(-1)
    return b, x_true
