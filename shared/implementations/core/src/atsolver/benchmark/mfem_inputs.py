from __future__ import annotations

import json
import hashlib
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from atsolver.config import find_project_root
from atsolver.benchmark.loaders import load_matrix_market
from atsolver.schemas import ProblemMetadata

MFEM_FAMILIES = {"poisson3d": 3, "anisodiff3d": 3, "advdiff2d": 2}
MFEM_PARAMETER_DEFAULTS: dict[str, dict[str, float]] = {
    "poisson3d": {},
    "anisodiff3d": {"anisotropy": 0.001, "angle": math.pi / 4.0},
    "advdiff2d": {"diffusion": 0.01, "velocity_x": 1.0, "velocity_y": 0.5},
}


def mfem_parameters(family: str, coefficients: dict[str, Any] | None = None) -> dict[str, float]:
    if family not in MFEM_PARAMETER_DEFAULTS:
        raise ValueError(f"unknown MFEM family: {family}")
    supplied = dict(coefficients or {})
    unexpected = set(supplied) - set(MFEM_PARAMETER_DEFAULTS[family])
    if unexpected:
        raise ValueError(f"unsupported coefficients for {family}: {sorted(unexpected)}")
    parameters = {
        **MFEM_PARAMETER_DEFAULTS[family],
        **{key: float(value) for key, value in supplied.items()},
    }
    if not all(math.isfinite(value) for value in parameters.values()):
        raise ValueError("MFEM coefficients must be finite")
    if any(parameters.get(key, 1.0) <= 0.0 for key in ("anisotropy", "diffusion")):
        raise ValueError("MFEM anisotropy and diffusion must be positive")
    return parameters


def mfem_case_name(family: str, cells: int, coefficients: dict[str, Any] | None = None) -> str:
    if family not in MFEM_FAMILIES or not isinstance(cells, int) or cells < 2:
        raise ValueError("MFEM requires a supported family and at least two cells per axis")
    parameters = mfem_parameters(family, coefficients)
    suffix = "".join(
        f"-{key}-{value!r}"
        for key, value in parameters.items()
        if value != MFEM_PARAMETER_DEFAULTS[family][key]
    )
    return f"{family}-c{cells}{suffix}"


def default_mfem_root() -> Path:
    configured = os.environ.get("ATSOLVER_MFEM_ROOT")
    if configured:
        return Path(configured)
    return find_project_root() / "data/matrices/mfem"


def load_prepared_mfem_case(
    *,
    case_id: str,
    family: str,
    cells: int,
    coefficients: dict[str, Any] | None = None,
    expected_file_sha256s: dict[str, str] | None = None,
):
    parameters = mfem_parameters(family, coefficients)
    directory = default_mfem_root() / mfem_case_name(family, cells, parameters)
    metadata = _validate_mfem_export(
        directory,
        family=family,
        cells=cells,
        parameters=parameters,
        expected_file_sha256s=expected_file_sha256s,
    )
    return load_matrix_market(
        case_id,
        matrix_path=directory / "matrix.mtx",
        rhs_path=directory / "rhs.txt",
        metadata=ProblemMetadata(
            family=f"mfem/{family}",
            source="mfem-4.8-assembly",
            matrix_origin=f"mfem_{family}_cells{cells}",
            is_spd=family in {"poisson3d", "anisodiff3d"},
            is_symmetric=family in {"poisson3d", "anisodiff3d"},
            notes=json.dumps(metadata, sort_keys=True, separators=(",", ":")),
        ),
    )


def _validate_mfem_export(
    directory: Path,
    *,
    family: str,
    cells: int,
    parameters: dict[str, float],
    expected_file_sha256s: dict[str, str] | None = None,
) -> dict[str, Any]:
    try:
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"MFEM case {family}, cells={cells} has not been prepared") from exc
    expected_coefficients = {
        **MFEM_PARAMETER_DEFAULTS["anisodiff3d"],
        **MFEM_PARAMETER_DEFAULTS["advdiff2d"],
        **parameters,
    }
    expected = {
        "generator": "atsolver-mfem-assemble-v1",
        "mfem_version": "4.8",
        "family": family,
        "cells_per_axis": cells,
        "dimension": MFEM_FAMILIES[family],
        "order": 1,
        "boundary": "homogeneous_dirichlet_interior_dofs",
        "element_ordering": "lexicographic",
        "load": "constant_one",
        "scalar_type": "float64",
        "anisotropy_ratio": expected_coefficients["anisotropy"],
        "rotation_y_radians": expected_coefficients["angle"],
        "advection_diffusion": expected_coefficients["diffusion"],
        "advection_velocity": [
            expected_coefficients["velocity_x"],
            expected_coefficients["velocity_y"],
        ],
    }
    mismatches = [key for key, value in expected.items() if metadata.get(key) != value]
    if mismatches:
        raise ValueError(f"prepared MFEM metadata mismatch: {sorted(mismatches)}")
    n = (cells - 1) ** MFEM_FAMILIES[family]
    if metadata.get("n") != n:
        raise ValueError("prepared MFEM export has the wrong interior-DOF count")
    for filename in ("matrix.mtx", "rhs.txt"):
        if not (directory / filename).is_file():
            raise ValueError(f"prepared MFEM export is missing {filename}")
    if expected_file_sha256s is not None:
        expected_names = {
            "matrix.mtx": "matrix_sha256",
            "rhs.txt": "rhs_sha256",
            "metadata.json": "metadata_sha256",
        }
        if set(expected_file_sha256s) != set(expected_names.values()):
            raise ValueError("MFEM expected file hashes are incomplete")
        for filename, key in expected_names.items():
            if _sha256_file(directory / filename) != expected_file_sha256s[key]:
                raise ValueError(f"prepared MFEM {filename} SHA-256 mismatch")
    rhs = np.loadtxt(directory / "rhs.txt", dtype=np.float64, ndmin=1)
    if rhs.shape != (n,) or not np.all(np.isfinite(rhs)):
        raise ValueError("prepared MFEM RHS is invalid")
    return metadata


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
