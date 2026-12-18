"""Trusted bridge for the pinned, direct HYPRE batch/session executable.

This backend is intentionally separate from :mod:`hypredrive_backend`.  It owns
one assembled matrix for the lifetime of a native worker, rebuilds a Krylov plus
preconditioner setup at explicit RHS boundaries, and verifies every returned
solution again from the original SciPy CSR matrix.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import signal
import stat
import struct
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

import numpy as np
import scipy.io
import scipy.sparse as sp

from .metrics import stable_l2_norm
from .v3_design import canonical_array_sha256, canonical_csr_sha256
from .exec_descriptor import exec_path_for_descriptor


HYPRE_NATIVE_BACKEND_SCHEMA = "autopcg-hypre-native-backend-result-v1"
HYPRE_NATIVE_RESULT_SCHEMA = "autopcg-hypre-native-result-v1"
HYPRE_NATIVE_BACKEND_VERSION = "autopcg-hypre-native-backend-v1"
HYPRE_COMMIT = "9dc9e18aed6a945a95f966e57daacfb1c269f6ec"
HYPRE_VERSION = [3, 1, 0]
INPUT_MAGIC = b"AUTOPCGHYPNAT01\x00"
RHS_NORM_FLOOR = 1.0e-30
DEFAULT_TIMEOUT_SEC = 3600.0
MAX_RESULT_BYTES = 16 * 1024 * 1024


class HypreNativeBackendError(ValueError):
    """The native HYPRE request, execution, or receipt was invalid."""


def _strict_object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"duplicate JSON key: {key}")
        value[key] = item
    return value


def _require_finite_json_tree(value: Any) -> None:
    if type(value) is float and not math.isfinite(value):
        raise ValueError("non-finite JSON number")
    if isinstance(value, dict):
        for item in value.values():
            _require_finite_json_tree(item)
    elif isinstance(value, list):
        for item in value:
            _require_finite_json_tree(item)


def _strict_json_loads(source: str | bytes, *, label: str) -> Any:
    try:
        value = json.loads(
            source,
            object_pairs_hook=_strict_object_pairs,
            parse_constant=lambda token: (_ for _ in ()).throw(
                ValueError(f"non-finite JSON token {token}")
            ),
        )
        _require_finite_json_tree(value)
        return value
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise HypreNativeBackendError(
            f"{label} is not strict finite UTF-8 JSON"
        ) from exc


NativeSpawnCallback = Callable[[int, Path], None]


@dataclass(frozen=True)
class NativeProcessOutcome:
    """Auditable boundary returned by an injected native-process launcher."""

    returncode: int | None
    pid: int
    wall_time_sec: float
    termination_reason: str
    stderr_tail: str = ""


class NativeProcessRunner(Protocol):
    """Interface implemented by the shared timeout/cgroup resource guard."""

    def __call__(
        self,
        command: Sequence[str],
        *,
        environment: Mapping[str, str],
        timeout_sec: float | None,
        phase_path: Path,
        on_spawn: NativeSpawnCallback | None,
        pass_fds: Sequence[int],
    ) -> NativeProcessOutcome: ...


def _sha256_descriptor(descriptor: int) -> str:
    digest = hashlib.sha256()
    offset = 0
    while True:
        chunk = os.pread(descriptor, 1024 * 1024, offset)
        if not chunk:
            break
        digest.update(chunk)
        offset += len(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class _FileBinding:
    requested_path: Path
    resolved_path: Path
    device: int
    inode: int
    size: int
    sha256: str
    executable: bool

    @classmethod
    def bind(
        cls, path: Path, *, label: str, executable: bool = False
    ) -> "_FileBinding":
        requested = path.absolute()
        try:
            info = requested.lstat()
        except OSError as exc:
            raise HypreNativeBackendError(f"{label} is unavailable") from exc
        if requested.is_symlink() or not stat.S_ISREG(info.st_mode):
            raise HypreNativeBackendError(
                f"{label} must be a regular non-symlink file"
            )
        if executable and not os.access(requested, os.X_OK):
            raise HypreNativeBackendError(f"{label} is not executable")
        descriptor = os.open(
            requested, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        )
        try:
            opened = os.fstat(descriptor)
            if not stat.S_ISREG(opened.st_mode) or (
                opened.st_dev,
                opened.st_ino,
                opened.st_size,
            ) != (info.st_dev, info.st_ino, info.st_size):
                raise HypreNativeBackendError(f"{label} changed during binding")
            digest = _sha256_descriptor(descriptor)
        finally:
            os.close(descriptor)
        return cls(
            requested_path=requested,
            resolved_path=requested.resolve(strict=True),
            device=int(info.st_dev),
            inode=int(info.st_ino),
            size=int(info.st_size),
            sha256=digest,
            executable=executable,
        )

    def verify(self, *, stage: str) -> None:
        try:
            info = self.requested_path.lstat()
            if self.requested_path.is_symlink() or not stat.S_ISREG(info.st_mode):
                raise OSError("file kind changed")
            if self.requested_path.resolve(strict=True) != self.resolved_path:
                raise OSError("resolved path changed")
            if (info.st_dev, info.st_ino, info.st_size) != (
                self.device,
                self.inode,
                self.size,
            ):
                raise OSError("file identity or size changed")
            descriptor = os.open(
                self.requested_path,
                os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
            )
            try:
                opened = os.fstat(descriptor)
                if (opened.st_dev, opened.st_ino, opened.st_size) != (
                    self.device,
                    self.inode,
                    self.size,
                ) or _sha256_descriptor(descriptor) != self.sha256:
                    raise OSError("file bytes changed")
            finally:
                os.close(descriptor)
        except OSError as exc:
            raise HypreNativeBackendError(
                f"bound input changed during {stage}: {self.requested_path.name}"
            ) from exc


def _bind_distinct_inputs(
    matrix_path: Path, rhs_path: Path, executable: Path
) -> tuple[_FileBinding, _FileBinding, _FileBinding]:
    bindings = (
        _FileBinding.bind(matrix_path, label="matrix input"),
        _FileBinding.bind(rhs_path, label="RHS input"),
        _FileBinding.bind(
            executable, label="native HYPRE executable", executable=True
        ),
    )
    identities = {(item.device, item.inode) for item in bindings}
    if len(identities) != len(bindings):
        raise HypreNativeBackendError(
            "matrix, RHS, and executable must not hard-link alias"
        )
    return bindings


def _verify_bindings(bindings: Sequence[_FileBinding], *, stage: str) -> None:
    for binding in bindings:
        binding.verify(stage=stage)


def _validate_output_target(
    output_path: Path, *, protected: Sequence[_FileBinding]
) -> Path:
    requested = output_path.absolute()
    if requested.is_symlink():
        raise HypreNativeBackendError("output path must not be a symlink")
    resolved = requested.resolve()
    for binding in protected:
        if resolved == binding.resolved_path:
            raise HypreNativeBackendError(
                "output path must not overwrite an input or executable"
            )
        if requested.exists():
            try:
                if os.path.samefile(requested, binding.requested_path):
                    raise HypreNativeBackendError(
                        "output path must not hard-link alias an input or executable"
                    )
            except OSError as exc:
                raise HypreNativeBackendError("output alias check failed") from exc
    if requested.exists() and not stat.S_ISREG(requested.lstat().st_mode):
        raise HypreNativeBackendError("existing output must be a regular file")
    return resolved


AMG_COARSEN_TYPES = {
    "cljp": 0,
    "rs": 1,
    "rs3": 3,
    "falgout": 6,
    "pmis": 8,
    "hmis": 10,
}
AMG_INTERP_TYPES = {
    "mod_classical": 0,
    "direct_sep_weights": 3,
    "multipass": 4,
    "extended+i": 6,
    "standard": 8,
    "extended": 14,
    "mm_extended": 16,
    "mm_extended+i": 17,
    "mm_extended+e": 18,
    "one_point": 100,
}
AMG_RESTRICTION_TYPES = {
    "p_transpose": 0,
    "air_1": 1,
    "air_2": 2,
    "neumann_air_0": 3,
    "neumann_air_1": 4,
    "neumann_air_2": 5,
    "air_1.5": 15,
}
AMG_RELAX_DOWN = {
    "jacobi_non_mv": 0,
    "forward-hgs": 3,
    "chaotic-hgs": 5,
    "hsgs": 6,
    "jacobi": 7,
    "l1-hsgs": 8,
    "2gs-it1": 11,
    "2gs-it2": 12,
    "forward-hl1gs": 13,
    "cg": 15,
    "chebyshev": 16,
    "l1-jacobi": 18,
    "l1sym-hgs": 89,
}
AMG_RELAX_UP = {
    "jacobi_non_mv": 0,
    "backward-hgs": 4,
    "chaotic-hgs": 5,
    "hsgs": 6,
    "jacobi": 7,
    "l1-hsgs": 8,
    "2gs-it1": 11,
    "2gs-it2": 12,
    "backward-hl1gs": 14,
    "cg": 15,
    "chebyshev": 16,
    "l1-jacobi": 18,
    "l1sym-hgs": 89,
}
AMG_RELAX_COARSE = {
    "jacobi_non_mv": 0,
    "hsgs": 6,
    "jacobi": 7,
    "l1-hsgs": 8,
    "ge": 9,
    "2gs-it1": 11,
    "2gs-it2": 12,
    "forward-hl1gs": 13,
    "backward-hl1gs": 14,
    "cg": 15,
    "chebyshev": 16,
    "l1-jacobi": 18,
    "l1sym-hgs": 89,
    "lu_piv": 99,
    "lu_inv": 199,
}
_BACKEND_STABLE_AMG_RELAX_COARSE = {
    name: value for name, value in AMG_RELAX_COARSE.items() if name != "chebyshev"
}
ILU_TYPES = {
    "bj-iluk": 0,
    "bj-ilut": 1,
    "gmres-iluk": 10,
    "gmres-ilut": 11,
    "nsh-iluk": 20,
    "nsh-ilut": 21,
    "ras-iluk": 30,
    "ras-ilut": 31,
    "ddpq-gmres-iluk": 40,
    "ddpq-gmres-ilut": 41,
    "rap-mod-ilu0": 50,
}
FSAI_ALGO_TYPES = {"bj-afsai": 1, "bj-sfsai": 3}

_PCG_AMG_RELAXATION_PAIRS = {
    ("jacobi_non_mv", "jacobi_non_mv"),
    ("jacobi", "jacobi"),
    ("l1-jacobi", "l1-jacobi"),
    ("hsgs", "hsgs"),
    ("l1-hsgs", "l1-hsgs"),
    ("l1sym-hgs", "l1sym-hgs"),
    ("chebyshev", "chebyshev"),
    ("forward-hgs", "backward-hgs"),
    ("forward-hl1gs", "backward-hl1gs"),
}
_PCG_AMG_COARSE = {
    "ge",
    "lu_piv",
    "lu_inv",
    "jacobi_non_mv",
    "jacobi",
    "l1-jacobi",
    "hsgs",
    "l1-hsgs",
    "l1sym-hgs",
}

_AMG_DEFAULTS: dict[str, Any] = {
    "coarsen_type": "hmis",
    "interp_type": "extended+i",
    "restriction_type": "p_transpose",
    "strong_threshold": 0.25,
    "trunc_factor": 0.0,
    "p_max": 4,
    "agg_levels": 0,
    "relax_down": "forward-hl1gs",
    "relax_up": "backward-hl1gs",
    "relax_coarse": "ge",
    "num_sweeps": 1,
    "max_levels": 25,
}
_ILU_DEFAULTS: dict[str, Any] = {
    "type": "bj-iluk",
    "fill_level": 0,
    "max_nnz_row": 200,
    "drop_threshold": 1.0e-2,
    "reordering": 0,
    "tri_solve": 1,
    "lower_jacobi_iters": 5,
    "upper_jacobi_iters": 5,
    "schur_max_iter": 3,
    "nsh_drop_threshold": 1.0e-2,
}
_FSAI_DEFAULTS: dict[str, Any] = {
    "algo_type": "bj-afsai",
    "max_steps": 5,
    "max_step_size": 3,
    "max_nnz_row": 15,
    "num_levels": 1,
    "threshold": 1.0e-3,
    "kap_tolerance": 1.0e-3,
    "eig_max_iters": 5,
}


def _regular_file(path: Path, *, label: str) -> None:
    try:
        info = path.lstat()
    except OSError as exc:
        raise HypreNativeBackendError(f"{label} is unavailable") from exc
    if path.is_symlink() or not stat.S_ISREG(info.st_mode):
        raise HypreNativeBackendError(f"{label} must be a regular non-symlink file")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_sha256(value: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        dict(value), sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def _finite_number(
    value: Any, *, label: str, minimum: float, maximum: float | None = None
) -> float:
    if type(value) not in {int, float}:
        raise HypreNativeBackendError(f"{label} must be a number")
    result = float(value)
    if not math.isfinite(result) or result < minimum or (
        maximum is not None and result > maximum
    ):
        upper = "" if maximum is None else f" and <= {maximum}"
        raise HypreNativeBackendError(f"{label} must be finite and >= {minimum}{upper}")
    return result


def _integer(
    value: Any, *, label: str, minimum: int, maximum: int
) -> int:
    if type(value) is not int or value < minimum or value > maximum:
        raise HypreNativeBackendError(
            f"{label} must be an integer in [{minimum}, {maximum}]"
        )
    return value


def _enum(value: Any, choices: Mapping[str, int], *, label: str) -> str:
    if type(value) is not str or value not in choices:
        raise HypreNativeBackendError(
            f"{label} must be one of {sorted(choices)}"
        )
    return value


def canonicalize_matrix(matrix: sp.spmatrix) -> sp.csr_matrix:
    if not sp.issparse(matrix) or np.iscomplexobj(matrix.data):
        raise HypreNativeBackendError("matrix must be a real sparse matrix")
    csr = matrix.tocsr(copy=True)
    if csr.ndim != 2 or csr.shape[0] != csr.shape[1] or csr.shape[0] < 1:
        raise HypreNativeBackendError("matrix must be nonempty and square")
    csr = csr.astype(np.float64, copy=False)
    csr.sum_duplicates()
    csr.eliminate_zeros()
    csr.sort_indices()
    int_max = np.iinfo(np.int32).max
    if csr.shape[0] > int_max or csr.nnz > int_max:
        raise HypreNativeBackendError("matrix exceeds the pinned 32-bit HYPRE build")
    if csr.nnz < 1 or not np.all(np.isfinite(csr.data)):
        raise HypreNativeBackendError("matrix must have finite nonzero entries")
    if (
        csr.indptr.shape != (csr.shape[0] + 1,)
        or csr.indices.shape != (csr.nnz,)
        or np.any(csr.indptr[1:] < csr.indptr[:-1])
        or np.any(csr.indices < 0)
        or np.any(csr.indices >= csr.shape[1])
        or np.any(np.diff(csr.indptr) > int_max)
    ):
        raise HypreNativeBackendError("matrix CSR structure is invalid")
    return csr


def load_matrix(path: Path) -> sp.csr_matrix:
    _regular_file(path, label="matrix input")
    try:
        if path.suffix.lower() == ".mtx":
            value = scipy.io.mmread(path, spmatrix=True)
            return canonicalize_matrix(
                value if sp.issparse(value) else sp.coo_matrix(value)
            )
        if path.suffix.lower() == ".npz":
            with np.load(path, allow_pickle=False) as arrays:
                if set(arrays.files) != {"data", "indices", "indptr", "shape"}:
                    raise HypreNativeBackendError(
                        "CSR NPZ must contain data, indices, indptr, and shape"
                    )
                raw_shape = np.asarray(arrays["shape"])
                if raw_shape.shape != (2,) or not np.issubdtype(
                    raw_shape.dtype, np.integer
                ):
                    raise HypreNativeBackendError("CSR NPZ shape is invalid")
                shape = tuple(int(item) for item in raw_shape)
                data = np.asarray(arrays["data"])
                indices = np.asarray(arrays["indices"])
                indptr = np.asarray(arrays["indptr"])
                if (
                    data.ndim != 1
                    or indices.ndim != 1
                    or indptr.ndim != 1
                    or np.iscomplexobj(data)
                    or not np.issubdtype(data.dtype, np.number)
                    or not np.issubdtype(indices.dtype, np.integer)
                    or not np.issubdtype(indptr.dtype, np.integer)
                ):
                    raise HypreNativeBackendError("CSR NPZ arrays have invalid dtypes")
            return canonicalize_matrix(
                sp.csr_matrix(
                    (
                        np.asarray(data, dtype=np.float64),
                        np.asarray(indices, dtype=np.int64),
                        np.asarray(indptr, dtype=np.int64),
                    ),
                    shape=shape,
                )
            )
    except HypreNativeBackendError:
        raise
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise HypreNativeBackendError("matrix input cannot be decoded") from exc
    raise HypreNativeBackendError("matrix input must use canonical CSR .npz or .mtx")


def load_rhs_matrix(path: Path, *, n: int) -> np.ndarray:
    """Load the public n-by-K RHS convention and return contiguous K-by-n data."""

    _regular_file(path, label="RHS input")
    try:
        if path.suffix.lower() == ".npy":
            value = np.load(path, allow_pickle=False)
        elif path.suffix.lower() == ".mtx":
            value = scipy.io.mmread(path, spmatrix=True)
        else:
            value = np.loadtxt(path)
    except (OSError, ValueError, TypeError) as exc:
        raise HypreNativeBackendError("RHS input cannot be decoded") from exc
    if sp.issparse(value):
        value = value.toarray()
    raw = np.asarray(value)
    if np.iscomplexobj(raw) or not np.issubdtype(raw.dtype, np.number):
        raise HypreNativeBackendError("RHS input must be real numeric data")
    if raw.ndim == 1:
        if raw.shape != (n,):
            raise HypreNativeBackendError(f"single RHS must have shape ({n},)")
        public = raw.reshape(n, 1)
    elif raw.ndim == 2 and raw.shape[0] == n and raw.shape[1] >= 1:
        public = raw
    else:
        raise HypreNativeBackendError(
            f"multiple RHS input must use unambiguous public shape ({n}, K)"
        )
    result = np.ascontiguousarray(np.asarray(public, dtype=np.float64).T)
    if not np.all(np.isfinite(result)):
        raise HypreNativeBackendError("RHS input must contain only finite values")
    if result.shape[0] > np.iinfo(np.int32).max:
        raise HypreNativeBackendError("RHS count exceeds HYPRE_Int")
    return result


def normalize_configuration(
    value: Mapping[str, Any], *, trusted_spd: bool
) -> dict[str, Any]:
    if not isinstance(value, Mapping) or set(value) != {"solver", "preconditioner"}:
        raise HypreNativeBackendError(
            "configuration must contain exactly solver and preconditioner"
        )
    raw_solver = value["solver"]
    raw_preconditioner = value["preconditioner"]
    if not isinstance(raw_solver, Mapping) or not isinstance(
        raw_preconditioner, Mapping
    ):
        raise HypreNativeBackendError("solver and preconditioner must be objects")
    if set(raw_solver) - {"method", "max_iter", "krylov_dim"}:
        raise HypreNativeBackendError("solver contains an unknown field")
    method = _enum(
        raw_solver.get("method"),
        {name: index for index, name in enumerate(("pcg", "gmres", "fgmres", "bicgstab"))},
        label="solver.method",
    )
    max_iter = _integer(
        raw_solver.get("max_iter"),
        label="solver.max_iter",
        minimum=1,
        maximum=np.iinfo(np.int32).max,
    )
    if method in {"gmres", "fgmres"}:
        krylov_dim = _integer(
            raw_solver.get("krylov_dim", 30),
            label="solver.krylov_dim",
            minimum=1,
            maximum=1000,
        )
    else:
        if "krylov_dim" in raw_solver:
            raise HypreNativeBackendError(
                "solver.krylov_dim is only valid for GMRES and FGMRES"
            )
        krylov_dim = 30

    if "family" not in raw_preconditioner:
        raise HypreNativeBackendError("preconditioner.family is required")
    family = _enum(
        raw_preconditioner["family"],
        {"none": 0, "amg": 1, "ilu": 2, "fsai": 3},
        label="preconditioner.family",
    )
    if family == "none":
        if set(raw_preconditioner) != {"family"}:
            raise HypreNativeBackendError(
                "preconditioner none does not accept a parameter section"
            )
        raw_family: Mapping[str, Any] = {}
    else:
        expected_section = family
        if set(raw_preconditioner) - {"family", expected_section}:
            raise HypreNativeBackendError("preconditioner contains an irrelevant field")
        raw_family = raw_preconditioner.get(expected_section, {})
        if not isinstance(raw_family, Mapping):
            raise HypreNativeBackendError(f"preconditioner.{family} must be an object")

    if method == "pcg" and not trusted_spd:
        raise HypreNativeBackendError("PCG requires a trusted SPD certificate")
    if family == "fsai" and not trusted_spd:
        raise HypreNativeBackendError("FSAI requires a trusted SPD certificate")
    if method == "pcg" and family == "ilu":
        raise HypreNativeBackendError("standalone ILU is not a symmetric PCG preconditioner")

    body: dict[str, Any]
    if family == "none":
        body = {}
    elif family == "amg":
        if set(raw_family) - set(_AMG_DEFAULTS):
            raise HypreNativeBackendError("preconditioner.amg contains an unknown field")
        body = {**_AMG_DEFAULTS, **dict(raw_family)}
        body["coarsen_type"] = _enum(
            body["coarsen_type"], AMG_COARSEN_TYPES, label="amg.coarsen_type"
        )
        body["interp_type"] = _enum(
            body["interp_type"], AMG_INTERP_TYPES, label="amg.interp_type"
        )
        body["restriction_type"] = _enum(
            body["restriction_type"],
            {"p_transpose": AMG_RESTRICTION_TYPES["p_transpose"]},
            label="amg.restriction_type",
        )
        body["relax_down"] = _enum(
            body["relax_down"], AMG_RELAX_DOWN, label="amg.relax_down"
        )
        body["relax_up"] = _enum(
            body["relax_up"], AMG_RELAX_UP, label="amg.relax_up"
        )
        body["relax_coarse"] = _enum(
            body["relax_coarse"],
            _BACKEND_STABLE_AMG_RELAX_COARSE,
            label="amg.relax_coarse",
        )
        body["strong_threshold"] = _finite_number(
            body["strong_threshold"],
            label="amg.strong_threshold",
            minimum=0.0,
            maximum=1.0,
        )
        body["trunc_factor"] = _finite_number(
            body["trunc_factor"],
            label="amg.trunc_factor",
            minimum=0.0,
            maximum=1.0,
        )
        body["p_max"] = _integer(
            body["p_max"], label="amg.p_max", minimum=0, maximum=1000
        )
        body["agg_levels"] = _integer(
            body["agg_levels"], label="amg.agg_levels", minimum=0, maximum=25
        )
        body["num_sweeps"] = _integer(
            body["num_sweeps"], label="amg.num_sweeps", minimum=1, maximum=10
        )
        body["max_levels"] = _integer(
            body["max_levels"], label="amg.max_levels", minimum=1, maximum=100
        )
        if method == "pcg" and (
            body["restriction_type"] != "p_transpose"
            or (body["relax_down"], body["relax_up"])
            not in _PCG_AMG_RELAXATION_PAIRS
            or body["relax_coarse"] not in _PCG_AMG_COARSE
        ):
            raise HypreNativeBackendError(
                "PCG with AMG requires transpose restriction, a symmetric relaxation "
                "cycle, and a backend-stable symmetric coarse solver"
            )
    elif family == "ilu":
        if set(raw_family) - set(_ILU_DEFAULTS):
            raise HypreNativeBackendError("preconditioner.ilu contains an unknown field")
        body = {**_ILU_DEFAULTS, **dict(raw_family)}
        body["type"] = _enum(body["type"], ILU_TYPES, label="ilu.type")
        body["fill_level"] = _integer(
            body["fill_level"], label="ilu.fill_level", minimum=0, maximum=20
        )
        body["max_nnz_row"] = _integer(
            body["max_nnz_row"], label="ilu.max_nnz_row", minimum=1, maximum=5000
        )
        body["drop_threshold"] = _finite_number(
            body["drop_threshold"],
            label="ilu.drop_threshold",
            minimum=0.0,
            maximum=1.0,
        )
        for name in ("reordering", "tri_solve"):
            body[name] = _integer(
                body[name], label=f"ilu.{name}", minimum=0, maximum=1
            )
        for name in ("lower_jacobi_iters", "upper_jacobi_iters"):
            body[name] = _integer(
                body[name], label=f"ilu.{name}", minimum=1, maximum=50
            )
        body["schur_max_iter"] = _integer(
            body["schur_max_iter"],
            label="ilu.schur_max_iter",
            minimum=1,
            maximum=100,
        )
        body["nsh_drop_threshold"] = _finite_number(
            body["nsh_drop_threshold"],
            label="ilu.nsh_drop_threshold",
            minimum=0.0,
            maximum=1.0,
        )
    else:
        if set(raw_family) - set(_FSAI_DEFAULTS):
            raise HypreNativeBackendError("preconditioner.fsai contains an unknown field")
        body = {**_FSAI_DEFAULTS, **dict(raw_family)}
        body["algo_type"] = _enum(
            body["algo_type"], FSAI_ALGO_TYPES, label="fsai.algo_type"
        )
        body["max_steps"] = _integer(
            body["max_steps"], label="fsai.max_steps", minimum=1, maximum=30
        )
        body["max_step_size"] = _integer(
            body["max_step_size"],
            label="fsai.max_step_size",
            minimum=1,
            maximum=10,
        )
        body["max_nnz_row"] = _integer(
            body["max_nnz_row"], label="fsai.max_nnz_row", minimum=1, maximum=500
        )
        body["num_levels"] = _integer(
            body["num_levels"], label="fsai.num_levels", minimum=1, maximum=10
        )
        body["eig_max_iters"] = _integer(
            body["eig_max_iters"],
            label="fsai.eig_max_iters",
            minimum=0,
            maximum=100,
        )
        for name in ("threshold", "kap_tolerance"):
            body[name] = _finite_number(
                body[name], label=f"fsai.{name}", minimum=0.0, maximum=1.0
            )

    normalized_solver: dict[str, Any] = {
        "method": method,
        "max_iter": max_iter,
    }
    if method in {"gmres", "fgmres"}:
        normalized_solver["krylov_dim"] = krylov_dim
    normalized_preconditioner: dict[str, Any] = {"family": family}
    if family != "none":
        normalized_preconditioner[family] = body
    return {
        "solver": normalized_solver,
        "preconditioner": normalized_preconditioner,
    }


def _write_native_input(path: Path, matrix: sp.csr_matrix, rhs: np.ndarray) -> None:
    with path.open("wb") as handle:
        handle.write(
            struct.pack(
                "<16sQQQ", INPUT_MAGIC, matrix.shape[0], matrix.nnz, rhs.shape[0]
            )
        )
        handle.write(np.asarray(matrix.indptr, dtype="<i8").tobytes(order="C"))
        handle.write(np.asarray(matrix.indices, dtype="<i8").tobytes(order="C"))
        handle.write(np.asarray(matrix.data, dtype="<f8").tobytes(order="C"))
        handle.write(np.asarray(rhs, dtype="<f8").tobytes(order="C"))
        handle.flush()
        os.fsync(handle.fileno())


def _read_json(path: Path, *, label: str, maximum_bytes: int) -> dict[str, Any]:
    _regular_file(path, label=label)
    if path.stat().st_size > maximum_bytes:
        raise HypreNativeBackendError(f"{label} is oversized")
    try:
        value = _strict_json_loads(path.read_bytes(), label=label)
    except OSError as exc:
        raise HypreNativeBackendError(f"{label} cannot be read") from exc
    if not isinstance(value, dict):
        raise HypreNativeBackendError(f"{label} must be a JSON object")
    return value


def _read_phase_if_available(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    value = _read_json(path, label="native HYPRE phase receipt", maximum_bytes=4096)
    if set(value) != {"phase", "pid", "rhs_index", "setup_generation"}:
        raise HypreNativeBackendError("native HYPRE phase receipt has an unexpected schema")
    if (
        type(value["phase"]) is not str
        or not value["phase"]
        or type(value["pid"]) is not int
        or value["pid"] < 1
        or (value["rhs_index"] is not None and type(value["rhs_index"]) is not int)
        or (
            value["setup_generation"] is not None
            and type(value["setup_generation"]) is not int
        )
    ):
        raise HypreNativeBackendError("native HYPRE phase receipt is invalid")
    return value


def default_native_process_runner(
    command: Sequence[str],
    *,
    environment: Mapping[str, str],
    timeout_sec: float | None,
    phase_path: Path,
    on_spawn: NativeSpawnCallback | None,
    pass_fds: Sequence[int] = (),
) -> NativeProcessOutcome:
    """Launch the worker with process-group cleanup but no memory enforcement.

    The public workload layer can inject its cgroup-aware runner through
    :func:`run_hypre_native`; this fallback deliberately implements only the
    local timeout and process-group safety boundary.
    """

    started = time.monotonic()
    with tempfile.TemporaryFile(mode="w+b") as stderr_log:
        process = subprocess.Popen(
            list(command),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=stderr_log,
            env=dict(environment),
            pass_fds=tuple(pass_fds),
            start_new_session=True,
        )
        try:
            if on_spawn is not None:
                on_spawn(process.pid, phase_path)
            try:
                process.wait(timeout=timeout_sec)
                reason = "exited" if process.returncode >= 0 else "signal"
            except subprocess.TimeoutExpired:
                reason = "timeout"
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
        except BaseException:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            raise
        stderr_log.flush()
        stderr_log.seek(0, os.SEEK_END)
        stderr_log.seek(max(0, stderr_log.tell() - 4096), os.SEEK_SET)
        tail = stderr_log.read(4096).decode("utf-8", errors="replace")
    return NativeProcessOutcome(
        returncode=process.returncode,
        pid=process.pid,
        wall_time_sec=time.monotonic() - started,
        termination_reason=reason,
        stderr_tail=tail[-4096:],
    )


def _identity(executable_fd: int, environment: Mapping[str, str]) -> dict[str, Any]:
    completed = subprocess.run(
        [exec_path_for_descriptor(executable_fd), "--identity-json"],
        check=False,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=30.0,
        env=dict(environment),
        pass_fds=(executable_fd,),
    )
    if completed.returncode != 0 or len(completed.stdout) > 16384:
        raise HypreNativeBackendError("native executable identity probe failed")
    value = _strict_json_loads(
        completed.stdout, label="native executable identity"
    )
    expected = {
        "backend_version": HYPRE_NATIVE_BACKEND_VERSION,
        "hypre_commit": HYPRE_COMMIT,
        "hypre_version": HYPRE_VERSION,
        "input_schema": "AUTOPCGHYPNAT01",
        "native_result_schema": HYPRE_NATIVE_RESULT_SCHEMA,
    }
    if (
        not isinstance(value, dict)
        or set(value) != set(expected)
        or value != expected
        or type(value["backend_version"]) is not str
        or type(value["hypre_commit"]) is not str
        or type(value["input_schema"]) is not str
        or type(value["native_result_schema"]) is not str
        or type(value["hypre_version"]) is not list
        or any(type(item) is not int for item in value["hypre_version"])
    ):
        raise HypreNativeBackendError("native executable identity does not match the pin")
    return value


def _command(
    *,
    executable: Path,
    native_input: Path,
    native_result: Path,
    native_solution: Path,
    native_phase: Path,
    configuration: Mapping[str, Any],
    rhs_per_setup: int,
    initial_guess_policy: str,
    trusted_spd: bool,
    rtol: float,
    atol: float,
    rhs_norm_floor: float,
) -> list[str]:
    solver = configuration["solver"]
    preconditioner = configuration["preconditioner"]
    family = preconditioner["family"]
    body = preconditioner.get(family, {})
    command = [
        str(executable.resolve()),
        "--input",
        str(native_input),
        "--result",
        str(native_result),
        "--solution",
        str(native_solution),
        "--phase-file",
        str(native_phase),
        "--solver",
        solver["method"],
        "--preconditioner",
        family,
        "--initial-guess-policy",
        initial_guess_policy,
        "--trusted-spd",
        "1" if trusted_spd else "0",
        "--rhs-per-setup",
        str(rhs_per_setup),
        "--max-iter",
        str(solver["max_iter"]),
        "--rtol",
        repr(rtol),
        "--atol",
        repr(atol),
        "--rhs-norm-floor",
        repr(rhs_norm_floor),
    ]
    if solver["method"] in {"gmres", "fgmres"}:
        command.extend(("--krylov-dim", str(solver["krylov_dim"])))
    if family == "amg":
        options = {
            "--amg-coarsen-type": AMG_COARSEN_TYPES[body["coarsen_type"]],
            "--amg-interp-type": AMG_INTERP_TYPES[body["interp_type"]],
            "--amg-restriction-type": AMG_RESTRICTION_TYPES[
                body["restriction_type"]
            ],
            "--amg-p-max": body["p_max"],
            "--amg-agg-levels": body["agg_levels"],
            "--amg-relax-down": AMG_RELAX_DOWN[body["relax_down"]],
            "--amg-relax-up": AMG_RELAX_UP[body["relax_up"]],
            "--amg-relax-coarse": AMG_RELAX_COARSE[body["relax_coarse"]],
            "--amg-num-sweeps": body["num_sweeps"],
            "--amg-max-levels": body["max_levels"],
            "--amg-strong-threshold": body["strong_threshold"],
            "--amg-trunc-factor": body["trunc_factor"],
        }
    elif family == "ilu":
        options = {
            "--ilu-type": ILU_TYPES[body["type"]],
            "--ilu-fill-level": body["fill_level"],
            "--ilu-max-nnz-row": body["max_nnz_row"],
            "--ilu-reordering": body["reordering"],
            "--ilu-tri-solve": body["tri_solve"],
            "--ilu-lower-jacobi-iters": body["lower_jacobi_iters"],
            "--ilu-upper-jacobi-iters": body["upper_jacobi_iters"],
            "--ilu-schur-max-iter": body["schur_max_iter"],
            "--ilu-drop-threshold": body["drop_threshold"],
            "--ilu-nsh-drop-threshold": body["nsh_drop_threshold"],
        }
    elif family == "fsai":
        options = {
            "--fsai-algo-type": FSAI_ALGO_TYPES[body["algo_type"]],
            "--fsai-max-steps": body["max_steps"],
            "--fsai-max-step-size": body["max_step_size"],
            "--fsai-max-nnz-row": body["max_nnz_row"],
            "--fsai-num-levels": body["num_levels"],
            "--fsai-eig-max-iters": body["eig_max_iters"],
            "--fsai-threshold": body["threshold"],
            "--fsai-kap-tolerance": body["kap_tolerance"],
        }
    else:
        options = {}
    for name, option_value in options.items():
        command.extend((name, repr(option_value)))
    return command


def _validate_native_result(
    native: Mapping[str, Any], *, nrhs: int, n: int, nnz: int,
    rhs_per_setup: int, solution_path: Path, trusted_spd: bool,
    configuration: Mapping[str, Any], initial_guess_policy: str,
) -> None:
    expected_keys = {
        "apply_block_size",
        "backend_version",
        "hypre_commit",
        "initial_guess_policy",
        "matrix_assembly_time_sec",
        "mpi_ranks",
        "nnz",
        "nrhs",
        "openmp_probe_threads",
        "peak_rss_bytes",
        "preconditioner",
        "receipts",
        "rhs_per_setup",
        "rhs_results",
        "schema_version",
        "session_wall_time_sec",
        "setup_count",
        "setup_times_sec",
        "shape",
        "solution_file",
        "solver",
        "trusted_spd",
    }
    if set(native) != expected_keys:
        raise HypreNativeBackendError("native result has an unexpected schema")
    if (
        native["schema_version"] != HYPRE_NATIVE_RESULT_SCHEMA
        or native["backend_version"] != HYPRE_NATIVE_BACKEND_VERSION
        or native["hypre_commit"] != HYPRE_COMMIT
        or native["apply_block_size"] != 1
        or native["mpi_ranks"] != 1
        or native["openmp_probe_threads"] != 1
        or native["nrhs"] != nrhs
        or native["nnz"] != nnz
        or native["shape"] != [n, n]
        or native["rhs_per_setup"] != rhs_per_setup
        or native["solution_file"] != str(solution_path)
        or native["trusted_spd"] is not trusted_spd
        or native["solver"] != configuration["solver"]["method"]
        or native["preconditioner"]
        != configuration["preconditioner"]["family"]
        or native["initial_guess_policy"] != initial_guess_policy
        or any(
            type(native[key]) is not int
            for key in (
                "apply_block_size",
                "mpi_ranks",
                "openmp_probe_threads",
                "nrhs",
                "nnz",
                "rhs_per_setup",
            )
        )
        or type(native["shape"]) is not list
        or any(type(item) is not int for item in native["shape"])
        or any(
            type(native[key]) is not str
            for key in (
                "schema_version",
                "backend_version",
                "hypre_commit",
                "solution_file",
                "solver",
                "preconditioner",
                "initial_guess_policy",
            )
        )
    ):
        raise HypreNativeBackendError("native result identity or dimensions drifted")
    expected_setup_count = math.ceil(nrhs / rhs_per_setup)
    actual_setup_count = native["setup_count"]
    if (
        type(actual_setup_count) is not int
        or actual_setup_count < 1
        or actual_setup_count > expected_setup_count
        or not isinstance(native["setup_times_sec"], list)
        or len(native["setup_times_sec"]) != actual_setup_count
        or not isinstance(native["rhs_results"], list)
        or len(native["rhs_results"]) != nrhs
        or type(native["peak_rss_bytes"]) is not int
        or native["peak_rss_bytes"] < 0
    ):
        raise HypreNativeBackendError("native lifecycle counts or RSS are invalid")
    for key in ("matrix_assembly_time_sec", "session_wall_time_sec"):
        _finite_number(native[key], label=f"native.{key}", minimum=0.0)
    for item in native["setup_times_sec"]:
        _finite_number(item, label="native setup time", minimum=0.0)
    for index, item in enumerate(native["rhs_results"]):
        rhs_keys = {
            "hypre_return_code",
            "initial_guess_effective",
            "initial_guess_source_rhs",
            "iterations",
            "library_relative_residual",
            "native_residual_finite",
            "native_residual_norm",
            "native_rhs_norm",
            "native_true_relative_residual",
            "native_verified",
            "rhs_index",
            "setup_generation",
            "solve_time_sec",
            "status",
        }
        if (
            not isinstance(item, Mapping)
            or set(item) != rhs_keys
            or item.get("rhs_index") != index
            or type(item.get("rhs_index")) is not int
        ):
            raise HypreNativeBackendError("native RHS results are not ordered")
        if item.get("setup_generation") != index // rhs_per_setup:
            raise HypreNativeBackendError("native setup generation is invalid")
        if item.get("status") not in {
            "success",
            "nonconvergence",
            "diverged",
            "native_solver_failure",
            "not_attempted",
        }:
            raise HypreNativeBackendError("native RHS status is invalid")
        if type(item.get("native_verified")) is not bool:
            raise HypreNativeBackendError("native RHS verification receipt is invalid")
        if (
            type(item.get("native_residual_finite")) is not bool
            or type(item.get("hypre_return_code")) is not int
            or type(item.get("iterations")) is not int
            or type(item.get("initial_guess_effective")) is not str
            or (
                item.get("initial_guess_source_rhs") is not None
                and type(item.get("initial_guess_source_rhs")) is not int
            )
        ):
            raise HypreNativeBackendError("native RHS field type is invalid")
        for residual_key in (
            "library_relative_residual",
            "native_residual_norm",
            "native_rhs_norm",
            "native_true_relative_residual",
        ):
            residual_value = item.get(residual_key)
            if residual_value is not None:
                _finite_number(
                    residual_value,
                    label=f"native RHS {residual_key}",
                    minimum=0.0,
                )
        _finite_number(item.get("solve_time_sec"), label="native solve time", minimum=0.0)
    if not isinstance(native["receipts"], list) or not native["receipts"]:
        raise HypreNativeBackendError("native setter receipts are missing")
    generations: set[int] = set()
    for receipt in native["receipts"]:
        if (
            not isinstance(receipt, Mapping)
            or set(receipt)
            != {
                "assurance",
                "field",
                "global_error",
                "readback",
                "return_code",
                "setup_generation",
                "symbol",
                "value",
            }
            or type(receipt["setup_generation"]) is not int
            or receipt["return_code"] != 0
            or receipt["global_error"] != 0
            or receipt["assurance"]
            not in {
                "public_getter_readback",
                "setter_acknowledged_no_public_readback",
            }
        ):
            raise HypreNativeBackendError("native setter receipt is invalid")
        generations.add(receipt["setup_generation"])
    if generations != set(range(actual_setup_count)):
        raise HypreNativeBackendError("setter receipts do not cover every built setup")


def _atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (
        json.dumps(
            dict(value), sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        + "\n"
    ).encode("ascii")
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def run_hypre_native(
    *,
    matrix_path: Path,
    rhs_path: Path,
    output_path: Path,
    executable: Path,
    configuration: Mapping[str, Any],
    trusted_spd: bool,
    rhs_per_setup: int | str = "all",
    initial_guess_policy: str = "zero",
    rtol: float = 1.0e-8,
    atol: float = 0.0,
    timeout_sec: float | None = DEFAULT_TIMEOUT_SEC,
    process_runner: NativeProcessRunner | None = None,
    on_native_spawn: NativeSpawnCallback | None = None,
) -> dict[str, Any]:
    """Run one same-matrix, K-RHS workload through a direct HYPRE worker."""

    if type(trusted_spd) is not bool:
        raise HypreNativeBackendError("trusted_spd must be a trusted boolean")
    if initial_guess_policy not in {"zero", "previous_verified_else_zero"}:
        raise HypreNativeBackendError("unsupported initial_guess_policy")
    target_rtol = _finite_number(rtol, label="rtol", minimum=0.0)
    target_atol = _finite_number(atol, label="atol", minimum=0.0)
    if target_rtol == 0.0 and target_atol == 0.0:
        raise HypreNativeBackendError("rtol and atol cannot both be zero")
    if timeout_sec is not None:
        timeout_sec = _finite_number(
            timeout_sec, label="timeout_sec", minimum=0.001
        )
    bindings = _bind_distinct_inputs(matrix_path, rhs_path, executable)
    matrix_binding, rhs_binding, executable_binding = bindings
    output_path = _validate_output_target(output_path, protected=bindings)
    _verify_bindings(bindings, stage="decode_precheck")
    matrix = load_matrix(matrix_binding.requested_path)
    rhs = load_rhs_matrix(rhs_binding.requested_path, n=matrix.shape[0])
    _verify_bindings(bindings, stage="decode_postcheck")
    nrhs = int(rhs.shape[0])
    if rhs_per_setup == "all":
        normalized_span = nrhs
    else:
        normalized_span = _integer(
            rhs_per_setup,
            label="rhs_per_setup",
            minimum=1,
            maximum=nrhs,
        )
    normalized_configuration = normalize_configuration(
        configuration, trusted_spd=trusted_spd
    )
    environment = os.environ.copy()
    environment.update(
        {
            "OMP_NUM_THREADS": "1",
            "OMP_DYNAMIC": "FALSE",
            "OMP_THREAD_LIMIT": "1",
            "OMP_MAX_ACTIVE_LEVELS": "1",
        }
    )
    executable_binding.verify(stage="identity_precheck")
    executable_fd = os.open(
        executable_binding.requested_path,
        os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
    )
    try:
        opened = os.fstat(executable_fd)
        if (
            (opened.st_dev, opened.st_ino, opened.st_size)
            != (
                executable_binding.device,
                executable_binding.inode,
                executable_binding.size,
            )
            or _sha256_descriptor(executable_fd) != executable_binding.sha256
        ):
            raise HypreNativeBackendError(
                "native executable changed while opening its bound descriptor"
            )
        identity = _identity(executable_fd, environment)
        executable_binding.verify(stage="identity_postcheck")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=".hypre-native-", dir=output_path.parent
        ) as name:
            temporary = Path(name)
            native_input = temporary / "input.bin"
            native_result_path = temporary / "native-result.json"
            native_solution_path = temporary / "solutions.npy"
            native_phase_path = temporary / "phase.json"
            _write_native_input(native_input, matrix, rhs)
            command = _command(
                executable=Path(exec_path_for_descriptor(executable_fd)),
                native_input=native_input,
                native_result=native_result_path,
                native_solution=native_solution_path,
                native_phase=native_phase_path,
                configuration=normalized_configuration,
                rhs_per_setup=normalized_span,
                initial_guess_policy=initial_guess_policy,
                trusted_spd=trusted_spd,
                rtol=target_rtol,
                atol=target_atol,
                rhs_norm_floor=RHS_NORM_FLOOR,
            )
            launcher = process_runner or default_native_process_runner
            _verify_bindings(bindings, stage="launch_precheck")
            outcome = launcher(
                command,
                environment=environment,
                timeout_sec=timeout_sec,
                phase_path=native_phase_path,
                on_spawn=on_native_spawn,
                pass_fds=(executable_fd,),
            )
            _verify_bindings(bindings, stage="native_return_preinterpretation")
            if (
                not isinstance(outcome, NativeProcessOutcome)
                or type(outcome.pid) is not int
                or outcome.pid < 1
                or (
                    outcome.returncode is not None
                    and type(outcome.returncode) is not int
                )
                or type(outcome.termination_reason) is not str
                or not outcome.termination_reason
            ):
                raise HypreNativeBackendError(
                    "native process runner returned an invalid receipt"
                )
            process_wall = _finite_number(
                outcome.wall_time_sec,
                label="native process wall time",
                minimum=0.0,
            )
            try:
                last_phase = _read_phase_if_available(native_phase_path)
                phase_name = "none" if last_phase is None else last_phase["phase"]
            except HypreNativeBackendError:
                if outcome.returncode == 0 and outcome.termination_reason == "exited":
                    raise
                last_phase = None
                phase_name = "unreadable"
            if outcome.returncode != 0 or outcome.termination_reason != "exited":
                raise HypreNativeBackendError(
                    "native HYPRE session terminated "
                    f"({outcome.termination_reason}, code={outcome.returncode}, "
                    f"last_phase={phase_name}): {outcome.stderr_tail[-1024:]}"
                )
            if (
                last_phase is None
                or last_phase["phase"] != "complete"
                or last_phase["pid"] != outcome.pid
            ):
                raise HypreNativeBackendError(
                    "native HYPRE session exited without a matching completion receipt"
                )
            native = _read_json(
                native_result_path,
                label="native HYPRE result",
                maximum_bytes=MAX_RESULT_BYTES,
            )
            _validate_native_result(
                native,
                nrhs=nrhs,
                n=matrix.shape[0],
                nnz=matrix.nnz,
                rhs_per_setup=normalized_span,
                solution_path=native_solution_path,
                trusted_spd=trusted_spd,
                configuration=normalized_configuration,
                initial_guess_policy=initial_guess_policy,
            )
            _regular_file(native_solution_path, label="native HYPRE solutions")
            try:
                solutions = np.load(native_solution_path, allow_pickle=False)
            except (OSError, ValueError, TypeError) as exc:
                raise HypreNativeBackendError(
                    "native HYPRE solutions cannot be decoded"
                ) from exc
            solutions = np.asarray(solutions)
            if (
                solutions.dtype != np.dtype("<f8")
                or solutions.shape != (nrhs, matrix.shape[0])
            ):
                raise HypreNativeBackendError(
                    "native HYPRE solution array is invalid"
                )
            solutions = np.ascontiguousarray(solutions, dtype=np.float64)
    finally:
        os.close(executable_fd)

    verified_results: list[dict[str, Any]] = []
    for index, (rhs_vector, solution, native_rhs) in enumerate(
        zip(rhs, solutions, native["rhs_results"], strict=True)
    ):
        solution_finite = bool(np.all(np.isfinite(solution)))
        rhs_norm = stable_l2_norm(rhs_vector)
        denominator = max(rhs_norm, RHS_NORM_FLOOR)
        if solution_finite:
            residual = np.asarray(matrix @ solution - rhs_vector, dtype=np.float64)
            residual_norm = stable_l2_norm(residual)
            relative = residual_norm / denominator
            residual_finite = math.isfinite(residual_norm) and math.isfinite(relative)
        else:
            residual_norm = None
            relative = None
            residual_finite = False
        threshold = max(target_atol, target_rtol * denominator)
        verified = bool(
            solution_finite
            and residual_finite
            and residual_norm is not None
            and residual_norm <= threshold
        )
        if native_rhs["native_verified"] is not verified:
            raise HypreNativeBackendError(
                f"native/Python verification mismatch for RHS {index}; "
                "warm-start lineage is invalid"
            )
        if native_rhs["initial_guess_effective"] == "previous_verified":
            source = native_rhs["initial_guess_source_rhs"]
            if (
                type(source) is not int
                or source < 0
                or source >= index
                or not verified_results[source]["verified_converged"]
            ):
                raise HypreNativeBackendError("unverified solution entered warm-start state")
        if native_rhs["status"] == "not_attempted":
            status = "not_attempted"
        elif native_rhs["status"] == "native_solver_failure":
            status = "native_solver_failure"
        elif not solution_finite or not residual_finite:
            status = "diverged"
        elif verified:
            status = "success"
        else:
            status = "nonconvergence"
        accepted = bool(verified and status == "success")
        verified_results.append(
            {
                **dict(native_rhs),
                "status": status,
                "verified_converged": accepted,
                "residual_verified": verified,
                "verification_source": "python_original_csr_true_residual",
                "solution_finite": solution_finite,
                "true_residual_norm": residual_norm,
                "true_relative_residual": relative,
                "rhs_norm": rhs_norm,
                "target_residual_norm": threshold,
                "rhs_sha256": canonical_array_sha256(rhs_vector),
                "solution_sha256": canonical_array_sha256(solution),
            }
        )

    result = {
        "schema_version": HYPRE_NATIVE_BACKEND_SCHEMA,
        "backend_version": HYPRE_NATIVE_BACKEND_VERSION,
        "status": (
            "success"
            if all(item["verified_converged"] for item in verified_results)
            else "partial_failure"
        ),
        "coverage": sum(
            int(item["verified_converged"]) for item in verified_results
        )
        / nrhs,
        "nrhs": nrhs,
        "rhs_public_shape": [matrix.shape[0], nrhs],
        "rhs_internal_layout": "rhs-major-contiguous",
        "rhs_per_setup": normalized_span,
        "apply_block_size": 1,
        "setup_count": native["setup_count"],
        "matrix_assembly_time_sec": native["matrix_assembly_time_sec"],
        "setup_times_sec": native["setup_times_sec"],
        "setup_time_sec": float(sum(native["setup_times_sec"])),
        "solve_time_sec": float(
            sum(float(item["solve_time_sec"]) for item in verified_results)
        ),
        "session_wall_time_sec": native["session_wall_time_sec"],
        "peak_rss_bytes": native["peak_rss_bytes"],
        "peak_rss_scope": "native_process_lifetime_high_water_mark",
        "native_process": {
            "pid": outcome.pid,
            "external_wall_time_sec": process_wall,
            "termination_reason": outcome.termination_reason,
            "last_phase": last_phase,
        },
        "initial_guess_policy": initial_guess_policy,
        "rhs_results": verified_results,
        "setter_receipts": native["receipts"],
        "configuration": normalized_configuration,
        "configuration_sha256": _json_sha256(normalized_configuration),
        "shape": [matrix.shape[0], matrix.shape[1]],
        "nnz": int(matrix.nnz),
        "canonical_operator_sha256": canonical_csr_sha256(matrix),
        "rhs_batch_sha256": canonical_array_sha256(rhs),
        "matrix_input_sha256": matrix_binding.sha256,
        "rhs_input_sha256": rhs_binding.sha256,
        "native_executable_sha256": executable_binding.sha256,
        "native_identity": identity,
        "hypre_version": HYPRE_VERSION,
        "hypre_commit": HYPRE_COMMIT,
        "mpi_ranks": 1,
        "omp_threads": 1,
        "target_rtol": target_rtol,
        "target_atol": target_atol,
        "rhs_norm_floor": RHS_NORM_FLOOR,
        "max_iter": normalized_configuration["solver"]["max_iter"],
        "trusted_spd": trusted_spd,
    }
    _verify_bindings(bindings, stage="publish_precheck")
    if _validate_output_target(output_path, protected=bindings) != output_path:
        raise HypreNativeBackendError("output target changed before publication")
    _atomic_write_json(output_path, result)
    _verify_bindings(bindings, stage="publish_postcheck")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a same-matrix RHS batch through direct pinned HYPRE"
    )
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--rhs", type=Path, required=True)
    parser.add_argument("--configuration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--trusted-spd", action="store_true")
    parser.add_argument("--rhs-per-setup", default="all")
    parser.add_argument(
        "--initial-guess-policy",
        choices=("zero", "previous_verified_else_zero"),
        default="zero",
    )
    parser.add_argument("--rtol", type=float, default=1.0e-8)
    parser.add_argument("--atol", type=float, default=0.0)
    parser.add_argument("--timeout-sec", type=float, default=DEFAULT_TIMEOUT_SEC)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        _regular_file(args.configuration, label="configuration")
        configuration = _read_json(
            args.configuration,
            label="configuration",
            maximum_bytes=65536,
        )
        span: int | str
        if args.rhs_per_setup == "all":
            span = "all"
        else:
            try:
                span = int(args.rhs_per_setup)
            except ValueError as exc:
                raise HypreNativeBackendError(
                    "rhs-per-setup must be all or an integer"
                ) from exc
        result = run_hypre_native(
            matrix_path=args.matrix,
            rhs_path=args.rhs,
            output_path=args.output,
            executable=args.executable,
            configuration=configuration,
            trusted_spd=args.trusted_spd,
            rhs_per_setup=span,
            initial_guess_policy=args.initial_guess_policy,
            rtol=args.rtol,
            atol=args.atol,
            timeout_sec=args.timeout_sec,
        )
    except HypreNativeBackendError as exc:
        print(f"hypre native backend error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
