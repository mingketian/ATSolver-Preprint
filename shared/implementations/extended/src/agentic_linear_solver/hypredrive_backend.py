"""Thin, fail-closed bridge from canonical sparse inputs to libHYPREDRV.

The native helper owns only HYPRE/HypreDrive execution.  This module owns
input validation, deterministic RHS construction, independent residual
verification, and the stable JSON artifact consumed by AutoPCG.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import stat
import struct
import sys
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import scipy.io
import scipy.sparse as sp

from .metrics import stable_l2_norm
from .native_resource_guard import (
    GuardedSubprocessReceipt,
    NativeResourceGuardError,
    NativeResourceLimits,
    run_guarded_subprocess,
)
from .v3_design import canonical_array_sha256, canonical_csr_sha256
from .v3_inputs import operator_image_rhs
from .exec_descriptor import exec_path_for_descriptor


HYPREDRIVE_BACKEND_SCHEMA = "autopcg-hypredrive-result-v3"
HYPREDRIVE_NATIVE_RESULT_SCHEMA = "autopcg-hypredrive-native-result-v4"
HYPREDRIVE_BACKEND_VERSION = "autopcg-hypredrive-backend-v1"
HYPREDRIVE_VERSION = "0.2.0"
HYPREDRIVE_COMMIT = "c5e6734b510d43e27eff61ecf5c2c3a9a07ae563"
HYPRE_VERSION = "3.1.0"
HYPRE_COMMIT = "9dc9e18aed6a945a95f966e57daacfb1c269f6ec"
DEFAULT_RTOL = 1.0e-8
DEFAULT_ATOL = 0.0
DEFAULT_TIMEOUT_SEC = 3600.0
DEFAULT_MEMORY_LIMIT_BYTES = 16 * 1024**3
DEFAULT_PROCESS_LIMIT = 64
RHS_NORM_FLOOR = 1.0e-30
MAX_JSON_BYTES = 1024 * 1024
HYPREDRIVE_BUILD_RECEIPT_SCHEMA = "autopcg-hypredrive-build-receipt-v1"
HYPREDRIVE_IDENTITY_SCHEMA = "autopcg-hypredrive-native-identity-v1"
_NATIVE_INPUT_MAGIC = b"AUTOPCGHDRVIN01\x00"
_NATIVE_RESULT_KEYS = {
    "schema_version",
    "iterations",
    "setup_time_sec",
    "solve_time_sec",
    "library_setup_time_sec",
    "library_solve_time_sec",
    "solution_length",
    "solution_file",
    "peak_rss_bytes",
    "omp_threads_observed",
    "omp_max_threads_observed",
    "omp_dynamic_observed",
}
_NATIVE_FAILURE_MARKER = re.compile(
    r"AUTOPCG_FAILURE_CLASS=(contract|infrastructure|native_execution) "
    r"PHASE=([a-z0-9_]+)"
)


class HypreDriveBackendError(ValueError):
    """A backend input, native result, or verification check failed."""


def _strict_object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise HypreDriveBackendError(f"duplicate JSON key: {key}")
        value[key] = item
    return value


def _regular_file(path: Path, *, label: str) -> None:
    try:
        info = path.lstat()
    except OSError as exc:
        raise HypreDriveBackendError(f"{label} is unavailable") from exc
    if path.is_symlink() or not stat.S_ISREG(info.st_mode):
        raise HypreDriveBackendError(f"{label} must be a regular non-symlink file")


def _finite_float(value: Any, *, label: str, minimum: float = 0.0) -> float:
    if type(value) not in {int, float}:
        raise HypreDriveBackendError(f"{label} must be a number")
    result = float(value)
    if not math.isfinite(result) or result < minimum:
        raise HypreDriveBackendError(f"{label} must be finite and >= {minimum}")
    return result


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_json_bytes(value: Mapping[str, Any]) -> bytes:
    return json.dumps(
        dict(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")


def _strict_json_file(path: Path, *, label: str) -> tuple[dict[str, Any], str]:
    _regular_file(path, label=label)
    try:
        descriptor = os.open(
            path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        )
    except OSError as exc:
        raise HypreDriveBackendError(f"{label} cannot be opened safely") from exc
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode):
            raise HypreDriveBackendError(
                f"{label} must be a regular non-symlink file"
            )
        with os.fdopen(descriptor, "rb", closefd=False) as handle:
            encoded = handle.read(MAX_JSON_BYTES + 1)
    except OSError as exc:
        raise HypreDriveBackendError(f"{label} cannot be read safely") from exc
    finally:
        os.close(descriptor)
    if len(encoded) > MAX_JSON_BYTES:
        raise HypreDriveBackendError(f"{label} is oversized")
    digest = hashlib.sha256(encoded).hexdigest()
    try:
        value = json.loads(
            encoded.decode("utf-8"),
            object_pairs_hook=_strict_object_pairs,
            parse_constant=lambda token: (_ for _ in ()).throw(
                ValueError(f"non-finite JSON token {token}")
            ),
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise HypreDriveBackendError(f"{label} is not strict UTF-8 JSON") from exc
    if not isinstance(value, dict):
        raise HypreDriveBackendError(f"{label} must be a JSON object")
    return value, digest


def _tool_identity(path: Path) -> dict[str, str]:
    resolved = path.resolve(strict=True)
    _regular_file(resolved, label="receipt tool")
    try:
        completed = subprocess.run(
            [str(resolved), "--version"],
            check=False,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=30.0,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise HypreDriveBackendError("cannot query receipt tool identity") from exc
    if completed.returncode != 0 or len(completed.stdout) > MAX_JSON_BYTES:
        raise HypreDriveBackendError("receipt tool identity query failed")
    return {
        "resolved_path": str(resolved),
        "sha256": _sha256(resolved),
        "version_output_sha256": hashlib.sha256(completed.stdout).hexdigest(),
    }


def _compiler_wrapper_identity(path: Path) -> dict[str, Any]:
    identity: dict[str, Any] = dict(_tool_identity(path))
    resolved = path.resolve(strict=True)
    try:
        completed = subprocess.run(
            [str(resolved), "-show"],
            check=False,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=30.0,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise HypreDriveBackendError(
            "cannot inspect build compiler wrapper"
        ) from exc
    if completed.returncode != 0 or len(completed.stdout) > 1024 * 1024:
        raise HypreDriveBackendError("cannot inspect build compiler wrapper")
    try:
        fields = shlex.split(completed.stdout.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise HypreDriveBackendError(
            "build compiler wrapper command is invalid"
        ) from exc
    compiler_path = shutil.which(fields[0]) if fields else None
    if compiler_path is None:
        raise HypreDriveBackendError(
            "build compiler wrapper names an unavailable compiler"
        )
    identity["show_output_sha256"] = hashlib.sha256(completed.stdout).hexdigest()
    identity["underlying_compiler"] = _tool_identity(Path(compiler_path))
    return identity


def _runtime_linkage(executable: Path) -> list[dict[str, str]]:
    try:
        completed = subprocess.run(
            (["otool", "-L"] if sys.platform == "darwin" else ["ldd"]) + [str(executable.resolve(strict=True))],
            check=False,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=30.0,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise HypreDriveBackendError("cannot inspect native runtime linkage") from exc
    if completed.returncode != 0 or len(completed.stdout) > MAX_JSON_BYTES:
        raise HypreDriveBackendError("native runtime linkage query failed")
    rows: list[dict[str, str]] = []
    for line in completed.stdout.splitlines():
        fields = line.strip().split()
        if not fields:
            continue
        if len(fields) == 1 and fields[0].endswith(":"):
            # otool -L echoes the inspected binary on its first line.
            continue
        if "=>" in fields:
            marker = fields.index("=>")
            if marker + 1 >= len(fields) or fields[marker + 1] == "not":
                raise HypreDriveBackendError("native runtime dependency is unresolved")
            soname = fields[0]
            candidate = fields[marker + 1]
        elif fields[0].startswith("/"):
            candidate = fields[0]
            soname = Path(candidate).name
        else:
            continue
        if sys.platform == "darwin" and not Path(candidate).exists():
            # macOS keeps the system libraries in the dyld shared cache, where
            # they have no on-disk file to open or hash.  The marker below is
            # emitted identically by the receipt writer and by every re-check,
            # so the remaining dependencies still compare by digest.
            rows.append(
                {
                    "soname": soname,
                    "resolved_path": candidate,
                    "sha256": "dyld-shared-cache-not-hashable",
                }
            )
            continue
        path = Path(candidate).resolve(strict=True)
        _regular_file(path, label=f"runtime dependency {soname}")
        rows.append(
            {"soname": soname, "resolved_path": str(path), "sha256": _sha256(path)}
        )
    if not rows:
        raise HypreDriveBackendError("native runtime dependency closure is empty")
    return sorted(rows, key=lambda item: (item["soname"], item["resolved_path"]))


def _verify_file_row(value: Any, *, label: str) -> Path:
    if not isinstance(value, dict) or set(value) != {"resolved_path", "sha256"}:
        raise HypreDriveBackendError(f"build receipt {label} row is invalid")
    if type(value["resolved_path"]) is not str or type(value["sha256"]) is not str:
        raise HypreDriveBackendError(f"build receipt {label} row is invalid")
    path = Path(value["resolved_path"])
    _regular_file(path, label=f"build receipt {label}")
    if str(path.resolve(strict=True)) != value["resolved_path"] or _sha256(path) != value["sha256"]:
        raise HypreDriveBackendError(f"build receipt {label} bytes drifted")
    return path


def _probe_identity(executable: Path) -> dict[str, Any]:
    descriptor = os.open(executable, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        completed = subprocess.run(
            [exec_path_for_descriptor(descriptor), "--identity-json"],
            check=False,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=30.0,
            pass_fds=(descriptor,),
            env={
                **os.environ,
                "OMP_NUM_THREADS": "1",
                "OMP_DYNAMIC": "FALSE",
                "OMP_THREAD_LIMIT": "1",
                "OMP_MAX_ACTIVE_LEVELS": "1",
            },
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise HypreDriveBackendError("native identity probe failed") from exc
    finally:
        os.close(descriptor)
    if completed.returncode != 0 or len(completed.stdout) > 16384:
        raise HypreDriveBackendError("native identity probe returned an invalid result")
    try:
        value = json.loads(
            completed.stdout,
            object_pairs_hook=_strict_object_pairs,
            parse_constant=lambda token: (_ for _ in ()).throw(ValueError(token)),
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise HypreDriveBackendError("native identity is not strict JSON") from exc
    expected_keys = {
        "schema_version",
        "backend_version",
        "hypredrive_commit",
        "hypredrive_version",
        "hypre_commit",
        "hypre_version",
        "patch_sha256",
        "recipe_sha256",
        "input_schema",
        "native_result_schema",
    }
    if (
        not isinstance(value, dict)
        or set(value) != expected_keys
        or value.get("schema_version") != HYPREDRIVE_IDENTITY_SCHEMA
        or value.get("backend_version") != HYPREDRIVE_BACKEND_VERSION
        or value.get("hypredrive_commit") != HYPREDRIVE_COMMIT
        or value.get("hypredrive_version") != [0, 2, 0]
        or value.get("hypre_commit") != HYPRE_COMMIT
        or value.get("hypre_version") != [3, 1, 0]
        or value.get("input_schema") != "AUTOPCGHDRVIN01"
        or value.get("native_result_schema") != HYPREDRIVE_NATIVE_RESULT_SCHEMA
    ):
        raise HypreDriveBackendError("native identity does not match the pinned bridge")
    return value


def _verify_build_receipt(
    receipt_path: Path, *, executable: Path
) -> tuple[dict[str, Any], dict[str, Any], str, str]:
    receipt, receipt_file_sha256 = _strict_json_file(
        receipt_path, label="HypreDrive build receipt"
    )
    expected_keys = {
        "schema_version",
        "recipe",
        "recipe_sha256",
        "executable",
        "build_artifact",
        "static_archives",
        "public_headers",
        "patched_sources",
        "cmake_build_metadata",
        "runtime_linkage",
        "embedded_identity",
        "fresh_build",
        "installed_matches_build_artifact",
        "receipt_sha256",
    }
    if set(receipt) != expected_keys or receipt.get("schema_version") != HYPREDRIVE_BUILD_RECEIPT_SCHEMA:
        raise HypreDriveBackendError("HypreDrive build receipt schema drifted")
    unsigned = {key: value for key, value in receipt.items() if key != "receipt_sha256"}
    if hashlib.sha256(_canonical_json_bytes(unsigned)).hexdigest() != receipt["receipt_sha256"]:
        raise HypreDriveBackendError("HypreDrive build receipt self-hash drifted")
    recipe = receipt["recipe"]
    if not isinstance(recipe, dict) or hashlib.sha256(_canonical_json_bytes(recipe)).hexdigest() != receipt["recipe_sha256"]:
        raise HypreDriveBackendError("HypreDrive build recipe hash drifted")
    if (
        recipe.get("schema_version") != "autopcg-hypredrive-build-recipe-v1"
        or recipe.get("source_pins")
        != {
            "hypredrive": {"version": [0, 2, 0], "commit": HYPREDRIVE_COMMIT},
            "hypre": {"version": [3, 1, 0], "commit": HYPRE_COMMIT},
        }
    ):
        raise HypreDriveBackendError("HypreDrive build source pins drifted")
    executable_row_path = _verify_file_row(receipt["executable"], label="executable")
    if executable_row_path != executable.resolve(strict=True) or receipt["executable"]["sha256"] != _sha256(executable):
        raise HypreDriveBackendError("native executable does not match its build receipt")
    build_artifact = _verify_file_row(receipt["build_artifact"], label="build artifact")
    if _sha256(build_artifact) != _sha256(executable):
        raise HypreDriveBackendError("installed executable differs from the build artifact")
    if receipt["fresh_build"] is not True or receipt["installed_matches_build_artifact"] is not True:
        raise HypreDriveBackendError("build receipt does not attest a fresh identical install")
    for group_name, names in (
        ("static_archives", ("hypre", "hypredrive")),
        ("public_headers", ("hypre", "hypredrive")),
    ):
        group = receipt[group_name]
        if not isinstance(group, dict) or set(group) != set(names):
            raise HypreDriveBackendError(f"build receipt {group_name} schema drifted")
        for name in names:
            _verify_file_row(group[name], label=f"{group_name}.{name}")
    for map_name in ("patched_sources", "cmake_build_metadata"):
        file_map = receipt[map_name]
        if not isinstance(file_map, dict) or not file_map:
            raise HypreDriveBackendError(f"build receipt {map_name} is empty")
        for encoded_path, digest in file_map.items():
            path = Path(encoded_path)
            _regular_file(path, label=f"build receipt {map_name}")
            if str(path.resolve(strict=True)) != encoded_path or _sha256(path) != digest:
                raise HypreDriveBackendError(f"build receipt {map_name} bytes drifted")
    if sorted(receipt["patched_sources"].values()) != sorted(
        (
            "7a6a8fb0d307c378168bbc9d4e5cdc0062876064303df26ac4acd1b7bdce24e3",
            "84dcce61b8f0a033f0c077b81c21236c8e32b5f0a9fb5655b7425483f468c920",
        )
    ):
        raise HypreDriveBackendError(
            "build receipt patched sources are not the deterministic pin-plus-patch result"
        )
    fresh_root = build_artifact.parent.parent.parent
    expected_metadata_paths = {
        fresh_root / "build/hypre/CMakeCache.txt",
        fresh_root / "build/hypre/CMakeFiles/HYPRE.dir/flags.make",
        fresh_root / "build/hypre/CMakeFiles/HYPRE.dir/link.txt",
        fresh_root / "build/hypredrive/CMakeCache.txt",
        fresh_root / "build/hypredrive/CMakeFiles/HYPREDRV.dir/flags.make",
        fresh_root / "build/hypredrive/CMakeFiles/HYPREDRV.dir/link.txt",
        fresh_root / "build/hypredrive/CMakeFiles/hypredrive-cli.dir/flags.make",
        fresh_root / "build/hypredrive/CMakeFiles/hypredrive-cli.dir/link.txt",
        fresh_root / "build/wrapper/CMakeCache.txt",
        fresh_root
        / "build/wrapper/CMakeFiles/autopcg-hypredrive-solver.dir/flags.make",
        fresh_root
        / "build/wrapper/CMakeFiles/autopcg-hypredrive-solver.dir/link.txt",
    }
    if set(receipt["cmake_build_metadata"]) != {
        str(path.resolve(strict=True)) for path in expected_metadata_paths
    }:
        raise HypreDriveBackendError("build receipt CMake/flag closure drifted")
    code_root = Path(__file__).resolve().parents[2]
    expected_source_paths = (
        code_root / "native/hypredrive_solver/main.cpp",
        code_root / "native/hypredrive_solver/CMakeLists.txt",
        code_root / "scripts/run_hypredrive_solver.py",
        code_root / "scripts/run_hypre_solver.py",
        code_root / "src/agentic_linear_solver/hypredrive_backend.py",
        code_root / "src/agentic_linear_solver/hypre_runner.py",
        code_root / "src/agentic_linear_solver/metrics.py",
        code_root / "src/agentic_linear_solver/native_resource_guard.py",
        code_root / "src/agentic_linear_solver/v3_design.py",
        code_root / "src/agentic_linear_solver/v3_inputs.py",
        code_root / "scripts/write_hypredrive_build_receipt.py",
    )
    expected_sources = {
        str(path.resolve(strict=True)): _sha256(path) for path in expected_source_paths
    }
    if recipe.get("source_closure") != expected_sources:
        raise HypreDriveBackendError("build receipt source closure drifted")
    patch_path = code_root / "native/hypredrive_solver/patches/hypredrive-v0.2.0-autopcg.patch"
    build_script_path = code_root / "scripts/build_hypredrive_backend.sh"
    if recipe.get("patch") != {
        "resolved_path": str(patch_path.resolve(strict=True)),
        "sha256": _sha256(patch_path),
        "applies_to_hypredrive_commit": HYPREDRIVE_COMMIT,
    } or recipe.get("build_script") != {
        "resolved_path": str(build_script_path.resolve(strict=True)),
        "sha256": _sha256(build_script_path),
    }:
        raise HypreDriveBackendError("build receipt patch/script closure drifted")
    toolchain = recipe.get("toolchain")
    if not isinstance(toolchain, dict) or set(toolchain) != {"cmake", "mpicc", "mpicxx"}:
        raise HypreDriveBackendError("build receipt toolchain schema drifted")
    for name, row in toolchain.items():
        expected_row = (
            _tool_identity(Path(row.get("resolved_path", "")))
            if name == "cmake" and isinstance(row, dict)
            else _compiler_wrapper_identity(Path(row.get("resolved_path", "")))
            if isinstance(row, dict)
            else None
        )
        if (
            not isinstance(row, dict)
            or row != expected_row
        ):
            raise HypreDriveBackendError("build receipt toolchain bytes drifted")
    expected_configuration = {
        "build_type": "Release",
        "build_shared_libs": False,
        "precision": "real-double",
        "mpi": True,
        "mpi_ranks": 1,
        "openmp": True,
        "bigint": False,
        "mixedint": False,
        "complex": False,
        "memory_location": "host",
        "gpu_backends": [],
        "hypredrive_eigspec": False,
        "hypredrive_testing": False,
        "hypredrive_hwloc": False,
        "hypredrive_caliper": False,
        "hypredrive_compression": False,
    }
    if recipe.get("compile_configuration") != expected_configuration:
        raise HypreDriveBackendError("build receipt compile configuration drifted")
    if receipt["runtime_linkage"] != _runtime_linkage(executable):
        raise HypreDriveBackendError("native runtime linkage drifted")
    identity = _probe_identity(executable)
    if identity != receipt["embedded_identity"] or identity["recipe_sha256"] != receipt["recipe_sha256"] or identity["patch_sha256"] != recipe["patch"]["sha256"]:
        raise HypreDriveBackendError("native embedded identity drifted")
    return (
        receipt,
        identity,
        receipt_file_sha256,
        str(receipt["executable"]["sha256"]),
    )


def _assert_input_hashes(
    paths: Mapping[str, Path], expected: Mapping[str, str]
) -> None:
    for label, path in paths.items():
        _regular_file(path, label=label)
        if _sha256(path) != expected[label]:
            raise HypreDriveBackendError(f"{label} changed during execution")


def canonicalize_matrix(matrix: sp.spmatrix) -> sp.csr_matrix:
    if not sp.issparse(matrix):
        raise HypreDriveBackendError("matrix must be sparse")
    if np.iscomplexobj(matrix.data):
        raise HypreDriveBackendError("matrix must be real; complex data is unsupported")
    csr = matrix.tocsr(copy=True)
    if csr.ndim != 2 or csr.shape[0] != csr.shape[1] or csr.shape[0] < 1:
        raise HypreDriveBackendError("matrix must be nonempty and square")
    if csr.shape[0] > np.iinfo(np.int32).max:
        raise HypreDriveBackendError("matrix exceeds the v1 HYPRE row limit")
    if not np.issubdtype(csr.data.dtype, np.number):
        raise HypreDriveBackendError("matrix data must be real numeric values")
    if (
        csr.indptr.shape != (csr.shape[0] + 1,)
        or csr.indices.ndim != 1
        or csr.data.ndim != 1
        or csr.indices.size != csr.data.size
        or csr.indptr[0] != 0
        or csr.indptr[-1] != csr.data.size
        or np.any(csr.indptr[1:] < csr.indptr[:-1])
        or np.any(csr.indices < 0)
        or np.any(csr.indices >= csr.shape[1])
    ):
        raise HypreDriveBackendError("matrix CSR structure is invalid")
    csr = csr.astype(np.float64, copy=False)
    csr.sum_duplicates()
    csr.eliminate_zeros()
    csr.sort_indices()
    if csr.nnz < 1 or not np.all(np.isfinite(csr.data)):
        raise HypreDriveBackendError("matrix must have finite nonzero entries")
    return csr


def load_matrix(path: Path) -> sp.csr_matrix:
    """Load Matrix Market or the repository's canonical CSR NPZ format."""

    _regular_file(path, label="matrix input")
    suffix = path.suffix.lower()
    try:
        if suffix == ".mtx":
            matrix = scipy.io.mmread(path, spmatrix=True)
            if not sp.issparse(matrix):
                matrix = sp.coo_matrix(matrix)
            return canonicalize_matrix(matrix)
        if suffix == ".npz":
            with np.load(path, allow_pickle=False) as arrays:
                if set(arrays.files) != {"data", "indices", "indptr", "shape"}:
                    raise HypreDriveBackendError(
                        "CSR NPZ must contain exactly data, indices, indptr, shape"
                    )
                shape_values = np.asarray(arrays["shape"])
                if shape_values.shape != (2,) or not np.issubdtype(
                    shape_values.dtype, np.integer
                ):
                    raise HypreDriveBackendError("CSR NPZ shape is invalid")
                shape = tuple(int(value) for value in shape_values)
                data_value = np.asarray(arrays["data"])
                indices_value = np.asarray(arrays["indices"])
                indptr_value = np.asarray(arrays["indptr"])
                if (
                    data_value.ndim != 1
                    or np.iscomplexobj(data_value)
                    or not np.issubdtype(data_value.dtype, np.number)
                ):
                    raise HypreDriveBackendError(
                        "CSR NPZ data must be a one-dimensional real numeric array"
                    )
                if (
                    indices_value.ndim != 1
                    or not np.issubdtype(indices_value.dtype, np.integer)
                    or indptr_value.ndim != 1
                    or not np.issubdtype(indptr_value.dtype, np.integer)
                ):
                    raise HypreDriveBackendError(
                        "CSR NPZ indices and indptr must be one-dimensional integer arrays"
                    )
                rows, columns = shape
                if (
                    rows < 1
                    or rows != columns
                    or rows > np.iinfo(np.int32).max
                    or indices_value.size != data_value.size
                    or indptr_value.shape != (rows + 1,)
                    or indptr_value[0] != 0
                    or indptr_value[-1] != data_value.size
                    or np.any(indptr_value[1:] < indptr_value[:-1])
                    or np.any(indptr_value < 0)
                    or np.any(indptr_value > data_value.size)
                    or np.any(indices_value < 0)
                    or np.any(indices_value >= columns)
                ):
                    raise HypreDriveBackendError("CSR NPZ structure is invalid")
                data = np.asarray(data_value, dtype=np.float64)
                indices = np.asarray(indices_value, dtype=np.int64)
                indptr = np.asarray(indptr_value, dtype=np.int64)
            return canonicalize_matrix(
                sp.csr_matrix((data, indices, indptr), shape=shape)
            )
    except HypreDriveBackendError:
        raise
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise HypreDriveBackendError("matrix input cannot be decoded") from exc
    raise HypreDriveBackendError("matrix input must use .npz or .mtx")


def load_vector(path: Path, *, expected_length: int, label: str) -> np.ndarray:
    _regular_file(path, label=label)
    try:
        if path.suffix.lower() == ".npy":
            value = np.load(path, allow_pickle=False)
        elif path.suffix.lower() == ".mtx":
            value = scipy.io.mmread(path, spmatrix=True)
        else:
            value = np.loadtxt(path, dtype=np.float64)
    except (OSError, ValueError, TypeError) as exc:
        raise HypreDriveBackendError(f"{label} cannot be decoded") from exc
    if sp.issparse(value):
        value = value.toarray()
    raw = np.asarray(value)
    if np.iscomplexobj(raw) or not np.issubdtype(raw.dtype, np.number):
        raise HypreDriveBackendError(f"{label} must contain real numeric values")
    array = np.asarray(raw, dtype=np.float64).reshape(-1)
    if array.shape != (expected_length,) or not np.all(np.isfinite(array)):
        raise HypreDriveBackendError(
            f"{label} must contain {expected_length} finite real values"
        )
    return np.ascontiguousarray(array, dtype=np.float64)


def load_native_solution(
    path: Path, *, expected_length: int
) -> tuple[np.ndarray, dict[str, Any]]:
    """Read the native solution, tolerating a numerically diverged answer.

    `load_vector` stays strict because a non-finite *input* is a broken input.
    A non-finite *solution*, by contrast, is what a diverging solver legitimately
    produces, and the campaign needs it recorded with its iteration count and
    timings rather than raised as if the pipeline had failed.  Everything that
    would indicate a broken bridge -- an undecodable file, a complex or
    non-numeric dtype, the wrong length -- still fails closed.
    """

    _regular_file(path, label="native solution")
    try:
        value = np.load(path, allow_pickle=False)
    except (OSError, ValueError, TypeError) as exc:
        raise HypreDriveBackendError("native solution cannot be decoded") from exc
    raw = np.asarray(value)
    if np.iscomplexobj(raw) or not np.issubdtype(raw.dtype, np.number):
        raise HypreDriveBackendError(
            "native solution must contain real numeric values"
        )
    array = np.ascontiguousarray(
        np.asarray(raw, dtype=np.float64).reshape(-1), dtype=np.float64
    )
    if array.shape != (expected_length,):
        raise HypreDriveBackendError(
            f"native solution must contain {expected_length} values"
        )
    finite_mask = np.isfinite(array)
    finite_count = int(finite_mask.sum())
    diagnostics = {
        "solution_finite": bool(finite_count == expected_length),
        "solution_finite_count": finite_count,
        "solution_nan_count": int(np.isnan(array).sum()),
        "solution_inf_count": int(np.isinf(array).sum()),
        "solution_max_abs_finite": (
            float(np.max(np.abs(array[finite_mask]))) if finite_count else None
        ),
    }
    return array, diagnostics


def _read_yaml(path: Path, *, expected_sha256: str | None = None) -> str:
    """Read one exact, hash-bound YAML byte stream through a stable fd."""

    _regular_file(path, label="HypreDrive YAML")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise HypreDriveBackendError("HypreDrive YAML cannot be opened safely") from exc
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode):
            raise HypreDriveBackendError(
                "HypreDrive YAML must be a regular non-symlink file"
            )
        with os.fdopen(descriptor, "rb", closefd=False) as handle:
            raw = handle.read(MAX_JSON_BYTES + 1)
    except OSError as exc:
        raise HypreDriveBackendError("HypreDrive YAML cannot be read safely") from exc
    finally:
        os.close(descriptor)
    if len(raw) > MAX_JSON_BYTES:
        raise HypreDriveBackendError("HypreDrive YAML is oversized")
    if expected_sha256 is not None and hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise HypreDriveBackendError("HypreDrive YAML changed before trusted decoding")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HypreDriveBackendError("HypreDrive YAML must be UTF-8") from exc
    if not text.strip() or "\x00" in text:
        raise HypreDriveBackendError("HypreDrive YAML must be nonempty without NUL")
    # HypreDrive resolves `include:` relative to the YAML file after this layer
    # has read it.  A v1 artifact binds exactly one YAML byte stream, so allowing
    # an unbound external include would make both provenance and the MGR/dofmap
    # gate incomplete.  This deliberately conservative token check can reject a
    # harmless comment; callers should pass one fully expanded YAML document.
    external_tokens = ("include", "filename", "basename", "dirname", "output_prefix")
    if any(token in text.lower() for token in external_tokens):
        raise HypreDriveBackendError(
            "HypreDrive YAML external file references are unsupported; "
            "provide one expanded self-contained file"
        )
    return text


def _write_private_yaml_snapshot(path: Path, text: str, *, expected_sha256: str) -> None:
    """Freeze the audited YAML bytes in the private execution directory."""

    payload = text.encode("utf-8")
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise HypreDriveBackendError(
            "audited HypreDrive YAML bytes do not match the bound input"
        )
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags, 0o400)
        try:
            view = memoryview(payload)
            while view:
                written = os.write(descriptor, view)
                if written <= 0:
                    raise OSError("short YAML snapshot write")
                view = view[written:]
            os.fsync(descriptor)
            info = os.fstat(descriptor)
            if not stat.S_ISREG(info.st_mode) or info.st_size != len(payload):
                raise OSError("YAML snapshot identity drifted")
        finally:
            os.close(descriptor)
    except OSError as exc:
        raise HypreDriveBackendError(
            "cannot freeze the audited HypreDrive YAML snapshot"
        ) from exc


def _yaml_uses_mgr(text: str) -> bool:
    # This is a conservative gate, not a YAML parser.  False positives only
    # require the caller to provide the metadata MGR needs.
    return any(
        re.search(r"(^|[^a-z0-9_])mgr([^a-z0-9_]|$)", line.split("#", 1)[0].lower())
        for line in text.splitlines()
    )


def _reject_inert_hypredrive_fields(text: str) -> None:
    """Reject accepted YAML fields that HypreDrive v0.2.0 does not apply.

    The pinned reader accepts the two Schur controls inside an AMG ILU smoother,
    but HYPRE exposes no corresponding BoomerAMG setter.  They are effective for
    a standalone ILU preconditioner, so this small indentation-aware scan only
    rejects the exact inert nested path.  Ambiguous flow/anchor syntax that
    mentions either key is rejected rather than allowed to evade the check.
    """

    targets = {"schur_max_iter", "nsh_droptol"}
    uncommented = "\n".join(line.split("#", 1)[0] for line in text.splitlines())
    target_is_present = any(
        re.search(rf"\b{re.escape(key)}\s*:", uncommented) for key in targets
    )
    if target_is_present and (
        re.search(r"(^|\s)[&*][A-Za-z0-9_-]+", uncommented)
        or re.search(r"(^|\s)<<\s*:", uncommented)
    ):
        raise HypreDriveBackendError(
            "YAML anchors, aliases, and merge keys are unsupported when Schur "
            "controls are present; use expanded block mappings so inert paths "
            "can be rejected"
        )
    stack: list[tuple[int, str]] = []
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        match = re.match(r"^( *)([A-Za-z_][A-Za-z0-9_]*):(?:\s*(.*))?$", line)
        mentioned = {
            key for key in targets if re.search(rf"\b{re.escape(key)}\s*:", line)
        }
        if match is None:
            if mentioned:
                raise HypreDriveBackendError(
                    "ambiguous YAML syntax mentions a field whose effectiveness "
                    "must be checked; use expanded block mappings"
                )
            continue
        indent = len(match.group(1))
        key = match.group(2)
        if mentioned and key not in mentioned:
            raise HypreDriveBackendError(
                "ambiguous YAML flow syntax mentions a field whose effectiveness "
                "must be checked; use expanded block mappings"
            )
        while stack and stack[-1][0] >= indent:
            stack.pop()
        path = tuple(item[1] for item in stack) + (key,)
        if key in targets and path[-5:] == (
            "preconditioner",
            "amg",
            "smoother",
            "ilu",
            key,
        ):
            raise HypreDriveBackendError(
                "HypreDrive v0.2.0 accepts but does not apply "
                f"{'.'.join(path)}; this bridge rejects inert parameters"
            )
        stack.append((indent, key))


def _write_native_input(
    path: Path,
    *,
    matrix: sp.csr_matrix,
    rhs: np.ndarray,
    dofmap: np.ndarray | None,
) -> None:
    with path.open("wb") as handle:
        handle.write(
            struct.pack(
                "<16sQQB7x",
                _NATIVE_INPUT_MAGIC,
                matrix.shape[0],
                matrix.nnz,
                int(dofmap is not None),
            )
        )
        handle.write(np.asarray(matrix.indptr, dtype="<i8").tobytes(order="C"))
        handle.write(np.asarray(matrix.indices, dtype="<i8").tobytes(order="C"))
        handle.write(np.asarray(matrix.data, dtype="<f8").tobytes(order="C"))
        handle.write(np.asarray(rhs, dtype="<f8").tobytes(order="C"))
        if dofmap is not None:
            handle.write(np.asarray(dofmap, dtype="<i4").tobytes(order="C"))
        handle.flush()
        os.fsync(handle.fileno())


def _parse_native_result(path: Path, *, expected_solution: Path) -> dict[str, Any]:
    _regular_file(path, label="native result")
    if path.stat().st_size > MAX_JSON_BYTES:
        raise HypreDriveBackendError("native result is oversized")
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_strict_object_pairs,
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HypreDriveBackendError("native result is not valid UTF-8 JSON") from exc
    if not isinstance(value, dict) or set(value) != _NATIVE_RESULT_KEYS:
        raise HypreDriveBackendError("native result has an unexpected schema")
    if value["schema_version"] != HYPREDRIVE_NATIVE_RESULT_SCHEMA:
        raise HypreDriveBackendError("native result schema version is unsupported")
    if type(value["iterations"]) is not int or value["iterations"] < 0:
        raise HypreDriveBackendError("native iteration count is invalid")
    if type(value["solution_length"]) is not int or value["solution_length"] < 1:
        raise HypreDriveBackendError("native solution length is invalid")
    if type(value["peak_rss_bytes"]) is not int or value["peak_rss_bytes"] <= 0:
        raise HypreDriveBackendError("native peak RSS is invalid")
    for key in ("omp_threads_observed", "omp_max_threads_observed"):
        if type(value[key]) is not int or not 1 <= value[key] <= 1024:
            raise HypreDriveBackendError(f"native {key} is invalid")
    if type(value["omp_dynamic_observed"]) is not bool:
        raise HypreDriveBackendError("native omp_dynamic_observed is invalid")
    for key in (
        "setup_time_sec",
        "solve_time_sec",
        "library_setup_time_sec",
        "library_solve_time_sec",
    ):
        _finite_float(value[key], label=key)
    if value["solution_file"] != str(expected_solution):
        raise HypreDriveBackendError("native result points to an unexpected solution")
    return value


def _atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (
        json.dumps(
            dict(value),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
        + "\n"
    ).encode("ascii")
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=path.parent
    )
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


def _validated_output_path(path: Path, *, protected: Sequence[Path]) -> Path:
    if path.is_symlink():
        raise HypreDriveBackendError("output must not be a symlink")
    resolved = path.resolve()
    if resolved.exists():
        info = resolved.lstat()
        if not stat.S_ISREG(info.st_mode):
            raise HypreDriveBackendError("existing output must be a regular file")
    for protected_path in protected:
        protected_resolved = protected_path.resolve(strict=True)
        aliases_input = resolved == protected_resolved
        if resolved.exists() and not aliases_input:
            try:
                aliases_input = os.path.samefile(resolved, protected_resolved)
            except OSError as exc:
                raise HypreDriveBackendError(
                    "output/input alias check failed"
                ) from exc
        if aliases_input:
            raise HypreDriveBackendError("output must be disjoint from every input")
    return resolved


def run_hypredrive(
    *,
    matrix_path: Path,
    yaml_path: Path,
    output_path: Path,
    executable: Path,
    rhs_path: Path | None = None,
    dofmap_path: Path | None = None,
    rhs_seed: int = 0,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
    timeout_sec: float | None = DEFAULT_TIMEOUT_SEC,
    omp_threads: int | None = None,
    build_receipt_path: Path | None = None,
    development_unverified: bool = False,
    memory_limit_bytes: int = DEFAULT_MEMORY_LIMIT_BYTES,
    process_limit: int = DEFAULT_PROCESS_LIMIT,
    formal_resources: bool = False,
    cgroup_parent: Path | None = None,
    pre_exec_launcher: Path | None = None,
    expected_pre_exec_launcher_sha256: str | None = None,
) -> dict[str, Any]:
    """Run the native libHYPREDRV bridge and independently verify its output."""

    if type(rhs_seed) is not int or rhs_seed < 0:
        raise HypreDriveBackendError("rhs_seed must be a nonnegative integer")
    target_rtol = _finite_float(rtol, label="rtol")
    target_atol = _finite_float(atol, label="atol")
    if target_rtol == 0.0 and target_atol == 0.0:
        raise HypreDriveBackendError("rtol and atol cannot both be zero")
    if type(development_unverified) is not bool:
        raise HypreDriveBackendError("development_unverified must be boolean")
    if type(formal_resources) is not bool:
        raise HypreDriveBackendError("formal_resources must be boolean")
    if timeout_sec is None:
        raise HypreDriveBackendError(
            "a finite timeout_sec is required so the complete native process tree "
            "has a trusted wall-time contract"
        )
    timeout_sec = _finite_float(timeout_sec, label="timeout_sec", minimum=0.001)
    if type(memory_limit_bytes) is not int or memory_limit_bytes < 1:
        raise HypreDriveBackendError("memory_limit_bytes must be a positive integer")
    if type(process_limit) is not int or not 1 <= process_limit <= 4096:
        raise HypreDriveBackendError("process_limit must be an integer in [1, 4096]")
    if omp_threads is not None and (
        type(omp_threads) is not int or omp_threads < 1 or omp_threads > 1024
    ):
        raise HypreDriveBackendError(
            "omp_threads must be an integer in [1, 1024] or None"
        )
    _regular_file(executable, label="native HypreDrive executable")
    if not os.access(executable, os.X_OK):
        raise HypreDriveBackendError("native HypreDrive executable is not executable")

    resolved_receipt = (
        Path(f"{executable}.receipt.json")
        if build_receipt_path is None
        else build_receipt_path
    )
    build_receipt: dict[str, Any] | None = None
    native_identity: dict[str, Any] | None = None
    verified_receipt_file_sha256: str | None = None
    verified_executable_sha256: str | None = None
    if resolved_receipt.exists():
        (
            build_receipt,
            native_identity,
            verified_receipt_file_sha256,
            verified_executable_sha256,
        ) = _verify_build_receipt(resolved_receipt, executable=executable)
    elif not development_unverified:
        raise HypreDriveBackendError(
            "production HypreDrive execution requires its verified sibling build "
            "receipt (or an explicit build_receipt_path)"
        )
    if formal_resources and build_receipt is None:
        raise HypreDriveBackendError(
            "formal resource evidence requires a verified native build"
        )
    if formal_resources and (
        cgroup_parent is None
        or pre_exec_launcher is None
        or expected_pre_exec_launcher_sha256 is None
    ):
        raise HypreDriveBackendError(
            "formal resources require a delegated cgroup and a hash-bound "
            "pre-exec launcher"
        )

    bound_inputs = {
        "matrix input": matrix_path,
        "HypreDrive YAML": yaml_path,
        "native HypreDrive executable": executable,
    }
    if build_receipt is not None:
        bound_inputs["HypreDrive build receipt"] = resolved_receipt
    if rhs_path is not None:
        bound_inputs["RHS input"] = rhs_path
    if dofmap_path is not None:
        bound_inputs["dofmap input"] = dofmap_path
    if pre_exec_launcher is not None:
        bound_inputs["pre-exec resource launcher"] = pre_exec_launcher
    for label, path in bound_inputs.items():
        _regular_file(path, label=label)
    input_hashes = {label: _sha256(path) for label, path in bound_inputs.items()}
    if build_receipt is not None and (
        input_hashes["HypreDrive build receipt"]
        != verified_receipt_file_sha256
        or input_hashes["native HypreDrive executable"]
        != verified_executable_sha256
    ):
        raise HypreDriveBackendError(
            "native executable or build receipt changed after verified binding"
        )

    matrix = load_matrix(matrix_path)
    yaml_text = _read_yaml(
        yaml_path, expected_sha256=input_hashes["HypreDrive YAML"]
    )
    _reject_inert_hypredrive_fields(yaml_text)
    if rhs_path is None:
        rhs, _ = operator_image_rhs(matrix, seed=rhs_seed)
        rhs_source = "operator_image"
    else:
        rhs = load_vector(rhs_path, expected_length=matrix.shape[0], label="RHS")
        rhs_source = "file"
    rhs = np.ascontiguousarray(rhs, dtype=np.float64)
    rhs_norm = stable_l2_norm(rhs)
    if not math.isfinite(rhs_norm) or rhs_norm < 0.0:
        raise HypreDriveBackendError("RHS norm must be finite and nonnegative")

    dofmap: np.ndarray | None = None
    if dofmap_path is not None:
        _regular_file(dofmap_path, label="dofmap")
        try:
            raw_dofmap = (
                np.load(dofmap_path, allow_pickle=False)
                if dofmap_path.suffix.lower() == ".npy"
                else np.loadtxt(dofmap_path, dtype=np.int64)
            )
        except (OSError, ValueError, TypeError) as exc:
            raise HypreDriveBackendError("dofmap cannot be decoded") from exc
        raw_dofmap = np.asarray(raw_dofmap).reshape(-1)
        if (
            raw_dofmap.shape != (matrix.shape[0],)
            or not np.issubdtype(raw_dofmap.dtype, np.integer)
            or np.any(raw_dofmap < 0)
            or np.any(raw_dofmap > np.iinfo(np.int32).max)
        ):
            raise HypreDriveBackendError("dofmap values must be nonnegative integers")
        dofmap = np.ascontiguousarray(raw_dofmap, dtype=np.int32)
    if _yaml_uses_mgr(yaml_text) and dofmap is None:
        raise HypreDriveBackendError("MGR configuration requires an explicit dofmap")

    # Bind the exact bytes decoded above before handing paths to native code.
    _assert_input_hashes(bound_inputs, input_hashes)

    protected_paths = [matrix_path, yaml_path, executable]
    if build_receipt is not None:
        protected_paths.append(resolved_receipt)
    if rhs_path is not None:
        protected_paths.append(rhs_path)
    if dofmap_path is not None:
        protected_paths.append(dofmap_path)
    if pre_exec_launcher is not None:
        protected_paths.append(pre_exec_launcher)
    output_path = _validated_output_path(
        output_path, protected=protected_paths
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".hypredrive-", dir=output_path.parent
    ) as temporary_name:
        temporary = Path(temporary_name)
        native_input = temporary / "input.hdrvbin"
        native_yaml = temporary / "audited-config.yaml"
        native_result = temporary / "native-result.json"
        native_solution = temporary / "solution.npy"
        execution_copy = temporary / "autopcg-hypredrive-solver"
        try:
            shutil.copyfile(executable, execution_copy)
            execution_copy.chmod(0o500)
        except OSError as exc:
            raise HypreDriveBackendError(
                "cannot create the bound native executable copy"
            ) from exc
        expected_executable_sha256 = (
            input_hashes["native HypreDrive executable"]
            if verified_executable_sha256 is None
            else verified_executable_sha256
        )
        if _sha256(execution_copy) != expected_executable_sha256:
            raise HypreDriveBackendError(
                "native executable changed while creating its execution copy"
            )
        _write_native_input(
            native_input, matrix=matrix, rhs=rhs, dofmap=dofmap
        )
        _write_private_yaml_snapshot(
            native_yaml,
            yaml_text,
            expected_sha256=input_hashes["HypreDrive YAML"],
        )
        command = [
            str(execution_copy),
            "--input",
            str(native_input),
            "--yaml",
            str(native_yaml),
            "--result",
            str(native_result),
            "--solution",
            str(native_solution),
        ]
        # Hypre print levels can emit one line per iteration.  Never accumulate
        # that unbounded stream in Python memory; keep only a bounded error tail.
        child_environment = None
        if omp_threads is not None:
            child_environment = os.environ.copy()
            child_environment["OMP_NUM_THREADS"] = str(omp_threads)
            child_environment["OMP_DYNAMIC"] = "FALSE"
            child_environment["OMP_THREAD_LIMIT"] = str(omp_threads)
            child_environment["OMP_MAX_ACTIVE_LEVELS"] = "1"
        limits = NativeResourceLimits(
            memory_limit_bytes=memory_limit_bytes,
            wall_time_limit_sec=timeout_sec,
            process_limit=process_limit,
            workload_time_scope="end_to_end",
        )
        guarded_receipt: GuardedSubprocessReceipt
        with tempfile.TemporaryFile(mode="w+b") as stderr_log:
            try:
                guarded_receipt = run_guarded_subprocess(
                    command,
                    limits=limits,
                    formal=formal_resources,
                    cgroup_parent=cgroup_parent,
                    environment=child_environment,
                    stderr=stderr_log,
                    pre_exec_launcher=pre_exec_launcher,
                    expected_pre_exec_launcher_sha256=(
                        expected_pre_exec_launcher_sha256
                    ),
                )
            except NativeResourceGuardError as exc:
                raise HypreDriveBackendError(
                    f"native HypreDrive resource guard failed: {exc}"
                ) from exc
            if guarded_receipt.monitor_error is not None:
                raise HypreDriveBackendError(
                    "native HypreDrive resource monitor failed: "
                    f"{guarded_receipt.monitor_error}"
                )
            if guarded_receipt.violation is not None:
                violation = guarded_receipt.violation
                raise HypreDriveBackendError(
                    "native HypreDrive resource contract was exceeded: "
                    f"{violation.kind} observed={violation.observed} "
                    f"limit={violation.limit}"
                )
            native_failure: dict[str, Any] | None = None
            if guarded_receipt.returncode != 0:
                stderr_log.flush()
                stderr_log.seek(0, os.SEEK_END)
                stderr_log.seek(max(0, stderr_log.tell() - 4096), os.SEEK_SET)
                tail = stderr_log.read(4096).decode("utf-8", errors="replace")
                marker = _NATIVE_FAILURE_MARKER.search(tail)
                failure_class = marker.group(1) if marker else None
                failure_phase = marker.group(2) if marker else None
                # Recheck exact inputs before interpreting any child failure;
                # otherwise a child that mutates an input and exits could bypass
                # the normal post-run binding check.
                _assert_input_hashes(bound_inputs, input_hashes)
                if guarded_receipt.returncode < 0:
                    # A signal does not run the C++ exception handler, so there
                    # is no trustworthy phase marker.  It may be an MPI/startup
                    # failure, an external kill, or an OOM rather than a
                    # numerical solver outcome.  Keep it out of the numerical
                    # result lane unless a future trusted phase sidecar proves
                    # otherwise.
                    detail = tail[-1024:].strip()
                    raise HypreDriveBackendError(
                        "native HypreDrive process was terminated by signal "
                        f"{-int(guarded_receipt.returncode)} at an unverified phase: {detail}"
                    )
                if failure_class == "native_execution":
                    native_failure = {
                        "failure_class": failure_class,
                        "failure_phase": failure_phase,
                        "native_exit_code": int(guarded_receipt.returncode),
                        "native_signal": None,
                        "native_stderr_tail": tail[-1024:],
                    }
                else:
                    detail = tail[-1024:].strip()
                    category = failure_class or "unclassified"
                    phase = failure_phase or "unknown"
                    raise HypreDriveBackendError(
                        "native HypreDrive "
                        f"{category} failure during {phase}: {detail}"
                    )
        if native_failure is None:
            native = _parse_native_result(
                native_result, expected_solution=native_solution
            )
            if omp_threads is not None and (
                native["omp_threads_observed"] != omp_threads
                or native["omp_max_threads_observed"] != omp_threads
                or native["omp_dynamic_observed"] is not False
            ):
                raise HypreDriveBackendError(
                    "native OpenMP runtime did not honor the requested fixed "
                    "thread count"
                )
            solution, solution_diagnostics = load_native_solution(
                native_solution, expected_length=matrix.shape[0]
            )
        else:
            native = {
                "iterations": None,
                "setup_time_sec": None,
                "solve_time_sec": None,
                "library_setup_time_sec": None,
                "library_solve_time_sec": None,
                "omp_threads_observed": None,
                "omp_max_threads_observed": None,
                "omp_dynamic_observed": None,
            }
            solution = None
            solution_diagnostics = {
                "solution_finite": False,
                "solution_finite_count": 0,
                "solution_nan_count": 0,
                "solution_inf_count": 0,
                "solution_max_abs_finite": None,
            }

    # A path handed to the native process must still name the exact bytes that
    # this artifact commits to.  Refuse races or in-place rewrites.
    _assert_input_hashes(bound_inputs, input_hashes)

    rhs_scale = max(rhs_norm, RHS_NORM_FLOOR)
    threshold = max(target_atol, target_rtol * rhs_scale)
    divergence_reason: str | None = None
    residual_norm: float | None = None
    true_relative_residual: float | None = None
    if native_failure is not None:
        # The pinned library aborted on this configuration.  Nothing about the
        # solve is knowable, but which configuration did it is.
        divergence_reason = "native_failure"
        verified_converged = False
    elif not solution_diagnostics["solution_finite"]:
        # The solve blew up.  There is no residual to report and none is
        # invented; the outcome is still recorded with everything that is known
        # about it, because divergence is data, not a pipeline failure.
        divergence_reason = "nonfinite_solution"
        verified_converged = False
    else:
        residual = np.asarray(matrix @ solution - rhs, dtype=np.float64)
        residual_norm = stable_l2_norm(residual)
        true_relative_residual = residual_norm / rhs_scale
        verified_converged = bool(residual_norm <= threshold)
        if not math.isfinite(true_relative_residual):
            # A finite solution can still overflow the residual, which is the
            # same experimental outcome and equally unverifiable.
            divergence_reason = "nonfinite_residual"
            verified_converged = False
            residual_norm = None
            true_relative_residual = None
    status = (
        "native_failure"
        if native_failure is not None
        else "diverged"
        if divergence_reason is not None
        else "success"
        if verified_converged
        else "nonconvergence"
    )
    result = {
        "schema_version": HYPREDRIVE_BACKEND_SCHEMA,
        "backend_version": HYPREDRIVE_BACKEND_VERSION,
        "status": status,
        "verified_converged": verified_converged,
        "verification_source": (
            "independent_true_residual"
            if residual_norm is not None and true_relative_residual is not None
            else None
        ),
        "failure_class": (
            native_failure["failure_class"] if native_failure else None
        ),
        "failure_phase": (
            native_failure["failure_phase"] if native_failure else None
        ),
        "divergence_reason": divergence_reason,
        "native_exit_code": (
            native_failure["native_exit_code"] if native_failure else 0
        ),
        "native_signal": native_failure["native_signal"] if native_failure else None,
        "native_stderr_tail": (
            native_failure["native_stderr_tail"] if native_failure else None
        ),
        "peak_rss_bytes": native.get("peak_rss_bytes"),
        **solution_diagnostics,
        "iterations": native["iterations"],
        "setup_time_sec": native["setup_time_sec"],
        "solve_time_sec": native["solve_time_sec"],
        "library_setup_time_sec": native["library_setup_time_sec"],
        "library_solve_time_sec": native["library_solve_time_sec"],
        "timing_contract": {
            "clock": "cpp_std_chrono_steady_clock",
            "setup_boundary": "HYPREDRV_LinearSolverSetup",
            "solve_boundary": "HYPREDRV_LinearSolverApply",
            "library_accessor_role": "diagnostic_only",
            "excluded": [
                "matrix_load_and_assembly",
                "csr_serialization",
                "native_process_startup",
                "solver_creation",
                "output_serialization",
                "independent_residual_verification",
            ],
        },
        "true_residual_norm": residual_norm,
        "true_relative_residual": true_relative_residual,
        "rhs_norm": rhs_norm,
        "rhs_norm_floor": RHS_NORM_FLOOR,
        "rhs_scale": rhs_scale,
        "target_atol": target_atol,
        "target_rtol": target_rtol,
        "target_residual_norm": threshold,
        "shape": [matrix.shape[0], matrix.shape[1]],
        "nnz": int(matrix.nnz),
        "canonical_operator_sha256": canonical_csr_sha256(matrix),
        "rhs_sha256": canonical_array_sha256(rhs),
        "rhs_source": rhs_source,
        "rhs_seed": rhs_seed if rhs_path is None else None,
        "matrix_input_sha256": input_hashes["matrix input"],
        "yaml_sha256": input_hashes["HypreDrive YAML"],
        "native_yaml_snapshot_sha256": input_hashes["HypreDrive YAML"],
        "rhs_input_sha256": input_hashes.get("RHS input"),
        "dofmap_sha256": input_hashes.get("dofmap input"),
        "native_executable_sha256": input_hashes["native HypreDrive executable"],
        "build_assurance": (
            "external_build_receipt_verified"
            if build_receipt is not None
            else "development_unverified_build"
        ),
        "build_receipt_sha256": input_hashes.get("HypreDrive build receipt"),
        "build_recipe_sha256": (
            None if build_receipt is None else build_receipt["recipe_sha256"]
        ),
        "native_identity": native_identity,
        "resource_contract": {
            "memory_limit_bytes": memory_limit_bytes,
            "wall_time_limit_sec": timeout_sec,
            "process_limit": process_limit,
            "scope": "native_process_tree",
            "formal": formal_resources,
        },
        "resource_evidence": guarded_receipt.to_dict(),
        "effective_overrides": {"general.use_millisec": False},
        "requested_omp_threads": omp_threads,
        "requested_omp_dynamic": False if omp_threads is not None else None,
        "observed_omp_threads": native["omp_threads_observed"],
        "observed_omp_max_threads": native["omp_max_threads_observed"],
        "observed_omp_dynamic": native["omp_dynamic_observed"],
        "hypredrive_version": HYPREDRIVE_VERSION,
        "hypredrive_commit": HYPREDRIVE_COMMIT,
        "hypre_version": HYPRE_VERSION,
        "hypre_commit": HYPRE_COMMIT,
    }
    _atomic_write_json(output_path, result)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a canonical sparse system through libHYPREDRV"
    )
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--yaml", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--rhs", type=Path)
    parser.add_argument("--dofmap", type=Path)
    parser.add_argument("--rhs-seed", type=int, default=0)
    parser.add_argument("--rtol", type=float, default=DEFAULT_RTOL)
    parser.add_argument("--atol", type=float, default=DEFAULT_ATOL)
    parser.add_argument("--timeout-sec", type=float, default=DEFAULT_TIMEOUT_SEC)
    parser.add_argument("--omp-threads", type=int)
    parser.add_argument("--build-receipt", type=Path)
    parser.add_argument("--memory-limit-bytes", type=int, default=DEFAULT_MEMORY_LIMIT_BYTES)
    parser.add_argument("--process-limit", type=int, default=DEFAULT_PROCESS_LIMIT)
    parser.add_argument("--formal-resources", action="store_true")
    parser.add_argument("--cgroup-parent", type=Path)
    parser.add_argument("--pre-exec-launcher", type=Path)
    parser.add_argument("--expected-pre-exec-launcher-sha256")
    parser.add_argument(
        "--development-unverified",
        action="store_true",
        help="allow an executable without a verified receipt; never formal evidence",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = run_hypredrive(
            matrix_path=args.matrix,
            yaml_path=args.yaml,
            output_path=args.output,
            executable=args.executable,
            rhs_path=args.rhs,
            dofmap_path=args.dofmap,
            rhs_seed=args.rhs_seed,
            rtol=args.rtol,
            atol=args.atol,
            timeout_sec=args.timeout_sec,
            omp_threads=args.omp_threads,
            build_receipt_path=args.build_receipt,
            development_unverified=args.development_unverified,
            memory_limit_bytes=args.memory_limit_bytes,
            process_limit=args.process_limit,
            formal_resources=args.formal_resources,
            cgroup_parent=args.cgroup_parent,
            pre_exec_launcher=args.pre_exec_launcher,
            expected_pre_exec_launcher_sha256=(
                args.expected_pre_exec_launcher_sha256
            ),
        )
    except HypreDriveBackendError as exc:
        print(f"hypredrive backend error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
