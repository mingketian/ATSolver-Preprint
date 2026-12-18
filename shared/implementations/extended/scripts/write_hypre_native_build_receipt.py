#!/usr/bin/env python3
"""Write the external, self-hashed receipt for a direct-HYPRE native build."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import sys
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Mapping


SCHEMA = "autopcg-hypre-native-build-receipt-v3"
HYPRE_COMMIT = "9dc9e18aed6a945a95f966e57daacfb1c269f6ec"


def _sha256(path: Path) -> str:
    info = path.lstat()
    if path.is_symlink() or not stat.S_ISREG(info.st_mode):
        raise ValueError(f"receipt input is not a regular non-symlink file: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical(value: Mapping[str, Any]) -> bytes:
    return json.dumps(
        dict(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")


def _hypre_config_flags(config_header: Path) -> set[str]:
    """Return the macros HYPRE_config.h actually defines.

    The pinned library's own configuration header is the ground truth for how
    HYPRE was built.  Deriving the receipt from it means the receipt cannot
    silently disagree with the library the executable is linked against.
    """
    if config_header.is_symlink() or not config_header.is_file():
        raise ValueError(f"HYPRE_config.h is not a regular file: {config_header}")
    defined: set[str] = set()
    pattern = re.compile(r"^\s*#\s*define\s+(HYPRE_[A-Z0-9_]+)")
    for line in config_header.read_text(encoding="utf-8", errors="strict").splitlines():
        match = pattern.match(line)
        if match is not None:
            defined.add(match.group(1))
    return defined


def _compile_configuration(config_header: Path) -> dict[str, Any]:
    defined = _hypre_config_flags(config_header)
    # HYPRE_USING_CUDA_STREAMS is defined even for plain CPU builds, so it must
    # not be read as evidence of a GPU backend.
    gpu_backends = [
        name
        for macro, name in (
            ("HYPRE_USING_CUDA", "cuda"),
            ("HYPRE_USING_HIP", "hip"),
            ("HYPRE_USING_SYCL", "sycl"),
        )
        if macro in defined
    ]
    if "HYPRE_SINGLE" in defined:
        precision = "real-single"
    elif "HYPRE_LONG_DOUBLE" in defined:
        precision = "real-long-double"
    else:
        precision = "real-double"
    return {
        "build_type": "Release",
        "precision": precision,
        "mpi": "HYPRE_SEQUENTIAL" not in defined,
        "openmp": "HYPRE_USING_OPENMP" in defined,
        "bigint": "HYPRE_BIGINT" in defined,
        "mixedint": "HYPRE_MIXEDINT" in defined,
        "complex": "HYPRE_COMPLEX" in defined,
        "memory_location": "device" if gpu_backends else "host",
        "gpu_backends": gpu_backends,
    }


def _command_identity(path: Path) -> dict[str, str]:
    # Resolve before hashing: a tool on PATH is frequently a symlink into a
    # versioned prefix (homebrew's bin, update-alternatives, snap shims), and
    # _sha256 deliberately refuses symlinks.
    resolved = path.resolve(strict=True)
    completed = subprocess.run(
        [str(resolved), "--version"],
        check=False,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=30.0,
    )
    if completed.returncode != 0 or len(completed.stdout) > 1024 * 1024:
        raise ValueError(f"cannot query tool version: {path}")
    return {
        "resolved_path": str(resolved),
        "sha256": _sha256(resolved),
        "version_output_sha256": hashlib.sha256(completed.stdout).hexdigest(),
    }


def _runtime_linkage(executable: Path) -> list[dict[str, str]]:
    completed = subprocess.run(
        (["otool", "-L"] if sys.platform == "darwin" else ["ldd"]) + [str(executable)],
        check=False,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=30.0,
    )
    if completed.returncode != 0 or len(completed.stdout) > 1024 * 1024:
        raise ValueError("cannot inspect executable runtime linkage")
    output: list[dict[str, str]] = []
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
                raise ValueError("runtime dependency is unresolved")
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
            output.append(
                {
                    "soname": soname,
                    "resolved_path": candidate,
                    "sha256": "dyld-shared-cache-not-hashable",
                }
            )
            continue
        path = Path(candidate).resolve(strict=True)
        output.append(
            {"soname": soname, "resolved_path": str(path), "sha256": _sha256(path)}
        )
    if not output:
        raise ValueError("runtime dependency closure is empty")
    return sorted(output, key=lambda item: (item["soname"], item["resolved_path"]))


def _atomic_write(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(_canonical(value) + b"\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--source", type=Path, action="append", required=True)
    parser.add_argument("--build-script", type=Path, required=True)
    parser.add_argument("--cmake", type=Path, required=True)
    parser.add_argument("--compiler", type=Path, required=True)
    parser.add_argument("--hypre-archive", type=Path, required=True)
    parser.add_argument("--hypre-header", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sources = {
        str(path.resolve(strict=True)): _sha256(path)
        for path in sorted(args.source, key=lambda item: str(item))
    }
    unsigned: dict[str, Any] = {
        "schema_version": SCHEMA,
        "hypre_commit": HYPRE_COMMIT,
        "hypre_version": [3, 1, 0],
        "executable": {
            "resolved_path": str(args.executable.resolve(strict=True)),
            "sha256": _sha256(args.executable),
        },
        "sources": sources,
        "build_script": {
            "resolved_path": str(args.build_script.resolve(strict=True)),
            "sha256": _sha256(args.build_script),
        },
        "toolchain": {
            "cmake": _command_identity(args.cmake),
            "compiler": _command_identity(args.compiler),
        },
        "hypre_archive": {
            "resolved_path": str(args.hypre_archive.resolve(strict=True)),
            "sha256": _sha256(args.hypre_archive),
        },
        "hypre_public_header": {
            "resolved_path": str(args.hypre_header.resolve(strict=True)),
            "sha256": _sha256(args.hypre_header),
        },
        "compile_configuration": _compile_configuration(
            args.hypre_header.resolve(strict=True).parent / "HYPRE_config.h"
        ),
        "session_protocol": {
            "version": 5,
            "command_frame_magic": "APHYPSE5",
            "frame_payload_digest": "sha256",
            "matrix_input_schema": "AUTOPCGHYPMAT05",
            "rhs_transport_schema": "autopcg-hypre-rhs-frame-v5",
            "bootstrap_rhs_resident_count": 0,
            "maximum_native_rhs_resident_capacity": 1,
        },
        "runtime_linkage": _runtime_linkage(args.executable),
    }
    receipt = {
        **unsigned,
        "recipe_sha256": hashlib.sha256(_canonical(unsigned)).hexdigest(),
    }
    _atomic_write(args.output, receipt)
    print(json.dumps(receipt, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
