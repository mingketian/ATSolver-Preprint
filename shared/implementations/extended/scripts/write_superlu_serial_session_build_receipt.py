#!/usr/bin/env python3
"""Write a self-hashed receipt for the persistent SuperLU worker."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import sys
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Mapping


SCHEMA = "autopcg-superlu-serial-session-build-receipt-v2"
SUPERLU_SERIAL_COMMIT = "9c2665629b1fcc003726c87118dd1ccb895d94f8"


def _sha256(path: Path) -> str:
    resolved = path.resolve(strict=True)
    info = resolved.lstat()
    if resolved.is_symlink() or not stat.S_ISREG(info.st_mode):
        raise ValueError(f"receipt input is not a regular file: {path}")
    digest = hashlib.sha256()
    with resolved.open("rb") as handle:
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


def _command_identity(path: Path) -> dict[str, str]:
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
        (["otool", "-L"] if sys.platform == "darwin" else ["ldd"]) + [str(executable.resolve(strict=True))],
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
        resolved = Path(candidate).resolve(strict=True)
        output.append(
            {
                "soname": soname,
                "resolved_path": str(resolved),
                "sha256": _sha256(resolved),
            }
        )
    if not output:
        raise ValueError("native runtime dependency closure is empty")
    return sorted(output, key=lambda item: (item["soname"], item["resolved_path"]))


def _git_output(source: Path, *arguments: str) -> str:
    completed = subprocess.run(
        ["git", "-C", str(source.resolve(strict=True)), *arguments],
        check=False,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=30.0,
    )
    if completed.returncode != 0:
        raise ValueError("cannot inspect pinned SuperLU checkout")
    return completed.stdout.strip()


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
    parser.add_argument("--superlu-source", type=Path, required=True)
    parser.add_argument("--superlu-archive", type=Path, required=True)
    parser.add_argument("--cblas-archive", type=Path, required=True)
    parser.add_argument("--superlu-header", type=Path, required=True)
    parser.add_argument("--build-recipe-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if (
        len(args.build_recipe_sha256) != 64
        or any(char not in "0123456789abcdef" for char in args.build_recipe_sha256)
    ):
        raise ValueError("build recipe SHA-256 is invalid")
    head = _git_output(args.superlu_source, "rev-parse", "HEAD")
    tree = _git_output(args.superlu_source, "rev-parse", "HEAD^{tree}")
    if head != SUPERLU_SERIAL_COMMIT or _git_output(
        args.superlu_source, "status", "--porcelain=v1"
    ):
        raise ValueError("pinned SuperLU checkout is not exact and clean")

    sources = {
        str(path.resolve(strict=True)): _sha256(path)
        for path in sorted(args.source, key=lambda item: str(item))
    }
    unsigned: dict[str, Any] = {
        "schema_version": SCHEMA,
        "superlu_serial_commit": SUPERLU_SERIAL_COMMIT,
        "superlu_serial_version": "7.0.0",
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
        "superlu_source_checkout": {
            "resolved_path": str(args.superlu_source.resolve(strict=True)),
            "commit": head,
            "tree": tree,
        },
        "superlu_archive": {
            "resolved_path": str(args.superlu_archive.resolve(strict=True)),
            "sha256": _sha256(args.superlu_archive),
        },
        "cblas_archive": {
            "resolved_path": str(args.cblas_archive.resolve(strict=True)),
            "sha256": _sha256(args.cblas_archive),
        },
        "superlu_public_header": {
            "resolved_path": str(args.superlu_header.resolve(strict=True)),
            "sha256": _sha256(args.superlu_header),
        },
        "compile_configuration": {
            "build_type": "Release",
            "precision": "real-double",
            "index_width_bits": 32,
            "threading_backend": "none",
            "blas_backend": "bundled-c-no-vendor-blas",
        },
        "runtime_linkage": _runtime_linkage(args.executable),
        "build_recipe_sha256": args.build_recipe_sha256,
    }
    receipt = {
        **unsigned,
        "receipt_sha256": hashlib.sha256(_canonical(unsigned)).hexdigest(),
    }
    _atomic_write(args.output, receipt)
    print(json.dumps(receipt, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
