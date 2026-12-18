from __future__ import annotations

import hashlib
import json
import os
import shutil
import tarfile
import tempfile
import urllib.request
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import scipy.sparse as sp
from scipy.io import mmread


MAX_ARCHIVE_MEMBER_BYTES = 16 * 1024**3
MAX_ARCHIVE_TOTAL_BYTES = 32 * 1024**3
CACHE_ENV = "ATSOLVER_SUITESPARSE_CACHE"


@dataclass(frozen=True)
class SuiteSparseEntry:
    problem_name: str
    group: str
    name: str
    matrix_id: int
    rows: int
    cols: int
    nnz: int
    kind: str
    symmetric: bool
    positive_definite: bool
    paper_split: str
    page_url: str
    archive_url: str
    archive_sha256: str
    numerical_rank: int | None = None


@dataclass(frozen=True)
class LoadedSuiteSparseMatrix:
    A: sp.csr_matrix
    native_rhs: np.ndarray | None
    metadata: dict[str, Any]


def _manifest_payload() -> dict[str, Any]:
    path = files("agentic_linear_solver").joinpath(
        "data/suitesparse_manifest.json"
    )
    return json.loads(path.read_text(encoding="utf-8"))


def suitesparse_manifest_sha256() -> str:
    path = files("agentic_linear_solver").joinpath(
        "data/suitesparse_manifest.json"
    )
    return hashlib.sha256(path.read_bytes()).hexdigest()


def suitesparse_entries() -> tuple[SuiteSparseEntry, ...]:
    payload = _manifest_payload()
    return tuple(SuiteSparseEntry(**item) for item in payload["entries"])


def suitesparse_manifest_metadata() -> dict[str, Any]:
    payload = _manifest_payload()
    return {
        "manifest_version": payload["manifest_version"],
        "license": payload["license"],
        "collection_about_url": payload["collection_about_url"],
        "entry_count": len(payload["entries"]),
    }


def suitesparse_entry(problem_name: str) -> SuiteSparseEntry:
    for entry in suitesparse_entries():
        if entry.problem_name == problem_name:
            return entry
    known = ", ".join(entry.problem_name for entry in suitesparse_entries())
    raise ValueError(f"Unknown SuiteSparse problem {problem_name!r}. Known: {known}")


def default_suitesparse_cache() -> Path:
    configured = os.environ.get(CACHE_ENV)
    if configured:
        return Path(configured).expanduser()
    return Path.home() / ".cache" / "atsolver" / "suitesparse"


def _entry_cache_dir(entry: SuiteSparseEntry, cache_root: Path) -> Path:
    return cache_root / entry.group / entry.name


def archive_path(entry: SuiteSparseEntry, cache_root: Path | None = None) -> Path:
    root = cache_root or default_suitesparse_cache()
    return _entry_cache_dir(entry, root) / f"{entry.name}.tar.gz"


def extracted_path(entry: SuiteSparseEntry, cache_root: Path | None = None) -> Path:
    root = cache_root or default_suitesparse_cache()
    return _entry_cache_dir(entry, root) / "extracted"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _archive_matrix_market_hashes(archive: Path) -> dict[str, str]:
    """Hash Matrix Market members without materializing them outside the cache."""
    hashes: dict[str, str] = {}
    with tarfile.open(archive, mode="r:*") as bundle:
        for member in bundle.getmembers():
            relative = _safe_member_path(member.name)
            if not member.isfile() or relative.suffix != ".mtx":
                continue
            member_name = relative.as_posix()
            if member_name in hashes:
                raise ValueError(
                    f"Duplicate Matrix Market tar member: {member_name!r}"
                )
            source = bundle.extractfile(member)
            if source is None:
                raise ValueError(f"Could not read tar member: {member.name!r}")
            digest = hashlib.sha256()
            with source:
                while chunk := source.read(1024 * 1024):
                    digest.update(chunk)
            hashes[member_name] = digest.hexdigest()
    return hashes


def _extracted_matrix_market_hashes(root: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    extraction_root = root.resolve()
    for path in sorted(root.rglob("*.mtx")):
        relative = path.relative_to(root).as_posix()
        resolved = path.resolve()
        if (
            path.is_symlink()
            or not path.is_file()
            or (resolved != extraction_root and extraction_root not in resolved.parents)
        ):
            raise ValueError(
                f"Extracted Matrix Market path is not a regular cache file: {relative!r}"
            )
        hashes[relative] = sha256_file(path)
    return hashes


def _safe_member_path(member_name: str) -> Path:
    if "\\" in member_name:
        raise ValueError(f"Unsafe tar member with backslash path: {member_name!r}")
    candidate = Path(member_name)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise ValueError(f"Unsafe tar member path: {member_name!r}")
    if not candidate.parts:
        raise ValueError("Unsafe empty tar member path.")
    return candidate


def safe_extract_tar(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, mode="r:*") as bundle:
        members = bundle.getmembers()
        total_size = 0
        for member in members:
            _safe_member_path(member.name)
            if member.issym() or member.islnk() or member.isdev():
                raise ValueError(f"Unsafe non-regular tar member: {member.name!r}")
            if not (member.isfile() or member.isdir()):
                raise ValueError(f"Unsupported tar member type: {member.name!r}")
            if member.size < 0 or member.size > MAX_ARCHIVE_MEMBER_BYTES:
                raise ValueError(f"Tar member exceeds size limit: {member.name!r}")
            total_size += member.size
            if total_size > MAX_ARCHIVE_TOTAL_BYTES:
                raise ValueError("Tar archive exceeds total uncompressed size limit.")

        root = destination.resolve()
        for member in members:
            relative = _safe_member_path(member.name)
            target = (destination / relative).resolve()
            if target != root and root not in target.parents:
                raise ValueError(f"Tar member escapes extraction root: {member.name!r}")
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            source = bundle.extractfile(member)
            if source is None:
                raise ValueError(f"Could not read tar member: {member.name!r}")
            with source, target.open("wb") as output:
                shutil.copyfileobj(source, output, length=1024 * 1024)


def _assert_frozen_checksum(entry: SuiteSparseEntry) -> None:
    checksum = entry.archive_sha256.lower()
    if len(checksum) != 64 or any(ch not in "0123456789abcdef" for ch in checksum):
        raise ValueError(
            f"SuiteSparse checksum for {entry.problem_name} is not frozen."
        )


def _download(entry: SuiteSparseEntry, destination: Path) -> None:
    request = urllib.request.Request(
        entry.archive_url,
        headers={"User-Agent": "ATSolver-publication-artifact/1"},
    )
    with urllib.request.urlopen(request, timeout=120) as response, destination.open(
        "wb"
    ) as output:
        shutil.copyfileobj(response, output, length=1024 * 1024)


def fetch_suitesparse_entry(
    entry: SuiteSparseEntry,
    *,
    cache_root: Path | None = None,
    force: bool = False,
    source_archive: Path | None = None,
) -> dict[str, Any]:
    _assert_frozen_checksum(entry)
    root = cache_root or default_suitesparse_cache()
    entry_dir = _entry_cache_dir(entry, root)
    entry_dir.mkdir(parents=True, exist_ok=True)
    archive = archive_path(entry, root)
    expected = entry.archive_sha256.lower()
    if force or not archive.exists() or sha256_file(archive) != expected:
        partial = archive.with_suffix(archive.suffix + ".partial")
        try:
            if source_archive is None:
                _download(entry, partial)
            else:
                shutil.copyfile(source_archive, partial)
            actual = sha256_file(partial)
            if actual != expected:
                raise ValueError(
                    f"Checksum mismatch for {entry.problem_name}: "
                    f"expected {expected}, got {actual}."
                )
            partial.replace(archive)
        finally:
            partial.unlink(missing_ok=True)

    extracted = extracted_path(entry, root)
    marker = extracted / ".atsolver-cache.json"
    marker_payload = None
    if marker.exists():
        try:
            marker_payload = json.loads(marker.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            marker_payload = None
    if force or not extracted.exists() or marker_payload != {
        "archive_sha256": expected,
        "problem_name": entry.problem_name,
    }:
        with tempfile.TemporaryDirectory(prefix="extract-", dir=entry_dir) as tmp:
            temporary = Path(tmp) / "payload"
            safe_extract_tar(archive, temporary)
            (temporary / ".atsolver-cache.json").write_text(
                json.dumps(
                    {
                        "archive_sha256": expected,
                        "problem_name": entry.problem_name,
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            if extracted.exists():
                shutil.rmtree(extracted)
            temporary.replace(extracted)
    return verify_suitesparse_entry(entry, cache_root=root)


def _matrix_market_files(entry: SuiteSparseEntry, root: Path) -> tuple[Path, list[Path]]:
    files_found = sorted(root.rglob("*.mtx"))
    exact = [path for path in files_found if path.stem.lower() == entry.name.lower()]
    if len(exact) != 1:
        raise ValueError(
            f"Expected exactly one {entry.name}.mtx in cached archive; found {len(exact)}."
        )
    matrix_path = exact[0]
    rhs_stems = {
        f"{entry.name.lower()}_b",
        f"{entry.name.lower()}_rhs",
        "b",
        "rhs",
    }
    rhs_paths = [
        path
        for path in files_found
        if path != matrix_path and path.stem.lower() in rhs_stems
    ]
    return matrix_path, rhs_paths


def verify_suitesparse_entry(
    entry: SuiteSparseEntry, *, cache_root: Path | None = None
) -> dict[str, Any]:
    _assert_frozen_checksum(entry)
    root = cache_root or default_suitesparse_cache()
    archive = archive_path(entry, root)
    extracted = extracted_path(entry, root)
    failures: list[str] = []
    actual_sha = sha256_file(archive) if archive.exists() else None
    archive_checksum_matches = actual_sha == entry.archive_sha256.lower()
    if not archive_checksum_matches:
        failures.append("archive_checksum_mismatch_or_missing")
    marker = extracted / ".atsolver-cache.json"
    if not marker.exists():
        failures.append("extraction_marker_missing")
    matrix_file = None
    native_rhs_count = 0
    if extracted.exists():
        try:
            matrix_path, rhs_paths = _matrix_market_files(entry, extracted)
            matrix_file = matrix_path.relative_to(extracted).as_posix()
            native_rhs_count = len(rhs_paths)
        except ValueError as exc:
            failures.append(str(exc))
    if extracted.exists() and archive_checksum_matches:
        archive_matrix_hashes = None
        extracted_matrix_hashes = None
        try:
            archive_matrix_hashes = _archive_matrix_market_hashes(archive)
        except (OSError, tarfile.TarError, ValueError) as exc:
            failures.append(f"archive_matrix_members_unreadable: {exc}")
        try:
            extracted_matrix_hashes = _extracted_matrix_market_hashes(extracted)
        except (OSError, ValueError) as exc:
            failures.append(f"extracted_matrix_files_unreadable: {exc}")
        if archive_matrix_hashes is not None and extracted_matrix_hashes is not None:
            archive_files = set(archive_matrix_hashes)
            extracted_files = set(extracted_matrix_hashes)
            if archive_files != extracted_files:
                missing = sorted(archive_files - extracted_files)
                unexpected = sorted(extracted_files - archive_files)
                failures.append(
                    "matrix_market_file_set_mismatch: "
                    f"missing={missing!r}, unexpected={unexpected!r}"
                )
            for relative in sorted(archive_files & extracted_files):
                if archive_matrix_hashes[relative] != extracted_matrix_hashes[relative]:
                    failures.append(
                        f"extracted_matrix_checksum_mismatch: {relative}"
                    )
    return {
        "problem_name": entry.problem_name,
        "passed": not failures,
        "archive_sha256": actual_sha,
        "matrix_file": matrix_file,
        "native_rhs_file_count": native_rhs_count,
        "failures": failures,
    }


def verify_suitesparse_cache(
    entries: Iterable[SuiteSparseEntry] | None = None,
    *,
    cache_root: Path | None = None,
) -> dict[str, Any]:
    selected = tuple(entries or suitesparse_entries())
    records = [verify_suitesparse_entry(entry, cache_root=cache_root) for entry in selected]
    return {
        "manifest": suitesparse_manifest_metadata(),
        "passed": all(record["passed"] for record in records),
        "records": records,
    }


def _as_real_csr(value: Any, *, label: str) -> sp.csr_matrix:
    matrix = sp.csr_matrix(value)
    if np.iscomplexobj(matrix.data):
        if np.any(np.abs(np.imag(matrix.data)) > 0):
            raise ValueError(f"{label} contains complex values, which ATSolver does not support.")
        matrix.data = np.real(matrix.data)
    matrix = matrix.astype(float)
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    matrix.sort_indices()
    return matrix


def load_cached_suitesparse_matrix(
    entry: SuiteSparseEntry, *, cache_root: Path | None = None
) -> LoadedSuiteSparseMatrix:
    root = cache_root or default_suitesparse_cache()
    verification = verify_suitesparse_entry(entry, cache_root=root)
    if not verification["passed"]:
        raise FileNotFoundError(
            f"SuiteSparse cache for {entry.problem_name} is unavailable or invalid; "
            f"run 'als-run fetch-suitesparse --matrices {entry.problem_name}'."
        )
    extracted = extracted_path(entry, root)
    matrix_path, rhs_paths = _matrix_market_files(entry, extracted)
    A = _as_real_csr(mmread(matrix_path, spmatrix=True), label=entry.problem_name)
    if A.shape != (entry.rows, entry.cols):
        raise ValueError(
            f"Shape mismatch for {entry.problem_name}: expected "
            f"{(entry.rows, entry.cols)}, got {A.shape}."
        )
    native_rhs = None
    if rhs_paths:
        rhs_value = mmread(rhs_paths[0], spmatrix=True)
        rhs_array = np.asarray(
            rhs_value.toarray() if sp.issparse(rhs_value) else rhs_value,
            dtype=float,
        )
        if rhs_array.ndim == 1:
            rhs_array = rhs_array[:, None]
        if rhs_array.shape[0] != entry.rows and rhs_array.shape[1] == entry.rows:
            rhs_array = rhs_array.T
        if rhs_array.shape[0] != entry.rows:
            raise ValueError(f"Native RHS shape mismatch for {entry.problem_name}.")
        native_rhs = rhs_array
    return LoadedSuiteSparseMatrix(
        A=A,
        native_rhs=native_rhs,
        metadata={
            "source": "SuiteSparse Matrix Collection",
            "source_page": entry.page_url,
            "collection_license": "CC-BY-4.0",
            "matrix_id": entry.matrix_id,
            "original_rows": entry.rows,
            "original_cols": entry.cols,
            "original_nnz": entry.nnz,
            "archive_sha256": entry.archive_sha256,
            "matrix_file": matrix_path.relative_to(extracted).as_posix(),
            "native_rhs_count": 0 if native_rhs is None else native_rhs.shape[1],
            "cache_location_kind": "external_cache",
            "paper_split": entry.paper_split,
        },
    )
