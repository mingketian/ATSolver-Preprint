from __future__ import annotations

import hashlib
import json
import shutil
import tarfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import Field
from scipy.io import mmread
from scipy.sparse import issparse

from agentic_solver.config import get_project_paths
from agentic_solver.schemas import ProblemMetadata, StrictModel


class MatrixRegistryEntry(StrictModel):
    matrix_id: str
    case_id: str
    source_name: str
    source_url: str
    download_url: str | None = None
    matrix_path: str
    rhs_path: str | None = None
    sha256: str | None = None
    matrix_format: Literal["matrix_market"] = "matrix_market"
    family: str | None = None
    is_spd: bool | None = None
    is_symmetric: bool | None = None
    is_indefinite: bool | None = None
    download_required: bool = False
    formal_submission_required: bool = False
    rhs_protocol: Literal["provided_file", "synthetic_ones"] | None = None
    expected_n_rows: int | None = None
    expected_n_cols: int | None = None
    expected_numerical_nnz: int | None = None
    expected_stored_entries: int | None = None
    selection_manifest_id: str | None = None
    selection_manifest_sha256: str | None = None
    license_id: str | None = None
    license_notes: str | None = None
    notes: str | None = None

    def to_problem_metadata(self) -> ProblemMetadata:
        return ProblemMetadata(
            source=self.source_name,
            family=self.family,
            is_spd=self.is_spd,
            is_symmetric=self.is_symmetric,
            is_indefinite=self.is_indefinite,
            notes=self.notes,
        )


class MatrixRegistry(StrictModel):
    registry_id: str
    entries: list[MatrixRegistryEntry] = Field(default_factory=list)


class MatrixCacheStatus(StrictModel):
    matrix_id: str
    matrix_path: str
    exists: bool
    sha256: str | None = None
    expected_sha256: str | None = None
    checksum_ok: bool
    download_required: bool
    formal_submission_required: bool


class MatrixDownloadResult(StrictModel):
    matrix_id: str
    status: Literal[
        "cached",
        "downloaded",
        "dry_run",
        "skipped_missing_url",
        "checksum_mismatch",
        "error",
    ]
    path: str
    sha256: str | None = None
    error_message: str | None = None


class MatrixObservedMetadata(StrictModel):
    matrix_id: str
    shape: list[int]
    stored_entries: int
    numerical_nnz: int
    explicit_zero_count: int
    sha256: str


class MatrixMetadataValidation(StrictModel):
    matrix_id: str
    valid: bool
    observed: MatrixObservedMetadata | None = None
    issues: list[str] = Field(default_factory=list)


def default_registry_path(root: Path | None = None) -> Path:
    return get_project_paths(root).data_dir / "metadata" / "matrix_registry.json"


def load_matrix_registry(path: Path | None = None) -> MatrixRegistry:
    registry_path = path or default_registry_path()
    payload = json.loads(registry_path.read_text(encoding="utf-8"))
    registry = MatrixRegistry(**payload)
    issues = validate_matrix_registry(registry)
    if issues:
        raise ValueError("Invalid matrix registry: " + "; ".join(issues))
    return registry


def write_matrix_registry(registry: MatrixRegistry, path: Path | None = None) -> Path:
    registry_path = path or default_registry_path()
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(
        json.dumps(registry.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return registry_path


def validate_matrix_registry(registry: MatrixRegistry) -> list[str]:
    issues: list[str] = []
    matrix_ids: set[str] = set()
    case_ids: set[str] = set()
    for entry in registry.entries:
        if entry.matrix_id in matrix_ids:
            issues.append(f"duplicate matrix_id: {entry.matrix_id}")
        matrix_ids.add(entry.matrix_id)

        if entry.case_id in case_ids:
            issues.append(f"duplicate case_id: {entry.case_id}")
        case_ids.add(entry.case_id)

        if Path(entry.matrix_path).is_absolute():
            issues.append(f"matrix_path must be project-relative for {entry.matrix_id}")
        if entry.rhs_path is not None and Path(entry.rhs_path).is_absolute():
            issues.append(f"rhs_path must be project-relative for {entry.matrix_id}")
        if entry.sha256 is not None and len(entry.sha256) != 64:
            issues.append(f"sha256 must be 64 hex characters for {entry.matrix_id}")
        if entry.selection_manifest_sha256 is not None and len(entry.selection_manifest_sha256) != 64:
            issues.append(f"selection_manifest_sha256 must be 64 hex characters for {entry.matrix_id}")
        expected_counts = (
            entry.expected_n_rows,
            entry.expected_n_cols,
            entry.expected_numerical_nnz,
            entry.expected_stored_entries,
        )
        if any(value is not None and value <= 0 for value in expected_counts):
            issues.append(f"expected matrix dimensions/counts must be positive for {entry.matrix_id}")
        if (
            entry.source_name == "SuiteSparse Matrix Collection"
            and entry.sha256 is not None
            and entry.license_id is None
        ):
            issues.append(f"frozen external entry requires license_id for {entry.matrix_id}")
        if entry.rhs_path is not None and entry.rhs_protocol != "provided_file":
            issues.append(f"rhs_path requires rhs_protocol=provided_file for {entry.matrix_id}")
        if entry.rhs_protocol == "provided_file" and entry.rhs_path is None:
            issues.append(f"rhs_protocol=provided_file requires rhs_path for {entry.matrix_id}")
        if entry.formal_submission_required:
            if entry.sha256 is None:
                issues.append(f"formal submission entry requires fixed sha256 for {entry.matrix_id}")
            if entry.license_id is None:
                issues.append(f"formal submission entry requires license_id for {entry.matrix_id}")
            if entry.rhs_protocol is None:
                issues.append(f"formal submission entry requires explicit rhs_protocol for {entry.matrix_id}")
            if any(value is None for value in expected_counts):
                issues.append(f"formal submission entry requires expected matrix metadata for {entry.matrix_id}")
            if entry.source_name == "SuiteSparse Matrix Collection":
                if entry.selection_manifest_id is None or entry.selection_manifest_sha256 is None:
                    issues.append(
                        f"formal SuiteSparse entry requires selection-manifest provenance for {entry.matrix_id}"
                    )
    return issues


def resolve_registry_path(path: str, root: Path | None = None) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return get_project_paths(root).root / candidate


def compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cache_status(entry: MatrixRegistryEntry, root: Path | None = None) -> MatrixCacheStatus:
    matrix_path = resolve_registry_path(entry.matrix_path, root)
    if not matrix_path.exists():
        return MatrixCacheStatus(
            matrix_id=entry.matrix_id,
            matrix_path=str(matrix_path),
            exists=False,
            expected_sha256=entry.sha256,
            checksum_ok=False,
            download_required=entry.download_required,
            formal_submission_required=entry.formal_submission_required,
        )
    observed_sha256 = compute_sha256(matrix_path)
    checksum_ok = entry.sha256 is None or observed_sha256 == entry.sha256
    return MatrixCacheStatus(
        matrix_id=entry.matrix_id,
        matrix_path=str(matrix_path),
        exists=True,
        sha256=observed_sha256,
        expected_sha256=entry.sha256,
        checksum_ok=checksum_ok,
        download_required=entry.download_required,
        formal_submission_required=entry.formal_submission_required,
    )


def list_cache_statuses(registry: MatrixRegistry, root: Path | None = None) -> list[MatrixCacheStatus]:
    return [cache_status(entry, root) for entry in registry.entries]


def inspect_matrix_market_entry(
    entry: MatrixRegistryEntry,
    root: Path | None = None,
) -> MatrixObservedMetadata:
    matrix_path = resolve_registry_path(entry.matrix_path, root)
    if not matrix_path.exists():
        raise FileNotFoundError(f"matrix cache is missing for {entry.matrix_id}: {matrix_path}")
    matrix = mmread(matrix_path, spmatrix=True)
    if matrix.ndim != 2:
        raise ValueError(f"matrix is not two-dimensional for {entry.matrix_id}")
    if issparse(matrix):
        stored_entries = int(matrix.nnz)
        numerical_nnz = int(np.count_nonzero(matrix.data))
    else:
        array = np.asarray(matrix)
        stored_entries = int(array.size)
        numerical_nnz = int(np.count_nonzero(array))
    return MatrixObservedMetadata(
        matrix_id=entry.matrix_id,
        shape=[int(matrix.shape[0]), int(matrix.shape[1])],
        stored_entries=stored_entries,
        numerical_nnz=numerical_nnz,
        explicit_zero_count=stored_entries - numerical_nnz,
        sha256=compute_sha256(matrix_path),
    )


def validate_cached_matrix_metadata(
    entry: MatrixRegistryEntry,
    root: Path | None = None,
) -> MatrixMetadataValidation:
    try:
        observed = inspect_matrix_market_entry(entry, root)
    except (FileNotFoundError, ValueError) as exc:
        return MatrixMetadataValidation(matrix_id=entry.matrix_id, valid=False, issues=[str(exc)])

    issues: list[str] = []
    expected_pairs = (
        ("n_rows", entry.expected_n_rows, observed.shape[0]),
        ("n_cols", entry.expected_n_cols, observed.shape[1]),
        ("numerical_nnz", entry.expected_numerical_nnz, observed.numerical_nnz),
        ("stored_entries", entry.expected_stored_entries, observed.stored_entries),
        ("sha256", entry.sha256, observed.sha256),
    )
    for label, expected, actual in expected_pairs:
        if expected is not None and expected != actual:
            issues.append(f"{label} mismatch for {entry.matrix_id}: expected={expected}, observed={actual}")
    return MatrixMetadataValidation(
        matrix_id=entry.matrix_id,
        valid=not issues,
        observed=observed,
        issues=issues,
    )


def iter_cached_matrix_market_entries(
    registry: MatrixRegistry,
    root: Path | None = None,
    include_download_required: bool = False,
) -> list[MatrixRegistryEntry]:
    cached: list[MatrixRegistryEntry] = []
    for entry in registry.entries:
        if entry.matrix_format != "matrix_market":
            continue
        if entry.download_required and not include_download_required:
            continue
        status = cache_status(entry, root)
        metadata_validation = validate_cached_matrix_metadata(entry, root)
        if status.exists and status.checksum_ok and metadata_validation.valid:
            cached.append(entry)
    return cached


def download_registry_entry(
    entry: MatrixRegistryEntry,
    root: Path | None = None,
    allow_network: bool = False,
    force: bool = False,
    timeout_sec: int = 60,
) -> MatrixDownloadResult:
    matrix_path = resolve_registry_path(entry.matrix_path, root)
    current_status = cache_status(entry, root)
    if current_status.exists and current_status.checksum_ok and not force:
        return MatrixDownloadResult(
            matrix_id=entry.matrix_id,
            status="cached",
            path=str(matrix_path),
            sha256=current_status.sha256,
        )
    if entry.download_url is None:
        return MatrixDownloadResult(
            matrix_id=entry.matrix_id,
            status="skipped_missing_url",
            path=str(matrix_path),
            error_message="registry entry has no download_url",
        )
    if not allow_network:
        return MatrixDownloadResult(
            matrix_id=entry.matrix_id,
            status="dry_run",
            path=str(matrix_path),
            error_message="pass --allow-network to download this entry",
        )

    try:
        matrix_path.parent.mkdir(parents=True, exist_ok=True)
        if entry.download_url.endswith((".tar.gz", ".tgz")):
            _download_and_extract_matrix_market_archive(entry.download_url, matrix_path, timeout_sec)
        else:
            temporary_path = matrix_path.with_name(f".{matrix_path.name}.download")
            _download_to_path(entry.download_url, temporary_path, timeout_sec)
            temporary_path.replace(matrix_path)

        observed_sha256 = compute_sha256(matrix_path)
        if entry.sha256 is not None and observed_sha256 != entry.sha256:
            return MatrixDownloadResult(
                matrix_id=entry.matrix_id,
                status="checksum_mismatch",
                path=str(matrix_path),
                sha256=observed_sha256,
                error_message="downloaded matrix sha256 does not match registry expectation",
            )
        return MatrixDownloadResult(
            matrix_id=entry.matrix_id,
            status="downloaded",
            path=str(matrix_path),
            sha256=observed_sha256,
        )
    except (OSError, tarfile.TarError, urllib.error.URLError) as exc:
        return MatrixDownloadResult(
            matrix_id=entry.matrix_id,
            status="error",
            path=str(matrix_path),
            error_message=f"{type(exc).__name__}: {exc}",
        )


def _download_to_path(url: str, destination: Path, timeout_sec: int) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "agentic-solver/0.0.1"})
    with urllib.request.urlopen(request, timeout=timeout_sec) as response:
        with destination.open("wb") as handle:
            shutil.copyfileobj(response, handle)


def _download_and_extract_matrix_market_archive(url: str, matrix_path: Path, timeout_sec: int) -> None:
    archive_path = matrix_path.with_name(f".{matrix_path.stem}.tar.gz.download")
    _download_to_path(url, archive_path, timeout_sec)
    try:
        with tarfile.open(archive_path, "r:gz") as archive:
            member = _select_matrix_market_member(archive, matrix_path.name)
            source = archive.extractfile(member)
            if source is None:
                raise tarfile.TarError(f"could not extract {member.name}")
            with source, matrix_path.open("wb") as target:
                shutil.copyfileobj(source, target)
    finally:
        archive_path.unlink(missing_ok=True)


def _select_matrix_market_member(archive: tarfile.TarFile, target_name: str) -> tarfile.TarInfo:
    matrix_members = [
        member
        for member in archive.getmembers()
        if member.isfile() and (member.name.endswith(f"/{target_name}") or member.name.endswith(".mtx"))
    ]
    if not matrix_members:
        raise tarfile.TarError("archive does not contain a Matrix Market .mtx file")
    exact_matches = [member for member in matrix_members if member.name.endswith(f"/{target_name}")]
    return exact_matches[0] if exact_matches else matrix_members[0]
