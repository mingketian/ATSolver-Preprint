from __future__ import annotations

import json
from pathlib import Path

from agentic_solver.config import get_project_paths
from agentic_solver.matrix_cases.registry import MatrixRegistry, MatrixRegistryEntry, cache_status, load_matrix_registry
from agentic_solver.schemas import StrictModel

SUPPORTED_REGISTRY_SPLIT_SUITE_NAMES = (
    "registry_train",
    "registry_validation",
    "registry_test",
)


class MatrixSplitManifest(StrictModel):
    split_id: str
    registry_id: str
    splits: dict[str, list[str]]
    holdout_policy: str
    notes: str | None = None


class MatrixSplitSummary(StrictModel):
    split_id: str
    split_name: str
    matrix_ids: list[str]
    case_ids: list[str]
    matrix_count: int
    cached_count: int
    missing_count: int
    checksum_failed_count: int
    download_required_count: int


def default_split_manifest_path(root: Path | None = None) -> Path:
    return get_project_paths(root).data_dir / "metadata" / "matrix_split_manifest.json"


def load_matrix_split_manifest(path: Path | None = None) -> MatrixSplitManifest:
    manifest_path = path or default_split_manifest_path()
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    return MatrixSplitManifest(**payload)


def validate_matrix_split_manifest(manifest: MatrixSplitManifest, registry: MatrixRegistry) -> list[str]:
    issues: list[str] = []
    registry_ids = {entry.matrix_id for entry in registry.entries}
    seen: set[str] = set()

    if manifest.registry_id != registry.registry_id:
        issues.append(
            f"manifest registry_id {manifest.registry_id} does not match registry {registry.registry_id}"
        )

    for split_name in SUPPORTED_REGISTRY_SPLIT_SUITE_NAMES:
        if split_name not in manifest.splits:
            issues.append(f"missing required registry split: {split_name}")

    for split_name, matrix_ids in manifest.splits.items():
        if not matrix_ids:
            issues.append(f"empty registry split: {split_name}")
        for matrix_id in matrix_ids:
            if matrix_id not in registry_ids:
                issues.append(f"unknown matrix_id in {split_name}: {matrix_id}")
            if matrix_id in seen:
                issues.append(f"matrix_id appears in multiple splits: {matrix_id}")
            seen.add(matrix_id)
    return issues


def entries_for_registry_split(
    split_name: str,
    manifest: MatrixSplitManifest | None = None,
    registry: MatrixRegistry | None = None,
) -> list[MatrixRegistryEntry]:
    loaded_registry = registry or load_matrix_registry()
    loaded_manifest = manifest or load_matrix_split_manifest()
    issues = validate_matrix_split_manifest(loaded_manifest, loaded_registry)
    if issues:
        raise ValueError("Invalid matrix split manifest: " + "; ".join(issues))
    if split_name not in loaded_manifest.splits:
        raise ValueError(f"Unknown registry split: {split_name}")

    entries_by_id = {entry.matrix_id: entry for entry in loaded_registry.entries}
    entries: list[MatrixRegistryEntry] = []
    for matrix_id in loaded_manifest.splits[split_name]:
        entry = entries_by_id[matrix_id]
        status = cache_status(entry)
        if not status.exists or not status.checksum_ok:
            raise FileNotFoundError(f"Registry split entry is not available in cache: {matrix_id}")
        if entry.download_required:
            raise ValueError(f"Registry split entry unexpectedly requires download: {matrix_id}")
        entries.append(entry)
    return entries


def summarize_registry_splits(
    manifest: MatrixSplitManifest | None = None,
    registry: MatrixRegistry | None = None,
) -> list[MatrixSplitSummary]:
    loaded_registry = registry or load_matrix_registry()
    loaded_manifest = manifest or load_matrix_split_manifest()
    entries_by_id = {entry.matrix_id: entry for entry in loaded_registry.entries}
    summaries: list[MatrixSplitSummary] = []

    for split_name, matrix_ids in sorted(loaded_manifest.splits.items()):
        case_ids: list[str] = []
        cached_count = 0
        missing_count = 0
        checksum_failed_count = 0
        download_required_count = 0
        for matrix_id in matrix_ids:
            entry = entries_by_id.get(matrix_id)
            if entry is None:
                missing_count += 1
                continue
            case_ids.append(entry.case_id)
            status = cache_status(entry)
            if status.exists and status.checksum_ok:
                cached_count += 1
            if not status.exists:
                missing_count += 1
            if status.exists and not status.checksum_ok:
                checksum_failed_count += 1
            if entry.download_required:
                download_required_count += 1
        summaries.append(
            MatrixSplitSummary(
                split_id=loaded_manifest.split_id,
                split_name=split_name,
                matrix_ids=matrix_ids,
                case_ids=case_ids,
                matrix_count=len(matrix_ids),
                cached_count=cached_count,
                missing_count=missing_count,
                checksum_failed_count=checksum_failed_count,
                download_required_count=download_required_count,
            )
        )
    return summaries
