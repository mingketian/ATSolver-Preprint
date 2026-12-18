from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import Field

from agentic_solver.config import get_project_paths
from agentic_solver.matrix_cases.registry import (
    MatrixRegistry,
    MatrixRegistryEntry,
    cache_status,
    load_matrix_registry,
)
from agentic_solver.schemas import StrictModel


class SuiteSparseSubsetCandidate(StrictModel):
    matrix_id: str
    planned_split: str
    structure_label: str
    expected_n_rows: int | None = None
    expected_n_cols: int | None = None
    expected_nnz: int | None = None
    rationale: str


class SuiteSparseSubsetManifest(StrictModel):
    subset_id: str
    registry_id: str
    status: Literal["planned_not_downloaded", "partially_cached", "frozen"]
    selection_policy: str
    citation_policy: str
    official_sources: list[str] = Field(default_factory=list)
    acceptance_gates: list[str] = Field(default_factory=list)
    candidate_entries: list[SuiteSparseSubsetCandidate] = Field(default_factory=list)


class SuiteSparseCandidatePlan(StrictModel):
    matrix_id: str
    case_id: str | None = None
    planned_split: str
    structure_label: str
    source_url: str | None = None
    download_url: str | None = None
    matrix_path: str | None = None
    expected_shape: list[int | None]
    expected_nnz: int | None = None
    cached: bool
    checksum_ok: bool
    has_fixed_sha256: bool
    action: Literal[
        "download_opt_in_required",
        "freeze_checksum_required",
        "ready_for_required_benchmark",
        "checksum_mismatch",
        "registry_missing",
    ]
    rationale: str


class SuiteSparseSubsetSummary(StrictModel):
    subset_id: str
    registry_id: str
    candidate_count: int
    registry_missing_count: int
    cached_count: int
    ready_count: int
    download_required_count: int
    freeze_checksum_required_count: int
    checksum_mismatch_count: int
    planned_split_counts: dict[str, int]
    action_counts: dict[str, int]


def default_suitesparse_subset_manifest_path(root: Path | None = None) -> Path:
    return get_project_paths(root).data_dir / "metadata" / "suitesparse_subset_manifest.json"


def load_suitesparse_subset_manifest(path: Path | None = None) -> SuiteSparseSubsetManifest:
    manifest_path = path or default_suitesparse_subset_manifest_path()
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    return SuiteSparseSubsetManifest(**payload)


def validate_suitesparse_subset_manifest(
    manifest: SuiteSparseSubsetManifest,
    registry: MatrixRegistry | None = None,
) -> list[str]:
    loaded_registry = registry or load_matrix_registry()
    issues: list[str] = []
    entries_by_id = {entry.matrix_id: entry for entry in loaded_registry.entries}
    seen: set[str] = set()

    if manifest.registry_id != loaded_registry.registry_id:
        issues.append(
            f"manifest registry_id {manifest.registry_id} does not match registry {loaded_registry.registry_id}"
        )
    if not manifest.candidate_entries:
        issues.append("SuiteSparse subset manifest must contain candidate_entries")
    if not manifest.acceptance_gates:
        issues.append("SuiteSparse subset manifest must define acceptance_gates")

    for candidate in manifest.candidate_entries:
        if candidate.matrix_id in seen:
            issues.append(f"duplicate subset matrix_id: {candidate.matrix_id}")
        seen.add(candidate.matrix_id)

        entry = entries_by_id.get(candidate.matrix_id)
        if entry is None:
            issues.append(f"candidate is missing from matrix registry: {candidate.matrix_id}")
            continue
        if entry.source_name != "SuiteSparse Matrix Collection":
            issues.append(f"candidate is not a SuiteSparse registry entry: {candidate.matrix_id}")
        if not entry.download_required:
            issues.append(f"SuiteSparse candidate should remain opt-in until frozen: {candidate.matrix_id}")
        if entry.download_url is None:
            issues.append(f"SuiteSparse candidate is missing download_url: {candidate.matrix_id}")
        if entry.sha256 is None and not entry.download_required:
            issues.append(f"required candidate has no fixed sha256: {candidate.matrix_id}")
    return issues


def build_suitesparse_download_plan(
    manifest: SuiteSparseSubsetManifest | None = None,
    registry: MatrixRegistry | None = None,
) -> tuple[list[SuiteSparseCandidatePlan], SuiteSparseSubsetSummary]:
    loaded_manifest = manifest or load_suitesparse_subset_manifest()
    loaded_registry = registry or load_matrix_registry()
    entries_by_id = {entry.matrix_id: entry for entry in loaded_registry.entries}
    plans: list[SuiteSparseCandidatePlan] = []

    for candidate in loaded_manifest.candidate_entries:
        entry = entries_by_id.get(candidate.matrix_id)
        if entry is None:
            plans.append(_missing_candidate_plan(candidate))
            continue
        plans.append(_candidate_plan(candidate, entry))

    return plans, _summarize_plan(loaded_manifest, plans)


def _candidate_plan(candidate: SuiteSparseSubsetCandidate, entry: MatrixRegistryEntry) -> SuiteSparseCandidatePlan:
    status = cache_status(entry)
    has_fixed_sha256 = entry.sha256 is not None
    if not status.exists:
        action = "download_opt_in_required"
    elif not status.checksum_ok:
        action = "checksum_mismatch"
    elif not has_fixed_sha256:
        action = "freeze_checksum_required"
    else:
        action = "ready_for_required_benchmark"

    return SuiteSparseCandidatePlan(
        matrix_id=candidate.matrix_id,
        case_id=entry.case_id,
        planned_split=candidate.planned_split,
        structure_label=candidate.structure_label,
        source_url=entry.source_url,
        download_url=entry.download_url,
        matrix_path=status.matrix_path,
        expected_shape=[candidate.expected_n_rows, candidate.expected_n_cols],
        expected_nnz=candidate.expected_nnz,
        cached=status.exists,
        checksum_ok=status.checksum_ok,
        has_fixed_sha256=has_fixed_sha256,
        action=action,
        rationale=candidate.rationale,
    )


def _missing_candidate_plan(candidate: SuiteSparseSubsetCandidate) -> SuiteSparseCandidatePlan:
    return SuiteSparseCandidatePlan(
        matrix_id=candidate.matrix_id,
        planned_split=candidate.planned_split,
        structure_label=candidate.structure_label,
        expected_shape=[candidate.expected_n_rows, candidate.expected_n_cols],
        expected_nnz=candidate.expected_nnz,
        cached=False,
        checksum_ok=False,
        has_fixed_sha256=False,
        action="registry_missing",
        rationale=candidate.rationale,
    )


def _summarize_plan(
    manifest: SuiteSparseSubsetManifest,
    plans: list[SuiteSparseCandidatePlan],
) -> SuiteSparseSubsetSummary:
    action_counts = Counter(plan.action for plan in plans)
    planned_split_counts = Counter(plan.planned_split for plan in plans)
    return SuiteSparseSubsetSummary(
        subset_id=manifest.subset_id,
        registry_id=manifest.registry_id,
        candidate_count=len(plans),
        registry_missing_count=action_counts.get("registry_missing", 0),
        cached_count=sum(1 for plan in plans if plan.cached),
        ready_count=action_counts.get("ready_for_required_benchmark", 0),
        download_required_count=action_counts.get("download_opt_in_required", 0),
        freeze_checksum_required_count=action_counts.get("freeze_checksum_required", 0),
        checksum_mismatch_count=action_counts.get("checksum_mismatch", 0),
        planned_split_counts=dict(planned_split_counts),
        action_counts=dict(action_counts),
    )
