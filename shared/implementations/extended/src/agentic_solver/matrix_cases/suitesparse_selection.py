from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Literal

from pydantic import Field

from agentic_solver.config import get_project_paths
from agentic_solver.matrix_cases.registry import (
    MatrixRegistry,
    MatrixRegistryEntry,
    inspect_matrix_market_entry,
    load_matrix_registry,
    write_matrix_registry,
)
from agentic_solver.schemas import StrictModel


OFFICIAL_SNAPSHOT_URL = "https://sparse.tamu.edu/files/ssstats.csv"
DEFAULT_SNAPSHOT_FILENAME = "suitesparse_ssstats_20231031.csv"
DEFAULT_TARGET_N = 3000
DEFAULT_MIN_N = 1000
DEFAULT_MAX_N = 10000
DEFAULT_MAX_NNZ = 200000
DEFAULT_CANDIDATES_PER_STRATUM = 4
DEFAULT_LARGE_TARGET_N = 30000
DEFAULT_LARGE_MIN_N = 10001
DEFAULT_LARGE_MAX_N = 100000
DEFAULT_LARGE_MAX_NNZ = 2000000
DEFAULT_LARGE_CANDIDATES_PER_STRATUM = 1
DEFAULT_DOMAIN_STRATA = (
    "power network problem",
    "computational fluid dynamics problem",
    "structural problem",
    "materials problem",
    "thermal problem",
    "electromagnetics problem",
    "chemical process simulation problem",
    "circuit simulation problem",
    "acoustics problem",
)

# Prespecified before any appendix solver execution. The external lifecycle
# stress panel complements, rather than modifies, the frozen main S panel.
EXTERNAL_STRESS_TARGETS = (
    ("power network problem", "symmetric_not_certified_positive_definite"),
    ("computational fluid dynamics problem", "symmetric_positive_definite"),
    ("structural problem", "symmetric_positive_definite"),
    ("materials problem", "symmetric_not_certified_positive_definite"),
    ("thermal problem", "symmetric_positive_definite"),
    ("electromagnetics problem", "symmetric_positive_definite"),
    ("chemical process simulation problem", "nonsymmetric_or_numerically_asymmetric"),
    ("circuit simulation problem", "nonsymmetric_or_numerically_asymmetric"),
    ("acoustics problem", "symmetric_not_certified_positive_definite"),
    ("power network problem", "nonsymmetric_or_numerically_asymmetric"),
    ("computational fluid dynamics problem", "nonsymmetric_or_numerically_asymmetric"),
    ("structural problem", "nonsymmetric_or_numerically_asymmetric"),
)
EXTERNAL_STRESS_TARGET_N = 6000
EXTERNAL_STRESS_MIN_N = 1500
EXTERNAL_STRESS_MAX_N = 20000
EXTERNAL_STRESS_MAX_NNZ = 500000


class SuiteSparseStatisticsRow(StrictModel):
    group: str
    name: str
    n_rows: int
    n_cols: int
    numerical_nnz: int
    is_real: bool
    is_binary: bool
    is_nd: bool
    is_posdef: bool
    pattern_symmetry: float
    numerical_symmetry: float
    kind: str
    stored_entries: int


class SuiteSparseSelectionCandidate(StrictModel):
    stratum: str
    size_tier: Literal["medium", "large"]
    rank_within_stratum: int
    group: str
    name: str
    n_rows: int
    n_cols: int
    numerical_nnz: int
    stored_entries: int
    is_posdef: bool
    pattern_symmetry: float
    numerical_symmetry: float
    structure_label: str
    source_url: str
    download_url: str
    matrix_id: str
    case_id: str
    matrix_path: str
    rhs_protocol: str = "synthetic_ones"


class SuiteSparseSelectionManifest(StrictModel):
    manifest_id: str
    status: str
    snapshot_path: str
    snapshot_sha256: str
    snapshot_declared_matrix_count: int
    snapshot_observed_matrix_count: int
    snapshot_timestamp: str
    snapshot_url: str
    selection_stage: str
    selection_rule: str
    target_n: int
    min_n: int
    max_n: int
    max_nnz: int
    candidates_per_stratum: int = Field(ge=1)
    large_target_n: int = Field(ge=1)
    large_min_n: int = Field(ge=1)
    large_max_n: int = Field(ge=1)
    large_max_nnz: int = Field(ge=1)
    large_candidates_per_stratum: int = Field(ge=1)
    domain_strata: list[str] = Field(default_factory=list)
    acceptance_gates: list[str] = Field(default_factory=list)
    candidates: list[SuiteSparseSelectionCandidate] = Field(default_factory=list)


class SuiteSparseFreezeRecord(StrictModel):
    matrix_id: str
    shape: list[int]
    stored_entries: int
    numerical_nnz: int
    explicit_zero_count: int
    matrix_sha256: str


class SuiteSparseFreezeReport(StrictModel):
    selection_manifest_id: str
    selection_manifest_sha256: str
    candidate_count: int
    frozen_count: int
    records: list[SuiteSparseFreezeRecord] = Field(default_factory=list)


def default_statistics_snapshot_path(root: Path | None = None) -> Path:
    return get_project_paths(root).data_dir / "metadata" / DEFAULT_SNAPSHOT_FILENAME


def default_selection_manifest_path(root: Path | None = None) -> Path:
    return get_project_paths(root).data_dir / "metadata" / "suitesparse_submission_candidate_manifest.json"


def load_statistics_snapshot(
    path: Path | None = None,
) -> tuple[list[SuiteSparseStatisticsRow], dict[str, int | str]]:
    snapshot_path = path or default_statistics_snapshot_path()
    raw_lines = snapshot_path.read_text(encoding="utf-8").splitlines()
    if len(raw_lines) < 3:
        raise ValueError("SuiteSparse statistics snapshot is incomplete")
    try:
        declared_count = int(raw_lines[0].strip())
    except ValueError as exc:
        raise ValueError("SuiteSparse statistics snapshot has invalid matrix count") from exc
    timestamp = raw_lines[1].strip()
    rows = [_parse_statistics_row(record, row_number=index + 3) for index, record in enumerate(csv.reader(raw_lines[2:]))]
    if len(rows) != declared_count:
        raise ValueError(
            "SuiteSparse statistics snapshot count mismatch: "
            f"declared={declared_count}, observed={len(rows)}"
        )
    return rows, {
        "declared_count": declared_count,
        "observed_count": len(rows),
        "timestamp": timestamp,
    }


def select_submission_candidates(
    rows: list[SuiteSparseStatisticsRow],
    *,
    domain_strata: tuple[str, ...] = DEFAULT_DOMAIN_STRATA,
    target_n: int = DEFAULT_TARGET_N,
    min_n: int = DEFAULT_MIN_N,
    max_n: int = DEFAULT_MAX_N,
    max_nnz: int = DEFAULT_MAX_NNZ,
    candidates_per_stratum: int = DEFAULT_CANDIDATES_PER_STRATUM,
    large_target_n: int = DEFAULT_LARGE_TARGET_N,
    large_min_n: int = DEFAULT_LARGE_MIN_N,
    large_max_n: int = DEFAULT_LARGE_MAX_N,
    large_max_nnz: int = DEFAULT_LARGE_MAX_NNZ,
    large_candidates_per_stratum: int = DEFAULT_LARGE_CANDIDATES_PER_STRATUM,
) -> list[SuiteSparseSelectionCandidate]:
    if not domain_strata:
        raise ValueError("domain_strata cannot be empty")
    if not (0 < min_n <= target_n <= max_n):
        raise ValueError("selection size bounds must satisfy 0 < min_n <= target_n <= max_n")
    if max_nnz <= 0:
        raise ValueError("max_nnz must be positive")
    if candidates_per_stratum <= 0:
        raise ValueError("candidates_per_stratum must be positive")
    if not (0 < large_min_n <= large_target_n <= large_max_n):
        raise ValueError("large selection bounds must satisfy 0 < min_n <= target_n <= max_n")
    if large_max_nnz <= 0 or large_candidates_per_stratum <= 0:
        raise ValueError("large selection limits must be positive")

    selected: list[SuiteSparseSelectionCandidate] = []
    for stratum in domain_strata:
        eligible = [
            row
            for row in rows
            if row.kind == stratum
            and row.is_real
            and not row.is_binary
            and row.n_rows == row.n_cols
            and min_n <= row.n_rows <= max_n
            and row.numerical_nnz <= max_nnz
        ]
        if not eligible:
            raise ValueError(f"no eligible SuiteSparse matrix for preregistered stratum: {stratum}")
        eligible.sort(key=lambda row: (_log_size_distance(row.n_rows, target_n), row.group, row.name))
        nearest_by_structure: dict[str, SuiteSparseStatisticsRow] = {}
        for row in eligible:
            nearest_by_structure.setdefault(_structure_label(row), row)
        chosen = sorted(
            nearest_by_structure.values(),
            key=lambda row: (_log_size_distance(row.n_rows, target_n), row.group, row.name),
        )[:candidates_per_stratum]
        chosen_ids = {(row.group, row.name) for row in chosen}
        chosen.extend(
            row
            for row in eligible
            if (row.group, row.name) not in chosen_ids
        )
        for rank, row in enumerate(chosen[:candidates_per_stratum], start=1):
            selected.append(_candidate_from_row(stratum, row, rank=rank, size_tier="medium"))

        large_eligible = [
            row
            for row in rows
            if row.kind == stratum
            and row.is_real
            and not row.is_binary
            and row.n_rows == row.n_cols
            and large_min_n <= row.n_rows <= large_max_n
            and row.numerical_nnz <= large_max_nnz
        ]
        large_eligible.sort(
            key=lambda row: (_log_size_distance(row.n_rows, large_target_n), row.group, row.name)
        )
        if not large_eligible:
            raise ValueError(f"no eligible large SuiteSparse matrix for preregistered stratum: {stratum}")
        for offset, row in enumerate(
            large_eligible[:large_candidates_per_stratum],
            start=len(chosen[:candidates_per_stratum]) + 1,
        ):
            selected.append(_candidate_from_row(stratum, row, rank=offset, size_tier="large"))
    return selected


def select_external_stress_candidates(
    rows: list[SuiteSparseStatisticsRow],
    *,
    excluded_matrix_keys: set[tuple[str, str]],
) -> list[SuiteSparseSelectionCandidate]:
    """Select an outcome-blind external M appendix panel.

    Selection uses only the frozen SuiteSparse statistics snapshot. Each
    preregistered domain/structure target contributes one matrix, excluding all
    matrices already selected for the main external S panel. This prevents the
    appendix from being chosen after observing solver or provider outcomes.
    """
    selected: list[SuiteSparseSelectionCandidate] = []
    used = set(excluded_matrix_keys)
    per_domain_rank: dict[str, int] = {}
    for stratum, structure in EXTERNAL_STRESS_TARGETS:
        eligible = [
            row
            for row in rows
            if row.kind == stratum
            and row.is_real
            and not row.is_binary
            and row.n_rows == row.n_cols
            and EXTERNAL_STRESS_MIN_N <= row.n_rows <= EXTERNAL_STRESS_MAX_N
            and row.numerical_nnz <= EXTERNAL_STRESS_MAX_NNZ
            and _structure_label(row) == structure
            and (row.group, row.name) not in used
        ]
        eligible.sort(
            key=lambda row: (
                _log_size_distance(row.n_rows, EXTERNAL_STRESS_TARGET_N),
                row.group,
                row.name,
            )
        )
        if not eligible:
            raise ValueError(
                "no eligible external stress matrix for "
                f"domain={stratum!r}, structure={structure!r}"
            )
        row = eligible[0]
        used.add((row.group, row.name))
        rank = per_domain_rank.get(stratum, 0) + 1
        per_domain_rank[stratum] = rank
        selected.append(_candidate_from_row(stratum, row, rank=rank, size_tier="medium"))
    return selected


def build_external_stress_candidate_manifest(
    *,
    excluded_manifest: SuiteSparseSelectionManifest,
    snapshot_path: Path | None = None,
) -> SuiteSparseSelectionManifest:
    """Build the separate external M/Q appendix selection candidate."""
    path = snapshot_path or default_statistics_snapshot_path()
    rows, metadata = load_statistics_snapshot(path)
    excluded = {(item.group, item.name) for item in excluded_manifest.candidates}
    candidates = select_external_stress_candidates(rows, excluded_matrix_keys=excluded)
    target_summary = ", ".join(
        f"{domain}:{structure}" for domain, structure in EXTERNAL_STRESS_TARGETS
    )
    return SuiteSparseSelectionManifest(
        manifest_id="suitesparse_external_lifecycle_stress_v1",
        status="candidate_not_frozen",
        snapshot_path=str(path),
        snapshot_sha256=_sha256(path),
        snapshot_declared_matrix_count=int(metadata["declared_count"]),
        snapshot_observed_matrix_count=int(metadata["observed_count"]),
        snapshot_timestamp=str(metadata["timestamp"]),
        snapshot_url=OFFICIAL_SNAPSHOT_URL,
        selection_stage=(
            "appendix selection uses only the frozen official metadata snapshot, "
            "excludes the main S panel, and precedes every appendix solver/provider execution"
        ),
        selection_rule=(
            "For each prespecified domain/structure target, retain real non-binary square matrices "
            f"with {EXTERNAL_STRESS_MIN_N} <= n <= {EXTERNAL_STRESS_MAX_N} and numerical_nnz <= "
            f"{EXTERNAL_STRESS_MAX_NNZ}; exclude every main-panel matrix; choose the matrix nearest "
            f"to n={EXTERNAL_STRESS_TARGET_N} in log space with group/name lexical tie-breaks. "
            f"Targets: {target_summary}."
        ),
        target_n=EXTERNAL_STRESS_TARGET_N,
        min_n=EXTERNAL_STRESS_MIN_N,
        max_n=EXTERNAL_STRESS_MAX_N,
        max_nnz=EXTERNAL_STRESS_MAX_NNZ,
        candidates_per_stratum=2,
        large_target_n=EXTERNAL_STRESS_TARGET_N,
        large_min_n=EXTERNAL_STRESS_MIN_N,
        large_max_n=EXTERNAL_STRESS_MAX_N,
        large_max_nnz=EXTERNAL_STRESS_MAX_NNZ,
        large_candidates_per_stratum=1,
        domain_strata=sorted({domain for domain, _structure in EXTERNAL_STRESS_TARGETS}),
        acceptance_gates=[
            "remain separate from the frozen main-paper campaign",
            "download from the recorded SuiteSparse Matrix Collection URL",
            "verify shape, stored entries, numerical nonzeros, and extracted file SHA-256",
            "use explicit generated RHS vectors and never claim application-provided RHS data",
            "freeze the appendix registry and campaign plan before any appendix provider call",
            "report appendix evidence separately from main-paper confirmatory estimands",
        ],
        candidates=candidates,
    )


def build_submission_candidate_manifest(
    snapshot_path: Path | None = None,
) -> SuiteSparseSelectionManifest:
    path = snapshot_path or default_statistics_snapshot_path()
    rows, metadata = load_statistics_snapshot(path)
    candidates = select_submission_candidates(rows)
    return SuiteSparseSelectionManifest(
        manifest_id="suitesparse_submission_candidate_v2_domain_structure_size",
        status="candidate_not_frozen",
        snapshot_path=str(path),
        snapshot_sha256=_sha256(path),
        snapshot_declared_matrix_count=int(metadata["declared_count"]),
        snapshot_observed_matrix_count=int(metadata["observed_count"]),
        snapshot_timestamp=str(metadata["timestamp"]),
        snapshot_url=OFFICIAL_SNAPSHOT_URL,
        selection_stage="selection uses only official metadata and occurs before solver evaluation",
        selection_rule=(
            "For each preregistered domain stratum, retain real, non-binary, square matrices with "
            "1000 <= n <= 10000 and numerical_nnz <= 200000. Select up to four matrices: first "
            "the nearest-to-target representative from each available SPD/symmetric/non-symmetric "
            "structure class, then fill remaining slots by abs(log(n / 3000)), with group/name "
            "lexicographic tie-breaks. Also select one large-tier matrix per domain with 10001 <= n "
            "<= 100000 and numerical_nnz <= 2000000, nearest to n=30000. Selection uses metadata "
            "only, before solver evaluation."
        ),
        target_n=DEFAULT_TARGET_N,
        min_n=DEFAULT_MIN_N,
        max_n=DEFAULT_MAX_N,
        max_nnz=DEFAULT_MAX_NNZ,
        candidates_per_stratum=DEFAULT_CANDIDATES_PER_STRATUM,
        large_target_n=DEFAULT_LARGE_TARGET_N,
        large_min_n=DEFAULT_LARGE_MIN_N,
        large_max_n=DEFAULT_LARGE_MAX_N,
        large_max_nnz=DEFAULT_LARGE_MAX_NNZ,
        large_candidates_per_stratum=DEFAULT_LARGE_CANDIDATES_PER_STRATUM,
        domain_strata=list(DEFAULT_DOMAIN_STRATA),
        acceptance_gates=[
            "download from the recorded SuiteSparse Matrix Collection URL",
            "verify observed shape against the official snapshot",
            "record stored Matrix Market entries separately from numerical nonzeros",
            "record and freeze the extracted Matrix Market file SHA-256",
            "materialize an explicit synthetic all-ones RHS and never label it application-provided",
            "freeze the manifest before any formal evaluation provider call",
        ],
        candidates=candidates,
    )


def write_submission_candidate_manifest(
    manifest: SuiteSparseSelectionManifest,
    path: Path | None = None,
) -> Path:
    target = path or default_selection_manifest_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(manifest.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return target


def build_submission_registry_candidate(
    manifest: SuiteSparseSelectionManifest,
    registry: MatrixRegistry | None = None,
    *,
    selection_manifest_sha256: str | None = None,
) -> MatrixRegistry:
    loaded_registry = registry or load_matrix_registry()
    candidate_ids = {candidate.matrix_id for candidate in manifest.candidates}
    if len(candidate_ids) != len(manifest.candidates):
        raise ValueError("selection manifest contains duplicate matrix IDs")

    merged = [entry for entry in loaded_registry.entries if entry.matrix_id not in candidate_ids]
    for candidate in manifest.candidates:
        merged.append(
            MatrixRegistryEntry(
                matrix_id=candidate.matrix_id,
                case_id=candidate.case_id,
                source_name="SuiteSparse Matrix Collection",
                source_url=candidate.source_url,
                download_url=candidate.download_url,
                matrix_path=candidate.matrix_path,
                matrix_format="matrix_market",
                family=f"{candidate.group}/{candidate.name}",
                is_spd=True if candidate.structure_label == "symmetric_positive_definite" else False,
                is_symmetric=(
                    True
                    if candidate.structure_label
                    in {"symmetric_positive_definite", "symmetric_not_certified_positive_definite"}
                    else False
                ),
                is_indefinite=(
                    True if candidate.structure_label == "symmetric_not_certified_positive_definite" else None
                ),
                download_required=True,
                formal_submission_required=False,
                rhs_protocol="synthetic_ones",
                expected_n_rows=candidate.n_rows,
                expected_n_cols=candidate.n_cols,
                expected_numerical_nnz=candidate.numerical_nnz,
                expected_stored_entries=candidate.stored_entries,
                selection_manifest_id=manifest.manifest_id,
                selection_manifest_sha256=selection_manifest_sha256,
                license_id="CC-BY-4.0",
                license_notes=(
                    "SuiteSparse Matrix Collection candidate. Preserve the collection citation and matrix-specific "
                    "citation metadata in publication artifacts."
                ),
                notes=(
                    f"Deterministically selected from the fixed official statistics snapshot for stratum "
                    f"'{candidate.stratum}'; uses an explicit synthetic all-ones RHS."
                ),
            )
        )
    return loaded_registry.model_copy(update={"entries": merged})


def freeze_cached_submission_registry(
    manifest: SuiteSparseSelectionManifest,
    selection_manifest_path: Path,
    registry: MatrixRegistry,
) -> tuple[MatrixRegistry, SuiteSparseFreezeReport]:
    if manifest.status != "candidate_not_frozen":
        raise ValueError("only a candidate_not_frozen selection manifest can enter the cache freeze gate")
    manifest_sha256 = _sha256(selection_manifest_path)
    entries_by_id = {entry.matrix_id: entry for entry in registry.entries}
    records: list[SuiteSparseFreezeRecord] = []
    replacements: dict[str, MatrixRegistryEntry] = {}

    for candidate in manifest.candidates:
        entry = entries_by_id.get(candidate.matrix_id)
        if entry is None:
            raise ValueError(f"candidate registry is missing selected matrix: {candidate.matrix_id}")
        observed = inspect_matrix_market_entry(entry)
        expected = {
            "shape": [candidate.n_rows, candidate.n_cols],
            "stored_entries": candidate.stored_entries,
            "numerical_nnz": candidate.numerical_nnz,
        }
        actual = {
            "shape": observed.shape,
            "stored_entries": observed.stored_entries,
            "numerical_nnz": observed.numerical_nnz,
        }
        if expected != actual:
            raise ValueError(
                f"observed metadata mismatch for {candidate.matrix_id}: expected={expected}, observed={actual}"
            )
        replacements[entry.matrix_id] = entry.model_copy(
            update={
                "sha256": observed.sha256,
                "formal_submission_required": True,
                "selection_manifest_id": manifest.manifest_id,
                "selection_manifest_sha256": manifest_sha256,
            }
        )
        records.append(
            SuiteSparseFreezeRecord(
                matrix_id=entry.matrix_id,
                shape=observed.shape,
                stored_entries=observed.stored_entries,
                numerical_nnz=observed.numerical_nnz,
                explicit_zero_count=observed.explicit_zero_count,
                matrix_sha256=observed.sha256,
            )
        )

    frozen_entries = [replacements.get(entry.matrix_id, entry) for entry in registry.entries]
    frozen_registry = registry.model_copy(update={"entries": frozen_entries})
    report = SuiteSparseFreezeReport(
        selection_manifest_id=manifest.manifest_id,
        selection_manifest_sha256=manifest_sha256,
        candidate_count=len(manifest.candidates),
        frozen_count=len(records),
        records=records,
    )
    return frozen_registry, report


def load_selection_manifest(path: Path | None = None) -> SuiteSparseSelectionManifest:
    manifest_path = path or default_selection_manifest_path()
    return SuiteSparseSelectionManifest(**json.loads(manifest_path.read_text(encoding="utf-8")))


def write_registry_candidate(registry: MatrixRegistry, path: Path) -> Path:
    return write_matrix_registry(registry, path)


def _parse_statistics_row(record: list[str], row_number: int) -> SuiteSparseStatisticsRow:
    if len(record) != 13:
        raise ValueError(f"SuiteSparse statistics row {row_number} has {len(record)} fields; expected 13")
    try:
        return SuiteSparseStatisticsRow(
            group=record[0],
            name=record[1],
            n_rows=int(record[2]),
            n_cols=int(record[3]),
            numerical_nnz=int(record[4]),
            is_real=bool(int(record[5])),
            is_binary=bool(int(record[6])),
            is_nd=bool(int(record[7])),
            is_posdef=bool(int(float(record[8]))),
            pattern_symmetry=float(record[9]),
            numerical_symmetry=float(record[10]),
            kind=record[11],
            stored_entries=int(record[12]),
        )
    except ValueError as exc:
        raise ValueError(f"SuiteSparse statistics row {row_number} contains invalid numeric data") from exc


def _candidate_from_row(
    stratum: str,
    row: SuiteSparseStatisticsRow,
    *,
    rank: int,
    size_tier: Literal["medium", "large"],
) -> SuiteSparseSelectionCandidate:
    slug = f"{row.group}_{row.name}".lower().replace("-", "_")
    return SuiteSparseSelectionCandidate(
        stratum=stratum,
        size_tier=size_tier,
        rank_within_stratum=rank,
        group=row.group,
        name=row.name,
        n_rows=row.n_rows,
        n_cols=row.n_cols,
        numerical_nnz=row.numerical_nnz,
        stored_entries=row.stored_entries,
        is_posdef=row.is_posdef,
        pattern_symmetry=row.pattern_symmetry,
        numerical_symmetry=row.numerical_symmetry,
        structure_label=_structure_label(row),
        source_url=f"https://sparse.tamu.edu/{row.group}/{row.name}",
        download_url=f"https://sparse.tamu.edu/MM/{row.group}/{row.name}.tar.gz",
        matrix_id=f"suitesparse_{slug}",
        case_id=f"formal_external_{slug}",
        matrix_path=f"data/matrices/suitesparse/{row.group}/{row.name}/{row.name}.mtx",
    )


def _structure_label(row: SuiteSparseStatisticsRow) -> str:
    if row.is_posdef and row.numerical_symmetry == 1.0:
        return "symmetric_positive_definite"
    if row.numerical_symmetry == 1.0:
        return "symmetric_not_certified_positive_definite"
    return "nonsymmetric_or_numerically_asymmetric"


def _log_size_distance(n_rows: int, target_n: int) -> float:
    return abs(math.log(n_rows / target_n))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
