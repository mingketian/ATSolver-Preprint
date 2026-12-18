"""Build reviewable, leakage-audited population manifests from benchmark suites."""

from __future__ import annotations

import copy
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from agentic_solver.benchmark.cases import (
    BenchmarkCaseSpec,
    list_formal_submission_population_suite,
    list_suite,
    materialize_case,
)
from agentic_solver.formal_protocol.fingerprints import numeric_array_fingerprint, sparse_matrix_fingerprint
from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.matrix_cases.registry import compute_sha256

SPLITS = (
    "development",
    "development_feedback_source",
    "experience_corpus",
    "formal_evaluation",
)
SPLIT_THRESHOLDS = (("development", 20), ("experience_corpus", 40), ("formal_evaluation", 100))
EXTERNAL_SOURCE_KINDS = frozenset({"suite_sparse", "application"})
DEVELOPMENT_ONLY_PREFIXES = ("formal_calibration__",)
FORMAL_EVALUATION_ONLY_PREFIXES = ("formal_sequence__",)
FORMAL_POPULATION_REQUIRED_ROW_FIELDS = (
    "workload_id",
    "generator",
    "family_id",
    "family_group",
    "source_kind",
    "license_id",
    "benchmark_spec",
    "benchmark_spec_sha256",
    "matrix_sha256",
    "rhs_sha256",
    "rhs_generator_sha256",
    "rhs_source_kind",
    "rhs_protocol",
    "shape",
    "nnz",
    "stored_nnz",
    "numerical_nnz",
    "nnz_semantics",
    "split",
    "split_group",
)


def formal_population_identity_sha256(payload: dict[str, Any]) -> str:
    """Return the verified identity of a candidate or frozen population.

    Candidate populations are identified by ``candidate_sha256``. Atomic
    protocol freeze changes their status and adds governance, so the resulting
    publication artifact is instead identified by ``artifact_sha256``.
    """
    if payload.get("status") == "frozen":
        identity_field = "artifact_sha256"
    else:
        identity_field = "candidate_sha256"
    observed = payload.get(identity_field)
    unsigned = {key: value for key, value in payload.items() if key != identity_field}
    if not isinstance(observed, str) or observed != canonical_sha256(unsigned):
        raise ValueError(f"population {identity_field} mismatch")
    return observed


def formal_population_violations(
    payload: dict[str, Any], *, allowed_statuses: set[str]
) -> list[str]:
    """Validate the publication population contract used by every formal stage."""
    violations: list[str] = []
    if payload.get("status") not in allowed_statuses:
        violations.append(
            "population_status_not_allowed:"
            f"{payload.get('status')!r}:expected={sorted(allowed_statuses)}"
        )
    rows = payload.get("rows")
    if not isinstance(rows, list) or not rows:
        return [*violations, "population_rows_missing"]
    if payload.get("case_count") != len(rows):
        violations.append(
            f"population_case_count_mismatch:{payload.get('case_count')}!={len(rows)}"
        )

    observed_provenance: set[str] = set()
    observed_split_counts: Counter[str] = Counter()
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            violations.append(f"population_row_{index}:not_an_object")
            continue
        for field in FORMAL_POPULATION_REQUIRED_ROW_FIELDS:
            value = row.get(field)
            if value is None or value == "":
                violations.append(f"population_row_{index}:{field}_missing")
        provenance = row.get("benchmark_spec_sha256")
        benchmark_spec = row.get("benchmark_spec")
        if isinstance(provenance, str):
            if provenance in observed_provenance:
                violations.append(f"population_row_{index}:duplicate_provenance")
            observed_provenance.add(provenance)
            if isinstance(benchmark_spec, dict) and canonical_sha256(benchmark_spec) != provenance:
                violations.append(f"population_row_{index}:benchmark_spec_hash_mismatch")
        for field in ("benchmark_spec_sha256", "matrix_sha256", "rhs_sha256", "split_group"):
            value = row.get(field)
            if isinstance(value, str) and (
                len(value) != 64
                or any(character not in "0123456789abcdef" for character in value)
            ):
                violations.append(f"population_row_{index}:{field}_not_sha256")
        split = row.get("split")
        if split not in SPLITS:
            violations.append(f"population_row_{index}:invalid_split:{split!r}")
        else:
            observed_split_counts[str(split)] += 1
        row_blockers = row.get("freeze_blockers") or []
        if row_blockers:
            violations.append(f"population_row_{index}:freeze_blockers_present")

    declared_split_counts = payload.get("split_counts")
    if declared_split_counts != dict(sorted(observed_split_counts.items())):
        violations.append("population_split_counts_mismatch")
    if payload.get("split_leakage"):
        violations.append("population_split_leakage")
    if payload.get("freeze_blocker") or payload.get("freeze_blockers"):
        violations.append("population_freeze_blockers_present")
    return violations


def augment_population_for_plans(
    *,
    base_population: dict[str, Any],
    source_population: dict[str, Any],
    plans: list[Any],
    repo_root: Path,
) -> dict[str, Any]:
    """Add only plan-used non-evaluation rows and re-audit split isolation."""

    base_violations = formal_population_violations(
        base_population,
        allowed_statuses={"pass", "ready_for_review"},
    )
    source_violations = formal_population_violations(
        source_population,
        allowed_statuses={"pass", "ready_for_review", "frozen"},
    )
    if base_violations:
        raise ValueError(f"base population is invalid: {base_violations[:5]}")
    if source_violations:
        raise ValueError(f"source population is invalid: {source_violations[:5]}")
    formal_population_identity_sha256(base_population)
    formal_population_identity_sha256(source_population)

    requested = {
        provenance
        for plan in plans
        for item in plan.workloads
        for provenance in item.workload.provenance_sha256s
    }
    source_rows = {
        str(row["benchmark_spec_sha256"]): row
        for row in source_population["rows"]
    }
    missing = sorted(requested - set(source_rows))
    if missing:
        raise ValueError(f"supplemental provenance is missing: {missing[:5]}")

    rows = {
        str(row["benchmark_spec_sha256"]): copy.deepcopy(row)
        for row in base_population["rows"]
    }
    for provenance in sorted(requested):
        if provenance in rows:
            continue
        source = source_rows[provenance]
        if source["split"] == "formal_evaluation":
            raise ValueError(
                f"supplemental plan unexpectedly uses evaluation provenance: {provenance}"
            )
        materialized = _materialize_row(
            spec=BenchmarkCaseSpec.model_validate(source["benchmark_spec"]),
            repo_root=repo_root,
        )
        for field in (
            "benchmark_spec_sha256",
            "matrix_sha256",
            "rhs_sha256",
            "rhs_generator_sha256",
        ):
            if materialized[field] != source[field]:
                raise ValueError(f"supplemental {field} mismatch: {provenance}")
        materialized["split"] = source["split"]
        materialized["source_alias_ids"] = []
        materialized["canonical_descriptor_ids"] = []
        rows[provenance] = materialized

    output_rows = [rows[key] for key in sorted(rows)]
    split_groups = _connected_split_groups(output_rows)
    for index, row in enumerate(output_rows):
        row["split_group"] = split_groups[index]
    split_leakage = _split_leakage(
        output_rows, key="matrix_sha256"
    ) + _split_leakage(output_rows, key="family_group")
    if split_leakage:
        raise ValueError(
            "supplemental plans leak across population splits: "
            f"{split_leakage[:5]}"
        )

    matrix_groups: dict[str, list[str]] = defaultdict(list)
    for row in output_rows:
        matrix_groups[str(row["matrix_sha256"])].append(str(row["workload_id"]))
    payload = {
        key: copy.deepcopy(value)
        for key, value in base_population.items()
        if key != "candidate_sha256"
    }
    payload.update(
        {
            "case_count": len(output_rows),
            "unique_matrix_count": len(matrix_groups),
            "split_counts": dict(
                sorted(Counter(row["split"] for row in output_rows).items())
            ),
            "family_group_count": len(
                {str(row["family_group"]) for row in output_rows}
            ),
            "split_group_count": len(set(split_groups.values())),
            "rows": output_rows,
            "duplicate_matrix_groups": [
                sorted(ids) for ids in matrix_groups.values() if len(ids) > 1
            ],
            "split_leakage": [],
            "supplemental_plan_sha256s": sorted(
                str(plan.plan_sha256) for plan in plans
            ),
            "supplemental_source_population_sha256": (
                formal_population_identity_sha256(source_population)
            ),
        }
    )
    payload["candidate_sha256"] = canonical_sha256(payload)
    return payload


def build_rag_study_population_candidate(
    *,
    base_population: dict[str, Any],
    repo_root: Path,
) -> dict[str, Any]:
    """Add the prespecified, evaluation-disjoint RAG experience population."""

    return _build_auxiliary_study_population_candidate(
        base_population=base_population,
        repo_root=repo_root,
        source_id="rag_experience_corpus",
        source_split="experience_corpus",
        population_schema="atsolver-unified-smq-rag-population-v1",
        design_field="rag_experience_corpus_design",
        design_schema="atsolver-rag-experience-grid-v1",
        promotion_rule="selected_verifier_accepted_incumbents_only",
    )


def build_feedback_study_population_candidate(
    *,
    base_population: dict[str, Any],
    repo_root: Path,
) -> dict[str, Any]:
    """Add the independent evaluation-disjoint RQ2 feedback-source panel."""

    return _build_auxiliary_study_population_candidate(
        base_population=base_population,
        repo_root=repo_root,
        source_id="rq2_feedback_source",
        source_split="development_feedback_source",
        population_schema="atsolver-unified-smq-rq2-feedback-population-v1",
        design_field="rq2_feedback_source_design",
        design_schema="atsolver-rq2-feedback-source-grid-v1",
        promotion_rule="real_failed_trusted_outcomes_only",
    )


def _build_auxiliary_study_population_candidate(
    *,
    base_population: dict[str, Any],
    repo_root: Path,
    source_id: str,
    source_split: str,
    population_schema: str,
    design_field: str,
    design_schema: str,
    promotion_rule: str,
) -> dict[str, Any]:
    """Add one outcome-blind auxiliary panel without reading run outcomes."""

    violations = formal_population_violations(
        base_population,
        allowed_statuses={"pass", "ready_for_review"},
    )
    if violations:
        raise ValueError(f"base population is invalid: {violations[:5]}")
    base_identity = formal_population_identity_sha256(base_population)
    base_rows = [copy.deepcopy(row) for row in base_population["rows"]]
    formal_evaluation_row_count = Counter(
        str(row["split"]) for row in base_rows
    )["formal_evaluation"]
    if formal_evaluation_row_count <= 0:
        raise ValueError(
            "auxiliary study population requires a nonempty formal evaluation split"
        )
    if source_split not in SPLITS or source_split == "formal_evaluation":
        raise ValueError(f"invalid auxiliary source split: {source_split}")
    if any(row["split"] == source_split for row in base_rows):
        raise ValueError(f"base population already contains {source_split} rows")

    corpus_specs = _prespecified_auxiliary_source_specs(source_id=source_id)
    corpus_rows = [
        _materialize_row(spec=spec, repo_root=repo_root) for spec in corpus_specs
    ]
    for row in corpus_rows:
        row["split"] = source_split
        row["source_alias_ids"] = []
        row["canonical_descriptor_ids"] = []

    evaluation_matrices = {
        str(row["matrix_sha256"])
        for row in base_rows
        if row["split"] == "formal_evaluation"
    }
    evaluation_families = {
        str(row["family_group"])
        for row in base_rows
        if row["split"] == "formal_evaluation"
    }
    corpus_matrices = {str(row["matrix_sha256"]) for row in corpus_rows}
    corpus_families = {str(row["family_group"]) for row in corpus_rows}
    if len(corpus_specs) != 51 or len(corpus_matrices) != 51:
        raise ValueError("auxiliary source panel must contain 51 distinct matrices")
    if evaluation_matrices & corpus_matrices:
        raise ValueError("auxiliary source matrices overlap formal evaluation")
    if evaluation_families & corpus_families:
        raise ValueError("auxiliary source family groups overlap formal evaluation")

    rows = [*base_rows, *corpus_rows]
    split_groups = _connected_split_groups(rows)
    original_groups = {
        str(row["benchmark_spec_sha256"]): str(row["split_group"])
        for row in base_rows
    }
    for index, row in enumerate(rows):
        row["split_group"] = split_groups[index]
    if any(
        str(row["split_group"])
        != original_groups[str(row["benchmark_spec_sha256"])]
        for row in rows[: len(base_rows)]
    ):
        raise ValueError("adding the auxiliary panel changed an existing split group")
    split_leakage = _split_leakage(
        rows, key="matrix_sha256"
    ) + _split_leakage(rows, key="family_group")
    if split_leakage:
        raise ValueError(f"auxiliary study population split leakage: {split_leakage[:5]}")

    matrix_groups: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        matrix_groups[str(row["matrix_sha256"])].append(str(row["workload_id"]))
    payload = {
        key: copy.deepcopy(value)
        for key, value in base_population.items()
        if key not in {"candidate_sha256", "artifact_sha256"}
    }
    payload.update(
        {
            "status": "ready_for_review",
            "schema_version": population_schema,
            "case_count": len(rows),
            "unique_matrix_count": len(matrix_groups),
            "split_counts": dict(
                sorted(Counter(str(row["split"]) for row in rows).items())
            ),
            "family_group_count": len({str(row["family_group"]) for row in rows}),
            "split_group_count": len(set(split_groups.values())),
            "rows": rows,
            "duplicate_matrix_groups": [
                sorted(ids) for ids in matrix_groups.values() if len(ids) > 1
            ],
            "split_leakage": [],
            design_field: {
                "schema_version": design_schema,
                "source_id": source_id,
                "source_split": source_split,
                "selection_rule": "prespecified_generator_parameter_grid_without_outcomes",
                "source_population_sha256": base_identity,
                "workload_count": len(corpus_rows),
                "unique_matrix_count": len(corpus_matrices),
                "family_group_count": len(corpus_families),
                "formal_evaluation_row_count": formal_evaluation_row_count,
                "regime": "S",
                "evaluation_matrix_overlap_count": 0,
                "evaluation_family_overlap_count": 0,
                "promotion_rule": promotion_rule,
                "efficacy_pooling_allowed": False,
            },
            "freeze_instruction": (
                "Review the primary population and disjoint auxiliary source jointly, then "
                "bind and freeze before any provider or numerical execution."
            ),
        }
    )
    payload["candidate_sha256"] = canonical_sha256(payload)
    final_violations = formal_population_violations(
        payload,
        allowed_statuses={"ready_for_review"},
    )
    if final_violations:
        raise ValueError(f"generated auxiliary population is invalid: {final_violations[:5]}")
    return payload


def _prespecified_auxiliary_source_specs(*, source_id: str) -> list[BenchmarkCaseSpec]:
    """Return a frozen structural grid for one non-evaluation evidence source."""

    if source_id == "rag_experience_corpus":
        poisson_sizes = (17, 19, 23, 26, 29, 31)
        diagonal_grid = (
            (37, 0.03, 101),
            (41, 0.04, 103),
            (43, 0.05, 107),
            (47, 0.06, 109),
            (53, 0.035, 113),
            (59, 0.045, 127),
        )
        transport_grid = (
            (11, 0.5),
            (13, 1.5),
            (15, 4.0),
            (17, 8.0),
            (19, 15.0),
            (21, 30.0),
        )
        heat_grid = (
            (11, 0.01, 0.5),
            (13, 0.03, 1.0),
            (15, 0.1, 0.75),
            (17, 0.2, 1.5),
            (19, 0.5, 2.0),
            (21, 1.0, 0.25),
        )
        size_grid_5 = (31, 37, 43, 49, 55)
        size_grid_4 = (31, 37, 43, 49)
        saddle_grid = (
            (17, 5, 131),
            (21, 7, 137),
            (25, 9, 139),
            (29, 11, 149),
        )
    elif source_id == "rq2_feedback_source":
        # RQ2 must provide independent failures, not relabel the RAG matrices.
        poisson_sizes = (21, 22, 25, 27, 33, 34)
        diagonal_grid = (
            (38, 0.032, 1009),
            (42, 0.042, 1013),
            (44, 0.052, 1019),
            (48, 0.062, 1021),
            (54, 0.037, 1031),
            (60, 0.047, 1033),
        )
        transport_grid = (
            (12, 0.75),
            (14, 2.0),
            (16, 5.0),
            (18, 9.0),
            (20, 16.0),
            (22, 31.0),
        )
        heat_grid = (
            (12, 0.015, 0.6),
            (14, 0.04, 1.1),
            (16, 0.12, 0.8),
            (18, 0.25, 1.6),
            (20, 0.55, 2.1),
            (22, 1.1, 0.3),
        )
        size_grid_5 = (32, 38, 44, 50, 56)
        size_grid_4 = (32, 38, 44, 46)
        saddle_grid = (
            (18, 6, 1039),
            (22, 8, 1049),
            (26, 10, 1051),
            (30, 12, 1061),
        )
    else:
        raise ValueError(f"unsupported auxiliary evidence source: {source_id}")

    specs: list[BenchmarkCaseSpec] = []

    def add(generator: str, parameters: list[dict[str, Any]]) -> None:
        for index, raw in enumerate(parameters):
            params = copy.deepcopy(raw)
            params["metadata"] = {
                "family": f"{source_id}_{generator}_parameter_grid_v1",
                "domain": source_id,
            }
            specs.append(
                BenchmarkCaseSpec(
                    case_id=f"{source_id}__{generator}__{index:02d}",
                    generator=generator,
                    params=params,
                )
            )

    add("poisson_2d", [{"n": n} for n in poisson_sizes])
    add(
        "diagonal_dominant",
        [
            {"n": n, "density": density, "seed": seed}
            for n, density, seed in diagonal_grid
        ],
    )
    add(
        "convection_diffusion_2d",
        [
            {"n": n, "convection_strength": strength}
            for n, strength in transport_grid
        ],
    )
    add(
        "implicit_heat_2d",
        [
            {"n": n, "dt": dt, "diffusivity": diffusivity}
            for n, dt, diffusivity in heat_grid
        ],
    )
    add(
        "ill_conditioned_spd",
        [
            {"n": n, "condition_scale": scale}
            for n, scale in zip(size_grid_5, (1e3, 1e5, 1e7, 1e9, 1e11), strict=True)
        ],
    )
    add(
        "shifted_graph_laplacian",
        [
            {"n": n, "shift": shift, "components": components}
            for n, shift, components in zip(
                size_grid_5,
                (1e-1, 1e-2, 1e-3, 1e-4, 1e-5),
                (1, 2, 3, 2, 4),
                strict=True,
            )
        ],
    )
    add("symmetric_indefinite", [{"n": n} for n in size_grid_4])
    add(
        "block_saddle_point",
        [
            {"n_velocity": velocity, "n_pressure": pressure, "seed": seed}
            for velocity, pressure, seed in saddle_grid
        ],
    )
    add(
        "badly_scaled_spd",
        [
            {"n": n, "condition_scale": scale}
            for n, scale in zip(size_grid_5, (1e4, 1e6, 1e8, 1e10, 1e12), strict=True)
        ],
    )
    add("zero_diagonal_nonsingular", [{"n": n} for n in size_grid_4])
    if len(specs) != 51:
        raise AssertionError("prespecified auxiliary source grid must contain 51 cases")
    return specs


def build_population_candidate(
    *,
    suite: str,
    repo_root: Path,
    matrix_registry_path: Path | None = None,
) -> dict[str, Any]:
    """Materialize a suite and produce a deterministic, family-disjoint split candidate."""
    specs = (
        list_formal_submission_population_suite(matrix_registry_path)
        if suite == "formal_submission_population" and matrix_registry_path is not None
        else list_suite(suite)
    )
    rows = [_materialize_row(spec=spec, repo_root=repo_root) for spec in specs]
    split_groups = _connected_split_groups(rows)
    external_holdout_groups = {
        split_groups[index]
        for index, row in enumerate(rows)
        if row["source_kind"] in EXTERNAL_SOURCE_KINDS
    }
    for row_index, row in enumerate(rows):
        row["split_group"] = split_groups[row_index]
        row["split"] = (
            "development"
            if str(row["workload_id"]).startswith(DEVELOPMENT_ONLY_PREFIXES)
            else (
                "formal_evaluation"
                if (
                    split_groups[row_index] in external_holdout_groups
                    or str(row["workload_id"]).startswith(FORMAL_EVALUATION_ONLY_PREFIXES)
                )
                else _split_for_group(split_groups[row_index])
            )
        )

    matrix_groups: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        matrix_groups[row["matrix_sha256"]].append(row["workload_id"])
    duplicate_groups = [sorted(ids) for ids in matrix_groups.values() if len(ids) > 1]
    split_leakage = _split_leakage(rows, key="matrix_sha256") + _split_leakage(rows, key="family_group")
    blockers = sorted(
        {
            blocker
            for row in rows
            for blocker in row["freeze_blockers"]
        }
    )
    if split_leakage:
        blockers.append("development/experience/evaluation leakage detected")

    external_evaluation_rows = [
        row
        for row in rows
        if row["split"] == "formal_evaluation" and row["source_kind"] in EXTERNAL_SOURCE_KINDS
    ]
    external_summary = {
        "source_kind_counts": dict(sorted(Counter(row["source_kind"] for row in rows).items())),
        "formal_evaluation_matrix_count": len({row["matrix_sha256"] for row in external_evaluation_rows}),
        "formal_evaluation_family_count": len({row["family_group"] for row in external_evaluation_rows}),
        "formal_evaluation_collection_count": len(
            {row["external_collection"] for row in external_evaluation_rows if row.get("external_collection")}
        ),
        "formal_evaluation_source_kinds": sorted({row["source_kind"] for row in external_evaluation_rows}),
    }
    if suite == "formal_submission_population" and not external_evaluation_rows:
        blockers.append(
            "external-validity holdout missing: add licensed/checksummed SuiteSparse or application matrices"
        )

    payload = {
        "status": "ready_for_review" if not blockers else "draft",
        "schema_version": "formal-population-v3",
        "source_suite": suite,
        "matrix_registry": (
            {
                "path": _artifact_path(matrix_registry_path, repo_root),
                "sha256": compute_sha256(matrix_registry_path),
            }
            if matrix_registry_path is not None
            else None
        ),
        "case_count": len(rows),
        "unique_matrix_count": len(matrix_groups),
        "split_counts": dict(sorted(Counter(row["split"] for row in rows).items())),
        "family_group_count": len({_family_group(row) for row in rows}),
        "split_group_count": len(set(split_groups.values())),
        "rows": rows,
        "duplicate_matrix_groups": duplicate_groups,
        "split_leakage": split_leakage,
        "external_validity_summary": external_summary,
        "external_validity_requirements": (
            {
                "status": "ready_for_review",
                "minimum_formal_evaluation_matrices": 40,
                "minimum_formal_evaluation_families": 20,
                "family_definition": "SuiteSparse source collection (for example HB, Boeing, or FIDAP), not matrix identity",
                "required_source_kinds": ["suite_sparse"],
                "note": "Prespecified before live evaluation; the current candidate has 43 external matrices from 24 source collections.",
            }
            if suite == "formal_submission_population"
            else {
                "status": "requires_team_freeze",
                "minimum_formal_evaluation_matrices": None,
                "minimum_formal_evaluation_families": None,
                "required_source_kinds": [],
                "note": "Non-submission suites do not define paper external-validity thresholds.",
            }
        ),
        "freeze_blockers": blockers,
        "freeze_instruction": "Review this candidate, resolve every blocker, then explicitly change status to frozen.",
    }
    return {**payload, "candidate_sha256": canonical_sha256(payload)}


def build_external_stress_population_candidate(
    *,
    external_specs: list[BenchmarkCaseSpec],
    sequence_specs: list[BenchmarkCaseSpec],
    repo_root: Path,
) -> dict[str, Any]:
    """Build the separate, all-evaluation appendix population candidate."""
    tagged_specs = [
        spec.model_copy(update={"case_id": f"appendix_external_m__{spec.case_id}"}, deep=True)
        for spec in external_specs
    ] + list(sequence_specs)
    rows = [_materialize_row(spec=spec, repo_root=repo_root) for spec in tagged_specs]
    split_groups = _connected_split_groups(rows)
    for index, row in enumerate(rows):
        row["split_group"] = split_groups[index]
        row["split"] = "formal_evaluation"

    matrix_groups: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        matrix_groups[row["matrix_sha256"]].append(row["workload_id"])
    duplicate_groups = [sorted(ids) for ids in matrix_groups.values() if len(ids) > 1]
    blockers = sorted({blocker for row in rows for blocker in row["freeze_blockers"]})
    external_rows = [row for row in rows if row["source_kind"] in EXTERNAL_SOURCE_KINDS]
    if len(external_rows) != len(external_specs):
        blockers.append("appendix external matrix count does not match frozen registry")
    domains = {
        str(row["benchmark_spec"].get("params", {}).get("metadata", {}).get("family") or row["family_id"])
        for row in external_rows
    }
    payload = {
        "status": "ready_for_review" if not blockers else "draft",
        "schema_version": "formal-external-stress-population-v1",
        "source_suite": "external_lifecycle_stress_appendix",
        "matrix_registry": None,
        "case_count": len(rows),
        "unique_matrix_count": len(matrix_groups),
        "split_counts": {"formal_evaluation": len(rows)},
        "family_group_count": len({_family_group(row) for row in rows}),
        "split_group_count": len(set(split_groups.values())),
        "rows": rows,
        "duplicate_matrix_groups": duplicate_groups,
        "split_leakage": [],
        "external_validity_summary": {
            "source_kind_counts": dict(sorted(Counter(row["source_kind"] for row in rows).items())),
            "formal_evaluation_matrix_count": len({row["matrix_sha256"] for row in external_rows}),
            "formal_evaluation_family_count": len({row["family_group"] for row in external_rows}),
            "formal_evaluation_collection_count": len(
                {row["external_collection"] for row in external_rows if row.get("external_collection")}
            ),
            "formal_evaluation_source_kinds": sorted({row["source_kind"] for row in external_rows}),
        },
        "external_validity_requirements": {
            "status": "ready_for_review",
            "minimum_formal_evaluation_matrices": 12,
            "minimum_formal_evaluation_families": 9,
            "family_definition": "prespecified external lifecycle domain/structure target",
            "required_source_kinds": ["suite_sparse"],
            "note": (
                "Appendix-only external multi-RHS stress population; disjoint from the frozen main S selection."
            ),
        },
        "appendix_design": {
            "external_m_base_count": len(external_specs),
            "q_sequence_member_count": len(sequence_specs),
            "q_sequence_family_count": len(
                {
                    str(spec.params.get("metadata", {}).get("family"))
                    for spec in sequence_specs
                }
            ),
            "external_family_labels": sorted(domains),
            "main_protocol_modified": False,
        },
        "freeze_blockers": blockers,
        "freeze_instruction": (
            "Review separately from the main protocol and freeze before any appendix provider execution."
        ),
    }
    return {**payload, "candidate_sha256": canonical_sha256(payload)}


def build_mathematical_screening_population_candidate(*, repo_root: Path) -> dict[str, Any]:
    """Build the separate, all-evaluation mathematical-screening population."""
    specs = list_suite("formal_mathematical_screening")
    rows = [_materialize_row(spec=spec, repo_root=repo_root) for spec in specs]
    split_groups = _connected_split_groups(rows)
    for index, row in enumerate(rows):
        row["split_group"] = split_groups[index]
        row["split"] = "formal_evaluation"

    matrix_groups: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        matrix_groups[row["matrix_sha256"]].append(row["workload_id"])
    duplicate_groups = [sorted(ids) for ids in matrix_groups.values() if len(ids) > 1]
    blockers = sorted({blocker for row in rows for blocker in row["freeze_blockers"]})
    generator_counts = dict(sorted(Counter(row["generator"] for row in rows).items()))
    required_generators = {
        "inconsistent_zero_row",
        "compatible_singular_laplacian",
        "compatible_singular_zero_rhs",
        "shifted_graph_laplacian",
        "zero_diagonal_nonsingular",
    }
    missing_generators = sorted(required_generators - set(generator_counts))
    if missing_generators:
        blockers.append("missing screening mechanisms: " + ", ".join(missing_generators))

    payload = {
        "status": "ready_for_review" if not blockers else "draft",
        "schema_version": "formal-mathematical-screening-population-v1",
        "source_suite": "formal_mathematical_screening",
        "matrix_registry": None,
        "case_count": len(rows),
        "unique_matrix_count": len(matrix_groups),
        "split_counts": {"formal_evaluation": len(rows)},
        "family_group_count": len({_family_group(row) for row in rows}),
        "split_group_count": len(set(split_groups.values())),
        "rows": rows,
        "duplicate_matrix_groups": duplicate_groups,
        "split_leakage": [],
        "external_validity_summary": {
            "source_kind_counts": dict(sorted(Counter(row["source_kind"] for row in rows).items())),
            "formal_evaluation_matrix_count": len(matrix_groups),
            "formal_evaluation_family_count": len({_family_group(row) for row in rows}),
            "formal_evaluation_collection_count": 0,
            "formal_evaluation_source_kinds": sorted({row["source_kind"] for row in rows}),
        },
        "external_validity_requirements": {
            "status": "not_applicable_mechanism_screening",
            "minimum_formal_evaluation_matrices": None,
            "minimum_formal_evaluation_families": None,
            "required_source_kinds": [],
            "note": "Mechanism screening is a separate correctness estimand, not external-validity evidence.",
        },
        "screening_design": {
            "separate_estimand": True,
            "generator_counts": generator_counts,
            "required_generators": sorted(required_generators),
            "reporting_rule": (
                "Report correct mathematical rejection, false rejection, and numerical success "
                "separately; never pool with general solvable-workload efficiency."
            ),
        },
        "freeze_blockers": blockers,
        "freeze_instruction": (
            "Review and freeze separately before any screening provider or solver execution."
        ),
    }
    return {**payload, "candidate_sha256": canonical_sha256(payload)}


def _artifact_path(path: Path, repo_root: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(repo_root.resolve()))
    except ValueError:
        return f"external://{resolved.name}"


def _materialize_row(*, spec: BenchmarkCaseSpec, repo_root: Path) -> dict[str, Any]:
    case = materialize_case(spec)
    metadata = case.metadata.model_dump(mode="json", exclude_none=True)
    source_kind = _source_kind(spec)
    source_uri = _source_uri(spec=spec, repo_root=repo_root)
    license_id, blockers = _license(spec=spec, source_uri=source_uri)
    family_id = str(metadata.get("family") or metadata.get("matrix_origin") or spec.generator)
    family_group = _normalized_family_group(family_id=family_id, generator=spec.generator)
    spec_payload = spec.model_dump(mode="json")
    rhs_protocol = _rhs_protocol(spec)
    rhs_generator_payload = {
        "generator": spec.generator,
        "params_without_metadata": {key: value for key, value in spec.params.items() if key != "metadata"},
        "rhs_materialization": rhs_protocol,
    }
    stored_nnz = int(case.A.nnz) if hasattr(case.A, "nnz") else int(np.asarray(case.A).size)
    numerical_nnz = (
        int(np.count_nonzero(case.A.data))
        if hasattr(case.A, "data")
        else int(np.count_nonzero(np.asarray(case.A)))
    )
    return {
        "workload_id": spec.case_id,
        "generator": spec.generator,
        "family_id": family_id,
        "family_group": family_group,
        "external_collection": _external_collection(source_uri) if source_kind in EXTERNAL_SOURCE_KINDS else None,
        "source_kind": source_kind,
        "source_uri": source_uri,
        "license_id": license_id,
        "benchmark_spec": spec_payload,
        "benchmark_spec_sha256": canonical_sha256(spec_payload),
        "matrix_sha256": sparse_matrix_fingerprint(case.A),
        "rhs_sha256": numeric_array_fingerprint(case.rhs_vector(), domain="rhs"),
        "rhs_generator_sha256": canonical_sha256(rhs_generator_payload),
        "rhs_source_kind": rhs_protocol["source_kind"],
        "rhs_protocol": rhs_protocol,
        "shape": [int(case.A.shape[0]), int(case.A.shape[1])],
        "nnz": stored_nnz,
        "stored_nnz": stored_nnz,
        "numerical_nnz": numerical_nnz,
        "nnz_semantics": "stored_entries; numerical_nnz excludes explicit numerical zeros",
        "split": None,
        "provenance_notes": [
            f"matrix_origin={metadata.get('matrix_origin', 'unspecified')}",
            f"domain={metadata.get('domain', 'unspecified')}",
        ],
        "freeze_blockers": blockers,
    }


def _external_collection(source_uri: str | None) -> str | None:
    if not source_uri:
        return None
    parts = [part for part in source_uri.rstrip("/").split("/") if part]
    return parts[-2].lower() if len(parts) >= 2 else None


def _rhs_protocol(spec: BenchmarkCaseSpec) -> dict[str, Any]:
    if spec.generator != "matrix_market":
        return {
            "source_kind": "benchmark_generator",
            "construction": "benchmark_generator_default",
            "seed": spec.params.get("seed"),
        }
    declared = str(
        spec.params.get("rhs_protocol")
        or ("provided_file" if spec.params.get("rhs_path") else "synthetic_ones")
    )
    if declared == "provided_file":
        return {
            "source_kind": "provided_file",
            "construction": "load_rhs_from_frozen_path",
            "rhs_path": str(spec.params["rhs_path"]),
        }
    if declared == "synthetic_ones":
        return {
            "source_kind": "synthetic",
            "construction": "ones_vector",
            "seed": None,
            "application_rhs_claim_allowed": False,
        }
    raise ValueError(f"unsupported rhs_protocol {declared!r} for {spec.case_id}")


def _source_uri(*, spec: BenchmarkCaseSpec, repo_root: Path) -> str | None:
    if spec.generator != "matrix_market":
        return None
    metadata = spec.params.get("metadata") if isinstance(spec.params.get("metadata"), dict) else {}
    explicit = metadata.get("source_uri") or spec.params.get("source_uri")
    if explicit:
        return str(explicit)
    raw = Path(str(spec.params.get("matrix_path", "")))
    resolved = raw if raw.is_absolute() else repo_root / raw
    try:
        return str(resolved.resolve().relative_to(repo_root.resolve()))
    except ValueError:
        return "external://" + resolved.name


def _license(*, spec: BenchmarkCaseSpec, source_uri: str | None) -> tuple[str | None, list[str]]:
    if spec.generator != "matrix_market":
        return "LicenseRef-Project-Generated", []
    metadata = spec.params.get("metadata") if isinstance(spec.params.get("metadata"), dict) else {}
    explicit = metadata.get("license_id") or spec.params.get("license_id")
    if explicit:
        return str(explicit), []
    if source_uri and "://" not in source_uri and not source_uri.startswith("external://"):
        return "LicenseRef-Project-Fixture", []
    return None, [f"license unresolved for external matrix fixture {spec.case_id}"]


def _source_kind(spec: BenchmarkCaseSpec) -> str:
    if spec.generator != "matrix_market":
        return "generated"
    metadata = spec.params.get("metadata") if isinstance(spec.params.get("metadata"), dict) else {}
    explicit = str(metadata.get("source_kind") or spec.params.get("source_kind") or "matrix_market")
    allowed = {"suite_sparse", "matrix_market", "application", "other"}
    if explicit not in allowed:
        raise ValueError(f"unsupported formal source_kind {explicit!r} for {spec.case_id}")
    return explicit


def _normalized_family_group(*, family_id: str, generator: str) -> str:
    family = family_id.strip().lower().replace(" ", "_")
    return f"{generator}:{family}"


def _family_group(row: dict[str, Any]) -> str:
    return str(row["family_group"])


def _split_for_group(group: str) -> str:
    bucket = int(canonical_sha256({"split_group": group})[:8], 16) % 100
    for split, upper in SPLIT_THRESHOLDS:
        if bucket < upper:
            return split
    raise AssertionError("unreachable split bucket")


def _connected_split_groups(rows: list[dict[str, Any]]) -> dict[int, str]:
    """Join entries sharing either a family or a matrix into indivisible split groups."""
    parents = list(range(len(rows)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parents[max(left_root, right_root)] = min(left_root, right_root)

    first_by_family: dict[str, int] = {}
    first_by_matrix: dict[str, int] = {}
    for index, row in enumerate(rows):
        for table, value in (
            (first_by_family, _family_group(row)),
            (first_by_matrix, str(row["matrix_sha256"])),
        ):
            if value in table:
                union(index, table[value])
            else:
                table[value] = index

    members: dict[int, list[int]] = defaultdict(list)
    for index in range(len(rows)):
        members[find(index)].append(index)
    group_names = {
        root: canonical_sha256(
            {
                "families": sorted({_family_group(rows[index]) for index in indices}),
                "matrices": sorted({str(rows[index]["matrix_sha256"]) for index in indices}),
            }
        )
        for root, indices in members.items()
    }
    return {index: group_names[find(index)] for index in range(len(rows))}


def _split_leakage(rows: list[dict[str, Any]], *, key: str) -> list[dict[str, Any]]:
    split_by_value: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        split_by_value[str(row[key])].add(str(row["split"]))
    return [
        {"kind": key, "value": value, "splits": sorted(splits)}
        for value, splits in sorted(split_by_value.items())
        if len(splits) > 1
    ]
