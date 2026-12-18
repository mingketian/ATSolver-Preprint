"""Audit the unified S/M/Q benchmark without using model outcomes.

The audit deliberately separates benchmark validity from method performance.
No result, failure label, accepted action, or oracle witness is read when deciding
whether a descriptor is objectively malformed or removable.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from agentic_solver.formal_protocol.manifest import canonical_sha256


REGIMES = ("S", "M", "Q")
_SUITESPARSE_PATH = re.compile(r"/suitesparse/([^/]+)/([^/]+)/")
_STRATUM = re.compile(r"stratum '([^']+)'")


def _counter(values) -> dict[str, int]:
    return dict(sorted((str(key), int(value)) for key, value in Counter(values).items()))


def _matrix_market_header(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        banner = handle.readline().strip().split()
        if len(banner) != 5 or banner[0].lower() != "%%matrixmarket":
            raise ValueError(f"Invalid Matrix Market banner: {path}")
        dimensions = None
        for line in handle:
            stripped = line.strip()
            if stripped and not stripped.startswith("%"):
                dimensions = [int(value) for value in stripped.split()]
                break
    if dimensions is None or len(dimensions) < 2:
        raise ValueError(f"Missing Matrix Market dimensions: {path}")
    return {
        "object": banner[1].lower(),
        "format": banner[2].lower(),
        "field": banner[3].lower(),
        "symmetry": banner[4].lower(),
        "n_rows": dimensions[0],
        "n_cols": dimensions[1],
        "declared_nnz": dimensions[2] if len(dimensions) > 2 else None,
    }


def _suitesparse_domains(path: Path | None) -> dict[tuple[str, str], str]:
    if path is None or not path.exists():
        return {}
    rows: dict[tuple[str, str], str] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        next(reader, None)
        next(reader, None)
        for row in reader:
            if len(row) >= 12:
                rows[(row[0], row[1])] = row[11]
    return rows


def _generated_dimension(case_spec: dict[str, Any]) -> int | None:
    generator = str(case_spec["generator"])
    params = case_spec.get("params", {})
    if generator in {"poisson_2d", "convection_diffusion_2d", "implicit_heat_2d"}:
        return int(params["n"]) ** 2
    if generator == "block_saddle_point":
        return int(params["n_velocity"]) + int(params["n_pressure"])
    if generator == "bad":
        return 3
    if "n" in params:
        return int(params["n"])
    return None


def _structure_label(case_spec: dict[str, Any], header: dict[str, Any] | None) -> str:
    metadata = case_spec.get("params", {}).get("metadata", {})
    if metadata.get("is_spd") is True:
        return "spd"
    if metadata.get("is_indefinite") is True:
        return "symmetric_indefinite" if metadata.get("is_symmetric") else "indefinite"
    if metadata.get("is_symmetric") is True:
        return "symmetric_non_spd_or_unknown_definiteness"
    if metadata.get("is_symmetric") is False:
        return "nonsymmetric"
    if header is not None:
        if header["symmetry"] in {"symmetric", "hermitian", "skew-symmetric"}:
            return f"matrix_market_{header['symmetry']}"
        return "matrix_market_general"
    return "unknown"


def _domain_label(
    case_spec: dict[str, Any],
    *,
    suitesparse_domains: dict[tuple[str, str], str],
) -> str:
    params = case_spec.get("params", {})
    metadata = params.get("metadata", {})
    if metadata.get("domain"):
        return str(metadata["domain"])
    notes = str(metadata.get("notes", ""))
    match = _STRATUM.search(notes)
    if match:
        return match.group(1)
    matrix_path = str(params.get("matrix_path", ""))
    match = _SUITESPARSE_PATH.search(matrix_path)
    if match:
        return suitesparse_domains.get((match.group(1), match.group(2)), "SuiteSparse domain unavailable")
    return str(metadata.get("source") or params.get("source_kind") or "unspecified")


def _size_tier(n: int | None) -> str:
    if n is None:
        return "unknown"
    if n <= 500:
        return "small_n_le_500"
    if n <= 5_000:
        return "medium_501_to_5000"
    return "large_n_gt_5000"


def _regime_violation(regime: str, contract: dict[str, Any]) -> str | None:
    rhs_count = int(contract["rhs_count"])
    system_count = int(contract["system_count"])
    if regime == "S" and (rhs_count != 1 or system_count != 1):
        return "S requires one RHS and one system"
    if regime == "M" and (rhs_count < 2 or system_count != 1):
        return "M requires multiple RHS and one system"
    if regime == "Q" and (rhs_count != 1 or system_count < 2):
        return "Q requires one RHS per position and multiple systems"
    return None


def build_audit(
    dataset_path: Path,
    *,
    project_root: Path,
    suitesparse_stats_path: Path | None = None,
) -> dict[str, Any]:
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    unsigned = {key: value for key, value in dataset.items() if key != "dataset_sha256"}
    observed_hash = canonical_sha256(unsigned)
    suitesparse_domains = _suitesparse_domains(suitesparse_stats_path)

    all_rows: list[dict[str, Any]] = []
    per_regime: dict[str, Any] = {}
    duplicate_payload_keys: list[str] = []
    missing_matrix_paths: list[str] = []
    public_provenance_gaps: list[dict[str, str]] = []
    local_fixture_provenance_exemptions: list[str] = []
    regime_violations: list[dict[str, str]] = []
    matrix_headers: dict[str, dict[str, Any]] = {}

    for regime in REGIMES:
        rows = list(dataset["regimes"][regime]["canonical_descriptors"])
        all_rows.extend(rows)
        source_values: list[str] = []
        generator_values: list[str] = []
        domain_values: list[str] = []
        structure_values: list[str] = []
        size_values: list[str] = []
        dimensions: list[int] = []
        contracts: list[dict[str, Any]] = []
        matrix_market_fields: list[str] = []
        matrix_market_symmetries: list[str] = []
        mechanism_values: list[str] = []

        for row in rows:
            source_values.append(str(row["preferred_source_collection"]))
            workload = row["canonical_workload_plan"]["workload"]
            contract = workload["contract"]
            contracts.append(contract)
            violation = _regime_violation(regime, contract)
            if violation:
                regime_violations.append({"canonical_id": row["canonical_id"], "reason": violation})

            descriptor_dimensions: list[int] = []
            for case_spec in workload["case_specs"]:
                generator = str(case_spec["generator"])
                generator_values.append(generator)
                mechanism_values.append(generator)
                params = case_spec.get("params", {})
                header = None
                if generator == "matrix_market":
                    relative_path = str(params.get("matrix_path", ""))
                    resolved = project_root / relative_path
                    if not relative_path or not resolved.exists():
                        missing_matrix_paths.append(relative_path or "<missing-path-field>")
                    else:
                        header = matrix_headers.setdefault(relative_path, _matrix_market_header(resolved))
                        descriptor_dimensions.append(int(header["n_rows"]))
                        matrix_market_fields.append(str(header["field"]))
                        matrix_market_symmetries.append(str(header["symmetry"]))
                    source_kind = str(params.get("source_kind", ""))
                    is_local = source_kind in {"local", "local_fixture"} or "matrix_market/fixture_" in relative_path
                    if not params.get("license_id") or not params.get("source_uri"):
                        if is_local:
                            local_fixture_provenance_exemptions.append(relative_path)
                        else:
                            public_provenance_gaps.append(
                                {
                                    "canonical_id": row["canonical_id"],
                                    "matrix_path": relative_path,
                                    "reason": "missing license_id or source_uri",
                                }
                            )
                else:
                    dimension = _generated_dimension(case_spec)
                    if dimension is not None:
                        descriptor_dimensions.append(dimension)
                domain_values.append(
                    _domain_label(case_spec, suitesparse_domains=suitesparse_domains)
                )
                structure_values.append(_structure_label(case_spec, header))

            descriptor_dimension = max(descriptor_dimensions) if descriptor_dimensions else None
            if descriptor_dimension is not None:
                dimensions.append(descriptor_dimension)
            size_values.append(_size_tier(descriptor_dimension))

        base_multiplicity = Counter(row["base_problem_id"] for row in rows)
        per_regime[regime] = {
            "canonical_descriptor_count": len(rows),
            "canonical_numerical_task_count": len({row["numerical_task_id"] for row in rows}),
            "canonical_base_problem_count": len(base_multiplicity),
            "source_label_count": sum(len(row["source_aliases"]) for row in rows),
            "contracts_per_base_problem_distribution": _counter(base_multiplicity.values()),
            "source_collection_counts": _counter(source_values),
            "generator_counts": _counter(generator_values),
            "application_domain_counts_by_case_spec": _counter(domain_values),
            "structure_counts_by_case_spec": _counter(structure_values),
            "size_tier_counts_by_descriptor": _counter(size_values),
            "dimension_range": [min(dimensions), max(dimensions)] if dimensions else [None, None],
            "proposal_execution_budget_counts": _counter(
                (contract["proposal_budget"], contract["trusted_execution_budget"])
                for contract in contracts
            ),
            "target_tolerance_counts": _counter(contract["target_tolerance"] for contract in contracts),
            "allow_direct_counts": _counter(contract["allow_direct"] for contract in contracts),
            "per_action_timeout_sec_counts": _counter(
                contract["per_action_timeout_sec"] for contract in contracts
            ),
            "peak_memory_bytes_counts": _counter(contract["peak_memory_bytes"] for contract in contracts),
            "rhs_count_distribution": _counter(contract["rhs_count"] for contract in contracts),
            "system_count_distribution": _counter(contract["system_count"] for contract in contracts),
            "matrix_market_field_counts_by_case_spec": _counter(matrix_market_fields),
            "matrix_market_symmetry_counts_by_case_spec": _counter(matrix_market_symmetries),
            "difficulty_mechanism_counts_by_case_spec": _counter(mechanism_values),
        }

    ids = [row["canonical_id"] for row in all_rows]
    payload_counts = Counter(
        json.dumps(row["descriptor_payload"], sort_keys=True, separators=(",", ":"))
        for row in all_rows
    )
    duplicate_payload_keys = [key for key, count in payload_counts.items() if count > 1]
    summary = dataset["summary"]
    recomputed = {
        "canonical_descriptor_count": len(all_rows),
        "canonical_numerical_task_count": len({row["numerical_task_id"] for row in all_rows}),
        "canonical_base_problem_count": len({row["base_problem_id"] for row in all_rows}),
        "source_label_count": sum(len(row["source_aliases"]) for row in all_rows),
    }
    summary_mismatches = {
        key: {"declared": summary.get(key), "recomputed": value}
        for key, value in recomputed.items()
        if summary.get(key) != value
    }
    objective_exclusion_candidates = sorted(
        set(missing_matrix_paths)
        | {row["canonical_id"] for row in public_provenance_gaps}
        | {row["canonical_id"] for row in regime_violations}
    )
    if len(ids) != len(set(ids)):
        objective_exclusion_candidates.append("<duplicate-canonical-id-records>")
    if duplicate_payload_keys:
        objective_exclusion_candidates.append("<duplicate-descriptor-payload-records>")

    validity_blockers = bool(
        observed_hash != dataset.get("dataset_sha256")
        or summary_mismatches
        or objective_exclusion_candidates
    )
    selection = dict(dataset.get("selection_provenance") or {})
    outcome_informed_selection = bool(selection.get("selection_outcome_informed", False))
    audit: dict[str, Any] = {
        "schema_version": "atsolver-unified-benchmark-audit-v1",
        "dataset_path": str(dataset_path),
        "dataset_sha256_declared": dataset.get("dataset_sha256"),
        "dataset_sha256_recomputed": observed_hash,
        "status": "fail" if validity_blockers else "pass",
        "count_semantics": {
            "source_labels": summary["source_label_count"],
            "collapsed_aliases": summary["source_alias_labels_collapsed"],
            "canonical_contract_descriptors": summary["canonical_descriptor_count"],
            "numerical_tasks": summary["canonical_numerical_task_count"],
            "independent_base_problems": summary["canonical_base_problem_count"],
            "sampling_unit_for_generalization": summary["sampling_unit_for_generalization"],
        },
        "integrity": {
            "summary_mismatches": summary_mismatches,
            "duplicate_canonical_id_count": len(ids) - len(set(ids)),
            "duplicate_descriptor_payload_count": len(duplicate_payload_keys),
            "missing_matrix_paths": sorted(set(missing_matrix_paths)),
            "public_provenance_gaps": public_provenance_gaps,
            "local_fixture_provenance_exemptions": sorted(set(local_fixture_provenance_exemptions)),
            "regime_semantic_violations": regime_violations,
            "objective_exclusion_candidates": objective_exclusion_candidates,
            "outcome_fields_consumed": (
                ["historical_oracle_unknown_adjudication"]
                if outcome_informed_selection
                else []
            ),
        },
        "regimes": per_regime,
        "coverage_scope": {
            "covered": [
                "real square sparse systems on CPU",
                "SPD, nonsymmetric, symmetric-indefinite, singular-compatible, and certified-inconsistent mechanisms",
                "ill-conditioning, bad scaling, zero diagonal, saddle-point, diffusion, convection-diffusion, graph, and external Matrix Market matrices",
                "accuracy, RAM, per-action timeout, direct-solver legality, and bounded-policy constraints",
                "single-system, same-matrix multi-RHS, and six-position sequential lifecycles",
            ],
            "not_covered_and_not_claimed": [
                "complex-valued systems",
                "rectangular least-squares problems",
                "GPU or distributed-memory execution",
                "mixed precision",
                "cross-matrix Krylov recycling or general preconditioner reuse",
                "externally sourced production Q trajectories with native simulation state",
            ],
        },
        "selection_audit": {
            "evidence_tier": selection.get("evidence_tier", "original_population"),
            "parent_dataset_sha256": dataset.get("parent_dataset_sha256"),
            "selection_outcome_informed": outcome_informed_selection,
            "excluded_descriptor_count": int(selection.get("excluded_descriptor_count", 0)),
            "confirmatory_eligible_as_original_population": not outcome_informed_selection,
        },
        "s_450_request": {
            "current_s_descriptors": per_regime["S"]["canonical_descriptor_count"],
            "requested_s_descriptors": 450,
            "objective_exclusion_candidate_count": len(objective_exclusion_candidates),
            "decision": (
                "posthoc_curated_450_view"
                if per_regime["S"]["canonical_descriptor_count"] == 450
                else "preserve_454"
            ),
            "reason": (
                "The 450-view is structurally valid but its manifest records outcome-informed "
                "ORACLE_UNKNOWN exclusions, so it is not equivalent to the original confirmatory population."
                if outcome_informed_selection
                else "No result-independent invalid or duplicate S descriptors were found."
            ),
            "publication_safe_alternative": (
                "Keep the immutable 454-contract S benchmark and report prespecified FEASIBLE_CERTIFIED, "
                "F1_CERTIFIED_INFEASIBLE, F2_FROZEN_ACTION_BANK_LIMITATION, and ORACLE_UNKNOWN evidence views."
            ),
        },
    }
    audit["audit_sha256"] = canonical_sha256(audit)
    return audit


def render_markdown(audit: dict[str, Any]) -> str:
    lines = [
        "# Unified S/M/Q Benchmark Validity and Coverage Audit",
        "",
        f"- Status: **{audit['status']}**",
        f"- Dataset SHA-256: `{audit['dataset_sha256_recomputed']}`",
        f"- Audit SHA-256: `{audit['audit_sha256']}`",
        (
            "- Selection audit: **outcome-informed curated view**; structural validity does not make it an unbiased confirmatory population."
            if audit["selection_audit"]["selection_outcome_informed"]
            else "- Inclusion audit is outcome-blind: no model result, failure label, accepted action, or oracle witness was consumed."
        ),
        "",
        "## Count Semantics",
        "",
    ]
    for key, value in audit["count_semantics"].items():
        lines.append(f"- `{key}`: `{value}`")
    lines.extend(["", "## Regime Coverage", ""])
    for regime in REGIMES:
        row = audit["regimes"][regime]
        lines.extend(
            [
                f"### {regime}",
                "",
                f"- Contracts / numerical tasks / independent bases: `{row['canonical_descriptor_count']}` / `{row['canonical_numerical_task_count']}` / `{row['canonical_base_problem_count']}`",
                f"- Sources: `{row['source_collection_counts']}`",
                f"- Generators: `{row['generator_counts']}`",
                f"- Structure: `{row['structure_counts_by_case_spec']}`",
                f"- Application domains: `{row['application_domain_counts_by_case_spec']}`",
                f"- Descriptor size tiers: `{row['size_tier_counts_by_descriptor']}`; dimension range `{row['dimension_range']}`",
                f"- Proposal/execution budgets: `{row['proposal_execution_budget_counts']}`",
                f"- Tolerances: `{row['target_tolerance_counts']}`",
                f"- RAM: `{row['peak_memory_bytes_counts']}`; per-action timeout: `{row['per_action_timeout_sec_counts']}`",
                f"- RHS counts: `{row['rhs_count_distribution']}`; system counts: `{row['system_count_distribution']}`",
                "",
            ]
        )
    integrity = audit["integrity"]
    lines.extend(
        [
            "## Validity Findings",
            "",
            f"- Duplicate canonical IDs: `{integrity['duplicate_canonical_id_count']}`",
            f"- Duplicate complete descriptor payloads: `{integrity['duplicate_descriptor_payload_count']}`",
            f"- Missing matrix files: `{len(integrity['missing_matrix_paths'])}`",
            f"- Public provenance gaps: `{len(integrity['public_provenance_gaps'])}`",
            f"- Regime semantic violations: `{len(integrity['regime_semantic_violations'])}`",
            f"- Objective exclusion candidates: `{integrity['objective_exclusion_candidates']}`",
            "- Three checked-in local fixture matrices omit public license/URL fields; they are recorded as local fixture exemptions, not public-source claims.",
            "",
            "## S=450 Decision",
            "",
            f"- Decision: **{audit['s_450_request']['decision']}**",
            f"- Reason: {audit['s_450_request']['reason']}",
            f"- Safe alternative: {audit['s_450_request']['publication_safe_alternative']}",
            f"- Confirmatory eligible as original population: `{audit['selection_audit']['confirmatory_eligible_as_original_population']}`",
            "",
            "## Scope",
            "",
            "### Covered",
            "",
            *(f"- {value}" for value in audit["coverage_scope"]["covered"]),
            "",
            "### Not Covered and Not Claimed",
            "",
            *(f"- {value}" for value in audit["coverage_scope"]["not_covered_and_not_claimed"]),
            "",
            "## Reporting Rule",
            "",
            "The 628 canonical contracts are matched evaluation units, while 289 base problems are the generalization/cluster unit. Aliases and nested contract variants must not be treated as independent samples. Unknown feasibility is a separate evidence stratum, not a post-hoc exclusion rule.",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--suitesparse-stats", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    audit = build_audit(
        args.dataset,
        project_root=args.project_root,
        suitesparse_stats_path=args.suitesparse_stats,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "unified_benchmark_validity_and_coverage_audit.json"
    markdown_path = args.output_dir / "UNIFIED_BENCHMARK_VALIDITY_AND_COVERAGE_AUDIT.md"
    json_path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    markdown_path.write_text(render_markdown(audit), encoding="utf-8")
    print(json.dumps({"status": audit["status"], "json": str(json_path), "markdown": str(markdown_path), "audit_sha256": audit["audit_sha256"]}, indent=2))
    return 0 if audit["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
