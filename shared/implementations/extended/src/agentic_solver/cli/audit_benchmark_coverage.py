"""Audit independent benchmark coverage and planned appendix gap closure."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.schemas import FormalCampaignPlan
from agentic_solver.matrix_cases.suitesparse_selection import load_selection_manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--population", type=Path, required=True)
    parser.add_argument("--evaluation-plan", type=Path, required=True)
    parser.add_argument("--main-external-selection", type=Path, required=True)
    parser.add_argument("--appendix-selection", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    population = json.loads(args.population.read_text(encoding="utf-8"))
    plan = FormalCampaignPlan.model_validate_json(args.evaluation_plan.read_text(encoding="utf-8"))
    main_external = load_selection_manifest(args.main_external_selection)
    appendix = load_selection_manifest(args.appendix_selection) if args.appendix_selection else None
    rows = list(population.get("rows", []))
    row_by_provenance = {str(row["benchmark_spec_sha256"]): row for row in rows}

    regime_counts = Counter(item.workload.contract.regime for item in plan.workloads)
    m_plans = [item for item in plan.workloads if item.workload.contract.regime == "M"]
    q_plans = [item for item in plan.workloads if item.workload.contract.regime == "Q"]
    m_provenance = {
        provenance for item in m_plans for provenance in item.workload.provenance_sha256s
    }
    m_rows = [row_by_provenance[value] for value in sorted(m_provenance) if value in row_by_provenance]
    generated_eval = [
        row for row in rows if row.get("split") == "formal_evaluation" and row.get("source_kind") == "generated"
    ]
    formal_external_rows = [
        row
        for row in rows
        if row.get("split") == "formal_evaluation"
        and row.get("source_kind") in {"suite_sparse", "application"}
    ]
    appendix_candidates = list(appendix.candidates) if appendix else []
    payload = {
        "status": "gap_closure_planned" if appendix else "gaps_detected",
        "count_semantics": {
            "population_entries": int(population["case_count"]),
            "unique_matrices": int(population["unique_matrix_count"]),
            "family_groups": int(population["family_group_count"]),
            "evaluation_workload_descriptors": len(plan.workloads),
            "note": "case IDs, unique matrices, workload descriptors, and campaign assignments are not interchangeable",
        },
        "main_panel": {
            "regime_counts": dict(sorted(regime_counts.items())),
            "external_s_matrix_count": len(
                {str(row["matrix_sha256"]) for row in formal_external_rows}
            ),
            "metadata_stratified_external_selection_count": len(main_external.candidates),
            "external_s_domain_counts": dict(
                sorted(Counter(item.stratum for item in main_external.candidates).items())
            ),
            "external_s_structure_counts": dict(
                sorted(Counter(item.structure_label for item in main_external.candidates).items())
            ),
            "external_s_size_tier_counts": dict(
                sorted(Counter(item.size_tier for item in main_external.candidates).items())
            ),
            "external_s_n_range": _range(item.n_rows for item in main_external.candidates),
            "external_s_numerical_nnz_range": _range(
                item.numerical_nnz for item in main_external.candidates
            ),
            "generated_failure_mechanism_counts": dict(
                sorted(Counter(str(row["benchmark_spec"]["generator"]) for row in generated_eval).items())
            ),
            "m_base_matrix_count": len(m_rows),
            "m_external_base_count": sum(row.get("source_kind") == "suite_sparse" for row in m_rows),
            "m_rhs_counts": sorted({item.workload.contract.rhs_count for item in m_plans}),
            "q_sequence_family_count": len(q_plans),
            "q_system_counts": sorted({item.workload.contract.system_count for item in q_plans}),
        },
        "documented_gaps": [
            "main RQ3-M base matrices are generated rather than external application matrices",
            "main RQ3-Q contains six generated sequence families and does not justify general-simulation coverage",
            "cross-matrix preconditioner reuse and Krylov recycling remain unimplemented and unclaimed",
        ],
        "appendix_candidate": {
            "main_protocol_modified": False,
            "selected_before_appendix_execution": appendix is not None,
            "external_m_base_count": len(appendix_candidates),
            "domain_count": len({item.stratum for item in appendix_candidates}),
            "domain_counts": dict(sorted(Counter(item.stratum for item in appendix_candidates).items())),
            "structure_counts": dict(
                sorted(Counter(item.structure_label for item in appendix_candidates).items())
            ),
            "n_range": _range(item.n_rows for item in appendix_candidates),
            "numerical_nnz_range": _range(item.numerical_nnz for item in appendix_candidates),
            "planned_m_rhs_counts": [2, 4, 8, 16, 32],
            "planned_additional_q_sequence_families": 4,
            "combined_m_base_matrix_count": len(m_rows) + len(appendix_candidates),
            "combined_q_sequence_family_count": len(q_plans) + 4,
            "reporting_rule": "appendix results remain separate from frozen main confirmatory estimands",
        },
        "release_gates": [
            "finish the frozen main campaign without benchmark changes",
            "download and checksum every appendix external matrix",
            "freeze an appendix-only registry, population, contracts, arms, and campaign plan",
            "pass leakage, provenance, action-domain, verifier, timeout, RAM, and provider-accounting preflight",
            "run appendix live only after main timing-sensitive execution completes",
            "retime feasible policies in fresh workers and report all failures",
        ],
    }
    payload["audit_sha256"] = canonical_sha256(payload)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "benchmark_coverage_audit.json"
    md_path = args.output_dir / "BENCHMARK_COVERAGE_AUDIT.md"
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_path.write_text(_markdown(payload), encoding="utf-8")
    print(json.dumps({"json": str(json_path), "markdown": str(md_path), **payload}, indent=2, sort_keys=True))
    return 0


def _range(values) -> list[int | None]:
    materialized = [int(value) for value in values]
    return [min(materialized), max(materialized)] if materialized else [None, None]


def _markdown(payload: dict) -> str:
    count = payload["count_semantics"]
    main = payload["main_panel"]
    appendix = payload["appendix_candidate"]
    return "\n".join(
        [
            "# Benchmark Coverage Audit",
            "",
            f"- Status: **{payload['status']}**",
            f"- Audit SHA-256: `{payload['audit_sha256']}`",
            f"- Population: {count['population_entries']} entries / {count['unique_matrices']} unique matrices / {count['family_groups']} family groups",
            f"- Main descriptors: {count['evaluation_workload_descriptors']} with regimes `{main['regime_counts']}`",
            f"- External S: {main['external_s_matrix_count']} matrices; domains `{main['external_s_domain_counts']}`",
            f"- Metadata-stratified external selection: {main['metadata_stratified_external_selection_count']} matrices; the remaining external rows are small integration holdouts",
            f"- External S structures: `{main['external_s_structure_counts']}`",
            f"- External S n range: `{main['external_s_n_range']}`; nnz range: `{main['external_s_numerical_nnz_range']}`",
            f"- Main M: {main['m_base_matrix_count']} bases, {main['m_external_base_count']} external, RHS `{main['m_rhs_counts']}`",
            f"- Main Q: {main['q_sequence_family_count']} families, system counts `{main['q_system_counts']}`",
            "",
            "## Documented Gaps",
            "",
            *(f"- {item}" for item in payload["documented_gaps"]),
            "",
            "## Prespecified Appendix Gap Closure",
            "",
            f"- External M additions: {appendix['external_m_base_count']} matrices across {appendix['domain_count']} domains",
            f"- Added structures: `{appendix['structure_counts']}`",
            f"- Added n range: `{appendix['n_range']}`; nnz range: `{appendix['numerical_nnz_range']}`",
            f"- Combined M bases after appendix: {appendix['combined_m_base_matrix_count']}",
            f"- Combined Q families after appendix: {appendix['combined_q_sequence_family_count']}",
            "- The frozen main protocol is unchanged; appendix estimates are reported separately.",
            "",
            "## Release Gates",
            "",
            *(f"- {item}" for item in payload["release_gates"]),
            "",
        ]
    )


if __name__ == "__main__":
    raise SystemExit(main())
