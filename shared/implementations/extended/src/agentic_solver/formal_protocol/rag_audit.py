"""Provider-free audit for frozen RAG corpus, query plans, and matched contexts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agentic_solver.benchmark.cases import materialize_case
from agentic_solver.formal_protocol.campaign_plan import (
    load_campaign_plan,
    verify_campaign_plan,
)
from agentic_solver.formal_protocol.frozen_memory import (
    audit_corpus_provenance,
    load_frozen_corpus,
    select_frozen_experience_with_audit,
)
from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.population import (
    formal_population_identity_sha256,
    formal_population_violations,
)
from agentic_solver.formal_protocol.projector import project_workload_card
from agentic_solver.profiling.matrix_profile import profile_matrix


def audit_formal_rag_artifacts(
    *,
    corpus_path: Path,
    population_path: Path,
    plan_path: Path | None = None,
) -> dict[str, Any]:
    """Return a self-hashed audit without provider calls or corpus mutation."""
    checks: list[dict[str, Any]] = []
    population = json.loads(population_path.read_text(encoding="utf-8"))
    population_violations = formal_population_violations(
        population,
        allowed_statuses={"pass", "ready_for_review", "frozen"},
    )
    _check(
        checks,
        "population_schema",
        not population_violations,
        ";".join(population_violations[:20]) or "pass",
    )
    try:
        population_sha256 = formal_population_identity_sha256(population)
    except ValueError as exc:
        population_sha256 = ""
        _check(checks, "population_hash", False, str(exc))
    else:
        _check(checks, "population_hash", True, population_sha256)
    corpus = load_frozen_corpus(corpus_path)
    _check(
        checks,
        "corpus_population_binding",
        corpus.source_population_sha256 == population_sha256,
        f"corpus={corpus.source_population_sha256}, population={population_sha256}",
    )
    evaluation_hashes = {
        str(row["benchmark_spec_sha256"])
        for row in population.get("rows", [])
        if row.get("split") == "formal_evaluation"
        and row.get("benchmark_spec_sha256")
    }
    evaluation_blocks = {
        str(row["split_group"])
        for row in population.get("rows", [])
        if row.get("split") == "formal_evaluation" and row.get("split_group")
    }
    provenance_violations = audit_corpus_provenance(
        corpus,
        evaluation_provenance_sha256s=evaluation_hashes,
        evaluation_provenance_block_sha256s=evaluation_blocks,
    )
    _check(
        checks,
        "corpus_provenance_and_evidence",
        not provenance_violations,
        ";".join(provenance_violations) or "pass",
    )

    query_audits: list[dict[str, Any]] = []
    if plan_path is not None:
        plan = load_campaign_plan(plan_path, require_frozen=False)
        _check(checks, "plan_hash", verify_campaign_plan(plan), str(plan.plan_sha256))
        _check(
            checks,
            "corpus_plan_implementation_binding",
            corpus.source_protocol_sha256 == plan.protocol_sha256,
            f"corpus={corpus.source_protocol_sha256}, plan={plan.protocol_sha256}",
        )
        rq4_items = [
            item for item in plan.workloads if "RQ4" in item.research_questions
        ]
        _check(checks, "rq4_query_set_nonempty", bool(rq4_items), str(len(rq4_items)))
        block_map = {
            str(key): str(value)
            for key, value in dict(
                plan.evaluation_panel.get("rq4_provenance_block_map") or {}
            ).items()
        }
        for item in rq4_items:
            workload = item.workload
            case = materialize_case(workload.case_specs[0])
            query = project_workload_card(
                profile=profile_matrix(case),
                constraint_metadata=[case.metadata],
                contract=workload.contract,
                remaining_proposals=workload.contract.proposal_budget,
                remaining_executions=workload.contract.trusted_execution_budget,
            )
            compatible, compatible_ids, compatible_audit = (
                select_frozen_experience_with_audit(
                    corpus=corpus,
                    query=query,
                    condition="compatible",
                    limit=plan.retrieval_limit,
                    seed=plan.analysis_seed,
                )
            )
            query_blocks = {
                block_map[value]
                for value in workload.provenance_sha256s
                if value in block_map
            }
            query_ok = (
                len(compatible) == plan.retrieval_limit
                and len(query_blocks) == len(set(workload.provenance_sha256s))
            )
            query_audits.append(
                {
                    "anonymous_query": canonical_sha256(
                        {"workload_id": workload.workload_id}
                    )[:16],
                    "passed": query_ok,
                    "compatible": _public_selection_summary(compatible_audit),
                }
            )
        _check(
            checks,
            "rq4_query_retrieval",
            bool(query_audits) and all(row["passed"] for row in query_audits),
            f"passed={sum(row['passed'] for row in query_audits)}/{len(query_audits)}",
        )

    payload = {
        "schema_version": "atsolver.formal-rag-audit.v1",
        "status": "pass" if checks and all(row["passed"] for row in checks) else "fail",
        "corpus_sha256": corpus.corpus_sha256,
        "population_sha256": population_sha256,
        "plan_path_supplied": plan_path is not None,
        "checks": checks,
        "query_audits": query_audits,
    }
    return {**payload, "audit_sha256": canonical_sha256(payload)}


def _public_selection_summary(audit: dict[str, Any]) -> dict[str, Any]:
    return {
        key: audit.get(key)
        for key in (
            "condition",
            "requested_limit",
            "corpus_card_count",
            "eligible_card_count",
            "excluded_card_count",
            "excluded_reason_counts",
            "selected_match_scores",
        )
    }


def _check(
    checks: list[dict[str, Any]], check_id: str, passed: bool, detail: str
) -> None:
    checks.append({"check_id": check_id, "passed": bool(passed), "detail": detail})
