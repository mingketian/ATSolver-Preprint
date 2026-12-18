"""Build an RQ4-only draft plan from a base evaluation plan and frozen corpus."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from agentic_solver.formal_protocol.campaign_plan import (
    bind_campaign_plan,
    load_campaign_plan,
)
from agentic_solver.formal_protocol.frozen_memory import (
    audit_corpus_provenance,
    load_frozen_corpus,
)
from agentic_solver.formal_protocol.population import (
    formal_population_identity_sha256,
    formal_population_violations,
)
from agentic_solver.formal_protocol.action_identity import action_execution_platform
from agentic_solver.cli.snapshot_formal_implementation import current_implementation_snapshot


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-plan", type=Path, required=True)
    parser.add_argument("--population", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plan-id", default="formal-rq4-frozen-retrieval-candidate")
    parser.add_argument("--retrieval-limit", type=int, default=4)
    args = parser.parse_args(argv)
    if args.retrieval_limit < 1:
        raise SystemExit("retrieval-limit must be positive")

    base = load_campaign_plan(args.base_plan, require_frozen=False)
    runtime_protocol_sha256 = current_implementation_snapshot()["snapshot_sha256"]
    if base.protocol_sha256 != runtime_protocol_sha256:
        raise SystemExit(
            "base plan is not bound to the current implementation; rebuild the base plan first"
        )
    rq4_workloads = []
    for item in base.workloads:
        if "RQ4" not in item.research_questions:
            continue
        rq4_workloads.append(
            item.model_copy(
                update={
                    "research_questions": ["RQ4"],
                    "fixed_action": None,
                    "placebo_public_result": None,
                    "placebo_source_provenance_sha256": None,
                    "q_rebuild_rule": None,
                }
            )
        )
    if not rq4_workloads:
        raise SystemExit("base plan contains no RQ4 workloads")

    population = json.loads(args.population.read_text(encoding="utf-8"))
    population_violations = formal_population_violations(
        population,
        allowed_statuses={"frozen"},
    )
    if population_violations:
        raise SystemExit(
            "RQ4 population violates the frozen formal schema: "
            + "; ".join(population_violations[:20])
        )
    try:
        population_sha256 = formal_population_identity_sha256(population)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    rows = {
        str(row["benchmark_spec_sha256"]): row
        for row in population.get("rows", [])
        if row.get("benchmark_spec_sha256")
    }
    used = {
        value for item in rq4_workloads for value in item.workload.provenance_sha256s
    }
    block_map = {
        value: str(rows.get(value, {}).get("split_group") or "") for value in used
    }
    if not used or any(
        value not in rows
        or rows[value].get("split") != "formal_evaluation"
        or not block_map[value]
        for value in used
    ):
        raise SystemExit("RQ4 query provenance is absent, not evaluation, or lacks split_group")

    corpus = load_frozen_corpus(args.corpus)
    query_platforms = {
        item.workload.contract.execution_platform for item in rq4_workloads
    }
    corpus_platforms = {
        action_execution_platform(card.verified_action.action)
        for card in corpus.cards
        if card.verified_action.action is not None
    }
    if len(query_platforms) != 1 or corpus_platforms != query_platforms:
        raise SystemExit(
            "RAG corpus execution platform does not exactly match the query plan; "
            "legacy cards must not be relabeled as native evidence"
        )
    evaluation_hashes = {
        key for key, row in rows.items() if row.get("split") == "formal_evaluation"
    }
    evaluation_blocks = {
        str(row["split_group"])
        for row in rows.values()
        if row.get("split") == "formal_evaluation" and row.get("split_group")
    }
    violations = audit_corpus_provenance(
        corpus,
        evaluation_provenance_sha256s=evaluation_hashes,
        evaluation_provenance_block_sha256s=evaluation_blocks,
    )
    if (
        violations
        or corpus.source_population_sha256 != population_sha256
        or corpus.source_protocol_sha256 != base.protocol_sha256
    ):
        raise SystemExit(
            "corpus/population audit failed: " + ";".join(violations or ["binding_mismatch"])
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    relative_corpus = os.path.relpath(args.corpus.resolve(), args.output.parent.resolve())
    panel = {
        **dict(base.evaluation_panel),
        "split": "formal_evaluation",
        "source_base_plan_sha256": base.plan_sha256,
        "rq4_workload_count": len(rq4_workloads),
        "rq4_selection_rule": base.evaluation_panel.get("rq4_selection_rule"),
        "rq4_provenance_block_map": dict(sorted(block_map.items())),
        "rag_protocol": {
            "card_schema_version": "atsolver.experience-card.v2",
            "corpus_schema_version": "atsolver.frozen-experience-corpus.v2",
            "promotion_policy_version": corpus.promotion_policy_version,
            "compatibility_policy_version": corpus.compatibility_policy_version,
            "ranking_policy_version": corpus.ranking_policy_version,
            "serialization_policy_version": corpus.serialization_policy_version,
            "primary_contrast": "rq4_off_vs_rq4_compatible",
            "online_updates_allowed": False,
            "matched_card_count": args.retrieval_limit,
            "execution_platform": next(iter(query_platforms)),
        },
    }
    bindings = (
        base.artifact_bindings.model_copy(
            update={"rq4_corpus_sha256": corpus.corpus_sha256}
        )
        if base.artifact_bindings is not None
        else None
    )
    candidate = bind_campaign_plan(
        base.model_copy(
            update={
                "plan_id": args.plan_id,
                "status": "draft",
                "purpose": "formal_evaluation",
                "workloads": rq4_workloads,
                "retrieval_corpus_path": relative_corpus,
                "retrieval_limit": args.retrieval_limit,
                "f2_placebo_bank_path": None,
                "f2_eligibility_rule": None,
                "retiming_repeats": None,
                "evaluation_panel": panel,
                "artifact_bindings": bindings,
                "plan_sha256": None,
            }
        )
    )
    args.output.write_text(candidate.model_dump_json(indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "plan_sha256": candidate.plan_sha256,
                "protocol_sha256": candidate.protocol_sha256,
                "corpus_sha256": corpus.corpus_sha256,
                "rq4_workloads": len(rq4_workloads),
                "status": "draft_requires_sealing",
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
