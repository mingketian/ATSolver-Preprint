"""Deterministic, leakage-audited context construction for contribution C4."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from agentic_solver.benchmark.cases import materialize_case
from agentic_solver.formal_protocol.campaign_plan import bind_campaign_plan
from agentic_solver.formal_protocol.frozen_memory import (
    audit_corpus_provenance,
    canonical_context_bytes,
    load_frozen_corpus,
    select_frozen_experience_with_audit,
)
from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.projector import (
    assert_identity_free,
    project_workload_card,
)
from agentic_solver.formal_protocol.schemas import FormalCampaignPlan, FormalWorkload
from agentic_solver.profiling.matrix_profile import profile_matrix

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_TOKEN = re.compile(r"[a-z][a-z0-9_+-]*")


def build_c4_contexts(
    *,
    plan: FormalCampaignPlan,
    workload: FormalWorkload,
    plan_path: Path,
    seed: int,
) -> tuple[dict[str, list[dict[str, Any]] | None], dict[str, Any]]:
    """Build the four original C4 arms plus one supporting length control.

    The full evaluation population is excluded from the experience corpus at
    family granularity.  Knowledge and static control contexts are padded to
    exactly the same canonical UTF-8 byte length; only their information
    content differs.  The knowledge+experience arm adds compatible measured
    cards from the already-frozen, read-only development corpus.
    """

    if plan.evaluation_panel.get("comparison_protocol") != "c4_retrieval_channels_v1":
        raise ValueError("C4 context construction requires c4_retrieval_channels_v1")
    panel = plan.evaluation_panel
    knowledge_meta = dict(panel.get("knowledge_base") or {})
    knowledge_path = _resolve_bound_path(
        str(knowledge_meta.get("path") or ""), plan_path=plan_path
    )
    static_path = _resolve_bound_path(
        str(panel.get("static_text_path") or ""), plan_path=plan_path
    )
    knowledge_payload = _load_knowledge(knowledge_path)
    static_payload = _load_static_control(static_path)
    if canonical_sha256(knowledge_payload) != panel.get("knowledge_base_sha256"):
        raise ValueError("C4 knowledge-base hash does not match the plan")
    if canonical_sha256(static_payload) != panel.get("static_text_sha256"):
        raise ValueError("C4 static-control hash does not match the plan")

    case = materialize_case(workload.case_specs[0])
    query = project_workload_card(
        profile=profile_matrix(case),
        constraint_metadata=[case.metadata],
        contract=workload.contract,
        remaining_proposals=workload.contract.proposal_budget,
        remaining_executions=workload.contract.trusted_execution_budget,
    )
    knowledge_limit = int(panel.get("knowledge_retrieval_limit") or 3)
    knowledge_cards, knowledge_audit = _retrieve_knowledge(
        payload=knowledge_payload,
        query=query.model_dump(mode="json"),
        limit=knowledge_limit,
    )
    static_cards = [dict(card) for card in static_payload["cards"]]
    if len(static_cards) != len(knowledge_cards):
        raise ValueError(
            "C4 static control must have the same card count as knowledge retrieval"
        )
    target_bytes = int(panel.get("static_text_target_bytes") or 4096)
    knowledge_cards = _pad_context(knowledge_cards, target_bytes=target_bytes)
    static_cards = _pad_context(static_cards, target_bytes=target_bytes)
    if canonical_context_bytes(knowledge_cards) != canonical_context_bytes(static_cards):
        raise ValueError("C4 knowledge/static canonical byte matching failed")

    if not plan.retrieval_corpus_path:
        raise ValueError("C4 knowledge_experience requires a bound frozen corpus")
    corpus_path = _resolve_bound_path(plan.retrieval_corpus_path, plan_path=plan_path)
    corpus = load_frozen_corpus(corpus_path)
    evaluation_families = {
        value
        for item in plan.workloads
        for value in item.workload.provenance_sha256s
    }
    provenance_violations = audit_corpus_provenance(
        corpus,
        evaluation_provenance_sha256s=evaluation_families,
        evaluation_provenance_block_sha256s=evaluation_families,
    )
    if provenance_violations:
        raise ValueError(
            "C4 family-level corpus isolation failed: "
            + ";".join(provenance_violations)
        )
    experience_limit = int(panel.get("experience_retrieval_limit") or 2)
    experience_cards, _selected, experience_audit = (
        select_frozen_experience_with_audit(
            corpus=corpus,
            query=query,
            condition="compatible",
            limit=experience_limit,
            seed=seed,
        )
    )
    if len(experience_cards) != experience_limit:
        raise ValueError(
            "C4 frozen corpus does not contain enough compatible disjoint cards: "
            f"selected={len(experience_cards)}, required={experience_limit}"
        )

    knowledge_experience = [*knowledge_cards, *experience_cards]
    experience_target_bytes = canonical_context_bytes(knowledge_experience)
    knowledge_static_experience_control = _pad_context(
        [*knowledge_cards, *_experience_static_control_cards(experience_limit)],
        target_bytes=experience_target_bytes,
    )
    contexts = {
        "no_rag": None,
        "knowledge": knowledge_cards,
        "knowledge_experience": knowledge_experience,
        "static_text": static_cards,
        "knowledge_static_experience_control": knowledge_static_experience_control,
    }
    for cards in contexts.values():
        if cards is not None:
            assert_identity_free(cards)
    audit = {
        "schema_version": "atsolver-contribution-context-audit-v1",
        "comparison_protocol": "c4_retrieval_channels_v1",
        "knowledge_path_sha256": canonical_sha256(knowledge_payload),
        "static_text_path_sha256": canonical_sha256(static_payload),
        "corpus_sha256": corpus.corpus_sha256,
        "evaluation_family_hash_count": len(evaluation_families),
        "family_level_overlap_count": 0,
        "online_updates_allowed": corpus.online_updates_allowed,
        "knowledge": knowledge_audit,
        "experience": experience_audit,
        "canonical_context_bytes": {
            arm: 0 if cards is None else canonical_context_bytes(cards)
            for arm, cards in contexts.items()
        },
        "knowledge_static_exact_byte_match": (
            canonical_context_bytes(knowledge_cards)
            == canonical_context_bytes(static_cards)
        ),
        "experience_increment_exact_byte_match": (
            canonical_context_bytes(knowledge_experience)
            == canonical_context_bytes(knowledge_static_experience_control)
        ),
        "experience_increment_card_count_match": (
            len(knowledge_experience) == len(knowledge_static_experience_control)
        ),
    }
    return contexts, audit


def _experience_static_control_cards(count: int) -> list[dict[str, Any]]:
    """Return fixed non-guidance cards for the incremental experience control."""

    if count < 1:
        raise ValueError("C4 experience control requires at least one filler card")
    templates = (
        (
            "supplement_index",
            "Supplement index record",
            "This record states that supplementary entries use stable ordering and explicit field labels.",
        ),
        (
            "archive_format",
            "Archive format record",
            "This record states that archived entries use canonical serialization and versioned schemas.",
        ),
    )
    cards = []
    for index in range(count):
        key, title, body = templates[index % len(templates)]
        cards.append(
            {
                "retrieval_schema_version": "atsolver.retrieved-static-control.v1",
                "kind": "static_control",
                "record_key": f"experience-control-{index + 1}-{key}",
                "title": title,
                "advice": body,
                "citation": {
                    "type": "protocol_control",
                    "identifier": "c4-experience-length-control-v1",
                },
                "context_padding": "",
            }
        )
    assert_identity_free(cards)
    return cards


def bind_c4_experience_corpus(
    *,
    plan: FormalCampaignPlan,
    corpus,
    corpus_path: Path,
    output_plan_path: Path,
) -> FormalCampaignPlan:
    """Bind one frozen, family-disjoint development corpus to C4."""

    if plan.evaluation_panel.get("comparison_protocol") != "c4_retrieval_channels_v1":
        raise ValueError("plan is not the C4 retrieval comparison")
    evaluation_families = {
        value
        for item in plan.workloads
        for value in item.workload.provenance_sha256s
    }
    violations = audit_corpus_provenance(
        corpus,
        evaluation_provenance_sha256s=evaluation_families,
        evaluation_provenance_block_sha256s=evaluation_families,
    )
    if violations:
        raise ValueError(
            "C4 corpus overlaps an evaluation matrix family or has invalid evidence: "
            + ";".join(violations)
        )
    if corpus.source_protocol_sha256 != plan.protocol_sha256:
        raise ValueError(
            "C4 corpus and evaluation plan were produced by different code snapshots"
        )
    relative_corpus = os.path.relpath(
        corpus_path.resolve(), start=output_plan_path.resolve().parent
    )
    panel = {
        **dict(plan.evaluation_panel),
        "execution_readiness": "runnable_after_experience_bank_binding",
        "experience_corpus_sha256": corpus.corpus_sha256,
        "experience_source_population_sha256": corpus.source_population_sha256,
        "experience_card_count": len(corpus.cards),
        "evaluation_family_hash_count": len(evaluation_families),
        "evaluation_family_overlap_count": 0,
    }
    return bind_campaign_plan(
        plan.model_copy(
            update={
                "retrieval_corpus_path": relative_corpus,
                "evaluation_panel": panel,
                "artifact_bindings": None,
                "plan_sha256": None,
                "analysis_revision": "c4_retrieval_channels_bound_v1",
            }
        )
    )


def _retrieve_knowledge(
    *, payload: dict[str, Any], query: dict[str, Any], limit: int
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if limit < 1:
        raise ValueError("C4 knowledge retrieval limit must be positive")
    terms = _query_terms(query)
    ranked: list[tuple[int, str, dict[str, Any]]] = []
    for record in payload["knowledge"]:
        tags = {str(value).casefold() for value in record["tags"]}
        words = set(
            _TOKEN.findall(
                f"{record['title']} {record['body']}".casefold()
            )
        )
        score = 3 * len(terms & tags) + len(terms & words)
        ranked.append((score, str(record["record_id"]), record))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    selected = ranked[:limit]
    if len(selected) != limit:
        raise ValueError(
            f"C4 knowledge base has {len(selected)} records; {limit} required"
        )
    cards = [
        {
            "retrieval_schema_version": "atsolver.retrieved-knowledge.v1",
            "kind": "knowledge",
            "record_key": record_id,
            "title": record["title"],
            "advice": record["body"],
            # Avoid the forbidden public key `source`; this remains a citation,
            # not workload identity or private matrix provenance.
            "citation": dict(record["source"]),
            "context_padding": "",
        }
        for score, record_id, record in selected
    ]
    assert_identity_free(cards)
    return cards, {
        "retrieval_policy": "local_public_feature_tag_rank_v1",
        "knowledge_version": payload["version"],
        "requested_limit": limit,
        "selected_record_keys": [record_id for _score, record_id, _record in selected],
        "selected_scores": [score for score, _record_id, _record in selected],
    }


def _query_terms(query: dict[str, Any]) -> set[str]:
    terms = {"sparse", str(query.get("regime") or "").casefold()}
    if query.get("peak_memory_bytes") is not None:
        terms.update(("memory", "ram", "fill", "krylov", "restart"))
    tolerance = query.get("target_tolerance")
    if isinstance(tolerance, (int, float)) and tolerance <= 1e-8:
        terms.update(("tolerance", "convergence"))
    if query.get("spd_confidence") == "high":
        terms.update(("spd", "pcg", "amg", "fsai", "symmetric"))
    else:
        terms.update(("gmres", "ilu", "superlu"))
    if int(query.get("rhs_count") or 1) > 1:
        terms.update(("reuse", "setup", "multiple_rhs"))
    if int(query.get("zero_diagonal_count") or 0) > 0:
        terms.update(("zero_diagonal", "zero_diagonal_count", "setup_failure"))
    scaling = str(query.get("scaling_severity") or "").casefold()
    if scaling and scaling != "none":
        terms.update(("scaling", "dynamic_range_log10"))
    return terms


def _pad_context(
    cards: list[dict[str, Any]], *, target_bytes: int
) -> list[dict[str, Any]]:
    if not cards:
        raise ValueError("C4 byte-matched context must be nonempty")
    padded = [dict(card) for card in cards]
    for card in padded:
        card["context_padding"] = str(card.get("context_padding") or "")
    current = canonical_context_bytes(padded)
    if current > target_bytes:
        raise ValueError(
            f"C4 context is {current} bytes, above frozen target {target_bytes}"
        )
    padded[0]["context_padding"] += " " * (target_bytes - current)
    if canonical_context_bytes(padded) != target_bytes:
        raise ValueError("C4 canonical UTF-8 padding did not reach its exact target")
    return padded


def _load_knowledge(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("version") != "student-knowledge-v1":
        raise ValueError("unsupported C4 knowledge-base version")
    records = payload.get("knowledge")
    if not isinstance(records, list) or not records:
        raise ValueError("C4 knowledge base is empty")
    ids: list[str] = []
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("C4 knowledge record must be an object")
        required = {"record_id", "title", "body", "tags", "source"}
        if not required.issubset(record):
            raise ValueError("C4 knowledge record is missing required fields")
        ids.append(str(record["record_id"]))
    if len(set(ids)) != len(ids):
        raise ValueError("C4 knowledge record ids must be unique")
    return payload


def _load_static_control(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != "atsolver-c4-static-control-v1":
        raise ValueError("unsupported C4 static-control version")
    cards = payload.get("cards")
    if not isinstance(cards, list) or not cards:
        raise ValueError("C4 static-control artifact is empty")
    assert_identity_free(cards)
    return payload


def _resolve_bound_path(value: str, *, plan_path: Path) -> Path:
    if not value:
        raise ValueError("C4 bound artifact path is empty")
    candidate = Path(value)
    possibilities = (
        [candidate]
        if candidate.is_absolute()
        else [_PROJECT_ROOT / candidate, plan_path.parent / candidate]
    )
    for path in possibilities:
        if path.is_file():
            return path.resolve()
    raise ValueError(f"C4 bound artifact does not exist: {value}")


__all__ = ["build_c4_contexts"]
