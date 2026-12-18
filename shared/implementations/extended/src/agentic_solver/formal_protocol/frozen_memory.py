"""Read-only, provenance-audited experience retrieval for formal RQ4."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Literal

from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.projector import assert_identity_free
from agentic_solver.formal_protocol.schemas import (
    FrozenExperienceCard,
    FrozenExperienceCorpus,
    PublicWorkloadCard,
)
from agentic_solver.formal_protocol.action_identity import (
    action_backend_name,
    action_execution_platform,
    action_preconditioner_name,
    action_solver_name,
)

RetrievalCondition = Literal["off", "random_irrelevant", "compatible"]

CARD_SCHEMA_VERSION = "atsolver.experience-card.v2"
CORPUS_SCHEMA_VERSION = "atsolver.frozen-experience-corpus.v2"
COMPATIBILITY_POLICY_VERSION = "public-contract-filter-v1"
RANKING_POLICY_VERSION = "deterministic-public-feature-rank-v1"
SERIALIZATION_POLICY_VERSION = "canonical-json-utf8-byte-match-v1"
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def bind_frozen_corpus(corpus: FrozenExperienceCorpus) -> FrozenExperienceCorpus:
    payload = corpus.model_copy(update={"corpus_sha256": None})
    return corpus.model_copy(update={"corpus_sha256": canonical_sha256(payload)})


def verify_frozen_corpus(corpus: FrozenExperienceCorpus) -> bool:
    return bool(
        corpus.corpus_sha256
        and bind_frozen_corpus(corpus).corpus_sha256 == corpus.corpus_sha256
    )


def load_frozen_corpus(path: Path) -> FrozenExperienceCorpus:
    corpus = FrozenExperienceCorpus.model_validate_json(path.read_text(encoding="utf-8"))
    if not verify_frozen_corpus(corpus):
        raise ValueError("frozen experience corpus hash mismatch")
    return corpus


def audit_corpus_provenance(
    corpus: FrozenExperienceCorpus,
    *,
    evaluation_provenance_sha256s: set[str],
    evaluation_provenance_block_sha256s: set[str],
) -> list[str]:
    """Audit exact and related-source isolation plus trusted card bindings."""
    violations: list[str] = []
    if not verify_frozen_corpus(corpus):
        violations.append("corpus_hash_mismatch")
    if corpus.schema_version != CORPUS_SCHEMA_VERSION:
        violations.append("unsupported_corpus_schema")
    if corpus.compatibility_policy_version != COMPATIBILITY_POLICY_VERSION:
        violations.append("unsupported_compatibility_policy")
    if corpus.ranking_policy_version != RANKING_POLICY_VERSION:
        violations.append("unsupported_ranking_policy")
    if corpus.serialization_policy_version != SERIALIZATION_POLICY_VERSION:
        violations.append("unsupported_serialization_policy")
    if corpus.online_updates_allowed:
        violations.append("online_corpus_updates_forbidden")
    if not _is_sha256(corpus.source_population_sha256):
        violations.append("source_population_hash_invalid")

    card_ids = [card.card_id for card in corpus.cards]
    if len(set(card_ids)) != len(card_ids):
        violations.append("duplicate_card_id")
    corpus_sources = {card.source_provenance_sha256 for card in corpus.cards}
    corpus_blocks = {card.source_provenance_block_sha256 for card in corpus.cards}
    if evaluation_provenance_sha256s and not evaluation_provenance_block_sha256s:
        violations.append("evaluation_provenance_blocks_missing")
    exact_overlap = corpus_sources & evaluation_provenance_sha256s
    block_overlap = corpus_blocks & evaluation_provenance_block_sha256s
    if exact_overlap:
        violations.append(f"evaluation_provenance_overlap:{len(exact_overlap)}")
    if block_overlap:
        violations.append(f"evaluation_provenance_block_overlap:{len(block_overlap)}")
    if len(corpus_sources) != len(corpus.cards):
        violations.append("duplicate_corpus_provenance")

    for card in corpus.cards:
        prefix = f"card:{card.card_id}:"
        if card.schema_version != CARD_SCHEMA_VERSION:
            violations.append(prefix + "unsupported_schema")
        if not _is_sha256(card.source_provenance_sha256):
            violations.append(prefix + "source_provenance_hash_invalid")
        if not _is_sha256(card.source_provenance_block_sha256):
            violations.append(prefix + "source_provenance_block_hash_invalid")
        if card.verified_action.kind != "action":
            violations.append(prefix + "verified_action_not_action")
        if card.verified_outcome.get("accepted") is not True:
            violations.append(prefix + "verified_outcome_not_accepted")
        binding = card.evidence_binding
        for name, value in binding.model_dump(mode="python").items():
            if not _is_sha256(str(value)):
                violations.append(prefix + f"evidence_binding_invalid:{name}")
        if binding.action_sha256 != canonical_sha256(card.verified_action):
            violations.append(prefix + "action_binding_mismatch")
        if binding.verifier_record_sha256 != canonical_sha256(card.verified_outcome):
            violations.append(prefix + "verifier_binding_mismatch")
    return sorted(set(violations))


def retrieve_frozen_experience(
    *,
    corpus: FrozenExperienceCorpus,
    query: PublicWorkloadCard,
    condition: RetrievalCondition,
    limit: int,
    seed: int,
) -> list[dict]:
    """Return identity-free cards without mutating the bound corpus."""
    projected, _selected_ids = select_frozen_experience(
        corpus=corpus,
        query=query,
        condition=condition,
        limit=limit,
        seed=seed,
    )
    return projected


def select_frozen_experience(
    *,
    corpus: FrozenExperienceCorpus,
    query: PublicWorkloadCard,
    condition: RetrievalCondition,
    limit: int,
    seed: int,
    excluded_card_ids: set[str] | None = None,
) -> tuple[list[dict], set[str]]:
    """Compatibility-preserving wrapper for callers that do not need the audit."""
    projected, selected_ids, _audit = select_frozen_experience_with_audit(
        corpus=corpus,
        query=query,
        condition=condition,
        limit=limit,
        seed=seed,
        excluded_card_ids=excluded_card_ids,
    )
    return projected, selected_ids


def select_frozen_experience_with_audit(
    *,
    corpus: FrozenExperienceCorpus,
    query: PublicWorkloadCard,
    condition: RetrievalCondition,
    limit: int,
    seed: int,
    excluded_card_ids: set[str] | None = None,
) -> tuple[list[dict], set[str], dict[str, Any]]:
    """Filter first, rank second, and retain private selection diagnostics."""
    if not verify_frozen_corpus(corpus):
        raise ValueError("cannot retrieve from an unbound or modified corpus")
    if condition == "off" or limit <= 0:
        return [], set(), _selection_audit(
            corpus=corpus,
            condition=condition,
            limit=limit,
            seed=seed,
            eligible=[],
            excluded=[],
            selected=[],
        )

    excluded_ids = excluded_card_ids or set()
    eligible: list[tuple[FrozenExperienceCard, float, dict[str, float]]] = []
    excluded: list[tuple[FrozenExperienceCard, tuple[str, ...]]] = []
    for card in corpus.cards:
        if card.card_id in excluded_ids:
            excluded.append((card, ("excluded_by_matched_arm_disjointness",)))
            continue
        reasons = card_compatibility_violations(card, query)
        if reasons:
            excluded.append((card, reasons))
            continue
        score, components = _compatibility_score(card, query)
        eligible.append((card, score, components))

    if condition == "compatible":
        ordered = sorted(eligible, key=lambda item: (-item[1], item[0].card_id))
    else:
        ordered = sorted(
            eligible,
            key=lambda item: (
                item[1],
                canonical_sha256({"seed": seed, "card_id": item[0].card_id}),
            ),
        )
    selected = ordered[:limit]
    projected = [
        _public_projection(card, score, components)
        for card, score, components in selected
    ]
    assert_identity_free(projected)
    audit = _selection_audit(
        corpus=corpus,
        condition=condition,
        limit=limit,
        seed=seed,
        eligible=eligible,
        excluded=excluded,
        selected=selected,
    )
    return projected, {card.card_id for card, _score, _components in selected}, audit


def card_compatibility_violations(
    card: FrozenExperienceCard,
    query: PublicWorkloadCard,
) -> tuple[str, ...]:
    """Return public, deterministic reasons that make a card unsafe for a query."""
    reasons: set[str] = set()
    signature = card.public_signature
    if signature.get("signature_schema_version") != "atsolver.public-experience-signature.v1":
        reasons.add("signature_schema_unsupported")
    if signature.get("regime") != query.regime:
        reasons.add("regime_mismatch")
    proposal = card.verified_action
    if proposal.kind != "action" or proposal.action is None or proposal.lifecycle is None:
        reasons.add("verified_action_not_executable")
        return tuple(sorted(reasons))
    action = proposal.action
    solver = action_solver_name(action)
    preconditioner = action_preconditioner_name(action)
    query_execution_platform = str(
        query.action_capabilities.get("execution_platform", "scipy_legacy_v1")
    )
    if action_execution_platform(action) != query_execution_platform:
        reasons.add("execution_platform_mismatch")
    if solver not in query.available_solvers:
        reasons.add("solver_not_available")
    if preconditioner not in query.available_preconditioners:
        reasons.add("preconditioner_not_available")
    if solver == "direct" and not query.allow_direct:
        reasons.add("direct_disallowed")
    legal_pairs = {
        (str(item[0]), str(item[1]))
        for item in query.action_capabilities.get("solver_preconditioner_pairs", [])
        if isinstance(item, (list, tuple)) and len(item) == 2
    }
    if (solver, preconditioner) not in legal_pairs:
        reasons.add("solver_preconditioner_pair_not_legal")
    effective_backend = (
        "scipy_pyamg" if preconditioner == "pyamg_sa" else action_backend_name(action)
    )
    if effective_backend not in query.available_backends:
        reasons.add("backend_not_available")
    lifecycle = query.action_capabilities.get("lifecycle") or {}
    if proposal.lifecycle.initial_guess not in set(lifecycle.get("initial_guess") or []):
        reasons.add("initial_guess_not_available")
    if proposal.lifecycle.setup_operation not in set(lifecycle.get("setup_operation") or []):
        reasons.add("setup_operation_not_available")

    source_tolerance = _finite_float(signature.get("target_tolerance"))
    if source_tolerance is None:
        reasons.add("source_tolerance_missing")
    elif source_tolerance > query.target_tolerance * (1.0 + 1e-12):
        reasons.add("source_tolerance_weaker_than_query")
    source_coverage = _finite_float(signature.get("coverage_threshold"))
    if source_coverage is None:
        reasons.add("source_coverage_missing")
    elif source_coverage + 1e-12 < query.coverage_threshold:
        reasons.add("source_coverage_weaker_than_query")

    observed_peak = _finite_float(card.verified_outcome.get("peak_rss_bytes"))
    if (
        query.peak_memory_bytes is not None
        and observed_peak is not None
        and observed_peak > query.peak_memory_bytes
    ):
        reasons.add("observed_memory_exceeds_query_cap")
    observed_lifecycle = sum(
        _finite_float(card.verified_outcome.get(field)) or 0.0
        for field in (
            "preprocess_time_sec",
            "setup_time_sec",
            "solve_time_sec",
            "verify_time_sec",
        )
    )
    if query.per_action_timeout_sec is not None and observed_lifecycle > query.per_action_timeout_sec:
        reasons.add("observed_lifecycle_exceeds_query_timeout")
    return tuple(sorted(reasons))


def balance_rq4_contexts(
    compatible: list[dict[str, Any]],
    irrelevant: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Match canonical UTF-8 byte length without changing card semantics."""
    compatible = [dict(card) for card in compatible]
    irrelevant = [dict(card) for card in irrelevant]
    for card in [*compatible, *irrelevant]:
        card["context_padding"] = str(card.get("context_padding") or "")
    before = {
        "compatible": canonical_context_bytes(compatible),
        "random_irrelevant": canonical_context_bytes(irrelevant),
    }
    if compatible and irrelevant:
        difference = before["compatible"] - before["random_irrelevant"]
        if difference < 0:
            compatible[0]["context_padding"] += " " * (-difference)
        elif difference > 0:
            irrelevant[0]["context_padding"] += " " * difference
    after = {
        "compatible": canonical_context_bytes(compatible),
        "random_irrelevant": canonical_context_bytes(irrelevant),
    }
    audit = {
        "serialization_policy_version": SERIALIZATION_POLICY_VERSION,
        "canonical_context_bytes_before_padding": before,
        "canonical_context_bytes_after_padding": after,
        "exact_byte_match": after["compatible"] == after["random_irrelevant"],
        "matched_schema": _matched_card_schema(compatible, irrelevant),
        "matched_card_count": len(compatible) == len(irrelevant),
    }
    return compatible, irrelevant, audit


def canonical_context_bytes(cards: list[dict[str, Any]]) -> int:
    return len(
        json.dumps(cards, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
            "utf-8"
        )
    )


def _compatibility_score(
    card: FrozenExperienceCard,
    query: PublicWorkloadCard,
) -> tuple[float, dict[str, float]]:
    signature = card.public_signature
    components = {
        "spd": float(signature.get("spd_confidence") == query.spd_confidence),
        "zero_diagonal": float(
            int(signature.get("zero_diagonal_count", -1)) == query.zero_diagonal_count
        ),
        "rhs_count": _positive_similarity(signature.get("rhs_count"), query.rhs_count),
        "sequence_length": _positive_similarity(
            signature.get("sequence_length"), query.sequence_length
        ),
        "n_rows": _positive_similarity(signature.get("n_rows"), query.n_rows),
        "nnz": _positive_similarity(signature.get("nnz"), query.nnz),
        "scaling": _positive_similarity(
            signature.get("scaling_severity"), query.scaling_severity
        ),
        "condition": _positive_similarity(
            signature.get("condition_estimate"), query.condition_estimate
        ),
        "tolerance": _positive_similarity(
            signature.get("target_tolerance"), query.target_tolerance
        ),
    }
    weights = {
        "spd": 2.0,
        "zero_diagonal": 1.5,
        "rhs_count": 1.0,
        "sequence_length": 1.0,
        "n_rows": 1.0,
        "nnz": 1.0,
        "scaling": 1.0,
        "condition": 1.0,
        "tolerance": 1.5,
    }
    denominator = sum(weights.values())
    return (
        sum(components[name] * weights[name] for name in components) / denominator,
        components,
    )


def _public_projection(
    card: FrozenExperienceCard,
    score: float,
    components: dict[str, float],
) -> dict[str, Any]:
    return {
        "retrieval_schema_version": "atsolver.retrieved-experience.v1",
        "compatibility_policy_version": COMPATIBILITY_POLICY_VERSION,
        "ranking_policy_version": RANKING_POLICY_VERSION,
        "match_score": score,
        "match_components": dict(sorted(components.items())),
        "public_signature": dict(card.public_signature),
        "verified_action": card.verified_action.model_dump(mode="json"),
        "verified_outcome": dict(card.verified_outcome),
        "context_padding": "",
    }


def _selection_audit(
    *,
    corpus: FrozenExperienceCorpus,
    condition: RetrievalCondition,
    limit: int,
    seed: int,
    eligible: list[tuple[FrozenExperienceCard, float, dict[str, float]]],
    excluded: list[tuple[FrozenExperienceCard, tuple[str, ...]]],
    selected: list[tuple[FrozenExperienceCard, float, dict[str, float]]],
) -> dict[str, Any]:
    reason_counts = Counter(reason for _card, reasons in excluded for reason in reasons)
    return {
        "condition": condition,
        "corpus_sha256": corpus.corpus_sha256,
        "compatibility_policy_version": corpus.compatibility_policy_version,
        "ranking_policy_version": corpus.ranking_policy_version,
        "requested_limit": limit,
        "seed": seed,
        "corpus_card_count": len(corpus.cards),
        "eligible_card_count": len(eligible),
        "excluded_card_count": len(excluded),
        "excluded_reason_counts": dict(sorted(reason_counts.items())),
        "selected_card_ids": [card.card_id for card, _score, _components in selected],
        "selected_match_scores": [score for _card, score, _components in selected],
    }


def _matched_card_schema(
    compatible: list[dict[str, Any]],
    irrelevant: list[dict[str, Any]],
) -> bool:
    return [sorted(card) for card in compatible] == [sorted(card) for card in irrelevant]


def _positive_similarity(left: Any, right: Any) -> float:
    left_value = _finite_float(left)
    right_value = _finite_float(right)
    if left_value is None or right_value is None or left_value < 0.0 or right_value < 0.0:
        return 0.0
    if left_value == right_value:
        return 1.0
    return math.exp(-abs(math.log1p(left_value) - math.log1p(right_value)))


def _finite_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _is_sha256(value: str) -> bool:
    return bool(_SHA256.fullmatch(value))
