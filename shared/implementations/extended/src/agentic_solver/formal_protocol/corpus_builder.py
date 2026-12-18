"""Build a read-only RQ4 corpus only from verifier-accepted experience-split runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agentic_solver.formal_protocol.cost_model import execution_deployment_cost
from agentic_solver.formal_protocol.frozen_memory import bind_frozen_corpus
from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.population import (
    formal_population_identity_sha256,
    formal_population_violations,
)
from agentic_solver.formal_protocol.advisor_population import (
    advisor_family_sha256,
    advisor_population_identity_sha256,
    advisor_population_violations,
    advisor_source_sha256,
    is_advisor_population,
)
from agentic_solver.formal_protocol.reporting import load_completed_campaign_path
from agentic_solver.formal_protocol.schemas import (
    FrozenExperienceCard,
    FrozenExperienceCorpus,
    FrozenExperienceEvidenceBinding,
)


def build_frozen_corpus_from_campaigns(
    *,
    campaign_root: Path,
    population_manifest: Path,
    corpus_id: str,
    eligible_arm_ids: tuple[str, ...] = ("structured_free_parent",),
) -> tuple[FrozenExperienceCorpus, dict[str, Any]]:
    population = json.loads(population_manifest.read_text(encoding="utf-8"))
    advisor_population = is_advisor_population(population)
    population_violations = (
        advisor_population_violations(population, allowed_statuses={"frozen"})
        if advisor_population
        else formal_population_violations(
            population,
            allowed_statuses={"frozen"},
        )
    )
    if population_violations:
        raise ValueError(
            "RAG source population violates the formal schema: "
            + "; ".join(population_violations[:20])
        )
    population_sha256 = (
        advisor_population_identity_sha256(population)
        if advisor_population
        else formal_population_identity_sha256(population)
    )
    if not eligible_arm_ids or len(set(eligible_arm_ids)) != len(eligible_arm_ids):
        raise ValueError("eligible_arm_ids must be a nonempty unique tuple")
    by_workload = {str(row["workload_id"]): row for row in population["rows"]}
    evaluation_hashes = (
        set()
        if advisor_population
        else {
            str(row["benchmark_spec_sha256"])
            for row in population["rows"]
            if row.get("split") == "formal_evaluation"
        }
    )
    evaluation_blocks = (
        set()
        if advisor_population
        else {
            str(row["split_group"])
            for row in population["rows"]
            if row.get("split") == "formal_evaluation" and row.get("split_group")
        }
    )
    candidate_by_provenance: dict[str, tuple[float, FrozenExperienceCard]] = {}
    source_protocol_sha256s: set[str] = set()
    violations: list[str] = []
    for path in sorted(campaign_root.glob("**/private/campaign.json")):
        campaign, _artifacts = load_completed_campaign_path(path)
        source_campaign_sha256 = canonical_sha256(
            json.loads(path.read_text(encoding="utf-8"))
        )
        if campaign.integrity_violations:
            violations.append(f"campaign_integrity_violation:{campaign.campaign_id}")
            continue
        if campaign.evidence_tier != "experience_corpus":
            violations.append(f"non_corpus_campaign_tier:{campaign.evidence_tier}")
            continue
        source_protocol_sha256s.add(campaign.protocol_sha256)
        for arm_id, isolated_rows in campaign.arm_results.items():
            if arm_id not in eligible_arm_ids:
                continue
            for isolated in isolated_rows:
                result = isolated.result
                if result is None or not result.satisfied or not result.public_cards:
                    continue
                population_row = by_workload.get(result.run.workload_id)
                if population_row is None:
                    violations.append(f"workload_missing_from_population:{result.run.workload_id}")
                    continue
                source_split_valid = (
                    population_row.get("split") == "development"
                    if advisor_population
                    else population_row.get("split") == "experience_corpus"
                )
                if not source_split_valid:
                    violations.append(f"non_corpus_split_run:{result.run.workload_id}:{population_row.get('split')}")
                    continue
                provenance = (
                    advisor_source_sha256(population_row)
                    if advisor_population
                    else str(population_row["benchmark_spec_sha256"])
                )
                provenance_block = (
                    advisor_family_sha256(population_row)
                    if advisor_population
                    else str(population_row.get("split_group") or "")
                )
                if provenance in evaluation_hashes:
                    violations.append(f"evaluation_overlap:{result.run.workload_id}")
                    continue
                if not provenance_block:
                    violations.append(
                        f"provenance_block_missing:{result.run.workload_id}"
                    )
                    continue
                if provenance_block in evaluation_blocks:
                    violations.append(
                        f"evaluation_block_overlap:{result.run.workload_id}"
                    )
                    continue
                accepted_execution = _selected_accepted_execution(result)
                if accepted_execution is None:
                    violations.append(f"selected_accepted_action_missing:{result.run.workload_id}")
                    continue
                private_proposal = next(
                    (
                        item
                        for item in result.private_proposals
                        if item.proposal_index == accepted_execution.source_proposal_index
                    ),
                    None,
                )
                if private_proposal is None:
                    violations.append(f"accepted_action_missing_replay_payload:{result.run.workload_id}")
                    continue
                action_sha256 = canonical_sha256(private_proposal.proposal)
                if action_sha256 != accepted_execution.action_sha256:
                    violations.append(
                        f"accepted_action_hash_mismatch:{result.run.workload_id}"
                    )
                    continue
                card = result.public_cards[0]
                signature = {
                    "signature_schema_version": "atsolver.public-experience-signature.v1",
                    "regime": card.regime,
                    "n_rows": card.n_rows,
                    "n_cols": card.n_cols,
                    "nnz": card.nnz,
                    "sparsity": card.sparsity,
                    "symmetry_error": card.symmetry_error,
                    "spd_confidence": card.spd_confidence,
                    "zero_diagonal_count": card.zero_diagonal_count,
                    "diagonal_dominance_score": card.diagonal_dominance_score,
                    "row_norm_ratio": card.row_norm_ratio,
                    "col_norm_ratio": card.col_norm_ratio,
                    "rhs_count": card.rhs_count,
                    "sequence_length": card.sequence_length,
                    "scaling_severity": card.scaling_severity,
                    "condition_estimate": card.condition_estimate,
                    "target_tolerance": card.target_tolerance,
                    "coverage_threshold": card.coverage_threshold,
                    "peak_memory_bytes": card.peak_memory_bytes,
                    "per_action_timeout_sec": card.per_action_timeout_sec,
                    "memory_contract_scope": card.memory_contract_scope,
                    "time_contract_scope": card.time_contract_scope,
                    "legal_capability_signature_sha256": canonical_sha256(
                        card.action_capabilities
                    ),
                }
                deployment_cost = execution_deployment_cost(accepted_execution)
                if deployment_cost is None:
                    violations.append(
                        f"selected_deployment_breakdown_missing:{result.run.workload_id}"
                    )
                    continue
                verified_outcome = {
                    "accepted": True,
                    "true_relative_residual": accepted_execution.true_relative_residual,
                    "achieved_coverage": accepted_execution.achieved_coverage,
                    "required_coverage": accepted_execution.required_coverage,
                    "preprocess_time_sec": accepted_execution.preprocess_time_sec,
                    "setup_time_sec": accepted_execution.setup_time_sec,
                    "solve_time_sec": accepted_execution.solve_time_sec,
                    "verify_time_sec": accepted_execution.verify_time_sec,
                    "deployment_time_sec": deployment_cost,
                    "verification_time_sec": accepted_execution.verify_time_sec,
                    "peak_rss_bytes": accepted_execution.peak_rss_bytes,
                    "matvec_count": accepted_execution.matvec_count,
                    "preconditioner_apply_count": accepted_execution.preconditioner_apply_count,
                    "factor_nnz": accepted_execution.factor_nnz,
                    "fill_ratio": accepted_execution.fill_ratio,
                }
                candidate = FrozenExperienceCard(
                    card_id="pending",
                    source_provenance_sha256=provenance,
                    source_provenance_block_sha256=provenance_block,
                    source_arm_id=arm_id,
                    public_signature=signature,
                    verified_action=private_proposal.proposal,
                    verified_outcome=verified_outcome,
                    evidence_binding=FrozenExperienceEvidenceBinding(
                        source_campaign_sha256=source_campaign_sha256,
                        action_sha256=action_sha256,
                        execution_record_sha256=canonical_sha256(accepted_execution),
                        verifier_record_sha256=canonical_sha256(verified_outcome),
                    ),
                )
                incumbent = candidate_by_provenance.get(provenance)
                if incumbent is None or deployment_cost < incumbent[0]:
                    candidate_by_provenance[provenance] = (deployment_cost, candidate)
    if violations:
        raise ValueError("corpus provenance audit failed: " + ";".join(sorted(set(violations))))
    if not candidate_by_provenance:
        raise ValueError("no verifier-accepted experience-split runs were available")
    if len(source_protocol_sha256s) != 1:
        raise ValueError(
            "experience corpus campaigns must share one implementation protocol hash"
        )
    source_protocol_sha256 = next(iter(source_protocol_sha256s))
    cards = []
    for _provenance, (_cost, candidate) in sorted(candidate_by_provenance.items()):
        identity_payload = candidate.model_dump(mode="json", exclude={"card_id"})
        cards.append(
            candidate.model_copy(
                update={"card_id": f"experience_{canonical_sha256(identity_payload)[:24]}"}
            )
        )
    corpus = bind_frozen_corpus(
        FrozenExperienceCorpus(
            corpus_id=corpus_id,
            source_population_sha256=population_sha256,
            source_protocol_sha256=source_protocol_sha256,
            cards=cards,
        )
    )
    promotion_log = [
        {
            "card_id": card.card_id,
            "source_provenance_sha256": card.source_provenance_sha256,
            "source_provenance_block_sha256": card.source_provenance_block_sha256,
            "source_arm_id": card.source_arm_id,
            "action_sha256": card.evidence_binding.action_sha256,
            "source_campaign_sha256": card.evidence_binding.source_campaign_sha256,
            "promotion_reason": "selected_verified_incumbent_lowest_deployment_cost",
        }
        for card in cards
    ]
    manifest = {
        "status": "frozen",
        "schema_version": "atsolver.frozen-experience-corpus-manifest.v2",
        "corpus_id": corpus_id,
        "corpus_sha256": corpus.corpus_sha256,
        "card_count": len(cards),
        "source_campaign_root_sha256": _campaign_tree_hash(campaign_root),
        "source_population_sha256": population_sha256,
        "source_protocol_sha256": source_protocol_sha256,
        "evaluation_provenance_overlap_count": 0,
        "evaluation_provenance_block_overlap_count": 0,
        "eligible_arm_ids": list(eligible_arm_ids),
        "promotion_policy_version": corpus.promotion_policy_version,
        "compatibility_policy_version": corpus.compatibility_policy_version,
        "ranking_policy_version": corpus.ranking_policy_version,
        "serialization_policy_version": corpus.serialization_policy_version,
        "online_updates_allowed": False,
        "promotion_log": promotion_log,
    }
    return corpus, {**manifest, "manifest_sha256": canonical_sha256(manifest)}


def _selected_accepted_execution(result):
    """Return the controller-selected lowest-cost accepted execution.

    Sequential search may accept more than one action. The runtime records the
    lowest validated deployment-cost action in ``accepted_action_sha256``;
    freezing the first accepted execution instead would train RQ4 memory on a
    policy the controller explicitly did not select.
    """
    selected_hash = result.accepted_action_sha256
    if selected_hash is None:
        return None
    matches = [
        execution
        for execution in result.run.executions
        if execution.accepted and execution.action_sha256 == selected_hash
    ]
    if len(matches) != 1:
        return None
    return matches[0]


def _campaign_tree_hash(root: Path) -> str:
    return canonical_sha256(
        [
            {
                "path": str(path.relative_to(root)),
                "sha256": canonical_sha256(json.loads(path.read_text(encoding="utf-8"))),
            }
            for path in sorted(root.glob("**/private/campaign.json"))
        ]
    )
