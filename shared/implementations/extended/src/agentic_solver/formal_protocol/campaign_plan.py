"""Hash binding and validation for formal multi-RQ campaign plans."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.schemas import FormalCampaignPlan


CORE_BOUND_FILES = {
    "population_manifest_sha256": "population_manifest.json",
    "contract_grid_sha256": "contract_grid.json",
    "action_registry_sha256": "action_registry.json",
    "verifier_protocol_sha256": "verifier_protocol.json",
    "arm_assignments_sha256": "arm_assignments.json",
    "lifecycle_protocol_sha256": "lifecycle_protocol.json",
    "analysis_plan_sha256": "analysis_plan.json",
    "cost_upper_bound_sha256": "cost_upper_bound.json",
    "approval_record_sha256": "approval_record.json",
}


def bind_campaign_plan(plan: FormalCampaignPlan) -> FormalCampaignPlan:
    payload = plan.model_copy(update={"plan_sha256": None, "source_hash_verified": False})
    return plan.model_copy(
        update={"plan_sha256": canonical_sha256(payload), "source_hash_verified": False}
    )


def verify_campaign_plan(plan: FormalCampaignPlan) -> bool:
    return bool(
        plan.source_hash_verified
        or (plan.plan_sha256 and bind_campaign_plan(plan).plan_sha256 == plan.plan_sha256)
    )


def load_campaign_plan(path: Path, *, require_frozen: bool = True) -> FormalCampaignPlan:
    raw = json.loads(path.read_text(encoding="utf-8"))
    observed_hash = raw.get("plan_sha256")
    raw_unsigned = {**raw, "plan_sha256": None}
    source_hash_verified = bool(
        observed_hash and canonical_sha256(raw_unsigned) == observed_hash
    )
    plan = FormalCampaignPlan.model_validate(raw).model_copy(
        update={"source_hash_verified": source_hash_verified}
    )
    if not source_hash_verified:
        raise ValueError("campaign plan hash mismatch or missing hash")
    if require_frozen and plan.status != "frozen":
        raise ValueError("formal campaign requires a frozen plan")
    if require_frozen:
        blockers = audit_frozen_campaign_plan(plan, plan_path=path)
        if blockers:
            raise ValueError("frozen campaign plan failed preflight: " + "; ".join(blockers))
    return plan


def audit_frozen_campaign_plan(plan: FormalCampaignPlan, *, plan_path: Path | None = None) -> list[str]:
    """Return preregistration blockers that make a claim-bearing run invalid."""
    blockers: list[str] = []
    if plan.status != "frozen":
        blockers.append("plan_status_not_frozen")
    if not re.fullmatch(r"[0-9a-f]{64}", plan.protocol_sha256):
        blockers.append("protocol_sha256_not_canonical")
    if len(set(plan.seeds)) != len(plan.seeds):
        blockers.append("duplicate_random_seeds")
    required_bindings = {
        "population_manifest_sha256",
        "contract_grid_sha256",
        "action_registry_sha256",
        "verifier_protocol_sha256",
        "arm_assignments_sha256",
        "lifecycle_protocol_sha256",
        "analysis_plan_sha256",
        "cost_upper_bound_sha256",
        "approval_record_sha256",
    }
    if plan.artifact_bindings is None:
        blockers.append("artifact_bindings_missing")
    else:
        binding_payload = plan.artifact_bindings.model_dump(mode="json")
        for key in sorted(required_bindings):
            if not re.fullmatch(r"[0-9a-f]{64}", str(binding_payload.get(key) or "")):
                blockers.append(f"artifact_binding_not_canonical:{key}")
        if plan_path is not None:
            blockers.extend(
                _audit_core_bound_files(
                    plan_path=plan_path,
                    binding_payload=binding_payload,
                )
            )
    placeholders = sorted(set(_placeholder_values(plan.model_dump(mode="json"))))
    blockers.extend(f"unresolved_placeholder:{value}" for value in placeholders)
    if plan.provider.provider == "minimax":
        if plan.provider.input_price_per_million_usd is None:
            blockers.append("provider_pricing_not_frozen")
        # MiniMax's OpenAI-compatible endpoint does not accept temperature=0.
        # Freeze a legal low-temperature value and treat provider stochasticity
        # through prespecified repetitions instead of claiming seeded replay.
        if not 0.0 < plan.provider.temperature <= 1.0:
            blockers.append("invalid_minimax_temperature")
        if plan.provider.request_seed_supported:
            blockers.append("unsupported_minimax_request_seed_claim")
    if plan.provider.provider in {"anthropic", "openai"}:
        # Both families price per token and bill reasoning at the output rate,
        # so an unpriced plan cannot produce a claim-bearing cost cell.
        if plan.provider.input_price_per_million_usd is None:
            blockers.append("provider_pricing_not_frozen")
        # The current reasoning models reject temperature outright; a plan that
        # still carries one would fail at the first call rather than at freeze.
        if plan.provider.temperature is not None:
            blockers.append("deprecated_sampling_parameter_present")
        if plan.provider.effort is None:
            blockers.append("provider_effort_not_frozen")
        if plan.provider.request_seed_supported:
            blockers.append(
                f"unsupported_{plan.provider.provider}_request_seed_claim"
            )
    if plan.provider.provider == "gemini":
        if plan.provider.model_id != "gemini-3.8-flash":
            blockers.append("unsupported_gemini_model")
        if plan.provider.temperature is not None:
            blockers.append("deprecated_gemini_sampling_parameter_present")
        if plan.provider.thinking_level not in {"low", "medium", "high"}:
            blockers.append("gemini_thinking_level_not_frozen")
        if plan.provider.request_seed_supported:
            blockers.append("unsupported_gemini_request_seed_claim")
    for index, workload_plan in enumerate(plan.workloads):
        contract = workload_plan.workload.contract
        deadline = contract.workload_deadline_sec
        if deadline is None:
            continue
        if contract.workload_deadline_scope == "end_to_end_orchestration":
            if plan.worker_timeout_sec <= deadline:
                blockers.append(
                    f"workload_{index}:worker_timeout_must_exceed_workload_deadline"
                )
            if plan.provider.timeout_sec > deadline:
                blockers.append(
                    f"workload_{index}:provider_timeout_exceeds_workload_deadline"
                )
        if contract.per_action_timeout_sec is not None and contract.per_action_timeout_sec > deadline:
            blockers.append(f"workload_{index}:action_timeout_exceeds_workload_deadline")
    questions = {rq for workload in plan.workloads for rq in workload.research_questions}
    retrieval_required = (
        "RQ4" in questions
        or plan.evaluation_panel.get("comparison_protocol")
        == "c4_retrieval_channels_v1"
    )
    if retrieval_required:
        if plan.artifact_bindings is not None and not re.fullmatch(
            r"[0-9a-f]{64}", str(plan.artifact_bindings.rq4_corpus_sha256 or "")
        ):
            blockers.append("retrieval_corpus_binding_missing")
        if not plan.retrieval_corpus_path:
            blockers.append("retrieval_corpus_path_missing")
        elif plan_path is not None:
            corpus_path = Path(plan.retrieval_corpus_path)
            if not corpus_path.is_absolute():
                corpus_path = plan_path.parent / corpus_path
            if not corpus_path.is_file():
                blockers.append("frozen_retrieval_corpus_missing")
            else:
                try:
                    corpus_payload = json.loads(corpus_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    blockers.append("frozen_retrieval_corpus_unreadable")
                else:
                    if not _verify_nullable_self_hash(corpus_payload, "corpus_sha256"):
                        blockers.append("frozen_retrieval_corpus_seal_invalid")
                    if corpus_payload.get("corpus_sha256") != plan.artifact_bindings.rq4_corpus_sha256:
                        blockers.append("frozen_retrieval_corpus_hash_mismatch")
                    expected_rag_metadata = {
                        "schema_version": "atsolver.frozen-experience-corpus.v2",
                        "promotion_policy_version": (
                            "selected-incumbent-positive-only-same-policy-v1"
                        ),
                        "compatibility_policy_version": "public-contract-filter-v1",
                        "ranking_policy_version": "deterministic-public-feature-rank-v1",
                        "serialization_policy_version": (
                            "canonical-json-utf8-byte-match-v1"
                        ),
                        "online_updates_allowed": False,
                    }
                    for key, expected in expected_rag_metadata.items():
                        if corpus_payload.get(key) != expected:
                            blockers.append(f"rq4_frozen_corpus_metadata_mismatch:{key}")
    if "RQ2_F2" in questions and plan.artifact_bindings is not None and not re.fullmatch(
        r"[0-9a-f]{64}", str(plan.artifact_bindings.f2_placebo_bank_sha256 or "")
    ):
        blockers.append("f2_placebo_bank_binding_missing")
    if "RQ2_F2" in questions:
        if plan.f2_eligibility_rule != "prespecified_parent_failure":
            blockers.append("f2_eligibility_rule_missing_or_invalid")
        if not plan.f2_placebo_bank_path:
            blockers.append("f2_placebo_bank_path_missing")
        elif plan_path is not None and plan.artifact_bindings is not None:
            bank_path = _resolve_bound_path(plan_path, plan.f2_placebo_bank_path)
            if not bank_path.is_file():
                blockers.append("f2_placebo_bank_missing")
            else:
                try:
                    bank_payload = json.loads(bank_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    blockers.append("f2_placebo_bank_unreadable")
                else:
                    if not _verify_nullable_self_hash(bank_payload, "bank_sha256"):
                        blockers.append("f2_placebo_bank_seal_invalid")
                    if bank_payload.get("bank_sha256") != plan.artifact_bindings.f2_placebo_bank_sha256:
                        blockers.append("f2_placebo_bank_hash_mismatch")
    active_m = set(
        dict(plan.evaluation_panel.get("active_agent_arms") or {}).get("RQ3_M")
        or []
    )
    if active_m & {
        "frozen_expert_break_even",
        "supervised_ranker",
        "model_based_search",
    }:
        if plan.artifact_bindings is None or not re.fullmatch(
            r"[0-9a-f]{64}",
            str(
                plan.artifact_bindings.rq3_m_control_bundle_sha256
                if plan.artifact_bindings is not None
                else ""
            ),
        ):
            blockers.append("rq3_m_control_bundle_binding_missing")
        if not plan.rq3_m_control_bundle_path:
            blockers.append("rq3_m_control_bundle_path_missing")
        elif plan_path is not None and plan.artifact_bindings is not None:
            bundle_path = _resolve_bound_path(plan_path, plan.rq3_m_control_bundle_path)
            if not bundle_path.is_file():
                blockers.append("rq3_m_control_bundle_missing")
            else:
                try:
                    bundle_payload = json.loads(bundle_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    blockers.append("rq3_m_control_bundle_unreadable")
                else:
                    if not _verify_standard_self_hash(bundle_payload):
                        blockers.append("rq3_m_control_bundle_seal_invalid")
                    if bundle_payload.get("artifact_sha256") != (
                        plan.artifact_bindings.rq3_m_control_bundle_sha256
                    ):
                        blockers.append("rq3_m_control_bundle_hash_mismatch")
    return blockers


def _audit_core_bound_files(*, plan_path: Path, binding_payload: dict[str, Any]) -> list[str]:
    blockers: list[str] = []
    for binding_key, filename in CORE_BOUND_FILES.items():
        artifact_path = plan_path.parent / filename
        if not artifact_path.is_file():
            blockers.append(f"bound_artifact_missing:{filename}")
            continue
        try:
            payload = json.loads(artifact_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            blockers.append(f"bound_artifact_unreadable:{filename}")
            continue
        expected = str(binding_payload.get(binding_key) or "")
        actual = str(payload.get("artifact_sha256") or "")
        unsigned = {key: value for key, value in payload.items() if key != "artifact_sha256"}
        if actual != canonical_sha256(unsigned):
            blockers.append(f"bound_artifact_seal_invalid:{filename}")
        if actual != expected:
            blockers.append(f"bound_artifact_hash_mismatch:{filename}")
    return blockers


def _resolve_bound_path(plan_path: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else plan_path.parent / path


def _verify_nullable_self_hash(payload: dict[str, Any], field: str) -> bool:
    """Verify artifacts whose typed binding hashes a nullable self-hash field."""
    expected = payload.get(field)
    if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
        return False
    unsigned = {**payload, field: None}
    return expected == canonical_sha256(unsigned)


def _verify_standard_self_hash(payload: dict[str, Any]) -> bool:
    expected = payload.get("artifact_sha256")
    if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
        return False
    unsigned = {key: value for key, value in payload.items() if key != "artifact_sha256"}
    return expected == canonical_sha256(unsigned)


def _placeholder_values(value: Any) -> list[str]:
    patterns = ("must-be-replaced", "placeholder", "todo", "tbd")
    found: list[str] = []
    if isinstance(value, dict):
        for item in value.values():
            found.extend(_placeholder_values(item))
    elif isinstance(value, list):
        for item in value:
            found.extend(_placeholder_values(item))
    elif isinstance(value, str) and any(pattern in value.lower() for pattern in patterns):
        found.append(value)
    return found
