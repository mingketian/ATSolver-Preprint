"""Offline parity and authority tests for the matched native M portfolio."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy

import pytest

from agentic_solver.formal_protocol.artifact_binding import seal_artifact
from agentic_solver.formal_protocol.action_identity import public_action_prompt_projection
from agentic_solver.formal_protocol.manifest import formal_proposal_sha256
from agentic_solver.formal_protocol.proposer import parse_formal_proposal
from agentic_solver.formal_protocol.rebuttal_portfolio import (
    PRESET_TOOL_NAME, RestrictedPresetLLMProposer, allowed_preset_action_sha256s,
    create_proposer, enforce_preset_membership, legal_preset_proposals,
    portfolio_sha256, preset_tool_call_adapter, project_deployment_feedback,
    validate_control_bundle,
)
from agentic_solver.formal_protocol.rq3_m_controls import (
    FrozenRQ3MControlBundle, instantiate_rq3_m_action, native_rq3_m_portfolio,
)
from agentic_solver.providers.openai_chat import OpenAIChatClient, _extract_content
from agentic_solver.providers.retry import ProviderRetryPolicy
from agentic_solver.providers.schemas import ProviderCallTrace, ProviderChatCompletion
from test_rq3_m_controls import _frozen_bundle, _native_m_card as _base_m_card


def _native_m_card(rhs_count):
    """Public capability fixture with every frozen branch predeclared legal."""
    card = _base_m_card(rhs_count)
    capabilities = deepcopy(card.action_capabilities)
    if ["fgmres", "fsai"] not in capabilities["solver_preconditioner_pairs"]:
        capabilities["solver_preconditioner_pairs"].append(["fgmres", "fsai"])
    return card.model_copy(update={"action_capabilities": capabilities, "spd_confidence": "high"})


class FakePresetClient:
    def __init__(self, response):
        self.response = response
        self.requests = []

    def create_chat_completion_with_tools(self, messages, *, response_tools):
        self.requests.append((deepcopy(messages), deepcopy(response_tools)))
        return ProviderChatCompletion(
            content=self.response,
            trace=ProviderCallTrace(provider="fake", model="fake", endpoint="offline", status="success"),
        )


@pytest.mark.parametrize("rhs_count", [2, 8, 32])
def test_exact_portfolio_and_lifecycle_match_historical_builder(rhs_count):
    card = _native_m_card(rhs_count)
    presets = legal_preset_proposals(card)
    assert set(presets) == {entry.action_id for entry in native_rq3_m_portfolio()}
    for entry in native_rq3_m_portfolio():
        expected = instantiate_rq3_m_action(entry, card).proposal
        assert presets[entry.action_id] == expected
        assert expected.lifecycle.rhs_per_setup == rhs_count
        assert expected.lifecycle.native_rhs_block_size == (rhs_count if entry.solver == "direct" else 1)
    assert allowed_preset_action_sha256s(card) == [formal_proposal_sha256(value) for value in presets.values()]


def test_all_methods_receive_same_publicly_legal_subset():
    card = _native_m_card(8).model_copy(update={"available_backends": ["hypre_native_session"]})
    assert "superlu_direct" not in legal_preset_proposals(card)
    proposer = create_proposer("random", seed=13)
    chosen = [proposer.propose(card) for _ in range(5)]
    assert [row.proposal.kind for row in chosen] == ["action"] * 4 + ["stop"]
    assert all(row.proposal.action.backend == "hypre_native_session" for row in chosen[:-1])


def test_random_is_reproducible_and_without_replacement():
    card = _native_m_card(8)
    left = create_proposer("random", seed=29)
    right = create_proposer("random", seed=29)
    first = [left.propose(card) for _ in range(6)]
    second = [right.propose(card) for _ in range(6)]
    assert first == second
    assert all(row.proposal.kind == "action" for row in first[:-1])
    assert len({formal_proposal_sha256(row.proposal) for row in first[:-1]}) == 5
    assert first[-1].proposal.kind == "stop"
    with pytest.raises(ValueError, match="different workload"):
        left.propose(_native_m_card(32))


def test_random_resumed_from_public_projected_history_skips_attempted_preset():
    card = _native_m_card(8)
    first = create_proposer("random", seed=29).propose(card).proposal
    history = [{"action": public_action_prompt_projection(first.action.model_dump(mode="json")),
                "lifecycle": first.lifecycle.model_dump(mode="json")}]
    resumed = create_proposer("random", seed=29).propose(card.model_copy(update={"public_history": history}))
    assert resumed.proposal != first


def test_deployment_scalar_excludes_verify_and_does_not_modify_source():
    card = _native_m_card(8)
    feedback = {"accepted": True, "preprocess_time_sec": 1.0, "setup_time_sec": 2.0,
                "solve_time_sec": 3.0, "verify_time_sec": 999.0}
    card = card.model_copy(update={"public_history": [{"feedback": feedback}]})
    projected = project_deployment_feedback(card)
    assert projected.public_history[0]["scalar_feedback"]["runtime_sec"] == 6.0
    assert "scalar_feedback" not in card.public_history[0]
    card.public_history[0]["feedback"].pop("setup_time_sec")
    with pytest.raises(ValueError, match="Accepted deployment feedback"):
        project_deployment_feedback(card)
    card.public_history[0]["feedback"]["accepted"] = False
    assert project_deployment_feedback(card).public_history[0]["scalar_feedback"]["runtime_sec"] is None


@pytest.mark.parametrize("accepted", [None, "false", 0, 1])
def test_deployment_scalar_never_invents_acceptance_or_failure(accepted):
    card = _native_m_card(8).model_copy(update={"public_history": [{"feedback": {
        "accepted": accepted, "preprocess_time_sec": 1.0,
        "setup_time_sec": 2.0, "solve_time_sec": 3.0,
    }}]})
    with pytest.raises(ValueError, match="explicit accepted/rejected"):
        project_deployment_feedback(card)


def test_legacy_scalar_projection_cannot_silently_supply_wrong_objective():
    card = _native_m_card(8).model_copy(update={"public_history": [{"scalar_feedback": {"runtime_sec": 9.0}}]})
    with pytest.raises(ValueError, match="structured"):
        project_deployment_feedback(card)


def test_full_parameter_or_lifecycle_drift_is_rejected_not_repaired():
    card = _native_m_card(8)
    original = legal_preset_proposals(card)["gmres_none"]
    changed = original.model_dump(mode="json")
    changed["lifecycle"]["rhs_per_setup"] = 1
    result = parse_formal_proposal(json.dumps(changed), proposal_origin="scripted")
    rejected = enforce_preset_membership(result, card)
    assert rejected.status == "malformed" and rejected.proposal is None
    assert rejected.raw_text_sha256 == result.raw_text_sha256


@pytest.mark.parametrize("response", [
    '{"preset_id":"unknown"}', '{"preset_id":"gmres_none","maxiter":7}',
    '{"kind":"stop"}', 'not json', '{"preset_id": ["gmres_none", "gmres_ilu"]}',
    '{"preset_id":"gmres_none","preset_id":"gmres_ilu"}',
])
def test_invalid_selection_consumes_only_one_call_without_resampling(response):
    client = FakePresetClient(response)
    result = RestrictedPresetLLMProposer(client).propose(_native_m_card(8))
    assert result.status == "malformed"
    assert len(client.requests) == 1
    assert result.raw_text_sha256 == hashlib.sha256(response.encode()).hexdigest()


def test_repeated_llm_choice_is_not_replaced_or_hidden_from_runtime():
    client = FakePresetClient('{"preset_id":"gmres_ilu"}')
    proposer = RestrictedPresetLLMProposer(client)
    card = _native_m_card(8)
    first = proposer.propose(card)
    card = card.model_copy(update={"public_history": [{
        "action": first.proposal.action.model_dump(mode="json"),
        "lifecycle": first.proposal.lifecycle.model_dump(mode="json"),
        "feedback": {"accepted": False},
    }]})
    repeated = proposer.propose(card)
    assert repeated.proposal == first.proposal
    assert len(client.requests) == 2
    for messages, tools in client.requests:
        assert [tool["name"] for tool in tools] == [PRESET_TOOL_NAME]
        assert set(tools[0]["input_schema"]["properties"]) == {"preset_id"}
        assert set(tools[0]["input_schema"]["properties"]["preset_id"]["enum"]) == set(legal_preset_proposals(card))
        assert json.loads(messages[1].content)["output_contract"]["tool"] == PRESET_TOOL_NAME
        assert "submit_native_stop" not in messages[0].content
        assert "all four lifecycle fields" not in messages[0].content.lower()


def test_bundle_preflight_requires_hash_exact_portfolio_and_nonoverlapping_groups():
    bundle = _frozen_bundle()
    kwargs = {"expected_bundle_sha256": bundle.artifact_sha256,
              "evaluation_provenance_sha256s": ["a" * 64]}
    audit = validate_control_bundle(bundle, **kwargs)
    assert audit["portfolio_sha256"] == portfolio_sha256()
    assert audit["evaluation_updates_saved"] is False
    for override in ({"expected_bundle_sha256": "0" * 64},
                     {"evaluation_provenance_sha256s": []},
                     {"evaluation_provenance_sha256s": bundle.source_provenance_sha256s}):
        with pytest.raises(ValueError):
            validate_control_bundle(bundle, **(kwargs | override))
    changed = bundle.model_dump(mode="json")
    changed["portfolio"][0]["configuration"]["solver"]["max_iter"] += 1
    altered = FrozenRQ3MControlBundle.model_validate(seal_artifact(changed))
    with pytest.raises(ValueError, match="exact frozen"):
        validate_control_bundle(altered, expected_bundle_sha256=altered.artifact_sha256,
                                evaluation_provenance_sha256s=["a" * 64])


def test_model_search_uses_deployment_scalar_and_frozen_workload_local_prior(monkeypatch):
    bundle = _frozen_bundle()
    proposer = create_proposer("model_based", bundle=bundle,
                              expected_bundle_sha256=bundle.artifact_sha256,
                              evaluation_provenance_sha256s=["a" * 64])
    before = bundle.model_dump_json()
    card = _native_m_card(8)
    first = proposer.propose(card)
    original = proposer.delegate.propose
    seen = []

    def capture(projected):
        seen.append(projected)
        return original(projected)

    monkeypatch.setattr(proposer.delegate, "propose", capture)
    card = card.model_copy(update={"public_history": [{
        "action": first.proposal.action.model_dump(mode="json"),
        "lifecycle": first.proposal.lifecycle.model_dump(mode="json"),
        "feedback": {"accepted": True, "preprocess_time_sec": 1.0,
                     "setup_time_sec": 2.0, "solve_time_sec": 3.0, "verify_time_sec": 900.0},
    }]})
    second = proposer.propose(card)
    assert first.proposal != second.proposal
    assert seen[0].public_history[0]["scalar_feedback"]["runtime_sec"] == 6.0
    assert bundle.model_dump_json() == before == proposer.bundle.model_dump_json()
    proposer.bundle.surrogate_exploration_scale += 1.0
    with pytest.raises(ValueError, match="changed"):
        proposer.propose(card)


def test_audited_factory_uses_restricted_tool_adapter_and_archives_actual_request(monkeypatch, tmp_path):
    client = OpenAIChatClient(model="test-model", temperature=0.0, max_output_tokens=100,
                              timeout_sec=5.0, retry_policy=ProviderRetryPolicy(), api_key="test-secret")
    observed = []

    def fake_completion(messages, *, response_tools):
        observed.append(response_tools)
        raw = {"choices": [{"message": {"tool_calls": [{"function": {
            "name": PRESET_TOOL_NAME, "arguments": '{"preset_id":"gmres_amg"}',
        }}]}}]}
        content = _extract_content(raw, expected_tool_names={PRESET_TOOL_NAME},
                                   tool_call_adapter=client.response_tool_call_adapter)
        return ProviderChatCompletion(content=content, trace=ProviderCallTrace(
            provider="openai", model="test-model", endpoint="offline", status="success"))

    monkeypatch.setattr(client, "create_chat_completion_with_tools", fake_completion)
    path = tmp_path / "provider_audit.jsonl"
    proposer = create_proposer("restricted_llm", client=client, audit_path=path)
    assert client.response_tool_call_adapter is preset_tool_call_adapter
    result = proposer.propose(_native_m_card(8))
    assert result.status == "parsed"
    events = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(events) == 2
    assert events[0]["tools"] == observed[0]
    assert events[0]["tools"][0]["name"] == PRESET_TOOL_NAME
    assert events[1]["normalized_content"] == '{"preset_id":"gmres_amg"}'
    body = json.loads((path.parent / events[0]["request_body_file"]).read_text())
    assert body["tools"][0]["function"]["name"] == PRESET_TOOL_NAME


def test_factory_refuses_unaudited_llm_or_unbound_model():
    with pytest.raises(ValueError, match="audit"):
        create_proposer("restricted_llm", client=FakePresetClient("{}"))
    with pytest.raises(ValueError, match="bundle"):
        create_proposer("model_based")
