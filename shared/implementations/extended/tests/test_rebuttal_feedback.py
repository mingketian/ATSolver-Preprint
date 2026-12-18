"""Offline projection, pickle, and wire-body tests; no provider/network calls."""

from __future__ import annotations

import base64
import hashlib
import json
import pickle
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

import agentic_solver.formal_protocol.unified_runtime as runtime
from agentic_solver.benchmark.cases import BenchmarkCaseSpec
from agentic_solver.formal_protocol.action_identity import public_action_prompt_projection
from agentic_solver.formal_protocol.expert_prior import compile_expert_prior
from agentic_solver.formal_protocol.native_execution import NativeActionEvidence
from agentic_solver.formal_protocol.native_protocol import (
    bind_contract_to_native_platform, native_fixed_default_action,
)
from agentic_solver.formal_protocol.projector import project_workload_card
from agentic_solver.formal_protocol.proposer import ChatFormalProposer, RequestAuditError, formal_messages
from agentic_solver.formal_protocol.rebuttal_feedback import (
    REBUTTAL_ARMS, SCALAR_FEEDBACK_FIELDS, AuditedFormalChatClient,
    RebuttalMessageBuilder, full_objective_messages, make_rebuttal_proposer,
    project_rebuttal_history,
)
from agentic_solver.formal_protocol.schemas import FormalWorkload, WorkloadContract
from agentic_solver.formal_protocol.sequential_policy import default_sequential_protocol
from agentic_solver.providers.gemini import GeminiChatClient, ImagePart
from agentic_solver.providers.openai_chat import OpenAIChatClient
from agentic_solver.providers.retry import ProviderRetryPolicy
from agentic_solver.providers.schemas import ProviderCallTrace, ProviderChatCompletion
from agentic_solver.schemas import MatrixProfile


def _contract(*, relative_margin: float = 0.0) -> WorkloadContract:
    return bind_contract_to_native_platform(
        WorkloadContract(
            contract_id="test-six-slot", regime="S", system_count=1, rhs_count=1,
            target_tolerance=1e-8, coverage_threshold=1.0,
            admissible_solvers=["gmres"], admissible_preconditioners=["none", "ilu"],
            available_backends=["scipy"], proposal_budget=6, trusted_execution_budget=6,
            allow_direct=False, incumbent_min_relative_improvement=relative_margin,
            peak_memory_bytes=2**30, workload_deadline_sec=60.0,
        ),
        environment_fingerprint_sha256="a" * 64,
        backend_versions={"hypre_native_session": "test-only"},
    )


def _card(history=None, *, relative_margin=0.0, remaining=6):
    return project_workload_card(
        profile=MatrixProfile(case_id="not-public", n_rows=8, n_cols=8, nnz=20),
        contract=_contract(relative_margin=relative_margin),
        remaining_proposals=remaining, remaining_executions=remaining,
        public_history=history or [],
    )


def _attempt(*, solve=1.0, accepted=True, index=1):
    proposal = native_fixed_default_action(_contract())
    return {
        "proposal_index": index, "active_policy_agent": "fixing",
        "search_phase": "repair", "repair_depth": 7, "action_sha256": "hidden-hash",
        "action": public_action_prompt_projection(proposal.action.model_dump(mode="json")),
        "lifecycle": proposal.lifecycle.model_dump(mode="json"),
        "accepted": accepted,
        "feedback": {
            "accepted": accepted, "true_relative_residual": 1e-9,
            "achieved_coverage": float(accepted), "iterations": 17,
            "preprocess_time_sec": 0.1, "setup_time_sec": 0.2,
            "solve_time_sec": solve, "verify_time_sec": 0.01,
            "peak_rss_bytes": 100000,
            "failure_label": "none" if accepted else "iteration_limit",
            "failure_stage": "verify", "diagnosis_category": "stagnation",
            "revision_priority_1": "change_preconditioner",
            "raw_private_log": "must-not-appear",
        },
    }


def _payload(messages):
    return json.loads(messages[1].content)


def _completion(provider="test"):
    return ProviderChatCompletion(
        content='{"kind":"stop"}',
        trace=ProviderCallTrace(provider=provider, model="offline", endpoint="private-endpoint",
                                status="success", prompt_tokens=2, completion_tokens=1),
    )


def test_first_four_arms_have_identical_initial_messages():
    messages = [RebuttalMessageBuilder(arm)(_card()) for arm in REBUTTAL_ARMS[:4]]
    assert all(item == messages[0] for item in messages)
    payload = _payload(messages[0])
    assert payload["history"] == []
    assert payload["declared_budget"] == {"total_proposal_slots": 6, "total_execution_slots": 6}
    assert "remaining_" not in messages[0][1].content
    assert "STOP request also consumes a slot" in messages[0][0].content
    assert not {"budget", "agent_state", "atsolver_memory", "verified_incumbent",
                "search_economics", "workload_state"} & payload.keys()


def test_independent_is_exactly_invariant_to_all_dynamic_state():
    builder = RebuttalMessageBuilder("independent")
    initial = builder(_card())
    updated = _card([_attempt(accepted=False)], remaining=2).model_copy(update={
        "active_policy_agent": "fixing", "agent_handoff_state": {"label": "secret-handoff"},
        "remaining_workload_deadline_sec": 4.0, "remaining_provider_cost_budget_usd": 0.1,
        "charged_search_numerical_cost_sec": 500.0,
        "workload_summary": {"latest_failure": "do-not-show"},
    })
    assert builder(updated) == initial
    assert pickle.loads(pickle.dumps(builder))(updated) == initial


def test_only_history_differs_among_neutral_arms():
    card = _card([_attempt(accepted=False)], remaining=5)
    outputs = [RebuttalMessageBuilder(arm)(card) for arm in REBUTTAL_ARMS[:4]]
    assert all(item[0] == outputs[0][0] for item in outputs)
    bases = [_payload(item) for item in outputs]
    for base in bases:
        base.pop("history")
    assert all(base == bases[0] for base in bases)


def test_full_anchor_keeps_original_arm_instruction_and_all_arms_share_expert_prior():
    from agentic_solver.cli.run_formal_campaign import _arm_instruction

    card = _card([_attempt(accepted=False)], remaining=5)
    instruction = _arm_instruction(
        "structured_free_parent", prompt_condition="expert_guided",
        comparison_protocol="core_comparison_v1",
    )
    prior = compile_expert_prior(card.action_capabilities)
    assert instruction and prior
    outputs = [RebuttalMessageBuilder(arm)(card) for arm in REBUTTAL_ARMS]
    assert instruction in outputs[-1][0].content
    assert all(output[0].content.count(prior) == 1 for output in outputs)
    assert all(instruction not in output[0].content for output in outputs[:4])
    initial = _card()
    assert all(output[0] == RebuttalMessageBuilder(arm)(initial)[0]
               for arm, output in zip(REBUTTAL_ARMS[:4], outputs[:4]))
    assert all("stagnation" not in output[0].content for output in outputs)
    assert outputs[0] == RebuttalMessageBuilder("independent")(initial)
    assert full_objective_messages(card) == formal_messages(card)


def test_tried_list_contains_actions_and_lifecycles_only():
    attempt = _attempt(accepted=False)
    attempt["action"]["role"] = "must-not-appear"
    attempt["lifecycle"]["previous_failure"] = "must-not-appear"
    history = [attempt, {"feedback": {"accepted": False, "failure_label": "provider_failed"}}]
    projected = project_rebuttal_history(history, "tried_list")
    assert len(projected) == 1
    assert set(projected[0]) == {"action", "lifecycle"}
    text = json.dumps(projected)
    for forbidden in ("must-not-appear", "proposal_index", "action_sha256", "repair_depth",
                      "failure", "accepted", "incumbent", "time_sec", "budget"):
        assert forbidden not in text


def test_scalar_retains_phase_measurements_without_diagnostics_or_zeros():
    attempt = _attempt(accepted=False)
    attempt["feedback"]["setup_time_sec"] = None
    del attempt["feedback"]["peak_rss_bytes"]
    projected = project_rebuttal_history([attempt], "scalar")[0]
    assert set(projected) == {"action", "lifecycle", "feedback"}
    feedback = projected["feedback"]
    assert set(feedback) == set(SCALAR_FEEDBACK_FIELDS) - {"peak_rss_bytes"}
    assert feedback["setup_time_sec"] is None
    assert feedback["iterations"] == 17
    assert "diagnosis_category" not in feedback and "runtime_sec" not in feedback
    assert "failure_label" not in feedback and "raw_private_log" not in feedback


def test_structured_uses_real_allowlisted_feedback_and_rejects_lossy_source():
    feedback = project_rebuttal_history([_attempt(accepted=False)], "structured_neutral")[0]["feedback"]
    assert feedback["diagnosis_category"] == "stagnation"
    assert feedback["revision_priority_1"] == "change_preconditioner"
    assert "raw_private_log" not in feedback
    with pytest.raises(ValueError, match="unabridged"):
        project_rebuttal_history([{"scalar_feedback": {"accepted": True}}], "scalar")


def test_changed_public_base_or_tools_fail_closed():
    builder = RebuttalMessageBuilder("independent")
    builder(_card())
    with pytest.raises(ValueError, match="public base or tools"):
        builder(_card().model_copy(update={"nnz": 21}))
    with pytest.raises(ValueError, match="fixed_horizon"):
        RebuttalMessageBuilder("scalar")(_card().model_copy(update={
            "search_stopping_rule": "estimated_amortized_cost",
        }))
    with pytest.raises(ValueError, match="6/6"):
        RebuttalMessageBuilder("scalar", proposal_budget=3)


@pytest.mark.parametrize("relative_margin,expected", [(0.0, 95.0), (0.05, 100.0)])
def test_full_solve_incumbent_obeys_card_strict_margin(relative_margin, expected):
    history = [_attempt(solve=100.0, index=1), _attempt(solve=95.0, index=2)]
    # Make the smaller solve's deployment much larger: it must still win at margin 0.
    history[1]["feedback"]["setup_time_sec"] = 1000.0
    card = _card(history, relative_margin=relative_margin)
    messages = full_objective_messages(card, objective="solve_time")
    payload = _payload(messages)
    assert payload["verified_incumbent"]["observed_solve_time_sec"] == expected
    assert payload["atsolver_memory"]["incumbent"]["solve_time_sec"] == expected
    assert "verified_incumbent_deployment_time_sec" not in payload["search_economics"]
    assert payload["search_economics"]["continuation_rule"] == "continue_until_budget_or_resource_limit"
    assert payload["search_economics"]["stop_request_effect"] == "consumes_one_proposal_slot_without_terminating_fixed_horizon"
    assert "best_accepted_deployment_time_sec" not in json.dumps(payload["atsolver_memory"]["branch_frontier"])
    assert "minimize solve_time_sec" in messages[0].content
    assert "minimize deployment time" not in messages[0].content
    assert payload["agent_state"] == _payload(formal_messages(card))["agent_state"]
    assert full_objective_messages(card) == formal_messages(card)


class _RecordingClient:
    def __init__(self):
        self.requests = []

    def create_chat_completion_with_tools(self, messages, *, response_tools):
        self.requests.append((deepcopy(messages), deepcopy(response_tools)))
        return _completion()


def test_all_five_use_same_tools_and_original_parser_default_is_unchanged():
    clients = []
    for arm in REBUTTAL_ARMS:
        client = _RecordingClient()
        proposer = make_rebuttal_proposer(client, arm)
        assert proposer.propose(_card()).status == "parsed"
        assert proposer.propose(_card([_attempt()], remaining=5)).status == "parsed"
        clients.append(client)
    baseline_tools = clients[0].requests[0][1]
    assert all(request[1] == baseline_tools for client in clients for request in client.requests)
    assert clients[0].requests[0] == clients[0].requests[1]
    default_client = _RecordingClient()
    assert ChatFormalProposer(default_client).propose(_card()).status == "parsed"
    assert default_client.requests[0][0] == formal_messages(_card())


@pytest.mark.parametrize("client_type", [GeminiChatClient, OpenAIChatClient])
def test_audit_saves_actual_pixels_tools_and_single_logical_call(tmp_path, monkeypatch, client_type):
    client = client_type(model="offline-test", temperature=None, max_output_tokens=256,
                         timeout_sec=1.0, retry_policy=ProviderRetryPolicy(), api_key="test-private-key")
    panels = [ImagePart(panel_id=name, png_bytes=b"\x89PNG\r\n\x1a\n" + bytes([index]))
              for index, name in enumerate(("structure_natural", "structure_rcm",
                                            "magnitude_positive", "magnitude_negative"))]
    client.attach_images(panels, canonical_panel_order=[part.panel_id for part in panels])
    calls = []

    def offline_completion(delegate, messages, *, response_tools):
        calls.append(delegate._request_payload(messages, response_tools=response_tools))
        return _completion(delegate.provider)

    monkeypatch.setattr(client_type, "_create_chat_completion", offline_completion)
    audit_path = tmp_path / "audit.jsonl"
    audited = AuditedFormalChatClient(client, audit_path)
    proposer = make_rebuttal_proposer(audited, "independent")
    assert proposer.propose(_card()).status == "parsed"
    assert proposer.propose(_card([_attempt()], remaining=5)).status == "parsed"
    assert len(calls) == 2  # Exactly one delegate invocation per logical proposal.
    rows = [json.loads(line) for line in audit_path.read_text().splitlines()]
    assert [row["event"] for row in rows] == ["request", "response", "request", "response"]
    assert rows[0]["request_body_sha256"] == rows[2]["request_body_sha256"]
    raw = (tmp_path / rows[0]["request_body_file"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == rows[0]["request_body_sha256"]
    assert json.loads(raw) == calls[0] == calls[1]
    assert len(list((tmp_path / "audit_requests").glob("*.json"))) == 1
    for part in panels:
        assert base64.b64encode(part.png_bytes) in raw
    assert b"test-private-key" not in raw
    assert "test-private-key" not in audit_path.read_text()
    assert "private-endpoint" not in audit_path.read_text()
    assert rows[1]["normalized_content"] == '{"kind":"stop"}'
    assert pickle.loads(pickle.dumps(audited)).audit_path == Path(audit_path)


def test_audit_rejects_unreviewed_adapter(tmp_path):
    with pytest.raises(TypeError, match="Gemini/OpenAI"):
        AuditedFormalChatClient(_RecordingClient(), tmp_path / "audit.jsonl")


def test_provider_failure_accounting_is_not_changed_by_message_projection():
    class FailingClient:
        def create_chat_completion_with_tools(self, messages, *, response_tools):
            raise ValueError("offline simulated provider failure")

    result = make_rebuttal_proposer(FailingClient(), "scalar").propose(_card())
    assert result.status == "provider_failed"
    assert result.provider_trace["error_type"] == "ValueError"


@pytest.mark.parametrize("failure_at", ["generation", "request", "response", "exception"])
def test_audit_failure_is_fatal_and_never_causes_an_extra_api_call(tmp_path, monkeypatch, failure_at):
    client = OpenAIChatClient(model="offline-test", temperature=None, max_output_tokens=256,
                              timeout_sec=1.0, retry_policy=ProviderRetryPolicy())
    audited = AuditedFormalChatClient(client, tmp_path / "audit.jsonl")
    calls = []

    def complete(delegate, messages, *, response_tools):
        calls.append(1)
        if failure_at == "exception":
            raise ValueError("simulated provider exception without a secret")
        return _completion()

    def failed_payload(messages, *, response_tools):
        raise ValueError("simulated payload audit generation failure")

    original_append = audited._append

    def append(event):
        if event["event"] == failure_at:
            raise OSError("simulated audit file unavailable")
        original_append(event)

    monkeypatch.setattr(OpenAIChatClient, "_create_chat_completion", complete)
    monkeypatch.setattr(audited, "_append", append)
    if failure_at == "generation":
        monkeypatch.setattr(client, "_request_payload", failed_payload)
    with pytest.raises(RequestAuditError) as error:
        make_rebuttal_proposer(audited, "scalar").propose(_card())
    called = failure_at in {"response", "exception"}
    assert len(calls) == int(called)
    assert error.value.provider_call_started is called
    restored = pickle.loads(pickle.dumps(error.value))
    assert str(restored) == str(error.value)
    assert restored.provider_call_started is called
    if called:
        assert "do not retry automatically" in str(error.value)
        assert error.value.request_body_sha256 is not None
        rows = [json.loads(line) for line in (tmp_path / "audit.jsonl").read_text().splitlines()]
        assert [row["event"] for row in rows] == ["request"]
    else:
        assert "no API call was made" in str(error.value)


def test_audit_rejects_corrupt_existing_blob_before_second_provider_call(tmp_path, monkeypatch):
    client = OpenAIChatClient(model="offline-test", temperature=None, max_output_tokens=256,
                              timeout_sec=1.0, retry_policy=ProviderRetryPolicy())
    calls = []

    def complete(delegate, messages, *, response_tools):
        calls.append(1)
        return _completion()

    monkeypatch.setattr(OpenAIChatClient, "_create_chat_completion", complete)
    audited = AuditedFormalChatClient(client, tmp_path / "audit.jsonl")
    proposer = make_rebuttal_proposer(audited, "independent")
    assert proposer.propose(_card()).status == "parsed"
    next((tmp_path / "audit_requests").glob("*.json")).write_bytes(b"corrupt")
    with pytest.raises(RequestAuditError) as error:
        proposer.propose(_card())
    assert error.value.provider_call_started is False
    assert len(calls) == 1


@pytest.mark.parametrize("arm", REBUTTAL_ARMS)
def test_native_runtime_six_calls_keep_projection_after_failures_and_successes(monkeypatch, arm):
    """Exercise the real runtime/gate/ledger, mocking only provider and worker."""
    clock = [1000.0]
    sessions = []

    def monotonic():
        clock[0] += 0.001
        return clock[0]

    class NativeSession:
        def __init__(self, **kwargs):
            self.closed = False
            sessions.append(self)

        @property
        def lifecycle_state(self):
            return {"retained_setup_session_available": False,
                    "cross_matrix_setup_reuse_supported": False}

        def lifecycle_violation(self, proposal):
            return None

        def execute(self, proposal):
            accepted = len(sessions) % 2 == 0
            phase = {"preprocess_sec": 0.01, "setup_sec": 0.02,
                     "solve_sec": 0.03, "verify_sec": 0.004,
                     "numerical_accounted_sec": 0.064, "worker_action_wall_sec": 0.064}
            clock[0] += 0.064
            return NativeActionEvidence(
                public_event={"event_kind": "group_completed", "phase": "terminal"},
                public_card={"verified_feedback": {"latest_action": {
                    "time": phase,
                    "failure": None if accepted else {"failure_type": "iteration_limit", "stage": "solve"},
                }}},
                public_result={
                    "contract_satisfied": accepted, "coverage_satisfied": accepted,
                    "coverage": float(accepted), "coverage_threshold": 1.0,
                    "accepted_rhs_count": int(accepted), "rhs_results": [],
                    "time": {"numerical_accounted_sec": 0.064},
                    "memory": {"peak_bytes": 1024, "current_bytes": 1024},
                    "resource_contract": {"satisfied": True},
                    "terminal_reason": "coverage_satisfied" if accepted else "iteration_limit",
                },
                private_audit={}, action={}, target_ordinals=(0,),
                action_rhs_results=({
                    "ordinal": 0, "status": "success" if accepted else "iteration_limit",
                    "accepted": accepted, "true_relative_residual": 1e-10 if accepted else 0.1,
                    "iterations": 17,
                },),
            )

        def close(self):
            self.closed = True

    contract = _contract()
    proposal = native_fixed_default_action(contract).model_dump(mode="json")

    class NativeRecordingClient(_RecordingClient):
        def create_chat_completion_with_tools(self, messages, *, response_tools):
            self.requests.append((deepcopy(messages), deepcopy(response_tools)))
            payload = deepcopy(proposal)
            payload["action"]["configuration"]["solver"]["max_iter"] = 1000 + len(self.requests)
            return _completion().model_copy(update={"content": json.dumps(payload)})

    monkeypatch.setattr(runtime, "time", SimpleNamespace(monotonic=monotonic))
    monkeypatch.setattr(runtime, "TrustedWorkloadWorkerSession", NativeSession)
    monkeypatch.setattr(runtime, "NativeDriverSettings", SimpleNamespace(
        from_environment=lambda root: SimpleNamespace(formal_resources=False),
    ))
    client = NativeRecordingClient()
    result = runtime.run_formal_workload(
        run_id=f"offline-{arm}", protocol_sha256="c" * 64, arm_id=arm,
        workload=FormalWorkload(
            workload_id="offline-native-six", contract=contract,
            case_specs=[BenchmarkCaseSpec(case_id="offline-eight", generator="diagonal_dominant",
                                          params={"n": 8, "seed": 3})], rhs_seeds=[0],
        ),
        proposer=make_rebuttal_proposer(client, arm), epsilon_b=1e-30,
        history_visibility="structured", stop_on_first_accepted=False,
        freeze_public_budget_state=arm != "atsolver_full", stop_policy="trusted_admissibility",
        selection_objective="solve_time", fixed_proposal_horizon=True,
        sequential_atsolver_protocol=default_sequential_protocol() if arm == "atsolver_full" else None,
    )
    assert len(result.run.proposals) == len(client.requests) == 6
    assert len(result.run.executions) == len(sessions) == 6
    assert all(session.closed for session in sessions)
    assert result.satisfied
    assert all(tools == client.requests[0][1] for _, tools in client.requests)
    if arm == "independent":
        assert all(messages == client.requests[0][0] for messages, _ in client.requests)
    elif arm != "atsolver_full":
        after_failure = _payload(client.requests[1][0])["history"][-1]
        after_success = _payload(client.requests[2][0])["history"][-1]
        if arm == "tried_list":
            assert set(after_failure) == set(after_success) == {"action", "lifecycle"}
        else:
            assert after_failure["feedback"]["accepted"] is False
            assert after_success["feedback"]["accepted"] is True
            assert after_success["feedback"]["solve_time_sec"] == 0.03
            assert after_success["feedback"]["setup_time_sec"] == 0.02
            assert after_success["feedback"]["iterations"] == 17
            if arm == "scalar":
                assert set(after_failure["feedback"]) <= set(SCALAR_FEEDBACK_FIELDS)
    else:
        assert [_payload(messages)["budget"]["remaining_proposal_slots"]
                for messages, _ in client.requests] == [6, 5, 4, 3, 2, 1]
        assert [_payload(messages)["budget"]["remaining_execution_slots"]
                for messages, _ in client.requests] == [6, 5, 4, 3, 2, 1]
        assert [_payload(messages)["atsolver_memory"]["budget"]["remaining_proposal_slots"]
                for messages, _ in client.requests] == [6, 5, 4, 3, 2, 1]
        assert all("minimize deployment time" not in messages[0].content
                   for messages, _ in client.requests)
        assert all("verified_lowest_deployment_cost" not in messages[1].content
                   for messages, _ in client.requests)
        assert all(_payload(messages)["atsolver_memory"]["search_protocol_state"]["selection_rule"]
                   == "verified_solve_time_with_strict_contract_margin_v1"
                   for messages, _ in client.requests)
        assert _payload(client.requests[2][0])["verified_incumbent"]["observed_solve_time_sec"] == 0.03
