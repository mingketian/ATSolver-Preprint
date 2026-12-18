"""Task 1 information controls: byte-level transport and historical-card audit.

No network or native solver is invoked. These supplement, rather than replace,
the existing runtime/gate/ledger tests with alternating failed/accepted actions.
"""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
from copy import deepcopy
from pathlib import Path

import pytest

from agentic_solver.formal_protocol.action_identity import public_action_prompt_projection
from agentic_solver.formal_protocol.native_protocol import (
    bind_contract_to_native_platform, native_fixed_default_action,
)
from agentic_solver.formal_protocol.projector import project_workload_card
from agentic_solver.formal_protocol.rebuttal_feedback import (
    AuditedFormalChatClient, REBUTTAL_ARMS, RebuttalMessageBuilder,
    make_rebuttal_proposer,
)
from agentic_solver.formal_protocol.schemas import WorkloadContract
from agentic_solver.providers.gemini import GeminiChatClient, ImagePart
from agentic_solver.providers.openai_chat import OpenAIChatClient
from agentic_solver.providers.retry import ProviderRetryPolicy
from agentic_solver.providers.schemas import ProviderCallTrace, ProviderChatCompletion
from agentic_solver.schemas import MatrixProfile


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "audit_rebuttal_history_cards", ROOT / "scripts/audit_rebuttal_history_cards.py",
)
ARCHIVE_AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ARCHIVE_AUDIT)


def _card():
    contract = bind_contract_to_native_platform(
        WorkloadContract(
            contract_id="information-audit", regime="S", system_count=1, rhs_count=1,
            target_tolerance=1e-8, coverage_threshold=1.0,
            admissible_solvers=["gmres"], admissible_preconditioners=["none"],
            available_backends=["scipy"], proposal_budget=6, trusted_execution_budget=6,
            allow_direct=False, peak_memory_bytes=2**30, workload_deadline_sec=900.0,
        ),
        environment_fingerprint_sha256="c" * 64,
        backend_versions={"hypre_native_session": "offline-only"},
    )
    action = native_fixed_default_action(contract)
    return project_workload_card(
        profile=MatrixProfile(case_id="not-public", n_rows=8, n_cols=8, nnz=20),
        contract=contract, remaining_proposals=5, remaining_executions=5,
        active_policy_agent="fixing",
        agent_handoff_state={"diagnosis_category": "outside-history-sentinel"},
        public_history=[{
            "action": public_action_prompt_projection(action.action.model_dump(mode="json")),
            "lifecycle": action.lifecycle.model_dump(mode="json"),
            "proposal_index": 0,
            "feedback": {"accepted": False, "true_relative_residual": 0.1,
                         "solve_time_sec": 0.5, "diagnosis_category": "inside-history-diagnosis"},
        }],
    )


@pytest.mark.parametrize("arm", REBUTTAL_ARMS[:4])
def test_neutral_messages_ignore_all_outcome_bearing_side_channels(arm):
    card = _card()
    changed = card.model_copy(deep=True, update={
        "active_policy_agent": "recommendation",
        "agent_handoff_state": {"failure_label": "must-not-leak"},
        "remaining_proposal_slots": 1, "remaining_execution_slots": 1,
        "remaining_workload_deadline_sec": 0.01,
        "remaining_provider_cost_budget_usd": 0.001,
        "charged_search_numerical_cost_sec": 12.3,
        "verified_incumbent_numerical_cost_sec": 4.5,
        "workload_summary": {"diagnostic": "must-not-leak"},
        "search_protocol_state": {"latest_failure": "must-not-leak"},
    })
    assert RebuttalMessageBuilder(arm)(card) == RebuttalMessageBuilder(arm)(changed)


@pytest.mark.parametrize("arm", ("independent", "tried_list", "scalar"))
def test_diagnosis_changes_cannot_affect_lower_information_arms(arm):
    card = _card()
    changed = card.model_copy(deep=True)
    changed.public_history[0]["feedback"].update(
        diagnosis_category="different-diagnosis", failure_label="action_timeout",
        revision_priority_1="change_solver", raw_private_log="must-not-leak",
    )
    assert RebuttalMessageBuilder(arm)(card) == RebuttalMessageBuilder(arm)(changed)
    # Positive control: a legal diagnosis change is visible in the designated arm.
    assert (RebuttalMessageBuilder("structured_neutral")(card)
            != RebuttalMessageBuilder("structured_neutral")(changed))


@pytest.mark.parametrize("client_type", (GeminiChatClient, OpenAIChatClient))
def test_actual_four_arm_wire_bodies_differ_only_in_declared_history(tmp_path, monkeypatch, client_type):
    captured = []

    def offline_completion(delegate, messages, *, response_tools):
        captured.append(delegate._request_payload(messages, response_tools=response_tools))
        return ProviderChatCompletion(
            content='{"kind":"stop"}',
            trace=ProviderCallTrace(provider=delegate.provider, model="offline-only",
                                    endpoint="offline-only", status="success"),
        )

    monkeypatch.setattr(client_type, "_create_chat_completion", offline_completion)
    image_parts = [ImagePart(panel_id=name, png_bytes=b"\x89PNG\r\n\x1a\n" + bytes([idx]))
                   for idx, name in enumerate(("structure_natural", "structure_rcm",
                                               "magnitude_positive", "magnitude_negative"))]
    normalized = []
    for arm in REBUTTAL_ARMS[:4]:
        client = client_type(model="offline-only", temperature=None, max_output_tokens=256,
                             timeout_sec=1.0, api_key="offline-test-secret",
                             retry_policy=ProviderRetryPolicy())
        client.attach_images(image_parts, canonical_panel_order=[p.panel_id for p in image_parts])
        audit = tmp_path / arm / "provider.jsonl"
        assert make_rebuttal_proposer(AuditedFormalChatClient(client, audit), arm).propose(_card()).status == "parsed"
        request = json.loads(audit.read_text().splitlines()[0])
        raw = (audit.parent / request["request_body_file"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == request["request_body_sha256"]
        body = json.loads(raw)
        assert body == captured[-1]
        for part in image_parts:
            assert base64.b64encode(part.png_bytes) in raw
        assert b"outside-history-sentinel" not in raw
        assert b"offline-test-secret" not in raw
        user_text = request["messages"][1]["content"]
        payload = json.loads(user_text)
        payload.pop("history")
        replacement = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        replacements = []

        def normalize(value):
            if isinstance(value, dict):
                return {key: normalize(item) for key, item in value.items()}
            if isinstance(value, list):
                return [normalize(item) for item in value]
            if isinstance(value, str) and value == user_text:
                replacements.append(1)
                return replacement
            return value

        normalized.append(normalize(body))
        assert len(replacements) == 1
    assert len(captured) == 4
    assert all(body == normalized[0] for body in normalized)


def _archive(tmp_path):
    cards = {
        "active_policy_agent": "fixing",
        "agent_handoff_state": {"failure_label": "iteration_limit", "stop_recommended": False},
        "public_history": [],
    }
    document = {"arm_results": {
        arm: [{"worker_error": None, "result": {"public_cards": [deepcopy(cards)] * (1 if arm == "one_shot" else 3)}}]
        for arm in ARCHIVE_AUDIT.ARMS
    }}
    path = tmp_path / "campaign-one/private/campaign.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(document))
    return path, document


def test_historical_audit_counts_false_boolean_as_present_but_never_claims_wire(tmp_path):
    path, _ = _archive(tmp_path)
    result = ARCHIVE_AUDIT.audit_cards(tmp_path, expected_campaigns=1)
    counts = result["counts"]["independent_best_of_n"]
    assert counts == {"runs": 1, "cards": 3, "failure_bearing_cards": 3,
                      "failure_label": 3, "stop_recommended": 3}
    assert result["evidence_level"] == "archived_public_cards_not_exact_provider_wire_requests"
    assert result["sources"][0]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert "iteration_limit" not in json.dumps(result)  # No raw card/trace values exported.


@pytest.mark.parametrize("defect", ("count", "arm", "infrastructure", "missing_card"))
def test_historical_audit_fails_closed_for_incomplete_population(tmp_path, defect):
    path, doc = _archive(tmp_path)
    if defect == "arm":
        doc["arm_results"].pop("scalar_sequential")
    elif defect == "infrastructure":
        doc["arm_results"]["scalar_sequential"][0]["worker_error"] = "failed"
    elif defect == "missing_card":
        doc["arm_results"]["scalar_sequential"][0]["result"]["public_cards"].pop()
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        ARCHIVE_AUDIT.audit_cards(tmp_path, expected_campaigns=2 if defect == "count" else 1)
