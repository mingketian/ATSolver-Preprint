from __future__ import annotations

import hashlib
import json
import math
import os
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from atsolver.protocol.action_identity import public_action_prompt_projection
from atsolver.protocol.multi_agent import strictly_improves_incumbent
from atsolver.protocol.projector import assert_identity_free
from atsolver.protocol.proposer import (
    RequestAuditError,
    formal_messages,
)
from atsolver.protocol.schemas import PublicWorkloadCard
from atsolver.config import api_key
from atsolver.providers.anthropic_chat import AnthropicChatClient
from atsolver.providers.gemini import GeminiChatClient
from atsolver.providers.openai_chat import OpenAIChatClient
from atsolver.providers.schemas import ChatMessage, ProviderChatCompletion

FeedbackArm = Literal["independent", "tried_list", "scalar", "structured_neutral", "atsolver_full"]
_ACTION_FIELDS = frozenset(
    {
        "execution_platform",
        "backend",
        "configuration",
        "solver",
        "preconditioner",
        "local_parameters",
        "scaling",
        "restart",
        "maxiter",
        "tolerance_hint",
        "preconditioner_options",
    }
)
_LIFECYCLE_FIELDS = (
    "initial_guess",
    "setup_operation",
    "rhs_per_setup",
    "native_rhs_block_size",
    "krylov_recycle_dimension",
)


def compact_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _public_attempt(entry: dict[str, Any]) -> dict[str, Any]:
    action = entry.get("action")
    if not isinstance(action, dict) or not action:
        return {}
    projected = public_action_prompt_projection(
        {key: deepcopy(value) for key, value in action.items() if key in _ACTION_FIELDS}
    )
    if not projected:
        return {}
    result: dict[str, Any] = {"action": projected}
    lifecycle = entry.get("lifecycle")
    if isinstance(lifecycle, dict):
        result["lifecycle"] = {key: deepcopy(lifecycle[key]) for key in _LIFECYCLE_FIELDS if key in lifecycle}
    return result


def _solve_incumbent(card: PublicWorkloadCard) -> dict[str, Any] | None:
    incumbent: dict[str, Any] | None = None
    cost = math.inf
    for entry in card.public_history:
        feedback = entry.get("feedback") or {}
        value = feedback.get("solve_time_sec")
        if feedback.get("accepted", entry.get("accepted")) is not True:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        if not math.isfinite(float(value)) or value < 0:
            continue
        if strictly_improves_incumbent(
            candidate_cost=float(value),
            incumbent_cost=cost,
            min_absolute_improvement_sec=card.incumbent_min_absolute_improvement_sec,
            min_relative_improvement=card.incumbent_min_relative_improvement,
        ):
            cost = float(value)
            incumbent = {
                **_public_attempt(entry),
                "observed_solve_time_sec": cost,
                "proposal_index": entry.get("proposal_index"),
            }
    return incumbent


def full_objective_messages(
    card: PublicWorkloadCard,
    *,
    objective: Literal["deployment", "solve_time"] = "deployment",
) -> list[ChatMessage]:
    if objective not in {"deployment", "solve_time"}:
        raise ValueError(f"unsupported objective: {objective}")
    if objective == "deployment":
        return formal_messages(card)
    from atsolver.policies import ATSOLVER_INSTRUCTION

    messages = formal_messages(card, arm_instruction=ATSOLVER_INSTRUCTION, expert_prior_enabled=True)
    payload = json.loads(messages[1].content)
    incumbent = _solve_incumbent(card)
    payload["objective"] = "feasible_then_minimize(solve_time_sec); other costs reported separately"
    payload["verified_incumbent"] = incumbent
    payload["atsolver_memory"]["incumbent"] = {
        "verified": incumbent is not None,
        "solve_time_sec": None if incumbent is None else incumbent["observed_solve_time_sec"],
    }
    economics = payload["search_economics"]
    for key in list(economics):
        if key.startswith("verified_incumbent_"):
            economics.pop(key)
    economics["verified_incumbent_solve_time_sec"] = (
        None if incumbent is None else incumbent["observed_solve_time_sec"]
    )
    economics["continuation_rule"] = "continue_until_budget_or_resource_limit"
    economics["stop_request_effect"] = "consumes_one_proposal_slot_without_terminating_fixed_horizon"
    frontier = payload["atsolver_memory"].get("branch_frontier", {})
    for row in frontier.get("pair_evidence", {}).values():
        row.pop("best_accepted_deployment_time_sec", None)
    protocol_state = payload["atsolver_memory"].get("search_protocol_state", {})
    if "selection_rule" in protocol_state:
        protocol_state["selection_rule"] = "verified_solve_time_with_strict_contract_margin_v1"
    if "accepted_transition_rule" in protocol_state:
        protocol_state["accepted_transition_rule"] = "verified_solve_time_refinement_v1"
    system = (
        messages[0]
        .content.replace(
            "minimize deployment time = preprocess_time_sec + setup_time_sec + solve_time_sec",
            "minimize solve_time_sec; preprocessing and setup are separately reported",
        )
        .replace("not terms silently added to deployment time", "not terms silently added to solve time")
    )
    system += (
        " This experiment uses a fixed proposal horizon: continue seeking solve-time improvements "
        "after acceptance. STOP consumes one proposal slot but does not end the search; "
        "trusted code terminates at budget exhaustion or a resource limit."
    )
    assert_identity_free(payload)
    return [
        ChatMessage(role="system", content=system),
        ChatMessage(role="user", content=compact_json(payload)),
    ]


@dataclass
class AuditedFormalChatClient:
    delegate: OpenAIChatClient | AnthropicChatClient | GeminiChatClient
    audit_path: str | Path

    def __post_init__(self) -> None:
        if not isinstance(self.delegate, (GeminiChatClient, OpenAIChatClient, AnthropicChatClient)):
            raise TypeError("request audit supports only the OpenAI, Anthropic and Gemini clients")
        self.audit_path = Path(self.audit_path)

    @property
    def provider(self) -> str:
        return self.delegate.provider

    @property
    def model(self) -> str:
        return self.delegate.model

    @property
    def endpoint(self) -> str:
        return self.delegate.endpoint

    def _append(self, event: dict[str, Any]) -> None:
        path = Path(self.audit_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        line = (compact_json(event) + "\n").encode("utf-8")
        descriptor = os.open(path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
        with os.fdopen(descriptor, "ab") as stream:
            stream.write(line)

    @staticmethod
    def _safe_trace(trace: Any) -> dict[str, Any] | None:
        if trace is None:
            return None
        value = trace.model_dump(mode="json")
        for key in ("endpoint", "error_message", "response_preview"):
            value.pop(key, None)
        return value

    def _record_request(
        self,
        messages: list[ChatMessage],
        *,
        response_tools: list[dict[str, Any]],
    ) -> str:
        body = self.delegate._request_payload(messages, response_tools=response_tools)
        encoded = compact_json(body).encode("utf-8")
        secret = self.delegate.api_key or api_key(self.delegate.provider)
        if secret and secret.encode("utf-8") in encoded:
            raise ValueError("refusing to archive a request containing provider credentials")
        digest = hashlib.sha256(encoded).hexdigest()
        audit_path = Path(self.audit_path)
        blob_directory = audit_path.parent / f"{audit_path.stem}_requests"
        blob_directory.mkdir(parents=True, exist_ok=True)
        blob_path = blob_directory / f"{digest}.json"
        try:
            descriptor = os.open(blob_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            if hashlib.sha256(blob_path.read_bytes()).hexdigest() != digest:
                raise ValueError("request audit blob checksum mismatch")
        else:
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(encoded)
        request = {
            "schema_version": "provider-audit-v1",
            "event": "request",
            "provider": self.provider,
            "model": self.model,
            "request_body_sha256": digest,
            "request_body_file": str(blob_path.relative_to(audit_path.parent)),
            "messages": [message.model_dump(mode="json") for message in messages],
            "tools": deepcopy(response_tools),
        }
        self._append(request)
        return digest

    def create_chat_completion_with_tools(
        self,
        messages: list[ChatMessage],
        *,
        response_tools: list[dict[str, Any]],
    ) -> ProviderChatCompletion:
        try:
            digest = self._record_request(messages, response_tools=response_tools)
        except Exception as exc:
            raise RequestAuditError(provider_call_started=False) from exc
        try:
            completion = self.delegate.create_chat_completion_with_tools(
                messages,
                response_tools=response_tools,
            )
        except Exception as exc:
            try:
                self._append(
                    {
                        "event": "exception",
                        "request_body_sha256": digest,
                        "exception_type": type(exc).__name__,
                        "trace": self._safe_trace(getattr(exc, "trace", None)),
                    }
                )
            except Exception as audit_exc:
                raise RequestAuditError(
                    provider_call_started=True,
                    request_body_sha256=digest,
                    trace=getattr(exc, "trace", None),
                ) from audit_exc
            raise
        try:
            content = completion.content
            secret = self.delegate.api_key or api_key(self.delegate.provider)
            redacted = bool(secret and secret in content)
            if redacted:
                content = content.replace(secret, "[REDACTED_PROVIDER_CREDENTIAL]")
            self._append(
                {
                    "event": "response",
                    "request_body_sha256": digest,
                    "normalized_content": content,
                    "content_credential_redacted": redacted,
                    "normalized_content_sha256": hashlib.sha256(
                        completion.content.encode("utf-8")
                    ).hexdigest(),
                    "trace": self._safe_trace(completion.trace),
                }
            )
        except Exception as exc:
            raise RequestAuditError(
                provider_call_started=True,
                request_body_sha256=digest,
                trace=completion.trace,
            ) from exc
        return completion
