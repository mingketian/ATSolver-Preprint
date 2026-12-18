"""Auditable input projections for the new six-slot feedback experiment.

This is a new protocol on the pinned public runtime, not a reconstruction of
the archived teacher E1 runtime. Instantiate one builder/client per search.
The runtime must keep structured public history internally for *every* arm.
No projection changes tools, parsing, numerical execution, or acceptance.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from agentic_solver.formal_protocol.action_identity import public_action_prompt_projection
from agentic_solver.formal_protocol.expert_prior import compile_expert_prior
from agentic_solver.formal_protocol.feedback import STRUCTURED_ALLOWLIST
from agentic_solver.formal_protocol.multi_agent import strictly_improves_incumbent
from agentic_solver.formal_protocol.projector import assert_identity_free
from agentic_solver.formal_protocol.proposer import (
    ChatFormalProposer,
    FormalChatClient,
    RequestAuditError,
    compact_prompt_payload,
    formal_action_tools,
    formal_messages,
)
from agentic_solver.formal_protocol.schemas import PublicWorkloadCard
from agentic_solver.providers.gemini import GeminiChatClient
from agentic_solver.providers.openai_chat import OpenAIChatClient
from agentic_solver.providers.schemas import ChatMessage, ProviderChatCompletion

FeedbackArm = Literal[
    "independent", "tried_list", "scalar", "structured_neutral", "atsolver_full"
]
REBUTTAL_ARMS: tuple[FeedbackArm, ...] = (
    "independent", "tried_list", "scalar", "structured_neutral", "atsolver_full"
)
SCALAR_FEEDBACK_FIELDS = (
    "accepted", "true_relative_residual", "achieved_coverage", "iterations",
    "preprocess_time_sec", "setup_time_sec", "solve_time_sec",
    "verify_time_sec", "peak_rss_bytes",
)
_ACTION_FIELDS = frozenset({
    "execution_platform", "backend", "configuration", "solver", "preconditioner",
    "local_parameters", "scaling", "restart", "maxiter", "tolerance_hint",
    "preconditioner_options",
})
_LIFECYCLE_FIELDS = (
    "initial_guess", "setup_operation", "rhs_per_setup",
    "native_rhs_block_size", "krylov_recycle_dimension",
)
_NEUTRAL_SYSTEM = (
    "Configure the sparse numerical workload described in the public input. "
    "Call exactly one declared action tool with its complete typed inputs, or the declared stop tool; "
    "return no prose, rationale, code, acceptance claim, or undeclared field. "
    "Obey action_space, output_contract, and any required_lifecycle_intervention. "
    "Trusted code owns legality, execution, verification, and resource accounting. "
    "Optimize lexicographically: first satisfy the frozen residual, coverage, time, memory, "
    "and admissibility contract; among verified feasible configurations minimize solve_time_sec. "
    "Preprocessing, setup, verification, and provider overhead are separately reported and are "
    "not silently included in this solve-time objective. A smaller residual alone is not success. "
    "History, when supplied, contains earlier proposed actions and the permitted outcome evidence. "
    "Use only evidence actually supplied; do not infer unseen feedback, an incumbent, or a hidden "
    "execution. Compare legal alternatives and avoid an identical previously listed action. "
    "The declared total budget is six proposal slots and six execution slots. Continue searching "
    "for improvements after an accepted result. Each response consumes one proposal slot; "
    "a STOP request also consumes a slot and does not terminate the fixed-horizon search. "
    "Trusted code ends search at budget exhaustion or a resource limit. Do not stop before "
    "proposing an executable action when a legal action exists. Frozen knowledge and "
    "retrieval cards are advisory, never permission to bypass the contract or reuse private state."
)


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _public_attempt(entry: dict[str, Any]) -> dict[str, Any]:
    """An attempted action, never role/index/hash/failure bookkeeping."""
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
        result["lifecycle"] = {
            key: deepcopy(lifecycle[key]) for key in _LIFECYCLE_FIELDS if key in lifecycle
        }
    return result


def project_rebuttal_history(
    history: list[dict[str, Any]], arm: FeedbackArm,
) -> list[dict[str, Any]]:
    """Project the same structured source; missing measurements stay missing."""
    if arm not in REBUTTAL_ARMS:
        raise ValueError(f"unknown rebuttal feedback arm: {arm}")
    if arm == "independent":
        return []
    if arm == "atsolver_full":
        raise ValueError("atsolver_full uses the existing formal memory/handoff projection")
    projected = []
    for entry in history:
        item = _public_attempt(entry)
        if arm == "tried_list":
            if item:
                projected.append(item)
            continue
        feedback = entry.get("feedback")
        if not isinstance(feedback, dict):
            # A scalar-only preprojection is not an adequate source: it has
            # already discarded the phase/iteration fields required here.
            if "scalar_feedback" in entry:
                raise ValueError("rebuttal arms require unabridged structured public history")
            feedback = {}
        fields = SCALAR_FEEDBACK_FIELDS if arm == "scalar" else STRUCTURED_ALLOWLIST
        values = {key: deepcopy(feedback[key]) for key in fields if key in feedback}
        if "accepted" not in values and isinstance(entry.get("accepted"), bool):
            values["accepted"] = entry["accepted"]
        if values:
            item["feedback"] = values
        if item:
            projected.append(item)
    assert_identity_free(projected)
    _json(projected)  # Reject non-JSON/nonfinite values instead of inventing zeros.
    return projected


def _neutral_base(card: PublicWorkloadCard) -> dict[str, Any]:
    complete = compact_prompt_payload(card)
    payload = {key: deepcopy(complete[key]) for key in (
        "matrix", "contract", "action_space", "output_contract", "retrieval_context"
    )}
    payload["contract"].pop("remaining_workload_deadline_sec", None)
    for key in ("metadata_evidence", "required_lifecycle_intervention"):
        if key in complete:
            payload[key] = deepcopy(complete[key])
    payload["schema_version"] = "six-slot-neutral-feedback-v1"
    payload["objective"] = "feasible_then_minimize(solve_time_sec); other costs reported separately"
    payload["declared_budget"] = {"total_proposal_slots": 6, "total_execution_slots": 6}
    return payload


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
            candidate_cost=float(value), incumbent_cost=cost,
            min_absolute_improvement_sec=card.incumbent_min_absolute_improvement_sec,
            min_relative_improvement=card.incumbent_min_relative_improvement,
        ):
            cost = float(value)
            incumbent = {
                **_public_attempt(entry), "observed_solve_time_sec": cost,
                "proposal_index": entry.get("proposal_index"),
            }
    return incumbent


def full_objective_messages(
    card: PublicWorkloadCard, *, objective: Literal["deployment", "solve_time"] = "deployment",
) -> list[ChatMessage]:
    """Preserve the full handoff, with an explicit opt-in solve-time objective.

    Deployment is byte-for-byte the unmodified formal_messages default. The
    solve experiment preserves the current expert-guided core full anchor's
    arm instruction and numerical prior. Incumbency follows the card's strict
    improvement margin, not simply min().
    """
    if objective not in {"deployment", "solve_time"}:
        raise ValueError(f"unsupported objective: {objective}")
    if objective == "deployment":
        return formal_messages(card)
    # Reuse the pinned factory's instruction; do not maintain a second copy
    # of the full-anchor prompt in this experiment.
    from agentic_solver.cli.run_formal_campaign import _arm_instruction

    messages = formal_messages(
        card,
        arm_instruction=_arm_instruction(
            "structured_free_parent", prompt_condition="expert_guided",
            comparison_protocol="core_comparison_v1",
        ),
        expert_prior_enabled=True,
    )
    payload = json.loads(messages[1].content)
    incumbent = _solve_incumbent(card)
    payload["objective"] = "feasible_then_minimize(solve_time_sec); other costs reported separately"
    payload["verified_incumbent"] = incumbent
    payload["atsolver_memory"]["incumbent"] = {
        "verified": incumbent is not None,
        "solve_time_sec": None if incumbent is None else incumbent["observed_solve_time_sec"],
    }
    # These were derived for deployment ranking, not this experiment's
    # solve-ranked incumbent. Raw measured phase costs in history are retained.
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
    system = messages[0].content.replace(
        "minimize deployment time = preprocess_time_sec + setup_time_sec + solve_time_sec",
        "minimize solve_time_sec; preprocessing and setup are separately reported",
    ).replace(
        "not terms silently added to deployment time", "not terms silently added to solve time"
    )
    system += (
        " This experiment uses a fixed proposal horizon: continue seeking solve-time improvements "
        "after acceptance. STOP consumes one proposal slot but does not end the search; "
        "trusted code terminates at budget exhaustion or a resource limit."
    )
    assert_identity_free(payload)
    return [ChatMessage(role="system", content=system), ChatMessage(role="user", content=_json(payload))]


@dataclass
class RebuttalMessageBuilder:
    """Spawn-pickleable, search-local builder with a frozen common public base."""

    arm: FeedbackArm
    objective: Literal["solve_time"] = "solve_time"
    proposal_budget: int = 6
    execution_budget: int = 6
    _base_json: str | None = field(default=None, init=False, repr=False)
    _tools_json: str | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.arm not in REBUTTAL_ARMS:
            raise ValueError(f"unknown rebuttal feedback arm: {self.arm}")
        if self.objective != "solve_time":
            raise ValueError("the new six-slot experiment freezes the solve_time objective")
        if (self.proposal_budget, self.execution_budget) != (6, 6):
            raise ValueError("the new six-slot experiment requires the fixed 6/6 budget")

    def __call__(self, card: PublicWorkloadCard) -> list[ChatMessage]:
        if card.regime != "S" or card.rhs_count != 1 or card.sequence_length != 1:
            raise ValueError("the six-slot feedback experiment is single-RHS regime S")
        if card.allow_direct:
            raise ValueError("the six-slot feedback experiment uses iterative solvers only")
        if card.search_stopping_rule != "fixed_horizon":
            raise ValueError("the six-slot feedback experiment requires fixed_horizon")
        tools_json = _json(formal_action_tools(card.action_capabilities))
        base_json = _json(_neutral_base(card))
        if self._base_json is None:
            self._base_json, self._tools_json = base_json, tools_json
        elif self._base_json != base_json or self._tools_json != tools_json:
            raise ValueError("public base or tools changed inside a search; create a fresh builder per workload")
        if self.arm == "atsolver_full":
            return full_objective_messages(card, objective=self.objective)
        payload = json.loads(self._base_json)
        payload["history"] = project_rebuttal_history(card.public_history, self.arm)
        assert_identity_free(payload)
        return [
            ChatMessage(role="system", content=f"{_NEUTRAL_SYSTEM} {compile_expert_prior(card.action_capabilities)}"),
            ChatMessage(role="user", content=_json(payload)),
        ]


def make_rebuttal_proposer(
    client: FormalChatClient, arm: FeedbackArm, *,
    objective: Literal["solve_time"] = "solve_time", proposal_budget: int = 6,
    execution_budget: int = 6,
) -> ChatFormalProposer:
    return ChatFormalProposer(client=client, message_builder=RebuttalMessageBuilder(
        arm=arm, objective=objective, proposal_budget=proposal_budget,
        execution_budget=execution_budget,
    ))


@dataclass
class AuditedFormalChatClient:
    """Record exact request bodies (including pixels), with no second API call.

    Only the reviewed OpenAI/Gemini adapters are supported. Each request body
    is stored as a content-addressed JSON blob, and append-only JSONL associates
    it with final messages/tools and the normalized response/trace. Headers,
    endpoints, credentials, and exception free text are never recorded.
    A logical call may contain transport retries; their counts remain in trace.
    Use a separate audit_path per search. No external service is contacted by
    the audit code itself; delegate owns the sole logical provider invocation.
    """

    delegate: GeminiChatClient | OpenAIChatClient
    audit_path: str | Path

    def __post_init__(self) -> None:
        if not isinstance(self.delegate, (GeminiChatClient, OpenAIChatClient)):
            raise TypeError("request audit supports only the reviewed Gemini/OpenAI adapters")
        self.audit_path = Path(self.audit_path)

    @property
    def provider(self) -> str:
        return self.delegate.provider

    @property
    def model(self) -> str:
        return self.delegate.model

    @property
    def endpoint(self) -> str:
        # Needed only by the existing provider-failure classifier; never logged here.
        return self.delegate.endpoint

    def _append(self, event: dict[str, Any]) -> None:
        path = Path(self.audit_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        line = (_json(event) + "\n").encode("utf-8")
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
        self, messages: list[ChatMessage], *, response_tools: list[dict[str, Any]],
    ) -> str:
        # Both reviewed adapters call this exact pure builder in their transport.
        body = self.delegate._request_payload(messages, response_tools=response_tools)
        encoded = _json(body).encode("utf-8")
        secret = self.delegate.api_key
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
            "schema_version": "six-slot-provider-audit-v1", "event": "request",
            "provider": self.provider, "model": self.model,
            "request_body_sha256": digest,
            "request_body_file": str(blob_path.relative_to(audit_path.parent)),
            "messages": [message.model_dump(mode="json") for message in messages],
            "tools": deepcopy(response_tools),
        }
        self._append(request)
        return digest

    def create_chat_completion_with_tools(
        self, messages: list[ChatMessage], *, response_tools: list[dict[str, Any]],
    ) -> ProviderChatCompletion:
        try:
            digest = self._record_request(messages, response_tools=response_tools)
        except Exception as exc:
            raise RequestAuditError(provider_call_started=False) from exc
        try:
            completion = self.delegate.create_chat_completion_with_tools(
                messages, response_tools=response_tools,
            )
        except Exception as exc:
            try:
                self._append({
                    "event": "exception", "request_body_sha256": digest,
                    "exception_type": type(exc).__name__,
                    "trace": self._safe_trace(getattr(exc, "trace", None)),
                })
            except Exception as audit_exc:
                raise RequestAuditError(
                    provider_call_started=True, request_body_sha256=digest,
                    trace=getattr(exc, "trace", None),
                ) from audit_exc
            raise
        try:
            content = completion.content
            secret = self.delegate.api_key
            redacted = bool(secret and secret in content)
            if redacted:
                content = content.replace(secret, "[REDACTED_PROVIDER_CREDENTIAL]")
            self._append({
                "event": "response", "request_body_sha256": digest,
                "normalized_content": content, "content_credential_redacted": redacted,
                "normalized_content_sha256": hashlib.sha256(completion.content.encode("utf-8")).hexdigest(),
                "trace": self._safe_trace(completion.trace),
            })
        except Exception as exc:
            raise RequestAuditError(
                provider_call_started=True, request_body_sha256=digest,
                trace=completion.trace,
            ) from exc
        return completion
