"""Exact-preset controls for the matched multi-RHS rebuttal experiment.

These adapters do not execute, retry, resample, or change the frozen numerical
portfolio. The runtime owns all proposal/execution charging and duplicate gates.
Construct a fresh proposer for each workload/repetition. Keep structured history
inside the runtime so verifier time can be excluded without guessing a phase.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Sequence

from agentic_solver.formal_protocol.action_identity import public_action_prompt_projection
from agentic_solver.formal_protocol.manifest import canonical_sha256, formal_proposal_sha256
from agentic_solver.formal_protocol.projector import assert_identity_free
from agentic_solver.formal_protocol.proposer import (
    ChatFormalProposer, FormalChatClient, FormalProposer, formal_messages,
    parse_formal_proposal,
)
from agentic_solver.formal_protocol.rebuttal_feedback import AuditedFormalChatClient
from agentic_solver.formal_protocol.rq3_m_controls import (
    FrozenRQ3MControlBundle, FrozenRQ3MExpertProposer, FrozenRQ3MModelSearchProposer,
    FrozenRQ3MRankerProposer, instantiate_rq3_m_action,
    load_frozen_rq3_m_control_bundle, native_rq3_m_portfolio,
)
from agentic_solver.formal_protocol.schemas import (
    FormalActionProposal, FormalProposalResult, PublicWorkloadCard,
)
from agentic_solver.providers.schemas import ChatMessage
from agentic_solver.providers._http_common import strict_json_loads

PresetMethod = Literal["restricted_llm", "model_based", "random", "expert", "ranker"]
PRESET_TOOL_NAME = "select_rq3_m_preset"
DEPLOYMENT_PHASES = ("preprocess_time_sec", "setup_time_sec", "solve_time_sec")


def portfolio_sha256() -> str:
    """Bind full normalized configurations, not just five branch names."""
    return canonical_sha256([entry.model_dump(mode="json") for entry in native_rq3_m_portfolio()])


def legal_preset_proposals(card: PublicWorkloadCard) -> dict[str, FormalActionProposal]:
    """Instantiate the shared, publicly legal subset at the actual batch size."""
    if card.regime != "M" or card.sequence_length != 1:
        raise ValueError("The matched five-preset portfolio requires single-matrix regime M")
    presets = {}
    for entry in native_rq3_m_portfolio():
        result = instantiate_rq3_m_action(entry, card)
        if result.status == "parsed" and result.proposal is not None:
            presets[entry.action_id] = result.proposal
        elif result.status != "not_applicable":
            raise ValueError("Canonical portfolio instantiation failed")
    return presets


def allowed_preset_action_sha256s(card: PublicWorkloadCard) -> list[str]:
    return [formal_proposal_sha256(proposal) for proposal in legal_preset_proposals(card).values()]


def validate_control_bundle(
    bundle: FrozenRQ3MControlBundle, *, expected_bundle_sha256: str,
    evaluation_provenance_sha256s: Sequence[str],
    expected_portfolio_sha256: str | None = None,
) -> dict[str, Any]:
    """Revalidate seal, exact portfolio and development/evaluation group split.

Provenance IDs must be the frozen family/provenance groups supplied by the
population manifest. This function cannot infer a missing family grouping.
"""
    checked = FrozenRQ3MControlBundle.model_validate_json(bundle.model_dump_json())
    if checked.artifact_sha256 != expected_bundle_sha256:
        raise ValueError("Frozen control bundle artifact hash mismatch")
    expected = portfolio_sha256()
    actual = canonical_sha256([entry.model_dump(mode="json") for entry in checked.portfolio])
    if actual != expected or (expected_portfolio_sha256 is not None and expected != expected_portfolio_sha256):
        raise ValueError("Control bundle does not contain the exact frozen five-preset portfolio")
    evaluation = set(evaluation_provenance_sha256s)
    if not evaluation or any(not isinstance(value, str) or len(value) != 64 for value in evaluation):
        raise ValueError("Nonempty frozen evaluation provenance groups are required")
    overlap = evaluation.intersection(checked.source_provenance_sha256s)
    if overlap:
        raise ValueError("Development/evaluation provenance overlap: " + ",".join(sorted(overlap)))
    return {
        "control_bundle_artifact_sha256": checked.artifact_sha256,
        "control_bundle_content_sha256": canonical_sha256(checked.model_dump(mode="json")),
        "portfolio_sha256": actual,
        "development_provenance_sha256s": sorted(checked.source_provenance_sha256s),
        "evaluation_provenance_sha256s": sorted(evaluation),
        "evaluation_updates_saved": False,
    }


def load_control_bundle(
    path: str | Path, *, expected_bundle_sha256: str,
    evaluation_provenance_sha256s: Sequence[str],
    expected_portfolio_sha256: str | None = None,
) -> tuple[FrozenRQ3MControlBundle, dict[str, Any]]:
    bundle = load_frozen_rq3_m_control_bundle(Path(path))
    audit = validate_control_bundle(
        bundle, expected_bundle_sha256=expected_bundle_sha256,
        evaluation_provenance_sha256s=evaluation_provenance_sha256s,
        expected_portfolio_sha256=expected_portfolio_sha256,
    )
    return bundle, audit


def _finite_nonnegative(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) and value >= 0 else None


def project_deployment_feedback(card: PublicWorkloadCard) -> PublicWorkloadCard:
    """Feed the old model search full-batch deployment, never verifier-inclusive runtime."""
    history = deepcopy(card.public_history)
    for row in history:
        feedback = row.get("feedback")
        if not isinstance(feedback, dict):
            if "scalar_feedback" in row:
                raise ValueError("Deployment projection requires structured phase feedback, not legacy scalar runtime")
            continue
        if type(feedback.get("accepted")) is not bool:
            raise ValueError("Deployment projection requires explicit accepted/rejected feedback")
        phases = [_finite_nonnegative(feedback.get(key)) for key in DEPLOYMENT_PHASES]
        if feedback["accepted"] and any(value is None for value in phases):
            raise ValueError("Accepted deployment feedback lacks measured phase costs")
        row["scalar_feedback"] = {
            "accepted": feedback["accepted"],
            "true_relative_residual": feedback.get("true_relative_residual"),
            "achieved_coverage": feedback.get("achieved_coverage"),
            "runtime_sec": sum(phases) if all(value is not None for value in phases) else None,
            "peak_rss_bytes": feedback.get("peak_rss_bytes"),
        }
    return card.model_copy(update={"public_history": history})


def enforce_preset_membership(result: FormalProposalResult, card: PublicWorkloadCard) -> FormalProposalResult:
    """Reject any parameter/lifecycle drift; do not repair or issue another call."""
    if result.status != "parsed" or result.proposal is None or result.proposal.kind == "stop":
        return result
    if formal_proposal_sha256(result.proposal) in allowed_preset_action_sha256s(card):
        return result
    return result.model_copy(update={
        "status": "malformed", "proposal": None,
        "error_message": "proposal_outside_exact_five_preset_allowlist",
    })


def _stop() -> FormalProposalResult:
    return parse_formal_proposal('{"kind":"stop"}', proposal_origin="deterministic_control")


def preset_tools(card: PublicWorkloadCard, *, presets=None) -> list[dict[str, Any]]:
    ids = list(legal_preset_proposals(card) if presets is None else presets)
    if not ids:
        return []
    return [{
        "name": PRESET_TOOL_NAME,
        "description": "Select exactly one complete frozen preset; no parameters or lifecycle overrides are permitted.",
        "input_schema": {
            "type": "object", "properties": {"preset_id": {"type": "string", "enum": ids}},
            "required": ["preset_id"], "additionalProperties": False,
        },
    }]


def preset_tool_call_adapter(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Provider normalization only: preserve the ID for audited deterministic expansion."""
    if name != PRESET_TOOL_NAME or not isinstance(arguments, dict):
        raise ValueError("Undeclared preset selection tool")
    if set(arguments) != {"preset_id"} or not isinstance(arguments["preset_id"], str):
        raise ValueError("A preset selection must contain only one string preset_id")
    return dict(arguments)


def _preset_messages(card: PublicWorkloadCard, *, presets=None) -> list[ChatMessage]:
    messages = formal_messages(card)
    payload = json.loads(messages[-1].content)
    payload["action_space"] = {
        "complete_frozen_presets": {
            key: {"action": public_action_prompt_projection(value.action.model_dump(mode="json")),
                  "lifecycle": value.lifecycle.model_dump(mode="json")}
            for key, value in (legal_preset_proposals(card) if presets is None else presets).items()
        },
    }
    payload["output_contract"] = {"tool": PRESET_TOOL_NAME, "arguments": {"preset_id": "one declared preset ID"}}
    assert_identity_free(payload)
    restriction = (
        "You configure a sparse numerical workload through the pinned native drivers. "
        "Trusted code owns legality, numerical execution, residual verification, resource accounting, "
        "and acceptance. Feasibility under the complete residual, coverage, time, memory, and method "
        "contract is lexicographically primary; a smaller residual alone is not acceptance. "
        "Use the supplied Recommendation Agent state for the initial or accepted-anchor decision "
        "and Fixing Agent state only for a diagnosis-responsive revision. Use only supplied history, "
        "trusted handoffs, and advisory frozen retrieval; do not infer an unseen execution or success. "
        "This experiment restricts the action space to the complete frozen presets in action_space. "
        f"Call only {PRESET_TOOL_NAME} with one preset_id. Do not supply numerical parameters, "
        "lifecycle overrides, alternative tools, prose, or STOP. Every response consumes a proposal "
        "slot; illegal or repeated choices are charged without replacement. The trusted mapping "
        "uses the actual declared RHS batch size. Optimize feasible complete-batch deployment "
        "preprocess_time_sec + setup_time_sec + solve_time_sec; verification and search are separate."
    )
    return [
        ChatMessage(role="system", content=restriction),
        ChatMessage(role="user", content=json.dumps(payload, sort_keys=True, allow_nan=False)),
    ]


@dataclass
class _PresetRequestAdapter:
    client: FormalChatClient
    card: PublicWorkloadCard
    presets: dict | None = None
    original_content_sha256: str | None = None

    def __getattr__(self, name: str):
        if name not in {"provider", "model", "endpoint"}:
            raise AttributeError(name)
        return getattr(self.client, name)

    def create_chat_completion_with_tools(self, messages, *, response_tools):
        # Request auditing happens inside this call and therefore sees the
        # exact restricted tool, not the unused general grammar supplied above.
        completion = self.client.create_chat_completion_with_tools(
            messages, response_tools=preset_tools(self.card, presets=self.presets))
        self.original_content_sha256 = hashlib.sha256(completion.content.encode("utf-8")).hexdigest()
        if completion.trace.status != "success":
            return completion
        try:
            arguments = strict_json_loads(completion.content, label="restricted preset response")
            preset_tool_call_adapter(PRESET_TOOL_NAME, arguments)
            presets = legal_preset_proposals(self.card) if self.presets is None else self.presets
            proposal = presets[arguments["preset_id"]]
            content = proposal.model_dump_json()
        except (ValueError, KeyError, TypeError):
            # Keep one charged malformed response. Never substitute another ID.
            content = "invalid_restricted_preset_selection"
        return completion.model_copy(update={"content": content})


@dataclass
class RestrictedPresetLLMProposer:
    client: FormalChatClient

    def propose(self, card: PublicWorkloadCard) -> FormalProposalResult:
        if not legal_preset_proposals(card):
            return _stop()
        adapter = _PresetRequestAdapter(self.client, card)
        result = ChatFormalProposer(client=adapter, message_builder=_preset_messages).propose(card)
        if adapter.original_content_sha256 is not None:
            result = result.model_copy(update={"raw_text_sha256": adapter.original_content_sha256})
        return enforce_preset_membership(result, card)


@dataclass
class RandomPresetProposer:
    seed: int
    _order: list[str] | None = field(default=None, init=False)
    _selected: set[str] = field(default_factory=set, init=False)
    _legal_signature: tuple[str, ...] | None = field(default=None, init=False)

    def propose(self, card: PublicWorkloadCard) -> FormalProposalResult:
        presets = legal_preset_proposals(card)
        signature = tuple(formal_proposal_sha256(item) for item in presets.values())
        if self._order is None:
            self._order = list(presets)
            self._legal_signature = signature
            random.Random(self.seed).shuffle(self._order)
        elif signature != self._legal_signature:
            raise ValueError("Random proposer must not be reused across different workload action spaces")
        attempted = {
            canonical_sha256({"action": public_action_prompt_projection(row["action"]),
                              "lifecycle": row.get("lifecycle")})
            for row in card.public_history if isinstance(row.get("action"), dict)
        }
        for preset_id in self._order:
            proposal = presets[preset_id]
            key = canonical_sha256({"action": public_action_prompt_projection(proposal.action.model_dump(mode="json")),
                                    "lifecycle": proposal.lifecycle.model_dump(mode="json")})
            if preset_id in self._selected or key in attempted:
                continue
            self._selected.add(preset_id)
            return parse_formal_proposal(proposal.model_dump_json(), proposal_origin="deterministic_control")
        return _stop()


@dataclass
class FrozenPresetControlProposer:
    delegate: FormalProposer
    bundle: FrozenRQ3MControlBundle
    binding: dict[str, Any]

    def propose(self, card: PublicWorkloadCard) -> FormalProposalResult:
        expected = self.binding["control_bundle_content_sha256"]
        if canonical_sha256(self.bundle.model_dump(mode="json")) != expected:
            raise ValueError("Frozen control bundle changed before evaluation")
        result = self.delegate.propose(project_deployment_feedback(card))
        if canonical_sha256(self.bundle.model_dump(mode="json")) != expected:
            raise ValueError("Evaluation attempted to update the frozen control bundle")
        return enforce_preset_membership(result, card)


def create_proposer(
    method: PresetMethod, *, seed: int = 0, client: FormalChatClient | None = None,
    bundle: FrozenRQ3MControlBundle | None = None, expected_bundle_sha256: str | None = None,
    evaluation_provenance_sha256s: Sequence[str] = (),
    expected_portfolio_sha256: str | None = None, audit_path: str | Path | None = None,
) -> FormalProposer:
    """Create one workload-local proposer; live requests require the exact-body audit."""
    if expected_portfolio_sha256 is not None and expected_portfolio_sha256 != portfolio_sha256():
        raise ValueError("Frozen portfolio hash mismatch")
    if method == "random":
        return RandomPresetProposer(seed=seed)
    if method == "restricted_llm":
        if client is None:
            raise ValueError("Restricted LLM requires an audited provider client")
        if not isinstance(client, AuditedFormalChatClient):
            if audit_path is None:
                raise ValueError("Restricted LLM requires an exact-request audit path")
            client = AuditedFormalChatClient(client, audit_path)
        # The general native adapter cannot parse the preset-ID tool. This is
        # configured before both request recording and the sole provider call.
        client.delegate.response_tool_call_adapter = preset_tool_call_adapter
        return RestrictedPresetLLMProposer(client=client)
    controls = {"model_based": FrozenRQ3MModelSearchProposer, "expert": FrozenRQ3MExpertProposer, "ranker": FrozenRQ3MRankerProposer}
    if method not in controls:
        raise ValueError(f"Unknown matched-portfolio method: {method}")
    if bundle is None or expected_bundle_sha256 is None:
        raise ValueError("Frozen development control bundle and its expected artifact hash are required")
    binding = validate_control_bundle(
        bundle, expected_bundle_sha256=expected_bundle_sha256,
        evaluation_provenance_sha256s=evaluation_provenance_sha256s,
        expected_portfolio_sha256=expected_portfolio_sha256,
    )
    # Private copy: no proposer can mutate another arm's development prior.
    frozen = FrozenRQ3MControlBundle.model_validate_json(bundle.model_dump_json())
    return FrozenPresetControlProposer(delegate=controls[method](frozen), bundle=frozen, binding=binding)
