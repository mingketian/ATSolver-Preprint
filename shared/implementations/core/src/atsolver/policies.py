from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from atsolver.protocol.native_protocol import native_fixed_default_action
from atsolver.protocol.proposer import ChatFormalProposer, parse_formal_proposal
from atsolver.protocol.schemas import FormalProposalResult, PublicWorkloadCard, WorkloadContract
from atsolver.protocol.sequential_policy import default_sequential_protocol

ATSOLVER_INSTRUCTION = (
    "Assigned adaptive intervention: use structured verified history for bounded global-local search. "
    "Treat each solver/preconditioner pair as a global branch and its scaling, iteration, and setup "
    "parameters as local repair. At every proposal, rank legal nonduplicate global and local revisions "
    "by expected contract feasibility using only the public profile and trusted history. Compare an "
    "untried legal pair when the current branch lacks evidence that a local correction can cross the "
    "contract threshold; retain the current pair when feedback supports a specific causal correction. "
    "On the last remaining slot, still choose the highest-feasibility revision rather than mechanically "
    "reserving it for either exploration or local tuning. Treat direct|none as an ordinary candidate "
    "only when publicly legal, never as an "
    "automatic fallback. STOP without an incumbent only when no legal executable pair or execution "
    "slot remains, or trusted diagnosis reports mathematical infeasibility or a terminal resource failure."
)

POLICIES = ("fixed_default", "one_shot", "independent_best_of_n", "atsolver")


@dataclass
class FixedDefaultProposer:
    contract: dict[str, Any]

    def propose(self, card: PublicWorkloadCard) -> FormalProposalResult:
        action = native_fixed_default_action(WorkloadContract.model_validate(self.contract))
        return parse_formal_proposal(
            json.dumps(action.model_dump(mode="json"), sort_keys=True),
            proposal_origin="deterministic_control",
        )


def policy_budget(policy: str, horizon: int) -> int:
    if policy not in POLICIES:
        raise ValueError(f"unknown policy: {policy}")
    return 1 if policy in {"fixed_default", "one_shot"} else horizon


def policy_options(policy: str, horizon: int) -> dict[str, Any]:
    if policy in {"fixed_default", "one_shot"}:
        return {"history_visibility": "none", "stop_on_first_accepted": True}
    if policy == "independent_best_of_n":
        return {
            "history_visibility": "none",
            "stop_on_first_accepted": False,
            "stop_policy": "independent_abstention",
            "independent_candidate_width": horizon,
            "freeze_public_budget_state": True,
        }
    if policy == "atsolver":
        return {
            "history_visibility": "structured",
            "stop_on_first_accepted": False,
            "stop_policy": "trusted_admissibility",
            "sequential_atsolver_protocol": default_sequential_protocol(),
        }
    raise ValueError(f"unknown policy: {policy}")


def policy_proposer(policy: str, *, prompt: str | None, client=None, contract: dict[str, Any] | None = None):
    if policy == "fixed_default":
        return FixedDefaultProposer(contract)
    if prompt not in {"direct", "expert_guided"}:
        raise ValueError("model policies need prompt 'direct' or 'expert_guided'")
    return ChatFormalProposer(
        client=client,
        arm_instruction=ATSOLVER_INSTRUCTION if policy == "atsolver" else None,
        expert_prior_enabled=prompt == "expert_guided",
    )
