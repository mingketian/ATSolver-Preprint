"""Backward-compatible Regime-S entry point over the unified formal controller."""

from __future__ import annotations

from typing import Any

from agentic_solver.benchmark.cases import BenchmarkCaseSpec
from agentic_solver.formal_protocol.proposer import FormalProposer
from agentic_solver.formal_protocol.schemas import FormalSingleRunResult, FormalWorkload, WorkloadContract
from agentic_solver.formal_protocol.unified_runtime import run_formal_workload


def run_formal_regime_s(
    *,
    run_id: str,
    protocol_sha256: str,
    arm_id: str,
    case_spec: BenchmarkCaseSpec,
    contract: WorkloadContract,
    proposer: FormalProposer,
    epsilon_b: float,
    retrieved_experience: list[dict[str, Any]] | None = None,
) -> FormalSingleRunResult:
    """Normalize one S case and delegate to the same S/M/Q controller."""
    if contract.regime != "S":
        raise ValueError("run_formal_regime_s requires a Regime S contract")
    result = run_formal_workload(
        run_id=run_id,
        protocol_sha256=protocol_sha256,
        arm_id=arm_id,
        workload=FormalWorkload(
            workload_id=case_spec.case_id,
            contract=contract,
            case_specs=[case_spec],
            rhs_seeds=[0],
        ),
        proposer=proposer,
        epsilon_b=epsilon_b,
        retrieved_experience=retrieved_experience,
    )
    return FormalSingleRunResult(
        run=result.run,
        satisfied=result.satisfied,
        accepted_action_sha256=result.accepted_action_sha256,
        attempted_workflow_ids=result.attempted_workflow_ids,
        public_cards=result.public_cards,
        agent_events=result.agent_events,
        policy_decisions=result.policy_decisions,
        reflection_summary=result.reflection_summary,
        terminal_feedback=result.terminal_feedback,
        cost_summary=result.cost_summary,
    )
