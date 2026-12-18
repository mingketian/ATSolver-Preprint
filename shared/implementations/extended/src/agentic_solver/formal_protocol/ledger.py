"""Conservation checks for proposal, execution, provider, and physical costs."""

from __future__ import annotations

from agentic_solver.formal_protocol.schemas import (
    ExecutionCharge,
    FormalRunRecord,
    PhysicalCostLedger,
    ProposalCharge,
    TerminalOutcome,
)


class FormalRunLedger:
    """Mutable builder whose output is an immutable typed formal-run record."""

    def __init__(self, *, run_id: str, protocol_sha256: str, workload_id: str, contract_id: str, arm_id: str) -> None:
        self.run_id = run_id
        self.protocol_sha256 = protocol_sha256
        self.workload_id = workload_id
        self.contract_id = contract_id
        self.arm_id = arm_id
        self.proposals: list[ProposalCharge] = []
        self.executions: list[ExecutionCharge] = []

    def charge_proposal(self, charge: ProposalCharge) -> None:
        if charge.proposal_index != len(self.proposals):
            raise ValueError("proposal_index must be contiguous and zero-based")
        self.proposals.append(charge)

    def charge_execution(self, charge: ExecutionCharge) -> None:
        if charge.execution_index != len(self.executions):
            raise ValueError("execution_index must be contiguous and zero-based")
        if charge.source_proposal_index >= len(self.proposals):
            raise ValueError("trusted execution references an unknown proposal slot")
        proposal = self.proposals[charge.source_proposal_index]
        if charge.action_sha256 not in proposal.proposed_action_sha256s:
            raise ValueError("trusted execution action must belong to its charged proposal policy")
        if not charge.accepted and charge.failure_label in {None, "", "none", "accepted"}:
            raise ValueError("rejected trusted execution requires a real failure label")
        self.executions.append(charge)

    def finalize(
        self,
        *,
        terminal_outcome: TerminalOutcome,
        workload_wall_time_sec: float,
        analysis_time_sec: float = 0.0,
        time_to_first_verified_solution_sec: float | None = None,
        replay_certificate_sha256: str | None = None,
    ) -> FormalRunRecord:
        proposal_time = sum(item.provider_latency_sec for item in self.proposals)
        execution_time = sum(_charged_execution_wall_time(item) for item in self.executions)
        if workload_wall_time_sec + 1e-12 < execution_time:
            raise ValueError("workload wall time cannot be smaller than trusted execution component time")
        if (
            time_to_first_verified_solution_sec is not None
            and time_to_first_verified_solution_sec > workload_wall_time_sec + 1e-12
        ):
            raise ValueError("time to first verified solution cannot exceed workload wall time")
        physical = PhysicalCostLedger(
            analysis_time_sec=analysis_time_sec,
            proposal_wall_time_sec=proposal_time,
            trusted_execution_wall_time_sec=execution_time,
            trusted_execution_startup_time_sec=sum(
                float(item.action_worker_startup_time_sec or 0.0) for item in self.executions
            ),
            trusted_numerical_lifecycle_time_sec=sum(
                _charged_numerical_time(item) for item in self.executions
            ),
            controller_overhead_sec=max(
                0.0,
                workload_wall_time_sec - analysis_time_sec - proposal_time - execution_time,
            ),
            time_to_first_verified_solution_sec=time_to_first_verified_solution_sec,
            workload_wall_time_sec=workload_wall_time_sec,
            peak_rss_bytes=max((item.peak_rss_bytes or 0 for item in self.executions), default=0),
            provider_cost_usd=sum(item.provider_cost_usd for item in self.proposals),
            provider_pricing_complete=bool(self.proposals)
            and all(item.provider_cost_known for item in self.proposals),
            input_tokens=sum(item.input_tokens for item in self.proposals),
            output_tokens=sum(item.output_tokens for item in self.proposals),
        )
        return FormalRunRecord(
            run_id=self.run_id,
            protocol_sha256=self.protocol_sha256,
            workload_id=self.workload_id,
            contract_id=self.contract_id,
            arm_id=self.arm_id,
            proposals=self.proposals,
            executions=self.executions,
            physical_cost=physical,
            terminal_outcome=terminal_outcome,
            replay_certificate_sha256=replay_certificate_sha256,
        )


def _charged_execution_wall_time(charge: ExecutionCharge) -> float:
    """Charge the isolated action wall clock; fall back to measured components."""
    if charge.action_worker_wall_time_sec is not None:
        return float(charge.action_worker_wall_time_sec)
    return sum(
        float(value or 0.0)
        for value in (
            charge.preprocess_time_sec,
            charge.setup_time_sec,
            charge.solve_time_sec,
            charge.verify_time_sec,
        )
    )


def _charged_numerical_time(charge: ExecutionCharge) -> float:
    if charge.action_worker_numerical_time_sec is not None:
        return float(charge.action_worker_numerical_time_sec)
    return sum(
        float(value or 0.0)
        for value in (
            charge.preprocess_time_sec,
            charge.setup_time_sec,
            charge.solve_time_sec,
            charge.verify_time_sec,
        )
    )
