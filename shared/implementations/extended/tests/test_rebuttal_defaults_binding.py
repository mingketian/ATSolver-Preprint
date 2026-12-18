"""Resume binding for actual default-domain runtime ledgers; no provider calls."""

from copy import deepcopy

import pytest

from agentic_solver.cli import run_rebuttal_matched as cli
from agentic_solver.formal_protocol.rebuttal_defaults import OrderedDefaultProposer, legal_default_proposals
from agentic_solver.formal_protocol.schemas import FormalWorkerAudit, IsolatedFormalWorkloadResult
from test_rebuttal_matched_runtime import m_workload, native_m_loop


@pytest.fixture
def bound_search(native_m_loop):
    run, _ = native_m_loop
    workload = m_workload(8)
    workload.contract.per_action_timeout_sec = 30.0
    card, _, _, _, audit = cli.prepare_input(
        {"horizon": 3, "study_kind": "m-defaults"}, workload, evidence=False)
    presets = legal_default_proposals(card)
    plan = {"study_kind": "m-defaults", "input_audits": {workload.workload_id: audit},
            "protocol_sha256": "a" * 64, "source_snapshot_sha256": "b" * 64}
    expanded = cli.arm_workload(plan, workload, "exhaustive_defaults")
    result = run(expanded, OrderedDefaultProposer(presets, 5, False),
                 allowed=tuple(audit["legal_preset_hashes"].values()))
    result.run.arm_id = "exhaustive_defaults"
    isolated = IsolatedFormalWorkloadResult(
        result=result, worker_audit=FormalWorkerAudit(
            environment_fingerprint_sha256="c" * 64, wall_time_sec=1.0),
    )
    row = dict(cli.base.common_row(plan, workload, 0, "exhaustive_defaults", "formal"),
               status="completed", selected_action_sha256=result.accepted_action_sha256,
               search=isolated.model_dump(mode="json"),
               execution_contract=expanded.contract.model_dump(mode="json"))
    return plan, workload, row


def _validate(plan, workload, row):
    return cli.validate_matched_search_row(row, plan, workload, 0, "exhaustive_defaults", "formal")


def test_complete_real_default_loop_passes_inner_contract_binding(bound_search):
    plan, workload, row = bound_search
    result = _validate(plan, workload, row).result
    assert len(result.run.executions) == len(plan["input_audits"][workload.workload_id]["legal_preset_hashes"])


@pytest.mark.parametrize("defect", (
    "inner_contract", "rhs_count", "tolerance", "memory", "deadline", "proposal_budget",
    "execution_budget", "coverage", "missing_card", "charged_source", "private_action", "enumeration_order",
))
def test_default_resume_rejects_contract_budget_and_binding_tampering(bound_search, defect):
    plan, workload, original = bound_search
    row = deepcopy(original)
    result = row["search"]["result"]
    card = result["public_cards"][0]
    if defect == "inner_contract":
        result["run"]["contract_id"] = workload.contract.contract_id  # Original three-slot contract.
    elif defect == "rhs_count":
        card["rhs_count"] = 2
    elif defect == "tolerance":
        card["target_tolerance"] = 1e-4
    elif defect == "memory":
        card["peak_memory_bytes"] *= 2
    elif defect == "deadline":
        card["workload_deadline_sec"] = 60.0
    elif defect == "proposal_budget":
        card["remaining_proposal_slots"] = 3
    elif defect == "execution_budget":
        card["remaining_execution_slots"] = 3
    elif defect == "coverage":
        result["run"]["executions"][0]["achieved_coverage"] = 0.5
    elif defect == "missing_card":
        result["public_cards"].pop()
    elif defect == "charged_source":
        result["run"]["executions"][0]["source_proposal_index"] = 1
    elif defect == "private_action":
        result["private_proposals"][0]["proposal_sha256"] = "e" * 64
    else:
        result["run"]["proposals"][0]["proposed_action_sha256s"] = ["e" * 64]
    with pytest.raises(ValueError):
        _validate(plan, workload, row)
