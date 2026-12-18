"""No-provider tests for the nonexpert, untuned finite-space study."""
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from agentic_solver.cli import run_rebuttal_matched as cli
from agentic_solver.formal_protocol.manifest import formal_proposal_sha256
from agentic_solver.formal_protocol.rebuttal_defaults import (
    DefaultLLMProposer, OrderedDefaultProposer, legal_default_proposals,
)
from agentic_solver.formal_protocol.rebuttal_matched_analysis import analyze_matched
from test_rebuttal_matched_runtime import m_workload, native_m_loop
from test_rebuttal_portfolio import FakePresetClient, _native_m_card


def card():
    value = _native_m_card(8)
    capabilities = deepcopy(value.action_capabilities)
    capabilities["solver_preconditioner_pairs"] = [
        [s, p] for s in ("gmres", "fgmres", "bicgstab") for p in ("none", "amg", "ilu")
    ] + [["fgmres", "fsai"], ["direct", "none"]]
    return value.model_copy(update={"action_capabilities": capabilities})


def test_all_legal_combinations_not_only_original_five():
    c = card()
    presets = legal_default_proposals(c)
    assert len(presets) == len(c.action_capabilities["solver_preconditioner_pairs"]) == 11
    assert "bicgstab_amg" in presets and "fgmres_ilu" in presets
    for key, proposal in presets.items():
        assert proposal.lifecycle.rhs_per_setup == 8
        if key != "superlu_direct":
            assert proposal.action.configuration["solver"]["max_iter"] == 1000
    assert len({formal_proposal_sha256(p) for p in presets.values()}) == 11


@pytest.mark.parametrize("randomize", [False, True])
def test_full_order_without_replacement_or_free_resampling(randomize):
    c = card()
    presets = legal_default_proposals(c)
    one = OrderedDefaultProposer(presets, 14, randomize)
    two = OrderedDefaultProposer(presets, 14, randomize)
    a = [one.propose(c) for _ in range(len(presets))]
    b = [two.propose(c) for _ in range(len(presets))]
    assert a == b
    assert {formal_proposal_sha256(row.proposal) for row in a} == {
        formal_proposal_sha256(p) for p in presets.values()}
    assert one.propose(c).proposal.kind == "stop"


@pytest.mark.parametrize("response", [
    '{"preset_id":"gmres_ilu","max_iter":3}', '{"preset_id":"invented"}',
    '{"preset_id":"gmres_none","preset_id":"fgmres_none"}', 'not json',
])
def test_invalid_llm_choice_is_one_charged_response(response):
    c = card()
    client = FakePresetClient(response)
    result = DefaultLLMProposer(client, legal_default_proposals(c)).propose(c)
    assert result.status == "malformed"
    assert len(client.requests) == 1


def test_actual_request_and_action_use_identical_expanded_domain():
    c = card()
    presets = legal_default_proposals(c)
    client = FakePresetClient('{"preset_id":"bicgstab_amg"}')
    proposer = DefaultLLMProposer(client, presets)
    first, second = proposer.propose(c), proposer.propose(c)
    assert first.proposal == second.proposal == presets["bicgstab_amg"]
    assert len(client.requests) == 2  # Repeat not replaced with another action.
    messages, tools = client.requests[0]
    assert set(tools[0]["input_schema"]["properties"]["preset_id"]["enum"]) == set(presets)
    payload = json.loads(messages[-1].content)
    assert set(payload["action_space"]["complete_frozen_presets"]) == set(presets)


@pytest.fixture
def plan(monkeypatch):
    monkeypatch.setattr(cli.base, "source_snapshot", lambda: {"offline": "a" * 64})
    return cli.prepare_plan(SimpleNamespace(
        study="m-defaults", repetitions=1, provider_config=None, control_bundle=None))


def test_defaults_are_separate_315_searches_no_development_prior(plan):
    cli.validate_plan(plan)
    assert plan["arms"] == cli.D_ARMS
    assert len(cli.task_order(plan, "formal")) == 315
    assert len(cli.task_order(plan, "smoke")) == 9
    assert plan["control_bundle"] is None
    assert "not budget matched" in plan["definitions"]["enumeration"]


def test_exhaustive_budget_is_explicit_not_hidden_in_three_slots(plan):
    w = cli.FormalWorkload.model_validate(plan["workloads"][0])
    plan["input_audits"] = {w.workload_id: {"legal_preset_hashes": {str(i): str(i) for i in range(11)}}}
    reference = cli.arm_workload(plan, w, "exhaustive_defaults")
    assert reference.contract.proposal_budget == reference.contract.trusted_execution_budget == 11
    assert reference.contract.workload_deadline_sec == 390
    assert reference.contract.target_tolerance == w.contract.target_tolerance
    assert reference.contract.peak_memory_bytes == w.contract.peak_memory_bytes
    assert cli.arm_workload(plan, w, "atsolver_defaults") == w
    assert w.contract.proposal_budget == 3


@pytest.mark.parametrize("key,value", [("max_iter", 2000), ("krylov_dim", 40)])
def test_plan_rejects_default_parameter_changes(plan, key, value):
    plan["parameter_domain"][key] = value
    with pytest.raises(ValueError, match="domain"):
        cli.validate_plan(plan)


def test_exhaustive_real_loop_executes_every_configuration(native_m_loop):
    run, sessions = native_m_loop
    w = m_workload(8)
    w.contract.per_action_timeout_sec = 30.0
    c, _, _, _, audit = cli.prepare_input({"horizon": 3, "study_kind": "m-defaults"}, w, evidence=False)
    presets = legal_default_proposals(c)
    bound = {"study_kind": "m-defaults", "input_audits": {w.workload_id: audit}}
    expanded = cli.arm_workload(bound, w, "exhaustive_defaults")
    result = run(expanded, OrderedDefaultProposer(presets, 42, False),
                 allowed=tuple(audit["legal_preset_hashes"].values()))
    assert result.satisfied
    assert len(result.run.proposals) == len(result.run.executions) == len(presets)
    assert len(sessions) == len(presets)
    assert {e.action_sha256 for e in result.run.executions} == set(audit["legal_preset_hashes"].values())


def test_summary_marks_unrun_unknown_and_unequal_budget(plan):
    plan.update(protocol_sha256="a" * 64, run_kind="formal", input_audits={
        w["workload_id"]: {"legal_preset_hashes": {str(i): str(i) for i in range(11)}}
        for w in plan["workloads"]})
    result = analyze_matched(plan, [], [], bootstrap_samples=0)
    assert result["expected_tasks"] == 315 and result["completed_tasks"] == 0
    k = result["by_rhs_count"]["32"]
    assert k["arms"]["exhaustive_defaults"]["complete_enumerations"] == 0
    assert k["arms"]["exhaustive_defaults"]["incomplete_or_unknown_enumerations"] == 35
    assert k["contrasts"]["atsolver_defaults_vs_exhaustive_defaults"]["budget_matched"] is False
    assert k["contrasts"]["atsolver_defaults_vs_random_defaults"]["budget_matched"] is True
