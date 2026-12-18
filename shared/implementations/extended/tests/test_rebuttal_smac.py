"""Offline real-SMAC tests with fabricated verifier records, never solver/API runs."""

from __future__ import annotations

import json
import pickle
from copy import deepcopy
from types import SimpleNamespace

import pytest

from agentic_solver.formal_protocol.manifest import formal_proposal_sha256
from agentic_solver.formal_protocol.rebuttal_portfolio import legal_preset_proposals
from agentic_solver.formal_protocol.rebuttal_smac import (
    DomainRestrictedProposer, FinitePresetSMACProposer, ParameterMessageBuilder,
    ParameterSMACProposer, SharedParameterDomain, SMACProtocolError,
    make_parameter_proposer, parameter_domain_spec,
)
from agentic_solver.formal_protocol.proposer import parse_formal_proposal
from agentic_solver.formal_protocol.schemas import FormalActionProposal
from test_rebuttal_feedback import _card
from test_rebuttal_portfolio import _native_m_card


def _record(proposal, index, *, accepted=True, solve=0.1, **feedback):
    return {
        "proposal_index": index, "action_sha256": formal_proposal_sha256(proposal),
        "action": proposal.action.model_dump(mode="json"),
        "lifecycle": proposal.lifecycle.model_dump(mode="json"),
        "feedback": {"accepted": accepted, "failure_label": "none" if accepted else "timeout",
                     "solve_time_sec": solve, "preprocess_time_sec": 0.2,
                     "setup_time_sec": 0.3, "verify_time_sec": 40.0, **feedback},
    }


def _events(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def _require_smac():
    pytest.importorskip("smac")


def test_shared_parameter_spec_is_explicitly_restricted_and_roundtrips():
    domain = SharedParameterDomain.from_card(_card())
    assert "not_full_native_grammar" in parameter_domain_spec()["scope"]
    assert set(domain.templates) == {"_".join(pair) for pair in
                                     _card().action_capabilities["solver_preconditioner_pairs"]}
    assert domain == pickle.loads(pickle.dumps(domain))
    for branch, template in domain.templates.items():
        assert domain.validate(template)
        assert domain.spec()["branches"][branch]["template"] == template.model_dump(mode="json")


def test_all_publicly_legal_iterative_branches_included_with_conditional_fields():
    card = _card()
    pairs = [[s, p] for s in ("pcg", "gmres", "fgmres", "bicgstab")
             for p in ("none", "amg", "ilu", "fsai") if (s, p) != ("pcg", "ilu")]
    capabilities = deepcopy(card.action_capabilities)
    capabilities["solver_preconditioner_pairs"] = pairs
    domain = SharedParameterDomain.from_card(card.model_copy(update={"action_capabilities": capabilities}))
    assert len(domain.templates) == 15
    assert "solver.krylov_dim" not in domain.active_fields("pcg_amg")
    assert "solver.krylov_dim" in domain.active_fields("fgmres_fsai")
    assert "preconditioner.ilu.drop_threshold" not in domain.active_fields("gmres_none")
    for config in domain.configspace(0).sample_configuration(40):
        proposal = domain.decode(dict(config))
        assert domain.validate(proposal)


def test_shared_space_excludes_numerically_inactive_fields_from_both_methods():
    card = _card()
    capabilities = deepcopy(card.action_capabilities)
    capabilities["solver_preconditioner_pairs"] = [
        ["gmres", preconditioner] for preconditioner in ("none", "ilu", "amg", "fsai")
    ]
    card = card.model_copy(update={"action_capabilities": capabilities})
    domain = SharedParameterDomain.from_card(card)
    inactive = {
        "preconditioner.ilu.max_nnz_row", "preconditioner.ilu.drop_threshold",
        "preconditioner.fsai.max_nnz_row", "preconditioner.fsai.threshold",
    }
    spec = domain.spec()
    assert spec["schema"] == "rebuttal-tunable-shared-space-v2"
    assert set(spec["frozen_inactive_fields"]) == inactive
    assert inactive.isdisjoint(spec["fields"])
    assert inactive.isdisjoint(domain.configspace(0))
    assert set(domain.active_fields("gmres_ilu")) == {
        "solver.max_iter", "solver.krylov_dim", "preconditioner.ilu.fill_level",
    }
    assert set(domain.active_fields("gmres_fsai")) == {
        "solver.max_iter", "solver.krylov_dim", "preconditioner.fsai.max_steps",
        "preconditioner.fsai.max_step_size", "preconditioner.fsai.kap_tolerance",
    }
    assert domain.templates["gmres_ilu"].action.configuration["preconditioner"]["ilu"]["type"] == "bj-iluk"
    assert domain.templates["gmres_fsai"].action.configuration["preconditioner"]["fsai"]["algo_type"] == "bj-afsai"
    prompt = json.loads(ParameterMessageBuilder(domain)(card)[1].content)
    assert prompt["mandatory_shared_parameter_domain"] == spec


@pytest.mark.parametrize("family,field,value", [
    ("ilu", "max_nnz_row", 100), ("ilu", "drop_threshold", 0.1),
    ("fsai", "max_nnz_row", 50), ("fsai", "threshold", 0.1),
])
def test_inactive_fields_remain_at_defaults_and_cannot_consume_search_dimensions(family, field, value):
    card = _card()
    capabilities = deepcopy(card.action_capabilities)
    capabilities["solver_preconditioner_pairs"] = [["gmres", family]]
    domain = SharedParameterDomain.from_card(card.model_copy(update={"action_capabilities": capabilities}))
    template = domain.templates[f"gmres_{family}"]
    assert domain.validate(template)
    payload = template.model_dump(mode="json")
    assert payload["action"]["configuration"]["preconditioner"][family][field] != value
    payload["action"]["configuration"]["preconditioner"][family][field] = value
    assert not domain.validate(FormalActionProposal.model_validate(payload))
    values = dict(domain.configspace(0).get_default_configuration())
    values[f"preconditioner.{family}.{field}"] = value
    with pytest.raises(ValueError, match="exactly its active"):
        domain.decode(values)


@pytest.mark.parametrize("path,value", [
    ("solver.max_iter", 2001), ("solver.krylov_dim", 9),
    ("solver.max_iter", True), ("solver.max_iter", 100.1),
])
def test_bounds_not_just_tool_schema_enforced(path, value):
    domain = SharedParameterDomain.from_card(_card())
    values = dict(domain.configspace(0).get_default_configuration())
    values[path] = value
    with pytest.raises(ValueError):
        domain.decode(values)


def test_validator_rejects_frozen_knobs_and_lifecycle_even_if_native_legal():
    domain = SharedParameterDomain.from_card(_card())
    payload = domain.templates["gmres_ilu"].model_dump(mode="json")
    payload["action"]["configuration"]["preconditioner"]["ilu"]["reordering"] = 1
    assert not domain.validate(FormalActionProposal.model_validate(payload))
    payload = domain.templates["gmres_none"].model_dump(mode="json")
    payload["lifecycle"]["initial_guess"] = "warm_start"
    # Invalid lifecycle may be rejected even before the domain validator.
    try:
        changed = FormalActionProposal.model_validate(payload)
    except ValueError:
        pass
    else:
        assert not domain.validate(changed)
    assert domain.validate(FormalActionProposal(kind="stop"))


def test_parameter_prompt_uses_exact_same_domain_without_claiming_full_grammar():
    card = _card()
    domain = SharedParameterDomain.from_card(card)
    messages = ParameterMessageBuilder(domain)(card)
    payload = json.loads(messages[1].content)
    assert payload["mandatory_shared_parameter_domain"] == domain.spec()
    assert "syntactic superset" in messages[0].content
    assert "minimize(solve_time_sec)" in payload["objective"]
    with pytest.raises(ValueError, match="zero incumbent"):
        ParameterMessageBuilder(domain)(_card(relative_margin=0.05))


def test_real_smac_three_charged_trials_last_tell_and_phase_objective(tmp_path):
    _require_smac()
    card = _native_m_card(8)
    path = tmp_path / "smac.jsonl"
    proposer = FinitePresetSMACProposer(legal_preset_proposals(card), trace_path=path, budget=3)
    proposer = pickle.loads(pickle.dumps(proposer))  # Spawn before lazy SMAC initialization.
    history = []
    for index in range(3):
        result = proposer.propose(card.model_copy(update={"public_history": history}))
        assert result.status == "parsed" and result.provider_trace is None
        history.append(_record(result.proposal, index, accepted=index != 1, solve=0.1 + index))
    assert len([row for row in _events(path) if row["event"] == "tell"]) == 2
    proposer.finalize_search(history)
    proposer.finalize_search(history)  # Idempotent, no double tell.
    events = _events(path)
    assert events[0]["initial_design"] == "one_charged_default_configuration"
    assert events[0]["max_config_calls"] == events[0]["retrain_after"] == 1
    asks = [row for row in events if row["event"] == "ask"]
    tells = [row for row in events if row["event"] == "tell"]
    assert len(asks) == len(tells) == 3
    assert asks[0]["configuration"] == {"preset_id": "gmres_none"}
    assert len({row["action_sha256"] for row in asks}) == 3
    assert tells[0]["objective_cost_sec"] == pytest.approx(0.6)  # Excludes 40s verification.
    assert tells[1]["objective_cost_sec"] == 1e6
    assert proposer.optimizer_wall_time_sec > 0
    assert proposer.optimizer_wall_time_sec == pytest.approx(
        sum(row.get("optimizer_wall_time_sec", 0) for row in events))
    with pytest.raises(SMACProtocolError, match="beyond"):
        proposer.propose(card.model_copy(update={"public_history": history}))


def test_real_parameter_smac_six_evaluations_and_solve_only(tmp_path):
    _require_smac()
    card = _card()
    domain = SharedParameterDomain.from_card(card)
    path = tmp_path / "parameters.jsonl"
    proposer = ParameterSMACProposer(domain, trace_path=path)
    history = []
    for index in range(6):
        result = proposer.propose(card.model_copy(update={"public_history": history}))
        assert domain.validate(result.proposal)
        history.append(_record(result.proposal, index, solve=(index + 1) / 10))
    proposer.finalize_search(history)
    events = _events(path)
    asks = [row for row in events if row["event"] == "ask"]
    assert len(asks) == 6
    assert asks[-1]["model_audit"]["training_rows"] == [1, 2, 3, 4, 5]
    assert asks[-1]["model_audit"]["prediction_batches"] > 0
    assert asks[-1]["model_audit"]["acquisition_batches"] > 0
    assert all(warning["classification"] == "upstream_debug_timing_empty_mean"
               for row in asks for warning in row["warnings"])
    tells = [row for row in events if row["event"] == "tell"]
    assert [row["objective_cost_sec"] for row in tells] == pytest.approx([.1, .2, .3, .4, .5, .6])


def test_exhausted_finite_space_charges_stop_not_free_resampling(tmp_path):
    _require_smac()
    card = _native_m_card(2)
    path = tmp_path / "finite.jsonl"
    presets = legal_preset_proposals(card)
    proposer = FinitePresetSMACProposer({"gmres_none": presets["gmres_none"]},
                                       trace_path=path, budget=3)
    action = proposer.propose(card).proposal
    history = [_record(action, 0)]
    assert proposer.propose(card.model_copy(update={"public_history": history})).proposal.kind == "stop"
    assert proposer.propose(card.model_copy(update={"public_history": history})).proposal.kind == "stop"
    proposer.finalize_search(history)
    assert len([row for row in _events(path) if row["event"] == "ask"]) == 1
    assert len([row for row in _events(path) if row["event"] == "charged_stop"]) == 2


@pytest.mark.parametrize("corruption", ["missing", "hash", "missing_time", "unknown_acceptance"])
def test_unknown_or_mismatched_feedback_never_becomes_failure(tmp_path, corruption):
    _require_smac()
    card = _native_m_card(2)
    proposer = FinitePresetSMACProposer(legal_preset_proposals(card), trace_path=tmp_path / "x.jsonl")
    action = proposer.propose(card).proposal
    history = [_record(action, 0)]
    if corruption == "missing":
        history = []
    elif corruption == "hash":
        history[0]["action_sha256"] = "wrong"
    elif corruption == "missing_time":
        history[0]["feedback"]["solve_time_sec"] = None
    else:
        history[0]["feedback"]["accepted"] = None
    with pytest.raises(SMACProtocolError):
        proposer.finalize_search(history)
    assert not any(row["event"] == "tell" for row in _events(tmp_path / "x.jsonl"))


def test_skipped_illegal_slot_is_told_once_and_not_rescued(tmp_path):
    _require_smac()
    card = _native_m_card(2)
    proposer = FinitePresetSMACProposer(legal_preset_proposals(card), trace_path=tmp_path / "x.jsonl")
    proposer.propose(card)
    history = [{"proposal_index": 0, "feedback": {
        "accepted": False, "failure_label": "illegal_action", "failure_stage": "policy_validation"}}]
    proposer.finalize_search(history)
    assert len([row for row in _events(tmp_path / "x.jsonl") if row["event"] == "tell"]) == 1


def test_domain_rejection_preserves_provider_usage_and_raw_identity_without_retry():
    domain = SharedParameterDomain.from_card(_card())
    invalid = domain.templates["gmres_none"].model_copy(deep=True)
    invalid.action.configuration["solver"]["max_iter"] = 2001
    result = parse_formal_proposal(invalid.model_dump_json(), proposal_origin="live_provider")
    result = result.model_copy(update={"provider_trace": {"prompt_tokens": 123, "completion_tokens": 45}})
    calls = []

    def propose(card):
        calls.append(card)
        return result

    wrapped = DomainRestrictedProposer(SimpleNamespace(propose=propose), domain)
    rejected = wrapped.propose(_card())
    assert rejected.status == "malformed" and rejected.proposal is None
    assert rejected.provider_trace == result.provider_trace
    assert rejected.raw_text_sha256 == result.raw_text_sha256
    assert rejected.proposal_origin == "live_provider" and len(calls) == 1


def test_factory_is_pickleable_before_initialization_and_requires_explicit_client(tmp_path):
    proposer = make_parameter_proposer("smac_parameters", _card(), seed=3,
                                       trace_path=tmp_path / "x.jsonl")
    assert pickle.loads(pickle.dumps(proposer)).domain.spec() == proposer.domain.spec()
    with pytest.raises(ValueError, match="client"):
        make_parameter_proposer("atsolver_parameters", _card(), trace_path=tmp_path / "y.jsonl")


def test_fresh_search_never_resumes_existing_optimizer_or_trace(tmp_path):
    _require_smac()
    card = _native_m_card(2)
    path = tmp_path / "x.jsonl"
    presets = legal_preset_proposals(card)
    FinitePresetSMACProposer(presets, trace_path=path).propose(card)
    with pytest.raises(SMACProtocolError, match="refuses existing"):
        FinitePresetSMACProposer(presets, trace_path=path).propose(card)


def test_raw_model_and_acquisition_nonfinite_values_are_fatal(tmp_path, monkeypatch):
    _require_smac()
    import numpy as np
    from smac.acquisition.function.expected_improvement import EI
    from smac.model.random_forest.random_forest import RandomForest

    card = _native_m_card(2)
    proposer = FinitePresetSMACProposer(legal_preset_proposals(card), trace_path=tmp_path / "x.jsonl")
    proposer.propose(card)
    model = proposer._optimizer._model
    monkeypatch.setattr(RandomForest, "_predict", lambda *a, **k: (np.array([[np.nan]]), np.array([[1.]])))
    with pytest.raises(SMACProtocolError, match="prediction"):
        model._predict(np.zeros((1, 1)))
    monkeypatch.setattr(EI, "_compute", lambda *a, **k: np.array([[np.nan]]))
    with pytest.raises(SMACProtocolError, match="expected improvement"):
        proposer._optimizer._acquisition_function._compute(np.zeros((1, 1)))


def test_unclassified_optimizer_warning_is_preserved_and_fatal(tmp_path, monkeypatch):
    _require_smac()
    import warnings

    card = _native_m_card(2)
    path = tmp_path / "x.jsonl"
    proposer = FinitePresetSMACProposer(legal_preset_proposals(card), trace_path=path)
    first = proposer.propose(card).proposal
    original = proposer._optimizer.ask

    def warning_ask():
        warnings.warn("deliberately injected model warning", RuntimeWarning)
        return original()

    monkeypatch.setattr(proposer._optimizer, "ask", warning_ask)
    with pytest.raises(SMACProtocolError, match="unclassified"):
        proposer.propose(card.model_copy(update={"public_history": [_record(first, 0)]}))
    event = _events(path)[-1]
    assert event["event"] == "optimizer_error"
    assert event["warnings"][0]["message"] == "deliberately injected model warning"


@pytest.mark.parametrize("accepted", [True, False])
def test_real_model_handles_all_failures_or_zero_measured_times(tmp_path, accepted):
    _require_smac()
    card = _card()
    proposer = ParameterSMACProposer(SharedParameterDomain.from_card(card), trace_path=tmp_path / "x.jsonl")
    history = []
    for index in range(6):
        proposal = proposer.propose(card.model_copy(update={"public_history": history})).proposal
        history.append(_record(proposal, index, accepted=accepted, solve=0.0))
    proposer.finalize_search(history)
    assert proposer._model_audit["training_rows"] == [1, 2, 3, 4, 5]


def test_real_five_preset_space_at_six_slot_budget_has_no_free_sixth_action(tmp_path):
    _require_smac()
    card = _native_m_card(2)
    proposer = FinitePresetSMACProposer(legal_preset_proposals(card), budget=6, trace_path=tmp_path / "x.jsonl")
    history = []
    for index in range(5):
        proposal = proposer.propose(card.model_copy(update={"public_history": history})).proposal
        assert proposal.kind == "action"
        history.append(_record(proposal, index, solve=index + 1))
    assert proposer.propose(card.model_copy(update={"public_history": history})).proposal.kind == "stop"
    proposer.finalize_search(history)
    assert len(proposer._seen) == 5


def test_real_runtime_ledger_supplies_all_six_smac_feedbacks_and_final_hook(tmp_path, monkeypatch):
    """Actual runtime/gate/ledger + actual SMAC; only numerical execution is fake."""
    _require_smac()
    import agentic_solver.formal_protocol.unified_runtime as runtime
    from agentic_solver.benchmark.cases import BenchmarkCaseSpec
    from agentic_solver.formal_protocol.native_execution import NativeActionEvidence
    from agentic_solver.formal_protocol.schemas import FormalWorkload
    from test_rebuttal_feedback import _contract

    sessions = []

    class NativeSession:
        def __init__(self, **kwargs):
            self.closed = False
            sessions.append(self)

        def lifecycle_violation(self, proposal):
            return None

        def execute(self, proposal):
            phase = {"preprocess_sec": .01, "setup_sec": .02, "solve_sec": .03,
                     "verify_sec": .004, "numerical_accounted_sec": .064,
                     "worker_action_wall_sec": .064}
            return NativeActionEvidence(
                public_event={"event_kind": "group_completed", "phase": "terminal"},
                public_card={"verified_feedback": {"latest_action": {"time": phase, "failure": None}}},
                public_result={"contract_satisfied": True, "coverage_satisfied": True,
                               "coverage": 1.0, "coverage_threshold": 1.0, "accepted_rhs_count": 1,
                               "rhs_results": [], "time": {"numerical_accounted_sec": .064},
                               "memory": {"peak_bytes": 1024, "current_bytes": 1024},
                               "resource_contract": {"satisfied": True}, "terminal_reason": "coverage_satisfied"},
                private_audit={}, action={}, target_ordinals=(0,),
                action_rhs_results=({"ordinal": 0, "status": "success", "accepted": True,
                                     "true_relative_residual": 1e-10, "iterations": 17},),
            )

        def close(self):
            self.closed = True

    monkeypatch.setattr(runtime, "TrustedWorkloadWorkerSession", NativeSession)
    monkeypatch.setattr(runtime, "NativeDriverSettings", SimpleNamespace(
        from_environment=lambda root: SimpleNamespace(formal_resources=False)))
    proposer = make_parameter_proposer("smac_parameters", _card(), trace_path=tmp_path / "runtime.jsonl")
    result = runtime.run_formal_workload(
        run_id="offline-smac", protocol_sha256="a" * 64, arm_id="smac_parameters",
        workload=FormalWorkload(workload_id="offline-smac", contract=_contract(),
            case_specs=[BenchmarkCaseSpec(case_id="offline-eight", generator="diagonal_dominant",
                                         params={"n": 8, "seed": 3})], rhs_seeds=[0]),
        proposer=proposer, epsilon_b=1e-30, history_visibility="structured",
        stop_on_first_accepted=False, selection_objective="solve_time", fixed_proposal_horizon=True,
        stop_policy="trusted_admissibility",
    )
    assert len(result.run.proposals) == len(result.run.executions) == 6
    assert result.satisfied and all(session.closed for session in sessions)
    tells = [row for row in _events(tmp_path / "runtime.jsonl") if row["event"] == "tell"]
    assert len(tells) == 6 and all(row["accepted"] for row in tells)
    assert all(row["objective_cost_sec"] == pytest.approx(.03) for row in tells)
