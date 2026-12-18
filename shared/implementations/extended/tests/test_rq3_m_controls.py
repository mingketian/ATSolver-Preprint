from __future__ import annotations

import math

import pytest

from agentic_solver.benchmark.cases import BenchmarkCaseSpec, materialize_case
from agentic_solver.formal_protocol.action_identity import public_action_branch_key
from agentic_solver.formal_protocol.controls import PackageDefaultProposer
from agentic_solver.formal_protocol.native_protocol import bind_contract_to_native_platform
from agentic_solver.formal_protocol.projector import project_workload_card
from agentic_solver.formal_protocol.rq3_m_controls import (
    FrozenRQ3MExpertProposer,
    FrozenRQ3MModelSearchProposer,
    FrozenRQ3MRankerProposer,
    RQ3MDevelopmentObservation,
    build_frozen_rq3_m_control_bundle,
    native_rq3_m_portfolio,
    rq3_m_public_features,
)
from agentic_solver.formal_protocol.schemas import PublicWorkloadCard, WorkloadContract
from agentic_solver.profiling.matrix_profile import profile_matrix


def _native_m_card(rhs_count: int) -> PublicWorkloadCard:
    case = materialize_case(
        BenchmarkCaseSpec(
            case_id=f"rq3m-controls-k{rhs_count}",
            generator="diagonal_dominant",
            params={"n": 12, "seed": 8},
        )
    )
    contract = bind_contract_to_native_platform(
        WorkloadContract(
            contract_id=f"legacy-rq3m-controls-k{rhs_count}",
            regime="M",
            system_count=1,
            rhs_count=rhs_count,
            target_tolerance=1e-8,
            coverage_threshold=1.0,
            admissible_solvers=["gmres", "fgmres", "direct"],
            admissible_preconditioners=["none", "ilu", "fsai", "amg"],
            available_backends=["scipy"],
            allow_direct=True,
            peak_memory_bytes=2**30,
            workload_deadline_sec=120.0,
            proposal_budget=4,
            trusted_execution_budget=4,
        ),
        environment_fingerprint_sha256="a" * 64,
        backend_versions={
            "hypre_native_session": "test",
            "superlu_serial_session": "test",
        },
    )
    return project_workload_card(
        profile=profile_matrix(case),
        contract=contract,
        remaining_proposals=4,
        remaining_executions=4,
        constraint_metadata=[case.metadata],
    )


def _branch(result) -> tuple[str, str]:
    assert result.status == "parsed"
    assert result.proposal is not None and result.proposal.action is not None
    return public_action_branch_key(result.proposal.action.model_dump(mode="json"))


def _frozen_bundle():
    card = _native_m_card(4)
    base_features = rq3_m_public_features(card)
    timings = {
        "gmres_none": (0.0, 40.0),
        "gmres_ilu": (12.0, 24.0),
        "fgmres_fsai": (30.0, 16.0),
        "gmres_amg": (100.0, 4.0),
        "superlu_direct": (160.0, 2.0),
    }
    observations = []
    for entry in native_rq3_m_portfolio():
        setup_time, solve_time = timings[entry.action_id]
        for repetition in range(2):
            observations.append(
                RQ3MDevelopmentObservation(
                    source_campaign_sha256=f"{repetition + 1:064x}",
                    source_workload_sha256="b" * 64,
                    source_provenance_sha256s=["c" * 64],
                    action_id=entry.action_id,
                    public_features=base_features,
                    accepted=True,
                    achieved_coverage=1.0,
                    setup_time_sec=setup_time,
                    solve_time_sec=solve_time,
                    verify_time_sec=0.1,
                    peak_rss_bytes=1024,
                )
            )
    return build_frozen_rq3_m_control_bundle(
        observations,
        source_plan_sha256="d" * 64,
        source_evidence_sha256="e" * 64,
        source_population_sha256="f" * 64,
    )


def test_rq3_m_portfolio_covers_prespecified_setup_classes() -> None:
    portfolio = native_rq3_m_portfolio()

    assert [entry.action_id for entry in portfolio] == [
        "gmres_none",
        "gmres_ilu",
        "fgmres_fsai",
        "gmres_amg",
        "superlu_direct",
    ]
    assert {entry.setup_class for entry in portfolio} == {
        "none",
        "ilu",
        "fsai",
        "amg",
        "direct",
    }


def test_package_default_is_not_applicable_without_its_native_backend() -> None:
    card = _native_m_card(4).model_copy(update={"available_backends": []})

    result = PackageDefaultProposer().propose(card)

    assert result.status == "not_applicable"
    assert result.error_message == (
        "native_fixed_default_gmres_amg_not_in_effective_legal_space"
    )


def test_frozen_expert_uses_rhs_count_in_break_even_rule() -> None:
    proposer = FrozenRQ3MExpertProposer(_frozen_bundle())

    low_k_branch = _branch(proposer.propose(_native_m_card(2)))
    high_k_branch = _branch(proposer.propose(_native_m_card(32)))

    assert low_k_branch == ("gmres", "none")
    assert high_k_branch == ("gmres", "amg")


def test_ranker_and_model_search_stay_in_frozen_legal_portfolio() -> None:
    bundle = _frozen_bundle()
    card = _native_m_card(4)
    legal_branches = {(entry.solver, entry.preconditioner) for entry in bundle.portfolio}

    ranker_branch = _branch(FrozenRQ3MRankerProposer(bundle).propose(card))
    model_search = FrozenRQ3MModelSearchProposer(bundle)
    first_result = model_search.propose(card)
    first_branch = _branch(first_result)
    assert first_result.proposal is not None and first_result.proposal.action is not None
    history_card = card.model_copy(
        update={
            "public_history": [
                {
                    "action": first_result.proposal.action.model_dump(mode="json"),
                    "lifecycle": first_result.proposal.lifecycle.model_dump(mode="json"),
                    "scalar_feedback": {
                        "accepted": False,
                        "true_relative_residual": 1e-3,
                        "achieved_coverage": 0.0,
                        "runtime_sec": 2.0,
                        "peak_rss_bytes": 1024,
                    },
                }
            ]
        }
    )
    second_branch = _branch(model_search.propose(history_card))

    assert ranker_branch in legal_branches
    assert first_branch in legal_branches
    assert second_branch in legal_branches
    assert second_branch != first_branch
    assert _branch(model_search.propose(card)) == first_branch
    assert math.isfinite(bundle.action_models[0].median_setup_time_sec)


@pytest.mark.parametrize(
    "proposer_type",
    [FrozenRQ3MExpertProposer, FrozenRQ3MRankerProposer],
)
def test_frozen_ordered_portfolio_controls_do_not_repeat_state_only_actions(
    proposer_type,
) -> None:
    bundle = _frozen_bundle()
    card = _native_m_card(4)
    proposer = proposer_type(bundle)
    first = proposer.propose(card)
    first_branch = _branch(first)
    assert first.proposal is not None and first.proposal.action is not None
    assert first.proposal.lifecycle is not None
    history_card = card.model_copy(
        update={
            "public_history": [
                {
                    "action": first.proposal.action.model_dump(mode="json"),
                    "lifecycle": first.proposal.lifecycle.model_dump(mode="json"),
                }
            ]
        }
    )

    second_branch = _branch(proposer.propose(history_card))

    assert second_branch != first_branch


def test_control_bundle_binds_passing_development_tradeoff_audit() -> None:
    audit = _frozen_bundle().development_tradeoff_audit

    assert audit.passed is True
    assert audit.feasible_class_group_count == 1
    assert audit.crossover_group_count == 1
    assert audit.crossover_pair_count > 0
    assert all(2 <= row.break_even_rhs_count <= 32 for row in audit.crossover_pairs)


def test_control_bundle_rejects_development_evidence_without_crossover() -> None:
    card = _native_m_card(4)
    observations = []
    for entry_index, entry in enumerate(native_rq3_m_portfolio()):
        observations.append(
            RQ3MDevelopmentObservation(
                source_campaign_sha256=f"{entry_index + 1:064x}",
                source_workload_sha256="b" * 64,
                source_provenance_sha256s=["c" * 64],
                action_id=entry.action_id,
                public_features=rq3_m_public_features(card),
                accepted=True,
                achieved_coverage=1.0,
                setup_time_sec=float(entry_index),
                solve_time_sec=float(entry_index + 1) * card.rhs_count,
                verify_time_sec=0.1,
                peak_rss_bytes=1024,
            )
        )

    with pytest.raises(ValueError, match="setup-versus-solve tradeoff audit"):
        build_frozen_rq3_m_control_bundle(
            observations,
            source_plan_sha256="d" * 64,
            source_evidence_sha256="e" * 64,
            source_population_sha256="f" * 64,
        )
