"""Run every formal RQ arm offline as an integrity smoke campaign."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentic_solver.benchmark.cases import list_smoke_suite
from agentic_solver.formal_protocol.experiments import (
    run_f2_fixed_parent_campaign,
    run_rq1_matched_campaign,
    run_rq3_m_campaign,
    run_rq3_q_campaign,
    run_rq4_frozen_retrieval_campaign,
)
from agentic_solver.formal_protocol.frozen_memory import bind_frozen_corpus
from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.proposer import ScriptedFormalProposer, parse_formal_proposal
from agentic_solver.formal_protocol.reporting import atomic_write_json, write_formal_campaign
from agentic_solver.formal_protocol.schemas import (
    FormalWorkload,
    FrozenExperienceCard,
    FrozenExperienceCorpus,
    FrozenExperienceEvidenceBinding,
    WorkloadContract,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    protocol_sha = "offline-integrity-smoke-not-paper-evidence"
    case = list_smoke_suite()[0]

    s_workload = FormalWorkload(
        workload_id="private-smoke-s",
        contract=_contract("S", systems=1, rhs=1, proposals=2, executions=2),
        case_specs=[case],
        rhs_seeds=[0],
    )
    def factory(_arm: str) -> ScriptedFormalProposer:
        return ScriptedFormalProposer(responses=[_action(), _action(solver="gmres")])
    rq1 = run_rq1_matched_campaign(
        campaign_id="offline-rq1-smoke",
        protocol_sha256=protocol_sha,
        workload=s_workload,
        proposer_factory=factory,
        horizon=2,
        epsilon_b=1e-30,
        worker_timeout_sec=15.0,
        random_seed=7,
    )
    f2_workload = s_workload.model_copy(
        update={
            "contract": s_workload.contract.model_copy(update={"per_action_timeout_sec": 1e-9})
        }
    )
    f2 = run_f2_fixed_parent_campaign(
        campaign_id="offline-f2-smoke",
        protocol_sha256=protocol_sha,
        workload=f2_workload,
        fixed_parent_response=_action(),
        child_proposer_factory=factory,
        placebo_public_result={
            "accepted": False,
            "failure_label": "timeout",
            "true_relative_residual": 1.0,
            "residual_ratio_to_target": 1e8,
            "setup_time_sec": 0.0,
            "solve_time_sec": 0.1,
            "verify_time_sec": 0.0,
            "peak_rss_bytes": 1,
        },
        epsilon_b=1e-30,
        worker_timeout_sec=15.0,
    )

    m_workload = FormalWorkload(
        workload_id="private-smoke-m",
        contract=_contract("M", systems=1, rhs=2, proposals=1, executions=1),
        case_specs=[case],
        rhs_seeds=[0, 1],
    )
    rq3m = run_rq3_m_campaign(
        campaign_id="offline-rq3m-smoke",
        protocol_sha256=protocol_sha,
        workload=m_workload,
        fixed_action_response=_action(preconditioner="jacobi"),
        lifecycle_proposer=ScriptedFormalProposer(
            responses=[_action(preconditioner="jacobi", setup_operation="reuse_same_matrix")]
        ),
        joint_proposer_factory=factory,
        joint_horizon=2,
        epsilon_b=1e-30,
        worker_timeout_sec=15.0,
    )

    q_workload = FormalWorkload(
        workload_id="private-smoke-q",
        contract=_contract("Q", systems=2, rhs=1, proposals=1, executions=1),
        case_specs=[case, case],
        rhs_seeds=[0],
    )
    rq3q = run_rq3_q_campaign(
        campaign_id="offline-rq3q-smoke",
        protocol_sha256=protocol_sha,
        workload=q_workload,
        fixed_action_response=_action(preconditioner="jacobi"),
        policy_carryover_proposer=ScriptedFormalProposer(
            responses=[_action(preconditioner="jacobi", setup_operation="rebuild")]
        ),
        carryover_rebuild_proposer=ScriptedFormalProposer(
            responses=[
                _action(
                    preconditioner="jacobi",
                    initial_guess="previous_verified_solution",
                    setup_operation="rebuild",
                )
            ]
        ),
        joint_proposer_factory=factory,
        joint_horizon=2,
        prespecified_rebuild_rule="rebuild_each_system",
        epsilon_b=1e-30,
        worker_timeout_sec=15.0,
    )

    parsed_action = parse_formal_proposal(_action()).proposal
    if parsed_action is None:
        raise RuntimeError("offline smoke action did not satisfy the typed proposal schema")
    corpus = bind_frozen_corpus(
        FrozenExperienceCorpus(
            corpus_id="offline-smoke-corpus",
            source_population_sha256="9" * 64,
            source_protocol_sha256="a" * 64,
            cards=[
                _experience_card(
                    card_id="offline-compatible-card",
                    source_sha256="1" * 64,
                    block_sha256="a" * 64,
                    action=parsed_action,
                    n_rows=64,
                    spd_confidence="high",
                ),
                _experience_card(
                    card_id="offline-irrelevant-card",
                    source_sha256="3" * 64,
                    block_sha256="b" * 64,
                    action=parsed_action,
                    n_rows=4096,
                    spd_confidence="low",
                ),
            ],
        )
    )
    rq4 = run_rq4_frozen_retrieval_campaign(
        campaign_id="offline-rq4-smoke",
        protocol_sha256=protocol_sha,
        workload=s_workload.model_copy(
            update={"contract": s_workload.contract.model_copy(update={"proposal_budget": 1, "trusted_execution_budget": 1})}
        ),
        corpus=corpus,
        evaluation_provenance_sha256s={"2" * 64},
        evaluation_provenance_block_sha256s={"c" * 64},
        proposer_factory=factory,
        retrieval_limit=1,
        seed=0,
        epsilon_b=1e-30,
        worker_timeout_sec=15.0,
    )

    campaigns = {"rq1": rq1, "f2": f2, "rq3m": rq3m, "rq3q": rq3q, "rq4": rq4}
    index = {name: write_formal_campaign(campaign, args.output_dir / name) for name, campaign in campaigns.items()}
    atomic_write_json(args.output_dir / "offline_smoke_artifact_index.json", index)
    violations = {
        name: campaign.integrity_violations
        for name, campaign in campaigns.items()
        if campaign.integrity_violations
    }
    status = "integrity_smoke_complete" if not violations else "integrity_smoke_failed"
    print(
        json.dumps(
            {"status": status, "campaigns": list(campaigns), "integrity_violations": violations},
            sort_keys=True,
        )
    )
    return 0 if not violations else 2


def _contract(regime: str, *, systems: int, rhs: int, proposals: int, executions: int) -> WorkloadContract:
    return WorkloadContract(
        contract_id=f"offline-{regime.lower()}",
        regime=regime,
        system_count=systems,
        rhs_count=rhs,
        target_tolerance=1e-8,
        coverage_threshold=1.0,
        admissible_solvers=["cg", "gmres", "direct"],
        admissible_preconditioners=["none", "jacobi", "ilu"],
        available_backends=["scipy", "scipy_pyamg"],
        proposal_budget=proposals,
        trusted_execution_budget=executions,
        allow_direct=False,
    )


def _experience_card(
    *,
    card_id: str,
    source_sha256: str,
    block_sha256: str,
    action,
    n_rows: int,
    spd_confidence: str,
) -> FrozenExperienceCard:
    outcome = {
        "accepted": True,
        "true_relative_residual": 1e-10,
        "achieved_coverage": 1.0,
        "required_coverage": 1.0,
        "preprocess_time_sec": 0.0,
        "setup_time_sec": 0.001,
        "solve_time_sec": 0.002,
        "verify_time_sec": 0.001,
        "peak_rss_bytes": 1_000_000,
    }
    return FrozenExperienceCard(
        card_id=card_id,
        source_provenance_sha256=source_sha256,
        source_provenance_block_sha256=block_sha256,
        source_arm_id="structured_free_parent",
        public_signature={
            "signature_schema_version": "atsolver.public-experience-signature.v1",
            "regime": "S",
            "n_rows": n_rows,
            "n_cols": n_rows,
            "nnz": n_rows * 3,
            "spd_confidence": spd_confidence,
            "zero_diagonal_count": 0,
            "rhs_count": 1,
            "sequence_length": 1,
            "scaling_severity": 1.0,
            "condition_estimate": 10.0,
            "target_tolerance": 1e-8,
            "coverage_threshold": 1.0,
        },
        verified_action=action,
        verified_outcome=outcome,
        evidence_binding=FrozenExperienceEvidenceBinding(
            source_campaign_sha256=canonical_sha256(
                {"card_id": card_id, "kind": "campaign"}
            ),
            action_sha256=canonical_sha256(action),
            execution_record_sha256=canonical_sha256(
                {"card_id": card_id, "kind": "execution"}
            ),
            verifier_record_sha256=canonical_sha256(outcome),
        ),
    )


def _action(
    *,
    solver: str = "cg",
    preconditioner: str = "none",
    initial_guess: str = "zero",
    setup_operation: str = "build",
) -> str:
    return json.dumps(
        {
            "kind": "action",
            "action": {
                "solver": solver,
                "preconditioner": preconditioner,
                "backend": "scipy",
                "scaling": "none",
                "restart": None,
                "maxiter": 500,
                "tolerance_hint": None,
                "preconditioner_options": {},
            },
            "lifecycle": {"initial_guess": initial_guess, "setup_operation": setup_operation},
        },
        sort_keys=True,
    )


if __name__ == "__main__":
    raise SystemExit(main())
