from __future__ import annotations

import json
import math

import numpy as np
import pytest
import scipy.sparse as sp

from agentic_linear_solver.hypre_native_backend import (
    HypreNativeBackendError,
    normalize_configuration,
)
from agentic_linear_solver.hypre_native_session_backend import (
    HypreNativeSessionError,
    _encode_rhs_transfer,
    _configuration_contract as _hypre_configuration_contract,
    _residual_crosscheck_tolerances,
)
from agentic_linear_solver.workload_contract import parse_action
from agentic_linear_solver.workload_contract import canonical_sha256
from agentic_linear_solver.trusted_workload_worker import TrustedWorkloadRemoteError
from agentic_linear_solver.v3_design import canonical_array_sha256
from agentic_solver.benchmark.cases import BenchmarkCaseSpec, materialize_case
from agentic_solver.formal_protocol.action_identity import (
    action_execution_platform,
    action_preconditioner_name,
    action_solver_name,
    public_action_branch_key,
    public_action_local_parameters,
    public_action_prompt_projection,
)
from agentic_solver.formal_protocol.native_execution import (
    NativeActionEvidence,
    PrivateVerifiedSolutionBundle,
    native_workload_action,
)
from agentic_solver.formal_protocol.native_protocol import (
    bind_contract_to_native_platform,
    native_fixed_default_action,
)
from agentic_solver.formal_protocol.controls import PackageDefaultProposer
from agentic_solver.formal_protocol.capabilities import public_action_capabilities
from agentic_solver.formal_protocol.expert_prior import compile_expert_prior
from agentic_solver.formal_protocol.projector import (
    assert_identity_free,
    project_workload_card,
)
from agentic_solver.formal_protocol.proposer import (
    ScriptedFormalProposer,
    _bounded_search_state,
    _canonical_native_transport_scalar,
    _native_branch_id_from_tool_name,
    _native_projection_contract,
    _native_transport_parameter_fields,
    compact_prompt_payload,
    formal_action_tools,
    formal_messages,
    native_schema_error_field_names,
    project_formal_tool_call,
    project_formal_tool_input,
)
from agentic_solver.formal_protocol.schemas import (
    FormalActionProposal,
    FormalWorkload,
    WorkloadContract,
)
from agentic_solver.formal_protocol.unified_runtime import (
    _append_history,
    _validate_lifecycle,
    run_formal_workload,
)
from agentic_solver.profiling.matrix_profile import profile_matrix


def test_native_residual_crosscheck_accounts_for_sparse_matvec_cancellation() -> None:
    matrix = sp.csr_matrix(
        np.asarray(
            [
                [1.0e8, -1.0e8],
                [-1.0e8, 1.0e8 + 1.0],
            ]
        )
    )
    solution = np.asarray([1.0, 1.0])
    residual_atol, relative_atol = _residual_crosscheck_tolerances(
        matrix=matrix,
        solution=solution,
        rhs_norm=1.0,
        denominator=1.0,
    )

    assert math.isfinite(residual_atol)
    assert residual_atol > 1.0e-14
    assert relative_atol == residual_atol
    assert math.isclose(1.0e-7, 1.0e-7 + 0.5 * residual_atol, abs_tol=residual_atol)
    assert not math.isclose(
        1.0e-7,
        1.0e-7 + 10.0 * residual_atol,
        rel_tol=1.0e-10,
        abs_tol=residual_atol,
    )


def _superlu_proposal() -> FormalActionProposal:
    return FormalActionProposal.model_validate(
        {
            "kind": "action",
            "action": {
                "execution_platform": "autopcg_native_v1",
                "backend": "superlu_serial_session",
                "configuration": {
                    "column_ordering": "colamd",
                    "equilibration": True,
                    "symmetric_mode": False,
                    "diagonal_pivot_threshold": 1.0,
                },
            },
            "lifecycle": {
                "initial_guess": "not_applicable",
                "setup_operation": "build",
                "rhs_per_setup": 1,
                "native_rhs_block_size": 1,
            },
        }
    )


def _flat_superlu_tool_input() -> dict:
    return {
        "kind": "action",
        "execution_platform": "autopcg_native_v1",
        "backend": "superlu_serial_session",
        "solver": "direct",
        "preconditioner": "none",
        "superlu_column_ordering": "colamd",
        "superlu_equilibration": True,
        "superlu_symmetric_mode": False,
        "superlu_diagonal_pivot_threshold": 1.0,
        "initial_guess": "not_applicable",
        "setup_operation": "build",
        "rhs_per_setup": 1,
        "native_rhs_block_size": 1,
    }


def test_native_tool_projection_reconstructs_superlu_configuration_bijectively() -> None:
    configuration = {
        "column_ordering": "colamd",
        "equilibration": True,
        "symmetric_mode": False,
        "diagonal_pivot_threshold": 1.0,
    }

    projected = project_formal_tool_input(_flat_superlu_tool_input())
    proposal = FormalActionProposal.model_validate(projected, strict=True)

    assert proposal.action is not None
    assert proposal.action.configuration == configuration
    assert proposal.lifecycle is not None
    assert proposal.lifecycle.rhs_per_setup == 1
    assert proposal.lifecycle.native_rhs_block_size == 1


def test_native_branch_tool_projection_reconstructs_selected_branch() -> None:
    payload = _flat_superlu_tool_input()
    for fixed in ("kind", "execution_platform", "backend", "solver", "preconditioner"):
        del payload[fixed]

    projected = project_formal_tool_call(
        "submit_native_superlu_direct_none",
        payload,
    )
    proposal = FormalActionProposal.model_validate(projected, strict=True)

    assert proposal.action is not None
    assert proposal.action.backend == "superlu_serial_session"
    assert proposal.action.configuration["column_ordering"] == "colamd"


def test_native_branch_tool_rejects_bound_field_override() -> None:
    payload = _flat_superlu_tool_input()
    for fixed in ("kind", "execution_platform", "backend", "solver", "preconditioner"):
        del payload[fixed]
    payload["action_branch"] = "superlu_serial_session|direct|none"
    with pytest.raises(ValueError, match="cannot override bound fields"):
        project_formal_tool_call("submit_native_superlu_direct_none", payload)


def test_native_branch_tool_requires_every_declared_field() -> None:
    payload = _flat_superlu_tool_input()
    for fixed in ("kind", "execution_platform", "backend", "solver", "preconditioner"):
        del payload[fixed]
    del payload["superlu_column_ordering"]

    with pytest.raises(ValueError, match="superlu_column_ordering"):
        project_formal_tool_call("submit_native_superlu_direct_none", payload)


def test_native_schema_error_feedback_exposes_only_declared_field_names() -> None:
    message = (
        "native action tool input has missing=['solver_krylov_dim'] "
        "unknown=['attacker_controlled_text', 'fspi_max_nnz_row']"
    )

    assert native_schema_error_field_names(message) == ["solver_krylov_dim"]


def test_native_branch_tool_stop_is_minimal_and_fail_closed() -> None:
    assert project_formal_tool_call("submit_native_stop", {}) == {
        "kind": "stop",
        "action": None,
        "lifecycle": None,
    }
    with pytest.raises(ValueError, match="must be empty"):
        project_formal_tool_call("submit_native_stop", {"reason": "unsupported"})
    with pytest.raises(ValueError, match="unknown formal provider tool"):
        project_formal_tool_call("obsolete_unknown_tool", {})


def test_native_tool_projection_rejects_legacy_nested_configuration_transport() -> None:
    payload = _flat_superlu_tool_input()
    payload["configuration"] = {
        "column_ordering": "colamd",
        "equilibration": True,
        "symmetric_mode": False,
        "diagonal_pivot_threshold": 1.0,
    }

    with pytest.raises(ValueError, match="unknown=.*configuration"):
        project_formal_tool_input(payload)


def test_native_tool_projection_never_infers_missing_branch_parameters() -> None:
    payload = _flat_superlu_tool_input()
    del payload["superlu_equilibration"]

    with pytest.raises(ValueError, match="superlu_equilibration"):
        project_formal_tool_input(payload)


def test_native_tool_projection_canonicalizes_declared_numeric_strings() -> None:
    payload = _flat_superlu_tool_input()
    payload["rhs_per_setup"] = "1"

    projected = project_formal_tool_input(payload)
    proposal = FormalActionProposal.model_validate(projected, strict=True)

    assert proposal.lifecycle is not None
    assert proposal.lifecycle.rhs_per_setup == 1


def test_native_tool_projection_reconstructs_hypre_family_configuration() -> None:
    payload = {
        "kind": "action",
        "execution_platform": "autopcg_native_v1",
        "backend": "hypre_native_session",
        "solver": "gmres",
        "preconditioner": "ilu",
        "solver_max_iter": 1000,
        "solver_krylov_dim": 30,
        "ilu_type": "bj-iluk",
        "ilu_fill_level": 0,
        "ilu_max_nnz_row": 200,
        "ilu_drop_threshold": 1.0e-2,
        "ilu_reordering": 0,
        "ilu_tri_solve": 1,
        "ilu_lower_jacobi_iters": 5,
        "ilu_upper_jacobi_iters": 5,
        "ilu_schur_max_iter": 3,
        "ilu_nsh_drop_threshold": 1.0e-2,
        "initial_guess": "zero",
        "setup_operation": "build",
        "rhs_per_setup": 1,
        "native_rhs_block_size": 1,
    }

    projected = project_formal_tool_input(payload)
    proposal = FormalActionProposal.model_validate(projected, strict=True)

    assert proposal.action is not None
    assert proposal.action.configuration == {
        "solver": {"method": "gmres", "max_iter": 1000, "krylov_dim": 30},
        "preconditioner": {
            "family": "ilu",
            "ilu": {
                "type": "bj-iluk",
                "fill_level": 0,
                "max_nnz_row": 200,
                "drop_threshold": 1.0e-2,
                "reordering": 0,
                "tri_solve": 1,
                "lower_jacobi_iters": 5,
                "upper_jacobi_iters": 5,
                "schur_max_iter": 3,
                "nsh_drop_threshold": 1.0e-2,
            },
        },
    }
    assert canonical_sha256(proposal.action.configuration) == canonical_sha256(
        normalize_configuration(proposal.action.configuration, trusted_spd=True)
    )


def test_native_tool_projection_canonicalizes_json_integer_number_tokens() -> None:
    payload = {
        "kind": "action",
        "execution_platform": "autopcg_native_v1",
        "backend": "hypre_native_session",
        "solver": "gmres",
        "preconditioner": "ilu",
        "solver_max_iter": 1000,
        "solver_krylov_dim": 30,
        "ilu_type": "bj-iluk",
        "ilu_fill_level": 0,
        "ilu_max_nnz_row": 200,
        "ilu_drop_threshold": 0,
        "ilu_reordering": 0,
        "ilu_tri_solve": 1,
        "ilu_lower_jacobi_iters": 5,
        "ilu_upper_jacobi_iters": 5,
        "ilu_schur_max_iter": 3,
        "ilu_nsh_drop_threshold": 0,
        "initial_guess": "zero",
        "setup_operation": "build",
        "rhs_per_setup": 1,
        "native_rhs_block_size": 1,
    }

    projected = project_formal_tool_input(payload)
    proposal = FormalActionProposal.model_validate(projected, strict=True)
    assert proposal.action is not None
    configuration = proposal.action.configuration
    assert configuration["preconditioner"]["ilu"]["drop_threshold"] == 0.0
    assert type(configuration["preconditioner"]["ilu"]["drop_threshold"]) is float
    assert type(configuration["preconditioner"]["ilu"]["fill_level"]) is int
    assert canonical_sha256(configuration) == canonical_sha256(
        normalize_configuration(configuration, trusted_spd=True)
    )


def test_amg_rejects_backend_unsafe_chebyshev_coarse_solver() -> None:
    configuration = {
        "solver": {"method": "pcg", "max_iter": 1000},
        "preconditioner": {
            "family": "amg",
            "amg": {
                "relax_down": "jacobi",
                "relax_up": "jacobi",
                "relax_coarse": "chebyshev",
            },
        },
    }

    with pytest.raises(
        HypreNativeBackendError,
        match="amg.relax_coarse",
    ):
        normalize_configuration(configuration, trusted_spd=True)

    configuration["solver"] = {
        "method": "gmres",
        "max_iter": 1000,
        "krylov_dim": 30,
    }
    with pytest.raises(HypreNativeBackendError, match="amg.relax_coarse"):
        normalize_configuration(configuration, trusted_spd=True)

    contract = _hypre_configuration_contract(trusted_spd=True)
    coarse_choices = contract["parameters"][
        "preconditioner.amg.relax_coarse"
    ]["choices"]
    assert "chebyshev" not in coarse_choices
    assert "chebyshev" in contract["parameters"][
        "preconditioner.amg.relax_down"
    ]["choices"]
    assert "chebyshev" in contract["parameters"][
        "preconditioner.amg.relax_up"
    ]["choices"]

    pcg_amg_rule = next(
        rule
        for rule in contract["conditional_constraints"]
        if rule["when"]
        == {"solver.method": "pcg", "preconditioner.family": "amg"}
    )
    pcg_coarse_choices = pcg_amg_rule["description"].split(
        "relax_coarse value (", 1
    )[1].split(")", 1)[0]
    assert "chebyshev" not in pcg_coarse_choices


def test_native_tool_projection_canonicalizes_integer_valued_json_numbers() -> None:
    contract = _native_projection_contract("hypre_native_session")

    assert _canonical_native_transport_scalar(
        path="solver.max_iter", value=1000.0, contract=contract
    ) == 1000
    with pytest.raises(ValueError, match="must be an integer"):
        _canonical_native_transport_scalar(
            path="solver.max_iter", value=1000.5, contract=contract
        )
    assert _canonical_native_transport_scalar(
        path="solver.max_iter", value="1000", contract=contract
    ) == 1000
    with pytest.raises(ValueError, match="must be an integer"):
        _canonical_native_transport_scalar(
            path="solver.max_iter", value=True, contract=contract
        )


@pytest.mark.parametrize(
    "backend", ["hypre_native_session", "superlu_serial_session"]
)
def test_every_native_number_field_has_canonical_float_projection(backend: str) -> None:
    contract = _native_projection_contract(backend)
    number_paths = [
        path
        for path, specification in contract["parameters"].items()
        if specification["type"] == "number"
    ]
    assert number_paths
    for path in number_paths:
        projected = _canonical_native_transport_scalar(
            path=path,
            value=0,
            contract=contract,
        )
        assert projected == 0.0
        assert type(projected) is float


def test_native_tool_projection_never_infers_missing_lifecycle_fields() -> None:
    payload = _flat_superlu_tool_input()
    del payload["setup_operation"]

    with pytest.raises(ValueError, match="setup_operation"):
        project_formal_tool_input(payload)


def test_native_action_round_trips_through_teacher_contract() -> None:
    proposal = _superlu_proposal()
    parsed = parse_action(native_workload_action(proposal, decision_rhs_count=1))

    assert parsed.backend == "superlu_serial_session"
    assert parsed.setup_operation == "build"
    assert parsed.initial_guess == "not_applicable"
    assert action_execution_platform(proposal.action) == "autopcg_native_v1"
    assert action_solver_name(proposal.action) == "direct"
    assert action_preconditioner_name(proposal.action) == "none"


def test_native_public_action_identity_separates_branch_from_local_tuning() -> None:
    action = {
        "execution_platform": "autopcg_native_v1",
        "backend": "hypre_native_session",
        "configuration": {
            "solver": {"method": "gmres", "max_iter": 500, "krylov_dim": 30},
            "preconditioner": {"family": "amg", "amg": {"p_max": 4}},
        },
    }

    assert public_action_branch_key(action) == ("gmres", "amg")
    assert public_action_local_parameters(action) == {
        "configuration": {
            "solver": {"max_iter": 500, "krylov_dim": 30},
            "preconditioner": {"amg": {"p_max": 4}},
        }
    }
    projected = public_action_prompt_projection(action)
    assert projected["solver"] == "gmres"
    assert projected["preconditioner"] == "amg"
    assert "family" not in json.dumps(projected)
    assert public_action_prompt_projection(projected) == projected
    assert public_action_local_parameters(projected) == projected["local_parameters"]


def test_native_public_history_projects_private_branch_configuration() -> None:
    contract = WorkloadContract(
        contract_id="native-history",
        execution_platform="autopcg_native_v1",
        regime="S",
        system_count=1,
        rhs_count=1,
        target_tolerance=1e-8,
        coverage_threshold=1.0,
        admissible_solvers=["gmres"],
        admissible_preconditioners=["amg"],
        available_backends=["hypre_native_session"],
        peak_memory_bytes=2**30,
        workload_deadline_sec=60.0,
        proposal_budget=1,
        trusted_execution_budget=1,
    )
    proposal = native_fixed_default_action(contract)
    public_history: list[dict] = []

    _append_history(
        public_history,
        proposal,
        {"accepted": False, "failure_label": "true_residual_rejection"},
        "structured",
        metadata={"proposal_index": 0, "search_phase": "independent_seed"},
        action_sha256="a" * 64,
    )

    private_action = proposal.action.model_dump(mode="json")
    public_action = public_history[0]["action"]
    assert private_action["configuration"]["preconditioner"]["family"] == "amg"
    assert public_action["solver"] == "gmres"
    assert public_action["preconditioner"] == "amg"
    assert "family" not in json.dumps(public_history)
    assert public_action_prompt_projection(public_action) == public_action

    case = materialize_case(
        BenchmarkCaseSpec(
            case_id="native-history-case",
            generator="diagonal_dominant",
            params={"n": 8, "seed": 5},
        )
    )
    card = project_workload_card(
        profile=profile_matrix(case),
        contract=contract,
        remaining_proposals=1,
        remaining_executions=1,
        public_history=public_history,
        search_protocol_state={"phase": "branch_repair"},
    )
    assert card.public_history == public_history
    assert _bounded_search_state(card, incumbent_exists=False)["tried_legal_pairs"] == [
        "gmres|amg"
    ]


def test_native_runtime_history_projects_action_identity_before_publication() -> None:
    case = materialize_case(
        BenchmarkCaseSpec(
            case_id="native-public-history-action-projection",
            generator="diagonal_dominant",
            params={"n": 8, "seed": 4},
        )
    )
    contract = bind_contract_to_native_platform(
        WorkloadContract(
            contract_id="native-public-history-action-projection",
            regime="S",
            system_count=1,
            rhs_count=1,
            target_tolerance=1e-8,
            coverage_threshold=1.0,
            admissible_solvers=["gmres"],
            admissible_preconditioners=["amg"],
            available_backends=["scipy"],
            proposal_budget=2,
            trusted_execution_budget=2,
            workload_deadline_sec=60.0,
            per_action_timeout_sec=30.0,
            peak_memory_bytes=256 * 1024 * 1024,
        ),
        environment_fingerprint_sha256="a" * 64,
        backend_versions={"hypre_native_session": "3.1.0@test"},
    )
    card = project_workload_card(
        profile=profile_matrix(case),
        contract=contract,
        remaining_proposals=2,
        remaining_executions=2,
    )
    parsed = PackageDefaultProposer().propose(card)
    assert parsed.proposal is not None and parsed.proposal.action is not None
    private_action = parsed.proposal.action.model_dump(mode="json")
    assert private_action["configuration"]["preconditioner"]["family"] == "amg"

    history: list[dict[str, object]] = []
    _append_history(
        history,
        parsed.proposal,
        {
            "accepted": False,
            "failure_label": "true_residual_rejection",
            "failure_stage": "accuracy_verification",
        },
        "structured",
    )

    public_action = history[0]["action"]
    assert public_action["solver"] == "gmres"
    assert public_action["preconditioner"] == "amg"
    assert "family" not in json.dumps(history)
    assert_identity_free({"public_history": history})
    repair_card = project_workload_card(
        profile=profile_matrix(case),
        contract=contract,
        remaining_proposals=1,
        remaining_executions=1,
        public_history=history,
    )
    assert compact_prompt_payload(repair_card)["atsolver_memory"][
        "branch_frontier"
    ]["tried_legal_pairs"] == ["gmres|amg"]


def test_native_tool_never_exposes_superlu_mt() -> None:
    capabilities = {
        "execution_platform": "autopcg_native_v1",
        "solver_preconditioner_pairs": [["direct", "none"]],
        "lifecycle": {
            "initial_guess": ["zero"],
            "direct_initial_guess": ["not_applicable"],
            "setup_operation": ["build"],
            "rhs_per_setup": {"minimum": 1, "maximum": 1},
            "native_rhs_block_size": {"minimum": 1, "maximum": 1},
        },
        "native_backends": {
            "superlu_serial_session": {
                "configuration_contract": {
                    "parameters": {
                        "column_ordering": {
                            "type": "string",
                            "choices": ["colamd", "natural"],
                        },
                        "equilibration": {"type": "boolean"},
                        "symmetric_mode": {"type": "boolean"},
                        "diagonal_pivot_threshold": {
                            "type": "number",
                            "minimum": 0.0,
                            "maximum": 1.0,
                        },
                    }
                }
            }
        },
    }

    tools = formal_action_tools(capabilities)
    encoded = str(tools)
    action_tool = next(
        tool for tool in tools if tool["name"] == "submit_native_superlu_direct_none"
    )
    stop_tool = next(tool for tool in tools if tool["name"] == "submit_native_stop")
    action_schema = action_tool["input_schema"]
    assert [tool["name"] for tool in tools] == [
        "submit_native_superlu_direct_none",
        "submit_native_stop",
    ]
    assert set(action_schema["required"]) == set(action_schema["properties"])
    assert stop_tool["input_schema"]["required"] == []
    assert "superlu_column_ordering" in encoded
    assert "configuration" not in encoded
    assert "superlu_mt_session" not in encoded
    assert "reuse_same_matrix" not in encoded
    assert "rebuild" not in encoded


def test_native_tool_set_matches_every_declared_hypre_pair() -> None:
    pairs = [
        ["pcg", "none"],
        ["pcg", "amg"],
        ["pcg", "fsai"],
        ["gmres", "none"],
        ["gmres", "amg"],
        ["gmres", "ilu"],
        ["gmres", "fsai"],
        ["fgmres", "none"],
        ["fgmres", "amg"],
        ["fgmres", "ilu"],
        ["fgmres", "fsai"],
        ["bicgstab", "none"],
        ["bicgstab", "amg"],
        ["bicgstab", "ilu"],
        ["bicgstab", "fsai"],
    ]
    capabilities = {
        "execution_platform": "autopcg_native_v1",
        "solver_preconditioner_pairs": pairs,
        "lifecycle": {
            "initial_guess": ["zero"],
            "direct_initial_guess": ["not_applicable"],
            "setup_operation": ["build"],
            "rhs_per_setup": {"minimum": 1, "maximum": 1},
            "native_rhs_block_size": {"minimum": 1, "maximum": 1},
        },
        "native_backends": {
            "hypre_native_session": {
                "configuration_contract": _hypre_configuration_contract(
                    trusted_spd=True
                )
            }
        },
    }

    tool_names = {tool["name"] for tool in formal_action_tools(capabilities)}
    expected_names = {
        f"submit_native_hypre_{solver}_{preconditioner}"
        for solver, preconditioner in pairs
    } | {"submit_native_stop"}

    assert tool_names == expected_names
    assert "submit_native_hypre_pcg_amg" in tool_names
    assert "submit_native_hypre_gmres_fsai" in tool_names


def test_native_tool_set_rejects_unknown_declared_pair() -> None:
    capabilities = {
        "execution_platform": "autopcg_native_v1",
        "solver_preconditioner_pairs": [["unknown_solver", "none"]],
        "lifecycle": {
            "initial_guess": ["zero"],
            "direct_initial_guess": ["not_applicable"],
            "setup_operation": ["build"],
            "rhs_per_setup": {"minimum": 1, "maximum": 1},
            "native_rhs_block_size": {"minimum": 1, "maximum": 1},
        },
        "native_backends": {
            "hypre_native_session": {
                "configuration_contract": _hypre_configuration_contract(
                    trusted_spd=True
                )
            }
        },
    }

    with pytest.raises(ValueError, match="unsupported native HYPRE solver"):
        formal_action_tools(capabilities)


def test_native_tool_schema_and_trusted_projection_require_identical_branch_fields() -> None:
    pairs = [
        [solver, preconditioner]
        for solver in ("pcg", "gmres", "fgmres", "bicgstab")
        for preconditioner in ("none", "amg", "ilu", "fsai")
        if not (solver == "pcg" and preconditioner == "ilu")
    ]
    pairs.append(["direct", "none"])
    capabilities = {
        "execution_platform": "autopcg_native_v1",
        "solver_preconditioner_pairs": pairs,
        "lifecycle": {
            "initial_guess": ["zero"],
            "direct_initial_guess": ["not_applicable"],
            "setup_operation": ["build"],
            "rhs_per_setup": {"minimum": 1, "maximum": 1},
            "native_rhs_block_size": {"minimum": 1, "maximum": 1},
        },
        "native_backends": {
            backend: {"configuration_contract": _native_projection_contract(backend)}
            for backend in ("hypre_native_session", "superlu_serial_session")
        },
    }

    action_tools = [
        tool
        for tool in formal_action_tools(capabilities)
        if tool["name"] != "submit_native_stop"
    ]

    assert len(action_tools) == len(pairs)
    for tool in action_tools:
        backend, solver, preconditioner = _native_branch_id_from_tool_name(
            tool["name"]
        ).split("|")
        transport_fields = _native_transport_parameter_fields(
            contract=_native_projection_contract(backend),
            backend=backend,
            solver=solver,
            preconditioner=preconditioner,
        )
        expected = {
            "initial_guess",
            "setup_operation",
            "rhs_per_setup",
            "native_rhs_block_size",
            *transport_fields.values(),
        }
        schema = tool["input_schema"]
        assert set(schema["properties"]) == expected
        assert set(schema["required"]) == expected
        assert schema["additionalProperties"] is False

    amg_schema = next(
        tool["input_schema"]
        for tool in action_tools
        if tool["name"] == "submit_native_hypre_gmres_amg"
    )
    fsai_schema = next(
        tool["input_schema"]
        for tool in action_tools
        if tool["name"] == "submit_native_hypre_gmres_fsai"
    )
    assert "amg_coarsen_type" in amg_schema["required"]
    assert "fsai_max_nnz_row" not in amg_schema["properties"]
    assert "fsai_max_nnz_row" in fsai_schema["required"]
    assert "amg_coarsen_type" not in fsai_schema["properties"]


def test_native_action_rejects_legacy_initial_guess_for_direct() -> None:
    payload = _superlu_proposal().model_dump(mode="python")
    payload["lifecycle"]["initial_guess"] = "zero"
    # Pydantic parses the typed envelope; the workload lifecycle gate is the
    # trusted contract authority for backend-specific initial-guess semantics.
    proposal = FormalActionProposal.model_validate(payload)
    contract = WorkloadContract(
        contract_id="native-s",
        execution_platform="autopcg_native_v1",
        regime="S",
        system_count=1,
        rhs_count=1,
        target_tolerance=1e-8,
        coverage_threshold=1.0,
        admissible_solvers=["direct"],
        admissible_preconditioners=["none"],
        available_backends=["superlu_serial_session"],
        proposal_budget=2,
        trusted_execution_budget=2,
    )
    assert (
        _validate_lifecycle(proposal, contract)
        == "direct_solver_initial_guess_must_be_not_applicable"
    )


def test_native_action_rejects_cross_action_setup_operation() -> None:
    payload = _superlu_proposal().model_dump(mode="python")
    payload["lifecycle"]["setup_operation"] = "reuse_same_matrix"
    proposal = FormalActionProposal.model_validate(payload)
    contract = WorkloadContract(
        contract_id="native-m",
        execution_platform="autopcg_native_v1",
        regime="M",
        system_count=1,
        rhs_count=2,
        target_tolerance=1e-8,
        coverage_threshold=1.0,
        admissible_solvers=["direct"],
        admissible_preconditioners=["none"],
        available_backends=["superlu_serial_session"],
        proposal_budget=2,
        trusted_execution_budget=2,
    )
    assert _validate_lifecycle(proposal, contract) == "native_batch_action_requires_setup_build"
    with pytest.raises(ValueError, match="must start with setup build"):
        native_workload_action(proposal, decision_rhs_count=2)


def test_native_q_cross_matrix_reuse_is_explicit_and_driver_gated() -> None:
    proposal = FormalActionProposal.model_validate(
        {
            "kind": "action",
            "action": {
                "execution_platform": "autopcg_native_v1",
                "backend": "hypre_native_session",
                "configuration": {
                    "solver": {
                        "method": "gmres",
                        "max_iter": 200,
                        "krylov_dim": 20,
                    },
                    "preconditioner": {
                        "family": "fsai",
                        "fsai": {
                            "algo_type": "bj-afsai",
                            "max_steps": 5,
                            "max_step_size": 3,
                            "max_nnz_row": 15,
                            "num_levels": 1,
                            "threshold": 1.0e-3,
                            "kap_tolerance": 1.0e-3,
                            "eig_max_iters": 5,
                        },
                    },
                },
            },
            "lifecycle": {
                "initial_guess": "previous_verified_solution",
                "setup_operation": "reuse_previous_matrix",
                "krylov_recycle_dimension": 8,
                "rhs_per_setup": 1,
                "native_rhs_block_size": 1,
            },
        }
    )
    contract = WorkloadContract(
        contract_id="native-q-reuse",
        execution_platform="autopcg_native_v1",
        regime="Q",
        system_count=2,
        rhs_count=1,
        target_tolerance=1e-8,
        coverage_threshold=1.0,
        admissible_solvers=["gmres"],
        admissible_preconditioners=["fsai"],
        available_backends=["hypre_native_session"],
        proposal_budget=2,
        trusted_execution_budget=2,
    )

    assert _validate_lifecycle(proposal, contract) is None
    with pytest.raises(ValueError, match="must be advanced before reuse"):
        native_workload_action(proposal, decision_rhs_count=1)
    action = native_workload_action(
        proposal,
        decision_rhs_count=1,
        setup_already_advanced=True,
    )
    assert action["lifecycle"]["setup_operation"] == "reuse"
    assert action["lifecycle"]["initial_guess"] == "previous_verified"


def test_native_q_recycling_rejects_non_arnoldi_or_identity_pc() -> None:
    contract = WorkloadContract(
        contract_id="native-q-recycle-guard",
        execution_platform="autopcg_native_v1",
        regime="Q",
        system_count=2,
        rhs_count=1,
        target_tolerance=1e-8,
        coverage_threshold=1.0,
        admissible_solvers=["pcg", "gmres"],
        admissible_preconditioners=["none", "fsai"],
        available_backends=["hypre_native_session"],
        proposal_budget=2,
        trusted_execution_budget=2,
    )
    payload = {
        "kind": "action",
        "action": {
            "execution_platform": "autopcg_native_v1",
            "backend": "hypre_native_session",
            "configuration": {
                "solver": {"method": "pcg", "max_iter": 200},
                "preconditioner": {"family": "fsai"},
            },
        },
        "lifecycle": {
            "initial_guess": "previous_verified_solution",
            "setup_operation": "reuse_previous_matrix",
            "krylov_recycle_dimension": 4,
        },
    }
    pcg = FormalActionProposal.model_validate(payload)
    assert _validate_lifecycle(pcg, contract) == (
        "krylov_recycling_requires_gmres_or_fgmres"
    )
    payload["action"]["configuration"] = {
        "solver": {"method": "gmres", "max_iter": 200, "krylov_dim": 20},
        "preconditioner": {"family": "none"},
    }
    identity_pc = FormalActionProposal.model_validate(payload)
    assert _validate_lifecycle(identity_pc, contract) == (
        "krylov_recycling_requires_material_preconditioner"
    )


def test_native_q_recycling_transition_failure_is_charged_without_fallback(
    monkeypatch,
) -> None:
    closed: list[bool] = []
    verified_solution = np.arange(8, dtype=np.float64)
    verified_bundle = PrivateVerifiedSolutionBundle(
        values=(verified_solution,),
        source_receipt_sha256s=("d" * 64,),
        source_operator_sha256="e" * 64,
        coordinate_system_sha256="f" * 64,
        source_sequence_position=0,
    )

    class FakeNativeSession:
        def __init__(self, **_kwargs):
            self.closed = False

        @property
        def lifecycle_state(self):
            return {
                "retained_setup_session_available": True,
                "cross_matrix_setup_reuse_supported": True,
                "krylov_recycling_supported": True,
            }

        def lifecycle_violation(self, _proposal):
            return None

        def execute(self, _proposal):
            return NativeActionEvidence(
                public_event={"event_kind": "group_completed", "phase": "terminal"},
                public_card={
                    "verified_feedback": {
                        "latest_action": {
                            "failure": None,
                            "time": {
                                "setup_sec": 0.0,
                                "solve_sec": 0.0,
                                "verify_sec": 0.0,
                                "numerical_accounted_sec": 0.0,
                            },
                        }
                    }
                },
                public_result={
                    "contract_satisfied": True,
                    "coverage_satisfied": True,
                    "coverage": 1.0,
                    "coverage_threshold": 1.0,
                    "accepted_rhs_count": 1,
                    "rhs_results": [],
                    "time": {"numerical_accounted_sec": 0.0},
                    "memory": {"peak_bytes": 1024, "current_bytes": 1024},
                    "resource_contract": {"satisfied": True},
                    "terminal_reason": "coverage_satisfied",
                },
                private_audit={},
                action={},
                target_ordinals=(0,),
                action_rhs_results=(
                    {
                        "ordinal": 0,
                        "status": "success",
                        "accepted": True,
                        "true_relative_residual": 1e-12,
                        "iterations": 1,
                    },
                ),
                verified_solution_values=(verified_solution,),
                private_verified_solution_bundle=verified_bundle,
            )

        def advance_q_position(self, **_kwargs):
            raise TrustedWorkloadRemoteError(
                "controller_misuse",
                "Krylov recycling requires an acknowledged prior Arnoldi basis",
            )

        def close(self):
            self.closed = True
            closed.append(True)

    monkeypatch.setattr(
        "agentic_solver.formal_protocol.unified_runtime.TrustedWorkloadWorkerSession",
        FakeNativeSession,
    )
    contract = WorkloadContract(
        contract_id="native-q-transition-failure",
        execution_platform="autopcg_native_v1",
        regime="Q",
        system_count=2,
        rhs_count=1,
        target_tolerance=1e-8,
        coverage_threshold=1.0,
        admissible_solvers=["gmres"],
        admissible_preconditioners=["ilu"],
        available_backends=["hypre_native_session"],
        peak_memory_bytes=2**30,
        workload_deadline_sec=60.0,
        proposal_budget=2,
        trusted_execution_budget=2,
    )
    action = {
        "execution_platform": "autopcg_native_v1",
        "backend": "hypre_native_session",
        "configuration": normalize_configuration(
            {
                "solver": {
                    "method": "gmres",
                    "max_iter": 200,
                    "krylov_dim": 20,
                },
                "preconditioner": {"family": "ilu", "ilu": {}},
            },
            trusted_spd=False,
        ),
    }
    cold = FormalActionProposal.model_validate(
        {
            "kind": "action",
            "action": action,
            "lifecycle": {
                "initial_guess": "zero",
                "setup_operation": "build",
            },
        }
    )
    recycle = cold.model_copy(
        update={
            "lifecycle": cold.lifecycle.model_copy(
                update={
                    "initial_guess": "previous_verified_solution",
                    "setup_operation": "reuse_previous_matrix",
                    "krylov_recycle_dimension": 8,
                }
            )
        }
    )
    workload = FormalWorkload(
        workload_id="native-q-transition-failure",
        contract=contract,
        case_specs=[
            BenchmarkCaseSpec(
                case_id=f"native-q-transition-failure-{index}",
                generator="diagonal_dominant",
                params={"n": 8, "seed": index},
            )
            for index in range(2)
        ],
        rhs_seeds=[0],
    )

    result = run_formal_workload(
        run_id="native-q-transition-failure",
        protocol_sha256="c" * 64,
        arm_id="setup_reuse_krylov_recycling",
        workload=workload,
        proposer=ScriptedFormalProposer(
            [cold.model_dump_json(), recycle.model_dump_json()]
        ),
        epsilon_b=1e-15,
    )

    assert result.satisfied is False
    assert len(result.run.executions) == 2
    assert result.run.executions[-1].failure_label == (
        "q_native_lifecycle_transition_failure"
    )
    assert result.run.executions[-1].accepted is False
    assert closed


def test_native_m_action_separates_full_batch_scope_from_setup_amortization() -> None:
    payload = _superlu_proposal().model_dump(mode="python")
    payload["lifecycle"].update(
        {
            "rhs_per_setup": 2,
            "native_rhs_block_size": 1,
        }
    )
    proposal = FormalActionProposal.model_validate(payload, strict=True)

    action = parse_action(native_workload_action(proposal, decision_rhs_count=8))

    assert action.decision_rhs_count == 8
    assert action.rhs_per_setup == 2
    assert action.rhs_selector == "pending_in_order"


def test_native_protocol_binding_replaces_backend_without_relabeling_contract() -> None:
    legacy = WorkloadContract(
        contract_id="legacy-contract",
        regime="M",
        system_count=1,
        rhs_count=3,
        target_tolerance=1e-8,
        coverage_threshold=1.0,
        admissible_solvers=["gmres"],
        admissible_preconditioners=["none"],
        available_backends=["scipy"],
        peak_memory_bytes=2**30,
        workload_deadline_sec=60.0,
        proposal_budget=4,
        trusted_execution_budget=4,
    )
    native = bind_contract_to_native_platform(
        legacy,
        environment_fingerprint_sha256="a" * 64,
        backend_versions={"hypre_native_session": "3.1.0@test"},
    )

    assert legacy.execution_platform == "scipy_legacy_v1"
    assert native.execution_platform == "autopcg_native_v1"
    assert native.contract_id.startswith("native-contract::")
    assert native.available_backends == [
        "hypre_native_session",
        "superlu_serial_session",
    ]
    assert "superlu_mt_session" not in native.model_dump_json()
    fixed = native_fixed_default_action(native)
    assert fixed.lifecycle is not None and fixed.lifecycle.rhs_per_setup == 3
    assert fixed.lifecycle.native_rhs_block_size == 1


def test_package_default_dispatches_to_native_hypre_fixed_configuration() -> None:
    case = materialize_case(
        BenchmarkCaseSpec(
            case_id="native-fixed-default",
            generator="diagonal_dominant",
            params={"n": 8, "seed": 3},
        )
    )
    contract = bind_contract_to_native_platform(
        WorkloadContract(
            contract_id="legacy-s",
            regime="S",
            system_count=1,
            rhs_count=1,
            target_tolerance=1e-8,
            coverage_threshold=1.0,
            admissible_solvers=["gmres"],
            admissible_preconditioners=["none"],
            available_backends=["scipy"],
            peak_memory_bytes=2**30,
            workload_deadline_sec=60.0,
            proposal_budget=1,
            trusted_execution_budget=1,
        ),
        environment_fingerprint_sha256="b" * 64,
        backend_versions={"hypre_native_session": "3.1.0@test"},
    )
    card = project_workload_card(
        profile=profile_matrix(case),
        contract=contract,
        remaining_proposals=1,
        remaining_executions=1,
    )
    result = PackageDefaultProposer().propose(card)

    assert card.action_capabilities["lifecycle"]["setup_operation"] == ["build"]
    prior = compile_expert_prior(card.action_capabilities)
    assert "HYPRE CPU AMG" in prior
    assert "HYPRE ILUT uses drop_threshold together with max_nnz_row" in prior
    assert "Equilibration=true" in prior
    assert "drop_tol and fill_factor" not in prior
    assert "Unavailable HYPRE" not in prior
    assert result.status == "parsed"
    assert result.proposal is not None and result.proposal.action is not None
    assert result.proposal.action.backend == "hypre_native_session"
    assert result.proposal.action.configuration["solver"]["method"] == "gmres"
    assert result.proposal.action.configuration["preconditioner"]["family"] == "amg"

    history_card = card.model_copy(
        update={
            "public_history": [
                {
                    "action": result.proposal.action.model_dump(mode="json"),
                    "lifecycle": result.proposal.lifecycle.model_dump(mode="json"),
                    "feedback": {
                        "accepted": False,
                        "failure_label": "true_residual_rejection",
                        "residual_ratio_to_target": 2.0,
                    },
                }
            ]
        }
    )
    compact = compact_prompt_payload(history_card)
    prompt = formal_messages(history_card)[0].content
    search_state = _bounded_search_state(history_card, incumbent_exists=False)
    assert compact["action_space"]["execution_platform"] == "autopcg_native_v1"
    assert compact["output_contract"]["action_shape"]["tool_name"] == (
        "binds_one_action_space_branch"
    )
    assert "drop_tol" not in json.dumps(compact["output_contract"])
    assert search_state["tried_legal_pairs"] == ["gmres|amg"]
    assert search_state["attempted_action_count"] == 1
    assert "provide every field in that tool's input schema" in prompt
    assert "Do not submit a nested or stringified configuration object" in prompt
    assert "All four lifecycle fields" in prompt


def test_native_m_package_default_reuses_setup_with_scalar_rhs_apply() -> None:
    case = materialize_case(
        BenchmarkCaseSpec(
            case_id="native-m-package-default",
            generator="diagonal_dominant",
            params={"n": 8, "seed": 41},
        )
    )
    contract = bind_contract_to_native_platform(
        WorkloadContract(
            contract_id="legacy-native-m-package-default",
            regime="M",
            system_count=1,
            rhs_count=4,
            target_tolerance=1e-8,
            coverage_threshold=1.0,
            admissible_solvers=["gmres"],
            admissible_preconditioners=["amg"],
            available_backends=["scipy"],
            peak_memory_bytes=2**30,
            workload_deadline_sec=60.0,
            proposal_budget=1,
            trusted_execution_budget=1,
        ),
        environment_fingerprint_sha256="b" * 64,
        backend_versions={"hypre_native_session": "3.1.0@test"},
    )
    card = project_workload_card(
        profile=profile_matrix(case),
        contract=contract,
        remaining_proposals=1,
        remaining_executions=1,
        constraint_metadata=[case.metadata],
    )

    result = PackageDefaultProposer().propose(card)

    assert result.status == "parsed"
    assert result.proposal is not None
    assert result.proposal.lifecycle is not None
    assert result.proposal.lifecycle.rhs_per_setup == 4
    assert result.proposal.lifecycle.native_rhs_block_size == 1
    assert _validate_lifecycle(result.proposal, contract) is None


def test_native_public_lifecycle_contract_distinguishes_rhs_apply_modes() -> None:
    case = materialize_case(
        BenchmarkCaseSpec(
            case_id="native-m-lifecycle-capabilities",
            generator="diagonal_dominant",
            params={"n": 8, "seed": 4},
        )
    )
    contract = bind_contract_to_native_platform(
        WorkloadContract(
            contract_id="legacy-m-lifecycle-capabilities",
            regime="M",
            system_count=1,
            rhs_count=4,
            target_tolerance=1e-8,
            coverage_threshold=1.0,
            admissible_solvers=["gmres", "direct"],
            admissible_preconditioners=["none"],
            available_backends=["scipy"],
            allow_direct=True,
            peak_memory_bytes=2**30,
            workload_deadline_sec=60.0,
            proposal_budget=4,
            trusted_execution_budget=4,
        ),
        environment_fingerprint_sha256="b" * 64,
        backend_versions={
            "hypre_native_session": "3.1.0@test",
            "superlu_serial_session": "7.0.0@test",
        },
    )
    capabilities = public_action_capabilities(
        contract,
        profiles=profile_matrix(case),
        metadata=case.metadata,
    )

    assert capabilities["native_backends"]["hypre_native_session"][
        "lifecycle_contract"
    ] == {
        "native_rhs_block_size": {"minimum": 1, "maximum": 1},
        "rhs_apply_mode": "repeated_scalar_apply",
    }
    assert capabilities["native_backends"]["superlu_serial_session"][
        "lifecycle_contract"
    ]["native_rhs_block_size"] == {"minimum": 1, "maximum": 4}
    card = project_workload_card(
        profile=profile_matrix(case),
        contract=contract,
        remaining_proposals=4,
        remaining_executions=4,
        constraint_metadata=[case.metadata],
    )
    compact = compact_prompt_payload(card)
    lifecycle = compact["action_space"]["action_branch_lifecycle_contracts"]
    assert lifecycle["hypre_native_session|gmres|none"][
        "native_rhs_block_size"
    ]["maximum"] == 1
    assert lifecycle["superlu_serial_session|direct|none"][
        "native_rhs_block_size"
    ]["maximum"] == 4
    assert "native_rhs_block_size" not in compact["action_space"]["lifecycle"]

    tools_by_name = {
        tool["name"]: tool for tool in formal_action_tools(capabilities)
    }
    hypre_block_schema = tools_by_name[
        "submit_native_hypre_gmres_none"
    ]["input_schema"]["properties"]["native_rhs_block_size"]["anyOf"][0]
    superlu_block_schema = tools_by_name[
        "submit_native_superlu_direct_none"
    ]["input_schema"]["properties"]["native_rhs_block_size"]["anyOf"][0]
    assert hypre_block_schema == {"type": "integer", "minimum": 1, "maximum": 1}
    assert superlu_block_schema == {"type": "integer", "minimum": 1, "maximum": 4}
    invalid_payload = native_fixed_default_action(contract).model_dump(mode="python")
    invalid_payload["lifecycle"]["native_rhs_block_size"] = 2
    invalid = FormalActionProposal.model_validate(invalid_payload, strict=True)
    assert (
        _validate_lifecycle(invalid, contract)
        == "hypre_native_rhs_block_size_must_equal_one"
    )


def test_native_q_uses_one_fresh_session_per_sequence_position(monkeypatch) -> None:
    sessions = []

    class FakeNativeSession:
        def __init__(self, **kwargs):
            self.cases = list(kwargs["cases"])
            self.closed = False
            sessions.append(self)

        @property
        def lifecycle_state(self):
            return {
                "retained_setup_session_available": False,
                "cross_matrix_setup_reuse_supported": False,
            }

        def lifecycle_violation(self, _proposal):
            return None

        def execute(self, proposal):
            return NativeActionEvidence(
                public_event={
                    "event_kind": "group_completed",
                    "phase": "terminal",
                },
                public_card={
                    "verified_feedback": {
                        "latest_action": {
                            "failure": None,
                            "time": {
                                "setup_sec": 0.0,
                                "solve_sec": 0.0,
                                "verify_sec": 0.0,
                                "numerical_accounted_sec": 0.0,
                            },
                        }
                    }
                },
                public_result={
                    "contract_satisfied": True,
                    "coverage_satisfied": True,
                    "coverage": 1.0,
                    "coverage_threshold": 1.0,
                    "accepted_rhs_count": 1,
                    "rhs_results": [],
                    "time": {"numerical_accounted_sec": 0.0},
                    "memory": {"peak_bytes": 1024, "current_bytes": 1024},
                    "resource_contract": {"satisfied": True},
                    "terminal_reason": "coverage_satisfied",
                },
                private_audit={},
                action={},
                target_ordinals=(0,),
                action_rhs_results=(
                    {
                        "ordinal": 0,
                        "status": "success",
                        "accepted": True,
                        "true_relative_residual": 1e-12,
                        "iterations": 1,
                    },
                ),
            )

        def close(self):
            self.closed = True

    monkeypatch.setattr(
        "agentic_solver.formal_protocol.unified_runtime.TrustedWorkloadWorkerSession",
        FakeNativeSession,
    )
    contract = WorkloadContract(
        contract_id="native-q",
        execution_platform="autopcg_native_v1",
        regime="Q",
        system_count=2,
        rhs_count=1,
        target_tolerance=1e-8,
        coverage_threshold=1.0,
        admissible_solvers=["direct"],
        admissible_preconditioners=["none"],
        available_backends=["superlu_serial_session"],
        peak_memory_bytes=2**30,
        workload_deadline_sec=60.0,
        proposal_budget=2,
        trusted_execution_budget=2,
    )
    response = json.dumps(_superlu_proposal().model_dump(mode="json"))
    workload = FormalWorkload(
        workload_id="native-q",
        contract=contract,
        case_specs=[
            BenchmarkCaseSpec(
                case_id=f"native-q-{index}",
                generator="diagonal_dominant",
                params={"n": 8, "seed": index},
            )
            for index in range(2)
        ],
        rhs_seeds=[0],
    )
    result = run_formal_workload(
        run_id="native-q",
        protocol_sha256="c" * 64,
        arm_id="joint_structured",
        workload=workload,
        proposer=ScriptedFormalProposer([response, response]),
        epsilon_b=1e-15,
    )

    assert result.satisfied is True
    assert len(sessions) == 2
    assert all(session.closed for session in sessions)
    assert [card.sequence_position for card in result.public_cards] == [0, 1]
    assert all(
        card.lifecycle_state["clean_session_rebuild_required"] is True
        for card in result.public_cards
    )


def test_native_q_deferred_candidates_isolate_sessions_and_consume_reuse_once(
    monkeypatch,
) -> None:
    sessions = []
    advances = []

    class FakeNativeSession:
        def __init__(self, **kwargs):
            self.closed = False
            self.position = kwargs["sequence_position"]
            sessions.append(self)

        @property
        def lifecycle_state(self):
            return {
                "retained_setup_session_available": True,
                "clean_session_rebuild_required": False,
                "cross_matrix_setup_reuse_supported": True,
                "krylov_recycling_supported": True,
                "current_sequence_position": self.position,
            }

        def lifecycle_violation(self, _proposal):
            return None

        def advance_q_position(self, *, target_sequence_position, **_kwargs):
            if target_sequence_position != self.position + 1:
                raise ValueError("Q setup reuse requires the immediate next position")
            self.position = target_sequence_position
            advances.append(target_sequence_position)
            return {}

        def execute(self, _proposal):
            verified_solution = np.arange(8, dtype=np.float64)
            verified_bundle = PrivateVerifiedSolutionBundle(
                values=(verified_solution,),
                source_receipt_sha256s=("d" * 64,),
                source_operator_sha256="e" * 64,
                coordinate_system_sha256="f" * 64,
                source_sequence_position=self.position,
            )
            return NativeActionEvidence(
                public_event={"event_kind": "group_completed", "phase": "terminal"},
                public_card={
                    "verified_feedback": {
                        "latest_action": {
                            "failure": None,
                            "time": {
                                "setup_sec": 0.0,
                                "solve_sec": 0.0,
                                "verify_sec": 0.0,
                                "numerical_accounted_sec": 0.0,
                            },
                        }
                    }
                },
                public_result={
                    "contract_satisfied": True,
                    "coverage_satisfied": True,
                    "coverage": 1.0,
                    "coverage_threshold": 1.0,
                    "accepted_rhs_count": 1,
                    "rhs_results": [],
                    "time": {"numerical_accounted_sec": 0.0},
                    "memory": {"peak_bytes": 1024, "current_bytes": 1024},
                    "resource_contract": {"satisfied": True},
                    "terminal_reason": "coverage_satisfied",
                },
                private_audit={},
                action={},
                target_ordinals=(0,),
                action_rhs_results=(
                    {
                        "ordinal": 0,
                        "status": "success",
                        "accepted": True,
                        "true_relative_residual": 1e-12,
                        "iterations": 1,
                    },
                ),
                verified_solution_values=(verified_solution,),
                private_verified_solution_bundle=verified_bundle,
            )

        def close(self):
            self.closed = True

    monkeypatch.setattr(
        "agentic_solver.formal_protocol.unified_runtime.TrustedWorkloadWorkerSession",
        FakeNativeSession,
    )
    contract = WorkloadContract(
        contract_id="native-q-deferred-session-isolation",
        execution_platform="autopcg_native_v1",
        regime="Q",
        system_count=2,
        rhs_count=1,
        target_tolerance=1e-8,
        coverage_threshold=1.0,
        admissible_solvers=["gmres"],
        admissible_preconditioners=["amg"],
        available_backends=["hypre_native_session"],
        peak_memory_bytes=2**30,
        workload_deadline_sec=60.0,
        proposal_budget=4,
        trusted_execution_budget=4,
    )
    build_a = native_fixed_default_action(contract)
    build_b_payload = build_a.model_dump(mode="python")
    build_b_payload["action"]["configuration"]["solver"]["max_iter"] += 1
    build_b = FormalActionProposal.model_validate(build_b_payload, strict=True)
    reuse_a = build_a.model_copy(
        update={
            "lifecycle": build_a.lifecycle.model_copy(
                update={
                    "initial_guess": "previous_verified_solution",
                    "setup_operation": "reuse_previous_matrix",
                }
            )
        }
    )
    reuse_b_payload = reuse_a.model_dump(mode="python")
    reuse_b_payload["action"]["configuration"]["solver"]["max_iter"] += 2
    reuse_b = FormalActionProposal.model_validate(reuse_b_payload, strict=True)
    workload = FormalWorkload(
        workload_id="native-q-deferred-session-isolation",
        contract=contract,
        case_specs=[
            BenchmarkCaseSpec(
                case_id=f"native-q-deferred-session-isolation-{index}",
                generator="diagonal_dominant",
                params={"n": 8, "seed": index},
            )
            for index in range(2)
        ],
        rhs_seeds=[0],
    )

    result = run_formal_workload(
        run_id="native-q-deferred-session-isolation",
        protocol_sha256="c" * 64,
        arm_id="joint_independent_best_of_n",
        workload=workload,
        proposer=ScriptedFormalProposer(
            [
                build_a.model_dump_json(),
                build_b.model_dump_json(),
                reuse_a.model_dump_json(),
                reuse_b.model_dump_json(),
            ]
        ),
        epsilon_b=1e-15,
        history_visibility="none",
        stop_on_first_accepted=False,
        freeze_public_budget_state=True,
        independent_candidate_width=2,
        stop_policy="independent_abstention",
    )

    assert result.satisfied is True
    assert len(result.run.proposals) == 4
    assert len(result.run.executions) == 3
    assert result.run.proposals[-1].legality_reason == "native_setup_reuse_unavailable"
    assert advances == [1]
    assert len(sessions) == 2
    assert all(session.closed for session in sessions)


def test_native_q_transfers_only_verifier_bound_private_solution(monkeypatch) -> None:
    session_inputs = []
    verified_solution = np.arange(8, dtype=np.float64)
    verified_bundle = PrivateVerifiedSolutionBundle(
        values=(verified_solution,),
        source_receipt_sha256s=("d" * 64,),
        source_operator_sha256="e" * 64,
        coordinate_system_sha256="f" * 64,
        source_sequence_position=0,
    )

    class FakeNativeSession:
        def __init__(self, **kwargs):
            self.closed = False
            self.position = kwargs["sequence_position"]
            session_inputs.append(kwargs.get("initial_verified_solution_bundle"))

        @property
        def lifecycle_state(self):
            return {
                "retained_setup_session_available": False,
                "cross_matrix_setup_reuse_supported": False,
            }

        def lifecycle_violation(self, _proposal):
            return None

        def execute(self, _proposal):
            return NativeActionEvidence(
                public_event={"event_kind": "group_completed", "phase": "terminal"},
                public_card={
                    "verified_feedback": {
                        "latest_action": {
                            "failure": None,
                            "time": {
                                "setup_sec": 0.0,
                                "solve_sec": 0.0,
                                "verify_sec": 0.0,
                                "numerical_accounted_sec": 0.0,
                            },
                        }
                    }
                },
                public_result={
                    "contract_satisfied": True,
                    "coverage_satisfied": True,
                    "coverage": 1.0,
                    "coverage_threshold": 1.0,
                    "accepted_rhs_count": 1,
                    "rhs_results": [],
                    "time": {"numerical_accounted_sec": 0.0},
                    "memory": {"peak_bytes": 1024, "current_bytes": 1024},
                    "resource_contract": {"satisfied": True},
                    "terminal_reason": "coverage_satisfied",
                },
                private_audit={},
                action={},
                target_ordinals=(0,),
                action_rhs_results=(
                    {
                        "ordinal": 0,
                        "status": "success",
                        "accepted": True,
                        "true_relative_residual": 1e-12,
                        "iterations": 1,
                    },
                ),
                verified_solution_values=(verified_solution,),
                private_verified_solution_bundle=verified_bundle,
            )

        def close(self):
            self.closed = True

    monkeypatch.setattr(
        "agentic_solver.formal_protocol.unified_runtime.TrustedWorkloadWorkerSession",
        FakeNativeSession,
    )
    contract = WorkloadContract(
        contract_id="native-q-private-warm-start",
        execution_platform="autopcg_native_v1",
        regime="Q",
        system_count=2,
        rhs_count=1,
        target_tolerance=1e-8,
        coverage_threshold=1.0,
        admissible_solvers=["gmres"],
        admissible_preconditioners=["amg"],
        available_backends=["hypre_native_session"],
        peak_memory_bytes=2**30,
        workload_deadline_sec=60.0,
        proposal_budget=2,
        trusted_execution_budget=2,
    )
    cold = native_fixed_default_action(contract)
    warm = cold.model_copy(
        update={
            "lifecycle": cold.lifecycle.model_copy(
                update={"initial_guess": "previous_verified_solution"}
            )
        }
    )
    workload = FormalWorkload(
        workload_id="native-q-private-warm-start",
        contract=contract,
        case_specs=[
            BenchmarkCaseSpec(
                case_id=f"native-q-private-warm-start-{index}",
                generator="diagonal_dominant",
                params={"n": 8, "seed": index},
            )
            for index in range(2)
        ],
        rhs_seeds=[0],
    )

    result = run_formal_workload(
        run_id="native-q-private-warm-start",
        protocol_sha256="c" * 64,
        arm_id="warm_start",
        workload=workload,
        proposer=ScriptedFormalProposer(
            [
                cold.model_dump_json(),
                warm.model_dump_json(),
            ]
        ),
        epsilon_b=1e-15,
    )

    assert result.satisfied is True
    assert session_inputs == [None, verified_bundle]
    public_serialization = result.model_dump_json()
    assert "private_verified_solution_bundle" not in public_serialization
    assert "source_receipt_sha256s" not in public_serialization


def test_native_q_warm_start_without_verified_predecessor_fails_closed(
    monkeypatch,
) -> None:
    sessions = []

    class UnexpectedNativeSession:
        def __init__(self, **_kwargs):
            sessions.append(self)

    monkeypatch.setattr(
        "agentic_solver.formal_protocol.unified_runtime.TrustedWorkloadWorkerSession",
        UnexpectedNativeSession,
    )
    contract = WorkloadContract(
        contract_id="native-q-missing-private-warm-start",
        execution_platform="autopcg_native_v1",
        regime="Q",
        system_count=2,
        rhs_count=1,
        target_tolerance=1e-8,
        coverage_threshold=1.0,
        admissible_solvers=["gmres"],
        admissible_preconditioners=["amg"],
        available_backends=["hypre_native_session"],
        peak_memory_bytes=2**30,
        workload_deadline_sec=60.0,
        proposal_budget=2,
        trusted_execution_budget=2,
    )
    cold = native_fixed_default_action(contract)
    warm = cold.model_copy(
        update={
            "lifecycle": cold.lifecycle.model_copy(
                update={"initial_guess": "previous_verified_solution"}
            )
        }
    )
    workload = FormalWorkload(
        workload_id="native-q-missing-private-warm-start",
        contract=contract,
        case_specs=[
            BenchmarkCaseSpec(
                case_id=f"native-q-missing-private-warm-start-{index}",
                generator="diagonal_dominant",
                params={"n": 8, "seed": index},
            )
            for index in range(2)
        ],
        rhs_seeds=[0],
    )

    result = run_formal_workload(
        run_id="native-q-missing-private-warm-start",
        protocol_sha256="c" * 64,
        arm_id="warm_start",
        workload=workload,
        proposer=ScriptedFormalProposer(
            [warm.model_dump_json(), json.dumps({"kind": "stop"})]
        ),
        epsilon_b=1e-15,
    )

    assert result.satisfied is False
    assert sessions == []
    assert result.run.proposals[0].legality_reason == (
        "previous_verified_solution_unavailable"
    )


def test_hypre_v4_external_warm_start_preserves_rhs_identity() -> None:
    rhs = np.asarray([1.0, 2.0, 3.0], dtype=np.float64)
    guess_a = np.asarray([4.0, 5.0, 6.0], dtype=np.float64)
    guess_b = np.asarray([7.0, 8.0, 9.0], dtype=np.float64)
    rhs_sha256 = canonical_array_sha256(rhs)

    command_a, frame_a = _encode_rhs_transfer(
        ordinal=0,
        source_ordinal=-2,
        rhs=rhs,
        expected_sha256=rhs_sha256,
        external_initial_guess=guess_a,
    )
    command_b, frame_b = _encode_rhs_transfer(
        ordinal=0,
        source_ordinal=-2,
        rhs=rhs,
        expected_sha256=rhs_sha256,
        external_initial_guess=guess_b,
    )

    assert command_a == command_b
    assert frame_a != frame_b
    assert frame_a.endswith(rhs.astype("<f8").tobytes() + guess_a.tobytes())
    assert frame_b.endswith(rhs.astype("<f8").tobytes() + guess_b.tobytes())

    with pytest.raises(HypreNativeSessionError, match="external verified"):
        _encode_rhs_transfer(
            ordinal=0,
            source_ordinal=-2,
            rhs=rhs,
            expected_sha256=rhs_sha256,
            external_initial_guess=None,
        )


def test_native_candidates_never_inherit_prior_worker_acceptance(monkeypatch) -> None:
    sessions = []

    class FakeNativeSession:
        def __init__(self, **_kwargs):
            self.closed = False
            self.execute_count = 0
            sessions.append(self)

        @property
        def lifecycle_state(self):
            return {
                "retained_setup_session_available": False,
                "cross_matrix_setup_reuse_supported": False,
            }

        def lifecycle_violation(self, _proposal):
            return None

        def execute(self, _proposal):
            self.execute_count += 1
            accepted = len(sessions) == 2
            return NativeActionEvidence(
                public_event={"event_kind": "group_completed", "phase": "terminal"},
                public_card={
                    "verified_feedback": {
                        "latest_action": {
                            "failure": None,
                            "time": {
                                "setup_sec": 0.0,
                                "solve_sec": 0.0,
                                "verify_sec": 0.0,
                                "numerical_accounted_sec": 0.0,
                            },
                        }
                    }
                },
                public_result={
                    "contract_satisfied": accepted,
                    "coverage_satisfied": True,
                    "coverage": 1.0,
                    "coverage_threshold": 1.0,
                    "accepted_rhs_count": 1,
                    "rhs_results": [],
                    "time": {"numerical_accounted_sec": 0.0},
                    "memory": {"peak_bytes": 1024, "current_bytes": 1024},
                    "resource_contract": {"satisfied": accepted},
                    "terminal_reason": (
                        "coverage_satisfied"
                        if accepted
                        else "resource_contract_unsatisfied"
                    ),
                },
                private_audit={},
                action={},
                target_ordinals=(0,),
                action_rhs_results=(
                    {
                        "ordinal": 0,
                        "status": "success",
                        "accepted": True,
                        "true_relative_residual": 1e-12,
                        "iterations": 1,
                    },
                ),
            )

        def close(self):
            self.closed = True

    monkeypatch.setattr(
        "agentic_solver.formal_protocol.unified_runtime.TrustedWorkloadWorkerSession",
        FakeNativeSession,
    )
    contract = WorkloadContract(
        contract_id="native-s-fresh-candidates",
        execution_platform="autopcg_native_v1",
        regime="S",
        system_count=1,
        rhs_count=1,
        target_tolerance=1e-8,
        coverage_threshold=1.0,
        admissible_solvers=["direct"],
        admissible_preconditioners=["none"],
        available_backends=["superlu_serial_session"],
        peak_memory_bytes=2**30,
        workload_deadline_sec=60.0,
        proposal_budget=2,
        trusted_execution_budget=2,
    )
    second_payload = _superlu_proposal().model_dump(mode="json")
    second_payload["action"]["configuration"]["diagonal_pivot_threshold"] = 0.5
    workload = FormalWorkload(
        workload_id="native-s-fresh-candidates",
        contract=contract,
        case_specs=[
            BenchmarkCaseSpec(
                case_id="native-s-fresh-candidates",
                generator="diagonal_dominant",
                params={"n": 8, "seed": 0},
            )
        ],
        rhs_seeds=[0],
    )

    result = run_formal_workload(
        run_id="native-s-fresh-candidates",
        protocol_sha256="d" * 64,
        arm_id="structured_free_parent",
        workload=workload,
        proposer=ScriptedFormalProposer(
            [
                json.dumps(_superlu_proposal().model_dump(mode="json")),
                json.dumps(second_payload),
            ]
        ),
        epsilon_b=1e-15,
    )

    assert result.satisfied is True
    assert len(sessions) == 2
    assert all(session.execute_count == 1 for session in sessions)
    assert all(session.closed for session in sessions)
    assert len(result.run.executions) == 2
