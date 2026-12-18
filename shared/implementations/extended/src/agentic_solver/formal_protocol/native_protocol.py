"""Versioned protocol binding for the teacher-provided native platform."""

from __future__ import annotations

from typing import Mapping

from agentic_linear_solver.hypre_native_backend import normalize_configuration
from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.native_actions import NATIVE_EXECUTION_PLATFORM
from agentic_solver.formal_protocol.schemas import (
    CapabilityRecord,
    FormalActionProposal,
    FormalLifecycleIntent,
    FormalWorkloadPlan,
    WorkloadContract,
)


NATIVE_ITERATIVE_SOLVERS = ("pcg", "gmres", "fgmres", "bicgstab")
NATIVE_PRECONDITIONERS = ("none", "amg", "ilu", "fsai")
HYPRE_NATIVE_BACKEND = "hypre_native_session"
SUPERLU_SERIAL_BACKEND = "superlu_serial_session"


def native_fixed_default_action(contract: WorkloadContract) -> FormalActionProposal:
    """Return the non-LLM HYPRE GMRES+AMG fixed-default reference."""

    configuration = normalize_configuration(
        {
            "solver": {
                "method": "gmres",
                "max_iter": 1000,
                "krylov_dim": 30,
            },
            "preconditioner": {"family": "amg", "amg": {}},
        },
        trusted_spd=False,
    )
    return FormalActionProposal(
        kind="action",
        action={
            "execution_platform": NATIVE_EXECUTION_PLATFORM,
            "backend": HYPRE_NATIVE_BACKEND,
            "configuration": configuration,
        },
        lifecycle=FormalLifecycleIntent(
            initial_guess="zero",
            setup_operation="build",
            rhs_per_setup=contract.rhs_count,
            # HYPRE applies one RHS at a time while reusing the same setup.
            native_rhs_block_size=1,
        ),
    )


def native_rq2_fixed_parent_action(contract: WorkloadContract) -> FormalActionProposal:
    """Return the prespecified weak parent for the fixed-parent feedback study."""

    required = {
        "solver": "gmres" in contract.admissible_solvers,
        "preconditioner": "none" in contract.admissible_preconditioners,
        "backend": HYPRE_NATIVE_BACKEND in contract.available_backends,
        "single_rhs": contract.regime == "S" and contract.rhs_count == 1,
    }
    unavailable = sorted(name for name, available in required.items() if not available)
    if unavailable:
        raise ValueError(
            "RQ2 fixed parent is not legal for the native contract: "
            + ",".join(unavailable)
        )
    configuration = normalize_configuration(
        {
            "solver": {
                "method": "gmres",
                "max_iter": 2,
                "krylov_dim": 30,
            },
            "preconditioner": {"family": "none"},
        },
        trusted_spd=False,
    )
    return FormalActionProposal(
        kind="action",
        action={
            "execution_platform": NATIVE_EXECUTION_PLATFORM,
            "backend": HYPRE_NATIVE_BACKEND,
            "configuration": configuration,
        },
        lifecycle=FormalLifecycleIntent(
            initial_guess="zero",
            setup_operation="build",
            rhs_per_setup=1,
            native_rhs_block_size=1,
        ),
    )


def bind_contract_to_native_platform(
    contract: WorkloadContract,
    *,
    environment_fingerprint_sha256: str,
    backend_versions: Mapping[str, str],
) -> WorkloadContract:
    """Create a new contract; never relabel a legacy execution contract."""

    allow_direct = bool(contract.allow_direct)
    backends = [HYPRE_NATIVE_BACKEND]
    if allow_direct:
        backends.append(SUPERLU_SERIAL_BACKEND)
    components = list(backends)
    payload = contract.model_dump(mode="python")
    payload.update(
        {
            "contract_id": "pending-native-contract-id",
            "execution_platform": NATIVE_EXECUTION_PLATFORM,
            "admissible_solvers": [
                *NATIVE_ITERATIVE_SOLVERS,
                *(["direct"] if allow_direct else []),
            ],
            "admissible_preconditioners": list(NATIVE_PRECONDITIONERS),
            "available_backends": backends,
            "capability_record": CapabilityRecord(
                precision="float64",
                matrix_representation="assembled_sparse",
                hardware_class="cpu",
                available_components=components,
                backend_versions=dict(backend_versions),
                environment_fingerprint_sha256=environment_fingerprint_sha256,
            ).model_dump(mode="python"),
            "memory_contract_scope": "workload_retained_rss",
            "time_contract_scope": "numerical_lifecycle",
        }
    )
    if payload.get("peak_memory_bytes") is None:
        raise ValueError("native formal contracts require peak_memory_bytes")
    if payload.get("workload_deadline_sec") is None:
        raise ValueError("native formal contracts require workload_deadline_sec")
    identity_payload = dict(payload)
    identity_payload.pop("contract_id", None)
    payload["contract_id"] = f"native-contract::{canonical_sha256(identity_payload)}"
    return WorkloadContract.model_validate(payload)


def bind_workload_plan_to_native_platform(
    workload_plan: FormalWorkloadPlan,
    *,
    environment_fingerprint_sha256: str,
    backend_versions: Mapping[str, str],
) -> FormalWorkloadPlan:
    contract = bind_contract_to_native_platform(
        workload_plan.workload.contract,
        environment_fingerprint_sha256=environment_fingerprint_sha256,
        backend_versions=backend_versions,
    )
    workload = workload_plan.workload.model_copy(update={"contract": contract})
    return workload_plan.model_copy(
        update={
            "workload": workload,
            "fixed_action": native_fixed_default_action(contract),
        }
    )


__all__ = [
    "HYPRE_NATIVE_BACKEND",
    "NATIVE_ITERATIVE_SOLVERS",
    "NATIVE_PRECONDITIONERS",
    "SUPERLU_SERIAL_BACKEND",
    "bind_contract_to_native_platform",
    "bind_workload_plan_to_native_platform",
    "native_fixed_default_action",
    "native_rq2_fixed_parent_action",
]
