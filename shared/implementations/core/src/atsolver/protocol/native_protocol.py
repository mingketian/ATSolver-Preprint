from __future__ import annotations


from atsolver.numerics.hypre_native_backend import normalize_configuration
from atsolver.protocol.native_actions import NATIVE_EXECUTION_PLATFORM
from atsolver.protocol.schemas import (
    FormalActionProposal,
    FormalLifecycleIntent,
    WorkloadContract,
)


HYPRE_NATIVE_BACKEND = "hypre_native_session"


def native_fixed_default_action(contract: WorkloadContract) -> FormalActionProposal:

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
            native_rhs_block_size=1,
        ),
    )
