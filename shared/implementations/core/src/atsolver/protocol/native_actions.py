from __future__ import annotations

from typing import Any, Literal, Mapping

from pydantic import model_validator

from atsolver.numerics.hypre_native_backend import normalize_configuration
from atsolver.numerics.superlu_serial_session_backend import (
    _validate_session_configuration as validate_superlu_serial_configuration,
)
from atsolver.schemas import StrictModel


NATIVE_EXECUTION_PLATFORM = "autopcg_native_v1"
NativeBackend = Literal["hypre_native_session", "superlu_serial_session"]


class NativeSolverConfigurationAction(StrictModel):
    execution_platform: Literal["autopcg_native_v1"] = NATIVE_EXECUTION_PLATFORM
    backend: NativeBackend
    configuration: dict[str, Any]

    @model_validator(mode="after")
    def validate_configuration(self) -> "NativeSolverConfigurationAction":
        if self.backend == "hypre_native_session":
            normalize_configuration(self.configuration, trusted_spd=True)
        else:
            validate_superlu_serial_configuration(self.configuration)
        return self


def native_solver_name(action: NativeSolverConfigurationAction) -> str:
    if action.backend == "superlu_serial_session":
        return "direct"
    solver = _mapping(action.configuration.get("solver"), label="solver")
    method = solver.get("method")
    if not isinstance(method, str) or not method:
        raise ValueError("native HYPRE solver.method is unavailable")
    return method


def native_preconditioner_name(action: NativeSolverConfigurationAction) -> str:
    if action.backend == "superlu_serial_session":
        return "none"
    preconditioner = _mapping(action.configuration.get("preconditioner"), label="preconditioner")
    family = preconditioner.get("family")
    if not isinstance(family, str) or not family:
        raise ValueError("native HYPRE preconditioner.family is unavailable")
    return family


def normalize_native_configuration_for_trust(
    action: NativeSolverConfigurationAction, *, trusted_spd: bool
) -> dict[str, Any]:
    if action.backend == "hypre_native_session":
        return normalize_configuration(action.configuration, trusted_spd=trusted_spd)
    return validate_superlu_serial_configuration(action.configuration)


def _mapping(value: Any, *, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"native {label} configuration must be an object")
    return value
