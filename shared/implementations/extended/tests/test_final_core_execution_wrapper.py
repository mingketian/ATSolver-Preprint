from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from agentic_solver.formal_protocol.expert_prior import EXPERT_PRIOR_SOURCE_SHA256


def _module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "run_final_core_system.py"
    spec = importlib.util.spec_from_file_location("run_final_core_system", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("condition", ["direct", "not_applicable"])
def test_execution_wrapper_accepts_prompt_conditions_without_prior(condition: str) -> None:
    assert _module()._validate_prompt_binding(
        {
            "expert_prior_condition": condition,
            "expert_prior_enabled": False,
            "expert_prior_sha256": None,
        }
    ) == (condition, None)


def test_execution_wrapper_accepts_frozen_expert_prior() -> None:
    assert _module()._validate_prompt_binding(
        {
            "expert_prior_condition": "expert_guided",
            "expert_prior_enabled": True,
            "expert_prior_sha256": EXPERT_PRIOR_SOURCE_SHA256,
        }
    ) == ("expert_guided", EXPERT_PRIOR_SOURCE_SHA256)


def test_execution_wrapper_rejects_prior_on_direct_baseline() -> None:
    with pytest.raises(SystemExit, match="must not bind an Expert Prior"):
        _module()._validate_prompt_binding(
            {
                "expert_prior_condition": "direct",
                "expert_prior_enabled": True,
                "expert_prior_sha256": EXPERT_PRIOR_SOURCE_SHA256,
            }
        )


@pytest.mark.parametrize("system_id", ["atsolver", "best_of_n_seeded_atsolver"])
def test_execution_wrapper_accepts_sequential_atsolver_family(system_id: str) -> None:
    _module()._validate_sequential_policy_binding(
        SimpleNamespace(
            single_tune_funnel_protocol=None,
            sequential_atsolver_protocol=object(),
        ),
        system_id,
    )


def test_execution_wrapper_rejects_sequential_protocol_for_non_atsolver() -> None:
    with pytest.raises(SystemExit, match="must set sequential_atsolver_protocol to null"):
        _module()._validate_sequential_policy_binding(
            SimpleNamespace(
                single_tune_funnel_protocol=None,
                sequential_atsolver_protocol=object(),
            ),
            "expert_guided_best_of_n",
        )
