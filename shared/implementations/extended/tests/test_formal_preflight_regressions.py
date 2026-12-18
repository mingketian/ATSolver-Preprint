from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import sparse

import agentic_solver.benchmark.advisor_inputs as advisor_inputs
from agentic_solver.benchmark.cases import BenchmarkCaseSpec, materialize_case
from agentic_solver.formal_protocol.preflight import _core_prompt_protocol_valid
from agentic_solver.formal_protocol.schemas import FormalCampaignPlan
from agentic_solver.formal_protocol.workload_summary import (
    build_operator_transition_summary,
)
from agentic_solver.matrix_cases.case import MatrixCase


ROOT = Path(__file__).resolve().parents[1]
PLANS = ROOT / "study/four_contributions_v3/plans"


def _mfem_variant_spec(relative_shift: float) -> BenchmarkCaseSpec:
    return BenchmarkCaseSpec(
        case_id=f"mfem-variant-{relative_shift}",
        generator="mfem_assembly",
        params={
            "family": "unit",
            "cells": 2,
            "coefficients": {},
            "operator_diagonal_shift_relative": relative_shift,
        },
    )


def test_mfem_q_operator_variants_are_applied(
    monkeypatch,
) -> None:
    base = sparse.csr_matrix([[4.0, -1.0], [-1.0, 2.0]])

    def load_prepared_mfem_case(**kwargs) -> MatrixCase:
        return MatrixCase(
            case_id=str(kwargs["case_id"]),
            A=base.copy(),
            b=np.ones(2),
        )

    monkeypatch.setattr(
        advisor_inputs,
        "load_prepared_mfem_case",
        load_prepared_mfem_case,
    )

    all_changed = [
        materialize_case(_mfem_variant_spec(shift))
        for shift in (0.0, 1.0e-5, 1.0e-4, 1.0e-3)
    ]
    mixed = [
        materialize_case(_mfem_variant_spec(shift))
        for shift in (0.0, 0.0, 1.0e-3, 1.0e-3)
    ]

    assert build_operator_transition_summary(all_changed)[
        "changed_operator_transition_count"
    ] == 3
    mixed_summary = build_operator_transition_summary(mixed)
    assert mixed_summary["identical_operator_transition_count"] == 2
    assert mixed_summary["changed_operator_transition_count"] == 1


def test_advisor_budget_six_prompt_contract_is_supported() -> None:
    payload = json.loads(
        (PLANS / "sensitivity_rq1_budget_6.candidate.json").read_text(
            encoding="utf-8"
        )
    )
    plan = FormalCampaignPlan.model_validate(payload)

    assert plan.evaluation_panel["comparison_system_id"] == (
        "rq1_budget_sensitivity_b6"
    )
    assert _core_prompt_protocol_valid(plan, current_protocol=True)
