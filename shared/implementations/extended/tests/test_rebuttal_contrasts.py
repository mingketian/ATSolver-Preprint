"""Predeclared Task 1 comparisons use existing arms, with no additional runs."""

import argparse

from agentic_solver.cli import run_rebuttal_six_slot as cli
from agentic_solver.formal_protocol.rebuttal_analysis import CONTRASTS


def test_plan_and_analysis_predeclare_same_seven_contrasts_without_extra_searches():
    plan = cli.prepare_plan(argparse.Namespace(
        base_plan=cli.BASE_PLAN, provider_config=None, repetitions=1,
        action_timeout=120.0, numerical_budget=900.0,
    ))
    assert plan["comparisons"] == [f"{arm_a}-{arm_b}" for arm_a, arm_b in CONTRASTS]
    assert len(plan["comparisons"]) == 7
    assert plan["comparisons"][-2:] == [
        "atsolver_full-independent", "atsolver_full-structured_neutral",
    ]
    assert len(plan["arms"]) == 5
    assert plan["repetitions"] == [0]
    assert len(cli.task_order(plan, "formal")) == 175
    assert len(cli.task_order(plan, "smoke")) == 5
