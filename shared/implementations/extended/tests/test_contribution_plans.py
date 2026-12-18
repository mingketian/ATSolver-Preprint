"""The generated contribution plans, and what each one must not lose.

These plans are what actually runs, so a design document that says the right
thing while the plan does something else is worse than no design at all. Each
test compares the plan against the property the contribution depends on rather
than against the document that describes it.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentic_solver.formal_protocol.campaign_plan import load_campaign_plan
from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.preflight import _contribution_protocol_violations

ROOT = Path(__file__).resolve().parents[1]
PLANS = ROOT / "study/four_contributions_v3/plans"
BASE = ROOT / "study/four_contributions_v3/population/research_v1.base.candidate.json"


def _plan(name: str) -> dict:
    return json.loads((PLANS / f"{name}.candidate.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def base() -> dict:
    return json.loads(BASE.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------
# The base plan
# --------------------------------------------------------------------------


def test_the_base_plan_is_the_advisor_population(base: dict) -> None:
    assert len(base["workloads"]) == 35
    generators = {w["workload"]["case_specs"][0]["generator"] for w in base["workloads"]}
    assert generators == {"matrix_market", "mfem_assembly"}


def test_the_base_plan_keeps_the_resampling_frame(base: dict) -> None:
    """32 provenance groups, one per family, is what the bootstrap resamples."""

    groups = {w["workload"]["provenance_sha256s"][0] for w in base["workloads"]}

    assert len(groups) == 32


def test_suitesparse_workloads_bind_a_checksummed_file(base: dict) -> None:
    """A plan must not be able to run against a different copy of a matrix."""

    rows = [
        w for w in base["workloads"]
        if w["workload"]["case_specs"][0]["generator"] == "matrix_market"
    ]

    assert len(rows) == 29
    for row in rows:
        params = row["workload"]["case_specs"][0]["params"]
        assert params["matrix_path"].endswith(".mat")
        assert len(params["file_sha256"]) == 64


def test_the_probed_contract_fields_survive_into_the_contract(base: dict) -> None:
    """The advisor probed these against measured peaks; a default would break it."""

    for row in base["workloads"]:
        contract = row["workload"]["contract"]
        assert contract["peak_memory_bytes"] == 1073741824
        assert contract["target_tolerance"] == 1e-8
        assert contract["per_action_timeout_sec"] == 30.0


def test_every_arm_is_given_the_horizon_as_its_budget(base: dict) -> None:
    """The budget is the horizon, not the population's declared 6.

    The comparison is between policies at equal charged slots, so a rung that
    ran at a different budget would be measuring the budget. The advisor's
    runner rewrites both budgets to the arm's horizon in ``_with_budget`` for
    the same reason, and its budget check counts 595 runs "at horizon 3".
    """

    assert base["horizon"] == 3
    assert base["best_of_n_width"] == base["horizon"]
    for row in base["workloads"]:
        contract = row["workload"]["contract"]
        assert contract["proposal_budget"] == base["horizon"]
        assert contract["trusted_execution_budget"] == base["horizon"]


# --------------------------------------------------------------------------
# C2
# --------------------------------------------------------------------------


def test_c2_runs_all_research_workloads_with_four_channels() -> None:
    plan = _plan("c2_multimodal_channels")

    assert len(plan["workloads"]) == 35
    assert plan["rq1_arms"] == ["channel_C", "channel_D", "channel_E", "channel_G"]
    assert plan["evaluation_panel"]["comparison_protocol"] == "c2_multimodal_channels_v2"
    assert plan["evaluation_panel"]["population_scope"] == (
        "all_35_advisor_research_workloads"
    )
    assert plan["evaluation_panel"]["prespecified_panel_identity_sha256"] == (
        canonical_sha256(sorted(item["workload"]["workload_id"] for item in plan["workloads"]))
    )


def test_c2_is_one_shot() -> None:
    """Otherwise the channel effect mixes with revision dynamics."""

    plan = _plan("c2_multimodal_channels")

    assert plan["horizon"] == 1
    assert plan["best_of_n_width"] == 1


def test_c2_carries_the_channel_definition_into_the_plan() -> None:
    panel = _plan("c2_multimodal_channels")["evaluation_panel"]

    assert panel["channels"]["C"] == []
    assert set(panel["channels"]["D"]) | set(panel["channels"]["E"]) == set(
        panel["channels"]["G"]
    )
    assert panel["primary_contrast"] == "G - C"


def test_c2_v2_satisfies_the_executable_contribution_contract() -> None:
    plan = load_campaign_plan(
        PLANS / "c2_multimodal_channels.candidate.json", require_frozen=False
    )

    assert _contribution_protocol_violations(plan) == []


# --------------------------------------------------------------------------
# C3
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("job", "axis", "values"),
    [
        ("c3_memory_cap_sweep", "memory", [192, 512, 4096]),
        ("c3_tolerance_sweep", "tolerance", [1e-6, 1e-8, 1e-10]),
        ("c3_fill_sweep", "fill", [0, 1, 2, 4]),
    ],
)
def test_each_c3_axis_sweeps_its_declared_values(job: str, axis: str, values: list) -> None:
    """The levels have to reach the contracts, not just the evaluation panel.

    The complete 35-case population must reach every declared operating point;
    checking only panel metadata would let a contribution silently collapse to
    a hand-picked mechanism panel.
    """

    plan = _plan(job)
    panel = plan["evaluation_panel"]

    assert panel["sweep_axis"] == axis
    assert panel["sweep_values"] == values

    contracts = [row["workload"]["contract"] for row in plan["workloads"]]
    if axis == "memory":
        observed = {c["peak_memory_bytes"] // 1024**2 for c in contracts}
        assert observed == set(values)
        assert len(plan["workloads"]) == 35 * len(values)
    elif axis == "tolerance":
        observed = {c["target_tolerance"] for c in contracts}
        assert observed == set(values)
        assert len(plan["workloads"]) == 35 * len(values)
    else:
        levels = {
            row["fixed_action"]["action"]["configuration"]["preconditioner"]["ilu"][
                "fill_level"
            ]
            for row in plan["workloads"]
        }
        assert levels == set(values)
        # Fill is crossed with the tolerance grid and pinned at the largest cap,
        # so the fill effect is not read off a moving memory limit.
        assert len(plan["workloads"]) == 35 * 3 * len(values)
        assert {c["peak_memory_bytes"] // 1024**2 for c in contracts} == {4096}


def test_c3_memory_sweep_declares_the_complete_population_and_reprobe() -> None:
    panel = _plan("c3_memory_cap_sweep")["evaluation_panel"]

    assert panel["population_scope"] == "all_35_advisor_research_workloads"
    assert panel["population_workload_count"] == 35
    assert len(panel["historical_development_probe"]) == 7
    assert "256" in panel["excluded_levels"]
    assert panel["enforcement"] == "linux_cgroup_v2_kernel_enforced_peak_rss"


def test_the_fill_sweep_runs_no_model() -> None:
    plan = _plan("c3_fill_sweep")

    assert plan["rq1_arms"] == ["scripted_ilu_k"]
    assert plan["evaluation_panel"]["evidence_tier"] == "prespecified_diagnostic_model_free"


def test_c3_fill_preflight_rejects_a_noncanonical_native_action() -> None:
    plan = load_campaign_plan(
        PLANS / "c3_fill_sweep.candidate.json", require_frozen=False
    )
    item = plan.workloads[0]
    assert item.fixed_action is not None
    complete = item.fixed_action.action.configuration
    partial = {
        "solver": dict(complete["solver"]),
        "preconditioner": {
            "family": "ilu",
            "ilu": {
                name: value
                for name, value in complete["preconditioner"]["ilu"].items()
                if name in {"type", "fill_level", "reordering", "tri_solve"}
            },
        },
    }
    broken_action = item.fixed_action.action.model_copy(
        update={"configuration": partial}
    )
    broken_item = item.model_copy(
        update={
            "fixed_action": item.fixed_action.model_copy(
                update={"action": broken_action}
            )
        }
    )
    broken_plan = plan.model_copy(
        update={"workloads": [broken_item, *plan.workloads[1:]]}
    )

    assert "c3_fill_action_configuration_not_canonical" in (
        _contribution_protocol_violations(broken_plan)
    )


def test_c3_axes_are_never_pooled_with_each_other() -> None:
    for job in ("c3_memory_cap_sweep", "c3_tolerance_sweep", "c3_fill_sweep"):
        rule = _plan(job)["evaluation_panel"]["result_pooling_rule"]
        assert rule == "never_pool_sweep_axes_with_each_other"


# --------------------------------------------------------------------------
# C4
# --------------------------------------------------------------------------


def test_c4_runs_the_whole_population_with_its_control() -> None:
    plan = _plan("c4_retrieval_channels")

    assert len(plan["workloads"]) == 35
    assert plan["rq1_arms"] == [
        "no_rag",
        "knowledge",
        "knowledge_experience",
        "static_text",
        "knowledge_static_experience_control",
    ]


def test_c4_is_blocked_until_the_experience_bank_exists() -> None:
    """The bank is produced by an upstream run; claiming otherwise would be false."""

    panel = _plan("c4_retrieval_channels")["evaluation_panel"]

    assert panel["execution_readiness"] == "blocked_until_experience_bank_is_bound"


def test_c4_carries_the_family_level_exclusion_into_the_plan() -> None:
    panel = _plan("c4_retrieval_channels")["evaluation_panel"]

    assert panel["experience_bank"]["exclusion_granularity"] == "family_id"
    assert panel["control_contrast"] == "knowledge - static_text"
    assert panel["experience_content_contrast"] == (
        "knowledge_experience - knowledge_static_experience_control"
    )
