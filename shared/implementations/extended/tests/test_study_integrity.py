"""Cross-checks over the whole study, of the kind a single file cannot make.

Each of these caught something real. Six plans were written to disk with arm
names the schema does not accept, so they generated cleanly and would have
failed at load time — after the freeze, in front of a running campaign. Others
guard the seams where a design and the plan built from it can drift apart while
both remain internally valid.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from agentic_solver.formal_protocol.campaign_plan import load_campaign_plan
from agentic_solver.formal_protocol.final_study import PAPER_EXECUTION_ORDER

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "study/four_contributions_v3"
SPEC = STUDY / "STUDY_SPEC.json"


@pytest.fixture(scope="module")
def spec() -> dict:
    return json.loads(SPEC.read_text(encoding="utf-8"))


def _design(name: str) -> dict:
    return json.loads((STUDY / "designs" / name).read_text(encoding="utf-8"))


def _plan_json(name: str) -> dict:
    return json.loads((STUDY / "plans" / f"{name}.candidate.json").read_text(encoding="utf-8"))


# --------------------------------------------------------------------------
# Every plan must actually load
# --------------------------------------------------------------------------


def test_every_declared_plan_loads_and_validates(spec: dict) -> None:
    """Writing a plan is not the same as being able to read one back.

    Arm identifiers are a closed set. A plan naming an unregistered arm is
    written without complaint and rejected on load, which is the worst possible
    time to find out.
    """

    failures = []
    for job in spec["jobs"]:
        path = job.get("candidate_plan")
        if not path:
            continue
        try:
            load_campaign_plan(ROOT / path, require_frozen=False)
        except Exception as exc:  # noqa: BLE001 - any failure is the finding
            failures.append(f"{job['job_id']}: {type(exc).__name__}")

    assert failures == []


def test_every_referenced_file_exists(spec: dict) -> None:
    missing = [
        f"{job['job_id']}:{key}"
        for job in spec["jobs"]
        for key in ("candidate_plan", "population_manifest")
        if job.get(key) and not (ROOT / job[key]).is_file()
    ]

    assert missing == []


# --------------------------------------------------------------------------
# The spec must be internally coherent
# --------------------------------------------------------------------------


def test_every_claim_bearing_job_has_complete_paper_artifacts(spec: dict) -> None:
    source = (ROOT / "src/agentic_solver/cli/run_final_research_study.py").read_text()
    tree = ast.parse(source)
    registry = next(
        ast.literal_eval(node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "expected_artifacts"
            for target in node.targets
        )
    )

    claims = {j["job_id"] for j in spec["jobs"] if j["required_for_primary_claim"]}

    assert claims == set(registry)
    assert all(str(row["table"]).startswith("primary_") for row in registry.values())
    assert all(row["ledgers"] for row in registry.values())
    assert all(row["figure"] for row in registry.values())


def test_dependencies_name_jobs_that_exist(spec: dict) -> None:
    ids = {j["job_id"] for j in spec["jobs"]}
    dangling = [
        f"{j['job_id']} -> {d}"
        for j in spec["jobs"]
        for d in (j.get("dependencies") or [])
        if d not in ids
    ]

    assert dangling == []


def test_the_execution_order_covers_exactly_the_jobs(spec: dict) -> None:
    ids = {j["job_id"] for j in spec["jobs"]}

    assert ids == set(PAPER_EXECUTION_ORDER)


def test_a_job_without_a_plan_says_why(spec: dict) -> None:
    silent = [
        j["job_id"]
        for j in spec["jobs"]
        if not j.get("candidate_plan") and not j.get("frozen_plan") and not j.get("blocked_reason")
    ]

    assert silent == []


def test_the_study_plans_bind_one_protocol_snapshot(spec: dict) -> None:
    """Plans from different snapshots cannot be compared to each other."""

    hashes = {
        load_campaign_plan(ROOT / j["candidate_plan"], require_frozen=False).protocol_sha256
        for j in spec["jobs"]
        if (j.get("candidate_plan") or "").startswith("study/")
    }

    assert len(hashes) == 1, hashes


def test_every_active_plan_exposes_the_complete_teacher_native_action_surface(
    spec: dict,
) -> None:
    """The teacher runner offers both HYPRE and serial SuperLU.

    Inheriting the historical HYPRE-only template makes C3's direct/iterative
    resource transition impossible even when the plan metadata still mentions
    a SuperLU receipt.  Pin the executable contract, not the narrative field.
    """

    for job in spec["jobs"]:
        plan = load_campaign_plan(
            ROOT / job["candidate_plan"], require_frozen=False
        )
        assert plan.provider.provider == "openai"
        assert plan.provider.model_id == "gpt-5.6-terra"
        for workload_plan in plan.workloads:
            contract = workload_plan.workload.contract
            assert contract.execution_platform == "autopcg_native_v1"
            assert contract.available_backends == [
                "hypre_native_session",
                "superlu_serial_session",
            ]
            assert "direct" in contract.admissible_solvers
            assert contract.allow_direct is True
            assert contract.capability_record.available_components == [
                "hypre_native_session",
                "superlu_serial_session",
            ]


def test_authoritative_architecture_docs_describe_the_active_lineage() -> None:
    architecture = (ROOT / "docs/CODEBASE_ARCHITECTURE.md").read_text(
        encoding="utf-8"
    )
    methodology = (
        STUDY / "docs/02_METHODOLOGY_AND_ARCHITECTURE.md"
    ).read_text(encoding="utf-8")

    assert "MiniMax-M2.7 typed action" not in architecture
    assert "cd run_full_code_ATSolver" not in architecture
    assert "GPT-5.6 Terra" in architecture
    assert "35-case research population" in architecture
    assert "hypre_native_session" in architecture
    assert "superlu_serial_session" in architecture
    assert "atsolver-study-job-completion-v2" in methodology
    assert "74 allowlisted top-level fields" in methodology
    assert "50-field allowlist" in methodology


def test_research_plans_disclose_the_teacher_screened_population(spec: dict) -> None:
    """The 35 cases were outcome-stratified by the teacher's native probe.

    They can support prespecified controller contrasts after freeze, but they
    must never inherit the old 628-panel label ``confirmatory_outcome_blind``.
    """

    research_population = (
        "study/four_contributions_v3/population/"
        "research_v1.population.candidate.json"
    )
    plans = [
        load_campaign_plan(ROOT / job["candidate_plan"], require_frozen=False)
        for job in spec["jobs"]
        if job.get("population_manifest") == research_population
    ]

    assert plans
    for plan in plans:
        panel = plan.evaluation_panel
        assert panel["benchmark_evidence_tier"] == (
            "teacher_screened_primary_population"
        )
        assert panel["source_population_evidence_tier"] == (
            "teacher_development_at_selection_time"
        )
        assert panel["intended_execution_evidence_tier"] == (
            "formal_evaluation_after_review_and_freeze"
        )
        assert "outcome_stratified" in panel["population_selection_mode"]


# --------------------------------------------------------------------------
# A design and the plan built from it must not drift
# --------------------------------------------------------------------------


def test_c2_plan_matches_its_design() -> None:
    design, plan = _design("c2_multimodal_design.candidate.json"), _plan_json(
        "c2_multimodal_channels"
    )

    assert [f"channel_{c['id']}" for c in design["channels"]] == plan["rq1_arms"]
    assert design["budgets"]["proposal_budget"] == plan["horizon"]
    assert design["primary_contrast"] == plan["evaluation_panel"]["primary_contrast"]
    assert design["population_workload_count"] == len(plan["workloads"])
    assert plan["evaluation_panel"]["population_scope"] == (
        "all_35_advisor_research_workloads"
    )


@pytest.mark.parametrize(
    ("job", "key"),
    [
        ("c3_memory_cap_sweep", "memory_levels_mib"),
        ("c3_tolerance_sweep", "tolerances"),
        ("c3_fill_sweep", "fill_levels"),
    ],
)
def test_each_c3_plan_sweeps_the_values_its_design_declares(job: str, key: str) -> None:
    """The design's levels must appear in the workloads, not only in the panel."""

    design, plan = _design("c3_resource_sweep.candidate.json"), _plan_json(job)
    cases = int(design["population_workload_count"])

    assert design[key] == plan["evaluation_panel"]["sweep_values"]
    expected = cases * len(design[key])
    if key == "fill_levels":
        expected *= len(design["tolerances"])
    assert len(plan["workloads"]) == expected, (
        "a sweep that leaves the workload count at the case count was declared "
        "and never materialized"
    )


def test_c4_plan_matches_its_design() -> None:
    design, plan = _design("c4_retrieval_design.candidate.json"), _plan_json(
        "c4_retrieval_channels"
    )

    assert [a["name"] for a in design["arms"]] == plan["rq1_arms"]
    assert design["control_contrast"] == plan["evaluation_panel"]["control_contrast"]


# --------------------------------------------------------------------------
# The inherited claims must have moved with the population
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "job",
    [
        "mechanism_rq1_matched_feedback",
        "mechanism_rq2_fixed_parent",
        "mechanism_rq3_m_amortization",
    ],
)
def test_the_inherited_claims_run_on_the_advisor_population(job: str, spec: dict) -> None:
    """They selected by contract shape, a rule that silently matches nothing here.

    The count to check is base problems, not workloads. RQ3-M widens each base
    problem into one workload per batch size, so asserting 35 workloads there
    asserts that the widening did not happen — which is exactly the state this
    test was written over and failed to catch.
    """

    entry = next(j for j in spec["jobs"] if j["job_id"] == job)
    plan = _plan_json(job)

    assert entry["candidate_plan"].startswith("study/four_contributions_v3/plans/")
    base_problems = {
        case["case_id"]
        for item in plan["workloads"]
        for case in item["workload"]["case_specs"]
    }
    assert len(base_problems) == 35


def test_migrated_advisor_plans_do_not_retain_legacy_population_identity() -> None:
    """Method provenance is retained without mislabelling the executing panel."""

    legacy_keys = {
        "benchmark_dataset_path",
        "benchmark_dataset_sha256",
        "canonical_contract_workload_ids",
        "canonical_descriptor_count",
        "source_label_count",
    }
    for job in (
        "mechanism_rq1_matched_feedback",
        "mechanism_rq2_fixed_parent",
        "mechanism_rq3_m_amortization",
        "mechanism_rq3_q_lifecycle",
        "mechanism_rq3_q_policy_transition",
        "sensitivity_rq1_budget_2",
        "sensitivity_rq1_budget_6",
    ):
        plan = _plan_json(job)
        panel = plan["evaluation_panel"]
        assert legacy_keys.isdisjoint(panel)
        assert panel["implementation_sha256"] == plan["protocol_sha256"]
        assert panel["benchmark_id"] == "advisor-research-v1-35"


def test_rq3_m_actually_carries_a_batch_to_amortize_over() -> None:
    """A setup-amortization claim needs more than one right-hand side.

    The migration declared the batch ladder in the evaluation panel and left the
    workloads at the population's single declared RHS, so the plan claimed a
    sweep it did not contain. Nothing downstream objected: the panel field is
    free-form metadata, and the preflight design guard for this claim is reached
    through the comparison_protocol dispatch, which the migration had renamed.
    """

    plan = _plan_json("mechanism_rq3_m_amortization")
    # Two rather than the advisor's one: the schema ties RQ3_M to regime M and a
    # batch of one is regime S, which is what the single-RHS suites measure.
    ladder = [2, 8, 32]

    assert plan["evaluation_panel"]["rhs_count_grid"] == ladder
    assert plan["evaluation_panel"]["comparison_protocol"] == (
        "rq3_m_native_amortization_v4"
    ), "renaming the protocol switches this claim's design guard off"

    by_count: dict[int, int] = {}
    for item in plan["workloads"]:
        contract = item["workload"]["contract"]
        assert contract["regime"] == "M"
        assert len(item["workload"]["rhs_seeds"]) == contract["rhs_count"]
        weights = contract["coverage_weights"]
        # None is the uniform weighting; a list has to span the batch.
        assert weights is None or len(weights) == contract["rhs_count"]
        assert item["fixed_action"]["lifecycle"]["rhs_per_setup"] == contract["rhs_count"]
        by_count[contract["rhs_count"]] = by_count.get(contract["rhs_count"], 0) + 1

    assert sorted(by_count) == ladder
    assert set(by_count.values()) == {35}


def test_derived_contract_ids_change_when_contract_conditions_change() -> None:
    """A cap, tolerance or RHS-count intervention is part of contract identity."""

    for job in (
        "mechanism_rq3_m_amortization",
        "c3_memory_cap_sweep",
        "c3_tolerance_sweep",
        "c3_fill_sweep",
    ):
        plan = _plan_json(job)
        signatures_by_id: dict[str, set[tuple]] = {}
        for item in plan["workloads"]:
            contract = item["workload"]["contract"]
            signature = (
                contract["regime"],
                contract["rhs_count"],
                contract["peak_memory_bytes"],
                contract["target_tolerance"],
            )
            signatures_by_id.setdefault(contract["contract_id"], set()).add(signature)
        assert all(len(signatures) == 1 for signatures in signatures_by_id.values())


def test_repair_slack_upper_point_reaches_the_runtime_contract() -> None:
    plan = json.loads(
        (STUDY / "plans/sensitivity/repair_slack_6.candidate.json").read_text(
            encoding="utf-8"
        )
    )

    assert plan["horizon"] == 6
    assert {
        (
            item["workload"]["contract"]["proposal_budget"],
            item["workload"]["contract"]["trusted_execution_budget"],
        )
        for item in plan["workloads"]
    } == {(6, 6)}


def test_q_migration_keeps_the_protocol_names_that_activate_preflight() -> None:
    assert _plan_json("mechanism_rq3_q_lifecycle")["evaluation_panel"][
        "comparison_protocol"
    ] == "rq3_q_native_lifecycle_v3"
    assert _plan_json("mechanism_rq3_q_policy_transition")["evaluation_panel"][
        "comparison_protocol"
    ] == "rq3_q_policy_transition_v2"


# --------------------------------------------------------------------------
# Adding an arm has two halves
# --------------------------------------------------------------------------


def test_every_registered_arm_declares_a_controller() -> None:
    """Naming an arm is not enough; the runtime needs to know how to run it.

    A plan naming an arm with no controller mapping builds, loads, and then
    raises KeyError inside freeze preparation, which is where this was found.
    """

    import typing

    from agentic_solver.formal_protocol.protocol_artifacts import _RQ1_CONTROLLER
    from agentic_solver.formal_protocol.schemas import RQ1ArmId

    arms = set(typing.get_args(RQ1ArmId))

    assert arms - set(_RQ1_CONTROLLER) == set()


def test_rq3m_keeps_the_policies_its_contrast_names() -> None:
    """Its comparators live in active_agent_arms, not rq1_arms.

    A migration that blanked that field left primary_contrast naming a rule that
    was no longer in the plan: ATSolver would have had nothing to be compared
    against, and the job would still have looked well-formed.
    """

    panel = _plan_json("mechanism_rq3_m_amortization")["evaluation_panel"]
    arms = set(panel["active_agent_arms"].get("RQ3_M", []))

    assert "atsolver" in arms
    assert "frozen_expert_break_even" in arms, "the primary contrast names this rule"
    assert {"package_default", "supervised_ranker", "model_based_search"} <= arms


def test_every_named_contrast_has_both_of_its_sides() -> None:
    """A contrast naming an arm the plan does not carry cannot be computed."""

    import re

    problems = []
    for job in (
        "mechanism_rq1_matched_feedback",
        "c2_multimodal_channels",
        "c4_retrieval_channels",
    ):
        plan = _plan_json(job)
        panel = plan["evaluation_panel"]
        available = set(plan.get("rq1_arms") or []) | {
            a for v in (panel.get("active_agent_arms") or {}).values() for a in v
        }
        # channel contrasts are written "G - C"; arm contrasts as "a_vs_b"
        contrast = panel.get("primary_contrast", "")
        named = [t for t in re.split(r"\s*-\s*|_vs_", contrast) if t]
        for token in named:
            if token in {"G", "C", "D", "E"}:
                token = f"channel_{token}"
            if token and token not in available:
                problems.append(f"{job}: contrast names {token!r}, not in the plan")

    assert problems == []


# --------------------------------------------------------------------------
# A migration must not quietly lose experimental content
# --------------------------------------------------------------------------


SOURCE = ROOT / "configs/formal_protocol/final_native_study/mechanisms"


@pytest.mark.parametrize(
    ("source_name", "migrated"),
    [
        ("rq1_matched_feedback", "mechanism_rq1_matched_feedback"),
        ("rq2_fixed_parent_template", "mechanism_rq2_fixed_parent"),
        ("rq3_m_native_amortization", "mechanism_rq3_m_amortization"),
    ],
)
def test_the_migrated_plans_keep_every_arm_the_source_declared(
    source_name: str, migrated: str
) -> None:
    """Moving a claim to a new population changes the workloads, not the design."""

    def arms(plan: dict) -> set[str]:
        panel = plan["evaluation_panel"]
        return set(plan.get("rq1_arms") or []) | {
            a for v in (panel.get("active_agent_arms") or {}).values() for a in v
        } | set(panel.get("intervention_arms") or [])

    # RQ2's projections were renamed when they moved into the registered arm
    # vocabulary. Same four interventions, spelled the way the schema accepts.
    renamed = {
        "none": "no_outcome",
        "scalar": "scalar_feedback",
        "structured": "structured_feedback",
        "structured_free_parent": "structured_feedback",
    }

    source = json.loads((SOURCE / f"{source_name}.candidate.json").read_text())
    new = _plan_json(migrated)
    have = arms(new)
    lost = {a for a in arms(source) if a not in have and renamed.get(a) not in have}

    assert lost == set()


def test_rq2_still_defines_what_its_scalar_projection_shows() -> None:
    """Without the field list, "scalar feedback" names nothing in particular."""

    panel = _plan_json("mechanism_rq2_fixed_parent")["evaluation_panel"]

    assert panel["intervention_arms"] == ["none", "scalar", "structured", "placebo_structured"]
    assert set(panel["scalar_feedback_fields"]) == {
        "accepted",
        "true_relative_residual",
        "achieved_coverage",
        "runtime_sec",
        "peak_rss_bytes",
    }
    assert panel["feedback_bank_dependency"] == "standalone_rq2_feedback_bank_source"


def test_every_action_is_bounded_in_time() -> None:
    """The advisor probed at 30 s; an unbounded action makes the sweep unreadable."""

    for name in ("mechanism_rq1_matched_feedback", "c3_memory_cap_sweep"):
        for item in _plan_json(name)["workloads"]:
            assert item["workload"]["contract"]["per_action_timeout_sec"] == 30.0
