"""The advisor's population, converted, must keep what the analysis depends on.

Two fields decide whether every confidence interval in the paper is the right
width. ``base_problem_id`` is the resampling unit and ``family_id`` the
provenance group, and Section 3.9 resamples groups before workloads. Section 3.2
additionally forbids a provenance group from straddling partitions, because a
controller evaluated on a relative of a matrix used to build its policy is not
being evaluated out of sample.

The population also replaces one whose failure was measured: 628 synthetic
workloads with a median dimension of 40, of which only 4.4% could separate any
two arms. These tests pin the properties that make the replacement worth making.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from agentic_solver.benchmark.cases import materialize_case
from agentic_solver.formal_protocol.advisor_population import (
    advisor_family_sha256,
    advisor_population_violations,
)
from agentic_solver.formal_protocol.aggregate import _population_maps
from agentic_solver.formal_protocol.manifest import canonical_sha256
from scripts.build_advisor_base_plan import _case_spec
from scripts.build_advisor_rq_plans import _advisor_rhs_batch_seeds

ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT / "study/four_contributions_v3/population/research_v1.population.candidate.json"
DEVELOPMENT = (
    ROOT / "study/four_contributions_v3/population/development_v1.population.candidate.json"
)
SELECTION_SUMMARY = (
    ROOT / "study/four_contributions_v3/population/selection-probe-summary-v1.csv"
)
SELECTION_PROTOCOL = (
    ROOT / "study/four_contributions_v3/population/selection-protocol-v1.json"
)
FAMILY_SENSITIVITY = (
    ROOT
    / "study/four_contributions_v3/population/family-grouping-sensitivity-v1.json"
)


@pytest.fixture(scope="module")
def research() -> dict:
    return json.loads(RESEARCH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def development() -> dict:
    return json.loads(DEVELOPMENT.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------
# What the population is
# --------------------------------------------------------------------------


def test_the_research_split_is_the_thirty_five_probed_workloads(research: dict) -> None:
    assert research["case_count"] == 35
    assert research["split_counts"] == {"main": 35}
    assert research["generator_counts"] == {"matrix_market": 29, "mfem_assembly": 6}


def test_advisor_population_is_directly_consumable_by_aggregation(
    tmp_path: Path,
    research: dict,
) -> None:
    path = tmp_path / "advisor_population.json"
    path.write_text(json.dumps(research), encoding="utf-8")

    blocks, matrices, splits, loaded = _population_maps(
        path,
        require_frozen=False,
    )

    expected_families = {
        advisor_family_sha256(row) for row in research["rows"]
    }
    assert loaded["candidate_sha256"] == research["candidate_sha256"]
    assert set(blocks) == set(matrices) == set(splits) == expected_families
    assert blocks == matrices
    assert set(splits.values()) == {"formal_evaluation"}


def test_every_workload_is_its_own_base_problem(research: dict) -> None:
    """Nothing is duplicated across contracts, so counting is unambiguous."""

    ids = [row["base_problem_id"] for row in research["rows"]]

    assert len(set(ids)) == len(ids) == 35


def test_the_resampling_frame_is_recorded_and_smaller_than_before(research: dict) -> None:
    """32 provenance groups is a narrower frame than the 81 the old panel had.

    The trade is deliberate: effective sample size is what matters, and the old
    panel's was smaller than its count suggested. The number is pinned so the
    write-up cannot quietly claim a wider frame than it has.
    """

    assert research["family_group_count"] == 32
    assert research["base_problem_count"] == 35


# --------------------------------------------------------------------------
# What must never happen to it
# --------------------------------------------------------------------------


def test_no_provenance_group_straddles_a_split(research: dict, development: dict) -> None:
    assert research["split_leakage"] == []
    assert development["split_leakage"] == []


def test_research_and_development_share_no_provenance_group(
    research: dict, development: dict
) -> None:
    """Development cases feed the placebo bank and smoke tests, never results."""

    r = {row["family_id"] for row in research["rows"]}
    d = {row["family_id"] for row in development["rows"]}

    assert r & d == set()


def test_development_rows_are_marked_as_never_entering_results(development: dict) -> None:
    for row in development["rows"]:
        assert any("development_only" in note for note in row["provenance_notes"]), row["workload_id"]


# --------------------------------------------------------------------------
# The contracts the workloads declare
# --------------------------------------------------------------------------


def test_every_workload_declares_a_complete_budget(research: dict) -> None:
    for row in research["rows"]:
        c = row["declared_contract"]
        assert c["proposal_budget"] >= 1
        assert 1 <= c["execution_budget"] <= c["proposal_budget"], row["workload_id"]
        assert c["peak_memory_bytes"] >= 1
        assert 0.0 < c["relative_tolerance"] < 1.0


def test_the_suitesparse_rows_carry_provenance_and_a_licence(research: dict) -> None:
    rows = [r for r in research["rows"] if r["generator"] == "matrix_market"]

    assert len(rows) == 29
    for row in rows:
        assert row["source_uri"].startswith("https://sparse.tamu.edu/")
        assert row["license_id"] == "LicenseRef-SuiteSparse-Matrix-Specific-Terms"
        assert row["shape"][0] > 0 and row["nnz"] > 0, row["workload_id"]


def test_the_probed_window_holds(research: dict) -> None:
    """5e3 <= n <= 1e5 and nnz < 2e6 is what makes the memory cap reachable."""

    for row in research["rows"]:
        if row["generator"] != "matrix_market":
            continue
        n = row["shape"][0]
        assert 5_000 <= n <= 100_000, (row["workload_id"], n)
        assert row["nnz"] < 2_000_000, (row["workload_id"], row["nnz"])


def test_selection_summary_covers_exactly_the_research_suitesparse_cases(
    research: dict,
) -> None:
    with SELECTION_SUMMARY.open(newline="", encoding="utf-8") as stream:
        summary = list(csv.DictReader(stream))
    expected = {
        row["family_group"].removeprefix("suitesparse:")
        for row in research["rows"]
        if row["generator"] == "matrix_market"
    }

    assert len(summary) == 29
    assert {row["matrix_ref"] for row in summary} == expected
    assert all(row["record_status"] == "teacher_reported_selected_case_summary" for row in summary)

    protocol = json.loads(SELECTION_PROTOCOL.read_text(encoding="utf-8"))
    assert protocol["selected_suitesparse_case_count"] == 29
    assert protocol["original_raw_probe_distribution_status"] == (
        "not_present_in_received_repositories"
    )
    assert protocol["formal_host_reproduction"]["required_before_publication"]


def test_family_sensitivity_preserves_the_teacher_primary_grouping(
    research: dict,
) -> None:
    sensitivity = json.loads(FAMILY_SENSITIVITY.read_text(encoding="utf-8"))

    assert sensitivity["primary"]["group_count"] == research["family_group_count"] == 32
    assert sensitivity["primary"]["case_identity_changed"] is False
    assert sensitivity["sensitivity"]["group_count"] == 31
    assert sensitivity["sensitivity"]["overrides"] == [
        {
            "resampling_group_id": "SuiteSparse/Averous/epb-series",
            "workload_ids": ["ss-epb2", "ss-epb3"],
            "basis": (
                "SuiteSparse documents epb0 through epb3 as one submitted "
                "plate-fin heat-exchanger model series."
            ),
        }
    ]


def test_mfem_rows_are_all_unprepared_or_all_verified(research: dict) -> None:
    rows = [r for r in research["rows"] if r["generator"] == "mfem_assembly"]

    assert len(rows) == 6
    blocker_states = {
        "mfem_assembly_not_built" in row["freeze_blockers"] for row in rows
    }
    assert len(blocker_states) == 1
    if blocker_states == {True}:
        assert research["freeze_blockers"] == ["mfem_assembly_not_built"]
    else:
        assert research["freeze_blockers"] == []
        for row in rows:
            assert row["shape"][0] == row["shape"][1]
            assert row["nnz"] > 0
            assert len(row["prepared_input"]["matrix_sha256"]) == 64


def test_frozen_population_rejects_mfem_without_bound_file_hashes(
    research: dict,
) -> None:
    payload = json.loads(json.dumps(research))
    source_hash = payload.pop("candidate_sha256")
    payload.update(
        {
            "status": "frozen",
            "source_candidate_sha256": source_hash,
            "freeze_blockers": [],
        }
    )
    for row in payload["rows"]:
        row["freeze_blockers"] = []
        if row["generator"] == "mfem_assembly":
            row.pop("prepared_input", None)
    payload["artifact_sha256"] = canonical_sha256(payload)

    violations = advisor_population_violations(
        payload, allowed_statuses={"frozen"}
    )

    assert any("advisor_frozen_mfem_hashes_missing" in value for value in violations)


def test_development_generators_are_the_exact_advisor_variants(
    development: dict,
) -> None:
    expected = {
        "scaledspd": "advisor_scaledspd",
        "saddlepoint2d": "advisor_saddlepoint2d",
        "shiftedlap2d": "advisor_shiftedlap2d",
        "advdiff2d": "advisor_advdiff2d",
    }
    for row in development["rows"]:
        spec = _case_spec(row, {}, "unused")
        assert spec.generator == expected[row["generator"]]
        assert spec.params["rhs_protocol"] == "seeded_gaussian"
        assert spec.params["rhs_seed"] == 7


def test_small_advisor_development_cases_keep_teacher_dimensions_and_rhs(
    development: dict,
) -> None:
    rows = {row["workload_id"]: row for row in development["rows"]}
    scaled = materialize_case(_case_spec(rows["dev-scaledspd-4"], {}, "unused"))
    saddle = materialize_case(_case_spec(rows["dev-saddlepoint-4"], {}, "unused"))

    assert scaled.A.shape == (16, 16)
    assert saddle.A.shape == (20, 20)
    # Seeded Gaussian, not the generator's placeholder all-ones vector.
    assert len(set(float(value) for value in scaled.b)) > 1
    assert len(set(float(value) for value in saddle.b)) > 1


def test_multi_rhs_ladder_keeps_the_s_anchor_without_repeating_seed_seven(
    development: dict,
) -> None:
    row = development["rows"][0]
    source = type("Workload", (), {"case_specs": [_case_spec(row, {}, "unused")]})()

    ladders = [_advisor_rhs_batch_seeds(source, count) for count in (2, 8, 32)]

    assert ladders[0] == [0, 1]
    assert ladders[1] == [0, 1, 2, 3, 4, 5, 6, 8]
    assert all(len(seeds) == len(set(seeds)) for seeds in ladders)
    assert all(seeds[0] == 0 and 7 not in seeds for seeds in ladders)
    assert ladders[0] == ladders[1][:2]
    assert ladders[1] == ladders[2][:8]
