"""The three new contribution designs, and the controls that make them claims.

Each of C2, C3 and C4 has one property that separates a measurement from a
demonstration, and each is easy to lose in a later edit. C2 fails if the arms
differ in anything but pixels. C3 fails if the cap admits everything or nothing.
C4 fails without a control for prompt length. These tests hold those three
properties.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentic_solver.formal_protocol.manifest import canonical_sha256

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "study/four_contributions_v3/designs"


def _load(name: str) -> dict:
    return json.loads((BASE / name).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def c2() -> dict:
    return _load("c2_multimodal_design.candidate.json")


@pytest.fixture(scope="module")
def c3() -> dict:
    return _load("c3_resource_sweep.candidate.json")


@pytest.fixture(scope="module")
def c4() -> dict:
    return _load("c4_retrieval_design.candidate.json")


@pytest.mark.parametrize("fixture_name", ["c2", "c3", "c4"])
def test_contribution_design_candidate_hashes_verify(
    fixture_name: str, request: pytest.FixtureRequest
) -> None:
    payload = dict(request.getfixturevalue(fixture_name))
    observed = payload.pop("candidate_sha256")

    assert observed == canonical_sha256(payload)


# --------------------------------------------------------------------------
# C2 — only pixels may vary
# --------------------------------------------------------------------------


def test_c2_declares_the_only_thing_that_may_differ(c2: dict) -> None:
    invariant = c2["design_invariant"]

    assert "byte-identical" in invariant
    assert "only pixels vary" in invariant


def test_c2_reference_channel_sends_no_pixels(c2: dict) -> None:
    reference = next(c for c in c2["channels"] if c["id"] == "C")

    assert reference["panels"] == []
    assert reference["role"] == "reference"


def test_c2_channels_decompose_into_structure_and_magnitude(c2: dict) -> None:
    """D and E must partition G, or the ablation cannot attribute the effect."""

    panels = {c["id"]: set(c["panels"]) for c in c2["channels"]}

    assert panels["D"] | panels["E"] == panels["G"]
    assert panels["D"] & panels["E"] == set()


def test_c2_is_one_shot_so_the_channel_is_not_confounded_with_revision(c2: dict) -> None:
    assert c2["budgets"]["proposal_budget"] == 1
    assert c2["budgets"]["execution_budget"] == 1


def test_c2_declares_the_complete_research_population(c2: dict) -> None:
    assert c2["population_id"] == "advisor-research-v1"
    assert c2["population_workload_count"] == 35


def test_c2_charges_shared_rendering_and_arm_specific_image_tokens(c2: dict) -> None:
    accounting = c2["cost_accounting"]

    assert "all four arms are charged the same shared render wall time" in accounting
    assert "image input tokens are charged only where PNGs are attached" in accounting


def test_c2_disclaims_what_a_picture_cannot_show(c2: dict) -> None:
    disclaimer = c2["what_images_do_not_establish"]

    assert "certifies" in disclaimer and "fill-in" in disclaimer


# --------------------------------------------------------------------------
# C3 — the cap must separate routes, not admit or exclude everything
# --------------------------------------------------------------------------


def test_c3_defers_all_route_decisions_to_the_full_formal_host_reprobe(c3: dict) -> None:
    assert c3["population_scope"] == "all_35_advisor_research_workloads"
    assert c3["population_workload_count"] == 35
    assert "all 35 matrices" in c3["reprobe_rule"]
    assert len(c3["historical_development_probe"]) == 7


def test_c3_global_cap_grid_is_fixed_before_full_population_outcomes(c3: dict) -> None:
    assert c3["memory_levels_mib"] == [192, 512, 4096]
    assert "global cap grid is frozen before outcomes" in c3["level_selection_rule"]


def test_c3_excludes_the_cap_that_sampling_noise_would_decide(c3: dict) -> None:
    assert "256" in c3["excluded_levels"]
    assert "255" in c3["excluded_levels"]["256"]
    assert 256 not in c3["memory_levels_mib"]


def test_c3_requires_a_reprobe_before_any_claim(c3: dict) -> None:
    """The published levels came from a different host."""

    assert c3["reprobe_required_before_claim"] is True
    assert "cgroup" in c3["reprobe_rule"]


def test_c3_mechanism_outcome_is_adaptation_not_mere_feasibility(c3: dict) -> None:
    outcome = c3["mechanism_outcome"]

    assert "cheapest route is not adaptation" in outcome


def test_c3_enforcement_is_kernel_level(c3: dict) -> None:
    assert c3["enforcement"] == "linux_cgroup_v2_kernel_enforced_peak_rss"


# --------------------------------------------------------------------------
# C4 — retrieval must be separable from a longer prompt
# --------------------------------------------------------------------------


def test_c4_has_a_static_text_control(c4: dict) -> None:
    control = [a for a in c4["arms"] if a["role"] == "control"]

    assert len(control) == 1
    assert control[0]["name"] == "static_text"
    assert "longer" in control[0]["why"]


def test_c4_control_is_matched_in_length_and_register(c4: dict) -> None:
    rule = c4["static_text_matching_rule"]

    assert "exactly 4096 canonical ASCII JSON bytes" in rule
    assert "same technical register" in rule
    assert "no solver-selection guidance" in rule


def test_c4_experience_bank_excludes_relatives_not_just_the_matrix(c4: dict) -> None:
    """Excluding only the matrix would still leak through a sibling."""

    bank = c4["experience_bank"]

    assert bank["exclusion_granularity"] == "family_id"
    assert "sharing its family_id" in bank["exclusion_rule"]


def test_c4_names_the_contrast_the_control_supports(c4: dict) -> None:
    assert c4["control_contrast"] == "knowledge - static_text"
    assert c4["primary_contrast"] == "knowledge - no_rag"


def test_c4_is_a_primary_contribution_now(c4: dict) -> None:
    assert c4["claim_role"] == "primary_contribution"
    assert c4["prior_role"] == "secondary_extension"


def test_c4_endpoint_is_wasted_trials(c4: dict) -> None:
    assert c4["primary_endpoint"] == "unsuccessful trials before first acceptance"


def test_c4_experience_increment_has_a_separate_length_control(c4: dict) -> None:
    controls = {arm["name"]: arm for arm in c4["arms"]}

    assert "knowledge_static_experience_control" in controls
    assert c4["experience_content_contrast"] == (
        "knowledge_experience - knowledge_static_experience_control"
    )
    rule = c4["experience_static_matching_rule"]
    assert "exactly two additional cards" in rule
    assert "exact canonical ASCII JSON byte length" in rule
