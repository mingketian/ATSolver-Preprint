"""Every unsuccessful workload must carry an evidence-bounded attribution.

Appendix D.6 requires each unsuccessful workload to be assigned one of three
evidence classes, and Section 4.4 reports their composition. Without the
cross-arm witness lookup the ledger can only say *where* a run stopped, never
whether the contract was reachable at all -- which is the single distinction a
reviewer needs to separate "the method is weak" from "the problem is hard".
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from agentic_solver.formal_protocol.aggregate import (
    _matched_verifier_accepted_witness,
)
from agentic_solver.formal_protocol.failure_taxonomy import (
    UNSUCCESSFUL_FAILURE_CLASSES,
    workload_failure_class,
)


def _classify(**overrides) -> str:
    payload = {
        "satisfied": False,
        "applicable": True,
        "infrastructure_failure": False,
        "certified_infeasible": False,
        "matched_witness_available": False,
    }
    payload.update(overrides)
    return workload_failure_class(**payload)


def test_the_registered_classes_are_exactly_the_four_reported_buckets() -> None:
    assert UNSUCCESSFUL_FAILURE_CLASSES == (
        "MATHEMATICAL_OR_CONTRACT_INFEASIBLE",
        "ACTION_SPACE_FEASIBILITY_UNPROVEN",
        "CONFIRMED_MODEL_SEARCH_FAILURE",
        "INFRASTRUCTURE_INCIDENT",
    )
    # Identical to failure_attribution_ledger.failure_class in
    # scripts/compare_final_core_systems.py, so the mechanism campaigns and the
    # seven-system panel report one taxonomy rather than two.


def test_satisfied_workload_has_nothing_to_attribute() -> None:
    assert _classify(satisfied=True) == "SATISFIED"
    # A witness elsewhere must not turn a success into a failure class.
    assert _classify(satisfied=True, matched_witness_available=True) == "SATISFIED"


def test_structurally_inapplicable_workload_has_nothing_to_attribute() -> None:
    """A prespecified exclusion is not a policy outcome."""

    assert _classify(applicable=False) == "NOT_APPLICABLE"
    assert _classify(applicable=False, matched_witness_available=True) == "NOT_APPLICABLE"


def test_matched_witness_makes_the_failure_a_confirmed_search_failure() -> None:
    assert _classify(matched_witness_available=True) == "CONFIRMED_MODEL_SEARCH_FAILURE"


def test_absent_witness_stays_unproven_rather_than_blamed() -> None:
    """Absence of a witness is not proof of infeasibility, and vice versa."""

    assert _classify(matched_witness_available=False) == "ACTION_SPACE_FEASIBILITY_UNPROVEN"


def test_trusted_certificate_outranks_a_witness() -> None:
    """A proven-infeasible contract cannot also be a search failure."""

    assert _classify(certified_infeasible=True) == "MATHEMATICAL_OR_CONTRACT_INFEASIBLE"
    assert (
        _classify(certified_infeasible=True, matched_witness_available=True)
        == "MATHEMATICAL_OR_CONTRACT_INFEASIBLE"
    )


def test_infrastructure_loss_is_never_relabelled_as_a_solver_failure() -> None:
    """D.6: incidents are reported separately, never attributed to the policy."""

    assert _classify(infrastructure_failure=True) == "INFRASTRUCTURE_INCIDENT"
    assert (
        _classify(infrastructure_failure=True, matched_witness_available=True)
        == "INFRASTRUCTURE_INCIDENT"
    )
    assert (
        _classify(infrastructure_failure=True, certified_infeasible=True)
        == "INFRASTRUCTURE_INCIDENT"
    )


@pytest.mark.parametrize(
    ("certified", "witness", "expected"),
    [
        (False, False, "ACTION_SPACE_FEASIBILITY_UNPROVEN"),
        (False, True, "CONFIRMED_MODEL_SEARCH_FAILURE"),
        (True, False, "MATHEMATICAL_OR_CONTRACT_INFEASIBLE"),
        (True, True, "MATHEMATICAL_OR_CONTRACT_INFEASIBLE"),
    ],
)
def test_class_is_total_over_the_evidence_combinations(
    certified: bool, witness: bool, expected: str
) -> None:
    assert (
        _classify(certified_infeasible=certified, matched_witness_available=witness)
        == expected
    )


# --------------------------------------------------------------------------
# Witness scope
# --------------------------------------------------------------------------


def _campaign(*arm_outcomes: tuple[str, list[bool | None]]) -> SimpleNamespace:
    """Build a campaign stub whose arms report the given satisfaction flags.

    ``None`` stands for a run that produced no result at all, which is how a
    crashed isolated worker reaches the aggregate.
    """

    return SimpleNamespace(
        arm_results={
            arm_id: [
                SimpleNamespace(
                    result=None
                    if satisfied is None
                    else SimpleNamespace(satisfied=satisfied)
                )
                for satisfied in flags
            ]
            for arm_id, flags in arm_outcomes
        }
    )


def test_no_arm_succeeding_leaves_no_witness() -> None:
    campaign = _campaign(("atsolver", [False, False]), ("one_shot", [False]))

    assert _matched_verifier_accepted_witness(campaign) is False


def test_any_arm_succeeding_provides_the_witness() -> None:
    """A cheaper arm's success still proves the contract is reachable."""

    campaign = _campaign(("atsolver", [False]), ("one_shot", [True]))

    assert _matched_verifier_accepted_witness(campaign) is True


def test_one_successful_repetition_is_enough() -> None:
    campaign = _campaign(("atsolver", [False, True, False]))

    assert _matched_verifier_accepted_witness(campaign) is True


def test_missing_run_records_do_not_count_as_witnesses() -> None:
    campaign = _campaign(("atsolver", [None, None]), ("one_shot", [None]))

    assert _matched_verifier_accepted_witness(campaign) is False


def test_witnesses_do_not_leak_between_campaigns() -> None:
    """Each campaign is one contract; a neighbour's success proves nothing here."""

    solved = _campaign(("atsolver", [True]))
    unsolved = _campaign(("atsolver", [False]))

    assert _matched_verifier_accepted_witness(solved) is True
    assert _matched_verifier_accepted_witness(unsolved) is False


def test_empty_campaign_has_no_witness() -> None:
    assert _matched_verifier_accepted_witness(SimpleNamespace(arm_results={})) is False
