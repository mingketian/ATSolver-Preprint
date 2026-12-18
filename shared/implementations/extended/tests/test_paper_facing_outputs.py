"""Appendix E requires a display per reported family, not only for RQ1-RQ3-M.

Three of the paper's reported families -- Q lifecycle transitions, matched
frozen retrieval, and evidence-bounded failure attribution -- previously reached
the artifact only as CSV rows, and provider accounting only as a figure. A
reviewer reading the appendix would have found a placeholder where a table was
promised. These tests pin the rendered displays and the panels that carry the
E.6 reading rules.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

from agentic_solver.formal_protocol.evidence_bundle import (  # noqa: E402
    _coverage_at_budget_figure,
    _representative_traces,
    _memory_figure,
    _q_time_indexed_acceptance_figure,
    _render_failure_class_table,
    _render_provider_accounting_table,
    _render_rq3q_sequence_table,
    _render_rq4_retrieval_table,
)


def _metric_row(**overrides) -> dict[str, object]:
    row = {
        "arm_id": "structured_free_parent",
        "regime": "S",
        "applicable": True,
        "satisfied": True,
        "workload_failure_class": "SATISFIED",
        "matched_verifier_accepted_witness": True,
        "declared_proposal_budget": 4,
        "best_achieved_coverage": 1.0,
        "peak_rss_fraction_of_budget": 0.5,
        "provider_call_count": 4,
        "provider_failure_count": 0,
        "input_tokens": 1000,
        "output_tokens": 200,
        "provider_latency_sec": 2.0,
        "provider_cost_usd": 0.01,
        "invalid_proposal_rate": 0.0,
        "retained_rss_bytes": 1024**3,
        "selected_action_sequence_length": 6,
        "setup_build_event_count": 1,
        "setup_reuse_event_count": 2,
        "setup_rebuild_event_count": 0,
        "warm_start_event_count": 3,
        "state_invalidation_count": 0,
        "time_indexed_acceptance": json.dumps([True, True, False]),
        "retrieved_experience_count": 2,
        "retrieval_mean_match_score": 0.8,
    }
    row.update(overrides)
    return row


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------


def test_failure_class_table_separates_search_failure_from_unproven() -> None:
    rows = [
        _metric_row(satisfied=False, workload_failure_class="CONFIRMED_MODEL_SEARCH_FAILURE"),
        _metric_row(satisfied=False, workload_failure_class="ACTION_SPACE_FEASIBILITY_UNPROVEN"),
        _metric_row(satisfied=False, workload_failure_class="MATHEMATICAL_OR_CONTRACT_INFEASIBLE"),
        _metric_row(satisfied=False, workload_failure_class="INFRASTRUCTURE_INCIDENT"),
        _metric_row(),
    ]

    table = _render_failure_class_table(rows)

    assert r"\label{tab:failure-evidence-classes}" in table
    # Five applicable rows, one in each class.
    assert r"structured\_free\_parent & 5 & 1 & 1 & 1 & 1 & 1 \\" in table
    assert "never relabelled" in table


def test_failure_class_table_excludes_structurally_inapplicable_rows() -> None:
    rows = [_metric_row(), _metric_row(applicable=False, workload_failure_class="NOT_APPLICABLE")]

    table = _render_failure_class_table(rows)

    assert r"structured\_free\_parent & 1 & 1 & 0 & 0 & 0 & 0 \\" in table


def test_rq3q_table_reports_lifecycle_events_not_only_satisfaction() -> None:
    table = _render_rq3q_sequence_table([_metric_row(regime="Q")])

    assert r"\label{tab:rq3q-sequence-transitions}" in table
    for header in ("Build", "Reuse", "Rebuild", "Warm start", "Invalid."):
        assert header in table


def test_rq3q_table_ignores_other_regimes() -> None:
    table = _render_rq3q_sequence_table([_metric_row(regime="S")])

    assert r"\midrule" in table
    assert "structured" not in table.split(r"\midrule")[1]


def test_rq4_table_pairs_satisfaction_with_retrieval_cost() -> None:
    rows = [
        _metric_row(arm_id="rq4_off", retrieved_experience_count=0),
        _metric_row(arm_id="rq4_compatible"),
    ]

    table = _render_rq4_retrieval_table(rows)

    assert r"\label{tab:rq4-compatible-retrieval}" in table
    assert "Retrieval off" in table
    assert "Compatible frozen RAG" in table
    # Satisfaction must not be reported without what retrieval cost.
    for header in ("Cards", "Match score", "Tokens", "Cost (USD)"):
        assert header in table


def test_provider_table_skips_arms_that_never_called_a_provider() -> None:
    rows = [
        _metric_row(arm_id="package_default", provider_call_count=0),
        _metric_row(arm_id="structured_free_parent"),
    ]

    table = _render_provider_accounting_table(rows)

    body = table.split(r"\midrule")[1]
    assert "package" not in body
    assert "structured" in body


# --------------------------------------------------------------------------
# Panels
# --------------------------------------------------------------------------


def test_coverage_panel_states_its_reading_rules(tmp_path) -> None:
    paths = _coverage_at_budget_figure(tmp_path, [_metric_row()])

    assert [p for p in paths if p.endswith(".pdf")]
    svg = next(p for p in paths if p.endswith(".svg"))
    text = open(svg, encoding="utf-8").read()
    assert "Denominator" in text
    assert "higher is better" in text


def test_memory_panel_renders_the_contract_limit(tmp_path) -> None:
    paths = _memory_figure(tmp_path, [_metric_row(), _metric_row(arm_id="one_shot")])

    svg = next(p for p in paths if p.endswith(".svg"))
    text = open(svg, encoding="utf-8").read()
    assert "contract limit" in text
    assert "violates the contract" in text


def test_q_acceptance_panel_pads_short_sequences_with_zero(tmp_path) -> None:
    """A sequence that stopped early must not silently shorten the curve."""

    rows = [
        _metric_row(regime="Q", time_indexed_acceptance=json.dumps([True, True, True])),
        _metric_row(regime="Q", time_indexed_acceptance=json.dumps([True])),
    ]

    paths = _q_time_indexed_acceptance_figure(tmp_path, rows)

    svg = next(p for p in paths if p.endswith(".svg"))
    assert "uncommitted and unreached positions counted as zero" in open(
        svg, encoding="utf-8"
    ).read()


# --------------------------------------------------------------------------
# Representative traces
# --------------------------------------------------------------------------


def _campaign_stub(*, campaign_id: str, workload_id: str, arm_id: str):
    proposal = SimpleNamespace(
        proposal_index=0,
        parse_status="parsed",
        legality_status="legal",
        legality_reason=None,
        duplicate=False,
        affordable=True,
        terminal_outcome="authorized",
        failure_category=None,
    )
    execution = SimpleNamespace(
        execution_index=0,
        source_proposal_index=0,
        accepted=False,
        true_relative_residual=1e-3,
        achieved_coverage=0.0,
        required_coverage=1.0,
        failure_label="true_residual_above_tolerance",
        failure_stage="accuracy_verification",
        failure_category="verification",
        iteration_count=42,
    )
    return SimpleNamespace(
        campaign_id=campaign_id,
        summaries=[SimpleNamespace(arm_id=arm_id, research_question="RQ1")],
        private_workloads=[
            SimpleNamespace(
                workload_id=workload_id,
                contract=SimpleNamespace(
                    regime="S", proposal_budget=4, trusted_execution_budget=4
                ),
            )
        ],
        arm_results={
            arm_id: [
                SimpleNamespace(
                    result=SimpleNamespace(
                        run=SimpleNamespace(
                            proposals=[proposal],
                            executions=[execution],
                            terminal_outcome="verification_failed",
                        )
                    )
                )
            ]
        },
    )


def test_traces_expose_the_public_decision_sequence_only() -> None:
    campaign = _campaign_stub(
        campaign_id="c1", workload_id="w1", arm_id="structured_free_parent"
    )
    metrics = [
        {
            "campaign_id": "c1",
            "arm_id": "structured_free_parent",
            "repetition": 0,
            "workload_failure_class": "CONFIRMED_MODEL_SEARCH_FAILURE",
        }
    ]

    traces = _representative_traces(campaign_list := [campaign], metrics, {"w1": "W-001"})

    assert len(traces) == 1
    trace = traces[0]
    assert trace["anonymous_workload"] == "W-001"
    assert trace["workload_failure_class"] == "CONFIRMED_MODEL_SEARCH_FAILURE"
    step = trace["steps"][0]
    assert step["legality_status"] == "legal"
    assert step["executions"][0]["failure_label"] == "true_residual_above_tolerance"
    # The private workload id must never leave the private ledger.
    assert "w1" not in json.dumps(traces)
    assert campaign_list  # the exporter must not consume its input


def test_traces_skip_satisfied_and_inapplicable_runs() -> None:
    campaign = _campaign_stub(campaign_id="c1", workload_id="w1", arm_id="one_shot")
    for failure_class in ("SATISFIED", "NOT_APPLICABLE", ""):
        metrics = [
            {
                "campaign_id": "c1",
                "arm_id": "one_shot",
                "repetition": 0,
                "workload_failure_class": failure_class,
            }
        ]
        assert _representative_traces([campaign], metrics, {"w1": "W-001"}) == []


def test_trace_selection_is_capped_and_outcome_independent() -> None:
    """Selection must be reproducible from aliases alone, never from results."""

    campaigns = [
        _campaign_stub(campaign_id=f"c{index}", workload_id=f"w{index}", arm_id="atsolver")
        for index in range(4)
    ]
    aliases = {f"w{index}": f"W-{index:03d}" for index in range(4)}
    metrics = [
        {
            "campaign_id": f"c{index}",
            "arm_id": "atsolver",
            "repetition": 0,
            "workload_failure_class": "ACTION_SPACE_FEASIBILITY_UNPROVEN",
        }
        for index in range(4)
    ]

    traces = _representative_traces(campaigns, metrics, aliases, per_class=2)

    assert [trace["anonymous_workload"] for trace in traces] == ["W-000", "W-001"]


def test_panels_are_skipped_when_their_family_did_not_run(tmp_path) -> None:
    assert _coverage_at_budget_figure(tmp_path, []) == []
    assert _memory_figure(tmp_path, [_metric_row(peak_rss_fraction_of_budget=None)]) == []
    assert _q_time_indexed_acceptance_figure(tmp_path, [_metric_row(regime="S")]) == []
