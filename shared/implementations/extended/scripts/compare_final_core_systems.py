#!/usr/bin/env python3
"""Compare separately aggregated final-core systems on identical S/M/Q units."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from agentic_solver.formal_protocol.analysis import holm_adjust, paired_comparison


CORE_SYSTEMS = (
    "fixed_default",
    "direct_one_shot",
    "direct_best_of_n",
    "expert_guided_one_shot",
    "expert_guided_best_of_n",
    "atsolver",
    "best_of_n_seeded_atsolver",
)
SENSITIVITY_SYSTEMS = (
    "atsolver_r2",
    "atsolver_r6",
    "expert_guided_best_of_n_n4",
    "expert_guided_best_of_n_n12",
    "best_of_n_seeded_atsolver_k4",
)
COMPARISON_SYSTEMS = CORE_SYSTEMS + (
    "independent_best_of_total_calls_ablation",
    *SENSITIVITY_SYSTEMS,
)
SYSTEM_LABELS = {
    "fixed_default": "Fixed default",
    "direct_one_shot": "Direct LLM (single)",
    "direct_best_of_n": "Direct LLM (Best-of-N)",
    "expert_guided_one_shot": "Expert-guided LLM (single)",
    "expert_guided_best_of_n": "Expert-guided LLM (Best-of-N)",
    "atsolver": "ATSolver",
    "best_of_n_seeded_atsolver": "Best-of-N + ATSolver",
    "independent_best_of_total_calls_ablation": "Best-of-total-calls",
    "atsolver_r2": "ATSolver (R=2)",
    "atsolver_r6": "ATSolver (R=6)",
    "expert_guided_best_of_n_n4": "Expert-guided Best-of-N (N=4)",
    "expert_guided_best_of_n_n12": "Expert-guided Best-of-N (N=12)",
    "best_of_n_seeded_atsolver_k4": "Best-of-N + ATSolver (K=4)",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--system",
        action="append",
        required=True,
        help="SYSTEM_ID=AGGREGATE_DIR; directory must contain private_run_metrics.csv",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--failure-penalty-sec", type=float, default=180.0)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260820)
    parser.add_argument(
        "--allow-system-subset",
        action="store_true",
        help="accept an explicit matched subset of the canonical systems",
    )
    parser.add_argument(
        "--oracle-registry",
        type=Path,
        help=(
            "optional frozen action-bank/certificate registry; matched accepted witnesses and "
            "deterministic inconsistency certificates are always derived from the seven systems"
        ),
    )
    args = parser.parse_args(argv)
    if args.failure_penalty_sec <= 0 or args.bootstrap_samples < 100:
        raise ValueError("failure penalty must be positive and bootstrap samples >= 100")

    paths = _parse_system_paths(args.system)
    unknown = sorted(set(paths) - set(COMPARISON_SYSTEMS))
    if unknown:
        raise ValueError(f"unknown core systems: {unknown}")
    missing_core = sorted(set(CORE_SYSTEMS) - set(paths))
    if args.allow_system_subset and len(paths) < 2:
        raise ValueError("system-subset comparison requires at least two systems")
    if args.allow_system_subset:
        missing_core = []
    if missing_core:
        raise ValueError(f"missing required core systems: {missing_core}")
    rows_by_system = {system: _read_rows(path) for system, path in paths.items()}
    units = _validate_matched_units(rows_by_system)
    summary_rows = _summary_rows(
        rows_by_system,
        failure_penalty_sec=args.failure_penalty_sec,
    )
    repetition_rows = _repetition_summary_rows(
        rows_by_system,
        failure_penalty_sec=args.failure_penalty_sec,
    )
    mean_std_rows = _mean_std_rows(repetition_rows)
    paired = _paired_system_comparisons(
        rows_by_system,
        failure_penalty_sec=args.failure_penalty_sec,
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
    )
    oracle_rows = _derive_evidence_registry(rows_by_system)
    if args.oracle_registry is not None:
        oracle_rows = _merge_oracle_registry(
            oracle_rows,
            _read_oracle_registry(args.oracle_registry),
        )
    failure_rows, failure_summary = _failure_attribution(rows_by_system, oracle_rows)
    payload = {
        "status": "complete" if not missing_core else "incomplete",
        "systems": list(rows_by_system),
        "analysis_scope": "system_subset" if args.allow_system_subset else "canonical_seven",
        "matched_unit_count": len(units),
        "matched_unit_definition": (
            "research_question, workload_id, provider_repetition_label, repetition"
        ),
        "result_pooling_rule": (
            "Raw campaign artifacts remain separate. This report joins only aggregate rows after "
            "exact matched-unit and regime checks."
        ),
        "failure_penalty_sec": args.failure_penalty_sec,
        "summary_rows": summary_rows,
        "repetition_summary_rows": repetition_rows,
        "mean_std_rows": mean_std_rows,
        "paired_comparisons": paired,
        "failure_attribution_status": "complete_evidence_bounded",
        "failure_attribution_scope": (
            "Matched accepted witnesses and deterministic inconsistency certificates are "
            "claim-bearing. Remaining rows are ACTION_SPACE_FEASIBILITY_UNPROVEN unless an "
            "optional frozen registry supplies stronger prespecified evidence."
        ),
        "failure_attribution_summary": failure_summary,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    figures = _write_core_figures(
        output_dir=args.output_dir,
        mean_std_rows=mean_std_rows,
    )
    payload["figures"] = figures
    _write_csv(args.output_dir / "final_core_summary.csv", summary_rows)
    _write_csv(args.output_dir / "final_core_repetition_summary.csv", repetition_rows)
    _write_csv(args.output_dir / "final_core_mean_std.csv", mean_std_rows)
    (args.output_dir / "final_core_comparison.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "final_core_main_tables.tex").write_text(
        _render_latex(summary_rows),
        encoding="utf-8",
    )
    (args.output_dir / "final_core_mean_std_tables.tex").write_text(
        _render_mean_std_latex(mean_std_rows),
        encoding="utf-8",
    )
    _write_csv(args.output_dir / "failure_evidence_registry.csv", oracle_rows)
    (args.output_dir / "failure_evidence_registry.json").write_text(
        json.dumps({"rows": oracle_rows}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_csv(args.output_dir / "failure_attribution_ledger.csv", failure_rows)
    _write_csv(args.output_dir / "failure_attribution_summary.csv", failure_summary)
    print(json.dumps({"status": "complete", "output_dir": str(args.output_dir)}))
    return 0


def _parse_system_paths(values: list[str]) -> dict[str, Path]:
    parsed: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"invalid --system value: {value}")
        system, raw_path = value.split("=", 1)
        if not system or system in parsed:
            raise ValueError(f"empty or duplicate system id: {system}")
        path = Path(raw_path).resolve()
        if not (path / "private_run_metrics.csv").is_file():
            raise ValueError(f"aggregate metrics missing for {system}: {path}")
        parsed[system] = path
    return parsed


def _read_rows(path: Path) -> list[dict[str, str]]:
    with (path / "private_run_metrics.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"empty aggregate metrics: {path}")
    return rows


def _read_oracle_registry(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".csv":
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
    else:
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows = payload.get("rows") if isinstance(payload, dict) else payload
    if not isinstance(rows, list) or not rows:
        raise ValueError("oracle registry must contain a nonempty rows list")
    allowed = {
        "F1_CERTIFIED_INFEASIBLE",
        "FEASIBLE_CERTIFIED",
        "F2_FROZEN_ACTION_BANK_LIMITATION",
        "ORACLE_UNKNOWN",
    }
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("oracle registry rows must be objects")
        if str(row.get("oracle_status") or "") not in allowed:
            raise ValueError(f"invalid oracle_status: {row.get('oracle_status')}")
        if not str(row.get("workload_id") or row.get("canonical_id") or ""):
            raise ValueError("oracle registry row lacks workload_id/canonical_id")
    return rows


def _derive_evidence_registry(
    rows_by_system: dict[str, list[dict[str, str]]],
) -> list[dict[str, Any]]:
    by_unit: dict[tuple[str, str, str, str], list[tuple[str, dict[str, str]]]] = {}
    for system, rows in rows_by_system.items():
        for row in rows:
            by_unit.setdefault(_unit(row), []).append((system, row))

    registry = []
    for unit, system_rows in sorted(by_unit.items()):
        _research_question, workload_id, provider_repetition_label, repetition = unit
        contract_ids = {str(row.get("contract_id") or "") for _, row in system_rows}
        if len(contract_ids) != 1:
            raise ValueError(f"contract mismatch while deriving evidence for {unit}")
        witness_systems = sorted(
            system for system, row in system_rows if _bool(row.get("satisfied"))
        )
        inconsistency_certificates = [
            system
            for system, row in system_rows
            if str(row.get("rhs_compatibility_status") or "") == "inconsistent"
            and _bool(row.get("correct_fail_closed"))
        ]
        if witness_systems and inconsistency_certificates:
            raise ValueError(
                "contradictory accepted witness and infeasibility certificate for "
                f"{workload_id}/{next(iter(contract_ids))}/{repetition}"
            )
        if witness_systems:
            status = "FEASIBLE_CERTIFIED"
            evidence = "matched_verifier_accepted_system_witness"
        elif inconsistency_certificates:
            status = "F1_CERTIFIED_INFEASIBLE"
            evidence = "deterministic_rhs_inconsistency_and_correct_fail_closed"
        else:
            status = "ORACLE_UNKNOWN"
            evidence = "no_mathematical_certificate_or_matched_accepted_witness"
        registry.append(
            {
                "research_question": unit[0],
                "workload_id": workload_id,
                "contract_id": next(iter(contract_ids)),
                "repetition": repetition,
                "provider_repetition_label": provider_repetition_label,
                "oracle_status": status,
                "accepted_witness_count": len(witness_systems),
                "accepted_witness_systems": ";".join(witness_systems),
                "certificate_systems": ";".join(sorted(inconsistency_certificates)),
                "evidence_basis": evidence,
            }
        )
    return registry


def _merge_oracle_registry(
    derived: list[dict[str, Any]],
    supplied: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    supplied_exact = {
        (str(row.get("workload_id") or row.get("canonical_id")), str(row.get("contract_id") or "")): row
        for row in supplied
    }
    supplied_by_workload: dict[str, list[dict[str, Any]]] = {}
    for row in supplied:
        supplied_by_workload.setdefault(
            str(row.get("workload_id") or row.get("canonical_id")), []
        ).append(row)
    merged = []
    for row in derived:
        workload_id = str(row["workload_id"])
        contract_id = str(row["contract_id"])
        extra = supplied_exact.get((workload_id, contract_id))
        if extra is None and len(supplied_by_workload.get(workload_id, [])) == 1:
            extra = supplied_by_workload[workload_id][0]
        if extra is None:
            merged.append(row)
            continue
        derived_status = str(row["oracle_status"])
        supplied_status = str(extra["oracle_status"])
        contradictions = {
            ("FEASIBLE_CERTIFIED", "F1_CERTIFIED_INFEASIBLE"),
            ("F1_CERTIFIED_INFEASIBLE", "FEASIBLE_CERTIFIED"),
        }
        if (derived_status, supplied_status) in contradictions:
            raise ValueError(
                f"supplied oracle contradicts runtime evidence: {workload_id}/{contract_id}"
            )
        if derived_status == "ORACLE_UNKNOWN":
            row = {
                **row,
                "oracle_status": supplied_status,
                "evidence_basis": str(extra.get("evidence_basis") or "supplied_frozen_registry"),
                "accepted_witness_count": max(
                    _int(row.get("accepted_witness_count")),
                    _int(extra.get("accepted_witness_count")),
                ),
            }
        merged.append(row)
    return merged


def _failure_attribution(
    rows_by_system: dict[str, list[dict[str, str]]],
    oracle_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_exact: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    by_workload: dict[str, list[dict[str, Any]]] = {}
    for row in oracle_rows:
        workload_id = str(row.get("workload_id") or row.get("canonical_id"))
        contract_id = str(row.get("contract_id") or "")
        repetition = str(row.get("repetition") or "")
        provider_repetition_label = str(row.get("provider_repetition_label") or "")
        key = (workload_id, contract_id, provider_repetition_label, repetition)
        if key in by_exact:
            raise ValueError(f"duplicate oracle registry key: {key}")
        by_exact[key] = row
        by_workload.setdefault(workload_id, []).append(row)

    ledger: list[dict[str, Any]] = []
    for system, run_rows in rows_by_system.items():
        for run in run_rows:
            workload_id = str(run.get("workload_id") or "")
            contract_id = str(run.get("contract_id") or "")
            repetition = str(run.get("repetition") or "")
            provider_repetition_label = str(
                run.get("provider_repetition_label") or ""
            )
            oracle = by_exact.get(
                (workload_id, contract_id, provider_repetition_label, repetition)
            )
            if oracle is None:
                oracle = by_exact.get((workload_id, contract_id, "", repetition))
            if oracle is None:
                oracle = by_exact.get((workload_id, contract_id, "", ""))
            if oracle is None and len(by_workload.get(workload_id, [])) == 1:
                oracle = by_workload[workload_id][0]
            if oracle is None:
                raise ValueError(
                    f"oracle registry missing exact contract: {workload_id}/{contract_id}"
                )
            status = str(oracle["oracle_status"])
            if _bool(run.get("satisfied")):
                failure_class = "SATISFIED"
            elif _bool(run.get("infrastructure_failure")):
                # A run that lost its own evidence proves nothing about the
                # policy. Without this branch it inherits the unit's oracle
                # status, so a worker crash on a unit some other system solved
                # would be recorded as a confirmed search failure -- exactly the
                # relabelling Appendix D.6 forbids.
                failure_class = "INFRASTRUCTURE_INCIDENT"
            elif status == "F1_CERTIFIED_INFEASIBLE":
                failure_class = "MATHEMATICAL_OR_CONTRACT_INFEASIBLE"
            elif status == "FEASIBLE_CERTIFIED":
                failure_class = "CONFIRMED_MODEL_SEARCH_FAILURE"
            else:
                failure_class = "ACTION_SPACE_FEASIBILITY_UNPROVEN"
            ledger.append(
                {
                    "system_id": system,
                    "regime": run.get("regime"),
                    "research_question": run.get("research_question"),
                    "workload_id": workload_id,
                    "contract_id": contract_id,
                    "repetition": run.get("repetition"),
                    "provider_repetition_label": run.get(
                        "provider_repetition_label"
                    ),
                    "satisfied": _bool(run.get("satisfied")),
                    "oracle_status": status,
                    "accepted_witness_count": _int(oracle.get("accepted_witness_count")),
                    "failure_class": failure_class,
                }
            )

    counts = Counter(
        (row["system_id"], row["regime"], row["failure_class"])
        for row in ledger
        if row["failure_class"] != "SATISFIED"
    )
    summary = [
        {
            "system_id": system,
            "system": SYSTEM_LABELS.get(system, system),
            "regime": regime,
            "failure_class": failure_class,
            "count": count,
        }
        for (system, regime, failure_class), count in sorted(counts.items())
    ]
    return ledger, summary


def _unit(row: dict[str, str]) -> tuple[str, str, str, str]:
    provider_repetition_label = str(row.get("provider_repetition_label") or "")
    if not provider_repetition_label:
        raise ValueError("aggregate row lacks provider_repetition_label")
    return (
        row["research_question"],
        row["workload_id"],
        provider_repetition_label,
        row["repetition"],
    )


def _validate_matched_units(
    rows_by_system: dict[str, list[dict[str, str]]],
) -> set[tuple[str, str, str, str]]:
    expected: set[tuple[str, str, str, str]] | None = None
    regime_by_unit: dict[tuple[str, str, str, str], str] = {}
    binding_by_unit: dict[tuple[str, str, str, str], tuple[str, ...]] = {}
    for system, rows in rows_by_system.items():
        units = {_unit(row) for row in rows}
        if len(units) != len(rows):
            duplicates = [unit for unit, count in Counter(_unit(row) for row in rows).items() if count > 1]
            raise ValueError(f"{system} has duplicate aggregate units: {duplicates[:5]}")
        if expected is None:
            expected = units
            regime_by_unit = {_unit(row): row["regime"] for row in rows}
            binding_by_unit = {_unit(row): _comparison_binding(row) for row in rows}
        elif units != expected:
            raise ValueError(
                f"matched unit mismatch for {system}: missing={sorted(expected - units)[:5]}, "
                f"extra={sorted(units - expected)[:5]}"
            )
        for row in rows:
            if regime_by_unit[_unit(row)] != row["regime"]:
                raise ValueError(f"regime mismatch for {system}/{_unit(row)}")
            if binding_by_unit[_unit(row)] != _comparison_binding(row):
                raise ValueError(f"contract/input binding mismatch for {system}/{_unit(row)}")
    return expected or set()


def _comparison_binding(row: dict[str, str]) -> tuple[str, ...]:
    return tuple(
        str(row.get(field) or "")
        for field in (
            "protocol_sha256",
            "contract_id",
            "target_tolerance",
            "coverage_threshold",
            "provenance_block_id",
            "matrix_group_id",
        )
    )


def _summary_rows(
    rows_by_system: dict[str, list[dict[str, str]]],
    *,
    failure_penalty_sec: float,
) -> list[dict[str, Any]]:
    output = []
    for regime in ("S", "M", "Q"):
        for system, all_rows in rows_by_system.items():
            rows = [row for row in all_rows if row["regime"] == regime]
            output.append(_summarize(system, regime, rows, failure_penalty_sec))
    return output


def _repetition_summary_rows(
    rows_by_system: dict[str, list[dict[str, str]]],
    *,
    failure_penalty_sec: float,
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    labels = sorted(
        {
            str(row.get("provider_repetition_label") or "")
            for rows in rows_by_system.values()
            for row in rows
        }
    )
    if not labels or "" in labels:
        raise ValueError("every aggregate row requires a provider repetition label")
    for label in labels:
        for regime in ("S", "M", "Q"):
            for system, all_rows in rows_by_system.items():
                rows = [
                    row
                    for row in all_rows
                    if row["regime"] == regime
                    and str(row["provider_repetition_label"]) == label
                ]
                if not rows:
                    continue
                summary = _summarize(system, regime, rows, failure_penalty_sec)
                output.append(
                    {"provider_repetition_label": label, **summary}
                )
    return output


_MEAN_STD_METRICS = (
    "run_count",
    "satisfaction_rate",
    "task_correct_rate",
    "mean_coverage",
    "invalid_proposal_rate",
    "top1_success_rate",
    "execution_recovery_trigger_count",
    "execution_recovery_success_count",
    "recovery_success_rate",
    "median_penalized_end_to_end_sec",
    "median_selected_numerical_sec",
    "median_search_numerical_sec",
    "median_setup_sec",
    "median_solve_sec",
    "proposal_count",
    "trusted_execution_count",
    "accepted_execution_count",
    "total_tokens",
    "provider_latency_sec",
    "provider_cost_usd",
    "peak_rss_bytes_max",
)


def _mean_std_rows(repetition_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in repetition_rows:
        grouped.setdefault((str(row["regime"]), str(row["system_id"])), []).append(row)
    output: list[dict[str, Any]] = []
    for (regime, system), rows in sorted(grouped.items()):
        record: dict[str, Any] = {
            "regime": regime,
            "system_id": system,
            "system": SYSTEM_LABELS.get(system, system),
            "provider_repetition_count": len(rows),
        }
        for metric in _MEAN_STD_METRICS:
            values = [
                float(row[metric])
                for row in rows
                if row.get(metric) is not None
            ]
            record[f"{metric}_mean"] = statistics.fmean(values) if values else None
            record[f"{metric}_std"] = statistics.stdev(values) if len(values) > 1 else None
            record[f"{metric}_observed_repetitions"] = len(values)
        output.append(record)
    return output


def _summarize(
    system: str,
    regime: str,
    rows: list[dict[str, str]],
    failure_penalty_sec: float,
) -> dict[str, Any]:
    satisfied = [_bool(row.get("satisfied")) for row in rows]
    task_correct = [_bool(row.get("task_correct")) for row in rows]
    invalid = [_float(row.get("invalid_proposal_rate"), 0.0) for row in rows]
    coverage = [_float(row.get("best_achieved_coverage"), 0.0) for row in rows]
    end_to_end = [
        _float(row.get("time_to_first_verified_solution_sec"), failure_penalty_sec)
        if ok
        else failure_penalty_sec
        for row, ok in zip(rows, satisfied, strict=True)
    ]
    return {
        "regime": regime,
        "system_id": system,
        "system": SYSTEM_LABELS.get(system, system),
        "run_count": len(rows),
        "satisfaction_rate": _mean_bool(satisfied),
        "task_correct_rate": _mean_bool(task_correct),
        "mean_coverage": _mean(coverage),
        "invalid_proposal_rate": _mean(invalid),
        "provider_failure_count": sum(_int(row.get("provider_failure_count")) for row in rows),
        "proposal_count": sum(_int(row.get("proposal_count")) for row in rows),
        "trusted_execution_count": sum(_int(row.get("trusted_execution_count")) for row in rows),
        "accepted_execution_count": sum(_int(row.get("accepted_execution_count")) for row in rows),
        "top1_success_rate": _mean_bool([_bool(row.get("top1_success")) for row in rows]),
        "execution_recovery_trigger_count": sum(
            _bool(row.get("execution_recovery_triggered")) for row in rows
        ),
        "execution_recovery_success_count": sum(
            _bool(row.get("execution_recovery_success")) for row in rows
        ),
        "recovery_success_rate": _mean_bool(
            [
                _bool(row.get("execution_recovery_success"))
                for row in rows
                if _bool(row.get("execution_recovery_triggered"))
            ]
        ),
        "median_penalized_end_to_end_sec": _median(end_to_end),
        "median_selected_numerical_sec": _median_field(
            rows, "best_verified_execution_time_sec", satisfied_only=True
        ),
        "median_search_numerical_sec": _median_field(
            rows, "charged_search_numerical_cost_sec", satisfied_only=False
        ),
        "median_setup_sec": _median_field(rows, "setup_time_sec", satisfied_only=False),
        "median_solve_sec": _median_field(rows, "solve_time_sec", satisfied_only=False),
        "total_tokens": sum(
            _int(row.get("input_tokens")) + _int(row.get("output_tokens")) for row in rows
        ),
        "provider_latency_sec": sum(_float(row.get("provider_latency_sec"), 0.0) for row in rows),
        "provider_cost_usd": sum(_float(row.get("provider_cost_usd"), 0.0) for row in rows),
        "peak_rss_bytes_max": max((_int(row.get("peak_rss_bytes")) for row in rows), default=0),
        "seed_contract_satisfaction_rate": _mean_bool(
            [_bool(row.get("seed_contract_satisfied")) for row in rows]
        )
        if any(_bool(row.get("seeded_search_protocol_present")) for row in rows)
        else None,
        "repair_rescue_count": sum(_bool(row.get("repair_rescue")) for row in rows)
        if any(_bool(row.get("seeded_search_protocol_present")) for row in rows)
        else None,
    }


def _paired_system_comparisons(
    rows_by_system: dict[str, list[dict[str, str]]],
    *,
    failure_penalty_sec: float,
    bootstrap_samples: int,
    seed: int,
) -> list[dict[str, Any]]:
    indexed = {
        system: {_unit(row): row for row in rows}
        for system, rows in rows_by_system.items()
    }
    contrasts = [
        ("direct_one_shot", "expert_guided_one_shot", "expert_prior_single"),
        ("direct_best_of_n", "expert_guided_best_of_n", "expert_prior_best_of_n"),
        ("expert_guided_best_of_n", "atsolver", "matched_horizon_search"),
        ("expert_guided_best_of_n", "best_of_n_seeded_atsolver", "resource_curve"),
        ("atsolver", "best_of_n_seeded_atsolver", "resource_curve"),
    ]
    if "independent_best_of_total_calls_ablation" in indexed:
        contrasts.append(
            (
                "independent_best_of_total_calls_ablation",
                "best_of_n_seeded_atsolver",
                "matched_total_calls",
            )
        )
    contrasts = [
        (left, right, role)
        for left, right, role in contrasts
        if left in indexed and right in indexed
    ]
    output = []
    for regime in ("S", "M", "Q"):
        for left, right, role in contrasts:
            units = [
                unit for unit, row in indexed[left].items() if row["regime"] == regime
            ]
            if not units:
                continue
            budget_pairs = {
                (
                    _budget_binding(indexed[left][unit]),
                    _budget_binding(indexed[right][unit]),
                )
                for unit in units
            }
            budget_matched = all(left_budget == right_budget for left_budget, right_budget in budget_pairs)
            if role == "matched_total_calls" and not budget_matched:
                raise ValueError(
                    f"matched-total-calls contrast has unequal declared budgets for {regime}: "
                    f"{sorted(budget_pairs)}"
                )
            clusters = {
                "::".join(unit): indexed[left][unit].get("provenance_block_id", unit[1])
                for unit in units
            }
            workload_by_unit = {
                "::".join(unit): f"{unit[0]}::{unit[1]}" for unit in units
            }
            provenance_by_workload = {
                f"{unit[0]}::{unit[1]}": str(
                    indexed[left][unit].get("provenance_block_id", unit[1])
                )
                for unit in units
            }
            for estimand, field, penalty, requires_success in (
                ("satisfaction", "satisfied", 0.0, False),
                (
                    "penalized_end_to_end_sec",
                    "time_to_first_verified_solution_sec",
                    failure_penalty_sec,
                    True,
                ),
                (
                    "selected_numerical_sec",
                    "best_verified_execution_time_sec",
                    failure_penalty_sec,
                    True,
                ),
            ):
                values_left = {}
                values_right = {}
                for unit in units:
                    key = "::".join(unit)
                    for system, destination in ((left, values_left), (right, values_right)):
                        row = indexed[system][unit]
                        if estimand == "satisfaction":
                            destination[key] = float(_bool(row.get(field)))
                        elif requires_success and not _bool(row.get("satisfied")):
                            destination[key] = None
                        else:
                            destination[key] = _optional_float(row.get(field))
                result = paired_comparison(
                    arm_a=left,
                    arm_b=right,
                    values_a=values_left,
                    values_b=values_right,
                    failure_penalty=penalty,
                    bootstrap_samples=bootstrap_samples,
                    seed=seed,
                    cluster_by_unit=clusters,
                    workload_by_unit=workload_by_unit,
                    provenance_by_workload=provenance_by_workload,
                )
                output.append(
                    {
                        **asdict(result),
                        "regime": regime,
                        "estimand": estimand,
                        "contrast_role": role,
                        "budget_matched": budget_matched,
                        "declared_budget_pairs": [
                            {
                                "left_proposals": left_budget[0],
                                "left_executions": left_budget[1],
                                "right_proposals": right_budget[0],
                                "right_executions": right_budget[1],
                            }
                            for left_budget, right_budget in sorted(budget_pairs)
                        ],
                    }
                )
    for regime in ("S", "M", "Q"):
        family = [row for row in output if row["regime"] == regime]
        raw = {
            _comparison_id(row): float(row["sign_test_pvalue"])
            for row in family
        }
        adjusted = holm_adjust(raw)
        for row in family:
            comparison_id = _comparison_id(row)
            row["comparison_id"] = comparison_id
            row["holm_adjusted_sign_pvalue"] = adjusted[comparison_id]
    return output


def _comparison_id(row: dict[str, Any]) -> str:
    return ":".join(
        str(row[field])
        for field in (
            "regime",
            "estimand",
            "arm_a",
            "arm_b",
            "contrast_role",
        )
    )


def _budget_binding(row: dict[str, str]) -> tuple[int, int]:
    proposal_budget = _int(row.get("declared_proposal_budget"))
    execution_budget = _int(row.get("declared_trusted_execution_budget"))
    if proposal_budget < 1 or execution_budget < 1:
        raise ValueError("paired comparison requires positive declared proposal/execution budgets")
    return proposal_budget, execution_budget


def _render_latex(rows: list[dict[str, Any]]) -> str:
    lines = [
        "% Generated by compare_final_core_systems.py; do not edit measured values manually.",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Final S/M/Q quality and search outcomes. Higher is better for Sat., Correct, and Cov.; lower is better for Invalid.}",
        "\\label{tab:final_core_quality}",
        "\\begin{tabular}{llrrrrr}",
        "\\toprule",
        "Regime & System & Sat. & Correct & Cov. & Invalid & Repair (succ./trig.) \\\\",
        "\\midrule",
    ]
    for row in rows:
        lines.append(
            f"{row['regime']} & {row['system']} & {_pct(row['satisfaction_rate'])} & "
            f"{_pct(row['task_correct_rate'])} & {_pct(row['mean_coverage'])} & "
            f"{_pct(row['invalid_proposal_rate'])} & {_repair(row)} \\\\"
        )
    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table*}",
            "",
            "\\begin{table*}[t]",
            "\\centering",
            "\\caption{Final S/M/Q cost decomposition. End-to-end uses the frozen failure penalty.}",
            "\\label{tab:final_core_cost}",
            "\\begin{tabular}{llrrrrrr}",
            "\\toprule",
            "Regime & System & Proposals & Executions & E2E (s) & Selected (s) & Tokens & Provider cost (USD) \\\\",
            "\\midrule",
        ]
    )
    for row in rows:
        lines.append(
            f"{row['regime']} & {row['system']} & {row['proposal_count']} & "
            f"{row['trusted_execution_count']} & {_fmt(row['median_penalized_end_to_end_sec'])} & "
            f"{_fmt(row['median_selected_numerical_sec'])} & {row['total_tokens']} & "
            f"{_fmt(row['provider_cost_usd'])} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])
    return "\n".join(lines)


def _render_mean_std_latex(rows: list[dict[str, Any]]) -> str:
    lines = [
        "% Generated by compare_final_core_systems.py; independent provider repetitions.",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Mean $\\pm$ sample standard deviation across independent provider repetitions.}",
        "\\label{tab:final_core_mean_std}",
        "\\begin{tabular}{llrrrr}",
        "\\toprule",
        "Regime & System & Sat. & Coverage & Invalid & E2E (s) \\\\",
        "\\midrule",
    ]
    for row in rows:
        lines.append(
            f"{row['regime']} & {row['system']} & "
            f"{_mean_std_pct(row, 'satisfaction_rate')} & "
            f"{_mean_std_pct(row, 'mean_coverage')} & "
            f"{_mean_std_pct(row, 'invalid_proposal_rate')} & "
            f"{_mean_std_value(row, 'median_penalized_end_to_end_sec')} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])
    return "\n".join(lines)


def _write_core_figures(
    *, output_dir: Path, mean_std_rows: list[dict[str, Any]]
) -> list[str]:
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    system_order = [system for system in CORE_SYSTEMS if any(
        row["system_id"] == system for row in mean_std_rows
    )]
    labels = [SYSTEM_LABELS[system] for system in system_order]
    colors = {
        "S": "#1F5A7A",
        "M": "#C4792A",
        "Q": "#2D7D62",
    }
    outputs: list[str] = []
    quality_metrics = (
        ("satisfaction_rate", "Contract satisfaction", True),
        ("task_correct_rate", "Task correctness", True),
        ("mean_coverage", "Coverage", True),
        ("invalid_proposal_rate", "Invalid proposal rate", True),
    )
    cost_metrics = (
        ("median_penalized_end_to_end_sec", "Penalized end-to-end time (s)", False),
        ("median_selected_numerical_sec", "Selected deployment time (s)", False),
        ("median_search_numerical_sec", "Trusted search numerical time (s)", False),
        ("provider_cost_usd", "Provider cost per repetition (USD)", False),
    )
    for filename, metrics in (
        ("core_quality_by_regime", quality_metrics),
        ("core_cost_by_regime", cost_metrics),
    ):
        fig, axes = plt.subplots(2, 2, figsize=(11.2, 6.8), constrained_layout=True)
        for axis, (metric, title, percent) in zip(axes.flat, metrics, strict=True):
            width = 0.24
            x = list(range(len(system_order)))
            for offset_index, regime in enumerate(("S", "M", "Q")):
                positions = [value + (offset_index - 1) * width for value in x]
                indexed = {
                    row["system_id"]: row
                    for row in mean_std_rows
                    if row["regime"] == regime
                }
                means = [
                    _plot_value(indexed.get(system), metric, percent=percent)
                    for system in system_order
                ]
                errors = [
                    _plot_std(indexed.get(system), metric, percent=percent)
                    for system in system_order
                ]
                axis.bar(
                    positions,
                    means,
                    width=width,
                    yerr=errors,
                    capsize=2.2,
                    color=colors[regime],
                    alpha=0.9,
                    label=regime,
                    linewidth=0,
                )
            axis.set_title(title, fontsize=10.5, fontweight="semibold")
            axis.set_xticks(x, labels, rotation=28, ha="right", fontsize=8)
            axis.grid(axis="y", alpha=0.22, linewidth=0.7)
            axis.spines[["top", "right"]].set_visible(False)
            if percent:
                axis.set_ylabel("Percent")
                axis.set_ylim(bottom=0.0)
            else:
                axis.set_ylim(bottom=0.0)
        handles, legend_labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, legend_labels, loc="upper center", ncol=3, frameon=False)
        for suffix, dpi in (("pdf", None), ("png", 240)):
            path = figure_dir / f"{filename}.{suffix}"
            fig.savefig(path, dpi=dpi, bbox_inches="tight")
            outputs.append(str(path.relative_to(output_dir)))
        plt.close(fig)
    return outputs


def _plot_value(row: dict[str, Any] | None, metric: str, *, percent: bool) -> float:
    value = None if row is None else row.get(f"{metric}_mean")
    if value is None:
        return 0.0
    return float(value) * (100.0 if percent else 1.0)


def _plot_std(row: dict[str, Any] | None, metric: str, *, percent: bool) -> float:
    value = None if row is None else row.get(f"{metric}_std")
    if value is None:
        return 0.0
    return float(value) * (100.0 if percent else 1.0)


def _mean_std_pct(row: dict[str, Any], metric: str) -> str:
    mean = row.get(f"{metric}_mean")
    std = row.get(f"{metric}_std")
    if mean is None:
        return "--"
    return f"{100.0 * float(mean):.1f} $\\pm$ " + (
        "--" if std is None else f"{100.0 * float(std):.1f}"
    )


def _mean_std_value(row: dict[str, Any], metric: str) -> str:
    mean = row.get(f"{metric}_mean")
    std = row.get(f"{metric}_std")
    if mean is None:
        return "--"
    return f"{float(mean):.4g} $\\pm$ " + (
        "--" if std is None else f"{float(std):.4g}"
    )


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _bool(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


def _int(value: Any) -> int:
    try:
        return int(float(value or 0))
    except (TypeError, ValueError):
        return 0


def _optional_float(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _float(value: Any, default: float) -> float:
    parsed = _optional_float(value)
    return default if parsed is None else parsed


def _mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def _mean_bool(values: list[bool]) -> float | None:
    return statistics.fmean(float(value) for value in values) if values else None


def _median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def _median_field(
    rows: list[dict[str, str]], field: str, *, satisfied_only: bool
) -> float | None:
    values = [
        value
        for row in rows
        if not satisfied_only or _bool(row.get("satisfied"))
        if (value := _optional_float(row.get(field))) is not None
    ]
    return _median(values)


def _pct(value: Any) -> str:
    return "--" if value is None else f"{100.0 * float(value):.1f}"


def _fmt(value: Any) -> str:
    return "--" if value is None else f"{float(value):.4g}"


def _repair(row: dict[str, Any]) -> str:
    """Execution-recovery successes over recovery opportunities.

    Defined for every system, unlike ``repair_rescue_count``, which exists only
    where the search protocol has a seed/repair split.
    """
    triggered = row.get("execution_recovery_trigger_count")
    if not triggered:
        return "--"
    return f"{_int(row.get('execution_recovery_success_count'))}/{_int(triggered)}"


if __name__ == "__main__":
    raise SystemExit(main())
