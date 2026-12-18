"""Offline, provenance-bound analysis of the new six-slot rebuttal study.

This module does not call a provider or reconstruct the historical E1 runtime.
Search acceptance, search costs, and independently retimed conditional speed
are separate estimands. Missing tasks are unknown, never numerical failures.
"""

from __future__ import annotations

import math
import random
import statistics
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Any


ARMS = (
    "independent",
    "tried_list",
    "scalar",
    "structured_neutral",
    "atsolver_full",
)
CONTRASTS = (
    ("tried_list", "independent"),
    ("scalar", "tried_list"),
    ("structured_neutral", "tried_list"),
    ("structured_neutral", "scalar"),
    ("atsolver_full", "tried_list"),
    ("atsolver_full", "independent"),
    ("atsolver_full", "structured_neutral"),
)
HORIZON = 6
REPLAY_MEASUREMENTS = 5
_SOURCE_BINDINGS = ("source_snapshot_sha256",)
_PHASES = (
    "solve_time_sec", "preprocess_time_sec", "setup_time_sec", "verify_time_sec",
)


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    return value


def _number(value: Any, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite nonnegative number or null")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"{name} must be a finite nonnegative number or null")
    return result


def _integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def _boolean(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean")
    return value


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a nonempty string")
    return value


def _quantile(values: Sequence[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    low = math.floor(position)
    high = math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _interval(
    clusters: Sequence[Any], statistic: Any, samples: int, rng: random.Random,
) -> dict[str, Any]:
    """Resample complete matrix clusters, keeping arms and repetitions paired."""
    result: dict[str, Any] = {
        "method": "paired_matrix_cluster_percentile_bootstrap",
        "confidence_level": 0.95,
        "requested_samples": samples,
        "matrix_clusters": len(clusters),
        "lower": None,
        "upper": None,
    }
    if samples == 0:
        result["status"] = "disabled"
    elif len(clusters) < 2:
        result["status"] = "insufficient_matrix_clusters"
    else:
        estimates = [
            statistic([rng.choice(clusters) for _ in clusters])
            for _ in range(samples)
        ]
        result.update(
            status="available", lower=_quantile(estimates, 0.025),
            upper=_quantile(estimates, 0.975),
        )
    return result


def _metric(values: Sequence[float | None]) -> dict[str, Any]:
    known = [value for value in values if value is not None]
    return {
        "assigned_runs": len(values),
        "known_runs": len(known),
        "unknown_runs": len(values) - len(known),
        "complete": len(known) == len(values),
        "median_of_known": statistics.median(known) if known else None,
        "mean_of_known": statistics.mean(known) if known else None,
        "observed_subtotal": math.fsum(known) if known else None,
        "total": math.fsum(known) if known and len(known) == len(values) else None,
    }


def _manifest_population(manifest: Mapping[str, Any]) -> tuple[dict, list, str]:
    protocol = _text(manifest.get("protocol_sha256"), "manifest.protocol_sha256")
    _text(manifest.get("source_snapshot_sha256"), "manifest.source_snapshot_sha256")
    if manifest.get("arms") != list(ARMS):
        raise ValueError(f"manifest.arms must be {list(ARMS)!r}, in that order")
    repetitions = manifest.get("repetitions")
    if not isinstance(repetitions, list) or not repetitions:
        raise ValueError("manifest.repetitions must be a nonempty list")
    for repetition in repetitions:
        _integer(repetition, "manifest.repetitions entry")
    if len(set(repetitions)) != len(repetitions):
        raise ValueError("duplicate manifest repetition")
    kind = manifest.get("run_kind", "formal")
    if kind not in {"formal", "smoke"}:
        raise ValueError("manifest.run_kind must be formal or smoke")
    if repetitions != [0]:
        raise ValueError("Task 01 requires repetitions [0] for formal and smoke runs")
    workloads = manifest.get("workloads")
    if not isinstance(workloads, list) or not workloads:
        raise ValueError("manifest.workloads must be a nonempty list")
    population = {}
    matrix_file_hashes = set()
    for entry in workloads:
        entry = _mapping(entry, "workload")
        workload_id = _text(entry.get("workload_id", entry.get("id")), "workload_id")
        if workload_id in population:
            raise ValueError(f"duplicate manifest workload: {workload_id}")
        provenance = entry.get("provenance_sha256s")
        if provenance is None and entry.get("provenance_sha256"):
            provenance = [entry["provenance_sha256"]]
        if not isinstance(provenance, list) or len(provenance) != 1:
            raise ValueError("Task 01 requires one bound matrix provenance per workload")
        _text(provenance[0], "source provenance")
        # FormalWorkload.provenance_sha256s binds source *families* in this
        # population: two MFEM resolutions deliberately share that digest.
        # Only explicit matrix-file hashes identify duplicate matrix artifacts.
        specs = entry.get("case_specs", [])
        params = specs[0].get("params", {}) if len(specs) == 1 else {}
        matrix_digest = params.get("file_sha256") or params.get(
            "expected_file_sha256s", {},
        ).get("matrix_sha256")
        if matrix_digest:
            if matrix_digest in matrix_file_hashes:
                raise ValueError("duplicate matrix file hashes cannot be independent clusters")
            matrix_file_hashes.add(matrix_digest)
        if entry.get("contract", {}).get("regime", "S") != "S":
            raise ValueError("Task 01 is a regime-S study")
        population[workload_id] = list(provenance)
    return population, repetitions, protocol


def _row_key(
    row: Mapping[str, Any], population: Mapping, repetitions: Sequence,
) -> tuple[str, int, str]:
    key = (
        _text(row.get("workload_id"), "row.workload_id"),
        _integer(row.get("repetition"), "row.repetition"),
        _text(row.get("arm"), "row.arm"),
    )
    if key[0] not in population or key[1] not in repetitions or key[2] not in ARMS:
        raise ValueError(f"row outside manifest population: {key!r}")
    return key


def _bind_row(row: Mapping, manifest: Mapping, provenance: list[str]) -> None:
    if row.get("protocol_sha256") != manifest["protocol_sha256"]:
        raise ValueError("row protocol_sha256 differs from manifest")
    for field in _SOURCE_BINDINGS:
        if field in manifest and row.get(field) != manifest[field]:
            raise ValueError(f"row {field} differs from frozen manifest")
    # The protocol hash is mandatory; these independent checks prevent accidental
    # smoke/formal or matrix substitutions when redundant bindings are supplied.
    if "run_kind" in row and row["run_kind"] != manifest.get("run_kind", "formal"):
        raise ValueError("cannot mix smoke and formal rows")
    if "provenance_sha256s" in row and row["provenance_sha256s"] != provenance:
        raise ValueError("row matrix provenance differs from manifest")


def _family_metadata(manifest: Mapping) -> dict[str, Any]:
    """Describe declared source families, without inferring them from names."""
    families = {}
    for entry in manifest["workloads"]:
        specs = entry.get("case_specs", [])
        params = specs[0].get("params", {}) if len(specs) == 1 else {}
        family = params.get("metadata", {}).get("family")
        if isinstance(family, str) and family:
            families[entry.get("workload_id", entry.get("id"))] = family
    return {
        "known_family_count": len(set(families.values())),
        "matrices_with_declared_family": len(families),
        "matrices_without_declared_family": len(manifest["workloads"]) - len(families),
        "workload_family": families,
        "matrix_counts_per_family": dict(Counter(families.values())),
        "family_cluster_sensitivity_performed": False,
        "limitation": (
            "Bootstrap clusters are matrices, not source families. Correlation between "
            "different matrices from one family is not accounted for; family-cluster "
            "sensitivity is a separate analysis, not implied by these intervals."
        ),
    }


def _search_record(row: Mapping, key: tuple, *, regime: str = "S", horizon: int = HORIZON) -> dict[str, Any]:
    status = row.get("status")
    if status not in {"completed", "infrastructure_error"}:
        raise ValueError(f"unsupported task status: {status!r}")
    record: dict[str, Any] = {
        "status": status, "accepted": None, "first_accepted_proposal": None,
        "selected_action_sha256": row.get("selected_action_sha256"),
        "proposal_count": None, "duplicate_proposal_count": None,
        "execution_count": None, "unique_execution_count": None,
        "search_wall_time_sec": _number(row.get("search_wall_time_sec"), "search wall"),
        "search_wall_time_scope": "input_preparation_plus_isolated_search",
        "input_preparation_time_sec": _number(
            row.get("input_preparation_time_sec"), "input preparation time",
        ),
        "worker_search_wall_time_sec": None, "provider_cost_usd": None,
        "provider_latency_sec": None, "input_tokens": None, "output_tokens": None,
        "provider_trace_complete": False, "provider_pricing_complete": False,
    }
    if record["search_wall_time_sec"] is None:
        record["search_wall_time_scope"] = "unavailable"
    search = row.get("search")
    inner = _mapping(search, "search").get("result") if search is not None else None
    if inner is None:
        if status == "completed":
            raise ValueError("completed task has no isolated search result")
        return record
    inner = _mapping(inner, "search.result")
    run = _mapping(inner.get("run"), "search.result.run")
    if run.get("protocol_sha256") != row.get("protocol_sha256"):
        raise ValueError("inner run and outer task protocol hashes differ")
    if run.get("workload_id") != key[0] or run.get("arm_id") != key[2]:
        raise ValueError("inner run workload/arm does not match task")
    if inner.get("regime") != regime:
        raise ValueError("Search regime differs from the assigned study")
    proposals = run.get("proposals")
    executions = run.get("executions")
    if not isinstance(proposals, list) or not isinstance(executions, list):
        raise ValueError("run must contain proposal and execution lists")
    if status == "completed" and (
        search.get("worker_error") is not None
        or search.get("worker_audit", {}).get("timed_out") is True
        or any(p.get("terminal_outcome") == "provider_failed"
               or p.get("parse_status") == "not_received" for p in proposals)
        or any(p.get("status") == "provider_failed"
               for p in inner.get("private_provider_attempts", []))
        or any(e.get("failure_label") == "worker_infrastructure_failure" for e in executions)
    ):
        raise ValueError("Completed search contains an infrastructure/provider failure")
    if len(proposals) > horizon or len(executions) > horizon:
        raise ValueError("Task 01 exceeded its six-slot proposal/execution budget")
    duplicate_count = 0
    for index, proposal in enumerate(proposals):
        proposal = _mapping(proposal, "proposal")
        if _integer(proposal.get("proposal_index"), "proposal_index") != index:
            raise ValueError("proposal_index must be contiguous and zero-based")
        duplicate = _boolean(proposal.get("duplicate"), "proposal.duplicate")
        if proposal.get("terminal_outcome") == "duplicate" and not duplicate:
            raise ValueError("duplicate terminal outcome contradicts duplicate flag")
        duplicate_count += int(duplicate)
    accepted_at = []
    accepted_hashes = set()
    executed_hashes = set()
    for index, execution in enumerate(executions):
        execution = _mapping(execution, "execution")
        if _integer(execution.get("execution_index"), "execution_index") != index:
            raise ValueError("execution_index must be contiguous and zero-based")
        source = _integer(execution.get("source_proposal_index"), "source_proposal_index")
        if source >= len(proposals):
            raise ValueError("execution refers to a nonexistent proposal")
        action_hash = _text(execution.get("action_sha256"), "execution.action_sha256")
        if action_hash not in proposals[source].get("proposed_action_sha256s", []):
            raise ValueError("execution action is not bound to its source proposal")
        executed_hashes.add(action_hash)
        if _boolean(execution.get("accepted"), "execution.accepted"):
            accepted_at.append(source + 1)
            accepted_hashes.add(action_hash)
    satisfied = _boolean(inner.get("satisfied"), "search.result.satisfied")
    if satisfied != bool(accepted_at):
        raise ValueError("regime-S satisfaction contradicts the execution ledger")
    selected = inner.get("accepted_action_sha256")
    if satisfied and selected not in accepted_hashes:
        raise ValueError("selected configuration has no accepted execution")
    if not satisfied and selected is not None:
        raise ValueError("unsatisfied search cannot have an accepted selected action")
    if row.get("selected_action_sha256") != selected:
        raise ValueError("task and inner selected action hashes differ")
    if status == "completed":
        record.update(
            accepted=satisfied,
            first_accepted_proposal=min(accepted_at) if accepted_at else None,
        )
    record.update(
        proposal_count=len(proposals), duplicate_proposal_count=duplicate_count,
        execution_count=len(executions), unique_execution_count=len(executed_hashes),
        malformed_proposal_count=sum(p.get("terminal_outcome") == "malformed" for p in proposals),
        stop_proposal_count=sum(p.get("terminal_outcome") == "stop" for p in proposals),
        illegal_proposal_count=sum(p.get("terminal_outcome") == "illegal" for p in proposals),
        proposal_outcomes=dict(Counter(p.get("terminal_outcome", "unknown") for p in proposals)),
        execution_failures=dict(Counter(
            e.get("failure_label") or "unknown" for e in executions if e.get("accepted") is False
        )),
    )
    for source, target in (("action_worker_numerical_time_sec", "executed_numerical_work_sec"),
                           ("verify_time_sec", "search_verification_time_sec")):
        values = [_number(e.get(source), f"execution.{source}") for e in executions]
        record[target] = math.fsum(values) if all(v is not None for v in values) else None
    costs = _mapping(inner.get("cost_summary", {}), "cost_summary")
    physical = _mapping(run.get("physical_cost", {}), "physical_cost")
    worker_wall = _number(costs.get("search_end_to_end_wall_time_sec"), "worker search wall")
    if worker_wall is None:
        worker_wall = _number(physical.get("workload_wall_time_sec"), "workload wall")
    record["worker_search_wall_time_sec"] = worker_wall
    # Do not pool two different wall-time definitions into one summary. The
    # inner-worker fallback has its own field and is not called end-to-end time.
    traced = bool(proposals) and all(p.get("provider_trace_present") is True for p in proposals)
    record["provider_trace_complete"] = traced
    if traced:
        for field in ("provider_latency_sec", "input_tokens", "output_tokens"):
            values = [_number(p.get(field), f"proposal.{field}") for p in proposals]
            if all(value is not None for value in values):
                record[field] = math.fsum(values)
    priced = (
        bool(proposals) and physical.get("provider_pricing_complete") is True
        and all(p.get("provider_cost_known") is True for p in proposals)
    )
    if priced:
        prices = [_number(p.get("provider_cost_usd"), "proposal price") for p in proposals]
        if all(price is not None for price in prices):
            record["provider_cost_usd"] = math.fsum(prices)
            record["provider_pricing_complete"] = True
    return record


def _arm_summary(records: Sequence[dict | None], *, horizon: int = HORIZON) -> dict[str, Any]:
    assigned = len(records)
    known = [r for r in records if r is not None and r["accepted"] is not None]
    accepted = sum(r["accepted"] for r in known)
    unknown = assigned - len(known)
    counts = Counter(r["status"] if r is not None else "missing" for r in records)
    summary = {
        "assigned_runs": assigned, "completed_runs": len(known),
        "accepted_runs": accepted, "rejected_runs": len(known) - accepted,
        "missing_runs": counts["missing"],
        "infrastructure_error_runs": counts["infrastructure_error"],
        "unknown_runs": unknown, "complete": unknown == 0,
        "acceptance_rate": accepted / assigned if not unknown else None,
        "acceptance_rate_bounds": [accepted / assigned, (accepted + unknown) / assigned],
        "success_at_proposal": {},
    }
    for q in range(1, horizon + 1):
        successes = sum(
            r["first_accepted_proposal"] is not None and r["first_accepted_proposal"] <= q
            for r in known
        )
        summary["success_at_proposal"][str(q)] = {
            "accepted_runs": successes, "denominator": assigned,
            "unknown_runs": unknown,
            "rate": successes / assigned if not unknown else None,
            "rate_bounds": [successes / assigned, (successes + unknown) / assigned],
        }
    fields = (
        "proposal_count", "duplicate_proposal_count", "execution_count",
        "malformed_proposal_count", "stop_proposal_count", "illegal_proposal_count",
        "executed_numerical_work_sec", "search_verification_time_sec",
        "unique_execution_count", "search_wall_time_sec", "input_preparation_time_sec",
        "worker_search_wall_time_sec", "provider_cost_usd", "provider_latency_sec",
        "input_tokens", "output_tokens",
    )
    summary["metrics"] = {
        field: _metric([r.get(field) if r is not None else None for r in records])
        for field in fields
    }
    duplicate_known = [
        r for r in records if r is not None and r["proposal_count"] is not None
    ]
    proposals = sum(r["proposal_count"] for r in duplicate_known)
    duplicates = sum(r["duplicate_proposal_count"] for r in duplicate_known)
    summary["duplicate_proposals"] = {
        "duplicate_count_known": duplicates if duplicate_known else None,
        "proposal_count_known": proposals if duplicate_known else None,
        "rate_on_recorded_proposals": duplicates / proposals if proposals else None,
        "complete_task_coverage": len(duplicate_known) == assigned,
        "definition": "ledger-marked duplicate proposals / all charged recorded proposals",
    }
    summary["early_terminated_completed_runs"] = sum(
        r["proposal_count"] < horizon for r in known
    )
    for field in ("proposal_outcomes", "execution_failures"):
        combined = Counter()
        for record in records:
            if record is not None:
                combined.update(record.get(field, {}))
        summary[field] = dict(combined)
    return summary


def _acceptance_contrast(
    arm_a: str, arm_b: str, units: Sequence[tuple[str, int]], records: Mapping,
    samples: int, rng: random.Random,
) -> dict[str, Any]:
    cells = {"both_accepted": 0, "a_only": 0, "b_only": 0, "neither_accepted": 0}
    clusters = defaultdict(list)
    lower_sum = upper_sum = 0
    for workload_id, repetition in units:
        a = records.get((workload_id, repetition, arm_a), {}).get("accepted")
        b = records.get((workload_id, repetition, arm_b), {}).get("accepted")
        lower_sum += (int(a) if a is not None else 0) - (int(b) if b is not None else 1)
        upper_sum += (int(a) if a is not None else 1) - (int(b) if b is not None else 0)
        if a is None or b is None:
            continue
        cell = "both_accepted" if a and b else "a_only" if a else "b_only" if b else "neither_accepted"
        cells[cell] += 1
        clusters[workload_id].append(int(a) - int(b))
    paired = sum(cells.values())
    def statistic(rows: Sequence[Sequence[float]]) -> float:
        return 100 * statistics.mean(value for row in rows for value in row)

    clustered = list(clusters.values())
    complete_case_delta = statistic(clustered) if paired else None
    interval = _interval(clustered, statistic, samples, rng)
    interval["population"] = "known_outcome_pairs_only"
    return {
        "arm_a": arm_a, "arm_b": arm_b, "direction": "A minus B",
        "assigned_pairs": len(units), "known_pairs": paired,
        "unknown_pairs": len(units) - paired, "four_cells": cells,
        "known_pair_matrices": len(clusters),
        "assigned_population_delta_pp": complete_case_delta if paired == len(units) else None,
        "assigned_population_delta_pp_bounds": [
            100 * lower_sum / len(units), 100 * upper_sum / len(units),
        ],
        "complete_case_delta_pp": complete_case_delta,
        "complete_case_delta_pp_ci": interval,
    }


def _replay_summary(rows: Sequence[Mapping], record: dict | None) -> dict[str, Any]:
    if record is None or record["accepted"] is None:
        if rows:
            raise ValueError("replay exists without a completed bound search")
        return {"status": "search_unknown", "measured_repeats": 0, "warmup_repeats": 0}
    if not record["accepted"]:
        if rows:
            raise ValueError("cannot replay an unaccepted selected configuration")
        return {"status": "search_rejected", "measured_repeats": 0, "warmup_repeats": 0}
    warmups = [row for row in rows if row["warmup"]]
    measured = [row for row in rows if not row["warmup"]]
    summary = {
        "status": "pending", "measured_repeats": len(measured),
        "warmup_repeats": len(warmups),
        "selected_action_sha256": record["selected_action_sha256"],
        "medians": None,
    }
    if len(warmups) > 1 or len(measured) > REPLAY_MEASUREMENTS:
        raise ValueError("replay requires one warmup and exactly five measured repeats")
    if len(warmups) != 1 or len(measured) != REPLAY_MEASUREMENTS:
        return summary
    if not all(row["accepted"] for row in rows):
        summary["status"] = "replay_rejected"
        return summary
    times = {field: [_number(row.get(field), f"replay.{field}") for row in measured] for field in _PHASES}
    if any(value is None for values in times.values() for value in values):
        summary["status"] = "timing_incomplete"
        return summary
    medians = {field: statistics.median(values) for field, values in times.items()}
    # Median of per-replay deployment sums, NOT sum of component medians.
    deployment = [
        math.fsum(times[field][index] for field in _PHASES if field != "verify_time_sec")
        for index in range(REPLAY_MEASUREMENTS)
    ]
    medians["deployment_time_sec"] = statistics.median(deployment)
    if medians["solve_time_sec"] <= 0 or medians["deployment_time_sec"] <= 0:
        summary["status"] = "nonpositive_timing"
        return summary
    summary.update(status="stable", medians=medians)
    return summary


def _paired_numeric_contrast(
    arm_a: str, arm_b: str, units: Sequence[tuple[str, int]], records: Mapping,
    metric: str, samples: int, rng: random.Random,
) -> dict[str, Any]:
    """Differences on matched known measurements; failed-search costs remain eligible."""
    paired = []
    for workload_id, repetition in units:
        a = records.get((workload_id, repetition, arm_a), {})
        b = records.get((workload_id, repetition, arm_b), {})
        if a.get("accepted") is None or b.get("accepted") is None:
            continue
        value_a, value_b = a.get(metric), b.get(metric)
        if value_a is None or value_b is None:
            continue
        paired.append({"workload_id": workload_id, "repetition": repetition,
                       "a": value_a, "b": value_b, "difference": value_a - value_b})
    grouped = defaultdict(list)
    for pair in paired:
        grouped[pair["workload_id"]].append(pair["difference"])
    clusters = list(grouped.values())
    def mean_difference(groups):
        return statistics.mean(value for group in groups for value in group)

    return {
        "metric": metric, "direction": "A minus B", "assigned_pairs": len(units),
        "known_pairs": len(paired), "excluded_pairs": len(units) - len(paired),
        "population": ("both searches accepted" if metric == "first_accepted_proposal"
                       else "completed searches with paired known measurements; failures included"),
        "mean_paired_difference": mean_difference(clusters) if clusters else None,
        "median_paired_difference": statistics.median(p["difference"] for p in paired) if paired else None,
        "mean_paired_difference_ci": _interval(clusters, mean_difference, samples, rng),
        "pairs": paired,
    }


def _timing_contrast(
    arm_a: str, arm_b: str, workload_ids: Sequence[str], repetitions: Sequence[int],
    replays: Mapping, metric: str, require_all: bool, samples: int, rng: random.Random,
) -> dict[str, Any]:
    matrices = []
    nonpositive_pairs = []
    for workload_id in workload_ids:
        ratios = []
        used_repetitions = []
        for repetition in repetitions:
            a = replays[(workload_id, repetition, arm_a)]
            b = replays[(workload_id, repetition, arm_b)]
            if a["status"] == b["status"] == "stable":
                value_a, value_b = a["medians"][metric], b["medians"][metric]
                # Zero verification time is a valid measurement, but neither
                # division by zero nor log(0) defines a geometric-mean ratio.
                if value_a <= 0 or value_b <= 0:
                    nonpositive_pairs.append({
                        "workload_id": workload_id, "repetition": repetition,
                        "a": value_a, "b": value_b,
                    })
                    continue
                ratios.append(value_a / value_b)
                used_repetitions.append(repetition)
        if not ratios or (require_all and len(ratios) != len(repetitions)):
            continue
        matrices.append({
            "workload_id": workload_id, "paired_repetitions": used_repetitions,
            "paired_run_ratios": ratios, "median_paired_ratio": statistics.median(ratios),
        })
    values = [item["median_paired_ratio"] for item in matrices]
    def geometric_mean(ratios: Sequence[float]) -> float:
        return math.exp(statistics.mean(math.log(value) for value in ratios))

    ratio = geometric_mean(values) if values else None
    interval = _interval(values, geometric_mean, samples, rng)
    return {
        "metric": metric, "direction": "A / B; lower favors A",
        "population": "all_repetitions_matched" if require_all else "available_pairs_sensitivity",
        "planned_repetitions": list(repetitions),
        "planned_repetitions_per_matrix": len(repetitions),
        "assigned_matrices": len(workload_ids), "paired_matrices": len(matrices),
        "paired_runs": sum(len(item["paired_repetitions"]) for item in matrices),
        "excluded_nonpositive_pairs": len(nonpositive_pairs),
        "nonpositive_timing_pairs": nonpositive_pairs,
        "ratio_eligibility": "Both paired timings must be strictly positive; zero measurements are not replaced by epsilon.",
        "geometric_mean_matrix_median_ratio": ratio,
        "reduction_percent": 100 * (1 - ratio) if ratio is not None else None,
        "wins_ties_losses": {
            "wins": sum(value < 1.0 for value in values),
            "ties": sum(value == 1.0 for value in values),
            "losses": sum(value > 1.0 for value in values),
            "tie_rule": "equal measured matrix ratio (1.0); no 5% tolerance",
        },
        "ratio_ci": interval,
        "reduction_percent_ci": {
            "lower": 100 * (1 - interval["upper"]) if interval["upper"] is not None else None,
            "upper": 100 * (1 - interval["lower"]) if interval["lower"] is not None else None,
        },
        "matrix_ratios": matrices,
    }


def analyze_task01(
    manifest: dict, task_rows: list[dict], replay_rows: list[dict], *,
    bootstrap_samples: int = 2000, seed: int = 0,
) -> dict[str, Any]:
    """Analyze the new study without running code, models, or numerical workers.

    Duplicate rows, unassigned units, mixed protocols, and unbound selected
    configurations raise ``ValueError`` rather than being silently pooled.
    Incomplete campaigns produce explicit unknown counts and pending replays.
    Bootstrap intervals are descriptive paired matrix-cluster intervals, not
    equivalence tests, multiplicity-adjusted tests, or proof of causal mediation.
    """
    manifest = _mapping(manifest, "manifest")
    bootstrap_samples = _integer(bootstrap_samples, "bootstrap_samples")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    rng = random.Random(seed)
    population, repetitions, protocol = _manifest_population(manifest)
    units = [(workload_id, repetition) for workload_id in population for repetition in repetitions]
    records = {}
    for row in task_rows:
        row = _mapping(row, "task row")
        key = _row_key(row, population, repetitions)
        if key in records:
            raise ValueError(f"duplicate task row: {key!r}")
        _bind_row(row, manifest, population[key[0]])
        records[key] = _search_record(row, key)
    grouped_replays = defaultdict(list)
    seen_replays = set()
    for row in replay_rows:
        row = _mapping(row, "replay row")
        key = _row_key(row, population, repetitions)
        _bind_row(row, manifest, population[key[0]])
        warmup = _boolean(row.get("warmup"), "replay.warmup")
        _boolean(row.get("accepted"), "replay.accepted")
        repeat_index = _integer(row.get("repeat_index"), "repeat_index")
        if repeat_index not in range(6) or warmup != (repeat_index == 0):
            raise ValueError("Replay index/warmup mismatch; expected warmup 0 and measurements 1--5")
        replay_key = (key, warmup, repeat_index)
        if replay_key in seen_replays:
            raise ValueError(f"duplicate replay row: {replay_key!r}")
        seen_replays.add(replay_key)
        record = records.get(key)
        if record is None or not record.get("selected_action_sha256"):
            raise ValueError("replay has no bound selected search action")
        if row.get("selected_action_sha256") != record["selected_action_sha256"]:
            raise ValueError("replay selected_action_sha256 differs from search")
        # Validate present numbers even on failed/incomplete replays.
        for field in _PHASES:
            _number(row.get(field), f"replay.{field}")
        grouped_replays[key].append(row)
    replays = {
        (*unit, arm): _replay_summary(grouped_replays[(*unit, arm)], records.get((*unit, arm)))
        for unit in units for arm in ARMS
    }
    arms = {
        arm: _arm_summary([records.get((*unit, arm)) for unit in units]) for arm in ARMS
    }
    contrasts = {}
    for arm_a, arm_b in CONTRASTS:
        name = f"{arm_a}_minus_{arm_b}"
        contrast = _acceptance_contrast(arm_a, arm_b, units, records, bootstrap_samples, rng)
        contrast["paired_search_metrics"] = {
            metric: _paired_numeric_contrast(
                arm_a, arm_b, units, records, metric, bootstrap_samples, rng,
            ) for metric in (
                "first_accepted_proposal", "proposal_count", "duplicate_proposal_count",
                "unique_execution_count", "search_wall_time_sec", "provider_latency_sec",
                "provider_cost_usd", "input_tokens", "output_tokens",
            )
        }
        contrast["success_at_proposal"] = {}
        for slot in range(1, HORIZON + 1):
            slot_records = {
                key: {"accepted": (None if record["accepted"] is None else bool(
                    record["first_accepted_proposal"] is not None
                    and record["first_accepted_proposal"] <= slot
                ))} for key, record in records.items()
            }
            contrast["success_at_proposal"][str(slot)] = _acceptance_contrast(
                arm_a, arm_b, units, slot_records, bootstrap_samples, rng,
            )
        contrast["replay_timing"] = {
            metric: {
                "primary": _timing_contrast(
                    arm_a, arm_b, list(population), repetitions, replays,
                    metric, True, bootstrap_samples, rng,
                ),
                "sensitivity": _timing_contrast(
                    arm_a, arm_b, list(population), repetitions, replays,
                    metric, False, bootstrap_samples, rng,
                ),
            } for metric in ("solve_time_sec", "deployment_time_sec")
        }
        contrasts[name] = contrast
    return {
        "analysis_schema": "task01_six_slot_analysis_v1",
        "protocol_sha256": protocol,
        "run_kind": manifest.get("run_kind", "formal"),
        "smoke_only": manifest.get("run_kind", "formal") == "smoke",
        "source_bindings": {key: manifest[key] for key in _SOURCE_BINDINGS if key in manifest},
        "workload_provenance_sha256s": population,
        "family_dependence": _family_metadata(manifest),
        "matrix_count": len(population), "repetitions": repetitions,
        "model_repetitions_per_workload": len(repetitions),
        "assigned_runs_per_arm": len(units), "proposal_horizon": HORIZON,
        "recorded_task_rows": len(records), "expected_task_rows": len(units) * len(ARMS),
        "search_complete": all(arm["complete"] for arm in arms.values()),
        "bootstrap_samples": bootstrap_samples, "bootstrap_seed": seed,
        "arms": arms, "contrasts": contrasts,
        "replay_status_by_arm": {
            arm: dict(Counter(replays[(*unit, arm)]["status"] for unit in units)) for arm in ARMS
        },
        "run_records": [
            {"workload_id": unit[0], "repetition": unit[1], "arm": arm,
             "search": records.get((*unit, arm)), "replay": replays[(*unit, arm)]}
            for unit in units for arm in ARMS
        ],
        "definitions": {
            "acceptance": "All manifest-assigned units; missing/infrastructure outcomes are unknown, not failures.",
            "success_at_q": "Any accepted execution with zero-based source_proposal_index < q; cumulative within six slots.",
            "search_wall": "Top-level wall time includes input preparation and isolated search; worker-only time is separate.",
            "cost_missingness": "Unknown prices/traces are null; observed subtotals and complete totals are distinguished.",
            "replay": "One accepted warmup excluded; all five measured replays must be accepted with complete timings.",
            "timing": "Five-replay run medians, paired A/B run ratios, within-matrix median, then geometric mean across matrices.",
            "primary_timing": "Requires every assigned repetition paired and replay-stable; conditional, not an all-run performance measure.",
            "single_model_repetition": "When only repetition 0 is planned, the matrix ratio is its sole paired run ratio. Numerical replays do not estimate between-model-call variability.",
            "sensitivity_timing": "Retains any available stable pairs; may change the selected population.",
            "deployment": "Per-replay preprocess + setup + solve; verification and online search excluded.",
            "wins_ties_losses": "Matrix-level independent replay ratios; strict comparisons to 1.0, no 5% tie band and no significance claim.",
            "paired_search_metrics": "Paired differences retain completed numerical failures and exclude unknown/infrastructure records; first acceptance is conditional on both searches accepting.",
            "intervals": "95% percentile bootstrap of paired matrix clusters; repetitions are not independent matrices. No p-values, equivalence claim, or multiplicity adjustment.",
            "interpretation": "Acceptance, search overhead, and conditional solve speed answer different questions; none alone establishes why an arm changes.",
            "provenance": "A new protocol-bound study, not a reconstruction or pooling of historical E1 results.",
        },
    }
