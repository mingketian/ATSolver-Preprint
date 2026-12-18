"""Offline, source-bound cost accounting; no provider or numerical execution.

Times, currency, and restricted trusted work are separate quantities.  Missing
costs stay unknown.  An affine extrapolation of measured phases is explicitly a
projection, never an observation of a new multi-RHS production workload.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from pathlib import Path
from typing import Any


SCHEMA = "atsolver-rebuttal-cost-input-v1"
PHASES = ("preprocess_time_sec", "setup_time_sec", "solve_time_sec", "verify_time_sec")
CELLS = ("both_accepted", "a_only", "b_only", "neither_accepted")
DEFAULT_GRID = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)


def _num(value: Any, name: str, *, required: bool = False) -> float | None:
    if value is None and not required:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name}: expected a nonnegative finite number" + (" or null" if not required else ""))
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"{name}: expected a nonnegative finite number")
    return result


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name}: expected nonempty text")
    return value


def _bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name}: expected boolean")
    return value


def _sum(values: list[float | None]) -> float | None:
    return math.fsum(values) if all(v is not None for v in values) else None


def _total(values: list[float | None]) -> dict:
    known = [v for v in values if v is not None]
    return {"count": len(values), "known_count": len(known),
            "missing_count": len(values) - len(known),
            "observed_subtotal": math.fsum(known) if known else None,
            "complete_total": _sum(values)}


def source_file(path: str | Path) -> dict:
    path = Path(path).resolve(strict=True)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return {"path": str(path), "sha256": digest.hexdigest(), "bytes": path.stat().st_size}


def _verify_provenance(document: dict) -> dict:
    provenance = document.get("provenance", {})
    kind = provenance.get("kind")
    if kind not in {"measured_records", "synthetic_fixture"}:
        raise ValueError("provenance.kind must be measured_records or synthetic_fixture")
    sources = provenance.get("source_files")
    if not isinstance(sources, list) or (kind == "measured_records" and not sources):
        raise ValueError("measured records require source_files with paths and SHA-256 hashes")
    seen = set()
    verified = []
    for expected in sources:
        actual = source_file(expected["path"])
        if actual["path"] in seen:
            raise ValueError("duplicate source path")
        seen.add(actual["path"])
        if actual["sha256"] != expected.get("sha256"):
            raise ValueError(f"source hash mismatch: {actual['path']}")
        verified.append(actual)
    return {"kind": kind, "source_files": verified,
            "synthetic_not_research_results": kind == "synthetic_fixture"}


def _grid(values: list[int] | tuple[int, ...]) -> list[int]:
    if not values or any(type(n) is not int or n < 1 for n in values):
        raise ValueError("projection_grid must contain positive integers")
    if list(values) != sorted(set(values)):
        raise ValueError("projection_grid must be strictly increasing")
    return list(values)


def affine_break_even(a_fixed: float, a_marginal: float, b_fixed: float,
                      b_marginal: float, grid: list[int] | tuple[int, ...] = DEFAULT_GRID) -> dict:
    """Exact integer interval for A(n) <= B(n), n >= 1, including reversals.

    Decimal arithmetic uses the supplied decimal values, not an arbitrary tie
    tolerance.  This is descriptive arithmetic, not statistical inference.
    """
    values = [_num(v, "affine coefficient", required=True)
              for v in (a_fixed, a_marginal, b_fixed, b_marginal)]
    af, am, bf, bm = [Decimal(str(v)) for v in values]
    fixed, slope = af - bf, am - bm
    grid = _grid(grid)
    low = high = None
    if slope == 0:
        if fixed <= 0:
            low = 1
            status = "equal_at_every_count" if fixed == 0 else "a_no_greater_at_every_count"
        else:
            status = "never_no_greater"
    elif slope < 0:
        low = max(1, int((-fixed / slope).to_integral_value(rounding=ROUND_CEILING)))
        status = "a_no_greater_at_every_count" if low == 1 else "future_crossover"
    else:
        high = int((-fixed / slope).to_integral_value(rounding=ROUND_FLOOR))
        if high < 1:
            high = None
            status = "never_no_greater"
        else:
            low = 1
            status = "reverse_crossover"
    rows = []
    for n in grid:
        a, b = af + n * am, bf + n * bm
        rows.append({"count": n, "a_total_sec": float(a), "b_total_sec": float(b),
                     "a_minus_b_sec": float(a - b), "a_no_greater": a <= b})
    return {"kind": "phase_based_projection", "comparison": "A <= B; lower time is better",
            "status": status, "integer_domain": "n >= 1",
            "no_greater_integer_interval": {"first": low, "last": high,
                "unbounded_above": low is not None and high is None},
            "within_displayed_grid": any(row["a_no_greater"] for row in rows),
            "grid": rows}


def _outcome(arm: dict) -> str:
    value = arm.get("outcome")
    if value not in {"accepted", "failed", "unknown"}:
        raise ValueError("outcome must be accepted, failed, or unknown")
    return value


def _cell(a: bool, b: bool) -> str:
    return "both_accepted" if a and b else "a_only" if a else "b_only" if b else "neither_accepted"


def analyze_break_even(pairs: list[dict], grid: list[int]) -> dict:
    records, seen = [], set()
    counts = Counter()
    for pair in pairs:
        pair_id = _text(pair.get("pair_id"), "pair_id")
        if pair_id in seen:
            raise ValueError("duplicate break-even pair_id")
        seen.add(pair_id)
        _text(pair.get("matrix_id"), "matrix_id")
        a, b = pair["a"], pair["b"]
        outcomes = [_outcome(arm) for arm in (a, b)]
        for arm in (a, b):
            for key in ("search_wall_time_sec", "provider_cost_usd"):
                _num(arm.get(key), key)
            for key, value in arm.get("timing", {}).items():
                if key.endswith("_sec"):
                    _num(value, key)
        cell = "unknown" if "unknown" in outcomes else _cell(*(v == "accepted" for v in outcomes))
        counts[cell] += 1
        record = {"pair_id": pair_id, "matrix_id": pair["matrix_id"], "outcome_cell": cell,
                  "fresh_deployment": None, "persistent_setup": None,
                  "measured_future_batches": [], "unavailable_reasons": [],
                  "search_costs": {label: {"wall_time_sec": arm.get("search_wall_time_sec"),
                                           "provider_cost_usd": arm.get("provider_cost_usd"),
                                           "scope": arm.get("search_scope")}
                                   for label, arm in (("a", a), ("b", b))}}
        records.append(record)
        if cell != "both_accepted":
            record["unavailable_reasons"].append("no jointly accepted configuration pair")
            continue
        scopes = [arm.get("search_scope") for arm in (a, b)]
        if not all(scopes) or scopes[0] != scopes[1]:
            raise ValueError("paired search scopes must be explicit and identical")
        record["search_scope"] = scopes[0]
        searches = [_num(arm.get("search_wall_time_sec"), "search wall") for arm in (a, b)]
        timings = [arm.get("timing", {}) for arm in (a, b)]
        for timing in timings:
            if timing.get("evidence") not in {"independent_replay", "in_search", "measured_batch"}:
                raise ValueError("accepted timing requires a declared evidence type")
            if type(timing.get("rhs_count")) is not int or timing["rhs_count"] < 1:
                raise ValueError("accepted timing requires a positive rhs_count")
        if timings[0]["rhs_count"] != timings[1]["rhs_count"]:
            raise ValueError("paired fresh deployments must cover the same RHS count")
        record["timing_evidence"] = [timing["evidence"] for timing in timings]
        fresh = [_num(timing.get("fresh_verified_deployment_time_sec"), "fresh verified deployment")
                 for timing in timings]
        if all(v is not None for v in searches + fresh):
            record["fresh_deployment"] = affine_break_even(searches[0], fresh[0], searches[1], fresh[1], grid)
            rhs_count = timings[0]["rhs_count"]
            record["fresh_deployment"]["rhs_per_deployment"] = rhs_count
            record["fresh_deployment"]["count_means"] = (
                f"additional fresh complete {rhs_count}-RHS batch deployments after search; includes verification"
                if rhs_count > 1 else "additional fresh single-RHS deployments after search; includes verification"
            )
        else:
            record["unavailable_reasons"].append("missing full search wall or fresh verified deployment timing")
        persistent = pair.get("persistent_setup")
        if persistent is not None:
            if persistent.get("same_operator") is not True:
                raise ValueError("persistent setup projection requires the same operator")
            _text(persistent.get("rhs_cost_assumption"), "rhs_cost_assumption")
            retention = persistent.get("retained_after_search")
            if not isinstance(retention, dict):
                raise ValueError("retained_after_search must explicitly specify a and b")
            intercepts, marginal = [], []
            for label, timing, search in zip(("a", "b"), timings, searches):
                if timing.get("rhs_count") != 1:
                    raise ValueError("constant-RHS-cost projection requires measured single-RHS phases")
                kept = _bool(retention.get(label), "retained_after_search")
                if kept:
                    _text(persistent.get("retention_evidence", {}).get(label), "retention_evidence")
                    initial = 0.0  # Only the explicitly evidenced already-paid prepared state.
                else:
                    initial = _num(timing.get("preprocess_setup_time_sec"), "preprocess+setup")
                intercepts.append(_sum([search, initial]))
                marginal.append(_num(timing.get("solve_verify_time_sec"), "solve+verify"))
            if all(v is not None for v in intercepts + marginal):
                record["persistent_setup"] = affine_break_even(intercepts[0], marginal[0], intercepts[1], marginal[1], grid)
                record["persistent_setup"].update(
                    count_means="additional RHS solves after search, with one persistent prepared state",
                    rhs_cost_assumption=persistent["rhs_cost_assumption"],
                    retained_after_search=retention,
                )
            else:
                record["unavailable_reasons"].append("missing persistent-setup projection costs")
        else:
            record["unavailable_reasons"].append("persistent setup not requested; no retention assumed")
        batches = pair.get("measured_future_batches", [])
        observed_counts = set()
        for batch in batches:
            k = batch.get("rhs_count")
            if type(k) is not int or k < 1 or k in observed_counts:
                raise ValueError("measured future batch RHS counts must be unique positive integers")
            observed_counts.add(k)
            _text(batch.get("measurement_scope"), "measurement_scope")
            amounts = [_num(batch.get(f"{label}_verified_incremental_sec"), "measured batch cost") for label in ("a", "b")]
            totals = [_sum([s, d]) for s, d in zip(searches, amounts)]
            record["measured_future_batches"].append({
                "rhs_count": k, "kind": "measured_not_interpolated", "measurement_scope": batch["measurement_scope"],
                "a_total_sec": totals[0], "b_total_sec": totals[1],
                "a_no_greater": totals[0] <= totals[1] if all(v is not None for v in totals) else None,
            })
    search_totals = {}
    for label in ("a", "b"):
        scopes = {r["search_costs"][label]["scope"] for r in records
                  if r["search_costs"][label]["wall_time_sec"] is not None}
        if len(scopes) > 1 or (scopes and None in scopes):
            raise ValueError("cannot sum different or undeclared search wall scopes")
        search_totals[label] = {"scope": next(iter(scopes)) if scopes else None,
                               "cumulative_run_search_wall_sec": _total([r["search_costs"][label]["wall_time_sec"] for r in records]),
                               "provider_cost_usd": _total([r["search_costs"][label]["provider_cost_usd"] for r in records])}
    return {"assigned_pairs": len(pairs), "outcome_cells": {c: counts[c] for c in (*CELLS, "unknown")},
            "all_assigned_search_costs": search_totals,
            "records": records, "fresh_status_counts": dict(Counter(
                r["fresh_deployment"]["status"] if r["fresh_deployment"] else "unavailable" for r in records)),
            "interpretation": "Conditional per-instance arithmetic; failures and unknowns remain in coverage and search costs. Summed run wall times are cumulative costs, not concurrent campaign elapsed time. No ratio of group medians."}


def analyze_rmw(spec: dict) -> dict:
    """Reconstruct equal-run-weighted original restricted-work differences."""
    horizon = _num(spec.get("horizon_sec"), "RMW horizon", required=True)
    if horizon == 0:
        raise ValueError("RMW horizon must be positive")
    mode = spec.get("mode")
    if mode not in {"strict_raw_work", "recorded_original_endpoint"}:
        raise ValueError("RMW mode must be strict_raw_work or recorded_original_endpoint")
    _text(spec.get("horizon_authority"), "horizon_authority")
    if spec.get("censoring_rule") != "min_work_horizon_else_horizon":
        raise ValueError("unsupported censoring rule; do not silently change the original estimand")
    rows, seen = [], set()
    cells = {cell: {"pair_count": 0, "known_endpoint_pairs": 0,
                    "accepted_runs_without_raw_work": 0,
                    "a_sum_sec": 0.0, "b_sum_sec": 0.0, "difference_sum_sec": 0.0} for cell in CELLS}
    missing_raw_successes = 0
    for pair in spec.get("pairs", []):
        ident = _text(pair.get("pair_id"), "RMW pair_id")
        if ident in seen:
            raise ValueError("duplicate RMW pair")
        seen.add(ident)
        flags, endpoints, raw_missing = [], [], []
        for arm in (pair["a"], pair["b"]):
            accepted = arm.get("accepted")
            if accepted is not None:
                _bool(accepted, "RMW first acceptance")
            raw = _num(arm.get("first_acceptance_work_sec"), "first acceptance work")
            recorded = _num(arm.get("restricted_work_sec"), "recorded restricted work")
            if accepted is False and raw is not None:
                raise ValueError("a run with no first acceptance cannot have first-acceptance work")
            if accepted is True and raw is None:
                missing_raw_successes += 1
            raw_missing.append(accepted is True and raw is None)
            expected = min(raw, horizon) if accepted is True and raw is not None else horizon if accepted is False else None
            if recorded is not None:
                if recorded > horizon:
                    raise ValueError("recorded restricted work exceeds original cutoff")
                if expected is not None and not math.isclose(recorded, expected, rel_tol=1e-10, abs_tol=1e-10):
                    raise ValueError("recorded endpoint contradicts original censoring rule")
            if mode == "recorded_original_endpoint" and accepted is not None and recorded is None:
                raise ValueError("original-endpoint mode requires the original recorded endpoint")
            endpoints.append(recorded if mode == "recorded_original_endpoint" and accepted is not None else expected)
            flags.append(accepted)
        cell = _cell(*flags) if None not in flags else "unknown"
        if cell != "unknown":
            cells[cell]["pair_count"] += 1
            cells[cell]["accepted_runs_without_raw_work"] += sum(raw_missing)
        delta = endpoints[0] - endpoints[1] if all(v is not None for v in endpoints) else None
        if delta is not None and cell != "unknown":
            item = cells[cell]
            item["known_endpoint_pairs"] += 1
            item["a_sum_sec"] += endpoints[0]
            item["b_sum_sec"] += endpoints[1]
            item["difference_sum_sec"] += delta
        rows.append({"pair_id": ident, "matrix_id": pair.get("matrix_id"), "cell": cell,
                     "a_accepted_raw_work_missing": raw_missing[0], "b_accepted_raw_work_missing": raw_missing[1],
                     "a_restricted_sec": endpoints[0], "b_restricted_sec": endpoints[1], "a_minus_b_sec": delta})
    n = len(rows)
    complete = n > 0 and all(row["a_minus_b_sec"] is not None and row["cell"] != "unknown" for row in rows)
    for cell in cells.values():
        cell["contribution_to_assigned_mean_difference_sec"] = cell["difference_sum_sec"] / n if complete else None
        cell["observed_difference_subtotal_sec"] = cell.pop("difference_sum_sec")
    a_mean = statistics.mean(row["a_restricted_sec"] for row in rows) if complete else None
    b_mean = statistics.mean(row["b_restricted_sec"] for row in rows) if complete else None
    delta = math.fsum(cell["contribution_to_assigned_mean_difference_sec"] for cell in cells.values()) if complete else None
    if complete and not math.isclose(delta, a_mean - b_mean, abs_tol=1e-9, rel_tol=1e-9):
        raise ValueError("RMW four-cell reconstruction failed")
    return {"metric": "restricted_mean_trusted_work_to_first_acceptance_sec", "direction": "A minus B; negative favors A",
            "horizon_sec": horizon, "horizon_authority": spec["horizon_authority"], "mode": mode,
            "assigned_pairs": n, "complete": complete, "unknown_endpoint_pairs": sum(r["a_minus_b_sec"] is None for r in rows),
            "a_mean_sec": a_mean, "b_mean_sec": b_mean, "a_minus_b_sec": delta,
            "four_cells": cells, "records": rows, "accepted_runs_without_raw_work": missing_raw_successes,
            "weighting": "equal weight for each paired run; no bootstrap or inferential claim",
            "missingness_note": "Recorded original endpoints are preserved, including any historical missing-cost censoring. Strict raw-work mode leaves missing successful costs unknown."}


def analyze_bank_reuse(bank: dict) -> dict:
    """Finite, ordered target accumulation, not an assumed i.i.d. linear curve."""
    _text(bank.get("target_order_authority"), "target_order_authority")
    _text(bank.get("marginal_cost_scope"), "marginal_cost_scope")
    builds = {label: {unit: _num(bank.get(label, {}).get(unit), f"bank {label}.{unit}")
                      for unit in ("build_wall_time_sec", "build_provider_cost_usd")} for label in ("a", "b")}
    running = {label: {unit: [] for unit in ("wall_time_sec", "provider_cost_usd")} for label in ("a", "b")}
    records, seen = [], set()
    for target in bank.get("targets", []):
        ident = _text(target.get("target_id"), "target_id")
        if ident in seen:
            raise ValueError("duplicate bank target_id; repeat units must have explicit unique identifiers")
        seen.add(ident)
        row = {"target_id": ident, "target_count": len(seen)}
        for unit in ("wall_time_sec", "provider_cost_usd"):
            view = {}
            for label in ("a", "b"):
                value = _num(target.get(label, {}).get(unit), f"target {label}.{unit}")
                running[label][unit].append(value)
                marginal = _total(running[label][unit])
                build_key = "build_" + unit
                view[label] = {"current_target_marginal": value, "existing_bank_cumulative": marginal,
                               "from_zero_cumulative": _sum([builds[label][build_key], marginal["complete_total"]])}
            for scenario, key in (("existing_bank", "existing_bank_cumulative"), ("from_zero", "from_zero_cumulative")):
                totals = [view[label][key]["complete_total"] if scenario == "existing_bank" else view[label][key] for label in ("a", "b")]
                view[f"{scenario}_a_no_greater"] = totals[0] <= totals[1] if all(v is not None for v in totals) else None
            row[unit] = view
        records.append(row)
    crossings = {}
    for unit in ("wall_time_sec", "provider_cost_usd"):
        for scenario in ("existing_bank", "from_zero"):
            values = [r[unit][f"{scenario}_a_no_greater"] for r in records]
            crossings[f"{scenario}_{unit}"] = {
                "first_observed_no_greater_count": next((i + 1 for i, v in enumerate(values) if v is True), None),
                "no_greater_through_last_observed_target_from": next((i + 1 for i, v in enumerate(values) if v is True and all(x is True for x in values[i:])), None),
                "all_prefix_costs_known": bool(values) and None not in values,
            }
    return {"build_costs": builds, "assigned_targets": len(records), "records": records, "crossings": crossings,
            "target_order_authority": bank["target_order_authority"], "marginal_cost_scope": bank["marginal_cost_scope"],
            "interpretation": "Existing-bank marginal and from-zero totals are separate; construction charged once. Crossings apply only to the listed target order, never unobserved future tasks. Seconds and USD are not added."}


def analyze_cost_document(document: dict) -> dict:
    if document.get("schema_version") != SCHEMA:
        raise ValueError("unsupported cost input schema")
    provenance = _verify_provenance(document)
    grid = _grid(document.get("projection_grid", list(DEFAULT_GRID)))
    result = {"analysis_schema": "atsolver-rebuttal-cost-analysis-v1", "provenance": provenance,
              "input_context": {key: document[key] for key in (
                  "protocol_sha256", "run_kind", "study_kind", "rhs_count", "arm_a", "arm_b", "rmw_unavailable_reason",
                  "historical_excluded_counts", "historical_infrastructure_runs_retained",
                  "condition_a", "condition_b", "historical_import_audit", "preparation_status",
                  "evaluation_cost_scope",
              ) if key in document},
              "definitions": {
                  "search": "Complete declared search wall; API latency is already inside it and is never added again.",
                  "provider_cost": "Keep the source fee basis: token/price-derived provider costs are estimates, not invoices. Historical adapters do not fill actual-billing fields from modeled fees.",
                  "fresh": "S + N * verified fresh deployment; N counts additional deployments after search.",
                  "persistent": "S + new prepared-state cost + K * (solve + verify); constant-RHS-cost projection only.",
                  "unknown": "Null is unknown, not zero. No complete totals from incomplete components.",
                  "aggregation": "Pairwise costs and crossovers, not crossover of aggregate medians. No inference of statistical significance.",
              }}
    if "break_even_pairs" in document:
        result["break_even"] = analyze_break_even(document["break_even_pairs"], grid)
    if "rmw" in document:
        result["rmw"] = analyze_rmw(document["rmw"])
    if "bank_reuse" in document:
        result["bank_reuse"] = analyze_bank_reuse(document["bank_reuse"])
    if not any(k in result for k in ("break_even", "rmw", "bank_reuse")):
        raise ValueError("input contains no supported analysis section")
    return result


def _read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _verified_replay_timing(summary: dict, rows: list[dict], rhs_count: int) -> dict:
    """Median of each measured lifecycle sum; never a sum of phase medians."""
    result = {"evidence": "independent_replay", "rhs_count": rhs_count,
              "fresh_verified_deployment_time_sec": None,
              "preprocess_setup_time_sec": None, "solve_verify_time_sec": None}
    if summary["status"] == "stable":
        measured = [row for row in rows if not row["warmup"]]
        groups = {"fresh_verified_deployment_time_sec": PHASES,
                  "preprocess_setup_time_sec": PHASES[:2], "solve_verify_time_sec": PHASES[2:]}
        for target, fields in groups.items():
            result[target] = statistics.median(math.fsum(row[field] for field in fields) for row in measured)
    return result


def _audit_task01_sources(manifest: dict, tasks: list[dict], replays: list[dict]) -> None:
    """Use the runtime's inner-ledger checks even when summarize was skipped."""
    from agentic_solver.cli.run_rebuttal_six_slot import common_row, validate_replay_row, validate_search_row
    from agentic_solver.formal_protocol.schemas import FormalWorkload

    workloads = {row["workload_id"]: FormalWorkload.model_validate(row) for row in manifest["workloads"]}
    bound = {}
    for row in tasks:
        key = (row["workload_id"], row["repetition"], row["arm"])
        if key[0] not in workloads or key in bound:
            raise ValueError("duplicate or unassigned Task 01 source search")
        if row["status"] == "completed":
            validate_search_row(row, manifest, workloads[key[0]], key[1], key[2], manifest["run_kind"])
        bound[key] = row
    for row in replays:
        key = (row["workload_id"], row["repetition"], row["arm"])
        search = bound.get(key)
        if search is None or search.get("status") != "completed":
            raise ValueError("Task 01 replay lacks a completed bound search")
        validate_replay_row(row, dict(
            common_row(manifest, workloads[key[0]], key[1], key[2], manifest["run_kind"]),
            selected_action_sha256=search["selected_action_sha256"],
            repeat_index=row["repeat_index"], warmup=row["repeat_index"] == 0))


def import_task01(run_dir: Path, *, arm_a: str = "atsolver_full", arm_b: str = "tried_list",
                  persistent_rhs_assumption: str | None = None) -> dict:
    """Bind actual Task 01 ledgers and 1+5 replays, leaving incomplete costs null.

    RMW is intentionally not invented here: Task 01 has no frozen RMW cutoff.
    Fresh lifecycle medians are medians of per-replay sums, not sums of medians.
    """
    from agentic_solver.formal_protocol.rebuttal_analysis import ARMS, analyze_task01

    if arm_a not in ARMS or arm_b not in ARMS or arm_a == arm_b:
        raise ValueError("select two different Task 01 arms")
    paths = [run_dir / "manifest.json"]
    task_paths = sorted((run_dir / "tasks").glob("*/search.json"))
    replay_paths = sorted(p for p in (run_dir / "tasks").glob("*/replay-*.json") if ".started." not in p.name)
    paths.extend(task_paths + replay_paths)
    manifest = _read_json(paths[0])
    tasks, replays = [_read_json(p) for p in task_paths], [_read_json(p) for p in replay_paths]
    _audit_task01_sources(manifest, tasks, replays)
    audited = analyze_task01(manifest, tasks, replays, bootstrap_samples=0)
    record_by_key = {(r["workload_id"], r["repetition"], r["arm"]): r for r in audited["run_records"]}
    replay_by_key = defaultdict(list)
    for replay in replays:
        replay_by_key[(replay["workload_id"], replay["repetition"], replay["arm"])].append(replay)
        if replay["warmup"] != (replay["repeat_index"] == 0) or replay["repeat_index"] not in range(6):
            raise ValueError("Task 01 replay index must be warmup 0, measurements 1 through 5")
    pairs = []
    for workload in manifest["workloads"]:
        wid = workload.get("workload_id", workload.get("id"))
        for rep in manifest["repetitions"]:
            pair = {"pair_id": f"{wid}::rep{rep}", "matrix_id": wid}
            for label, arm in (("a", arm_a), ("b", arm_b)):
                key = (wid, rep, arm)
                data = record_by_key[key]
                search = data["search"] or {}
                accepted = search.get("accepted")
                item = {"arm": arm, "outcome": "unknown" if accepted is None else "accepted" if accepted else "failed",
                        "search_wall_time_sec": search.get("search_wall_time_sec"),
                        "search_scope": "input_preparation_plus_isolated_online_search",
                        "provider_cost_usd": search.get("provider_cost_usd"),
                        "selected_action_sha256": search.get("selected_action_sha256"),
                        "timing": _verified_replay_timing(data["replay"], replay_by_key[key], 1)}
                pair[label] = item
            if persistent_rhs_assumption:
                pair["persistent_setup"] = {"same_operator": True, "rhs_cost_assumption": persistent_rhs_assumption,
                                             "retained_after_search": {"a": False, "b": False}}
            pairs.append(pair)
    return {"schema_version": SCHEMA, "provenance": {"kind": "measured_records", "source_files": [source_file(p) for p in paths]},
            "protocol_sha256": manifest["protocol_sha256"], "run_kind": manifest["run_kind"],
            "arm_a": arm_a, "arm_b": arm_b, "break_even_pairs": pairs,
            "rmw_unavailable_reason": "Task 01 manifest has no frozen restricted-work cutoff; do not reuse a historical cutoff silently."}


def import_matched(run_dir: Path, *, rhs_count: int, arm_a: str, arm_b: str,
                   persistent_rhs_assumption: str | None = None) -> dict:
    """Import one assigned K stratum of the actual matched-space campaign.

    All ledger/replay records are audited before selecting a K; an omitted arm
    remains unknown. In regime M the fresh-deployment unit is the *entire*
    selected K-RHS batch. Dividing its solve time by K is not a new observation
    and is never used for persistent-RHS extrapolation here.
    """
    from agentic_solver.formal_protocol.rebuttal_matched_analysis import analyze_matched

    manifest_path = run_dir / "manifest.json"
    manifest = _read_json(manifest_path)
    if manifest.get("study_kind") not in {"m-presets", "s-parameters"}:
        raise ValueError("matched importer requires an M preset or S parameter campaign")
    if type(rhs_count) is not int or rhs_count < 1:
        raise ValueError("select one positive integer rhs_count")
    if arm_a == arm_b or any(arm not in manifest.get("arms", []) for arm in (arm_a, arm_b)):
        raise ValueError("select two different manifest-assigned matched arms")
    is_m = manifest["study_kind"] == "m-presets"
    if is_m and persistent_rhs_assumption is not None:
        raise ValueError("M costs are complete batches; no constant-RHS projection from total solve divided by K")
    if not is_m and rhs_count != 1:
        raise ValueError("the S parameter study requires rhs_count=1")
    task_paths = sorted((run_dir / "tasks").glob("*/search.json"))
    replay_paths = sorted(p for p in (run_dir / "tasks").glob("*/replay-*.json") if ".started." not in p.name)
    tasks, replays = [_read_json(path) for path in task_paths], [_read_json(path) for path in replay_paths]
    audited = analyze_matched(manifest, tasks, replays, bootstrap_samples=0)
    selected_workloads = [w for w in manifest["workloads"] if w["contract"]["rhs_count"] == rhs_count]
    if not selected_workloads:
        raise ValueError("requested rhs_count is not assigned in the manifest")
    record_by_key = {(r["workload_id"], r["repetition"], r["arm"]): r for r in audited["records"]}
    replay_by_key = defaultdict(list)
    for replay in replays:
        replay_by_key[(replay["workload_id"], replay["repetition"], replay["arm"])].append(replay)
    pairs = []
    for workload in selected_workloads:
        wid = workload["workload_id"]
        # Within a chosen K, workload identity is the matrix pairing unit.
        # Other K values are not added as additional independent matrices.
        for rep in manifest["repetitions"]:
            pair = {"pair_id": f"{wid}::rep{rep}", "matrix_id": wid}
            for label, arm in (("a", arm_a), ("b", arm_b)):
                key = (wid, rep, arm)
                data = record_by_key[key]
                search = data["search"] or {}
                accepted = search.get("accepted")
                pair[label] = {
                    "arm": arm, "outcome": "unknown" if accepted is None else "accepted" if accepted else "failed",
                    "search_wall_time_sec": search.get("search_wall_time_sec"),
                    "search_scope": manifest["definitions"]["search"],
                    "provider_cost_usd": search.get("provider_cost_usd"),
                    "selected_action_sha256": search.get("selected_action_sha256"),
                    "timing": _verified_replay_timing(data["replay"], replay_by_key[key], rhs_count),
                }
            if persistent_rhs_assumption is not None:
                pair["persistent_setup"] = {"same_operator": True, "rhs_cost_assumption": persistent_rhs_assumption,
                                             "retained_after_search": {"a": False, "b": False}}
            pairs.append(pair)
    return {
        "schema_version": SCHEMA,
        "provenance": {"kind": "measured_records", "source_files": [source_file(path) for path in [manifest_path, *task_paths, *replay_paths]]},
        "protocol_sha256": manifest["protocol_sha256"], "run_kind": manifest["run_kind"],
        "study_kind": manifest["study_kind"], "rhs_count": rhs_count, "arm_a": arm_a, "arm_b": arm_b,
        "break_even_pairs": pairs,
        "rmw_unavailable_reason": "Matched-space manifest has no frozen RMW cutoff; no historical cutoff is invented or imported.",
    }


def import_generalization(run_dir: Path, *, arm_a: str, arm_b: str,
                          persistent_rhs_assumption: str | None = None) -> dict:
    """Import Task 7A/7B with the same identity checks as its result analysis.

    Reference-recipe evaluations and independent replays are evaluation work,
    not an extra charge on an already input-inclusive online-search timer.
    All assigned targets, including absent and failed searches, stay in the
    report. Bank construction is not inferred from per-target retrieval time.
    """
    from agentic_solver.cli import run_rebuttal_generalization as cli
    from agentic_solver.formal_protocol.rebuttal_generalization_analysis import analyze

    manifest_path = run_dir / "manifest.json"
    manifest = _read_json(manifest_path)
    cli.validate_plan({k: v for k, v in manifest.items() if k != "run_kind"}, frozen=True)
    if arm_a == arm_b or any(arm not in manifest["arms"] for arm in (arm_a, arm_b)):
        raise ValueError("select two different manifest-assigned Task 7 arms")
    audited = analyze(manifest, run_dir)
    task_paths = sorted((run_dir / "tasks").glob("*/search.json"))
    replay_paths = sorted(p for p in (run_dir / "tasks").glob("*/replay-*.json")
                          if ".started." not in p.name)
    reference_paths = sorted(p for p in (run_dir / "references").glob("*/replay-*.json")
                             if ".started." not in p.name)
    records = {(r["workload_id"], r["repetition"], r["arm"]): r for r in audited["records"]}
    replay_by_key = defaultdict(list)
    for path in replay_paths:
        row = _read_json(path)
        replay_by_key[(row["workload_id"], row["repetition"], row["arm"])].append(row)
    pairs = []
    assigned = sorted({(r["workload_id"], r["repetition"]) for r in audited["records"]})
    for wid, rep in assigned:
        pair = {"pair_id": f"{wid}::rep{rep}", "matrix_id": wid}
        for label, arm in (("a", arm_a), ("b", arm_b)):
            key = wid, rep, arm
            data = records[key]
            search = data["search"] or {}
            accepted = search.get("accepted")
            pair[label] = {
                "arm": arm,
                "outcome": "unknown" if accepted is None else "accepted" if accepted else "failed",
                "search_wall_time_sec": search.get("search_wall_time_sec"),
                "search_scope": manifest["definitions"]["search"],
                "provider_cost_usd": search.get("provider_cost_usd"),
                "selected_action_sha256": search.get("selected_action_sha256"),
                "timing": _verified_replay_timing(data["replay"], replay_by_key[key], 1),
            }
        if persistent_rhs_assumption is not None:
            pair["persistent_setup"] = {
                "same_operator": True, "rhs_cost_assumption": persistent_rhs_assumption,
                "retained_after_search": {"a": False, "b": False},
            }
        pairs.append(pair)
    return {
        "schema_version": SCHEMA,
        "provenance": {"kind": "measured_records", "source_files": [source_file(p) for p in
                       [manifest_path, *task_paths, *replay_paths, *reference_paths]]},
        "protocol_sha256": manifest["protocol_sha256"], "run_kind": manifest["run_kind"],
        "study_kind": "generalization_" + manifest["study_kind"], "rhs_count": 1,
        "arm_a": arm_a, "arm_b": arm_b, "break_even_pairs": pairs,
        "rmw_unavailable_reason": "Task 7 has no frozen RMW cutoff; no historical cutoff is invented.",
        "evaluation_cost_scope": {
            "selected_configuration_replay_records": len(replay_paths),
            "reference_recipe_records": len(reference_paths),
            "selected_configuration_replay_work": _recorded_evaluation_work(replay_paths),
            "reference_recipe_work": _recorded_evaluation_work(reference_paths),
            "excluded_from_online_search_cost": True,
            "interpretation": "Independent replays/reference trials are research evaluation work. Online input preparation already includes required retrieval; do not add it again. No complete donor-bank construction cost is inferred.",
        },
    }


def _recorded_evaluation_work(paths: list[Path]) -> dict:
    """Add actual recorded evaluation executions, including warmups/failures.

    This is a ledger subtotal, not an estimate for absent evaluations and not
    end-to-end campaign elapsed time. Missing phases stay missing.
    """
    rows = [_read_json(p) for p in paths]
    values = [_sum([_num(row.get(phase), phase) for phase in PHASES]) for row in rows]
    return {"recorded_executions": len(rows),
            "warmup_executions": sum(row.get("warmup") is True for row in rows),
            "recorded_numerical_lifecycle_sec": _total(values),
            "scope": "Recorded numerical evaluation phases including verification, warmups and failures; missing/unrun evaluations are not estimated. Not full campaign elapsed time."}


def _csv_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    if not rows:
        raise ValueError(f"empty CSV: {path}")
    return rows


def _csv_num(value: str | None, name: str) -> float | None:
    if value in (None, "", "None", "null"):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name}: invalid numeric CSV field") from exc
    return _num(parsed, name)


def _csv_bool(value: str | None, name: str) -> bool:
    if value in ("True", "true", "1"):
        return True
    if value in ("False", "false", "0"):
        return False
    raise ValueError(f"{name}: missing/invalid boolean")


def _archive_rows(path: Path) -> list[dict]:
    """Read the published E1 JSONL or E5 CSV export without changing it."""
    if path.suffix.lower() == ".csv":
        return _csv_rows(path)
    with path.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if not rows or any(not isinstance(row, dict) for row in rows):
        raise ValueError("archive input must contain nonempty object records")
    return rows


def _archive_bool(value: Any, name: str) -> bool:
    return value if isinstance(value, bool) else _csv_bool(value, name)


def _archive_num(value: Any, name: str) -> float | None:
    return _csv_num(value, name) if isinstance(value, str) else _num(value, name)


def _archive_identity(task_id: str) -> tuple[str, str, str, str, int]:
    # This is the actual E1/E5 export schema, not anonymous cross-file pairing.
    parts = _text(task_id, "task_id").split("--")
    if len(parts) != 7 or parts[0] not in {"E1", "E2", "E3", "E5"} or not parts[-1].startswith("r"):
        raise ValueError("unsupported historical task_id schema; expected seven-field study IDs")
    repetition = int(parts[-1][1:])
    if repetition < 0:
        raise ValueError("negative historical repetition")
    return parts[0], parts[1], parts[2], parts[3] + "_" + parts[4], repetition


def _archive_setting_signature(setting: dict) -> tuple[dict, dict]:
    workload = setting.get("workload", setting)
    contract = dict(workload["contract"])
    contract.pop("contract_id", None)
    if contract.get("rhs_count") != 1 or contract.get("regime") != "S":
        raise ValueError("historical E1/E5 import supports single-RHS S records only")
    binding = {key: workload.get(key) for key in ("case_specs", "rhs_seeds", "rhs_provenance_sha256s")}
    if not binding["case_specs"]:
        raise ValueError("historical settings must bind the matrix/RHS source")
    if not isinstance(setting.get("provider"), dict):
        raise ValueError("historical settings must identify the provider/model version")
    binding["provider"] = setting["provider"]
    binding["shared_inputs"] = {key: setting.get(key) for key in (
        "image_condition", "knowledge_top_k", "renderer_bins", "renderer_resolution",
        "optimization_objective", "native_backend_versions")}
    if (setting.get("retiming_warmup_repeats"), setting.get("retiming_measured_repeats")) != (1, 5):
        raise ValueError("historical importer requires declared one warmup plus five measured replays")
    return contract, binding


def _archive_replay_timing(run: dict | None, rows: list[dict]) -> tuple[dict, list[str]]:
    timing = {"evidence": "independent_replay", "rhs_count": 1,
              "fresh_verified_deployment_time_sec": None,
              "preprocess_setup_time_sec": None, "solve_verify_time_sec": None}
    if not run or not _archive_bool(run.get("search_satisfied"), "search_satisfied"):
        if rows:
            raise ValueError("historical replay has no accepted selected search configuration")
        return timing, ["no accepted selected configuration"]
    selected = _text(run.get("selected_action_sha256"), "selected_action_sha256")
    indices = []
    for row in rows:
        _, matrix, _, _, _ = _archive_identity(run["task_id"])
        # These exports launch one campaign per outer r0/r1/r2 task. The
        # within-campaign source_repetition is 0, not that outer model repeat.
        if row.get("workload_id") != matrix or int(row.get("source_repetition", -1)) != 0:
            raise ValueError("historical replay matrix/local repetition binding differs")
        if row.get("selected_proposal_sha256s") != selected:
            raise ValueError("historical replay selected-action binding differs")
        if str(row.get("selected_strategy_length")) != "1":
            raise ValueError("historical selected strategy must contain one action")
        if row.get("campaign_id") != run.get("campaign_id"):
            raise ValueError("historical replay campaign identity differs")
        index = int(row["retime_repetition"])
        if _archive_bool(row.get("is_warmup"), "is_warmup") != (index == -1):
            raise ValueError("historical replay warmup/index mismatch")
        indices.append(index)
    if len(indices) != len(set(indices)) or any(i not in range(-1, 5) for i in indices):
        raise ValueError("duplicate or out-of-range historical replay index")
    if sorted(indices) != list(range(-1, 5)):
        return timing, ["incomplete one-warmup/five-measurement replay ledger"]
    if any(not _archive_bool(row.get(key), key) for row in rows for key in ("accepted", "satisfied")):
        return timing, ["selected configuration is not stable across archived replays"]
    measured = [row for row in rows if not _archive_bool(row["is_warmup"], "is_warmup")]
    groups = {"fresh_verified_deployment_time_sec": PHASES,
              "preprocess_setup_time_sec": PHASES[:2], "solve_verify_time_sec": PHASES[2:]}
    missing = []
    for target, fields in groups.items():
        values = [_sum([_archive_num(row.get(field), field) for field in fields]) for row in measured]
        if all(value is not None for value in values):
            timing[target] = statistics.median(values)
        else:
            missing.append("missing measured phases for " + target)
    return timing, missing


def import_historical_archive(runs_path: Path, replays_path: Path, settings_path: Path, *,
                              experiment: str, arm_a: str, arm_b: str,
                              condition_a: str, condition_b: str,
                              search_scope: str = "unverified",
                              scope_evidence: Path | None = None) -> dict:
    """Import real E1/E5 per-task exports; no guessed timer boundaries or fees.

    Settings define the assigned population, including missing runs. An explicit
    source document must justify the timer scope before full search is available.
    Archived modeled API fees are retained separately, never relabeled billed USD.
    """
    scopes = {"unverified", "configuration_includes_input", "configuration_excludes_input"}
    if experiment not in {"E1", "E5"} or search_scope not in scopes:
        raise ValueError("unsupported historical experiment or search scope")
    if (arm_a, condition_a) == (arm_b, condition_b):
        raise ValueError("select two different historical arm/condition combinations")
    if search_scope != "unverified" and scope_evidence is None:
        raise ValueError("verified search scope requires a source evidence file")
    paths = [runs_path, replays_path, settings_path] + ([scope_evidence] if scope_evidence else [])
    sources = {source_file(path)["path"]: source_file(path) for path in paths}
    settings, runs, replays = _archive_rows(settings_path), _archive_rows(runs_path), _archive_rows(replays_path)
    selected = {"a": (arm_a, condition_a), "b": (arm_b, condition_b)}
    assigned, settings_by_id, run_by_id, replay_by_id = {}, {}, {}, defaultdict(list)
    for setting in settings:
        tid = setting["task_id"]
        exp, matrix, arm, condition, repetition = _archive_identity(tid)
        if exp != experiment or (arm, condition) not in selected.values():
            continue
        if tid in settings_by_id:
            raise ValueError("duplicate historical assigned task")
        _archive_setting_signature(setting)
        settings_by_id[tid] = setting
        key = (matrix, repetition)
        label = next(label for label, value in selected.items() if value == (arm, condition))
        if label in assigned.setdefault(key, {}):
            raise ValueError("multiple historical assignments for a paired unit")
        assigned[key][label] = tid
    if not assigned or any(set(labels) != {"a", "b"} for labels in assigned.values()):
        raise ValueError("historical settings must assign both arms to every paired unit")
    for run in runs:
        if run.get("task_id") not in settings_by_id:
            exp, _, arm, condition, _ = _archive_identity(run["task_id"])
            if exp == experiment and (arm, condition) in selected.values():
                raise ValueError("historical run is missing from assigned settings")
            continue
        tid = run["task_id"]
        if tid in run_by_id:
            raise ValueError("duplicate historical run")
        exp, matrix, arm, condition, repetition = _archive_identity(tid)
        if (run.get("experiment"), run.get("matrix_id"), run.get("arm"), run.get("condition"), int(run["repetition"])) != (exp, matrix, arm, condition, repetition):
            raise ValueError("historical run metadata contradicts task identity")
        run_by_id[tid] = run
    for row in replays:
        if row.get("task_id") in settings_by_id:
            replay_by_id[row["task_id"]].append(row)
    pairs, missing, observed = [], [], []
    for (matrix, repetition), tids in assigned.items():
        if _archive_setting_signature(settings_by_id[tids["a"]]) != _archive_setting_signature(settings_by_id[tids["b"]]):
            raise ValueError("historical paired matrix/RHS, resource contract, or backend version differs")
        pair = {"pair_id": f"{matrix}::rep{repetition}", "matrix_id": matrix}
        for label, tid in tids.items():
            run = run_by_id.get(tid)
            outcome, search = "unknown", None
            if run:
                valid = (_archive_bool(run.get("search_complete"), "search_complete")
                         and not _archive_bool(run.get("infrastructure_failure"), "infrastructure_failure")
                         and _archive_bool(run.get("applicable"), "applicable"))
                if valid:
                    outcome = "accepted" if _archive_bool(run.get("search_satisfied"), "search_satisfied") else "failed"
                outer = _archive_num(run.get("configuration_wall_time_sec"), "configuration wall")
                preparation = _archive_num(run.get("context_preparation_time_sec"), "context preparation")
                if search_scope == "configuration_includes_input":
                    search = outer
                elif search_scope == "configuration_excludes_input":
                    search = _sum([outer, preparation])
                observed.append({"task_id": tid, "configuration_wall_time_sec": outer,
                                 "context_preparation_time_sec": preparation,
                                 "worker_search_wall_time_sec": _archive_num(run.get("search_wall_time_sec"), "worker search"),
                                 "provider_modeled_cost_usd": _archive_num(run.get("provider_modeled_cost_usd"), "modeled fee"),
                                 "provider_fee_basis": run.get("provider_fee_basis"),
                                 "provider_latency_sec": _archive_num(run.get("provider_latency_sec"), "API latency")})
            timing, gaps = _archive_replay_timing(run, replay_by_id[tid])
            if search is None:
                gaps.append("full input-inclusive search timer unavailable or scope unverified")
            gaps.append("actual billed provider cost not supplied by this archive adapter")
            if outcome == "unknown":
                gaps.append("missing/incomplete/infrastructure/not-applicable search")
            missing.append({"task_id": tid, "missing_or_unverified": gaps})
            pair[label] = {"task_id": tid, "outcome": outcome,
                           "search_scope": ("unverified_historical_configuration_timer" if search_scope == "unverified"
                                            else "verified_input_preparation_plus_historical_configuration_search"),
                           "search_wall_time_sec": search, "provider_cost_usd": None,
                           "selected_action_sha256": run.get("selected_action_sha256") if run else None,
                           "timing": timing}
        pairs.append(pair)
    return {"schema_version": SCHEMA,
            "provenance": {"kind": "measured_records", "source_files": list(sources.values())},
            "study_kind": "historical-" + experiment, "arm_a": arm_a, "arm_b": arm_b,
            "condition_a": condition_a, "condition_b": condition_b,
            "historical_import_audit": {"search_scope_choice": search_scope,
                "scope_evidence": str(scope_evidence.resolve()) if scope_evidence else None,
                "assigned_pairs": len(pairs), "observed_fields": observed, "missing_fields": missing,
                "fee_scope": "archived modeled fees are descriptive; provider_cost_usd remains unknown",
                "pair_order": "source settings order; not verified service order"},
            "break_even_pairs": pairs}


def prepare_e5_bank_ledger(archive_path: Path) -> dict:
    """Build a real-target, source-bound editable ledger; never invent bank costs."""
    document = _read_json(archive_path)
    provenance = _verify_provenance(document)
    if document.get("schema_version") != SCHEMA or document.get("study_kind") != "historical-E5":
        raise ValueError("bank preparation requires the normalized historical E5 import")
    analyze_cost_document(document)
    sources = provenance["source_files"] + [source_file(archive_path)]
    targets = []
    for pair in document["break_even_pairs"]:
        target = {"target_id": pair["pair_id"], "matrix_id": pair["matrix_id"]}
        for label in ("a", "b"):
            arm = pair[label]
            deploy = arm["timing"]["fresh_verified_deployment_time_sec"] if arm["outcome"] == "accepted" else None
            target[label] = {"wall_time_sec": _sum([arm["search_wall_time_sec"], deploy]),
                             "provider_cost_usd": arm["provider_cost_usd"], "task_id": arm["task_id"]}
        targets.append(target)
    return {"schema_version": SCHEMA,
            "provenance": {"kind": "measured_records", "source_files": sources},
            "study_kind": "historical-E5-bank-preparation",
            "arm_a": document["arm_a"], "arm_b": document["arm_b"],
            "condition_a": document["condition_a"], "condition_b": document["condition_b"],
            "preparation_status": "incomplete: fill evidenced build costs and target order; do not replace unknowns with zero",
            "bank_reuse": {"target_order_authority": None,
                "marginal_cost_scope": "input-inclusive search plus one additional fresh verified deployment; bank construction excluded",
                "a": {"build_wall_time_sec": None, "build_provider_cost_usd": None},
                "b": {"build_wall_time_sec": None, "build_provider_cost_usd": None},
                "targets": targets},
            "required_evidence": ["source-linked build times and actual fees for each method, including documented zero operations",
                                  "explicit target service order and its authority; source ordering is not execution chronology",
                                  "resolve missing full-search/replay costs without copying modeled fees into actual billed fields"]}


def import_original_rmw(paths: list[Path], *, arm_a: str, arm_b: str) -> dict:
    """Import original private_run_metrics.csv with explicit matrix identities.

    No public anonymous IDs are paired across separately generated files.  The
    original stored endpoint and cutoff are preserved, including infrastructure
    failures if the original accounting included them.
    """
    if not paths or arm_a == arm_b:
        raise ValueError("provide source CSV(s) and two different arms")
    groups, horizons, bindings = {}, set(), []
    excluded = Counter()
    for path in paths:
        bindings.append(source_file(path))
        for row in _csv_rows(path):
            if row.get("arm_id") not in {arm_a, arm_b}:
                continue
            if not _csv_bool(row.get("applicable"), "applicable"):
                excluded["not_applicable"] += 1
                continue
            wid = _text(row.get("workload_id"), "private workload_id (anonymous IDs are insufficient)")
            matrix = _text(row.get("matrix_group_id"), "matrix_group_id")
            rep = _text(row.get("provider_repetition_label") or row.get("repetition"), "repetition")
            within = _text(row.get("repetition"), "within-campaign repetition")
            key = (wid, rep, within)
            arm = row["arm_id"]
            if arm in groups.setdefault(key, {}):
                raise ValueError("duplicate historical unit/arm; provide non-overlapping files")
            horizon = _csv_num(row.get("restricted_trusted_work_horizon_sec"), "original cutoff")
            if horizon is None or horizon <= 0:
                raise ValueError("historical record has no positive original cutoff")
            horizons.add(horizon)
            groups[key][arm] = {"matrix_id": matrix,
                               "accepted": _csv_bool(row.get("first_acceptance_observed"), "first acceptance"),
                               "first_acceptance_work_sec": _csv_num(row.get("trusted_work_to_first_acceptance_sec"), "raw work"),
                               "restricted_work_sec": _csv_num(row.get("restricted_trusted_work_to_first_acceptance_sec"), "restricted work"),
                               "analysis_stratum": _text(row.get("analysis_stratum"), "analysis_stratum"),
                               "protocol_sha256": _text(row.get("protocol_sha256"), "protocol_sha256"),
                               "infrastructure_failure": _csv_bool(row.get("infrastructure_failure"), "infrastructure failure")}
    if len(horizons) != 1 or not groups:
        raise ValueError("RMW import requires one common recorded original horizon and nonempty pairs")
    pairs = []
    for key, arms in sorted(groups.items()):
        if set(arms) != {arm_a, arm_b}:
            raise ValueError("unpaired historical population; do not silently complete-case filter")
        a, b = arms[arm_a], arms[arm_b]
        if a["matrix_id"] != b["matrix_id"] or a["analysis_stratum"] != b["analysis_stratum"]:
            raise ValueError("historical pair matrix/contract stratum differs")
        pairs.append({"pair_id": "::".join(key), "matrix_id": a["matrix_id"], "a": a, "b": b})
    return {"schema_version": SCHEMA, "provenance": {"kind": "measured_records", "source_files": bindings},
            "arm_a": arm_a, "arm_b": arm_b, "historical_excluded_counts": dict(excluded),
            "historical_infrastructure_runs_retained": sum(p[s]["infrastructure_failure"] for p in pairs for s in ("a", "b")),
            "rmw": {"horizon_sec": horizons.pop(), "mode": "recorded_original_endpoint",
                    "horizon_authority": "original restricted_trusted_work_horizon_sec in hashed CSV records",
                    "censoring_rule": "min_work_horizon_else_horizon", "pairs": pairs}}


def audit_e5_donor(probes_path: Path, replays_path: Path, *, expected_donors: int = 32,
                   expected_recipes: int = 6) -> dict:
    """Audit actual donor archive counts and additive numerical work only.

    Summed worker times are not a measured bank construction wall time.  Replay
    validation costs and initial probes are reported separately.
    """
    probes, replays = _csv_rows(probes_path), _csv_rows(replays_path)
    by_key, recipes, portfolios, replay_groups = {}, defaultdict(set), defaultdict(set), defaultdict(list)
    for row in probes:
        if row.get("split") != "donor":
            raise ValueError("non-donor row in donor build audit (held-out oracle probes forbidden)")
        key = (_text(row.get("workload_id"), "workload_id"), _text(row.get("recipe_id"), "recipe_id"))
        if key in by_key:
            raise ValueError("duplicate donor probe key")
        by_key[key] = row
        recipes[key[0]].add(key[1])
        portfolios[key[0]].add(_text(row.get("arm"), "probe arm"))
        _csv_bool(row.get("online_accepted"), "online_accepted")
    if len(recipes) != expected_donors or any(len(v) != expected_recipes for v in recipes.values()):
        raise ValueError("donor/probe cardinality differs from the requested audited design")
    # A fixed arm can instantiate PCG or FGMRES according to the donor's
    # admissibility. Exact recipe IDs therefore legitimately differ by donor.
    if any(len(v) != expected_recipes for v in portfolios.values()) or len({tuple(sorted(v)) for v in portfolios.values()}) != 1:
        raise ValueError("donors do not share the same fixed-arm portfolio")
    for row in replays:
        if row.get("split") != "donor":
            raise ValueError("non-donor replay")
        key = (row.get("workload_id"), row.get("recipe_id"))
        if key not in by_key or not _csv_bool(by_key[key]["online_accepted"], "online_accepted"):
            raise ValueError("replay is not bound to an initially accepted donor probe")
        if row.get("arm") != by_key[key]["arm"]:
            raise ValueError("donor replay arm differs from its bound probe")
        replay_groups[key].append(row)
        _csv_bool(row.get("accepted"), "replay accepted")
    for key, probe in by_key.items():
        rows = replay_groups[key]
        expected = _csv_bool(probe["online_accepted"], "online_accepted")
        indices = []
        for row in rows:
            index = int(row["retime_repetition"])
            if _csv_bool(row.get("is_warmup"), "is_warmup") != (index == -1):
                raise ValueError("donor warmup index mismatch")
            indices.append(index)
        if sorted(indices) != ([-1, 0, 1, 2, 3, 4] if expected else []):
            raise ValueError("donor replay ledger must contain exactly one warmup plus five measurements for each initially accepted probe")
    def costs(rows: list[dict], prefix: str) -> dict:
        phase_values = {field: [_csv_num(row.get(prefix + field), field) for row in rows] for field in PHASES}
        lifecycle = [_sum([phase_values[f][i] for f in PHASES]) for i in range(len(rows))]
        return {"execution_count": len(rows), "phases_sec": {f: _total(v) for f, v in phase_values.items()},
                "numerical_lifecycle_sec": _total(lifecycle),
                "cumulative_worker_wall_sec": _total([_csv_num(row.get(prefix + "action_worker_wall_time_sec"), "worker wall") for row in rows])}
    initial, validation = costs(probes, "online_"), costs(replays, "")
    accepted = sum(_csv_bool(r["online_accepted"], "online_accepted") for r in probes)
    return {"analysis_schema": "atsolver-e5-donor-audit-v1",
            "source_files": [source_file(probes_path), source_file(replays_path)],
            "donors": len(recipes), "recipes_per_donor": expected_recipes,
            "fixed_arm_portfolio": sorted(next(iter(portfolios.values()))),
            "observed_instantiated_recipe_ids": sorted(set().union(*recipes.values())),
            "initial_accepted_configurations": accepted, "initial_failed_configurations": len(probes) - accepted,
            "initial_probe_costs": initial, "archive_validation_replay_costs": validation,
            "actual_recorded_numeric_execution_count": len(probes) + len(replays),
            "archive_recorded_lifecycle_sec": _sum([initial["numerical_lifecycle_sec"]["complete_total"], validation["numerical_lifecycle_sec"]["complete_total"]]),
            "complete_bank_build_wall_time_sec": None, "complete_bank_build_provider_cost_usd": None,
            "unrecorded_or_unbound_complete_cost_terms": ["feature/input preparation outside worker", "experience-card construction", "index construction and I/O", "bank-wide wall time including orchestration", "actual provider usage/pricing if any"],
            "interpretation": "Probe and replay costs are additive numerical work, not complete bank elapsed time. Replays document archive validation, not automatically a necessary card-construction step. No embedding/LLM cost is invented; missing fees are not zero. Retrieval-time costs belong to each target's marginal online cost."}


def example_document() -> dict:
    """A visibly synthetic fixture that covers all three accounting analyses."""
    def arm(search, fresh, initial, marginal):
        return {"outcome": "accepted", "search_scope": "input_preparation_plus_online_search",
                "search_wall_time_sec": search, "provider_cost_usd": None,
                "timing": {"evidence": "independent_replay", "rhs_count": 1,
                           "fresh_verified_deployment_time_sec": fresh,
                           "preprocess_setup_time_sec": initial, "solve_verify_time_sec": marginal}}
    rmw_pairs = []
    for i, (a, b) in enumerate(((2, 4), (3, None), (None, 5), (None, None))):
        rmw_pairs.append({"pair_id": f"synthetic-{i}", "matrix_id": f"synthetic-{i}",
                          "a": {"accepted": a is not None, "first_acceptance_work_sec": a},
                          "b": {"accepted": b is not None, "first_acceptance_work_sec": b}})
    return {"schema_version": SCHEMA, "provenance": {"kind": "synthetic_fixture", "source_files": []},
            "projection_grid": [1, 2, 4, 8, 16],
            "break_even_pairs": [{"pair_id": "synthetic-cost", "matrix_id": "synthetic-cost",
                                  "a": arm(20, 2, 1, 1), "b": arm(4, 4, 2, 2),
                                  "persistent_setup": {"same_operator": True, "rhs_cost_assumption": "Synthetic constant RHS solve cost; not observed batch data",
                                                       "retained_after_search": {"a": False, "b": False}}}],
            "rmw": {"horizon_sec": 10, "horizon_authority": "synthetic fixture cutoff", "mode": "strict_raw_work",
                    "censoring_rule": "min_work_horizon_else_horizon", "pairs": rmw_pairs},
            "bank_reuse": {"target_order_authority": "synthetic fixture order", "marginal_cost_scope": "search plus additional verified deployments; bank excluded",
                           "a": {"build_wall_time_sec": None, "build_provider_cost_usd": None},
                           "b": {"build_wall_time_sec": 0, "build_provider_cost_usd": 0},
                           "targets": [{"target_id": "synthetic-target-1", "a": {"wall_time_sec": 3, "provider_cost_usd": 0.04},
                                        "b": {"wall_time_sec": 7, "provider_cost_usd": 0.03}}]}}
