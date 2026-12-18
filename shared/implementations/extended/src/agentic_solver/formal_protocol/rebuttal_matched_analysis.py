"""Protocol-bound matched-space summaries, stratified by declared RHS count."""
from __future__ import annotations

from collections import Counter, defaultdict
import math
import random

from agentic_solver.cli import run_rebuttal_six_slot as base
from agentic_solver.formal_protocol.rebuttal_analysis import (
    _acceptance_contrast, _arm_summary, _bind_row, _replay_summary,
    _search_record, _timing_contrast,
)
from agentic_solver.formal_protocol.schemas import FormalWorkload
from agentic_solver.formal_protocol.cost_model import summarize_formal_costs


def analyze_matched(manifest, task_rows, replay_rows, *, bootstrap_samples=2000):
    from agentic_solver.cli.run_rebuttal_matched import (
        LLM_ARMS, arm_workload, validate_study_arms, validate_matched_search_row,
    )

    if manifest.get("schema_version") != "atsolver-rebuttal-matched-spaces-v1":
        raise ValueError("Wrong matched-space manifest")
    is_m = manifest["study_kind"] != "s-parameters"
    is_defaults = manifest["study_kind"] == "m-defaults"
    arms = manifest["arms"]
    validate_study_arms(manifest["study_kind"], arms)
    if (manifest["repetitions"] != [0]
            or any(type(rep) is not int for rep in manifest["repetitions"])):
        raise ValueError("Assigned methods/repetitions changed")
    workloads = {w["workload_id"]: FormalWorkload.model_validate(w) for w in manifest["workloads"]}
    if len(workloads) != len(manifest["workloads"]) or not workloads:
        raise ValueError("Empty or duplicate workload population")
    reps = manifest["repetitions"]
    horizon = 3 if is_m else 6
    keys = {(wid, rep, arm) for wid in workloads for rep in reps for arm in arms}
    records, raw_rows = {}, {}

    def bound_key(row):
        key = (row["workload_id"], row["repetition"], row["arm"])
        if type(row["repetition"]) is not int or key not in keys:
            raise ValueError("Unassigned result")
        _bind_row(row, manifest, workloads[key[0]].provenance_sha256s)
        return key

    for row in task_rows:
        key = bound_key(row)
        if key in records:
            raise ValueError("Duplicate search record")
        if row["status"] == "completed":
            isolated = validate_matched_search_row(row, manifest, workloads[key[0]], key[1], key[2], manifest["run_kind"])
            run = isolated.result.run
        assigned = arm_workload(manifest, workloads[key[0]], key[2])
        record = _search_record(row, key, regime="M" if is_m else "S",
                                horizon=assigned.contract.proposal_budget)
        if is_defaults:
            record["assigned_proposal_budget"] = assigned.contract.proposal_budget
            record["budget_matched_to_atsolver"] = key[2] != "exhaustive_defaults"
            if key[2] == "exhaustive_defaults":
                expected_hashes = set(manifest["input_audits"][key[0]]["legal_preset_hashes"].values())
                executed = ({e.action_sha256 for e in run.executions}
                            if row["status"] == "completed" else set())
                record["enumeration_complete"] = (executed == expected_hashes
                                                   if row["status"] == "completed" else None)
                record["planned_configurations"] = len(expected_hashes)
                record["proposed_unique_configurations"] = (len({
                    digest for p in run.proposals for digest in p.proposed_action_sha256s
                }) if row["status"] == "completed" else None)
                record["enumerated_configurations"] = len(executed)
        if record["accepted"] is not None and key[2] not in LLM_ARMS:
            proposals = row["search"]["result"]["run"]["proposals"]
            if any(p.get("proposal_origin") == "live_provider" for p in proposals):
                raise ValueError("Non-LLM control unexpectedly used a live provider")
            record.update(provider_cost_usd=0.0, provider_latency_sec=0.0, input_tokens=0, output_tokens=0)
        record["selected_in_search_deployment_sec"] = None
        record["selected_in_search_verify_sec"] = None
        if record["accepted"]:
            cost = row["search"]["result"]["cost_summary"]
            # Summary fields cannot override the trusted execution ledger.
            verified_cost = summarize_formal_costs(
                run=run,
                accepted_action_sha256=isolated.result.accepted_action_sha256,
                accepted_action_sha256s=isolated.result.accepted_action_sha256s,
                deployment_repetitions=workloads[key[0]].contract.deployment_repetitions,
            )
            for source, target in (("online_selected_deployment_time_sec", "selected_in_search_deployment_sec"),
                                   ("online_selected_verification_time_sec", "selected_in_search_verify_sec")):
                value = cost.get(source)
                if value is not None and (isinstance(value, bool) or not math.isfinite(float(value)) or value < 0):
                    raise ValueError("Invalid selected phase cost")
                expected = getattr(verified_cost, source)
                if ((value is None) != (expected is None)
                        or (value is not None and not math.isclose(value, expected, rel_tol=1e-10, abs_tol=1e-12))):
                    raise ValueError("Selected cost summary disagrees with execution ledger")
                record[target] = value
        records[key], raw_rows[key] = record, row
    replay_by_key = defaultdict(list)
    seen_replays = set()
    for row in replay_rows:
        key = bound_key(row)
        index = row["repeat_index"]
        if type(index) is not int or index not in range(6) or type(row["warmup"]) is not bool or row["warmup"] != (index == 0):
            raise ValueError("Replay index/warmup mismatch")
        if (*key, index) in seen_replays:
            raise ValueError("Duplicate replay record")
        seen_replays.add((*key, index))
        if key not in records or not records[key]["accepted"]:
            raise ValueError("Replay without a completed accepted search")
        expected = dict(base.common_row(manifest, workloads[key[0]], key[1], key[2], manifest["run_kind"]),
                        repeat_index=index, warmup=index == 0,
                        selected_action_sha256=records[key]["selected_action_sha256"])
        base.validate_replay_row(row, expected)
        replay_by_key[key].append(row)
    replays = {key: _replay_summary(replay_by_key[key], records.get(key)) for key in keys}
    groups = {}
    for k in sorted({w.contract.rhs_count for w in workloads.values()}):
        ids = [wid for wid, w in workloads.items() if w.contract.rhs_count == k]
        units = [(wid, rep) for wid in ids for rep in reps]
        rng = random.Random(manifest["order_seed"] + k)
        a = arms[0]
        comparisons = {}
        for b in arms[1:]:
            result = _acceptance_contrast(a, b, units, records, bootstrap_samples, rng)
            if is_defaults:
                result["budget_matched"] = b != "exhaustive_defaults"
                result["interpretation"] = (
                    "Higher-budget enumeration reference; compare measured search cost and deployment gap, not equal-budget superiority"
                    if b == "exhaustive_defaults" else "Same three-slot budget; all parameters fixed")
            result["replay_timing"] = {metric: _timing_contrast(
                a, b, ids, reps, replays, metric, True, bootstrap_samples, rng
            ) for metric in ("solve_time_sec", "deployment_time_sec")}
            if is_defaults and b == "exhaustive_defaults":
                complete_ids = [wid for wid in ids if records.get((wid, 0, b), {}).get("enumeration_complete") is True]
                result["complete_enumeration_workloads"] = complete_ids
                result["complete_enumeration_replay_timing"] = {metric: _timing_contrast(
                    a, b, complete_ids, reps, replays, metric, True, bootstrap_samples, rng
                ) for metric in ("solve_time_sec", "deployment_time_sec")}
                result["replay_timing_scope"] = (
                    "replay_timing retains all jointly stable accepted searches, including incomplete enumeration; "
                    "only complete_enumeration_replay_timing compares against a fully enumerated reference")
            in_search = {}
            for key in keys:
                value = records.get(key, {}).get("selected_in_search_deployment_sec")
                in_search[key] = {"status": "stable" if value is not None and value > 0 else "unavailable",
                                  "medians": {"deployment_time_sec": value}}
            result["in_search_deployment"] = _timing_contrast(
                a, b, ids, reps, in_search, "deployment_time_sec", True, bootstrap_samples, rng)
            result["in_search_deployment"]["measurement_scope"] = "selected batch measured during search, not independent replay"
            result["discordant_workloads"] = {
                "a_only": [list(unit) for unit in units if records.get((*unit, a), {}).get("accepted") is True
                           and records.get((*unit, b), {}).get("accepted") is False],
                "b_only": [list(unit) for unit in units if records.get((*unit, b), {}).get("accepted") is True
                           and records.get((*unit, a), {}).get("accepted") is False],
            }
            comparisons[f"{a}_vs_{b}"] = result
        groups[str(k)] = {
            "matrix_count": len(ids), "assigned_runs_per_arm": len(units),
            "arms": {arm: _arm_summary([records.get((*unit, arm)) for unit in units], horizon=horizon) for arm in arms},
            "contrasts": comparisons,
        }
        if is_defaults:
            for arm in arms:
                summary = groups[str(k)]["arms"][arm]
                summary["assigned_budget_by_workload"] = {
                    wid: arm_workload(manifest, workloads[wid], arm).contract.proposal_budget for wid in ids}
                if arm == "exhaustive_defaults":
                    summary["complete_enumerations"] = sum(
                        records.get((*unit, arm), {}).get("enumeration_complete") is True for unit in units)
                    summary["incomplete_or_unknown_enumerations"] = len(units) - summary["complete_enumerations"]
                    summary["success_at_k_scope"] = "First three enumeration slots only; final acceptance uses the full assigned N-slot run"
    return {
        "analysis_schema": "rebuttal-matched-analysis-v1", "protocol_sha256": manifest["protocol_sha256"],
        "study_kind": manifest["study_kind"], "run_kind": manifest["run_kind"],
        "expected_tasks": len(keys), "recorded_tasks": len(records),
        "completed_tasks": sum(r["accepted"] is not None for r in records.values()),
        "by_rhs_count": groups,
        "replay_status": {arm: dict(Counter(replays[key]["status"] for key in keys if key[2] == arm)) for arm in arms},
        "records": [{"workload_id": key[0], "repetition": key[1], "arm": key[2],
                     "search": records.get(key), "replay": replays[key]} for key in sorted(keys)],
        "definitions": {
            "population": "Report each K separately; K values are repeated workloads on the same matrices, not additional independent matrices.",
            "timing": "Conditional on both methods accepted; one search per matrix and arm, five-replay medians per selected configuration, then geometric mean of paired ratios across matrices.",
            "uncertainty": "Descriptive paired-matrix bootstrap; no between-model-call stability estimate with one repetition; family correlations and multiplicity are not corrected.",
            "missing": "Unrun/infrastructure-error units are unknown, never numerical failures or zero costs.",
            "search": manifest["definitions"]["search"], "priors": manifest["definitions"]["priors"],
        },
    }
