"""Bound Task 7 analysis: missing outcomes remain unknown, never failures."""
from collections import Counter
import random

from agentic_solver.formal_protocol import rebuttal_analysis as stats


def _read_replays(directory, expected, base):
    rows, indices = [], set()
    for path in sorted(directory.glob("replay-*.json")):
        if path.name.endswith(".started.json"):
            continue
        row = base.read_json(path)
        index = row.get("repeat_index")
        if type(index) is not int or index not in range(6) or index in indices or path.name != f"replay-{index}.json":
            raise ValueError("Duplicate, misnamed, or out-of-range replay")
        indices.add(index)
        base.validate_replay_row(row, dict(expected, repeat_index=index, warmup=index == 0))
        rows.append(row)
    return rows


def _reference_summary(plan, output, workloads, cli):
    base = cli.base
    summaries, expected_count, recorded_count = {}, 0, 0
    allowed_dirs = set()
    for wid, workload in workloads.items():
        # Recipes and exact action hashes were frozen before any target search.
        recipes = plan["input_audits"][wid]["knowledge"]["reference_recipe_hashes"]
        summaries[wid] = {"recipes": {}, "threshold_sec": None, "complete": True}
        for name, action_hash in recipes.items():
            tid = base.task_id(wid, 0, name)
            allowed_dirs.add(tid)
            expected = dict(base.common_row(plan, workload, 0, name, plan["run_kind"]), selected_action_sha256=action_hash)
            rows = _read_replays(output / "references" / tid, expected, base)
            expected_count += 6
            recorded_count += len(rows)
            summary = stats._replay_summary(rows, {"accepted": True, "selected_action_sha256": action_hash})
            summaries[wid]["recipes"][name] = summary
            if len(rows) != 6:
                summaries[wid]["complete"] = False
        stable = [s["medians"]["solve_time_sec"] for s in summaries[wid]["recipes"].values() if s["status"] == "stable"]
        if summaries[wid]["complete"] and stable:
            summaries[wid]["best_stable_solve_sec"] = min(stable)
            summaries[wid]["threshold_sec"] = 1.05 * min(stable)
        summaries[wid]["status"] = ("pending" if not summaries[wid]["complete"] else "available" if stable else "no_stable_reference")
    for directory in (output / "references").glob("*"):
        if directory.is_dir() and directory.name not in allowed_dirs:
            raise ValueError("Reference directory outside assigned population")
    return {"reference_complete": recorded_count == expected_count,
            "reference_expected_runs": expected_count, "reference_recorded_runs": recorded_count,
            "reference_results": summaries}


def analyze(plan, output):
    from agentic_solver.cli import run_rebuttal_generalization as cli
    base = cli.base
    tasks = cli.task_order(plan, plan["run_kind"])
    workloads = {w["workload_id"]: cli.FormalWorkload.model_validate(w) for w, _, _ in tasks}
    keys = [(w["workload_id"], rep, arm) for w, rep, arm in tasks]
    records, replays, raw_rows = {}, {}, {}
    allowed_dirs = {base.task_id(*key) for key in keys}
    for directory in (output / "tasks").glob("*"):
        if directory.is_dir() and directory.name not in allowed_dirs:
            raise ValueError("Task directory outside assigned population")
    for key in keys:
        wid, rep, arm = key
        directory = output / "tasks" / base.task_id(*key)
        path = directory / "search.json"
        if path.exists():
            row = base.read_json(path)
            expected = base.common_row(plan, workloads[wid], rep, arm, plan["run_kind"])
            if any(row.get(k) != v for k, v in expected.items()):
                raise ValueError("Search identity/source mismatch")
            if row.get("input_audit") != plan["input_audits"][wid][arm]:
                raise ValueError("Search input audit mismatch")
            if row.get("status") == "completed":
                cli.validate_search_row(row, plan, workloads[wid], rep, arm, plan["run_kind"])
            record = stats._search_record(row, key, horizon=6)
            if arm == "smac_parameters":
                # SMAC is explicitly provider-free; absent token logs are not API uncertainty.
                record.update(provider_cost_usd=0.0, provider_latency_sec=0.0, input_tokens=0,
                              output_tokens=0, provider_trace_complete=True, provider_pricing_complete=True)
            records[key], raw_rows[key] = record, row
        record = records.get(key)
        expected = dict(base.common_row(plan, workloads[wid], rep, arm, plan["run_kind"]),
                        selected_action_sha256=record["selected_action_sha256"] if record else None)
        rows = _read_replays(directory, expected, base)
        replays[key] = stats._replay_summary(rows, record)
    groups = {arm: stats._arm_summary([records.get((wid, 0, arm)) for wid in workloads]) for arm in plan["arms"]}
    family_map = {wid: w.case_specs[0].params["metadata"]["family"] for wid, w in workloads.items()}
    family_groups = {family: {arm: stats._arm_summary([records.get((wid, 0, arm)) for wid in workloads if family_map[wid] == family])
                             for arm in plan["arms"]} for family in sorted(set(family_map.values()))}
    pairs = [(plan["arms"][0], a) for a in plan["arms"][1:]] if plan["study_kind"] == "configuration" else [("knowledge_experience", "knowledge")]
    contrasts = []
    for a, b in pairs:
        item = stats._acceptance_contrast(a, b, [(wid, 0) for wid in workloads], records, 0, random.Random(0))
        item["replay"] = {metric: stats._timing_contrast(a, b, list(workloads), [0], replays, metric, True, 0, random.Random(0))
                          for metric in ("solve_time_sec", "deployment_time_sec", "verify_time_sec")}
        verification_records = {
            key: {"accepted": True if replay["status"] == "stable" else None,
                  "verify_time_sec": replay["medians"]["verify_time_sec"]
                  if replay["status"] == "stable" else None}
            for key, replay in replays.items()
        }
        verification_difference = stats._paired_numeric_contrast(
            a, b, [(wid, 0) for wid in workloads], verification_records,
            "verify_time_sec", 0, random.Random(0),
        )
        verification_difference["population"] = "Jointly stable selected-configuration replays; zero verification timings included."
        item["replay"]["verify_time_sec"].update(
            primary_measure="paired_difference_sec",
            paired_difference_sec=verification_difference,
        )
        item["cost"] = {metric: stats._paired_numeric_contrast(a, b, [(wid, 0) for wid in workloads], records, metric, 0, random.Random(0))
                        for metric in ("search_wall_time_sec", "provider_cost_usd", "unique_execution_count")}
        contrasts.append(item)
    result = {"schema_version": "atsolver-task7-summary-v1", "protocol_sha256": plan["protocol_sha256"],
              "run_kind": plan["run_kind"], "study_kind": plan["study_kind"],
              "expected_tasks": len(keys), "recorded_tasks": len(records),
              "completed_tasks": sum(r["accepted"] is not None for r in records.values()),
              "groups": groups, "family_groups": family_groups, "contrasts": contrasts,
              "replay_status": {arm: dict(Counter(replays[(wid, 0, arm)]["status"] for wid in workloads)) for arm in plan["arms"]},
              "records": [dict(workload_id=wid, repetition=rep, arm=arm, source_family=family_map[wid],
                               search=records.get((wid, rep, arm)), replay=replays[(wid, rep, arm)]) for wid, rep, arm in keys],
              "interpretation": "One model repetition per target; descriptive source-family-stratified transfer, not a guarantee of unseen pretraining or stochastic stability."}
    if plan["study_kind"] == "retrieval":
        result.update(_reference_summary(plan, output, workloads, cli))
        targets, contexts = {}, {}
        for arm in plan["arms"]:
            values = []
            for wid in workloads:
                threshold = result["reference_results"][wid]["threshold_sec"]
                replay = replays[(wid, 0, arm)]
                status = replay["status"]
                value = None
                if threshold is not None:
                    if status == "stable":
                        value = replay["medians"]["solve_time_sec"] <= threshold
                    elif status in {"search_rejected", "replay_rejected"}:
                        value = False
                values.append({"workload_id": wid, "threshold_sec": threshold, "attained": value})
            targets[arm] = {"attained": sum(r["attained"] is True for r in values), "assigned": len(values),
                            "unknown": sum(r["attained"] is None for r in values), "rows": values}
        for wid in workloads:
            audit = plan["input_audits"][wid]["knowledge_experience"]["experience_retrieval"]
            contexts[wid] = audit
        result.update(performance_target=targets, retrieval_audits=contexts)
    return result
