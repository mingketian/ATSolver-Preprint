#!/usr/bin/env python3
"""Rebuild preliminary E1/E2/E3 statistics offline with Python's standard library."""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def stable(row):
    return row is not None and row.get("retime_satisfied") is True and row.get("median_solve_time_sec") is not None


def geometric(values):
    return math.exp(mean(math.log(x) for x in values)) if values else None


def comparison(name, matrices, target, reference):
    pairs, matrix_rows, repeats = [], [], []
    for rep in range(3):
        ratios = []
        states = defaultdict(int)
        for matrix in matrices:
            a, b = target(matrix, rep), reference(matrix, rep)
            sa, sb = stable(a), stable(b)
            ratio = a["median_solve_time_sec"] / b["median_solve_time_sec"] if sa and sb else None
            state = "both" if sa and sb else "target_only" if sa else "reference_only" if sb else "neither"
            states[state] += 1
            pairs.append({"comparison": name, "matrix_id": matrix, "repetition": rep,
                          "state": state, "solve_ratio": ratio})
            if ratio is not None:
                ratios.append(ratio)
        repeats.append({"repetition": rep, "counts": dict(states), "geometric_mean_ratio": geometric(ratios)})
    for matrix in matrices:
        values = [r["solve_ratio"] for r in pairs if r["matrix_id"] == matrix and r["solve_ratio"] is not None]
        if values:
            matrix_rows.append({"matrix_id": matrix, "paired_repeats": len(values), "median_ratio": median(values)})

    def aggregate(rows):
        values = [r["median_ratio"] for r in rows]
        return {"matrices": len(values), "faster": sum(x < .95 for x in values),
                "tie": sum(.95 <= x <= 1.05 for x in values), "slower": sum(x > 1.05 for x in values),
                "geometric_mean_ratio": geometric(values),
                "partial_repeat_matrices": sum(r["paired_repeats"] < 3 for r in rows)}

    return {"comparison": name, "repetitions": repeats, "per_matrix": matrix_rows,
            "available_pairs": aggregate(matrix_rows),
            "all_three_repeats": aggregate([r for r in matrix_rows if r["paired_repeats"] == 3])}, pairs


def rebuild(bundle, output):
    rows = read_rows(bundle / "data/runs.jsonl")
    replays = read_rows(bundle / "data/replays.jsonl")
    replay_groups = defaultdict(list)
    for r in replays:
        replay_groups[r["task_id"]].append(r)
    for row in rows:
        if row.get("search_satisfied") is not True:
            continue
        all_replays = replay_groups[row["task_id"]]
        warm = [r for r in all_replays if r["is_warmup"]]
        measured = [r for r in all_replays if not r["is_warmup"]]
        assert len(warm) == 1 and len(measured) == 5, row["task_id"]
        assert all(r["accepted"] and r["satisfied"] for r in all_replays), row["task_id"]
        assert all(r["true_relative_residual"] <= row["target_tolerance"] for r in all_replays), row["task_id"]
        assert all(r["peak_rss_bytes"] <= row["peak_memory_bytes"] for r in all_replays), row["task_id"]
        for phase in ("preprocess", "setup", "solve", "verify"):
            value = median(r[phase + "_time_sec"] for r in measured)
            assert math.isclose(value, row["median_" + phase + "_time_sec"], rel_tol=1e-10, abs_tol=1e-12)
            row["median_" + phase + "_time_sec"] = value

    index = {(r["experiment"], r["matrix_id"], r["arm"], r["condition"], r["repetition"]): r for r in rows}
    e1 = sorted({r["matrix_id"] for r in rows if r["experiment"] == "E1"})
    e3 = sorted({r["matrix_id"] for r in rows if r["experiment"] == "E3"})
    assert len(e1) == 35 and len(e3) == 8

    def model(arm):
        return lambda m, k: index.get(("E1", m, arm, "G_knowledge", k))

    def oracle(m, k):
        choices = [r for r in rows if r["experiment"] == "E1" and r["matrix_id"] == m
                   and r["arm"].startswith("fixed_") and stable(r)]
        return min(choices, key=lambda r: r["median_solve_time_sec"]) if choices else None

    def images(condition):
        experiment = "E1" if condition == "G_knowledge" else "E3"
        return lambda m, k: index.get((experiment, m, "agent", condition, k))

    summaries, pairs = [], []
    comparisons = [("E1_agent_vs_fixed_oracle", e1, model("agent"), oracle),
                   ("E1_agent_vs_single", e1, model("agent"), model("single")),
                   ("E1_agent_vs_best_of_6", e1, model("agent"), model("best_of_6")),
                   ("E3_structure_vs_none", e3, images("D_knowledge"), images("C_knowledge")),
                   ("E3_four_vs_none", e3, images("G_knowledge"), images("C_knowledge")),
                   ("E3_four_vs_structure", e3, images("G_knowledge"), images("D_knowledge"))]
    for args in comparisons:
        summary, detail = comparison(*args)
        summaries.append(summary)
        pairs.extend(detail)
    groups = defaultdict(list)
    for row in rows:
        groups[(row["experiment"], row["arm"], row["condition"], row["repetition"])].append(row)
    # G is reused from E1, not executed again for E3.
    for row in rows:
        if row["experiment"] == "E1" and row["arm"] == "agent" and row["matrix_id"] in e3:
            groups[("E3", "agent", "G_knowledge", row["repetition"])].append(row)
    coverage = []
    for (exp, arm, condition, rep), items in sorted(groups.items()):
        coverage.append({"experiment": exp, "arm": arm, "condition": condition, "repetition": rep,
                         "tasks": len(items), "success": sum(r.get("search_satisfied") is True for r in items),
                         "stable": sum(stable(r) for r in items),
                         "not_applicable": sum(r["queue_status"] == "not_applicable" for r in items)})
    costs = []
    for arm in ("agent", "single", "best_of_6"):
        for metric in ("configuration_wall_time_sec", "provider_latency_sec"):
            values = []
            for matrix in e1:
                measurements = [r[metric] for r in rows if r["experiment"] == "E1"
                                and r["arm"] == arm and r["matrix_id"] == matrix and r.get(metric) is not None]
                if measurements:
                    values.append(median(measurements))
            costs.append({"experiment": "E1", "arm": arm, "metric": metric,
                          "matrices": len(values), "median_of_matrix_medians": median(values),
                          "mean_of_matrix_medians": mean(values)})
    output.mkdir(parents=True, exist_ok=True)
    payload = {"scope": "E1, E2, E3 C/D/G only", "task_count": len(rows),
               "warmups": sum(r["is_warmup"] for r in replays),
               "measured_replays": sum(not r["is_warmup"] for r in replays),
               "coverage": coverage, "comparisons": summaries, "E1_upfront_costs": costs}
    (output / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    for name, data in [("paired_ratios.csv", pairs), ("coverage.csv", coverage)]:
        with (output / name).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    print(json.dumps({"tasks": len(rows), "output": str(output), "comparisons": len(summaries)}))
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output-dir", type=Path, default=Path("reproduced"))
    args = parser.parse_args()
    rebuild(args.bundle, args.output_dir)
