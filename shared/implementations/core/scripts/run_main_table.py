#!/usr/bin/env python3
"""Matched-proposal comparison on the 35-matrix population (Table 1)."""

from __future__ import annotations

import argparse
import math
import statistics
from collections import defaultdict
from pathlib import Path

from atsolver.experiment import Experiment, build_workload, read_json
from atsolver.policies import policy_budget, policy_options, policy_proposer
from atsolver.protocol.reporting import atomic_write_json


def first_acceptance_work(result: dict, horizon: float) -> float:
    if not result:
        return horizon
    run = result["run"]
    accepted = [e["source_proposal_index"] for e in run["executions"] if e["accepted"]]
    if not accepted:
        return horizon
    first = min(accepted)
    fields = ("preprocess_time_sec", "setup_time_sec", "solve_time_sec", "verify_time_sec")
    values = [e[f] for e in run["executions"] if e["source_proposal_index"] <= first for f in fields]
    if any(v is None for v in values):
        return horizon
    return min(run["physical_cost"]["analysis_time_sec"] + sum(values), horizon)


class MainTable(Experiment):
    def workloads(self):
        population = read_json(self.path(self.config["population"]))
        return [build_workload(entry, {}, "main-table") for entry in population]

    def spec(self, arm: str) -> dict:
        return self.config["arms"][arm]

    def uses_provider(self, arm: str) -> bool:
        return self.spec(arm)["policy"] != "fixed_default"

    def execution_workload(self, task):
        budget = policy_budget(self.spec(task.arm)["policy"], self.config["horizon"])
        contract = task.workload.contract.model_copy(
            update={"proposal_budget": budget, "trusted_execution_budget": budget}
        )
        return task.workload.model_copy(update={"contract": contract})

    def proposer(self, task, inputs, directory):
        spec = self.spec(task.arm)
        client = self.client(inputs, directory) if self.uses_provider(task.arm) else None
        contract = self.execution_workload(task).contract.model_dump(mode="json")
        return policy_proposer(spec["policy"], prompt=spec.get("prompt"), client=client, contract=contract)

    def search_options(self, task, inputs):
        return policy_options(self.spec(task.arm)["policy"], self.config["horizon"])

    def summarize(self, output):
        searches, _ = self.load_records(output)
        horizon = self.config["first_acceptance_horizon_sec"]
        rows, deploy = {}, defaultdict(dict)
        for arm in self.arms():
            mine = [s for s in searches if s["arm"] == arm]
            results = [s["search"]["result"] for s in mine]
            walls = [r["run"]["physical_cost"]["workload_wall_time_sec"] for r in results if r]
            rows[arm] = {
                "runs": len(mine),
                "accepted": sum(s["satisfied"] for s in mine),
                "first_accept_work_restricted_mean_sec": (
                    statistics.mean(first_acceptance_work(r, horizon) for r in results) if results else None
                ),
                "full_search_median_sec": statistics.median(walls) if walls else None,
            }
            for s in mine:
                if s["satisfied"]:
                    value = s["search"]["result"]["cost_summary"]["online_selected_deployment_time_sec"]
                    deploy[arm][(s["workload_id"], s["repetition"])] = value
        paired = {}
        target = self.config["paired_target"]
        for reference in self.config["paired_references"]:
            keys = sorted(set(deploy[target]) & set(deploy[reference]))
            by_matrix = defaultdict(lambda: ([], []))
            for workload, rep in keys:
                by_matrix[workload][0].append(deploy[target][(workload, rep)])
                by_matrix[workload][1].append(deploy[reference][(workload, rep)])
            ratios = [statistics.median(a) / statistics.median(b) for a, b in by_matrix.values()]
            ratio = math.exp(statistics.mean(math.log(r) for r in ratios)) if ratios else None
            paired[reference] = {
                "paired_runs": len(keys),
                "matrices": len(ratios),
                "deployment_ratio": ratio,
                "deployment_reduction_pct": None if ratio is None else 100.0 * (1.0 - ratio),
            }
        summary = {"arms": rows, "paired_deployment": {target: paired}}
        atomic_write_json(Path(output) / "summary.json", summary)
        return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("search", "replay", "summarize"))
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/main_table.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arms", nargs="+")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--allow-live-api", action="store_true")
    args = parser.parse_args()
    experiment = MainTable(args.config)
    if args.command == "search":
        experiment.run_searches(
            args.output, allow_live_api=args.allow_live_api, arms=args.arms, limit=args.limit
        )
    elif args.command == "replay":
        experiment.run_replays(args.output, arms=args.arms, limit=args.limit)
    else:
        print(experiment.summarize(args.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
