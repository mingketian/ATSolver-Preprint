#!/usr/bin/env python3
"""Five-preset multi-RHS comparison: restricted ATSolver vs model-based search, SMAC and random (2A/3A)."""

from __future__ import annotations

import argparse
import math
import statistics
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

from atsolver.experiment import Experiment, build_workload, read_json
from atsolver.protocol.m_controls import FrozenRQ3MControlBundle
from atsolver.protocol.manifest import canonical_sha256, formal_proposal_sha256
from atsolver.protocol.presets import create_proposer, legal_preset_proposals, portfolio_sha256
from atsolver.protocol.reporting import atomic_write_json
from atsolver.protocol.schemas import SequentialATSolverProtocol
from atsolver.protocol.smac_search import FinitePresetSMACProposer

LLM_ARM = "restricted_atsolver"


def multi_rhs_entry(entry: dict, k: int) -> dict:
    data = deepcopy(entry)
    own = set(data["rhs_seeds"])
    data["workload_id"] = f"{data['workload_id']}::rhs{k}"
    data["rhs_seeds"] = [seed for seed in range(k + len(own)) if seed not in own][:k]
    data["contract"].update(regime="M", rhs_count=k, coverage_weights=[1.0] * k)
    return data


class PresetBaselines(Experiment):
    def workloads(self):
        population = read_json(self.path(self.config["population"]))
        return [
            build_workload(multi_rhs_entry(entry, k), self.config["contract"], "baselines-m")
            for entry in population
            for k in self.config["rhs_counts"]
        ]

    def uses_provider(self, arm: str) -> bool:
        return arm == LLM_ARM

    def seed(self, task) -> int:
        return int(
            canonical_sha256([self.config["order_seed"], task.workload.workload_id, task.repetition])[:8], 16
        )

    def proposer(self, task, inputs, directory):
        if task.arm == "smac":
            return FinitePresetSMACProposer(
                legal_preset_proposals(inputs.card),
                budget=self.config["contract"]["proposal_budget"],
                seed=self.seed(task),
                trace_path=directory / "optimizer_trace.jsonl",
            )
        bundle = FrozenRQ3MControlBundle.model_validate(read_json(self.path(self.config["control_bundle"])))
        provenance = sorted({s for w in self.workloads() for s in w.provenance_sha256s})
        return create_proposer(
            "restricted_llm" if task.arm == LLM_ARM else task.arm,
            client=self.client(inputs, directory) if task.arm == LLM_ARM else None,
            seed=self.seed(task),
            bundle=bundle,
            expected_bundle_sha256=bundle.artifact_sha256,
            expected_portfolio_sha256=portfolio_sha256(),
            evaluation_provenance_sha256s=provenance,
            audit_path=directory / "policy_audit.jsonl",
        )

    def search_options(self, task, inputs):
        allowed = tuple(formal_proposal_sha256(p) for p in legal_preset_proposals(inputs.card).values())
        if not allowed:
            raise ValueError(f"no legal preset for {task.workload.workload_id}")
        return {
            "retrieved_experience": inputs.knowledge,
            "matrix_render_statistics": inputs.render_statistics,
            "history_visibility": "structured",
            "stop_on_first_accepted": False,
            "selection_objective": self.selection_objective(),
            "fixed_proposal_horizon": True,
            "allowed_action_sha256s": allowed,
            "stop_policy": "trusted_admissibility",
            "sequential_atsolver_protocol": SequentialATSolverProtocol() if task.arm == LLM_ARM else None,
        }

    def summarize(self, output):
        searches, replays = self.load_records(output)
        replay_cfg = self.config["replay"]
        total = replay_cfg["warmups"] + replay_cfg["measured"]
        by_task = defaultdict(list)
        for r in replays:
            by_task[(r["workload_id"], r["arm"])].append(r)
        records = {}
        for s in searches:
            key = (s["workload_id"], s["arm"])
            reps = sorted(by_task.get(key, []), key=lambda r: r["repeat_index"])
            stable = s["satisfied"] and len(reps) == total and all(r["accepted"] for r in reps)
            measured = [r["deployment_time_sec"] for r in reps if not r["warmup"]]
            records[key] = {
                "accepted": s["satisfied"],
                "selected_action_sha256": s["selected_action_sha256"],
                "deployment_median_sec": statistics.median(measured) if stable else None,
            }
        controls = [arm for arm in self.arms() if arm != LLM_ARM]
        table = {}
        for k in self.config["rhs_counts"]:
            ids = sorted({w for w, _ in records if w.endswith(f"::rhs{k}")})
            row = {
                arm: {
                    "accepted": sum(bool(records.get((w, arm), {}).get("accepted")) for w in ids),
                    "replay_stable": sum(
                        records.get((w, arm), {}).get("deployment_median_sec") is not None for w in ids
                    ),
                }
                for arm in self.arms()
            }
            for control in controls:
                ratios, same = [], 0
                for w in ids:
                    a, b = records.get((w, LLM_ARM)), records.get((w, control))
                    if (
                        a
                        and b
                        and a["deployment_median_sec"] is not None
                        and b["deployment_median_sec"] is not None
                    ):
                        ratios.append(a["deployment_median_sec"] / b["deployment_median_sec"])
                        same += a["selected_action_sha256"] == b["selected_action_sha256"]
                ratio = math.exp(statistics.mean(math.log(x) for x in ratios)) if ratios else None
                row[f"vs_{control}"] = {
                    "joint_stable": len(ratios),
                    "same_preset_pairs": same,
                    "deployment_ratio": ratio,
                    "deployment_reduction_pct": None if ratio is None else 100.0 * (1.0 - ratio),
                }
            table[str(k)] = row
        summary = {"workloads": len({s["workload_id"] for s in searches}), "by_rhs_count": table}
        atomic_write_json(Path(output) / "summary.json", summary)
        return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("search", "replay", "summarize"))
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/baselines_m.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arms", nargs="+")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--allow-live-api", action="store_true")
    args = parser.parse_args()
    experiment = PresetBaselines(args.config)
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
