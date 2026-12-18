#!/usr/bin/env python3
"""Experience memory on two indefinite 3D convection-diffusion-reaction operators."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
from copy import deepcopy
from pathlib import Path

from atsolver.experiment import Experiment, Task, read_json, replay_action
from atsolver.memory import TunableMessageBuilder, experience_card, load_memory_bank, memory_bank
from atsolver.numerics.hypre_native_backend import normalize_configuration
from atsolver.protocol.manifest import canonical_sha256
from atsolver.protocol.native_protocol import native_fixed_default_action
from atsolver.protocol.proposer import ChatFormalProposer
from atsolver.protocol.reporting import atomic_write_json
from atsolver.protocol.schemas import (
    FormalActionProposal,
    FormalWorkload,
    PublicRetrievalContext,
    SequentialATSolverProtocol,
)

LIFECYCLE = {
    "initial_guess": "zero",
    "setup_operation": "build",
    "krylov_recycle_dimension": 0,
    "rhs_per_setup": 1,
    "native_rhs_block_size": 1,
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def config_label(configuration: dict) -> str:
    solver, prec = configuration.get("solver", {}), configuration.get("preconditioner", {})
    name = solver.get("method", "").upper().replace("BICGSTAB", "BiCGSTAB")
    if solver.get("krylov_dim") is not None:
        name += f"({solver['krylov_dim']})"
    family = prec.get("family")
    if family == "amg":
        a = prec["amg"]
        extra = (
            f"AMG[{a['coarsen_type']},{a['relax_down']}/{a['relax_up']},{a['relax_coarse']},"
            f"theta={a['strong_threshold']:g},sweeps={a['num_sweeps']}]"
        )
    elif family == "ilu":
        a = prec["ilu"]
        extra = f"ILU[{a['type']},k={a['fill_level']},drop={a['drop_threshold']:g},nnz={a['max_nnz_row']}]"
    else:
        extra = str(family)
    return f"{name}+{extra} maxit={solver.get('max_iter')}"


def action_proposal(configuration: dict) -> FormalActionProposal:
    return FormalActionProposal.model_validate(
        {
            "kind": "action",
            "action": {
                "execution_platform": "autopcg_native_v1",
                "backend": "hypre_native_session",
                "configuration": normalize_configuration(configuration, trusted_spd=False),
            },
            "lifecycle": dict(LIFECYCLE),
        }
    )


def incumbent_proposal(card: dict) -> FormalActionProposal:
    execution = card["executions"][card["verified_incumbent_order"] - 1]
    action = execution["action"]
    configuration = action["local_parameters"]["configuration"]
    family = action["preconditioner"]
    proposal = {
        "solver": dict(configuration["solver"], method=action["solver"]),
        "preconditioner": {
            "family": family,
            **({family: configuration["preconditioner"][family]} if family != "none" else {}),
        },
    }
    lifecycle = {k: execution["lifecycle"][k] for k in LIFECYCLE}
    return FormalActionProposal.model_validate(
        {
            "kind": "action",
            "action": {
                "execution_platform": "autopcg_native_v1",
                "backend": action["backend"],
                "configuration": normalize_configuration(proposal, trusted_spd=False),
            },
            "lifecycle": lifecycle,
        }
    )


class MemoryStudy(Experiment):
    def workloads(self) -> list[FormalWorkload]:
        out = []
        for name, files in self.config["cases"].items():
            contract = deepcopy(self.config["contract"])
            contract["contract_id"] = "memory::" + canonical_sha256(contract)
            spec = {
                "case_id": f"ind-{name}",
                "generator": "matrix_market",
                "params": {
                    "matrix_path": files["matrix"],
                    "file_sha256": files["matrix_sha256"],
                    "rhs_path": files["rhs"],
                    "metadata": {
                        "source": "local_generated_matrix",
                        "family": "local_generated_matrix",
                        "matrix_origin": "generated_operator",
                    },
                },
            }
            out.append(
                FormalWorkload(
                    workload_id=f"ind-{name}",
                    contract=contract,
                    case_specs=[spec],
                    rhs_seeds=[0],
                    provenance_sha256s=[canonical_sha256([files["matrix_sha256"], files["rhs_sha256"]])],
                )
            )
        return out

    def workload(self, case: str) -> FormalWorkload:
        return next(w for w in self.workloads() if w.workload_id == f"ind-{case}")

    def check_inputs(self) -> None:
        for name, files in self.config["cases"].items():
            for key in ("matrix", "rhs"):
                path = self.path(files[key])
                if not path.is_file() or sha256_file(path) != files[f"{key}_sha256"]:
                    raise SystemExit(f"{path} is missing or differs; run scripts/make_ind_problems.py")

    def tasks(self) -> list[Task]:
        tasks = []
        for group, cases in self.config["groups"].items():
            for case in cases:
                for rep in self.repetitions():
                    tasks.append(Task(self.workload(case), rep, group))
        return tasks

    def task_id(self, task: Task) -> str:
        return f"{task.arm}-{task.workload.workload_id.removeprefix('ind-')}-r{task.repetition}"

    def bank_path(self, task: Task) -> str | None:
        return self.config["groups"][task.arm][task.workload.workload_id.removeprefix("ind-")]

    def memory_cards(self, task: Task) -> list[dict]:
        path = self.bank_path(task)
        return load_memory_bank(read_json(self.path(path))) if path else []

    def proposer(self, task, inputs, directory):
        return ChatFormalProposer(
            client=self.client(inputs, directory),
            message_builder=TunableMessageBuilder(tunables=self.config["tunable_parameters"]),
        )

    def search_options(self, task, inputs):
        return {
            "retrieved_experience": inputs.knowledge + self.memory_cards(task),
            "matrix_render_statistics": inputs.render_statistics,
            "history_visibility": "structured",
            "stop_on_first_accepted": False,
            "selection_objective": self.selection_objective(),
            "fixed_proposal_horizon": True,
            "stop_policy": "trusted_admissibility",
            "sequential_atsolver_protocol": SequentialATSolverProtocol(),
        }

    def render_prompt(self, case: str, bank: str | None) -> str:
        task = Task(self.workload(case), 0, "prompt")
        inputs = self.prepare(task, evidence=True)
        cards = load_memory_bank(read_json(self.path(bank))) if bank else []
        card = inputs.card.model_copy(deep=True)
        card.retrieval_context = PublicRetrievalContext(
            mode="compatible_read_only", cards=inputs.knowledge + cards
        )
        messages = TunableMessageBuilder(tunables=self.config["tunable_parameters"])(card)
        return "\n\n".join(f"### {m.role}\n{m.content}" for m in messages)

    def build_memory(self, search_dirs: list[Path], output: Path) -> dict:
        cards, provenance = [], []
        for directory in search_dirs:
            row = read_json(directory / "search.json")
            case = row["workload_id"].removeprefix("ind-")
            card = self.prepare(Task(self.workload(case), 0, "memory"), evidence=False).card
            public = experience_card(row, card)
            cards.append(public)
            provenance.append(
                {
                    "search": directory.name,
                    "case": case,
                    "rep": row["repetition"],
                    "search_sha256": sha256_file(directory / "search.json"),
                    "card_sha256": canonical_sha256(public),
                }
            )
        bank = memory_bank(cards, provenance)
        atomic_write_json(output, bank)
        return bank

    def replay_items(self, output: Path) -> list[dict]:
        items = []
        refs = {name: action_proposal(cfg) for name, cfg in self.config["reference_configurations"].items()}
        for case in self.config["cases"]:
            workload = self.workload(case)
            proposals = dict(refs, ref_fixed_default=native_fixed_default_action(workload.contract))
            for name, proposal in proposals.items():
                items.append({"key": f"{case}__{name}", "case": case, "proposal": proposal})
        for path in sorted(output.glob("tasks/*/search.json")):
            row = read_json(path)
            selected = row["selected_action_sha256"]
            if selected:
                proposal = next(
                    p
                    for p in row["search"]["result"]["private_proposals"]
                    if p["proposal_sha256"] == selected
                )
                items.append(
                    {
                        "key": path.parent.name,
                        "case": row["workload_id"].removeprefix("ind-"),
                        "proposal": FormalActionProposal.model_validate(proposal["proposal"]),
                    }
                )
        for bank_path, targets in self.config["retrieval_only"].items():
            bank = read_json(self.path(bank_path))
            for card, prov in zip(load_memory_bank(bank), bank["provenance"]):
                for target in targets:
                    items.append(
                        {
                            "key": f"retrieval__{target}__{prov['case']}-r{prov['rep']}",
                            "case": target,
                            "proposal": incumbent_proposal(card),
                        }
                    )
        items.sort(key=lambda item: item["key"])
        random.Random(self.config["order_seed"]).shuffle(items)
        return items

    def run_timing_pass(self, output: Path) -> None:
        replay = self.config["replay"]
        items = self.replay_items(output)
        for index in range(replay["warmups"] + replay["measured"]):
            for item in items:
                directory = output / "replays" / item["key"]
                path = directory / f"replay-{index}.json"
                if path.exists():
                    continue
                if index >= 2:
                    first = [read_json(directory / f"replay-{k}.json") for k in (0, 1)]
                    if all(not r["accepted"] and not r["infrastructure_error"] for r in first) and (
                        first[0]["failure_category"] == first[1]["failure_category"]
                    ):
                        continue
                record = replay_action(
                    run_id=f"replay-{item['key']}-{index}",
                    protocol_sha256=self.protocol_sha256,
                    arm=item["key"],
                    workload=self.workload(item["case"]),
                    proposal=item["proposal"],
                    epsilon_b=self.config["epsilon_b"],
                    selection_objective=self.selection_objective(),
                    worker_timeout_sec=self.config["replay_worker_timeout_sec"],
                )
                record.update(
                    key=item["key"], case=item["case"], repeat_index=index, warmup=index < replay["warmups"]
                )
                directory.mkdir(parents=True, exist_ok=True)
                atomic_write_json(path, record)
                print(
                    json.dumps(
                        {
                            "key": item["key"],
                            "repeat": index,
                            "accepted": record["accepted"],
                            "deployment_time_sec": record["deployment_time_sec"],
                            "iterations": record.get("iteration_count"),
                        }
                    ),
                    flush=True,
                )

    def summarize(self, output):
        output = Path(output)
        warmups = self.config["replay"]["warmups"]

        def median_replay(key: str) -> dict | None:
            records = [
                read_json(p)
                for p in sorted((output / "replays" / key).glob("replay-*.json"))
                if read_json(p)["repeat_index"] >= warmups
            ]
            if not records:
                return None
            accepted = [r for r in records if r["accepted"]]
            iterations = [r["iteration_count"] for r in records if r.get("iteration_count") is not None]
            return {
                "deployment_sec": (
                    statistics.median(r["deployment_time_sec"] for r in accepted)
                    if len(accepted) == len(records)
                    else None
                ),
                "iterations": statistics.median(iterations) if iterations else None,
                "accepted": f"{len(accepted)}/{len(records)}",
            }

        references = {
            case: {
                name: median_replay(f"{case}__{name}")
                for name in list(self.config["reference_configurations"]) + ["ref_fixed_default"]
            }
            for case in self.config["cases"]
        }
        searches = {}
        for path in sorted(output.glob("tasks/*/search.json")):
            row = read_json(path)
            case = row["workload_id"].removeprefix("ind-")
            result = row["search"]["result"]
            proposals = {p["proposal_index"]: p for p in result["private_proposals"]}
            d_class = references[case]["ref_class_default"]["deployment_sec"]
            d_restart = references[case]["ref_gmres200_amg"]["deployment_sec"]
            good = min(2.0 * d_restart, d_class / 2.0)
            trajectory = []
            for e in sorted(result["run"]["executions"], key=lambda e: e["execution_index"]):
                phases = [e.get(k) for k in ("preprocess_time_sec", "setup_time_sec", "solve_time_sec")]
                deploy = sum(phases) if e.get("accepted") and None not in phases else None
                trajectory.append(
                    {
                        "slot": e["source_proposal_index"] + 1,
                        "configuration": config_label(
                            proposals[e["source_proposal_index"]]["proposal"]["action"]["configuration"]
                        ),
                        "accepted": bool(e.get("accepted")),
                        "deployment_sec": deploy,
                        "iterations": e.get("iteration_count"),
                        "good": deploy is not None and deploy <= good,
                    }
                )
            first_good = next((t for t in trajectory if t["good"]), None)
            final = median_replay(path.parent.name) if row["selected_action_sha256"] else None
            selected = next(
                (
                    t
                    for t, e in zip(
                        trajectory, sorted(result["run"]["executions"], key=lambda e: e["execution_index"])
                    )
                    if e["action_sha256"] == row["selected_action_sha256"]
                ),
                None,
            )
            deploy = final["deployment_sec"] if final else None
            searches[path.parent.name] = {
                "group": row["arm"],
                "case": case,
                "repetition": row["repetition"],
                "selected_configuration": selected["configuration"] if selected else None,
                "deployment_sec": deploy,
                "speedup_vs_class_default": d_class / deploy if deploy else None,
                "ratio_vs_gmres200_amg": deploy / d_restart if deploy else None,
                "first_trial_accepted": bool(
                    trajectory and trajectory[0]["slot"] == 1 and trajectory[0]["accepted"]
                ),
                "first_trial_good": bool(trajectory and trajectory[0]["slot"] == 1 and trajectory[0]["good"]),
                "trials_to_good": first_good["slot"] if first_good else None,
                "search_wall_sec": row["search_wall_time_sec"],
                "trajectory": trajectory,
            }
        cells = {}
        for group, cases in self.config["groups"].items():
            for case in cases:
                rows = [s for s in searches.values() if s["group"] == group and s["case"] == case]
                deploys = [s["deployment_sec"] for s in rows if s["deployment_sec"]]
                cells[f"{group}:{case}"] = {
                    "memory": self.config["groups"][group][case],
                    "searches": len(rows),
                    "first_trial_accepted": sum(s["first_trial_accepted"] for s in rows),
                    "first_trial_good": sum(s["first_trial_good"] for s in rows),
                    "reached_good": sum(s["trials_to_good"] is not None for s in rows),
                    "trials_to_good": [s["trials_to_good"] for s in rows],
                    "median_deployment_sec": statistics.median(deploys) if deploys else None,
                }
        retrieval = {p.name: median_replay(p.name) for p in sorted((output / "replays").glob("retrieval__*"))}
        summary = {
            "references": references,
            "searches": searches,
            "cells": cells,
            "retrieval_only": retrieval,
        }
        atomic_write_json(output / "summary.json", summary)
        return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("search", "build-memory", "replay", "summarize", "prompt"):
        p = sub.add_parser(name)
        p.add_argument("--config", type=Path, default=Path("configs/experiments/memory_ind.json"))
        if name != "prompt":
            p.add_argument("--output", type=Path, required=True)
    sub.choices["search"].add_argument("--groups", nargs="+")
    sub.choices["search"].add_argument("--limit", type=int)
    sub.choices["search"].add_argument("--allow-live-api", action="store_true")
    sub.choices["build-memory"].add_argument("--searches", nargs="+", required=True)
    sub.choices["build-memory"].add_argument("--bank", type=Path, required=True)
    sub.choices["prompt"].add_argument("--case", required=True)
    sub.choices["prompt"].add_argument("--memory")
    args = parser.parse_args()
    study = MemoryStudy(args.config)
    study.check_inputs()
    if args.command == "search":
        study.run_searches(
            args.output, allow_live_api=args.allow_live_api, arms=args.groups, limit=args.limit
        )
    elif args.command == "build-memory":
        bank = study.build_memory([args.output / "tasks" / s for s in args.searches], args.bank)
        print(
            json.dumps(
                {"bank": str(args.bank), "cards": len(bank["cards"]), "cards_sha256": bank["cards_sha256"]}
            )
        )
    elif args.command == "replay":
        study.run_timing_pass(args.output)
    elif args.command == "summarize":
        print(json.dumps(study.summarize(args.output)["cells"], indent=1))
    else:
        print(study.render_prompt(args.case, args.memory))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
