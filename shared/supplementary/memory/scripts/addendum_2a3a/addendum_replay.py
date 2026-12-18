#!/usr/bin/env python3
"""2A/3A addendum (d): replay the final selected configurations of all four arms interleaved under one fixed load.

Read-only with respect to the study: it reads formal/manifest.json and formal/tasks/*/search.json and writes only into
a new directory (default experiments/a_items/m_presets/addendum_replay). No student file is changed.
Each distinct (workload, selected preset) pair over the four arms is replayed once per round (1 warm-up + 5 measured,
the student's replay procedure: budget-1 workload, scripted proposer, allowed action hash, isolated worker) and the
result is shared by every arm that selected it. Items are shuffled with a fixed seed and assigned alternately to two
workers; every round visits all items before the next round starts, so all arms see the same load and drift.

Usage (from the working copy root, under scripts/with_native_cgroup.sh, one pinned CPU per worker):
  ATSOLVER_STUDENT_ROOT=<run_ATSolver> python addendum_replay.py items OUT.json
  ATSOLVER_STUDENT_ROOT=<run_ATSolver> python addendum_replay.py run ITEMS.json --worker i --workers 2 --output DIR
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from copy import deepcopy
from pathlib import Path

ROOT = Path(os.environ["ATSOLVER_STUDENT_ROOT"])
sys.path.insert(0, str(ROOT / "src"))
from agentic_solver.formal_protocol.manifest import formal_proposal_sha256  # noqa: E402
from agentic_solver.formal_protocol.proposer import ScriptedFormalProposer  # noqa: E402
from agentic_solver.formal_protocol.reporting import atomic_write_json  # noqa: E402
from agentic_solver.formal_protocol.retiming import _deployment_execution_metrics  # noqa: E402
from agentic_solver.formal_protocol.schemas import FormalActionProposal, FormalWorkload  # noqa: E402
from agentic_solver.formal_protocol.worker import run_formal_workload_isolated  # noqa: E402

MP = ROOT / "experiments/a_items/m_presets"
ARMS = ["restricted_atsolver", "model_based", "smac", "random"]


def build_items(out: Path) -> None:
    manifest = json.loads((MP / "formal/manifest.json").read_text())
    names = {wid: {h: n for n, h in a["legal_preset_hashes"].items()} for wid, a in manifest["input_audits"].items()}
    items = {}
    for d in sorted((MP / "formal/tasks").iterdir()):
        row = json.loads((d / "search.json").read_text())
        sha = row.get("selected_action_sha256")
        if not row["search"]["result"]["satisfied"] or not sha:
            continue
        p = next(p for p in row["search"]["result"]["private_proposals"] if p["proposal_sha256"] == sha)
        key = f"{row['workload_id']}|{names[row['workload_id']][sha]}"
        it = items.setdefault(key, {"key": key, "workload_id": row["workload_id"], "preset": names[row["workload_id"]][sha],
                                    "proposal": p["proposal"], "proposal_sha256": sha, "arms": []})
        if it["proposal_sha256"] != sha:
            raise ValueError("preset hash mismatch across arms")
        it["arms"].append(row["arm"])
    order = sorted(items.values(), key=lambda it: it["key"])
    random.Random(20261114).shuffle(order)
    for i, it in enumerate(order):
        it["worker"] = i % 2
    out.write_text(json.dumps({"manifest_protocol_sha256": manifest["protocol_sha256"], "items": order}, indent=1))
    print(len(order), "distinct (workload, preset) items;", sum(len(it["arms"]) for it in order), "arm selections")


def run(items_path: Path, worker: int, out: Path) -> None:
    doc = json.loads(items_path.read_text())
    manifest = json.loads((MP / "formal/manifest.json").read_text())
    wls = {w["workload_id"]: w for w in manifest["workloads"]}
    mine = [it for it in doc["items"] if it["worker"] == worker]
    for repeat in range(6):
        for it in mine:
            d = out / it["key"].replace("|", "__").replace("::", "--")
            path = d / f"replay-{repeat}.json"
            if path.exists():
                continue
            d.mkdir(parents=True, exist_ok=True)
            proposal = FormalActionProposal.model_validate(it["proposal"])
            if formal_proposal_sha256(proposal) != it["proposal_sha256"]:
                raise ValueError("proposal hash mismatch")
            data = deepcopy(wls[it["workload_id"]])
            data["contract"].update(proposal_budget=1, trusted_execution_budget=1)
            t0 = time.time()
            replay = run_formal_workload_isolated(
                run_id=f"addendum-replay-{d.name}-{repeat}", protocol_sha256=manifest["protocol_sha256"],
                arm_id=it["arms"][0], workload=FormalWorkload.model_validate(data),
                proposer=ScriptedFormalProposer(responses=[proposal.model_dump_json()]), epsilon_b=manifest["epsilon_b"],
                stop_on_first_accepted=True, allowed_action_sha256s=(it["proposal_sha256"],),
                selection_objective=manifest["selection_objective"], worker_timeout_sec=manifest["worker_timeout_sec"])
            metrics = _deployment_execution_metrics(replay, replay.result.run.executions if replay.result else [])
            fields = ("preprocess_time_sec", "setup_time_sec", "solve_time_sec")
            metrics["deployment_time_sec"] = (sum(metrics[k] for k in fields) if metrics["accepted"]
                                              and all(metrics[k] is not None for k in fields) else None)
            atomic_write_json(path, dict(key=it["key"], workload_id=it["workload_id"], preset=it["preset"],
                                         arms=it["arms"], repeat_index=repeat, warmup=repeat == 0, started=t0,
                                         worker=worker, **metrics))
            print(json.dumps({"w": worker, "r": repeat, "key": it["key"], "acc": metrics["accepted"],
                              "dep": metrics["deployment_time_sec"]}), flush=True)


def load(items_path: Path, worker: int, flag: Path, out: Path) -> None:
    """Keep the second core loaded (same kind of replay work, results discarded) until `flag` exists."""
    doc = json.loads(items_path.read_text())
    manifest = json.loads((MP / "formal/manifest.json").read_text())
    wls = {w["workload_id"]: w for w in manifest["workloads"]}
    mine = [it for it in doc["items"] if it["worker"] == worker]
    n = 0
    while not flag.exists():
        it = mine[n % len(mine)]
        data = deepcopy(wls[it["workload_id"]])
        data["contract"].update(proposal_budget=1, trusted_execution_budget=1)
        run_formal_workload_isolated(
            run_id=f"addendum-load-{n}", protocol_sha256=manifest["protocol_sha256"], arm_id=it["arms"][0],
            workload=FormalWorkload.model_validate(data),
            proposer=ScriptedFormalProposer(responses=[FormalActionProposal.model_validate(it["proposal"]).model_dump_json()]),
            epsilon_b=manifest["epsilon_b"], stop_on_first_accepted=True, allowed_action_sha256s=(it["proposal_sha256"],),
            selection_objective=manifest["selection_objective"], worker_timeout_sec=manifest["worker_timeout_sec"])
        n += 1
    out.mkdir(parents=True, exist_ok=True)
    (out / f"load_w{worker}.json").write_text(json.dumps({"load_runs": n, "ended": time.time()}))


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("items")
    p.add_argument("output", type=Path)
    p = sub.add_parser("run")
    p.add_argument("items", type=Path)
    p.add_argument("--worker", type=int, required=True)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("load")
    p.add_argument("items", type=Path)
    p.add_argument("--worker", type=int, required=True)
    p.add_argument("--until", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    if a.cmd == "items":
        build_items(a.output)
    elif a.cmd == "run":
        run(a.items, a.worker, a.output)
    else:
        load(a.items, a.worker, a.until, a.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
