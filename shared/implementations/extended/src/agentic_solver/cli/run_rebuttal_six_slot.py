"""Task 01: isolated, auditable six-slot feedback ablation on current ATSolver.

No legacy result is imported. Preparing/checking a plan never calls a provider.
Formal execution requires a locally frozen Linux/native environment and explicit
--allow-live-api. Partial/infrastructure failures are not silently re-run.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

from agentic_solver.formal_protocol.environment import configure_deterministic_numeric_environment

configure_deterministic_numeric_environment()

from agentic_solver.benchmark.cases import materialize_case
from agentic_solver.config import enable_live_api_for_process, live_provider_authorization
from agentic_solver.evidence.render import render_views
from agentic_solver.formal_protocol.contribution_context import _load_knowledge, _retrieve_knowledge
from agentic_solver.formal_protocol.fingerprints import numeric_array_fingerprint, sparse_matrix_fingerprint
from agentic_solver.formal_protocol.manifest import canonical_sha256, formal_proposal_sha256
from agentic_solver.formal_protocol.native_execution import NativeDriverSettings
from agentic_solver.formal_protocol.projector import project_workload_card
from agentic_solver.formal_protocol.proposer import ScriptedFormalProposer, project_formal_tool_call
from agentic_solver.formal_protocol.reporting import atomic_write_json
from agentic_solver.formal_protocol.retiming import _deployment_execution_metrics, _selected_private_proposals
from agentic_solver.formal_protocol.schemas import (
    FormalProviderPlan, FormalWorkload, IsolatedFormalWorkloadResult,
    SequentialATSolverProtocol,
)
from agentic_solver.formal_protocol.worker import environment_fingerprint, run_formal_workload_isolated
from agentic_solver.profiling.matrix_profile import profile_matrix
from agentic_solver.providers.gemini import GeminiChatClient, ImagePart
from agentic_solver.providers.openai_chat import OpenAIChatClient

ROOT = Path(__file__).resolve().parents[3]
BASE_PLAN = ROOT / "study/four_contributions_v3/plans/mechanism_rq1_matched_feedback.candidate.json"
KNOWLEDGE = "configs/knowledge/student-v1.json"
ARMS = ("independent", "tried_list", "scalar", "structured_neutral", "atsolver_full")
PANELS = ("structure_natural", "structure_rcm", "magnitude_positive", "magnitude_negative")
BASE_COMMIT = "078ce1cb44e91f3bbe0dd70379febb97c6eb8915"
COMPARISONS = (
    "tried_list-independent", "scalar-tried_list",
    "structured_neutral-tried_list", "structured_neutral-scalar",
    "atsolver_full-tried_list", "atsolver_full-independent",
    "atsolver_full-structured_neutral",
)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_snapshot() -> dict[str, str]:
    patterns = ("src/**/*.py", "native/**/*.c", "native/**/*.cc", "native/**/*.cpp",
                "native/**/*.h", "native/**/*.hpp", "native/**/*.hxx", "native/**/*.cmake",
                "native/**/CMakeLists.txt", "scripts/**/*.sh", "scripts/**/*.py",
                "configs/**/*.json", "configs/**/*.yaml", "configs/**/*.yml",
                "pyproject.toml", "uv.lock", "Makefile", ".python-version",
                str(BASE_PLAN.relative_to(ROOT)))
    return {str(p.relative_to(ROOT)): sha_file(p)
            for p in sorted({p for pattern in patterns for p in ROOT.glob(pattern) if p.is_file()})}


def protocol_hash(plan: dict) -> str:
    return canonical_sha256({k: v for k, v in plan.items() if k != "protocol_sha256"})


def _prepared_workloads(base: dict) -> list[dict]:
    """Derive the approved population and contract, never a mutable draft's domain."""
    workloads = []
    for item in base["workloads"]:
        data = json.loads(json.dumps(item["workload"]))
        contract = data["contract"]
        if (contract["regime"], contract["system_count"], contract["rhs_count"]) != ("S", 1, 1):
            raise ValueError("Task 01 requires single-system single-RHS inputs")
        contract.update(proposal_budget=6, trusted_execution_budget=6,
                        allow_direct=False, available_backends=["hypre_native_session"],
                        per_action_timeout_sec=120.0,
                        workload_deadline_sec=900.0,
                        incumbent_min_relative_improvement=0.05,
                        incumbent_min_absolute_improvement_sec=0.0,
                        search_stopping_rule="fixed_horizon")
        contract["admissible_solvers"] = [s for s in contract["admissible_solvers"] if s != "direct"]
        capability = contract["capability_record"]
        capability["available_components"] = ["hypre_native_session"]
        capability["backend_versions"] = {}
        capability["environment_fingerprint_sha256"] = None
        contract["contract_id"] = "task01::" + canonical_sha256({k: v for k, v in contract.items() if k != "contract_id"})
        workloads.append(FormalWorkload.model_validate(data).model_dump(mode="json"))
    if len(workloads) != 35 or len({w["workload_id"] for w in workloads}) != 35:
        raise ValueError("The primary Task 01 population must have exactly 35 unique workloads")
    return workloads


def prepare_plan(args) -> dict:
    repetitions = getattr(args, "repetitions", 1)
    if type(repetitions) is not int or repetitions != 1:
        raise ValueError("Task 01 fixes model repetitions to 1 per matrix and arm")
    if args.action_timeout != 120.0 or args.numerical_budget != 900.0:
        raise ValueError("Task 01 fixes numerical limits at 120 s per action and 900 s cumulative")
    if sha_file(args.base_plan) != sha_file(BASE_PLAN):
        raise ValueError("Task 01 requires the approved 35-matrix base population")
    base = read_json(args.base_plan)
    provider = dict(base["provider"])
    # Old price quotations are not evidence of the new run's actual tariff.
    for field in ("input_price_per_million_usd", "output_price_per_million_usd",
                  "cache_read_price_per_million_usd", "cache_creation_price_per_million_usd", "pricing_source"):
        provider[field] = None
    if args.provider_config:
        provider = read_json(args.provider_config)
    provider = FormalProviderPlan.model_validate(provider).model_dump(mode="json")
    if provider["provider"] not in {"openai", "gemini"}:
        raise ValueError("Task 01 currently audits OpenAI and Gemini image transports only")
    workloads = _prepared_workloads(base)
    sources = source_snapshot()
    retry = provider["retry_policy"]
    worker_timeout = args.numerical_budget + 6 * (
        provider["timeout_sec"] * retry["max_attempts"] + retry["max_total_retry_sleep_sec"]
    ) + 300
    return {
        "schema_version": "atsolver-rebuttal-task01-v1", "state": "draft",
        "baseline_git_commit": BASE_COMMIT, "base_plan_sha256": sha_file(args.base_plan),
        "source_files": sources, "source_snapshot_sha256": canonical_sha256(sources),
        "arms": list(ARMS), "repetitions": list(range(repetitions)), "workloads": workloads,
        "provider": provider, "selection_objective": "solve_time",
        "fixed_proposal_horizon": True, "epsilon_b": 1e-15,
        "knowledge_path": KNOWLEDGE, "knowledge_limit": 3,
        "panels": list(PANELS), "renderer": {"bins": 128, "resolution": 512},
        "replay": {"warmups": 1, "measured_repetitions": 5},
        "worker_timeout_sec": worker_timeout, "order_seed": 20261108,
        "comparisons": list(COMPARISONS),
        "scope": "new matched six-slot study; not an exact reproduction of historical E1",
        "prompt_reference": {
            "full": "core_comparison_v1/structured_free_parent/expert_guided",
            "neutral": "shared_six_slot_instruction_plus_same_compiled_expert_prior",
            "full_dynamic_remaining_budget": True,
            "neutral_budget_visibility": "fixed_total_6_6_only",
        },
        "cost_definitions": {
            "search": "actual input preparation plus isolated online search wall time",
            "deployment": "preprocess + setup + solve; verification reported separately",
            "replay": "fresh process and setup for every warmup/measured repeat; no reselection",
        },
    }


def validate_plan(plan: dict, *, frozen: bool = False) -> None:
    if plan.get("schema_version") != "atsolver-rebuttal-task01-v1":
        raise ValueError("Unsupported Task 01 schema")
    if plan["arms"] != list(ARMS):
        raise ValueError("Task 01 arms changed")
    repetitions = plan["repetitions"]
    if (repetitions != [0]
            or any(type(rep) is not int for rep in repetitions)):
        raise ValueError("Task 01 requires repetitions [0]")
    if len(plan["workloads"]) != 35 or len({w["workload_id"] for w in plan["workloads"]}) != 35:
        raise ValueError("Task 01 requires 35 unique workloads")
    if plan["selection_objective"] != "solve_time" or plan["fixed_proposal_horizon"] is not True:
        raise ValueError("Task 01 selection/horizon mismatch")
    if plan["source_files"] != source_snapshot() or plan["source_snapshot_sha256"] != canonical_sha256(plan["source_files"]):
        raise ValueError("Source files changed; prepare and freeze a new plan, never mix runs")
    if (plan["panels"] != list(PANELS)
            or plan["replay"] != {"warmups": 1, "measured_repetitions": 5}
            or plan.get("renderer") != {"bins": 128, "resolution": 512}
            or plan.get("knowledge_path") != KNOWLEDGE
            or type(plan.get("knowledge_limit")) is not int or plan["knowledge_limit"] != 3
            or plan.get("epsilon_b") != 1e-15
            or plan.get("comparisons") != list(COMPARISONS)):
        raise ValueError("Task 01 image/replay protocol changed")
    provider = FormalProviderPlan.model_validate(plan["provider"])
    if provider.provider not in {"openai", "gemini"}:
        raise ValueError("Task 01 requires an audited OpenAI/Gemini provider")
    if (plan.get("base_plan_sha256") != sha_file(BASE_PLAN)
            or plan.get("baseline_git_commit") != BASE_COMMIT):
        raise ValueError("Task 01 base population/source binding changed")
    expected = {w["workload_id"]: w for w in _prepared_workloads(read_json(BASE_PLAN))}
    for data in plan["workloads"]:
        w = FormalWorkload.model_validate(data)
        c = w.contract
        if (c.regime, c.proposal_budget, c.trusted_execution_budget) != ("S", 6, 6):
            raise ValueError("Invalid workload budget")
        if c.allow_direct or "direct" in c.admissible_solvers or c.available_backends != ["hypre_native_session"]:
            raise ValueError("Task 01 is iterative-only")
        actual = w.model_dump(mode="json")
        approved = expected.get(w.workload_id)
        if approved is None:
            raise ValueError("Task 01 population changed")
        # Host identity and CPU count are filled by freeze, not design variables.
        for candidate in (actual, approved):
            candidate["contract"].pop("contract_id", None)
            capability = candidate["contract"]["capability_record"]
            capability.pop("environment_fingerprint_sha256", None)
            capability.pop("logical_cpu_count", None)
        if actual != approved:
            raise ValueError("Task 01 population/contract differs from the approved design")
    retry = provider.retry_policy
    expected_timeout = 900.0 + 6 * (
        provider.timeout_sec * retry.max_attempts + retry.max_total_retry_sleep_sec
    ) + 300
    if plan.get("worker_timeout_sec") != expected_timeout:
        raise ValueError("Task 01 outer timeout does not cover its frozen provider/numerical budget")
    if frozen and (plan.get("state") != "frozen" or plan.get("protocol_sha256") != protocol_hash(plan)):
        raise ValueError("A valid frozen plan is required")


def native_binding() -> dict:
    if sys.platform != "linux":
        raise ValueError("Formal Task 01 requires Linux + cgroup v2; macOS is offline-test only")
    settings = NativeDriverSettings.from_environment(ROOT)
    if not settings.formal_resources:
        raise ValueError("Use scripts/with_native_cgroup.sh (or the approved Slurm wrapper)")
    settings.validate_for_backends(["hypre_native_session"])
    if not settings.cgroup_parent or not (settings.cgroup_parent / "cgroup.controllers").is_file():
        raise ValueError("Native cgroup-v2 parent is missing")
    return {
        "environment_fingerprint_sha256": environment_fingerprint(),
        "hypre_executable_sha256": sha_file(settings.hypre_executable),
        "hypre_receipt_sha256": sha_file(settings.hypre_build_receipt),
        "resource_launcher_sha256": settings.resource_launcher_sha256,
        "cgroup_scope_mode": settings.cgroup_scope_mode,
        "machine": platform.machine(), "processor": platform.processor(),
        "logical_cpu_count": os.cpu_count(),
    }


def prepare_input(plan: dict, workload: FormalWorkload):
    case = materialize_case(workload.case_specs[0])
    card = project_workload_card(
        profile=profile_matrix(case), constraint_metadata=[case.metadata],
        contract=workload.contract, remaining_proposals=6, remaining_executions=6,
    )
    knowledge, retrieval = _retrieve_knowledge(
        payload=_load_knowledge(ROOT / plan["knowledge_path"]),
        query=card.model_dump(mode="json"), limit=plan["knowledge_limit"],
    )
    if len(knowledge) != 3:
        raise ValueError("Task 01 requires exactly three bound knowledge records")
    views = render_views(case.A, **plan["renderer"])
    images = [ImagePart(panel_id=name, png_bytes=value) for name, value in zip(PANELS, (
        views.structure_png, views.structure_rcm_png, views.positive_png, views.negative_png))]
    audit = {
        "matrix_sha256": sparse_matrix_fingerprint(case.A),
        "rhs_sha256": numeric_array_fingerprint(case.b, domain="rhs"),
        "images": {image.panel_id: image.sha256 for image in images},
        "knowledge_sha256": canonical_sha256(knowledge),
        "knowledge_retrieval": retrieval,
        "public_card_sha256": canonical_sha256(card.model_dump(mode="json")),
        "render_statistics_sha256": canonical_sha256(dict(views.stats)),
    }
    return images, knowledge, dict(views.stats), audit


def check_inputs(plan: dict) -> dict:
    audits = {}
    failures = {}
    for data in plan["workloads"]:
        workload = FormalWorkload.model_validate(data)
        try:
            _, _, _, audits[workload.workload_id] = prepare_input(plan, workload)
        except Exception as exc:
            failures[workload.workload_id] = f"{type(exc).__name__}: {exc}"
    return {"ready": not failures, "inputs": audits, "failures": failures}


def freeze_plan(plan: dict) -> dict:
    validate_plan(plan)
    binding = native_binding()
    # Replace the old host identity, not the benchmark or numerical contract.
    for data in plan["workloads"]:
        capability = data["contract"]["capability_record"]
        capability["environment_fingerprint_sha256"] = binding["environment_fingerprint_sha256"]
        capability["logical_cpu_count"] = binding["logical_cpu_count"]
        data["contract"]["contract_id"] = "task01::" + canonical_sha256(
            {k: v for k, v in data["contract"].items() if k != "contract_id"})
    report = check_inputs(plan)
    if not report["ready"]:
        raise ValueError("Input preflight failed: " + json.dumps(report["failures"], ensure_ascii=False))
    plan.update(state="frozen", native_binding=binding, input_audits=report["inputs"])
    plan["protocol_sha256"] = protocol_hash(plan)
    return plan


def client_for(plan: dict, images: list[ImagePart]):
    p = FormalProviderPlan.model_validate(plan["provider"])
    common = dict(model=p.model_id, temperature=p.temperature, max_output_tokens=p.max_completion_tokens,
                  timeout_sec=p.timeout_sec, retry_policy=p.retry_policy,
                  input_price_per_million_usd=p.input_price_per_million_usd,
                  output_price_per_million_usd=p.output_price_per_million_usd,
                  pricing_source=p.pricing_source, response_tool_call_adapter=project_formal_tool_call)
    if p.provider == "openai":
        client = OpenAIChatClient(**common, reasoning_effort=p.effort,
                                  cache_read_price_per_million_usd=p.cache_read_price_per_million_usd,
                                  cache_creation_price_per_million_usd=p.cache_creation_price_per_million_usd)
    elif p.provider == "gemini":
        client = GeminiChatClient(**common, thinking_level=p.thinking_level)
    else:
        raise ValueError("Unsupported audited vision provider")
    client.attach_images(images, canonical_panel_order=list(PANELS))
    return client


def task_order(plan: dict, kind: str) -> list[tuple[dict, int, str]]:
    # Rotate/permutate within each matrix/repetition block, not arm-by-arm batches.
    workloads = sorted(plan["workloads"], key=lambda w: canonical_sha256([plan["order_seed"], w["workload_id"]]))
    if kind == "smoke":
        workloads = workloads[:1]
    tasks = []
    for rep in ([0] if kind == "smoke" else plan["repetitions"]):
        for workload in workloads:
            arms = sorted(ARMS, key=lambda a: canonical_sha256([plan["order_seed"], rep, workload["workload_id"], a]))
            tasks.extend((workload, rep, arm) for arm in arms)
    return tasks


def task_id(workload_id: str, repetition: int, arm: str) -> str:
    return f"{canonical_sha256(workload_id)[:16]}-r{repetition}-{arm}"


def run_manifest(plan: dict, output: Path, kind: str) -> dict:
    manifest = dict(plan, run_kind=kind)
    if kind == "smoke":
        manifest["workloads"] = [task_order(plan, kind)[0][0]]
        manifest["repetitions"] = [0]
    path = output / "manifest.json"
    if path.exists():
        if read_json(path) != manifest:
            raise ValueError("Output directory belongs to another protocol/run kind")
    else:
        if output.exists() and any(output.iterdir()):
            raise ValueError("Nonempty output directory has no compatible manifest")
        output.mkdir(parents=True, exist_ok=True)
        atomic_write_json(path, manifest)
    return manifest


def common_row(plan: dict, workload: FormalWorkload, rep: int, arm: str, kind: str) -> dict:
    return {"protocol_sha256": plan["protocol_sha256"],
            "source_snapshot_sha256": plan["source_snapshot_sha256"],
            "workload_id": workload.workload_id, "repetition": rep, "arm": arm, "run_kind": kind}


def infrastructure_failed(result: IsolatedFormalWorkloadResult) -> bool:
    if result.result is None or result.worker_error is not None or result.worker_audit.timed_out:
        return True
    if any(p.terminal_outcome == "provider_failed" or p.parse_status == "not_received"
           for p in result.result.run.proposals):
        return True
    if any(p.status == "provider_failed" for p in result.result.private_provider_attempts):
        return True
    return any(e.failure_label == "worker_infrastructure_failure" for e in result.result.run.executions)


def validate_search_row(row: dict, plan: dict, workload: FormalWorkload, rep: int, arm: str, kind: str):
    if any(row.get(k) != v for k, v in common_row(plan, workload, rep, arm, kind).items()):
        raise ValueError("Search record identity/source binding mismatch")
    if plan.get("schema_version") == "atsolver-rebuttal-task01-v1":
        expected_input = plan.get("input_audits", {}).get(workload.workload_id)
        if expected_input is None or row.get("input_audit") != expected_input:
            raise ValueError("Search input audit differs from the frozen inputs")
    result = IsolatedFormalWorkloadResult.model_validate(row["search"])
    if row.get("status") != "completed" or infrastructure_failed(result):
        raise ValueError("Infrastructure failure retained; inspection is required before retrying")
    run = result.result.run
    if (run.protocol_sha256, run.workload_id, run.arm_id) != (plan["protocol_sha256"], workload.workload_id, arm):
        raise ValueError("Inner search identity mismatch")
    if result.result.accepted_action_sha256 != row.get("selected_action_sha256"):
        raise ValueError("Selected action binding mismatch")
    return result


def validate_replay_row(row: dict, expected: dict) -> None:
    if any(row.get(k) != v for k, v in expected.items()):
        raise ValueError("Replay resume binding mismatch")
    index = row.get("repeat_index")
    if (type(index) is not int or index not in range(6)
            or type(row.get("warmup")) is not bool or row["warmup"] != (index == 0)):
        raise ValueError("Replay index/warmup mismatch")
    replay = IsolatedFormalWorkloadResult.model_validate(row["replay"])
    if infrastructure_failed(replay):
        raise ValueError("Replay infrastructure failure retained; inspect before retry")
    result = replay.result
    run = result.run
    if (run.protocol_sha256, run.workload_id, run.arm_id) != (
        expected["protocol_sha256"], expected["workload_id"], expected["arm"]
    ):
        raise ValueError("Replay inner identity mismatch")
    selected = expected["selected_action_sha256"]
    if any(e.action_sha256 != selected for e in run.executions):
        raise ValueError("Replay inner action hash mismatch")
    if result.satisfied and (len(run.executions) != 1 or result.accepted_action_sha256 != selected):
        raise ValueError("Accepted replay does not identify the selected action")
    metrics = _deployment_execution_metrics(replay, run.executions)
    for key in ("accepted", "solve_time_sec", "preprocess_time_sec", "setup_time_sec", "verify_time_sec"):
        if row.get(key) != metrics[key]:
            raise ValueError(f"Replay summary disagrees with its execution ledger: {key}")
    phases = ("preprocess_time_sec", "setup_time_sec", "solve_time_sec")
    deployment = (sum(metrics[key] for key in phases)
                  if metrics["accepted"] and all(metrics[key] is not None for key in phases)
                  else None)
    if row.get("deployment_time_sec") != deployment:
        raise ValueError("Replay deployment summary disagrees with its execution ledger")


def execute_searches(plan: dict, output: Path, kind: str, allow_live: bool) -> None:
    validate_plan(plan, frozen=True)
    if native_binding() != plan["native_binding"]:
        raise ValueError("Native environment drifted from the frozen plan")
    if not allow_live:
        raise ValueError("Live execution requires --allow-live-api; no hidden calls or fallback")
    # Validate the entire selected population before any paid request.
    preflight = check_inputs(plan)
    if not preflight["ready"] or preflight["inputs"] != plan["input_audits"]:
        raise ValueError("Inputs differ from the frozen plan; inspect with check --inputs")
    enable_live_api_for_process()
    authorization = live_provider_authorization(plan["provider"]["provider"])
    if not authorization.authorized:
        raise ValueError(authorization.skip_message or "Live provider is not authorized")
    run_manifest(plan, output, kind)
    from agentic_solver.formal_protocol.rebuttal_feedback import AuditedFormalChatClient, make_rebuttal_proposer

    for data, rep, arm in task_order(plan, kind):
        workload = FormalWorkload.model_validate(data)
        tid = task_id(workload.workload_id, rep, arm)
        directory = output / "tasks" / tid
        record_path = directory / "search.json"
        if record_path.exists():
            row = read_json(record_path)
            validate_search_row(row, plan, workload, rep, arm, kind)
            continue
        directory.mkdir(parents=True, exist_ok=True)
        # O_EXCL prevents concurrent launch or unaccounted retry after interruption.
        with (directory / "started.json").open("x", encoding="utf-8") as handle:
            json.dump(common_row(plan, workload, rep, arm, kind), handle)
        start = time.perf_counter()
        images, knowledge, stats, input_audit = prepare_input(plan, workload)
        if input_audit != plan["input_audits"][workload.workload_id]:
            raise ValueError("Per-search input drift")
        client = AuditedFormalChatClient(client_for(plan, images), directory / "provider_audit.jsonl")
        proposer = make_rebuttal_proposer(client, arm)
        preparation_time = time.perf_counter() - start
        result = run_formal_workload_isolated(
            run_id=tid, protocol_sha256=plan["protocol_sha256"], arm_id=arm,
            workload=workload, proposer=proposer, epsilon_b=plan["epsilon_b"],
            retrieved_experience=knowledge, matrix_render_statistics=stats,
            history_visibility="structured", stop_on_first_accepted=False,
            freeze_public_budget_state=arm != "atsolver_full", selection_objective="solve_time",
            fixed_proposal_horizon=True, stop_policy="trusted_admissibility",
            sequential_atsolver_protocol=SequentialATSolverProtocol() if arm == "atsolver_full" else None,
            worker_timeout_sec=plan["worker_timeout_sec"],
        )
        row = dict(common_row(plan, workload, rep, arm, kind),
                   status="infrastructure_error" if infrastructure_failed(result) else "completed",
                   search=result.model_dump(mode="json"),
                   selected_action_sha256=result.result.accepted_action_sha256 if result.result else None,
                   input_audit=input_audit, input_preparation_time_sec=preparation_time,
                   search_wall_time_sec=time.perf_counter() - start)
        atomic_write_json(record_path, row)
        print(json.dumps({"task": tid, "status": row["status"],
                          "satisfied": result.result.satisfied if result.result else None}), flush=True)
        if row["status"] != "completed":
            raise RuntimeError(f"Stopped on infrastructure failure: {tid}; recorded, not counted as numerical failure")


def execute_replay(plan: dict, output: Path, kind: str) -> None:
    validate_plan(plan, frozen=True)
    if native_binding() != plan["native_binding"]:
        raise ValueError("Replay must use the same frozen native environment")
    preflight = check_inputs(plan)
    if not preflight["ready"] or preflight["inputs"] != plan["input_audits"]:
        raise ValueError("Replay inputs differ from the frozen plan")
    run_manifest(plan, output, kind)
    # Do not start replay while an online search remains unfinished.
    for data, rep, arm in task_order(plan, kind):
        workload = FormalWorkload.model_validate(data)
        path = output / "tasks" / task_id(workload.workload_id, rep, arm) / "search.json"
        if not path.is_file():
            raise ValueError("Complete all assigned searches before starting replay")
        validate_search_row(read_json(path), plan, workload, rep, arm, kind)
    # Interleave repeats and arms; never select a different configuration on replay.
    for repeat_index in range(6):
        for data, rep, arm in task_order(plan, kind):
            workload = FormalWorkload.model_validate(data)
            directory = output / "tasks" / task_id(workload.workload_id, rep, arm)
            if not (directory / "search.json").is_file():
                raise ValueError("Complete search records are required before replay")
            row = read_json(directory / "search.json")
            search = validate_search_row(row, plan, workload, rep, arm, kind)
            if not search.result or not search.result.satisfied:
                continue
            proposals = _selected_private_proposals(search.result, mode="selected_incumbent")
            if len(proposals) != 1 or proposals[0].proposal_sha256 != row["selected_action_sha256"]:
                raise ValueError("Selected S incumbent does not resolve to exactly one accepted proposal")
            if formal_proposal_sha256(proposals[0].proposal) != row["selected_action_sha256"]:
                raise ValueError("Selected proposal content hash mismatch before replay")
            path = directory / f"replay-{repeat_index}.json"
            if path.exists():
                existing = read_json(path)
                expected = dict(common_row(plan, workload, rep, arm, kind),
                                selected_action_sha256=row["selected_action_sha256"],
                                repeat_index=repeat_index, warmup=repeat_index == 0)
                validate_replay_row(existing, expected)
                continue
            with (directory / f"replay-{repeat_index}.started.json").open("x", encoding="utf-8") as handle:
                json.dump({"selected_action_sha256": row["selected_action_sha256"]}, handle)
            replay_data = workload.model_dump(mode="json")
            replay_data["contract"].update(proposal_budget=1, trusted_execution_budget=1)
            replay_workload = FormalWorkload.model_validate(replay_data)
            replay = run_formal_workload_isolated(
                run_id=f"replay-{directory.name}-{repeat_index}", protocol_sha256=plan["protocol_sha256"], arm_id=arm,
                workload=replay_workload, proposer=ScriptedFormalProposer(responses=[proposals[0].proposal.model_dump_json()]),
                epsilon_b=plan["epsilon_b"], stop_on_first_accepted=True, selection_objective="solve_time",
                worker_timeout_sec=plan["worker_timeout_sec"],
            )
            executions = replay.result.run.executions if replay.result else []
            if any(e.action_sha256 != row["selected_action_sha256"] for e in executions):
                raise ValueError("Replay executed a different action than the frozen selected configuration")
            metrics = _deployment_execution_metrics(replay, executions)
            # Legacy helper's deployment includes verification: explicitly separate here.
            fields = ("preprocess_time_sec", "setup_time_sec", "solve_time_sec")
            metrics["deployment_time_sec"] = sum(metrics[k] for k in fields) if metrics["accepted"] and all(metrics[k] is not None for k in fields) else None
            record = dict(common_row(plan, workload, rep, arm, kind), **metrics,
                          selected_action_sha256=row["selected_action_sha256"],
                          repeat_index=repeat_index, warmup=repeat_index == 0,
                          replay=replay.model_dump(mode="json"))
            atomic_write_json(path, record)
            if infrastructure_failed(replay):
                raise RuntimeError(f"Replay infrastructure failure retained: {path}")
            validate_replay_row(record, dict(common_row(plan, workload, rep, arm, kind),
                                           selected_action_sha256=row["selected_action_sha256"],
                                           repeat_index=repeat_index, warmup=repeat_index == 0))


def summarize(output: Path) -> dict:
    from agentic_solver.formal_protocol.rebuttal_analysis import analyze_task01
    manifest = read_json(output / "manifest.json")
    tasks = [read_json(p) for p in sorted((output / "tasks").glob("*/search.json"))]
    replays = [read_json(p) for p in sorted((output / "tasks").glob("*/replay-*.json")) if ".started." not in p.name]
    workloads = {w["workload_id"]: FormalWorkload.model_validate(w) for w in manifest["workloads"]}
    bound_searches = {}
    for row in tasks:
        key = (row["workload_id"], row["repetition"], row["arm"])
        workload = workloads.get(key[0])
        if workload is None or key in bound_searches:
            raise ValueError("Duplicate or unassigned search record")
        if row["status"] == "completed":
            validate_search_row(row, manifest, workload, key[1], key[2], manifest["run_kind"])
        bound_searches[key] = row
    for row in replays:
        key = (row["workload_id"], row["repetition"], row["arm"])
        search = bound_searches.get(key)
        if search is None or search.get("status") != "completed":
            raise ValueError("Replay lacks a completed bound search")
        validate_replay_row(row, dict(
            common_row(manifest, workloads[key[0]], key[1], key[2], manifest["run_kind"]),
            selected_action_sha256=search["selected_action_sha256"],
            repeat_index=row["repeat_index"], warmup=row["repeat_index"] == 0,
        ))
    result = analyze_task01(manifest, tasks, replays)
    atomic_write_json(output / "summary.json", result)
    # Flat source tables accompany the structured paired analysis.
    for name, rows in (("search_records", tasks), ("replay_records", replays)):
        flat = [{k: v for k, v in row.items() if not isinstance(v, (dict, list))} for row in rows]
        if flat:
            with (output / f"{name}.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=sorted(set().union(*(r.keys() for r in flat))))
                writer.writeheader()
                writer.writerows(flat)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Create draft; no provider/numerical calls")
    prepare.add_argument("--base-plan", type=Path, default=BASE_PLAN)
    prepare.add_argument("--provider-config", type=Path)
    prepare.add_argument("--repetitions", type=int, choices=(1,), default=1,
                         help="Fixed at 1 model search per matrix and arm; numerical replay stays 1+5")
    prepare.add_argument("--action-timeout", type=float, default=120.0)
    prepare.add_argument("--numerical-budget", type=float, default=900.0)
    prepare.add_argument("--output", type=Path, required=True)
    for name in ("check", "freeze", "run", "replay"):
        sub = commands.add_parser(name)
        sub.add_argument("--plan", type=Path, required=True)
        if name == "check":
            sub.add_argument("--inputs", action="store_true")
            sub.add_argument("--native", action="store_true")
            sub.add_argument("--output", type=Path)
        else:
            sub.add_argument("--output", type=Path, required=True)
        if name in {"run", "replay"}:
            sub.add_argument("--kind", choices=("smoke", "formal"), required=True)
        if name == "run":
            sub.add_argument("--allow-live-api", action="store_true")
    report = commands.add_parser("summarize")
    report.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        if args.output.exists():
            raise ValueError("Refusing to overwrite an existing plan")
        result = prepare_plan(args)
        atomic_write_json(args.output, result)
        searches = len(result["arms"]) * len(result["workloads"]) * len(result["repetitions"])
        print(f"Draft: {args.output}; {len(result['arms'])} arms, {searches} searches, "
              f"<={6 * searches} logical proposals")
    elif args.command == "summarize":
        summarize(args.output)
        print(args.output / "summary.json")
    else:
        plan = read_json(args.plan)
        validate_plan(plan)
        if args.command == "check":
            result: dict[str, Any] = {"source_and_design_valid": True, "model": plan["provider"]["model_id"]}
            if args.inputs:
                result["input_check"] = check_inputs(plan)
            if args.native:
                result["native_binding"] = native_binding()
            if args.output:
                atomic_write_json(args.output, result)
            print(json.dumps(result, indent=2, ensure_ascii=False))
            return 0 if result.get("input_check", {}).get("ready", True) else 2
        elif args.command == "freeze":
            if args.output.exists():
                raise ValueError("Refusing to overwrite a frozen plan")
            atomic_write_json(args.output, freeze_plan(plan))
            print(args.output)
        elif args.command == "run":
            execute_searches(plan, args.output, args.kind, args.allow_live_api)
        elif args.command == "replay":
            execute_replay(plan, args.output, args.kind)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
