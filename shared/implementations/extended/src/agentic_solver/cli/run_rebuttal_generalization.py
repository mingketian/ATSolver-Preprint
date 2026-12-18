"""Task 7 source-family configuration and retrieval transfer, opt-in execution.

Independent from the frozen 35-matrix protocols. Preparation never calls an
API or numerical solver. All numerical executions use the same formal worker.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import dataclass, field
import json
from pathlib import Path
import time

from agentic_solver.cli import run_rebuttal_six_slot as base
from agentic_solver.cli import run_rebuttal_matched as matched
from agentic_solver.config import enable_live_api_for_process, live_provider_authorization
from agentic_solver.formal_protocol import rebuttal_generalization as data
from agentic_solver.formal_protocol.rebuttal_generalization_retrieval import (
    action_legal, load_bank, select_experience,
)
from agentic_solver.formal_protocol.rebuttal_feedback import (
    AuditedFormalChatClient, RebuttalMessageBuilder, make_rebuttal_proposer,
)
from agentic_solver.formal_protocol.rebuttal_smac import (
    DomainRestrictedProposer, SharedParameterDomain, make_parameter_proposer, parameter_domain_spec,
)
from agentic_solver.formal_protocol.proposer import ChatFormalProposer, ScriptedFormalProposer
from agentic_solver.formal_protocol.manifest import canonical_sha256, formal_proposal_sha256
from agentic_solver.formal_protocol.reporting import atomic_write_json
from agentic_solver.formal_protocol.retiming import _deployment_execution_metrics, _selected_private_proposals
from agentic_solver.formal_protocol.schemas import (
    FormalActionProposal, FormalProviderPlan, FormalWorkload, SequentialATSolverProtocol,
)
from agentic_solver.formal_protocol.worker import run_formal_workload_isolated
from agentic_solver.providers.schemas import ChatMessage

SCHEMA = "atsolver-rebuttal-generalization-v2"
ARMS = {"configuration": ["atsolver_parameters", "tried_list_parameters", "smac_parameters"],
        "retrieval": ["knowledge", "knowledge_experience"]}
REFERENCES = data.ROOT / "configs/rebuttal/task7_e5/fixed_recipes.json"
REFERENCE_SHA = "2c318c8d0720e896ddb8de64d5eb7ca1612db321f3c329d816fbae5b5ebbd79d"


def prepare_plan(args):
    if args.study not in ARMS:
        raise ValueError("Unknown Task 7 study")
    panel = getattr(args, "target_panel", "original10")
    targets = data.target_manifest(panel)
    provider = deepcopy(base.read_json(base.BASE_PLAN)["provider"])
    for key in ("input_price_per_million_usd", "output_price_per_million_usd", "cache_read_price_per_million_usd",
                "cache_creation_price_per_million_usd", "pricing_source"):
        provider[key] = None
    if args.provider_config:
        provider = base.read_json(args.provider_config)
    provider = FormalProviderPlan.model_validate(provider).model_dump(mode="json")
    sources = base.source_snapshot()
    retry = provider["retry_policy"]
    numerical_deadline = data.STUDY_CONTRACTS[args.study]["workload_deadline_sec"]
    plan = {
        "schema_version": SCHEMA, "state": "draft", "study_kind": args.study,
        "target_panel": panel,
        "source_files": sources, "source_snapshot_sha256": canonical_sha256(sources),
        "targets_sha256": data.file_sha256(data.target_path(panel)), "isolation_audit": data.source_isolation_audit(panel),
        "arms": ARMS[args.study], "repetitions": [0], "workloads": data.workloads(args.study, panel), "provider": provider,
        "selection_objective": "solve_time", "horizon": 6, "fixed_proposal_horizon": True,
        "parameter_domain": parameter_domain_spec() if args.study == "configuration" else None,
        "optimizer_versions": matched.optimizer_versions(), "knowledge_path": base.KNOWLEDGE,
        "knowledge_limit": 3, "panels": list(base.PANELS), "renderer": {"bins": 128, "resolution": 512},
        "replay": {"warmups": 1, "measured_repetitions": 5}, "epsilon_b": 1e-15, "order_seed": 20261109,
        "worker_timeout_sec": numerical_deadline + 6 * (provider["timeout_sec"] * retry["max_attempts"] + retry["max_total_retry_sleep_sec"]) + 300,
        "retrieval_protocol": "archived_E5_v3_all_six_rows_class_first_public_rank_no_online_update",
        "reference_recipe_sha256": REFERENCE_SHA,
        "definitions": {"population": "10 prespecified matrices, 4 source families across 3 collections; six Hohn matrices share one source family; descriptive family-stratified estimates",
            "scope": "current-runtime transfer extension, not exact historical E5 rerun",
            "contract_alignment": "7A: Task 3B 120/900 s and strict improvement; 7B: E5 300/2400 s and at least 5% incumbent improvement",
            "search": "actual arm-required input/retrieval preparation plus full isolated search",
            "timing": "joint successful/stable five-replay medians; verification separately reported",
            "target": "accepted stable replay solve <=1.05 times fastest stable predeclared fixed recipe; unavailable if no stable reference",
            "priors": "frozen LLM/knowledge and archived donor corpus; cold-start SMAC; no target results in prompts/corpus"},
    }
    if panel == "subset6":
        plan["definitions"]["population"] = (
            "6-matrix subset of the original ten-target study, selected afterward; "
            "4 source families across 3 collections; the two Hohn matrices share one family; "
            "statistics must use this subset's membership"
        )
        plan["definitions"]["target_selection"] = targets["selection"]
    validate_plan(plan)
    return plan


def validate_plan(plan, *, frozen=False):
    if plan.get("schema_version") != SCHEMA or plan.get("study_kind") not in ARMS:
        raise ValueError("Unsupported Task 7 plan")
    study = plan["study_kind"]
    panel = plan.get("target_panel", "original10")
    targets = data.target_manifest(panel)
    if plan["arms"] != ARMS[study] or plan["repetitions"] != [0] or type(plan["repetitions"][0]) is not int:
        raise ValueError("Task 7 arms/repetitions changed")
    expected = {w["workload_id"]: matched._workload_without_host_binding(w) for w in data.workloads(study, panel)}
    actual = {w["workload_id"]: matched._workload_without_host_binding(w) for w in plan["workloads"]}
    if len(plan["workloads"]) != len(targets["targets"]) or actual != expected:
        raise ValueError("Task 7 matrix/RHS/contract population changed")
    if (plan["targets_sha256"] != data.file_sha256(data.target_path(panel))
            or plan["isolation_audit"] != data.source_isolation_audit(panel)
            or plan["source_files"] != base.source_snapshot()
            or plan["source_snapshot_sha256"] != canonical_sha256(plan["source_files"])):
        raise ValueError("Task 7 source/input lineage drift; prepare a new plan")
    if (plan["horizon"] != 6 or plan["selection_objective"] != "solve_time" or plan["fixed_proposal_horizon"] is not True
            or plan["parameter_domain"] != (parameter_domain_spec() if study == "configuration" else None)
            or plan["replay"] != {"warmups": 1, "measured_repetitions": 5}
            or plan["panels"] != list(base.PANELS) or plan["renderer"] != {"bins": 128, "resolution": 512}
            or plan["knowledge_path"] != base.KNOWLEDGE or plan["knowledge_limit"] != 3
            or plan["epsilon_b"] != 1e-15 or plan["order_seed"] != 20261109
            or plan["optimizer_versions"] != matched.OPTIMIZER_VERSIONS
            or plan["optimizer_versions"] != matched.optimizer_versions()):
        raise ValueError("Task 7 protocol constants changed")
    provider = FormalProviderPlan.model_validate(plan["provider"])
    if provider.provider not in {"openai", "gemini"}:
        raise ValueError("Only audited OpenAI/Gemini transports supported")
    expected_timeout = data.STUDY_CONTRACTS[study]["workload_deadline_sec"] + 6 * (provider.timeout_sec * provider.retry_policy.max_attempts + provider.retry_policy.max_total_retry_sleep_sec) + 300
    if plan["worker_timeout_sec"] != expected_timeout:
        raise ValueError("Task 7 provider/worker timeout mismatch")
    load_bank()
    if data.file_sha256(REFERENCES) != REFERENCE_SHA or plan["reference_recipe_sha256"] != REFERENCE_SHA:
        raise ValueError("Fixed reference recipes changed")
    if frozen and (plan["state"] != "frozen" or plan.get("protocol_sha256") != base.protocol_hash(plan)):
        raise ValueError("Valid frozen Task 7 plan required")


def prepare_input(plan, workload, arm):
    # The shared implementation has no hard-coded population dependence.
    card, images, knowledge, stats, audit = matched.prepare_input(dict(plan, study_kind="s-parameters"), workload, evidence=arm != "smac_parameters")
    if arm == "knowledge_experience":
        cards, retrieval = select_experience(card, target_families=set(plan["isolation_audit"]["source_families"]))
        knowledge = knowledge + cards
        audit.update(experience_retrieval=retrieval, combined_context_sha256=canonical_sha256(knowledge))
    if plan["study_kind"] == "retrieval":
        audit["reference_recipe_hashes"] = {name: formal_proposal_sha256(p) for name, p in reference_proposals(card).items()}
    return card, images, knowledge, stats, audit


def check_inputs(plan):
    audits, failures = {}, {}
    files = data.check_matrix_files(plan.get("target_panel", "original10"))
    if not files["ready"]:
        return {"ready": False, "inputs": {}, "failures": files["failures"]}
    for row in plan["workloads"]:
        try:
            w = FormalWorkload.model_validate(row)
            audits[w.workload_id] = {arm: prepare_input(plan, w, arm)[-1] for arm in plan["arms"]}
        except Exception as exc:
            failures[row["workload_id"]] = f"{type(exc).__name__}: {exc}"
    return {"ready": not failures, "inputs": audits, "failures": failures}


def native_binding(plan):
    return base.native_binding()


def freeze_plan(plan):
    validate_plan(plan)
    result = deepcopy(plan)
    binding = native_binding(result)
    for row in result["workloads"]:
        c = row["contract"]
        c["capability_record"].update(environment_fingerprint_sha256=binding["environment_fingerprint_sha256"], logical_cpu_count=binding["logical_cpu_count"])
        c["contract_id"] = "task7::" + canonical_sha256({k: v for k, v in c.items() if k != "contract_id"})
    check = check_inputs(result)
    if not check["ready"]:
        raise ValueError("Task 7 input preflight failed: " + json.dumps(check["failures"]))
    result.update(state="frozen", native_binding=binding, input_audits=check["inputs"])
    result["protocol_sha256"] = base.protocol_hash(result)
    validate_plan(result, frozen=True)
    return result


def task_order(plan, kind):
    return matched.task_order(plan, kind)


def selected_tasks(plan, kind, arms=None):
    return matched.selected_tasks(plan, kind, arms)


def run_manifest(plan, output, kind):
    result = dict(plan, run_kind=kind)
    path = output / "manifest.json"
    if path.exists():
        if base.read_json(path) != result:
            raise ValueError("Output belongs to another Task 7 plan/run kind")
    else:
        if output.exists() and any(output.iterdir()):
            raise ValueError("Nonempty output without a bound Task 7 manifest")
        output.mkdir(parents=True, exist_ok=True)
        atomic_write_json(path, result)
    return result


def preflight_execution(plan):
    validate_plan(plan, frozen=True)
    if native_binding(plan) != plan["native_binding"]:
        raise ValueError("Task 7 native environment drift")
    check = check_inputs(plan)
    if not check["ready"] or check["inputs"] != plan["input_audits"]:
        raise ValueError("Task 7 inputs changed after freeze")


@dataclass
class TriedListParameterBuilder:
    domain: SharedParameterDomain
    neutral: RebuttalMessageBuilder = field(default_factory=lambda: RebuttalMessageBuilder("tried_list"))

    def __call__(self, card):
        messages = self.neutral(card)
        payload = json.loads(messages[1].content)
        payload["mandatory_shared_parameter_domain"] = self.domain.spec()
        system = messages[0].content + (
            " Use only mandatory_shared_parameter_domain: choose a listed branch, tune only its active fields within exact bounds, "
            "and keep all other fields/lifecycle at that branch template. Out-of-domain proposals are charged and rejected."
        )
        return [ChatMessage(role="system", content=system), ChatMessage(role="user", content=json.dumps(payload, sort_keys=True))]


def make_proposer(plan, arm, card, images, directory, seed):
    client = None if arm == "smac_parameters" else AuditedFormalChatClient(base.client_for(plan, images), directory / "provider_audit.jsonl")
    if plan["study_kind"] == "retrieval":
        return make_rebuttal_proposer(client, "atsolver_full")
    if arm == "tried_list_parameters":
        domain = SharedParameterDomain.from_card(card)
        return DomainRestrictedProposer(ChatFormalProposer(client=client, message_builder=TriedListParameterBuilder(domain)), domain)
    return make_parameter_proposer(arm, card, client=client, budget=6, seed=seed, trace_path=directory / "optimizer_trace.jsonl")


def validate_search_row(row, plan, workload, rep, arm, kind):
    isolated = base.validate_search_row(row, plan, workload, rep, arm, kind)
    if row.get("input_audit") != plan["input_audits"][workload.workload_id][arm]:
        raise ValueError("Task 7 executed input differs from frozen arm input")
    if plan["study_kind"] == "configuration":
        result = isolated.result
        if not result.public_cards:
            raise ValueError("Missing initial capability card")
        domain = SharedParameterDomain.from_card(result.public_cards[0])
        if domain.spec() != row["input_audit"]["parameter_domain"]:
            raise ValueError("Shared domain changed")
        proposals = {p.proposal_index: p for p in result.private_proposals}
        if len(proposals) != len(result.private_proposals):
            raise ValueError("Duplicate private proposal indices")
        for execution in result.run.executions:
            p = proposals.get(execution.source_proposal_index)
            if p is None or formal_proposal_sha256(p.proposal) != execution.action_sha256 or not domain.validate(p.proposal):
                raise ValueError("Execution escaped shared parameter domain")
    return isolated


def execute_searches(plan, output, kind, arms=None, allow_live=False):
    tasks = selected_tasks(plan, kind, arms)
    live = any(arm != "smac_parameters" for _, _, arm in tasks)
    if live and not allow_live:
        raise ValueError("LLM arms require --allow-live-api")
    preflight_execution(plan)
    if live:
        enable_live_api_for_process()
        auth = live_provider_authorization(plan["provider"]["provider"])
        if not auth.authorized:
            raise ValueError(auth.skip_message or "Provider not authorized")
    run_manifest(plan, output, kind)
    for raw, rep, arm in tasks:
        w = FormalWorkload.model_validate(raw)
        tid = base.task_id(w.workload_id, rep, arm)
        directory = output / "tasks" / tid
        path = directory / "search.json"
        if path.exists():
            validate_search_row(base.read_json(path), plan, w, rep, arm, kind)
            continue
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "started.json").open("x") as stream:
            json.dump(base.common_row(plan, w, rep, arm, kind), stream)
        start = time.perf_counter()
        card, images, knowledge, stats, audit = prepare_input(plan, w, arm)
        if audit != plan["input_audits"][w.workload_id][arm]:
            raise ValueError("Task input drift")
        seed = int(canonical_sha256([plan["order_seed"], w.workload_id, rep])[:8], 16)
        proposer = make_proposer(plan, arm, card, images, directory, seed)
        preparation = time.perf_counter() - start
        result = run_formal_workload_isolated(run_id=tid, protocol_sha256=plan["protocol_sha256"], arm_id=arm,
            workload=w, proposer=proposer, epsilon_b=plan["epsilon_b"], retrieved_experience=knowledge,
            matrix_render_statistics=stats, history_visibility="structured", stop_on_first_accepted=False,
            selection_objective="solve_time", fixed_proposal_horizon=True, stop_policy="trusted_admissibility",
            sequential_atsolver_protocol=SequentialATSolverProtocol() if arm in {"atsolver_parameters", "knowledge", "knowledge_experience"} else None,
            worker_timeout_sec=plan["worker_timeout_sec"])
        row = dict(base.common_row(plan, w, rep, arm, kind), input_audit=audit,
                   status="infrastructure_error" if base.infrastructure_failed(result) else "completed",
                   input_preparation_time_sec=preparation, search_wall_time_sec=time.perf_counter()-start,
                   search=result.model_dump(mode="json"), selected_action_sha256=result.result.accepted_action_sha256 if result.result else None)
        atomic_write_json(path, row)
        validate_search_row(row, plan, w, rep, arm, kind)
        print(json.dumps({"task": tid, "satisfied": result.result.satisfied}), flush=True)


def _replay(plan, w, arm, kind, proposal, path, index):
    expected = dict(base.common_row(plan, w, 0, arm, kind), repeat_index=index, warmup=index==0,
                    selected_action_sha256=formal_proposal_sha256(proposal))
    if path.exists():
        base.validate_replay_row(base.read_json(path), expected)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_name(path.stem + ".started.json").open("x") as stream:
        json.dump(expected, stream)
    workload = w.model_copy(deep=True)
    workload.contract.proposal_budget = workload.contract.trusted_execution_budget = 1
    result = run_formal_workload_isolated(run_id=f"replay-{path.parent.name}-{index}",
        protocol_sha256=plan["protocol_sha256"], arm_id=arm, workload=workload,
        proposer=ScriptedFormalProposer(responses=[proposal.model_dump_json()]), epsilon_b=plan["epsilon_b"],
        stop_on_first_accepted=True, allowed_action_sha256s=(expected["selected_action_sha256"],),
        selection_objective="solve_time", worker_timeout_sec=plan["worker_timeout_sec"])
    metrics = _deployment_execution_metrics(result, result.result.run.executions if result.result else [])
    fields = ("preprocess_time_sec", "setup_time_sec", "solve_time_sec")
    metrics["deployment_time_sec"] = sum(metrics[k] for k in fields) if metrics["accepted"] and all(metrics[k] is not None for k in fields) else None
    record = dict(expected, **metrics, replay=result.model_dump(mode="json"))
    atomic_write_json(path, record)
    base.validate_replay_row(record, expected)


def execute_replay(plan, output, kind, arms=None):
    tasks = selected_tasks(plan, kind, arms)
    preflight_execution(plan)
    run_manifest(plan, output, kind)
    selected = []
    for raw, rep, arm in tasks:
        w = FormalWorkload.model_validate(raw)
        directory = output / "tasks" / base.task_id(w.workload_id, rep, arm)
        row = base.read_json(directory / "search.json")
        search = validate_search_row(row, plan, w, rep, arm, kind)
        if search.result.satisfied:
            proposals = _selected_private_proposals(search.result, mode="selected_incumbent")
            if len(proposals) != 1 or formal_proposal_sha256(proposals[0].proposal) != row["selected_action_sha256"]:
                raise ValueError("Selected replay proposal mismatch")
            selected.append((w, arm, proposals[0].proposal, directory))
    for index in range(6):
        for w, arm, proposal, directory in selected:
            _replay(plan, w, arm, kind, proposal, directory / f"replay-{index}.json", index)


def reference_proposals(card):
    if data.file_sha256(REFERENCES) != REFERENCE_SHA:
        raise ValueError("Reference recipe file changed")
    recipes = base.read_json(REFERENCES)["recipes"]
    values = {}
    for name, item in recipes.items():
        proposal = FormalActionProposal.model_validate({"kind": "action", "action": {
            "execution_platform": "autopcg_native_v1", "backend": "hypre_native_session",
            "configuration": {k: deepcopy(v) for k, v in item.items() if k != "lifecycle"}}, "lifecycle": item["lifecycle"]})
        if action_legal(proposal.model_dump(mode="json"), card):
            values[name] = proposal
    # Same predeclared E5 six-recipe rule: PCG+AMG only if trusted capabilities allow it.
    if "fixed_amg_pcg" in values:
        values.pop("fixed_amg_fgmres", None)
    if len(values) != 6:
        raise ValueError("Not all six reference recipes are legal; inspect rather than silently replace")
    return values


def execute_reference(plan, output, kind):
    if plan["study_kind"] != "retrieval":
        raise ValueError("Fixed performance references belong to the retrieval study")
    preflight_execution(plan)
    run_manifest(plan, output, kind)
    targets = {w["workload_id"]: w for w, _, _ in task_order(plan, kind)}
    for raw in targets.values():
        w = FormalWorkload.model_validate(raw)
        card = matched.prepare_input(dict(plan, study_kind="s-parameters"), w, evidence=False)[0]
        for name, proposal in reference_proposals(card).items():
            for index in range(6):
                path = output / "references" / base.task_id(w.workload_id, 0, name) / f"replay-{index}.json"
                _replay(plan, w, name, kind, proposal, path, index)


def summarize(output):
    from agentic_solver.formal_protocol.rebuttal_generalization_analysis import analyze
    manifest = base.read_json(output / "manifest.json")
    plan = {k: v for k, v in manifest.items() if k != "run_kind"}
    validate_plan(plan, frozen=True)
    result = analyze(manifest, output)
    atomic_write_json(output / "summary.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("prepare")
    p.add_argument("--study", choices=tuple(ARMS), required=True)
    p.add_argument("--target-panel", choices=data.TARGET_PANELS, default="original10",
                   help="Named matrix population; a subset requires a separately prepared plan.")
    p.add_argument("--provider-config", type=Path)
    p.add_argument("--output", type=Path, required=True)
    for name in ("check", "freeze", "run", "replay", "reference"):
        p = commands.add_parser(name)
        p.add_argument("--plan", type=Path, required=True)
        p.add_argument("--output", type=Path, required=name != "check")
        if name == "check":
            p.add_argument("--inputs", action="store_true")
            p.add_argument("--native", action="store_true")
        if name in {"run", "replay", "reference"}:
            p.add_argument("--kind", choices=("smoke", "formal"), required=True)
        if name in {"run", "replay"}:
            p.add_argument("--arms", nargs="+")
        if name == "run":
            p.add_argument("--allow-live-api", action="store_true")
    p = commands.add_parser("summarize")
    p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        if args.output.exists():
            raise ValueError("Plan already exists")
        atomic_write_json(args.output, prepare_plan(args))
    elif args.command == "summarize":
        summarize(args.output)
    else:
        plan = base.read_json(args.plan)
        validate_plan(plan)
        if args.command == "check":
            result = {"design_valid": True, "searches": len(task_order(plan, "formal"))}
            if args.inputs:
                result["input_check"] = check_inputs(plan)
            if args.native:
                result["native_binding"] = native_binding(plan)
            if args.output:
                atomic_write_json(args.output, result)
            print(json.dumps(result, indent=2))
            return 0 if result.get("input_check", {}).get("ready", True) else 2
        if args.command == "freeze":
            if args.output.exists():
                raise ValueError("Frozen plan already exists")
            atomic_write_json(args.output, freeze_plan(plan))
        elif args.command == "run":
            execute_searches(plan, args.output, args.kind, args.arms, args.allow_live_api)
        elif args.command == "replay":
            execute_replay(plan, args.output, args.kind, args.arms)
        elif args.command == "reference":
            execute_reference(plan, args.output, args.kind)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
