"""Matched-space rebuttal campaigns; preparation is offline, execution is opt-in.

The low-level M API retains Task 2's matched-preset pair as its minimum.
The teacher Task 1-9 delivery explicitly assigns the Task 3a SMAC/random controls
at preparation, sharing one frozen campaign without rerunning the core pair.
A separate S parameter campaign never silently imports Task 1 results.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import importlib.metadata
import json
from pathlib import Path
import time

from agentic_solver.cli import run_rebuttal_six_slot as base
from agentic_solver.config import enable_live_api_for_process, live_provider_authorization
from agentic_solver.evidence.render import render_views
from agentic_solver.formal_protocol.contribution_context import _load_knowledge, _retrieve_knowledge
from agentic_solver.formal_protocol.fingerprints import numeric_array_fingerprint, sparse_matrix_fingerprint
from agentic_solver.formal_protocol.manifest import canonical_sha256, formal_proposal_sha256
from agentic_solver.formal_protocol.native_execution import NativeDriverSettings
from agentic_solver.formal_protocol.projector import project_workload_card
from agentic_solver.formal_protocol.proposer import ScriptedFormalProposer
from agentic_solver.formal_protocol.reporting import atomic_write_json
from agentic_solver.formal_protocol.retiming import _deployment_execution_metrics, _selected_private_proposals
from agentic_solver.formal_protocol.rq3_m_controls import FrozenRQ3MControlBundle
from agentic_solver.formal_protocol.schemas import FormalProviderPlan, FormalWorkload, SequentialATSolverProtocol
from agentic_solver.formal_protocol.unified_runtime import _materialize_workload_cases
from agentic_solver.formal_protocol.worker import run_formal_workload_isolated
from agentic_solver.profiling.matrix_profile import profile_matrix
from agentic_solver.providers.gemini import ImagePart

ROOT = base.ROOT
M_PLAN = ROOT / "study/four_contributions_v3/plans/mechanism_rq3_m_amortization.candidate.json"
SCHEMA = "atsolver-rebuttal-matched-spaces-v1"
M_ARMS = ["restricted_atsolver", "model_based"]
M_OPTIONAL_ARMS = ["smac", "random"]
S_ARMS = ["atsolver_parameters", "smac_parameters"]
D_ARMS = ["atsolver_defaults", "random_defaults", "exhaustive_defaults"]
LLM_ARMS = {"restricted_atsolver", "atsolver_parameters", "atsolver_defaults"}
OPTIMIZER_VERSIONS = {"smac": "2.4.0", "ConfigSpace": "1.2.2", "scikit-learn": "1.6.1"}


def study_arms(study):
    return list({"m-presets": M_ARMS, "s-parameters": S_ARMS, "m-defaults": D_ARMS}[study])


def validate_study_arms(study: str, arms: list[str]) -> None:
    """Keep the required pair and permit only predeclared, ordered M controls."""
    required = study_arms(study)
    if not isinstance(arms, list) or any(not isinstance(arm, str) for arm in arms):
        raise ValueError("Assigned arms must be a list of method names")
    if study == "m-presets":
        expected = required + [arm for arm in M_OPTIONAL_ARMS if arm in arms]
    else:
        expected = required
    if arms != expected:
        raise ValueError("Assigned arms changed: retain the required pair and canonical optional controls")


def numerical_timeout(plan):
    timeout = max(w["contract"]["workload_deadline_sec"] for w in plan["workloads"])
    # The exhaustive reference has up to 4x4 iterative pairs plus direct. It is
    # explicitly NOT a three-slot/60-second-budget method.
    if plan["study_kind"] == "m-defaults":
        timeout = max(timeout, 17 * 30.0 + 60.0)
    return timeout


def optimizer_versions() -> dict:
    return {name: importlib.metadata.version(name) for name in OPTIMIZER_VERSIONS}


def _study_workloads(original: dict, *, is_m: bool) -> list[dict]:
    """Only these declared changes to the historical workload contracts are allowed."""
    workloads = []
    horizon = 3 if is_m else 6
    for item in original["workloads"]:
        data = deepcopy(item["workload"])
        c = data["contract"]
        c.update(proposal_budget=horizon, trusted_execution_budget=horizon,
                 search_stopping_rule="fixed_horizon", incumbent_min_relative_improvement=0.0,
                 incumbent_min_absolute_improvement_sec=0.0)
        if not is_m:
            c.update(allow_direct=False, available_backends=["hypre_native_session"],
                     per_action_timeout_sec=120.0, workload_deadline_sec=900.0)
            c["admissible_solvers"] = [s for s in c["admissible_solvers"] if s != "direct"]
        c["capability_record"].update(available_components=c["available_backends"],
                                     backend_versions={}, environment_fingerprint_sha256=None)
        c["contract_id"] = "rebuttal-matched::" + canonical_sha256({k: v for k, v in c.items() if k != "contract_id"})
        workloads.append(FormalWorkload.model_validate(data).model_dump(mode="json"))
    return workloads


def _workload_without_host_binding(data: dict) -> dict:
    """Freeze may bind the execution host, but not alter inputs or numerical rules."""
    result = deepcopy(data)
    result["contract"].pop("contract_id", None)
    for key in ("environment_fingerprint_sha256", "logical_cpu_count"):
        result["contract"]["capability_record"].pop(key, None)
    return result


def prepare_plan(args) -> dict:
    if type(args.repetitions) is not int or args.repetitions != 1:
        raise ValueError("Model/search repetitions are fixed at 1 for this campaign")
    is_m = args.study != "s-parameters"
    is_defaults = args.study == "m-defaults"
    source = M_PLAN if is_m else base.BASE_PLAN
    original = base.read_json(source)
    provider = deepcopy(original["provider"])
    for key in ("input_price_per_million_usd", "output_price_per_million_usd",
                "cache_read_price_per_million_usd", "cache_creation_price_per_million_usd", "pricing_source"):
        provider[key] = None
    if args.provider_config:
        provider = base.read_json(args.provider_config)
    provider = FormalProviderPlan.model_validate(provider).model_dump(mode="json")
    if provider["provider"] not in {"openai", "gemini"}:
        raise ValueError("Only the audited OpenAI/Gemini image transports are supported")
    horizon = 3 if is_m else 6
    workloads = _study_workloads(original, is_m=is_m)
    from agentic_solver.formal_protocol.rebuttal_portfolio import portfolio_sha256
    bundle = base.read_json(args.control_bundle) if args.control_bundle else None
    if (not is_m or is_defaults) and bundle is not None:
        raise ValueError("The development M bundle is not used in the S parameter study")
    domain = None
    if not is_m:
        from agentic_solver.formal_protocol.rebuttal_smac import parameter_domain_spec
        domain = parameter_domain_spec()
    if is_defaults:
        from agentic_solver.formal_protocol.rebuttal_defaults import default_domain_spec
        domain = default_domain_spec()
    sources = base.source_snapshot()
    retry = provider["retry_policy"]
    deadline = max(w["contract"]["workload_deadline_sec"] for w in workloads)
    if is_defaults:
        deadline = max(deadline, 17 * 30.0 + 60.0)
    result = {
        "schema_version": SCHEMA, "state": "draft", "study_kind": args.study,
        "source_plan_sha256": base.sha_file(source), "baseline_git_commit": base.BASE_COMMIT,
        "source_files": sources, "source_snapshot_sha256": canonical_sha256(sources),
        "arms": (list(args.arms) if getattr(args, "arms", None) is not None
                 else study_arms(args.study)),
        "repetitions": list(range(args.repetitions)),
        "workloads": workloads, "provider": provider, "horizon": horizon,
        "selection_objective": "deployment_time" if is_m else "solve_time",
        "portfolio_sha256": portfolio_sha256() if is_m and not is_defaults else None,
        "control_bundle": bundle, "control_bundle_file_sha256": base.sha_file(args.control_bundle) if args.control_bundle else None,
        "parameter_domain": domain, "optimizer_versions": optimizer_versions(),
        "epsilon_b": 1e-15, "order_seed": 20261108,
        "knowledge_path": base.KNOWLEDGE, "knowledge_limit": 3,
        "panels": list(base.PANELS), "renderer": {"bins": 128, "resolution": 512},
        "replay": {"warmups": 1, "measured_repetitions": 5},
        "worker_timeout_sec": deadline + horizon * (provider["timeout_sec"] * retry["max_attempts"]
                                                      + retry["max_total_retry_sleep_sec"]) + 300,
        "definitions": {
            "deployment": "preprocess + setup + all required solves; verification separate",
            "search": "method-required input preparation + isolated search, including optimizer/API overhead",
            "failure": "no complete verified workload; infrastructure faults remain unknown",
            "smac_loss": "accepted objective in seconds; rejected trial receives fixed objective penalty 1000000, not measured seconds",
            "priors": "model_based has frozen development prior; SMAC/random cold-start; LLM has fixed expert knowledge",
            "reuse": "Task2 core pair; optional Task3a controls require explicit preparation; no historical results imported",
        },
    }
    if is_defaults:
        result["definitions"].update(
            priors="LLM fixed knowledge; random and exhaustive have no development prior; no method tunes parameters",
            reuse="Separate nonexpert default-combination study; does not replace the exact-five-preset comparison",
            enumeration="Every legal default combination once; budget N/N and numerical deadline 30*N+60 seconds, not budget matched",
            defaults="Pinned driver defaults; not a universal package default and not all possible parameter values",
        )
    validate_plan(result)
    return result


def validate_plan(plan: dict, *, frozen: bool = False) -> None:
    if plan.get("schema_version") != SCHEMA or plan.get("study_kind") not in {"m-presets", "s-parameters", "m-defaults"}:
        raise ValueError("Unknown matched-space protocol")
    is_m = plan["study_kind"] != "s-parameters"
    source = M_PLAN if is_m else base.BASE_PLAN
    if plan.get("source_plan_sha256") != base.sha_file(source) or plan.get("baseline_git_commit") != base.BASE_COMMIT:
        raise ValueError("Source population/protocol identity drifted")
    validate_study_arms(plan["study_kind"], plan["arms"])
    if plan["repetitions"] != [0] or any(type(r) is not int for r in plan["repetitions"]):
        raise ValueError("Matched-space repetitions must be [0]")
    if plan["source_files"] != base.source_snapshot() or plan["source_snapshot_sha256"] != canonical_sha256(plan["source_files"]):
        raise ValueError("Source drift: prepare a new plan, do not mix results")
    if plan["optimizer_versions"] != OPTIMIZER_VERSIONS or plan["optimizer_versions"] != optimizer_versions():
        raise ValueError("Optimizer dependency versions drifted")
    if plan["panels"] != list(base.PANELS) or plan["replay"] != {"warmups": 1, "measured_repetitions": 5}:
        raise ValueError("Input/replay protocol changed")
    horizon = 3 if is_m else 6
    if plan["horizon"] != horizon or plan["selection_objective"] != ("deployment_time" if is_m else "solve_time"):
        raise ValueError("Budget/objective mismatch")
    if (plan.get("knowledge_path") != base.KNOWLEDGE or plan.get("knowledge_limit") != 3
            or plan.get("renderer") != {"bins": 128, "resolution": 512}
            or plan.get("epsilon_b") != 1e-15 or plan.get("order_seed") != 20261108):
        raise ValueError("Fixed input, verifier or ordering protocol changed")
    expected_workloads = {
        w["workload_id"]: _workload_without_host_binding(w)
        for w in _study_workloads(base.read_json(source), is_m=is_m)
    }
    populations = {}
    ids = set()
    for data in plan["workloads"]:
        w = FormalWorkload.model_validate(data)
        c = w.contract
        if w.workload_id in ids:
            raise ValueError("Duplicate workload")
        ids.add(w.workload_id)
        if c.regime != ("M" if is_m else "S") or c.system_count != 1:
            raise ValueError("Wrong workload regime")
        if c.proposal_budget != horizon or c.trusted_execution_budget != horizon:
            raise ValueError("Workload budget differs from study")
        if c.coverage_threshold != 1.0 or c.missing_result_rule != "failure":
            raise ValueError("All required RHS must be verified")
        if _workload_without_host_binding(w.model_dump(mode="json")) != expected_workloads.get(w.workload_id):
            raise ValueError("Workload inputs, provenance or fixed numerical contract changed")
        expected_id = "rebuttal-matched::" + canonical_sha256({
            k: v for k, v in data["contract"].items() if k != "contract_id"})
        if c.contract_id != expected_id:
            raise ValueError("Numerical contract ID does not bind its fields")
        if frozen:
            binding = plan["native_binding"]
            if (c.capability_record.environment_fingerprint_sha256 != binding["environment_fingerprint_sha256"]
                    or c.capability_record.logical_cpu_count != binding["logical_cpu_count"]):
                raise ValueError("Workload capability record differs from frozen execution host")
        identity = canonical_sha256(data["case_specs"])
        populations.setdefault(identity, set()).add(c.rhs_count)
    if len(populations) != 35 or len(ids) != (105 if is_m else 35):
        raise ValueError("The study requires all 35 matrices, with every declared K")
    if any(ks != ({2, 8, 32} if is_m else {1}) for ks in populations.values()):
        raise ValueError("Incomplete RHS grid")
    if plan["study_kind"] == "m-defaults":
        from agentic_solver.formal_protocol.rebuttal_defaults import default_domain_spec
        if (plan["parameter_domain"] != default_domain_spec() or plan["portfolio_sha256"] is not None
                or plan["control_bundle"] is not None or plan["control_bundle_file_sha256"] is not None):
            raise ValueError("Default-combination domain/prior changed")
    elif is_m:
        from agentic_solver.formal_protocol.rebuttal_portfolio import portfolio_sha256, validate_control_bundle
        if plan["portfolio_sha256"] != portfolio_sha256():
            raise ValueError("Five-preset definition drifted")
        if plan["control_bundle"] is not None:
            validate_control_bundle(FrozenRQ3MControlBundle.model_validate(plan["control_bundle"]),
                expected_bundle_sha256=plan["control_bundle"]["artifact_sha256"],
                evaluation_provenance_sha256s=evaluation_sources(plan))
        elif frozen:
            raise ValueError("A validated frozen development bundle is required")
    else:
        from agentic_solver.formal_protocol.rebuttal_smac import parameter_domain_spec
        if plan["parameter_domain"] != parameter_domain_spec():
            raise ValueError("Shared parameter domain drifted")
    provider = FormalProviderPlan.model_validate(plan["provider"])
    if provider.provider not in {"openai", "gemini"}:
        raise ValueError("Only audited OpenAI/Gemini provider transports are supported")
    expected_timeout = numerical_timeout(plan) + horizon * (
        provider.timeout_sec * provider.retry_policy.max_attempts
        + provider.retry_policy.max_total_retry_sleep_sec) + 300
    if plan["worker_timeout_sec"] != expected_timeout:
        raise ValueError("Outer worker timeout differs from the frozen provider/numerical budgets")
    if frozen and (plan.get("state") != "frozen" or plan.get("protocol_sha256") != base.protocol_hash(plan)):
        raise ValueError("A valid frozen plan is required")


def evaluation_sources(plan: dict) -> list[str]:
    return sorted({s for w in plan["workloads"] for s in w["provenance_sha256s"]})


def native_binding(plan: dict) -> dict:
    binding = base.native_binding()
    settings = NativeDriverSettings.from_environment(ROOT)
    if plan["study_kind"] != "s-parameters":
        settings.validate_for_backends(["hypre_native_session", "superlu_serial_session"])
        binding.update(superlu_executable_sha256=base.sha_file(settings.superlu_executable),
                       superlu_receipt_sha256=base.sha_file(settings.superlu_build_receipt))
    return binding


def prepare_input(plan: dict, workload: FormalWorkload, *, evidence: bool = True):
    cases = _materialize_workload_cases(workload)
    profiles = [profile_matrix(case) for case in cases]
    card = project_workload_card(profile=profiles[0], constraint_profiles=profiles,
        constraint_metadata=[case.metadata for case in cases], contract=workload.contract,
        remaining_proposals=plan["horizon"], remaining_executions=plan["horizon"])
    audit = {"matrix_sha256": sparse_matrix_fingerprint(cases[0].A),
             "rhs_sha256s": [numeric_array_fingerprint(case.b, domain="rhs") for case in cases],
             "public_card_sha256": canonical_sha256(card.model_dump(mode="json"))}
    if plan["study_kind"] != "s-parameters":
        if plan["study_kind"] == "m-defaults":
            from agentic_solver.formal_protocol.rebuttal_defaults import legal_default_proposals as legal_preset_proposals
        else:
            from agentic_solver.formal_protocol.rebuttal_portfolio import legal_preset_proposals
        audit["legal_preset_hashes"] = {key: formal_proposal_sha256(value)
                                         for key, value in legal_preset_proposals(card).items()}
        if not audit["legal_preset_hashes"]:
            raise ValueError("No legal preset: do not silently remove this workload")
    else:
        from agentic_solver.formal_protocol.rebuttal_smac import SharedParameterDomain
        audit["parameter_domain"] = SharedParameterDomain.from_card(card).spec()
        audit["parameter_domain_sha256"] = canonical_sha256(audit["parameter_domain"])
    images, knowledge, stats = [], [], {}
    if evidence:
        knowledge, retrieval = _retrieve_knowledge(payload=_load_knowledge(ROOT / plan["knowledge_path"]),
            query=card.model_dump(mode="json"), limit=plan["knowledge_limit"])
        views = render_views(cases[0].A, **plan["renderer"])
        images = [ImagePart(panel_id=name, png_bytes=blob) for name, blob in zip(base.PANELS,
                  (views.structure_png, views.structure_rcm_png, views.positive_png, views.negative_png))]
        stats = dict(views.stats)
        audit.update(images={v.panel_id: v.sha256 for v in images}, knowledge_sha256=canonical_sha256(knowledge),
                     knowledge_retrieval=retrieval, render_statistics_sha256=canonical_sha256(stats))
    return card, images, knowledge, stats, audit


def check_inputs(plan: dict) -> dict:
    audits, failures = {}, {}
    for data in plan["workloads"]:
        try:
            audits[data["workload_id"]] = prepare_input(plan, FormalWorkload.model_validate(data))[-1]
        except Exception as exc:
            failures[data["workload_id"]] = f"{type(exc).__name__}: {exc}"
    return {"ready": not failures, "inputs": audits, "failures": failures}


def freeze_plan(plan: dict) -> dict:
    validate_plan(plan)
    result = deepcopy(plan)
    binding = native_binding(result)
    for data in result["workloads"]:
        c = data["contract"]
        c["capability_record"].update(environment_fingerprint_sha256=binding["environment_fingerprint_sha256"],
                                      logical_cpu_count=binding["logical_cpu_count"])
        c["contract_id"] = "rebuttal-matched::" + canonical_sha256({k: v for k, v in c.items() if k != "contract_id"})
    checked = check_inputs(result)
    if not checked["ready"]:
        raise ValueError("Inputs not ready: " + json.dumps(checked["failures"]))
    result.update(state="frozen", native_binding=binding, input_audits=checked["inputs"])
    result["protocol_sha256"] = base.protocol_hash(result)
    validate_plan(result, frozen=True)
    return result


def task_order(plan: dict, kind: str) -> list:
    workloads = sorted(plan["workloads"], key=lambda w: canonical_sha256([plan["order_seed"], w["workload_id"]]))
    if kind == "smoke":
        identity = canonical_sha256(workloads[0]["case_specs"])
        workloads = [w for w in workloads if canonical_sha256(w["case_specs"]) == identity]
    return [(w, rep, arm) for rep in ([0] if kind == "smoke" else plan["repetitions"]) for w in workloads
            for arm in sorted(plan["arms"], key=lambda a: canonical_sha256([plan["order_seed"], rep, w["workload_id"], a]))]


def selected_tasks(plan: dict, kind: str, arms: list[str] | None) -> list:
    chosen = plan["arms"] if arms is None else arms
    if not chosen or len(chosen) != len(set(chosen)) or not set(chosen) <= set(plan["arms"]):
        raise ValueError("Select declared unique arms")
    return [t for t in task_order(plan, kind) if t[2] in chosen]


def run_manifest(plan: dict, output: Path, kind: str) -> dict:
    manifest = dict(plan, run_kind=kind)
    if kind == "smoke":
        manifest["workloads"] = list({w["workload_id"]: w for w, _, _ in task_order(plan, kind)}.values())
        manifest["repetitions"] = [0]
    path = output / "manifest.json"
    if path.exists():
        if base.read_json(path) != manifest:
            raise ValueError("Output belongs to another frozen protocol/run kind")
    else:
        if output.exists() and any(output.iterdir()):
            raise ValueError("Refusing a nonempty unbound output directory")
        output.mkdir(parents=True, exist_ok=True)
        atomic_write_json(path, manifest)
    return manifest


def preflight_execution(plan: dict) -> None:
    validate_plan(plan, frozen=True)
    if native_binding(plan) != plan["native_binding"]:
        raise ValueError("Native environment drift")
    check = check_inputs(plan)
    if not check["ready"] or check["inputs"] != plan["input_audits"]:
        raise ValueError("Inputs differ from frozen protocol")


def arm_workload(plan: dict, workload: FormalWorkload, arm: str) -> FormalWorkload:
    if plan["study_kind"] != "m-defaults" or arm != "exhaustive_defaults":
        return workload
    count = len(plan["input_audits"][workload.workload_id]["legal_preset_hashes"])
    if not 1 <= count <= 17:
        raise ValueError("Invalid exhaustive default-combination count")
    data = workload.model_dump(mode="json")
    contract = data["contract"]
    contract.update(proposal_budget=count, trusted_execution_budget=count,
                    workload_deadline_sec=count * contract["per_action_timeout_sec"] + 60.0)
    contract["contract_id"] = "rebuttal-defaults-exhaustive::" + canonical_sha256({
        k: v for k, v in contract.items() if k != "contract_id"})
    return FormalWorkload.model_validate(data)


def validate_matched_search_row(row: dict, plan: dict, workload: FormalWorkload,
                                rep: int, arm: str, kind: str):
    """Resume and analysis both recheck the actual executed configuration space."""
    isolated = base.validate_search_row(row, plan, workload, rep, arm, kind)
    result = isolated.result
    audit = plan["input_audits"][workload.workload_id]
    if plan["study_kind"] != "s-parameters":
        allowed = set(audit["legal_preset_hashes"].values())
        if any(execution.action_sha256 not in allowed for execution in result.run.executions):
            raise ValueError("Execution escaped the frozen preset portfolio")
        if plan["study_kind"] == "m-defaults":
            expected = arm_workload(plan, workload, arm)
            contract = expected.contract
            run = result.run
            if (len(run.proposals) > contract.proposal_budget
                    or len(run.executions) > contract.trusted_execution_budget):
                raise ValueError("Search exceeded its arm-specific proposal/execution budget")
            if row.get("execution_contract") != contract.model_dump(mode="json"):
                raise ValueError("Default-combination arm budget/contract drifted")
            if run.contract_id != contract.contract_id:
                raise ValueError("Inner default-combination execution contract mismatch")
            if ([p.proposal_index for p in run.proposals] != list(range(len(run.proposals)))
                    or [e.execution_index for e in run.executions] != list(range(len(run.executions)))
                    or len(result.public_cards) != len(run.proposals)):
                raise ValueError("Incomplete default-combination proposal/card/execution ledger")
            contract_fields = (
                "regime", "rhs_count", "target_tolerance", "coverage_threshold",
                "missing_result_rule", "peak_memory_bytes", "per_action_timeout_sec",
                "workload_deadline_sec", "workload_deadline_scope", "allow_direct",
                "available_backends", "memory_contract_scope", "time_contract_scope",
                "search_stopping_rule", "incumbent_min_relative_improvement",
                "incumbent_min_absolute_improvement_sec",
            )
            for index, card in enumerate(result.public_cards):
                previous_executions = sum(e.source_proposal_index < index for e in run.executions)
                if (any(getattr(card, key) != getattr(contract, key) for key in contract_fields)
                        or card.sequence_length != contract.system_count
                        or card.coverage_weights != (contract.coverage_weights or [1.0] * contract.rhs_count)
                        or card.remaining_proposal_slots != contract.proposal_budget - index
                        or card.remaining_execution_slots != contract.trusted_execution_budget - previous_executions):
                    raise ValueError("Inner default-combination card contract/budget drifted")
            private = {record.proposal_index: record for record in result.private_proposals}
            if len(private) != len(result.private_proposals):
                raise ValueError("Duplicate private proposal index in default-combination search")
            executed_sources = set()
            for execution in run.executions:
                index = execution.source_proposal_index
                proposal = private.get(index)
                if (index in executed_sources or index >= len(run.proposals)
                        or run.proposals[index].terminal_outcome != "authorized"
                        or run.proposals[index].proposed_action_sha256s != [execution.action_sha256]
                        or proposal is None or proposal.proposal_sha256 != execution.action_sha256
                        or formal_proposal_sha256(proposal.proposal) != execution.action_sha256):
                    raise ValueError("Default-combination execution lacks its charged bound proposal")
                executed_sources.add(index)
                if execution.accepted and (
                    execution.achieved_coverage != contract.coverage_threshold
                    or execution.required_coverage != contract.coverage_threshold
                ):
                    raise ValueError("Accepted default-combination execution does not cover all RHS")
            if arm == "exhaustive_defaults":
                hashes = [e.action_sha256 for e in run.executions]
                if len(hashes) != len(set(hashes)):
                    raise ValueError("Exhaustive reference executed a configuration twice")
                order = [audit["legal_preset_hashes"][key] for key in sorted(audit["legal_preset_hashes"])]
                for index, proposal in enumerate(run.proposals):
                    if (proposal.proposed_action_sha256s != [order[index]]
                            or proposal.parse_status != "valid" or proposal.duplicate
                            or proposal.terminal_outcome not in {"authorized", "unaffordable"}):
                        raise ValueError("Exhaustive reference is not a charged prefix of the frozen enumeration")
                # A genuine resource-limited prefix is retained, not promoted to
                # an exhaustive best reference. The analyzer reports coverage.
    else:
        from agentic_solver.formal_protocol.rebuttal_smac import SharedParameterDomain

        if not result.public_cards:
            raise ValueError("Parameter search lacks its initial capability card")
        domain = SharedParameterDomain.from_card(result.public_cards[0])
        spec = audit.get("parameter_domain")
        if spec != domain.spec() or canonical_sha256(spec) != audit.get("parameter_domain_sha256"):
            raise ValueError("Parameter search differs from its frozen shared domain")
        proposals = {record.proposal_index: record for record in result.private_proposals}
        if len(proposals) != len(result.private_proposals):
            raise ValueError("Duplicate private proposal index in parameter search")
        for execution in result.run.executions:
            record = proposals.get(execution.source_proposal_index)
            if (record is None or record.proposal_sha256 != execution.action_sha256
                    or formal_proposal_sha256(record.proposal) != execution.action_sha256
                    or record.proposal.kind != "action" or not domain.validate(record.proposal)):
                raise ValueError("Execution escaped the frozen shared parameter domain")
    return isolated


def make_proposer(plan: dict, arm: str, card, images, directory: Path, seed: int):
    from agentic_solver.formal_protocol.rebuttal_portfolio import create_proposer, legal_preset_proposals, preset_tool_call_adapter
    from agentic_solver.formal_protocol.rebuttal_feedback import AuditedFormalChatClient
    from agentic_solver.formal_protocol.rebuttal_smac import FinitePresetSMACProposer, make_parameter_proposer
    client = None
    if arm in LLM_ARMS:
        client = base.client_for(plan, images)
        if arm in {"restricted_atsolver", "atsolver_defaults"}:
            client.response_tool_call_adapter = preset_tool_call_adapter
        client = AuditedFormalChatClient(client, directory / "provider_audit.jsonl")
    if plan["study_kind"] == "m-defaults":
        from agentic_solver.formal_protocol.rebuttal_defaults import (
            DefaultLLMProposer, OrderedDefaultProposer, legal_default_proposals,
        )
        presets = legal_default_proposals(card)
        if arm == "atsolver_defaults":
            return DefaultLLMProposer(client, presets)
        if arm not in {"random_defaults", "exhaustive_defaults"}:
            raise ValueError("Undeclared default-combination arm")
        return OrderedDefaultProposer(presets, seed, randomize=arm == "random_defaults")
    if plan["study_kind"] == "s-parameters":
        return make_parameter_proposer(arm, card, client=client, seed=seed, budget=6,
                                       trace_path=directory / "optimizer_trace.jsonl")
    if arm == "smac":
        return FinitePresetSMACProposer(legal_preset_proposals(card), budget=3, seed=seed,
                                       trace_path=directory / "optimizer_trace.jsonl")
    bundle = FrozenRQ3MControlBundle.model_validate(plan["control_bundle"]) if plan["control_bundle"] else None
    return create_proposer("restricted_llm" if arm == "restricted_atsolver" else arm,
                          client=client, seed=seed, bundle=bundle,
                          expected_bundle_sha256=bundle.artifact_sha256 if bundle else None,
                          expected_portfolio_sha256=plan["portfolio_sha256"],
                          evaluation_provenance_sha256s=evaluation_sources(plan),
                          audit_path=directory / "policy_audit.jsonl")


def execute_searches(plan: dict, output: Path, kind: str, arms: list[str] | None, allow_live: bool):
    tasks = selected_tasks(plan, kind, arms)
    live = any(arm in LLM_ARMS for _, _, arm in tasks)
    if live and not allow_live:
        raise ValueError("LLM arms require --allow-live-api")
    preflight_execution(plan)
    if live:
        enable_live_api_for_process()
        authorization = live_provider_authorization(plan["provider"]["provider"])
        if not authorization.authorized:
            raise ValueError(authorization.skip_message or "Provider not authorized")
    run_manifest(plan, output, kind)
    for data, rep, arm in tasks:
        w = FormalWorkload.model_validate(data)
        tid = base.task_id(w.workload_id, rep, arm)
        directory = output / "tasks" / tid
        path = directory / "search.json"
        if path.exists():
            validate_matched_search_row(base.read_json(path), plan, w, rep, arm, kind)
            continue
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "started.json").open("x", encoding="utf-8") as handle:
            json.dump(base.common_row(plan, w, rep, arm, kind), handle)
        started = time.perf_counter()
        card, images, knowledge, stats, audit = prepare_input(plan, w, evidence=arm in LLM_ARMS)
        if any(plan["input_audits"][w.workload_id].get(k) != v for k, v in audit.items()):
            raise ValueError("Per-task input drift")
        seed = int(canonical_sha256([plan["order_seed"], w.workload_id, rep])[:8], 16)
        proposer = make_proposer(plan, arm, card, images, directory, seed)
        execution_workload = arm_workload(plan, w, arm)
        preparation = time.perf_counter() - started
        allowed = tuple(audit["legal_preset_hashes"].values()) if plan["study_kind"] != "s-parameters" else None
        result = run_formal_workload_isolated(run_id=tid, protocol_sha256=plan["protocol_sha256"], arm_id=arm,
            workload=execution_workload, proposer=proposer, epsilon_b=plan["epsilon_b"], retrieved_experience=knowledge,
            matrix_render_statistics=stats, history_visibility="structured", stop_on_first_accepted=False,
            selection_objective=plan["selection_objective"], fixed_proposal_horizon=True,
            allowed_action_sha256s=allowed, stop_policy="trusted_admissibility",
            sequential_atsolver_protocol=SequentialATSolverProtocol() if arm in LLM_ARMS else None,
            worker_timeout_sec=plan["worker_timeout_sec"])
        row = dict(base.common_row(plan, w, rep, arm, kind), input_audit=audit,
                   status="infrastructure_error" if base.infrastructure_failed(result) else "completed",
                   input_preparation_time_sec=preparation, search_wall_time_sec=time.perf_counter() - started,
                   search=result.model_dump(mode="json"),
                   selected_action_sha256=result.result.accepted_action_sha256 if result.result else None)
        if plan["study_kind"] == "m-defaults":
            row["execution_contract"] = execution_workload.contract.model_dump(mode="json")
        atomic_write_json(path, row)
        print(json.dumps({"task": tid, "status": row["status"], "satisfied": result.result.satisfied if result.result else None}), flush=True)
        if row["status"] != "completed":
            raise RuntimeError("Infrastructure fault retained; inspect before retry: " + tid)
        validate_matched_search_row(row, plan, w, rep, arm, kind)


def execute_replay(plan: dict, output: Path, kind: str, arms: list[str] | None):
    tasks = selected_tasks(plan, kind, arms)
    preflight_execution(plan)
    run_manifest(plan, output, kind)
    for data, rep, arm in tasks:
        w = FormalWorkload.model_validate(data)
        path = output / "tasks" / base.task_id(w.workload_id, rep, arm) / "search.json"
        if not path.is_file():
            raise ValueError("Finish all selected-arm searches before replay")
        validate_matched_search_row(base.read_json(path), plan, w, rep, arm, kind)
    for repeat in range(6):
        for data, rep, arm in tasks:
            w = FormalWorkload.model_validate(data)
            directory = output / "tasks" / base.task_id(w.workload_id, rep, arm)
            row = base.read_json(directory / "search.json")
            search = validate_matched_search_row(row, plan, w, rep, arm, kind)
            if not search.result.satisfied:
                continue
            proposals = _selected_private_proposals(search.result, mode="selected_incumbent")
            if len(proposals) != 1 or formal_proposal_sha256(proposals[0].proposal) != row["selected_action_sha256"]:
                raise ValueError("Selected incumbent proposal mismatch")
            expected = dict(base.common_row(plan, w, rep, arm, kind), repeat_index=repeat,
                            warmup=repeat == 0, selected_action_sha256=row["selected_action_sha256"])
            path = directory / f"replay-{repeat}.json"
            if path.exists():
                base.validate_replay_row(base.read_json(path), expected)
                continue
            with (directory / f"replay-{repeat}.started.json").open("x", encoding="utf-8") as handle:
                json.dump(expected, handle)
            replay_data = deepcopy(data)
            replay_data["contract"].update(proposal_budget=1, trusted_execution_budget=1)
            replay = run_formal_workload_isolated(run_id=f"replay-{directory.name}-{repeat}",
                protocol_sha256=plan["protocol_sha256"], arm_id=arm,
                workload=FormalWorkload.model_validate(replay_data),
                proposer=ScriptedFormalProposer(responses=[proposals[0].proposal.model_dump_json()]),
                epsilon_b=plan["epsilon_b"], stop_on_first_accepted=True,
                allowed_action_sha256s=(row["selected_action_sha256"],),
                selection_objective=plan["selection_objective"], worker_timeout_sec=plan["worker_timeout_sec"])
            metrics = _deployment_execution_metrics(replay, replay.result.run.executions if replay.result else [])
            fields = ("preprocess_time_sec", "setup_time_sec", "solve_time_sec")
            metrics["deployment_time_sec"] = sum(metrics[k] for k in fields) if metrics["accepted"] and all(metrics[k] is not None for k in fields) else None
            record = dict(expected, **metrics, replay=replay.model_dump(mode="json"))
            atomic_write_json(path, record)
            base.validate_replay_row(record, expected)


def summarize(output: Path) -> dict:
    from agentic_solver.formal_protocol.rebuttal_matched_analysis import analyze_matched
    manifest = base.read_json(output / "manifest.json")
    tasks = [base.read_json(p) for p in sorted((output / "tasks").glob("*/search.json"))]
    replays = [base.read_json(p) for p in sorted((output / "tasks").glob("*/replay-*.json")) if ".started." not in p.name]
    result = analyze_matched(manifest, tasks, replays)
    atomic_write_json(output / "summary.json", result)
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("prepare")
    p.add_argument("--study", choices=("m-presets", "s-parameters", "m-defaults"), required=True)
    p.add_argument("--repetitions", type=int, choices=(1,), default=1,
                   help="Fixed at 1 model/search repetition; numerical replay stays 1+5")
    p.add_argument("--control-bundle", type=Path)
    p.add_argument("--arms", nargs="+",
                   help="Assigned methods; m-presets defaults to restricted_atsolver model_based. "
                        "Optionally append smac and/or random before freezing; other studies keep all required arms")
    p.add_argument("--provider-config", type=Path)
    p.add_argument("--output", type=Path, required=True)
    for name in ("check", "freeze", "run", "replay"):
        p = commands.add_parser(name)
        p.add_argument("--plan", type=Path, required=True)
        p.add_argument("--output", type=Path, required=name != "check")
        if name == "check":
            p.add_argument("--inputs", action="store_true")
            p.add_argument("--native", action="store_true")
        if name in {"run", "replay"}:
            p.add_argument("--kind", choices=("smoke", "formal"), required=True)
            p.add_argument("--arms", nargs="+")
        if name == "run":
            p.add_argument("--allow-live-api", action="store_true")
    p = commands.add_parser("summarize")
    p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "summarize":
        summarize(args.output)
    elif args.command == "prepare":
        if args.output.exists():
            raise ValueError("Refusing to overwrite a plan")
        plan = prepare_plan(args)
        atomic_write_json(args.output, plan)
        print(json.dumps({"plan": str(args.output), "searches": len(task_order(plan, "formal")), "arms": plan["arms"]}))
    else:
        plan = base.read_json(args.plan)
        validate_plan(plan)
        if args.command == "check":
            result = {"design_valid": True, "control_bundle_bound": plan["control_bundle"] is not None,
                      "searches": len(task_order(plan, "formal"))}
            if args.inputs:
                result["input_check"] = check_inputs(plan)
            if args.native:
                result["native_binding"] = native_binding(plan)
            if args.output:
                atomic_write_json(args.output, result)
            print(json.dumps(result, indent=2))
            return 0 if result.get("input_check", {}).get("ready", True) else 2
        elif args.command == "freeze":
            if args.output.exists():
                raise ValueError("Refusing to overwrite a frozen plan")
            atomic_write_json(args.output, freeze_plan(plan))
        elif args.command == "run":
            execute_searches(plan, args.output, args.kind, args.arms, args.allow_live_api)
        elif args.command == "replay":
            execute_replay(plan, args.output, args.kind, args.arms)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
