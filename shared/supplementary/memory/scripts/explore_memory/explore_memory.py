#!/usr/bin/env python3
"""Explore / show-potential study on the IND m6 and m8 operators: ATSolver without and with memory (2026-11-14).

Exploratory, not a pre-registered comparison. Claude Sonnet 5.5 is a stand-in for the paper's model.
Everything numerical and every provider call goes through the student's code at commit 0cb5d370 (working copy with
the local Anthropic patches 1 and 2). No student file is changed; this driver only composes the student's functions:
  card/images/knowledge: run_rebuttal_matched.prepare_input
  messages:              rebuttal_feedback.full_objective_messages (full native grammar, solve-time objective)
                         + optional neutral `tunable_parameters` listing and optional derived convergence fields
  proposer:              proposer.ChatFormalProposer (strict parsing, no repair)
  search:                worker.run_formal_workload_isolated (structured history, SequentialATSolverProtocol,
                         fixed proposal horizon, trusted admissibility)
  memory:                retrieved experience cards (the student's retrieval channel, as in Task 7b
                         `knowledge_experience`): every execution of each memory search, successes and failures
  replay:                budget-1 isolated workload with a scripted proposer and the allowed action hash

Commands (run under scripts/with_native_cgroup.sh, one single-thread worker per process):
  prepare --provider-config P --references R --version v1 --horizon 6 [--tunables] [--derived-feedback] --output draft.json
  freeze  --plan draft.json --output frozen.json
  audit   --plan frozen.json --output DIR      (offline prompt audit, tool-schema and parser check for restart > 100)
  ref-items --plan frozen.json --output items.json
  m1-items  --plan frozen.json --output items.json   (GMRES(100|120|500)+default AMG on m8: restart signature)
  replay  --plan frozen.json --items items.json --worker i --workers k --output DIR [--measured 3]
  build-memory --plan frozen.json --searches DIR [DIR ...] --output memory.json
  search  --plan frozen.json --case m6 --rep 0 --exp exp1 [--memory memory.json] --output DIR --allow-live-api
          --spend-cap 145 --prior-spend 62.61
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import sys
import time
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from agentic_solver.cli import run_rebuttal_matched as matched  # noqa: E402
from agentic_solver.cli import run_rebuttal_six_slot as base  # noqa: E402
from agentic_solver.config import enable_live_api_for_process, live_provider_authorization  # noqa: E402
from agentic_solver.formal_protocol.action_identity import public_action_prompt_projection  # noqa: E402
from agentic_solver.formal_protocol.manifest import canonical_sha256, formal_proposal_sha256  # noqa: E402
from agentic_solver.formal_protocol.native_protocol import native_fixed_default_action  # noqa: E402
from agentic_solver.formal_protocol.projector import assert_identity_free  # noqa: E402
from agentic_solver.formal_protocol.proposer import (  # noqa: E402
    ChatFormalProposer, ScriptedFormalProposer, compact_prompt_payload, formal_action_tools, parse_formal_proposal,
    project_formal_tool_call)
from agentic_solver.formal_protocol.rebuttal_feedback import (  # noqa: E402
    AuditedFormalChatClient, _json, full_objective_messages)
from agentic_solver.formal_protocol.rebuttal_generalization_retrieval import action_legal  # noqa: E402
from agentic_solver.formal_protocol.reporting import atomic_write_json  # noqa: E402
from agentic_solver.formal_protocol.retiming import _deployment_execution_metrics  # noqa: E402
from agentic_solver.formal_protocol.schemas import (  # noqa: E402
    FormalActionProposal, FormalProviderPlan, FormalWorkload, PublicWorkloadCard, SequentialATSolverProtocol,
    WorkloadContract)
from agentic_solver.formal_protocol.worker import run_formal_workload_isolated  # noqa: E402
from agentic_solver.providers.schemas import ChatMessage  # noqa: E402
from agentic_linear_solver.hypre_native_backend import normalize_configuration  # noqa: E402

SCHEMA = "atsolver-explore-memory-v1"
EXP = Path(__file__).resolve().parent
INPUTS = EXP / "inputs" / "inputs_manifest.json"
CASES = ("m6", "m8", "m6r1", "m8r1")
ARM = "atsolver_full"
LIFECYCLE = {"initial_guess": "zero", "setup_operation": "build", "krylov_recycle_dimension": 0,
             "rhs_per_setup": 1, "native_rhs_block_size": 1}
REPLAY_WORKER_TIMEOUT_SEC = 300.0
FIXED_TOOL_FIELDS = {"execution_platform", "backend", "solver", "preconditioner", "initial_guess", "setup_operation",
                     "rhs_per_setup", "native_rhs_block_size"}


# ----------------------------------------------------------------------------------------------- messages
def tunable_parameters(action_capabilities: dict) -> dict:
    """Neutral listing of every tunable tool field with its declared type and range (from the tool schemas)."""
    params: dict[str, dict] = {}
    pairs = []
    for tool in formal_action_tools(action_capabilities):
        props = tool.get("input_schema", {}).get("properties", {})
        parts = tool.get("name", "").split("_")
        if not props or tool.get("name", "").startswith("submit_native_hypre_") is False or len(parts) != 5:
            continue
        solver, prec = parts[3], parts[4]
        pairs.append(f"{solver}|{prec}")
        for name, schema in props.items():
            if name in FIXED_TOOL_FIELDS:
                continue
            spec = (schema.get("anyOf") or [schema])[0]
            entry = params.setdefault(name, {k: spec[k] for k in ("type", "minimum", "maximum", "enum") if k in spec})
            entry.setdefault("_pairs", set()).add(f"{solver}|{prec}")
    out = {}
    for name in sorted(params):
        entry = dict(params[name])
        used = entry.pop("_pairs")
        solvers = sorted({p.split("|")[0] for p in used})
        precs = sorted({p.split("|")[1] for p in used})
        entry["applies_to"] = ("every action" if len(used) == len(pairs) else
                               f"solver in {solvers}" if name.startswith("solver_") else f"preconditioner in {precs}")
        out[name] = entry
    return {"legal_solver_preconditioner_pairs": sorted(pairs), "parameters": out,
            "note": "every listed field is tunable; any value inside its declared range or enum is legal"}


def derived_convergence(entry: dict, target_tolerance: float) -> dict | None:
    """Deterministic convergence summary from verified public fields only (no hidden state)."""
    fb = entry.get("feedback") or {}
    it, r, solve = fb.get("iterations"), fb.get("true_relative_residual"), fb.get("solve_time_sec")
    if not isinstance(it, int) or it <= 0 or not isinstance(r, (int, float)) or not (r > 0) or not math.isfinite(r):
        return None
    out = {"mean_log10_residual_drop_per_iteration": -math.log10(r) / it}
    conf = ((entry.get("action") or {}).get("local_parameters") or {}).get("configuration") or {}
    kdim = (conf.get("solver") or {}).get("krylov_dim")
    if isinstance(kdim, int) and kdim > 0:
        out["restart_length"] = kdim
        out["restart_cycles_used"] = math.ceil(it / kdim)
    if not fb.get("accepted") and r < 1.0 and r > target_tolerance:
        factor = math.log10(target_tolerance) / math.log10(r)
        out["iterations_to_target_if_mean_rate_held"] = int(math.ceil(it * factor))
        if isinstance(solve, (int, float)) and solve > 0:
            out["solve_time_to_target_if_mean_rate_held_sec"] = solve * factor
    return out


TUNABLE_SENTENCE = (" The user message field tunable_parameters lists every tunable field of the native action tools "
                    "with its declared type and range or enum; any value inside a declared range is legal.")
DERIVED_SENTENCE = (" Each history entry may carry derived_convergence, computed by trusted code from that entry's "
                    "verified iterations, true relative residual and solve time; it is a deterministic summary, not "
                    "a prediction guarantee.")


@dataclass
class ExploreMessageBuilder:
    """Spawn-pickleable builder: the student's full-grammar messages plus the declared setup additions."""

    tunables: bool = True
    derived_feedback: bool = False
    _tools_json: str | None = field(default=None, init=False, repr=False)

    def __call__(self, card: PublicWorkloadCard) -> list[ChatMessage]:
        if card.regime != "S" or card.rhs_count != 1 or card.allow_direct or card.search_stopping_rule != "fixed_horizon":
            raise ValueError("explore-memory study: single-RHS S, iterative only, fixed horizon")
        tools_json = _json(formal_action_tools(card.action_capabilities))
        if self._tools_json is None:
            self._tools_json = tools_json
        elif self._tools_json != tools_json:
            raise ValueError("tools changed inside a search")
        messages = full_objective_messages(card, objective="solve_time")
        system, payload = messages[0].content, json.loads(messages[1].content)
        if self.tunables:
            payload["tunable_parameters"] = tunable_parameters(card.action_capabilities)
            system += TUNABLE_SENTENCE
        if self.derived_feedback:
            hist = (payload.get("atsolver_memory") or {}).get("current_unit_history") or []
            for entry in hist:
                d = derived_convergence(entry, card.target_tolerance)
                if d:
                    entry["derived_convergence"] = d
            system += DERIVED_SENTENCE
        assert_identity_free(payload)
        return [ChatMessage(role="system", content=system), ChatMessage(role="user", content=_json(payload))]


# ----------------------------------------------------------------------------------------------- plan
def workloads(inputs: dict, setup: dict) -> list[dict]:
    contract = deepcopy(base.read_json(base.BASE_PLAN)["workloads"][0]["workload"]["contract"])
    h = setup["horizon"]
    contract.update(proposal_budget=h, trusted_execution_budget=h, allow_direct=False,
                    available_backends=["hypre_native_session"], admissible_solvers=["pcg", "gmres", "fgmres", "bicgstab"],
                    incumbent_min_absolute_improvement_sec=0.0, search_stopping_rule="fixed_horizon",
                    per_action_timeout_sec=setup["per_action_timeout_sec"],
                    workload_deadline_sec=setup["workload_deadline_sec"],
                    incumbent_min_relative_improvement=0.05, peak_memory_bytes=8 * 1024 ** 3)
    contract["capability_record"].update(available_components=["hypre_native_session"], backend_versions={},
                                         environment_fingerprint_sha256=None)
    out = []
    for case in CASES:
        row = inputs[case]
        c = deepcopy(contract)
        c["contract_id"] = "explore-memory::" + canonical_sha256({k: v for k, v in c.items() if k != "contract_id"})
        spec = {"case_id": f"explore-memory-{case}", "generator": "matrix_market", "params": {
            "matrix_path": row["matrix_file"], "file_sha256": row["matrix_file_sha256"], "rhs_path": row["rhs_file"],
            "metadata": {"source": "local_generated_matrix", "family": "local_generated_matrix",
                         "matrix_origin": "explore_memory_unmodified_operator"}}}
        out.append(FormalWorkload(workload_id=spec["case_id"], contract=c, case_specs=[spec], rhs_seeds=[0],
                                  provenance_sha256s=[canonical_sha256([row["matrix_sha256"], row["rhs_sha256"]])]
                                  ).model_dump(mode="json"))
    return out


def prepare(args) -> dict:
    provider = FormalProviderPlan.model_validate(base.read_json(args.provider_config)).model_dump(mode="json")
    retry = provider["retry_policy"]
    setup = {"version": args.version, "horizon": args.horizon, "tunable_parameters": bool(args.tunables),
             "derived_convergence_feedback": bool(args.derived_feedback),
             "per_action_timeout_sec": args.per_action_timeout, "workload_deadline_sec": args.deadline}
    inputs = json.loads(INPUTS.read_text())
    ref_cfgs = json.loads(Path(args.references).read_text())["reference_configurations"]
    plan = {
        "schema_version": SCHEMA, "state": "draft", "source_files": base.source_snapshot(),
        "driver_sha256": base.sha_file(Path(__file__)), "inputs_manifest": inputs,
        "inputs_manifest_sha256": base.sha_file(INPUTS), "arm": ARM, "setup": setup,
        "workloads": workloads(inputs, setup), "provider": provider, "selection_objective": "solve_time",
        "horizon": args.horizon, "fixed_proposal_horizon": True, "knowledge_path": base.KNOWLEDGE, "knowledge_limit": 3,
        "panels": list(base.PANELS), "renderer": {"bins": 128, "resolution": 512},
        "replay": {"warmups": 1, "measured_repetitions": 3}, "epsilon_b": 1e-15, "order_seed": 20261114,
        "worker_timeout_sec": setup["workload_deadline_sec"] + args.horizon * (
            provider["timeout_sec"] * retry["max_attempts"] + retry["max_total_retry_sleep_sec"]) + 300,
        "reference_configurations": ref_cfgs,
        "definitions": {
            "scope": "explore / show-potential study; Claude Sonnet 5.5 stand-in for the paper's model",
            "search": "input preparation plus full isolated fixed-horizon search (runner wall)",
            "replay": "1 warm-up + 3 measured isolated budget-1 executions; deployment = preprocess+setup+solve",
            "memory": "retrieved experience cards: every execution of each memory search (successes and failures), "
                      "appended after the 3 frozen knowledge cards"},
    }
    plan["source_snapshot_sha256"] = canonical_sha256(plan["source_files"])
    validate(plan)
    return plan


def validate(plan: dict, *, frozen: bool = False) -> None:
    if plan.get("schema_version") != SCHEMA:
        raise ValueError("not an explore-memory plan")
    if plan["source_files"] != base.source_snapshot() or plan["source_snapshot_sha256"] != canonical_sha256(plan["source_files"]):
        raise ValueError("student source drift; prepare a new plan")
    if plan["driver_sha256"] != base.sha_file(Path(__file__)):
        raise ValueError("driver drift; prepare a new plan")
    if plan["inputs_manifest"] != json.loads(INPUTS.read_text()) or plan["inputs_manifest_sha256"] != base.sha_file(INPUTS):
        raise ValueError("input manifest drift")
    expected = {w["workload_id"]: matched._workload_without_host_binding(w)
                for w in workloads(plan["inputs_manifest"], plan["setup"])}
    actual = {w["workload_id"]: matched._workload_without_host_binding(w) for w in plan["workloads"]}
    if actual != expected:
        raise ValueError("workload/contract drift")
    if frozen and (plan["state"] != "frozen" or plan.get("protocol_sha256") != base.protocol_hash(plan)):
        raise ValueError("valid frozen plan required")


def input_for(plan: dict, w: FormalWorkload, evidence: bool = True):
    return matched.prepare_input(dict(plan, study_kind="s-parameters"), w, evidence=evidence)


def freeze(plan: dict) -> dict:
    validate(plan)
    result = deepcopy(plan)
    binding = base.native_binding()
    for row in result["workloads"]:
        c = row["contract"]
        c["capability_record"].update(environment_fingerprint_sha256=binding["environment_fingerprint_sha256"],
                                      logical_cpu_count=binding["logical_cpu_count"])
        c["contract_id"] = "explore-memory::" + canonical_sha256({k: v for k, v in c.items() if k != "contract_id"})
    audits = {}
    for row in result["workloads"]:
        w = FormalWorkload.model_validate(row)
        audits[w.workload_id] = input_for(result, w)[-1]
        print(json.dumps({"input_audit": w.workload_id, "matrix_sha256": audits[w.workload_id]["matrix_sha256"][:16]}), flush=True)
    result.update(state="frozen", native_binding=binding, input_audits=audits)
    result["protocol_sha256"] = base.protocol_hash(result)
    validate(result, frozen=True)
    return result


def load_frozen(path: Path, *, check_native: bool = True) -> dict:
    plan = base.read_json(path)
    validate(plan, frozen=True)
    if check_native and base.native_binding() != plan["native_binding"]:
        raise ValueError("native environment drift")
    return plan


def workload(plan: dict, case: str) -> FormalWorkload:
    return FormalWorkload.model_validate(next(w for w in plan["workloads"] if w["workload_id"] == f"explore-memory-{case}"))


def builder(plan: dict) -> ExploreMessageBuilder:
    return ExploreMessageBuilder(tunables=plan["setup"]["tunable_parameters"],
                                 derived_feedback=plan["setup"]["derived_convergence_feedback"])


# ----------------------------------------------------------------------------------------------- audit (no API)
FORBIDDEN = ("explore", "ind-m", "hp-ind", "hpx", "cdr", "m6", "m8", "f5010", "case study", "gmres200", "restart 200",
             "krylov_dim\": 200", "local_generated_matrix", "matrix_origin", "memory-")


def audit(plan: dict, out: Path, memory: Path | None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    mem_cards = json.loads(memory.read_text())["cards"] if memory else []
    for case in CASES:
        w = workload(plan, case)
        card, images, knowledge, stats, aud = input_for(plan, w)
        from agentic_solver.formal_protocol.projector import project_workload_card  # noqa: F401  (import check)
        card_m = card.model_copy(deep=True)
        if mem_cards:
            from agentic_solver.formal_protocol.schemas import PublicRetrievalContext
            card_m.retrieval_context = PublicRetrievalContext(mode="compatible_read_only", cards=knowledge + mem_cards)
        messages = builder(plan)(card_m)
        text = "\n\n".join(f"### {m.role}\n{m.content}" for m in messages)
        tools = formal_action_tools(card.action_capabilities)
        (out / f"prompt_{case}{'_memory' if mem_cards else ''}.txt").write_text(text)
        (out / f"tools_{case}.json").write_text(json.dumps(tools, indent=1))
        low = text.lower()
        hits = sorted({t for t in FORBIDDEN if t in low})
        kd = {}
        for t in tools:
            p = t.get("input_schema", {}).get("properties", {}).get("solver_krylov_dim")
            if p:
                kd[t["name"]] = (p.get("anyOf") or [p])[0]
        # parser check: a tool call with restart 500 / 120 projects to a proposal carrying exactly that restart
        parsed = {}
        for k in (120, 500, 1000):
            payload = {"solver_krylov_dim": k, "solver_max_iter": 1000, "initial_guess": "zero", "setup_operation": "build",
                       "rhs_per_setup": 1, "native_rhs_block_size": 1, "amg_agg_levels": 0, "amg_coarsen_type": "hmis",
                       "amg_interp_type": "extended+i", "amg_max_levels": 25, "amg_num_sweeps": 1, "amg_p_max": 4,
                       "amg_relax_coarse": "lu_piv", "amg_relax_down": "l1-hsgs", "amg_relax_up": "l1-hsgs",
                       "amg_restriction_type": "p_transpose", "amg_strong_threshold": 0.25, "amg_trunc_factor": 0.0}
            res = parse_formal_proposal(json.dumps(project_formal_tool_call("submit_native_hypre_gmres_amg", payload)))
            cfg = res.proposal.action.configuration if res.status == "parsed" else None
            norm = normalize_configuration(cfg, trusted_spd=False) if cfg else None
            parsed[str(k)] = {"status": res.status, "proposal_krylov_dim": cfg["solver"]["krylov_dim"] if cfg else None,
                              "normalized_krylov_dim": norm["solver"]["krylov_dim"] if norm else None,
                              "legal_on_card": action_legal(res.proposal.model_dump(mode="json"), card) if cfg else None}
        report[case] = {"input_audit_matches_frozen": aud == plan["input_audits"][w.workload_id],
                        "prompt_chars": len(text), "forbidden_token_hits": hits, "memory_cards": len(mem_cards),
                        "workload_id_in_prompt": w.workload_id.lower() in low,
                        "tool_schema_solver_krylov_dim": kd, "parser_restart_check": parsed,
                        "tunable_parameters_in_prompt": "tunable_parameters" in text,
                        "knowledge_ids": [k.get("record_key") for k in knowledge], "images": aud.get("images")}
        print(json.dumps({case: {k: v for k, v in report[case].items() if k not in ("images", "tool_schema_solver_krylov_dim")}}), flush=True)
    atomic_write_json(out / ("audit_memory.json" if mem_cards else "audit.json"), report)
    return report


# ----------------------------------------------------------------------------------------------- replay
def reference_proposals(plan: dict, w: FormalWorkload) -> dict[str, FormalActionProposal]:
    refs = {"ref_student_default": native_fixed_default_action(WorkloadContract.model_validate(w.contract.model_dump()))}
    for name, cfg in plan["reference_configurations"].items():
        refs[name] = config_proposal(cfg)
    return refs


def config_proposal(cfg: dict) -> FormalActionProposal:
    return FormalActionProposal.model_validate({"kind": "action", "action": {
        "execution_platform": "autopcg_native_v1", "backend": "hypre_native_session",
        "configuration": normalize_configuration(cfg, trusted_spd=False)}, "lifecycle": dict(LIFECYCLE)})


def ref_items(plan: dict, cases=CASES) -> list[dict]:
    items = []
    for case in cases:
        w = workload(plan, case)
        for name, p in reference_proposals(plan, w).items():
            if name == "ref_fgmres50_amg":
                continue
            items.append({"key": f"{case}/{name}", "case": case, "arm": name, "proposal": p.model_dump(mode="json"),
                          "proposal_sha256": formal_proposal_sha256(p)})
    return items


def m1_items(plan: dict) -> list[dict]:
    """Restart signature on m8: GMRES(k) + the reference's default AMG for k = 100, 120, 500."""
    cfg = plan["reference_configurations"]["ref_gmres200_amg"]
    items = []
    for k in (100, 120, 500):
        c = deepcopy(cfg)
        c["solver"]["krylov_dim"] = k
        p = config_proposal(c)
        items.append({"key": f"m8/m1_gmres{k}_amg", "case": "m8", "arm": f"m1_gmres{k}_amg",
                      "proposal": p.model_dump(mode="json"), "proposal_sha256": formal_proposal_sha256(p)})
    return items


def replay_one(plan: dict, w: FormalWorkload, arm: str, proposal: FormalActionProposal, path: Path, index: int) -> dict:
    sha = formal_proposal_sha256(proposal)
    expected = dict(base.common_row(plan, w, 0, arm, "formal"), repeat_index=index, warmup=index == 0,
                    selected_action_sha256=sha)
    if path.exists():
        return base.read_json(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wl = w.model_copy(deep=True)
    wl.contract.proposal_budget = wl.contract.trusted_execution_budget = 1
    started = time.perf_counter()
    result = run_formal_workload_isolated(
        run_id=f"replay-{path.parent.name}-{index}", protocol_sha256=plan["protocol_sha256"], arm_id=arm, workload=wl,
        proposer=ScriptedFormalProposer(responses=[proposal.model_dump_json()]), epsilon_b=plan["epsilon_b"],
        stop_on_first_accepted=True, allowed_action_sha256s=(sha,), selection_objective="solve_time",
        worker_timeout_sec=REPLAY_WORKER_TIMEOUT_SEC)
    executions = result.result.run.executions if result.result else []
    metrics = _deployment_execution_metrics(result, executions)
    fields = ("preprocess_time_sec", "setup_time_sec", "solve_time_sec")
    metrics["deployment_time_sec"] = (sum(metrics[k] for k in fields) if metrics["accepted"]
                                      and all(metrics[k] is not None for k in fields) else None)
    ex = executions[0].model_dump(mode="json") if executions else {}
    extra = {k: ex.get(k) for k in ("iteration_count", "peak_rss_bytes", "retained_rss_bytes", "failure_category",
                                    "failure_label", "true_relative_residual", "action_worker_wall_time_sec",
                                    "action_worker_timed_out") if k not in metrics}
    record = dict(expected, **metrics, **extra, replay_wall_sec=time.perf_counter() - started,
                  infrastructure_error=base.infrastructure_failed(result), replay=result.model_dump(mode="json"))
    atomic_write_json(path, record)
    return record


def replay(plan: dict, items: list[dict], worker: int, workers: int, out: Path, measured: int) -> None:
    mine = [it for i, it in enumerate(items) if it.get("worker", i % workers) == worker]
    prepared = []
    for it in mine:
        p = FormalActionProposal.model_validate(it["proposal"])
        if formal_proposal_sha256(p) != it["proposal_sha256"]:
            raise ValueError(f"proposal hash mismatch for {it['key']}")
        prepared.append((it, workload(plan, it["case"]), p))
    for index in range(1 + measured):
        for it, w, p in prepared:
            d = out / it["key"].replace("/", "__")
            if index >= 2:
                r0, r1 = (base.read_json(d / f"replay-{k}.json") if (d / f"replay-{k}.json").exists() else None for k in (0, 1))
                if (r0 and r1 and not r0["accepted"] and not r1["accepted"] and not r0["infrastructure_error"]
                        and not r1["infrastructure_error"] and r0.get("failure_category") == r1.get("failure_category")):
                    if not (d / "stopped_reproducible_failure.json").exists():
                        atomic_write_json(d / "stopped_reproducible_failure.json",
                                          {"key": it["key"], "failure_category": r0.get("failure_category"), "after_index": 1})
                    continue
            rec = replay_one(plan, w, it["arm"], p, d / f"replay-{index}.json", index)
            print(json.dumps({"worker": worker, "key": it["key"], "index": index, "accepted": rec["accepted"],
                              "deploy": rec.get("deployment_time_sec"), "solve": rec.get("solve_time_sec"),
                              "it": rec.get("iteration_count"), "fail": rec.get("failure_category")}), flush=True)


# ----------------------------------------------------------------------------------------------- memory
OUTCOME_FIELDS = ("accepted", "failure_label", "iteration_count", "true_relative_residual", "preprocess_time_sec",
                  "setup_time_sec", "solve_time_sec", "peak_rss_bytes")


def memory_card(plan: dict, search_dir: Path) -> dict:
    row = base.read_json(search_dir / "search.json")
    res = row["search"]["result"]
    pp = {p["proposal_index"]: p for p in res["private_proposals"]}
    case = row["case"]
    w = workload(plan, case)
    card = input_for(plan, w, evidence=False)[0]
    rows, selected = [], None
    for e in sorted(res["run"]["executions"], key=lambda e: e["execution_index"]):
        p = pp[e["source_proposal_index"]]
        if p["proposal_sha256"] != e["action_sha256"]:
            raise ValueError("execution/proposal binding mismatch")
        prop = FormalActionProposal.model_validate(p["proposal"])
        out = {k: e.get(k) for k in OUTCOME_FIELDS}
        out["iterations"] = out.pop("iteration_count")
        if out["accepted"] and all(out.get(k) is not None for k in ("preprocess_time_sec", "setup_time_sec", "solve_time_sec")):
            out["deployment_time_sec"] = out["preprocess_time_sec"] + out["setup_time_sec"] + out["solve_time_sec"]
        rows.append({"order": len(rows) + 1, "action": public_action_prompt_projection(prop.action.model_dump(mode="json")),
                     "lifecycle": prop.lifecycle.model_dump(mode="json"), "outcome": out})
        if e["action_sha256"] == res.get("accepted_action_sha256"):
            selected = len(rows)
    payload = compact_prompt_payload(card)
    public = {"retrieval_schema_version": "atsolver.explore-experience-table.v1", "kind": "experience",
              "prior_workload_matrix": payload["matrix"],
              "prior_contract": {k: payload["contract"][k] for k in ("target_tolerance", "per_action_timeout_sec",
                                                                     "peak_memory_bytes", "regime", "rhs_count")},
              "execution_count": len(rows), "executions": rows, "verified_incumbent_order": selected,
              "measurement_scope": "a prior search on the same host; advisory evidence, not a target-time prediction"}
    assert_identity_free(public)
    return public, {"search_dir": str(search_dir.relative_to(ROOT)), "case": case, "rep": row["repetition"],
                    "search_sha256": base.sha_file(search_dir / "search.json"), "card_sha256": canonical_sha256(public)}


def build_memory(plan: dict, searches: list[Path], out: Path) -> None:
    cards, provenance = [], []
    for d in searches:
        c, prov = memory_card(plan, d)
        cards.append(c)
        provenance.append(prov)
    doc = {"schema": "explore-memory-bank-v1", "cards": cards, "provenance": provenance,
           "cards_sha256": canonical_sha256(cards)}
    atomic_write_json(out, doc)
    print(json.dumps({"memory": str(out), "cards": len(cards), "sha": doc["cards_sha256"][:16]}), flush=True)


# ----------------------------------------------------------------------------------------------- search (API)
def spend_so_far(root: Path) -> float:
    usd = 0.0
    for f in glob.glob(str(root / "**" / "provider_audit.jsonl"), recursive=True):
        for line in open(f):
            e = json.loads(line)
            if e.get("event") in ("response", "exception"):
                usd += (e.get("trace") or {}).get("provider_cost_usd") or 0.0
    return usd


def search(plan: dict, case: str, rep: int, exp: str, memory: Path | None, out: Path, allow_live: bool, cap: float,
           prior: float, spend_root: Path) -> None:
    if not allow_live:
        raise ValueError("the ATSolver arm requires --allow-live-api")
    w = workload(plan, case)
    mem = json.loads(memory.read_text()) if memory else None
    if mem is not None and mem["cards_sha256"] != canonical_sha256(mem["cards"]):
        raise ValueError("memory bank hash mismatch")
    tid = f"{plan['setup']['version']}-{exp}-{case}-r{rep}"
    directory = out / tid
    if (directory / "search.json").exists():
        print(json.dumps({"skip": tid}), flush=True)
        return
    total = prior + spend_so_far(spend_root)
    if total > cap:
        raise SystemExit(f"spend guard: running total ${total:.2f} exceeds ${cap:.2f}; no new search")
    enable_live_api_for_process()
    auth = live_provider_authorization(plan["provider"]["provider"])
    if not auth.authorized:
        raise ValueError(auth.skip_message or "provider not authorized")
    directory.mkdir(parents=True, exist_ok=True)
    common = dict(base.common_row(plan, w, rep, ARM, "formal"), case=case, exp=exp, setup=plan["setup"],
                  memory_file=str(memory) if memory else None, memory_cards_sha256=mem["cards_sha256"] if mem else None,
                  memory_provenance=mem["provenance"] if mem else [])
    with (directory / "started.json").open("x") as stream:
        json.dump(dict(common, started=time.time()), stream)
    start = time.perf_counter()
    card, images, knowledge, stats, aud = input_for(plan, w)
    if aud != plan["input_audits"][w.workload_id]:
        raise ValueError("task input drift")
    retrieved = knowledge + (mem["cards"] if mem else [])
    proposer = ChatFormalProposer(client=AuditedFormalChatClient(base.client_for(plan, images), directory / "provider_audit.jsonl"),
                                  message_builder=builder(plan))
    preparation = time.perf_counter() - start
    result = run_formal_workload_isolated(
        run_id=tid, protocol_sha256=plan["protocol_sha256"], arm_id=ARM, workload=w, proposer=proposer,
        epsilon_b=plan["epsilon_b"], retrieved_experience=retrieved, matrix_render_statistics=stats,
        history_visibility="structured", stop_on_first_accepted=False, selection_objective="solve_time",
        fixed_proposal_horizon=True, stop_policy="trusted_admissibility",
        sequential_atsolver_protocol=SequentialATSolverProtocol(), worker_timeout_sec=plan["worker_timeout_sec"])
    row = dict(common, input_audit=aud, status="infrastructure_error" if base.infrastructure_failed(result) else "completed",
               input_preparation_time_sec=preparation, search_wall_time_sec=time.perf_counter() - start,
               search=result.model_dump(mode="json"),
               selected_action_sha256=result.result.accepted_action_sha256 if result.result else None)
    atomic_write_json(directory / "search.json", row)
    print(json.dumps({"task": tid, "status": row["status"], "satisfied": result.result.satisfied if result.result else None,
                      "wall": round(row["search_wall_time_sec"], 1),
                      "running_total_usd": round(prior + spend_so_far(spend_root), 3)}), flush=True)


# ----------------------------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--provider-config", type=Path, required=True)
    p.add_argument("--references", type=Path, required=True)
    p.add_argument("--version", required=True)
    p.add_argument("--horizon", type=int, default=6)
    p.add_argument("--per-action-timeout", type=float, default=120.0)
    p.add_argument("--deadline", type=float, default=900.0)
    p.add_argument("--tunables", action="store_true")
    p.add_argument("--derived-feedback", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("freeze")
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("audit")
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--memory", type=Path)
    for name in ("ref-items", "m1-items"):
        p = sub.add_parser(name)
        p.add_argument("--plan", type=Path, required=True)
        p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("replay")
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--items", type=Path, required=True)
    p.add_argument("--worker", type=int, required=True)
    p.add_argument("--workers", type=int, required=True)
    p.add_argument("--measured", type=int, default=3)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("build-memory")
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--searches", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("search")
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--case", choices=CASES, required=True)
    p.add_argument("--rep", type=int, required=True)
    p.add_argument("--exp", required=True)
    p.add_argument("--memory", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--spend-root", type=Path, default=EXP / "runs")
    p.add_argument("--allow-live-api", action="store_true")
    p.add_argument("--spend-cap", type=float, required=True)
    p.add_argument("--prior-spend", type=float, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "prepare":
        if a.output.exists():
            raise SystemExit("plan exists")
        atomic_write_json(a.output, prepare(a))
    elif a.cmd == "freeze":
        if a.output.exists():
            raise SystemExit("frozen plan exists")
        atomic_write_json(a.output, freeze(base.read_json(a.plan)))
    elif a.cmd == "audit":
        audit(load_frozen(a.plan, check_native=False), a.output, a.memory)
    elif a.cmd == "ref-items":
        atomic_write_json(a.output, ref_items(load_frozen(a.plan, check_native=False)))
    elif a.cmd == "m1-items":
        atomic_write_json(a.output, m1_items(load_frozen(a.plan, check_native=False)))
    elif a.cmd == "replay":
        replay(load_frozen(a.plan), json.loads(a.items.read_text()), a.worker, a.workers, a.output, a.measured)
    elif a.cmd == "build-memory":
        build_memory(load_frozen(a.plan, check_native=False), a.searches, a.output)
    elif a.cmd == "search":
        search(load_frozen(a.plan), a.case, a.rep, a.exp, a.memory, a.output, a.allow_live_api, a.spend_cap,
               a.prior_spend, a.spend_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
