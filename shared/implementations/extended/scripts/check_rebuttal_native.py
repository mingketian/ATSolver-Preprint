"""Provider-free, real native diagnostic; never an experimental result.

Run inside a delegated Linux cgroup after building HYPRE and serial SuperLU.
Uses a generated 64-by-64 matrix, charged scripted proposals and real SMAC.
It neither opens an API client nor changes any research plan or input hash.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from agentic_linear_solver.trusted_workload_worker import TrustedWorkloadResourceError
from agentic_solver.benchmark.cases import BenchmarkCaseSpec, materialize_case
from agentic_solver.cli import run_rebuttal_matched as matched
from agentic_solver.cli import run_rebuttal_six_slot as six
from agentic_solver.formal_protocol.manifest import canonical_sha256, formal_proposal_sha256
from agentic_solver.formal_protocol.native_execution import NativeDriverSettings, TrustedWorkloadWorkerSession
from agentic_solver.formal_protocol.native_protocol import bind_contract_to_native_platform, native_fixed_default_action
from agentic_solver.formal_protocol.proposer import ScriptedFormalProposer
from agentic_solver.formal_protocol.rebuttal_portfolio import create_proposer, legal_preset_proposals
from agentic_solver.formal_protocol.rebuttal_defaults import OrderedDefaultProposer, legal_default_proposals
from agentic_solver.formal_protocol.rebuttal_smac import FinitePresetSMACProposer, make_parameter_proposer
from agentic_solver.formal_protocol.reporting import atomic_write_json
from agentic_solver.formal_protocol.retiming import _selected_private_proposals
from agentic_solver.formal_protocol.rq3_m_controls import load_frozen_rq3_m_control_bundle
from agentic_solver.formal_protocol.schemas import FormalWorkload, SequentialATSolverProtocol, WorkloadContract
from agentic_solver.formal_protocol.worker import environment_fingerprint, run_formal_workload_isolated
from agentic_solver.profiling.matrix_profile import profile_matrix


def workload(regime: str, k: int) -> FormalWorkload:
    horizon = 6 if regime == "S" else 3
    contract = bind_contract_to_native_platform(WorkloadContract(
        contract_id="diagnostic-only", regime=regime, system_count=1, rhs_count=k,
        admissible_solvers=["gmres"], admissible_preconditioners=["none", "amg"],
        available_backends=["scipy"],
        proposal_budget=horizon, trusted_execution_budget=horizon,
        target_tolerance=1e-8, coverage_threshold=1.0, peak_memory_bytes=2**30,
        per_action_timeout_sec=30.0, workload_deadline_sec=180.0,
        workload_deadline_scope="trusted_numerical_worker", allow_direct=regime == "M",
        search_stopping_rule="fixed_horizon", incumbent_min_relative_improvement=0.0,
        incumbent_min_absolute_improvement_sec=0.0,
    ), environment_fingerprint_sha256=environment_fingerprint(), backend_versions={})
    return FormalWorkload(
        workload_id=f"diagnostic-{regime}-K{k}", contract=contract,
        case_specs=[BenchmarkCaseSpec(case_id="diagnostic-generated-not-benchmark",
                                     generator="diagonal_dominant", params={"n": 64, "seed": 19})],
        rhs_seeds=list(range(k)),
        provenance_sha256s=[canonical_sha256({"diagnostic": "generated-diagonal-dominant", "seed": 19})],
    )


def require_result(result, output: Path, *, expected_proposals: int) -> dict:
    atomic_write_json(output, result.model_dump(mode="json"))
    if six.infrastructure_failed(result):
        raise RuntimeError(f"Native diagnostic infrastructure failure; inspect {output}")
    if not result.result.satisfied:
        raise RuntimeError(f"Small diagnostic workload was not accepted; inspect {output}")
    run = result.result.run
    if len(run.proposals) != expected_proposals:
        raise RuntimeError(f"Charged proposal count differs: {output}")
    if any(proposal.provider_trace_present for proposal in run.proposals):
        raise RuntimeError("Diagnostic must not issue provider calls")
    return {"accepted": True, "proposals": len(run.proposals), "executions": len(run.executions),
            "selected_action_sha256": result.result.accepted_action_sha256}


def run_case(root: Path, name: str, data: FormalWorkload, proposer, *, allowed=None, full=False) -> dict:
    directory = root / name
    directory.mkdir()
    objective = "solve_time" if data.contract.regime == "S" else "deployment_time"
    isolated = run_formal_workload_isolated(
        run_id=name, protocol_sha256=canonical_sha256({"diagnostic": name}), arm_id=name,
        workload=data, proposer=proposer, epsilon_b=1e-30, worker_timeout_sec=240.0,
        history_visibility="structured", stop_on_first_accepted=False,
        selection_objective=objective, fixed_proposal_horizon=True,
        sequential_atsolver_protocol=SequentialATSolverProtocol() if full else None,
        stop_policy="trusted_admissibility", allowed_action_sha256s=allowed,
    )
    result = require_result(isolated, directory / "search.json",
                            expected_proposals=data.contract.proposal_budget)
    selected = _selected_private_proposals(isolated.result, mode="selected_incumbent")
    if len(selected) != 1 or formal_proposal_sha256(selected[0].proposal) != result["selected_action_sha256"]:
        raise RuntimeError("Native selected proposal cannot be resolved")
    replay_data = data.model_dump(mode="json")
    replay_data["contract"].update(proposal_budget=1, trusted_execution_budget=1)
    replay_workload = FormalWorkload.model_validate(replay_data)
    for index in range(6):
        replay = run_formal_workload_isolated(
            run_id=f"{name}-replay-{index}", protocol_sha256=isolated.result.run.protocol_sha256,
            arm_id=name, workload=replay_workload,
            proposer=ScriptedFormalProposer(responses=[selected[0].proposal.model_dump_json()]),
            epsilon_b=1e-30, worker_timeout_sec=120.0, stop_on_first_accepted=True,
            selection_objective=objective,
        )
        item = require_result(replay, directory / f"replay-{index}.json", expected_proposals=1)
        if item["selected_action_sha256"] != result["selected_action_sha256"]:
            raise RuntimeError("Replay changed the selected action")
    result.update(replays=6, measured_replays=5, warmups=1, diagnostic_not_research_result=True)
    print(json.dumps({"case": name, **result}), flush=True)
    return result


def check_remaining_budget_guard(root: Path) -> dict:
    """Exercise the real native watchdog with a private cumulative remainder."""
    data = workload("S", 1)
    data.contract.workload_deadline_sec = 60.0
    original_contract = data.contract.model_dump(mode="json")
    case = materialize_case(data.case_specs[0])
    remaining = 0.001
    audit = None
    with TrustedWorkloadWorkerSession(
        workload_id="diagnostic-private-remaining-budget",
        cases=[case], profiles=[profile_matrix(case)], contract=data.contract,
        settings=NativeDriverSettings.from_environment(six.ROOT),
        remaining_workload_deadline_sec=remaining,
    ) as session:
        try:
            evidence = session.execute(native_fixed_default_action(data.contract))
            audit = evidence.private_audit
        except TrustedWorkloadResourceError:
            audit = session.failure_audit
    atomic_write_json(root / "remaining_budget_guard.json", audit)
    controller = audit.get("controller", {})
    if controller.get("effective_action_timeout_sec") != remaining:
        raise RuntimeError("Real native watchdog did not receive the cumulative remainder")
    if (controller.get("violation") or {}).get("kind") != "action_timeout":
        raise RuntimeError("Tiny cumulative remainder was not enforced by the native watchdog")
    if data.contract.model_dump(mode="json") != original_contract:
        raise RuntimeError("Private native time cap changed the public workload contract")
    return {"diagnostic_not_research_result": True, "public_action_timeout_sec": 30.0,
            "public_workload_deadline_sec": 60.0, "effective_action_timeout_sec": remaining,
            "violation": "action_timeout", "public_contract_unchanged": True}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    # This validates real native binaries/receipts and formal cgroup requirements.
    binding = matched.native_binding({"study_kind": "m-presets"})
    args.output.mkdir(parents=True, exist_ok=False)
    audit_path = (args.output / "native_audit.jsonl").resolve()
    os.environ["AGENTIC_SOLVER_RUNTIME_AUDIT_LOG"] = str(audit_path)
    report = {"schema": "rebuttal-native-diagnostic-v1", "api_calls": 0,
              "diagnostic_not_research_result": True, "native_binding": binding, "cases": {}}
    report["remaining_budget_guard"] = check_remaining_budget_guard(args.output)
    single = workload("S", 1)
    action = native_fixed_default_action(single.contract)
    changed = action.model_copy(deep=True)
    changed.action.configuration["solver"]["max_iter"] = 1001
    responses = [action.model_dump_json(), action.model_dump_json(), "{not-json}",
                 '{"kind":"stop"}', changed.model_dump_json(), '{"kind":"stop"}']
    report["cases"]["six_slot"] = run_case(
        args.output, "six_slot", single, ScriptedFormalProposer(responses=responses), full=True)
    for k in (2, 8, 32):
        batch = workload("M", k)
        card = matched.prepare_input({"horizon": 3, "study_kind": "m-presets"}, batch, evidence=False)[0]
        presets = legal_preset_proposals(card)
        allowed = tuple(formal_proposal_sha256(p) for p in presets.values())
        name = f"native_backends_K{k}"
        report["cases"][name] = run_case(args.output, name, batch, ScriptedFormalProposer(responses=[
            presets["gmres_none"].model_dump_json(), presets["superlu_direct"].model_dump_json(),
            '{"kind":"stop"}',
        ]), allowed=allowed)
        name = f"smac_K{k}"
        trace = args.output / f"{name}_trace.jsonl"
        report["cases"][name] = run_case(args.output, name, batch, FinitePresetSMACProposer(
            presets, budget=3, seed=0, trace_path=trace), allowed=allowed)
        events = [json.loads(line) for line in trace.read_text().splitlines()]
        if sum(e["event"] == "tell" for e in events) != 3:
            raise RuntimeError("Real SMAC did not receive all three charged outcomes")
    batch = workload("M", 8)
    card = matched.prepare_input({"horizon": 3, "study_kind": "m-presets"}, batch, evidence=False)[0]
    allowed = tuple(formal_proposal_sha256(p) for p in legal_preset_proposals(card).values())
    bundle = load_frozen_rq3_m_control_bundle(six.ROOT / "configs/rebuttal/rq3_m_control_bundle.json")
    for name in ("random", "model_based"):
        proposer = create_proposer(name, seed=0, bundle=bundle, expected_bundle_sha256=bundle.artifact_sha256,
                                   evaluation_provenance_sha256s=batch.provenance_sha256s)
        report["cases"][name] = run_case(args.output, name, batch, proposer, allowed=allowed)
    card = matched.prepare_input({"horizon": 6, "study_kind": "s-parameters"}, single, evidence=False)[0]
    trace = args.output / "smac_parameters_trace.jsonl"
    report["cases"]["smac_parameters"] = run_case(args.output, "smac_parameters", single,
        make_parameter_proposer("smac_parameters", card, budget=6, trace_path=trace))
    events = [json.loads(line) for line in trace.read_text().splitlines()]
    if sum(e["event"] == "tell" for e in events) != 6:
        raise RuntimeError("Parameter SMAC did not receive all six charged outcomes")
    # New nonexpert lane: real executions of all trusted default pairs, not an
    # optimizer mock. The generated input is diagnostic only, never a study unit.
    for spd in (False, True):
        batch = workload("M", 8)
        if spd:
            batch.workload_id = "diagnostic-SPD-M-K8"
            batch.case_specs = [BenchmarkCaseSpec(
                case_id="diagnostic-generated-spd-not-benchmark",
                generator="poisson_2d", params={"n": 8})]
            batch.provenance_sha256s = [canonical_sha256({"diagnostic": "poisson_2d", "n": 8})]
        batch.contract.admissible_solvers = ["pcg", "gmres", "fgmres", "bicgstab", "direct"]
        batch.contract.admissible_preconditioners = ["none", "amg", "ilu", "fsai"]
        card, _, _, _, audit = matched.prepare_input(
            {"horizon": 3, "study_kind": "m-defaults"}, batch, evidence=False)
        presets = legal_default_proposals(card)
        if len(presets) != (16 if spd else 10):
            raise RuntimeError("Diagnostic no longer covers both trusted default-domain sizes")
        bound = {"study_kind": "m-defaults", "input_audits": {batch.workload_id: audit}}
        expanded = matched.arm_workload(bound, batch, "exhaustive_defaults")
        name = "exhaustive_default_combinations" + ("_spd" if spd else "")
        report["cases"][name] = run_case(args.output, name, expanded,
            OrderedDefaultProposer(presets, 19, False),
            allowed=tuple(audit["legal_preset_hashes"].values()))
        if report["cases"][name]["executions"] != len(presets):
            raise RuntimeError("Default-combination diagnostic did not execute every legal preset")
    native_rows = [json.loads(line) for line in audit_path.read_text().splitlines()
                   if json.loads(line).get("event") == "native_trusted_worker_audit"]
    if not native_rows or any(row["resource_mode"] != "formal" for row in native_rows):
        raise RuntimeError("Missing formal native evidence")
    encoded = json.dumps(native_rows)
    if "cgroup_v2_memory_peak_charge" not in encoded or "linux_process_group_rss_polling" in encoded:
        raise RuntimeError("Missing kernel cgroup memory accounting")
    report.update(ready=True, native_audit_records=len(native_rows))
    atomic_write_json(args.output / "summary.json", report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
