"""Offline development-evidence audit and one-time-cost accounting.

Exports contain allowlisted numerical fields and hashes, never prompts, model
credentials, matrix data, private paths, or complete campaign records. Historical
phase sums and summed probe wall times are not a complete development wall time.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any

from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.rebuttal_cost_analysis import (
    analyze_bank_reuse,
    analyze_cost_document,
)
from agentic_solver.formal_protocol.rq3_m_controls import FrozenRQ3MControlBundle

SCHEMA = "atsolver-rebuttal-development-evidence-v1"
LEDGER_SCHEMA = "atsolver-rebuttal-development-ledger-v1"
PHASES = ("preprocess_time_sec", "setup_time_sec", "solve_time_sec", "verify_time_sec")


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _number(value: Any, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name}: expected finite nonnegative number or null")
    return float(value)


def _sum(values: list[float | None]) -> float | None:
    return math.fsum(values) if all(v is not None for v in values) else None


def _coverage(values: list[float | None]) -> dict:
    return {"assigned_count": len(values), "known_count": sum(v is not None for v in values),
            "observed_subtotal": math.fsum(v for v in values if v is not None),
            "complete_total": _sum(values)}


def _seal(document: dict) -> dict:
    return {**document, "export_sha256": canonical_sha256(document)}


def _validate_matched_bundle(document: dict, artifact_hash: str) -> dict | None:
    """A new-run cost document must actually have used these frozen controls."""
    if document.get("provenance", {}).get("kind") == "synthetic_fixture":
        return document.get("native_binding")
    manifests = [Path(s["path"]) for s in document["provenance"]["source_files"]
                 if Path(s["path"]).name == "manifest.json"]
    if len(manifests) != 1:
        raise ValueError("matched development analysis requires one source-bound run manifest")
    manifest = _read(manifests[0])
    bound = FrozenRQ3MControlBundle.model_validate(manifest.get("control_bundle"))
    if bound.artifact_sha256 != artifact_hash:
        raise ValueError("matched run used a different development control bundle")
    evaluation_provenance = {value for workload in manifest.get("workloads", [])
                             for value in workload.get("provenance_sha256s", [])}
    if evaluation_provenance & set(bound.source_provenance_sha256s):
        raise ValueError("development/evaluation provenance overlap")
    return manifest.get("native_binding")


def _source_path(source: dict, ledger_path: Path) -> Path:
    raw_path = Path(source["path"])
    if raw_path.is_absolute() or ".." in raw_path.parts:
        raise ValueError("ledger evidence paths must be relative to the ledger directory")
    path = ledger_path.parent / raw_path
    if _hash(path) != source.get("sha256") or not source.get("scope"):
        raise ValueError("development build-cost evidence hash/scope mismatch")
    return path


def _known_environment(binding: Any) -> bool:
    fingerprint = binding.get("environment_fingerprint_sha256") if isinstance(binding, dict) else None
    return isinstance(fingerprint, str) and bool(re.fullmatch(r"[0-9a-f]{64}", fingerprint))


def export_development_evidence(campaign_root: Path, source_plan: Path, bundle_path: Path) -> dict:
    """Validate the exact historical frozen source, then emit a portable subset.

    Loading completed campaign records verifies their normal schema/integrity.
    The frozen bundle binds the canonical list of all source campaign hashes.
    No historical training or numerical experiment is executed again.
    """
    from agentic_solver.formal_protocol.campaign_plan import load_campaign_plan
    from agentic_solver.formal_protocol.reporting import load_completed_campaign_path
    from agentic_solver.formal_protocol.rq3_m_controls import (
        RQ3_M_PORTFOLIO_PROBE_PREFIX, rq3_m_public_features,
    )

    bundle = FrozenRQ3MControlBundle.model_validate(_read(bundle_path))
    plan = load_campaign_plan(source_plan, require_frozen=True)
    if plan.purpose != "development_pilot" or plan.plan_sha256 != bundle.source_plan_sha256:
        raise ValueError("source plan is not the frozen bundle's development source")
    expected_workloads = {canonical_sha256(w.workload) for w in plan.workloads}
    actions = {m.action_id for m in bundle.action_models}
    expected_arms = {RQ3_M_PORTFOLIO_PROBE_PREFIX + action for action in actions}
    paths = sorted(campaign_root.glob("**/private/campaign.json"))
    if len(paths) != len(plan.workloads) * len(plan.seeds):
        raise ValueError("incomplete development campaign population")
    rows, hashes, source_files = [], [], []
    seen_pairs: Counter = Counter()
    for path in paths:
        campaign, _ = load_completed_campaign_path(path)
        if campaign.integrity_violations or campaign.protocol_sha256 != plan.protocol_sha256:
            raise ValueError("development campaign integrity/protocol mismatch")
        if len(campaign.private_workloads) != 1 or set(campaign.arm_results) != expected_arms:
            raise ValueError("development campaign workload/probe arms mismatch")
        workload = campaign.private_workloads[0]
        workload_hash = canonical_sha256(workload)
        if workload_hash not in expected_workloads:
            raise ValueError("development campaign has an unplanned workload")
        campaign_hash = canonical_sha256(campaign)
        hashes.append(campaign_hash)
        source_files.append({"canonical_campaign_sha256": campaign_hash, "file_sha256": _hash(path)})
        for arm, isolated in sorted(campaign.arm_results.items()):
            if len(isolated) != 1 or isolated[0].result is None or isolated[0].worker_error:
                raise ValueError("missing/failed development worker record")
            result = isolated[0].result
            action = arm.removeprefix(RQ3_M_PORTFOLIO_PROBE_PREFIX)
            seen_pairs[(workload_hash, action)] += 1
            applicable = result.run.terminal_outcome != "not_applicable"
            if applicable and not result.public_cards:
                raise ValueError("development observation missing public card")
            if any(p.proposal_origin != "deterministic_control" or p.provider_name is not None
                   for p in result.run.proposals):
                raise ValueError("development probe unexpectedly contains a non-deterministic proposal")
            executions = result.run.executions
            costs = result.cost_summary
            rows.append({
                "campaign_sha256": campaign_hash, "workload_sha256": workload_hash,
                "source_provenance_sha256s": list(workload.provenance_sha256s),
                "action_id": action, "applicable": applicable, "accepted": bool(result.satisfied),
                "public_features": rq3_m_public_features(result.public_cards[0]) if applicable else None,
                "execution_count": len(executions),
                "phases": {key: _sum([_number(getattr(e, key), key) for e in executions])
                           if executions else None for key in PHASES},
                "probe_search_wall_time_sec": _number(costs.search_end_to_end_wall_time_sec, "probe wall"),
                "recorded_provider_cost_usd": _number(costs.provider_cost_usd, "provider fee"),
            })
    if len(set(hashes)) != len(hashes):
        raise ValueError("duplicate development campaign")
    if canonical_sha256(sorted(hashes)) != bundle.source_evidence_sha256:
        raise ValueError("development records do not match frozen bundle source evidence")
    if any(seen_pairs[(w, a)] != len(plan.seeds) for w in expected_workloads for a in actions):
        raise ValueError("incomplete development workload/action/repetition coverage")
    document = _seal({
        "schema_version": SCHEMA, "source_split": "development",
        "bundle_artifact_sha256": bundle.artifact_sha256,
        "source_plan_sha256": bundle.source_plan_sha256,
        "source_evidence_sha256": bundle.source_evidence_sha256,
        "source_population_sha256": bundle.source_population_sha256,
        "source_campaign_files": sorted(source_files, key=lambda item: item["canonical_campaign_sha256"]),
        "campaign_count": len(paths), "workload_count": len(expected_workloads),
        "repetitions": len(plan.seeds), "records": rows,
        "complete_development_wall_time_sec": None, "historical_fit_wall_time_sec": None,
        "complete_development_provider_cost_usd": None,
        "export_scope": "Allowlisted derived evidence; original private records are not redistributed. Hash binding is not an independent replication of original measurements.",
    })
    audit_development_evidence(document, bundle_path)
    return document


def audit_development_evidence(document: dict, bundle_path: Path) -> dict:
    """Audit a portable, hash-bound derived export against the frozen controls."""
    if document.get("schema_version") != SCHEMA or document.get("source_split") != "development":
        raise ValueError("unsupported development evidence schema/split")
    if canonical_sha256({k: v for k, v in document.items() if k != "export_sha256"}) != document.get("export_sha256"):
        raise ValueError("development export hash mismatch")
    bundle = FrozenRQ3MControlBundle.model_validate(_read(bundle_path))
    for key in ("source_plan_sha256", "source_evidence_sha256", "source_population_sha256"):
        if document.get(key) != getattr(bundle, key):
            raise ValueError(f"development {key} does not match frozen bundle")
    if document.get("bundle_artifact_sha256") != bundle.artifact_sha256:
        raise ValueError("development bundle identity mismatch")
    sources = document.get("source_campaign_files", [])
    for source in sources:
        if any(not re.fullmatch(r"[0-9a-f]{64}", source.get(k, "")) for k in ("canonical_campaign_sha256", "file_sha256")):
            raise ValueError("invalid development source SHA-256")
    if any(type(document.get(k)) is not int or document[k] < 1 for k in ("campaign_count", "workload_count", "repetitions")):
        raise ValueError("development population dimensions must be positive integers")
    hashes = [r["canonical_campaign_sha256"] for r in sources]
    if len(hashes) != len(set(hashes)) or len(hashes) != document["campaign_count"]:
        raise ValueError("duplicate/incomplete development source campaign identities")
    if canonical_sha256(sorted(hashes)) != bundle.source_evidence_sha256:
        raise ValueError("development source evidence hash mismatch")
    actions = {m.action_id for m in bundle.action_models}
    seen, workload_counts, campaign_counts, campaign_workloads = set(), Counter(), Counter(), {}
    rows = document["records"]
    for row in rows:
        identity = (row["campaign_sha256"], row["action_id"])
        if identity in seen or identity[0] not in hashes or identity[1] not in actions:
            raise ValueError("duplicate/unbound development record")
        seen.add(identity)
        previous_workload = campaign_workloads.setdefault(identity[0], row["workload_sha256"])
        if previous_workload != row["workload_sha256"]:
            raise ValueError("development campaign has inconsistent workload identity")
        workload_counts[(row["workload_sha256"], row["action_id"])] += 1
        campaign_counts[identity[0]] += 1
        if type(row["applicable"]) is not bool or type(row["accepted"]) is not bool:
            raise ValueError("development outcomes must be booleans")
        if not row["applicable"] and row["accepted"]:
            raise ValueError("not-applicable record cannot be accepted")
        if type(row["execution_count"]) is not int or row["execution_count"] < 0:
            raise ValueError("invalid development execution count")
        if row["applicable"] and (not isinstance(row["public_features"], list) or len(row["public_features"]) != 9):
            raise ValueError("invalid development public features")
        if row["applicable"] and any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                                     for v in row["public_features"]):
            raise ValueError("nonfinite development public feature")
        if not row.get("source_provenance_sha256s") or not set(row["source_provenance_sha256s"]).issubset(bundle.source_provenance_sha256s):
            raise ValueError("development provenance differs from frozen bundle")
        for key in PHASES:
            _number(row["phases"].get(key), key)
        _number(row["probe_search_wall_time_sec"], "probe wall")
        _number(row["recorded_provider_cost_usd"], "provider fee")
    workloads = {key[0] for key in workload_counts}
    if len(workloads) != document["workload_count"] or any(n != len(actions) for n in campaign_counts.values()):
        raise ValueError("development population coverage mismatch")
    if set(campaign_counts) != set(hashes):
        raise ValueError("source campaign missing development records")
    if any(workload_counts[(w, a)] != document["repetitions"] for w in workloads for a in actions):
        raise ValueError("development workload/action repetition mismatch")
    by_action = []
    for model in bundle.action_models:
        group = [r for r in rows if r["action_id"] == model.action_id and r["applicable"]]
        if len(group) != model.development_observation_count or sum(r["accepted"] for r in group) != model.accepted_count:
            raise ValueError("development observation/acceptance count differs from frozen fit")
        by_action.append({"action_id": model.action_id, "applicable_observations": len(group),
                          "accepted_observations": model.accepted_count})
    return {"analysis_schema": "atsolver-rebuttal-development-audit-v1",
            "export_sha256": document["export_sha256"], "bundle_artifact_sha256": bundle.artifact_sha256,
            "campaign_count": len(hashes), "assigned_probe_slots": len(rows),
            "applicable_observations": sum(r["applicable"] for r in rows),
            "not_applicable_slots": sum(not r["applicable"] for r in rows), "by_action": by_action,
            "all_assigned_recorded_costs": {
                **{key: _coverage([r["phases"][key] for r in rows]) for key in PHASES},
                "probe_search_wall_time_sec": _coverage([r["probe_search_wall_time_sec"] for r in rows]),
                "recorded_provider_cost_usd": _coverage([r["recorded_provider_cost_usd"] for r in rows]),
            },
            "applicable_recorded_costs": {
                **{key: _coverage([r["phases"][key] for r in rows if r["applicable"]]) for key in PHASES},
                "numerical_phase_sum_sec": _coverage([_sum([r["phases"][p] for p in PHASES])
                                                      for r in rows if r["applicable"]]),
            },
            "complete_development_wall_time_sec": None, "historical_fit_wall_time_sec": None,
            "complete_development_provider_cost_usd": None,
            "missing_complete_cost_terms": ["end-to-end development campaign timer and orchestration scope",
                "input/materialization costs outside probe timers", "original bundle fitting timer",
                "full development monetary-cost provenance"],
            "interpretation": "All assigned probes retained, including failure and inapplicable slots. Nonexecuted inapplicable slots have no phase measurements; their recorded wall remains included. Phase subtotals and summed probe wall are cumulative measured work, not campaign elapsed or complete preparation. Unknown costs are not zero. Frozen controls require no retraining for the new evaluation."}


def prepare_development_ledger(matched_input: Path, evidence_path: Path, bundle_path: Path) -> dict:
    """Prepare a source-bound one-time ledger; no build cost is guessed."""
    document = _read(matched_input)
    analyze_cost_document(document)
    evidence = _read(evidence_path)
    audit_development_evidence(evidence, bundle_path)
    service_environment = _validate_matched_bundle(document, evidence["bundle_artifact_sha256"])
    if document.get("study_kind") != "m-presets" or "model_based" not in (document.get("arm_a"), document.get("arm_b")):
        raise ValueError("development ledger requires M-preset comparison containing model_based")
    return {"schema_version": LEDGER_SCHEMA,
            "matched_input_sha256": _hash(matched_input), "development_export_sha256": evidence["export_sha256"],
            "bundle_artifact_sha256": evidence["bundle_artifact_sha256"],
            "arm_a": document["arm_a"], "arm_b": document["arm_b"],
            "service_environment": service_environment,
            "wall_time_scenario": "unknown_environment", "wall_time_scenario_description": None,
            "target_order_authority": None, "target_order": [p["pair_id"] for p in document["break_even_pairs"]],
            "a": {"complete_build_wall_time_sec": None, "complete_build_provider_cost_usd": None, "evidence": [],
                  "build_environment": {"native_binding": None, "description": None, "source": None}},
            "b": {"complete_build_wall_time_sec": None, "complete_build_provider_cost_usd": None, "evidence": [],
                  "build_environment": {"native_binding": None, "description": None, "source": None}},
            "cost_scope": "One-time development including preparation, all probes, fitting and orchestration; charged once. No pretrained base-model training cost. Marginal service is search plus one additional verified deployment.",
            "status": "pending: supply evidenced complete build costs and actual prespecified target order"}


def analyze_development_reuse(matched_input: Path, ledger_path: Path, evidence_path: Path, bundle_path: Path) -> dict:
    """Reuse finite ordered cost arithmetic, preserving failed service units."""
    document, ledger = _read(matched_input), _read(ledger_path)
    cost_audit = analyze_cost_document(document)
    evidence = _read(evidence_path)
    audit = audit_development_evidence(evidence, bundle_path)
    service_environment = _validate_matched_bundle(document, evidence["bundle_artifact_sha256"])
    if ledger.get("schema_version") != LEDGER_SCHEMA or ledger.get("matched_input_sha256") != _hash(matched_input):
        raise ValueError("development ledger is not bound to supplied matched input")
    if ledger.get("development_export_sha256") != evidence["export_sha256"] or ledger.get("bundle_artifact_sha256") != evidence["bundle_artifact_sha256"]:
        raise ValueError("development ledger evidence identity mismatch")
    if document.get("study_kind") != "m-presets" or "model_based" not in (document.get("arm_a"), document.get("arm_b")):
        raise ValueError("development ledger requires M-preset comparison containing model_based")
    if any(ledger.get("arm_" + label) != document.get("arm_" + label) for label in ("a", "b")):
        raise ValueError("development ledger arm mismatch")
    if ledger.get("service_environment") != service_environment:
        raise ValueError("ledger service environment differs from the new-run manifest")
    scenario = ledger.get("wall_time_scenario")
    if scenario not in {"unknown_environment", "same_environment", "heterogeneous_historical"}:
        raise ValueError("declare an explicit wall_time_scenario")
    explanation = ledger.get("wall_time_scenario_description")
    if scenario == "heterogeneous_historical" and (not isinstance(explanation, str) or not explanation.strip()):
        raise ValueError("heterogeneous historical costs require an explicit scope explanation")
    pairs = {p["pair_id"]: p for p in document["break_even_pairs"]}
    order = ledger["target_order"]
    if len(order) != len(pairs) or set(order) != set(pairs):
        raise ValueError("target order must retain every assigned pair exactly once")
    bank = {"target_order_authority": ledger["target_order_authority"],
            "marginal_cost_scope": ledger["cost_scope"], "targets": []}
    verified_sources, environments = [], {}
    for label in ("a", "b"):
        entry = ledger[label]
        values = [_number(entry.get("complete_build_" + key), key) for key in ("wall_time_sec", "provider_cost_usd")]
        if any(v is not None for v in values) and not entry.get("evidence"):
            raise ValueError("known build cost, including zero, requires evidence")
        for source in entry.get("evidence", []):
            _source_path(source, ledger_path)
            verified_sources.append({"arm": label, **source})
        environment = entry.get("build_environment", {})
        binding = environment.get("native_binding")
        known = _known_environment(binding)
        if binding is not None and not known:
            raise ValueError("build environment requires a valid native fingerprint")
        if known:
            if not environment.get("description") or not isinstance(environment.get("source"), dict):
                raise ValueError("known build environment requires a description and source evidence")
            path = _source_path(environment["source"], ledger_path)
            if _read(path).get("native_binding") != binding:
                raise ValueError("build environment differs from its source evidence")
            verified_sources.append({"arm": label, "role": "build_environment", **environment["source"]})
        environments[label] = {"build_environment": environment, "recorded_build_wall_time_sec": values[0],
                               "wall_time_used_in_from_zero": False}
        if scenario == "same_environment" and values[0] is not None:
            if not known or not _known_environment(service_environment) or binding != service_environment:
                raise ValueError("same_environment requires build native binding equal to the new-run manifest")
        wall_comparable = (scenario in {"same_environment", "heterogeneous_historical"}
                           and known and _known_environment(service_environment))
        if not wall_comparable:
            values[0] = None
        environments[label]["wall_time_used_in_from_zero"] = values[0] is not None
        bank[label] = dict(zip(("build_wall_time_sec", "build_provider_cost_usd"), values))
    for ident in order:
        pair = pairs[ident]
        target = {"target_id": ident}
        for label in ("a", "b"):
            arm = pair[label]
            deploy = arm.get("timing", {}).get("fresh_verified_deployment_time_sec") if arm["outcome"] == "accepted" else None
            target[label] = {"wall_time_sec": _sum([arm.get("search_wall_time_sec"), deploy]),
                             "provider_cost_usd": arm.get("provider_cost_usd")}
        bank["targets"].append(target)
    result = analyze_bank_reuse(bank)
    return {"analysis_schema": "atsolver-rebuttal-development-reuse-v1", "arm_a": document["arm_a"],
            "arm_b": document["arm_b"], "rhs_count": document["rhs_count"],
            "historical_development_audit": audit, "verified_build_cost_sources": verified_sources,
            "environment_accounting": {"wall_time_scenario": scenario,
                "scenario_description": explanation, "service_environment": service_environment,
                "arms": environments,
                "interpretation": ("Mixed-environment historical expenditure ledger; not a same-machine performance comparison."
                    if scenario == "heterogeneous_historical" else
                    "Same-environment development plus new service costs." if scenario == "same_environment" else
                    "Build environment/scenario unknown: from-zero wall totals remain unknown; USD accounting is independent.")},
            "all_assigned_outcome_cells": cost_audit["break_even"]["outcome_cells"],
            "development_reuse": result,
            "synthetic_not_research_results": document["provenance"]["kind"] == "synthetic_fixture",
            "interpretation": "Development charged once across the declared ordered evaluation population, not once per matrix. Failed/unknown service has no deployable selected configuration and leaves service-time cumulative totals unknown; its search fee remains charged. Per-K analyses are separate scenarios, never summed to charge the same build twice. Numeric evidence values remain subject to human timer-scope verification."}
