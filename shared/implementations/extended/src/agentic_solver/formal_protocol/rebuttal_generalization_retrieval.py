"""Read-only Task 7 adapter for the archived E5 v3 execution-table corpus.

No winner-only conversion: every selected donor retains its six successes and
failures. The original class-first ranking is recomputed from public features;
the complete exact measurement values (not rounded display values) are shown.
"""
from __future__ import annotations

from copy import deepcopy
import csv
import json
import math

from agentic_solver.formal_protocol.action_identity import (
    action_backend_name, action_execution_platform, action_preconditioner_name,
    action_solver_name, public_action_prompt_projection,
)
from agentic_solver.formal_protocol.manifest import canonical_sha256
from agentic_solver.formal_protocol.projector import assert_identity_free
from agentic_solver.formal_protocol.rebuttal_generalization import BANK, CATALOG, RANKING, file_sha256
from agentic_solver.formal_protocol.schemas import FormalActionProposal

BUNDLE_FILES = {
    "corpus.json": "3d450ca79c1fc915625fec00b46ab17119dceebdc9520af6f5165e16c9491218",
    # Released catalog omits two redundant count columns; corpus records are unchanged.
    "donor_catalog.csv": "29cc9857935d1a9746e35e587965dea8994d2869a16673d31ca92ad2baedef3a",
    "ranking_spec.json": "7bd21b609823c8efee1063b6b8cb62140a4842a5bc6f2386341ca38f03e40d8a",
}


def load_bank():
    for path in (BANK, CATALOG, RANKING):
        if file_sha256(path) != BUNDLE_FILES[path.name]:
            raise ValueError("Archived E5 asset hash mismatch: " + path.name)
    bank = json.loads(BANK.read_text())
    if (bank["schema_version"] != "atsolver.frozen-experience-corpus.v3"
            or bank["online_updates_allowed"] is not False
            or canonical_sha256(dict(bank, corpus_sha256=None)) != bank["corpus_sha256"]):
        raise ValueError("Invalid/modified E5 v3 corpus")
    with CATALOG.open(newline="") as stream:
        catalog_rows = list(csv.DictReader(stream))
    catalog = {r["card_id"]: r for r in catalog_rows}
    if len(catalog) != 32 or len(catalog_rows) != 32 or len(bank["cards"]) != 32:
        raise ValueError("The complete 32-donor bank is required")
    if {c["card_id"] for c in bank["cards"]} != set(catalog):
        raise ValueError("Donor catalog and corpus identities differ")
    count = 0
    for card in bank["cards"]:
        binding = card["evidence_binding"]
        if (len(card["executions"]) != 6
                or canonical_sha256(card["public_signature"]) != binding["signature_sha256"]
                or canonical_sha256([r["binding"] for r in card["executions"]]) != binding["executions_digest_sha256"]):
            raise ValueError("Donor signature/execution binding mismatch")
        for execution in card["executions"]:
            proof = execution["binding"]
            if (canonical_sha256(execution["action"]) != proof["action_sha256"]
                    or canonical_sha256(execution["outcome"]) != proof["outcome_record_sha256"]
                    or proof["source_campaign_sha256"] not in binding["source_campaign_sha256s"]
                    or execution["accepted"] is not execution["outcome"]["accepted"]):
                raise ValueError("Donor action/outcome evidence mismatch")
            FormalActionProposal.model_validate(execution["action"])
            count += int(execution["accepted"])
    if count != 145:
        raise ValueError("The frozen E5 bank must retain all 145 accepted and 47 failed rows")
    return bank, catalog, json.loads(RANKING.read_text())


def _finite(value):
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None


def regime_proxy(query: dict) -> dict:
    symmetry = _finite(query.get("symmetry_error"))
    lower, upper = _finite(query.get("eig_min_estimate")), _finite(query.get("eig_max_estimate"))
    symmetric = symmetry is not None and symmetry <= 1e-10
    negative = None if lower is None or upper is None else max(0.0, -lower) / max(max(0.0, -lower) + max(0.0, upper), 1e-300)
    ratio = lower / upper if lower is not None and upper is not None and lower > 0 and upper > 0 else None
    if not symmetric:
        kind = "nonsymmetric"
    elif query.get("spd_confidence") in {"high", "medium"} or ratio is not None:
        kind = "spd"
    elif negative is not None and negative > 0:
        kind = "indefinite"
    else:
        kind = "symmetric_unknown"
    return {"structure_class": kind, "spectral_ratio": ratio, "negative_extreme_magnitude_ratio": negative}


def rank_score(signature: dict, query: dict, spec: dict):
    proxy, target = signature["regime_proxy"], regime_proxy(query)
    mapped = {"symmetry": "symmetry_error", "diagonal_dominance": "diagonal_dominance_score",
              "scaling": "scaling_severity", "tolerance": "target_tolerance", "condition": "condition_estimate"}
    components = {}
    weights = spec["within_class_weights"][target["structure_class"]]
    for key in weights:
        if key in {"spectral_ratio", "negative_extreme_magnitude_ratio"}:
            a, b = proxy.get(key), target.get(key)
        elif key == "zero_diagonal":
            a = signature.get("zero_diagonal_count", 0) / signature["n_rows"]
            b = query.get("zero_diagonal_count", 0) / query["n_rows"]
        else:
            a, b = signature.get(mapped.get(key, key)), query.get(mapped.get(key, key))
        a, b = _finite(a), _finite(b)
        if a is None or b is None:
            continue
        if key in {"symmetry", "spectral_ratio", "tolerance"}:
            floor = spec[{"symmetry": "symmetry_floor", "spectral_ratio": "spectral_ratio_floor", "tolerance": "tolerance_floor"}[key]]
            value = math.exp(-abs(math.log10(max(a, floor)) - math.log10(max(b, floor))))
        elif key in {"negative_extreme_magnitude_ratio", "zero_diagonal", "diagonal_dominance"}:
            value = max(0.0, 1.0 - abs(a - b))
        else:
            value = math.exp(-abs(math.log1p(max(a, 0)) - math.log1p(max(b, 0))))
        components[key] = value
    denominator = sum(weights[k] for k in components)
    within = sum(weights[k] * v for k, v in components.items()) / denominator if denominator else 0.0
    components.update(class_match=float(proxy["structure_class"] == target["structure_class"]), within_class=within)
    score = spec["class_match_weight"] * components["class_match"] + spec["within_class_weight"] * within
    return score, components


def action_legal(proposal: dict, query) -> bool:
    value = FormalActionProposal.model_validate(proposal)
    action = value.action
    if action is None or value.lifecycle is None:
        return False
    pairs = {tuple(p) for p in query.action_capabilities.get("solver_preconditioner_pairs", [])}
    return (action_execution_platform(action) == query.action_capabilities.get("execution_platform")
            and action_backend_name(action) in query.available_backends
            and (action_solver_name(action), action_preconditioner_name(action)) in pairs
            and (query.allow_direct or action_solver_name(action) != "direct")
            and value.lifecycle.initial_guess in query.action_capabilities.get("lifecycle", {}).get("initial_guess", [])
            and value.lifecycle.setup_operation in query.action_capabilities.get("lifecycle", {}).get("setup_operation", []))


def select_experience(query, *, target_families: set[str]):
    bank, catalog, spec = load_bank()
    eligible, excluded = [], []
    values = query.model_dump(mode="json")
    for card in bank["cards"]:
        signature = card["public_signature"]
        reason = None
        if catalog[card["card_id"]]["family"] in target_families:
            reason = "target_source_family_excluded"
        elif signature.get("regime") != query.regime or signature.get("rhs_count") != query.rhs_count:
            reason = "regime_or_rhs_mismatch"
        elif signature["target_tolerance"] > query.target_tolerance * (1 + 1e-12):
            reason = "donor_tolerance_weaker_than_query"
        elif signature["coverage_threshold"] < query.coverage_threshold:
            reason = "donor_coverage_weaker_than_query"
        elif not any(action_legal(e["action"], query) for e in card["executions"]):
            reason = "no_legal_action"
        if reason:
            excluded.append({"card_id": card["card_id"], "reason": reason})
        else:
            score, components = rank_score(signature, values, spec)
            eligible.append((score, card["card_id"], card, components))
    selected = sorted(eligible, key=lambda row: (-row[0], row[1]))[:spec["top_k"]]
    public = []
    for score, _, card, components in selected:
        rows = []
        for entry in card["executions"]:
            outcome = deepcopy(entry["outcome"])
            action = FormalActionProposal.model_validate(entry["action"])
            costs = [outcome.get(k) for k in ("preprocess_time_sec", "setup_time_sec", "solve_time_sec", "verify_time_sec")]
            peak = outcome.get("peak_rss_bytes")
            rows.append({"action": public_action_prompt_projection(action.action.model_dump(mode="json")),
                         "lifecycle": action.lifecycle.model_dump(mode="json"), "outcome": outcome,
                         "legal_for_query": action_legal(entry["action"], query),
                         "within_query_memory_cap": None if peak is None else query.peak_memory_bytes is None or peak <= query.peak_memory_bytes,
                         "within_query_timeout": None if any(v is None for v in costs) else query.per_action_timeout_sec is None or sum(costs) <= query.per_action_timeout_sec})
        signature = {k: deepcopy(v) for k, v in card["public_signature"].items() if "sha256" not in k}
        public.append({"retrieval_schema_version": "atsolver.task7-execution-table.v1",
                       "ranking_policy_version": spec["ranking_policy"], "match_score": score,
                       "match_components": components, "public_signature": signature,
                       "execution_count": 6, "shown_execution_count": 6, "executions": rows,
                       "measurement_scope": "archived donor hardware; advisory, not a target-time prediction"})
    assert_identity_free(public)
    return public, {"corpus_sha256": bank["corpus_sha256"], "bundle_file_sha256s": BUNDLE_FILES,
                    "selected_card_ids": [r[1] for r in selected], "selected_scores": [r[0] for r in selected],
                    "eligible_count": len(eligible), "excluded": excluded, "empty_retrieval": not selected,
                    "requested_cards": spec["top_k"], "shown_execution_rows": 6 * len(selected),
                    "online_updates": False, "target_families_excluded": sorted(target_families)}
