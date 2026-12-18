from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from atsolver.protocol.action_identity import public_action_prompt_projection
from atsolver.protocol.manifest import canonical_sha256
from atsolver.protocol.messages import compact_json, full_objective_messages
from atsolver.protocol.projector import assert_identity_free
from atsolver.protocol.proposer import compact_prompt_payload, formal_action_tools
from atsolver.protocol.schemas import FormalActionProposal, PublicWorkloadCard
from atsolver.providers.schemas import ChatMessage

EXPERIENCE_SCHEMA = "atsolver.experience-table.v1"
BANK_SCHEMA = "atsolver-memory-bank-v1"
OUTCOME_FIELDS = (
    "accepted",
    "failure_label",
    "iteration_count",
    "true_relative_residual",
    "preprocess_time_sec",
    "setup_time_sec",
    "solve_time_sec",
    "peak_rss_bytes",
)
FIXED_TOOL_FIELDS = {
    "execution_platform",
    "backend",
    "solver",
    "preconditioner",
    "initial_guess",
    "setup_operation",
    "rhs_per_setup",
    "native_rhs_block_size",
}
TUNABLE_SENTENCE = (
    " The user message field tunable_parameters lists every tunable field of the native action tools "
    "with its declared type and range or enum; any value inside a declared range is legal."
)


def tunable_parameters(action_capabilities: dict[str, Any]) -> dict[str, Any]:
    params: dict[str, dict[str, Any]] = {}
    pairs = []
    for tool in formal_action_tools(action_capabilities):
        props = tool.get("input_schema", {}).get("properties", {})
        parts = tool.get("name", "").split("_")
        if not props or not tool.get("name", "").startswith("submit_native_hypre_") or len(parts) != 5:
            continue
        solver, prec = parts[3], parts[4]
        pairs.append(f"{solver}|{prec}")
        for name, schema in props.items():
            if name in FIXED_TOOL_FIELDS:
                continue
            spec = (schema.get("anyOf") or [schema])[0]
            entry = params.setdefault(
                name, {k: spec[k] for k in ("type", "minimum", "maximum", "enum") if k in spec}
            )
            entry.setdefault("_pairs", set()).add(f"{solver}|{prec}")
    out = {}
    for name in sorted(params):
        entry = dict(params[name])
        used = entry.pop("_pairs")
        solvers = sorted({p.split("|")[0] for p in used})
        precs = sorted({p.split("|")[1] for p in used})
        entry["applies_to"] = (
            "every action"
            if len(used) == len(pairs)
            else f"solver in {solvers}"
            if name.startswith("solver_")
            else f"preconditioner in {precs}"
        )
        out[name] = entry
    return {
        "legal_solver_preconditioner_pairs": sorted(pairs),
        "parameters": out,
        "note": "every listed field is tunable; any value inside its declared range or enum is legal",
    }


@dataclass
class TunableMessageBuilder:
    tunables: bool = True
    _tools_json: str | None = field(default=None, init=False, repr=False)

    def __call__(self, card: PublicWorkloadCard) -> list[ChatMessage]:
        if (
            card.regime != "S"
            or card.rhs_count != 1
            or card.allow_direct
            or card.search_stopping_rule != "fixed_horizon"
        ):
            raise ValueError(
                "the tunable-parameter builder needs a single-RHS iterative fixed-horizon workload"
            )
        tools_json = compact_json(formal_action_tools(card.action_capabilities))
        if self._tools_json is None:
            self._tools_json = tools_json
        elif self._tools_json != tools_json:
            raise ValueError("tools changed inside a search")
        messages = full_objective_messages(card, objective="solve_time")
        system, payload = messages[0].content, json.loads(messages[1].content)
        if self.tunables:
            payload["tunable_parameters"] = tunable_parameters(card.action_capabilities)
            system += TUNABLE_SENTENCE
        assert_identity_free(payload)
        return [
            ChatMessage(role="system", content=system),
            ChatMessage(role="user", content=compact_json(payload)),
        ]


def experience_card(search: dict[str, Any], card: PublicWorkloadCard) -> dict[str, Any]:
    result = search["search"]["result"]
    proposals = {p["proposal_index"]: p for p in result["private_proposals"]}
    rows, selected = [], None
    for execution in sorted(result["run"]["executions"], key=lambda e: e["execution_index"]):
        proposal = proposals[execution["source_proposal_index"]]
        if proposal["proposal_sha256"] != execution["action_sha256"]:
            raise ValueError("execution/proposal binding mismatch")
        parsed = FormalActionProposal.model_validate(proposal["proposal"])
        outcome = {k: execution.get(k) for k in OUTCOME_FIELDS}
        outcome["iterations"] = outcome.pop("iteration_count")
        phases = ("preprocess_time_sec", "setup_time_sec", "solve_time_sec")
        if outcome["accepted"] and all(outcome.get(k) is not None for k in phases):
            outcome["deployment_time_sec"] = sum(outcome[k] for k in phases)
        rows.append(
            {
                "order": len(rows) + 1,
                "action": public_action_prompt_projection(parsed.action.model_dump(mode="json")),
                "lifecycle": parsed.lifecycle.model_dump(mode="json"),
                "outcome": outcome,
            }
        )
        if execution["action_sha256"] == result.get("accepted_action_sha256"):
            selected = len(rows)
    payload = compact_prompt_payload(card)
    public = {
        "retrieval_schema_version": EXPERIENCE_SCHEMA,
        "kind": "experience",
        "prior_workload_matrix": payload["matrix"],
        "prior_contract": {
            k: payload["contract"][k]
            for k in (
                "target_tolerance",
                "per_action_timeout_sec",
                "peak_memory_bytes",
                "regime",
                "rhs_count",
            )
        },
        "execution_count": len(rows),
        "executions": rows,
        "verified_incumbent_order": selected,
        "measurement_scope": "a prior search on the same host; advisory evidence, not a target-time prediction",
    }
    assert_identity_free(public)
    return public


def memory_bank(cards: list[dict[str, Any]], provenance: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "schema": BANK_SCHEMA,
        "cards": cards,
        "provenance": provenance,
        "cards_sha256": canonical_sha256(cards),
    }


def load_memory_bank(bank: dict[str, Any]) -> list[dict[str, Any]]:
    if bank.get("schema") != BANK_SCHEMA or bank["cards_sha256"] != canonical_sha256(bank["cards"]):
        raise ValueError("memory bank schema or hash mismatch")
    return bank["cards"]
