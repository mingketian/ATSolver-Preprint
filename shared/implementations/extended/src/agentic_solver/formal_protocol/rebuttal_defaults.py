"""Untuned finite configurations for the nonexpert M study.

Defaults mean the pinned ATSolver driver's expanded defaults, NOT an assertion
that every numerical package ships identical defaults. All capability-legal
solver/preconditioner pairs are included; no development outcome filters them.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import random

from agentic_linear_solver.hypre_native_backend import normalize_configuration
from agentic_solver.formal_protocol.manifest import formal_proposal_sha256
from agentic_solver.formal_protocol.proposer import ChatFormalProposer, parse_formal_proposal
from agentic_solver.formal_protocol.rebuttal_portfolio import (
    _PresetRequestAdapter, _preset_messages, _stop,
)
from agentic_solver.formal_protocol.rq3_m_controls import (
    RQ3MPortfolioEntry, instantiate_rq3_m_action, native_rq3_m_portfolio,
)


def default_domain_spec():
    return {
        "schema": "rebuttal-untuned-native-combinations-v1",
        "population": "all capability-legal native solver/preconditioner pairs",
        "iterative_solvers": ["pcg", "gmres", "fgmres", "bicgstab"],
        "preconditioners": ["none", "amg", "ilu", "fsai"],
        "max_iter": 1000, "krylov_dim": 30,
        "other_parameters": "pinned normalize_configuration defaults, fully serialized",
        "direct": "pinned native_rq3_m_portfolio superlu_direct entry",
        "lifecycle": "zero initial guess; fresh build; reuse setup for all declared RHS",
        "selection": "minimum accepted measured complete-batch deployment",
    }


def legal_default_proposals(card):
    if card.regime != "M" or card.sequence_length != 1:
        raise ValueError("Default-combination study requires one-operator M workloads")
    spec = default_domain_spec()
    direct = native_rq3_m_portfolio()[-1]
    entries = []
    for pair in sorted(card.action_capabilities.get("solver_preconditioner_pairs", [])):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("Malformed trusted capability pair")
        solver, pc = pair
        if solver == "direct" and pc == "none":
            entries.append(direct)
            continue
        if solver not in spec["iterative_solvers"] or pc not in spec["preconditioners"]:
            raise ValueError(f"Unimplemented capability pair: {pair}")
        # SPD authority is the trusted capability list, never an LLM assertion.
        config = normalize_configuration({
            "solver": {"method": solver, "max_iter": spec["max_iter"],
                       **({"krylov_dim": spec["krylov_dim"]} if solver in {"gmres", "fgmres"} else {})},
            "preconditioner": {"family": pc, **({pc: {}} if pc != "none" else {})},
        }, trusted_spd=True)
        entries.append(RQ3MPortfolioEntry(
            action_id=f"{solver}_{pc}", setup_class=pc, solver=solver,
            preconditioner=pc, backend="hypre_native_session", configuration=config))
    result = {}
    for entry in entries:
        parsed = instantiate_rq3_m_action(entry, card)
        if parsed.status != "parsed" or parsed.proposal is None:
            raise ValueError(f"Trusted legal default failed construction: {entry.action_id}")
        if entry.action_id in result:
            raise ValueError("Duplicate default configuration ID")
        result[entry.action_id] = parsed.proposal
    if not result or len({formal_proposal_sha256(p) for p in result.values()}) != len(result):
        raise ValueError("Empty or aliased default configuration space")
    return result


@dataclass
class DefaultLLMProposer:
    client: object
    presets: dict

    def propose(self, card):
        current = legal_default_proposals(card)
        if current != self.presets:
            raise ValueError("Default configuration space changed within search")
        adapter = _PresetRequestAdapter(self.client, card, presets=self.presets)
        result = ChatFormalProposer(
            client=adapter, message_builder=partial(_preset_messages, presets=self.presets)).propose(card)
        if adapter.original_content_sha256 is not None:
            result = result.model_copy(update={"raw_text_sha256": adapter.original_content_sha256})
        if result.status == "parsed" and result.proposal is not None:
            allowed = {formal_proposal_sha256(p) for p in self.presets.values()}
            if result.proposal.kind != "action" or formal_proposal_sha256(result.proposal) not in allowed:
                result = result.model_copy(update={"status": "malformed", "proposal": None,
                                                   "error_message": "outside_default_combination_space"})
        return result


@dataclass
class OrderedDefaultProposer:
    presets: dict
    seed: int
    randomize: bool

    def __post_init__(self):
        self._ids = sorted(self.presets)
        if self.randomize:
            random.Random(self.seed).shuffle(self._ids)
        self._next = 0

    def propose(self, card):
        if legal_default_proposals(card) != self.presets:
            raise ValueError("Default configuration space changed within search")
        if self._next >= len(self._ids):
            return _stop()
        proposal = self.presets[self._ids[self._next]]
        self._next += 1
        return parse_formal_proposal(proposal.model_dump_json(), proposal_origin="deterministic_control")
