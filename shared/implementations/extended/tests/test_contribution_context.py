from __future__ import annotations

import json
from pathlib import Path

from agentic_solver.formal_protocol.contribution_context import (
    _experience_static_control_cards,
    _load_knowledge,
    _load_static_control,
    _pad_context,
    _retrieve_knowledge,
)
from agentic_solver.formal_protocol.frozen_memory import canonical_context_bytes

ROOT = Path(__file__).resolve().parents[1]


def _query(**updates) -> dict:
    payload = {
        "regime": "S",
        "peak_memory_bytes": 192 * 1024**2,
        "target_tolerance": 1e-10,
        "spd_confidence": "high",
        "rhs_count": 1,
        "zero_diagonal_count": 0,
        "scaling_severity": "severe",
    }
    payload.update(updates)
    return payload


def test_c4_local_knowledge_retrieval_is_deterministic_and_public() -> None:
    knowledge = _load_knowledge(ROOT / "configs/knowledge/student-v1.json")

    first, first_audit = _retrieve_knowledge(
        payload=knowledge, query=_query(), limit=3
    )
    second, second_audit = _retrieve_knowledge(
        payload=knowledge, query=_query(), limit=3
    )

    assert first == second
    assert first_audit == second_audit
    assert len(first) == 3
    assert all("source" not in card for card in first)


def test_c4_static_control_and_knowledge_are_exactly_byte_matched() -> None:
    knowledge = _load_knowledge(ROOT / "configs/knowledge/student-v1.json")
    static = _load_static_control(
        ROOT / "configs/knowledge/static-control-v1.json"
    )
    selected, _audit = _retrieve_knowledge(
        payload=knowledge, query=_query(), limit=3
    )

    selected = _pad_context(selected, target_bytes=4096)
    control = _pad_context(
        [dict(card) for card in static["cards"]], target_bytes=4096
    )

    assert canonical_context_bytes(selected) == 4096
    assert canonical_context_bytes(control) == 4096
    assert canonical_context_bytes(selected) == canonical_context_bytes(control)
    assert json.dumps(selected, sort_keys=True) != json.dumps(control, sort_keys=True)


def test_c4_experience_static_cards_are_fixed_and_non_guidance() -> None:
    cards = _experience_static_control_cards(2)

    assert len(cards) == 2
    assert all(card["kind"] == "static_control" for card in cards)
    serialized = json.dumps(cards, sort_keys=True).casefold()
    for forbidden in ("gmres", "superlu", "preconditioner", "fill_level"):
        assert forbidden not in serialized
