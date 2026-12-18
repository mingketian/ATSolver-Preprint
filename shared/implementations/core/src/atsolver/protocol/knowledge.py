from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from atsolver.protocol.projector import assert_identity_free

_TOKEN = re.compile(r"[a-z][a-z0-9_+-]*")
KNOWLEDGE_VERSION = "knowledge-v1"


def load_knowledge(path: Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("version") != KNOWLEDGE_VERSION:
        raise ValueError("unsupported knowledge-base version")
    records = payload.get("knowledge")
    if not isinstance(records, list) or not records:
        raise ValueError("knowledge base is empty")
    ids: list[str] = []
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("knowledge record must be an object")
        if not {"record_id", "title", "body", "tags", "source"}.issubset(record):
            raise ValueError("knowledge record is missing required fields")
        ids.append(str(record["record_id"]))
    if len(set(ids)) != len(ids):
        raise ValueError("knowledge record ids must be unique")
    return payload


def _query_terms(query: dict[str, Any]) -> set[str]:
    terms = {"sparse", str(query.get("regime") or "").casefold()}
    if query.get("peak_memory_bytes") is not None:
        terms.update(("memory", "ram", "fill", "krylov", "restart"))
    tolerance = query.get("target_tolerance")
    if isinstance(tolerance, (int, float)) and tolerance <= 1e-8:
        terms.update(("tolerance", "convergence"))
    if query.get("spd_confidence") == "high":
        terms.update(("spd", "pcg", "amg", "fsai", "symmetric"))
    else:
        terms.update(("gmres", "ilu", "superlu"))
    if int(query.get("rhs_count") or 1) > 1:
        terms.update(("reuse", "setup", "multiple_rhs"))
    if int(query.get("zero_diagonal_count") or 0) > 0:
        terms.update(("zero_diagonal", "zero_diagonal_count", "setup_failure"))
    scaling = str(query.get("scaling_severity") or "").casefold()
    if scaling and scaling != "none":
        terms.update(("scaling", "dynamic_range_log10"))
    return terms


def retrieve_knowledge(
    *, payload: dict[str, Any], query: dict[str, Any], limit: int
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if limit < 1:
        raise ValueError("knowledge retrieval limit must be positive")
    terms = _query_terms(query)
    ranked: list[tuple[int, str, dict[str, Any]]] = []
    for record in payload["knowledge"]:
        tags = {str(value).casefold() for value in record["tags"]}
        words = set(_TOKEN.findall(f"{record['title']} {record['body']}".casefold()))
        score = 3 * len(terms & tags) + len(terms & words)
        ranked.append((score, str(record["record_id"]), record))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    selected = ranked[:limit]
    if len(selected) != limit:
        raise ValueError(f"knowledge base has {len(selected)} records; {limit} required")
    cards = [
        {
            "retrieval_schema_version": "atsolver.retrieved-knowledge.v1",
            "kind": "knowledge",
            "record_key": record_id,
            "title": record["title"],
            "advice": record["body"],
            "citation": dict(record["source"]),
            "context_padding": "",
        }
        for score, record_id, record in selected
    ]
    assert_identity_free(cards)
    return cards, {
        "retrieval_policy": "local_public_feature_tag_rank_v1",
        "knowledge_version": payload["version"],
        "requested_limit": limit,
        "selected_record_keys": [record_id for _score, record_id, _record in selected],
        "selected_scores": [score for score, _record_id, _record in selected],
    }
