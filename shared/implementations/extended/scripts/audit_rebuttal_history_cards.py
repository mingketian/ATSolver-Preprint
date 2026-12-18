#!/usr/bin/env python3
"""Audit archived three-slot public cards without reconstructing provider requests.

Read-only with respect to the archive. The report contains source hashes and
field counts, not prompts, endpoint names, credentials, or raw provider output.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


ARMS = (
    "one_shot", "independent_best_of_n", "state_only_sequential",
    "scalar_sequential", "structured_free_parent",
)
HANDOFF_FIELDS = (
    "failure_label", "failure_stage", "diagnosis_category",
    "revision_priority_1", "revision_priority_2", "stop_recommended",
)


def audit_cards(campaigns: Path, *, expected_campaigns: int = 105) -> dict:
    files = sorted(campaigns.glob("*/private/campaign.json"))
    if len(files) != expected_campaigns or expected_campaigns < 1:
        raise ValueError("Archive campaign count does not match the declared audit population")
    totals = {arm: Counter() for arm in ARMS}
    sources = []
    for path in files:
        raw = path.read_bytes()
        document = json.loads(raw)
        results = document["arm_results"]
        if set(results) != set(ARMS):
            raise ValueError("Archive arm set differs from the matched-feedback study")
        per_file = {}
        for arm in ARMS:
            rows = results[arm]
            if not isinstance(rows, list) or len(rows) != 1:
                raise ValueError("Expected exactly one assigned workload per arm/campaign")
            row = rows[0]
            if row.get("worker_error") or not isinstance(row.get("result"), dict):
                raise ValueError("Infrastructure failure or missing result requires a separate audit")
            cards = row["result"].get("public_cards")
            expected_slots = 1 if arm == "one_shot" else 3
            if not isinstance(cards, list) or len(cards) != expected_slots:
                raise ValueError("Incomplete public-card coverage; do not silently omit calls")
            counts = Counter(runs=1, cards=len(cards), failure_bearing_cards=0)
            for card in cards:
                if not isinstance(card, dict):
                    raise ValueError("Malformed archived public card")
                handoff = card.get("agent_handoff_state")
                if not isinstance(handoff, dict):
                    raise ValueError("Missing archived handoff state")
                present = [key for key in HANDOFF_FIELDS
                           if key in handoff and handoff[key] is not None]
                if present:
                    counts["failure_bearing_cards"] += 1
                    counts.update(present)
            per_file[arm] = dict(counts)
            totals[arm].update(counts)
        sources.append({
            "file": str(path.relative_to(campaigns)),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "bytes": len(raw), "counts": per_file,
        })
    return {
        "schema": "atsolver-archived-public-card-information-audit-v1",
        "evidence_level": "archived_public_cards_not_exact_provider_wire_requests",
        "campaign_count": len(files), "handoff_fields": list(HANDOFF_FIELDS),
        "counts": {arm: dict(totals[arm]) for arm in ARMS}, "sources": sources,
        "interpretation": (
            "Failure-bearing handoff information exists outside the history projection. "
            "This audit identifies saved decision-card content, not proof of exact historical "
            "provider request serialization, and does not modify any reported outcome."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaigns", type=Path, required=True)
    parser.add_argument("--expected-campaigns", type=int, default=105)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit_cards(args.campaigns, expected_campaigns=args.expected_campaigns)
    # No parent creation or overwrite: the operator chooses an existing output directory.
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    print(json.dumps({"campaign_count": report["campaign_count"], "counts": report["counts"]}))


if __name__ == "__main__":
    main()
